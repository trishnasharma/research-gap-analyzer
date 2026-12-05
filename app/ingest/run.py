"""Steps 1-2 end to end: seed ids -> metadata -> PDFs -> ParsedPaper JSON (+ figures).

Usage:
    python -m app.ingest.run --seeds data/seed_ids.txt
    python -m app.ingest.run --seeds data/seed_ids.txt --limit 3      # try it on 3 papers first
    python -m app.ingest.run --seeds data/seed_ids.txt --no-parse     # metadata + PDFs only

Nothing here is required to be installed or configured beyond ``pip install -e .``:
  * metadata comes from Semantic Scholar, and from the arXiv API (no key) for anything it
    refuses or does not know (``--meta arxiv`` skips Semantic Scholar altogether);
  * PDFs are parsed with GROBID when it answers at GROBID_URL, otherwise with the built-in
    PyMuPDF parser (``--parser grobid`` / ``--parser pdf`` to force one).

Writes data/papers.json (list of PaperMeta), data/pdfs/, data/parsed/<paper_id>.json,
data/figures/ and data/ingest_report.json. Every step is cached on disk, so re-running only
does the missing work.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx

from app import config
from app.ingest import arxiv, semantic_scholar
from app.parse import figures, grobid_client, pdf_text
from app.schemas import PaperMeta, ParsedPaper


def read_seed_ids(path: Path) -> list[str]:
    """One id per line; blank lines and ``#`` comments are ignored, duplicates dropped."""
    ids: list[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        pid = line.split("#", 1)[0].strip()
        if pid and pid not in ids:
            ids.append(pid)
    return ids


def fetch_metadata(ids: list[str], data_dir: Path, source: str = "auto") -> tuple[list[PaperMeta], list[str], str]:
    """(papers in seed order, ids nobody knows, note on what happened).

    ``source``: "s2", "arxiv", or "auto" (Semantic Scholar first, arXiv for whatever is missing).
    """
    raw_dir = data_dir / "raw"
    by_id: dict[str, PaperMeta] = {}
    note = ""
    if source in ("s2", "auto"):
        try:
            raws = semantic_scholar.fetch_batch_raw(ids, raw_dir=raw_dir)
            for seed, raw in zip(ids, raws):
                if raw:
                    by_id[seed] = semantic_scholar.to_meta(raw)
        except (semantic_scholar.SemanticScholarError, httpx.HTTPError) as exc:
            if source == "s2":
                raise
            note = f"Semantic Scholar unavailable ({str(exc)[:120]}); used the arXiv API instead."
    if source in ("arxiv", "auto"):
        missing = [i for i in ids if i not in by_id and semantic_scholar.to_s2_id(i).startswith("ARXIV:")]
        if missing:
            for meta in arxiv.fetch_meta(missing, raw_dir=raw_dir):
                for seed in missing:
                    if arxiv.bare_id(seed) == meta.arxiv_id:
                        by_id[seed] = meta
    metas, seen = [], set()
    for seed in ids:
        meta = by_id.get(seed)
        if meta and meta.paper_id not in seen:  # two seed ids can name one paper (v1 and v2)
            seen.add(meta.paper_id)
            metas.append(meta)
    return metas, [i for i in ids if i not in by_id], note


def grobid_alive(url: str = "") -> bool:
    try:
        return httpx.get(f"{url or config.GROBID_URL}/api/isalive", timeout=5).status_code == 200
    except httpx.HTTPError:
        return False


def parse_one(meta: PaperMeta, data_dir: Path, parser: str = "grobid") -> tuple[ParsedPaper, str]:
    """(ParsedPaper, how it was parsed): "grobid", "pdf_text", "pdf_text (grobid failed)" or "abstract"."""
    if meta.abstract_only or not meta.pdf_path:
        return grobid_client.from_abstract(meta), "abstract"
    pdf = Path(meta.pdf_path)
    how = parser
    parsed = None
    if parser == "grobid":
        try:
            parsed = grobid_client.parse_pdf(meta.paper_id, pdf, tei_dir=data_dir / "tei")
        except (httpx.HTTPError, SyntaxError) as exc:  # ET.ParseError is a SyntaxError
            how = f"pdf_text (grobid failed: {type(exc).__name__})"
    if parsed is None:
        parsed = pdf_text.parse_pdf(meta.paper_id, pdf)
        how = how if how.startswith("pdf_text") else "pdf_text"
    sections = dict(parsed.sections)
    if "abstract" not in sections and meta.abstract:
        sections = {"abstract": meta.abstract, **sections}

    method = sections.get("method", "")
    figs: list[Path] = []
    try:
        pages = figures.find_pages(pdf, [method.split("\n", 1)[0]]) if method else []
        figs = figures.extract_figures(pdf, data_dir / "figures", pages=pages or None)
    except Exception as exc:  # a figure we cannot read must not cost us the paper's text
        how += f"; figures failed: {type(exc).__name__}"
    return parsed.model_copy(update={"sections": sections, "figure_paths": [str(p) for p in figs]}), how


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--seeds", type=Path, default=Path("data/seed_ids.txt"))
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--limit", type=int, default=None, help="only the first N seed ids")
    ap.add_argument("--meta", choices=["auto", "s2", "arxiv"], default="auto", help="metadata source")
    ap.add_argument("--parser", choices=["auto", "grobid", "pdf"], default="auto")
    ap.add_argument("--no-parse", action="store_true", help="stop after downloading PDFs")
    args = ap.parse_args()

    ids = read_seed_ids(args.seeds)[: args.limit]
    try:
        metas, unknown, note = fetch_metadata(ids, args.data_dir, args.meta)
    except (semantic_scholar.SemanticScholarError, httpx.HTTPError) as exc:
        raise SystemExit(f"Could not fetch metadata ({type(exc).__name__}: {str(exc)[:200]}). "
                         "Check the network connection and run the same command again.")
    if note:
        print(note)
    failures: dict[str, str] = {}
    metas = arxiv.download_all(metas, args.data_dir / "pdfs", failures=failures)
    (args.data_dir / "papers.json").write_text(
        json.dumps([m.model_dump() for m in metas], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"{len(metas)}/{len(ids)} papers found, {sum(m.abstract_only for m in metas)} abstract-only")
    if unknown:
        print("not found anywhere (check the ids):", ", ".join(unknown))
    if failures:
        print("PDF download failed (re-run to retry):", ", ".join(failures))
    report = {"seed_ids": len(ids), "papers": len(metas), "unknown_ids": unknown,
              "download_failures": failures, "metadata_note": note, "parsed": {}}
    if not args.no_parse:
        parser = args.parser
        if parser == "auto":
            parser = "grobid" if grobid_alive() else "pdf"
            if parser == "pdf":
                print(f"GROBID is not answering at {config.GROBID_URL}: using the built-in PDF parser.")
        weak = []
        for meta in metas:
            parsed, how = parse_one(meta, args.data_dir, "grobid" if parser == "grobid" else "pdf_text")
            grobid_client.save_parsed(parsed, args.data_dir / "parsed")
            report["parsed"][meta.paper_id] = {"how": how, "sections": list(parsed.sections),
                                               "chars": sum(map(len, parsed.sections.values()))}
            if how != "abstract" and "full_text" in parsed.sections:
                weak.append(meta.paper_id)
        print(f"parsed {len(metas)} papers -> {args.data_dir / 'parsed'}")
        if weak:
            print("no method/experiments headings found (full_text fallback), check by eye:", ", ".join(weak))
    (args.data_dir / "ingest_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
