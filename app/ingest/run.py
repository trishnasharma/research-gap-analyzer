"""Steps 1-2 end to end: seed ids -> metadata -> PDFs -> ParsedPaper JSON (+ figures).

Usage:
    python -m app.ingest.run --seeds data/seed_ids.txt            # needs GROBID running
    python -m app.ingest.run --seeds data/seed_ids.txt --no-parse # metadata + PDFs only

Writes data/papers.json (list of PaperMeta), data/pdfs/, data/parsed/<paper_id>.json and
data/figures/. Every step is cached on disk, so re-running only does the missing work.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.ingest import arxiv, semantic_scholar
from app.parse import figures, grobid_client
from app.schemas import PaperMeta, ParsedPaper


def read_seed_ids(path: Path) -> list[str]:
    """One id per line; blank lines and ``#`` comments are ignored, duplicates dropped."""
    ids: list[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        pid = line.split("#", 1)[0].strip()
        if pid and pid not in ids:
            ids.append(pid)
    return ids


def parse_one(meta: PaperMeta, data_dir: Path) -> ParsedPaper:
    """ParsedPaper for one paper, with figures for the architecture pass when there is a PDF."""
    if meta.abstract_only or not meta.pdf_path:
        return grobid_client.from_abstract(meta)
    pdf = Path(meta.pdf_path)
    parsed = grobid_client.parse_pdf(meta.paper_id, pdf, tei_dir=data_dir / "tei")
    method = parsed.sections.get("method", "")
    pages = figures.find_pages(pdf, [method.split("\n", 1)[0]]) if method else []
    figs = figures.extract_figures(pdf, data_dir / "figures", pages=pages or None)
    return parsed.model_copy(update={"figure_paths": [str(p) for p in figs]})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--seeds", type=Path, default=Path("data/seed_ids.txt"))
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--limit", type=int, default=None, help="only the first N seed ids")
    ap.add_argument("--no-parse", action="store_true", help="stop after downloading PDFs")
    args = ap.parse_args()

    ids = read_seed_ids(args.seeds)[: args.limit]
    raws = semantic_scholar.fetch_batch_raw(ids, raw_dir=args.data_dir / "raw")
    missing = [i for i, raw in zip(ids, raws) if not raw]
    metas = [semantic_scholar.to_meta(raw) for raw in raws if raw]
    metas = arxiv.download_all(metas, args.data_dir / "pdfs")
    (args.data_dir / "papers.json").write_text(
        json.dumps([m.model_dump() for m in metas], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"{len(metas)}/{len(ids)} papers found, {sum(m.abstract_only for m in metas)} abstract-only")
    if missing:
        print("not on Semantic Scholar:", ", ".join(missing))
    if args.no_parse:
        return

    weak = []
    for meta in metas:
        parsed = parse_one(meta, args.data_dir)
        grobid_client.save_parsed(parsed, args.data_dir / "parsed")
        if not meta.abstract_only and "full_text" in parsed.sections:
            weak.append(meta.paper_id)
    print(f"parsed {len(metas)} papers -> {args.data_dir / 'parsed'}")
    if weak:
        print("no method/experiments headings found (full_text fallback), check by eye:", ", ".join(weak))


if __name__ == "__main__":
    main()
