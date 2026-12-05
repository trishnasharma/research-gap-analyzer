"""Compare predictions with the golden set and print tables (owner: Person C). No API calls.

Examples (from the repo root, Windows or WSL):
    python -m evals.run_eval --check-golden
    python -m evals.run_eval --pred data/extractions/
    python -m evals.run_eval --pred preds.json --fuzzy on --skip-needs-review
    python -m evals.run_eval --arch fixtures/arch_graphs_kv.json

--pred takes a JSON file (one PaperRecord, a list of them, or {paper_id: record}) or a folder of JSON files.
--arch takes a JSON list of ArchitectureGraphs; their base-model numbers are checked against
evals/hf_configs.json. Without --pred and --arch, the fixture graphs are checked.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.schemas import ArchitectureGraph, PaperRecord  # noqa: E402
from evals import metrics  # noqa: E402

GOLDEN_DIR = ROOT / "evals" / "golden"
HF_CONFIGS = ROOT / "evals" / "hf_configs.json"
FIXTURE_ARCH = ROOT / "fixtures" / "arch_graphs_kv.json"


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def is_placeholder(gold: dict) -> bool:
    """True for golden files not scored yet: any _meta.status other than "reviewed" ("placeholder",
    "draft", ...). A file without a status (older format, tests) counts as reviewed."""
    status = str(gold.get("_meta", {}).get("status", "")).strip().lower()
    return bool(status) and status != "reviewed"


def load_golden(golden_dir: Path = GOLDEN_DIR, include_placeholders: bool = False) -> dict[str, dict]:
    """paper_id -> raw golden dict (raw, so needs_review flags survive). Validates each as PaperRecord.
    Files not reviewed by a person yet (_meta.status "placeholder" or "draft") are left out unless
    asked for, so they never count as ground truth."""
    out = {}
    for path in sorted(golden_dir.glob("*.json")):
        data = _read(path)
        PaperRecord(**data)                      # raises if the file does not fit the schema
        if include_placeholders or not is_placeholder(data):
            out[data["paper_id"]] = data
    return out


def load_predictions(path: Path) -> dict[str, PaperRecord]:
    files = sorted(path.glob("*.json")) if path.is_dir() else [path]
    out = {}
    for f in files:
        data = _read(f)
        if isinstance(data, dict) and "paper_id" not in data:
            data = list(data.values())
        for rec in data if isinstance(data, list) else [data]:
            r = PaperRecord(**rec)
            out[r.paper_id] = r
    return out


def needs_review_count(gold: dict) -> tuple[int, int]:
    flagged = total = 0
    for field in metrics.FIELDS:
        raw = gold.get(field)
        for it in raw if isinstance(raw, list) else ([raw] if raw else []):
            total += 1
            flagged += bool(it.get("needs_review"))
    return flagged, total


SECTIONS = {"abstract", "introduction", "related_work", "method", "experiments", "results",
            "limitations", "conclusion", "appendix", "table", "figure"}
PARSED_DIR = ROOT / "data" / "parsed"


def check_quotes(gold: dict, parsed_dir: Path = PARSED_DIR) -> list[str]:
    """Problems with a golden file's evidence: quotes not found in the parsed paper text
    (same check as the pipeline) and section names that aren't the canonical ones."""
    from app.extract.quote_check import is_grounded
    path = parsed_dir / f"{gold['paper_id'].replace(':', '_')}.json"
    text = "\n\n".join(_read(path)["sections"].values()) if path.exists() else None
    problems = [] if text else [f"no parsed text at {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}: quotes not checked"]
    for field in metrics.FIELDS:
        raw = gold.get(field)
        for it in raw if isinstance(raw, list) else ([raw] if raw else []):
            ev = it.get("evidence", {})
            quote, section = ev.get("quote", ""), ev.get("section", "")
            if section and section not in SECTIONS:
                problems.append(f"{field} '{it['value']}': section '{section}' is not a canonical name")
            if quote and text and not is_grounded(quote, text):
                problems.append(f"{field} '{it['value']}': quote not found in the paper text")
    return problems


def evaluate(preds: dict[str, PaperRecord], golden: dict[str, dict], fuzzy=None,
             threshold: float = metrics.FUZZY_THRESHOLD, skip_needs_review: bool = False, matcher=None):
    """Returns (aggregated counts per field, golden ids with no prediction).
    matcher: an evals.semantic_match.SemanticMatcher; adds paraphrase matches on the free-text fields."""
    per_paper, missing = [], []
    empty = PaperRecord(paper_id="")
    for pid, gold in golden.items():
        pred = preds.get(pid)
        if pred is None:
            missing.append(pid)
            pred = empty                          # every gold value becomes a false negative
        semantic = None
        if matcher is not None and pred is not empty:
            from evals.semantic_match import values_for
            semantic = matcher.match(values_for(pred), values_for(gold, skip_needs_review))
        per_paper.append(metrics.field_prf(pred, gold, fuzzy, threshold, skip_needs_review, semantic))
    return metrics.aggregate(per_paper), missing


def format_table(rows: list[list], header: list[str]) -> str:
    cells = [header] + [[str(c) for c in r] for r in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(header))]
    line = lambda r: "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths)))
    return "\n".join([line(cells[0]), "  ".join("-" * w for w in widths)] + [line(r) for r in cells[1:]])


def prf_table(counts: dict[str, metrics.Counts]) -> str:
    rows = [[f, c.tp, c.fp, c.fn, f"{c.precision:.2f}", f"{c.recall:.2f}", f"{c.f1:.2f}"]
            for f, c in counts.items()]
    return format_table(rows, ["field", "TP", "FP", "FN", "P", "R", "F1"])


def arch_table(result: dict) -> str:
    rows = [[r["paper_id"], r["model"], f"{r['accuracy']:.0%}", ", ".join(r["mismatches"]) or "-"]
            for r in result["per_paper"]]
    return format_table(rows, ["paper", "base model", "match", "mismatches"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golden", type=Path, default=GOLDEN_DIR, help="folder of golden JSON files")
    ap.add_argument("--pred", type=Path, help="predicted PaperRecords: JSON file or folder")
    ap.add_argument("--arch", type=Path, help="predicted ArchitectureGraphs (JSON list)")
    ap.add_argument("--fuzzy", choices=["auto", "on", "off"], default="auto",
                    help="auto: fuzzy only for free-text fields (default)")
    ap.add_argument("--threshold", type=float, default=metrics.FUZZY_THRESHOLD)
    ap.add_argument("--skip-needs-review", action="store_true",
                    help="ignore golden items marked needs_review")
    ap.add_argument("--check-golden", action="store_true", help="only validate the golden files")
    ap.add_argument("--parsed", type=Path, default=PARSED_DIR, help="parsed papers, for the quote check")
    args = ap.parse_args(argv)

    golden = load_golden(args.golden)
    todo = [g for g in load_golden(args.golden, include_placeholders=True).values() if is_placeholder(g)]
    print(f"Golden set: {len(golden)} labeled paper(s) in {args.golden}"
          + (f"; {len(todo)} not reviewed yet, not scored" if todo else ""))
    for g in todo:
        m = g.get("_meta", {})
        print(f"  - {g['paper_id']} ({m.get('title', '')[:50]}): {m.get('status')}, assigned to {m.get('assigned_to', '?')}")
    for pid, gold in golden.items():
        flagged, total = needs_review_count(gold)
        if flagged:
            print(f"  ! {pid}: {flagged}/{total} items still need_review")
    if args.check_golden:
        print("All golden files load as PaperRecord.")
        bad = 0
        for pid, gold in golden.items():
            problems = check_quotes(gold, args.parsed)
            bad += len(problems)
            for msg in problems:
                print(f"  x {pid}: {msg}")
        print("Quotes and sections: " + ("all OK" if not bad else f"{bad} problem(s)"))
        return 0

    if args.pred:
        preds = load_predictions(args.pred)
        fuzzy = {"auto": None, "on": True, "off": False}[args.fuzzy]
        counts, missing = evaluate(preds, golden, fuzzy, args.threshold, args.skip_needs_review)
        print(f"\nExtraction ({len(preds)} prediction(s), matching: {args.fuzzy}, threshold {args.threshold})")
        print(prf_table(counts))
        if missing:
            print(f"No prediction for: {', '.join(missing)} (scored as all false negatives)")

    if args.arch or not args.pred:
        arch_path = args.arch or FIXTURE_ARCH
        graphs = [ArchitectureGraph(**g) for g in _read(arch_path)]
        result = metrics.arch_accuracy_all(graphs, _read(HF_CONFIGS))
        acc = "n/a" if result["accuracy"] is None else f"{result['accuracy']:.0%}"
        print(f"\nArchitecture vs. Hugging Face configs ({arch_path.name}): {acc} of checked numbers match")
        print(arch_table(result))
        if result["no_config"]:
            print(f"No reference config for: {', '.join(result['no_config'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
