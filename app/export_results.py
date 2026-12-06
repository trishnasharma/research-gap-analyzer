"""Copy finished runs into results/ so they can be kept in git (owner: Person C).

data/runs/ is gitignored: it holds parsed paper text and caches. This copies what the dashboard and
the report need, and nothing with a paper's full text:

    python -m app.export_results dev-50 spec-dev-50 golden-dev

Kept: summary/run info, every whole-corpus stage output (schema, normalized records, coverage matrices,
gap cards, judge, baseline), eval results, the per-call usage log, and the per-paper extraction files
(structured fields with short evidence quotes + architecture graph). Left out: parse/ (full paper text),
verify/ and facets/ (folded into normalize.json), eval_cache/.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "data" / "runs"
RESULTS_DIR = ROOT / "results"

FILES = ("summary.json", "run.json", "schema.json", "normalize.json", "compare.json", "gap_check.json",
         "synthesize.json", "judge.json", "judge_report.json", "baseline.json", "baseline_full.json",
         "evals.json", "usage.jsonl")
DIRS = ("extract",)
COMPACT = {"compare.json"}          # thousands of cells: written without indentation


def export(run_dir: Path, out_root: Path = RESULTS_DIR) -> list[Path]:
    """Copy one run; returns the files written. Replaces an earlier export of the same run."""
    if not (run_dir / "summary.json").exists():
        raise FileNotFoundError(f"{run_dir} has no summary.json (not a finished run)")
    out = out_root / run_dir.name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    written = []
    for name in FILES:
        src = run_dir / name
        if not src.exists():
            continue
        dst = out / name
        if name in COMPACT:
            dst.write_text(json.dumps(json.loads(src.read_text(encoding="utf-8")), separators=(",", ":")),
                           encoding="utf-8", newline="\n")
        else:
            dst.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
        written.append(dst)
    for d in DIRS:
        for src in sorted((run_dir / d).glob("*.json")):
            dst = out / d / src.name
            dst.parent.mkdir(exist_ok=True)
            dst.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
            written.append(dst)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("runs", nargs="+", help="run folder names under data/runs")
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = ap.parse_args()
    for name in args.runs:
        files = export(args.runs_dir / name, args.out)
        size = sum(f.stat().st_size for f in files)
        print(f"{name}: {len(files)} files, {size / 1e6:.1f} MB -> {args.out / name}")


if __name__ == "__main__":
    main()
