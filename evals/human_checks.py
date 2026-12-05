"""The two human checks in the report (owner: Person C). Humans validate once; the pipeline never waits on them.

1. Judge vs. human: does the automatic judge agree with people about whether a gap card is backed by its quotes?

    python -m evals.human_checks judge-sheet data/runs/<run>            # writes a blank CSV to fill in
    python -m evals.human_checks judge-agreement data/runs/<run> sheet.csv

   The sheet shows each gap card's claim and quotes, NOT the judge's verdict (so the human isn't
   anchored). Fill `your_verdict` with supported / partly / unsupported. Output: accuracy and Cohen's kappa.

2. Peer ratings (the research question): are our gap cards more useful, specific and better evidenced
   than one prompt over the same abstracts?

    python -m evals.human_checks peer-form data/runs/<run> --per-system 8   # form.csv + key.json
    python -m evals.human_checks peer-score key.json rater1.csv rater2.csv ...

   The form mixes N of our cards with N baseline gaps in random order under neutral ids (G01, G02, ...).
   Raters score each on 1-5 for usefulness, specificity and evidence. key.json (which id came from which
   system) stays with you until the scores are in.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.judge import agreement  # noqa: E402

VERDICTS = ("supported", "partly", "unsupported")
CRITERIA = ("usefulness", "specificity", "evidence")


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _stage_output(run_dir: Path, stage: str):
    data = _read(run_dir / f"{stage}.json")
    return None if not data or data.get("skipped") else data.get("output")


# ---------- 1. judge vs human ----------

def judge_sheet(run_dir: Path, out: Path, n: int = 30, seed: int = 0) -> int:
    """Every card the judge saw (synthesize output, before the judge dropped any), up to n, shuffled."""
    cards = _stage_output(run_dir, "synthesize") or []
    rng = random.Random(seed)
    rng.shuffle(cards)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gap_id", "claim", "quotes", "your_verdict", "notes"])
        for c in cards[:n]:
            quotes = "\n".join(f"[{i}] ({e['paper_id']}) {e['quote']}" for i, e in enumerate(c["evidence"]))
            w.writerow([c["gap_id"], c["claim"], quotes, "", ""])
    return min(n, len(cards))


def read_human_verdicts(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        v = (r.get("your_verdict") or "").strip().lower()
        if v:
            if v not in VERDICTS:
                raise ValueError(f"{r['gap_id']}: verdict '{v}' is not one of {VERDICTS}")
            out[r["gap_id"]] = v
    return out


def judge_agreement(run_dir: Path, sheet: Path) -> dict:
    report = _read(run_dir / "judge_report.json") or []
    return agreement(report, read_human_verdicts(sheet))


# ---------- 2. peer ratings ----------

def peer_form(run_dir: Path, out_dir: Path, per_system: int = 8, seed: int = 0) -> tuple[Path, Path]:
    cards = sorted(_stage_output(run_dir, "judge") or _stage_output(run_dir, "synthesize") or [],
                   key=lambda c: -c["confidence"])[:per_system]
    full = _read(run_dir / "baseline_full.json")
    baseline = (full or {}).get("gaps") or [{"claim": c, "why": ""} for c in (_stage_output(run_dir, "baseline") or [])]
    baseline = baseline[:per_system]
    items = [{"system": "ours", "gap": c["claim"],
              "support": " | ".join(f"({e['paper_id']}) \"{e['quote']}\"" for e in c["evidence"])} for c in cards]
    items += [{"system": "baseline", "gap": g["claim"], "support": g.get("why", "")} for g in baseline]
    random.Random(seed).shuffle(items)
    out_dir.mkdir(parents=True, exist_ok=True)
    form, key = out_dir / "peer_form.csv", out_dir / "peer_key.json"
    with form.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "gap", "support given", *CRITERIA, "comment"])
        for i, it in enumerate(items, 1):
            w.writerow([f"G{i:02d}", it["gap"], it["support"] or "(none given)", "", "", "", ""])
    key.write_text(json.dumps({f"G{i:02d}": it["system"] for i, it in enumerate(items, 1)}, indent=2),
                   encoding="utf-8")
    return form, key


def peer_score(key_path: Path, responses: list[Path]) -> dict:
    """Mean 1-5 score per system and criterion over all raters, and how often ours beat the baseline
    per rater (mean of their 'ours' scores vs mean of their 'baseline' scores)."""
    key = json.loads(key_path.read_text(encoding="utf-8"))
    scores = {s: {c: [] for c in CRITERIA} for s in ("ours", "baseline")}
    wins = {c: 0 for c in CRITERIA}
    for path in responses:
        per_rater = {s: {c: [] for c in CRITERIA} for s in scores}
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                system = key.get(row["id"])
                for c in CRITERIA:
                    v = (row.get(c) or "").strip()
                    if system and v:
                        x = int(v)
                        if not 1 <= x <= 5:
                            raise ValueError(f"{path.name} {row['id']}: {c} = {x}, must be 1-5")
                        scores[system][c].append(x)
                        per_rater[system][c].append(x)
        for c in CRITERIA:
            if per_rater["ours"][c] and per_rater["baseline"][c]:
                wins[c] += mean(per_rater["ours"][c]) > mean(per_rater["baseline"][c])
    return {"raters": len(responses),
            "mean": {s: {c: round(mean(v), 2) if v else None for c, v in d.items()} for s, d in scores.items()},
            "n_scores": {s: {c: len(v) for c, v in d.items()} for s, d in scores.items()},
            "raters_preferring_ours": wins}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("judge-sheet"); a.add_argument("run", type=Path); a.add_argument("--n", type=int, default=30)
    a.add_argument("--out", type=Path)
    b = sub.add_parser("judge-agreement"); b.add_argument("run", type=Path); b.add_argument("sheet", type=Path)
    c = sub.add_parser("peer-form"); c.add_argument("run", type=Path); c.add_argument("--per-system", type=int, default=8)
    c.add_argument("--out", type=Path)
    d = sub.add_parser("peer-score"); d.add_argument("key", type=Path); d.add_argument("responses", type=Path, nargs="+")
    args = ap.parse_args(argv)

    if args.cmd == "judge-sheet":
        out = args.out or args.run / "human" / "judge_sheet.csv"
        print(f"{judge_sheet(args.run, out, args.n)} cards -> {out}  (fill in your_verdict)")
    elif args.cmd == "judge-agreement":
        r = judge_agreement(args.run, args.sheet)
        print(f"Judge vs human on {r['n']} cards: agreement {r['accuracy']}, Cohen's kappa {r['kappa']}")
    elif args.cmd == "peer-form":
        form, key = peer_form(args.run, args.out or args.run / "human", args.per_system)
        print(f"Form for raters: {form}\nKey (keep it to yourself until scoring): {key}")
    else:
        r = peer_score(args.key, args.responses)
        print(json.dumps(r, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
