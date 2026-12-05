"""Score one orchestrator run and write <run>/evals.json, which fills the dashboard's Results tab (owner: Person C).

    python -m evals.run_folder_eval data/runs/<run-id>

What it measures (only what the run folder and the golden set allow; missing pieces are reported as "—"):
- extraction F1 on the labeled golden papers in this run: **without** the verifier (extract/ records)
  and **with** it (verify/ records). The difference is what the verifier buys.
- architecture accuracy: base-model numbers the architecture pass extracted vs Hugging Face configs
- quotes grounded, items the verifier dropped / flagged, judge verdicts, cost and time per paper
- judge vs human, and peer ratings, once those files exist in <run>/human/ (see evals/human/README.md)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.schemas import ArchitectureGraph, PaperRecord  # noqa: E402
from evals import metrics  # noqa: E402
from evals.run_eval import GOLDEN_DIR, evaluate, load_golden  # noqa: E402

HF_CONFIGS = ROOT / "evals" / "hf_configs.json"
ARCH_FIELDS = {"n_layers": "num_hidden_layers", "n_heads": "num_attention_heads",
               "n_kv_heads": "num_key_value_heads", "hidden_size": "hidden_size"}


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower().replace("-hf", ""))


def find_config(name: str, configs: dict) -> tuple[str, dict] | tuple[None, None]:
    k = _key(name)
    for ref, cfg in configs.items():
        if isinstance(cfg, dict) and _key(ref) == k:
            return ref, cfg
    return None, None


def base_model_accuracy(graphs: list[ArchitectureGraph], configs: dict) -> dict:
    """Share of extracted base-model numbers (layers, heads, kv heads, hidden size) that match HF."""
    hits = total = 0
    per_paper, no_config = [], []
    for g in graphs:
        bm = g.base_model
        if bm is None:
            continue
        ref, cfg = find_config(bm.name, configs)
        if cfg is None:
            no_config.append({"paper_id": g.paper_id, "model": bm.name})
            continue
        rows = [(f, getattr(bm, f), cfg[h]) for f, h in ARCH_FIELDS.items() if getattr(bm, f) is not None and h in cfg]
        ok = sum(a == b for _, a, b in rows)
        hits, total = hits + ok, total + len(rows)
        per_paper.append({"paper_id": g.paper_id, "model": ref, "checked": len(rows),
                          "mismatches": [f"{f}: {a} vs {b}" for f, a, b in rows if a != b]})
    return {"accuracy": hits / total if total else None, "checked": total, "per_paper": per_paper,
            "no_config": no_config}


def _records(run_dir: Path, stage: str) -> dict[str, PaperRecord]:
    out = {}
    for p in sorted((run_dir / stage).glob("*.json")):
        r = PaperRecord(**_read(p)["record"])
        out[r.paper_id] = r
    return out


def _f1(preds: dict[str, PaperRecord], golden: dict[str, dict]) -> dict | None:
    gold = {pid: g for pid, g in golden.items() if pid in preds}
    if not gold:
        return None
    counts, _ = evaluate(preds, gold, skip_needs_review=True)
    return {"papers": len(gold), "ALL": round(counts["ALL"].f1, 3),
            **{f: round(c.f1, 3) for f, c in counts.items() if f != "ALL"}}


def evaluate_run(run_dir: Path, golden_dir: Path = GOLDEN_DIR) -> dict:
    s = _read(run_dir / "summary.json") or {}
    golden = load_golden(golden_dir)
    without, with_v = _f1(_records(run_dir, "extract"), golden), _f1(_records(run_dir, "verify"), golden)
    graphs = [ArchitectureGraph(**d["arch"]) for p in sorted((run_dir / "extract").glob("*.json"))
              if (d := _read(p)) and d.get("arch")]
    arch = base_model_accuracy(graphs, _read(HF_CONFIGS) or {})
    verified = [_read(p) for p in sorted((run_dir / "verify").glob("*.json"))]
    dropped_second = sum(1 for v in verified for d in v.get("dropped", []) if d["reason"].startswith("second model"))
    flags = sum(len(v.get("flags", [])) for v in verified)
    report = _read(run_dir / "judge_report.json") or []
    verdicts = {k: sum(r.get("verdict") == k for r in report) for k in ("supported", "partly", "unsupported")}
    usage = s.get("usage", {})
    n = s.get("papers_in") or 0
    seconds = sum((st.get("seconds") or 0) for st in s.get("stages", {}).values())

    human = {}
    sheet = run_dir / "human" / "judge_sheet.csv"
    if sheet.exists():
        from evals.human_checks import judge_agreement
        try:
            human["judge"] = judge_agreement(run_dir, sheet)
        except ValueError as e:
            human["judge_error"] = str(e)
    key, responses = run_dir / "human" / "peer_key.json", sorted((run_dir / "human").glob("rater*.csv"))
    if key.exists() and responses:
        from evals.human_checks import peer_score
        human["peer"] = peer_score(key, responses)

    def pct(x):
        return f"{x:.0%}" if x is not None else "—"

    rows = [
        {"metric": f"Extraction F1, golden set ({(with_v or without or {}).get('papers', 0)} labeled paper(s) in this run)",
         "ours": f"{with_v['ALL']:.2f}" if with_v else "—", "baseline": "—"},
        {"metric": "F1 without → with verifier",
         "ours": f"{without['ALL']:.2f} → {with_v['ALL']:.2f}" if without and with_v else "—", "baseline": "—"},
        {"metric": f"Base-model numbers vs HF configs ({arch['checked']} checked)", "ours": pct(arch["accuracy"]),
         "baseline": "—"},
        {"metric": "Quotes found in the paper", "ours": f"{s['grounded_pct']}%" if s.get("grounded_pct") is not None else "—",
         "baseline": "no quotes"},
        {"metric": "Datasets dropped / flagged by the second model", "ours": f"{dropped_second} / {flags}", "baseline": "—"},
        {"metric": "Gap cards: judge supported / partly / unsupported",
         "ours": " / ".join(str(verdicts[k]) for k in verdicts) if report else "—", "baseline": "not judged"},
        {"metric": "Gaps produced", "ours": str(s.get("gap_cards", "—")), "baseline": str(s.get("baseline_gaps", "—"))},
        {"metric": "Cost per paper", "ours": f"${usage['cost_usd'] / n:.4f}" if n and usage.get("cost_usd") is not None else "—",
         "baseline": "—"},
        {"metric": "Run time (sum of stages)", "ours": f"{seconds / 60:.1f} min" if seconds else "—", "baseline": "—"},
    ]
    if "judge" in human:
        j = human["judge"]
        rows.append({"metric": f"Judge vs human ({j['n']} cards)",
                     "ours": f"{pct(j['accuracy'])}, κ = {j['kappa']}" if j["n"] else "—", "baseline": "—"})
    if "peer" in human:
        m = human["peer"]["mean"]
        for c in ("usefulness", "specificity", "evidence"):
            rows.append({"metric": f"Peer rating: {c} (1–5, {human['peer']['raters']} raters)",
                         "ours": str(m["ours"][c]), "baseline": str(m["baseline"][c])})

    result = {"run": run_dir.name, "tier": s.get("tier"), "results": rows,
              "detail": {"f1_without_verifier": without, "f1_with_verifier": with_v, "architecture": arch,
                         "judge_verdicts": verdicts, "human": human}}
    (run_dir / "evals.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--golden", type=Path, default=GOLDEN_DIR)
    args = ap.parse_args(argv)
    r = evaluate_run(args.run, args.golden)
    width = max(len(x["metric"]) for x in r["results"])
    print(f"{'metric':<{width}}  ours  |  baseline")
    for x in r["results"]:
        print(f"{x['metric']:<{width}}  {x['ours']}  |  {x['baseline']}")
    print(f"\nWrote {args.run / 'evals.json'} (the dashboard's Results tab reads it)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
