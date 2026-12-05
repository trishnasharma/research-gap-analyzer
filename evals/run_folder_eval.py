"""Score one orchestrator run and write <run>/evals.json, which fills the dashboard's Results tab (owner: Person C).

    python -m evals.run_folder_eval data/runs/<run-id>

What it measures (only what the run folder and the golden set allow; missing pieces are reported as "—"):
- extraction F1 on the labeled golden papers in this run: **without** the verifier (extract/ records)
  and **with** it (verify/ records). The difference is what the verifier buys. Reported two ways:
  strict wording (exact / fuzzy string match) and paraphrase-aware (a model pairs items that state the
  same thing, evals/semantic_match.py; cached in <run>/eval_cache, so re-scoring is free).
- architecture: was the right base model identified (vs the golden label), was a config found (paper or
  Hugging Face), and do the numbers the paper itself states match the HF config (numbers filled from HF
  are not counted, that would be circular)
- quotes grounded, items the verifier dropped / flagged, judge verdicts, cost and time per paper
- judge vs human, and peer ratings, once those files exist in <run>/human/ (see evals/human/README.md)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Optional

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


def provenance(g: ArchitectureGraph) -> dict:
    """Where the base model's numbers came from (the arch pass's 'base_model' node), or {} for older graphs."""
    node = next((n for n in g.nodes if n.id == "base_model"), None)
    return {p.key: p.value for p in node.params} if node else {}


def _stated(g: ArchitectureGraph) -> Optional[set[str]]:
    prov = provenance(g)
    if not prov:
        return None                                  # older graph: every number came from the model
    return {f for f in prov.get("stated_in_paper", "").split(",") if f and f != "-"}


def base_model_accuracy(graphs: list[ArchitectureGraph], configs: dict) -> dict:
    """Share of base-model numbers (layers, heads, kv heads, hidden size) the paper states that match HF.
    Numbers the arch pass filled from the HF config itself are skipped."""
    from app.extract import hf_config
    hits = total = 0
    per_paper, no_config = [], []
    for g in graphs:
        bm = g.base_model
        if bm is None:
            continue
        stated = _stated(g)
        fields = {f: h for f, h in ARCH_FIELDS.items() if stated is None or f in stated}
        ref, cfg = find_config(bm.name, configs)
        if cfg is None:
            found = hf_config.lookup(bm.name)          # repo reference + configs cached by earlier runs
            if found:
                ref, cfg = found[0], {h: found[1][f] for f, h in ARCH_FIELDS.items() if found[1].get(f) is not None}
        if cfg is None:
            no_config.append({"paper_id": g.paper_id, "model": bm.name})
            continue
        rows = [(f, getattr(bm, f), cfg[h]) for f, h in fields.items() if getattr(bm, f) is not None and h in cfg]
        ok = sum(a == b for _, a, b in rows)
        hits, total = hits + ok, total + len(rows)
        per_paper.append({"paper_id": g.paper_id, "model": ref, "checked": len(rows),
                          "mismatches": [f"{f}: {a} vs {b}" for f, a, b in rows if a != b]})
    return {"accuracy": hits / total if total else None, "checked": total, "per_paper": per_paper,
            "no_config": no_config}


def golden_model(gold: dict) -> Optional[str]:
    for n in (gold.get("architecture") or {}).get("nodes", []):
        if n.get("type") == "embedding":
            for p in n.get("params", []):
                if p.get("key") == "model":
                    return p.get("value")
    return None


def same_model(a: str, b: str) -> bool:
    """'Mistral-7B-Instruct-v0.2' names the same base model as 'Mistral-7B-Instruct'; '-hf', case, dashes ignored."""
    from app.extract.hf_config import key
    ka, kb = key(a), key(b)
    return ka == kb or (min(len(ka), len(kb)) >= 6 and (ka.startswith(kb) or kb.startswith(ka)))


def base_model_identification(graphs: list[ArchitectureGraph], golden: dict[str, dict]) -> dict:
    """Did the arch pass pick the golden base model, and did it end up with a full config?"""
    rows = []
    for g in graphs:
        pred = (g.base_model.name if g.base_model else provenance(g).get("model"))
        gold = golden_model(golden[g.paper_id]) if g.paper_id in golden else None
        rows.append({"paper_id": g.paper_id, "predicted": pred, "golden": gold,
                     "correct": (bool(pred) and same_model(pred, gold)) if gold else None,
                     "config": provenance(g).get("config_source") or ("model" if g.base_model else "none"),
                     "complete": g.base_model is not None})
    judged = [r for r in rows if r["correct"] is not None]
    return {"identified": sum(r["correct"] for r in judged), "judged": len(judged),
            "complete": sum(r["complete"] for r in rows), "graphs": len(rows), "per_paper": rows}


def _records(run_dir: Path, stage: str) -> dict[str, PaperRecord]:
    out = {}
    for p in sorted((run_dir / stage).glob("*.json")):
        r = PaperRecord(**_read(p)["record"])
        out[r.paper_id] = r
    return out


def _f1(preds: dict[str, PaperRecord], golden: dict[str, dict], matcher=None) -> dict | None:
    gold = {pid: g for pid, g in golden.items() if pid in preds}
    if not gold:
        return None
    counts, _ = evaluate(preds, gold, skip_needs_review=True, matcher=matcher)
    return {"papers": len(gold), "ALL": round(counts["ALL"].f1, 3),
            **{f: round(c.f1, 3) for f, c in counts.items() if f != "ALL"}}


def evaluate_run(run_dir: Path, golden_dir: Path = GOLDEN_DIR, provider=None) -> dict:
    """provider: an LLMProvider for paraphrase matching (None: only answers already cached are used)."""
    from evals.semantic_match import SemanticMatcher
    s = _read(run_dir / "summary.json") or {}
    golden = load_golden(golden_dir)
    ext, ver = _records(run_dir, "extract"), _records(run_dir, "verify")
    without, with_v = _f1(ext, golden), _f1(ver, golden)                       # strict wording
    matcher = SemanticMatcher(provider, run_dir / "eval_cache" / "semantic")
    para_without, para_with = _f1(ext, golden, matcher), _f1(ver, golden, matcher)
    if not matcher.calls and not any((run_dir / "eval_cache" / "semantic").glob("*.json")):
        para_without = para_with = None                                    # nothing to add without a model
    graphs = [ArchitectureGraph(**d["arch"]) for p in sorted((run_dir / "extract").glob("*.json"))
              if (d := _read(p)) and d.get("arch")]
    arch = base_model_accuracy(graphs, _read(HF_CONFIGS) or {})
    ident = base_model_identification(graphs, golden)
    verified = [_read(p) for p in sorted((run_dir / "verify").glob("*.json"))]
    dropped_second = sum(1 for v in verified for d in v.get("dropped", []) if d["reason"].startswith("second model"))
    flags = sum(len(v.get("flags", [])) for v in verified)
    report = _read(run_dir / "judge_report.json") or []
    verdicts = {k: sum(r.get("verdict") == k for r in report) for k in ("supported", "partly", "unsupported")}
    usage = s.get("usage", {})
    n = s.get("papers_in") or 0
    seconds = sum((st.get("seconds") or 0) for st in s.get("stages", {}).values())
    calls = [json.loads(line) for line in (run_dir / "usage.jsonl").read_text(encoding="utf-8").splitlines()
             if line.strip()] if (run_dir / "usage.jsonl").exists() else []
    total_cost = sum(c.get("cost_usd") or 0 for c in calls) if calls else usage.get("cost_usd")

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

    n_lab = (with_v or without or {}).get("papers", 0)
    rows = [
        {"metric": f"Extraction F1, paraphrase-aware ({n_lab} labeled paper(s))",
         "ours": f"{para_with['ALL']:.2f}" if para_with else "—", "baseline": "—"},
        {"metric": f"Extraction F1, strict wording ({n_lab} labeled paper(s))",
         "ours": f"{with_v['ALL']:.2f}" if with_v else "—", "baseline": "—"},
        {"metric": "F1 without → with verifier" + (" (paraphrase-aware)" if para_with else ""),
         "ours": (f"{para_without['ALL']:.2f} → {para_with['ALL']:.2f}" if para_without and para_with else
                  f"{without['ALL']:.2f} → {with_v['ALL']:.2f}" if without and with_v else "—"), "baseline": "—"},
        {"metric": f"Base model identified (vs golden, {ident['judged']} labeled)",
         "ours": f"{ident['identified']} / {ident['judged']}" if ident["judged"] else "—", "baseline": "—"},
        {"metric": "Base-model config complete (paper + Hugging Face)",
         "ours": f"{ident['complete']} / {ident['graphs']}" if ident["graphs"] else "—", "baseline": "—"},
        {"metric": f"Numbers stated in the paper vs HF configs ({arch['checked']} checked)",
         "ours": pct(arch["accuracy"]), "baseline": "—"},
        {"metric": "Quotes found in the paper", "ours": f"{s['grounded_pct']}%" if s.get("grounded_pct") is not None else "—",
         "baseline": "no quotes"},
        {"metric": "Datasets dropped / flagged by the second model", "ours": f"{dropped_second} / {flags}", "baseline": "—"},
        {"metric": "Gap cards: judge supported / partly / unsupported",
         "ours": " / ".join(str(verdicts[k]) for k in verdicts) if report else "—", "baseline": "not judged"},
        {"metric": "Gaps produced", "ours": str(s.get("gap_cards", "—")), "baseline": str(s.get("baseline_gaps", "—"))},
        {"metric": "Cost per paper (every call in the run folder, reruns included)",
         "ours": f"${total_cost / n:.4f}" if n and total_cost is not None else "—", "baseline": "—"},
        {"metric": "Run time, last invocation (sum of stages; cached stages take ~0 s)",
         "ours": f"{seconds / 60:.1f} min" if seconds else "—", "baseline": "—"},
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
              "detail": {"f1_without_verifier": without, "f1_with_verifier": with_v,
                         "f1_paraphrase_without_verifier": para_without, "f1_paraphrase_with_verifier": para_with,
                         "semantic_matching": {"calls": matcher.calls, "cost_usd": round(matcher.cost_usd, 4)},
                         "base_model_identification": ident, "architecture": arch,
                         "judge_verdicts": verdicts, "human": human}}
    (run_dir / "evals.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--golden", type=Path, default=GOLDEN_DIR)
    ap.add_argument("--semantic-model", help="model for paraphrase matching (needs ANTHROPIC_API_KEY); "
                    "without it only cached matches are used")
    args = ap.parse_args(argv)
    provider = None
    if args.semantic_model:
        from app.providers.anthropic_provider import AnthropicProvider
        provider = AnthropicProvider(args.semantic_model)
    r = evaluate_run(args.run, args.golden, provider)
    width = max(len(x["metric"]) for x in r["results"])
    print(f"{'metric':<{width}}  ours  |  baseline")
    for x in r["results"]:
        print(f"{x['metric']:<{width}}  {x['ours']}  |  {x['baseline']}")
    print(f"\nWrote {args.run / 'evals.json'} (the dashboard's Results tab reads it)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
