"""What the dashboard shows, from one of two sources (owner: Person C):

- `load_demo()`: DUMMY data (fixtures/demo_dashboard.json) to see the interface before a paid run.
  Every number in it is made up.
- `load_run(run_dir)`: a real orchestrator run folder (data/runs/<run-id>/), including offline
  `--fixtures` runs.

Both return a RunData, so the views don't care where the data came from.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from app.schemas import ArchitectureGraph, CoverageCell, GapCard, PaperRecord

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "fixtures" / "demo_dashboard.json"
RUNS_DIR = ROOT / "data" / "runs"          # local runs (gitignored)
RESULTS_DIR = ROOT / "results"             # exported runs kept in git (app/export_results.py)


@dataclass
class RunData:
    label: str
    is_dummy: bool
    kpis: dict                                   # papers, grounded_pct, gap_cards, cost_usd (= total_cost(run_log))
    matrices: dict[str, list[CoverageCell]]
    cards: list[GapCard]
    records: list[PaperRecord] = field(default_factory=list)
    graphs: list[ArchitectureGraph] = field(default_factory=list)
    judge_report: list[dict] = field(default_factory=list)
    results: list[dict] = field(default_factory=list)     # {"metric", "ours", "baseline"}
    run_log: list[dict] = field(default_factory=list)     # {"stage", "status", "detail", "cost_usd"}
    baseline: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)              # tier, models, topic, finished


def _cells(rows: list[dict]) -> list[CoverageCell]:
    return [CoverageCell(**c) for c in rows]


def total_cost(run_log: list[dict]) -> Optional[float]:
    """Sum of the run log's cost_usd column; None if no row has a cost."""
    costs = [r["cost_usd"] for r in run_log if r.get("cost_usd") is not None]
    return round(sum(costs), 4) if costs else None


def load_demo(path: Path = DEMO) -> RunData:
    d = json.loads(path.read_text(encoding="utf-8"))
    kpis = {**d["kpis"], "cost_usd": total_cost(d["run_log"])}
    return RunData(label="Dummy data (not a real run)", is_dummy=True, kpis=kpis,
                   matrices={k: _cells(v) for k, v in d["matrices"].items()},
                   cards=[GapCard(**c) for c in d["gap_cards"]], judge_report=d.get("judge_report", []),
                   results=d["results"], run_log=d["run_log"], baseline=d.get("baseline", []),
                   info=d.get("info", {}))


def list_runs(runs_dir: Optional[Path] = None) -> list[Path]:
    """Run folders that finished at least once (have summary.json), newest first. By default both local
    runs (data/runs) and exported runs kept in git (results/); a local run hides an export of the same name."""
    found: dict[str, Path] = {}
    for d in [runs_dir] if runs_dir else [RUNS_DIR, RESULTS_DIR]:
        if d.exists():
            for p in d.iterdir():
                if (p / "summary.json").exists():
                    found.setdefault(p.name, p)
    return sorted(found.values(), key=lambda p: (p / "summary.json").stat().st_mtime, reverse=True)


OTHER_TOPIC = "_other"        # runs_by_topic key for runs whose topic isn't in app.topics.TOPICS


def _summary(run_dir: Path) -> dict:
    try:
        return json.loads((run_dir / "summary.json").read_text(encoding="utf-8")) or {}
    except (OSError, ValueError):
        return {}


def runs_by_topic(runs_dir: Optional[Path] = None) -> dict[str, list[Path]]:
    """Finished run folders grouped by topic slug (via find_topic on summary.json "topic"), newest
    first by summary "finished". Runs with an unknown or missing topic go under OTHER_TOPIC.
    Reads summary.json only, so it's cheap enough for every page load."""
    from app.topics import find_topic

    groups: dict[str, list[tuple[str, float, Path]]] = {}
    for p in list_runs(runs_dir):
        s = _summary(p)
        t = find_topic(s.get("topic"))
        key = (s.get("finished") or "", (p / "summary.json").stat().st_mtime, p)
        groups.setdefault(t.slug if t else OTHER_TOPIC, []).append(key)
    return {slug: [p for *_, p in sorted(rows, reverse=True)] for slug, rows in groups.items()}


def run_card(run_dir: Path) -> dict:
    """Headline numbers for a topic card: papers, gap_cards, cost_usd (run log total), finished."""
    s = _summary(run_dir)
    costs = _stage_costs(run_dir)
    cost = round(sum(costs.values()), 4) if costs else (s.get("usage") or {}).get("cost_usd")
    return {"run": run_dir.name, "papers": s.get("papers_in"), "gap_cards": s.get("gap_cards"),
            "cost_usd": cost, "finished": s.get("finished")}


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _output(run_dir: Path, stage: str):
    """A whole-corpus stage's output, or None if it was skipped / never ran."""
    data = _read(run_dir / f"{stage}.json")
    return None if not data or data.get("skipped") else data.get("output")


def _stage_costs(run_dir: Path) -> dict[str, float]:
    costs: dict[str, float] = {}
    path = run_dir / "usage.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            costs[row["stage"]] = costs.get(row["stage"], 0.0) + (row.get("cost_usd") or 0.0)
    return costs


def load_run(run_dir: Path) -> RunData:
    s = _read(run_dir / "summary.json") or {}
    usage = s.get("usage", {})

    records_out = _output(run_dir, "normalize")
    if records_out is not None:
        records = [PaperRecord(**r) for r in records_out]
    else:
        records = [PaperRecord(**_read(p)["record"]) for p in sorted((run_dir / "verify").glob("*.json"))]
    graphs = []
    for p in sorted((run_dir / "extract").glob("*.json")):
        arch = (_read(p) or {}).get("arch")
        if arch:
            graphs.append(ArchitectureGraph(**arch))

    matrices = {k: _cells(v) for k, v in (_output(run_dir, "compare") or {}).items()}
    cards_out = _output(run_dir, "judge")
    if cards_out is None:
        cards_out = _output(run_dir, "synthesize") or []
    costs = _stage_costs(run_dir)              # every call in usage.jsonl, across all invocations
    log, matched = [], set()
    for stage, st in s.get("stages", {}).items():
        detail = ", ".join(f"{k} {v}" for k, v in st.items() if k in ("done", "cached", "failed") and v)
        if st.get("reason"):
            detail = st["reason"]
        roles = [r for r in costs if r == stage or r.startswith(stage + "_")]
        matched.update(roles)
        log.append({"stage": stage, "status": st.get("status", "-"), "detail": detail,
                    "seconds": st.get("seconds"), "cost_usd": round(sum(costs[r] for r in roles), 4)})
    other = [r for r in costs if r not in matched]
    if other:                                  # calls logged under a role that isn't a stage (e.g. evals)
        log.append({"stage": "other", "status": "-", "detail": ", ".join(other), "seconds": None,
                    "cost_usd": round(sum(costs[r] for r in other), 4)})

    evals = _read(run_dir / "evals.json") or {}          # written by the eval scripts, if they ran
    results = evals.get("results", [])
    return RunData(
        label=run_dir.name, is_dummy=False,
        kpis={"papers": s.get("papers_in", len(records)), "grounded_pct": s.get("grounded_pct"),
              "gap_cards": len(cards_out),
              "cost_usd": total_cost(log) if costs else usage.get("cost_usd")},
        matrices=matrices, cards=[GapCard(**c) for c in cards_out], records=records, graphs=graphs,
        judge_report=_read(run_dir / "judge_report.json") or [], results=results, run_log=log,
        baseline=_output(run_dir, "baseline") or [],
        info={k: s.get(k) for k in ("topic", "tier", "models", "finished", "facets")},
    )


def matrix_title(name: str) -> str:
    """'technique_x_max_context' -> 'Technique × max context'."""
    left, _, right = name.partition("_x_")
    return f"{left.replace('_', ' ').capitalize()} × {right.replace('_', ' ')}" if right else name


def evidence_for(records: list[PaperRecord], paper_id: str, *values: str) -> list[tuple[str, str, str]]:
    """(value, quote, section) for each value this paper's record backs with a quote."""
    rec: Optional[PaperRecord] = next((r for r in records if r.paper_id == paper_id), None)
    if rec is None:
        return []
    pool = rec.methods + rec.datasets + (rec.kv.base_models if rec.kv else [])
    out = []
    for v in values:
        it = next((i for i in pool if i.value == v), None)
        if it:
            out.append((v, it.evidence.quote, it.evidence.section))
    return out
