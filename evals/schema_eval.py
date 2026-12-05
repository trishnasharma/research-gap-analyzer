"""How many of the hand-written KV fields did the schema agent rediscover? (owner: Person C)

    python -m evals.schema_eval data/runs/<run_id>/schema.json

Each reference facet (evals/reference_schema_kv.json) counts as found when a proposed facet's
name or description contains one of its keywords. Matching is one-to-one, so one broad facet can't
cover several reference fields. A rough check: read the unmatched facets by eye too, because the
agent may propose useful axes the team didn't think of.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.schema_agent import FacetSpec, TopicSchema  # noqa: E402

REFERENCE = ROOT / "evals" / "reference_schema_kv.json"


def _text(f: FacetSpec) -> str:
    return f"{f.name.replace('_', ' ')} {f.name} {f.description}".lower()


def schema_recall(schema: TopicSchema, reference: dict) -> dict:
    """Returns {"recall", "matched": {ref: proposed}, "missed": [...], "extra": [...]}."""
    proposed = list(schema.facets)
    matched: dict[str, str] = {}
    for ref in reference["facets"]:
        hit = next((f for f in proposed if any(k in _text(f) for k in ref["keywords"])), None)
        if hit:
            matched[ref["name"]] = hit.name
            proposed.remove(hit)
    names = [r["name"] for r in reference["facets"]]
    return {"recall": len(matched) / len(names) if names else 0.0, "matched": matched,
            "missed": [n for n in names if n not in matched], "extra": [f.name for f in proposed]}


def load_schema(path: Path) -> TopicSchema:
    data = json.loads(path.read_text(encoding="utf-8"))
    return TopicSchema(**data.get("output", data))     # accepts the orchestrator's schema.json


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("schema", type=Path, help="schema.json from a run folder")
    ap.add_argument("--reference", type=Path, default=REFERENCE)
    args = ap.parse_args(argv)
    r = schema_recall(load_schema(args.schema), json.loads(args.reference.read_text(encoding="utf-8")))
    print(f"Reference fields found: {len(r['matched'])}/{len(r['matched']) + len(r['missed'])} "
          f"({r['recall']:.0%})")
    for ref, got in r["matched"].items():
        print(f"  found   {ref:<20} as {got}")
    for ref in r["missed"]:
        print(f"  missed  {ref}")
    for name in r["extra"]:
        print(f"  extra   {name} (not in the reference: check by eye)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
