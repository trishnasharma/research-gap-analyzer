"""Person B's stages after extraction: records -> coverage matrices -> baseline -> gap cards.

  python -m app.run_partb [--model MODEL]          # reads data/extractions, data/parsed (abstracts), data/graphs
Writes data/coverage.json, data/baseline/baseline.json, data/gap_cards.json.
"""
import argparse
import json
from pathlib import Path

from app.analyze import coverage
from app.extract.text_pass import load_records
from app.normalize.synonyms import canonicalize
from app.providers.anthropic_provider import AnthropicProvider
from app.schemas import ArchitectureGraph
from app.synthesize import baseline_single_prompt, gap_cards


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--parsed", default="data/parsed")
    a = ap.parse_args()
    provider = AnthropicProvider(a.model) if a.model else AnthropicProvider()

    records = load_records()
    canon = lambda n: canonicalize(n, "entity")
    matrices = coverage.build_all(records, canon)
    Path("data").mkdir(exist_ok=True)
    Path("data/coverage.json").write_text(json.dumps(
        {k: [c.model_dump(mode="json") for c in v] for k, v in matrices.items()}, indent=2))

    abstracts = []
    for r in records:
        f = Path(a.parsed) / f"{r.paper_id.replace(':', '_')}.json"
        sections = json.loads(f.read_text()).get("sections", {}) if f.exists() else {}
        abstracts.append(f"{r.paper_id}\n{sections.get('abstract', '')}")
    baseline_single_prompt.run(abstracts, provider)

    graphs = [ArchitectureGraph.model_validate_json(p.read_text()) for p in Path("data/graphs").glob("*.json")]
    cards = gap_cards.generate(records, matrices["technique_x_dataset"], provider, graphs)
    Path("data/gap_cards.json").write_text(json.dumps([c.model_dump(mode="json") for c in cards], indent=2))
    print(f"{len(cards)} gap cards -> data/gap_cards.json")


if __name__ == "__main__":
    main()
