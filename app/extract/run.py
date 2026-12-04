"""CLI for B2/B3/B5.

  python -m app.extract.run --txt paper.txt                 # smoke test on one plain-text paper
  python -m app.extract.run --parsed data/parsed --limit 10 # A's ParsedPaper JSONs
"""
import argparse
from pathlib import Path

from app.extract import text_pass
from app.providers.anthropic_provider import AnthropicProvider


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--txt")
    ap.add_argument("--parsed", default="data/parsed")
    ap.add_argument("--model")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    provider = AnthropicProvider(a.model) if a.model else AnthropicProvider()
    files = [Path(a.txt)] if a.txt else sorted(Path(a.parsed).glob("*.json"))[: a.limit]
    for f in files:
        text_pass.run(text_pass.load_parsed(f), provider, effort=a.effort)


if __name__ == "__main__":
    main()
