"""End-to-end runner. Each step can also run on its own. Fill in as modules land.

Usage: python -m app.pipeline --topic "KV cache compression" --limit 50
"""
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", required=True)
    ap.add_argument("--limit", type=int, default=50)
    args = ap.parse_args()
    steps = [
        "1 ingest (A)", "2 parse (A)", "3 extract text + arch (B)", "4 normalize (A)",
        "5 coverage (B)", "6 verify empty cells (A)", "7 gap cards (B)",
    ]
    print(f"Topic: {args.topic!r}, limit {args.limit}")
    for s in steps:
        print(f"  [todo] {s}")


if __name__ == "__main__":
    main()
