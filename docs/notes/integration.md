# Integration branch (2026-12-05)

All three branches were merged into `integration`. Merging `integration` into `main` is the same as
merging A, B and C one by one: `main` (fe5f81e, the skeleton) is an ancestor of `integration`, so
nothing on `main` is lost and nothing else needs to be resolved.

| Branch | Owner | Merged at | Merge commit |
|---|---|---|---|
| `c/architecture-view` | Person C | c89e73a | the branch `integration` started from |
| `b/part-b` | Person B | 5d209ad | 2b10383 |
| `a/data-and-verification` | Person A | 7ea58f1 | 174a9c0 |

If you push more commits to your branch, merge `integration` into your branch (or your branch into
`integration`) before the final PR, so this stays the one place where the pieces meet.

## What changed on `integration` besides the merges

- **Integration fixes** (a0c0db7): B's gap cards now use A's verified cells (`confirmed_empty`), the gap
  check gets the topic and the corpus ids, and the orchestrator passes B's `effort` argument through.
- **Schema 1.1** (cafdc46, contract change, all three please read): topic facets (`FacetSpec`,
  `TopicSchema`, `PaperFacets`) moved into `app/schemas.py`, and `Item.confidence` ("high" | "low") was
  added. See `docs/schema-change-proposal.md`.
- **Golden set** (77836c4): 7 placeholder files assigned to Person A (5 dev, 2 held out); placeholders
  are not scored. H2O is reviewed.
- **Human checks** (82c4c1c): judge-vs-human sheet and blind peer-rating form, with filled examples in
  `evals/human/examples/`.
- **Run-folder eval** (26fe93e): every run writes `evals.json`, which fills the dashboard's Results tab.
- **3D architecture view** (fb8c6e0): rotatable model with each layer's KV cache and the method's effect.

Tests: `pytest -q` passes (173 passed, 3 skipped) with no API key and no network.
