# Performance of the Research Gap Analyzer (2026-12-05)

How long each stage takes, what it costs, and how good the output is, measured on the real runs from
2026-12-05. Every number below is read from a run folder in `results/` (exported from `data/runs/`):
`summary.json` (stage times), `usage.jsonl` (one line per LLM call: tokens, latency, cost) and
`evals.json` (quality metrics). Re-score a run with `python -m evals.run_folder_eval results/<run>`.

| Run | Topic | Papers | What it is |
|---|---|---|---|
| `spec-dev-50` | Speculative decoding | 50 | One clean end-to-end run (the reference for timing and per-stage cost), then one rerun of normalize onward after the name merge |
| `dev-50` | KV cache compression | 50 | First full run plus four partial reruns (gap-card fixes, name merge); all calls counted |
| `golden-dev` | KV cache compression | 8 | The 8 hand-labeled papers, used for extraction F1 |
| `kv-final-50`, `spec-final-50` | both | 50 each | Final tier (Sonnet), one clean run each on 2026-12-06: see [Final tier](#final-tier-sonnet-runs-2026-12-06) |

Setup for the dev runs: `--tier dev`: Haiku 5.5 for every stage except the judge (Sonnet 5.5); 4 papers in
parallel (`--concurrency 4`); PDFs parsed with PyMuPDF; network gap search off.

## Headline numbers

| | KV cache (`dev-50`) | Speculative decoding (`spec-dev-50`) |
|---|---|---|
| Papers in / records out | 50 / 50 | 50 / 50 |
| Wall time, end to end | not measured in one piece (4 invocations) | **6.9 min** |
| LLM calls | 322 (all reruns) | 233 first pass (264 with the rerun) |
| Tokens in / out | 3.39M / 0.29M (all reruns) | 2.93M / 0.22M first pass |
| Total cost | **$0.64** (all reruns) | **$0.45** first pass ($0.52 with the rerun) |
| Cost per paper | $0.0128 (all reruns) | $0.0091 first pass |
| Quotes found in the paper | 99.8% | 99.5% |
| Gap cards (judge: supported / partly / unsupported) | 15 (7 / 8 / 0) | 15 (9 / 6 / 0) |
| Single-prompt baseline | 9 gaps, no quotes, not judged | 11 gaps, no quotes, not judged |

`dev-50` costs more because its gap-card and judge stages ran four times: three while we fixed them
(`docs/notes/gap-cards.md`) and once after the method-name merge. `spec-dev-50`'s first pass is the
cost of one clean run; its name-merge rerun added $0.064.

## Where the time goes (one clean run: `spec-dev-50`)

| Stage | Wall time | Share | LLM calls | Median call | Slowest 5% | What runs |
|---|---|---|---|---|---|---|
| parse | 0.1 s | 0% | 0 | | | read the parsed papers |
| schema | 19.4 s | 5% | 1 | 19.4 s | | schema agent proposes the comparison axes from 50 abstracts |
| extract | 157.2 s | 38% | 100 | 8.4 s (text), 3.0 s (architecture) | 10.5 s / 5.6 s | two passes per paper: facts with quotes, architecture |
| verify | 30.9 s | 7% | 50 | 2.0 s | 3.0 s | second model rechecks datasets; quote check in code |
| facets | 96.5 s | 23% | 50 | 3.2 s | 6.3 s | per-paper values for each axis, with quotes |
| normalize | 0.2 s | 0% | 0 | | | synonyms and spelling variants (code) |
| compare | 0.5 s | 0% | 0 | | | coverage matrices (code): 16,665 cells |
| gap_check | skipped | | | | | network search for gap evidence (off by default) |
| synthesize | 63.5 s | 15% | 16 | 3.2 s | 4.4 s | candidate ranking (code), limitation grouping and gap cards (LLM) |
| judge | 35.7 s | 9% | 15 | 2.1 s | 3.3 s | Sonnet rates each card against its quotes |
| baseline | 9.6 s | 2% | 1 | 9.6 s | | one-prompt comparison |
| **Total** | **413.5 s (6.9 min)** | | **233** | | | |

Observations:
- **Per-paper LLM stages are 68% of the time** (extract, verify, facets). They run 4 papers at a time:
  in extract, 592 s of call time fit into 157 s of wall time (3.8 of 4 workers busy), in verify 3.4.
  Facets only reach 1.9, and synthesize and judge run their calls one after another (call time ≈ wall
  time). Running those calls in parallel too would save about 1.5 minutes per run.
- **Everything that is pure code is under a second** (parse, normalize, compare), even with 16,665
  matrix cells. The pipeline's cost is entirely the LLM calls.
- **Throughput:** about 8 seconds of wall time per paper end to end, so 50 papers in 7 minutes.

## Where the money goes

| Stage | KV cache (`dev-50`, all reruns) | Share | Speculative decoding (`spec-dev-50`, first pass) | Share |
|---|---|---|---|---|
| extract (text) | $0.196 | 31% | $0.167 | 37% |
| extract (architecture) | $0.080 | 12% | $0.073 | 16% |
| facets | $0.089 | 14% | $0.082 | 18% |
| verify | $0.067 | 11% | $0.065 | 14% |
| judge (Sonnet) | $0.163 (46 calls, 3 runs) | 25% | $0.051 (15 calls) | 11% |
| synthesize | $0.040 (75 calls, 4 runs) | 6% | $0.009 (16 calls) | 2% |
| schema + baseline | $0.007 | 1% | $0.008 | 2% |
| **Total** | **$0.641** | | **$0.453** | |

- **Input tokens dominate:** 2.93M in vs 0.22M out for `spec-dev-50`. Each paper's text (about 21k
  tokens for speculative decoding, 26k for KV cache) is sent to three passes (text, architecture,
  facets) plus a shorter verify call: about 59k input tokens per paper in total.
- **The stronger model is used only where it matters.** Sonnet judges 15 cards for $0.05; running the
  per-paper passes on Sonnet instead of Haiku would cost several times more for the bulk of the tokens.

## Optimizations and their measured effect

| Optimization | Effect measured |
|---|---|
| Model tiers: Haiku for bulk extraction, Sonnet only for the judge | One clean 50-paper run: $0.45. There the judge is 11% of the cost for 6% of the calls. |
| Per-paper caching with `--redo` cascades | Reruns pay only for the stages that changed: the gap-card fix reran normalize onward for $0.06, the final card + judge rerun cost $0.065, and the method-name merge reran normalize onward on both topics for $0.064 each, against $0.45 for a full run. |
| Structured outputs (JSON schema) on every call | 50/50 papers extracted with no failed or malformed answers in both runs (`extract: done 50, failed 0`). |
| Quotes checked in code against the paper text | 99.5–99.8% of extracted items keep a quote found in the paper; the rest (5 items in `spec-dev-50`) are dropped, not shown. |
| Second-model verifier on datasets | Dropped 1–2 unsupported datasets per run, but F1 was the same with and without it (0.47 → 0.47 on the labeled papers), so it is a safety check rather than a score booster. |
| Paraphrase-aware scoring | Same extractions scored 0.26 with exact wording and **0.47** when paraphrases count (`dev-50`). The judge model pairs predicted and gold items; answers are cached, so re-scoring is free. |
| Hugging Face config lookup for base models | Complete layer and head numbers for 47/50 KV papers (most papers don't state them). Where a paper does state numbers, they match the HF config in 4/4 (KV) and 4/5 (speculative decoding) checks. |
| Gap-card fixes (ranking, prompt, grouping limitations by meaning) | 1 card → 15 on the same data, with 0 judged unsupported (`docs/notes/gap-cards.md`). |
| Merging spelling variants (`unify_spellings`) | Speculative decoding: 165 → 155 method names ("LOOKAHEAD DECODING", "Lookahead (Lade)" → "Lookahead"), 101 → 99 benchmarks; KV: 96 → 93 benchmarks. Fewer split rows in the coverage map. |
| Topic-generic pipeline | A second topic ran end to end without code changes beyond the topic entry, for $0.45. |

## Quality metrics

**Extraction vs the hand-labeled answer key** (8 KV papers, `dev-50`; speculative decoding has no
labeled papers yet):

| Field | F1, exact wording | F1, paraphrases count |
|---|---|---|
| research question | 0.00 | 0.86 |
| limitations | 0.07 | 0.77 |
| future work | 0.00 | 0.61 |
| results | 0.09 | 0.59 |
| tasks | 0.07 | 0.48 |
| datasets | 0.46 | 0.46 |
| methods | 0.33 | 0.33 |
| metrics | 0.27 | 0.27 |
| **all fields** | **0.26** | **0.47** |

Datasets, methods and metrics are short names, so paraphrase matching does not apply to them; their
F1 is limited by naming differences against the answer key and by papers that mention many baselines.

**Other quality numbers:**

| Metric | KV cache | Speculative decoding |
|---|---|---|
| Base model identified (vs answer key) | 4 / 8 | no answer key |
| Base-model config complete (paper + Hugging Face) | 47 / 50 | 31 / 50 |
| Axis (facet) coverage: share of papers with a value | 92–100% on 5 axes | 90–98% on 5 axes |
| Facet values dropped by checks (quote not found) | 2 | 16 |
| Extracted items dropped (quote not found) | 2 | 5 |
| Gap cards judged supported / partly / unsupported | 7 / 8 / 0 | 9 / 6 / 0 |

Fewer speculative decoding papers get a complete base model because many describe a draft and a target
model pair; the architecture pass expects one base model.

## Final tier (Sonnet) runs, 2026-12-06

`--tier final`: Sonnet 5.5 for schema, extraction (text and architecture), facets, gap cards and baseline;
Haiku 5.5 for the verifier; Opus 5.5 for the judge (the judge never grades its own model). Same papers,
same settings otherwise, one clean invocation per topic with nothing cached.

| | KV `dev-50` (Haiku) | KV `kv-final-50` (Sonnet) | Spec `spec-dev-50` (Haiku, first pass) | Spec `spec-final-50` (Sonnet) |
|---|---|---|---|---|
| Wall time | not measured in one piece | 7.7 min | 6.9 min | 7.0 min |
| LLM calls | 322 (all reruns) | 232 | 233 | 232 |
| Tokens in / out | 3.39M / 0.29M | 3.27M / 0.20M | 2.93M / 0.22M | 2.92M / 0.20M |
| Total cost | $0.64 (all reruns) | **$7.41** | $0.45 | **$6.69** |
| Cost per paper | $0.013 | $0.148 | $0.009 | $0.134 |
| Quotes found in the paper | 99.8% | 99.5% | 99.5% | 99.7% |
| Gap cards (judge: supported / partly / unsupported) | 15 (7 / 8 / 0), Sonnet judge | 15 (8 / 7 / 0), Opus judge | 15 (9 / 6 / 0), Sonnet judge | 15 (14 / 1 / 0), Opus judge |
| Single-prompt baseline gaps | 9 | 12 | 11 | 12 |
| Extraction F1 vs answer key, paraphrases count | **0.47** | 0.41 | no answer key | no answer key |
| Extraction F1, exact wording | 0.26 | 0.22 | | |
| Base model identified (vs answer key) | 4 / 8 | 5 / 8 | | |
| Base-model config complete | 47 / 50 | 48 / 50 | 31 / 50 | 35 / 50 |

Where the final-tier money goes (KV / spec): text extraction $3.68 / $3.18 (about 48%), facets
$1.70 / $1.61 (23%), architecture extraction $1.60 / $1.50 (22%); verifier, schema, gap cards, judge and
baseline together are under $0.50 per run. Stage times barely change: extraction takes about 215–220 s
instead of 157 s, facets and verify are faster, and the Opus judge takes 54–72 s instead of 36 s.

What this says:
- **Sonnet costs about 12–15× more per paper and did not raise extraction F1** on the 8 labeled KV papers
  (0.41 vs 0.47 paraphrase-aware). Per field it is better on research question (1.00 vs 0.86) and future
  work (0.67 vs 0.61), worse on limitations (0.60 vs 0.77), methods (0.25 vs 0.33) and datasets
  (0.38 vs 0.46). Eight papers is a small sample, so read this as "no clear gain", not "worse".
- **Grounding is the same** (99.5–99.8%) on both tiers: the quote check, not the model, keeps it high.
- **Gap cards judged better on speculative decoding** (14 of 15 fully supported), but the judge also changed
  (Opus instead of Sonnet), so the two columns are not a like-for-like comparison of the cards.
- **Base models:** slightly more complete on Sonnet (35 vs 31 of 50 for speculative decoding, 5 vs 4 of 8
  identified for KV).
- **The dev tier is the better default** for this corpus size; the final tier is worth it mainly for the
  schema and gap-card stages, which are cheap (under $0.20 together). A mixed tier (Sonnet for schema,
  gap cards and judge-facing text; Haiku for per-paper extraction and facets) would cost close to the dev tier.

## Known limits and next optimizations

- **Wall time for `dev-50` as one piece is not recorded:** each invocation overwrites the stage times
  in `summary.json`. `usage.jsonl` keeps every call, so costs and call latencies are complete.
- **Run synthesize and judge calls in parallel:** about 1.5 min saved per run (they are sequential now).
- **Send each paper's text once:** three passes each read the full paper. Prompt caching or merging the
  facet pass into the text pass could cut most of the 59k input tokens per paper. Not measured yet.
- **Speculative decoding has no reviewed answer key,** so its extraction F1 is unknown. Five draft files are
  in `evals/golden/spec/`; once reviewed they give it one.
- **PDF download and parsing** (A's ingest) are not timed by the pipeline; they ran once per corpus.
