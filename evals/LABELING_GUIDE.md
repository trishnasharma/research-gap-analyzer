# Labeling guide: golden set (owner: Person C)

The golden set is 15–20 KV-cache papers that we label **by hand, from the paper, before looking at any
model output**. It is the ground truth for extraction F1 (`evals/metrics.py`) and the model comparison.
Keep 5 papers held out: never use them while tuning prompts.

One file per paper: `evals/golden/<paper_id with ":" replaced by "_">.json`, e.g. `arxiv_2306.14048.json`.
See `evals/golden/arxiv_2306.14048.json` (H2O) for a full example.

## 1. File format

A golden file is a `PaperRecord` (`app/schemas.py`) plus three extra keys that `PaperRecord(**data)` ignores:

| Key | What |
|-----|------|
| `paper_id`, `abstract_only` | as in `PaperRecord` |
| `research_question`, `methods`, `datasets`, `tasks`, `metrics`, `results`, `limitations`, `future_work` | `Item`s: `{"value", "evidence": {"quote", "section"}}` |
| `needs_review` (on any item) | `true` if you could not confirm the value or quote from the paper text |
| `_meta` | annotator, date, paper version (e.g. `arXiv v3`), status, notes |
| `architecture` | an `ArchitectureGraph` for the paper's main base model (section 4) |

Do not add or rename schema fields. If the schema is missing something, write it up in
`docs/schema-change-proposal.md`.

## 2. What to label, field by field

Label what the paper **itself states about its own work**. Values are short, canonical names; the
evidence is the sentence that proves it.

| Field | Label | Don't label |
|-------|-------|-------------|
| `research_question` | One sentence: the problem the paper sets out to solve (usually abstract or intro). | Background motivation. |
| `methods` | The proposed method (always), plus every baseline / compared method that appears in the paper's **own experiments**. Use the name the paper uses (`H2O`, `StreamingLLM`, `Local window`). | Methods only named in related work. Generic components (`softmax`, `attention`). |
| `datasets` | Every benchmark or dataset the paper **runs experiments on** (results table, figure, or experiment text). One item per dataset, not per suite: `COPA`, `XSUM`, not `HELM`. Keep versions apart: `LongBench` ≠ `LongBench v2`. | Datasets only cited, or only used to train the base model. |
| `tasks` | Task types evaluated: `summarization`, `long-context QA`, `language modeling`, `needle retrieval`. | |
| `metrics` | Metrics reported in results: `accuracy`, `ROUGE-2`, `throughput (tokens/s)`, `latency`, `perplexity`, `peak memory`. | |
| `results` | Headline quantitative claims, one per item, with the number: `up to 29x throughput vs. DeepSpeed Zero-Inference (OPT-6.7B/30B)`. 3–6 items max. | Every row of every table. |
| `limitations` | Limitations the authors **state** (limitations section, conclusion, discussion). | Limitations *you* see. Leave `[]` if the paper states none. |
| `future_work` | Future directions the authors state. | Your own ideas. |
| `abstract_only` | `true` only if we labeled from the abstract because no full text exists. | |

Rules of thumb:
- **Experiments section wins.** If a benchmark appears in related work and in a results table, label it once, with the results-table or experiment-text quote.
- **Empty is a valid answer.** `[]` means "the paper does not state this". Don't fill a field to make it look complete.
- **One fact per item.** Split "COPA and PiQA" into two items (the same quote may back both).
- **Normalize lightly.** Write the value as the paper writes it, minus filler: `Llama-2-7B`, not `the 7B Llama 2 model`. `evals/metrics.py` handles case, punctuation and spacing; aliases go in `ALIASES` there (later: A's `synonyms.yaml`).

## 3. Evidence quotes

Every item needs `evidence.quote` and `evidence.section`. `app/extract/quote_check.py` checks quotes
against the paper text, and golden quotes must pass that check too.

- **Verbatim.** Copy-paste one sentence (or a contiguous part of one) from the PDF/text. No paraphrasing, no merging two sentences, no "..." in the middle. Fixing PDF hyphenation (`com- pression` → `compression`) and whitespace is fine.
- **Shortest quote that proves the value.** Ideally under 40 words.
- **Tables and figures:** if the only evidence is a table, quote the caption or the sentence in the text that refers to it, and set `section` to `table` or `figure`.
- **`section`:** use the canonical names from parsing: `abstract`, `introduction`, `related_work`, `method`, `experiments`, `results`, `limitations`, `conclusion`, `appendix`, plus `table` / `figure`.
- **Can't find a quote?** Keep the item only if you are sure of the value, leave `quote` empty, and set `"needs_review": true`. Never invent a quote.

## 4. Architecture (`architecture` key)

Label the base model the paper uses for its **main** results as an `ArchitectureGraph`, in the same
shape as `fixtures/arch_graphs_kv.json`: nodes `embedding` (`model`, `hidden_size`), `attention`
(`variant`, `num_heads`, `num_kv_heads`, `head_dim`), `kv_cache` (`dtype`), `norm`, `ffn`, `lm_head`, and
`kv_method` (`name`, `family`, `granularity`, `rule`, `budget`, `phase`, `training_free`), plus `num_layers`.

- Take numbers from the paper if it states them; otherwise from the model's Hugging Face `config.json`
  (`evals/hf_configs.json`), and say so in `_meta.notes`.
- `family` is one of: `eviction`, `quantization`, `merging`, `low_rank`, `sliding_window_sink`, `offloading`, `architectural`, `other`.
- If the paper tests several base models, pick the one in the main results table and list the others in `_meta.notes`.

## 5. Ambiguity

| Situation | Do this |
|-----------|---------|
| Not sure a dataset was really run (e.g. only in an appendix table) | Label it if there are results for it anywhere in the paper, appendix included. |
| Suite vs. sub-task (LongBench vs. its 16 subsets) | Label the suite name if results are reported only as the suite average; label sub-tasks if results are reported per sub-task. Note which in `_meta.notes`. |
| Method name differs from common usage (`Heavy-Hitter Oracle` vs. `H2O`) | Use the short name the paper uses most; add the alias to `ALIASES` in `evals/metrics.py`. |
| Claim is hedged ("may", "we believe") | Not a result. It can be a limitation or future work if the authors frame it that way. |
| You can't decide | Label your best guess, set `"needs_review": true`, explain in `_meta.notes`. Resolve at adjudication. |

## 6. Two annotators, agreement and adjudication

A and B each label the **same 3 papers** as C, independently, without seeing each other's files
(save as `evals/golden/agreement/<annotator>/<id>.json`).

1. **Measure agreement before discussing.** For each paper and field, take the union of values from both annotators (after normalization). Each annotator either has the value (1) or not (0). Pool these binary decisions over all papers and fields and compute **Cohen's kappa**:
   `kappa = (p_o - p_e) / (1 - p_e)`, where `p_o` is observed agreement and `p_e` is chance agreement from each annotator's marginal rate.
   Also report pairwise **F1** (treat annotator 1 as gold), because kappa is unstable when one category dominates.
   Rough reading: < 0.4 weak, 0.4–0.6 moderate, 0.6–0.8 substantial, > 0.8 strong. Report the number in the paper either way.
   Caveat: since there is no fixed list of "negatives" (the union only contains values someone picked), this kappa overstates disagreement compared to a classic fixed-category kappa. Say so in the report.
2. **Adjudicate.** Go through every disagreement together. Settle each one by pointing at the paper text. The agreed value goes into the main `evals/golden/<id>.json`. If you change this guide because of a disagreement, note it in the changelog below.
3. **Then label the rest** (one annotator per paper is fine after the guide is settled).

## 7. Checklist per paper

- [ ] Labeled from the paper before seeing any model output for it
- [ ] Every item has a verbatim quote + section, or `"needs_review": true`
- [ ] `datasets` only lists what the experiments ran on
- [ ] `architecture` filled, numbers checked against the paper or HF config
- [ ] `_meta` filled (annotator, date, arXiv version, status)
- [ ] `python -m evals.run_eval --check-golden` passes (file loads as `PaperRecord`)

## Changelog
- 2026-12-02: first version.
