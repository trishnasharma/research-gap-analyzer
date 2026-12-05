# Roles Playbook: who does what, step by step

**Topic:** KV-cache compression for LLM inference (papers 2023–2026, about 40–50).
**Window:** Fri 11/21 → Sat 12/5 (deadline moved from Thu 12/4). **Mode:** async (see [WORKFLOW.md](WORKFLOW.md)), with 3 short syncs.

---

## 0. Kickoff (Fri 11/21, 30 min, all three)

### Decisions to make (write them into the README)
- [x] **Topic:** KV-cache compression
- [ ] **Roles:** who is A, B, C
- [ ] **Seed set:** 30–40 arXiv ids from a recent KV-cache survey's references + about 10 newer papers → `data/seed_ids.txt`. Record the survey's publication date as the **seed cutoff** (used for the `closed_later` check).
- [ ] **LLM models** (proposal):
  - Development: **Haiku 5.5** for wiring and tests, **Sonnet 5.5** for prompt quality checks
  - Final extraction: picked by C's model comparison on the golden set, **decided by Fri 11/28**
  - Gap synthesis: **Opus 5.5**
  - Baseline: **same model** as the final extraction
  - Grader (LLM judge): a **different** model from the one that generated the output
- [ ] **API keys + spend limit** set in the Anthropic Console. Semantic Scholar API key requested (it can take a few days, so ask on day 1).
- [ ] **Schemas confirmed** (checklist below), then frozen

### Schema confirmation checklist (`app/schemas.py`)
Go through each type together and answer:
1. `PaperRecord`: are methods / datasets / tasks / metrics / limitations / future_work the right fields? Each one has a quote + section. ✅ / change
2. **Add KV-cache-specific fields?** (proposal below; it makes the coverage analysis much richer)
3. `ArchitectureGraph`: replace with the KV-specific version below?
4. `CoverageCell` statuses: covered / unverified_empty / confirmed_empty / retrieval_miss / closed_later ✅ / change
5. `GapCard` types: stated / structural / architecture / temporal ✅ / change
6. Bump `SCHEMA_VERSION` to `1.0` and update `fixtures/` to match (owner: B)

### Proposed KV-cache fields (decide at kickoff)
Generic "method × dataset" misses what matters in this field. These fields let us find gaps along the dimensions researchers actually care about:

```python
class KVMethodProfile(BaseModel):          # one per paper, from the text pass
    technique_family: list[Literal["eviction", "quantization", "merging", "low_rank",
                                   "sliding_window_sink", "offloading", "architectural", "other"]]
    granularity: list[Literal["token", "head", "layer", "channel", "block"]]
    training_free: Optional[bool]          # needs fine-tuning or not
    compression_ratio: Optional[str]       # e.g. "20% budget", "2-bit"
    base_models: list[Item]                # e.g. Llama-2-7B, Mistral-7B
    max_context_tested: Optional[int]      # tokens
    phase: list[Literal["prefill", "decode"]]
```

That gives new coverage matrices: **technique × benchmark**, **technique × base model**, **technique × context length** (e.g. "no quantization method tested beyond 128K"), **technique × granularity**.

### The architecture feature, adapted to KV cache
KV-cache papers mostly change *where and how the cache is compressed*, not the whole model. So the graph shows **the base model's attention block plus where the method plugs in**:

```
[Base model: Llama-2-7B · 32 layers · 32 heads · GQA? · head_dim 128]
        └── attention ──► [KV cache] ◄── method: H2O (eviction, token-level, 20% budget, decode)
```

**Diff view:** H2O vs. SnapKV = same plug-in point, different selection rule; KIVI = quantization at the channel level.
**Consistency check (replaces parameter counting):** compute the KV-cache memory from the extracted numbers (layers × KV heads × head_dim × sequence length × bytes × 2) and compare it with the memory savings the paper reports. A mismatch flags an extraction error or an unclear paper.

### Hand-offs (the only dependencies between people)
| Date | From → To | What |
|------|-----------|------|
| Tue 11/25 | A → B | `ParsedPaper` JSON for the first 10 papers |
| Wed 11/26 | B → C | `PaperRecord` JSON for 10 papers (C can start real evals) |
| Fri 11/28 | C → all | Model comparison result → final model choice |
| Sat 11/29 | all | **Integration sync**: full run on all papers |
| Mon 12/1 | B → C | Gap cards (ours + baseline) for the peer study |
| Tue 12/2 | A → C | Verification labels for the empty cells |

Until a hand-off arrives, **use `fixtures/`** and keep going.

---

## 1. Person A: Data & Verification

**Mission:** get the right papers into clean, structured text, and prove which empty cells are real gaps.
**Owns:** `app/ingest/`, `app/parse/`, `app/normalize/`, `app/analyze/verify_cells.py`, `app/analyze/contradictions.py`, `app/db/` (storage helpers)
**Report sections:** background, related work, data collection, verification method
**Demo part:** "here's an empty cell; here's how we proved it's real (or not)"

### Steps
| # | When | Step | Done when |
|---|------|------|-----------|
| A1 | Fri 11/21 | Request the Semantic Scholar API key. Find the survey and build `data/seed_ids.txt`. | 40–50 ids committed |
| A2 | Sat 11/22 | `semantic_scholar.py`: `fetch_batch()` (POST `/paper/batch`, ≤500 ids, fields: title, year, venue, abstract, externalIds, openAccessPdf, citationCount, embedding.specter_v2) and `search()`. Retry with backoff on 429. Save raw JSON responses to `data/raw/` so you never re-fetch. | `PaperMeta` list for the seed set |
| A3 | Sat 11/22 | `arxiv.py`: download PDFs, 3 s between calls, store as `data/pdfs/<sha256>.pdf`. Mark `abstract_only=True` when no PDF exists. | PDFs on disk |
| A4 | Sun 11/23 | `docker compose up -d grobid`. `grobid_client.py`: POST each PDF to `/api/processFulltextDocument`. Parse the TEI XML (`xml.etree`): each `<div>`'s `<head>` → map to canonical names (abstract, introduction, related_work, method, experiments, results, limitations, conclusion, appendix) using a keyword table. Keep tables as text. | `data/parsed/<id>.json` matches `ParsedPaper` |
| A5 | Mon 11/24 | Spot-check 5 parsed papers by eye: are method/experiments sections complete? Fix the keyword map. Add a test using one saved TEI file (no network in CI). | Test passes |
| A6 | **Tue 11/25** | **Hand off** the first 10 parsed papers to B (commit to `data/` or a shared drive; the `data/` folder is git-ignored). | B confirms |
| A7 | Wed 11/26 | `figures.py`: extract images from the method section pages with PyMuPDF (largest images on those pages). | Figure PNGs per paper |
| A8 | Wed–Fri 11/26–28 | `synonyms.py`: a `synonyms.yaml` of method / benchmark / model aliases (e.g. "NIAH" = "Needle-in-a-Haystack", "Llama 2 7B" = "Llama-2-7B"). Then embedding similarity for unknown names, threshold about 0.9, and print merge suggestions for a human to approve. | Normalized entity list, reviewed |
| A9 | Fri 11/28 | Storage helpers in `app/db/`: write/read papers, extractions (extract-once cache keyed by pdf_hash + model + prompt_version + schema_version), cost logging. | B can save and skip cached papers |
| A10 | **Sat 11/29** | **Integration sync**: run ingest → parse on all papers live with the team. | Full set parsed |
| A11 | Sun–Mon 11/30–12/1 | `verify_cells.py`: for each `unverified_empty` cell, build a query from both entities' aliases, search Semantic Scholar + OpenAlex, check whether any title/abstract mentions both. Label: `retrieval_miss` (found, older than cutoff), `closed_later` (found, newer than cutoff), `confirmed_empty` (nothing found). Save queries and hits as evidence. | Every empty cell labeled |
| A12 | **Tue 12/2** | Hand-check 20 labels with C → precision per label. **Hand off** labels to C. | Numbers for the report |
| A13 | Tue 12/2 (stretch) | `contradictions.py`: same method × benchmark, opposite conclusions | Optional |
| A14 | Wed 12/3 | Write report sections. Update README status. | Draft in report doc |

**Pitfalls:** arXiv rate limits (be polite); GROBID mislabels sections, so always fall back to the full text; LongBench vs. LongBench v2 are different benchmarks, so don't merge them.

---

## 2. Person B: Extraction & Gap Engine

**Mission:** turn each paper into trustworthy structured data and generate evidence-backed gap cards.
**Owns:** `app/extract/`, `app/providers/`, `app/analyze/coverage.py`, `app/synthesize/`, `app/schemas.py` (keeper of the contract)
**Report sections:** system design, extraction method, gap generation, baseline
**Demo part:** "here's a paper → its structured record → the gap card it contributed to"

### Steps
| # | When | Step | Done when |
|---|------|------|-----------|
| B1 | Fri 11/21 | Lead the schema review. Add the agreed KV fields. Bump `SCHEMA_VERSION` to 1.0. Update `fixtures/` + tests. | PR merged, CI green |
| B2 | Sat 11/22 | Provider: confirm `AnthropicProvider.extract()` works with your key on one paper. Add an `effort` option (low for extraction), retries, and cost calculation from token usage. | One real `PaperExtraction` |
| B3 | Sat–Sun 11/22–23 | Text pass prompt v1. Until A's parser lands, use a quick PyMuPDF full-text dump for 3 papers. The prompt says: only facts the paper states, an exact quote per item, `[]` when absent. | 3 records that look right to you |
| B4 | Mon 11/24 | Wire in `quote_check`: ungrounded items are dropped and counted. Log the grounded % per paper. | Grounded % printed per run |
| B5 | **Tue–Wed 11/25–26** | Run on A's 10 parsed papers. **Hand off** records to C. Save every output with model + prompt_version. | 10 records in `data/extractions/` |
| B6 | Wed–Thu 11/26–27 | `arch_pass.py`: input = method section + experiment setup + figure image. Output = base model config + the KV plug-in (family, granularity, budget, phase). Add `kv_memory_check()` (the consistency check above). | Graphs for 10 papers |
| B7 | Thu 11/27 | `coverage.py` on **normalized** entities. Add the extra matrices (technique × context length, technique × base model). | Matrices from real data |
| B8 | Fri 11/28 | `baseline_single_prompt.py`: same papers (abstracts + titles), same model, one prompt: "identify research gaps." Batch API path for full runs. | Baseline output saved |
| B9 | **Sat 11/29** | **Integration sync**: full extraction run on all papers via Batch with the chosen model. | All records + graphs |
| B10 | Sun–Mon 11/30–12/1 | `gap_cards.py`: candidates come from (a) empty cells, (b) clusters of similar limitations / future work across papers, (c) unseen technique combinations. For each, the LLM (Opus 5.5) writes a card **using only the provided quotes** and must refuse if the evidence is thin. Confidence from rules (how many papers, verified or not). **Hand off** ours + baseline to C. | 8–15 gap cards |
| B11 | Tue 12/2 | Fix the top failure cases C finds. Rerun if needed. | |
| B12 | Wed 12/3 | Write report sections. Prompt versions + example records go in the appendix. | Draft in report doc |

**Pitfalls:** the model listing every benchmark from the related-work section as "used" (instruct it to only take the experiments section); quotes paraphrased instead of copied (the quote check catches this); changing the prompt without bumping `PROMPT_VERSION` (the cache serves stale results).

---

## 3. Person C: Evaluation & Visualization

**Mission:** prove whether it works, with numbers, and make it visible.
**Owns:** `evals/`, `ui/`, `.github/workflows/`, the GitHub Project board
**Report sections:** evaluation design, results, visualization, limitations
**Demo part:** drives the live dashboard; presents results vs. the baseline

### Steps
| # | When | Step | Done when |
|---|------|------|-----------|
| C1 | Fri 11/21 | Create the GitHub Project board from `docs/tasks.md`. Run the dashboard locally on fixtures. | Board live; dashboard runs |
| C2 | Sat 11/22 | Write a 1-page **labeling guide**: what counts as a method / dataset / limitation, what to do with related work. | Guide in `evals/` |
| C3 | Sat–Mon 11/22–24 | Hand-label **15–20 papers** into `evals/golden/<id>.json` (`PaperRecord` format). A and B each label the **same 3 papers** too → inter-annotator agreement. | Golden set committed |
| C4 | Mon 11/24 | Dashboard: click a heatmap cell → list its papers with quotes. Technique filter. | Screenshot in PR |
| C5 | Tue–Wed 11/25–26 | `evals/test_extraction.py`: per-field precision / recall / F1 with alias-aware matching. Run on B's first 10 records. | First F1 numbers |
| C6 | Thu 11/27 | **Model comparison**: run the golden papers through Haiku 5.5, Sonnet 5.5, Opus 5.5 (B's pipeline). Table: F1, grounded %, cost, time. | Table in `evals/results/` |
| C7 | **Fri 11/28** | **Announce the final model choice** with the table. | Team agrees |
| C8 | Fri 11/28 | Architecture view: base model + KV plug-in diagram; diff two papers side by side. Check base-model numbers against Hugging Face `config.json` (num_hidden_layers, num_attention_heads, num_key_value_heads, hidden_size). | Diff view works |
| C9 | **Sat 11/29** | **Integration sync**: dashboard on real data. | Real heatmap |
| C10 | Sun 11/30 | Build the **peer rating form**: gap cards from ours and the baseline, blinded and shuffled. Rate 1–5 on plausibility, usefulness, specificity, evidence. Line up 5–8 classmates. | Form ready |
| C11 | Mon–Tue 12/1–2 | Send the form when B's cards arrive. Run the LLM-judge faithfulness check and compare it with a 30-item human spot check (agreement %). Verification precision with A. | Responses in |
| C12 | Tue 12/2 | Analysis: ours vs. baseline per criterion (paired comparison, e.g. Wilcoxon signed-rank). Charts. Add a CI threshold on extraction F1. | Results tables + plots |
| C13 | Fri 12/5 | Write the report sections. Write the **demo script** and run the rehearsal. | Demo ready |

### Autonomous pipeline (added 12/3, design in [agent-design.md](agent-design.md))
Goal: papers in → comparisons + gap cards out, no human in the loop while it runs. C builds the new pieces (②, ④ LLM part, ⑨, orchestrator) and measures them; A and B keep their stages.

| # | When | Step | Done when |
|---|------|------|-----------|
| C14 | Thu 12/3 | **Golden set (8 papers, list below).** Label from the paper, before seeing model output, using `evals/LABELING_GUIDE.md`, priority fields first: datasets run in experiments, base model, max context tested, limitations. All three label **SnapKV** for agreement (kappa). | 8 files in `evals/golden/`, `python -m evals.run_eval --check-golden` passes, no `needs_review` left |
| C15 | Thu 12/3 | **Orchestrator** `app/orchestrator.py`: runs stages ①–⑨ in order, per-paper stages in parallel (`asyncio`), saves each stage's output under `data/runs/<run_id>/`, skips work already done, logs tokens / cost / time. A `FakeProvider` replays fixtures so it runs and tests offline. | `python -m app.orchestrator --fixtures` runs end to end with no API key; test passes |
| C16 | Thu 12/3 | **Schema change proposal** ([schema-change-proposal.md](schema-change-proposal.md)): `TopicSchema`, `PaperFacets`, `Item.confidence`. Get B's OK, then B applies it. | B approves |
| C17 | Fri 12/4 | **Schema agent ②** `app/schema_agent.py`: abstracts of all papers → `TopicSchema`. Check it on KV cache: does it propose technique family, granularity, base model, context length, phase? | Proposed schema covers the hand-written KV fields |
| C18 | Fri 12/4 | ✅ built as `app/verify_llm.py`. **Verifier ④ (LLM part)** next to B's `quote_check.py`: section check (datasets must come from experiments / results / tables), a second cheaper model answers "run or only cited?", disagreement → `confidence: low`. | Runs on B's records; flagged items listed per paper |
| C19 | Fri 12/4 | ✅ built as `app/judge.py` (`agreement()` for the human check). **Judge ⑨** a model *different from the synthesizer* checks each gap-card claim against its quotes. Compare with a 30-claim human spot check (agreement %). | Judge vs. human agreement number |
| C20 | Fri 12/4 | **Evaluate the autonomous run** on the golden set: extraction F1 **with vs. without the verifier**, architecture accuracy, cost and time per paper. | Results table in `evals/results/` |
| C21 | Sat 12/5 AM | Dashboard: show `low_confidence` / verified flags and the run's stage status. Full run on all papers, then demo rehearsal. | Demo runs on real data |

**Golden set to hand-label** (cross-check the arXiv ids against A's `data/seed_ids.txt`; swap in a seed paper of the same family if one is missing):

| Paper | arXiv | Family | Use | Labeler | Status |
|-------|-------|--------|-----|---------|--------|
| H2O | 2306.14048 | eviction (token, decode) | dev | C | ✅ reviewed 12/5 |
| StreamingLLM | 2309.17453 | attention sink + window | dev | **A** | placeholder |
| SnapKV | 2404.14469 | eviction (prefill) | dev, **labeled by all three** for agreement | **A** (B, C label it too) | placeholder |
| PyramidKV | 2406.02069 | eviction, layer-wise budget | dev | **A** | placeholder |
| KIVI | 2402.02750 | quantization (2-bit) | dev | **A** | placeholder |
| MiniCache | 2405.14366 | merging across layers | dev | **A** | placeholder |
| FastGen | 2310.01801 | adaptive / per-head policy | **held out** (never used for prompt tuning) | **A** | placeholder |
| KVQuant | 2401.18079 | quantization | **held out** | **A** | placeholder |

Placeholder files are in `evals/golden/` (`_meta.status: "placeholder"`, `_meta.assigned_to`). They are not
scored until the labeler sets `status` to `"reviewed"`; `python -m evals.run_eval --check-golden` lists them.

**Pitfalls:** labeling the golden set after looking at the model's output (label first, it biases you otherwise); too few raters (aim for 5+); results that are too good to be true usually mean the golden set leaked into prompt tuning, so keep the 2 held-out papers out of all prompt work; using the same model as synthesizer and judge (it grades its own work).

---

## 4. What "done" looks like on Sat 12/5
- [ ] `python -m app.pipeline --topic "KV cache compression"` runs end to end
- [ ] Autonomous run: `python -m app.orchestrator` runs stages ①–⑨ with no human step (design: [agent-design.md](agent-design.md))
- [ ] Dashboard: coverage heatmaps, architecture diagrams + diff, gap cards with evidence and verification labels
- [ ] Results: extraction F1, grounded %, architecture accuracy, verification precision, ours vs. baseline ratings, cost/latency
- [ ] Report + README with the results table, "what went wrong" section, and a demo GIF
- [ ] Demo rehearsed: problem → live demo → results → limitations
