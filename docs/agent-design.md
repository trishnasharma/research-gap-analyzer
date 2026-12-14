# Autonomous pipeline: agent design

*Draft 2026-12-03 (owner: Person C). Goal: given a set of papers on one topic (demo: KV-cache compression),
produce comparisons and evidence-backed gap cards **with no human in the loop while it runs**.*

## 1. Principles

1. **Code where possible, LLM only where judgment is needed.** Parsing, matrices, quote checks and
   config checks are deterministic: exact, free, testable.
2. **Agents talk through data, not chat.** Each stage reads and writes schema-shaped JSON
   (`app/schemas.py`) in a run folder / the database. Any stage can be re-run alone.
3. **Every human check has an automatic replacement** (table in section 4). When the system is unsure,
   it **flags** (`low_confidence`, `unverified`) instead of stopping to ask.
4. **One paper per extraction call**, many calls in parallel. Cross-paper work happens on the compact
   records, never on 50 PDFs in one prompt.
5. **Humans validate once, not per run.** A small golden set (section 6) measures whether the automatic
   checks work. It is not part of the pipeline.

## 2. Diagram

```mermaid
flowchart TD
    PDF[/"Papers (PDFs)"/] --> P1

    subgraph PER["Per paper (parallel)"]
        P1["① Parse<br/>GROBID → sections, tables, figures"]
        P3["③ Extractor agent<br/>text pass + architecture pass<br/>every item has a quote"]
        P4["④ Verifier<br/>quote check · section check<br/>second-model 'used or only cited?'"]
        P1 --> P3 --> P4
    end

    ABS[/"Abstracts of all papers"/] --> P2["② Schema agent (once per topic)<br/>proposes comparison axes<br/>KV: family, granularity, base model,<br/>context length, phase, benchmarks"]
    P2 -. topic schema .-> P3

    subgraph CROSS["Across papers"]
        P5["⑤ Normalizer<br/>synonym table + spelling variants<br/>logged aliases"]
        P6["⑥ Comparator<br/>technique × benchmark / context / base model<br/>shared limitations, empty cells"]
        P7["⑦ Gap checker<br/>re-read papers + Semantic Scholar<br/>real gap / extraction miss / closed later"]
        P8["⑧ Synthesizer<br/>gap cards from quotes only<br/>refuses when evidence is thin"]
        P9["⑨ Judge (different model)<br/>is every claim backed by its quotes?"]
        P5 --> P6 --> P7 --> P8 --> P9
    end

    P4 --> P5
    P7 -. "extraction miss: re-extract" .-> P3
    P9 --> OUT[/"Dashboard: matrices, architecture view,<br/>gap cards with evidence + confidence"/]

    ORCH{{"Orchestrator (plain Python + asyncio)<br/>runs stages, caches outputs, retries, logs cost"}}
    ORCH -.-> PER
    ORCH -.-> CROSS

    classDef code fill:#E3F4E1,stroke:#5B8C51,color:#1F3A1A;
    classDef llm fill:#D6E4FF,stroke:#4A6FB5,color:#152A52;
    classDef mixed fill:#FFE7BA,stroke:#B5852A,color:#4A3305;
    class P1,P6 code;
    class P2,P3,P8,P9 llm;
    class P4,P5,P7 mixed;
```

Green = code only · blue = LLM · orange = code + LLM.

## 3. Stages

| # | Stage | Kind | Input → output | Owner | Status |
|---|-------|------|----------------|-------|--------|
| ① | Parse | code | PDF → `ParsedPaper` | A | **built** (`app/parse/`) |
| ② | Schema agent | LLM, once per topic | abstracts → topic schema (axes + allowed values) | **C** | **built** (`app/schema_agent.py`) |
| ③ | Extractor | LLM, per paper | `ParsedPaper` + schema → `PaperRecord` + facets + `ArchitectureGraph` | B | **built** (`app/extract/`) |
| ③b | Facet extraction | LLM, per paper | `ParsedPaper` + schema → `PaperFacets` (checked: allowed values, numbers, quotes) | **C** | **built** (`app/facet_extract.py`) |
| ④ | Verifier | code + LLM | record → record with weak items dropped or flagged | **C** (code part: B's `quote_check.py`) | **built** (`app/verify_llm.py`): second model on datasets; `cited_only` dropped, `unclear` flagged |
| ⑤ | Normalizer | code (synonym table + spelling variants) | all records → canonical names + alias log | A | **built** (`app/normalize/`) |
| ⑥ | Comparator | code | records → `CoverageCell`s, extra matrices | B | **built** (`coverage.py`), facets included |
| ⑦ | Gap checker | LLM with tools | empty cells → status + evidence | A | **built** (`verify_cells.py`); off by default, `--search` turns it on |
| ⑧ | Synthesizer | LLM | verified gaps + quotes → `GapCard`s | B | **built** (`gap_cards.py`) |
| ⑨ | Judge | LLM (different model) | gap cards → supported / partly / unsupported | **C** | **built** (`app/judge.py`): unsupported dropped, partly halves confidence; `judge_report.json` |
| — | Baseline | LLM, once | abstracts → single-prompt gap list (same model as the synthesizer) | B (module), C (stage) | **built** (stage `baseline`) |
| — | Orchestrator | code | runs ①–⑨ + baseline, caching, retries, cost log; redo follows stage dependencies | **C** | **built** (`app/orchestrator.py`) |

## 4. Human checks and their automatic replacements

| Human step before | Replacement |
|---|---|
| Writing the topic schema by hand | ② Schema agent (a fixed core + topic facets) |
| Reviewing each extraction | ④ quote must exist in the text; dataset quotes must come from experiments / results / tables; a second, cheaper model answers "did the paper *run* this or only cite it?"; disagreement → `low_confidence` |
| Approving synonym merges | ⑤ merge only when the LLM says "clearly the same", with the reason logged; versions never merge (`LongBench` ≠ `LongBench v2`) |
| Checking that a gap is real | ⑦ targeted re-read of the relevant papers + external search |
| Checking cards for made-up claims | ⑨ judge model; cards that fail are dropped or downgraded |

### Model tiers

`--tier dev` (default) runs every role on Haiku 5.5 for development and base runs. `--tier final`
is the run whose numbers go in the report. Models per role live in `app.config.MODEL_TIERS`:

| Role | dev | final |
|------|-----|-------|
| schema, extract, synthesize | Haiku 5.5 | Sonnet 5.5 |
| verify (second opinion) | Haiku 5.5 | Haiku 5.5 (different from the extractor) |
| judge | Sonnet 5.5 | Opus 5.5 (never the synthesizer's model) |

Each run folder records its tier and models in `run.json`. Reusing a folder with other models is
refused, so Haiku and Sonnet outputs never mix in one run.

### Facet extraction checks

One call per paper fills the schema's facets from the paper's abstract, introduction, method,
experiments, results and conclusion (related work and appendices are skipped). Code keeps a value
only if the facet is in the schema, a category value is one of its allowed values, a number value
contains a number (`32K` → 32768 tokens), and the quote is in the paper text; a single-valued
facet keeps its first value. Every drop is logged with its reason in `facets/<paper>.json`.
`facet_matrix(papers, row, col, schema)` lists every pair of allowed values with the papers that
studied it, so pairs nobody studied are empty cells. Redoing `extract` does not redo facets
(they don't read the extraction); redoing `schema` does.

### Schema agent checks

The LLM proposes facets; code keeps only what the input supports (`validate`): no facet that
repeats a fixed `PaperRecord` field, only real paper ids, no value without a supporting paper,
and at least 2 values / 2 papers per facet. `--schema-samples N` asks N times and keeps facets
most samples agree on. `python -m evals.schema_eval <run>/schema.json` scores how many of the
team's hand-written KV fields it rediscovered.

## 5. Do we need a multi-agent framework?

**No.** Each "agent" is a Python function: a prompt, a Pydantic output schema and a call through
`app/providers/`. The orchestrator is a plain script that runs the stages in order, using
`asyncio.gather` for the per-paper stages. Reasons:

- Our stages run in a fixed order. Frameworks (LangGraph, CrewAI, …) are for agents that decide among
  themselves what happens next, which we don't need, and they make debugging harder.
- Plain functions keep the repo rules: runnable on `fixtures/` with a fake provider, tests offline.
- Only ⑦ needs a small **tool loop** (search a paper's text, query Semantic Scholar). That is a
  few lines with the Anthropic SDK's tool use, inside `app/providers/`.

Orchestrator sketch (`app/orchestrator.py`):

```python
async def run(topic, paper_ids, provider, run_dir):
    parsed  = await per_paper(parse, paper_ids, run_dir / "1_parsed")
    schema  = await once(schema_agent, abstracts(parsed), run_dir / "2_schema.json")
    records = await per_paper(lambda p: extract(p, schema, provider), parsed, run_dir / "3_records")
    records = await per_paper(lambda r: verify(r, provider), records, run_dir / "4_verified")
    records = normalize(records, provider)                      # 5
    cells   = compare(records, schema)                          # 6
    cells   = await check_gaps(cells, records, provider)        # 7
    cards   = await synthesize(cells, records, provider)        # 8
    cards   = await judge(cards, records, judge_provider)       # 9
```

`per_paper` skips papers whose output file already exists (resume after a crash, no paying twice)
and records tokens / cost / time per call.

## 6. Validation (humans, once)

Golden set: 8 papers labeled per `evals/LABELING_GUIDE.md` (drafted by Claude, reviewed by hand), 2 of them held out from all prompt
tuning. Reported numbers:

- extraction F1 per field, **with vs. without the verifier** (shows what ④ buys)
- architecture accuracy vs. Hugging Face configs
- judge vs. human agreement on 30 gap-card claims

## 7. Schema impact

The topic facets (②) need a new type. **Not applied to `app/schemas.py` yet**: write it up in
`docs/schema-change-proposal.md` for B to approve. The proposal is to keep `PaperRecord` unchanged and
add separate types:

```python
class TopicSchema(BaseModel):          # output of ②
    topic: str
    facets: list[FacetSpec]            # name, description, allowed_values (optional), multi: bool

class PaperFacets(BaseModel):          # per paper, filled by ③
    paper_id: str
    facets: dict[str, list[Item]]      # facet name -> values with evidence
```
