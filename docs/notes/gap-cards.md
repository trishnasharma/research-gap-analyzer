# Why gap cards weren't working as designed (2026-12-05)

**Symptom.** The first real 50-paper run (`data/runs/dev-50`, Haiku, $0.45) produced **1 gap card**
(target 8–15). The single-prompt baseline produced 9. Extraction was fine: 99.8% of quotes were found
in the papers, and the coverage matrix had **179 meaningful empty cells**. Those are pairs where both
the method and the benchmark appear in at least 2 papers, but never together (H2O is in 9 papers,
LongBench in 31).

Gap generation lost almost all of them, in three places. None of these showed up earlier, because the
fixture runs use canned answers and every real API call had failed until the provider fixes earlier today.

## 1. Candidates were picked arbitrarily

`candidates_from_cells` kept the first 12 empty cells, sorted by the number of quotes found. Almost
every cell has 4 (two for the method, two for the benchmark), so the sort did nothing, and the 12 were
whatever came first alphabetically. The one card that survived was *Ada-SnapKV × HumanEval*: a method
from 2 papers and a coding benchmark.

**Fix.** Rank empty cells by how much the corpus uses both sides (papers with the method × papers with
the benchmark), verified-empty cells first. At most 2 candidates per method and 3 per benchmark, so one
popular row doesn't take every slot. Up to 15 candidates. The hint tells the model how many papers use
each side.

## 2. The drafting prompt told the model to refuse exactly these gaps

The prompt said: *"If the evidence is thin or does not support a real gap, return claim=null."* A
structural gap is an absence, and no quote can show an absence. The quotes only show that the method is
used in some papers and the benchmark in others; the missing pair is computed from the whole corpus. So
the model refused 11 of 12, with reasoning like "no supplied item reports Ada-SnapKV evaluated on
HumanEval", which is the gap itself.

**Fix (`gapcard-v2`).** The prompt now explains the three candidate types. For structural candidates it
says the absence was computed from the corpus, tells the model not to refuse for that reason, and asks
for claims scoped to "in this corpus". It still refuses pairs that make no sense, e.g. a training corpus
as the "benchmark", or a task unrelated to the method.

## 3. Shared limitations never clustered

`candidates_from_limitations` grouped limitations and future work by word overlap (Jaccard ≥ 0.35 on
words of 4+ letters). Different papers word the same open problem differently ("only evaluated up to
32K tokens" vs "longer contexts remain unexplored"), so the 50-paper run found **0 clusters**.

**Fix.** One LLM call groups the limitations by meaning (`candidates_from_limitations_llm`). A group
needs items from at least 2 different papers, and ids are checked in code. The lexical version stays as
the offline fallback (fixtures, tests).

## Also: spelling variants split matrix rows

Names that the synonym table doesn't know stay as each paper wrote them, so "GSM8K" (9 papers) and
"GSM8k" (5 papers) were separate columns, and each looked less used than it is. `unify_spellings` in the
normalize stage now maps names that have the same letters and digits to the most common spelling. A's
synonym table is unchanged.

## What this means for the report

- The *structure* of the design was right: candidates come from code, the LLM only writes claims from
  the quotes we supply, and a card without a valid citation is refused. What failed was candidate ranking
  and a prompt that conflicted with the candidate type.
- Lesson: offline fixture tests can't catch prompt problems. The first real run on the full corpus
  found them within one pass, for $0.45.

## After the fixes

The rerun on `dev-50` (normalize and later stages only, $0.06) gave **15 cards**, up from 1. The judge
rated 6 supported, 9 partly supported and 0 unsupported. All 15 were of the "no paper evaluates X on Y"
kind, because card generation stopped at 15 before the shared-limitation and architecture candidates
got a turn. The three kinds are now interleaved (best of each first), so the cards are a mix.

Final rerun (card and judge stages only, $0.065): **15 cards: 7 from shared limitations (each backed by
3–6 papers), 8 from untested method × benchmark pairs.** Judge: 6 supported, 9 partly, 0 unsupported.
No architecture candidates made the cut. Examples:
- (6 papers, supported) combining KV eviction with quantization or other compression is named as open work.
- (3 papers, supported) KV compression during the prefill stage is an open problem.
- (4 papers) methods are only evaluated on models of about 8B parameters or less.
- (H2O in 9 papers, RULER in 5) no paper evaluates H2O on RULER.
