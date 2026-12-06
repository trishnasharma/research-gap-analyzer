# Extraction prompts now take their wording from the topic (2026-12-05)

**For Person B** (owner of the extraction passes) and anyone changing prompts. Done on branch
`c/topics` so a second topic, speculative decoding, could run through the same pipeline.

## What changed

Topics are listed in `app/topics.py` (`Topic`: name, `field_phrase`, `kv_profile`, `seed_axes`, corpus
folder). The orchestrator looks up the run's topic (`--topic` takes a slug, name or alias) and passes it
to the passes below.

| File | Before | Now |
|---|---|---|
| `app/extract/text_pass.py` | One `SYSTEM` string, hard-coded "on KV-cache compression / efficient LLM inference", always asked for the `kv` profile | `system_prompt(topic)`: same rules; the first line uses `topic.field_phrase`; the `kv` rule only when `topic.kv_profile`, otherwise "leave kv null" (and a `kv` returned anyway is dropped) |
| `app/extract/arch_pass.py` | One `SYSTEM`: base model + KV plug-in + attention-block nodes | `system_prompt(topic)`: base model and Hugging Face lookup for every topic; `kv_plugin`, `reported_kv_memory_gb` and `kv_memory_check` only for KV topics; other topics are asked where the method attaches to the base model (draft heads, a draft model, a verification step) |
| `app/schema_agent.py` | Topic string + abstracts | Also shows the topic's `seed_axes` as suggested starting axes ("a hint only"); the agent may rename, merge or drop them, and its facets go through the same checks |
| `app/synthesize/baseline_single_prompt.py` | KV-cache wording | Takes the topic's name |
| `app/analyze/coverage.py` | Always built the KV-only matrices | `technique_x_context` and `technique_x_base_model` only when records have a `kv` profile |

## What did not change

- **The KV-cache prompts are word for word the same.** `text_pass.system_prompt(TOPICS["kv-cache"])` and
  `arch_pass.system_prompt(TOPICS["kv-cache"])` equal the previous `SYSTEM` strings (checked, and
  `tests/test_topics_pipeline.py` asserts it). `text_pass.SYSTEM` and `arch_pass.SYSTEM` still exist and
  hold the KV prompts, for code that imports them.
- So `PROMPT_VERSION` stays `text-v1` and cached KV extractions stay valid. Other topics record
  `text-v1+<slug>` (`text_pass.prompt_version(topic)`), so a paper in both corpora never reuses an
  answer extracted under the other topic's prompt.
- `app/schemas.py` is unchanged (no `SCHEMA_VERSION` bump): the KV profile is optional and stays empty
  for other topics.

## One behavior change for KV runs

The schema agent now sees the KV topic's suggested axes (what is compressed / how / when). Runs made
before this (`dev-50`, `golden-dev`) used the old schema prompt; a new KV run, such as `kv-final-50`,
uses the new one, so its facet names can differ.

## If you change a prompt

Change the shared text in `_RULES` / `_BASE_MODEL`, or the KV-only parts in `_KV_RULE` / `_KV_PARTS`,
then bump `PROMPT_VERSION` in `app/config.py` (the cache keys on it) and update the expected text in
`tests/test_topics_pipeline.py`.
