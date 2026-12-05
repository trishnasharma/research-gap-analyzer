"""Topic-generic pipeline: prompts per topic, KV parts only for the KV topic, a non-KV run end to end.
Offline: MockProvider / ReplayProvider, no network, no keys."""
import asyncio

import pytest

from app import fixtures, orchestrator
from app.analyze import coverage
from app.config import PROMPT_VERSION
from app.extract import arch_pass, text_pass
from app.providers import MockProvider
from app.providers.replay_provider import ReplayProvider
from app.schema_agent import ProposedSchema, build_prompt, propose_schema
from app.schemas import KVPlugin, PaperExtraction, ParsedPaper
from app.topics import TOPICS

KV, SPEC = TOPICS["kv-cache"], TOPICS["spec-decoding"]

# The text-v1 prompt, word for word: the KV topic must still get exactly this.
TEXT_V1 = (
    "You extract structured facts from ONE research paper on KV-cache compression / efficient LLM inference.\n"
    "Rules:\n"
    "- Only include items the paper itself states. Never use outside knowledge.\n"
    "- For every item, copy ONE exact, contiguous sentence from the paper into evidence.quote (verbatim, "
    "no paraphrase) and name its section in evidence.section.\n"
    "- Return an empty list when the paper does not state something. Do not guess.\n"
    "- datasets: only benchmarks the paper's OWN experiments use. Ignore benchmarks that only appear in related work.\n"
    "- methods: the techniques the paper proposes or evaluates, using the paper's own names.\n"
    "- limitations / future_work: only what the AUTHORS say about their own work.\n"
    "- kv: technique_family, granularity, training_free, compression_ratio, base_models (with quotes), "
    "max_context_tested (int, tokens) and phase, only if stated."
)


# ---- text pass ----
def test_kv_topic_text_prompt_is_unchanged_and_asks_for_kv():
    assert text_pass.system_prompt(KV) == text_pass.system_prompt() == text_pass.SYSTEM == TEXT_V1
    assert text_pass.prompt_version(KV) == PROMPT_VERSION == "text-v1"   # same text, so caches stay valid
    assert text_pass.prompt_version(SPEC) == "text-v1+spec-decoding"


def test_spec_decoding_text_prompt_has_no_kv_profile():
    p = text_pass.system_prompt(SPEC)
    assert "speculative decoding" in p and "KV-cache compression" not in p
    assert "technique_family" not in p and "max_context_tested" not in p
    assert "kv: leave it null" in p
    assert p.split("\n")[1:-1] == TEXT_V1.split("\n")[1:-1]     # same rules otherwise


def _fixture_paper(pid="sample:1"):
    return orchestrator.fixture_papers()[pid]


def test_text_pass_drops_kv_for_a_topic_without_kv_profile():
    replay = ReplayProvider(fixtures.records())             # replays records that do carry kv
    kv_rec = text_pass.run(_fixture_paper(), replay, out_dir=None, topic=KV)
    spec_rec = text_pass.run(_fixture_paper(), replay, out_dir=None, topic=SPEC)
    assert kv_rec.kv is not None and spec_rec.kv is None
    assert spec_rec.methods == kv_rec.methods and kv_rec.prompt_version == PROMPT_VERSION
    assert spec_rec.prompt_version == "text-v1+spec-decoding"


def test_text_pass_sends_the_topic_prompt():
    rec = fixtures.records()[0]
    prov = MockProvider(lambda s, u, sch: PaperExtraction(**rec.model_dump(exclude={"paper_id", "abstract_only"})))
    text_pass.run(_fixture_paper(rec.paper_id), prov, out_dir=None, topic=SPEC)
    assert prov.calls[0]["system"] == text_pass.system_prompt(SPEC)


# ---- architecture pass ----
def test_arch_prompts_per_topic():
    assert arch_pass.system_prompt(KV) == arch_pass.SYSTEM
    assert "kv_plugin: where/how" in arch_pass.SYSTEM
    spec = arch_pass.system_prompt(SPEC)
    assert spec.startswith("From the paper's method section") and "base_model:" in spec
    assert "draft heads" in spec and "kv_plugin and reported_kv_memory_gb: leave them null" in spec
    assert "where/how the method compresses the KV cache" not in spec


def test_arch_pass_non_kv_topic_keeps_base_model_but_no_kv_parts(tmp_path):
    ans = arch_pass.ArchitectureAnswer(
        base_model=arch_pass.BaseModelMention(name="Llama-2-7B", n_layers=32, max_context=32768),
        kv_plugin=KVPlugin(family="eviction", budget="20%"), reported_kv_memory_gb=3.4)
    prov = MockProvider(lambda s, u, sch: ans)
    g = arch_pass.run(ParsedPaper(paper_id="p:1", sections={"method": "m"}), prov, out_dir=None, topic=SPEC)
    assert prov.calls[0]["system"] == arch_pass.system_prompt(SPEC)
    assert g.base_model and g.base_model.n_heads == 32       # HF reference lookup still applies
    assert g.kv_plugin is None and g.reported_kv_memory_gb is None and g.kv_memory_check is None


# ---- schema agent ----
def test_schema_prompt_mentions_seed_axes_as_a_hint():
    p = build_prompt("Speculative decoding", {"a": "x", "b": "y"}, seed_axes=SPEC.seed_axes)
    assert "Suggested starting axes" in p and all(f"- {a}" in p for a in SPEC.seed_axes)
    assert "Suggested starting axes" not in build_prompt("t", {"a": "x"})


def test_propose_schema_passes_seed_axes():
    prov = MockProvider(lambda s, u, sch: ProposedSchema(facets=[]))
    propose_schema("Speculative decoding", {"a": "x", "b": "y"}, prov, seed_axes=SPEC.seed_axes)
    assert SPEC.seed_axes[0] in prov.calls[0]["user"]


# ---- topic resolution and CLI ----
def test_resolve_topic():
    r = orchestrator.resolve_topic
    assert r("") is KV and r("KV cache compression") is KV and r("kv-cache") is KV
    assert r("spec-decoding") is SPEC and r("Speculative decoding") is SPEC
    g = r("Mixture of experts routing")
    assert g.slug == "mixture-of-experts-routing" and g.field_phrase == "Mixture of experts routing"
    assert not g.kv_profile and g.parsed_dir is None
    assert text_pass.system_prompt(g).startswith("You extract structured facts from ONE research paper on "
                                                 "Mixture of experts routing.")


def test_cli_unknown_topic_without_parsed_dir_is_an_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        orchestrator.main(["--topic", "Mixture of experts routing", "--runs-dir", str(tmp_path)])
    assert e.value.code == 2 and "--parsed-dir is required" in capsys.readouterr().err


def test_cli_conflicting_topic_and_slug_is_an_error(tmp_path, capsys):
    with pytest.raises(SystemExit):
        orchestrator.main(["--fixtures", "--topic", "KV cache compression", "--topic-slug", "spec-decoding",
                           "--runs-dir", str(tmp_path)])


def test_cli_fixtures_run_with_topic_slug(tmp_path, capsys):
    assert orchestrator.main(["--fixtures", "--topic-slug", "spec-decoding", "--runs-dir", str(tmp_path),
                              "--run-id", "spec"]) == 0
    s = orchestrator._read(tmp_path / "spec" / "summary.json")
    assert s["topic"] == "Speculative decoding" and s["topic_slug"] == "spec-decoding"


# ---- a run with a non-KV topic ----
def _ctx(tmp_path, topic):
    run_dir = tmp_path / "r"
    run_dir.mkdir(parents=True, exist_ok=True)
    return orchestrator.RunContext(run_dir=run_dir, topic=topic, usage=orchestrator.UsageLog(run_dir / "usage.jsonl"),
                                   provider=ReplayProvider(fixtures.records(), canned=fixtures.replay_canned()))


def test_non_kv_topic_run_completes_without_kv_matrices(tmp_path):
    s = asyncio.run(orchestrator.run(_ctx(tmp_path, "speculative decoding"), orchestrator.fixture_papers()))
    st = s["stages"]
    assert s["topic_slug"] == "spec-decoding"
    assert st["extract"]["done"] == 4 and st["compare"]["status"] == "ok" and st["synthesize"]["status"] == "ok"
    assert "technique_x_dataset" in s["matrices"]
    assert not coverage.KV_COLUMNS & set(s["matrices"])      # kv-built matrices left out, not empty
    records = [orchestrator.VerifiedPaper(**orchestrator._read(f)).record
               for f in sorted((tmp_path / "r" / "verify").glob("*.json"))]
    assert records and all(r.kv is None for r in records)
    assert s["cells"] == len(coverage.build(fixtures.records()))   # technique x dataset doesn't need kv
    assert s["gap_cards"] > 0 and st["baseline"]["status"] == "ok"


def test_build_all_skips_kv_matrices_only_when_no_record_has_kv():
    recs = fixtures.records()
    assert set(coverage.build_all(recs)) == set(coverage.COLUMNS)
    no_kv = [r.model_copy(update={"kv": None}) for r in recs]
    assert set(coverage.build_all(no_kv)) == set(coverage.COLUMNS) - coverage.KV_COLUMNS
