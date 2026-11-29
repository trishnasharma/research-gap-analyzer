from app import fixtures
from ui import arch_viz


def _by_method(name):
    for g in fixtures.arch_graphs_kv():
        if arch_viz.params(arch_viz.node_by_type(g, "kv_method"))["name"] == name:
            return g
    raise KeyError(name)


def test_dot_contains_block_and_method_edge():
    dot = arch_viz.to_dot(_by_method("H2O"))
    assert dot.startswith("digraph G {") and dot.rstrip().endswith("}")
    assert "cluster_block" in dot and "x 32 layers" in dot
    assert '"method" -> "kv"' in dot and "compresses" in dot


def test_kv_cache_bytes_llama2_7b_4k_fp16_is_2_gib():
    assert arch_viz.kv_cache_bytes(32, 32, 128, 4096) == 2 * 1024**3


def test_gqa_model_has_quarter_the_cache():
    full_mha = arch_viz.base_kv_bytes(_by_method("StreamingLLM"), 8192)   # Llama-2-7B, 32 KV heads
    full_gqa = arch_viz.base_kv_bytes(_by_method("SnapKV"), 8192)         # Mistral-7B, 8 KV heads
    assert full_gqa == full_mha / 4


def test_compressed_estimates_from_budget():
    h2o = _by_method("H2O")
    assert arch_viz.compressed_kv_bytes(h2o, 4096) == arch_viz.base_kv_bytes(h2o, 4096) * 0.2
    kivi = _by_method("KIVI")
    assert arch_viz.compressed_kv_bytes(kivi, 4096) == arch_viz.base_kv_bytes(kivi, 4096) * 2 / 16
    assert arch_viz.compressed_kv_bytes(_by_method("SnapKV"), 4096) is None


def test_diff_finds_attention_and_method_changes():
    rows, hl_a, hl_b = arch_viz.diff_graphs(_by_method("StreamingLLM"), _by_method("SnapKV"))
    settings = {(r["component"], r["setting"]) for r in rows}
    assert ("attention", "num_kv_heads") in settings
    assert ("kv_method", "family") in settings
    assert hl_a["kv_method"]["status"] == "changed"


def test_config_check_matches_reference():
    configs = fixtures.hf_configs()
    rows = arch_viz.check_against_config(_by_method("PyramidKV"), configs["Llama-3-8B-Instruct"])
    assert all(r["match"] for r in rows)
