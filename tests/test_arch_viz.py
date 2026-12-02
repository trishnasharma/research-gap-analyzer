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


# ---------- 3D "Tensor sizes" view ----------
import xml.etree.ElementTree as ET

import pytest

SVG_NS = "{http://www.w3.org/2000/svg}"


def _boxes(method, model, seq_len=4096):
    boxes, skipped = arch_viz.tensor_boxes(_by_method(method), fixtures.hf_configs()[model], seq_len)
    return {b["name"]: b for b in boxes}, skipped


def test_hf_configs_have_ffn_and_vocab_sizes():
    for name, cfg in fixtures.hf_configs().items():
        if isinstance(cfg, dict):
            assert cfg["intermediate_size"] > cfg["hidden_size"], name
            assert cfg["vocab_size"] >= 32000, name


def test_tensor_boxes_cover_all_tensors_with_shapes():
    boxes, skipped = _boxes("H2O", "LLaMA-7B")
    assert list(boxes) == ["Embedding", "W_Q", "W_K", "W_V", "KV cache", "FFN", "LM head"]
    assert skipped == []
    assert boxes["Embedding"]["shape"] == "vocab 32,000 x hidden 4,096"
    assert boxes["FFN"]["dims"] == (11008, 4096, 3)          # SwiGLU: gate, up, down
    assert boxes["KV cache"]["bytes"] == arch_viz.base_kv_bytes(_by_method("H2O"), 4096)


def test_gqa_kv_heads_drawn_separately_from_query_heads():
    boxes, _ = _boxes("SnapKV", "Mistral-7B-Instruct")
    assert boxes["W_Q"]["dims"][2] == 32
    assert boxes["W_K"]["dims"][2] == boxes["W_V"]["dims"][2] == 8
    assert "8 KV heads" in boxes["KV cache"]["shape"]


def test_tensor_boxes_fall_back_to_graph_and_skip_unknown_dims():
    boxes, skipped = arch_viz.tensor_boxes(_by_method("KIVI"), None)   # no config: no vocab / intermediate
    names = [b["name"] for b in boxes]
    assert "KV cache" in names and "W_Q" in names
    assert set(skipped) == {"Embedding", "FFN", "LM head"}


def test_3d_svg_is_valid_and_highlights_kv_with_compressed_size():
    g = _by_method("H2O")
    svg = arch_viz.to_3d_svg(g, fixtures.hf_configs()["LLaMA-7B"], seq_len=4096)
    root = ET.fromstring(svg)
    assert root.tag == f"{SVG_NS}svg"
    assert len(root.findall(f"{SVG_NS}g")) == 7
    assert 'class="kv-kept"' in svg
    assert f"compressed (est.): {arch_viz.human_bytes(arch_viz.compressed_kv_bytes(g, 4096))}" in svg


def test_3d_svg_without_budget_has_no_compressed_slice():
    svg = arch_viz.to_3d_svg(_by_method("SnapKV"), fixtures.hf_configs()["Mistral-7B-Instruct"], scale="sqrt")
    ET.fromstring(svg)
    assert "kv-kept" not in svg and "compressed" not in svg


def test_3d_box_size_grows_with_context_length():
    def kv_front_width(seq):
        svg = arch_viz.to_3d_svg(_by_method("H2O"), fixtures.hf_configs()["LLaMA-7B"], seq_len=seq, scale="sqrt")
        kv = next(g for g in ET.fromstring(svg).findall(f"{SVG_NS}g") if g.get("data-name") == "KV cache")
        pts = [tuple(map(float, p.split(","))) for p in kv.findall(f"{SVG_NS}polygon")[2].get("points").split()]
        return max(x for x, _ in pts) - min(x for x, _ in pts)
    assert kv_front_width(131072) > kv_front_width(4096)


def test_3d_svg_rejects_unknown_scale():
    with pytest.raises(ValueError):
        arch_viz.to_3d_svg(_by_method("H2O"), None, scale="linear")
