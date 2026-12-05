from app import fixtures
from ui import arch_3d
from ui.arch_3d import ModelSpec


def _spec(**method):
    return ModelSpec(label="m", layers=8, hidden=4096, heads=32, kv_heads=8, head_dim=128, method=method)


def _kept(layer):
    return sum(s.end - s.start for s in layer if s.state in ("kept", "full", "quant"))


def test_no_method_keeps_everything():
    layout, note = arch_3d.kv_layout(_spec(), 1000)
    assert all(_kept(l) == 1000 for l in layout) and "full" in note


def test_eviction_percent_and_assumed_budget():
    layout, note = arch_3d.kv_layout(_spec(family="eviction", budget="20% of KV cache"), 1000)
    assert _kept(layout[0]) == 200 and "assumed" not in note
    layout, note = arch_3d.kv_layout(_spec(family="eviction", budget="fixed token budget"), 8000, 2000)
    assert _kept(layout[0]) == 2000 and "assumed" in note


def test_sink_window_keeps_both_ends():
    layout, _ = arch_3d.kv_layout(_spec(family="sink + sliding window", budget="1024 tokens"), 8000)
    first, middle, last = layout[0]
    assert (first.start, first.end, first.state) == (0, 4, "kept")
    assert middle.state == "ghost" and last.end == 8000 and last.state == "kept"


def test_layerwise_budget_is_a_pyramid():
    layout, _ = arch_3d.kv_layout(_spec(family="eviction", granularity="layer-wise", budget="10%"), 10000)
    kept = [_kept(l) for l in layout]
    assert kept == sorted(kept, reverse=True) and kept[0] > kept[-1]


def test_quantization_thins_the_cache():
    layout, note = arch_3d.kv_layout(_spec(family="quantization", budget="2-bit"), 1000)
    quant, recent = layout[0]
    assert quant.height == 2 / 16 and recent.height == 1.0 and recent.end - recent.start == 128
    assert "2-bit" in note


def test_merging_shares_every_second_upper_layer():
    layout, _ = arch_3d.kv_layout(_spec(family="merging across layers"), 100)
    states = [l[0].state for l in layout]
    assert states[:4] == ["kept"] * 4 and states[4:] == ["kept", "shared", "kept", "shared"]


def test_bytes_kept_counts_quantized_bits():
    s = _spec(family="quantization", budget="4-bit")
    layout, _ = arch_3d.kv_layout(s, 1128)
    per = 2 * s.kv_heads * s.head_dim * 2
    assert arch_3d.kv_bytes_kept(s, layout) == s.layers * per * (1000 * 4 / 16 + 128)


def test_specs_and_figure_from_fixture_graphs():
    specs = [arch_3d.spec_from_graph(g) for g in fixtures.arch_graphs_kv()]
    assert all(specs) and specs[0].layers == 32
    fig, summary = arch_3d.figure(specs[:2], seq_len=4096)
    assert len(summary) == 2 and {"full KV cache", "kept", "how"} <= set(summary[0])
    assert any(t.type == "mesh3d" for t in fig.data)
