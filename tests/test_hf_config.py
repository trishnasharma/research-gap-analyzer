"""HF config lookup, offline: the Hub is replaced by a stub."""
import json

from app.extract import hf_config

LLAMA2 = {"num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 32, "hidden_size": 4096,
          "max_position_embeddings": 4096}


def test_to_fields_handles_family_key_names():
    assert hf_config.to_fields(LLAMA2) == {"n_layers": 32, "n_heads": 32, "n_kv_heads": 32, "hidden_size": 4096,
                                          "head_dim": 128, "max_context": 4096}
    falcon = hf_config.to_fields({"n_layer": 32, "n_head": 71, "hidden_size": 4544, "multi_query": True})
    assert falcon["n_layers"] == 32 and falcon["n_kv_heads"] == 1 and falcon["head_dim"] == 64
    opt = hf_config.to_fields({"num_hidden_layers": 32, "num_attention_heads": 32, "hidden_size": 4096})
    assert opt["n_kv_heads"] == 32                         # no GQA key: plain multi-head attention


def test_reference_file_needs_no_network(tmp_path):
    src, f = hf_config.lookup("llama-2-7b-hf", fetch=lambda p: (_ for _ in ()).throw(AssertionError("network")),
                              cache_dir=tmp_path)
    assert src == "reference:Llama-2-7B" and f["n_layers"] == 32


def test_hub_search_skips_gated_and_quantized_repos_and_caches(tmp_path):
    calls = []

    def fake(path):
        calls.append(path)
        if path.startswith("api/models"):
            return [{"id": "meta-llama/Llama-9-7b-hf"}, {"id": "TheBloke/Llama-9-7B-GGUF"},
                    {"id": "mirror/Llama-9-7b-hf"}, {"id": "other/unrelated-model"}]
        return None if path.startswith("meta-llama/") else (LLAMA2 if path.startswith("mirror/") else None)

    src, f = hf_config.lookup("Llama-9-7B", allow_network=True, fetch=fake, cache_dir=tmp_path,
                              reference=tmp_path / "none.json")
    assert src == "huggingface:mirror/Llama-9-7b-hf" and f["hidden_size"] == 4096
    assert not any("GGUF" in c for c in calls)
    cached = json.loads((tmp_path / "llama97b.json").read_text())
    assert cached["repo"] == "mirror/Llama-9-7b-hf"
    again = hf_config.lookup("Llama-9-7B", fetch=lambda p: None, cache_dir=tmp_path, reference=tmp_path / "none.json")
    assert again[0] == "huggingface:mirror/Llama-9-7b-hf"   # served from the cache, no network


def test_no_network_unless_allowed(tmp_path):
    assert hf_config.lookup("Unknown-Model-1B", fetch=lambda p: LLAMA2, cache_dir=tmp_path,
                            reference=tmp_path / "none.json") is None


def test_name_without_size_is_not_looked_up(tmp_path):
    assert hf_config.lookup("OPT", allow_network=True, fetch=lambda p: (_ for _ in ()).throw(AssertionError("network")),
                            cache_dir=tmp_path, reference=tmp_path / "none.json") is None


def test_search_needs_the_full_name_not_a_bigger_sibling(tmp_path):
    def fake(path):
        if path.startswith("api/models"):
            return [{"id": "facebook/opt-125m"}, {"id": "facebook/opt-6.7b"}]
        return LLAMA2
    src, _ = hf_config.lookup("OPT-6.7B", allow_network=True, fetch=fake, cache_dir=tmp_path,
                              reference=tmp_path / "none.json")
    assert src == "huggingface:facebook/opt-6.7b"
