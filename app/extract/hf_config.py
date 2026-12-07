"""Base-model numbers from Hugging Face (owner: Person C, used by B's architecture pass).

Papers name their base model ("LLaMA-7B", "Mistral-7B-Instruct-v0.2") but rarely list its layers and
heads. This module finds the model's config.json and turns it into BaseModelConfig fields:

    1. evals/hf_configs.json        reference configs kept in the repo (no network)
    2. data/hf_cache/<name>.json    configs fetched in earlier runs (no network)
    3. the Hugging Face Hub         search by name, then read config.json from the first candidate
                                    that serves one (official repos are often gated; public mirrors
                                    such as NousResearch/... serve the same config). Only with
                                    allow_network=True; HF_TOKEN in .env is used if set.

Only the public model name is sent to the Hub.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "evals" / "hf_configs.json"
CACHE_DIR = ROOT / "data" / "hf_cache"
HUB = "https://huggingface.co"
SKIP_REPO = re.compile(r"gguf|gptq|awq|exl2|mlx|onnx|int4|int8|4bit|8bit|2layer|tiny|lora|adapter", re.I)

# config.json key names differ by model family; first one present wins.
KEYS = {
    "n_layers": ("num_hidden_layers", "n_layer", "n_layers", "num_layers"),
    "n_heads": ("num_attention_heads", "n_head", "n_heads"),
    "n_kv_heads": ("num_key_value_heads", "num_kv_heads", "multi_query_group_num"),
    "hidden_size": ("hidden_size", "n_embd", "d_model"),
    "head_dim": ("head_dim",),
    "max_context": ("max_position_embeddings", "n_positions", "max_seq_len", "seq_length"),
}

Fetch = Callable[[str], Optional[dict]]
SIZE = re.compile(r"\d+(\.\d+)?\s*[bm](?![a-z])|\d+x\d+b", re.I)      # "7B", "6.7b", "125M", "8x7B"


# "Llama 1-7B", "LLaMA-1 7B", "LLaMA v1-13B" all mean the first LLaMA, stored as "LLaMA-7B" etc. The
# separator after the 1 is required, so "LLaMA 13B" keeps its 13.
LLAMA_V1 = re.compile(r"(llama)[\s_-]*v?1(?=[\s_-]+\d)", re.I)


def key(name: str) -> str:
    """Comparable form of a model name: 'Llama-2-7b-hf' == 'llama 2 7B', 'Llama 1-7B' == 'LLaMA-7B'."""
    name = LLAMA_V1.sub(r"\1", name)
    return re.sub(r"[^a-z0-9.]", "", name.lower().replace("-hf", "").replace("_", ""))


def to_fields(cfg: dict) -> dict:
    """BaseModelConfig fields (without name) from a config.json; missing ones are None."""
    cfg = {**cfg.get("text_config", {}), **cfg}         # multimodal configs nest the LM
    out = {}
    for field, names in KEYS.items():
        out[field] = next((cfg[n] for n in names if isinstance(cfg.get(n), int)), None)
    if cfg.get("multi_query") and not out["n_kv_heads"]:
        out["n_kv_heads"] = 1
    if out["n_heads"] and not out["n_kv_heads"]:
        out["n_kv_heads"] = out["n_heads"]               # no GQA key = plain multi-head attention
    if out["hidden_size"] and out["n_heads"] and not out["head_dim"]:
        out["head_dim"] = out["hidden_size"] // out["n_heads"]
    return out


def _http_json(url: str) -> Optional[dict | list]:
    headers = {"User-Agent": "gap-analyzer/0.1"}
    if os.getenv("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=20) as r:
            return json.loads(r.read())
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None


def hub_fetch(path: str) -> Optional[dict | list]:
    return _http_json(f"{HUB}/{path}")


def candidates(name: str, repo_hint: Optional[str], fetch: Fetch) -> list[str]:
    """Repo ids to try, best first: the paper's own repo id, then Hub search results whose name matches."""
    out = [repo_hint] if repo_hint and "/" in repo_hint else []
    found = fetch(f"api/models?search={urllib.parse.quote(name)}&sort=downloads&direction=-1&limit=20") or []
    want = key(name)
    for m in found if isinstance(found, list) else []:
        repo = m.get("id", "")
        base = key(repo.split("/")[-1])
        if SKIP_REPO.search(repo) or not base.startswith(want):
            continue
        out.append(repo)
    exact = [r for r in out if key(r.split("/")[-1]) == want]
    return list(dict.fromkeys(exact + out))


def lookup(name: str, repo_hint: Optional[str] = None, *, allow_network: bool = False,
           fetch: Fetch = hub_fetch, reference: Path = REFERENCE,
           cache_dir: Optional[Path] = CACHE_DIR) -> Optional[tuple[str, dict]]:
    """(source, BaseModelConfig fields) for a model name, or None. source is 'reference:<name>',
    'huggingface:<repo>' (fetched now or cached)."""
    if not name or not name.strip():
        return None
    k = key(name)
    if reference.exists():
        for ref, cfg in json.loads(reference.read_text(encoding="utf-8")).items():
            if isinstance(cfg, dict) and key(ref) == k:
                return f"reference:{ref}", to_fields(cfg)
    cached = cache_dir / f"{k}.json" if cache_dir else None
    if cached and cached.exists():
        data = json.loads(cached.read_text(encoding="utf-8"))
        return f"huggingface:{data['repo']}", to_fields(data["config"])
    if not allow_network or not SIZE.search(name):
        return None                 # a bare family name ("OPT") would match some arbitrary size
    for repo in candidates(name, repo_hint, fetch)[:6]:
        cfg = fetch(f"{repo}/resolve/main/config.json")
        if not isinstance(cfg, dict):
            continue
        fields = to_fields(cfg)
        if fields["n_layers"] and fields["n_heads"] and fields["hidden_size"]:
            if cached:
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_text(json.dumps({"name": name, "repo": repo, "config": cfg}, indent=2),
                                  encoding="utf-8")
            return f"huggingface:{repo}", fields
    return None
