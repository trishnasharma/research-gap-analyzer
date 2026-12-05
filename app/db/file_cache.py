"""Extract-once cache on disk, for working without the Postgres container.

Owner: Person A. Same key and calls as the ``extractions`` helpers in ``app/db/store.py``:
one JSON file per (paper, pass, pdf_hash, model, prompt_version, schema_version) under
``data/extractions/``. Change the prompt without bumping PROMPT_VERSION and you get the old
output back, by design.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Optional

from app.schemas import SCHEMA_VERSION

EXTRACTIONS_DIR = Path("data/extractions")


def _path(root: Path, paper_id: str, pass_: str, pdf_hash: str, model: str, prompt_version: str, schema_version: str) -> Path:
    digest = hashlib.sha256("|".join((pdf_hash, model, prompt_version, schema_version)).encode()).hexdigest()[:12]
    return Path(root) / pass_ / f"{re.sub(r'[:/]', '_', paper_id)}__{digest}.json"


def get_extraction(
    paper_id: str, pass_: str, model: str, prompt_version: str, *,
    pdf_hash: str = "", schema_version: str = SCHEMA_VERSION, root: Path = EXTRACTIONS_DIR,
) -> Optional[dict[str, Any]]:
    """The cached LLM output for this exact key, or None if it has to be run."""
    path = _path(root, paper_id, pass_, pdf_hash, model, prompt_version, schema_version)
    return json.loads(path.read_text(encoding="utf-8"))["output"] if path.exists() else None


def save_extraction(
    paper_id: str, pass_: str, model: str, prompt_version: str, output: dict[str, Any], *,
    pdf_hash: str = "", schema_version: str = SCHEMA_VERSION, input_tokens: Optional[int] = None,
    output_tokens: Optional[int] = None, cost_usd: Optional[float] = None,
    latency_ms: Optional[int] = None, root: Path = EXTRACTIONS_DIR,
) -> Path:
    path = _path(root, paper_id, pass_, pdf_hash, model, prompt_version, schema_version)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "paper_id": paper_id, "pass": pass_, "pdf_hash": pdf_hash, "model": model,
        "prompt_version": prompt_version, "schema_version": schema_version,
        "input_tokens": input_tokens, "output_tokens": output_tokens,
        "cost_usd": cost_usd, "latency_ms": latency_ms, "output": output,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def cost_summary(root: Path = EXTRACTIONS_DIR) -> list[dict[str, Any]]:
    """Calls, tokens, cost and latency per (pass, model), from every cached extraction."""
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted(Path(root).glob("*/*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        g = groups.setdefault((row["pass"], row["model"]), {
            "pass": row["pass"], "model": row["model"], "calls": 0,
            "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "latency_ms": 0,
        })
        g["calls"] += 1
        for field in ("input_tokens", "output_tokens", "cost_usd", "latency_ms"):
            g[field] += row.get(field) or 0
    for g in groups.values():
        g["cost_usd"] = round(g["cost_usd"], 5)
    return list(groups.values())
