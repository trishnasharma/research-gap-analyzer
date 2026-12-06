"""Baseline: one prompt, same papers, same model: identify research gaps.

Owner: Person B. See docs/WORKFLOW.md.
`run` is the direct path. `submit_batch` / `collect_batch` are the Message Batches path for full runs.
"""
import json
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

from app.providers.base import LLMProvider

PROMPT_VERSION = "baseline-v1"
SYSTEM = "You are a research assistant."
USER = ("Below are the titles and abstracts of {n} papers on {topic}.\n"
        "Identify research gaps. Return 8-15 gaps, each with a short claim and a one-sentence reason.\n\n{papers}")


class BaselineGap(BaseModel):
    claim: str
    why: str = ""


class BaselineGaps(BaseModel):
    gaps: list[BaselineGap]


def build_prompt(abstracts: list[str], topic: str = "KV-cache compression for LLM inference") -> str:
    """`abstracts`: one string per paper, e.g. '<title>\\n<abstract>' (the same papers the pipeline used)."""
    body = "\n\n".join(f"[{i + 1}] {a}" for i, a in enumerate(abstracts))
    return USER.format(n=len(abstracts), topic=topic, papers=body)


def run(abstracts: list[str], provider: LLMProvider, *, effort: str = "medium",
        out_path: Optional[Path] = Path("data/baseline/baseline.json"), topic: Optional[str] = None) -> list[str]:
    """topic: the field the papers are on (default: build_prompt's KV-cache wording)."""
    prompt = build_prompt(abstracts, topic) if topic else build_prompt(abstracts)
    parsed, usage = provider.extract(SYSTEM, prompt, BaselineGaps, effort=effort)
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({
            "model": usage.model, "prompt_version": PROMPT_VERSION, "n_papers": len(abstracts),
            "gaps": [g.model_dump() for g in parsed.gaps], "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens, "cost_usd": usage.cost_usd, "latency_ms": usage.latency_ms,
        }, indent=2))
    return [g.claim for g in parsed.gaps]


def submit_batch(client, model: str, jobs: list[tuple[str, str, str]], max_tokens: int = 8000) -> str:
    """jobs = [(custom_id, system, user)]. `client` = anthropic.Anthropic(). Returns the batch id."""
    batch = client.messages.batches.create(requests=[
        {"custom_id": cid, "params": {"model": model, "max_tokens": max_tokens, "system": s,
                                       "messages": [{"role": "user", "content": u}]}}
        for cid, s, u in jobs])
    return batch.id


def collect_batch(client, batch_id: str) -> Optional[dict[str, str]]:
    """None while processing; else {custom_id: text} for the requests that succeeded."""
    if client.messages.batches.retrieve(batch_id).processing_status != "ended":
        return None
    return {r.custom_id: "".join(c.text for c in r.result.message.content if c.type == "text")
            for r in client.messages.batches.results(batch_id) if r.result.type == "succeeded"}
