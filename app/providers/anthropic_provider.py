"""Claude implementation of the provider layer (owner: Person B).

B2 smoke test (needs ANTHROPIC_API_KEY):  python -m app.extract.run --txt path/to/paper.txt
"""
import base64
import time
from typing import Optional

import anthropic
from anthropic.lib._parse._transform import transform_schema
from pydantic import TypeAdapter

from app.config import LLM_MODEL
from app.providers.base import LLMResult, T, estimate_cost

EFFORTS = ("low", "medium", "high")
_RETRYABLE = (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError)


def _all_required(node):
    """Mark every property of every object as required (in place). Fields that may be empty are already
    nullable or lists, so the model writes null / [] for them. The API limits how many optional fields a
    schema may have ("Schema is too complex"), and our records are almost all optional."""
    if isinstance(node, dict):
        if node.get("type") == "object" and "properties" in node:
            node["required"] = list(node["properties"])
        for v in node.values():
            _all_required(v)
    elif isinstance(node, list):
        for v in node:
            _all_required(v)
    return node


def json_format(schema: type) -> dict:
    """The output_config.format sent to the API for a pydantic model."""
    return {"type": "json_schema", "schema": _all_required(transform_schema(TypeAdapter(schema).json_schema()))}


class AnthropicProvider:
    def __init__(self, model: str = LLM_MODEL, max_retries: int = 4, backoff_s: float = 2.0):
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model = model
        self.max_retries = max_retries
        self.backoff_s = backoff_s

    def extract(self, system: str, user: str, schema: type[T], *, effort: str = "low",
                images: Optional[list[bytes]] = None) -> tuple[T, LLMResult]:
        if effort not in EFFORTS:
            raise ValueError(f"effort must be one of {EFFORTS}")
        content: list[dict] = [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.b64encode(img).decode()}}
            for img in (images or [])
        ]
        content.append({"type": "text", "text": user})
        kwargs = dict(model=self.model, max_tokens=16000, system=system,
                      messages=[{"role": "user", "content": content}])
        fmt = json_format(schema)
        # Effort and the JSON schema both live in output_config. (Sending effort through extra_body would
        # overwrite output_config and drop the schema.) If the model rejects effort we retry without it.
        config: dict = {"format": fmt, "effort": effort}

        last: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            start = time.perf_counter()
            try:
                try:
                    response = self.client.messages.create(**kwargs, output_config=config)
                except anthropic.BadRequestError:
                    if "effort" not in config:
                        raise
                    config = {"format": fmt}
                    response = self.client.messages.create(**kwargs, output_config=config)
            except _RETRYABLE as e:
                last = e
                time.sleep(min(self.backoff_s ** attempt, 30))
                continue
            if response.stop_reason == "refusal":
                raise RuntimeError(f"Model declined: {response.stop_details}")
            if response.stop_reason == "max_tokens":
                raise RuntimeError(f"output cut off at max_tokens ({kwargs['max_tokens']})")
            text = "".join(b.text for b in response.content if b.type == "text")
            parsed = schema.model_validate_json(text)
            tin, tout = response.usage.input_tokens, response.usage.output_tokens
            return parsed, LLMResult(
                output=parsed.model_dump(), input_tokens=tin, output_tokens=tout,
                latency_ms=int((time.perf_counter() - start) * 1000), model=self.model,
                cost_usd=estimate_cost(self.model, tin, tout), attempts=attempt,
            )
        raise RuntimeError(f"provider failed after {self.max_retries} attempts") from last
