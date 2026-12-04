"""Claude implementation of the provider layer (owner: Person B).

B2 smoke test (needs ANTHROPIC_API_KEY):  python -m app.extract.run --txt path/to/paper.txt
"""
import base64
import time
from typing import Optional

import anthropic

from app.config import LLM_MODEL
from app.providers.base import LLMResult, T, estimate_cost

EFFORTS = ("low", "medium", "high")
_RETRYABLE = (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError)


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
                      messages=[{"role": "user", "content": content}], output_format=schema)
        # `effort` goes in output_config on models that support it; if the API rejects it we retry without.
        extra: Optional[dict] = {"output_config": {"effort": effort}}

        last: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            start = time.perf_counter()
            try:
                try:
                    response = self.client.messages.parse(**kwargs, **({"extra_body": extra} if extra else {}))
                except anthropic.BadRequestError:
                    if not extra:
                        raise
                    extra = None
                    response = self.client.messages.parse(**kwargs)
            except _RETRYABLE as e:
                last = e
                time.sleep(min(self.backoff_s ** attempt, 30))
                continue
            if response.stop_reason == "refusal":
                raise RuntimeError(f"Model declined: {response.stop_details}")
            parsed = response.parsed_output
            tin, tout = response.usage.input_tokens, response.usage.output_tokens
            return parsed, LLMResult(
                output=parsed.model_dump(), input_tokens=tin, output_tokens=tout,
                latency_ms=int((time.perf_counter() - start) * 1000), model=self.model,
                cost_usd=estimate_cost(self.model, tin, tout), attempts=attempt,
            )
        raise RuntimeError(f"provider failed after {self.max_retries} attempts") from last
