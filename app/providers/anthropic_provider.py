"""Claude implementation of the provider layer (owner: Person B)."""
import time

import anthropic

from app.config import LLM_MODEL
from app.providers.base import LLMResult, T


class AnthropicProvider:
    def __init__(self, model: str = LLM_MODEL):
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model = model

    def extract(self, system: str, user: str, schema: type[T]) -> tuple[T, LLMResult]:
        start = time.perf_counter()
        response = self.client.messages.parse(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=schema,
        )
        if response.stop_reason == "refusal":
            raise RuntimeError(f"Model declined: {response.stop_details}")
        parsed = response.parsed_output
        return parsed, LLMResult(
            output=parsed.model_dump(),
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            latency_ms=int((time.perf_counter() - start) * 1000),
            model=self.model,
        )

    # TODO(B): add a Message Batches path for full runs (50% cheaper, async).
