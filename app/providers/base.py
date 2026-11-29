"""Provider layer: the rest of the code only talks to this interface."""
from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMResult(BaseModel):
    output: dict
    input_tokens: int
    output_tokens: int
    latency_ms: int
    model: str


class LLMProvider(Protocol):
    def extract(self, system: str, user: str, schema: type[T]) -> tuple[T, LLMResult]:
        """Return a validated instance of `schema` plus usage info."""
        ...
