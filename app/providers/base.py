"""Provider layer: the rest of the code only talks to this interface."""
from typing import Callable, Optional, Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

# $ per million tokens: {model: (input, output)}. Left empty on purpose: set the real numbers from the
# provider's price page with register_price(); models without a registered price report cost_usd=None.
_PRICES: dict[str, tuple[float, float]] = {}


def register_price(model: str, input_per_mtok: float, output_per_mtok: float) -> None:
    _PRICES[model] = (input_per_mtok, output_per_mtok)


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> Optional[float]:
    if model not in _PRICES:
        return None
    pin, pout = _PRICES[model]
    return (input_tokens * pin + output_tokens * pout) / 1_000_000


class LLMResult(BaseModel):
    output: dict
    input_tokens: int
    output_tokens: int
    latency_ms: int
    model: str
    cost_usd: Optional[float] = None
    attempts: int = 1


class LLMProvider(Protocol):
    model: str

    def extract(self, system: str, user: str, schema: type[T], *, effort: str = "low",
                images: Optional[list[bytes]] = None) -> tuple[T, LLMResult]:
        """Return a validated instance of `schema` plus usage info."""
        ...


class MockProvider:
    """Offline provider for tests/CI. `responder(system, user, schema)` returns an instance (or dict) of `schema`."""

    def __init__(self, responder: Callable[[str, str, type], object], model: str = "mock-model"):
        self.model = model
        self.responder = responder
        self.calls: list[dict] = []

    def extract(self, system, user, schema, *, effort="low", images=None):
        self.calls.append({"system": system, "user": user, "schema": schema, "effort": effort, "images": images})
        out = self.responder(system, user, schema)
        parsed = out if isinstance(out, schema) else schema.model_validate(out)
        return parsed, LLMResult(output=parsed.model_dump(), input_tokens=len(system + user) // 4,
                                 output_tokens=200, latency_ms=1, model=self.model)
