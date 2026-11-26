"""Token accounting and cost estimation.

Every Claude API response carries a `usage` object. We add it up across all the
API calls made for one user request, then multiply by the model's published
per-million-token rates.

Two things worth understanding:

* One user request can mean several API calls. "Find me a 2-bed and file a
  ticket" is: call 1 (Claude asks for search) -> call 2 (Claude asks for ticket)
  -> call 3 (Claude writes the answer). You pay for all three, and each one
  resends the whole conversation so far. That resend is why input tokens grow
  faster than you expect.
* Cached input is ~10% of the input price; writing to the cache is ~1.25x.
  We track those separately so the number is honest.

Rates are USD per million tokens, from the public pricing page. They are a
snapshot — treat the output as an estimate, not a bill.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# USD per 1M tokens: model_id -> (input, output)
PRICING: dict[str, tuple[float, float]] = {
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-opus-4-7": (5.00, 25.00),
    "claude-opus-4-6": (5.00, 25.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-fable-5": (10.00, 50.00),
}

CACHE_READ_MULTIPLIER = 0.1
CACHE_WRITE_MULTIPLIER = 1.25


@dataclass
class Usage:
    """Accumulated token usage. Add two together with `+`."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    api_calls: int = 0
    tool_calls: list[str] = field(default_factory=list)

    @classmethod
    def from_response(cls, response) -> "Usage":
        u = response.usage
        return cls(
            input_tokens=getattr(u, "input_tokens", 0) or 0,
            output_tokens=getattr(u, "output_tokens", 0) or 0,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
            api_calls=1,
        )

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            api_calls=self.api_calls + other.api_calls,
            tool_calls=self.tool_calls + other.tool_calls,
        )

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
        )

    def cost_usd(self, model: str) -> float | None:
        """Estimated cost in USD, or None if we don't know this model's rates."""
        rates = PRICING.get(model)
        if rates is None:
            return None
        in_rate, out_rate = rates
        return (
            self.input_tokens * in_rate
            + self.cache_read_tokens * in_rate * CACHE_READ_MULTIPLIER
            + self.cache_write_tokens * in_rate * CACHE_WRITE_MULTIPLIER
            + self.output_tokens * out_rate
        ) / 1_000_000

    def summary(self, model: str, label: str = "this request") -> str:
        cost = self.cost_usd(model)
        cost_str = f"${cost:.5f}" if cost is not None else f"unknown (no rates for {model})"
        cache_bit = ""
        if self.cache_read_tokens or self.cache_write_tokens:
            cache_bit = f" (cache read {self.cache_read_tokens:,}, write {self.cache_write_tokens:,})"
        tools_bit = f" · tools: {', '.join(self.tool_calls)}" if self.tool_calls else ""
        return (
            f"[{label}] api calls: {self.api_calls} · "
            f"in {self.input_tokens:,}{cache_bit} · out {self.output_tokens:,} · "
            f"total {self.total_tokens:,} tokens · est. cost {cost_str}{tools_bit}"
        )
