"""Base LLM provider abstraction, token/cost calculator, and resilient JSON extractor."""

from __future__ import annotations

import abc
import json
import re
from dataclasses import dataclass
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


@dataclass
class UsageMetrics:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    thought_tokens: int = 0
    estimated_usd: float = 0.0


# Reference pricing table (USD per 1M tokens: input, output, cached_input)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float, float]] = {
    "gemini-2.5-flash-lite": (0.10, 0.40, 0.025),
    "gemini-2.5-flash": (0.30, 2.50, 0.075),
    "gemini-2.5-pro": (1.25, 10.00, 0.31),
    "gemini-3.1-flash-lite": (0.25, 1.50, 0.05),
    "gemini-3.8-flash": (0.75, 3.75, 0.15),
    "gemini-3.1-pro": (2.00, 12.00, 0.25),
    "gemini-4-hydrogen": (1.50, 7.50, 0.15),
    "gemini-4-neon": (3.00, 15.00, 0.30),
    "gemini-4-carbon": (4.00, 20.00, 0.40),
    "deepseek-chat": (0.27, 1.10, 0.07),
    "deepseek-reasoner": (0.55, 2.19, 0.14),
    "claude-sonnet-4-6": (3.00, 15.00, 0.30),
    "claude-opus-4-6": (5.00, 25.00, 0.50),
}


def estimate_call_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
    thought_tokens: int = 0,
    batch_discount: bool = False,
) -> float:
    """Compute approximate USD cost from token metrics."""
    m_low = model.lower()
    rates = (2.00, 12.00, 0.25)  # sensible mid-tier default
    for key, val in MODEL_PRICING_PER_1M.items():
        if key in m_low:
            rates = val
            break
    in_rate, out_rate, cache_rate = rates
    uncached_in = max(0, input_tokens - cached_tokens)
    billable_out = output_tokens + thought_tokens
    usd = (uncached_in * in_rate + cached_tokens * cache_rate + billable_out * out_rate) / 1_000_000.0
    if batch_discount:
        usd *= 0.5
    return usd


def extract_json_payload(raw_text: str) -> str:
    """Extract clean JSON object from markdown code fences or noisy CLI stdout."""
    s = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, re.DOTALL)
    if fence:
        return fence.group(1).strip()
    first_brace = s.find("{")
    last_brace = s.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        return s[first_brace : last_brace + 1]
    return s


def parse_structured_output(raw_text: str, response_model: type[T]) -> T:
    """Validate raw JSON string against a Pydantic model."""
    payload = extract_json_payload(raw_text)
    data = json.loads(payload)
    return response_model.model_validate(data)


class LLMProvider(abc.ABC):
    """Unified async interface across Gemini SDK, OpenAI-compatible APIs, Anthropic, and CLI harnesses."""

    @abc.abstractmethod
    async def generate_structured(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.2,
        thinking_budget: int | None = None,
        use_context_cache: bool = False,
    ) -> tuple[T, UsageMetrics]:
        """Generate a validated Pydantic object and token usage metrics."""
