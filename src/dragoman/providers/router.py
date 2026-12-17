"""OpenAI-compatible, Anthropic Claude, and CLI Harness (`agy` / `gemini` CLI) providers."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from typing import TypeVar

import httpx
from pydantic import BaseModel

from dragoman.config import ProviderConfig
from dragoman.providers.base import (
    LLMProvider,
    UsageMetrics,
    estimate_call_usd,
    parse_structured_output,
)
from dragoman.providers.gemini_api import GeminiAPIProvider

T = TypeVar("T", bound=BaseModel)


def _append_schema_instruction(system_prompt: str, response_model: type[BaseModel]) -> str:
    schema_str = json.dumps(response_model.model_json_schema(), ensure_ascii=False, indent=2)
    return (
        f"{system_prompt}\n\n"
        "【输出格式硬性约束】\n"
        "你必须仅输出一个合法的 JSON 对象（不要包含任何额外解释文字或 Markdown 前后缀），"
        f"严格符合以下 JSON Schema：\n```json\n{schema_str}\n```"
    )


class OpenAICompatibleProvider(LLMProvider):
    """Supports OpenAI, DeepSeek, Qwen, OpenRouter, SiliconFlow, and local Ollama / vLLM."""

    def __init__(self, cfg: ProviderConfig) -> None:
        self.cfg = cfg
        self.base_url = (cfg.base_url or "https://api.openai.com/v1").rstrip("/")
        self.api_key = os.environ.get(cfg.api_key_env, "local-no-key").strip()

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
        full_system = _append_schema_instruction(system_prompt, response_model)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            **self.cfg.extra_headers,
        }
        payload = {
            "model": model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": full_system},
                {"role": "user", "content": user_prompt},
            ],
        }

        last_err: Exception | None = None
        async with httpx.AsyncClient(timeout=self.cfg.timeout_seconds) as client:
            for attempt in range(4):
                try:
                    resp = await client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"]
                    usage = data.get("usage") or {}
                    in_tok = int(usage.get("prompt_tokens", 0))
                    out_tok = int(usage.get("completion_tokens", 0))
                    cache_tok = int(
                        usage.get("prompt_cache_hit_tokens", 0)
                        or (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                    )
                    parsed = parse_structured_output(content, response_model)
                    return parsed, UsageMetrics(
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        cached_tokens=cache_tok,
                        estimated_usd=estimate_call_usd(model, in_tok, out_tok, cache_tok),
                    )
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    if attempt < 3:
                        await asyncio.sleep(2.0 * (2**attempt))

        raise RuntimeError(f"OpenAI-compatible provider ({self.base_url}) failed: {last_err}") from last_err


class AnthropicProvider(LLMProvider):
    """Native Anthropic Claude Messages API with automatic ephemeral Prompt Caching on System Prefix."""

    def __init__(self, cfg: ProviderConfig) -> None:
        self.cfg = cfg
        self.base_url = (cfg.base_url or "https://api.anthropic.com/v1").rstrip("/")
        self.api_key = os.environ.get(cfg.api_key_env, "").strip()
        if not self.api_key:
            raise RuntimeError(f"Missing `{cfg.api_key_env}` for Anthropic provider.")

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
        full_system = _append_schema_instruction(system_prompt, response_model)
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
            **self.cfg.extra_headers,
        }
        system_block: dict = {"type": "text", "text": full_system}
        if use_context_cache:
            system_block["cache_control"] = {"type": "ephemeral"}

        payload = {
            "model": model,
            "max_tokens": 8192,
            "temperature": temperature,
            "system": [system_block],
            "messages": [{"role": "user", "content": user_prompt}],
        }

        last_err: Exception | None = None
        async with httpx.AsyncClient(timeout=self.cfg.timeout_seconds) as client:
            for attempt in range(4):
                try:
                    resp = await client.post(f"{self.base_url}/messages", headers=headers, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    text_blocks = [b["text"] for b in data.get("content", []) if b.get("type") == "text"]
                    raw_text = "\n".join(text_blocks)
                    usage = data.get("usage") or {}
                    cache_read = int(usage.get("cache_read_input_tokens", 0))
                    in_tok = int(usage.get("input_tokens", 0)) + cache_read
                    out_tok = int(usage.get("output_tokens", 0))
                    parsed = parse_structured_output(raw_text, response_model)
                    return parsed, UsageMetrics(
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        cached_tokens=cache_read,
                        estimated_usd=estimate_call_usd(model, in_tok, out_tok, cache_read),
                    )
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    if attempt < 3:
                        await asyncio.sleep(2.0 * (2**attempt))

        raise RuntimeError(f"Anthropic provider failed: {last_err}") from last_err


class CLIHarnessProvider(LLMProvider):
    """Headless subprocess wrapper around `agy` (Antigravity CLI) or `gemini` CLI to use Google AI Ultra OAuth quota."""

    def __init__(self, cfg: ProviderConfig) -> None:
        self.cfg = cfg
        self.binary = shutil.which(cfg.cli_binary)
        if not self.binary:
            raise RuntimeError(
                f"CLI binary `{cfg.cli_binary}` was not found in PATH. "
                f"Install & sign into `{cfg.cli_binary}` with your Google AI Ultra account, "
                f"or use `gemini_api` with GEMINI_API_KEY."
            )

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
        combined_prompt = (
            f"{_append_schema_instruction(system_prompt, response_model)}\n\n"
            "请勿调用任何本地文件写入或 Shell 工具，直接在标准输出返回上述 JSON 对象。\n\n"
            f"{user_prompt}"
        )

        cmd = [self.binary]
        if model:
            cmd.extend(["--model", model])
        cmd.extend(["-p", "Read prompt from stdin and output ONLY valid JSON."])

        last_err: Exception | None = None
        for attempt in range(3):
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(input=combined_prompt.encode("utf-8")),
                    timeout=self.cfg.timeout_seconds,
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"CLI `{self.cfg.cli_binary}` exited {proc.returncode}: {stderr_b.decode('utf-8', 'replace')[:400]}"
                    )
                parsed = parse_structured_output(stdout_b.decode("utf-8", "replace"), response_model)
                # Subscription quota consumption (0 marginal API USD)
                return parsed, UsageMetrics(estimated_usd=0.0)
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < 2:
                    await asyncio.sleep(3.0 * (attempt + 1))

        raise RuntimeError(f"CLI harness `{self.cfg.cli_binary}` failed: {last_err}") from last_err


def build_provider(cfg: ProviderConfig) -> LLMProvider:
    """Factory instantiating the configured LLMProvider implementation."""
    if cfg.type == "gemini_api":
        return GeminiAPIProvider(cfg)
    if cfg.type == "openai_compatible":
        return OpenAICompatibleProvider(cfg)
    if cfg.type == "anthropic":
        return AnthropicProvider(cfg)
    if cfg.type == "cli_harness":
        return CLIHarnessProvider(cfg)
    raise ValueError(f"Unknown provider type: {cfg.type}")
