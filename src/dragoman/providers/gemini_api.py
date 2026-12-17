"""Native Google GenAI SDK provider supporting strict response_schema, thinking budget, and Batch JSONL export."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

from dragoman.config import ProviderConfig
from dragoman.providers.base import (
    LLMProvider,
    UsageMetrics,
    estimate_call_usd,
    parse_structured_output,
)

T = TypeVar("T", bound=BaseModel)


class GeminiAPIProvider(LLMProvider):
    """First-class Gemini Developer API / Vertex AI provider via `google-genai`."""

    def __init__(self, cfg: ProviderConfig) -> None:
        self.cfg = cfg
        api_key = os.environ.get(cfg.api_key_env, "").strip()
        if not api_key:
            raise RuntimeError(
                f"Environment variable `{cfg.api_key_env}` is not set. "
                f"Export your Google AI Studio API key (`export {cfg.api_key_env}=...`) "
                f"or switch routing in dragoman.yaml to `cli_harness` / another provider."
            )
        http_opts = types.HttpOptions(timeout=cfg.timeout_seconds * 1000)
        self.client = genai.Client(api_key=api_key, http_options=http_opts)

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
        gen_cfg_kwargs: dict = {
            "system_instruction": system_prompt,
            "temperature": temperature,
            "response_mime_type": "application/json",
            "response_schema": response_model,
        }
        if thinking_budget is not None:
            gen_cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=thinking_budget)

        config = types.GenerateContentConfig(**gen_cfg_kwargs)

        last_err: Exception | None = None
        for attempt in range(4):
            try:
                response = await self.client.aio.models.generate_content(
                    model=model,
                    contents=user_prompt,
                    config=config,
                )
                um = response.usage_metadata
                in_tok = int(getattr(um, "prompt_token_count", 0) or 0)
                out_tok = int(getattr(um, "candidates_token_count", 0) or 0)
                cache_tok = int(getattr(um, "cached_content_token_count", 0) or 0)
                thought_tok = int(getattr(um, "thoughts_token_count", 0) or 0)

                parsed_obj = getattr(response, "parsed", None)
                if isinstance(parsed_obj, response_model):
                    result = parsed_obj
                else:
                    result = parse_structured_output(response.text or "", response_model)

                metrics = UsageMetrics(
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cached_tokens=cache_tok,
                    thought_tokens=thought_tok,
                    estimated_usd=estimate_call_usd(model, in_tok, out_tok, cache_tok, thought_tok),
                )
                return result, metrics
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < 3:
                    await asyncio.sleep(2.0 * (2**attempt))

        raise RuntimeError(f"Gemini API failed after 4 attempts on model `{model}`: {last_err}") from last_err

    @staticmethod
    def build_batch_jsonl_line(
        *,
        custom_id: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[BaseModel],
        temperature: float = 0.2,
    ) -> str:
        """Build a single Gemini Batch API JSONL request line (50% token discount)."""
        record = {
            "key": custom_id,
            "request": {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generation_config": {
                    "temperature": temperature,
                    "response_mime_type": "application/json",
                    "response_json_schema": response_model.model_json_schema(),
                },
            },
        }
        return json.dumps(record, ensure_ascii=False)

    async def submit_batch_file(self, *, model: str, jsonl_path: Path) -> str:
        """Upload a JSONL batch file and start an asynchronous 50%-off Gemini Batch job."""
        uploaded = await self.client.aio.files.upload(
            file=str(jsonl_path),
            config=types.UploadFileConfig(mime_type="jsonl"),
        )
        job = await self.client.aio.batches.create(
            model=model,
            src=uploaded.name,
        )
        return str(job.name)
