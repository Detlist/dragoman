"""Project configuration (dragoman.yaml) supporting multi-provider routing and fine-grained chunking parameters."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class ProviderConfig(BaseModel):
    """Connection configuration for an LLM backend."""

    type: Literal["gemini_api", "openai_compatible", "anthropic", "cli_harness"] = "gemini_api"
    api_key_env: str = "GEMINI_API_KEY"
    base_url: str | None = None
    cli_binary: Literal["agy", "gemini"] = "gemini"
    max_concurrency: int = 3
    timeout_seconds: int = 180
    extra_headers: dict[str, str] = Field(default_factory=dict)


class StageRoute(BaseModel):
    """Model selection and generation parameters for a specific pipeline stage."""

    provider: str = "gemini_api"
    model: str = "gemini-2.5-pro"
    temperature: float = 0.2
    thinking_budget: int | None = None
    use_context_cache: bool = True
    use_batch: bool = False


class ChunkingConfig(BaseModel):
    """Sliding window chunking parameters."""

    target_tokens: int = Field(default=1400, description="Target source token budget per chunk (~900-1300 words)")
    max_tokens: int = Field(default=2100, description="Hard ceiling before forcing a paragraph boundary split")
    prev_context_blocks: int = Field(default=2, description="Read-only preceding blocks (source + zh) for continuity")
    next_context_blocks: int = Field(default=1, description="Read-only lookahead source blocks")


class ReaderConfig(BaseModel):
    """Interactive HTML reader generation preferences."""

    default_mode: Literal["bilingual", "zh", "en"] = "bilingual"
    default_theme: Literal["paper", "light", "dark"] = "paper"
    enable_term_tooltips: bool = True
    export_cleaned_markdown: bool = True


class DragomanConfig(BaseModel):
    """Top-level book project configuration stored in dragoman.yaml."""

    book_slug: str = "book"
    source_pdf: str = "source.pdf"
    source_lang: str = "en"
    target_lang: str = "zh-CN"
    domain: str = "philosophy"

    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    reader: ReaderConfig = Field(default_factory=ReaderConfig)

    providers: dict[str, ProviderConfig] = Field(
        default_factory=lambda: {
            "gemini_api": ProviderConfig(
                type="gemini_api",
                api_key_env="GEMINI_API_KEY",
                max_concurrency=4,
            ),
            "gemini_cli_harness": ProviderConfig(
                type="cli_harness",
                cli_binary="gemini",
                max_concurrency=1,
            ),
            "agy_cli_harness": ProviderConfig(
                type="cli_harness",
                cli_binary="agy",
                max_concurrency=1,
            ),
            "deepseek": ProviderConfig(
                type="openai_compatible",
                api_key_env="DEEPSEEK_API_KEY",
                base_url="https://api.deepseek.com/v1",
                max_concurrency=4,
            ),
            "openrouter": ProviderConfig(
                type="openai_compatible",
                api_key_env="OPENROUTER_API_KEY",
                base_url="https://openrouter.ai/api/v1",
                max_concurrency=4,
            ),
            "claude": ProviderConfig(
                type="anthropic",
                api_key_env="ANTHROPIC_API_KEY",
                max_concurrency=3,
            ),
            "ollama_local": ProviderConfig(
                type="openai_compatible",
                api_key_env="OLLAMA_API_KEY",
                base_url="http://localhost:11434/v1",
                max_concurrency=1,
            ),
        }
    )

    routing: dict[Literal["bible_scan", "translate", "notes_translate"], StageRoute] = Field(
        default_factory=lambda: {
            "bible_scan": StageRoute(
                provider="gemini_api",
                model="gemini-2.5-pro",
                temperature=0.15,
                thinking_budget=4096,
                use_context_cache=False,
            ),
            "translate": StageRoute(
                provider="gemini_api",
                model="gemini-2.5-pro",
                temperature=0.2,
                thinking_budget=1536,
                use_context_cache=True,
                use_batch=False,
            ),
            "notes_translate": StageRoute(
                provider="gemini_api",
                model="gemini-2.5-flash",
                temperature=0.1,
                thinking_budget=0,
                use_context_cache=False,
            ),
        }
    )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.model_dump(mode="json")
        path.write_text(
            yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=100),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> DragomanConfig:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls.model_validate(raw)
