"""Zero-overlap sliding-window chunker with quote-attachment heuristics and token estimation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from dragoman.config import ChunkingConfig
from dragoman.models import BlockState, BlockType, ChapterState

RE_CJK_CHAR = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
RE_LATIN_WORD = re.compile(r"[A-Za-zÀ-ÿ0-9]+")


def estimate_tokens(text: str) -> int:
    """Fast, deterministic offline token estimator calibrated for Gemini BPE on English + Chinese."""
    if not text:
        return 0
    cjk_count = len(RE_CJK_CHAR.findall(text))
    non_cjk = RE_CJK_CHAR.sub(" ", text)
    words = len(RE_LATIN_WORD.findall(non_cjk))
    punct = max(0, len(non_cjk.strip()) - words * 5) // 6
    # ~1.33 tokens per English word, ~0.85 tokens per CJK char in Gemini's multilingual vocabulary
    return max(1, int(words * 1.33 + cjk_count * 0.85 + punct))


@dataclass
class TranslationChunk:
    """A single translation unit containing read-only sliding context and target blocks."""

    chunk_id: str
    chapter_id: str
    chapter_title_en: str
    target_indices: list[int] = field(default_factory=list)
    target_blocks: list[BlockState] = field(default_factory=list)
    prev_indices: list[int] = field(default_factory=list)
    next_indices: list[int] = field(default_factory=list)
    estimated_target_tokens: int = 0


def build_chapter_chunks(chapter: ChapterState, cfg: ChunkingConfig) -> list[TranslationChunk]:
    """Partition a chapter's blocks into section-bounded, quote-aware chunks with sliding context indices."""
    blocks = chapter.blocks
    n = len(blocks)
    if n == 0:
        return []

    chunks: list[TranslationChunk] = []
    cur_indices: list[int] = []
    cur_tokens = 0

    def _flush_chunk() -> None:
        nonlocal cur_indices, cur_tokens
        if not cur_indices:
            return
        first_i, last_i = cur_indices[0], cur_indices[-1]
        prev_start = max(0, first_i - cfg.prev_context_blocks)
        next_end = min(n, last_i + 1 + cfg.next_context_blocks)

        chunk_num = len(chunks) + 1
        chunks.append(
            TranslationChunk(
                chunk_id=f"{chapter.chapter_id}_chunk{chunk_num:03d}",
                chapter_id=chapter.chapter_id,
                chapter_title_en=chapter.title_en,
                target_indices=list(cur_indices),
                target_blocks=[blocks[idx] for idx in cur_indices],
                prev_indices=list(range(prev_start, first_i)),
                next_indices=list(range(last_i + 1, next_end)),
                estimated_target_tokens=cur_tokens,
            )
        )
        cur_indices = []
        cur_tokens = 0

    for i, blk in enumerate(blocks):
        btok = estimate_tokens(blk.en_raw)

        # Hard split before a new Section Heading (unless current buffer only holds headings/epigraphs)
        if (
            blk.type == BlockType.SECTION_HEADING
            and cur_indices
            and any(blocks[idx].type not in (BlockType.SECTION_HEADING, BlockType.EPIGRAPH) for idx in cur_indices)
        ):
            _flush_chunk()

        # Check soft/hard token budget, EXCEPT never separate a lead-in colon paragraph from its blockquote/list!
        prev_is_lead_in = bool(
            cur_indices
            and blocks[cur_indices[-1]].en_raw.rstrip().endswith(":")
            and blk.type in (BlockType.BLOCKQUOTE, BlockType.LIST_ITEM)
        )

        if cur_indices and not prev_is_lead_in:
            if (cur_tokens + btok > cfg.max_tokens) or (cur_tokens >= cfg.target_tokens):
                _flush_chunk()

        cur_indices.append(i)
        cur_tokens += btok

    _flush_chunk()
    return chunks
