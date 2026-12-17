"""Stateful philosophy-grade chunk translation loop, original endnotes translator, and token/cost estimator."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, Field

from dragoman.bible.matcher import GlossaryMatcher
from dragoman.chunker import TranslationChunk, build_chapter_chunks, estimate_tokens
from dragoman.config import DragomanConfig
from dragoman.models import (
    BlockState,
    BookBible,
    ChapterState,
    ChunkTranslationResponse,
    GlossaryEntry,
    OriginalEndnote,
    TranslationStatus,
)
from dragoman.providers import MODEL_PRICING_PER_1M, build_provider, estimate_call_usd
from dragoman.providers.gemini_api import GeminiAPIProvider
from dragoman.state import ProjectWorkspace, apply_source_fixes, compute_terms_subset_hash


def build_static_translation_system_prompt(bible: BookBible, matcher: GlossaryMatcher) -> str:
    """Build a 100% byte-identical System Prompt across all chunks to maximize LLM Prefix Context Caching."""
    core_table = matcher.format_core_index_for_system_prompt()
    return f"""你是一位兼具深厚哲学/思想史学养与一流母语文学表现力的学术著作译者。
你正在翻译《{bible.book_title_en}》（中译定名：《{bible.book_title_zh or bible.book_title_en}》，作者：{bible.author_en or '未知'} / {bible.author_zh or ''}）。

====================
【一、文风与排版硬性规范】
{bible.style_guide}

====================
【二、全书核心哲学范畴速查表（Tier-1 常驻词表，必须严格遵循）】
{core_table}

====================
【三、哲学双关、用典与高含金量【译注】生成准则（translator_notes）】
请充分发挥你的哲学史与语文学功底，在 `translator_notes` 中为读者提供真正有学术洞察力的精炼译注（不要写常识性废话，每块通常 0~3 条高价值注即可）：
1. `category="pun"`（双关/词源游戏）：当原文出现多义双关或跨语种词根呼应（如英文 credit/believe、德文 Schuld 罪责/债务、法文或拉丁文词源）导致直译无法传达双重意涵时，务必加注点明原文双关机制。
2. `category="allusion"`（思想史用典/暗引对话）：当作者暗引、化用或隐蔽批判某位思想家的具体文本/命题（而原文未做显式解释）时，简明指出思想史背景。
3. `category="concept"`（关键专有概念辨析）：当关键哲学造词或极易误读的范畴**首次出现**时（注意参考输入中标记的「已加注历史」，已加过详注的概念切勿重复写雷同注释！），阐明其概念张力。
4. `category="text_fix"`（重大的版本/排印勘误）：仅当原书本身存在值得读者知晓的明显事实笔误或关键印误时才加此类译注。
- `anchor` 字段必须填写**本段中文译文中实际出现的一个简短精确词组**（2~12 字），前端阅读器将把可悬停的 `[译注]` 徽章精确挂载在该词组之后！

====================
【四、零额外开销的原文脏字符顺手修补（source_fixes）】
输入段落来自可复制 PDF 的文本层，偶尔残留旧 OCR 错字（例如把 `dot-com` 识别成 `dot-corn`、把 `the UK` 识别成 `the UI(`、把 `the` 识别成 `me` 或 `ll16`）。
- 翻译时若发现原文存在此类明显拼写/OCR 损坏，请在完成正确翻译的同时，在 `source_fixes` 中仅输出极短的局部替换补丁 `{{"bad": "原错词", "good": "正确词"}}`；
- **若该段原文干净无误，`source_fixes` 必须保持为空数组 `[]`（严禁把整段英文重抄一遍）！**

====================
【五、分块边界铁律】
- `<prev_context>` 与 `<next_context>` 仅供你把握跨段代词指代（如 the former / the latter）与行文气脉，**绝对不要**把它们包含在输出 `blocks` 中！
- 你输出的 `blocks` 数组必须与 `<target_blocks>` 中的每个 `id` 严格按顺序 1:1 对应，绝不漏段、绝不合并段落。
- 原文中所有的尾注引用标记（形如 `[^ch01_n12]`）必须原封不动保留在中文译文的对应位置！
"""


def build_chunk_user_prompt(
    chunk: TranslationChunk,
    chapter: ChapterState,
    bible: BookBible,
    active_entries: list[GlossaryEntry],
    target_blocks_override: list[BlockState] | None = None,
) -> str:
    """Construct the per-chunk sandwich prompt (<chapter_summary>, <active_term_cards>, <prev>, <target>, <next>).

    If `target_blocks_override` is passed (partial-chunk checkpoint resume), already-completed blocks
    inside the chunk are moved to `<prev_context_readonly>` so completed blocks are NEVER re-translated.
    """
    parts: list[str] = []

    ch_sum = bible.chapter_summaries.get(chapter.chapter_id)
    if ch_sum:
        parts.append(
            f"<chapter_context>\n章节：{chapter.title_en} ({ch_sum.title_zh})\n本章论证主线：{ch_sum.summary}\n</chapter_context>"
        )
    else:
        parts.append(f"<chapter_context>\n章节：{chapter.title_en}\n</chapter_context>")

    if active_entries:
        card_lines: list[str] = []
        for e in active_entries:
            ann_hint = (
                f" [注意：已在 {e.annotated_at} 加过译注，此处勿重复解释同一背景]"
                if e.annotated_at
                else " [本章/全书首次命中，若涉及深刻思想史背景或双关可酌情加精炼译注]"
            )
            dis = f" | 辨析：{e.disambiguation}" if e.disambiguation else ""
            card_lines.append(f"- `{e.source}` => 「{e.target}」({e.kind}){dis}{ann_hint}")
        parts.append(
            "<active_term_cards>\n以下词条在当前待译段落中命中，请严格保持译名与辨析一致：\n"
            + "\n".join(card_lines)
            + "\n</active_term_cards>"
        )

    actual_targets = target_blocks_override if target_blocks_override is not None else chunk.target_blocks
    target_ids = {b.id for b in actual_targets}

    prev_items = []
    for idx in chunk.prev_indices:
        b = chapter.blocks[idx]
        prev_items.append({"id": b.id, "en": b.en_cleaned or b.en_raw, "zh": b.zh})
    # Any already-completed blocks inside this chunk preceding the pending blocks become read-only context
    for b in chunk.target_blocks:
        if b.id in target_ids:
            break
        if b.zh.strip():
            prev_items.append({"id": b.id, "en": b.en_cleaned or b.en_raw, "zh": b.zh})

    if prev_items:
        parts.append(
            "<prev_context_readonly>\n"
            + json.dumps(prev_items[-3:], ensure_ascii=False, indent=2)
            + "\n</prev_context_readonly>"
        )

    target_items = [
        {"id": b.id, "type": b.type.value, "en": b.en_raw}
        for b in actual_targets
    ]
    parts.append(
        "<target_blocks_to_translate>\n"
        + json.dumps(target_items, ensure_ascii=False, indent=2)
        + "\n</target_blocks_to_translate>"
    )

    if chunk.next_indices:
        next_items = [
            {"id": chapter.blocks[idx].id, "en": chapter.blocks[idx].en_raw}
            for idx in chunk.next_indices
        ]
        parts.append(
            "<next_context_readonly>\n"
            + json.dumps(next_items, ensure_ascii=False, indent=2)
            + "\n</next_context_readonly>"
        )

    return "\n\n".join(parts)


def _preserve_missing_note_markers(en_raw: str, zh: str) -> str:
    """Safety net ensuring no original endnote marker [^...] is ever lost in translation."""
    if not zh.strip():
        return ""
    expected = re.findall(r"\[\^[A-Za-z0-9_]+\]", en_raw)
    for marker in expected:
        if marker not in zh:
            zh = zh.rstrip() + marker
    return zh


def _block_needs_translation(
    blk: BlockState,
    matcher: GlossaryMatcher,
    *,
    force: bool = False,
    sync_glossary: bool = False,
    only_block_ids: set[str] | None = None,
) -> bool:
    """Determine if a single block needs LLM translation.

    In default checkpoint-resume mode (`force=False, sync_glossary=False`), ANY block that
    has already been translated (`status != PENDING`) is strictly skipped so completed blocks never re-run.
    """
    if only_block_ids is not None and blk.id not in only_block_ids:
        return False
    if blk.status == TranslationStatus.LOCKED and not force:
        return False
    if force:
        return True
    if blk.status == TranslationStatus.PENDING:
        return True
    # Already translated (AUTO or REVIEWED): skip unless user explicitly asked to sync edited locked glossary terms
    if sync_glossary:
        matched = matcher.match_text(blk.en_raw)
        return blk.terms_subset_hash != compute_terms_subset_hash(matched)
    return False


def _pending_blocks_in_chunk(
    chunk: TranslationChunk,
    matcher: GlossaryMatcher,
    *,
    force: bool = False,
    sync_glossary: bool = False,
    only_block_ids: set[str] | None = None,
) -> list[BlockState]:
    return [
        blk
        for blk in chunk.target_blocks
        if _block_needs_translation(
            blk,
            matcher,
            force=force,
            sync_glossary=sync_glossary,
            only_block_ids=only_block_ids,
        )
    ]


def _chunk_needs_translation(
    chunk: TranslationChunk,
    matcher: GlossaryMatcher,
    force: bool = False,
    sync_glossary: bool = False,
    only_block_ids: set[str] | None = None,
) -> bool:
    return bool(
        _pending_blocks_in_chunk(
            chunk,
            matcher,
            force=force,
            sync_glossary=sync_glossary,
            only_block_ids=only_block_ids,
        )
    )


class EndnotesBatchOutput(BaseModel):
    notes: dict[str, str] = Field(description="Mapping of note_id to concise Chinese translation of the endnote")


class BookTranslator:
    """Sequential-within-chapter stateful translation engine preserving sliding context and dynamic glossary."""

    def __init__(self, ws: ProjectWorkspace, cfg: DragomanConfig) -> None:
        self.ws = ws
        self.cfg = cfg

    async def translate_book(
        self,
        *,
        chapter_filter: str | None = None,
        only_block_ids: set[str] | None = None,
        force: bool = False,
        sync_glossary: bool = False,
        translate_endnotes: bool = True,
        on_progress: Callable[[str], None] | None = None,
    ) -> dict[str, int | float]:
        ast = self.ws.load_ast()
        bible = self.ws.load_bible()

        # Sync AST -> 03_state/*.yaml without losing existing translations or locked blocks
        chapter_states: list[ChapterState] = []
        for ch_ast in ast.chapters:
            st = self.ws.sync_chapter_state_from_ast(ch_ast)
            if ch_ast.chapter_id in bible.chapter_summaries and not st.title_zh:
                st.title_zh = bible.chapter_summaries[ch_ast.chapter_id].title_zh
                self.ws.save_chapter_state(st)
            chapter_states.append(st)

        route = self.cfg.routing["translate"]
        prov_cfg = self.cfg.providers[route.provider]
        provider = None

        matcher = GlossaryMatcher(bible.glossary)
        static_sys_prompt = build_static_translation_system_prompt(bible, matcher)

        stats = {
            "chunks_translated": 0,
            "chunks_skipped": 0,
            "blocks_updated": 0,
            "new_terms_learned": 0,
            "source_fixes_applied": 0,
            "notes_generated": 0,
            "total_usd": 0.0,
        }

        # Translate chapters sequentially chunk-by-chunk so <prev_context> always carries polished `zh`!
        for ch_state in chapter_states:
            if chapter_filter and ch_state.chapter_id != chapter_filter:
                continue

            chunks = build_chapter_chunks(ch_state, self.cfg.chunking)
            for chunk in chunks:
                pending_targets = _pending_blocks_in_chunk(
                    chunk,
                    matcher,
                    force=force,
                    sync_glossary=sync_glossary,
                    only_block_ids=only_block_ids,
                )
                if not pending_targets:
                    stats["chunks_skipped"] += 1
                    continue

                if on_progress:
                    on_progress(
                        f"Translating {chunk.chunk_id} ({len(pending_targets)}/{len(chunk.target_blocks)} pending blocks)..."
                    )

                combined_en = "\n".join(b.en_raw for b in pending_targets)
                active_entries = matcher.match_text(combined_en)
                user_prompt = build_chunk_user_prompt(
                    chunk,
                    ch_state,
                    bible,
                    active_entries,
                    target_blocks_override=pending_targets,
                )

                if provider is None:
                    provider = build_provider(prov_cfg)

                resp, metrics = await provider.generate_structured(
                    model=route.model,
                    system_prompt=static_sys_prompt,
                    user_prompt=user_prompt,
                    response_model=ChunkTranslationResponse,
                    temperature=route.temperature,
                    thinking_budget=route.thinking_budget,
                    use_context_cache=route.use_context_cache,
                )

                self.ws.record_usage(
                    stage="translate",
                    provider=route.provider,
                    model=route.model,
                    input_tokens=metrics.input_tokens,
                    output_tokens=metrics.output_tokens,
                    cached_tokens=metrics.cached_tokens,
                    thought_tokens=metrics.thought_tokens,
                    estimated_usd=metrics.estimated_usd,
                )
                stats["total_usd"] += metrics.estimated_usd
                stats["chunks_translated"] += 1

                out_by_id = {item.id: item for item in resp.blocks}

                # First ingest genuinely new runtime terms via Glossary Gatekeeper so current chunk's
                # terms_subset_hash already reflects terms coined in this chunk!
                bible_dirty = False
                existing_keys = {g.source.lower().strip() for g in bible.glossary}
                for prop in resp.proposed_terms:
                    pk = prop.source.lower().strip()
                    if pk and len(pk) >= 3 and pk not in existing_keys and prop.target.strip():
                        bible.glossary.append(
                            GlossaryEntry(
                                source=prop.source.strip(),
                                target=prop.target.strip(),
                                kind=prop.kind,
                                core=False,  # Keep core=False so static cached System Prompt stays byte-identical!
                                locked=False,
                                disambiguation=prop.disambiguation.strip(),
                                first_seen_chapter=ch_state.chapter_id,
                            )
                        )
                        existing_keys.add(pk)
                        bible_dirty = True
                        stats["new_terms_learned"] += 1

                if bible_dirty:
                    matcher = GlossaryMatcher(bible.glossary)

                # Apply outputs back to chapter state ONLY for pending_targets (never clobbering completed/locked blocks!)
                pending_id_set = {b.id for b in pending_targets}
                for idx in chunk.target_indices:
                    blk = ch_state.blocks[idx]
                    if blk.id not in pending_id_set:
                        continue
                    if blk.status == TranslationStatus.LOCKED and not force:
                        continue
                    out_item = out_by_id.get(blk.id)
                    if out_item is None:
                        # If tiny OCR-garbage/footer line (< 60 chars) was intentionally omitted by model, mark AUTO empty
                        if len(blk.en_raw.strip()) < 60:
                            blk.zh = ""
                            blk.status = TranslationStatus.AUTO
                        continue

                    blk_matched = matcher.match_text(blk.en_raw)
                    blk.zh = _preserve_missing_note_markers(blk.en_raw, out_item.zh.strip())
                    blk.source_fixes = out_item.source_fixes
                    blk.en_cleaned = apply_source_fixes(blk.en_raw, out_item.source_fixes)
                    blk.translator_notes = out_item.translator_notes
                    blk.terms_subset_hash = compute_terms_subset_hash(blk_matched)
                    blk.status = TranslationStatus.AUTO

                    stats["blocks_updated"] += 1
                    stats["source_fixes_applied"] += len(out_item.source_fixes)
                    stats["notes_generated"] += len(out_item.translator_notes)

                    # Mark annotated concepts in Bible so subsequent chunks don't duplicate identical notes
                    if out_item.translator_notes:
                        noted_sources = {
                            n.source_term.lower().strip() for n in out_item.translator_notes if n.source_term
                        }
                        for ge in bible.glossary:
                            if not ge.annotated_at and (
                                ge.source.lower() in noted_sources
                                or any(ge.target in n.content or ge.target == n.anchor for n in out_item.translator_notes)
                            ):
                                ge.annotated_at = blk.id
                                bible_dirty = True

                # Atomic checkpoint after every chunk!
                self.ws.save_chapter_state(ch_state)
                if bible_dirty:
                    self.ws.save_bible(bible)
                    matcher = GlossaryMatcher(bible.glossary)

        if translate_endnotes:
            await self._translate_pending_endnotes(bible, on_progress=on_progress)

        return stats

    async def _translate_pending_endnotes(
        self,
        bible: BookBible,
        on_progress: Callable[[str], None] | None = None,
    ) -> None:
        notes = self.ws.load_original_notes()
        pending = [n for n in notes.values() if n.en.strip() and not n.zh.strip()]
        if not pending:
            return

        route = self.cfg.routing["notes_translate"]
        provider = build_provider(self.cfg.providers[route.provider])
        sys_p = (
            f"你是《{bible.book_title_zh or bible.book_title_en}》的学术编辑。"
            "请将以下原书尾注翻译为准确简洁的中文（文献出处保留原外文书名/页码以便读者查考，也可括注中文通行译名；作者评述部分译为流畅中文）。"
        )

        # Process in batches of 25 notes
        batch_size = 25
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            if on_progress:
                on_progress(f"Translating original endnotes ({start + 1}..{start + len(batch)} of {len(pending)})...")
            payload = {n.note_id: n.en for n in batch}
            resp, metrics = await provider.generate_structured(
                model=route.model,
                system_prompt=sys_p,
                user_prompt=json.dumps(payload, ensure_ascii=False, indent=2),
                response_model=EndnotesBatchOutput,
                temperature=route.temperature,
            )
            self.ws.record_usage(
                stage="notes_translate",
                provider=route.provider,
                model=route.model,
                input_tokens=metrics.input_tokens,
                output_tokens=metrics.output_tokens,
                cached_tokens=metrics.cached_tokens,
                thought_tokens=metrics.thought_tokens,
                estimated_usd=metrics.estimated_usd,
            )
            for nid, zh_txt in resp.notes.items():
                if nid in notes and zh_txt.strip():
                    notes[nid].zh = zh_txt.strip()
            self.ws.save_original_notes(notes)

    def export_gemini_batch_jsonl(self, out_path: Path) -> int:
        """Export all pending chunks as a Gemini Batch API JSONL file (50% cost discount)."""
        ast = self.ws.load_ast()
        bible = self.ws.load_bible()
        matcher = GlossaryMatcher(bible.glossary)
        sys_prompt = build_static_translation_system_prompt(bible, matcher)
        route = self.cfg.routing["translate"]

        lines: list[str] = []
        for ch_ast in ast.chapters:
            ch_state = self.ws.sync_chapter_state_from_ast(ch_ast)
            chunks = build_chapter_chunks(ch_state, self.cfg.chunking)
            for chunk in chunks:
                if not _chunk_needs_translation(chunk, matcher):
                    continue
                combined_en = "\n".join(b.en_raw for b in chunk.target_blocks)
                active = matcher.match_text(combined_en)
                u_prompt = build_chunk_user_prompt(chunk, ch_state, bible, active)
                lines.append(
                    GeminiAPIProvider.build_batch_jsonl_line(
                        custom_id=chunk.chunk_id,
                        system_prompt=sys_prompt,
                        user_prompt=u_prompt,
                        response_model=ChunkTranslationResponse,
                        temperature=route.temperature,
                    )
                )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return len(lines)


@dataclass
class CostEstimateReport:
    total_pages: int
    total_chapters: int
    total_blocks: int
    total_endnotes: int
    total_chunks: int
    source_tokens: int
    bible_input_tokens: int
    bible_output_tokens: int
    translate_input_tokens: int
    translate_cached_tokens: int
    translate_output_tokens: int
    model_costs_realtime: dict[str, float]
    model_costs_batch50: dict[str, float]


def estimate_book_cost(ws: ProjectWorkspace, cfg: DragomanConfig) -> CostEstimateReport:
    """Zero-network offline token and USD cost estimator across flagship models."""
    ast = ws.load_ast()
    total_blocks = 0
    total_chunks = 0
    source_tokens = 0

    for ch_ast in ast.chapters:
        total_blocks += len(ch_ast.blocks)
        st = ChapterState(
            chapter_id=ch_ast.chapter_id,
            title_en=ch_ast.title,
            order=ch_ast.order,
            blocks=[
                BlockState(
                    id=b.id,
                    chapter_id=b.chapter_id,
                    type=b.type,
                    pages=b.pages,
                    en_raw=b.en_raw,
                )
                for b in ch_ast.blocks
            ],
        )
        chunks = build_chapter_chunks(st, cfg.chunking)
        total_chunks += len(chunks)
        for b in ch_ast.blocks:
            source_tokens += estimate_tokens(b.en_raw)

    notes_tokens = sum(estimate_tokens(n.en) for n in ast.original_notes.values())

    # Pass 1: Global Bible scan
    bible_in = min(source_tokens + 1500, 250_000)
    bible_out = 6_500

    # Pass 2: Static System Prompt (~2,200 tok cached after chunk 1) + dynamic cards (~450 tok) + sliding window (~550 tok)
    static_prefix_per_chunk = 2_200
    dynamic_overhead_per_chunk = 1_000
    trans_in = source_tokens + notes_tokens + total_chunks * (static_prefix_per_chunk + dynamic_overhead_per_chunk)
    trans_cached = max(0, (total_chunks - 1) * static_prefix_per_chunk)
    # Output: Chinese text (~1.15x source) + JSON framing & scholarly translator notes (~250 tok/chunk) + moderate reasoning (~0.35x)
    trans_out = int((source_tokens + notes_tokens) * 1.50 + total_chunks * 260)

    featured_models = [
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "gemini-4-hydrogen",
        "gemini-4-neon",
        "gemini-4-carbon",
        "deepseek-chat",
        "claude-sonnet-4-6",
    ]
    realtime_costs: dict[str, float] = {}
    batch_costs: dict[str, float] = {}
    for m in featured_models:
        if m not in MODEL_PRICING_PER_1M:
            continue
        c1 = estimate_call_usd(m, bible_in, bible_out)
        c2 = estimate_call_usd(m, trans_in, trans_out, cached_tokens=trans_cached)
        realtime_costs[m] = round(c1 + c2, 2)
        batch_costs[m] = round((c1 + c2) * 0.5, 2)

    return CostEstimateReport(
        total_pages=ast.total_pages,
        total_chapters=len(ast.chapters),
        total_blocks=total_blocks,
        total_endnotes=len(ast.original_notes),
        total_chunks=total_chunks,
        source_tokens=source_tokens,
        bible_input_tokens=bible_in,
        bible_output_tokens=bible_out,
        translate_input_tokens=trans_in,
        translate_cached_tokens=trans_cached,
        translate_output_tokens=trans_out,
        model_costs_realtime=realtime_costs,
        model_costs_batch50=batch_costs,
    )
