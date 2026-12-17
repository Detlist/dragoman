"""Core domain schemas for AST blocks, Book Bible glossary, translation state, and LLM structured outputs."""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class BlockType(str, Enum):
    CHAPTER_TITLE = "chapter_title"
    SECTION_HEADING = "section_heading"
    EPIGRAPH = "epigraph"
    BLOCKQUOTE = "blockquote"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"


class TranslationStatus(str, Enum):
    PENDING = "pending"
    AUTO = "auto"
    REVIEWED = "reviewed"
    LOCKED = "locked"


class NoteCategory(str, Enum):
    PUN = "pun"              # 双关 / 词源游戏 (e.g., Schuld/Schulden, credit it?)
    ALLUSION = "allusion"    # 用典 / 思想史暗引与对话
    CONCEPT = "concept"      # 核心哲学/学科概念辨析
    TEXT_FIX = "text_fix"    # 原文勘误 / 版本异文说明
    GENERAL = "general"      # 一般背景补充


class SourceFix(BaseModel):
    """Zero-extra-input delta patch fixing residual OCR/text-layer corruption in source text."""

    bad: str = Field(description="Exact corrupted substring in the source block (e.g., 'dot-corn' or 'UI(')")
    good: str = Field(description="Corrected substring (e.g., 'dot-com' or 'UK')")


class TranslatorNote(BaseModel):
    """First-class scholarly translator annotation attached to a specific phrase or block."""

    category: NoteCategory = Field(default=NoteCategory.CONCEPT, description="Type of scholarly note")
    anchor: str = Field(
        default="",
        description="Exact short Chinese phrase in the translated block where the note marker attaches (empty = block end)",
    )
    source_term: str = Field(default="", description="Corresponding original foreign phrase/term if applicable")
    content: str = Field(description="Concise, high-value scholarly annotation in Chinese")


class OriginalEndnote(BaseModel):
    """Author's original footnote or endnote parsed from the PDF."""

    note_id: str = Field(description="Globally unique note ID, e.g., 'ch01_n1' or 'n12'")
    marker: str = Field(description="Visible superscript number/symbol, e.g., '1'")
    chapter_id: str = Field(default="")
    en: str = Field(description="Original foreign note text (citations/commentary)")
    zh: str = Field(default="", description="Optional translated Chinese note text")


class ASTBlock(BaseModel):
    """A single structural text block extracted and stitched from the source PDF."""

    id: str = Field(description="Stable semantic ID, e.g., 'ch01_p004'")
    chapter_id: str = Field(description="Parent chapter ID, e.g., 'ch01'")
    type: BlockType = Field(default=BlockType.PARAGRAPH)
    pages: list[int] = Field(default_factory=list, description="1-based PDF page numbers spanned by this block")
    en_raw: str = Field(description="Deterministically pre-cleaned & stitched Markdown-formatted source text")
    orig_note_refs: list[str] = Field(
        default_factory=list,
        description="List of OriginalEndnote IDs referenced inside this block via [^note_id]",
    )

    def compute_source_hash(self) -> str:
        payload = f"{self.type.value}::{self.en_raw}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class ChapterAST(BaseModel):
    """Structured representation of a single chapter or front/back-matter section."""

    chapter_id: str
    title: str
    order: int
    start_page: int
    end_page: int
    blocks: list[ASTBlock] = Field(default_factory=list)


class DocumentAST(BaseModel):
    """Complete parsed book AST including chapters and extracted author endnotes."""

    book_title: str
    author: str = ""
    source_lang: str = "en"
    target_lang: str = "zh-CN"
    total_pages: int = 0
    chapters: list[ChapterAST] = Field(default_factory=list)
    original_notes: dict[str, OriginalEndnote] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Book Bible & Two-Tier Glossary Models
# ---------------------------------------------------------------------------


class GlossaryEntry(BaseModel):
    """A terminology, thinker, work title, or foreign concept entry in the Book Bible."""

    source: str = Field(description="Canonical foreign term or name, e.g., 'subjectivation' or 'Anti-Oedipus'")
    target: str = Field(description="Canonical Chinese translation, e.g., '主体化' or '《反俄狄浦斯》'")
    kind: Literal["concept", "person", "work", "institution", "foreign_phrase"] = "concept"
    core: bool = Field(
        default=False,
        description="Tier 1 Core flag: true = pinned in static cached System Prompt across the entire book",
    )
    locked: bool = Field(
        default=True,
        description="If true, runtime auto-learning cannot overwrite this entry",
    )
    aliases: list[str] = Field(
        default_factory=list,
        description="Inflections, abbreviations, or trigger words (e.g., ['guilt', 'debts'] for 'Schuld')",
    )
    disambiguation: str = Field(
        default="",
        description="Crucial context/anti-confusion rule (e.g., distinguish from 'subjection' and 'subjugation')",
    )
    first_seen_chapter: str = ""
    annotated_at: str = Field(
        default="",
        description="Block ID where a full scholarly translator note was already emitted (prevents duplicate notes)",
    )

    def fingerprint(self) -> str:
        raw = json.dumps(
            {
                "s": self.source.lower(),
                "t": self.target,
                "d": self.disambiguation,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


class ChapterSummary(BaseModel):
    chapter_id: str
    title_zh: str
    summary: str = Field(description="150-200 char argument thread summary guiding chunk translation")


class BookBible(BaseModel):
    """Global knowledge base built before chunk translation and refined incrementally."""

    book_title_en: str = ""
    book_title_zh: str = ""
    author_en: str = ""
    author_zh: str = ""
    style_guide: str = Field(
        default=(
            "1. 语体基调：严谨、准确、富有人文思想张力的现代中文学术散文，忠实还原作者的批判锋芒与修辞节奏，拆解冗长欧化定语从句，但绝不牺牲概念精度。\n"
            "2. 概念与括注：核心哲学范畴、专有造词或跨语种双关词在每章首次出现或存在歧义时，可以「中文译名（原文）」形式标出。\n"
            "3. 斜体转换规范：原文表示著作/期刊名的 *斜体* 统一转为中文书名号《》；原文表示概念强调或拉丁/德/法语借词的 *斜体* 保留语义强调（在译文中用 *斜体* 标记以便前端渲染为着重样式，或依中文习惯加引号）。\n"
            "4. 尾注锚点铁律：原文中的上标尾注标记如 [^ch01_n1] 必须分毫不差地保留在译文对应语义位置，严禁遗漏或篡改 ID。"
        )
    )
    chapter_summaries: dict[str, ChapterSummary] = Field(default_factory=dict)
    glossary: list[GlossaryEntry] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stateful Incremental Translation Record (03_state/*.yaml)
# ---------------------------------------------------------------------------


class BlockState(BaseModel):
    """Persisted, human-editable state for a single paragraph/heading block."""

    id: str
    chapter_id: str
    type: BlockType
    pages: list[int] = Field(default_factory=list)
    status: TranslationStatus = TranslationStatus.PENDING
    source_hash: str = ""
    terms_subset_hash: str = Field(
        default="",
        description="Hash of ONLY the glossary entries matched in this block (enables surgical re-translation)",
    )
    en_raw: str = ""
    en_cleaned: str = Field(default="", description="Clean foreign text after applying LLM delta source_fixes")
    source_fixes: list[SourceFix] = Field(default_factory=list)
    zh: str = ""
    orig_note_refs: list[str] = Field(default_factory=list)
    translator_notes: list[TranslatorNote] = Field(default_factory=list)


class ChapterState(BaseModel):
    chapter_id: str
    title_en: str
    title_zh: str = ""
    order: int
    blocks: list[BlockState] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# LLM Structured Output Schemas (for Gemini response_schema / JSON mode)
# ---------------------------------------------------------------------------


class TranslatedBlockOutput(BaseModel):
    id: str = Field(description="Must exactly match the input target block ID")
    zh: str = Field(description="Polished Chinese translation preserving [^note_id] markers and *emphasis*")
    source_fixes: list[SourceFix] = Field(
        default_factory=list,
        description="ONLY populate if the source English block has residual OCR/typo corruption; leave [] if clean",
    )
    translator_notes: list[TranslatorNote] = Field(
        default_factory=list,
        description="High-value scholarly notes for puns, etymological wordplay, allusions, or untranslatable terms",
    )


class ProposedTermOutput(BaseModel):
    source: str
    target: str
    kind: Literal["concept", "person", "work", "institution", "foreign_phrase"] = "concept"
    disambiguation: str = ""


class ChunkTranslationResponse(BaseModel):
    """Structured response returned by the LLM for one sliding-window chunk."""

    blocks: list[TranslatedBlockOutput]
    proposed_terms: list[ProposedTermOutput] = Field(
        default_factory=list,
        description="Newly discovered recurring terms/names not yet in the glossary (keep sparse and high-signal)",
    )


class BibleScanResponse(BaseModel):
    """Structured response returned by Pass 1 Book Bible scanner."""

    book_title_zh: str
    author_zh: str
    style_notes: str = Field(description="Book-specific translation tone, register, and formatting recommendations")
    chapter_summaries: list[ChapterSummary] = Field(default_factory=list)
    glossary: list[GlossaryEntry] = Field(default_factory=list)
