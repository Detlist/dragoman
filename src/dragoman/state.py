"""Incremental content-addressed project workspace, YAML state persistence, and token usage ledger."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

from dragoman.config import DragomanConfig
from dragoman.models import (
    BlockState,
    BookBible,
    ChapterAST,
    ChapterState,
    DocumentAST,
    GlossaryEntry,
    OriginalEndnote,
    SourceFix,
    TranslationStatus,
)


def apply_source_fixes(en_raw: str, fixes: list[SourceFix]) -> str:
    """Apply validated LLM delta patches to produce cleaned foreign text at zero extra input cost."""
    cleaned = en_raw
    for fix in fixes:
        if not fix.bad or fix.bad == fix.good:
            continue
        # Guard against hallucinated giant replacements: patch should be a local word/phrase fix
        if len(fix.bad) > 120 or abs(len(fix.good) - len(fix.bad)) > 40:
            continue
        if fix.bad in cleaned:
            cleaned = cleaned.replace(fix.bad, fix.good)
    return cleaned


def compute_terms_subset_hash(entries: list[GlossaryEntry]) -> str:
    """Compute a deterministic hash over ONLY canonical `locked=True` glossary entries matched in a block.

    Runtime auto-learned `proposed_terms` (`locked=False`) are intentionally excluded so that
    discovering new secondary terms in later chapters never retroactively invalidates completed blocks.
    """
    locked_entries = [e for e in entries if e.locked]
    if not locked_entries:
        return "empty"
    fps = sorted(e.fingerprint() for e in locked_entries)
    return hashlib.sha256("|".join(fps).encode("utf-8")).hexdigest()[:16]


class ProjectWorkspace:
    """Manages the directory layout and atomic file I/O of a Dragoman book workspace."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.config_path = self.root / "dragoman.yaml"
        self.ast_dir = self.root / "01_ast"
        self.bible_dir = self.root / "02_bible"
        self.state_dir = self.root / "03_state"
        self.dist_dir = self.root / "dist"
        self.meta_dir = self.root / ".dragoman"

        self.ast_file = self.ast_dir / "document_ast.json"
        self.bible_file = self.bible_dir / "book_bible.yaml"
        self.notes_state_file = self.state_dir / "original_notes.yaml"
        self.usage_ledger_file = self.meta_dir / "usage.jsonl"

    def ensure_dirs(self) -> None:
        for d in (self.ast_dir, self.bible_dir, self.state_dir, self.dist_dir, self.meta_dir):
            d.mkdir(parents=True, exist_ok=True)

    def load_config(self) -> DragomanConfig:
        if not self.config_path.exists():
            raise FileNotFoundError(f"Missing dragoman.yaml in {self.root}. Run `dragoman init <pdf>` first.")
        return DragomanConfig.load(self.config_path)

    # ---- Stage 1: AST ----
    def save_ast(self, ast: DocumentAST) -> None:
        self.ensure_dirs()
        self.ast_file.write_text(
            ast.model_dump_json(indent=2),
            encoding="utf-8",
        )
        # Also mirror original endnotes into 03_state/original_notes.yaml preserving existing translations
        existing_notes = self.load_original_notes()
        merged: dict[str, OriginalEndnote] = {}
        for nid, note in ast.original_notes.items():
            if nid in existing_notes and existing_notes[nid].zh:
                note = note.model_copy(update={"zh": existing_notes[nid].zh})
            merged[nid] = note
        self.save_original_notes(merged)

    def load_ast(self) -> DocumentAST:
        if not self.ast_file.exists():
            raise FileNotFoundError(f"AST not found at {self.ast_file}. Run `dragoman parse` first.")
        return DocumentAST.model_validate_json(self.ast_file.read_text(encoding="utf-8"))

    # ---- Stage 2: Book Bible ----
    def save_bible(self, bible: BookBible) -> None:
        self.ensure_dirs()
        data = bible.model_dump(mode="json")
        tmp = self.bible_file.with_suffix(".yaml.tmp")
        tmp.write_text(
            yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=105),
            encoding="utf-8",
        )
        tmp.replace(self.bible_file)

    def load_bible(self) -> BookBible:
        if not self.bible_file.exists():
            return BookBible()
        raw = yaml.safe_load(self.bible_file.read_text(encoding="utf-8")) or {}
        return BookBible.model_validate(raw)

    # ---- Stage 3: Per-Chapter Incremental State & Endnotes ----
    def chapter_state_path(self, chapter_id: str) -> Path:
        return self.state_dir / f"{chapter_id}.yaml"

    def sync_chapter_state_from_ast(self, chapter_ast: ChapterAST) -> ChapterState:
        """Merge freshly parsed ChapterAST with any existing human/auto translations in 03_state."""
        path = self.chapter_state_path(chapter_ast.chapter_id)
        existing_by_id: dict[str, BlockState] = {}
        existing_title_zh = ""
        if path.exists():
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            prev_state = ChapterState.model_validate(raw)
            existing_title_zh = prev_state.title_zh
            existing_by_id = {b.id: b for b in prev_state.blocks}

        merged_blocks: list[BlockState] = []
        for ast_block in chapter_ast.blocks:
            src_hash = ast_block.compute_source_hash()
            old = existing_by_id.get(ast_block.id)
            if old is not None:
                if old.status == TranslationStatus.LOCKED:
                    # Never invalidate a human-locked block even if minor source whitespace shifted
                    merged_blocks.append(
                        old.model_copy(
                            update={
                                "pages": ast_block.pages,
                                "orig_note_refs": ast_block.orig_note_refs,
                            }
                        )
                    )
                    continue
                if old.source_hash == src_hash and old.zh:
                    merged_blocks.append(
                        old.model_copy(
                            update={
                                "pages": ast_block.pages,
                                "orig_note_refs": ast_block.orig_note_refs,
                            }
                        )
                    )
                    continue

            merged_blocks.append(
                BlockState(
                    id=ast_block.id,
                    chapter_id=ast_block.chapter_id,
                    type=ast_block.type,
                    pages=ast_block.pages,
                    status=TranslationStatus.PENDING,
                    source_hash=src_hash,
                    en_raw=ast_block.en_raw,
                    en_cleaned=ast_block.en_raw,
                    orig_note_refs=ast_block.orig_note_refs,
                )
            )

        state = ChapterState(
            chapter_id=chapter_ast.chapter_id,
            title_en=chapter_ast.title,
            title_zh=existing_title_zh,
            order=chapter_ast.order,
            blocks=merged_blocks,
        )
        self.save_chapter_state(state)
        return state

    def save_chapter_state(self, state: ChapterState) -> None:
        self.ensure_dirs()
        path = self.chapter_state_path(state.chapter_id)
        tmp = path.with_suffix(".yaml.tmp")
        tmp.write_text(
            yaml.safe_dump(state.model_dump(mode="json"), allow_unicode=True, sort_keys=False, width=105),
            encoding="utf-8",
        )
        tmp.replace(path)

    def load_all_chapter_states(self) -> list[ChapterState]:
        if not self.state_dir.exists():
            return []
        states: list[ChapterState] = []
        for p in sorted(self.state_dir.glob("*.yaml")):
            if p.name == "original_notes.yaml":
                continue
            raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            if "chapter_id" in raw:
                states.append(ChapterState.model_validate(raw))
        return sorted(states, key=lambda s: s.order)

    def save_original_notes(self, notes: dict[str, OriginalEndnote]) -> None:
        self.ensure_dirs()
        serializable = {k: v.model_dump(mode="json") for k, v in notes.items()}
        tmp = self.notes_state_file.with_suffix(".yaml.tmp")
        tmp.write_text(
            yaml.safe_dump(serializable, allow_unicode=True, sort_keys=False, width=105),
            encoding="utf-8",
        )
        tmp.replace(self.notes_state_file)

    def load_original_notes(self) -> dict[str, OriginalEndnote]:
        if not self.notes_state_file.exists():
            return {}
        raw = yaml.safe_load(self.notes_state_file.read_text(encoding="utf-8")) or {}
        return {k: OriginalEndnote.model_validate(v) for k, v in raw.items()}

    # ---- Usage & Cost Ledger ----
    def record_usage(
        self,
        *,
        stage: str,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
        thought_tokens: int = 0,
        estimated_usd: float = 0.0,
    ) -> None:
        self.ensure_dirs()
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "provider": provider,
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cached_tokens": cached_tokens,
            "thought_tokens": thought_tokens,
            "estimated_usd": round(estimated_usd, 6),
        }
        with self.usage_ledger_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
