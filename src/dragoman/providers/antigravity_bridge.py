"""Concurrency-safe CLI bridge allowing Antigravity `run_workflow` agents to drive Dragoman's stateful pipeline."""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from dragoman.bible.matcher import GlossaryMatcher
from dragoman.bible.scanner import BIBLE_SYSTEM_PROMPT, _serialize_ast_for_scan, merge_bible_preserving_locks
from dragoman.chunker import TranslationChunk, build_chapter_chunks
from dragoman.models import (
    BibleScanResponse,
    BlockType,
    ChunkTranslationResponse,
    GlossaryEntry,
    TranslationStatus,
)
from dragoman.state import ProjectWorkspace, apply_source_fixes, compute_terms_subset_hash
from dragoman.translator import (
    _chunk_needs_translation,
    _pending_blocks_in_chunk,
    _preserve_missing_note_markers,
    build_chunk_user_prompt,
    build_static_translation_system_prompt,
)

# Flat, `$defs`-free JSON Schemas tailored for Antigravity workflow `finish` validation
FLAT_BIBLE_SCHEMA: dict = {
    "type": "object",
    "required": ["book_title_zh", "author_zh", "style_notes", "chapter_summaries", "glossary"],
    "properties": {
        "book_title_zh": {"type": "string"},
        "author_zh": {"type": "string"},
        "style_notes": {"type": "string"},
        "chapter_summaries": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["chapter_id", "title_zh", "summary"],
                "properties": {
                    "chapter_id": {"type": "string"},
                    "title_zh": {"type": "string"},
                    "summary": {"type": "string"},
                },
            },
        },
        "glossary": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["source", "target", "kind", "core"],
                "properties": {
                    "source": {"type": "string"},
                    "target": {"type": "string"},
                    "kind": {
                        "type": "string",
                        "enum": ["concept", "person", "work", "institution", "foreign_phrase"],
                    },
                    "core": {"type": "boolean"},
                    "aliases": {"type": "array", "items": {"type": "string"}},
                    "disambiguation": {"type": "string"},
                },
            },
        },
    },
}

FLAT_CHUNK_SCHEMA: dict = {
    "type": "object",
    "required": ["blocks"],
    "properties": {
        "blocks": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "zh"],
                "properties": {
                    "id": {"type": "string"},
                    "zh": {"type": "string"},
                    "source_fixes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["bad", "good"],
                            "properties": {
                                "bad": {"type": "string"},
                                "good": {"type": "string"},
                            },
                        },
                    },
                    "translator_notes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["category", "content"],
                            "properties": {
                                "category": {
                                    "type": "string",
                                    "enum": ["pun", "allusion", "concept", "text_fix", "general"],
                                },
                                "anchor": {"type": "string"},
                                "source_term": {"type": "string"},
                                "content": {"type": "string"},
                            },
                        },
                    },
                },
            },
        },
        "proposed_terms": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["source", "target"],
                "properties": {
                    "source": {"type": "string"},
                    "target": {"type": "string"},
                    "kind": {
                        "type": "string",
                        "enum": ["concept", "person", "work", "institution", "foreign_phrase"],
                    },
                    "disambiguation": {"type": "string"},
                },
            },
        },
    },
}


@contextmanager
def _workspace_lock(ws: ProjectWorkspace) -> Iterator[None]:
    ws.ensure_dirs()
    lock_file = ws.meta_dir / "state.lock"
    with lock_file.open("w", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _locate_chunk(ws: ProjectWorkspace, chunk_id: str) -> tuple[TranslationChunk, str]:
    cfg = ws.load_config()
    chapter_id = chunk_id.split("_chunk")[0]
    ast = ws.load_ast()
    ch_ast = next(c for c in ast.chapters if c.chapter_id == chapter_id)
    ch_state = ws.sync_chapter_state_from_ast(ch_ast)
    chunks = build_chapter_chunks(ch_state, cfg.chunking)
    chk = next(c for c in chunks if c.chunk_id == chunk_id)
    return chk, chapter_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Antigravity workflow bridge for Dragoman")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pb = sub.add_parser("prepare-bible")
    p_pb.add_argument("-d", "--dir", type=Path, required=True)

    p_sb = sub.add_parser("save-bible")
    p_sb.add_argument("-d", "--dir", type=Path, required=True)

    p_pl = sub.add_parser("plan-pipelines")
    p_pl.add_argument("-d", "--dir", type=Path, required=True)
    p_pl.add_argument("--max-len", type=int, default=6)

    p_pc = sub.add_parser("prepare-chunk")
    p_pc.add_argument("-d", "--dir", type=Path, required=True)
    p_pc.add_argument("--chunk-id", type=str, required=True)

    p_sc = sub.add_parser("save-chunk")
    p_sc.add_argument("-d", "--dir", type=Path, required=True)
    p_sc.add_argument("--chunk-id", type=str, required=True)

    args = parser.parse_args()
    ws = ProjectWorkspace(args.dir)

    if args.cmd == "prepare-bible":
        ast = ws.load_ast()
        manuscript = _serialize_ast_for_scan(ast, max_tokens_budget=180_000)
        prompt = (
            "【重要执行指令】请勿调用任何本地文件读取、搜索或终端工具（所有全书文本均已在下方直接给出）。"
            "请直接完成全局术语与文风分析，并立即调用 `finish` 工具返回结构化 JSON！\n\n"
            f"{BIBLE_SYSTEM_PROMPT}\n\n"
            "====================\n"
            "以下是待译外语著作的结构化文本（含章节 ID 与标题）：\n\n"
            f"{manuscript}"
        )
        print(json.dumps({"prompt": prompt, "schema": FLAT_BIBLE_SCHEMA}, ensure_ascii=False))
        return

    if args.cmd == "save-bible":
        raw_in = sys.stdin.read()
        scanned = BibleScanResponse.model_validate_json(raw_in)
        with _workspace_lock(ws):
            ast = ws.load_ast()
            existing = ws.load_bible()
            merged = merge_bible_preserving_locks(existing, scanned, ast)
            ws.save_bible(merged)
            # Update chapter state Chinese titles
            for ch_ast in ast.chapters:
                st = ws.sync_chapter_state_from_ast(ch_ast)
                if ch_ast.chapter_id in merged.chapter_summaries:
                    st.title_zh = merged.chapter_summaries[ch_ast.chapter_id].title_zh
                    ws.save_chapter_state(st)
        print(json.dumps({"glossary_count": len(merged.glossary)}, ensure_ascii=False))
        return

    if args.cmd == "plan-pipelines":
        with _workspace_lock(ws):
            cfg = ws.load_config()
            ast = ws.load_ast()
            bible = ws.load_bible()
            matcher = GlossaryMatcher(bible.glossary)
            pipelines: list[dict] = []

            for ch_ast in ast.chapters:
                st = ws.sync_chapter_state_from_ast(ch_ast)
                chunks = build_chapter_chunks(st, cfg.chunking)
                pending = [c for c in chunks if _chunk_needs_translation(c, matcher)]
                if not pending:
                    continue

                # Split long chapters into section-aligned pipelines of at most args.max_len chunks
                cur_pipe: list[str] = []
                for c in pending:
                    starts_with_heading = bool(
                        c.target_blocks and c.target_blocks[0].type == BlockType.SECTION_HEADING
                    )
                    if cur_pipe and (len(cur_pipe) >= args.max_len or (starts_with_heading and len(cur_pipe) >= 3)):
                        pipelines.append(
                            {
                                "pipeline_id": f"{ch_ast.chapter_id}_pipe{len(pipelines) + 1:02d}",
                                "chapter_id": ch_ast.chapter_id,
                                "chunks": cur_pipe,
                            }
                        )
                        cur_pipe = []
                    cur_pipe.append(c.chunk_id)
                if cur_pipe:
                    pipelines.append(
                        {
                            "pipeline_id": f"{ch_ast.chapter_id}_pipe{len(pipelines) + 1:02d}",
                            "chapter_id": ch_ast.chapter_id,
                            "chunks": cur_pipe,
                        }
                    )

        print(json.dumps({"pipelines": pipelines, "schema": FLAT_CHUNK_SCHEMA}, ensure_ascii=False))
        return

    if args.cmd == "prepare-chunk":
        with _workspace_lock(ws):
            bible = ws.load_bible()
            matcher = GlossaryMatcher(bible.glossary)
            chk, chapter_id = _locate_chunk(ws, args.chunk_id)
            ch_states = {s.chapter_id: s for s in ws.load_all_chapter_states()}
            ch_state = ch_states[chapter_id]

            pending_targets = _pending_blocks_in_chunk(chk, matcher)
            if not pending_targets:
                print(json.dumps({"needs_translation": False, "prompt": ""}, ensure_ascii=False))
                return

            sys_p = build_static_translation_system_prompt(bible, matcher)
            combined_en = "\n".join(b.en_raw for b in pending_targets)
            active = matcher.match_text(combined_en)
            usr_p = build_chunk_user_prompt(
                chk,
                ch_state,
                bible,
                active,
                target_blocks_override=pending_targets,
            )

            full_prompt = (
                "【重要执行指令】请勿调用任何本地文件读取、搜索或终端工具（所有待译段落、上下文与术语卡均已在下方完整给出）。"
                "请直接完成高质量学术翻译与精炼译注，并立即调用 `finish` 工具提交符合 Schema 的 JSON 结果！\n\n"
                f"{sys_p}\n\n"
                "====================\n"
                f"{usr_p}"
            )
            print(json.dumps({"needs_translation": True, "prompt": full_prompt}, ensure_ascii=False))
        return

    if args.cmd == "save-chunk":
        raw_in = sys.stdin.read()
        resp = ChunkTranslationResponse.model_validate_json(raw_in)
        with _workspace_lock(ws):
            bible = ws.load_bible()
            matcher = GlossaryMatcher(bible.glossary)
            chk, chapter_id = _locate_chunk(ws, args.chunk_id)
            # Reload fresh chapter state under exclusive lock so sibling section pipelines never overwrite each other!
            ch_states = {s.chapter_id: s for s in ws.load_all_chapter_states()}
            ch_state = ch_states[chapter_id]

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
                            core=False,
                            locked=False,
                            disambiguation=prop.disambiguation.strip(),
                            first_seen_chapter=chapter_id,
                        )
                    )
                    existing_keys.add(pk)
                    bible_dirty = True

            if bible_dirty:
                matcher = GlossaryMatcher(bible.glossary)

            pending_id_set = {b.id for b in _pending_blocks_in_chunk(chk, matcher)}
            out_by_id = {item.id: item for item in resp.blocks}
            updated_count = 0
            for idx in chk.target_indices:
                blk = ch_state.blocks[idx]
                if blk.id not in pending_id_set:
                    continue
                if blk.status == TranslationStatus.LOCKED:
                    continue
                out_item = out_by_id.get(blk.id)
                if out_item is None:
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
                updated_count += 1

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

            ws.save_chapter_state(ch_state)
            if bible_dirty:
                ws.save_bible(bible)

        print(json.dumps({"updated_blocks": updated_count}, ensure_ascii=False))
        return


if __name__ == "__main__":
    main()
