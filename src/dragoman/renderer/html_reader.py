"""Self-contained interactive scholarly HTML reader generator with hover/sidebar dual-track notes & Term Lens."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

from dragoman.config import ReaderConfig
from dragoman.models import (
    BlockState,
    BlockType,
    BookBible,
    ChapterState,
    NoteCategory,
    OriginalEndnote,
)

CATEGORY_LABELS: dict[NoteCategory, tuple[str, str]] = {
    NoteCategory.PUN: ("双关·词源", "badge-pun"),
    NoteCategory.ALLUSION: ("思想史用典", "badge-allusion"),
    NoteCategory.CONCEPT: ("概念辨析", "badge-concept"),
    NoteCategory.TEXT_FIX: ("原文勘误", "badge-fix"),
    NoteCategory.GENERAL: ("译者注", "badge-general"),
}


def _inline_md_to_html(text: str) -> str:
    """Convert inline *italic*, **bold**, and line breaks safely after HTML escaping."""
    escaped = html.escape(text)
    escaped = re.sub(r"\*\*\*(.+?)\*\*\*", r"<strong><em>\1</em></strong>", escaped)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*(.+?)\*", r"<em>\1</em>", escaped)
    return escaped


def _attach_orig_note_badges(
    html_text: str,
    original_notes: dict[str, OriginalEndnote],
    side_prefix: str,
) -> str:
    """Replace [^note_id] markers with interactive superscript badges triggering popover/sidebar."""

    def _repl(match: re.Match[str]) -> str:
        nid = match.group(1)
        note = original_notes.get(nid)
        label = note.marker if note else nid.split("_n")[-1]
        safe_nid = html.escape(nid)
        return (
            f'<sup class="note-ref orig-note-ref" tabindex="0" '
            f'data-note-kind="orig" data-note-id="{safe_nid}" '
            f'id="ref-{side_prefix}-{safe_nid}">[{html.escape(label)}]</sup>'
        )

    return re.sub(r"\[\^([A-Za-z0-9_]+)\]", _repl, html_text)


def _attach_translator_notes_and_terms(
    zh_raw: str,
    blk: BlockState,
    original_notes: dict[str, OriginalEndnote],
    term_targets: list[tuple[str, int]],
    tn_counter_start: int,
    notes_registry: dict[str, dict],
) -> tuple[str, int]:
    """Render Chinese paragraph HTML with inline translator note badges, original note badges, and Term Lens spans."""
    rendered = _inline_md_to_html(zh_raw)
    rendered = _attach_orig_note_badges(rendered, original_notes, side_prefix=f"zh-{blk.id}")

    cur_tn = tn_counter_start
    for tn in blk.translator_notes:
        tn_id = f"tn_{cur_tn}"
        cat_label, cat_cls = CATEGORY_LABELS.get(tn.category, ("译注", "badge-general"))
        short_tag = cat_label.split("·")[0][:2]
        notes_registry[tn_id] = {
            "id": tn_id,
            "num": cur_tn,
            "kind": "trans",
            "category": cat_label,
            "categoryClass": cat_cls,
            "blockId": blk.id,
            "sourceTerm": tn.source_term,
            "anchor": tn.anchor,
            "content": tn.content,
        }
        badge_html = (
            f'<sup class="note-ref trans-note-ref {cat_cls}" tabindex="0" '
            f'data-note-kind="trans" data-note-id="{tn_id}" '
            f'id="ref-{tn_id}">[译{cur_tn}·{short_tag}]</sup>'
        )
        escaped_anchor = _inline_md_to_html(tn.anchor) if tn.anchor else ""
        if escaped_anchor and escaped_anchor in rendered:
            rendered = rendered.replace(escaped_anchor, f"{escaped_anchor}{badge_html}", 1)
        else:
            rendered = f"{rendered}{badge_html}"
        cur_tn += 1

    # Wrap first occurrence of glossary target terms outside HTML tags for Term Lens hover cards
    if term_targets:
        for target_str, term_idx in term_targets:
            esc_target = html.escape(target_str)
            if len(esc_target) < 2 or esc_target not in rendered:
                continue
            # Tag-aware single replacement: split by HTML tags so attributes are never touched
            tokens = re.split(r"(<[^>]+>)", rendered)
            replaced = False
            for i, tok in enumerate(tokens):
                if not tok.startswith("<") and esc_target in tok:
                    tokens[i] = tok.replace(
                        esc_target,
                        f'<span class="term-hit" data-term-idx="{term_idx}">{esc_target}</span>',
                        1,
                    )
                    replaced = True
                    break
            if replaced:
                rendered = "".join(tokens)

    return rendered, cur_tn


def _highlight_cleaned_en(blk: BlockState, original_notes: dict[str, OriginalEndnote]) -> str:
    """Render cleaned English source, wrapping repaired OCR words in subtle inspectable spans."""
    text = blk.en_cleaned or blk.en_raw
    rendered = _inline_md_to_html(text)
    rendered = _attach_orig_note_badges(rendered, original_notes, side_prefix=f"en-{blk.id}")

    for fix in blk.source_fixes:
        esc_good = html.escape(fix.good)
        esc_bad = html.escape(fix.bad)
        if esc_good and esc_good in rendered:
            tokens = re.split(r"(<[^>]+>)", rendered)
            for i, tok in enumerate(tokens):
                if not tok.startswith("<") and esc_good in tok:
                    tokens[i] = tok.replace(
                        esc_good,
                        f'<span class="ocr-repaired" title="原 PDF 文本层残缺已自动修复: {esc_bad} → {esc_good}">{esc_good}</span>',
                        1,
                    )
                    break
            rendered = "".join(tokens)
    return rendered


def build_interactive_html_reader(
    *,
    out_path: Path,
    bible: BookBible,
    chapters: list[ChapterState],
    original_notes: dict[str, OriginalEndnote],
    reader_cfg: ReaderConfig,
) -> Path:
    """Compile translated state + Book Bible into a zero-dependency interactive scholarly HTML reader."""
    title_zh = bible.book_title_zh or bible.book_title_en or "译著阅读器"
    title_en = bible.book_title_en or ""
    author_display = (
        f"{bible.author_zh} ({bible.author_en})"
        if bible.author_zh and bible.author_en
        else (bible.author_zh or bible.author_en)
    )

    # Prepare glossary JSON & longest-first target matcher list for Term Lens
    glossary_json_list = [
        {
            "idx": idx,
            "source": g.source,
            "target": g.target,
            "kind": g.kind,
            "core": g.core,
            "disambiguation": g.disambiguation,
        }
        for idx, g in enumerate(bible.glossary)
        if g.target.strip()
    ]
    term_targets = sorted(
        [(g["target"].strip("《》"), g["idx"]) for g in glossary_json_list if len(g["target"].strip("《》")) >= 2],
        key=lambda pair: len(pair[0]),
        reverse=True,
    )

    orig_notes_registry: dict[str, dict] = {
        nid: {
            "id": nid,
            "marker": n.marker,
            "kind": "orig",
            "chapterId": n.chapter_id,
            "en": n.en,
            "zh": n.zh,
        }
        for nid, n in original_notes.items()
    }
    trans_notes_registry: dict[str, dict] = {}

    toc_items_html: list[str] = []
    chapters_html: list[str] = []
    tn_seq = 1
    total_blocks = 0
    translated_blocks = 0
    total_fixes = 0

    for ch in chapters:
        ch_title_zh = ch.title_zh or ch.title_en
        toc_items_html.append(
            f'<a class="toc-link" href="#chapter-{html.escape(ch.chapter_id)}" data-ch="{html.escape(ch.chapter_id)}">'
            f'<span class="toc-zh">{html.escape(ch_title_zh)}</span>'
            f'<span class="toc-en">{html.escape(ch.title_en)}</span>'
            f"</a>"
        )

        ch_summary_obj = bible.chapter_summaries.get(ch.chapter_id)
        summary_banner = ""
        if ch_summary_obj and ch_summary_obj.summary:
            summary_banner = (
                f'<div class="chapter-summary">'
                f'<div class="summary-label">本章论证导读</div>'
                f'<p>{html.escape(ch_summary_obj.summary)}</p>'
                f"</div>"
            )

        rows_html: list[str] = []
        for blk in ch.blocks:
            # Skip OCR noise/footer blocks intentionally resolved to empty string
            if blk.status.value != "pending" and not blk.zh.strip():
                continue
            total_blocks += 1
            if blk.zh.strip():
                translated_blocks += 1
            total_fixes += len(blk.source_fixes)

            page_badge = ""
            if blk.pages:
                p_str = f"p. {blk.pages[0]}" if len(blk.pages) == 1 else f"pp. {blk.pages[0]}–{blk.pages[-1]}"
                page_badge = f'<span class="page-locator" title="原书页码 ({blk.id})">{p_str}</span>'

            en_html = _highlight_cleaned_en(blk, original_notes)
            if blk.zh.strip():
                zh_html, tn_seq = _attach_translator_notes_and_terms(
                    blk.zh, blk, original_notes, term_targets, tn_seq, trans_notes_registry
                )
            else:
                zh_html = '<span class="untranslated-placeholder">（此段尚未翻译）</span>'

            b_cls = f"block-row type-{blk.type.value}"
            tag_name = "h3" if blk.type in (BlockType.SECTION_HEADING, BlockType.CHAPTER_TITLE) else (
                "blockquote" if blk.type in (BlockType.BLOCKQUOTE, BlockType.EPIGRAPH) else "p"
            )

            # Build inline margin sidenote chips for wide-screen immersive reading
            block_tn_ids = [
                k for k, v in trans_notes_registry.items() if v["blockId"] == blk.id
            ]
            sidenotes_html_parts: list[str] = []
            for nid in blk.orig_note_refs:
                if nid in orig_notes_registry:
                    on = orig_notes_registry[nid]
                    body_preview = html.escape(on["zh"] or on["en"])
                    sidenotes_html_parts.append(
                        f'<div class="margin-chip orig-chip" data-note-kind="orig" data-note-id="{html.escape(nid)}">'
                        f'<strong>[原注 {html.escape(on["marker"])}]</strong> {body_preview}</div>'
                    )
            for tid in block_tn_ids:
                tn_obj = trans_notes_registry[tid]
                sidenotes_html_parts.append(
                    f'<div class="margin-chip trans-chip {tn_obj["categoryClass"]}" data-note-kind="trans" data-note-id="{tid}">'
                    f'<strong>[译{tn_obj["num"]}·{html.escape(tn_obj["category"])}]</strong> '
                    f'{html.escape(tn_obj["content"])}</div>'
                )
            sidenote_rail = (
                f'<aside class="sidenote-cell">{"".join(sidenotes_html_parts)}</aside>'
                if sidenotes_html_parts
                else '<aside class="sidenote-cell empty"></aside>'
            )

            rows_html.append(
                f'<article class="{b_cls}" id="{html.escape(blk.id)}">'
                f'<div class="cell-en">{page_badge}<{tag_name}>{en_html}</{tag_name}></div>'
                f'<div class="cell-zh">{page_badge}<{tag_name}>{zh_html}</{tag_name}></div>'
                f"{sidenote_rail}"
                f"</article>"
            )

        chapters_html.append(
            f'<section class="book-chapter" id="chapter-{html.escape(ch.chapter_id)}">'
            f'<header class="chapter-header">'
            f'<h2 class="ch-title-zh">{html.escape(ch_title_zh)}</h2>'
            f'<div class="ch-title-en">{html.escape(ch.title_en)}</div>'
            f"</header>"
            f"{summary_banner}"
            f'<div class="chapter-blocks">{"".join(rows_html)}</div>'
            f"</section>"
        )

    embedded_data = json.dumps(
        {
            "origNotes": orig_notes_registry,
            "transNotes": trans_notes_registry,
            "glossary": glossary_json_list,
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")

    default_lens_cls = "term-lens-on" if reader_cfg.enable_term_tooltips else ""

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN" data-theme="{reader_cfg.default_theme}" data-mode="{reader_cfg.default_mode}">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(title_zh)} — Dragoman 学术精读版</title>
  <style>
    :root, [data-theme="paper"] {{
      --bg: #FAF7F0;
      --bg-elev: #F2ECE1;
      --bg-card: #FFFDF9;
      --fg: #23201C;
      --fg-muted: #6E665C;
      --border: #E2D9C8;
      --accent-trans: #9E472A;
      --accent-trans-bg: #FBECE6;
      --accent-orig: #255885;
      --accent-orig-bg: #E7F0F8;
      --accent-pun: #8A3B62;
      --accent-pun-bg: #F9EBF2;
      --accent-allusion: #6E521F;
      --accent-allusion-bg: #FBF3E2;
      --quote-bg: rgba(158, 71, 42, 0.04);
      --shadow: 0 10px 32px rgba(35, 32, 28, 0.14);
    }}
    [data-theme="light"] {{
      --bg: #FFFFFF;
      --bg-elev: #F5F6F8;
      --bg-card: #FFFFFF;
      --fg: #18191B;
      --fg-muted: #646A73;
      --border: #E4E7EC;
      --accent-trans: #B54708;
      --accent-trans-bg: #FEF0C7;
      --accent-orig: #175CD3;
      --accent-orig-bg: #EFF8FF;
      --accent-pun: #9E2A68;
      --accent-pun-bg: #FDF2FA;
      --accent-allusion: #7A5AF8;
      --accent-allusion-bg: #F4F3FF;
      --quote-bg: #F9FAFB;
      --shadow: 0 10px 30px rgba(16, 24, 40, 0.12);
    }}
    [data-theme="dark"] {{
      --bg: #141517;
      --bg-elev: #1D1F23;
      --bg-card: #23262B;
      --fg: #DDD8CE;
      --fg-muted: #938E84;
      --border: #2E3238;
      --accent-trans: #F39B6D;
      --accent-trans-bg: rgba(243, 155, 109, 0.15);
      --accent-orig: #7CC4FA;
      --accent-orig-bg: rgba(124, 196, 250, 0.15);
      --accent-pun: #F59AC2;
      --accent-pun-bg: rgba(245, 154, 194, 0.15);
      --accent-allusion: #E9C46A;
      --accent-allusion-bg: rgba(233, 196, 106, 0.15);
      --quote-bg: rgba(255, 255, 255, 0.03);
      --shadow: 0 12px 36px rgba(0, 0, 0, 0.55);
    }}

    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; font-size: 17px; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--fg);
      font-family: "Songti SC", "Source Han Serif SC", "Noto Serif CJK SC", "EB Garamond", Georgia, serif;
      line-height: 1.88;
      transition: background 0.2s, color 0.2s;
    }}

    /* Top Toolbar */
    .topbar {{
      position: sticky;
      top: 0;
      z-index: 100;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.75rem;
      padding: 0.55rem 1.1rem;
      background: var(--bg-elev);
      border-bottom: 1px solid var(--border);
      font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Inter", sans-serif;
      font-size: 0.82rem;
    }}
    .topbar-left, .topbar-right {{ display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap; }}
    .book-brand {{ font-weight: 600; color: var(--fg); max-width: 24rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    .btn, .seg-group button {{
      border: 1px solid var(--border);
      background: var(--bg-card);
      color: var(--fg);
      padding: 0.28rem 0.62rem;
      border-radius: 6px;
      cursor: pointer;
      font-size: 0.78rem;
      transition: all 0.15s;
    }}
    .btn:hover, .seg-group button:hover {{ border-color: var(--accent-trans); }}
    .btn.active, .seg-group button.active {{
      background: var(--accent-trans);
      color: #fff;
      border-color: var(--accent-trans);
    }}
    .seg-group {{ display: inline-flex; border-radius: 6px; overflow: hidden; }}
    .seg-group button {{ border-radius: 0; border-right-width: 0; }}
    .seg-group button:first-child {{ border-radius: 6px 0 0 6px; }}
    .seg-group button:last-child {{ border-radius: 0 6px 6px 0; border-right-width: 1px; }}

    .progress-track {{ position: fixed; top: 0; left: 0; height: 3px; background: var(--accent-trans); width: 0%; z-index: 200; }}

    /* 3-Pane Shell */
    .workspace {{
      display: grid;
      grid-template-columns: 250px minmax(0, 1fr) 330px;
      min-height: calc(100vh - 48px);
    }}
    body.hide-toc .workspace {{ grid-template-columns: 0px minmax(0, 1fr) 330px; }}
    body.hide-drawer .workspace {{ grid-template-columns: 250px minmax(0, 1fr) 0px; }}
    body.hide-toc.hide-drawer .workspace {{ grid-template-columns: 0px minmax(0, 1fr) 0px; }}

    /* Left TOC Sidebar */
    .toc-pane {{
      border-right: 1px solid var(--border);
      background: var(--bg-elev);
      overflow-y: auto;
      position: sticky;
      top: 46px;
      height: calc(100vh - 46px);
      padding: 1rem 0.85rem;
      font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif;
    }}
    body.hide-toc .toc-pane {{ display: none; }}
    .toc-heading {{ font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--fg-muted); margin-bottom: 0.65rem; font-weight: 600; }}
    .toc-link {{
      display: block;
      text-decoration: none;
      color: var(--fg);
      padding: 0.45rem 0.55rem;
      border-radius: 6px;
      margin-bottom: 0.25rem;
      font-size: 0.84rem;
      line-height: 1.38;
    }}
    .toc-link:hover {{ background: var(--bg-card); }}
    .toc-en {{ display: block; font-size: 0.72rem; color: var(--fg-muted); margin-top: 2px; }}
    .stats-box {{
      margin-top: 1.2rem;
      padding: 0.65rem;
      border-radius: 8px;
      background: var(--bg-card);
      border: 1px solid var(--border);
      font-size: 0.74rem;
      color: var(--fg-muted);
      line-height: 1.6;
    }}

    /* Main Reading Canvas */
    .reader-main {{
      padding: 2.5rem 2.4rem 6rem;
      max-width: 1280px;
      margin: 0 auto;
      width: 100%;
    }}
    .book-masthead {{
      text-align: center;
      padding-bottom: 2.2rem;
      margin-bottom: 2.8rem;
      border-bottom: 1px solid var(--border);
    }}
    .book-masthead h1 {{ font-size: 2.05rem; margin: 0 0 0.35rem; letter-spacing: 0.02em; }}
    .book-masthead .sub-en {{ font-family: "EB Garamond", Georgia, serif; font-style: italic; font-size: 1.18rem; color: var(--fg-muted); }}
    .book-masthead .author {{ margin-top: 0.65rem; font-size: 0.92rem; color: var(--fg-muted); }}

    .book-chapter {{ margin-bottom: 4.5rem; }}
    .chapter-header {{ margin-bottom: 1.6rem; padding-bottom: 0.75rem; border-bottom: 2px solid var(--border); }}
    .ch-title-zh {{ font-size: 1.55rem; margin: 0; }}
    .ch-title-en {{ font-family: "EB Garamond", Georgia, serif; font-size: 0.98rem; color: var(--fg-muted); margin-top: 0.2rem; }}

    .chapter-summary {{
      background: var(--quote-bg);
      border-left: 3px solid var(--accent-trans);
      padding: 0.75rem 1.1rem;
      border-radius: 0 8px 8px 0;
      margin-bottom: 1.8rem;
      font-size: 0.9rem;
    }}
    .chapter-summary .summary-label {{
      font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif;
      font-size: 0.72rem;
      font-weight: 700;
      color: var(--accent-trans);
      letter-spacing: 0.06em;
      margin-bottom: 0.25rem;
    }}
    .chapter-summary p {{ margin: 0; color: var(--fg-muted); }}

    /* View Mode Layouts */
    .block-row {{
      position: relative;
      padding: 0.55rem 0;
      border-radius: 6px;
      transition: background 0.2s;
    }}
    .block-row.highlight-flash {{ background: var(--accent-trans-bg); }}

    [data-mode="bilingual"] .block-row {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
      gap: 2.1rem;
      align-items: start;
      border-bottom: 1px dashed rgba(140, 130, 115, 0.16);
      padding: 0.85rem 0;
    }}
    [data-mode="bilingual"] .sidenote-cell {{ display: none; }}

    [data-mode="zh"] .cell-en {{ display: none; }}
    [data-mode="zh"] .reader-main {{ max-width: 980px; }}
    [data-mode="zh"] .block-row {{
      display: grid;
      grid-template-columns: minmax(0, 42rem) minmax(0, 15rem);
      gap: 1.8rem;
      justify-content: center;
    }}

    [data-mode="en"] .cell-zh, [data-mode="en"] .sidenote-cell {{ display: none; }}
    [data-mode="en"] .reader-main {{ max-width: 44rem; }}

    .cell-en {{
      font-family: "EB Garamond", Georgia, "Times New Roman", serif;
      font-size: 1.04rem;
      line-height: 1.72;
      color: var(--fg);
    }}
    .cell-zh {{ font-size: 1rem; line-height: 1.92; text-align: justify; }}
    .cell-en p, .cell-zh p {{ margin: 0; }}
    .cell-en h3, .cell-zh h3 {{
      font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif;
      font-size: 1.12rem;
      margin: 1.1rem 0 0.3rem;
      letter-spacing: 0.02em;
    }}
    .cell-en blockquote, .cell-zh blockquote {{
      margin: 0.35rem 0;
      padding: 0.55rem 1rem;
      border-left: 3px solid var(--border);
      background: var(--quote-bg);
      font-size: 0.94rem;
    }}
    .cell-zh blockquote {{
      font-family: "LXGW WenKai", "Kaiti SC", "STKaiti", "Songti SC", serif;
    }}
    .type-epigraph blockquote {{ border-left-color: var(--accent-allusion); font-style: italic; }}

    .page-locator {{
      float: right;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.66rem;
      color: var(--fg-muted);
      opacity: 0.55;
      margin-left: 0.5rem;
      user-select: none;
    }}
    [data-mode="bilingual"] .cell-zh .page-locator {{ display: none; }}

    /* Inline Note Badges */
    .note-ref {{
      display: inline-block;
      font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif;
      font-size: 0.68rem;
      font-weight: 600;
      line-height: 1.2;
      padding: 1px 5px;
      margin: 0 2px;
      border-radius: 4px;
      cursor: pointer;
      vertical-align: super;
      user-select: none;
      transition: transform 0.12s;
    }}
    .note-ref:hover {{ transform: translateY(-1px); }}
    .orig-note-ref {{ color: var(--accent-orig); background: var(--accent-orig-bg); }}
    .trans-note-ref {{ color: var(--accent-trans); background: var(--accent-trans-bg); }}
    .trans-note-ref.badge-pun {{ color: var(--accent-pun); background: var(--accent-pun-bg); }}
    .trans-note-ref.badge-allusion {{ color: var(--accent-allusion); background: var(--accent-allusion-bg); }}

    /* Term Lens & OCR Fix Highlight */
    body.term-lens-on .term-hit {{
      border-bottom: 1.5px dotted var(--accent-trans);
      cursor: help;
      padding-bottom: 1px;
    }}
    .ocr-repaired {{
      border-bottom: 1px dashed var(--accent-orig);
    }}

    /* Margin Sidenote Chips (Chinese Immersive Mode) */
    .sidenote-cell {{
      font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif;
      font-size: 0.76rem;
      line-height: 1.52;
      color: var(--fg-muted);
    }}
    .margin-chip {{
      padding: 0.45rem 0.6rem;
      margin-bottom: 0.45rem;
      border-radius: 6px;
      background: var(--bg-elev);
      border-left: 2.5px solid var(--accent-trans);
      cursor: pointer;
    }}
    .margin-chip.orig-chip {{ border-left-color: var(--accent-orig); }}

    /* Right Interactive Drawer (Notes + Glossary + Search) */
    .drawer-pane {{
      border-left: 1px solid var(--border);
      background: var(--bg-elev);
      position: sticky;
      top: 46px;
      height: calc(100vh - 46px);
      display: flex;
      flex-direction: column;
      font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif;
    }}
    body.hide-drawer .drawer-pane {{ display: none; }}
    .drawer-tabs {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      border-bottom: 1px solid var(--border);
    }}
    .drawer-tabs button {{
      background: none;
      border: none;
      padding: 0.65rem 0.4rem;
      font-size: 0.78rem;
      font-weight: 600;
      color: var(--fg-muted);
      cursor: pointer;
      border-bottom: 2px solid transparent;
    }}
    .drawer-tabs button.active {{ color: var(--accent-trans); border-bottom-color: var(--accent-trans); }}
    .drawer-search {{ padding: 0.6rem 0.75rem; border-bottom: 1px solid var(--border); }}
    .drawer-search input {{
      width: 100%;
      padding: 0.42rem 0.65rem;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--bg-card);
      color: var(--fg);
      font-size: 0.8rem;
    }}
    .drawer-body {{ flex: 1; overflow-y: auto; padding: 0.75rem; }}
    .drawer-card {{
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.68rem 0.78rem;
      margin-bottom: 0.6rem;
      font-size: 0.8rem;
      line-height: 1.55;
      cursor: pointer;
      transition: border-color 0.15s;
    }}
    .drawer-card:hover, .drawer-card.focused {{ border-color: var(--accent-trans); }}
    .card-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.3rem; font-weight: 600; }}
    .card-tag {{ font-size: 0.68rem; padding: 1px 6px; border-radius: 4px; background: var(--accent-trans-bg); color: var(--accent-trans); }}
    .card-tag.orig {{ background: var(--accent-orig-bg); color: var(--accent-orig); }}
    .card-sub {{ font-size: 0.74rem; color: var(--fg-muted); margin-top: 0.3rem; }}

    /* Floating Hover Popover */
    #hover-popover {{
      position: fixed;
      z-index: 500;
      max-width: 390px;
      background: var(--bg-card);
      color: var(--fg);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 0.85rem 1rem;
      box-shadow: var(--shadow);
      font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif;
      font-size: 0.83rem;
      line-height: 1.6;
      display: none;
      pointer-events: auto;
    }}
    #hover-popover .pop-title {{ font-weight: 700; margin-bottom: 0.35rem; display: flex; align-items: center; gap: 0.45rem; }}
    #hover-popover .pop-orig-en {{ margin-top: 0.45rem; padding-top: 0.45rem; border-top: 1px dashed var(--border); font-family: "EB Garamond", Georgia, serif; font-size: 0.85rem; color: var(--fg-muted); }}

    @media (max-width: 1080px) {{
      .workspace, body.hide-toc .workspace {{ grid-template-columns: 1fr !important; }}
      .toc-pane, .drawer-pane, [data-mode="zh"] .sidenote-cell {{ display: none !important; }}
      [data-mode="zh"] .block-row, [data-mode="bilingual"] .block-row {{ grid-template-columns: 1fr; gap: 0.75rem; }}
      .reader-main {{ padding: 1.2rem 1rem 4rem; }}
    }}
    @media print {{
      .topbar, .toc-pane, .drawer-pane, #hover-popover, .progress-track {{ display: none !important; }}
      .workspace {{ display: block; }}
      .reader-main {{ max-width: 100%; padding: 0; }}
    }}
  </style>
</head>
<body class="{default_lens_cls}">
  <div class="progress-track" id="progress-bar"></div>
  <header class="topbar">
    <div class="topbar-left">
      <button class="btn" id="toggle-toc" title="切换左侧目录">目录</button>
      <span class="book-brand">{html.escape(title_zh)}</span>
    </div>
    <div class="topbar-right">
      <div class="seg-group" id="mode-switcher" role="group" aria-label="阅读模式">
        <button data-set-mode="bilingual">双语并排</button>
        <button data-set-mode="zh">沉浸译文</button>
        <button data-set-mode="en">纯净原文</button>
      </div>
      <button class="btn {'active' if reader_cfg.enable_term_tooltips else ''}" id="toggle-lens" title="悬停高亮核心哲学概念辨析">术语透镜</button>
      <div class="seg-group" id="theme-switcher">
        <button data-set-theme="paper">羊皮纸</button>
        <button data-set-theme="light">纯白</button>
        <button data-set-theme="dark">暗夜</button>
      </div>
      <div class="seg-group">
        <button id="font-dec" title="缩小字号">A-</button>
        <button id="font-inc" title="放大字号">A+</button>
      </div>
      <button class="btn active" id="toggle-drawer" title="切换右侧注释与词典栏">注释栏</button>
    </div>
  </header>

  <div class="workspace">
    <nav class="toc-pane" aria-label="章节目录">
      <div class="toc-heading">目录 / Contents</div>
      {"".join(toc_items_html)}
      <div class="stats-box">
        <div>段落进度：{translated_blocks} / {total_blocks} 段</div>
        <div>译者学术注：{len(trans_notes_registry)} 条</div>
        <div>原书尾注：{len(orig_notes_registry)} 条</div>
        <div>核心术语库：{len(glossary_json_list)} 条</div>
        <div>原文勘误修补：{total_fixes} 处</div>
      </div>
    </nav>

    <main class="reader-main">
      <div class="book-masthead">
        <h1>{html.escape(title_zh)}</h1>
        <div class="sub-en">{html.escape(title_en)}</div>
        {f'<div class="author">{html.escape(author_display)}</div>' if author_display else ''}
      </div>
      {"".join(chapters_html)}
    </main>

    <aside class="drawer-pane" aria-label="学术注释与术语库">
      <div class="drawer-tabs">
        <button class="active" data-tab="trans">译者注 ({len(trans_notes_registry)})</button>
        <button data-tab="orig">原书注 ({len(orig_notes_registry)})</button>
        <button data-tab="glossary">术语库 ({len(glossary_json_list)})</button>
      </div>
      <div class="drawer-search">
        <input type="search" id="drawer-filter" placeholder="搜索注释、双关、用典或哲学概念..." />
      </div>
      <div class="drawer-body" id="drawer-list"></div>
    </aside>
  </div>

  <div id="hover-popover" role="tooltip"></div>

  <script id="dragoman-data" type="application/json">{embedded_data}</script>
  <script>
    (() => {{
      const DATA = JSON.parse(document.getElementById('dragoman-data').textContent);
      const root = document.documentElement;
      const body = document.body;
      const popover = document.getElementById('hover-popover');
      const drawerList = document.getElementById('drawer-list');
      const filterInput = document.getElementById('drawer-filter');
      const STORAGE_KEY = 'dragoman_reader_' + {json.dumps(title_en or title_zh)};

      let state = {{
        mode: root.getAttribute('data-mode') || 'bilingual',
        theme: root.getAttribute('data-theme') || 'paper',
        fontSize: 17,
        lens: body.classList.contains('term-lens-on'),
        tab: 'trans',
      }};
      try {{
        const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{{}}');
        state = {{ ...state, ...saved }};
      }} catch (_) {{}}

      function persist() {{
        try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); }} catch (_) {{}}
      }}

      function syncUI() {{
        root.setAttribute('data-mode', state.mode);
        root.setAttribute('data-theme', state.theme);
        root.style.fontSize = state.fontSize + 'px';
        body.classList.toggle('term-lens-on', !!state.lens);
        document.getElementById('toggle-lens').classList.toggle('active', !!state.lens);
        document.querySelectorAll('[data-set-mode]').forEach(b =>
          b.classList.toggle('active', b.dataset.setMode === state.mode)
        );
        document.querySelectorAll('[data-set-theme]').forEach(b =>
          b.classList.toggle('active', b.dataset.setTheme === state.theme)
        );
        document.querySelectorAll('[data-tab]').forEach(b =>
          b.classList.toggle('active', b.dataset.tab === state.tab)
        );
      }}

      function esc(s) {{
        const d = document.createElement('div');
        d.textContent = s || '';
        return d.innerHTML;
      }}

      function renderDrawer() {{
        const q = (filterInput.value || '').trim().toLowerCase();
        const cards = [];
        if (state.tab === 'trans') {{
          Object.values(DATA.transNotes).forEach(n => {{
            const hay = (n.category + ' ' + n.sourceTerm + ' ' + n.anchor + ' ' + n.content).toLowerCase();
            if (q && !hay.includes(q)) return;
            cards.push(
              `<div class="drawer-card" id="card-${{n.id}}" data-jump="${{n.blockId}}">
                <div class="card-head">
                  <span>译注 #${{n.num}} ${{n.sourceTerm ? '· ' + esc(n.sourceTerm) : ''}}</span>
                  <span class="card-tag">${{esc(n.category)}}</span>
                </div>
                <div>${{esc(n.content)}}</div>
              </div>`
            );
          }});
        }} else if (state.tab === 'orig') {{
          Object.values(DATA.origNotes).forEach(n => {{
            const hay = (n.id + ' ' + n.en + ' ' + n.zh).toLowerCase();
            if (q && !hay.includes(q)) return;
            const refEl = document.querySelector(`[data-note-id="${{n.id}}"]`);
            const blkId = refEl ? refEl.closest('.block-row')?.id || '' : '';
            cards.push(
              `<div class="drawer-card" id="card-${{n.id}}" data-jump="${{blkId}}">
                <div class="card-head">
                  <span>原注 [${{esc(n.marker)}}]</span>
                  <span class="card-tag orig">${{esc(n.chapterId)}}</span>
                </div>
                ${{n.zh ? `<div>${{esc(n.zh)}}</div>` : ''}}
                <div class="card-sub">${{esc(n.en)}}</div>
              </div>`
            );
          }});
        }} else {{
          DATA.glossary.forEach(g => {{
            const hay = (g.source + ' ' + g.target + ' ' + g.disambiguation).toLowerCase();
            if (q && !hay.includes(q)) return;
            cards.push(
              `<div class="drawer-card">
                <div class="card-head">
                  <span>${{esc(g.target)}}</span>
                  <span class="card-tag">${{esc(g.kind)}}</span>
                </div>
                <div style="font-family: Georgia, serif; font-style: italic;">${{esc(g.source)}}</div>
                ${{g.disambiguation ? `<div class="card-sub">${{esc(g.disambiguation)}}</div>` : ''}}
              </div>`
            );
          }});
        }}
        drawerList.innerHTML = cards.length ? cards.join('') : '<div style="color:var(--fg-muted);font-size:0.8rem;padding:1rem 0;">无匹配条目</div>';
      }}

      drawerList.addEventListener('click', e => {{
        const card = e.target.closest('[data-jump]');
        if (!card || !card.dataset.jump) return;
        const target = document.getElementById(card.dataset.jump);
        if (target) {{
          target.scrollIntoView({{ behavior: 'smooth', block: 'center' }});
          target.classList.add('highlight-flash');
          setTimeout(() => target.classList.remove('highlight-flash'), 1600);
        }}
      }});

      function showPopover(anchorEl, htmlContent) {{
        popover.innerHTML = htmlContent;
        popover.style.display = 'block';
        const rect = anchorEl.getBoundingClientRect();
        const popRect = popover.getBoundingClientRect();
        let left = rect.left;
        if (left + popRect.width > window.innerWidth - 16) {{
          left = Math.max(12, window.innerWidth - popRect.width - 16);
        }}
        let top = rect.bottom + 8;
        if (top + popRect.height > window.innerHeight - 16) {{
          top = Math.max(12, rect.top - popRect.height - 8);
        }}
        popover.style.left = left + 'px';
        popover.style.top = top + 'px';
      }}

      let hideTimer = null;
      function scheduleHide() {{
        hideTimer = setTimeout(() => {{ popover.style.display = 'none'; }}, 180);
      }}
      popover.addEventListener('mouseenter', () => clearTimeout(hideTimer));
      popover.addEventListener('mouseleave', scheduleHide);

      document.addEventListener('mouseover', e => {{
        const noteEl = e.target.closest('.note-ref');
        if (noteEl) {{
          clearTimeout(hideTimer);
          const kind = noteEl.dataset.noteKind;
          const id = noteEl.dataset.noteId;
          if (kind === 'trans' && DATA.transNotes[id]) {{
            const n = DATA.transNotes[id];
            showPopover(noteEl, `
              <div class="pop-title">
                <span class="card-tag">${{esc(n.category)}}</span>
                <span>译注 #${{n.num}} ${{n.sourceTerm ? '· ' + esc(n.sourceTerm) : ''}}</span>
              </div>
              <div>${{esc(n.content)}}</div>
            `);
          }} else if (kind === 'orig' && DATA.origNotes[id]) {{
            const n = DATA.origNotes[id];
            showPopover(noteEl, `
              <div class="pop-title">
                <span class="card-tag orig">原书尾注 [${{esc(n.marker)}}]</span>
              </div>
              ${{n.zh ? `<div>${{esc(n.zh)}}</div>` : ''}}
              <div class="pop-orig-en">${{esc(n.en)}}</div>
            `);
          }} else {{
            showPopover(noteEl, `<div>原书注释 <code>${{esc(id)}}</code>（未在书末尾注区检索到正文）</div>`);
          }}
          return;
        }}

        if (state.lens) {{
          const termEl = e.target.closest('.term-hit');
          if (termEl) {{
            clearTimeout(hideTimer);
            const g = DATA.glossary[Number(termEl.dataset.termIdx)];
            if (g) {{
              showPopover(termEl, `
                <div class="pop-title">
                  <span class="card-tag">${{esc(g.kind)}}</span>
                  <span>${{esc(g.target)}}</span>
                </div>
                <div style="font-family:Georgia,serif;font-style:italic;margin-bottom:4px;">${{esc(g.source)}}</div>
                ${{g.disambiguation ? `<div style="color:var(--fg-muted);">${{esc(g.disambiguation)}}</div>` : ''}}
              `);
            }}
          }}
        }}
      }});

      document.addEventListener('mouseout', e => {{
        if (e.target.closest('.note-ref') || e.target.closest('.term-hit')) scheduleHide();
      }});

      // Click badge -> focus corresponding card in right drawer
      document.addEventListener('click', e => {{
        const noteEl = e.target.closest('.note-ref');
        if (!noteEl) return;
        state.tab = noteEl.dataset.noteKind === 'orig' ? 'orig' : 'trans';
        body.classList.remove('hide-drawer');
        syncUI();
        renderDrawer();
        const card = document.getElementById('card-' + noteEl.dataset.noteId);
        if (card) {{
          card.scrollIntoView({{ behavior: 'smooth', block: 'center' }});
          card.classList.add('focused');
          setTimeout(() => card.classList.remove('focused'), 1800);
        }}
      }});

      // Toolbar controls
      document.getElementById('mode-switcher').addEventListener('click', e => {{
        const m = e.target.dataset.setMode;
        if (m) {{ state.mode = m; syncUI(); persist(); }}
      }});
      document.getElementById('theme-switcher').addEventListener('click', e => {{
        const t = e.target.dataset.setTheme;
        if (t) {{ state.theme = t; syncUI(); persist(); }}
      }});
      document.getElementById('toggle-lens').addEventListener('click', () => {{
        state.lens = !state.lens; syncUI(); persist();
      }});
      document.getElementById('font-dec').addEventListener('click', () => {{
        state.fontSize = Math.max(14, state.fontSize - 1); syncUI(); persist();
      }});
      document.getElementById('font-inc').addEventListener('click', () => {{
        state.fontSize = Math.min(23, state.fontSize + 1); syncUI(); persist();
      }});
      document.getElementById('toggle-toc').addEventListener('click', () => body.classList.toggle('hide-toc'));
      document.getElementById('toggle-drawer').addEventListener('click', el => {{
        body.classList.toggle('hide-drawer');
        el.currentTarget.classList.toggle('active', !body.classList.contains('hide-drawer'));
      }});
      document.querySelectorAll('[data-tab]').forEach(btn => {{
        btn.addEventListener('click', () => {{ state.tab = btn.dataset.tab; syncUI(); renderDrawer(); }});
      }});
      filterInput.addEventListener('input', renderDrawer);

      window.addEventListener('scroll', () => {{
        const h = document.documentElement.scrollHeight - window.innerHeight;
        const pct = h > 0 ? Math.min(100, (window.scrollY / h) * 100) : 0;
        document.getElementById('progress-bar').style.width = pct + '%';
      }}, {{ passive: true }});

      syncUI();
      renderDrawer();
    }})();
  </script>
</body>
</html>
"""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path
