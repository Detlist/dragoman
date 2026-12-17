"""Export zero-extra-cost cleaned foreign source Markdown, Chinese Markdown, and Bilingual Markdown."""

from __future__ import annotations

from pathlib import Path

from dragoman.models import BlockType, BookBible, ChapterState, OriginalEndnote


def _format_block_md(text: str, btype: BlockType) -> str:
    if not text.strip():
        return ""
    if btype == BlockType.CHAPTER_TITLE:
        return f"## {text}"
    if btype == BlockType.SECTION_HEADING:
        return f"### {text}"
    if btype == BlockType.EPIGRAPH:
        lines = [f"> *{line.strip('* ')}*" for line in text.splitlines() if line.strip()]
        return "\n".join(lines)
    if btype == BlockType.BLOCKQUOTE:
        lines = [f"> {line}" for line in text.splitlines() if line.strip()]
        return "\n".join(lines)
    return text


def export_markdown_editions(
    *,
    dist_dir: Path,
    slug: str,
    bible: BookBible,
    chapters: list[ChapterState],
    original_notes: dict[str, OriginalEndnote],
) -> dict[str, Path]:
    """Write cleaned original source Markdown, Chinese translation Markdown, and Bilingual Markdown."""
    dist_dir.mkdir(parents=True, exist_ok=True)

    en_lines: list[str] = [f"# {bible.book_title_en or slug}"]
    if bible.author_en:
        en_lines.append(f"*{bible.author_en}*\n")

    zh_lines: list[str] = [f"# {bible.book_title_zh or bible.book_title_en or slug}"]
    if bible.author_zh or bible.author_en:
        zh_lines.append(f"*{bible.author_zh or bible.author_en}*\n")

    bi_lines: list[str] = [
        f"# {bible.book_title_zh or bible.book_title_en} / {bible.book_title_en}"
    ]

    referenced_notes: list[OriginalEndnote] = []
    seen_nids: set[str] = set()
    t_note_seq = 1
    zh_translator_footnotes: list[str] = []

    for ch in chapters:
        en_lines.append(f"\n---\n\n## {ch.title_en}\n")
        zh_title = ch.title_zh or ch.title_en
        zh_lines.append(f"\n---\n\n## {zh_title}\n")
        bi_lines.append(f"\n---\n\n## {zh_title} ({ch.title_en})\n")

        for blk in ch.blocks:
            if blk.status.value != "pending" and not blk.zh.strip():
                continue
            clean_en = blk.en_cleaned or blk.en_raw
            zh_txt = blk.zh or "*(待译)*"

            for nid in blk.orig_note_refs:
                if nid in original_notes and nid not in seen_nids:
                    referenced_notes.append(original_notes[nid])
                    seen_nids.add(nid)

            for tn in blk.translator_notes:
                tag = f"[^tn_{t_note_seq}]"
                if tn.anchor and tn.anchor in zh_txt:
                    zh_txt = zh_txt.replace(tn.anchor, f"{tn.anchor}{tag}", 1)
                else:
                    zh_txt = f"{zh_txt}{tag}"
                zh_translator_footnotes.append(
                    f"{tag}: 【译注·{tn.category.value}】{tn.content}"
                )
                t_note_seq += 1

            en_lines.append(_format_block_md(clean_en, blk.type) + "\n")
            zh_lines.append(_format_block_md(zh_txt, blk.type) + "\n")
            bi_lines.append(
                _format_block_md(clean_en, blk.type)
                + "\n\n"
                + _format_block_md(zh_txt, blk.type)
                + "\n"
            )

    if referenced_notes:
        en_lines.append("\n---\n\n## Notes\n")
        zh_lines.append("\n---\n\n## 原书注释\n")
        bi_lines.append("\n---\n\n## Notes / 原书注释\n")
        for n in referenced_notes:
            en_lines.append(f"[^{n.note_id}]: {n.en}")
            zh_note_body = f"{n.zh} （原文：{n.en}）" if n.zh else n.en
            zh_lines.append(f"[^{n.note_id}]: {zh_note_body}")
            bi_lines.append(f"[^{n.note_id}]: {zh_note_body}")

    if zh_translator_footnotes:
        zh_lines.append("\n## 译者学术注释\n")
        zh_lines.extend(zh_translator_footnotes)
        bi_lines.append("\n## 译者学术注释\n")
        bi_lines.extend(zh_translator_footnotes)

    p_en = dist_dir / f"{slug}_cleaned_source.md"
    p_zh = dist_dir / f"{slug}_zh.md"
    p_bi = dist_dir / f"{slug}_bilingual.md"

    p_en.write_text("\n".join(en_lines) + "\n", encoding="utf-8")
    p_zh.write_text("\n".join(zh_lines) + "\n", encoding="utf-8")
    p_bi.write_text("\n".join(bi_lines) + "\n", encoding="utf-8")

    return {"cleaned_source_md": p_en, "zh_md": p_zh, "bilingual_md": p_bi}
