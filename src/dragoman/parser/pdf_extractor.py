"""PDF-to-DocumentAST parser preserving italics, bold, superscript endnotes, epigraphs, and blockquotes."""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf as fitz  # PyMuPDF

from dragoman.models import ASTBlock, BlockType, ChapterAST, DocumentAST, OriginalEndnote
from dragoman.parser.text_cleaner import (
    dehyphenate_linebreaks,
    is_running_folio_line,
    normalize_unicode_and_ligatures,
    recover_ocr_superscript_markers,
    should_stitch_across_page,
    stitch_two_texts,
)


@dataclass
class RawVisualBlock:
    page_num: int
    x0: float
    y0: float
    x1: float
    y1: float
    font_size: float
    is_bold: bool
    is_italic_dominant: bool
    text: str


@dataclass
class RawChapterBucket:
    chapter_id: str
    title: str
    order: int
    start_page: int
    end_page: int
    blocks: list[RawVisualBlock] = field(default_factory=list)


RE_NOTE_LINE_START = re.compile(r"^\s*(\d{1,3})[.)\s]+(.+)$")
RE_CHAPTER_NUM_ONLY = re.compile(r"^\s*(?:chapter\s+)?(\d{1,2}|[IVXLC]{1,6})\s*$", re.IGNORECASE)


def _format_line_spans(spans: list[dict], body_size: float, chapter_id: str) -> tuple[str, float, bool, bool]:
    """Convert PyMuPDF line spans into Markdown (*italic*, **bold**, [^note]) plus typographic stats."""
    parts: list[str] = []
    sizes: list[float] = []
    bold_chars = 0
    italic_chars = 0
    total_chars = 0

    for sp in spans:
        raw_txt = normalize_unicode_and_ligatures(sp.get("text", ""))
        if not raw_txt:
            continue
        flags = int(sp.get("flags", 0))
        size = float(sp.get("size", body_size))
        font_name = (sp.get("font") or "").lower()

        is_super = bool(flags & 1) or (
            size < body_size * 0.78 and raw_txt.strip().isdigit() and len(raw_txt.strip()) <= 3
        )
        is_italic = bool(flags & 2) or ("italic" in font_name) or ("oblique" in font_name)
        is_bold = bool(flags & 16) or ("bold" in font_name)

        stripped = raw_txt.strip()
        if not stripped:
            parts.append(" ")
            continue

        if is_super and stripped.isdigit():
            parts.append(f"[^{chapter_id}_n{stripped}]")
            continue

        n = len(stripped)
        total_chars += n
        sizes.append(size)
        if is_bold:
            bold_chars += n
        if is_italic:
            italic_chars += n

        lead_ws = " " if raw_txt[0].isspace() else ""
        trail_ws = " " if raw_txt[-1].isspace() else ""

        if is_bold and is_italic:
            formatted = f"***{stripped}***"
        elif is_bold:
            formatted = f"**{stripped}**"
        elif is_italic:
            formatted = f"*{stripped}*"
        else:
            formatted = stripped

        parts.append(f"{lead_ws}{formatted}{trail_ws}")

    joined = "".join(parts)
    # Coalesce adjacent identical markdown wrappers: "*On* *the*" -> "*On the*"
    joined = re.sub(r"\*(\s+)\*", r"\1", joined)
    joined = re.sub(r"\*\*(\s+)\*\*", r"\1", joined)

    avg_size = statistics.median(sizes) if sizes else body_size
    bold_dom = total_chars > 0 and (bold_chars / total_chars) > 0.65
    italic_dom = total_chars > 0 and (italic_chars / total_chars) > 0.70
    return joined.strip(), avg_size, bold_dom, italic_dom


def _estimate_book_typography(doc: fitz.Document) -> tuple[float, float]:
    """Sample middle pages of the PDF to estimate median body font size and baseline left margin x0."""
    sizes: list[float] = []
    x0s: list[float] = []
    total = len(doc)
    sample_indices = range(min(5, total), min(total, 45)) if total > 6 else range(total)

    for idx in sample_indices:
        page = doc[idx]
        p_height = float(page.rect.height)
        d = page.get_text("dict")
        for b in d.get("blocks", []):
            if b.get("type") != 0:
                continue
            bx0, by0, _, by1 = b["bbox"]
            if by0 < p_height * 0.12 or by1 > p_height * 0.88:
                continue
            for line in b.get("lines", []):
                line_text = "".join(sp.get("text", "") for sp in line.get("spans", [])).strip()
                if len(line_text) >= 35:
                    x0s.append(float(line["bbox"][0]))
                    for sp in line.get("spans", []):
                        if len(sp.get("text", "").strip()) >= 5:
                            sizes.append(float(sp.get("size", 11.0)))

    body_size = statistics.median(sizes) if sizes else 11.0
    # Use 20th percentile of x0s so indented paragraphs/blockquotes don't skew the true left margin
    sorted_x0 = sorted(x0s)
    base_x0 = sorted_x0[int(len(sorted_x0) * 0.2)] if sorted_x0 else 50.0
    return body_size, base_x0


def _detect_chapters_from_toc_or_headings(
    doc: fitz.Document, body_size: float
) -> list[tuple[str, str, int, int]]:
    """Return list of (chapter_id, title, start_page_1based, end_page_1based)."""
    total_pages = len(doc)
    toc = doc.get_toc(simple=True)
    if toc:
        top_entries = [(title.strip(), int(page)) for lvl, title, page in toc if lvl == 1 and 1 <= page <= total_pages]
        if len(top_entries) >= 2:
            ranges: list[tuple[str, str, int, int]] = []
            if top_entries[0][1] > 1:
                ranges.append(("frontmatter", "Front Matter", 1, top_entries[0][1] - 1))
            for i, (title, sp) in enumerate(top_entries):
                ep = (top_entries[i + 1][1] - 1) if i + 1 < len(top_entries) else total_pages
                if ep < sp:
                    ep = sp
                cid = "notes" if title.lower() in ("notes", "endnotes") else f"ch{i + 1:02d}"
                ranges.append((cid, title, sp, ep))
            return ranges

    # Fallback heuristic chapter detection for books without embedded PDF outline/bookmarks
    chapter_starts: list[tuple[int, str]] = []
    for p_idx in range(total_pages):
        page = doc[p_idx]
        p_num = p_idx + 1
        p_height = float(page.rect.height)
        d = page.get_text("dict")
        top_lines: list[tuple[float, float, str]] = []
        for b in d.get("blocks", []):
            if b.get("type") != 0:
                continue
            for line in b.get("lines", []):
                y0 = float(line["bbox"][1])
                txt = "".join(sp.get("text", "") for sp in line.get("spans", [])).strip()
                if not txt or len(txt) <= 1 and not txt.isdigit():
                    continue
                sz = statistics.median([float(sp.get("size", body_size)) for sp in line.get("spans", []) if sp.get("text", "").strip()] or [body_size])
                top_lines.append((y0, sz, txt))

        top_lines.sort(key=lambda item: item[0])
        if not top_lines:
            continue

        first_y0, first_sz, first_txt = top_lines[0]
        clean_first = re.sub(r"\s+", " ", first_txt).strip()

        # Case A: Standard named sections near top of page (Contents, Foreword, Conclusion, Notes, Introduction...)
        if first_y0 < p_height * 0.35 and clean_first.lower() in (
            "contents",
            "foreword",
            "preface",
            "introduction",
            "conclusion",
            "epilogue",
            "afterword",
            "notes",
            "endnotes",
        ):
            chapter_starts.append((p_num, clean_first))
            continue

        # Case B: Standalone chapter number followed by ALL-CAPS or large chapter title (like Semiotext(e)!)
        if first_y0 < p_height * 0.30 and RE_CHAPTER_NUM_ONLY.match(clean_first) and len(top_lines) >= 2:
            title_parts = [clean_first + "."]
            for ny0, nsz, ntxt in top_lines[1:4]:
                if ny0 < p_height * 0.38 and (ntxt.isupper() or nsz >= body_size * 1.12) and len(ntxt) < 70:
                    title_parts.append(ntxt.title() if ntxt.isupper() else ntxt)
                else:
                    break
            if len(title_parts) > 1:
                chapter_starts.append((p_num, " ".join(title_parts)))
                continue

        # Case C: Unnumbered ALL-CAPS chapter opening after a blank page or generous sinkage (top sink > 10% and < 28%)
        if (
            p_idx > 2
            and p_height * 0.10 <= first_y0 <= p_height * 0.25
            and clean_first.isupper()
            and 8 <= len(clean_first) <= 55
            and first_sz >= body_size * 1.05
        ):
            # Check if previous page was blank (classic book design!)
            prev_txt = doc[p_idx - 1].get_text("text").strip()
            if len(prev_txt) < 10:
                title_parts = [clean_first.title()]
                for ny0, _, ntxt in top_lines[1:3]:
                    if ny0 - first_y0 < 45 and ntxt.isupper() and len(ntxt) < 55:
                        title_parts.append(ntxt.title())
                    else:
                        break
                chapter_starts.append((p_num, " ".join(title_parts)))

    if not chapter_starts:
        return [("ch01", "Full Text", 1, total_pages)]

    ranges = []
    if chapter_starts[0][0] > 1:
        ranges.append(("frontmatter", "Front Matter", 1, chapter_starts[0][0] - 1))

    ch_counter = 1
    for i, (sp, title) in enumerate(chapter_starts):
        ep = (chapter_starts[i + 1][0] - 1) if i + 1 < len(chapter_starts) else total_pages
        if ep < sp:
            ep = sp
        low = title.lower()
        if low in ("notes", "endnotes"):
            cid = "notes"
        elif low == "contents":
            cid = "contents"
        else:
            cid = f"ch{ch_counter:02d}"
            ch_counter += 1
        ranges.append((cid, title, sp, ep))
    return ranges


def _parse_endnotes_chapter(
    doc: fitz.Document,
    start_page: int,
    end_page: int,
    chapter_map_by_title: dict[str, str],
    default_chapters: list[str],
) -> dict[str, OriginalEndnote]:
    """Parse an Endnotes / Notes section at the end of a book into structured OriginalEndnote records."""
    notes: dict[str, OriginalEndnote] = {}
    active_chapter_id = default_chapters[0] if default_chapters else "ch01"
    chapter_idx = 0
    current_marker = ""
    current_lines: list[str] = []

    def _flush() -> None:
        nonlocal current_marker, current_lines
        if current_marker and current_lines:
            nid = f"{active_chapter_id}_n{current_marker}"
            cleaned_text = dehyphenate_linebreaks("\n".join(current_lines))
            notes[nid] = OriginalEndnote(
                note_id=nid,
                marker=current_marker,
                chapter_id=active_chapter_id,
                en=cleaned_text,
            )
        current_marker = ""
        current_lines = []

    for p_num in range(start_page, end_page + 1):
        page = doc[p_num - 1]
        p_height = float(page.rect.height)
        d = page.get_text("dict")
        for b in d.get("blocks", []):
            if b.get("type") != 0:
                continue
            for line in b.get("lines", []):
                y0, y1 = float(line["bbox"][1]), float(line["bbox"][3])
                txt = normalize_unicode_and_ligatures(
                    "".join(sp.get("text", "") for sp in line.get("spans", []))
                ).strip()
                if not txt or is_running_folio_line(txt, y0, y1, p_height):
                    continue
                if txt.lower() in ("notes", "endnotes"):
                    continue

                # Check if line switches chapter heading inside Notes section
                matched_cid = None
                for t_key, cid in chapter_map_by_title.items():
                    if t_key and (txt.lower() in t_key or t_key in txt.lower()) and len(txt) < 80:
                        matched_cid = cid
                        break
                if matched_cid:
                    _flush()
                    active_chapter_id = matched_cid
                    if active_chapter_id in default_chapters:
                        chapter_idx = default_chapters.index(active_chapter_id)
                    continue

                m = RE_NOTE_LINE_START.match(txt)
                if m:
                    new_num = m.group(1)
                    # If note numbering resets back to 1 without explicit subheading, advance chapter
                    if new_num == "1" and current_marker and int(current_marker) > 1:
                        _flush()
                        if chapter_idx + 1 < len(default_chapters):
                            chapter_idx += 1
                            active_chapter_id = default_chapters[chapter_idx]
                    else:
                        _flush()
                    current_marker = new_num
                    current_lines = [m.group(2)]
                elif current_marker:
                    current_lines.append(txt)

    _flush()
    return notes


def parse_pdf_to_ast(pdf_path: Path, book_title: str = "", author: str = "") -> DocumentAST:
    """Parse a text-layer foreign book PDF into a clean, cross-page-stitched DocumentAST."""
    doc = fitz.open(pdf_path)
    try:
        meta = doc.metadata or {}
        resolved_title = book_title or (meta.get("title") or "").strip() or pdf_path.stem.replace("_", " ").title()
        resolved_author = author or (meta.get("author") or "").strip()

        body_size, base_x0 = _estimate_book_typography(doc)
        chapter_ranges = _detect_chapters_from_toc_or_headings(doc, body_size)

        content_chapter_ids = [cid for cid, _, _, _ in chapter_ranges if cid not in ("frontmatter", "contents", "notes")]
        title_to_cid = {
            re.sub(r"^\d+\.\s*", "", title).lower(): cid
            for cid, title, _, _ in chapter_ranges
            if cid not in ("frontmatter", "contents", "notes")
        }

        chapters: list[ChapterAST] = []
        original_notes: dict[str, OriginalEndnote] = {}

        for order_idx, (cid, ch_title, sp, ep) in enumerate(chapter_ranges):
            if cid == "notes":
                original_notes.update(
                    _parse_endnotes_chapter(doc, sp, ep, title_to_cid, content_chapter_ids)
                )
                continue
            if cid == "contents":
                # Skip raw Table of Contents page noise; HTML reader builds an interactive live TOC!
                continue

            visual_blocks: list[RawVisualBlock] = []
            for p_num in range(sp, ep + 1):
                page = doc[p_num - 1]
                p_height = float(page.rect.height)
                if not page.get_text("text").strip():
                    continue

                d = page.get_text("dict")
                for b in d.get("blocks", []):
                    if b.get("type") != 0:
                        continue
                    lines_out: list[str] = []
                    line_sizes: list[float] = []
                    line_x0s: list[float] = []
                    bold_votes = 0
                    italic_votes = 0

                    for line in b.get("lines", []):
                        lx0, ly0, _, ly1 = (float(v) for v in line["bbox"])
                        raw_plain = "".join(s.get("text", "") for s in line.get("spans", [])).strip()
                        if not raw_plain or is_running_folio_line(raw_plain, ly0, ly1, p_height):
                            continue
                        # Ignore tiny marginal scanner/OCR speckle noise (<3 non-word chars at extreme page edges)
                        if len(raw_plain) <= 3 and not any(c.isalnum() for c in raw_plain):
                            continue

                        md_line, l_size, l_bold, l_italic = _format_line_spans(line.get("spans", []), body_size, cid)
                        if not md_line:
                            continue
                        lines_out.append(md_line)
                        line_sizes.append(l_size)
                        line_x0s.append(lx0)
                        if l_bold:
                            bold_votes += 1
                        if l_italic:
                            italic_votes += 1

                    if not lines_out:
                        continue

                    joined_raw = "\n".join(lines_out)
                    # Determine second-line/body x0 of the block (first-line indent has larger x0 only on line 0!)
                    representative_x0 = (
                        statistics.median(line_x0s[1:]) if len(line_x0s) >= 2 else line_x0s[0]
                    )
                    med_size = statistics.median(line_sizes) if line_sizes else body_size

                    visual_blocks.append(
                        RawVisualBlock(
                            page_num=p_num,
                            x0=representative_x0,
                            y0=float(b["bbox"][1]),
                            x1=float(b["bbox"][2]),
                            y1=float(b["bbox"][3]),
                            font_size=med_size,
                            is_bold=bold_votes > len(lines_out) / 2,
                            is_italic_dominant=italic_votes > len(lines_out) * 0.65,
                            text=joined_raw,
                        )
                    )

            # Classify and stitch blocks across pages
            ast_blocks: list[ASTBlock] = []
            block_seq = 1

            for vb in visual_blocks:
                cleaned = dehyphenate_linebreaks(vb.text)
                cleaned, note_refs = recover_ocr_superscript_markers(cleaned, cid)
                plain_no_md = re.sub(r"[*_]", "", cleaned).strip()
                if not plain_no_md:
                    continue

                # Skip duplicate chapter title banner at start of chapter
                if (
                    vb.page_num == sp
                    and len(ast_blocks) == 0
                    and (
                        plain_no_md.lower() == ch_title.lower()
                        or RE_CHAPTER_NUM_ONLY.match(plain_no_md)
                    )
                ):
                    continue

                # Classify block type
                is_all_caps_heading = (
                    plain_no_md.isupper()
                    and 4 <= len(plain_no_md) <= 110
                    and not plain_no_md.endswith(".")
                )
                is_bold_heading = (
                    (vb.is_bold or vb.font_size >= body_size * 1.14)
                    and len(plain_no_md) <= 120
                    and not plain_no_md.endswith((".", "?", "!"))
                )
                is_indented_quote = (vb.x0 >= base_x0 + 11.0) and len(plain_no_md) > 40
                is_epigraph = (
                    len(ast_blocks) <= 3
                    and (vb.is_italic_dominant or "—" in plain_no_md or plain_no_md.startswith("-"))
                    and vb.x0 >= base_x0 + 8.0
                    and len(plain_no_md) < 360
                )
                is_list_item = bool(re.match(r"^(?:\d{1,2}[.)]|[•\-–])\s+", plain_no_md))

                if is_all_caps_heading or is_bold_heading:
                    btype = BlockType.SECTION_HEADING
                    cleaned = plain_no_md.title() if is_all_caps_heading else plain_no_md
                elif is_epigraph:
                    btype = BlockType.EPIGRAPH
                elif is_indented_quote:
                    btype = BlockType.BLOCKQUOTE
                elif is_list_item:
                    btype = BlockType.LIST_ITEM
                else:
                    btype = BlockType.PARAGRAPH

                # Check cross-page stitching with previous block
                if ast_blocks and ast_blocks[-1].pages[-1] == vb.page_num - 1:
                    prev_blk = ast_blocks[-1]
                    if should_stitch_across_page(prev_blk.en_raw, prev_blk.type.value, cleaned, btype.value):
                        stitched_txt = stitch_two_texts(prev_blk.en_raw, cleaned)
                        stitched_txt, merged_refs = recover_ocr_superscript_markers(stitched_txt, cid)
                        prev_blk.en_raw = stitched_txt
                        if vb.page_num not in prev_blk.pages:
                            prev_blk.pages.append(vb.page_num)
                        prev_blk.orig_note_refs = merged_refs
                        continue

                ast_blocks.append(
                    ASTBlock(
                        id=f"{cid}_p{block_seq:03d}",
                        chapter_id=cid,
                        type=btype,
                        pages=[vb.page_num],
                        en_raw=cleaned,
                        orig_note_refs=note_refs,
                    )
                )
                block_seq += 1

            if ast_blocks:
                chapters.append(
                    ChapterAST(
                        chapter_id=cid,
                        title=ch_title,
                        order=order_idx,
                        start_page=sp,
                        end_page=ep,
                        blocks=ast_blocks,
                    )
                )

        return DocumentAST(
            book_title=resolved_title,
            author=resolved_author,
            total_pages=len(doc),
            chapters=chapters,
            original_notes=original_notes,
        )
    finally:
        doc.close()
