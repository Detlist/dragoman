"""PDF-to-DocumentAST parser with line-level baseline coalescing, gutter noise filtering, and cross-page stitching."""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf as fitz  # PyMuPDF

from dragoman.models import ASTBlock, BlockType, ChapterAST, DocumentAST, OriginalEndnote
from dragoman.parser.text_cleaner import (
    RE_TERMINAL_PUNCT,
    dehyphenate_linebreaks,
    is_running_folio_line,
    normalize_unicode_and_ligatures,
    recover_ocr_superscript_markers,
    should_stitch_across_page,
    stitch_two_texts,
)


@dataclass
class PageLine:
    x0: float
    y0: float
    x1: float
    y1: float
    font_size: float
    is_bold: bool
    is_italic: bool
    md_text: str
    plain_text: str


@dataclass
class RawVisualBlock:
    page_num: int
    x0: float
    body_x0: float
    y0: float
    x1: float
    y1: float
    font_size: float
    page_body_size: float
    is_bold: bool
    is_italic_dominant: bool
    line_count: int
    text: str


RE_NOTE_LINE_START = re.compile(r"^\s*(\d{1,3})[.)\s]+(.+)$")
RE_CHAPTER_NUM_ONLY = re.compile(r"^\s*(?:chapter\s+)?(\d{1,2}|[IVXLC]{1,6})\s*$", re.IGNORECASE)
RE_LIST_START = re.compile(r"^(?:\d{1,2}[.)]|[•–])\s+[A-Z“\"'(\[]")


def _is_scanner_gutter_noise(
    plain: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    p_width: float,
    p_height: float,
    font_size: float,
    body_size: float,
) -> bool:
    """Filter out binding-gutter shadows and edge OCR speckle noise common in scanned books."""
    s = plain.strip()
    if not s:
        return True
    # Extreme left/right scanner edges outside text column
    if x1 < p_width * 0.125 or x0 > p_width * 0.89:
        return True
    # Giant fake font sizes produced by vertical black scan borders
    if font_size > body_size * 2.7:
        return True
    alnum = sum(1 for c in s if c.isalnum())
    if alnum == 0:
        return True
    # Top/bottom extreme edge 1-3 char OCR specks (e.g. 'po', 'a', 'i', 'r')
    if (y0 < p_height * 0.068 or y1 > p_height * 0.91) and alnum <= 3 and not s.isdigit():
        return True
    # Garbage symbol ratio check (e.g., "I· (····" or "11 | ! i")
    non_ws = sum(1 for c in s if not c.isspace())
    if non_ws >= 3 and (alnum / non_ws) < 0.35:
        return True
    # Margin vertical bar artifacts made solely of I, l, 1, i, |, !, ', .
    if len(s) <= 12 and all(c in "Il1i|!.,'’:;-\" " for c in s) and not s.strip().isdigit():
        return True
    return False


def _format_line_spans(spans: list[dict], body_size: float, chapter_id: str) -> tuple[str, str, float, bool, bool]:
    """Convert PyMuPDF line spans into Markdown (*italic*, **bold**, [^note]) plus plain text & stats."""
    parts: list[str] = []
    plain_parts: list[str] = []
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

        stripped = raw_txt.strip()
        if not stripped:
            parts.append(" ")
            plain_parts.append(" ")
            continue

        # Ignore sub-4pt OCR dust dots
        if size < 4.0 and not stripped.isalnum():
            continue

        is_super = bool(flags & 1) or (
            size < body_size * 0.76 and stripped.isdigit() and len(stripped) <= 2
        )
        is_italic = bool(flags & 2) or ("italic" in font_name) or ("oblique" in font_name)
        is_bold = bool(flags & 16) or ("bold" in font_name)

        plain_parts.append(raw_txt)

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

        # Avoid wrapping single words in bold if OCR randomly hallucinated bold on 1 word;
        # keep italics faithfully as philosophy books rely heavily on 1-2 word italic terms!
        if is_bold and is_italic and n >= 3:
            formatted = f"***{stripped}***"
        elif is_bold and n >= 4:
            formatted = f"**{stripped}**"
        elif is_italic:
            formatted = f"*{stripped}*"
        else:
            formatted = stripped

        parts.append(f"{lead_ws}{formatted}{trail_ws}")

    joined = "".join(parts)
    joined = re.sub(r"\*(\s+)\*", r"\1", joined)
    joined = re.sub(r"\*\*(\s+)\*\*", r"\1", joined)
    plain = re.sub(r"\s+", " ", "".join(plain_parts)).strip()

    avg_size = statistics.median(sizes) if sizes else body_size
    bold_dom = total_chars > 0 and (bold_chars / total_chars) > 0.65
    italic_dom = total_chars > 0 and (italic_chars / total_chars) > 0.70
    return joined.strip(), plain, avg_size, bold_dom, italic_dom


def _extract_clean_page_lines(
    page: fitz.Page, global_body_size: float, chapter_id: str
) -> list[PageLine]:
    """Extract all valid horizontal text lines on a page, coalescing split segments on the same baseline."""
    p_width = float(page.rect.width)
    p_height = float(page.rect.height)
    d = page.get_text("dict")
    raw_lines: list[PageLine] = []

    for b in d.get("blocks", []):
        if b.get("type") != 0:
            continue
        for line in b.get("lines", []):
            lx0, ly0, lx1, ly1 = (float(v) for v in line["bbox"])
            md_txt, plain_txt, l_sz, l_bold, l_italic = _format_line_spans(
                line.get("spans", []), global_body_size, chapter_id
            )
            if not plain_txt:
                continue
            if is_running_folio_line(plain_txt, ly0, ly1, p_height):
                continue
            if _is_scanner_gutter_noise(plain_txt, lx0, ly0, lx1, ly1, p_width, p_height, l_sz, global_body_size):
                continue
            raw_lines.append(
                PageLine(
                    x0=lx0,
                    y0=ly0,
                    x1=lx1,
                    y1=ly1,
                    font_size=l_sz,
                    is_bold=l_bold,
                    is_italic=l_italic,
                    md_text=md_txt,
                    plain_text=plain_txt,
                )
            )

    if not raw_lines:
        return []

    # Cluster fragments into horizontal visual rows by vertical center (tolerance ~6.0pt < half line-height),
    # then sort fragments strictly left-to-right by x0 within each row!
    raw_lines.sort(key=lambda ln: 0.5 * (ln.y0 + ln.y1))
    row_clusters: list[list[PageLine]] = [[raw_lines[0]]]
    for ln in raw_lines[1:]:
        cur_row = row_clusters[-1]
        row_ymid = sum(0.5 * (x.y0 + x.y1) for x in cur_row) / len(cur_row)
        ln_ymid = 0.5 * (ln.y0 + ln.y1)
        if abs(ln_ymid - row_ymid) <= 6.0:
            cur_row.append(ln)
        else:
            row_clusters.append([ln])

    coalesced: list[PageLine] = []
    for row in row_clusters:
        if len(row) == 1:
            coalesced.append(row[0])
            continue
        row.sort(key=lambda x: x.x0)
        acc = row[0]
        for seg in row[1:]:
            gap = seg.x0 - acc.x1
            no_space = (gap <= 1.8) or (seg.plain_text[:1] in ".,;:?!)]”'") or acc.plain_text.endswith(("“", "(", "["))
            sep = "" if no_space else " "
            acc_md = f"{acc.md_text}{sep}{seg.md_text}"
            acc_md = re.sub(r"\*(\s*)\*", r"\1", acc_md)
            acc_md = re.sub(r"\*\*(\s*)\*\*", r"\1", acc_md)
            acc = PageLine(
                x0=min(acc.x0, seg.x0),
                y0=min(acc.y0, seg.y0),
                x1=max(acc.x1, seg.x1),
                y1=max(acc.y1, seg.y1),
                font_size=statistics.median([acc.font_size, seg.font_size]),
                is_bold=acc.is_bold and seg.is_bold,
                is_italic=acc.is_italic and seg.is_italic,
                md_text=acc_md,
                plain_text=f"{acc.plain_text}{sep}{seg.plain_text}",
            )
        coalesced.append(acc)

    return coalesced


def _group_page_lines_into_blocks(
    lines: list[PageLine], page_num: int, global_body_size: float, global_base_x0: float
) -> list[RawVisualBlock]:
    """Reconstruct true typographic paragraphs, headings, and blockquotes from sorted page lines."""
    if not lines:
        return []

    long_lines = [ln for ln in lines if len(ln.plain_text) >= 35]
    if len(long_lines) >= 3:
        sorted_x0s = sorted(ln.x0 for ln in long_lines)
        page_x0 = sorted_x0s[int(len(sorted_x0s) * 0.18)]
        sorted_x1s = sorted(ln.x1 for ln in long_lines)
        page_x1 = sorted_x1s[int(len(sorted_x1s) * 0.82)]
        page_body_sz = statistics.median(ln.font_size for ln in long_lines)
    else:
        page_x0 = global_base_x0
        page_x1 = page_x0 + 215.0
        page_body_sz = global_body_size

    # Estimate typical baseline-to-baseline vertical step
    steps = [
        lines[i].y0 - lines[i - 1].y0
        for i in range(1, len(lines))
        if 8.0 <= (lines[i].y0 - lines[i - 1].y0) <= 22.0
    ]
    normal_step = statistics.median(steps) if steps else 13.7

    groups: list[list[PageLine]] = []
    cur: list[PageLine] = []

    def _is_heading_line(ln: PageLine, idx: int) -> bool:
        p = ln.plain_text.strip()
        if p.isupper() and 3 <= len(p) <= 95 and not p.endswith("."):
            return True
        if (ln.is_bold or ln.font_size >= page_body_sz * 1.14) and len(p) <= 95 and not p.endswith((".", "?", "!")):
            return True
        # Subheading isolated by vertical space above and below (like "The Creditor-Debtor Relationship as the Basis of / Social Relations")
        gap_before = (ln.y0 - lines[idx - 1].y0) if idx > 0 else 99.0
        gap_after = (lines[idx + 1].y0 - ln.y0) if idx + 1 < len(lines) else 99.0
        if (
            gap_before > normal_step * 1.45
            and gap_after > normal_step * 1.45
            and len(p) < 75
            and not p.endswith((".", ";", ","))
            and p[0].isupper()
        ):
            return True
        return False

    def _is_blockquote_line(ln: PageLine, idx: int) -> bool:
        indented = ln.x0 >= page_x0 + 8.5
        smaller = ln.font_size <= page_body_sz * 0.91
        if smaller and indented:
            return True
        if not indented:
            return False
        # Distinguish sustained blockquote from a normal paragraph's 1-line first-line indent!
        next_indented = (idx + 1 < len(lines)) and (lines[idx + 1].x0 >= page_x0 + 8.5)
        prev_indented = (idx > 0) and (lines[idx - 1].x0 >= page_x0 + 8.5) and (ln.y0 - lines[idx - 1].y0 <= normal_step * 1.35)
        return next_indented or prev_indented

    prev_kind = ""
    for i, ln in enumerate(lines):
        if _is_heading_line(ln, i):
            kind = "heading"
        elif _is_blockquote_line(ln, i):
            kind = "blockquote"
        else:
            kind = "body"

        if not cur:
            cur = [ln]
            prev_kind = kind
            continue

        prev_ln = cur[-1]
        y_step = ln.y0 - prev_ln.y0

        # Decide whether `ln` starts a brand-new block
        start_new = False
        if kind != prev_kind:
            start_new = True
        elif y_step > normal_step * 1.48:
            # Explicit vertical blank gap (e.g. epigraph gap, section break, multi-paragraph quote break)
            start_new = True
        elif kind == "body":
            has_first_line_indent = (page_x0 + 7.5) <= ln.x0 <= (page_x0 + 26.0)
            prev_short = prev_ln.x1 < (page_x1 - 16.0)
            prev_ended_sentence = bool(RE_TERMINAL_PUNCT.search(prev_ln.plain_text))
            is_list = bool(RE_LIST_START.match(ln.plain_text))
            if is_list or (has_first_line_indent and (prev_ended_sentence or prev_short)):
                start_new = True
        elif kind == "blockquote":
            # Inside multi-paragraph blockquotes, detect sub-paragraph indent relative to quote margin
            quote_base_x0 = min(x.x0 for x in cur)
            if ln.x0 >= quote_base_x0 + 8.0 and bool(RE_TERMINAL_PUNCT.search(prev_ln.plain_text)):
                start_new = True

        if start_new:
            groups.append(cur)
            cur = [ln]
            prev_kind = kind
        else:
            cur.append(ln)

    if cur:
        groups.append(cur)

    out_blocks: list[RawVisualBlock] = []
    for grp in groups:
        body_x0 = statistics.median(x.x0 for x in grp[1:]) if len(grp) >= 2 else grp[0].x0
        med_sz = statistics.median(x.font_size for x in grp)
        bold_v = sum(1 for x in grp if x.is_bold) > len(grp) / 2
        ital_v = sum(1 for x in grp if x.is_italic) > len(grp) * 0.65
        out_blocks.append(
            RawVisualBlock(
                page_num=page_num,
                x0=body_x0,
                body_x0=page_x0,
                y0=grp[0].y0,
                x1=max(x.x1 for x in grp),
                y1=grp[-1].y1,
                font_size=med_sz,
                page_body_size=page_body_sz,
                is_bold=bold_v,
                is_italic_dominant=ital_v,
                line_count=len(grp),
                text="\n".join(x.md_text for x in grp),
            )
        )
    return out_blocks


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
                            sizes.append(float(sp.get("size", 10.0)))

    body_size = statistics.median(sizes) if sizes else 10.0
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

    chapter_starts: list[tuple[int, str]] = []
    for p_idx in range(total_pages):
        page = doc[p_idx]
        p_num = p_idx + 1
        p_height = float(page.rect.height)
        lines = _extract_clean_page_lines(page, body_size, "tmp")
        if not lines:
            continue

        first_ln = lines[0]
        clean_first = first_ln.plain_text.strip()

        # Case A: Standard named chapters near top of page
        if first_ln.y0 < p_height * 0.35 and clean_first.lower() in (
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

        # Case B: Standalone chapter number followed by ALL-CAPS or large chapter title lines
        if first_ln.y0 < p_height * 0.30 and RE_CHAPTER_NUM_ONLY.match(clean_first) and len(lines) >= 2:
            title_parts = [clean_first + "."]
            for nxt in lines[1:5]:
                if nxt.y0 < p_height * 0.36 and (nxt.plain_text.isupper() or nxt.font_size >= body_size * 1.1) and len(nxt.plain_text) < 70:
                    title_parts.append(nxt.plain_text.title() if nxt.plain_text.isupper() else nxt.plain_text)
                else:
                    break
            if len(title_parts) > 1:
                chapter_starts.append((p_num, " ".join(title_parts)))
                continue

        # Case C: Unnumbered ALL-CAPS chapter opening after a blank page (e.g., Chapter 1 on PDF page 12!)
        if (
            p_idx >= 2
            and p_height * 0.08 <= first_ln.y0 <= p_height * 0.28
            and clean_first.isupper()
            and 6 <= len(clean_first) <= 60
        ):
            prev_lines = _extract_clean_page_lines(doc[p_idx - 1], body_size, "tmp")
            if not prev_lines:
                title_parts = [clean_first.title()]
                for nxt in lines[1:4]:
                    if nxt.y0 - first_ln.y0 < 55 and nxt.plain_text.isupper() and len(nxt.plain_text) < 60:
                        title_parts.append(nxt.plain_text.title())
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
    body_size: float,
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
        lines = _extract_clean_page_lines(doc[p_num - 1], body_size, "notes")
        for ln in lines:
            txt = ln.plain_text
            if txt.lower() in ("notes", "endnotes"):
                continue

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
                    _parse_endnotes_chapter(doc, sp, ep, body_size, title_to_cid, content_chapter_ids)
                )
                continue
            if cid in ("contents", "frontmatter"):
                # Keep copyright/title page out of main philosophical translation loop unless no other chapters exist
                if cid == "contents" or len(content_chapter_ids) >= 1:
                    continue

            visual_blocks: list[RawVisualBlock] = []
            for p_num in range(sp, ep + 1):
                p_lines = _extract_clean_page_lines(doc[p_num - 1], body_size, cid)
                if not p_lines:
                    continue
                visual_blocks.extend(_group_page_lines_into_blocks(p_lines, p_num, body_size, base_x0))

            ast_blocks: list[ASTBlock] = []
            block_seq = 1
            norm_ch_title = re.sub(r"^\d+\.\s*", "", ch_title).lower()

            for vb in visual_blocks:
                cleaned = dehyphenate_linebreaks(vb.text)
                cleaned, note_refs = recover_ocr_superscript_markers(cleaned, cid)
                plain_no_md = re.sub(r"[*_]", "", cleaned).strip()
                if not plain_no_md:
                    continue

                # Skip duplicate chapter title lines on opening page of chapter
                if vb.page_num == sp and len(ast_blocks) == 0:
                    if (
                        plain_no_md.lower() in norm_ch_title
                        or norm_ch_title in plain_no_md.lower()
                        or RE_CHAPTER_NUM_ONLY.match(plain_no_md)
                    ):
                        continue

                is_all_caps_heading = (
                    plain_no_md.isupper()
                    and 3 <= len(plain_no_md) <= 115
                    and not plain_no_md.endswith(".")
                )
                is_sub_heading = (
                    (vb.is_bold or vb.font_size >= vb.page_body_size * 1.13)
                    and vb.line_count <= 3
                    and len(plain_no_md) <= 115
                    and not plain_no_md.endswith((".", "?", "!"))
                )
                is_indented_quote = (
                    (vb.x0 >= vb.body_x0 + 8.5 and vb.line_count >= 2)
                    or (vb.x0 >= vb.body_x0 + 8.5 and vb.font_size <= vb.page_body_size * 0.91)
                )
                is_epigraph = (
                    len(ast_blocks) <= 3
                    and (vb.is_italic_dominant or "—" in plain_no_md or " -" in plain_no_md)
                    and vb.x0 >= vb.body_x0 + 7.5
                    and len(plain_no_md) < 380
                )
                is_list_item = bool(RE_LIST_START.match(plain_no_md))

                if is_all_caps_heading or is_sub_heading:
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

                # Cross-page stitching across consecutive non-blank pages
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
