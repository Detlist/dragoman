"""PDF text cleaning, de-hyphenation, OCR superscript recovery, and cross-page paragraph stitching."""

from __future__ import annotations

import re

# Productive prefixes that generally retain their hyphen in English prose
KEEP_HYPHEN_PREFIXES = {
    "self",
    "non",
    "anti",
    "neo",
    "post",
    "pre",
    "pro",
    "co",
    "ex",
    "quasi",
    "semi",
    "pseudo",
    "ultra",
    "meta",
    "inter",
    "intra",
    "cross",
    "multi",
    "socio",
    "ethico",
    "politico",
    "technico",
    "macro",
    "micro",
    "well",
    "ill",
    "so",
    "all",
    "full",
    "part",
    "short",
    "long",
    "high",
    "low",
    "first",
    "second",
    "third",
    "one",
    "two",
    "three",
    "18th",
    "19th",
    "20th",
    "21st",
    "creditor",
    "debtor",
    "capital",
    "labor",
    "debt",
    "state",
    "welfare",
    "wage",
    "dot",
}

LIGATURE_MAP = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\u200b": "",  # zero-width space
    }
)

# Running header / footer folio patterns:
# Handles spaced OCR digits ("1 1 6 / The Making...") and OCR '1'-for-'/' ("761 The Making...", "...Life 1 1 7")
RE_FOLIO_SLASH = re.compile(
    r"^\s*(?:(?:\d\s*){1,4}[/|I1]\s+[A-Za-z].{2,75}|.{4,75}\s+[/|I1]\s*(?:\d\s*){1,4})\s*$"
)
RE_BARE_PAGE_NUM = re.compile(r"^\s*(?:\d\s*){1,4}\s*$")

# Line-end hyphenation (including Unicode soft-hyphen '\u00ad' and embedded-OCR replacement glyph '\ufffd')
RE_LINE_HYPHEN = re.compile(r"([A-Za-zÀ-ÿ]{2,})[-‐‑\u00ad\ufffd]\s*\n\s*([A-Za-zÀ-ÿ]{2,})")

# Embedded-OCR mangled post-punctuation superscript note numbers:
# e.g., "UNEDIC,l " -> "UNEDIC,[^1] ", "revenue.2 " -> "revenue.[^2] ", 'scale,"Il ' -> 'scale,"[^11] '
RE_POST_PUNCT_OCR_NOTE = re.compile(
    r"([.,;!?][”\"'’\)]?)(!O|Il|I\d|\d{1,2})(?=\s+[A-Z“\"'(\[]|\s*$)"
)

# Terminal punctuation indicating a paragraph plausibly ended at a page boundary
RE_TERMINAL_PUNCT = re.compile(r"[.?!:…][”\"'’\)\]]*(?:\[\^[A-Za-z0-9_]+\])?\s*$")


def normalize_unicode_and_ligatures(text: str) -> str:
    """Replace typographic ligatures, strip control characters, and normalize erratic dashes."""
    text = text.translate(LIGATURE_MAP)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)
    # Replace em-dash artifacts like "---" or "--" with clean em-dash "—"
    text = re.sub(r"(?<!-)-{2,3}(?!-)", "—", text)
    return text


def dehyphenate_linebreaks(text: str) -> str:
    """Join words split across line breaks while preserving genuine hyphenated compounds."""

    def _replacer(match: re.Match[str]) -> str:
        left, right = match.group(1), match.group(2)
        left_clean = left.lower()
        # Suspended hyphen constructions like "long- and short-term"
        if right.lower() in ("and", "or"):
            return f"{left}- {right}"
        # Preserve hyphen if right part is capitalized (e.g., Anti-Oedipus) or prefix is productive
        if right[0].isupper() or left_clean in KEEP_HYPHEN_PREFIXES:
            return f"{left}-{right}"
        return f"{left}{right}"

    # Apply twice to handle consecutive hyphenated lines
    text = RE_LINE_HYPHEN.sub(_replacer, text)
    text = RE_LINE_HYPHEN.sub(_replacer, text)
    # Remove any remaining mid-line soft hyphens
    text = text.replace("\u00ad", "")
    # Collapse remaining single line breaks within a paragraph into spaces
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def recover_ocr_superscript_markers(text: str, chapter_id: str) -> tuple[str, list[str]]:
    """Recover post-punctuation superscript note numbers mangled by old embedded OCR layers."""
    found_ids: list[str] = []

    def _decode_ocr_digits(token: str) -> str:
        if token == "!O":
            return "10"
        if token == "Il":
            return "11"
        if token.startswith("I") and len(token) == 2 and token[1].isdigit():
            return "1" + token[1]
        if token == "l":
            return "1"
        return token

    def _sub(match: re.Match[str]) -> str:
        punct, raw_num = match.group(1), match.group(2)
        num = _decode_ocr_digits(raw_num)
        if not num.isdigit():
            return match.group(0)
        note_id = f"{chapter_id}_n{num}"
        if note_id not in found_ids:
            found_ids.append(note_id)
        return f"{punct}[^{note_id}]"

    # Catch word-attached OCR "!O" for superscript 10 (e.g. "financing!O than")
    def _sub_word_10(m: re.Match[str]) -> str:
        nid = f"{chapter_id}_n10"
        if nid not in found_ids:
            found_ids.append(nid)
        return f"{m.group(1)}[^{nid}]"

    text = re.sub(r"([A-Za-z])!O(?=\s|[.,;)\]])", _sub_word_10, text)

    # Also catch comma + lowercase 'l' specifically (e.g. "UNEDIC,l which")
    def _sub_comma_1(m: re.Match[str]) -> str:
        nid = f"{chapter_id}_n1"
        if nid not in found_ids:
            found_ids.append(nid)
        return f"{m.group(1)}[^{nid}]"

    text = re.sub(r"(,[”\"'’]?)(l)(?=\s+[a-z])", _sub_comma_1, text)
    text = RE_POST_PUNCT_OCR_NOTE.sub(_sub, text)

    # Also collect any already-formatted [^note_id] markers from span-level superscript detection
    all_refs = list(dict.fromkeys(re.findall(r"\[\^([A-Za-z0-9_]+)\]", text)))
    return text, all_refs


def is_running_folio_line(line: str, y0: float, y1: float, page_height: float) -> bool:
    """Determine if a line in the top/bottom margin band is a running header or footer."""
    stripped = line.strip()
    if not stripped:
        return True
    in_top_band = y0 < page_height * 0.09
    in_bottom_band = y1 > page_height * 0.88
    if not (in_top_band or in_bottom_band):
        return False
    if RE_FOLIO_SLASH.match(stripped):
        return True
    # Bare page numbers sit in the bottom footer band or extreme top edge (< 6% height)
    if RE_BARE_PAGE_NUM.match(stripped) and (in_bottom_band or y0 < page_height * 0.06):
        return True
    return False


def should_stitch_across_page(prev_text: str, prev_type: str, next_text: str, next_type: str) -> bool:
    """Return True if two blocks straddling a page break are two halves of one continuous paragraph."""
    if prev_type != next_type:
        return False
    if prev_type not in ("paragraph", "blockquote"):
        return False
    prev_s = prev_text.rstrip()
    next_s = next_text.lstrip()
    if not prev_s or not next_s:
        return False

    # If previous block ends with a hyphen, definitely stitch
    if prev_s.endswith(("-", "‐", "\ufffd")):
        return True

    # If previous block ALREADY has terminal sentence punctuation, only stitch if next clearly starts lowercase
    has_terminal = bool(RE_TERMINAL_PUNCT.search(prev_s))
    first_alpha_match = re.search(r"[A-Za-zÀ-ÿ]", next_s)
    starts_lower = bool(first_alpha_match and first_alpha_match.group(0).islower() and first_alpha_match.start() < 4)

    if not has_terminal:
        return True
    if starts_lower:
        return True
    return False


def stitch_two_texts(prev_text: str, next_text: str) -> str:
    """Merge two half-paragraphs across a page boundary, resolving split words if hyphenated."""
    prev_s = prev_text.rstrip()
    next_s = next_text.lstrip()
    if prev_s.endswith(("-", "‐", "\ufffd")):
        joined = prev_s[:-1] + "-\n" + next_s
        return dehyphenate_linebreaks(joined)
    return f"{prev_s} {next_s}"
