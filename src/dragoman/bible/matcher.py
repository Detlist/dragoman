"""Two-tier philosophical glossary matcher with diacritic normalization, English stemming, and trigger aliases."""

from __future__ import annotations

import re
import unicodedata

from dragoman.models import GlossaryEntry


def strip_diacritics(text: str) -> str:
    """Normalize accented Latin characters (e.g., 'Orléan' -> 'Orlean', 'à l’anglaise' -> 'a l'anglaise')."""
    nfkd = unicodedata.normalize("NFKD", text)
    ascii_ish = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return ascii_ish.replace("’", "'").replace("‘", "'")


def simple_stem(word: str) -> str:
    """Lightweight deterministic stemmer tuned for philosophical/academic English morphology."""
    w = word.lower()
    if len(w) <= 4:
        return w
    # Stripderivational & inflectional suffixes to bare root (e.g., subjectivation / subjectivized -> subjectiv)
    for suf in (
        "isations",
        "izations",
        "isation",
        "ization",
        "ising",
        "izing",
        "ised",
        "ized",
        "ations",
        "ation",
        "ating",
        "ated",
        "ators",
        "ator",
        "ities",
        "ity",
        "ments",
        "ment",
        "nesses",
        "ness",
        "ingly",
        "edly",
    ):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]

    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            base = w[: -len(suf)]
            if base.endswith("i") and suf in ("es", "ed"):
                return base[:-1] + "y"
            return base
    return w


def _tokenize_stems(text: str) -> set[str]:
    norm = strip_diacritics(text).lower()
    tokens = re.findall(r"[a-z0-9]+", norm)
    stems = set(tokens)
    for t in tokens:
        stems.add(simple_stem(t))
    return stems


class GlossaryMatcher:
    """Separates Tier-1 static cached core concepts from Tier-2 dynamically scanned deep cards."""

    def __init__(self, entries: list[GlossaryEntry], max_core_entries: int = 120) -> None:
        self.entries = list(entries)
        self.max_core_entries = max_core_entries

        # Precompute normalized phrases and stem signatures for fast per-block scanning
        self._compiled: list[tuple[GlossaryEntry, list[str], list[set[str]]]] = []
        for entry in self.entries:
            candidates = [entry.source, *entry.aliases]
            norm_phrases: list[str] = []
            stem_sets: list[set[str]] = []
            for cand in candidates:
                c = strip_diacritics(cand).lower().strip()
                if not c:
                    continue
                norm_phrases.append(c)
                words = re.findall(r"[a-z0-9]+", c)
                if words:
                    stem_sets.append({simple_stem(w) for w in words if len(w) >= 3} or set(words))
            self._compiled.append((entry, norm_phrases, stem_sets))

    def get_core_entries(self) -> list[GlossaryEntry]:
        """Return Tier-1 core philosophical concepts pinned in the static System Prompt (for Prefix Caching)."""
        cores = [e for e in self.entries if e.core]
        if not cores:
            # If user didn't explicitly tag core=True, promote top concepts/works up to budget
            cores = [e for e in self.entries if e.kind in ("concept", "work")]
        return cores[: self.max_core_entries]

    def format_core_index_for_system_prompt(self) -> str:
        """Compact, byte-stable table of core concepts placed in the cached system prompt."""
        cores = self.get_core_entries()
        if not cores:
            return "（暂无预设核心词表）"
        lines: list[str] = []
        for e in sorted(cores, key=lambda x: x.source.lower()):
            note = f" — {e.disambiguation}" if e.disambiguation else ""
            lines.append(f"- {e.source} => {e.target} [{e.kind}]{note}")
        return "\n".join(lines)

    def match_text(self, text: str) -> list[GlossaryEntry]:
        """Scan source text with diacritic normalization + inflection stemming + alias triggers."""
        if not text or not self._compiled:
            return []
        norm_text = strip_diacritics(text).lower()
        text_stems = _tokenize_stems(text)

        matched: list[GlossaryEntry] = []
        for entry, phrases, stem_sets in self._compiled:
            hit = False
            for ph in phrases:
                if ph in norm_text:
                    hit = True
                    break
            if not hit:
                for req_stems in stem_sets:
                    if req_stems and req_stems.issubset(text_stems):
                        hit = True
                        break
            if hit:
                matched.append(entry)
        return matched
