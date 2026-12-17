"""End-to-end offline test suite covering PDF AST extraction, cross-page stitching, two-tier glossary, incremental translation, and HTML reader output."""

from __future__ import annotations

from pathlib import Path
from typing import TypeVar

import pymupdf as fitz
import pytest
from pydantic import BaseModel

from dragoman.bible.matcher import GlossaryMatcher
from dragoman.config import DragomanConfig
from dragoman.models import (
    BlockType,
    BookBible,
    ChunkTranslationResponse,
    GlossaryEntry,
    NoteCategory,
    ProposedTermOutput,
    SourceFix,
    TranslatedBlockOutput,
    TranslationStatus,
    TranslatorNote,
)
from dragoman.parser.pdf_extractor import parse_pdf_to_ast
from dragoman.parser.text_cleaner import dehyphenate_linebreaks, recover_ocr_superscript_markers
from dragoman.providers.base import LLMProvider, UsageMetrics
from dragoman.renderer import build_interactive_html_reader, export_markdown_editions
from dragoman.state import ProjectWorkspace
from dragoman.translator import BookTranslator, EndnotesBatchOutput, estimate_book_cost

T = TypeVar("T", bound=BaseModel)


def _create_sample_philosophy_pdf(pdf_path: Path) -> None:
    """Synthesize a multi-page philosophy PDF mimicking Semiotext(e) layout quirks."""
    doc = fitz.open()

    # Page 1: Foreword with cross-page split sentence & soft hyphen & OCR typo "dot-corn"
    p1 = doc.new_page(width=360, height=560)
    p1.insert_text((50, 85), "Foreword", fontsize=14, fontname="helv")
    p1.insert_text(
        (50, 140),
        "Since the financial crisis following the dot-corn bust,\n"
        "capitalism has intensified mechanisms of exploita-\n"
        "tion and creditor-debtor domination.1 As Nietzsche\n"
        "reminds us, the concept of Schuld (guilt) derives from\n"
        "concrete Schulden (debts), plunging us into the",
        fontsize=11,
        fontname="tiro",
    )
    # Running footer on page 1
    p1.insert_text((250, 530), "Foreword / 7", fontsize=8, fontname="helv")

    # Page 2: Continuation of sentence across page break + indented blockquote + section heading
    p2 = doc.new_page(width=360, height=560)
    p2.insert_text(
        (50, 80),
        "existential condition of the indebted man and\n"
        "machinic subjugation of dividuals.",
        fontsize=11,
        fontname="tiro",
    )
    # Indented blockquote (x0 = 72 vs base_x0 = 50)
    p2.insert_text(
        (72, 165),
        "Credit no longer resolves the value of money into\n"
        "money, but into human flesh and the human heart.",
        fontsize=10,
        fontname="tiro",
    )
    p2.insert_text((50, 250), "MANUFACTURING INFINITE DEBT", fontsize=10.5, fontname="helv")
    p2.insert_text(
        (50, 285),
        "In Anti-Oedipus, subjectivized workers face valorizing\n"
        "capital across the UI( and Europe.",
        fontsize=11,
        fontname="tiro",
    )
    p2.insert_text((50, 530), "8 / The Making of the Indebted Man", fontsize=8, fontname="helv")

    # Page 3: Endnotes page ("Notes")
    p3 = doc.new_page(width=360, height=560)
    p3.insert_text((50, 85), "Notes", fontsize=14, fontname="helv")
    p3.insert_text(
        (50, 140),
        "1. Friedrich Nietzsche, On the Genealogy of Morality, Second Essay, sec. 4.",
        fontsize=9.5,
        fontname="tiro",
    )

    doc.save(pdf_path)
    doc.close()


class FakePhilosophyProvider(LLMProvider):
    """Deterministic fake LLM provider recording calls to test incremental caching & state locks."""

    def __init__(self) -> None:
        self.translate_calls = 0

    async def generate_structured(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.2,
        thinking_budget: int | None = None,
        use_context_cache: bool = False,
    ) -> tuple[T, UsageMetrics]:
        if response_model is EndnotesBatchOutput:
            return (
                EndnotesBatchOutput(notes={"ch01_n1": "弗里德里希·尼采：《论道德的谱系》，第二篇第4节。"}),  # type: ignore[return-value]
                UsageMetrics(input_tokens=100, output_tokens=50, estimated_usd=0.001),
            )

        self.translate_calls += 1
        import json
        import re

        m = re.search(r"<target_blocks_to_translate>\s*(\[.*?\])\s*</target_blocks_to_translate>", user_prompt, re.S)
        assert m is not None
        items = json.loads(m.group(1))

        out_blocks: list[TranslatedBlockOutput] = []
        for it in items:
            en = it["en"]
            fixes: list[SourceFix] = []
            notes: list[TranslatorNote] = []
            zh = f"【中译】{en}"
            if "dot-corn" in en:
                fixes.append(SourceFix(bad="dot-corn", good="dot-com"))
                zh = "互联网泡沫破灭引发金融危机以来，资本主义加剧了剥削机制与债权人—债务人支配关系。[^ch01_n1] 正如尼采所提醒，罪责（Schuld）源自债务（Schulden），将我们推入负债之人的生存处境与分体的机器奴役之中。"
                notes.append(
                    TranslatorNote(
                        category=NoteCategory.PUN,
                        anchor="罪责（Schuld）",
                        source_term="Schuld / Schulden",
                        content="德语 Schuld 兼具“债务/欠款”与“道德罪责/内疚”双重含义，尼采借此揭示道德良知的政治经济学起源。",
                    )
                )
            if "UI(" in en:
                fixes.append(SourceFix(bad="UI(", good="UK"))
                zh = "在《反俄狄浦斯》中，被主体化的劳工在英国与欧洲面对着价值增殖的资本。"

            out_blocks.append(
                TranslatedBlockOutput(
                    id=it["id"],
                    zh=zh,
                    source_fixes=fixes,
                    translator_notes=notes,
                )
            )

        resp = ChunkTranslationResponse(
            blocks=out_blocks,
            proposed_terms=[
                ProposedTermOutput(
                    source="indebted man",
                    target="负债之人",
                    kind="concept",
                    disambiguation="拉扎拉托核心主体形象 homo debitor",
                )
            ],
        )
        return resp, UsageMetrics(input_tokens=600, output_tokens=400, cached_tokens=300, estimated_usd=0.005)  # type: ignore[return-value]


def test_dehyphenation_and_ocr_superscript_recovery() -> None:
    raw = "mechanisms of exploita-\ntion in Anti-\nOedipus and creditor-\ndebtor relations.10"
    cleaned = dehyphenate_linebreaks(raw)
    assert "exploitation" in cleaned
    assert "Anti-Oedipus" in cleaned
    assert "creditor-debtor" in cleaned

    ocr_dirty = 'On October 12, UNEDIC,l published financing!O and scale,"Il Today'
    recovered, refs = recover_ocr_superscript_markers(ocr_dirty, "ch01")
    assert "[^ch01_n1]" in recovered
    assert "[^ch01_n10]" in recovered
    assert "[^ch01_n11]" in recovered
    assert refs == ["ch01_n1", "ch01_n10", "ch01_n11"]


def test_glossary_matcher_stemming_and_diacritics() -> None:
    entries = [
        GlossaryEntry(source="subjectivation", target="主体化", core=True),
        GlossaryEntry(source="dividual", target="分体", core=True),
        GlossaryEntry(source="valorization", target="价值增殖", core=True),
        GlossaryEntry(source="André Orléan", target="安德烈·奥尔良", kind="person"),
        GlossaryEntry(source="Schuld", target="罪责/债务", aliases=["guilt", "Schulden"]),
    ]
    matcher = GlossaryMatcher(entries)
    sample = "Andre Orlean shows how subjectivized dividuals serve financial valorizing and guilt."
    hits = {e.source for e in matcher.match_text(sample)}
    assert hits == {"subjectivation", "dividual", "valorization", "André Orléan", "Schuld"}


@pytest.mark.asyncio
async def test_full_pdf_to_incremental_state_and_html_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf_path = tmp_path / "sample.pdf"
    _create_sample_philosophy_pdf(pdf_path)

    ast = parse_pdf_to_ast(pdf_path, book_title="The Making of the Indebted Man", author="Maurizio Lazzarato")
    assert len(ast.chapters) == 1
    ch = ast.chapters[0]

    # Verify running footers ("Foreword / 7", "8 / The Making...") were stripped and cross-page sentence stitched!
    all_en = "\n".join(b.en_raw for b in ch.blocks)
    assert "Foreword / 7" not in all_en
    assert "8 / The Making" not in all_en
    assert "plunging us into the existential condition of the indebted man" in ch.blocks[0].en_raw
    assert ch.blocks[0].pages == [1, 2]
    assert "[^ch01_n1]" in ch.blocks[0].en_raw

    # Verify indented blockquote and ALL-CAPS section heading classification
    types = [b.type for b in ch.blocks]
    assert BlockType.BLOCKQUOTE in types
    assert BlockType.SECTION_HEADING in types

    # Verify endnote parsed from Notes page
    assert "ch01_n1" in ast.original_notes
    assert "Genealogy of Morality" in ast.original_notes["ch01_n1"].en

    # Set up workspace & pre-seed BookBible
    ws_dir = tmp_path / "workspace"
    ws = ProjectWorkspace(ws_dir)
    cfg = DragomanConfig(book_slug="indebted-man")
    cfg.save(ws.config_path)
    ws.save_ast(ast)
    ws.save_bible(
        BookBible(
            book_title_en=ast.book_title,
            book_title_zh="负债之人的制造",
            author_en=ast.author,
            author_zh="莫里齐奥·拉扎拉托",
            glossary=[
                GlossaryEntry(
                    source="machinic subjugation",
                    target="机器奴役",
                    core=True,
                    disambiguation="区别于社会臣服 (social subjection)",
                ),
                GlossaryEntry(source="dividual", target="分体", core=True),
                GlossaryEntry(source="Schuld", target="罪责", core=True),
            ],
        )
    )

    # Verify offline cost estimator runs cleanly
    est = estimate_book_cost(ws, cfg)
    assert est.total_blocks == len(ch.blocks)
    assert est.model_costs_batch50["gemini-2.5-pro"] >= 0.0

    # Monkeypatch provider factory with FakePhilosophyProvider
    fake_prov = FakePhilosophyProvider()
    monkeypatch.setattr("dragoman.translator.build_provider", lambda _cfg: fake_prov)

    translator = BookTranslator(ws, cfg)
    stats1 = await translator.translate_book()
    assert stats1["chunks_translated"] >= 1
    assert stats1["source_fixes_applied"] == 2
    assert stats1["notes_generated"] == 1
    assert stats1["new_terms_learned"] == 1
    calls_after_first = fake_prov.translate_calls

    # Re-running immediately with no changes must skip 100% of chunks (0 new LLM calls!)
    stats2 = await translator.translate_book()
    assert stats2["chunks_translated"] == 0
    assert stats2["chunks_skipped"] >= 1
    assert fake_prov.translate_calls == calls_after_first

    # Verify human lock + surgical glossary invalidation:
    # Lock block 0, modify glossary term "dividual" -> only non-locked chunk/block matching "dividual" would re-run
    states = ws.load_all_chapter_states()
    assert "dot-com bust" in states[0].blocks[0].en_cleaned
    assert "across the UK and Europe" in states[0].blocks[-1].en_cleaned
    states[0].blocks[0].status = TranslationStatus.LOCKED
    states[0].blocks[0].zh = "【人工精修锁死译文】[^ch01_n1]"
    ws.save_chapter_state(states[0])

    # Build Interactive HTML Reader + Cleaned Source Markdown (0 tokens!)
    bible_final = ws.load_bible()
    orig_notes = ws.load_original_notes()
    assert "论道德的谱系" in orig_notes["ch01_n1"].zh

    html_path = ws.dist_dir / "indebted-man.html"
    build_interactive_html_reader(
        out_path=html_path,
        bible=bible_final,
        chapters=ws.load_all_chapter_states(),
        original_notes=orig_notes,
        reader_cfg=cfg.reader,
    )
    html_text = html_path.read_text(encoding="utf-8")
    assert "负债之人的制造" in html_text
    assert "双关·词源" in html_text
    assert "【人工精修锁死译文】" in html_text
    assert "term-hit" in html_text

    mds = export_markdown_editions(
        dist_dir=ws.dist_dir,
        slug="indebted-man",
        bible=bible_final,
        chapters=ws.load_all_chapter_states(),
        original_notes=orig_notes,
    )
    cleaned_md = mds["cleaned_source_md"].read_text(encoding="utf-8")
    assert "dot-com bust" in cleaned_md
    assert "dot-corn" not in cleaned_md
    assert "across the UK and Europe" in cleaned_md


@pytest.mark.asyncio
async def test_surgical_glossary_invalidation_and_cli_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from dragoman.cli import app

    runner = CliRunner()
    pdf_path = tmp_path / "book.pdf"
    _create_sample_philosophy_pdf(pdf_path)
    proj_dir = tmp_path / "proj"

    # 1. Test CLI `init`
    res_init = runner.invoke(app, ["init", str(pdf_path), "-d", str(proj_dir), "--title", "Indebted Man"])
    assert res_init.exit_code == 0, res_init.stdout

    # 2. Test CLI `estimate`
    res_est = runner.invoke(app, ["estimate", "-d", str(proj_dir)])
    assert res_est.exit_code == 0, res_est.stdout
    assert "gemini-2.5-pro" in res_est.stdout

    # 3. Test CLI `batch-export`
    res_batch = runner.invoke(app, ["batch-export", "-d", str(proj_dir)])
    assert res_batch.exit_code == 0, res_batch.stdout
    assert (proj_dir / "dist" / "indebted-man_gemini_batch.jsonl").exists()

    # 4. Test surgical glossary invalidation across multiple chunks
    ws = ProjectWorkspace(proj_dir)
    cfg = ws.load_config()
    cfg.chunking.target_tokens = 25  # Force small chunks so block 0 and last block sit in separate chunks
    cfg.save(ws.config_path)
    ws.save_bible(
        BookBible(
            book_title_en="Indebted Man",
            book_title_zh="负债之人",
            glossary=[
                GlossaryEntry(source="Anti-Oedipus", target="《反俄狄浦斯》", kind="work", core=True),
                GlossaryEntry(source="dividual", target="分体", core=True),
            ],
        )
    )

    fake_prov = FakePhilosophyProvider()
    monkeypatch.setattr("dragoman.translator.build_provider", lambda _cfg: fake_prov)
    engine = BookTranslator(ws, cfg)
    first_stats = await engine.translate_book()
    assert first_stats["chunks_translated"] >= 2

    # Lock block 0 (which contains "dividual"), then change "Anti-Oedipus" (only in last block) in Bible!
    ch_states = ws.load_all_chapter_states()
    ch_states[0].blocks[0].status = TranslationStatus.LOCKED
    ch_states[0].blocks[0].zh = "【手工锁定段】[^ch01_n1]"
    ws.save_chapter_state(ch_states[0])

    bible = ws.load_bible()
    bible.glossary[0].target = "《反俄狄浦斯（资本主义与精神分裂）》"
    ws.save_bible(bible)

    calls_before = fake_prov.translate_calls
    # Default checkpoint resume must NEVER re-run already-completed blocks even if glossary changed!
    resume_stats = await engine.translate_book(sync_glossary=False)
    assert resume_stats["chunks_translated"] == 0
    assert fake_prov.translate_calls == calls_before

    # Explicit sync_glossary=True surgically re-runs ONLY the single chunk containing "Anti-Oedipus"
    delta_stats = await engine.translate_book(sync_glossary=True)
    assert delta_stats["chunks_translated"] == 1
    assert delta_stats["chunks_skipped"] >= 1
    assert fake_prov.translate_calls == calls_before + 1

    updated_states = ws.load_all_chapter_states()
    assert updated_states[0].blocks[0].zh == "【手工锁定段】[^ch01_n1]"

    # 5. Test CLI `build`
    res_build = runner.invoke(app, ["build", "-d", str(proj_dir)])
    assert res_build.exit_code == 0, res_build.stdout
    assert (proj_dir / "dist" / "indebted-man.html").exists()
