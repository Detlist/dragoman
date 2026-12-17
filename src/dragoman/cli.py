"""Dragoman CLI: init, parse, estimate, bible, translate, batch-export, build, and run."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from dragoman.bible import run_bible_scan
from dragoman.config import DragomanConfig
from dragoman.parser import parse_pdf_to_ast
from dragoman.renderer import build_interactive_html_reader, export_markdown_editions
from dragoman.state import ProjectWorkspace
from dragoman.translator import BookTranslator, estimate_book_cost

app = typer.Typer(
    name="dragoman",
    help="Scholarly foreign book translation toolchain: PDF in -> Interactive Dual-Track Annotated HTML & Cleaned Source out.",
    no_args_is_help=True,
)
console = Console()


def _slugify(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]+", "-", name).strip("-").lower()
    return s or "book"


def _autoload_dotenv(workspace_dir: Path) -> None:
    """Load key=value pairs from workspace `.env` or current directory `.env` if not already in os.environ."""
    for candidate in (workspace_dir / ".env", Path.cwd() / ".env", workspace_dir.parent.parent / ".env"):
        if candidate.is_file():
            for raw_line in candidate.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[7:].strip()
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip("'\"")
                if k and k not in os.environ:
                    os.environ[k] = v


@app.command()
def init(
    pdf_path: Path = typer.Argument(..., exists=True, readable=True, help="Path to the copyable foreign book PDF"),
    dir: Optional[Path] = typer.Option(None, "--dir", "-d", help="Target book project directory (default: ./books/<slug>)"),
    title: str = typer.Option("", "--title", help="Override book title"),
    author: str = typer.Option("", "--author", help="Override author name"),
) -> None:
    """Initialize a book workspace, copy source PDF, extract AST, and prepare incremental state."""
    slug = _slugify(title or pdf_path.stem)
    target_dir = (dir or Path("books") / slug).resolve()
    ws = ProjectWorkspace(target_dir)
    ws.ensure_dirs()

    dest_pdf = target_dir / "source.pdf"
    if pdf_path.resolve() != dest_pdf:
        shutil.copy2(pdf_path, dest_pdf)

    cfg = DragomanConfig(book_slug=slug, source_pdf="source.pdf")
    if not ws.config_path.exists():
        cfg.save(ws.config_path)
    else:
        cfg = ws.load_config()

    console.print(f"[cyan]Parsing PDF structure & stitching cross-page paragraphs:[/cyan] {dest_pdf}")
    ast = parse_pdf_to_ast(dest_pdf, book_title=title, author=author)
    ws.save_ast(ast)
    for ch in ast.chapters:
        ws.sync_chapter_state_from_ast(ch)

    if not ws.bible_file.exists():
        bible = ws.load_bible()
        bible.book_title_en = ast.book_title
        bible.author_en = ast.author
        ws.save_bible(bible)

    total_blocks = sum(len(c.blocks) for c in ast.chapters)
    console.print(
        Panel(
            f"[bold green]Workspace initialized![/bold green]\n"
            f"Directory: [bold]{target_dir}[/bold]\n"
            f"Detected Title: [bold]{ast.book_title}[/bold] ({ast.total_pages} pages)\n"
            f"Chapters: [bold]{len(ast.chapters)}[/bold] | Stitched Blocks: [bold]{total_blocks}[/bold] | "
            f"Extracted Endnotes: [bold]{len(ast.original_notes)}[/bold]\n\n"
            f"Next steps:\n"
            f"  1. [yellow]dragoman estimate -d {target_dir}[/yellow]   (Preview tokens & USD cost)\n"
            f"  2. [yellow]dragoman bible -d {target_dir}[/yellow]      (Pass 1: Global terminology & style Bible)\n"
            f"  3. [yellow]dragoman translate -d {target_dir}[/yellow]  (Pass 2: Stateful philosophy translation)\n"
            f"  4. [yellow]dragoman build -d {target_dir}[/yellow]      (Compile interactive HTML & cleaned Markdown)",
            title="Dragoman",
        )
    )


@app.command()
def parse(
    dir: Path = typer.Option(Path("."), "--dir", "-d", help="Book project workspace directory"),
    title: str = typer.Option("", "--title", help="Override book title"),
    author: str = typer.Option("", "--author", help="Override author name"),
) -> None:
    """Re-parse source.pdf into AST while preserving all existing translations and locked blocks."""
    ws = ProjectWorkspace(dir)
    _autoload_dotenv(ws.root)
    cfg = ws.load_config()
    pdf_file = ws.root / cfg.source_pdf
    ast = parse_pdf_to_ast(pdf_file, book_title=title, author=author)
    ws.save_ast(ast)
    for ch in ast.chapters:
        ws.sync_chapter_state_from_ast(ch)
    console.print(
        f"[green]Parsed {len(ast.chapters)} chapters ({sum(len(c.blocks) for c in ast.chapters)} blocks, "
        f"{len(ast.original_notes)} endnotes). Existing translations preserved.[/green]"
    )


@app.command()
def estimate(
    dir: Path = typer.Option(Path("."), "--dir", "-d", help="Book project workspace directory"),
) -> None:
    """Estimate token consumption and USD cost across Gemini, DeepSeek, and Claude before spending API credits."""
    ws = ProjectWorkspace(dir)
    _autoload_dotenv(ws.root)
    cfg = ws.load_config()
    rep = estimate_book_cost(ws, cfg)

    console.print(
        Panel(
            f"Pages: [bold]{rep.total_pages}[/bold] | Chapters: [bold]{rep.total_chapters}[/bold] | "
            f"Paragraph Blocks: [bold]{rep.total_blocks}[/bold] | Endnotes: [bold]{rep.total_endnotes}[/bold]\n"
            f"Sliding Chunks: [bold]{rep.total_chunks}[/bold] (target={cfg.chunking.target_tokens} tok/chunk)\n"
            f"Raw Source Tokens: [bold]{rep.source_tokens:,}[/bold]\n"
            f"Pass 1 (Global Bible Scan): ~[cyan]{rep.bible_input_tokens:,}[/cyan] in / ~[cyan]{rep.bible_output_tokens:,}[/cyan] out\n"
            f"Pass 2 (Chunk Loop + Notes): ~[cyan]{rep.translate_input_tokens:,}[/cyan] in "
            f"(~[green]{rep.translate_cached_tokens:,} prefix-cached[/green]) / ~[cyan]{rep.translate_output_tokens:,}[/cyan] out",
            title="Token Consumption Forecast",
        )
    )

    tbl = Table(title="Estimated Full-Book Cost by Model (USD)")
    tbl.add_column("Model", style="bold")
    tbl.add_column("Standard API (Realtime)", justify="right")
    tbl.add_column("Batch API (50% Discount)", justify="right", style="green")
    for m, cost_rt in rep.model_costs_realtime.items():
        cost_b = rep.model_costs_batch50[m]
        tbl.add_row(m, f"${cost_rt:.2f}", f"${cost_b:.2f}")
    console.print(tbl)


@app.command()
def bible(
    dir: Path = typer.Option(Path("."), "--dir", "-d", help="Book project workspace directory"),
) -> None:
    """Run Pass 1 global scan to build `02_bible/book_bible.yaml` (core philosophy concepts, works, chapter summaries)."""
    ws = ProjectWorkspace(dir)
    _autoload_dotenv(ws.root)
    cfg = ws.load_config()
    route = cfg.routing["bible_scan"]
    console.print(f"[cyan]Running Pass 1 Global Book Bible Scan via {route.provider} ({route.model})...[/cyan]")
    result = asyncio.run(run_bible_scan(ws, cfg))
    core_n = sum(1 for g in result.glossary if g.core)
    console.print(
        f"[bold green]Book Bible saved to {ws.bible_file}[/bold green]\n"
        f"Title ZH: {result.book_title_zh} | Glossary Entries: {len(result.glossary)} ({core_n} Tier-1 Core) | "
        f"Chapter Summaries: {len(result.chapter_summaries)}\n"
        f"[dim]Tip: You can review/edit {ws.bible_file} before running `dragoman translate`.[/dim]"
    )


@app.command()
def translate(
    dir: Path = typer.Option(Path("."), "--dir", "-d", help="Book project workspace directory"),
    chapter: Optional[str] = typer.Option(None, "--chapter", "-c", help="Translate only a specific chapter ID (e.g. ch01)"),
    block: Optional[str] = typer.Option(None, "--block", "-b", help="Translate only specific comma-separated block IDs"),
    sync_glossary: bool = typer.Option(
        False,
        "--sync-glossary",
        help="Re-translate non-locked blocks whose matched locked glossary terms changed (default: false, pure checkpoint resume)",
    ),
    force: bool = typer.Option(False, "--force", "-f", help="Re-translate even already-translated or locked blocks"),
    no_endnotes: bool = typer.Option(False, "--no-endnotes", help="Skip translating author original endnotes"),
) -> None:
    """Run Pass 2 incremental sliding-window translation loop with dynamic glossary & scholarly annotations."""
    ws = ProjectWorkspace(dir)
    _autoload_dotenv(ws.root)
    cfg = ws.load_config()
    only_ids = {s.strip() for s in block.split(",") if s.strip()} if block else None
    engine = BookTranslator(ws, cfg)

    stats = asyncio.run(
        engine.translate_book(
            chapter_filter=chapter,
            only_block_ids=only_ids,
            force=force,
            sync_glossary=sync_glossary,
            translate_endnotes=not no_endnotes,
            on_progress=lambda msg: console.print(f"[cyan]→[/cyan] {msg}"),
        )
    )
    console.print(
        Panel(
            f"Chunks Translated: [bold green]{stats['chunks_translated']}[/bold green] "
            f"(Skipped up-to-date: {stats['chunks_skipped']})\n"
            f"Blocks Updated: [bold]{stats['blocks_updated']}[/bold] | "
            f"Scholarly Notes Added: [bold]{stats['notes_generated']}[/bold]\n"
            f"Source OCR Typos Patched: [bold]{stats['source_fixes_applied']}[/bold] | "
            f"New Terms Auto-Learned: [bold]{stats['new_terms_learned']}[/bold]\n"
            f"Estimated Run Cost: [bold yellow]${stats['total_usd']:.4f}[/bold yellow]",
            title="Translation Complete",
        )
    )


@app.command("batch-export")
def batch_export(
    dir: Path = typer.Option(Path("."), "--dir", "-d", help="Book project workspace directory"),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Output JSONL path"),
) -> None:
    """Export pending translation chunks as a Gemini Batch API JSONL file (for 50% cost discount)."""
    ws = ProjectWorkspace(dir)
    _autoload_dotenv(ws.root)
    cfg = ws.load_config()
    out_file = out or (ws.dist_dir / f"{cfg.book_slug}_gemini_batch.jsonl")
    count = BookTranslator(ws, cfg).export_gemini_batch_jsonl(out_file)
    console.print(f"[green]Exported {count} pending chunk requests to {out_file}[/green]")


@app.command()
def build(
    dir: Path = typer.Option(Path("."), "--dir", "-d", help="Book project workspace directory"),
) -> None:
    """Zero-LLM sub-second build: compile state YAML into interactive scholarly HTML reader & cleaned Markdown."""
    ws = ProjectWorkspace(dir)
    _autoload_dotenv(ws.root)
    cfg = ws.load_config()
    bible_data = ws.load_bible()
    chapters = ws.load_all_chapter_states()
    if not chapters:
        ast = ws.load_ast()
        chapters = [ws.sync_chapter_state_from_ast(c) for c in ast.chapters]
    orig_notes = ws.load_original_notes()

    html_out = ws.dist_dir / f"{cfg.book_slug}.html"
    build_interactive_html_reader(
        out_path=html_out,
        bible=bible_data,
        chapters=chapters,
        original_notes=orig_notes,
        reader_cfg=cfg.reader,
    )

    md_outputs = {}
    if cfg.reader.export_cleaned_markdown:
        md_outputs = export_markdown_editions(
            dist_dir=ws.dist_dir,
            slug=cfg.book_slug,
            bible=bible_data,
            chapters=chapters,
            original_notes=orig_notes,
        )

    lines = [f"Interactive HTML Reader: [bold green]{html_out}[/bold green]"]
    for label, p in md_outputs.items():
        lines.append(f"{label}: [cyan]{p}[/cyan]")
    console.print(Panel("\n".join(lines), title="Build Succeeded (0 Tokens Used)"))


@app.command()
def run(
    pdf_path: Path = typer.Argument(..., exists=True, readable=True, help="Path to foreign book PDF"),
    dir: Optional[Path] = typer.Option(None, "--dir", "-d", help="Target workspace directory"),
) -> None:
    """End-to-end pipeline: init -> bible -> translate -> build."""
    slug = _slugify(pdf_path.stem)
    target_dir = (dir or Path("books") / slug).resolve()
    init(pdf_path=pdf_path, dir=target_dir, title="", author="")
    bible(dir=target_dir)
    translate(
        dir=target_dir,
        chapter=None,
        block=None,
        sync_glossary=False,
        force=False,
        no_endnotes=False,
    )
    build(dir=target_dir)


if __name__ == "__main__":
    app()
