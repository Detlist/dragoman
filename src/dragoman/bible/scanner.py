"""Pass 1: Global Book Bible scanner leveraging Gemini's 1M context window to build terminology & style guides."""

from __future__ import annotations

from dragoman.chunker import estimate_tokens
from dragoman.config import DragomanConfig
from dragoman.models import BibleScanResponse, BookBible, DocumentAST, GlossaryEntry
from dragoman.providers import build_provider
from dragoman.state import ProjectWorkspace

BIBLE_SYSTEM_PROMPT = """你是一位精通欧陆哲学、政治经济学、思想史与古典文献的资深学术译审与术语学家。
你正在为一部外语学术著作建立正式开译前的全局《译名与文风圣经》（Book Bible）。

请通读全书各章文本，提取并构建以下高价值翻译指导资产：
1. **书名与作者标准中译名**。
2. **针对本书特质的文风与格式指南（style_notes）**：指出作者的论述风格、修辞特征、句法难点及跨语种引文特征。
3. **每章核心论点脉络摘要（chapter_summaries）**：每章 120~200 字，精准概括其论证主线与关键思想对话对象。
4. **双层高精度术语与专名表（glossary）**：
   - **易混哲学概念辨析（kind="concept", core=true）**：重点捕获书中成对出现或极易被普通译者混淆的概念群（例如 subjectivation 主体化 vs social subjection 社会臣服 vs machinic subjugation 机器奴役；dividual 分体 vs individual 个体；valorization 价值增殖 vs valuation 估值；Schuld 罪责/债务双关等），在 `disambiguation` 字段写明词源背景、防混淆红线与翻译规范，并在 `aliases` 中填入常见词形变化或英文触发词！
   - **核心经典著作（kind="work", core=true）**：对齐中文学界公认权威译名（如 Anti-Oedipus => 《反俄狄浦斯》，On the Genealogy of Morality => 《论道德的谱系》）。
   - **重要思想家/历史人物/机构（kind="person" / "institution"）**：给出标准中文译名（如 Maurizio Lazzarato => 莫里齐奥·拉扎拉托）。
   - **拉丁/德/法语跨语种短语（kind="foreign_phrase"）**：如 homo economicus、homo debitor、ex nihilo、flatus vocis 等，明确译法与原文保留策略。
   - 控制核心 `core=true` 词条在 40~100 条最关键范畴，总词表精炼高信噪比，勿收录普通日常词汇。
"""


def _serialize_ast_for_scan(ast: DocumentAST, max_tokens_budget: int = 240_000) -> str:
    """Serialize full book text for Gemini 1M window; gracefully sample chapters if book exceeds budget."""
    full_parts: list[str] = [f"# BOOK: {ast.book_title} (Author: {ast.author})\n"]
    total_tok = 0
    raw_chapters: list[tuple[str, str, list[str]]] = []
    for ch in ast.chapters:
        paras = [b.en_raw for b in ch.blocks]
        ch_tok = sum(estimate_tokens(p) for p in paras)
        total_tok += ch_tok
        raw_chapters.append((ch.chapter_id, ch.title, paras))

    sample_ratio = 1.0 if total_tok <= max_tokens_budget else (max_tokens_budget / max(1, total_tok))

    for cid, title, paras in raw_chapters:
        full_parts.append(f"\n## [{cid}] {title}")
        if sample_ratio >= 0.99 or len(paras) <= 12:
            full_parts.extend(paras)
        else:
            # Keep opening 40% and closing 30% + evenly strided middle paragraphs
            keep_n = max(10, int(len(paras) * sample_ratio))
            head_n = keep_n // 2
            tail_n = keep_n - head_n
            full_parts.extend(paras[:head_n])
            full_parts.append("[...middle paragraphs sampled for budget...]")
            full_parts.extend(paras[-tail_n:])

    return "\n\n".join(full_parts)


def merge_bible_preserving_locks(existing: BookBible, scanned: BibleScanResponse, ast: DocumentAST) -> BookBible:
    """Merge freshly scanned Bible entries without clobbering human-locked terms."""
    by_key: dict[str, GlossaryEntry] = {e.source.lower().strip(): e for e in existing.glossary}

    for new_e in scanned.glossary:
        k = new_e.source.lower().strip()
        if not k:
            continue
        if k in by_key and by_key[k].locked:
            # Keep human-locked translation, only enrich empty aliases/disambiguation
            cur = by_key[k]
            merged_aliases = list(dict.fromkeys([*cur.aliases, *new_e.aliases]))
            by_key[k] = cur.model_copy(
                update={
                    "aliases": merged_aliases,
                    "disambiguation": cur.disambiguation or new_e.disambiguation,
                }
            )
        else:
            by_key[k] = new_e

    ch_map = dict(existing.chapter_summaries)
    for cs in scanned.chapter_summaries:
        ch_map[cs.chapter_id] = cs

    merged_style = existing.style_guide
    if scanned.style_notes and scanned.style_notes.strip() not in merged_style:
        merged_style = f"{existing.style_guide.rstrip()}\n\n【本书专项文风与思想史提示】\n{scanned.style_notes.strip()}"

    return BookBible(
        book_title_en=ast.book_title,
        book_title_zh=existing.book_title_zh or scanned.book_title_zh,
        author_en=ast.author,
        author_zh=existing.author_zh or scanned.author_zh,
        style_guide=merged_style,
        chapter_summaries=ch_map,
        glossary=list(by_key.values()),
    )


async def run_bible_scan(ws: ProjectWorkspace, cfg: DragomanConfig) -> BookBible:
    """Execute Pass 1 global book scan and persist `02_bible/book_bible.yaml`."""
    ast = ws.load_ast()
    route = cfg.routing["bible_scan"]
    prov_cfg = cfg.providers[route.provider]
    provider = build_provider(prov_cfg)

    # Use smaller token budget automatically for non-Gemini providers with 64K-128K context limits
    budget = 260_000 if prov_cfg.type in ("gemini_api", "cli_harness") else 55_000
    manuscript_text = _serialize_ast_for_scan(ast, max_tokens_budget=budget)

    user_prompt = (
        "以下是待译外语著作的结构化文本（含章节 ID 与标题）。\n"
        "请完成全局扫描，输出结构化的 Book Bible JSON：\n\n"
        f"{manuscript_text}"
    )

    scanned, metrics = await provider.generate_structured(
        model=route.model,
        system_prompt=BIBLE_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_model=BibleScanResponse,
        temperature=route.temperature,
        thinking_budget=route.thinking_budget,
        use_context_cache=False,
    )

    ws.record_usage(
        stage="bible_scan",
        provider=route.provider,
        model=route.model,
        input_tokens=metrics.input_tokens,
        output_tokens=metrics.output_tokens,
        cached_tokens=metrics.cached_tokens,
        thought_tokens=metrics.thought_tokens,
        estimated_usd=metrics.estimated_usd,
    )

    existing_bible = ws.load_bible()
    merged = merge_bible_preserving_locks(existing_bible, scanned, ast)
    ws.save_bible(merged)
    return merged
