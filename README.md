# Dragoman (译书官)

**Dragoman** 是一个专为**哲学、思想史与人文社科外语专著**设计的 AI 辅助译书工程工具链：**可复制 PDF 输入 → 交互式双轨学术注释 HTML 阅读器 + 零额外成本洗净外文原稿 Markdown 输出**。

## 核心特性

1. **免重排交互式学术 HTML 阅读器（单文件离线可用）**
   - **三视图无缝切换**：`双语并排对照` / `沉浸式中文译本（宽屏右侧边注）` / `修复后纯净外文原版`。
   - **双轨交互注释（告别翻到书末找尾注）**：自动解析原书书末尾注（`[1]`）并生成高含金量译者学术注释（`[译1·双关]`、`[译2·用典]`、`[译3·概念]`），支持**鼠标悬停即看气泡卡**与**右侧注释抽屉双向跳转**。
   - **术语透镜（Term Lens）**：一键开启核心哲学概念虚线底纹高亮，悬停即看原文词源与易混词辨析卡（如 *subjectivation* 主体化 vs *social subjection* 社会臣服 vs *machinic subjugation* 机器奴役）。
   - 支持全文检索注释与术语、羊皮纸/纯白/暗夜三主题、字号调节与阅读状态本地记忆。

2. **两级零额外开销的原文清洗与副产物导出**
   - **Stage 1 本地确定性清洗（0 Token）**：剥离奇偶页眉页脚、缝合跨页断句、区分软连字符断词与复合词硬连字符、还原斜体/加粗/缩进长引文（Blockquote）及旧 OCR 损坏的上标尾注锚点。
   - **Stage 2 翻译循环顺手修补（Delta Patch）**：模型在翻译时若发现原 PDF 文本层残留 OCR 错字（如 `dot-corn` → `dot-com`、`UI(` → `UK`），仅返回极短局部替换补丁 `source_fixes`，自动合成一份**堪比校勘版的纯净外文 Markdown（`<book>_cleaned_source.md`）**，不增加任何额外输入开销。

3. **专为哲学文本设计的双层词库与上下文工程**
   - **Tier-1 常驻核心范畴表（命中 Prefix Context Caching）**：将全书 40~120 个灵魂核心概念与经典著作固定在静态 System Prompt 头部，确保跨章同义转述与隐蔽呼应不走样，同时享受 75%~90% 前缀缓存折扣。
   - **Tier-2 工程级词干/去音标动态扫描 + 注释去重记忆**：本地基于去音标归一化（`Orléan` ↔ `Orlean`）、词形还原（`subjectivized` → `subjectivation`）与关联触发词动态激活当前块的深度辨析卡，并自动记录 `annotated_at` 防止同一概念在后文被重复写十遍雷同译注。
   - **零重叠三明治滑动窗口**：`<prev_context>`（含上一块已译定稿中文）+ `<target_blocks>`（1:1 严格 ID 对齐）+ `<next_context>`（前瞻消歧）。

4. **内容寻址增量构建（改一词/加译注绝不重跑全书）**
   - 所有中间资产存为 Git 友好的 YAML（`02_bible/book_bible.yaml`、`03_state/ch*.yaml`）。
   - 每个段落独立记录 `source_hash` 与**仅该段命中的术语子集哈希 `terms_subset_hash`**：修改词库中某词译法后重跑，仅精准重翻命中该词的少数段落；手工润色过的段落设为 `status: locked` 永久防覆盖；日常改措辞或增补 `translator_notes` 后执行 `dragoman build`，**0 Token 消耗、0.2 秒重新生成 HTML**。

5. **多模型按阶段路由**
   - 原生支持 **Google Gemini API**（含 1M 长上下文全局扫书、严格 JSON Schema、Prefix Cache 与 5 折 Batch JSONL 导出）、**CLI Harness**（`gemini` / `agy` CLI 无头子进程复用 Google AI Ultra 订阅配额）、**OpenAI 兼容接口**（DeepSeek / Qwen / OpenRouter / 本地 Ollama）与 **Anthropic Claude**。

---

## 快速上手

### 1. 安装环境（Python 3.11+）

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

配置 API Key（默认主力通道为 Google AI Studio 的 `GEMINI_API_KEY`，可直接抵扣 Google AI Ultra 附赠的每月 Developer Credits）：

```bash
export GEMINI_API_KEY="your-api-key"
```

### 2. 标准四步译书工作流

```bash
# Step 1: 初始化书籍工作区并提取跨页缝合 AST
dragoman init /path/to/foreign-book.pdf -d books/indebted-man

# Step 2 (可选): 离线预估全书 Token 消耗与各模型美元成本（0 网络请求）
dragoman estimate -d books/indebted-man

# Step 3: Pass 1 全局扫描生成《术语与文风圣经》(生成后可打开 02_bible/book_bible.yaml 微调定稿)
dragoman bible -d books/indebted-man

# Step 4: Pass 2 增量分块翻译（支持随时 Ctrl+C 断点续传，支持 -c ch01 按章翻译）
dragoman translate -d books/indebted-man

# Step 5: 0 Token 秒级编译交互式学术 HTML 阅读器 + 洗净原文 Markdown
dragoman build -d books/indebted-man
```

编译完成后，直接用浏览器打开 `books/indebted-man/dist/indebted-man.html` 即可开始双语/沉浸式学术精读！

---

## 目录结构说明

```text
books/<book-slug>/
├── dragoman.yaml                # 模型路由、分块大小与阅读器偏好配置
├── source.pdf                   # 原始外语 PDF
├── 01_ast/
│   └── document_ast.json        # 剥离页眉页脚并完成跨页缝合的结构化 AST
├── 02_bible/
│   └── book_bible.yaml          # 核心术语辨析表、专名文献表、文风指南与各章导读
├── 03_state/
│   ├── ch01.yaml                # 人类可读可编辑的段落级双语状态与【译注】文件
│   └── original_notes.yaml      # 原书书末尾注及其中译文
├── .dragoman/
│   └── usage.jsonl              # 每次 API 调用的精确 Token 与美元成本账本
└── dist/
    ├── <slug>.html              # 单文件离线交互式学术 HTML 阅读器
    ├── <slug>_cleaned_source.md # 零额外开销修补后的纯净外文原稿 Markdown
    ├── <slug>_zh.md             # 纯中文译本 Markdown
    └── <slug>_bilingual.md      # 中英双语 Markdown
```
