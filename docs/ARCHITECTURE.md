# Dragoman 工程架构与哲学文本翻译机制说明

## 1. 端到端数据流（DAG）

```text
source.pdf
   │
   ▼  (Stage 1: 本地确定性提取，0 Token，< 2 秒)
01_ast/document_ast.json
   ├─ 剥离顶部/底部奇偶页眉页脚 (Running Folios)
   ├─ 跨页未完结自然段与引文自动缝合 (Cross-Page Stitching)
   ├─ 区分行末软连字符断词 (exploita-tion → exploitation) 与复合词硬连字符 (Anti-Oedipus)
   ├─ Span 级富文本还原 (*italic* 书名/强调、**bold**、x0 左缩进 Blockquote / Epigraph)
   └─ 解析书末尾注 (Notes) 并关联正文内上标锚点 [^ch01_n1]
   │
   ▼  (Stage 2: Pass 1 全局鸟瞰建库，利用 Gemini 1M 长上下文直扫全书)
02_bible/book_bible.yaml
   ├─ Tier-1 常驻核心哲学范畴表 (core: true，约 40~100 条核心概念与权威书名)
   ├─ Tier-2 扩展专名、人物、跨语种短语、词形别名与易混辨析卡
   └─ 全书文风规范 + 各章核心论证主线导读 (chapter_summaries)
   │
   ▼  (Stage 3: Pass 2 状态化三明治滑动窗口翻译 Loop)
03_state/ch*.yaml & original_notes.yaml
   ├─ 静态前缀 (100% 命中 Prefix Context Caching)：文风规范 + Tier-1 核心范畴表 + 学术注释准则
   ├─ 动态按块激活 (<active_term_cards>)：去音标 + 英语词干变形匹配 + 历史已加注去重记忆
   ├─ 三明治上下文：<prev_context (含上一块已译中文)> + <target_blocks> + <next_context>
   ├─ 顺手修补原文残缺 (source_fixes)：零额外输入开销修复旧 OCR 错字 → 合成 en_cleaned
   └─ 分类学术译注 (translator_notes)：双关(pun) / 用典(allusion) / 概念(concept) / 勘误(text_fix)
   │
   ▼  (Stage 4: 本地增量构建，0 Token，< 0.3 秒)
dist/
   ├─ <book>.html              (单文件离线交互式学术阅读器：悬停气泡 + 右侧抽屉 + 术语透镜)
   ├─ <book>_cleaned_source.md (零额外开销产出的洗净外文原稿)
   ├─ <book>_zh.md             (纯中文学术译本)
   └─ <book>_bilingual.md      (中英逐段对照稿)
```

## 2. 关键工程权衡解析

### 2.1 为什么采用「双层漏斗词典」而不是「全量塞入」或「纯机械扫描」？
针对哲学与思想史文本：
- **纯机械字符串扫描的缺陷**：哲学概念存在大量词形屈折（`subjectivation` / `subjectivized`）、法德拉丁音标变体（`Orléan` / `Orlean`）以及隐蔽同义呼应（英文 `guilt` 与 `debt` 并置暗指尼采德文 `Schuld`）。纯子串扫描一旦漏召回，核心范畴就会前后译名分裂。
- **全量几百条大词表每块硬塞的缺陷**：无关次级人名/机构过多会稀释模型对当前段落关键概念的注意力，且若词表在运行中动态追加新词，会破坏 System Prompt 的字节一致性导致 **Prefix Context Cache（前缀缓存）失效**。
- **Dragoman 双层解**：
  1. **Tier-1（常驻静态前缀）**：全书最核心的 40~100 个灵魂哲学范畴固定在 System Prompt 中，字节级恒定不变，第 2~N 块自动享受 **75%~90% 缓存读取折扣**，且保证模型随时掌握全书概念图谱。
  2. **Tier-2（工程宽口径词干扫描 + 注释去重记忆）**：本地通过 `GlossaryMatcher`（NFKD 去音标 + 英语词干还原 + `aliases` 触发词）扫描当前块，命中词条提取完整深度辨析卡注入 `<active_term_cards>`，同时附带 `annotated_at` 状态，避免模型每隔几页对同一典故重复生成雷同译注。
  3. 运行时新发现的 `proposed_terms` 自动归入 `core: false` 动态层——既立即对后续章节生效，又绝不破坏静态前缀缓存！

### 2.2 零额外输入开销的原文勘误（Delta Patch `source_fixes`）
如果专门开一轮 LLM 清洗原 PDF 脏文本，全书需额外消耗 100% Input + 100% Output Tokens；如果让模型在翻译 JSON 里把每段英文完整重抄一遍，昂贵的 Output Tokens 会直接翻倍。
Dragoman 让模型在翻译理解原文的同时，**仅对存在 OCR 残缺/拼写损坏的极少数词输出微小的替换补丁 `{"bad": "dot-corn", "good": "dot-com"}`（干净段落输出 `[]`）**，整本书仅多花不到 1,000 Output Tokens（不足 1 美分），即可免费收获一份校勘级纯净外文原稿！

### 2.3 细粒度内容寻址哈希（`terms_subset_hash`）
`03_state/ch*.yaml` 中每个段落保存的不是整本词典的哈希，而是**仅该段命中的那几个术语指纹的组合哈希**。当你修改词库中某一个术语的译名时，重跑 `dragoman translate` 只会精准定位并重翻包含该术语的少数段落，且所有 `status: locked` 的人工精修段落受到绝对保护。
