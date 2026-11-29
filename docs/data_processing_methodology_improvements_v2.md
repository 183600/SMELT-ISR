# 数据处理科研方法改进（后续批次）

本文在 `docs/data_processing_methodology_improvements_20261129.md` 已落地的六项改进（零假设标定、train 内部漂移、近重复敏感性、包含度审计、群组长度诊断、时间清单交叉核对）基础上，提出**进一步的数据处理层面方法论增强**。约束不变：`.github/` 与 `README*.md` 绝不删除、修改或移动。

---

## 1. 数据卡与来源溯源

**动机**：现有管线以 SHA-256 指纹标识语料文件，但缺乏对「数据是什么、从哪来、怎么处理、有什么局限」的结构化描述。参照《Datasheets for Datasets》（Gebru et al., 2021）与《Data Statements for NLP》（Bender & Friedman, 2018），在 `config.json` 增加 `data_card` 段，随实验一并归档。

### 1.1 字段设计（`smelt-isr/data-card/v1`）

```json
{
  "schema": "smelt-isr/data-card/v1",
  "dataset_name": "corpus.txt",
  "dataset_version": "2026-11-29",
  "source": {
    "description": "公开爬虫抓取的中文网页语料，按域名去重后拼接",
    "url": "https://example.org/corpus",
    "license": "CC-BY-4.0",
    "collection_date": "2026-01-01/2026-06-30",
    "curation_rationale": "覆盖通用中文文本，避免单一领域偏向"
  },
  "composition": {
    "language": ["zh"],
    "domains": ["news", "wiki", "forum", "blog"],
    "domain_proportions": {"news": 0.35, "wiki": 0.25, "forum": 0.25, "blog": 0.15},
    "demographics": "未标注",
    "sensitive_content": "可能包含 PII/仇恨言论，未做专项清洗"
  },
  "preprocessing": {
    "tokenization": "byte-level (0..255)",
    "normalization": "无（保留原始字节）",
    "filtering": ["deduplicate_train_groups", "drop_train_shared_chunks"],
    "split_policy": "contiguous (90/5/5)",
    "group_separator": "<|doc|>"
  },
  "limitations": {
    "coverage_gaps": "繁体中文、方言、代码占比低",
    "known_biases": "新闻/百科风格过度代表，口语/长尾领域不足",
    "ethical_considerations": "未做去识别化，PII 可能残留"
  },
  "maintenance": {
    "update_frequency": "静态快照",
    "contact": "research@example.org"
  }
}
```

### 1.2 自动填充策略
- `source.description/collection_date/license`：由研究者在预注册 `data.metadata` 填写，训练入口透传。
- `composition.domain_proportions`：若提供 `--domain-manifest <jsonl>`（每行 `{"group_id": "...", "domain": "..."}`），自动统计并写入；否则留空并提示。
- `preprocessing`：从 CLI 参数自动推导（`split_policy`、`group_separator`、清洗开关）。
- `limitations.known_biases`：结合 `group_length_diagnostics`、`train_drift`、`shift_null_calibration` 自动生成提示（如 `max_over_median > 100` → "少数超长文档主导"；`exceeds_null_p99` → "train/val 分布显著偏移"）。

---

## 2. 语义级泄露检测（Embedding-based）

**动机**：现有泄露检测基于**精确字节/分块指纹**（`_content_defined_chunk_scan`）与 **k-shingle Jaccard**，对「改写/翻译/摘要」类语义重复不敏感。引入轻量 embedding 索引，在 review 阶段（不进入训练管线）做语义级交叉检查。

### 2.1 实现要点
- 模型：`sentence-transformers/all-MiniLM-L6-v2`（384-d，~22MB，CPU 可跑）或用户指定 `--leakage-embed-model`。
- 范围：train 群组 vs val/test 群组（默认只读 val，test 仅解封后）。
- 协议：为每个群组计算 mean-pooled embedding，用 FAISS/HNSW 做近邻搜索；报告余弦相似度 ≥ `--leakage-sim-threshold`（默认 0.9）的配对。
- **只读、不删除**：输出 `data_audit.semantic_leakage`（schema `smelt-isr/semantic-leakage/v1`），含配对列表、相似度、受影响群组数；`warnings` 标记「发现语义级疑似泄露，请人工核对」。
- 可选：`--leakage-embed-batch-size`、`--leakage-embed-max-groups` 控制资源。

### 2.2 与精确检测的互补关系
| 维度 | 精确分块指纹 | k-shingle Jaccard | 语义 Embedding |
|------|-------------|-------------------|----------------|
| 检测目标 | 逐字节完全重复 | 近重复/改写/转载 | 语义改写/翻译/摘要 |
| 计算成本 | 低（线性扫描） | 中（倒排+精确复核） | 高（需 GPU/批量推理） |
| 误报率 | 极低 | 低（阈值可控） | 中（需人工复核） |
| 审计角色 | 硬门/清洗依据 | 敏感性披露/包含度补漏 | **辅助审查/人工复核线索** |

---

## 3. 子群体偏移检测

**动机**：全局 JS 距离（`distribution_shift.unigram/bigram/conditional`）会把「子群体间的偏移」与「整体分布差异」混淆。若 train 90% 是新闻、val 90% 是论坛，全局 JS 可能不大，但模型在论坛子群上的泛化完全未被验证。需要**按领域/语言/长度分层**的偏移审计。

### 3.1 实现要点
- 前提：提供 `--domain-manifest` 或 `--group-metadata <jsonl>`（每行含 `group_id`、`domain`、`length_bucket` 等）。
- 统计：按 `domain` × `length_bucket`（短/中/长，按分位数分桶）分层，计算各层的：
  - 字节/二元组/条件 JS 距离
  - 该层在 train/val/test 中的字节占比
  - 该层的 `label_coverage`（训练未见标签占比）
- 判定：若某层在 val 中占比 ≥ 5% 但 train 中 < 1%（或反之），标记为 **subpopulation_shift**；若该层 `label_coverage.unseen_token_share > 1e-3`，标记为 **unseen_label_risk**。
- 输出：`data_audit.subpopulation_shift`（schema `smelt-isr/subpopulation-shift/v1`），含分层表格与 `warnings`。

### 3.2 与现有审计的关系
- `distribution_shift`：全局视角，适合「整体分布是否变了」。
- `temporal_boundary_shift`：边界视角，适合「切分点附近是否突变」。
- `train_drift`：train 内部视角，适合「train 是否同质」。
- **`subpopulation_shift`**：子群视角，适合「哪些子群体被过度/欠代表」。

---

## 4. 数据处理血缘与 DAG 可视化

**动机**：从原始语料 → 切分 → 清洗 → 有效训练集 → 统计拟合 → 模型训练，每一步都有确定性变换。现有管线虽记录 `split_sha256`、`effective_train_sha256`、`train_cleaning`，但缺乏**可视化的处理图**，难以在审计/复现时快速定位「哪一步改变了什么」。

### 4.1 血缘记录（`data_lineage`，写入 `config.json`）
```json
{
  "schema": "smelt-isr/data-lineage/v1",
  "nodes": [
    {"id": "raw", "type": "source", "bytes": 100000000, "sha256": "..."},
    {"id": "split", "type": "transform", "operation": "contiguous_90_5_5", "inputs": ["raw"], "outputs": ["train_raw", "val_raw", "test_raw"]},
    {"id": "clean_dedup", "type": "transform", "operation": "deduplicate_train_groups", "inputs": ["train_raw", "val_raw"], "outputs": ["train_clean"], "stats": {"dropped_bytes": 12345, "dropped_groups": 42}},
    {"id": "clean_shared", "type": "transform", "operation": "drop_train_shared_chunks", "inputs": ["train_clean", "val_raw"], "outputs": ["train_clean2"], "stats": {"dropped_bytes": 678, "dropped_groups": 3}},
    {"id": "effective_train", "type": "view", "operation": "exclude_spans", "inputs": ["train_clean2"], "outputs": ["effective_train"], "sha256": "..."},
    {"id": "unigram_fit", "type": "statistics", "operation": "fit_unigram", "inputs": ["effective_train"], "outputs": ["unigram_probs"], "sha256": "..."},
    {"id": "bigram_fit", "type": "statistics", "operation": "fit_bigram", "inputs": ["effective_train"], "outputs": ["bigram_probs"], "sha256": "..."}
  ],
  "edges": [
    {"from": "raw", "to": "split"},
    {"from": "split.train_raw", "to": "clean_dedup"},
    {"from": "split.val_raw", "to": "clean_dedup"},
    {"from": "clean_dedup", "to": "clean_shared"},
    {"from": "split.val_raw", "to": "clean_shared"},
    {"from": "clean_shared", "to": "effective_train"},
    {"from": "effective_train", "to": "unigram_fit"},
    {"from": "effective_train", "to": "bigram_fit"}
  ]
}
```

### 4.2 CLI 导出
- `--export-data-lineage <path>`：导出上述 JSON。
- `--export-data-lineage-dot <path>`：导出 GraphViz DOT，配合 `dot -Tpng` 生成流程图。
- `--export-data-lineage-mermaid <path>`：导出 Mermaid 图表，直接在 GitHub/GitLab 渲染。

---

## 5. 增量/流式数据审计

**动机**：现有审计（`audit_data_splits`）需全量加载语料到内存，对 100GB+ 语料不适用。提供**流式/增量**审计模式：
- 分块读取（`--audit-chunk-bytes`，默认 64MB），累积统计量。
- 关键统计（字节直方图、二元组计数、群组长度、重复窗口签名）可增量合并。
- 零假设置换检验在混合池过大时已有下采样（`_subsample_pooled`），流式模式复用该机制。

### 5.1 接口设计
```python
def audit_data_splits_streaming(
    filename: str,
    seq_len: int,
    val_fraction: float,
    test_fraction: float,
    group_separator: Optional[bytes],
    chunk_bytes: int = 64 * 1024 * 1024,
    **audit_kwargs,
) -> Dict[str, object]:
    # 返回结构与 audit_data_splits 一致，仅计算路径不同
```

### 5.2 适用场景
- 预训练规模语料（>10GB）的预审计。
- 增量语料构建：新增数据只需对新分块审计，再与历史统计合并。

---

## 6. 标注质量审计（针对有监督/指令微调数据）

**动机**：当前管线面向「字节级语言建模」（next-byte prediction），标签即输入右移一位。若扩展为「指令微调/偏好数据」（prompt+response），需要独立的标注质量审计：
- **响应质量**：长度、重复度、拒答率、安全违规。
- **提示-响应一致性**：响应是否回应提示、是否存在幻觉模式。
- **标注者一致性**：若有多标注者，计算 Krippendorff's α / Fleiss' κ。
- **分布偏移**：训练/验证/测试在提示类别、响应长度、奖励分上的分布对比。

### 6.1 实现建议
- 新增 `--task-type {clm, sft, rlhf}` 控制审计口径。
- `sft/rlhf` 时要求 `--group-separator` 标识「对话轮次」，并提供 `--annotation-manifest`（标注者ID、质量分等）。
- 输出 `data_audit.annotation_quality`（schema `smelt-isr/annotation-quality/v1`）。

---

## 7. Tokenizer 训练与一致性审计（扩展为子词级）

**动机**：当前固定 byte-level（0..255）。若引入 BPE/SentencePiece/WordPiece：
- **必须只在 train 上训练 tokenizer**（`fit`），再 `encode` val/test —— 现有管线已有「先划分后处理」协议，需显式落地。
- **词表覆盖率审计**：val/test 中 OOV 率、UNK 率、字符级回退率。
- **分词一致性**：同一文本在 train/val/test 上分词结果是否一致（针对动态词表/增量训练）。
- **统计基线对齐**：n-gram 基线必须在 tokenizer 的 token 空间上训练，而非字节空间。

### 7.1 实现要点
- 新增 `--tokenizer {byte, bpe, spm}` 与 `--tokenizer-train-args`。
- 训练 tokenizer 时自动记录 `tokenizer_sha256`、`vocab_size`、`train_bytes_used`。
- `probe_data_pipeline` 扩展：验证 `encode` 后的 token id 落在 `[0, vocab_size)`、特殊符号一致性、val/test 无训练时未见 token（除显式允许）。

---

## 8. 评估协议的统计功效规划

**动机**：现有固定评估窗口（`fixed_eval_batch`）使用等间距起点，窗口间自相关（`window_lag1_autocorrelation`）可能导致 bootstrap CI 偏窄。提供**评估设计阶段的功效分析**：

### 8.1 评估窗口功效计算器
```python
def plan_evaluation_windows(
    eval_bytes: int,
    seq_len: int,
    target_ci_width: float,      # 目标 CI 半宽（如 0.01 ppl）
    pilot_autocorr: float,       # 试点估计的 lag-1 自相关
    pilot_var: float,            # 试点估计的窗口方差
    confidence: float = 0.95,
) -> Dict[str, object]:
    # 返回建议的窗口数、步长、预期有效样本数、AR(1) 膨胀因子
```

### 8.2 集成到预注册
- `data.evaluation_design` 子块：声明 `target_ci_width`、`planned_windows`、`planned_batch_size`。
- 训练前自动核对：实际评估窗口数与设计是否一致；自相关超预期时警告并膨胀 CI。

---

## 9. 数据清洗的因果影响分析

**动机**：`deletion_bias` 量化了「被删 vs 保留」的分布差异，但未回答「清洗对最终指标的因果影响」。引入**清洗消融**：

### 9.1 设计
- 对同一语料、同一种子，跑三组：
  1. `clean`：启用所有清洗（基线）
  2. `no_clean`：关闭所有清洗
  3. `clean_kind_X`：仅启用某一种清洗（如仅去重、仅去损坏字节）
- 对比 `val_loss`、`routing_jaccard` 等指标，量化每种清洗的边际贡献与交互。
- 输出 `cleaning_ablation`（schema `smelt-isr/cleaning-ablation/v1`）。

### 9.2 与现有消融的区别
- 现有 `--suite-ablation` 消融的是**模型架构组件**（延迟合并 × 均衡损失）。
- 本项消融的是**数据处理组件**，属于数据层面的方法论验证。

---

## 10. 跨实验数据复用审计

**动机**：多个实验若复用同一语料文件、同一切分协议，应能**自动复用**已计算的审计结果（`split_sha256`、`train_cleaning`、`distribution_shift` 等），避免重复计算并保证一致性。

### 10.1 实现
- `audit_data_splits` 新增 `--audit-cache-dir`：以 `data_sha256 + split_policy + fractions + cleaning_flags` 为键缓存审计结果。
- 命中缓存时直接返回，并在 `data_audit.cache_hit = true` 标记。
- 缓存条目包含完整审计输出 + 计算时的代码版本（`frozen_source_tree_sha256`），版本不匹配时自动失效。

---

## 11. 优先级与实施建议

| 优先级 | 改进项 | 依赖 | 预估工作量 | 验收标准 |
|--------|--------|------|------------|----------|
| P0 | 数据卡与来源溯源 | 无（纯元数据） | 低 | `config.json` 含 `data_card`；CI 校验必填字段 |
| P0 | 子群体偏移检测 | `--domain-manifest` | 中 | `data_audit.subpopulation_shift` 输出分层表与警告 |
| P1 | 数据血缘 DAG 导出 | 现有 `data_lineage` 记录 | 低 | `--export-data-lineage-dot/mermaid` 生成可渲染图 |
| P1 | 语义级泄露检测 | 可选依赖 `sentence-transformers`、`faiss` | 中 | 只读输出 `semantic_leakage`；不阻塞训练 |
| P2 | 增量/流式审计 | 现有统计量增量合并 | 高 | 100GB 语料内存 < 4GB 完成审计 |
| P2 | 标注质量审计 | `--task-type sft/rlhf` | 中 | `annotation_quality` 段输出 Krippendorff's α 等 |
| P2 | Tokenizer 一致性审计 | `--tokenizer bpe/spm` | 中 | `probe_data_pipeline` 覆盖 tokenizer 编码路径 |
| P3 | 评估窗口功效规划 | 试点自相关估计 | 低 | 预注册含 `evaluation_design`；训练前核对 |
| P3 | 清洗消融实验 | `--suite-cleaning-ablation` | 中 | 三组对比输出 `cleaning_ablation` |
| P4 | 跨实验审计缓存 | `--audit-cache-dir` | 中 | 同一语料二次审计 < 1s 且 `cache_hit=true` |

---

## 12. 实施原则（延续既有约定）

1. **默认关闭**：所有新审计段、新 CLI 标志默认关闭，不改变现有行为。
2. **只增不改**：`config.json`/`data_audit` 新键只增不改；schema 版本化（`v1`、`v2`...）。
3. **只读诊断**：新审计不删除字节、不改变硬门判定、不进入训练管线决策。
4. **确定性随机性**：全部走 `torch.Generator` + 确定性子种子（sha256 派生），不用 `hash()`、`random`。
5. **评估内容纪律**：语义泄露/子群体偏移默认只读 val，test 仅解封后参与，且不写虚假「test 未读」声明。
6. **预注册优先**：涉及阈值/设计参数的（如 `leakage_sim_threshold`、`target_ci_width`）必须在预注册 `data.methodology_extensions` 冻结。

---

## 13. 与现有改进的协同矩阵

| 现有改进 (2026-11-29) | 协同增强项 | 说明 |
|----------------------|------------|------|
| `shift_null_calibration` | 子群体偏移、评估功效规划 | 零标定提供分层 p 值；功效规划用试点自相关 |
| `train_drift` | 子群体偏移、数据卡 | `train_drift` 高时，数据卡自动提示「train 内部非平稳」 |
| `near_dup_sensitivity` | 语义泄露、清洗消融 | 语义检测覆盖 Jaccard 盲区；清洗消融量化近重复清洗边际收益 |
| `near_dup_containment` | 语义泄露 | containment 找嵌入型，embedding 找改写型，互补 |
| `group_length_diagnostics` | 子群体偏移、评估功效 | 超长群组主导时，功效规划需按群组而非字节算有效样本 |
| `time_manifest_crosscheck` | 数据卡 | 交叉核对失败时，数据卡 `limitations` 自动记录「时间切分声明不成立」 |

---

## 14. 风险与限制

- **语义泄露检测的计算成本**：embedding 推理需 GPU 显存；大语料建议抽样或仅对高风险域（如代码、文档）跑。
- **子群体偏移需要元数据**：无 `--domain-manifest` 时降级为「不可用」并提示，不伪造分层。
- **增量审计的统计量合并**：二元组计数、重复窗口签名的增量合并需验证数学等价性（已有 `_merge_byte_intervals` 等基础设施）。
- **清洗消融的组合爆炸**：清洗种类 × 种子数可能产生大量运行；建议先做单因子（每种清洗单独开/关），再做关键交互。
- **跨实验缓存的版本敏感性**：代码微调（如修正 JS 距离实现的浮点差异）会导致缓存失效；缓存键含 `frozen_source_tree_sha256` 可精确控制。

---

## 15. 后续步骤

1. **P0 项优先落地**：数据卡、子群体偏移、血缘导出 —— 代码改动最小、即插即用、审计价值高。
2. **配套测试**：每项新增 `tests/_core_<Feature>Tests.py`，注册进 `test_core.py`。
3. **文档同步**：更新 `docs/methodology_audit.md`、`docs/experiment_protocol.md` 相关章节。
4. **预注册 schema 扩展**：在 `schemas/preregistration.v1.json` 的 `data.methodology_extensions` 增加新开关字段定义。

---

*本文档作为方法论改进的设计蓝图，具体实现以代码提交为准。所有改进遵循「默认关闭、只增不改、只读诊断、确定性随机、评估纪律、预注册优先」六大原则。*