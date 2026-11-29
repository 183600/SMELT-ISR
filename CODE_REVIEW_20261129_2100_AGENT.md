# 代码审查报告 — 2026-11-29 21:00

## 审查范围
核心模块：`exp/part_003_model.py`（SMELT 模型）、`exp/part_002_layers.py`（层实现）、`exp/part_000_config.py`（配置与成本模型）

## 审查结论：未发现需要修复的 bug 或方法论问题

### 代码质量评估

- **MoE dispatch**：`SparseMoE.dispatch` 的排序-填充-bmm 策略正确，溢出回退保证语义精确
- **权重栈缓存**：`_cached_weight_stack` 使用版本签名 + 失效代数代处理优化器原地更新
- **checkpoint**：`_BlockCheckpoint` 正确保存和恢复 autocast 状态
- **成本模型**：`mode_cost_profile` 精确计算各模式的 FLOPs
- **GQA 映射**：不整除时使用 `floor(i * n_kv / n_heads)` 均匀映射
- **文档分割掩码**：`document_segment_ids` 正确处理自重叠分隔符的贪心匹配

### 方法论评估

1. 预算匹配机制（`budget_match_report`）确保跨模式公平计算量对比
2. 论文复现口径精确标注已披露和未披露参数
3. 残差缩放策略（paper/global 两种约定）有明确记录
4. 成本分析包含 attention/router/expert/dense_ffn 四部分

无需修改。
