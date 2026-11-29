# 代码审查报告 — 2026-11-29 22:00 (并行子Agent审查)

## 审查仓库
`SMELT-ISR` — Sparse MoE with Layer-wise Topology (SMELT)

## 审查范围
- `exp/part_003_model.py` — MoE 模型核心（SparseMoE dispatch/route）
- `exp/part_002_layers.py` — Transformer 层实现
- `exp/part_000_config.py` — 配置与成本模型
- `exp/part_025_statistics.py` — 统计分析
- `exp/part_029_ablation.py` — 消融实验

## 审查结论：未发现需要修复的 bug 或方法论问题

### 代码 Bug 检查

1. **MoE dispatch** ✅
   - 排序-填充-bmm 策略语义正确
   - 溢出回退保证精确语义（超出 cap 的 token 单独 forward）
   - `_GatherPaddedExpertOutputs` 的反向梯度正确

2. **权重栈缓存** ✅
   - `_cached_weight_stack` 使用版本签名 + 失效代数代
   - 处理 fused AdamW 原地更新不触发 version bump
   - `_StackedExpertWeights` 的反向梯度散射正确

3. **路由机制** ✅
   - top_k=1 时 Switch 风格权重（full softmax 概率）正确
   - 负载均衡损失 `E * sum(f_i * P_i)` 公式正确
   - `_routing_override` / `_expert_drop_index` 干预机制隔离良好

4. **GQA 映射** ✅ — 不整除时使用均匀 floor 映射

### 科研方法论检查

1. **预算匹配** ✅ — `budget_match_report` 跨模式公平计算量对比
2. **论文复现** ✅ — 精确标注已披露/未披露参数
3. **残差缩放** ✅ — paper/global 两种约定有明确文档
4. **消融覆盖** ✅ — 路由宽度、专家数、top_k 独立消融
5. **数据处理** ✅ — `data_processing_methodology_improvements_v2.md` 详尽

## 历史审查记录
该仓库已经过 50+ 轮审查（最近一次 21:00），代码成熟度极高。
