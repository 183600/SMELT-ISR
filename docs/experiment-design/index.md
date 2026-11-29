# 实验设计文档

## 概述

本文档描述 SMELT-ISR 的实验设计方法论，包括预注册、统计分析、消融实验设计等。

## 预注册驱动的实验设计

### 核心原则

1. **训练前固定**：假设、指标、对照、种子、停止规则在看到数据前冻结
2. **功效驱动**：种子数由功效分析决定，而非经验或计算预算
3. **家族规则**：多重比较校正在预注册时声明
4. **停止规则**：最大运行数预声明，防止序贯偷看

### 预注册模板

```json
{
  "study_id": "smelt-200M-sparsity-ablation",
  "frozen_commit": "a1b2c3d",
  "primary_metric": "val_perplexity",
  "direction": "decrease",
  "min_effect": 0.02,
  "baseline_mode": "base",
  "common_step": 10000,
  "comparisons": [
    ["smelt", "base"],
    ["A", "base"],
    ["B", "base"]
  ],
  "seeds": [42, 123, 456, 789, 1024],
  "power": {
    "expected_seed_sd_relative": 0.03,
    "target_power": 0.8,
    "alpha": 0.05,
    "planned_comparisons": 3,
    "pilot_calibration": "point"
  },
  "stopping_rules": {
    "max_total_runs": 15,
    "extension_requires_new_preregistration": true
  },
  "equivalence_margin": 0.01,
  "data": {
    "sha256": "...",
    "split_policy": "chronological",
    "val_fraction": 0.1,
    "test_fraction": 0.1
  }
}
```

## 统计分析方法

### 配对比较 (Paired t-test)

同一随机种子下不同 mode 的配对比较，控制种子级变异。

### 稳健符号翻转检验

不依赖正态假设的非参数检验，适合小样本。

### 等价性检验 (TOST)

当假设为「无实质差异」时使用，需预声明等价界。

### 多重比较校正

- Holm-Bonferroni：控制 FWER
- Benjamini-Hochberg：控制 FDR

## 消融实验设计

### 因子设计

使用 `exp/part_030_factorial.py`、`exp/part_023_factorial_helpers.py`：

| 因子 | 水平 |
|------|------|
| mode | base, smelt, A, B, local_base, B_early, dense |
| k1 | 1, 2, 4, 8 |
| k2 | 1, 2, 4, 8 |
| top_k | 1, 2, 4, 8 |
| residual_scaling | paper, global |

### 预算匹配消融

使用 `mode_cost_profile()` 和 `budget_match_report()` 确保等计算量对比：

- smelt vs base：循环次数不同，需匹配 FLOPs
- A/B vs smelt：延迟合并引入额外计算，需 budget_match=smelt
- dense：等激活参数或等总参数两种口径

### 增强消融

`exp/part_056_enhanced_ablation.py`、`exp/part_031_ablation_coverage.py`：

- 覆盖度分析：哪些对比在预算匹配下可行
- 机制 vs 计算量分离：B vs B_early 只改合并位置
- 负对照：随机路由、固定专家分配

## 试点实验

`exp/part_044_pilot_power.py`、`exp/part_045_design_plan.py`：

- 小规模快速跑种子间方差估计
- 校准功效分析参数
- 生成设计计划文档

## 结论卡片

`exp/part_052_conclusion_cards.py` 生成标准化结论：

- 效应量、置信区间、p 值
- 功效、等价性结论
- 脆弱性分析（敏感性、异质性）
- 复现性状态