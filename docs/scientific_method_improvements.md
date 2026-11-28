# 科研方法改进建议

基于现有框架（预注册、受控变量、功效分析、脆弱性检验等），进一步优化以下方面：

## 1. 假设管理规范化

### 1.1 假设声明强制
**位置**：`exp/mainflow/part_000.py` 入口处

**规则**：
- `--seeds 2+`、`--suite-modes`、`--suite-ablation` 时强制 `--hypothesis`
- 缺失时拒绝启动，提示需声明科学假设
- 记录 `hypothesis_check_skipped=true` 供分析阶段核对

### 1.2 RQ 假设库

| RQ | 假设描述 | 主指标 | 方向 | 最小效应 |
|----|---------|-------|------|---------|
| RQ1 | 延迟合并降低验证损失 | val_loss_at_common_step | decrease | 0.01 (相对) |
| RQ2 | k1=2, k2=2 在完整计算图匹配下最优 |  |  |  |
| RQ3 | 第二轮挑选新专家比例 > 50% | routing_jaccard_lift | increase |  |
| RQ4 | B 分支负载更均匀 | routing_r2_load_entropy | decrease |  |

### 1.3 假设可计算性检查
- 分析期核对：提到的指标该运行是否计算（如路由指标需 MoE 模式）
- `--hypothesis_metric_mentions`：声明的指标在运行中是否有记录

## 2. 统计结论表述规范

### 2.1 结论表述模板
```
结论 = [effect_size, CI, p_value, power, fragility, cost, verdict]

verdict 选项：
- "显著但功效不足": 结果方向稳健，但种子数导致置信区间宽
- "显著且功效充分": 既显著又有足够功效
- "等价": 经过 TOST 验证
- "不确定": 结果不显著且不等价
- "脆弱": 删除少量种子后失去显著性
```

### 2.2 自动化结论卡片
**位置**：`exp/part_052_conclusion_cards.py`
- 每个 RQ/对比产出 JSON + Markdown 双格式
- 包含 effect、significance、equivalence、power、fragility、cost、verdict

## 3. 结果可解释性增强

### 3.1 消融导因分析
在 `--suite-ablation` 后自动分析：哪些组件移除后效果骤降
输出 `ablation_cascade.json` 记录消融树状图

### 3.2 超参数敏感性可视化
变分推断估计每个超参数的效应贡献
输出 `sensitivity_landscape.html` 交互式可视化

## 4. 复现性提升

### 4.1 可执行复现脚本
生成 `reproduce_analysis.py` 一键重跑 `--compare`
包含依赖快照、环境指纹、数据指纹

### 4.2 分层可复现性声明
```json
{
  "numerical_reproducibility": true,
  "statistical_reproducibility": true,
  "conceptual_reproducibility": true,
  "limitations": ["增量KV解码未实现", "DCLM评测需外部基准"]
}
```

## 5. 实验设计防护

### 5.1 事后泄露检测
分析期间检查：`preregistration` 中声明的模式是否被事后添加
报告中加入 `[reg_pre_register_violation]` 警告

### 5.2 多重检验显微分解法
采用 Hochberg 方法作为 Holm 的备选
报告比较两种方法的判定差异

## 6. 文档完善

### 6.1 交互式实验指南
每个模式增加 `usage_examples/` 下的具体命令
包括论文复现、消融、调试等不同场景

### 6.2 决策树文档
`docs/experiment_decision_tree.md`：根据你的问题选择合适的运行模式
包括 A/B、local_base_k2、B_early 等模式的使用时机

## 7. 代码层改进

### 7.1 假设声明 API
```python
def mainflow_hypothesis_check(
    args: argparse.Namespace,
    prereg: Optional[Dict] = None
) -> bool:
    """检查多种子套件是否声明了科学假设"""
    requires_hypothesis = (
        (len(args.seeds) >= 2) or
        ("--suite-modes" in sys.argv) or
        ("--suite-ablation" in sys.argv)
    ) and not args.skip_hypothesis_check
    
    if requires_hypothesis and not args.hypothesis:
        raise ValueError(
            "多种子/套件实验必须声明科学假设。"
            "请使用 --hypothesis '你的假设描述'"
        )
    return True
```

### 7.2 结果解读增强
`--explain-comparison` 输出自然语言解读
结合 effect_size、CI、p_value、fragility 生成完整结论段落

## 实施优先级

| 优先级 | 项目 | 预计工时 |
|--------|------|----------|
| 高 | 假设管理 + 结论卡片 | 2-3天 |
| 中 | 结果表述模板 + 复现性声明 | 1-2天 |
| 低 | 决策树文档 + 交互式指南 | 0.5-1天 |

## 注意事项

- 所有改进保持向后兼容，旧命令行行为不变
- 新增字段添加在 `config.json`/`comparison_analysis.json` 末端
- 不修改 `.github/` 目录或 `README*.md`