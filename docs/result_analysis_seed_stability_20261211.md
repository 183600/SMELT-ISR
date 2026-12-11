# 结果分析：种子抽样稳定性与重分充分性诊断（2026-12-11）

本文档登记从**结果分析角度**新增的一层科研方法保障：「分析自身有多
可靠」。此前的能力（显著性/等价性/功效/脆弱性/多重宇宙/盲分析/
序贯/负对照）回答的都是「在这批种子、这套重分设置下，结论是什么」；
本层补上两个此前从未被量化的缺口：

1. **种子抽样稳定性**——「如果当初抽到的是另一批同样大小的种子，
   方向与显著性还会一样吗」。leave-one-out / 删 k 个种子的脆弱性
   分析只覆盖「删」，不覆盖「换」；
2. **重分充分性**——管线里的 bootstrap / 置换区间（估计量轴、评估
   窗口、路由干预、负对照）都依赖重分次数 B，但「B=2000 够不够」
   一直是约定俗成，报告里没有「区间边界已经稳定」的证据。

## 1. 为什么需要这一层

- **对半切分是对「换一批种子」的穷举回答**。把 n 个逐种子配对差值
  切成两个 n/2 的半研究，相当于重演一次「种子数减半的独立重复实
  验」。穷举全部平衡切分（去重互补对）后，可以直接统计：
  - 多少半研究的均值方向与全样本相反；
  - 多少切分里两个半研究**互相反向**（两次独立重复实验会得出相反
    结论）；
  - 多少切分里**恰有一个**半研究显著（显著性结论依赖种子构成）。
  n ≤ 16 时穷举是精确的（n=6 即 10 份切分、20 个半研究），不引入
  任何蒙特卡洛噪声；更大的 n 退化为确定性随机抽样并披露
  `method=sampled`。
- **下一个种子的 t 预测区间**回答「再跑一个种子，配对差值大概率落
  在哪、方向翻转的概率多大」。这与 MDE/功效（检出视角）互补：功效
  回答「平均意义上要不要加种子」，预测区间回答「加了之后单次结果
  可能多难看」——对「加种子前先向合作者/评审预告风险」很有用。
- **bootstrap 充分性**把重分噪声变成可见证据。对每个对比做 R 次
  独立重分（各 B 次重采样），统计 95% 百分位区间边界的跨复制标准
  误；相对区间宽度超过目标（默认 5%）时按 1/√B 标度给出建议的 B。
  蒙特卡洛误差按 1/√B 缩小，建议值按该标度外推。

## 2. CLI 与落盘

```bash
python experiment.py --compare runs/rq1/* \
    --seed-stability \
    --bootstrap-diagnostics \
    --compare-report out/comparison_analysis.json \
    --compare-csv out/contrasts.csv
```

| 参数 | 默认 | 说明 |
|------|------|------|
| `--seed-stability` | 关 | 种子抽样稳定性诊断（须配合 `--compare`） |
| `--seed-stability-min-seeds` | 4 | 参与对半切分的最少配对差值数（平衡切分要求每侧 ≥2） |
| `--seed-stability-max-splits` | 100000 | 切分份数上限；n ≤ 16 时穷举，超出退化为确定性抽样 |
| `--bootstrap-diagnostics` | 关 | 重分充分性诊断（须配合 `--compare`） |
| `--bootstrap-diagnostics-b` | 2000 | 诊断所用重分次数 B（与被诊断区间的实际 B 保持一致；0 = 关闭） |
| `--bootstrap-diagnostics-replicates` | 4 | 独立重分复制次数 R（≥2 才能估计 MC 标准误，≤64） |

- 两个诊断只读复用逐种子配对差值（`paired_differences`），不重算
  主判定，不改变 Holm/TOST/多重校正的任何结论；
- 结果随 `comparison_analysis.json` 的 `seed_stability` 与
  `bootstrap_diagnostics` 字段落盘（schema
  `smelt-isr/seed-stability/v1` / `smelt-isr/bootstrap-adequacy/v1`）；
- 终端新增 `[seed-stability]` 与 `[bootstrap-diagnostics]` 小节；
  Markdown 摘要新增「种子抽样稳定性（平衡对半切分）」「重分充分性
  （bootstrap 蒙特卡洛误差）」两节；
- `--compare-csv` 对比表新增 9 列（列名只增不改）：
  `seed_stability_verdict`、`seed_stability_share_sign_disagree`、
  `seed_stability_share_one_significant`、`seed_stability_p_next_flip`、
  `seed_stability_pi95_low/high`、`bootstrap_adequacy_verdict`、
  `bootstrap_adequacy_rel_mc_se`、`bootstrap_adequacy_recommended_b`。

## 3. 裁决与阈值

`seed_stability` 逐对比裁决（全部只反映**种子抽样敏感性**）：

| 裁决 | 判定 |
|------|------|
| `stable` | 半研究方向矛盾 ≤5% 且（不显著，或「恰一侧显著」的切分 ≤50%） |
| `direction_unstable` | >5% 的半研究方向与全样本相反，或 >5% 的切分两半互相反向 |
| `significance_unstable` | 全样本显著，但 >50% 的切分只有一个半研究显著 |
| `confounded` / `not_evaluable` | 混杂对比 / 配对差值 <4 个或全部相同 |

`bootstrap_diagnostics` 逐对比裁决：`adequate`（相对 MC 误差 ≤5%）
/ `increase_b`（附 `recommended_b` = ⌈B·(rel/target)²⌉，上限 1e6）。

阈值（5%、50%、5%）是本仓库的约定值，随结果一起落盘
（`_DIRECTION_UNSTABLE_SHARE` / `_SIGNIFICANCE_UNSTABLE_SHARE` /
`_TARGET_REL_MC_SE`），便于复核与调整。

## 4. 分析计划覆盖审计扩到 21 维

- 新增维度 `seed_stability`（种子抽样稳定性）与
  `resampling_adequacy`（重分充分性），均为 **minor** 级：缺失时
  不改变结论强度分级（与 `multiverse` / `type_sm_error` 同口径），
  但缺口、证据与补救动作（`--seed-stability` / `--bootstrap-diagnostics`
  重跑）会进入覆盖表与待办清单；
- 显式开启但不可用时如实判 `not_evaluable` 并给出原因，不把
  「请求过」当成「做成了」；
- 终端覆盖汇总的计数从 19 项变为 21 项。

## 5. 口径声明与解读边界

- 两个诊断都是**描述性证据**：不进入任何 p 值家族，不改变显著性/
  等价性判定，也不是新实验的重复概率（后者属功效/预测区间口径——
  预测区间本身是本诊断的一部分，但它是「单次新种子」的分布，不是
  「整批复跑」的分布）；
- 对半切分只在「这批种子内部」重排，估计的是**给定种子总体的抽样
  敏感性**；种子间若存在共享随机性（如相同初始化流），切分会低估
  不稳定性，此时结论应保守解读；
- 半研究 t 检验用未校正的 α=0.05（描述性口径），不可与主判定的
  Holm 校正混读；
- bootstrap 充分性只量化**重分噪声**；percentile 区间对偏态分布
  还有与 B 无关的系统偏差（BCa 未实现），诊断不修复它，只保证
  「同一份数据重复重分不会得到明显不同的区间」；
- 混杂对比不可归因，两个诊断都直接排除并单独列出，不冒充证据。

## 6. 实现位置与测试

- 实现：`exp/analysis/seed_stability.py`（独立可导入，ruff/mypy
  检查），由 `exp/mainflow/part_000.py` 接线；Markdown/CSV 集成在
  `exp/part_036_checks.py`（最小增量改动，列名只增不改）；
- 覆盖审计：`exp/analysis/plan_coverage.py` 新增两个维度函数并进
  `analysis_plan_coverage` 组装列表；
- 回归测试：`tests/_core_SeedStabilityTests.py`（40 项：选项校验、
  穷举计数、方向/显著性不稳检出、预测区间 √(n+1) 关系、翻转概率、
  bootstrap 充分性增大 B 的检出与建议、确定性、覆盖维度三态、
  Markdown/CSV 集成、CLI 接线），已注册进 `tests/test_core.py`。

## 7. 建议的使用姿势

- 确证实验解盲后的最终分析：两个诊断与 `--multiverse-analysis`
  一起开启，把「种子抽样稳定性」与「重分充分性」两节随报告归档；
- `direction_unstable` / `significance_unstable` 出现时，行动建议
  是**扩种子**而不是解释显著性——这与覆盖审计 `power` 维度的
  `add_seeds` 建议一致；
- `increase_b` 出现时，把 `recommended_b` 写进预注册的分析计划
  （重分次数属于分析口径，应在训练前声明），下轮分析按建议值执行。
