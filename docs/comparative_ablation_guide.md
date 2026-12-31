# Comparative ablation guide for SMELT-ISR

On the existing SMELT-ISR base, this guide clarifies four aspects of
research best practice: controlled comparisons, full-factorial ablations,
statistical reliability, and compute accounting. It supplements the README
and does not change the `.github` CI configuration or the positions of
other documents.

## 相关文档

- [实验确证协议](experiment_protocol.md) —— 冻结→预注册→运行→统一解封流程
- [实验设计与准备](design_preparation.md) —— 先验功效、随机化区组、设计计划
- [论文复现口径](paper_reproduction.md) —— arXiv:2609.01343v1 复现边界与预设

## 1. 受控变量对比的硬门

### 1.1 必声明因子与禁止混淆因子
- 默认可自由变化的实验因子：`mode, k1, k2, loop_depth, balance_coef, seed, dense_fnn_hidden`（`loop_depth` 只在 `mode=smelt` 下可偏离默认值 2）。
- 其余任何协议项必须逐项一致：优化器（AdamW betas/eps）、学习率策略（schedule/warmup）、训练步数、warmup、weight decay、梯度裁剪、batch size、数据增强、数据指纹与逐 split 内容指纹、模型结构、评估窗口、模型选型口径、AMP dtype、设备类型、梯度检查点、torch.compile 等。
- `--compare` 会自动核对 `comparison_protocol`；未在 `--compare-factors` 声明的差异会以 `[violation]` 标记并阻断主指数声称。

### 1.2 基线合理性守卫
对比前必须通过稻草人守卫：
- 神经基线主指标 > 无上下文 unigram 参考；
- 不劣于调优好的字节级 n-gram 统计基线（`--suite-baseline-tuning`，val 上网格调优，记录 `baseline_tuning` 来源）；
- 种子数 ≥3；
- 假设预注册：`--hypothesis`、`--rq`、`--primary-metric`、`--hypothesis-direction`、`--hypothesis-min-effect`、`--hypothesis-baseline`。
未通过的对比会以 `[straw-man]` 标记，前进需先调强基线。

## 2. 全因子消融完整性

### 2.1 消融设计
延迟合并 × 均衡损失构成 (1+N)×2 全因子：
- 对照：`local_base`（立即合并，等专家计算量）
- 机制对照：`local_base_k2`（只改变合并时机，第二轮宽度仍为 k2）
- 方法臂：A（局部延迟合并）、B（全局延迟合并）
- B 专用对照：`B_early`（分支数/Attention/MoE 执行次数与 B 完全相同，只改变合并位置）
- 均衡损失：`balance_coef=0` 关闭，开启臂取 `--balance-coef`（默认 0.01）。

默认覆盖 A 与 B，缺失任一方案会被 `ablation_coverage` 列为 `missing_cells`。机制对照臂（`local_base_k2` / `B_early`）不是默认单元，需显式加 `--ablation-mechanism-controls`（见 2.3）；不加时 `--suite-ablation` 仍可运行（探索性全因子），但组件判定会把延迟合并的归因判为 `blocked`，不能宣称「延迟合并机制本身有用」。

### 2.2 结构混杂检查
消融单元内必须保持：
- `k1/k2/top_k/residual_scale` 恒定，否则主效应混入分支几何/路由宽度/残差缩放；
- 开启臂 `balance_coef` 必须唯一，多个正值会被视为 `confounded_designs`；
- `k1*k2 > n_experts` 时第二轮宽度会被截断，`local_base` 与 A 的等计算量假设不再严格，需在报告中显式标记。

`--suite-ablation --ablation-modes A B --seeds 42 43 44 45 46 47` 生成六格完整设计；机制对照臂需另加 `--ablation-mechanism-controls`（见 2.3）。

### 2.3 单因素机制对照（延迟合并归因的报告级硬门）
(1+N)×2 消融里的 `A`/`B` vs `local_base` 是**多因素**对比：合并时机/位置之外，第二轮路由宽度、专家复用方式与分支数也同时变化。主效应显著只能说明「这套配置整体更好」，不能说明「延迟合并机制本身有用」。要把收益归因到延迟合并，必须有只改一个因子的对照臂：

| 方案 | 机制对照 | 唯一变化的因子 |
|---|---|---|
| A（局部延迟合并） | `local_base_k2` | 合并时机（第二轮后合并 → 第一轮后立即合并） |
| B（全局延迟合并） | `B_early` | 合并位置（第二轮后合并 → 第一轮后提前合并再复制回 k1 分支） |

报告口径：
- `mechanism_control_report` 逐方案给出状态：`supported`（**所有可检验档位**都校正后显著且延迟合并更好）、`contradicted`（显著更差）、`partial`（档位之间不一致：有档位支持但其余不显著/变差，或有档位落在预注册等价界内，或有档位种子不足）、`not_supported`（无支持证据，含「全部落在等价界内」）、`missing_control`（运行集里没有对照臂）、`no_control_defined`（该方案没登记对照）、`confounded`（对照臂存在，但两臂除被检验因子外还有差异）、`unverifiable`（一侧缺协议记录，无法核对两臂是否只差一个因子）、`insufficient_data`（对照臂没有可用运行）、`insufficient_seeds`（共同种子不足）。
- **档位一致性是硬要求**：逐档证据只有一档显著时不能宣称机制在所有设置下有用——`evidence.counts` 给出可检验/支持/变差/等价/不显著/种子不足的档位计数，`evidence.levels` 给出逐档判定（`classification` ∈ `supports` / `harms` / `equivalent` / `null` / `insufficient_seeds`）。
- **实质等价优先于统计显著**：统计显著但落在预注册等价界内（TOST 校正后成立）的对比不算支持证据——否则极小幅度的「显著改进」会被包装成机制有效。
- **机制自身的 2×2 因子效应**：每个方案的 `factorial` 字段给出「延迟合并方案 vs 机制对照 × 均衡档」的机制主效应（跨均衡档平均）、两个简单效应与「机制 × 均衡开关」交互，四条检验在同一家族内做 Holm 校正（实现见 `exp/analysis/mechanism_factorial.py`）。它回答逐档对比回答不了的问题：机制是普遍有效，还是只在某一档成立。机制主效应未达校正后显著、或交互显著时，报告会点名「逐档支持可能只来自单一档位」「机制只在部分档位成立」。
- 单因素核对是逐「可比单元对」做的：先按分组键对齐方案臂与对照臂，再逐项核对两臂的 `comparison_protocol`（除 `mode` 外的全部协议项，含 `k1/k2/balance_coef/lr/训练步数` 等）。因为 `--compare-factors` 声明的因子默认不受受控变量检查约束，`k1/k2/balance_coef` 之间的差异只能在这里被拦住：协议项实际不同 → 该对比判 `confounded` 并在 `confounded_pairs` 里点名差异键；一侧缺协议记录 → 判 `unverifiable`；两臂该因子的水平没有交集（例如 A 的 `k2=4`、对照 `k2=2`）→ 判 `confounded` 并在 `unmatched_levels` 里点名因子。
- 报告顶层给出 `single_factor_verified`（所有方案的单因素核对是否都通过）与 `single_factor_check` 汇总；只要有方案未通过，组件判定不会宣称延迟合并的收益可归因到机制本身。
- 机制对照自成一个 Holm/BH 家族（不与全体两两对比混family），但每个对比仍要求「除被检验因子外其余受控变量逐项一致」。
- `ablation_coverage` 单独记账机制对照臂：`mechanism_controls` 给出每个方案的对照臂、两档的种子对齐（`n_common_seeds`）与缺档 `missing_control_levels`；`mechanism_missing_cells` 列出缺失的对照单元（如 `local_base_k2/b=on`），并进入 `blockers`——只跑了一半的对照臂不能当作完整的两档证据。
- 组件级判定（`ablation_component_verdicts`）会把延迟合并方案的门控接到该状态上：缺对照、对照被混杂/无法核对/数据或种子不足 → 该组件判为 `blocked` 并进入 `blockers`；对照反向 → 判为 `contradicted`；对照支持 → 组件结论不再受此阻断。**没有单因素对照时，不得宣称「延迟合并方案 A/B 各自有用」。**
- 缺对照不是「机制无效」，只是归因未就绪：先补跑对照臂，不要用多因素主效应代替。

运行方式（对照臂与消融同 seed、同 balance 两档，保证对照是单因素）：
```bash
python experiment.py --data corpus.txt --out runs/rq1 \
  --seeds 42 43 44 45 46 47 \
  --suite-ablation --ablation-modes A B --ablation-mechanism-controls \
  --common-step 2000 --budget-match smelt \
  --primary-metric val_loss --hypothesis "延迟合并改善验证损失" \
  --hypothesis-direction decrease --hypothesis-min-effect 0.02 \
  --hypothesis-baseline smelt --rq RQ1
```
- `--ablation-mechanism-controls` 是**显式 opt-in**：默认消融套件不变（避免家族规模与种子门槛被无意抬高）；CLI 不会因为缺少它而拒绝 `--suite-ablation`，缺对照臂时由报告层把机制归因判为 `blocked`。
- 开启后计划单元从 3 模式 × 2 档 = 6 臂变成 5 模式 × 2 档 = 10 臂；对照臂必须写进预注册声明的模式集合，否则预注册覆盖检查会拒绝该次分析。
- 对照臂进入运行集后，探索性「全体两两对比」的家族规模从 15 升到 45，`--plan-design` 给出的保守所需种子数随之上升（稳健双检验下限约 11 个种子）；预先指定并分别校正的是 2×2 因子家族（每方案 7 个检验）、机制家族（每方案 2 个水平）与机制因子家族（每方案 4 个检验：主效应、两个简单效应、交互）。

### 2.4 计算量口径
- 使用 `--budget-match smelt` 检查完整计算图：Attention 执行次数 + MoE assignment + 路由。
- 报告解析 FLOPs 与实测比例，默认容差 10%，论文级要求 <4%。
- 成本倍数 ≥1.5× 的显著涨点会被标记 `[efficiency-flag]`，需评估性价比。

### 2.5 数据处理维度的消融（`--suite-cleaning-ablation`）
消融的对象不限于模型组件：训练集清洗（去重 / 共享块 / 近重复 /
损坏与退化剔除）对下游指标的因果贡献同样需要实验检验，而不是
只靠删除偏差审计与先验断言。`--suite-cleaning-ablation` 对当前
命令行启用的清洗运行**坐标式单因子消融**：

- 臂：`noclean`（全部关闭，参照）/ `full`（按命令行声明）/
  每种已启用清洗的 `{kind}_only` 单因子臂；只启用一种清洗时
  `full` 兼任该清洗的单因子臂，不重复训练；
- 近重复阈值/shingle 长度在所有臂显式同值（受控常量）；
  `clean_train_against_test` 是跨 split 清洗的读取范围修饰符，
  随引用它的臂保持一致、只在 `noclean` 臂剥离；
- 报告 `<out>/cleaning_ablation.json`：每臂 Mean±Std 与实际删除量
  （`dropped_train_bytes` / `dropped_bytes_by_reason`，从各运行
  final 记录回读）、计划内对比（`full − noclean` 与每个
  `{kind}_only − noclean`，按种子配对 t + Wilcoxon + Holm 家族
  校正）、受控变量核对；
- 约束与硬门：与其它套件互斥、需要 `--seeds` ≥3、至少启用一种
  清洗、强制 `--hypothesis`；`--compare-factors` 被拒绝（分组因子
  由计划自动声明：变化的清洗开关 + 逐 split/有效训练集指纹）；
  **不适用 `--preregistration`**（处理正是 `data.cleaning` 本身，
  设计冻结由 `design_plan.json` 承担）；
- 解读纪律：边际效应在删除字节高度重叠时不可相加；「不显著且
  未等价」既不支持清洗有益、也不支持删除清洗步骤——必须与
  `data_audit.deletion_bias` 和效应量一并解读。

```bash
python experiment.py --data corpus.txt --out runs/cleaning_ablation \
  --seeds 42 43 44 45 46 47 \
  --suite-cleaning-ablation \
  --deduplicate-train-groups --drop-train-near-duplicate-groups \
  --near-duplicate-threshold 0.9 --group-separator '<|doc|>' \
  --common-step 2000 --steps 2000 \
  --compare-metric val_loss_at_common_step \
  --hypothesis "近重复清洗在阈值 0.9 下改善验证损失" --rq RQ-data
```

### 2.6 循环深度 r 的剂量-响应消融（`--loop-depth`）

SMELT 的核心机制是「middle 区域循环 r 次、循环内残差按 1/r 缩放」，
但论文只报告了 r=2。**没有 r 的剂量-响应数据，就无法回答「循环两次
是甜点还是任意选择」**：收益可能随 r 单调增长、饱和，也可能反转。
`Config.loop_depth`（CLI `--loop-depth`，默认 2，仅 `mode=smelt`
可改，上限 16）把这个维度纳入消融空间，并配套三个硬门：

- **r=1 位级对照**：`smelt @ r=1` 与 `base` 在同种子、同初始化下
  **逐位相等**（middle 只执行一次、paper 口径下 1/1 缩放退化为
  `residual_scale`）。它把「未循环基线」从另一个 mode 标签变成
  同一模式的退化档位，排除 mode 标签本身携带的任何实现差异。
  该等价性由自测与 `LoopDepthAblationTests` 逐位核对。
- **预算匹配是硬门**：每 token FLOPs 随 r 线性放大
  （`pre + r·middle + post`），跨 r 档比较前必须用
  `--budget-match smelt` 核对，或对高 r 档缩小 `expert_hidden`/
  `n_experts` 补偿。报告 `analytic_flops_breakdown` 会随 r 更新。
- **1/r 残差口径 × r 的交互**：`residual_scaling=paper`（1/r）下
  循环总贡献近似常数，r 的剂量响应回答「更多计算遍数」；
  `residual_scaling=global` 下循环总贡献随 r 线性增长，r 的剂量
  响应把「更多遍数」与「更强的有效残差」混在一起。两种口径下
  同一条 r 曲线的含义不同，**不得跨口径合并或互推**；要归因
  「循环深度本身」，至少跑 `r∈{2,3} × {paper, global}` 的 2×2，
  交互显著时按档分别报告。

执行方式：各 r 档是独立运行（同 seed 集、同 `residual_scaling`、
同数据指纹），`--compare` 按 `loop_depth` 分组聚合（它已在
默认 `--compare-factors` 中）：

```bash
# 每档一个 out 目录；r=1 档同时等价于 base，可作对照锚点
python experiment.py --data corpus.txt --out runs/loop_r1 \
  --mode smelt --loop-depth 1 --seeds 42 43 44 45 46 47 \
  --steps 2000 --budget-match smelt --hypothesis "r=1 档位" --rq RQ-loop
python experiment.py --data corpus.txt --out runs/loop_r2 \
  --mode smelt --loop-depth 2 --seeds 42 43 44 45 46 47 \
  --steps 2000 --budget-match smelt --hypothesis "r=2 档位" --rq RQ-loop
python experiment.py --data corpus.txt --out runs/loop_r3 \
  --mode smelt --loop-depth 3 --seeds 42 43 44 45 46 47 \
  --steps 2000 --budget-match smelt --hypothesis "r=3 档位" --rq RQ-loop

# 只读汇总：按 loop_depth 分组，受控变量核对其余协议项
python experiment.py --compare runs/loop_r1/* runs/loop_r2/* runs/loop_r3/* \
  --compare-baseline smelt --compare-metric val_loss_at_common_step \
  --compare-report runs/loop_depth_analysis.json
```

报告口径：

- `comparison_protocol` 记录 `loop_depth`（收窄
  `--compare-factors` 时它退化为受控变量，两个 smelt 运行
  只差 r 也会被点名）；
- 档位间差异超过预注册 `--hypothesis-min-effect` 且 Holm 校正后
  显著才可声称「r 增深有益/有害」；落在 TOST 等价界内的档位差
  应报告「对 r 不敏感」，这是复现决策里有用的结论而不是失败；
- RQ3/RQ4 路由诊断的两轮 Jaccard 只覆盖 round1/round2，
  `routing.json` 在 r≠2 时会显式提示覆盖范围；
- `--paper-cell` 预设固定 r=2 并拒绝显式 `--loop-depth` 覆盖，
  保证论文复现配置不会被消融值静默替换。

## 3. 统计可靠性

### 3.1 种子与功效
- 关键实验至少 6 个种子（稳健双检验下限）；3~5 个仅支持 t 检验。
- `--seeds` 自动给出 Mean ± Std、配对/Welch t、Cohen's d / Hedges g、Holm 校正、80% 功效 MDE、TOST 等价性、所需种子数。
- 伪重复检测：同一 seed 多次运行折叠为一个观测；`pseudo_replication` 记录组内差异。

### 3.2 选型偏差与共同步数
- 默认共同步数取各运行最后验证步最小值，数据依赖且有偏。正式对比必须预注册 `--common-step STEP`。
- 同时报告 `final`、`val_loss_at_common_step`、`val_loss_curve_mean_to_common_step` 三个口径，防止把早期下降误读为最终质量。
- `val_loss_curve_mean_to_common_step` 用于 RQ1 收敛速度，需与端点一起解读。

### 3.3 脆弱性与功效
- 报告符号翻转所需种子数、leave-one-out 稳定性、失败率/脱落率。
- 失败运行不进入均值，但计入 `planned_runs/failed_runs/failure_rate`；失败率必须与成功条件一起解读。

### 3.4 跨臂择优的选择膨胀（winner's curse 审计）
「跑 K 个变体、报告与基线相比最好的那一个」是常见报告方式，
但 Holm 家族校正只保护**预注册的固定检验家族**，不量化「臂间
择优」本身对报告效应的抬高。凡报告中出现「最优变体」而 K ≥ 2
（尤其 K 是看完结果后确定的），必须补做择优膨胀审计
（`scripts/analyze_selection.py --from-json <comparison_analysis.json>`，
详见 [cli_reference.md](cli_reference.md) §12.1）：

- `p_select`（选择校正 p）：在「K 个臂均为纯噪声」的整行符号翻转
  零分布下，观测最优效应的罕见程度。`p_select > 0.05` 时
  （verdict = `explained_by_selection`），最优臂的差距可能只是挑
  出来的，不能按真实效应报告；
- 膨胀因子：观测最优 / 纯择优期望。≥1.5× 时点估计应按 Type M
  口径折扣解读；
- 赢家稳定性：种子 bootstrap 下最优臂出现频率。verdict =
  `winner_unstable` 时应报告全体臂而不是单点冠军；
- 预注册了固定检验家族的确证结论不受影响——本审计针对的是
  **探索性择优**（先看结果再决定报告哪个臂）的情形。

## 4. 路由诊断与功能干预

RQ3/RQ4 不能仅凭利用率：
- 每个 Jaccard 必须同时报告均匀随机与边际负载保持的机会水平、lift 与 adjusted 重合度。
- `--routing-interventions` 执行路由打乱与逐专家屏蔽，记录损失上升与 `importance_cv`，从利用率推进到功能干预证据。
- 结果写入 `routing.json` 与 `routing_interventions.json`，并进入 `--compare` 的可对比指标集。

## 5. 推荐执行流程

```bash
# 1. 试点估算方差与脱落率
python experiment.py --data corpus.txt --out runs/pilot \
  --seeds 42 43 44 --suite-modes smelt local_base A B \
  --steps 2000 --design-pilot-runs runs/pilot

# 2. 预注册并冻结代码
# 生成 design_plan.json，冻结 commit，写入 preregistration.json

# 3. 全因子消融（6 种子，预算匹配，固定共同步数）
# --ablation-mechanism-controls 会额外跑 local_base_k2 / B_early
# 两个只改合并时机/位置的对照臂；没有它们，延迟合并的收益
# 只能算多因素差异，不能归因到机制本身
python experiment.py --data corpus.txt --out runs/rq1 \
  --seeds 42 43 44 45 46 47 \
  --suite-ablation --ablation-modes A B \
  --ablation-mechanism-controls \
  --common-step 2000 --budget-match smelt \
  --primary-metric val_loss --hypothesis "延迟合并改善验证损失" \
  --hypothesis-direction decrease --hypothesis-min-effect 0.02 \
  --hypothesis-baseline smelt --rq RQ1

# 4. 只读汇总与统计检验
python experiment.py --compare runs/rq1/* --compare-baseline smelt \
  --compare-metric val_loss_at_common_step \
  --compare-report runs/rq1/comparison_analysis.json

# 5. 循环深度剂量-响应消融（可选，见 2.6 节；smelt @ r=1 与 base
#    位级等价，r>2 档必须逐档 --budget-match 核对等计算量）
python experiment.py --data corpus.txt --out runs/loop_r3 \
  --mode smelt --loop-depth 3 --seeds 42 43 44 45 46 47 \
  --steps 2000 --budget-match smelt \
  --hypothesis "r=3 相对 r=2 的验证损失变化" --rq RQ-loop
```

## 6. 输出与审计

每次运行生成：
- `config.json`：完整配置、数据指纹、comparison_protocol、paper_fidelity、routing_analysis、sanity_check。
- `metrics.jsonl`：训练/验证曲线、final、唯一一次 test。
- `comparison_analysis.json`：受控变量检查、Mean±Std、显著性、MDE/TOST、消融覆盖、单因素机制对照、效率与脆弱性。

归档前运行：
```bash
python experiment.py --write-manifest runs/rq1
python experiment.py --verify-manifest runs/rq1 --verify-manifest-strict
python experiment.py --audit-run runs/rq1 --audit-strict
```

遵循以上清单，对比实验与消融的结论可避免混淆、功效不足与选型偏差的常见陷阱。
