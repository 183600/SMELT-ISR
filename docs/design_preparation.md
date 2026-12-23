# 实验设计与准备（先验功效、随机化区组、设计计划）

本文件说明训练开始前应完成的三个设计动作：

1. **先验功效分析**：基于预期种子间波动、最小有意义效应与预期脱落率，判断计划种子数是否足够，并报告计划可用种子数下的实际功效与最小可检出效应（MDE）。若研究主张「无实质差异」，需额外检查 TOST 在预注册等价界内的功效（见 2.2 节）。已有试点/先前运行时，需用观测到的配对差值标准差与脱落率校准声明值（见 2.3 节）。
2. **随机化/平衡完整区组**：将“哪个臂先跑”从便利顺序改为预先声明的顺序，避免机器热漂移、负载漂移与处理效应混杂。
3. **设计计划冻结**：把运行清单、执行顺序、位置/一阶 carryover 平衡、功效、试点证据与预算写入 `design_plan.json`，子进程开跑前逐项核对。功效需求与申报算力预算冲突时，先按预算约束下的设计协商（2.7 节）重新谈判——申报更多算力、重新设计或在新预注册中显式承认功效不足——不允许砍种子后沿用同一份预注册。

这三项都属于**准备阶段**，与训练后的显著性检验、等价性检验和
脆弱性分析互补。它们不能替研究者保证结论正确，但能避免几类
常见、无法在分析阶段补救的设计错误：功效不足、顺序混杂、
先验噪声被低估与运行脱落造成的有效样本量不足。

## 相关文档

- [实验确证协议](experiment_protocol.md) —— 冻结→预注册→运行→统一解封流程
- [对比实验与消融指南](comparative_ablation_guide.md) —— 受控变量、全因子消融、统计可靠性
- [论文复现口径](paper_reproduction.md) —— arXiv:2609.01343v1 复现边界与预设

## 1. 先做设计预检，不烧算力

```bash
python experiment.py \
  --data corpus.txt --out runs/confirm-design \
  --seeds 42 43 44 45 46 47 48 \
  --suite-modes smelt local_base local_base_k2 A B B_early \
  --run-order counterbalanced --run-order-seed 20261022 \
  --plan-design \
  --hypothesis "延迟合并在完整计算图匹配下改善验证损失"
```

`--plan-design` 只生成并打印计划，**不加载数据、不训练**：

- 每个运行单元的 label / mode / seed / balance 系数；
- 执行顺序、种子区组与区组内位置，以及位置/一阶 carryover
  平衡审计（`order_balance`：每个处理在各位置上的计数与最大
  极差，以及 `carryover` 有序相邻处理对的覆盖与计数极差）；
- `design_plan.json` 的规范化指纹 `plan_id`；
- 失败策略 `failure_policy`（默认 `continue`；可用
  `--sweep-stop-on-failure` 冻结为 `stop`）；
- 先验功效（若预注册文件提供 `power` 块），包括按预期脱落率
  折算的可用种子数、实际功效、MDE 与 sd 敏感性；`planned_contrasts`
  声明与实际计划推断的对比类型会取并集，逐项给出 `contrast_power`
  与最吃种子的 `binding_contrast`（消融通常是 `interaction`）；
- 解析 token 预算（`steps × batch_size × seq_len × 运行数`，
  不含评估/重算/优化器开销，也不是墙钟时间）。

确认计划后，再冻结代码、提交预注册文件并正式运行。正式套件
会重新生成同一份计划（同一 `--run-order-seed` 得到同一顺序），
子进程再核对计划指纹与自己的分配。

## 2. 先验功效（preregistration 的 `power` 块）

只要求「至少 3 个种子」只能保证 t 检验在数学上可算，不能保证
它能检出预注册的最小效应。`power` 块把预期噪声也写死：

```json
{
  "expected_seed_sd_relative": 0.02,
  "target_power": 0.8,
  "alpha": 0.05,
  "planned_comparisons": 5,
  "expected_attrition_rate": 0.1,
  "underpowered_acknowledged": false
}
```

若设计是 `--suite-ablation`，建议显式写
`"planned_contrasts": ["pairwise", "main", "interaction", "simple"]`：
交互的方差是两两对比的 2 倍，所需种子数也更高；只声明
`pairwise` 会在设计计划阶段被实际计划推断出的 `interaction`
覆盖，从而可能在开跑前被功效硬门拒绝。

字段语义：

| 字段 | 必填 | 含义 |
|---|---|---|
| `expected_seed_sd_relative` | 是 | 预期**两格配对差值**的种子间标准差，相对对照臂均值（0.02 = 2%）；若只有单配置跨种子的标准差 σ_cell，配对差值通常不超过 √2·σ_cell，应乘 √2 或直接用配对差值估计，否则会低估所需种子 |
| `target_power` | 是 | 目标功效水平，默认 0.80（80%） |
| `alpha` | 是 | 显著性水平，默认 0.05； Holm 校正后的家族内 α 为 α/m |
| `planned_comparisons` | 是 | 计划进行的对比数量，用于 Holm 校正的家族规模 m |
| `expected_attrition_rate` | 否 | 预期的运行脱落率，取值范围 [0,1)。按 `ceil(required_seeds/(1-r))` 折算启动种子数，`floor(planned_seeds×(1-r))` 给出可用种子数。未声明时默认 0，意味着不预期脱落 |
| `underpowered_acknowledged` | 否 | 是否承认计划可能功效不足；若为 true，开跑时不因种子不足而拒绝，而是在报告中标记 |
| `target_power` | 是 | 目标功效，惯例 0.8 |
| `alpha` | 是 | 未校正的家族错误率，惯例 0.05 |
| `planned_comparisons` | 否 | 检验家族规模，默认等于 `comparisons` 数量；**不得小于**它（低报会高估功效） |
| `planned_contrasts` | 否 | 计划主张的对比类型数组，可选 `pairwise` / `simple` / `main` / `interaction`，默认 `["pairwise"]`；消融设计应声明 `["pairwise","main","interaction","simple"]` |
| `expected_attrition_rate` | 否 | 预期因 NaN/Inf、数值停止或数据问题而不可用的运行比例（默认 0）；必须在 `[0, 1)` 内 |
| `plan_equivalence` | 否 | 本次研究是否要**主张等价性**（默认 false）。为 true 时必须在预注册顶层声明 `equivalence_margin`，且 `adequate` 同时要求 TOST 功效达标 |
| `underpowered_acknowledged` | 否 | 显式承认功效不足仍要运行（默认 false） |
| `justification` | 条件 | `underpowered_acknowledged=true` 时必填，写明理由 |

计算口径：

- 最小效应与预期标准差都相对基线均值，因此相除后是尺度无关的
  效应量，不需要事先知道基线均值；
- 家族校正用保守的 Bonferroni 下界 `alpha / planned_comparisons`，
  与分析阶段 Holm 首步阈值一致；
- 所需种子数同时受两个约束：
  - 配对 t 检验达到目标功效所需 n（`_seeds_to_detect`）；
  - 精确符号翻转在家族校正下能达到 alpha 所需
    `ceil(log2(2m/alpha))`；
- 取两者较大值作为 `required_seeds`。只主张 t 检验时可单独看
  `required_seeds_for_t`。
- `required_seeds_with_attrition = ceil(required_seeds / (1 - 预期脱落率))`
  才是**启动**种子数；`planned_usable_seeds = floor(计划种子数 ×
  (1 - 预期脱落率))` 是功效公式真正使用的 n。`adequate` 用计划
  启动种子数与 `required_seeds_with_attrition` 比较（等价于要求
  可用种子数 ≥ 所需可用种子数），避免把「计划了 8 个、预计坏
  2 个」当成 8 个独立重复。
- `achieved_power_at_min_effect` 与
  `minimum_detectable_effect_relative` 直接回答「按当前计划，
  即使真实效应等于预注册最小效应，检出概率是多少」「当前设计
  在 80% 功效下最小能检出多大效应」。它们与 `min_effect` 同单位，
  可直接比较。
- `power_sensitivity` 对 `expected_seed_sd_relative` 乘以
  0.5/0.75/1.0/1.25/1.5/2.0 重算所需种子数：先验 sd 本身是估计，
  只报一个 `required_seeds` 会把估计误差藏起来。若 sd 估计偏小
  25% 就需要更多种子，应在冻结前留余量或承认设计脆弱。
  若声明了 `plan_equivalence`，敏感性表的
  `adequate_at_planned_seeds` 同时反映显著性与等价性两类功效。
- 若声明 `power.plan_equivalence: true`，还会计算等价性设计
  字段（见 2.2 节）；`adequate` 不再只看「能否检出最小效应」，
  而要求显著性功效与等价性功效同时达标。

### 2.1 对比类型不同，方差也不同

`expected_seed_sd_relative` 是**两格配对差值**的标准差，不是
任意线性组合的标准差。2×2 消融（L=立即合并对照，M=延迟合并，
balance=off/on）中各对比的方差不同：

| 对比类型 | 线性组合 | 方差（相对两两对比） | SE 乘数 |
|---|---|---|---|
| `pairwise` / `simple` | `M_on − L_on` 等两格差 | 1× | 1 |
| `main` | `½[(M_on−M_off)+(L_on−L_off)]` | 0.5× | 1/√2 |
| `interaction` | `(M_on−M_off)−(L_on−L_off)` | 2× | √2 |

所以**交互的标准误是两两对比的 √2 倍，同样效应下约需 2 倍
种子**；主效应反而只需约一半。只按两两对比算「种子够了」、
却要在结果里解释消融交互，是设计阶段最常见的功效高估。

`power.planned_contrasts` 可显式声明本次研究要主张哪些类型
（默认只声明 `pairwise`）。`--plan-design` 与正式套件还会从
实际运行计划推断：`--suite-ablation` 会估计主效应、交互与
简单效应，因此设计计划把推断类型与声明类型取并集，逐项写入
`contrast_power`，并用最吃种子的类型（`binding_contrast`，
通常是 `interaction`）判定 `adequate`。正式套件在第一个子进程
启动前重新计算；仍不足且未显式承认时直接拒绝，而不是等分析
阶段再说「交互不显著」。

种子数不足时**默认拒绝启动预注册运行**，错误信息给出所需启动
种子数（含脱落折算）、最吃种子的对比类型与两个口径。确需在
功效不足的设计上探索时，必须显式写 `underpowered_acknowledged:
true` 与 `justification`；该承认会随 `config.json` 的
`preregistration.power` 落盘，分析报告不能把它改写成「计划足够」。

注意：`required_seeds` 把声明的预期标准差当作真实 sigma；它本身
也是估计，规划时应留余量。`adequate=true` 只表示「在声明效应下
有目标功效」，不保证真实效应一定达到最小有意义效应。预期脱落率
也只能来自试点或历史数据，不能用本轮结果事后反推。

### 2.2 等价性主张也要先验功效

「不显著 ≠ 等价」不仅是一句分析阶段的提醒，也是设计阶段
必须回答的问题：在预注册等价界内主张「无实质差异」，需
要足够的精度。等价性检验（TOST）在真实差异为零时的功效
取决于 `margin / se`；界越窄、种子间波动越大，所需种子越
多。只在分析阶段做 TOST、却从不检查其功效，会把「设计
根本不可能主张等价」误读成「数据不支持等价」。

声明方式：

```json
"equivalence_margin": 0.01,
"power": {
  "expected_seed_sd_relative": 0.005,
  "target_power": 0.8,
  "alpha": 0.05,
  "planned_comparisons": 5,
  "plan_equivalence": true
}
```

- `equivalence_margin` 必须在**预注册顶层**显式给出；
  `--equivalence-margin` 的命令行默认值不能代替训练前声明。
- `equivalence_margin` 不能大于 `min_effect`：等价界是「视为
  可忽略的最大差异」，`min_effect` 是「最小有意义差异」；若前者
  更宽，就存在一个同时被判定为「有意义」和「可忽略」的效应
  区间，显著性与等价性两种主张会互相矛盾。边界相等可以接受
  （只是边界点重合），但训练前就应固定，不能为了提高 TOST
  功效把等价界放宽到超过 `min_effect`。
- `plan_equivalence=true` 时，`adequate` 同时要求：
  1）在声明的最小效应下有目标显著性功效；2）若真实差异
  为零，在声明界内有目标 TOST 功效。任一不足且未显式
  `underpowered_acknowledged`，预注册入口与正式套件都会
  在开跑前拒绝。
- 只把 TOST 作为探索性结果时保持 `plan_equivalence=false`
  或不写该字段；报告仍会给出信息性的等价性功效，但不改变
  显著性功效的判定。

每个对比类型都会按自己的方差乘数计算等价性字段：

| 字段 | 含义 |
|---|---|
| `equivalence_power_at_null_difference` | 计划可用种子下、真实差异为零时的 TOST 功效 |
| `required_seeds_for_equivalence` | 达到目标 TOST 功效所需的可用配对数 |
| `required_seeds_for_equivalence_with_attrition` | 按预期脱落率折算后的启动种子数 |
| `equivalence_margin_for_target_power` | 当前精度在目标功效下能支持的最小等价界 |
| `equivalence_adequate` | 该对比类型的等价性设计是否足够 |

顶层 `equivalence` 块按最吃种子的对比类型汇总，并记录
`binding_contrast` 与 `claim_planned`。若
`equivalence_margin_for_target_power` 大于声明的
`equivalence_margin`，说明当前种子数精度不足；正确反应是
**增加种子**，而不是事后放宽等价界。等价界越宽越容易
「制造」等价结论，因此它和 `min_effect` 一样必须在训练前
固定，并随 `config.json` 的 `preregistration.power` 落盘。

注意：这里的功效按真实差异为零计算，是「若确实无实质差异，
能否在界内主张等价」的概率；它不保证真实差异为零，也不
替代分析阶段的 TOST 与 `equivalence_margin_needed`。若真实
差异非零但仍在界内，TOST 功效通常低于该规划值，应留余量。

### 2.3 用试点运行校准先验 sd 与脱落率

`power.expected_seed_sd_relative` 与
`power.expected_attrition_rate` 都是**研究者声明值**。声明得
太小会让任何种子数看起来都「足够」，这是先验功效率最容易
被事后反向拟合的入口。若已经有试点、预实验或先前研究留下的
运行目录，应在冻结前用它们校准，而不是只凭直觉填写：

```bash
python experiment.py \
  --data corpus.txt --out runs/confirm-design \
  --preregistration preregistration.json \
  --seeds 42 43 44 45 46 47 48 \
  --suite-modes smelt local_base local_base_k2 A B B_early \
  --common-step 20000 \
  --design-pilot-runs runs/pilot_* \
  --plan-design
```

`--design-pilot-runs` 接受一个或多个**已完成的运行目录**，
读取其 `config.json` 与 `metrics.jsonl`（不读取 test），并：

1. **按处理单元分组**：结构轴（mode、balance_coef、k1、k2、
   top_k、dense_fnn_hidden 等）相同、seed 不同的运行属于同一
   单元；同一单元内重复 seed 按一个独立观测折叠并告警。
2. **估计配对差值 sd**：对每一对处理单元，取共同 seed 上的
   指标差值，计算样本 sd（ddof=1）。只有共同 seed 不少于
   3 个的单元对才进入「可评估」集合；`observed` 取所有可
   评估单元对的最大值，相对化时分母取两单元均值中较小者
   （都取保守方向）。因此交互等方差更大的对比不会被两两
   对比的较小 sd 掩盖。
3. **估计脱落率**：数值失败或缺少该指标的 seed 记为不可用；
   按处理单元分别计算 `n_failed / n_attempted`，`observed`
   取各单元最大值，而不是总体平均——某个臂更容易崩掉时，
   总体平均会把它稀释。
4. **对照声明值**：若观测 sd/脱落率高于预注册声明，设计计划
   会把有效功效输入**单向上调**到观测值并强制重算
   `required_seeds_with_attrition`、实际功效与 MDE；不会因为
   一次小样本试点观测更小就反过来放宽预注册假设。
5. **仍不足则拒跑**：重算后功效仍不足且没有
   `underpowered_acknowledged` / `--allow-underpowered` 时，
   正式套件在第一个子进程前拒绝启动；`--plan-design` 会打印
   `[design][pilot]` 摘要与 `[warn]`，完整证据写入
   `design_plan.json`，供冻结前调整种子数或重新设计。

证据写入 `design_plan.json` 的 `pilot_evidence`（schema
`smelt-isr/design-pilot/v1`），并被 `plan_id` 覆盖：字段包括
`metric`、`metric_annotation`（共同步数、是否数据依赖）、
`cells`（各单元 seed 值、均值、单元内 sd、脱落率）、`pairs`
（各单元对的共同 seed、配对 sd、相对 sd）、`sd_check`、
`attrition_check`、`arm_coverage`（试点是否覆盖计划中的模式）
与 `warnings`。正式运行后再改试点证据会改变 `plan_id`，不能
把「换一批更安静的试点」伪装成同一份设计。

口径与限制：

- 试点指标必须与正式预注册主指标同口径。`*_at_common_step`、
  `val_loss_curve_mean_to_common_step` 与
  `val_loss_at_matched_flops` 会走与正式分析相同的派生逻辑；
  其它指标直接读运行记录。**没有固定 `--common-step` 时，
  共同步数由观测端点决定**，sd 估计会依赖试点曲线长度；正式
  设计应固定步数后重算。
- 失败运行目录必须一并传入。只传成功运行会把脱落率系统性
  低估为 0，这比不传更危险；工具无法从「只给成功目录」的
  输入判断是否漏传。
- 工具不自动核对试点与正式实验的数据指纹、训练预算或代码
  版本是否可比；这些仍由研究者负责。协议不可比时，观测值
  只能作为「下界预警」，不能直接当作目标设计的真实 sigma。
- 试点样本通常很小（每单元 3~6 个 seed），配对 sd 的点估计
  很不稳定；`pilot_evidence` 会明确报告可评估单元对数并提示
  「少于 6 个试点运行」。它不是精确方差估计，也不替代正式
  运行后的 MDE/TOST/脆弱性分析。
- 试点证据只校准**噪声与脱落**，不校准真实效应大小；不能
  因为试点里观测到更大/更小的效应就改预注册 `min_effect`。
- 单向上调只发生在观测值更大时。若试点 sd 明显更小，说明
  你原来的声明可能过于保守；是否调小应由研究者在新一轮
  预注册中显式决定，工具不会自动放宽。

### 2.4 先算试点要多大，再跑试点

试点校准的可靠性由试点规模决定：95% 置信下，n=2 个共同配对
种子的 sd 单侧置信上界是点估计的约 16 倍，n=6 时仍有约 2.1 倍，
n≈34 才能降到 1.25 倍以内。若预注册把
`power.pilot_calibration` 设为 `upper_confidence_bound`，一个
3~6 个运行的试点几乎必然把设计功效输入推高到无法承受；脱落率
的 Clopper-Pearson 上界同理。在跑试点之前就应该知道它需要
多大，而不是跑完一个小试点才发现它的置信上界毫无约束力。

`--plan-design` 在**没有**提供 `--design-pilot-runs` 且预注册
声明了 `power` 块时，会把 `pilot_size_plan` 写进
`design_plan.json` 并打印 `[design][pilot-size]` 摘要：

```bash
python experiment.py \
  --data corpus.txt --out runs/confirm-design \
  --preregistration preregistration.json \
  --seeds 42 43 44 45 46 47 48 \
  --suite-modes smelt local_base local_base_k2 A B B_early \
  --plan-design
```

两个判据：

| 判据 | 问题 | 判定 |
|---|---|---|
| `sd_planning` | n 个共同配对种子下，sd 置信上界乘数 `sqrt(df / chi2_{1-c, df})` 是否 ≤ 容差（默认 1.5） | 每个候选 n 同时按上界口径完整重算所需启动种子数，直接回答「该规模试点的 UCB 会不会把设计推到种子不够」 |
| `attrition_planning` | 每单元 n 个运行、失败数按声明脱落率保守上取整时，Clopper-Pearson 上界折算的启动种子数是否仍在计划内 | 计划没有预留脱落余量时判据不可满足，如实报告而不是放宽公式 |

输出 `recommended_pilot_runs_per_cell`（不低于可评估单元对的
最小共同种子数 3）与 `recommended_total_pilot_runs`（每单元
建议 × 计划处理单元数）；各单元应共享同一批种子，否则单元对
的共同配对数会少于每单元运行数。`pilot_calibration=point` 时
两类上界都不参与设计判定，判据降为信息性并告警；声明为
`upper_confidence_bound` 时 sd 判据是硬约束——试点小于建议
规模就意味着按上界校准后设计可能失效。

口径与限制：

- 建议值基于声明先验与卡方/Clopper-Pearson 上界公式，不是对
  真实 sd/脱落率的保证；试点跑完后仍由 `--design-pilot-runs`
  按单向上调规则校准，失败运行必须一并传入。
- 默认容差 1.5 意味着「若真实 sd 位于试点 UCB，所需种子数约按
  (1.5)² ≈ 2.25 倍准备」；容差是设计选择，应结合计划余量选择
  并在报告中说明。
- 试点规模规划不解决试点与正式协议可比性问题（仍由
  `comparability` 报告核对），也不校准真实效应大小。
- 已有试点证据时设计计划不重复生成该块：不确定性已由
  `pilot_evidence` 的实测 UCB 敏感性表披露。

### 2.5 用蒙特卡洛模拟交叉验证解析功效

解析功效公式（第 2 节）做了两类保守近似：可用种子数按
`floor(planned × (1 − attrition))` 折算（把随机脱落当成确定性
损失），多重校正只用 Holm/Bonferroni 的首步阈值 `alpha/m`
（不模拟 step-down 的完整通过规则）。公式本身也可能有实现
错误，而解析值永远不会与自己交叉验证。`--design-simulate N`
在冻结设计前用同一套声明先验模拟 N 次伪实验，回答三个
解析公式回答不了的问题：

- **零假设 FWER 是否真的被控制**：全部家族成员真实效应为零
  时，Holm step-down 家族层面至少一项显著的比例（经验 FWER）
  应 ≤ alpha。超出 `alpha + 3σ`（σ 为 MC 标准误）说明设计与
  实际分析流程的多重校正口径不一致，冻结前必须先调查；
- **经验功效与解析功效是否一致**：只有目标对比达到最小效应
  （最保守场景）时的经验拒绝率，与解析
  `achieved_power_at_min_effect` 对比。经验值明显**更低**
  （超过 0.05）说明解析口径或先验声明高估了设计；明显更高
  则是随机脱落与 step-down 带来的轻微乐观——解析值仍是
  启动判定口径，不能按模拟值缩水种子数；
- **经验 MDE 是多大**：二分搜索「单效应场景下经验功效达到
  `target_power` 的最小效应」，直接回答「这个设计实际能检出
  多小」。

```bash
python experiment.py \
  --data corpus.txt --out runs/confirm-design \
  --preregistration preregistration.json \
  --seeds 42 43 44 45 46 47 48 \
  --suite-modes smelt local_base local_base_k2 A B B_early \
  --design-simulate 2000 --design-simulation-seed 13 \
  --plan-design
```

模拟模型与解析公式同口径：配对差值 ~ Normal(效应,
sd_contrast²) 时，配对 t 统计量精确服从非中心 t（df = 可用
配对数 − 1），因此直接抽样非中心 t 而不是逐对抽样；脱落按
Binomial(planned, 1 − attrition) 建模且**全家共享同一次抽样**
（一次真实运行失败会同时从所有对比中扣掉该种子——这个
相关性正是解析 floor 口径丢掉的部分）。每个对比类型按自己的
方差乘数（`interaction` 2×、`main` 0.5×）独立模拟。

输出写入 `design_plan.json` 的 `design_simulation` 块
（schema `smelt-isr/design-simulation/v1`），逐对比类型报告
`null_fwer_empirical`、`power_single_effect_empirical`、
`power_all_effects_empirical`（全部成员都达到最小效应的乐观
上界）、`power_delta_vs_analytic`、`empirical_mde_relative` 与
`consistent`；`simulation_consistent=false` 时摘要打印
`[design][simulate][warn]`。块随 `plan_id` 冻结：改模拟次数
或种子 = 换一份设计，必须用新的 `--out` 重新生成。

口径与限制：

- 模拟一致性**不是启动门槛**：`adequate` 仍由解析功效与
  `design_power_gate_error` 判定，模拟只提供交叉验证证据；
- 模拟在声明的正态配对差值模型下执行，不覆盖非正态结果
  分布、跨运行共享漂移与试点 sd 估计误差——这些仍由分析
  阶段诊断（偏度/峰度、Wilcoxon、顺序漂移）与第 2.3 节的
  试点校准负责；
- `N` 的合法区间是 [100, 200000]：更小估计不出可判读的功效，
  更大只增加运行时间（2000 次的 MC 误差约 ±0.02，已足够
  0.05 容差的一致性判定）；种子数按解析公式同样的 1_000_000
  封顶折算；
- 换 `--design-simulation-seed` 只改变 MC 噪声，不改变设计；
  同一份设计必须用同一种子复现模拟结果，看到结果后换种子
  重跑并挑更好看的一次，与挑种子重跑同属选择性报告。

### 2.6 显存可行性预检：开跑前回答「放不放得下」

设计计划已有解析 token 预算与试点外推的墙钟估计，但开跑前
没有任何机制回答「这个配置在训练设备上放不放得下」。显存 OOM
是**配置 × 设备的确定性失败**，不是随机脱落：套件一跑十几个
子进程，某个臂（分支化 Attention 的 B、`--paper-cell` 的大
网格、加大 `--seq-len`/`--batch-size` 后）在计划中途 OOM 会
留下缺格区组、破坏位置/carryover 平衡，并制造「某臂系统性
更容易崩」的差异化失败率——这属于准备阶段就能发现的问题。

`--plan-design` 现在把 `memory_feasibility` 块写进
`training_budget`（随 `plan_id` 冻结）：

```bash
python experiment.py \
  --data corpus.txt --out runs/confirm-design \
  --preregistration preregistration.json \
  --seeds 42 43 44 45 46 47 \
  --suite-modes smelt A B \
  --device-memory-gb 24 \
  --plan-design
```

- **逐处理单元估计**：按完整计算图（`mode_cost_profile` 的
  Attention 执行次数 / MoE pass / 专家 assignment 口径）给出
  每个单元（mode × dense_fnn_hidden，基线调参容量轴逐候选
  分列）单个训练步的峰值显存：参数/梯度/AdamW 状态按 fp32
  精确计，激活按「每次子层执行保存给反向的张量」解析近似并
  乘安全系数（默认 1.25，覆盖分配器碎片与 cuBLAS 工作区）；
  `--grad-checkpoint` 时只按块边界 + 单块重算峰值计。
  `binding_unit` 是最吃显存的单元（通常是分支数最大的 B）。
- **可用显存来源**：CLI `--device-memory-gb` > 预注册
  `compute_budget.device_memory_gb` > 当前进程的 CUDA 探测。
  计划机器 ≠ 训练机器时必须显式声明，探测值不迁移；主机内存
  探测只作信息字段，不参与启动硬门（CPU 峰值 RAM 受
  overcommit 影响，硬门会误报）。
- **启动硬门**：估计超出可用显存且未显式豁免时，正式套件在
  第一个子进程前拒绝（`design_memory_gate_error`，与墙钟预算
  门同一语义）；`--design-readiness` 的算力预算门同样核对。
  正确反应是减 `--batch-size`/`--seq-len`/模型规模、开启
  `--grad-checkpoint`，或把预注册 `device_memory_gb` 更新为
  真实训练设备显存（后者属于修改研究协议，必须重新冻结、
  用新的 `--out` 重新生成设计计划）。确需照原样运行可显式
  `--allow-over-memory-budget`，豁免随报告落盘，本轮不能
  称为按显存预算执行的设计。

口径与限制：

- 激活项是解析近似，不是逐张量审计；SDPA 按 flash/
  mem-efficient 口径计（不物化 T×T 分数矩阵），数学后端的
  最坏情形增量单列在 `attention_score_bytes_worst_case` 供
  人工复核。估计显著低于可用显存不代表绝对安全，显著高于时
  几乎必然 OOM；边界情形应在冻结前用同配置单运行实测
  （训练结束的 efficiency 记录含实测峰值证据）。
- AMP（CUDA 自动开启）下激活按 2 字节/元素计，但权重、梯度
  与 AdamW 状态恒按 fp32 计——autocast 不改变参数 dtype。
- 估计是单训练步口径：优化器状态在第一步末才出现，检查点
  I/O、评估峰值与框架保留缓存未计入；这些方向上真实峰值
  只会更高，安全系数是它们的粗略额度。

### 2.7 预算约束下的设计协商：预算与功效需求冲突时先谈判，别砍种子

先验功效（第 2 节）与算力预算门是两个独立判定：前者回答
「检出预注册 `min_effect` 需要多少启动种子」，后者回答
「计划设计的墙钟估计是否超出预注册
`compute_budget.max_total_training_hours`」。两者各自不足时
都会在第一个子进程前拒绝——但当它们**同时**起作用、且互相
冲突（按功效需要的种子数跑不完申报的预算）时，研究者只能
手工协商一个可行设计。这恰恰是「悄悄砍种子」的入口：砍完
种子后忘了同步更新 `power` 块，或看到可行域后才反向放大
`min_effect`，设计就这样在冻结前被稀释。

`--plan-design` 现在把协商本身变成计划阶段可机器核对的一步。
预注册声明了 `power` 块与 `compute_budget`、且有试点效率记录
外推的墙钟估计时，`design_plan.json` 会写入 `budget_design`
块（随 `plan_id` 冻结），回答三个冻结前必须回答的问题：

```bash
python experiment.py \
  --data corpus.txt --out runs/confirm-design \
  --preregistration preregistration.json \
  --seeds 1 2 3 4 5 6 7 8 \
  --suite-modes smelt A B \
  --design-pilot-runs runs/pilot_* \
  --plan-design
```

| 字段 | 回答的问题 |
|---|---|
| `affordable_seed_blocks` | 申报预算（按规划余量折算）最多支撑多少个种子区组：`floor((申报小时 / 规划余量) / 每区组小时)` |
| `required_seed_blocks` | 按预注册功效（含脱落折算、含等价性主张）需要多少启动种子 |
| `feasible_within_budget` | 两者是否相容；不相容时给出 `required_budget_hours_for_declared_design`（按预注册功效完成原设计需要申报多少小时） |
| `mde_at_affordable_seeds_relative` | 预算内可行设计在每个对比类型下 80% 功效的 MDE（与启动门同一 Holm 首步 α/m 口径） |
| `supports_preregistered_min_effect` | 预算内可行设计的 MDE 是否仍能支撑预注册 `min_effect`（主张等价性时另有 `supports_preregistered_equivalence_margin`） |

冲突时摘要打印 `[design][budget-feasible][warn]`，并给出**三条
合法出路**——每一条都是新研究阶段：

1. **申报更多算力**：把预注册
   `compute_budget.max_total_training_hours` 提高到
   `required_budget_hours_for_declared_design` 后重新冻结
   （算力申请材料同步更新）；
2. **重新设计**：减少处理臂/对比类型（`planned_comparisons`
   同步下调）、减少 steps，作为新预注册重新冻结；
3. **显式承认功效不足**：在**新的**预注册中写
   `underpowered_acknowledged=true` 与非空 `justification`。

不允许在同一份预注册下直接砍种子后照跑：那会把功效不足的
设计伪装成已批准的设计。若预算内可行设计的 MDE 仍能支撑
`min_effect`，协商才有第三条诚实的中间路线——按预算内种子数
**重新预注册**（新 `study_id`、新 `power` 块按真实可行种子数
声明），而不是沿用旧文件。

`--budget-planning-overhead`（默认 1.5，范围 [1.0, 20.0]）
控制规划余量：墙钟估计只含前向+反向，规划按申报小时除以该
系数折算有效预算，余量覆盖评估、优化器更新、checkpoint I/O
与排队。它是规划假设不是实测值，随 `budget_design` 块落盘供
评审复核；有试点全流程计时时应传入更贴近实测的值。

口径与限制：

- 每种子区组的小时数取设计计划自己的墙钟估计
  （试点 `efficiency.training_ms_per_step` 按 mode 取最大值
  外推，未覆盖 mode 不计入、估计为下界）除以计划种子区组数；
  墙钟估计不可用时块写 `available=false`
  （`no_wall_clock_estimate`）并指引先按 `pilot_size_plan`
  跑一个够大的试点。
- 未申报 `compute_budget.max_total_training_hours` 时块写
  `no_declared_budget`：探测/估计值不能代替训练前申报，
  预算协商需要申报的上限。
- 本块只生成协商证据，不新增启动门：预算超限与功效不足仍由
  既有硬门（`design_budget_gate_error` /
  `design_power_gate_error`）拒绝；`--design-readiness` 的
  算力预算门会把该块与冲突提示一并透出。
- 规划余量系数是该块的输入之一，随 `plan_id` 冻结：冻结后改
  `--budget-planning-overhead` = 改设计，必须用新的 `--out`
  重新生成。

## 3. 运行顺序：随机化/平衡完整区组

旧行为（`grouped`）按模式分组：

```text
A_seed1, A_seed2, A_seed3, B_seed1, B_seed2, B_seed3
```

如果机器在跑 B 时更热、共享缓存已预热或集群负载变化，B 与时间
完全混杂，方法差异无法与漂移分离。项目现在默认
`randomized`：每个种子是一个**完整区组**，区组内所有臂都跑一次，
臂顺序由 `(order_seed, seed)` 确定性洗牌：

```text
block seed1: B, A
block seed2: A, B
block seed3: B, A
```

五种方案：

| `--run-order` | 行为 | 用途 |
|---|---|---|
| `grouped` | 保留历史顺序（按模式分组） | 只用于兼容旧运行；不能支持时间漂移下的因果归因 |
| `blocked` | 按种子成区组，区组内保持原臂顺序 | 需要固定臂顺序但希望平衡时间片 |
| `randomized` | 按种子成区组，区组内随机化 | 默认；区组内顺序随机，但小样本下不保证位置计数均衡 |
| `counterbalanced` | 按种子成区组，用循环拉丁方轮换臂位置 | 种子数较少、担心位置与热漂移混杂时的限制性随机化；要求每个区组包含同一组处理 |
| `williams` | 按种子成区组，使用 Williams 设计行 | 同时平衡位置与区组内一阶 carryover；偶数处理需 `n` 个区组、奇数处理需 `2n` 个区组的整数倍才能完全平衡 |

`randomized` 只保证「每个区组都跑每个臂」，不保证每个臂在
区组第 1/2/3… 个位置上的出现次数相等。6 个种子、2 个臂时，
随机化可能让某个臂 5 次都排在后半段；若位置与缓存预热、GPU
温度或集群负载相关，臂效应仍会混入位置效应。`counterbalanced`
先把处理标签用 `--run-order-seed` 确定性随机化，再让第 b 个
种子区组使用基础序列的第 `(start+b)` 个循环移位：任意连续
b 行中每个处理在各位置最多出现一次，位置计数极差不超过 1。
它要求每个种子区组包含同一组处理；若某个候选只在部分种子上
运行，`--plan-design` 会直接拒绝，而不是生成一个看似平衡、
实则缺格的计划。

`counterbalanced` 只平衡**位置**：所有区组共享同一循环顺序，
区组内相邻处理只覆盖该循环的 `n` 个有向边，其余
`n(n-1)-n` 个有序对永远不会相邻。如果上一次运行的缓存/
优化器状态/机器负载会 carryover 到下一次运行，处理效应仍可能
被污染。`williams` 使用 Williams
平衡拉丁方：偶数 n 用 `n` 行，奇数 n 用两个 `n` 行拉丁方共
`2n` 行；完整使用设计行时，每个处理在每一位置出现次数相同，
且每个有序相邻处理对 `(前一个, 后一个)` 出现次数相同。处理
标签与起始行由 `--run-order-seed` 确定性随机化。区组数不是
`n`（偶数）或 `2n`（奇数）的整数倍时，位置计数可能接近平衡
但不保证极差 ≤1；`order_balance.carryover.balanced` 会标为
false，并报告已覆盖的有序对与完整平衡所需的区组倍数；不得把
部分平衡写成已平衡。

`design_plan.json` 的 `order_balance` 会记录每个处理在各位置
上的计数、`max_position_imbalance` 与 `balanced`，并在
`carryover` 子字段记录有序相邻处理对的 `pairs_observed` /
`pairs_possible`、`max_pair_imbalance` 与 `balanced`。`randomized`
不均衡时只提示可改用 `counterbalanced` 或 `williams`；
`counterbalanced` 不均衡则视为设计错误并告警；`williams`
只达到部分 carryover 平衡时也告警并给出所需区组倍数。

`--run-order-seed` 固定洗牌种子（默认 0）；同一计划必须使用同一
种子才能复现顺序。看到结果后换顺序不再是原设计。

在预注册文件中可把顺序一并冻结：

```json
"run_order": {
  "scheme": "counterbalanced",
  "seed": 20261022
}
```

命令行显式给出不同值时会被拒绝，而不是「以命令行覆盖预注册」。

### 3.1 子进程核对与 `run_order.json`

套件父进程在训练前写 `design_plan.json`，并通过环境变量把计划
文件、`plan_id`、文件 SHA-256 与本次分配（`order_index`、区组、
区组内位置）传给子进程。子进程开跑前会：

- 重新哈希计划文件，确认没有被改动；
- 核对 `plan_id`、顺序方案与顺序种子；
- 核对 label / seed / mode / balance 系数与计划条目一致；
- 核对计划位于本次 `--out` 的父目录。

任一不符即拒绝训练。实际开始/结束时间写到
`<out>/run_order.json`，失败条目也会保留；套件结束后父进程再核对
所有子运行的 `design_assignment.plan_id` 一致。`plan_id` 覆盖
`order_balance`，因此事后把不平衡顺序改成平衡顺序（或反过来）
也会改变指纹。

### 3.2 失败运行与完整区组

随机化完整区组要求每个种子区组都尝试同一组处理。旧行为在首个
子运行非零退出时立即停止，后续区组整体不执行：不仅失败率的分母
变成「实际启动数」，位置/一阶 carryover 平衡也被破坏，无法区分
「方法更容易失败」与「失败后没跑完」。

训练套件现在默认把 `failure_policy="continue"` 写入
`design_plan.json`，并由 `plan_id` 冻结：

- **训练期失败**（已写出 `config.json`，随后崩溃/NaN/被 OOM
  kill）保留运行目录与 `sweep_failure.json`，继续执行剩余计划；
- **启动前失败**（数据/配置/预注册错误，尚未写出 `config.json`）
  通常会让后续运行重复失败，仍立即停止；
- 全部计划运行结束后才写 `comparison_analysis.json`；失败运行
  以 `numerical_status="failed"` 与 `execution_status="failed"`
  进入 `failure_rates`、`attrition_bounds` 与消融覆盖检查，
  不会进入均值/显著性检验；
- 报告写完后父进程以非零退出码标记本轮不完整，不能当作完整
  设计的成功复现。

需要 fail-fast 时在计划阶段显式加 `--sweep-stop-on-failure`，
设计计划会冻结 `failure_policy="stop"`；正式运行时改这个开关
会改变 `plan_id`，不能悄悄换策略。基线调参套件固定 `stop`：
缺格的网格不能用来选 winner。

`run_order.json` 记录 `failure_policy`、每个条目的
`status`（`planned` / `running` / `completed` / `failed`）、
退出码与失败原因。失败目录中的 `sweep_failure.json` 还记录
计划身份（mode/seed/balance），因此即使 `config.json` 不可用，
后续 `--compare` 也能把该目录归入正确的臂并计入失败率。若用
`--resume` 重跑同一目录并成功，父进程会删除旧的
`sweep_failure.json`，避免分析仍把已修复的运行当成失败；失败
目录若保留，则应作为脱落证据归档，不能只留成功运行。

不经套件、手工 `--resume` 跑完的目录没有父进程来删标记。此时
`--compare` 以时间先后裁决：目录里的 `final` 记录（其
`run_completed_utc`）晚于标记的 `finished_utc` 时，该运行按已完成
处理（数值状态只由 `final` 记录决定），并在 `[failure]` 小节以
`[stale-failure-marker]` 点名，提示删除该标记并核对
`run_order.json` 的状态；标记晚于完成记录（写完 `final` 后进程才
崩溃）时标记保持权威。任一方缺时间戳时退回两个文件的修改时间
且要求 `metrics.jsonl` 至少晚 1 秒（目录整体复制会在毫秒内重置
全部修改时间，不能据此推翻标记）；先后无法确定时同样保持标记
权威。

## 4. 分析阶段的顺序漂移诊断

`--compare` 与套件汇总会对带设计记录的非确定性运行做描述性
诊断（`comparison_analysis.json` 的 `run_order`）：

- 计划指纹是否一致（不同研究不能拼在一起）；
- 是否仍在使用 `grouped`（模式与时间完全混杂）；
- 去掉模式均值后，指标与执行顺序的 Spearman 相关 `ρ` 与
  近似 p 值；
- 每个模式内部指标是否随执行顺序单调变化。

`|ρ| ≥ 0.7` 且至少 4 个运行时会给出 `[warn]`，提示检查机器
负载/热漂移并重跑受影响区组。这是**描述性诊断**，不是显著性
检验；随机化区组只能平衡时间漂移，不能消除它。没有设计记录的
旧运行显示 `available=false`，不能把「无法核对」当作「没有漂移」。

## 5. 推荐的确证准备流程

1. 用试点/先前运行估计**两格配对差值**的种子间标准差与预期
   脱落率，写出 `power` 块；若有试点运行目录，用
   `--design-pilot-runs` 让设计计划按实际配对的共同 seed 与
   失败目录重算观测 sd/脱落率，观测值更大时会被单向上调并
   强制重算；消融设计还要声明 `planned_contrasts`
   （至少含 `interaction`），并查看 `contrast_power`、
   `power_sensitivity`、实际功效与 MDE；若研究要主张「无实质
   差异」，在顶层写 `equivalence_margin` 并设
   `power.plan_equivalence=true`，同时查看
   `equivalence.required_seeds_with_attrition` 与
   `equivalence.margin_for_target_power`；
2. 用 `--plan-design` 检查运行清单、随机化/平衡顺序、位置与
   一阶 carryover 平衡（担心残留效应时选 `williams` 并确认
   区组数是设计行数的整数倍）、对比类型功效（`binding_contrast`
   通常是交互）、`pilot_evidence` 与 token 预算；声明
   `--device-memory-gb`（或预注册 `compute_budget.
   device_memory_gb`）让显存可行性预检核对 `binding_unit`
   的峰值估计，避免计划中途 OOM 留下缺格区组；加
   `--design-simulate 2000` 用蒙特卡洛交叉验证解析功效
   （经验 FWER ≤ alpha、经验功效不低于解析值、经验 MDE
   与预注册最小效应同量级）；声明了 `compute_budget` 时核对
   `budget_design` 块：预算与功效需求冲突时先按第 2.7 节的
   三条出路重新协商（申报更多算力 / 重新设计 / 新预注册中
   显式承认功效不足），不允许砍种子后沿用同一份预注册；
   调整种子数或最小效应后再冻结；
3. 把 `design_plan.json`、预注册文件、`git archive` 与数据清单
   放入同一只读目录；
4. 正式运行时使用同一 `--run-order-seed`；子进程核对计划；
   确认 `failure_policy` 是预注册想要的 `continue`（默认）或
   `stop`；训练期失败后仍让剩余区组跑完；显存峰值估计超出
   声明显存时套件在第一个子进程前拒绝（第 2.6 节），不要用
   豁免开关绕过「放不下」的设计；
5. 分析时同时报告 `power`、`seed_plan`、`order_balance`、
   `run_order` 与 `sweep_execution`；顺序相关强时先调查漂移，
   而不是直接解释臂间差异；交互不显著时先看它的 MDE/功效，
   不能把「按两两对比够用的种子数」当成「交互也有足够功效」；
6. 增加种子/重跑必须作为新研究阶段重新预注册，不能反复换种子
   直到显著。因数值失败而剔除运行也必须按预注册的脱落/失败率
   口径报告，不能只保留成功运行；失败目录、`run_order.json` 与
   `comparison_analysis.json` 要一起归档。

## 6. 与现有协议的关系

- `docs/experiment_protocol.md` 的冻结 → 预注册 → 运行 → 统一
  解封流程不变；本文件补上「预注册前如何判断设计可执行」；
- 设计计划不替代 `artifact_manifest.json`：前者是训练前设计，
  后者是训练后归档内容完整性；两者都应随最终报告保存。
  `pilot_evidence` 不是预注册 schema 字段：它由工具从运行目录
  计算后写入设计计划，因此必须与预注册文件、`design_plan.json`
  一起冻结；只保留预注册文件、丢掉设计计划会失去试点校准证据。

## 7. 停止规则、排除标准与最小效应论证

第 5 节的流程把「增加种子必须重新预注册」作为纪律要求；本节
把三个最容易事后反向拟合的决定变成训练前冻结、可机器核对的
预注册字段（均为可选；旧协议不受影响，但确证研究建议全部声明）。

### 7.1 `stopping_rules`：最多跑多少次运行

```json
"stopping_rules": {
  "max_total_runs": 24,
  "interim_look_steps": [2000],
  "boundary_shape": "obrien_fleming",
  "extension_requires_new_preregistration": true
}
```

- `max_total_runs`（必填正整数）：本项研究最多运行的次数，
  覆盖全部臂 × 种子 ×（消融/调参轴）展开。schema 拒绝
  `max_total_runs < seeds 数量` 的自相矛盾声明；`--plan-design`
  与正式套件在冻结设计时核对计划运行数，超限直接拒绝——
  「不显著就再加 3 个种子」的序贯偷看不再是执行选项，而是
  必须重新预注册的新研究阶段。
- `interim_look_steps`（可选，无重复正整数列表）：允许做中期
  汇总的训练步数，声明步数不得超过 `steps`。未声明的步数上
  做中期结论属于序贯偷看。若最终分析前已多次查看中间结果，
  必须用 `--sequential-testing` 做多 look α 花费校正（O'Brien-
  Fleming / Pocock 边界，查看次数 K 来自 `--peek-ledger` 哈希链
  账本或 `--sequential-looks` 自报，见 docs/cli_reference.md）；
  每个中期观察点的报告都要写明「中期观察」与所用校正，
  不能把未校正的中期 p 值当作最终结论。
- `boundary_shape`（可选，`obrien_fleming` 或 `pocock`）：冻结
  `--sequential-testing` 的边界形状。O'Brien–Fleming 早期查看保守、末期宽松；Pocock
  各次查看同宽。两种形状在同样 K 次查看下都控制 FWER = α，
  但对同一份数据可能给出不同的中期/最终判定——声明它是
  分析协议的一部分，看到结果后再挑更容易通过的形状，等价
  于用 α 花费公式挑选 p 值。声明后：
  - 训练入口 `--preregistration` 的显式冲突 `--sequential-boundary`
    拒绝启动，未显式给出时按预注册补齐；
  - `--compare --compare-preregistration` 同一语义：未显式给出
    时按预注册补齐并打印
    `[sequential] 边界形状取预注册 stopping_rules.boundary_shape=…`，
    显式冲突直接报错；覆盖核对（`sequential_boundary_check`）
    另把「声明了形状但分析未运行序贯校正」记为 advisory，
    「分析了别的形状」记为错误；
  - `design_plan.json` 的 `stopping_rules` 回显该字段并被
    `plan_id` 覆盖：冻结后换边界形状 = 换分析协议，必须
    重新冻结。
  未声明时保持旧行为：边界形状是分析期命令行选择，覆盖核对
  会把「用了未声明形状的序贯校正」记为 advisory（结论只能作
  探索性证据）。
- `extension_requires_new_preregistration`（可选布尔，默认
  true）：超出预注册计划的扩展是否必须重新预注册。

字段随 `config.json`（`preregistration.stopping_rules`）与
`design_plan.json`（回显，含 `within_max_total_runs`）落盘，
被 `plan_id` 与预注册文件 SHA-256 覆盖；`print_design_summary`
打印 `[design][stopping]` 运行上限行。注意它只约束「计划运行
数」：`--resume` 续跑同一目录由 out 目录覆盖保护与测试访问
账本约束；跨目录新增种子属于新研究阶段。

### 7.2 `exclusion_criteria`：预先写死排除规则

数值失败的自动检测只覆盖 NaN/Inf/数值停止。训练曲线缺失某
窗口、评估子集异常、加载失败但未触发数值停止——这些「灰色」
排除如果没有预先声明，事后排除就是选择性报告的主要入口：

```json
"exclusion_criteria": {
  "attrition_definition": "运行在达到 common_step 前出现 NaN/Inf、数值停止或进程崩溃即不可用；指标缺失的运行按失败计入脱落率",
  "exclusion_rules": [
    "不因结果方向排除任何运行",
    "不替换「更安静的」种子重跑",
    "失败运行目录与 run_order.json 一并归档"
  ]
}
```

`attrition_definition` 必填非空；`exclusion_rules` 逐条列出
预声明规则——不在此列表中的事后排除都是协议违反。字段随
`config.json` 的 `preregistration.exclusion_criteria` 落盘，
归档审计时能核对实际排除与预声明规则的一致性。它不改变
`failure_rates` / `attrition_bounds` 的既有口径：数值失败仍按
`metrics.jsonl` 的自动检测识别。

### 7.3 `min_effect_justification`：最小效应的依据

`min_effect` 决定「多小的差异算没有实际意义」，是预注册里
最容易事后反向拟合的声明——只要求它是 (0, 1] 内的正数，意味着
任何数都能通过。声明依据（领域效应量、先前研究的效应量分布、
成本-收益权衡）应在训练前写进预注册：

```json
"min_effect_justification": "1% 验证损失改善是本算力规模下能被下游任务感知的最小收益下限（依据：先前同规模运行的损失-困惑度换算）"
```

字段是可选的（旧协议不受影响），但声明时必须是实质性内容，
空白占位会被 schema 拒绝；随 `config.json` 的
`preregistration.min_effect_justification` 落盘。工具不验证
论证质量——外部审计仍需人工阅读依据，但「有没有依据」不再
是可以跳过的决定。试点证据（第 2.3 节）只校准噪声与脱落，
不校准效应大小，不能反过来用试点观测效应改 `min_effect`。

## 8. 增强实验设计与准备最佳实践

1. **预注册前试点校准**：在提交预注册前，务必使用 `--design-pilot-runs` 结合至少 3 个共同种子的已完成运行目录，观测配对差值的样本标准差与脱落率，并让工具按单向上调规则自动更新 `power.expected_seed_sd_relative` 与 `power.expected_attrition_rate`。若观测值显著高于声明值，须在冻结前显式决定是调大样本、调大等价界仍在合理范围内，还是记 `underpowered_acknowledged` 与 `justification`。

2. **功效敏感性报告**：每次 `--plan-design` 运行后，自动生成 `power_sensitivity` 表，展示 `expected_seed_sd_relative` 乘以 0.5/0.75/1.0/1.25/1.5/2.0 对所需启动种子数的影响。在报告中明确列出「若真实 sd 偏小 25%，所需种子将减少约 X%，风险提示：可能低估方差」。将该表随预注册文件一并归档。确证设计建议同时加 `--design-simulate 2000`：解析功效的 floor 脱落与首步校正近似、以及公式实现本身，都由模拟交叉验证；`design_simulation` 块与 `power_sensitivity` 一起随设计计划归档。

3. **区组平衡选型指南**：
   - 若种子数 ≥ 6 且两个处理，默认 `randomized` 即可，但在机器热漂移风险高的集群上倾向使用 `counterbalanced`（循环拉丁方）以将位置计数极差控制在 1 以内。
   - 若处理数 > 2，先检查区组数是否为设计行数的整数倍；不满足时优先选择 `williams` 设计，并记录 `order_balance.carryover.balanced` 结果。
   - 将 `--run-order` 与 `--run-order-seed` 同时写入预注册文件的 `run_order` 块，命令行显式覆盖将被拒绝，确保可复现性。

4. **最小效应与等价界固化**：
   - `min_effect` 与 `equivalence_margin` 均在预注册顶层声明，并写入 `design_plan.json` 的 `min_effect_justification` 与 `equivalence_margin` 字段。严禁为了事后获得显著或等价而事后放宽界限；若需要放宽，必须先提交新的预注册。
   - 在 `--compare` 结果中，同一对比的 `equivalence_margin_needed` 与 `effect_exceeds_margin` / `insufficient_precision` 标记必须并列出现，决策者不得仅凭 p 值一-sided 结论。

5. **失败与脱落透明归档**：
   - 训练套件默认 `failure_policy="continue"`，训练期失败的运行目录与 `run_order.json` 一并归档，分析阶段的 `failure_rates` 与 `attrition_bounds` 均使用已记录的 failure 定义，不得事后剔除成功运行以虚提功效。
   - `--sweep-stop-on-failure` 与 `stopping_rules.max_total_runs` 均在预注册前冻结，跨研究阶段新增种子或调整上限必须提交新的预注册，不能在同一研究内循环修改。

6. **盲分析与结论留痕**：
   - 若使用 `--blind-analysis`，分析阶段的所有统计输出、图表与裁决必须在 blinding mapping 生效状态下完成。解盲后，使用 `--unblind-with` 生成一条不可逆的操作记录，追加写入盲分析映射文件的 `unblindings` 列表（只追加、不覆盖），确保结论不因后验数据筛选而畸变。

7. **跨研究元分析前置**：
   - 若计划进行跨研究元分析，在预注册阶段即声明 `meta_analysis` 块，注明将使用的效应量标准（Cohen's g, Hedges g）与随机效应模型（`random_effects_model` 目前仅接受 `der_simonian_laird`——headline 口径必须是预注册可声明的估计器；`--meta-analysis` 的汇总报告会并列给出 REML 敏感性块 `reml_sensitivity`，用于核对 DL 矩估计在小 k 时是否偏乐观，声明 REML 为 headline 会被 schema 拒绝）。在每个子研究的 `config.json` 中落盘 `meta_analyze_eligible: true`，便于事后自动汇总而非事后才补齐必要字段。

这些最佳实践均为**可选**但强烈推荐；实施时请按优先级逐项引入，每一项新增均在 `tests/` 中增加回归测试，确保现有 CLI 行为不受影响。
