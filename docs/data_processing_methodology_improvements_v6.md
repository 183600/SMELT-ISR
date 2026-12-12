# 数据处理科研方法改进（2026-12-11 批次，v6）

本文记录在 v1（2026-11-29 六项只读审计）、v2（2026-12-02 设计蓝图）、
v3（2026-12-03 死代码修复与数据清单）、v4（2026-12-03 文档级加权采样
与测试集账本）、v5（2026-12-10 清洗消融套件）之后的第六批数据处理
方法论改进。本批主题：**把「评估窗口够不够」从跑完后的懊悔变成
训练前的设计约束**（v2 蓝图 §8 的 P3 项「评估协议的统计功效规划」；
v5 §3 遗留清单据此划掉一项：评估窗口功效规划 + 预注册
`data.evaluation_design` 块）。

约束不变：`.github/` 是 CI 配置、`README*.md`（含所有语言版本的
README）是项目说明文档，均**绝不删除、修改或移动**；本文不改动它们。
所有新段默认关闭、JSON 字段只增不改、schema 以
`smelt-isr/<name>/v1` 命名。

---

## 0. 动机：评估精度一直没有设计层约束

既有管线在评估窗口的自相关处理上已有完整的**事后**校正：
固定评估窗口（`fixed_eval_batch`）沿评估序列等间距排布，逐窗口
指标常随数据顺序渐变（主题相邻、同域块聚集），分析层用
`_ar1_effective_windows`（`n_eff = n(1-ρ)/(1+ρ)`，只放宽不收窄）
校正配对检验与 bootstrap 区间，`window_lag1_autocorrelation`
随报告落盘。

但**设计层**一直是空白：

- 跑完才发现有效窗口数撑不起想主张的 CI 宽度，只能追加运行，
  或事后把「目标精度」的措辞放宽——后者正是选择性报告的入口；
- 「要用多少个评估窗口」从来没有一个可核对的答案：`--eval-batches`
  的默认值 20 是拍脑袋的，试点证据（窗口 sd、ρ̂1）与分析层模型
  都已存在，却没有被用来反推窗口数；
- 即使研究者在预注册里写了「CI 半宽 ≤ 1%」，训练入口也不会核对
  实际窗口数是否支撑这一声明——预注册管住了指标与阈值，没管住
  评估的样本量。

## 1. 实现（`exp/part_074_evaluation_design.py`，已落地）

### 1.1 规划核心（`plan_evaluation_windows`）

输入全部来自训练前可冻结的量：评估 split 字节数决定合法窗口起点
上限（`num_starts = 字节数 − seq_len`，与 `fixed_eval_batch` 逐位
一致）；逐窗口相对 sd 与 ρ̂1 来自试点运行。达标条件

```
hw(n_eff) = t_{1-α/2, n_eff-1} · s_rel / sqrt(n_eff) ≤ target
```

对 n_eff 单调递减（膨胀因子 √(n/n_eff) 与 1/√n 相乘后只剩
1/√n_eff），在连续 n_eff 上二分求最小可行值，再映射回整数窗口数
`n = ceil(n_eff·(1+ρ)/(1-ρ))`，并换算 `required_eval_batches`。

口径要点：

- **与分析层共用同一模型与同一分布实现**：有效窗口数映射直接调用
  `_ar1_effective_windows`，t 临界值直接对 `_two_sided_t_p_value`
  二分求根（`_t_critical`）——设计承诺与事后检验不会各持一套口径；
- ρ̂1 低于 `_EVAL_WINDOW_AUTOCORRELATION`（0.3）时按无调整规划，
  与分析层「低于阈值不调整」同口径；实测 ρ̂1 可能跨过阈值，这是
  由实测审计显式披露的（见 §1.3），而不是在设计里偷偷按高 ρ̂1
  保险——按高 ρ̂1 保险等于用未声明的先验放大样本量；
- 不可达（起点不足、ρ̂1 ≈ 1、目标过窄）时给出原因与
  `expected_ci_half_width_at_max`，**不输出无法兑现的建议窗口数**；
- 报告同时给出「忽略自相关同窗口数会声称的宽度」
  （`expected_ci_half_width_no_adjustment`），让「不规划自相关」
  的乐观偏差成为可见的数字。

### 1.2 预注册块与训练入口核对

`--plan-evaluation-windows`（只读模式，与 `--write-data-plan` 同一
数据管线取实际 val 切分）输出可直接粘进预注册的
`data.evaluation_design` 块（schema `smelt-isr/evaluation-design/v1`）：

- 必填设计输入：`target_ci_width`（相对 CI 半宽，与
  `--hypothesis-min-effect` / `--equivalence-margin` 同单位）、
  `pilot_window_sd_relative`、`pilot_lag1_autocorrelation`；
- 可选：`confidence`（默认 0.95）、`min_effective_windows`
  （默认 3，与分析层「有效窗口 < 3 不给 p 值」的纪律一致）、
  `planned_eval_batches`（声明正式运行的 `--eval-batches`）、
  `pilot_source` / `note`（试点来源说明）。

训练入口核对（`preregistration_evaluation_design_error`，挂在
`preregistration_data_error` 尾部）三道：

1. schema 校验（结构与取值域，同一函数，防绕过）；
2. 用**冻结的设计输入 + 实际 val 切分**重算规划：目标在该切分上
   不可达、或 `--eval-batches × --batch-size` 提供的有效窗口少于
   所需时**拒绝启动**——「冻结了评估精度设计却用更少的窗口跑」
   必须发生在训练前被发现，而不是写论文时；
3. 声明了 `planned_eval_batches` 时与 `--eval-batches` 逐字核对：
   设计冻结后偷偷缩小评估窗口集合与改数据指纹同属协议替换。

未声明该块（null/缺失）时全部直通：评估设计规划是自愿采纳的
增强协议，旧预注册不受影响。schema 注册进
`_PREREGISTRATION_DATA_OPTIONAL_FIELDS`，`part_034` 的
`preregistration_schema_error` 增加同口径校验。

### 1.3 实测审计（`audit_evaluation_design_realized`）

最终评估后（`eval_windows.json` 写盘处），若预注册声明了该块，
用同一前向记录的逐窗口损失（不重新评估）做三件对照，写
`<out>/evaluation_design_audit.json`（schema
`smelt-isr/evaluation-design-audit/v1`）、随 `config.json` 的
`evaluation_design_audit` 段与 metrics.jsonl 的
`step: evaluation_design_audit` 记录归档：

- **实测 ρ̂1 vs 冻结试点 ρ̂1**：实测更高**且跨过 0.3 调整阈值**时
  状态记 `autocorrelation_exceeds_design`，给出修正后的有效窗口数
  与膨胀因子——设计承诺建立在试点 ρ̂1 上，实测进入「分析层会
  膨胀」的区间意味着实际 CI 比设计目标宽，必须显式披露；低于
  阈值的差异（如声明 0.0、实测 0.02）对 CI 宽度没有操作后果，
  只记警告备查，不虚报违规；
- **实际窗口数 vs 重算的所需窗口数**：不足时状态记
  `windows_below_design`（训练入口已挡住声明了
  `planned_eval_batches` 的情形，这里兜住「块里没声明批次但窗口
  被去重/截断」的残余风险）；
- **实测 AR(1) 调整后相对 CI 半宽**（按实测 ρ̂1 与逐窗口损失
  复算）：高于冻结目标时状态记 `width_exceeds_design`，说明试点
  统计量低估了本次运行的实际波动。

审计**只披露、不改写**：不修改任何已计算指标，不参与硬门判定，
不以非零状态码退出——它的作用是让「设计与现实的差距」无法被
沉默。

### 1.4 CLI 接线

- `--plan-evaluation-windows`：只读规划模式；与训练/评估/只读入口
  （`--compare` / `--resume` / `--evaluate-test` / `--sanity-only` /
  `--statistical-baseline` / 各 suite / `--plan-design` /
  `--design-readiness` / 数据计划/清单入口）互斥；必填
  `--data` 与三个设计输入旗标，缺一项直接拒绝（试点统计量是
  设计声明，不能静默用默认值顶替）；
- `--eval-design-target-ci-width` / `--eval-design-pilot-sd-relative`
  / `--eval-design-pilot-lag1` / `--eval-design-confidence` /
  `--eval-design-min-effective-windows` / `--eval-design-pilot-source`；
  单独传入（不配合规划模式）会被拒绝；
- `--design-readiness` 与 `--compare` 的冲突清单同步加入
  `--plan-evaluation-windows`。

## 2. 测试与验证

- 新增 `tests/_core_EvaluationDesignTests.py`（5 个测试类、43 个
  用例，已注册进 `test_core.py`）：规划核心（AR(1) 反解的数值
  正确性、单调性、起点约定、不可达/退化/非法输入、名义窗口
  超起点的披露、摘要行）、schema（未知键/必填键/取值域/文本
  字段/预注册集成）、训练入口核对（未声明直通、窗口不足、
  planned_eval_batches 不一致、切分不可达、batch_size 非正）、
  实测审计（一致、阈值下信息性差异、跨阈值违规、窗口不足、
  宽度超目标、样本不足、块损坏、非有限值、摘要行）、CLI 接线
  （mode error 全分支、`--help` 暴露、端到端规划输出、缺输入/
  冲突/杂散旗标拒绝）；
- 全量回归：`python -m unittest discover -s tests`（1017 个用例）
  通过；`ruff check .` 对新增/改动文件零告警（exp/analysis/
  extensions.py 的 3 条为既有存量）；mypy 通过；
  `python experiment.py --self-test` 通过；
- 端到端集成冒烟（隔离 git 副本，真实训练 20 步 × 3 种子）：
  预注册声明 `data.evaluation_design`（planned_eval_batches=8）→
  入口核对通过 → 最终评估写出
  `evaluation_design_audit.json`（实测 ρ̂1=0.649 > 冻结 0.4 →
  `autocorrelation_exceeds_design`，有效窗口 54.4、膨胀 2.17）
  并打印 `[eval-design]` 警告；`--eval-batches 5`（160 < 所需
  230）的对照运行在启动前被拒绝，错误信息给出所需
  `--eval-batches >= 8` 与重预注册指引。

## 3. 使用流程

```bash
# 1. 试点运行完成后，从试点收集窗口统计量（eval_windows.json /
#    跨运行窗口配对差值），规划正式运行的评估窗口数
python experiment.py \
  --data corpus.txt --split-policy contiguous --val-fraction 0.05 \
  --plan-evaluation-windows \
  --eval-design-target-ci-width 0.01 \
  --eval-design-pilot-sd-relative 0.05 \
  --eval-design-pilot-lag1 0.4 \
  --eval-design-pilot-source "runs/pilot_seed42/eval_windows.json"

# 2. 把打印出的 JSON 块粘进预注册 data.evaluation_design，
#    与预注册一起冻结；按 required_eval_batches 设置 --eval-batches

# 3. 正式运行：训练入口自动重算规划并核对窗口数/批次一致性；
#    最终评估后自动产出 evaluation_design_audit.json
```

## 4. 已知披露边界

- **试点可比性**：规划假设试点统计量与正式运行同口径（同语料/
  切分/seq_len/指标）。换语料或切分后设计必须重新规划并重新
  预注册；`pilot_source` 字段用于把试点来源随设计冻结，但工具
  不验证其内容——可比性论证是研究者的责任，审计层只对照
  「冻结假设 vs 实测」；
- **只覆盖窗口数不足**：规划模型不修正 checkpoint 选型偏差
  （由 `--selection-metric` / common-step 口径管理）与种子间
  波动（由预注册 `power` 块管理）；评估设计块与 power 块互补
  而非替代；
- **ρ̂1 的口径**：实测审计用逐窗口损失的 ρ̂1，若试点统计量来自
  跨运行配对差值的 ρ̂1，二者是不同序列的自相关（假设检验的
  差值序列 vs 单运行的损失序列）；这是 AR(1) 近似的固有简化，
  `pilot_source` 与审计 note 已显式提示，不伪造等价性；
- **按臂预注册仍未实现**（v5 §3 遗留）：清洗消融的臂级预注册、
  语义级泄露检测、流式审计、标注质量审计、分词器一致性审计、
  跨实验审计缓存、文档/来源分层切分、重切分敏感性扩展均保持
  未完成状态，见 v5 §3 清单。
