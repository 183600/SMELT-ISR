# 复制阶梯：试点 → 确证 → 复制的升级判据

单一研究内部的设计-准备闭环（功效、区组、预算、试点校准、停止规则）
由 [experiment_protocol.md](experiment_protocol.md) 与
[design_preparation.md](design_preparation.md) 覆盖；本页补齐
**研究之间**的纪律边界：什么条件下一个阶段可以升级为下一个阶段，
以及升级时哪些口径必须重置、哪些可以承接。

核心原则只有一条：**升级换阶段，不是续写**。每一级升级都需要新的
预注册、新的冻结点与新的随机性；上一轮的效应量只能作为下一轮的
噪声先验，不能与下一轮的结果直接合并。

## 1. 三类阶段的纪律边界

| 阶段 | 目的 | 允许的主张 | 入口 |
|---|---|---|---|
| **试点**（pilot） | 校准种子间 sd 与脱落率、验证协议可执行 | **不产生效应主张**；观测值只作为设计输入 | `--plan-design` + `--design-pilot-runs` |
| **确证**（confirmatory） | 在预注册的估计目标上检验假设 | 只能对预注册的 `primary_metric` × `common_step` × `direction` × `min_effect` 做出主张 | `--preregistration` + 功效门 + 统一解封 |
| **复制**（replication） | 用新的训练随机性重复确证检验 | 同确证，且不得引用上一轮方向的显著性 | 新 study_id 的新预注册 + 新种子集合 |

边界纪律：

1. **试点不产生效应主张**。试点运行可以有方向性观察，但任何
   「试点里看到效应」的文字不得进入结论；试点的合法产出只有
   `pilot_evidence`（观测 sd、脱落率、可比性）与协议修正。
2. **确证主张只能落在预注册的估计目标上**。预注册之后改主指标、
   改方向、改共同步数都等于新研究阶段（experiment_protocol.md §2）。
3. **复制需要新的训练随机性**。种子集合原样复用只是同一次实验的
   重跑；复制研究应换用全新种子集合，并把上一轮效应量写进
   `power.expected_seed_sd_relative` 作为先验（这正是功效输入，
   不是主张依据）。
4. **跨轮合并只能走元分析口径**。把两轮种子拼进同一个均值会虚增
   n 并混淆阶段间的协议差异；跨研究汇总必须走预注册 `meta_analysis`
   块声明的随机效应模型（design_preparation.md §8）。
5. **方向翻转是新假设**。同一主指标上把 `direction` 从 decrease
   翻成 increase 再跑一轮，是跨轮 HARKing 的典型形态；若方向本身
   是新研究问题（例如双对照的两个方向），必须显式承认并分开陈述。

## 2. 机器可核对的升级判据

`scripts/replication_ladder.py`（纯标准库只读工具）在下一阶段
预注册**冻结前**核对以下判据；报告 schema 为
`smelt-isr/replication-ladder/v1`：

| 判据 | 规则 | 违规/警告 |
|---|---|---|
| 输入有效性 | `study_id` 非空、`frozen_commit` 非空且非全零占位 | 违规 |
| `study_id_must_differ` | 复制研究不得复用上一阶段 study_id | 违规 |
| `seed_set_overlap` | 种子集合与上一阶段完全相同 → 违规；部分重叠 → 警告 | 违规/警告 |
| `direction_flip` | 主指标相同而 `direction` 翻转 → 违规（`--allow-direction-flip` 显式豁免并记录）；主指标不同且方向翻转 → 警告 | 违规/警告 |
| `meta_pooling_declaration` | 协议文本（`notes`、`min_effect_justification`、`metadata`）引用上一阶段 study_id 而未声明 `meta_analysis` 块 → 违规 | 违规 |
| `pilot_calibration` | 确证研究声明的 `power.expected_seed_sd_relative` / `expected_attrition_rate` 低于试点观测值 → 违规；试点协议不可比（`comparability.usable_for_calibration=false`）→ 数值核对降级为警告 | 违规/警告 |
| `confirmatory_prerequisites` | 确证研究缺 `power` / `stopping_rules` / `exclusion_criteria` → 警告（schema 允许省略，但确证协议要求声明） | 警告 |

模式与输入的对应关系（`--mode auto` 按输入推断，缺省）：

- `pilot`：只给 `--next`。核对输入有效性 + 常驻警告
  `pilot_phase_scope`（试点不产生效应主张）。
- `confirmatory`：给 `--next` + `--prior-plan`（含 `pilot_evidence`
  的 `design_plan.json`）。核对试点校准承接与确证前置块。
- `replication`：给 `--next` + `--prior`（上一阶段确证预注册）。
  核对 L1-L4。

退出码：0 = 通过（`--strict` 下警告也算失败）；1 = 存在违规；
2 = 输入错误（非 JSON、模式矛盾）。

## 3. 用法

### 3.1 试点 → 确证

试点完成后、冻结确证预注册前：

```bash
python scripts/replication_ladder.py check \
  --next preregistration.json \
  --prior-plan runs/pilot/design_plan.json
```

典型违规是功效输入写小了：试点观测到 `observed_paired_sd_relative=0.008`
而草案写 `expected_seed_sd_relative=0.005`。训练入口的
`--design-pilot-runs` 会把声明值单向上调，但预注册草案应当在冻结前
就写对——否则「设计按声明值算的 adequate」与「实际按观测值重算」
之间的差距会在归档审计时暴露。试点协议与正式协议不可比时
（`pilot_evidence.comparability.usable_for_calibration=false`），
数值核对降级为警告，但报告必须交代「功效输入没有试点校准」。

### 3.2 确证 → 复制

上一轮确证结束后、起草复制预注册前：

```bash
python scripts/replication_ladder.py check \
  --next preregistration_replication.json \
  --prior archive/preregistration_confirm.json \
  --out archive/ladder_check.json
```

合法的复制预注册应当：新 `study_id`、全新种子集合、与上一轮一致的
`primary_metric` 与 `direction`（除非用 `--allow-direction-flip`
显式声明方向是新研究问题）、把上一轮观测效应写进
`power.expected_seed_sd_relative`、在 `notes` 中写明与上一阶段的
关系（引用了上一阶段 study_id 时必须同时声明 `meta_analysis` 块）。

### 3.3 归档衔接

`--out` 报告的 `ladder_id`（报告 JSON 除 `ladder_id`、`generated_utc`
外全部内容的规范化 SHA-256 指纹）应与
预注册文件、G3 注册锚点（`scripts/
preregistration_registry.py` 生成的 `preregistration_registry.json`）
一起归档：锚点证明「这份协议在何时冻结」，阶梯报告证明「这份协议
在冻结前通过了升级判据」。两者都不修改预注册文件本身。

## 4. 工具不能核对什么（局限）

- **效应承接的正确性**：工具只核对「声明值不低于试点观测值」，
  不能核对 `expected_seed_sd_relative` 是否真的来自上一轮/试点的
  配对差值分布；这是研究者的如实声明义务，试点证据本身由
  `--design-pilot-runs` 落盘留痕。
- **文本引用的完备性**：`meta_pooling_declaration` 只扫描
  `notes`、`min_effect_justification` 与 `metadata` 的字符串值；
  换一种措辞暗示合并（不写 study_id）不会被检测到。判据的正式
  表述以本页 §1 为准，工具是下界。
- **方向翻转的意图**：`--allow-direction-flip` 只是显式记录，
  不判断翻转是否正当；报告读者应检查豁免理由是否成立。
- **阶段升级的实质**：通过判据 ≠ 允许把试点结果写成确证结论；
  确证主张的合法性仍由 experiment_protocol.md 的冻结 → 预注册 →
  统一解封链保证。

## 5. 与既有机制的关系

- `--design-pilot-runs`（design_preparation.md §2.3）产出本工具
  `--prior-plan` 读取的 `pilot_evidence`；两处对「声明值低于观测值」
  的处理是同一口径（单向上调 + 强制重算）。
- `meta_analysis` 块（design_preparation.md §8）是跨研究汇总的
  唯一合法通道；`--meta-analysis` 的 DL headline 与 REML 敏感性
  只对预注册了该块的对比可用。
- `scripts/preregistration_registry.py`（G3）提供外部注册时间戳
  锚点；本工具提供升级判据核对。两者都是冻结前的伴随产物。
