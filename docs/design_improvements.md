# 设计-准备阶段的方法学差距与改进路线

设计准备（preparation）与确证（confirmation）之间的差距：设计阶段采纳的口径、
参数与约束，如何在设计计划 `design_plan.json` 与预注册 `preregistration.json`
中落盘，以便训练阶段与分析阶段实现“一系列到一系列”的准确核对。

## G1：功效输入的试点校准 vs 声明值

设计阶段的功效公式要求 `power.expected_seed_sd_relative` 与
`power.expected_attrition_rate` 作为输入。如果只凭直觉填写，容易把
试点观测到的实际种子间波动低估，从而在正式运行时因种子不足被拒绝。

**差距：** 设计阶段接受声明值，分析阶段才看实际种子间 sd。

**改进路线：** 在冻结预注册前，用 `--design-pilot-runs` 结合已完成的
试点运行目录，让工具把观测值单向上调到声明值，并在设计计划中报告
`power_sensitivity` 表展示 sd 改变对种子数的敏感性。

## G2：多设备区组分配的确定性方案

同一套件跨多台设备并行时，区组（block）是分配单元：同一区组的全部臂
必须在同一台设备上执行，以免因设备差异而把臂效应与设备效应混杂。

**差距：** 设计计划只写种子顺序，子进程自行决定哪台设备跑哪些区组。

**改进路线：** 用 `scripts/device_allocation.py` 生成确定性的
区组→设备映射文件，子进程在开跑前核对分配与计划一致。

## G3：预注册外部注册锚点

预注册的时间性证明目前只有 git 提交历史。为获得外部时间戳，
需要在冻结后、上传至 OSF/Zenodo 等平台后，用 `scripts/preregistration_registry.py`
生成外部锚点文件 `smelt-isr/preregistration-registry/v1`。

**差距：** 冻结提交记录在仓库本地，外部归档者无法核查「提交前改了什么」。

**改进路线：** 冻结预注册 → 上传平台 → 用平台标识盖章 → 锚点文件与
预注册文件一起归档。后续 `--check-preregistration-coverage` 核对锚点
指纹，发现协议被改动即拒绝。

## G4：设计计划指纹 `plan_id` 的冻结

设计计划包含大量可选字段与默认值。如果改动后仍用同样的 `--out` 目录，
旧的 `design_plan.json` 会被覆盖，导致「同一设计不同指纹」的隐形错误。

**差距：** `--plan-design` 生成的计划文件可被覆盖，而不触发警告。

**改进路线：** `plan_id` 基于规范化后的设计计划 SHA-256 指纹。任何
改动（包括默认值的显式化）都会改变指纹。子进程在开跑前核对
`plan_id` 与计划文件一致，计划被改动即拒绝。

## G5：边界形状与 look 计划的冻结

边界形状（O'Brien-Fleming vs Pocock）与 look 计划（中期观察点的步数列表）
必须属于预注册协议：两种形状在同样 K 次查看下都控制 FWER = α，
但对同一份数据可能给出不同的中期/最终判定——看到结果后再挑更容易
通过的形状，等价于用 α 花费公式挑选 p 值。

**差距（已闭合）：** `stopping_rules.boundary_shape` 已支持写入预注册
（`obrien_fleming` / `pocock`；`interim_look_steps` 此前已支持）。
声明后的核对链路：

- 训练入口 `--preregistration`：显式冲突的 `--sequential-boundary`
  拒绝启动，未显式给出时按预注册补齐（`preregistration_apply`）；
- `--compare --compare-preregistration`：同一补齐/拒绝语义；覆盖核对
  （`sequential_boundary_check`）把「分析了别的形状」记为错误、
  「声明了形状但未运行序贯校正」记为 advisory、「用了未声明形状」
  记为 advisory；
- `design_plan.json`：`stopping_rules.boundary_shape` 回显并被
  `plan_id` 覆盖，冻结后换形状 = 换分析协议。

**残余缺口：** 实际查看次数 K 仍来自 `--peek-ledger` 哈希链账本或
`--sequential-looks` 自报（`interim_look_steps` 只声明允许查看的
训练步数，不强制 K = len(interim_look_steps)）；把 look 次数上限
与边界形状一起作为启动硬门核对尚未实现。

## G6：复制研究的阶段升级判据

从确证到复制，必须满足一系列机器可核对的判据：

| 判据 | 规则 | 违规 |
|---|---|---|
| `study_id_must_differ` | 复制研究不得复用上一阶段 study_id | 违规 |
| `seed_set_overlap` | 种子集合与上一阶段完全相同 → 违规；部分重叠 → 警告 | 违规/警告 |
| `direction_flip` | 主指标相同且 `direction` 翻转 → 违规；指标不同且方向翻转 → 警告 | 违规/警告 |
| `meta_pooling_declaration` | 引用上一阶段 study_id 但未声明 `meta_analysis` 块 → 违规 | 违规 |

**差距：** 复制研究可能无意中复用旧 study_id 或部分种子，导致
「同一实验」误写成「新研究」。

**改进路线：** 用 `scripts/replication_ladder.py` 核对阶段升级判据，
生成的阶梯报告 `ladder_id`（输入文件指纹）随预注册文件一起归档。

## 设计准备的完整流程

1. **试点校准**（第 2.3 节）：用 `--design-pilot-runs` 结合 ≥3 个
   共同种子的已完成运行，校准 sd 与脱落率。

2. **功效规划**：写入 `power` 块，工具自动计算所需种子数，报告
   `power_sensitivity` 表格。

3. **随机化方案**：声明 `--run-order` （grouped/blocked/randomized/
   counterbalanced/williams）与 `--run-order-seed`，跨模式比较时
   必须一致。

4. **设备分配**：若跨设备跑，生成 `device_allocation.json`，
   子进程核对分配一致。

5. **停止规则**：声明 `stopping_rules.max_total_runs` 与
   `extension_requires_new_preregistration`。

6. **最小效应论证**：写入 `min_effect_justification`，说明
   依据（领域效应量、先前研究、成本-收益权衡）。

7. **设计计划生成**：`--plan-design` 生成 `design_plan.json`，
   包括 `plan_id` 指纹、功效报告、订单平衡审计。

8. **冻结前检查**：`--design-readiness` 完整检查 7 道硬门，
   不通过则修改设计或声明豁免。

9. **设备分配核对**：若跨设备，`scripts/device_allocation.py verify`
   在运行结束后核对实际设备与计划一致。

10. **归档材料**：设计计划、预注册文件、设备分配、阶梯报告、
    G3 注册锚点一起写入归档目录。