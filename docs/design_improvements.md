# 设计-准备阶段方法学差距与改进路线

本文档汇总 SMELT-ISR 设计-准备阶段的方法学差距、已落地工具与后续改进项，供
`--design-readiness`、`--plan-design`、`--preregistration` 等入口的使用者查阅。
各改进项以 G1..G6 编号，与 `docs/cli_reference.md`、`docs/replication_ladder.md`、
`docs/design_preparation.md` 中的交叉引用对应。

## G1 已落地：设计计划冻结与预注册

- `--plan-design` 生成 `design_plan.json`，记录受控变量（mode/k1/k2/seed/...）、
  样本量、功效口径、中止规则等；
- `--preregistration` 冻结 `preregistration.json`，与 `schemas/preregistration.v1.json`
  Schema 校验；`--compare-preregistration` 在分析期核对协议一致性；
- 差距：预注册字段仍以 JSON 键值对为主，`analysis_plan_hash` 等可选字段
  未独立实现（由 `frozen_source_tree_sha256` 与 `--compare-preregistration`
  覆盖门承担同等职责）。

## G2 已落地：多设备区组分配与核对

工具：`scripts/device_allocation.py`

- `allocate`：以种子区组（block = seed，同一区组全部臂在同一设备执行）为
  分配单元，避免设备差异与实验臂混杂；提供 `round_robin` / `lpt` 两种
  确定性策略，输出逐设备 × 模式计数矩阵、极差与区组粒度下界；
- `verify`：运行结束后从各运行目录 `environment.json` 自学习「别名 →
  物理设备身份」映射（`device_uuid` 优先，缺 UUID 回退 hostname + device_name），
  检测错位运行、身份种类冲突与别名共用物理设备；
- 输出格式版本：`smelt-isr/device-allocation/v1`，含源计划 SHA-256 与
  `allocation_id` 指纹；退出码 0/1/2 = 通过 / 核对失败 / 输入错误。

用法示例见 `docs/cli_reference.md` §12.2。

## G3 已落地：预注册外部注册锚点

工具：`scripts/preregistration_registry.py`

- `stamp`：对已冻结的 `preregistration.json` 生成伴随锚点文件
  (`smelt-isr/preregistration-registry/v1`：文件 SHA-256、`frozen_commit`、
  `study_id`、UTC 时间戳、可选 DOI/URL)，不修改预注册文件本身；
- `verify`：重算文件 SHA-256 与锚点比对（盖章后被改动即失败）、核对
  `frozen_commit`/`study_id`、校验时间戳；`--expect-anchor-id` 把锚点自身
  指纹纳入外部归档记录（与 `--verify-manifest --expect-manifest-sha256`
  同语义）；
- 未带外部标识（`registry.kind=local`）时警告：时间戳仍由研究者自证，
  上传 OSF/Zenodo 后回填标识重新盖章。

期望流程：冻结并提交预注册 → 上传注册平台 → 用平台标识盖章 → 锚点与
预注册文件一起归档。

## G4 已落地：序贯测试与中期观察点 α 花费校正

- `--sequential-testing` 声明中期观察点步数与 α 花费校正（O'Brien–Fleming /
  Pocock 边界），`--peek-ledger` 哈希链账本或 `--sequential-looks` 自报查看
  次数 K；
- `boundary_shape`（`obrien_fleming` 或 `pocock`）在预注册中声明，分析期
  `--compare --compare-preregistration` 未显式给出时按预注册补齐，显式
  冲突直接报错；
- 差距：未声明的步数上做中期结论仍属于序贯偷看，工具只能拒绝/报警，
  无法从技术上杜绝研究者在训练外查看中间指标。

## G5 已落地：序贯边界形状（--sequential-testing 的 boundary_shape）

- `obrien_fleming`：早期查看保守、末期宽松；
- `pocock`：各次查看同宽；
- 两种形状在同样 K 次查看下都控制 FWER = α，但对同一份数据可能给出
  不同的中期/最终判定；声明后不得在看到结果后再挑更容易通过的形状。

## G6 已落地：试点 → 确证 → 复制的升级路径

工具：`scripts/replication_ladder.py`

- 合法的复制预注册应当：新 `study_id`、全新种子集合、与上一轮一致的
  `primary_metric` 与 `direction`（除非用 `--allow-direction-flip` 显式声明
  方向是新研究问题）、把上一轮观测效应写进 `power.expected_seed_sd_relative`、
  在 `notes` 中写明与上一阶段的关系（引用了上一阶段 study_id 时必须
  同时声明 `meta_analysis` 块）；
- `--out` 报告的 `ladder_id`（输入文件的规范化 SHA-256 指纹）应与
  预注册文件、G3 注册锚点一起归档；
- 差距：工具只核对「声明值不低于试点观测值」，不能核对
  `expected_seed_sd_relative` 是否真的来自上一轮/试点的配对差值分布；
  这是研究者的如实声明义务。

## 已知缺口

| 编号 | 缺口 | 状态 |
|---|---|---|
| G1 | `analysis_plan_hash` 未作为独立字段落地 | 已被 `frozen_source_tree_sha256` 覆盖 |
| G4 | 未声明的中期查看无法从技术层面杜绝 | 需研究者自律，工具仅报警 |
| G6 | `expected_seed_sd_relative` 来源无法自动核实 | 需研究者如实声明 |
