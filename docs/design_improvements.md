# 实验设计与准备：方法学差距分析与改进路线

本文从**实验设计与准备**（训练开始前的设计动作）的角度盘点仓库现状、
指出尚未覆盖的差距，并给出可实施的改进路线。它与既有文档分工：

- [ANALYSIS_IMPROVEMENTS.md](../ANALYSIS_IMPROVEMENTS.md) —— 结果分析阶段的方法学改进；
- [DATA_PROCESSING_REVIEW_CHECKLIST.md](../DATA_PROCESSING_REVIEW_CHECKLIST.md) —— 数据处理口径清单；
- [experiment_protocol.md](experiment_protocol.md) —— 冻结 → 预注册 → 运行 → 统一解封 → 归档协议；
- [design_preparation.md](design_preparation.md) —— 先验功效、随机化区组、设计计划。

结论先行：仓库在「单一研究内」的设计-准备闭环（功效、区组、预算、
显存、试点校准、停止规则）已经非常完整；当前真正的差距集中在
**研究之间的编排**（处理网格预注册、多设备分配、外部时间戳、
测试集精度、探索→确证升级判据）。

## 1. 现状盘点

设计-准备阶段已覆盖的机制（均可在开跑前机器核对）：

| 机制 | 入口 / 模块 | 文档 |
|---|---|---|
| 冻结 → 预注册 → 运行 → 统一解封 | `--preregistration`、`EXPERIMENT_FREEZE` | experiment_protocol.md |
| 预注册双校验器（JSON Schema + Python） | `scripts/check_preregistration_consistency.py` | experiment_protocol.md §2 |
| 先验功效（解析 + 蒙特卡洛交叉验证） | `--plan-design`、`--design-simulate` | design_preparation.md §2/§2.5 |
| 试点校准与试点规模规划 | `--design-pilot-runs`、`pilot_size_plan` | design_preparation.md §2.3/§2.4 |
| 试点-正式协议可比性核对 | `pilot_evidence.comparability` | design_preparation.md §2.3 |
| 运行顺序随机化/平衡（拉丁方/Williams） | `--run-order` | design_preparation.md §3 |
| 显存可行性预检与启动门 | `--device-memory-gb` | design_preparation.md §2.6 |
| 预算-功效协商 | `budget_design` 块 | design_preparation.md §2.7 |
| 停止规则 / 排除标准 / 最小效应论证 | `stopping_rules`、`exclusion_criteria`、`min_effect_justification` | design_preparation.md §7 |
| 评估窗口功效规划（AR(1) 有效样本量） | `data.evaluation_design` | json_schemas.md |
| 阶段门禁聚合预检 | `--design-readiness` | design_preparation.md |
| 序贯查看的 α 花费校正（peek 账本） | `--sequential-testing`、`--peek-ledger` | cli_reference.md |
| 测试集访问账本（唯一解封） | `--test-ledger` | experiment_protocol.md §5 |
| 跨研究元分析前置声明 | `meta_analysis` 块 | design_preparation.md §8 |
| 盲分析与不可逆解盲记录 | `--blind-analysis`、`--unblind-with` | design_preparation.md §8 |

## 2. 差距清单（按优先级）

### G1（P0）：RQ2 的 (k1, k2) 处理网格无法进入预注册

**证据**：`exp/part_034_preregistration_schema.py` 要求
`comparisons` 的两臂为**模式名**（未知模式直接拒绝）；预注册
schema 没有把 `k1`/`k2`/`balance_coef`/`dense_fnn_hidden` 等结构轴
声明为处理单元的字段。因此「同一预算下比较
`(k1=1,k2=4)` vs `(k1=2,k2=2)`」这类 RQ2 网格研究只能作为探索性
运行——没有独立文件证明处理定义、网格枚举与逐格预算比例在
训练前已固定。`budget_match_report` 虽然能搜索推荐 `(k1,k2)`，
但该搜索本身发生在运行配置阶段，不是预注册声明。

**风险**：RQ2 的结论（「k1:k2 分配比例的影响」）缺乏确证地位；
事后挑选「好看的格子」不会被任何门拦截。

**提案（后续 PR，需独立评审）**：
1. 预注册新增可选 `treatments` 块：处理单元 = `mode + k1 + k2 +
   balance_coef + dense_fnn_hidden`（显式枚举，拒绝通配符）；
2. `comparisons` 允许引用 treatment label（`"A:k1=2,k2=2"` 形式），
   schema 同时拒绝「模式名与 treatment label 混用造成歧义」；
3. 逐格声明 `budget_ratio_vs_baseline`（来自 `mode_cost_profile`
   的解析 FLOPs 比），训练入口按实际配置复算并核对；
4. 设计计划 `runs` 条目带 treatment label，子进程核对身份。

**需要同步的可复现性产物**：`schemas/preregistration.v1.json`、
预注册 Python 校验器与一致性脚本、`docs/cli_reference.md`、
`docs/config_defaults.md`、`--self-test`、`tests/`、
`preregistration.example.json`。因涉及训练入口判定（`exp/` 的
机械拆分文件按仓库约定不追加新代码），本项需要按拆分器流程
重新拆分后再实现，故单列后续 PR。

### G2（P0）：多设备并行执行的分配设计（本次已实现）

**证据**：`算力申请.md` 明确「多卡/多节点仅用于并行独立的 run」；
`--run-order` 平衡的是**时间位置**（区组 = 种子，区组内臂轮换），
但把计划拆到多台设备并行时，「哪台设备跑哪些运行」没有设计：
设备间热特性、负载、驱动/微码差异会与臂混杂。每份运行目录的
`environment.json` 记录了物理 GPU UUID（`device_uuid`，
`exp/part_038_environment_snapshot.py`），但没有任何工具在
**分配时**利用它，也没有在**分析前**核对「实际执行设备 = 计划
分配」。

**风险**：并行拆分时臂效应与设备效应混杂；配对差值若跨设备
（同一种子的两臂在不同 GPU 上），设备差异直接进入配对差值。

**实现（本次落地）**：`scripts/device_allocation.py`：
- `allocate`：读取 `design_plan.json`，以**种子区组为分配单元**
  （同一区组的全部臂落在同一设备——配对差值在设备内完成，
  设备效应在区组间被种子方差吸收），把区组分配到声明的设备
  列表；`round_robin`（默认，按区组顺序轮转）与 `lpt`（按运行
  数贪心均衡）两种策略，确定性种子驱动；输出
  `device_allocation.json`（schema `smelt-isr/device-allocation/v1`，
  含源计划 SHA-256、逐设备 × 模式计数矩阵与极差、
  `allocation_id` 指纹）；
- `verify`：给定分配文件与运行目录列表，从各运行目录
  `environment.json` 自学习「别名 → 物理设备身份」映射
  （`device_uuid` 优先，缺 UUID 时回退 `hostname + device_name`），
  核对每个运行的实际身份与同别名多数派一致、且同一物理设备
  不被两个别名占用；任一不一致以非零退出码报告。

```bash
python scripts/device_allocation.py allocate \
  --from-plan runs/confirm/design_plan.json \
  --devices hostA/gpu0 hostA/gpu1 hostB/gpu0 \
  --out runs/confirm/device_allocation.json
python scripts/device_allocation.py verify \
  --allocation runs/confirm/device_allocation.json \
  --runs runs/confirm/smelt_seed42 runs/confirm/A_seed42 ...
```

**局限**：分配器不改训练协议、不参与 `plan_id`；它假设
「区组整体迁移」可接受（区组内顺序仍由 `--run-order` 平衡）。
后续 PR 可把分配文件接入套件父进程，让子进程像核对
`design_plan.json` 一样核对设备分配（需要动 `exp/` 拆分文件，
按仓库流程单列）。

### G3（P1）：预注册的外部注册锚点（本次已实现）

**证据**：预注册的时间性证明目前只有 git 提交历史——由研究者
自己掌控的版本库提供，属于「自证」。预注册方法学的标准组成
部分是**外部不可变时间戳**（OSF / Zenodo 等注册平台的登记
记录）。仓库协议要求把冻结产物上传不可变存储并记录 DOI
（experiment_protocol.md §1/§6），但没有工具把「登记事实」
与「具体那份预注册文件」机器可核对地绑定。

**实现（本次落地）**：`scripts/preregistration_registry.py`：
- `stamp`：对一份已冻结的 `preregistration.json` 生成**伴随
  锚点文件**（schema `smelt-isr/preregistration-registry/v1`）：
  文件 SHA-256、`frozen_commit`、`study_id`、ISO-8601 UTC
  时间戳，可选 `--identifier`/`--url`（回填注册平台 DOI/链接）。
  不修改预注册文件本身（锚点是独立产物，避免「为写锚点而改
  冻结文件」的循环）；
- `verify`：重算当前文件 SHA-256 与锚点比对（文件在盖章后
  被改动即失败）、核对 `frozen_commit`/`study_id` 一致、时间戳
  可解析。归档时把锚点与预注册文件、`design_plan.json` 一起
  放入只读目录。

```bash
# 冻结并提交预注册后、看到任何结果前：
python scripts/preregistration_registry.py stamp \
  --preregistration preregistration.json \
  --identifier 10.5281/zenodo.XXXXXXX \
  --out archive/preregistration_registry.json
# 归档复核：
python scripts/preregistration_registry.py verify \
  --preregistration archive/preregistration.json \
  --registry archive/preregistration_registry.json
```

**局限**：工具只能核对锚点与文件的一致性，不能证明时间戳
本身未被伪造——外部平台的不可变性仍是前提；锚点应在上传
平台后立即生成，并把 `--identifier` 回填。

### G4（P1）：测试集最终主张的精度规划

**证据**：`data.evaluation_design`（`exp/part_074_evaluation_design.py`）
把评估窗口的功效规划放在训练前，但规划对象是训练期验证指标
的固定评估窗口；测试集解封后的最终 CI 宽度由 test split 的
大小与窗口间自相关决定，设计阶段没有对应的「test 精度规划」。
`--test-ledger` 保证唯一解封，但不回答「解封时的区间有多宽、
这个宽度是否支撑最终主张」。

**提案**：把评估窗口功效规划扩展出 split 维度——`--plan-design`
按预注册 `data.test_fraction` 估算 test split 的合法窗口数，
用同一 `_ar1_effective_windows` 模型报告「test 窗口数在试点
sd/ρ̂ 下能支撑的 CI 半宽」，与 `evaluation_design.target_ci_width`
并列；不达标时在冻结前提示调大 `test_fraction` 或窗口步长。
需要同步：预注册 schema（`data.evaluation_design` 可选
`split: "test"` 维度或独立块）、训练入口核对、tests、
`docs/json_schemas.md`。

### G5（P1）：中期查看与序贯校正的衔接口径（本次已对齐文档）

**证据**：`exp/analysis/sequential.py` 与 `--sequential-testing`
（含 `--peek-ledger` 哈希链账本）已经实现了分析期的 α 花费
校正（O'Brien-Fleming / Pocock，union bound 标定）；但
design_preparation.md §7.1 在「中期观察」处仍写着「框架目前不
自动做 Pocock/O'Brien-Fleming 校正」，会诱导研究者在多 look
后不做校正地写报告。本次把该句修正为指向 `--sequential-testing`
的实际能力。

**遗留（后续 PR）**：预注册 `stopping_rules` 可选声明 boundary
形状与 look 计划（当前 `interim_look_steps` 只声明步数），
让「计划看几次、用什么边界」随预注册冻结；需要 schema 与
一致性脚本同步。

### G6（P2）：探索 → 确证 → 复制的升级判据（本次已实现）

**证据**：仓库在「单一研究内」的设计-准备闭环非常完整，但研究
**之间**的升级路径（试点 → 确证 → 复制）此前只有文字约定，没有
机器可核对的判据：试点结果是否被误写成效应主张、复制研究是否
原样复用种子集合、同一主指标上方向翻转（跨轮 HARKing）、引用
上一阶段却不声明 `meta_analysis` 就跨轮合并，都不会被任何门拦截。

**实现（本次落地）**：

- [replication_ladder.md](replication_ladder.md) —— 复制阶梯
  方法学页：三类阶段的纪律边界、升级判据、工具局限；
- `scripts/replication_ladder.py` —— 冻结前只读核对工具
  （schema `smelt-isr/replication-ladder/v1`）：试点/确证/复制
  三种模式（`--mode auto` 按输入推断），核对输入有效性、
  `study_id` 不得复用、种子集合不得完全重叠、方向翻转
  （`--allow-direction-flip` 显式豁免并记录）、跨轮合并必须
  走 `meta_analysis` 声明、确证功效输入不得低于试点观测
  （与 `--design-pilot-runs` 的单向上调同口径）、确证前置块
  （power/stopping_rules/exclusion_criteria）缺失警告；
  退出码 0/1/2，`--strict` 把警告升级为失败，报告带
  `ladder_id` 指纹随 G3 锚点一起归档。

```bash
# 确证 → 复制：冻结复制预注册前
python scripts/replication_ladder.py check \
  --next preregistration_replication.json \
  --prior archive/preregistration_confirm.json
```

**局限**：工具只核对判据下界（文本引用的完备性、效应承接的
如实性都超出静态检查范围）；通过判据不等于允许把试点结果写成
确证结论，确证主张的合法性仍由冻结 → 预注册 → 统一解封链保证。

### G7（P2）：设计评审摘要导出

**提案**：`--plan-design` 增加可选 `--design-summary-md`：把
`design_plan.json` 的运行矩阵、功效结论（含 `binding_contrast`
与敏感性表）、平衡审计、显存/预算协商渲染成单页 Markdown，
供合作者/统计评审在冻结前人工签字。JSON 是机器口径，评审
需要的是可读口径；两者都随设计计划归档。影响：
`docs/cli_reference.md`、tests、`--self-test`。

### G8（P1）：训练期逐检查点数据漂移监控已实现但未接线

**证据**：`exp/analysis/data_drift.py`（schema
`smelt-isr/data-drift/v1`）实现了「训练检查点处采样固定批次，
与完整 train/val 分布做字节/二元组/条件 JS 距离比较」的在线
漂移监控，模块头声明的动机是「采样器 bug、缩放截断或加权采样
导致训练批逐步偏离预期分布时，单次加载时审计无法发现」。但全
仓检索显示 `monitor_data_drift` / `compare_drift_records` 没有任
何调用点：`exp/mainflow/part_000.py` 的分析导入清单不含
`data_drift`，训练循环（`exp/mainflow/part_001.py`）也不采样。
该模块目前是**孤儿能力**——不存在任何入口能让一次真实训练产
生 `data_audit.data_drift` 记录（加载期的 K 块漂移扫描
`build_train_drift_scan` / `--train-drift-blocks` 是另一套已接线
机制，与本模块互补而不重叠）。

**风险**：训练期才出现的分布漂移（采样器退化、`train_scale`/
`mixture_spec` 加权路径的缺陷）在现有机制下只能靠加载期审计与
损失曲线间接推断；「漂移在训练期间可见」的目标实际未达成。

**附带缺陷（接线前必须修复）**：模块的 warn 阈值是写死的
0.10（byte/bigram/conditional 三口径同值），但每检查点只采样
`4 批 × 4 窗口 × (seq_len−1)` 个 token，与全 split 分布比较时
抽样噪声本身就远超该阈值——本差距登记时在完全均匀的语料上
实测 `conditional_js ≈ 1.32`。照原样接线会对
每个检查点报漂移（100% 假阳性），监控失去信号价值。修复应沿用
仓库既有口径：像 `build_shift_null_calibration`（part_061，已接
`--train-drift-blocks` 路径）那样对「同分布批次采样」做零标定，
把阈值换成样本量感知的分位数（或对每检查点记录本身附上零标定
分位数供事后判读），而不是固定 0.10。

**提案（后续 PR，需独立评审）**：
1. 阈值改为零标定分位数（复用 `shift_null_calibration` 模式），
   并把实测 JS、零标定分位数与判定三者一起落盘；
2. 训练循环按 `--data-drift-interval`（步数间隔，0 = 关闭，默认
   关闭以不改既有 run 的输出 schema）在检查点处调用本模块，结果
   并入 `data_audit.data_drift`；不参与任何硬门与早停（与模块头
   声明的只读约束一致）；
3. `compare_drift_records` 随归档审计一起给出「漂移是否随训练加
   剧」的判读。

**需要同步的可复现性产物**：`docs/cli_reference.md`、
`docs/config_defaults.md`、`--self-test`、`tests/`。因接线点在
`exp/mainflow/` 拆分文件内（按仓库约定不追加新代码），需按拆分
器流程重新拆分后再实现，故单列后续 PR。

## 3. 实施状态与可复现性影响

| 差距 | 状态 | 本次变更 | 可复现性影响 |
|---|---|---|---|
| G1 处理网格预注册 | 计划中 | 无 | 涉及预注册 schema，需独立 PR + 全量同步 |
| G2 多设备分配 | **已实现** | `scripts/device_allocation.py` + tests | 只读工具；不改 Config/统计口径/schema；不改 `.github/` 与 README |
| G3 注册锚点 | **已实现** | `scripts/preregistration_registry.py` + tests | 只读工具；不改预注册文件本身 |
| G4 test 精度规划 | 计划中 | 无 | 涉及 `data.evaluation_design` schema |
| G5 序贯校正口径 | **文档已对齐** | design_preparation.md §7.1 | 纯文档；无协议变化 |
| G6 升级判据 | **已实现** | `scripts/replication_ladder.py` + `docs/replication_ladder.md` + tests | 只读工具；不修改预注册文件本身；无 schema 影响 |
| G7 评审摘要 | 计划中 | 无 | 新增 CLI 参数时同步 cli_reference |
| G8 训练期漂移监控接线 | 计划中（阈值缺陷已登记，行为已回归测试锁定） | `tests/_core_DataDriftTests.py`（12 例） | 纯测试 + 文档；不改训练协议与输出 schema |

本次新增均为 `scripts/` 下的独立只读工具与 `tests/` 回归测试，
不触碰 `exp/` 拆分文件、预注册 schema、`Config` 字段与统计
口径；`README*.md` 与 `.github/` 未改动。
