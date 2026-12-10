# 数据处理科研方法改进（2026-12-10 批次，v5）

本文记录在 v1（2026-11-29 六项只读审计）、v2（2026-12-02 设计蓝图）、
v3（2026-12-03 死代码修复与数据清单）、v4（2026-12-03 文档级加权采样
与测试集账本）之后的第五批数据处理方法论改进。本批主题：**把「清洗
是否真的有用」从先验声明变成受控消融实验**（v2 蓝图 §9 的 P3 项
`--suite-cleaning-ablation`；v3 §5 的遗留清单据此划掉一项）。

约束不变：`.github/` 是 CI 配置、`README*.md`（含所有语言版本的
README）是项目说明文档，均**绝不删除、修改或移动**；本文不改动它们。
所有新段默认关闭、JSON 字段只增不改、schema 以
`smelt-isr/<name>/v1` 命名。

---

## 0. 动机：清洗决策一直缺少因果证据

既有数据管线在清洗卫生上已非常严格（先划分后处理、群组不跨界、
删除偏差审计、近重复敏感性、v4 的加权采样协议），但**清洗本身的效果
从未被实验检验**：`data_plan` 冻结的是清洗开关与依据（领域正当性），
`data_audit.deletion_bias` 量化的是「被删 vs 保留」的分布差异——
两者都只回答「删掉的数据长什么样」，不回答「删掉它们让 val 指标
变好还是变坏、好多少」。清洗的收益一直是先验断言：

- 近重复清洗的阈值（0.8）在预注册里冻结，但「这一档阈值剔除的字节
  对下游指标的因果贡献」没有任何输出；
- 多种清洗同时启用时（去重 + 共享块 + 近重复 + 退化剔除），各自的
  边际贡献不可分离——删除字节高度重叠时，归因给哪一种全凭叙述；
- 清洗消融（v2 §9）正是为这个问题设计的实验形式，v3 修复渐进清洗
  工作流时明确把它列为「前置组件已就绪」的后续项。

## 1. 实现（`exp/part_073_cleaning_ablation.py`，已落地）

### 1.1 处理单元与臂设计（坐标式单因子）

处理单元表 `CLEANING_ABLATION_KINDS` 把训练集清洗划分为 7 个
kind（键名与 `COMPARISON_PROTOCOL_KEYS` / 预注册 `data.cleaning`
完全一致）：`dedup`、`shared_chunks`、`near_dup`（含 threshold /
shingle_bytes 参数）、`corrupt_groups`、`corrupt_bytes`、
`degenerate_groups`、`degenerate_runs`。`clean_train_against_test`
不是 kind：它是跨 split 清洗的读取范围修饰符（val vs val+test），
在声明为 True 的套件里随引用它的臂保持一致，只在 noclean 臂剥离
（没有清洗时该组合会被数据协议校验直接拒绝）。

臂构造（`cleaning_ablation_arm_configs`）：

- `noclean`：全部清洗关闭（参照臂）；
- `full`：与命令行声明完全一致（处理臂）；
- `{kind}_only`：只保留该 kind、其余关闭——每个清洗种类的边际
  效应与「全部一起开」区分开；
- 只启用一种 kind 时 full 与该 only 臂是同一配置：去重后 full 臂
  兼任该 kind 的单因子臂，不重复训练。

**参数受控**：近重复的 `--near-duplicate-threshold` /
`--near-duplicate-shingle-bytes` 在**所有臂**显式携带同一声明值
（包括 noclean）。否则 noclean 臂回退 CLI 默认值，协议里的
`near_duplicate_threshold` 会「假性不同」，触发与处理无关的受控
变量违规；参数是套件级受控常量，只有 kind 的开/关是处理。

### 1.2 接线（与既有套件同一链条）

- CLI：`--suite-cleaning-ablation` 与 `--cleaning-ablation-kinds`
  （声明本轮必须覆盖的 kind，缺覆盖报错，防止「只消融好走的轴」）；
  与其它套件互斥、必须配合 `--seeds`（≥3，`--allow-underpowered`
  显式豁免）、强制 `--hypothesis`（`--skip-hypothesis-check` 豁免）；
- argv 卫生：`strip_sweep_args` 扩展 `extra_bool_flags` /
  `extra_single_value_flags`——清洗开关与近重复参数从透传 argv
  剥离，再由计划条目的 `extra_cli` 逐臂显式重建。臂间差异只来自
  计划声明，不来自「argv 里恰好还留着什么」；
- 设计计划：复用 `write_design_plan`（`kind="cleaning_ablation"`）、
  顺序方案（randomized/counterbalanced/williams）、失败策略、功效门
  与算力门。臂的处理身份（`cleaning_arm`/`cleaning`/`extra_cli`）
  随计划指纹冻结——看到结果后改臂配置会让 `plan_id` 失配，子进程
  开跑前照常逐项核对分配；
- 因子声明（`cleaning_ablation_factor_keys`）：实际在臂间变化的
  清洗开关 + `split_sha256` + `effective_train_sha256`（逐 split
  指纹与有效训练集指纹是处理的**下游结果**，必须声明为因子，否则
  受控变量检查会把处理效应误报为协议违规）；`--compare-factors`
  在该套件下被显式拒绝（分组因子由计划自动声明）。

### 1.3 分析（`analyze_cleaning_ablation`，schema `smelt-isr/cleaning-ablation/v1`）

报告写 `<out>/cleaning_ablation.json`：

- **臂摘要**：每臂的指标 Mean±Std/min/max、参与种子、清洗配置，
  以及从各运行 `metrics.jsonl` final 记录回读的**删除量**
  （`dropped_train_bytes`、`dropped_bytes_by_reason`、
  `effective_train_bytes`）——效应量与「实际删了多少」在同一份
  报告里对照，因果解读不脱离删除偏差证据；
- **计划内对比**（全部相对 noclean 参照、按种子配对）：
  - `full − noclean`：整条声明清洗管线的总效应；
  - `{kind}_only − noclean`：单清洗种类的边际效应；
  - 每条对比给出配对 t（effect/p）、Wilcoxon 符号秩与
    rank-biserial、逐种子方向计数（n_better/n_worse/n_tie）、
    相对参照均值的相对差；家族 = 计划声明的全部对比，
    Holm 步降校正随报告落盘（`p_value_holm` /
    `significant_holm`）；
  - 只启用一种 kind 时总效应与边际效应是同一次对比，不重复计入
    Holm 家族；
- **受控变量核对**：`check_controlled_variables` 以声明因子口径
  全键核对；violations 随报告落盘，核对不通过时摘要打印警告。

### 1.4 已知披露边界

- **预注册不适用**：预注册的 `data.cleaning` 按单次运行严格核对，
  而该套件的处理正是清洗开关本身。设计冻结由 design_plan.json 承担
  （臂集合/顺序/计划指纹/功效门/停止规则），按臂预注册属后续扩展；
  混用会被启动前校验直接拒绝（mainflow 与库函数双重检查）。
- **参考基线口径**：uniform/unigram/n-gram 参考基线按各臂自身的
  有效训练字节拟合（与训练同口径）；跨臂比较的是神经指标，参考
  基线只作为每臂内部的合理性锚点。
- **边际效应不可相加**：多种清洗删除的字节高度重叠时，
  `Σ(kind_only − noclean)` ≠ `full − noclean`；报告 note 显式披露
  这一点，重叠度可用各臂 `dropped_bytes_by_reason` 对照。

## 2. 测试与验证

- 新增 `tests/_core_CleaningAblationTests.py`（9 个测试类、33 个
  用例，已注册进 `test_core.py`）：臂构造（单/多 kind、参数受控、
  读取范围）、计划（标签唯一、显式 CLI、mode/balance 受控、确定性）、
  启动校验（无清洗/kind 声明/预注册拒绝）、因子声明、
  `strip_sweep_args` 扩展与默认行为不变、Holm 校正、分析报告
  （对比数值、缺失种子披露、受控变量违规、删除段）、删除量回读、
  CLI 接线（互斥/必填/`--plan-design` 产出 cleaning_ablation 计划）；
- 全量回归：`python -m unittest discover -s tests`（899 个用例）
  通过；`ruff check .` 通过（新增文件零告警）；mypy 无新增错误；
  `python experiment.py --self-test` 通过；
- 端到端冒烟：真实 12 运行清洗消融（dedup + near_dup × 3 种子，
  CPU、30 步）全链路产出 design_plan.json 与 cleaning_ablation.json，
  受控变量核对通过、臂删除量与近重复清洗的已知行为一致。

## 3. 本批之后仍未完成（承接 v3 §5 清单）

- 语义级（embedding）泄露检测（v2 §2）；
- 流式/增量审计（v2 §5，>10GB 语料）；
- 标注质量审计（SFT/RLHF，v2 §6）；
- 分词器一致性审计（v2 §7；管线仍为 byte-level）；
- 评估窗口功效规划 + 预注册 `data.evaluation_design` 块（v2 §8）；
- 跨实验审计缓存（v2 §10）；
- 文档/来源分层切分与来源外推切分（methodology_audit §15/§16）；
- 重切分敏感性向条件标签分布与近重复统计的扩展；
- 按臂预注册（清洗消融的 `data.cleaning_ablation` 预注册块）。
