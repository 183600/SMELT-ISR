# 数据处理科研方法改进（2026-12-03 批次，v3）

本文记录在 v1（2026-11-29 六项只读审计）与 v2（2026-12-02 设计蓝图）之后落地的第三批数据处理方法论改进。本批主题：**把「已实现但不可达」的能力接进真实运行，补上「单一切分点方差不可估计」的遗留缺口，并把数据版本冻结成独立可核对的清单**。约束不变：`.github/` 与 `README*.md` 绝不删除、修改或移动；所有新段只读、默认关闭、JSON 字段只增不改、schema 以 `smelt-isr/<name>/v1` 命名。

---

## 0. 本批修复的死代码与损坏实现（P0）

| 问题 | 位置 | 修复 |
| --- | --- | --- |
| `--domain-manifest` 被 argparse 解析后从未读取，`args.domain_manifest_evidence` 无人赋值，`--subpopulation-shift-audit` 在真实运行中永远降级为「未提供领域清单」 | `exp/part_049_data_plan.py`（`data_protocol_cli_setup`） | 与 `--time-order-manifest` 同一模式：一次性解析领域清单并写回 `args.domain_manifest_evidence` / `args.domain_manifest_sha256`；格式违规在训练入口早期 `ValueError`。子群体偏移审计首次可在真实运行中产出证据（清单 SHA-256 同时进入数据卡 provenance 与 `config.json` 的 `data` 段） |
| 数据血缘 `--export-data-lineage*` 三个标志被解析但没有任何消费点（死代码） | `exp/mainflow/part_000.py` | 训练流在 `audit_data_splits` 之后构建血缘并按显式路径导出 JSON/DOT/Mermaid，打印节点/边数 |
| 数据卡 `build_data_card` 无调用方（死代码） | `exp/mainflow/part_000.py` + 新 CLI 标志 | 新增 `--data-card`：构建数据卡、打印摘要、写 `<out>/data_card.json`，并随 `config.json` 的顶层 `data_card` 键归档（未启用时为 `None`，键只增不改） |
| `progressive_cleaning_workflow` 调用未定义的 `_freeze_dataset_state`（任何调用都 `NameError`）；`"x" in dir()` 判定函数内局部名恒为 False；`raw`/`n_train`/`step_kinds` 在显式 steps 路径从未赋值（`cleaning_kinds` 恒为空） | `exp/part_006_dataset.py` | 重写为单一表驱动实现：步骤 → cleaning_kinds 标签 → 清洗规划器（part_004/008/009 的既有实现，与 `ByteDataset.__init__` 完全同口径）；`_freeze_dataset_state` 以只读快照对象实现（覆盖 `build_data_processing_record` 读取的全部属性，有效训练集指纹按同一实现重算）；未知步骤显式 `ValueError`；需要群组边界的步骤在无分隔符语料上给出明确错误而不是规划器深处的异常 |
| `recommend_cleaning` 定义两次（约 200 行逐字节相同的重复定义，后者遮蔽前者） | `exp/part_006_dataset.py` | 删除第二份定义 |
| `recommend_cleaning` 把 memoryview 传给需要 bytearray 的规划器（`.find` AttributeError）；无分隔符时仍调用近重复规划器（ValueError） | `exp/part_006_dataset.py` | 改传 `dataset._raw_buffer`；完整性扫描用 memoryview 视图；近重复检查按群组前提跳过 |
| `schemas/data_manifest_schema.json` 不是合法 JSON（内嵌 Markdown 标题），且描述的 `--write-data-manifest` / `--data-manifest` 标志从未实现 | `schemas/data_manifest_schema.json` | 重写为与实现逐字段对应的合法 JSON Schema（见 §3） |

---

## 1. 种子化重切分敏感性审计（P0，回应 v1 §6 遗留项）

**动机**：v1 批次让单切分下的审计结论可辩护，但「换一个同样合理的切分点，结论是否稳定」仍不可回答——单一切分点的方差不可估计。协议冻结了 val/test 比例，但比例相同、边界落在相邻群组的切分同样合理；观测切分点承担了不可见的边界选择风险。

**实现**（`exp/part_066_resplit_audit.py`，段键 `resplit_sensitivity`，schema `smelt-isr/resplit-sensitivity/v1`）：

- 用 `count` 个确定性子种子（`sha256(base_seed:index)` 派生，局部 `torch.Generator`，无全局随机）重切语料：目标比例 = 标称值 × (1 + U(-0.5, 0.5))，切分点吸附到最近的群组边界（无分隔符时为字节位置），保持「train→val→test 按文件顺序互不重叠、群组不跨界」的协议；
- 边界按主协议同一累积语义选取（`train_end = N×(1-vf-tf)`、`val_end = N×(1-tf)`），任一侧不足 256B 的重切分丢弃并计数（不伪造小样本统计）；
- 每个重切分重算 train↔val 单字节 JS、二元组 JS（分块直方图，跨块二元组补计）与 val 未见字节值；
- 报告跨重切分 mean/sd/min/max，以及**观测切分点的 z 分数**；观测 JS 落在重切分分布之外（|z|>2）或二元组 JS 相对波动超披露线（sd/mean>0.5）时进 `warnings`（提示性）。

**接线**（与 2026-12-01 批次同一链条）：`--resplit-sensitivity-audit` / `--resplit-count`（2..64，默认 12）/ `--resplit-seed`（默认 20261203）→ `data_methodology_effective_settings` → `data_methodology_audit_kwargs` → `audit_data_splits` 扩展段 → 预注册 `data.methodology_extensions` 冻结（`resplit_seed` 仅在启用时核对，与 `shift_null_seed` 同口径）。与零假设标定同属「昂贵段」（每次重切分全量扫直方图），**不随 `--data-methodology-audit` 主开关自动启用**。

**局限**：重切分只覆盖 train/val 侧（test 尘封协议下不参与）；二元组直方图口径与全局审计一致但不含条件标签分布（P(y|x) 的重切分成本过高，属后续可选扩展）；抖动幅度 ±50% 是本审计的显式口径，重切分的实际比例逐条落盘。

---

## 2. 数据卡与数据血缘接线（v2 蓝图 P0/P1 项收尾）

数据卡（`smelt-isr/data-card/v1`）与数据血缘（`smelt-isr/data-lineage/v1`）的库代码已在 2026-12-02 批次落地但不可达。本批接线后：

- `--data-card`：从 CLI 口径、切分状态与 `data_audit` 证据生成 provenance/composition/preprocessing 与 `limitations.auto_hints`（train 内部非平稳、群组长度失衡、偏移超零假设、近重复阈值敏感、包含度盲区、时间清单核对失败、子群体欠代表），写 `<out>/data_card.json` 并随 `config.json` 归档；人为叙述字段（来源 URL/许可/收集方式）仍在预注册 `data.metadata` 声明，不在此伪造；
- `--export-data-lineage [FILE]`（+ `--export-data-lineage-dot/-mermaid`）：导出 raw→split→清洗→有效训练集→统计基线/模型训练的血缘图；eval 侧参与清洗判定时显式连边（`eval_splits_used_for_cleaning`），「测试集未读」的声明因此可核对；
- `config.json` 的 `data` 段新增 `domain_manifest_sha256`（键只增不改）。

## 3. 数据清单：把数据版本冻结成可核对的清单（v2 遗留 + 审计 §51.3）

**动机**：数据计划（data_plan）冻结协议口径（清洗开关、比例、依据），但没有独立于训练运行的「切分事实」清单：哪一段字节、多少窗口、什么指纹。归档复核时需要逐项核对语料、切分边界、有效训练集与窗口数没有被替换。

**实现**（`exp/part_067_data_manifest.py`，schema `smelt-isr/data-manifest/v1`，与重写后的 `schemas/data_manifest_schema.json` 逐字段对应）：

- `--write-data-manifest FILE`：用与训练入口完全相同的数据管线生成清单（逐 split 字节边界/内容指纹/窗口数/群组数、清洗规则、有效训练集指纹与剔除区间、`total_windows`）；`manifest_id` 是内容的规范化 SHA-256（排除 manifest_id 自身，无时间戳——同一语料 + 同一口径永远生成同一清单）；
- 同一冻结路径拒绝被不同内容的清单覆盖（与 `write_data_plan` 同一纪律）；被改写的文件（内容与 manifest_id 不一致）拒绝覆盖也拒绝核对；
- `--data-manifest FILE`：与当前 `--data` 语料逐项核对（`data_manifest_differences`：字段级差异列表），不一致以非零状态码退出；
- 两个入口互斥且不能与训练/对比/归档入口混用（`data_manifest_mode_error`），`--design-readiness` 的冲突清单同步收录。

与 `--audit-data` 互补：后者核对归档语料是否是原语料，数据清单核对切分事实是否被替换。

## 4. 测试与验证

- 新增 `tests/_core_DataProcessingWiringTests.py`（28 个用例，已注册进 `test_core.py`）：领域清单接线（解析/早失败/端到端子群体审计）、重切分审计（确定性、参数降级、协议比例、清洗口径、`audit_data_splits` 集成、生效设置/kwargs/预注册冻结链）、数据卡（字段/auto_hints）、数据血缘（构建/三种导出/eval 边披露）、渐进清洗（快照/标签/只读/确定性/无分隔符路径）、数据清单（schema 合法性、往返、防篡改、差异报告、模式互斥）；
- 全量回归：`python -m unittest discover -s tests`（783 个用例）通过；`ruff check .` 通过；`mypy` 的 7 个既有错误位于 `exp/_helpers.py`（基线即存在，与本批无关）；
- 端到端冒烟：真实训练流（`--data-methodology-audit --resplit-sensitivity-audit --subpopulation-shift-audit --domain-manifest --data-card --export-data-lineage*`）全链路产出 config.json 各段、`data_card.json` 与血缘文件。

## 5. 本批之后仍未完成（来自 v2 蓝图与审计遗留）

- 语义级（embedding）泄露检测（v2 §2）；
- 流式/增量审计（v2 §5，>10GB 语料）；
- 标注质量审计（SFT/RLHF，v2 §6）；
- 分词器一致性审计（v2 §7；管线仍为 byte-level，当前无分词器可审）；
- 评估窗口功效规划 + 预注册 `data.evaluation_design` 块（v2 §8）；
- 清洗消融（`--suite-cleaning-ablation`，v2 §9；渐进清洗工作流的修复为该实验形式补上了前置组件）；
- 跨实验审计缓存（v2 §10）；
- 文档/来源分层切分与来源外推切分（methodology_audit §15/§16）；
- 重切分敏感性向条件标签分布与近重复统计的扩展（计算成本考量，本批先覆盖单字节/二元组 JS）。
