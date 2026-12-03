# 数据处理科研方法改进（2026-12-03 批次，v4）

本文记录在 v1（2026-11-29 六项只读审计）、v2（2026-12-02 设计蓝图）、v3（2026-12-03 死代码修复与数据清单）之后的第四批数据处理方法论改进。本批主题：**把训练分布从「按字节数隐式决定」升级为研究者可显式声明的文档级采样协议，并把跨目录的测试集一次性解封从「自觉」变成「默认可强制」**。约束不变：`.github/` 与 `README*.md` 绝不删除、修改或移动；所有新段只读、默认关闭、JSON 字段只增不改、schema 以 `smelt-isr/<name>/v1` 命名。

---

## 1. 文档级加权采样（`--doc-weights`）

**动机**：既有管线的训练窗口在合法起点上均匀采样——每个字节窗口被抽到的概率相同，长文档按**长度比例**获得全部采样质量，研究者无法按文档（群组）质量/来源调整训练分布。这是现代 LM 数据整理（quality-weighted sampling）的标准手段，此前缺失；且「权重清单一旦给定，实际生效的采样分布是否与声明一致」此前没有任何核对手段。

**实现**（`exp/part_068_doc_weighting.py` + `exp/part_006_dataset.py`，schema `smelt-isr/doc-weighting/v1`）：

- 清单格式与领域清单（part_064）同风格：JSONL 每行 `{"group_id": i, "weight": w}`；`group_id` 为语料群组序号，必须连续覆盖 `0..N-1` 且不重复（`N` 与语料真实群组数核对）；`weight` 为有限非负数且至少一个大于 0；多余字段照录告警但忽略；
- 采样语义：`P(窗口起点 s) ∝ w_g(s)`（起点位置归属 `max{i: group_start_i <= p}` 的群组，与 `group_ids_for_starts` 同一口径，前导分隔符并入第一个群组）；同一群组内部仍均匀；权重 0 的文档永不进入训练批（等价于软剔除，不改动 val/test 字节）；
- 与清洗交互：被清洗区间内的起点权重置 0（逐起点权重 = 群组权重 × 合法起点掩码），加权采样永远落在合法起点集合内；
- 随机性：一次 `torch.rand` + `searchsorted` 完成抽样，只依赖训练循环传入的局部 `torch.Generator`，不触碰全局 RNG；未提供权重时与既有均匀路径逐位一致（不改变随机流，旧运行完全不受影响）；
- 可核对性（协议记录 `data.processing.doc_weighting`，只在启用时写入，未启用时协议记录与旧运行逐位一致）：
  - 清单文件 SHA-256 与**生效逐起点权重向量**的 SHA-256（后者捕获「权重 × 清洗区间相互作用」后的真实采样表）；
  - 分布偏移量化：加权相对均匀采样的群组质量总变差（TV）、最大群组份额前后对比——「加权改变了模型看到的数据」可被审计而不是被忽略；
  - 群组计数：参与采样/零权重/零合法起点的群组数、有效窗口起点数。

**接线**（与 2026-12-01/03 批次同一链条）：

- CLI：`--doc-weights FILE`（需要 `--group-separator`，`data_protocol_cli_setup` 与 `ByteDataset` 双重校验）；`build_byte_dataset` 统一读取清单，数据计划入口（`--write-data-plan`）与训练入口共用同一权重口径；
- 预注册：`doc_weighting` 经 `data.processing` 块进入数据计划的 `preregistration_data_block`，随预注册冻结；`preregistration_data_error` 对声明键逐键核对（`data.processing` 在 JSON Schema 中允许扩展键，无需改 schema）；
- resume：`args.data_doc_weighting_sha256` 随检查点/tracking 记录；`resume_doc_weighting_change_error` 在指纹变化（清单被改、加权被关闭）时拒绝续跑，旧检查点缺字段时降级为提示；
- `--compare`：`comparison_protocol.doc_weighting_sha256` 加入受控变量协议——加权与未加权（或不同清单）的运行不是同一数据协议，不能直接对比；
- `metrics.jsonl` 首行 tracking 头带 `data_doc_weighting_sha256`（曲线脱离 config.json 仍可核对采样分布版本）。

**已知披露边界**：参考基线（uniform / unigram / n-gram）仍按**未加权**的有效训练字节计数拟合；加权采样改变的是神经网络看到的窗口分布，二者的口径差由 `group_mass_total_variation` 显式量化并随协议落盘。若需要「与加权采样同分布」的参考基线，属后续扩展（按群组权重加权字节直方图）。

---

## 2. 跨目录测试集一次性解封：环境变量账本

**动机**：`--evaluate-test` 的一次性协议依赖研究级账本（`--test-ledger`）强制「同一测试集只解封一次」；默认账本只写在输出目录内，「只防同目录重复」——同一测试集被多个候选目录各评估一次时，跨目录约束全凭研究者自觉。

**实现**（`exp/part_041_run_records.py`）：

- 新增 `effective_test_ledger_path(args)`：显式 `--test-ledger` > 环境变量 `SMELT_ISR_TEST_LEDGER` > None（维持旧行为）；
- 三个消费点（全新训练前的封条检查、`--evaluate-test` 解封检查、`--final-test-comparison` 汇总）统一改走该解析函数；
- 账本取自环境变量时打印 `[info]`（区分于显式标志），两者都缺失时维持原有 `[warn]`；
- 批量实验/CI 只需在入口设置一次环境变量，所有候选运行（未显式给账本路径时）共享同一份账本，跨目录重复解封被默认拒绝（`--allow-repeat-test-access` 显式豁免并记账，行为不变）。

---

## 3. 顺手修复：帮助/报错文案损坏

`exp/mainflow/part_000.py` 的 4 条 argparse 帮助文本与 1 条 resume 封条报错中混入了 6 处 `.clamp_min(1e-10)` 代码碎片（历史批次损坏），已清除。纯文案修复，不改变任何行为与字段。

---

## 4. 测试与验证

- 新增 `tests/_core_DocWeightingTests.py`（20 个用例，已注册进 `tests/test_core.py`）：
  - 清单读取：合法清单、重复/缺口/负权重/全零/群组数不符/多余字段告警只读、文件缺失；
  - 构造入口：无分隔符拒绝、坏清单拒绝、全零拒绝；
  - 采样语义：经验分布与独立重算的期望份额一致（0.03 容差）、零权重群组绝不出现、确定性、清洗区间交互（被剔除群组带最大权重时采样仍全部合法）；
  - 协议记录：只在启用时写入、偏移量化字段、指纹随清单变化；
  - resume 语义与 `--compare` 协议字段；
  - 账本环境变量：显式 > 环境变量 > None。
- 端到端冒烟：小语料训练（`--doc-weights`）→ `config.json` 协议、`comparison_protocol`、`metrics.jsonl` 首行、`final` 记录全部带指纹；环境变量账本下第二个候选目录 `--evaluate-test` 被拒绝；改动权重清单后 resume 被拒绝、相同清单 resume 通过。
- 全量回归：`unittest discover` 803 个测试通过（1 个既有跳过）；`ruff check` 与 `mypy` 通过；`experiment.py --self-test` 通过。
