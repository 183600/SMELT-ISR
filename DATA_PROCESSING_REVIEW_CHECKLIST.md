# SMELT-ISR 数据处理审查清单

本清单用于对数据处理管线的代码变更进行审查，确保科研方法在数据层面不出现泄露、污染或不可复现问题。清单项默认全部适用；任何一项无法通过的变更，必须在 PR 描述中说明豁免理由并记录在 `config.json` 的 `data_processing` 字段中。

> 约束：`.github` 目录下的 CI 配置文件与任何 `README*.md`（含所有语言版本）不得删除、移动或修改。本清单仅为审查辅助文档，不改变任何代码行为或硬门逻辑。

## 1. 切分与隔离（Split & Isolation）

- [ ] **先划分，再处理**：任何清洗/去重/损坏字节处理决策，仅基于 `train` split 的内容做出；`val`/`test` 的字节、切分位置、内容指纹在训练期间完全不变。
- [ ] **群组完整性**：启用 `--group-separator` 时，任何群组不得跨 split 边界；切分点必须吸附到群组边界。
- [ ] **测试集尘封**：默认 `--evaluate-test` 前 `test` 不被读取；训练集清洗默认只对照 `val`，不读取 `test` 内容。
- [ ] **测试内容参与清洗的豁免**：若显式 `--allow-eval-content-for-cleaning` / `--clean-train-against-test`，必须在 `config.json` 的 `data.train_cleaning.test_used_for_cleaning` 中记录，并参与受控变量协议核对。
- [ ] **重复评估样本硬门**：`val`/`test` 内部完全重复群组默认拒绝训练/解封，豁免需 `--allow-eval-duplicates` 并写入配置。

## 2. 清洗操作（Cleaning）

- [ ] **清洗开关必须有领域依据**：启用任一 `--drop-train-*` 清洗开关时，必须提供 `--domain-justification`，说明该字节/群组在本任务中确实是损坏/噪声，而非合法低频标签或结构分隔符。
- [ ] **不修补字节**：清洗只做整字节/整群组剔除，不做任何字节修补或插值。
- [ ] **清洗统计可追溯**：`data_audit.train_cleaning` 中必须记录 `dropped_bytes`、`kept_bytes`、`drop_fraction`、`post_clean_train_bytes` 与 `effective_train_sha256`。
- [ ] **清洗删除偏差披露**：若清洗触发 `deletion_bias`（byte_js / bigram_js 超阈值，或 drop_fraction 超阈值），必须在分析中说明清洗/未清洗运行的指标不可直接比较。
- [ ] **清洗区间不进入训练窗口**：清洗后的训练窗口起点不得触碰任何被剔除的区间（已由 `probe_data_pipeline` 的 `train_cleaning_checked` 覆盖）。
- [ ] **近重复清洗只读审计优先**：启用 `--drop-train-near-duplicate-groups` 前，应先用 `--near-duplicate-audit` 只读查看重复程度与阈值敏感性。

## 3. 分布偏移与标签噪声（Distribution Shift & Label Noise）

- [ ] **越界 token 硬门**：训练/验证集发现越界 token（<0 或 >255）时，默认模式警告、`--strict-data-audit` 时拒绝。
- [ ] **UTF-8/NUL 损坏硬门**：发现无法 UTF-8 解码的字节或 NUL 字节时，默认模式按占比阈值警告、`--strict-data-audit` 时拒绝。
- [ ] **val 标签噪声告警**：val 用于 checkpoint 选型与早停，val 含任何标签噪声时必须显式提示（当前已默认告警）。
- [ ] **分布偏移阈值**：单字节/二元组/条件 JS 距离超过 `_AUDIT_SHIFT_WARN`（0.1）时告警；`--max-byte-shift/--max-bigram-shift/--max-conditional-shift` 可升级为硬门。
- [ ] **边界漂移审计**：`temporal_boundary_shift` 检查 train 尾↔val 头的字节分布突变，超过阈值时告警。
- [ ] **未见标签占比**：评估集中训练集从未出现的字节类占比超过 `_AUDIT_UNSEEN_LABEL_WARN`（1e-4）时告警，并说明不可约外推误差。

## 4. 泄露检测（Leakage Detection）

- [ ] **窗口签名扫描**：跨 split 重复窗口默认拒绝训练；扫描覆盖率不足（stride>1）时必须披露残余风险。
- [ ] **内容定义分块指纹**：跨 split 共享块作为窗口抽样的兜底，检测错位/近似重复。
- [ ] **群组级精确内容去重审计**：跨 split 完全相同的群组必须进入 `leakage_violations`。
- [ ] **近重复评估集审计**：`val`/`test` 内部近重复与 `val↔test` 近重复分别报告，不混为一谈。
- [ ] **`--allow-data-leakage` 豁免记录**：豁免泄露硬门时，事实必须写入 `config.json` 与受控变量协议，跨运行对比时不得静默忽略。

## 5. 统计功效与清洗影响（Statistical Power & Cleaning Impact）

- [ ] **清洗对有效样本量的影响**：清洗删除的字节比例必须与 `effective_train_bytes` / `effective_windows` 一起报告。
- [ ] **清洗对 MDE 的影响**：基于清洗后的有效训练字节数，重新估算 80% 功效下的最小可检出效应（MDE），并与未清洗 baseline 对比。
- [ ] **所需种子数补偿**：若清洗导致种子间方差增大，报告维持相同统计功效所需的额外种子数。
- [ ] **伪重复检测**：同一种子的重复运行目录被折叠为单个观测，不增加 n/df；`--compare` 必须能识别并标记伪重复。

## 6. 数据卡与来源溯源（Data Card & Lineage）

- [ ] **数据卡生成**：启用 `--data-card` 时，必须生成 `smelt-isr/data-card/v1` 段，包含 provenance/composition/preprocessing/limitations.auto_hints。
- [ ] **数据血缘导出**：启用 `--export-data-lineage` 时，必须导出 raw→split→清洗→有效训练集→模型训练的节点与边。
- [ ] **人为叙述不伪造**：数据卡中来源 URL/许可/收集方式等人为叙述字段，必须在预注册 `data.metadata` 中声明，不得在数据卡中伪造。
- [ ] **分区指纹一致性**：`split_sha256` 必须与实际切分位置逐位一致，`--compare` 会核对。

## 7. 确定性与复现性（Determinism & Reproducibility）

- [ ] **双跑位级一致**：相同数据 + 相同数据处理参数，两次独立运行的 `effective_train_sha256` 与 `split_sha256` 必须逐位一致（每次运行的数据审计都会执行 `verify_data_processing_reproducibility`，结果写入 `data_audit.data_processing_reproducibility`，不一致时数据质量评分卡会告警；没有单独的 CLI 开关）。
- [ ] **RNG 状态存档**：Python/NumPy/PyTorch/CUDA 随机种子状态随 `last.pt` 存档，`--resume` 时逐位恢复。
- [ ] **固定评估窗口**：评估窗口起点不可随机，跨模型与恢复运行逐位对齐。
- [ ] **数据处理协议记录**：`build_data_processing_record` 必须记录 `raw_train_bytes`、`effective_train_bytes`、`statistical_fit_scope="train_only"`、`effective_train_sha256`、`split_sha256`。

## 8. 预注册与冻结（Preregistration & Freeze）

- [ ] **清洗开关预注册**：训练集清洗开关与阈值必须在预注册中声明，训练后不得修改。
- [ ] **数据指纹冻结**：预注册中的 `data.sha256` 必须与实际语料指纹一致，不一致时拒绝启动。
- [ ] **代码提交冻结**：预注册中的 `frozen_commit` 必须与实际 git commit 一致，工作区必须干净。
- [ ] **数据处理方法论扩展冻结**：`--data-methodology-audit` 等扩展段的生效设置必须与预注册的 `data.methodology_extensions` 逐键核对，训练前冻结、不得事后改。

## 9. 外部基准污染与有效数据量（2026-12-17 批次）

- [ ] **外部基准污染审计**：声称「基准 X 上泛化」的实验，冻结 data plan（`--write-data-plan`）之前必须用 `scripts/check_benchmark_contamination.py` 对语料与该基准跑一次 n-gram 污染审计，报告 JSON 随数据准备材料归档；语料指纹变化（清洗、换文件）后必须重跑。
- [ ] **污染命中人工核验**：train 侧基准字节覆盖率非零时，必须逐条核验 `train_covered_spans` 并把判定（确有污染 / 高频短语 / 基准是语料子集）写进数据准备记录；确有污染时不得声称「基准未污染」，或在预注册中显式披露污染范围。
- [ ] **污染审计与训练同口径**：审计的 `--val-fraction`/`--test-fraction` 必须与训练参数一致；群组吸附语料的边界归属差异须在解读中说明。
- [ ] **有效数据量口径**：train 内部重复率不可忽略（`scripts/summarize_effective_train_data.py` 的有效唯一占比 < 0.9）时，数据规模表述与 MDE/种子规划必须按有效唯一占比折算，不得只用总字节数。
- [ ] **有效数据量与清洗口径不混用**：启用过清洗的运行用 `cleaning_statistical_impact` 的清洗后口径，未清洗运行用本工具口径；两者不得并排比较而不声明。

## 审查通过标准

全部必选项（无 `[ ]` 前缀的硬门项）必须通过；任何未勾选的硬门项视为审查不通过，变更不得合入主分支。非硬门项未通过时，必须在 PR 描述中记录豁免理由及补救计划。
