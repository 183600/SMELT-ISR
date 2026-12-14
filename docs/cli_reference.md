# SMELT-ISR CLI 参数完整参考

本文档按功能分章节列出 `experiment.py` 的全部 CLI 参数、默认值与使用示例。旨在防止研究者因误用参数导致方法学错误（如只跑 `A` 不跑 `local_base_k2` 导致无法归因延迟合并效应；以命令行覆盖预注册导致协议失效）。

所有参数均保持向后兼容，新增参数默认关闭，旧命令行行为完全保持。

## 1. 核心运行参数

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--data` | 路径 | 必填 | UTF-8 纯文本语料文件（如 `corpus.txt`） |
| `--mode` | `base\|smelt\|A\|B\|local_base\|local_base_k2\|B_early\|dense\|ngram` | `B` | 实验模式。`A`/`B` 为延迟合并；`local_base_k2` 只改合并时机（机制对照）；`local_base` 等专家计算量（性能对照）；`B_early` B 的等计算量合并位置对照；`dense` 稠密基线 |
| `--top-k` | int | 2 | 基线路由宽度（MoE 单次前向 Top-k） |
| `--k1` | int | 2 | 第一轮路由专家数（A/B/局部延迟合并） |
| `--k2` | int | 2 | 第二轮路由专家数 |
| `--steps` | int | 2000 | 总训练步数 |
| `--seed` | int | 42 | 单随机种子（单次运行） |
| `--seeds` | int 列表 | `[42]` | 多随机种子（套件/对比运行，≥2 个时强制 `--hypothesis`） |
| `--out` | 路径 | `runs/<name>` | 输出目录，生成 `config.json`/`metrics.jsonl`/`best.pt`/`last.pt`/`routing.json` |
| `--resume` | 路径 | 无 | 从检查点恢复训练（`last.pt`），需保证数据与总步数一致 |

**示例：**
```bash
python experiment.py --data corpus.txt --mode B --top-k 2 --k1 2 --k2 2 \
  --steps 2000 --seed 42 --out runs/B_seed42
```

## 2. 训练协议参数

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--balance-coef` | float | 0.01 | 负载均衡辅助损失系数；跨 `k1/k2/top-k` 比较时应按 `balance_coef × 有效路由宽度` 不变折算 |
| `--residual-scaling` | `paper\|global` | `paper` | `paper`：循环区域子层残差按 1/r 缩放；`global`：全局作用于所有区域 |
| `--lr` | float | 1e-4 | 学习率（基线调参选出 winner 后填入） |
| `--lr-schedule` | 字符串 | cosine | 学习率调度策略（论文复现用 `--paper-protocol` 时为 wsd） |
| `--batch-size` | int | 8 | 批大小 |
| `--grad-clip` | float | 1.0 | 梯度裁剪阈值 |
| `--weight-decay` | float | 0.01 | 权重衰减 |
| `--warmup-steps` | int | 100 | warmup 步数 |
| `--early-stop-patience` | int | 5 | 早停容忍度 |
| `--early-stop-min-delta` | float | 1e-4 | 早停最小改善量 |
| `--amp-dtype` | `float16\|bfloat16` | 硬件自动 | 混合精度 dtype（受控变量，跨设备比较应固定） |
| `--sanity-batch-size` | int | 4 | 训练前过拟合检查批次数 |
| `--sanity-loss-threshold` | float | - | 训练损失阈值 |
| `--sanity-acc-threshold` | float | - | 下一 token 准确率阈值 |
| `--sanity-only` | 标志 | 否 | 只跑 sanity check，不开始训练 |
| `--skip-sanity-check` | 标志 | 否 | 显式跳过检查（已充分验证的前提下） |

**示例：**
```bash
python experiment.py --data corpus.txt --mode smelt --top-k 2 --steps 2000 \
  --seed 42 --balance-coef 0.01 --residual-scaling paper --out runs/smelt_seed42
```

## 3. 数据管线参数

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--split-policy` | `contiguous\|chronological` | `contiguous` | `contiguous`：按文件顺序连续前缀切分，**不声称时间切分**；`chronological`：必须配合 `--time-order-manifest` |
| `--val-fraction` | float | 0.05 | 验证集比例 |
| `--test-fraction` | float | 0.05 | 测试集比例 |
| `--group-separator` | 字符串 | 无 | 群组分隔符（如 `\n\n`、`<|doc|>`），切分位置吸附到群组边界，零交叉 |
| `--time-order-manifest` | 路径 | 无 | 时间戳清单（JSONL/ISO-8601），`chronological` 策略必填，时间戳非单调不减时拒绝启动 |
| `--entity-manifest` | 路径 | 无 | 实体清单（群组序号 → entity_id），同一实体跨 split 默认拒绝训练 |
| `--deduplicate-train-groups` | 标志 | 否 | 从 train 剔除与 val 内容完全相同的群组（默认只用 val 决定删除，test 不参与） |
| `--drop-train-shared-chunks` | 标志 | 否 | 剔除与 val 共享连续字节块的整个训练群组 |
| `--drop-train-near-duplicate-groups` | 标志 | 否 | 按字节 k-shingle Jaccard 相似度剔除与 val 近重复的训练群组 |
| `--drop-train-corrupt-bytes` | 标志 | 否 | 只从 train 剔除无法 UTF-8 解码的字节与 NUL 字节（不修补） |
| `--drop-train-degenerate-runs` | 标志 | 否 | 只从 train 剔除 ≥64B 单一字节连续段 |
| `--domain-justification` | 字符串 | 无 | 启用任何清洗开关必须提供领域依据，否则拒绝启动 |
| `--allow-eval-content-for-cleaning` | 标志 | 否 | 允许 test 内容参与训练集删除决策，`config.data.eval_content_access.test_content_used=true` |
| `--clean-train-against-test` | 标志 | 否 | 近重复清洗时同时含 test |
| `--max-byte-shift` / `--max-bigram-shift` / `--max-conditional-shift` | float (0~1) | 未设置 | train/val 分布 JS 距离硬门，超过即拒绝训练/解封 |
| `--strict-data-audit` | 标志 | 否 | 越界 token/非法 UTF-8/NUL 时拒绝训练/解封，默认仅警告 |
| `--allow-data-leakage` | 标志 | 否 | 审计发现跨 split 重复时放行，豁免写入 `config.json`，不能当无泄露证据 |
| `--allow-corrupt-test-labels` | 标志 | 否 | test 存在越界 token/非法 UTF-8/NUL 时放行解封，豁免写入配置 |

**示例：**
```bash
python experiment.py --data corpus.txt --mode B --group-separator '\n\n' \
  --val-fraction 0.05 --test-fraction 0.05 --out runs/B_grouped
```

## 4. 评估参数

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--evaluate-test` | 标志 | 否 | 训练结束后唯一一次测试集评估；重复传参被拒绝，避免测试集变隐式验证集 |
| `--eval-bootstrap` | int | 500 | 基于固定评估窗口的 bootstrap 95% CI 重采样次数，0 关闭 |
| `--eval-bootstrap-block` | int | 1 | N>1 时用循环移动块 bootstrap 重采样连续窗口 |
| `--common-step` | int | 无 | 训练前固定共同步数，派生 `*_at_common_step` 选型无关派生口径；未指定时取各运行最后验证步最小值（数据依赖，非无偏） |

**示例：**
```bash
python experiment.py --data corpus.txt --mode B --out runs/B_seed42 --evaluate-test \
  --common-step 2000 --eval-bootstrap 500
```

## 5. 统计与对比参数（`--compare`）

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--compare` | 运行目录列表 | 无 | 受控变量检查 + Mean ± Std 显著性检验 + 等价性检验 (TOST) + 脆弱性分析 (属性/脱落界) + 收敛速度对比。默认要求声明因子 (`mode,k1,k2,balance_coef,seed,dense_fnn_hidden`) 之外的设置逐项一致；任何优化器、学习率、步数、AMP/设备、final 指标口径或数据协议的差异都会被明确列出，避免把调参收益误当成方法本身的收益。声明因子之外的差异会在报告中标记 `[violation]` 并中止统计判定。
| `--compare-baseline` | 模式名 | 无 | 指定基线模式（需先用 `--suite-baseline-tuning` 调强并记录来源，通过 `config.json` 的 `baseline_tuning` 字段证明已调参）。若基线未调强，对比报告会标记 `[straw-man]`：战胜未调参的弱基线不能证明复杂模型的收益。基线主指标必须强于无上下文 unigram 参考；不劣于调优好的字节级 n-gram 统计基线；种子数 ≥3；且带有调参证据。未通过时不再打印无条件的 OK，而是显式警告「不能证明基线在该指标上被调强」。
| `--compare-metric` | 指标名 | `val_loss_at_common_step` | 对比判定指标 |
| `--compare-factors` | 因子列表 | `mode,k1,k2,balance_coef,seed,dense_fnn_hidden` | 声明因子，之外的设置在 `--compare` 时必须逐项一致。声明的因子会从 `comparison_protocol` 中剥离，仅用于区分有意的实验差异与意外的协议偏差。默认值 `mode,k1,k2,balance_coef,seed,dense_fnn_hidden` 涵盖了主要的模式切换、路由宽度、均衡系数、随机种子与 FFN 容量差异。如需对比除这些因子外的任意设置，必须显式声明，否则设置不一致会被列为协议违规。
| `--compare-csv` | 路径 | 无 | 导出对比表与聚合表为 CSV（列名只增不改） |
| `--compare-report` | 路径 | 无 | 导出完整分析为 JSON（含 fragility_summary、window 两层 bootstrap、方差分解） |
| `--compare-preregistration` | 路径 | 无 | 核对分析集合是否覆盖预注册声明的全部模式/种子，偏离则非零退出 |
| `--allow-preregistration-coverage-deviation` | 标志 | 否 | 记录探索性偏离，报告标记 `preregistration_coverage_override`，不能称为确证结论 |
| `--equivalence-margin` | float | 0.01 | TOST 等价界（相对基线均值），必须预先声明 |
| `--primary-metric` | 指标名 | 无 | 预注册主指标，非主指标只能作探索性证据 |
| `--hypothesis` | 字符串 | 无 | 科学假设（`--seeds` ≥2 或套件运行时强制声明） |
| `--rq` | 字符串 | 无 | 研究问题编号（如 RQ1/RQ2/RQ3/RQ4） |
| `--skip-hypothesis-check` | 标志 | 否 | 显式豁免假设检查，记录为 `hypothesis_check_skipped=true` |

**示例：**
```bash
python experiment.py --compare runs/rq1/smelt_seed42 runs/rq1/A_seed42 \
  runs/rq1/B_seed42 --compare-baseline smelt \
  --compare-metric val_loss_at_common_step --compare-csv analysis/contrast.csv \
  --compare-report analysis/comparison_analysis.json
```

## 6. 套件与设计参数

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--suite-modes` | 模式列表 | 无 | 严格控变量的跨模式对比（如 `smelt local_base A B`），套件结束后汇总 `comparison_analysis.json` |
| `--suite-ablation` | 标志 | 否 | 全因子消融（延迟合并 × 均衡损失），默认覆盖全部已提出方案 |
| `--ablation-modes` | 模式列表 | `A B` | 声明本轮必须覆盖哪些方案，缺失组合会被列出 |
| `--suite-baseline-tuning` | 标志 | 否 | 对简单基线做预注册学习率网格搜索 |
| `--suite-cleaning-ablation` | 标志 | 否 | 清洗消融套件：对当前命令行启用的训练集清洗运行坐标式单因子消融（noclean 参照 / full 处理 / 每种清洗的 `*_only` 单因子臂），报告写 `<out>/cleaning_ablation.json`。处理即清洗开关，不适用 `--preregistration`（设计冻结由 `design_plan.json` 承担）；需要 `--seeds` ≥3、至少启用一种清洗，与其它套件互斥 |
| `--cleaning-ablation-kinds` | kind 列表 | 全部已启用 | 配合 `--suite-cleaning-ablation`：声明本轮必须覆盖的清洗类型（`dedup` / `shared_chunks` / `near_dup` / `corrupt_groups` / `corrupt_bytes` / `degenerate_groups` / `degenerate_runs`）；声明集未覆盖实际启用的清洗时报错 |
| `--baseline-tuning-mode` | 模式名 | 无 | 基线调参的目标模式，必须与后续基线训练一致 |
| `--baseline-tuning-lrs` | float 列表 | `1e-4 3e-4 1e-3` | 学习率网格候选 |
| `--baseline-tuning-from` | 路径 | 无 | 用 winner 报告核对后续基线训练协议逐项一致 |
| `--plan-design` | 标志 | 否 | 设计预检，不加载数据、不训练，只生成/打印 `design_plan.json`。预注册声明 `power` 与 `compute_budget` 时写入 `budget_design` 块：申报预算内最多支撑多少种子区组、该设计的 MDE 能否支撑 `min_effect`、按预注册功效完成原设计需要多少小时；冲突时 `[design][budget-feasible][warn]` 给出三条合法出路（申报更多算力 / 重新设计 / 新预注册中显式承认功效不足），不允许砍种子后沿用同一份预注册 |
| `--budget-planning-overhead` | float | 1.5 | 预算协商的规划余量系数（[1.0, 20.0]）：墙钟估计只含前向+反向，规划按申报小时 / FACTOR 折算有效预算（余量覆盖评估、优化器更新、checkpoint I/O 与排队）。进入 `budget_design` 块并被 `plan_id` 冻结 |
| `--run-order` | `grouped\|blocked\|randomized\|counterbalanced\|williams` | `randomized` | 运行顺序方案，`randomized` 默认完整区组随机化 |
| `--run-order-seed` | int | 0 | 确定性洗牌种子，同一计划必须同种子复现顺序 |
| `--sweep-stop-on-failure` | 标志 | 否 | 训练期失败后立即停止（fail-fast），默认 `continue` 保留完整区组 |
| `--failure-policy` | `continue\|stop` | `continue` | 失败策略，写入 `design_plan.json` 并随 `plan_id` 冻结 |

**示例：**
```bash
python experiment.py --data corpus.txt --out runs/rq1 --seeds 42 43 44 45 46 47 \
  --suite-modes base smelt local_base local_base_k2 A B B_early \
  --common-step 2000 --steps 2000 --run-order counterbalanced --run-order-seed 20261022 \
  --hypothesis "延迟合并在完整计算图匹配下改善验证损失" --rq RQ1
```

## 7. 预注册参数

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--preregistration` | 路径 | 无 | 预注册 JSON 文件（结构校验、冻结提交核对、脏工作区拒绝、数据指纹核对） |
| `--preregistration-coverage-deviation` | 标志 | 否 | `--compare` 时允许预注册覆盖偏离，标记为探索性 |

**示例：**
```bash
python experiment.py --data corpus.txt --out runs/confirm \
  --preregistration preregistration.json \
  --suite-modes smelt local_base local_base_k2 A B B_early \
  --hypothesis "延迟合并在完整计算图匹配下改善验证损失" --rq RQ1
```

## 8. 路由分析参数（RQ3/RQ4）

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--routing-interventions` | 标志 | 否 | 路由打乱与逐专家屏蔽干预，验证专家专门化（功能干预证据，非仅利用率） |
| `--routing-intervention-modes` | 列表 | `routing_shuffle expert_drop` | 干预模式：`routing_shuffle` 随机化专家身份；`expert_drop` 逐专家置零输出 |

**示例：**
```bash
python experiment.py --data corpus.txt --mode B --out runs/B_seed42 --routing-interventions
```

## 9. 论文复现参数（arXiv:2609.01343v1）

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--paper-cell` | `SCALE:SPARSITY` | 无 | 附录 A 网格单元预设（如 `200M:95`），取 H/L/专家总数/top-8 |
| `--paper-protocol` | 标志 | 否 | 套用 3.1 节协议（WSD 调度、全局 batch 256、稳定期 196075 步、4096 packed context 文档级 segment attention mask、六个分支点） |
| `--paper-arch` | `smelt\|base` | `smelt` | 论文架构 |
| `--n-kv-heads` | int | `n_heads` (MHA) | GQA KV 头数，非整除时按 floor(i·n_kv/n_heads) 均匀映射 |
| `--document-masks` | 标志 | 否 | 4096 packed context 的文档级 segment attention mask（由 `--group-separator` 标注文档边界） |
| `--wsd-stable-steps` | int | 无 | WSD 稳定期步数（分支点续跑） |

**示例：**
```bash
python experiment.py --data corpus.txt --out runs/paper_smelt_200m_s95 \
  --paper-cell 200M:95 --paper-arch smelt --paper-protocol \
  --group-separator '\n\n' --hypothesis "论文 SMELT 200M S≈95%" --rq RQ1
```

## 10. 环境与复现性参数

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--check-environment` | 路径 | 无 | 与归档环境快照比较当前环境，`environment_id` 不一致则非零退出 |
| `--check-environment-strict` | 标志 | 否 | 还要求完整包清单逐项一致 |
| `--write-manifest` | 路径 | 无 | 为运行目录原子写入 `artifact_manifest.json`（逐文件 SHA-256、大小、链接目标） |
| `--verify-manifest` | 路径 | 无 | 重新哈希并报告缺失/大小内容不符/类型变化 |
| `--verify-manifest-strict` | 标志 | 否 | 清单外新增文件也判失败 |
| `--expect-manifest-sha256` | 十六进制 | 无 | 配合 `--verify-manifest`，把清单指纹作为外部锚点拒绝整体替换 |
| `--audit-run` | 路径 | 无 | 只读可复现性审计（不训练不修改），非零退出表示证据链不一致 |
| `--audit-strict` | 标志 | 否 | 把未固定 `PYTHONHASHSEED`、非确定性算子、脏工作区、缺少清单当作失败 |
| `--audit-source` | 路径 | 无 | 审计时核对的源码树目录（`experiment.py + exp/ + selfcheck/`） |
| `--audit-data` | 路径 | 无 | 审计时核对的数据文件 |
| `--audit-preregistration` | 路径 | 无 | 审计时核对的预注册文件 |
| `--audit-report` | 路径 | 无 | 审计报告输出路径 |
| `--check-source` | 路径 | 无 | 单独检查当前源码树是否仍是产出该运行的那一份 |
| `--export-repro-package` | 路径 | 无 | 导出自包含复现包（依赖快照 + git archive + 所有种子记录 + reproduce_analysis.py） |
| `--reproducibility-check` | 标志 | 否 | 训练前双跑检查，同配置同数据同种子要求两次 `best.pt` SHA-256 完全一致 |

**示例：**
```bash
python experiment.py --write-manifest runs/final/A
python experiment.py --verify-manifest runs/final/A --verify-manifest-strict \
  --expect-manifest-sha256 <清单 SHA-256>
python experiment.py --audit-run runs/final/A --audit-strict \
  --audit-source archive/src --audit-data archive/corpus.txt \
  --audit-preregistration archive/preregistration.json \
  --audit-report archive/runs/final/A/reproducibility_audit.json
```

## 11. 盲分析参数

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--blind-analysis` | 路径 | 无 | 分析期匿名化映射文件，与 `--compare` 互斥使用（要求 `--compare`） |
| `--unblind-with` | 路径 | 无 | 解盲留痕，记录解析分析师与结论，写入 `design_plan.json` 的 `blinding_log` |
| `--unblind-analyst` | 字符串 | 无 | 解盲分析师姓名 |
| `--unblind-conclusion` | 字符串 | 无 | 解盲结论描述 |

**示例：**
```bash
python experiment.py --compare runs/rq1/* --blind-analysis blinding/mapping.json
python experiment.py --unblind-with blinding/mapping.json \
  --unblind-analyst alice --unblind-conclusion "RQ1 定稿"
```

## 12. 元分析 / 序贯检验 / 负对照 / 多重宇宙参数

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--meta-analysis` | 标志 | 否 | 跨对比随机效应元分析（DerSimonian-Laird/REML，输出 τ²/I²/预测区间） |
| `--sequential-testing` | 标志 | 否 | 序贯检验 α 花费校正，给出 union bound 标定边界与机器可读裁决 |
| `--negative-controls` | 标志 | 否 | 全局零分布 p 与逐对比参数/置换一致性 |
| `--multiverse-analysis` | 标志 | 否 | 多重宇宙分析（specification curve）：枚举「同样可辩护、未被预注册锁定」的分析口径（判定指标轴 × 稳健估计量轴），报告效应/显著性在规范之间的分布，并核对预注册主口径是典型值还是规范分布里的有利离群值。描述性稳健性展示，不改变显著性/等价性判定 |
| `--multiverse-trim` | float (0, 0.475] | 0.2 | 估计量轴对称截尾均值的截尾比例；小种子数（n=3~4）下截尾数为 0，会退化为主均值 |
| `--multiverse-bootstrap` | int ≥0 | 2000 | 估计量轴配对 bootstrap 区间的重分次数（重采样单位是种子对，随机种子由对比标签确定性派生）；0 = 关闭区间 |

**示例：**
```bash
python experiment.py --compare runs/rq1/* \
  --meta-analysis --sequential-testing --negative-controls \
  --multiverse-analysis --multiverse-trim 0.2 --multiverse-bootstrap 2000 \
  --compare-report out/comparison_analysis.json --compare-csv out/contrasts.csv
```

## 13. 设计准备参数

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--design-pilot-runs` | 运行目录列表 | 无 | 试点运行目录，按共同 seed 估计配对差值 sd 与脱落率，观测值更大时单向上调功效输入 |
| `--design-simulate` | int (100~200000) | 无 | 蒙特卡洛模拟 N 次伪实验，交叉验证解析功效（经验 FWER、经验功效、经验 MDE） |
| `--design-simulation-seed` | int | 13 | 模拟确定性种子 |
| `--write-data-manifest` | 路径 | 无 | 生成数据清单（`smelt-isr/data-manifest/v1`），含语料 SHA-256、split 边界、清洗规则指纹 |
| `--data-manifest` | 路径 | 无 | 正式运行时核对数据清单，确保数据处理流程可追溯 |
| `--doc-weights` | 路径 | 无 | 文档级加权采样清单（需配合 `--group-separator`），生效权重向量随协议落盘 |

**示例：**
```bash
python experiment.py --data corpus.txt --out runs/confirm-design \
  --preregistration preregistration.json \
  --seeds 42 43 44 45 46 47 48 \
  --suite-modes smelt local_base local_base_k2 A B B_early \
  --run-order counterbalanced --run-order-seed 20261022 \
  --plan-design --hypothesis "延迟合并在完整计算图匹配下改善验证损失" \
  --design-pilot-runs runs/pilot_* --design-simulate 2000
```

## 14. 测试集访问参数（冻结候选后统一解封）

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--test-ledger` | 路径 | 无 | 测试集访问账本，按 `(data_sha256, test split sha256, test_fraction)` 记录每次解封的唯一凭钥；默认拒绝同一测试集被重复解封（同一数据/种子组合的多次解封会被记录为重复访问并报警）。跨目录共享时必须使用同一账本， `--study-id` 会写入每条记录以区分不同研究。 `--allow-repeat-test-access` 显式豁免重复解封，并在最终报告中列出全部访问记录，不能只报告最优候选。
| `--study-id` | 字符串 | 无 | 研究 ID，写入测试集记录与账本 |
| `--allow-repeat-test-access` | 标志 | 否 | 显式豁免同一测试集重复解封，并在最终报告中列出全部访问 |
| `--final-test-comparison` | 运行目录列表 | 无 | 只读汇总全部冻结候选的 test 记录（包括缺失 test 的候选），不重新评估、不挑选候选 |
| `--allow-corrupt-test-labels` | 标志 | 否 | test 损坏时放行解封，豁免写入配置 |

**示例：**
```bash
python experiment.py --data corpus.txt --mode A --out runs/final/A --evaluate-test \
  --test-ledger runs/final/test_access_ledger.jsonl --study-id smelt-isr-confirm-001
python experiment.py --final-test-comparison \
  runs/final/smelt_seed42 runs/final/A_seed42 \
  --test-ledger runs/final/test_access_ledger.jsonl
```

## 使用原则

1. **预注册不可被命令行覆盖**：`--preregistration` 声明的字段与命令行显式值冲突时直接拒绝启动，不存在「以命令行覆盖预注册」的路径。
2. **多种子/套件强制假设**：`--seeds` ≥2 或 `--suite-modes`/`--suite-ablation`/`--suite-cleaning-ablation` 时，若 `--hypothesis` 为空且未 `--skip-hypothesis-check`，入口拒绝启动。
3. **测试集全程尘封**：默认 `--evaluate-test` 只评估一次；`--test-ledger` 跨目录共享时默认拒绝重复解封。
4. **预算匹配是硬门**：`--budget-match smelt`（或预注册 `budget_match`）按完整计算图核对每 token FLOPs，不匹配时拒绝启动。
5. **只读入口不修改代码**：`--compare`、`--sanity-only`、`--check-environment`、`--verify-manifest`、`--audit-run` 等只读入口不与训练/预注册参数混用。
