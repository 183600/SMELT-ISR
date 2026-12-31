# SMELT-ISR CLI 参数完整参考

本文档按功能分章节列出 `experiment.py` 的全部 CLI 参数、默认值与使用示例。旨在防止研究者因误用参数导致方法学错误（如只跑 `A` 不跑 `local_base_k2` 导致无法归因延迟合并效应；以命令行覆盖预注册导致协议失效）。

所有参数均保持向后兼容，新增参数默认关闭，旧命令行行为完全保持。

## 1. Core Running Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--data` | 路径 | 必填 | UTF-8 纯文本语料文件（如 `corpus.txt`） |
| `--mode` | `base\|smelt\|A\|B\|local_base\|local_base_k2\|B_early\|dense` | `B` | 实验模式。`A`/`B` 为延迟合并；`local_base_k2` 只改合并时机（机制对照）；`local_base` 等专家计算量（性能对照）；`B_early` B 的等计算量合并位置对照；`dense` 稠密基线。`ngram` 不是可选模式：字节级 n-gram 统计基线由 `--statistical-baseline` 单独产出 |
| `--top-k` | int | 2 | 基线路由宽度（MoE 单次前向 Top-k） |
| `--k1` | int | 2 | 第一轮路由专家数（A/B/局部延迟合并） |
| `--k2` | int | 2 | 第二轮路由专家数 |
| `--loop-depth` | int | 2 | smelt 模式 middle 区域的循环次数 r（论文 3.1 节 r=2；`r=1` 与 `base` 未循环基线数值等价，`r>2` 用于循环深度剂量-响应消融，须配合 `--budget-match` 核对等计算量）。仅 smelt 模式可改，其它模式必须保持默认 2；`--paper-cell` 预设固定 r=2 并拒绝显式覆盖 |
| `--seq-len` | int | 128 | 上下文长度 |
| `--d-model` | int | 128 | 隐藏维度 |
| `--n-heads` | int | 4 | 注意力头数 |
| `--n-kv-heads` | int | `n_heads`（MHA） | GQA 的 KV 头数（见第 9 节） |
| `--n-layers` | int | 8 | Transformer 层数 |
| `--n-experts` | int | 8 | MoE 专家数 |
| `--expert-hidden` | int | 256 | 专家中间维度 |
| `--dense-fnn-hidden` | int | `top_k × expert_hidden` | dense 基线的 FFN 隐藏宽度：默认与 MoE 单次前向激活参数量对齐（等计算口径），设为 `n_experts × expert_hidden` 给出等参数量对照 |
| `--init-scheme` | `name_hash\|module_order` | `name_hash` | 参数初始化方案：`name_hash` 按运行种子与参数名派生独立随机流，使同种子下不同 mode 的共享层拿到相同初始权重，配对对比不混入初始化差异；`module_order` 是历史行为（按模块构造顺序消耗全局 RNG），跨 mode 对比时共享层初始化不同，不建议用于方法比较 |
| `--steps` | int | 2000 | 总训练步数 |
| `--seed` | int | 42 | 单随机种子（单次运行） |
| `--seeds` | int 列表 | 未指定（等价单跑 `--seed 42`） | 多随机种子（套件/对比运行，≥2 个时强制 `--hypothesis`） |
| `--out` | 路径 | 必填（训练/评估类入口；`--compare` 等只读入口可省略） | 输出目录，生成 `config.json`/`metrics.jsonl`/`best.pt`/`last.pt`/`routing.json` |
| `--resume` | 路径 | 无 | 从检查点恢复训练（`last.pt`），需保证数据与总步数一致 |
| `--device` | 字符串 | CUDA 可用时 `cuda`，否则 `cpu` | 训练/评估设备（如 `cuda`、`cpu`） |
| `--note` | 字符串 | 空 | 本轮实验备注，随 `config.json` 一起存档 |
| `--allow-overwrite-out` | 标志 | 否 | 显式允许全新训练复用非空 `--out` 目录：默认拒绝，因为训练会截断 `metrics.jsonl` 并覆盖 `config.json`，使上一轮实验的训练曲线与最终结果不可追溯 |

**Example:**
```bash
python experiment.py --data corpus.txt --mode B --top-k 2 --k1 2 --k2 2 \
  --steps 2000 --seed 42 --out runs/B_seed42
```

## 2. Training Protocol Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--balance-coef` | float | 0.01 | 负载均衡辅助损失系数；跨 `k1/k2/top-k` 比较时应按 `balance_coef × 有效路由宽度` 不变折算 |
| `--residual-scaling` | `paper\|global` | `paper` | `paper`：循环区域子层残差按 1/r 缩放；`global`：全局作用于所有区域 |
| `--residual-scale` | float | 1.0 | 残差缩放系数（与 `--residual-scaling` 口径配合使用） |
| `--lr` | float | 3e-4 | 学习率（基线调参选出 winner 后填入） |
| `--lr-schedule` | 字符串 | cosine | 学习率调度策略（论文复现用 `--paper-protocol` 时为 wsd） |
| `--batch-size` | int | 32 | 批大小 |
| `--grad-clip` | float | 1.0 | 梯度裁剪阈值 |
| `--weight-decay` | float | 0.1 | 权重衰减 |
| `--warmup-steps` | int | 100 | warmup 步数 |
| `--early-stop-patience` | int | 0（关闭早停） | 早停容忍度：连续 N 次周期验证无改善后提前结束 |
| `--early-stop-min-delta` | float | 0.0 | 早停最小改善量：验证损失需下降超过该值才算改善（0 = 任何下降都算） |
| `--save-interval` | int | 500 | 检查点保存间隔（步数）；`last.pt`/`best.pt` 的常规落盘节奏 |
| `--sanity-batch-size` | int | 4 | 训练前过拟合检查批次数 |
| `--sanity-loss-threshold` | float | 0.1 | 训练损失阈值 |
| `--sanity-acc-threshold` | float | 0.99 | 下一 token 准确率阈值 |
| `--sanity-steps` | int | 300 | sanity check 的训练步数 |
| `--sanity-lr` | float | 0.003 | sanity check 使用的学习率（与主训练 `--lr` 相互独立） |
| `--sanity-repeats` | int | 2 | sanity check 重复运行次数：第一次通过后再用完全相同的模型/批次/种子训练一次，要求初始与最终损失、准确率和梯度范数逐位一致，作为「同一台机器上同种子可复现」的运行时证据；不一致会拒绝开始全量训练。设为 1 可关闭重复校验 |
| `--sanity-min-loss-reduction` | float | 0.5 | sanity check 要求最终 loss 相对第一次前向至少下降的比例（0.5 = 50%）：只满足绝对阈值或准确率阈值还不够，必须观察到真实的学习信号 |
| `--sanity-only` | 标志 | 否 | 只跑 sanity check，不开始训练 |
| `--skip-sanity-check` | 标志 | 否 | 显式跳过检查（已充分验证的前提下） |
| `--allow-tf32` | 标志 | 否 | 允许 CUDA fp32 矩阵乘使用 TF32（默认关闭）。TF32 只保留 10 位尾数，会改变数值结果，且不同 GPU 架构上的实现不完全一致；开启状态会写入 run_metadata 并参与 `--compare` 的复现性核对 |
| `--torch-threads` | int | 环境设置 | 固定 PyTorch CPU 线程数：CPU 归约顺序可能随线程数变化，严格复现时显式固定；实际生效值写入 `run_metadata` |
| `--compile` | 标志 | 否 | 使用 `torch.compile` 编译模型前向 |
| `--grad-checkpoint` | 标志 | 否 | 对 Block 前向启用 activation checkpointing（省显存、换算力） |

> **AMP 精度（受控变量）**：混合精度 dtype 没有独立 CLI 开关，由硬件能力自动选择（支持 bf16 时用 `bfloat16`，否则 `float16`）；实际取值记录在 `comparison_protocol` 的 `amp_dtype`，跨设备比较时应固定。

**Example:**
```bash
python experiment.py --data corpus.txt --mode smelt --top-k 2 --steps 2000 \
  --seed 42 --balance-coef 0.01 --residual-scaling paper --out runs/smelt_seed42
```

## 3. Data Pipeline Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--split-policy` | `contiguous\|chronological` | `contiguous` | `contiguous`：按文件顺序连续前缀切分，**不声称时间切分**；`chronological`：必须配合 `--time-order-manifest` |
| `--val-fraction` | float | 0.05 | 验证集比例 |
| `--test-fraction` | float | 0.05 | 测试集比例 |
| `--group-separator` | 字符串 | 无 | 群组分隔符（如 `\n\n`、`<|doc|>`），切分位置吸附到群组边界，零交叉 |
| `--time-order-manifest` | 路径 | 无 | 时间戳清单（JSONL/ISO-8601），`chronological` 策略必填，时间戳非单调不减时拒绝启动 |
| `--entity-manifest` | 路径 | 无 | 实体清单（群组序号 → entity_id），同一实体跨 split 默认拒绝训练 |
| `--deduplicate-train-groups` | 标志 | 否 | 从 train 剔除与 val 内容完全相同的群组（默认只用 val 决定删除，test 不参与） |
| `--drop-train-shared-chunks` | 标志 | 否 | 剔除与 val 共享连续字节块的整个训练群组 |
| `--drop-train-near-duplicate-groups` | 标志 | 否 | 按字节 k-shingle Jaccard 相似度剔除与 val 近重复的训练群组 |
| `--drop-train-corrupt-bytes` | 标志 | 否 | 只从 train 剔除无法 UTF-8 解码的字节与 NUL 字节（不修补）；有 `--group-separator` 时改用 `--drop-train-corrupt-groups` |
| `--drop-train-corrupt-groups` | 标志 | 否 | 群组版标签噪声清洗（需 `--group-separator`）：整组剔除包含非法 UTF-8 或 NUL 字节的训练群组；val/test 字节与切分位置完全不变 |
| `--drop-train-degenerate-runs` | 标志 | 否 | 只从 train 剔除 ≥64B 单一字节连续段；有 `--group-separator` 时改用 `--drop-train-degenerate-groups` |
| `--drop-train-degenerate-groups` | 标志 | 否 | 群组版异常值清洗（需 `--group-separator`）：整组剔除低信息/退化训练群组（长且单一字节占比高，如填充/重复字符污染）；val/test 字节与切分位置完全不变 |
| `--near-duplicate-audit` | 标志 | 否 | 只读近重复审计（需 `--group-separator`）：不删除任何数据，报告 train↔val(/test) 及评估集内部的近重复群组、独立簇数与有效群组数，用于先看清重复程度再决定是否启用清洗 |
| `--near-duplicate-threshold` | float (0,1] | 0.8 | 近重复判定的 Jaccard 阈值；相似度按完整 shingle 集合精确复核。阈值决定删除比例，必须与清洗开关一起写入预注册 |
| `--near-duplicate-shingle-bytes` | int | 8 | 近重复相似度的字节 shingle 长度（1..64）：越短越敏感于局部改写、候选越多，越长越接近整段复制检测 |
| `--near-dup-threshold-sensitivity` | 标志 | 否 | 阈值敏感性披露（只读）：报告阈值附近的近失带与翻转表，回应「换一个同样合理的阈值结论是否翻转」 |
| `--near-dup-sensitivity-margin` | float (0,1) | 0.1 | 近失带宽度：Jaccard 落在 `[threshold-margin, threshold)` 的配对视为「换一个阈值就可能翻转」 |
| `--near-dup-containment-audit` | 标志 | 否 | 包含度审计（只读）：`containment=|A∩B|/min(|A|,|B|)`，找出「短内容整体嵌入长文档、Jaccard 被并集稀释」的转载/摘录型泄露候选 |
| `--data-methodology-audit` | 标志 | 否 | 数据处理方法论审计（只读）：train 内部 K 块漂移扫描、群组长度分布诊断、近重复阈值敏感性与包含度审计、时间清单交叉核对；全部证据只进 `data_audit` 与 warnings，不改变任何硬门 |
| `--shift-null-permutations` | int | 0（关闭） | 分布偏移零假设标定的重分次数（上限 512）：把观测混合后随机重分，给出语料特异的 JS 零分布与 p 值，与固定阈值互为补充 |
| `--shift-null-seed` | int | 20261129 | 零假设标定的置换种子；每个配对×统计量用 sha256 派生确定性子种子 |
| `--train-drift-blocks` | int | 0（`--data-methodology-audit` 时 8） | train 内部漂移扫描的等分块数（2..64 或 0 关闭）：对有效训练内容做块间字节 JS，检测不跨 split 边界的内部非平稳 |
| `--group-length-diagnostics` | 标志 | 否 | 群组长度分布诊断（只读）：每 split 长度分位数、max/median 不均衡比与前 10% 字节占比 |
| `--subpopulation-shift-audit` | 标志 | 否 | 子群体偏移审计（只读，需 `--domain-manifest`）：按领域分层报告逐 split 占比、域内 train↔val JS、长度构成差与域内未见字节；补全局指标对「子群体间偏移」的盲区 |
| `--resplit-sensitivity-audit` | 标志 | 否 | 种子化重切分敏感性审计（只读，较重）：在标称 val/test 比例 ±50% 内抖动切分点重切语料（群组不跨界），报告 train↔val JS 的跨重切分分布与观测切分点的 z 分数 |
| `--resplit-count` | int | 12（启用审计时） | 重切分次数（2..64 或 0 关闭） |
| `--resplit-seed` | int | 20261203 | 重切分基础种子；每个重切分用 sha256 派生确定性子种子 |
| `--domain-manifest` | 路径 | 无 | 领域清单（JSONL，每行 `{"group_id": i, "domain": "..."}`）：供 `--subpopulation-shift-audit` 分层；清单 SHA-256 写入数据卡 provenance |
| `--domain-justification` | 字符串 | 无 | 启用任何清洗开关必须提供领域依据，否则拒绝启动 |
| `--allow-eval-content-for-cleaning` | 标志 | 否 | 允许 test 内容参与训练集删除决策，`config.data.eval_content_access.test_content_used=true` |
| `--clean-train-against-test` | 标志 | 否 | 近重复清洗时同时含 test |
| `--allow-entity-overlap` | 标志 | 否 | 显式允许实体跨 split（默认拒绝训练/拒绝解封）：跨 split 实体是群组级泄露，豁免会写入配置 |
| `--allow-eval-duplicates` | 标志 | 否 | 显式允许 val/test 内部含完全重复群组时继续运行：重复评估样本会虚增有效样本量、让固定窗口 bootstrap 区间偏窄；默认拒绝训练/拒绝解封，豁免记录进 `config.json` |
| `--max-byte-shift` / `--max-bigram-shift` / `--max-conditional-shift` | float (0~1) | 未设置 | train/val 分布 JS 距离硬门，超过即拒绝训练/解封 |
| `--strict-data-audit` | 标志 | 否 | 越界 token/非法 UTF-8/NUL 时拒绝训练/解封，默认仅警告 |
| `--allow-data-leakage` | 标志 | 否 | 审计发现跨 split 重复时放行，豁免写入 `config.json`，不能当无泄露证据 |
| `--allow-corrupt-test-labels` | 标志 | 否 | test 存在越界 token/非法 UTF-8/NUL 时放行解封，豁免写入配置 |

**Example:**
```bash
python experiment.py --data corpus.txt --mode B --group-separator '\n\n' \
  --val-fraction 0.05 --test-fraction 0.05 --out runs/B_grouped
```

## 4. Evaluation Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--evaluate-test` | 标志 | 否 | 训练结束后唯一一次测试集评估；重复传参被拒绝，避免测试集变隐式验证集 |
| `--eval-interval` | int | 200 | 周期验证间隔（步数） |
| `--eval-batches` | int | 20 | 每次周期验证使用的评估批数 |
| `--eval-bootstrap` | int | 500 | 基于固定评估窗口的 bootstrap 95% CI 重采样次数，0 关闭 |
| `--eval-bootstrap-block` | int | 1 | 重采样单位：1=逐窗口 i.i.d.；N>1 时使用长度为 N 的循环移动块 bootstrap（连续窗口成块重采样，部分吸收局部自相关） |
| `--periodic-auc` | 标志 | 否 | 在每个周期验证点计算与 final/test 同口径的 PR-AUC / lift / ROC-AUC（额外前向开销）；已被选为 `--selection-metric` 时自动启用 |
| `--selection-metric` | 指标名 | `val_loss`（预注册主指标可计算时跟随） | 验证集 checkpoint 选型与早停依据的指标：按宏观 F1 判定成败时若仍按 val_loss 选型，最终模型并不是按假设口径选出来的 |
| `--bad-cases` | int | 10 | 训练结束后在验证集上输出损失最高的 N 个坏案例（0=关闭）；`--evaluate-test` 时同一次解封中也输出测试集坏案例 |
| `--skip-efficiency` | 标志 | 否 | 跳过训练结束后的效率测量（参数量/FLOPs/延迟/显存） |
| `--common-step` | int | 无 | 训练前固定共同步数，派生 `*_at_common_step` 选型无关派生口径；未指定时取各运行最后验证步最小值（数据依赖，非无偏） |

**Example:**
```bash
python experiment.py --data corpus.txt --mode B --out runs/B_seed42 --evaluate-test \
  --common-step 2000 --eval-bootstrap 500
```

## 5. Statistical and Comparison Parameters (`--compare`)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--compare` | 运行目录列表 | 无 | 受控变量检查 + Mean ± Std 显著性检验 + 等价性检验 (TOST) + 脆弱性分析 (属性/脱落界) + 收敛速度对比。默认要求声明因子 (`mode,k1,k2,balance_coef,seed,dense_fnn_hidden`) 之外的设置逐项一致；任何优化器、学习率、步数、AMP/设备、final 指标口径或数据协议的差异都会被明确列出，避免把调参收益误当成方法本身的收益。声明因子之外的差异会在报告中标记 `[violation]` 并中止统计判定。
| `--compare-baseline` | 模式名 | 无 | 指定基线模式（需先用 `--suite-baseline-tuning` 调强并记录来源，通过 `config.json` 的 `baseline_tuning` 字段证明已调参）。若基线未调强，对比报告会标记 `[straw-man]`：战胜未调参的弱基线不能证明复杂模型的收益。基线主指标必须强于无上下文 unigram 参考；不劣于调优好的字节级 n-gram 统计基线；种子数 ≥3；且带有调参证据。未通过时不再打印无条件的 OK，而是显式警告「不能证明基线在该指标上被调强」。
| `--compare-metric` | 指标名 | `val_loss` | 对比判定指标（默认 `val_loss`；它来自验证集选中的 checkpoint，跨运行比较有选型偏差，建议改用 `val_loss_at_common_step` 等不经过选型的口径） |
| `--compare-factors` | 因子列表 | `mode,k1,k2,loop_depth,balance_coef,seed,dense_fnn_hidden` | 声明因子，之外的设置在 `--compare` 时必须逐项一致。声明的因子会从 `comparison_protocol` 中剥离，仅用于区分有意的实验差异与意外的协议偏差。默认值 `mode,k1,k2,loop_depth,balance_coef,seed,dense_fnn_hidden` 涵盖了主要的模式切换、路由宽度、smelt 循环深度、均衡系数、随机种子与 FFN 容量差异。如需对比除这些因子外的任意设置，必须显式声明，否则设置不一致会被列为协议违规。
| `--compare-csv` | 路径 | 无 | 导出对比表与聚合表为 CSV（列名只增不改） |
| `--compare-report` | 路径 | 无 | 导出完整分析为 JSON（含 fragility_summary、window 两层 bootstrap、方差分解） |
| `--compare-preregistration` | 路径 | 无 | 核对分析集合是否覆盖预注册声明的全部模式/种子，偏离则非零退出 |
| `--allow-preregistration-coverage-deviation` | 标志 | 否 | 记录探索性偏离，报告标记 `preregistration_coverage_override`，不能称为确证结论 |
| `--equivalence-margin` | float | 0.01 | TOST 等价界（相对基线均值），必须预先声明 |
| `--primary-metric` | 指标名 | 无 | 预注册主指标，非主指标只能作探索性证据 |
| `--hypothesis` | 字符串 | 无 | 科学假设（`--seeds` ≥2 或套件运行时强制声明） |
| `--rq` | 字符串 | 无 | 研究问题编号（如 RQ1/RQ2/RQ3/RQ4） |
| `--skip-hypothesis-check` | 标志 | 否 | 显式豁免假设检查，记录为 `hypothesis_check_skipped=true` |
| `--conclusion-cards` | 目录（可选，默认 `conclusions`） | 无 | 把每个单因子/基线对比的既有判定（Holm 显著性、TOST 等价性、脆弱性、功效、效率权衡、可选贝叶斯因子）合成机器可读的结论卡片，写 `<DIR>/<rq>_<baseline>__to__<variant>.json` 与同名 `.md`，外加 `index.json` 汇总裁决分布；只重组已算好的字段，不替代人工审阅 |

**Example:**
```bash
python experiment.py --compare runs/rq1/smelt_seed42 runs/rq1/A_seed42 \
  runs/rq1/B_seed42 --compare-baseline smelt \
  --compare-metric val_loss_at_common_step --compare-csv analysis/contrast.csv \
  --compare-report analysis/comparison_analysis.json
```

## 6. Suite and Design Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--suite-modes` | 模式列表 | 无 | 严格控变量的跨模式对比（如 `smelt local_base A B`），套件结束后汇总 `comparison_analysis.json` |
| `--budget-match` | 模式名 | 无 | 按完整计算图（Attention 执行次数 + MoE 专家 assignment + 路由）核对与参考模式的每 token FLOPs 是否匹配，不匹配时拒绝启动并给出建议 k2（如 `--mode A --budget-match smelt`）。注意仅令 k1·k2≈2·top_k 会漏掉第一阶段成本，不是充分的预算匹配 |
| `--budget-tolerance` | float | 0.1 | `--budget-match` 的允许相对误差（默认 10%）；仍会报告实测比例 |
| `--suite-ablation` | 标志 | 否 | 全因子消融（延迟合并 × 均衡损失），默认覆盖全部已提出方案；缺少机制对照臂时仍可运行（探索性全因子），但机制归因会被报告判为 `blocked`，需显式加 `--ablation-mechanism-controls` 才能宣称机制有效 |
| `--ablation-modes` | 模式列表 | `A B` | 声明本轮必须覆盖哪些方案，缺失组合会被列出 |
| `--allow-partial-ablation` | 标志 | 否 | 显式允许 `--suite-ablation` 只覆盖 `--ablation-modes` 声明的部分延迟合并方案（阶段性调试用）；报告会记录 partial 与未覆盖的项目方案，正式结论仍须覆盖 A 与 B 全部方案 |
| `--ablation-mechanism-controls` | 标志 | 否 | 配合 `--suite-ablation` 的显式 opt-in：额外运行每个延迟合并方案的单因素机制对照臂（A→`local_base_k2`、B→`B_early`），同样跑 balance_coef=0/当前值两档；延迟合并的机制归因必须由这些单因素对比支撑，缺省时套件仍运行但报告把机制归因判为 `blocked` |
| `--statistical-baseline` | 标志 | 否 | 不训练神经模型：在 train 上计数、在 val 上网格调优（阶数 × 平滑系数）字节级插值 n-gram 统计基线，并用与神经模型完全相同的固定窗口协议评估；输出与训练运行同构的 `config.json` / `metrics.jsonl` |
| `--ngram-max-order` | int | 5 | n-gram 统计基线的最大阶数 |
| `--ngram-alpha-grid` | float 列表 | `0.25 0.5 1 2 4 8 16 32` | n-gram 插值平滑系数的候选网格，全部在 val 上调优后取最优（简单基线也必须充分调优） |
| `--ngram-tuning-metric` | 指标名 | 跟随 `--primary-metric`，否则 `val_loss` | n-gram 基线选择 (order, alpha) 的 val 指标：在 val_loss 上调好的统计基线不能证明它在 macro F1 / PR-AUC 上也已调强 |
| `--suite-baseline-tuning` | 标志 | 否 | 对简单基线做预注册学习率网格搜索 |
| `--baseline-tuning-metric` | 指标名 | 跟随 `--primary-metric`，否则 `--compare-metric` | 基线调参的 val 选择指标：在 val_loss 上调强的基线不能证明它在 macro F1 / PR-AUC 上也已调强 |
| `--baseline-tuning-weight-decays` | float 列表 | 空 | 基线调参的正则轴候选（权重衰减）：与学习率/容量轴构成坐标式多轴调参，每个候选相对基线配置只改一个轴 |
| `--baseline-tuning-dense-hiddens` | int 列表 | 空 | 基线调参的容量轴候选（dense 模式的 FFN 隐藏宽度），只对 dense 模式生效 |
| `--suite-cleaning-ablation` | 标志 | 否 | 清洗消融套件：对当前命令行启用的训练集清洗运行坐标式单因子消融（noclean 参照 / full 处理 / 每种清洗的 `*_only` 单因子臂），报告写 `<out>/cleaning_ablation.json`。处理即清洗开关，不适用 `--preregistration`（设计冻结由 `design_plan.json` 承担）；需要 `--seeds` ≥3、至少启用一种清洗，与其它套件互斥 |
| `--cleaning-ablation-kinds` | kind 列表 | 全部已启用 | 配合 `--suite-cleaning-ablation`：声明本轮必须覆盖的清洗类型（`dedup` / `shared_chunks` / `near_dup` / `corrupt_groups` / `corrupt_bytes` / `degenerate_groups` / `degenerate_runs`）；声明集未覆盖实际启用的清洗时报错 |
| `--baseline-tuning-mode` | 模式名 | `dense` | 基线调参的目标模式，必须与后续基线训练一致（默认 `dense`：最简单的神经基线，先调强简单基线再谈复杂模型） |
| `--baseline-tuning-lrs` | float 列表 | `1e-4 3e-4 1e-3` | 学习率网格候选 |
| `--baseline-tuning-from` | 路径 | 无 | 用 winner 报告核对后续基线训练协议逐项一致 |
| `--plan-design` | 标志 | 否 | 设计预检，不加载数据、不训练，只生成/打印 `design_plan.json`。预注册声明 `power` 与 `compute_budget` 时写入 `budget_design` 块：申报预算内最多支撑多少种子区组、该设计的 MDE 能否支撑 `min_effect`、按预注册功效完成原设计需要多少小时；冲突时 `[design][budget-feasible][warn]` 给出三条合法出路（申报更多算力 / 重新设计 / 新预注册中显式承认功效不足），不允许砍种子后沿用同一份预注册 |
| `--budget-planning-overhead` | float | 1.5 | 预算协商的规划余量系数（[1.0, 20.0]）：墙钟估计只含前向+反向，规划按申报小时 / FACTOR 折算有效预算（余量覆盖评估、优化器更新、checkpoint I/O 与排队）。进入 `budget_design` 块并被 `plan_id` 冻结 |
| `--run-order` | `grouped\|blocked\|randomized\|counterbalanced\|williams` | 未指定（按 `randomized`） | 运行顺序方案，`randomized` 默认完整区组随机化 |
| `--run-order-seed` | int | 0 | 确定性洗牌种子，同一计划必须同种子复现顺序 |
| `--sweep-stop-on-failure` | 标志 | 否 | 训练期失败后立即停止（fail-fast）。默认 `continue` 保留完整区组（首个数值失败就停止会让后续区组整体缺失，失败率与脱落界无法按计划分母计算）；该策略写入 `design_plan.json` 的 `failure_policy` 并随 `plan_id` 冻结。注意基线调参必须跑完整网格，固定为 `stop` |
| `--allow-underpowered` | 标志 | 否 | 显式允许套件在少于 3 个随机种子下运行（低统计功效，仅用于冒烟/调试；关键结论不得据此做显著性主张，豁免会记录进报告） |
| `--allow-over-compute-budget` | 标志 | 否 | 显式允许套件在训练墙钟估计超出预注册 `compute_budget.max_total_training_hours` 时运行（豁免随报告落盘；正确做法是调整设计或更新预注册后重新冻结） |
| `--device-memory-gb` | float (GiB) | 预注册或 CUDA 探测 | 训练设备的可用显存声明：设计计划的显存可行性预检与启动门按它判定「该配置放不放得下」；计划机器 ≠ 训练机器时必须显式声明 |
| `--allow-over-memory-budget` | 标志 | 否 | 显式允许套件在显存峰值估计超出可用显存时运行（豁免随报告落盘；OOM 是配置 × 设备的确定性失败，正确做法是减 batch/seq、开启 `--grad-checkpoint` 或更新预注册后重新冻结） |
| `--check-seed-set` | 运行目录列表 | 无 | 不训练：把运行目录里实际出现的 (mode, seed) 与 `--preregistration` 的种子集合逐单元核对；预注册之外新出现的种子单元即失败（「加种子必须换新预注册」的机械执行），同时报告未跑单元、伪重复与无法解析的目录 |
| `--allow-seed-addition` | 标志 | 否 | 配合 `--check-seed-set`：显式承认存在预注册之外的种子单元，仍输出报告并把豁免写进报告（探索性分析用；确证结论必须换新预注册重新冻结） |

**Example:**
```bash
python experiment.py --data corpus.txt --out runs/rq1 --seeds 42 43 44 45 46 47 \
  --suite-modes base smelt local_base local_base_k2 A B B_early \
  --common-step 2000 --steps 2000 --run-order counterbalanced --run-order-seed 20261022 \
  --hypothesis "延迟合并在完整计算图匹配下改善验证损失" --rq RQ1
```

## 7. Preregistration Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--preregistration` | 路径 | 无 | 预注册 JSON 文件（结构校验、冻结提交核对、脏工作区拒绝、数据指纹核对） |
| `--gen-preregistration` | 路径 | 无 | 不训练：从当前 git HEAD 与 `--data` 语料自动生成预注册 JSON 模板，填入 `frozen_commit`、`data.sha256` 与 `source_tree_sha256`；其余字段给出可辩护默认值，研究者需按实际研究替换占位符后再冻结。全零占位符会被 schema 拒绝，生成后必须把 `frozen_commit` 替换为实际提交、`data.sha256` 替换为实际语料指纹。需配合 `--data` |
| `--hypothesis-baseline` | 模式名 | 无 | 预注册的对照基线（训练前声明本轮与哪个臂比较）：对比阶段若 `--compare-baseline` 指定了别的模式会提示 baseline shopping；缺少它时事后换一个更弱的臂当基线，结论可被操纵 |
| `--hypothesis-direction` | `decrease\|increase` | 无 | 预注册的预期方向：实验臂相对对照臂，主指标应当下降还是上升；必须与 `--primary-metric` 一起使用，对比阶段核对观测方向是否与预注册一致 |
| `--hypothesis-min-effect` | float | 无 | 预注册的最小有意义相对效应（如 0.02 = 2%，相对对照臂均值）；必须与 `--primary-metric` 和 `--hypothesis-direction` 一起使用 |

**Example:**
```bash
python experiment.py --data corpus.txt --out runs/confirm \
  --preregistration preregistration.json \
  --suite-modes smelt local_base local_base_k2 A B B_early \
  --hypothesis "延迟合并在完整计算图匹配下改善验证损失" --rq RQ1
```

## 8. Routing Analysis Parameters (RQ3/RQ4)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--routing-interventions` | 标志 | 否 | 路由打乱与逐专家屏蔽干预，验证专家专门化（功能干预证据，非仅利用率）；两类干预固定同时运行 |
| `--routing-intervention-batches` | int | `min(--eval-batches, 5)` | 干预实验使用的验证窗口批数；设为 0 表示与 `--eval-batches` 相同 |
| `--skip-routing-analysis` | 标志 | 否 | 跳过训练结束后的 RQ3/RQ4 路由诊断（第二轮与第一轮的专家重合度 / Jaccard、专家负载分布与路由熵、A/B 分支表示相似度） |

**Example:**
```bash
python experiment.py --data corpus.txt --mode B --out runs/B_seed42 --routing-interventions
```

## 9. Paper Reproduction Parameters (arXiv:2609.01343v1)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--paper-cell` | `SCALE:SPARSITY` | 无 | 附录 A 网格单元预设（如 `200M:95`），取 H/L/专家总数/top-8 |
| `--paper-protocol` | 标志 | 否 | 套用 3.1 节协议（WSD 调度、全局 batch 256、稳定期 196075 步、4096 packed context 文档级 segment attention mask、六个分支点） |
| `--paper-arch` | `smelt\|base` | 未指定（沿用 `--mode`；`--mode` 非 base/smelt 时为 `smelt`） | 论文架构 |
| `--n-kv-heads` | int | `n_heads` (MHA) | GQA KV 头数，非整除时按 floor(i·n_kv/n_heads) 均匀映射 |
| `--document-masks` | 标志 | 否 | 4096 packed context 的文档级 segment attention mask（由 `--group-separator` 标注文档边界；必须同时提供 `--group-separator`，否则启动时拒绝，不会静默退化成普通因果掩码） |
| `--wsd-stable-steps` | int | 无 | WSD 稳定期步数（分支点续跑） |
| `--wsd-final-lr-ratio` | float | 0.1 | WSD 衰减终点相对峰值学习率的比例（与历史 cosine 调度的 10% 终点一致；论文未披露衰减终点，属于 undisclosed 量） |
| `--save-at-steps` | 步数列表 | 无 | 在这些绝对步数额外保存 `step_<STEP>.pt` 检查点，供 WSD 的余弦衰减分支从同一条稳定期轨迹分叉；`--paper-protocol` 默认使用论文的 10k/20k/50k/100k/150k/196075 |

**Example:**
```bash
python experiment.py --data corpus.txt --out runs/paper_smelt_200m_s95 \
  --paper-cell 200M:95 --paper-arch smelt --paper-protocol \
  --group-separator '\n\n' --hypothesis "论文 SMELT 200M S≈95%" --rq RQ1
```

## 10. Environment and Reproducibility Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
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
| `--print-source-fingerprint` | 标志 | 否 | 不训练：打印当前完整运行时代码指纹（`experiment.py + exp/ + selfcheck/` 的逐文件 SHA-256 与规范化 `source_tree_sha256`），用于冻结/预注册前记录代码身份 |
| `--export-repro-package` | 路径 | 无 | 导出自包含复现包（依赖快照 + git archive + 所有种子记录 + reproduce_analysis.py） |
| `--repro-package-format` | `zip\|tar.gz` | `zip` | `--export-repro-package` 的归档格式 |
| `--repro-package-out` | 目录 | `reproducibility_package` | `--export-repro-package` 的输出目录（归档文件写在其中） |
| `--strict-determinism` | 标志 | 否 | 遇到没有确定性实现的 PyTorch 算子时直接报错（默认仅告警并继续）；正式复现实验建议开启 |
| `--require-pythonhashseed` | 标志 | 否 | 要求进程启动前显式设置 `PYTHONHASHSEED`（`set_seed` 的 setdefault 无法追溯地固定当前解释器的哈希随机化）；未设置时直接报错退出，用于严格逐位复现的正式运行 |

**Example:**
```bash
python experiment.py --write-manifest runs/final/A
python experiment.py --verify-manifest runs/final/A --verify-manifest-strict \
  --expect-manifest-sha256 <清单 SHA-256>
python experiment.py --audit-run runs/final/A --audit-strict \
  --audit-source archive/src --audit-data archive/corpus.txt \
  --audit-preregistration archive/preregistration.json \
  --audit-report archive/runs/final/A/reproducibility_audit.json
```

## 11. Blind Analysis Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--blind-analysis` | 路径 | 无 | 分析期匿名化映射文件，与 `--compare` 互斥使用（要求 `--compare`） |
| `--unblind-with` | 路径 | 无 | 解盲留痕，记录解析分析师与结论，追加写入盲分析映射文件的 `unblindings` 列表（只追加、不覆盖，映射完整性摘要不受影响） |
| `--unblind-analyst` | 字符串 | 无 | 解盲分析师姓名 |
| `--unblind-conclusion` | 字符串 | 无 | 解盲结论描述 |

**Example:**
```bash
python experiment.py --compare runs/rq1/* --blind-analysis blinding/mapping.json
python experiment.py --unblind-with blinding/mapping.json \
  --unblind-analyst alice --unblind-conclusion "RQ1 定稿"
```

## 12. Analysis Extension Parameters (Meta-analysis / Sequential Testing / Negative Controls / Multiverse / Other Extensions)

All the following extensions only reuse evidence already computed by `--compare`
(descriptive robustness displays), do not enter the Holm family, and do not
change any significance/equivalence judgments.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--meta-analysis` | 标志 | 否 | 跨对比随机效应元分析：headline 为 DerSimonian-Laird（预注册唯一可声明的估计器），输出 τ²/I²/Cochran's Q、预测区间与 Egger 漏斗不对称检验（k≥3）。**REML 敏感性块不在本 CLI 输出内**：用 `scripts/meta_sensitivity.py` 对已落盘的 `comparison_analysis.json` 事后补算（DL + Egger + `reml_sensitivity`），或直接调用库入口 `exp.analysis.extensions.run_meta_analysis` |
| `--sequential-testing` | 标志 | 否 | 序贯检验 α 花费校正，给出**精确群体序贯边界**（递归数值积分标定，FWER 恰好 = α，比 union bound 更紧）与机器可读裁决 |
| `--sequential-looks` | int | 对比中出现过的不同种子数 | 配合 `--sequential-testing`：最终分析前查看过中间结果的次数 K（K 越大校正越严） |
| `--sequential-boundary` | `obrien_fleming\|pocock` | `obrien_fleming` | 配合 `--sequential-testing`（单独显式给出会被拒绝，避免边界形状静默失效）：边界形状；两种形状都经精确群体序贯标定（Armitage–McPherson–Rowe 递归积分），K 次查看下 FWER 恰好 = α。预注册声明 `stopping_rules.boundary_shape` 后该形状被冻结：`--compare-preregistration` 未显式给出时按预注册补齐、显式冲突拒绝启动，设计计划回显该字段并被 `plan_id` 覆盖 |
| `--record-peek` | 路径 | 无 | 不训练：向查看账本（只追加 JSONL，SHA-256 哈希链）追加一条「查看过中间结果」的记录，需配合 `--peek-note` |
| `--peek-note` | 字符串 | 无 | 配合 `--record-peek`：本次查看了什么（如「seed 45 完成后看了 A vs smelt 对比」） |
| `--peek-ledger` | 路径 | 无 | 配合 `--sequential-testing`：从查看账本读取实际查看次数 K（账本缺失/为空/断链即报错），替代 `--sequential-looks` 的自报数字；两者互斥 |
| `--negative-controls` | 标志 | 否 | 全局零分布 p、种子区组受限置换（配对符号翻转，`paired_permutation` 块）与逐对比参数/置换一致性；全局重排在随机化区组设计下可交换性受限，判定分歧时以受限置换为准（自动给 advisory） |
| `--negative-control-permutations` | int | 1000 | 配合 `--negative-controls` 或 `--data-methodology-audit`（后者会触发负对照）；单独显式给出会被拒绝。标签置换的重分次数 B（p 值分辨率 1/(B+1)） |
| `--multiverse-analysis` | 标志 | 否 | 多重宇宙分析（specification curve）：枚举「同样可辩护、未被预注册锁定」的分析口径（判定指标轴 × 稳健估计量轴），报告效应/显著性在规范之间的分布，并核对预注册主口径是典型值还是规范分布里的有利离群值 |
| `--multiverse-trim` | float (0, 0.475] | 0.2 | 估计量轴对称截尾均值的截尾比例；小种子数（n=3~4）下截尾数为 0，会退化为主均值 |
| `--multiverse-bootstrap` | int ≥0 | 2000 | 估计量轴配对 bootstrap 区间的重分次数（重采样单位是种子对，随机种子由对比标签确定性派生）；0 = 关闭区间 |
| `--bayesian` | 标志 | 否 | 在频率派判定之外并行计算 JZS 贝叶斯补充分析（Cauchy 先验的 BF10、P(H1\|D)、P(δ>0\|D)、后验均值与 95% HDI）；先验尺度必须随结果一起声明 |
| `--bayesian-prior-scale` | float | 0.7071 | `--bayesian` 的 Cauchy 先验尺度 r（「中等」先验 Cauchy(0, 1/√2)）；需配合 `--bayesian`（单独显式给出会被拒绝）；r≈0.5 偏窄（更倾向零假设）、r≈1 偏宽。正式分析应在训练前把尺度写进预注册 |
| `--pcurve` | 标志 | 否 | 需配合 `--compare`：对可见的显著结果（p < 0.05）做 p-curve 分析（右偏/平坦/30%/90% 检验），评估证据价值并检测选择性汇报；显著结果不足 4 个时不可判读；单独用于训练入口会被拒绝 |
| `--pcurve-holm` | 标志 | 否 | 需配合 `--pcurve`：优先使用 Holm 校正后的 p 值（而非名义 p 值）构建曲线；默认关闭（与大多数 p-curve 实践一致）；单独使用会被拒绝 |
| `--trajectory` | 标志 | 否 | 轨迹效应量分析：按验证点逐步重估各对比的效应量与显著性区间，检查效应方向是否随训练进程漂移 |
| `--trajectory-alpha` | float | 0.05 | 配合 `--trajectory`：轨迹分析的显著性阈值 |
| `--seed-stability` | 标志 | 否 | 种子抽样稳定性诊断：对每个对比的逐种子配对差值做全部平衡对半切分，统计两个半研究在方向与显著性上互相矛盾的比例，并给出下一个种子的 t 预测区间与方向翻转概率；回答「换一批同样大小的种子，结论还会一样吗」 |
| `--seed-stability-min-seeds` | int | 4 | 配合 `--seed-stability`：参与对半切分的最少配对差值数 |
| `--seed-stability-max-splits` | int | 100000 | 配合 `--seed-stability`：切分份数上限；种子数 ≤16 时穷举全部切分，超出上限退化为确定性随机抽样并披露 |
| `--bootstrap-diagnostics` | 标志 | 否 | 重分充分性诊断：对每个对比的配对差值均值做 R 次独立重分的百分位 bootstrap，量化区间边界的蒙特卡洛误差，超过目标（5%）时给出建议的 B |
| `--bootstrap-diagnostics-b` | int | 2000 | 配合 `--bootstrap-diagnostics`：诊断所用重分次数 B（0 = 关闭诊断） |
| `--bootstrap-diagnostics-replicates` | int | 4 | 配合 `--bootstrap-diagnostics`：独立重分复制次数 R（至少 2 才能估计 MC 标准误，最多 64） |
| `--time-to-quality` | float | 无 | 配合 `--compare`：收敛里程碑（首达步）分析的质量目标（`--compare-metric` 的绝对目标值）；逐运行记录首次达到目标的训练步数（验证点之间线性插值），预算内未达标是删失。目标必须事先声明，看到曲线后再挑目标属于 post-hoc target shopping |
| `--time-to-quality-metric` | 指标名 | 跟随 `--compare-metric` | 时间-质量目标声明在哪个指标上（目标指标与判定指标可以不同） |
| `--time-to-quality-rel-unigram` | float (0,1) | 无 | 以各运行存档的 unigram 参考为锚的相对目标（如 0.2 = 改进掉参考的 20%）；与 `--time-to-quality` 互斥 |
| `--type-sm-error` | 标志 | 否 | Type S/M 错误分析（Gelman & Carlin 2014）：Type S = 显著结果方向出错的概率，Type M（夸大因子）= 显著结果幅度平均被推高的倍数；设计效应优先取预注册最小效应 |
| `--type-sm-effect` | float | 无 | 配合 `--type-sm-error`：设计状态的「真实效应」按基线均值的该相对比例给定；用于在缺预注册声明时显式声明一个可辩护的效应尺度 |
| `--effect-size-calibration` | 标志 | 否 | 效应量解释阈值的领域校准：把 Cohen 的 small/medium/large 通用阈值与本领域（当前 + 可选历史对比报告的 Hedges g 分布）并排对照；没有历史报告时退回样本内校准并显式声明 |
| `--effect-size-calibration-from` | 路径列表 | 无 | 配合 `--effect-size-calibration`：历史 `comparison_analysis.json` 路径列表，其 hedges_g 条目构成领域基准（推荐提供）；文件损坏会记录并跳过 |
| `--curve-phenotype` | 标志 | 否 | 收敛表型聚类：把各运行逐周期验证的损失曲线重采样到公共进度网格，按形状（逐曲线 z 归一化）计算 DTW 距离并做平均连接层次聚类，报告典型收敛模式与逐臂构成；同臂种子散落在不同表型时提示 final/共同步数差异可能混入收敛时机差异 |
| `--curve-phenotype-grid` | int [8, 512] | 64 | 配合 `--curve-phenotype`：公共进度网格的点数 |
| `--curve-phenotype-threshold` | float (0, 1] | 0.5 | 配合 `--curve-phenotype`：层次聚类切割高度占最大合并高度的比例；调大得到更少更大的簇，调小得到更细的划分 |
| `--curve-phenotype-band` | float (0, 0.5] | 0.1 | 配合 `--curve-phenotype`：DTW 的 Sakoe-Chiba 带宽占网格比例，防止过早在噪声上强行对齐 |

**Example:**
```bash
python experiment.py --compare runs/rq1/* \
  --meta-analysis --sequential-testing --negative-controls \
  --multiverse-analysis --multiverse-trim 0.2 --multiverse-bootstrap 2000 \
  --compare-report out/comparison_analysis.json --compare-csv out/contrasts.csv
```

### 12.1 Post-hoc Analysis Tools (Read-only Scripts, No Training, No Judgment Changes)

The following scripts operate on the `comparison_analysis.json` / CSV artifacts
already produced by `--compare --compare-report`. They are all read-only:
no retraining, no modification of existing statistics, results written to
separate files.

| Script | Purpose | Key Parameters |
|--------|---------|----------------|
| `scripts/analyze_selection.py` | **跨臂择优选择膨胀审计**：「跑 K 个变体挑最好的报告」会把效应系统性抬高（selection-induced winner's curse）；本脚本用 Westfall–Young maxT 整行符号翻转（种子区组内，与 `--negative-controls` 的受限置换同一假设家族）给出选择校正 p（`p_select`，回答「最优臂是否超出纯择优能制造的范围」）、膨胀因子（观测最优 / 纯择优期望）与赢家稳定性（种子 bootstrap 下最优臂频率）。按基线分组，需要 ≥2 个变体共享同一基线、每臂 ≥2 个共同种子。产出可注入分析副本（`--augmented-analysis`）供 `analysis_plan_coverage` 的 `selection_inflation` 维度复核 | `--from-json`（必填）、`--out`、`--metric`、`--higher-is-better auto\|true\|false`、`--alpha`、`--n-permutations`、`--n-bootstrap`、`--seed` |
| `scripts/meta_sensitivity.py` | **REML 敏感性事后补算**：对全部可用对比重算 DL + Egger + REML（`reml_sensitivity` 块），核对 `--meta-analysis` 的 DL 矩估计 τ² 在小 k 时是否偏乐观；headline 口径仍是 DL。对比不足（<2 个非混杂、带效应量与标准误）时写出带原因的报告并以退出码 1 结束 | `--from-json`（必填）、`--out` |
| `scripts/bca_sensitivity.py` | **BCa（偏差校正 + 加速）bootstrap 区间事后补算**：仓库全部 bootstrap/置换区间都是 percentile 口径，对偏态/有偏分布存在与 B 无关的系统偏差（`seed_stability` 口径声明记载的缺口）；本脚本对全部携带逐种子配对差值的对比重算 Efron (1987) BCa 区间，与主管线 95% CI 做 0 覆盖对照（`zero_crossing` 四类：两侧都含/都不含、仅一侧含 0），并报告偏差校正 z0、jackknife 加速 a 与退化回退原因。headline 判定不变（仍是配对 t + 符号翻转 + Holm），本报告只作为区间构造敏感性证据归档；`level≠0.95` 时不做对照。无可分析对比时仍写出带原因的报告并以退出码 0 结束 | `--from-json`（必填）、`--out`、`--n-resamples`（默认 10000）、`--level`（默认 0.95）、`--seed`（默认 0） |
| `scripts/plot_compare.py` | **结果图渲染**（需 `pip install matplotlib`）：对比森林图（点估计 + 95% CI，按 family 着色，显著实心）、聚合图（单元均值 + CI 误差条）、择优零分布图（直方图 + 观测最优标线 + 赢家频率条形图）。标签用英文避免字体缺字 | `--contrasts`、`--aggregates`、`--selection`（至少一个）、`--out-dir`、`--metric`、`--format png\|pdf` |
| `scripts/run_influence.py` | **逐运行影响归因与稳健位置敏感性**：headline 效应（配对均值差 + 配对 t + Holm）不回答「效应由哪些运行驱动」；本脚本对全部携带逐种子配对差值的对比计算 DFBETA 式逐运行影响（删除第 i 个运行后 Δ 的变化；截断点 \|DFBETAᵢ\| ≥ 2·SE₍−ᵢ₎ 用删除该运行后的标准误，避免主导运行自己抬高 SE 造成掩蔽；影响占比 ≥ 0.5 的运行单独标记）与稳健位置复核（Hodges–Lehmann / 截尾均值 / 中位数 / 配对秩双列相关 r_rb），判定结论的方向与量级是否依赖「用均值当位置估计量」这一选择（`direction_sensitive` / `magnitude_attenuated` / `influence_sensitive` / `robust`）。headline 判定不变，本报告只作为「结论由谁驱动」的证据归档；方法学与解读限制见 [run_influence.md](run_influence.md)。无可分析对比时仍写出带原因的报告并以退出码 0 结束 | `--from-json`（必填）、`--out`、`--dfbeta-cutoff`（默认 2.0）、`--trim-fraction`（默认 0.2） |

Examples:

```bash
# 1) Selection inflation audit (mandatory when multiple variants share a baseline),
#    also produces an augmented analysis copy with the selection_inflation block
#    for coverage audit verification
python scripts/analyze_selection.py --from-json out/comparison_analysis.json \
  --out out/selection_inflation.json --augmented-analysis out/comparison_selection_augmented.json

# 2) REML sensitivity (second estimator beyond --meta-analysis)
python scripts/meta_sensitivity.py --from-json out/comparison_analysis.json

# 2b) BCa interval sensitivity (bias-correction check for percentile intervals,
#     see docs/bca_bootstrap.md)
python scripts/bca_sensitivity.py --from-json out/comparison_analysis.json \
  --out out/bca_sensitivity.json --n-resamples 20000

# 2c) 逐运行影响归因与稳健位置敏感性（headline 效应由谁驱动，
#     见 docs/run_influence.md）
python scripts/run_influence.py --from-json out/comparison_analysis.json \
  --out out/run_influence.json --dfbeta-cutoff 2.0

# 3) 论文出图（森林图 + 聚合图 + 择优零分布）
python scripts/plot_compare.py --contrasts out/contrasts.csv \
  --aggregates out/contrasts.aggregates.csv \
  --selection out/comparison_analysis.selection_inflation.json \
  --out-dir out/figures --metric val_loss
```

### 12.2 设计与准备阶段工具（只读脚本，不训练、不改协议）

以下脚本作用于**设计-准备阶段**的产物（`design_plan.json`、
已冻结的 `preregistration.json`），全部只读：不训练、不修改输入
文件，产出独立 JSON 随设计材料归档。差距分析与后续路线见
[design_preparation.md](design_preparation.md)。

| 脚本 | 作用 | 关键参数 |
|------|------|----------|
| `scripts/device_allocation.py` | **多设备区组分配与核对**：`--run-order` 平衡的是时间位置（区组 = 种子），把设计计划拆到多台设备并行时「哪台设备跑哪些运行」需要单独设计，否则设备差异与臂混杂。`allocate` 以种子区组为分配单元（同一区组的全部臂在同一设备执行，配对差值不跨设备），`round_robin`/`lpt` 两种确定性策略，输出逐设备 × 模式计数矩阵、极差与区组粒度下界（`smelt-isr/device-allocation/v1`，含源计划 SHA-256 与 `allocation_id` 指纹）；`verify` 在运行结束后从各运行目录的 `environment.json` 自学习「别名 → 物理设备身份」映射（生产快照不含 UUID/hostname 时回退读取 `config.json` 的 `run_metadata`/`original_run_metadata`；`device_uuid` 优先，缺 UUID 回退 hostname + device_name/device），检测错位运行、身份种类冲突与别名共用物理设备。退出码 0/1/2 = 通过/核对失败/输入错误 | `allocate`：`--from-plan`（必填）、`--devices`（必填，互不相同）、`--strategy round_robin\|lpt`、`--allocation-seed`（默认 0）、`--out`；`verify`：`--allocation`（必填）、`--runs`（必填，单个 label 目录或其父目录）、`--out` |
| `scripts/preregistration_registry.py` | **预注册外部注册锚点**：预注册的时间性证明目前只有 git 提交历史（自证）；本工具对已冻结的 `preregistration.json` 生成**伴随锚点文件**（`smelt-isr/preregistration-registry/v1`：文件 SHA-256、`frozen_commit`、`study_id`、UTC 时间戳、可选 DOI/URL），不修改预注册文件本身。`verify` 重算文件 SHA-256 与锚点比对（盖章后被改动即失败）、核对 `frozen_commit`/`study_id`、校验时间戳；`--expect-anchor-id` 把锚点自身指纹纳入外部归档记录（与 `--verify-manifest --expect-manifest-sha256` 同语义）。未带外部标识（`registry.kind=local`）时警告：时间戳仍由研究者自证，上传 OSF/Zenodo 后回填标识重新盖章。期望流程：冻结并提交预注册 → 上传注册平台 → 用平台标识盖章 → 锚点与预注册文件一起归档 | `stamp`：`--preregistration`（必填）、`--identifier`、`--url`、`--note`、`--out`；`verify`：`--preregistration`（必填）、`--registry`（必填）、`--expect-anchor-id`、`--out` |

示例：

```bash
# 1) 把设计计划拆到 3 台设备并行执行，并保留分配证据
python scripts/device_allocation.py allocate \
  --from-plan runs/confirm/design_plan.json \
  --devices hostA/gpu0 hostA/gpu1 hostB/gpu0 \
  --allocation-seed 20261217 --out runs/confirm/device_allocation.json
python scripts/device_allocation.py verify \
  --allocation runs/confirm/device_allocation.json --runs runs/confirm

# 2) 冻结并提交预注册、上传注册平台后，生成外部锚点并归档
python scripts/preregistration_registry.py stamp \
  --preregistration preregistration.json \
  --identifier 10.5281/zenodo.XXXXXXX \
  --out archive/preregistration_registry.json
python scripts/preregistration_registry.py verify \
  --preregistration archive/preregistration.json \
  --registry archive/preregistration_registry.json
```

### 12.3 数据准备审计工具（只读脚本，不训练、不改数据）

以下脚本作用于**数据准备与事后解读**阶段：前者在冻结 data plan
之前检查外部基准污染，后者从已落盘运行的 `data_audit` 推导
train 有效唯一数据量。全部只读、无随机性，产出独立 JSON 归档。
方法学与解读限制见
[benchmark_contamination.md](benchmark_contamination.md) 与
[effective_train_data.md](effective_train_data.md)。

| 脚本 | 作用 | 关键参数 |
|------|------|----------|
| `scripts/check_benchmark_contamination.py` | **外部基准污染审计**：仓库泄露硬门只覆盖语料内部 train/val/test 之间的重复；本脚本检查「外部评测基准（held-out 测试文本、其他评测语料）的内容是否混进训练语料」。对语料与基准分别计算字节 n-gram 的 64 位多项式滚动哈希（默认 64B，归一化模式 casefold+空白折叠捕获大小写/空白变体），报告每个基准 × 每个 split 的 n-gram 命中数、基准字节覆盖率（命中窗口合并后）与可人工核验的 train 侧命中片段；split 归因与 `ByteDataset` 连续前缀切分逐位一致（群组吸附的边界差异见文档）。建议在 `--write-data-plan` 之前运行并把 JSON 随数据准备材料归档；语料指纹变化后必须重跑。退出码 0/1/2 = 完成/train 覆盖率超阈值/输入错误 | `--corpus`（必填）、`--benchmark`（必填，可重复）、`--out`、`--ngram`（默认 64）、`--no-normalize`、`--val-fraction`/`--test-fraction`（默认 0.05，与训练保持一致）、`--top-spans`（默认 20）、`--min-span-bytes`、`--max-corpus-bytes`、`--fail-above-train-coverage`（可选硬门，默认不启用） |
| `scripts/summarize_effective_train_data.py` | **train 有效唯一数据量推导**：数据受限 scaling 表明重复 token 边际收益递减，train 内部重复率不可忽略时「训练字节数」高估有效数据量、基于总字节数的 MDE/种子规划偏乐观。本脚本从运行目录 config.json 的 `data_audit` 段把分块（穷尽）/群组（精确）/窗口（抽样）三口径的 train 内部重复计数统一推导成有效唯一占比、重复因子（1/fraction）、MDE 膨胀（√(1/fraction)，与清洗统计影响同公式）与同功效种子数（ceil(seeds/fraction)）；主口径按穷尽度自动选择，抽样/群组口径带残余风险提示。val/test 同口径统计单独给出（评估 split 重复会把重复窗口当独立抽样单位，bootstrap 区间可能偏窄）。只读、不重新扫描语料；退出码 0/1/2 = 完成/无可用运行或低于阈值/输入错误 | `runs...`（位置参数，运行目录或 config.json）、`--out`（默认 effective_train_data.json）、`--seeds`（当前种子数，给同时输出所需种子数）、`--fail-below-unique-fraction`（可选硬门，默认不启用） |

示例：

```bash
# 1) 数据准备期（冻结 data plan 前）：检查评测基准是否混进语料，
#    并在 train 覆盖率超过 1% 时让预检脚本失败
python scripts/check_benchmark_contamination.py \
  --corpus corpus.txt \
  --benchmark eval/task_a_test.txt --benchmark eval/task_b_test.txt \
  --out runs/preparation/benchmark_contamination.json \
  --fail-above-train-coverage 0.01

# 2) 多种子运行汇总后：把 train 内部重复读成有效数据量与功效含义
python scripts/summarize_effective_train_data.py runs/rq1/smelt_seed42 \
  runs/rq1/A_seed42 --seeds 6 --out analysis/effective_data.json
```

## 13. 设计准备参数

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--design-pilot-runs` | 运行目录列表 | 无 | 试点运行目录，按共同 seed 估计配对差值 sd 与脱落率，观测值更大时单向上调功效输入 |
| `--design-simulate` | int (100~200000) | 无 | 蒙特卡洛模拟 N 次伪实验，交叉验证解析功效（经验 FWER、经验功效、经验 MDE） |
| `--design-simulation-seed` | int | 0 | 模拟确定性种子（默认 0；同一设计必须用同一种子复现模拟结果，换种子 = 换设计计划指纹） |
| `--design-readiness` | 标志 | 否 | 不训练：只读聚合设计就绪度预检（hypothesis/preregistration/data/statistical_design/compute_budget/pilot_calibration/source_and_environment 七道门），每道门复用训练入口的同一批检查函数；fail 表示按当前参数启动会被既有硬门拒绝，以非零状态码退出 |
| `--readiness-report` | 路径 | 无 | 配合 `--design-readiness`：把完整就绪度报告写入指定 JSON 文件（默认只打印），可作为「开跑前已就绪」的证据随设计材料归档 |
| `--plan-evaluation-windows` | 标志 | 否 | 不训练：只读评估窗口功效规划——按 AR(1) 有效样本量模型由目标 CI 半宽反解达标所需的最少评估窗口数并换算 `--eval-batches`；输出可直接粘进预注册 `data.evaluation_design` 块。需配合 `--data` 与 `--eval-design-*` 声明输入 |
| `--eval-design-target-ci-width` | float | 无 | 配合 `--plan-evaluation-windows`：目标 CI 半宽（相对口径，如 0.01 = 相对窗口统计量均值的 1%），与 `--hypothesis-min-effect` / `--equivalence-margin` 同一单位 |
| `--eval-design-confidence` | float | 0.95 | 配合 `--plan-evaluation-windows`：设计承诺的置信水平；必须与分析阶段使用的置信水平一致 |
| `--eval-design-min-effective-windows` | float | 3 | 配合 `--plan-evaluation-windows`：设计允许的最小有效窗口数（与分析层「有效窗口 < 3 不给 p 值」的纪律一致） |
| `--eval-design-pilot-lag1` | float [-1,1] | 无 | 配合 `--plan-evaluation-windows`：试点估计的窗口序列 lag-1 自相关 ρ̂1；设计层对任何 0<ρ̂1<1 都按 AR(1) 有效窗口模型折算并披露实际膨胀因子 √(n/n_eff)（只放宽不收窄）；ρ̂1<0.3 仅是分析层的提示阈值，不改变设计层数值口径，低于阈值时实测差异仍披露膨胀因子、只记警告备查 |
| `--eval-design-pilot-sd-relative` | float | 无 | 配合 `--plan-evaluation-windows`：试点估计的逐窗口统计量相对 sd（相对同一均值，与目标宽度同口径） |
| `--eval-design-pilot-source` | 字符串 | 无 | 配合 `--plan-evaluation-windows`：试点统计量的来源说明，随设计块冻结进预注册 |
| `--design-history-append` | 路径 | 无 | 不训练：向设计沿革账本（只追加 JSONL，SHA-256 哈希链）追加一条设计事件记录，需配合 `--design-history-event`；每次追加前先核对已有链条，断链即拒绝追加 |
| `--design-history-event` | 事件类型 | 无 | 配合 `--design-history-append`：`plan_frozen` / `pilot_evidence` / `preregistration_frozen` / `design_revised`（note 必须写明原因）/ `analysis_locked` / `note`；被引用文件的 SHA-256 写进记录 |
| `--design-history-note` | 字符串 | 无 | 配合 `--design-history-append`：本次事件的说明（如修订原因、依据的证据） |
| `--design-history-ref` | 路径列表 | 无 | 配合 `--design-history-append`：参与本次事件的文件（设计计划、预注册、试点证据等），逐个记录 SHA-256 |
| `--check-design-history` | 路径 | 无 | 不训练：核对设计沿革账本（哈希链 + 引用文件指纹），发现记录被删改/插入/重排或冻结文件被原地改写时以非零状态码退出 |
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

## 15. 数据计划、数据卡与数据血缘参数

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--write-data-plan` | 路径 | 无 | 不训练：用与训练入口完全相同的数据管线从当前语料生成 `data_plan.json`（语料/切分/清洗指纹、split 边界与隔离记录），并打印可直接粘进预注册的 `data` 块与 `metadata.data_plan_id`；用于冻结预注册前固定数据协议，同一冻结路径拒绝被不同内容的计划覆盖 |
| `--data-plan` | 路径 | 无 | 训练时的数据计划核对伴侣（需配合 `--preregistration`）：开跑前核对冻结的 `data_plan.json` 完整性、预注册 `metadata.data_plan_id` 声明与 `data` 块是否与计划一致；预注册声明了 `data_plan_id` 而未提供该参数时拒绝训练 |
| `--check-data-plan` | 路径 | 无 | 不训练：把冻结的 `data_plan.json` 与 `--preregistration` 声明的 `data` 块、以及当前语料/命令行口径三方逐项核对；不一致时以非零状态码退出。需配合 `--preregistration` 与 `--data` |
| `--data-card` | 标志 | 否 | 生成数据卡（`smelt-isr/data-card/v1`，Datasheets for Datasets 口径）：从 CLI 口径、切分状态与 `data_audit` 证据自动生成 provenance/composition/preprocessing 与 limitations.auto_hints，写入 `<out>/data_card.json`，并把数据卡写入 `config.json` 的 `data_card` 字段（神经训练与统计基线路径一致；未启用时为 `null`）；人为叙述字段（来源 URL/许可）应在预注册 `data.metadata` 声明 |
| `--export-data-lineage` | 路径 | 无 | 导出数据处理血缘 JSON（`smelt-isr/data-lineage/v1`：raw→split→清洗→有效训练集→统计基线/模型训练的节点与边） |
| `--export-data-lineage-dot` | 路径 | 无 | 血缘 GraphViz DOT 导出（配合 `dot -Tpng` 渲染） |
| `--export-data-lineage-mermaid` | 路径 | 无 | 血缘 Mermaid 导出（Markdown/GitHub 可直接渲染） |

**示例：**
```bash
# 冻结预注册前固定数据协议，并把血缘/数据卡随运行归档
python experiment.py --data corpus.txt --out runs/B_grouped \
  --group-separator '\n\n' --write-data-plan plans/B_grouped_data_plan.json
python experiment.py --data corpus.txt --out runs/B_grouped \
  --preregistration preregistration.json --data-plan plans/B_grouped_data_plan.json \
  --data-card --export-data-lineage runs/B_grouped/data_lineage.json \
  --export-data-lineage-mermaid runs/B_grouped/data_lineage.mmd
```

## 使用原则

1. **预注册不可被命令行覆盖**：`--preregistration` 声明的字段与命令行显式值冲突时直接拒绝启动，不存在「以命令行覆盖预注册」的路径。
2. **多种子/套件强制假设**：`--seeds` ≥2 或 `--suite-modes`/`--suite-ablation`/`--suite-cleaning-ablation` 时，若 `--hypothesis` 为空且未 `--skip-hypothesis-check`，入口拒绝启动。
3. **测试集全程尘封**：默认 `--evaluate-test` 只评估一次；`--test-ledger` 跨目录共享时默认拒绝重复解封。
4. **预算匹配是硬门**：`--budget-match smelt`（或预注册 `budget_match`）按完整计算图核对每 token FLOPs，不匹配时拒绝启动。
5. **只读入口不修改代码**：`--compare`、`--sanity-only`、`--check-environment`、`--verify-manifest`、`--audit-run` 等只读入口不与训练/预注册参数混用。
