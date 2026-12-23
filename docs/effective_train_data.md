# train 有效唯一数据量推导（effective train data）

> 工具：`scripts/summarize_effective_train_data.py`（只读事后工具）
> 模块：`exp.analysis.effective_data`（schema `smelt-isr/effective-train-data/v1`）
> 批次：2026-12-17，数据处理科研方法改进

## 1. 它回答什么问题

`data_audit` 已经分别统计了 train **内部**重复（内容定义分块
指纹、群组精确指纹、窗口签名抽样），但这些计数分散在三个口径
里，没有被转换成研究者真正要读的量：

1. **有效唯一数据占比**（effective_unique_fraction）：一个
   epoch 内，唯一内容单元占总单元的比例；
2. **重复因子**（repetition_factor = 1/fraction）：平均每份唯一
   内容在一个 epoch 内被重复看到约多少次；
3. **统计功效含义**：数据受限 scaling（Muennighoff et al., 2023）
   表明重复 token 边际收益递减。train 内部重复率不可忽略时，
   「训练字节数」高估有效数据量；基于总字节数的 MDE 与种子
   规划偏乐观。

本模块把三个口径统一推导成显式记录，供报告与种子规划引用；
**不重新扫描语料、不改变任何审计行为**。

## 2. 口径与优先级

同一份 `data_audit` 里最多有三个重复来源，穷尽程度不同：

| 优先级 | 来源 | 穷尽性 | 粒度 |
|---|---|---|---|
| 1 | `content_chunks.per_split` | 穷尽（内容定义分块） | ≥ seq_len+1 字节的块 |
| 2 | `groups.content_duplicates.per_split` | 穷尽（精确指纹） | 整个群组（需 `--group-separator`） |
| 3 | `duplicate_windows` | 抽样（stride>1 时） | 固定窗口 |

主口径（`primary_source`）按优先级取第一个可用来源；窗口来源
被选中时（前两者缺失）若审计按 stride 抽样（窗口总数超过上限，
`stride>1`），报告会提示「抽样口径只是抽样范围内的估计」；穷尽
扫描（`stride=1`）时不提示。窗口口径的唯一占比以实际扫描的窗口
数为分母。群组口径被选中时提示「群组级重复 ≠ 字节级重复」。

派生量与训练入口的清洗统计影响
（`quantify_cleaning_statistical_impact`）**同一公式口径**：

- MDE 膨胀 = √(1/fraction)（有效样本量缩到 fraction 倍）；
- 同功效种子数 = ceil(当前种子数 / fraction)（`--seeds` 传入）。

评估侧（val/test）的同口径统计单独给出：评估 split 内部重复会
把重复窗口当独立抽样单位，bootstrap 区间可能偏窄——与
`audit_data_splits` 既有提示口径一致。

## 3. 用法

```bash
# 单个/多个运行目录（读 config.json 的 data_audit 段）
python scripts/summarize_effective_train_data.py \
  runs/rq1/smelt_seed42 runs/rq1/A_seed42 --seeds 6 \
  --out analysis/effective_data.json

# 预检门：任一可用运行的有效唯一占比低于 0.85 时退出码 1
python scripts/summarize_effective_train_data.py runs/rq1 \
  --fail-below-unique-fraction 0.85
```

输出逐行给出主口径、占比、重复因子、MDE 膨胀与（可选）同功效
种子数；`[note]` 行是解读提示。汇总 JSON 随分析材料归档。

## 4. 解读限制

- **计数不是去除**：本工具只把既有审计计数转换成口径，不做任何
  清洗；要真正降低重复率请用 `--deduplicate-train-groups` /
  `--drop-train-shared-chunks` / `--drop-train-near-duplicate-groups`
  （它们的统计影响由 `data_audit.cleaning_statistical_impact` 记
  录，与本工具并排解读）。
- **重复 ≠ 无效**：重复因子大只说明「按唯一内容折算的数据量
  更小」，不直接等价于损失；重复数据的边际收益是经验规律，
  不是本工具的判定。
- **口径混用不可比**：不同运行启用过不同清洗时，清洗后的
  `effective_train_bytes`（`data_processing.protocol`）与本工具
  的未清洗口径含义不同；对比时必须同口径。
- **依赖审计段落存在**：`content_chunks` 恒在；群组口径需要
  训练时传过 `--group-separator`；全部缺失时标记不可用并给原因。

## 5. 实现注意

- 只读纯函数；输入是任意 run 目录 config.json 的 `data_audit`
  段，字段形状由 tests 与真实 `audit_data_splits` 产物对齐钉住
  （审计重构导致形状漂移时测试会失败）。
- 无随机性；模块独立可导入（`exp.analysis.effective_data`），
  `exp/analysis/__init__.py` 重导出全部公共 API。
