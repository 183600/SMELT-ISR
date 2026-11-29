# 数据处理科研方法改进（2026-11-29 批次）

本文从**数据处理**角度提出并落实一批科研方法改进。前序工作见
[docs/methodology_audit.md](methodology_audit.md)（§17-§19 清洗与泄露、
§32 删除偏差、§35 近重复、§38 评估集近重复）、
[docs/ANALYSIS_IMPROVEMENTS.md](ANALYSIS_IMPROVEMENTS.md) 与
[docs/scientific_method_improvements.md](scientific_method_improvements.md)。
约束不变：`.github/` 是 CI 配置、`README*.md`（含 `README_zh.md`、
`README_en.md` 等所有语言版本）是项目说明文档，均**绝不删除、修改或
移动**；本文不改动它们。

## 0. 动机：既有数据管线的四个方法论盲区

既有管线在泄露卫生上已非常严格（先划分后处理、群组不跨界、test 尘封、
单次解封、硬门与豁免留痕）。但从「数据审计结论是否可信、可辩护」的
科研标准看，仍有四个盲区：

1. **偏移阈值没有零假设标尺。** 字节/二元组/条件 JS 的告警阈值固定为
   0.1（`_AUDIT_SHIFT_WARN` 等常量）。同一个 0.08，在 8 KB 的玩具语料上
   可能纯属抽样噪声，在 8 GB 语料上可能是严重偏移——固定阈值无法区分
   这两种情形，审计结论「未超过阈值」因此不可辩护。
2. **train 内部非平稳不可见。** `temporal_boundary_shift` 只比较
   train 尾 ↔ val 头；语料内部缓慢的主题/格式渐变（按来源拼接的文档流）
   不跨 split 边界时完全漏检，而「train 同质」恰是等字节切分、清洗与
   统计基线的隐含假设。
3. **近重复阈值只有单一运行点。** 阈值 0.8 被预注册冻结，但没有任何
   输出说明结论对该选择是否稳健：阈值附近的近失配对、阈值下移时
   会被新删除的群组数，均不可见。
4. **Jaccard 对「嵌入型重复」盲视。** 短内容整体嵌入长文档时
   |A∩B| 很大但 |A∪B| 被长文档稀释（methodology_audit.md §35 的
   遗留 TODO）：转载/摘录类泄露恰好是这种形态。

另有两个廉价但此前缺失的诊断：群组长度分布（等字节策略的隐含假设
从未被检验）、时间清单与群组数的交叉核对（`read_time_order_manifest`
只验单调性，清单截断会静默通过）。

## 1. 实现（`exp/part_061_data_methodology.py`，已落地）

### 1.1 分布偏移的零假设标定（`build_shift_null_calibration`）

**现状**：`audit_data_splits` 报告的 `distribution_shift*` 是点估计，
与固定阈值比较。

**实现**：对每个观测配对（默认 train↔val；解封后含 test 配对），把两侧
观测（字节取值 / 二元组取值）混合后随机重分 B 次，得到
「H0：两侧来自同一分布、仅样本量不同」下的 JS 零分布；观测值与零分布
比较给出 p 值（`(1+#{null≥obs})/(1+B)`，标准置换检验口径）、零分布
均值/p95/p99/max 与超位判定。二元组/条件偏移在**二元组观测层**重分
（H0 下观测可交换），条件偏移用与 `_conditional_bigram_shift` 完全
相同的重建计数与平滑口径。清洗生效时与审计同用**有效训练内容**口径
（`_effective_value_tensor` / `_effective_bigram_values` 扣除清洗区间）。

**确定性**：局部 `torch.Generator`，子种子由 sha256(key|metric) 派生——
不用 `hash()`（进程加盐，跨进程不可复现）；混合池超 8e6 观测时按固定
种子下采样并在段内披露 `subsampled`。

**输出**（`data_audit.shift_null_calibration`，schema
`smelt-isr/shift-null-calibration/v1`）：

```json
{
  "schema": "smelt-isr/shift-null-calibration/v1",
  "permutations": 64,
  "seed": 20261129,
  "pooled_cap": 8000000,
  "subsampled": false,
  "pairs": {
    "train_val": {
      "unigram": {"observed": 0.207, "null_mean": 0.039, "null_p95": 0.055,
                   "null_p99": 0.055, "null_max": 0.055, "p_value": 0.059,
                   "exceeds_null_p95": true, "exceeds_null_p99": true},
      "bigram": {...}, "conditional": {...}
    }
  },
  "note": "…"
}
```

`exceeds_null_p99` 时向审计 `warnings` 追加一条提示。**与固定阈值的
关系是互补而非替代**：固定阈值继续作为默认硬门输入，零标定回答
「这个值在本语料的抽样噪声标尺上处于什么位置」。

**兼容性**：`audit_data_splits` 新增关键字参数
`shift_null_permutations`（默认 0=关闭）、`shift_null_seed`；
默认调用不产生该段，既有键不变。

### 1.2 train 内部 K 块漂移扫描（`build_train_drift_scan`）

**实现**：把有效训练内容按字节量等分为 K 块（有群组分隔符时块边界
吸附到群组边界，块内不跨群组；吸附在有效字节累计坐标中进行，被清洗
剔除的群组不撑起名义边界），计算块间字节分布两两 JS，报告
`max_pairwise_js`、`max_pair`、`mean_pairwise_js`、`first_vs_last_js`、
逐块字节数，以及超过 `_AUDIT_SHIFT_WARN` 的配对清单（进入 warnings）。

**输出**（`data_audit.train_drift`，schema `smelt-isr/train-drift/v1`）。
有效内容不足以分块（< 2K 字节）时返回 `available: false` 与原因。

**兼容性**：`train_drift_blocks`（默认 0=关闭，取值 2..64）。

### 1.3 近重复阈值的敏感性披露（`build_near_duplicate_threshold_sensitivity`）

**实现**：`collect_near_duplicate_pair_scores` 复用近重复清洗的候选
机制（bottom-k 草图倒排 + 完整 shingle 集合精确复核），但**只读、不
删除**：为每个 train↔eval 候选对收集精确 Jaccard 与包含度（1.4）。
敏感性段基于该分数报告：

- `flagged_by_jaccard`：当前（预注册冻结的）阈值下按 eval split 的
  标记数；
- `near_miss_band`：Jaccard ∈ [T−margin, T) 的近失配对数与受影响
  训练群组数（默认 margin=0.1）；
- `flip_table`：阈值下移 0.2/0.1/0.05/0.02/0.01 时会被新标记的
  配对/群组数；
- 阈值下 0.05 内存在近失配对时向 warnings 追加敏感性提示。

**输出**（`data_audit.near_dup_threshold_sensitivity`，schema
`smelt-isr/near-dup-sensitivity/v1`）。

**兼容性**：`near_dup_sensitivity`（默认 False）、
`near_dup_sensitivity_margin`（默认 0.1）。操作点取
`dataset.near_duplicate_threshold`（与清洗/预注册同一冻结值），
审计不引入第二个阈值。需要群组分隔符；**默认只对照 val**，
test 仅在解封（include_test=True）后参与——与清洗的评估内容
访问纪律完全一致。

### 1.4 包含度（containment）审计（`build_near_dup_containment_audit`）

**实现**：containment = |A∩B|/min(|A|,|B|)（以较小 shingle 集合为
分母）。报告 containment ≥ 阈值且 Jaccard < 阈值的配对——即 Jaccard
口径的盲区（短内容整体嵌入长文档）。只报告证据，不做删除：是否
删除仍由研究者按预注册口径决定。

**输出**（`data_audit.near_dup_containment`，schema
`smelt-isr/near-dup-containment/v1`）：计数、按 split 分组、最多
20 条示例、超限群组跳过数与截断标记；发现配对时向 warnings 追加
提示。关闭 methodology_audit.md §35 的遗留 TODO。

**兼容性**：`near_dup_containment`（默认 False）。

### 1.5 群组长度分布诊断（`build_group_length_diagnostics`）

**实现**：逐 split 统计群组长度的 min/p25/median/p75/p90/p99/max/
mean、`max_over_median` 不均衡比与 `top_decile_byte_share`（≥p90 的
群组占用的字节份额）。`max_over_median > 100` 时向 warnings 追加
提示（等字节分块、群组级清洗与群组 bootstrap 会被少数超长群组
主导，有效群组数可能远低于名义值）。无分隔符时返回
`available: false` 与原因。

**输出**（`data_audit.group_length_diagnostics`，schema
`smelt-isr/group-length-diagnostics/v1`）。分位数为线性插值
（numpy `linear`）口径。

**兼容性**：`group_length_diagnostics`（默认 False）。

### 1.6 时间清单与群组数的交叉核对（`crosscheck_time_order_manifest`）

**实现**：`--split-policy chronological` 的语义是「第 i 个群组 ↔
清单第 i 条时间戳」，因此清单记录数必须与语料群组数严格相等
（与实体清单的计数核对同一口径）。不一致时产生 violation（进入
审计 `violations`，严格模式下致命）并写明两种不一致的典型成因
（清单截断 / 分隔符与清单生成口径不一致）；无群组语料降级为
证据强度说明。

**输出**（`data_audit.time_manifest_crosscheck`，schema
`smelt-isr/time-manifest-crosscheck/v1`）。

**兼容性**：`time_order_manifest`（默认 None=关闭），传入已解析的
清单记录（`read_time_order_manifest` 的返回值）。

## 2. CLI 接线（待主流程解析器可用时）

当前快照中 `exp/mainflow/part_001.py` 为裁剪桩，argparse 解析器不在
树内。函数级接线已全部落地并测试；解析器恢复后按以下映射补齐
（全部默认关闭、进入 `config.json` 归档、写入 data plan 预注册块）：

| CLI 标志 | audit_data_splits 参数 | 建议默认 |
|---|---|---|
| `--data-audit-null-permutations N` | `shift_null_permutations` | 0（关闭） |
| `--data-audit-null-seed N` | `shift_null_seed` | 20261129 |
| `--data-audit-train-drift-blocks K` | `train_drift_blocks` | 0（关闭） |
| `--data-audit-group-lengths` | `group_length_diagnostics` | 关闭 |
| `--data-audit-near-dup-sensitivity [MARGIN]` | `near_dup_sensitivity` / `near_dup_sensitivity_margin` | 关闭 / 0.1 |
| `--data-audit-near-dup-containment` | `near_dup_containment` | 关闭 |

接线时沿用仓库纪律：只读入口（`--compare`、`--check-data-plan` 等）
的互斥清单同步更新；新段键只增不改；预注册 `data` 块新增
`methodology_extensions` 子块冻结上述开关（未知字段仍拒绝）。

## 3. 使用示例

```bash
# 训练前审计（主流程接线后）：
python experiment.py --data corpus.txt \
  --group-separator '<|doc|>' \
  --deduplicate-train-groups \
  --data-audit-null-permutations 64 \
  --data-audit-train-drift-blocks 8 \
  --data-audit-group-lengths \
  --data-audit-near-dup-sensitivity 0.1 \
  --data-audit-near-dup-containment

# 结果落在 config.json：
#   data_audit.shift_null_calibration   偏移 p 值与零分位
#   data_audit.train_drift              train 内部块间 JS
#   data_audit.group_length_diagnostics 群组长度分位数
#   data_audit.near_dup_threshold_sensitivity
#   data_audit.near_dup_containment
```

解读规则（写入运行报告时适用）：

- `distribution_shift` 未超固定阈值 **且** `p_value` 不显著 → 才可写
  「未发现可归因于抽样以外的偏移」；
- 超过固定阈值但 `p_value` 不显著（小型语料）→ 披露「阈值越过但
  未超过同分布零假设，样本量不足以区分」；
- `train_drift.max_pairwise_js` 高 → 先检查是否按来源拼接，再决定
  是否需要按块分层评估或重新划分；
- `near_miss_band.pairs > 0` → 结论必须披露「删除集合对阈值选择
  敏感」，并给出翻转表；
- `containment_only_pairs > 0` → 逐对核对是否转载/摘录，披露处理
  口径（删除与否都必须写明）。

## 4. 测试（已落地）

`tests/_core_DataMethodologyTests.py`（20 个用例，注册进
`tests/test_core.py`）覆盖：

- 线性分位数与 numpy 口径一致；
- 零标定：同质语料观测落在零分布内（p=1.0）、真实偏移语料
  exceeds_null_p99、跨调用确定性、非法置换次数拒绝；
- 漂移扫描：两段异质 train 的首尾 JS > 0.5、同质语料 < 0.05、
  清洗生效时块字节和等于 `effective_train_bytes`、非法块数拒绝；
- 长度诊断：分位数/不均衡比正确、极端不均衡告警、无分隔符降级；
- 包含度：精确嵌入对（containment=1.0、Jaccard≈0.16）被标记而
  Jaccard 口径不标记；被清洗群组不参与配对；score_floor > threshold
  拒绝；
- 敏感性：近失带/翻转表/告警、稳定阈值无告警、非法参数拒绝；
- 清单核对：对齐/不一致/无群组/未提供四种情形，不一致进
  `violations`；
- 审计接线：默认调用无任何新段；启用后既有键逐项相等
  （只增不改）；无分隔符时近重复段显式降级。

## 5. 优先级与实施状态

| 优先级 | 改进项 | 状态 | 验收标准 |
|---|---|---|---|
| P0 | 偏移零假设标定 | 已实现 | 同质语料 p=1.0；偏移语料 p≤1/(B+1) 上界；回归测试通过 |
| P0 | 近重复阈值敏感性 | 已实现 | 近失带/翻转表数值与手算一致；测试通过 |
| P1 | containment 审计 | 已实现 | 嵌入型配对被标记（Jaccard 盲区）；测试通过 |
| P1 | train 内部漂移 | 已实现 | 异质语料首尾 JS>0.5；清洗口径一致；测试通过 |
| P2 | 群组长度诊断 | 已实现 | 分位数正确；极端不均衡告警；测试通过 |
| P2 | 时间清单交叉核对 | 已实现 | 不一致进 violations；测试通过 |
| P3 | CLI 接线 + 预注册子块 | 待主流程解析器恢复 | §2 映射表；`--compare` 互斥清单同步 |

## 6. 仍有限制

- **零标定的 p 值分辨率受 B 限制**（1/(B+1)）；B≤512，不足以支持
  精细的 p 值报告，只用于「是否超出零分布尾部」的判定。
- **置换零假设假定观测可交换**：对强时间结构语料（相邻字节强相关），
  二元组观测层的可交换性是近似；漂移扫描与零标定应一起解读。
- **bottom-k 草图的候选召回有界**：候选由 128 个最小哈希的碰撞产生，
  超大文档（百万 shingle 级）的召回随集合增大下降（与既有清洗
  机制同一限制，非本批引入）；>4 MiB 群组仍显式跳过并计数。
- **精确复核是 64 位哈希口径**而非逐字节比较（与 `_plan_train_
  near_duplicate_cleaning` 一致）；碰撞概率在千万级 shingle 下约
  1e-6，段内已披露。
- **单一切分点的方差仍不可估计**：本批改进让单切分下的审计结论
  可辩护，但「换一个切分点结论是否稳定」仍需多切分/重复划分
  运行（后续批次：seeded re-split 支持与 split 层聚合）。
- **漂移块数 K 是诊断参数**：K 大则块小、噪声大；不把 K 块结果
  直接当作显著性结论。

## 7. 实施原则（与仓库既有约定一致）

- 新段默认关闭；默认调用路径的行为与既有键集合逐位不变
  （测试 `test_audit_sections_append_only_and_read_only` 固化）。
- 新 JSON 字段只增不改；schema 以 `smelt-isr/<name>/v1` 命名。
- 全部扩展段只读：不删除、不改写字节，不改变任何硬门判定。
- 随机性全部走局部 `torch.Generator` + 确定性子种子，不设全局种子，
  不依赖 `hash()`。
- 评估内容访问纪律不变：敏感性/包含度默认只读 val，test 仅解封后
  参与，且不写任何「test 未被读取」的虚假声明。
