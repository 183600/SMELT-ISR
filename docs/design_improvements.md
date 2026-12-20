# 设计-准备阶段的方法学差距分析与改进路线

本文档登记 SMELT-ISR 确证实验设计-准备阶段的已知方法学缺口，并给出改进路线与已落地工具。对应 `docs/INDEX.md` 的「设计-准备阶段方法学差距与改进路线」查表项。

## 一、方法学差距清单

| 编号 | 差距 | 当前状态 | 风险 | 改进优先级 |
|---|---|---|---|---|
| G1 | 初始化方案默认值分歧 | `Config.init_scheme` 默认 `"module_order"`，CLI `--init-scheme` 默认 `"name_hash"`；两者不一致，脚本与程序化调用可能得到不同初始权重 | 同一配置下不同入口结果不可复现，A/B 配对比较混入初始化差异 | 高（已修复：Config 默认改为 `"name_hash"`） |
| G2 | 多设备并行执行缺少锚点 | `scripts/device_allocation.py` 可生成设备分配计划，但未与预注册 `run_order` 锚点绑定 | 多台设备并行时运行顺序不可控，配对 t 检验的配对关系可能被打乱 | 中 |
| G3 | 剂量-响应上限过低 | `_MAX_LOOP_DEPTH = 8`，smelt 循环深度 r 只能抽样到 8 | 无法探测 r>8 的剂量-响应拐点，可能错过「更多循环不再改善」的阈值 | 中（已改为 16） |
| G4 | 缺少跨种子证据合成 | `--compare` 按种子聚合 Mean±Std 并做配对 t/Welch 检验，但没有层次贝叶斯元分析把种子级方差显式建模 | 种子间异质性被简单标准差汇总，无法区分「方法效应」与「种子效应」 | 中 |
| G5 | 等价性边界规划缺少种子数外推 | TOST 等价性已给出 `seeds_to_achieve`，但未按 Holm 校正后的 alpha 做保守外推 | 规划的种子数可能偏乐观，实际功效不足 | 中 |
| G6 | 复制阶梯与预注册未双向锁定 | `scripts/replication_ladder.py` 可核对试点→确证→复制升级判据，但未与预注册 `frozen_commit`/`frozen_source_tree_sha256` 双向锁定 | 试点结论可能被错误承接到确证阶段，确证阶段代码漂移不可检测 | 中 |

## 二、改进路线（已落地与待做）

### G1 · 初始化方案默认值统一（已落地）

- **变更**：`exp/part_000_config.py` 中 `Config.init_scheme` 默认值由 `"module_order"` 改为 `"name_hash"`，与 CLI `--init-scheme` 默认值一致。
- **理由**：`name_hash` 按参数名与运行种子派生独立随机流，使共享层在不同 mode 间逐位一致，避免把初始化差异混进 A/B/local_base 的配对比较；`module_order` 仅保留作为历史行为选项。
- **影响**：程序化构造 `Config()`（不传 `init_scheme`）与 CLI 默认行为现在一致；所有依赖默认初始化的旧运行若需严格复现，应在预注册中显式写入 `init_scheme`。

### G2 · 多设备并行执行锚点（待做）

- **工具**：`scripts/device_allocation.py` 生成设备分配计划（`device_allocation.json`）。
- **待做**：将分配计划中的 `run_order` 与预注册 `run_order` 字段双向校验；在 `make preregistration-consistency` 中增加设备分配 × 预注册运行顺序一致性检查。
- **参考**：`docs/replication_ladder.md` G6 项、`exp/part_022_comparison_protocol.py` 中的 `run_order` 记录。

### G3 · 剂量-响应上限提升（已落地）

- **变更**：`exp/part_000_config.py` 中 `_MAX_LOOP_DEPTH` 由 8 提升至 16。
- **理由**：允许 smelt 循环深度 r 做到 16 的剂量-响应消融，检测「循环更多次是否继续改善」的拐点。
- **影响**：`loop_depth > 16` 仍被拒绝；非 smelt 模式仍不可改写 `loop_depth`。

### G4 · 跨种子证据合成：层次贝叶斯元分析（新增模块）

- **新增**：`exp/analysis/hierarchical_meta.py` —— 对多种子实验单元做层次贝叶斯元分析，把种子级观测建模为 `y_{ij} ~ Normal(theta_i, sigma^2)`，`theta_i ~ Normal(mu, tau^2)`，其中 `mu` 为方法效应，`tau` 为种子间异质性。
- **输出**：方法效应后验均值、95% HDI、种子间异质性 `tau` 的后验分布、P(mu > 0)、P(tau > 0) 等，与 `--compare` 的频率论结论并排解读。
- **用法**：`python -m exp.analysis.hierarchical_meta --runs-dir <dir> --metric val_loss --output hierarchical_meta.json`。
- **注意**：此模块是频率论管线的补充证据，不替代 Holm 校正 t 检验或 TOST 等价性判定；先验尺度必须随结果一起声明，不得看到数据后再调整。

### G5 · 等价性边界保守种子数规划（待做）

- **现状**：`exp/analysisflow/part_000.py` 已输出 `seeds_to_achieve`（基于当前种子间标准差的点估计外推）。
- **待做**：按 Holm-Bonferroni 校正后的 alpha（`alpha / family_size`）重新计算保守 `seeds_to_achieve`，并在等价性报告中同时给出「未校正」与「 Holm 保守」两种所需种子数。
- **参考**：`exp/analysisflow/part_000.py` 第 365 行已打印 Holm 首步阈值 `alpha/m`，可复用该逻辑。

### G6 · 复制阶梯与预注册双向锁定（待做）

- **工具**：`scripts/replication_ladder.py` 核对试点→确证→复制升级判据（study_id、种子、方向翻转、跨轮合并、试点校准承接）。
- **待做**：在 `make preregistration-consistency` 中增加 `frozen_commit` × 源码树指纹一致性检查；`replication_ladder.py` 在冻结前核对时强制核对 `frozen_source_tree_sha256` 与当前源码树是否一致。
- **参考**：`docs/replication_ladder.md`、`experiment_protocol.md` 第 1 节冻结流程。

## 三、已落地工具索引

| 工具 | 路径 | 用途 |
|---|---|---|
| 初始化方案统一 | `exp/part_000_config.py` | `Config.init_scheme` 默认 `"name_hash"` |
| 剂量-响应上限 | `exp/part_000_config.py` | `_MAX_LOOP_DEPTH = 16` |
| 层次贝叶斯元分析 | `exp/analysis/hierarchical_meta.py` | 跨种子证据合成（新增） |
| 设备分配 | `scripts/device_allocation.py` | 多设备并行运行计划（G2 待与预注册锚定） |
| 复制阶梯核对 | `scripts/replication_ladder.py` | 试点→确证→复制升级判据（G6 待与预注册双向锁定） |
| 预注册一致性 | `make preregistration-consistency` | JSON Schema 与 Python 校验器一致性（待加入 G2/G6 检查） |

## 四、使用建议

1. **确证实验前**：先读 `experiment_protocol.md` 完成冻结与预注册；在预注册中显式声明 `init_scheme`、`loop_depth`（如适用）、等价界与所需种子数。
2. **多设备运行**：使用 `scripts/device_allocation.py` 生成分配计划，并将 `run_order` 写入预注册；执行前用 `make preregistration-consistency` 核对一致性。
3. **剂量-响应消融**：smelt 模式可将 `loop_depth` 设为 2/4/8/16，观察性能是否随 r 单调改善或出现拐点。
4. **跨种子结论**：以 `--compare` 的 Holm 校正 t 检验为主要判定，辅以 `exp/analysis/hierarchical_meta.py` 的层次贝叶斯后验作为补充证据；若种子间异质性 `tau` 后验显著大于 0，应谨慎解读汇总均值，并报告种子级分布。
