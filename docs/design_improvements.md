# 设计-准备阶段的方法学差距分析与改进路线

本文档登记 SMELT-ISR 设计-准备阶段（design preparation）的已知方法学差距与改进项，供确证实验冻结前复核。每项标注优先级（P0 阻塞 / P1 计划中 / P2 探索性）与对应落地位置。

## 已落地工具（可直接使用）

| 能力 | 落地位置 | 说明 |
|---|---|---|
| 先验功效分析 | `exp/part_022_comparison_protocol.py`、`exp/part_025_statistics.py` | `expected_seed_sd_relative`、`target_power`、`alpha`、`planned_comparisons`，按 Holm 校正后的 alpha 计算所需种子数 |
| 随机化区组与运行顺序 | `schemas/preregistration.v1.json` `run_order` | `grouped`/`blocked`/`randomized`/`counterbalanced`/`williams`，避免机器热漂移与处理效应混杂 |
| 停止规则与排除标准 | `schemas/preregistration.v1.json` `stopping_rules`、`exclusion_criteria` | `max_total_runs`、`interim_look_steps`、`exclusion_rules`，防止序贯偷看与事后选择性排除 |
| 评估窗口功效规划 | `exp/part_074_evaluation_design.py` | `plan_evaluation_windows` 按 AR(1) 有效窗口数反解 `--eval-batches`，训练入口核对实际窗口数 |
| 基准合理性与幽灵基线守卫 | `docs/comparative_ablation_guide.md` §"基线合理性" | unigram/n-gram 参考、PR-AUC 随机水平、`--suite-baseline-tuning` |
| 盲分析与解盲留痕 | `exp/part_069_research_ledgers.py`、测试 `tests/_core_BlindAnalysisTests.py` | `blind_analysis_plan`/`load_blind_mapping`/`apply_blind_labels`/`unblind_analysis` |

## 已知差距与改进路线

### G1：研究者自由度（researcher degrees of freedom）未登记 —— P1（计划中）

**差距**：预注册只冻结了训侧协议（数据、模式、种子、主指标、共同步数），未冻结分析侧的选择点。`--compare` 在看到结果后可自由选用 `val_loss`、`val_ppl`、`val_loss_at_common_step`、`routing_jaccard_branch` 等多种指标，并可在指标家族内挑显著者作为结论，属于事后选择性报告（p-hacking）。

**改进**：在预注册顶层新增可选块 `analysis_degrees_of_freedom`，登记：
- `declared_metrics`：允许作为判定指标的指标名集合（`--compare-metric` 必须是其子集，否则降级为探索性证据）；
- `declared_comparisons`：允许的两两对比列表（与 `comparisons` 子集一致）；
- `window_policy`：评估窗口选择口径（固定窗口 / 常步数窗口，禁止按结果挑窗口）；
- `exclusion_policy`：允许剔除运行的条件（仅限预声明的 `exclusion_criteria.exclusion_rules`，不得按结果方向剔除）；
- `subgroup_analysis`：是否允许子组/亚群分析，允许时必须预声明子组定义与判定指标。

落地位置：`schemas/preregistration.v1.json`、`exp/part_033_preregistration_core.py`、`exp/part_034_preregistration_schema.py`、`preregistration.example.json`、`--compare` 入口（`exp/part_021_comparison.py`/`part_022_comparison_protocol.py`）在执行前核对所用指标/对比是否在登记集合内。

### G2：多设备并行执行的设计计划拆分 —— P1（计划中）

**差距**：`--suite-modes`/`--suite-ablation` 在单进程顺序执行，多设备并行时缺乏「哪台设备跑哪个臂/种子、种子与设备的绑定、失败重试归属」的预先计划，并行后汇总时难以区分「方法差异」与「设备差异」。

**改进**：新增预注册可选块 `device_allocation`，声明设备指纹（CPU 型号、CUDA 可用性、torch 版本、确定性算子开关）与臂/种子到设备的映射；`--compare` 汇总时按设备分层展示，设备间差异大时给出 `[device-heterogeneity]` 警告。设计计划可按 `docs/design_preparation.md` §3 拆分为多台设备的独立子计划，每台子计划复用同一 `study_id` 与 `frozen_commit`。

落地位置：`schemas/preregistration.v1.json`、`exp/part_045_design_plan.py`、`exp/part_048_training_sweep.py`。

### G3：交叉验证（k-fold / 留一法）缺失 —— P2（探索性）

**差距**：主训练流程为单次 `contiguous` / `chronological` 切分；`exp/part_055_sensitivity_analysis.py` 的 `run_cross_validation_sensitivity` 仅作为敏感性分析的可选片段，未纳入主 CLI 与预注册协议。

**改进**：新增 `--cv-folds N --cv-policy contiguous|chronological|grouped` CLI 入口，按 folds 轮换 val/test，每 fold 独立训练并以配对差值汇总；预注册 `data.cross_validation` 块冻结 `n_folds`、`cv_policy`、`group_separator` 要求。作为稳健性检验而非主判定口径（主判定仍按预注册 `common_step`）。

落地位置：`exp/part_005_data_manifest.py`（切分复用）、`experiment.py` `--cv-*` 参数、`exp/part_021_comparison.py` 配对汇总。

### G4：跨数据集 / 跨语言泛化验证 —— P2（探索性）

**差距**：实验以单语料为主；`exp/part_058_cross_dataset.py` 存在但为独立分析脚本，未与预注册、主指标、判定口径集成。

**改进**：新增 `--cross-dataset` 入口与预注册 `data.cross_validation`/`generalization` 块，按 leave-one-dataset-out 方式评估泛化，并在 `--compare` 报告中区分「域内验证」与「跨域泛化」两套判定。

落地位置：`exp/part_058_cross_dataset.py`、`schemas/preregistration.v1.json` `data.generalization`。

### G5：分析预登记文件与执行分离 —— P2（探索性）

**差距**：分析计划（用哪些指标、哪些对比、哪些子组）与训练预注册分离，缺少独立的分析预登记文件，分析入口不核对「分析是否按预先登记的计划执行」。

**改进**：新增 `analysis_preregistration.json` 模板与校验器，记录 `planned_metrics`、`planned_contrasts`、`planned_subgroups`、`decision_rule`；`--compare` 执行前加载该文件并核对实际使用的指标/对比子集，未登记的指标只能作探索性证据并标记 `[exploratory]`。

落地位置：`scripts/validate_analysis_preregistration.py`（新增，`scripts/` 允许新增）、`exp/part_022_comparison_protocol.py`。

## 多设备分配示例（G2 预览）

```json
{
  "device_allocation": {
    "devices": [
      {"id": "gpu-0", "fingerprint": {"torch": "2.14.1+cpu", "cuda": false, "deterministic": true}},
      {"id": "gpu-1", "fingerprint": {"torch": "2.14.1+cpu", "cuda": false, "deterministic": true}}
    ],
    "mapping": [
      {"device": "gpu-0", "arms": ["smelt", "A"], "seeds": [42, 43, 44]},
      {"device": "gpu-1", "arms": ["B", "B_early"], "seeds": [45, 46, 47]}
    ],
    "retry_policy": "failed_run_rebinds_to_same_device"
  }
}
```

## 注册锚点（预注册锁定点）

确证实验冻结后，以下锚点不得再改（改动即新研究阶段，须重新预注册）：
1. `frozen_commit` 与 `frozen_source_tree_sha256`（代码版本）；
2. `data.sha256`、`split_policy`、`val_fraction`、`test_fraction`（数据与切分）；
3. `primary_metric`、`common_step`、`min_effect`、`direction`（主判定口径）；
4. `comparisons`、`seeds`、`baseline_mode`（对照臂与种子集合）；
5. `cleaning` 开关与阈值（数据清洗协议）；
6. `analysis_degrees_of_freedom`（G1 落地后：允许的判定指标与对比集合）。

## 与现有文档的对应关系

- `docs/experiment_protocol.md`：冻结 → 预注册 → 运行 → 解封 → 归档的完整协议（本文档是其差距分析附件）
- `docs/design_preparation.md`：设计准备与预检（`--design-readiness`）
- `docs/replication_ladder.md`：试点 → 确证 → 复制的升级判据
- `docs/comparative_ablation_guide.md`：全因子消融与机制对照
