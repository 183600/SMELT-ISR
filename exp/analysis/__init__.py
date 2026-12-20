r"""SMELT-ISR 结果分析扩展包。

本包是 exec 组合的 ``exp/part_*.py`` 拆分文件之外的**独立可导入**
模块：ruff 会检查这里的代码；mypy 目前不检查本包（``pyproject.toml``
的 ``[tool.mypy] exclude`` 显式排除了 ``exp/analysis``，静态检查由
pytest + unittest + ``--self-test`` 的运行时门兜底），新增结果的
分析能力仍优先放在这里，而不是追加到拆分文件里。

职责边界：

- ``plan_coverage``：分析计划覆盖审计——回答「这份结论是用什么
  方法得到的、缺了哪些方法学保障」。
- ``extensions``：已实现但此前无法从 CLI 触达的纯分析扩展
  （元分析、序贯检验、负对照）。
- ``sequential``：精确群体序贯边界——Armitage–McPherson–Rowe
  递归数值积分 + Lan–DeMets α 花费函数，支持任意信息分数；
  取代 union bound 标定（更紧、功效更高，FWER 仍恰好 = alpha）。
- ``reml_meta``：REML 随机效应元分析——兑现文档承诺的第二估计器，
  与 DerSimonian-Laird 并列作敏感性对照。
- ``restricted_permutation``：种子区组内的受限置换零分布（配对
  符号翻转）——修复全局标签置换在随机化区组设计下的可交换性
  违反。
- ``multiverse``：多重宇宙分析（specification curve）——枚举
  同样可辩护的分析口径，量化预注册未锁定的残余分析者自由度。
- ``blinding``：盲分析映射的匿名化与解盲留痕入口。
- ``effect_calibration``：效应量解释阈值的领域校准——把 Cohen
  通用 small/medium/large 阈值与本领域效应分布并排对照。
- ``hierarchical_meta``：层次贝叶斯元分析——把多种子实验单元的
  逐种子效应建模为 y~N(theta_i, se^2)、theta_i~N(mu, tau^2)，给出
  方法效应 mu 与种子间异质性 tau 的完整后验（Metropolis-Hastings
  采样），作为 --compare 频率论管线的补充证据。
- ``curve_phenotype``：收敛表型聚类——DTW 距离 + 层次聚类识别
  「早快晚慢 / 晚快早慢」等收敛模式，量化逐臂种子是否落在同一
  收敛表型。
- ``type_errors``：Type S（符号）/ Type M（量级）错误分析——
  显著性过滤下「显著结论方向出错」的概率与「幅度被夸大」的
  预期倍数（Gelman & Carlin 2014），与功效/MDE 互补。
- ``seed_stability``：种子抽样稳定性（平衡对半切分）与下一个
  种子的 t 预测区间，以及 bootstrap 区间边界的蒙特卡洛充分性
  诊断——量化「分析自身」对种子抽样与重分次数的可靠性。
- ``bayesian``：JZS（Jeffreys-Zellner-Siow）Cauchy 先验的贝叶斯
  补充分析——BF10、P(H1\|D)、P(δ>0\|D)、后验均值与 95% HDI，
  作为频率论 p 值/TOST 的互补证据。
- ``bca_bootstrap``：BCa（偏差校正 + 加速）bootstrap 区间——补齐
  percentile 区间对偏态分布与 B 无关的系统偏差这一已声明缺口，
  作为主管线区间的事后敏感性对照（不改判定）。
- ``pcurve``：p-curve 分析——对可见的显著结果建立 p 值分布，
  做右偏/平坦/30%/90% 检验，评估证据价值并检测选择性汇报。
- ``mechanism_factorial``：机制对照的因子效应与保守判定——估计
  「延迟合并方案 vs 单因素机制对照」自身的 2×2 主效应/交互，并
  按档位一致性与实质等价（TOST）给出不夸大的机制归因 verdict。
- ``selection_inflation``：跨臂择优的选择膨胀审计——用 Westfall–
  Young maxT 整行符号翻转给出「在 K 个变体里挑最优报告」这一
  操作本身的选择校正 p 值、膨胀因子与赢家稳定性；与 Holm（固定
  家族的 FWER）、Type S/M（显著性过滤）、多宇宙（口径选择）互补，
  量化「臂间择优」这一最常见报告方式的 winner's curse。
- ``sobol_sensitivity``：基于 Saltelli 采样的 Sobol 全局灵敏度分析——
  给出各超参数的一阶指数 S1（主效应）与总效应指数 ST（含交互），
  ST − S1 为交互贡献，用于识别「结论仅在极窄超参数区间成立」的
  脆弱发现，并超越 part_055 的一因一扰动扫描（仅线性回归/弹性）。
- ``contamination``：外部基准污染审计——用字节 n-gram 碰撞检查
  「外部评测基准内容是否混进训练语料」这一仓库泄露硬门管不到的
  数据准备问题；给出逐基准 × 逐 split 命中数、基准字节覆盖率与
  可人工核验的命中片段（只读、无随机性、独立可导入）。
- ``effective_data``：train 有效唯一数据量推导——把既有审计的
  train 内部重复计数（分块/群组/窗口三口径）转换成有效唯一占比、
  重复因子、MDE 膨胀倍数与同功效种子数补偿，回应「重复 token
  边际收益递减」下的数据规模与功效解读（只读纯函数）。
- ``run_influence``：逐运行影响归因与稳健位置敏感性——对每个
  携带逐种子配对差值的对比给出 DFBETA 式逐运行影响（哪个运行
  在量级上驱动 headline 效应）与 Hodges–Lehmann / 截尾均值 /
  秩双列相关的稳健位置复核（方向/量级是否依赖估计量选择），
  补齐 fragility 只回答「删几个种子失去显著性」不指认运行、
  Wilcoxon 只给 p 不给稳健量级的缺口（只读、无随机性）。
"""

from .bayesian import (
    BAYESIAN_SCHEMA,
    format_bayesian_summary,
    run_bayesian_analysis,
    validate_bayesian_options,
)
from .bca_bootstrap import (
    BCA_BOOTSTRAP_SCHEMA,
    BCA_CONTRAST_SENSITIVITY_SCHEMA,
    bca_bootstrap_interval,
    format_bca_bootstrap_summary,
    format_bca_sensitivity_summary,
    run_bca_contrast_sensitivity,
    validate_bca_bootstrap_options,
)
from .contamination import (
    CONTAMINATION_SCHEMA,
    audit_benchmark_contamination,
    format_contamination_summary,
    split_bounds_for_total,
    validate_contamination_options,
)
from .effective_data import (
    EFFECTIVE_DATA_SCHEMA,
    derive_effective_train_data,
    format_effective_train_data_summary,
)
from .blinding import apply_blind_analysis, unblind_and_record
from .curve_phenotype import (
    CURVE_PHENOTYPE_SCHEMA,
    format_curve_phenotype_summary,
    run_curve_phenotype_analysis,
    validate_curve_phenotype_options,
)
from .effect_calibration import (
    EFFECT_CALIBRATION_SCHEMA,
    format_effect_calibration_summary,
    run_effect_size_calibration,
)
from .hierarchical_meta import (
    HIERARCHICAL_META_SCHEMA,
    HierarchicalMetaResult,
    format_hierarchical_meta_summary,
    run_hierarchical_meta_analysis,
    validate_hierarchical_meta_options,
    write_hierarchical_meta_json,
)
from .extensions import (
    NEGATIVE_CONTROLS_SCHEMA,
    SEQUENTIAL_SCHEMA,
    compute_sequential_boundaries,
    format_meta_summary,
    format_negative_controls_summary,
    format_sequential_summary,
    run_meta_analysis,
    run_negative_controls,
    run_sequential_analysis,
)
from .reml_meta import (
    REML_META_SCHEMA,
    REML_MIN_STUDIES,
    meta_analyze_reml,
    reml_tau_squared,
)
from .restricted_permutation import (
    RESTRICTED_PERMUTATION_SCHEMA,
    format_paired_permutation_summary,
    paired_sign_flip_null,
)
from .run_influence import (
    RUN_INFLUENCE_SCHEMA,
    format_run_influence_summary,
    hodges_lehmann_estimate,
    rank_biserial_correlation,
    run_contrast_influence_entry,
    run_influence_profile,
    run_run_influence_analysis,
    trimmed_mean,
    validate_run_influence_options,
)
from .sequential import (
    SEQUENTIAL_BOUNDARY_SCHEMA,
    alpha_spending_boundaries,
    boundary_shape_values,
    crossing_probability,
    exact_shape_boundaries,
    normalize_information_fractions,
    obrien_fleming_spending,
    pocock_spending,
    spending_function,
)
from .mechanism_factorial import (
    MECHANISM_FACTORIAL_SCHEMA,
    format_mechanism_factorial_summary,
    mechanism_evidence_verdict,
    mechanism_factorial_designs,
    mechanism_factorial_effects,
)
from .multiverse import (
    MULTIVERSE_SCHEMA,
    format_multiverse_summary,
    run_multiverse_analysis,
    validate_multiverse_options,
)
from .pcurve import (
    PCURVE_SCHEMA,
    format_pcurve_summary,
    run_pcurve_analysis,
    validate_pcurve_options,
)
from .plan_coverage import (
    ANALYSIS_COVERAGE_SCHEMA,
    analysis_plan_coverage,
    format_coverage_summary,
)
from .seed_stability import (
    BOOTSTRAP_ADEQUACY_SCHEMA,
    SEED_STABILITY_SCHEMA,
    format_bootstrap_adequacy_summary,
    format_seed_stability_summary,
    run_bootstrap_adequacy_analysis,
    run_seed_stability_analysis,
    validate_bootstrap_adequacy_options,
    validate_seed_stability_options,
)
from .selection_inflation import (
    MAX_EXACT_SEEDS,
    SELECTION_INFLATION_SCHEMA,
    format_selection_inflation_summary,
    run_selection_inflation_analysis,
    validate_selection_inflation_options,
)
from .sobol_sensitivity import (
    SOBOL_SCHEMA,
    format_sobol_sensitivity_summary,
    sobol_indices,
    validate_sobol_options,
)
from .time_to_quality import DERIVED_METRIC as TIME_TO_QUALITY_DERIVED_METRIC
from .time_to_quality import (
    TIME_TO_QUALITY_SCHEMA,
    first_passage_step,
    format_time_to_quality_summary,
    resolve_run_targets,
    run_time_to_quality_analysis,
    validate_time_to_quality_options,
)
from .time_to_quality import metric_is_lower_better as time_to_quality_metric_is_lower_better
from .trajectory_analysis import (
    TRAJECTORY_SCHEMA,
    format_trajectory_summary,
    run_trajectory_analysis,
    validate_trajectory_options,
)
from .type_errors import (
    TYPE_SM_SCHEMA,
    compute_type_sm_error,
    format_type_sm_summary,
    run_type_sm_analysis,
)

__all__ = [
    "ANALYSIS_COVERAGE_SCHEMA",
    "BAYESIAN_SCHEMA",
    "BCA_BOOTSTRAP_SCHEMA",
    "BCA_CONTRAST_SENSITIVITY_SCHEMA",
    "BOOTSTRAP_ADEQUACY_SCHEMA",
    "CONTAMINATION_SCHEMA",
    "CURVE_PHENOTYPE_SCHEMA",
    "EFFECTIVE_DATA_SCHEMA",
    "EFFECT_CALIBRATION_SCHEMA",
    "HIERARCHICAL_META_SCHEMA",
    "MAX_EXACT_SEEDS",
    "MECHANISM_FACTORIAL_SCHEMA",
    "MULTIVERSE_SCHEMA",
    "NEGATIVE_CONTROLS_SCHEMA",
    "PCURVE_SCHEMA",
    "REML_META_SCHEMA",
    "REML_MIN_STUDIES",
    "RESTRICTED_PERMUTATION_SCHEMA",
    "RUN_INFLUENCE_SCHEMA",
    "SEED_STABILITY_SCHEMA",
    "SELECTION_INFLATION_SCHEMA",
    "SEQUENTIAL_BOUNDARY_SCHEMA",
    "SEQUENTIAL_SCHEMA",
    "SOBOL_SCHEMA",
    "TIME_TO_QUALITY_DERIVED_METRIC",
    "TIME_TO_QUALITY_SCHEMA",
    "TRAJECTORY_SCHEMA",
    "TYPE_SM_SCHEMA",
    "HierarchicalMetaResult",
    "alpha_spending_boundaries",
    "analysis_plan_coverage",
    "apply_blind_analysis",
    "audit_benchmark_contamination",
    "bca_bootstrap_interval",
    "boundary_shape_values",
    "compute_sequential_boundaries",
    "compute_type_sm_error",
    "crossing_probability",
    "derive_effective_train_data",
    "exact_shape_boundaries",
    "first_passage_step",
    "format_bayesian_summary",
    "format_bca_bootstrap_summary",
    "format_bca_sensitivity_summary",
    "format_bootstrap_adequacy_summary",
    "format_contamination_summary",
    "format_coverage_summary",
    "format_curve_phenotype_summary",
    "format_effect_calibration_summary",
    "format_effective_train_data_summary",
    "format_hierarchical_meta_summary",
    "format_mechanism_factorial_summary",
    "format_meta_summary",
    "format_multiverse_summary",
    "format_negative_controls_summary",
    "format_paired_permutation_summary",
    "format_pcurve_summary",
    "format_run_influence_summary",
    "format_seed_stability_summary",
    "format_selection_inflation_summary",
    "format_sequential_summary",
    "format_sobol_sensitivity_summary",
    "format_time_to_quality_summary",
    "format_trajectory_summary",
    "format_type_sm_summary",
    "hodges_lehmann_estimate",
    "mechanism_evidence_verdict",
    "mechanism_factorial_designs",
    "mechanism_factorial_effects",
    "meta_analyze_reml",
    "normalize_information_fractions",
    "obrien_fleming_spending",
    "paired_sign_flip_null",
    "pocock_spending",
    "rank_biserial_correlation",
    "reml_tau_squared",
    "resolve_run_targets",
    "run_bayesian_analysis",
    "run_bca_contrast_sensitivity",
    "run_bootstrap_adequacy_analysis",
    "run_contrast_influence_entry",
    "run_curve_phenotype_analysis",
    "run_effect_size_calibration",
    "run_hierarchical_meta_analysis",
    "run_influence_profile",
    "run_meta_analysis",
    "run_multiverse_analysis",
    "run_negative_controls",
    "run_pcurve_analysis",
    "run_run_influence_analysis",
    "run_seed_stability_analysis",
    "run_selection_inflation_analysis",
    "run_sequential_analysis",
    "run_time_to_quality_analysis",
    "run_trajectory_analysis",
    "run_type_sm_analysis",
    "sobol_indices",
    "spending_function",
    "split_bounds_for_total",
    "time_to_quality_metric_is_lower_better",
    "trimmed_mean",
    "unblind_and_record",
    "validate_bayesian_options",
    "validate_bca_bootstrap_options",
    "validate_bootstrap_adequacy_options",
    "validate_contamination_options",
    "validate_curve_phenotype_options",
    "validate_hierarchical_meta_options",
    "validate_multiverse_options",
    "validate_pcurve_options",
    "validate_run_influence_options",
    "validate_seed_stability_options",
    "validate_selection_inflation_options",
    "validate_sobol_options",
    "validate_time_to_quality_options",
    "validate_trajectory_options",
    "write_hierarchical_meta_json",
]
