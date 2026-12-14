r"""SMELT-ISR 结果分析扩展包。

本包是 exec 组合的 ``exp/part_*.py`` 拆分文件之外的**独立可导入**
模块：ruff 与 mypy 都会检查这里的代码（见 ``pyproject.toml``），
因此新增的结果分析能力优先放在这里，而不是追加到拆分文件里。

职责边界：

- ``plan_coverage``：分析计划覆盖审计——回答「这份结论是用什么
  方法得到的、缺了哪些方法学保障」。
- ``extensions``：已实现但此前无法从 CLI 触达的纯分析扩展
  （元分析、序贯检验、负对照）。
- ``multiverse``：多重宇宙分析（specification curve）——枚举
  同样可辩护的分析口径，量化预注册未锁定的残余分析者自由度。
- ``blinding``：盲分析映射的匿名化与解盲留痕入口。
- ``effect_calibration``：效应量解释阈值的领域校准——把 Cohen
  通用 small/medium/large 阈值与本领域效应分布并排对照。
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
- ``pcurve``：p-curve 分析——对可见的显著结果建立 p 值分布，
  做右偏/平坦/30%/90% 检验，评估证据价值并检测选择性汇报。
- ``mechanism_factorial``：机制对照的因子效应与保守判定——估计
  「延迟合并方案 vs 单因素机制对照」自身的 2×2 主效应/交互，并
  按档位一致性与实质等价（TOST）给出不夸大的机制归因 verdict。
"""

from .bayesian import (
    BAYESIAN_SCHEMA,
    format_bayesian_summary,
    run_bayesian_analysis,
    validate_bayesian_options,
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
    "BOOTSTRAP_ADEQUACY_SCHEMA",
    "CURVE_PHENOTYPE_SCHEMA",
    "EFFECT_CALIBRATION_SCHEMA",
    "MECHANISM_FACTORIAL_SCHEMA",
    "MULTIVERSE_SCHEMA",
    "NEGATIVE_CONTROLS_SCHEMA",
    "PCURVE_SCHEMA",
    "SEED_STABILITY_SCHEMA",
    "SEQUENTIAL_SCHEMA",
    "TIME_TO_QUALITY_DERIVED_METRIC",
    "TIME_TO_QUALITY_SCHEMA",
    "TRAJECTORY_SCHEMA",
    "TYPE_SM_SCHEMA",
    "analysis_plan_coverage",
    "apply_blind_analysis",
    "compute_sequential_boundaries",
    "compute_type_sm_error",
    "first_passage_step",
    "format_bayesian_summary",
    "format_bootstrap_adequacy_summary",
    "format_coverage_summary",
    "format_curve_phenotype_summary",
    "format_effect_calibration_summary",
    "format_mechanism_factorial_summary",
    "format_meta_summary",
    "format_multiverse_summary",
    "format_negative_controls_summary",
    "format_pcurve_summary",
    "format_seed_stability_summary",
    "format_sequential_summary",
    "format_time_to_quality_summary",
    "format_type_sm_summary",
    "format_trajectory_summary",
    "mechanism_evidence_verdict",
    "mechanism_factorial_designs",
    "mechanism_factorial_effects",
    "resolve_run_targets",
    "run_bayesian_analysis",
    "run_bootstrap_adequacy_analysis",
    "run_curve_phenotype_analysis",
    "run_effect_size_calibration",
    "run_meta_analysis",
    "run_multiverse_analysis",
    "run_negative_controls",
    "run_pcurve_analysis",
    "run_seed_stability_analysis",
    "run_sequential_analysis",
    "run_time_to_quality_analysis",
    "run_trajectory_analysis",
    "run_type_sm_analysis",
    "time_to_quality_metric_is_lower_better",
    "trajectory_analysis_metric_is_lower_better",
    "unblind_and_record",
    "validate_bayesian_options",
    "validate_bootstrap_adequacy_options",
    "validate_curve_phenotype_options",
    "validate_multiverse_options",
    "validate_pcurve_options",
    "validate_seed_stability_options",
    "validate_time_to_quality_options",
    "validate_trajectory_options",
]
