# API 参考

## 配置系统

### `Config` (exp.part_000_config.Config)

统一实验配置类。

```python
@dataclass
class Config:
    # 模型结构
    vocab_size: int = 256
    seq_len: int = 128
    d_model: int = 128
    n_heads: int = 4
    n_kv_heads: Optional[int] = None  # None = n_heads (MHA)
    n_layers: int = 8
    n_experts: int = 8
    expert_hidden: int = 256
    top_k: int = 2
    k1: int = 2
    k2: int = 2
    mode: str = "B"  # base/smelt/local_base/local_base_k2/A/B/B_early/dense
                      # （ngram 不是 Config 模式：字节级 n-gram 统计基线走 --statistical-baseline）
    dense_fnn_hidden: Optional[int] = None

    # 训练相关
    balance_coef: float = 0.01
    residual_scale: float = 1.0
    residual_scaling: str = "paper"  # "paper" | "global"
    document_masks: bool = False
    document_separator: Optional[List[int]] = None
    init_scheme: str = "module_order"  # "module_order" | "name_hash"
                                      # 注：Config 数据类的默认是 module_order；
                                      # 命令行 --init-scheme 的默认是 name_hash
                                      # （按种子派生独立随机流，配对对比不混入
                                      # 初始化差异），详见 docs/config_defaults.md

    # 验证
    def validate(self) -> None: ...

    # 衍生属性
    @property
    def effective_n_kv_heads(self) -> int: ...
    @property
    def loop_count(self) -> int: ...
    @property
    def loop_residual_scale(self) -> float: ...
    @property
    def effective_dense_fnn_hidden(self) -> int: ...
    @property
    def middle_start(self) -> int: ...
    @property
    def middle_end(self) -> int: ...
```

### 成本模型

```python
def mode_cost_profile(cfg: Config) -> Dict[str, object]:
    """返回每 token 的执行次数与解析 FLOPs。"""
    # 返回字段：
    # - attention_executions_per_token
    # - moe_passes_per_token
    # - router_calls_per_token
    # - expert_assignments_per_token
    # - analytic_flops_per_token
    # - analytic_flops_breakdown
    # - kv_cache_bytes_per_token
    # - kv_cache_physical_layers
    ...

def budget_match_report(
    cfg: Config,
    baseline_mode: str,
    tolerance: float
) -> Dict[str, object]:
    """预算匹配报告，含 k1/k2 网格搜索建议。"""
    ...
```

### 论文复现预设

```python
def paper_preset(scale: str, sparsity: object, arch: str = "smelt") -> Dict:
    """构造论文附录 A 单元的可运行配置。"""
    # 返回：config, derived, measured, targets, cell
    ...

def paper_fidelity_report(cfg: Config, protocol: Optional[Dict] = None) -> Dict:
    """对照 arXiv:2609.01343v1 审计复现保真度。"""
    # 返回：architecture_faithful, protocol_faithful, is_full_reproduction,
    #       numerical_reproduction, budget_audit, undisclosed, interpretation
    ...
```

## 随机种子与确定性

```python
def set_seed(seed: int, *, strict_determinism: bool = False) -> None:
    """固定 Python/NumPy/PyTorch/CUDA/XPU/MPS 种子。"""
    ...

def configure_cuda_precision(allow_tf32: bool = False) -> None:
    """配置 CUDA fp32 矩阵乘精度。"""
    ...

def configure_cpu_threads(num_threads: Optional[int]) -> None:
    """固定 PyTorch CPU 线程数。"""
    ...
```

## 预注册

```python
def load_preregistration(path: object) -> Tuple[Dict, str]:
    """读取并校验预注册 JSON，返回 (payload, file_sha256)。"""
    ...

def preregistration_apply(args, payload, **context) -> Tuple[List[str], Optional[str]]:
    """把预注册落到命令行参数，返回 (applied_fields, error)。"""
    ...

def preregistration_frozen_commit_status(frozen_commit: str) -> Optional[bool]:
    """检查冻结 commit 状态。"""
    ...
```

## 环境快照

```python
def source_tree_fingerprint() -> Dict:
    """运行时代码指纹。"""
    ...

def write_run_environment_end_record(out_dir, run_metadata, original_snapshot) -> Dict:
    """写入运行结束环境快照。"""
    ...
```

## 数据审计

```python
def audit_data_splits(dataset, include_test: bool = False) -> Dict:
    """数据分布审计。"""
    ...

def enforce_data_leakage_gate(audit, split) -> bool:
    """数据泄露门控。"""
    ...

def enforce_distribution_shift_gate(audit, max_byte_js, max_bigram_js, max_conditional_js, context) -> bool:
    """分布偏移门控。"""
    ...
```

## 复现包

```python
def export_reproducibility_package(run_dirs, out_dir, *, format: str = "zip") -> Path:
    """导出复现性归档包。"""
    ...

def list_package_contents(archive_path: str) -> list:
    """列出归档内容。"""
    ...
```

## 统计分析

以下检验例程在 `exp/part_025_statistics.py` / `exp/part_026_equivalence.py` /
`exp/part_023_factorial_helpers.py` 中实现（exec 组合进 `exp` 命名空间），
是 `--compare` 报告背后实际调用的口径；带下划线前缀的为内部实现，
不作为稳定公开 API。

```python
def paired_t_test(differences: List[float]) -> Tuple[float, float]:
    """配对 t 检验，返回 (t_stat, p_value)。"""
    ...

def _welch_t_test(x: List[float], y: List[float]) -> Dict[str, object]:
    """Welch t 检验（两独立样本，不要求方差相等）。"""
    ...

def _paired_sign_flip_test(differences: List[float]) -> Dict[str, object]:
    """配对符号翻转（randomization）检验；n<=12 精确枚举，更大样本
    固定种子 Monte Carlo，p 值取 (count+1)/(R+1) 保守估计。"""
    ...

def _tost_test(
    effect: float,
    se: float,
    df: float,
    margin: float,
    alpha: float = 0.05,
) -> Dict[str, object]:
    """等价性检验（TOST）：p_tost = max(p_upper, p_lower)。"""
    ...

def _holm_bonferroni(p_values: List[Optional[float]]) -> List[Optional[float]]:
    """Holm step-down 校正（控制 FWER）；None（种子不足等）不参与计数。"""
    ...
```

## 结果分析扩展包 (`exp.analysis`)

`exp/analysis/` 是 exec 组合命名空间之外的**独立可导入**包，受 ruff/mypy
静态检查；`--compare` 的可选分析扩展与新的分析能力都放在这里。
全部公共入口从包顶层导出（`from exp.analysis import run_meta_analysis`）。

只读扩展（复用 `--compare` 已算出的证据，不重算主判定）：

```python
def run_meta_analysis(contrasts) -> Dict[str, object]:
    """跨对比随机效应元分析（DL headline + REML 敏感性并列，τ²/I²/预测区间）。"""
    ...

def run_sequential_analysis(
    contrasts, *, n_looks=None, alpha=0.05, shape="obrien_fleming"
) -> Dict[str, object]:
    """重复查看结果后的 α 花费校正（精确群体序贯边界，FWER 恰好 = alpha）。"""
    ...

def run_negative_controls(
    rows, contrasts, *, metric, n_permutations=1000, seed=20261129
) -> Dict[str, object]:
    """标签置换零分布 + 种子区组受限置换 + 参数/置换检验一致性核对。"""
    ...

def run_multiverse_analysis(
    contrasts, *, metric, higher_is_better, trim=0.2, n_bootstrap=2000
) -> Dict[str, object]:
    """多重宇宙分析（specification curve），量化残余分析者自由度。"""
    ...

def run_curve_phenotype_analysis(
    rows, *, metric="val_loss", grid_points=64, cut_fraction=0.5, band_fraction=0.1
) -> Dict[str, object]:
    """收敛表型聚类（DTW + 平均连接层次聚类，逐曲线 z 归一化）。"""
    ...

def run_effect_size_calibration(
    contrasts, *, historical_reports=(), metric=None
) -> Dict[str, object]:
    """Cohen 通用阈值与本领域效应分布的并排校准。"""
    ...

def run_type_sm_analysis(
    contrasts, *, metric, alpha=0.05, relative_effect=None,
    hypothesis_alignment=None
) -> Dict[str, object]:
    """Type S（符号）/ Type M（量级）错误分析（Gelman & Carlin 2014）。"""
    ...
```

方法学子模块（2026-12 方法学升级新增，均无随机数、逐位可复现）：

```python
from exp.analysis.sequential import (
    exact_shape_boundaries, alpha_spending_boundaries, crossing_probability,
)
"""精确群体序贯边界：Armitage–McPherson–Rowe 递归数值积分 +
Lan–DeMets α 花费（OBF/Pocock），支持任意严格递增、末次为 1 的
信息分数；Pocock 等分设计复现教科书值（K=5 → 2.413）。"""

from exp.analysis.reml_meta import meta_analyze_reml, reml_tau_squared
"""REML 随机效应元分析：迭代最大化约束似然估计 τ²（得分二分求解）；
等方差（平衡）设计下与 DL 解析相等，小 k 时通常更保守。"""

from exp.analysis.restricted_permutation import paired_sign_flip_null
"""种子区组内受限置换零分布（配对符号翻转）：n ≤ 16 精确枚举
2^n 个翻转模式，n > 16 种子化蒙特卡洛；修复全局标签置换在随机化
区组设计下的可交换性违反。"""
```

配套入口与渲染：

```python
def analysis_plan_coverage(
    analysis, *, preregistration_coverage=None, enabled_extensions=None
) -> Dict[str, object]:
    """审计本轮分析实际生效的方法学保障，给出结论强度分级。"""
    ...

def apply_blind_analysis(rows, mapping_path) -> List[Dict[str, object]]:
    """按盲分析映射匿名化对比行（映射外的运行直接拒绝）。"""
    ...

def unblind_and_record(mapping_path, *, analyst=None, conclusion=None) -> Dict[str, object]:
    """解盲并追加解盲记录（只追加，不改写作配关系）。"""
    ...

def compute_sequential_boundaries(
    n_looks, *, alpha=0.05, shape="obrien_fleming"
) -> List[Dict[str, object]]:
    """n_looks 次查看的群体序贯边界（供外部复用）。"""
    ...

def compute_type_sm_error(design_effect, se, *, alpha=0.05) -> Dict[str, object]:
    """单个设计状态的 Type S/M 闭式计算（供外部复用）。"""
    ...

# 每个扩展都有对应的终端渲染函数，返回可打印的多行文本：
# format_coverage_summary / format_meta_summary / format_sequential_summary /
# format_negative_controls_summary / format_multiverse_summary /
# format_curve_phenotype_summary / format_effect_calibration_summary /
# format_type_sm_summary

# 选项校验：validate_multiverse_options / validate_curve_phenotype_options
# Schema 常量：ANALYSIS_COVERAGE_SCHEMA / MULTIVERSE_SCHEMA /
# SEQUENTIAL_SCHEMA / NEGATIVE_CONTROLS_SCHEMA / CURVE_PHENOTYPE_SCHEMA /
# EFFECT_CALIBRATION_SCHEMA / TYPE_SM_SCHEMA
```

## 实验运行入口

```bash
# 主入口
python experiment.py [OPTIONS]

# 自测（逐位复现检查）
python experiment.py --self-test

# 预注册驱动
python experiment.py --preregistration prereg.json --seed 42

# 论文复现
python experiment.py --paper-cell 200M:95 --paper-protocol --paper-arch smelt

# 环境核对
python experiment.py --check-environment runs/xxx --check-environment-strict

# 复现对比
python experiment.py --compare runs/a runs/b --compare-report analysis.json

# 导出复现包
python experiment.py --export-repro-package runs/a runs/b
```

详见 `python experiment.py --help`。
