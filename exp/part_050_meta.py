from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple


# ============================================================
# Meta-analysis: random-effects model (DerSimonian-Laird / REML)
# ============================================================

def _der_simonian_laird(within_var: np.ndarray, effect_est: np.ndarray, k: int) -> float:
    """DerSimonian-Laird estimator of between-study variance τ²."""
    if k <= 1:
        return 0.0
    w = 1.0 / (within_var + 1e-12)
    sum_w = np.sum(w)
    theta_hat = np.sum(w * effect_est) / sum_w if sum_w > 0 else 0.0
    Q = np.sum(w * (effect_est - theta_hat) ** 2)
    C = sum_w - np.sum(w ** 2) / sum_w if sum_w > 0 else 0.0
    tau_sq = max(0.0, (Q - (k - 1)) / C) if C > 0 else 0.0
    return float(tau_sq)


def _reml_estimate(grid_tau2: float, within_var: np.ndarray, effect_est: np.ndarray) -> float:
    """REML estimate of τ² on a 1-d grid."""
    best_tau = 0.0
    best_obj = float("inf")
    for tau2 in grid_tau2:
        v_tau = within_var + tau2
        wt = 1.0 / np.maximum(v_tau, 1e-12)
        sum_wt = np.sum(wt)
        if sum_wt == 0:
            continue
        theta_tilde = np.sum(wt * effect_est) / sum_wt
        Q_tau = np.sum(wt * (effect_est - theta_tilde) ** 2)
        obj = Q_tau + np.sum(np.log(np.maximum(v_tau, 1e-12)))
        if obj < best_obj:
            best_obj = obj
            best_tau = tau2
    return best_tau


def meta_analyze_contrasts(contrasts: List[Dict[str, object]]) -> Dict[str, object]:
    """Perform random-effects meta-analysis across contrasts/experiments.

    Each contrast dict should contain:
    - ``mean_effect``: point estimate (e.g., Cohen's d, Hedges' g, or mean diff)
    - ``variance``: within-study variance (SE²)

    Returns a structured 汇总 including:
    - DerSimonian-Laird τ²
    - REML τ²
    - Pooled effect ĝ with 95% CI
    - I² heterogeneity metric
    - Cochran's Q test statistic
    - 95% prediction interval (PI)
    """
    k = len(contrasts)
    if k == 0:
        return {
            "available": False,
            "reason": "no_contrasts",
            "tau_sq_dl": 0.0,
            "tau_sq_reml": 0.0,
            "tau_sq": 0.0,
            "pooled_effect": 0.0,
            "se_pooled": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "i2": 0.0,
            "cochran_q": 0.0,
            "prediction_interval": [0.0, 0.0],
        }

    if k < 2:
        raise ValueError("meta-analysis requires at least 2 studies")

    # Extract effect estimates and variances
    # Support both "mean_effect"/"variance" and "delta"/"se" field names
    effects = np.array([
        c.get("mean_effect", c.get("delta", 0.0)) for c in contrasts
    ])
    variances = np.array([
        c.get("variance", c.get("se", 0.0) ** 2) for c in contrasts
    ])

    within_var = variances.copy()
    k = len(contrasts)

    # DerSimonian-Laird
    tau_sq_dl = _der_simonian_laird(within_var, effects, k)
    # REML (grid search over a modest τ² grid)
    tau_grid = np.linspace(0, 2.0, 41)
    tau_sq_reml = _reml_estimate(tau_grid, within_var, effects)

    # Use the larger of DL and REML for the random-effects model
    tau_sq = max(tau_sq_dl, tau_sq_reml)

    # Random-effects weights: w_i = 1 / (v_i + τ²)
    re_weights = 1.0 / (within_var + tau_sq + 1e-12)
    sum_re_w = np.sum(re_weights)
    pooled_hat = np.sum(re_weights * effects) / sum_re_w if sum_re_w > 0 else 0.0

    # Variance of pooled estimate: Var(ĝ) = 1 / Σ w_i
    var_pooled = 1.0 / sum_re_w if sum_re_w > 0 else float("inf")
    se_pooled = math.sqrt(max(var_pooled, 0.0))

    # 95% CI: ĝ ± 1.96 * SE
    ci_low = pooled_hat - 1.96 * se_pooled
    ci_high = pooled_hat + 1.96 * se_pooled

    # I²: percentage of total variation due to heterogeneity
    w_fe = 1.0 / (within_var + 1e-12)
    sum_w_fe = np.sum(w_fe)
    theta_fe = np.sum(w_fe * effects) / sum_w_fe if sum_w_fe > 0 else 0.0
    Q = np.sum(w_fe * (effects - theta_fe) ** 2)
    df = k - 1
    i2 = max(0.0, (Q - df) / Q * 100.0) if Q > 0 else 0.0

    # 95% prediction interval
    pred_int_low = pooled_hat - 2.0 * math.sqrt(se_pooled ** 2 + max(tau_sq, 0.0))
    pred_int_high = pooled_hat + 2.0 * math.sqrt(se_pooled ** 2 + max(tau_sq, 0.0))

    return {
        "available": True,
        "n_studies": k,
        "tau_sq_dl": float(tau_sq_dl),
        "tau_sq_reml": float(tau_sq_reml),
        "tau_sq": float(tau_sq),
        "pooled_effect": float(pooled_hat),
        "se_pooled": float(se_pooled),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "i2": float(i2),
        "cochran_q": float(Q) if df > 0 else 0.0,
        "prediction_interval": [float(pred_int_low), float(pred_int_high)],
        "effects": effects.tolist(),
        "variances": variances.tolist(),
        "labels": [f"{c.get('baseline', 'unknown')}→{c.get('variant', 'unknown')}" for c in contrasts],
    }


def meta_analyze(
    contrasts: List[Dict[str, object]],
    metric: str = "val_loss",
) -> Dict[str, object]:
    """Perform random-effects meta-analysis across contrasts/experiments.

    Each contrast dict should contain:
    - ``mean_effect``: point estimate (e.g., Cohen's d, Hedges' g, or mean diff)
    - ``variance``: within-study variance (SE²)

    Returns a structured 汇总 including:
    - DerSimonian-Laird τ²
    - REML τ²
    - Pooled effect ĝ with 95% CI
    - I² heterogeneity metric
    - Cochran's Q test statistic
    - 95% prediction interval (PI)
    """
    result = meta_analyze_contrasts(contrasts)
    # Add metric info
    if result.get("available"):
        result["metric"] = metric
    return result


# ============================================================
# Standard normal / t critical values
# ============================================================

def _probit(p: float) -> float:
    """Approximate inverse of standard normal CDF using erf."""
    if p <= 0.0:
        return -6.0
    if p >= 1.0:
        return 6.0
    x = 2.0 * p - 1.0
    if abs(x) < 0.99:
        a0 = 0.3275911
        a1 = 0.254829592
        a2 = -0.284496736
        a3 = 1.421413741
        t = 1.0 / (1.0 + a0 * abs(x))
        erf_inv = t * (a1 + t * (a2 + t * a3))
        if x < 0:
            erf_inv = -erf_inv
        return math.sqrt(2.0) * erf_inv
    else:
        sign = -1.0 if x < 0 else 1.0
        y = math.log(1.0 - abs(x) * 0.5)
        return sign * math.sqrt(-2.0 * y)


_META_Z_975 = 1.96  # Φ^{-1}(0.975)


def _meta_chi_square_sf(q_value: float, df: float) -> float:
    """Chi-square survival function approximation."""
    if df <= 0 or q_value <= 0:
        return 1.0
    z = (q_value - df) / math.sqrt(max(df, 1e-10) * 2.0)
    p = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return 1.0 - p


def _meta_student_t_sf(t_val: float, df: float) -> float:
    """Student-t survival function approximation."""
    if df <= 0:
        return 1.0
    if df >= 30:
        z = t_val / math.sqrt(df / (df - 2.0)) if df > 2 else abs(t_val)
        return 0.5 * (1.0 - math.erf(-z / math.sqrt(2.0)))
    else:
        p = 0.5 * (1.0 + math.erf(-abs(t_val) / math.sqrt(2.0)))
        return p


_meta_t_critical_975 = float(_probit(0.975))


def _meta_t_critical(df: float, alpha: float = 0.05) -> Optional[float]:
    """Student-t 临界值 t_{1-alpha/2, df}."""
    if df < 2:
        return None
    z = _probit(1.0 - alpha / 2.0)
    return z * math.sqrt(df / (df - 2.0))


# ============================================================
# Exported names
# ============================================================

__all__ = [
    "meta_analyze",
    "meta_analyze_contrasts",
    "_META_Z_975",
    "_meta_chi_square_sf",
    "_meta_student_t_sf",
    "_meta_t_critical_975",
    "_meta_t_critical",
    "_der_simonian_laird",
    "_reml_estimate",
]
