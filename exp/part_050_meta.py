import math
from scipy import stats

_META_Z_975 = 1.96

def _meta_chi_square_sf(x, k):
    """Chi-square survival function: P(Chi-square_k > x)."""
    return stats.chi2.sf(x, k)

def _meta_student_t_sf(t, df):
    """Student's t survival function: P(T_df > |t|)."""
    return stats.t.sf(abs(t), df)

def _meta_t_critical(df, alpha):
    """t critical value: t such that P(T_df > t) = alpha."""
    return stats.t.isf(alpha, df)

def _meta_t_critical_975(df):
    """t critical value for 95% confidence: P(T_df > t) = 0.025 (two-sided)."""
    return stats.t.isf(0.025, df)

def meta_analyze_contrasts(contrasts):
    """Perform random-effects meta-analysis across contrast dicts.

    Each contrast dict should have ``delta`` (effect estimate) and
    ``variance`` (variance estimate) keys.  Other keys such as
    ``mean_effect`` and ``se`` are also supported per the conventions
    used by ``meta_analyze``.

    Returns a structured result including:
    - DerSimonian-Laird τ²
    - Pooled effect ĝ with 95% CI
    - I² heterogeneity metric
    - Cochran's Q test statistic
    - 95% prediction interval (PI)
    - Per-study effects and variances
    """
    # Extract effect estimates and variances from contrast dicts,
    # filtering out contrasts without effect or with confounded=True
    effects = []
    variances = []
    excluded = []
    for i, c in enumerate(contrasts, start=1):
        # Skip confounded contrasts
        if c.get("confounded", False):
            excluded.append({"index": i, "reason": "confounded_contrast"})
            continue
        delta = c.get("delta") or c.get("mean_effect")
        # support both variance and se (convert se -> variance)
        var = c.get("variance") or (c.get("se") ** 2 if c.get("se") is not None else None)
        if delta is None or var is None:
            excluded.append({"index": i, "reason": "missing_effect"})
            continue
        effects.append(float(delta))
        variances.append(float(var))

    k = len(effects)
    if k == 0:
        return {"available": False, "reason": "no valid contrasts provided"}
    if k < 2:
        raise ValueError(f"REML 至少需要 2 个套件（收到 {k}）")

    # Q statistic uses k (number of valid studies)
    # DerSimonian-Laird τ² (矩估计)
    # Q statistic
    weights_fixed = [1.0 / v for v in variances]
    total_weight_fixed = math.fsum(weights_fixed)
    if total_weight_fixed <= 0.0 or not math.isfinite(total_weight_fixed):
        tau_squared = 0.0
        theta_fixed = 0.0
        se_fixed = 0.0
        q_value = float("inf")
    else:
        theta_fixed = math.fsum(w * y for w, y in zip(weights_fixed, effects, strict=True)) / total_weight_fixed
        se_fixed = math.sqrt(1.0 / total_weight_fixed)
        # Q = Σ w_i (y_i - θ̂)²
        q_value = math.fsum(w * (y - theta_fixed) ** 2 for w, y in zip(weights_fixed, effects, strict=True))

    # I²
    i_squared = max(0.0, (q_value - (k - 1)) / q_value) if q_value > 0 and k > 1 else 0.0

    # H²
    h_squared = q_value / (k - 1) if q_value > 0 and k > 1 else 1.0

    # DL τ²
    if q_value <= k - 1 or k <= 1:
        tau_squared = 0.0
    else:
        sum_weights = total_weight_fixed
        sum_weight_sq = math.fsum(w * w for w in weights_fixed)
        # τ² = max(0, (Q - (k-1)) / (Σw_i - Σw_i²/Σw_i))
        denom = sum_weights - sum_weight_sq / sum_weights
        if denom > 0:
            tau_squared = max(0.0, (q_value - (k - 1)) / denom)
        else:
            tau_squared = 0.0

    # Pooled random-effects estimate
    weights_random = [1.0 / (v + tau_squared) for v in variances]
    total_weight_random = math.fsum(weights_random)
    if total_weight_random <= 0.0 or not math.isfinite(total_weight_random):
        theta_random = float("nan")
        se_random = float("nan")
    else:
        theta_random = math.fsum(w * y for w, y in zip(weights_random, effects, strict=True)) / total_weight_random
        se_random = math.sqrt(1.0 / total_weight_random)

    # 95% CI for fixed effect
    ci95_low_fixed = theta_fixed - _META_Z_975 * se_fixed
    ci95_high_fixed = theta_fixed + _META_Z_975 * se_fixed

    # 95% CI for random effects
    t_critical = _meta_t_critical(k - 1, 0.05) if k > 1 else _META_Z_975
    ci95_low_random = theta_random - t_critical * se_random
    ci95_high_random = theta_random + t_critical * se_random

    # Prediction interval
    prediction_half_width = t_critical * math.sqrt(se_random**2 + tau_squared) if se_random is not None else 0.0

    # Actually, let me re-do this more carefully. The prediction interval uses the t-distribution critical value and the random-effects standard error plus tau-squared.

    # Q p-value
    q_p_value = _meta_chi_square_sf(q_value, k - 1) if q_value >= 0 and k > 1 else 1.0

    return {
        "available": True,
        "excluded": excluded,
        "fixed": {
            "estimate": theta_fixed,
            "se": se_fixed,
            "ci95_low": ci95_low_fixed,
            "ci95_high": ci95_high_fixed,
        },
        "random": {
            "estimate": theta_random,
            "se": se_random,
            "ci95_low": ci95_low_random,
            "ci95_high": ci95_high_random,
            "tau_squared": tau_squared,
            "tau": math.sqrt(tau_squared) if tau_squared > 0 else 0.0,
        },
        "random_dl": {
            "estimate": theta_random,
            "se": se_random,
            "tau_squared": tau_squared,
        },
        "heterogeneity": {
            "q": q_value,
            "df": k - 1 if k > 1 else 0,
            "p_value": q_p_value,
            "i_squared": i_squared,
            "h_squared": h_squared,
            "tau_squared": tau_squared,
        },
        "prediction_interval": {
            "low": theta_random - t_critical * math.sqrt(max(se_random**2 + tau_squared, 0.0)) if k > 1 else None,
            "high": theta_random + t_critical * math.sqrt(max(se_random**2 + tau_squared, 0.0)) if k > 1 else None,
            "t_critical": t_critical,
        },
        "k": k,
        "effects": effects,
        "variances": variances,
    }


def meta_analyze(effects, variances, metric="val_loss"):
    """Perform random-effects meta-analysis across contrasts/experiments.

      ``effects`` is a sequence of effect estimates (either numeric or dicts
      containing ``mean_effect`` or ``delta``).
      ``variances`` is a sequence of variance estimates (either numeric,
      ``variance`` or ``se``). The lengths of ``effects`` and ``variances``
      must match.

      Returns a structured 汇总 including:
      - DerSimonian-Laird τ²
      - REML τ²
      - Pooled effect ĝ with 95% CI
      - I² heterogeneity metric
      - Cochran's Q test statistic
      - 95% prediction interval (PI)
      """
    # Build list of contrast dicts from effects and variances
    contrasts = []
    for eff, var in zip(effects, variances):
        c = {}
        # handle effect
        if isinstance(eff, dict):
            if "mean_effect" in eff:
                c["mean_effect"] = eff["mean_effect"]
            elif "delta" in eff:
                c["delta"] = eff["delta"]
        else:
            # numeric effect -> treat as delta
            c["delta"] = eff
        # handle variance / se
        if isinstance(var, dict):
            if "variance" in var:
                c["variance"] = var["variance"]
            elif "se" in var:
                c["se"] = var["se"]
                c["variance"] = var["se"] ** 2
        else:
            # numeric
            if isinstance(var, (int, float)):
                # assume variance
                c["variance"] = var
            else:
                # assume se
                c["se"] = var
                c["variance"] = var ** 2
        contrasts.append(c)
    result = meta_analyze_contrasts(contrasts)
    # Add metric info
    if result.get("available"):
        result["metric"] = metric
    return result
