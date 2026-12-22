_META_Z_975 = 1.96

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