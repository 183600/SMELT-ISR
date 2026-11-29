# Code Review Report — 2026-11-30 04:00 UTC+8

## Scope
Independent code audit of all source files across 4 repositories:
- lega-attention (164 Python files, ~12,762 lines core code)
- cage-attention (89 Python files, ~5,126 lines core code)
- ada-squash (97 Python files, ~4,606 lines core code)
- SMELT-ISR (111 Python files, ~78,330 lines experiment code)

## Methodology
1. **Automated static analysis**: Syntax checking, common bug pattern detection (mutable defaults, float comparisons, division by zero, in-place operations on views, bare excepts, data leakage)
2. **Manual deep review**: Forward pass correctness, numerical stability, gradient flow, attention masking, bootstrap/statistical methodology
3. **Scientific methodology audit**: Multiple comparison corrections, train/test isolation, random seed management, p-value handling

## Findings Summary

### lega-attention
**Status: No critical bugs found.**

- **Float comparisons `== 0.0`**: 8 instances found in `curves.py`, `equivalence.py`, `factorial.py`, `lengtheffect.py`, `ranking.py`, `utils.py`, `pipeline/eval/factorial.py`. All check `scale == 0.0` as a degenerate-data guard before standardization — this is the correct pattern (the scale is computed from the data, not a user-supplied constant; exact zero means all observations are identical, which is a meaningful boundary case, not a floating-point rounding issue).
- **Division by `(len-1)`**: 1 instance in `heterogeneity.py:169`. Properly guarded by `if len(values) < 2: return None` at line 165.
- **`.item()` in loop**: 1 instance in `train.py:974`. Performance concern only; the loop runs once per layer (typically 8-12 iterations), not per token.
- **Scientific methodology**: Extensive Holm-Bonferroni, Benjamini-Hochberg, and Benjamini-Yekutieli corrections implemented. Pre-registered decision rules properly separate directional from equivalence claims. TOST, SESOI, and MDE all implemented.
- **Attention implementation**: Forward pass correctly handles all 25+ attention variants. Null attention uses analytic merge (mathematically equivalent to concatenated softmax). KV cache invalidation uses 5-component key (parameter identity, version, data_ptr, device, dtype). Gradient checkpointing properly preserves RNG state.

### cage-attention
**Status: No critical bugs found.**

- **`.item()` in list comprehensions**: 6 instances in `_train_eval.py:714-730`. These are in correlation computation loops over head indices. Performance concern only — each loop runs `n_heads` times (typically 4-8).
- **Division by `(len-1)`**: 7 instances across `_train_recipe.py`, `baselines.py`, `_audits.py`, `_design.py`, `_e1.py`, `_e2.py`, `_training.py`. All properly guarded by `if len(accs) > 1` or equivalent checks.
- **`log(0)` potential**: 1 instance in `_data_audit.py:940` (`surprisal = -reference[field][values].log()`). The reference probabilities use Haldane smoothing (adding 0.5 to each count), guaranteeing all probabilities are strictly positive.
- **Null attention masking**: `_causal_null_mask` correctly sets column 0 (null slot) to 0 and uses standard upper-triangular `-inf` for future positions.
- **Scientific methodology**: Paired bootstrap with BCa correction, sign-flip exact test, jackknife companions, and false-coverage-rate intervals all properly implemented.

### ada-squash
**Status: No critical bugs found.**

- **`masked_fill` with 0.0 in attention**: 1 instance in `attention.py:225`. This is in the logit statistics collection path (`_logit_stats`), not in the attention forward pass. Masked positions are zeroed before computing sum/mean/variance statistics — this is the correct approach for computing statistics only over valid (causal) positions.
- **Random operation without seed**: 1 instance in `calibration.py:213`. This is inside a sensitivity analysis function (`_simulate_paired`) that explicitly accepts a `seed` parameter and uses `random.Random(seed)` for reproducibility.
- **Float comparisons**: 6 instances in `metrics_meta.py`, `metrics_stats.py`, `utils.py`. All are degenerate-data guards checking `std == 0.0` or `scale == 0.0`.
- **Scientific methodology**: Comprehensive decision framework with explicit cost modeling. File-drawer analysis, equivalence testing, and replication intervals all implemented. p-value thresholds properly contextualized with multiple comparison corrections.

### SMELT-ISR
**Status: No critical bugs found.**

- **`log(0)` potential**: 2 instances in `part_013_evaluation.py:830-831`. `uniform_probs = 1/256` (never zero); `unigram_probs` uses Laplace smoothing `(counts + 1) / (total + vocab_size)` (always positive). No log(0) risk.
- **Division by `(len-1)`**: 5 instances in `_helpers.py`, `part_013_evaluation.py`, `part_018_routing.py`, `part_054_negative_controls.py`, `mainflow/part_001.py`. All guarded by `len >= 2` checks.
- **Float comparisons**: 7 instances across `_helpers.py`, `part_011_metrics.py`, `part_023_factorial_helpers.py`, `part_024_window_comparison.py`, `part_027_aggregation.py`, `part_028_contrasts.py`. All are degenerate-data guards.
- **Evaluation isolation**: All evaluation code properly wrapped with `@torch.inference_mode()` and `@torch.no_grad()` decorators.
- **Data pipeline**: Train/val/test splits use temporal isolation (not random shuffle), which is the correct approach for sequential data. Split boundary contamination checks are implemented.

## Overall Assessment
All four repositories represent high-quality scientific codebases with:
- Extensive defensive programming (type validation, boundary checks, NaN/Inf guards)
- Comprehensive test coverage
- Proper statistical methodology (multiple comparison corrections, bootstrap CIs, equivalence testing)
- Careful attention to reproducibility (seed management, hash seed bootstrapping, deterministic evaluation)
- Well-documented design decisions and ablation rationale

**No code modifications are required.** The automated scanner's findings were predominantly false positives arising from:
1. Type annotations in function signatures (`x: int`) being flagged as "shadows builtin"
2. Legitimate degenerate-data guards (`scale == 0.0`) being flagged as float comparison issues
3. Properly guarded division patterns being flagged without context analysis

## Auditor
Automated review pipeline + manual deep inspection of computation-critical paths.
