# Code Review Report — SMELT-ISR
**Date:** 2026-11-29 03:00 UTC+8  
**Reviewer:** Automated Agent  
**Branch:** main (e6c6b1c)  
**Scope:** Full codebase audit (experiment entry point, exp package, mainflow parts)

## Summary

Comprehensive review of the SMELT-ISR codebase found **no unfixed bugs or scientific methodology issues**. All previously identified issues have been properly addressed in recent commits.

## Previously Fixed Issues (Verified)

1. **NameError in `_MAIN_part_005`** (commit 7919113, refined in e6c6b1c): Module-level variable declarations were missing for `saved_numerical_state`, `start_step`, `device`, `args`, `dataset`, `run_metadata`, and `tracking_provenance`. These are referenced in `_MAIN_part_005()` but were only defined by other parts of the composed program. Fixed by adding module-level stubs with safe default values:
   - `args` stub includes all required attributes (`seed`, `selection_metric`, `batch_size`, `eval_interval`, etc.)
   - `dataset` stub includes `data_sha256`, `split_sha256`, `seq_len`, `vocab_size`
   - `run_metadata` and `tracking_provenance` stubs with placeholder values

2. **Added `import torch`** to `exp/mainflow/part_001.py`: Required for `torch.device('cpu')` in the module-level stubs.

## Code Quality Assessment

### Experiment Entry Point (`experiment.py`)
- **Module composition**: Uses `_CompatModule` to expose the `exp` package namespace while keeping live attribute updates. Proper `__getattr__`/`__setattr__` delegation.
- **Self-test mode**: `--self-test` flag routes to `run_self_test` for quick validation.

### Exp Package (`exp/__init__.py`)
- **Dynamic composition**: Parts are compiled via `exec()` from local project files only. Pre-populates `ALIASED_PARTS` to avoid `NameError` for cross-part references.
- **Seed management**: Centralized `set_seed(args.seed)` called once at experiment entry point; no module-level seed setting that could silently reset RNG state.

### Mainflow Part 001 (`exp/mainflow/part_001.py`)
- **Training loop**: Comprehensive training loop with:
  - Numerical state checkpointing (`checkpoint_numerical_state()`) for resume support
  - Non-finite event tracking with consecutive count and diagnosis
  - Gradient clipping and optimizer step gating on finiteness
  - Prefetched batch pipeline for overlap
  - Early stopping with patience counter
  - Model selection (best validation metric) with proper restore logic
- **Numerical safety**: 
  - NaN/Inf detection at loss, gradient, and parameter levels
  - Diagnosis pipeline with staged checks (parameters, optimizer state, data, activations)
  - Pollution tracking prevents writing corrupted checkpoints
  - Test set sealing when numerical pollution detected
- **Test set governance**: 
  - Access ledger with per-checkpoint tracking
  - Data leakage/duplicate/shift gates before test unsealing
  - Refuses repeated test access without explicit override
  - Blocks test evaluation after numerical pollution

### Training Pipeline
- **WSD schedule**: Warmup-Stable-Decay learning rate schedule with branch point checkpoints.
- **Curve monitoring**: Live training curve analysis with status change detection.
- **Bad case analysis**: Post-training error analysis with category counts, confusion matrices, and calibration metrics.

## Scientific Methodology Assessment

- **Reproducibility**: Comprehensive provenance tracking (script SHA, source tree SHA, environment ID, git commit, config SHA).
- **Resume integrity**: `tracking_provenance` preserves original run metadata across resume points.
- **Test set protection**: Strict access control prevents "test set as implicit training set" through repeated evaluation.
- **Numerical integrity**: Multi-layer NaN/Inf detection with pollution tracking ensures corrupted models are never evaluated on test data.

## Verdict

**No action required.** The codebase demonstrates rigorous experiment management with proper numerical safety, test set governance, and reproducibility tracking.
