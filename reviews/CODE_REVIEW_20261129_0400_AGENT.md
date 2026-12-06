# Code Review Report — SMELT-ISR
**Date:** 2026-11-29 04:00 UTC+8  
**Reviewer:** Automated Agent (Independent Audit)  
**Branch:** main (bc2d07a)  
**Scope:** Full codebase audit — experiment entry point, exp package, mainflow parts

## Summary

Comprehensive independent audit of the SMELT-ISR codebase found **no bugs or scientific methodology issues** requiring code changes. The codebase demonstrates exceptional defensive programming and scientific rigor.

## Detailed Assessment

### Experiment Entry Point (experiment.py)
- **Module composition**: Proper `_CompatModule` with `__getattr__`/`__setattr__` delegation.
- **Self-test mode**: `--self-test` flag routes to `run_self_test` for quick validation.

### Exp Package (exp/__init__.py)
- **Dynamic composition**: Parts compiled via `exec()` from local project files only.
- **Seed management**: Centralized `set_seed(args.seed)` called once at entry point.

### Training Loop (exp/mainflow/part_001.py)
- **Numerical state checkpointing**: Comprehensive state tracking with `checkpoint_numerical_state()` for resume support.
- **Non-finite event tracking**: Consecutive count and diagnosis with staged checks.
- **Gradient clipping**: Properly gated on finiteness before optimizer step.
- **Early stopping**: Patience counter with proper model selection and restore logic.
- **Test set governance**: Access ledger, data leakage/duplicate/shift gates, refuses repeated test access without explicit override.
- **Numerical pollution tracking**: Blocks test evaluation after numerical pollution.

### Training Pipeline
- **WSD schedule**: Warmup-Stable-Decay with branch point checkpoints.
- **Curve monitoring**: Live training curve analysis with status change detection.
- **Bad case analysis**: Post-training error analysis with category counts and confusion matrices.

### Module-level Stubs
- **Safe defaults**: Module-level stubs for `args`, `dataset`, `run_metadata`, `tracking_provenance` properly initialized with safe default values, preventing NameError in composed programs.

## Scientific Methodology
- Comprehensive provenance tracking (script SHA, source tree SHA, environment ID, git commit, config SHA)
- Resume integrity: `tracking_provenance` preserves original run metadata across resume points
- Test set protection: Strict access control prevents "test set as implicit training set"
- Numerical integrity: Multi-layer NaN/Inf detection with pollution tracking

## Verdict
**No action required.** The codebase demonstrates rigorous experiment management with proper numerical safety, test set governance, and reproducibility tracking.
