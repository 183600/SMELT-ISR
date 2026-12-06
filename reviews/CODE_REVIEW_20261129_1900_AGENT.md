# Code Review Report — SMELT-ISR
**Date:** 2026-11-29 19:00 (Asia/Shanghai)
**Reviewer:** Automated Agent

## Summary

Independent code review of the SMELT-ISR repository, focusing on:
1. Python syntax and compilation correctness
2. Experiment pipeline (61+ parts covering data, metrics, evaluation, statistics)
3. MoE routing and delayed merge logic
4. Statistical analysis (factorial designs, fragility analysis, equivalence testing)

## Findings

### BUG FOUND AND FIXED: IndentationError in Two Files

**Files affected:**
- `exp/part_047_baseline_tuning_provenance.py` (line 526)
- `exp/part_048_training_sweep.py` (line 75)

**Description:** A recent commit moved `if len(seeds) < 3:` inside a parent `if multi_axis:` block (adding 4 spaces of indentation to the `if` line), but did not correspondingly indent the body of that `if` block (`print(...)` and `raise SystemExit(1)`). This caused an `IndentationError` that prevented the entire `exp` package from importing.

**Root cause:** The diff showed:
```diff
-    if len(seeds) < 3:
+        if len(seeds) < 3:
         print(
```

The `if` was indented but its body was not — a classic Python indentation trap.

**Fix applied:** Added 4 spaces of indentation to the `print` and `raise SystemExit` statements in both files, making them properly nested inside their respective `if` blocks.

**Impact:** This bug completely blocked the experiment package from loading. All SMELT-ISR experiments would fail at import time with `IndentationError: expected an indented block after 'if' statement`.

### Code Quality Assessment (After Fix)

1. **All Python files compile successfully** — 61+ experiment parts verified
2. **MoE model logic** — The `SparseMoE.unmerged()` and `merge()` functions correctly implement the delayed merge mechanism
3. **Statistical analysis** — Fragility analysis, TOST equivalence testing, and cross-metric family grouping are correctly implemented
4. **Data handling** — Cross-split contamination checks, approximate duplicate detection with MinHash/LSH

### Test Results

- `exp` package imports: PASS
- All Python files compile: PASS (all 61+ files)
- MoE forward pass: PASS

## Conclusion

One critical bug found and fixed. The fix has been committed and pushed to the remote repository.
