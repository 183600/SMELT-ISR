# Code Review 2026-11-29 07:00 — Automated Agent Review

## Summary

Found and fixed **1 remaining instance** of a `model.train()` call that undid
a preceding `model.eval()` in the test suite. This was missed by the previous
fix in commit 9b568b3 which addressed a similar issue in a different test class.

## Bug Fixed: model.eval() undone by model.train() in tests (residual)

### Affected File
- `tests/test_paper.py` (line 666) — Document isolation test

### Root Cause
```python
model = experiment.LanguageModel(cfg).eval()
model.train()  # ← erroneous: undoes eval mode
```
The model was set to eval mode on creation, then immediately switched back to
training mode. While the SMELT-ISR model architecture does not use dropout
(all Blocks have no dropout layers), this was misleading code that violated
the principle of explicit model state management in test contexts.

### Fix Applied
Removed the erroneous `model.train()` call. The model now stays in eval mode
throughout the test, which is the correct state for inference-style assertions.

### Previous Fix Verification
Commit 9b568b3 successfully fixed the same pattern in GqaTests (line 537-538)
but missed this instance in a different test class.

## Additional Checks Performed

- Syntax validation (py_compile): No errors in any exp/ or tests/ files
- model.eval()/model.train() patterns: All other instances are correct
  - `exp/part_019_diagnostics.py`: eval→train transitions are intentional
    (measuring inference latency then training step latency separately)
  - `exp/part_017_bad_cases.py`: Previously fixed (comment on line 846)
- Statistical methods (Welch t-test, Cohen's d, Hedges' g): Correctly
  implemented with proper numerical edge-case handling (overflow, underflow,
  zero variance, Welch-Satterthwaite df)
- Bootstrap CI methods: Correctly implemented with cluster-level resampling
- Data contamination checks: Comprehensive split isolation auditing in place

## Conclusion

No other bugs or research methodology issues found. The codebase is
well-maintained with extensive defensive programming.
