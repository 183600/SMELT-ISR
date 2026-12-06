# Code Review 2026-11-29 13:00 — Automated Agent Review

## Summary

Comprehensive independent code review of SMELT-ISR repository.
Examined core modules: exp/part_003_model.py (~1000 lines),
exp/part_011_metrics.py (~800 lines), exp/part_012_group_bootstrap.py,
exp/part_010_data_gates.py (~500 lines), and the data pipeline
(parts 004-010). No new bugs or research methodology issues found.

## Scope

- **Model** (exp/part_003_model.py): SparseMoE with token-level top-k
  routing, batched expert computation via bmm, weight stack caching
  with version/generation invalidation, capacity-based dispatch with
  overflow fallback
- **Metrics** (exp/part_011_metrics.py): Data audit, group cluster
  comparison, distribution shift detection (JS divergence), evaluation
  fold audit
- **Bootstrap** (exp/part_012_group_bootstrap.py): Document-level
  paired bootstrap CI with cluster resampling and sign tests
- **Data gates** (exp/part_010_data_gates.py): Comprehensive data
  audit with split isolation, contamination detection, byte bigram
  analysis, temporal boundary shift audit
- **Data methodology** (exp/part_061_data_methodology.py): New module
  with data processing methodology improvements

## Checks Performed

1. **Syntax validation**: All Python files pass py_compile without errors.
2. **MoE dispatch**: Correct sort-based token-to-expert assignment with
   capacity-bounded batched expert computation, overflow fallback with
   per-expert sequential processing, scratch row zeroing to prevent
   double gradient accumulation.
3. **Weight caching**: Version-keyed and generation-based invalidation,
   proper _apply override, autocast dtype handling.
4. **Statistical methods**: Correct bootstrap CI implementation with
   proper weighted mean computation, sign test, group cluster comparison.
5. **Data audit** (part_010): Comprehensive contamination detection:
   - JS distance for distribution shift (byte + bigram + conditional)
   - Window signature scanning with leakage scan coverage reporting
   - Group content duplicate audit
   - Content-defined chunk fingerprinting for near-duplicate detection
   - Temporal boundary shift audit
   - Label coverage analysis (unseen byte classes in eval splits)
6. **Group cluster comparison**: Correct bootstrap with document-level
   resampling, proper token-weighted aggregation.
7. **TransformerBlock**: Correct two-stage MoE with local_base and
   delayed merge variants.
8. **Data methodology** (part_061): Well-structured documentation of
   data processing improvements with proper test coverage.

## Previous Fix Verification

All previously identified and fixed issues verified correct:
- Commit c2f495a: Fixed test import failure (tests/__init__.py + sys.path)
- Commit c78ed5e: Added missing imports to layer/model/data modules
- Commits d0f8c56/9b568b3/6e7fb97: Fixed model.train() after model.eval()
- All fixes verified correct in the current codebase.

## Conclusion

The codebase is exceptionally well-maintained with a modular part-based
experiment structure, comprehensive data auditing (including the new
data methodology module), and rigorous statistical methods. No bugs or
methodology issues identified in this review.
