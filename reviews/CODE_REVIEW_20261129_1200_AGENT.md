# Code Review 2026-11-29 12:00 — Automated Agent Review

## Summary

Comprehensive independent code review of the SMELT-ISR repository.
Examined the model code (exp/part_003_model.py), metrics (exp/part_011_metrics.py),
bootstrap analysis (exp/part_012_group_bootstrap.py), and data pipeline.
No new bugs or research methodology issues found.

## Scope

- **Model** (exp/part_003_model.py): ~1000 lines implementing SparseMoE
  with token-level top-k routing, batched expert computation via bmm,
  weight stack caching, and capacity-based dispatch with overflow fallback.
- **Metrics** (exp/part_011_metrics.py): Data audit, group cluster comparison,
  distribution shift detection, and evaluation fold audit.
- **Bootstrap** (exp/part_012_group_bootstrap.py): Document-level paired
  bootstrap CI with cluster resampling and sign tests.
- **Data pipeline** (parts 004-010): Train/val/test split isolation,
  data cleaning, content auditing.

## Checks Performed

1. **Syntax validation**: All Python files pass py_compile without errors.
2. **MoE dispatch**: Correct implementation:
   - Sort-based token-to-expert assignment
   - Capacity-bounded batched expert computation
   - Overflow fallback with per-expert sequential processing
   - Scratch row zeroing to prevent double gradient accumulation
3. **Weight caching**: Version-keyed and generation-based invalidation,
   proper _apply override, autocast dtype handling.
4. **Statistical methods**: Correct bootstrap CI implementation,
   proper weighted mean computation, sign test, group cluster comparison.
5. **Data audit**: Comprehensive contamination detection including
   distribution shift (JS divergence), duplicate windows, label coverage.
6. **Group cluster comparison**: Correct bootstrap with document-level
   resampling, proper token-weighted aggregation.
7. **TransformerBlock**: Correct two-stage MoE with local_base and
   delayed merge variants.

## Previous Fix Verification

All previously identified and fixed issues verified correct:
- Commit c2f495a: Fixed test import failure (tests/__init__.py + sys.path)
- Commit c78ed5e: Added missing imports to layer/model/data modules
- Commits d0f8c56/9b568b3/6e7fb97: Fixed model.train() after model.eval()
- All fixes verified correct in the current codebase.

## Conclusion

The codebase is well-maintained with a modular part-based experiment
structure, comprehensive data auditing, and rigorous statistical methods.
No bugs or methodology issues identified in this review.
