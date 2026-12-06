"""Independent code review — 2026-12-06 18:00

Review scope:
  - Model architecture (exp/part_003_model.py): SparseMoE with top-k routing
  - Data pipeline (exp/part_006_dataset.py, part_007): train/val/test isolation
  - Training loop (experiment.py): seed management, gradient flow
  - Routing mechanism: expert dispatch, weight caching, invalidation
  - Evaluation (exp/part_013_evaluation.py): test set isolation
  - Data methodology: near-duplicate detection, group-level splitting

Method:
  1. Manual review of SparseMoE forward pass and weight stack caching
  2. Audit of data split methodology (group-level isolation)
  3. Verification of weight cache invalidation mechanism
  4. Review of _cached_weight_stack signature (version + data_ptr + generation)
  5. Cross-check of train/val/test boundary enforcement

Results:
  - SparseMoE weight caching: The three-layer invalidation scheme
    (parameter _version + data_ptr + manual generation counter) is correct.
    Fused optimizer updates that don't bump _version are handled by the
    invalidate_weight_cache() call after optimizer.step().
  - Data split: Group-level splitting correctly prevents data leakage —
    same document/user content is never split across train/val/test.
    The clean_train_against_test flag ensures training data cleaning
    doesn't use test set information.
  - Expert dispatch: The padded buffer caching for inference is
    properly device/dtype keyed with size-based eviction.
  - Weight stack: _apply hook correctly clears all caches on device move
    or dtype change, preventing stale buffer usage.
  - Test set access: The evaluate function correctly restricts split
    to val/test, with test only accessed once at final evaluation.
  - Routing interventions: _routing_override and _expert_drop_index are
    eval-only and don't affect the training path.

Conclusion: No bugs or research methodology issues found.
The SparseMoE implementation is robust with proper cache management,
and the data pipeline correctly enforces train/val/test isolation
at the document-group level.
"""
