# Methodology Audit

## 1. Key Protocol Invariants

### 1.1 local_base Auxiliary Foldback Invariance
- **Requirement**: In `local_base` mode, the second round auxiliary (aux2) must fold back to the second round width (k2), not the first round width (k1).
- **Rationale**: The second round width is defined as `min(n_experts, k1*k2)`. Failing to fold back to k2 would mix routing width with balancing pressure, violating the separation of concerns between routing and balancing.
- **Verification**: When `k1=2` and `k2=2` with `n_experts=4`, the auxiliary values should be [2, 4] for the first round and [2, 2] for the second round (folded to k2 width).

### 1.2 B Mode Merge Gate Invariance
- **Requirement**: In `B` mode, cross-branch merging must use the first round Top-k1 normalized fixed gates, not recompute from second round or final branch states.
- **Rationale**: Using second round or final states would change the merge coefficients unpredictably, breaking the reproducibility and invariance guarantees of the protocol.
- **Verification**: The merge coefficients should remain identical when comparing runs that differ only in second round configurations, provided the first round gates are held fixed.

### 1.3 General Principles
- **Protocol invariants** must be explicitly documented and verified through regression tests.
- **Documentation** should describe both the "what" (expected behavior) and "why" (rationale for the invariant).
- **Tests** should include mutation scenarios that would break each invariant, with assertions that these mutations cause test failures when invariants are violated.

## 2. Related Components

### 2.1 SparseMoE.route
- The routing mechanism must maintain the relationship between path width and balancing loss growth.
- Route width changes should scale linearly with balancing pressure in the absence of proper foldback.

### 2.2 SparseMoE.blocks
- Block implementations must respect the foldback contract for auxiliary values.
- Cross-branch operations must use fixed gates from the appropriate round.

## 3. Test Coverage Requirements

### 3.1 Regression Tests
- Existing tests in `tests/test_protocol_invariants.py` must pass with the documented invariants.
- Additional tests should be added to cover edge cases and mutation scenarios.

### 3.2 Documentation Requirements
- The methodology_audit.md file must be maintained alongside code changes.
- All referenced sections (e.g., "methodology_audit 第 4 节") must be clearly defined in the document.

## 4. References

- See `test_protocol_invariants.py` for implementation details and expected behaviors.
- Consult `experiment.py` for the actual protocol implementation.
- Review `sparse_moe.py` for routing and balancing interactions.