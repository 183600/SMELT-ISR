# SMELT-ISR Code Review Report
**Review Date:** 2026-11-30
**Reviewer:** Automated Code Review Agent

## Summary
Total issues found: 0
- Errors: 0
- Warnings: 0
- Info: 0

## Code Quality Assessment

### Strengths
- Comprehensive MoE architecture with delayed merge (ISR) mechanism
- Batched expert computation via weight stacking and bmm (efficient)
- Capacity-aware dispatch with overflow fallback (exact semantics)
- Scratch row zeroing prevents double gradient in overflow path
- Top-k=1 special case uses full softmax for router gradient (Switch Transformer convention)
- Routing override mechanism for counterfactual analysis
- Expert drop mechanism for causal importance measurement
- Integer overflow guard for CUDA dispatch (int32 narrowing)
- Autocast dtype handling with proper backward graph support
- Inference-mode-aware buffer management
- Extensive ablation suite (factorial, multi-scale, enhanced)
- Pre-registration framework for hypothesis testing discipline
- TOST equivalence testing prevents 'not significant = equivalent' misinterpretation
- Protocol conformance auditing for controlled comparisons

### Issues Found


## Methodology Assessment

### Architecture Modes
- `base`: Non-looping MoE baseline (middle layers execute once)
- `smelt`: Original SMELT (middle layers loop twice)
- `A`: Local delayed merge (independent expert branches within same MoE layer)
- `B`: Global delayed merge (independent branches across entire middle Transformer block)
- `local_base`/`local_base_k2`: Performance controls (equal expert computation)
- `B_early`: Merge position control (same computation, different merge timing)
- `dense`: Dense baseline (no MoE, no looping)

### Key Research Questions
- Does delayed merging improve expert combination expressiveness?
- Can independent branches form truly separate computation trajectories?
- Is the benefit from delayed merge or from increased computation?

### Experimental Rigor
- Multi-seed runs with Mean ± Std and significance testing
- 80% power minimum detectable effect (MDE) reporting
- TOST equivalence testing (not just null hypothesis testing)
- Controlled variable protocol (optimizer, LR, steps, data fingerprint)
- Pseudo-replication detection for repeated seeds
- Assumption diagnostics (skewness, kurtosis, variance ratio)
- Wilcoxon signed-rank + Cliff's δ rank effect size

## Conclusion

The SMELT-ISR codebase implements a thorough experimental framework for studying delayed merge in MoE transformers. The dispatch mechanism is carefully engineered with proper overflow handling and gradient safety. The statistical analysis pipeline includes appropriate corrections for multiple comparisons and equivalence testing. The code quality is high with comprehensive type safety and inference-mode awareness. No critical bugs were identified that would affect experimental validity.