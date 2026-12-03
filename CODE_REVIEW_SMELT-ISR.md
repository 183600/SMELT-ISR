# Code Review Report: SMELT-ISR

**Date:** 2026-12-03 19:00 CST
**Files Reviewed:** 129
**Total Findings:** 323

## Summary

| Severity | Count |
|----------|-------|
| High | 45 |
| Medium | 265 |
| Low | 13 |

## Findings

### 1. [HIGH] gradient — _core_CoreModelTests.py:94

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_CoreModelTests.py`  
**Line:** 94  
**Description:** .item() called on tensor in loss computation - breaks gradient flow  
**Suggestion:** Remove .item() call; use tensor directly for backpropagation  

### 2. [HIGH] gradient — _core_CoreModelTests.py:39

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_CoreModelTests.py`  
**Line:** 39  
**Description:** .item() called on tensor in loss computation - breaks gradient flow  
**Suggestion:** Remove .item() call; use tensor directly for backpropagation  

### 3. [HIGH] numerical — part_013_evaluation.py:835

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_013_evaluation.py`  
**Line:** 835  
**Description:** log() call without zero-protection: uniform_log_probs = uniform_probs.log()  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 4. [HIGH] numerical — part_013_evaluation.py:836

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_013_evaluation.py`  
**Line:** 836  
**Description:** log() call without zero-protection: unigram_log_probs = unigram_probs.log()  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 5. [HIGH] numerical — part_013_evaluation.py:1456

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_013_evaluation.py`  
**Line:** 1456  
**Description:** log() call without zero-protection: row[positions] = interpolated.log()  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 6. [HIGH] numerical — part_018_routing.py:178

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_018_routing.py`  
**Line:** 178  
**Description:** log() call without zero-protection: -(nonzero * nonzero.log()).sum() / log_e  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 7. [HIGH] numerical — part_018_routing.py:332

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_018_routing.py`  
**Line:** 332  
**Description:** log() call without zero-protection: -(nonzero * nonzero.log()).sum() / log_e  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 8. [HIGH] numerical — part_025_statistics.py:885

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_025_statistics.py`  
**Line:** 885  
**Description:** log() call without zero-protection: log_u = math.log(abs(y)) - log_scale  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 9. [HIGH] numerical — part_025_statistics.py:885

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_025_statistics.py`  
**Line:** 885  
**Description:** log() call without zero-protection: log_u = math.log(abs(y)) - log_scale  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 10. [HIGH] numerical — part_000.py:1506

**File:** `/root/userdata/workspace/SMELT-ISR/exp/mainflow/part_000.py`  
**Line:** 1506  
**Description:** log() call without zero-protection: curve_baseline_loss = min(math.log(cfg.vocab_size), float(reference_baselines['unigram_loss']))  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 11. [HIGH] numerical — part_000.py:1506

**File:** `/root/userdata/workspace/SMELT-ISR/exp/mainflow/part_000.py`  
**Line:** 1506  
**Description:** log() call without zero-protection: curve_baseline_loss = min(math.log(cfg.vocab_size), float(reference_baselines['unigram_loss']))  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 12. [HIGH] runtime — experiment.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/experiment.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 13. [HIGH] runtime — __init__.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/exp/__init__.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 14. [HIGH] runtime — _manifest.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/exp/_manifest.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 15. [HIGH] runtime — part_007_data_pipeline.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_007_data_pipeline.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 16. [HIGH] runtime — part_008_data_audit.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_008_data_audit.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 17. [HIGH] runtime — part_010_data_gates.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_010_data_gates.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 18. [HIGH] runtime — part_012_group_bootstrap.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_012_group_bootstrap.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 19. [HIGH] runtime — part_014_ngram.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_014_ngram.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 20. [HIGH] runtime — part_015_statistical_baseline.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_015_statistical_baseline.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 21. [HIGH] runtime — part_016_curve_analysis.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_016_curve_analysis.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 22. [HIGH] runtime — part_021_comparison.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_021_comparison.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 23. [HIGH] runtime — part_023_factorial_helpers.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_023_factorial_helpers.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 24. [HIGH] runtime — part_024_window_comparison.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_024_window_comparison.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 25. [HIGH] runtime — part_038_environment_snapshot.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_038_environment_snapshot.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 26. [HIGH] runtime — part_039_artifacts.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_039_artifacts.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 27. [HIGH] runtime — part_040_run_audit.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_040_run_audit.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 28. [HIGH] runtime — part_042_checkpoint_tracking.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_042_checkpoint_tracking.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 29. [HIGH] runtime — part_043_order_sweep.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_043_order_sweep.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 30. [HIGH] runtime — part_061_data_methodology.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_061_data_methodology.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 31. [HIGH] runtime — part_064_subpopulation_shift.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_064_subpopulation_shift.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 32. [HIGH] runtime — part_066_resplit_audit.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_066_resplit_audit.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 33. [HIGH] runtime — _manifest.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/_manifest.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 34. [HIGH] runtime — checks_003.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_003.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 35. [HIGH] runtime — _core_EdgeCaseRegressionTests_00.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_00.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 36. [HIGH] runtime — _core_EnvironmentSnapshotTests.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EnvironmentSnapshotTests.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 37. [HIGH] runtime — _core_GroupClusterRegressionTests.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_GroupClusterRegressionTests.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 38. [HIGH] runtime — _core_NumericalScaleTests.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_NumericalScaleTests.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 39. [HIGH] runtime — _core_ParetoTests.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ParetoTests.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 40. [HIGH] runtime — _core_ProcessTests.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ProcessTests.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 41. [HIGH] runtime — _core_ReproPackageTests.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ReproPackageTests.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 42. [HIGH] runtime — _core_ReproducibilityTests.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ReproducibilityTests.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 43. [HIGH] runtime — _core_RoutingTests.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_RoutingTests.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 44. [HIGH] runtime — part_000.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/exp/analysisflow/part_000.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 45. [HIGH] runtime — part_000.py:1

**File:** `/root/userdata/workspace/SMELT-ISR/exp/mainflow/part_000.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 46. [MEDIUM] logic — part_012_group_bootstrap.py:861

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_012_group_bootstrap.py`  
**Line:** 861  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 47. [MEDIUM] logic — part_018_routing.py:95

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_018_routing.py`  
**Line:** 95  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 48. [MEDIUM] logic — part_018_routing.py:146

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_018_routing.py`  
**Line:** 146  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 49. [MEDIUM] logic — part_018_routing.py:161

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_018_routing.py`  
**Line:** 161  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 50. [MEDIUM] logic — part_037_environment_probe.py:461

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_037_environment_probe.py`  
**Line:** 461  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 51. [MEDIUM] logic — part_037_environment_probe.py:462

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_037_environment_probe.py`  
**Line:** 462  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 52. [MEDIUM] logic — part_037_environment_probe.py:547

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_037_environment_probe.py`  
**Line:** 547  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 53. [MEDIUM] logic — part_037_environment_probe.py:548

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_037_environment_probe.py`  
**Line:** 548  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 54. [MEDIUM] logic — part_037_environment_probe.py:88

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_037_environment_probe.py`  
**Line:** 88  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 55. [MEDIUM] methodology — part_004_model_data.py:717

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_004_model_data.py`  
**Line:** 717  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 56. [MEDIUM] methodology — part_004_model_data.py:721

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_004_model_data.py`  
**Line:** 721  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 57. [MEDIUM] methodology — part_006_dataset.py:61

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_006_dataset.py`  
**Line:** 61  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 58. [MEDIUM] methodology — part_006_dataset.py:67

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_006_dataset.py`  
**Line:** 67  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 59. [MEDIUM] methodology — part_006_dataset.py:249

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_006_dataset.py`  
**Line:** 249  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 60. [MEDIUM] methodology — part_006_dataset.py:252

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_006_dataset.py`  
**Line:** 252  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 61. [MEDIUM] methodology — part_006_dataset.py:258

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_006_dataset.py`  
**Line:** 258  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 62. [MEDIUM] methodology — part_006_dataset.py:392

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_006_dataset.py`  
**Line:** 392  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 63. [MEDIUM] methodology — part_006_dataset.py:610

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_006_dataset.py`  
**Line:** 610  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 64. [MEDIUM] methodology — part_011_metrics.py:477

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_011_metrics.py`  
**Line:** 477  
**Description:** softmax without explicit dim parameter: _AUC_SOFTMAX_CHUNK_ROWS = 8192  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 65. [MEDIUM] methodology — part_013_evaluation.py:503

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_013_evaluation.py`  
**Line:** 503  
**Description:** softmax without explicit dim parameter: _AUC_SOFTMAX_CHUNK_ROWS,  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 66. [MEDIUM] methodology — part_013_evaluation.py:506

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_013_evaluation.py`  
**Line:** 506  
**Description:** softmax without explicit dim parameter: start + _AUC_SOFTMAX_CHUNK_ROWS,  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 67. [MEDIUM] methodology — part_013_evaluation.py:509

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_013_evaluation.py`  
**Line:** 509  
**Description:** softmax without explicit dim parameter: probs = F.softmax(  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 68. [MEDIUM] methodology — part_015_statistical_baseline.py:620

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_015_statistical_baseline.py`  
**Line:** 620  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 69. [MEDIUM] methodology — part_015_statistical_baseline.py:696

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_015_statistical_baseline.py`  
**Line:** 696  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 70. [MEDIUM] methodology — part_015_statistical_baseline.py:700

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_015_statistical_baseline.py`  
**Line:** 700  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 71. [MEDIUM] methodology — part_015_statistical_baseline.py:732

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_015_statistical_baseline.py`  
**Line:** 732  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 72. [MEDIUM] methodology — part_015_statistical_baseline.py:918

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_015_statistical_baseline.py`  
**Line:** 918  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 73. [MEDIUM] methodology — part_015_statistical_baseline.py:921

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_015_statistical_baseline.py`  
**Line:** 921  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 74. [MEDIUM] methodology — part_015_statistical_baseline.py:973

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_015_statistical_baseline.py`  
**Line:** 973  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 75. [MEDIUM] methodology — part_015_statistical_baseline.py:974

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_015_statistical_baseline.py`  
**Line:** 974  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 76. [MEDIUM] methodology — part_016_curve_analysis.py:238

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_016_curve_analysis.py`  
**Line:** 238  
**Description:** softmax without explicit dim parameter: "NaN/Inf → log(0 + 1e-8)/除零/softmax 溢出 → fp16 混合"  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 77. [MEDIUM] methodology — part_018_routing.py:859

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_018_routing.py`  
**Line:** 859  
**Description:** softmax without explicit dim parameter: "均匀）；router_entropy_mean 为路由 softmax "  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 78. [MEDIUM] methodology — part_019_diagnostics.py:19

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_019_diagnostics.py`  
**Line:** 19  
**Description:** softmax without explicit dim parameter: "3) 混合精度：fp16 autocast 下 matmul/softmax 溢出会先"  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 79. [MEDIUM] methodology — part_019_diagnostics.py:108

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_019_diagnostics.py`  
**Line:** 108  
**Description:** softmax without explicit dim parameter: 数值（log(0)、除零、softmax 溢出）→ 低精度上限 → 逐参数  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 80. [MEDIUM] methodology — part_019_diagnostics.py:279

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_019_diagnostics.py`  
**Line:** 279  
**Description:** softmax without explicit dim parameter: "logits 已含 NaN/Inf：优先怀疑低精度 matmul/softmax "  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 81. [MEDIUM] methodology — part_019_diagnostics.py:306

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_019_diagnostics.py`  
**Line:** 306  
**Description:** softmax without explicit dim parameter: "log(0)/softmax 下溢的直接证据"  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 82. [MEDIUM] methodology — part_019_diagnostics.py:311

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_019_diagnostics.py`  
**Line:** 311  
**Description:** softmax without explicit dim parameter: "除零（空 token/batch）、softmax 溢出与 "  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 83. [MEDIUM] methodology — part_021_comparison.py:1143

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_021_comparison.py`  
**Line:** 1143  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 84. [MEDIUM] methodology — part_021_comparison.py:1171

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_021_comparison.py`  
**Line:** 1171  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 85. [MEDIUM] methodology — part_021_comparison.py:1223

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_021_comparison.py`  
**Line:** 1223  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 86. [MEDIUM] methodology — part_021_comparison.py:1231

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_021_comparison.py`  
**Line:** 1231  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 87. [MEDIUM] methodology — part_023_factorial_helpers.py:814

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_023_factorial_helpers.py`  
**Line:** 814  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 88. [MEDIUM] methodology — part_024_window_comparison.py:135

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_024_window_comparison.py`  
**Line:** 135  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 89. [MEDIUM] methodology — part_024_window_comparison.py:1232

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_024_window_comparison.py`  
**Line:** 1232  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 90. [MEDIUM] methodology — part_024_window_comparison.py:1333

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_024_window_comparison.py`  
**Line:** 1333  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 91. [MEDIUM] methodology — part_025_statistics.py:313

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_025_statistics.py`  
**Line:** 313  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 92. [MEDIUM] methodology — part_026_equivalence.py:882

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_026_equivalence.py`  
**Line:** 882  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 93. [MEDIUM] methodology — part_027_aggregation.py:396

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_027_aggregation.py`  
**Line:** 396  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 94. [MEDIUM] methodology — part_027_aggregation.py:496

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_027_aggregation.py`  
**Line:** 496  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 95. [MEDIUM] methodology — part_028_contrasts.py:953

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_028_contrasts.py`  
**Line:** 953  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 96. [MEDIUM] methodology — part_030_factorial.py:1006

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_030_factorial.py`  
**Line:** 1006  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 97. [MEDIUM] methodology — part_032_baseline_adequacy.py:374

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_032_baseline_adequacy.py`  
**Line:** 374  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 98. [MEDIUM] methodology — part_033_preregistration_core.py:47

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_033_preregistration_core.py`  
**Line:** 47  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 99. [MEDIUM] methodology — part_034_preregistration_schema.py:862

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_034_preregistration_schema.py`  
**Line:** 862  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 100. [MEDIUM] methodology — part_037_environment_probe.py:247

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_037_environment_probe.py`  
**Line:** 247  
**Description:** softmax without explicit dim parameter: "梯度含 NaN/Inf：检查损失计算中的 log(0)/除零/softmax "  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 101. [MEDIUM] methodology — part_040_run_audit.py:644

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_040_run_audit.py`  
**Line:** 644  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 102. [MEDIUM] methodology — part_040_run_audit.py:645

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_040_run_audit.py`  
**Line:** 645  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 103. [MEDIUM] methodology — part_040_run_audit.py:658

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_040_run_audit.py`  
**Line:** 658  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 104. [MEDIUM] methodology — part_040_run_audit.py:664

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_040_run_audit.py`  
**Line:** 664  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 105. [MEDIUM] methodology — part_040_run_audit.py:877

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_040_run_audit.py`  
**Line:** 877  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 106. [MEDIUM] methodology — part_041_run_records.py:245

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_041_run_records.py`  
**Line:** 245  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 107. [MEDIUM] methodology — part_041_run_records.py:246

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_041_run_records.py`  
**Line:** 246  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 108. [MEDIUM] methodology — part_041_run_records.py:1128

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_041_run_records.py`  
**Line:** 1128  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 109. [MEDIUM] methodology — part_043_order_sweep.py:1084

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_043_order_sweep.py`  
**Line:** 1084  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 110. [MEDIUM] methodology — part_043_order_sweep.py:1092

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_043_order_sweep.py`  
**Line:** 1092  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 111. [MEDIUM] methodology — part_043_order_sweep.py:1288

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_043_order_sweep.py`  
**Line:** 1288  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 112. [MEDIUM] methodology — part_049_data_plan.py:433

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_049_data_plan.py`  
**Line:** 433  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 113. [MEDIUM] methodology — part_063_data_card.py:174

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_063_data_card.py`  
**Line:** 174  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 114. [MEDIUM] methodology — part_063_data_card.py:175

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_063_data_card.py`  
**Line:** 175  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 115. [MEDIUM] methodology — checks_001.py:1011

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_001.py`  
**Line:** 1011  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 116. [MEDIUM] methodology — checks_001.py:1012

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_001.py`  
**Line:** 1012  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 117. [MEDIUM] methodology — checks_001.py:1286

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_001.py`  
**Line:** 1286  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 118. [MEDIUM] methodology — checks_001.py:1289

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_001.py`  
**Line:** 1289  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 119. [MEDIUM] methodology — checks_001.py:1292

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_001.py`  
**Line:** 1292  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 120. [MEDIUM] methodology — _core_AnalysisImprovementTests.py:12

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_AnalysisImprovementTests.py`  
**Line:** 12  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 121. [MEDIUM] methodology — _core_AnalysisImprovementTests.py:145

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_AnalysisImprovementTests.py`  
**Line:** 145  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 122. [MEDIUM] methodology — _core_AnalysisPlanCoverageTests.py:18

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_AnalysisPlanCoverageTests.py`  
**Line:** 18  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 123. [MEDIUM] methodology — _core_AnalysisPlanCoverageTests.py:27

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_AnalysisPlanCoverageTests.py`  
**Line:** 27  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 124. [MEDIUM] methodology — _core_AnalysisPlanCoverageTests.py:96

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_AnalysisPlanCoverageTests.py`  
**Line:** 96  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 125. [MEDIUM] methodology — _core_AnalysisPlanCoverageTests.py:220

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_AnalysisPlanCoverageTests.py`  
**Line:** 220  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 126. [MEDIUM] methodology — _core_AnalysisPlanCoverageTests.py:267

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_AnalysisPlanCoverageTests.py`  
**Line:** 267  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 127. [MEDIUM] methodology — _core_AnalysisPlanCoverageTests.py:316

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_AnalysisPlanCoverageTests.py`  
**Line:** 316  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 128. [MEDIUM] methodology — _core_AnalysisPlanCoverageTests.py:350

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_AnalysisPlanCoverageTests.py`  
**Line:** 350  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 129. [MEDIUM] methodology — _core_AnalysisPlanCoverageTests.py:516

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_AnalysisPlanCoverageTests.py`  
**Line:** 516  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 130. [MEDIUM] methodology — _core_ArtifactManifestTests.py:21

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ArtifactManifestTests.py`  
**Line:** 21  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 131. [MEDIUM] methodology — _core_BlindAnalysisTests.py:16

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_BlindAnalysisTests.py`  
**Line:** 16  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 132. [MEDIUM] methodology — _core_BlindAnalysisTests.py:25

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_BlindAnalysisTests.py`  
**Line:** 25  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 133. [MEDIUM] methodology — _core_BlindAnalysisTests.py:52

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_BlindAnalysisTests.py`  
**Line:** 52  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 134. [MEDIUM] methodology — _core_BlindAnalysisTests.py:104

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_BlindAnalysisTests.py`  
**Line:** 104  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 135. [MEDIUM] methodology — _core_BlindAnalysisTests.py:141

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_BlindAnalysisTests.py`  
**Line:** 141  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 136. [MEDIUM] methodology — _core_BlindAnalysisTests.py:203

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_BlindAnalysisTests.py`  
**Line:** 203  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 137. [MEDIUM] methodology — _core_BlindAnalysisTests.py:252

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_BlindAnalysisTests.py`  
**Line:** 252  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 138. [MEDIUM] methodology — _core_BlindAnalysisTests.py:330

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_BlindAnalysisTests.py`  
**Line:** 330  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 139. [MEDIUM] methodology — _core_CoreModelTests.py:21

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_CoreModelTests.py`  
**Line:** 21  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 140. [MEDIUM] methodology — _core_CostModelTests.py:21

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_CostModelTests.py`  
**Line:** 21  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 141. [MEDIUM] methodology — _core_CurveMeanMetricTests.py:5

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_CurveMeanMetricTests.py`  
**Line:** 5  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 142. [MEDIUM] methodology — _core_DataMethodologyTests.py:36

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_DataMethodologyTests.py`  
**Line:** 36  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 143. [MEDIUM] methodology — _core_DataMethodologyWiringTests.py:421

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_DataMethodologyWiringTests.py`  
**Line:** 421  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 144. [MEDIUM] methodology — _core_DataPlanTests.py:23

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_DataPlanTests.py`  
**Line:** 23  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 145. [MEDIUM] methodology — _core_DataPlanTests.py:77

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_DataPlanTests.py`  
**Line:** 77  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 146. [MEDIUM] methodology — _core_DataProcessingWiringTests.py:19

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_DataProcessingWiringTests.py`  
**Line:** 19  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 147. [MEDIUM] methodology — _core_DataProcessingWiringTests.py:57

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_DataProcessingWiringTests.py`  
**Line:** 57  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 148. [MEDIUM] methodology — _core_DataProcessingWiringTests.py:75

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_DataProcessingWiringTests.py`  
**Line:** 75  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 149. [MEDIUM] methodology — _core_DataProcessingWiringTests.py:110

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_DataProcessingWiringTests.py`  
**Line:** 110  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 150. [MEDIUM] methodology — _core_DataProcessingWiringTests.py:150

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_DataProcessingWiringTests.py`  
**Line:** 150  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 151. [MEDIUM] methodology — _core_DataProcessingWiringTests.py:182

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_DataProcessingWiringTests.py`  
**Line:** 182  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 152. [MEDIUM] methodology — _core_DataProcessingWiringTests.py:363

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_DataProcessingWiringTests.py`  
**Line:** 363  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 153. [MEDIUM] methodology — _core_DataProcessingWiringTests.py:393

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_DataProcessingWiringTests.py`  
**Line:** 393  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 154. [MEDIUM] methodology — _core_DataProcessingWiringTests.py:432

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_DataProcessingWiringTests.py`  
**Line:** 432  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 155. [MEDIUM] methodology — _core_DataProcessingWiringTests.py:525

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_DataProcessingWiringTests.py`  
**Line:** 525  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 156. [MEDIUM] methodology — _core_DataProcessingWiringTests.py:639

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_DataProcessingWiringTests.py`  
**Line:** 639  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 157. [MEDIUM] methodology — _core_DesignPreflightTests.py:6

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_DesignPreflightTests.py`  
**Line:** 6  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 158. [MEDIUM] methodology — _core_EdgeCaseRegressionTests_00.py:5

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_00.py`  
**Line:** 5  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 159. [MEDIUM] methodology — _core_EdgeCaseRegressionTests_00.py:6

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_00.py`  
**Line:** 6  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 160. [MEDIUM] methodology — _core_EdgeCaseRegressionTests_00.py:115

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_00.py`  
**Line:** 115  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 161. [MEDIUM] methodology — _core_EdgeCaseRegressionTests_00.py:119

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_00.py`  
**Line:** 119  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 162. [MEDIUM] methodology — _core_EdgeCaseRegressionTests_00.py:431

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_00.py`  
**Line:** 431  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 163. [MEDIUM] methodology — _core_EdgeCaseRegressionTests_00.py:439

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_00.py`  
**Line:** 439  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 164. [MEDIUM] methodology — _core_EdgeCaseRegressionTests_00.py:824

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_00.py`  
**Line:** 824  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 165. [MEDIUM] methodology — _core_EdgeCaseRegressionTests_00.py:872

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_00.py`  
**Line:** 872  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 166. [MEDIUM] methodology — _core_EdgeCaseRegressionTests_00.py:877

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_00.py`  
**Line:** 877  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 167. [MEDIUM] methodology — _core_EdgeCaseRegressionTests_00.py:1684

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_00.py`  
**Line:** 1684  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 168. [MEDIUM] methodology — _core_EdgeCaseRegressionTests_00.py:1685

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_00.py`  
**Line:** 1685  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 169. [MEDIUM] methodology — _core_EdgeCaseRegressionTests_01.py:21

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_01.py`  
**Line:** 21  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 170. [MEDIUM] methodology — _core_EdgeCaseRegressionTests_01.py:90

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_01.py`  
**Line:** 90  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 171. [MEDIUM] methodology — _core_EdgeCaseRegressionTests_01.py:93

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_01.py`  
**Line:** 93  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 172. [MEDIUM] methodology — _core_EdgeCaseRegressionTests_01.py:111

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_01.py`  
**Line:** 111  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 173. [MEDIUM] methodology — _core_EdgeCaseRegressionTests_01.py:115

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_01.py`  
**Line:** 115  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 174. [MEDIUM] methodology — _core_EdgeCaseRegressionTests_01.py:169

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_01.py`  
**Line:** 169  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 175. [MEDIUM] methodology — _core_EdgeCaseRegressionTests_01.py:195

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_01.py`  
**Line:** 195  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 176. [MEDIUM] methodology — _core_EdgeCaseRegressionTests_01.py:436

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_01.py`  
**Line:** 436  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 177. [MEDIUM] methodology — _core_EdgeCaseRegressionTests_01.py:447

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_01.py`  
**Line:** 447  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 178. [MEDIUM] methodology — _core_EdgeCaseRegressionTests_01.py:498

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_01.py`  
**Line:** 498  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 179. [MEDIUM] methodology — _core_EdgeCaseRegressionTests_01.py:509

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_01.py`  
**Line:** 509  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 180. [MEDIUM] methodology — _core_EdgeCaseRegressionTests_01.py:540

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EdgeCaseRegressionTests_01.py`  
**Line:** 540  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 181. [MEDIUM] methodology — _core_EnvironmentSnapshotTests.py:5

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_EnvironmentSnapshotTests.py`  
**Line:** 5  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 182. [MEDIUM] methodology — _core_GroupClusterRegressionTests.py:5

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_GroupClusterRegressionTests.py`  
**Line:** 5  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 183. [MEDIUM] methodology — _core_NearDuplicateDataTests.py:22

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_NearDuplicateDataTests.py`  
**Line:** 22  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 184. [MEDIUM] methodology — _core_NearDuplicateDataTests.py:212

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_NearDuplicateDataTests.py`  
**Line:** 212  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 185. [MEDIUM] methodology — _core_NearDuplicateDataTests.py:244

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_NearDuplicateDataTests.py`  
**Line:** 244  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 186. [MEDIUM] methodology — _core_NumericalScaleTests.py:18

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_NumericalScaleTests.py`  
**Line:** 18  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 187. [MEDIUM] methodology — _core_NumericalScaleTests.py:955

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_NumericalScaleTests.py`  
**Line:** 955  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 188. [MEDIUM] methodology — _core_NumericalScaleTests.py:961

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_NumericalScaleTests.py`  
**Line:** 961  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 189. [MEDIUM] methodology — _core_ParetoTests.py:8

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ParetoTests.py`  
**Line:** 8  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 190. [MEDIUM] methodology — _core_ParetoTests.py:57

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ParetoTests.py`  
**Line:** 57  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 191. [MEDIUM] methodology — _core_ParetoTests.py:205

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ParetoTests.py`  
**Line:** 205  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 192. [MEDIUM] methodology — _core_PreregistrationTests.py:445

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_PreregistrationTests.py`  
**Line:** 445  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 193. [MEDIUM] methodology — _core_PreregistrationTests.py:636

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_PreregistrationTests.py`  
**Line:** 636  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 194. [MEDIUM] methodology — _core_PreregistrationTests.py:643

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_PreregistrationTests.py`  
**Line:** 643  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 195. [MEDIUM] methodology — _core_PreregistrationTests.py:649

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_PreregistrationTests.py`  
**Line:** 649  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 196. [MEDIUM] methodology — _core_PreregistrationTests.py:686

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_PreregistrationTests.py`  
**Line:** 686  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 197. [MEDIUM] methodology — _core_PreregistrationTests.py:787

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_PreregistrationTests.py`  
**Line:** 787  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 198. [MEDIUM] methodology — _core_ProcessTests.py:5

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ProcessTests.py`  
**Line:** 5  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 199. [MEDIUM] methodology — _core_ProcessTests.py:53

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ProcessTests.py`  
**Line:** 53  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 200. [MEDIUM] methodology — _core_ProcessTests.py:71

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ProcessTests.py`  
**Line:** 71  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 201. [MEDIUM] methodology — _core_ProcessTests.py:74

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ProcessTests.py`  
**Line:** 74  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 202. [MEDIUM] methodology — _core_ProcessTests.py:95

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ProcessTests.py`  
**Line:** 95  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 203. [MEDIUM] methodology — _core_ProcessTests.py:422

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ProcessTests.py`  
**Line:** 422  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 204. [MEDIUM] methodology — _core_ReproPackageTests.py:8

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ReproPackageTests.py`  
**Line:** 8  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 205. [MEDIUM] methodology — _core_ReproPackageTests.py:74

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ReproPackageTests.py`  
**Line:** 74  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 206. [MEDIUM] methodology — _core_ReproPackageTests.py:188

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ReproPackageTests.py`  
**Line:** 188  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 207. [MEDIUM] methodology — _core_ReproducibilityTests.py:7

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ReproducibilityTests.py`  
**Line:** 7  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 208. [MEDIUM] methodology — _core_ResultAnalysisTests.py:17

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ResultAnalysisTests.py`  
**Line:** 17  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 209. [MEDIUM] methodology — _core_ResultAnalysisTests.py:68

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ResultAnalysisTests.py`  
**Line:** 68  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 210. [MEDIUM] methodology — _core_ResultAnalysisTests.py:388

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ResultAnalysisTests.py`  
**Line:** 388  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 211. [MEDIUM] methodology — _core_ResultAnalysisTests.py:440

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ResultAnalysisTests.py`  
**Line:** 440  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 212. [MEDIUM] methodology — _core_ResultAnalysisTests.py:464

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ResultAnalysisTests.py`  
**Line:** 464  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 213. [MEDIUM] methodology — _core_ResultAnalysisTests.py:487

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ResultAnalysisTests.py`  
**Line:** 487  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 214. [MEDIUM] methodology — _core_ResultAnalysisTests.py:583

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ResultAnalysisTests.py`  
**Line:** 583  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 215. [MEDIUM] methodology — _core_ResultAnalysisTests.py:697

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ResultAnalysisTests.py`  
**Line:** 697  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 216. [MEDIUM] methodology — _core_ResultAnalysisTests.py:840

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_ResultAnalysisTests.py`  
**Line:** 840  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 217. [MEDIUM] methodology — _core_RoutingTests.py:5

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_RoutingTests.py`  
**Line:** 5  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 218. [MEDIUM] methodology — _core_RunAuditTests.py:21

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_RunAuditTests.py`  
**Line:** 21  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 219. [MEDIUM] methodology — _core_RunAuditTests.py:581

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_RunAuditTests.py`  
**Line:** 581  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 220. [MEDIUM] methodology — _core_SchemaTests.py:14

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_SchemaTests.py`  
**Line:** 14  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 221. [MEDIUM] methodology — _core_SchemaTests.py:49

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_SchemaTests.py`  
**Line:** 49  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 222. [MEDIUM] methodology — _core_SchemaTests.py:128

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_SchemaTests.py`  
**Line:** 128  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 223. [MEDIUM] methodology — _core_SchemaTests.py:268

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_SchemaTests.py`  
**Line:** 268  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 224. [MEDIUM] methodology — _core_StatisticsTests.py:21

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_StatisticsTests.py`  
**Line:** 21  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 225. [MEDIUM] methodology — _core_StatisticsTests.py:969

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_StatisticsTests.py`  
**Line:** 969  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 226. [MEDIUM] methodology — _core_StatisticsTests.py:1200

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_StatisticsTests.py`  
**Line:** 1200  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 227. [MEDIUM] methodology — _core_StatisticsTests.py:1340

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_StatisticsTests.py`  
**Line:** 1340  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 228. [MEDIUM] methodology — _core_StatisticsTests.py:1347

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_StatisticsTests.py`  
**Line:** 1347  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 229. [MEDIUM] methodology — _core_support.py:3

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_support.py`  
**Line:** 3  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 230. [MEDIUM] methodology — _core_support.py:17

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_support.py`  
**Line:** 17  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 231. [MEDIUM] methodology — _core_support.py:20

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_support.py`  
**Line:** 20  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 232. [MEDIUM] methodology — _core_support.py:41

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_support.py`  
**Line:** 41  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 233. [MEDIUM] methodology — test_core.py:88

**File:** `/root/userdata/workspace/SMELT-ISR/tests/test_core.py`  
**Line:** 88  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 234. [MEDIUM] methodology — test_paper.py:10

**File:** `/root/userdata/workspace/SMELT-ISR/tests/test_paper.py`  
**Line:** 10  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 235. [MEDIUM] methodology — test_paper.py:16

**File:** `/root/userdata/workspace/SMELT-ISR/tests/test_paper.py`  
**Line:** 16  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 236. [MEDIUM] methodology — test_paper.py:22

**File:** `/root/userdata/workspace/SMELT-ISR/tests/test_paper.py`  
**Line:** 22  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 237. [MEDIUM] methodology — test_paper.py:46

**File:** `/root/userdata/workspace/SMELT-ISR/tests/test_paper.py`  
**Line:** 46  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 238. [MEDIUM] methodology — test_paper.py:91

**File:** `/root/userdata/workspace/SMELT-ISR/tests/test_paper.py`  
**Line:** 91  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 239. [MEDIUM] methodology — test_paper.py:170

**File:** `/root/userdata/workspace/SMELT-ISR/tests/test_paper.py`  
**Line:** 170  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 240. [MEDIUM] methodology — test_paper.py:307

**File:** `/root/userdata/workspace/SMELT-ISR/tests/test_paper.py`  
**Line:** 307  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 241. [MEDIUM] methodology — test_paper.py:439

**File:** `/root/userdata/workspace/SMELT-ISR/tests/test_paper.py`  
**Line:** 439  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 242. [MEDIUM] methodology — test_paper.py:499

**File:** `/root/userdata/workspace/SMELT-ISR/tests/test_paper.py`  
**Line:** 499  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 243. [MEDIUM] methodology — test_paper.py:550

**File:** `/root/userdata/workspace/SMELT-ISR/tests/test_paper.py`  
**Line:** 550  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 244. [MEDIUM] methodology — test_paper.py:695

**File:** `/root/userdata/workspace/SMELT-ISR/tests/test_paper.py`  
**Line:** 695  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 245. [MEDIUM] methodology — test_protocol_invariants.py:18

**File:** `/root/userdata/workspace/SMELT-ISR/tests/test_protocol_invariants.py`  
**Line:** 18  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 246. [MEDIUM] methodology — test_protocol_invariants.py:23

**File:** `/root/userdata/workspace/SMELT-ISR/tests/test_protocol_invariants.py`  
**Line:** 23  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 247. [MEDIUM] methodology — test_protocol_invariants.py:45

**File:** `/root/userdata/workspace/SMELT-ISR/tests/test_protocol_invariants.py`  
**Line:** 45  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 248. [MEDIUM] methodology — test_protocol_invariants.py:78

**File:** `/root/userdata/workspace/SMELT-ISR/tests/test_protocol_invariants.py`  
**Line:** 78  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 249. [MEDIUM] methodology — test_protocol_invariants.py:186

**File:** `/root/userdata/workspace/SMELT-ISR/tests/test_protocol_invariants.py`  
**Line:** 186  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 250. [MEDIUM] methodology — part_000.py:216

**File:** `/root/userdata/workspace/SMELT-ISR/exp/mainflow/part_000.py`  
**Line:** 216  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 251. [MEDIUM] methodology — part_001.py:327

**File:** `/root/userdata/workspace/SMELT-ISR/exp/mainflow/part_001.py`  
**Line:** 327  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 252. [MEDIUM] methodology — part_001.py:344

**File:** `/root/userdata/workspace/SMELT-ISR/exp/mainflow/part_001.py`  
**Line:** 344  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 253. [MEDIUM] methodology — part_001.py:345

**File:** `/root/userdata/workspace/SMELT-ISR/exp/mainflow/part_001.py`  
**Line:** 345  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 254. [MEDIUM] methodology — part_001.py:351

**File:** `/root/userdata/workspace/SMELT-ISR/exp/mainflow/part_001.py`  
**Line:** 351  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 255. [MEDIUM] numerical — _helpers.py:377

**File:** `/root/userdata/workspace/SMELT-ISR/exp/_helpers.py`  
**Line:** 377  
**Description:** Potential division by zero without protection: mean_c_max = (sum(observed_control) + missing_control * hi) / n_c  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 256. [MEDIUM] numerical — _helpers.py:378

**File:** `/root/userdata/workspace/SMELT-ISR/exp/_helpers.py`  
**Line:** 378  
**Description:** Potential division by zero without protection: mean_t_min = (sum(observed_treatment) + missing_treatment * lo) / n_t  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 257. [MEDIUM] numerical — _helpers.py:379

**File:** `/root/userdata/workspace/SMELT-ISR/exp/_helpers.py`  
**Line:** 379  
**Description:** Potential division by zero without protection: mean_t_max = (sum(observed_treatment) + missing_treatment * hi) / n_t  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 258. [MEDIUM] numerical — _helpers.py:330

**File:** `/root/userdata/workspace/SMELT-ISR/exp/_helpers.py`  
**Line:** 330  
**Description:** Potential division by zero without protection: q = p * m / (rank + 1)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 259. [MEDIUM] numerical — part_001_paper.py:50

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_001_paper.py`  
**Line:** 50  
**Description:** Potential division by zero without protection: ) * (control_counts["total"] / counts["total"])  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 260. [MEDIUM] numerical — part_006_dataset.py:1831

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_006_dataset.py`  
**Line:** 1831  
**Description:** Potential division by zero without protection: stats["mean"] = sum(lengths_sorted) / len(lengths_sorted)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 261. [MEDIUM] numerical — part_011_metrics.py:661

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_011_metrics.py`  
**Line:** 661  
**Description:** Potential division by zero without protection: per_class = sums[present] / counts[present]  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 262. [MEDIUM] numerical — part_018_routing.py:1151

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_018_routing.py`  
**Line:** 1151  
**Description:** Potential division by zero without protection: "loss": total_loss / total_tokens,  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 263. [MEDIUM] numerical — part_018_routing.py:1152

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_018_routing.py`  
**Line:** 1152  
**Description:** Potential division by zero without protection: "token_accuracy": correct / total_tokens,  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 264. [MEDIUM] numerical — part_023_factorial_helpers.py:784

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_023_factorial_helpers.py`  
**Line:** 784  
**Description:** Potential division by zero without protection: x = df / (df + t * t)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 265. [MEDIUM] numerical — part_023_factorial_helpers.py:988

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_023_factorial_helpers.py`  
**Line:** 988  
**Description:** Potential division by zero without protection: p_value = (count + 1) / (replicates + 1)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 266. [MEDIUM] numerical — part_024_window_comparison.py:708

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_024_window_comparison.py`  
**Line:** 708  
**Description:** Potential division by zero without protection: mean_window_var_norm / total_mean_var_norm  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 267. [MEDIUM] numerical — part_024_window_comparison.py:711

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_024_window_comparison.py`  
**Line:** 711  
**Description:** Potential division by zero without protection: mean_error_var_norm / total_mean_var_norm  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 268. [MEDIUM] numerical — part_025_statistics.py:389

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_025_statistics.py`  
**Line:** 389  
**Description:** Potential division by zero without protection: term_a = var_a / n_a  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 269. [MEDIUM] numerical — part_025_statistics.py:390

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_025_statistics.py`  
**Line:** 390  
**Description:** Potential division by zero without protection: term_b = var_b / n_b  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 270. [MEDIUM] numerical — part_025_statistics.py:2010

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_025_statistics.py`  
**Line:** 2010  
**Description:** Potential division by zero without protection: "posterior_prob_alternative": bf10 / (1.0 + bf10),  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 271. [MEDIUM] numerical — part_025_statistics.py:3768

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_025_statistics.py`  
**Line:** 3768  
**Description:** Potential division by zero without protection: correction = 1 - 3 / (4 * (n1 + n2) - 9)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 272. [MEDIUM] numerical — part_025_statistics.py:3737

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_025_statistics.py`  
**Line:** 3737  
**Description:** Potential division by zero without protection: min_ratio = np.min(p[sorted_indices[i:]] * n / (np.arange(i, n) + 1))  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 273. [MEDIUM] numerical — part_026_equivalence.py:69

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_026_equivalence.py`  
**Line:** 69  
**Description:** Potential division by zero without protection: peak_u = a * noncentrality / (1.0 + a * a)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 274. [MEDIUM] numerical — part_026_equivalence.py:1056

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_026_equivalence.py`  
**Line:** 1056  
**Description:** Potential division by zero without protection: float(numeric[index]) * total / (position + 1),  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 275. [MEDIUM] numerical — part_028_contrasts.py:70

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_028_contrasts.py`  
**Line:** 70  
**Description:** Potential division by zero without protection: term_a = relative_a * relative_a / n_a  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 276. [MEDIUM] numerical — part_050_meta.py:266

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_050_meta.py`  
**Line:** 266  
**Description:** Potential division by zero without protection: se_fixed = math.sqrt(1.0 / total_weight)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 277. [MEDIUM] numerical — part_054_negative_controls.py:189

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_054_negative_controls.py`  
**Line:** 189  
**Description:** Potential division by zero without protection: baseline_mean = sum(baseline_values) / len(baseline_values)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 278. [MEDIUM] numerical — part_054_negative_controls.py:190

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_054_negative_controls.py`  
**Line:** 190  
**Description:** Potential division by zero without protection: shuffle_mean = sum(results) / len(results)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 279. [MEDIUM] numerical — part_054_negative_controls.py:438

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_054_negative_controls.py`  
**Line:** 438  
**Description:** Potential division by zero without protection: exp_mean = sum(exp_values) / len(exp_values)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 280. [MEDIUM] numerical — part_054_negative_controls.py:439

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_054_negative_controls.py`  
**Line:** 439  
**Description:** Potential division by zero without protection: null_mean = sum(null_values) / len(null_values)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 281. [MEDIUM] numerical — part_056_enhanced_ablation.py:368

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_056_enhanced_ablation.py`  
**Line:** 368  
**Description:** Potential division by zero without protection: level: sum(vals) / len(vals)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 282. [MEDIUM] numerical — part_058_cross_dataset.py:352

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_058_cross_dataset.py`  
**Line:** 352  
**Description:** Potential division by zero without protection: mean_effect = sum(effect_vals) / len(effect_vals)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 283. [MEDIUM] numerical — part_058_cross_dataset.py:353

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_058_cross_dataset.py`  
**Line:** 353  
**Description:** Potential division by zero without protection: var_effect = sum((e - mean_effect) ** 2 for e in effect_vals) / len(effect_vals)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 284. [MEDIUM] numerical — part_061_data_methodology.py:673

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_061_data_methodology.py`  
**Line:** 673  
**Description:** Potential division by zero without protection: "mean": round(total / len(ordered), 1),  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 285. [MEDIUM] numerical — part_064_subpopulation_shift.py:302

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_064_subpopulation_shift.py`  
**Line:** 302  
**Description:** Potential division by zero without protection: key: value / total  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 286. [MEDIUM] security — __init__.py:37

**File:** `/root/userdata/workspace/SMELT-ISR/exp/__init__.py`  
**Line:** 37  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 287. [MEDIUM] security — _runner.py:79

**File:** `/root/userdata/workspace/SMELT-ISR/exp/_runner.py`  
**Line:** 79  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 288. [MEDIUM] security — part_013_evaluation.py:100

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_013_evaluation.py`  
**Line:** 100  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 289. [MEDIUM] security — part_017_bad_cases.py:850

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_017_bad_cases.py`  
**Line:** 850  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 290. [MEDIUM] security — part_018_routing.py:903

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_018_routing.py`  
**Line:** 903  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 291. [MEDIUM] security — part_018_routing.py:1090

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_018_routing.py`  
**Line:** 1090  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 292. [MEDIUM] security — part_019_diagnostics.py:156

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_019_diagnostics.py`  
**Line:** 156  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 293. [MEDIUM] security — part_019_diagnostics.py:880

**File:** `/root/userdata/workspace/SMELT-ISR/exp/part_019_diagnostics.py`  
**Line:** 880  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 294. [MEDIUM] security — checks_000.py:258

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_000.py`  
**Line:** 258  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 295. [MEDIUM] security — checks_000.py:259

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_000.py`  
**Line:** 259  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 296. [MEDIUM] security — checks_000.py:266

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_000.py`  
**Line:** 266  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 297. [MEDIUM] security — checks_000.py:267

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_000.py`  
**Line:** 267  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 298. [MEDIUM] security — checks_000.py:273

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_000.py`  
**Line:** 273  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 299. [MEDIUM] security — checks_000.py:275

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_000.py`  
**Line:** 275  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 300. [MEDIUM] security — checks_000.py:286

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_000.py`  
**Line:** 286  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 301. [MEDIUM] security — checks_000.py:296

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_000.py`  
**Line:** 296  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 302. [MEDIUM] security — checks_000.py:404

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_000.py`  
**Line:** 404  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 303. [MEDIUM] security — checks_001.py:327

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_001.py`  
**Line:** 327  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 304. [MEDIUM] security — _core_CoreModelTests.py:79

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_CoreModelTests.py`  
**Line:** 79  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 305. [MEDIUM] security — _core_CoreModelTests.py:80

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_CoreModelTests.py`  
**Line:** 80  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 306. [MEDIUM] security — _core_GroupClusterRegressionTests.py:663

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_GroupClusterRegressionTests.py`  
**Line:** 663  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 307. [MEDIUM] security — _core_GroupClusterRegressionTests.py:712

**File:** `/root/userdata/workspace/SMELT-ISR/tests/_core_GroupClusterRegressionTests.py`  
**Line:** 712  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 308. [MEDIUM] security — test_paper.py:537

**File:** `/root/userdata/workspace/SMELT-ISR/tests/test_paper.py`  
**Line:** 537  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 309. [MEDIUM] security — test_paper.py:665

**File:** `/root/userdata/workspace/SMELT-ISR/tests/test_paper.py`  
**Line:** 665  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 310. [MEDIUM] security — test_protocol_invariants.py:129

**File:** `/root/userdata/workspace/SMELT-ISR/tests/test_protocol_invariants.py`  
**Line:** 129  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 311. [LOW] robustness — checks_000.py:25

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_000.py`  
**Line:** 25  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 312. [LOW] robustness — checks_000.py:199

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_000.py`  
**Line:** 199  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 313. [LOW] robustness — checks_000.py:200

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_000.py`  
**Line:** 200  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 314. [LOW] robustness — checks_000.py:202

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_000.py`  
**Line:** 202  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 315. [LOW] robustness — checks_000.py:203

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_000.py`  
**Line:** 203  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 316. [LOW] robustness — checks_000.py:204

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_000.py`  
**Line:** 204  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 317. [LOW] robustness — checks_001.py:1205

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_001.py`  
**Line:** 1205  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 318. [LOW] robustness — checks_001.py:1206

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_001.py`  
**Line:** 1206  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 319. [LOW] robustness — checks_001.py:1295

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_001.py`  
**Line:** 1295  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 320. [LOW] robustness — checks_001.py:1300

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_001.py`  
**Line:** 1300  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 321. [LOW] robustness — checks_002.py:1027

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_002.py`  
**Line:** 1027  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 322. [LOW] robustness — checks_002.py:1031

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_002.py`  
**Line:** 1031  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 323. [LOW] robustness — checks_002.py:1034

**File:** `/root/userdata/workspace/SMELT-ISR/selfcheck/checks_002.py`  
**Line:** 1034  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  
