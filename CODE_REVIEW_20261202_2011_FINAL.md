# Code Review Report - SMELT-ISR

**Time:** 2026-12-02 20:11 CST
**Reviewer:** AST-based deep analysis (false-positive filtered)

## Summary

| Category | Count |
|---|---|
| Real bugs / numerical issues | 104 |
| Methodology concerns | 0 |
| Code quality (low) | 0 |
| **Total actionable** | **104** |

## Bugs Found

### 1. 🔴 [HIGH] security

**File:** `exp/__init__.py:35`

**Issue:** Use of exec() - potential code injection risk

**Suggested fix:** Replace with safe alternatives (ast.literal_eval for data, or explicit dispatch)

---

### 2. 🟡 [MEDIUM] bug-hiding

**File:** `exp/_helpers.py:378`

**Issue:** except Exception with only pass - errors silently ignored

**Suggested fix:** At minimum log: `except Exception as e: logger.debug(f'...: {e}')`

---

### 3. 🔴 [HIGH] security

**File:** `exp/_runner.py:69`

**Issue:** Use of exec() - potential code injection risk

**Suggested fix:** Replace with safe alternatives (ast.literal_eval for data, or explicit dispatch)

---

### 4. 🟡 [MEDIUM] python-bug

**File:** `exp/part_001_paper.py:256`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 5. 🟡 [MEDIUM] python-bug

**File:** `exp/part_001_paper.py:102`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 6. 🟡 [MEDIUM] python-bug

**File:** `exp/part_011_metrics.py:85`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 7. 🟡 [MEDIUM] python-bug

**File:** `exp/part_011_metrics.py:109`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 8. 🟡 [MEDIUM] python-bug

**File:** `exp/part_018_routing.py:1618`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 9. 🟡 [MEDIUM] python-bug

**File:** `exp/part_018_routing.py:1909`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 10. 🟡 [MEDIUM] python-bug

**File:** `exp/part_018_routing.py:1914`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 11. 🟡 [MEDIUM] python-bug

**File:** `exp/part_019_diagnostics.py:277`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 12. 🟡 [MEDIUM] python-bug

**File:** `exp/part_019_diagnostics.py:308`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 13. 🟡 [MEDIUM] python-bug

**File:** `exp/part_019_diagnostics.py:283`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 14. 🟡 [MEDIUM] python-bug

**File:** `exp/part_019_diagnostics.py:325`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 15. 🟡 [MEDIUM] python-bug

**File:** `exp/part_019_diagnostics.py:326`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 16. 🟡 [MEDIUM] python-bug

**File:** `exp/part_019_diagnostics.py:289`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 17. 🟡 [MEDIUM] python-bug

**File:** `exp/part_019_diagnostics.py:290`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 18. 🟡 [MEDIUM] python-bug

**File:** `exp/part_019_diagnostics.py:494`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 19. 🟡 [MEDIUM] python-bug

**File:** `exp/part_021_comparison.py:853`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 20. 🟡 [MEDIUM] python-bug

**File:** `exp/part_021_comparison.py:855`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 21. 🟡 [MEDIUM] potential-bug

**File:** `exp/part_025_statistics.py:2889`

**Issue:** Division by len() result - potential ZeroDivisionError if empty

**Suggested fix:** Add zero-check before division: `if len(x) > 0:`

---

### 22. 🟡 [MEDIUM] python-bug

**File:** `exp/part_025_statistics.py:2993`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 23. 🟡 [MEDIUM] python-bug

**File:** `exp/part_025_statistics.py:3399`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 24. 🟡 [MEDIUM] python-bug

**File:** `exp/part_027_aggregation.py:1149`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 25. 🟡 [MEDIUM] python-bug

**File:** `exp/part_027_aggregation.py:544`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 26. 🟡 [MEDIUM] python-bug

**File:** `exp/part_027_aggregation.py:1111`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 27. 🟡 [MEDIUM] python-bug

**File:** `exp/part_028_contrasts.py:409`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 28. 🟡 [MEDIUM] potential-bug

**File:** `exp/part_028_contrasts.py:686`

**Issue:** Division by len() result - potential ZeroDivisionError if empty

**Suggested fix:** Add zero-check before division: `if len(x) > 0:`

---

### 29. 🟡 [MEDIUM] python-bug

**File:** `exp/part_029_ablation.py:2199`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 30. 🟡 [MEDIUM] python-bug

**File:** `exp/part_029_ablation.py:648`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 31. 🟡 [MEDIUM] python-bug

**File:** `exp/part_029_ablation.py:1644`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 32. 🟡 [MEDIUM] python-bug

**File:** `exp/part_030_factorial.py:602`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 33. 🟡 [MEDIUM] python-bug

**File:** `exp/part_030_factorial.py:667`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 34. 🟡 [MEDIUM] python-bug

**File:** `exp/part_031_ablation_coverage.py:1416`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 35. 🟡 [MEDIUM] python-bug

**File:** `exp/part_032_baseline_adequacy.py:320`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 36. 🟡 [MEDIUM] python-bug

**File:** `exp/part_032_baseline_adequacy.py:428`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 37. 🟡 [MEDIUM] python-bug

**File:** `exp/part_032_baseline_adequacy.py:1336`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 38. 🟡 [MEDIUM] python-bug

**File:** `exp/part_032_baseline_adequacy.py:447`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 39. 🟡 [MEDIUM] python-bug

**File:** `exp/part_032_baseline_adequacy.py:569`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 40. 🟡 [MEDIUM] python-bug

**File:** `exp/part_032_baseline_adequacy.py:760`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 41. 🟡 [MEDIUM] python-bug

**File:** `exp/part_034_preregistration_schema.py:1240`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 42. 🟡 [MEDIUM] python-bug

**File:** `exp/part_035_preregistration_record.py:1955`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 43. 🟡 [MEDIUM] python-bug

**File:** `exp/part_036_checks.py:913`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 44. 🟡 [MEDIUM] python-bug

**File:** `exp/part_036_checks.py:1252`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 45. 🟡 [MEDIUM] python-bug

**File:** `exp/part_036_checks.py:891`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 46. 🟡 [MEDIUM] python-bug

**File:** `exp/part_036_checks.py:1258`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 47. 🟡 [MEDIUM] python-bug

**File:** `exp/part_036_checks.py:1267`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 48. 🟡 [MEDIUM] python-bug

**File:** `exp/part_036_checks.py:1962`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 49. 🟡 [MEDIUM] python-bug

**File:** `exp/part_040_run_audit.py:205`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 50. 🟡 [MEDIUM] python-bug

**File:** `exp/part_040_run_audit.py:230`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 51. 🟡 [MEDIUM] python-bug

**File:** `exp/part_040_run_audit.py:236`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 52. 🟡 [MEDIUM] python-bug

**File:** `exp/part_040_run_audit.py:244`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 53. 🟡 [MEDIUM] python-bug

**File:** `exp/part_040_run_audit.py:249`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 54. 🟡 [MEDIUM] python-bug

**File:** `exp/part_040_run_audit.py:249`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 55. 🟡 [MEDIUM] python-bug

**File:** `exp/part_040_run_audit.py:877`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 56. 🟡 [MEDIUM] python-bug

**File:** `exp/part_040_run_audit.py:916`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 57. 🟡 [MEDIUM] python-bug

**File:** `exp/part_040_run_audit.py:1070`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 58. 🟡 [MEDIUM] python-bug

**File:** `exp/part_040_run_audit.py:1037`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 59. 🟡 [MEDIUM] python-bug

**File:** `exp/part_040_run_audit.py:1113`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 60. 🟡 [MEDIUM] python-bug

**File:** `exp/part_044_pilot_power.py:1024`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 61. 🟡 [MEDIUM] python-bug

**File:** `exp/part_044_pilot_power.py:1188`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 62. 🟡 [MEDIUM] python-bug

**File:** `exp/part_045_design_plan.py:317`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 63. 🟡 [MEDIUM] python-bug

**File:** `exp/part_045_design_plan.py:360`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 64. 🟡 [MEDIUM] python-bug

**File:** `exp/part_047_baseline_tuning_provenance.py:1395`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 65. 🟡 [MEDIUM] python-bug

**File:** `exp/part_047_baseline_tuning_provenance.py:226`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 66. 🟡 [MEDIUM] python-bug

**File:** `exp/part_047_baseline_tuning_provenance.py:956`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 67. 🟡 [MEDIUM] python-bug

**File:** `exp/part_047_baseline_tuning_provenance.py:1265`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 68. 🟡 [MEDIUM] python-bug

**File:** `exp/part_047_baseline_tuning_provenance.py:117`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 69. 🟡 [MEDIUM] python-bug

**File:** `exp/part_047_baseline_tuning_provenance.py:851`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 70. 🟡 [MEDIUM] python-bug

**File:** `exp/part_047_baseline_tuning_provenance.py:1340`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 71. 🟡 [MEDIUM] python-bug

**File:** `exp/part_047_baseline_tuning_provenance.py:802`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 72. 🟡 [MEDIUM] python-bug

**File:** `exp/part_052_conclusion_cards.py:88`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 73. 🟡 [MEDIUM] python-bug

**File:** `exp/part_052_conclusion_cards.py:89`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 74. 🟡 [MEDIUM] potential-bug

**File:** `exp/part_054_negative_controls.py:189`

**Issue:** Division by len() result - potential ZeroDivisionError if empty

**Suggested fix:** Add zero-check before division: `if len(x) > 0:`

---

### 75. 🟡 [MEDIUM] potential-bug

**File:** `exp/part_054_negative_controls.py:190`

**Issue:** Division by len() result - potential ZeroDivisionError if empty

**Suggested fix:** Add zero-check before division: `if len(x) > 0:`

---

### 76. 🟡 [MEDIUM] potential-bug

**File:** `exp/part_054_negative_controls.py:261`

**Issue:** Division by len() result - potential ZeroDivisionError if empty

**Suggested fix:** Add zero-check before division: `if len(x) > 0:`

---

### 77. 🟡 [MEDIUM] potential-bug

**File:** `exp/part_054_negative_controls.py:438`

**Issue:** Division by len() result - potential ZeroDivisionError if empty

**Suggested fix:** Add zero-check before division: `if len(x) > 0:`

---

### 78. 🟡 [MEDIUM] potential-bug

**File:** `exp/part_054_negative_controls.py:439`

**Issue:** Division by len() result - potential ZeroDivisionError if empty

**Suggested fix:** Add zero-check before division: `if len(x) > 0:`

---

### 79. 🟡 [MEDIUM] potential-bug

**File:** `exp/part_054_negative_controls.py:114`

**Issue:** Division by len() result - potential ZeroDivisionError if empty

**Suggested fix:** Add zero-check before division: `if len(x) > 0:`

---

### 80. 🟡 [MEDIUM] potential-bug

**File:** `exp/part_054_negative_controls.py:116`

**Issue:** Division by len() result - potential ZeroDivisionError if empty

**Suggested fix:** Add zero-check before division: `if len(x) > 0:`

---

### 81. 🟡 [MEDIUM] potential-bug

**File:** `exp/part_054_negative_controls.py:96`

**Issue:** Division by len() result - potential ZeroDivisionError if empty

**Suggested fix:** Add zero-check before division: `if len(x) > 0:`

---

### 82. 🟡 [MEDIUM] potential-bug

**File:** `exp/part_054_negative_controls.py:97`

**Issue:** Division by len() result - potential ZeroDivisionError if empty

**Suggested fix:** Add zero-check before division: `if len(x) > 0:`

---

### 83. 🟡 [MEDIUM] potential-bug

**File:** `exp/part_054_negative_controls.py:116`

**Issue:** Division by len() result - potential ZeroDivisionError if empty

**Suggested fix:** Add zero-check before division: `if len(x) > 0:`

---

### 84. 🟡 [MEDIUM] potential-bug

**File:** `exp/part_055_sensitivity_analysis.py:312`

**Issue:** Division by len() result - potential ZeroDivisionError if empty

**Suggested fix:** Add zero-check before division: `if len(x) > 0:`

---

### 85. 🟡 [MEDIUM] potential-bug

**File:** `exp/part_055_sensitivity_analysis.py:131`

**Issue:** Division by len() result - potential ZeroDivisionError if empty

**Suggested fix:** Add zero-check before division: `if len(x) > 0:`

---

### 86. 🟡 [MEDIUM] potential-bug

**File:** `exp/part_056_enhanced_ablation.py:368`

**Issue:** Division by len() result - potential ZeroDivisionError if empty

**Suggested fix:** Add zero-check before division: `if len(x) > 0:`

---

### 87. 🟡 [MEDIUM] potential-bug

**File:** `exp/part_056_enhanced_ablation.py:391`

**Issue:** Division by len() result - potential ZeroDivisionError if empty

**Suggested fix:** Add zero-check before division: `if len(x) > 0:`

---

### 88. 🟡 [MEDIUM] potential-bug

**File:** `exp/part_058_cross_dataset.py:352`

**Issue:** Division by len() result - potential ZeroDivisionError if empty

**Suggested fix:** Add zero-check before division: `if len(x) > 0:`

---

### 89. 🟡 [MEDIUM] potential-bug

**File:** `exp/part_058_cross_dataset.py:353`

**Issue:** Division by len() result - potential ZeroDivisionError if empty

**Suggested fix:** Add zero-check before division: `if len(x) > 0:`

---

### 90. 🟡 [MEDIUM] potential-bug

**File:** `exp/part_058_cross_dataset.py:441`

**Issue:** Division by len() result - potential ZeroDivisionError if empty

**Suggested fix:** Add zero-check before division: `if len(x) > 0:`

---

### 91. 🟡 [MEDIUM] potential-bug

**File:** `exp/part_061_data_methodology.py:673`

**Issue:** Division by len() result - potential ZeroDivisionError if empty

**Suggested fix:** Add zero-check before division: `if len(x) > 0:`

---

### 92. 🟡 [MEDIUM] python-bug

**File:** `exp/part_062_design_readiness.py:997`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 93. 🟡 [MEDIUM] python-bug

**File:** `exp/part_062_design_readiness.py:732`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 94. 🟡 [MEDIUM] python-bug

**File:** `exp/part_062_design_readiness.py:756`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 95. 🟡 [MEDIUM] python-bug

**File:** `exp/analysisflow/part_000.py:600`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 96. 🟡 [MEDIUM] python-bug

**File:** `exp/analysisflow/part_000.py:558`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 97. 🟡 [MEDIUM] python-bug

**File:** `exp/analysisflow/part_000.py:571`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 98. 🟡 [MEDIUM] python-bug

**File:** `exp/analysisflow/part_000.py:502`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 99. 🟡 [MEDIUM] python-bug

**File:** `exp/analysisflow/part_000.py:561`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 100. 🟡 [MEDIUM] python-bug

**File:** `exp/analysisflow/part_000.py:775`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 101. 🟡 [MEDIUM] python-bug

**File:** `exp/mainflow/part_000.py:1179`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 102. 🟡 [MEDIUM] python-bug

**File:** `exp/mainflow/part_000.py:624`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 103. 🟡 [MEDIUM] python-bug

**File:** `exp/mainflow/part_000.py:1185`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 104. 🟡 [MEDIUM] python-bug

**File:** `exp/mainflow/part_000.py:1191`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

