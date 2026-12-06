"""Window comparison functionality for SMELT-ISR experiments."""

# Import statements
from pathlib import Path
import math
import numpy as np

# ... (rest of the file) ...

def analyze_loss_differences(loss_differences):
    """Analyze loss differences between model runs."""
    # ... (function implementation) ...
    
    # Check if there are any valid loss differences
    if len(loss_differences) == 0:
        return {
            "status": "invalid_values",
            "reason": "窗口差值没有可用的有限均值",
        }
    
    n_windows = len(loss_differences)
    mean_diff = _mean(loss_differences)
    if mean_diff is None:
        return {
            "status": "invalid_values",
            "reason": "窗口差值没有可用的有限均值",
        }
    
    better_fraction = (
        sum(1 for value in loss_differences if value < 0.0)
        / n_windows
    )
    
    # ... (rest of function) ...