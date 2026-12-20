#!/usr/bin/env python3
"""
Minimal test case to verify memory estimation logic in SegmentAttentionMask._build_dense.
"""

import sys
import torch
from exp.part_001_paper import SegmentAttentionMask


def test_memory_estimation_issue():
    """
    Test that demonstrates potential memory estimation issue.
    The estimation uses `needed * 2.5` where `needed = batch * length * length`.
    This can cause false positives/negatives near the 1 GiB limit.
    """
    # Use batch=1, length=21000 to get needed = 1 * 21000 * 21000 = 441 million
    # needed * 2.5 = 1.1025 billion > 1 GiB (1 << 30), should trigger RuntimeError
    batch_size = 1
    seq_length = 21000

    # Create segment_ids tensor with shape [batch_size, seq_length]
    # Using random integers to simulate document IDs
    segment_ids = torch.randint(
        low=0, high=1000,  # arbitrary document IDs
        size=(batch_size, seq_length),
        dtype=torch.int64,
        device='cpu'
    )

    try:
        SegmentAttentionMask(segment_ids)
        print("ERROR: Expected RuntimeError but none was raised!")
        return False
    except RuntimeError as e:
        if "超过 1 GiB" in str(e) and "物化" in str(e):
            print("SUCCESS: RuntimeError correctly raised for memory estimation issue.")
            return True
        else:
            print(f"ERROR: Unexpected RuntimeError message: {e}")
            return False
    except Exception as e:
        print(f"ERROR: Unexpected exception: {e}")
        return False


def test_memory_estimation_safe():
    """
    Test that smaller sizes don't trigger the error (should be safe).
    """
    batch_size = 1
    seq_length = 1000  # needed = 1 * 1000 * 1000 = 1 million, needed * 2.5 = 2.5 million < 1 GiB

    segment_ids = torch.randint(
        low=0, high=1000,
        size=(batch_size, seq_length),
        dtype=torch.int64,
        device='cpu'
    )

    try:
        SegmentAttentionMask(segment_ids)
        print("SUCCESS: No error raised for safe size.")
        return True
    except Exception as e:
        print(f"ERROR: Unexpected exception for safe size: {e}")
        return False


if __name__ == "__main__":
    print("Testing memory estimation issue...")
    
    # Test the problematic case
    result1 = test_memory_estimation_issue()
    
    # Test the safe case
    result2 = test_memory_estimation_safe()
    
    if result1 and result2:
        print("\nAll tests passed.")
    else:
        print("\nSome tests failed.")
        sys.exit(1)