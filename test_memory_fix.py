#!/usr/bin/env python3
"""
Test script to verify the memory estimation fix in SegmentAttentionMask.
"""

import torch
from exp.part_001_paper import SegmentAttentionMask


def test_memory_estimation():
    """Test that the memory estimation is more accurate and configurable."""
    
    # Test 1: Small size should work
    print("Test 1: Small size (batch=1, length=1000)")
    segment_ids_small = torch.randint(0, 1000, (1, 1000), dtype=torch.int64)
    try:
        SegmentAttentionMask(segment_ids_small)
        print("✓ Small size test passed")
    except Exception as e:
        print(f"✗ Small size test failed: {e}")
        return False
    
    # Test 2: Large size should trigger error (but with better error message)
    print("\nTest 2: Large size (batch=1, length=21000)")
    segment_ids_large = torch.randint(0, 1000, (1, 21000), dtype=torch.int64)
    try:
        SegmentAttentionMask(segment_ids_large)
        print("✗ Large size test failed - should have raised RuntimeError")
        return False
    except RuntimeError as e:
        if "超过 1 GiB" in str(e) and "物化" in str(e):
            print("✓ Large size test passed - correct error raised")
        else:
            print(f"✗ Large size test failed - unexpected error message: {e}")
            return False
    except Exception as e:
        print(f"✗ Large size test failed - unexpected exception: {e}")
        return False
    
    # Test 3: Custom memory limit should work
    print("\nTest 3: Custom memory limit (100 MB)")
    segment_ids_custom = torch.randint(0, 1000, (1, 1000), dtype=torch.int64)
    try:
        SegmentAttentionMask(segment_ids_custom, memory_limit_bytes=100 * 1024 * 1024)
        print("✓ Custom memory limit test passed")
    except Exception as e:
        print(f"✗ Custom memory limit test failed: {e}")
        return False
    
    print("\n✓ All tests passed!")
    return True


if __name__ == "__main__":
    test_memory_estimation()