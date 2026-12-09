"""Fast regression tests for the methodological fixes.

Run with: python -m unittest discover -s tests -v
"""

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
import sys
import tempfile
import types
import unittest
import warnings
from pathlib import Path
from unittest import mock

# Reproducibility: Set random seeds
import random
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
# torch 既是本套测试的运行前提（缺失则整体跳过），也需要在导入后
# 立即播种，保证测试内任何随机路径可复现。
try:
    import torch

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
except ImportError as error:  # pragma: no cover
    raise unittest.SkipTest(f"torch is required for these tests: {error}") from error


def _load_experiment():
    root = Path(__file__).resolve().parents[1]
    path = root / "experiment.py"
    # Add project root to sys.path so that ``import exp`` inside
    # experiment.py can resolve correctly when running from tests/.
    root_str = str(root)
    inserted = False
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
        inserted = True
    try:
        # Ensure module entry exists before executing code to avoid KeyError
        sys.modules["smelt_experiment"] = types.ModuleType("smelt_experiment")
        spec = importlib.util.spec_from_file_location("smelt_experiment", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["smelt_experiment"] = module
        spec.loader.exec_module(module)
    except Exception:
        if inserted:
            sys.path.remove(root_str)
        raise
    return module


experiment = _load_experiment()


def _tiny_config(**overrides):
    values = {
        "seq_len": 16,
        "d_model": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_layers": 4,
        "n_experts": 4,
        "expert_hidden": 16,
        "top_k": 2,
        "k1": 2,
        "k2": 2,
        "mode": "smelt",
    }
    values.update(overrides)
    return experiment.Config(**values)
