from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path


def run_experiment_sweep(args: argparse.Namespace) -> None:
    """
    执行多随机种子 / 模式套件 / 全因子消融 / 基线调参套件，
    并输出受控变量检查 + Mean ± Std + 显著性检验 + 消融
    覆盖报告（基线调参套件输出调参报告）。
    """
    if args.suite_baseline_tuning:
        try:
            run_baseline_tuning_sweep(args)
        except ValueError as error:
            raise SystemExit(f"[design] {error}") from error
        return

    if getattr(args, "suite_cleaning_ablation", False):
        from .part_073_cleaning_ablation import (
            run_cleaning_ablation_suite,
        )

        try:
            run_cleaning_ablation_suite(args)
        except ValueError as error:
            raise SystemExit(f"[design] {error}") from error
        return

    _root = os.path.dirname(os.path.abspath(__file__))
    _paths = [os.path.join(_root, "exp", "mainflow", _name) for _name in _manifest.MAIN_PARTS]
    return run_isolated(_paths, globals(), _manifest.MAIN_OWNED, _manifest.MAIN_ENTRY, {})
