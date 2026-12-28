"""验证 `Config` 实例化与字段合法性的独立脚本。

用法：
    python scripts/validate_config.py

脚本用固定参数构造一次 `Config`（mode="B"）并调用 `Config.validate()`，
通过后打印 `Validation passed`。不修改任何运行时状态，不启动训练。
"""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp.part_000_config import Config  # noqa: E402


def build_config() -> Config:
    """构造用于验证的 `Config` 实例（mode="B"，固定原型规模参数）。"""
    return Config(
        vocab_size=256,
        seq_len=128,
        d_model=128,
        n_heads=4,
        n_layers=8,
        n_experts=8,
        expert_hidden=256,
        top_k=2,
        k1=2,
        k2=2,
        mode="B",
    )


def main() -> None:
    cfg = build_config()
    cfg.validate()
    print("Validation passed")


if __name__ == "__main__":
    main()
