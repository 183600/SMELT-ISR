"""Backward-compatible entry point for the SMELT-ISR experiment package."""

from __future__ import annotations

import sys as _sys
import types as _types

import exp as _exp

# NOTE: Module-level seed setting removed to prevent silent RNG state
# reset on import. The centralized seed is set once by the experiment
# entry point (set_seed(args.seed)); all stochastic paths use local
# torch.Generator().manual_seed(...) and are unaffected.


class _CompatModule(_types.ModuleType):
    """Expose the package namespace while keeping live attribute updates."""

    def __getattr__(self, name: str) -> object:
        try:
            return getattr(_exp, name)
        except AttributeError:
            raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}") from None

    def __setattr__(self, name: str, value: object) -> None:
        if name.startswith("__") and name.endswith("__"):
            super().__setattr__(name, value)
        else:
            setattr(_exp, name, value)

    def __delattr__(self, name: str) -> None:
        if name.startswith("__") and name.endswith("__"):
            super().__delattr__(name)
        else:
            delattr(_exp, name)

    def __dir__(self) -> list[str]:
        return sorted(set(super().__dir__()) | set(dir(_exp)))


_sys.modules[__name__].__class__ = _CompatModule


if __name__ == "__main__":
    if "--self-test" in _sys.argv:
        _exp.run_self_test()  # type: ignore[attr-defined]
    else:
        _exp.main()
