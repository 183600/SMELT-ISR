"""Shared execution helper for source parts produced by the refactor."""

from __future__ import annotations

from pathlib import Path

# NOTE: Module-level seed setting removed to prevent silent RNG state
# reset on import. Use the centralized seed function at the experiment
# entry point instead (e.g., repro.set_all_seeds / seed_everything).


class _ReturnSignal(Exception):
    """Internal signal used to emulate ``return`` across split parts."""

    def __init__(self, value: object = None) -> None:
        super().__init__("split return")
        self.value = value


class _IsolatedNamespace(dict[str, object]):
    """A function-local namespace that reads live module globals.

    Names assigned by the original function (``owned``) stay in this dict.
    Every other lookup falls back to the original module globals, so state
    mutated by helpers (seed manifests, caches, environment snapshots) is seen
    exactly as before the split.  Explicit writes through ``globals()`` to a
    non-owned name are redirected back to the module globals.
    """

    def __init__(self, base: dict[str, object], owned: set[str]) -> None:
        super().__init__()
        self._base: dict[str, object] = base
        self._owned: set[str] = set(owned)
        self._owned.update({"_SC_BASE", "_SC_RETURN"})
        self._loading: bool = True
        self["__name__"] = "exp._isolated"
        self["_SC_BASE"] = base
        self["_SC_RETURN"] = _ReturnSignal

    def __missing__(self, key: str) -> object:
        return self._base[key]

    def __setitem__(self, key: str, value: object) -> None:
        if self._loading or key in self._owned or key.startswith("__") or key.startswith("_SC_"):
            dict.__setitem__(self, key, value)
        else:
            # Explicit ``globals()[...] = ...`` writes must reach the module,
            # because called helpers read their own global namespace.
            self._base[key] = value

    def finish_loading(self) -> None:
        self._loading = False


class _CompileError(RuntimeError):
    def __init__(self, path: str):
        super().__init__(f"Failed to compile experiment part {path!r}")


class _ExecuteError(RuntimeError):
    def __init__(self, path: str):
        super().__init__(f"Failed to execute experiment part {path!r}")


def _read(path: str) -> str:
    with Path(path).open(encoding="utf-8") as handle:
        return handle.read()


def run_isolated(
    part_paths: list[str],
    base_globals: dict[str, object],
    owned_names: set[str],
    entry_calls: list[str],
    initial: dict[str, object] | None = None,
) -> object | None:
    """Execute ``entry_calls`` in a fresh namespace for one invocation."""

    namespace = _IsolatedNamespace(base_globals, owned_names)
    for path in part_paths:
        absolute = str(Path(path).resolve())
        namespace["__file__"] = absolute
        try:
            code = compile(_read(absolute), absolute, "exec")
        except SyntaxError as exc:
            raise _CompileError(absolute) from exc
        try:
            # nosec B102: exec() is used intentionally to execute experiment
            # parts from local project files only, never from user input.
            exec(code, namespace)  # nosec B102
        except Exception as exc:
            raise _ExecuteError(absolute) from exc
    namespace.finish_loading()

    # exec 循环会把 __file__ 留在最后一个 part 路径，恢复为 base
    # 入口脚本路径，使 selfcheck / mainflow 的入口身份断言（如
    # script_sha256 与 experiment.py 逐位核对）使用正确的文件。
    base_file = namespace._base.get("__file__")
    if base_file is not None:
        namespace["__file__"] = base_file

    if initial:
        for key, value in initial.items():
            namespace[key] = value

    try:
        for name in entry_calls:
            namespace[name]()  # type: ignore[operator]
    except _ReturnSignal as signal:
        return signal.value
    return None
