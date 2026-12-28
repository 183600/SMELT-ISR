"""设计-准备阶段新增工具的回归测试。

覆盖 docs/design_improvements.md 中本次落地的两个只读工具：

- ``scripts/device_allocation.py``（G2 多设备区组分配）：
  区组完整性（同一区组不拆分到多台设备）、确定性
  （同一计划 + 同一设备清单 + 同一 allocation-seed 得到同一
  ``allocation_id``）、负载/模式均衡审计、lpt 与 round_robin 的
  行为差异、verify 对错位运行 / 身份种类冲突 / 缺 environment /
  别名共用物理设备的检测、父目录展开与输入错误退出码；
- ``scripts/preregistration_registry.py``（G3 外部注册锚点）：
  stamp 对缺字段 / 全零占位 frozen_commit 的拒绝、锚点指纹与
  外部标识落盘、verify 的通过路径、文件篡改（语义改动与
  非 JSON 损坏两类）、``--expect-anchor-id`` 防锚点整体替换、
  local 锚点的 no_external_identifier 警告。

两个脚本均为纯标准库只读工具：不训练、不修改输入文件；
退出码口径 0 = 通过 / 1 = 核对失败 / 2 = 输入错误。

Run with: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar

_ROOT = Path(__file__).resolve().parents[1]

_DEVICE_ALLOCATION = _ROOT / "scripts" / "device_allocation.py"
_PREREG_REGISTRY = _ROOT / "scripts" / "preregistration_registry.py"


def _write_plan(path: Path, blocks: list[list[tuple[str, str]]]) -> None:
    """按区组 → [(label, mode)] 写一份最小 design_plan.json。"""
    runs = []
    order = 0
    for seed_index, members in enumerate(blocks):
        for label, mode in members:
            runs.append(
                {
                    "order_index": order,
                    "block": str(seed_index),
                    "position_in_block": len(runs) % max(len(members), 1),
                    "label": label,
                    "mode": mode,
                    "seed": 40 + seed_index,
                    "balance_coef": 0.01,
                }
            )
            order += 1
    path.write_text(
        json.dumps({"plan_id": "plan-0", "planned_runs": len(runs), "runs": runs}),
        encoding="utf-8",
    )


def _write_environment(
    run_dir: Path,
    *,
    uuid: str | None = None,
    hostname: str = "hostA",
    device_name: str = "NVIDIA A100",
) -> None:
    payload: dict[str, str] = {
        "hostname": hostname,
        "device_name": device_name,
        "device": "cuda:0",
    }
    if uuid is not None:
        payload["device_uuid"] = uuid
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "environment.json").write_text(json.dumps(payload), encoding="utf-8")


def _write_production_environment(
    run_dir: Path,
    *,
    uuid: str,
    hostname: str = "hostA",
    device_name: str = "NVIDIA A100",
) -> None:
    """写生产路径的 environment 快照（无 UUID/hostname）+ config 身份记录。"""
    environment = {
        "schema": "smelt-isr/environment/v1",
        "device": {"type": "cuda", "index": 0, "name": device_name},
        "packages": {"all": []},
    }
    config = {
        "run_metadata": {
            "hostname": hostname,
            "device_name": device_name,
            "device_uuid": uuid,
        }
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "environment.json").write_text(json.dumps(environment), encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")


class DeviceAllocationTests(unittest.TestCase):
    """allocate：区组完整性、确定性与均衡审计。"""

    def test_allocate_keeps_seed_block_on_one_device(self):
        # 区组 = 分配单元：同一种子的全部臂必须落在同一台设备，
        # 配对差值（同种子跨臂）因此不跨设备。
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "design_plan.json"
            _write_plan(
                plan,
                [[(f"{mode}_seed{s}", mode) for mode in ("smelt", "A", "B")] for s in range(6)],
            )
            out = Path(tmp) / "allocation.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_DEVICE_ALLOCATION),
                    "allocate",
                    "--from-plan",
                    str(plan),
                    "--devices",
                    "gpu0",
                    "gpu1",
                    "--allocation-seed",
                    "7",
                    "--out",
                    str(out),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema"], "smelt-isr/device-allocation/v1")
            self.assertEqual(payload["unit"], "seed_block")
            for block in payload["blocks"]:
                self.assertIn(block["device"], {"gpu0", "gpu1"})
            # 每个设备拿到的整区组：device_summary 的运行数 = 区组数 × 3
            for summary in payload["device_summary"]:
                self.assertEqual(summary["runs"], summary["blocks"] * 3)

    def test_allocate_is_deterministic_for_same_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "design_plan.json"
            _write_plan(
                plan,
                [[(f"{mode}_seed{s}", mode) for mode in ("smelt", "A", "B")] for s in range(4)],
            )
            ids = []
            for index in (0, 1):
                out = Path(tmp) / f"allocation_{index}.json"
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(_DEVICE_ALLOCATION),
                        "allocate",
                        "--from-plan",
                        str(plan),
                        "--devices",
                        "gpu0",
                        "gpu1",
                        "--allocation-seed",
                        "20261217",
                        "--out",
                        str(out),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=120,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                ids.append(json.loads(out.read_text(encoding="utf-8"))["allocation_id"])
            self.assertEqual(ids[0], ids[1])

    def test_allocate_lpt_balances_uneven_blocks(self):
        # 区组运行数不等（2/3/3/3）：lpt 应比 round_robin 更均衡，
        # 运行数极差更小。
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "design_plan.json"
            _write_plan(
                plan,
                [
                    [("a0", "smelt"), ("a1", "A")],
                    [("b0", "smelt"), ("b1", "A"), ("b2", "B")],
                    [("c0", "smelt"), ("c1", "A"), ("c2", "B")],
                    [("d0", "smelt"), ("d1", "A"), ("d2", "B")],
                ],
            )
            imbalances = {}
            for strategy in ("round_robin", "lpt"):
                out = Path(tmp) / f"{strategy}.json"
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(_DEVICE_ALLOCATION),
                        "allocate",
                        "--from-plan",
                        str(plan),
                        "--devices",
                        "gpu0",
                        "gpu1",
                        "--strategy",
                        strategy,
                        "--allocation-seed",
                        "3",
                        "--out",
                        str(out),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=120,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                balance = json.loads(out.read_text(encoding="utf-8"))["balance"]
                imbalances[strategy] = balance["run_count_max_imbalance"]
            self.assertLessEqual(imbalances["lpt"], imbalances["round_robin"])

    def test_allocate_reports_unavoidable_divisibility(self):
        # 5 个区组（每区组 3 个运行）分 3 台设备：逐设备运行数只能是
        # 3 的倍数（3/6/9），极差 ≤3 不可再降；balanced=false，同时
        # divisibility 的下界要说明「任何分配都躲不开」。
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "design_plan.json"
            _write_plan(
                plan,
                [[(f"{mode}_seed{s}", mode) for mode in ("smelt", "A", "B")] for s in range(5)],
            )
            out = Path(tmp) / "allocation.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_DEVICE_ALLOCATION),
                    "allocate",
                    "--from-plan",
                    str(plan),
                    "--devices",
                    "gpu0",
                    "gpu1",
                    "gpu2",
                    "--allocation-seed",
                    "7",
                    "--out",
                    str(out),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertFalse(payload["balance"]["balanced"])
            divisibility = payload["balance"]["divisibility"]
            self.assertTrue(divisibility["computed"])
            self.assertEqual(divisibility["run_imbalance_lower_bound"], 3)
            # 每个模式只有 5 个区组，分 3 台设备极差下界是 1。
            for bound in divisibility["mode_imbalance_lower_bound"].values():
                self.assertEqual(bound, 1)

    def test_allocate_rejects_duplicate_devices_and_bad_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "design_plan.json"
            _write_plan(plan, [[("x0", "smelt")]])
            duplicate = subprocess.run(
                [
                    sys.executable,
                    str(_DEVICE_ALLOCATION),
                    "allocate",
                    "--from-plan",
                    str(plan),
                    "--devices",
                    "gpu0",
                    "gpu0",
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(duplicate.returncode, 2)
            broken = Path(tmp) / "broken.json"
            broken.write_text("{}", encoding="utf-8")
            missing_runs = subprocess.run(
                [
                    sys.executable,
                    str(_DEVICE_ALLOCATION),
                    "allocate",
                    "--from-plan",
                    str(broken),
                    "--devices",
                    "gpu0",
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(missing_runs.returncode, 2)


class DeviceAllocationVerifyTests(unittest.TestCase):
    """verify：实际设备身份与计划分配的一致性核对。"""

    def _allocate(self, tmp: str) -> tuple[Path, list[dict]]:
        plan = Path(tmp) / "design_plan.json"
        blocks = [[(f"{mode}_seed{s}", mode) for mode in ("smelt", "A")] for s in range(4)]
        _write_plan(plan, blocks)
        out = Path(tmp) / "allocation.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(_DEVICE_ALLOCATION),
                "allocate",
                "--from-plan",
                str(plan),
                "--devices",
                "gpu0",
                "gpu1",
                "--allocation-seed",
                "11",
                "--out",
                str(out),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(out.read_text(encoding="utf-8"))
        return out, payload["blocks"]

    def test_verify_passes_when_identity_matches_allocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            allocation, blocks = self._allocate(tmp)
            uuids = {"gpu0": "GPU-aaa", "gpu1": "GPU-bbb"}
            for block in blocks:
                for label in block["labels"]:
                    _write_environment(
                        Path(tmp) / label,
                        uuid=uuids[str(block["device"])],
                    )
            out = Path(tmp) / "verify.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_DEVICE_ALLOCATION),
                    "verify",
                    "--allocation",
                    str(allocation),
                    "--runs",
                    tmp,
                    "--out",
                    str(out),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(report["ok"])
            self.assertEqual(report["problems"], [])
            self.assertEqual(report["verified_labels"], report["planned_labels"])

    def test_verify_uses_config_metadata_for_production_environment_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            allocation, blocks = self._allocate(tmp)
            uuids = {"gpu0": "GPU-aaa", "gpu1": "GPU-bbb"}
            for block in blocks:
                for label in block["labels"]:
                    _write_production_environment(
                        Path(tmp) / label,
                        uuid=uuids[str(block["device"])],
                    )
            out = Path(tmp) / "verify.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_DEVICE_ALLOCATION),
                    "verify",
                    "--allocation",
                    str(allocation),
                    "--runs",
                    tmp,
                    "--out",
                    str(out),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(report["ok"], report["problems"])

    def test_verify_detects_misplaced_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            allocation, blocks = self._allocate(tmp)
            uuids = {"gpu0": "GPU-aaa", "gpu1": "GPU-bbb"}
            for block in blocks:
                for label in block["labels"]:
                    _write_environment(
                        Path(tmp) / label,
                        uuid=uuids[str(block["device"])],
                    )
            # 把第一个 label 的运行挪到另一台物理设备。
            misplaced = blocks[0]["labels"][0]
            wrong_uuid = "GPU-bbb" if blocks[0]["device"] == "gpu0" else "GPU-aaa"
            _write_environment(Path(tmp) / misplaced, uuid=wrong_uuid)
            out = Path(tmp) / "verify.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_DEVICE_ALLOCATION),
                    "verify",
                    "--allocation",
                    str(allocation),
                    "--runs",
                    tmp,
                    "--out",
                    str(out),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 1)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertFalse(report["ok"])
            reasons = [(problem.get("label"), problem["reason"]) for problem in report["problems"]]
            self.assertIn((misplaced, "device_mismatch"), reasons)

    def test_verify_flags_identity_kind_conflict(self):
        # 多数派有物理 UUID、个别运行只有主机名：无法确认是同一
        # 物理设备，按保守口径单独点名而不是放行。
        with tempfile.TemporaryDirectory() as tmp:
            allocation, blocks = self._allocate(tmp)
            uuids = {"gpu0": "GPU-aaa", "gpu1": "GPU-bbb"}
            for block in blocks:
                for label in block["labels"]:
                    _write_environment(
                        Path(tmp) / label,
                        uuid=uuids[str(block["device"])],
                    )
            ambiguous = blocks[0]["labels"][0]
            _write_environment(Path(tmp) / ambiguous, uuid=None)
            out = Path(tmp) / "verify.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_DEVICE_ALLOCATION),
                    "verify",
                    "--allocation",
                    str(allocation),
                    "--runs",
                    tmp,
                    "--out",
                    str(out),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 1)
            report = json.loads(out.read_text(encoding="utf-8"))
            reasons = [problem["reason"] for problem in report["problems"]]
            self.assertIn("identity_kind_conflict", reasons)

    def test_verify_reports_missing_environment_and_shared_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            allocation, blocks = self._allocate(tmp)
            uuids = {"gpu0": "GPU-aaa", "gpu1": "GPU-bbb"}
            for block in blocks:
                for label in block["labels"]:
                    _write_environment(
                        Path(tmp) / label,
                        uuid=uuids[str(block["device"])],
                    )
            # 两个别名的多数派身份变成同一物理 GPU：别名与物理设备
            # 不再一一对应，按别名审计设备平衡会失真。再留一个运行
            # 缺 environment.json。
            for block in blocks:
                for label in block["labels"]:
                    _write_environment(
                        Path(tmp) / label,
                        uuid="GPU-shared",
                        hostname="hostB",
                    )
            (Path(tmp) / blocks[2]["labels"][0] / "environment.json").unlink()
            out = Path(tmp) / "verify.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_DEVICE_ALLOCATION),
                    "verify",
                    "--allocation",
                    str(allocation),
                    "--runs",
                    tmp,
                    "--out",
                    str(out),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 1)
            report = json.loads(out.read_text(encoding="utf-8"))
            reasons = [problem["reason"] for problem in report["problems"]]
            self.assertIn("identity_shared_across_aliases", reasons)
            self.assertIn("missing_environment", reasons)

    def test_verify_requires_matching_labels_in_parent_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            allocation, blocks = self._allocate(tmp)
            uuids = {"gpu0": "GPU-aaa", "gpu1": "GPU-bbb"}
            for block in blocks:
                for label in block["labels"]:
                    _write_environment(
                        Path(tmp) / label,
                        uuid=uuids[str(block["device"])],
                    )
            empty = Path(tmp) / "empty_root"
            empty.mkdir()
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_DEVICE_ALLOCATION),
                    "verify",
                    "--allocation",
                    str(allocation),
                    "--runs",
                    str(empty),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 2)


class PreregistrationRegistryStampTests(unittest.TestCase):
    """stamp：锚点生成与冻结前置条件。"""

    _PREREG: ClassVar[dict[str, str]] = {
        "study_id": "smelt-isr-test-registry",
        "frozen_commit": "309a97dbbe0c827748114d96336f5e4d21a9d8ec",
        "primary_metric": "val_loss_at_common_step",
    }

    def _write_prereg(self, path: Path, **overrides) -> None:
        payload = dict(self._PREREG)
        payload.update(overrides)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def test_stamp_writes_anchor_and_external_identifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            prereg = Path(tmp) / "preregistration.json"
            self._write_prereg(prereg)
            out = Path(tmp) / "registry.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_PREREG_REGISTRY),
                    "stamp",
                    "--preregistration",
                    str(prereg),
                    "--identifier",
                    "10.5281/zenodo.TEST",
                    "--out",
                    str(out),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            anchor = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(anchor["schema"], "smelt-isr/preregistration-registry/v1")
            self.assertEqual(anchor["registry"]["kind"], "external")
            self.assertEqual(
                anchor["file_sha256"],
                subprocess.run(
                    ["sha256sum", str(prereg)],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=60,
                ).stdout.split()[0],
            )
            self.assertIn("T", anchor["stamped_utc"])

    def test_stamp_without_identifier_warns_local(self):
        with tempfile.TemporaryDirectory() as tmp:
            prereg = Path(tmp) / "preregistration.json"
            self._write_prereg(prereg)
            out = Path(tmp) / "registry.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_PREREG_REGISTRY),
                    "stamp",
                    "--preregistration",
                    str(prereg),
                    "--out",
                    str(out),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("[registry][warn]", proc.stderr)
            anchor = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(anchor["registry"]["kind"], "local")

    def test_stamp_rejects_missing_or_placeholder_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            prereg = Path(tmp) / "preregistration.json"
            self._write_prereg(prereg, frozen_commit="0000000000000000")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_PREREG_REGISTRY),
                    "stamp",
                    "--preregistration",
                    str(prereg),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 2)
            self._write_prereg(prereg, frozen_commit="")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_PREREG_REGISTRY),
                    "stamp",
                    "--preregistration",
                    str(prereg),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 2)


class PreregistrationRegistryVerifyTests(unittest.TestCase):
    """verify：锚点与文件的一致性核对。"""

    def _stamp(self, tmp: str) -> tuple[Path, Path]:
        prereg = Path(tmp) / "preregistration.json"
        prereg.write_text(
            json.dumps(
                {
                    "study_id": "smelt-isr-test-registry",
                    "frozen_commit": "309a97dbbe0c827748114d96336f5e4d21a9d8ec",
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        registry = Path(tmp) / "registry.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(_PREREG_REGISTRY),
                "stamp",
                "--preregistration",
                str(prereg),
                "--identifier",
                "10.5281/zenodo.TEST",
                "--out",
                str(registry),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return prereg, registry

    def test_verify_passes_for_untouched_preregistration(self):
        with tempfile.TemporaryDirectory() as tmp:
            prereg, registry = self._stamp(tmp)
            out = Path(tmp) / "verify.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_PREREG_REGISTRY),
                    "verify",
                    "--preregistration",
                    str(prereg),
                    "--registry",
                    str(registry),
                    "--out",
                    str(out),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(report["ok"])
            self.assertEqual(report["problems"], [])
            self.assertEqual(report["registry_kind"], "external")

    def test_verify_detects_semantic_change_after_stamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            prereg, registry = self._stamp(tmp)
            payload = json.loads(prereg.read_text(encoding="utf-8"))
            payload["min_effect"] = 0.02
            prereg.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            out = Path(tmp) / "verify.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_PREREG_REGISTRY),
                    "verify",
                    "--preregistration",
                    str(prereg),
                    "--registry",
                    str(registry),
                    "--out",
                    str(out),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 1)
            report = json.loads(out.read_text(encoding="utf-8"))
            reasons = [problem["reason"] for problem in report["problems"]]
            self.assertIn("file_changed_since_stamp", reasons)

    def test_verify_flags_corrupted_file_as_changed(self):
        # 盖章后文件不再是合法 JSON：同样按「盖章后被改动」处理
        # （退出码 1），而不是输入错误（退出码 2）。
        with tempfile.TemporaryDirectory() as tmp:
            prereg, registry = self._stamp(tmp)
            prereg.write_text("{broken", encoding="utf-8")
            out = Path(tmp) / "verify.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_PREREG_REGISTRY),
                    "verify",
                    "--preregistration",
                    str(prereg),
                    "--registry",
                    str(registry),
                    "--out",
                    str(out),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 1)
            report = json.loads(out.read_text(encoding="utf-8"))
            reasons = [problem["reason"] for problem in report["problems"]]
            self.assertIn("file_changed_since_stamp", reasons)

    def _verify_registry(self, prereg: Path, registry: Path) -> tuple[int, str, list[str]]:
        out = registry.parent / "verify.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(_PREREG_REGISTRY),
                "verify",
                "--preregistration",
                str(prereg),
                "--registry",
                str(registry),
                "--out",
                str(out),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        reasons: list[str] = []
        if out.exists():
            report = json.loads(out.read_text(encoding="utf-8"))
            reasons = [str(problem["reason"]) for problem in report["problems"]]
        return proc.returncode, proc.stderr, reasons

    def test_verify_rejects_registry_with_deleted_anchor_id(self):
        # 删除 anchor_id 不能让核对跳过锚点完整性并放行被改写的时间戳。
        with tempfile.TemporaryDirectory() as tmp:
            prereg, registry = self._stamp(tmp)
            anchor = json.loads(registry.read_text(encoding="utf-8"))
            anchor.pop("anchor_id")
            anchor["stamped_utc"] = "2020-01-01T00:00:00+00:00"
            registry.write_text(json.dumps(anchor, ensure_ascii=False, indent=2), encoding="utf-8")
            code, stderr, reasons = self._verify_registry(prereg, registry)
            self.assertEqual(code, 1, stderr)
            self.assertIn("anchor_integrity", reasons)

    def test_verify_reports_missing_preregistration_without_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            prereg, registry = self._stamp(tmp)
            prereg.unlink()
            code, stderr, reasons = self._verify_registry(prereg, registry)
            self.assertEqual(code, 1, stderr)
            self.assertNotIn("Traceback", stderr)
            self.assertIn("file_changed_since_stamp", reasons)

    def test_stamp_rejects_uniform_character_commit(self):
        # 全同字符（如 ffffffff…）与全零一样是「尚未冻结」的占位符。
        with tempfile.TemporaryDirectory() as tmp:
            prereg = Path(tmp) / "preregistration.json"
            prereg.write_text(
                json.dumps(
                    {
                        "study_id": "smelt-isr-test-registry",
                        "frozen_commit": "f" * 40,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_PREREG_REGISTRY),
                    "stamp",
                    "--preregistration",
                    str(prereg),
                    "--out",
                    str(Path(tmp) / "registry.json"),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("占位符", proc.stderr)

    def test_verify_expect_anchor_id_blocks_registry_swap(self):
        with tempfile.TemporaryDirectory() as tmp:
            prereg, registry = self._stamp(tmp)
            anchor_id = json.loads(registry.read_text(encoding="utf-8"))["anchor_id"]
            out = Path(tmp) / "verify_ok.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_PREREG_REGISTRY),
                    "verify",
                    "--preregistration",
                    str(prereg),
                    "--registry",
                    str(registry),
                    "--expect-anchor-id",
                    anchor_id,
                    "--out",
                    str(out),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            mismatch = Path(tmp) / "verify_bad.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_PREREG_REGISTRY),
                    "verify",
                    "--preregistration",
                    str(prereg),
                    "--registry",
                    str(registry),
                    "--expect-anchor-id",
                    "deadbeef",
                    "--out",
                    str(mismatch),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 1)
            report = json.loads(mismatch.read_text(encoding="utf-8"))
            reasons = [problem["reason"] for problem in report["problems"]]
            self.assertIn("anchor_id_mismatch", reasons)

    def test_verify_local_anchor_warns_about_self_attestation(self):
        with tempfile.TemporaryDirectory() as tmp:
            prereg = Path(tmp) / "preregistration.json"
            prereg.write_text(
                json.dumps(
                    {
                        "study_id": "smelt-isr-test-registry",
                        "frozen_commit": "309a97dbbe0c827748114d96336f5e4d21a9d8ec",
                    }
                ),
                encoding="utf-8",
            )
            registry = Path(tmp) / "registry.json"
            subprocess.run(
                [
                    sys.executable,
                    str(_PREREG_REGISTRY),
                    "stamp",
                    "--preregistration",
                    str(prereg),
                    "--out",
                    str(registry),
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=120,
            )
            out = Path(tmp) / "verify.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_PREREG_REGISTRY),
                    "verify",
                    "--preregistration",
                    str(prereg),
                    "--registry",
                    str(registry),
                    "--out",
                    str(out),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(report["ok"])
            self.assertEqual(report["registry_kind"], "local")
            self.assertIn(
                "no_external_identifier",
                [warning["reason"] for warning in report["warnings"]],
            )
