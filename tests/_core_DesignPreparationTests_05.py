from _core_support import *
from _core_support import _load_experiment, _tiny_config
from _core_DesignPreparationTests_base import _DesignPreparationTestsBase


class DesignPreparationTestsPart6(_DesignPreparationTestsBase):
    """训练前显存可行性预检（--device-memory-gb / memory_feasibility）。"""

    def _memory_args(self, **overrides):
        values = {
            "batch_size": 2,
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
            "mode": "B",
            "dense_fnn_hidden": None,
            "balance_coef": 0.01,
            "residual_scale": 1.0,
            "residual_scaling": "paper",
            "device": "cpu",
            "device_memory_gb": None,
            "grad_checkpoint": False,
            "preregistration_record": None,
        }
        values.update(overrides)
        return argparse.Namespace(**values)

    def test_weight_and_optimizer_bytes_are_exact(self):
        # 参数/梯度/AdamW 状态按 fp32 精确计：params × (4+4+8)。
        # MoE 模式的参数量与 _analytic_param_counts + 两份嵌入
        # （token 共享 lm_head 一份 + 位置一份）一致。
        cfg = _tiny_config(mode="smelt")
        estimate = experiment.analytic_training_memory_bytes(
            cfg, 2, device_type="cpu", amp=False
        )
        counts = experiment._analytic_param_counts(cfg)
        expected_params = (
            counts["total"]
            + cfg.vocab_size * cfg.d_model
            + cfg.seq_len * cfg.d_model
        )
        self.assertEqual(estimate["params_total"], expected_params)
        self.assertEqual(
            estimate["param_bytes"]
            + estimate["grad_bytes"]
            + estimate["optimizer_bytes"],
            expected_params * 16,
        )
        self.assertGreater(estimate["activation_bytes"], 0)
        self.assertGreater(
            estimate["planning_bytes"],
            estimate["estimated_peak_bytes"],
        )

    def test_dense_mode_params_exclude_router_and_experts(self):
        # dense 无 MoE：参数里不能有 router/experts，FFN 用
        # effective_dense_fnn_hidden（默认 top_k × expert_hidden）。
        cfg = _tiny_config(mode="dense")
        estimate = experiment.analytic_training_memory_bytes(
            cfg, 1, device_type="cpu", amp=False
        )
        hidden = cfg.top_k * cfg.expert_hidden
        dim = cfg.d_model
        kv_dim = cfg.effective_n_kv_heads * (dim // cfg.n_heads)
        expected = cfg.n_layers * (
            2 * dim * dim + 2 * dim * kv_dim + 2 * dim
            + 3 * dim * hidden
        )
        expected += dim  # final norm
        expected += cfg.vocab_size * dim + cfg.seq_len * dim
        self.assertEqual(estimate["params_total"], expected)

    def test_activation_estimate_is_monotone_in_structure(self):
        # 结构单调性：seq_len/n_layers/n_experts 增加 → 估计不减；
        # B（分支化 Attention）的激活不小于 smelt（同参数量级）。
        base = experiment.analytic_training_memory_bytes(
            _tiny_config(seq_len=16), 2, device_type="cpu"
        )
        longer = experiment.analytic_training_memory_bytes(
            _tiny_config(seq_len=32), 2, device_type="cpu"
        )
        self.assertGreater(
            longer["activation_bytes"], base["activation_bytes"]
        )
        deeper = experiment.analytic_training_memory_bytes(
            _tiny_config(n_layers=8), 2, device_type="cpu"
        )
        self.assertGreater(
            deeper["activation_bytes"], base["activation_bytes"]
        )
        more_experts = experiment.analytic_training_memory_bytes(
            _tiny_config(n_experts=8), 2, device_type="cpu"
        )
        self.assertGreater(
            more_experts["activation_bytes"],
            base["activation_bytes"],
        )
        smelt = experiment.analytic_training_memory_bytes(
            _tiny_config(mode="smelt"), 2, device_type="cpu"
        )
        branch = experiment.analytic_training_memory_bytes(
            _tiny_config(mode="B"), 2, device_type="cpu"
        )
        self.assertEqual(
            branch["params_total"], smelt["params_total"]
        )
        self.assertGreater(
            branch["activation_bytes"], smelt["activation_bytes"]
        )

    def test_grad_checkpoint_reduces_activation_estimate(self):
        cfg = _tiny_config()
        plain = experiment.analytic_training_memory_bytes(
            cfg, 2, device_type="cpu", grad_checkpoint=False
        )
        checkpointed = experiment.analytic_training_memory_bytes(
            cfg, 2, device_type="cpu", grad_checkpoint=True
        )
        self.assertLess(
            checkpointed["activation_bytes"],
            plain["activation_bytes"],
        )
        self.assertTrue(checkpointed["grad_checkpoint"])

    def test_amp_halves_activation_estimate_on_cuda(self):
        # AMP 下激活按 2 字节/元素计（autocast bf16/fp16），logits
        # 恒按 fp32：估计应严格更小，但参数/梯度/优化器不变。
        cfg = _tiny_config()
        fp32 = experiment.analytic_training_memory_bytes(
            cfg, 2, device_type="cuda", amp=False
        )
        bf16 = experiment.analytic_training_memory_bytes(
            cfg, 2, device_type="cuda", amp=True
        )
        self.assertEqual(
            fp32["param_bytes"], bf16["param_bytes"]
        )
        self.assertEqual(
            fp32["optimizer_bytes"], bf16["optimizer_bytes"]
        )
        self.assertLess(
            bf16["activation_bytes"], fp32["activation_bytes"]
        )

    def test_report_flags_undersized_device_and_gate_blocks(self):
        # 声明 0.001 GiB（≈1 MiB）：估计必然超出 → within_budget
        # False、gate_enforced True，启动门给出错误；豁免后放行
        # 并在报告里留下 acknowledged 标记。
        plan = [{"mode": "B", "order_index": 0}]
        args = self._memory_args(device_memory_gb=0.001)
        report = experiment.memory_feasibility_report(args, plan)
        self.assertTrue(report["available"])
        self.assertEqual(report["available_source"], "cli")
        self.assertTrue(report["gate_enforced"])
        self.assertIs(report["within_budget"], False)
        self.assertEqual(report["binding_unit"], "B")
        design = {"training_budget": {"memory_feasibility": report}}
        error = experiment.design_memory_gate_error(design)
        self.assertIsNotNone(error)
        self.assertIn("--allow-over-memory-budget", error)
        self.assertIn("B", error)
        # 豁免：错误消失，豁免标记写回报告对象。
        self.assertIsNone(
            experiment.design_memory_gate_error(
                design, allow_over_budget=True
            )
        )
        self.assertTrue(
            design["training_budget"]["memory_feasibility"][
                "acknowledged_over_memory_budget"
            ]
        )
        # 充足显存：within_budget True，门不拦截。
        ok_report = experiment.memory_feasibility_report(
            self._memory_args(device_memory_gb=1024.0), plan
        )
        self.assertIs(ok_report["within_budget"], True)
        self.assertIsNone(
            experiment.design_memory_gate_error(
                {"training_budget": {"memory_feasibility": ok_report}}
            )
        )

    def test_gate_skips_when_no_enforceable_memory_source(self):
        # 无声明、CPU 设备：可用内存只能来自主机探测（信息字段）。
        # 即便 within_budget 为 False，门也不拦截（CPU RAM 受
        # overcommit 影响，硬门会误报）。
        plan = [{"mode": "B", "order_index": 0}]
        args = self._memory_args(device_memory_gb=None)
        report = experiment.memory_feasibility_report(args, plan)
        self.assertNotEqual(report["available_source"], "cli")
        if report["available_source"] == "host_probe":
            self.assertFalse(report["gate_enforced"])
            self.assertIsNone(
                experiment.design_memory_gate_error(
                    {
                        "training_budget": {
                            "memory_feasibility": report
                        }
                    }
                )
            )
        else:
            # 主机内存不可读的环境：available_source 为 None，
            # within_budget 必须为 None（无法判定就是不判定）。
            self.assertIsNone(report["available_source"])
            self.assertIsNone(report["within_budget"])

    def test_report_handles_empty_plan_and_bad_modes(self):
        # 空计划 / 未知 mode：available False、不崩溃、JSON 安全。
        args = self._memory_args(device_memory_gb=8.0)
        empty = experiment.memory_feasibility_report(args, [])
        self.assertFalse(empty["available"])
        self.assertIsNone(empty["binding_unit"])
        json.dumps(empty, allow_nan=False)
        broken = experiment.memory_feasibility_report(
            args, [{"mode": "no_such_mode", "order_index": 0}]
        )
        self.assertFalse(broken["available"])
        self.assertIsNotNone(broken["estimate_error"])

    def test_tuning_axis_units_are_reported_separately(self):
        # 基线调参容量轴：不同 dense_fnn_hidden 是不同处理单元，
        # 逐单元给出估计，binding_unit 取最吃显存的单元。
        plan = [
            {"mode": "dense", "dense_fnn_hidden": 16},
            {"mode": "dense", "dense_fnn_hidden": 64},
        ]
        args = self._memory_args(device_memory_gb=8.0)
        report = experiment.memory_feasibility_report(args, plan)
        self.assertEqual(
            sorted(report["per_unit"]),
            [
                "dense(dense_fnn_hidden=16)",
                "dense(dense_fnn_hidden=64)",
            ],
        )
        self.assertEqual(report["binding_unit"], "dense(dense_fnn_hidden=64)")
        self.assertGreater(
            report["per_unit"]["dense(dense_fnn_hidden=64)"][
                "planning_bytes"
            ],
            report["per_unit"]["dense(dense_fnn_hidden=16)"][
                "planning_bytes"
            ],
        )

    def test_design_plan_includes_memory_block_and_freezes_it(self):
        # memory_feasibility 写进 training_budget 并随 plan_id
        # 冻结：同一计划重复生成被接受；改 --device-memory-gb
        # 会改变指纹，被拒绝覆盖（= 换了一份设计）。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self._memory_args(
                device_memory_gb=8.0,
                seeds=[1, 2, 3],
                allow_underpowered=False,
                steps=10,
                run_order="randomized",
                run_order_seed=5,
            )
            args.batch_size = 2
            plan = experiment.build_sweep_plan(
                seeds=[1, 2, 3],
                modes=["A", "B"],
                ablation=False,
                balance_coef=0.01,
                default_mode="B",
            )
            ordered = experiment.order_sweep_plan(plan, "randomized", 5)
            design = experiment.write_design_plan(
                root, ordered, "randomized", 5, args
            )
            memory = design["training_budget"]["memory_feasibility"]
            self.assertEqual(
                memory["schema"], "smelt-isr/memory-feasibility/v1"
            )
            self.assertTrue(memory["available"])
            self.assertEqual(memory["available_source"], "cli")
            payload = json.loads(
                Path(design["path"]).read_text(encoding="utf-8")
            )
            self.assertIn("memory_feasibility", payload["training_budget"])
            # 同一份设计重复生成：接受（保留已冻结字节）。
            repeated = experiment.write_design_plan(
                root, ordered, "randomized", 5, args
            )
            self.assertEqual(repeated["plan_id"], design["plan_id"])
            # 改显存声明 = 换一份设计：拒绝覆盖。
            changed_args = argparse.Namespace(**vars(args))
            changed_args.device_memory_gb = 16.0
            with self.assertRaises(ValueError):
                experiment.write_design_plan(
                    root, ordered, "randomized", 5, changed_args
                )

    def test_preregistration_schema_accepts_device_memory_gb(self):
        payload = self._payload()
        payload["compute_budget"] = {
            "max_total_training_hours": 24,
            "device_memory_gb": 24,
        }
        self.assertIsNone(experiment.preregistration_schema_error(payload))
        payload["compute_budget"]["device_memory_gb"] = 0
        error = experiment.preregistration_schema_error(payload)
        self.assertIsNotNone(error)
        self.assertIn("device_memory_gb", error)
        payload["compute_budget"]["device_memory_gb"] = "large"
        error = experiment.preregistration_schema_error(payload)
        self.assertIsNotNone(error)
        payload["compute_budget"]["vram_hint"] = 8
        error = experiment.preregistration_schema_error(payload)
        self.assertIsNotNone(error)
        self.assertIn("未知字段", error)

    def test_print_design_summary_shows_memory_lines(self):
        design = {
            "planned_runs": 6,
            "order_scheme": "randomized",
            "order_seed": 5,
            "plan_id": "x" * 20,
            "path": "design.json",
            "training_budget": {
                "memory_feasibility": {
                    "schema": "smelt-isr/memory-feasibility/v1",
                    "available": True,
                    "binding_unit": "B",
                    "binding_planning_gib": 10.53,
                    "available_memory_gib": 8.0,
                    "available_source": "preregistration",
                    "safety_factor": 1.25,
                    "within_budget": False,
                }
            },
        }
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            experiment.print_design_summary(design)
        text = output.getvalue()
        self.assertIn("[design][memory]", text)
        self.assertIn("10.53 GiB", text)
        self.assertIn("preregistration", text)
        self.assertIn("[design][memory][warn]", text)
        self.assertIn("--allow-over-memory-budget", text)

    def test_print_design_summary_reports_unavailable_memory(self):
        design = {
            "planned_runs": 6,
            "order_scheme": "randomized",
            "order_seed": 5,
            "plan_id": "x" * 20,
            "path": "design.json",
            "training_budget": {
                "memory_feasibility": {
                    "schema": "smelt-isr/memory-feasibility/v1",
                    "available": False,
                }
            },
        }
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            experiment.print_design_summary(design)
        self.assertIn("[design][memory][warn]", output.getvalue())
        self.assertIn("没有可评估的处理单元", output.getvalue())
