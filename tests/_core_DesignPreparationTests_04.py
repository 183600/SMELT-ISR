from _core_support import *
from _core_support import _load_experiment, _tiny_config
from _core_DesignPreparationTests_base import _DesignPreparationTestsBase


class DesignPreparationTestsPart5(_DesignPreparationTestsBase):
    """设计阶段蒙特卡洛验证（--design-simulate）。"""

    def _power(self, **overrides):
        values = {
            "expected_seed_sd_relative": 0.005,
            "target_power": 0.8,
            "alpha": 0.05,
            "planned_comparisons": 3,
            "expected_attrition_rate": 0.0,
        }
        values.update(overrides)
        return values

    def test_holm_step_down_matches_textbook_thresholds(self):
        # 经典 Holm 序列：p=[0.01, 0.03, 0.049]，m=3、alpha=0.05
        # 时阈值依次为 0.05/3≈0.0167、0.05/2=0.025、0.05：最小 p
        # 拒绝；p=0.03 > 0.025 在第二步停止——p=0.049 虽然本可通过
        # 第三步阈值 0.05，但 step-down 在第一个不满足的成员处
        # 停止，不能回头。
        rejected = experiment._holm_rejections(
            [0.01, 0.03, 0.049], 0.05
        )
        self.assertEqual(rejected, [True, False, False])
        # 全部 p 都很小：全部拒绝。
        self.assertEqual(
            experiment._holm_rejections([0.001, 0.002, 0.003], 0.05),
            [True, True, True],
        )
        # 全部 p 都很大：全部不拒绝。
        self.assertEqual(
            experiment._holm_rejections([0.5, 0.6, 0.7], 0.05),
            [False, False, False],
        )
        # p 不可计算的成员永不拒绝（按 +∞ 排序在最后），其余
        # 成员按完整家族阈值继续 step-down。
        self.assertEqual(
            experiment._holm_rejections([None, 0.001, 0.001], 0.05),
            [False, True, True],
        )

    def test_design_simulation_power_matches_analytic(self):
        # 充足设计：n=10、sd=0.5%、m=3、min_effect=1%。解析功效
        # 应接近 1；模拟的单效应经验功效与解析值之差必须落在
        # 容差内，零假设 FWER 必须被控制在 alpha 之内。
        power = self._power()
        plan = experiment.preregistration_power_plan(power, 0.01, 10, 3)
        self.assertTrue(plan["adequate"])
        simulation = experiment.run_design_simulation(
            plan,
            0.01,
            10,
            3,
            contrast_types=["pairwise"],
            n_simulations=1000,
            rng_seed=7,
        )
        self.assertTrue(simulation["available"])
        self.assertTrue(simulation["simulation_consistent"])
        entry = simulation["contrast_simulation"]["pairwise"]
        self.assertGreaterEqual(
            entry["power_single_effect_empirical"],
            entry["analytic_power_at_min_effect"] - 0.05,
        )
        self.assertLessEqual(
            entry["null_fwer_empirical"],
            entry["fwer_bound_empirical"],
        )
        # 同一种子必须复现同一模拟；换种子允许微小漂移但不能
        # 翻转一致性判定。
        repeated = experiment.run_design_simulation(
            plan,
            0.01,
            10,
            3,
            contrast_types=["pairwise"],
            n_simulations=1000,
            rng_seed=7,
        )
        self.assertEqual(
            repeated["contrast_simulation"]["pairwise"][
                "power_single_effect_empirical"
            ],
            entry["power_single_effect_empirical"],
        )

    def test_design_simulation_flags_underpowered_design(self):
        # 功效不足设计：n=3、sd=2%、min_effect=1%。经验功效必须
        # 明显低于目标，且经验 MDE 应大于最小效应——设计阶段就
        # 能看到「跑下去也检不出」，而不是等分析阶段解释。
        power = self._power(
            expected_seed_sd_relative=0.02,
            underpowered_acknowledged=True,
            justification="test",
        )
        plan = experiment.preregistration_power_plan(power, 0.01, 3, 3)
        self.assertFalse(plan["adequate"])
        simulation = experiment.run_design_simulation(
            plan,
            0.01,
            3,
            3,
            contrast_types=["pairwise"],
            n_simulations=1000,
            rng_seed=11,
        )
        entry = simulation["contrast_simulation"]["pairwise"]
        self.assertLess(
            entry["power_single_effect_empirical"], 0.8
        )
        mde = entry["empirical_mde_relative"]
        self.assertIsNotNone(mde)
        self.assertGreater(mde, 0.01)

    def test_design_simulation_attrition_reduces_power(self):
        # 随机脱落用 Binomial 建模：脱落率 30% 的经验功效必须
        # 系统性低于无脱落设计——解析 floor 口径之外的随机性
        # 也被模拟捕捉。
        def _single_power(attrition):
            power = self._power(expected_attrition_rate=attrition)
            plan = experiment.preregistration_power_plan(
                power, 0.01, 10, 3
            )
            simulation = experiment.run_design_simulation(
                plan,
                0.01,
                10,
                3,
                contrast_types=["pairwise"],
                n_simulations=800,
                rng_seed=23,
            )
            return simulation["contrast_simulation"]["pairwise"][
                "power_single_effect_empirical"
            ]

        self.assertGreater(
            _single_power(0.0) - _single_power(0.3), 0.02
        )

    def test_design_simulation_interaction_is_harder_than_pairwise(self):
        # 交互方差是两两对比的 2 倍：同一声明先验下，交互的
        # 经验功效必须低于两两对比，经验 MDE 更大——与解析
        # 口径（binding_contrast=interaction）方向一致。
        power = self._power()
        plan = experiment.preregistration_power_plan(
            power, 0.01, 8, 3, contrast_types=["pairwise", "interaction"]
        )
        simulation = experiment.run_design_simulation(
            plan,
            0.01,
            8,
            3,
            contrast_types=["pairwise", "interaction"],
            n_simulations=800,
            rng_seed=31,
        )
        pairwise_entry = simulation["contrast_simulation"]["pairwise"]
        interaction_entry = simulation["contrast_simulation"][
            "interaction"
        ]
        self.assertGreater(
            pairwise_entry["power_single_effect_empirical"],
            interaction_entry["power_single_effect_empirical"],
        )
        self.assertEqual(simulation["binding_contrast"], "interaction")
        self.assertGreater(
            interaction_entry["variance_factor"],
            pairwise_entry["variance_factor"],
        )

    def test_design_simulation_degenerate_inputs_do_not_crash(self):
        # 损坏/极端输入必须返回 available=False 或 JSON 安全的
        # 退化结果，不能抛异常或把 inf/nan 写进计划。
        for power in (
            None,
            {},
            self._power(expected_seed_sd_relative=10**400),
            self._power(expected_seed_sd_relative=-1),
            self._power(target_power=10**400, alpha=10**400),
            self._power(planned_comparisons=10**400),
        ):
            simulation = experiment.run_design_simulation(
                power, 0.01, 6, 1, n_simulations=100, rng_seed=3
            )
            self.assertIsInstance(simulation, dict)
            json.dumps(simulation, allow_nan=False)
        # n_simulations 超界：按 available=False 记录而不是静默
        # 缩放或拒绝设计。
        blocked = experiment.run_design_simulation(
            self._power(), 0.01, 6, 1, n_simulations=10, rng_seed=3
        )
        self.assertFalse(blocked["available"])
        self.assertIn("n_simulations", blocked["error"])

    def test_design_plan_writes_simulation_block_and_freezes_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = argparse.Namespace(
                seeds=[1, 2, 3],
                allow_underpowered=False,
                steps=10,
                batch_size=2,
                seq_len=8,
                run_order="randomized",
                run_order_seed=5,
                preregistration_record={
                    "power": {
                        "expected_seed_sd_relative": 0.005,
                        "min_effect_relative": 0.01,
                        "target_power": 0.8,
                        "alpha": 0.05,
                        "planned_comparisons": 3,
                        "planned_seeds": 3,
                        "expected_attrition_rate": 0.0,
                        "underpowered_acknowledged": True,
                        "justification": "test",
                    }
                },
                design_simulate=600,
                design_simulation_seed=13,
            )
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
            simulation = design["design_simulation"]
            self.assertTrue(simulation["available"])
            self.assertEqual(simulation["rng_seed"], 13)
            self.assertTrue(simulation["simulation_consistent"])
            # 模拟块随 plan_id 冻结：改模拟次数 = 另一份设计。
            payload = json.loads(
                Path(design["path"]).read_text(encoding="utf-8")
            )
            self.assertIn("design_simulation", payload)
            changed_args = argparse.Namespace(**vars(args))
            changed_args.design_simulate = 800
            with self.assertRaises(ValueError):
                experiment.write_design_plan(
                    root, ordered, "randomized", 5, changed_args
                )
            # 关闭模拟（默认 0）时不写入该键：旧计划不因多出一个
            # null 块而指纹漂移。
            off_args = argparse.Namespace(**vars(args))
            off_args.design_simulate = 0
            off_root = root / "off"
            off_root.mkdir()
            off_design = experiment.write_design_plan(
                off_root, ordered, "randomized", 5, off_args
            )
            self.assertIsNone(off_design["design_simulation"])
            self.assertNotIn(
                "design_simulation",
                json.loads(
                    Path(off_design["path"]).read_text(encoding="utf-8")
                ),
            )

    def test_print_design_summary_shows_simulation_lines(self):
        design = {
            "planned_runs": 6,
            "order_scheme": "randomized",
            "order_seed": 5,
            "plan_id": "x" * 20,
            "path": "design.json",
            "design_simulation": {
                "schema": "smelt-isr/design-simulation/v1",
                "available": True,
                "n_simulations": 600,
                "rng_seed": 13,
                "family_size": 3,
                "expected_attrition_rate": 0.0,
                "binding_contrast": "pairwise",
                "null_fwer_bound": 0.06,
                "simulation_consistent": False,
                "warnings": ["模拟口径测试警告"],
                "contrast_simulation": {
                    "pairwise": {
                        "variance_factor": 1.0,
                        "power_single_effect_empirical": 0.91,
                        "analytic_power_at_min_effect": 0.93,
                        "null_fwer_empirical": 0.048,
                        "empirical_mde_relative": 0.008,
                        "empirical_mde_unbounded": False,
                        "consistent": True,
                        "warnings": [],
                    }
                },
            },
        }
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            experiment.print_design_summary(design)
        text = output.getvalue()
        self.assertIn("[design][simulate]", text)
        self.assertIn("600", text)
        self.assertIn("0.91", text)
        self.assertIn("模拟口径测试警告", text)

    def test_print_design_summary_reports_unavailable_simulation(self):
        design = {
            "planned_runs": 6,
            "order_scheme": "randomized",
            "order_seed": 5,
            "plan_id": "x" * 20,
            "path": "design.json",
            "design_simulation": {
                "schema": "smelt-isr/design-simulation/v1",
                "available": False,
                "error": "缺少预注册 power 块：没有可模拟的先验输入",
            },
        }
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            experiment.print_design_summary(design)
        self.assertIn("[design][simulate][warn]", output.getvalue())
        self.assertIn("缺少预注册 power 块", output.getvalue())
