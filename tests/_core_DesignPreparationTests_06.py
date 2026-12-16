from _core_support import *
from _core_support import _load_experiment, _tiny_config
from _core_DesignPreparationTests_base import _DesignPreparationTestsBase


class DesignPreparationTestsPart7(_DesignPreparationTestsBase):
    """预算约束下的设计协商（budget_design 块）。"""

    def _power_plan(
        self,
        min_effect: float = 0.01,
        n_seeds: int = 10,
        equivalence_margin: float | None = None,
        **overrides,
    ):
        power = {
            "expected_seed_sd_relative": 0.005,
            "target_power": 0.8,
            "alpha": 0.05,
            "planned_comparisons": 3,
            "expected_attrition_rate": 0.0,
        }
        power.update(overrides)
        return experiment.preregistration_power_plan(
            power,
            min_effect,
            n_seeds,
            3,
            contrast_types=["pairwise"],
            equivalence_margin=equivalence_margin,
        )

    def _wall_clock(self, total_hours: float = 3.0) -> dict:
        return {
            "available": True,
            "basis": "pilot_efficiency_records",
            "steps": 2000,
            "planned_runs": 30,
            "covered_runs": 30,
            "uncovered_runs": 0,
            "uncovered_modes": [],
            "estimated_total_training_hours": total_hours,
        }

    def _prereg(self, *, max_hours: float | None = 24.0) -> dict:
        prereg: dict = {"study_id": "smelt-isr-budget-test"}
        if max_hours is not None:
            prereg["compute_budget"] = {
                "max_total_training_hours": max_hours,
            }
        return prereg

    def test_budget_design_unavailable_without_declared_budget(self):
        # 未申报 compute_budget：没有训练前申报的墙钟上限就没有
        # 可协商的对象；探测/估计值不能代替申报。
        block = experiment.plan_budget_design(
            self._power_plan(),
            self._prereg(max_hours=None),
            self._wall_clock(),
            10,
        )
        self.assertFalse(block["available"])
        self.assertEqual(
            block["unavailable_reason"], "no_declared_budget"
        )

    def test_budget_design_unavailable_without_wall_clock(self):
        # 没有试点效率记录外推的墙钟估计：只有解析 token 预算
        # 时无法把申报小时折算成可行种子数。
        block = experiment.plan_budget_design(
            self._power_plan(),
            self._prereg(max_hours=24.0),
            {
                "available": False,
                "reason": "no_pilot_efficiency_records",
            },
            10,
        )
        self.assertFalse(block["available"])
        self.assertEqual(
            block["unavailable_reason"], "no_wall_clock_estimate"
        )
        self.assertIn("试点", block["note"])

    def test_budget_design_unavailable_without_power_block(self):
        block = experiment.plan_budget_design(
            None,
            self._prereg(max_hours=24.0),
            self._wall_clock(),
            10,
        )
        self.assertFalse(block["available"])
        self.assertEqual(
            block["unavailable_reason"], "no_power_block"
        )

    def test_budget_design_feasible_design_matches_math(self):
        # 申报 24h：有效预算 24/1.5=16h；每区组 3.0h/10=0.3h →
        # affordable = floor(16/0.3) = 53 ≥ required。
        power = self._power_plan()
        required = power["required_seeds_with_attrition"]
        self.assertIsInstance(required, int)
        block = experiment.plan_budget_design(
            power,
            self._prereg(max_hours=24.0),
            self._wall_clock(total_hours=3.0),
            10,
        )
        self.assertTrue(block["available"])
        self.assertTrue(block["feasible_within_budget"])
        self.assertEqual(block["planning_overhead_factor"], 1.5)
        self.assertAlmostEqual(
            block["effective_budget_hours"], 16.0
        )
        self.assertAlmostEqual(
            block["wall_clock_basis"]["hours_per_seed_block"], 0.3
        )
        self.assertEqual(block["affordable_seed_blocks"], 53)
        self.assertGreaterEqual(
            block["affordable_seed_blocks"], required
        )
        # 可行设计的 MDE 必须与解析公式一致（同 se/df/α）。
        usable = block["affordable_usable_seeds"]
        self.assertEqual(usable, 53)
        sd = power["contrast_power"]["pairwise"][
            "expected_seed_sd_relative"
        ]
        expected_mde = experiment._minimum_detectable_effect(
            sd / math.sqrt(usable),
            usable - 1,
            power["target_power"],
            power["alpha_bonferroni"],
        )
        self.assertAlmostEqual(
            block["binding_mde_at_affordable_seeds_relative"],
            expected_mde,
        )
        self.assertLessEqual(
            block["binding_mde_at_affordable_seeds_relative"],
            block["min_effect_relative"],
        )
        self.assertTrue(
            block["supports_preregistered_min_effect"]
        )
        # 按预注册功效完成原设计需要的小时数：
        # required × hours_per_block × overhead。
        self.assertAlmostEqual(
            block["required_budget_hours_for_declared_design"],
            required * 0.3 * 1.5,
        )

    def test_budget_design_infeasible_reports_deficit_and_actions(self):
        # 申报 1h：有效 0.667h → affordable = floor(0.667/0.3)=2
        # < required。预算内可用配对数 <3，连 t 检验都撑不起来。
        power = self._power_plan()
        required = power["required_seeds_with_attrition"]
        block = experiment.plan_budget_design(
            power,
            self._prereg(max_hours=1.0),
            self._wall_clock(total_hours=3.0),
            10,
        )
        self.assertTrue(block["available"])
        self.assertFalse(block["feasible_within_budget"])
        self.assertEqual(block["affordable_seed_blocks"], 2)
        self.assertLess(block["affordable_seed_blocks"], required)
        self.assertIsNone(
            block["binding_mde_at_affordable_seeds_relative"]
        )
        self.assertIsNone(
            block["supports_preregistered_min_effect"]
        )
        self.assertAlmostEqual(
            block["required_budget_hours_for_declared_design"],
            required * 0.3 * 1.5,
        )
        self.assertGreater(
            block["required_budget_hours_for_declared_design"],
            block["declared_max_total_training_hours"],
        )
        joined = " ".join(block["actions"])
        self.assertIn("max_total_training_hours", joined)
        self.assertIn("underpowered_acknowledged", joined)
        self.assertIn("新", joined)

    def test_budget_design_middle_ground_computes_mde(self):
        # 申报 1.5h：有效 1.0h → affordable = 3。可行配对数
        # 刚够 t 检验但远低于 required；MDE 必须可计算且大于
        # 预注册 min_effect——预算内设计撑不起研究主张。
        power = self._power_plan()
        block = experiment.plan_budget_design(
            power,
            self._prereg(max_hours=1.5),
            self._wall_clock(total_hours=3.0),
            10,
        )
        self.assertEqual(block["affordable_seed_blocks"], 3)
        self.assertEqual(block["affordable_usable_seeds"], 3)
        self.assertFalse(block["feasible_within_budget"])
        mde = block["binding_mde_at_affordable_seeds_relative"]
        self.assertIsNotNone(mde)
        self.assertGreater(mde, block["min_effect_relative"])
        self.assertFalse(
            block["supports_preregistered_min_effect"]
        )

    def test_budget_design_attrition_folds_into_usable_seeds(self):
        # 脱落率按 floor(affordable × (1-r)) 折算可用配对数；
        # 功效需求侧沿用 required_seeds_with_attrition。
        power = self._power_plan(expected_attrition_rate=0.1)
        block = experiment.plan_budget_design(
            power,
            self._prereg(max_hours=24.0),
            self._wall_clock(total_hours=3.0),
            10,
        )
        self.assertEqual(block["affordable_seed_blocks"], 53)
        self.assertEqual(block["affordable_usable_seeds"], 47)
        self.assertEqual(
            block["required_seed_blocks"],
            power["required_seeds_with_attrition"],
        )

    def test_budget_design_overhead_changes_affordable_blocks(self):
        # 余量系数越大，有效预算越小，可行设计越小；超出合法
        # 区间的输入回退到默认 1.5。
        power = self._power_plan()
        base = experiment.plan_budget_design(
            power,
            self._prereg(max_hours=24.0),
            self._wall_clock(total_hours=3.0),
            10,
        )
        strict = experiment.plan_budget_design(
            power,
            self._prereg(max_hours=24.0),
            self._wall_clock(total_hours=3.0),
            10,
            planning_overhead=3.0,
        )
        self.assertEqual(base["affordable_seed_blocks"], 53)
        self.assertEqual(strict["affordable_seed_blocks"], 26)
        clamped = experiment.plan_budget_design(
            power,
            self._prereg(max_hours=24.0),
            self._wall_clock(total_hours=3.0),
            10,
            planning_overhead=99.0,
        )
        self.assertEqual(
            clamped["planning_overhead_factor"], 1.5
        )

    def test_budget_design_equivalence_claim_requires_tost_budget(self):
        # plan_equivalence=true：可行同时要求等价性（TOST）所需
        # 种子数也在预算内；两类主张分开报告。
        power = self._power_plan(
            plan_equivalence=True, equivalence_margin=0.01
        )
        self.assertIsNotNone(power.get("equivalence"))
        block = experiment.plan_budget_design(
            power,
            self._prereg(max_hours=24.0),
            self._wall_clock(total_hours=3.0),
            10,
        )
        self.assertIsNotNone(
            block["equivalence_required_seed_blocks"]
        )
        self.assertTrue(block["feasible_within_budget"])
        self.assertIsNotNone(
            block[
                "equivalence_margin_at_affordable_seeds_relative"
            ]
        )
        self.assertTrue(
            block["supports_preregistered_equivalence_margin"]
        )

    def _plan_args_with_power(
        self,
        prereg: dict,
        *,
        overhead: float = 1.5,
        pilots: list | None = None,
    ) -> argparse.Namespace:
        args = self._args()
        args.seeds = [1, 2, 3]
        args.steps = 10
        args.batch_size = 2
        args.seq_len = 8
        args.primary_metric = "val_loss"
        args.common_step = 100
        args.preregistration_record = dict(prereg)
        args.design_pilot_runs = pilots
        args.budget_planning_overhead = overhead
        return args

    def _ordered_two_arm_plan(self):
        plan = experiment.build_sweep_plan(
            seeds=[1, 2, 3],
            modes=["A", "B"],
            ablation=False,
            balance_coef=0.01,
            default_mode="B",
        )
        return experiment.order_sweep_plan(plan, "randomized", 5)

    def _prereg_with_computed_power(self) -> dict:
        # design_plan.json 里的 power 块在真实流程中由
        # preregistration_apply 计算后写入记录；测试直接用
        # preregistration_power_plan 的返回值构造同一结构。
        prereg = self._payload()
        prereg["power"] = experiment.preregistration_power_plan(
            {
                "expected_seed_sd_relative": 0.01,
                "target_power": 0.8,
                "alpha": 0.05,
                "planned_comparisons": 1,
                "expected_attrition_rate": 0.0,
            },
            prereg["min_effect"],
            3,
            1,
            contrast_types=["pairwise"],
        )
        prereg["compute_budget"] = {
            "max_total_training_hours": 2.0,
        }
        return prereg

    def test_write_design_plan_budget_block_guides_without_wall_clock(
        self,
    ):
        # 预注册含 power 与 compute_budget、无试点：块仍写入
        # （available=false + 引导信息），同一输入给出同一指纹。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prereg = self._prereg_with_computed_power()
            args = self._plan_args_with_power(prereg)
            ordered = self._ordered_two_arm_plan()
            design = experiment.write_design_plan(
                root / "plan", ordered, "randomized", 5, args
            )
            block = design["budget_design"]
            self.assertFalse(block["available"])
            self.assertEqual(
                block["unavailable_reason"],
                "no_wall_clock_estimate",
            )
            self.assertIn("试点", block["note"])
            args_again = self._plan_args_with_power(prereg)
            design_again = experiment.write_design_plan(
                root / "plan2", ordered, "randomized", 5, args_again
            )
            self.assertEqual(
                design["plan_id"], design_again["plan_id"]
            )

    def test_write_design_plan_without_power_has_no_budget_block(self):
        # 旧协议（无 power 块）不写入该键：重新生成旧计划时
        # 不因「多了一个 null 块」而漂移指纹。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self._args()
            args.seeds = [1, 2, 3]
            args.steps = 10
            args.batch_size = 2
            args.seq_len = 8
            args.preregistration_record = None
            ordered = self._ordered_two_arm_plan()
            design = experiment.write_design_plan(
                root / "plan", ordered, "randomized", 5, args
            )
            self.assertIsNone(design.get("budget_design"))
            on_disk = json.loads(
                (root / "plan" / "design_plan.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertNotIn("budget_design", on_disk)

    def _write_pilot_with_efficiency_and_metrics(
        self,
        root: Path,
        mode: str,
        seed: int,
        value: float,
        ms_per_step: float,
    ) -> Path:
        run_dir = root / f"{mode}_seed{seed}"
        run_dir.mkdir(parents=True)
        (run_dir / "config.json").write_text(
            json.dumps(
                {
                    "config": {"mode": mode, "balance_coef": 0.01},
                    "args": {"seed": seed},
                    "efficiency": {
                        "training_ms_per_step": ms_per_step,
                    },
                }
            ),
            encoding="utf-8",
        )
        (run_dir / "metrics.jsonl").write_text(
            "\n".join(
                json.dumps(record)
                for record in (
                    {"step": 100, "val_loss": value},
                    {
                        "step": "final",
                        "val_loss": value,
                        "numerical_integrity_ok": True,
                    },
                )
            )
            + "\n",
            encoding="utf-8",
        )
        return run_dir

    def test_write_design_plan_budget_design_with_pilot_wall_clock(self):
        # 端到端：试点效率记录 → 墙钟估计 → 预算协商进入设计
        # 计划；规划余量系数进入块并被 plan_id 覆盖。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pilots = []
            values = {"A": 1.0, "B": 0.995}
            for seed in (1, 2, 3):
                for mode in ("A", "B"):
                    pilots.append(
                        str(
                            self._write_pilot_with_efficiency_and_metrics(
                                root / "pilots",
                                mode,
                                seed,
                                values[mode] + seed * 1e-4,
                                100.0,
                            )
                        )
                    )
            prereg = self._prereg_with_computed_power()
            args = self._plan_args_with_power(
                prereg, pilots=pilots
            )
            ordered = self._ordered_two_arm_plan()
            design = experiment.write_design_plan(
                root / "plan", ordered, "randomized", 5, args
            )
            wall_clock = design["training_budget"]["wall_clock"]
            self.assertTrue(wall_clock["available"])
            block = design["budget_design"]
            self.assertTrue(block["available"])
            self.assertTrue(block["feasible_within_budget"])
            self.assertAlmostEqual(
                block["wall_clock_basis"]["hours_per_seed_block"],
                wall_clock["estimated_total_training_hours"] / 3,
            )
            self.assertEqual(block["planned_seed_blocks"], 3)
            self.assertGreaterEqual(
                block["affordable_seed_blocks"],
                block["required_seed_blocks"],
            )
            self.assertTrue(
                block["supports_preregistered_min_effect"]
            )
            # 换规划余量系数 = 换设计计划指纹。
            args_overhead = self._plan_args_with_power(
                prereg, overhead=2.5, pilots=pilots
            )
            design_overhead = experiment.write_design_plan(
                root / "plan2", ordered, "randomized", 5, args_overhead
            )
            self.assertNotEqual(
                design["plan_id"], design_overhead["plan_id"]
            )
