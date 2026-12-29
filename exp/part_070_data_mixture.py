# 数据配比协议（2026-12-04 批次，v5）。
#
# 动机：`--doc-weights`（part_068）让研究者可以按文档（群组）
# 声明训练窗口的采样权重，但权重清单只能人工手写。当研究问题
# 是「训练分布的领域配比是否影响泛化」（data mixture 研究，
# 如 corpora mixture 与 data scheduling 文献中的标准问题）时，
# 研究者真正想声明的不是每个群组的权重，而是**目标领域配比**：
# 例如「news:wiki:forum = 5:3:2」。把目标配比换算成逐群组权重
# 需要知道每个群组在训练 split 里的窗口起点数——这正是数据
# 管线内部才知道的事实。本模块补上「按目标配比反解权重」的
# 缺失工具：研究者声明领域配比，管线用真实群组边界与训练
# split 窗口起点数求出逐群组采样权重，走 `--doc-weights` 的
# 同一条加权采样/协议记录/resume/受控对比链。
#
# 求解语义（与 part_068 的采样语义严格对齐）：
# - 采样质量按窗口起点计：P(窗口起点 s) ∝ w_g(s)（s 所属群组
#   的权重，群组归属与 group_ids_for_starts 同一口径）；
# - 群组 g 在训练 split 内的可采样起点数 n_g = 其窗口起点数；
# - 目标领域 d 的起点级配比 p_d 要精确成立，需要
#   sum_{g∈d} w_g * n_g = p_d * sum_g w_g n_g。取闭式解
#   w_g = p_{domain(g)} / n_{domain(g)}（n_d = Σ_{g∈d} n_g 为
#   领域 d 内可采样窗口起点总数），代入即得 share_d = p_d
#   （精确成立，逐域独立）；按「单群组起点数 n_g」反解
#   （w_g = p_d / n_g）是错的，见 solve_mixture_weights 的说明。
#   n_g = 0 的群组（语料尾部不足一个窗口、或整组不在训练
#   split）权重为 0，数量记入 unrepresentable_groups 披露；
# - 归一化只影响权重的绝对刻度（采样分布不变）：对 n_g > 0
#   的群组取均值 1，让清单数值落在可读范围；
# - 清洗交互：被清洗剔除的起点权重置 0（part_068 既有掩码），
#   因此**实际达成**的配比在清洗后可能偏离目标；达成配比按
#   最终采样质量（群组权重 × 合法起点数）逐域聚合，写进协议
#   记录的 achieved_proportions——「声明配比」与「模型实际
#   看到的配比」之间的差由证据披露，而不是被忽略。
#
# 目标配比清单（JSON，非 JSONL；领域 → 目标份额）：
#   {"target_proportions": {"news": 0.5, "wiki": 0.3, "forum": 0.2}}
#   可选 "notes" 字段；份额必须是有限非负数且总和为 1
#   （容差 1e-6）。目标里出现领域清单中没有的领域时拒绝
#   （拼错领域名的静默降级比显式失败更危险）。
#
# 约束：与 part_068 同一口径——清单与语料只读（不删除/不改写
# 任何字节）；不设全局随机种子；所有入口默认关闭；新字段只增
# 不改，未启用时协议记录不含 mixture 键（旧运行记录不受影响）。

# 目标配比总和的容差：份额是研究者手写的十进制小数，
# 0.1 + 0.2 + 0.7 这类和会带浮点误差。
_MIXTURE_TARGET_TOLERANCE = 1e-6

# 目标配比清单允许的顶层字段；多余字段照录告警但忽略。
_MIXTURE_SPEC_FIELDS = {"target_proportions", "notes"}


def read_mixture_spec(path: str) -> Dict[str, object]:
    """
    读取目标领域配比清单（JSON；只读，返回解析后的证据记录）。

    返回：

    - ``schema``：``smelt-isr/mixture-spec/v1``；
    - ``path``/``sha256``：文件路径与字节指纹；
    - ``target_proportions``：规范化后的领域 → 份额字典
      （float，全部有限非负，总和为 1）；
    - ``notes``：可选备注（原文照录）；
    - ``violations``：格式违规明细（文件缺失、非对象、缺
      target_proportions、空配比、份额非法、总和偏离 1、
      目标为字符串键以外的类型）；
    - ``ok``：无阻断性违规（notes 之外的未使用字段只告警）。
    """
    spec_path = Path(path)
    payload: Dict[str, object] = {
        "schema": "smelt-isr/mixture-spec/v1",
        "path": str(spec_path),
        "target_proportions": {},
        "notes": None,
        "violations": [],
    }
    try:
        raw_bytes = spec_path.read_bytes()
    except OSError as error:
        payload["violations"].append(f"配比清单无法读取: {error}")
        payload["ok"] = False
        return payload
    payload["sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    try:
        parsed = json.loads(raw_bytes.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as error:
        payload["violations"].append(f"配比清单不是合法 JSON: {error}")
        payload["ok"] = False
        return payload
    if not isinstance(parsed, dict):
        payload["violations"].append(
            '配比清单必须是 JSON 对象: {"target_proportions": {"domain": share}}'
        )
        payload["ok"] = False
        return payload
    unknown = sorted(set(parsed) - _MIXTURE_SPEC_FIELDS)
    if unknown:
        payload["violations"].append("清单含未使用字段（已忽略）: " + ", ".join(unknown))
    proportions = parsed.get("target_proportions")
    if not isinstance(proportions, dict) or not proportions:
        payload["violations"].append(
            "配比清单缺少非空的 target_proportions 对象（领域 → 目标份额）"
        )
        payload["ok"] = False
        return payload
    cleaned: Dict[str, float] = {}
    for domain, share in proportions.items():
        if not isinstance(domain, str) or not domain.strip():
            payload["violations"].append(
                f"target_proportions 的领域名必须是非空字符串，收到 {domain!r}"
            )
            continue
        if isinstance(share, bool) or not isinstance(share, (int, float)):
            payload["violations"].append(f"领域 {domain.strip()} 的份额必须是数值，收到 {share!r}")
            continue
        try:
            share_value = float(share)
        except (TypeError, ValueError, OverflowError) as error:
            payload["violations"].append(f"领域 {domain.strip()} 的份额无法转成数值: {error}")
            continue
        if not math.isfinite(share_value) or share_value < 0.0:
            payload["violations"].append(
                f"领域 {domain.strip()} 的份额必须是有限非负数，收到 {share_value!r}"
            )
            continue
        cleaned[domain.strip()] = share_value
    if not cleaned:
        payload["violations"].append("target_proportions 没有任何合法条目")
        payload["ok"] = False
        return payload
    total = math.fsum(cleaned.values())
    if not math.isclose(
        total,
        1.0,
        rel_tol=0.0,
        abs_tol=_MIXTURE_TARGET_TOLERANCE,
    ):
        payload["violations"].append(
            f"目标份额总和必须是 1（±{_MIXTURE_TARGET_TOLERANCE:g}），当前总和 {total!r}"
        )
        payload["ok"] = False
        return payload
    payload["target_proportions"] = cleaned
    notes = parsed.get("notes")
    if notes is not None and not isinstance(notes, str):
        payload["violations"].append("notes 必须是字符串（已忽略该字段）")
    else:
        payload["notes"] = notes
    payload["ok"] = not any(
        "未使用字段" not in violation and "notes 必须是字符串" not in violation
        for violation in payload["violations"]
    )
    return payload


def solve_mixture_weights(
    target_proportions: Dict[str, float],
    group_domains: List[str],
    group_window_starts: List[int],
) -> Dict[str, object]:
    """
    按目标领域配比反解逐群组采样权重（闭式解，只读）。

    参数：

    - ``target_proportions``：领域 → 目标份额（总和为 1）；
    - ``group_domains``：按语料群组序号对齐的领域标注（来自
      领域清单）；
    - ``group_window_starts``：按语料群组序号对齐的、该群组在
      训练 split 内的可采样窗口起点数（n_g）。

    返回记录：

    - ``weights``：按群组序号对齐的权重列表（w_g = p_d / n_d，
      n_d = Σ_{g∈d} n_g 为领域 d 内可采样窗口起点总数；n_g = 0
      时为 0；对 n_g > 0 的群组归一化到均值 1）；
    - ``achieved_proportions``：把权重代回采样质量口径
      （sum_{g∈d} w_g n_g / 总质量）得到的逐域份额——求解口径
      下逐域精确等于目标（浮点误差级）；
    - ``groups_by_domain`` / ``window_starts_by_domain``：
      逐域群组数与起点数（审计证据）；
    - ``unrepresentable_groups``：n_g = 0 的群组数（语料尾部
      不足一个窗口、或群组完全不在训练 split）；这些群组权重
      置 0，其字节不进入任何训练窗口；
    - ``violations``：目标领域在语料中完全缺席等阻断性问题。
    """
    record: Dict[str, object] = {
        "schema": "smelt-isr/mixture-weights/v1",
        "weights": [],
        "achieved_proportions": {},
        "groups_by_domain": {},
        "window_starts_by_domain": {},
        "unrepresentable_groups": 0,
        "violations": [],
    }
    corpus_groups = len(group_domains)
    if len(group_window_starts) != corpus_groups:
        record["violations"].append("领域清单群组数与窗口起点数不一致，无法求解配比")
        record["ok"] = False
        return record
    unknown_targets = sorted(set(target_proportions) - set(group_domains))
    if unknown_targets:
        record["violations"].append(
            "目标配比包含领域清单中不存在的领域（请核对领域名拼写）: " + ", ".join(unknown_targets)
        )
    groups_by_domain: Dict[str, int] = {}
    starts_by_domain: Dict[str, int] = {}
    for index in range(corpus_groups):
        domain = group_domains[index]
        groups_by_domain[domain] = groups_by_domain.get(domain, 0) + 1
        starts_by_domain[domain] = starts_by_domain.get(domain, 0) + int(group_window_starts[index])
    record["groups_by_domain"] = groups_by_domain
    record["window_starts_by_domain"] = starts_by_domain

    # 目标领域存在于领域清单、但在训练 split 内没有任何可采样窗口
    # 起点（群组全部过短/被清洗/落在 val/test）时，目标配比不可达成。
    # 与「目标领域完全缺席」同属阻断性问题：否则配比求解返回 ok=True，
    # 实际达成份额静默变成 0（只剩 achieved_proportions 事后披露），
    # 研究者在训练前拿不到「目标配比无法实现」的错误。
    unrepresentable_targets = sorted(
        domain
        for domain, target in target_proportions.items()
        if domain not in unknown_targets
        and float(target) > 0.0
        and int(starts_by_domain.get(domain, 0)) <= 0
    )
    if unrepresentable_targets:
        record["violations"].append(
            "目标领域在训练 split 内没有可采样的窗口起点，目标配比不可达成: "
            + ", ".join(
                f"{domain}（目标份额 {float(target_proportions[domain]):g}）"
                for domain in unrepresentable_targets
            )
        )

    weights: List[float] = []
    representable_mass: List[float] = []
    unrepresentable = 0
    for index in range(corpus_groups):
        domain = group_domains[index]
        starts = int(group_window_starts[index])
        target = float(target_proportions.get(domain, 0.0))
        if starts <= 0 or domain in unknown_targets:
            weights.append(0.0)
            representable_mass.append(0.0)
            if starts <= 0:
                unrepresentable += 1
            continue
        # 闭式解：w_g = p_d / n_d（n_d 为领域内窗口起点总数）。
        # 每群组质量 w_g·n_g = p_d·n_g/n_d，领域总质量恰为 p_d，
        # 总质量 Σ_d p_d = 1，share_d = p_d 精确成立。按「单群组
        # 起点数 n_g」反解会让每群组质量恒等于 p_d，领域份额变成
        # N_d·p_d/Σ_j N_j·p_j——只有各域群组数相同时才等于目标。
        weight = target / float(starts_by_domain[domain])
        weights.append(weight)
        representable_mass.append(weight * starts)
    record["unrepresentable_groups"] = unrepresentable
    positive = [value for value in weights if value > 0.0]
    if positive:
        mean_weight = math.fsum(positive) / len(positive)
        if mean_weight > 0.0:
            weights = [value / mean_weight for value in weights]
    total_mass = math.fsum(representable_mass)
    achieved: Dict[str, float] = {}
    for domain in sorted(set(group_domains)):
        share = 0.0
        for index in range(corpus_groups):
            if group_domains[index] != domain:
                continue
            share += representable_mass[index]
        achieved[domain] = share / total_mass if total_mass > 0 else 0.0
    record["achieved_proportions"] = achieved
    record["weights"] = weights
    record["ok"] = not record["violations"]
    return record


def mixture_cli_error(args: argparse.Namespace) -> Optional[str]:
    """
    ``--mixture-spec`` 的协议级前置校验（训练入口、数据计划
    入口与 ``--write-mixture-weights`` 入口共用）。

    配比按领域定义：领域清单把群组映射到领域，群组边界把
    窗口起点映射到群组——两者缺一，配比就无法落到采样权重。
    与 ``--doc-weights`` 互斥（两者都在定义采样权重，同时
    给出时无法判断哪个是研究者的真实声明）。清单文件的格式
    与覆盖核对在 ``build_byte_dataset`` 里用真实语料完成。
    """
    spec_path = getattr(args, "mixture_spec", None)
    if not spec_path:
        return None
    if getattr(args, "doc_weights", None):
        return (
            "--mixture-spec 与 --doc-weights 不能同时使用："
            "两者都在定义训练窗口的采样权重，配比声明与手工"
            "权重清单只能二选一"
        )
    if getattr(args, "group_separator", None) is None:
        return (
            "--mixture-spec 需要 --group-separator：配比按领域"
            "定义，领域清单按群组标注，没有群组边界就无法把"
            "配比映射到训练窗口"
        )
    if getattr(args, "domain_manifest", None) is None:
        return (
            "--mixture-spec 需要 --domain-manifest：目标配比"
            "按领域声明，没有领域清单就无法把群组映射到领域"
        )
    spec = read_mixture_spec(str(spec_path))
    if not spec.get("ok", False):
        return "--mixture-spec 无效: " + "; ".join(
            str(violation) for violation in (spec.get("violations") or [])
        )
    return None


def mixture_mode_error(args: argparse.Namespace) -> Optional[str]:
    """
    校验 ``--write-mixture-weights`` 只读入口的搭配与互斥。

    权重清单是训练前的准备证据（供冻结/预注册前检查采样
    分布），不能与训练/评估/归档入口混用。
    """
    write_mode = getattr(args, "write_mixture_weights", None)
    if write_mode is None:
        return None
    if getattr(args, "data", None) is None:
        return "--write-mixture-weights 需要 --data：配比求解描述具体语料的群组事实"
    if getattr(args, "mixture_spec", None) is None:
        return "--write-mixture-weights 需要 --mixture-spec：没有目标配比就没有可求解的权重"
    conflicts = [
        flag
        for flag, active in (
            ("--compare", getattr(args, "compare", None) is not None),
            (
                "--final-test-comparison",
                getattr(args, "final_test_comparison", None) is not None,
            ),
            (
                "--evaluate-test",
                bool(getattr(args, "evaluate_test", False)),
            ),
            ("--resume", getattr(args, "resume", None) is not None),
            (
                "--statistical-baseline",
                bool(getattr(args, "statistical_baseline", False)),
            ),
            (
                "--write-data-plan",
                getattr(args, "write_data_plan", None) is not None,
            ),
            (
                "--check-data-plan",
                getattr(args, "check_data_plan", None) is not None,
            ),
            (
                "--write-data-manifest",
                getattr(args, "write_data_manifest", None) is not None,
            ),
            (
                "--data-manifest",
                getattr(args, "data_manifest", None) is not None,
            ),
            (
                "--write-mixture-weights",
                False,
            ),
            (
                "--write-manifest",
                getattr(args, "write_manifest", None) is not None,
            ),
            (
                "--verify-manifest",
                getattr(args, "verify_manifest", None) is not None,
            ),
            (
                "--export-repro-package",
                getattr(args, "export_repro_package", None) is not None,
            ),
            (
                "--preregistration",
                getattr(args, "preregistration", None) is not None,
            ),
            ("--plan-design", bool(getattr(args, "plan_design", False))),
            (
                "--design-pilot-runs",
                getattr(args, "design_pilot_runs", None) is not None,
            ),
            (
                "--suite-modes",
                getattr(args, "suite_modes", None) is not None,
            ),
            (
                "--suite-ablation",
                bool(getattr(args, "suite_ablation", False)),
            ),
            (
                "--suite-baseline-tuning",
                bool(getattr(args, "suite_baseline_tuning", False)),
            ),
            (
                "--sanity-only",
                bool(getattr(args, "sanity_only", False)),
            ),
            (
                "--design-readiness",
                bool(getattr(args, "design_readiness", False)),
            ),
        )
        if active
    ]
    if conflicts:
        return (
            "--write-mixture-weights 是只读的权重清单准备入口，"
            "不能与以下入口同时使用: " + ", ".join(conflicts)
        )
    return None


def write_mixture_weights(
    path: object,
    payload: Dict[str, object],
) -> Dict[str, object]:
    """
    把求解出的逐群组权重写成 ``--doc-weights`` 兼容清单（JSONL）。

    与 ``write_data_plan`` 同一冻结语义：同一冻结路径拒绝被
    不同内容的清单覆盖（权重清单一旦被 `--doc-weights` 消费
    并指纹化，原地改写会让「冻结的采样协议」与「实际训练的
    采样协议」悄悄分叉）；内容逐字节一致时视为同一份清单。
    """
    target = Path(path)
    lines = "".join(
        json.dumps(
            {"group_id": index, "weight": weight},
            ensure_ascii=False,
        )
        + "\n"
        for index, weight in enumerate(list(payload.get("weights") or []))
    )
    encoded = lines.encode("utf-8")
    exists = target.exists()
    if exists:
        try:
            previous = target.read_bytes()
        except OSError as error:
            raise ValueError(f"无法读取已存在的权重清单 {target}: {error}") from error
        if previous != encoded:
            raise ValueError(
                f"权重清单 {target} 已存在且内容不同：同一冻结"
                "路径拒绝被不同内容的清单覆盖（改写会让已冻结的"
                "采样协议与实际训练分叉）。请换一个路径，或删除"
                "旧清单后重新生成"
            )
        return {
            "written": False,
            "path": str(target),
            "sha256": hashlib.sha256(previous).hexdigest(),
            "groups": len(payload.get("weights") or []),
        }
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_bytes(encoded)
        tmp.replace(target)
    except OSError as error:
        raise ValueError(f"无法写入权重清单 {target}: {error}") from error
    return {
        "written": True,
        "path": str(target),
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "groups": len(payload.get("weights") or []),
    }
