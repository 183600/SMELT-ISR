import hashlib
import json
import math

# 文档级加权采样（2026-12-03 批次）。
#
# 此前的训练窗口采样在整个训练 split 上均匀采样字节窗口：
# 每个字节窗口被抽到的概率相同，长文档按长度比例获得更多
# 采样质量，研究者无法按文档（群组）质量调整训练分布——这是
# 现代 LM 数据整理（quality-weighted sampling）的标准手段，
# 本管线此前缺失。
#
# 本批改进：
# 1. `--doc-weights FILE`：JSONL 清单声明每个群组（文档）的
#    采样权重，格式与领域清单（part_064）一致：
#        {"group_id": 0, "weight": 1.5}
#    group_id 为语料群组序号（从 0 起，按分隔符切分顺序），
#    必须连续覆盖 0..N-1 且不重复；weight 为有限非负数，
#    至少一个大于 0。
# 2. 采样语义：P(窗口起点 s) ∝ w_g(s)（s 所属群组的权重，
#    群组归属与 group_ids_for_starts 同一口径：起点位置落入
#    max{i: group_start_i <= p} 的群组）。同一群组内部仍均匀；
#    未加权时与既有均匀路径逐位一致（不改变随机流）。
# 3. 与清洗交互：被清洗区间内的起点权重置 0（永远不会被
#    采样），因此加权采样自动落在合法起点集合内。
# 4. 可核对性：生效的逐起点权重向量计算 SHA-256 指纹，写入
#    数据处理协议记录（data.processing.doc_weighting）、
#    resume 核对与 --compare 受控变量协议；清单文件本身的
#    SHA-256 一并记录。加权相对均匀采样的分布偏移用
#    群组采样质量的总变差（TV）与最大群组份额变化量化，
#    让「加权改变了模型看到的数据」可被审计而不是被忽略。
#
# 约束：与 part_061 同一口径——清单只读（不删除/不改写任何
# 字节）；不设全局随机种子（采样走训练循环传入的局部
# torch.Generator）；所有入口默认关闭；新字段只增不改，
# 未启用时协议记录不含 doc_weighting 键（旧运行记录不受影响）。

# 单条清单行允许的字段；多余字段照录告警但忽略（与领域
# 清单同一口径，避免因注释性字段直接拒绝清单）。
_DOC_WEIGHT_MANIFEST_FIELDS = {"group_id", "weight"}

# 清单物化（构造逐群组 weights 列表）的安全上限：只在「声明覆盖
# 存在缺口」时用于防止单行超大 group_id 放大成 OOM；完整覆盖的
# 清单（缺失数为 0）长度与文件行数同阶，不受该上限约束。
_DOC_WEIGHT_MATERIALIZE_MAX_GROUPS = 1_000_000


def _first_missing_group_ids(
    entries: Dict[int, float],
    max_group: int,
    limit: int = 5,
) -> List[int]:
    """不物化完整缺口列表，只返回前 ``limit`` 个缺失的 group_id。"""
    missing: List[int] = []
    expected = 0
    for group_id in sorted(entries):
        if len(missing) >= limit:
            break
        if group_id > expected:
            take = min(group_id - expected, limit - len(missing))
            missing.extend(range(expected, expected + take))
        expected = group_id + 1
    return missing


def read_doc_weight_manifest(
    path: str,
    expected_groups: Optional[int] = None,
) -> Dict[str, object]:
    """
    读取文档权重清单（JSONL；只读，返回解析后的证据记录）。

    返回：

    - ``schema``：``smelt-isr/doc-weight-manifest/v1``；
    - ``path``/``sha256``：文件路径与字节指纹；
    - ``records``：清单覆盖的群组数（= 最大 group_id + 1，
      要求 group_id 恰好连续覆盖 0..N-1；提供
      ``expected_groups`` 时还必须与其一致）；
    - ``weights``：按群组序号对齐的权重列表（float）；
    - ``violations``：格式违规明细（空文件、缺字段、非整数
      group_id、非法权重、越界/重复、覆盖缺口、全零权重、
      群组数不符）；
    - ``ok``：无阻断性违规（未使用字段只告警，不算违规）。

    语料群组数与清单记录数的核对也可以延迟到数据集构造
    （``build_byte_dataset`` 拿到真实群组数后调用本函数时传
    ``expected_groups``），两处任一失败都会在训练入口早期
    暴露。
    """
    manifest_path = Path(path)
    payload: Dict[str, object] = {
        "schema": "smelt-isr/doc-weight-manifest/v1",
        "path": str(manifest_path),
        "records": 0,
        "groups": 0,
        "weights": [],
        "violations": [],
    }
    try:
        raw_bytes = manifest_path.read_bytes()
    except OSError as error:
        payload["violations"].append(f"文档权重清单无法读取: {error}")
        payload["ok"] = False
        return payload
    payload["sha256"] = hashlib.sha256(raw_bytes).hexdigest()

    entries: Dict[int, float] = {}
    extra_field_keys: set = set()
    for line_number, raw_line in enumerate(
        raw_bytes.decode("utf-8", errors="replace").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError as error:
            payload["violations"].append(f"第 {line_number} 行不是合法 JSON: {error}")
            continue
        if not isinstance(parsed, dict):
            payload["violations"].append(
                f'第 {line_number} 行必须是对象: {{"group_id": i, "weight": w}}'
            )
            continue
        unknown = sorted(set(parsed) - _DOC_WEIGHT_MANIFEST_FIELDS)
        if unknown:
            extra_field_keys.update(unknown)
        group_id = parsed.get("group_id")
        weight = parsed.get("weight")
        if isinstance(group_id, bool) or not isinstance(group_id, int):
            payload["violations"].append(
                f"第 {line_number} 行 group_id 必须是整数，收到 {group_id!r}"
            )
            continue
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            payload["violations"].append(f"第 {line_number} 行 weight 必须是数值，收到 {weight!r}")
            continue
        try:
            weight_value = float(weight)
        except (TypeError, ValueError, OverflowError) as error:
            payload["violations"].append(f"第 {line_number} 行 weight 无法转成数值: {error}")
            continue
        if not math.isfinite(weight_value) or weight_value < 0.0:
            payload["violations"].append(
                f"第 {line_number} 行 weight 必须是有限非负数，收到 {weight_value!r}"
            )
            continue
        if group_id in entries:
            payload["violations"].append(f"第 {line_number} 行 group_id {group_id} 重复")
            continue
        if group_id < 0:
            payload["violations"].append(
                f"第 {line_number} 行 group_id 必须是非负整数，收到 {group_id}"
            )
            continue
        entries[group_id] = weight_value

    if not entries and not payload["violations"]:
        payload["violations"].append("文档权重清单为空")
    if extra_field_keys:
        payload["violations"].append(
            "清单含未使用字段（已忽略）: " + ", ".join(sorted(extra_field_keys))
        )
    if entries:
        max_group = max(entries)
        groups = max_group + 1
        missing_count = groups - len(entries)
        coverage_mismatch = expected_groups is not None and groups != int(expected_groups)
        # 只报告缺口数量与少量示例，不构造 range(0, max_group+1) 的
        # 完整列表：否则一行 {"group_id": 2e8, ...} 会尝试分配数亿
        # 个整数而 MemoryError/OOM，而不是给出「缺失群组」的违规。
        if missing_count > 0:
            missing_examples = _first_missing_group_ids(entries, max_group)
            payload["violations"].append(
                f"group_id 必须连续覆盖 0..{max_group}，"
                f"缺失 {missing_count} 个（如 {missing_examples[:5]}）"
            )
        if coverage_mismatch:
            payload["violations"].append(
                "清单覆盖 "
                f"{groups}"
                " 个群组，与语料群组数 "
                f"{int(expected_groups)}"
                " 不一致：权重必须覆盖语料的每个群组"
            )
        if not any(value > 0.0 for value in entries.values()):
            payload["violations"].append(
                "所有群组权重都是 0：加权采样没有任何可采样内容，至少一个群组的权重必须大于 0"
            )
        payload["records"] = len(entries)
        payload["groups"] = groups
        materialize_weights = (
            groups <= _DOC_WEIGHT_MATERIALIZE_MAX_GROUPS
            or (missing_count == 0 and not coverage_mismatch)
        )
        payload["weights"] = (
            [float(entries.get(group_id, 0.0)) for group_id in range(0, groups)]
            if materialize_weights
            else []
        )
    else:
        payload["records"] = 0
        payload["groups"] = 0
        payload["weights"] = []
    payload["ok"] = not any("未使用字段" not in violation for violation in payload["violations"])
    return payload


def doc_weighting_cli_error(args: object) -> Optional[str]:
    """
    ``--doc-weights`` 的协议级前置校验（训练入口与数据计划
    入口共用）。

    权重按群组（文档）定义，没有群组边界就无法把权重映射到
    训练窗口；清单文件本身的格式/覆盖核对在
    ``build_byte_dataset`` 里用真实语料群组数完成（两处任一
    失败都会在训练入口早期暴露）。
    """
    manifest_path = getattr(args, "doc_weights", None)
    if not manifest_path:
        return None
    if getattr(args, "group_separator", None) is None:
        return (
            "--doc-weights 需要 --group-separator：文档权重按"
            "群组定义，没有显式群组边界就无法把权重映射到"
            "训练窗口"
        )
    return None
