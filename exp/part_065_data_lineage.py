# 数据处理血缘与 DAG 导出（2026-12-02 批次，蓝图
# docs/data_processing_methodology_improvements_v2.md 的 P1 项）。
#
# 动机：原始语料 → 切分 → 清洗 → 有效训练集 → 统计基线拟合
# → 模型训练，每一步都是确定性变换。现有管线记录
# split_sha256 / effective_train_sha256 / train_cleaning，但
# 缺少一张「哪一步改变了什么、每步的输入输出是什么」的处理
# 图；审计与复现时需要逐段翻 config.json 才能拼出完整链路。
#
# 本段从数据集切分状态（split bounds/sha、清洗 kinds 与
# reason_stats、有效训练指纹）与 CLI 口径构建
# ``smelt-isr/data-lineage/v1`` 血缘记录，并提供 GraphViz DOT
# 与 Mermaid 导出，让处理链路可直接渲染成图。
#
# 约束：只读；节点/边只增不改；所有字段 JSON 安全（无张量、
# 无 set）；导出文件由显式 CLI 标志触发，不静默写盘。


def _lineage_escape_label(text: str) -> str:
    """DOT 标签转义（反斜杠、双引号、换行）。"""
    return str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _lineage_node_id(name: str) -> str:
    """Mermaid/DOT 安全的节点 id（非字母数字 → 下划线）。"""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", str(name))
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"n_{cleaned}"
    return cleaned


def _lineage_format_bytes(num_bytes: int) -> str:
    """字节量的紧凑可读表示（B/KiB/MiB/GiB）。"""
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(value) < 1024.0 or unit == "GiB":
            return f"{value:.0f}{unit}" if unit == "B" else f"{value:.1f}{unit}"
        value /= 1024.0
    return f"{value:.1f}GiB"


def _lineage_short_sha(sha: Optional[str]) -> str:
    """指纹的短表示（完整指纹已在 JSON 记录里）。"""
    if not sha:
        return ""
    return f" sha={str(sha)[:12]}"


def build_data_lineage(
    dataset: ByteDataset,
    args: argparse.Namespace,
) -> Dict[str, object]:
    """
    构建数据处理血缘（只读，schema ``smelt-isr/data-lineage/v1``）。

    节点：

    - ``raw``：原始语料（字节量与整体 SHA-256）；
    - ``split``：切分变换（contiguous/chronological，输出逐
      split 的字节区间与指纹）；
    - ``clean_<kind>``：每个已启用的训练集清洗步骤（输入含
      参与清洗判定的 eval 侧，输出累积有效训练集；统计来自
      ``train_cleaning.reason_stats``，含剔除字节/群组数）；
    - ``effective_train``：实际进入训练的字节范围（视图，含
      effective_train_sha256）；
    - ``reference_baselines``：在有效训练集上拟合的统计基线
      （uniform/unigram——同一批字节也喂养 n-gram 参考基线）；
    - ``model_training``：神经网络训练消费的字节流（mode 与
      种子口径，逐窗口从有效训练集抽取）。

    边：按上述链路连接；eval 侧（val/test）作为清洗判定的
    输入时显式连边（清洗读取了哪些 eval 内容是数据版本的一
    部分，隐藏这条边会让「测试集未读」的声明无法核对）。
    """
    if dataset is None:
        raise ValueError("数据血缘需要已构建的数据集")
    if args is None:
        raise ValueError("数据血缘需要 CLI 参数")

    split_policy = str(getattr(args, "split_policy", "contiguous"))
    eval_dependent_kinds = {
        "duplicate",
        "shared_chunks",
        "near_duplicate",
    }
    cleaning = dataset.train_cleaning if isinstance(dataset.train_cleaning, dict) else {}
    cleaning_kinds = [str(kind) for kind in (cleaning.get("cleaning_kinds") or [])]
    eval_side_used: List[str] = []
    if any(kind in eval_dependent_kinds for kind in cleaning_kinds):
        access = (
            dataset.eval_content_access if isinstance(dataset.eval_content_access, dict) else {}
        )
        eval_side_used = [
            str(split) for split in (access.get("splits") or []) if split in ("val", "test")
        ]
    reason_stats = (
        cleaning.get("reason_stats") if isinstance(cleaning.get("reason_stats"), dict) else {}
    )

    nodes: List[Dict[str, object]] = []
    edges: List[Dict[str, object]] = []
    edge_pairs: set = set()

    def _add_edge(source: str, target: str) -> None:
        pair = (source, target)
        if pair not in edge_pairs:
            edge_pairs.add(pair)
            edges.append({"from": source, "to": target})

    nodes.append(
        {
            "id": "raw",
            "type": "source",
            "path": getattr(args, "data", None),
            "bytes": int(dataset.num_bytes),
            "sha256": getattr(args, "data_sha256", None),
        }
    )

    split_outputs = {}
    for split, (begin, end) in sorted(dataset.split_bounds.items(), key=lambda item: item[1][0]):
        split_outputs[split] = f"{split}_raw"
        nodes.append(
            {
                "id": f"{split}_raw",
                "type": "split_output",
                "split": split,
                "begin": int(begin),
                "end": int(end),
                "bytes": int(end) - int(begin),
                "sha256": dataset.split_sha256.get(split),
            }
        )
    nodes.append(
        {
            "id": "split",
            "type": "transform",
            "operation": (
                f"{split_policy}_split" if split_policy != "contiguous" else "contiguous_split"
            ),
            "time_order_manifest_used": bool(
                getattr(args, "time_order_evidence", None) is not None
            ),
            "inputs": ["raw"],
            "outputs": [
                split_outputs[split]
                for split in sorted(
                    split_outputs,
                    key=lambda name: dataset.split_bounds[name][0],
                )
            ],
        }
    )
    for split in sorted(split_outputs, key=lambda name: dataset.split_bounds[name][0]):
        _add_edge("split", split_outputs[split])
    _add_edge("raw", "split")

    current_train_node = "train_raw"
    for stage_index, kind in enumerate(cleaning_kinds, start=1):
        node_id = f"clean_{_lineage_node_id(kind)}"
        stats = reason_stats.get(kind)
        stats_payload: Dict[str, object] = {}
        if isinstance(stats, dict):
            for key in (
                "dropped_bytes",
                "dropped_groups",
                "groups_dropped",
            ):
                if key in stats:
                    stats_payload[key] = int(stats.get(key) or 0)
        inputs = [current_train_node]
        # eval 侧的读取依赖按清洗种类区分：只有 duplicate /
        # shared_chunks / near_duplicate 会读取 val/test 内容；
        # corrupt / degenerate（群组或字节级）只扫描 train 自身。
        # 此前把全局 eval_side_used 扩展到每个阶段，DAG 会错误
        # 宣称 corrupt 清洗读过 val。
        if kind in eval_dependent_kinds:
            inputs.extend(f"{split}_raw" for split in eval_side_used)
        nodes.append(
            {
                "id": node_id,
                "type": "transform",
                "operation": f"drop_train_{kind}",
                "stage": stage_index,
                "inputs": inputs,
                "outputs": [f"train_stage_{stage_index}"],
                "stats": stats_payload,
            }
        )
        for source in inputs:
            _add_edge(source, node_id)
        # 每个清洗阶段的输出（该步之后累积保留的训练内容）也是图中的
        # 一个节点：此前只连边、不定义节点，JSON/DOT/Mermaid 里出现
        # 悬空的边端点（train_stage_N）。
        nodes.append(
            {
                "id": f"train_stage_{stage_index}",
                "type": "view",
                "operation": f"train_after_{_lineage_node_id(kind)}",
                "stage": stage_index,
            }
        )
        _add_edge(node_id, f"train_stage_{stage_index}")
        current_train_node = f"train_stage_{stage_index}"

    nodes.append(
        {
            "id": "effective_train",
            "type": "view",
            "operation": "exclude_cleaned_spans",
            "inputs": [current_train_node],
            "outputs": ["effective_train_bytes"],
            "bytes": int(dataset.effective_train_bytes),
            "sha256": dataset.effective_train_sha256,
        }
    )
    _add_edge(current_train_node, "effective_train")

    nodes.append(
        {
            "id": "reference_baselines",
            "type": "statistics",
            "operation": "fit_reference_baselines",
            "inputs": ["effective_train"],
            "outputs": ["uniform", "unigram"],
        }
    )
    _add_edge("effective_train", "reference_baselines")

    nodes.append(
        {
            "id": "model_training",
            "type": "training",
            "operation": (f"train_{getattr(args, 'mode', 'unknown')}"),
            "seed": int(getattr(args, "seed", 0)),
            "inputs": ["effective_train"],
        }
    )
    _add_edge("effective_train", "model_training")

    return {
        "schema": "smelt-isr/data-lineage/v1",
        "nodes": nodes,
        "edges": edges,
        "eval_splits_used_for_cleaning": eval_side_used,
        "cleaning_kinds": cleaning_kinds,
        "note": (
            "血缘只描述确定性数据处理链路；每步的完整参数见 "
            "config.json 的 data/data_audit 段。eval 侧在清洗"
            "判定中被读取时显式连边"
        ),
    }


def export_data_lineage_json(
    lineage: Dict[str, object],
    path: Path,
) -> None:
    """血缘 JSON 导出（机器可读口径）。"""
    path.write_text(
        json.dumps(lineage, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _lineage_node_label(node: Dict[str, object]) -> str:
    """节点的展示标签（类型 + 操作 + 关键量）。"""
    node_type = str(node.get("type", ""))
    operation = node.get("operation")
    parts = [str(node.get("id"))]
    if operation:
        parts.append(str(operation))
    elif node_type == "source":
        parts.append("raw corpus")
    elif node_type == "split_output":
        parts.append(f"{node.get('split')} [{node.get('begin')}..{node.get('end')}]")
    elif node_type == "view":
        parts.append("effective train")
    elif node_type == "statistics":
        parts.append("uniform/unigram fit")
    elif node_type == "training":
        parts.append(f"seed={node.get('seed')}")
    if node.get("bytes") is not None and node_type in (
        "source",
        "split_output",
        "view",
    ):
        parts.append(_lineage_format_bytes(int(node["bytes"])))
    sha = node.get("sha256")
    if sha:
        parts.append(_lineage_short_sha(str(sha)))
    return "\\n".join(_lineage_escape_label(part) for part in parts)


def export_data_lineage_dot(
    lineage: Dict[str, object],
    path: Path,
) -> None:
    """血缘 GraphViz DOT 导出（``dot -Tpng`` 可渲染）。"""
    lines = ["digraph data_lineage {", '  rankdir="LR";']
    for node in lineage.get("nodes") or []:
        node_id = _lineage_node_id(node["id"])
        lines.append(f'  "{node_id}" [label="{_lineage_node_label(node)}"];')
    for edge in lineage.get("edges") or []:
        lines.append(f'  "{_lineage_node_id(edge["from"])}" -> "{_lineage_node_id(edge["to"])}";')
    lines.append("}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_data_lineage_mermaid(
    lineage: Dict[str, object],
    path: Path,
) -> None:
    """血缘 Mermaid 导出（Markdown/GitHub 可直接渲染）。"""
    lines = ["flowchart LR"]
    for node in lineage.get("nodes") or []:
        node_id = _lineage_node_id(node["id"])
        label = str(node.get("id"))
        operation = node.get("operation")
        if operation:
            label = f"{label}: {operation}"
        lines.append(f'  {node_id}["{_lineage_escape_label(label)}"]')
    for edge in lineage.get("edges") or []:
        lines.append(f"  {_lineage_node_id(edge['from'])} --> {_lineage_node_id(edge['to'])}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_data_lineage_all(
    lineage: Dict[str, object],
    json_path: Optional[str],
    dot_path: Optional[str],
    mermaid_path: Optional[str],
) -> List[str]:
    """
    按显式路径写出三种口径的血缘文件，返回已写出路径列表。

    只在调用方给出非空路径时写盘（导出由显式 CLI 标志触发，
    不静默写任何文件）；目录不存在时创建。
    """
    written: List[str] = []
    for _suffix, raw_path, writer in (
        ("json", json_path, export_data_lineage_json),
        ("dot", dot_path, export_data_lineage_dot),
        ("mermaid", mermaid_path, export_data_lineage_mermaid),
    ):
        if not raw_path:
            continue
        target = Path(raw_path)
        if target.parent and not target.parent.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
        writer(lineage, target)
        written.append(str(target))
    return written
