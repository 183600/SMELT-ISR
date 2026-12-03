# 数据清单（data manifest）写入与核对（2026-12-03 批次）。
#
# 动机：config.json 把切分/清洗指纹写进运行记录，但「数据协议
# 本身」没有独立于训练运行的可归档表示。数据计划（data_plan）
# 冻结清洗与切分口径，数据清单则把「哪一段字节、多少窗口、
# 什么指纹」逐 split 落成机器可核对的清单：预注册/归档时把
# data_manifest.json 与预注册一起保存，任何后续重跑都能逐项
# 核对语料、切分边界、有效训练集与窗口数没有被替换。回应
# docs/methodology_audit.md §51.3 与
# docs/result_analysis_improvements.md §9（此前
# schemas/data_manifest_schema.json 只有一份与实现不对应的
# 规范草稿，--write-data-manifest 从未实现）。
#
# 与数据计划的关系：data_plan 是「协议口径」（清洗开关、比例、
# 依据），data manifest 是「切分事实」（边界、指纹、窗口数）。
# 两者互补：计划核对口径，清单核对字节。
#
# 约束：只读构建（不删除/不改写语料任何字节）；写入由显式
# CLI 标志触发；同一冻结路径拒绝被不同内容的清单覆盖（与
# data_plan 同一纪律）；manifest_id 是内容的规范化指纹，
# 排除 manifest_id 本身；无时间戳字段（数据身份完全由
# sha256 界定，同一语料 + 同一口径永远生成同一清单）。


def data_manifest_id(payload: Dict[str, object]) -> str:
    """
    数据清单内容的规范化指纹（排除 manifest_id 本身）。

    与 data_plan 的 plan_id 同一套规范化规则：写入与核对必须
    用同一函数，否则清单被改写而 id 字段没有同步更新时会仅凭
    字段值通过核对。
    """
    core = {
        key: value
        for key, value in payload.items()
        if key != "manifest_id"
    }
    return _sha256_text(
        json.dumps(
            _json_safe(core),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )


def build_data_manifest(
    dataset: ByteDataset,
    args: argparse.Namespace,
) -> Dict[str, object]:
    """
    从数据集切分状态构建数据清单（只读，schema
    ``smelt-isr/data-manifest/v1``）。

    字段：

    - ``manifest_version`` / ``manifest_id``：版本与内容指纹；
    - ``data_sha256`` / ``data_bytes``：语料整体指纹与字节量；
    - ``splits``：逐 split 的字节边界、内容指纹、字节量、
      窗口数（train 为清洗后的合法窗口起点数）与群组数；
    - ``group_separator``：分隔符的可读转义（无分隔符时为 null）；
    - ``cleaning_rules``：生效的清洗规则（cleaning_kinds）；
    - ``effective_train``：有效训练集的字节量与指纹，及被剔除
      区间清单（数据版本的完整构成）；
    - ``total_windows``：全部 split 的窗口数之和。

    test split 只在数据集实际包含 test 时出现；训练期间
    清单同样只记录切分事实，不读取 test 内容做任何统计。
    """
    if dataset is None:
        raise ValueError("数据清单需要已构建的数据集")

    seq_len = int(getattr(args, "seq_len", 128))
    splits: Dict[str, object] = {}
    total_windows = 0
    for split in ("train", "val", "test"):
        if split == "test" and not dataset.has_test:
            continue
        begin, end = dataset.split_bounds[split]
        if split == "train":
            valid_starts = (
                int(dataset.train_num_valid_starts)
                if dataset.train_num_valid_starts is not None
                else max(int(len(dataset.train)) - seq_len, 0)
            )
        else:
            valid_starts = max(
                int(len(getattr(dataset, split))) - seq_len, 0
            )
        splits[split] = {
            "start_byte": int(begin),
            "end_byte": int(end),
            "bytes": int(end) - int(begin),
            "split_sha256": dataset.split_sha256[split],
            "window_count": int(valid_starts),
            "groups": (
                int(dataset.groups_per_split[split])
                if dataset.groups_per_split is not None
                else None
            ),
        }
        total_windows += int(valid_starts)

    cleaning = (
        dataset.train_cleaning
        if isinstance(dataset.train_cleaning, dict)
        else {}
    )
    cleaning_rules = [
        str(kind) for kind in (cleaning.get("cleaning_kinds") or [])
    ]
    payload: Dict[str, object] = {
        "manifest_version": "smelt-isr/data-manifest/v1",
        "data_sha256": dataset.data_sha256,
        "data_bytes": int(dataset.num_bytes),
        "total_windows": int(total_windows),
        "group_separator": (
            dataset.group_separator.decode(
                "utf-8", errors="backslashreplace"
            )
            if dataset.group_separator is not None
            else None
        ),
        "cleaning_rules": cleaning_rules,
        "splits": splits,
        "val_fraction": float(dataset.val_fraction),
        "test_fraction": float(dataset.test_fraction),
        "effective_train": {
            "bytes": int(dataset.effective_train_bytes),
            "sha256": dataset.effective_train_sha256,
            "excluded_spans": [
                [int(start), int(stop)]
                for start, stop in _merge_byte_intervals(
                    list(dataset.train_excluded_spans)
                )
            ],
        },
        "note": (
            "数据清单记录切分事实（边界/指纹/窗口数），与数据"
            "计划的协议口径互补；manifest_id 是内容的规范化"
            "指纹，写入与核对共用同一函数"
        ),
    }
    payload["manifest_id"] = data_manifest_id(payload)
    return payload


def write_data_manifest(
    path: object,
    manifest: Dict[str, object],
) -> Dict[str, object]:
    """
    原子写 ``data_manifest.json``；同一路径已有另一份清单时
    拒绝覆盖（与 write_data_plan 同一冻结纪律）。

    同一清单（manifest_id 一致且与文件内容一致）重复生成时
    保留已冻结的文件字节；内容无法解析或与其 manifest_id
    不一致的既有文件一律拒绝覆盖。
    """
    target = Path(path)
    if target.exists():
        try:
            existing_raw = target.read_bytes()
            existing = json.loads(existing_raw.decode("utf-8"))
        except (
            OSError,
            UnicodeDecodeError,
            json.JSONDecodeError,
        ) as error:
            raise ValueError(
                f"目标路径已有无法解析的 {target.name}：{error}；"
                "为避免覆盖冻结的数据清单，请先归档/移走该文件"
            ) from error
        if not isinstance(existing, dict):
            raise ValueError(
                f"目标路径已有 {target.name}，但不是 JSON 对象；"
                "为避免覆盖冻结的数据清单，请先归档/移走该文件"
            )
        existing_id = str(existing.get("manifest_id") or "")
        if existing_id != data_manifest_id(existing):
            raise ValueError(
                f"目标路径已有的 {target.name} 内容与其 "
                "manifest_id 不一致：文件可能被改写，拒绝覆盖"
            )
        if existing_id != str(manifest.get("manifest_id")):
            raise ValueError(
                "目标路径已有另一份数据清单（manifest_id="
                f"{existing_id[:12]}...，本次为 "
                f"{str(manifest.get('manifest_id'))[:12]}...）："
                "数据版本不能在冻结后被替换，请使用新的路径"
                "（或先把旧清单归档/移走）"
            )
        return {
            "path": str(target),
            "file_sha256": hashlib.sha256(
                existing_raw
            ).hexdigest(),
            "manifest_id": existing_id,
            "written": False,
        }
    _atomic_write_json(target, manifest)
    return {
        "path": str(target),
        "file_sha256": _sha256_file(target),
        "manifest_id": str(manifest.get("manifest_id")),
        "written": True,
    }


def load_data_manifest(path: object) -> Dict[str, object]:
    """
    读取并核对数据清单：manifest_id 与内容不一致时拒绝
    （清单被改写后，仅凭字段值通过核对等于没有核对）。
    """
    manifest_path = Path(path)
    try:
        raw = manifest_path.read_bytes()
        payload = json.loads(raw.decode("utf-8"))
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ) as error:
        raise ValueError(
            f"--data-manifest 无法读取 {manifest_path}: {error}"
        ) from error
    if not isinstance(payload, dict):
        raise ValueError(
            f"--data-manifest {manifest_path} 必须是 JSON 对象"
        )
    if str(payload.get("manifest_version") or "") != (
        "smelt-isr/data-manifest/v1"
    ):
        raise ValueError(
            f"--data-manifest {manifest_path} 的 "
            "manifest_version 不是 smelt-isr/data-manifest/v1"
        )
    recorded_id = str(payload.get("manifest_id") or "")
    if not recorded_id or recorded_id != data_manifest_id(payload):
        raise ValueError(
            f"--data-manifest {manifest_path} 的内容与 "
            "manifest_id 不一致：清单可能被改写，拒绝核对"
        )
    return payload


_MANIFEST_CHECK_FIELDS = (
    "data_sha256",
    "data_bytes",
    "total_windows",
    "group_separator",
    "cleaning_rules",
    "val_fraction",
    "test_fraction",
)


def data_manifest_differences(
    recorded: Dict[str, object],
    current: Dict[str, object],
) -> List[Dict[str, object]]:
    """
    逐项对比已冻结清单与当前语料/口径生成的清单。

    返回差异列表（``field`` / ``expected`` / ``actual``）；
    ``splits`` 与 ``effective_train`` 做子字段级对比。空列表
    表示当前数据与冻结清单逐位一致。
    """
    differences: List[Dict[str, object]] = []

    def _record(field, expected, actual):
        differences.append(
            {
                "field": field,
                "expected": expected,
                "actual": actual,
            }
        )

    for field in _MANIFEST_CHECK_FIELDS:
        if recorded.get(field) != current.get(field):
            _record(
                field,
                recorded.get(field),
                current.get(field),
            )
    recorded_splits = (
        recorded.get("splits")
        if isinstance(recorded.get("splits"), dict)
        else {}
    )
    current_splits = (
        current.get("splits")
        if isinstance(current.get("splits"), dict)
        else {}
    )
    for split in sorted(
        set(recorded_splits) | set(current_splits)
    ):
        recorded_split = recorded_splits.get(split)
        current_split = current_splits.get(split)
        if not isinstance(recorded_split, dict) or not isinstance(
            current_split, dict
        ):
            _record(
                f"splits.{split}",
                recorded_split,
                current_split,
            )
            continue
        for key in (
            "start_byte",
            "end_byte",
            "split_sha256",
            "window_count",
            "groups",
        ):
            if recorded_split.get(key) != current_split.get(key):
                _record(
                    f"splits.{split}.{key}",
                    recorded_split.get(key),
                    current_split.get(key),
                )
    recorded_effective = (
        recorded.get("effective_train")
        if isinstance(recorded.get("effective_train"), dict)
        else {}
    )
    current_effective = (
        current.get("effective_train")
        if isinstance(current.get("effective_train"), dict)
        else {}
    )
    for key in ("bytes", "sha256", "excluded_spans"):
        if recorded_effective.get(key) != current_effective.get(key):
            _record(
                f"effective_train.{key}",
                recorded_effective.get(key),
                current_effective.get(key),
            )
    return differences


def print_data_manifest_check(
    report: Dict[str, object],
) -> None:
    """打印数据清单核对报告（人类可读口径）。"""
    if report.get("ok"):
        print(
            "[data-manifest] 核对通过：当前语料/切分/清洗与冻结"
            "清单逐项一致"
        )
        return
    print("[data-manifest] 核对未通过，发现差异：")
    for difference in report.get("differences") or []:
        print(
            f"  - {difference.get('field')}：清单 "
            f"{difference.get('expected')!r}，当前 "
            f"{difference.get('actual')!r}"
        )


def data_manifest_mode_error(
    args: argparse.Namespace,
) -> Optional[str]:
    """
    校验 --write-data-manifest / --data-manifest 的搭配与互斥。

    数据清单是训练前的准备证据：``--write-data-manifest`` 生成、
    ``--data-manifest`` 只读核对，两者互斥，也都不能与训练/
    对比/归档入口混用（混用时其中一个入口会被静默忽略）。
    两个入口都需要 --data（清单描述的是具体语料的切分事实）。
    """
    write_mode = getattr(args, "write_data_manifest", None)
    check_mode = getattr(args, "data_manifest", None)
    if write_mode is None and check_mode is None:
        return None
    if getattr(args, "data", None) is None:
        return (
            "--write-data-manifest / --data-manifest 需要 "
            "--data：数据清单描述具体语料的切分事实"
        )
    if write_mode is not None and check_mode is not None:
        return (
            "--write-data-manifest 与 --data-manifest 不能同时"
            "使用：先生成数据清单，再单独调用核对"
        )
    conflicts = [
        flag
        for flag, active in (
            ("--compare", getattr(args, "compare", None) is not None),
            (
                "--final-test-comparison",
                getattr(args, "final_test_comparison", None)
                is not None,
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
            ("--data-plan", getattr(args, "data_plan", None) is not None),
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
                getattr(args, "export_repro_package", None)
                is not None,
            ),
            (
                "--preregistration",
                getattr(args, "preregistration", None) is not None,
            ),
            ("--seeds", getattr(args, "seeds", None) is not None),
            (
                "--suite-modes",
                getattr(args, "suite_modes", None) is not None,
            ),
        )
        if active
    ]
    if conflicts:
        return (
            "--write-data-manifest / --data-manifest 是独立的数据"
            "准备入口，不能与 " + ", ".join(conflicts) + " 混用："
            "混用时其中一个入口会被静默忽略"
        )
    return None
