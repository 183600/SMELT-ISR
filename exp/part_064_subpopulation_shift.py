# 子群体偏移检测（2026-12-02 批次，蓝图
# docs/data_processing_methodology_improvements_v2.md 的 P0 项 2）。
#
# 动机：全局 JS（distribution_shift.unigram/bigram/conditional）
# 会把「子群体间的偏移」与「整体分布差异」混淆：train 90% 新闻、
# val 90% 论坛时全局 JS 可能不大，但模型在论坛子群上的泛化
# 完全未被验证。同样，val 中占比可观的领域若在 train 中缺席
# 或只占 1%，任何全局指标都发现不了。本段按研究者声明的
# 领域清单（--domain-manifest）做分层审计：
#
# 1. 逐领域 × split 的字节占比表（欠代表/过度代表/缺席）；
# 2. 逐领域 train↔val 的域内字节直方图 JS（域内偏移）；
# 3. 逐领域长度分层（按 train 群组长度 p33/p66 分短/中/长桶），
#    报告域内长度构成在 train/val 间的差异（等字节策略的
#    隐含假设在子群层面同样需要证据）；
# 4. 域内未见字节值数（val 中出现而 train 域内为零的字节值）。
#
# 约束：只读（不删除/不改写任何字节）；全部证据只进
# ``subpopulation_shift`` 段与 ``warnings``（提示性），不改变
# 任何硬门行为；test 默认不参与，仅在解封（include_test=True）
# 后加入；无清单时降级为 available=False 并说明原因，不伪造
# 分层；域内统计对有效训练内容口径（被清洗剔除的群组不计入）。
#
# 领域清单格式（JSONL，每行一个对象）：
#   {"group_id": 0, "domain": "news"}
#   {"group_id": 1, "domain": "wiki"}
# group_id 为语料群组序号（从 0 起，按分隔符切分顺序），
# 必须覆盖 0..N-1 且不重复；domain 为非空字符串。

import bisect


# 欠代表告警线：域在 val 占比 >= 该值而 train 占比 < 1% 时，
# 该子群的泛化在训练分布里几乎没有支撑。
_SUBPOP_VAL_SHARE_WARN = 0.05

# 欠代表判定的 train 侧占比下限。
_SUBPOP_TRAIN_SHARE_MIN = 0.01

# 过度代表告警线：单域 train 占比超过该值时，有效领域多样性
# 远低于名义领域数，等字节策略被该域主导。
_SUBPOP_TRAIN_DOMINANCE_WARN = 0.90

# 域内 JS 计算的最小两侧字节数：更小的域只报告占比，
# 不给 JS（抽样噪声会淹没信号）。
_SUBPOP_JS_MIN_BYTES = 256

# 长度分桶的域内字节占比差告警线：同一域在 train 与 val 的
# 长度构成差异超过该值（total variation 口径）时提示。
_SUBPOP_LENGTH_BUCKET_TV_WARN = 0.2

# 领域清单物化（构造逐群组 domains 列表）的安全上限：只在声明
# 覆盖存在缺口时生效，防止单行超大 group_id 放大成 OOM；完整
# 覆盖的清单长度与文件行数同阶，不受该上限约束。
_DOMAIN_MANIFEST_MATERIALIZE_MAX_GROUPS = 1_000_000


def _first_missing_domain_group_ids(
    entries: Dict[int, str],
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


def read_domain_manifest(path: str) -> Dict[str, object]:
    """
    读取领域清单（JSONL；只读，返回解析后的证据记录）。

    返回：

    - ``schema``：``smelt-isr/domain-manifest/v1``；
    - ``records``：清单行数；
    - ``groups``：清单覆盖的群组数（= 最大 group_id + 1，
      要求 group_id 恰好覆盖 0..N-1）；
    - ``domains``：按群组序号对齐的领域字符串列表；
    - ``sha256``：文件字节指纹（未在调用方传入时就地计算）；
    - ``violations``：格式违规明细（空文件、缺字段、非整数或
      负数 group_id、越界/重复、空 domain、多余字段告警）。

    语料群组数与清单记录数的核对在
    ``build_subpopulation_shift`` 里做（清单是对群组的注解，
    只有语料在场时才能对齐）。
    """
    manifest_path = Path(path)
    payload: Dict[str, object] = {
        "schema": "smelt-isr/domain-manifest/v1",
        "path": str(manifest_path),
        "records": 0,
        "groups": 0,
        "domains": [],
        "violations": [],
    }
    try:
        raw_bytes = manifest_path.read_bytes()
    except OSError as error:
        payload["violations"].append(f"领域清单无法读取: {error}")
        payload["ok"] = False
        return payload
    payload["sha256"] = hashlib.sha256(raw_bytes).hexdigest()

    entries: Dict[int, str] = {}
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
                f'第 {line_number} 行必须是对象: {{"group_id": i, "domain": "..."}}'
            )
            continue
        unknown = sorted(set(parsed) - {"group_id", "domain"})
        if unknown:
            extra_field_keys.update(unknown)
        group_id = parsed.get("group_id")
        domain = parsed.get("domain")
        if isinstance(group_id, bool) or not isinstance(group_id, int):
            payload["violations"].append(
                f"第 {line_number} 行 group_id 必须是整数，收到 {group_id!r}"
            )
            continue
        if not isinstance(domain, str) or not domain.strip():
            payload["violations"].append(
                f"第 {line_number} 行 domain 必须是非空字符串，收到 {domain!r}"
            )
            continue
        if group_id in entries:
            payload["violations"].append(f"第 {line_number} 行 group_id {group_id} 重复")
            continue
        if group_id < 0:
            # 负 group_id 没有对应的语料群组（序号从 0 起）。放行时
            # groups 按 max + 1 计数，domains 却按全部键排序对齐，
            # 负键排在最前，其后每个真实群组的领域标签整体后移，
            # 分层审计把各域的字节记到相邻的域上。与
            # read_doc_weight_manifest 同一规则。
            payload["violations"].append(
                f"第 {line_number} 行 group_id 必须是非负整数，收到 {group_id}"
            )
            continue
        entries[group_id] = domain.strip()

    if not entries and not payload["violations"]:
        payload["violations"].append("领域清单为空")
    if extra_field_keys:
        payload["violations"].append(
            "清单含未使用字段（已忽略）: " + ", ".join(sorted(extra_field_keys))
        )
    if entries:
        max_group = max(entries)
        groups = max_group + 1
        missing_count = groups - len(entries)
        if missing_count > 0:
            missing_examples = _first_missing_domain_group_ids(entries, max_group)
            payload["violations"].append(
                f"group_id 必须连续覆盖 0..{max_group}，"
                f"缺失 {missing_count} 个（如 {missing_examples[:5]}）"
            )
        payload["records"] = len(entries)
        payload["groups"] = groups
        # 按群组序号 0..groups-1 逐位取标签（缺失的序号留空串），
        # 而不是按全部键的排序结果对齐：标签与 group_id 的对应
        # 关系由下标本身保证，不会随键的取值整体偏移。
        # 缺口清单只按需物化：单行超大 group_id 不能再把 domains
        # 放大成数亿项（MemoryError/OOM）；此类清单已标记 ok=False，
        # 调用方（build_subpopulation_shift / CLI 校验）会直接拒绝。
        materialize_domains = (
            groups <= _DOMAIN_MANIFEST_MATERIALIZE_MAX_GROUPS or missing_count == 0
        )
        payload["domains"] = (
            [entries.get(group_id, "") for group_id in range(groups)]
            if materialize_domains
            else []
        )
    payload["ok"] = not any("未使用字段" not in violation for violation in payload["violations"])
    return payload


def _subpop_split_domain_bytes(
    raw: memoryview,
    separator: bytes,
    begin: int,
    end: int,
    domains: List[str],
    excluded_intervals: Optional[List[Tuple[int, int]]] = None,
) -> Tuple[Dict[str, List[int]], List[int], int]:
    """
    扫描一个 split 的群组序列，返回：

    - ``domain_spans``：domain -> 群组 (start, end) 列表；
    - ``lengths``：逐群组字节长度（供长度分桶）；
    - ``skipped_excluded``：被清洗剔除的群组数（train 口径）。

    群组序号按语料顺序从 0 起计数；split 内迭代时群组序号
    相对整个语料（与清单的 group_id 对齐）。
    """
    excluded_merged = (
        _merge_byte_intervals(list(excluded_intervals or [])) if excluded_intervals else []
    )
    excluded_cursor = 0
    domain_spans: Dict[str, List[int]] = {}
    lengths: List[int] = []
    skipped_excluded = 0
    # 清单的 group_id 是全语料群组序号（0 基，与
    # groups_per_split 的总和对齐）；split 内迭代的 enumerate
    # 序号在每个 split 都从 0 重计，必须换算成全语料序号——
    # 直接用 split 内序号会把 val/test 的群组标成 train 开头的
    # 域序列（val_begin>0 时必然错位）。全语料群组起点按字节
    # 排序，span 的序号 = 起点 <= span_start 的群组数 - 1
    # （跨 split 边界的群组归属其真实起点所在的群组）。
    global_starts = [span_start for span_start, _ in _iter_group_spans(raw, separator, 0, len(raw))]

    def _global_group_index(span_start: int) -> int:
        return bisect.bisect_right(global_starts, span_start) - 1

    for _span_index, (span_start, span_end) in enumerate(
        _iter_group_spans(raw, separator, begin, end)
    ):
        while (
            excluded_cursor < len(excluded_merged)
            and excluded_merged[excluded_cursor][1] <= span_start
        ):
            excluded_cursor += 1
        if excluded_cursor < len(excluded_merged):
            ex_start, ex_end = excluded_merged[excluded_cursor]
            if span_start >= ex_start and span_end <= ex_end:
                skipped_excluded += 1
                continue
        # 清洗剔除的群组不计入 lengths：lengths 决定各 split 的总字节
        # （占比的分母）与长度分桶边界，必须与 domain_spans 同为
        # 「有效训练内容」口径，否则任何群组级清洗都会压低全部
        # train_share，且各域占比之和不再为 1。
        lengths.append(span_end - span_start)
        index = _global_group_index(span_start)
        if index < 0 or index >= len(domains):
            continue
        domain = domains[index]
        domain_spans.setdefault(domain, []).extend((span_start, span_end))
    return domain_spans, lengths, skipped_excluded


def _subpop_domain_histogram(
    raw: memoryview,
    spans: List[int],
) -> Optional[torch.Tensor]:
    """一个域在给定 split 内的字节直方图（256 维 float64）。"""
    if not spans:
        return None
    counts = torch.zeros(256, dtype=torch.float64)
    pieces: List[torch.Tensor] = []
    for index in range(0, len(spans), 2):
        start, stop = spans[index], spans[index + 1]
        if stop <= start:
            continue
        pieces.append(
            torch.frombuffer(
                bytearray(raw[start:stop]),
                dtype=torch.uint8,
            ).to(torch.int64)
        )
    if not pieces:
        return None
    flat = torch.cat(pieces)
    if flat.numel() == 0:
        return None
    counts += torch.bincount(flat, minlength=256).to(torch.float64)
    return counts


def _subpop_domain_js(
    left_counts: Optional[torch.Tensor],
    right_counts: Optional[torch.Tensor],
) -> Optional[float]:
    """域内字节直方图 JS（某一侧没有该域的字节、或两侧总字节量不足时返回 None）。

    领域可能只出现在一侧（按时间切分的语料、小验证集、或该域的
    train 群组被清洗全部剔除）：此时没有可比较的两侧直方图。
    """
    if left_counts is None or right_counts is None:
        return None
    left_total = float(left_counts.sum())
    right_total = float(right_counts.sum())
    if left_total < _SUBPOP_JS_MIN_BYTES or right_total < _SUBPOP_JS_MIN_BYTES:
        return None
    left = left_counts / max(left_total, 1.0)
    right = right_counts / max(right_total, 1.0)
    return float(_js_distance(left, right))


def _subpop_length_buckets(
    train_lengths: List[int],
) -> Tuple[float, float]:
    """按 train 群组长度 p33/p66 取长度分桶边界（线性插值）。"""
    ordered = sorted(float(value) for value in train_lengths)
    if not ordered:
        return 0.0, 0.0
    return (
        _linear_quantile(ordered, 1.0 / 3.0),
        _linear_quantile(ordered, 2.0 / 3.0),
    )


def _subpop_length_bucket_label(
    length: int,
    lower: float,
    upper: float,
) -> str:
    if length <= lower:
        return "short"
    if length <= upper:
        return "medium"
    return "long"


def _subpop_bucket_composition(
    lengths: List[int],
    lower: float,
    upper: float,
) -> Dict[str, float]:
    """群组长度列表 -> 短/中/长桶的字节占比。"""
    bucket_bytes = {"short": 0, "medium": 0, "long": 0}
    for length in lengths:
        bucket_bytes[_subpop_length_bucket_label(length, lower, upper)] += length
    total = sum(bucket_bytes.values())
    if total <= 0:
        return {key: 0.0 for key in bucket_bytes}
    return {key: value / total for key, value in bucket_bytes.items()}


def build_subpopulation_shift(
    dataset: ByteDataset,
    domain_manifest: Optional[Dict[str, object]],
    include_test: bool = False,
) -> Dict[str, object]:
    """
    子群体（domain 分层）偏移审计（只读，schema
    ``smelt-isr/subpopulation-shift/v1``）。

    对每个领域报告：

    - 各 split 的字节占比（``train_share`` / ``val_share`` /
      ``test_share``）与群组数；
    - 域内 train↔val 字节直方图 JS（``within_domain_js``；
      两侧字节量不足时不给值）；
    - 域内长度分桶构成差（train vs val 的 total variation）；
    - 域内未见字节值数（val 出现而 train 域内为零）。

    告警（只进 ``warnings``，提示性）：

    - ``under_represented``：域在 val 占比 >= 5% 而 train
      占比 < 1%（该子群的泛化在训练分布里几乎没有支撑）；
    - ``absent_in_train``：域在 val 出现但 train 为零；
    - ``train_dominance``：单域 train 占比 > 90%（等字节策略
      被单域主导，名义领域数不等于有效领域数）；
    - ``length_composition_shift``：域内长度构成 train/val
      差异超过 0.2（total variation）。

    清洗剔除的 train 群组不计入占比（有效训练内容口径）；
    test 只在解封后参与；清单群组数与语料群组数不一致时
    整段降级为不可用并说明原因（不伪造分层）。
    """
    section: Dict[str, object] = {
        "schema": "smelt-isr/subpopulation-shift/v1",
        "available": False,
        "warnings": [],
        "note": (
            "按 --domain-manifest 分层的字节占比/域内 JS/长度"
            "构成审计；全局 distribution_shift 对「子群体间"
            "偏移」盲视，本段补上子群视角"
        ),
    }
    if dataset.group_separator is None:
        section["reason"] = "未提供群组分隔符，领域分层需要群组定义（--group-separator）"
        return section
    if domain_manifest is None:
        section["reason"] = "未提供领域清单（--domain-manifest）"
        return section
    if not domain_manifest.get("ok", False):
        section["reason"] = "领域清单格式无效"
        section["manifest_violations"] = list(domain_manifest.get("violations") or [])
        return section

    domains: List[str] = list(domain_manifest.get("domains") or [])
    corpus_groups = (
        sum(dataset.groups_per_split.values()) if dataset.groups_per_split is not None else None
    )
    if corpus_groups is None or corpus_groups != len(domains):
        section["reason"] = (
            "领域清单群组数与语料群组数不一致，无法对齐（清单可能过期：群组分隔符变更后未重新生成）"
        )
        section["manifest_groups"] = len(domains)
        section["corpus_groups"] = corpus_groups
        return section

    section["available"] = True
    section["manifest_sha256"] = domain_manifest.get("sha256")
    section["domain_count"] = len(set(domains))

    split_names = ["train", "val"]
    if include_test and dataset.has_test:
        split_names.append("test")

    lower, upper = 0.0, 0.0
    domain_spans_by_split: Dict[str, Dict[str, List[int]]] = {}
    lengths_by_split: Dict[str, List[int]] = {}
    for split in split_names:
        begin, end = dataset.split_bounds[split]
        excluded = dataset.train_excluded_spans if split == "train" else None
        (
            domain_spans_by_split[split],
            lengths_by_split[split],
            _,
        ) = _subpop_split_domain_bytes(
            dataset._raw_buffer,
            dataset.group_separator,
            begin,
            end,
            domains,
            excluded,
        )
    train_lengths = lengths_by_split.get("train") or []
    lower, upper = _subpop_length_buckets(train_lengths)
    section["length_bucket_bounds"] = {
        "short_below": round(lower, 1),
        "medium_below": round(upper, 1),
    }

    split_totals = {split: sum(lengths_by_split.get(split) or []) for split in split_names}

    domain_names = sorted(set(domains))
    per_domain: Dict[str, object] = {}
    section_warnings: List[str] = []
    train_share_by_domain: Dict[str, float] = {}
    val_share_by_domain: Dict[str, float] = {}

    for domain in domain_names:
        entry: Dict[str, object] = {}
        histograms: Dict[str, Optional[torch.Tensor]] = {}
        for split in split_names:
            spans = domain_spans_by_split[split].get(domain) or []
            domain_bytes = sum(spans[index + 1] - spans[index] for index in range(0, len(spans), 2))
            total = split_totals[split]
            share = domain_bytes / total if total > 0 else 0.0
            entry[f"{split}_bytes"] = int(domain_bytes)
            entry[f"{split}_groups"] = len(spans) // 2
            entry[f"{split}_share"] = round(share, 6)
            if split == "train":
                train_share_by_domain[domain] = share
            elif split == "val":
                val_share_by_domain[domain] = share
            histograms[split] = _subpop_domain_histogram(
                dataset._raw_buffer,
                spans,
            )
            if split in ("train", "val"):
                composition = _subpop_bucket_composition(
                    [spans[index + 1] - spans[index] for index in range(0, len(spans), 2)],
                    lower,
                    upper,
                )
                entry[f"{split}_length_composition"] = {
                    key: round(value, 6) for key, value in composition.items()
                }

        js_value = _subpop_domain_js(
            histograms["train"],
            histograms["val"],
        )
        entry["within_domain_js"] = round(js_value, 6) if js_value is not None else None

        train_hist = histograms["train"]
        val_hist = histograms["val"]
        if train_hist is not None and val_hist is not None:
            train_total = float(train_hist.sum())
            val_total = float(val_hist.sum())
            if train_total > 0 and val_total > 0:
                unseen = int(((val_hist > 0) & (train_hist <= 0)).sum())
                entry["val_unseen_byte_values"] = unseen
            else:
                entry["val_unseen_byte_values"] = None
        else:
            entry["val_unseen_byte_values"] = None

        length_tv = None
        if "train_length_composition" in entry:
            train_comp = entry["train_length_composition"]
            val_comp = entry.get("val_length_composition") or {}
            length_tv = (
                sum(
                    abs(float(train_comp.get(key, 0.0)) - float(val_comp.get(key, 0.0)))
                    for key in ("short", "medium", "long")
                )
                / 2.0
            )
            entry["length_composition_tv"] = round(length_tv, 6)

        val_share = float(val_share_by_domain.get(domain, 0.0))
        train_share = float(train_share_by_domain.get(domain, 0.0))
        if train_share <= 0.0 and val_share > 0.0:
            section_warnings.append(
                f"domain={domain}: val 占比 {val_share:.1%}，"
                "train 中完全缺席——该子群泛化未被任何训练"
                "数据支撑，指标对该子群属于分布外"
            )
        elif val_share >= _SUBPOP_VAL_SHARE_WARN and train_share < _SUBPOP_TRAIN_SHARE_MIN:
            section_warnings.append(
                f"domain={domain}: val 占比 {val_share:.1%} 但 "
                f"train 占比 {train_share:.2%}——子群体欠代表，"
                "该子群泛化在训练分布里几乎没有支撑"
            )
        if (
            isinstance(length_tv, float)
            and length_tv > _SUBPOP_LENGTH_BUCKET_TV_WARN
            and val_share > 0.0
            and train_share > 0.0
        ):
            section_warnings.append(
                f"domain={domain}: 域内长度构成 train/val 差异 "
                f"TV={length_tv:.2f}——同一域在两侧的短/中/长"
                "构成不同，等字节窗口对该域不是同一种抽样"
            )
        per_domain[domain] = entry

    section["splits_total_bytes"] = split_totals
    section["domains"] = per_domain

    train_total = split_totals.get("train", 0)
    if train_total > 0:
        dominant = max(train_share_by_domain.items(), key=lambda item: item[1])
        if dominant[1] > _SUBPOP_TRAIN_DOMINANCE_WARN:
            section_warnings.append(
                f"domain={dominant[0]}: train 占比 "
                f"{dominant[1]:.1%}——单一领域主导训练集，"
                "名义领域数不等于有效领域多样性"
            )
        if len(train_share_by_domain) > 1:
            effective = sum(share * share for share in train_share_by_domain.values())
            section["effective_domain_share_train"] = round(
                1.0 / effective if effective > 0 else 0.0,
                4,
            )

    section["warnings"] = section_warnings
    return section
