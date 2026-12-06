# 语料规模缩放协议（2026-12-04 批次，v5）。
#
# 动机：仓库已有完整的数据缩放定律**模型侧**支撑（part_057 的
# compute/parameter/width matched 三套设计），但**数据侧**没有
# 对应协议：研究「loss 随训练语料规模的变化」（Chinchilla 类
# 数据约束问题、重复 token 的边际收益）需要在不同语料规模上
# 训练，而此前唯一的办法是人工把语料截断成多个文件——切分
# 边界、清洗结果与协议指纹全部随之漂移，跨规模的运行既不受
# 控也不可比。
#
# 本模块把「训练语料规模」变成一个可显式声明、可冻结、可核对
# 的数据协议因子 `--train-scale FRACTION`：
#
# 1. 语义：**先清洗、后缩放**——清洗管线（开关、阈值、对照
#    内容）在完整训练 split 上照常计算，缩放只把训练窗口的
#    采样支持限制为「合法窗口起点的前缀 floor(f * N) 个」
#    （N = 清洗后合法起点数；合法起点按字节位置升序，前缀
#    即语料顺序的前部）。这样清洗协议在所有规模臂上逐位一致
#    （train_cleaning/valid_window_starts 等统计不随 scale
#    变化），跨规模对比的单因子就是语料规模本身；
# 2. 不变量：val/test 的字节、切分位置、指纹完全不变；训练
#    split 的名义边界不变（被缩掉的字节仍在名义 train 区间
#    内，只是不进入任何训练窗口）；被缩掉的起点永远不会被
#    采样（与清洗剔除同一条「合法起点集合」纪律）；
# 3. 组合：与文档级加权采样（--doc-weights / --mixture-spec）
#    正交——加权路径的逐起点权重在缩放截断点之后置 0，两种
#    协议的交互由生效逐起点权重指纹（effective_weights_sha256）
#    自动捕获；
# 4. 可核对性：缩放因子、保留/未缩放窗口起点数、实现比例、
#    截断点位置与支持指纹写进数据处理协议记录
#    （data.processing.train_scaling，schema
#    ``smelt-isr/train-scaling/v1``），随数据计划/预注册冻结，
#    并参与 resume 与 --compare 受控变量核对——scale 不同的
#    两个运行不是同一数据协议，不能直接对比。
#
# 口径披露：参考基线（uniform / unigram / n-gram）与数据审计
# 仍按**未缩放**的有效训练内容拟合（与 v4 加权采样的披露边界
# 同构）；缩放改变的是神经网络的采样支持。若需要与缩放同口径
# 的参考基线，属后续扩展。前缀口径的含义是「丢弃训练内容尾部的
# 1-f」：语料按时间排序时对应时间外推训练，按来源拼接时只是
# 来源顺序的前缀（与 --split-policy contiguous 的既有披露一致）。
#
# 约束：只读（不删除/不改写任何字节，不改 split 边界）；所有
# 入口默认关闭；新字段只增不改，未启用时协议记录不含
# train_scaling 键（旧运行记录不受影响）。

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def validate_train_scale(value: object) -> float:
    """
    校验 ``--train-scale`` 的取值，返回 float。

    允许 (0, 1] 内的有限数；1.0 表示「缩放显式开启但不丢弃
    内容」（保留起点数等于未缩放起点数，协议记录照写，便于
    把 100% 臂与其它规模臂放在同一份冻结协议下核对）。
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("--train-scale 必须是数值")
    scale = float(value)
    if not math.isfinite(scale) or not 0.0 < scale <= 1.0:
        raise ValueError(
            "--train-scale 必须是 (0, 1] 内的有限数"
            "（训练内容的保留比例；1.0 = 显式不缩放）"
        )
    return scale


def train_scale_cut_start(
    intervals: Optional[List[Tuple[int, int]]],
    total_starts: int,
    keep: int,
) -> int:
    """
    返回第 ``keep`` 个合法窗口起点的位置（相对训练 split）。

    ``intervals`` 是清洗后的合法起点区间（(low, high) 闭区间，
    升序）；没有清洗时合法起点就是 0..total_starts-1。合法
    起点按位置升序，因此第 keep 个合法起点是前缀截断的最后一个
    保留起点——之后的合法起点全部不再采样。
    """
    if keep <= 0:
        raise ValueError("keep 必须是正整数")
    if intervals is None:
        if keep > total_starts:
            raise ValueError("keep 超过未缩放窗口起点数")
        return keep - 1
    remaining = keep
    for low, high in intervals:
        span = high - low + 1
        if remaining <= span:
            return low + remaining - 1
        remaining -= span
    raise ValueError(
        "keep 超过清洗后的合法窗口起点数：缩放支持与合法起点"
        "区间不一致"
    )


def train_scale_first_discarded(
    intervals: Optional[List[Tuple[int, int]]],
    total_starts: int,
    cut_start: int,
) -> Optional[int]:
    """
    返回第一个被缩掉的合法起点位置（相对训练 split）；没有
    被缩掉的起点时返回 None。

    从截断点的下一个位置开始找第一个仍属合法区间的位置——
    截断点之后的区间边界并不必然紧邻，披露「第一个被丢弃的
    起点」比只披露截断点更能说明被缩掉的内容从哪里开始。
    """
    if intervals is None:
        candidate = cut_start + 1
        return candidate if candidate < total_starts else None
    for low, high in intervals:
        if high <= cut_start:
            continue
        return max(low, cut_start + 1)
    return None


def build_train_scaling_record(
    scale: float,
    unscaled_window_starts: int,
    kept_window_starts: int,
    cut_start: int,
    first_discarded_start: Optional[int],
    data_sha256: str,
    effective_train_sha256: str,
    seq_len: int,
    cleaning_active: bool,
) -> Dict[str, object]:
    """
    构造 ``data.processing.train_scaling`` 协议记录（schema
    ``smelt-isr/train-scaling/v1``）。

    ``support_sha256`` 由缩放支持的完全决定因子派生：语料
    指纹、有效训练集指纹、窗口长度、缩放因子、保留起点数与
    截断点位置。这些因子不变时支持逐位不变；任一因子变化
    （语料、清洗、seq_len、scale）都会改变指纹并被 resume /
    ``--compare`` 核对捕获。直接哈希逐起点支持列表对大语料
    代价过高（每起点 8 字节），决定因子派生是同构且廉价的
    折衷——决定因子本身就是逐位指纹过的内容。
    """
    if unscaled_window_starts <= 0:
        raise ValueError("未缩放窗口起点数必须是正数")
    if not 0 < kept_window_starts <= unscaled_window_starts:
        raise ValueError(
            "保留窗口起点数必须落在 (0, 未缩放窗口起点数]"
        )
    realized = kept_window_starts / unscaled_window_starts
    determinants = {
        "data_sha256": str(data_sha256),
        "effective_train_sha256": str(effective_train_sha256),
        "seq_len": int(seq_len),
        "scale": float(scale),
        "kept_window_starts": int(kept_window_starts),
        "cut_start": int(cut_start),
        "cleaning_active": bool(cleaning_active),
    }
    support_sha256 = hashlib.sha256(
        json.dumps(
            determinants,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return {
        "schema": "smelt-isr/train-scaling/v1",
        "mode": "legal_window_start_prefix",
        "scale": float(scale),
        "unscaled_window_starts": int(unscaled_window_starts),
        "kept_window_starts": int(kept_window_starts),
        "realized_fraction": round(realized, 9),
        "discarded_window_starts": int(
            unscaled_window_starts - kept_window_starts
        ),
        "last_kept_start": int(cut_start),
        "first_discarded_start": (
            None
            if first_discarded_start is None
            else int(first_discarded_start)
        ),
        "cleaning_computed_on_full_train": True,
        "val_test_untouched": True,
        "support_sha256": support_sha256,
    }


def train_scaling_cli_error(args: argparse.Namespace) -> Optional[str]:
    """
    ``--train-scale`` 的协议级前置校验（训练入口与数据计划
    入口共用）。缩放只作用于训练窗口的采样支持，不依赖群组
    边界；取值校验在此集中完成，构造期不再重复。
    """
    raw = getattr(args, "train_scale", None)
    if raw is None:
        return None
    try:
        validate_train_scale(raw)
    except ValueError as error:
        return str(error)
    return None


def resume_train_scaling_change_error(
    saved_sha256: Optional[object],
    current_sha256: Optional[str],
) -> Optional[str]:
    """
    检查续跑检查点的训练规模缩放指纹是否与当前一致。

    整体数据、split 与有效训练集指纹都相同，仍可能因为
    ``--train-scale`` 变化而改变训练窗口的采样支持：检查点
    对应的优化器/RNG 轨迹是在旧支持上累积的，续跑等于把两条
    不同数据支持的训练轨迹混在一起，必须拒绝。
    """
    if saved_sha256 is None or saved_sha256 == "":
        return None
    if not isinstance(saved_sha256, str):
        return (
            "resume 训练规模缩放指纹记录格式损坏（不是字符串）："
            "无法核对检查点与当前的 --train-scale 协议，拒绝"
            "续跑；请修复检查点或换用全新的 --out 目录从头训练。"
        )
    if current_sha256 is None or current_sha256 == "":
        return (
            "resume 训练规模缩放协议已变化：检查点在启用 "
            "--train-scale 的采样支持上训练，当前运行未启用"
            "缩放（或缩放因子被移除）。检查点对应旧的训练"
            "内容范围，续跑会把两套数据混成一条轨迹。请换用"
            "全新的 --out 目录与检查点从头训练。"
        )
    if not isinstance(current_sha256, str):
        return (
            "resume 当前训练规模缩放指纹记录格式损坏（不是"
            "字符串）：无法核对检查点与当前的 --train-scale "
            "协议，拒绝续跑；请重建数据缓存或换用全新的 "
            "--out 目录从头训练。"
        )
    if saved_sha256 == current_sha256:
        return None

    return (
        "resume 训练规模缩放指纹已变化（"
        f"{saved_sha256[:12]}... -> "
        f"{current_sha256[:12]}...）：--train-scale 或其与"
        "语料/清洗/窗口长度的相互作用发生了变化，训练窗口的"
        "采样支持随之改变。检查点对应旧的采样支持，续跑会把"
        "两套数据混成一条轨迹。请换用全新的 --out 目录与"
        "检查点从头训练。"
    )
