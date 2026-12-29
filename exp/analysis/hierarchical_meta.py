r"""层次贝叶斯元分析：跨种子证据合成。

把多种子实验单元的逐种子效应建模为层次模型：

    y_{ij} ~ Normal(theta_i, sigma_{ij}^2)        # 观测层：实验单元 i、种子 j 的效应
    theta_i ~ Normal(mu, tau^2)                     # 实验单元层：真实效应分布
    mu ~ Normal(0, 10^2)                            # 方法效应先验（弱信息）
    tau ~ HalfCauchy(0, 1)                          # 种子间异质性先验

对 tau 边际化后，逐种子观测的边际似然为：

    y_{ij} ~ Normal(mu, sigma_{ij}^2 + tau^2)

采用 Metropolis-Hastings 对 (mu, log_tau) 进行联合采样，给出方法效应
mu 与种子间异质性 tau 的完整后验分布，以及每个实验单元 theta_i 的
部分聚合（partial pooling）收缩估计。

本模块是 ``--compare`` 频率论管线（配对 t / Welch + Holm 校正 + TOST）
的**补充证据**，不替代任何判定；先验尺度必须随结果一起声明，不得
看到数据后再调整。全程无随机种子泄漏：所有随机来自显式传入的
``rng``。

输出 JSON 架构：``smelt-isr/meta-analysis-hierarchical-bayes/v1``。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from exp._helpers import _finite_float

HIERARCHICAL_META_SCHEMA = "smelt-isr/meta-analysis-hierarchical-bayes/v1"

# 默认先验尺度（必须随结果一起声明，不得看到数据后再调整）。
_DEFAULT_MU_PRIOR_SD = 10.0
_DEFAULT_TAU_PRIOR_SCALE = 1.0

# MCMC 默认设置。
_DEFAULT_N_CHAINS = 4
_DEFAULT_N_DRAWS = 2000
_DEFAULT_N_TUNE = 1000
_DEFAULT_RANDOM_SEED = 42
_DEFAULT_ADAPT_STEPS = 100

# MH 提议分布标准差（自适应调整目标接收率）。
_TARGET_ACCEPT = 0.234
_MIN_PROPOSAL_SD = 1e-4
_MAX_PROPOSAL_SD = 10.0

# HDI 计算用的分位数。
_HDI_CREDIBLE_MASS = 0.95


def _log_half_cauchy(x: float, scale: float) -> float:
    """Half-Cauchy 先验的 log 概率密度（x > 0）。"""
    if x <= 0.0:
        return -math.inf
    return math.log(2.0) - math.log(math.pi * scale) - math.log(1.0 + (x / scale) ** 2)


def _log_normal_pdf(x: np.ndarray, mean: float, sd: np.ndarray) -> np.ndarray:
    """Normal(log pdf)，支持数组输入。"""
    return -0.5 * np.log(2.0 * np.pi * sd * sd) - 0.5 * ((x - mean) / sd) ** 2


def _log_posterior(
    mu: float,
    log_tau: float,
    effects: np.ndarray,
    ses: np.ndarray,
    mu_prior_sd: float,
    tau_prior_scale: float,
) -> float:
    """层次模型边际后验的 log 密度（对 tau 边际化后）。

    参数:
        mu: 方法效应。
        log_tau: log 种子间异质性 sd。
        effects: 逐种子效应数组，形状 (n_obs,)。
        ses: 逐种子标准误数组，形状 (n_obs,)。
        mu_prior_sd: mu 的先验标准差。
        tau_prior_scale: tau 的 Half-Cauchy 先验尺度。
    """
    tau = math.exp(log_tau)
    if tau <= 0.0 or not math.isfinite(tau):
        return -math.inf
    # 边际似然：y ~ Normal(mu, se^2 + tau^2)
    variances = ses * ses + tau * tau
    log_lik = float(np.sum(_log_normal_pdf(effects, mu, np.sqrt(variances))))
    # 先验：mu ~ Normal(0, mu_prior_sd^2), tau ~ HalfCauchy(0, tau_prior_scale)
    # Jacobian：d tau / d log_tau = tau，log 先验需加 log(tau)
    log_prior_mu = float(_log_normal_pdf(np.array(mu), 0.0, np.array(mu_prior_sd)))
    log_prior_tau = _log_half_cauchy(tau, tau_prior_scale) + log_tau
    return float(log_lik + log_prior_mu + log_prior_tau)


def _propose(
    current: np.ndarray,
    proposal_sd: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """高斯随机游走提议。"""
    return current + rng.normal(0.0, 1.0, size=current.shape) * proposal_sd


def _adapt_proposal_sd(
    proposal_sd: np.ndarray,
    acceptance_rate: float,
    iteration: int,
    adapt_steps: int,
) -> np.ndarray:
    """Roberts–Rosenthal 自适应：按接收率上下调提议 sd。"""
    if iteration >= adapt_steps:
        return proposal_sd
    factor = math.exp(0.1 * (acceptance_rate - _TARGET_ACCEPT))
    factor = min(max(factor, 0.9), 1.1)
    new_sd = proposal_sd * factor
    return np.clip(new_sd, _MIN_PROPOSAL_SD, _MAX_PROPOSAL_SD)


def _window_acceptance_rate(window_accepts: int, window_steps: int) -> float:
    """自适应窗口内的接受率（分母是该窗口实际的提议次数）。

    此前把窗口内接受次数除以累计迭代数 ``t``：接受计数每 50 步清零，
    但分母持续增长，导致窗口接受率被系统性低估（例如第二个窗口实际
    接受率 ~0.74 会被记成 0.39），proposal_sd 朝反方向收缩。
    """
    if window_steps <= 0:
        return 0.0
    return float(window_accepts) / float(window_steps)


def _run_chain(
    effects: np.ndarray,
    ses: np.ndarray,
    mu_prior_sd: float,
    tau_prior_scale: float,
    n_draws: int,
    n_tune: int,
    n_adapt: int,
    seed: int,
    init_mu: float,
    init_log_tau: float,
) -> dict[str, np.ndarray]:
    """单条 MH 链。返回 mu、log_tau、tau 的后验样本。"""
    rng = np.random.default_rng(seed)
    n_total = n_tune + n_draws

    mu_samples = np.zeros(n_total)
    log_tau_samples = np.zeros(n_total)

    mu_curr = float(init_mu)
    log_tau_curr = float(init_log_tau)
    log_post_curr = _log_posterior(
        mu_curr, log_tau_curr, effects, ses, mu_prior_sd, tau_prior_scale
    )

    proposal_sd = np.array([0.1, 0.1])
    window_accepts = 0
    window_steps = 0

    for t in range(n_total):
        mu_prop, log_tau_prop = _propose(np.array([mu_curr, log_tau_curr]), proposal_sd, rng)
        log_post_prop = _log_posterior(
            mu_prop, log_tau_prop, effects, ses, mu_prior_sd, tau_prior_scale
        )
        log_alpha = log_post_prop - log_post_curr
        if math.log(rng.random()) < log_alpha:
            mu_curr, log_tau_curr = mu_prop, log_tau_prop
            log_post_curr = log_post_prop
            window_accepts += 1
        window_steps += 1

        mu_samples[t] = mu_curr
        log_tau_samples[t] = log_tau_curr

        if t < n_adapt and t % 50 == 0 and t > 0:
            recent_accept = _window_acceptance_rate(window_accepts, window_steps)
            proposal_sd = _adapt_proposal_sd(proposal_sd, recent_accept, t, n_adapt)
            window_accepts = 0
            window_steps = 0

    tau_samples = np.exp(log_tau_samples)
    return {
        "mu": mu_samples[n_tune:],
        "log_tau": log_tau_samples[n_tune:],
        "tau": tau_samples[n_tune:],
    }


def _hdi(samples: np.ndarray, credible_mass: float = _HDI_CREDIBLE_MASS) -> tuple[float, float]:
    """最高后验密度区间（单变量，最短可信区间）。"""
    sorted_samples = np.sort(samples)
    n = len(sorted_samples)
    n_include = int(np.ceil(credible_mass * n))
    n_include = max(n_include, 1)
    if n_include >= n:
        return float(sorted_samples[0]), float(sorted_samples[-1])
    window_widths = sorted_samples[n_include - 1 :] - sorted_samples[: n - n_include + 1]
    start_idx = int(np.argmin(window_widths))
    return float(sorted_samples[start_idx]), float(sorted_samples[start_idx + n_include - 1])


def _posterior_summary(samples: np.ndarray, name: str) -> dict[str, Any]:
    """对一维后验样本做汇总：均值、标准差、HDI、尾概率。"""
    samples = np.asarray(samples, dtype=float)
    mean = float(np.mean(samples))
    sd = float(np.std(samples, ddof=1)) if len(samples) > 1 else 0.0
    hdi_low, hdi_high = _hdi(samples)
    p_gt_zero = float(np.mean(samples > 0.0))
    p_lt_zero = float(np.mean(samples < 0.0))
    return {
        name: mean,
        f"{name}_sd": sd,
        f"{name}_hdi_low": hdi_low,
        f"{name}_hdi_high": hdi_high,
        f"{name}_p_gt_zero": p_gt_zero,
        f"{name}_p_lt_zero": p_lt_zero,
        f"{name}_n_eff": len(samples),
    }


@dataclass
class HierarchicalMetaResult:
    """层次贝叶斯元分析结果。"""

    schema: str = HIERARCHICAL_META_SCHEMA
    n_units: int = 0
    n_observations: int = 0
    mu_prior_sd: float = _DEFAULT_MU_PRIOR_SD
    tau_prior_scale: float = _DEFAULT_TAU_PRIOR_SCALE
    n_chains: int = _DEFAULT_N_CHAINS
    n_draws: int = _DEFAULT_N_DRAWS
    n_tune: int = _DEFAULT_N_TUNE
    random_seed: int = _DEFAULT_RANDOM_SEED

    mu_mean: float | None = None
    mu_sd: float | None = None
    mu_hdi_low: float | None = None
    mu_hdi_high: float | None = None
    mu_p_gt_zero: float | None = None
    mu_p_lt_zero: float | None = None

    tau_mean: float | None = None
    tau_sd: float | None = None
    tau_hdi_low: float | None = None
    tau_hdi_high: float | None = None
    tau_p_gt_zero: float | None = None

    unit_estimates: list[dict[str, Any]] = field(default_factory=list)
    chain_diagnostics: list[dict[str, Any]] = field(default_factory=list)
    convergence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "n_units": self.n_units,
            "n_observations": self.n_observations,
            "priors": {
                "mu_prior_sd": self.mu_prior_sd,
                "tau_prior_scale": self.tau_prior_scale,
            },
            "mcmc": {
                "n_chains": self.n_chains,
                "n_draws": self.n_draws,
                "n_tune": self.n_tune,
                "random_seed": self.random_seed,
            },
            "method_effect": {
                "mu": self.mu_mean,
                "mu_sd": self.mu_sd,
                "mu_hdi_95_low": self.mu_hdi_low,
                "mu_hdi_95_high": self.mu_hdi_high,
                "mu_p_gt_zero": self.mu_p_gt_zero,
                "mu_p_lt_zero": self.mu_p_lt_zero,
            },
            "between_seed_heterogeneity": {
                "tau": self.tau_mean,
                "tau_sd": self.tau_sd,
                "tau_hdi_95_low": self.tau_hdi_low,
                "tau_hdi_95_high": self.tau_hdi_high,
                "tau_p_gt_zero": self.tau_p_gt_zero,
            },
            "unit_estimates": self.unit_estimates,
            "chain_diagnostics": self.chain_diagnostics,
            "convergence": self.convergence,
        }


def _gelman_rubin(chains: np.ndarray) -> float:
    """R-hat（潜在规模缩小因子），链数 ≥2、每条链长度 ≥2。"""
    n_chains, n_draws = chains.shape
    if n_chains < 2 or n_draws < 2:
        return float("nan")
    chain_means = np.mean(chains, axis=1)
    grand_mean = float(np.mean(chain_means))
    between_var = n_draws * float(np.var(chain_means, ddof=1))
    within_var = float(np.mean([np.var(chains[c], ddof=1) for c in range(n_chains)]))
    if within_var <= 0.0:
        return 1.0
    est_var = (n_draws - 1) / n_draws * within_var + between_var / n_draws
    r_hat = math.sqrt(est_var / within_var)
    return float(r_hat)


def _valid_observations(observations: Any) -> list[tuple[float, float]]:
    """采样器与逐单元估计共用的观测筛选：返回成对的 ``(effect, se)``。

    任一缺失、非数值（含 bool）、非有限或 ``se <= 0`` 的观测整条
    丢弃。两处必须用同一份筛选：此前逐单元估计对 effect 与 se 分别
    按不同条件过滤，列表可能错位或长度不等，``n_seeds`` /
    ``raw_mean`` 会把采样时已丢弃的观测算进来（NaN 效应还会让
    ``raw_mean`` 变成 NaN，写出 JSON（``allow_nan=False``）时崩溃）。
    """
    pairs: list[tuple[float, float]] = []
    for obs in observations or []:
        if not isinstance(obs, dict):
            continue
        eff = _finite_float(obs.get("effect"))
        se = _finite_float(obs.get("se"))
        if eff is None or se is None or se <= 0.0:
            continue
        pairs.append((eff, se))
    return pairs


def run_hierarchical_meta_analysis(
    units: list[dict[str, Any]],
    *,
    mu_prior_sd: float = _DEFAULT_MU_PRIOR_SD,
    tau_prior_scale: float = _DEFAULT_TAU_PRIOR_SCALE,
    n_chains: int = _DEFAULT_N_CHAINS,
    n_draws: int = _DEFAULT_N_DRAWS,
    n_tune: int = _DEFAULT_N_TUNE,
    n_adapt: int = _DEFAULT_ADAPT_STEPS,
    random_seed: int = _DEFAULT_RANDOM_SEED,
) -> HierarchicalMetaResult:
    """对多实验单元 × 多种子的效应做层次贝叶斯元分析。

    参数:
        units: 实验单元列表，每项为
            ``{"unit": str, "seed": int, "effect": float, "se": float}``；
            ``effect`` 为变体-对照的逐种子差值（例如 Δ val_loss），
            ``se`` 为该差值的标准误。
        mu_prior_sd: 方法效应 mu 的 Normal 先验标准差。
        tau_prior_scale: 种子间异质性 tau 的 Half-Cauchy 先验尺度。
        n_chains: MCMC 链条数。
        n_draws: 每条链后验样本数（烧入后）。
        n_tune: 每条链烧入样本数。
        n_adapt: 自适应步数。
        random_seed: 主随机种子（各链在此基础上错开）。

    返回:
        HierarchicalMetaResult，含方法效应后验、种子间异质性后验、
        各单元部分聚合估计与链诊断（R-hat）。
    """
    # 将数据展平为逐种子观测。
    all_effects: list[float] = []
    all_ses: list[float] = []
    unit_index: list[int] = []
    for u_idx, unit in enumerate(units):
        for eff, se in _valid_observations(unit.get("observations", [])):
            all_effects.append(eff)
            all_ses.append(se)
            unit_index.append(u_idx)

    n_units = len(units)
    n_obs = len(all_effects)
    if n_obs < 2:
        return HierarchicalMetaResult(
            n_units=n_units,
            n_observations=n_obs,
            mu_prior_sd=mu_prior_sd,
            tau_prior_scale=tau_prior_scale,
            n_chains=n_chains,
            n_draws=n_draws,
            n_tune=n_tune,
            random_seed=random_seed,
        )

    effects = np.array(all_effects, dtype=float)
    ses = np.array(all_ses, dtype=float)
    unit_index = np.array(unit_index, dtype=int)

    # 初始值：mu 取加权均值，log_tau 取 0（tau=1）。
    weights = 1.0 / (ses * ses)
    init_mu = float(np.sum(weights * effects) / np.sum(weights))
    init_log_tau = 0.0

    # 多链采样。
    chain_results: list[dict[str, np.ndarray]] = []
    for c in range(n_chains):
        chain_seed = random_seed + 1000 * c + 1
        chain_results.append(
            _run_chain(
                effects,
                ses,
                mu_prior_sd,
                tau_prior_scale,
                n_draws,
                n_tune,
                n_adapt,
                chain_seed,
                init_mu,
                init_log_tau,
            )
        )

    # 聚合所有链的后验样本。
    all_mu = np.concatenate([cr["mu"] for cr in chain_results])
    all_tau = np.concatenate([cr["tau"] for cr in chain_results])

    mu_summary = _posterior_summary(all_mu, "mu")
    tau_summary = _posterior_summary(all_tau, "tau")

    # R-hat 诊断。
    mu_chains = np.array([cr["mu"] for cr in chain_results])
    tau_chains = np.array([cr["tau"] for cr in chain_results])
    r_hat_mu = _gelman_rubin(mu_chains)
    r_hat_tau = _gelman_rubin(tau_chains)

    # 各单元的部分聚合估计（后验均值，用链合并样本近似 E[theta_i | y]）。
    # 对 normal-normal 模型，theta_i 的后验均值可近似为
    #   theta_i_hat = (y_i_bar / se_i_bar^2 + mu / tau^2) / (1/se_i_bar^2 + 1/tau^2)
    # 这里用后验均值 mu、tau 做经验贝叶斯收缩（简化版，不抽取 theta_i 链）。
    mu_post = float(np.mean(all_mu))
    tau_post = float(np.mean(all_tau))
    unit_estimates: list[dict[str, Any]] = []
    for u_idx, unit in enumerate(units):
        pairs = _valid_observations(unit.get("observations", []))
        if not pairs:
            continue
        effs = np.array([eff for eff, _ in pairs], dtype=float)
        ses_i = np.array([se for _, se in pairs], dtype=float)
        y_bar = float(np.mean(effs))
        se_bar = float(np.sqrt(np.mean(ses_i * ses_i) / len(ses_i)))
        # 收缩系数：tau^2 / (se_bar^2 + tau^2)
        shrink = tau_post * tau_post / (se_bar * se_bar + tau_post * tau_post)
        theta_hat = mu_post + shrink * (y_bar - mu_post)
        unit_estimates.append(
            {
                "unit": unit.get("unit", f"unit_{u_idx}"),
                "n_seeds": len(effs),
                "raw_mean": y_bar,
                "raw_se": se_bar,
                "shrunk_estimate": float(theta_hat),
                "shrinkage": float(shrink),
            }
        )

    result = HierarchicalMetaResult(
        n_units=n_units,
        n_observations=n_obs,
        mu_prior_sd=mu_prior_sd,
        tau_prior_scale=tau_prior_scale,
        n_chains=n_chains,
        n_draws=n_draws,
        n_tune=n_tune,
        random_seed=random_seed,
        mu_mean=mu_summary["mu"],
        mu_sd=mu_summary["mu_sd"],
        mu_hdi_low=mu_summary["mu_hdi_low"],
        mu_hdi_high=mu_summary["mu_hdi_high"],
        mu_p_gt_zero=mu_summary["mu_p_gt_zero"],
        mu_p_lt_zero=mu_summary["mu_p_lt_zero"],
        tau_mean=tau_summary["tau"],
        tau_sd=tau_summary["tau_sd"],
        tau_hdi_low=tau_summary["tau_hdi_low"],
        tau_hdi_high=tau_summary["tau_hdi_high"],
        tau_p_gt_zero=tau_summary["tau_p_gt_zero"],
        unit_estimates=unit_estimates,
        chain_diagnostics=[
            {"chain": c, "r_hat_mu": r_hat_mu, "r_hat_tau": r_hat_tau} for c in range(n_chains)
        ],
        convergence={
            "r_hat_mu": r_hat_mu,
            "r_hat_tau": r_hat_tau,
            "converged": bool(
                math.isfinite(r_hat_mu)
                and math.isfinite(r_hat_tau)
                and r_hat_mu < 1.1
                and r_hat_tau < 1.1
            ),
        },
    )
    return result


def format_hierarchical_meta_summary(result: HierarchicalMetaResult) -> str:
    """把 HierarchicalMetaResult 格式化为人类可读的文本摘要。"""
    lines: list[str] = []
    lines.append("[层次贝叶斯元分析] 跨种子证据合成（补充 --compare 频率论管线）")
    lines.append(f"  实验单元数={result.n_units}，逐种子观测数={result.n_observations}")
    lines.append(
        f"  先验：mu ~ Normal(0, {result.mu_prior_sd}^2)，tau ~ HalfCauchy(0, {result.tau_prior_scale})"
    )
    lines.append(
        f"  MCMC：{result.n_chains} 链 × {result.n_draws} 后验样本（烧入 {result.n_tune}）"
    )

    if result.mu_mean is not None:
        lines.append("  方法效应 mu（变体-对照）：")
        lines.append(f"    后验均值={result.mu_mean:+.4f}  sd={result.mu_sd:.4f}")
        lines.append(f"    95% HDI=[{result.mu_hdi_low:+.4f}, {result.mu_hdi_high:+.4f}]")
        lines.append(f"    P(mu>0)={result.mu_p_gt_zero:.3f}  P(mu<0)={result.mu_p_lt_zero:.3f}")

    if result.tau_mean is not None:
        lines.append("  种子间异质性 tau：")
        lines.append(f"    后验均值={result.tau_mean:.4f}  sd={result.tau_sd:.4f}")
        lines.append(f"    95% HDI=[{result.tau_hdi_low:.4f}, {result.tau_hdi_high:.4f}]")
        lines.append(f"    P(tau>0)={result.tau_p_gt_zero:.3f}")

    if result.convergence:
        conv = result.convergence
        lines.append(
            f"  收敛诊断：R-hat(mu)={conv.get('r_hat_mu', float('nan')):.3f}  "
            f"R-hat(tau)={conv.get('r_hat_tau', float('nan')):.3f}  "
            f"收敛={'是' if conv.get('converged') else '否'}"
        )

    if result.unit_estimates:
        lines.append("  各单元部分聚合估计（经验贝叶斯收缩）：")
        for est in result.unit_estimates:
            lines.append(
                f"    {est['unit']}: n_seeds={est['n_seeds']}  "
                f"raw_mean={est['raw_mean']:+.4f}  "
                f"shrunk={est['shrunk_estimate']:+.4f}  "
                f"shrinkage={est['shrinkage']:.2f}"
            )

    lines.append(
        "  注：此为频率论判定的补充证据，不替代 Holm 校正 t 检验或 TOST 等价性；"
        "先验尺度必须随结果一起声明，不得看到数据后再调整。"
    )
    return "\n".join(lines)


def write_hierarchical_meta_json(
    result: HierarchicalMetaResult,
    output_path: str | Path,
) -> None:
    """把结果写入 JSON 文件（原子写入）。"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, ensure_ascii=False, indent=2, allow_nan=False)
    tmp.replace(path)


def _read_units_from_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """从 JSONL 读取实验单元：每行一个 {"unit":..., "seed":..., "effect":..., "se":...}。"""
    path = Path(path)
    units_map: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            unit_name = str(rec.get("unit", ""))
            seed = int(rec.get("seed", -1))
            effect = _finite_float(rec.get("effect"))
            se = _finite_float(rec.get("se"))
            if effect is None or se is None or se <= 0.0:
                continue
            if unit_name not in units_map:
                units_map[unit_name] = {"unit": unit_name, "observations": []}
            units_map[unit_name]["observations"].append(
                {
                    "seed": seed,
                    "effect": effect,
                    "se": se,
                }
            )
    return list(units_map.values())


def validate_hierarchical_meta_options(options: dict[str, Any]) -> list[str]:
    """校验 CLI 选项，返回错误信息列表（空表示通过）。"""
    errors: list[str] = []
    if options.get("mu_prior_sd", _DEFAULT_MU_PRIOR_SD) <= 0:
        errors.append("--mu-prior-sd 必须为正数")
    if options.get("tau_prior_scale", _DEFAULT_TAU_PRIOR_SCALE) <= 0:
        errors.append("--tau-prior-scale 必须为正数")
    if options.get("n_chains", _DEFAULT_N_CHAINS) < 2:
        errors.append("--n-chains 必须 ≥2（R-hat 需要多链）")
    if options.get("n_draws", _DEFAULT_N_DRAWS) < 100:
        errors.append("--n-draws 建议 ≥100")
    return errors


def main_cli(argv: list[str] | None = None) -> int:
    """命令行入口：读取 JSONL 逐种子效应，输出层次贝叶斯元分析 JSON。"""
    import argparse

    parser = argparse.ArgumentParser(
        description="层次贝叶斯元分析：跨种子证据合成（补充 --compare 频率论管线）"
    )
    parser.add_argument(
        "--units-jsonl", required=True, help="逐种子效应 JSONL 文件（unit/seed/effect/se）"
    )
    parser.add_argument("--output", required=True, help="输出 JSON 路径")
    parser.add_argument(
        "--mu-prior-sd", type=float, default=_DEFAULT_MU_PRIOR_SD, help="mu 先验标准差（默认 10.0）"
    )
    parser.add_argument(
        "--tau-prior-scale",
        type=float,
        default=_DEFAULT_TAU_PRIOR_SCALE,
        help="tau 先验尺度（默认 1.0）",
    )
    parser.add_argument(
        "--n-chains", type=int, default=_DEFAULT_N_CHAINS, help="MCMC 链条数（默认 4）"
    )
    parser.add_argument(
        "--n-draws", type=int, default=_DEFAULT_N_DRAWS, help="每条链后验样本数（默认 2000）"
    )
    parser.add_argument(
        "--n-tune", type=int, default=_DEFAULT_N_TUNE, help="每条链烧入样本数（默认 1000）"
    )
    parser.add_argument(
        "--random-seed", type=int, default=_DEFAULT_RANDOM_SEED, help="主随机种子（默认 42）"
    )
    args = parser.parse_args(argv)

    errors = validate_hierarchical_meta_options(
        {
            "mu_prior_sd": args.mu_prior_sd,
            "tau_prior_scale": args.tau_prior_scale,
            "n_chains": args.n_chains,
            "n_draws": args.n_draws,
        }
    )
    if errors:
        for err in errors:
            print(f"[error] {err}")
        return 2

    units = _read_units_from_jsonl(args.units_jsonl)
    if not units:
        print("[error] 未读取到有效的实验单元观测")
        return 2

    result = run_hierarchical_meta_analysis(
        units,
        mu_prior_sd=args.mu_prior_sd,
        tau_prior_scale=args.tau_prior_scale,
        n_chains=args.n_chains,
        n_draws=args.n_draws,
        n_tune=args.n_tune,
        random_seed=args.random_seed,
    )
    print(format_hierarchical_meta_summary(result))
    write_hierarchical_meta_json(result, args.output)
    print(f"[json] 已写入 {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main_cli())
