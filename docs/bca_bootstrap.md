# BCa（偏差校正加速）bootstrap 区间

本文档记录 `exp/analysis/bca_bootstrap.py` 与
`scripts/bca_sensitivity.py` 的方法学定位、口径与使用方式。
它补齐的是 `exp/analysis/seed_stability.py` 口径声明中明确记载的
缺口：percentile 区间对偏态/有偏分布存在**与重分次数 B 无关的
系统偏差**，且「BCa 未实现」。

## 1. 动机

仓库全部 bootstrap/置换区间（群组聚类 bootstrap、评估窗口两层
bootstrap、路由干预的 `loss_delta_ci95`、负对照置换）都是
**percentile** 口径（`exp/part_011_metrics.py` 的
`_percentile_interval`，线性插值）。percentile 区间的已知缺陷：

- **偏差**：bootstrap 分布的中位数不等于点估计时（有偏统计量、
  偏态数据），区间整体错位；种子数 n=3~12 的配对差值均值正是
  小样本、易偏态的场景；
- **加速缺失**：统计量对单点扰动的敏感度有偏度时（离群种子），
  区间端点的非线性位移不被捕捉。

BCa（bias-corrected and accelerated，Efron 1987）用两个标量修正
这两层：偏差校正 `z0 = Φ⁻¹(#{θ* < θ̂}/B)` 与 jackknife 加速
`a = Σ(θ̄ⱼ-θ̂₍ᵢ₎)³ / (6·[Σ(θ̄ⱼ-θ̂₍ᵢ₎)²]^(3/2))`，再把置信端点的
标准正态分位映射到调整分位
`α* = Φ(z0 + (z0+z_α)/(1 - a·(z0+z_α)))`。

## 2. 定位与边界

- **事后敏感性证据，不改判定**：BCa 不进入任何 p 值家族，不改变
  Holm/TOST/多重校正的任何结论；预注册口径的显著性判定仍以
  主管线（配对 t + 符号翻转 + Holm）为准。与贝叶斯补充分析
  （`exp/analysis/bayesian.py`）同一「并行证据」定位。
- **0 覆盖对照只在 95% 水平下做**：主管线对比行的 `ci95_low/high`
  是 95% 约定；`--level ≠ 0.95` 时脚本只报告 BCa 区间本身。
- **退化显式落盘**：常数数据（零重抽样方差）、偏差计数占比 0/1、
  加速分母为 0（BCa 退化为 BC）、调整分位分母 ≤0 时回退
  percentile，`fallback` 字段记录原因，绝不静默。
- **确定性**：重抽用局部 `random.Random(seed)`（不触碰全局
  RNG）；对比层逐对比种子由 `blake2b(标签|基线种子)` 派生
  （与路由干预 bootstrap 种子同一约定）。同输入同种子逐位一致。

## 3. 使用

```bash
# 对 --compare --compare-report 已落盘的分析补算 BCa 区间（只读）
python scripts/bca_sensitivity.py --from-json out/comparison_analysis.json

# 指定输出与重分次数
python scripts/bca_sensitivity.py --from-json out/comparison_analysis.json \
  --out out/bca_sensitivity.json --n-resamples 20000 --seed 20261217
```

输出 `<stem>.bca_sensitivity.json`（`smelt-isr/bca-sensitivity-posthoc/v1`）：

- `bca_sensitivity.entries[]`：每对比的 BCa 区间、主管线区间、
  `zero_crossing` 四类判定（`both_exclude_zero` /
  `both_include_zero` / `pipeline_exclude_bca_include` /
  `pipeline_include_bca_exclude`）、区间宽度相对变化与回退原因；
- `bca_sensitivity.advisories`：存在区间证据翻转或退化回退时的
  汇总提示；
- 库入口：`exp.analysis.bca_bootstrap.bca_bootstrap_interval`
  （任意统计量 + jackknife）与
  `run_bca_contrast_sensitivity`（对比行批量）。

## 4. 解读

- `pipeline_exclude_bca_include`：主管线 95% CI 不含 0、BCa 含
  0——该对比的区间证据对区间构造方式敏感，报告应披露（headline
  判定不变，但不宜写成「方向上稳健」）。
- `pipeline_include_bca_exclude`：BCa 证据更强，可作为加种子前
  的旁证，不改变预注册口径的判定。
- `z0` 与 `a` 本身有诊断价值：`|z0|` 大说明点估计有偏；`|a|` 大
  说明存在离群种子主导的偏度——结合 `fragility_summary` 的
  leave-one-out 解读。
- BCa 对 n≥3 的配对差值最有意义；n=2 时 jackknife 加速恒为 0
  （仅剩偏差校正），报告以 `notes` 记录。

## 5. 测试

`tests/_core_BcaBootstrapTests.py` 覆盖：对称数据下 BCa≈percentile、
右偏数据 `z0>0`、常数数据回退、n<2 不可用、水平嵌套、自定义
统计量、同种子逐位一致、0 覆盖判定四类组合、事后脚本入口/
确定性/退出码。
