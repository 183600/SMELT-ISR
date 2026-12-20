# 逐运行影响归因与稳健位置敏感性（run_influence）

``scripts/run_influence.py`` 把 ``exp.analysis.run_influence`` 接成
只读的事后入口：读取 ``--compare --compare-report`` 落盘的
``comparison_analysis.json``，对每个携带逐种子配对差值
（``paired_differences``）的对比回答两个统计报告通常不回答的问题：

1. **headline 效应由哪些运行驱动？**（逐运行影响归因）
2. **换成不依赖均值的位置估计后，结论的方向与量级是否还成立？**
   （稳健位置敏感性）

## 动机：现有保障各自回答的侧面

| 已有保障 | 回答的问题 | 不回答的问题 |
|---|---|---|
| ``fragility``（part_025） | 删 k 个种子后失去显著性 | 不指认具体运行、不量化单次删除对效应**量级**的拉动 |
| ``paired_diagnostics`` / ``[assumptions]`` | 差值分布是否偏离正态 | 只说「分布可能不正常」，不说「谁在拉」 |
| Wilcoxon / ``restricted_permutation`` | 非参检验 p 值是否一致 | 只给检验结论，不给稳健位置估计的量级 |
| ``seed_stability`` | 对半切分与下一种子预测区间 | 抽样层面，不做逐运行归因 |

一个被极端种子拉动的 Δ 与一个稳定的 Δ 可以给出同样的 p 值；
本工具把这一层显式化。

## 统计口径

对每个对比（逐种子配对差值 d₁…dₙ，n ≥ 3）：

### 逐运行影响（DFBETA 口径）

- 删除第 i 个运行后的均值差 Δ_(−i) 与影响量
  DFBETAᵢ = Δ − Δ_(−i)；
- 截断点 |DFBETAᵢ| ≥ 2·SE_(−i)，其中 SE_(−i) 是**删除该运行后**
  的标准误（externally studentized 口径；Belsley–Kuh–Welsch 的
  DFBITS 用 MSE₍ᵢ₎ 同理）。全样本 SE 会被主导运行自己抬高，
  造成「离群点掩蔽」（masking）：一个占效应八成的运行在 n=6 时
  把 SE 抬到与自身 DFBETA 同量级，经典全样本 2·SE 截断会漏报；
  LOO 口径不受影响；
- 影响占比 |Δ − Δ_(−i)| / |Δ|；|share| ≥ 0.5 的运行单独标记
  「headline 效应的一多半来自一个运行」（SE 判据在强信号小样本
  下会漏报，占比判据兜底）；
- 两条判据任一触发即记 ``influence_sensitive``，影响的种子逐条
  列出（标签来自 ``paired_seeds``）。

### 稳健位置估计

- **Hodges–Lehmann 估计**：Walsh 平均 (dᵢ+dⱼ)/2 (i≤j) 的中位数，
  Wilcoxon 符号秩对应的总体位移估计；对单个异常值有界（一个
  极端点最多影响 n+1 个 Walsh 平均的中位位置），而均值会被
  无界拉动；
- **对称截尾均值**（默认每侧 20%；n<5 时退化为普通均值）；
- **中位数**；
- **配对秩双列相关** r_rb ∈ [-1, 1]（matched-pairs
  rank-biserial）：非参效应量，+1 = 全部差值同向，0 = 对称，
  与均值口径的 Hedges' g 互补。

### 稳健一致性判定（``robust_agreement``）

| 判定 | 含义 |
|---|---|
| ``agree`` | 方向一致且 \|HL\| ≥ 0.5·\|Δ\| |
| ``direction_flip`` | 方向相反（结论方向依赖估计量选择） |
| ``attenuated`` | 方向一致但 \|HL\| < 0.5·\|Δ\|（量级可能被重尾差值抬高） |
| ``degenerate`` | Δ ≈ 0 或样本不足，无方向可对齐 |

### 单对比 verdict（按严重度取最高）

``direction_sensitive``（major）→ ``magnitude_attenuated``（major）
→ ``influence_sensitive``（minor）→ ``robust``；全零差值记
``zero_effect``；无配对差值或 n < 3 记 ``not_evaluable``（删一个
运行后剩 1-2 个值，LOO 影响退化）。

## 输出

```bash
python scripts/run_influence.py --from-json out/comparison_analysis.json \
  --out out/run_influence.json --dfbeta-cutoff 2.0 --trim-fraction 0.2
```

- 报告写入独立 JSON（默认 ``<stem>.run_influence.json``），
  schema ``smelt-isr/run-influence-posthoc/v1``，逐对比给出
  profile（逐运行 DFBETA、SE_(−i)、影响占比、判据）与 verdict；
- 终端摘要：判定分布、每个对比一行（Δ、HL、r_rb、最大影响占比
  与影响运行标签）、逐类 advisory；
- 没有可分析对比时仍写出带原因的报告并以退出码 0 结束（「不可
  用」本身是需要归档的方法学信息）；输入缺失/损坏或选项非法以
  退出码 2 结束。

## 解读限制（口径声明）

- **headline 判定不变**：仍是预注册口径（配对 t + 符号翻转 +
  Holm）。本报告只回答「结论对估计量选择与个别运行的依赖程度」，
  不产生新的 p 值家族、不改任何已有判定；
- 2·SE_(−i) 与 0.5 占比都是描述性惯例阈值，不是检验；报告同时
  给出原始量，读者可自行换阈值（``--dfbeta-cutoff``）；
- DFBETA 回答「哪个运行在拉动」，不回答「该运行是否应被剔除」：
  异常运行的处置应走 ``[numerical]`` / 失败率口径与预注册的
  排除规则，而不是按影响大小事后删运行（那会引入新的选择偏差）；
  增加独立种子比引用单个点估计更能稳定结论；
- 混杂对比（``confounded``）的影响画像仅供参考，结论本身不可
  归因；
- 配对差值顺序即 ``paired_seeds`` 顺序；标签缺失时按索引标注，
  非有限差值被剔除并计入 n。
