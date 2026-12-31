# SMELT-ISR 实验决策树

根据你的研究问题（RQ）选择合适的运行模式与对照组。核心原则：**延迟合并的收益不能归因于额外计算或更多轨迹，必须用等计算量/等合并时机的对照来隔离。** 只跑 `A`/`B` 而不跑配套对照，结论无法归因。

决策前先明确：你的主指标是什么？是否已用 `--budget-match smelt` 按完整计算图核对每 token FLOPs？

---

## 第一步：明确研究问题

| RQ | 核心问题 | 主指标建议 | 必需的对照 |
|----|---------|-----------|-----------|
| **RQ1** | 延迟合并是否优于原始 SMELT？ | `val_loss_at_common_step` / `val_loss_curve_mean_to_common_step` | `smelt`（基线）、`local_base_k2`（只改合并时机）、`local_base`（等专家计算量）、`B_early`（B 的等计算量合并位置） |
| **RQ2** | $k_1$ 与 $k_2$ 的分配比例如何影响结果？ | 按 `--budget-match smelt` 核对完整计算图后的验证损失 | 同一预算下的不同 $(k_1,k_2)$ 网格；不能只用 $k_1k_2 \approx 2k$ 做预算匹配 |
| **RQ3** | 第二轮是否会选择与第一轮不同的专家？ | `routing_jaccard_branch`（含 `jaccard_chance_*` 机会水平） | 同一运行的 `routing_analysis`，结合 `--routing-interventions` 干预 |
| **RQ4** | 延迟合并是否改善专家专门化？ | 路由熵、专家负载分布、`expert_drop` Δloss | `--routing-interventions`（`routing_shuffle` / `expert_drop`），BH FDR 校正 |
| **RQ5** | 循环深度 r 的收益是单调、饱和还是反转？ | `val_loss_at_common_step`（逐 r 档，`--budget-match smelt` 核对） | `r∈{1,2,3}`（`smelt @ r=1` 与 `base` 位级等价，作对照锚点）；需要归因循环深度本身时补 `r∈{2,3} × residual_scaling∈{paper,global}` 的 2×2 |

---

## 第二步：按 RQ 选择模式组合

### RQ1：延迟合并是否优于原始 SMELT？

**最小完整组合（6 模式）：**
```
base, smelt, local_base, local_base_k2, A, B
```

| 模式 | 作用 | 不能缺的原因 |
|------|------|-------------|
| `base` | 未循环 MoE 基线 | 论文 Baseline/SMELT 对照，middle 只执行一次 |
| `smelt` | 原始 SMELT（循环两次，1/r 残差） | 延迟合并的直接基线 |
| `local_base_k2` | 立即合并，第二轮宽度 k2 | **只改变合并时机**——回答「延迟合并本身」 |
| `local_base` | 立即合并，第二轮宽度 min(E,k1·k2) | **等专家计算量**——回答「等计算量下的性能」 |
| `A` | 局部延迟合并 | 项目提出的局部方案 |
| `B` | 全局延迟合并 | 项目提出的全局方案 |

**B 专用附加对照：**
```
B_early
```
- 分支数与 Attention/MoE 执行次数与 B **完全相同**，只把合并位置提前。B 的优势不能再归因于「多算」「多轨迹」或「更多 Attention」。

**命令示例（6 个种子，稳健双检验下限）：**
```bash
python experiment.py --data corpus.txt --out runs/rq1 \
  --seeds 42 43 44 45 46 47 \
  --suite-modes base smelt local_base local_base_k2 A B B_early \
  --common-step 2000 --steps 2000 \
  --run-order counterbalanced --run-order-seed 20261022 \
  --hypothesis "延迟合并在完整计算图匹配下改善验证损失" --rq RQ1
```

**对比运行：**
```bash
python experiment.py --compare runs/rq1/*_seed42 \
  --compare-baseline smelt \
  --compare-metric val_loss_at_common_step \
  --compare-csv analysis/contrast.csv \
  --compare-report analysis/comparison_analysis.json
```

**反模式（避免）：**
- ❌ 只跑 `smelt` → `A`：无法区分「延迟合并」与「第二轮更多专家执行」
- ❌ 只跑 `smelt` → `B`：无法区分「延迟合并」与「分支化 Attention/MoE 的额外计算」
- ❌ 只跑 `local_base` → `A`：`local_base` 改变了合并时机 **和** 第二轮宽度，不能作为「只改合并时机」的对照

---

### RQ2：$k_1$ 与 $k_2$ 的分配比例如何影响结果？

**预算匹配是硬门：** A 的每 token 专家执行次数是 $k_1 + k_1k_2$（不是 $k_1k_2$），B 还要计入分支创建后的 Attention/MoE。**不能只用 $k_1k_2 \approx 2k$ 做预算匹配。**

**操作：**
1. 用 `--budget-match smelt` 按完整计算图核对每 token FLOPs
2. `budget_match_report` 用完整计算图搜索整数 k2（A/local 系列）或 (k1,k2) 网格（B 系列）
3. 报告实测/解析 FLOPs 比例
4. 同一预算下比较不同 $(k_1,k_2)$ 分配

**命令示例：**
```bash
python experiment.py --data corpus.txt --mode A --top-k 2 --k1 2 --k2 2 \
  --budget-match smelt --out runs/A_k1_2_k2_2 --seed 42
python experiment.py --data corpus.txt --mode A --top-k 2 --k1 1 --k2 4 \
  --budget-match smelt --out runs/A_k1_1_k2_4 --seed 42
```

**反模式（避免）：**
- ❌ 只匹配 $k_1k_2 \approx 2 \cdot top_k$：漏掉第一阶段 $k_1$ 次执行成本
- ❌ `base` 与 `smelt` 循环次数不同，不能用同一个预算门

---

### RQ5：循环深度 r 的剂量-响应如何？

**为什么不能只跑 r=2：** 论文固定 r=2，但「循环两次是甜点还是任意
选择」只有剂量-响应数据能回答。`Config.loop_depth`（CLI
`--loop-depth`，仅 `mode=smelt` 可改，上限 16）把 r 纳入消融空间。

**设计要点：**
1. 档位：至少 `r∈{1,2,3}`；`smelt @ r=1` 与 `base` 在同种子同初始化
   下**逐位相等**，是免训练的对照锚点（可只跑其一，另一档用位级
   等价声明）
2. 预算匹配硬门：每 token FLOPs 随 r 线性放大
   （`pre + r·middle + post`），逐档用 `--budget-match smelt` 核对，
   高 r 档需缩小 `expert_hidden`/`n_experts` 补偿
3. 1/r 残差口径 × r 的交互：`paper`（1/r）与 `global` 口径下同一条
   r 曲线含义不同；归因「循环深度本身」至少跑
   `r∈{2,3} × {paper, global}` 的 2×2，交互显著时按档分别报告
4. 同 seed 集、同数据指纹，`--compare` 按 `loop_depth` 分组聚合

**命令示例：**
```bash
python experiment.py --data corpus.txt --mode smelt --loop-depth 3 \
  --seeds 42 43 44 45 46 47 --steps 2000 --budget-match smelt \
  --out runs/loop_r3 --hypothesis "r=3 相对 r=2 的验证损失变化" \
  --hypothesis-baseline smelt --rq RQ5
```

**反模式（避免）：**
- ❌ 跨 r 档直接比 val_loss 而不做预算匹配：r=3 比 r=2 多 50% 的
  middle 计算，涨点可能只是多算
- ❌ 用 `global` 口径跑 r 扫描后把结论套到 `paper` 口径：global 下
  循环总贡献随 r 线性增长，混入了「更强有效残差」这个因子
- ❌ 对 r≠2 的运行引用 `--paper-cell`：论文预设固定 r=2 并会拒绝

---

### RQ3：第二轮是否会选择与第一轮不同的专家？

**指标：** `routing_jaccard_branch`，**必须同时报告机会水平：**
- `jaccard_chance_uniform`：均匀随机集合期望 $E\|A∩B\| = k_1 \cdot k_2 / E$
- `jaccard_chance_marginal`：保持第二轮专家边际负载、随机化组合的期望重合
- `jaccard_lift_over_*`、`jaccard_adjusted_*`

低重合本身不证明路由更有效，必须结合干预实验。

**命令示例：**
```bash
python experiment.py --data corpus.txt --mode B --out runs/B_seed42 \
  --routing-interventions --seed 42
```

**分析：** 查看 `routing.json` 中的 `routing_analysis` 与 `routing_interventions.json`。

**反模式（避免）：**
- ❌ 只报告 Jaccard 绝对值，不报告 `jaccard_chance_*` 机会水平
- ❌ 低 Jaccard 就断言「第二轮选新专家」，未与机会水平对比

---

### RQ4：延迟合并是否改善专家专门化？

**专家专门化不能只用负载均匀/路由熵高/死专家少来证明**（均匀随机路由也能得到）。必须用功能干预：

| 干预 | 作用 | 判定 |
|------|------|------|
| `routing_shuffle` | 保持 assignment 数与均匀权重，随机化专家身份 | 若专家有可区分功能，损失应上升 |
| `expert_drop` | 逐个把某专家输出置零（路由/门控不变） | 记录 Δloss，报告 `importance_cv`、最大/最小专家比值 |

**多重比较：** E 个专家构成一个 BH 族，给出校正后的分离专家数量（`specialization_fdr`）。

**命令示例：**
```bash
python experiment.py --data corpus.txt --mode B --out runs/B_seed42 \
  --routing-interventions \
  --seed 42
```

**跨种子汇总：** `--compare` 的 `[rq4-intervention]` 汇总（Mean ± Std、区间排除 0 的运行数、`specialization_evidence=separated` 的运行数），不得事后只报告最有利的种子或专家。

**反模式（避免）：**
- ❌ 只看路由熵/死专家数，断言「专家专门化」
- ❌ 跨 E 个专家不做 BH FDR 校正

---

## 第三步：消融完整性检查

如果使用 `--suite-ablation`，默认覆盖 **全部** 已提出的延迟合并方案（A 与 B，(1+N)×2 = 3×2 六格）：

| 方案 | balance_coef=0 | balance_coef=当前值 |
|------|---------------|-------------------|
| `local_base` | ✅ | ✅ |
| `A` | ✅ | ✅ |
| `B` | ✅ | ✅ |

**规则：** 每个创新点都必须证明各自有用——只跑 A 的组合不足以支撑 B 的结论。只跑部分方案时必须用 `--ablation-modes` 显式声明。

**命令示例：**
```bash
python experiment.py --data corpus.txt --out runs/ablation \
  --seeds 42 43 44 45 46 47 --suite-ablation --ablation-modes A B \
  --steps 2000 --hypothesis "各设计各自有用" --rq RQ1
```

上例运行全因子消融本身；若要把延迟合并的收益归因到机制（而不是多因素主效应），
再显式加 `--ablation-mechanism-controls` 补跑单因素对照臂（A↔`local_base_k2`、
B↔`B_early`）。不带该 flag 时报告会把延迟合并的机制归因判为 `blocked`，
不会把多因素主效应包装成机制结论。

**反模式（避免）：**
- ❌ `--suite-ablation` 只跑 `local_base × balance`，不跑 `A`/`B`：无法支撑延迟合并方案的结论
- ❌ 不声明 `--ablation-modes` 却只跑部分方案：覆盖检查会列出缺失组合

---

## 第四步：基线合理性（稻草人守卫）

在声明延迟合并改善之前，先确认基线值得战胜：

| 检查 | 要求 |
|------|------|
| 基线主指标 | 强于无上下文 unigram 参考（`reference_baselines`） |
| 统计基线 | 不劣于调优好的字节级 n-gram 统计基线 |
| 种子数 | ≥3 |
| 调参证据 | `config.json` 的 `baseline_tuning` 来源记录 |

**未通过时以 `[straw-man]` 标记。** 先用 `--suite-baseline-tuning` 把基线调强：

```bash
# 1. 调参
python experiment.py --data corpus.txt --out runs/tuning \
  --seeds 42 43 44 --suite-baseline-tuning --baseline-tuning-mode dense \
  --steps 2000 --hypothesis "基线调参使其值得战胜" --rq RQ1

# 2. 用 winner 训练最终基线
python experiment.py --data corpus.txt --out runs/baseline_dense \
  --mode dense --lr 3e-4 \
  --baseline-tuning-from runs/tuning/baseline_tuning.json \
  --steps 2000 --hypothesis "dense 基线在调参后的表现" --rq RQ1
```

**反模式（避免）：**
- ❌ 战胜没调过参的弱基线，断言复杂模型有收益
- ❌ 调参口径与当前对比指标不一致，却打印无条件的 OK

---

## 第五步：统计可靠性与确证流程

| 检查 | 最低要求 | 确证建议 |
|------|---------|---------|
| 种子数 | ≥3 | ≥6（配对 t + 符号翻转同时显著的稳健主张） |
| 假设声明 | `--seeds` ≥2 或套件时强制 `--hypothesis` | 同时声明 `--primary-metric`、`--rq` |
| 多重校正 | Holm | 报告 Holm/BH 校正，不报未校正的单指标 p 值 |
| 等价性 | TOST + `--equivalence-margin`（预先声明） | 不显著 ≠ 等价，只有 TOST 校正后通过才主张「无实质差异」 |
| 功效 | MDE、80% 功效种子数 | 预注册 `power` 块，按 `binding_contrast`（交互需 ~2× 种子）判定 |
| 脆弱性 | leave-one-out、符号翻转 | n≤5 时符号翻转数学上不可能显著，标记 `not_evaluable` |
| 预算 | `--budget-match smelt` | 完整计算图核对，硬门 |
| 预注册 | `--preregistration` | 冻结提交、脏工作区拒绝、数据指纹核对 |
| 测试集 | `--evaluate-test` 唯一一次 | `--test-ledger` 跨目录共享，默认拒绝重复解封 |
| 运行顺序 | `--run-order randomized`（默认） | 机器热漂移风险高时用 `counterbalanced`/`williams` |

**确证流程（冻结 → 预注册 → 运行 → 统一解封 → 归档）：**
1. `EXPERIMENT_FREEZE=true` 冻结代码
2. 写 `preregistration.json`，先提交
3. `--plan-design` 检查设计可执行性（功效、顺序平衡、token 预算）
4. 正式运行（同一 `--run-order-seed`，子进程核对计划）
5. 所有候选完成后，共享 `--test-ledger` 统一解封 test
6. `--final-test-comparison` 列出全部候选 test 记录（不只报最好的）
7. `--compare --compare-preregistration preregistration.json` 核对覆盖
8. `--write-manifest` + `--verify-manifest-strict` 归档清单
9. 上传 `git archive`、`config.json`、`metrics.jsonl`、`comparison_analysis.json`、预注册文件到不可变存储（Zenodo/OSF）并记录 DOI

---

## 快速参考：模式对照表

| 模式 | 合并时机 | 第二轮宽度 | Attention/MoE 执行次数 | 回答的问题 |
|------|---------|-----------|----------------------|-----------|
| `base` | 无（未循环） | 顶层一次 | 每层 1 次 | 论文未循环 MoE 基线；`smelt @ --loop-depth 1` 与其位级等价 |
| `smelt` | 第二轮后 | 每分支 k2 | 每层 1 次 Attention，MoE 两阶段 | 原始 SMELT 基线；`--loop-depth` 控制循环次数 r（论文 2，消融可扫 1..16） |
| `local_base_k2` | 第一轮后立即 | k2 | 与 A 相同 | **只改变合并时机**（机制对照） |
| `local_base` | 第一轮后立即 | min(E, k1·k2) | 与 A 相同 | **等专家计算量**（性能对照） |
| `A` | 第二轮后 | 每分支 k2 | 每层 1 次 Attention，MoE 两阶段 | 局部延迟合并 |
| `B` | 第二轮后 | 每分支 k2 | 分支化 Attention，两轮均按分支 | 全局延迟合并 |
| `B_early` | 第一轮后提前合并，再复制回 k1 分支 | k2 | 与 B **完全相同** | **只改变合并位置**（B 专用等计算量对照） |
| `dense` | 无 MoE、无循环 | — | 每层 1 次 | 稠密基线，`dense_fnn_hidden` 控制等计算/等参数口径 |

**关键规则：** `local_base_k2`、`local_base`、`B_early` 三者不可混为一个对照。比较 `A`/`B` 与 `smelt` 时，`budget_match` 不能为 `null`。

---

## 文档索引

- [CLI 参数完整参考](./cli_reference.md) — 所有 CLI 参数、默认值、使用示例
- [JSON 输出字段 Schema](./json_schemas.md) — config.json/comparison_analysis.json/design_plan.json/preregistration.json 等字段语义
- [实验确证协议](./experiment_protocol.md) — 冻结 → 预注册 → 运行 → 统一解封 → 归档
- [实验设计与准备](./design_preparation.md) — 先验功效、随机化区组、设计计划
- [对比实验与消融指南](./comparative_ablation_guide.md) — 受控变量、全因子消融、统计可靠性
- [论文复现口径](./paper_reproduction.md) — arXiv:2609.01343v1 复现边界与预设
