# Confirmatory Experiment Protocol (Freeze → Preregister → Run → Unseal → Archive)

This protocol separates "exploratory runs" from "confirmatory conclusions".
**Once a confirmatory experiment starts, code, data splits, and the primary
test must not change**; any modification means a new research phase requiring
a new freeze and preregistration.

## Related Documents

- [Experimental Design and Preparation](design_preparation.md) — prior power, randomized blocks, design plans
- [Comparative Experiments and Ablation Guide](comparative_ablation_guide.md) — controlled variables, full-factorial ablation, statistical reliability
- [Replication Ladder](replication_ladder.md) — pilot → confirmatory → replication upgrade criteria and pre-freeze checks
- [Paper Reproduction](paper_reproduction.md) — arXiv:2609.01343v1 reproduction boundaries and presets

## 1. Freeze

1. Create `EXPERIMENT_FREEZE` in the repository root (or set the repository
   variable `EXPERIMENT_FREEZE` to `true`). The CI loop will skip the agent
   stage and no longer modify code or produce new commits.

2. Record freeze information:

    ```bash
    git rev-parse HEAD
    sha256sum experiment.py           # entry script fingerprint (frozen_script_sha256)
    python experiment.py --print-source-fingerprint \
      > source_tree_fingerprint.json     # full source tree fingerprint (incl. exp/, selfcheck/)
    git archive --format=tar HEAD | sha256sum   # full source archive fingerprint
    git status --porcelain               # must be empty
    ```

    The `sha256` in `source_tree_fingerprint.json` is
    `frozen_source_tree_sha256`; it is determined solely by relative paths,
    byte counts, and file SHA-256 hashes — not by repo directory name, mtime,
    or git. Thus the fingerprint is invariant across directories/hosts.
    Archive this file with the source archive and data manifest before
    preregistration.

3. Place `git archive HEAD`, `requirements-ci.txt`, the data manifest
   (SHA-256, split boundaries, `split_sha256`), and the preregistration
   file in a single read-only directory; upload to Zenodo/OSF or similar
   immutable storage after the experiment and record the DOI.

## 2. Preregistration

Write `preregistration.json` **before training** and **commit it first**
(the preregistration entry rejects dirty workspaces):

```json
{
  "study_id": "smelt-isr-confirm-001",
  "frozen_commit": "<git sha>",
  "frozen_script_sha256": "<optional: experiment.py SHA-256>",
  "frozen_source_tree_sha256": "<optional: --print-source-fingerprint sha256>",
  "primary_metric": "val_loss_at_common_step",
  "common_step": 20000,
  "steps": 20000,
  "min_effect": 0.01,
  "direction": "decrease",
  "baseline_mode": "smelt",
  "comparisons": [
    ["smelt", "A"],
    ["smelt", "B"],
    ["A", "B"],
    ["local_base_k2", "A"],
    ["B_early", "B"]
  ],
  "seeds": [42, 43, 44, 45, 46, 47],
  "budget_match": "smelt",
  "equivalence_margin": 0.01,
  "run_order": {
    "scheme": "counterbalanced",
    "seed": 20261022
  },
  "data": {
    "sha256": "<corpus sha256>",
    "split_policy": "contiguous",
    "val_fraction": 0.05,
    "test_fraction": 0.05,
    "group_separator": "\n\n",
    "cleaning": {
      "deduplicate_train_groups": false,
      "drop_train_shared_chunks": false,
      "drop_train_near_duplicate_groups": false,
      "near_duplicate_threshold": 0.8,
      "near_duplicate_shingle_bytes": 8,
      "drop_train_corrupt_groups": false,
      "drop_train_corrupt_bytes": false,
      "drop_train_degenerate_groups": false,
      "drop_train_degenerate_runs": false,
      "clean_train_against_test": false,
      "allow_eval_content_for_cleaning": false
    }
  }
}
```

Field requirements:

- `frozen_commit` must be a 7–64 character hex git commit. Current
  `HEAD` may match it or be its descendant (typically after committing
  the preregistration file itself); but
  `git diff frozen_commit..HEAD -- experiment.py exp selfcheck`
  must be empty — any runtime code change after freeze starts a new
  research phase. Uncommitted changes, `frozen_script_sha256` mismatch
  with the entry script, or `frozen_source_tree_sha256` mismatch with
  the current full source tree fingerprint
  （`experiment.py + exp/ + selfcheck/`）不同，同样拒绝启动。
  没有 git 时必须提供 `frozen_script_sha256`；建议同时提供
  `frozen_source_tree_sha256`，否则只修改 `exp/` 的后继提交
  不会被 git 差异检查拦截。只比较入口脚本无法证明训练实现
  未被改动，因此确证实验应把源码树指纹也写进预注册。冻结后
  仍须用 `git archive` 保存完整源码；归档/复核时用
  `--check-source RUN_DIR` 或 `--audit-run --audit-source <源码目录>`
  重新核对完整源码树。
- `primary_metric` 必须是评估管线真正计算的指标；`common_step`
  必须是正整数且不超过 `steps`；`min_effect` 是相对
  `baseline_mode` 均值的比例；`direction` 为 `decrease` 或
  `increase`。
- `comparisons` 声明的对照臂必须覆盖本次运行实际展开的模式
  （单次 `--mode`，或 `--suite-modes` / `--suite-ablation`
  计划中的全部臂）；`baseline_mode` 必须出现在至少一个对比中；
  重复/自比较会被拒绝。
- `seeds` 至少 3 个且不重复。3~5 个种子只能做 t 检验；
  「配对 t + 符号翻转同时显著」的稳健主张至少需要 6 个，
  家族校正后按 `ceil(log2(2m/α))` 增加。显式 `--seeds` 必须
  与文件集合完全一致；显式 `--seed`、`--resume` 或最终
  `--evaluate-test` 使用其中一个；两者都未给出时自动按文件
  种子集合运行完整套件。
- `power`（可选）是先验功效分析：`expected_seed_sd_relative`
  （预期**两格配对差值**的种子间标准差，相对基线均值）、
  `target_power`、`alpha` 与可选 `planned_comparisons`（默认
  等于 `comparisons` 数量，不得更小）、可选 `planned_contrasts`
  （要主张的对比类型数组 `pairwise` / `simple` / `main` /
  `interaction`，默认 `["pairwise"]`；消融设计应声明
  `interaction`）、可选 `expected_attrition_rate`（预期因数值
  失败/数据问题不可用的运行比例，`[0, 1)`）、可选
  `plan_equivalence`（默认 false；为 true 时表示等价性（TOST）
  是本次研究的主张之一，必须在预注册顶层声明
  `equivalence_margin`，且 `adequate` 同时要求 TOST 功效
  达标）。按 Bonferroni 下界
  `alpha/m`、稳健符号翻转要求与预期脱落折算的可用种子数计算
  所需启动种子数；不同对比类型的方差不同：主效应是两两对比的
  0.5 倍、简单效应相同、交互是 2 倍，因此 `adequate` 按最吃
  种子的类型（`binding_contrast`，消融通常是 `interaction`）
  判定，并在 `contrast_power` 中逐项报告。当前 `seeds` 不足时
  默认拒绝启动；正式套件还会按实际展开的运行计划（含全部臂
  两两对比与消融主效应/交互/简单效应）重算一次，仍不足且未
  显式承认时在第一个子进程启动前拒绝。报告同时给出计划可用
  种子数下的实际功效、MDE 与 sd 敏感性。若 `plan_equivalence`
  为 true，还按真实差异为零计算 TOST 在预注册
  `equivalence_margin` 内的功效、所需启动种子与当前精度能
  支持的最小界；等价性功效不足同样在开跑前拒绝，不能用
  命令行默认界代替训练前声明，也不能事后放宽界。顶层
  `equivalence_margin` 还必须小于或等于 `min_effect`：等价界
  比「最小有意义效应」还宽时，会存在同时被判为有意义与可
  忽略的效应区间，显著性与等价性主张互相矛盾。确需在
  功效不足的设计上探索时，必须写
  `underpowered_acknowledged: true` 并给出非空
  `justification`，承认会随 `config.json` 的
  `preregistration.power` 落盘。详见
  [design_preparation.md](design_preparation.md)。
- `run_order`（可选）冻结执行顺序：`scheme` 为 `grouped` /
  `blocked` / `randomized` / `counterbalanced` / `williams`，`seed`
  为确定性洗牌种子。默认 `randomized`（随机化完整区组）：每个
  种子区组内所有臂都跑一次、臂顺序随机化，避免机器漂移与臂效应
  混杂。`counterbalanced` 进一步用循环拉丁方限制性随机化，使每个
  处理在各区组位置上的出现次数尽可能相等；它要求每个种子区组包含
  同一组处理，缺格时拒绝生成计划。`williams` 使用 Williams 设计
  同时平衡位置与区组内一阶 carryover：偶数 n 个处理需 `n` 个区组、
  奇数 n 需 `2n` 个区组的整数倍才能完全平衡；否则
  `order_balance.carryover.balanced` 为 false，报告会给出已覆盖
  有序对与所需区组倍数。命令行 `--run-order` /
  `--run-order-seed` 显式冲突时拒绝启动。
- `budget_match` 为 `null` 或模式名；非 null 时等价于
  `--budget-match` 的完整计算图硬门。它按**本次运行的候选
  模式**解释：同一 study 若既包含 `base`（循环次数不同，
  不能套 `smelt` 门）又包含需要预算门的 `A`/`B`，应拆成两个
  冻结阶段；`comparisons` 含 `A`/`B`/`local_base` 与 `smelt`
  的对照时不允许 `null`。
- `data` 必填 `sha256`、`split_policy`、`val_fraction`、
  `test_fraction`；可选的 `group_separator`、`cleaning`、
  `entity_manifest_sha256`、`time_order_manifest_sha256`
  也会在数据加载后逐项核对。清洗开关会改变实际参与训练/
  去重的字节，必须在预注册中固定；近重复清洗还必须在
  `cleaning` 中冻结 `near_duplicate_threshold`（(0,1]）与
  `near_duplicate_shingle_bytes`（1~64）。未声明这两个数值
  时按默认 0.8 / 8 核对，看到结果后再改阈值同样会被拒绝。
  可选块允许显式写 `null`（语义等同「未声明」）。
- `data.processing`（可选，`smelt-isr/data-processing/v1`）冻结
  **实际参与训练的数据指纹**：`statistical_fit_scope` 固定为
  `train_only`（验证/测试数据不得参与任何拟合或统计量估计）、
  `raw_train_bytes`/`effective_train_bytes`/`effective_train_sha256`、
  逐 split 的 `split_sha256` 与生效的 `cleaning_kinds`。声明后
  训练入口逐项核对实际处理结果：清洗后字节、切分指纹与声明不一致
  即拒绝启动，避免「协议里写的清洗口径」与「真正训练的数据」不是
  同一份。
- 预注册有两把尺子：`schemas/preregistration.v1.json`（JSON Schema，
  给审稿人/外部工具复算）与 Python 校验器
  `exp.preregistration_schema_error`（训练入口实际执行的那把）。二者
  必须给出相同判定；`make preregistration-consistency` 会逐项核对
  字段集合、显式 `null` 口径与条件约束（`plan_equivalence` → 顶层
  `equivalence_margin`；`underpowered_acknowledged` → 非空
  `justification`），任一漂移都失败。
- 顶层与 `data` 都拒绝未知字段：拼写错误（如把 `seeds`
  写成 `seed`）会让协议静默失效，不能当作「多写了一个
  备注」放行；要写备注请用 `notes` / `metadata`。
- 延迟合并与 `smelt` 的预算对照必须包含
  `local_base_k2`（只改合并时机）、`local_base`（等专家
  计算量）与 `B_early`（B 的等计算量合并位置）；比较
  `A`/`B` 与 `smelt` 时 `budget_match` 不能为 `null`。
  确需研究其它问题时，在 `notes` 中写明并单独预注册，
  不能靠删掉对照让预算/归因检查静默失效。
- 机制对照由 schema 层强制：`comparisons` 同时含
  `local_base` 与 `A`/`B` 时，必须再声明 `local_base_k2`
  （A 的对照）与 `B_early`（B 的对照），否则预注册被拒绝；
  缺少它们时只能报告「方案整体差异」，不能把收益归因到
  延迟合并机制。
- `frozen_commit` 与 `data.sha256` 必须是真实值：全零占位符
  （`0000...`）会被 schema 拒绝，避免「还没冻结」的文件被当成
  已冻结协议。

### 2.1 设计预检（训练前，不烧算力）

若在预注册中声明先验功效，示例（9 个种子、5 个比较，
`expected_seed_sd_relative=0.005`、`min_effect=0.01`、
`expected_attrition_rate=0.1` 时 `required_seeds_with_attrition=9`，
恰好充足；8 个种子在同样的脱落率下不够——实际数值必须由
试点/先前运行估计，不能照抄）：

```json
"seeds": [42, 43, 44, 45, 46, 47, 48, 49, 50],
"power": {
  "expected_seed_sd_relative": 0.005,
  "target_power": 0.8,
  "alpha": 0.05,
  "planned_comparisons": 5,
  "expected_attrition_rate": 0.1,
  "plan_equivalence": false
}
```

若要主张「无实质差异」而不是「有差异」，把
`plan_equivalence` 设为 `true`，并在预注册顶层加
`"equivalence_margin": 0.01`。此时 `--plan-design` 会额外
打印等价性功效与所需种子；`equivalence.adequate=false` 会
在正式运行前拒绝启动，除非显式承认功效不足。注意等价界
越宽越容易主张等价，不能看到数据后放宽。

该示例对应 `--suite-modes` 的两两对比（`planned_contrasts`
默认 `pairwise`）。若同一设计改跑 `--suite-ablation`，必须把
`"planned_contrasts": ["pairwise", "main", "interaction", "simple"]`
写进 `power`，此时 `binding_contrast` 通常是 `interaction`，
交互的方差是两两对比的 2 倍，9 个种子通常不够；设计计划会在
开跑前按实际计划重算并拒绝不足的设计。

写好预注册文件后，先用 `--plan-design` 检查设计是否可执行：

```bash
python experiment.py --data corpus.txt --out runs/confirm-design \
  --preregistration preregistration.json \
  --suite-modes smelt local_base local_base_k2 A B B_early \
  --run-order counterbalanced --run-order-seed 20261022 \
  --plan-design --hypothesis "延迟合并在完整计算图匹配下改善验证损失"
```

它不加载数据、不训练，只写出 `<out>/design_plan.json` 并打印
运行清单、随机化/平衡区组顺序、位置平衡审计、先验功效（含
脱落折算、实际功效、MDE 与 sd 敏感性）与解析 token 预算。确认后
再冻结代码并正式运行；正式运行会用同一 `--run-order-seed`
重建同一顺序，子进程逐项核对计划指纹与自己的分配。详见
[design_preparation.md](design_preparation.md)。

若已有试点/先前运行目录，再加 `--design-pilot-runs RUN...`：
工具按共同 seed 计算每对处理单元的配对差值 sd，并按处理单元
计算数值失败/缺指标比例；观测值高于预注册
`expected_seed_sd_relative` / `expected_attrition_rate` 时，
设计计划把功效输入单向上调到观测值并强制重算
`required_seeds_with_attrition`，证据写入
`design_plan.json` 的 `pilot_evidence` 并纳入 `plan_id`。
因此正式运行前不能通过「声明一个更小的 sd」绕过功效门，也
不能用事后挑选的安静试点替换证据。失败运行目录必须一并传入；
没有固定 `--common-step` 时 sd 会依赖观测端点，只应作预警。
详见 [design_preparation.md](design_preparation.md) 第 2.3 节。

运行入口：

```bash
python experiment.py --data corpus.txt --out runs/confirm \
  --preregistration preregistration.json \
  --suite-modes smelt local_base local_base_k2 A B B_early \
  --hypothesis "延迟合并在完整计算图匹配下改善验证损失" \
  --rq RQ1
```

- 文件会补齐未显式给出的 `--primary-metric` /
  `--hypothesis-direction` / `--hypothesis-min-effect` /
  `--hypothesis-baseline` / `--common-step` / `--budget-match` /
  `--seeds` / `--steps`；命令行显式值若与文件不同，直接拒绝，
  不存在「以命令行覆盖预注册」的路径。
- 数据加载后会核对语料/切分/清洗指纹；不一致时拒绝训练。
  核对结果（文件 SHA-256、study_id、冻结提交、补齐字段、
  实际数据指纹、运行模式/种子）写入 `config.json` 的
  `preregistration` 字段，供归档审计与人工复核。
- 训练前同时检查数据审计的 `label_coverage`（评估集中训练集
  从未出现的字节类/token 占比）、`train_cleaning.deletion_bias`
  （删除/保留内容的字节与二元组 JS、删除比例）与
  `evaluation_near_duplicates`（启用 `--near-duplicate-audit`
  时 val/test 内部及 val↔test 的近重复簇、`effective_groups`
  与最大簇）；前者是不可约外推误差，中间项说明清洗是否选择性
  改变了训练分布，最后一项说明评估/选型的独立样本量是否被
  近重复内容虚增。三者都随 `config.json` 归档，正式报告必须
  交代，不能把数据覆盖或评估伪重复写成模型能力差异。
- 多种子套件结束后，父进程按每个子运行的
  `preregistration.file_sha256` 反查是否仍是同一份文件；
  中途编辑预注册会导致整批被拒绝汇总，而不是把不同协议的
  种子拼成一项研究。
- `--compare` / `--sanity-only` / `--statistical-baseline` /
  `--suite-baseline-tuning` 不接受 `--preregistration`：它们
  不执行同一套训练协议。确证实验若需要新阶段（改代码、改
  数据、改对照），必须重新冻结、写新文件；不能编辑旧文件
  后继续。

## 3. 运行

```bash
export EXPERIMENT_FREEZE=true
python experiment.py --data corpus.txt --out runs/confirm \
  --preregistration preregistration.json \
  --suite-modes smelt local_base local_base_k2 A B B_early \
  --hypothesis "延迟合并在完整计算图匹配下改善验证损失" \
  --rq RQ1
```

不加 `--preregistration` 而手工给 `--seeds/--common-step/
--budget-match/--primary-metric/...` 的运行仍可执行，但只能作为
探索性运行：没有独立文件证明这些口径在训练前已固定。

运行期间：

- 不根据验证结果改代码、改种子或改主指标；早停只作为**固定预算
  之外**的辅助结果报告。
- 套件父进程在第一个子进程启动前写 `design_plan.json`；子进程
  核对计划文件 SHA-256、`plan_id`、顺序/区组与自己的 label/seed/
  mode 后才训练。实际开始/结束时间写 `run_order.json`。
- 每臂保留失败目录；`failure_rate` 与成功条件指标一起报告。
  训练期失败默认按设计冻结的 `failure_policy=continue` 继续执行
  剩余计划，以保留完整区组并按计划分母计算失败率/脱落界；
  启动前失败仍立即停止。需要 fail-fast 时在计划阶段用
  `--sweep-stop-on-failure` 冻结 `stop`。失败运行目录写入
  `sweep_failure.json`，`run_order.json` 保留每个条目的状态；
  报告写完后父进程以非零退出码标记本轮不完整。
- 每臂至少一次 `--routing-interventions`（可选但建议），用于
  RQ4 的功能证据。

## 4. 分析

### 4.0 估计目标与独立单位（先说清楚在估计什么）

预注册里的字段（指标、共同步数、最小效应、对照臂、种子集合）最终只
支撑**一个**估计量。写报告前必须能一句话说清它，否则数字与结论之间
的映射只能靠事后解释：

- **估计对象（estimand）**：在预注册的同一训练配方下，把实验臂换成
  对照臂后，`primary_metric` 在**预注册的共同步数**上的**平均配对差值**
  （相对基线均值）。方向由 `direction` 固定，最小有意义效应由
  `min_effect` 固定。
- **推断总体**：预注册的种子集合所代表的那一套训练随机性（换种子、
  不换数据/超参/代码）。因此**独立单位是训练种子**，不是评估窗口、
  不是文档、也不是 token。评估窗口是同一模型上的重复测量，用于估计
  该模型在固定评估集上的不确定性，不能当独立重复计入 n。
- **不可外推的部分**：结论只对「当前语料 + 当前切分 + 当前超参 +
  当前代码版本」成立。换文档、换来源、换切分比例或换评估窗口集合都
  超出该估计目标；窗口级 bootstrap 区间也只条件于当前固定窗口。
- **缺失与失败的处理**：数值失败/缺指标的运行**不插补**，按预注册的
  `exclusion_criteria` 与 `failure_policy` 计入脱落率，并给出
  `attrition_bounds`（部分识别界）；完整案例的显著结论在界跨 0 时只能
  写成「对缺失机制不稳健」。事后新增排除规则等于换协议。
- **多重性**：家族 m>1 时，判定以 Holm 校正后的结果为准；逐检验 95% CI
  只描述效应量，不构成显著性证据。

### 4.1 判定与诊断

- 主检验：同种子配对 t（双侧）+ 对称性假设下的符号翻转；两者
  都做 Holm 校正。报告效应量、95% CI、MDE、门槛检验与 TOST。
- 逐检验 95% CI 只描述效应量，不能替代多重比较校正后的判定：
  家族 m>1 时报告另附 Bonferroni `α/m` 同时区间
  （`ci_family_adjusted_*`）。同时区间不含 0 是 Holm 显著的
  充分条件；若逐检验 CI 不含 0 而校正后不显著，结论以校正后
  判定为准，不得把逐检验区间当作显著证据。
- 窗口级证据同时报告种子×窗口两层 bootstrap 区间
  （`window_paired.hierarchical_bootstrap_ci95`）与方差分解
  （`window_paired.variance_components`）。`dominant_source`
  为 `training_seed` 时优先增加独立种子；为
  `evaluation_windows` 时优先扩大/改进评估集；两层区间都只
  条件于当前固定窗口，不能外推到换文档/来源。
- 消融的主效应/交互不显著时，先对照 `design.power.contrast_power`
  与 `design.power.binding_contrast`：交互的方差是两两对比的
  2 倍，按两两对比「够用」的种子数不能支撑交互结论；再看该效应
  自己的 `mde_80`/`power_at_effect`。不能把「交互不显著」直接读成
  「没有交互」。
- 不显著 ≠ 等价；只有 TOST 校正后通过才能说「无实质差异」。
  若预注册声明了 `power.plan_equivalence=true`，先对照
  `design.power.equivalence`（或 `preregistration.power.equivalence`）
  的 `required_seeds_with_attrition` 与 `margin_for_target_power`：
  等价性功效不足时，分析阶段不能把「TOST 未通过」解释成
  「两者不同」，也不能事后放宽等价界。
- 共同步数用预注册的 `--common-step`；报告
  `target_step_rule` 与 `target_step_data_dependent`。
- 报告 `failure_rates`、`sweep_execution`、`pseudo_replication`、
  差分缺失、`scale_guard` 与 `budget_match_report`；失败运行不得
  因缺少 final 记录被漏计。
- 报告 `attrition_bounds_summary`：两两对比与全因子效应各有
  `attrition_bounds`，在「缺失结果落在已观测联合范围」的有界
  结果假设下给出 `effect_min` / `effect_max`。界跨 0
  （`crosses_zero`）或无有限界（`unbounded`）时，完整案例的
  显著结论不能写成对缺失机制稳健；组件联合判定会降级为
  `inconclusive`。这是部分识别，不是置信区间；缺失值可能超出
  观测范围时真实界为无穷宽，正确反应是补齐/重跑缺失单元，而
  不是把「界内同向」当作「缺失无偏」。
- 只读对比用 `--compare ... --compare-report runs/analysis.json`
  把完整分析落盘；默认的 `--compare` 只打印，终端输出不是
  可归档的分析记录。归档时把该 JSON 与输入运行目录一起保存。
- 正式对比必须同时加
  `--compare-preregistration preregistration.json`：它核对分析
  集合是否覆盖预注册声明的全部模式/种子，每个运行落盘的
  预注册文件指纹与 `study_id` 是否一致，数据/源码树指纹是否
  仍是冻结版本，以及 `--compare-metric`、`--compare-baseline`、
  `--common-step`、`--equivalence-margin` 是否就是预注册值。
  任一偏离都会以非零状态码退出且不写报告；只能显式加
  `--allow-preregistration-coverage-deviation` 记录探索性
  偏离，报告中会标记 `preregistration_coverage_override`，
  不能称为确证结论。
- 报告 `fragility_summary`：每个显著对比都要回答「删除
  1~3 个种子后显著性是否仍在」。`fragile` / `direction_mixed`
  的对比不能写成稳健结论，应增加独立种子或调查异常运行后
  重跑；n=3 的设计删除后不足最小种子数，标为
  `not_evaluable`，不能当作「删除后仍显著」。
- 报告 `run_order`：计划指纹是否一致、是否仍用 `grouped`
  顺序、去模式均值后指标与执行顺序的 Spearman 相关；同时报告
  `design.order_balance`，确认限制性随机化/区组的位置计数是否
  均衡。强顺序相关先检查机器负载/热漂移并重跑受影响区组，不能
  直接把臂间差异解释为方法效应。该诊断是描述性的，不替代随机化
  设计。
- 路由结论必须带机会水平（`jaccard_chance_*`、`lift`）与干预
  结果，不能只报负载熵/死专家数。干预的 Δloss/Δacc 必须带
  固定评估批上的配对 bootstrap 区间（`loss_delta_ci95`）；区间
  跨 0 时不能写成显著功能差异。跨种子用 `--compare` 的
  `[rq4-intervention]` 汇总（Mean ± Std、区间排除 0 的运行数、
  `specialization_evidence=separated` 的运行数），不得事后只
  报告最有利的种子或专家；`separated` 只是描述性区间分离，
  不是多重比较校正后的确证结论。

## 5. 测试集：冻结候选后统一解封

1. 所有候选运行完成并通过 val 分析与
   `--compare-preregistration` 覆盖核对后，冻结候选清单
   （run 目录、config/metrics 的 SHA-256、代码 commit）。
2. 指定**所有候选共享**的访问账本：

   ```bash
   python experiment.py --data corpus.txt --mode A \
     --out runs/final/A --evaluate-test \
     --test-ledger runs/final/test_access_ledger.jsonl \
     --study-id smelt-isr-confirm-001
   ```

   账本按 `(data_sha256, test split sha256, test_fraction)` 识别
   同一测试集；默认拒绝第二个候选重复解封。确需重复时显式加
   `--allow-repeat-test-access`，并在最终报告中列出全部访问。

3. 测试集只用于最终确认，不参与选型、调参或候选筛选。用
   `--final-test-comparison` 列出**全部**冻结候选的 test 记录
   （包括缺失 test 的候选），不要只报告最好的那个：

   ```bash
   python experiment.py --final-test-comparison \
     runs/final/smelt_seed42 runs/final/A_seed42 ... \
     --test-ledger runs/final/test_access_ledger.jsonl
   ```

## 6. 归档

必须保存（不可变存储）：

- `git archive` 的源码包 + commit SHA + `script_sha256` +
  `source_tree_sha256`（`source_tree_fingerprint.json`）；
- 全部运行的 `config.json`、`metrics.jsonl`、`best.pt`（如允许）、
  `comparison_analysis.json`、`routing*.json`、失败运行目录；
- 预注册文件、最终报告、分析脚本、依赖版本与环境信息
  （每个运行目录的 `environment.json`，见第 7 节）；
- 测试集访问账本与归档校验和（SHA-256）。

所有训练/评估进程结束后，为每个最终运行目录生成可机读清单：

```bash
python experiment.py --write-manifest runs/final/A
python experiment.py --verify-manifest runs/final/A --verify-manifest-strict
# 可选：把 write 打印的清单指纹作为外部锚点，拒绝整体替换
python experiment.py --verify-manifest runs/final/A \
  --verify-manifest-strict --expect-manifest-sha256 <清单 SHA-256>
```

`artifact_manifest.json` 逐文件记录相对路径、字节数、SHA-256
与符号链接目标，并从 `config.json` 摘出 `script_sha256`、
`source_tree_sha256`、`environment_id`、
`environment_file_sha256`、`git_commit`、数据/切分指纹、
预注册文件指纹与 `comparison_protocol_sha256`；清单自身的
`provenance` 也记录生成时的完整源码树指纹。校验器拒绝绝对
路径、`..` 与
非规范相对路径；默认把清单外新增文件列为 `untracked`（可能
是后续日志），`--verify-manifest-strict` 下才算失败。清单是
写入时刻的快照：`--resume`、补跑 `--evaluate-test` 或追加
分析报告后必须重新生成；上传/解压到归档目的地后再校验一次，
才能证明传输过程没有改动内容。`--write-manifest` 会打印清单
自身的 SHA-256，`--verify-manifest` 也会在报告中返回
`manifest_sha256`；把该指纹记入外部归档记录/DOI 元数据，
并在复验时用 `--expect-manifest-sha256` 传入，才能把
「清单未被替换」也纳入审计链：只校验清单内文件无法发现
一份内容自洽、但整体被替换的清单。

归档前再执行运行级复现审计，核对 `config.json`、
`environment.json`、`metrics.jsonl`、test 封条/访问账本、
sanity 重复运行与预注册是否仍指向同一次运行。正式归档使用
`--audit-strict`，把未固定 `PYTHONHASHSEED`、非确定性算子、
脏工作区与缺少清单都当作失败：

```bash
python experiment.py --audit-run runs/final/A --audit-strict \
  --audit-source archive/src \
  --audit-data archive/corpus.txt \
  --audit-preregistration archive/preregistration.json \
  --audit-report archive/runs/final/A/reproducibility_audit.json
```

`--audit-source` 传目录时按目录内的 `experiment.py + exp/ +
selfcheck/` 重算完整源码树指纹，并与 `source_tree_sha256`
核对；传单个文件时仍兼容旧用法，只比较入口 SHA-256。也可用
`python experiment.py --check-source runs/final/A` 单独检查
当前源码树是否仍是产出该运行的那一份。

`--audit-run` 只读，不训练也不修改运行目录；非零退出码表示
证据链不一致，不能把该运行作为最终可复现证据。审计报告放在
运行目录之外，或在写入后重新执行 `--write-manifest`，避免
报告本身成为清单外文件。

仓库内只保留代码与文档；结果放外部归档，避免仓库体积膨胀。

## 7. 环境快照与重跑前核对

只记录 Python/torch/NumPy 版本不足以复现浮点结果：cuBLAS/
cuDNN/MKL/Triton 的版本、PyTorch 编译选项、CPU 指令集、GPU
算力、驱动版本与线程/确定性开关都会改变归约顺序。每次运行
现在额外写出 `environment.json`（`smelt-isr/environment/v1`）：

- `python` / `platform` / `cpu` / `torch` / `device` / `driver` /
  `determinism`：解释器构建、libc、CPU 指令集指纹、PyTorch
  编译配置、设备型号/算力、NVIDIA 驱动版本、TF32/确定性/线程
  开关；
- `packages.all`：已安装发行包的规范名与精确版本；
  `packages.critical`：其中直接或间接决定数值内核的子集
  （torch / numpy / triton / nvidia-* / cuda-* / cudnn / nccl /
  mkl / intel-* / openmp）；
- `environment_id`：`python`、`platform`、`cpu`、`torch`、
  `device`、`driver`、`determinism` 与 `packages.critical` 的
  规范化 SHA-256。同一环境重复构造应得到同一 id；换关键依赖、
  编译选项、设备或确定性开关会改变它。每次运行按种子设置的
  `PYTHONHASHSEED` 不进入该指纹（它属于运行参数，套件各子
  进程本就不同），但仍保留在完整快照中供逐运行核对。

`config.json` 的 `run_metadata.environment` 保存完整快照，
顶层 `environment` 只保存 `environment_id`、`environment.json`
文件名与文件 SHA-256；两者由同一份快照生成，避免出现两个
不一致的版本。`resume` 时 `environment.json` 保留**最初运行**
的环境，当前环境若已变化，摘要额外记录
`resume_environment_id` 与 `environment_changed_since_start=true`。

重跑、续跑或换机器前先核对：

```bash
python experiment.py --check-environment runs/final/A
python experiment.py --check-environment runs/final/A --check-environment-strict
```

第一个命令只要求 `environment_id` 一致（关键数值环境相同）；
第二个还要求完整包清单逐项一致。命令以非零状态码退出表示
不一致，并打印运行时字段与包版本差异；`--check-environment`
也可以直接指向 `environment.json` 或 `config.json`。它是只读
入口，不能与训练/对比/预注册参数同时使用。

归档清单会把 `environment.json` 当作普通文件逐字节校验，并在
`run` 摘要中带出 `environment_id`、`environment_file_sha256`
与是否在续跑中换过环境；`--verify-manifest` 另报告清单生成
环境与当前进程环境是否一致（信息字段，不参与归档完整性判定）。

限制：`environment_id` 覆盖软件栈与设备/驱动，**不覆盖** CPU
微码、BIOS、GPU 固件、集群负载或内核调度；即使 id 相同，
跨机器仍可能因浮点归约顺序产生微小差异。`--check-environment`
回答「是不是同一套数值环境」，不保证逐位相同；逐位复现仍应
以 `--self-test`、`--sanity-repeats` 与同机同种子的双跑为准。
完整包清单包含与数值无关的包，默认核对故意不因此失败；
需要完全一致的 Python 环境时才用 `--check-environment-strict`。
