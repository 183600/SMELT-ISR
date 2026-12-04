# 设计与准备：研究过程账本（2026-12-04 批次）

本文件说明实验设计与准备阶段新增的三个**研究过程账本**，以及把
它们接入既有「冻结 → 预注册 → 试点 → 修订 → 运行 → 分析」
工作流的标准动作。

既有机制（设计预检 `--design-readiness`、试点校准
`--design-pilot-runs`、数据计划 `--write-data-plan`、运行顺序
随机化 `--run-order`）回答「设计是否可执行」；本批次的账本回答
「设计与执行**确实如此发生过**」——把此前只靠研究者自律的三条
纪律变成机器可核对的证据链：

| 纪律 | 此前状态 | 现在的机械核对 |
| --- | --- | --- |
| 试点 → 设计修订 → 新预注册的血缘 | 人工共同归档（本文件 §6 曾警告易遗漏） | 设计沿革账本（哈希链 + 引用文件指纹） |
| 中期查看次数 K（α 花费校正的输入） | 自报 `--sequential-looks K` | 查看账本行数即 K，篡改/删行即失败 |
| 「加种子必须换新预注册」 | 靠 `--compare` 的伪重复检查间接发现 | 种子集合守卫：预注册外单元直接失败 |

三个账本都是只追加（append-only）的 JSONL，记录之间用 SHA-256
哈希链连接，与测试集访问账本（`--test-ledger`）、盲分析解盲记录
（`--unblind-with`）同一「只追加、可审计、篡改可见」的口径。

相关文档：

- [实验设计与准备](design_preparation.md) —— 先验功效、随机化区组、设计计划
- [实验确证协议](experiment_protocol.md) —— 冻结→预注册→运行→统一解封
- [实验设计总览](experiment-design/index.md) —— 设计模块索引

## 1. 设计沿革账本（design history）

试点校准观测到更大的种子间 sd 或脱落率时，设计计划会被强制重算
功效并写入 `pilot_evidence`；如果仍然不足，正确动作是修订设计
（换 `--run-order` 方案、调 `min_effect`、改种子数）并重新冻结
预注册。设计沿革账本把这条链落成记录：

```bash
# 1) 初始设计冻结
python experiment.py --design-history-append design_history.jsonl \
  --design-history-event plan_frozen \
  --design-history-note "初始设计：6 种子 × 6 臂，counterbalanced" \
  --design-history-ref design_plan.json

# 2) 试点证据归档（触发功效重算的那份证据）
python experiment.py --design-history-append design_history.jsonl \
  --design-history-event pilot_evidence \
  --design-history-note "试点 4 运行，观测相对 sd 1.8%（声明 0.5%）" \
  --design-history-ref pilot_runs/

# 3) 修订 + 新预注册（必须写明原因）
python experiment.py --design-history-append design_history.jsonl \
  --design-history-event design_revised \
  --design-history-note "按试点 sd 重算功效，种子数 6→10" \
  --design-history-ref design_plan.json preregistration.json

# 4) 新预注册冻结
python experiment.py --design-history-append design_history.jsonl \
  --design-history-event preregistration_frozen \
  --design-history-ref preregistration.json
```

核对（归档前 / 开跑前）：

```bash
python experiment.py --check-design-history design_history.jsonl
```

语义约定：

- **引用文件被原地改写即失败**：被 `--design-history-ref` 记录过
  的文件（设计计划、预注册、试点证据）按冻结证据对待；修订后
  应写到新路径并在新记录里引用，而不是覆盖旧路径。这与
  `--write-data-plan`「同一冻结路径拒绝被不同内容覆盖」一致。
- **断链账本拒绝追加**：追加前先核对已有链条，防止把伪造记录
  合法化。
- `design_revised` 必须带 `--design-history-note` 说明原因。

## 2. 查看账本（peek ledger）

`--sequential-testing` 校正的 α 花费取决于查看次数 K；K 之前是
自报数字。现在的流程：多种子套件**每加一个种子、看过一次中间
对比**，就记一条：

```bash
python experiment.py --record-peek peeks.jsonl \
  --peek-note "seed 43 完成后看了 A vs smelt 的中间对比"
```

最终分析时用账本代替自报：

```bash
python experiment.py --compare runs/* \
  --sequential-testing --peek-ledger peeks.jsonl ...
```

- K = 账本行数；账本缺失、为空或断链即报错（删行低报 K 会直接
  暴露）。
- `--peek-ledger` 与 `--sequential-looks` 互斥：查看次数要么来自
  机器记录，要么来自自报，不能混用。
- 每条记录必须写 `--peek-note` 说明看了什么，否则账本退化为无法
  解读的计数器。

## 3. 种子集合守卫（seed-set guard）

跨输出目录补跑种子（哪怕是「把不安静的种子换掉」之外的无辜
补跑）都会让分析集合偏离预注册。守卫把运行目录里实际出现的
`(mode, seed)` 与预注册种子集合逐单元核对：

```bash
python experiment.py --check-seed-set runs/* --preregistration preregistration.json
```

- **预注册之外的单元 → 失败**（exit 1）：「加种子必须换新预注册」
  的机械执行。确需在预注册外补跑做探索时，用
  `--allow-seed-addition` 显式豁免——报告标记 override，不能作为
  确证结论。
- **预注册了但未跑的单元** → 提示（实验进行中的正常状态）。
- **同一单元多个目录** → 伪重复警告（`--compare` 会拒绝聚合，
  这里提前可见）。
- **无法读取 config.json 的目录** → 按脱落处理并提醒补齐归档。

核对只读预注册文件本身（schema 校验 + 文件指纹），不做
frozen-commit 检查——种子集合核对是过程检查，实验进行中随时
可跑；确证分析的完整预注册核对仍由 `--compare-preregistration`
在分析阶段执行。

## 4. 建议的完整时序

```text
设计预检 --design-readiness
  └→ 计划冻结        design-history: plan_frozen          (ref: design_plan.json)
  └→ 数据协议冻结    --write-data-plan（既有机制）
  └→ 预注册冻结      design-history: preregistration_frozen (ref: preregistration.json)
  └→ 试点运行        （既有机制 --design-pilot-runs 校准）
  └→ （若需修订）    design-history: pilot_evidence + design_revised + 新 preregistration_frozen
  └→ 正式运行        每次偷看中间结果 → --record-peek
  └→ 开跑前/分析前   --check-seed-set（种子集合无漂移）
  └→ 最终分析        --compare --sequential-testing --peek-ledger
  └→ 归档前          --check-design-history（血缘完整）
```

三条账本文件建议与预注册、设计计划放在同一研究目录下一起归档；
账本自身的完整性由哈希链保证，任何删行、改写、重排都会在核对
时暴露。
