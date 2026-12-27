# 文档索引

docs/ 下的说明文档按「写下的时间 + 主题」累积，数量多且命名相近。
本索引是唯一的导读地图：先按你要做的事查表，再按主题清单深入。
新文档合入时请在此登记（一行主题 + 一行适用场景），否则视为未完成。

## 按任务查表（先读这里）

| 你要做的事 | 先读 | 再读 |
|---|---|---|
| 第一次跑通实验 | [../README.md](../README.md) 快速开始 | [cli_reference.md](cli_reference.md) |
| 设计一个正式实验（对照/种子/功效） | [experiment_protocol.md](experiment_protocol.md) | [design_preparation.md](design_preparation.md)、[experiment_decision_tree.md](experiment_decision_tree.md) |
| 复核设计-准备阶段的方法学差距与改进路线 | [design_preparation.md](design_preparation.md) | [experiment_protocol.md](experiment_protocol.md) |
| 把设计计划拆到多台设备并行执行 | [design_preparation.md](design_preparation.md) §3 | [design_preparation.md](design_preparation.md) §3 |
| 预注册 / 冻结 / 归档一次运行 | [experiment_protocol.md](experiment_protocol.md) | [json_schemas.md](json_schemas.md) |
| 复跑或核对历史结果 | [reproducibility/index.md](reproducibility/index.md) | [environment_determinism.md](environment_determinism.md) |
| 复现论文（SMELT 附录 A） | [paper_reproduction.md](paper_reproduction.md) | [reproducibility/index.md](reproducibility/index.md) |
| 改数据管线 / 查数据口径 | [config_defaults.md](config_defaults.md) | [design_notes.md](design_notes.md) |
| 解读 --compare 统计报告 | [comparative_ablation_guide.md](comparative_ablation_guide.md) | [cli_reference.md](cli_reference.md) |
| 复核「区间证据是否依赖 percentile 口径」 | [bca_bootstrap.md](bca_bootstrap.md) | [cli_reference.md](cli_reference.md) §12.1 |
| 核对「headline 效应由哪些运行驱动 / 换稳健位置估计结论是否还成立」 | [run_influence.md](run_influence.md) | [cli_reference.md](cli_reference.md) §12.1 |
| 核对「换一批种子/加大重分次数结论是否还成立」 | [reproducibility/index.md](reproducibility/index.md) | [design_preparation.md](design_preparation.md) |
| 量化清洗对下游指标的因果效应 | [comparative_ablation_guide.md](comparative_ablation_guide.md) §2.5 | [config_defaults.md](config_defaults.md) |
| 检查外部评测基准是否混进训练语料 | [benchmark_contamination.md](benchmark_contamination.md) | [cli_reference.md](cli_reference.md) §12.3 |
| 把 train 内部重复读成有效数据量 / MDE / 种子数 | [effective_train_data.md](effective_train_data.md) | [cli_reference.md](cli_reference.md) §12.3 |
| 规划评估窗口数 / 冻结评估精度设计 | [json_schemas.md](json_schemas.md) | [design_preparation.md](design_preparation.md) |
| 规划试点 → 确证 → 复制的升级路径 | [replication_ladder.md](replication_ladder.md) | [design_preparation.md](design_preparation.md) |
| 看代码结构 / 找实现位置 | [architecture/index.md](architecture/index.md) | [api/index.md](api/index.md) |
| 修改质量门 / 工程流程 | [../Makefile](../Makefile)、[../pyproject.toml](../pyproject.toml) | 本文件「质量门与 CI 现状」 |

## 主题清单

### 复现性与环境
- [reproducibility/index.md](reproducibility/index.md) — 三层级复现（recipe/budget/numerical）、种子控制、环境快照、容差表；**复现性主张的权威文档**
- [environment_determinism.md](environment_determinism.md) — environment.json schema、`--check-environment` 用法与局限
- [paper_reproduction.md](paper_reproduction.md) — 论文网格单元复现（`--paper-cell`）与保真度报告

### 实验设计与协议
- [experiment_protocol.md](experiment_protocol.md) — 冻结 → 预注册 → 运行 → 解盲 → 归档 的完整协议；**做确证实验前必读**
- [design_preparation.md](design_preparation.md) — 设计准备与预检（`--design-readiness`）
- [design_preparation.md](design_preparation.md) — 设计准备与预检（`--design-readiness`），含方法学差距分析与改进路线
- [experiment_decision_tree.md](experiment_decision_tree.md) — 选哪种实验设计的决策树
- [replication_ladder.md](replication_ladder.md) — 试点 → 确证 → 复制的升级判据（`scripts/replication_ladder.py` 冻结前只读核对：study_id/种子/方向翻转/跨轮合并/试点校准承接）
- [comparative_ablation_guide.md](comparative_ablation_guide.md) — 全因子消融（`--suite-ablation`）与机制对照
- [config_defaults.md](config_defaults.md) — 默认配置表与预注册期间的修改禁令

### 数据方法
- [bca_bootstrap.md](bca_bootstrap.md) — BCa（偏差校正 + 加速）bootstrap 区间的事后敏感性对照（`scripts/bca_sensitivity.py`）；percentile 区间对偏态分布系统偏差这一已声明缺口的补齐记录
- [run_influence.md](run_influence.md) — 逐运行影响归因与稳健位置敏感性（`scripts/run_influence.py`）：DFBETA 式「headline 效应由哪些运行驱动」（externally-studentized 截断点，防离群点掩蔽）与 Hodges–Lehmann/截尾均值/秩双列相关的稳健位置复核
- [benchmark_contamination.md](benchmark_contamination.md) — 外部评测基准污染审计（`scripts/check_benchmark_contamination.py`）：字节 n-gram 碰撞、逐基准 × 逐 split 归因、基准字节覆盖率与人工核验片段；仓库泄露硬门管不到的「基准内容混进语料」检查
- [effective_train_data.md](effective_train_data.md) — train 有效唯一数据量推导（`scripts/summarize_effective_train_data.py`）：把分块/群组/窗口三口径的 train 内部重复计数读成有效唯一占比、重复因子、MDE 膨胀与同功效种子数
- [json_schemas.md](json_schemas.md) — data_plan / data_manifest / preregistration 等 JSON schema 说明

### 代码与工程
- [architecture/index.md](architecture/index.md) — exec 组合架构（exp/part_*.py）与手写代码边界
- [api/index.md](api/index.md) — 公共 API 导览
- [cli_reference.md](cli_reference.md) — 全部 CLI 参数、默认值与受控变量约定
- [design_notes.md](design_notes.md) — 实现设计笔记

## 质量门与 CI 现状（工程边界须知）

- **CI（.github/workflows/tests.yml）只跑 `pytest tests/ -x -q`**，触发条件是
  push 到 main 与手动 dispatch（**不含 PR 触发**）；lint / typecheck / 覆盖率
  门不在 CI 中。因此合并前的静态检查依赖本地门：
  `pre-commit run --all-files` 与 `make check`（ruff + mypy + 覆盖率棘轮 +
  self-test + security + schema/预注册/README 一致性/文档引用门）。
- **工具版本以 `requirements-lock.txt` 为唯一事实来源**（`make freeze` 重新
  生成）；pre-commit 的 ruff/mypy 为 local hook，直接调用该环境的
  `python3 -m ruff` / `python3 -m mypy`，不单独锁 rev。
- 复跑实验产出请用完整锁文件重建环境（用法见锁文件头注释），
  `requirements-ci.txt` 只保证 CI 的直接依赖（numpy/torch/jsonschema）。
- **GPU 环境有独立的锁**：`requirements-lock-gpu.txt` = `requirements-lock.txt`
  把 torch 换成同版本的 CUDA 构建（+cu126）并钉死其自带的 CUDA 运行库，
  由 `make freeze-gpu` 生成；CPU 锁 `make freeze` 之后必须跟着重新生成，
  `tests/_core_DockerEnvironmentTests.py` 核对两份锁逐包一致。Dockerfile 的
  默认构建目标是 CPU 镜像，`make docker-build-gpu` 才构建 GPU 镜像
  （基础镜像与 torch 的 CUDA 版本必须同主次版本，构建期自检会核对）。
- **`requirements/` 目录组织依赖层级**（三个文件都是指向根目录规范文件的
  薄别名，避免同一份依赖出现第二份手抄副本后漂移）：
  - `requirements/ci.txt` → 指向根目录 `requirements-ci.txt`
  - `requirements/lock.txt` → 指向根目录 `requirements-lock.txt`
  - `requirements/dev.txt` → 指向根目录 `requirements-lock.txt`（含质量门工具链）
- **覆盖率门是棘轮，不是固定阈值**：`make test-cov` 跑 pytest 并生成
  `coverage.xml`，随后由 `scripts/check_coverage_ratchet.py` 核对总覆盖率
  **不得低于** `docs/coverage_baseline.json` 记录的基线（当前 59.95%，
  以基线文件的 `measured_percent` 为唯一事实来源）；
  80% 是持续逼近的目标值，`make coverage-target` 按目标严格判定（当前
  会失败）。历史说明：此前 `make test-cov` 直接用 `--cov-fail-under=80`
  作硬门，但该门在基线提交上实测仅 58.08%、从未通过，等于没有门；
  改为棘轮后覆盖率回退会被真正拦住，补测试即可抬高基线。
- **预注册 schema 有两把尺子，必须一致**：JSON Schema
  （`schemas/preregistration.v1.json`）与 Python 校验器
  （`exp.preregistration_schema_error`）。`make preregistration-consistency`
  逐项核对二者对同一文件的判定；`make check` 同时包含该门与
  `check-schemas`（Draft-07 语法与 `$id` 唯一性）。
- 评审/审计产物不进入仓库（不留存过程性记录文件）；`exp/part_*.py`
  等机械拆分文件不要追加新代码，新代码写到
  拆分文件之外（见 [architecture/index.md](architecture/index.md) 与
  pyproject.toml 注释）。

> 已知缺口（如需补齐请在 .github/workflows 增加对应 job，本仓库约定
> CI 配置的改动须由维护者单独评审）：CI 无 lint/typecheck/覆盖率 job、
> 不触发 PR。补齐前，上述本地门是唯一静态检查入口。
