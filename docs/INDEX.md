# 文档索引

docs/ 下的说明文档按「写下的时间 + 主题」累积，数量多且命名相近。
本索引是唯一的导读地图：先按你要做的事查表，再按主题清单深入。
新文档合入时请在此登记（一行主题 + 一行适用场景），否则视为未完成。

## 按任务查表（先读这里）

| 你要做的事 | 先读 | 再读 |
|---|---|---|
| 第一次跑通实验 | [../README.md](../README.md) 快速开始 | [cli_reference.md](cli_reference.md) |
| 设计一个正式实验（对照/种子/功效） | [experiment_protocol.md](experiment_protocol.md) | [design_preparation.md](design_preparation.md)、[experiment_decision_tree.md](experiment_decision_tree.md) |
| 预注册 / 冻结 / 归档一次运行 | [experiment_protocol.md](experiment_protocol.md) | [json_schemas.md](json_schemas.md) |
| 复跑或核对历史结果 | [reproducibility/index.md](reproducibility/index.md) | [environment_determinism.md](environment_determinism.md) |
| 复现论文（SMELT 附录 A） | [paper_reproduction.md](paper_reproduction.md) | [reproducibility/index.md](reproducibility/index.md) |
| 改数据管线 / 查数据口径 | [config_defaults.md](config_defaults.md) | [design_notes.md](design_notes.md) |
| 解读 --compare 统计报告 | [result_analysis_improvements.md](result_analysis_improvements.md) | [comparative_ablation_guide.md](comparative_ablation_guide.md) |
| 核对「换一批种子/加大重分次数结论是否还成立」 | [result_analysis_seed_stability_20261211.md](result_analysis_seed_stability_20261211.md) | [result_analysis_research_method_enhancement.md](result_analysis_research_method_enhancement.md) |
| 量化清洗对下游指标的因果效应 | [data_processing_methodology_improvements_v5.md](data_processing_methodology_improvements_v5.md) | [comparative_ablation_guide.md](comparative_ablation_guide.md) §2.5 |
| 规划评估窗口数 / 冻结评估精度设计 | [data_processing_methodology_improvements_v6.md](data_processing_methodology_improvements_v6.md) | [json_schemas.md](json_schemas.md) |
| 看代码结构 / 找实现位置 | [architecture/index.md](architecture/index.md) | [api/index.md](api/index.md) |
| 修改质量门 / 工程流程 | [../Makefile](../Makefile)、[../pyproject.toml](../pyproject.toml) | 本文件「质量门与 CI 现状」 |

## 主题清单

### 复现性与环境
- [reproducibility/index.md](reproducibility/index.md) — 三层级复现（recipe/budget/numerical）、种子控制、环境快照、容差表；**复现性主张的权威文档**
- [environment_determinism.md](environment_determinism.md) — environment.json schema、`--check-environment` 用法与局限
- [paper_reproduction.md](paper_reproduction.md) — 论文网格单元复现（`--paper-cell`）与保真度报告
- [reproducibility_engineering_20261120.md](reproducibility_engineering_20261120.md) — 复现性工程的历史设计记录

### 实验设计与协议
- [experiment_protocol.md](experiment_protocol.md) — 冻结 → 预注册 → 运行 → 解盲 → 归档 的完整协议；**做确证实验前必读**
- [design_preparation.md](design_preparation.md) / [design_preparation_improvements_20261204.md](design_preparation_improvements_20261204.md) — 设计准备与预检（`--design-readiness`）
- [experiment_decision_tree.md](experiment_decision_tree.md) — 选哪种实验设计的决策树
- [comparative_ablation_guide.md](comparative_ablation_guide.md) — 全因子消融（`--suite-ablation`）与机制对照
- [config_defaults.md](config_defaults.md) — 默认配置表与预注册期间的修改禁令

### 数据方法
- [data_processing_methodology_recommendations.md](data_processing_methodology_recommendations.md) — 数据处理方法建议的入口文档
- [data_processing_methodology_improvements_v2.md](data_processing_methodology_improvements_v2.md) / [_v3.md](data_processing_methodology_improvements_v3.md) / [_v4.md](data_processing_methodology_improvements_v4.md) / [_v5.md](data_processing_methodology_improvements_v5.md) / [_v6.md](data_processing_methodology_improvements_v6.md) / [_20261129.md](data_processing_methodology_improvements_20261129.md) — 数据管线的迭代改进记录（防泄露、清洗、清单、审计、清洗消融、评估窗口功效规划）
- [json_schemas.md](json_schemas.md) — data_plan / data_manifest / preregistration 等 JSON schema 说明
- [methodology_audit.md](methodology_audit.md) — 方法论审计台账（多项改进的出处编号）

### 统计与结果分析
- [result_analysis_improvements.md](result_analysis_improvements.md) — 显著性/等价性/多重比较/效应量的分析口径
- [result_analysis_research_method_enhancement.md](result_analysis_research_method_enhancement.md) — 分析方法的扩展（帕累托、层级多重性等）
- [result_analysis_seed_stability_20261211.md](result_analysis_seed_stability_20261211.md) — 种子抽样稳定性（平衡对半切分）与重分充分性（bootstrap MC 误差）诊断；**分析自身可靠性的量化层**（`--seed-stability` / `--bootstrap-diagnostics`）
- [ANALYSIS_IMPROVEMENTS.md](ANALYSIS_IMPROVEMENTS.md) — exp/analysis/ 扩展包（元分析、盲分析、multiverse、Type S/M）
- [scientific_method_improvements.md](scientific_method_improvements.md) / [research_methodology_enhancement_2026.md](research_methodology_enhancement_2026.md) / [research_methodology_improvements_plan.md](research_methodology_improvements_plan.md) — 科研方法改进的总体规划与台账

### 代码与工程
- [architecture/index.md](architecture/index.md) — exec 组合架构（exp/part_*.py）与手写代码边界
- [api/index.md](api/index.md) — 公共 API 导览
- [cli_reference.md](cli_reference.md) — 全部 CLI 参数、默认值与受控变量约定
- [design_notes.md](design_notes.md) — 实现设计笔记
- [external_verification_2026-10-26.md](external_verification_2026-10-26.md) — 外部验证记录
- [engineering_reproducibility_improvements_2026.md](engineering_reproducibility_improvements_2026.md) — 可复现性与工程规范的持续改进建议；**从可复现性与工程规范角度的具体改进措施**

## 质量门与 CI 现状（工程边界须知）

- **CI（.github/workflows/tests.yml）只跑 `pytest tests/ -x -q`**，触发条件是
  push 到 main 与手动 dispatch（**不含 PR 触发**）；lint / typecheck / 覆盖率
  门不在 CI 中。因此合并前的静态检查依赖本地门：
  `pre-commit run --all-files` 与 `make check`（ruff + mypy + pytest-cov ≥80%）。
- **工具版本以 `requirements-lock.txt` 为唯一事实来源**（`make freeze` 重新
  生成）；pre-commit 的 ruff/mypy 为 local hook，直接调用该环境的
  `python3 -m ruff` / `python3 -m mypy`，不单独锁 rev。
- 复跑实验产出请用完整锁文件重建环境（用法见锁文件头注释），
  `requirements-ci.txt` 只保证 CI 的直接依赖。
- **`requirements/` 目录组织依赖层级**：
  - `requirements/ci.txt` → CI 依赖（numpy/torch pin 精确版本）
  - `requirements/lock.txt` → 完整锁定文件（含传递依赖）
  - `requirements/dev.txt` → 开发依赖（同 ci.txt）
- 评审/审计产物只进 `reviews/`，不散落仓库根目录（`make archive-reviews`
  负责归档）；`exp/part_*.py` 等机械拆分文件不要追加新代码，新代码写到
  拆分文件之外（见 [architecture/index.md](architecture/index.md) 与
  pyproject.toml 注释）。

> 已知缺口（如需补齐请在 .github/workflows 增加对应 job，本仓库约定
> CI 配置的改动须由维护者单独评审）：CI 无 lint/typecheck/覆盖率 job、
> 不触发 PR。补齐前，上述本地门是唯一静态检查入口。
