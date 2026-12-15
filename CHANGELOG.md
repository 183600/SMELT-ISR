# SMELT-ISR 变更日志

本项目遵循 [约定式提交](https://www.conventionalcommits.org/)。
所有影响可复现性核心路径的变更（`Config`、`mode_cost_profile`、统计口径、预注册 schema、CLI 参数、依赖版本）必须在此记录，并同步更新相关可复现性产物（见 `AGENTS.md` 第 4 条）。

## [0.1.0] - 2026-11-20

### 初始发布

- 三层复现体系：recipe（架构+协议）/ budget（FLOPs/参数/KV/S）/ numerical（逐位）
- 环境快照 `environment.json`（`smelt-isr/environment/v1`，`environment_id`）
- 预注册机制（`preregistration.json` + `schemas/preregistration.v1.json` Schema 校验）
- 数据审计与泄露硬门（跨 split 重复、分布偏移、标签完整性、评估重复）
- 受控变量检查 `--compare`（优化器/学习率/步数/batch/AMP/设备等逐项核对）
- 多种子统计（Mean ± Std、95% CI、t/Welch、符号翻转、Holm 校正、MDE、TOST 等价性、所需种子数、脆弱性/伪重复/attrition 界）
- 单因素机制对照（`local_base_k2`、`B_early`）与全因子消融完整性检查
- 运行顺序随机化/平衡（`randomized`/`counterbalanced`/`williams`，`run_order.json`、`design_plan.json`）
- 归档与 artifact manifest（`artifact_manifest.json`、`--write-manifest`/`--verify-manifest`/`--audit-run`）
- 测试集访问账本（`test_access_ledger.jsonl`、`--test-ledger`/`--final-test-comparison`）
- 冻结机制（`EXPERIMENT_FREEZE`、`frozen_commit`/`frozen_source_tree_sha256`、`source_tree_fingerprint.json`）
- 文档：`docs/experiment_protocol.md`、`docs/design_preparation.md`、`docs/comparative_ablation_guide.md`、`docs/paper_reproduction.md`、`docs/reproducibility/index.md`、`docs/environment_determinism.md`、`docs/json_schemas.md`、`docs/cli_reference.md`、`docs/config_defaults.md`、`docs/architecture/index.md`、`docs/api/index.md`
- 工程：`Makefile` 质量门（lint/format/typecheck/test/test-cov/self-test/repro-check/security/preregistration-validate/readme-consistency/audit-run/freeze）、`.pre-commit-config.yaml`（保护 `.github/`）、`pyproject.toml`（ruff/mypy/pytest）、`requirements-lock.txt`、`requirements-ci.txt`、`Dockerfile`、`CODEOWNERS`、`CONTRIBUTING.md`、`SECURITY.md`、`CITATION.cff`、`codemeta.json`、`pip-audit`
- 数据卡片（`exp/part_063_data_card.py`，`smelt-isr/data-card/v1`）
- 路由干预（`--routing-interventions`）、评估窗口审计（`evaluation_design_audit`）、元分析资格、`null_results_registry`

## [未发布] - 工程规范补充（本次改进）

### 新增文件

- `AGENTS.md`：AI 编码助手操作规范（硬红线：不修改 `.github/`、不删除或移动 `README*.md`、新代码不写拆分文件、提交前运行 `make check`）
- `CHANGELOG.md`：本变更日志，记录可复现性相关版本变更
- `scripts/check_schemas.py`：验证 `schemas/` 下 JSON Schema 文件自身的有效性（Draft-07 语法、`$id` 唯一、必需字段存在）

### Makefile 新增目标

- `license-check`：依赖许可证扫描（兼容科研开源发布）
- `sbom-export`：导出软件物料清单（SBOM，用于可复现环境审计）
- `check-schemas`：运行 `scripts/check_schemas.py` 校验所有 `schemas/*.json`
- `reproducibility-audit-all`：对全部 `runs/` 目录执行 `--verify-manifest` + `--audit-run` 的只读归档前核对
