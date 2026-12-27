# SMELT-ISR AI 编码助手操作规范

本文件供 AI 编码助手（及协助开发的人类）阅读。遵守以下规范，保证科研可复现性与工程规范不被破坏。

## 1. 绝对禁止操作（硬红线）

- **不要删除、修改或移动 `.github/` 目录下的任何文件**（CI 配置，由维护者单独评审）。
- **不要删除或移动任何 `README*.md`**（含 `README.md`、`README_en.md`、`README_zh.md` 等所有语言版本），它们是项目说明文档。
- 不要删除或移动 `LICENSE`、`CITATION.cff`、`codemeta.json`、`CODEOWNERS`、`CONTRIBUTING.md`、`SECURITY.md`。
- 不要删除或移动 `schemas/`、`scripts/`、`docs/`、`tests/`、`selfcheck/` 下的现有文件，除非有明确的变更理由并同步更新相关可复现性产物。

## 2. 允许与鼓励的操作

- 新 Python 代码写入拆分文件（`exp/part_*.py`、`exp/mainflow/*.py`、`exp/analysisflow/*.py`、`selfcheck/checks_*.py`）之外的手写文件：`experiment.py`、`exp/_helpers.py`、`exp/analysis/`、`tests/`、`scripts/`、`docs/`。
- 修改 `Makefile`、`pyproject.toml`、`.pre-commit-config.yaml`（但不要改 `.github/`）。
- 新增 `AGENTS.md`、`CHANGELOG.md` 等项目元文件。
- 在 `docs/` 下补充方法学文档，但不要改动 `README*.md` 的内容（除非维护者明确要求）。
- 提交时遵循 [约定式提交](https://www.conventionalcommits.org/)（如 `feat:`、`fix:`、`docs:`）。
- PR 描述需说明变更对可复现性的影响（是否改动 `Config`、`mode_cost_profile`、统计口径、预注册 schema 等）。

## 3. 提交前必须运行

```bash
pip install -e ".[dev]"
pre-commit run --all-files
make check
```

`make check` 包含：`lint`（ruff）、`typecheck`（mypy）、`test-cov`（pytest + 覆盖率棘轮门：不得低于 `docs/coverage_baseline.json` 记录的基线，目标 80% 由 `make coverage-target` 单独逼近）、`self-test`（`--self-test` 逐位复现检查）、`security`（pip-audit）、`preregistration-validate`（预注册 Schema 校验）、`preregistration-consistency`（Schema 与 Python 校验器一致）、`check-schemas`（schemas/ 自身有效性）、`readme-consistency`（中英文 README 一致性）、`doc-references`（文档引用不悬空）。

提交前若新增/修改了 `docs/`、根目录 Markdown 或代码内被文档引用的路径，注意 `doc-references` 门会核对手写 Markdown 的链接与反引号路径引用；新增公共测试类必须汇入 `tests/test_core.py`（`CoreTestCollectionTests` 会拦截漏汇）。提高覆盖率基线时同步更新 `docs/coverage_baseline.json` 的 `measured_percent` 与 `measured_at`。

## 4. 可复现性义务

任何改动以下内容的 PR/提交，必须同步更新相关可复现性产物：

| 改动范围 | 必须同步更新 |
|---|---|
| `exp/part_000_config.py` Config 字段 | `config_defaults.md`、预注册 schema、默认值文档 |
| `exp/part_0xx_*.py` 训练/评估逻辑 | `docs/cli_reference.md`、测试用例、`--self-test` |
| `schemas/*.json` | `preregistration.example.json`、验证脚本 |
| 依赖版本 | `requirements-lock.txt`（`make freeze` 重新生成）、`requirements-lock-gpu.txt`（`make freeze-gpu` 重新生成）、`Dockerfile` |
| CLI 参数 | `docs/cli_reference.md`、`README.md`（如涉及用户可见行为） |

## 5. 审查清单

审核时请确认：

- [ ] `pre-commit run --all-files` 无错误
- [ ] `make check` 全部通过
- [ ] 新增公共 API 有类型注解与 docstring
- [ ] 新增 CLI 参数已同步到 `docs/cli_reference.md`
- [ ] 涉及可复现性核心路径的改动有对应测试用例
- [ ] 未修改 `.github/` 下任何文件
- [ ] 未删除或移动任何 `README*.md`

## 6. 社区规范

- 使用中文或英文提问/讨论均可，保持尊重。
- 安全漏洞请参阅 `SECURITY.md`，不要在公开 Issue 中披露。
- 引用本项目请使用 `CITATION.cff` 或 `codemeta.json`。
