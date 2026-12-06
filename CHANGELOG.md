# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- 工程规范（可复现性）：新增 `requirements-lock.txt` 完整依赖锁（运行依赖 + 质量门工具链 + 全部传递依赖逐包 pin，与 CI 的 numpy==2.5.4 / torch==2.14.1+cpu 基线一致），并配套 `make freeze` 一键重新生成；`requirements-ci.txt` 头部补充重建可复现环境的用法说明。复跑历史实验产出或验证质量门时以锁文件为准，避免传递依赖漂移导致结果不可复现
- 工程规范（仓库卫生）：根目录 153 个历史评审/审计产物（`CODE_REVIEW*` / `REVIEW*` / `AUDIT*` / `.audit*` / `.json` 评审记录）全部以 `git mv` 归档进既有的 `reviews/` 目录（保留 git 历史，内容零修改）；新增 `make archive-reviews` 目标把「评审文件只进 reviews/、不散落根目录」固化为可执行约定（重名跳过、绝不覆盖）
- 仓库卫生：移除误提交的一次性脚手架 `tmp/`（`tmp/pkg2*`、`tmp/pkg2_test.py`）与占位文件 `test.txt`，`tmp/`、`temp/` 加入 `.gitignore`；根目录手工冒烟脚本 `test_validate.py` 移至 `scripts/validate_config.py`（内容不变，仍从仓库根目录运行）

### Added
- 实验设计与准备：研究过程账本（exp/part_069_research_ledgers.py，docs/design_preparation_improvements_20261204.md）——设计沿革账本（`--design-history-append` / `--check-design-history`，SHA-256 哈希链 + 引用文件指纹，把「试点校准 → 设计修订 → 新预注册」血缘变成机器可核对链条）、查看账本（`--record-peek` 记录、`--sequential-testing --peek-ledger` 从账本取实际查看次数 K 替代自报，删行低报即失败）、种子集合守卫（`--check-seed-set` 把运行目录实际 (mode, seed) 与预注册逐单元核对，预注册外单元即失败，「加种子必须换新预注册」的机械执行）；三账本均只追加、可审计、篡改可见（tests/_core_ResearchLedgerTests.py）
- 结果分析：盲分析工作流 `blind_analysis_plan` / `load_blind_mapping` / `apply_blind_labels` / `unblind_analysis`（映射文件 schema `smelt-isr/blinding-mapping/v1`，完整性摘要、篡改拒绝、解盲留痕），`--compare` 新增 `[blinding]` 状态小节并随 `blinding_status` 落盘（tests/_core_BlindAnalysisTests.py）
- 结果分析：判定指标 × 成本平面的帕累托前沿分析（`result_extensions.pareto_frontier`），被支配方案标记 `[pareto-dominated]`，`--compare-csv` 自动派生 `FILE.pareto.csv`，Markdown 摘要新增「帕累托前沿」小节
- 结果分析：层级化多重比较控制（`result_extensions.hierarchical_multiplicity`）——主假设层（预注册对比，Holm α=0.05）/ 次要假设层（登记假设的对比与全因子消融，Holm α=0.025）/ 探索层（其余，BH-FDR q=0.10），`[hierarchical-fwer]` 小节随报告输出
- 依赖安全扫描配置 (pip-audit)
- 测试覆盖率配置 (pytest-cov, 80% 阈值)
- 文档目录结构 (docs/architecture, docs/reproducibility, docs/experiment-design, docs/api)
- CHANGELOG 与语义化版本发布流程
- Dependabot 自动依赖更新配置
- Dockerfile 与 devcontainer 支持

### Changed
- 更新 pyproject.toml 开发依赖
- 更新 Makefile 增加覆盖率检查目标

## [0.1.0] - 2026-11-29

### Added
- 初始版本发布
- SMELT 稀疏 MoE Transformer 实验框架
- 完整的配置系统 (Config dataclass，验证、成本模型、论文复现预设)
- 多模式支持 (base, smelt, A, B, local_base, B_early, dense, ngram)
- 确定性训练循环 (固定随机种子、确定性算法、RNG 状态存档)
- 预注册机制 (Schema 校验、冻结 commit、功效分析、停止规则)
- 环境快照 (Git commit、源码树指纹、依赖清单、CUDA 环境)
- 数据审计 (分布偏移、泄露检测、标签完整性、时序隔离)
- 复现包导出 (代码指纹、环境、运行证据、git archive)
- 论文复现保真度报告 (recipe/budget/numerical 三层级)
- 预算匹配 (完整计算图 FLOPs/参数/KV cache 成本模型)
- 工程化工具链 (pyproject.toml, ruff, mypy, pre-commit, Makefile, pytest)
- CI/CD (GitHub Actions: tests, sync, continuous-loop, opencode-issue)