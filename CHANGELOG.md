# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- 工程规范（工具链一致性）：pre-commit 的 ruff / mypy 从「镜像仓固定 rev（ruff v0.9.0 / mypy v1.15.0）」改为 local hook 调用当前环境的 `python3 -m ruff` / `python3 -m mypy`，与 `requirements-lock.txt`（ruff==0.17.6 / mypy==2.4.1）严格同源，消除同一 commit 在 pre-commit、`make lint` 与锁环境三个入口跑出不同静态检查结果的漂移；前提是先装好开发环境（`pip install -e ".[dev]"` 或完整锁文件）。对齐后落实了两处既有缺口：(1) mypy hook 的 files 范围与 [tool.mypy] exclude 不一致（把 tests/ 传给 mypy 产生 76 处 star-import 夹具误报，且旧 rev 下同样失败、从未真正通过），现按文档口径收窄到 experiment.py + exp/selfcheck 手写文件；(2) reviews/ 归档产物冻结，加入 ruff extend-exclude 与 pre-commit 顶层 exclude，历史评审文件不再被格式化改写
- 工程规范（lint 门修复）：ruff 0.17.6（锁文件版本）在 exp/analysis/ 与 exp/_helpers.py 检出 11 处既有违规（此前被 pre-commit 旧 rev 掩盖）：修复 `_finite_float` 的多出口（PLR0911）、渲染循环改 list.extend（PERF401×5）、魔数 2 提取为 MIN_BUCKETS 常量（PLR2004）；两个分析编排入口（run_curve_phenotype_analysis / run_type_sm_analysis）按「单一编排流程不拆散」的理由以 noqa 显式豁免复杂度告警并写明依据。`make lint` / `make typecheck` 恢复全绿
- 工程规范（锁文件补全）：`requirements-lock.txt` 重新生成（`make freeze`），补上此前声明覆盖但实际缺失的质量门工具链（pytest-cov、coverage、pre-commit、pip-audit 及其传递依赖）——旧锁装不出 `make check` 与 pre-commit 所需环境
- 工程规范：Makefile 新增 `audit-run` 目标（`--verify-manifest` 逐文件 SHA-256 复核 + `--audit-run` 运行身份审计一键执行，归档前核对）；新增 `docs/INDEX.md` 文档索引（30+ 篇文档的按任务查表与主题清单，并如实记录 CI 质量门现状与本地补偿门）
- 测试：数据清单（data manifest）schema 合法性检查改为不依赖 jsonschema 的 stdlib 校验（必需字段、additionalProperties、指纹格式、split_record/effective_train 结构），CI 不再因缺 jsonschema 静默跳过全部校验；jsonschema 可用时仍作为加强层运行
- 工程规范（可复现性）：新增 `requirements-lock.txt` 完整依赖锁（运行依赖 + 质量门工具链 + 全部传递依赖逐包 pin，与 CI 的 numpy==2.5.4 / torch==2.14.1+cpu 基线一致），并配套 `make freeze` 一键重新生成；`requirements-ci.txt` 头部补充重建可复现环境的用法说明。复跑历史实验产出或验证质量门时以锁文件为准，避免传递依赖漂移导致结果不可复现
- 工程规范（仓库卫生）：根目录 153 个历史评审/审计产物（`CODE_REVIEW*` / `REVIEW*` / `AUDIT*` / `.audit*` / `.json` 评审记录）全部以 `git mv` 归档进既有的 `reviews/` 目录（保留 git 历史，内容零修改）；新增 `make archive-reviews` 目标把「评审文件只进 reviews/、不散落根目录」固化为可执行约定（重名跳过、绝不覆盖）
- 仓库卫生：移除误提交的一次性脚手架 `tmp/`（`tmp/pkg2*`、`tmp/pkg2_test.py`）与占位文件 `test.txt`，`tmp/`、`temp/` 加入 `.gitignore`；根目录手工冒烟脚本 `test_validate.py` 移至 `scripts/validate_config.py`（内容不变，仍从仓库根目录运行）
- 仓库卫生（数据与脚本残留）：根目录一次性评审脚本 `review_20261206_1900.py`、`review_agent.sh` 按「评审产物只进 reviews/」约定归档（`git mv` 保留历史）；移除无任何引用的遗留物 `test_syntax.py`（无断言的孤儿片段，未被任何测试收集）、`package.json`/`package-lock.json`（声明的 commitlint/eslint/prettier 无配置无使用，JS 工具链残留）、`corpus_proper.txt`/`corpus_test.txt`（两者字节级重复）与 `corpus_extended.txt`（无引用占位语料）；保留 README 与示例引用的 `corpus.txt` 作为唯一示例语料，消除「哪份语料产出哪份结果」的数据溯源歧义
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
