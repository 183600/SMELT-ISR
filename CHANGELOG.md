# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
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