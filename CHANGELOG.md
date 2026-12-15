# 变更日志

本项目遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.0.0/)，并采用 [语义化版本](https://semver.org/lang/zh-CN/)。

## [未发布]

### 新增
- 工程规范：增加 `CONTRIBUTING.md`（贡献指南）、`SECURITY.md`（安全策略）、`CODEOWNERS`（代码所有者）、`codemeta.json`（研究软件元数据）。
- 可复现性：增加 `.python-version`（显式锁定 Python 基线版本）。
- 质量门：`Makefile` 新增 `security`（pip-audit 依赖漏洞扫描）、`preregistration-validate`（预注册文件 JSON Schema 验证）、`readme-consistency`（中英文 README 一致性检查）。
- 脚本：新增 `scripts/validate_preregistration.py`、`scripts/check_readme_consistency.py`。
- 架构文档：新增 `docs/architecture/decisions/adr-001-exec-architecture.md`（记录 `exp/` exec 组合架构的设计 rationale 与边界）。

### 变更
- 无

### 废弃
- 无

### 移除
- 无

### 修复
- 无

### 安全
- 无

## [0.1.0] - 2026-11-20

### 新增
- 首个公开版本，基于 SMELT (arXiv:2609.01343v1) 的延迟合并路由实验。
- 8 种模型模式（base, smelt, local_base, local_base_k2, A, B, B_early, dense）。
- 预注册协议、环境/代码/数据指纹、多种子统计（t 检验、Welch 检验、符号翻转、TOST 等价性、Holm/BH 校正、MDE）。
- artifact_manifest.json 归档校验、测试集访问账本、盲分析、负对照、多重宇宙分析、序贯检验、元分析。
- 50+ 个测试文件、ruff/mypy 静态检查、pre-commit 钩子、Makefile 质量门、Docker 镜像。
- CITATION.cff 引用元数据、JSON Schema（data_manifest、preregistration）。
