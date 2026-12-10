# SMELT-ISR 质量门统一入口。
#
# 用法（需先 `pip install -e ".[dev]"` 安装开发依赖）：
#   make check         全部质量门（lint + typecheck + test + coverage）
#   make lint          ruff 静态检查
#   make format        ruff 格式化（只影响手写文件，机械拆分文件由
#                      pyproject 的 per-file-ignores 范围约束）
#   make typecheck     mypy（exec 组合的拆分文件已被 exclude，见
#                      pyproject [tool.mypy] 的说明）
#   make test          全量回归（unittest discover，与 CI/循环测试门一致）
#   make test-cov      运行测试并生成覆盖率报告
#   make self-test     结构自测（含同种子逐位复现检查）
#   make repro-check   可复现性验证（seed 一致性、deterministic 检查、tracking-header 字段核对）
#   make audit-run RUN=runs/<名>  归档前核对运行目录（artifact manifest 逐文件
#                      SHA-256 复核 + config/environment/metrics/test 封条
#                      运行身份审计；CLI 细节见 docs/cli_reference.md）
#   make freeze        从当前环境重新生成 requirements-lock.txt（完整依赖锁）
#   make archive-reviews  把根目录散落的评审/审计文件归档进 reviews/
#   make docker-build  构建 Docker 镜像
#   make docker-run    运行 Docker 容器（CPU）
#   make docker-run-gpu 运行 Docker 容器（GPU，需 nvidia-container-toolkit）
#
# 注意：拆分文件（exp/part_*.py、exp/mainflow/、exp/analysisflow/、
# selfcheck/checks_*.py）由运行时门（py_compile + 全量 unittest +
# self-test）兜底，静态检查对它们关闭，理由见 pyproject 相关注释。

PYTHON ?= python3
DOCKER_IMAGE ?= smelt-isr:latest

.PHONY: help check lint format typecheck test test-cov self-test repro-check audit-run freeze archive-reviews docker-build docker-run docker-run-gpu

help:
	@echo "check / lint / format / typecheck / test / test-cov / self-test / repro-check / audit-run / freeze / archive-reviews / docker-build / docker-run / docker-run-gpu"

check: lint typecheck test-cov

lint:
	$(PYTHON) -m ruff check .

format:
	$(PYTHON) -m ruff format tests/ experiment.py \
		selfcheck/__init__.py selfcheck/_manifest.py \
		exp/__init__.py exp/_manifest.py exp/_runner.py \
		exp/analysis/
	$(PYTHON) -m ruff check --fix .

typecheck:
	$(PYTHON) -m mypy .

test:
	$(PYTHON) -m unittest discover -s tests -v

test-cov:
	$(PYTHON) -m pytest tests/ -v --cov=exp --cov=selfcheck --cov=experiment --cov-report=term-missing --cov-report=xml --cov-fail-under=80

self-test:
	$(PYTHON) experiment.py --self-test

repro-check:
	$(PYTHON) -m pytest tests/_core_ReproducibilityTests.py tests/_core_EnvironmentSnapshotTests.py -x -q

# 归档前的运行目录只读核对：先逐文件复核 artifact_manifest.json 的
# SHA-256/大小/类型，再做运行身份审计（config、environment、metrics、
# test 封条/账本、sanity 重复运行之间是否互相一致）。失败以非零状态
# 码退出。归档协议细节见 docs/experiment_protocol.md 与 docs/cli_reference.md。
audit-run:
	@test -n "$(RUN)" || { echo "用法: make audit-run RUN=runs/<运行目录>"; exit 2; }
	$(PYTHON) experiment.py --verify-manifest $(RUN)
	$(PYTHON) experiment.py --audit-run $(RUN)

# 从当前环境生成完整依赖锁（运行依赖 + 开发工具链 + 传递依赖）。头注释由
# 生成命令自带，保证重复执行结果稳定；pip/setuptools 属引导工具，不锁。
freeze:
	@printf '%s\n' \
		'# 完整环境锁文件（运行依赖 + 开发工具链 + 全部传递依赖），由 `make freeze` 生成。' \
		'#' \
		'# 用途：`requirements-ci.txt` 只 pin 两个直接依赖（numpy/torch），传递依赖' \
		'#（sympy、networkx、fsspec 等）随时间漂移后，同一 commit 的实验结果可能' \
		'# 因依赖行为差异而不可复现。本文件把「直接依赖 + 全部传递依赖 + 质量门' \
		'# 工具链（pytest/pytest-cov/ruff/mypy/pre-commit/pip-audit）」逐包锁死，' \
		'# 使任意机器上都能重建与产出结果、验证结果时逐位一致的 Python 环境。' \
		'#' \
		'# 重建环境（CPU wheel，与 CI 同源；Python 基线 3.12）：' \
		'#   python -m pip install -r requirements-lock.txt \' \
		'#     --extra-index-url https://download.pytorch.org/whl/cpu' \
		'#' \
		'# 重新生成（依赖升级后）：make freeze' \
		'# 注意：torch 的 `+cpu` 本地版本号要求带上面的 CPU wheel 源。' \
		> requirements-lock.txt
	@$(PYTHON) -m pip freeze | grep -vE '^(pip|setuptools|wheel)==' >> requirements-lock.txt
	@echo "已更新 requirements-lock.txt"

# 仓库约定：评审/审计产物统一放 reviews/，不得散落在仓库根目录。
# 对根目录出现的评审文件做一次性归档（重名时跳过并提示，绝不覆盖）。
archive-reviews:
	@mkdir -p reviews
	@found=0; \
	for f in CODE_REVIEW* code_review* REVIEW_* review_* AUDIT_* .audit-* .audit_pass*; do \
		[ -f "$$f" ] || continue; \
		if [ -e "reviews/$$f" ]; then echo "跳过（reviews/ 已有同名文件）: $$f"; continue; fi; \
		mv "$$f" reviews/ && echo "归档: $$f" && found=1; \
	done; \
	[ $$found -eq 1 ] && echo "完成。请执行: git add -A reviews . && git commit" || echo "根目录没有待归档的评审文件。"

docker-build:
	docker build -t $(DOCKER_IMAGE) .

docker-run:
	docker run --rm -it -v $(PWD):/workspace $(DOCKER_IMAGE)

docker-run-gpu:
	docker run --rm -it --gpus all --shm-size=8g -v $(PWD):/workspace $(DOCKER_IMAGE)
