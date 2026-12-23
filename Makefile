# SMELT-ISR 质量门统一入口。
#
# 用法（需先 `pip install -e ".[dev]"` 安装开发依赖）：
#   make check         全部质量门（lint + typecheck + test + coverage + self-test +
#                      security + preregistration-validate + preregistration-consistency +
#                      check-schemas + readme-consistency + doc-references）
#   make check-schemas 验证 schemas/ 下全部 JSON Schema 文件自身的有效性
#   make doc-references  核对手写 Markdown 文档中的文件引用不悬空
#   make license-check 依赖许可证扫描（兼容科研开源发布）
#   make sbom-export   导出软件物料清单（SBOM，用于可复现环境审计）
#   make reproducibility-audit-all  对全部 runs/ 目录执行只读归档前核对
#   make lint          ruff 静态检查
#   make format        ruff 格式化（只影响手写文件，机械拆分文件由
#                      pyproject 的 per-file-ignores 范围约束）
#   make typecheck     mypy（exec 组合的拆分文件已被 exclude，见
#                      pyproject [tool.mypy] 的说明）
#   make test          全量回归（unittest discover，与 CI/循环测试门一致）
#   make test-cov      运行测试并生成覆盖率报告 + 覆盖率棘轮门（不得回退）
#   make coverage-target  覆盖率目标门（按 80% 目标严格判定）
#   make self-test     结构自测（含同种子逐位复现检查）
#   make repro-check   可复现性验证（seed 一致性、deterministic 检查、tracking-header 字段核对）
#   make security      依赖漏洞扫描（pip-audit -r requirements-lock.txt）
#   make preregistration-validate  验证 preregistration.example.json 符合 JSON Schema
#   make preregistration-consistency  核对 JSON Schema 与 Python 预注册校验器一致
#   make readme-consistency  中英文 README 一致性检查（README.md vs README_en.md）
#   make audit-run RUN=runs/<名>  归档前核对运行目录（artifact manifest 逐文件
#                      SHA-256 复核 + config/environment/metrics/test 封条
#                      运行身份审计；CLI 细节见 docs/cli_reference.md）
#   make freeze        从当前环境重新生成 requirements-lock.txt（完整依赖锁）
#   make docker-build  构建 Docker 镜像
#   make docker-run    运行 Docker 容器（CPU）
#   make docker-run-gpu 运行 Docker 容器（GPU，需 nvidia-container-toolkit）
#
# 注意：拆分文件（exp/part_*.py、exp/mainflow/、exp/analysisflow/、
# selfcheck/checks_*.py）由运行时门（py_compile + 全量 unittest +
# self-test）兜底，静态检查对它们关闭，理由见 pyproject 相关注释。

PYTHON ?= python3
DOCKER_IMAGE ?= smelt-isr:latest

.PHONY: help check lint format typecheck test test-cov coverage-target self-test repro-check security preregistration-validate preregistration-consistency readme-consistency doc-references audit-run freeze docker-build docker-run docker-run-gpu check-schemas license-check sbom-export reproducibility-audit-all

help:
	@echo "check / lint / format / typecheck / test / test-cov / coverage-target / self-test / repro-check / security / preregistration-validate / preregistration-consistency / readme-consistency / doc-references / audit-run / freeze / docker-build / docker-run / docker-run-gpu"

check: lint typecheck test-cov self-test security preregistration-validate preregistration-consistency check-schemas readme-consistency doc-references

lint:
	$(PYTHON) -m ruff check .

# --force-exclude：显式传参的两个生成式 manifest（exp/_manifest.py、
# selfcheck/_manifest.py）在 pyproject [tool.ruff] extend-exclude 里，
# 与 pre-commit 的 ruff-format 钩子同一口径；不加时显式传参会绕过
# exclude，每跑一次 make format 就把生成文件整体重排一遍。
format:
	$(PYTHON) -m ruff format --force-exclude tests/ experiment.py scripts/ exp/_helpers.py \
		selfcheck/__init__.py selfcheck/_manifest.py \
		exp/__init__.py exp/_manifest.py exp/_runner.py \
		exp/analysis/
	$(PYTHON) -m ruff check --fix .

typecheck:
	$(PYTHON) -m mypy .

test:
	$(PYTHON) -m unittest discover -s tests -v

test-cov:
	$(PYTHON) -m pytest tests/ -v --cov=exp --cov=selfcheck --cov=experiment --cov-report=term-missing --cov-report=xml
	$(PYTHON) scripts/check_coverage_ratchet.py --coverage coverage.xml --baseline docs/coverage_baseline.json

# 覆盖率目标门：与棘轮门同一份 coverage.xml，按 80% 目标严格判定。
# 当前基线 59.95%（见 docs/coverage_baseline.json），因此该门目前会失败；
# 它用于持续逼近目标值，棘轮门（test-cov 内）才是防回退的强制门。
coverage-target:
	$(PYTHON) scripts/check_coverage_ratchet.py --coverage coverage.xml --baseline docs/coverage_baseline.json --target 80 --strict-target

self-test:
	$(PYTHON) experiment.py --self-test

repro-check:
	$(PYTHON) -m pytest tests/_core_ReproducibilityTests.py tests/_core_EnvironmentSnapshotTests.py -x -q

# 依赖漏洞扫描（pip-audit 需先 pip install -e ".[dev]"）。
# 锁文件把 torch 钉到 CPU 本地版本（torch==2.14.1+cpu），该版本只在
# PyTorch 的 CPU wheel 源里存在；不带 --extra-index-url 时 pip-audit 的
# 依赖解析会直接失败（"No matching distribution found"），漏洞扫描因此
# 形同虚设——必须显式给出同一个 wheel 源。
security:
	$(PYTHON) -m pip_audit -r requirements-lock.txt \
		--extra-index-url https://download.pytorch.org/whl/cpu \
		|| { echo 'pip-audit 发现漏洞，请更新依赖后重新 `make freeze`'; exit 1; }

# 验证预注册示例文件是否符合 JSON Schema
preregistration-validate:
	$(PYTHON) scripts/validate_preregistration.py preregistration.example.json schemas/preregistration.v1.json

# 核对 JSON Schema 与 Python 预注册校验器（exp 的 preregistration_schema_error）
# 是否给出相同判定：字段集合、显式 null 口径与条件约束任一漂移都失败。
preregistration-consistency:
	$(PYTHON) scripts/check_preregistration_consistency.py schemas/preregistration.v1.json preregistration.example.json

# 中英文 README 一致性检查（非阻塞，仅警告；CI/本地门中使用 --strict 时才失败）
readme-consistency:
	$(PYTHON) scripts/check_readme_consistency.py || true

# 文档引用完整性：docs/ 与根目录说明文档（README*.md 除外，其一致性
# 由 readme-consistency 门负责、内容变更须维护者评审）中的 Markdown
# 链接与反引号路径引用必须指向真实存在的文件，防止悬空引用漂移。
# 口径与豁免清单见 scripts/check_doc_references.py 模块 docstring。
doc-references:
	$(PYTHON) scripts/check_doc_references.py

# 归档前的运行目录只读核对：先逐文件复核 artifact_manifest.json 的
# SHA-256/大小/类型，再做运行身份审计（config、environment、metrics、
# test 封条/账本、sanity 重复运行之间是否互相一致）。失败以非零状态
# 码退出。归档协议细节见 docs/experiment_protocol.md 与 docs/cli_reference.md。
audit-run:
	@test -n "$(RUN)" || { echo '用法: make audit-run RUN=runs/<运行目录>'; exit 2; }
	$(PYTHON) experiment.py --verify-manifest $(RUN)
	$(PYTHON) experiment.py --audit-run $(RUN)

# 验证 schemas/ 下全部 JSON Schema 文件自身的有效性（Draft-07 语法、
# $id 唯一、必需字段存在）。不依赖网络，仅本地校验。
check-schemas:
	$(PYTHON) scripts/check_schemas.py

# 依赖许可证扫描（pip-licenses 不在锁文件中时退回提示；科研开源
# 发布需确认无限制性许可证意外混入）。
license-check:
	@$(PYTHON) -m pip show pip-licenses >/dev/null 2>&1 && $(PYTHON) -m pip_licenses --from=requirements-lock.txt --format=json --output-file=/tmp/sbom_licenses.json && echo '许可证清单已写入 /tmp/sbom_licenses.json' || { echo '[warn] pip-licenses 未安装，跳过详细许可证扫描；可 `pip install pip-licenses` 后重新运行'; exit 0; }

# 导出软件物料清单（SBOM）：已安装发行包的规范名与精确版本，
# 用于可复现环境审计与归档随运行目录一并保存。
sbom-export:
	@$(PYTHON) -m pip freeze --all > /tmp/sbom_packages.txt 2>/dev/null && cp /tmp/sbom_packages.txt sbom.txt && echo "SBOM 已写入 sbom.txt" || { echo "[warn] 导出 SBOM 失败"; exit 1; }

# 对全部 runs/ 目录执行只读归档前核对（--verify-manifest + --audit-run）。
# 任一运行不通过即非零退出，不可作为最终可复现证据归档。
reproducibility-audit-all:
	@set -e; \
	for d in runs/*/; do \
	  d="$${d%/}"; \
	  echo "[audit] $$d"; \
	  $(PYTHON) experiment.py --verify-manifest "$$d" --verify-manifest-strict || exit 1; \
	  $(PYTHON) experiment.py --audit-run "$$d" --audit-strict || exit 1; \
	done; \
	echo "[audit] 全部运行目录归档核对通过"

# 从当前环境生成完整依赖锁（运行依赖 + 开发工具链 + 传递依赖）。头注释由
# 生成命令自带，保证重复执行结果稳定；pip/setuptools 属引导工具，不锁；
# 本项目自身的可编辑安装（smelt_isr）也不锁——它是仓库源码，不是依赖。
freeze:
	@printf '%s\n' \
		'# 完整环境锁文件（运行依赖 + 开发工具链 + 全部传递依赖），由 `make freeze` 生成。' \
		'#' \
		'# 用途：`requirements-ci.txt` 只 pin 直接依赖（numpy/scipy/torch/jsonschema），传递依赖' \
		'#（sympy、networkx、fsspec 等）随时间漂移后，同一 commit 的实验结果可能' \
		'# 因依赖行为差异而不可复现。本文件把「直接依赖 + 全部传递依赖 + 质量门' \
		'# 工具链（pytest/pytest-cov/ruff/mypy/pre-commit/pip-audit/jsonschema）」' \
		'# 逐包锁死，使任意机器上都能重建与产出结果、验证结果时逐位一致的 Python 环境。' \
		'#' \
		'# 重建环境（CPU wheel，与 CI 同源；Python 基线 3.12）：' \
		'#   python -m pip install -r requirements-lock.txt \' \
		'#     --extra-index-url https://download.pytorch.org/whl/cpu' \
		'#' \
		'# 重新生成（依赖升级后）：make freeze' \
		'# 注意：torch 的 `+cpu` 本地版本号要求带上面的 CPU wheel 源。' \
		> requirements-lock.txt
	@$(PYTHON) -m pip freeze --exclude-editable | grep -vE '^(pip|setuptools|wheel)==' >> requirements-lock.txt
	@echo "已更新 requirements-lock.txt"

docker-build:
	docker build -t $(DOCKER_IMAGE) .

docker-run:
	docker run --rm -it -v $(PWD):/workspace $(DOCKER_IMAGE)

docker-run-gpu:
	docker run --rm -it --gpus all --shm-size=8g -v $(PWD):/workspace $(DOCKER_IMAGE)
