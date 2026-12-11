# 从可复现性与工程规范角度的持续改进建议

基于项目已有的完整方法论框架（预注册、功效分析、全因子消融、机制对照），本文档提出**可落地的工程规范改进**，帮助提升实验可复现性与科研工程化水平。

## 相关文档

- [实验确证协议](experiment_protocol.md)
- [实验设计与准备](design_preparation.md)
- [方法学审计记录](methodology_audit.md)
- [结果分析改进建议](result_analysis_improvements.md)

---

## 1. 配置版本化：明确配置 schema 变更的向后兼容性

### 问题

`config.json` 中的必填字段默认由代码派生，schema 变更时旧运行目录缺失字段，复核难以判断是配置问题还是旧运行。

### 建议

1. **为 `config.json` 添加 `schema_version` 字段**
   ```json
   {
     "schema_version": "smelt-isr/config/v1.3",
     ...
   }
   ```

2. **为每次 schema 变更更新版本号**（不兼容 → 主版本，兼容添加字段 → 次版本）

3. **`--compare` 与 `--audit-run` 核对 `schema_version`**：
   - 不同主版本的运行只能作为探索性分析，不能作为确证对比的主证据
   - 报告中给出 `[config-version-mismatch]` 警告

### 实现位置

- `exp/part_000_config.py`：在 `Config` 类的 `__post_init__` 中生成 `schema_version`
- `exp/part_033_preregistration_core.py`：核对 `config_schema_version`（可选）
- JSON Schema：更新 `config_schema_version` 定义

---

## 2. 数据清单的完整可追溯性：从事前准备到事后归档

### 问题

数据清单散落在 `data_sha256`、`split_sha256`、`group_separator` 等多个位置，缺少统一的「数据来源 → 数据处理 → 数据指纹」链。

### 建议

1. **事前准备数据清单**（`--write-data-manifest` 前）：
   ```bash
   python experiment.py --write-data-manifest corpus.txt \
     --out data/data_manifest.json \
     --group-separator '\n\n'
   ```

2. **数据清单 schema 增强**：
   - 增加 `source_description`：数据来源说明（维基百科？自行采集？）
   - 增加 `collection_date`：数据收集时间范围
   - 增加 `license_verification`：数据许可证核查状态

3. **正式运行时核对**（`--data-manifest`）：
   - 核对语料 SHA-256、split 边界、group 分隔符
   - 若清单不存在，要求用户先生成

4. **归档时包含**：
   - `data_manifest.json`（SHA-256 指纹）
   - `data_sha256`、`effective_train_sha256`、`split_sha256`
   - 数据清单生成命令的完整记录

### 实现位置

- `exp/part_005_data_manifest.py`：完善 `write_data_manifest()`，输出 `source_description` 等可选字段
- `schemas/data_manifest_schema.json`：增强 schema
- `experiment_protocol.md`：加入「数据清单准备」步骤

---

## 3. 环境确定性：完整硬件指纹与浮点可复现性声明

### 问题

`environment_id` 覆盖软件栈，但不包括 CPU 微码、BIOS、GPU 固件、集群负载等硬件因素。相同软件环境下，微小浮点差异仍可能导致结果不复现。

### 建议

1. **增强硬件指纹**（可选但推荐）：
   - `cpu_microcode`：CPU 微码版本
   - `bios_version`：BIOS/UEFI 版本
   - `gpu_firmware`：GPU 固件版本
   - `cuda_drivers`：CUDA 驱动版本（与 `nvidia-smi` 输出一致）

2. **浮点复现性声明**：
   在 `environment.json` 增加：
   ```json
   {
     "floating_point_reproducibility": {
       "cuBLAS_deterministic": true,
       "TF32_enabled": false,
       "deterministic_algorithms": true,
       "reproducibility_note": "相同硬件 + 相同软件 + 同一数据 + 同一种子 ≈ 逐位相同"
     }
   }
   ```

3. **双跑校验自动化**：
   - `--reproducibility-check`：训练前双跑，要求两次 `best.pt` SHA-256 完全一致
   - 若不一致，要求提供 `[hw-limitation]` 声明，说明是硬件因素

### 实现位置

- `exp/part_038_environment_snapshot.py`：增加可选硬件指纹采集
- `exp/part_036_checks.py`：实现 `--reproducibility-check`
- `docs/environment_determinism.md`：补充硬件因素说明

---

## 4. 依赖版本锁定：从 CI 到生产的完整锁文件体系

### 问题

`requirements-ci.txt` 用于 CI，`pyproject.toml` 只是 `>=` 指定，生产环境复现依赖版本不确定。

### 建议

1. **生成完整锁文件**：
   ```bash
   # 生成完整锁定文件
   pip freeze > requirements-lock.txt
   ```

2. **Dockerfile 使用锁定版本**：
   ```dockerfile
   FROM python:3.10-slim
   COPY requirements-lock.txt .
   RUN pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
   ```

3. **CI 检查依赖一致性**：
   - 新增 GitHub Action：检查 `requirements-ci.txt` 与 `requirements-lock.txt` 的一致性
   - 变更依赖时，双方都要更新

4. **锁文件组织**：
   ```
   requirements/
   ├── ci.txt        # CI 使用的 CPU-only 依赖（锁定版本）
   ├── lock.txt      # 生产环境完整锁定（含 CUDA 依赖）
   └── dev.txt       # 开发依赖
   ```

### 实现位置

- 项目根目录创建 `requirements/` 目录
- CI 工作流更新为检查锁文件一致性
- `Dockerfile` 更新

---

## 5. 结构化日志与运行追踪：便于调试与复盘

### 问题

训练日志只通过 stdout 输出，调试时困难，缺少结构化追踪。

### 建议

1. **JSON Lines 格式日志**：
   ```json
   {"step": 100, "event": "train_step", "loss": 2.34, "lr": 0.001, "grad_norm": 1.23}
   {"step": 500, "event": "validation", "val_loss": 2.15, "val_ppl": 8.58}
   ```

2. **异常跟踪**：
   - 异常情况下，额外写出 `traceback.json`
   - 包含：异常类型、消息、触发时的关键状态（step、loss、grad_norm 等）

3. **日志归档**：
   - 训练结束，`<out>/run.log` 作为归档文件
   - `--audit-run` 时核对日志存在性

### 实现位置

- `exp/mainflow/part_000.py`：集成结构化日志
- `exp/part_048_training_sweep.py`：写入 `traceback.json`

---

## 6. 复现性增强：双跑校验与环境变更检测

### 建议

1. **双跑复现性检查**（`--reproducibility-check`）：
   - 同配置、同数据、同种子，要求两次运行 `best.pt` SHA-256 完全一致
   - 结果写入 `config.json` 的 `reproducibility_check.paired_run_sha256_match`
   - 若不匹配，分析报告给出 `[reproducibility_warning]`

2. **环境变更检测**：
   - `--resume` 时，如果检测到环境/配置变化，给出 `[reproducibility_warning]`
   - `--compare` 时核对 `reproducibility_check` 字段，若标记为 `false` 的运行，给出警告

3. **窗口哈希检测**：
   - `--data` 加载时，对数据集做窗口级哈希
   - 发现数据集内部窗口重复，给出 `[data-audit]` 警告

### 实现位置

- `exp/part_036_checks.py`：实现复现性检查
- `exp/part_008_data_audit.py`：窗口哈希检测

---

## 7. 连续集成：从 CI 到本地开发的质量门体系

### 当前状况（从 INDEX.md）

> CI（`.github/workflows/tests.yml`）只跑 `pytest tests/`，lint/typecheck/覆盖率门不在 CI 中。

### 改进建议

1. **CI 集成 lint/typecheck**（需获得维护者同意）：
   ```yaml
   lint:
     runs-on: ubuntu-latest
     steps:
       - uses: actions/checkout@v4
       - uses: actions/setup-python@v5
         with:
           python-version: "3.12"
       - name: Install dependencies
         run: pip install -e ".[dev]"
       - name: Run ruff
         run: ruff check .
       - name: Run mypy
         run: mypy .
   ```

2. **PR 触发 CI**：
   - 当前只在 `push: main` 触发，缺少 PR 检查
   - 建议添加 `pull_request` 触发

3. **覆盖率要求**：
   - CI 只运行 `pytest`，不检查覆盖率
   - 建议添加覆盖率门：`pytest --cov --cov-fail-under=80`

### 注意事项

- CI 配置的改动须由维护者单独评审（从 INDEX.md 可知）
- 本地开发应始终运行：`pre-commit run --all-files`、`make check`

---

## 8. 文档-代码同步：脚注版说明与变更日志

### 建议

1. **脚注文档**：
   - `docs/footnotes.md`：解释「算力申请材料」、「实验冻结」、「结果归档」的关联
   - 在 README 中引用脚注号

2. **变更日志**（`CHANGELOG.md`）：
   - 按日期记录每次重要改动
   - 区分「方法论改进」与「代码修复」与「文档更新」

3. **代码注释**：
   - 关键算法、公式、假设添加中文注释
   - 复杂配置项的语义说明

### 实现位置

- 项目根目录创建 `CHANGELOG.md`
- 新增脚注文档

---

## 9. 伪重复与数据洞察：防止意外重复

### 建议

1. **窗口哈希检测**：
   - `--data` 加载时，对数据集做滑动窗口的 rolling hash 检查
   - 发现窗口哈希碰撞，给出 `[data-audit]` 警告
   - 写入 `data_audit.window_hash_collision` 记录

2. **数据指纹完整性**：
   - 数据清单中记录每个 split 的有效窗口数
   - 训练前核对：`total_windows` 是否与实际一致

3. **跨 split 重复检测**：
   - 已有 `--deduplicate-train-groups`、`--drop-train-shared-chunks`
   - 建议在文档中强调：**检查前先做好数据清单，避免意外泄露**

---

## 10. 最佳实践总结：从设计到归档的完整流程

### 推荐的确证实验流程

```bash
# 1. 试点校准（如果有已有运行）
python experiment.py \
  --data corpus.txt --out runs/pilot \
  --seeds 42 43 44 --suite-modes smelt local_base A B \
  --steps 2000 --design-pilot-runs runs/pilot

# 2. 生成数据清单
python experiment.py \
  --data corpus.txt \
  --write-data-manifest data/data_manifest.json \
  --group-separator '\n\n'

# 3. 写入预注册文件（preregistration.json）
#    声明：study_id、frozen_commit、min_effect、equivalence_margin、power 等

# 4. 设计预检
python experiment.py \
  --data corpus.txt --out runs/confirm-design \
  --preregistration preregistration.json \
  --seeds 42 43 44 45 46 47 48 \
  --suite-modes smelt local_base local_base_k2 A B B_early \
  --run-order counterbalanced --run-order-seed 20261022 \
  --plan-design

# 5. 冻结代码
export EXPERIMENT_FREEZE=true
git add .
git commit -m "Freeze for study: smelt-isr-confirm-001"

# 6. 正式运行
python experiment.py \
  --data corpus.txt --out runs/rq1 \
  --preregistration preregistration.json \
  --suite-ablation --ablation-modes A B --ablation-mechanism-controls \
  --common-step 2000 --budget-match smelt \
  --primary-metric val_loss --hypothesis "延迟合并改善验证损失" \
  --hypothesis-direction decrease --hypothesis-min-effect 0.01 \
  --rq RQ1

# 7. 全局对比分析
python experiment.py \
  --compare runs/rq1/* --compare-baseline smelt \
  --compare-metric val_loss_at_common_step \
  --compare-report runs/rq1/comparison_analysis.json \
  --compare-preregistration preregistration.json

# 8. 双跑复现性检查
python experiment.py \
  --data corpus.txt --mode B --out runs/repro_check \
  --seed 42 --steps 2000 --reproducibility-check

# 9. 写入归档清单
python experiment.py --write-manifest runs/rq1
python experiment.py --verify-manifest runs/rq1 --verify-manifest-strict

# 10. 可复现性审计
python experiment.py --audit-run runs/rq1 --audit-strict \
  --audit-source archive/src \
  --audit-data archive/corpus.txt \
  --audit-preregistration archive/preregistration.json
```

---

## 11. 常见问题与排查指南

### 问题 1：相同种子运行结果不一致

**可能原因**：
- 环境变更（CUDA/torch 版本、驱动、GPU 固件）
- 数据集被意外修改
- `PYTHONHASHSEED` 未固定
- 使用了非确定性算子

**排查步骤**：
1. `--check-environment` 检查环境一致性
2. `--audit-run` 检查数据指纹
3. `--self-test` 双跑校验
4. 查看 `environment.json` 中的 `determinism` 字段

### 问题 2：复现性检查失败

**可能原因**：
- 硬件差异（微码、BIOS、GPU 固件）
- 软件版本差异
- 随机数生成器状态未正确存档

**解决建议**：
- 在 `config.json` 的 `reproducibility_check.paired_run_sha256_match` 字段说明原因
- 对于硬件差异，建议使用 `[hw-limitation]` 声明

### 问题 3：设计功效不足

**可能原因**：
- 声明的 `expected_seed_sd_relative` 偏小
- 实际种子间波动大于预期
- 未考虑消融交互的方差放大

**解决建议**：
- 查看 `design_plan.json` 中的 `power_sensitivity` 表
- 按保守口径增加种子数或放宽等价界
- 必要时写 `underpowered_acknowledged` 与 `justification`

---

## 参考资料

- Python 环境确定性指南：https://pytorch.org/docs/stable/notes/randomness.html
- 实验复现最佳实践：https://reproducibility.stanford.edu/
- 科研软件工程：https://www.nature.com/articles/s41528-021-00194-3