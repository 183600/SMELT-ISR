# 复现性文档

## 概述

本项目从工程规范角度实现了完整的复现性保障体系，分为三个层级：

1. **Recipe 复现（架构+协议）**：论文正文/附录 A 明确披露的量完全对齐
2. **Budget 复现（预算匹配）**：FLOPs/总参数/KV cache/S 四者在容差内匹配
3. **Numerical 复现（逐位复现）**：同一环境同一代码同一数据下逐位相同

## 随机种子控制

`exp/part_001_paper.py` 中的 `set_seed()` 函数固定所有随机源：

- Python `random`
- NumPy `np.random` (legacy RandomState)
- PyTorch CPU/CUDA/XPU/MPS
- `PYTHONHASHSEED` 环境变量（影响子进程）
- `torch.use_deterministic_algorithms(True)`
- `cudnn.deterministic = True`, `cudnn.benchmark = False`
- `torch.set_float32_matmul_precision("highest")` (关闭 TF32)

数据采样使用显式 `torch.Generator`，状态随检查点存档恢复。

## 环境快照

`exp/part_037_environment_probe.py`、`exp/part_038_environment_snapshot.py` 记录：

- Git commit、工作区脏状态
- 源码树指纹（experiment.py + exp/ + selfcheck/ 所有 .py 文件 SHA-256）
- 入口脚本 SHA-256
- 已安装发行包清单（importlib.metadata，PEP 503 规范化去重）
- CUDA 驱动/运行时/cuDNN 版本、GPU 型号
- Python 版本、平台、架构
- 环境指纹 SHA-256 (`environment_id`)

## 数据审计

`exp/part_008_data_audit.py`、`exp/part_010_data_gates.py` 实现：

- 数据整体 SHA-256
- 逐 split 内容指纹
- 时序隔离记录（边界、顺序、重叠）
- 分布偏移检测：字节 JS、bigram JS、条件 JS
- 数据泄露检测
- 测试集标签完整性
- 评估重复检测

## 预注册机制

`exp/part_034_preregistration_schema.py`、`exp/part_035_preregistration_record.py`：

- Schema 校验：必需字段、取值域、未知字段拒绝
- 冻结 commit：要求运行时代码从冻结提交到 HEAD 逐字节未变
- 功效分析：预期种子间波动、最小效应、目标功效、家族规模
- 停止规则：最大运行数、中期观察点
- 排除标准：预声明排除规则
- 等价界：训练前声明，不得大于 min_effect

## 复现包导出

`exp/part_051_repro_package.py` 的 `export_reproducibility_package()`：

归档包含：
- `runs/<run_name>/`：config.json、metrics.jsonl、environment.json、comparison_analysis.json、routing*.json、summary.json
- `source_tree_fingerprint.json`：代码指纹
- `source_tree.tar`：git archive HEAD（git 不可用或仓库不完整时不纳入；`package_meta.json` 的 `git_archive_included=false` / `source_tree_tar_sha256=null` 会如实标注，可用 `--print-source-fingerprint` 对照 `source_tree_fingerprint.json`）
- `installed_packages.json`：已安装发行包清单
- `package_meta.json`：导出元数据
- `reproduce_analysis.py`：复核命令样本

## 论文复现保真度报告

`paper_fidelity_report()` 输出：

- `architecture_faithful`：架构对齐论文附录 A 公开披露项
- `protocol_faithful`：训练协议对齐 3.1 节
- `is_full_reproduction`：recipe 完全复现
- `budget_audit`：FLOPs/参数/KV/S 实测偏差
- `numerical_reproduction`：recipe + budget 均在容差内
- `undisclosed`：论文未披露项清单（lr、warmup、weight decay 等）

## 使用建议

### 正式复现实验

```bash
# 1. 固定环境
PYTHONHASHSEED=42 python experiment.py \
  --seed 42 \
  --require-pythonhashseed \
  --paper-cell 200M:95 \
  --paper-protocol \
  --paper-arch smelt \
  --out runs/repro_200M_95_smelt \
  --data data.bin \
  --steps 196075 \
  --batch-size 256 \
  --seq-len 4096 \
  --group-separator "<|endoftext|>" \
  --document-masks \
  --torch-threads 32
```

### 复现性核对

```bash
# 环境核对
python experiment.py --check-environment runs/repro_200M_95_smelt --check-environment-strict

# 代码版本核对
python experiment.py --check-source runs/repro_200M_95_smelt

# 复现对比（同种子逐位复现）
python experiment.py --compare runs/repro_200M_95_smelt runs/repro_200M_95_smelt_seed2 --compare-report analysis/comparison.json

# 导出复现包
python experiment.py --export-repro-package runs/repro_200M_95_smelt --repro-package-out reproducibility_package
```

`--repro-package-out` 是输出目录（归档文件名固定为 `reproducibility_package.zip` 或 `reproducibility_package.tar.gz`），不是 zip 文件路径。

## 容差阈值

| 指标 | 容差 | 说明 |
|------|------|------|
| 总参数 | ±1% | 相对论文附录 A |
| 激活参数 | ±5% | 相对论文附录 A |
| FLOPs ratio | ±4% | 相对 base 同规模 |
| KV ratio | ±4% | 相对 base 同规模 |
| 稀疏度 S | ±2pp | 绝对百分点 |

> **注意**：论文附录 A 参数化来自未公开 Transformer family，本实现（SwiGLU 专家、RMSNorm、学习式位置编码）只能保证公开披露量的结构一致，不能保证逐位相同的参数/FLOPs。budget_audit 如实报告偏差，不据此伪装成数值复现。
