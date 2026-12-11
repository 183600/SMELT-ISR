# 架构文档

## 概述

SMELT-ISR 是研究 SMELT（middle 层循环两次的稀疏 MoE Transformer）路由
机制的实验框架，围绕「延迟合并」提出 `A`/`B` 两个方案，并配套等计算量、
等合并时机的机制对照。本文描述代码的组织方式与模块边界。

## 代码组织：exec 组合与手写代码边界

本仓库的核心实现被机械拆分为若干 `part_*.py` 文件，**导入期由
`exp/__init__.py` 按 `exp/_manifest.py` 的清单依次 `exec` 进同一个
模块命名空间**。名字跨文件解析是这套布局的既有契约，因此：

- **不要**往 `exp/part_*.py`、`exp/mainflow/`、`exp/analysisflow/`、
  `selfcheck/checks_*.py` 里追加新代码——这些文件不参与 ruff/mypy
  静态检查，语法与行为由运行时门（`py_compile` + 全量 unittest +
  `--self-test`）兜底；
- 新代码写到拆分文件之外：共享助手进 `exp/_helpers.py`，结果分析
  扩展进 `exp/analysis/`，测试进 `tests/`；
- `exp/_manifest.py` 与 `selfcheck/_manifest.py` 是拆分器生成的清单，
  头部标注 "do not edit by hand"，唯一例外是 `ALIASED_PARTS`
  （需要解析到组合命名空间的 part 列表，须与各 part 的相对导入同步）。

| 位置 | 角色 | 静态检查 |
|------|------|----------|
| `experiment.py` | 兼容入口；把模块属性透传给 `exp` 命名空间，分发 `--self-test` 与主入口 | ruff + mypy |
| `exp/__init__.py` | 按 `_manifest.CORE_PARTS` 顺序 exec 组合全部核心 part | ruff + mypy |
| `exp/_manifest.py` | 拆分器生成的清单（核心 part / 别名 / 入口流） | 生成文件，豁免 |
| `exp/_runner.py` | `run_isolated`：在受控命名空间里执行入口流（训练/分析/自测共用） | ruff + mypy |
| `exp/part_000`–`part_073` | 核心实现（配置 → 模型 → 数据 → 训练 → 对比统计） | 运行时门 |
| `exp/mainflow/part_000`–`001` | 训练入口流（每次调用在隔离命名空间执行） | 运行时门 |
| `exp/analysisflow/part_000` | `--compare` 对比分析入口流 | 运行时门 |
| `exp/_helpers.py` | 跨 part 复用的纯函数助手（统计口径、JSON 序列化、指纹、CLI 互斥） | ruff + mypy |
| `exp/analysis/` | 独立可导入的结果分析扩展包（见 [API 参考](../api/index.md)） | ruff + mypy |
| `selfcheck/` | `--self-test` 的结构自测 part（同一种子双跑逐位复现检查） | 运行时门 |
| `tests/` | unittest/pytest 全量回归套件 | ruff（豁免子集） |

## 核心模块

### 配置系统 (`exp/part_000_config.py`)

- `Config` dataclass：统一的实验配置，包含模型结构、训练协议、复现参数
- 内置验证逻辑：参数合法性、模式兼容性、预算匹配
- 成本模型：`mode_cost_profile()` 计算每 token 的 FLOPs、专家分配、KV cache
- 论文复现预设：`paper_preset()` 从论文附录 A 反解可运行配置

### 模型实现 (`exp/part_002_layers.py`, `exp/part_003_model.py`, `exp/part_004_model_data.py`)

- `RMSNorm`：归一化层
- `CausalSelfAttention`：因果自注意力，支持 GQA
- `SparseMoE`：稀疏专家层，支持 top-k 路由
- `LanguageModel`：完整模型，支持多种 mode（见下表）

### 训练流程 (`exp/mainflow/part_000.py`, `exp/mainflow/part_001.py`)

- 确定性训练循环：固定随机种子、确定性算法、RNG 状态存档
- 混合精度训练：AMP + GradScaler
- 检查点机制：last.pt、best.pt、分支点检查点
- 早停与模型选择：基于验证集指标
- 评估管线：perplexity、准确率、AUC、bootstrap 置信区间

### 数据管线 (`exp/part_006_dataset.py`, `exp/part_007_data_pipeline.py`)

- `ByteDataset`：字节级数据集，支持打包、segment attention mask
- 数据清洗（`part_009`）：去重、近重复剔除、退化段与损坏字节清洗
- 数据审计（`part_008`）与泄露/清洗硬门（`part_010`）：分布偏移、
  跨 split 重复、标签完整性、时序隔离

## 实验模式

| Mode | 说明 |
|------|------|
| `base` | 无循环 MoE 基线 |
| `smelt` | 论文方法：middle 循环两次，循环区域残差 1/r |
| `local_base` | 立即合并 + 第二轮宽度 min(E, k1*k2)（A 的等专家计算量对照） |
| `local_base_k2` | 立即合并 + 第二轮宽度仍为 k2（只改合并时机的机制对照） |
| `A` | 局部延迟合并 |
| `B` | 全局延迟合并（含 Attention 在内的整个中间块保持分支独立） |
| `B_early` | B 的等计算量合并位置对照（第一轮结束后提前合并） |
| `dense` | 纯稠密 Transformer 基线（无 MoE、无循环） |

## 复现性保障

详见 [复现性文档](../reproducibility/index.md)。
