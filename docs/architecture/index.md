# 架构文档

## 概述

SMELT-ISR 是一个用于研究 SMELT (Sparse Mixture of Experts with Layered Topology) 稀疏 MoE Transformer 架构的实验框架。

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
- `LanguageModel`：完整模型，支持多种 mode (base, smelt, A, B, local_base 等)

### 训练流程 (`exp/mainflow/part_000.py`, `exp/mainflow/part_001.py`)

- 确定性训练循环：固定随机种子、确定性算法、RNG 状态存档
- 混合精度训练：AMP + GradScaler
- 检查点机制：last.pt、best.pt、分支点检查点
- 早停与模型选择：基于验证集指标
- 评估管线：perplexity、准确率、AUC、bootstrap 置信区间

### 数据管线 (`exp/part_006_dataset.py`, `exp/part_007_data_pipeline.py`)

- `ByteDataset`：字节级数据集，支持打包、segment attention mask
- 数据清洗：去重、近似去重、退化检测
- 数据审计：分布偏移检测、泄露检测、标签完整性、时序隔离

## 实验模式

| Mode | 说明 |
|------|------|
| `base` | 无循环 MoE 基线 |
| `smelt` | 论文方法：middle 循环两次，循环区域残差 1/r |
| `local_base` | 立即合并 + 第二轮宽度 min(E, k1*k2) |
| `A` | 局部延迟合并 |
| `B` | 全局延迟合并 |
| `B_early` | B 的等计算量机制对照 |
| `dense` | 纯稠密 Transformer 基线 |

## 复现性保障

详见 [复现性文档](../reproducibility/index.md)