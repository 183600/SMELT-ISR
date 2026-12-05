# 数据处理科研方法改进报告

## 1. 当前方法学框架概述

### 1.1 数据管线核心特征

项目采用**字节级 tokenizer**，数据处理流程具备以下严格控制：

- **数据分割**：`--split-policy contiguous`（按文件顺序连续前缀切分） vs `chronological`（需时间清单证明）
- **分割边界**：train 前90% / val 5% / test 5%，连续、互不重叠、全程不随机
- **数据泄露防护**：先划分后处理，test 集训练期间尘封，`--evaluate-test` 唯一解封
- **数据清洗**：多维防泄露机制，包括群组隔离、去重、近重复删除、格式完整性清洗

### 1.2 已有数据审计机制

```
data_audit
├── distribution_shift*     # split 间 JS 偏移（字节/二元组/条件）
├── leakage_scan_coverage   # 跨 split 重复窗口扫描
├── label_coverage         # test 集未出现的标签占比
├── train_cleaning         # 删除偏差统计(JS 距离)
└── split_sha256           # 每 split 的 SHA-256 指纹
```

## 2. 数据处理方法学改进计划

### 2.1 统计稳健性提升（P0）

**问题**：现有数据审计仅提供单一切分点的结论，无法评估切分点的统计稳健性。

**改进建议**：

| 改进 | 实现路径 | 效果 |
|------|----------|------|
| **置换检验配对切分** | `--resplit-sensitivity-audit` + 多次 K 抖动切分 | 评估 `train↔val` JS 在不同切分点的分布 |
| **交叉验证式切分** | 5-fold 或 10-fold 切分 + 统计聚合 | 降低单点切分的随机性影响 |
| **Bootstrap 分割验证** | 对 split 边界进行置信区间估计 | 揭示分割位置的不确定性 |

**CLI 接口**：
```bash
# 交叉验证式数据分割
python experiment.py \
  --data corpus.txt \
  --split-policy cv --cv-folds 5 \
  --group-separator '\n\n' \
  --out runs/cv_split
```

### 2.2 数据指纹可追溯性（P0）

**问题**：数据指纹仅记录 SHA-256，缺乏结构化信息。

**改进建议**：

| 改进 | 实现路径 | 效果 |
|------|----------|------|
| **数据血缘图** | `--export-data-lineage` 输出 JSONL/GraphViz | 追踪 raw→split→clean→train→baseline→model 的全链路 |
| **分层指纹体系** | 分别记录：语料指纹 + 切分指纹 + 清洗指纹 + 有效训练集指纹 | 精准定位数据变异来源 |
| **指纹差异可视化** | 生成 diff 报告，标出具体位置/内容差异 | 快速定位数据修改范围 |

**CLI 接口**：
```bash
# 导出数据血缘图
python experiment.py \
  --data corpus.txt \
  --export-data-lineage data_lineage.jsonl \
  --export-data-lineage-dot data_lineage.dot

# 检查数据指纹一致性
python experiment.py \
  --data new_corpus.txt \
  --check-data-plan frozen_data_plan.json
```

### 2.3 子群体公平性审计（P1）

**问题**：`--subpopulation-shift-audit` 依赖领域清单，范围受限。

**改进建议**：

| 改进 | 实现路径 | 效果 |
|------|----------|------|
| **自监督子群体检测** | 按 n-gram / 字符 n-gram 聚类自动发现子群体 | 不依赖外部标签，发现隐藏的子群体 |
| **子群体偏移报告** | 对每个自动发现的子群体，计算跨 split 偏移 | 揭示子群体在不同 split 的分布差异 |
| **子群体加权采样** | 根据子群体代表性调整样本权重 | 缓解子群体不平衡问题 |

**CLI 接口**：
```bash
# 自监督子群体发现与审计
python experiment.py \
  --data corpus.txt \
  --subpopulation-auto-detect \
  --subpopulation-cluster-features ngram \
  --out runs/auto_subpop_audit
```

### 2.4 语料结构化元数据（P1）

**问题**：纯文本语料缺乏结构化信息，难以进行语义层面的分析。

**改进建议**：

| 改进 | 实现路径 | 效果 |
|------|----------|------|
| **文档级元数据抽取** | 从 HTML/XML/JSON 等结构化格式中提取文档边界 | 准确的文档级清洗与分析 |
| **层级群组结构** | 支持 `doc→paragraph→sentence` 的层级清洗 | 符合自然语言处理的典型数据结构 |
| **来源/领域指纹** | 自动从文件名/路径/URL 提取 source/domain | 便于跨数据集比较与复现 |

**CLI 接口**：
```bash
# 从结构化数据构建分层群组
python experiment.py \
  --data structured_corpus.jsonl \
  --group-separator '{"type": "doc"}' \
  --group-hierarchy doc,paragraph,sentence \
  --out runs/hierarchical_data
```

## 3. 数据方法论CLI接线规范

基于 `part_061_data_methodology.py` 已实现的框架，建议补充以下CLI参数：

### 3.1 切分方法学控制

| CLI参数 | 说明 |
|---------|------|
| `--cv-folds K` | K-fold 交叉验证式切分（默认 5） |
| `--resplit-sensitivity-runs N` | 重新切分敏感性分析的次数（默认 12） |
| `--split-boundary-bootstrap N` | 分割边界 bootstrap 验证次数 |

### 3.2 数据指纹增强

| CLI参数 | 说明 |
|---------|------|
| `--data-lineage-format jsonl|dot|mermaid` | 数据血缘输出格式 |
| `--data-lineage-include-content-hash` | 是否包含内容指纹（大文件慎用） |
| `--verify-data-lineage FILE` | 验证数据血缘一致性 |

## 4. 预注册数据块补充

建议在 `data.methodology_extensions` 中添加：

```json
{
  "data": {
    "methodology_extensions": {
      "data_methodology_audit": true,
      "shift_null_permutations": 64,
      "train_drift_blocks": 8,
      "group_length_diagnostics": true,
      "resplit_sensitivity_audit": true,
      "resplit_count": 12,
      "subpopulation_auto_detect": true,
      "cv_folds": 5,
      "data_lineage_format": "jsonl"
    }
  }
}
```

## 5. 测试用例指南

### 5.1 切分稳健性测试

测试文件：`tests/_core_splittingTests.py`

```python
def test_cv_split_consistency():
    """K-fold 切分应生成一致的 train/val/test 模式"""

def test_resplit_boundary_stability():
    """多次抖动切分的 JS 应落在零分布内"""

def test_hierarchical_group_boundary():
    """层级群组结构下的切分边界不应跨群组"""
```

### 5.2 数据指纹测试

测试文件：`tests/_core_dataLineageTests.py`

```python
def test_data_lineage_provenance():
    """数据血缘图应完整记录 source→split→clean→train→baseline→model"""

def test_data_fingerprint_consistency():
    """相同输入应生成相同的分层指纹"""

def test_data_lineage_verification():
    """verify_data_lineage 应检测到指纹差异"""
```

## 6. 实施优先级

| 优先级 | 项目 | 预计工时 |
|--------|------|----------|
| 高 | 置换检验配对切分 | 2 天 |
| 高 | 数据血缘图系统 | 1.5 天 |
| 中 | 自监督子群体检测 | 3 天 |
| 中 | 分层指纹体系 | 1 天 |
| 低 | 文档级元数据抽取 | 2 天 |

## 7. 与现有框架的兼容性

本建议的改进完全遵循项目现有的科研方法框架：

1. **只读优先**：所有数据审计均为只读，不修改原始语料
2. **预注册冻结**：数据处理方法论亦应在预注册中声明
3. **受控变量**：数据分割/清洗方法必须在比对前固定
4. **统计可靠**：多切分点/多指纹的统计汇总，供显著性检验

---

*本报告遵循 README*.md 不得修改的约定，仅提供方法学改进方案，实际实施需基于项目现有测试框架落地。*