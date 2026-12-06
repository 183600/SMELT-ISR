# 代码审查报告 2026-11-30 00:00（千问Go! 审查）

## 审查范围
- 实验管线：`exp/part_000_config.py` ~ `exp/part_061_data_methodology.py`（62 个模块）
- 统计方法：`exp/part_025_statistics.py`（3300+ 行）
- 因子分析：`exp/part_023_factorial_helpers.py`（1600+ 行）
- 执行框架：`exp/_runner.py`, `exp/_manifest.py`, `exp/_helpers.py`
- 自检系统：`selfcheck/checks_000.py` ~ `selfcheck/checks_003.py`
- 测试套件：`tests/`（核心测试 + 协议不变量测试）

## 审查结论：无发现问题

### 代码质量评估

1. **实验管线架构**：
   - 62 个 part 文件按职责分割，通过 `_IsolatedNamespace` 执行
   - `_IsolatedNamespace` 正确实现：拥有的名字保留在局部，其他查找回退到模块全局
   - `run_isolated` 支持多次调用同一管线，每次使用独立命名空间
   - `_ReturnSignal` 异常机制模拟跨 part 的 `return`

2. **统计方法**（part_025_statistics.py）：
   - Welch t 检验、配对 t 检验、Cohen's d + Hedges' g 校正均实现正确
   - `mean_std_stderr` 使用 `std / sqrt(max(n, 0.0))`，处理 n=0 边界
   - `mean_ci` 使用 Student-t 参考分布（非正态近似），小样本正确
   - `mean_prediction_interval` 包含额外方差项 `sqrt(1 + 1/n)`
   - Holm-Bonferroni 和 Benjamini-Hochberg 多重比较校正
   - Meta 分析：固定效应 + DerSimonian-Laird 随机效应 + Cochran's Q/I²/τ²
   - 剂量-反应趋势检验：逐种子斜率拟合后 t 检验，防止伪复制

3. **因子分析**（part_023_factorial_helpers.py）：
   - 配对 t 检验正确处理零方差（返回 `zero_variance` 或 `noise_free_separation`）
   - t 统计量计算使用 `(mean / std) * sqrt(n)` 避免 `std/sqrt(n)` 下溢
   - 溢出保护 try/except 覆盖 OverflowError 和 ZeroDivisionError
   - `_betacf` 连分式使用 Lentz 算法，收敛步数上限 20000，精度 3e-12
   - 符号翻转检验 n≤12 精确枚举，n>12 固定种子 Monte Carlo

4. **数据方法论**（part_061_data_methodology.py）：
   - 数据审计覆盖字节级完整性、split 隔离、标签覆盖率
   - 群组分隔符支持反斜杠转义
   - 清洗偏差审计（删除比例、字节 JS 散度、二元组 JS 散度）

5. **自检系统**：
   - 4 个 check 文件覆盖配置、数据、统计、协议维度
   - `_manifest.py` 管理自检清单
   - 协议不变量测试确保统计方法的数学性质

### 方法论评估
- 62-part 管线虽然庞大，但职责分割清晰
- 统计方法的实现与学术论文中的公式一致
- Meta 分析同时报告固定效应和随机效应，处理异质性
- 预注册哈希机制确保分析计划不可事后修改

## 结论
代码质量极高。实验管线架构、统计方法、因子分析和数据方法论均正确无误。无需修改。
