# 实验设计

模块导览、函数签名与三级复现口径。

## 三级复现

1. **Recipe reproduction** — 按照论文描述重现实验流程，确保基本方法正确。
2. **Budget-equivalent reproduction** — 在相等计算量条件下对比不同路由方案（`--budget-match`）。
3. **Numerical reproduction** — 相同种子、同一环境下的逐位数复现（`--self-test` 验证）。

## 关键模块

- `exp/part_*.py` — 机械拆分的实验部分，通过 `exp/__init__.py` 的 `exec()` 组合而成
- `experiment.py` — CLI 入口，参数解析与实验运行
- `part_000_config.py` — 全局配置与模式定义
- `part_018_routing.py` — 延迟合并路由机制的核心实现

## 相关文档

- [实验协议](../experiment_protocol.md) — 冻结 → 预注册 → 运行 → 解盲 → 归档 的完整确证 workflow
- [配置默认值](../config_defaults.md) — 常用 `Config` 字段默认值与修改策略
- [设计决策树](../experiment_decision_tree.md) — 选哪种实验设计的决策树
- [论文复现口径](../paper_reproduction.md) — arXiv:2609.01343v1 网格单元预设、推导规则与复现边界
