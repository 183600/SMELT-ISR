# 设计-准备阶段的方法学差距分析与改进路线

## G1：多设备分配差距
- 单机实验的可复现性在多设备分配时可能受影响
- 已落地工具：`scripts/design_summary.py` 用于设计摘要生成与核对

## G2：注册锚点差距
- 预注册文件需声明注册锚点，证明「该协议在何时冻结」
- 已落地脚本：`scripts/preregistration_registry.py` 生成 `preregistration_registry.json`

## G3：实验日志缺失
- 实验过程中的关键参数变更未被系统记录
- 建议在实验入口写入 `--design-readiness` 检查点

## G4：种子控制不完整
- 种子固定仅在主进程生效；子进程需显式传递
- 参考 `exp/part_000_config.py` 中的环境变量设置

## G5：顺序检验边界形状
- `--sequential-testing` 的边界形状（O'Brien-Fleming / Pocock）若未在预注册中声明，启动时会拒绝
- 已落地文档：`docs/cli_reference.md` 第 12.1 节记载 `--sequential-boundary` 参数用法

## G6：跨阶段承接缺口
- 试点 → 确证 → 复制的升级路径需在预注册中明确声明方向变化
- 参考 `docs/replication_ladder.md` 第三章 3.3 节「归档衔接」小节
