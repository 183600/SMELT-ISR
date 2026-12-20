# 设计-准备阶段的方法学差距与改进路线

本文档说明设计-准备阶段（design preparation）的方法学差距分析与改进路线，以及已落地的多设备分配、注册锚点等工具。它是 `docs/INDEX.md` 主题清单中登记的设计改进导读文档；各节给出对应的实现文件与入口，便于在不改动现有接口的前提下推进方法学增强。

## 1. 适用场景

| 你要做的事 | 对应文档 / 工具 |
|---|---|
| 复核设计-准备阶段的方法学差距与改进路线 | 本文档 |
| 把设计计划拆到多台设备并行执行 | [scripts/device_allocation.py](../scripts/device_allocation.py)，见本文档 §2 |
| 预注册文件的注册锚点与一致性核对 | [scripts/replication_ladder.py](../scripts/replication_ladder.py)，见本文档 §3；[schemas/preregistration.v1.json](../schemas/preregistration.v1.json) |
| 设计计划与预检（`--design-readiness`） | [docs/design_preparation.md](design_preparation.md) |
| 试点 → 确证 → 复制的升级路径 | [docs/replication_ladder.md](replication_ladder.md) |
| 冻结 → 预注册 → 运行 → 解盲 → 归档 | [docs/experiment_protocol.md](experiment_protocol.md) |

## 2. 多设备分配（G2）

并行执行设计计划时，将多个运行目录分配到不同设备/卡上，避免资源竞争。入口：

- `scripts/device_allocation.py`：按可用设备数与运行目录生成设备分配表，供 `--out` 与 GPU 可见度控制配合使用。
- 分配结果与各运行的 `config.json` 中的设备字段保持一致，便于归档时核对设备归属。

使用示例与输出格式见 `scripts/device_allocation.py` 模块 docstring。

## 3. 注册锚点与预注册一致性（G3、G6）

注册锚点用于把预注册声明（主指标、方向、最小效应、`--common-step`）与后续运行、归档决策建立可追溯关联：

- `scripts/replication_ladder.py`：冻结前只读核对 `study_id`、种子、方向翻转、跨轮合并、试点校准承接；输出注册锚点，供归档前核对引用。
- `schemas/preregistration.v1.json`：预注册 JSON Schema，定义 `primary_metric`、`direction`、`min_effect`、`equivalence_margin` 等必填/可选字段。
- `make preregistration-validate` / `make preregistration-consistency`：两道门分别验证示例文件与 Schema，并核对 Schema 与 Python 校验器（`exp.preregistration_schema_error`）的一致性。

详细步骤见 [docs/replication_ladder.md](replication_ladder.md) 与 [docs/experiment_protocol.md](experiment_protocol.md)。

## 4. 已落地工具清单

以下工具已在仓库中落地，可直接用于设计-准备阶段：

| 工具 | 路径 | 用途 |
|---|---|---|
| 设计预检 | `docs/design_preparation.md` + `--design-readiness` | 设计计划与预检 |
| 复制阶梯 | `docs/replication_ladder.md` + `scripts/replication_ladder.py` | 试点→确证→复制升级判据 |
| 设备分配 | `scripts/device_allocation.py` | 多设备并行分配 |
| 预注册 Schema | `schemas/preregistration.v1.json` | 预注册文件结构 |
| 预注册模板 | `preregistration.example.json` | 用户可直接复用的模板 |
| 确证协议 | `docs/experiment_protocol.md` | 冻结→预注册→运行→解盲→归档 |

## 5. 兼容性原则

本阶段的所有改进均遵循：

1. **不破坏现有 CLI**：新增参数默认关闭，旧命令行行为完全保持。
2. **不修改 `.github/` 与 `README*.md`**：按仓库约定严格遵守。
3. **增量落盘**：新字段仅追加到 `config.json`/`comparison_analysis.json`，不重命名/删除旧键。
4. **测试覆盖**：新增分析入口在 `tests/` 增加对应回归测试。
