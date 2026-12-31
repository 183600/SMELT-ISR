# 配置默认值参考手册

本文档列出 `Config` 数据类的字段及其默认值（完整字段以
`exp/part_000_config.py` 与 `python experiment.py --help` 为准），
说明变更的后果，便于实验可解释性与可复现性。

> **两套默认值，别混用**：`Config` 数据类默认值（直接构造
> `Config(...)` 时生效）与**命令行默认值**（`experiment.py` 的 argparse
> 默认值）不是同一套。两处不一致的字段已在下表标出；确证实验请以
> **命令行实际生效值**为准（`config.json` 会落盘最终生效值）。
> `docs/cli_reference.md` 记录的是命令行默认值，并由
> `tests/_core_CliDocsTests.py` 逐项核对二者不漂移。

## 声明建议（非代码强制必填）

以下字段在正式实验中建议在预注册中显式声明，以保证可复现性；代码层面均有默认值，未显式声明时会回退到默认值。

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `mode` | `str` | `"B"` | 运行架构模式；未声明时回退 `B`，正式实验应在预注册中固定。可选值不含 `ngram`（n-gram 统计基线走 `--statistical-baseline`）。 |
| `seed` | `int` | `42`（命令行） | 随机种子；Config 类本身不设默认，命令行 `--seed` 缺省为 `42`，同一套运行的不同 seed 应在预注册中声明。|
| `init_scheme` | `str` | `"name_hash"` | 参数初始化方案。`name_hash` 按运行种子与参数名派生独立随机流，使同种子下不同 mode 的共享层拿到相同初始权重，配对对比不混入初始化差异。`module_order` 仍作为历史行为选项保留，不建议用于方法比较。在预注册中固定 `init_scheme` 可确保跨运行初始权重一致。|

## 模型结构字段

| 字段 | 默认值 | 说明 |
|---|---|---|
| `vocab_size` | 256 | 字节级 tokenizer；变更会影响嵌入层参数量。 |
| `seq_len` | 128 | 上下文长度；变更需在 `data_manifest.json` 中同步更新。 |
| `d_model` | 128 | 隐藏维度；变更会影响所有线性层参数量。 |
| `n_heads` | 4 | 注意力头数；变更需满足 `d_model % n_heads == 0`。 |
| `n_kv_heads` | `None` (等于 `n_heads`) | GQA 的 KV 头数；变更会影响 KV cache 大小。 |
| `n_layers` | 8 | Transformer 层数；变更会影响 FLOPs 与显存。 |
| `n_experts` | 8 | MoE 专家数；变更会影响路由开销。 |
| `expert_hidden` | 256 | 专家中间维度；变更影响参数量。 |
| `top_k` | 2 | 单轮路由的 expert 数。 |
| `k1` | 2 | 延迟合并第一轮路由数。 |
| `k2` | 2 | 延迟合并第二轮路由数。 |
| `loop_depth` | 2 | smelt 模式 middle 区域的循环次数 r（论文 3.1 节固定 2）。`r=1` 时 smelt 与 `base` 未循环基线**数值等价**（可作位级对照），`r>2` 用于循环深度的剂量-响应消融（上限 16，可探测 r>8 的饱和/反转拐点）；仅 `mode="smelt"` 可偏离默认值，其它模式的循环结构由机制决定，`validate()` 会拒绝。改变 r 会同比例改变每 token FLOPs，消融时必须用 `--budget-match` 核对等计算量口径。 |
| `dense_fnn_hidden` | `None`（等于 `top_k × expert_hidden`） | dense 基线的 FFN 隐藏宽度；`None` 时按等**计算量**口径对齐 MoE 单次前向激活参数量，显式给值则改为等**参数量**对照。`--budget-match <基线>` 会给出完整计算图下匹配基线 FLOPs 的建议宽度。 |

## 训练超参数

| 字段 | 默认值 | 说明 |
|---|---|---|
| `balance_coef` | 0.01 | 负载均衡损失系数；关闭为 0。变更会影响训练动态。 |
| `residual_scale` | 1.0 | 残差缩放因子；变更影响优化稳定性。 |
| `residual_scaling` | `"paper"` | 残差缩放方式。`"paper"`：循环区域子层残差按 1/r 缩放（SMELT paper §3.1）；`"global"`：全局作用于所有区域。变更需在 `comparison_protocol` 中声明，因为它会改变跨运行可比性的基准。|
| `document_masks` | `False` | 是否启用文档级 segment attention mask；启用需提供 `document_separator`。|
| `document_separator` | `None` | 文档分隔符字节序列；与命令行 `--group-separator`（字符串，支持 `\n`/`\xHH`/`\uXXXX` 转义）对应，启用文档级 mask 时必须提供。|
| `init_scheme` | `"name_hash"`（Config）/ `"name_hash"`（命令行） | 参数初始化方案。**两套默认值已统一**：`Config` 与命令行均默认 `name_hash`（按运行种子与参数名派生独立随机流，同种子下不同 mode 的共享层拿到相同初始权重，配对对比不混入初始化差异）。`module_order` 仍作为历史行为选项保留，不建议用于方法比较。在预注册中固定 `init_scheme` 可确保跨运行初始权重一致。|
| `comparison_protocol` | 自动生成的 summary | 训练完成后写入 `config.json` 的字段，记录本次运行的所有受控变量（optimizer、LR schedule、warmup、steps、weight decay、gradient clip、batch size、数据增强、整体数据指纹、逐 split 内容指纹、模型结构、评估协议与选型口径、有效训练长度与数值设置等）。`--compare` 会要求这些设置在声明因子之外逐项一致。确证实验请勿手动修改此字段，应始终由入口自动生成。|

## 不在 `Config` 内的训练超参

以下超参只在命令行层存在（`Config` 不承载它们，`config.json` 会单独落盘），
其默认值以 `docs/cli_reference.md` 为准：学习率 `--lr`（3e-4）、批大小
`--batch-size`（32）、权重衰减 `--weight-decay`（0.1）、早停
`--early-stop-patience`（0 = 关闭）与 `--early-stop-min-delta`（0.0）。

## 变更政策

### 允许的变更（探索性实验）

- 调整 `seq_len`、`d_model`、`n_layers` 等时，务必更新 `data_manifest.json` 的切分指纹；
- 调整 `top_k`、`k1`、`k2` 时，务必核对 `--budget-match` 结果；
- 其他配置变更在探索性实验中被允许，但必须重新冻结配置并记录变更原因。

### 禁止的变更（确证实验）

- 在 `--preregistration` 声明的运行中，**禁止**修改以上任意字段；
- 变更后需生成新的 `data_manifest.json`，并在新一轮实验中重新冻结；
- **禁止**在确证实验中事后选择性修改 `seed`、`mode`、`top_k`、`k1`、`k2` 或 `residual_scaling` 以获取期望结果；
- **禁止**在不重新预注册的情况下变更 `power` 块中的 `expected_seed_sd_relative`、`target_power` 或 `alpha`；
- **禁止**在不重新预注册的情况下新增或删除 `comparisons` 条目；
- **禁止**在不重新预注册的情况下修改 `min_effect` 或 `equivalence_margin`，除非进行保守口径下的样本量重新规划。

变更日志记录任何受控变更，确证实验透明度与可复现性。

## 变更日志

| 版本 | 日期 | 变更内容 | 影响范围 |
|---|---|---|---|
| 0.1.0 | 2024-01-01 | 初始版本 | 初始发布 |
