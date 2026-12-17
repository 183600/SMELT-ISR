# 外部基准污染审计（benchmark contamination audit）

> 工具：`scripts/check_benchmark_contamination.py`（只读）
> 模块：`exp.analysis.contamination`（schema `smelt-isr/benchmark-contamination/v1`）
> 批次：2026-12-17，数据处理科研方法改进

## 1. 它回答什么问题

仓库的泄露硬门（`enforce_data_leakage_gate`、内容定义分块指纹、
近重复审计）只覆盖**同一语料内部** train/val/test 之间的内容重复。
它们回答不了另一个方向的污染：

> **外部评测基准的内容（held-out 任务的测试文本、其他论文的
> 评测语料、数据集的官方 test 集）有没有在预训练语料里出现过？**

LM 研究声称「在基准 X 上泛化」时，这是审稿的标准质疑点；GPT-3
的 13-gram collision 检查、The Pile/C4 的基准去重都属于这一家族。
本工具把该检查接进数据准备阶段：在冻结 data plan（
`--write-data-plan`）**之前**对语料跑一次，把证据 JSON 归档，
预注册 `data` 块即可引用。

## 2. 口径

- **n-gram 碰撞**：对语料与基准分别计算字节 n-gram 的 64 位
  多项式滚动哈希（倍增折叠实现，与朴素逐窗口计算逐位一致，
  tests 有对照）。默认 `--ngram 64`（归一化后 ≈ 10~13 个英文
  单词，与 GPT-3 的 13-gram 词级检查同量级）。
- **归一化模式**（默认开启）：casefold + 空白折叠（增量 UTF-8
  解码、跨界留置），捕获大小写/空白变体；`--no-normalize` 关闭。
  归一化模式下坐标是**归一化流坐标**，与原始文件字节坐标不同。
- **split 归因**：命中窗口按**起点位置**归属 train/val/test，
  切分算术与 `ByteDataset` 的连续前缀策略逐位一致（tests 钉住）。
  注意两点边界：
  - 群组吸附（`--group-separator`）会移动切分点，本工具按未吸附
    的比例边界近似归因；边界附近 ±一个群组的归属可能差一档，
    对 train（默认 90%）侧的结论影响可忽略；
  - 跨 split 边界的窗口记入起点一侧的 split，属诊断口径。
- **基准字节覆盖率**：命中的基准 n-gram 合并成连续区间后，被
  覆盖字节占基准流的比例。它比 n-gram 命中数更接近「多少基准
  内容被带进语料」；n-gram 命中分数（ngrams_matched_fraction）
  保留作正交参考。
- **人工核验**：train 侧最长的命中片段（`train_covered_spans`）
  带归一化流坐标与文本预览，逐条核对是确有内容重合还是高频
  短语误报。

## 3. 协议（何时跑、如何归档）

1. **数据准备期**（冻结 data plan 前）：

   ```bash
   python scripts/check_benchmark_contamination.py \
     --corpus corpus.txt \
     --benchmark heldout_task_a.txt --benchmark heldout_task_b.txt \
     --out runs/preparation/benchmark_contamination.json
   ```

2. **解读**：先看 `overall.train_bytes_covered_fraction` 与
   `[warn]` 行；任何非零 train 覆盖率都打开
   `train_covered_spans` 逐条人工核验，把「确有污染 / 高频短语 /
   基准自身是语料子集」的判定写进数据准备记录。
3. **归档**：报告 JSON（含语料与每个基准的 SHA-256、参数、全部
   计数）随 data plan / 数据卡 / 预注册材料一起归档；语料指纹
   变化（清洗、换文件）后必须重跑。
4. **可选硬门**：`--fail-above-train-coverage X`（超出阈值退出
   码 1）可用于预检脚本/CI；默认不启用，阈值应由研究者在数据
   准备记录中事先声明，而不是看到结果后再定。

## 4. 解读限制（务必与报告一起读）

- **精确 n-gram**：只检测与基准逐字节（归一化后）相同的片段；
  改写/转述/机器翻译式的污染检测不到。近似的重写污染需要
  人工比对或近重复工具（`--drop-train-near-duplicate-groups`
  家族的 Jaccard 口径只作用于语料内部群组，且需要群组分隔符）。
- **覆盖率是下界**：长 n-gram 会漏掉短于 n 的零散重合；短
  n-gram 会抬高高频短语的基线碰撞。两个口径（n-gram 命中分数
  与字节覆盖率）矛盾时以片段人工核验为准。
- **基准侧小文件假设**：基准文件整体载入（MB 级），不适合
  GB 级的「全基准库」扫描；那时应只取基准的测试片段。
- **本工具不改变任何训练行为**：不参与特征计算、不进硬门、
  不替代仓库内部的跨 split 泄露门；证据只进归档材料。

## 5. 实现注意

- 无随机性：同一输入两次运行 JSON 逐位一致（tests 校验）。
- 语料流整体驻留内存（约等于语料字节数；超大语料用
  `--max-corpus-bytes` 扫描前缀，报告会显式标注截断）。
- 模块独立可导入（`exp.analysis.contamination`），不依赖 exec
  组合命名空间；`exp/analysis/__init__.py` 重导出全部公共 API。
