<!-- experiment-record: v1 -->
# 预训练解析子集重跑：60 步记录的数字是否自洽

日期：2026-12-20（Asia/Shanghai，运行清单时间为 2026-12-20T02:27:00+00:00）
状态：已完成（离线解析子集真实运行；不是训练重跑）

## 实验目的与假设

原实验见 [minimind 上手走读](../minimind上手走读.md)：480 条文本、batch 8、
序列长 256、60 步预训练，loss 约 8.95 到 7.0423，参数量 63.91M。
本次要回答的问题是：这组记录数字之间是否自洽——参数账本逐项相加是否等于
63.91M、均匀分布交叉熵 ln(6400) 与起点 loss 的关系、终点困惑度、
480 除以 8 的步数、半精度权重与续训文件大小量级是否对得上。
预期：参数账本与步数精确对上；检查点大小与纯参数估算同量级但有可量化的差。
只改的变量：无对照变量，本次是对原记录解析量的独立重算，不是新训练。

边界先写清：本机当前没有上游 minimind 检出、原数据集与原权重，
且 torch 未安装（运行清单实测 packages 中 torch 为 null），
完整 60 步训练重跑不可行。因此本次只真实运行可离线复现的解析子集，
不产生新 loss 轨迹、不产生权重、不验证生成文本，
也不把 dry-run 冒充真实重跑（dry-run 仅作运行前检查，见命令节）。

## 环境与版本

- 硬件：x86_64，4 核 CPU（运行清单 environment 实测 cpu_count=4）；无 GPU 参与。
- 操作系统：Linux-7.0.0-58-generic-x86_64-with-glibc2.39（清单 platform 实测）。
- Python：3.12.3（清单 python_version 实测；这是本次重跑的版本，
  不是原运行的 Python 版本，原运行版本仍待补，不回填）。
- 关键依赖：仅 Python 标准库；torch 未安装，清单记 null（实测，非猜测）。
- 上游代码：https://github.com/jingyaogong/minimind ，commit 待补（配置中为 null）。
  本次未使用上游代码；不以当前上游版本冒充原运行版本。
- 本仓库记录版本：运行基于 main 提交 b154d9a0fd3f75a562e2b5dfc01ab2de101d95b1
  （PR #3 合并提交）之上的工作副本，新增脚本与配置随本记录一并提交。

## 数据

- 来源：无外部数据集。输入为仓库已有四篇记录中给定的配置与观测值：
  [minimind 上手走读](../minimind上手走读.md)、
  [精读 01](../minimind精读01-整体结构与注意力机制.md)、
  [精读 03](../minimind精读03-RMSNorm与前馈网络.md)、
  [精读 04](../minimind精读04-训练代码走读.md)，
  以及重算脚本 [scripts/recompute_pretrain_analytics.py](../../scripts/recompute_pretrain_analytics.py)。
- 切片规则：不适用。原预训练的 480 条文本切片本体不在本机，未使用、未冒充；
  其数据来源与哈希仍待补。
- 规模：输入文件 5 个，大小与 SHA-256 由运行清单实测（见产物节）。
- 文件与校验：配置 [configs/pretrain-analytics-rerun.json](../../configs/pretrain-analytics-rerun.json)，
  配置 SHA-256 为 6b649b415a873c45f496f4e0d17eda4f82128feddc2b2731b79fdd0e5fcae3f0。

## 命令

在仓库根目录执行。先校验与 dry-run（不执行、不写文件），再真实运行两次
（第二次用于验证确定性），最后对照两次清单：

```bash
python3 scripts/run_experiment.py validate --config configs/pretrain-analytics-rerun.json
python3 scripts/run_experiment.py dry-run --config configs/pretrain-analytics-rerun.json
python3 scripts/run_experiment.py run --config configs/pretrain-analytics-rerun.json
python3 scripts/run_experiment.py run --config configs/pretrain-analytics-rerun.json
python3 scripts/run_experiment.py compare runs/pretrain-analytics-rerun-20261220-022700/manifest.json runs/pretrain-analytics-rerun-20261220-022704/manifest.json
```

真实运行解析后的命令为 python3 scripts/recompute_pretrain_analytics.py 加
--output 指向本次 runs 目录下的 metrics.json（argv 执行，无 shell）。
两次运行均 status=success、exit_code=0、清单耗时各 0.064 秒。

## 随机种子

不适用：本子集为确定性解析计算，无随机环节，配置 seed 为 null 并写明理由。
原预训练种子 42 未被本子集使用，本次不声称验证了种子确定性；
原记录的种子字段缺口（见规范审计表）不因本次运行而补齐。

## 超参数

本子集无训练超参数。重算所用的原记录配置：vocab_size=6400、hidden_size=768、
num_layers=8、num_attention_heads=8、num_kv_heads=4、head_dim=96、
intermediate_size 由 ceil(768 乘 pi 除以 64) 乘 64 得 2432；
原训练规模为 480 条文本、batch 8、max_seq_len 256。
原学习率 5e-4 等训练超参数未被本子集使用，不在此冒充已验证。

## 结果

两次真实运行的 metrics.json 逐字节一致，SHA-256 均为
9eaa97948cc28a28e5c9f94bba0791a3e39f631b0487c4f5af7ba9edba4c905c（1289 字节）。
重算结果与原记录对照：

| 量 | 重算值 | 原记录 | 对照 |
|---|---|---|---|
| 词嵌入（与输出头共享） | 4,915,200 | 约 492 万 | 一致 |
| 每层注意力参数 | 1,769,472 | 约 177 万 | 一致 |
| 每层前馈参数 | 5,603,328 | 约 560 万 | 一致 |
| 每层总参数（含两处 RMSNorm 权重 1,536） | 7,374,336 | 约 737 万 | 一致 |
| 总参数（含末层 RMSNorm 768） | 63,910,656 = 63.910656M | 63.91M | 精确对上（四舍五入一致） |
| 均匀分布交叉熵 ln(6400) | 8.764053 | 约 8.76 | 一致 |
| 起点 loss 减均匀交叉熵 | 8.95 减 8.764053 = 0.185947 | 起点约 8.95 | 起点略高于瞎猜，与精读 04 解释一致 |
| 终点困惑度 exp(7.0423) | 1144.0158 | 约 1140（以 7.04 计） | 一致（差异来自取整口径） |
| 一 epoch 步数 480 除以 8 | 60 | 60 步 | 精确对上 |
| 每步预测位置上限 8 乘 255 | 2,040；全程上限 122,400 | 未记录 | 新增解析量，padding 忽略时实际更少 |
| 半精度权重纯参数估算 63,910,656 乘 2 | 127,821,312 字节 | 记录文件 137,684,000 字节 | 差 9,862,688 字节（约 7.7%），见偏差节 |
| 续训文件估算（fp32 权重加 AdamW 两份矩） | 766,927,872 字节 | 记录文件 767,054,306 字节 | 差 126,434 字节（约 0.016%），量级与构成解释成立 |

compare 对照两次清单：hyperparameters、python_version、platform、packages、
input_hashes、exit_code 一致；seed 与 upstream_commit 两侧均为 null，记未知
（未知不算一致，符合规范）；command 与 output_hashes 被判不同，
但细看只是两次 runs 目录时间戳不同导致的绝对路径差异，
产物哈希值本身相同——这是 compare 的路径规范化缺口，见偏差节。

## 结论与边界

结论：原 60 步预训练记录的解析量自洽——参数账本精确等于 63,910,656，
步数、均匀交叉熵与困惑度均对上原记录；续训文件大小与
「fp32 权重加 AdamW 两份矩」的构成解释严丝合缝（差 0.016%）。
本次运行同时实测补齐了本次重跑的环境字段：Python 3.12.3、平台、CPU 核数、
torch 未安装（null）、输入输出 SHA-256 与耗时，均为清单实测值。

边界：本结论只覆盖解析量自洽，不覆盖训练本身。loss 轨迹、权重逐字节一致、
生成文本等结论仍以 [实验复现核查](../实验复现核查.md) 的历史重跑为准，
本次未重新验证。原运行的上游 commit、原 Python 版本、原数据集哈希、
原权重哈希仍待补，本次不回填、不编造；等上游检出与数据权重齐备时，
应经同一入口真实重跑完整 60 步并另开记录对照。

## 产物与原始记录

- 产物：runs/pretrain-analytics-rerun-20261220-022700/metrics.json 与
  runs/pretrain-analytics-rerun-20261220-022704/metrics.json，
  各 1289 字节，SHA-256 均为
  9eaa97948cc28a28e5c9f94bba0791a3e39f631b0487c4f5af7ba9edba4c905c。
  runs/ 按仓库约定不入库；metrics 内容可由入库的脚本与配置确定性再生。
- 清单：两次运行的 manifest.json 在各自 runs 目录，含配置原文与哈希、
  环境实测、输入输出清单、起止时间、耗时 0.064 秒与退出码 0；
  第一次清单 SHA-256 为 b7d4748e27221b18ee787a30ba7da82f719cdb43a60619d209fe0a6cc9926344。
- 输入哈希（清单实测）：上手走读 9020 字节
  4d83cb0150fd7450e3ed70912ca9b6f77645bf15096b8e059b9df627c80dde93；
  精读 01 共 10760 字节
  ab41e4333b5959efc1b83a8a14bdbb890ffc3f1f8f4db33cf8217c1f613f9730；
  精读 03 共 8000 字节
  6e76fffab81c284475f25e3ca0af92b7eaffa759417769390ed3700d64231059；
  精读 04 共 14092 字节
  f0a8d1456620f626b3bb70bc82a5bc53331002d94ef28319d0fe0c2f109e371e；
  重算脚本 5243 字节
  74bf8b41e75767821191355637458970438c23209aebef8ae9edd1e716719edf。
- 权重与检查点：本次无权重产物。原权重文件不在本机，其哈希待补。
- 脚本与配置：scripts/recompute_pretrain_analytics.py、
  configs/pretrain-analytics-rerun.json、tests/test_recompute_pretrain_analytics.py，
  随本记录入库。

## 偏差与异常

- [2026-12-20] 现象：完整训练重跑不可行——本机无上游检出、数据集与权重，
  torch 未安装。处理：降为离线解析子集真实运行并如实标注边界；
  不以 dry-run 或冒烟示例冒充实验重跑。对结论的影响：结论范围收窄为解析量自洽。
- [2026-12-20] 现象：半精度权重记录值 137,684,000 字节比纯参数估算
  127,821,312 字节多 9,862,688 字节（约 7.7%），明显大于序列化结构开销的通常量级，
  也与续训文件仅差 0.016% 形成对照。已确认原因：无。怀疑原因（未证实）：
  保存时共享的词嵌入与输出头被重复写入，或记录字节数本身有误；
  在拿到原文件前不下结论、不改原记录数字。处理：如实记录差值，
  待原权重文件可得时核对 state_dict 键清单再判定。
- [2026-12-20] 现象：compare 把仅 runs 目录时间戳不同的 command 与
  output_hashes 判为不同（哈希值本身相同），退出码 1。
  已确认原因：清单保存绝对路径，compare 未做 output_dir 路径规范化。
  对结论的影响：无（产物逐字节一致已由 SHA-256 直接证实），
  但会误导后续对照判定。处理：已作为独立小完善修复 compare 的路径规范化并补测试（仅时间戳不同的两次清单在已知字段齐全时对照通过，哈希真不同仍判不同；本记录的 seed 与上游 commit 为 null，对照仍按规范记未知）。
- 其余无中断、无超时、无失败运行；两次运行退出码均为 0，stderr 为空。
