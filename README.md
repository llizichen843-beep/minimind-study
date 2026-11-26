# minimind-study

> My personal study notes for the minimind project — hands-on run logs and a close-reading series of the model code. Notes only, not the source code.

这是我学习 [minimind](https://github.com/jingyaogong/minimind) 的个人笔记仓库。

**先说清楚：这个仓库里只有我自己的学习记录，没有 minimind 的源代码。** minimind 是 [jingyaogong](https://github.com/jingyaogong) 的开源项目——用原生 PyTorch 从零训练一个约 6400 万参数的小语言模型。想看代码、想自己跑，请去原项目：https://github.com/jingyaogong/minimind

## 内容

`docs/` 里是我的两份中文记录：

- `docs/minimind上手走读.md` — 2026-11-26 的上手实跑记录：在一台纯 CPU 的小机器上装好 PyTorch 环境，用项目自带脚本完成一轮缩小版预训练（63.91M 参数、480 条文本、60 步，loss 从约 8.95 降到约 7.04），并保存了模型文件；也如实写了生成文本还是不成句的碎片、以及这台机器为什么只适合当"代码精读 + 分阶段验证"的实验室。
- `docs/minimind精读01-整体结构与注意力机制.md` — 精读系列第一篇：整体结构、参数账本，以及注意力机制的手算与 √d 缩放的数学。

## 我的学习路线

1. **精读 minimind 的模型代码**（进行中）：逐段读它手写的模型实现，下一篇是 RoPE 位置编码；SFT 对照实验已经在后台并行推进。
2. **SFT 对照实验**：在预训练检查点上做 SFT，对比同一批问题在预训练版与 SFT 版上的输出差别。
3. **我自己的小项目**：前两步走完之后，再定一个完全属于自己的小项目，从需求开始自己搭。
