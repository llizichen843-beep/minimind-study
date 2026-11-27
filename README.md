# minimind-study

> My personal study notes for the minimind project — hands-on run logs and a close-reading series of the model code. Notes only, not the source code.

这是我学习 [minimind](https://github.com/jingyaogong/minimind) 的个人笔记仓库。

**先说清楚：这个仓库里只有我自己的学习记录，没有 minimind 的源代码。** minimind 是 [jingyaogong](https://github.com/jingyaogong) 的开源项目——用原生 PyTorch 从零训练一个约 6400 万参数的小语言模型。想看代码、想自己跑，请去原项目：https://github.com/jingyaogong/minimind

## 内容

`docs/` 里是我的六份中文记录：

- `docs/minimind上手走读.md` — 2026-11-26 的上手实跑记录：在一台纯 CPU 的小机器上装好 PyTorch 环境，用项目自带脚本完成一轮缩小版预训练（63.91M 参数、480 条文本、60 步，loss 从约 8.95 降到约 7.04），并保存了模型文件；也如实写了生成文本还是不成句的碎片、以及这台机器为什么只适合当"代码精读 + 分阶段验证"的实验室。
- `docs/minimind精读01-整体结构与注意力机制.md` — 精读系列第一篇：整体结构、参数账本，以及注意力机制的手算与 √d 缩放的数学。
- `docs/minimind精读02-RoPE位置编码.md` — 精读系列第二篇：注意力本身看不见顺序，RoPE 如何把 Q、K 按位置旋转一个角度，把位置信息编进注意力。
- `docs/minimind精读03-RMSNorm与前馈网络.md` — 精读系列第三篇：一层 Block 的另一半——RMSNorm 如何把数值尺度钉住，前馈网络如何让每个 token 独自加工信息。
- `docs/minimind精读04-训练代码走读.md` — 精读系列第四篇：逐段读训练脚本（数据喂入、loss 计算、检查点保存），每一步对上那次 60 步实跑的真实数字——比如词表 6400 时"完全瞎猜"的 loss 是 ln 6400 ≈ 8.76，和实跑第一步的 8.95 几乎一致；续训文件 767 MB 里装的是 AdamW 的两份动量。
- `docs/SFT对照实验.md` — 2026-11-27 凌晨完成的对照实验：从 60 步预训练基座出发，用 800 条问答数据微调 200 步（loss 7.01 → 约 5.35），同一组 8 道题逐字对照——SFT 彻底改写了"说话的形式"（8/8 开头打出 `<think>` 推理壳），但内容没有变好，8 道题 0 道真正答出来；800 条数据里 41% 谈伦理，还把模型带偏到逢问必谈 AI 伦理。

## 我的学习路线

1. **精读 minimind 的模型代码**（进行中）：逐段读它手写的模型实现，精读 02（RoPE 位置编码）、精读 03（RMSNorm 与前馈网络）、精读 04（训练代码走读）已完成，下一篇是精读 05：生成代码走读。
2. **SFT 对照实验**（已完成，2026-11-27）：在预训练检查点上做 SFT，对比同一批问题在预训练版与 SFT 版上的输出差别——结论见 `docs/SFT对照实验.md`。
3. **我自己的小项目**：前两步走完之后，再定一个完全属于自己的小项目，从需求开始自己搭。
