# minimind 上手走读：今晚我们真的把"从零训练一个小模型"跑通了

日期：2026-11-26 晚
项目：[jingyaogong/minimind](https://github.com/jingyaogong/minimind)（Apache 2.0 开源）
代码位置：`~/workspace/minimind`，虚拟环境在 `~/workspace/minimind/.venv`

---

## 一、minimind 是什么

minimind 是一个教学向的开源项目：**用原生 PyTorch 手写**（不用现成的高层训练框架代劳）**从零训练一个约 6400 万参数的小语言模型**。它的价值不在模型本身多强，而在于麻雀虽小五脏俱全——一个大语言模型训练的完整链路，它每一步都有对应的、能读懂的源码。今晚实际数出来的参数量是 **63.91M**（hidden_size=768、8 层、词表 6400），和项目宣称的"64M"对得上。

## 二、完整流程，用大白话讲一遍

1. **数据（data）**：先准备大量文本。预训练用的是"文本→文本"格式的 jsonl 文件，每行一条 `{"text": "..."}`，内容是诗歌、问答、短文等中文文本。官方数据集在 HuggingFace 上叫 `jingyaogong/minimind_dataset`。
2. **分词器（tokenizer）**：模型不认识汉字，只认识编号。分词器负责把文本切成小块（token）并编号，也负责把模型输出的编号翻译回文字。minimind 用的是一个 6400 词表的小分词器，仓库里自带（`model/tokenizer.json`），不用自己训也能直接用；想从零体验的话，`trainer/train_tokenizer.py` 是自己训分词器的脚本。
3. **模型（model）**：`model/model_minimind.py` 就是模型本体——Transformer 结构：词嵌入、8 层注意力+前馈网络、最后预测"下一个 token 是什么"。所谓"6400 万参数"，就是这些层里所有可调数字的总个数。
4. **预训练（pretrain）**：把海量文本喂给模型，让它反复猜"下一个词是什么"，猜错了就按误差（loss）微调参数。猜得越准，loss 越低。`trainer/train_pretrain.py` 就是这一步。预训练完的模型只会"接话茬"，还不会好好回答问题。
5. **SFT（监督微调）**：再用大量"问题→好答案"的对话数据教它按问答格式说话，对应 `trainer/train_full_sft.py`。项目主页"2 小时训完"说的就是这一步（在 GPU 上）。
6. **生成（generate）**：`eval_llm.py` 加载训好的权重，给它一个开头，让它一个 token 一个 token 地往后续写。预训练权重走的是"续写模式"，SFT 之后的权重才走"对话模式"。
7. **更后面的阶段**（今晚没碰）：LoRA 微调、DPO/PPO/GRPO 等强化学习对齐，仓库里都有对应脚本，是模型"能说话"之后再调教风格和偏好的阶段。

## 三、今晚实际跑了什么（全部是真数字）

### 1. 装环境

- 在项目目录里建了虚拟环境 `.venv`。
- **torch 2.6.0 CPU 版**：pip 直连 PyTorch 官方源反复超时，最后改用 curl 断点续传把 170MB 的 wheel 下载到本地再安装。
- 实际装了：`transformers 4.57.6`、`datasets 3.6.0`、`numpy`、`jinja2`、`psutil`——这是预训练+生成这条链路需要的全部。
- **跳过的**：`trl`、`swanlab`、`wandb`、`modelscope`、Flask、streamlit 等。它们分别服务于强化学习、实验看板、网页演示和 API 服务，今晚这条链路用不上，少装也少占内存。
- 一个版本坑：项目锁定的 `numpy==1.26.4` 和新版 `pyarrow 26` 冲突（pyarrow 要求 numpy≥2.0），所以把 venv 里的 numpy 升到了 2.2.6，训练代码不受影响。

### 2. 准备数据（官方数据的一小片）

- 没有下完整的官方文件（`pretrain_t2t_mini.jsonl` 全量约 **1.24 GB、约 160 万条**）。
- 用流式读取只取了**前 1500 条**（1.1 MB），存为 `dataset/pretrain_t2t_smoke.jsonl`；正式训练用的是其中**前 480 条**，存为 `dataset/pretrain_t2t_tiny.jsonl`。

### 3. 先试跑 3 步（验证+测速）

手写了一个和训练脚本同配置的小测试：loss 从 **8.95 → 8.59 → 8.30**，约 20 秒/步，内存峰值约 3.4 GB。确认能跑、loss 能降，才启动正式的一轮。

### 4. 正式跑完一轮预训练（项目原版脚本）

命令（在 `trainer/` 目录下执行）：

```bash
../.venv/bin/python train_pretrain.py \
  --epochs 1 --batch_size 8 --accumulation_steps 1 \
  --max_seq_len 256 --num_workers 0 --log_interval 5 \
  --data_path ../dataset/pretrain_t2t_tiny.jsonl
```

- 配置就是项目默认的真模型：hidden 768、8 层、63.91M 参数；学习率 5e-4（余弦衰减）；480 条数据 ÷ batch 8 = **60 步，1 个 epoch**。
- **总耗时 1141 秒（约 19 分钟），约 19 秒/步。**
- loss 记录（每 5 步一条，脚本原样输出）：

| 步数 | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 50 | 55 | 60 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| loss | 7.9814 | 7.6595 | 7.3216 | 7.4724 | 7.5036 | 7.2232 | 7.3351 | 7.1339 | 7.1368 | 7.1599 | 7.2556 | **7.0423** |

（注：日志里的第一条是第 5 步的 7.98；试跑时测到的第 1 步是 8.95。所以整体走势是 8.95 → 7.04，中间有正常的小幅抖动——每一步看的文本不同，loss 本来就会上下浮。）

- 产物：`out/pretrain_768.pth`（约 138 MB，半精度权重）；`checkpoints/` 里还有一份带优化器状态的续训存档（约 767 MB）。

### 5. 用训出来的权重生成了一次

用项目自带的 `eval_llm.py`（自动测试模式，8 个预设问题，每个最多生成 64 个 token），生成速度约 **15～17 token/秒**。原文照录三条：

> 问：你有什么特长？
> 答：一人1。，
> 夏的的是是将在，在不中，例如？3： 大等，

> 问：为什么天空是蓝色的
> 答：，请对一请为我们。请你的在。3，但是。
> 你人。3，

> 问：解释什么是机器学习
> 答：和一个：大，
> 我我
> 1和在我
>
> 1.
> 你在的，请我你的和对一我我并将根据需要而1日？这并我一1，并。我这些的 要，可以在请。这个色色了 可以

**说实话：这是"汉字汤"，不是回答。** 但这恰恰是 60 步训练应有的样子——模型已经学会了"高频汉字、标点、大致的字序长什么样"，还没学会任何语义。对照一下量级就明白了：我们今晚用了 480 条数据、60 步；真正的预训练要用约 160 万条数据跑多轮，步数是我们的几千倍。loss 从 8.95 降到 7.04，证明的是**链路真的通了、参数真的在学**，不是模型已经能用。

## 四、这台机器的真实边界（不吹）

- 这台机器：约 1.5 个共享 CPU 核、约 8 GB 内存、**没有 GPU**。
- 项目主页的"约 2 小时、约 3 元训完"指的是：**一张 NVIDIA 3090 显卡**上做 SFT 1 个 epoch。GPU 和 CPU 在这种计算上的差距是数量级的，不能直接类比。
- 按今晚实测的 19 秒/步估算：把完整的 `pretrain_t2t_mini`（约 160 万条）跑 1 个 epoch 需要约 **20 万步、连续一个多月**。不现实。
- 所以这台机器适合 minimind 的方式是：**读代码、跑通每一步、用小数据验证理解**。想真正训出一个能对话的小模型，要么用带 GPU 的云主机按项目教程走，要么把今晚这套流程当作"原理实验"——这正是它对现阶段最有价值的地方。
- 内存也要留神：训练时进程占了约 2.6～3.4 GB，这台机器同时还跑着别的服务，今晚全程没有 OOM，但再加大 batch 就悬了。

## 五、下次继续的命令（复制就能用）

```bash
cd ~/workspace/minimind
source .venv/bin/activate

# 1) 用更大的数据片再跑预训练（1500 条 ≈ 187 步，约 1 小时）
cd trainer
python train_pretrain.py --epochs 1 --batch_size 8 --accumulation_steps 1 \
  --max_seq_len 256 --num_workers 0 --log_interval 10 \
  --data_path ../dataset/pretrain_t2t_smoke.jsonl

# 2) 从今晚的存档接着训（断点续训，权重名和目录别改）
python train_pretrain.py --from_resume 1 \
  --batch_size 8 --accumulation_steps 1 --max_seq_len 256 --num_workers 0 \
  --data_path ../dataset/pretrain_t2t_smoke.jsonl

# 3) 随时生成看看（预训练权重是续写模式，输出乱是正常的）
cd ..
echo 0 | python eval_llm.py --weight pretrain --max_new_tokens 64 --device cpu

# 4) 下一阶段 SFT 需要先下对话数据（文件较大，挑个网络好的时间）
#    数据集还是 jingyaogong/minimind_dataset，这次取 sft 开头的文件，
#    然后看 trainer/train_full_sft.py 顶部的参数说明再动手。
```

## 六、一句话总结

今晚的成果不是"训出了一个能用的模型"，而是更实在的一步：**minimind 的完整链路（数据→分词→模型→预训练→生成）已经在这台小机器上真实跑通了一遍，每一步都有据可查**——loss 从 8.95 降到 7.04 的曲线、138MB 的权重文件、还有那段坦率的"汉字汤"。看懂这段走读，你就已经站在能读懂它源码的位置上了。
