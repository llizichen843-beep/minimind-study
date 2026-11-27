# minimind 精读 03：RMSNorm 与前馈网络

精读对象：`model/model_minimind.py` 里的 `RMSNorm`（第 53 行）、`FeedForward`（第 129 行），以及它们在 `MiniMindBlock`（第 177 行）里的组装方式。
精读 01 讲了注意力（token 之间交换信息），02 讲了位置。这一篇补齐一层 Block 的其余部分：**每个 token 独自加工信息的前馈网络**，和**让深层网络不失控的归一化**。

---

## 一、先看一层 Block 的完整骨架

```python
def forward(self, hidden_states, position_embeddings, ...):
    residual = hidden_states
    hidden_states, present_key_value = self.self_attn(
        self.input_layernorm(hidden_states), position_embeddings, ...)
    hidden_states += residual
    hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
    return hidden_states, present_key_value
```

短短几行有三个设计点：

1. **两个子层**：注意力（self_attn）和前馈（mlp），各干各的活。
2. **归一化在子层之前**（pre-norm 结构）：数据先过 norm 再进子层。现在的主流都是这个摆法，老式 post-norm（子层之后再 norm）训练深层时更容易不稳定，原因见第三节末尾。
3. **两条残差**（`+= residual` 和 `hidden_states + ...`）：子层的输出不是替换，而是**加回**到主干上。主干像一条高速公路，每层只往上"添"一点修正。8 层叠起来，梯度可以沿主干几乎无损地传回第一层——这是深层网络能训练的根本原因之一。记住这个画面：Transformer 的层不是流水线，是往一条主干上不断叠加增量。

---

## 二、RMSNorm：把数值尺度钉住

```python
class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
    def forward(self, x):
        return (self.weight * self.norm(x.float())).type_as(x)
```

公式一句话：**每个 token 的 768 维向量，除以它自己的均方根，再逐维乘一个可学习系数 weight。**

```
RMS(x) = sqrt( (x₁² + x₂² + ... + x₇₆₈²) / 768 )
输出ᵢ = xᵢ / RMS(x) × weightᵢ
```

### 手算一例（维度取 4）

x = (2, −1, 3, 0)：平方均值 = (4+1+9+0)/4 = 3.5，RMS = √3.5 ≈ 1.871。
归一化后：(1.069, −0.534, 1.603, 0)。验证一下：这个新向量的平方均值恰好是 1——不管输入尺度多大，出来总是"单位尺度"，然后 weight 再把它调到网络想要的幅度。

### 为什么需要它

没有归一化时，数据每过一层，尺度就可能放大或缩小一点，8 层下来数值不是爆掉就是缩没，训练随之失稳。归一化相当于每层入口都设一个"安检"：方向（信息）保留，尺度统一。

### 和 LayerNorm 的区别（面试级考点，顺手记住）

| | LayerNorm（早期 Transformer） | RMSNorm（minimind/LLaMA 系） |
|---|---|---|
| 减均值 | 减（中心化） | **不减** |
| 除以什么 | 标准差 | 均方根 |
| 可学习参数 | weight + bias | 只有 weight |
| 计算量 | 更大 | 更小 |

实践发现：真正起作用的是"除以尺度"这一步，减均值那步可有可无。RMSNorm 砍掉它，省了计算，效果不降——这就是它流行的原因。

代码里还有个小细节：`self.norm(x.float())` 先转 float32 再算。平方和均值对精度敏感，用半精度算容易溢出，先升精度、算完再转回去，是数值稳定性的常规操作。

### 它在 minimind 里出现的全部位置

- 每个 Block 里两处：注意力前（input_layernorm）、前馈前（post_attention_layernorm）
- 全部层之后一处总归一化（MiniMindModel.norm）
- 注意力内部两处小的：QK-Norm（精读 01 提过，对每个头的 q、k 单独做，dim=96）

数一下：8 层 × 2 + 1 + 每层注意力里 2 个 = 这一个小类被复用了几十次。这就是为什么它只有十行却值得单独精读。

---

## 三、FeedForward：每个 token 的"独立思考"

```python
class FeedForward(nn.Module):
    def __init__(self, config, intermediate_size=None):
        self.gate_proj = nn.Linear(768, 2432, bias=False)
        self.up_proj   = nn.Linear(768, 2432, bias=False)
        self.down_proj = nn.Linear(2432, 768, bias=False)
        self.act_fn = ACT2FN['silu']
    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
```

### 形状：先升维，再降维

768 →（gate、up 两条并行）→ 2432 →（逐元素相乘）→ down → 768。

中间维度 2432 是哪来的？config 里：`math.ceil(768 * π / 64) * 64 = 2432`。拆开看：先放大到 768π ≈ 2413，再向上取整到 64 的倍数（硬件对齐，算得更快）。π 在这里没什么神秘的，就是作者挑的膨胀系数（约 3.17 倍）。

参数量：3 个矩阵 × 768 × 2432 ≈ **560 万/层**，占每层参数的约 76%（精读 01 算过账）。也就是说，这个模型的大部分"脑容量"在前馈里，不在注意力里。

### SwiGLU：为什么要两条并行分支

一句话公式：`down( SiLU(gate(x)) ⊙ up(x) )`，⊙ 是逐元素相乘。

- **up 分支**：携带内容——升维后的 2432 个特征。
- **gate 分支**：过 SiLU 激活后，变成每个特征的"阀门开度"。
- 相乘：阀门决定每个特征放行多少。开度接近 0 的特征被掐掉，大的被放行。

这叫门控（gating）：网络不只是"算出特征"，还学会"挑选特征"。普通两层 MLP（升维→激活→降维）没有这个挑选动作。GLU 家族（含 SwiGLU）是现在大模型的标配前馈，同样参数量下效果更好；代价是矩阵从 2 个变 3 个，所以膨胀倍数从老式的 4 倍降到约 3.17 倍来平衡总量。

SiLU 本身也值得看一眼：`SiLU(x) = x · sigmoid(x)`。x 很大时约等于 x（放行），x 很负时约等于 0（关门），中间平滑过渡——它自己就是个软阀门，和门控结构正好配套。

### 前馈和注意力的分工（这一篇的核心直觉）

- **注意力**：token 与 token 之间交换信息——"商量"。它决定每个 token 从上下文里听到了什么。
- **前馈**：每个 token 关起门来独立加工——"思考"。同一套参数逐个 token 单独跑，token 之间在这里不发生任何交流。

一个流传很广的理解角度：前馈层像一本巨大的"知识查找表"——升维的每一维像一个模式探测器（某种句式、某个事实的碎片），gate 决定哪些被激活，down 再把激活的碎片组合回 768 维。模型背下来的知识，大部分就存在这 560 万 × 8 的参数里。

### MoE 版本先认个脸

同文件下面还有个 `MOEFeedForward`：准备 4 个前馈"专家"，每个 token 只送给其中 1 个（由一个小 router 打分挑选）。总参数变多、单次计算量不变，是另一条扩容路线。config 里 `use_moe=False`，你跑的版本没用它，精读阶段知道结构即可，不展开。

---

## 四、自检问题

1. 残差连接里子层输出是"加上去"而不是"替换"，如果改成替换，8 层叠起来训练会遇到什么问题？
2. RMSNorm 不减均值，为什么效果不比 LayerNorm 差？它真正不可缺少的是哪一步？
3. SwiGLU 里如果把 gate 分支去掉（只剩 up 过激活再 down），少了什么能力？为什么说这不只是"少了一个矩阵"？
4. 中间维度为什么要取 64 的倍数？如果把膨胀系数从 π 改成 4，总参数会多出多少（按每层算）？

答完照例发我，我按你的实际答案指出没通的地方。

**下一篇预告**：精读 04——走出模型文件，去看训练代码 `trainer/train_pretrain.py`：数据怎么变成 batch、loss 怎么一步步算出来、昨晚那 60 步到底在循环里做了什么。
