#!/usr/bin/env python3
"""重算 60 步预训练记录中可离线复现的解析量（不训练、不加载权重）。

输入数字全部来自仓库已有记录（docs/minimind上手走读.md、
docs/minimind精读01-整体结构与注意力机制.md、
docs/minimind精读03-RMSNorm与前馈网络.md、
docs/minimind精读04-训练代码走读.md）：
词表 6400、hidden 768、8 层、8 个注意力头、4 个 KV 头、
480 条文本、batch 8、序列长 256、loss 起点约 8.95、终点 7.0423、
半精度权重文件 137,684,000 字节、续训文件 767,054,306 字节。

本脚本只验证这些数字之间是否自洽（参数账本、均匀分布交叉熵、
困惑度、步数、检查点大小量级），不声称重跑了训练本身：
本地没有上游代码、数据集与权重，且未安装 torch 时训练无法运行，
该边界由运行记录如实标注。

用法：python3 scripts/recompute_pretrain_analytics.py --output metrics.json
只用标准库；输出为确定性 JSON（键排序、无时间戳），同输入必同输出。
"""

import argparse
import json
import math
import sys
from pathlib import Path

# 原记录给定的配置与观测值（出处见模块 docstring）
VOCAB_SIZE = 6400
HIDDEN_SIZE = 768
NUM_LAYERS = 8
NUM_ATTENTION_HEADS = 8
NUM_KV_HEADS = 4
NUM_TEXTS = 480
BATCH_SIZE = 8
MAX_SEQ_LEN = 256
RECORDED_LOSS_START = 8.95
RECORDED_LOSS_END = 7.0423
RECORDED_PARAMS_M = 63.91
RECORDED_HALF_WEIGHT_BYTES = 137_684_000
RECORDED_RESUME_BYTES = 767_054_306


def compute_metrics() -> dict:
    head_dim = HIDDEN_SIZE // NUM_ATTENTION_HEADS
    intermediate_size = math.ceil(HIDDEN_SIZE * math.pi / 64) * 64

    embedding = VOCAB_SIZE * HIDDEN_SIZE
    # q/o: 768x768 各一；k/v: 768x(4*96) 各一（GQA）；无 bias（精读03 给出 bias=False）
    attention = 2 * HIDDEN_SIZE * HIDDEN_SIZE + 2 * HIDDEN_SIZE * NUM_KV_HEADS * head_dim
    feedforward = 3 * HIDDEN_SIZE * intermediate_size  # gate/up/down
    norms_per_layer = 2 * HIDDEN_SIZE  # input + post_attention RMSNorm 权重
    per_layer = attention + feedforward + norms_per_layer
    total_params = embedding + NUM_LAYERS * per_layer + HIDDEN_SIZE  # 末层 RMSNorm
    # 词嵌入与输出头共享（tie_word_embeddings=True，精读01），不重复计数

    half_weight_estimate = total_params * 2
    resume_estimate = total_params * 4 * 3  # fp32 权重 + AdamW 一阶/二阶矩

    return {
        "config": {
            "vocab_size": VOCAB_SIZE,
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "num_attention_heads": NUM_ATTENTION_HEADS,
            "num_kv_heads": NUM_KV_HEADS,
            "head_dim": head_dim,
            "intermediate_size": intermediate_size,
            "num_texts": NUM_TEXTS,
            "batch_size": BATCH_SIZE,
            "max_seq_len": MAX_SEQ_LEN,
        },
        "parameter_ledger": {
            "embedding_tied": embedding,
            "attention_per_layer": attention,
            "feedforward_per_layer": feedforward,
            "norms_per_layer": norms_per_layer,
            "per_layer_total": per_layer,
            "total_params": total_params,
            "total_params_millions": round(total_params / 1e6, 6),
            "recorded_params_millions": RECORDED_PARAMS_M,
            "matches_recorded_rounded": round(total_params / 1e6, 2) == RECORDED_PARAMS_M,
        },
        "loss_reference": {
            "uniform_cross_entropy_ln_vocab": round(math.log(VOCAB_SIZE), 6),
            "recorded_loss_start": RECORDED_LOSS_START,
            "start_minus_uniform": round(RECORDED_LOSS_START - math.log(VOCAB_SIZE), 6),
            "recorded_loss_end": RECORDED_LOSS_END,
            "perplexity_at_end": round(math.exp(RECORDED_LOSS_END), 4),
            "perplexity_at_start": round(math.exp(RECORDED_LOSS_START), 4),
        },
        "training_shape": {
            "steps_one_epoch": NUM_TEXTS // BATCH_SIZE,
            "positions_per_step_upper_bound": BATCH_SIZE * (MAX_SEQ_LEN - 1),
            "positions_total_upper_bound": NUM_TEXTS // BATCH_SIZE * BATCH_SIZE * (MAX_SEQ_LEN - 1),
        },
        "checkpoint_sizes": {
            "half_weight_estimate_bytes": half_weight_estimate,
            "half_weight_recorded_bytes": RECORDED_HALF_WEIGHT_BYTES,
            "half_weight_recorded_minus_estimate": RECORDED_HALF_WEIGHT_BYTES - half_weight_estimate,
            "resume_estimate_bytes": resume_estimate,
            "resume_recorded_bytes": RECORDED_RESUME_BYTES,
            "resume_recorded_minus_estimate": RECORDED_RESUME_BYTES - resume_estimate,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True, help="metrics JSON 输出路径")
    args = parser.parse_args(argv)
    metrics = compute_metrics()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
