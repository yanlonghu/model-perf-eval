"""BF16 block drafters paired with their released Kimi text checkpoints."""

import math
from dataclasses import dataclass

from .profile_ops import Ops


@dataclass(frozen=True)
class Drafter:
    checkpoint: str
    parameters: int
    layers: int
    query_heads: int
    kv_heads: int
    head_dim: int
    window: int  # Zero means full context.
    markov_rank: int


# All three checkpoints have hidden width 7168, FFN width 14336, a 163840-word
# shared vocabulary and one extracted target feature per draft layer.
DRAFTERS = {
    ("kimi-k3", "dspark"): Drafter(
        "https://huggingface.co/RadixArk/Kimi-K3-DSpark/tree/3c5bac301d9cf392706189d82ed947feca6c2f0f",
        2_249_289_601,
        5,
        64,
        16,
        64,
        0,
        256,
    ),
    ("kimi-k3", "dflash"): Drafter(
        "https://huggingface.co/modal-labs/Kimi-K3-DFlash/tree/c192d15a43407bf758b5ae0880d5c72052fef1de",
        2_598_473_216,
        6,
        32,
        8,
        128,
        4096,
        0,
    ),
    ("kimi-k3.1-pro", "dspark"): Drafter(
        "https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark/tree/50f5a10c9385fb9a225c534dda8f7a1f5ae87110",
        2_479_976_577,
        5,
        96,
        16,
        64,
        2048,
        512,
    ),
}


def estimate(model, mode, hw, ep, tp, batch, context, steps, tau):
    """Return round milliseconds and extra rank-resident weights, cache, scratch in GB."""
    draft = DRAFTERS[model, mode]
    ops = Ops(hw)
    hidden, ffn, vocab = 7168, 14336, 163840
    local = math.ceil(batch / (ep // tp))
    # DFlash processes the known anchor plus K noise tokens. These DSpark
    # checkpoints emit K proposals in a K-position draft forward pass.
    queries = steps + (mode == "dflash")
    query_tokens = local * queries
    committed = local * tau
    q_width = draft.query_heads * draft.head_dim
    kv_width = draft.kv_heads * draft.head_dim
    q_and_o = 2 * hidden * q_width / tp
    k_and_v = 2 * hidden * kv_width / tp
    feedforward = 3 * hidden * ffn / tp
    sharded = draft.layers * (2 * hidden * (q_width + kv_width) + 3 * hidden * ffn)
    weights = 2 * (draft.parameters - sharded + sharded / tp)

    def bf16(flops, traffic):
        return ops.op(flops, traffic, hw.bf16_tflops)

    feature_matrix = hidden * (draft.layers * hidden)
    feature_bytes = 2 * committed * draft.layers * hidden
    fusion = ops.group(bf16(2 * committed * feature_matrix, 2 * feature_matrix + feature_bytes))
    # K/V sees fresh target features and the block. Q and O see the block only.
    projections = bf16(
        2 * (query_tokens * q_and_o + (query_tokens + committed) * k_and_v),
        2 * (q_and_o + k_and_v) + 4 * query_tokens * hidden,
    )
    visible = min(context + queries, draft.window) if draft.window else context + queries
    cache_per_layer = 2 * 2 * local * visible * kv_width / tp
    scores = bf16(4 * query_tokens * visible * q_width / tp, cache_per_layer)
    mlp = bf16(2 * query_tokens * feedforward, 2 * feedforward + 4 * query_tokens * ffn / tp)
    collective = ops.tp(tp, 2 * query_tokens * hidden)
    layers = draft.layers * (ops.group(projections + scores) + ops.group(mlp) + 2 * collective)

    # Reuse the TP-sharded target vocabulary head, charging its read and compute
    # each round. Markov and confidence parameters are replicated per TP rank.
    head_matrix = hidden * vocab / tp
    logits_bytes = 4 * local * steps * vocab / tp
    head = ops.group(bf16(2 * local * steps * head_matrix, 2 * head_matrix + logits_bytes))
    if draft.markov_rank:
        rank = draft.markov_rank
        bias = bf16(2 * local * rank * vocab, 2 * rank * vocab + 2 * local * rank + 4 * local * vocab)
        head += steps * ops.group(bias)
    workspace = feature_bytes + max(logits_bytes, 4 * query_tokens * ffn / tp)
    return fusion + layers + head, weights / 1e9, draft.layers * cache_per_layer / 1e9, workspace / 1e9
