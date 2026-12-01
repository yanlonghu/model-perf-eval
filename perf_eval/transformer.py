"""Conventional causal decoder with GQA, dense SwiGLU or routed experts."""

from .pipeline import positive


def evaluate(cfg):
    m, w, h = cfg["model"], cfg["workload"], cfg["hardware"]
    layers, hidden, heads, kv, dim, ff, vocab, experts, k = (
        positive(m, key, integer=True)
        for key in (
            "layers",
            "hidden",
            "heads",
            "kv_heads",
            "head_dim",
            "ffn_hidden",
            "vocab",
            "experts",
            "active_experts",
        )
    )
    tp, batch, ctx = (positive(w, key, integer=True) for key in ("tp", "batch", "context"))
    if heads % kv or heads % tp or kv % tp or ff % tp or k > experts:
        raise ValueError(
            "Q头数须为KV头数的整数倍，Q/KV头数与FFN宽度须为TP的整数倍，激活专家数不能超过总专家数"
        )
    if w["stage"] not in ("decode", "prefill"):
        raise ValueError("stage 应为 decode 或 prefill")
    prefill = w["stage"] == "prefill"
    weight, act, cache = (positive(m, key) for key in ("weight_bytes", "activation_bytes", "kv_bytes"))
    tied = m["tied_embeddings"]
    if type(tied) is not bool:
        raise ValueError("tied_embeddings 须为布尔值")
    window = positive(w, "attention_window", integer=True, zero=True) or ctx
    t = batch * (ctx if prefill else 1)
    selected = min(window, ctx)
    visits = (
        batch * (selected * (selected + 1) / 2 + (ctx - selected) * selected)
        if prefill
        else batch * selected
    )
    tile = positive(w, "prefill_query_tile", integer=True) if "prefill_query_tile" in w else 1
    # Each causal query tile reads the union of its visible KV positions from HBM once.
    blocks = (ctx + tile - 1) // tile
    ends = tile * (blocks - 1) * blocks // 2 + ctx
    first_nonzero = min(blocks, (selected - 1 + tile - 1) // tile)
    count = blocks - first_nonzero
    starts = tile * (first_nonzero + blocks - 1) * count // 2 - (selected - 1) * count
    reads = batch * (ends - starts) if prefill else visits
    flops_rate = positive(h, "effective_tflops") * 1e12
    bw = positive(h, "effective_hbm_gbs") * 1e9
    net = positive(h, "effective_tp_gbs") * 1e9
    floor = positive(h, "module_floor_us", zero=True)
    startup = positive(h, "collective_startup_us", zero=True)
    overlap = positive(h, "compute_memory_overlap", zero=True)
    usable = positive(h, "hbm_budget_fraction")
    if overlap > 1 or usable > 1:
        raise ValueError("重叠比例与显存预算比例不能大于1")
    # Attention and MLP matrices are sharded by TP; router and vocabulary are replicated.
    qkv = hidden * (heads + 2 * kv) * dim / tp
    out = hidden * heads * dim / tp
    expert_w = 3 * hidden * ff / tp
    router_w = hidden * experts if experts > 1 else 0
    layer_w = qkv + out + expert_w * experts + router_w
    head_w = hidden * vocab
    weights_gb = (layers * layer_w + head_w * (1 if tied else 2)) * weight / 1e9
    kv_gb = 2 * layers * batch * ctx * kv * dim * cache / tp / 1e9
    scratch = positive(w, "workspace_gb", zero=True)
    mem = weights_gb + kv_gb + scratch
    cap = positive(h, "hbm_gb") * usable
    details = []

    def module(name, count, f, b, *, network_bytes=0, collective=False):
        comp = f / flops_rate * 1e6
        ram = b / bw * 1e6
        comm = (startup + network_bytes / net * 1e6) if collective else 0
        duration = comm if collective else max(floor, comp + ram - overlap * min(comp, ram))
        details.append(
            {
                "组件": name,
                "次数": count,
                "每次FLOPs/卡": f,
                "每次HBM字节/卡": b,
                "每次网络字节/卡": network_bytes,
                "计算_us": comp,
                "访存_us": ram,
                "通信_us": comm,
                "单次_us": duration,
                "合计_ms": count * duration / 1000,
            }
        )

    module(
        "QKV投影", layers, 2 * t * qkv, qkv * weight + t * (hidden + (heads + 2 * kv) * dim / tp) * act
    )
    # One new cache write per token. Read traffic is shared within each query tile.
    module(
        "因果注意力",
        layers,
        4 * visits * heads * dim / tp,
        (reads + t) * 2 * kv * dim / tp * cache + 2 * t * heads * dim / tp * act,
    )
    module("输出投影", layers, 2 * t * out, out * weight + t * (hidden + heads * dim / tp) * act)
    if router_w:
        module("MoE路由", layers, 2 * t * router_w, router_w * weight + t * (hidden + experts) * act)
    active = experts * (1 - (1 - k / experts) ** t) if experts > 1 else 1
    module(
        "SwiGLU FFN",
        layers,
        2 * t * k * expert_w,
        expert_w * active * weight + t * k * (2 * hidden + 4 * ff / tp) * act,
    )
    if tp > 1:
        module(
            "TP AllReduce",
            2 * layers,
            0,
            0,
            network_bytes=2 * (tp - 1) / tp * t * hidden * act,
            collective=True,
        )
    module("末位置词表投影", 1, 2 * batch * head_w, head_w * weight + batch * (hidden + vocab) * act)
    ms = sum(row["合计_ms"] for row in details)
    total = t * 1000 / ms
    return {
        "title": cfg["title"],
        "summary": {
            "阶段": w["stage"],
            "物理卡数": tp,
            "显存可行": mem <= cap,
            "显存需求_GB/卡": mem,
            "单步或整批_ms": ms,
            "输入或输出token/s/卡": total / tp if mem <= cap else None,
            "TPOT_ms": ms if not prefill and mem <= cap else None,
        },
        "tables": {
            "按层组件": details,
            "显存": [
                {"权重_GB/卡": weights_gb, "KV_GB/卡": kv_gb, "工作区_GB/卡": scratch, "预算_GB/卡": cap}
            ],
            "关键维度": [
                {"矩阵": "QKV", "输入维": hidden, "输出维/卡": (heads + 2 * kv) * dim / tp},
                {"矩阵": "O", "输入维": heads * dim / tp, "输出维/卡": hidden},
                {"矩阵": "单专家gate/up", "输入维": hidden, "输出维/卡": ff / tp},
                {"矩阵": "单专家down", "输入维": ff / tp, "输出维/卡": hidden},
                {"矩阵": "词表投影", "输入维": hidden, "输出维/卡": vocab},
            ],
        },
        "notes": [
            "理论估算。单TP组、每卡一rank、EP=1，batch为全组请求数。每个稠密矩阵乘按2MNK计；一次Decode每请求生成1个token。",
            "单算子时间=max(延迟下限,计算时间+访存时间−重叠率×较小值)。TP AllReduce取每次启动加环算法传输时间。",
            "Prefill估算一批完整冷输入，稀疏窗口按因果可见位置计。KV按全上下文预留；prefill_query_tile 为共享一次KV读取的查询数，1表示每个查询单独从HBM读KV。",
            "MoE权重读取按均匀独立top-k路由的期望专家数。词表头复制且只计算每个请求末位置。工作区按输入预留。",
            "小算子、负载不均衡、服务调度和通信竞争可用实机剖析补充。",
            str(cfg.get("source", "用户输入")),
        ],
    }
