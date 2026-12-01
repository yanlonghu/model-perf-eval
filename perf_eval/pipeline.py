"""Disaggregated serving at steady state, with explicitly attributed costs."""

import math


def positive(cfg, key, *, integer=False, zero=False):
    v = cfg[key]
    if type(v) not in (int, float) or not math.isfinite(v) or v < 0 or (not zero and v == 0):
        raise ValueError(f"{key} 须为有效{'非负' if zero else '正'}数")
    if integer and type(v) is not int:
        raise ValueError(f"{key} 须为整数")
    return v


def evaluate(cfg):
    p, d, link = cfg["prefill"], cfg["decode"], cfg["kv_link"]
    input_len = positive(cfg, "input_tokens", integer=True)
    output_len = positive(cfg, "output_tokens", integer=True)
    hit = positive(cfg, "input_cache_hit_rate", zero=True)
    u = positive(cfg, "saleable_utilization")
    first = cfg["first_token_by_prefill"]
    if type(first) is not bool or hit > 1 or u > 1:
        raise ValueError("首token归属须为布尔值，利用率和命中率应在0至1之间")
    if p["throughput_basis"] not in ("total_input", "uncached_input"):
        raise ValueError("P吞吐口径选total_input或uncached_input")
    pt = positive(p, "input_tps_per_card")
    dt = positive(d, "output_tps_per_card")
    pc = positive(p, "cards", integer=True)
    dc = positive(d, "cards", integer=True)
    transfer_gb = positive(link, "gb_per_request", zero=True)
    eff_bw = positive(link, "effective_gb_per_second")
    p_work = input_len * (1 - hit) if p["throughput_basis"] == "uncached_input" else input_len
    if first:
        p_work = max(1, p_work)  # A KV-only prefix cache still needs logits for the first output.
    d_work = output_len - int(first)
    caps = {}
    for k, work, rate in (
        ("Prefill", p_work, pt * pc),
        ("KV传输", transfer_gb, eff_bw),
        ("Decode", d_work, dt * dc),
    ):
        if work:
            caps[k] = rate / work
    if not caps:
        raise ValueError("三个阶段每请求工作量均为0，无法确定吞吐")
    bottleneck = min(caps, key=caps.get)
    qps = caps[bottleneck]
    daily_requests = qps * 86400 * u
    rent = pc * positive(p, "rent_per_card_day", zero=True) + dc * positive(
        d, "rent_per_card_day", zero=True
    )
    out_m = daily_requests * output_len / 1e6
    in_m = daily_requests * input_len / 1e6
    rows = []
    if not isinstance(cfg["tariffs"], dict) or not cfg["tariffs"]:
        raise ValueError("至少需要一个售价情景")
    for label, price in cfg["tariffs"].items():
        amount = in_m * (
            (1 - hit) * positive(price, "input_miss_per_m", zero=True)
            + hit * positive(price, "input_hit_per_m", zero=True)
        )
        output = out_m * positive(price, "output_per_m", zero=True)
        rev = amount + output
        rows.append(
            {
                "计价情景": label,
                "日输入收入_元": amount,
                "日输出收入_元": output,
                "两池日租_元": rent,
                "每日收支_元": rev - rent,
                "保本可售利用率": (rent / (rev / u) if rev > 0 else None),
            }
        )
    return {
        "title": cfg["title"],
        "summary": {
            "瓶颈": bottleneck,
            "稳态请求每秒": qps,
            "计费输出token/s": qps * output_len,
            "全天请求数": daily_requests,
            "每日输出_Mtoken": out_m,
            "两池日租_元": rent,
        },
        "tables": {
            "每阶段请求容量": [
                {"阶段": k, "容量_requests/s": caps.get(k), "每请求工作量": work, "工作量单位": unit}
                for k, work, unit in (
                    ("Prefill", p_work, p["throughput_basis"] + " token"),
                    ("KV传输", transfer_gb, "GB"),
                    ("Decode", d_work, "output token"),
                )
            ],
            "收支情景": rows,
        },
        "notes": [
            "各池与跨池KV链路可流水并发。稳态容量取三段请求率最小值。排队时间、首token延迟和尾延迟需服务测量。",
            "若首token由P生成，D每请求生成输出长度减1个token。计费收入覆盖全部输入、输出，支出仅含两池卡租金。",
            "KV使用每请求实际跨池传输的十进制GB。选uncached_input时，按未命中token估算P工作量；P生成首token时，KV全命中仍计1个末位置。命中缓存的读取开销需实测。",
            str(cfg.get("source", "用户输入")),
        ],
    }
