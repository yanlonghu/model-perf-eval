"""Offline normalization of source measurements and stage-level rental economics."""

import math


DAY_M = 86400 / 1_000_000
STATISTICS = ("mean", "p50", "p90", "p95", "p99")


def obj(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} 必须是对象")
    return value


def items(value, name):
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} 必须是非空数组")
    return value


def label(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 需要非空文字")
    return value.strip()


def num(value, name, *, low=0, high=None, include_low=False, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} 需要有限数值")
    if (value < low if include_low else value <= low) or (high is not None and value > high):
        raise ValueError(f"{name} 超出允许范围：{value}")
    if integer and not float(value).is_integer():
        raise ValueError(f"{name} 需要整数")
    return value


def choice(value, choices, name):
    if value not in choices:
        raise ValueError(f"{name} 可选值为 {', '.join(choices)}")
    return value


def latency(data, stage):
    """Measured TPOT/TTFT must have an explicit statistic."""
    if data is None:
        return None, None
    data = obj(data, "latency")
    name = "tpot_ms" if stage == "decode" else "ttft_ms"
    stat = data.get("stat")
    if stat == "median":
        stat = "p50"
    return num(data.get(name), name), choice(stat, STATISTICS, "stat")


def card_topology(sample, stage):
    scope = choice(sample.get("card_scope"), ("dedicated", "shared", "prefill_proxy"), "card_scope")
    if scope == "prefill_proxy" and stage != "prefill":
        raise ValueError("prefill_proxy 仅用于单次 Prefill 冷请求")
    cards = num(sample.get("cards"), "cards", integer=True)
    if "total_cards" in sample:
        total_cards = num(sample["total_cards"], "total_cards", integer=True)
        if cards > total_cards or (scope == "shared" and cards != total_cards):
            raise ValueError("cards 与 total_cards 不一致，共享模式须使用全部参与物理卡")
    return cards, scope


def normalize(sample, stage, cards, scope):
    obs = obj(sample.get("observed"), "observed")
    delay, stat = latency(obs.get("latency"), stage)
    rate_key = "system_output_tps" if stage == "decode" else "system_miss_input_tps"
    tokens_key = "output_tokens" if stage == "decode" else "miss_input_tokens"
    keys = {rate_key, tokens_key, "elapsed_s", "latency"}
    if stage == "decode":
        keys.update(("active_decode_requests", "step_ms"))
    unknown = set(obs) - keys
    if unknown:
        raise ValueError(f"observed 未知字段：{sorted(unknown)}")
    if "active_decode_requests" in obs:
        num(obs["active_decode_requests"], "active_decode_requests", integer=True)
    step_tpot = None
    if "step_ms" in obs or "accepted_tokens_per_step" in sample:
        if stage != "decode":
            raise ValueError("step_ms 和 accepted_tokens_per_step 仅用于 Decode")
        step_ms = num(obs.get("step_ms"), "observed.step_ms")
        accepted = num(sample.get("accepted_tokens_per_step"), "accepted_tokens_per_step")
        step_tpot = step_ms / accepted
    if (tokens_key in obs) != ("elapsed_s" in obs):
        raise ValueError(f"{tokens_key} 与 elapsed_s 必须成对填写（整轮总量及秒数）")
    if scope == "prefill_proxy" and (tokens_key not in obs or rate_key in obs):
        raise ValueError("prefill_proxy 需要冷请求的 miss_input_tokens 和 elapsed_s 作为唯一速率依据")
    timed = None
    if tokens_key in obs:
        timed = num(obs[tokens_key], tokens_key, integer=True) / num(obs["elapsed_s"], "elapsed_s")
    if rate_key in obs:
        system = num(obs[rate_key], rate_key)
        method = "原报系统吞吐 ÷ 参与卡数"
    elif timed is not None:
        system = timed
        method = "整轮计数 ÷ 墙钟秒数 ÷ 参与卡数"
    elif stage == "decode" and stat == "mean" and "active_decode_requests" in obs:
        system = obs["active_decode_requests"] * 1000 / delay
        method = "假定请求持续同时解码：活跃并发 × 1000 / 平均TPOT(ms) ÷ D卡数"
    elif step_tpot is not None and "active_decode_requests" in obs:
        system = obs["active_decode_requests"] * 1000 / step_tpot
        method = "持续活跃并发 × 每步假定有效输出 × 1000 ÷ 实测 Step(ms) ÷ 参与卡数"
    else:
        raise ValueError(
            f"需要 {rate_key} 或 {tokens_key} + elapsed_s。Decode 也支持用持续活跃并发结合原报平均 TPOT 或 Step 与每步有效输出换算"
        )
    return system / cards, delay, stat, method, step_tpot


def price_baskets(fin, stage):
    prices = obj(fin.get("prices"), "finance.prices")
    keys = ("output",) if stage == "decode" else ("miss_input", "hit_input")
    for key in keys:
        rate = obj(prices.get(key), "prices." + key)
        for period in ("busy", "idle"):
            num(rate.get(period), f"prices.{key}.{period}", include_low=True)
    baskets = [("忙价", 1.0), ("闲价", 0.0)]
    if "busy_token_share" in fin:
        baskets.append(
            ("混合", num(fin["busy_token_share"], "busy_token_share", include_low=True, high=1))
        )
    return [
        (period, {key: prices[key]["busy"] * share + prices[key]["idle"] * (1 - share) for key in keys})
        for period, share in baskets
    ]


def daily_rows(common, rate, stage, hit, rents, utilization, baskets):
    # 'rate' is generated output for decode, processed cache misses for prefill.
    work_m = rate * DAY_M * utilization
    hit_ratio = hit / (1 - hit)
    hit_m = work_m * hit_ratio
    total_m = work_m + hit_m
    for period, tariff in baskets:
        unit_revenue = (
            tariff["output"]
            if stage == "decode"
            else tariff["miss_input"] + hit_ratio * tariff["hit_input"]
        )
        revenue = work_m * unit_revenue
        for rent in rents:
            yield {
                **common,
                "计价": period,
                "输入命中率": hit if stage == "prefill" else None,
                "全天可售利用率": utilization,
                "租金(元/卡日)": rent,
                "8卡30天租金(元)": rent * 240,
                "输出售价(元/M)": tariff.get("output"),
                "未命中输入售价(元/M)": tariff.get("miss_input"),
                "命中输入售价(元/M)": tariff.get("hit_input"),
                "加权售价(元/M计费token)": unit_revenue / (1 + hit_ratio),
                "日输出(M/卡)": work_m if stage == "decode" else None,
                "日未命中输入(M/卡)": work_m if stage == "prefill" else None,
                "日命中输入(M/卡)": hit_m if stage == "prefill" else None,
                "每日计费token(M/卡)": total_m,
                "每M计费token租金(元)": rent / total_m,
                "每M未命中输入租金(元)": rent / work_m if stage == "prefill" else None,
                "日收入(元/卡)": revenue,
                "日盈亏(元/卡)": revenue - rent,
                "保本日租(元/卡)": revenue,
                "保本8卡月租(元)": revenue * 240,
                "保本处理吞吐(token/s/卡)": rent / (unit_revenue * DAY_M * utilization)
                if unit_revenue
                else None,
                "保本可售利用率": rent / (rate * unit_revenue * DAY_M) if unit_revenue else None,
            }


def scenarios_for(sample):
    scenarios = [("基线", 1.0)]
    custom = sample.get("scenarios", [])
    if not isinstance(custom, list):
        raise ValueError("scenarios 必须是数组")
    for scenario in custom:
        obj(scenario, "scenario")
        name = label(scenario.get("name"), "scenario.name")
        if any(seen == name for seen, _ in scenarios):
            raise ValueError(f"重复情景：{name}")
        multiplier = num(scenario.get("throughput_multiplier"), "throughput_multiplier")
        scenarios.append((name, multiplier))
    return scenarios


def evaluate(config: dict) -> dict:
    obj(config, "config")
    choice(config.get("kind"), ("measured",), "kind")
    title = label(config.get("title"), "title")
    stage = choice(config.get("stage"), ("decode", "prefill"), "stage")
    metric = "TPOT" if stage == "decode" else "TTFT"
    fin = obj(config.get("finance"), "finance")
    utilization = num(fin.get("utilization"), "utilization", high=1)
    rents = [
        num(r, "rents_per_card_day") for r in items(fin.get("rents_per_card_day"), "rents_per_card_day")
    ]
    baskets = price_baskets(fin, stage)
    hits = [0.0]
    if stage == "prefill":
        hits = [
            num(h, "hit_rates", include_low=True, high=1)
            for h in items(config.get("hit_rates", [0]), "hit_rates")
        ]
        if any(h == 1 for h in hits):
            raise ValueError("固定未命中吞吐模型要求命中率小于1")
        if any(hits):
            choice(config.get("cache_model"), ("zero_hit_overhead",), "cache_model")
    elif "hit_rates" in config or "cache_model" in config:
        raise ValueError("hit_rates/cache_model 仅对 Prefill 输入计费生效")
    sla_ms, sla_stat = latency(config.get("latency_target"), stage)
    observations, rates, economics = [], [], []
    notes = [
        "价格与租金采用配置给定币种（示例为人民币）。忙/闲价格分别套用于全天可售产出；混合价按所售 token 占比加权。",
        "8卡月租按30日折算。每日盈亏只归集指定阶段的租金和对应token收入。保本利用率超过1表示给定吞吐和售价下持续售满仍不足以回本。",
    ]
    if "price_basis" in fin:
        notes.append(label(fin["price_basis"], "finance.price_basis"))
    if stage == "prefill" and any(hits):
        notes.append(
            "缓存外推假设：未命中吞吐固定，命中处理开销为零。日命中量=日未命中量×h/(1−h)。高命中场景中的持续吞吐、序列长度和TTFT需要另测。"
        )
    seen = set()
    for sample in items(config.get("samples"), "samples"):
        obj(sample, "sample")
        name = label(sample.get("name"), "sample.name")
        if name in seen:
            raise ValueError(f"重复样本名：{name}")
        seen.add(name)
        origin = label(sample.get("source"), "sample.source")
        conditions = label(sample.get("conditions"), "sample.conditions")
        cards, scope = card_topology(sample, stage)
        record = {
            "样本": name,
            "证据类型": label(sample.get("evidence", "用户录入"), "evidence"),
            "来源": origin,
            "条件": conditions,
            "参与卡数": cards,
            "整机卡数": sample.get("total_cards"),
            "卡数依据": sample.get("card_basis"),
            "卡口径": scope,
        }
        if choice(sample.get("status", "measured"), ("measured", "pending"), "status") == "pending":
            if (
                sample.get("observed")
                or sample.get("reference")
                or "accepted_tokens_per_step" in sample
                or sample.get("scenarios")
            ):
                raise ValueError("待测点不能填写测量值、原表数值或优化情景")
            observations.append({**record, "记录状态": "待测"})
            continue
        rate, delay, stat, method, step_tpot = normalize(sample, stage, cards, scope)
        obs = sample["observed"]
        if step_tpot is not None:
            record.update(
                {
                    "实测Step(ms)": obs["step_ms"],
                    "假设每步有效输出(token/请求)": sample["accepted_tokens_per_step"],
                }
            )
        if "reference" in sample:
            reference = obj(sample["reference"], "reference")
            fields = {
                "normalized_tpot_ms": "原表折算TPOT(ms)",
                "cost_cny_per_m_output": "原表每M输出成本(元)",
            }
            if stage != "decode" or set(reference) - fields.keys():
                raise ValueError("reference 仅支持 Decode 原表折算 TPOT 与每M输出成本")
            record.update({fields[k]: num(v, "reference." + k) for k, v in reference.items()})
        observations.append(
            {
                **record,
                "系统原报吞吐(token/s)": obs.get("system_output_tps", obs.get("system_miss_input_tps")),
                "整轮原报token数": obs.get("output_tokens", obs.get("miss_input_tokens")),
                "整轮墙钟(s)": obs.get("elapsed_s"),
                "假定持续同时解码请求数": obs.get("active_decode_requests"),
                f"原报{metric}(ms)": delay,
                "统计量": stat,
            }
        )
        for case, multiplier in scenarios_for(sample):
            assumed = case != "基线"
            common = {"样本": name, "情景": case}
            projected_rate = rate * multiplier
            if sla_ms is None:
                status = "未指定目标"
            elif assumed:
                status = "优化假设，延迟需重测"
            elif step_tpot is not None and delay is None:
                status = "仅有Step折算，缺少实测延迟统计"
            elif delay is None or stat != sla_stat:
                status = "缺少同统计口径的延迟"
            else:
                status = "该样本达到目标" if delay <= sla_ms else "该样本超出目标"
            rates.append(
                {
                    **common,
                    **(
                        {"该情景推导TPOT(ms)": None if assumed else step_tpot}
                        if step_tpot is not None
                        else {}
                    ),
                    "吞吐来源": "基线单卡吞吐 × 假设倍率" if assumed else method,
                    "倍率": multiplier,
                    "每卡处理吞吐(token/s)": projected_rate,
                    f"{metric}目标(ms)": sla_ms,
                    "目标统计量": sla_stat,
                    f"该情景实测{metric}(ms)": None if assumed else delay,
                    "样本目标判断": status,
                    "卡口径": scope,
                }
            )
            if scope == "shared":
                continue
            for hit in hits:
                economics.extend(
                    daily_rows(common, projected_rate, stage, hit, rents, utilization, baskets)
                )
    if any(row["卡口径"] == "shared" for row in observations):
        notes.append("共享P/D卡只展示参与卡均吞吐。独立阶段租金需要可归属的物理卡数。")
    if any(row["卡口径"] == "prefill_proxy" for row in observations):
        notes.append(
            "Prefill代理样本按整轮冷请求HTTP耗时除参与卡数，并将卡折算为P卡能力。持续饱和吞吐需独立验证。"
        )
    pending = sum(row.get("记录状态") == "待测" for row in observations)
    summary = {
        "评估阶段": stage,
        "样本数": len(observations),
        "性能情景数": len(rates),
        "可售利用率": utilization,
    }
    if pending:
        summary["待测点数"] = pending
    if any("实测Step(ms)" in row for row in observations):
        notes.append(
            "Step 归一化：每步毫秒数除以假定每请求有效输出。服务端归一值与用户流式到达间隔的 mean/p99 属于不同指标。"
        )
    return {
        "title": title,
        "summary": summary,
        "tables": {"原始记录": observations, "单卡归一与延迟目标": rates, "租金与保本": economics},
        "notes": notes,
    }
