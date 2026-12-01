"""Apply attributed per-card rental economics to feasible theoretical decode points."""

from .measured import daily_rows, items, label, num, obj


def attach_decode_costs(report, scenario):
    """Append cost and tariff tables to a theory report and return the same report."""
    scenario = obj(scenario, "economics")
    utilization = num(scenario.get("utilization"), "economics.utilization", high=1)
    rents = [
        num(v, "rents_per_card_day")
        for v in items(scenario.get("rents_per_card_day"), "rents_per_card_day")
    ]
    if len(set(rents)) != len(rents):
        raise ValueError("rents_per_card_day 含重复日租")
    snapshot = label(scenario.get("as_of"), "economics.as_of")
    tariffs = []
    bases = []
    names = set()
    for spec in items(scenario.get("tariffs"), "economics.tariffs"):
        obj(spec, "tariffs[]")
        name = label(spec.get("name"), "tariffs.name")
        if name in names:
            raise ValueError(f"重复售价情景 {name}")
        names.add(name)
        busy = num(spec.get("busy"), "tariffs.busy", include_low=True)
        idle = num(spec.get("idle"), "tariffs.idle", include_low=True)
        bases.append(
            {
                "售价情景": name,
                "依据日期": snapshot,
                "忙时(元/M输出)": busy,
                "闲时(元/M输出)": idle,
                "口径": label(spec.get("basis"), "tariffs.basis"),
                "原始来源": label(spec.get("source"), "tariffs.source"),
            }
        )
        tariffs.extend([(name + " · 忙价", {"output": busy}), (name + " · 闲价", {"output": idle})])

    chosen = report["summary"]
    points = [("所选并发", None, chosen)] if chosen["memory_feasible"] else []
    for row in report["tables"]["按TPOT筛选"]:
        if row["tokens_per_s_per_card"] is not None:
            points.append(("门限内最高单卡吞吐", row["strict_tpot_lt_ms"], row))

    costs = []
    for description, limit, point in points:
        common = {
            "评估点": description,
            "严格TPOT门限(ms)": limit,
            "单卡并发": point["requests_per_card"],
            "理论TPOT(ms)": point["tpot_ms"],
            "理论输出(token/s/卡)": point["tokens_per_s_per_card"],
        }
        rows = daily_rows(
            common, point["tokens_per_s_per_card"], "decode", 0, rents, utilization, tariffs
        )
        for row in rows:
            costs.append(
                {
                    **common,
                    "售价情景": row["计价"],
                    "输出售价(元/M)": row["输出售价(元/M)"],
                    "全天可售利用率": utilization,
                    "日输出(M/卡)": row["日输出(M/卡)"],
                    "租金(元/卡日)": row["租金(元/卡日)"],
                    "8卡30天租金(元)": row["8卡30天租金(元)"],
                    "每M输出租金成本(元)": row["每M计费token租金(元)"],
                    "售价减租金成本(元/M)": row["输出售价(元/M)"] - row["每M计费token租金(元)"],
                    "日收入(元/卡)": row["日收入(元/卡)"],
                    "日盈亏(元/卡)": row["日盈亏(元/卡)"],
                    "保本日租(元/卡)": row["保本日租(元/卡)"],
                    "保本8卡月租(元)": row["保本8卡月租(元)"],
                    "保本输出(token/s/卡)": row["保本处理吞吐(token/s/卡)"],
                    "保本可售利用率": row["保本可售利用率"],
                }
            )
    report["tables"]["Decode租金收支"] = costs
    report["tables"]["输出售价依据"] = bases
    report["notes"].append(
        "成本按单张 Decode 卡核算。日销售输出=理论卡吞吐×86,400×可售利用率。每日盈亏仅扣除卡租，忙价、闲价分别将全部可售输出按对应单价计价。"
    )
    return report
