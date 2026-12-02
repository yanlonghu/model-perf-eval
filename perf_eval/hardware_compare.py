"""Compare hardware plans at a common load and service-level objective."""

from html import escape

from .chart_axes import batch_size_label, linear_ticks, tick_label
from .execution_options import ACCEPTANCE_MODES, EVIDENCE_LABELS, QUANTIZATIONS
from .frontier_plot import COLORS, SHAPES, marker

WINNERS = "逐 batch 最优配置"
PLANS = "硬件方案对比"
CONDITIONS = (
    "model",
    "stage",
    "context_tokens",
    "shared_prefix_tokens",
    "speculation",
    "acceptance",
    "acceptance_mode",
    "draft_steps",
    "utilization",
    "memory_budget_fraction",
    "latency_target_ms",
)


def attach_hardware_comparison(report):
    variants = report["variants"]
    if any(v["meta"]["engine"] != "optimizer" for v in variants):
        return

    def workload(v):
        return (
            [v["summary"][key] for key in CONDITIONS],
            [row["batch_per_card"] for row in v["tables"][WINNERS]],
        )

    baseline = workload(variants[0])
    if any(workload(v) != baseline for v in variants[1:]):
        return
    first = variants[0]["summary"]
    target = first["latency_target_ms"]
    rows = []
    for index, variant in enumerate(variants, 1):
        s = variant["summary"]
        scan = variant["tables"][WINNERS]
        recommended = variant["tables"]["扫描范围内的推荐运行点"]
        criterion = "扫描范围内最高吞吐" if target is None else "时延达标的最高吞吐"
        point = next((r for r in recommended if r["选择依据"] == criterion), {})
        if point:
            status = "达标" if target is not None else "可行"
        elif any(r["status"] == "ok" for r in scan):
            status = "未达延迟目标"
        elif all(r["status"] == "out_of_memory" for r in scan):
            status = "显存不足"
        else:
            status = "无可行切分"
        row = {
            key: s[key]
            for key in (
                "hardware",
                "cards",
                "quantization",
                "mega_kernel",
                "monthly_rent_8_cards",
            )
        }
        row.update(
            {
                key: point.get(key)
                for key in (
                    "batch_per_card",
                    "global_batch",
                    "latency_ms",
                    "tokens_per_s_per_card",
                    "cost_cny_per_mtoken",
                    "user_tokens_per_s",
                    "daily_mtokens_per_card",
                    "ep",
                    "tp",
                    "dp",
                    "replicas",
                    "quantization_resolved",
                    "mega_kernel_resolved",
                    "evidence",
                    "source",
                )
            }
        )
        row.update(plan=f"{index} · {s['hardware']} × {s['cards']}", status=status)
        cost = row["cost_cny_per_mtoken"]
        row["tokens_per_yuan"] = 1_000_000 / cost if cost else None
        rows.append(row)

    report["title"] = "硬件性能与性价比对比"
    report["summary"].update({key: first[key] for key in CONDITIONS})
    report["summary"]["model_name"] = first["model_name"]
    report["tables"] = {PLANS: rows, **report["tables"]}
    report["notes"].append(
        "同负载逐组搜索切分。汇总取扫描范围内满足时延目标的单卡最高吞吐点。成本按各组八卡月租和共同可售利用率折算，未报价的方案仅比较性能。"
    )


def num(value, digits=2):
    if value is None:
        return "—"
    if value and abs(value) < 10**-digits:
        return f"{value:.3g}"
    return f"{value:,.{digits}f}".rstrip("0").rstrip(".") if digits else f"{value:,.0f}"


def style(index):
    return COLORS[index % len(COLORS)], SHAPES[
        (index + index // len(COLORS)) % len(SHAPES)
    ]


def symbol(index):
    color, shape = style(index)
    return f'<svg aria-hidden="true" width="15" height="15" viewBox="0 0 15 15">{marker(shape, 7.5, 7.5, 4.3, color)}</svg>'


def plot(groups, decode, cost, target):
    unit = "输出" if decode else "输入"
    xkey = "user_tokens_per_s" if decode else "ttft_ms"
    ykey = "cost_cny_per_mtoken" if cost else "tokens_per_s_per_card"
    xlabel = (
        "单用户输出速度（token/s/用户）" if decode else "首 token 计算延迟 TTFT（ms）"
    )
    ylabel = f"元/百万{unit} token" if cost else f"{unit} token/s/卡"
    title = "每百万 token 的租金成本" if cost else "单卡吞吐"
    all_x = [p[xkey] for _, scan in groups for p in scan if p["status"] == "ok"]
    all_y = [p[ykey] for _, scan in groups for p in scan if p.get(ykey) is not None]
    heading = f'<section class="hc-box"><h3>{title}</h3>'
    if not all_y:
        msg = (
            "填写八卡月租后，可查看可行运行点的成本曲线。"
            if cost and all_x
            else "当前扫描没有显存可行的运行点。"
        )
        return heading + f"<p>{msg}</p></section>"
    xt = linear_ticks(min(all_x), max(all_x), speed_axis=decode)
    yt = linear_ticks(0, max(all_y))
    left, right, top, bottom = 77, 622, 36, 225

    def x(v):
        return left + (v - xt[0]) / (xt[-1] - xt[0]) * (right - left)

    def y(v):
        return bottom - v / yt[-1] * (bottom - top)

    drawing = [f'<text x="{left}" y="18">{ylabel}</text>']
    for tick in yt:
        yp = y(tick)
        drawing.append(
            f'<path d="M{left},{yp:.2f}H{right}" stroke="#dce3e7"/><text x="{left - 9}" y="{yp + 4:.2f}" text-anchor="end">{tick_label(tick)}</text>'
        )
    for tick in xt:
        xp = x(tick)
        drawing.append(
            f'<path d="M{xp:.2f},{top}V{bottom}" stroke="#e9edef"/><text x="{xp:.2f}" y="{bottom + 19}" text-anchor="middle">{tick_label(tick)}</text>'
        )
    drawing.append(
        f'<text x="{(left + right) / 2}" y="{bottom + 46}" text-anchor="middle">{xlabel}</text>'
    )
    if target is not None:
        threshold = 1000 / target if decode else target
        if xt[0] <= threshold <= xt[-1]:
            xp = x(threshold)
            drawing.append(
                f'<path d="M{xp:.2f},{top}V{bottom}" stroke="#4b5660" stroke-width="1.6" stroke-dasharray="5 4"><title>延迟目标 {num(target)} ms</title></path>'
            )
    legend, labels, label_positions = [], [], []
    for i, (plan, scan) in enumerate(groups):
        color, shape = style(i)
        segments, coords, marks = [], [], []
        valid = [p for p in scan if p["status"] == "ok" and p.get(ykey) is not None]
        for p in scan:
            if p["status"] != "ok" or p.get(ykey) is None:
                if coords:
                    segments.append(coords)
                    coords = []
                continue
            xp, yp = x(p[xkey]), y(p[ykey])
            coords.append(f"{xp:.2f},{yp:.2f}")
            tip = (
                f"{plan['plan']} · {batch_size_label(p['batch_per_card'])} · {num(p['latency_ms'], 3)} ms · "
                f"{num(p[ykey], 4)} {ylabel} · EP{p['ep']}/TP{p['tp']}/DP{p['dp']} · "
                + EVIDENCE_LABELS.get(p.get("evidence"), "解析估算")
            )
            if p is valid[0] or p is valid[-1]:
                label = batch_size_label(p["batch_per_card"])
                width = len(label) * 6.1
                tx = min(right - width, max(left, xp + 4))
                ty = max(top + 10, yp - 7)
                if all(
                    abs(ty - ly) >= 13 or tx + width + 3 <= lx or tx >= lx + lw + 3
                    for lx, ly, lw in label_positions
                ):
                    labels.append(
                        f'<text x="{tx:.2f}" y="{ty:.2f}" fill="{color}" font-size="10" stroke="white" stroke-width="2.5" paint-order="stroke">{label}</text>'
                    )
                    label_positions.append((tx, ty, width))
            marks.append(
                f"<g><title>{escape(tip)}</title>{marker(shape, xp, yp, 3.7, color)}</g>"
            )
        if coords:
            segments.append(coords)
        if marks:
            lines = "".join(
                f'<polyline points="{" ".join(seg)}" fill="none" stroke="{color}" stroke-width="2.4"/>'
                for seg in segments
            )
            drawing.append(f'<g data-plan="{i + 1}">{lines}{"".join(marks)}</g>')
            legend.append(f"<span>{symbol(i)}{escape(plan['plan'])}</span>")
    drawing.extend(labels)
    svg = f'<svg class="hc-plot" viewBox="0 0 655 280" role="img" aria-label="{title}，{xlabel}，{ylabel}">{"".join(drawing)}</svg>'
    return heading + svg + f'<div class="hc-legend">{"".join(legend)}</div></section>'


CSS = """
[data-hardware-comparison]{font:14px/1.55 "Microsoft YaHei",system-ui,sans-serif;color:#22343d}
[data-hardware-comparison] h3{font-size:16px;margin:0 0 8px}
[data-hardware-comparison] p{color:#566670;font-size:13px;line-height:1.6;margin:5px 0 9px}
.hc-box{background:#fff;border:1px solid #dbe2e5;border-radius:8px;padding:14px 16px;margin:0 0 12px;min-width:0}
.hc-charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,400px),1fr));gap:0 12px}
.hc-plot{width:100%;height:auto;display:block;font:12px system-ui,sans-serif;fill:#4a5964}
.hc-legend{display:flex;gap:4px 14px;flex-wrap:wrap;font-size:12px}.hc-legend span,.hc-name{display:inline-flex;gap:5px;align-items:center}
.hc-scroll{overflow:auto}.hc-scroll table{width:100%;border-collapse:collapse;font-size:13px;white-space:nowrap}
.hc-scroll th,.hc-scroll td{padding:6px 9px;border-bottom:1px solid #e5eaec;text-align:right;min-width:0}
.hc-scroll th{background:#f3f6f7;color:#4b606b}.hc-scroll th:first-child,.hc-scroll td:first-child{text-align:left}
.hc-scroll .hc-win{font-weight:700;color:#08705d}.hc-box summary{cursor:pointer;font-weight:600}
"""


def render_comparison(report):
    if PLANS not in report["tables"]:
        return ""
    s = report["summary"]
    decode = s["stage"] == "decode"
    latency, unit = ("TPOT", "输出") if decode else ("TTFT", "输入")
    target = s["latency_target_ms"]
    groups = [
        (p, v["tables"][WINNERS])
        for p, v in zip(report["tables"][PLANS], report["variants"])
    ]
    speed = max(
        (
            p["tokens_per_s_per_card"]
            for p, _ in groups
            if p["tokens_per_s_per_card"] is not None
        ),
        default=None,
    )
    cheapest = min(
        (
            p["cost_cny_per_mtoken"]
            for p, _ in groups
            if p["cost_cny_per_mtoken"] is not None
        ),
        default=None,
    )
    headers = [
        "硬件方案",
        f"{unit} token/s/卡",
        f"元/百万{unit} token",
        f"{unit} token/元",
        f"{latency}（ms）",
        "单卡 batch",
        "八卡月租（元）",
        "预测依据",
        "状态",
    ]
    body, detail = [], []
    for i, (p, scan) in enumerate(groups):
        name = f'<span class="hc-name">{symbol(i)}{escape(p["plan"])}</span>'
        price = p["monthly_rent_8_cards"]
        evidence = (
            EVIDENCE_LABELS.get(p.get("evidence"), "解析估算")
            if p["latency_ms"] is not None
            else "—"
        )
        tps, cost = p["tokens_per_s_per_card"], p["cost_cny_per_mtoken"]
        top = ' class="hc-win"' if speed is not None and tps == speed else ""
        low = ' class="hc-win"' if cheapest is not None and cost == cheapest else ""
        batch_label = (
            tick_label(p["batch_per_card"]) if p["batch_per_card"] is not None else "—"
        )
        body.append(
            f"<tr><td>{name}</td><td{top}>{num(tps)}</td><td{low}>{num(cost, 4)}</td>"
            f"<td>{num(p['tokens_per_yuan'], 0)}</td><td>{num(p['latency_ms'], 3)}</td>"
            f"<td>{batch_label}</td><td>{num(price) if price is not None else '未填写'}</td>"
            f"<td>{evidence}</td><td>{p['status']}</td></tr>"
        )
        for point in scan:
            feasible = point["status"] == "ok"
            state = {
                "ok": "可行",
                "out_of_memory": "显存不足",
                "no_layout": "无可行切分",
            }[point["status"]]
            if feasible and target is not None:
                state = "达标" if point["slo_met"] else "未达延迟目标"
            method = (
                EVIDENCE_LABELS.get(point.get("evidence"), "解析估算")
                if feasible
                else "—"
            )
            raw_q = point.get("quantization_resolved") or p["quantization"]
            quant = QUANTIZATIONS.get(raw_q, raw_q).split(" · ")[0]
            layout = (
                f"EP{point['ep']}/TP{point['tp']}/DP{point['dp']} × {point['replicas']}"
                if feasible
                else "—"
            )
            mega = point.get("mega_kernel_resolved") or p["mega_kernel"]
            cells = [
                p["plan"],
                tick_label(point["batch_per_card"]),
                str(point["global_batch"]),
                num(point["latency_ms"], 3),
                num(point["tokens_per_s_per_card"]),
                num(point["cost_cny_per_mtoken"], 4),
                layout,
                quant,
                {"on": "开启", "off": "关闭", "auto": "自动"}.get(mega, str(mega)),
                method,
                state,
            ]
            detail.append(
                "<tr>" + "".join(f"<td>{escape(c)}</td>" for c in cells) + "</tr>"
            )

    def table(cols, rows):
        return (
            '<div class="hc-scroll"><table><thead><tr>'
            + "".join(f'<th scope="col">{c}</th>' for c in cols)
            + "</tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></div>"
        )

    scope = (
        "扫描范围内的最高吞吐点"
        if target is None
        else f"{latency} ≤ {num(target, 3)} ms 的最高吞吐点"
    )
    spec = (
        "关闭投机"
        if s["speculation"] == "none"
        else f"{s['speculation'].upper()} {s['draft_steps']} 步，{ACCEPTANCE_MODES[s['acceptance_mode']]} {num(s['acceptance'] * 100)}%"
    )
    conditions = f"{escape(s['model_name'])} · {s['stage'].capitalize()} · 上下文 {s['context_tokens']:,} token"
    conditions += (
        f" · 共享前缀 {s['shared_prefix_tokens']:,} token · {spec}"
        if decode
        else " · 冷输入"
    )
    conditions += f" · 可售利用率 {num(s['utilization'] * 100)}%"
    savings = []
    if speed is not None:
        leaders = "、".join(
            escape(p["plan"]) for p, _ in groups if p["tokens_per_s_per_card"] == speed
        )
        savings.append(f"单卡吞吐最高 <b>{leaders}</b>（{num(speed)} token/s/卡）")
    if cheapest is not None:
        leaders = "、".join(
            escape(p["plan"]) for p, _ in groups if p["cost_cny_per_mtoken"] == cheapest
        )
        savings.append(
            f"已报价方案中成本最低 <b>{leaders}</b>（{num(cheapest, 4)} 元/百万{unit} token）"
        )
    chart_note = "曲线显示全部可行扫描点，悬停可查看单卡 batch 和切分。"
    if target is not None:
        direction = (
            f"单用户速度 ≥ {num(1000 / target, 3)} token/s"
            if decode
            else f"TTFT ≤ {num(target, 3)} ms"
        )
        chart_note += f" 达标区间为{direction}。"
    leaders = "。".join(savings)
    return (
        f'<div data-hardware-comparison><style>{CSS}</style><section class="hc-box"><h3>{scope}</h3>'
        f"<p>{conditions}</p><p>{leaders}</p>{table(headers, body)}"
        f"<p>每个方案独立搜索切分。成本只计卡租，按八卡月租 ÷ 240 ÷ 单卡日有效产量（百万 token）折算。</p></section>"
        f'<p>{chart_note}</p><div class="hc-charts">{plot(groups, decode, False, target)}{plot(groups, decode, True, target)}</div>'
        f'<details class="hc-box"><summary>查看各单卡 batch 的切分、量化与预测依据</summary>'
        + table(
            [
                "硬件方案",
                "单卡 batch",
                "全局并发",
                f"{latency}（ms）",
                f"{unit} token/s/卡",
                f"元/百万{unit} token",
                "切分 × 副本",
                "量化",
                "MegaMoE",
                "预测依据",
                "状态",
            ],
            detail,
        )
        + "</details></div>"
    )
