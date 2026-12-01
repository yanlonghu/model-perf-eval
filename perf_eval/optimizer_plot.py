"""Self-contained, accessible batch curves for model-parallel search results."""

import math
from html import escape

from .chart_axes import batch_size_label, batch_ticks, linear_ticks, tick_label
from .deepinfer_reference import BASE_URL
from .execution_options import EVIDENCE_LABELS


def _finite(value):
    return isinstance(value, (float, int)) and math.isfinite(value)


def _format(value):
    if value == 0:
        return "0"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}".rstrip("0").rstrip(".")
    return f"{value:.3g}"


def _configuration(row):
    return (row.get("ep"), row.get("tp"), row.get("dp"), row.get("replicas"))


def _point_batch(row, batch_label):
    text = f"{batch_label} {batch_size_label(row['plot_batch'])}"
    if batch_label == "单卡 batch":
        text += f"（全池 {batch_size_label(row['batch'])}）"
    return text


def _panel(rows, metric, heading, unit, color, target, batch_label):
    left, right, top, bottom = 58, 462, 18, 165
    good = [r for r in rows if r.get("status") == "ok" and _finite(r.get(metric))]
    max_y = max((r[metric] for r in good), default=0) or 1.0
    draw_target = target is not None and _finite(target) and 0 < target <= max_y * 1.25
    ticks = linear_ticks(0, max(max_y, target) if draw_target else max_y)
    limit = ticks[-1]
    x_ticks = batch_ticks(rows[0]["plot_batch"], rows[-1]["plot_batch"], right - left)
    start, end = math.log2(x_ticks[0]), math.log2(x_ticks[-1])

    def x(batch):
        return left + (math.log2(batch) - start) / (end - start) * (right - left)

    def y(value):
        return bottom - (bottom - top) * value / limit

    batch_unit = "请求/卡" if batch_label == "单卡 batch" else "请求数"
    lines = [
        f"<title>{heading}随{batch_label} 的变化</title>",
        f"<desc>横轴按二进制对数显示{batch_label}（{batch_unit}）。不可行点上方的曲线断开。每个圆点提供该批量的数值和切分。</desc>",
    ]
    for tick in ticks:
        yy = y(tick)
        lines.append(
            f'<path d="M{left} {yy:.2f}H{right}" fill="none" stroke="#e4e8eb"/>'
            f'<text data-axis-tick="y" x="{left - 9}" y="{yy + 4:.2f}" text-anchor="end">{tick_label(tick)}</text>'
        )
    for batch in x_ticks:
        xx = x(batch)
        label = batch_size_label(batch)
        half_width = 4 * len(label)
        label_x = min(488 - half_width - 2, max(half_width + 2, xx))
        lines.append(
            f'<path d="M{xx:.2f} {bottom}v4" stroke="#a9b2ba"/>'
            f'<text data-axis-tick="x" x="{label_x:.2f}" y="{bottom + 19}" text-anchor="middle">{label}</text>'
        )
    if draw_target:
        yy = y(target)
        lines.append(
            f'<path d="M{left} {yy:.2f}H{right}" stroke="#8b6842" stroke-dasharray="5 4"><title>延迟目标 {_format(target)} ms</title></path>'
        )
    path = []
    markers = []
    previous_layout = None
    need_start = True
    for row in rows:
        xx = x(row["plot_batch"])
        load = _point_batch(row, batch_label)
        if row.get("status") != "ok" or not _finite(row.get(metric)):
            label = "超出显存" if row.get("status") == "out_of_memory" else "没有可行切分"
            markers.append(
                f'<g><title>{load} · {label}</title><path d="M{xx - 3:.2f} {bottom - 3}l6 6m0 -6l-6 6" stroke="#68747d" stroke-width="1.6"/></g>'
            )
            previous_layout = None
            need_start = True
            continue
        yy = y(row[metric])
        path.append(f"{'M' if need_start else 'L'}{xx:.2f},{yy:.2f}")
        need_start = False
        layout = _configuration(row)
        changed = previous_layout is not None and layout != previous_layout
        previous_layout = layout
        label = (
            f"{load} · {heading} {_format(row[metric])} {unit} · EP {layout[0]} / "
            f"TP {layout[1]} / DP {layout[2]} / {layout[3]} 副本"
        )
        if row.get("slo_met") is False:
            label += " · 未达延迟目标"
        if changed:
            label += " · 切分变化"
        markers.append("<g><title>" + escape(label) + "</title>")
        if changed:
            markers.append(
                f'<circle cx="{xx:.2f}" cy="{yy:.2f}" r="6.4" fill="white" stroke="{color}" stroke-width=".9"/>'
            )
        fill = "white" if row.get("slo_met") is False else color
        markers.append(
            f'<circle cx="{xx:.2f}" cy="{yy:.2f}" r="3.2" fill="{fill}" stroke="{color}" stroke-width="1.7"/></g>'
        )
    if path:
        lines.append(
            f'<path d="{" ".join(path)}" fill="none" stroke="{color}" stroke-width="2.3" stroke-linejoin="round"/>'
        )
    lines.extend(markers)
    lines.append(
        f'<text x="260" y="211" text-anchor="middle">{batch_label}（{batch_unit}，对数刻度）</text>'
    )
    return (
        f'<section class="opt-panel"><h3 style="border-left:3px solid {color};padding-left:9px">{heading}'
        f'<small>{unit}</small></h3><svg data-metric="{metric}" viewBox="0 0 488 224" role="img" '
        f'aria-label="{heading}随{batch_label} 的变化" xmlns="http://www.w3.org/2000/svg">{"".join(lines)}</svg></section>'
    )


def _user_speed(row):
    speed = row.get("user_tokens_per_s")
    if _finite(speed):
        return speed
    latency = row.get("tpot_ms", row.get("latency_ms"))
    return 1000 / latency if _finite(latency) and latency > 0 else None


def _speed_chart(rows, batch_label, empty_text, *, costs=False):
    """Connect neighboring batch predictions; leave gaps wherever no layout fits."""
    metric = "cost_cny_per_mtoken" if costs else "tokens_per_s_per_card"
    heading = "单用户速度与输出成本" if costs else "单用户速度与单卡吞吐"
    y_name = "每百万输出 token 租金成本" if costs else "单卡输出吞吐"
    unit = "元/百万输出 token" if costs else "token/s/卡"
    color = "#9d4b24" if costs else "#197667"
    identifier = "rental-cost-vs-user-speed" if costs else "throughput-vs-user-speed"
    heading_html = (
        f"<h3>{heading}</h3><p>{y_name}（{unit}）。点标签为{batch_label}。"
        + ("成本仅计卡租。" if costs else "越往右单用户越快，越往上单卡吞吐越高。")
        + "</p>"
    )

    valid = [
        r for r in rows if r.get("status") == "ok" and _finite(_user_speed(r)) and _finite(r.get(metric))
    ]
    if not valid:
        return (
            f'<section class="opt-relation">{heading_html}<p>'
            + ("当前条件下没有可计算的单位成本。" if costs else empty_text)
            + "</p></section>"
        )
    speeds = [_user_speed(r) for r in valid]
    x_ticks = linear_ticks(min(speeds), max(speeds), speed_axis=True)
    lo_x, hi_x = x_ticks[0], x_ticks[-1]
    y_ticks = linear_ticks(0, max(r[metric] for r in valid))
    left, right, top, bottom = 82, 680, 29, 218

    def loc(row):
        return (
            left + (right - left) * (_user_speed(row) - lo_x) / (hi_x - lo_x),
            bottom - (bottom - top) * row[metric] / max(y_ticks),
        )

    content = [
        f"<title>{heading}</title>",
        f"<desc>点标签为{batch_label}，按递增 batch 连接。悬停可查看数值。</desc>",
    ]
    for value in y_ticks:
        yy = bottom - (bottom - top) * value / max(y_ticks)
        content.append(
            f'<path d="M{left} {yy:.2f}H{right}" stroke="#e4e8eb"/>'
            f'<text data-axis-tick="y" x="{left - 8}" y="{yy + 4:.2f}" text-anchor="end">{tick_label(value)}</text>'
        )
    for value in x_ticks:
        xx = left + (right - left) * (value - lo_x) / (hi_x - lo_x)
        content.append(
            f'<path d="M{xx:.2f} {bottom}v4" stroke="#a9b2ba"/>'
            f'<text data-axis-tick="x" x="{xx:.2f}" y="{bottom + 20}" text-anchor="middle">{tick_label(value)}</text>'
        )
    path, markers, labels = [], [], []
    start = True
    for row in rows:
        if row.get("status") != "ok" or not _finite(_user_speed(row)) or not _finite(row.get(metric)):
            start = True
            continue
        xx, yy = loc(row)
        path.append(f"{'M' if start else 'L'}{xx:.2f},{yy:.2f}")
        start = False
        batch = tick_label(row["plot_batch"]).replace(",", "")
        label = batch_size_label(row["plot_batch"])
        hover = (
            f"{_point_batch(row, batch_label)} · 单用户输出速度 {_format(_user_speed(row))} token/s/用户"
            f" · {y_name} {_format(row[metric])} {unit} · TPOT {_format(row['latency_ms'])} ms"
        )
        if row.get("evidence") in EVIDENCE_LABELS:
            hover += " · " + EVIDENCE_LABELS[row["evidence"]]
        face = "white" if row.get("slo_met") is False else color
        markers.append(
            f'<circle cx="{xx:.2f}" cy="{yy:.2f}" r="3.5" data-batch="{batch}" fill="{face}" stroke="{color}" stroke-width="1.5"><title>{escape(hover)}</title></circle>'
        )
        # Keep dense clusters readable; every mark retains its exact batch on hover and in the table.
        extent = 7 * len(label)
        xx_lab = min(right - extent, max(left, xx + 5))
        for off in (-8, 17, -25, 32):
            yy_lab = yy + off
            if not top - 10 <= yy_lab <= bottom + 1:
                continue
            if all(
                yy_lab - 12 > y2 or yy_lab + 2 < y1 or xx_lab > x2 or xx_lab + extent < x1
                for x1, y1, x2, y2 in labels
            ):
                labels.append((xx_lab, yy_lab - 12, xx_lab + extent, yy_lab + 2))
                markers.append(
                    f'<text x="{xx_lab:.2f}" y="{yy_lab:.2f}" font-size="11">{label}</text>'
                )
                break
    content.append(f'<path d="{" ".join(path)}" fill="none" stroke="{color}" stroke-width="2"/>')
    content.extend(markers)
    content.extend(
        [
            '<text x="381" y="263" text-anchor="middle">单用户输出速度（token/s/用户）</text>',
            f'<text transform="translate(17 124) rotate(-90)" text-anchor="middle">{unit if costs else "单卡吞吐（token/s/卡）"}</text>',
        ]
    )
    return (
        f'<section class="opt-relation">{heading_html}'
        f'<svg role="img" aria-label="{heading}" data-metric="{identifier}" '
        f'viewBox="0 0 716 276" xmlns="http://www.w3.org/2000/svg">{"".join(content)}</svg></section>'
    )


def _reference_table(report, is_decode):
    points = report["tables"].get("DeepInfer 官方参照")
    if not points:
        return ""
    summary = report["summary"]
    conditions = summary["reference_conditions"]
    if is_decode:
        fields = (("batch_per_card", "单卡 batch"), ("user_tokens_per_s", "token/s/用户"),
                  ("latency_ms", "TPOT（ms）"), ("tokens_per_s_per_card", "输出 token/s/卡"))
        detail = "64 卡，EP64 / DP64 / TP1，128 Ki 上下文，126,976 token 共享前缀，4,096 token 独有后缀，384 + 64 个路由专家，DSpark 固定 3 步，平均接受 75%（3.25 token/步），MXFP4 × FP8，MegaMoE。"
    else:
        fields = (("token_budget_per_dp_rank", "每 DP rank 的输入 token 预算"),
                  ("step_ms", "每步耗时（ms）"), ("noncached_input_tokens_per_s_per_card", "非缓存输入 token/s/卡"))
        ep = conditions["ep"]
        detail = f"{ep} 卡，EP{ep} / DP{ep}，128 Ki 上下文，126,976 token 共享前缀，4,096 token 独有后缀，384 + 32 个路由专家，重放 140 个 token。图中单步处理一批输入分块，整请求 TTFT 另计。"
    family = escape(summary["reference_hardware"])
    heads = "".join(f"<th>{label}</th>" for _, label in fields)
    body = "".join("<tr>" + "".join(f"<td>{_format(point[key])}</td>" for key, _ in fields) + "</tr>" for point in points)
    source = summary["reference_source"]
    link = (
        f'<a href="{escape(source, quote=True)}" target="_blank" rel="noopener noreferrer">DeepSeek 原始图</a>'
        if source.startswith(BASE_URL + "/doc/images/") else ""
    )
    return (
        f'<details class="opt-fold" data-official-reference><summary>DeepInfer 官方参照 · {family}</summary>'
        f'<p>{detail} 数值为离线曲线读图近似值。{link}</p>'
        f'<div style="overflow:auto"><table><thead><tr>{heads}</tr></thead><tbody>{body}</tbody></table></div></details>'
    )


def charts_optimizer(report):
    """Return the same plots in the workbench and the standalone HTML export."""
    rows = report.get("tables", {}).get("逐 batch 最优配置")
    if not rows:
        return ""
    summary = report.get("summary", {})
    per_card = summary.get("batch_scope", report.get("config", {}).get("batch_scope")) == "per_card"
    batch_label = "单卡 batch" if per_card else "全局 batch"
    batch_key = "batch_per_card" if per_card else "batch"
    rows = [{**r, "plot_batch": r[batch_key]} for r in sorted(rows, key=lambda r: r["batch"])]
    empty_text = "所选单卡 batch 均无可行切分。" if per_card else "所选 batch 均无可行切分。"
    is_decode = summary.get("stage") == "decode"
    target = summary.get("latency_target_ms")
    first = "TPOT" if is_decode else "首 token 延迟 TTFT"
    second = "单卡输出吞吐" if is_decode else "单卡输入吞吐"
    changed = any(
        left.get("status") == right.get("status") == "ok"
        and _configuration(left) != _configuration(right)
        for left, right in zip(rows, rows[1:])
    )
    legends = ["<span>◎ 切分变化</span>"] if changed else []
    if _finite(target):
        legends.append(f"<span>延迟目标 {_format(target)} ms</span>")
    if any(row.get("slo_met") is False for row in rows):
        legends.append("<span>○ 超出延迟目标</span>")
    if any(row.get("status") != "ok" for row in rows):
        legends.append("<span>× 无可行配置</span>")
    if all(row.get("status") != "ok" for row in rows):
        legends.append(f"<span>{empty_text}</span>")
    css = (
        ".opt-plot-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,315px),1fr));gap:12px}"
        ".opt-panel{margin:0;padding:15px 12px 5px;background:#fff;border:1px solid #dde3e7;border-radius:8px;min-width:0}"
        '.opt-panel h3{font:650 16px/1.35 Inter,"Microsoft YaHei",system-ui,sans-serif;margin:0 0 7px;color:#1d2c36}'
        ".opt-panel small{display:block;font:400 12px/1.5 Inter,system-ui,sans-serif;color:#53636f;margin-top:2px}"
        '.opt-panel svg{width:100%;height:auto;display:block;font:12px Inter,"Microsoft YaHei",system-ui,sans-serif;fill:#53636f;font-variant-numeric:tabular-nums}'
        ".opt-legend{display:flex;gap:16px;flex-wrap:wrap;font-size:12px;color:#59666f;margin:11px 1px 15px}"
    )
    panels = _panel(rows, "latency_ms", first, "ms", "#a82242", target, batch_label)
    panels += _panel(rows, "tokens_per_s_per_card", second, "token/s/卡", "#16796e", None, batch_label)
    css += (
        ".opt-fold,.opt-relation{background:white;border:1px solid #dde3e7;border-radius:8px;padding:12px 16px;margin:0 0 12px}"
        ".opt-fold summary{cursor:pointer;font-size:13px;font-weight:600;color:#35465a}.opt-fold[open] summary{margin-bottom:10px}"
        ".opt-relation h3{font-size:17px;line-height:1.4;color:#243a45;margin:0}"
        ".opt-relation p,.opt-cost-basis{font-size:12px;color:#586772;margin:5px 0 10px}"
        ".opt-relation svg{display:block;width:100%;max-width:960px;font:12px Inter,system-ui,sans-serif;fill:#4c5d6b}"
    )
    cost_basis = ""
    cost = ""
    rent = summary.get("monthly_rent_8_cards")
    if rent is not None:
        utilization = summary.get("utilization")
        unit_price = "输出" if is_decode else "输入"
        utilization_text = f"{_format(utilization * 100)}%" if _finite(utilization) else "配置值"
        cost_basis = (
            f'<p class="opt-cost-basis">八卡月租 {_format(rent)} 元，按 30 天、全天可售利用率 {utilization_text}。'
            f"每百万{unit_price} token 成本 = 单卡日租 × 1,000,000 ÷（单卡{unit_price}吞吐 × 86,400 × 可售利用率）。</p>"
        )
        if is_decode:
            cost = _speed_chart(rows, batch_label, empty_text, costs=True)
        elif any(_finite(r.get("cost_cny_per_mtoken")) for r in rows):
            cost = _panel(
                rows,
                "cost_cny_per_mtoken",
                "每百万输入 token 租金成本",
                "元/百万输入 token",
                "#9d4b24",
                None,
                batch_label,
            )
    legends_html = f'<div class="opt-legend">{"".join(legends)}</div>'
    html = f"<div data-optimizer-charts><style>{css}</style>"
    if is_decode:
        html += _speed_chart(rows, batch_label, empty_text) + cost + cost_basis
        html += f'<details class="opt-fold"><summary>按{batch_label} 查看 TPOT 与单卡吞吐</summary><div class="opt-plot-grid">{panels}</div>{legends_html}</details>'
    else:
        html += f'<div class="opt-plot-grid">{panels}</div>{legends_html}{cost}{cost_basis}'
    return html + _reference_table(report, is_decode) + "</div>"
