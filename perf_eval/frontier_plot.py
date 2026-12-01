"""A comparable Decode throughput curve for each DeepSeek theory scenario."""

from collections import Counter
from html import escape

from .chart_axes import batch_size_label, linear_ticks, tick_label
from .plots import number, positive

COLORS = ("#a22c39", "#14648b", "#08775d", "#7653a4", "#b06413", "#466329", "#ac4779", "#475663")
SHAPES = ("circle", "square", "diamond", "triangle")


def marker(shape, x, y, radius, color):
    if shape == "circle":
        path = f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}"/>'
    elif shape == "square":
        path = f'<rect x="{x - radius:.2f}" y="{y - radius:.2f}" width="{2 * radius}" height="{2 * radius}"/>'
    else:
        corners = (
            [(0, -1.25), (1.2, 0), (0, 1.25), (-1.2, 0)]
            if shape == "diamond"
            else [(0, -1.3), (1.2, 1), (-1.2, 1)]
        )
        coordinates = " ".join(f"{x + dx * radius:.2f},{y + dy * radius:.2f}" for dx, dy in corners)
        path = f'<polygon points="{coordinates}"/>'
    return f'<g fill="white" stroke="{color}" stroke-width="2">{path}</g>'


def comparison_chart(report):
    """Return one inline HTML figure, or an empty string for ineligible comparisons."""
    if report.get("meta", {}).get("engine") != "compare":
        return ""
    variants = [
        v
        for v in report.get("variants", [])
        if v.get("meta", {}).get("engine") == "theory"
        and v["summary"].get("model") == "deepseek-v4.1-flash"
    ]
    if len(variants) < 2:
        return ""
    series = []
    keys = (
        "model",
        "context_tokens",
        "verify_tokens",
        "draft_tokens",
        "accepted_tokens_per_step",
    )
    condition = tuple(variants[0]["summary"][key] for key in keys)
    for variant in variants:
        summary = variant["summary"]
        if tuple(summary[key] for key in keys) != condition:
            return ""
        rows = [
            row
            for row in variant["tables"]["并发扫描"]
            if row.get("memory_feasible") is True
            and positive(row.get("user_tps"))
            and positive(row.get("tokens_per_s_per_card"))
        ]
        if rows:
            label = f"{summary['hardware']} · EP{summary['ep']} · TP{summary['attention_tp']}"
            series.append((label, variant["title"], rows))
    if len(series) < 2:
        return ""

    xmin = min(row["user_tps"] for _, _, rows in series for row in rows)
    xmax = max(row["user_tps"] for _, _, rows in series for row in rows)
    ymax = max(row["tokens_per_s_per_card"] for _, _, rows in series for row in rows)
    x_ticks = linear_ticks(xmin, xmax, speed_axis=True)
    y_ticks = linear_ticks(0, ymax)
    left, right, top, bottom = 87, 810, 29, 328

    def x(value):
        return left + (right - left) * (value - x_ticks[0]) / (x_ticks[-1] - x_ticks[0])

    def y(value):
        return bottom - (bottom - top) * value / y_ticks[-1]

    drawing, legend = [], []
    for tick in y_ticks:
        pos = y(tick)
        drawing.append(
            f'<path d="M{left},{pos:.2f}H{right}" stroke="#dfe5e9"/>'
            f'<text data-axis-tick="y" x="{left - 10}" y="{pos + 4:.2f}" text-anchor="end">{tick_label(tick)}</text>'
        )
    for tick in x_ticks:
        pos = x(tick)
        drawing.append(
            f'<path d="M{pos:.2f},{top}V{bottom}" stroke="#edf0f3"/>'
            f'<text data-axis-tick="x" x="{pos:.2f}" y="{bottom + 21}" text-anchor="middle">{tick_label(tick)}</text>'
        )
    drawing.append(f'<path d="M{left},{top}V{bottom}H{right}" stroke="#64727c" fill="none"/>')
    duplicates = Counter(label for label, _, _ in series)
    for i, (label, title, rows) in enumerate(series):
        if duplicates[label] > 1:
            label += f" · {title} ({i + 1})"
        color = COLORS[i % len(COLORS)]
        shape = SHAPES[(i + i // len(COLORS)) % len(SHAPES)]
        points = [(x(r["user_tps"]), y(r["tokens_per_s_per_card"])) for r in rows]
        coordinates = " ".join(f"{a:.2f},{b:.2f}" for a, b in points)
        drawing.append(
            f'<g><title>{escape(label)}</title><polyline stroke="{color}" stroke-width="2.5" '
            f'fill="none" stroke-linejoin="round" points="{coordinates}"/>'
        )
        # Lines retain every feasible scan point. Keep enough markers for legibility.
        marked = sorted({round((len(points) - 1) * j / 8) for j in range(9)})
        for j in marked:
            row = rows[j]
            tooltip = (
                f"{label}，每卡并发 {batch_size_label(row['requests_per_card'])}，"
                f"{number(row['user_tps'])} token/s/用户，{number(row['tokens_per_s_per_card'])} token/s/卡"
            )
            drawing.append(
                "<g><title>"
                + escape(tooltip)
                + "</title>"
                + marker(shape, *points[j], 3.5, color)
                + "</g>"
            )
        drawing.append("</g>")
        key = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="31" height="18" aria-hidden="true">'
            f'<path d="M1,9H30" stroke="{color}" stroke-width="2.5"/>'
            + marker(shape, 15, 9, 3.5, color)
            + "</svg>"
        )
        legend.append(
            '<li style="display:flex;align-items:center;gap:5px">' + key + escape(label) + "</li>"
        )
    name = "DeepSeek V4.1 Flash Decode 单用户速度与单卡吞吐"
    caption = (
        f"上下文 {condition[1]:,} 个 token，Verify {condition[2]}、Draft {condition[3]}，"
        f"每步平均提交 {condition[4]:g} 个输出 token。每条曲线连接同一配置下显存可行的并发点。"
    )
    return (
        '<figure style="max-width:900px;margin:24px 0;padding:14px 16px;border:1px solid #d8e0e5;border-radius:8px">'
        f"<figcaption><strong>{name}</strong><br/>{caption}</figcaption>"
        '<ul style="display:flex;flex-wrap:wrap;gap:5px 20px;list-style:none;padding:0;margin:10px 0">'
        + "".join(legend)
        + "</ul>"
        + '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 384" role="img" '
        f'aria-label="{name}" font-family="system-ui,sans-serif" font-size="14" fill="#35434c" '
        f'style="display:block;width:100%;height:auto"><title>{name}</title><desc>{caption}</desc>'
        + "".join(drawing)
        + '<text x="447" y="376" text-anchor="middle">单用户输出速度（token/s/用户）</text>'
        + '<text transform="translate(20 178) rotate(-90)" text-anchor="middle">单卡输出吞吐（token/s/卡）</text></svg></figure>'
    )
