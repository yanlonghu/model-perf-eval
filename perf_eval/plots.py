"""Small, standalone report charts. All series within a chart share one unit."""

from html import escape
from math import isfinite
from unicodedata import east_asian_width

from .chart_axes import batch_size_label


def positive(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def number(value):
    return format(value, ",.4g")


def wrap_label(text, width):
    """Wrap CJK and Latin labels to the available SVG line width."""
    lines, line, cells = [], "", 0
    for character in text:
        size = 2 if east_asian_width(character) in ("W", "F") else 1
        if cells + size > width and line:
            lines.append(line.rstrip())
            line, cells = "", 0
        line += character
        cells += size
    if line.strip():
        lines.append(line.rstrip())
    return lines


def figure(title, context, unit, entries):
    """Draw one responsive SVG with a common zero baseline and a numeric caption per bar."""
    if not entries:
        return ""
    visible = entries[:24]
    if len(visible) < len(entries):
        context += f" 图中显示前 {len(visible)} 项，其余见明细表。"
    maximum = max((value for _, value, _ in visible if value is not None), default=0)
    y = 22
    drawing, alt_rows = [], []
    for name, value, detail in visible:
        value_label = "" if value is None else number(value)
        alt_rows.append(
            f"{name}，{value_label} {unit}。{detail}" if value is not None else f"{name}。{detail}"
        )
        drawing.append(f"<g><title>{escape(alt_rows[-1])}</title>")
        if value is not None:
            drawing.append(
                f'<text x="504" y="{y}" text-anchor="end" font-weight="600">{value_label}</text>'
            )
        for line in wrap_label(name, 35):
            drawing.append(f'<text x="4" y="{y}">{escape(line)}</text>')
            y += 23
        if value is not None:
            width = 500 * value / maximum if maximum else 0
            drawing.append(
                f'<rect x="4" y="{y - 15}" width="500" height="8" rx="3" fill="#e8edf0"/>'
                f'<rect x="4" y="{y - 15}" width="{width:.3f}" height="8" rx="3" fill="#28617d"/>'
            )
            y += 11
        for line in wrap_label(detail, 55):
            drawing.append(f'<text x="4" y="{y}" font-size="16" fill="#465c69">{escape(line)}</text>')
            y += 20
        y += 18
        drawing.append("</g>")
    alt = escape("；".join(alt_rows))
    return (
        '<figure style="max-width:640px;margin:22px 0;padding:12px 16px;border:1px solid #d8e0e5;border-radius:8px">'
        f"<figcaption><strong>{escape(title)}</strong><br/>{escape(context)}</figcaption>"
        f'<p style="color:#54636e;margin:8px 0">{escape(unit)}</p>'
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{escape(title)}。{alt}" '
        f'viewBox="0 0 510 {y}" font-family="system-ui,sans-serif" font-size="20" fill="#20252c" '
        f'style="display:block;width:100%;height:auto"><title>{escape(title)}</title><desc>{alt}</desc>'
        + "".join(drawing)
        + "</svg></figure>"
    )


def deepseek(tables):
    entries = []
    for row in sorted(tables["按TPOT筛选"], key=lambda r: r["strict_tpot_lt_ms"]):
        limit = row["strict_tpot_lt_ms"]
        latency = row.get("tpot_ms")
        rate = row.get("tokens_per_s_per_card")
        label = f"TPOT < {number(limit)} ms"
        if positive(rate) and positive(latency) and latency < limit:
            entries.append(
                (label, rate, f"所选点 TPOT {number(latency)} ms，每卡并发 {batch_size_label(row['requests_per_card'])}")
            )
        else:
            entries.append((label, None, "扫描范围内无可行点"))
    return figure(
        "时延约束下的最大理论输出吞吐",
        "每档从显存预算内满足严格 TPOT 上限的并发点选取。",
        "输出 token/s/卡",
        entries,
    )


def glm(tables):
    rows = tables["首末 token SLO"]

    def feasible(row):
        return (
            row.get("status") == "pass"
            and positive(row.get("start_tpot_ms"))
            and positive(row.get("end_tpot_ms"))
            and max(row["start_tpot_ms"], row["end_tpot_ms"]) <= row["slo_ms"]
        )

    counts = {}
    for row in rows:
        counts.setdefault(row["slo_ms"], set())
        if feasible(row):
            counts[row["slo_ms"]].add(row["hardware"])
    if not counts:
        return ""
    limit = min(counts, key=lambda slo: (-len(counts[slo]), slo))
    entries = []
    for row in rows:
        if row["slo_ms"] != limit:
            continue
        label = str(row["hardware"])
        if not feasible(row):
            entries.append((label, None, "此目标下无可行点"))
            continue
        details = f"全局 batch {batch_size_label(row['batch'])}，TP {row['tp']}"
        entries.extend(
            [
                (label + " · 首 token", row["start_tpot_ms"], details),
                (label + " · 末 token", row["end_tpot_ms"], details),
            ]
        )
    return figure(
        "同一 SLO 下的首末 token 解码时延",
        f"选取可行设备种类最多的目标 {number(limit)} ms。每种设备两端使用同一配置。",
        "理论 TPOT（ms）",
        entries,
    )


def measured(tables, summary):
    rates = tables["单卡归一与延迟目标"]
    baseline = [r for r in rates if r["情景"] == "基线" and positive(r["每卡处理吞吐(token/s)"])]
    if not baseline:
        return ""
    stage = summary["评估阶段"]
    dedicated = [r for r in baseline if r["卡口径"] == "dedicated"]
    if stage == "prefill":
        candidates = dedicated or [r for r in baseline if r["卡口径"] == "prefill_proxy"]
        if candidates:
            sample = candidates[0]["样本"]
            rows = tables["租金与保本"]
            entries = []
            seen = set()
            for row in rows:
                if row["样本"] != sample or row["情景"] != "基线" or row["计价"] not in ("忙价", "闲价"):
                    continue
                hit, period = row["输入命中率"], row["计价"]
                key = (hit, period)
                if key in seen:
                    continue
                seen.add(key)
                entries.append((f"输入命中率 {100 * hit:g}% · {period}", row["保本日租(元/卡)"], ""))
            if entries:
                conditions = f"{sample}，可售利用率 {summary['可售利用率']:.1%}。"
                target = candidates[0].get("TTFT目标(ms)")
                if positive(target):
                    conditions += f"原样本 {candidates[0]['目标统计量']} TTFT 目标 {number(target)} ms，{candidates[0]['样本目标判断']}。"
                if any(hit > 0 for hit, _ in seen):
                    conditions += "按未命中处理吞吐恒定、命中处理开销为零外推。"
                return figure("不同缓存命中率下可覆盖的 Prefill 日租", conditions, "元/卡/天", entries)
    selected = dedicated or baseline
    scope = "阶段专卡" if dedicated else "共享 P/D 卡"
    unit = ("输出" if stage == "decode" else "未命中输入") + " token/s/卡"
    metric = "TPOT" if stage == "decode" else "TTFT"
    observations = {r["样本"]: r for r in tables["原始记录"]}
    entries = []
    for row in selected:
        latency = row[f"该情景实测{metric}(ms)"]
        stat = observations[row["样本"]]["统计量"]
        details = f"{stat} {metric} {number(latency)} ms" if positive(latency) else f"缺少{metric}观测"
        if not positive(latency) and positive(row.get("该情景推导TPOT(ms)")):
            details = f"Step 折算 TPOT {number(row['该情景推导TPOT(ms)'])} ms"
        target = row.get(f"{metric}目标(ms)")
        if positive(target):
            details += f" · {row['目标统计量']} 目标 {number(target)} ms"
        details += " · " + row["样本目标判断"] + " · " + row["吞吐来源"]
        entries.append((row["样本"], row["每卡处理吞吐(token/s)"], details))
    return figure(
        "公开或录入样本的单卡吞吐",
        f"分母为{scope}。展示基线工况各自的归一吞吐及延迟目标判断。",
        unit,
        entries,
    )


def glm_pd(rows):
    entries = []
    for row in rows:
        label = str(row["hardware"])
        rate = row.get("output_tps_all_cards")
        status = row["status"]
        if status == "pass" and positive(rate):
            detail = (
                f"P 池 {row['p_cards']} 卡，D 池 {row['d_cards']} 卡；"
                f"D 侧目标 {number(row['d_slo_ms'])} ms，瓶颈 {row['bottleneck']}"
            )
            entries.append((label, rate, detail))
        else:
            reason = {"prefill_out_of_memory": "P 池显存超预算", "no_decode_slo_point": "D 侧无达标配置"}
            entries.append((label, None, reason.get(status, "无可行配置")))
    return figure(
        "分离部署后的整套服务输出吞吐",
        "汇总 Prefill、KV 传输和 Decode 三段的请求容量，按两池物理卡总数折算。",
        "输出 token/s/卡（P＋D）",
        entries,
    )


def charts(report):
    """Return one self-contained HTML figure with inline SVG, or an empty string."""
    tables = report["tables"]
    if "按TPOT筛选" in tables:
        return deepseek(tables)
    if "独立 P、D 池容量" in tables:
        return glm_pd(tables["独立 P、D 池容量"])
    if "首末 token SLO" in tables:
        return glm(tables)
    if "单卡归一与延迟目标" in tables:
        return measured(tables, report["summary"])
    return ""
