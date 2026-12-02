"""Portable, inspectable output; each report directory is written atomically."""

import csv
import html
import json
import os
import re
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from .chart_axes import tick_label
from .frontier_plot import comparison_chart
from .hardware_compare import PLANS, render_comparison
from .execution_options import EVIDENCE_LABELS, QUANTIZATIONS
from .optimizer_plot import charts_optimizer
from .plots import charts

LABELS = {
    "cards": "物理卡预算",
    "replicas": "独立副本数",
    "batch_scope": "batch 输入口径",
    "batch_per_card": "单卡 batch（请求/卡）",
    "slo_best_batch_per_card": "达标最高吞吐对应的单卡 batch",
    "peak_batch_per_card": "最高吞吐对应的单卡 batch",
    "replica_batch": "最忙副本 batch",
    "active_cards": "活跃物理卡数",
    "idle_cards": "空余物理卡数",
    "used_cards": "配置使用卡数",
    "feasible_count": "显存可行配置数",
    "candidate_count": "候选配置数",
    "ttft_ms": "首 token 计算延迟 (ms)",
    "latency_ms": "阶段时延 (ms)",
    "peak_gb_per_rank": "峰值显存 (GB/rank)",
    "budget_gb_per_rank": "显存预算 (GB/rank)",
    "slo_met": "满足延迟目标",
    "speculation": "投机方法",
    "draft_steps": "草稿步数",
    "acceptance": "草稿接受概率或比例",
    "acceptance_mode": "接受率口径",
    "quantization": "专家量化配方",
    "mega_kernel": "MegaMoE 设置",
    "quantization_resolved": "实际专家量化配方",
    "mega_kernel_resolved": "实际 MegaMoE",
    "host_engram_gb_node": "每节点 CPU Engram（GB）",
    "source": "来源",
    "target_moe_ms": "主模型 MoE（ms/步）",
    "draft_moe_ms": "草稿 MoE（ms/步）",
    "analytical_target_moe_ms": "解析主模型 MoE（ms/步）",
    "analytical_draft_moe_ms": "解析草稿 MoE（ms/步）",
    "target_routed_expert_bytes_rank": "本 rank 每个主路由专家的权重字节",
    "hardware_label": "参考硬件",
    "reference_hardware": "官方参照硬件",
    "shared_prefix_tokens": "请求间共享前缀（token）",
    "reference_source": "DeepInfer 原始图",
    "reference_conditions": "DeepInfer 离线条件",
    "replica_cards": "每副本物理卡数",
    "analytical_target_ms": "解析主模型估算（ms/步）",
    "analytical_draft_ms": "解析草稿估算（ms/步）",
    "analytical_latency_ms": "校准前解析 TPOT（ms）",
    "monthly_rent_8_cards": "八卡月租金（元/30天）",
    "rent_per_card_day": "单卡日租金（元）",
    "cost_cny_per_mtoken": "每百万 token 租金成本（元）",
    "user_tokens_per_s": "单用户输出速度（token/s）",
    "daily_mtokens_per_card": "单卡日产量（百万 token）",
    "model_name": "模型名称",
    "slo_best_batch": "达标最高吞吐对应的全池并发",
    "peak_batch": "最高吞吐对应的全池并发",
    "slo_best_tps_per_card": "满足时延目标的单卡吞吐 (token/s)",
    "peak_tps_per_card": "峰值单卡吞吐 (token/s)",
    "batch_count": "扫描 batch 数",
    "feasible_batches": "可行 batch 数",
    "tokens_per_step": "每轮有效输出 token 数",
    "draft_ms": "草稿耗时 (ms)",
    "target_ms": "主模型耗时 (ms)",
    "latency_target_ms": "时延目标 (ms)",
    "memory_budget_fraction": "可用显存比例",
    "evidence": "证据类型",
    "model": "模型",
    "hardware": "设备",
    "ep": "专家并行 EP",
    "attention_tp": "Attention TP",
    "ep64_phase_floor_us": "EP64 单次专家通信拓扑下限（μs）",
    "context_tokens": "上下文 token",
    "accepted_tokens_per_step": "每步接受 token 数",
    "requests_per_card": "每卡并发",
    "global_batch": "全池并发",
    "verify_layers_ms": "验证网络层 ms",
    "verify_head_ms": "验证输出头 ms",
    "draft_layers_ms": "草稿层 ms",
    "draft_extra_ms": "草稿额外开销 ms",
    "step_ms": "投机单步 ms",
    "tpot_ms": "TPOT (ms)",
    "user_tps": "单用户 token/s",
    "tokens_per_s_per_card": "单卡输出 token/s",
    "cluster_output_tps": "全池输出 token/s",
    "weights_gb": "单卡权重 GB",
    "weights_and_kv_gb": "权重及 KV (GB/卡)",
    "memory_feasible": "显存可行",
    "max_requests_per_card_memory": "显存允许的最大每卡并发",
    "strict_tpot_lt_ms": "TPOT 严格小于 (ms)",
    "physical_layers": "存储层数",
    "logical_layers": "实际执行层数",
    "target_timing_groups": "主模型计时组数",
    "mode": "运行方式",
    "context_start": "首 token 上下文",
    "context_end": "末 token 上下文",
    "decode_pool_ranks": "Decode 池 rank 数",
    "stage": "阶段",
    "verify_tokens": "验证位置数",
    "draft_tokens": "草稿 token 数",
    "verify_positions": "验证位置数",
    "output_tokens_per_round": "每步输出 token 数",
    "mean_fraction_draft_tokens_accepted": "草稿接受比例",
    "utilization": "可售利用率",
    "device_count": "设备型号数",
    "eligible_slo_rows": "满足目标的配置行数",
    "slo_ms": "TPOT 上限 (ms)",
    "status": "状态",
    "start_tpot_ms": "首位置 TPOT (ms)",
    "end_tpot_ms": "末位置 TPOT (ms)",
    "start_card_tps": "起点单卡 token/s",
    "end_card_tps": "末点单卡 token/s",
    "card_tps": "较慢端单卡 token/s",
    "peak_memory_gb_rank": "峰值显存 GB/rank",
    "cost_cny_per_m": "元/百万输出 token",
    "tp": "TP",
    "dp": "DP",
    "batch": "全池 batch",
}
VALUES = {
    **EVIDENCE_LABELS, **QUANTIZATIONS,
    "auto": "自动", "on": "开启", "off": "关闭",
    "conditional": "逐步条件通过率", "per_position": "平均草稿接受比例",
    "per_card": "单卡 batch（请求/物理卡）",
    "global": "全池并发（请求）",
    "theoretical": "理论估算",
    "no_feasible_point": "无可行配置",
    "ok": "可运行",
    "no_layout": "无可用切分",
    "pass": "满足",
    "fits_memory": "显存可容纳",
    "out_of_memory": "超出显存",
}
SPOTLIGHT = {
    "optimizer": [
        "peak_tps_per_card",
        "peak_batch",
        "slo_best_tps_per_card",
        "slo_best_batch",
        "feasible_batches",
        "cards",
    ],
    "theory": [
        "tpot_ms",
        "tokens_per_s_per_card",
        "weights_and_kv_gb",
        "requests_per_card",
        "memory_feasible",
    ],
    "glm": [
        "physical_layers",
        "logical_layers",
        "target_timing_groups",
        "device_count",
        "eligible_slo_rows",
    ],
}


# Preserve the exact numeric batch in tables and summaries, including fractional per-card sizes.
BATCH_SIZE_FIELDS = {
    "batch", "batches", "batch_candidates", "batch_per_card", "global_batch", "replica_batch",
    "peak_batch", "peak_batch_per_card", "slo_best_batch", "slo_best_batch_per_card",
    "requests_per_card", "max_requests_per_card_memory", "max_batch", "scan_max_requests",
    "active_decode_requests", "单卡并发", "假定持续同时解码请求数",
}


def display(value, key=""):
    if value is None:
        return "—"
    if type(value) is bool:
        return "是" if value else "否"
    if key.startswith("参数 "):
        # Sweep columns can refer to a nested field or one element of a batch list.
        key = re.sub(r"\.\d+$", "", key[3:]).rsplit(".", 1)[-1]
    if key in BATCH_SIZE_FIELDS:
        if isinstance(value, (int, float)):
            return tick_label(value).replace(",", "")
        if isinstance(value, list):
            return ", ".join(display(item, key) for item in value)
    if isinstance(value, float):
        return format(value, ",.6g")
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def cell(value, key=""):
    if not isinstance(value, str):
        return html.escape(display(value, key))
    pieces = []
    last = 0
    for match in re.finditer(r"https?://[^\s<>\"。；，）]+", value):
        url = match.group()
        try:
            host = urlsplit(url).hostname
        except ValueError:
            host = None
        if not host:
            continue
        pieces.extend(
            (
                html.escape(value[last : match.start()]),
                f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">{html.escape(host)}</a>',
            )
        )
        last = match.end()
    pieces.append(html.escape(value[last:]))
    return "".join(pieces) if last else html.escape(VALUES.get(value, value))


def columns(rows):
    return list(dict.fromkeys(k for row in rows for k in row))


def render(report):
    title = html.escape(report["title"])
    labels = LABELS
    engine = report.get("meta", {}).get("engine")
    if engine == "optimizer" and report["summary"].get("stage") == "prefill":
        labels = {
            **LABELS,
            "tokens_per_s_per_card": "单卡输入 token/s",
            "cost_cny_per_mtoken": "元/百万输入 token",
        }
    elif engine == "optimizer":
        labels = {**LABELS, "cost_cny_per_mtoken": "元/百万输出 token"}
    sections = []
    for name, rows in report["tables"].items():
        if name == PLANS:
            continue
        if engine == "optimizer" and name == "DeepInfer 官方参照":
            continue  # Rendered beside the curves, with the original conditions and source.
        cols = columns(rows)
        if "每次EP拓扑下限us" in cols:
            cols = [col for col in cols if col != "每次跨节点EP下限us"]
        if "global_batch" in cols and "batch_per_card" in cols:
            # The legacy batch field is an alias for global_batch in machine exports.
            cols = [col for col in cols if col != "batch"]
        headers = "".join("<th>" + html.escape(labels.get(k, k)) + "</th>" for k in cols)
        body = "".join(
            "<tr>" + "".join("<td>" + cell(row.get(k), k) + "</td>" for k in cols) + "</tr>"
            for row in rows[:250]
        )
        limit = (
            f"<p>显示前250行，共{len(rows)}行。完整结果见 JSON 或 CSV。</p>" if len(rows) > 250 else ""
        )
        sections.append(
            f"<section><h2>{html.escape(name)}</h2>{limit}<div class='scroll'><table><thead><tr>{headers}</tr></thead><tbody>{body}</tbody></table></div></section>"
        )
    summary = report["summary"]
    priority = SPOTLIGHT.get(report.get("meta", {}).get("engine"), list(summary)[:6])

    if engine == "optimizer" and summary.get("batch_scope") == "per_card":
        priority = [k + "_per_card" if k in ("peak_batch", "slo_best_batch") else k for k in priority]

    def metric(k):
        return f"<div><dt>{html.escape(labels.get(k, k))}</dt><dd>{cell(summary[k], k)}</dd></div>"

    metrics = "".join(metric(k) for k in priority if k in summary)
    extra = "".join(metric(k) for k in summary if k not in priority)
    more = f"<details><summary>全部指标与评估口径</summary><dl>{extra}</dl></details>" if extra else ""
    notes = "".join(f"<li>{cell(v)}</li>" for v in report["notes"])
    settings = html.escape(json.dumps(report["config"], ensure_ascii=False, indent=2))
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<style>*{{box-sizing:border-box}}body{{margin:30px auto;padding:0 20px;max-width:1480px;color:#20252c;background:#fff;font:15px/1.5 'Microsoft YaHei',system-ui,sans-serif}}h1{{font-size:26px;line-height:1.3;border-bottom:3px solid #b9162b;padding-bottom:12px}}h2{{font-size:18px;margin-top:24px}}dl{{display:flex;flex-wrap:wrap;gap:12px}}dl div{{border-left:3px solid #b9162b;padding:2px 14px}}dt{{color:#5a646e;font-size:13px}}dd{{font-size:18px;font-weight:650;margin:2px 0}}.scroll,pre{{overflow:auto}}table{{border-collapse:collapse;min-width:70%;font-variant-numeric:tabular-nums}}th,td{{border-bottom:1px solid #dde1e5;text-align:left;vertical-align:top;padding:7px 12px}}th{{background:#f2f3f5;white-space:nowrap}}td{{min-width:85px}}a{{color:#175b88}}li{{margin:5px 0}}summary{{cursor:pointer;font-weight:600}}pre{{background:#f5f6f7;padding:12px}}@media print{{.scroll{{overflow:visible}}table{{font-size:10px}}}}</style>
<h1>{title}</h1><dl>{metrics}</dl>{more}{charts_optimizer(report) if report.get("meta", {}).get("engine") == "optimizer" else render_comparison(report) or comparison_chart(report) or charts(report)}{"".join(sections)}<section><h2>依据与适用范围</h2><ul>{notes}</ul></section><details><summary>查看本次输入配置</summary><pre>{settings}</pre></details></html>"""


def dump_report(report, dest):
    dest = Path(dest)
    if dest.exists():
        raise ValueError(f"输出目录已存在：{dest}。请指定新目录")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "report"
        folder.mkdir()
        (folder / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        (folder / "index.html").write_text(render(report), encoding="utf-8")
        index = {}
        for i, (name, rows) in enumerate(report["tables"].items(), start=1):
            filename = f"table-{i:02}.csv"
            index[filename] = name
            cols = columns(rows)
            with (folder / filename).open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=cols)
                writer.writeheader()
                for row in rows:
                    writer.writerow(
                        {
                            k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                            for k, v in row.items()
                        }
                    )
        (folder / "tables.json").write_text(
            json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.rename(folder, dest)
    return dest / "index.html"
