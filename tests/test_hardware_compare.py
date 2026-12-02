import unittest
from html.parser import HTMLParser

from perf_eval.catalog import catalog
from perf_eval.core import compare, load_json, scenario_file
from perf_eval.hardware_compare import PLANS, WINNERS, render_comparison
from perf_eval.report import render


class Curves(HTMLParser):
    def __init__(self):
        super().__init__()
        self.plots = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "svg" and attrs.get("class") == "hc-plot":
            self.plots.append([])
        if tag == "g" and "data-plan" in attrs:
            self.plots[-1].append(attrs["data-plan"])


class HardwareComparison(unittest.TestCase):
    def setUp(self):
        self.base = {**catalog()["defaults"], "batches": [0.5, 1, 4, 16]}
        self.devices = [
            {**self.base, "monthly_rent_8_cards": 12000},
            {**self.base, "hardware": "H20", "cards": 16, "monthly_rent_8_cards": None},
            {**self.base, "quantization": "int4_w4a8", "monthly_rent_8_cards": 6000},
        ]

    def test_different_card_counts_and_quotes(self):
        report = compare(self.devices)
        rows = report["tables"][PLANS]
        self.assertEqual(len({r["plan"] for r in rows}), 3)
        for p, variant in zip(rows, report["variants"]):
            best = max(
                (r for r in variant["tables"][WINNERS] if r["status"] == "ok"),
                key=lambda r: r["tokens_per_s_per_card"],
            )
            self.assertEqual(p["tokens_per_s_per_card"], best["tokens_per_s_per_card"])
            self.assertEqual(p["global_batch"], p["batch_per_card"] * p["cards"])
            if p["monthly_rent_8_cards"] is None:
                self.assertIsNone(p["cost_cny_per_mtoken"])
                self.assertIsNone(p["tokens_per_yuan"])
            else:
                expected = (
                    p["monthly_rent_8_cards"]
                    / 240
                    / (p["tokens_per_s_per_card"] * 0.0432)
                )
                self.assertAlmostEqual(expected, p["cost_cny_per_mtoken"])
                self.assertAlmostEqual(1e6 / expected, p["tokens_per_yuan"])
        chart = Curves()
        chart.feed(render(report))
        self.assertEqual(chart.plots, [["1", "2", "3"], ["1", "3"]])

    def test_slo_filters_without_interpolation(self):
        scan = compare(self.devices)["variants"][0]["tables"][WINNERS]
        exact_limit = next(p["latency_ms"] for p in scan if p["status"] == "ok")
        for limit in (exact_limit, 0.001):
            report = compare([{**d, "latency_target_ms": limit} for d in self.devices])
            for p, v in zip(report["tables"][PLANS], report["variants"]):
                eligible = [
                    r["tokens_per_s_per_card"]
                    for r in v["tables"][WINNERS]
                    if r["slo_met"]
                ]
                self.assertEqual(
                    p["tokens_per_s_per_card"], max(eligible) if eligible else None
                )
                if not eligible:
                    self.assertEqual(p["status"], "未达延迟目标")
                    self.assertIsNone(p["cost_cny_per_mtoken"])

    def test_cold_prefill_and_zero_or_absent_rent(self):
        inputs = [
            {
                **d,
                "stage": "prefill",
                "speculation": "none",
                "draft_steps": 0,
                "acceptance": 0,
                "context_tokens": 2048,
                "monthly_rent_8_cards": q,
            }
            for d, q in zip(self.devices, (None, 0, None))
        ]
        report = compare(inputs)
        self.assertEqual(report["tables"][PLANS][1]["cost_cny_per_mtoken"], 0)
        self.assertIsNone(report["tables"][PLANS][1]["tokens_per_yuan"])
        text = render_comparison(report)
        self.assertIn("首 token 计算延迟 TTFT", text)
        self.assertIn("元/百万输入 token", text)
        self.assertNotIn("单用户输出速度", text)

    def test_no_feasible_layout(self):
        inputs = [
            {**d, "cards": 1, "batches": [1], "memory_budget_fraction": 0.01}
            for d in self.devices
        ]
        report = compare(inputs)
        self.assertTrue(
            all(p["tokens_per_s_per_card"] is None for p in report["tables"][PLANS])
        )
        self.assertIn("没有显存可行", render_comparison(report))

    def test_workload_must_match_for_ranking(self):
        for change in (
            {"batches": [1, 4]},
            {"utilization": 0.75},
            {"context_tokens": 2048},
            {"latency_target_ms": 10},
            {"acceptance": 0.5},
        ):
            r = compare([self.devices[0], {**self.devices[0], **change}])
            self.assertNotIn(PLANS, r["tables"])
            self.assertEqual(render_comparison(r), "")

    def test_official_and_proxy_labels_survive_comparison(self):
        base = load_json(scenario_file("optimize-deepinfer-950dt").read_text())
        report = compare(
            [
                {**base, "batches": [8], "hardware": hw}
                for hw in ("950DT", "GB200", "GB300")
            ]
        )
        self.assertEqual(
            [p["evidence"] for p in report["tables"][PLANS]],
            ["official_chart_point", "sm100_proxy_point", "sm100_proxy_point"],
        )
        self.assertIn("SM100 图读数代理", render_comparison(report))

    def test_invalid_fractional_workload_identifies_plan(self):
        with self.assertRaisesRegex(ValueError, "方案 2"):
            compare([self.devices[0], {**self.devices[1], "cards": 3}])
