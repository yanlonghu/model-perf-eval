import unittest
import xml.etree.ElementTree as ET

from perf_eval.chart_axes import linear_ticks, tick_label
from perf_eval.optimizer_plot import charts_optimizer


def point(batch, latency, ep=8, slo=True):
    ok = latency is not None
    return {
        "batch": batch,
        "status": "ok" if ok else "out_of_memory",
        "latency_ms": latency,
        "tokens_per_s_per_card": 100 * batch if ok else None,
        "ep": ep,
        "tp": 1,
        "dp": ep,
        "replicas": 1,
        "slo_met": slo if ok else None,
    }


class OptimizerPlotTest(unittest.TestCase):
    def report(self, rows, stage="decode", target=10):
        return {
            "summary": {"stage": stage, "latency_target_ms": target},
            "tables": {"逐 batch 最优配置": rows},
        }

    def test_not_for_other_reports(self):
        self.assertEqual(charts_optimizer({"tables": {}}), "")

    def test_curves_include_units_limits_and_strategy_changes(self):
        h = charts_optimizer(
            self.report([point(1, 7), point(2, 9, ep=4), point(4, None), point(8, 12, slo=False)])
        )
        self.assertEqual(h.count("<svg "), 3)
        self.assertIn("TPOT", h)
        self.assertIn('data-metric="throughput-vs-user-speed"', h)
        self.assertIn("单卡输出吞吐", h)
        self.assertIn("batch bs-4 · 超出显存", h)
        self.assertIn("○ 超出延迟目标", h)
        self.assertIn("EP 4 / TP 1 / DP 4 / 1 副本 · 切分变化", h)
        self.assertRegex(h, r'<path d="M[\d.,]+ L[\d.,]+ M[\d.,]+" fill="none" stroke="#a82242"')

    def test_prefill_and_empty_domain(self):
        h = charts_optimizer(self.report([point(1, None)], "prefill", None))
        self.assertIn("首 token 延迟 TTFT", h)
        self.assertIn("单卡输入吞吐", h)
        self.assertIn("所选 batch 均无可行切分", h)
        self.assertNotIn("TPOT", h)

    def test_decode_orders_speed_first_and_free_rent_is_supplied(self):
        report = self.report([point(1, 20), point(2, 25)])
        html = charts_optimizer(report)
        self.assertIn("单用户输出速度 50", html)
        self.assertLess(html.index('data-metric="throughput-vs-user-speed"'), html.index("<details"))
        self.assertNotIn("rental-cost-vs-user-speed", html)
        report["summary"].update(monthly_rent_8_cards=0, utilization=0.5)
        for row in report["tables"]["逐 batch 最优配置"]:
            row["cost_cny_per_mtoken"] = 0
        html = charts_optimizer(report)
        self.assertIn('data-metric="rental-cost-vs-user-speed"', html)
        self.assertLess(html.index('data-metric="rental-cost-vs-user-speed"'), html.index("<details"))
        self.assertIn("元/百万输出 token", html)
        self.assertIn("可售利用率 50%", html)

    def test_per_card_markers_axes_and_infeasible_points(self):
        rows = [point(7, 9), point(24, 11), point(32, None), point(64, 15)]
        for row in rows:
            row.update(
                batch_per_card=row["batch"] / 32, global_batch=row["batch"], cost_cny_per_mtoken=2.4
            )
        for stage in ("decode", "prefill"):
            report = self.report(rows, stage)
            report["summary"].update(batch_scope="per_card", monthly_rent_8_cards=5760, utilization=0.5)
            html = charts_optimizer(report)
            axes = svg_axes(html)
            metrics = ["latency_ms", "tokens_per_s_per_card"]
            if stage == "prefill":
                metrics.append("cost_cny_per_mtoken")
            for metric in metrics:
                self.assertEqual(axes[metric]["x"], ["bs-0.125", "bs-0.25", "bs-0.5", "bs-1", "bs-2"])
            self.assertIn("单卡 batch（请求/卡，对数刻度）", html)
            self.assertIn("单卡 batch bs-1（全池 bs-32） · 超出显存", html)
            self.assertNotIn("全局 batch", html)
            if stage == "decode":
                self.assertEqual(html.count('data-batch="0.21875"'), 2)
                self.assertEqual(html.count('font-size="11">bs-0.21875</text>'), 2)
                self.assertIn("单卡 batch bs-0.21875（全池 bs-7） · 单用户输出速度", html)
                self.assertIn("点标签为单卡 batch", html)
                self.assertIn("按单卡 batch 查看 TPOT 与单卡吞吐", html)

    def test_single_fractional_batch_keeps_a_nonzero_axis_span(self):
        report = self.report([dict(point(1, None), batch_per_card=0.03125)])
        report["config"] = {"batch_scope": "per_card"}
        html = charts_optimizer(report)
        self.assertIn("所选单卡 batch 均无可行切分", html)
        self.assertEqual(svg_axes(html)["latency_ms"]["x"], ["bs-0.03125", "bs-0.0625"])

    def test_prefill_charges_input_and_keeps_stage_metrics(self):
        report = self.report([point(2, 97)], "prefill")
        report["summary"].update(monthly_rent_8_cards=5760, utilization=0.5)
        report["tables"]["逐 batch 最优配置"][0]["cost_cny_per_mtoken"] = 0.9
        html = charts_optimizer(report)
        self.assertIn('data-metric="cost_cny_per_mtoken"', html)
        self.assertIn("元/百万输入 token", html)
        self.assertIn("首 token 延迟 TTFT", html)
        self.assertNotIn("单用户输出速度", html)


def svg_axes(fragment):
    root = ET.fromstring(fragment.replace("data-optimizer-charts>", 'data-optimizer-charts="">'))
    return {
        svg.get("data-metric"): {
            axis: [e.text for e in svg.findall(f".//*[@data-axis-tick='{axis}']")] for axis in ("x", "y")
        }
        for svg in root.findall(".//{http://www.w3.org/2000/svg}svg")
    }


class TickLayoutTests(unittest.TestCase):
    def test_axes_enclose_data_with_matching_speed_ticks(self):
        rows = [point(3, 7.51), point(32, 12), point(97, 17.42)]
        for row, rate, cost in zip(rows, [4.16, 332.14, 918.27], [389.53, 4.88, 1.76]):
            row.update(tokens_per_s_per_card=rate, cost_cny_per_mtoken=cost)
        plots = charts_optimizer(
            {
                "summary": {"stage": "decode", "monthly_rent_8_cards": 5760, "utilization": 0.5},
                "tables": {"逐 batch 最优配置": rows},
            }
        )
        axes = svg_axes(plots)
        speed = axes["throughput-vs-user-speed"]
        cost = axes["rental-cost-vs-user-speed"]
        self.assertEqual(speed["x"], ["40", "60", "80", "100", "120", "140"])
        self.assertEqual(cost["x"], speed["x"])
        self.assertEqual(speed["y"], ["0", "200", "400", "600", "800", "1,000"])
        self.assertEqual(cost["y"], ["0", "100", "200", "300", "400"])
        self.assertEqual(axes["latency_ms"]["x"], ["bs-2", "bs-4", "bs-8", "bs-16", "bs-32", "bs-64", "bs-128"])
        for actual in (3, 32, 97):
            self.assertIn(f'data-batch="{actual}"', plots)

    def test_small_cost_and_coincident_or_tightly_spaced_speeds(self):
        for low, high in (
            (0, 0),
            (0, 0.00799),
            (0, 3.994e-7),
            (0.031, 0.031),
            (1234.01, 1234.02),
            (100, 100),
        ):
            with self.subTest(low=low, high=high):
                ticks = linear_ticks(low, high, speed_axis=low > 0)
                self.assertLessEqual(ticks[0], low)
                self.assertGreaterEqual(ticks[-1], high)
                self.assertGreater(len(ticks), 1)
                labels = [tick_label(t) for t in ticks]
                self.assertEqual(len(set(labels)), len(ticks))
                self.assertTrue(all(not s.endswith(".0") for s in labels))
                for label, value in zip(labels, ticks):
                    self.assertEqual(float(label.replace(",", "")), value)
