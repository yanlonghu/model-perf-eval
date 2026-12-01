"""Roofline accounting and capacity tests."""

import json
import unittest
from pathlib import Path

from perf_eval.theory import evaluate


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def scenario(**changes):
    config = json.loads((EXAMPLES / "theory-910b-ep64.json").read_text())
    config.update(changes)
    return evaluate(config)


class TheoryTest(unittest.TestCase):
    def test_output_units(self):
        for hardware, ep, tp in [("910B", 32, 1), ("910B", 64, 4), ("GB200", 64, 2)]:
            s = scenario(hardware=hardware, ep=ep, attention_tp=tp, scan_max_requests=1)["summary"]
            self.assertGreater(s["step_ms"], 0)
            self.assertAlmostEqual(s["tpot_ms"], s["step_ms"] / s["accepted_tokens_per_step"])
            self.assertAlmostEqual(s["tokens_per_s_per_card"], 1000 * s["requests_per_card"] / s["tpot_ms"])

    def test_strict_slo_and_memory(self):
        for ep in [32, 64]:
            report = scenario(ep=ep, scan_max_requests=32, slo_ms=[5, 10, 25])
            scan = report["tables"]["并发扫描"]
            for row in report["tables"]["按TPOT筛选"]:
                eligible = [pt for pt in scan if pt["memory_feasible"] and pt["tpot_ms"] < row["strict_tpot_lt_ms"]]
                self.assertEqual(row["tokens_per_s_per_card"], max((pt["tokens_per_s_per_card"] for pt in eligible), default=None))
        s = scenario(requests_per_card=1, scan_max_requests=1)["summary"]
        self.assertIsNone(
            scenario(scan_max_requests=1, slo_ms=[s["tpot_ms"]])["tables"]["按TPOT筛选"][0]["tpot_ms"]
        )
        result = scenario(memory_budget_fraction=0.01, scan_max_requests=1)
        self.assertFalse(result["summary"]["memory_feasible"])
        self.assertTrue(all(x["tpot_ms"] is None for x in result["tables"]["按TPOT筛选"]))

    def test_accounting(self):
        result = scenario(attention_tp=4, scan_max_requests=1)
        s = result["summary"]
        layers = result["tables"]["逐层耗时"]
        for phase, count, expected in [
            ("Verify", 40, s["verify_layers_ms"]),
            ("DSpark", 3, s["draft_layers_ms"]),
        ]:
            subset = [x for x in layers if x["阶段"] == phase]
            self.assertEqual(sum(x["重复层数"] for x in subset), count)
            self.assertAlmostEqual(sum(x["层组合计ms"] for x in subset), expected)
        self.assertAlmostEqual(
            s["step_ms"],
            sum(
                s[k]
                for k in [
                    "verify_layers_ms",
                    "verify_head_ms",
                    "draft_layers_ms",
                    "draft_extra_ms",
                ]
            ),
        )
        self.assertAlmostEqual(s["weights_gb"], sum(x["GB"] for x in result["tables"]["权重GB每卡"]))
        self.assertAlmostEqual(s["cluster_output_tps"], s["tokens_per_s_per_card"] * 64)

    def test_tp_topology_and_threshold(self):
        def attention_ag(tp, r, **overrides):
            rows = scenario(
                attention_tp=tp,
                requests_per_card=r,
                scan_max_requests=1,
                hardware_overrides=overrides,
            )["tables"]["通信组件"]
            return next(x for x in rows if x["阶段"] == "Verify" and x["通信"] == "Attention AG")

        two = attention_ag(2, 16)
        four = attention_ag(4, 16)
        self.assertEqual(two["域内带宽GB/s"], 28)
        self.assertEqual(four["域内带宽GB/s"], 84)
        self.assertEqual(two["每次启动us"], 15)
        self.assertEqual(four["每次传输us"], two["每次传输us"])
        self.assertEqual(two["效率"], 0.52)
        self.assertEqual(attention_ag(2, 17)["效率"], 0.60)
        self.assertEqual(attention_ag(2, 16, tp_threshold_bytes=two["单peer字节"])["效率"], 0.52)

    def test_invalid_inputs(self):
        for changes in [
            dict(ep=12),
            dict(attention_tp=8),
            dict(slo_ms=[False]),
            dict(context_tokens=8192),
            dict(hardware_overrides={"compute_efficiency": 1.6}),
            dict(requests_per_card=0),
            dict(accepted_tokens_per_step=7),
            dict(hardware_overrides={"foo": 1}),
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                scenario(**changes)


if __name__ == "__main__":
    unittest.main()
