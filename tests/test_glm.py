"""GLM model proxy and end-to-end resource accounting invariants."""

import json
import unittest
from pathlib import Path

from perf_eval.core import evaluate
from perf_eval.glm_kernel import Assumptions, Draft, HARDWARE, Kernel, Model, hot_rank_routes


ROOT = Path(__file__).resolve().parents[1]


class GlmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "examples/glm-54.json").read_text())
        cls.report = evaluate(cls.config)

    def test_slo_and_cost(self):
        rows = self.report["tables"]["首末 token SLO"]
        self.assertEqual({r["hardware"] for r in rows}, set(self.config["devices"]))
        self.assertTrue(any(r["status"] == "pass" for r in rows))
        for r in rows:
            if r["status"] == "pass":
                self.assertLessEqual(max(r["start_tpot_ms"], r["end_tpot_ms"]), r["slo_ms"])
                self.assertGreater(r["card_tps"], 0)
                self.assertIsNone(r["cost_cny_per_m"])
            else:
                self.assertIsNone(r["card_tps"])

    def test_time_group_count_and_effective_yield(self):
        summary = self.report["summary"]
        self.assertEqual(summary["target_timing_groups"], 213)
        self.assertEqual(summary["verify_positions"], 4)
        self.assertEqual(summary["output_tokens_per_round"], 2.25)
        for r in self.report["tables"]["入选点分解"]:
            self.assertGreater(r["draft_ms"], 0)
            self.assertAlmostEqual(r["tpot_ms"], (r["draft_ms"] + r["target_ms"]) / 2.25)
            self.assertAlmostEqual(r["pool_tps"] / r["cards"], r["card_tps"])
            self.assertEqual(r["cards"], 32 if r["hardware"] == "910C" else 64)

    def test_end_token_can_rule_out_start_only_hit(self):
        cfg = dict(self.config, devices=["H20"], tp=[8], batch_candidates=[1], slo_ms=[1000])
        both = evaluate(cfg)["tables"]["首末 token SLO"][0]
        cfg["slo_ms"] = [(both["start_tpot_ms"] + both["end_tpot_ms"]) / 2]
        self.assertEqual(evaluate(cfg)["tables"]["首末 token SLO"][0]["status"], "no_feasible_point")
        self.assertEqual(
            evaluate(dict(cfg, output_tokens=1))["tables"]["首末 token SLO"][0]["status"], "pass"
        )

    def test_repeated_layers_add_window_kv_only(self):
        base = Kernel(Model(repeat_moe_layers=0), HARDWARE["H20"], Assumptions(), Draft(), 8)
        repeated = Kernel(Model(), HARDWARE["H20"], Assumptions(), Draft(), 8)
        a, b = base.memory(1, 131072, False), repeated.memory(1, 131072, False)
        self.assertEqual(a["target_weights_gb"], b["target_weights_gb"])
        self.assertAlmostEqual(b["kv_gb_rank"] - a["kv_gb_rank"], 28 * 128 * (512 + 2 * 64) / 1e9)

    def test_ar_zero_draft_and_capacity(self):
        cfg = dict(self.config, devices=["H200"], mode="ar", tp=[1], batch_candidates=[128], slo_ms=[30])
        result = evaluate(cfg)
        row = result["tables"]["入选点分解"][0]
        self.assertEqual(row["draft_ms"], 0)
        self.assertEqual(result["summary"]["output_tokens_per_round"], 1)
        self.assertAlmostEqual(row["tpot_ms"], row["target_ms"])
        no_mem = evaluate(dict(cfg, hardware_overrides={"H200": {"memory_gb": 1}}))
        self.assertEqual(no_mem["tables"]["可行最短 TPOT"][0]["status"], "out_of_memory")
        self.assertFalse(no_mem["tables"]["吞吐前沿"])

    def test_custom_routing_and_invalid_inputs(self):
        self.assertEqual(hot_rank_routes(1, 2, 2, 2), (1.0, 1.0))
        for updates in [
            {"draft": {"acceptance": 0}},
            {"tp": [3]},
            {"mode": "foo"},
            {"model": {"index_layers": 100}},
            {"assumptions": {"hbm_efficiency": 1.4}},
            {"batch_candidates": [True]},
            {"devices": ["H9000"]},
        ]:
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                evaluate(dict(self.config, **updates))

    def test_cold_prefill_pd_capacity(self):
        cfg = json.loads((ROOT / "examples/glm-54-pd.json").read_text())
        r = evaluate(cfg)
        stages = {row["hardware"]: row for row in r["tables"]["冷启动 Prefill"]}
        pools = {row["hardware"]: row for row in r["tables"]["独立 P、D 池容量"]}
        self.assertEqual(set(stages), set(pools))
        for hw, p in stages.items():
            pd = pools[hw]
            self.assertGreater(p["input_tps_per_card"], 0)
            self.assertEqual(p["p_timing_groups"], 128 * 212 + 1)
            self.assertIsNone(pd["cost_cny_per_m_output"])
            if pd["status"] == "pass":
                self.assertAlmostEqual(pd["output_tps_all_cards"], pd["requests_s"] * cfg["output_tokens"] / (pd["p_cards"] + pd["d_cards"]))
        cfg["prefill"]["kv_link_gb_s"] = 0.0001
        cfg["devices"] = ["GB300"]
        self.assertEqual(evaluate(cfg)["tables"]["独立 P、D 池容量"][0]["bottleneck"], "KV")
