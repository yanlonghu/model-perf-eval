import unittest

from perf_eval import optimizer, prediction
from perf_eval.core import evaluate
from perf_eval.execution_options import official_decode_preset
from perf_eval.report import render


def scenario(hardware="950DT", **options):
    return {"kind": "optimizer", "title": "参考曲线检查", "model": prediction.DEEPSEEK,
            "hardware": hardware, "batch_scope": "per_card", **official_decode_preset(),
            "batches": [64], **options}


class CalibrationIntegrationTests(unittest.TestCase):
    def test_reference_drives_latency_cost_and_report(self):
        for hw, evidence, tps in (("950DT", "official_chart_point", 8390.4),
                                  ("GB200", "sm100_proxy_point", 18041.6),
                                  ("GB300", "sm100_proxy_point", 18041.6)):
            with self.subTest(hw=hw):
                result = evaluate(scenario(hw, monthly_rent_8_cards=24000))
                row = next(r for r in result["tables"][optimizer.CANDIDATES] if r["ep"] == 64 and r["tp"] == 1)
                self.assertEqual(row["evidence"], evidence)
                self.assertEqual(row["quantization_resolved"], "mxfp4")
                self.assertEqual(row["mega_kernel_resolved"], "on")
                self.assertAlmostEqual(row["tokens_per_s_per_card"], tps)
                self.assertAlmostEqual(row["step_ms"], 3.25 * row["tpot_ms"])
                self.assertAlmostEqual(row["cost_cny_per_mtoken"], 100 / (tps * 0.0432))
                self.assertAlmostEqual(row["analytical_latency_ms"], (row["analytical_target_ms"] + row["analytical_draft_ms"]) / 3.25)
                self.assertIsNone(row["target_ms"])
                self.assertIsNone(row["draft_ms"])
                self.assertEqual(len(result["tables"]["DeepInfer 官方参照"]), 6)
                html = render(result)
                self.assertIn("data-official-reference", html)
                self.assertIn(row["source"], html)

    def test_calibration_requires_the_actual_prefix_and_published_recipe(self):
        req = scenario()
        point = lambda cfg: prediction.model_point(cfg, 64, 1, 1024)
        warm = point(req)
        cold = point(dict(req, shared_prefix_tokens=0))
        self.assertGreater(cold["kv_gb_rank"], warm["kv_gb_rank"])
        self.assertAlmostEqual(cold["kv_gb_rank"] - warm["kv_gb_rank"], 15 * 890 * 126976 / 1e9)
        self.assertEqual(cold["evidence"], "analytical")
        for cfg in (dict(req, mega_kernel="off"), dict(req, acceptance_mode="conditional"),
                    dict(req, context_tokens=131073), dict(req, shared_prefix_tokens=126975)):
            self.assertEqual(point(cfg)["evidence"], "analytical")
        self.assertEqual(prediction.model_point(req, 64, 1, 64*48)["evidence"], "official_chart_interpolation")
        self.assertEqual(prediction.model_point(req, 64, 1, 64*257)["evidence"], "analytical")

    def test_prefill_reference_and_nvfp4_capacity(self):
        cfg = scenario(stage="prefill", shared_prefix_tokens=0, acceptance_mode="conditional", batches=[1])
        r = evaluate(cfg)
        table = r["tables"]["DeepInfer 官方参照"]
        self.assertIn("noncached_input_tokens_per_s_per_card", table[0])
        self.assertNotIn("ttft_ms", table[0])
        self.assertEqual(r["tables"][optimizer.CURVE][0]["evidence"], "analytical")
        with self.assertRaisesRegex(ValueError, "共享前缀"):
            evaluate(dict(cfg, shared_prefix_tokens=20))
        nv = scenario("GB300", cards=8, speculation="none", acceptance_mode="conditional",
                      shared_prefix_tokens=0, quantization="nvfp4", mega_kernel="auto", batches=[32, 33])
        r = evaluate(nv)
        fit, beyond = r["tables"][optimizer.CURVE]
        self.assertEqual((fit["ep"], fit["tp"], fit["dp"], fit["replica_cards"], fit["replicas"]), (1, 4, 1, 4, 2))
        self.assertEqual(fit["evidence"], "analytical")
        self.assertGreater(fit["host_engram_gb_node"], 100)
        self.assertEqual(beyond["status"], "no_layout")
