import math
import unittest
from perf_eval import prediction, theory
from perf_eval.glm_kernel import Model, HARDWARE, Assumptions, Draft
from perf_eval.glm_pd import Prefill, prefill_pool


def case(model=prediction.DEEPSEEK, **changes):
    r = dict(
        model=model,
        hardware="910B",
        stage="decode",
        context_tokens=131072,
        speculation="dspark",
        draft_steps=5,
        acceptance=0.75,
    )
    r.update(changes)
    return r


class PredictionTests(unittest.TestCase):
    def test_expected_output(self):
        self.assertEqual(prediction.expected_output(1_000_000, 0), 1)
        self.assertEqual(prediction.expected_output(500_000, 1), 500001)
        for p in (0.000001, 0.75, 0.9999999999):
            self.assertAlmostEqual(prediction.expected_output(8, p), sum(p**i for i in range(9)))

    def test_compatible_physical_and_expert_shards(self):
        self.assertTrue(prediction.compatible_layout(prediction.DEEPSEEK, "910B", 48, 8))
        self.assertFalse(prediction.compatible_layout(prediction.DEEPSEEK, "910B", 48, 8, "dspark"))
        self.assertTrue(prediction.compatible_layout("glm-5.4", "910C", 256, 8))
        self.assertFalse(prediction.compatible_layout("glm-5.4", "910C", 1, 1))
        self.assertFalse(prediction.compatible_layout(prediction.DEEPSEEK, "910B", 7, 1))

    def test_ds_decode_matches_operator_baseline(self):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            p = (lo + hi) / 2
            if prediction.expected_output(5, p) > 4:
                hi = p
            else:
                lo = p
        actual = prediction.model_point(case(acceptance=p), 32, 1, 256)
        legacy = theory.evaluate(dict(requests_per_card=8, ep=32, attention_tp=1))["summary"]
        self.assertAlmostEqual(actual["latency_ms"], legacy["tpot_ms"])
        self.assertAlmostEqual(actual["target_ms"], legacy["verify_layers_ms"] + legacy["verify_head_ms"])
        self.assertAlmostEqual(actual["draft_ms"], legacy["draft_layers_ms"] + legacy["draft_extra_ms"])

    def test_draft_types_and_memory(self):
        for model in ("deepseek-v4.1-flash", "glm-5.4"):
            res = {
                name: prediction.model_point(
                    case(model, speculation=name, context_tokens=1024), 32, 2, 13
                )
                for name in ("none", "mtp", "dspark", "dflash")
            }
            self.assertEqual(res["none"]["tokens_per_step"], 1)
            self.assertEqual(res["none"]["draft_weights_gb_rank"], 0)
            self.assertEqual(res["none"]["draft_ms"], 0)
            for mode, point in res.items():
                self.assertAlmostEqual(
                    point["latency_ms"],
                    (point["target_ms"] + point["draft_ms"]) / point["tokens_per_step"],
                )
                if mode != "none":
                    self.assertGreater(point["draft_weights_gb_rank"], 0)
                    self.assertGreater(point["memory_gb_rank"], res["none"]["memory_gb_rank"])
            self.assertEqual(len({res[s]["draft_ms"] for s in res}), 4)

    def test_prefill_metrics_and_kv(self):
        cfg = case(stage="prefill", context_tokens=8192)
        p = prediction.model_point(cfg, 32, 2, 9)
        self.assertAlmostEqual(p["kv_gb_rank"], (8192 * 890 + 40 * 128 * 528) / 1e9)
        self.assertIsNone(p["verify_positions"])
        self.assertEqual(p["draft_ms"], 0)
        self.assertGreater(
            prediction.model_point(dict(cfg, context_tokens=16384), 32, 2, 9)["latency_ms"],
            p["latency_ms"],
        )
        self.assertGreater(prediction.model_point(dict(cfg), 32, 2, 33)["kv_gb_rank"], p["kv_gb_rank"])

    def test_glm_prefill_matches_kernel(self):
        cfg = case("glm-5.4", stage="prefill", hardware="H200", context_tokens=2048)
        actual = prediction.model_point(cfg, 64, 1, 64)
        original = prefill_pool(Model(), HARDWARE["H200"], Assumptions(), Draft(), 2048, Prefill())
        self.assertAlmostEqual(actual["latency_ms"] / 1000, original["prompt_batch_seconds"])
        self.assertAlmostEqual(actual["memory_gb_rank"], original["p_peak_gb_rank"])

    def test_fallback_and_full_acceptance(self):
        for mode in ("mtp", "dspark", "dflash"):
            low = prediction.model_point(case(speculation=mode, acceptance=0), 32, 2, 7)
            high = prediction.model_point(case(speculation=mode, acceptance=1), 32, 2, 7)
            self.assertEqual(low["verify_positions"], 6)
            self.assertEqual(low["tokens_per_step"], 1)
            self.assertEqual(high["tokens_per_step"], 6)
            self.assertTrue(
                all(math.isfinite(r["latency_ms"]) and r["latency_ms"] > 0 for r in (low, high))
            )
