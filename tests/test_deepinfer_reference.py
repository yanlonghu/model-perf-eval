import unittest

from perf_eval.deepinfer_reference import decode_reference, reference_data


def calibration(**overrides):
    config = dict(hardware="950DT", ep=64, tp=1, replica_batch=64 * 64,
                  context=131072, steps=3, mode="dspark", quantization="mxfp4",
                  mega_kernel=True, tau=3.25)
    return decode_reference(**{**config, **overrides})


class DeepInferReferenceTests(unittest.TestCase):
    def test_points_including_endpoints_and_platform_labels(self):
        for hw in ("950DT", "GB200", "GB300"):
            reference = reference_data(hw)
            for point in reference["decode"]["points"]:
                b = point["batch_per_card"]
                expected = "official_chart_point" if hw == "950DT" else "sm100_proxy_point"
                fit = calibration(hardware=hw, replica_batch=64 * b)
                self.assertEqual(fit["evidence"], expected)
                self.assertEqual(fit["source"], reference["decode"]["source"])
                self.assertAlmostEqual(fit["tokens_per_s_per_card"], point["tokens_per_s_per_card"])
                self.assertAlmostEqual(fit["step_ms"], 3.25 * fit["latency_ms"])
                self.assertAlmostEqual(fit["user_tokens_per_s"], 1000 / fit["latency_ms"])
                self.assertAlmostEqual(fit["tokens_per_s_per_card"], b * fit["user_tokens_per_s"])
        self.assertAlmostEqual(calibration()["tokens_per_s_per_card"], 8390.4)
        self.assertAlmostEqual(calibration(hardware="GB300")["tokens_per_s_per_card"], 18041.6)
        self.assertEqual(reference_data("GB200"), reference_data("GB300"))

    def test_interpolate_step_at_interior_batch_and_never_extrapolate(self):
        fit = calibration(replica_batch=96 * 64)
        low = calibration(replica_batch=64 * 64)
        high = calibration(replica_batch=128 * 64)
        self.assertEqual(fit["evidence"], "official_chart_interpolation")
        self.assertAlmostEqual(fit["step_ms"], (low["step_ms"] + high["step_ms"]) / 2)
        self.assertEqual(calibration(hardware="GB200", replica_batch=96 * 64)["evidence"],
                         "sm100_proxy_interpolation")
        for batch in (7, 257):
            self.assertIsNone(calibration(replica_batch=batch * 64))

    def test_other_workloads_and_unbalanced_dp_do_not_claim_calibration(self):
        for args in (dict(hardware="910B"), dict(ep=32), dict(tp=2), dict(replica_batch=4097),
                     dict(context=131071), dict(steps=4), dict(mode="mtp"), dict(mode="none"),
                     dict(quantization="fp8"), dict(mega_kernel=False), dict(mega_kernel="auto"),
                     dict(tau=1 + .75 + .75**2 + .75**3)):
            with self.subTest(args=args):
                self.assertIsNone(calibration(**args))

    def test_conditions_and_chunk_metrics_for_prefill_reference(self):
        for hw, count in (("950DT", 8), ("GB200", 4), ("GB300", 4)):
            ref = reference_data(hw)
            self.assertEqual(ref["prefill"]["conditions"]["cards"], count)
            self.assertEqual(ref["prefill"]["conditions"]["decoder_replay_tokens"], 140)
            self.assertTrue(ref["decode"]["source"].endswith(".png"))
            for row in ref["prefill"]["points"]:
                self.assertGreater(row["noncached_input_tokens_per_s_per_card"], 0)
                self.assertGreater(row["step_ms"], 0)
                self.assertIn("token_budget_per_dp_rank", row)
                self.assertNotIn("latency_ms", row)
        self.assertIsNone(reference_data("H200"))
