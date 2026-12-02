import unittest

from perf_eval import optimizer, prediction
from perf_eval.execution_options import HARDWARE_FORMATS, official_decode_preset, recipes_for
from perf_eval.model_registry import MODELS
from perf_eval.routed_precision import FORMATS


def request(model=prediction.DEEPSEEK, hw="910B", **options):
    return dict({"model": model, "hardware": hw, "stage": "decode", "cards": 64,
                 "context_tokens": 1024, "speculation": "none"}, **options)


class RoutedPrecisionTests(unittest.TestCase):
    def test_device_matrix_and_kernel_for_all_models_and_both_stages(self):
        self.assertEqual(set(HARDWARE_FORMATS["910B"]), {"int8_w8a8", "int4_w4a8", "int4_w4a4"})
        self.assertEqual(HARDWARE_FORMATS["H200"], ("fp8",))
        for model in MODELS:
            for hw, formats in HARDWARE_FORMATS.items():
                for stage in ("decode", "prefill"):
                    for fmt in formats:
                        with self.subTest(model=model, hw=hw, stage=stage, fmt=fmt):
                            cfg = request(model, hw, quantization=fmt, stage=stage)
                            self.assertIn(fmt, recipes_for(cfg))
                            point = prediction.model_point(cfg, 32, 1, 32)
                            self.assertEqual(point["quantization_resolved"], fmt)
                            self.assertEqual(point["evidence"], "analytical")
                            self.assertGreater(point["target_weights_gb_rank"], 0)
        for hw, fmt in (("H20", "mxfp8"), ("950DT", "int4_w4a4"), ("910C", "fp8")):
            with self.assertRaisesRegex(ValueError, "量化选项"):
                prediction.model_point(request(hw=hw, quantization=fmt), 32, 1, 32)

    def test_scale_bytes_and_mixed_precision(self):
        d, i = 5120, 2304
        params = 3 * d * i
        self.assertEqual(FORMATS["int4_w4a8"].expert_bytes(d, i), params//2 + 4*(2*i+d))
        self.assertEqual(FORMATS["mxfp8"].expert_bytes(d, i), params + params//32)
        self.assertEqual(FORMATS["fp8"].expert_bytes(d, i), params + 4*3*(d//128)*(i//128))
        self.assertEqual(FORMATS["int4_w4a8"].input_bytes(d), d+4)
        self.assertEqual(FORMATS["int4_w4a4"].input_bytes(d), d//2+4)
        for model in MODELS:
            def fixed(fmt):
                return prediction.model_point(request(model, quantization=fmt), 32, 1, 256)
            eight, mixed, four = (fixed(fmt) for fmt in HARDWARE_FORMATS["910B"])
            self.assertGreater(eight["target_weights_gb_rank"], mixed["target_weights_gb_rank"])
            self.assertEqual(mixed["target_weights_gb_rank"], four["target_weights_gb_rank"])
            self.assertEqual(eight["kv_gb_rank"], four["kv_gb_rank"])
            if four["latency_ms"] is not None:
                self.assertGreaterEqual(mixed["latency_ms"], four["latency_ms"])

    def test_precision_recomputes_cost_and_preserves_measured_conditions(self):
        cfg = request(hw="950DT", **official_decode_preset())
        bench = prediction.model_point(cfg, 64, 1, 4096)
        self.assertEqual(bench["evidence"], "official_chart_point")
        for fmt in ("mxfp8", "mxfp4_w4a4"):
            other = prediction.model_point(dict(cfg, quantization=fmt, mega_kernel="auto"), 64, 1, 4096)
            self.assertEqual(other["evidence"], "analytical")
            self.assertEqual(other["mega_kernel_resolved"], "off")
            self.assertAlmostEqual(bench["analytical_draft_ms"], other["draft_ms"])
            self.assertNotEqual(bench["latency_ms"], other["latency_ms"])

        results = []
        for fmt in ("int8_w8a8", "int4_w4a8"):
            config = request(quantization=fmt, batch_scope="per_card", batches=[8], monthly_rent_8_cards=16800)
            row = optimizer.evaluate(config)["tables"][optimizer.CURVE][0]
            self.assertAlmostEqual(row["cost_cny_per_mtoken"], 70 / (.0432 * row["tokens_per_s_per_card"]))
            results.append(row["cost_cny_per_mtoken"])
        self.assertNotEqual(*results)
