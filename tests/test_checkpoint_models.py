import unittest

from perf_eval.catalog import defaults
from perf_eval.kimi_draft import DRAFTERS, estimate
from perf_eval.model_registry import PROFILES
from perf_eval.optimizer import CURVE, evaluate
from perf_eval.prediction import HARDWARE


class CheckpointTests(unittest.TestCase):
    def test_supported_modes_through_optimizer_and_economics(self):
        for model in ("longcat-2.0", "kimi-k3", "kimi-k3.1-pro"):
            profile = PROFILES[model]
            modes = [("prefill", "none")] + [("decode", mode) for mode in profile["speculations"]]
            for stage, mode in modes:
                with self.subTest(model=model, stage=stage, mode=mode):
                    result = evaluate(
                        dict(
                            defaults(),
                            model=model,
                            cards=128,
                            hardware="910B",
                            stage=stage,
                            speculation=mode,
                            context_tokens=4096,
                            draft_steps=2,
                            batches=[1 / 128, 17 / 128],
                            monthly_rent_8_cards=5760,
                        )
                    )
                    for row in result["tables"][CURVE]:
                        self.assertEqual(row["status"], "ok")
                        self.assertAlmostEqual(
                            row["cost_cny_per_mtoken"], 24 / row["daily_mtokens_per_card"]
                        )
                        if stage == "decode":
                            self.assertAlmostEqual(row["user_tokens_per_s"], 1000 / row["tpot_ms"])
                            self.assertAlmostEqual(
                                row["tokens_per_s_per_card"],
                                row["user_tokens_per_s"] * row["batch"] / 128,
                            )
                        else:
                            self.assertGreater(row["ttft_ms"], 0)
                            self.assertIsNone(row["tpot_ms"])

    def test_window_and_mode_constraints(self):
        for model in ("longcat-2.0", "kimi-k3", "kimi-k3.1-pro"):
            profile = PROFILES[model]
            with self.subTest(model=model):
                with self.assertRaisesRegex(ValueError, "上下文"):
                    evaluate(
                        dict(
                            defaults(),
                            model=model,
                            speculation="none",
                            context_tokens=profile["max_context"] + 1,
                        )
                    )
                for mode, limit in profile["max_draft_steps"].items():
                    with self.assertRaisesRegex(ValueError, "最多"):
                        evaluate(dict(defaults(), model=model, speculation=mode, draft_steps=limit + 1))
                unsupported = "dspark" if model == "longcat-2.0" else "mtp"
                with self.assertRaisesRegex(ValueError, "预测配方"):
                    evaluate(dict(defaults(), model=model, speculation=unsupported))

    def test_kimi_draft_cache_geometry_and_checkpoint_bytes(self):
        def run(model, mode, context, tp):
            return estimate(model, mode, HARDWARE["910B"], 32, tp, 1, context, 3, 2.5)

        for (model, mode), draft in DRAFTERS.items():
            short = run(model, mode, 16384, 1)
            long = run(model, mode, 65536, 1)
            self.assertEqual(short[1], 2 * draft.parameters / 1e9)
            self.assertGreater(short[1], run(model, mode, 16384, 2)[1])
            if draft.window:
                self.assertEqual(short[2], long[2])
            else:
                self.assertGreater(long[2], short[2])
                self.assertGreater(long[0], short[0])
