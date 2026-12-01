import unittest

from perf_eval.kimi import _mean_clipped
from perf_eval.model_registry import PROFILES
from perf_eval.prediction import model_point


def estimate(model="kimi-k3", *, stage="decode", context=8192, ep=64, tp=8, batch=1, **options):
    request = {"model": model, "hardware": "910B", "stage": stage, "context_tokens": context}
    request.update(options)
    return model_point(request, ep, tp, batch)


class KimiCheckpointTests(unittest.TestCase):
    def test_text_bytes_sharding_and_vision_exclusion(self):
        cases = (("kimi-k3", 1_560_860_324_864), ("kimi-k3.1-pro", 1_561_217_377_280))
        for name, full in cases:
            with self.subTest(model=name):
                b = PROFILES[name]["checkpoint_bytes"]
                self.assertEqual(b["text"] + 894_717_952, full)
                self.assertEqual(b["on_tp"] + b["on_ep"] + b["replicated"], b["text"])
                self.assertEqual(b["on_ep"], 92 * 896 * 3 * 3584 * 3072 * 17 // 32)
                rank = estimate(name)
                self.assertAlmostEqual(
                    rank["target_weights_gb_rank"] * 1e9,
                    b["on_tp"] / 8 + b["on_ep"] / 64 + b["replicated"],
                )
                more_experts = estimate(name, ep=32)
                self.assertIsNone(more_experts["latency_ms"])
                self.assertAlmostEqual(
                    more_experts["target_weights_gb_rank"] - rank["target_weights_gb_rank"],
                    b["on_ep"] / 64e9,
                )

    def test_replicated_token_cache_and_sharded_kda(self):
        for name, bytes_per_token in (("kimi-k3", 13824), ("kimi-k3.1-pro", 16992)):
            with self.subTest(model=name):
                length = 2048
                short = estimate(name, context=length)
                long = estimate(name, context=length * 2)
                conv = 3 * 96 * 128 * 3 * 2
                state = 96 * 128 * 128 * 4
                self.assertAlmostEqual(
                    short["kv_gb_rank"] * 1e9, length * bytes_per_token + 69 * (state + conv) / 8
                )
                self.assertAlmostEqual(
                    (long["kv_gb_rank"] - short["kv_gb_rank"]) * 1e9, length * bytes_per_token, places=5
                )
                more_heads = estimate(name, context=length, tp=4)
                self.assertAlmostEqual(
                    (more_heads["kv_gb_rank"] - short["kv_gb_rank"]) * 1e9,
                    69 * (state + conv) / 8,
                    places=5,
                )

    def test_causal_sparsity_crosses_cap_and_chunk_boundaries(self):
        for start, rows in ((1, 1024), (1, 2048), (2030, 72), (2049, 9), (1025, 8192)):
            brute = sum(min(i, 2048) for i in range(start, start + rows)) / rows
            self.assertEqual(_mean_clipped(start, rows, 2048), brute)
        for n in ("kimi-k3", "kimi-k3.1-pro"):
            a = estimate(n, stage="prefill", context=1024)
            b = estimate(n, stage="prefill", context=1025)
            c = estimate(n, stage="prefill", context=4097)
            self.assertIsNone(a["verify_positions"])
            self.assertGreater(b["latency_ms"], a["latency_ms"])
            self.assertGreater(c["latency_ms"], b["latency_ms"])

    def test_long_context_dense_sparse_separation(self):
        # Batch=8 saturates all eight attention lanes of the same EP64/TP8 layout.
        for context, expected in ((128, "kimi-k3"), (524288, "kimi-k3.1-pro")):
            latency = {
                m: estimate(m, context=context, batch=8)["latency_ms"]
                for m in ("kimi-k3", "kimi-k3.1-pro")
            }
            self.assertTrue(all(t is not None for t in latency.values()))
            self.assertEqual(min(latency, key=latency.get), expected)

    def test_no_native_mtp_and_context_limit(self):
        with self.assertRaises(ValueError):
            estimate(speculation="mtp", draft_steps=1, acceptance=0.5)
        with self.assertRaises(ValueError):
            estimate(context=1048577)
        for model in ("kimi-k3", "kimi-k3.1-pro"):
            self.assertEqual(PROFILES[model]["architecture"]["native_mtp_layers"], 0)
