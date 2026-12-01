from unittest import TestCase

from perf_eval.longcat import _sum_capped
from perf_eval.model_registry import PROFILES
from perf_eval.prediction import model_point


def evaluate(hardware="H200", ep=32, tp=8, batch=8, **updates):
    req = dict(model="longcat-2.0", hardware=hardware, stage="decode", context_tokens=4096,
               speculation="none", draft_steps=0, acceptance=0.75)
    return model_point({**req, **updates}, ep, tp, batch)


class LongCatCheckpointTests(TestCase):
    def test_complete_checkpoint_reconciles_to_release_index(self):
        checkpoint_sizes = {"INT8": 2060155374336, "FP8": 2051152709632}
        groups = ("target_ep", "target_tp", "target_replicated", "draft_tp", "draft_replicated", "draft_unused")
        profile = PROFILES["longcat-2.0"]
        for kind, total in checkpoint_sizes.items():
            w = profile["weights"][kind]
            self.assertEqual(sum(w[k] for k in groups), total)
            self.assertEqual(w["real_expert"] * 768 * 38, w["target_ep"])
        self.assertEqual(profile["architecture"]["index_topk"], 2048)

    def test_placement_depends_separately_on_ep_and_tp(self):
        w = PROFILES["longcat-2.0"]["weights"]["FP8"]
        base = evaluate()["target_weights_gb_rank"]
        larger_ep = evaluate(ep=64)["target_weights_gb_rank"]
        smaller_tp = evaluate(tp=4)["target_weights_gb_rank"]
        self.assertAlmostEqual(base - larger_ep, w["target_ep"] / 64 / 1e9)
        self.assertAlmostEqual(smaller_tp - base, w["target_tp"] / 8 / 1e9)
        oom = evaluate(hardware="910B", ep=8)
        self.assertGreater(oom["memory_gb_rank"], oom["capacity_gb_rank"])
        self.assertIsNone(oom["latency_ms"])

    def test_kv_per_request_and_monotonic_context(self):
        short = evaluate(batch=1, context_tokens=1000)
        long = evaluate(batch=1, context_tokens=2000)
        per_token = 76 * (512 + 64) * 2 + 38 * (128 + 4)
        self.assertAlmostEqual(short["kv_gb_rank"], 1000 * per_token / 1e9)
        self.assertAlmostEqual(2 * short["kv_gb_rank"], long["kv_gb_rank"])
        self.assertGreaterEqual(long["latency_ms"], short["latency_ms"])
        busy_short = evaluate(ep=64, batch=32, context_tokens=65536)
        busy_long = evaluate(ep=64, batch=32, context_tokens=131072)
        self.assertGreater(busy_long["latency_ms"], busy_short["latency_ms"])

    def test_mtp_adds_one_resident_draft_and_amortizes_by_acceptance(self):
        ar = evaluate()
        one = evaluate(speculation="mtp", draft_steps=1)
        three = evaluate(speculation="mtp", draft_steps=3)
        self.assertEqual(ar["draft_weights_gb_rank"], 0)
        self.assertGreater(one["draft_weights_gb_rank"], 0)
        self.assertEqual(one["draft_weights_gb_rank"], three["draft_weights_gb_rank"])
        self.assertGreater(three["draft_ms"], one["draft_ms"])
        self.assertEqual(three["verify_positions"], 4)
        self.assertAlmostEqual(three["latency_ms"] * sum(.75**k for k in range(4)),
                               three["target_ms"] + three["draft_ms"])
        with self.assertRaises(ValueError):
            evaluate(speculation="mtp", draft_steps=4)

    def test_prefill_causal_chunks_and_partial_chunk(self):
        for n in (1, 2048, 2049, 3100):
            self.assertEqual(_sum_capped(n, 2048), sum(min(i, 2048) for i in range(1, n + 1)))
        values = [evaluate(stage="prefill", batch=1, context_tokens=length) for length in (1, 1024, 1025, 4097)]
        self.assertTrue(all(row["latency_ms"] > 0 and row["verify_positions"] is None for row in values))
        self.assertEqual([r["latency_ms"] for r in values], sorted(r["latency_ms"] for r in values))
