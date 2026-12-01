import unittest

from perf_eval import prediction, theory
from perf_eval.deepseek_execution import (
    ExpertExecution, HOST_ENGRAM_BYTES, MXFP4_WEIGHT_BYTES,
    NVFP4_BLOCK_BYTES, NVFP4_SCALAR_BYTES,
)


def request(hw="GB300", **fields):
    return {
        "model": prediction.DEEPSEEK, "hardware": hw, "stage": "decode",
        "speculation": "none", "context_tokens": 8192, **fields,
    }


class DeepSeekExecutionTest(unittest.TestCase):
    def test_native_moe_overlap_respects_both_transport_floors(self):
        hw = prediction._ds_hw("GB300")
        def layer(mega):
            ledger = theory.Ledger(hw, True)
            execution = ExpertExecution("mxfp4", mega, 15000)
            duration, _ = execution.layer(ledger, 64, 1, 4, 4, 384, 6, 7, 24)
            return duration, ledger

        fused, ledger = layer(True)
        separate, _ = layer(False)
        self.assertLess(fused, separate)
        self.assertEqual(len(ledger.components), 1)
        self.assertEqual(fused, max(
            ledger.components[0]["每次预测us"], sum(r["每次总us"] for r in ledger.communication)
        ))
        self.assertEqual(len(ledger.communication), 2)
        self.assertGreaterEqual(fused, 2 * hw.ep64_phase_floor_us)
        flops = 2 * (4 + 24) * theory.EXPERT_PARAMS
        self.assertAlmostEqual(
            ledger.components[0]["每次计算us"], flops / (hw.low_tflops * 1e6 * hw.compute_efficiency)
        )

    def test_eplb_weights_cover_backbone_and_active_draft(self):
        for ep in (4, 64):
            main, draft = prediction._ds_weights(ep, 1, False, "mxfp4")
            old_main, old_draft = prediction._ds_weights(ep, 1, False)
            slots = max(1, 32 // ep)
            self.assertAlmostEqual(main - old_main, 40 * (slots - 1) * MXFP4_WEIGHT_BYTES / 1e9)
            self.assertAlmostEqual(draft - old_draft, 3 * slots * MXFP4_WEIGHT_BYTES / 1e9)
        self.assertEqual(prediction.expected_output(3, 0.75, "per_position"), 3.25)
        self.assertAlmostEqual(prediction.expected_output(3, 0.75), 2.734375)

    def test_nvidia_checkpoint_tp_shards_and_host_storage(self):
        point = prediction.model_point(request(quantization="nvfp4", cards=4), 4, 4, 16)
        self.assertEqual(point["expert_parallel_ranks"], 1)
        self.assertEqual(point["mega_kernel_resolved"], "off")
        self.assertEqual(point["host_engram_gb_node"], HOST_ENGRAM_BYTES / 1e9)
        self.assertAlmostEqual(HOST_ENGRAM_BYTES / 1024**3, 97.2777, places=3)
        self.assertEqual(point["target_routed_expert_bytes_rank"], NVFP4_BLOCK_BYTES / 4 + NVFP4_SCALAR_BYTES)
        self.assertEqual(point["draft_weights_gb_rank"], 0)
        self.assertAlmostEqual(point["target_weights_gb_rank"], 79.713, places=3)
        ledger = theory.Ledger(prediction._ds_hw("GB300"), True)
        e = ExpertExecution("nvfp4", False, 15000)
        e.layer(ledger, 4, 4, 16, 16, 384, 6, 0, 0)
        self.assertEqual([item["通信"] for item in ledger.communication], ["MoE TP AllReduce"])
        route = ledger.components[1]
        self.assertAlmostEqual(route["每次计算us"], route["每次FLOPs"] / (15000e6 * 0.52))
        self.assertLess(route["每次HBM字节"], 16 * 6 * (NVFP4_BLOCK_BYTES / 4 + 200_000))

    def test_resolved_moe_breakdown_decode_and_prefill(self):
        for hw in ("GB200", "GB300", "950DT"):
            for stage in ("prefill", "decode"):
                cfg = request(hw, stage=stage)
                a = prediction.model_point(cfg, 64, 1, 256)
                b = prediction.model_point(dict(cfg, mega_kernel="off"), 64, 1, 256)
                self.assertEqual((a["quantization_resolved"], a["mega_kernel_resolved"]), ("mxfp4", "on"))
                self.assertLess(a["target_moe_ms"], b["target_moe_ms"])
                self.assertAlmostEqual(b["target_ms"] - a["target_ms"], b["target_moe_ms"] - a["target_moe_ms"])
                self.assertEqual(a["draft_moe_ms"], 0)
        a = prediction.model_point(request("GB200"), 128, 1, 256)
        self.assertEqual(a["mega_kernel_resolved"], "off")
        with self.assertRaises(ValueError):
            prediction.model_point(request("GB200", mega_kernel="on"), 128, 1, 256)

    def test_draft_acceptance_and_accounting(self):
        cfg = request(speculation="dspark", draft_steps=3, acceptance=0.75, acceptance_mode="per_position")
        ds = prediction.model_point(cfg, 32, 1, 256)
        self.assertEqual(ds["tokens_per_step"], 3.25)
        self.assertGreater(ds["draft_moe_ms"], 0)
        self.assertLess(ds["draft_moe_ms"], ds["draft_ms"])
        self.assertLess(ds["target_moe_ms"], ds["target_ms"])
        self.assertAlmostEqual(ds["latency_ms"], (ds["target_ms"] + ds["draft_ms"]) / 3.25)
