import unittest
from dataclasses import replace
from unittest.mock import patch

from perf_eval import prediction, theory
from perf_eval.glm_kernel import Assumptions, Draft, Kernel, Model
from perf_eval.profile_ops import Ops
from perf_eval.topology import ep_phase_floor_us


class EpTopologyTests(unittest.TestCase):
    def test_phase_floor_scales_with_cross_node_ep(self):
        for ranks, expected in [(1, 0), (8, 0), (16, 25), (32, 50), (64, 100), (96, 150), (128, 200), (256, 400)]:
            with self.subTest(ranks=ranks):
                self.assertEqual(ep_phase_floor_us(ranks, 8, 100), expected)

    def test_scope_of_hardware_setting(self):
        for name, hw in prediction.HARDWARE.items():
            with self.subTest(name=name):
                expected = 100 if name in {"910B", "H20", "H200"} else 0
                self.assertEqual(hw.ep64_phase_floor_us, expected)
                self.assertEqual(prediction._ds_hw(name).ep64_phase_floor_us, expected)

    def test_floor_and_bandwidth_in_all_three_engines(self):
        for name in ("910B", "H20", "H200"):
            hw = prediction.HARDWARE[name]
            ds_hw = prediction._ds_hw(name)
            for ep in (1, 8, 16, 32, 64, 128):
                floor_us = ep_phase_floor_us(ep, 8, 100)
                for size in (1, 10_000_000):
                    with self.subTest(hardware=name, ep=ep, size=size):
                        # DeepSeek's ledger measures µs per launch and accepts bytes per peer.
                        ledger = theory.Ledger(ds_hw, True)
                        base = theory.Ledger(replace(ds_hw, ep64_phase_floor_us=0), False)
                        for phase in ("dispatch", "combine"):
                            got_us = ledger.transfer(phase, ep, size, 2)
                            if ep > 1:
                                self.assertEqual(ledger.communication[-1]["每次跨节点EP下限us"], floor_us)
                            base_us = base.transfer(phase, ep, size, 1)
                            self.assertAlmostEqual(got_us, 2 * max(floor_us, base_us))
                        # The GLM kernel uses seconds. Dispatch and combine have distinct payloads.
                        a = Assumptions(ranks=ep)
                        glm = Kernel(Model(), hw, a, Draft(), 1)
                        no_floor = replace(hw, ep64_phase_floor_us=0)
                        glm_base = Kernel(Model(), no_floor, a, Draft(), 1)
                        for element_bytes in (1, 2):
                            base_s = glm_base.ep_comm(size, 8, element_bytes)
                            self.assertAlmostEqual(glm.ep_comm(size, 8, element_bytes), max(floor_us * 1e-6, base_s))
                        # Kimi and LongCat use milliseconds and routed bytes per sender.
                        base_ms = Ops(no_floor).ep(ep, size)
                        self.assertAlmostEqual(Ops(hw).ep(ep, size), max(floor_us / 1000, base_ms))

    def test_one_phase_can_be_bandwidth_bound_while_the_other_hits_the_floor(self):
        kernel = Kernel(Model(), prediction.HARDWARE["910B"], Assumptions(ranks=64), Draft(), 1)
        self.assertAlmostEqual(kernel.ep_comm(16, 8, 1), 100e-6)
        self.assertGreater(kernel.ep_comm(16, 8, 2), 100e-6)

    def test_floor_does_not_apply_to_tp(self):
        hw = prediction.HARDWARE["910B"]
        ds_hw = prediction._ds_hw("910B")
        base = replace(hw, ep64_phase_floor_us=0)
        for tp in (1, 2, 4, 8):
            with self.subTest(tp=tp):
                self.assertEqual(Ops(hw).tp(tp, 1024), Ops(base).tp(tp, 1024))
                a = Assumptions(ranks=128)
                glm = Kernel(Model(), hw, a, Draft(), tp)
                glm_base = Kernel(Model(), base, a, Draft(), tp)
                self.assertEqual(glm.tp_comm(1), glm_base.tp_comm(1))
                ds = theory.Ledger(ds_hw, False)
                ds_base = theory.Ledger(replace(ds_hw, ep64_phase_floor_us=0), False)
                self.assertEqual(ds.transfer("AG/RS", tp, 1024, 2, tp=True),
                                 ds_base.transfer("AG/RS", tp, 1024, 2, tp=True))

    def test_model_point_uses_ep_of_replica(self):
        request = dict(hardware="H200", cards=128, stage="decode", context_tokens=1024)
        for model, module in ((prediction.DEEPSEEK, "theory"), ("glm-5.4", "glm_kernel"),
                              ("kimi-k3", "profile_ops"), ("kimi-k3.1-pro", "profile_ops"),
                              ("longcat-2.0", "profile_ops")):
            with self.subTest(model=model), patch(f"perf_eval.{module}.ep_phase_floor_us",
                                                  wraps=ep_phase_floor_us) as floor:
                prediction.model_point(dict(request, model=model), ep_ranks=64, tp=4, replica_batch=64)
                self.assertTrue(floor.called)
                self.assertEqual({call.args for call in floor.call_args_list}, {(64, 8, 100)})
