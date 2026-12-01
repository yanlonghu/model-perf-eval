import unittest

from perf_eval.catalog import DEVICES, MODELS, catalog
from perf_eval.execution_options import (
    DEEPSEEK, execution_layout_allowed, resolve_execution_options, validate_execution_options,
)


class ExecutionOptionTests(unittest.TestCase):
    def setUp(self):
        self.base = dict(model=DEEPSEEK, hardware="GB300", stage="decode", cards=64,
                         speculation="dspark")

    def test_catalog_matches_validator_and_resolver_for_all_model_device_pairs(self):
        registry = catalog()["execution"]
        for model in MODELS:
            for hw in DEVICES:
                recipes = registry["models"].get(model, {}).get(hw, registry["default"])
                for quant in (*registry["quantization_labels"], "fp8", "int4"):
                    request = dict(self.base, model=model, hardware=hw, quantization=quant,
                                   speculation="none")
                    if quant not in recipes:
                        with self.assertRaises(ValueError):
                            validate_execution_options(request)
                        continue
                    for mega in registry["mega_labels"]:
                        request["mega_kernel"] = mega
                        if mega not in recipes[quant]["mega_kernels"]:
                            with self.assertRaises(ValueError):
                                validate_execution_options(request)
                            continue
                        fmt, active = resolve_execution_options(request, 4, 72, tp=4)
                        if recipes is registry["default"]:
                            self.assertEqual((fmt, active), (None, False))
                        elif quant == "nvfp4":
                            self.assertEqual((fmt, active), ("nvfp4", False))
                        else:
                            self.assertEqual((fmt, active), ("mxfp4", mega != "off"))

    def test_fusion_boundary_and_nvfp4_runtime(self):
        self.assertEqual(resolve_execution_options(dict(self.base), 128, 72), ("mxfp4", False))
        self.assertFalse(execution_layout_allowed(dict(self.base, mega_kernel="on"), 128, 72))
        self.assertEqual(resolve_execution_options(dict(self.base), 64, 72), ("mxfp4", True))
        nv = dict(self.base, quantization="nvfp4", speculation="none")
        for ranks, tp in ((4, 1), (8, 4), (1, 1)):
            self.assertFalse(execution_layout_allowed(nv, ranks, 72, tp))
        for fields in ({"cards": 2}, {"hardware": "GB200"}, {"speculation": "mtp"},
                       {"mega_kernel": "on"}, {"hardware": "950DT"}):
            with self.assertRaises(ValueError):
                validate_execution_options(dict(nv, **fields))

    def test_deepinfer_preset_and_acceptance(self):
        preset = catalog()["execution"]["official_decode_preset"]
        self.assertEqual((preset["context_tokens"], preset["shared_prefix_tokens"]), (131072, 126976))
        self.assertEqual(preset["batches"], [8, 16, 32, 64, 128, 256])
        self.assertEqual(1 + preset["draft_steps"] * preset["acceptance"], 3.25)
        self.assertEqual(validate_execution_options(dict(self.base, **preset))["acceptance_mode"],
                         "per_position")
        self.assertEqual(validate_execution_options(self.base)["acceptance_mode"], "conditional")
        for fields in ({"speculation": "mtp"}, {"stage": "prefill"}, {"speculation": "none"}):
            with self.assertRaises(ValueError):
                validate_execution_options(dict(self.base, acceptance_mode="per_position", **fields))
