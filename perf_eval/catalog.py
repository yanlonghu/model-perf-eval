"""Shared model, device and workload selection for the workbench and CLI."""

from .core import load_json, scenario_file
from .execution_options import execution_catalog
from .model_registry import MODELS, PROFILES

DEVICES = {
    "910B": "昇腾 910B",
    "910C": "昇腾 910C",
    "950DT": "昇腾 950DT",
    "H20": "NVIDIA H20",
    "H200": "NVIDIA H200",
    "GB200": "NVIDIA GB200",
    "GB300": "NVIDIA GB300",
}
STAGES = {"decode": "Decode", "prefill": "Prefill"}
STRATEGIES = {"none": "关闭", "mtp": "MTP", "dspark": "DSpark", "dflash": "DFlash"}


def defaults():
    return load_json(scenario_file("optimize-deepseek-910b").read_text(encoding="utf-8"))


def catalog():
    def choices(mapping):
        return [{"value": key, "label": label} for key, label in mapping.items()]

    return {
        "defaults": defaults(),
        "models": [
            {
                **choice,
                **{
                    key: PROFILES[choice["value"]][key]
                    for key in ("speculations", "max_context", "max_draft_steps")
                    if key in PROFILES[choice["value"]]
                },
            }
            for choice in choices(MODELS)
        ],
        "hardware": choices(DEVICES),
        "stages": choices(STAGES),
        "speculations": choices(STRATEGIES),
        "execution": execution_catalog(),
    }
