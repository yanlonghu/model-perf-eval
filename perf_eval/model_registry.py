"""Checkpoint-specific constraints used by the form, optimizer, and prediction kernels."""

import json
from pathlib import Path

PROFILE_DIR = Path(__file__).with_name("profiles")
ORIGINAL_MODELS = {
    "deepseek-v4.1-flash": ("DeepSeek V4.1 Flash", 384),
    "glm-5.4": ("GLM-5.4", 256),
}
PROFILES = {
    name: {
        "id": name,
        "label": label,
        "experts": experts,
        "speculations": ["none", "mtp", "dspark", "dflash"],
    }
    for name, (label, experts) in ORIGINAL_MODELS.items()
}
for path in sorted(PROFILE_DIR.glob("*.json"), key=lambda item: item.stem):
    with path.open(encoding="utf-8") as file:
        profile = json.load(file)
    PROFILES[profile["id"]] = profile
MODELS = {name: profile["label"] for name, profile in PROFILES.items()}


def validate_model_options(request):
    profile = PROFILES[request["model"]]
    limit = profile.get("max_context")
    mode = request["speculation"]
    if mode not in profile["speculations"]:
        allowed = "、".join(profile["speculations"])
        raise ValueError(f"{profile['label']} 的预测配方支持 {allowed}，请选择其中一项")
    max_steps = profile.get("max_draft_steps", {}).get(mode)
    if max_steps is not None and request["draft_steps"] > max_steps:
        raise ValueError(f"{profile['label']} 的 {mode} 草稿最多支持 {max_steps} 个候选 token")
    # A speculating decoder must also fit the proposed continuation in the model context.
    length = request["context_tokens"]
    if limit is not None and length + request["draft_steps"] > limit:
        raise ValueError(f"{profile['label']} 的上下文与草稿位置之和须在 {limit:,} 个 token 以内")
