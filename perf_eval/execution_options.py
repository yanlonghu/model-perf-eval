"""Checkpoint and runtime combinations exposed by the prediction workbench."""

from .deepinfer_reference import BASE_URL, reference_data

DEEPSEEK = "deepseek-v4.1-flash"
DEEPINFER_DEVICES = ("GB200", "GB300", "950DT")
QUANTIZATIONS = {
    "auto": "自动（模型配方）",
    "mxfp4": "MXFP4 权重 × FP8 激活",
    "nvfp4": "NVFP4 权重 × NVFP4 激活",
}
MEGA_KERNELS = {"auto": "自动", "on": "开启", "off": "关闭"}
ACCEPTANCE_MODES = {
    "conditional": "逐步条件通过率",
    "per_position": "平均草稿接受比例（DeepInfer）",
}
ACCEPTANCE_BY_STRATEGY = {"dspark": list(ACCEPTANCE_MODES)}
EVIDENCE_LABELS = {
    "analytical": "解析估算",
    "official_chart_point": "950DT 官方图读数",
    "official_chart_interpolation": "950DT 官方图插值",
    "sm100_proxy_point": "SM100 图读数代理",
    "sm100_proxy_interpolation": "SM100 图插值代理",
}
NVIDIA_MODEL_CARD = (
    "https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4/"
    "blob/3ae9c0d3fbbea5370bd06e679d22044db15883f1/README.md"
)

# Keep form availability and server-side validation tied to the same recipes.
# Explicit FP8 is absent: native FP8 arithmetic does not change the installed weights.
_LEGACY = {
    "mega_kernels": ["auto"],
    "note": "沿用该模型的既有权重与算子配方。",
}
_NATIVE = {
    "shared_prefix": True,
    "mega_kernels": ["auto", "on", "off"],
    "note": "DeepInfer 原始检查点按 MXFP4 路由专家权重、FP8 激活估算。MegaMoE 在同一高速互联域内融合专家计算与通信。",
    "source": f"{BASE_URL}/deepinfer/model_executor/models/v4_modules/mlp.py#L179-L195",
}
_NVFP4 = {
    "min_cards": 4, "replica_cards": 4, "tp": 4,
    "speculations": ["none"], "mega_kernels": ["auto", "off"],
    "note": "NVIDIA 转换检查点。每副本 4 张 GB300、TP4、关闭投机，最多 128 个并发请求（平均 32 请求/卡）。Engram 放在 CPU，vLLM 需包含 PR #61530，性能采用解析估算。",
    "source": NVIDIA_MODEL_CARD,
}


_DEFAULT_RECIPES = {"auto": _LEGACY}
_MODEL_RECIPES = {DEEPSEEK: {
    hw: {
        "auto": _NATIVE, "mxfp4": _NATIVE,
        **({"nvfp4": _NVFP4} if hw == "GB300" else {}),
    }
    for hw in DEEPINFER_DEVICES
}}


def execution_catalog():
    return {
        "quantization_labels": QUANTIZATIONS, "mega_labels": MEGA_KERNELS,
        "acceptance_labels": ACCEPTANCE_MODES, "evidence_labels": EVIDENCE_LABELS,
        "acceptance_by_strategy": ACCEPTANCE_BY_STRATEGY,
        "default": _DEFAULT_RECIPES, "models": _MODEL_RECIPES,
        "official_decode_preset": official_decode_preset(),
    }


def recipes_for(request):
    return _MODEL_RECIPES.get(request.get("model"), {}).get(request.get("hardware"), _DEFAULT_RECIPES)


def validate_execution_options(request):
    """Validate explicit requests and fill defaults for scenarios saved before these inputs."""
    recipes = recipes_for(request)
    quantization = request.setdefault("quantization", "auto")
    mega_kernel = request.setdefault("mega_kernel", "auto")
    mode = request.setdefault("acceptance_mode", "conditional")
    if not isinstance(quantization, str) or quantization not in recipes:
        raise ValueError(
            f"{request.get('model')} / {request.get('hardware')} 的已验证量化配方可选 "
            + "、".join(recipes)
        )
    recipe = recipes[quantization]
    if mega_kernel not in recipe["mega_kernels"]:
        raise ValueError(f"当前量化配方的 mega_kernel 可选 {'、'.join(recipe['mega_kernels'])}")
    if request.get("cards", 1) < recipe.get("min_cards", 1):
        raise ValueError(f"{quantization} 每副本至少需要 {recipe['min_cards']} 张卡")
    if "speculations" in recipe and request.get("speculation", "none") not in recipe["speculations"]:
        raise ValueError(f"{quantization} 当前验证的 vLLM 配方须关闭投机")
    if mode not in tuple(ACCEPTANCE_MODES):
        raise ValueError("acceptance_mode 可选 conditional、per_position")
    available_modes = ACCEPTANCE_BY_STRATEGY.get(request.get("speculation"), ("conditional",))
    if mode != "conditional" and (request.get("stage") != "decode" or mode not in available_modes):
        raise ValueError("per_position 接受比例仅适用于 DSpark decode")
    return request


def execution_layout_allowed(request, ep_ranks, domain_ranks, tp=None):
    """ep_ranks is replica width for the TP-only NVIDIA recipe."""
    quantization = request.get("quantization", "auto")
    if quantization == "nvfp4":
        return ep_ranks == _NVFP4["replica_cards"] and (tp is None or tp == _NVFP4["tp"])
    return request.get("mega_kernel") != "on" or 1 < ep_ranks <= domain_ranks


def resolve_execution_options(request, ep_ranks, domain_ranks, tp=None):
    """Return (routed-expert format or None for legacy, MegaMoE active)."""
    validate_execution_options(request)
    if not execution_layout_allowed(request, ep_ranks, domain_ranks, tp):
        raise ValueError("当前并行切分不满足所选量化或 MegaMoE 配方")
    if request["quantization"] == "nvfp4":
        return "nvfp4", False
    if request.get("model") == DEEPSEEK and request.get("hardware") in DEEPINFER_DEVICES:
        return "mxfp4", request["mega_kernel"] != "off" and 1 < ep_ranks <= domain_ranks
    return None, False


def official_decode_preset():
    reference = reference_data("950DT")["decode"]
    conditions = reference["conditions"]
    return {
        **{k: conditions[k] for k in (
            "cards", "context_tokens", "shared_prefix_tokens", "speculation", "draft_steps",
            "acceptance_mode", "acceptance",
        )},
        "quantization": "mxfp4", "mega_kernel": "on", "stage": "decode",
        "batches": [point["batch_per_card"] for point in reference["points"]],
    }
