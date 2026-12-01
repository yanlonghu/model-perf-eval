"""Workbench requests shared by the local server and the GitHub Pages worker."""

from .catalog import catalog
from .core import EXAMPLES, compare, evaluate, load_json, scenario_title
from .report import render


def handle_request(route, body=None):
    if route == "/api/optimizer":
        return catalog()
    if route == "/api/examples":
        presets = []
        for path in sorted(EXAMPLES.glob("*.json")):
            cfg = load_json(path.read_text(encoding="utf-8"))
            presets.append({"id": path.stem, "title": scenario_title(cfg), "config": cfg})
        return presets
    cfg = load_json(body)
    if route == "/api/run":
        report = evaluate(cfg)
    elif route == "/api/compare":
        if not isinstance(cfg, list):
            raise ValueError("对比请求须包含场景数组")
        report = compare(cfg)
    else:
        raise ValueError("未知的评估请求")
    return {"report": report, "html": render(report)}
