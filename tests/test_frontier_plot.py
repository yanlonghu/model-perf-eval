import copy
import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from perf_eval.core import compare
from perf_eval.frontier_plot import comparison_chart


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SVG = "{http://www.w3.org/2000/svg}"


class FrontierPlotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configs = [json.loads((EXAMPLES / f"theory-910b-ep{ep}.json").read_text()) for ep in (32, 64)]
        cls.comparison = compare(configs)

    def test_real_scan_coordinates_and_legends(self):
        report = copy.deepcopy(self.comparison)
        for row in report["variants"][0]["tables"]["并发扫描"][3:]:
            row["memory_feasible"] = False
        figure = ET.fromstring(comparison_chart(report))
        lines = figure.findall(f".//{SVG}polyline")
        self.assertEqual(len(lines), 2)
        self.assertEqual(len(lines[0].get("points").split()), 3)
        self.assertNotEqual(lines[0].get("stroke"), lines[1].get("stroke"))
        text = "".join(figure.itertext())
        for label in ("EP32 · TP1", "EP64 · TP1", "token/s/用户", "token/s/卡", "131,072", "Verify 6", "每卡并发 bs-1，"):
            self.assertIn(label, text)

    def test_mismatch_and_no_feasible_curve(self):
        for field in (
            "verify_tokens",
            "draft_tokens",
            "accepted_tokens_per_step",
            "context_tokens",
        ):
            report = copy.deepcopy(self.comparison)
            s = report["variants"][1]["summary"]
            s[field] = s[field] * 2
            self.assertEqual(comparison_chart(report), "")
        report = copy.deepcopy(self.comparison)
        report["variants"][0]["tables"]["并发扫描"] = []
        self.assertEqual(comparison_chart(report), "")
        self.assertEqual(comparison_chart({"meta": {"engine": "theory"}}), "")
