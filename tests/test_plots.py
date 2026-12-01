import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

from perf_eval.measured import evaluate
from perf_eval.plots import charts


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
NS = {"s": "http://www.w3.org/2000/svg"}


def chart(report):
    figure = ET.fromstring(charts(report))
    svgs = figure.findall("s:svg", NS)
    assert len(svgs) == 1 and svgs[0].get("role") == "img"
    return svgs[0]


class ChartsTest(unittest.TestCase):
    def test_strict_slo_and_missing_value(self):
        svg = chart(
            {
                "tables": {
                    "按TPOT筛选": [
                        {"strict_tpot_lt_ms": 5, "tpot_ms": None, "tokens_per_s_per_card": None},
                        {"strict_tpot_lt_ms": 8, "tpot_ms": 8, "tokens_per_s_per_card": 8765},
                        {
                            "strict_tpot_lt_ms": 10,
                            "tpot_ms": 9.5,
                            "tokens_per_s_per_card": 320,
                            "requests_per_card": 3,
                        },
                    ]
                }
            }
        )
        desc = svg.find("s:desc", NS).text
        self.assertEqual(desc.count("无可行点"), 2)
        self.assertNotIn("8765", desc)
        self.assertIn("320 输出 token/s/卡", desc)
        self.assertIn("每卡并发 bs-3", desc)
        self.assertEqual(len(svg.findall(".//s:rect", NS)), 2)

    def test_glm_common_slo_and_both_endpoints(self):
        rows = []
        for device, start, end, threshold in [("A", 4, 7, 5), ("A", 4, 7, 10), ("B", 8, 10, 10)]:
            rows.append(
                dict(
                    hardware=device,
                    batch=8,
                    tp=2,
                    status="pass",
                    start_tpot_ms=start,
                    end_tpot_ms=end,
                    slo_ms=threshold,
                )
            )
        rows.append(dict(hardware="C", status="no_feasible_point", slo_ms=10))
        svg = chart({"tables": {"首末 token SLO": rows}})
        desc = svg.find("s:desc", NS).text
        self.assertIn("B · 末 token，10 理论 TPOT", desc)
        self.assertIn("全局 batch bs-8，TP 2", desc)
        self.assertIn("C。此目标下无可行点", desc)
        self.assertEqual(len(svg.findall(".//s:rect", NS)), 8)

    def test_public_decode_samples_and_xml_escaping(self):
        config = json.loads((EXAMPLES / "measured-910b-decode.json").read_text())
        config["samples"][0]["name"] = '<外部 & "样本">'
        svg = chart(evaluate(config))
        desc = svg.find("s:desc", NS).text
        self.assertIn('<外部 & "样本">', desc)
        self.assertIn("75.19", desc)
        self.assertIn("28.6 ms", desc)
        self.assertIn("该样本超出目标", desc)
        self.assertNotIn("假设吞吐提高", desc)
        self.assertEqual(svg.findall(".//script"), [])

    def test_prefill_only_deduplicated_rent_ceiling_by_cache_and_price(self):
        config = json.loads((EXAMPLES / "measured-910b-prefill.json").read_text())
        figure = charts(evaluate(config))
        self.assertIn("命中处理开销为零", figure)
        svg = ET.fromstring(figure).find("s:svg", NS)
        desc = svg.find("s:desc", NS).text
        self.assertEqual(desc.count("输入命中率"), 8)
        self.assertIn("99% · 忙价", desc)
        self.assertIn("99% · 闲价", desc)

    def test_pd_pool_denominator_and_unavailable_point(self):
        rows = [
            {
                "hardware": "A",
                "d_slo_ms": 10,
                "status": "pass",
                "output_tps_all_cards": 35,
                "p_cards": 4,
                "d_cards": 4,
                "bottleneck": "D",
            },
            {"hardware": "B", "status": "no_decode_slo_point", "output_tps_all_cards": 999},
        ]
        svg = chart({"tables": {"独立 P、D 池容量": rows, "首末 token SLO": []}})
        desc = svg.find("s:desc", NS).text
        self.assertIn("35 输出 token/s/卡（P＋D）", desc)
        self.assertIn("D 侧无达标配置", desc)
        self.assertNotIn("999", desc)

    def test_unknown_report_has_no_chart(self):
        self.assertEqual(charts({"tables": {}}), "")
