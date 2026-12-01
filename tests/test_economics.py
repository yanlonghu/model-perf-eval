import json
import unittest
from pathlib import Path

from perf_eval.economics import attach_decode_costs
from perf_eval.theory import evaluate


class CostTest(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "examples/theory-910b-economics.json"
        self.config = json.loads(path.read_text())
        self.fin = self.config["economics"]

    def test_economics_vs_manual_on_real_slo(self):
        tables = attach_decode_costs(evaluate(self.config), self.fin)["tables"]
        rows = tables["Decode租金收支"]
        row = next(r for r in rows if r["售价情景"] == "教学情景 · 忙价" and r["租金(元/卡日)"] == 24)
        y = row["理论输出(token/s/卡)"] * 86400 * 0.5 / 1e6
        self.assertAlmostEqual(row["每M输出租金成本(元)"], 24 / y)
        self.assertAlmostEqual(row["日盈亏(元/卡)"], y * 5 - 24)
        self.assertAlmostEqual(row["保本8卡月租(元)"], y * 5 * 240)
        self.assertAlmostEqual(row["保本输出(token/s/卡)"], 24e6 / (86400 * 0.5 * 5))
        self.assertEqual(row["8卡30天租金(元)"], 5760)
        self.assertEqual(len(tables["输出售价依据"]), 1)

    def test_infeasible_points_and_zero_price(self):
        self.config["memory_budget_fraction"] = 0.001
        report = attach_decode_costs(evaluate(self.config), self.fin)
        self.assertEqual(report["tables"]["Decode租金收支"], [])
        self.fin["tariffs"][0]["busy"] = 0
        self.config["memory_budget_fraction"] = 0.9
        first = attach_decode_costs(evaluate(self.config), self.fin)["tables"]["Decode租金收支"][0]
        self.assertIsNone(first["保本输出(token/s/卡)"])
        self.assertAlmostEqual(first["日盈亏(元/卡)"], -24)
