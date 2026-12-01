"""Stage-normalization and rental arithmetic."""

import json
from pathlib import Path
import unittest

from perf_eval.measured import evaluate


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def case(name):
    return json.loads((EXAMPLES / ("measured-" + name + ".json")).read_text(encoding="utf-8"))


def table(config, key):
    return evaluate(config)["tables"][key]


class MeasuredReferenceTests(unittest.TestCase):
    def test_synthetic_decode_rental(self):
        config = case("decode-demo")
        result = evaluate(config)
        base, scenario = result["tables"]["单卡归一与延迟目标"]
        rate = 2000 / 4
        self.assertEqual(base["每卡处理吞吐(token/s)"], rate)
        self.assertEqual(scenario["每卡处理吞吐(token/s)"], 1.5 * rate)
        self.assertIsNone(scenario["该情景实测TPOT(ms)"])
        row = result["tables"]["租金与保本"][0]
        daily = rate * 86400 * 0.5 / 1e6
        self.assertAlmostEqual(row["每日计费token(M/卡)"], daily)
        self.assertAlmostEqual(row["每M计费token租金(元)"], 24 / daily)
        self.assertAlmostEqual(row["日盈亏(元/卡)"], daily * 5 - 24)

    def test_910b_variant_does_not_reuse_latency(self):
        config = case("910b-decode")
        rates = table(config, "单卡归一与延迟目标")
        self.assertAlmostEqual(rates[0]["每卡处理吞吐(token/s)"], 1000 / 13.3)
        self.assertAlmostEqual(rates[1]["每卡处理吞吐(token/s)"], 1.25 * 1000 / 13.3)
        self.assertAlmostEqual(rates[2]["每卡处理吞吐(token/s)"], 3539.4 / 16)
        self.assertIsNone(rates[1]["该情景实测TPOT(ms)"])
        config["latency_target"]["stat"] = "p99"
        self.assertEqual(table(config, "单卡归一与延迟目标")[0]["样本目标判断"], "缺少同统计口径的延迟")

    def test_prefill_credit_and_missing_ttft(self):
        config = case("910b-prefill")
        config["latency_target"] = {"ttft_ms": 5000, "stat": "p95"}
        rates = table(config, "单卡归一与延迟目标")
        obs = config["samples"][0]["observed"]
        tps = obs["miss_input_tokens"] / obs["elapsed_s"] / config["samples"][0]["cards"]
        self.assertAlmostEqual(rates[0]["每卡处理吞吐(token/s)"], tps)
        self.assertIsNone(rates[0]["该情景实测TTFT(ms)"])
        row = table(config, "租金与保本")[0]
        daily = tps * 86400 * 0.5 / 1e6
        self.assertAlmostEqual(row["日未命中输入(M/卡)"], daily)
        self.assertEqual(row["日命中输入(M/卡)"], 0)
        self.assertAlmostEqual(row["日盈亏(元/卡)"], daily * 2 - 24)

    def test_shared_cards_do_not_generate_dedicated_only_costs(self):
        config = case("decode-demo")
        config["samples"][0].update(card_scope="shared", cards=8)
        self.assertEqual(table(config, "租金与保本"), [])
        self.assertAlmostEqual(table(config, "单卡归一与延迟目标")[0]["每卡处理吞吐(token/s)"], 2000 / 8)

    def test_reported_rate_has_priority_and_timed_rate_works(self):
        config = case("decode-demo")
        obs = config["samples"][0]["observed"]
        obs.update(output_tokens=24000, elapsed_s=12, active_decode_requests=24)
        self.assertAlmostEqual(table(config, "单卡归一与延迟目标")[0]["每卡处理吞吐(token/s)"], 2000 / 4)
        del obs["system_output_tps"]
        self.assertAlmostEqual(table(config, "单卡归一与延迟目标")[0]["每卡处理吞吐(token/s)"], 500)

    def test_step_estimate_and_pending_point(self):
        config = case("decode-demo")
        sample = config["samples"][0]
        sample.update(accepted_tokens_per_step=2, observed={"step_ms": 24, "active_decode_requests": 12})
        pending = dict(sample, name="未采集", status="pending")
        for key in ["observed", "accepted_tokens_per_step", "scenarios"]:
            pending.pop(key)
        config["samples"].append(pending)
        r = evaluate(config)
        self.assertEqual(r["summary"]["待测点数"], 1)
        rate = r["tables"]["单卡归一与延迟目标"][0]
        self.assertIsNone(rate["该情景实测TPOT(ms)"])
        self.assertEqual(rate["该情景推导TPOT(ms)"], 12)
        self.assertEqual(rate["每卡处理吞吐(token/s)"], 250)
        sample["observed"].update(system_output_tps=800, latency={"stat":"mean", "tpot_ms":8})
        rate = table(config, "单卡归一与延迟目标")[0]
        self.assertEqual(rate["每卡处理吞吐(token/s)"], 200)
        self.assertEqual(rate["该情景实测TPOT(ms)"], 8)
        self.assertEqual(rate["该情景推导TPOT(ms)"], 12)
        pending["observed"] = {"step_ms":24}
        with self.assertRaises(ValueError):
            evaluate(config)

    def test_invalid_inputs(self):
        for key, val in [
            ("cards", 0),
            ("cards", 4.5),
            ("cards", True),
            ("total_cards", 3),
            ("card_scope", "prefill_proxy"),
        ]:
            with self.subTest(key=key, val=val):
                config = case("decode-demo")
                config["samples"][0][key] = val
                with self.assertRaises(ValueError):
                    evaluate(config)
        for key, val in [("hit_rates", [1]), ("hit_rates", [-1]), ("cache_model", "automatic")]:
            with self.subTest(key=key, val=val):
                config = case("910b-prefill")
                config[key] = val
                with self.assertRaises(ValueError):
                    evaluate(config)
        config = case("910b-decode")
        config["samples"][0]["observed"]["latency"]["stat"] = "p99"
        with self.assertRaises(ValueError):
            evaluate(config)
        config = case("decode-demo")
        config["finance"]["busy_token_share"] = float("nan")
        with self.assertRaises(ValueError):
            evaluate(config)
        config = case("decode-demo")
        config["samples"][0]["observed"]["elapsed_s"] = 20
        with self.assertRaises(ValueError):
            evaluate(config)
