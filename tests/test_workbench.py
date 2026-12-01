from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import csv
import json
import tempfile
import threading
import unittest
from pathlib import Path

from perf_eval.core import compare, evaluate, load_json, scenario_file, sweep
from perf_eval.report import dump_report, render
from perf_eval.web import Handler


def example(name):
    return load_json(scenario_file(name).read_text(encoding="utf-8"))


class CoreTests(unittest.TestCase):
    def test_scans_independent_and_reproducible(self):
        base = example("transformer-gqa")
        report = sweep(base, {"workload.tp": [1, 2], "workload.batch": [1, 4]})
        self.assertEqual(len(report["variants"]), 4)
        self.assertEqual(base["workload"]["batch"], 8)
        r = report["variants"][0]["result"]
        self.assertEqual(evaluate(r["config"])["meta"]["config_sha256"], r["meta"]["config_sha256"])
        with self.assertRaises(ValueError):
            sweep(base, {"missing": [1]})

    def test_compare_and_title_follow_inputs(self):
        a = example("theory-910b-ep32")
        b = dict(a, ep=64)
        result = compare([a, b])
        self.assertIn("EP64", result["variants"][1]["title"])
        self.assertNotIn("EP32", result["variants"][1]["title"])
        self.assertEqual(len(result["tables"]["theory · 按TPOT筛选"]), 8)
        self.assertIn("href=", render(result["variants"][0]))
        with self.assertRaisesRegex(ValueError, "未识别"):
            evaluate(dict(a, attention_pt=4))

    def test_report_files_and_escaping(self):
        cfg = example("pipeline-demo")
        cfg["title"] = "<script>alert(1)</script>"
        report = evaluate(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "run"
            index = dump_report(report, dest)
            self.assertIn("&lt;script&gt;", index.read_text())
            self.assertEqual(json.loads((dest / "report.json").read_text())["title"], cfg["title"])
            self.assertEqual(len(list(dest.glob("*.csv"))), 2)
            with self.assertRaises(ValueError):
                dump_report(report, dest)

    def test_batch_prefix_only_on_charts_and_numeric_exports(self):
        cfg = dict(example("optimize-deepseek-910b"), batches=[0.125, 16])
        report = evaluate(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "run"
            page = dump_report(report, dest).read_text()
            self.assertIn("<td>0.125</td><td>4</td>", page)
            self.assertIn("<td>16</td><td>512</td>", page)
            self.assertIn("bs-16", page)
            self.assertNotIn("<td>bs-", page)
            self.assertNotIn("<dd>bs-", page)
            self.assertIn("扫描 batch 数</dt><dd>2</dd>", page)
            self.assertIn("物理卡预算</dt><dd>32</dd>", page)
            result = json.loads((dest / "report.json").read_text())
            self.assertEqual(result["tables"]["逐 batch 最优配置"][0]["batch_per_card"], 0.125)
            names = json.loads((dest / "tables.json").read_text())
            filename = next(f for f, name in names.items() if name == "逐 batch 最优配置")
            with (dest / filename).open(encoding="utf-8-sig", newline="") as rows:
                self.assertEqual(float(next(csv.DictReader(rows))["batch_per_card"]), 0.125)

    def test_json(self):
        for bad in ('{"x":3,"x":4}', "[NaN]"):
            with self.assertRaises(ValueError):
                load_json(bad)


class PipelineTests(unittest.TestCase):
    def test_p_d_kv_use_same_request_basis(self):
        cfg = example("pipeline-demo")
        cfg.update(input_tokens=100, output_tokens=5, input_cache_hit_rate=0.5, saleable_utilization=1)
        cfg["prefill"].update(cards=1, input_tps_per_card=500, throughput_basis="uncached_input")
        cfg["decode"].update(cards=1, output_tps_per_card=32)
        cfg["kv_link"].update(gb_per_request=1, effective_gb_per_second=20)
        r = evaluate(cfg)
        self.assertEqual(r["summary"]["稳态请求每秒"], 8)
        self.assertEqual(r["summary"]["计费输出token/s"], 40)
        self.assertEqual(r["summary"]["两池日租_元"], 48)
        cfg["first_token_by_prefill"] = False
        self.assertEqual(evaluate(cfg)["summary"]["稳态请求每秒"], 6.4)
        cfg["kv_link"]["effective_gb_per_second"] = 3
        self.assertEqual(evaluate(cfg)["summary"]["瓶颈"], "KV传输")

    def test_zero_work_stages(self):
        cfg = example("pipeline-demo")
        cfg.update(input_cache_hit_rate=1, output_tokens=1)
        cfg["kv_link"]["gb_per_request"] = 0
        result = evaluate(cfg)
        self.assertEqual(result["summary"]["瓶颈"], "Prefill")
        self.assertEqual(result["tables"]["每阶段请求容量"][0]["每请求工作量"], 1)


class TransformerTests(unittest.TestCase):
    def test_gqa_memory_and_attention(self):
        c = example("transformer-gqa")
        c["workload"].update(tp=1, batch=2, context=128, attention_window=16)
        r = evaluate(c)
        self.assertAlmostEqual(r["tables"]["显存"][0]["KV_GB/卡"], 2 * 32 * 2 * 128 * 8 * 128 * 2 / 1e9)
        a = r["tables"]["按层组件"][1]
        self.assertEqual(a["每次FLOPs/卡"], 4 * 2 * 16 * 32 * 128)
        c["workload"]["stage"] = "prefill"
        pref = evaluate(c)
        self.assertEqual(
            pref["tables"]["按层组件"][1]["每次FLOPs/卡"], 4 * 2 * (16 * 17 / 2 + 112 * 16) * 32 * 128
        )
        self.assertIsNone(pref["summary"]["TPOT_ms"])
        tiled = pref["tables"]["按层组件"][1]["每次HBM字节/卡"]
        c["workload"]["prefill_query_tile"] = 1
        untiled = evaluate(c)["tables"]["按层组件"][1]
        self.assertGreater(untiled["每次HBM字节/卡"], tiled)
        self.assertEqual(untiled["每次FLOPs/卡"], pref["tables"]["按层组件"][1]["每次FLOPs/卡"])
        c["hardware"]["hbm_gb"] = 1
        no = evaluate(c)["summary"]
        self.assertFalse(no["显存可行"])
        self.assertIsNone(no["输入或输出token/s/卡"])

    def test_invalid_tp_and_ratios(self):
        c = example("transformer-gqa")
        c["workload"]["tp"] = 3
        with self.assertRaises(ValueError):
            evaluate(c)


class QuietHandler(Handler):
    def log_message(self, *args):
        pass


class WebTests(unittest.TestCase):
    def test_workbench(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def call(method, path, body=None, **headers):
            conn = HTTPConnection("127.0.0.1", server.server_port)
            try:
                conn.request(method, path, body=body, headers=headers)
                r = conn.getresponse()
                return r.status, r.read()
            finally:
                conn.close()

        try:
            status, html = call("GET", "/")
            self.assertEqual(status, 200)
            self.assertIn("模型性能评估", html.decode())
            inputs = json.loads(call("GET", "/api/optimizer")[1])
            models = {m["value"]: m for m in inputs["models"]}
            self.assertEqual(
                set(models), {"glm-5.4", "deepseek-v4.1-flash", "longcat-2.0", "kimi-k3", "kimi-k3.1-pro"}
            )
            self.assertEqual(models["longcat-2.0"]["max_draft_steps"]["mtp"], 3)
            self.assertIn("dflash", models["kimi-k3"]["speculations"])
            self.assertEqual(models["kimi-k3.1-pro"]["max_context"], 1_048_576)
            self.assertEqual(
                {x["value"] for x in inputs["speculations"]}, {"none", "dspark", "dflash", "mtp"}
            )
            self.assertEqual(inputs["defaults"]["batch_scope"], "per_card")
            cfg = {
                **inputs["defaults"],
                "batches": [0.125, 1.5],
                "context_tokens": 1024,
                "latency_target_ms": 0.001,
                "monthly_rent_8_cards": 5760,
                "utilization": 0.5,
            }
            status, raw = call(
                "POST", "/api/run", json.dumps(cfg), **{"Content-Type": "application/json"}
            )
            self.assertEqual(status, 200, raw[:180])
            prediction = json.loads(raw)
            points = prediction["report"]["tables"]["逐 batch 最优配置"]
            self.assertEqual([x["batch_per_card"] for x in points], [0.125, 1.5])
            self.assertEqual([x["global_batch"] for x in points], [4, 48])
            for row in points:
                self.assertEqual(row["status"], "ok")
                self.assertFalse(row["slo_met"])
                self.assertAlmostEqual(
                    row["tokens_per_s_per_card"], row["batch_per_card"] * 1000 / row["tpot_ms"]
                )
                self.assertAlmostEqual(row["user_tokens_per_s"], 1000 / row["tpot_ms"])
                self.assertAlmostEqual(
                    row["cost_cny_per_mtoken"], 24 / (row["tokens_per_s_per_card"] * 0.0432)
                )
            self.assertIn("data-optimizer-charts", prediction["html"])
            self.assertGreaterEqual(prediction["html"].count("<svg"), 3)
            presets = json.loads(call("GET", "/api/examples")[1])
            cfg = next(p["config"] for p in presets if p["id"] == "theory-910b-ep32")
            status, res = call(
                "POST", "/api/run", json.dumps(cfg), **{"Content-Type": "application/json"}
            )
            self.assertEqual(status, 200)
            summary = json.loads(res)["report"]["summary"]
            self.assertAlmostEqual(summary["tpot_ms"], summary["step_ms"] / summary["accepted_tokens_per_step"])
            self.assertEqual(
                call("POST", "/api/run", "{}", **{"Content-Type": "application/json"})[0], 400
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
