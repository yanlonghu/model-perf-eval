"""Global accounting and optimization correctness independent of accelerator coefficients."""

import math
from unittest import TestCase
from unittest.mock import patch

from perf_eval import optimizer


def configuration(**changes):
    cfg = {
        "kind": "optimizer",
        "title": "优化实验",
        "model": "deepseek-v4.1-flash",
        "hardware": "910B",
        "cards": 33,
        "context_tokens": 1024,
        "stage": "decode",
        "speculation": "dspark",
        "draft_steps": 3,
        "acceptance": 0.75,
        "batches": [1, 17, 35],
    }
    return {**cfg, **changes}


def synthetic(cfg, ep, tp, batch):
    peak = 100 / ep + batch * cfg["context_tokens"] / 1024
    latency = 5 + batch / tp + ep / 20 + tp
    return {"memory_gb_rank": peak, "capacity_gb_rank": 32, "latency_ms": latency, "tokens_per_step": 1}


class SearchTests(TestCase):
    def test_per_card_input_matches_legacy_workload_and_cost(self):
        for stage in ("decode", "prefill"):
            base = configuration(
                stage=stage, cards=32, latency_target_ms=10000, monthly_rent_8_cards=5760
            )
            legacy = optimizer.evaluate(dict(base, batches=[4, 16, 32, 64]))
            current = optimizer.evaluate(
                dict(base, batch_scope="per_card", batches=[2, 1, 0.125, 0.5, 1])
            )
            self.assertEqual(current["summary"]["batch_scope"], "per_card")
            self.assertEqual(legacy["summary"]["batch_scope"], "global")
            self.assertEqual(current["tables"], legacy["tables"])
            rows = current["tables"][optimizer.CURVE]
            self.assertEqual([r["batch_per_card"] for r in rows], [0.125, 0.5, 1, 2])
            self.assertEqual([r["global_batch"] for r in rows], [4, 16, 32, 64])
            self.assertEqual(
                current["summary"]["peak_batch_per_card"], current["summary"]["peak_batch"] / 32
            )
            self.assertTrue(any(r["status"] == "ok" for r in rows))
            for row in rows:
                if row["status"] == "ok":
                    tokens_per_request = 1 if stage == "decode" else base["context_tokens"]
                    throughput = 1000 * row["batch_per_card"] * tokens_per_request / row["latency_ms"]
                    self.assertAlmostEqual(row["tokens_per_s_per_card"], throughput)
                    self.assertAlmostEqual(row["cost_cny_per_mtoken"], 24 / (0.0432 * throughput))

    def test_fractional_load_scales_with_physical_card_budget(self):
        for cards, global_requests in ((25, 7), (50, 14)):
            # Decimal 0.28 cannot be represented exactly in binary floating point.
            cfg = configuration(batch_scope="per_card", hardware="910C", cards=cards, batches=[0.28])
            with patch.object(optimizer.prediction, "compatible_layout", return_value=False):
                row = optimizer.evaluate(cfg)["tables"][optimizer.CURVE][0]
            self.assertEqual(row["status"], "no_layout")
            self.assertEqual(row["global_batch"], global_requests)
            self.assertEqual(row["batch_per_card"], 0.28)

    def test_per_card_input_requires_integer_total_requests(self):
        # The float product for one third would round to 1. The entered decimal does not.
        for cards, value in ((33, 0.125), (3, 0.3333333333333333), (2, 0.125)):
            cfg = configuration(cards=cards, batch_scope="per_card", batches=[value])
            with self.subTest(cfg=cfg), self.assertRaisesRegex(ValueError, "整数个请求"):
                optimizer.normalize(cfg)
        for value in (0, -1, True, "1", float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                optimizer.normalize(configuration(batch_scope="per_card", batches=[value]))
        with self.assertRaisesRegex(ValueError, "batch_scope"):
            optimizer.normalize(configuration(batch_scope="per_rank"))
        for scope in ({}, {"batch_scope": "global"}):
            with self.subTest(scope=scope), self.assertRaisesRegex(ValueError, "正整数"):
                optimizer.normalize(configuration(batches=[0.125], **scope))

    def test_replica_pruning_preserves_all_distinct_loads(self):
        for batch in range(1, 70):
            for capacity in (1, 3, 7, 12, 64):
                groups = list(optimizer.replica_counts(batch, capacity))
                exhaustive = {}
                for replicas in range(1, min(batch, capacity) + 1):
                    exhaustive.setdefault(math.ceil(batch / replicas), replicas)
                self.assertEqual(groups, [(replicas, local) for local, replicas in exhaustive.items()])

    def test_optimum_matches_independent_brute_force(self):
        cfg = configuration(batches=[35, 17, 1, 17], latency_target_ms=1)
        with (
            patch.object(optimizer.prediction, "model_point", side_effect=synthetic),
            patch.object(
                optimizer.prediction,
                "compatible_layout",
                side_effect=lambda m, h, e, t, mode: e in (4, 8, 16, 32) and t <= 4 and e % t == 0,
            ),
        ):
            report = optimizer.evaluate(cfg)
        rows = report["tables"][optimizer.CURVE]
        self.assertEqual([r["batch"] for r in rows], [1, 17, 35])
        for row in rows:
            batch = row["batch"]
            candidates = []
            for ep in (4, 8, 16, 32):
                for tp in (1, 2, 4):
                    for replicas in range(1, min(33 // ep, batch) + 1):
                        local = math.ceil(batch / replicas)
                        p = synthetic(cfg, ep, tp, local)
                        if p["memory_gb_rank"] <= 32:
                            tps = batch * 1000 / (33 * p["latency_ms"])
                            candidates.append(
                                (-tps, ep * replicas, p["memory_gb_rank"], tp, ep, replicas)
                            )
            best = min(candidates)
            self.assertAlmostEqual(-best[0], row["tokens_per_s_per_card"])
            self.assertEqual(
                (row["used_cards"], row["tp"], row["ep"], row["replicas"]), (best[1], *best[3:])
            )
            self.assertFalse(row["slo_met"])
            self.assertEqual(row["idle_cards"], 33 - row["used_cards"])
            self.assertIsNone(row["ttft_ms"])
            self.assertEqual(row["tpot_ms"], row["latency_ms"])
        self.assertIn(32, {r["ep"] for r in report["tables"][optimizer.CANDIDATES]})
        self.assertEqual(
            report["summary"]["peak_tps_per_card"], max(row["tokens_per_s_per_card"] for row in rows)
        )
        self.assertIsNone(report["summary"]["slo_best_batch"])

    def test_stage_memory_and_no_candidate(self):
        cfg = configuration(stage="prefill", batches=[3], cards=7)
        with patch.object(optimizer.prediction, "compatible_layout", return_value=False):
            row = optimizer.evaluate(cfg)["tables"][optimizer.CURVE][0]
        self.assertEqual(row["status"], "no_layout")
        with (
            patch.object(optimizer.prediction, "model_point", side_effect=synthetic),
            patch.object(
                optimizer.prediction,
                "compatible_layout",
                side_effect=lambda m, h, e, t, mode: e == 4 and t == 1,
            ),
        ):
            report = optimizer.evaluate(cfg)
            row = report["tables"][optimizer.CURVE][0]
            self.assertEqual(report["summary"]["speculation"], "none")
            self.assertIsNone(row["tpot_ms"])
            self.assertAlmostEqual(row["tokens_per_s_per_card"], 3 * 1024 * 1000 / row["ttft_ms"] / 7)
            cfg["context_tokens"] = 100_000
            r = optimizer.evaluate(cfg)["tables"][optimizer.CURVE][0]
            self.assertEqual(r["status"], "out_of_memory")
            self.assertIsNone(r["latency_ms"])
            self.assertIsNone(r["tokens_per_s_per_card"])
            self.assertGreater(r["peak_gb_per_rank"], r["budget_gb_per_rank"])

    def test_double_die_counts_physical_cards(self):
        cfg = configuration(hardware="910C", cards=5, batches=[3])
        with (
            patch.object(optimizer.prediction, "model_point", side_effect=synthetic),
            patch.object(
                optimizer.prediction,
                "compatible_layout",
                side_effect=lambda m, h, e, t, mode: e == 8 and t == 2,
            ),
        ):
            row = optimizer.evaluate(cfg)["tables"][optimizer.CURVE][0]
        self.assertEqual(
            (row["used_cards"], row["idle_cards"], row["ep"], row["dp"], row["replicas"]), (4, 1, 8, 4, 1)
        )
        self.assertAlmostEqual(row["tokens_per_s_per_card"], 3 * 1000 / row["latency_ms"] / 5)

    def test_rent_and_user_speed_on_every_feasible_point(self):
        base = configuration(
            cards=33,
            batches=[3, 17],
            latency_target_ms=1000,
            monthly_rent_8_cards=5760,
            utilization=0.50,
        )
        for stage in ("decode", "prefill"):
            report = optimizer.evaluate(dict(base, stage=stage))
            self.assertEqual(report["summary"]["rent_per_card_day"], 24)
            for table in report["tables"].values():
                for row in table:
                    if row["status"] != "ok":
                        self.assertIsNone(row["cost_cny_per_mtoken"])
                        continue
                    expected = row["tokens_per_s_per_card"] * 86400 * 0.5 / 1e6
                    self.assertAlmostEqual(row["daily_mtokens_per_card"], expected)
                    self.assertAlmostEqual(row["cost_cny_per_mtoken"], 24 / expected)
                    if stage == "decode":
                        self.assertAlmostEqual(row["user_tokens_per_s"], 1000 / row["tpot_ms"])
                    else:
                        self.assertIsNone(row["user_tokens_per_s"])
        for rent, cost in ((0, 0), (None, None)):
            r = optimizer.evaluate(dict(base, monthly_rent_8_cards=rent))
            self.assertEqual(r["tables"][optimizer.CURVE][0]["cost_cny_per_mtoken"], cost)

    def test_input_validation(self):
        for changes in (
            {"batches": []},
            {"batches": [True]},
            {"cards": 0},
            {"context_tokens": 0},
            {"draft_steps": 0},
            {"stage": "typo"},
            {"latency_target_ms": 0},
            {"acceptance": 1.01},
            {"memory_budget_fraction": 1.1},
            {"monthly_rent_8_cards": -1},
            {"monthly_rent_8_cards": True},
            {"utilization": 0},
            {"utilization": 1.01},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                optimizer.normalize(configuration(**changes))
