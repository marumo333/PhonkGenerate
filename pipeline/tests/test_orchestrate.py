"""内側の学習と外側の判断。費用は GPU の壁時計で数える。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pipeline.cost import RATE_USD_PER_HOUR, billed_usd
from pipeline.orchestrate import decide_after_chunk, run_outer
from pipeline.production import load_ledger, record_chunk


class BilledCostTest(unittest.TestCase):
    def test_wall_clock_is_the_billed_cost(self):
        self.assertAlmostEqual(billed_usd(3600.0), RATE_USD_PER_HOUR)
        self.assertAlmostEqual(billed_usd(7.02), 7.02 / 3600.0 * RATE_USD_PER_HOUR)

    def test_ledger_keeps_each_chunk_wall_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger.json"
            record_chunk(
                path,
                stage=1,
                steps_done=100,
                sec_per_step=0.07,
                spent_usd=billed_usd(7.02),
                wall_sec=7.02,
                billed=billed_usd(7.02),
            )
            ledger = load_ledger(path)
        self.assertEqual(ledger["chunks"][0]["gpu_wall_sec"], 7.02)
        self.assertAlmostEqual(ledger["spent_usd"], billed_usd(7.02))


class OuterLoopTest(unittest.TestCase):
    def test_calibration_runs_once_and_missing_generated_audio_does_not_pass(self):
        calls = {"calibrate": 0, "train": 0, "eval": 0}

        def calibrate():
            calls["calibrate"] += 1
            return {"role": "judge-calibration"}

        def train_chunk():
            calls["train"] += 1
            return {"steps_ran": 100}

        def evaluate_generated():
            calls["eval"] += 1
            return {"generated_audio": False, "generated_ok": False}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = run_outer(
                root,
                train_chunk=train_chunk,
                calibrate=calibrate,
                evaluate_generated=evaluate_generated,
                max_chunks=3,
            )
        self.assertEqual(calls["calibrate"], 1)
        self.assertEqual(calls["train"], 3)
        self.assertFalse(report["passed"])
        self.assertEqual(report["decision"], "stop")

    def test_cap_stops_before_another_chunk(self):
        decision = decide_after_chunk(
            spent_usd=85.0,
            generated_audio=False,
            generated_ok=False,
            chunks_done=1,
            max_chunks=20,
        )
        self.assertEqual(decision, "stop")
