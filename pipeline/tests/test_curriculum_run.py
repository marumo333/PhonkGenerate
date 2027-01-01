"""カリキュラムの外側と、請求の閉じ方。網には出ない。"""
from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from pipeline.billing import close_gpu_bill
from pipeline.curriculum_run import next_action, run_curriculum
from pipeline.production import load_ledger, record_chunk


class BillingCloseTest(unittest.TestCase):
    def test_bill_includes_time_after_the_training_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "production" / "ledger.json"
            record_chunk(path, stage=1, steps_done=100, sec_per_step=0.002, spent_usd=0.0001, wall_sec=0.2, billed=0.0001)
            started = time.time() - 1.5

            def commit():
                time.sleep(0.05)

            closed = close_gpu_bill(root, started=started, call_id="fc-test", commit=commit)
            ledger = load_ledger(path)
        self.assertGreaterEqual(closed["gpu_wall_sec"], 1.5)
        self.assertTrue(ledger["chunks"][-1]["bill_closed_after_commit"])
        self.assertEqual(ledger["chunks"][-1]["function_call_id"], "fc-test")


class CurriculumFlowTest(unittest.TestCase):
    def test_dry_run_visits_every_stage_and_the_vocoder(self):
        seen = []

        def prepare(dry):
            return {"dry_run": dry}

        def train_stage(stage, dry):
            seen.append(("train", stage))
            return {"stage": stage}

        def evaluate(stage, dry):
            seen.append(("eval", stage))
            return {"decision": "advance", "spent_usd": 0.1}

        def train_vocoder(dry):
            seen.append(("vocoder", dry))
            return {"steps": 2}

        def evaluate_vocoder(dry):
            return {"decision": "stop", "spent_usd": 0.2}

        report = run_curriculum(
            prepare=prepare,
            train_stage=train_stage,
            evaluate=evaluate,
            train_vocoder=train_vocoder,
            evaluate_vocoder=evaluate_vocoder,
            dry_run=True,
            max_chunks=1,
        )
        self.assertEqual([item[1] for item in seen if item[0] == "train"], [1, 2, 3, 4, 5])
        self.assertEqual(seen[0], ("vocoder", True))
        self.assertTrue(report["dry_run"])

    def test_cap_stops_the_curriculum(self):
        self.assertEqual(next_action(stage=2, decision="continue", spent_usd=85.0), "stop")
