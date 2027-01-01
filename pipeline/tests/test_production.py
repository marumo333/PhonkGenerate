"""本学習の入口。費用上限、再開、段階の順、起動前の検査。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pipeline.cost import CAP_USD, cost_usd
from pipeline.production import (
    CHUNK_STEPS,
    allow_chunk,
    load_ledger,
    next_stage,
    record_chunk,
    resume_step,
)


class ProductionGateTest(unittest.TestCase):
    def test_chunk_stops_before_the_cap(self):
        sec = 0.4308
        chunk = 10_000
        spent_steps = 0
        # 上限の直前までは始め、超える塊は始めない。
        while allow_chunk(spent_steps, chunk, sec):
            spent_steps += chunk
            if spent_steps > 1_000_000:
                self.fail("上限で止まらない")
        self.assertLessEqual(cost_usd(spent_steps, sec), CAP_USD)
        self.assertGreater(cost_usd(spent_steps + chunk, sec), CAP_USD)

    def test_resume_reads_the_saved_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger.json"
            record_chunk(path, stage=1, steps_done=40, sec_per_step=0.2, spent_usd=cost_usd(40, 0.2))
            ledger = load_ledger(path)
            self.assertEqual(resume_step(ledger, stage=1), 40)
            self.assertEqual(resume_step(ledger, stage=2), 0)

    def test_stage_two_waits_for_stage_one(self):
        self.assertEqual(next_stage(set()), 1)
        self.assertEqual(next_stage({1}), 2)
        self.assertIsNone(next_stage({1, 2, 3, 4, 5}))

    def test_ledger_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger.json"
            record_chunk(path, stage=1, steps_done=10, sec_per_step=0.1, spent_usd=1.5)
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["spent_usd"], 1.5)
            self.assertEqual(saved["stages"]["1"]["steps_done"], 10)
