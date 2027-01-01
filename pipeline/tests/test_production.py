"""本学習の入口。費用上限、再開、段階の順、起動前の検査。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pipeline.cost import CAP_USD, cost_usd
from pipeline.production import (
    CHUNK_STEPS,
    allow_chunk,
    load_progress,
    next_stage,
    record_progress,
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

    def test_progress_keeps_steps_without_money(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "progress.json"
            record_progress(path, stage=1, steps_done=40)
            progress = load_progress(path)
            self.assertEqual(progress["stages"]["1"]["steps_done"], 40)
            self.assertNotIn("spent_usd", progress)

    def test_stage_two_waits_for_stage_one(self):
        self.assertEqual(next_stage(set()), 1)
        self.assertEqual(next_stage({1}), 2)
        self.assertIsNone(next_stage({1, 2, 3, 4, 5}))
