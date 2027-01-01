"""カリキュラムの外側。網には出ない。"""
from __future__ import annotations

import unittest

from pipeline.curriculum_run import next_action, run_curriculum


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
        self.assertEqual(next_action(stage=2, decision="continue", spent_usd=80.0), "stop")
