"""全コンテナの請求、保守的な上限、実行要約。網には出ない。"""
from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from pipeline.billing import (
    SCALEDOWN_WINDOW_SEC,
    conservative_spent,
    projected_allows_chunk,
    record_remote_container,
    write_run_summary,
)
from pipeline.cost import STOP_USD, billed_usd, container_rate_usd_per_hour
from pipeline.curriculum_run import next_action, run_curriculum
from pipeline.production import load_ledger

ROOT = Path(__file__).resolve().parents[2]


class AllContainerBillTest(unittest.TestCase):
    def test_cpu_evaluator_and_scaledown_enter_the_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gpu_rate = container_rate_usd_per_hour(gpu=True, cpu_cores=2.0, memory_mib=16384)
            cpu_rate = container_rate_usd_per_hour(gpu=False, cpu_cores=2.0, memory_mib=16384)
            record_remote_container(
                root,
                name="train_curriculum_stage_a100",
                kind="gpu",
                remote_wall_sec=10.0,
                rate_usd_per_hour=gpu_rate,
            )
            record_remote_container(
                root,
                name="evaluate_curriculum_stage",
                kind="cpu",
                remote_wall_sec=20.0,
                rate_usd_per_hour=cpu_rate,
            )
            ledger = load_ledger(root / "production" / "ledger.json")
        names = [item["name"] for item in ledger["containers"]]
        self.assertEqual(names, ["train_curriculum_stage_a100", "evaluate_curriculum_stage"])
        expected = billed_usd(10.0 + SCALEDOWN_WINDOW_SEC, gpu_rate) + billed_usd(20.0 + SCALEDOWN_WINDOW_SEC, cpu_rate)
        self.assertAlmostEqual(ledger["spent_usd"], expected)
        self.assertGreater(ledger["spent_usd"], billed_usd(10.0, gpu_rate))
        self.assertEqual(SCALEDOWN_WINDOW_SEC, 2)

    def test_modal_functions_use_the_minimum_scaledown_window(self):
        text = (ROOT / "pipeline" / "modal_app.py").read_text(encoding="utf-8")
        blocks = re.findall(r"@app\.function\((.*?)\)\ndef ", text, flags=re.S)
        self.assertGreaterEqual(len(blocks), 18)
        for block in blocks:
            self.assertIn("scaledown_window=SCALEDOWN_WINDOW_SEC", block)


class ConservativeCapTest(unittest.TestCase):
    def test_spent_is_the_larger_of_ledger_and_modal_report(self):
        self.assertEqual(conservative_spent(ledger_usd=0.04, modal_usd=0.30), 0.30)
        self.assertEqual(conservative_spent(ledger_usd=1.20, modal_usd=0.90), 1.20)
        self.assertEqual(conservative_spent(ledger_usd=0.50, modal_usd=None), 0.50)

    def test_projected_chunk_stops_at_eighty_dollars(self):
        self.assertTrue(projected_allows_chunk(spent_usd=79.0, projected_chunk_usd=0.5))
        self.assertFalse(projected_allows_chunk(spent_usd=79.6, projected_chunk_usd=0.5))
        self.assertFalse(projected_allows_chunk(spent_usd=80.0, projected_chunk_usd=0.1))
        self.assertEqual(STOP_USD, 80.0)
        self.assertEqual(next_action(stage=2, decision="continue", spent_usd=80.0), "stop")

    def test_curriculum_stops_before_a_chunk_when_the_gate_refuses(self):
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
            return {"decision": "continue", "spent_usd": 0.2}

        report = run_curriculum(
            prepare=prepare,
            train_stage=train_stage,
            evaluate=evaluate,
            train_vocoder=train_vocoder,
            evaluate_vocoder=evaluate_vocoder,
            dry_run=False,
            max_chunks=3,
            before_chunk=lambda: False,
        )
        self.assertEqual(seen, [])
        self.assertEqual(report["stopped"], "cap-or-stop")


class RunSummaryTest(unittest.TestCase):
    def test_final_summary_is_written_for_a_hung_client(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = write_run_summary(root, {"decision": "stop", "spent_usd": 1.25, "dry_run": True})
            saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(path.name, "run-summary.json")
        self.assertEqual(path.parent.name, "production")
        self.assertEqual(saved["spent_usd"], 1.25)
        self.assertTrue(saved["dry_run"])
