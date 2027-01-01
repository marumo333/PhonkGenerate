"""全コンテナの請求、保守的な上限、実行要約。網には出ない。"""
from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from pipeline.billing import (
    LLM_LEDGER,
    SCALEDOWN_WINDOW_SEC,
    Budget,
    BudgetExceeded,
    conservative_spent,
    projected_allows_chunk,
    write_run_summary,
)
from pipeline.cost import STOP_USD, billed_usd, container_rate_usd_per_hour
from pipeline.curriculum_run import next_action, run_curriculum
from pipeline.production import load_ledger

ROOT = Path(__file__).resolve().parents[2]


def _budget(root: Path, *, ticks: list[float] | None = None, modal_usd: list | None = None, **kwargs) -> Budget:
    ticks = ticks if ticks is not None else [0.0]
    modal_usd = modal_usd if modal_usd is not None else [None]
    return Budget(root, clock=lambda: ticks[0], fetch=lambda: {"modal_usd": modal_usd[0], "matched": 0}, **kwargs)


class AllContainerBillTest(unittest.TestCase):
    def test_cpu_evaluator_and_scaledown_enter_the_ledger(self):
        gpu_rate = container_rate_usd_per_hour(gpu=True, cpu_cores=2.0, memory_mib=16384)
        cpu_rate = container_rate_usd_per_hour(gpu=False, cpu_cores=2.0, memory_mib=16384)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ticks = [0.0]
            budget = _budget(root, ticks=ticks)

            def spend(seconds):
                ticks[0] += seconds

            budget.run("train", "gpu", rate=gpu_rate, timeout_sec=60, call=lambda: spend(10.0))
            budget.run("evaluate", "cpu", rate=cpu_rate, timeout_sec=60, call=lambda: spend(20.0))
            ledger = load_ledger(root / "production" / "ledger.json")
        self.assertEqual([item["name"] for item in ledger["containers"]], ["train", "evaluate"])
        expected = billed_usd(10.0 + SCALEDOWN_WINDOW_SEC, gpu_rate) + billed_usd(20.0 + SCALEDOWN_WINDOW_SEC, cpu_rate)
        self.assertAlmostEqual(ledger["spent_usd"], expected)
        self.assertEqual(SCALEDOWN_WINDOW_SEC, 2)

    def test_reservation_is_written_before_the_call_and_kept_on_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            budget = _budget(root)
            seen = {}

            def call():
                seen["during"] = load_ledger(root / "production" / "ledger.json")["spent_usd"]
                raise RuntimeError("落ちた")

            with self.assertRaises(RuntimeError):
                budget.run("train", "gpu", rate=3600.0, timeout_sec=8, call=call)
            after = load_ledger(root / "production" / "ledger.json")
        self.assertAlmostEqual(seen["during"], billed_usd(8 + SCALEDOWN_WINDOW_SEC, 3600.0))
        self.assertAlmostEqual(after["spent_usd"], billed_usd(SCALEDOWN_WINDOW_SEC, 3600.0))

    def test_call_is_refused_before_paying(self):
        with tempfile.TemporaryDirectory() as tmp:
            budget = _budget(Path(tmp), stop_usd=12.0, cap_usd=15.0)
            called = []
            # 見込みは停止線に届かなくても、制限時間いっぱいで上限を超えるなら始めない。
            with self.assertRaises(BudgetExceeded):
                budget.run("long", "gpu", rate=3600.0, timeout_sec=20, expected_sec=1, call=lambda: called.append(1))
            with self.assertRaises(BudgetExceeded):
                budget.run("expected", "gpu", rate=3600.0, timeout_sec=13, call=lambda: called.append(2))
        self.assertEqual(called, [])

    def test_modal_report_minus_other_ledger_never_decreases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            llm = _budget(root, ledger_file=LLM_LEDGER)
            llm.run("llm", "gpu", rate=3600.0, timeout_sec=5, call=lambda: None)
            reported = [10.0]
            audio = _budget(root, modal_usd=reported)
            first = audio.status()["spent_usd"]
            reported[0] = 1.0
            second = audio.status()["spent_usd"]
        self.assertAlmostEqual(first, 10.0 - billed_usd(SCALEDOWN_WINDOW_SEC, 3600.0))
        self.assertEqual(first, second)

    def test_outer_container_time_accumulates(self):
        with tempfile.TemporaryDirectory() as tmp:
            ticks = [0.0]
            budget = _budget(Path(tmp), ticks=ticks)
            ticks[0] = 10.0
            budget.tick("outer", rate=3600.0)
            ticks[0] = 30.0
            budget.tick("outer", rate=3600.0)
            ledger = load_ledger(budget.path)
        self.assertEqual(len(ledger["containers"]), 1)
        self.assertAlmostEqual(ledger["spent_usd"], billed_usd(30.0 + SCALEDOWN_WINDOW_SEC, 3600.0))

    def test_modal_functions_use_the_minimum_scaledown_window(self):
        text = (ROOT / "pipeline" / "modal_app.py").read_text(encoding="utf-8")
        blocks = re.findall(r"@app\.function\((.*?)\)\ndef ", text, flags=re.S)
        self.assertGreaterEqual(len(blocks), 24)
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
