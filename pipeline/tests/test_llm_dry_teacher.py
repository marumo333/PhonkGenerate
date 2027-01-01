"""教師 JSONL を使う llm-dry。網にも Modal にも出ない。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pipeline.llm.dataset import eval_prompts, load_eval_items
from pipeline.llm.estimate import LLM_STOP_USD
from pipeline.llm.ingest import TEACHER_LICENSE, TEACHER_MODEL, TEACHER_TERMS
from pipeline.llm.plans import export_plans

ROOT = Path(__file__).resolve().parents[2]


def _teacher_record(plan_id: str, plan: dict, *, request: str, lyrics_line: str = "よるのみちをあるいてく") -> dict:
    hook = "よるをかけぬけろ"
    verse = lyrics_line if lyrics_line != "よるのみちをあるいてく" else "かげがまちをぬけていくよ"
    lyrics = {
        section["name"]: ([hook, verse, hook] if section["name"] in {"chorus", "hook", "drop"} else [verse, hook])
        for section in plan["sections"]
    }
    if not plan.get("vocal", True):
        lyrics = {section["name"]: [] for section in plan["sections"]}
    return {
        "plan_id": plan_id,
        "requests": [
            {"style": "casual", "text": request},
            {"style": "detailed", "text": f"BPMは{plan['bpm']}でキーは{plan['key']}の曲 {plan_id}"},
        ],
        "lyrics": lyrics,
        "teacher": {"model": TEACHER_MODEL, "weights_license": TEACHER_LICENSE, "terms": TEACHER_TERMS},
    }


class TeacherDryPrepareTest(unittest.TestCase):
    def test_ingest_prints_pass_reject_and_keeps_held_out_apart(self):
        from pipeline.llm.dry_teacher import DRY_TRAIN_LIMIT, prepare_teacher_dry

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plans_path = root / "plans.jsonl"
            export_plans(6, plans_path, seed=20270102)
            plan_rows = [json.loads(line) for line in plans_path.read_text(encoding="utf-8").splitlines()]
            teacher_dir = root / "teacher"
            teacher_dir.mkdir()
            held = next(iter(eval_prompts()))
            records = []
            short_line_used = False
            for index, row in enumerate(plan_rows):
                if not row["plan"].get("vocal", True):
                    request = f"インストでボーカルなし {row['plan_id']}"
                elif index == 0:
                    request = held
                else:
                    request = f"よるに合う曲がほしい {row['plan_id']}"
                lyrics_line = "よるのみちをあるいてく"
                if row["plan"].get("vocal", True) and not short_line_used and index != 0:
                    lyrics_line = "あ"
                    short_line_used = True
                records.append(_teacher_record(row["plan_id"], row["plan"], request=request, lyrics_line=lyrics_line))
            records.append(
                {
                    "plan_id": "p20270102-99999",
                    "requests": [{"style": "casual", "text": "知らないプラン"}],
                    "lyrics": {},
                    "teacher": {"model": TEACHER_MODEL, "weights_license": TEACHER_LICENSE, "terms": TEACHER_TERMS},
                }
            )
            (teacher_dir / "batch-000.jsonl").write_text(
                "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
                encoding="utf-8",
            )
            summary = prepare_teacher_dry(root, plans_path=plans_path, teacher_dir=teacher_dir, train_limit=4)
            train = [json.loads(line) for line in (root / "llm" / "train-dry.jsonl").read_text(encoding="utf-8").splitlines() if line]
            eval_items = json.loads((root / "llm" / "eval.json").read_text(encoding="utf-8"))
            printed = summary["printed"]

        self.assertGreater(summary["passed"], 0)
        self.assertGreater(summary["rejected"], 0)
        self.assertIn("unknown-plan", summary["reject_reasons"])
        self.assertTrue(any(reason.startswith("mora-out-of-range") for reason in summary["reject_reasons"]))
        self.assertIn("通過", printed)
        self.assertIn("却下", printed)
        self.assertLessEqual(len(train), 4)
        self.assertLessEqual(len(train), DRY_TRAIN_LIMIT)
        self.assertEqual(len(eval_items), 100)
        self.assertEqual(len(load_eval_items()), 100)
        held_prompts = eval_prompts()
        for row in train:
            self.assertNotIn(row["request"], held_prompts)
        self.assertTrue(summary["eval_disjoint"])
        self.assertEqual(summary["eval_items"], 100)
        self.assertEqual(summary["lora_steps"], 10)
        self.assertEqual(summary["eval_limit"], 10)

    def test_empty_pass_refuses_lora(self):
        from pipeline.llm.dry_teacher import prepare_teacher_dry

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plans_path = root / "plans.jsonl"
            export_plans(1, plans_path, seed=1)
            teacher_dir = root / "teacher"
            teacher_dir.mkdir()
            (teacher_dir / "batch-000.jsonl").write_text(
                json.dumps({"plan_id": "missing", "requests": [], "lyrics": {}, "teacher": {}}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                prepare_teacher_dry(root, plans_path=plans_path, teacher_dir=teacher_dir)


class TeacherDryModalTest(unittest.TestCase):
    def test_llm_dry_accepts_plans_and_teacher_dir(self):
        text = (ROOT / "pipeline" / "modal_app.py").read_text(encoding="utf-8")
        self.assertIn('action == "llm-dry"', text)
        self.assertIn("teacher_dir", text)
        self.assertIn("prepare_teacher_dry", text)
        dry = text.split("def llm_dry(", 1)[1].split("def llm_ingest_remote", 1)[0]
        self.assertIn("call=lambda: llm_lora_h100.remote(10, True)", dry)
        self.assertIn("call=lambda: llm_eval_gpu.remote(10, True)", dry)
        self.assertIn("_llm_budget()", dry)
        self.assertIn("LLM_LEDGER", text)
        self.assertIn("LLM_STOP_USD", text)
        self.assertEqual(LLM_STOP_USD, 12.0)

    def test_llm_dry_without_teacher_dir_keeps_placeholder_dataset(self):
        text = (ROOT / "pipeline" / "modal_app.py").read_text(encoding="utf-8")
        self.assertIn("write_dataset(Path(\"/data\"), plan_count=20, requests_each=2, seed=20270102)", text)
        self.assertIn("if teacher_files:", text)
