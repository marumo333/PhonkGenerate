"""曲プラン LLM の規則、検査、分割、見積もり。モデルは落とさない。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pipeline.llm.dataset import eval_prompts, load_eval_items, write_dataset
from pipeline.manifest import sha256_file
from pipeline.llm.ingest import (
    check_run_record,
    ingest_teacher,
    records_to_pairs,
    run_record_path,
    write_grok_build_record,
)
from pipeline.llm.plans import export_plans
from pipeline.llm.eval import evaluate_items, intent_pass
from pipeline.llm.estimate import estimate_real_run
from pipeline.llm.filters import check_pair, filter_rows
from pipeline.llm.plans import make_plan
from pipeline.song_plan import validate_plan

ROOT = Path(__file__).resolve().parents[2]


class PlanTest(unittest.TestCase):
    def test_box_prompts_make_schema_legal_plans(self):
        items = json.loads((ROOT / "pipeline" / "llm" / "testset_box30.json").read_text(encoding="utf-8"))
        self.assertEqual(len(items), 30)
        for item in items:
            plan = make_plan(item["prompt"], seed=item["id"])
            plan.pop("_mood", None)
            validate_plan(plan)
            self.assertTrue(all("b" not in chord and "♭" not in chord for chord in plan["chords"]))

    def test_flat_key_becomes_sharp(self):
        plan = make_plan("サビで盛り上がるモンタージェム、キーはB♭、138BPM", seed=24)
        self.assertEqual(plan["key"], "A#")
        self.assertEqual(plan["bpm"], 138)


class FilterTest(unittest.TestCase):
    def test_bpm_mismatch_and_flat_are_rejected(self):
        plan = make_plan("ダークなフォンクの学習", seed=1)
        plan.pop("_mood", None)
        reasons = check_pair("140BPMでお願い", plan)
        self.assertIn("bpm-mismatch", reasons)
        plan["chords"] = ["Bb"]
        reasons = check_pair("暗い曲", plan)
        self.assertTrue(any(reason.startswith("schema") or reason == "chord-flat" for reason in reasons))

    def test_ng_word_and_blocklist_are_rejected(self):
        plan = make_plan("学習用", seed=4)
        plan.pop("_mood", None)
        reasons = check_pair("死ねと言わないで", plan)
        self.assertIn("ng-word", reasons)
        plan["lyrics"] = "つきのひかり"
        reasons = check_pair("夜の曲", plan)
        self.assertIn("copyright-ngram", reasons)

    def test_filter_logs_rejections(self):
        plan = make_plan("学習用", seed=2)
        plan.pop("_mood", None)
        rows = [{"request": "学習用の依頼", "plan": plan}, {"request": "学習用の依頼", "plan": plan}]
        with tempfile.TemporaryDirectory() as tmp:
            kept, rejected = filter_rows(rows, Path(tmp) / "reject.json")
        self.assertEqual(len(kept), 1)
        self.assertTrue(rejected)


class DatasetTest(unittest.TestCase):
    def test_eval_is_disjoint_and_manifest_records_license(self):
        items = load_eval_items()
        self.assertEqual(len(items), 100)
        with tempfile.TemporaryDirectory() as tmp:
            manifest = write_dataset(Path(tmp), plan_count=8, requests_each=2, seed=7)
            train = (Path(tmp) / "llm" / "train-dry.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertFalse((Path(tmp) / "llm" / "train.jsonl").exists())
        self.assertEqual(manifest["license"], "dry-fixture")
        self.assertTrue(manifest["eval_disjoint"])
        held = eval_prompts()
        for line in train:
            self.assertNotIn(json.loads(line)["request"], held)

    def test_rule_eval_reports_rates(self):
        items = load_eval_items()[:10]
        with self.assertRaises(TypeError):
            evaluate_items(items)
        report = evaluate_items(items, predict=lambda prompt: make_plan(prompt, seed=0))
        self.assertEqual(report["items"], 10)
        self.assertGreaterEqual(report["schema_pct"], 1.0)
        plan = make_plan(items[0]["prompt"], seed=1)
        self.assertTrue(intent_pass(plan, {"bpm": plan["bpm"]}))


class IngestTest(unittest.TestCase):
    def test_ingest_keeps_teacher_provenance_and_drops_eval_prompts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plans_path = root / "plans.jsonl"
            export_plans(2, plans_path, seed=3)
            plan_rows = [json.loads(line) for line in plans_path.read_text(encoding="utf-8").splitlines()]
            teacher_dir = root / "teacher"
            teacher_dir.mkdir()
            records = []
            for row in plan_rows:
                plan = row["plan"]
                hook = "よるをかけぬけろ" if any(token in plan["style"] for token in ("dark-phonk", "drift-phonk")) else "ひかりのなかをゆこう"
                verse = "かげがまちをぬけていくよ" if hook.startswith("よる") else "なつのひかりがまぶしい"
                lyrics = {
                    section["name"]: ([hook, verse, hook] if section["name"] in {"chorus", "hook", "drop"} else [verse, hook])
                    for section in plan["sections"]
                }
                if not plan["vocal"]:
                    lyrics = {section["name"]: [] for section in plan["sections"]}
                records.append(
                    {
                        "plan_id": row["plan_id"],
                        "requests": [
                            {"style": "casual", "text": (f"インストでボーカルなし {row['plan_id']}" if not plan["vocal"] else f"よるに合う曲がほしい {row['plan_id']}")},
                            {"style": "detailed", "text": f"BPMは{plan['bpm']}でキーは{plan['key']}の曲"},
                        ],
                        "lyrics": lyrics,
                    }
                )
            (teacher_dir / "batch-000.jsonl").write_text(
                "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
                encoding="utf-8",
            )
            write_run_record(teacher_dir / "batch-000.jsonl")
            manifest = ingest_teacher(root, plans_path=plans_path, teacher_dir=teacher_dir, seed=3)
        self.assertEqual(manifest["teacher"]["runs"][0]["route"], "modal-self-host")
        self.assertEqual(manifest["teacher"]["weights_license"], "MIT")
        self.assertFalse(manifest["modal_teacher_default"])
        self.assertTrue(manifest["eval_disjoint"])
        self.assertGreater(manifest["train_pairs"], 0)


class CopiedLyricsTest(unittest.TestCase):
    def test_lines_reused_across_plans_are_rejected(self):
        plan = {"vocal": True, "sections": [{"name": "verse"}]}
        plans = {plan_id: plan for plan_id in ("a", "b", "c", "d", "e")}

        def record(plan_id, lines):
            return {"plan_id": plan_id, "requests": [{"style": "casual", "text": plan_id}], "lyrics": {"verse": lines}}

        first = ["一の行です", "二の行です", "三の行です", "四の行です"]
        second = ["五の行です", "六の行です", "七の行です", "八の行です"]
        pairs, rejected = records_to_pairs(
            plans,
            [
                record("a", first),
                record("b", first),
                record("c", [*first[:3], "別の行です"]),
                record("d", second),
                # 2 つの項目と 2 行ずつ重なるだけなら通す。
                record("e", [*first[:2], *second[:2]]),
            ],
        )
        self.assertEqual([pair["plan_id"] for pair in pairs], ["a", "c", "d", "e"])
        self.assertEqual(rejected, [{"plan_id": "b", "reasons": ["copied-lyrics"]}])


class RunRecordTest(unittest.TestCase):
    def test_teacher_file_needs_a_matching_run_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "batch-000.jsonl"
            path.write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "実行記録が無い"):
                check_run_record(path)
            write_run_record(path, model="grok-4")
            with self.assertRaisesRegex(RuntimeError, "DeepSeek V4.1 Flash ではない"):
                check_run_record(path)
            write_run_record(path, model="deepseek-r1-distill")
            with self.assertRaisesRegex(RuntimeError, "DeepSeek V4.1 Flash"):
                check_run_record(path)
            write_run_record(path, route="deepseek-official-api")
            with self.assertRaisesRegex(RuntimeError, "規約を確かめた日"):
                check_run_record(path)
            write_run_record(
                path, route="deepseek-official-api", terms={"checked_on": "2027-01-02", "url": "https://example.com/terms"}
            )
            check_run_record(path)
            write_run_record(path, route="grok-build")
            with self.assertRaisesRegex(RuntimeError, "規約を確かめた日"):
                check_run_record(path)
            with self.assertRaisesRegex(RuntimeError, "DeepSeek V4.1 Flash"):
                write_grok_build_record(path, "grok-5")
            write_grok_build_record(path, "deepseek-v41-flash-1017")
            self.assertEqual(check_run_record(path)["route"], "grok-build")
            # 区切りの違う名前は、ほかの経路では受けない。
            write_run_record(path, model="deepseek-v41-flash")
            with self.assertRaisesRegex(RuntimeError, "DeepSeek V4.1 Flash"):
                check_run_record(path)
            write_run_record(path, route="cli-agent")
            with self.assertRaisesRegex(RuntimeError, "実行経路"):
                check_run_record(path)
            write_run_record(path)
            path.write_text("{} \n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "内容が違う"):
                check_run_record(path)
            write_run_record(path)
            self.assertEqual(check_run_record(path)["file"], "batch-000.jsonl")


def write_run_record(
    path: Path, *, model: str = "deepseek-ai/DeepSeek-V4.1-Flash", route: str = "modal-self-host", terms: dict | None = None
) -> None:
    record = {"model": model, "route": route, "sha256": sha256_file(path), **({"terms": terms} if terms else {})}
    if route == "deepseek-official-api":
        record |= {"version_at_check": "DeepSeek-V4.1-Flash-1214", "response_models": ["deepseek-flash"]}
    run_record_path(path).write_text(json.dumps(record), encoding="utf-8")


class EstimateTest(unittest.TestCase):
    def test_real_run_estimate_has_cap(self):
        report = estimate_real_run(pairs=4000)
        self.assertEqual(report["cap_usd"], 15.0)
        self.assertEqual(report["stop_usd"], 12.0)
        self.assertIn("estimated_usd", report)
        self.assertEqual(report["gpu"], "H100")
