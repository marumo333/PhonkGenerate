"""書き出す曲プランの構成、インスト、声質、歌詞の漏れ、検査の厳しさ。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pipeline.llm.eval import intent_pass
from pipeline.llm.filters import check_pair
from pipeline.llm.plans import export_plans, make_plan
from pipeline.song_plan import validate_plan

ROOT = Path(__file__).resolve().parents[2]


def _sung_plan(prompt: str, seed: int, lyrics: str) -> dict:
    plan = make_plan(prompt, seed=seed, lyrics=lyrics)
    plan.pop("_mood", None)
    return plan


class PlanVarietyTest(unittest.TestCase):
    def test_exported_plans_vary_structure_bars_and_length(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plans.jsonl"
            export_plans(240, path, seed=20270102)
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        structures = {tuple(section["name"] for section in row["plan"]["sections"]) for row in rows}
        bars = {tuple(section["bars"] for section in row["plan"]["sections"]) for row in rows}
        lengths = {row["plan"]["length_sec"] for row in rows}
        self.assertGreaterEqual(len(structures), 3)
        self.assertGreaterEqual(len(bars), 3)
        self.assertGreaterEqual(len(lengths), 3)
        by_style = {}
        for row in rows:
            style = tuple(row["plan"]["style"])
            by_style.setdefault(style, set()).add(tuple(section["name"] for section in row["plan"]["sections"]))
        montagem = [names for style, names in by_style.items() if "montagem" in style or "brazilian-funk" in style]
        phonk = [names for style, names in by_style.items() if "dark-phonk" in style or "drift-phonk" in style]
        jpop = [names for style, names in by_style.items() if style == ("bright-jpop",)]
        self.assertTrue(any("drop" in names for group in montagem for names in group))
        self.assertTrue(any("hook" in names for group in phonk for names in group))
        self.assertTrue(any("pre-chorus" in names and "bridge" in names for group in jpop for names in group))

    def test_export_includes_instrumental_plans_without_lyrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plans.jsonl"
            export_plans(200, path, seed=20270102)
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        instrumental = [row for row in rows if row["plan"]["vocal"] is False]
        self.assertGreaterEqual(len(instrumental), 20)
        self.assertLessEqual(len(instrumental), 50)
        for row in rows:
            self.assertNotIn("lyrics", row["plan"])
        for row in instrumental:
            self.assertNotIn("female-vocal", row["plan"]["instruments"])
            validate_plan({**row["plan"], "lyrics": ""})

    def test_male_vocal_request_maps_to_available_female_style(self):
        plan = make_plan("BPM170の激しめモンタージェム、男性ボーカルで", seed=15)
        plan.pop("_mood", None)
        self.assertTrue(plan["vocal"])
        self.assertIn(plan["vocal_style"], {"female-bright", "female-dark"})
        self.assertNotEqual(plan["vocal_style"], "male")
        items = json.loads((ROOT / "pipeline" / "llm" / "testset_box30.json").read_text(encoding="utf-8"))
        item = next(row for row in items if row["id"] == 15)
        self.assertEqual(item["expect"].get("vocal_style"), plan["vocal_style"])
        self.assertTrue(intent_pass(plan, item["expect"]))

    def test_item_18_is_instrumental(self):
        plan = make_plan("インストで、ボーカルなしのドリフトフォンク", seed=18)
        plan.pop("_mood", None)
        self.assertFalse(plan["vocal"])
        self.assertEqual(plan["lyrics"], "")


class StricterFilterTest(unittest.TestCase):
    def test_dark_phonk_rejects_calm_daily_lyrics(self):
        lyrics = "あさのごはんをたべる\nへやのまどをあける\nあさのごはんをたべる\nきょうもさんぽする"
        plan = _sung_plan("ダークなフォンク", 2, lyrics)
        reasons = check_pair("くらいよるのフォンク", plan)
        self.assertIn("style-lyric", reasons)

    def test_lofi_rejects_aggressive_lyrics(self):
        lyrics = "ぶちこわせよるのまち\nさけべもっとつよく\nぶちこわせよるのまち\nいかりをぶつけろ"
        plan = _sung_plan("ローファイで落ち着いた曲", 9, lyrics)
        reasons = check_pair("しずかなローファイ", plan)
        self.assertIn("style-lyric", reasons)

    def test_missing_hook_is_rejected(self):
        lyrics = "よるのはしるおとがする\nかげがまちをぬけていく\nスピードだけがのこる\nひとりでいきをひそめる"
        plan = _sung_plan("ダークなフォンク", 3, lyrics)
        reasons = check_pair("くらいよるの曲", plan)
        self.assertIn("missing-hook", reasons)

    def test_flat_mora_and_missing_mood_are_rejected(self):
        flat = "あいうえおかきくけこ\nかきくけこあいうえお\nあいうえおかきくけこ\nかきくけこあいうえお"
        plan = _sung_plan("夏っぽい明るい曲", 4, flat)
        reasons = check_pair("あかるいきょく", plan)
        self.assertIn("mora-spread", reasons)
        bland = "あいうえおかきくけこさ\nかきくけこ\nあいうえおかきくけこさ\nさしすせそたちつてとな"
        plan = _sung_plan("夏っぽい明るい曲", 5, bland)
        reasons = check_pair("きょくをください", plan)
        self.assertIn("mood-missing", reasons)
        for request in ("明るく踊れる曲", "暗くて速い曲", "跳ねる感じで", "熱い曲", "強くてノれる曲"):
            self.assertNotIn("mood-missing", check_pair(request, plan), request)
        for request in ("にぎやかな曲", "せわしない曲", "のんびりした曲", "暗めの曲", "落ち着いた曲", "チルな曲", "切なげな曲", "ゆったりした曲"):
            self.assertNotIn("mood-missing", check_pair(request, plan), request)
        for request in ("大切な曲", "勉強用の曲", "BPM154くらいの曲がほしい"):
            self.assertIn("mood-missing", check_pair(request, plan), request)
