"""教師へ渡す書き方の指定。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pipeline.llm.filters import CALM_DAILY
from pipeline.llm.hints import SCENES, VOICES, hint_for
from pipeline.llm.ingest import load_plans
from pipeline.llm.plans import export_plans


class HintTest(unittest.TestCase):
    def test_export_writes_varied_and_stable_hints(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plans.jsonl"
            export_plans(200, path, seed=20270102)
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
            self.assertEqual(len(load_plans(path)), 200)
        for row in rows:
            self.assertEqual(row["hint"], hint_for(row["plan_id"], row["plan"]))
            self.assertEqual("hook" in row["hint"], row["plan"]["vocal"])
            if not row["plan"]["vocal"]:
                self.assertNotEqual(row["hint"]["detailed_start"], "歌声")
        self.assertGreater(len({row["hint"]["scene"] for row in rows}), 150)

    def test_voices_do_not_choose_the_opening(self):
        self.assertFalse([voice for voice in VOICES if "話し始め" in voice])

    def test_dark_scenes_avoid_calm_daily_words(self):
        places, events = SCENES["dark"]
        for text in (*places, *events):
            self.assertFalse([word for word in CALM_DAILY if word in text], text)


if __name__ == "__main__":
    unittest.main()
