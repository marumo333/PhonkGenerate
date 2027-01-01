"""曲プランの形。意図の検査ではない。"""
from __future__ import annotations

import unittest

from pipeline.song_plan import load_schema, validate_plan


def _valid() -> dict:
    return {
        "bpm": 136,
        "key": "C",
        "mode": "major",
        "style": ["montagem", "bright-jpop"],
        "sections": [{"name": "intro", "bars": 4}, {"name": "chorus", "bars": 8}],
        "chords": ["C", "G", "Am", "F"],
        "lyrics": "なつのひかり",
        "lyrics_language": "ja",
        "vocal": True,
        "vocal_style": "female-bright",
        "length_sec": 90,
        "instruments": ["guitar-strum", "drums", "bass", "female-vocal"],
    }


class SongPlanSchemaTest(unittest.TestCase):
    def test_schema_lists_architecture_fields(self):
        schema = load_schema()
        required = set(schema["required"])
        for name in (
            "bpm",
            "key",
            "mode",
            "style",
            "sections",
            "chords",
            "lyrics",
            "lyrics_language",
            "vocal",
            "vocal_style",
            "length_sec",
        ):
            self.assertIn(name, required)

    def test_valid_plan_passes(self):
        validate_plan(_valid())

    def test_missing_bpm_fails(self):
        plan = _valid()
        del plan["bpm"]
        with self.assertRaises(ValueError):
            validate_plan(plan)

    def test_unknown_field_fails(self):
        plan = _valid()
        plan["seed"] = 1
        with self.assertRaises(ValueError):
            validate_plan(plan)

    def test_bpm_outside_schema_fails(self):
        plan = _valid()
        plan["bpm"] = 60
        with self.assertRaises(ValueError):
            validate_plan(plan)

    def test_flat_chord_name_fails(self):
        plan = _valid()
        plan["chords"] = ["Bb", "F", "Gm", "D#"]
        with self.assertRaises(ValueError):
            validate_plan(plan)

    def test_sharp_chord_name_passes(self):
        plan = _valid()
        plan["chords"] = ["A#", "F", "Gm", "D#"]
        validate_plan(plan)
