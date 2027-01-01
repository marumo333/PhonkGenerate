"""拍検出が、奇数長や短い音声で落ちないこと。網には出ない。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.evaluate import detect_tempo_beats
from pipeline.loops import write_wav
from pipeline.train_production import rhythm_report

SR = 44100
# 2027-01-01 の再現: 長さ 82433、オンセット包絡 162、平滑窓のほうが長い。
ODD_LENGTH = 82433


def _two_hits(length: int) -> np.ndarray:
    audio = np.zeros(length, dtype=np.float32)
    audio[1000] = 0.9
    audio[1000 + SR] = 0.9
    return audio


class BeatAlignTest(unittest.TestCase):
    def test_odd_length_audio_does_not_crash_beat_tracking(self):
        audio = _two_hits(ODD_LENGTH)
        self.assertEqual(audio.size % 512, ODD_LENGTH % 512)
        self.assertNotEqual(audio.size % 512, 0)
        tempo, beats = detect_tempo_beats(audio, SR)
        self.assertGreaterEqual(tempo, 0.0)
        self.assertGreaterEqual(beats.size, 0)

    def test_rhythm_report_records_a_bad_item_and_continues(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = root / "good.wav"
            bad = root / "missing.wav"
            write_wav(good, _two_hits(SR * 2), SR)
            items = [
                {
                    "id": "good",
                    "path": "good.wav",
                    "rhythm_judge": True,
                    "ref_bpm": 60.0,
                    "ref_beats": [0.0, 1.0],
                },
                {
                    "id": "missing",
                    "path": "missing.wav",
                    "rhythm_judge": True,
                    "ref_bpm": 120.0,
                    "ref_beats": [0.0, 0.5],
                },
            ]
            report = rhythm_report(root, items)
        self.assertFalse(report["passed"])
        by_id = {row["id"]: row for row in report["items"]}
        self.assertIn("error", by_id["missing"])
        self.assertFalse(by_id["missing"]["passed"])
        self.assertNotIn("error", by_id["good"])
        self.assertTrue(bad.name)
