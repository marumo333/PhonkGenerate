"""合成した小さな音源で、レンダリングと品質ゲートの骨格を確かめる。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.loops import write_wav
from pipeline.render_gate import judge_render
from pipeline.render_tsukuyomi import labels_from_ust, parse_ust_events, render_wav


def _bank(directory: Path) -> Path:
    bank = directory / "bank"
    bank.mkdir()
    sample_rate = 44100
    time = np.arange(int(0.6 * sample_rate)) / sample_rate
    audio = (0.2 * np.sin(2 * np.pi * 440.0 * time)).astype(np.float32)
    write_wav(bank / "a.wav", audio, sample_rate)
    (bank / "oto.ini").write_text(
        "a.wav=- あ,0,50,-400,20,10\n",
        encoding="utf-8",
    )
    (bank / "prefix.map").write_text("", encoding="utf-8")
    return bank


class RenderTest(unittest.TestCase):
    def test_render_and_gate_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bank = _bank(root)
            ust = root / "a.ust"
            ust.write_text(
                "[#SETTING]\nTempo=120\n[#0000]\nLength=480\nLyric=- あ\nNoteNum=69\n",
                encoding="utf-8",
            )
            tempo, events = parse_ust_events(ust.read_text(encoding="utf-8"))
            self.assertEqual(tempo, 120.0)
            self.assertEqual(len(events), 1)
            wav = root / "a.wav"
            labels = render_wav(ust, wav, bank, "self-made")
            self.assertTrue(wav.exists())
            report = judge_render(wav, labels, pitch_tol_cents=100.0)
            self.assertGreater(report["rms"], 0.0)
            self.assertLess(abs(report["wav_sec"] - labels["duration_sec"]), 0.05)
            self.assertIsNotNone(report["pitch_abs_cents_max"])
            self.assertLessEqual(report["pitch_abs_cents_max"], 100.0)
            self.assertTrue(report["ok"], report["reasons"])
            labels_only = labels_from_ust(ust, "self-made")
            self.assertEqual(labels_only["labels"][0]["note"], 69)
            self.assertEqual(labels_only["labels"][0]["phoneme"], "- あ")


if __name__ == "__main__":
    unittest.main()
