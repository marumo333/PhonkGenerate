"""段階の合格は、モデルが生成した音声で見る。網には出ない。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.loops import write_wav
from pipeline.stage_eval import cer_limit, evaluate_stage, normalize_cer_text, pitch_hit_rate


class CerRuleTest(unittest.TestCase):
    def test_limit_is_reference_plus_ten_points_capped_at_twenty(self):
        self.assertAlmostEqual(cer_limit(0.0159), 0.1159)
        self.assertAlmostEqual(cer_limit(0.15), 0.20)

    def test_normalization_keeps_long_vowel_and_folds_katakana(self):
        self.assertEqual(normalize_cer_text("カー ナビ、"), "かーなび")


class PitchRuleTest(unittest.TestCase):
    def test_frames_within_fifty_cents_count_as_hits(self):
        expected = np.full(10, 440.0)
        heard = np.full(10, 440.0)
        heard[0] = 440.0 * (2 ** (60 / 1200))
        rate = pitch_hit_rate(heard, expected, cents=50)
        self.assertAlmostEqual(rate, 0.9)


class GeneratedSourceTest(unittest.TestCase):
    def test_singing_eval_does_not_score_the_tsukuyomi_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            render = root / "commercial" / "renders"
            render.mkdir(parents=True)
            wav = render / "score.wav"
            write_wav(wav, np.zeros(44100, dtype=np.float32), 44100)
            (render / "score.labels.json").write_text(
                json.dumps({"labels": [{"phoneme": "な", "note": 60, "start_sec": 0.0, "duration_sec": 0.5}]}),
                encoding="utf-8",
            )
            report = evaluate_stage(root, 4, dry_run=False)
        self.assertFalse(report["passed"])
        self.assertNotEqual(report.get("source_kind"), "tsukuyomi-render")
        self.assertIn("generated", report.get("reason", "") + report.get("source_kind", ""))

    def test_singing_eval_scores_the_model_wav_when_checkpoints_exist(self):
        import torch

        from pipeline.diffusion import ShallowDiffusionAcoustic
        from pipeline.vocoder import BigVGANBase44k

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            render = root / "commercial" / "renders"
            render.mkdir(parents=True)
            wav = render / "score.wav"
            audio = np.zeros(22050, dtype=np.float32)
            audio[::200] = 0.2
            write_wav(wav, audio, 44100)
            (render / "score.labels.json").write_text(
                json.dumps(
                    {
                        "labels": [
                            {
                                "phoneme": "な",
                                "note": 60,
                                "start_sec": 0.0,
                                "duration_sec": 0.2,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            acoustic = root / "production" / "acoustic" / "acoustic.pt"
            vocoder = root / "production" / "vocoder" / "vocoder.pt"
            acoustic.parent.mkdir(parents=True)
            vocoder.parent.mkdir(parents=True)
            torch.save({"model": ShallowDiffusionAcoustic().state_dict()}, acoustic)
            torch.save({"generator": BigVGANBase44k().state_dict()}, vocoder)
            report = evaluate_stage(root, 3, dry_run=False)
            generated = root / "production" / "eval" / "stage3" / "generated.wav"
            self.assertTrue(generated.exists())
        self.assertEqual(report["source_kind"], "generated")
        self.assertTrue(str(report.get("generated", "")).endswith("generated.wav"))
        self.assertNotEqual(report.get("generated"), str(wav))
        if "reference_kind" in report:
            self.assertEqual(report["reference_kind"], "tsukuyomi-render")

    def test_rhythm_eval_uses_audio_from_the_pattern_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = evaluate_stage(root, 1, dry_run=False)
        self.assertFalse(report["passed"])
        self.assertNotEqual(report.get("source_kind"), "fixed-click")
