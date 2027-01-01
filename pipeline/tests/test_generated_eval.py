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


class PitchDefinitionTest(unittest.TestCase):
    def test_missing_voice_counts_against_the_rate_like_mir_eval(self):
        import mir_eval

        expected = np.full(1000, 440.0)
        heard = np.zeros(1000)
        heard[:100] = 440.0
        self.assertAlmostEqual(pitch_hit_rate(heard, expected), 0.1)
        times = np.arange(1000) * 0.01
        reference = mir_eval.melody.raw_pitch_accuracy(
            *mir_eval.melody.to_cent_voicing(times, expected, times, heard)
        )
        self.assertAlmostEqual(pitch_hit_rate(heard, expected), reference)

    def test_frames_silent_in_the_score_are_not_counted(self):
        expected = np.array([440.0, 0.0, 440.0, 0.0])
        heard = np.array([440.0, 440.0, 440.0, 440.0])
        self.assertAlmostEqual(pitch_hit_rate(heard, expected), 1.0)


def _write_reference(root: Path, name: str = "eval-000") -> Path:
    render = root / "commercial" / "eval-renders"
    render.mkdir(parents=True, exist_ok=True)
    wav = render / f"{name}.wav"
    audio = np.zeros(22050, dtype=np.float32)
    audio[::200] = 0.2
    write_wav(wav, audio, 44100)
    (render / f"{name}.labels.json").write_text(
        json.dumps(
            {
                "text": "朝だ",
                "duration_sec": 0.5,
                "labels": [{"phoneme": "な", "note": 60, "start_sec": 0.0, "duration_sec": 0.2}],
            }
        ),
        encoding="utf-8",
    )
    return wav


class GeneratedSourceTest(unittest.TestCase):
    def test_singing_eval_without_checkpoints_does_not_score_the_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_reference(root)
            report = evaluate_stage(root, 4, dry_run=False, transcribe=lambda wav: "朝だ")
        self.assertFalse(report["passed"])
        self.assertIn("生成", report["reason"])

    def test_singing_eval_refuses_too_few_phrases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_reference(root)
            for name in ("acoustic/acoustic.pt", "vocoder/vocoder.pt"):
                path = root / "train" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"")
            report = evaluate_stage(root, 3, dry_run=False, transcribe=lambda wav: "朝だ")
        self.assertFalse(report["passed"])
        self.assertIn("50", report["reason"])

    def test_singing_eval_scores_the_model_wav_when_checkpoints_exist(self):
        import torch

        from pipeline.diffusion import ShallowDiffusionAcoustic
        from pipeline.vocoder import BigVGANBase44k

        heard = []

        def transcribe(wav):
            heard.append(wav)
            return "朝だ"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = _write_reference(root)
            acoustic = root / "train-dry" / "acoustic" / "acoustic.pt"
            vocoder = root / "train-dry" / "vocoder" / "vocoder.pt"
            acoustic.parent.mkdir(parents=True)
            vocoder.parent.mkdir(parents=True)
            torch.save({"model": ShallowDiffusionAcoustic().state_dict()}, acoustic)
            torch.save({"generator": BigVGANBase44k().state_dict()}, vocoder)
            report = evaluate_stage(root, 3, dry_run=True, transcribe=transcribe)
            generated = root / "train-dry" / "eval" / "stage3" / "generated" / reference.name
            self.assertTrue(generated.exists())
        self.assertEqual(report["source_kind"], "generated")
        self.assertEqual(report["reference_kind"], "tsukuyomi-render")
        self.assertEqual(report["phrases"], 1)
        self.assertFalse(report["passed"])
        self.assertIn(generated, heard)
        self.assertIn(reference, heard)

    def test_rhythm_eval_uses_audio_from_the_pattern_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = evaluate_stage(root, 1, dry_run=False)
        self.assertFalse(report["passed"])
        self.assertNotEqual(report.get("source_kind"), "fixed-click")

    def test_constant_patterns_do_not_pass(self):
        from pipeline.stage_eval import degenerate_grid

        self.assertIsNotNone(degenerate_grid(np.ones((128, 3))))
        self.assertIsNotNone(degenerate_grid(np.zeros((128, 3))))
        alternating = np.zeros((128, 3))
        alternating[::4, 0] = 1
        self.assertIsNone(degenerate_grid(alternating))
        # 生成の種の先頭キックだけでは、低域が鳴ったことにしない。
        seed_only = np.zeros((128, 3))
        seed_only[0, 0] = 1
        seed_only[::2, 1] = 1
        self.assertIsNotNone(degenerate_grid(seed_only))

    def test_stage_five_does_not_borrow_stage_one_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage1 = root / "train" / "stage1" / "stage1.pt"
            stage1.parent.mkdir(parents=True)
            stage1.write_bytes(b"")
            report = evaluate_stage(root, 5, dry_run=False)
        self.assertFalse(report["passed"])
        self.assertIn("チェックポイントが無く", report["reason"])
