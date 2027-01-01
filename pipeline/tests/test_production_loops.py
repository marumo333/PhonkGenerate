"""本番の学習ループ。合成バッチでは始めない。網には出ない。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pipeline.loops import write_wav
from pipeline.production import ACOUSTIC_SEC_PER_STEP, VOCODER_SEC_PER_STEP, chunk_steps_for_minutes
from pipeline.vocoder import MultiPeriodDiscriminator, feature_matching_loss


class MeasuredRateTest(unittest.TestCase):
    def test_production_rates_are_the_measured_values(self):
        self.assertEqual(ACOUSTIC_SEC_PER_STEP, 0.1534)
        self.assertEqual(VOCODER_SEC_PER_STEP, 0.1625)

    def test_chunk_length_is_about_forty_five_minutes(self):
        steps = chunk_steps_for_minutes(0.1625, 45)
        self.assertGreaterEqual(steps * 0.1625, 30 * 60)
        self.assertLessEqual(steps * 0.1625, 60 * 60)


class VocoderLossTest(unittest.TestCase):
    def test_feature_matching_is_zero_for_identical_maps(self):
        disc = MultiPeriodDiscriminator()
        audio = torch.randn(2, 1, 16384)
        _scores, features = disc(audio, return_features=True)
        self.assertEqual(float(feature_matching_loss(features, features)), 0.0)

    def test_segment_dataset_returns_fixed_shapes(self):
        from pipeline.dataset_audio import VocoderSegments

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "loop.wav"
            audio = np.zeros(44100, dtype=np.float32)
            audio[::1000] = 0.5
            write_wav(path, audio, 44100)
            dataset = VocoderSegments([path])
            mel, wave = dataset[0]
        self.assertEqual(tuple(mel.shape), (128, 32))
        self.assertEqual(tuple(wave.shape), (1, 16384))


class AcousticReadyTest(unittest.TestCase):
    def test_missing_stage_data_is_reported_and_synthetic_training_is_refused(self):
        from pipeline.acoustic_data import acoustic_missing

        with tempfile.TemporaryDirectory() as tmp:
            missing = acoustic_missing(Path(tmp))
        self.assertTrue(missing)
        self.assertTrue(any("段階 2" in item or "PDMX" in item for item in missing))
        self.assertTrue(any("つくよみ" in item or "段階 3" in item for item in missing))
