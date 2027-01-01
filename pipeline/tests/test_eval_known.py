"""既知の答えがある合成音で、評価の道具が答えを取り戻すこと。

Python 3.13 と、librosa 1.1.0、mir_eval 0.8.2 が必要。無いときは飛ばさない。
許容は 2027-01-01 の測定に余裕を足した値。測定の本文は docs/empirical-research.md。
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.evaluate import (
    beat_f_measure,
    chroma,
    chroma_key,
    detect_pitch,
    detect_tempo_beats,
    note_f_measure,
    notes_from_pitch,
    require_pinned,
    rhythm_regularity,
    scale_hit_rate,
)
from pipeline.loops import decode_mono, write_wav

SR = 22050
# 測定: 90→89.103、120→117.454、136→135.999、140→143.555。最大差は 3.555。
TEMPO_ABS_TOL = 5.0
# 測定した拍の F 値の最小は 0.919。
BEAT_F_MIN = 0.85
# 測定した正弦波の中央値は 220、440、880。利用者の記録は 440 Hz を 439.7 Hz。
PITCH_ABS_TOL = 1.0
NOTE_F_MIN = 0.99


def click_track(bpm: float, seconds: float = 8.0) -> np.ndarray:
    audio = np.zeros(int(seconds * SR), dtype=np.float32)
    width = int(0.01 * SR)
    time = 0.0
    step = 60.0 / bpm
    while time < seconds:
        start = int(time * SR)
        audio[start : start + width] = 0.9
        time += step
    return audio


def sine(hz: float, seconds: float = 2.0) -> np.ndarray:
    time = np.arange(int(seconds * SR)) / SR
    return (0.4 * np.sin(2 * np.pi * hz * time)).astype(np.float32)


class KnownAnswerTest(unittest.TestCase):
    def test_pinned_versions(self):
        found = require_pinned()
        self.assertEqual(found["librosa"], "1.1.0")
        self.assertEqual(found["mir_eval"], "0.8.2")

    def test_click_tempo_and_beats(self):
        for bpm in (90.0, 120.0, 136.0, 140.0):
            with self.subTest(bpm=bpm):
                audio = click_track(bpm)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "click.wav"
                    write_wav(path, audio, SR)
                    loaded = decode_mono(path, SR)
                tempo, beats = detect_tempo_beats(loaded, SR)
                self.assertLessEqual(abs(tempo - bpm), TEMPO_ABS_TOL)
                reference = np.arange(0.0, 8.0, 60.0 / bpm)
                self.assertGreaterEqual(beat_f_measure(reference, beats), BEAT_F_MIN)
                self.assertLess(rhythm_regularity(beats), 0.15)

    def test_sine_pitch(self):
        for hz in (220.0, 440.0, 880.0):
            with self.subTest(hz=hz):
                f0, voiced = detect_pitch(sine(hz), SR)
                heard = f0[voiced]
                self.assertGreater(heard.size, 0)
                self.assertLessEqual(abs(float(np.median(heard)) - hz), PITCH_ABS_TOL)

    def test_two_note_score(self):
        audio = np.concatenate([sine(440.0, 1.0), sine(880.0, 1.0)])
        f0, voiced = detect_pitch(audio, SR)
        import librosa

        times = librosa.times_like(f0, sr=SR)
        notes = notes_from_pitch(f0, voiced, times)
        self.assertGreaterEqual(len(notes), 2)
        est_intervals = np.array([[note[0], note[1]] for note in notes], dtype=np.float64)
        est_pitches = np.array([note[2] for note in notes], dtype=np.float64)
        ref_intervals = np.array([[0.0, 1.0], [1.0, 2.0]], dtype=np.float64)
        ref_pitches = np.array([440.0, 880.0], dtype=np.float64)
        self.assertGreaterEqual(note_f_measure(ref_intervals, ref_pitches, est_intervals, est_pitches), NOTE_F_MIN)
        midi = np.round(69 + 12 * np.log2(est_pitches / 440.0)).astype(np.int64)
        self.assertEqual(scale_hit_rate(midi, {9, 4}), 1.0)

    def test_c_major_chord_key(self):
        time = np.arange(int(2.0 * SR)) / SR
        chord = sum(0.2 * np.sin(2 * np.pi * hz * time) for hz in (261.63, 329.63, 392.00))
        values = chroma(chord.astype(np.float32), SR)
        self.assertEqual(chroma_key(values), 0)
        mean = values.mean(axis=1)
        self.assertGreater(mean[0], mean[1])
        self.assertGreater(mean[4], mean[1])
        self.assertGreater(mean[7], mean[1])

    def test_silence_and_short_click(self):
        silence = np.zeros(SR * 2, dtype=np.float32)
        tempo, beats = detect_tempo_beats(silence, SR)
        self.assertEqual(beats.size, 0)
        self.assertEqual(tempo, 0.0)
        f0, voiced = detect_pitch(silence, SR)
        self.assertEqual(int(voiced.sum()), 0)
        self.assertTrue(np.isnan(f0).all())
        short = click_track(120.0, seconds=0.2)
        _tempo, short_beats = detect_tempo_beats(short, SR)
        self.assertEqual(short_beats.size, 0)


if __name__ == "__main__":
    unittest.main()
