import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

from score import acoustics, error_rate


def voice(hz, seconds=1.5, sr=24000, brightness=800, gain=0.3):
    t = np.arange(int(seconds * sr)) / sr
    x = sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 30) if hz * k < sr / 2)
    x = sosfilt(butter(1, brightness, fs=sr, output="sos"), x)
    return sr, (x / np.abs(x).max() * gain * 32767).astype(np.int16)


class Score(unittest.TestCase):
    def measure(self, **kw):
        with TemporaryDirectory() as d:
            p = Path(d) / "a.wav"
            wavfile.write(p, *voice(**kw))
            return acoustics(p)

    def test_pitch_matches_known_tone(self):
        for hz in (80, 110, 160, 220, 330, 440):
            self.assertAlmostEqual(self.measure(hz=hz)["pitch_hz"] / hz, 1, delta=0.03)

    def test_pitch_outside_range_is_unknown_not_a_bound(self):
        self.assertTrue(np.isnan(self.measure(hz=45)["pitch_hz"]) or self.measure(hz=45)["pitch_hz"] < 100)

    def test_effort_follows_brightness_not_volume(self):
        soft, bright = self.measure(hz=150, brightness=500), self.measure(hz=150, brightness=4000)
        quiet = self.measure(hz=150, brightness=4000, gain=0.05)
        self.assertGreater(bright["effort_db"], soft["effort_db"] + 3)
        self.assertAlmostEqual(quiet["effort_db"], bright["effort_db"], delta=0.3)
        self.assertLess(quiet["level_db"], bright["level_db"] - 10)

    def test_japanese_ignores_spelling_but_counts_wrong_sound(self):
        self.assertEqual(error_rate("静かな季節", "しずかなきせつ", "japanese"), 0)
        self.assertGreater(error_rate("静かな季節", "静かな景色", "japanese"), 0)

    def test_english_and_silence(self):
        self.assertEqual(error_rate("Open the door", "open the door.", "english"), 0)
        self.assertEqual(error_rate("open", "", "english"), 1)


if __name__ == "__main__":
    unittest.main()
