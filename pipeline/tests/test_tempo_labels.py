"""参照テンポ。名前とタグと解析値を、長さの小節数と突き合わせる。網には出ない。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.cost import cost_usd
from pipeline.tempo import accept_tempo_label, beat_grid, parse_bpm_candidates


class TempoLabelTest(unittest.TestCase):
    def test_name_bpm_accepted_when_duration_is_whole_bars(self):
        # 140 BPM、4/4、4 小節は 6.857 秒。
        label = accept_tempo_label(
            name="Brazilian Funk Drum Loop 140 BPM",
            tags=["phonk", "loop"],
            duration_sec=6.857,
            ac_tempo=None,
        )
        self.assertIsNotNone(label)
        self.assertEqual(label["ref_bpm"], 140.0)
        self.assertGreaterEqual(len(label["ref_beats"]), 8)
        self.assertAlmostEqual(label["ref_beats"][1] - label["ref_beats"][0], 60.0 / 140.0, places=5)

    def test_disagreeing_name_and_tag_are_rejected(self):
        label = accept_tempo_label(
            name="cowbell 140bpm",
            tags=["90bpm"],
            duration_sec=6.857,
            ac_tempo=140,
        )
        self.assertIsNone(label)

    def test_duration_that_is_not_whole_bars_is_rejected(self):
        label = accept_tempo_label(
            name="loop 120 BPM",
            tags=[],
            duration_sec=3.1,
            ac_tempo=120,
        )
        self.assertIsNone(label)

    def test_ac_tempo_alone_is_not_enough_without_a_name_or_tag(self):
        label = accept_tempo_label(
            name="untitled loop",
            tags=["drums"],
            duration_sec=8.0,
            ac_tempo=120,
        )
        self.assertIsNone(label)

    def test_parse_reads_name_and_tags(self):
        found = parse_bpm_candidates("Drift Phonk 130BPM", ["loop", "128 bpm"])
        self.assertEqual(found, {130.0, 128.0})

    def test_beat_grid_covers_the_duration(self):
        beats = beat_grid(120.0, 2.0)
        np.testing.assert_allclose(beats, [0.0, 0.5, 1.0, 1.5])


class SyntheticLoopTest(unittest.TestCase):
    def test_synthetic_loops_carry_known_tempo_and_commercial_license(self):
        from pipeline.synth_loops import write_stage1_loops

        with tempfile.TemporaryDirectory() as tmp:
            items = write_stage1_loops(Path(tmp))
        self.assertGreaterEqual(len(items), 8)
        bpms = [item["ref_bpm"] for item in items]
        self.assertGreaterEqual(min(bpms), 80)
        self.assertLessEqual(max(bpms), 160)
        judged = [item for item in items if item["rhythm_judge"]]
        self.assertGreaterEqual(len(judged), 8)
        for item in items:
            self.assertEqual(item["license"], "self-made")
            self.assertEqual(item["split"], "commercial")
            self.assertEqual(item["stage"], 1)
            self.assertTrue(item["ref_beats"])


class RhythmJudgeTest(unittest.TestCase):
    def test_unlabeled_fma_is_left_out_of_the_rhythm_judgement(self):
        from pipeline.train_production import rhythm_items

        items = [
            {"id": "fma-only-human", "status": "downloaded", "split": "commercial", "stage": 1},
            {
                "id": "synth-phonk-120",
                "status": "downloaded",
                "split": "commercial",
                "stage": 1,
                "ref_bpm": 120.0,
                "ref_beats": [0.0, 0.5],
                "rhythm_judge": True,
            },
        ]
        judged = rhythm_items(items)
        self.assertEqual([item["id"] for item in judged], ["synth-phonk-120"])

    def test_freesound_calibration_judges_tempo_only(self):
        from pipeline.train_production import calibration_checks

        item = {
            "id": "freesound-1",
            "ref_source": "name-or-tag",
            "ref_bpm": 120.0,
            "ref_beats": [0.0, 0.5],
            "rhythm_judge": True,
        }
        self.assertEqual(calibration_checks(item), ("tempo",))

    def test_synth_calibration_judges_tempo_and_beat_grid(self):
        from pipeline.train_production import calibration_checks

        item = {
            "id": "synth-phonk-120",
            "ref_source": "synthesis",
            "ref_bpm": 120.0,
            "ref_beats": [0.0, 0.5],
            "rhythm_judge": True,
        }
        self.assertEqual(calibration_checks(item), ("tempo", "beats"))

    def test_stage_one_does_not_pass_on_reference_material(self):
        from pipeline.train_production import stage1_passed

        self.assertFalse(stage1_passed(generated_audio=False, generated_ok=True))
        self.assertFalse(stage1_passed(generated_audio=True, generated_ok=False))
        self.assertTrue(stage1_passed(generated_audio=True, generated_ok=True))


class BenchCostTest(unittest.TestCase):
    def test_projection_uses_the_cap_formula(self):
        from pipeline.bench import project_cost

        report = project_cost(sec_per_step=0.1188, steps=200_000)
        self.assertAlmostEqual(report["cost_usd"], cost_usd(200_000, 0.1188))
        self.assertEqual(report["cap_usd"], 85.0)
        self.assertTrue(report["fits_cap"])
        over = project_cost(sec_per_step=0.4308, steps=400_000)
        self.assertFalse(over["fits_cap"])

    def test_cap_projection_uses_the_measured_vocoder_cost(self):
        from pipeline.bench import VOCODER_MEASURED_COST_USD, combined_projection

        report = combined_projection(acoustic_sec_per_step=0.1188, acoustic_steps=500_000)
        self.assertAlmostEqual(VOCODER_MEASURED_COST_USD, 11.97, places=2)
        self.assertAlmostEqual(
            report["combined_usd"],
            cost_usd(500_000, 0.1188) + VOCODER_MEASURED_COST_USD,
        )
