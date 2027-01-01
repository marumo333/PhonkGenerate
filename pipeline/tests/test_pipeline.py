"""権利、費用、段階の順、段階 1 の煙試験。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.cost import allow_step, cost_usd, would_exceed
from pipeline.curriculum import distillation_allowed, finetune_allowed, stage_allowed
from pipeline.pdmx import split_rows
from pipeline.render_tsukuyomi import labels_from_ust, parse_ust
from pipeline.rights import COMMERCIAL, NONCOMMERCIAL, assert_commercial_clean, assign_split
from pipeline.evaluate import chroma_key, frechet_distance, rhythm_regularity, scale_hit_rate
from pipeline.freesound import decide_gen_ai, license_id
from pipeline.stage1 import smoke


class RightsTest(unittest.TestCase):
    def test_jpop_candidate_stays_noncommercial(self):
        split = assign_split(license_id="CC0-1.0", jpop_candidate=True, verified_original=False)
        self.assertEqual(split, NONCOMMERCIAL)

    def test_conflict_stays_noncommercial(self):
        split = assign_split(license_id="CC0-1.0", license_conflict=True)
        self.assertEqual(split, NONCOMMERCIAL)

    def test_cc0_is_commercial(self):
        self.assertEqual(assign_split(license_id="CC0-1.0"), COMMERCIAL)

    def test_tsukuyomi_terms_are_commercial(self):
        self.assertEqual(assign_split(license_id="tsukuyomi-utau-terms"), COMMERCIAL)

    def test_commercial_list_rejects_noncommercial(self):
        with self.assertRaises(ValueError):
            assert_commercial_clean([{"id": "x", "split": NONCOMMERCIAL}])


class CostTest(unittest.TestCase):
    def test_formula(self):
        self.assertAlmostEqual(cost_usd(3600, 1.0), 2.411)

    def test_cap(self):
        # 85 / 2.411 * 3600 秒ぶん。1 秒/ステップならそのステップ数で超える。
        steps = int(85.0 / 2.411 * 3600) + 1
        self.assertTrue(would_exceed(steps, 1.0))
        self.assertFalse(allow_step(steps, 1.0))
        self.assertTrue(allow_step(0, 0.115))


class CurriculumTest(unittest.TestCase):
    def test_order(self):
        self.assertTrue(stage_allowed(1, set()))
        self.assertFalse(stage_allowed(2, set()))
        self.assertTrue(stage_allowed(2, {1}))
        self.assertFalse(stage_allowed(5, {1, 2, 3}))

    def test_finetune_gate(self):
        self.assertFalse(finetune_allowed(tsukuyomi_trained=True, evaluated=True, decision=None))
        self.assertFalse(finetune_allowed(tsukuyomi_trained=True, evaluated=False, decision="go"))
        self.assertTrue(finetune_allowed(tsukuyomi_trained=True, evaluated=True, decision="go"))

    def test_distillation_gate(self):
        ready = dict(latency_measured=True, too_slow=True, evaluated=True, decision="go", cost_fits=True)
        self.assertTrue(distillation_allowed(**ready))
        self.assertFalse(distillation_allowed(**{**ready, "latency_measured": False}))
        self.assertFalse(distillation_allowed(**{**ready, "too_slow": False}))
        self.assertFalse(distillation_allowed(**{**ready, "evaluated": False}))
        self.assertFalse(distillation_allowed(**{**ready, "decision": None}))
        self.assertFalse(distillation_allowed(**{**ready, "cost_fits": False}))


class PdmxTest(unittest.TestCase):
    def test_dedup_and_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "PDMX.csv"
            path.write_text(
                "path,song_name,license_conflict,subset:no_license_conflict\n"
                "a,one,False,True\n"
                "a,one,False,True\n"
                "b,two,True,False\n"
                "c,jpop,False,True\n",
                encoding="utf-8",
            )
            split = split_rows(path, jpop_ids={"jpop"})
            self.assertEqual([row["id"] for row in split[COMMERCIAL]], ["a"])
            self.assertEqual(sorted(row["id"] for row in split[NONCOMMERCIAL]), ["b", "c"])


class RenderLabelTest(unittest.TestCase):
    def test_ust_labels(self):
        text = "[#0000]\nLyric=あ\nLength=480\nNoteNum=60\n[#0001]\nLyric=R\nLength=240\nNoteNum=60\n"
        notes = parse_ust(text)
        self.assertEqual(len(notes), 1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.ust"
            path.write_text(text, encoding="utf-8")
            labels = labels_from_ust(path, "self-made")
            self.assertEqual(labels["labels"][0]["note"], 60)
            with self.assertRaises(ValueError):
                labels_from_ust(path, "cover-video")


class FreesoundPolicyTest(unittest.TestCase):
    def test_cc0_label(self):
        self.assertEqual(license_id("Creative Commons 0"), "CC0-1.0")
        self.assertIsNone(license_id("Attribution"))

    def test_gen_ai_preference(self):
        self.assertEqual(decide_gen_ai("no-additional-preferences")[0], "commercial")
        self.assertEqual(decide_gen_ai("open-source-models")[0], "commercial")
        self.assertEqual(decide_gen_ai("noncommercial-open-source-models")[0], "noncommercial")
        self.assertEqual(decide_gen_ai("no-gen-ai")[0], "reject")
        self.assertEqual(decide_gen_ai(None)[0], "unverified")


class EvaluateTest(unittest.TestCase):
    def test_numpy_metrics(self):
        chroma = np.zeros(12)
        chroma[9] = 1
        self.assertEqual(chroma_key(chroma), 9)
        self.assertEqual(scale_hit_rate(np.array([60, 62, 64]), {0, 2, 4}), 1.0)
        self.assertLess(rhythm_regularity(np.array([0.0, 0.5, 1.0, 1.5])), 1e-9)
        same = np.eye(4)
        self.assertLess(abs(frechet_distance(same, same)), 1e-6)


class Stage1SmokeTest(unittest.TestCase):
    def test_smoke_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = smoke(Path(tmp))
            self.assertGreater(report["first"]["steps_ran"], 0)
            self.assertEqual(report["resumed"]["start_step"], 12)
            self.assertIsNotNone(report["resumed"]["loss_last"])


if __name__ == "__main__":
    unittest.main()
