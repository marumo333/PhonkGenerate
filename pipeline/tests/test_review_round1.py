"""全体レビュー 1 周目で直した挙動。網にも GPU にも出ない。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.paths import passed_path
from pipeline.scores_selfmade import coverage_scores, score_lyrics


class CurriculumResumeTest(unittest.TestCase):
    def test_passed_stages_are_kept_apart_for_dry_runs(self):
        root = Path("/data")
        self.assertNotEqual(passed_path(root, dry_run=True), passed_path(root, dry_run=False))

    def test_passed_stages_and_vocoder_are_not_trained_again(self):
        from pipeline.curriculum_run import VOCODER, run_curriculum

        trained, marked, vocoder = [], [], []
        report = run_curriculum(
            prepare=lambda dry: {},
            train_stage=lambda stage, dry: trained.append(stage) or {"ran": 1},
            evaluate=lambda stage, dry: {"decision": "advance"},
            train_vocoder=lambda dry: vocoder.append(1) or {},
            evaluate_vocoder=lambda dry: {},
            dry_run=False,
            max_chunks=2,
            passed={VOCODER, 1, 2},
            mark=marked.append,
        )
        self.assertEqual(trained, [3, 4, 5])
        self.assertEqual(marked, [3, 4, 5])
        self.assertEqual(vocoder, [])
        self.assertNotIn("stopped", report)

    def test_exhausted_steps_stop_the_run(self):
        from pipeline.curriculum_run import VOCODER, run_curriculum

        report = run_curriculum(
            prepare=lambda dry: {},
            train_stage=lambda stage, dry: {"ran": 0, "stopped": "max-steps"},
            evaluate=lambda stage, dry: {"decision": "continue"},
            train_vocoder=lambda dry: {},
            evaluate_vocoder=lambda dry: {},
            dry_run=False,
            max_chunks=5,
            passed={VOCODER},
        )
        self.assertEqual(report["stopped"], "max-steps")
        self.assertEqual(len(report["history"]), 1)


class CoverageScoreTest(unittest.TestCase):
    def test_every_mora_is_sung_and_scores_stay_short(self):
        morae = ["ら", "り", "る", "れ", "ろ", "な", "に", "ぬ", "ね", "の"]
        scores = coverage_scores(morae, count=20, seed=1)
        self.assertEqual(len(scores), 20)
        sung = set("".join(score_lyrics(score) for score in scores))
        self.assertEqual(sung, set(morae))
        self.assertEqual(scores, coverage_scores(morae, count=20, seed=1))


class AlignmentCropTest(unittest.TestCase):
    def test_crop_keeps_phonemes_and_length_together(self):
        from pipeline.acoustic_dataset import crop_alignment

        ph = np.array([1, 2, 3])
        pitch = np.array([60, 62, 64])
        dur = np.array([10, 10, 10])
        for frames in (16, 40):
            out_ph, out_pitch, out_dur = crop_alignment(ph, pitch, dur, 30, frames)
            self.assertEqual(int(out_dur.sum()), frames)
            self.assertEqual(len(out_ph), len(out_dur))
            self.assertEqual(len(out_pitch), len(out_dur))


class SegmentStartTest(unittest.TestCase):
    def test_renders_are_covered_to_the_end(self):
        from pipeline.dataset_audio import SEGMENT, segment_starts

        starts = segment_starts(SEGMENT * 3 + 1, Path("commercial/renders/a.wav"), 4)
        self.assertEqual(starts, [0, SEGMENT, SEGMENT * 2, SEGMENT * 3])


class DryFixtureTest(unittest.TestCase):
    def test_dry_fixture_yields_enough_plans_to_split(self):
        from pipeline.llm.dataset import write_dataset

        # llm-dry と同じ引数。
        with tempfile.TemporaryDirectory() as tmp:
            manifest = write_dataset(Path(tmp), plan_count=20, requests_each=2, seed=20270102)
            rows = [json.loads(line) for line in (Path(tmp) / "llm" / "train-dry.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertGreater(manifest["train_pairs"], 2)
        self.assertGreaterEqual(len({row["prompt_seed"] for row in rows}), 2)


class TeacherFileNameTest(unittest.TestCase):
    def test_upload_accepts_only_plain_jsonl_and_run_records(self):
        import ast

        source = (Path(__file__).resolve().parents[1] / "modal_app.py").read_text(encoding="utf-8")
        node = next(
            item for item in ast.parse(source).body
            if isinstance(item, ast.FunctionDef) and item.name == "_teacher_jsonl_name"
        )
        scope = {"Path": Path}
        exec(compile(ast.Module([node], []), "modal_app", "exec"), scope)
        name = scope["_teacher_jsonl_name"]
        self.assertEqual(name("a.jsonl"), "a.jsonl")
        self.assertEqual(name("a.jsonl.run.json"), "a.jsonl.run.json")
        for bad in ("../a.jsonl", "a.json", "/etc/a.jsonl"):
            with self.assertRaises((ValueError, RuntimeError, SystemExit)):
                name(bad)


class PinnedRevisionTest(unittest.TestCase):
    def test_first_commit_is_kept(self):
        from pipeline.llm.revisions import pinned_revision

        with tempfile.TemporaryDirectory() as tmp:
            first = pinned_revision("org/model", Path(tmp), lookup=lambda _id: "a" * 40)
            second = pinned_revision("org/model", Path(tmp), lookup=lambda _id: "b" * 40)
            with self.assertRaisesRegex(RuntimeError, "コミット"):
                pinned_revision("org/other", Path(tmp), lookup=lambda _id: "main")
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
