"""全体レビュー 1 周目で直した挙動。網にも GPU にも出ない。"""
from __future__ import annotations

import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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
        # 段階 4 は段階 3 の重みを先に評価して、通れば学習しない。
        self.assertEqual(trained, [3, 5])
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


class RoundTwoTest(unittest.TestCase):
    def test_broken_key_is_not_printed(self):
        import os

        from pipeline.freesound import api_key

        with mock.patch.dict(os.environ, {"FREESOUND_API_KEY": "abc\ndef"}):
            with self.assertRaises(RuntimeError) as caught:
                api_key()
        self.assertNotIn("abc", str(caught.exception))

    def test_short_notes_are_not_failures(self):
        from pipeline.loops import write_wav
        from pipeline.render_gate import judge_render

        tone = (0.5 * np.sin(2 * np.pi * 440.0 * np.arange(44100) / 44100)).astype(np.float32)
        long = {"phoneme": "ら", "start_sec": 0.0, "duration_sec": 0.5, "note": 69}
        short = {"phoneme": "り", "start_sec": 0.6, "duration_sec": 0.12, "note": 69}
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "a.wav"
            write_wav(wav, tone, 44100)
            labels = {"duration_sec": 1.0, "labels": [long, short]}
            self.assertEqual(judge_render(wav, labels, pitch_tol_cents=100)["reasons"], [])
            labels["labels"] = [long, short, short]
            self.assertFalse(judge_render(wav, labels, pitch_tol_cents=100)["ok"])

    def test_draft_chunks_are_not_evaluated_and_stage_four_is_checked_first(self):
        from pipeline.curriculum_run import VOCODER, run_curriculum

        trained, evaluated = [], []
        chunks = iter([{"draft_done": False}, {"draft_done": True}])

        def train(stage, dry):
            trained.append(stage)
            return next(chunks)

        run_curriculum(
            prepare=lambda dry: {},
            train_stage=train,
            evaluate=lambda stage, dry: evaluated.append(stage) or {"decision": "advance"},
            train_vocoder=lambda dry: {},
            evaluate_vocoder=lambda dry: {},
            dry_run=False,
            max_chunks=5,
            passed={VOCODER, 1, 2, 5},
        )
        self.assertEqual(trained, [3, 3])
        self.assertEqual(evaluated, [3, 4])

    def test_generation_stops_when_the_plan_closes(self):
        import torch

        from pipeline.llm.predict import _stop_at_plan

        class Letters:
            def decode(self, ids, skip_special_tokens=True):
                return "".join(chr(int(i)) for i in ids)

        criteria = _stop_at_plan(Letters(), 1)[0]
        for text, done in (('x{"a": {"b": 1}', False), ('x{"a": {"b": 1}}', True), ("x}", False)):
            ids = torch.tensor([[ord(c) for c in text]])
            self.assertEqual(bool(criteria(ids, None)[0]), done, text)


class PublicDomainComposerTest(unittest.TestCase):
    def test_list_holds_only_composers_dead_for_over_a_century(self):
        from pipeline.pd_composers import COMPOSERS, NAMES, PD_DEATH_YEAR_MAX, normalize_composer

        self.assertEqual(PD_DEATH_YEAR_MAX, 1926)
        self.assertTrue(all(year <= PD_DEATH_YEAR_MAX for year, _ in COMPOSERS))
        self.assertTrue(all(normalize_composer(name) == name for name in NAMES))

    def test_only_a_whole_known_name_passes(self):
        from pipeline.pd_composers import death_year

        for name in ("J.S. Bach", "Beethoven, Ludwig van", "Frédéric Chopin (1810-1849)", "Antonín Dvořák"):
            self.assertIsNotNone(death_year(name), name)
        for name in (
            "",
            "Bach",
            "Beethoven",
            "Traditional",
            "Strauss",
            "Joplin",
            "Toby Fox",
            "Bach arr. Smith",
            "Mozart (arr. Smith)",
            "Beethoven / Rihanna",
            "Richard Strauss",
        ):
            self.assertIsNone(death_year(name), name)


class PdmxRhythmTest(unittest.TestCase):
    HEADER = "mid,title,composer_name,genres,license_url,license_conflict,subset:deduplicated\n"
    PD = "https://creativecommons.org/publicdomain/zero/1.0/"

    def rows(self) -> str:
        return self.HEADER + "".join(
            f"./mid/{name}.mid,{title},{composer},{genre},{url},{conflict},{dedup}\n"
            for name, title, composer, genre, url, conflict, dedup in (
                ("ok", "Minuet", "J.S. Bach", "classical", self.PD, "False", "True"),
                ("modern", "Theme", "Toby Fox", "classical", self.PD, "False", "True"),
                ("unknown", "Air", "Traditional", "folk", self.PD, "False", "True"),
                ("jpop", "夜の歌", "x", "pop", self.PD, "False", "True"),
                ("anime", "Theme", "x", "anime", self.PD, "False", "True"),
                ("conflict", "Waltz", "x", "folk", self.PD, "True", "True"),
                ("by-nc", "Reel", "x", "folk", "https://creativecommons.org/licenses/by-nc/4.0/", "False", "True"),
                ("copy", "Minuet", "J.S. Bach", "classical", self.PD, "False", "False"),
            )
        )

    def test_only_commercial_songs_are_chosen(self):
        from pipeline.pdmx import split_rows

        split = split_rows(io.StringIO(self.rows()))
        self.assertEqual([row["mid"] for row in split["commercial"]], ["./mid/ok.mid"])
        self.assertEqual(len(split["noncommercial"]), 6)

    def test_either_conflict_column_excludes_the_song(self):
        from pipeline.pdmx import split_rows

        table = "mid,composer_name,license_url,subset:no_license_conflict,subset:deduplicated\n" + "".join(
            f"./mid/{name}.mid,J.S. Bach,{self.PD},{clean},True\n" for name, clean in (("ok", "True"), ("conflict", "False"))
        )
        self.assertEqual([row["mid"] for row in split_rows(io.StringIO(table))["commercial"]], ["./mid/ok.mid"])

    def test_mojibake_japanese_is_still_japanese(self):
        from pipeline.pdmx import looks_jpop

        for title in ("夜に駆ける", "さくら", "ボカロ"):
            for codec in ("latin-1", "cp1252"):
                broken = title.encode("utf-8").decode(codec, errors="ignore")
                self.assertTrue(looks_jpop({"title": broken}), (title, codec))
        self.assertTrue(looks_jpop({"title": "夜の歌"}))
        self.assertFalse(looks_jpop({"title": "Für Elise", "composer_name": "Antonín Dvořák"}))
        self.assertFalse(looks_jpop({"title": "Waltz with piano accompaniment"}))
        self.assertTrue(looks_jpop({"tags": "anime-piano"}))
        self.assertTrue(looks_jpop({"groups": "J Pop covers"}))

    def test_missing_column_stops(self):
        from pipeline.pdmx import split_rows

        with self.assertRaisesRegex(RuntimeError, "重複の除去"):
            split_rows(io.StringIO("mid,composer_name,license_url,license_conflict\n"))

    def test_archive_is_read_without_writing_files(self):
        from pipeline.pdmx import commercial_grids

        names = ("ok", "modern", "unknown", "jpop", "anime", "conflict", "by-nc", "copy")
        with tempfile.TemporaryDirectory() as tmp:
            table = Path(tmp) / "PDMX.csv"
            table.write_text(self.rows(), encoding="utf-8")
            archive = Path(tmp) / "mid.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                for name in names:
                    _add(tar, f"mid/{name}.mid", _midi([36, 60, 84] * 8))
            grids = commercial_grids(table, archive)
            self.assertEqual(sorted(path.name for path in Path(tmp).iterdir()), ["PDMX.csv", "mid.tar.gz"])
        self.assertEqual(grids.shape, (1, 128, 3))
        self.assertEqual(grids[0, 0].tolist(), [1.0, 0.0, 0.0])
        self.assertEqual(grids[0, 4].tolist(), [0.0, 1.0, 0.0])
        self.assertEqual(grids[0, 8].tolist(), [0.0, 0.0, 1.0])

    def test_other_meters_and_broken_files_are_skipped(self):
        from pipeline.pdmx import rhythm_grid

        self.assertIsNotNone(rhythm_grid(_midi([60] * 20)))
        self.assertIsNone(rhythm_grid(_midi([60] * 20, meter=(3, 2))))
        self.assertIsNone(rhythm_grid(_midi([60] * 4)))
        self.assertIsNone(rhythm_grid(_midi([60] * 20)[:40]))
        self.assertIsNone(rhythm_grid(b"not midi"))


class VocoderEarlyStopTest(unittest.TestCase):
    def history(self, *losses, steps=10_000):
        return [{"steps": steps * (index + 1), "loss": loss} for index, loss in enumerate(losses)]

    def test_stops_after_two_flat_chunks(self):
        from pipeline.vocoder_eval import should_stop

        self.assertTrue(should_stop(self.history(1.0, 0.8, 0.79, 0.795)))
        self.assertFalse(should_stop(self.history(1.0, 0.8, 0.79, 0.75)))
        self.assertFalse(should_stop(self.history(1.0, 0.99, 0.995, steps=5_000)))
        self.assertFalse(should_stop(self.history(1.0, 1.0)))

    def test_same_step_is_not_counted_twice(self):
        from pipeline.vocoder_eval import record_and_decide

        with tempfile.TemporaryDirectory() as tmp:
            for _ in range(3):
                record_and_decide(Path(tmp), steps=40_000, loss=1.0)
            rows = json.loads((Path(tmp) / "eval.json").read_text(encoding="utf-8"))
        self.assertEqual(rows, [{"steps": 40_000, "loss": 1.0}])

    def test_loss_is_measured_from_the_saved_generator(self):
        import torch

        from pipeline.loops import write_wav
        from pipeline.vocoder import BigVGANBase44k
        from pipeline.vocoder_eval import held_out_mel_loss

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "vocoder.pt"
            self.assertIsNone(held_out_mel_loss(root, checkpoint))
            renders = root / "commercial" / "eval-renders"
            renders.mkdir(parents=True)
            write_wav(renders / "a.wav", 0.1 * np.sin(np.arange(22_050) * 0.06), 44_100)
            torch.save({"generator": BigVGANBase44k().state_dict()}, checkpoint)
            loss = held_out_mel_loss(root, checkpoint)
        self.assertGreater(loss, 0.0)


class ModelCardTest(unittest.TestCase):
    def test_card_carries_the_credit_blocks_of_the_rights_document(self):
        docs = Path(__file__).resolve().parents[2] / "docs"
        rights = (docs / "rights.md").read_text(encoding="utf-8")
        card = (docs / "model-card.md").read_text(encoding="utf-8")
        blocks = rights.split("```\n")[1::2]
        self.assertEqual(len(blocks), 3)
        for block in blocks:
            self.assertIn(block, card)
        self.assertTrue(card.split("---\n", 2)[2].lstrip().startswith("```\n" + blocks[0]))


class RoundThreeTest(unittest.TestCase):
    def test_sounds_that_left_cc0_or_vanished_are_removed(self):
        from pipeline.download import _recheck_freesound
        from pipeline.freesound import FreesoundItemError

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "commercial" / "raw"
            raw.mkdir(parents=True)
            for sound_id in (1, 2):
                (raw / f"freesound-{sound_id}.wav").write_bytes(b"x")
            manifest = {
                "items": [
                    {"id": f"freesound-{n}", "source_url": "u", "split": "commercial", "status": "downloaded"}
                    for n in (1, 2)
                ]
            }

            def fetch(sound_id, key):
                if sound_id == 1:
                    raise FreesoundItemError("Freesound API: HTTP 404")
                return {"license": "https://creativecommons.org/licenses/by-nc/4.0/"}

            seen: set[int] = set()
            with mock.patch("pipeline.download.fetch_sound", side_effect=fetch):
                kept = _recheck_freesound(root, manifest, root / "nc", {"items": []}, "dummy", seen)
            self.assertEqual(kept, 0)
            self.assertEqual(list(raw.iterdir()), [])
            self.assertEqual([row["status"] for row in manifest["items"]], ["blocked", "blocked"])
            self.assertEqual(seen, {1, 2})

    def test_surname_only_composers_are_rejected(self):
        from pipeline.pd_composers import COMPOSERS

        for _year, aliases in COMPOSERS:
            for alias in aliases.split("|"):
                self.assertNotIn(alias, {"rimsky korsakov", "saint saens"})
                self.assertIn(" ", alias)

    def test_broken_teacher_lines_are_rejected_not_fatal(self):
        from pipeline.llm.ingest import parse_record, records_to_pairs

        plans = {"p": {"vocal": True, "sections": [{"name": "hook"}]}}
        broken = [
            parse_record("{"),
            parse_record('["p"]'),
            {"plan_id": "p", "requests": [{"style": "casual"}]},
            {"plan_id": "p", "requests": ["曲"]},
            {"plan_id": "p", "requests": [{"style": "casual", "text": "曲"}], "lyrics": {"hook": [1]}},
        ]
        pairs, rejected = records_to_pairs(plans, broken)
        self.assertEqual(pairs, [])
        self.assertEqual([row["reasons"] for row in rejected], [["malformed-record"]] * 5)


class RoundFourTest(unittest.TestCase):
    def budget(self, root: Path, *, modal_usd: float | None = None, now: float = 0.0):
        from pipeline.billing import Budget

        return Budget(root, clock=lambda: now, fetch=lambda: {"modal_usd": modal_usd, "matched": 0})

    def seed(self, root: Path, usd: float) -> None:
        path = root / "production" / "ledger.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"legacy_usd": usd, "containers": []}), encoding="utf-8")

    def test_new_reservations_stack_on_top_of_a_higher_invoice(self):
        from pipeline.billing import BudgetExceeded

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.seed(root, 60.0)
            budget = self.budget(root, modal_usd=77.0)
            # 3,600 秒で 2 ドル。請求の反映が止まっていても、2 つ目は 80 ドルの線で断る。
            budget.reserve("a", "gpu", rate=2.0, timeout_sec=3598)
            with self.assertRaises(BudgetExceeded):
                budget.reserve("b", "gpu", rate=2.0, timeout_sec=3598)
            self.assertAlmostEqual(budget.status()["spent_usd"], 79.0)

    def test_second_outer_run_is_refused_until_the_reservation_expires(self):
        from pipeline.billing import ConcurrentRun

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = self.budget(root)
            first.reserve("train", "gpu", rate=1.0, timeout_sec=600)
            first.reserve("evaluate", "gpu", rate=1.0, timeout_sec=600)
            with self.assertRaises(ConcurrentRun):
                self.budget(root).reserve("train", "gpu", rate=1.0, timeout_sec=600)
            self.budget(root, now=1000.0).reserve("train", "gpu", rate=1.0, timeout_sec=600)

    def test_every_dry_run_trains_the_acoustic_model_again(self):
        import time

        from pipeline.curriculum_train import train_acoustic_chunk

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "commercial" / "acoustic"
            data.mkdir(parents=True)
            np.savez(
                data / "a.npz",
                mel=np.zeros((40, 128), dtype=np.float32),
                ph=np.array([1, 2]),
                pitch=np.array([60, 62]),
                dur=np.array([20, 20]),
            )
            ran = []
            for _ in range(2):
                report = train_acoustic_chunk(root, steps=None, dry_run=True, container_started=time.time())
                ran.append(sum(row["steps_ran"] for row in report["phases"]))
        self.assertEqual(ran, [2, 2])

    def test_earlier_unbilled_cost_is_charged_to_audio_only(self):
        from pipeline.billing import LLM_LEDGER, Budget

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.seed(root, 40.0)
            invoice = [49.0]

            def budget(ledger_file):
                return Budget(
                    root, ledger_file=ledger_file, fetch=lambda: {"modal_usd": invoice[0], "matched": 0}
                )

            llm = budget(LLM_LEDGER)
            self.assertAlmostEqual(llm.status()["spent_usd"], 0.0)
            self.assertAlmostEqual(budget("ledger.json").status()["spent_usd"], 49.0)
            # LLM の実行中に増えた分は、LLM にも足す。音声は全部を持つ。
            invoice[0] = 51.0
            self.assertAlmostEqual(llm.status()["spent_usd"], 2.0)
            self.assertAlmostEqual(budget("ledger.json").status()["spent_usd"], 51.0)

    def test_audio_and_llm_do_not_run_at_the_same_time(self):
        from pipeline.billing import LLM_LEDGER, Budget, ConcurrentRun

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.budget(root).reserve("train", "gpu", rate=1.0, timeout_sec=600)
            llm = Budget(root, ledger_file=LLM_LEDGER, clock=lambda: 0.0, fetch=lambda: {"modal_usd": None})
            with self.assertRaises(ConcurrentRun):
                llm.reserve("llm", "gpu", rate=1.0, timeout_sec=600)

    def test_settled_reservations_do_not_stay_as_invoice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            budget = self.budget(root, modal_usd=1.0)
            entries = [budget.reserve(name, "gpu", rate=36.0, timeout_sec=298) for name in ("a", "b", "c")]
            for entry in entries:
                budget.settle(entry, 8.0)
            # 始める前の請求 1 ドルに、実額の 0.3 ドルを積む。予約の 9 ドルは残らない。
            status = budget.status()
            self.assertAlmostEqual(status["spent_usd"], 1.3)
            self.assertAlmostEqual(status["modal_usd"], 1.0)

    def test_requests_must_match_the_plan_tempo_and_key(self):
        from pipeline.llm.filters import check_pair
        from pipeline.llm.plans import make_plan

        plan = make_plan("150BPMのDマイナーのインスト、ボーカルなし")
        self.assertEqual((plan["bpm"], plan["key"], plan["vocal"]), (150, "D", False))
        for request in ("BPMは150でインスト", "テンポ150、Dマイナーのインスト"):
            self.assertEqual(check_pair(request, plan), [], request)
        for request in ("BPMは90でインスト", "BPM は 90 のインスト", "テンポ90のインスト"):
            self.assertIn("bpm-mismatch", check_pair(request, plan), request)
        self.assertIn("key-mismatch", check_pair("Cマイナーのインスト", plan))

    def test_short_and_full_width_spellings_are_checked(self):
        from pipeline.llm.filters import check_pair
        from pipeline.llm.plans import make_plan

        plan = make_plan("140BPMのAマイナーのインスト、ボーカルなし")
        self.assertEqual((plan["bpm"], plan["key"], plan["mode"]), (140, "A", "minor"))
        for request in ("キーはAm、BPM140のインスト", "ＢＰＭ１４０でキーをAにしたインスト", "DMで送るBPM=140のインスト"):
            self.assertEqual(check_pair(request, plan), [], request)
        for request in ("キーはCm、インスト", "キーはC#mでインスト", "キーをCにしたインスト"):
            self.assertIn("key-mismatch", check_pair(request, plan), request)
        for request in ("ＢＰＭ１２０のインスト", "BPM=120のインスト"):
            self.assertIn("bpm-mismatch", check_pair(request, plan), request)
        self.assertIn("mode-mismatch", check_pair("キーはAmのインスト", {**plan, "mode": "major"}))

    def test_chord_progressions_are_not_read_as_the_key(self):
        from pipeline.llm.filters import check_pair
        from pipeline.llm.plans import make_plan

        plan = make_plan("Cメジャーのインスト、ボーカルなし")
        for request in ("キーはCメジャー、コードはC、G、Am、Fでインスト", "C→G→Am→Fの進行のインスト"):
            self.assertEqual(check_pair(request, plan), [], request)

    def test_lyrics_written_in_kanji_are_accepted(self):
        from pipeline.llm.filters import _japanese_only, check_pair, mora_count
        from pipeline.llm.plans import make_plan

        plan = make_plan("ダークなドリフトフォンク")
        plan = {**plan, "lyrics": "闇を裂いて走れ\n影が笑う真夜中の街を抜ける\n闇を裂いて走れ\n日々を置いて"}
        reasons = check_pair("暗い夜の曲", plan)
        self.assertNotIn("style-lyric", reasons)
        self.assertNotIn("lyrics-not-japanese", reasons)
        self.assertTrue(_japanese_only("日々、人々"))
        self.assertEqual(mora_count("日々"), 2)

    def test_sharp_and_flat_spellings_are_read_as_keys(self):
        from pipeline.llm.plans import normalize_key_token

        for text in ("キーはF#", "キーはF♯", "キーはFシャープ", "F♯マイナー", "Ｆ＃マイナー", "キーはGフラット"):
            self.assertEqual(normalize_key_token(text), "F#", text)

    def test_parentheses_with_letters_are_not_a_life_span(self):
        from pipeline.pd_composers import death_year

        self.assertEqual(death_year("Frédéric Chopin (1810-1849)"), 1849)
        for name in ("Frédéric Chopin (편곡 2015)", "J.S. Bach (обр. Иванов 1999)", "J.S. Bach (編曲 2001)"):
            self.assertIsNone(death_year(name), name)

    def test_line_separators_inside_a_request_do_not_split_rows(self):
        from pipeline.llm.ingest import load_plans

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plans.jsonl"
            row = {"plan_id": "p", "plan": {"title": "a\u2028b\u0085c"}}
            path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
            self.assertEqual(load_plans(path), {"p": row["plan"]})


def _add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    member = tarfile.TarInfo(name)
    member.size = len(data)
    tar.addfile(member, io.BytesIO(data))


def _midi(notes: list[int], *, meter: tuple[int, int] = (4, 2), division: int = 480) -> bytes:
    """1 拍に 1 音。拍子は (分子, 分母の指数)。"""
    track = bytearray([0, 0xFF, 0x58, 4, meter[0], meter[1], 24, 8])
    for note in notes:
        # 480 tick は可変長で 0x83 0x60。
        track += bytes([0, 0x90, note, 80, 0x83, 0x60, note, 0])
    track += bytes([0, 0xFF, 0x2F, 0])
    header = b"MThd" + (6).to_bytes(4, "big") + bytes([0, 0, 0, 1]) + division.to_bytes(2, "big")
    return header + b"MTrk" + len(track).to_bytes(4, "big") + bytes(track)


if __name__ == "__main__":
    unittest.main()
