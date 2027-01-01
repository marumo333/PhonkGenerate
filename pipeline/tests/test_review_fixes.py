"""レビューで直した点の検査。網には出ない。"""
from __future__ import annotations

import io
import json
import os
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

from pipeline.curriculum_data import commercial_pdmx_notes
from pipeline.download import download_stage1, zip_targets
from pipeline.eval_scores import MIN_PHRASES, assert_held_out, load_phrases
from pipeline.freesound import FreesoundClient, allowed_preview_url
from pipeline.fsio import atomic_path
from pipeline.llm.eval import intent_pass
from pipeline.llm.lora_train import EarlyStop, split_by_plan
from pipeline.llm.plans import normalize_key_token
from pipeline.llm.predict import build_prompt, parse_plan
from pipeline.paths import cost_ledger_path, progress_path, train_dir
from pipeline.pdmx import looks_jpop
from pipeline.phonemes import SILENCE_ID, label_frames, phoneme_id
from pipeline.production import load_progress, record_progress


class StateTest(unittest.TestCase):
    def test_dry_run_state_is_separate(self):
        root = Path("/data")
        self.assertNotEqual(train_dir(root, dry_run=True), train_dir(root, dry_run=False))
        self.assertNotEqual(progress_path(root, dry_run=True), progress_path(root, dry_run=False))
        self.assertEqual(cost_ledger_path(root), root / "production" / "ledger.json")
        with tempfile.TemporaryDirectory() as tmp:
            record_progress(progress_path(Path(tmp), dry_run=True), stage=1, steps_done=2)
            self.assertEqual(load_progress(progress_path(Path(tmp), dry_run=False)), {"stages": {}})

    def test_atomic_write_keeps_the_old_file_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "a.bin"
            dest.write_bytes(b"old")
            with self.assertRaises(RuntimeError):
                with atomic_path(dest) as part:
                    part.write_bytes(b"half")
                    raise RuntimeError("途中で切れた")
            self.assertEqual(dest.read_bytes(), b"old")
            self.assertEqual(os.listdir(tmp), ["a.bin"])


class PhonemeTest(unittest.TestCase):
    def test_gaps_become_silence_and_unknown_lyrics_fail(self):
        labels = [{"phoneme": "な", "note": 60, "start_sec": 0.5, "duration_sec": 0.5}]
        phones, pitches, durations = label_frames(labels, hop_sec=0.01)
        self.assertEqual(phones, [SILENCE_ID, phoneme_id("な")])
        self.assertEqual(pitches, [0, 60])
        self.assertEqual(durations, [50, 50])
        self.assertEqual(phoneme_id("- な"), phoneme_id("な"))
        self.assertNotEqual(phoneme_id("な"), phoneme_id("つ"))
        with self.assertRaises(ValueError):
            phoneme_id("abc")

    def test_eval_phrases_are_held_out_and_enough(self):
        phrases = load_phrases()
        self.assertGreaterEqual(len(phrases), MIN_PHRASES)
        self.assertEqual(len({row["text"] for row in phrases}), len(phrases))
        assert_held_out(phrases)


class DiffusionTest(unittest.TestCase):
    def test_sampler_recovers_a_known_clean_target(self):
        import torch

        from pipeline.diffusion import ShallowDiffusionAcoustic

        torch.manual_seed(0)
        model = ShallowDiffusionAcoustic().eval()
        target = torch.full((1, 8, 128), 0.5)
        alpha_bar = model.alpha_bar

        def perfect(noisy, condition, step):
            value = alpha_bar[step - 1].view(-1, 1, 1)
            return (noisy - value.sqrt() * target) / (1.0 - value).sqrt()

        ph = torch.tensor([[1, 2]])
        with torch.no_grad(), mock.patch.object(model, "denoise", side_effect=perfect):
            out = model.sample(ph, ph, torch.tensor([[4, 4]]), 8, steps=4)
        np.testing.assert_allclose(out.numpy(), target.numpy(), atol=1e-2)


class DownloadSafetyTest(unittest.TestCase):
    def test_zip_entry_outside_the_target_is_refused(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as zipped:
            zipped.writestr("ok.txt", "a")
            zipped.writestr("../escape.txt", "b")
        with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(buffer) as zipped:
            with self.assertRaises(ValueError):
                zip_targets(zipped, Path(tmp))

    def test_preview_host_is_limited_and_gets_no_key(self):
        self.assertTrue(allowed_preview_url("https://cdn.freesound.org/previews/a.mp3"))
        for url in ("http://cdn.freesound.org/a.mp3", "https://freesound.org.example/a.mp3", "file:///etc/passwd"):
            self.assertFalse(allowed_preview_url(url))
        seen = {}

        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_open(request, timeout):
            seen["auth"] = request.get_header("Authorization")
            return Response(b"ID3")

        client = FreesoundClient(min_interval_sec=0, sleeper=lambda _seconds: None)
        with mock.patch("pipeline.freesound._open_preview", side_effect=fake_open):
            self.assertEqual(client.get_preview("https://cdn.freesound.org/a.mp3"), b"ID3")
        self.assertIsNone(seen["auth"])
        with self.assertRaises(RuntimeError):
            client.get_preview("https://example.com/a.mp3")

    def test_noncommercial_sound_never_enters_the_commercial_root(self):
        sound = {
            "id": 884930,
            "username": "u",
            "license": "Creative Commons 0",
            "gen_ai_preference": "noncommercial-open-source-models",
            "previews": {"preview-hq-mp3": "https://cdn.freesound.org/a.mp3"},
        }

        def write(_source, dest):
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"x")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "commercial-volume"
            other = Path(tmp) / "noncommercial-volume"
            with (
                mock.patch.dict(os.environ, {"FREESOUND_API_KEY": "test-key-not-real"}),
                mock.patch("pipeline.download.FMA_TRACKS", []),
                mock.patch("pipeline.download.fetch_sound", return_value=sound),
                mock.patch("pipeline.freesound.FreesoundClient.search_cc0_page", return_value=([], None)),
                mock.patch("pipeline.download.download_preview", side_effect=write),
                mock.patch("pipeline.download.preview_to_wav", side_effect=write),
                mock.patch("pipeline.download.duration_seconds", return_value=1.0),
            ):
                manifest = download_stage1(root, other)
            other_items = json.loads((other / "manifest.json").read_text(encoding="utf-8"))["items"]
            self.assertTrue(list((other / "raw").glob("*.wav")))
            self.assertEqual(list((root / "commercial" / "raw").glob("*")), [])
            self.assertTrue(all(item["split"] == "noncommercial" for item in other_items))
        self.assertFalse(
            [item for item in manifest["items"] if item.get("split") == "noncommercial" and item.get("status") == "downloaded"]
        )


def _midi_bytes() -> bytes:
    track = bytes([0, 0x90, 60, 64, 0x83, 0x60, 0x80, 60, 64, 0, 0xFF, 0x2F, 0])
    return b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480) + b"MTrk" + struct.pack(">I", len(track)) + track


class PdmxSplitTest(unittest.TestCase):
    def test_only_commercial_rows_give_notes_and_jpop_is_excluded(self):
        self.assertTrue(looks_jpop({"song_name": "夜の歌"}))
        self.assertTrue(looks_jpop({"song_name": "Theme", "tags": "anime-piano"}))
        self.assertFalse(looks_jpop({"song_name": "Minuet", "composer_name": "Bach"}))
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "mid").mkdir()
            for name in ("ok", "jpop", "conflict"):
                (base / "mid" / f"{name}.mid").write_bytes(_midi_bytes())
            (base / "PDMX.csv").write_text(
                "path,mid,song_name,license_conflict\n"
                "a,./mid/ok.mid,Minuet,False\n"
                "b,./mid/jpop.mid,アニメの歌,False\n"
                "c,./mid/conflict.mid,Waltz,True\n",
                encoding="utf-8",
            )
            lines = commercial_pdmx_notes(base)
        self.assertEqual([json.loads(line)["path"] for line in lines], ["mid/ok.mid"])

    def test_missing_table_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                commercial_pdmx_notes(Path(tmp))


class LlmFixTest(unittest.TestCase):
    def test_key_is_read_only_when_it_is_named(self):
        self.assertIsNone(normalize_key_token("140BPM の Dark な曲"))
        self.assertIsNone(normalize_key_token("BGM がほしい"))
        self.assertEqual(normalize_key_token("キーはB♭"), "A#")
        self.assertEqual(normalize_key_token("F#マイナーで"), "F#")
        self.assertEqual(normalize_key_token("キー G"), "G")

    def test_split_keeps_one_plan_on_one_side(self):
        rows = [{"plan_id": f"p{i // 4}", "request": f"r{i}", "plan": {}} for i in range(80)]
        train, val = split_by_plan(rows)
        self.assertTrue(train and val)
        self.assertFalse({row["plan_id"] for row in train} & {row["plan_id"] for row in val})
        self.assertEqual(len(train) + len(val), 80)

    def test_early_stop_remembers_the_best(self):
        stop = EarlyStop(patience=2)
        self.assertEqual(stop.update(1.0), (True, False))
        self.assertEqual(stop.update(1.1), (False, False))
        self.assertEqual(stop.update(1.2), (False, True))
        self.assertEqual(stop.best, 1.0)

    def test_mood_and_unknown_expectations(self):
        self.assertTrue(intent_pass({"mode": "minor", "bpm": 90, "style": []}, {"mood": ["切ない"]}))
        self.assertFalse(intent_pass({"mode": "major", "bpm": 150, "style": []}, {"mood": ["切ない"]}))
        with self.assertRaises(ValueError):
            intent_pass({}, {"tempo": 1})
        with self.assertRaises(KeyError):
            intent_pass({}, {"mood": ["知らない"]})

    def test_prediction_text(self):
        self.assertEqual(parse_plan('はい {"bpm": 120} 余分 {'), {"bpm": 120})
        self.assertIsNone(parse_plan("JSON が無い"))
        prompt = build_prompt("依頼", [{"request": "例", "plan": {"bpm": 1}}])
        self.assertEqual(prompt, '例\n{"bpm": 1}\n依頼\n')


if __name__ == "__main__":
    unittest.main()
