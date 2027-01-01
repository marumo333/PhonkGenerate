"""Freesound の取得。HTTP は差し替え、網には出ない。"""
from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
import urllib.error
import wave
from pathlib import Path
from unittest import mock

from pipeline.freesound import (
    FreesoundClient,
    api_key,
    download_original,
    preview_to_wav,
)


class _Response:
    def __init__(self, body: bytes, status: int = 200):
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://freesound.org/apiv2/", code, "error", hdrs=None, fp=io.BytesIO(b"{}"))


class FreesoundClientTest(unittest.TestCase):
    def setUp(self):
        self._old = os.environ.get("FREESOUND_API_KEY")
        os.environ["FREESOUND_API_KEY"] = "test-key-not-real"

    def tearDown(self):
        if self._old is None:
            os.environ.pop("FREESOUND_API_KEY", None)
        else:
            os.environ["FREESOUND_API_KEY"] = self._old

    def test_api_key_reads_only_the_environment(self):
        self.assertEqual(api_key(), "test-key-not-real")
        os.environ.pop("FREESOUND_API_KEY", None)
        self.assertIsNone(api_key())

    def test_search_uses_token_header_and_cc0_filter(self):
        seen = {}

        def fake_urlopen(request, timeout=60):
            seen["url"] = request.full_url
            seen["auth"] = request.get_header("Authorization")
            body = {
                "count": 1,
                "results": [
                    {
                        "id": 884930,
                        "username": "uesdmy",
                        "license": "http://creativecommons.org/publicdomain/zero/1.0/",
                        "gen_ai_preference": "no-additional-preferences",
                        "previews": {"preview-hq-mp3": "https://cdn.example/preview.mp3"},
                    }
                ],
            }
            return _Response(json.dumps(body).encode("utf-8"))

        client = FreesoundClient(min_interval_sec=0, sleeper=lambda _seconds: None)
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            results = client.search_cc0("phonk loop")
        self.assertEqual(seen["auth"], "Token test-key-not-real")
        self.assertNotIn("token=", seen["url"])
        self.assertNotIn("test-key-not-real", seen["url"])
        self.assertIn("license", seen["url"])
        self.assertIn("Creative", seen["url"])
        self.assertEqual(results[0]["id"], 884930)

    def test_error_does_not_include_the_key(self):
        client = FreesoundClient(min_interval_sec=0, sleeper=lambda _seconds: None, retries=1)
        with mock.patch("urllib.request.urlopen", side_effect=_http_error(401)):
            with self.assertRaises(RuntimeError) as caught:
                client.search_cc0("phonk loop")
        self.assertNotIn("test-key-not-real", str(caught.exception))

    def test_retries_after_429(self):
        calls = {"n": 0}

        def fake_urlopen(request, timeout=60):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _http_error(429)
            return _Response(json.dumps({"count": 0, "results": []}).encode("utf-8"))

        client = FreesoundClient(min_interval_sec=0, sleeper=lambda _seconds: None, retries=3)
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.assertEqual(client.search_cc0("phonk loop"), [])
        self.assertEqual(calls["n"], 2)

    def test_rate_limit_waits_between_requests(self):
        sleeps: list[float] = []
        clock = {"now": 0.0}

        def sleeper(seconds: float) -> None:
            sleeps.append(seconds)
            clock["now"] += seconds

        def fake_urlopen(request, timeout=60):
            return _Response(json.dumps({"count": 0, "results": []}).encode("utf-8"))

        client = FreesoundClient(
            min_interval_sec=1.0,
            sleeper=sleeper,
            clock=lambda: clock["now"],
        )
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            client.search_cc0("phonk loop")
            client.search_cc0("phonk loop")
        self.assertEqual(sleeps, [1.0])

    def test_original_download_stays_behind_the_flag(self):
        with self.assertRaises(RuntimeError) as caught:
            download_original(884930, enabled=False)
        self.assertIn("OAuth2", str(caught.exception))
        with self.assertRaises(RuntimeError) as later:
            download_original(884930, enabled=True)
        self.assertIn("まだ", str(later.exception))

    def test_preview_decodes_to_44100_wav(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "tone.wav"
            with wave.open(str(source), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(22050)
                handle.writeframes(b"\x00\x00" * 2205)
            mp3 = root / "preview.mp3"
            import subprocess

            subprocess.check_call(
                ["ffmpeg", "-v", "error", "-y", "-i", str(source), str(mp3)],
            )
            dest = root / "out.wav"
            preview_to_wav(mp3, dest)
            with wave.open(str(dest), "rb") as handle:
                self.assertEqual(handle.getframerate(), 44100)
                self.assertGreater(handle.getnframes(), 0)


class FreesoundDownloadTest(unittest.TestCase):
    def setUp(self):
        self._old = os.environ.get("FREESOUND_API_KEY")
        os.environ["FREESOUND_API_KEY"] = "test-key-not-real"

    def tearDown(self):
        if self._old is None:
            os.environ.pop("FREESOUND_API_KEY", None)
        else:
            os.environ["FREESOUND_API_KEY"] = self._old

    def test_manifest_records_user_license_and_preference(self):
        from pipeline.download import download_stage1

        sound = {
            "id": 884930,
            "username": "uesdmy",
            "license": "Creative Commons 0",
            "gen_ai_preference": "no-additional-preferences",
            "previews": {"preview-hq-mp3": "https://cdn.example/884930.mp3"},
        }
        skipped = {
            "id": 684852,
            "username": "h3rb4",
            "license": "Creative Commons 0",
            "gen_ai_preference": "no-gen-ai",
            "previews": {"preview-hq-mp3": "https://cdn.example/684852.mp3"},
        }

        def fake_fetch(sound_id, key=None):
            return sound if sound_id == 884930 else skipped

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                mock.patch("pipeline.download.fetch", return_value="abc"),
                mock.patch("pipeline.download.duration_seconds", return_value=1.0),
                mock.patch("pipeline.download.fetch_sound", side_effect=fake_fetch),
                mock.patch("pipeline.freesound.FreesoundClient.search_cc0_page", return_value=([], None)),
                mock.patch("pipeline.download.download_preview"),
                mock.patch("pipeline.download.preview_to_wav") as convert,
            ):
                def write_wav(src, dest):
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(b"RIFF")

                convert.side_effect = write_wav
                # download_preview は mp3 を書き、preview_to_wav は wav を書く。
                def write_mp3(url, dest):
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(b"ID3")

                with mock.patch("pipeline.download.download_preview", side_effect=write_mp3):
                    manifest = download_stage1(root)

        items = {item["id"]: item for item in manifest["items"]}
        kept = items["freesound-884930"]
        self.assertEqual(kept["username"], "uesdmy")
        self.assertEqual(kept["license"], "CC0-1.0")
        self.assertEqual(kept["gen_ai_preference"], "no-additional-preferences")
        self.assertEqual(kept["status"], "downloaded")
        self.assertTrue(str(kept["path"]).endswith(".wav"))
        blocked = items["freesound-684852"]
        self.assertEqual(blocked["status"], "blocked")
        self.assertEqual(blocked["username"], "h3rb4")
        self.assertEqual(blocked["gen_ai_preference"], "no-gen-ai")
