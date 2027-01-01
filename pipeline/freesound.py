"""Freesound APIv2。鍵は環境変数 FREESOUND_API_KEY からだけ読む。

認証は Authorization: Token。鍵を URL、ログ、例外文に出さない。
原音の取得は OAuth2 が要る。いまはフラグの奥に置き、プレビューだけ取る。
生成 AI の設定が無い音、または学習を拒む設定の音は、商用の学習に入れない。
"""
from __future__ import annotations

import http.client
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from pipeline.fsio import atomic_path, atomic_write_bytes

API = "https://freesound.org/apiv2"
# 公開するモデルは独自の利用条件で、オープンソースではない。
# オープンソースのモデルに限る設定の音は、商用の学習に入れない（2027-01-01 の利用者の決定）。
COMMERCIAL_GEN_AI = {"no-additional-preferences"}
NONCOMMERCIAL_GEN_AI = {"open-source-models", "noncommercial-open-source-models"}
REJECT_GEN_AI = {"no-gen-ai"}
RETRY_STATUS = {429, 500, 502, 503, 504}
FIELDS = "id,name,tags,license,gen_ai_preference,previews,duration,username,ac_tempo,bpm"
FIELDS_WITHOUT_AC_TEMPO = "id,name,tags,license,gen_ai_preference,previews,duration,username,bpm"
CC0_FILTER = 'license:"Creative Commons 0"'
LOOP_FILTER = 'license:"Creative Commons 0" duration:[1 TO 32]'
# 現行の解析文書は bpm を載せる。ac_tempo は取れたときだけ使う。


KEY_SHAPE = re.compile(r"[A-Za-z0-9_-]+")


def api_key() -> str | None:
    key = os.environ.get("FREESOUND_API_KEY", "").strip()
    # 改行などが混ざると、標準ライブラリの例外文に鍵が出る。値は出さずに止める。
    if key and not KEY_SHAPE.fullmatch(key):
        raise RuntimeError("FREESOUND_API_KEY の形が正しくない")
    return key or None


def license_id(label: str) -> str | None:
    text = label.strip().lower()
    if "zero" in text or text in {"creative commons 0", "cc0", "cc0-1.0"}:
        return "CC0-1.0"
    return None


def decide_gen_ai(preference: str | None) -> tuple[str, str | None]:
    """戻り値は (扱い, 理由)。扱いは commercial / noncommercial / reject / unverified。"""
    if not preference:
        return "unverified", "生成 AI の設定が応答に無い"
    if preference in REJECT_GEN_AI:
        return "reject", "投稿者が生成 AI の学習を拒んでいる"
    if preference in NONCOMMERCIAL_GEN_AI:
        return "noncommercial", "オープンソースのモデルに限る設定"
    if preference in COMMERCIAL_GEN_AI:
        return "commercial", None
    return "unverified", f"知らない生成 AI の設定: {preference}"


def allowed_preview_url(url: str) -> bool:
    """プレビューは https の freesound.org とそのサブドメインだけから取る。"""
    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname or ""
    return parsed.scheme == "https" and (host == "freesound.org" or host.endswith(".freesound.org"))


class _PreviewRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not allowed_preview_url(newurl):
            raise RuntimeError("Freesound のプレビューが、許可していない先へ転送された")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open_preview(request, timeout):
    return urllib.request.build_opener(_PreviewRedirects).open(request, timeout=timeout)


class FreesoundItemError(RuntimeError):
    """1 件だけが取れない。ほかの音は続けて取る。"""


class FreesoundClient:
    """Token 認証。1 分 60 回の制限に合わせ、失敗はやり直す。"""

    def __init__(
        self,
        *,
        min_interval_sec: float = 1.0,
        retries: int = 4,
        sleeper=time.sleep,
        clock=time.monotonic,
    ):
        self.min_interval_sec = min_interval_sec
        self.retries = retries
        self.sleeper = sleeper
        self.clock = clock
        self._last = None

    def _headers(self) -> dict[str, str]:
        key = api_key()
        if key is None:
            raise RuntimeError("FREESOUND_API_KEY が無い")
        return {"Authorization": f"Token {key}", "User-Agent": "PhonkGenerate-JP/0.1"}

    def _wait(self) -> None:
        now = self.clock()
        if self._last is not None:
            gap = self.min_interval_sec - (now - self._last)
            if gap > 0:
                self.sleeper(gap)
                now = self.clock()
        self._last = now

    def get_preview(self, url: str, *, timeout: int = 120) -> bytes:
        """プレビューの取得。鍵は送らない。"""
        if not allowed_preview_url(url):
            raise RuntimeError("Freesound のプレビューの URL が、許可していない先を指している")
        return self.get_bytes(url, timeout=timeout, authorize=False)

    def get_bytes(self, url: str, *, timeout: int = 60, authorize: bool = True) -> bytes:
        last_code = None
        for attempt in range(self.retries):
            self._wait()
            request = urllib.request.Request(url, headers={"User-Agent": "PhonkGenerate-JP/0.1"})
            if authorize:
                # 転送先には鍵を引き継がない。
                request.add_unredirected_header("Authorization", self._headers()["Authorization"])
            opener = urllib.request.urlopen if authorize else _open_preview
            try:
                with opener(request, timeout=timeout) as response:
                    return response.read()
            except urllib.error.HTTPError as error:
                last_code = error.code
                if error.code in RETRY_STATUS and attempt + 1 < self.retries:
                    self.sleeper(min(8.0, 2.0**attempt))
                    continue
                # 消えた音は、その 1 件だけを飛ばす。鍵や回数の誤りは全体を止める。
                kind = FreesoundItemError if error.code in {404, 410} else RuntimeError
                raise kind(f"Freesound API: HTTP {error.code}") from None
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError):
                if attempt + 1 < self.retries:
                    self.sleeper(min(8.0, 2.0**attempt))
                    continue
                raise RuntimeError("Freesound API: 接続できない") from None
        raise RuntimeError(f"Freesound API: HTTP {last_code}")

    def get_json(self, url: str) -> dict:
        return json.loads(self.get_bytes(url).decode("utf-8"))

    def search_cc0(self, query: str, *, page_size: int = 15, page: int = 1, loop_filter: bool = False) -> list[dict]:
        sounds, _next = self.search_cc0_page(query, page_size=page_size, page=page, loop_filter=loop_filter)
        return sounds

    def search_cc0_page(
        self,
        query: str,
        *,
        page_size: int = 15,
        page: int = 1,
        loop_filter: bool = False,
    ) -> tuple[list[dict], str | None]:
        fields = FIELDS
        try:
            payload = self._search_payload(query, fields=fields, page_size=page_size, page=page, loop_filter=loop_filter)
        except RuntimeError as error:
            if "HTTP 400" not in str(error):
                raise
            payload = self._search_payload(
                query,
                fields=FIELDS_WITHOUT_AC_TEMPO,
                page_size=page_size,
                page=page,
                loop_filter=loop_filter,
            )
        results = payload.get("results") or []
        kept = []
        for sound in results:
            if license_id(str(sound.get("license", ""))) != "CC0-1.0":
                continue
            kept.append(sound)
        nxt = payload.get("next")
        return kept, nxt if isinstance(nxt, str) else None

    def _search_payload(self, query: str, *, fields: str, page_size: int, page: int, loop_filter: bool) -> dict:
        params = urllib.parse.urlencode(
            {
                "query": query,
                "filter": LOOP_FILTER if loop_filter else CC0_FILTER,
                "fields": fields,
                "page_size": page_size,
                "page": page,
            }
        )
        return self.get_json(f"{API}/search/?{params}")

    def fetch_sound(self, sound_id: int) -> dict:
        params = urllib.parse.urlencode({"fields": FIELDS})
        try:
            return self.get_json(f"{API}/sounds/{sound_id}/?{params}")
        except RuntimeError as error:
            if "HTTP 400" not in str(error):
                raise
            fallback = urllib.parse.urlencode({"fields": FIELDS_WITHOUT_AC_TEMPO})
            return self.get_json(f"{API}/sounds/{sound_id}/?{fallback}")


_CLIENT = FreesoundClient()


def fetch_sound(sound_id: int, key: str | None = None) -> dict:
    if key is not None and api_key() is None:
        raise RuntimeError("FREESOUND_API_KEY が無い")
    return _CLIENT.fetch_sound(sound_id)


def preview_url(sound: dict) -> str:
    previews = sound.get("previews") or {}
    url = previews.get("preview-hq-mp3")
    if not url:
        raise FreesoundItemError("HQ プレビューの URL が無い")
    return url


def download_preview(url: str, dest: Path) -> None:
    atomic_write_bytes(dest, _CLIENT.get_preview(url))


def preview_to_wav(src: Path, dest: Path, sample_rate: int = 44100) -> None:
    with atomic_path(dest) as part:
        subprocess.check_call(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                # プレビューは MP3 だけ。中身から別の形式と解釈させない。
                "-f",
                "mp3",
                "-i",
                str(src),
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                str(part),
            ]
        )


def download_original(sound_id: int, enabled: bool = False) -> None:
    """原音は OAuth2。コールバック URL が未登録なので、フラグを立ててもまだ取らない。"""
    if not enabled:
        raise RuntimeError("原音の取得は OAuth2 が要る。フラグが立っていない")
    raise RuntimeError(f"原音 {sound_id} の OAuth2 取得はまだ入れていない")
