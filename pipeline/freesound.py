"""Freesound APIv2。鍵は環境変数 FREESOUND_API_KEY から読む。

原音の取得は OAuth2 が要る。API キーだけで取れるのはプレビュー。
生成 AI の設定が無い音、または学習を拒む設定の音は、商用の学習に入れない。
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://freesound.org/apiv2"
COMMERCIAL_GEN_AI = {"no-additional-preferences", "open-source-models"}
NONCOMMERCIAL_GEN_AI = {"noncommercial-open-source-models"}
REJECT_GEN_AI = {"no-gen-ai"}


def api_key() -> str | None:
    key = os.environ.get("FREESOUND_API_KEY", "").strip()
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
        return "noncommercial", "非商用のオープンソースモデルに限る設定"
    if preference in COMMERCIAL_GEN_AI:
        return "commercial", None
    return "unverified", f"知らない生成 AI の設定: {preference}"


def fetch_sound(sound_id: int, key: str) -> dict:
    query = urllib.parse.urlencode(
        {
            "fields": "id,name,license,gen_ai_preference,previews,duration,username",
            "token": key,
        }
    )
    url = f"{API}/sounds/{sound_id}/?{query}"
    request = urllib.request.Request(url, headers={"User-Agent": "PhonkGenerate-JP/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Freesound API {sound_id}: HTTP {error.code}") from error


def preview_url(sound: dict) -> str:
    previews = sound.get("previews") or {}
    url = previews.get("preview-hq-mp3")
    if not url:
        raise RuntimeError("HQ プレビューの URL が無い")
    return url


def download_preview(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "PhonkGenerate-JP/0.1"})
    with urllib.request.urlopen(request, timeout=120) as response:
        dest.write_bytes(response.read())
