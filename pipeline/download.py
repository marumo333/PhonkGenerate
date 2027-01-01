"""冪等な取得。同じハッシュのファイルがあれば取り直さない。"""
from __future__ import annotations

import subprocess
import urllib.request
from pathlib import Path

from pipeline.freesound import (
    api_key,
    decide_gen_ai,
    download_preview,
    fetch_sound,
    license_id,
    preview_to_wav,
    preview_url,
)
from pipeline.manifest import load_manifest, save_manifest, sha256_file, upsert
from pipeline.rights import COMMERCIAL, NONCOMMERCIAL, assign_split
from pipeline.sources import BLOCKED_SOURCES, FMA_TRACKS, FREESOUND_SOUNDS, LEM_META, PDMX_ARCHIVE, TSUKUYOMI_ZIP


def fetch(url: str, dest: Path, expected_sha256: str | None = None) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        digest = sha256_file(dest)
        if expected_sha256 and digest != expected_sha256:
            raise ValueError(f"ハッシュが違う: {dest}")
        return digest
    request = urllib.request.Request(url, headers={"User-Agent": "PhonkGenerate-JP/0.1"})
    with urllib.request.urlopen(request, timeout=120) as response:
        dest.write_bytes(response.read())
    digest = sha256_file(dest)
    if expected_sha256 and digest != expected_sha256:
        dest.unlink()
        raise ValueError(f"取得したファイルのハッシュが違う: {url}")
    return digest


def duration_seconds(path: Path) -> float | None:
    """長さを秒で返す。ffprobe が無ければ None。"""
    try:
        raw = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nw=1:nk=1",
                str(path),
            ],
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    try:
        return float(raw.strip())
    except ValueError:
        return None


def download_stage1(root: Path) -> dict:
    """段階 1 で自動取得できる CC0 を commercial 側へ置く。取れないものは理由を残す。"""
    manifest_path = root / "manifest.json"
    manifest = load_manifest(manifest_path)
    raw = root / "commercial" / "raw"
    for track in FMA_TRACKS:
        dest = raw / f"{track['id']}.mp3"
        digest = fetch(track["url"], dest)
        upsert(
            manifest,
            {
                "id": track["id"],
                "source_url": track["url"],
                "page": track["page"],
                "license": track["license"],
                "sha256": digest,
                "path": str(dest.relative_to(root)),
                "split": assign_split(license_id=track["license"]),
                "stage": 1,
                "status": "downloaded",
                "duration_sec": duration_seconds(dest),
            },
        )
    _download_freesound(root, manifest)
    for blocked in BLOCKED_SOURCES:
        upsert(
            manifest,
            {
                "id": blocked["id"],
                "source_url": blocked["url"],
                "license": blocked["license"],
                "sha256": None,
                "split": assign_split(license_id=blocked["license"]),
                "stage": 1,
                "status": "blocked",
                "reason": blocked["reason"],
            },
        )
    save_manifest(manifest_path, manifest)
    return manifest


def _download_freesound(root: Path, manifest: dict) -> None:
    """鍵があるときだけ、CC0 かつ生成 AI の設定が許す音を取る。原音は OAuth2 が要るのでプレビューを取る。"""
    key = api_key()
    raw = root / "commercial" / "raw"
    noncommercial_raw = root / "noncommercial" / "raw"
    for sound in FREESOUND_SOUNDS:
        base = {
            "id": sound["id"],
            "source_url": sound["url"],
            "license": sound["license"],
            "username": None,
            "gen_ai_preference": None,
            "stage": 1,
        }
        if key is None:
            upsert(
                manifest,
                {
                    **base,
                    "sha256": None,
                    "split": assign_split(license_id=sound["license"]),
                    "status": "blocked",
                    "reason": "FREESOUND_API_KEY が無い。利用者が鍵を置く必要がある。生成 AI の設定も鍵が無いと読めない。",
                },
            )
            continue
        meta = fetch_sound(int(sound["sound_id"]), key)
        mapped = license_id(str(meta.get("license", "")))
        preference = meta.get("gen_ai_preference")
        username = meta.get("username")
        decision, reason = decide_gen_ai(preference if isinstance(preference, str) else None)
        recorded = {
            **base,
            "username": username,
            "gen_ai_preference": preference,
            "license": mapped or str(meta.get("license")),
        }
        if mapped != "CC0-1.0" or decision in {"reject", "unverified"}:
            upsert(
                manifest,
                {
                    **recorded,
                    "sha256": None,
                    "split": NONCOMMERCIAL,
                    "status": "blocked",
                    "reason": reason or "CC0 ではない",
                },
            )
            continue
        split = COMMERCIAL if decision == "commercial" else NONCOMMERCIAL
        dest_dir = raw if split == COMMERCIAL else noncommercial_raw
        preview = dest_dir / f"{sound['id']}.mp3"
        dest = dest_dir / f"{sound['id']}.wav"
        if not dest.exists():
            if not preview.exists():
                download_preview(preview_url(meta), preview)
            preview_to_wav(preview, dest)
        upsert(
            manifest,
            {
                **recorded,
                "license": "CC0-1.0",
                "sha256": sha256_file(dest),
                "path": str(dest.relative_to(root)),
                "split": split,
                "status": "downloaded",
                "quality": "preview-hq-mp3",
                "sample_rate": 44100,
                "duration_sec": duration_seconds(dest),
                "note": "原音の WAV は OAuth2 が要る。API キーで取れる HQ プレビューを 44.1 kHz の WAV にした。",
            },
        )


def download_lem_metadata(root: Path) -> dict:
    """Lem の権利文書だけ取る。音声の全取得は容量が大きいので、ここではしない。"""
    manifest_path = root / "manifest.json"
    manifest = load_manifest(manifest_path)
    for meta in LEM_META:
        dest = root / "commercial" / "lem" / Path(meta["url"]).name
        digest = fetch(meta["url"], dest)
        upsert(
            manifest,
            {
                "id": meta["id"],
                "source_url": meta["url"],
                "license": meta["license"],
                "sha256": digest,
                "path": str(dest.relative_to(root)),
                "split": assign_split(license_id=meta["license"]),
                "stage": 3,
                "status": "downloaded",
            },
        )
    save_manifest(manifest_path, manifest)
    return manifest


def download_pdmx_archive(root: Path) -> dict:
    """PDMX のミラー書庫を取る。約 1.6GB。展開と振り分けは preprocess 側。"""
    manifest_path = root / "manifest.json"
    manifest = load_manifest(manifest_path)
    dest = root / "archives" / "PDMX.tar.gz"
    digest = fetch(PDMX_ARCHIVE["url"], dest, PDMX_ARCHIVE["sha256"])
    upsert(
        manifest,
        {
            "id": PDMX_ARCHIVE["id"],
            "source_url": PDMX_ARCHIVE["url"],
            "license": PDMX_ARCHIVE["license"],
            "sha256": digest,
            "path": str(dest.relative_to(root)),
            "split": "archive",
            "stage": 2,
            "status": "downloaded",
            "note": PDMX_ARCHIVE["note"],
        },
    )
    save_manifest(manifest_path, manifest)
    return manifest


def download_tsukuyomi(root: Path) -> dict:
    """公式 zip を実行時に取り、展開する。再配布が許されていないので git には入れない。"""
    import zipfile

    manifest_path = root / "manifest.json"
    manifest = load_manifest(manifest_path)
    archive = root / "archives" / "tyc-utau.zip"
    digest = fetch(TSUKUYOMI_ZIP["url"], archive, TSUKUYOMI_ZIP["sha256"])
    dest = root / "commercial" / "tsukuyomi"
    marker = dest / ".extracted"
    if not marker.exists():
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zipped:
            for info in zipped.infolist():
                name = info.filename
                try:
                    name = name.encode("cp437").decode("cp932")
                except UnicodeError:
                    pass
                target = dest / name
                if name.endswith("/"):
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zipped.read(info))
        marker.write_text(digest + "\n", encoding="utf-8")
    upsert(
        manifest,
        {
            "id": TSUKUYOMI_ZIP["id"],
            "source_url": TSUKUYOMI_ZIP["url"],
            "page": TSUKUYOMI_ZIP["page"],
            "terms": TSUKUYOMI_ZIP["terms"],
            "license": TSUKUYOMI_ZIP["license"],
            "sha256": digest,
            "path": str(dest.relative_to(root)),
            "split": assign_split(license_id=TSUKUYOMI_ZIP["license"]),
            "stage": 4,
            "status": "downloaded",
            "redistribution": TSUKUYOMI_ZIP["redistribution"],
            "note": TSUKUYOMI_ZIP["note"],
        },
    )
    save_manifest(manifest_path, manifest)
    return manifest


def tsukuyomi_voicebank(root: Path) -> Path:
    base = root / "commercial" / "tsukuyomi"
    matches = [path for path in base.iterdir() if path.is_dir() and (path / "prefix.map").exists()]
    if len(matches) != 1:
        raise FileNotFoundError("つくよみちゃんの音源フォルダが 1 つに定まらない")
    return matches[0]
