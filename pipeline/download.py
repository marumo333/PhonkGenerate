"""冪等な取得。同じハッシュのファイルがあれば取り直さない。"""
from __future__ import annotations

import urllib.request
from pathlib import Path

from pipeline.manifest import load_manifest, save_manifest, sha256_file, upsert
from pipeline.rights import assign_split
from pipeline.sources import BLOCKED_SOURCES, FMA_TRACKS, LEM_META, PDMX_ARCHIVE


def fetch(url: str, dest: Path, expected_sha256: str | None = None) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        digest = sha256_file(dest)
        if expected_sha256 and digest != expected_sha256:
            raise ValueError(f"ハッシュが違う: {dest}")
        return digest
    request = urllib.request.Request(url, headers={"User-Agent": "PhonkGenerate/0.1"})
    with urllib.request.urlopen(request, timeout=120) as response:
        dest.write_bytes(response.read())
    digest = sha256_file(dest)
    if expected_sha256 and digest != expected_sha256:
        dest.unlink()
        raise ValueError(f"取得したファイルのハッシュが違う: {url}")
    return digest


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
            },
        )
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
