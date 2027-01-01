"""取得物の台帳。URL、ライセンス、ハッシュを残す。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pipeline.fsio import atomic_write_json


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path) -> dict:
    if not path.exists():
        return {"items": []}
    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(path: Path, manifest: dict) -> None:
    atomic_write_json(path, manifest)


def recorded_sha256(manifest: dict, item_id: str) -> str | None:
    """前に取得したときのハッシュ。無ければ None。"""
    for item in manifest.get("items", []):
        if item.get("id") == item_id:
            return item.get("sha256")
    return None


def upsert(manifest: dict, item: dict) -> None:
    items = manifest.setdefault("items", [])
    for index, old in enumerate(items):
        if old.get("id") == item["id"]:
            items[index] = item
            return
    items.append(item)
