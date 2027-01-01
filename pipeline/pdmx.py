"""PDMX の振り分け。矛盾なしを重複除去し、J-POP 候補は非商用へ送る。"""
from __future__ import annotations

import csv
import re
from pathlib import Path

from pipeline.rights import COMMERCIAL, NONCOMMERCIAL, assign_split

# 候補の一覧は持たないので、迷う曲は J-POP 候補とみなして非商用へ倒す。
JAPANESE_CHARS = re.compile("[\u3040-\u30ff\u3400-\u9fff\uff66-\uff9f]")
JPOP_WORDS = (
    "anime",
    "vocaloid",
    "j-pop",
    "jpop",
    "j-rock",
    "jrock",
    "japan",
    "idol",
    "city pop",
    "citypop",
    "enka",
    "touhou",
    "ghibli",
    "miku",
)
TEXT_COLUMNS = ("title", "song_name", "subtitle", "composer_name", "artist_name", "publisher", "genres", "tags")


def _truthy(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes"}


def looks_jpop(row: dict) -> bool:
    text = " ".join(str(row.get(column) or "") for column in TEXT_COLUMNS).lower()
    return bool(JAPANESE_CHARS.search(text)) or any(word in text for word in JPOP_WORDS)


def split_rows(csv_path: Path, jpop_ids: set[str] | None = None) -> dict[str, list[dict]]:
    """CSV を commercial / noncommercial に分ける。

    jpop_ids は調査で J-POP 候補とした path または曲名。個別のオリジナル確認が無い候補は非商用。
    mid は CSV から見た MIDI の相対パス。
    """
    jpop_ids = jpop_ids or set()
    seen: set[str] = set()
    out = {COMMERCIAL: [], NONCOMMERCIAL: []}
    with csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            key = (row.get("path") or row.get("metadata") or "").strip()
            if not key or key in seen:
                continue
            seen.add(key)
            conflict = _truthy(row.get("license_conflict") or "")
            # subset:no_license_conflict が False なら矛盾ありとみなす。
            if "subset:no_license_conflict" in row and not _truthy(row.get("subset:no_license_conflict") or ""):
                conflict = True
            title = (row.get("song_name") or row.get("title") or key).strip()
            jpop = key in jpop_ids or title in jpop_ids or looks_jpop(row)
            license_id = "CC0-1.0" if not conflict else "unknown"
            split = assign_split(
                license_id=license_id,
                license_conflict=conflict,
                jpop_candidate=jpop,
                verified_original=False,
            )
            out[split].append(
                {
                    "id": key,
                    "mid": (row.get("mid") or "").strip(),
                    "title": title,
                    "split": split,
                    "license_conflict": conflict,
                }
            )
    return out
