"""PDMX の振り分け。矛盾なしを重複除去し、J-POP 候補は非商用へ送る。"""
from __future__ import annotations

import csv
from pathlib import Path

from pipeline.rights import COMMERCIAL, NONCOMMERCIAL, assign_split


def _truthy(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes"}


def split_rows(csv_path: Path, jpop_ids: set[str] | None = None) -> dict[str, list[dict]]:
    """CSV を commercial / noncommercial に分ける。

    jpop_ids は調査で J-POP 候補とした path または曲名。個別のオリジナル確認が無い候補は非商用。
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
            conflict = _truthy(row.get("license_conflict", ""))
            # subset:no_license_conflict が False なら矛盾ありとみなす。
            if "subset:no_license_conflict" in row and not _truthy(row.get("subset:no_license_conflict", "")):
                conflict = True
            title = (row.get("song_name") or row.get("title") or key).strip()
            jpop = key in jpop_ids or title in jpop_ids
            license_id = "CC0-1.0" if not conflict else "unknown"
            split = assign_split(
                license_id=license_id,
                license_conflict=conflict,
                jpop_candidate=jpop,
                verified_original=False,
            )
            out[split].append({"id": key, "title": title, "split": split, "license_conflict": conflict})
    return out
