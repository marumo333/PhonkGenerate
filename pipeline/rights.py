"""商用と非商用の振り分け。非商用の項目は商用側へ入れない。"""
from __future__ import annotations

COMMERCIAL = "commercial"
NONCOMMERCIAL = "noncommercial"

# 商用の学習に入れてよいライセンス。表示だけで原曲の権利が晴れたとはみなさない。
COMMERCIAL_LICENSES = {
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-3.0",
    "CC-BY-SA-4.0",
    "MIT",
    "self-made",
    "tsukuyomi-utau-terms",
}


def assign_split(
    *,
    license_id: str,
    license_conflict: bool = False,
    jpop_candidate: bool = False,
    verified_original: bool = False,
    commercial_ok: bool = True,
) -> str:
    """1 件の行き先。迷ったら非商用へ倒す。"""
    if not commercial_ok:
        return NONCOMMERCIAL
    if license_conflict:
        return NONCOMMERCIAL
    if jpop_candidate and not verified_original:
        return NONCOMMERCIAL
    if license_id not in COMMERCIAL_LICENSES:
        return NONCOMMERCIAL
    return COMMERCIAL


def assert_commercial_clean(items: list[dict]) -> None:
    """商用の一覧に、非商用の項目が混ざっていないこと。"""
    bad = [item.get("id", "?") for item in items if item.get("split") != COMMERCIAL]
    if bad:
        raise ValueError("商用側に非商用の項目がある: " + ", ".join(bad))
