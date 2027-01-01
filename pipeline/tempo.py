"""参照テンポ。名前とタグの BPM を、長さが 4/4 の整数小節かで確かめる。

解析値の ac_tempo は、名前かタグの BPM があるときだけ突き合わせに使う。
許容は実装の値であり、合格線ではない。プレビューの長さのずれを見る。
"""
from __future__ import annotations

import re

# 小節の長さに対する許容。4% または 80 ms の大きい方。
BAR_TOLERANCE_RATIO = 0.04
BAR_TOLERANCE_SEC = 0.08
# 名前かタグの BPM と ac_tempo がこれ以上離れたら、一致とみなさない。
AC_TEMPO_TOLERANCE = 1.0
BPM_MIN = 60.0
BPM_MAX = 200.0

_BPM_MARK = re.compile(r"(?<!\d)(\d{2,3}(?:\.\d+)?)\s*bpm\b", re.IGNORECASE)
_TAG_NUMBER = re.compile(r"^(\d{2,3}(?:\.\d+)?)$")


def parse_bpm_candidates(name: str, tags: list[str] | None) -> set[float]:
    found: set[float] = set()
    for match in _BPM_MARK.finditer(name or ""):
        found.add(float(match.group(1)))
    for tag in tags or []:
        text = str(tag).strip()
        marked = _BPM_MARK.search(text)
        if marked:
            found.add(float(marked.group(1)))
            continue
        bare = _TAG_NUMBER.match(text)
        if bare:
            value = float(bare.group(1))
            if BPM_MIN <= value <= BPM_MAX:
                found.add(value)
    return {value for value in found if BPM_MIN <= value <= BPM_MAX}


def bar_seconds(bpm: float) -> float:
    return 4.0 * 60.0 / bpm


def duration_matches_bars(duration_sec: float, bpm: float) -> bool:
    if duration_sec <= 0 or bpm <= 0:
        return False
    bar = bar_seconds(bpm)
    bars = duration_sec / bar
    nearest = round(bars)
    if nearest < 1:
        return False
    error = abs(duration_sec - nearest * bar)
    return error <= max(BAR_TOLERANCE_SEC, BAR_TOLERANCE_RATIO * bar)


def beat_grid(bpm: float, duration_sec: float) -> list[float]:
    step = 60.0 / bpm
    beats = []
    time = 0.0
    while time < duration_sec - 1e-6:
        beats.append(round(time, 6))
        time += step
    return beats


def read_ac_tempo(sound: dict) -> float | None:
    if sound.get("ac_tempo") is not None:
        return float(sound["ac_tempo"])
    nested = sound.get("ac_analysis") or {}
    if isinstance(nested, dict) and nested.get("ac_tempo") is not None:
        return float(nested["ac_tempo"])
    return None


def accept_tempo_label(
    *,
    name: str,
    tags: list[str] | None,
    duration_sec: float | None,
    ac_tempo: float | None,
) -> dict | None:
    """一致したラベルだけ返す。合わなければ None。"""
    if duration_sec is None:
        return None
    candidates = parse_bpm_candidates(name, tags)
    if len(candidates) != 1:
        return None
    bpm = next(iter(candidates))
    if ac_tempo is not None and abs(float(ac_tempo) - bpm) > AC_TEMPO_TOLERANCE:
        return None
    if not duration_matches_bars(float(duration_sec), bpm):
        return None
    return {
        "ref_bpm": bpm,
        "ref_beats": beat_grid(bpm, float(duration_sec)),
        "ref_source": "name-or-tag",
        "rhythm_judge": True,
    }
