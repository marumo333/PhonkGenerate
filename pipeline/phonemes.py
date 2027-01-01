"""仮名の歌詞を音素の番号にする。学習と評価で同じ表を使う。

番号 0 は詰め物、199 は無音。仮名は 1 モーラに 1 つの番号を割り当て、衝突させない。
"""
from __future__ import annotations

import numpy as np

SILENCE_ID = 199
VOCAB_SIZE = 200
SMALL_KANA = "ゃゅょぁぃぅぇぉゎ"
_SINGLES = [chr(code) for code in range(0x3041, 0x3097)]
_YOON = [head + small for head in "きしちにひみりぎじぢびぴ" for small in "ゃゅょ"]
_FOREIGN = [
    "ふぁ", "ふぃ", "ふぇ", "ふぉ", "てぃ", "でぃ", "とぅ", "どぅ", "うぃ", "うぇ", "うぉ",
    "しぇ", "じぇ", "ちぇ", "つぁ", "つぃ", "つぇ", "つぉ", "いぇ", "ゔぁ", "ゔぃ", "ゔぇ", "ゔぉ",
    "てゅ", "でゅ", "ふゅ",
]
_TABLE = {name: index + 1 for index, name in enumerate(_SINGLES + ["ー"] + _YOON + _FOREIGN)}
assert max(_TABLE.values()) < SILENCE_ID


def all_morae() -> list[str]:
    return list(_TABLE)


def to_hiragana(text: str) -> str:
    return "".join(chr(ord(char) - 0x60) if 0x30A1 <= ord(char) <= 0x30F6 else char for char in text)


def split_morae(reading: str) -> list[str]:
    """小さい仮名は前の仮名と合わせて 1 モーラにする。空白は読まない。"""
    morae: list[str] = []
    for char in to_hiragana(reading):
        if char.isspace():
            continue
        if char in SMALL_KANA and morae:
            morae[-1] += char
        else:
            morae.append(char)
    return morae


def phoneme_id(lyric: str) -> int:
    """UTAU の歌詞を番号にする。連続音の「- か」の前置きは外す。知らない歌詞は止める。"""
    name = to_hiragana(lyric.strip())
    if " " in name:
        name = name.split()[-1]
    if name not in _TABLE:
        raise ValueError(f"音素の表に無い歌詞: {lyric}")
    return _TABLE[name]


def label_frames(labels: list[dict], *, hop_sec: float) -> tuple[list[int], list[int], list[int]]:
    """開始時刻の境界でフレームに割る。先頭の先行発音と休符は無音にして、時刻をずらさない。

    長さを音符ごとに丸めると後ろほどずれるので、境界の位置を丸める。
    """
    phones: list[int] = []
    pitches: list[int] = []
    durations: list[int] = []
    cursor = 0
    for label in labels:
        start = int(round(float(label["start_sec"]) / hop_sec))
        end = int(round((float(label["start_sec"]) + float(label["duration_sec"])) / hop_sec))
        start = max(start, cursor)
        if start > cursor:
            phones.append(SILENCE_ID)
            pitches.append(0)
            durations.append(start - cursor)
        length = max(1, end - start)
        phones.append(phoneme_id(str(label["phoneme"])))
        pitches.append(int(np.clip(int(label["note"]), 0, 127)))
        durations.append(length)
        cursor = start + length
    return phones, pitches, durations
