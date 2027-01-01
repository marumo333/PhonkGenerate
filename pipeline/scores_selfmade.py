"""自作の歌唱楽譜。権利は self-made。

歌詞は意味のある文ではなく、原音にある仮名を均等に並べた音の列で、コードが組み立てる。
どの仮名も学習に何度も出るようにする。音はコードの構成音から選ぶ。
"""
from __future__ import annotations

import random
from pathlib import Path

from pipeline.fsio import atomic_write_text

# 明るい進行。
PROGRESSIONS = (
    ("C", "G", "Am", "F"),
    ("F", "G", "Em", "Am"),
    ("Am", "F", "C", "G"),
    ("C", "Am", "F", "G"),
)
CHORD_TONES = {
    "C": (60, 64, 67),
    "G": (67, 71, 74),
    "Am": (69, 72, 76),
    "F": (65, 69, 72),
    "Em": (64, 67, 71),
}
SCORE_COUNT = 400
TEMPOS = (100, 112, 120, 128, 132, 140, 150)
NOTE_TICKS = (240, 480, 480, 480, 960)
# 学習の 1 区間は 689 フレーム（約 8 秒）。先行発音の余白を見て短くする。
MAX_SCORE_SEC = 7.5
REST_RATE = 0.08
SEED = 20270102


def _balanced(morae: list[str], rng: random.Random):
    """仮名を 1 周ずつ並べ替えて返す。出る回数の差は 1 回以内になる。"""
    while True:
        cycle = list(morae)
        rng.shuffle(cycle)
        yield from cycle


def ust_text(events: list[tuple[str, int, int]], tempo: int) -> str:
    """events は (歌詞, 長さの tick, 音の番号)。"""
    lines = ["[#SETTING]", f"Tempo={tempo}", "Tracks=1", "[#VERSION]", "UST Version=1.2"]
    for index, (lyric, length, note) in enumerate(events):
        lines.extend([f"[#{index:04d}]", f"Length={length}", f"Lyric={lyric}", f"NoteNum={note}"])
    lines.append("[#TRACKEND]")
    return "\n".join(lines) + "\n"


def coverage_scores(morae: list[str], *, count: int = SCORE_COUNT, seed: int = SEED) -> list[str]:
    if not morae:
        raise ValueError("楽譜に使う仮名が無い")
    rng = random.Random(seed)
    stream = _balanced(morae, rng)
    scores = []
    for index in range(count):
        tempo = rng.choice(TEMPOS)
        progression = PROGRESSIONS[index % len(PROGRESSIONS)]
        events: list[tuple[str, int, int]] = []
        seconds = 0.0
        while True:
            length = rng.choice(NOTE_TICKS)
            duration = length / 480 * 60.0 / tempo
            if seconds + duration > MAX_SCORE_SEC:
                break
            tones = CHORD_TONES[progression[int(seconds / MAX_SCORE_SEC * len(progression))]]
            if events and events[-1][0] != "R" and rng.random() < REST_RATE:
                events.append(("R", length, 60))
            else:
                events.append((next(stream), length, rng.choice(tones)))
            seconds += duration
        scores.append(ust_text(events, tempo))
    return scores


def score_lyrics(text: str) -> str:
    """楽譜の歌詞をつないだ文字列。評価の文と重なっていないかを見る。"""
    lyrics = [line.split("=", 1)[1] for line in text.splitlines() if line.startswith("Lyric=")]
    return "".join(lyric for lyric in lyrics if lyric != "R")


def write_self_made_scores(root: Path, morae: list[str], *, count: int = SCORE_COUNT, seed: int = SEED) -> list[Path]:
    directory = root / "commercial" / "singing-scores"
    directory.mkdir(parents=True, exist_ok=True)
    for old in directory.glob("*.ust"):
        old.unlink()
    paths = []
    for index, text in enumerate(coverage_scores(morae, count=count, seed=seed)):
        path = directory / f"selfmade-{index:04d}.ust"
        atomic_write_text(path, text)
        paths.append(path)
    return paths
