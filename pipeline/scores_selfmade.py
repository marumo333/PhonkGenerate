"""自作の J-POP 調コード進行の楽譜。権利は self-made。"""
from __future__ import annotations

from pathlib import Path

# 明るい進行。音はコードの構成音。歌詞は自作。
PROGRESSIONS = (
    ("C", "G", "Am", "F"),
    ("F", "G", "Em", "Am"),
    ("Am", "F", "C", "G"),
    ("C", "Am", "F", "G"),
)
LYRICS = ("な", "つ", "の", "ひ", "か", "り", "み", "ち")
CHORD_TONES = {
    "C": (60, 64, 67),
    "G": (67, 71, 74),
    "Am": (69, 72, 76),
    "F": (65, 69, 72),
    "Em": (64, 67, 71),
}


def ust_text(chords: tuple[str, ...], tempo: int = 132) -> str:
    lines = [
        "[#SETTING]",
        f"Tempo={tempo}",
        "Tracks=1",
        "[#VERSION]",
        "UST Version=1.2",
        "[#0000]",
    ]
    index = 0
    for chord in chords:
        tones = CHORD_TONES[chord]
        for step in range(4):
            note = tones[step % len(tones)]
            lyric = LYRICS[index % len(LYRICS)]
            lines.extend(
                [
                    f"[#{index + 1:04d}]",
                    "Length=480",
                    f"Lyric={lyric}",
                    f"NoteNum={note}",
                ]
            )
            index += 1
    lines.append("[#TRACKEND]")
    return "\n".join(lines) + "\n"


def write_self_made_scores(root: Path) -> list[Path]:
    directory = root / "commercial" / "stage2" / "scores"
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, chords in enumerate(PROGRESSIONS):
        path = directory / f"selfmade-{index}.ust"
        path.write_text(ust_text(chords), encoding="utf-8")
        paths.append(path)
    return paths
