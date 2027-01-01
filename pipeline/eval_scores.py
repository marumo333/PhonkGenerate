"""歌詞の合格判定に使う、学習に入れない評価用の楽譜。文は self-made。"""
from __future__ import annotations

import json
from pathlib import Path

from pipeline.fsio import atomic_write_text
from pipeline.phonemes import split_morae
from pipeline.scores_selfmade import CHORD_TONES, LYRICS, PROGRESSIONS

PHRASES_PATH = Path(__file__).with_name("eval_phrases.json")
MIN_PHRASES = 50
TEMPO = 132
NOTE_TICKS = 480


def load_phrases() -> list[dict]:
    return json.loads(PHRASES_PATH.read_text(encoding="utf-8"))["phrases"]


def assert_held_out(phrases: list[dict]) -> None:
    """学習用の歌詞と重なる文は、評価に使わない。"""
    training = "".join(LYRICS) * 4
    for phrase in phrases:
        reading = "".join(split_morae(phrase["reading"]))
        if reading in training or "".join(LYRICS) in reading:
            raise ValueError(f"評価の文が学習の歌詞と重なる: {phrase['id']}")


def ust_for(reading: str, index: int) -> str:
    lines = ["[#SETTING]", f"Tempo={TEMPO}", "Tracks=1", "[#VERSION]", "UST Version=1.2"]
    progression = PROGRESSIONS[index % len(PROGRESSIONS)]
    for position, mora in enumerate(split_morae(reading)):
        tones = CHORD_TONES[progression[(position // 4) % len(progression)]]
        lines.extend(
            [
                f"[#{position:04d}]",
                f"Length={NOTE_TICKS}",
                f"Lyric={mora}",
                f"NoteNum={tones[position % len(tones)]}",
            ]
        )
    lines.append("[#TRACKEND]")
    return "\n".join(lines) + "\n"


def write_eval_scores(root: Path) -> list[tuple[Path, dict]]:
    phrases = load_phrases()
    assert_held_out(phrases)
    directory = root / "commercial" / "eval-scores"
    written = []
    for index, phrase in enumerate(phrases):
        path = directory / f"{phrase['id']}.ust"
        atomic_write_text(path, ust_for(phrase["reading"], index))
        written.append((path, phrase))
    return written
