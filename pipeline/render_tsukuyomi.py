"""つくよみちゃん UTAU で楽譜を歌わせる入口。

エンジンは OpenUtau を選ぶ。Linux で動き、UST と MusicXML を読める。
ただし 2027-01-01 時点の公式配布は GUI の AppImage と tar.gz で、画面なしの
公式 CLI は見当たらない。そのためレンダリング本体は TODO として残す。
UST から音素と音符のラベルを書くところまでは、レンダリングなしで動く。
"""
from __future__ import annotations

import json
from pathlib import Path

ALLOWED_SCORE_KINDS = {"self-made", "official-tsukuyomi-ust", "verified-original-pdmx"}


def parse_ust(text: str) -> list[dict]:
    notes = []
    current: dict | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("[#") and line.endswith("]"):
            if current:
                notes.append(current)
            current = {"lyric": "", "length": 0, "note_num": 0}
            continue
        if current is None or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key == "Lyric":
            current["lyric"] = value
        elif key == "Length":
            current["length"] = int(float(value))
        elif key == "NoteNum":
            current["note_num"] = int(float(value))
    if current:
        notes.append(current)
    return [note for note in notes if note["lyric"] not in {"", "R"}]


def labels_from_ust(ust_path: Path, score_kind: str) -> dict:
    if score_kind not in ALLOWED_SCORE_KINDS:
        raise ValueError("権利がはっきりしない楽譜は使わない: " + score_kind)
    notes = parse_ust(ust_path.read_text(encoding="utf-8", errors="replace"))
    labels = []
    tick = 0
    for note in notes:
        labels.append(
            {
                "phoneme": note["lyric"],
                "note": note["note_num"],
                "start_tick": tick,
                "duration_tick": note["length"],
            }
        )
        tick += note["length"]
    return {"score": str(ust_path), "score_kind": score_kind, "labels": labels}


def render_wav(ust_path: Path, wav_path: Path, voicebank: Path) -> None:
    """画面なしのレンダリング。公式 CLI が無いので、ここでは実行しない。"""
    raise RuntimeError(
        "TODO: OpenUtau の画面なしレンダリングが公式に使えるか確認する。"
        f" 入力 {ust_path} 音源 {voicebank} 出力 {wav_path}。"
        " 確認できるまで WAV は作らない。"
    )


def write_labels(ust_path: Path, out_path: Path, score_kind: str) -> None:
    payload = labels_from_ust(ust_path, score_kind)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
