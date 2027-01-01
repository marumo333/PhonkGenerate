"""つくよみちゃん UTAU で楽譜を歌わせる。

経路は Python。UST と oto.ini を読み、音源の WAV を librosa で音高と長さを変え、
重ね合わせてつなぐ。OpenUtau と .NET は使わない。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pipeline.loops import decode_mono, write_wav

ALLOWED_SCORE_KINDS = {"self-made", "official-tsukuyomi-ust", "verified-original-pdmx"}
TICKS_PER_QUARTER = 480
RENDER_SR = 44100
RENDER_PEAK = 0.95
# 多音階と表情音の収録音。MIDI 番号。
SOURCE_MIDI = {
    "_B3": 59,
    "_D#4": 63,
    "_G4": 67,
    "_B4": 71,
    "強": 67,
    "弱": 69,
    "深": 62,
    "明": 67,
}


def read_text(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8", "cp932"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("cp932", errors="replace")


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


def parse_ust_events(text: str) -> tuple[float, list[dict]]:
    """休符も含む。テンポが無ければ 120。"""
    tempo = 120.0
    events: list[dict] = []
    current: dict | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("Tempo="):
            tempo = float(line.split("=", 1)[1])
            continue
        if line.startswith("[#") and line.endswith("]"):
            if current:
                events.append(current)
            current = {"lyric": "", "length": 0, "note_num": 0}
            continue
        if current is None or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key == "Lyric":
            current["lyric"] = value
        elif key == "Length":
            current["length"] = int(float(value or 0))
        elif key == "NoteNum":
            current["note_num"] = int(float(value or 0))
    if current:
        events.append(current)
    return tempo, [event for event in events if event["length"] > 0]


def ticks_to_seconds(ticks: int, tempo: float) -> float:
    return ticks / TICKS_PER_QUARTER * 60.0 / tempo


def labels_from_ust(ust_path: Path, score_kind: str) -> dict:
    if score_kind not in ALLOWED_SCORE_KINDS:
        raise ValueError("権利がはっきりしない楽譜は使わない: " + score_kind)
    tempo, events = parse_ust_events(read_text(ust_path))
    labels = []
    tick = 0
    for event in events:
        if event["lyric"] not in {"", "R"}:
            labels.append(
                {
                    "phoneme": event["lyric"],
                    "note": event["note_num"],
                    "start_tick": tick,
                    "duration_tick": event["length"],
                    "start_sec": ticks_to_seconds(tick, tempo),
                    "duration_sec": ticks_to_seconds(event["length"], tempo),
                }
            )
        tick += event["length"]
    return {
        "score": str(ust_path),
        "score_kind": score_kind,
        "tempo": tempo,
        "duration_sec": ticks_to_seconds(tick, tempo),
        "labels": labels,
    }


def load_prefix_map(path: Path) -> dict[int, str]:
    mapping: dict[int, str] = {}
    if not path.exists():
        return mapping
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    for raw in read_text(path).splitlines():
        parts = raw.split()
        if len(parts) < 2:
            continue
        name, suffix = parts[0], parts[-1]
        pitch = name[:-1]
        octave = int(name[-1])
        if pitch not in names:
            continue
        mapping[(octave + 1) * 12 + names.index(pitch)] = suffix
    return mapping


def load_oto(voicebank: Path) -> dict[str, dict]:
    entries: dict[str, dict] = {}
    for oto in voicebank.rglob("oto.ini"):
        for raw in read_text(oto).splitlines():
            if "=" not in raw:
                continue
            filename, rest = raw.split("=", 1)
            fields = rest.split(",")
            if len(fields) < 6:
                continue
            alias = fields[0]
            entries[alias] = {
                "path": oto.parent / filename,
                "offset": float(fields[1] or 0),
                "consonant": float(fields[2] or 0),
                "cutoff": float(fields[3] or 0),
                "preutterance": float(fields[4] or 0),
                "overlap": float(fields[5] or 0),
                "alias": alias,
            }
    return entries


def _suffix_of(alias: str) -> str:
    for suffix in sorted(SOURCE_MIDI, key=len, reverse=True):
        if alias.endswith(suffix):
            return suffix
    return ""


def bank_morae(voicebank: Path, candidates: list[str], notes: range = range(60, 77)) -> list[str]:
    """使う音域のどの音でも原音がある仮名だけを返す。"""
    entries = load_oto(voicebank)
    prefixes = load_prefix_map(voicebank / "prefix.map")
    suffixes = {prefixes.get(note, "") for note in notes}
    found = []
    for lyric in candidates:
        try:
            for suffix in suffixes:
                find_entry(entries, lyric, suffix)
        except KeyError:
            continue
        found.append(lyric)
    return found


def find_entry(entries: dict[str, dict], lyric: str, suffix: str) -> dict:
    candidates = [lyric + suffix, lyric]
    if " " not in lyric and not lyric.startswith("- "):
        candidates.append("- " + lyric + suffix)
        candidates.append("- " + lyric)
    for key in candidates:
        if key in entries:
            return entries[key]
    raise KeyError("原音が無い: " + lyric + suffix)


def _slice_oto(audio: np.ndarray, sample_rate: int, entry: dict) -> np.ndarray:
    start = int(round(entry["offset"] * sample_rate / 1000.0))
    cutoff = entry["cutoff"]
    if cutoff < 0:
        end = start + int(round((-cutoff) * sample_rate / 1000.0))
    else:
        end = audio.size - int(round(cutoff * sample_rate / 1000.0))
    start = max(0, min(start, audio.size))
    end = max(start + 1, min(end, audio.size))
    return audio[start:end]


def render_note(entry: dict, note_num: int, duration_sec: float, sample_rate: int = RENDER_SR) -> np.ndarray:
    """子音は先行発音の長さのまま残し、母音だけを音符の長さへ伸ばす。"""
    import librosa

    audio = decode_mono(entry["path"], sample_rate)
    clip = _slice_oto(audio, sample_rate, entry)
    suffix = _suffix_of(entry["alias"])
    source = SOURCE_MIDI.get(suffix, note_num)
    shifted = librosa.effects.pitch_shift(clip, sr=sample_rate, n_steps=float(note_num - source))
    pre = max(0, int(round(entry["preutterance"] * sample_rate / 1000.0)))
    pre = min(pre, max(0, shifted.size - 1))
    consonant = shifted[:pre]
    vowel = shifted[pre:]
    target = max(1, int(round(duration_sec * sample_rate)))
    if vowel.size == 0:
        vowel = shifted
    if vowel.size != target:
        rate = vowel.size / target
        vowel = librosa.effects.time_stretch(vowel, rate=rate)
    if vowel.size < target:
        vowel = np.pad(vowel, (0, target - vowel.size))
    vowel = vowel[:target]
    return np.concatenate([consonant, vowel]).astype(np.float32)


def render_events(
    events: list[dict],
    tempo: float,
    voicebank: Path,
    sample_rate: int = RENDER_SR,
) -> np.ndarray:
    entries = load_oto(voicebank)
    prefixes = load_prefix_map(voicebank / "prefix.map")
    placed: list[tuple[int, int, np.ndarray]] = []
    last_vowel: int | None = None
    cursor = 0
    lead = 0
    # 歌う音ごとの (鳴り始め, 母音の始まり, 音符の終わり)。サンプル。
    timing: list[list[int]] = []
    for event in events:
        duration = ticks_to_seconds(event["length"], tempo)
        note_samples = max(1, int(round(duration * sample_rate)))
        if event["lyric"] in {"", "R"}:
            piece = np.zeros(note_samples, dtype=np.float32)
            pre = 0
            overlap = 0
        else:
            suffix = prefixes.get(event["note_num"], "")
            entry = find_entry(entries, event["lyric"], suffix)
            pre = int(round(entry["preutterance"] * sample_rate / 1000.0))
            overlap = int(round(entry["overlap"] * sample_rate / 1000.0))
            piece = render_note(entry, event["note_num"], duration, sample_rate)
        start = cursor - pre
        # 次の先行発音が前の音符を全部消さないよう、前の母音を最低 80 ms 残す。
        if last_vowel is not None and event["lyric"] not in {"", "R"}:
            min_start = last_vowel + int(round(0.08 * sample_rate))
            if start < min_start:
                cut = min(piece.size - 1, min_start - start)
                piece = piece[cut:]
                start = min_start
        lead = max(lead, -start)
        placed.append((start, overlap, piece))
        if event["lyric"] not in {"", "R"}:
            # 次の音の先行発音は、前の音符の末尾を上書きする。聞こえる境界はそこになる。
            if timing and last_vowel is not None:
                timing[-1][2] = min(timing[-1][2], start)
            timing.append([start, cursor, cursor + note_samples])
        last_vowel = cursor if event["lyric"] not in {"", "R"} else None
        cursor += note_samples
    mix = np.zeros(cursor + lead, dtype=np.float32)
    for start, overlap, piece in placed:
        start += lead
        end = start + piece.size
        if end > mix.size:
            mix = np.pad(mix, (0, end - mix.size))
        fade = min(overlap, piece.size, start)
        if fade > 0:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            mix[start : start + fade] = mix[start : start + fade] * (1.0 - ramp) + piece[:fade] * ramp
            mix[start + fade : end] = piece[fade:]
        else:
            mix[start:end] = piece
    # 先頭の先行発音ぶんを残す。ラベル側で同じ長さを足す。
    render_events.lead_sec = lead / sample_rate  # type: ignore[attr-defined]
    render_events.timing = [tuple((value + lead) / sample_rate for value in row) for row in timing]  # type: ignore[attr-defined]
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > RENDER_PEAK:
        mix = mix * (RENDER_PEAK / peak)
    return mix


def render_wav(ust_path: Path, wav_path: Path, voicebank: Path, score_kind: str = "self-made") -> dict:
    if score_kind not in ALLOWED_SCORE_KINDS:
        raise ValueError("権利がはっきりしない楽譜は使わない: " + score_kind)
    tempo, events = parse_ust_events(read_text(ust_path))
    audio = render_events(events, tempo, voicebank)
    write_wav(wav_path, audio, RENDER_SR)
    labels = labels_from_ust(ust_path, score_kind)
    lead = float(getattr(render_events, "lead_sec", 0.0))
    # 正解の区切りは、実際に聞こえる時刻にする。
    for label, (onset, vowel, end) in zip(labels["labels"], render_events.timing):  # type: ignore[attr-defined]
        label["start_sec"] = onset
        label["vowel_sec"] = vowel
        label["duration_sec"] = max(0.0, end - onset)
    labels["lead_sec"] = lead
    labels["duration_sec"] = audio.size / RENDER_SR
    labels["wav"] = str(wav_path)
    labels["sample_rate"] = RENDER_SR
    return labels


def write_labels(ust_path: Path, out_path: Path, score_kind: str) -> None:
    payload = labels_from_ust(ust_path, score_kind)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
