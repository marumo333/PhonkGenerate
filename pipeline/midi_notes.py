"""MIDI から音符を読む。標準ライブラリだけを使う。"""
from __future__ import annotations

from pathlib import Path


def _read_vlq(data: bytes, index: int) -> tuple[int, int]:
    value = 0
    while True:
        byte = data[index]
        index += 1
        value = (value << 7) | (byte & 0x7F)
        if byte < 0x80:
            return value, index


def read_midi_notes(path: Path, *, limit: int = 256) -> list[dict]:
    data = path.read_bytes()
    if data[:4] != b"MThd":
        raise ValueError(f"MIDI ではない: {path}")
    header_len = int.from_bytes(data[4:8], "big")
    track_count = int.from_bytes(data[10:12], "big")
    index = 8 + header_len
    notes = []
    for _ in range(track_count):
        if data[index : index + 4] != b"MTrk":
            break
        length = int.from_bytes(data[index + 4 : index + 8], "big")
        track = data[index + 8 : index + 8 + length]
        index += 8 + length
        cursor = 0
        tick = 0
        running = None
        active: dict[int, int] = {}
        while cursor < len(track):
            delta, cursor = _read_vlq(track, cursor)
            tick += delta
            status = track[cursor]
            if status < 0x80:
                if running is None:
                    break
                status = running
            else:
                cursor += 1
                running = status
            kind = status & 0xF0
            if kind in {0x80, 0x90, 0xA0, 0xB0, 0xE0}:
                note = track[cursor]
                velocity = track[cursor + 1]
                cursor += 2
                if kind == 0x90 and velocity > 0:
                    active[note] = tick
                elif note in active:
                    start = active.pop(note)
                    notes.append({"note": note, "start_tick": start, "duration_tick": max(1, tick - start)})
                    if len(notes) >= limit:
                        return notes
            elif kind in {0xC0, 0xD0}:
                cursor += 1
            elif status == 0xFF:
                cursor += 1
                size, cursor = _read_vlq(track, cursor)
                cursor += size
            elif status in {0xF0, 0xF7}:
                size, cursor = _read_vlq(track, cursor)
                cursor += size
            else:
                break
    return notes
