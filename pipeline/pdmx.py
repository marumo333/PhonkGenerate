"""PDMX から、商用利用できる曲のリズムだけを取る。

商用側に入れる条件は次の全部。ライセンスの矛盾が無い、重複を除いた曲、
パブリックドメイン表示か CC0、作曲者の著作権が切れていると確かめられる、
J-POP 候補でない。権利表示には既存曲の採譜も混ざるので、作曲者の許可リストで通す。
表に判定の列が無ければ止める。取るのは発音の位置だけで、音の高さと曲名は残さない。
"""
from __future__ import annotations

import csv
import io
import posixpath
import re
import tarfile
from pathlib import Path

import numpy as np

from pipeline.loops import BANDS, STEPS
from pipeline.pd_composers import death_year
from pipeline.rights import COMMERCIAL, NONCOMMERCIAL, assign_split

# 候補の一覧は持たないので、迷う曲は J-POP 候補とみなして非商用へ倒す。
JAPANESE_CHARS = re.compile("[\u3040-\u30ff\u3400-\u9fff\uff66-\uff9f]")
JPOP_WORDS = re.compile(
    # anime は accompaniment の中にもあるので、前が英字のものと animent は除く。
    r"(?<![a-z])anime(?!nt)|vocaloid|utaite|hatsune|miku|j[- ]?pop|j[- ]?rock|japan|idol|city ?pop|enka|touhou|ghibli"
)
TEXT_COLUMNS = (
    "title",
    "song_name",
    "subtitle",
    "composer_name",
    "artist_name",
    "publisher",
    "genres",
    "tags",
    "groups",
)
PUBLIC_DOMAIN = re.compile(r"publicdomain|public domain|cc-?zero|cc0", re.IGNORECASE)
GRID_BARS = 8
GRID_LIMIT = 2000
MIN_ONSETS = 16
MAX_MIDI_BYTES = 1024 * 1024
DRUM_CHANNEL = 9


def _truthy(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes"}


def _byte_of(char: str) -> int:
    if ord(char) < 256:
        return ord(char)
    try:
        return char.encode("cp1252")[0]
    except UnicodeEncodeError:
        return ord("?")


def repair_mojibake(text: str) -> str:
    """UTF-8 を latin-1 や cp1252 として読んだ文字列を読み直す。PDMX.csv の日本語はこの形になる。"""
    return bytes(_byte_of(char) for char in text).decode("utf-8", errors="replace")


def looks_jpop(row: dict) -> bool:
    raw = " ".join(str(row.get(column) or "") for column in TEXT_COLUMNS)
    # 読み直す前と後の両方を見る。どちらかが当たれば候補にする。
    text = f"{raw} {repair_mojibake(raw)}".lower()
    return bool(JAPANESE_CHARS.search(text) or JPOP_WORDS.search(text))


def split_rows(lines) -> dict[str, list[dict]]:
    """PDMX.csv の行を commercial / noncommercial に分ける。mid は CSV から見た相対パス。"""
    reader = csv.DictReader(lines)
    columns = set(reader.fieldnames or ())
    required = (
        ("ライセンスの矛盾", {"license_conflict", "subset:no_license_conflict"}),
        ("重複の除去", {"subset:deduplicated"}),
        ("ライセンス", {"license", "license_url"}),
        ("MIDI の場所", {"mid"}),
        ("作曲者", {"composer_name"}),
    )
    for label, names in required:
        if not columns & names:
            raise RuntimeError(f"PDMX.csv に{label}の列が無いので、商用の曲を選べない")
    out = {COMMERCIAL: [], NONCOMMERCIAL: []}
    for row in reader:
        mid = (row.get("mid") or "").strip()
        if mid in {"", "N/A", "NA"} or not _truthy(row.get("subset:deduplicated") or ""):
            continue
        conflict = _truthy(row.get("license_conflict") or "")
        if "subset:no_license_conflict" in columns and not _truthy(row.get("subset:no_license_conflict") or ""):
            conflict = True
        license_text = f"{row.get('license') or ''} {row.get('license_url') or ''}"
        license_id = "CC0-1.0" if PUBLIC_DOMAIN.search(license_text) else "unknown"
        composer = row.get("composer_name") or ""
        # 文字化けしていない欄を読み直すと壊れるので、元の形と読み直した形の両方で引く。
        if death_year(composer) is None and death_year(repair_mojibake(composer)) is None:
            license_id = "unknown"
        split = assign_split(
            license_id=license_id,
            license_conflict=conflict,
            jpop_candidate=looks_jpop(row),
            verified_original=False,
        )
        out[split].append({"mid": mid, "split": split})
    return out


def _read_vlq(data: bytes, index: int) -> tuple[int, int]:
    value = 0
    while True:
        byte = data[index]
        index += 1
        value = (value << 7) | (byte & 0x7F)
        if byte < 0x80:
            return value, index


def _midi_events(data: bytes):
    """(拍あたりの tick, 発音の (tick, チャンネル, 音), 拍子の (tick, 分子, 分母の指数))。"""
    if data[:4] != b"MThd":
        raise ValueError("MIDI ではない")
    division = int.from_bytes(data[12:14], "big")
    if division == 0 or division & 0x8000:
        raise ValueError("拍を単位にしない MIDI は使わない")
    index = 8 + int.from_bytes(data[4:8], "big")
    onsets, signatures = [], []
    for _ in range(int.from_bytes(data[10:12], "big")):
        if data[index : index + 4] != b"MTrk":
            break
        length = int.from_bytes(data[index + 4 : index + 8], "big")
        track = data[index + 8 : index + 8 + length]
        index += 8 + length
        cursor = tick = 0
        running = None
        while cursor < len(track):
            delta, cursor = _read_vlq(track, cursor)
            tick += delta
            status = track[cursor]
            if status == 0xFF:
                kind = track[cursor + 1]
                size, cursor = _read_vlq(track, cursor + 2)
                if kind == 0x58 and size >= 2:
                    signatures.append((tick, track[cursor], track[cursor + 1]))
                cursor += size
                continue
            if status in {0xF0, 0xF7}:
                size, cursor = _read_vlq(track, cursor + 1)
                cursor += size
                continue
            if status >= 0x80:
                cursor += 1
                running = status
            elif running is None:
                raise ValueError("状態の無い MIDI イベント")
            kind = running & 0xF0
            if kind in {0xC0, 0xD0}:
                cursor += 1
                continue
            first, second = track[cursor], track[cursor + 1]
            cursor += 2
            if kind == 0x90 and second > 0:
                onsets.append((tick, running & 0x0F, first))
    return division, onsets, signatures


def _band(channel: int, note: int) -> int:
    """低域・中域・高域。ドラムは打つ楽器で分ける。"""
    if channel == DRUM_CHANNEL:
        if note in {35, 36, 41, 43}:
            return 0
        return 1 if note < 42 or note in {45, 47, 48, 50} else 2
    if note < 48:
        return 0
    return 1 if note < 72 else 2


def rhythm_grid(data: bytes, *, bars: int = GRID_BARS) -> np.ndarray | None:
    """先頭 bars 小節の発音位置を、16 分音符の格子にする。4/4 以外と少なすぎる曲は None。"""
    try:
        division, onsets, signatures = _midi_events(data)
    except (ValueError, IndexError):
        return None
    step = division / (STEPS / 4)
    total = STEPS * bars
    end = step * total
    if any((numerator, power) != (4, 2) for tick, numerator, power in signatures if tick < end):
        return None
    grid = np.zeros((total, BANDS), dtype=np.float32)
    count = 0
    for tick, channel, note in onsets:
        position = int(round(tick / step))
        if position < total:
            grid[position, _band(channel, note)] = 1.0
            count += 1
    return grid if count >= MIN_ONSETS else None


def commercial_grids(archive: Path, *, limit: int = GRID_LIMIT) -> np.ndarray:
    """書庫を展開せずに読み、商用の曲の格子を返す。形は [曲, bars * STEPS, BANDS]。

    書庫には J-POP 候補の曲も入るので、ファイルは 1 つも書き出さない。
    """
    wanted = None
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if member.isfile() and posixpath.basename(member.name) == "PDMX.csv":
                text = io.TextIOWrapper(io.BytesIO(tar.extractfile(member).read()), encoding="utf-8", newline="")
                base = posixpath.dirname(posixpath.normpath(member.name))
                wanted = {
                    posixpath.normpath(posixpath.join(base, row["mid"])) for row in split_rows(text)[COMMERCIAL]
                }
                break
    if wanted is None:
        raise RuntimeError("PDMX.csv が無い。権利の区分ができないので、曲は取らない")
    grids = []
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if not member.isfile() or member.size > MAX_MIDI_BYTES:
                continue
            if posixpath.normpath(member.name) not in wanted:
                continue
            grid = rhythm_grid(tar.extractfile(member).read())
            if grid is not None:
                grids.append(grid)
            if len(grids) >= limit:
                break
    if not grids:
        raise RuntimeError("PDMX から商用の曲が 1 つも取れない。書庫の配置を確かめる")
    return np.stack(grids)
