"""教師データの規則検査。落ちた理由を残す。"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

from pipeline.song_plan import validate_plan

_DATA = Path(__file__).resolve().parent
NG_WORDS = tuple(json.loads((_DATA / "ng_words.json").read_text(encoding="utf-8"))["words"])
# 既知の歌詞そのものは置かず、正規化した 8 文字 n-gram の SHA-256 だけを置く。
# 値は、この作業用の架空の照合句「つきのひかりがてらす」から作った。
BLOCKLIST_NGRAM_SHA256 = set(
    json.loads((_DATA / "blocklist_ngrams.json").read_text(encoding="utf-8"))["ngrams_sha256"]
)
FEWSHOT_MARKERS = (
    "夏っぽい明るい曲",
    "ダークなフォンク",
    "なんかいい感じの曲",
)
MORA_MIN = 4
MORA_MAX = 24
SMALL = set("ゃゅょぁぃぅぇぉャュョァィゥェォ")


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text).replace(" ", "").replace("　", "")


def mora_count(line: str) -> int:
    count = 0
    for char in _norm(line):
        if char in SMALL:
            continue
        code = ord(char)
        if 0x3040 <= code <= 0x30FF or 0x4E00 <= code <= 0x9FFF or char == "ー":
            count += 1
    return count


def _japanese_only(text: str) -> bool:
    for char in text:
        if char.isspace() or char in "、。！？ー・":
            continue
        code = ord(char)
        if 0x3040 <= code <= 0x30FF or 0x4E00 <= code <= 0x9FFF:
            continue
        return False
    return True


def _ngrams(text: str, n: int = 8) -> set[str]:
    folded = _norm(text)
    if len(folded) < n:
        return {folded} if folded else set()
    return {folded[i : i + n] for i in range(len(folded) - n + 1)}


def _hash_grams(text: str) -> set[str]:
    return {hashlib.sha256(gram.encode("utf-8")).hexdigest() for gram in _ngrams(text)}


def check_pair(request: str, plan: dict, *, seen_requests: list[str] | None = None) -> list[str]:
    reasons = []
    try:
        validate_plan(plan)
    except ValueError as error:
        reasons.append(f"schema: {error}")
        return reasons
    for chord in plan["chords"]:
        if "b" in chord or "♭" in chord:
            reasons.append("chord-flat")
    bpm_match = re.search(r"(\d{2,3})\s*BPM|BPM\s*(\d{2,3})|テンポは\s*(\d{2,3})", request, flags=re.IGNORECASE)
    if bpm_match:
        value = next(group for group in bpm_match.groups() if group)
        if int(value) != int(plan["bpm"]):
            reasons.append("bpm-mismatch")
    if "マイナー" in request and plan["mode"] != "minor":
        reasons.append("mode-mismatch")
    if "メジャー" in request and plan["mode"] != "major":
        reasons.append("mode-mismatch")
    if any(word in request for word in ("ボーカルなし", "インスト")) and plan["vocal"]:
        reasons.append("vocal-mismatch")
    lyrics = plan["lyrics"]
    if not _japanese_only(lyrics):
        reasons.append("lyrics-not-japanese")
    for line in lyrics.splitlines() or [lyrics]:
        if not line.strip():
            continue
        mora = mora_count(line)
        if mora < MORA_MIN or mora > MORA_MAX:
            reasons.append(f"mora-out-of-range:{mora}")
            break
    if any(marker == request.strip() for marker in FEWSHOT_MARKERS):
        reasons.append("fewshot-copy")
    if any(word in request or word in lyrics for word in NG_WORDS):
        reasons.append("ng-word")
    if _hash_grams(lyrics) & BLOCKLIST_NGRAM_SHA256:
        reasons.append("copyright-ngram")
    if seen_requests:
        grams = _ngrams(request, 6)
        for previous in seen_requests:
            other = _ngrams(previous, 6)
            if grams and other and len(grams & other) / len(grams | other) >= 0.9:
                reasons.append("duplicate-request")
                break
    return reasons


def filter_rows(rows: list[dict], log_path: Path | None = None) -> tuple[list[dict], list[dict]]:
    kept = []
    rejected = []
    seen = []
    for row in rows:
        reasons = check_pair(row["request"], row["plan"], seen_requests=seen)
        if reasons:
            rejected.append({"request": row["request"], "reasons": reasons})
        else:
            kept.append(row)
            seen.append(row["request"])
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(rejected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return kept, rejected
