"""教師データの規則検査。落ちた理由を残す。"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

from pipeline.llm.plans import normalize_key_token, stated_bpms, stated_modes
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
HOOK_SECTIONS = {"chorus", "hook", "drop"}
# 歌詞は漢字でも書けるので、目印はかなと漢字の両方を持つ。
DARK_MARKERS = (
    *("よる", "くら", "かげ", "はしる", "かけぬけ", "はや", "きんちょう", "こわ", "さむ", "ひとり", "スピード"),
    *("夜", "闇", "影", "暗", "走", "駆", "速", "緊張", "怖", "寒", "独り"),
)
CALM_DAILY = (
    *("あさ", "ごはん", "さんぽ", "へや", "まど", "おちゃ", "かいもの"),
    *("朝", "ご飯", "散歩", "部屋", "窓", "お茶", "買い物"),
)
AGGRESSIVE = (
    *("さけぶ", "さけべ", "ぶちこわ", "いかり", "こうげき", "たたき", "こわせ"),
    *("叫", "壊", "怒り", "攻撃", "叩"),
)
MOOD_WORDS = (
    "よる",
    "ひかり",
    "こころ",
    "かなしい",
    "うれしい",
    # 活用形も当たる形で並べる。かなの「くらい」は「およそ」の意味にも当たるので入れない。
    *("あかる", "しずか", "はげし", "たのし", "あつい", "あつく", "つよい", "つよく", "せつな"),
    *("おどる", "おどれ", "おどろう", "おどっ", "はねる", "はねろ", "はねて", "ゆれ"),
    "こい",
    "なみだ",
    "ゆめ",
    "かぜ",
    "あめ",
    "きもち",
    "わすれ",
    *("夜", "光", "心", "悲し", "嬉し", "静か", "激し", "恋", "涙", "夢", "風", "雨", "星", "気持ち", "忘れ"),
    *("切ない", "切なく", "切なさ", "切なげ", "暗", "明る", "楽し", "熱い", "熱く", "熱め", "熱さ"),
    *("強い", "強く", "強め", "強さ", "静け", "踊", "跳ね", "揺れ", "揺ら"),
    *("穏やか", "前向き", "落ち着", "ゆったり", "爽やか", "さわやか", "ダーク", "チル", "緊張", "元気"),
    *("にぎやか", "賑", "せわし", "忙しな", "のんびり", "軽い", "軽く", "軽快", "陽気", "盛り上", "ノリ"),
)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text).replace(" ", "").replace("　", "")


def mora_count(line: str) -> int:
    count = 0
    for char in _norm(line):
        if char in SMALL:
            continue
        code = ord(char)
        if 0x3040 <= code <= 0x30FF or 0x4E00 <= code <= 0x9FFF or char in "ー々":
            count += 1
    return count


def _japanese_only(text: str) -> bool:
    for char in text:
        if char.isspace() or char in "、。！？ー・々":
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


def _has_hook(lines: list[str]) -> bool:
    counts = {}
    for line in lines:
        counts[line] = counts.get(line, 0) + 1
    if any(count >= 2 for count in counts.values()):
        return True
    folded = [_norm(line) for line in lines]
    for index, line in enumerate(folded):
        for size in range(4, min(8, len(line)) + 1):
            for start in range(0, len(line) - size + 1):
                phrase = line[start : start + size]
                if any(phrase in other for other in folded[index + 1 :]):
                    return True
    return False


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
    if any(value != int(plan["bpm"]) for value in stated_bpms(request)):
        reasons.append("bpm-mismatch")
    key = normalize_key_token(request)
    if key is not None and key != plan["key"]:
        reasons.append("key-mismatch")
    if stated_modes(request) - {plan["mode"]}:
        reasons.append("mode-mismatch")
    wants_instrumental = any(word in request for word in ("ボーカルなし", "インスト", "歌声なし"))
    if wants_instrumental and plan["vocal"]:
        reasons.append("vocal-mismatch")
    if not plan["vocal"] and not wants_instrumental:
        reasons.append("vocal-mismatch")
    lyrics = plan["lyrics"]
    if not plan["vocal"]:
        if str(lyrics).strip():
            reasons.append("instrumental-lyrics")
    else:
        if not _japanese_only(lyrics):
            reasons.append("lyrics-not-japanese")
        lines = [line.strip() for line in lyrics.splitlines() if line.strip()]
        moras = []
        for line in lines or [lyrics]:
            mora = mora_count(line)
            moras.append(mora)
            if mora < MORA_MIN or mora > MORA_MAX:
                reasons.append(f"mora-out-of-range:{mora}")
                break
        if len(moras) >= 2 and max(moras) - min(moras) < 2:
            reasons.append("mora-spread")
        style = plan.get("style") or []
        folded = _norm(lyrics)
        if any(token in style for token in ("dark-phonk", "drift-phonk")):
            calm_only = any(marker in folded for marker in CALM_DAILY) and not any(marker in folded for marker in DARK_MARKERS)
            if calm_only or not any(marker in folded for marker in DARK_MARKERS):
                reasons.append("style-lyric")
        if "lofi" in style and any(marker in folded for marker in AGGRESSIVE):
            reasons.append("style-lyric")
        hook_sections = [section["name"] for section in plan.get("sections") or [] if section.get("name") in HOOK_SECTIONS]
        if hook_sections and not _has_hook(lines):
            reasons.append("missing-hook")
        if not any(word in request or word in lyrics for word in MOOD_WORDS):
            reasons.append("mood-missing")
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
            rejected.append({"plan_id": row.get("plan_id"), "request": row["request"], "reasons": reasons})
        else:
            kept.append(row)
            seen.append(row["request"])
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(rejected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return kept, rejected
