"""曲プラン LLM の評価。CPU で、形、意図、歌詞、速さを見る。"""
from __future__ import annotations

import json
import time
from pathlib import Path

from pipeline.llm.filters import _ngrams
from pipeline.song_plan import validate_plan


EXPECT_KEYS = {"bpm", "bpm_range", "mode", "key", "vocal", "vocal_style", "style_any", "mood"}
DARK_STYLES = {"dark-phonk", "drift-phonk"}


def _styles(plan: dict) -> set[str]:
    return set(plan.get("style") or [])


# 曲プランに雰囲気の項目は無いので、観測できる項目に写して見る。
MOOD_CHECKS = {
    "bright": lambda plan: plan.get("mode") == "major" or "bright-jpop" in _styles(plan),
    "dark": lambda plan: plan.get("mode") == "minor" or bool(_styles(plan) & DARK_STYLES),
    "切ない": lambda plan: plan.get("mode") == "minor" or 70 <= int(plan.get("bpm", 0)) <= 100,
    "chill": lambda plan: "lofi" in _styles(plan) or 70 <= int(plan.get("bpm", 0)) <= 100,
    "energetic": lambda plan: int(plan.get("bpm", 0)) >= 125,
    "aggressive": lambda plan: int(plan.get("bpm", 0)) >= 140 or bool(_styles(plan) & DARK_STYLES),
}


def intent_pass(plan: dict, expect: dict) -> bool:
    unknown = set(expect) - EXPECT_KEYS
    if unknown:
        raise ValueError(f"知らない期待の項目: {sorted(unknown)}")
    for mood in expect.get("mood") or []:
        if not MOOD_CHECKS[mood](plan):
            return False
    if "bpm" in expect and plan.get("bpm") != expect["bpm"]:
        return False
    if "bpm_range" in expect:
        low, high = expect["bpm_range"]
        if not (low <= int(plan.get("bpm", -1)) <= high):
            return False
    if "mode" in expect and plan.get("mode") != expect["mode"]:
        return False
    if "key" in expect and plan.get("key") != expect["key"]:
        return False
    if "vocal" in expect and plan.get("vocal") != expect["vocal"]:
        return False
    if "vocal_style" in expect and plan.get("vocal_style") != expect["vocal_style"]:
        return False
    if "style_any" in expect and not any(style in plan.get("style", []) for style in expect["style_any"]):
        return False
    return True


def distinct_n(texts: list[str], n: int = 2) -> float:
    grams = []
    for text in texts:
        folded = text.replace("\n", "")
        grams.extend(folded[i : i + n] for i in range(max(0, len(folded) - n + 1)))
    if not grams:
        return 0.0
    return len(set(grams)) / len(grams)


def copy_rate(texts: list[str], references: list[str]) -> float:
    if not texts:
        return 0.0
    copied = 0
    ref_grams = set()
    for reference in references:
        ref_grams |= _ngrams(reference, 8)
    for text in texts:
        if _ngrams(text, 8) & ref_grams:
            copied += 1
    return copied / len(texts)


def evaluate_items(items: list[dict], *, predict) -> dict:
    """predict は依頼文から曲プランを返すモデル。規則の生成器で代用しない。"""
    parsed = 0
    schema_ok = 0
    intent_ok = 0
    lyrics = []
    began = time.perf_counter()
    chars = 0
    for item in items:
        plan = predict(item["prompt"])
        if isinstance(plan, dict):
            parsed += 1
            # 形が合わないプランは、意図も不合格。1 件の変な出力で評価を止めない。
            try:
                validate_plan({key: plan[key] for key in plan if not str(key).startswith("_")})
            except (ValueError, TypeError, KeyError):
                pass
            else:
                schema_ok += 1
                if intent_pass(plan, item.get("expect") or {}):
                    intent_ok += 1
            lyrics.append(str(plan.get("lyrics") or ""))
            chars += len(str(plan))
    elapsed = max(1e-6, time.perf_counter() - began)
    peak = None
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except Exception:
        peak = None
    total = max(1, len(items))
    return {
        "items": len(items),
        "json_parse_pct": parsed / total,
        "schema_pct": schema_ok / total,
        "intent_pct": intent_ok / total,
        "distinct_2": distinct_n(lyrics, 2),
        "copy_rate": copy_rate(lyrics, ["なつのひかりがまぶしい"]),
        "chars_per_sec": chars / elapsed,
        "sec_per_item": elapsed / total,
        "peak_rss": peak,
    }


def write_eval(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
