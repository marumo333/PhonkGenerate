"""規則で曲プラン JSON を作る。コード名はシャープだけを使う。"""
from __future__ import annotations

import random
import re
import unicodedata
from pathlib import Path

from pipeline.song_plan import validate_plan

FLAT_TO_SHARP = {"Bb": "A#", "Eb": "D#", "Ab": "G#", "Db": "C#", "Gb": "F#", "B♭": "A#", "E♭": "D#", "A♭": "G#", "D♭": "C#", "G♭": "F#"}
KEYS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJOR_CHORDS = {
    "C": ["C", "G", "Am", "F"],
    "G": ["G", "D", "Em", "C"],
    "D": ["D", "A", "Bm", "G"],
    "A": ["A", "E", "F#m", "D"],
    "E": ["E", "B", "C#m", "A"],
    "F": ["F", "C", "Dm", "A#"],
    "A#": ["A#", "F", "Gm", "D#"],
    "D#": ["D#", "A#", "Cm", "G#"],
    "G#": ["G#", "D#", "Fm", "C#"],
    "C#": ["C#", "G#", "A#m", "F#"],
    "F#": ["F#", "C#", "D#m", "B"],
    "B": ["B", "F#", "G#m", "E"],
}
MINOR_CHORDS = {
    "A": ["Am", "F", "C", "G"],
    "E": ["Em", "C", "G", "D"],
    "B": ["Bm", "G", "D", "A"],
    "D": ["Dm", "A#", "F", "C"],
    "G": ["Gm", "D#", "A#", "F"],
    "C": ["Cm", "G#", "D#", "A#"],
    "F": ["Fm", "C#", "G#", "D#"],
    "F#": ["F#m", "D", "A", "E"],
    "C#": ["C#m", "A", "E", "B"],
    "G#": ["G#m", "E", "B", "F#"],
    "D#": ["D#m", "B", "F#", "C#"],
    "A#": ["A#m", "F#", "C#", "G#"],
}

HOOK_LINES = {
    "dark": "よるをかけぬけろ",
    "lofi": "しずかなよるのまど",
    "bright": "ひかりのなかをゆこう",
}
VERSE_LINES = {
    "dark": ["かげがまちをぬけていく", "ひとりでいきをひそめるよる", "スピードだけがのこる"],
    "lofi": ["あめのおとがへやにしみる", "まどをすこしだけあける", "ゆっくりいきをそろえる"],
    "bright": ["なつのひかりがまぶしい", "あしたへつづくみちをゆく", "きみのこえがまだきこえる"],
}


_KEY_NAME = "(?:" + "|".join(sorted(map(re.escape, [*FLAT_TO_SHARP, *KEYS]), key=len, reverse=True)) + ")"
# 「キーは Am」の m は短調。コードの並びの Am は数えないので、キーの後だけを読む。
_KEY_LABEL = r"キー\s*(?:は|が|を|の|:|=)?\s*(?<![A-Za-z])"
_LABELLED_MINOR = re.compile(rf"{_KEY_LABEL}{_KEY_NAME}m(?![A-Za-z])")
_KEY_PATTERNS = (
    re.compile(rf"{_KEY_LABEL}({_KEY_NAME})(?=m(?![A-Za-z])|(?![A-Za-z#♭]))"),
    re.compile(rf"(?<![A-Za-z])({_KEY_NAME})\s*(?:マイナー|メジャー|minor(?![a-z])|major(?![a-z]))"),
)


def _plain(text: str) -> str:
    """全角の英数と記号、読みで書いたシャープとフラットを、半角の記号に揃える。"""
    text = unicodedata.normalize("NFKC", text).replace("♯", "#")
    text = re.sub(r"(?<=[A-G])\s*(?:シャープ|sharp)", "#", text)
    return re.sub(r"(?<=[A-G])\s*(?:フラット|flat)", "b", text)


def stated_modes(text: str) -> set[str]:
    """文に書いた旋法。"""
    text = _plain(text)
    modes = set()
    if "マイナー" in text:
        modes.add("minor")
    if "メジャー" in text:
        modes.add("major")
    elif _LABELLED_MINOR.search(text):
        modes.add("minor")
    return modes


def normalize_key_token(text: str) -> str | None:
    """キーの指定だけを拾う。BPM や単語の中の A〜G は拾わない。"""
    text = _plain(text)
    for pattern in _KEY_PATTERNS:
        match = pattern.search(text)
        if match:
            name = match.group(1)
            return FLAT_TO_SHARP.get(name, name)
    return None


_BPM_PATTERN = re.compile(r"(\d{2,3})\s*BPM|(?:BPM|テンポ)\s*(?:は|が|を|の|:|=)?\s*(\d{2,3})", re.IGNORECASE)


def stated_bpms(text: str) -> list[int]:
    """文に書いた BPM。"""
    return [int(match.group(1) or match.group(2)) for match in _BPM_PATTERN.finditer(_plain(text))]


def _bpm_from_prompt(prompt: str, rng: random.Random) -> int:
    stated = stated_bpms(prompt)
    if stated:
        return max(70, min(180, stated[0]))
    if any(word in prompt for word in ("ゆっくり", "バラード", "ローファイ", "チル", "静か")):
        return rng.choice([70, 80, 90, 96])
    if any(word in prompt for word in ("激し", "攻撃", "筋トレ", "170", "165")):
        return rng.choice([155, 160, 165, 170])
    if "夏" in prompt or "明るい" in prompt:
        return rng.choice([130, 132, 134, 136])
    return rng.choice([120, 124, 128, 132, 136])


def _style(prompt: str) -> list[str]:
    if "ドリフト" in prompt or "drift" in prompt.lower():
        return ["drift-phonk", "dark-phonk"]
    if "ブラジル" in prompt or "brazilian" in prompt.lower():
        return ["brazilian-funk", "montagem"]
    if "ローファイ" in prompt or "lofi" in prompt.lower() or "ローファイ" in prompt:
        return ["lofi"]
    if any(word in prompt for word in ("ダーク", "暗い", "フォンク", "phonk", "Phonk", "ホラー")):
        return ["dark-phonk"]
    if "J-POP" in prompt or "ジェイポップ" in prompt:
        return ["bright-jpop"]
    if "モンター" in prompt or "モンタージュ" in prompt:
        return ["montagem", "bright-jpop"]
    return ["montagem", "bright-jpop"]


def _tone(style: list[str]) -> str:
    if any(token in style for token in ("dark-phonk", "drift-phonk")):
        return "dark"
    if "lofi" in style:
        return "lofi"
    return "bright"


def _sections(style: list[str], rng: random.Random) -> list[dict]:
    if any(token in style for token in ("dark-phonk", "drift-phonk")) and "montagem" not in style:
        names = ["intro", "hook", "verse", "hook", "outro"]
    elif "bright-jpop" in style and "montagem" not in style and "brazilian-funk" not in style:
        names = ["intro", "verse", "pre-chorus", "chorus", "bridge", "chorus", "outro"]
    elif any(token in style for token in ("montagem", "brazilian-funk")):
        names = ["intro", "drop", "verse", "drop", "outro"]
    else:
        names = ["intro", "verse", "chorus", "outro"]
    bars = []
    for name in names:
        if name in {"intro", "outro", "bridge", "pre-chorus"}:
            bars.append(rng.choice([2, 4, 4, 8]))
        elif name in {"drop", "hook", "chorus"}:
            bars.append(rng.choice([4, 8, 8, 16]))
        else:
            bars.append(rng.choice([4, 8, 8, 12]))
    return [{"name": name, "bars": bar} for name, bar in zip(names, bars)]


def _length_sec(sections: list[dict], bpm: int) -> int:
    beats = sum(section["bars"] for section in sections) * 4
    seconds = int(round(beats * 60 / max(bpm, 1)))
    return max(30, min(180, seconds))


def _placeholder_lyrics(style: list[str], rng: random.Random) -> str:
    tone = _tone(style)
    hook = HOOK_LINES[tone]
    verse = rng.sample(VERSE_LINES[tone], 2)
    return "\n".join([verse[0], hook, verse[1], hook])


def _mood_words(prompt: str) -> list[str]:
    found = []
    for word in ("切ない", "明るい", "暗い", "激しい", "静か", "楽しい"):
        if word in prompt:
            found.append(word)
    return found or ["ふつう"]


def make_plan(prompt: str, *, seed: int = 0, lyrics: str | None = None) -> dict:
    rng = random.Random(seed)
    style = _style(prompt)
    dark = any(token in style for token in ("dark-phonk", "drift-phonk"))
    mode = "minor" if dark or "マイナー" in prompt or "切ない" in prompt and "明るい" not in prompt else "major"
    if "メジャー" in prompt or "明るい" in prompt:
        mode = "major" if "マイナー" not in prompt else mode
    if "minor" in stated_modes(prompt):
        mode = "minor"
    key = normalize_key_token(prompt) or rng.choice(KEYS)
    bpm = _bpm_from_prompt(prompt, rng)
    vocal = not any(word in prompt for word in ("インスト", "ボーカルなし", "歌声なし"))
    chords = (MINOR_CHORDS if mode == "minor" else MAJOR_CHORDS)[key]
    instruments = ["drums", "bass"]
    if "piano" in prompt.lower() or "ピアノ" in prompt:
        instruments.append("piano")
    if dark:
        instruments.extend(["distorted-808", "cowbell", "lofi-tape"])
        if "drift-phonk" in style:
            instruments.append("drift-phonk")
    elif "lofi" in style:
        instruments.extend(["piano", "lofi-tape"])
    else:
        instruments.extend(["guitar-strum"])
    if vocal:
        instruments.append("female-vocal")
    # 重複を除く
    uniq = []
    for name in instruments:
        if name not in uniq:
            uniq.append(name)
    sections = _sections(style, rng)
    if not vocal:
        text = ""
    elif lyrics is not None:
        text = lyrics
    else:
        text = _placeholder_lyrics(style, rng)
    # 男性ボーカルの依頼でも、出せる声はつくよみちゃんだけなので近い女性の声質へ寄せる。
    vocal_style = "female-dark" if dark else "female-bright"
    plan = {
        "bpm": bpm,
        "key": key,
        "mode": mode,
        "style": style,
        "sections": sections,
        "chords": chords,
        "lyrics": text,
        "lyrics_language": "ja",
        "vocal": vocal,
        "vocal_style": vocal_style,
        "length_sec": _length_sec(sections, bpm),
        "instruments": uniq,
        "mood": _mood_words(prompt),
    }
    # mood はスキーマ外。検査の前に外し、呼び出し側が必要なら別に持つ。
    mood = plan.pop("mood")
    validate_plan(plan)
    if plan["vocal"] and not str(plan["lyrics"]).strip():
        raise ValueError("歌声ありの曲プランは歌詞が要る")
    if not plan["vocal"] and str(plan["lyrics"]).strip():
        raise ValueError("インストの曲プランに歌詞は置かない")
    plan_with_mood = dict(plan)
    plan_with_mood["_mood"] = mood
    return plan


def export_plans(count: int, path: Path, *, seed: int = 0) -> int:
    """教師に渡すプランを JSONL に書く。各行は plan_id と plan と、書き方の指定 hint。"""
    import json

    from pipeline.llm.hints import hint_for

    path.parent.mkdir(parents=True, exist_ok=True)
    rows = make_plans(count, seed=seed)
    with path.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows):
            plan = dict(row["plan"])
            plan.pop("_mood", None)
            plan.pop("lyrics", None)
            plan_id = f"p{seed}-{index:05d}"
            line = {"plan_id": plan_id, "plan": plan, "hint": hint_for(plan_id, plan)}
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")
    return count


def make_plans(count: int, *, seed: int = 0, prompts: list[str] | None = None) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for index in range(count):
        prompt = prompts[index] if prompts else rng.choice(
            [
                "夏っぽい明るい曲",
                "ダークなフォンク",
                "夜のドライブのドリフトフォンク",
                "ローファイで落ち着いた曲",
                "ブラジルファンクで明るく",
                "モンタージュで踊れる曲",
                "卒業式のあとに聴く明るいJ-POP",
            ]
        )
        if prompts is None:
            # 依頼で指定される BPM、旋法、キーを、様式と独立に広く振る。
            low, high = (70, 105) if "ローファイ" in prompt else (110, 180)
            if rng.random() < 0.15:
                low, high = 70, 180
            mode = rng.choice(["メジャー", "マイナー"])
            key = rng.choice(KEYS)
            prompt = f"{prompt}。BPM{rng.randint(low, high)}、キー{key}{mode}"
            # 書き出しの約 15% はインスト。依頼文にもボーカルなしと書く。
            if rng.random() < 0.15:
                prompt = f"{prompt}。インストでボーカルなし"
        plan = make_plan(prompt, seed=seed + index)
        plan.pop("_mood", None)
        rows.append({"prompt": prompt, "plan": plan})
    return rows


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="教師に渡す曲プランを JSONL に書き出す")
    parser.add_argument("--export", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20270102)
    args = parser.parse_args(argv)
    written = export_plans(args.export, args.out, seed=args.seed)
    print(f"{written} 件のプランを {args.out} に書いた")


if __name__ == "__main__":
    main()

