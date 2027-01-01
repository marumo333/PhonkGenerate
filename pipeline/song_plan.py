"""自然言語から曲プラン JSON を作る。

形はスキーマで見る。意図は Gherkin で見る。
LLM の具体名は未決定。CI は規則の偽バックエンドを使う。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Protocol

SCHEMA_PATH = Path(__file__).with_name("song_plan_schema.json")


class SongPlanBackend(Protocol):
    def plan(self, prompt: str, *, temperature: float = 0.0, seed: int = 0) -> dict:
        """プロンプトから曲プランを返す。"""


def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def validate_plan(plan: object, schema: dict | None = None) -> dict:
    if not isinstance(plan, dict):
        raise ValueError("曲プランはオブジェクト")
    _validate(plan, schema or load_schema(), "$")
    if plan["vocal"] and not str(plan["lyrics"]).strip():
        raise ValueError("歌声ありの曲プランは歌詞が要る")
    if not plan["vocal"] and str(plan["lyrics"]).strip():
        raise ValueError("インストの曲プランに歌詞は置かない")
    return plan


def make_plan(
    prompt: str,
    backend: SongPlanBackend | None = None,
    *,
    temperature: float = 0.0,
    seed: int = 0,
) -> dict:
    chosen = backend or default_backend()
    plan = chosen.plan(prompt, temperature=temperature, seed=seed)
    return validate_plan(plan)


def default_backend() -> SongPlanBackend:
    name = os.environ.get("PHONK_SONG_PLAN_BACKEND", "fake")
    if name == "fake":
        return FakeSongPlanBackend()
    if name == "mlx":
        return MlxSongPlanBackend()
    raise ValueError(f"知らない曲プランのバックエンド: {name}")


class FakeSongPlanBackend:
    """決定的な規則。LLM の代わりに CI で使う。"""

    def plan(self, prompt: str, *, temperature: float = 0.0, seed: int = 0) -> dict:
        del temperature, seed
        text = prompt.strip()
        if _is_dark_phonk(text):
            return _dark_phonk_plan()
        if _is_bright_summer(text):
            return _bright_plan(bpm=136)
        return _bright_plan(bpm=132)


class MlxSongPlanBackend:
    """本物の MLX バックエンド。モデル名が決まるまで動かさない。

    動かすときは temperature 0 と固定 seed を使う。
    形はスキーマ拘束の復号で保証する。
    """

    def plan(self, prompt: str, *, temperature: float = 0.0, seed: int = 0) -> dict:
        del prompt
        if temperature != 0.0:
            raise ValueError("MLX の曲プランは temperature 0 で走らせる")
        if not isinstance(seed, int):
            raise ValueError("MLX の曲プランは固定 seed を使う")
        raise NotImplementedError("曲プラン用 LLM の具体名は未決定。MLX バックエンドは TODO")


def _is_dark_phonk(prompt: str) -> bool:
    keys = ("ダーク", "暗い", "フォンク", "phonk", "Phonk", "PHONK")
    return any(key in prompt for key in keys)


def _is_bright_summer(prompt: str) -> bool:
    keys = ("夏", "明るい", "夏っぽい")
    return any(key in prompt for key in keys)


def _bright_plan(*, bpm: int) -> dict:
    return {
        "bpm": bpm,
        "key": "C",
        "mode": "major",
        "style": ["montagem", "bright-jpop"],
        "sections": [
            {"name": "intro", "bars": 4},
            {"name": "verse", "bars": 8},
            {"name": "chorus", "bars": 8},
            {"name": "outro", "bars": 4},
        ],
        "chords": ["C", "G", "Am", "F"],
        "lyrics": "なつのひかり",
        "lyrics_language": "ja",
        "vocal": True,
        "vocal_style": "female-bright",
        "length_sec": 90,
        "instruments": ["guitar-strum", "drums", "bass", "female-vocal"],
    }


def _dark_phonk_plan() -> dict:
    return {
        "bpm": 140,
        "key": "E",
        "mode": "minor",
        "style": ["montagem", "dark-phonk"],
        "sections": [
            {"name": "intro", "bars": 4},
            {"name": "verse", "bars": 8},
            {"name": "drop", "bars": 8},
            {"name": "outro", "bars": 4},
        ],
        "chords": ["Em", "C", "G", "D"],
        "lyrics": "よるのまち",
        "lyrics_language": "ja",
        "vocal": True,
        "vocal_style": "female-dark",
        "length_sec": 90,
        "instruments": ["distorted-808", "cowbell", "drift-phonk", "lofi-tape", "female-vocal"],
    }


def _validate(value: object, schema: dict, path: str) -> None:
    expected = schema.get("type")
    if expected == "object":
        if not isinstance(value, dict):
            raise ValueError(f"{path} はオブジェクト")
        required = schema.get("required", [])
        for name in required:
            if name not in value:
                raise ValueError(f"{path}.{name} が無い")
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            extra = set(value) - set(properties)
            if extra:
                raise ValueError(f"{path} に知らない項目: {sorted(extra)}")
        for name, item in value.items():
            if name in properties:
                _validate(item, properties[name], f"{path}.{name}")
        return
    if expected == "array":
        if not isinstance(value, list):
            raise ValueError(f"{path} は配列")
        if "minItems" in schema and len(value) < schema["minItems"]:
            raise ValueError(f"{path} の要素が足りない")
        if schema.get("uniqueItems") and len(value) != len({json.dumps(item, sort_keys=True) for item in value}):
            raise ValueError(f"{path} に重複がある")
        item_schema = schema.get("items")
        if item_schema:
            for i, item in enumerate(value):
                _validate(item, item_schema, f"{path}[{i}]")
        return
    if expected == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{path} は整数")
        if "minimum" in schema and value < schema["minimum"]:
            raise ValueError(f"{path} が小さすぎる")
        if "maximum" in schema and value > schema["maximum"]:
            raise ValueError(f"{path} が大きすぎる")
        return
    if expected == "boolean":
        if not isinstance(value, bool):
            raise ValueError(f"{path} は真偽値")
        return
    if expected == "string":
        if not isinstance(value, str):
            raise ValueError(f"{path} は文字列")
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise ValueError(f"{path} が短すぎる")
        if "enum" in schema and value not in schema["enum"]:
            raise ValueError(f"{path} は許した値ではない")
        if "pattern" in schema:
            import re

            if re.fullmatch(schema["pattern"], value) is None:
                raise ValueError(f"{path} は許した形ではない")
        return
    raise ValueError(f"{path} の型定義が無い")
