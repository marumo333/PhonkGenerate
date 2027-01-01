"""曲プランの意図検査。形はスキーマ側で見る。"""
from __future__ import annotations

from pytest_bdd import given, parsers, scenarios, then, when

from pipeline.song_plan import make_plan, validate_plan

scenarios("../features/song_plan.feature")


@given(parsers.parse("プロンプトは「{prompt}」"), target_fixture="prompt")
def prompt_text(prompt: str) -> str:
    return prompt


@when("曲プランを作る", target_fixture="plan")
def build_plan(prompt: str) -> dict:
    plan = make_plan(prompt)
    validate_plan(plan)
    return plan


@then(parsers.parse("BPM は {low:d} 以上 {high:d} 以下"))
def bpm_in_range(plan: dict, low: int, high: int) -> None:
    assert low <= plan["bpm"] <= high


@then(parsers.parse("旋法は {mode}"))
def mode_is(plan: dict, mode: str) -> None:
    assert plan["mode"] == mode


@then(parsers.parse("歌詞の言語は {language}"))
def lyrics_language_is(plan: dict, language: str) -> None:
    assert plan["lyrics_language"] == language


@then(parsers.parse("スタイルに {token} がある"))
def style_has(plan: dict, token: str) -> None:
    assert token in plan["style"]


@then(parsers.parse("楽器に {name} がある"))
def instrument_has(plan: dict, name: str) -> None:
    assert name in plan["instruments"]


@then(parsers.parse("歌声は {state}"))
def vocal_is(plan: dict, state: str) -> None:
    expected = {"on": True, "off": False}[state]
    assert plan["vocal"] is expected


@then(parsers.parse("長さは {low:d} 以上 {high:d} 以下"))
def length_in_range(plan: dict, low: int, high: int) -> None:
    assert low <= plan["length_sec"] <= high
