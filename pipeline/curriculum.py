"""カリキュラムの順と、微調整の判断ゲート。"""
from __future__ import annotations

STAGES = (1, 2, 3, 4, 5)

# 段階 1、2、5 は伴奏。段階 3、4 は歌唱。
PATTERN_STAGES = (1, 2, 5)
SINGING_STAGES = (3, 4)


def stage_allowed(stage: int, finished: set[int]) -> bool:
    """直前の段階が終わっているときだけ次へ進める。"""
    if stage not in STAGES:
        return False
    if stage == 1:
        return True
    return (stage - 1) in finished


def finetune_allowed(*, tsukuyomi_trained: bool, evaluated: bool, decision: str | None) -> bool:
    """つくよみちゃんのみの学習と評価と、する決定が揃うまで微調整しない。"""
    return tsukuyomi_trained and evaluated and decision == "go"
