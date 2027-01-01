"""カリキュラムの順と、微調整および蒸留の判断ゲート。"""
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


def distillation_allowed(
    *,
    latency_measured: bool,
    too_slow: bool,
    evaluated: bool,
    decision: str | None,
    cost_fits: bool,
) -> bool:
    """M4 Air の遅延測定と評価と、する決定と、85 ドル以内の費用が揃うまで蒸留しない。"""
    return latency_measured and too_slow and evaluated and decision == "go" and cost_fits
