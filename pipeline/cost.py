"""本学習の費用上限。測定前の秒/ステップは呼び出し側が渡す。"""
from __future__ import annotations

RATE_USD_PER_HOUR = 2.411
CAP_USD = 85.0


def cost_usd(steps: int, sec_per_step: float, rate: float = RATE_USD_PER_HOUR) -> float:
    if steps < 0 or sec_per_step < 0:
        raise ValueError("ステップ数と秒/ステップは 0 以上")
    return steps * sec_per_step / 3600.0 * rate


def would_exceed(steps: int, sec_per_step: float, cap: float = CAP_USD) -> bool:
    """このステップ数まで進めた費用が上限を超えるか。"""
    return cost_usd(steps, sec_per_step) > cap


def allow_step(completed_steps: int, sec_per_step: float, cap: float = CAP_USD) -> bool:
    """次の 1 ステップを始めてよいか。始めた結果が上限を超えるなら始めない。"""
    return not would_exceed(completed_steps + 1, sec_per_step, cap)


def billed_usd(wall_sec: float, rate: float = RATE_USD_PER_HOUR) -> float:
    """GPU コンテナの起動から終了までの秒を、時間単価で費用にする。"""
    if wall_sec < 0:
        raise ValueError("壁時計の秒は 0 以上")
    return wall_sec / 3600.0 * rate
