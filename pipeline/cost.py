"""本学習の費用上限。測定前の秒/ステップは呼び出し側が渡す。"""
from __future__ import annotations

RATE_USD_PER_HOUR = 2.411
CAP_USD = 85.0
# 請求報告の遅れを見て、投影がここに達したら次の塊を始めない。
STOP_USD = 80.0
# Modal の公開単価。CPU は物理コア、メモリは GiB。
CPU_USD_PER_CORE_SEC = 0.0000131
MEM_USD_PER_GIB_SEC = 0.00000222
A100_40GB_USD_PER_SEC = 0.000608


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
    """コンテナの起動から縮小までの秒を、時間単価で費用にする。"""
    if wall_sec < 0:
        raise ValueError("壁時計の秒は 0 以上")
    return wall_sec / 3600.0 * rate


def container_rate_usd_per_hour(*, gpu: bool, cpu_cores: float, memory_mib: int) -> float:
    """要求した CPU とメモリ、GPU があれば A100 40GB を足した時間単価。"""
    if cpu_cores < 0 or memory_mib < 0:
        raise ValueError("CPU とメモリは 0 以上")
    memory_gib = memory_mib / 1024.0
    rate = cpu_cores * CPU_USD_PER_CORE_SEC * 3600.0 + memory_gib * MEM_USD_PER_GIB_SEC * 3600.0
    if gpu:
        rate += A100_40GB_USD_PER_SEC * 3600.0
    return rate
