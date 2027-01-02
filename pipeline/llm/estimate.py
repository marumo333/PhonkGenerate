"""本番の教師生成と LoRA の費用見積もり。秒/トークンは測るまで仮定。"""
from __future__ import annotations

import json
from pathlib import Path

from pipeline.cost import gpu_hour_rate

LLM_CAP_USD = 15.0
LLM_STOP_USD = 12.0
# 測るまでの仮定。H100 で 13B を bf16 生成するときの控えめな値。
TEACHER_TOKENS_PER_SEC = 40.0
TEACHER_TOKENS_PER_PLAN = 900
LORA_STEPS = 800
LORA_SEC_PER_STEP = 0.8
EVAL_SEC = 600


def estimate_real_run(*, pairs: int = 4000, teacher_tokens_per_sec: float = TEACHER_TOKENS_PER_SEC) -> dict:
    rate = gpu_hour_rate("H100")
    teacher_tokens = pairs * TEACHER_TOKENS_PER_PLAN
    teacher_sec = 0.0
    lora_sec = 2 * LORA_STEPS * LORA_SEC_PER_STEP
    total_sec = teacher_sec + lora_sec + EVAL_SEC
    usd = total_sec / 3600.0 * rate
    return {
        "gpu": "H100",
        "pairs": pairs,
        "teacher_tokens_per_sec_assumed": teacher_tokens_per_sec,
        "teacher_tokens": teacher_tokens,
        "teacher_sec": teacher_sec,
        "teacher_on_modal": False,
        "teacher_note": "教師は DeepSeek V4.1 Flash。公式 API で作る場合、生成の費用は次の LLM の操作で台帳へ足す。4000 件でピーク料金の約 4 ドルの見込み。",
        "lora_steps_each": LORA_STEPS,
        "lora_candidates": 2,
        "lora_sec": lora_sec,
        "eval_sec": EVAL_SEC,
        "rate_usd_per_hour": rate,
        "estimated_usd": usd,
        "cap_usd": LLM_CAP_USD,
        "stop_usd": LLM_STOP_USD,
        "fits_stop": usd < LLM_STOP_USD,
        "note": "tokens/s は未測定の仮定。本番の前に利用者が見る。",
    }


def write_estimate(path: Path, **kwargs) -> dict:
    report = estimate_real_run(**kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
