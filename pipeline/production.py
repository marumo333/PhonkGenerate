"""本学習の費用台帳、再開、起動前の検査。

費用は steps × s/step ÷ 3600 × 2.411。塊の前に上限を見る。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from pipeline.cost import CAP_USD, RATE_USD_PER_HOUR, STOP_USD, cost_usd
from pipeline.curriculum import stage_allowed

CHUNK_STEPS = 100
VOCODER_MAX_STEPS = 110_000
# 97dbabd の A100 測定。音響は bf16 と reduce-overhead。ボコーダは 0.1625。
ACOUSTIC_SEC_PER_STEP = 0.1534
VOCODER_SEC_PER_STEP = 0.1625
CHUNK_MINUTES = 45
STRETCH_MINUTES = 45
ROOT = Path(__file__).resolve().parents[1]


def chunk_steps_for_minutes(sec_per_step: float, minutes: float = CHUNK_MINUTES) -> int:
    """コンパイルをコンテナごとに払うので、1 塊は 30〜60 分ぶんのステップにする。"""
    if sec_per_step <= 0 or minutes <= 0:
        raise ValueError("秒/ステップと分は正")
    return max(1, int(minutes * 60.0 / sec_per_step))


def allow_chunk(steps_done: int, chunk_steps: int, sec_per_step: float, cap: float = CAP_USD) -> bool:
    """次の塊を終えた費用が上限を超えるなら、その塊は始めない。"""
    return cost_usd(steps_done + chunk_steps, sec_per_step) <= cap


def load_ledger(path: Path) -> dict:
    if not path.exists():
        return {"spent_usd": 0.0, "stages": {}, "rate_usd_per_hour": RATE_USD_PER_HOUR, "cap_usd": CAP_USD}
    return json.loads(path.read_text(encoding="utf-8"))


def save_ledger(path: Path, ledger: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def record_chunk(
    path: Path,
    *,
    stage: int,
    steps_done: int,
    sec_per_step: float,
    spent_usd: float,
    wall_sec: float | None = None,
    billed: float | None = None,
) -> dict:
    ledger = load_ledger(path)
    ledger["spent_usd"] = spent_usd
    entry = {
        "steps_done": steps_done,
        "sec_per_step": sec_per_step,
    }
    if wall_sec is not None:
        entry["gpu_wall_sec"] = wall_sec
    if billed is not None:
        entry["billed_usd"] = billed
        ledger["billed_usd"] = float(ledger.get("billed_usd", 0.0)) + billed
    ledger.setdefault("stages", {})[str(stage)] = entry
    chunks = ledger.setdefault("chunks", [])
    chunks.append(
        {
            "stage": stage,
            "steps_done": steps_done,
            "gpu_wall_sec": wall_sec,
            "billed_usd": billed,
            "spent_usd": spent_usd,
        }
    )
    save_ledger(path, ledger)
    return ledger


def resume_step(ledger: dict, stage: int) -> int:
    entry = ledger.get("stages", {}).get(str(stage), {})
    return int(entry.get("steps_done", 0))


def finished_stages(ledger: dict) -> set[int]:
    done = set()
    for key, entry in ledger.get("stages", {}).items():
        if entry.get("passed"):
            done.add(int(key))
    return done


def next_stage(finished: set[int]) -> int | None:
    for stage in (1, 2, 3, 4, 5):
        if stage not in finished and stage_allowed(stage, finished):
            return stage
    return None


def mark_passed(path: Path, stage: int) -> dict:
    ledger = load_ledger(path)
    entry = ledger.setdefault("stages", {}).setdefault(str(stage), {"steps_done": 0})
    entry["passed"] = True
    save_ledger(path, ledger)
    return ledger


def run_preflight(*, require_lean: bool = True) -> None:
    """Lean のゲートと既知解答の試験が通るまで、本学習を始めない。"""
    commands = [
        [sys.executable, "-m", "unittest", "pipeline.tests.test_eval_known", "pipeline.tests.test_pipeline"],
    ]
    if require_lean:
        commands.append(["bash", "-lc", "cd formal && lake build"])
    for command in commands:
        completed = subprocess.run(command, cwd=ROOT, check=False)
        if completed.returncode != 0:
            raise RuntimeError("起動前の検査が落ちた: " + " ".join(command))
