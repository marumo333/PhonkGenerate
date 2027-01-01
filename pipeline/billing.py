"""全コンテナの請求。呼び出し側の壁時計に、起動と縮小待ちを含める。

関数の中の時計は、画像取得と Python 開始前の起動を見ない。
外側は remote の待ち時間を測り、scaledown_window を足す。
上限は台帳と Modal の billing report の大きい方を使い、投影は 80 ドルで止める。
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from pipeline.cost import (
    RATE_USD_PER_HOUR,
    STOP_USD,
    billed_usd,
    container_rate_usd_per_hour,
)
from pipeline.production import load_ledger, save_ledger

# Modal の scaledown_window の下限。
SCALEDOWN_WINDOW_SEC = 2
APP_NAME = "phonkgenerate-train"
GPU_RATE = container_rate_usd_per_hour(gpu=True, cpu_cores=2.0, memory_mib=16384)
CPU_RATE_2_16 = container_rate_usd_per_hour(gpu=False, cpu_cores=2.0, memory_mib=16384)
CPU_RATE_2_8 = container_rate_usd_per_hour(gpu=False, cpu_cores=2.0, memory_mib=8192)
CPU_RATE_1_4 = container_rate_usd_per_hour(gpu=False, cpu_cores=1.0, memory_mib=4096)


def modal_call_id() -> str | None:
    try:
        import modal

        return modal.current_function_call_id()
    except Exception:
        return None


def conservative_spent(*, ledger_usd: float, modal_usd: float | None) -> float:
    if modal_usd is None:
        return float(ledger_usd)
    return max(float(ledger_usd), float(modal_usd))


def projected_allows_chunk(*, spent_usd: float, projected_chunk_usd: float, stop_usd: float = STOP_USD) -> bool:
    """次の塊を終えた投影が停止線に達するなら、その塊は始めない。"""
    return float(spent_usd) + float(projected_chunk_usd) < float(stop_usd)


def projected_next_chunk_usd(*, dry_run: bool) -> float:
    """次の GPU の塊と、続く CPU 評価の予約。起動と縮小を含む。"""
    if dry_run:
        gpu_sec = 180.0
        cpu_sec = 300.0
    else:
        gpu_sec = 45.0 * 60.0 + 180.0
        cpu_sec = 900.0
    return billed_usd(gpu_sec + SCALEDOWN_WINDOW_SEC, RATE_USD_PER_HOUR) + billed_usd(
        cpu_sec + SCALEDOWN_WINDOW_SEC, CPU_RATE_2_16
    )


def _recompute_spent(ledger: dict, *, stop_usd: float = STOP_USD) -> dict:
    containers = ledger.get("containers") or []
    container_usd = sum(float(item.get("billed_usd") or 0.0) for item in containers)
    ledger["containers"] = containers
    ledger["container_usd"] = container_usd
    ledger["spent_usd"] = conservative_spent(ledger_usd=container_usd, modal_usd=ledger.get("modal_usd"))
    ledger["billed_usd"] = ledger["spent_usd"]
    ledger["stop_usd"] = stop_usd
    return ledger


def record_remote_container(
    root: Path,
    *,
    name: str,
    kind: str,
    remote_wall_sec: float,
    rate_usd_per_hour: float,
    ledger_file: str = "ledger.json",
    stop_usd: float = STOP_USD,
) -> dict:
    """remote の待ち時間と縮小待ちを台帳へ足す。待ち時間は起動を含む。"""
    if remote_wall_sec < 0:
        raise ValueError("壁時計の秒は 0 以上")
    billed_sec = float(remote_wall_sec) + float(SCALEDOWN_WINDOW_SEC)
    billed = billed_usd(billed_sec, rate_usd_per_hour)
    path = root / "production" / ledger_file
    ledger = load_ledger(path)
    containers = ledger.setdefault("containers", [])
    containers.append(
        {
            "name": name,
            "kind": kind,
            "remote_wall_sec": float(remote_wall_sec),
            "scaledown_sec": SCALEDOWN_WINDOW_SEC,
            "billed_sec": billed_sec,
            "rate_usd_per_hour": rate_usd_per_hour,
            "billed_usd": billed,
        }
    )
    _recompute_spent(ledger, stop_usd=stop_usd)
    save_ledger(path, ledger)
    return {
        "name": name,
        "kind": kind,
        "remote_wall_sec": float(remote_wall_sec),
        "billed_usd": billed,
        "spent_usd": ledger["spent_usd"],
    }


def close_gpu_bill(root: Path, *, started: float, call_id: str | None, commit) -> dict:
    """commit まで含めて壁時計を測り、直前の塊の請求を書き直す。"""
    commit()
    wall = time.time() - started
    billed = billed_usd(wall)
    path = root / "production" / "ledger.json"
    ledger = load_ledger(path)
    chunks = ledger.get("chunks") or []
    if not chunks:
        raise RuntimeError("請求を閉じる塊が台帳に無い")
    previous = float(chunks[-1].get("billed_usd") or 0.0)
    chunks[-1]["gpu_wall_sec"] = wall
    chunks[-1]["billed_usd"] = billed
    chunks[-1]["function_call_id"] = call_id
    chunks[-1]["bill_closed_after_commit"] = True
    ledger["chunks"] = chunks
    if ledger.get("containers"):
        _recompute_spent(ledger)
    else:
        ledger["spent_usd"] = float(ledger.get("spent_usd", 0.0)) - previous + billed
        ledger["billed_usd"] = float(ledger.get("billed_usd", 0.0)) - previous + billed
    chunks[-1]["spent_usd"] = ledger["spent_usd"]
    save_ledger(path, ledger)
    return {"gpu_wall_sec": wall, "billed_usd": billed, "spent_usd": ledger["spent_usd"], "function_call_id": call_id}


def _row_matches_app(row, *, app_name: str, app_id: str | None) -> bool:
    description = str(getattr(row, "description", "") or "")
    object_id = str(getattr(row, "object_id", "") or "")
    if app_id and object_id == app_id:
        return True
    if app_name and app_name in description:
        return True
    if app_name and app_name in object_id:
        return True
    return False


def fetch_modal_app_cost(*, started: datetime, app_name: str = APP_NAME) -> dict:
    """このアプリの Modal 請求を足す。取れないときは modal_usd を空にする。"""
    report = {"modal_usd": None, "modal_report": None, "matched": 0}
    try:
        import modal

        workspace = modal.Workspace.from_context()
        end = datetime.now(timezone.utc) + timedelta(hours=1)
        rows = list(workspace.billing.report(start=started, end=end, resolution="h"))
        app_id = None
        try:
            app_id = modal.App.lookup(app_name).app_id
        except Exception:
            app_id = None
        serialized = []
        total = 0.0
        matched = 0
        for row in rows:
            item = {
                "object": getattr(row, "object_id", None) or getattr(row, "description", None),
                "description": getattr(row, "description", None),
                "cost": str(getattr(row, "cost", "")),
                "interval": str(getattr(row, "interval_start", "")),
            }
            serialized.append(item)
            if _row_matches_app(row, app_name=app_name, app_id=app_id):
                matched += 1
                total += float(getattr(row, "cost", 0.0) or 0.0)
        report["modal_report"] = serialized
        report["matched"] = matched
        if matched:
            report["modal_usd"] = total
    except Exception as error:
        report["modal_error"] = f"{type(error).__name__}: {error}"
    return report


def refresh_conservative_budget(root: Path, *, started: datetime, dry_run: bool) -> dict:
    """塊の前に、台帳と Modal の請求の大きい方で投影を見る。"""
    path = root / "production" / "ledger.json"
    ledger = load_ledger(path)
    fetched = fetch_modal_app_cost(started=started)
    if fetched.get("modal_usd") is not None:
        ledger["modal_usd"] = float(fetched["modal_usd"])
    _recompute_spent(ledger)
    save_ledger(path, ledger)
    projected = projected_next_chunk_usd(dry_run=dry_run)
    spent = float(ledger.get("spent_usd") or 0.0)
    allow = projected_allows_chunk(spent_usd=spent, projected_chunk_usd=projected)
    return {
        "allow": allow,
        "spent_usd": spent,
        "container_usd": ledger.get("container_usd", 0.0),
        "modal_usd": ledger.get("modal_usd"),
        "projected_chunk_usd": projected,
        "projected_usd": spent + projected,
        "stop_usd": STOP_USD,
        "modal_error": fetched.get("modal_error"),
        "matched": fetched.get("matched", 0),
    }


def write_run_summary(root: Path, payload: dict) -> Path:
    dest = root / "production" / "run-summary.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dest


def reconcile_modal_billing(root: Path, *, started: datetime) -> dict:
    """Modal の usage と台帳の請求を並べる。時間単位の報告なので、短い実行はずれる。"""
    ledger = load_ledger(root / "production" / "ledger.json")
    fetched = fetch_modal_app_cost(started=started)
    report = {
        "ledger_billed_usd": ledger.get("billed_usd", ledger.get("spent_usd")),
        "ledger_container_usd": ledger.get("container_usd"),
        "ledger_wall_sec": sum(float(item.get("billed_sec") or 0.0) for item in ledger.get("containers") or []),
        "gpu_chunk_wall_sec": sum(float(chunk.get("gpu_wall_sec") or 0.0) for chunk in ledger.get("chunks") or []),
        "modal_usd": fetched.get("modal_usd"),
        "modal_report": fetched.get("modal_report"),
        "matched": fetched.get("matched", 0),
        "note": "Modal の billing report は時間単位。反映まで数分かかることがある。上限は台帳と報告の大きい方を使い、投影は 80 ドルで止める。",
    }
    if fetched.get("modal_error"):
        report["modal_error"] = fetched["modal_error"]
    dest = root / "production" / "billing-reconcile.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
