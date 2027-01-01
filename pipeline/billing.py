"""GPU の請求時間。関数の入口から、Volume への書き込みが終わるまでを数える。

画像の取得と、Python が始まる前のコンテナ起動は、この時計に入らない。
乾式実行では Modal の billing report と突き合わせる。
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from pipeline.cost import billed_usd
from pipeline.production import load_ledger, save_ledger


def modal_call_id() -> str | None:
    try:
        import modal

        return modal.current_function_call_id()
    except Exception:
        return None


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
    ledger["spent_usd"] = float(ledger.get("spent_usd", 0.0)) - previous + billed
    ledger["billed_usd"] = float(ledger.get("billed_usd", 0.0)) - previous + billed
    chunks[-1]["spent_usd"] = ledger["spent_usd"]
    save_ledger(path, ledger)
    return {"gpu_wall_sec": wall, "billed_usd": billed, "spent_usd": ledger["spent_usd"], "function_call_id": call_id}


def reconcile_modal_billing(root: Path, *, started: datetime) -> dict:
    """Modal の usage と台帳の請求を並べる。時間単位の報告なので、短い実行はずれる。"""
    ledger = load_ledger(root / "production" / "ledger.json")
    report = {
        "ledger_billed_usd": ledger.get("billed_usd", ledger.get("spent_usd")),
        "ledger_wall_sec": sum(float(chunk.get("gpu_wall_sec") or 0.0) for chunk in ledger.get("chunks") or []),
        "modal_report": None,
        "note": "Modal の billing report は時間単位。反映まで数分かかることがある。画像取得は関数の時計に入らない。",
    }
    try:
        import modal

        workspace = modal.Workspace.from_context()
        end = datetime.now(timezone.utc) + timedelta(hours=1)
        rows = workspace.billing.report(start=started, end=end, resolution="h")
        report["modal_report"] = [
            {
                "object": getattr(row, "object_id", None) or getattr(row, "description", None),
                "cost": str(getattr(row, "cost", "")),
                "interval": str(getattr(row, "interval_start", "")),
            }
            for row in rows
        ]
    except Exception as error:
        report["modal_error"] = f"{type(error).__name__}: {error}"
    dest = root / "production" / "billing-reconcile.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
