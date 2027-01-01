"""全コンテナの請求と、支払いの前の判定。

費用の台帳は外側の CPU だけが書く。遠隔呼び出しの前に、制限時間いっぱいの費用を
予約として書き、終わったら実際の待ち時間に直す。途中で落ちても予約が残るので、
支出は少なく出ない。待ち時間は、起動と画像の取得を含む。

始める条件は 2 つ。見込みを足して停止線に届かないことと、制限時間いっぱい走っても
上限を超えないこと。支出は、台帳の合計に「Modal の請求が台帳を上回った分」を足して見る。
この差額は下げないので、請求の反映が遅れても、新しい予約は必ず上に積まれる。

台帳は全体を書き直し、2 つの枠は同じ請求を分け合うので、課金する外側は、音声と
曲プラン LLM を合わせて同時に 1 つだけにする。
"""
from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from pipeline.cost import CAP_USD, STOP_USD, billed_usd, container_rate_usd_per_hour
from pipeline.fsio import atomic_write_json
from pipeline.production import load_ledger, save_ledger

# Modal の scaledown_window の下限。
SCALEDOWN_WINDOW_SEC = 2
APP_NAME = "phonkgenerate-train"
# この日より前にこのアプリの支出は無い。請求の照会はここから今までを足す。
BUDGET_START = datetime(2027, 1, 1, tzinfo=timezone.utc)
AUDIO_LEDGER = "ledger.json"
LLM_LEDGER = "llm-ledger.json"
CPU_RATE_2_16 = container_rate_usd_per_hour(gpu=False, cpu_cores=2.0, memory_mib=16384)
CPU_RATE_2_8 = container_rate_usd_per_hour(gpu=False, cpu_cores=2.0, memory_mib=8192)
CPU_RATE_1_4 = container_rate_usd_per_hour(gpu=False, cpu_cores=1.0, memory_mib=4096)


class BudgetExceeded(RuntimeError):
    """停止線か上限に達するので、次の呼び出しを始めない。"""


class ConcurrentRun(RuntimeError):
    """別の外側の予約が生きているので、台帳に書かない。"""


# 予約は、制限時間にこの余裕を足した時刻まで生きているとみなす。
RESERVATION_GRACE_SEC = 300


def _run_owner() -> str:
    """外側の呼び出しの id。Modal が中断して同じ呼び出しをやり直しても変わらない。"""
    try:
        import modal

        call_id = modal.current_function_call_id()
    except Exception:
        call_id = None
    return call_id or uuid.uuid4().hex


def conservative_spent(*, ledger_usd: float, modal_usd: float | None) -> float:
    if modal_usd is None:
        return float(ledger_usd)
    return max(float(ledger_usd), float(modal_usd))


def projected_allows_chunk(*, spent_usd: float, projected_chunk_usd: float, stop_usd: float = STOP_USD) -> bool:
    """次の塊を終えた投影が停止線に達するなら、その塊は始めない。"""
    return float(spent_usd) + float(projected_chunk_usd) < float(stop_usd)


def _container_usd(ledger: dict) -> float:
    return sum(float(item.get("billed_usd") or 0.0) for item in ledger.get("containers") or [])


def _api_usd(ledger: dict) -> float:
    return sum(float(item.get("billed_usd") or 0.0) for item in ledger.get("containers") or [] if item.get("kind") == "api")


def _booked_usd(ledger: dict) -> float:
    """台帳に載せた Modal の額。予約は制限時間いっぱいで数える。外の API の支出は入れない。"""
    return _container_usd(ledger) - _api_usd(ledger) + float(ledger.get("legacy_usd") or 0.0)


def _recompute_spent(ledger: dict, *, stop_usd: float = STOP_USD) -> dict:
    ledger["containers"] = ledger.get("containers") or []
    container_usd = _container_usd(ledger)
    # 以前の形の台帳にある支出は、下げない。
    legacy = float(ledger.get("legacy_usd") or 0.0)
    ledger["container_usd"] = container_usd
    booked = container_usd + legacy + float(ledger.get("untracked_usd") or 0.0)
    modal = ledger.get("modal_usd")
    # Modal の請求に、外の API の支出は含まれない。
    if modal is not None:
        modal = float(modal) + _api_usd(ledger)
    ledger["spent_usd"] = conservative_spent(ledger_usd=booked, modal_usd=modal)
    ledger["billed_usd"] = ledger["spent_usd"]
    ledger["stop_usd"] = stop_usd
    return ledger


def load_cost_ledger(path: Path) -> dict:
    ledger = load_ledger(path)
    if "containers" not in ledger and "legacy_usd" not in ledger:
        ledger["legacy_usd"] = float(ledger.get("spent_usd") or 0.0)
    return ledger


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


def fetch_modal_app_cost(*, started: datetime = BUDGET_START, app_name: str = APP_NAME) -> dict:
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
            if _row_matches_app(row, app_name=app_name, app_id=app_id):
                # 他のアプリの名前と費用は記録に残さない。
                serialized.append(item)
                matched += 1
                total += float(getattr(row, "cost", 0.0) or 0.0)
        report["modal_report"] = serialized
        report["matched"] = matched
        if matched:
            report["modal_usd"] = total
    except Exception as error:
        report["modal_error"] = f"{type(error).__name__}: {error}"
    return report


class Budget:
    """1 つの費用の枠。音声は 85 ドル、曲プラン LLM は 15 ドル。

    2 つの枠は同じ Modal アプリを使うので、請求の合計からもう一方の台帳の分を引く。
    """

    def __init__(
        self,
        root: Path,
        *,
        ledger_file: str = AUDIO_LEDGER,
        stop_usd: float = STOP_USD,
        cap_usd: float = CAP_USD,
        reload=lambda: None,
        commit=lambda: None,
        fetch=fetch_modal_app_cost,
        clock=time.time,
    ):
        self.root = Path(root)
        self.ledger_file = ledger_file
        self.other_file = LLM_LEDGER if ledger_file == AUDIO_LEDGER else AUDIO_LEDGER
        self.stop_usd = stop_usd
        self.cap_usd = cap_usd
        self.reload = reload
        self.commit = commit
        self.fetch = fetch
        self.clock = clock
        self.owner = _run_owner()
        # 曲プラン LLM の枠で、始める前からあった差額。音声の枠が持つ。
        self._earlier_gap: float | None = None
        self._last_tick = clock()

    @property
    def path(self) -> Path:
        return self.root / "production" / self.ledger_file

    def _save(self, ledger: dict) -> None:
        _recompute_spent(ledger, stop_usd=self.stop_usd)
        save_ledger(self.path, ledger)
        self.commit()

    def status(self) -> dict:
        """台帳と Modal の請求を読み直す。Modal の値は下げない。"""
        # 請求の照会は時間がかかるので、先に済ませてから台帳を読む。
        fetched = self.fetch()
        self.reload()
        ledger = load_cost_ledger(self.path)
        if fetched.get("modal_usd") is not None:
            theirs = load_cost_ledger(self.root / "production" / self.other_file)
            # もう一方の台帳に載った分を引いた、この枠の請求。
            invoice = float(fetched["modal_usd"]) - _booked_usd(theirs)
            booked = _booked_usd(ledger)
            known = float(ledger.get("untracked_usd") or 0.0)
            if self.ledger_file == LLM_LEDGER:
                # どちらの台帳にも無い請求は音声が持つ。LLM には実行中に増えた分だけを足す。
                if self._earlier_gap is None:
                    self._earlier_gap = max(0.0, invoice - booked - known)
                invoice -= self._earlier_gap
            ledger["untracked_usd"] = max(known, invoice - booked)
            # ここには請求から出した値だけを残す。予約の額は混ぜない。
            ledger["modal_usd"] = max(float(ledger.get("modal_usd") or 0.0), invoice)
        self._save(ledger)
        status = {
            "spent_usd": ledger["spent_usd"],
            "container_usd": ledger["container_usd"],
            "modal_usd": ledger.get("modal_usd"),
            "stop_usd": self.stop_usd,
            "cap_usd": self.cap_usd,
            "matched": fetched.get("matched", 0),
            "modal_error": fetched.get("modal_error"),
        }
        if fetched.get("modal_usd") is None:
            status["billing_warning"] = "Modal の請求が読めないので、台帳だけで判定している"
            print(f"[費用] {status['billing_warning']}", flush=True)
        return status

    def allows(self, spent_usd: float, *, rate: float, expected_sec: float, timeout_sec: float) -> bool:
        expected = billed_usd(expected_sec + SCALEDOWN_WINDOW_SEC, rate)
        worst = billed_usd(timeout_sec + SCALEDOWN_WINDOW_SEC, rate)
        return (
            projected_allows_chunk(spent_usd=spent_usd, projected_chunk_usd=expected, stop_usd=self.stop_usd)
            and spent_usd + worst <= self.cap_usd
        )

    def reserve(self, name: str, kind: str, *, rate: float, timeout_sec: float, expected_sec: float | None = None) -> str:
        """始められるなら、制限時間いっぱいの費用を予約して commit する。"""
        expected_sec = timeout_sec if expected_sec is None else expected_sec
        status = self.status()
        spent = float(status["spent_usd"])
        if not self.allows(spent, rate=rate, expected_sec=expected_sec, timeout_sec=timeout_sec):
            raise BudgetExceeded(
                f"{name} を始めると停止線 {self.stop_usd} ドルか上限 {self.cap_usd} ドルに達する。支出 {spent:.2f} ドル"
            )
        entry_id = uuid.uuid4().hex
        ledger = load_cost_ledger(self.path)
        now = self.clock()
        theirs = load_cost_ledger(self.root / "production" / self.other_file)
        for item in [*(ledger.get("containers") or []), *(theirs.get("containers") or [])]:
            if item.get("status") != "reserved" or item.get("owner") in {None, self.owner}:
                continue
            if float(item.get("expires_at") or 0.0) > now:
                until = datetime.fromtimestamp(float(item["expires_at"]), timezone.utc).strftime("%H:%M UTC")
                raise ConcurrentRun(
                    f"別の実行が {item.get('name')} を予約している。終わるのを待つ（止まっていれば {until} に解ける）"
                )
        ledger.setdefault("containers", []).append(
            {
                "id": entry_id,
                "name": name,
                "kind": kind,
                "status": "reserved",
                "owner": self.owner,
                "expires_at": now + timeout_sec + RESERVATION_GRACE_SEC,
                "rate_usd_per_hour": rate,
                "billed_usd": billed_usd(timeout_sec + SCALEDOWN_WINDOW_SEC, rate),
            }
        )
        self._save(ledger)
        return entry_id

    def settle(self, entry_id: str, remote_wall_sec: float) -> None:
        self.reload()
        ledger = load_cost_ledger(self.path)
        for item in ledger.get("containers") or []:
            if item.get("id") == entry_id:
                billed_sec = float(remote_wall_sec) + SCALEDOWN_WINDOW_SEC
                item.update(
                    {
                        "status": "done",
                        "remote_wall_sec": float(remote_wall_sec),
                        "billed_sec": billed_sec,
                        "billed_usd": billed_usd(billed_sec, float(item["rate_usd_per_hour"])),
                    }
                )
                break
        else:
            raise RuntimeError("予約が台帳に無い")
        self._save(ledger)

    def record_api(self, spend_id: str, usd: float) -> None:
        """Modal の外で払った API の費用を、上限の判定に入れる。同じ番号は大きい方に直す。"""
        self.reload()
        ledger = load_cost_ledger(self.path)
        containers = ledger.setdefault("containers", [])
        entry_id = f"api:{spend_id}"
        entry = next((item for item in containers if item.get("id") == entry_id), None)
        if entry is None:
            entry = {"id": entry_id, "name": "teacher_api", "kind": "api", "status": "done", "billed_usd": 0.0}
            containers.append(entry)
        entry["billed_usd"] = max(float(entry["billed_usd"]), float(usd))
        self._save(ledger)

    def run(self, name: str, kind: str, *, rate: float, timeout_sec: float, call, expected_sec: float | None = None):
        """予約してから呼び、失敗しても実際の待ち時間を記録する。"""
        entry_id = self.reserve(name, kind, rate=rate, timeout_sec=timeout_sec, expected_sec=expected_sec)
        started = self.clock()
        try:
            return call()
        finally:
            self.settle(entry_id, self.clock() - started)

    def tick(self, name: str, *, rate: float = CPU_RATE_1_4) -> None:
        """外側のコンテナ自身の時間を、前に記録した分から足す。"""
        now = self.clock()
        elapsed = max(0.0, now - self._last_tick)
        self._last_tick = now
        self.reload()
        ledger = load_cost_ledger(self.path)
        containers = ledger.setdefault("containers", [])
        entry = next((item for item in containers if item.get("id") == f"outer:{name}"), None)
        if entry is None:
            entry = {"id": f"outer:{name}", "name": name, "kind": "cpu", "status": "done", "billed_sec": float(SCALEDOWN_WINDOW_SEC)}
            containers.append(entry)
        entry["billed_sec"] += elapsed
        entry["rate_usd_per_hour"] = rate
        entry["billed_usd"] = billed_usd(entry["billed_sec"], rate)
        self._save(ledger)


def write_run_summary(root: Path, payload: dict) -> Path:
    dest = root / "production" / "run-summary.json"
    atomic_write_json(dest, payload)
    return dest


def reconcile_modal_billing(root: Path, *, fetch=fetch_modal_app_cost) -> dict:
    """Modal の利用量と台帳の請求を並べる。時間単位の報告なので、短い実行はずれる。"""
    ledger = load_ledger(root / "production" / AUDIO_LEDGER)
    fetched = fetch()
    report = {
        "ledger_billed_usd": ledger.get("billed_usd", ledger.get("spent_usd")),
        "ledger_container_usd": ledger.get("container_usd"),
        "ledger_wall_sec": sum(float(item.get("billed_sec") or 0.0) for item in ledger.get("containers") or []),
        "modal_usd": fetched.get("modal_usd"),
        "modal_report": fetched.get("modal_report"),
        "matched": fetched.get("matched", 0),
        "note": "Modal の請求報告は時間単位。反映まで数分かかることがある。上限は台帳の合計に報告が上回った分を足して使い、投影は 80 ドルで止める。",
    }
    if fetched.get("modal_error"):
        report["modal_error"] = fetched["modal_error"]
    atomic_write_json(root / "production" / "billing-reconcile.json", report)
    return report
