"""DeepSeek の公式 API で教師データを作る。手元で実行し、生成の実行記録を隣に書く。

    DEEPSEEK_API_KEY=... python3 -m pipeline.llm.generate --plans /tmp/llm-plans.jsonl \
        --out /tmp/llm-teacher --llm-ledger /tmp/llm-ledger.json --model-version DeepSeek-V4.1-Flash-1214

鍵は環境変数からだけ読み、表示もファイルへの書き込みもしない。費用はピーク料金で数え、
支払う前に、生成の上限と曲プラン LLM の枠の残りを超えないかを見る。
途中で止まったら、同じコマンドで続きから作る。
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import http.client
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from pipeline.fsio import atomic_write_json, atomic_write_text
from pipeline.llm.estimate import LLM_STOP_USD
from pipeline.llm.hints import hint_for
from pipeline.llm.ingest import (
    API_MODEL,
    TEACHER_MODEL,
    TERMS_CHECKED_ON,
    TERMS_URL,
    api_model_ok,
    load_plans,
    parse_record,
    run_record_path,
)
from pipeline.manifest import sha256_file

ENDPOINT = "https://api.deepseek.com/chat/completions"
BRIEF = Path(__file__).resolve().parents[2] / "docs" / "llm-teacher-brief.md"
# 2027-01-01 に料金表で確かめた、百万トークンあたりのピーク料金（ドル）。半額の時間帯も高い方で数える。
USD_PER_M_MISS = 0.30
USD_PER_M_HIT = 0.006
USD_PER_M_OUTPUT = 1.20
PLANS_PER_FILE = 250
PLANS_PER_REQUEST = 5
MAX_TOKENS = 8000
WORKERS = 8
RETRIES = 4
RETRY_STATUS = {429, 500, 502, 503, 504}
# 教師の生成に使える合計。出力先を変えても、同じ記録で通算する。
TEACHER_CAP_USD = 6.0
SPEND_PATH = Path.home() / ".phonkgenerate" / "teacher-spend.json"
KEY_SHAPE = re.compile(r"[A-Za-z0-9_-]{8,200}")


class SpendLimit(RuntimeError):
    """次の依頼を送ると費用の上限を超える。"""


def api_key() -> str:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    # 改行などが混ざると、標準ライブラリの例外文に鍵が出る。値は出さずに止める。
    if not KEY_SHAPE.fullmatch(key):
        raise RuntimeError("環境変数 DEEPSEEK_API_KEY が無いか、形が正しくない")
    return key


def system_prompt() -> str:
    """指示書の本文のうち、手順の前まで。出力は JSON の形で受ける。"""
    brief = BRIEF.read_text(encoding="utf-8").split("\n## 手順")[0]
    return (
        brief
        + "\n## 今回の出力の形\n\n次の JSON だけを返す。items には、入力のプランを 1 つずつ入れる。\n"
        + '{"items":[{"plan_id":"...","requests":[{"style":"casual","text":"..."}],"lyrics":{"intro":["..."]}}]}\n'
    )


def usd_of(usage: dict) -> float:
    prompt = int(usage.get("prompt_tokens") or 0)
    details = usage.get("prompt_tokens_details") or usage
    hit = int(details.get("prompt_cache_hit_tokens") or 0)
    output = int(usage.get("completion_tokens") or 0)
    return ((prompt - hit) * USD_PER_M_MISS + hit * USD_PER_M_HIT + output * USD_PER_M_OUTPUT) / 1_000_000


def worst_usd(body: bytes) -> float:
    """1 回の依頼の上限。入力のトークン数は、送るバイト数より多くならない。"""
    return (len(body) * USD_PER_M_MISS + MAX_TOKENS * USD_PER_M_OUTPUT) / 1_000_000


def read_spend(path: Path = SPEND_PATH) -> dict | None:
    """これまでの生成費。取り置いたまま終わった分も数える。記録が無ければ None。"""
    if not path.exists():
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))
    return {"id": str(saved["id"]), "usd": float(saved["usd"]) + float(saved["held_usd"])}


def allowance(ledger_path: Path | None, spend_id: str) -> float:
    """生成費の通算がここを超えないようにする。台帳に足し済みの生成費は、二重に数えない。"""
    if ledger_path is None:
        return min(TEACHER_CAP_USD, LLM_STOP_USD)
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    booked = sum(
        float(item.get("billed_usd") or 0.0)
        for item in ledger.get("containers") or []
        if item.get("id") == f"api:{spend_id}"
    )
    others = float(ledger["spent_usd"]) - booked
    if not math.isfinite(others):
        raise RuntimeError("台帳の spent_usd が数ではない")
    return min(TEACHER_CAP_USD, LLM_STOP_USD - max(0.0, others))


@contextmanager
def only_one(path: Path):
    """支出の記録を、同時に 2 つの生成で書かない。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError("別の生成が動いている") from None
        yield


class Spend:
    """送る前に最大の額を取り置き、返ってきたら実際の額に直す。"""

    def __init__(self, path: Path, max_usd: float):
        self.path = path
        self.max_usd = max_usd
        saved = read_spend(path) or {"id": uuid.uuid4().hex, "usd": 0.0}
        # 取り込みで同じ支出を 2 回数えないための番号。
        self.id = saved["id"]
        self.used = saved["usd"]
        self.held = 0.0
        self.lock = threading.Lock()

    def _save(self) -> None:
        atomic_write_json(self.path, {"id": self.id, "usd": self.used, "held_usd": self.held})

    def hold(self, usd: float) -> None:
        with self.lock:
            if self.used + self.held + usd > self.max_usd:
                raise SpendLimit(
                    f"生成費の上限 {self.max_usd:.2f} ドルに達する。これまでの分 {self.used:.2f} ドル"
                )
            self.held += usd
            self._save()

    def settle(self, held: float, actual: float) -> None:
        with self.lock:
            self.held -= held
            self.used += actual
            self._save()


def _send(body: bytes, key: str) -> dict:
    request = urllib.request.Request(ENDPOINT, data=body, headers={"Content-Type": "application/json"})
    # 転送先には鍵を引き継がない。
    request.add_unredirected_header("Authorization", f"Bearer {key}")
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read().decode("utf-8"))


def request_batch(batch: list[tuple[str, dict]], *, key: str, spend: Spend, system: str, send=_send, sleep=time.sleep):
    """5 件ぶんを 1 回で頼む。戻り値は (受け取った項目, 応答のモデル名)。形が崩れた応答は空にする。"""
    user = "\n".join(
        json.dumps({"plan_id": plan_id, "plan": plan, "hint": hint_for(plan_id, plan)}, ensure_ascii=False)
        for plan_id, plan in batch
    )
    body = json.dumps(
        {
            "model": API_MODEL,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "thinking": {"type": "disabled"},
            "response_format": {"type": "json_object"},
            "temperature": 1.2,
            "max_tokens": MAX_TOKENS,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    worst = worst_usd(body)
    for attempt in range(RETRIES):
        spend.hold(worst)
        try:
            payload = send(body, key)
        except urllib.error.HTTPError as error:
            # 状態の番号だけを出す。4xx で断られた依頼には費用が掛からない。
            spend.settle(worst, worst if error.code >= 500 else 0.0)
            if error.code not in RETRY_STATUS or attempt + 1 == RETRIES:
                raise RuntimeError(f"DeepSeek API: HTTP {error.code}") from None
        except (OSError, http.client.HTTPException, ValueError):
            # 応答を受け取れないときは、課金されたかもしれないので最大の額で数える。
            spend.settle(worst, worst)
            if attempt + 1 == RETRIES:
                raise RuntimeError("DeepSeek API: 応答を受け取れない") from None
        else:
            usage = payload.get("usage")
            spend.settle(worst, usd_of(usage) if usage else worst)
            return _items(payload, {plan_id for plan_id, _plan in batch}), str(payload.get("model") or "")
        sleep(min(30.0, 2.0**attempt))
    raise RuntimeError("DeepSeek API: やり直しの回数を超えた")


def _items(payload: dict, wanted: set[str]) -> list[dict]:
    try:
        content = payload["choices"][0]["message"]["content"]
        items = json.loads(content)["items"]
    except (KeyError, IndexError, TypeError, ValueError):
        return []
    found = {}
    for item in items if isinstance(items, list) else []:
        plan_id = item.get("plan_id") if isinstance(item, dict) else None
        if isinstance(plan_id, str) and plan_id in wanted:
            try:
                # 対にならないサロゲートは書けない。その項目だけ捨てて、頼み直す。
                json.dumps(item, ensure_ascii=False).encode("utf-8")
            except UnicodeEncodeError:
                continue
            found[plan_id] = item
    return list(found.values())


def _done_ids(part: Path) -> set[str]:
    if not part.exists():
        return set()
    rows = (parse_record(line) for line in part.read_text(encoding="utf-8").split("\n") if line.strip())
    return {row["plan_id"] for row in rows if isinstance(row, dict)}


def generate_file(
    path: Path,
    plans: list[tuple[str, dict]],
    *,
    key: str,
    spend: Spend,
    system: str,
    model_version: str,
    send=_send,
) -> bool:
    """1 ファイルぶんを作る。済んでいれば False。"""
    hints = [hint_for(plan_id, plan) for plan_id, plan in plans]
    inputs = json.dumps([system, plans, hints], ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(inputs.encode("utf-8")).hexdigest()
    record_path = run_record_path(path)
    if path.exists() and record_path.exists():
        # 曲プランか指示を直したら、古い出力を使い回さない。
        if json.loads(record_path.read_text(encoding="utf-8")).get("input_sha256") != digest:
            raise RuntimeError(f"別の曲プランか指示から作った出力がある。--out を変える: {path.name}")
        return False
    part = path.with_name(f"{path.name}.{digest[:12]}.part")
    # 応答したモデル名は、続きから作るときのために残す。
    models_path = part.with_name(part.name + ".models")
    lock = threading.Lock()

    def run(batch):
        items, model = request_batch(batch, key=key, spend=spend, system=system, send=send)
        # 別のモデルが答えたら、教師データに混ぜない。
        if not api_model_ok(model):
            raise RuntimeError(f"応答のモデルが DeepSeek V4.1 Flash ではない: {model[:80]!r}")
        with lock:
            with models_path.open("a", encoding="utf-8") as handle:
                handle.write(model + "\n")
            with part.open("a", encoding="utf-8") as handle:
                handle.write("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items))

    # 抜けた分は、もう一度だけ頼む。
    for _ in range(2):
        done = _done_ids(part)
        left = [row for row in plans if row[0] not in done]
        batches = [left[index : index + PLANS_PER_REQUEST] for index in range(0, len(left), PLANS_PER_REQUEST)]
        with ThreadPoolExecutor(WORKERS) as pool:
            list(pool.map(run, batches))
    if not _done_ids(part):
        raise RuntimeError(f"1 件も受け取れない: {path.name}")
    atomic_write_text(path, part.read_text(encoding="utf-8"))
    atomic_write_json(
        record_path,
        {
            "model": API_MODEL,
            "route": "deepseek-official-api",
            "sha256": sha256_file(path),
            "input_sha256": digest,
            "terms": {"checked_on": TERMS_CHECKED_ON, "url": TERMS_URL},
            "version_at_check": model_version,
            "response_models": sorted(set(models_path.read_text(encoding="utf-8").split())),
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    )
    part.unlink()
    models_path.unlink()
    return True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="DeepSeek の公式 API で教師データを作る")
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    ledger = parser.add_mutually_exclusive_group(required=True)
    ledger.add_argument("--llm-ledger", type=Path, help="直前に取った曲プラン LLM の台帳")
    ledger.add_argument("--no-llm-ledger", action="store_true", help="台帳がまだ無いときだけ指定する")
    parser.add_argument("--model-version", required=True, help="生成する日に料金表で確かめた deepseek-flash の版名")
    parser.add_argument("--limit", type=int, help="先頭からこの件数だけ作る。試作に使う")
    args = parser.parse_args(argv)
    if not TEACHER_MODEL.fullmatch(args.model_version):
        raise RuntimeError("deepseek-flash の指す版が DeepSeek V4.1 Flash でなければ、生成しない")
    key = api_key()
    plans = list(load_plans(args.plans).items())[: args.limit]
    if not plans:
        raise RuntimeError("プランが無い")
    args.out.mkdir(parents=True, exist_ok=True)
    system = system_prompt()
    with only_one(SPEND_PATH):
        spend = Spend(SPEND_PATH, TEACHER_CAP_USD)
        spend.max_usd = allowance(args.llm_ledger, spend.id)
        for start in range(0, len(plans), PLANS_PER_FILE):
            chunk = plans[start : start + PLANS_PER_FILE]
            # 試作の短いファイルと、本番の 250 件のファイルを取り違えない。
            path = args.out / f"teacher-{start:05d}-{len(chunk):03d}.jsonl"
            try:
                made = generate_file(
                    path, chunk, key=key, spend=spend, system=system, model_version=args.model_version
                )
            except SpendLimit as error:
                print(error, file=sys.stderr)
                raise SystemExit(1) from None
            print(f"{path.name}: {'作成' if made else '作成済み'}。通算 {spend.used:.2f} ドル", flush=True)


if __name__ == "__main__":
    main()
