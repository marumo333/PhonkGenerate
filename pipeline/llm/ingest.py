"""教師が書いた JSONL を検査し、学習セットと評価セットに分ける。

教師は DeepSeek V4.1 Flash。出所は行の中の自己申告ではなく、生成を呼び出した側が
残す実行記録 `<ファイル名>.run.json` で確かめる。Claude、Gemini、Grok の出力は使わない。
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from pipeline.fsio import atomic_write_json
from pipeline.llm.dataset import eval_prompts, load_eval_items
from pipeline.llm.filters import filter_rows
from pipeline.manifest import sha256_file

# 版名を限る。蒸留版などは、重みのライセンスが違うことがある。
TEACHER_MODEL = re.compile(r"(deepseek-ai/)?deepseek-v4\.1-flash(-\d+)?", re.IGNORECASE)
# Grok Build のモデル選択は、点や区切りの違う名前を出すことがある。この経路でだけ受ける。
GROK_BUILD_MODEL = re.compile(r"(deepseek-ai/)?deepseek[- ]v4[.-]?1[- ]flash([- ]\d+)?", re.IGNORECASE)
# 公式 API は版を指定できず、この名前だけを受ける。公式 API の経路でだけ認める。
API_MODEL = "deepseek-flash"
TERMS_URL = "https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html"
TERMS_CHECKED_ON = "2027-01-01"
TEACHER_LICENSE = "MIT"
# 前のどれか 1 項目と同じ行がこの数以上ある項目は取り込まない。
COPIED_LINES = 4
TEACHER_ROUTES = ("modal-self-host", "deepseek-official-api", "grok-build")
# 外のサービスを通す経路は、規約を確かめた日と URL が要る。
ROUTES_WITH_TERMS = ("deepseek-official-api", "grok-build")
GROK_BUILD_TERMS_URL = "https://cursor.com/terms-of-service"
GROK_BUILD_TERMS_CHECKED_ON = "2027-01-02"
REQUEST_STYLES = {"casual", "vague", "detailed"}


def run_record_path(path: Path) -> Path:
    return path.with_name(path.name + ".run.json")


def write_grok_build_record(path: Path, model: str) -> dict:
    """Grok Build でモデルを固定して書いた JSONL の実行記録を残す。モデル名は選んだ人の申告になる。"""
    if not GROK_BUILD_MODEL.fullmatch(model):
        raise RuntimeError(f"教師のモデルが DeepSeek V4.1 Flash ではない: {model[:80]!r}")
    record = {
        "model": model,
        "route": "grok-build",
        "sha256": sha256_file(path),
        "terms": {"checked_on": GROK_BUILD_TERMS_CHECKED_ON, "url": GROK_BUILD_TERMS_URL},
    }
    atomic_write_json(run_record_path(path), record)
    return record


def check_run_record(path: Path) -> dict:
    """生成の実行記録を読む。無いか、中身と合わなければ取り込まない。"""
    record_path = run_record_path(path)
    if not record_path.is_file():
        raise RuntimeError(f"教師の実行記録が無い: {record_path.name}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    model = str(record.get("model") or "")
    via_api = record.get("route") == "deepseek-official-api"
    pattern = GROK_BUILD_MODEL if record.get("route") == "grok-build" else TEACHER_MODEL
    if not (pattern.fullmatch(model) or (via_api and model == API_MODEL)):
        raise RuntimeError(f"教師のモデルが DeepSeek V4.1 Flash ではない: {record_path.name}")
    if record.get("route") not in TEACHER_ROUTES:
        raise RuntimeError(f"教師の実行経路が分からない: {record_path.name}")
    terms = record.get("terms") or {}
    if record["route"] in ROUTES_WITH_TERMS and not (
        re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(terms.get("checked_on") or ""))
        and str(terms.get("url") or "").startswith("https://")
    ):
        raise RuntimeError(f"規約を確かめた日と URL が無い: {record_path.name}")
    if record.get("sha256") != sha256_file(path):
        raise RuntimeError(f"実行記録と教師ファイルの内容が違う: {path.name}")
    if via_api:
        answered = record.get("response_models")
        version = str(record.get("version_at_check") or "")
        if not TEACHER_MODEL.fullmatch(version):
            raise RuntimeError(f"生成の日に確かめた版が DeepSeek V4.1 Flash ではない: {record_path.name}")
        if not isinstance(answered, list) or not answered or not all(api_model_ok(str(name)) for name in answered):
            raise RuntimeError(f"応答のモデル名が DeepSeek V4.1 Flash ではない: {record_path.name}")
    return {
        "file": path.name,
        "model": model,
        "route": record["route"],
        "sha256": record["sha256"],
        "terms": terms or None,
        "version_at_check": record.get("version_at_check"),
    }


def api_model_ok(name: str) -> bool:
    """公式 API の応答に書かれたモデル名。"""
    return name == API_MODEL or bool(TEACHER_MODEL.fullmatch(name))


def load_plans(path: Path) -> dict[str, dict]:
    plans = {}
    # splitlines は、文字列の中の U+2028 などでも行を割る。
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        plans[row["plan_id"]] = row["plan"]
    return plans


def lyrics_text(plan: dict, lyrics: dict) -> str:
    lines = []
    for section in plan["sections"]:
        name = section["name"]
        section_lines = lyrics.get(name) or []
        lines.extend(section_lines)
    return "\n".join(lines)


def _well_formed(record) -> bool:
    """教師の 1 件の型。崩れた行は、取り込み全体を止めずに却下する。"""
    if not isinstance(record, dict) or not isinstance(record.get("plan_id"), str):
        return False
    requests = record.get("requests") or []
    lyrics = record.get("lyrics") or {}
    return (
        isinstance(requests, list)
        and all(
            isinstance(item, dict) and isinstance(item.get("text"), str) and isinstance(item.get("style"), str)
            for item in requests
        )
        and isinstance(lyrics, dict)
        and all(
            isinstance(lines, list) and all(isinstance(line, str) for line in lines) for lines in lyrics.values()
        )
    )


def parse_record(line: str):
    """JSON でない行は None。"""
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None


def records_to_pairs(plans: dict[str, dict], records: list[dict]) -> tuple[list[dict], list[dict]]:
    pairs = []
    rejected = []
    # 行ごとに、その行を使った取り込み済みの項目。
    used_by: dict[str, list[str]] = {}
    for record in records:
        if not _well_formed(record):
            rejected.append({"plan_id": None, "reasons": ["malformed-record"]})
            continue
        plan_id = record["plan_id"]
        if plan_id not in plans:
            rejected.append({"plan_id": plan_id, "reasons": ["unknown-plan"]})
            continue
        requests = record.get("requests") or []
        styles = {item.get("style") for item in requests}
        if not requests or not styles <= REQUEST_STYLES:
            rejected.append({"plan_id": plan_id, "reasons": ["request-style"]})
            continue
        plan = dict(plans[plan_id])
        lyrics = record.get("lyrics") or {}
        if plan.get("vocal"):
            missing = [section["name"] for section in plan["sections"] if section["name"] not in lyrics]
            if missing:
                rejected.append({"plan_id": plan_id, "reasons": ["lyrics-section-missing"]})
                continue
            plan["lyrics"] = lyrics_text(plan, lyrics)
            # 別々の項目と掛け声が 1 つずつ重なるのは許し、1 つの項目の歌詞をまとめて使い回した項目を落とす。
            lines = {line.strip() for line in plan["lyrics"].splitlines() if line.strip()}
            shared = Counter(other for line in lines for other in used_by.get(line, ()))
            if shared and max(shared.values()) >= COPIED_LINES:
                rejected.append({"plan_id": plan_id, "reasons": ["copied-lyrics"]})
                continue
            for line in lines:
                used_by.setdefault(line, []).append(plan_id)
        else:
            plan["lyrics"] = ""
        for item in requests:
            pairs.append({"plan_id": plan_id, "request": item["text"], "plan": plan, "style": item["style"]})
    return pairs, rejected


def ingest_teacher(
    root: Path,
    *,
    plans_path: Path,
    teacher_dir: Path,
    seed: int = 20270102,
    train_name: str = "train.jsonl",
    manifest_name: str = "manifest.json",
) -> dict:
    plans = load_plans(plans_path)
    records = []
    runs = []
    for path in sorted(teacher_dir.glob("*.jsonl")):
        runs.append(check_run_record(path))
        for line in path.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                records.append(parse_record(line))
    pairs, rejected = records_to_pairs(plans, records)
    kept, filter_rejected = filter_rows(pairs, root / "llm" / "reject-log.json")
    held = eval_prompts()
    train = [row for row in kept if row["request"] not in held]
    out = root / "llm"
    out.mkdir(parents=True, exist_ok=True)
    (out / train_name).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in train), encoding="utf-8")
    (out / "eval.json").write_text(json.dumps(load_eval_items(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "teacher": {
            "weights_license": TEACHER_LICENSE,
            "runs": runs,
        },
        "seed": seed,
        "plans": len(plans),
        "teacher_records": len(records),
        "train_pairs": len(train),
        "rejected": len(rejected) + len(filter_rejected),
        "eval_items": 100,
        "eval_disjoint": all(row["request"] not in held for row in train),
        "modal_teacher_default": False,
    }
    (out / manifest_name).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "ingest-reject.json").write_text(json.dumps(rejected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
