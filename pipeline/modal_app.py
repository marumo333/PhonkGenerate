"""Modal 上の入口。このファイルを import しても、ジョブは起動しない。

実行するときだけ、手元で次を叩く。

    modal run pipeline/modal_app.py --action stage1-smoke

Freesound を取る prepare-stage1 は、Modal Secret `freesound` を読む。

本学習は A100。起動の前に、手元で Lean と既知解答の試験を通す。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import modal

from pipeline.billing import SCALEDOWN_WINDOW_SEC

# 支払いの前の予約は、この制限時間いっぱいの費用で見る。関数の timeout と同じ値にする。
GPU_CHUNK_TIMEOUT = 3600
PREPARE_TIMEOUT = 14400
EVALUATE_TIMEOUT = 7200
CPU_TIMEOUT = 1800
BENCH_TIMEOUT = 1800
LLM_LORA_TIMEOUT = 2700
LLM_EVAL_TIMEOUT = 1800
# 見込みの秒。停止線の投影に使う。
CHUNK_EXPECTED_SEC = 45 * 60 + 180
DRY_CHUNK_EXPECTED_SEC = 600


def _teacher_jsonl_name(name: str) -> str:
    """教師ファイルは、ディレクトリを含まない JSONL 名だけを受ける。"""
    base = Path(name).name
    if base != name or not base.endswith(".jsonl"):
        raise RuntimeError("教師ファイル名が不正")
    return base


app = modal.App("phonkgenerate-train")
image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("ffmpeg", "g++")
    .pip_install(
        "torch==2.16.0",
        "safetensors==0.7.0",
        "transformers==4.57.6",
        "huggingface-hub==0.36.0",
        "tokenizers==0.22.1",
    )
    .pip_install_from_requirements("requirements.txt")
    .add_local_python_source("pipeline")
    # add_local_python_source は .py だけを載せる。スキーマと評価セットは明示する。
    .add_local_file("pipeline/song_plan_schema.json", "/root/pipeline/song_plan_schema.json")
    .add_local_file("pipeline/llm/testset_box30.json", "/root/pipeline/llm/testset_box30.json")
    .add_local_file("pipeline/llm/testset_extra70.json", "/root/pipeline/llm/testset_extra70.json")
    .add_local_file("pipeline/llm/ng_words.json", "/root/pipeline/llm/ng_words.json")
    .add_local_file("pipeline/llm/blocklist_ngrams.json", "/root/pipeline/llm/blocklist_ngrams.json")
    .add_local_file("pipeline/eval_phrases.json", "/root/pipeline/eval_phrases.json")
)
commercial = modal.Volume.from_name("phonkgenerate-commercial", create_if_missing=True)
# 非商用の Volume。段階 1 では使わない。PDMX の J-POP 候補を置くときに使う。
noncommercial = modal.Volume.from_name("phonkgenerate-noncommercial", create_if_missing=True)
# 利用者が Modal に作る。中のキー名は FREESOUND_API_KEY。
freesound_secret = modal.Secret.from_name("freesound")


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=2.0,
    memory=16384,
    timeout=7200,
    volumes={"/data": commercial, "/nc": noncommercial},
    secrets=[freesound_secret],
)
def prepare_stage1() -> dict:
    from pipeline.download import download_stage1

    commercial.reload()
    noncommercial.reload()
    manifest = download_stage1(Path("/data"), noncommercial_root=Path("/nc"))
    noncommercial.commit()
    commercial.commit()
    downloaded = [
        item
        for item in manifest["items"]
        if item.get("stage") == 1 and item.get("status") == "downloaded" and item.get("split") == "commercial"
    ]
    labeled = [item for item in downloaded if item.get("rhythm_judge") and item.get("ref_bpm")]
    return {
        "items": len(manifest["items"]),
        "stage1_commercial": len(downloaded),
        "stage1_labeled": len(labeled),
    }


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=2.0,
    memory=16384,
    timeout=1800,
    volumes={"/data": commercial},
)
def stage1_smoke() -> dict:
    from pipeline.stage1 import smoke

    commercial.reload()
    report = smoke(Path("/data/stage1"))
    commercial.commit()
    return report


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=2.0,
    memory=16384,
    timeout=1800,
    volumes={"/data": commercial},
)
def stage1_train(steps: int = 20) -> dict:
    """商用 Volume にある段階 1 の取得済み音声で学習する。非商用 Volume は見ない。"""
    import json

    from pipeline.rights import assert_commercial_clean
    from pipeline.stage1 import train_stage1

    commercial.reload()
    root = Path("/data")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    items = [
        item
        for item in manifest["items"]
        if item.get("status") == "downloaded" and item.get("stage") == 1 and item.get("split") == "commercial"
    ]
    assert_commercial_clean(items)
    paths = [root / item["path"] for item in items]
    if not paths:
        raise RuntimeError("段階 1 の商用音声が無い。先に prepare-stage1 を実行する。")
    report = train_stage1(paths, root / "commercial" / "stage1", steps=steps, manifest_items=items)
    commercial.commit()
    return report


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    gpu="A100",
    cpu=2.0,
    memory=16384,
    timeout=GPU_CHUNK_TIMEOUT,
    volumes={"/data": commercial},
)
def train_stage1_chunk_a100() -> dict:
    """内側。格子を読み、GPU の学習だけを行う。評価はしない。費用は外側が記録する。"""
    import time

    from pipeline.train_production import train_stage1_chunk

    commercial.reload()
    report = train_stage1_chunk(Path("/data"), container_started=time.time())
    commercial.commit()
    return report


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=2.0,
    memory=16384,
    timeout=CPU_TIMEOUT,
    volumes={"/data": commercial},
)
def stage1_cpu_prepare(dry_run: bool = False) -> dict:
    from pipeline.train_production import cache_stage1_grids

    commercial.reload()
    grid = cache_stage1_grids(Path("/data"), dry_run=dry_run)
    commercial.commit()
    return {"grids": str(grid)}


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=2.0,
    memory=16384,
    timeout=CPU_TIMEOUT,
    volumes={"/data": commercial},
)
def stage1_cpu_calibrate() -> dict:
    from pipeline.train_production import calibrate_stage1_once

    commercial.reload()
    calibration = calibrate_stage1_once(Path("/data"))
    commercial.commit()
    return {"passed": calibration.get("passed"), "judged": calibration.get("judged"), "role": "judge-calibration"}


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=2.0,
    memory=8192,
    timeout=CPU_TIMEOUT,
    volumes={"/data": commercial},
)
def stage1_cpu_evaluate() -> dict:
    """生成音声がまだ無いので、合格は付けない。参照校正はやり直さない。"""
    commercial.reload()
    generated = Path("/data/train/stage1/generated")
    has_audio = generated.exists() and any(generated.glob("*.wav"))
    return {"generated_audio": has_audio, "generated_ok": False}


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=1.0,
    memory=4096,
    timeout=86400,
    volumes={"/data": commercial},
)
def orchestrate_stage1(max_chunks: int = 20) -> dict:
    """外側。CPU で校正し、A100 の塊を起動する。呼び出しの前に費用を予約する。"""
    from pipeline.billing import CPU_RATE_2_8, CPU_RATE_2_16, BudgetExceeded, write_run_summary
    from pipeline.cost import gpu_hour_rate
    from pipeline.orchestrate import decide_after_chunk

    root = Path("/data")
    budget = _budget()
    chunks = []
    grids = calibration = None
    decision = "continue"
    try:
        grids = budget.run(
            "stage1_cpu_prepare", "cpu", rate=CPU_RATE_2_16, timeout_sec=CPU_TIMEOUT, call=stage1_cpu_prepare.remote
        )
        calibration = budget.run(
            "stage1_cpu_calibrate", "cpu", rate=CPU_RATE_2_16, timeout_sec=CPU_TIMEOUT, call=stage1_cpu_calibrate.remote
        )
        for index in range(max_chunks):
            budget.tick("orchestrate_stage1")
            chunks.append(
                budget.run(
                    "train_stage1_chunk_a100",
                    "gpu",
                    rate=gpu_hour_rate("A100-40GB"),
                    timeout_sec=GPU_CHUNK_TIMEOUT,
                    expected_sec=CHUNK_EXPECTED_SEC,
                    call=train_stage1_chunk_a100.remote,
                )
            )
            generated = budget.run(
                "stage1_cpu_evaluate", "cpu", rate=CPU_RATE_2_8, timeout_sec=CPU_TIMEOUT, call=stage1_cpu_evaluate.remote
            )
            decision = decide_after_chunk(
                spent_usd=float(budget.status()["spent_usd"]),
                generated_audio=bool(generated.get("generated_audio")),
                generated_ok=bool(generated.get("generated_ok")),
                chunks_done=index + 1,
                max_chunks=max_chunks,
            )
            if decision != "continue":
                break
    except BudgetExceeded as error:
        print(f"[費用] {error}", flush=True)
        decision = "stop"
    finally:
        budget.tick("orchestrate_stage1")
    summary = {
        "decision": decision,
        "chunks": chunks,
        "grids": grids,
        "calibration": calibration,
        "passed": decision == "pass",
        "status": "finished",
    }
    commercial.reload()
    write_run_summary(root, summary)
    commercial.commit()
    return summary


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    gpu="A100",
    cpu=2.0,
    memory=16384,
    timeout=GPU_CHUNK_TIMEOUT,
    volumes={"/data": commercial},
)
def train_vocoder_chunk_a100(dry_run: bool = False) -> dict:
    import time

    from pipeline.train_production import train_vocoder_production

    commercial.reload()
    report = train_vocoder_production(
        Path("/data"), steps=2 if dry_run else None, container_started=time.time(), dry_run=dry_run
    )
    commercial.commit()
    return report


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=2.0,
    memory=8192,
    timeout=CPU_TIMEOUT,
    volumes={"/data": commercial},
)
def vocoder_cpu_evaluate(dry_run: bool = False) -> dict:
    """ボコーダの塊のあと。歌唱の合格線は、まだ生成歌声が無いので見ない。"""
    from pipeline.cost import STOP_USD
    from pipeline.paths import cost_ledger_path, progress_path
    from pipeline.production import VOCODER_MAX_STEPS, load_ledger, load_progress

    commercial.reload()
    progress = load_progress(progress_path(Path("/data"), dry_run=dry_run))
    steps = int((progress.get("vocoder") or {}).get("steps_done", 0))
    spent = float(load_ledger(cost_ledger_path(Path("/data"))).get("spent_usd", 0.0))
    decision = "stop" if spent >= STOP_USD or steps >= VOCODER_MAX_STEPS else "continue"
    return {
        "decision": decision,
        "steps_done": steps,
        "spent_usd": spent,
        "pitch": "生成歌声が無いので未測定",
        "cer": "whisper-large-v3-turbo は、乾いた歌声が出てから使う",
        "rhythm": "ボコーダ単体では段階の合格にしない",
    }


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=1.0,
    memory=4096,
    timeout=86400,
    volumes={"/data": commercial},
)
def orchestrate_vocoder() -> dict:
    from pipeline.billing import CPU_RATE_2_8, BudgetExceeded, write_run_summary
    from pipeline.cost import gpu_hour_rate

    root = Path("/data")
    budget = _budget()
    chunks = []
    decision = "continue"
    evaluation = {}
    try:
        while decision == "continue":
            budget.tick("orchestrate_vocoder")
            chunk = budget.run(
                "train_vocoder_chunk_a100",
                "gpu",
                rate=gpu_hour_rate("A100-40GB"),
                timeout_sec=GPU_CHUNK_TIMEOUT,
                expected_sec=CHUNK_EXPECTED_SEC,
                call=train_vocoder_chunk_a100.remote,
            )
            chunks.append(chunk)
            evaluation = budget.run(
                "vocoder_cpu_evaluate", "cpu", rate=CPU_RATE_2_8, timeout_sec=CPU_TIMEOUT, call=vocoder_cpu_evaluate.remote
            )
            decision = evaluation["decision"]
            if chunk.get("stopped") == "max-steps":
                decision = "stop"
    except BudgetExceeded as error:
        print(f"[費用] {error}", flush=True)
        decision = "stop"
    finally:
        budget.tick("orchestrate_vocoder")
    summary = {"decision": decision, "chunks": chunks, "evaluation": evaluation, "status": "finished"}
    commercial.reload()
    write_run_summary(root, summary)
    commercial.commit()
    return summary


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=2.0,
    memory=16384,
    timeout=7200,
    volumes={"/data": commercial},
)
def prepare_acoustic_data() -> dict:
    """自作楽譜を書き、つくよみちゃん音源があればレンダリングする。足りないものは返す。"""
    from pipeline.acoustic_data import acoustic_missing
    from pipeline.download import download_tsukuyomi, tsukuyomi_voicebank
    from pipeline.fsio import atomic_write_json
    from pipeline.render_tsukuyomi import render_wav
    from pipeline.scores_selfmade import write_self_made_scores

    commercial.reload()
    scores = write_self_made_scores(Path("/data"))
    rendered = 0
    try:
        download_tsukuyomi(Path("/data"))
        bank = tsukuyomi_voicebank(Path("/data"))
        out = Path("/data/commercial/renders")
        out.mkdir(parents=True, exist_ok=True)
        for score in scores:
            wav = out / (score.stem + ".wav")
            labels = render_wav(score, wav, bank, "self-made")
            atomic_write_json(wav.with_suffix(".labels.json"), labels)
            rendered += 1
    except Exception as error:
        commercial.commit()
        return {"scores": len(scores), "rendered": rendered, "error": f"{type(error).__name__}: {error}", "missing": acoustic_missing(Path("/data"))}
    commercial.commit()
    return {"scores": len(scores), "rendered": rendered, "missing": acoustic_missing(Path("/data"))}


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    gpu="A100",
    cpu=2.0,
    memory=16384,
    timeout=GPU_CHUNK_TIMEOUT,
    volumes={"/data": commercial},
)
def bench_a100() -> dict:
    from pipeline.bench import bench_a100 as run_bench

    commercial.reload()
    report = run_bench()
    out = Path("/data/production/bench-a100.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    commercial.commit()
    return report


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=2.0,
    memory=16384,
    timeout=PREPARE_TIMEOUT,
    volumes={"/data": commercial, "/nc": noncommercial},
    secrets=[freesound_secret],
)
def prepare_curriculum_data(dry_run: bool = False) -> dict:
    from pipeline.curriculum_data import prepare_curriculum

    commercial.reload()
    noncommercial.reload()
    report = prepare_curriculum(Path("/data"), dry_run=dry_run, noncommercial_root=Path("/nc"))
    noncommercial.commit()
    commercial.commit()
    return report


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    gpu="A100",
    cpu=2.0,
    memory=16384,
    timeout=GPU_CHUNK_TIMEOUT,
    volumes={"/data": commercial},
)
def train_curriculum_stage_a100(stage: int, dry_run: bool = False) -> dict:
    import time

    from pipeline.curriculum_train import train_acoustic_chunk, train_pattern_stage
    from pipeline.train_production import train_stage1_chunk

    commercial.reload()
    started = time.time()
    if stage == 1:
        report = train_stage1_chunk(Path("/data"), chunk_steps=2 if dry_run else 100, container_started=started, dry_run=dry_run)
    elif stage in {2, 5}:
        report = train_pattern_stage(
            Path("/data"), stage, steps=2 if dry_run else 100, container_started=started, dry_run=dry_run
        )
    else:
        report = train_acoustic_chunk(Path("/data"), steps=None, dry_run=dry_run, container_started=started)
    commercial.commit()
    return report


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=2.0,
    memory=16384,
    timeout=EVALUATE_TIMEOUT,
    volumes={"/data": commercial},
)
def evaluate_curriculum_stage(stage: int, dry_run: bool = False) -> dict:
    from pipeline.stage_eval import evaluate_stage

    commercial.reload()
    report = evaluate_stage(Path("/data"), stage, dry_run=dry_run)
    commercial.commit()
    return report


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=1.0,
    memory=4096,
    timeout=86400,
    volumes={"/data": commercial},
)
def orchestrate_curriculum(dry_run: bool = False) -> dict:
    from pipeline.billing import (
        CPU_RATE_2_8,
        CPU_RATE_2_16,
        BudgetExceeded,
        reconcile_modal_billing,
        write_run_summary,
    )
    from pipeline.cost import gpu_hour_rate
    from pipeline.curriculum_run import run_curriculum
    from pipeline.gpu_config import load_gpu_choice

    root = Path("/data")
    budget = _budget()
    expected = DRY_CHUNK_EXPECTED_SEC if dry_run else CHUNK_EXPECTED_SEC

    def persist(payload: dict) -> None:
        commercial.reload()
        write_run_summary(root, payload)
        commercial.commit()

    def gpu_call(name: str, fn, *args):
        commercial.reload()
        gpu = load_gpu_choice(root)
        return budget.run(
            name,
            "gpu",
            rate=gpu_hour_rate(gpu),
            timeout_sec=GPU_CHUNK_TIMEOUT,
            expected_sec=expected,
            call=lambda: fn.with_options(gpu=gpu, volumes={"/data": commercial}).remote(*args),
        )

    def cpu_call(name: str, rate: float, timeout: int, fn, *args):
        return budget.run(name, "cpu", rate=rate, timeout_sec=timeout, call=lambda: fn.remote(*args))

    def before_chunk() -> bool:
        budget.tick("orchestrate_curriculum")
        status = budget.status()
        persist({"status": "running", "dry_run": dry_run, "budget": status})
        return float(status["spent_usd"]) < float(status["stop_usd"])

    def train_stage(stage: int, dry: bool):
        return gpu_call("train_curriculum_stage_a100", train_curriculum_stage_a100, stage, dry)

    def evaluate(stage: int, dry: bool):
        report = cpu_call("evaluate_curriculum_stage", CPU_RATE_2_16, EVALUATE_TIMEOUT, evaluate_curriculum_stage, stage, dry)
        report["spent_usd"] = budget.status()["spent_usd"]
        return report

    def train_vocoder(dry: bool):
        return gpu_call("train_vocoder_chunk_a100", train_vocoder_chunk_a100, dry)

    def evaluate_vocoder(dry: bool):
        report = cpu_call("vocoder_cpu_evaluate", CPU_RATE_2_8, CPU_TIMEOUT, vocoder_cpu_evaluate, dry)
        report["spent_usd"] = budget.status()["spent_usd"]
        if dry:
            report["decision"] = "stop"
            report["dry_run"] = True
        return report

    try:
        prepared = cpu_call("prepare_curriculum_data", CPU_RATE_2_16, PREPARE_TIMEOUT, prepare_curriculum_data, dry_run)
        cpu_call("stage1_cpu_prepare", CPU_RATE_2_16, CPU_TIMEOUT, stage1_cpu_prepare, dry_run)
        result = run_curriculum(
            prepare=lambda dry: prepared,
            train_stage=train_stage,
            evaluate=evaluate,
            train_vocoder=train_vocoder,
            evaluate_vocoder=evaluate_vocoder,
            dry_run=dry_run,
            max_chunks=1 if dry_run else 20,
            before_chunk=before_chunk,
        )
    except BudgetExceeded as error:
        print(f"[費用] {error}", flush=True)
        result = {"stopped": "cap-or-stop", "reason": str(error), "dry_run": dry_run}
    finally:
        budget.tick("orchestrate_curriculum")
    result["billing"] = reconcile_modal_billing(root)
    result["budget"] = budget.status()
    result["status"] = "finished"
    persist(result)
    return result


def _bench_gpu_body(gpu_name: str) -> dict:
    from pipeline.bench_gpus import bench_one_gpu

    commercial.reload()
    try:
        report = bench_one_gpu(gpu_name, Path("/data"))
    except Exception as error:
        report = {
            "gpu": gpu_name,
            "error": f"{type(error).__name__}: {error}",
            "fits_memory": False,
        }
    commercial.commit()
    return report


@app.function(image=image, scaledown_window=SCALEDOWN_WINDOW_SEC, gpu="A100-40GB", cpu=2.0, memory=16384, timeout=BENCH_TIMEOUT, volumes={"/data": commercial})
def bench_gpu_a100_40() -> dict:
    return _bench_gpu_body("A100-40GB")


@app.function(image=image, scaledown_window=SCALEDOWN_WINDOW_SEC, gpu="A100-80GB", cpu=2.0, memory=16384, timeout=BENCH_TIMEOUT, volumes={"/data": commercial})
def bench_gpu_a100_80() -> dict:
    return _bench_gpu_body("A100-80GB")


@app.function(image=image, scaledown_window=SCALEDOWN_WINDOW_SEC, gpu="H100", cpu=2.0, memory=16384, timeout=BENCH_TIMEOUT, volumes={"/data": commercial})
def bench_gpu_h100() -> dict:
    return _bench_gpu_body("H100")


@app.function(image=image, scaledown_window=SCALEDOWN_WINDOW_SEC, gpu="L40S", cpu=2.0, memory=16384, timeout=BENCH_TIMEOUT, volumes={"/data": commercial})
def bench_gpu_l40s() -> dict:
    return _bench_gpu_body("L40S")


@app.function(image=image, scaledown_window=SCALEDOWN_WINDOW_SEC, gpu="A10", cpu=2.0, memory=16384, timeout=BENCH_TIMEOUT, volumes={"/data": commercial})
def bench_gpu_a10() -> dict:
    return _bench_gpu_body("A10")


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=1.0,
    memory=4096,
    timeout=7200,
    volumes={"/data": commercial},
)
def bench_gpus() -> dict:
    """5 種を並べて測る。起動の前に、GPU ごとの制限時間いっぱいの費用を予約する。"""
    from pipeline.bench_gpus import write_gpu_bench
    from pipeline.billing import BudgetExceeded
    from pipeline.cost import billed_usd, gpu_hour_rate

    budget = _budget()
    handles = []
    rows = []
    for name, fn in (
        ("A100-40GB", bench_gpu_a100_40),
        ("A100-80GB", bench_gpu_a100_80),
        ("H100", bench_gpu_h100),
        ("L40S", bench_gpu_l40s),
        ("A10", bench_gpu_a10),
    ):
        try:
            entry = budget.reserve(f"bench_gpu:{name}", "gpu", rate=gpu_hour_rate(name), timeout_sec=BENCH_TIMEOUT)
        except BudgetExceeded as error:
            rows.append({"gpu": name, "error": str(error), "fits_memory": False, "estimated_usd": 0.0})
            continue
        print(f"[bench-gpus] {name} を起動", flush=True)
        handles.append((name, entry, time.time(), fn.spawn()))
    for name, entry, started, handle in handles:
        try:
            row = handle.get(timeout=BENCH_TIMEOUT + 60)
        except Exception as error:
            try:
                handle.cancel()
            except Exception:
                pass
            row = {"gpu": name, "error": f"{type(error).__name__}: {error}", "fits_memory": False}
        wall = time.time() - started
        budget.settle(entry, wall)
        row["estimated_usd"] = billed_usd(wall, gpu_hour_rate(name))
        rows.append(row)
    budget.tick("bench_gpus")
    commercial.reload()
    report = write_gpu_bench(Path("/data"), rows)
    commercial.commit()
    return report


def _read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    gpu="H100",
    cpu=2.0,
    memory=32768,
    timeout=LLM_LORA_TIMEOUT,
    volumes={"/data": commercial},
)
def llm_lora_h100(steps: int = 10, dry: bool = True) -> dict:
    from pipeline.llm.lora_train import CANDIDATES, split_by_plan, train_lora

    commercial.reload()
    root = Path("/data/llm")
    suffix = "-dry" if dry else ""
    if not dry:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(manifest.get("teacher"), dict):
            raise RuntimeError("本番の学習には、教師 JSONL を llm-ingest で取り込む")
    train_rows, val_rows = split_by_plan(_read_rows(root / f"train{suffix}.jsonl"))
    reports = {}
    for name, model_id in CANDIDATES.items():
        reports[name] = train_lora(
            train_rows, val_rows, root / f"candidates{suffix}" / name, model_id=model_id, steps=steps
        )
    commercial.commit()
    return {"reports": reports, "dry": dry}


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    gpu="A10",
    cpu=2.0,
    memory=16384,
    timeout=LLM_EVAL_TIMEOUT,
    volumes={"/data": commercial},
)
def llm_eval_gpu(limit: int = 10, dry: bool = True) -> dict:
    """学習した A と B、学習しない C を、それぞれ読み込んで同じ依頼で評価する。"""
    import torch
    from transformers import AutoModelForCausalLM

    from pipeline.llm.dataset import load_eval_items
    from pipeline.llm.eval import evaluate_items, write_eval
    from pipeline.llm.lora_train import BASELINE, CANDIDATES, split_by_plan
    from pipeline.llm.predict import FEWSHOT, transformers_predictor
    from pipeline.llm.tokenizer import load_candidate_tokenizer

    commercial.reload()
    root = Path("/data/llm")
    suffix = "-dry" if dry else ""
    items = load_eval_items()[:limit]
    examples = split_by_plan(_read_rows(root / f"train{suffix}.jsonl"))[0][:FEWSHOT]
    targets = [(name, str(root / f"candidates{suffix}" / name), model_id, None) for name, model_id in CANDIDATES.items()]
    targets.append((BASELINE[0], BASELINE[1], BASELINE[1], examples))
    reports = {}
    for name, source, model_id, shots in targets:
        tokenizer = load_candidate_tokenizer(model_id)
        model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=torch.bfloat16).to("cuda").eval()
        report = evaluate_items(items, predict=transformers_predictor(model, tokenizer, examples=shots))
        report.update({"candidate": name, "model": source})
        write_eval(root / f"eval-report{suffix}-{name}.json", report)
        reports[name] = report
        del model
        torch.cuda.empty_cache()
    commercial.commit()
    return reports


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=2.0,
    memory=8192,
    timeout=1800,
    volumes={"/data": commercial},
)
def llm_tokenizer_check() -> dict:
    """同じ像で候補トークナイザを読み、日本語を符号化できることを先に見る。"""
    from pipeline.llm.tokenizer import check_candidate_tokenizers

    commercial.reload()
    report = check_candidate_tokenizers(Path("/data"))
    commercial.commit()
    print("[llm-dry] トークナイザ", report, flush=True)
    return report


def _llm_budget():
    from pipeline.billing import LLM_LEDGER, Budget
    from pipeline.llm.estimate import LLM_CAP_USD, LLM_STOP_USD

    return Budget(
        Path("/data"),
        ledger_file=LLM_LEDGER,
        stop_usd=LLM_STOP_USD,
        cap_usd=LLM_CAP_USD,
        reload=commercial.reload,
        commit=commercial.commit,
    )


def _h100_rate() -> float:
    from pipeline.cost import container_rate_usd_per_hour

    return container_rate_usd_per_hour(gpu=True, cpu_cores=2.0, memory_mib=32768, gpu_name="H100")


def _a10_rate() -> float:
    from pipeline.cost import container_rate_usd_per_hour

    return container_rate_usd_per_hour(gpu=True, cpu_cores=2.0, memory_mib=16384, gpu_name="A10")


def _new_teacher_dir(root: Path) -> Path:
    """取り込みのたびに空のフォルダを作る。前の教師データを混ぜない。"""
    import uuid

    path = root / "llm" / "teacher-runs" / uuid.uuid4().hex
    path.mkdir(parents=True)
    return path


def _write_teacher_inputs(plans_text: str, teacher_files: dict) -> tuple[Path, Path]:
    root = Path("/data")
    teacher_dir = _new_teacher_dir(root)
    plans_path = teacher_dir / "plans.in"
    plans_path.write_text(plans_text, encoding="utf-8")
    for name, text in teacher_files.items():
        (teacher_dir / _teacher_jsonl_name(name)).write_text(text, encoding="utf-8")
    return plans_path, teacher_dir


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=1.0,
    memory=4096,
    timeout=14400,
    volumes={"/data": commercial},
)
def llm_dry(plans_text: str = "", teacher_files: dict | None = None) -> dict:
    from pipeline.billing import CPU_RATE_2_8
    from pipeline.llm.dataset import write_dataset
    from pipeline.llm.dry_teacher import prepare_teacher_dry
    from pipeline.llm.estimate import write_estimate
    from pipeline.llm.plans import export_plans

    root = Path("/data")
    teacher_files = teacher_files or {}
    budget = _llm_budget()
    try:
        commercial.reload()
        tokenizer_report = budget.run(
            "llm_tokenizer_check", "cpu", rate=CPU_RATE_2_8, timeout_sec=CPU_TIMEOUT, call=llm_tokenizer_check.remote
        )
        ingest = None
        commercial.reload()
        if teacher_files:
            if not plans_text:
                raise RuntimeError("教師 JSONL を使う llm-dry には plans が要る")
            plans_path, teacher_dir = _write_teacher_inputs(plans_text, teacher_files)
            ingest = prepare_teacher_dry(root, plans_path=plans_path, teacher_dir=teacher_dir)
            print(ingest["printed"], flush=True)
            manifest = ingest["manifest"]
        else:
            export_plans(20, Path("/data/llm/plans-dry.jsonl"), seed=20270102)
            # 乾式は仮の依頼文。本番の教師 JSONL は llm-ingest で取り込む。
            manifest = write_dataset(Path("/data"), plan_count=20, requests_each=2, seed=20270102)
        estimate = write_estimate(Path("/data/production/llm-estimate.json"))
        commercial.commit()
        trained = budget.run(
            "llm_lora_h100",
            "gpu",
            rate=_h100_rate(),
            timeout_sec=LLM_LORA_TIMEOUT,
            expected_sec=900,
            call=lambda: llm_lora_h100.remote(10, True),
        )
        evaluated = budget.run(
            "llm_eval_gpu",
            "gpu",
            rate=_a10_rate(),
            timeout_sec=LLM_EVAL_TIMEOUT,
            expected_sec=900,
            call=lambda: llm_eval_gpu.remote(10, True),
        )
    finally:
        budget.tick("llm_dry")
    status = budget.status()
    return {
        "manifest": manifest,
        "estimate": estimate,
        "trained": trained,
        "eval": evaluated,
        "tokenizers": tokenizer_report,
        "ingest": ingest,
        "billing": {**status, "ledger": "/data/production/llm-ledger.json"},
        "dry": True,
        "teacher": bool(teacher_files),
    }


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=2.0,
    memory=8192,
    timeout=3600,
    volumes={"/data": commercial},
)
def llm_ingest_remote(plans_text: str, teacher_files: dict) -> dict:
    from pipeline.llm.ingest import ingest_teacher

    commercial.reload()
    plans_path, teacher_dir = _write_teacher_inputs(plans_text, teacher_files)
    manifest = ingest_teacher(Path("/data"), plans_path=plans_path, teacher_dir=teacher_dir)
    commercial.commit()
    return manifest


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=1.0,
    memory=4096,
    timeout=3600,
    volumes={"/data": commercial},
)
def llm_gen() -> dict:
    from pipeline.llm.estimate import write_estimate
    from pipeline.llm.plans import export_plans

    commercial.reload()
    written = export_plans(1600, Path("/data/llm/plans.jsonl"), seed=20270102)
    estimate = write_estimate(Path("/data/production/llm-estimate.json"))
    commercial.commit()
    return {"plans": written, "path": "/data/llm/plans.jsonl", "estimate": estimate, "teacher": "external"}


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=1.0,
    memory=4096,
    timeout=7200,
    volumes={"/data": commercial},
)
def llm_job(action: str, plans_text: str = "", teacher_files: dict | None = None) -> dict:
    """曲プラン LLM の本番の入口。LLM の台帳で、支払いの前に 12 ドルと 15 ドルを見る。"""
    from pipeline.billing import CPU_RATE_2_8

    budget = _llm_budget()
    try:
        if action == "llm-train-ab":
            return budget.run(
                "llm_lora_h100",
                "gpu",
                rate=_h100_rate(),
                timeout_sec=LLM_LORA_TIMEOUT,
                call=lambda: llm_lora_h100.remote(800, False),
            )
        if action == "llm-eval":
            return budget.run(
                "llm_eval_gpu",
                "gpu",
                rate=_a10_rate(),
                timeout_sec=LLM_EVAL_TIMEOUT,
                call=lambda: llm_eval_gpu.remote(100, False),
            )
        if action == "llm-gen":
            return budget.run("llm_gen", "cpu", rate=CPU_RATE_2_8, timeout_sec=3600, call=llm_gen.remote)
        if action == "llm-ingest":
            return budget.run(
                "llm_ingest_remote",
                "cpu",
                rate=CPU_RATE_2_8,
                timeout_sec=3600,
                call=lambda: llm_ingest_remote.remote(plans_text, teacher_files or {}),
            )
        raise RuntimeError(f"知らない LLM の操作: {action}")
    finally:
        budget.tick("llm_job")


def _budget():
    from pipeline.billing import Budget

    return Budget(Path("/data"), reload=commercial.reload, commit=commercial.commit)


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=1.0,
    memory=4096,
    timeout=43200,
    volumes={"/data": commercial},
)
def audio_job(action: str, steps: int = 20) -> dict:
    """単独の音声の入口。音声の台帳で、支払いの前に 80 ドルと 85 ドルを見る。"""
    from pipeline.billing import CPU_RATE_2_16
    from pipeline.cost import gpu_hour_rate

    budget = _budget()
    jobs = {
        "prepare-stage1": (prepare_stage1, (), CPU_RATE_2_16, "cpu", 7200),
        "stage1-smoke": (stage1_smoke, (), CPU_RATE_2_16, "cpu", CPU_TIMEOUT),
        "stage1-train": (stage1_train, (steps,), CPU_RATE_2_16, "cpu", CPU_TIMEOUT),
        "prepare-acoustic-data": (prepare_acoustic_data, (), CPU_RATE_2_16, "cpu", 7200),
        "bench-a100": (bench_a100, (), gpu_hour_rate("A100-40GB"), "gpu", GPU_CHUNK_TIMEOUT),
    }
    fn, args, rate, kind, timeout = jobs[action]
    try:
        return budget.run(action, kind, rate=rate, timeout_sec=timeout, call=lambda: fn.remote(*args))
    finally:
        budget.tick("audio_job")


@app.local_entrypoint()
def main(action: str = "stage1-smoke", steps: int = 20, plans: str = "", teacher_dir: str = ""):
    from pipeline.production import run_preflight

    orchestrators = {
        "train-stage1-a100": lambda: orchestrate_stage1.remote(),
        "train-vocoder-a100": lambda: orchestrate_vocoder.remote(),
        "bench-gpus": lambda: bench_gpus.remote(),
        "run-curriculum-dry": lambda: orchestrate_curriculum.remote(True),
        "run-curriculum": lambda: orchestrate_curriculum.remote(False),
    }
    standalone = {"prepare-stage1", "stage1-smoke", "stage1-train", "prepare-acoustic-data", "bench-a100"}
    llm_actions = {"llm-dry", "llm-gen", "llm-ingest", "llm-train-ab", "llm-eval"}
    if action not in orchestrators and action not in standalone and action not in llm_actions:
        raise SystemExit(
            "action は " + " / ".join(sorted([*orchestrators, *standalone, *llm_actions]))
        )
    run_preflight(require_lean=action not in standalone)
    if action in orchestrators:
        print(orchestrators[action]())
        return
    if action in standalone:
        print(audio_job.remote(action, steps))
        return
    plans_text, uploaded = "", {}
    if teacher_dir or action == "llm-ingest":
        if not plans or not teacher_dir:
            raise SystemExit(f"{action} に教師を渡すときは --plans と --teacher-dir が要る")
        plans_text = Path(plans).read_text(encoding="utf-8")
        uploaded = {path.name: path.read_text(encoding="utf-8") for path in sorted(Path(teacher_dir).glob("*.jsonl"))}
        if not uploaded:
            raise SystemExit("teacher-dir に JSONL が無い")
    if action == "llm-dry":
        result = llm_dry.remote(plans_text, uploaded) if uploaded else llm_dry.remote()
        ingest = result.get("ingest") or {}
        if ingest.get("printed"):
            print(ingest["printed"])
        print(result)
    else:
        print(llm_job.remote(action, plans_text, uploaded))
