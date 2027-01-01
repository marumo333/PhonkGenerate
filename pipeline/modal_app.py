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
    volumes={"/data": commercial},
    secrets=[freesound_secret],
)
def prepare_stage1() -> dict:
    from pipeline.download import download_stage1

    manifest = download_stage1(Path("/data"))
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
    timeout=86400,
    retries=modal.Retries(initial_delay=0.0, max_retries=10),
    volumes={"/data": commercial},
)
def train_stage1_chunk_a100() -> dict:
    """内側。格子を読み、GPU の学習だけを行う。評価はしない。"""
    import time

    from pipeline.train_production import train_stage1_chunk

    from pipeline.billing import close_gpu_bill, modal_call_id

    started = time.time()
    call_id = modal_call_id()
    report = train_stage1_chunk(Path("/data"), container_started=started)
    report.update(close_gpu_bill(Path("/data"), started=started, call_id=call_id, commit=commercial.commit))
    return report


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=2.0,
    memory=16384,
    timeout=7200,
    volumes={"/data": commercial},
)
def stage1_cpu_prepare() -> dict:
    from pipeline.train_production import cache_stage1_grids

    commercial.reload()
    grid = cache_stage1_grids(Path("/data"))
    commercial.commit()
    return {"grids": str(grid)}


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=2.0,
    memory=16384,
    timeout=7200,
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
    timeout=1800,
    volumes={"/data": commercial},
)
def stage1_cpu_evaluate() -> dict:
    """生成音声がまだ無いので、合格は付けない。参照校正はやり直さない。"""
    commercial.reload()
    generated = Path("/data/production/stage1/generated")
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
    """外側。CPU で校正し、A100 の塊を起動する。校正は最初の塊と重ねてよい。"""
    import time

    from datetime import datetime, timezone

    from pipeline.billing import (
        CPU_RATE_2_8,
        CPU_RATE_2_16,
        GPU_RATE,
        record_remote_container,
        refresh_conservative_budget,
        write_run_summary,
    )
    from pipeline.orchestrate import decide_after_chunk

    started = datetime.now(timezone.utc)
    root = Path("/data")

    def bill(name: str, kind: str, rate: float, fn, *args):
        t0 = time.time()
        result = fn.remote(*args)
        commercial.reload()
        record_remote_container(root, name=name, kind=kind, remote_wall_sec=time.time() - t0, rate_usd_per_hour=rate)
        commercial.commit()
        return result

    grids = bill("stage1_cpu_prepare", "cpu", CPU_RATE_2_16, stage1_cpu_prepare)
    calibration_started = time.time()
    calibration_call = stage1_cpu_calibrate.spawn()
    chunks = []
    decision = "continue"
    calibration = None
    for index in range(max_chunks):
        budget = refresh_conservative_budget(root, started=started, dry_run=False)
        if not budget["allow"]:
            decision = "stop"
            break
        chunk = bill("train_stage1_chunk_a100", "gpu", GPU_RATE, train_stage1_chunk_a100)
        chunks.append(chunk)
        # 生成音声の評価は、次の判断の前に CPU で行う。参照校正は最初の塊と重ねる。
        evaluation_started = time.time()
        evaluation = stage1_cpu_evaluate.spawn()
        if calibration is None:
            calibration = calibration_call.get()
            commercial.reload()
            record_remote_container(
                root,
                name="stage1_cpu_calibrate",
                kind="cpu",
                remote_wall_sec=time.time() - calibration_started,
                rate_usd_per_hour=CPU_RATE_2_16,
            )
            commercial.commit()
        generated = evaluation.get()
        commercial.reload()
        record_remote_container(
            root,
            name="stage1_cpu_evaluate",
            kind="cpu",
            remote_wall_sec=time.time() - evaluation_started,
            rate_usd_per_hour=CPU_RATE_2_8,
        )
        commercial.commit()
        budget = refresh_conservative_budget(root, started=started, dry_run=False)
        decision = decide_after_chunk(
            spent_usd=float(budget["spent_usd"]),
            generated_audio=bool(generated.get("generated_audio")),
            generated_ok=bool(generated.get("generated_ok")),
            chunks_done=index + 1,
            max_chunks=max_chunks,
        )
        if decision != "continue":
            break
    if calibration is None:
        calibration = calibration_call.get()
        commercial.reload()
        record_remote_container(
            root,
            name="stage1_cpu_calibrate",
            kind="cpu",
            remote_wall_sec=time.time() - calibration_started,
            rate_usd_per_hour=CPU_RATE_2_16,
        )
        commercial.commit()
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
    timeout=86400,
    retries=modal.Retries(initial_delay=0.0, max_retries=10),
    volumes={"/data": commercial},
)
def train_acoustic_a100() -> dict:
    import time

    from pipeline.train_production import train_acoustic_production

    report = train_acoustic_production(Path("/data"), container_started=time.time())
    commercial.commit()
    return report


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    gpu="A100",
    cpu=2.0,
    memory=16384,
    timeout=86400,
    retries=modal.Retries(initial_delay=0.0, max_retries=10),
    volumes={"/data": commercial},
)
def train_vocoder_chunk_a100(dry_run: bool = False) -> dict:
    import time

    from pipeline.train_production import train_vocoder_production

    from pipeline.billing import close_gpu_bill, modal_call_id

    started = time.time()
    call_id = modal_call_id()
    report = train_vocoder_production(
        Path("/data"), steps=2 if dry_run else None, container_started=started, dry_run=dry_run
    )
    report.update(close_gpu_bill(Path("/data"), started=started, call_id=call_id, commit=commercial.commit))
    return report


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=2.0,
    memory=8192,
    timeout=1800,
    volumes={"/data": commercial},
)
def vocoder_cpu_evaluate() -> dict:
    """ボコーダの塊のあと。歌唱の合格線は、まだ生成歌声が無いので見ない。"""
    from pipeline.production import VOCODER_MAX_STEPS, load_ledger

    from pipeline.cost import STOP_USD

    commercial.reload()
    ledger = load_ledger(Path("/data/production/ledger.json"))
    steps = int(ledger.get("vocoder", {}).get("steps_done", 0))
    spent = float(ledger.get("spent_usd", 0.0))
    if spent >= STOP_USD:
        decision = "stop"
    elif steps >= VOCODER_MAX_STEPS:
        decision = "stop"
    else:
        decision = "continue"
    report = {
        "decision": decision,
        "steps_done": steps,
        "spent_usd": spent,
        "pitch": "生成歌声が無いので未測定",
        "cer": "whisper-large-v3-turbo は、乾いた歌声が出てから使う",
        "rhythm": "ボコーダ単体では段階の合格にしない",
    }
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
def orchestrate_vocoder() -> dict:
    from datetime import datetime, timezone

    from pipeline.billing import (
        CPU_RATE_2_8,
        GPU_RATE,
        record_remote_container,
        refresh_conservative_budget,
        write_run_summary,
    )

    started = datetime.now(timezone.utc)
    root = Path("/data")
    chunks = []
    decision = "continue"
    evaluation = {}
    while decision == "continue":
        budget = refresh_conservative_budget(root, started=started, dry_run=False)
        if not budget["allow"]:
            decision = "stop"
            break
        t0 = time.time()
        chunk = train_vocoder_chunk_a100.remote()
        commercial.reload()
        record_remote_container(
            root,
            name="train_vocoder_chunk_a100",
            kind="gpu",
            remote_wall_sec=time.time() - t0,
            rate_usd_per_hour=GPU_RATE,
        )
        commercial.commit()
        chunks.append(chunk)
        t1 = time.time()
        evaluation = vocoder_cpu_evaluate.remote()
        commercial.reload()
        record_remote_container(
            root,
            name="vocoder_cpu_evaluate",
            kind="cpu",
            remote_wall_sec=time.time() - t1,
            rate_usd_per_hour=CPU_RATE_2_8,
        )
        commercial.commit()
        decision = evaluation["decision"]
        if chunk.get("stopped") == "max-steps":
            decision = "stop"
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
            wav.with_suffix(".labels.json").write_text(
                __import__("json").dumps(labels, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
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
    timeout=7200,
    volumes={"/data": commercial},
)
def bench_a100() -> dict:
    from pipeline.bench import bench_a100 as run_bench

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
    timeout=14400,
    volumes={"/data": commercial},
    secrets=[freesound_secret],
)
def prepare_curriculum_data(dry_run: bool = False) -> dict:
    from pipeline.curriculum_data import prepare_curriculum

    commercial.reload()
    report = prepare_curriculum(Path("/data"), dry_run=dry_run)
    commercial.commit()
    return report


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    gpu="A100",
    cpu=2.0,
    memory=16384,
    timeout=86400,
    volumes={"/data": commercial},
)
def train_curriculum_stage_a100(stage: int, dry_run: bool = False) -> dict:
    import time

    from pipeline.billing import close_gpu_bill, modal_call_id
    from pipeline.curriculum_train import train_acoustic_chunk, train_pattern_stage
    from pipeline.train_production import train_stage1_chunk

    started = time.time()
    call_id = modal_call_id()
    if stage == 1:
        report = train_stage1_chunk(Path("/data"), chunk_steps=2 if dry_run else 100, container_started=started, dry_run=dry_run)
    elif stage in {2, 5}:
        report = train_pattern_stage(
            Path("/data"), stage, steps=2 if dry_run else 100, container_started=started, dry_run=dry_run
        )
    else:
        report = train_acoustic_chunk(Path("/data"), steps=None, dry_run=dry_run, container_started=started)
    report.update(close_gpu_bill(Path("/data"), started=started, call_id=call_id, commit=commercial.commit))
    return report


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=2.0,
    memory=16384,
    timeout=3600,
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
    secrets=[freesound_secret],
)
def orchestrate_curriculum(dry_run: bool = False) -> dict:
    from datetime import datetime, timezone

    from pipeline.billing import (
        CPU_RATE_1_4,
        CPU_RATE_2_8,
        CPU_RATE_2_16,
        GPU_RATE,
        reconcile_modal_billing,
        record_remote_container,
        refresh_conservative_budget,
        write_run_summary,
    )
    from pipeline.curriculum_run import run_curriculum

    started = datetime.now(timezone.utc)
    orchestrator_started = time.time()
    root = Path("/data")

    def persist(payload: dict) -> None:
        commercial.reload()
        write_run_summary(root, payload)
        commercial.commit()

    def bill(name: str, kind: str, rate: float, fn, *args):
        t0 = time.time()
        result = fn.remote(*args)
        commercial.reload()
        record_remote_container(
            root,
            name=name,
            kind=kind,
            remote_wall_sec=time.time() - t0,
            rate_usd_per_hour=rate,
        )
        commercial.commit()
        return result

    def before_chunk() -> bool:
        budget = refresh_conservative_budget(root, started=started, dry_run=dry_run)
        persist({"status": "running", "dry_run": dry_run, "budget": budget})
        return bool(budget["allow"])

    prepared = bill("prepare_curriculum_data", "cpu", CPU_RATE_2_16, prepare_curriculum_data, dry_run)
    bill("stage1_cpu_prepare", "cpu", CPU_RATE_2_16, stage1_cpu_prepare)

    def train_stage(stage: int, dry: bool):
        from pipeline.cost import gpu_hour_rate
        from pipeline.gpu_config import load_gpu_choice

        commercial.reload()
        gpu = load_gpu_choice(root)
        rate = gpu_hour_rate(gpu)
        t0 = time.time()
        result = train_curriculum_stage_a100.with_options(gpu=gpu, volumes={"/data": commercial}).remote(stage, dry)
        commercial.reload()
        record_remote_container(
            root,
            name="train_curriculum_stage_a100",
            kind="gpu",
            remote_wall_sec=time.time() - t0,
            rate_usd_per_hour=rate,
        )
        commercial.commit()
        return result

    def evaluate(stage: int, dry: bool):
        report = bill("evaluate_curriculum_stage", "cpu", CPU_RATE_2_16, evaluate_curriculum_stage, stage, dry)
        commercial.reload()
        ledger_spent = refresh_conservative_budget(root, started=started, dry_run=dry_run)
        report["spent_usd"] = ledger_spent["spent_usd"]
        return report

    def train_vocoder(dry: bool):
        from pipeline.cost import gpu_hour_rate
        from pipeline.gpu_config import load_gpu_choice

        commercial.reload()
        gpu = load_gpu_choice(root)
        rate = gpu_hour_rate(gpu)
        t0 = time.time()
        result = train_vocoder_chunk_a100.with_options(gpu=gpu, volumes={"/data": commercial}).remote(dry)
        commercial.reload()
        record_remote_container(
            root,
            name="train_vocoder_chunk_a100",
            kind="gpu",
            remote_wall_sec=time.time() - t0,
            rate_usd_per_hour=rate,
        )
        commercial.commit()
        return result

    def evaluate_vocoder(dry: bool):
        report = bill("vocoder_cpu_evaluate", "cpu", CPU_RATE_2_8, vocoder_cpu_evaluate)
        commercial.reload()
        budget = refresh_conservative_budget(root, started=started, dry_run=dry_run)
        report["spent_usd"] = budget["spent_usd"]
        if dry:
            report["decision"] = "stop"
            report["dry_run"] = True
        elif not budget["allow"]:
            report["decision"] = "stop"
        return report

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
    commercial.reload()
    record_remote_container(
        root,
        name="orchestrate_curriculum",
        kind="cpu",
        remote_wall_sec=time.time() - orchestrator_started,
        rate_usd_per_hour=CPU_RATE_1_4,
    )
    result["billing"] = reconcile_modal_billing(root, started=started)
    result["budget"] = refresh_conservative_budget(root, started=started, dry_run=dry_run)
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


@app.function(image=image, scaledown_window=SCALEDOWN_WINDOW_SEC, gpu="A100-40GB", cpu=2.0, memory=16384, timeout=1800, volumes={"/data": commercial})
def bench_gpu_a100_40() -> dict:
    return _bench_gpu_body("A100-40GB")


@app.function(image=image, scaledown_window=SCALEDOWN_WINDOW_SEC, gpu="A100-80GB", cpu=2.0, memory=16384, timeout=1800, volumes={"/data": commercial})
def bench_gpu_a100_80() -> dict:
    return _bench_gpu_body("A100-80GB")


@app.function(image=image, scaledown_window=SCALEDOWN_WINDOW_SEC, gpu="H100", cpu=2.0, memory=16384, timeout=1800, volumes={"/data": commercial})
def bench_gpu_h100() -> dict:
    return _bench_gpu_body("H100")


@app.function(image=image, scaledown_window=SCALEDOWN_WINDOW_SEC, gpu="L40S", cpu=2.0, memory=16384, timeout=1800, volumes={"/data": commercial})
def bench_gpu_l40s() -> dict:
    return _bench_gpu_body("L40S")


@app.function(image=image, scaledown_window=SCALEDOWN_WINDOW_SEC, gpu="A10", cpu=2.0, memory=16384, timeout=1800, volumes={"/data": commercial})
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
    from pipeline.bench_gpus import write_gpu_bench

    handles = []
    for name, fn in (
        ("A100-40GB", bench_gpu_a100_40),
        ("A100-80GB", bench_gpu_a100_80),
        ("H100", bench_gpu_h100),
        ("L40S", bench_gpu_l40s),
        ("A10", bench_gpu_a10),
    ):
        print(f"[bench-gpus] {name} を起動", flush=True)
        handles.append((name, fn.spawn()))
    rows = []
    for name, handle in handles:
        try:
            rows.append(handle.get(timeout=1860))
        except Exception as error:
            try:
                handle.cancel()
            except Exception:
                pass
            rows.append(
                {
                    "gpu": name,
                    "error": f"{type(error).__name__}: {error}",
                    "fits_memory": False,
                    "estimated_usd": 0.5,
                }
            )
    commercial.reload()
    report = write_gpu_bench(Path("/data"), rows)
    commercial.commit()
    return report


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    gpu="H100",
    cpu=2.0,
    memory=32768,
    timeout=7200,
    volumes={"/data": commercial},
)
def llm_teacher_h100(plan_count: int = 20, requests_each: int = 2, dry: bool = True) -> dict:
    from pipeline.llm.dataset import write_dataset
    from pipeline.llm.estimate import write_estimate

    commercial.reload()
    manifest = write_dataset(Path("/data"), plan_count=plan_count, requests_each=requests_each, seed=20270102)
    estimate = write_estimate(Path("/data/production/llm-estimate.json"))
    commercial.commit()
    return {"manifest": manifest, "estimate": estimate, "dry": dry}


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    gpu="H100",
    cpu=2.0,
    memory=32768,
    timeout=7200,
    volumes={"/data": commercial},
)
def llm_lora_h100(steps: int = 10, dry: bool = True) -> dict:
    import json

    from pipeline.llm.lora_train import CANDIDATES, train_lora

    commercial.reload()
    rows = [json.loads(line) for line in Path("/data/llm/train.jsonl").read_text(encoding="utf-8").splitlines() if line]
    reports = {}
    for name, model_id in CANDIDATES.items():
        reports[name] = train_lora(
            rows,
            rows[:4],
            Path("/data/llm/candidates") / name,
            model_id=model_id,
            steps=steps,
            lora=name != "C",
        )
    commercial.commit()
    return {"reports": reports, "dry": dry}


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=2.0,
    memory=8192,
    timeout=3600,
    volumes={"/data": commercial},
)
def llm_eval_cpu(limit: int = 10) -> dict:
    from pipeline.llm.dataset import load_eval_items
    from pipeline.llm.eval import evaluate_items, write_eval

    commercial.reload()
    report = evaluate_items(load_eval_items()[:limit])
    write_eval(Path("/data/llm/eval-report.json"), report)
    commercial.commit()
    return report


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


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=1.0,
    memory=4096,
    timeout=7200,
    volumes={"/data": commercial},
)
def llm_dry(plans_text: str = "", teacher_files: dict | None = None) -> dict:
    from datetime import datetime, timezone

    from pipeline.billing import (
        CPU_RATE_1_4,
        CPU_RATE_2_8,
        fetch_modal_app_cost,
        record_remote_container,
    )
    from pipeline.cost import container_rate_usd_per_hour
    from pipeline.llm.dataset import write_dataset
    from pipeline.llm.dry_teacher import prepare_teacher_dry
    from pipeline.llm.estimate import LLM_STOP_USD, write_estimate
    from pipeline.llm.plans import export_plans
    from pipeline.production import load_ledger, save_ledger

    started = datetime.now(timezone.utc)
    orchestrator_started = time.time()
    root = Path("/data")
    teacher_files = teacher_files or {}
    h100_rate = container_rate_usd_per_hour(gpu=True, cpu_cores=2.0, memory_mib=32768, gpu_name="H100")

    def bill(name: str, kind: str, rate: float, fn, *args):
        t0 = time.time()
        result = fn.remote(*args)
        commercial.reload()
        record_remote_container(
            root,
            name=name,
            kind=kind,
            remote_wall_sec=time.time() - t0,
            rate_usd_per_hour=rate,
            ledger_file="llm-ledger.json",
            stop_usd=LLM_STOP_USD,
        )
        commercial.commit()
        return result

    commercial.reload()
    tokenizer_report = bill("llm_tokenizer_check", "cpu", CPU_RATE_2_8, llm_tokenizer_check)
    ingest = None
    if teacher_files:
        if not plans_text:
            raise RuntimeError("教師 JSONL を使う llm-dry には plans が要る")
        plans_path = root / "llm" / "plans.jsonl"
        teacher_dir = root / "llm" / "teacher"
        plans_path.parent.mkdir(parents=True, exist_ok=True)
        teacher_dir.mkdir(parents=True, exist_ok=True)
        plans_path.write_text(plans_text, encoding="utf-8")
        for name, text in teacher_files.items():
            (teacher_dir / _teacher_jsonl_name(name)).write_text(text, encoding="utf-8")
        ingest = prepare_teacher_dry(root, plans_path=plans_path, teacher_dir=teacher_dir)
        print(ingest["printed"], flush=True)
        manifest = ingest["manifest"]
    else:
        export_plans(20, Path("/data/llm/plans.jsonl"), seed=20270102)
        # 乾式は仮の依頼文。本番の教師 JSONL は llm-ingest で取り込む。
        manifest = write_dataset(Path("/data"), plan_count=20, requests_each=2, seed=20270102)
    estimate = write_estimate(Path("/data/production/llm-estimate.json"))
    commercial.commit()
    from pipeline.billing import SCALEDOWN_WINDOW_SEC
    from pipeline.cost import billed_usd

    ledger = load_ledger(root / "production" / "llm-ledger.json")
    spent = float(ledger.get("spent_usd") or 0.0)
    projected = billed_usd(1800 + SCALEDOWN_WINDOW_SEC, h100_rate) + billed_usd(600 + SCALEDOWN_WINDOW_SEC, CPU_RATE_2_8)
    if spent + projected >= LLM_STOP_USD:
        raise RuntimeError(f"LLM の投影が停止線 {LLM_STOP_USD} ドルに達する")
    trained = bill("llm_lora_h100", "gpu", h100_rate, llm_lora_h100, 10, True)
    evaluated = bill("llm_eval_cpu", "cpu", CPU_RATE_2_8, llm_eval_cpu, 10)
    commercial.reload()
    record_remote_container(
        root,
        name="llm_dry",
        kind="cpu",
        remote_wall_sec=time.time() - orchestrator_started,
        rate_usd_per_hour=CPU_RATE_1_4,
        ledger_file="llm-ledger.json",
        stop_usd=LLM_STOP_USD,
    )
    ledger = load_ledger(root / "production" / "llm-ledger.json")
    fetched = fetch_modal_app_cost(started=started)
    if fetched.get("modal_usd") is not None:
        ledger["modal_usd"] = float(fetched["modal_usd"])
        from pipeline.billing import conservative_spent

        ledger["spent_usd"] = conservative_spent(
            ledger_usd=float(ledger.get("container_usd") or 0.0),
            modal_usd=ledger.get("modal_usd"),
        )
        ledger["billed_usd"] = ledger["spent_usd"]
    ledger["stop_usd"] = LLM_STOP_USD
    save_ledger(root / "production" / "llm-ledger.json", ledger)
    commercial.commit()
    return {
        "manifest": manifest,
        "estimate": estimate,
        "trained": trained,
        "eval": evaluated,
        "tokenizers": tokenizer_report,
        "ingest": ingest,
        "billing": {
            "spent_usd": ledger.get("spent_usd"),
            "container_usd": ledger.get("container_usd"),
            "modal_usd": ledger.get("modal_usd"),
            "stop_usd": LLM_STOP_USD,
            "ledger": "/data/production/llm-ledger.json",
        },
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
    root = Path("/data")
    plans_path = root / "llm" / "plans.jsonl"
    teacher_dir = root / "llm" / "teacher"
    plans_path.parent.mkdir(parents=True, exist_ok=True)
    teacher_dir.mkdir(parents=True, exist_ok=True)
    plans_path.write_text(plans_text, encoding="utf-8")
    for name, text in teacher_files.items():
        (teacher_dir / _teacher_jsonl_name(name)).write_text(text, encoding="utf-8")
    manifest = ingest_teacher(root, plans_path=plans_path, teacher_dir=teacher_dir)
    commercial.commit()
    return manifest


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=1.0,
    memory=4096,
    timeout=86400,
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
    timeout=86400,
    volumes={"/data": commercial},
)
def llm_train_ab() -> dict:
    return llm_lora_h100.remote(800, False)


@app.function(
    image=image,
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    cpu=1.0,
    memory=4096,
    timeout=3600,
    volumes={"/data": commercial},
)
def llm_eval() -> dict:
    return llm_eval_cpu.remote(100)


@app.local_entrypoint()
def main(action: str = "stage1-smoke", steps: int = 20, plans: str = "", teacher_dir: str = ""):
    if action == "prepare-stage1":
        print(prepare_stage1.remote())
    elif action == "stage1-smoke":
        print(stage1_smoke.remote())
    elif action == "stage1-train":
        print(stage1_train.remote(steps))
    elif action == "train-stage1-a100":
        from pipeline.production import run_preflight

        run_preflight(require_lean=True)
        print(orchestrate_stage1.remote())
    elif action == "train-acoustic-a100":
        from pipeline.production import run_preflight

        run_preflight(require_lean=True)
        print(train_acoustic_a100.remote())
    elif action == "prepare-acoustic-data":
        print(prepare_acoustic_data.remote())
    elif action == "train-vocoder-a100":
        from pipeline.production import run_preflight

        run_preflight(require_lean=True)
        print(orchestrate_vocoder.remote())
    elif action == "bench-a100":
        print(bench_a100.remote())
    elif action == "bench-gpus":
        from pipeline.production import run_preflight

        run_preflight(require_lean=True)
        print(bench_gpus.remote())
    elif action == "run-curriculum-dry":
        from pipeline.production import run_preflight

        run_preflight(require_lean=True)
        print(orchestrate_curriculum.remote(True))
    elif action == "run-curriculum":
        from pipeline.production import run_preflight

        run_preflight(require_lean=True)
        print(orchestrate_curriculum.remote(False))
    elif action == "llm-dry":
        from pipeline.production import run_preflight

        run_preflight(require_lean=True)
        if teacher_dir:
            if not plans:
                raise SystemExit("llm-dry に教師を渡すときは --plans と --teacher-dir が要る")
            plans_text = Path(plans).read_text(encoding="utf-8")
            uploaded = {path.name: path.read_text(encoding="utf-8") for path in sorted(Path(teacher_dir).glob("*.jsonl"))}
            if not uploaded:
                raise SystemExit("teacher-dir に JSONL が無い")
            result = llm_dry.remote(plans_text, uploaded)
            ingest = result.get("ingest") or {}
            if ingest.get("printed"):
                print(ingest["printed"])
            print(result)
        else:
            print(llm_dry.remote())
    elif action == "llm-gen":
        from pipeline.production import run_preflight

        run_preflight(require_lean=True)
        print(llm_gen.remote())
    elif action == "llm-train-ab":
        from pipeline.production import run_preflight

        run_preflight(require_lean=True)
        print(llm_train_ab.remote())
    elif action == "llm-eval":
        from pipeline.production import run_preflight

        run_preflight(require_lean=True)
        print(llm_eval.remote())
    elif action == "llm-ingest":
        from pipeline.production import run_preflight

        run_preflight(require_lean=True)
        if not plans or not teacher_dir:
            raise SystemExit("llm-ingest には --plans と --teacher-dir が要る")
        plans_text = Path(plans).read_text(encoding="utf-8")
        teacher_files = {path.name: path.read_text(encoding="utf-8") for path in sorted(Path(teacher_dir).glob("*.jsonl"))}
        print(llm_ingest_remote.remote(plans_text, teacher_files))
    else:
        raise SystemExit(
            "action は run-curriculum-dry / run-curriculum / prepare-stage1 / bench-a100 / bench-gpus / llm-dry / llm-gen / llm-ingest / llm-train-ab / llm-eval"
        )
