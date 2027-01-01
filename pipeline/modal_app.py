"""Modal 上の入口。このファイルを import しても、ジョブは起動しない。

実行するときだけ、手元で次を叩く。

    modal run pipeline/modal_app.py --action stage1-smoke

Freesound を取る prepare-stage1 は、Modal Secret `freesound` を読む。

本学習は A100。起動の前に、手元で Lean と既知解答の試験を通す。
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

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
)
commercial = modal.Volume.from_name("phonkgenerate-commercial", create_if_missing=True)
# 非商用の Volume。段階 1 では使わない。PDMX の J-POP 候補を置くときに使う。
noncommercial = modal.Volume.from_name("phonkgenerate-noncommercial", create_if_missing=True)
# 利用者が Modal に作る。中のキー名は FREESOUND_API_KEY。
freesound_secret = modal.Secret.from_name("freesound")


@app.function(
    image=image,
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
    cpu=1.0,
    memory=4096,
    timeout=86400,
    volumes={"/data": commercial},
)
def orchestrate_stage1(max_chunks: int = 20) -> dict:
    """外側。CPU で校正し、A100 の塊を起動する。校正は最初の塊と重ねてよい。"""
    import time

    from pipeline.orchestrate import decide_after_chunk
    from pipeline.production import load_ledger

    grids = stage1_cpu_prepare.remote()
    calibration_call = stage1_cpu_calibrate.spawn()
    chunks = []
    decision = "continue"
    calibration = None
    for index in range(max_chunks):
        chunk = train_stage1_chunk_a100.remote()
        chunks.append(chunk)
        # 生成音声の評価は、次の判断の前に CPU で行う。参照校正は最初の塊と重ねる。
        evaluation = stage1_cpu_evaluate.spawn()
        if calibration is None:
            calibration = calibration_call.get()
        commercial.reload()
        ledger = load_ledger(Path("/data/production/ledger.json"))
        generated = evaluation.get()
        decision = decide_after_chunk(
            spent_usd=float(ledger.get("spent_usd", 0.0)),
            generated_audio=bool(generated.get("generated_audio")),
            generated_ok=bool(generated.get("generated_ok")),
            chunks_done=index + 1,
            max_chunks=max_chunks,
        )
        if decision != "continue":
            break
    if calibration is None:
        calibration = calibration_call.get()
    return {
        "decision": decision,
        "chunks": chunks,
        "grids": grids,
        "calibration": calibration,
        "passed": decision == "pass",
    }


@app.function(
    image=image,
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
    report = train_vocoder_production(Path("/data"), steps=2 if dry_run else None, container_started=started)
    report.update(close_gpu_bill(Path("/data"), started=started, call_id=call_id, commit=commercial.commit))
    return report


@app.function(
    image=image,
    cpu=2.0,
    memory=8192,
    timeout=1800,
    volumes={"/data": commercial},
)
def vocoder_cpu_evaluate() -> dict:
    """ボコーダの塊のあと。歌唱の合格線は、まだ生成歌声が無いので見ない。"""
    from pipeline.production import VOCODER_MAX_STEPS, load_ledger

    commercial.reload()
    ledger = load_ledger(Path("/data/production/ledger.json"))
    steps = int(ledger.get("vocoder", {}).get("steps_done", 0))
    spent = float(ledger.get("spent_usd", 0.0))
    if spent >= 85.0:
        decision = "stop"
    elif steps >= VOCODER_MAX_STEPS:
        decision = "stop"
    else:
        decision = "continue"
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
    cpu=1.0,
    memory=4096,
    timeout=86400,
    volumes={"/data": commercial},
)
def orchestrate_vocoder() -> dict:
    chunks = []
    decision = "continue"
    while decision == "continue":
        chunk = train_vocoder_chunk_a100.remote()
        chunks.append(chunk)
        evaluation = vocoder_cpu_evaluate.remote()
        decision = evaluation["decision"]
        if chunk.get("stopped") == "max-steps":
            decision = "stop"
    return {"decision": decision, "chunks": chunks, "evaluation": evaluation}


@app.function(
    image=image,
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
        report = train_stage1_chunk(Path("/data"), chunk_steps=2 if dry_run else 100, container_started=started)
    elif stage in {2, 5}:
        report = train_pattern_stage(Path("/data"), stage, steps=2 if dry_run else 100, container_started=started)
    else:
        report = train_acoustic_chunk(Path("/data"), steps=2 if dry_run else None, dry_run=dry_run, container_started=started)
    report.update(close_gpu_bill(Path("/data"), started=started, call_id=call_id, commit=commercial.commit))
    return report


@app.function(
    image=image,
    cpu=2.0,
    memory=16384,
    timeout=3600,
    volumes={"/data": commercial},
)
def evaluate_curriculum_stage(stage: int, dry_run: bool = False) -> dict:
    from pipeline.stage_eval import evaluate_stage

    commercial.reload()
    return evaluate_stage(Path("/data"), stage, dry_run=dry_run)


@app.function(
    image=image,
    cpu=1.0,
    memory=4096,
    timeout=86400,
    volumes={"/data": commercial},
    secrets=[freesound_secret],
)
def orchestrate_curriculum(dry_run: bool = False) -> dict:
    from datetime import datetime, timezone

    from pipeline.billing import reconcile_modal_billing
    from pipeline.curriculum_run import run_curriculum
    from pipeline.train_production import cache_stage1_grids

    started = datetime.now(timezone.utc)
    prepared = prepare_curriculum_data.remote(dry_run)
    stage1_cpu_prepare.remote()

    def train_stage(stage: int, dry: bool):
        return train_curriculum_stage_a100.remote(stage, dry)

    def evaluate(stage: int, dry: bool):
        return evaluate_curriculum_stage.remote(stage, dry)

    def train_vocoder(dry: bool):
        return train_vocoder_chunk_a100.remote(dry)

    def evaluate_vocoder(dry: bool):
        report = vocoder_cpu_evaluate.remote()
        if dry:
            report["decision"] = "stop"
            report["dry_run"] = True
        return report

    result = run_curriculum(
        prepare=lambda dry: prepared,
        train_stage=train_stage,
        evaluate=evaluate,
        train_vocoder=train_vocoder,
        evaluate_vocoder=evaluate_vocoder,
        dry_run=dry_run,
        max_chunks=1 if dry_run else 20,
    )
    commercial.reload()
    result["billing"] = reconcile_modal_billing(Path("/data"), started=started)
    commercial.commit()
    return result


@app.local_entrypoint()
def main(action: str = "stage1-smoke", steps: int = 20):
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
    elif action == "run-curriculum-dry":
        from pipeline.production import run_preflight

        run_preflight(require_lean=True)
        print(orchestrate_curriculum.remote(True))
    elif action == "run-curriculum":
        from pipeline.production import run_preflight

        run_preflight(require_lean=True)
        print(orchestrate_curriculum.remote(False))
    else:
        raise SystemExit(
            "action は run-curriculum-dry / run-curriculum / prepare-stage1 / bench-a100"
        )
