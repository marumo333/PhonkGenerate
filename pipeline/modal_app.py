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
    .pip_install("torch==2.16.0", "safetensors==0.7.0")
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

    started = time.time()
    report = train_stage1_chunk(Path("/data"), container_started=started)
    commercial.commit()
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
    from pipeline.train_production import train_acoustic_production

    report = train_acoustic_production(Path("/data"))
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
def train_vocoder_a100() -> dict:
    from pipeline.train_production import train_vocoder_production

    report = train_vocoder_production(Path("/data"))
    commercial.commit()
    return report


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
    elif action == "train-vocoder-a100":
        from pipeline.production import run_preflight

        run_preflight(require_lean=True)
        print(train_vocoder_a100.remote())
    elif action == "bench-a100":
        print(bench_a100.remote())
    else:
        raise SystemExit(
            "action は prepare-stage1 / stage1-smoke / stage1-train / train-stage1-a100 / train-acoustic-a100 / train-vocoder-a100 / bench-a100"
        )
