"""Modal 上の入口。このファイルを import しても、ジョブは起動しない。

実行するときだけ、手元で次を叩く。

    modal run pipeline/modal_app.py --action stage1-smoke

本学習の A100 ジョブは、費用の試行と planned_steps が決まるまで起動しない。
"""
from __future__ import annotations

from pathlib import Path

import modal

app = modal.App("phonkgenerate-train")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install("torch==2.9.1", "numpy", "safetensors")
    .add_local_python_source("pipeline")
)
commercial = modal.Volume.from_name("phonkgenerate-commercial", create_if_missing=True)
# 非商用の Volume。段階 1 では使わない。PDMX の J-POP 候補を置くときに使う。
noncommercial = modal.Volume.from_name("phonkgenerate-noncommercial", create_if_missing=True)


@app.function(
    image=image,
    cpu=2.0,
    memory=16384,
    timeout=1800,
    volumes={"/data": commercial},
)
def prepare_stage1() -> dict:
    from pipeline.download import download_stage1

    manifest = download_stage1(Path("/data"))
    commercial.commit()
    return {"items": len(manifest["items"])}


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


@app.local_entrypoint()
def main(action: str = "stage1-smoke"):
    if action == "prepare-stage1":
        print(prepare_stage1.remote())
    elif action == "stage1-smoke":
        print(stage1_smoke.remote())
    else:
        raise SystemExit("action は prepare-stage1 か stage1-smoke")
