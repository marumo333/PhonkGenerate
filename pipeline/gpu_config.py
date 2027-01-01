"""本番の GPU。bench-gpus の結果が来るまでは A100 40GB。"""
from __future__ import annotations

import json
from pathlib import Path

DEFAULT_GPU = "A100-40GB"


def choice_path(root: Path) -> Path:
    return root / "production" / "gpu.json"


def load_gpu_choice(root: Path) -> str:
    path = choice_path(root)
    if not path.exists():
        return DEFAULT_GPU
    payload = json.loads(path.read_text(encoding="utf-8"))
    return str(payload.get("gpu") or DEFAULT_GPU)


def save_gpu_choice(root: Path, gpu: str, extra: dict | None = None) -> Path:
    path = choice_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"gpu": gpu}
    if extra:
        payload.update(extra)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path
