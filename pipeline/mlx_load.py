"""safetensors を MLX へ載せる。Mac 以外では形だけ確かめる。"""
from __future__ import annotations

from pathlib import Path


def load_for_mlx(path: Path) -> dict:
    """MLX が入っていれば配列として読む。無ければ numpy で読み、Mac での載せ替えが残ると返す。"""
    try:
        from safetensors.numpy import load_file
    except ImportError as error:
        raise RuntimeError("safetensors が入っていない") from error
    arrays = load_file(str(path))
    try:
        import mlx.core as mx
    except ImportError:
        return {"backend": "numpy", "tensors": len(arrays), "todo": "Mac で mlx.core.array へ載せ、同じ構造の MLX 実装へ渡す"}
    converted = {key: mx.array(value) for key, value in arrays.items()}
    return {"backend": "mlx", "tensors": len(converted)}
