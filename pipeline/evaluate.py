"""生成曲の評価。許可した道具だけを使う。

常に動くのは NumPy の指標。librosa 1.1.0 と mir_eval 0.8.2 は、入っているときだけ使う。
CLAP と Whisper は Transformers 経由とし、モデルが無い環境では呼ばない。
"""
from __future__ import annotations

import numpy as np

CLAP_MODEL = "laion/clap-htsat-unfused"
PINNED = {"librosa": "1.1.0", "mir_eval": "0.8.2"}


def chroma_key(chroma: np.ndarray) -> int:
    """12 次元クロマの平均が最大のピッチクラスを、調の主音候補として返す。"""
    values = np.asarray(chroma, dtype=np.float64)
    if values.ndim == 2:
        values = values.mean(axis=1)
    if values.shape != (12,):
        raise ValueError("クロマは 12 次元")
    return int(np.argmax(values))


def scale_hit_rate(pitches: np.ndarray, allowed: set[int]) -> float:
    """MIDI 音高のうち、許したピッチクラスに入る割合。"""
    notes = np.asarray(pitches, dtype=np.int64)
    if notes.size == 0:
        raise ValueError("音高が空")
    hits = sum(int(note) % 12 in allowed for note in notes)
    return hits / notes.size


def rhythm_regularity(onsets: np.ndarray) -> float:
    """オンセット間隔のばらつき。0 に近いほど一定。"""
    times = np.asarray(onsets, dtype=np.float64)
    if times.size < 3:
        raise ValueError("オンセットが足りない")
    gaps = np.diff(np.sort(times))
    mean = float(gaps.mean())
    if mean == 0:
        raise ValueError("オンセットが重なっている")
    return float(gaps.std() / mean)


def frechet_distance(real: np.ndarray, generated: np.ndarray) -> float:
    """埋め込み集合の Fréchet 距離。共分散は NumPy で出す。"""
    left = np.asarray(real, dtype=np.float64)
    right = np.asarray(generated, dtype=np.float64)
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
        raise ValueError("埋め込みは同じ次元の 2 次元配列")
    mu_l, mu_r = left.mean(axis=0), right.mean(axis=0)
    cov_l = np.cov(left, rowvar=False)
    cov_r = np.cov(right, rowvar=False)
    diff = mu_l - mu_r
    # 対称行列の平方根は固有値で取る。SciPy は使ってもよいが、ここは NumPy に閉じる。
    cov_mean = _sqrtm_psd(cov_l @ cov_r)
    return float(diff @ diff + np.trace(cov_l + cov_r - 2 * cov_mean))


def _sqrtm_psd(matrix: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrix)
    values = np.clip(values, 0, None)
    return (vectors * np.sqrt(values)) @ vectors.T


def optional_versions() -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for name in PINNED:
        try:
            module = __import__(name)
        except ImportError:
            found[name] = None
        else:
            found[name] = getattr(module, "__version__", "unknown")
    return found
