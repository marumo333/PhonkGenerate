"""生成曲の評価。許可した道具だけを使う。

NumPy の指標は常に動く。CI と既知解答の試験は、librosa 1.1.0 と mir_eval 0.8.2 を必須にする。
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
    cov_mean = _sqrtm_psd(cov_l @ cov_r)
    return float(diff @ diff + np.trace(cov_l + cov_r - 2 * cov_mean))


def _sqrtm_psd(matrix: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrix)
    values = np.clip(values, 0, None)
    return (vectors * np.sqrt(values)) @ vectors.T


def require_pinned() -> dict[str, str]:
    """固定版が入っていなければ止める。版が違っても止める。"""
    found: dict[str, str] = {}
    for name, expected in PINNED.items():
        module = __import__(name)
        version = getattr(module, "__version__", "")
        if version != expected:
            raise RuntimeError(f"{name} は {expected} が必要。入っているのは {version or '不明'}")
        found[name] = version
    return found


BEAT_HOP = 512


def _pad_audio_for_beats(audio: np.ndarray, sample_rate: int, hop_length: int = BEAT_HOP) -> np.ndarray:
    """hop の倍数まで伸ばし、平滑窓がオンセット包絡より長いときはさらに伸ばす。

    librosa 1.1.0 の beat_track は、窓が包絡より長いと
    ``cannot assign slice of shape`` で落ちる。末尾の無音を足すだけで、先頭は動かさない。
    """
    import librosa

    padded = np.asarray(audio, dtype=np.float32)
    if padded.size == 0:
        return padded
    remainder = padded.size % hop_length
    if remainder:
        padded = np.pad(padded, (0, hop_length - remainder))
    for _ in range(16):
        envelope = librosa.onset.onset_strength(y=padded, sr=sample_rate, hop_length=hop_length)
        if not np.any(envelope):
            return padded
        tempo = float(
            np.atleast_1d(
                librosa.feature.tempo(onset_envelope=envelope, sr=sample_rate, hop_length=hop_length)
            )[0]
        )
        if tempo <= 0:
            return padded
        frames_per_beat = float(np.round((sample_rate / hop_length) * 60.0 / tempo))
        window = int(2 * frames_per_beat + 1)
        if envelope.size >= window:
            return padded
        missing = window - int(envelope.size) + 1
        padded = np.pad(padded, (0, missing * hop_length))
    return padded


def detect_tempo_beats(audio: np.ndarray, sample_rate: int) -> tuple[float, np.ndarray]:
    require_pinned()
    import librosa

    prepared = _pad_audio_for_beats(audio, sample_rate)
    tempo, beats = librosa.beat.beat_track(y=prepared, sr=sample_rate, hop_length=BEAT_HOP, units="time")
    limit = np.asarray(audio).size / float(sample_rate)
    beat_times = np.asarray(beats, dtype=np.float64)
    beat_times = beat_times[beat_times < limit]
    return float(np.atleast_1d(tempo)[0]), beat_times


def detect_pitch(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    require_pinned()
    import librosa

    f0, voiced, _ = librosa.pyin(
        np.asarray(audio, dtype=np.float32),
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sample_rate,
    )
    return np.asarray(f0, dtype=np.float64), np.asarray(voiced, dtype=bool)


def chroma(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    require_pinned()
    import librosa

    return np.asarray(librosa.feature.chroma_cqt(y=np.asarray(audio, dtype=np.float32), sr=sample_rate), dtype=np.float64)


def beat_f_measure(reference: np.ndarray, estimated: np.ndarray) -> float:
    require_pinned()
    import mir_eval

    if estimated.size == 0 or reference.size == 0:
        return 0.0
    return float(mir_eval.beat.f_measure(reference, estimated))


def note_f_measure(
    ref_intervals: np.ndarray,
    ref_pitches: np.ndarray,
    est_intervals: np.ndarray,
    est_pitches: np.ndarray,
) -> float:
    require_pinned()
    import mir_eval

    _precision, _recall, f_measure, _overlap = mir_eval.transcription.precision_recall_f1_overlap(
        ref_intervals,
        ref_pitches,
        est_intervals,
        est_pitches,
        offset_ratio=None,
    )
    return float(f_measure)


def notes_from_pitch(f0: np.ndarray, voiced: np.ndarray, times: np.ndarray) -> list[tuple[float, float, float]]:
    """連続して有声の区間を、1 音とみなす。"""
    notes: list[tuple[float, float, float]] = []
    start: float | None = None
    pitches: list[float] = []
    for time, flag, pitch in zip(times, voiced, f0, strict=True):
        if flag and start is None:
            start = float(time)
            pitches = [float(pitch)]
        elif flag:
            pitches.append(float(pitch))
        elif start is not None:
            notes.append((start, float(time), float(np.median(pitches))))
            start = None
            pitches = []
    if start is not None:
        notes.append((start, float(times[-1]), float(np.median(pitches))))
    return notes
