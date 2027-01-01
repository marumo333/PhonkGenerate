"""レンダリングの品質ゲート。落ちたものは学習に入れない。

見るのは、pYIN の音高と楽譜の差、クリップ、無音、ラベルと長さの一致。
人の抜き取り聴取は、この関数の外で行う。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pipeline.evaluate import detect_pitch
from pipeline.loops import decode_mono

# 2027-01-01 の測定で決める。測定前は置かない。呼び出し側が渡す。
CLIP_PEAK = 0.99
SILENCE_RMS = 1e-4
DURATION_TOL_SEC = 0.05
MEASURED_SHARE_MIN = 0.5


def midi_to_hz(note: int) -> float:
    return 440.0 * (2.0 ** ((note - 69) / 12.0))


def judge_render(
    wav_path: Path,
    labels: dict,
    *,
    pitch_tol_cents: float,
) -> dict:
    audio = decode_mono(wav_path, int(labels.get("sample_rate", 44100)))
    sample_rate = int(labels.get("sample_rate", 44100))
    reasons: list[str] = []
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
    if peak >= CLIP_PEAK:
        reasons.append(f"クリップ peak={peak:.4f}")
    if rms < SILENCE_RMS:
        reasons.append(f"無音 rms={rms:.6f}")
    wav_sec = audio.size / sample_rate
    label_sec = float(labels["duration_sec"])
    if abs(wav_sec - label_sec) > DURATION_TOL_SEC:
        reasons.append(f"長さがラベルと違う wav={wav_sec:.3f} label={label_sec:.3f}")
    pitch_errors = []
    too_short = 0
    for label in labels["labels"]:
        # 子音の直後、次の音の先行発音より前を見る。
        anchor = float(label.get("vowel_sec", label["start_sec"]))
        start_sec = anchor + 0.04
        end_sec = anchor + min(0.16, max(0.08, 0.45 * float(label["duration_sec"])))
        start = int(round(start_sec * sample_rate))
        end = int(round(end_sec * sample_rate))
        clip = audio[start:end]
        # 短すぎる音は測れないだけで、不合格ではない。数だけ見る。
        if clip.size < sample_rate // 20:
            too_short += 1
            continue
        f0, voiced = detect_pitch(clip, sample_rate)
        heard = f0[voiced]
        if heard.size == 0:
            reasons.append("音高が取れない: " + label["phoneme"])
            continue
        measured = float(np.median(heard))
        target = midi_to_hz(int(label["note"]))
        cents = 1200.0 * np.log2(measured / target)
        pitch_errors.append(abs(float(cents)))
        if abs(cents) > pitch_tol_cents:
            reasons.append(f"音高が外れる {label['phoneme']} {cents:.1f} cent")
    measured_share = 1.0 - too_short / len(labels["labels"]) if labels["labels"] else 0.0
    if measured_share < MEASURED_SHARE_MIN:
        reasons.append(f"音高を測れる音が少ない {measured_share:.2f}")
    return {
        "measured_share": measured_share,
        "ok": not reasons,
        "reasons": reasons,
        "peak": peak,
        "rms": rms,
        "wav_sec": wav_sec,
        "label_sec": label_sec,
        "pitch_abs_cents_max": max(pitch_errors) if pitch_errors else None,
        "pitch_abs_cents_median": float(np.median(pitch_errors)) if pitch_errors else None,
        "train": not reasons,
    }


def exclude_failed(reports: list[dict]) -> list[dict]:
    return [report for report in reports if report.get("ok")]


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
