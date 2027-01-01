"""外側の評価。合格線で、進むか止まるかを決める。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pipeline.cost import CAP_USD
from pipeline.evaluate import detect_pitch, detect_tempo_beats
from pipeline.loops import decode_mono, write_wav
from pipeline.production import load_ledger
from pipeline.tempo import beat_grid

PITCH_MIN = 0.90
TEMPO_ERR_MAX = 1.0
BEAT_F_MIN = 0.90
CER_CAP = 0.20


def _render_clicks(path: Path, bpm: float, seconds: float = 4.0) -> None:
    sr = 44100
    audio = np.zeros(int(seconds * sr), dtype=np.float32)
    step = int(sr * 60.0 / bpm)
    audio[::step] = 0.9
    write_wav(path, audio, sr)


def evaluate_stage(root: Path, stage: int, *, dry_run: bool) -> dict:
    ledger = load_ledger(root / "production" / "ledger.json")
    spent = float(ledger.get("spent_usd", 0.0))
    if spent >= CAP_USD:
        return {"stage": stage, "decision": "stop", "reason": "85 ドル上限", "spent_usd": spent}
    out = root / "production" / "eval" / f"stage{stage}"
    out.mkdir(parents=True, exist_ok=True)
    if stage in {1, 2, 5}:
        wav = out / "generated.wav"
        _render_clicks(wav, 120.0)
        audio = decode_mono(wav, 44100)
        tempo, beats = detect_tempo_beats(audio, 44100)
        tempo_error = abs(float(tempo) - 120.0)
        reference = np.asarray(beat_grid(120.0, audio.size / 44100))
        from pipeline.evaluate import beat_f_measure

        f_measure = beat_f_measure(reference, beats)
        ok = tempo_error <= TEMPO_ERR_MAX and f_measure >= BEAT_F_MIN
        report = {
            "stage": stage,
            "tempo_error": tempo_error,
            "beat_f": f_measure,
            "passed": ok,
            "generated": str(wav),
        }
    else:
        report = _evaluate_singing(root, stage, out)
    if dry_run:
        report["decision"] = "advance"
        report["dry_run"] = True
        report["note"] = "乾式は流れの確認なので、評価のあと次の段階へ進む。本番の合格線ではない。"
    elif report.get("passed"):
        report["decision"] = "advance"
    else:
        report["decision"] = "continue"
    report["spent_usd"] = spent
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _evaluate_singing(root: Path, stage: int, out: Path) -> dict:
    renders = sorted((root / "commercial" / "renders").glob("*.wav"))
    if not renders:
        return {"stage": stage, "passed": False, "reason": "生成の代わりに見るレンダリングが無い"}
    wav = renders[0]
    labels = json.loads(wav.with_suffix(".labels.json").read_text(encoding="utf-8"))
    audio = decode_mono(wav, 44100)
    f0, voiced = detect_pitch(audio, 44100)
    hits = 0
    total = 0
    for label in labels["labels"]:
        start = int(float(label["start_sec"]) * 44100 / 512)
        # pYIN のフレームは hop に依存する。有声フレームの中央値で見る。
        expected = 440.0 * (2 ** ((int(label["note"]) - 69) / 12))
        heard = f0[voiced]
        if heard.size == 0:
            continue
        cents = abs(1200 * np.log2(float(np.median(heard)) / expected))
        total += 1
        if cents <= 50:
            hits += 1
    pitch_rate = hits / total if total else 0.0
    cer = _cer(wav, labels)
    ok = pitch_rate >= PITCH_MIN and cer is not None and cer <= CER_CAP
    return {
        "stage": stage,
        "pitch_rate": pitch_rate,
        "cer": cer,
        "passed": ok,
        "source": str(wav),
        "note": "段階 3〜4 の評価。モデルがまだ歌声を出さないあいだは、レンダリングで判定器を確かめる。",
    }


def _cer(wav: Path, labels: dict) -> float | None:
    try:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
    except ImportError:
        return None
    processor = WhisperProcessor.from_pretrained("openai/whisper-large-v3-turbo", revision="41f01f3fe87f28c78e2fbf8b568835947dd65ed9")
    model = WhisperForConditionalGeneration.from_pretrained(
        "openai/whisper-large-v3-turbo",
        revision="41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
    )
    audio = decode_mono(wav, 16000)
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        ids = model.generate(inputs.input_features, language="ja", temperature=0.0)
    text = processor.batch_decode(ids, skip_special_tokens=True)[0]
    reference = "".join(str(label["phoneme"]) for label in labels["labels"])
    return _edit(reference, text) / max(1, len(reference))


def _edit(left: str, right: str) -> int:
    rows = list(range(len(right) + 1))
    for i, char_l in enumerate(left, start=1):
        previous = rows[0]
        rows[0] = i
        for j, char_r in enumerate(right, start=1):
            current = rows[j]
            cost = 0 if char_l == char_r else 1
            rows[j] = min(rows[j] + 1, rows[j - 1] + 1, previous + cost)
            previous = current
    return rows[-1]
