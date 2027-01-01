"""外側の評価。合格は、モデルが生成した音声で見る。

つくよみちゃんのレンダリングは、CER の参照にだけ使う。
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import numpy as np
import torch

from pipeline.cost import STOP_USD
from pipeline.evaluate import beat_f_measure, detect_pitch, detect_tempo_beats
from pipeline.loops import decode_mono, write_wav
from pipeline.production import load_ledger
from pipeline.tempo import beat_grid

PITCH_MIN = 0.90
TEMPO_ERR_MAX = 1.0
BEAT_F_MIN = 0.90
CER_MARGIN = 0.10
CER_CAP = 0.20
WHISPER_ID = "openai/whisper-large-v3-turbo"
WHISPER_REV = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"


def cer_limit(reference_cer: float) -> float:
    return min(reference_cer + CER_MARGIN, CER_CAP)


def normalize_cer_text(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text)
    chars = []
    for char in folded:
        if char.isspace():
            continue
        if char == "ー":
            chars.append(char)
            continue
        category = unicodedata.category(char)
        if category.startswith("P") or category.startswith("S"):
            continue
        code = ord(char)
        if 0x30A1 <= code <= 0x30F6:
            char = chr(code - 0x60)
        chars.append(char)
    return "".join(chars)


def pitch_hit_rate(heard: np.ndarray, expected: np.ndarray, *, cents: float = 50.0) -> float:
    heard = np.asarray(heard, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if heard.size == 0 or heard.size != expected.size:
        return 0.0
    delta = np.abs(1200.0 * np.log2(np.clip(heard, 1e-6, None) / np.clip(expected, 1e-6, None)))
    return float(np.mean(delta <= cents))


def evaluate_stage(root: Path, stage: int, *, dry_run: bool) -> dict:
    ledger = load_ledger(root / "production" / "ledger.json")
    spent = float(ledger.get("spent_usd", 0.0))
    if spent >= STOP_USD:
        return {"stage": stage, "decision": "stop", "reason": "80 ドルの投影停止", "spent_usd": spent}
    out = root / "production" / "eval" / f"stage{stage}"
    out.mkdir(parents=True, exist_ok=True)
    if stage in {1, 2, 5}:
        report = _evaluate_rhythm(root, stage, out)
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


def _evaluate_rhythm(root: Path, stage: int, out: Path) -> dict:
    checkpoint = _pattern_checkpoint(root, stage)
    if checkpoint is None:
        return {
            "stage": stage,
            "passed": False,
            "source_kind": "generated",
            "reason": "パターンモデルのチェックポイントが無く、生成音声を作れない",
        }
    wav = out / "generated.wav"
    bpm = 120.0
    _render_pattern(checkpoint, wav, bpm)
    audio = decode_mono(wav, 44100)
    tempo, beats = detect_tempo_beats(audio, 44100)
    tempo_error = abs(float(tempo) - bpm)
    reference = np.asarray(beat_grid(bpm, audio.size / 44100))
    f_measure = beat_f_measure(reference, beats)
    ok = tempo_error <= TEMPO_ERR_MAX and f_measure >= BEAT_F_MIN
    return {
        "stage": stage,
        "tempo_error": tempo_error,
        "beat_f": f_measure,
        "passed": ok,
        "generated": str(wav),
        "source_kind": "generated",
    }


def _pattern_checkpoint(root: Path, stage: int) -> Path | None:
    candidates = [
        root / "production" / f"stage{stage}" / "pattern.pt",
        root / "production" / "stage1" / "stage1.pt",
        root / "production" / f"stage{stage}" / "stage1.pt",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _render_pattern(checkpoint: Path, wav: Path, bpm: float) -> None:
    from pipeline.stage1 import LoopPatternModel

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = LoopPatternModel()
    model.load_state_dict(payload["model"])
    model.eval()
    grid = torch.zeros(1, 16, 3)
    with torch.no_grad():
        predicted = torch.sigmoid(model(grid))[0]
    sr = 44100
    seconds = 4.0
    audio = np.zeros(int(seconds * sr), dtype=np.float32)
    step = seconds / predicted.size(0)
    for index, active in enumerate(predicted[:, 0].tolist()):
        if active < 0.5:
            continue
        start = int(index * step * sr)
        audio[start : start + int(0.01 * sr)] = 0.9
    if not np.any(audio):
        # 予測が空でも、生成した無音を判定に渡す。固定クリックにはしない。
        audio[0] = 0.0
    write_wav(wav, audio, sr)


def _evaluate_singing(root: Path, stage: int, out: Path) -> dict:
    acoustic = root / "production" / "acoustic" / "acoustic.pt"
    vocoder = root / "production" / "vocoder" / "vocoder.pt"
    renders = sorted((root / "commercial" / "renders").glob("*.wav"))
    if not acoustic.exists() or not vocoder.exists():
        return {
            "stage": stage,
            "passed": False,
            "source_kind": "generated",
            "reason": "音響モデルかボコーダのチェックポイントが無く、生成した歌声を作れない",
        }
    if not renders:
        return {"stage": stage, "passed": False, "source_kind": "generated", "reason": "CER の参照になるレンダリングが無い"}
    reference_wav = renders[0]
    labels = json.loads(reference_wav.with_name(reference_wav.stem + ".labels.json").read_text(encoding="utf-8"))
    generated = out / "generated.wav"
    _render_singing(acoustic, vocoder, labels, generated)
    audio = decode_mono(generated, 44100)
    f0, voiced = detect_pitch(audio, 44100)
    expected = _expected_f0(labels, f0.size, audio.size / 44100)
    heard = np.where(voiced, f0, 0.0)
    rate = pitch_hit_rate(heard[voiced], expected[voiced]) if np.any(voiced) else 0.0
    generated_cer = _cer(generated, labels)
    reference_cer = _cer(reference_wav, labels)
    if generated_cer is None or reference_cer is None:
        return {
            "stage": stage,
            "passed": False,
            "source_kind": "generated",
            "reason": "whisper-large-v3-turbo が無く、CER を測れない",
            "pitch_rate": rate,
            "generated": str(generated),
            "reference_kind": "tsukuyomi-render",
        }
    limit = cer_limit(reference_cer)
    ok = rate >= PITCH_MIN and generated_cer <= limit
    return {
        "stage": stage,
        "pitch_rate": rate,
        "cer": generated_cer,
        "reference_cer": reference_cer,
        "cer_limit": limit,
        "passed": ok,
        "generated": str(generated),
        "source_kind": "generated",
        "reference_kind": "tsukuyomi-render",
    }


def _expected_f0(labels: dict, frames: int, duration: float) -> np.ndarray:
    expected = np.zeros(frames, dtype=np.float64)
    if frames == 0 or duration <= 0:
        return expected
    for label in labels["labels"]:
        start = int(float(label["start_sec"]) / duration * frames)
        end = int((float(label["start_sec"]) + float(label["duration_sec"])) / duration * frames)
        hz = 440.0 * (2 ** ((int(label["note"]) - 69) / 12.0))
        expected[max(0, start) : min(frames, max(start + 1, end))] = hz
    return expected


def _render_singing(acoustic_path: Path, vocoder_path: Path, labels: dict, wav: Path) -> None:
    from pipeline.curriculum_data import _phoneme_id
    from pipeline.diffusion import ShallowDiffusionAcoustic
    from pipeline.vocoder import BigVGANBase44k

    phones = [_phoneme_id(str(label["phoneme"])) for label in labels["labels"]]
    pitches = [int(label["note"]) for label in labels["labels"]]
    durations = [max(1, int(round(float(label["duration_sec"]) * 44100 / 512))) for label in labels["labels"]]
    frames = max(32, sum(durations))
    device = "cpu"
    model = ShallowDiffusionAcoustic().to(device)
    payload = torch.load(acoustic_path, map_location=device, weights_only=True)
    model.load_state_dict(payload["model"])
    model.eval()
    ph = torch.tensor([phones], dtype=torch.long)
    pitch = torch.tensor([pitches], dtype=torch.long)
    dur = torch.tensor([durations], dtype=torch.long)
    with torch.no_grad():
        mel = model.sample(ph, pitch, dur, frames)
        generator = BigVGANBase44k()
        voc = torch.load(vocoder_path, map_location=device, weights_only=True)
        generator.load_state_dict(voc["generator"])
        generator.eval()
        wave = generator(mel.transpose(1, 2))[0, 0].cpu().numpy()
    write_wav(wav, wave.astype(np.float32), 44100)


def _cer(wav: Path, labels: dict) -> float | None:
    try:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
    except ImportError:
        return None
    processor = WhisperProcessor.from_pretrained(WHISPER_ID, revision=WHISPER_REV)
    model = WhisperForConditionalGeneration.from_pretrained(WHISPER_ID, revision=WHISPER_REV)
    audio = decode_mono(wav, 16000)
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        ids = model.generate(inputs.input_features, language="ja", temperature=0.0)
    text = processor.batch_decode(ids, skip_special_tokens=True)[0]
    reference = normalize_cer_text("".join(str(label["phoneme"]) for label in labels["labels"]))
    heard = normalize_cer_text(text)
    return _edit(reference, heard) / max(1, len(reference))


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
