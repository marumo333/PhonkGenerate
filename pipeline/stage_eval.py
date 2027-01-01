"""外側の評価。合格は、モデルが生成した音声で見る。

歌唱は、学習に入れない評価用の文（50 以上）を全部生成して見る。
つくよみちゃんのレンダリングは、CER の参照にだけ使う。
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import numpy as np
import torch

from pipeline.eval_scores import MIN_PHRASES
from pipeline.evaluate import beat_f_measure, detect_pitch, detect_tempo_beats
from pipeline.fsio import atomic_write_json
from pipeline.loops import BANDS, STEPS, decode_mono, write_wav
from pipeline.manifest import sha256_file
from pipeline.paths import cost_ledger_path, train_dir
from pipeline.phonemes import label_frames
from pipeline.production import load_ledger
from pipeline.tempo import beat_grid

PITCH_MIN = 0.90
TEMPO_ERR_MAX = 1.0
BEAT_F_MIN = 0.90
CER_MARGIN = 0.10
CER_CAP = 0.20
PHRASE_CER_MAX = 0.30
PHRASE_SHARE_MIN = 0.80
WHISPER_ID = "openai/whisper-large-v3-turbo"
WHISPER_REV = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
# パターンの判定で試すテンポ。1 ステップは学習の格子と同じ 16 分音符。
EVAL_BPMS = (100.0, 120.0, 140.0)
PATTERN_STEPS = 128
LOW_BAR_SHARE_MIN = 0.5
DRY_PHRASES = 2
HOP_SEC = 512 / 44100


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


def pitch_hits(heard: np.ndarray, expected: np.ndarray, *, cents: float = 50.0) -> tuple[int, int]:
    """基準で有声の全フレームを分母にする。予測が無声のフレームは外れに数える。

    mir_eval の `raw pitch accuracy` と同じ定義。0 以下は無声。
    """
    heard = np.asarray(heard, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if heard.size != expected.size:
        raise ValueError("音高の長さが違う")
    voiced = expected > 0
    sung = voiced & (heard > 0)
    delta = np.full(expected.shape, np.inf)
    delta[sung] = np.abs(1200.0 * np.log2(heard[sung] / expected[sung]))
    return int(np.sum(delta <= cents)), int(np.sum(voiced))


def pitch_hit_rate(heard: np.ndarray, expected: np.ndarray, *, cents: float = 50.0) -> float:
    hits, total = pitch_hits(heard, expected, cents=cents)
    return hits / total if total else 0.0


def evaluate_stage(root: Path, stage: int, *, dry_run: bool, transcribe=None) -> dict:
    # 支出の判定は、呼び出し側が予約の前にする。ここの値には、この評価の予約も入っている。
    spent = float(load_ledger(cost_ledger_path(root)).get("spent_usd", 0.0))
    train = train_dir(root, dry_run=dry_run)
    out = train / "eval" / f"stage{stage}"
    out.mkdir(parents=True, exist_ok=True)
    if stage in {1, 2, 5}:
        report = _evaluate_rhythm(train, stage, out)
    else:
        report = _evaluate_singing(
            root, train, stage, out, transcribe=transcribe or WhisperTranscriber(), limit=DRY_PHRASES if dry_run else None
        )
    if dry_run:
        report["decision"] = "advance"
        report["dry_run"] = True
        report["note"] = "乾式は流れの確認なので、評価のあと次の段階へ進む。本番の合格線ではない。"
    elif report.get("passed"):
        report["decision"] = "advance"
    else:
        report["decision"] = "continue"
    report["spent_usd"] = spent
    atomic_write_json(out / "report.json", report)
    return report


def _pattern_checkpoint(train: Path, stage: int) -> Path | None:
    """段階ごとの重みだけを使う。別の段階の重みで代用しない。"""
    name = "stage1.pt" if stage == 1 else "pattern.pt"
    path = train / f"stage{stage}" / name
    return path if path.exists() else None


def _evaluate_rhythm(train: Path, stage: int, out: Path) -> dict:
    checkpoint = _pattern_checkpoint(train, stage)
    if checkpoint is None:
        return {
            "stage": stage,
            "passed": False,
            "source_kind": "generated",
            "reason": "パターンモデルのチェックポイントが無く、生成音声を作れない",
        }
    grid = generate_grid(checkpoint, PATTERN_STEPS)
    problem = degenerate_grid(grid)
    rows = []
    for bpm in EVAL_BPMS:
        wav = out / f"generated-{int(bpm)}.wav"
        render_grid(grid, wav, bpm)
        audio = decode_mono(wav, 44100)
        if np.any(audio):
            tempo, beats = detect_tempo_beats(audio, 44100)
        else:
            tempo, beats = 0.0, np.asarray([])
        tempo_error = abs(float(tempo) - bpm)
        reference = np.asarray(beat_grid(bpm, audio.size / 44100))
        f_measure = beat_f_measure(reference, beats) if len(beats) else 0.0
        rows.append({"bpm": bpm, "tempo_error": tempo_error, "beat_f": f_measure, "generated": str(wav)})
    ok = problem is None and all(r["tempo_error"] <= TEMPO_ERR_MAX and r["beat_f"] >= BEAT_F_MIN for r in rows)
    report = {
        "stage": stage,
        "tempo_error": max(r["tempo_error"] for r in rows),
        "beat_f": min(r["beat_f"] for r in rows),
        "by_bpm": rows,
        "passed": ok,
        "source_kind": "generated",
        "checkpoint": str(checkpoint),
    }
    if problem:
        report["reason"] = problem
    return report


def generate_grid(checkpoint: Path, steps: int) -> np.ndarray:
    """拍の頭のキック 1 つから、次のステップを自分の出力で順に伸ばす。"""
    from pipeline.stage1 import LoopPatternModel

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = LoopPatternModel()
    model.load_state_dict(payload["model"])
    model.eval()
    grid = torch.zeros(1, 1, BANDS)
    grid[0, 0, 0] = 1.0
    with torch.no_grad():
        while grid.size(1) < steps:
            following = (torch.sigmoid(model(grid)[:, -1:]) > 0.5).float()
            grid = torch.cat([grid, following], dim=1)
    return grid[0].numpy()


def degenerate_grid(grid: np.ndarray) -> str | None:
    """全部鳴る、低域がほとんど鳴らない、全ステップが同じ出力は、拍が合っても合格にしない。

    先頭のキックは生成の種なので数えない。低域は半分以上の小節で鳴ること。
    """
    low = grid[:, 0].copy()
    low[0] = 0
    if np.all(low[1:] > 0):
        return "低域が全部鳴る"
    bars = [np.any(low[start : start + STEPS] > 0) for start in range(0, low.size, STEPS)]
    if np.mean(bars) < LOW_BAR_SHARE_MIN:
        return "低域が鳴る小節が少なすぎる"
    if np.all(grid == grid[0]):
        return "全ステップが同じ"
    return None


def render_grid(grid: np.ndarray, wav: Path, bpm: float) -> None:
    sr = 44100
    step = 60.0 / bpm / 4.0
    audio = np.zeros(int(round(grid.shape[0] * step * sr)), dtype=np.float32)
    sounds = ((60.0, 28.0, 0.9), (1800.0, 60.0, 0.15), (6000.0, 90.0, 0.08))
    for index, row in enumerate(grid):
        start = int(round(index * step * sr))
        for band, (freq, decay, level) in enumerate(sounds):
            if row[band] < 0.5:
                continue
            length = min(int(0.06 * sr), audio.size - start)
            t = np.arange(length) / sr
            audio[start : start + length] += (level * np.exp(-t * decay) * np.sin(2 * np.pi * freq * t)).astype(np.float32)
            if band == 0:
                click = min(int(0.006 * sr), audio.size - start)
                audio[start : start + click] += 0.4
    write_wav(wav, audio, sr)


class WhisperTranscriber:
    """Whisper を一度だけ読み、音声ファイルを書き起こす。"""

    def __init__(self):
        self._loaded = None

    def __call__(self, wav: Path) -> str:
        if self._loaded is None:
            from transformers import WhisperForConditionalGeneration, WhisperProcessor

            processor = WhisperProcessor.from_pretrained(WHISPER_ID, revision=WHISPER_REV)
            model = WhisperForConditionalGeneration.from_pretrained(WHISPER_ID, revision=WHISPER_REV)
            model.eval()
            self._loaded = (processor, model)
        processor, model = self._loaded
        audio = decode_mono(wav, 16000)
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            ids = model.generate(inputs.input_features, language="ja", temperature=0.0)
        return processor.batch_decode(ids, skip_special_tokens=True)[0]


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


def voiced_expected(labels: dict, reference: np.ndarray, frames: int, duration: float, sample_rate: int = 44100):
    """楽譜の音高を、参照の歌声が有声のフレームだけに置く。無声の子音は数えない。"""
    expected = _expected_f0(labels, frames, duration)
    _f0, voiced = detect_pitch(reference, sample_rate)
    mask = np.zeros(frames, dtype=bool)
    length = min(frames, voiced.size)
    mask[:length] = voiced[:length]
    expected[~mask] = 0.0
    return expected


def reference_pitch_rate(renders: list[Path]) -> float:
    """UTAU の参照そのものが、楽譜の音高にどれだけ乗っているか。"""
    hits = total = 0
    for wav in renders:
        labels = json.loads(wav.with_name(wav.stem + ".labels.json").read_text(encoding="utf-8"))
        audio = decode_mono(wav, 44100)
        f0, voiced = detect_pitch(audio, 44100)
        expected = voiced_expected(labels, audio, f0.size, audio.size / 44100)
        phrase_hits, phrase_total = pitch_hits(np.where(voiced, f0, 0.0), expected)
        hits += phrase_hits
        total += phrase_total
    return hits / total if total else 0.0


def _load_singers(acoustic_path: Path, vocoder_path: Path):
    from pipeline.diffusion import ShallowDiffusionAcoustic
    from pipeline.vocoder import BigVGANBase44k

    model = ShallowDiffusionAcoustic()
    model.load_state_dict(torch.load(acoustic_path, map_location="cpu", weights_only=True)["model"])
    model.eval()
    generator = BigVGANBase44k()
    generator.load_state_dict(torch.load(vocoder_path, map_location="cpu", weights_only=True)["generator"])
    generator.eval()
    return model, generator


def _render_singing(model, generator, labels: dict, wav: Path) -> None:
    phones, pitches, durations = label_frames(labels["labels"], hop_sec=HOP_SEC)
    frames = max(32, sum(durations))
    ph = torch.tensor([phones], dtype=torch.long)
    pitch = torch.tensor([pitches], dtype=torch.long)
    dur = torch.tensor([durations], dtype=torch.long)
    with torch.no_grad():
        mel = model.sample(ph, pitch, dur, frames)
        wave = generator(mel.transpose(1, 2))[0, 0].cpu().numpy()
    write_wav(wav, wave.astype(np.float32), 44100)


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


def _evaluate_singing(
    root: Path, train: Path, stage: int, out: Path, *, transcribe, limit: int | None
) -> dict:
    base = {"stage": stage, "source_kind": "generated", "reference_kind": "tsukuyomi-render"}
    acoustic = train / "acoustic" / "acoustic.pt"
    vocoder = train / "vocoder" / "vocoder.pt"
    if not acoustic.exists() or not vocoder.exists():
        return {**base, "passed": False, "reason": "音響モデルかボコーダのチェックポイントが無く、生成した歌声を作れない"}
    renders = sorted((root / "commercial" / "eval-renders").glob("*.wav"))
    if limit is not None:
        renders = renders[:limit]
    if not renders or (limit is None and len(renders) < MIN_PHRASES):
        return {
            **base,
            "passed": False,
            "reason": f"CER の参照になる評価用レンダリングが {len(renders)} 件しか無い。{MIN_PHRASES} 件以上が要る",
        }
    model, generator = _load_singers(acoustic, vocoder)
    cache_path = root / "production" / "reference-transcripts.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    generated_dir = out / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)
    hits = voiced_total = 0
    errors = reference_errors = characters = 0
    phrase_cers = []
    for reference_wav in renders:
        labels = json.loads(reference_wav.with_name(reference_wav.stem + ".labels.json").read_text(encoding="utf-8"))
        target = normalize_cer_text(str(labels["text"]))
        generated = generated_dir / reference_wav.name
        _render_singing(model, generator, labels, generated)
        audio = decode_mono(generated, 44100)
        f0, voiced = detect_pitch(audio, 44100)
        # 参照は UTAU の時間軸。生成が短くても、参照の有声フレーム全部を分母にする。
        duration = audio.size / 44100
        reference_duration = max(duration, float(labels.get("duration_sec") or duration))
        frames = max(f0.size, int(np.ceil(f0.size * reference_duration / max(duration, 1e-6))))
        heard = np.zeros(frames, dtype=np.float64)
        heard[: f0.size] = np.where(voiced, f0, 0.0)
        expected = voiced_expected(labels, decode_mono(reference_wav, 44100), frames, reference_duration)
        phrase_hits, phrase_total = pitch_hits(heard, expected)
        hits += phrase_hits
        voiced_total += phrase_total
        distance = _edit(target, normalize_cer_text(transcribe(generated)))
        errors += distance
        characters += len(target)
        phrase_cers.append(distance / max(1, len(target)))
        key = f"{reference_wav.name}:{sha256_file(reference_wav)}"
        if key not in cache:
            cache[key] = transcribe(reference_wav)
        reference_errors += _edit(target, normalize_cer_text(cache[key]))
    atomic_write_json(cache_path, cache)
    pitch_rate = hits / voiced_total if voiced_total else 0.0
    cer = errors / max(1, characters)
    reference_cer = reference_errors / max(1, characters)
    limit_value = cer_limit(reference_cer)
    share = sum(value <= PHRASE_CER_MAX for value in phrase_cers) / len(phrase_cers)
    ok = (
        len(phrase_cers) >= MIN_PHRASES
        and pitch_rate >= PITCH_MIN
        and cer <= limit_value
        and share >= PHRASE_SHARE_MIN
    )
    return {
        **base,
        "phrases": len(phrase_cers),
        "pitch_rate": pitch_rate,
        "cer": cer,
        "reference_cer": reference_cer,
        "cer_limit": limit_value,
        "phrase_cer_share": share,
        "phrase_cer_share_min": PHRASE_SHARE_MIN,
        "passed": ok,
        "generated": str(generated_dir),
    }
