"""5 段階の学習データを、商用側だけに用意する。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pipeline.download import (
    download_pdmx_archive,
    download_stage1,
    download_tsukuyomi,
    noncommercial_root_for,
    tsukuyomi_voicebank,
)
from pipeline.eval_scores import MIN_PHRASES, assert_held_out, load_phrases, write_eval_scores
from pipeline.fsio import atomic_savez, atomic_write_json
from pipeline.loops import write_wav
from pipeline.mel import HOP, SAMPLE_RATE, wav_to_mel
from pipeline.paths import pdmx_grids_path, train_dir
from pipeline.pdmx import commercial_grids
from pipeline.phonemes import all_morae, label_frames, phoneme_id, split_morae
from pipeline.render_gate import judge_render
from pipeline.render_tsukuyomi import bank_morae, render_wav
from pipeline.rights import COMMERCIAL
from pipeline.scores_selfmade import SCORE_COUNT, score_lyrics, write_self_made_scores
from pipeline.stage_eval import PITCH_MIN, reference_pitch_rate
from pipeline.synth_loops import render_loop
from pipeline.train_production import commercial_stage_paths


def _write_json(path: Path, payload: dict) -> None:
    atomic_write_json(path, payload)


STAGE2_BPMS = (100, 120, 128, 132, 136, 140)


def _write_loops(directory: Path, root: Path, bpms, style: str, stage: int, prefix: str, bars: int) -> list[dict]:
    directory.mkdir(parents=True, exist_ok=True)
    items = []
    for bpm in bpms:
        audio = render_loop(float(bpm), style, bars=bars)
        path = directory / f"{prefix}-{bpm}.wav"
        write_wav(path, audio, 44100)
        meta = {
            "id": path.stem,
            "license": "self-made",
            "split": COMMERCIAL,
            "stage": stage,
            "bpm": bpm,
            "style": style,
            "path": str(path.relative_to(root)),
        }
        _write_json(path.with_suffix(".json"), meta)
        items.append(meta)
    return items


def prepare_stage2(root: Path, *, dry_run: bool, noncommercial_root: Path | None = None) -> dict:
    """自作の J-POP 調のループと、PDMX の商用利用できる曲のリズム。乾式は書庫を取らない。"""
    items = _write_loops(root / "commercial" / "stage2", root, STAGE2_BPMS, "bright-jpop", 2, "selfmade-jpop", 8)
    songs = 0
    if not dry_run:
        # 書庫には J-POP 候補も入るので、非商用の置き場に置き、展開せずに読む。
        nc_root = noncommercial_root_for(root, noncommercial_root)
        download_pdmx_archive(nc_root)
        grids = commercial_grids(nc_root / "archives" / "PDMX.csv", nc_root / "archives" / "mid.tar.gz")
        atomic_savez(pdmx_grids_path(root), grids=grids)
        songs = len(grids)
    return {"items": len(items), "pdmx_songs": songs}


def prepare_stage5(root: Path) -> dict:
    items = _write_loops(
        root / "commercial" / "stage5", root, (120, 132, 140), "phonk", 5, "selfmade-montagem", 4
    )
    return {"items": len(items)}


def build_acoustic_npz(root: Path) -> int:
    render_root = root / "commercial" / "renders"
    out = root / "commercial" / "acoustic"
    out.mkdir(parents=True, exist_ok=True)
    # 前に作った学習データは残さない。音素の表や楽譜が変わると混ざる。
    for old in out.glob("*.npz"):
        old.unlink()
    count = 0
    for labels_path in sorted(render_root.glob("*.labels.json")):
        wav = labels_path.with_name(labels_path.name.replace(".labels.json", ".wav"))
        if not wav.exists():
            continue
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
        from pipeline.loops import decode_mono

        audio = decode_mono(wav, 44100)
        mel = wav_to_mel(audio).T
        phones, pitches, durations = label_frames(labels["labels"], hop_sec=HOP / SAMPLE_RATE)
        if not phones:
            continue
        atomic_savez(
            out / (wav.stem + ".npz"),
            ph=np.asarray(phones, dtype=np.int64),
            pitch=np.asarray(pitches, dtype=np.int64),
            dur=np.asarray(durations, dtype=np.int64),
            mel=mel.astype(np.float32),
        )
        count += 1
    return count


DRY_SCORES = 2
DRY_EVAL_PHRASES = 2
# レンダリングの品質の見方。音高の許容は、楽譜との差の上限。
RENDER_PITCH_TOL_CENTS = 100.0
MIN_RENDER_PASS = 0.8


def _render_checked(score: Path, wav: Path, bank: Path, extra: dict | None = None) -> bool:
    """レンダリングして品質を見る。落ちたものは残さず、理由を置く。"""
    labels = render_wav(score, wav, bank, "self-made")
    labels.update(extra or {})
    report = judge_render(wav, labels, pitch_tol_cents=RENDER_PITCH_TOL_CENTS)
    labels_path = wav.with_name(wav.stem + ".labels.json")
    if not report["ok"]:
        wav.unlink(missing_ok=True)
        labels_path.unlink(missing_ok=True)
        _write_json(wav.with_name(wav.stem + ".rejected.json"), report)
        return False
    _write_json(labels_path, labels)
    return True


def _fresh_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for old in path.iterdir():
        if old.is_file():
            old.unlink()
    return path


def prepare_singing(root: Path, *, dry_run: bool) -> dict:
    download_tsukuyomi(root)
    bank = tsukuyomi_voicebank(root)
    morae = bank_morae(bank, all_morae())
    phrases = load_phrases()
    needed = {mora for phrase in phrases for mora in split_morae(phrase["reading"])}
    if needed - set(morae):
        raise RuntimeError("原音に無い仮名が評価の文にある: " + " ".join(sorted(needed - set(morae))))
    scores = write_self_made_scores(root, morae, count=DRY_SCORES if dry_run else SCORE_COUNT)
    assert_held_out(phrases, [score_lyrics(path.read_text(encoding="utf-8")) for path in scores])
    out = _fresh_dir(root / "commercial" / "renders")
    rendered = sum(_render_checked(score, out / f"{score.stem}.wav", bank) for score in scores)
    if rendered == 0 or (not dry_run and rendered < len(scores) * MIN_RENDER_PASS):
        raise RuntimeError(f"品質を通ったレンダリングが少ない: {rendered}/{len(scores)}")
    npz = build_acoustic_npz(root)
    eval_rendered = render_eval_phrases(root, bank, limit=DRY_EVAL_PHRASES if dry_run else None)
    renders = sorted((root / "commercial" / "eval-renders").glob("*.wav"))
    pitch_rate = reference_pitch_rate(renders)
    if not dry_run:
        check_singing_data(root, eval_renders=renders, pitch_rate=pitch_rate)
    return {"rendered": rendered, "acoustic_npz": npz, "eval_rendered": eval_rendered, "reference_pitch_rate": pitch_rate}


def check_singing_data(root: Path, *, eval_renders: list[Path], pitch_rate: float) -> None:
    """合格線に届きえないデータなら、GPU を使う前に止める。"""
    if len(eval_renders) < MIN_PHRASES:
        raise RuntimeError(f"評価の参照が {len(eval_renders)} 件しか無い。{MIN_PHRASES} 件以上が要る")
    if pitch_rate < PITCH_MIN:
        raise RuntimeError(f"UTAU の参照の音高の率が {pitch_rate:.3f} で、合格線 {PITCH_MIN} に届かない")
    trained: set[int] = set()
    for path in (root / "commercial" / "acoustic").glob("*.npz"):
        trained.update(int(value) for value in np.load(path)["ph"])
    needed: set[int] = set()
    for wav in eval_renders:
        labels = json.loads(wav.with_name(wav.stem + ".labels.json").read_text(encoding="utf-8"))
        needed.update(phoneme_id(str(label["phoneme"])) for label in labels["labels"])
    if needed - trained:
        raise RuntimeError(f"学習に出ない音素が評価にある: {len(needed - trained)} 種")


def render_eval_phrases(root: Path, bank: Path, *, limit: int | None = None) -> int:
    """合格判定の参照になる UTAU レンダリング。学習のフォルダには置かない。"""
    out = _fresh_dir(root / "commercial" / "eval-renders")
    return sum(
        _render_checked(score, out / f"{score.stem}.wav", bank, {"text": phrase["text"]})
        for score, phrase in write_eval_scores(root)[:limit]
    )


def prepare_curriculum(root: Path, *, dry_run: bool, noncommercial_root: Path | None = None) -> dict:
    stage1 = download_stage1(root, noncommercial_root)
    stage2 = prepare_stage2(root, dry_run=dry_run, noncommercial_root=noncommercial_root)
    singing = prepare_singing(root, dry_run=dry_run)
    stage5 = prepare_stage5(root)
    from pipeline.dataset_audio import commercial_audio_paths, precompute_vocoder_cache

    # 段階 1 の入力が無いまま GPU を始めない。
    if not commercial_stage_paths(root, 1)[0]:
        raise RuntimeError("段階 1 の商用音声が無い")
    audio_paths = commercial_audio_paths(root)
    cache = str(precompute_vocoder_cache(train_dir(root, dry_run=dry_run), audio_paths)) if audio_paths else None
    report = {
        "stage1_items": len(stage1.get("items", [])),
        "stage2": stage2,
        "singing": singing,
        "stage5": stage5,
        "vocoder_cache": cache,
        "dry_run": dry_run,
    }
    _write_json(root / "production" / "curriculum-data.json", report)
    return report
