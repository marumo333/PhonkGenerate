"""5 段階の学習データを、商用側だけに用意する。"""
from __future__ import annotations

import json
import tarfile
from pathlib import Path

import numpy as np

from pipeline.eval_scores import write_eval_scores
from pipeline.fsio import atomic_savez, atomic_write_json, atomic_write_text
from pipeline.download import (
    download_pdmx_archive,
    download_stage1,
    download_tsukuyomi,
    noncommercial_root_for,
    tsukuyomi_voicebank,
)
from pipeline.loops import write_wav
from pipeline.mel import HOP, SAMPLE_RATE, wav_to_mel
from pipeline.paths import train_dir
from pipeline.phonemes import label_frames
from pipeline.midi_notes import read_midi_notes
from pipeline.pdmx import split_rows
from pipeline.render_tsukuyomi import render_wav
from pipeline.rights import COMMERCIAL
from pipeline.scores_selfmade import write_self_made_scores
from pipeline.synth_loops import render_loop



def _write_json(path: Path, payload: dict) -> None:
    atomic_write_json(path, payload)


PDMX_NOTE_LIMIT = 2000


def extract_pdmx(nc_root: Path) -> Path:
    """書庫を非商用の置き場に展開する。J-POP 候補も入るので、商用側には展開しない。"""
    archive = nc_root / "archives" / "PDMX.tar.gz"
    extract_dir = nc_root / "pdmx"
    marker = extract_dir / ".extracted"
    if not marker.exists():
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(extract_dir, filter="data")
        atomic_write_text(marker, "ok\n")
    return extract_dir


def commercial_pdmx_notes(extract_dir: Path, *, limit: int = PDMX_NOTE_LIMIT) -> list[str]:
    """CSV で商用に振り分けた曲の音符だけを返す。CSV が無ければ止める。"""
    csvs = sorted(extract_dir.glob("**/PDMX.csv"))
    if not csvs:
        raise RuntimeError("PDMX.csv が無い。権利の区分ができないので、音符は取らない")
    table = csvs[0]
    base = extract_dir.resolve()
    lines = []
    for row in split_rows(table)[COMMERCIAL]:
        if row["mid"] in {"", "N/A", "NA"}:
            continue
        midi = (table.parent / row["mid"]).resolve()
        if not midi.is_relative_to(base) or not midi.is_file():
            continue
        try:
            notes = read_midi_notes(midi, limit=128)
        except ValueError:
            continue
        if not notes:
            continue
        lines.append(json.dumps({"path": str(midi.relative_to(base)), "notes": notes, "split": COMMERCIAL}))
        if len(lines) >= limit:
            break
    if not lines:
        raise RuntimeError("PDMX から商用の音符が 1 曲も取れない。書庫の配置を確かめる")
    return lines


def prepare_stage2(root: Path, *, dry_run: bool, noncommercial_root: Path | None = None) -> dict:
    scores = write_self_made_scores(root)
    notes_path = root / "commercial" / "stage2" / "pdmx-notes.jsonl"
    extracted = 0
    if not dry_run:
        nc_root = noncommercial_root_for(root, noncommercial_root)
        download_pdmx_archive(nc_root)
        lines = commercial_pdmx_notes(extract_pdmx(nc_root))
        extracted = len(lines)
    else:
        # 乾式は書庫を取らない。自作楽譜の音符を段階 2 の参照にする。
        lines = [
            json.dumps({"path": str(score.relative_to(root)), "notes": [], "split": COMMERCIAL, "dry_run": True})
            for score in scores
        ]
    atomic_write_text(notes_path, "\n".join(lines) + "\n")
    return {"scores": len(scores), "pdmx_notes": extracted, "dry_run": dry_run}


def prepare_stage5(root: Path) -> dict:
    directory = root / "commercial" / "stage5"
    directory.mkdir(parents=True, exist_ok=True)
    items = []
    for bpm in (120, 132, 140):
        audio = render_loop(float(bpm), "phonk", bars=4)
        path = directory / f"selfmade-montagem-{bpm}.wav"
        write_wav(path, audio, 44100)
        meta = {
            "id": path.stem,
            "license": "self-made",
            "split": COMMERCIAL,
            "stage": 5,
            "bpm": bpm,
            "style": "bright-jpop-montagem",
            "path": str(path.relative_to(root)),
        }
        _write_json(path.with_suffix(".json"), meta)
        items.append(meta)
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


def prepare_singing(root: Path, *, dry_run: bool) -> dict:
    download_tsukuyomi(root)
    bank = tsukuyomi_voicebank(root)
    scores = sorted((root / "commercial" / "stage2" / "scores").glob("*.ust"))
    if dry_run:
        scores = scores[:1]
    out = root / "commercial" / "renders"
    out.mkdir(parents=True, exist_ok=True)
    rendered = 0
    for score in scores:
        wav = out / f"{score.stem}.wav"
        labels = render_wav(score, wav, bank, "self-made")
        _write_json(out / f"{score.stem}.labels.json", labels)
        rendered += 1
    npz = build_acoustic_npz(root)
    eval_rendered = render_eval_phrases(root, bank, limit=DRY_EVAL_PHRASES if dry_run else None)
    return {"rendered": rendered, "acoustic_npz": npz, "eval_rendered": eval_rendered}


def render_eval_phrases(root: Path, bank: Path, *, limit: int | None = None) -> int:
    """合格判定の参照になる UTAU レンダリング。学習のフォルダには置かない。"""
    out = root / "commercial" / "eval-renders"
    out.mkdir(parents=True, exist_ok=True)
    written = write_eval_scores(root)[:limit]
    for score, phrase in written:
        wav = out / f"{score.stem}.wav"
        labels = render_wav(score, wav, bank, "self-made")
        labels["text"] = phrase["text"]
        _write_json(out / f"{score.stem}.labels.json", labels)
    return len(written)


DRY_EVAL_PHRASES = 2


def prepare_curriculum(root: Path, *, dry_run: bool, noncommercial_root: Path | None = None) -> dict:
    stage1 = download_stage1(root, noncommercial_root)
    stage2 = prepare_stage2(root, dry_run=dry_run, noncommercial_root=noncommercial_root)
    singing = prepare_singing(root, dry_run=dry_run)
    stage5 = prepare_stage5(root)
    from pipeline.dataset_audio import commercial_audio_paths, precompute_vocoder_cache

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
