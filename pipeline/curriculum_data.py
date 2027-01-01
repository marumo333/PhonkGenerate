"""5 段階の学習データを、商用側だけに用意する。"""
from __future__ import annotations

import json
import tarfile
from pathlib import Path

import numpy as np

from pipeline.download import download_pdmx_archive, download_stage1, download_tsukuyomi, tsukuyomi_voicebank
from pipeline.loops import write_wav
from pipeline.mel import wav_to_mel
from pipeline.midi_notes import read_midi_notes
from pipeline.pdmx import split_rows
from pipeline.render_tsukuyomi import render_wav
from pipeline.rights import COMMERCIAL
from pipeline.scores_selfmade import write_self_made_scores
from pipeline.synth_loops import render_loop

PHONEME_BASE = 1


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare_stage2(root: Path, *, dry_run: bool) -> dict:
    scores = write_self_made_scores(root)
    notes_path = root / "commercial" / "stage2" / "pdmx-notes.jsonl"
    extracted = 0
    if not dry_run:
        download_pdmx_archive(root)
        archive = root / "archives" / "PDMX.tar.gz"
        extract_dir = root / "commercial" / "stage2" / "pdmx"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(extract_dir, filter="data")
        csvs = list(extract_dir.glob("**/*.csv"))
        commercial_ids = set()
        if csvs:
            split = split_rows(csvs[0])
            commercial_ids = {row["id"] for row in split[COMMERCIAL]}
        lines = []
        for midi in list(extract_dir.glob("**/*.mid")) + list(extract_dir.glob("**/*.midi")):
            if commercial_ids and not any(key in str(midi) for key in commercial_ids):
                continue
            try:
                notes = read_midi_notes(midi, limit=128)
            except ValueError:
                continue
            if not notes:
                continue
            lines.append(json.dumps({"path": str(midi.relative_to(root)), "notes": notes, "split": COMMERCIAL}))
            extracted += 1
            if extracted >= 2000:
                break
        notes_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    else:
        # 乾式は書庫を取らない。自作楽譜の音符を段階 2 の参照にする。
        lines = []
        for score in scores:
            lines.append(json.dumps({"path": str(score.relative_to(root)), "notes": [], "split": COMMERCIAL, "dry_run": True}))
        notes_path.parent.mkdir(parents=True, exist_ok=True)
        notes_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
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


def _phoneme_id(text: str) -> int:
    return PHONEME_BASE + (sum(ord(char) for char in text) % 198)


def build_acoustic_npz(root: Path) -> int:
    render_root = root / "commercial" / "renders"
    out = root / "commercial" / "acoustic"
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    for labels_path in sorted(render_root.glob("*.labels.json")):
        wav = labels_path.with_name(labels_path.name.replace(".labels.json", ".wav"))
        if not wav.exists():
            continue
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
        from pipeline.loops import decode_mono

        audio = decode_mono(wav, 44100)
        mel = wav_to_mel(audio).T
        phones = []
        pitches = []
        durations = []
        hop_sec = 512 / 44100
        for label in labels["labels"]:
            phones.append(_phoneme_id(str(label["phoneme"])))
            pitches.append(int(label["note"]))
            durations.append(max(1, int(round(float(label["duration_sec"]) / hop_sec))))
        if not phones:
            continue
        np.savez(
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
    return {"rendered": rendered, "acoustic_npz": npz}


def prepare_curriculum(root: Path, *, dry_run: bool) -> dict:
    stage1 = download_stage1(root)
    stage2 = prepare_stage2(root, dry_run=dry_run)
    singing = prepare_singing(root, dry_run=dry_run)
    stage5 = prepare_stage5(root)
    from pipeline.dataset_audio import commercial_audio_paths, precompute_vocoder_cache

    audio_paths = commercial_audio_paths(root)
    cache = str(precompute_vocoder_cache(root, audio_paths)) if audio_paths else None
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
