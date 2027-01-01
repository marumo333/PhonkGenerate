"""冪等な取得。同じハッシュのファイルがあれば取り直さない。"""
from __future__ import annotations

import shutil
import subprocess
import urllib.request
from pathlib import Path

from pipeline.freesound import (
    FreesoundClient,
    api_key,
    decide_gen_ai,
    download_preview,
    fetch_sound,
    license_id,
    preview_to_wav,
    preview_url,
    FreesoundItemError,
)
from pipeline.fsio import atomic_path, atomic_write_bytes, atomic_write_text
from pipeline.manifest import load_manifest, recorded_sha256, save_manifest, sha256_file, upsert
from pipeline.rights import COMMERCIAL, NONCOMMERCIAL, assign_split
from pipeline.sources import (
    BLOCKED_SOURCES,
    FMA_TRACKS,
    FREESOUND_LOOP_CAP,
    FREESOUND_SOUNDS,
    LEM_META,
    PDMX_FILES,
    STAGE1_QUERIES,
    TSUKUYOMI_ZIP,
)
from pipeline.synth_loops import write_stage1_loops
from pipeline.tempo import accept_tempo_label, read_ac_tempo


# 検索で調べる Freesound の音の上限。商用の上限に届かなくても、ここで止める。
FREESOUND_SCAN_CAP = FREESOUND_LOOP_CAP * 4


def noncommercial_root_for(root: Path, noncommercial_root: Path | None = None) -> Path:
    """非商用の置き場。指定が無ければ、商用の置き場の隣に別のディレクトリを作る。"""
    if noncommercial_root is not None:
        return Path(noncommercial_root)
    resolved = Path(root).resolve()
    return resolved.with_name(resolved.name + "-noncommercial")


def fetch(url: str, dest: Path, expected_sha256: str | None = None) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        digest = sha256_file(dest)
        if expected_sha256 and digest != expected_sha256:
            raise ValueError(f"ハッシュが違う: {dest}")
        return digest
    request = urllib.request.Request(url, headers={"User-Agent": "PhonkGenerate-JP/0.1"})
    with atomic_path(dest) as part:
        with urllib.request.urlopen(request, timeout=120) as response:
            if url.startswith("https://") and not response.geturl().startswith("https://"):
                raise ValueError(f"https でない先へ転送された: {url}")
            with part.open("wb") as handle:
                shutil.copyfileobj(response, handle, 1024 * 1024)
        digest = sha256_file(part)
        if expected_sha256 and digest != expected_sha256:
            raise ValueError(f"取得したファイルのハッシュが違う: {url}")
    return digest


def duration_seconds(path: Path) -> float | None:
    """長さを秒で返す。ffprobe が無ければ None。"""
    # MP3 は形式を指定して、中身から別の解析器を選ばせない。
    forced = ["-f", "mp3"] if path.suffix.lower() == ".mp3" else []
    try:
        raw = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                *forced,
                "-show_entries",
                "format=duration",
                "-of",
                "default=nw=1:nk=1",
                str(path),
            ],
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    try:
        return float(raw.strip())
    except ValueError:
        return None


def download_stage1(root: Path, noncommercial_root: Path | None = None) -> dict:
    """段階 1 で自動取得できる CC0 を commercial 側へ置く。取れないものは理由を残す。

    非商用に限る音は、noncommercial_root とその台帳にだけ置く。
    """
    manifest_path = root / "manifest.json"
    manifest = load_manifest(manifest_path)
    nc_root = noncommercial_root_for(root, noncommercial_root)
    nc_manifest_path = nc_root / "manifest.json"
    nc_manifest = load_manifest(nc_manifest_path)
    raw = root / "commercial" / "raw"
    for track in FMA_TRACKS:
        dest = raw / f"{track['id']}.mp3"
        # 前に取得したハッシュと違えば使わない。
        digest = fetch(track["url"], dest, recorded_sha256(manifest, track["id"]))
        upsert(
            manifest,
            {
                "id": track["id"],
                "source_url": track["url"],
                "page": track["page"],
                "license": track["license"],
                "sha256": digest,
                "path": str(dest.relative_to(root)),
                "split": assign_split(license_id=track["license"]),
                "stage": 1,
                "status": "downloaded",
                "duration_sec": duration_seconds(dest),
                "rhythm_judge": False,
                "label_note": "FMA の曲には、信頼できる参照テンポが無い。学習だけに使い、リズムの判定には入れない。",
            },
        )
    for item in write_stage1_loops(root):
        path = root / item["path"]
        item["sha256"] = sha256_file(path)
        upsert(manifest, item)
    _download_freesound(root, manifest, nc_root, nc_manifest)
    if nc_manifest["items"]:
        save_manifest(nc_manifest_path, nc_manifest)
    for blocked in BLOCKED_SOURCES:
        upsert(
            manifest,
            {
                "id": blocked["id"],
                "source_url": blocked["url"],
                "license": blocked["license"],
                "sha256": None,
                "split": assign_split(license_id=blocked["license"]),
                "stage": 1,
                "status": "blocked",
                "reason": blocked["reason"],
            },
        )
    save_manifest(manifest_path, manifest)
    return manifest


def _label_fields(meta: dict, duration_sec: float | None) -> dict:
    tags = meta.get("tags") if isinstance(meta.get("tags"), list) else []
    label = accept_tempo_label(
        name=str(meta.get("name") or ""),
        tags=[str(tag) for tag in tags],
        duration_sec=duration_sec,
        ac_tempo=read_ac_tempo(meta),
    )
    if label is None:
        return {"rhythm_judge": False, "ref_bpm": None, "ref_beats": None}
    return label


def _block_item(manifest: dict, item_id: str, source_url: str, reason: str) -> None:
    upsert(
        manifest,
        {
            "id": item_id,
            "source_url": source_url,
            "license": None,
            "sha256": None,
            "split": NONCOMMERCIAL,
            "stage": 1,
            "status": "blocked",
            "reason": reason,
            "rhythm_judge": False,
        },
    )


def _drop_commercial_audio(root: Path, item_id: str) -> None:
    for suffix in (".mp3", ".wav"):
        (root / "commercial" / "raw" / f"{item_id}{suffix}").unlink(missing_ok=True)


def _ingest_freesound(
    root: Path,
    manifest: dict,
    meta: dict,
    *,
    item_id: str,
    source_url: str,
    nc_root: Path,
    nc_manifest: dict,
) -> str | None:
    """1 件を台帳へ入れる。音を置いた側の区分を返し、取らなければ None。"""
    mapped = license_id(str(meta.get("license", "")))
    preference = meta.get("gen_ai_preference")
    decision, reason = decide_gen_ai(preference if isinstance(preference, str) else None)
    recorded = {
        "id": item_id,
        "source_url": source_url,
        "username": meta.get("username"),
        "gen_ai_preference": preference,
        "license": mapped or str(meta.get("license")),
        "name": meta.get("name"),
        "tags": meta.get("tags") if isinstance(meta.get("tags"), list) else [],
        "stage": 1,
    }
    if mapped != "CC0-1.0" or decision != "commercial":
        # 前は商用で取った音でも、いまの設定が商用でなければ残さない。
        _drop_commercial_audio(root, item_id)
    if mapped != "CC0-1.0" or decision in {"reject", "unverified"}:
        upsert(
            manifest,
            {
                **recorded,
                "sha256": None,
                "split": NONCOMMERCIAL,
                "status": "blocked",
                "reason": reason or "CC0 ではない",
                "rhythm_judge": False,
            },
        )
        return None
    split = COMMERCIAL if decision == "commercial" else NONCOMMERCIAL
    if split == COMMERCIAL:
        base, target = root, manifest
        dest_dir = root / "commercial" / "raw"
    else:
        base, target = nc_root, nc_manifest
        dest_dir = nc_root / "raw"
        # 前の版が商用の台帳に残した行は消す。
        manifest["items"] = [item for item in manifest.get("items", []) if item.get("id") != item_id]
    preview = dest_dir / f"{item_id}.mp3"
    dest = dest_dir / f"{item_id}.wav"
    if not dest.exists():
        try:
            if not preview.exists():
                download_preview(preview_url(meta), preview)
            preview_to_wav(preview, dest)
        except (FreesoundItemError, subprocess.CalledProcessError) as error:
            preview.unlink(missing_ok=True)
            _block_item(manifest, item_id, source_url, f"取得か変換ができない: {type(error).__name__}")
            return None
    duration = duration_seconds(dest)
    digest = sha256_file(dest)
    previous = recorded_sha256(target, item_id)
    if previous and previous != digest:
        raise ValueError(f"前に取得した内容と違う: {item_id}")
    upsert(
        target,
        {
            **recorded,
            "license": "CC0-1.0",
            "sha256": digest,
            "path": str(dest.relative_to(base)),
            "split": split,
            "status": "downloaded",
            "quality": "preview-hq-mp3",
            "sample_rate": 44100,
            "duration_sec": duration,
            "note": "原音の WAV は OAuth2 が要る。API キーで取れる HQ プレビューを 44.1 kHz の WAV にした。",
            **_label_fields(meta, duration),
        },
    )
    return split


def _search_stage1_sounds(client: FreesoundClient, seen: set[int], scan_cap: int):
    """まだ見ていない音を順に返す。呼び出し側が足りた時点で止める。"""
    for query in STAGE1_QUERIES:
        page = 1
        while len(seen) < scan_cap:
            batch, nxt = client.search_cc0_page(query, page_size=150, page=page, loop_filter=True)
            if not batch:
                break
            for sound in batch:
                sound_id = int(sound["id"])
                if sound_id in seen:
                    continue
                if len(seen) >= scan_cap:
                    return
                seen.add(sound_id)
                yield sound
            if not nxt:
                break
            page += 1


def _recheck_freesound(
    root: Path, manifest: dict, nc_root: Path, nc_manifest: dict, key: str, seen: set[int]
) -> int:
    """前に商用で取った音を 1 件ずつ確かめ直し、商用のまま残った件数を返す。

    検索は CC0 で絞り上限で止まるので、ライセンスや設定が変わった音は検索だけでは見つからない。
    """
    rows = [
        row
        for row in manifest.get("items", [])
        if str(row.get("id", "")).startswith("freesound-")
        and row.get("split") == COMMERCIAL
        and row.get("status") == "downloaded"
    ]
    kept = 0
    for index, row in enumerate(rows):
        sound_id = int(row["id"].removeprefix("freesound-"))
        if sound_id in seen:
            continue
        seen.add(sound_id)
        if index % 25 == 24:
            save_manifest(root / "manifest.json", manifest)
        try:
            meta = fetch_sound(sound_id, key)
        except FreesoundItemError as error:
            _drop_commercial_audio(root, row["id"])
            _block_item(manifest, row["id"], row["source_url"], str(error))
            continue
        split = _ingest_freesound(
            root,
            manifest,
            meta,
            item_id=row["id"],
            source_url=row["source_url"],
            nc_root=nc_root,
            nc_manifest=nc_manifest,
        )
        kept += split == COMMERCIAL
    return kept


def _download_freesound(root: Path, manifest: dict, nc_root: Path, nc_manifest: dict) -> None:
    """鍵があるときだけ、CC0 かつ生成 AI の設定が許す音を取る。原音は OAuth2 が要るのでプレビューを取る。"""
    key = api_key()
    if key is None:
        for sound in FREESOUND_SOUNDS:
            upsert(
                manifest,
                {
                    "id": sound["id"],
                    "source_url": sound["url"],
                    "license": sound["license"],
                    "username": None,
                    "gen_ai_preference": None,
                    "sha256": None,
                    "split": assign_split(license_id=sound["license"]),
                    "stage": 1,
                    "status": "blocked",
                    "reason": "FREESOUND_API_KEY が無い。利用者が鍵を置く必要がある。生成 AI の設定も鍵が無いと読めない。",
                    "rhythm_judge": False,
                },
            )
        return
    seen: set[int] = set()
    commercial_count = 0
    for sound in FREESOUND_SOUNDS:
        seen.add(int(sound["sound_id"]))
        try:
            meta = fetch_sound(int(sound["sound_id"]), key)
        except FreesoundItemError as error:
            _drop_commercial_audio(root, sound["id"])
            _block_item(manifest, sound["id"], sound["url"], str(error))
            continue
        split = _ingest_freesound(
            root,
            manifest,
            meta,
            item_id=sound["id"],
            source_url=sound["url"],
            nc_root=nc_root,
            nc_manifest=nc_manifest,
        )
        if split == COMMERCIAL:
            commercial_count += 1
    commercial_count += _recheck_freesound(root, manifest, nc_root, nc_manifest, key, seen)
    client = FreesoundClient()
    for index, meta in enumerate(_search_stage1_sounds(client, seen, FREESOUND_SCAN_CAP)):
        # 途中で止まっても記録が残るように、ときどき台帳を保存する。
        if index % 25 == 24:
            save_manifest(root / "manifest.json", manifest)
            if nc_manifest["items"]:
                save_manifest(nc_root / "manifest.json", nc_manifest)
        if commercial_count >= FREESOUND_LOOP_CAP:
            break
        sound_id = int(meta["id"])
        username = meta.get("username") or "unknown"
        split = _ingest_freesound(
            root,
            manifest,
            meta,
            item_id=f"freesound-{sound_id}",
            source_url=f"https://freesound.org/people/{username}/sounds/{sound_id}/",
            nc_root=nc_root,
            nc_manifest=nc_manifest,
        )
        if split == COMMERCIAL:
            commercial_count += 1


def download_lem_metadata(root: Path) -> dict:
    """Lem の権利文書だけ取る。音声の全取得は容量が大きいので、ここではしない。"""
    manifest_path = root / "manifest.json"
    manifest = load_manifest(manifest_path)
    for meta in LEM_META:
        dest = root / "commercial" / "lem" / Path(meta["url"]).name
        digest = fetch(meta["url"], dest, recorded_sha256(manifest, meta["id"]))
        upsert(
            manifest,
            {
                "id": meta["id"],
                "source_url": meta["url"],
                "license": meta["license"],
                "sha256": digest,
                "path": str(dest.relative_to(root)),
                "split": assign_split(license_id=meta["license"]),
                "stage": 3,
                "status": "downloaded",
            },
        )
    save_manifest(manifest_path, manifest)
    return manifest


def download_pdmx_archive(root: Path) -> dict:
    """PDMX の表と MIDI の書庫を取る。合わせて約 440MB。展開はしない。

    書庫には J-POP 候補も入るので、root には非商用の置き場を渡す。
    """
    manifest_path = root / "manifest.json"
    manifest = load_manifest(manifest_path)
    for item in PDMX_FILES:
        dest = root / "archives" / item["name"]
        digest = fetch(item["url"], dest, item["sha256"])
        upsert(
            manifest,
            {
                "id": item["id"],
                "source_url": item["url"],
                "license": item["license"],
                "sha256": digest,
                "path": str(dest.relative_to(root)),
                "split": "archive",
                "stage": 2,
                "status": "downloaded",
            },
        )
    save_manifest(manifest_path, manifest)
    return manifest


def download_tsukuyomi(root: Path) -> dict:
    """公式 zip を実行時に取り、展開する。再配布が許されていないので git には入れない。"""
    import zipfile

    manifest_path = root / "manifest.json"
    manifest = load_manifest(manifest_path)
    archive = root / "archives" / "tyc-utau.zip"
    digest = fetch(TSUKUYOMI_ZIP["url"], archive, TSUKUYOMI_ZIP["sha256"])
    dest = root / "commercial" / "tsukuyomi"
    marker = dest / ".extracted"
    if not marker.exists():
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zipped:
            entries = zip_targets(zipped, dest)
            for info, target in entries:
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                atomic_write_bytes(target, zipped.read(info))
        atomic_write_text(marker, digest + "\n")
    upsert(
        manifest,
        {
            "id": TSUKUYOMI_ZIP["id"],
            "source_url": TSUKUYOMI_ZIP["url"],
            "page": TSUKUYOMI_ZIP["page"],
            "terms": TSUKUYOMI_ZIP["terms"],
            "license": TSUKUYOMI_ZIP["license"],
            "sha256": digest,
            "path": str(dest.relative_to(root)),
            "split": assign_split(license_id=TSUKUYOMI_ZIP["license"]),
            "stage": 4,
            "status": "downloaded",
            "redistribution": TSUKUYOMI_ZIP["redistribution"],
            "note": TSUKUYOMI_ZIP["note"],
        },
    )
    save_manifest(manifest_path, manifest)
    return manifest


def zip_targets(zipped, dest: Path) -> list[tuple]:
    """展開先を先にすべて確かめる。dest の外を指す項目があれば、何も書かない。"""
    base = dest.resolve()
    entries = []
    for info in zipped.infolist():
        name = info.filename
        try:
            name = name.encode("cp437").decode("cp932")
        except UnicodeError:
            pass
        target = (base / name).resolve()
        if target == base:
            continue
        if not target.is_relative_to(base):
            raise ValueError(f"zip の中に、展開先の外を指す項目がある: {name}")
        entries.append((info, target))
    return entries


def tsukuyomi_voicebank(root: Path) -> Path:
    base = root / "commercial" / "tsukuyomi"
    matches = [path for path in base.iterdir() if path.is_dir() and (path / "prefix.map").exists()]
    if len(matches) != 1:
        raise FileNotFoundError("つくよみちゃんの音源フォルダが 1 つに定まらない")
    return matches[0]
