"""候補モデルのトークナイザ。速い tokenizer.json を優先し、無ければ一度だけ変換する。

Sarashina は Hub に tokenizer.model しか無い。Modal の protobuf 6 では
sentencepiece 0.2.3 の gencode 7 が落ちるので、変換は protobuf 6 向けの
sentencepiece で一度だけ行い、以後は tokenizer.json を読む。
"""
from __future__ import annotations

from pathlib import Path

from pipeline.llm.revisions import pinned_revision

CANDIDATE_TOKENIZERS = {
    "A": "llm-jp/llm-jp-3-980m-instruct3",
    "B": "sbintuitions/sarashina2.2-0.5b-instruct-v0.1",
}
JAPANESE_PROBE = "夏の光がまぶしい日本語の曲"


def default_cache_root() -> Path:
    data = Path("/data")
    if data.exists():
        return data
    return Path.home() / ".cache" / "phonkgenerate"


def cache_dir_for(model_id: str, cache_root: Path, revision: str) -> Path:
    return cache_root / "llm" / "tokenizers" / f"{model_id.replace('/', '--')}@{revision}"


def _require_fast(tokenizer, model_id: str):
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError(f"{model_id} のトークナイザが速くない")
    return tokenizer


def load_candidate_tokenizer(model_id: str, *, cache_root: Path | None = None):
    from transformers import AutoTokenizer

    root = cache_root or default_cache_root()
    revision = pinned_revision(model_id, root)
    cached = cache_dir_for(model_id, root, revision)
    if (cached / "tokenizer.json").is_file():
        return _require_fast(AutoTokenizer.from_pretrained(cached, use_fast=True), model_id)

    # tokenizer.model しか無いモデルは、use_fast=True の読み込みで一度だけ変換される。
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, use_fast=True)
    _require_fast(tokenizer, model_id)
    cached.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(cached)
    if not (cached / "tokenizer.json").is_file():
        raise RuntimeError(f"{model_id} の tokenizer.json を書けなかった")
    return tokenizer


def check_candidate_tokenizers(cache_root: Path | None = None) -> dict:
    """両方の候補を読み、日本語の一文を符号化できることを確かめる。"""
    root = cache_root or default_cache_root()
    report = {}
    for name, model_id in CANDIDATE_TOKENIZERS.items():
        tokenizer = load_candidate_tokenizer(model_id, cache_root=root)
        ids = tokenizer.encode(JAPANESE_PROBE)
        if not ids:
            raise RuntimeError(f"{model_id} が日本語を符号化できない")
        report[name] = {
            "model_id": model_id,
            "fast": bool(tokenizer.is_fast),
            "tokens": len(ids),
            "ids_head": ids[:8],
            "probe": JAPANESE_PROBE,
        }
    return report
