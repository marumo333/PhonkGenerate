"""Modal の像に、実行時のデータファイルが入っていること。網には出ない。"""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODAL_APP = ROOT / "pipeline" / "modal_app.py"

# llm-dry と音声の実行が、パッケージ横から読むデータ。
# add_local_python_source は .py だけを載せるので、像の定義に明示する。
RUNTIME_DATA_FILES = (
    "pipeline/song_plan_schema.json",
    "pipeline/llm/testset_box30.json",
    "pipeline/llm/testset_extra70.json",
    "pipeline/llm/ng_words.json",
    "pipeline/llm/blocklist_ngrams.json",
    "pipeline/eval_phrases.json",
)


def _image_source() -> str:
    return MODAL_APP.read_text(encoding="utf-8")


def _mounted_pairs(source: str) -> set[tuple[str, str]]:
    tree = ast.parse(source)
    pairs = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr not in {"add_local_file", "add_local_dir"}:
            continue
        if len(node.args) < 2:
            continue
        local, remote = node.args[0], node.args[1]
        if isinstance(local, ast.Constant) and isinstance(remote, ast.Constant):
            pairs.add((str(local.value), str(remote.value)))
    return pairs


class ModalImageDataTest(unittest.TestCase):
    def test_runtime_data_files_exist(self):
        for relative in RUNTIME_DATA_FILES:
            path = ROOT / relative
            self.assertTrue(path.is_file(), relative)
            self.assertFalse(relative.endswith(".py"), relative)

    def test_modal_image_includes_every_runtime_data_file(self):
        source = _image_source()
        self.assertIn("add_local_python_source", source)
        pairs = _mounted_pairs(source)
        for relative in RUNTIME_DATA_FILES:
            remote = f"/root/{relative}"
            self.assertIn(
                (relative, remote),
                pairs,
                f"{relative} が Modal の像に無い。add_local_file(\"{relative}\", \"{remote}\") で載せる",
            )

    def test_schema_and_held_out_sets_are_listed(self):
        listed = set(RUNTIME_DATA_FILES)
        self.assertIn("pipeline/song_plan_schema.json", listed)
        self.assertIn("pipeline/llm/testset_box30.json", listed)
        self.assertIn("pipeline/llm/testset_extra70.json", listed)
        self.assertIn("pipeline/llm/ng_words.json", listed)
        self.assertIn("pipeline/llm/blocklist_ngrams.json", listed)

    def test_container_code_does_not_read_lean_sources(self):
        hits = []
        for path in (ROOT / "pipeline").rglob("*.py"):
            if "tests" in path.parts:
                continue
            text = path.read_text(encoding="utf-8")
            if ".lean" in text or "formal/" in text:
                hits.append(str(path.relative_to(ROOT)))
        self.assertEqual(hits, [])
