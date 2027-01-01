"""候補トークナイザは速い tokenizer.json を使い、sentencepiece の proto 経路を避ける。"""
from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class TokenizerPinTest(unittest.TestCase):
    def test_sentencepiece_stays_on_protobuf_6_gencode(self):
        pins = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("sentencepiece==0.2.2", pins)
        self.assertNotIn("sentencepiece==0.2.3", pins)
        self.assertIn("protobuf==6.33.5", pins)
        self.assertNotIn("protobuf==7.", pins)

    def test_loader_prefers_fast_tokenizer_json(self):
        text = (ROOT / "pipeline" / "llm" / "tokenizer.py").read_text(encoding="utf-8")
        self.assertIn("use_fast=True", text)
        self.assertIn("tokenizer.json", text)
        self.assertIn("save_pretrained", text)
        self.assertIn("llm-jp/llm-jp-3-980m-instruct3", text)
        self.assertIn("sbintuitions/sarashina2.2-0.5b-instruct-v0.1", text)

    def test_lora_and_teacher_use_the_shared_loader(self):
        lora = (ROOT / "pipeline" / "llm" / "lora_train.py").read_text(encoding="utf-8")
        teacher = (ROOT / "pipeline" / "llm" / "teacher.py").read_text(encoding="utf-8")
        self.assertIn("load_candidate_tokenizer", lora)
        self.assertNotIn("AutoTokenizer.from_pretrained(model_id)", lora)
        self.assertIn("load_candidate_tokenizer", teacher)

    def test_llm_dry_checks_tokenizers_before_training(self):
        text = (ROOT / "pipeline" / "modal_app.py").read_text(encoding="utf-8")
        self.assertIn("def llm_tokenizer_check", text)
        dry = text.split("def llm_dry", 1)[1].split("def llm_ingest_remote", 1)[0]
        self.assertIn("llm_tokenizer_check", dry)
        self.assertLess(dry.find("llm_tokenizer_check"), dry.find("llm_lora_h100"))
