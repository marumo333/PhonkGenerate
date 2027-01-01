"""公式 API での教師生成。網には出ない。"""
from __future__ import annotations

import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from pipeline.llm import generate
from pipeline.llm.ingest import api_spend, check_run_record

PLANS = [(f"p{index}", {"bpm": 150}) for index in range(7)]
USAGE = {"prompt_tokens": 1000, "prompt_tokens_details": {"prompt_cache_hit_tokens": 400}, "completion_tokens": 500}


def answer(body: bytes, *, model: str = "deepseek-flash", skip: str = "") -> dict:
    rows = [json.loads(line) for line in json.loads(body)["messages"][1]["content"].split("\n")]
    items = [
        {"plan_id": row["plan_id"], "requests": [{"style": "casual", "text": "曲"}], "lyrics": {}}
        for row in rows
        if row["plan_id"] != skip
    ]
    return {"model": model, "usage": USAGE, "choices": [{"message": {"content": json.dumps({"items": items})}}]}


class GenerateTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        self.path = self.out / "teacher-00000-007.jsonl"

    def spend(self, max_usd: float = 1.0) -> generate.Spend:
        return generate.Spend(self.out / "spend.json", max_usd)

    def run_file(self, send, spend=None) -> bool:
        return generate.generate_file(
            self.path, PLANS, key="dummy-key", spend=spend or self.spend(), system="json", send=send
        )

    def test_writes_rows_and_a_record_the_ingest_accepts(self):
        spend = self.spend()
        self.assertTrue(self.run_file(lambda body, key: answer(body), spend))
        rows = [json.loads(line) for line in self.path.read_text(encoding="utf-8").split("\n") if line]
        self.assertEqual(sorted(row["plan_id"] for row in rows), [plan_id for plan_id, _ in PLANS])
        record = check_run_record(self.path)
        self.assertEqual(record["model"], "deepseek-flash")
        self.assertAlmostEqual(api_spend([record])[spend.id], spend.used, places=4)
        self.assertAlmostEqual(spend.used, 2 * generate.usd_of(USAGE))
        self.assertNotIn("dummy-key", (self.out / "teacher-00000-007.jsonl.run.json").read_text(encoding="utf-8"))
        self.assertFalse(self.run_file(lambda body, key: self.fail("済みのファイルは頼み直さない")))

    def test_output_from_other_plans_is_not_reused(self):
        self.run_file(lambda body, key: answer(body))
        with self.assertRaisesRegex(RuntimeError, "別の曲プラン"):
            generate.generate_file(
                self.path,
                [("p0", {"bpm": 90})],
                key="dummy-key",
                spend=self.spend(),
                system="json",
                send=lambda body, key: self.fail("送らない"),
            )

    def test_missing_items_are_asked_again_once(self):
        asked = []

        def send(body, key):
            asked.append(body)
            return answer(body, skip="p3")

        self.run_file(send)
        self.assertEqual(len(asked), 3)
        self.assertNotIn('"p3"', self.path.read_text(encoding="utf-8"))

    def test_stops_before_the_spend_limit(self):
        with self.assertRaises(generate.SpendLimit):
            self.run_file(lambda body, key: self.fail("上限を超える依頼は送らない"), self.spend(max_usd=0.001))

    def test_held_money_counts_after_a_crash(self):
        spend = self.spend()
        spend.hold(0.5)
        self.assertAlmostEqual(self.spend().used, 0.5)

    def test_other_models_are_not_mixed_in(self):
        with self.assertRaisesRegex(RuntimeError, "Flash ではない"):
            self.run_file(lambda body, key: answer(body, model="gpt-x"))

    def test_http_error_shows_only_the_status(self):
        def send(body, key):
            raise urllib.error.HTTPError("u", 401, "bad key dummy-key", hdrs=None, fp=None)

        with self.assertRaisesRegex(RuntimeError, "^DeepSeek API: HTTP 401$"):
            self.run_file(send)

    def test_key_shape_is_checked(self):
        with mock.patch.dict("os.environ", {"DEEPSEEK_API_KEY": "abc\ndef"}):
            with self.assertRaises(RuntimeError) as caught:
                generate.api_key()
        self.assertNotIn("abc", str(caught.exception))

    def test_system_prompt_is_the_brief_without_the_operating_steps(self):
        prompt = generate.system_prompt()
        self.assertIn("## 歌詞", prompt)
        self.assertNotIn("modal run", prompt)
        self.assertIn('"items"', prompt)


class ApiSpendLedgerTest(unittest.TestCase):
    def test_api_spend_counts_toward_the_cap_but_not_toward_the_invoice(self):
        from pipeline.billing import LLM_LEDGER, Budget

        with tempfile.TemporaryDirectory() as tmp:
            invoice = [0.0]

            def budget(ledger_file):
                return Budget(Path(tmp), ledger_file=ledger_file, fetch=lambda: {"modal_usd": invoice[0], "matched": 0})

            llm = budget(LLM_LEDGER)
            llm.record_api("a", 3.0)
            llm.record_api("a", 4.0)
            llm.record_api("a", 1.0)
            self.assertAlmostEqual(llm.status()["spent_usd"], 4.0)
            invoice[0] = 2.0
            # 実行中に増えた Modal の請求 2 ドルと、API の 4 ドル。
            self.assertAlmostEqual(llm.status()["spent_usd"], 6.0)
            # 台帳に無い請求は音声が持つ。API の支出は引かず、数えもしない。
            self.assertAlmostEqual(budget("ledger.json").status()["spent_usd"], 2.0)


if __name__ == "__main__":
    unittest.main()
