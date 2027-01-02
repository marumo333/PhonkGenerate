"""公式 API での教師生成。網には出ない。"""
from __future__ import annotations

import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from pipeline.llm import generate
from pipeline.llm.ingest import check_run_record

VERSION = "DeepSeek-V4.1-Flash-1214"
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
            self.path,
            PLANS,
            key="dummy-key",
            spend=spend or self.spend(),
            system="json",
            model_version=VERSION,
            send=send,
        )

    def test_writes_rows_and_a_record_the_ingest_accepts(self):
        spend = self.spend()
        self.assertTrue(self.run_file(lambda body, key: answer(body), spend))
        rows = [json.loads(line) for line in self.path.read_text(encoding="utf-8").split("\n") if line]
        self.assertEqual(sorted(row["plan_id"] for row in rows), [plan_id for plan_id, _ in PLANS])
        record = check_run_record(self.path)
        self.assertEqual(record["model"], "deepseek-flash")
        self.assertEqual(record["version_at_check"], VERSION)
        self.assertAlmostEqual(spend.used, 2 * generate.usd_of(USAGE))
        saved = generate.read_spend(self.out / "spend.json")
        self.assertEqual(saved["id"], spend.id)
        self.assertAlmostEqual(saved["usd"], spend.used)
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
                model_version=VERSION,
                send=lambda body, key: self.fail("送らない"),
            )
        with self.assertRaisesRegex(RuntimeError, "指示"):
            generate.generate_file(
                self.path,
                PLANS,
                key="dummy-key",
                spend=self.spend(),
                system="json 直した指示",
                model_version=VERSION,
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
        for model in ("gpt-x", "deepseek-v5-flash", "deepseek-r1-distill-qwen-flash"):
            with self.assertRaisesRegex(RuntimeError, "Flash ではない"):
                self.run_file(lambda body, key: answer(body, model=model))

    def test_ingest_rejects_a_record_without_the_checked_version(self):
        self.run_file(lambda body, key: answer(body))
        record_path = self.out / "teacher-00000-007.jsonl.run.json"
        record = json.loads(record_path.read_text(encoding="utf-8"))
        for key, value in (("version_at_check", "deepseek-v5-flash"), ("response_models", [])):
            record_path.write_text(json.dumps({**record, key: value}), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                check_run_record(self.path)

    def test_resume_keeps_the_answering_models(self):
        def stop_after_first(body, key):
            if '"p0"' not in json.loads(body)["messages"][1]["content"]:
                raise urllib.error.HTTPError("u", 401, "", hdrs=None, fp=None)
            return answer(body, model="deepseek-v4.1-flash-1214")

        with self.assertRaises(RuntimeError):
            self.run_file(stop_after_first)
        self.run_file(lambda body, key: answer(body))
        self.assertEqual(check_run_record(self.path)["model"], "deepseek-flash")
        record = json.loads((self.out / "teacher-00000-007.jsonl.run.json").read_text(encoding="utf-8"))
        self.assertEqual(record["response_models"], ["deepseek-flash", "deepseek-v4.1-flash-1214"])

    def test_unwritable_text_drops_only_that_item(self):
        def send(body, key):
            payload = answer(body)
            content = payload["choices"][0]["message"]["content"]
            payload["choices"][0]["message"]["content"] = content.replace('"plan_id": "p1"', '"plan_id": "p1", "x": "\\ud83d"')
            return payload

        self.run_file(send)
        text = self.path.read_text(encoding="utf-8")
        self.assertNotIn('"p1"', text)
        self.assertIn('"p0"', text)

    def ledger(self, spent: float, containers=()) -> Path:
        path = self.out / "llm-ledger.json"
        path.write_text(json.dumps({"spent_usd": spent, "containers": list(containers)}), encoding="utf-8")
        return path

    def test_spend_not_yet_in_the_ledger_still_counts_against_it(self):
        # 台帳は 8 ドル。生成費は台帳に足す前なので、通算 4 ドルで止まる。
        first = self.spend()
        first.max_usd = generate.allowance(self.ledger(8.0), first.id)
        self.assertAlmostEqual(first.max_usd, 4.0)
        first.hold(3.9)
        first.settle(3.9, 3.9)
        again = self.spend()
        again.max_usd = generate.allowance(self.ledger(8.0), again.id)
        with self.assertRaises(generate.SpendLimit):
            again.hold(0.2)

    def test_spend_already_in_the_ledger_is_not_counted_twice(self):
        path = self.ledger(11.0, [{"id": "api:x", "billed_usd": 3.0}])
        self.assertAlmostEqual(generate.allowance(path, "x"), 4.0)
        self.assertAlmostEqual(generate.allowance(path, "y"), 1.0)
        self.assertEqual(generate.allowance(None, "x"), 6.0)
        with self.assertRaises(RuntimeError):
            generate.allowance(self.ledger(float("nan")), "x")

    def test_two_generations_cannot_share_the_spend_record(self):
        path = self.out / "spend.json"
        with generate.only_one(path):
            with self.assertRaisesRegex(RuntimeError, "別の生成"):
                with generate.only_one(path):
                    pass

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
