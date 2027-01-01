"""Mac の MLX で、4bit にした候補を 100 件で評価する。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline.llm.dataset import load_eval_items
from pipeline.llm.eval import evaluate_items, write_eval
from pipeline.llm.lora_train import split_by_plan
from pipeline.llm.predict import FEWSHOT, MAX_NEW_TOKENS, build_prompt, parse_plan


def few_shot_examples(train_file: Path) -> list[dict]:
    """基準 C に前置する学習データの例。Modal の評価と同じ選び方。"""
    rows = [json.loads(line) for line in train_file.read_text(encoding="utf-8").splitlines() if line]
    return split_by_plan(rows)[0][:FEWSHOT]


def mlx_predictor(model_path: Path, examples: list[dict] | None = None):
    from mlx_lm import generate, load

    model, tokenizer = load(str(model_path))

    def predict(request: str) -> dict | None:
        return parse_plan(generate(model, tokenizer, prompt=build_prompt(request, examples), max_tokens=MAX_NEW_TOKENS, verbose=False))

    return predict


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MLX の 4bit モデルを 100 件で評価する")
    parser.add_argument("model", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--examples", type=Path, help="基準 C のときだけ、学習データの JSONL を渡す")
    args = parser.parse_args(argv)
    examples = few_shot_examples(args.examples) if args.examples else None
    report = evaluate_items(load_eval_items(), predict=mlx_predictor(args.model, examples))
    report["model"] = str(args.model)
    write_eval(args.report, report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
