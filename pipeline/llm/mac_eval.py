"""Mac の MLX で、4bit にした候補を 100 件で評価する。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline.llm.dataset import load_eval_items
from pipeline.llm.eval import evaluate_items, write_eval
from pipeline.llm.predict import MAX_NEW_TOKENS, build_prompt, parse_plan


def mlx_predictor(model_path: Path):
    from mlx_lm import generate, load

    model, tokenizer = load(str(model_path))

    def predict(request: str) -> dict | None:
        return parse_plan(generate(model, tokenizer, prompt=build_prompt(request), max_tokens=MAX_NEW_TOKENS, verbose=False))

    return predict


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MLX の 4bit モデルを 100 件で評価する")
    parser.add_argument("model", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args(argv)
    report = evaluate_items(load_eval_items(), predict=mlx_predictor(args.model))
    report["model"] = str(args.model)
    write_eval(args.report, report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
