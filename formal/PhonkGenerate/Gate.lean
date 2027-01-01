/- 微調整は、つくよみちゃんのみの学習と評価と go の決定のあと。 -/

def finetuneAllowed (trained evaluated go : Bool) : Bool :=
  trained && evaluated && go

theorem no_train_blocks : finetuneAllowed false true true = false := by decide

theorem no_eval_blocks : finetuneAllowed true false true = false := by decide

theorem no_go_blocks : finetuneAllowed true true false = false := by decide

theorem all_ready_allows : finetuneAllowed true true true = true := by decide
