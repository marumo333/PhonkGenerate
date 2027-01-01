/- 微調整は、つくよみちゃんのみの学習と評価と go の決定のあと。 -/

def finetuneAllowed (trained evaluated go : Bool) : Bool :=
  trained && evaluated && go

theorem no_train_blocks : finetuneAllowed false true true = false := by decide

theorem no_eval_blocks : finetuneAllowed true false true = false := by decide

theorem no_go_blocks : finetuneAllowed true true false = false := by decide

theorem all_ready_allows : finetuneAllowed true true true = true := by decide

/- consistency distillation は、M4 Air の遅延測定と評価と go と、85 ドル以内の費用のあと。 -/

def distillationAllowed (latencyMeasured tooSlow evaluated go costFits : Bool) : Bool :=
  latencyMeasured && tooSlow && evaluated && go && costFits

theorem no_latency_blocks : distillationAllowed false true true true true = false := by decide

theorem not_slow_blocks : distillationAllowed true false true true true = false := by decide

theorem no_distill_eval_blocks : distillationAllowed true true false true true = false := by decide

theorem no_distill_go_blocks : distillationAllowed true true true false true = false := by decide

theorem over_budget_blocks : distillationAllowed true true true true false = false := by decide

theorem distill_all_ready_allows : distillationAllowed true true true true true = true := by decide
