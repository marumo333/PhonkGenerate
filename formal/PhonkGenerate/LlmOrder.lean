/- 曲プラン LLM は、データ生成と検査のあとで LoRA を学習する。評価セットは学習と交わらない。 -/

def loraAllowed (generated filtered : Bool) : Bool :=
  generated && filtered

theorem lora_needs_generated_and_filtered : loraAllowed false true = false := by decide

theorem lora_needs_filter : loraAllowed true false = false := by decide

theorem lora_after_data_and_filter : loraAllowed true true = true := by decide

def evalDisjoint (overlap : Nat) : Bool :=
  overlap == 0

theorem eval_overlap_rejected : evalDisjoint 1 = false := by decide

theorem eval_disjoint_ok : evalDisjoint 0 = true := by decide
