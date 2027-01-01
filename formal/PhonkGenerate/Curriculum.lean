/- カリキュラムは 1 から 5 の順にだけ進む。 -/

def stageAllowed (stage : Nat) (prevFinished : Bool) : Bool :=
  if stage == 1 then true
  else if stage ≥ 2 && stage ≤ 5 then prevFinished
  else false

theorem stage1_starts : stageAllowed 1 false = true := by decide

theorem stage2_needs_stage1 : stageAllowed 2 false = false := by decide

theorem stage2_after_stage1 : stageAllowed 2 true = true := by decide

theorem stage6_rejected : stageAllowed 6 true = false := by decide
