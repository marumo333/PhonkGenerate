/- 費用上限。金額はセント単位の自然数で持つ。85 ドルは 8500 セント。 -/

def capCents : Nat := 8500

def withinCap (spentCents : Nat) : Bool :=
  spentCents ≤ capCents

theorem cap_itself_ok : withinCap 8500 = true := by decide

theorem over_cap_rejected : withinCap 8501 = false := by decide

/-- 次の費用を足すと上限を超えるなら、そのステップは始めない。 -/
def allowSpend (spentCents nextCents : Nat) : Bool :=
  spentCents + nextCents ≤ capCents

theorem allow_exact_cap : allowSpend 8400 100 = true := by decide

theorem reject_over_cap : allowSpend 8400 101 = false := by decide
