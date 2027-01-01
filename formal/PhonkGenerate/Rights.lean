/- 非商用の項目は商用の学習へ入れない。 -/

inductive Split where
  | commercial
  | noncommercial
  deriving DecidableEq, Repr

def commercialSafe (split : Split) : Bool :=
  split == Split.commercial

theorem noncommercial_not_safe : commercialSafe Split.noncommercial = false := by decide

theorem commercial_is_safe : commercialSafe Split.commercial = true := by decide

/-- J-POP 候補は、例外なく非商用。ライセンス表示が食い違うものも非商用。 -/
def splitCandidate (jpopCandidate licenseConflict : Bool) : Split :=
  if jpopCandidate || licenseConflict then Split.noncommercial else Split.commercial

theorem jpop_is_noncommercial (conflict : Bool) :
    splitCandidate true conflict = Split.noncommercial := by cases conflict <;> decide

theorem conflict_is_noncommercial (jpop : Bool) :
    splitCandidate jpop true = Split.noncommercial := by cases jpop <;> decide
