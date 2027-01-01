/- 非商用の項目は商用の学習へ入れない。 -/

inductive Split where
  | commercial
  | noncommercial
  deriving DecidableEq, Repr

def commercialSafe (split : Split) : Bool :=
  split == Split.commercial

theorem noncommercial_not_safe : commercialSafe Split.noncommercial = false := by decide

theorem commercial_is_safe : commercialSafe Split.commercial = true := by decide

/-- J-POP 候補で、オリジナル確認が無いものは非商用。 -/
def splitJpop (jpopCandidate verifiedOriginal : Bool) : Split :=
  if jpopCandidate && !verifiedOriginal then Split.noncommercial else Split.commercial

theorem unverified_jpop_is_noncommercial :
    splitJpop true false = Split.noncommercial := by decide

theorem verified_jpop_can_be_commercial :
    splitJpop true true = Split.commercial := by decide
