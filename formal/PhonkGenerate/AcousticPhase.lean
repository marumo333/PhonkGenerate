/- 音響は、下書きが終わってから拡散へ進む。 -/

def diffusionAllowed (draftFinished : Bool) : Bool :=
  draftFinished

theorem diffusion_needs_draft : diffusionAllowed false = false := by decide

theorem diffusion_after_draft : diffusionAllowed true = true := by decide
