import Lake
open Lake DSL

package «phonkgenerate» where
  leanOptions := #[⟨`autoImplicit, false⟩]

@[default_target]
lean_lib PhonkGenerate
