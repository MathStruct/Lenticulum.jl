import Mathlib.Analysis.Matrix.Spectrum
import Mathlib.Tactic

/-!
# The eigenvectors of a Hermitian matrix

For `CoverSpectrum.lean` and `DampingEdge.lean`. This is a file of its own to keep the chain of imports short: `lake build` stops with a stack overflow when the chain gets too long.

* `vecs`: the eigenvectors as the columns of a matrix.
* `apply`: a function of a Hermitian matrix, through its eigenvalues.
-/

open Matrix

namespace Lenticulum.CoverSpectrum

variable {q : Type*} [Fintype q] [DecidableEq q] {A : Matrix q q ℂ}

/-- The eigenvectors as the columns of a matrix. -/
noncomputable def vecs (hA : A.IsHermitian) : Matrix q q ℂ := (hA.eigenvectorUnitary : Matrix q q ℂ)

theorem vecs_left (hA : A.IsHermitian) : (vecs hA)ᴴ * vecs hA = 1 := mem_unitaryGroup_iff'.1 hA.eigenvectorUnitary.2

theorem vecs_right (hA : A.IsHermitian) : vecs hA * (vecs hA)ᴴ = 1 := mem_unitaryGroup_iff.1 hA.eigenvectorUnitary.2

/-- A function of a Hermitian matrix, through its eigenvalues. -/
noncomputable def apply (hA : A.IsHermitian) (f : ℝ → ℝ) : Matrix q q ℂ := vecs hA * diagonal (fun i => ((f (hA.eigenvalues i) : ℝ) : ℂ)) * (vecs hA)ᴴ

theorem apply_id (hA : A.IsHermitian) : apply hA (fun x => x) = A := by
  conv_rhs => rw [hA.spectral_theorem, Unitary.conjStarAlgAut_apply]
  rfl

end Lenticulum.CoverSpectrum
