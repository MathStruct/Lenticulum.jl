import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Slope
import Mathlib.Tactic.NoncommRing

/-!
# The order of two directional steps

Vault note: `Relation and Clock Experiments`, §7 (F25). A variance-preserving step along the range of a projection `A` with strength `p = 1 - exp (-u/2)`
is `x ↦ N(M x, 1 - M Mᵀ)` with `M = 1 - p A`. For two projections `A`, `B` the two orders of the steps differ:

* `mean_gap`, `cov_gap`: the gaps of the means and of the covariances, for any two projections;
* `norm_commutator_apply`: for lines at the angle `θ` the gap of the means is `p q |sin 2θ| / 2` for every unit vector in their plane;
* `cov_gap_lines`, `frobenius_lines`: the gap of the covariances for equal times;
* `tendsto_mean_gap`, `tendsto_cov_gap`: the leading orders `u² / 8` and `√2 / 4 u³` for small times.
-/

open Matrix Filter Topology

namespace Lenticulum

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- The matrix of a step of strength `p` along the range of `A`. -/
def stepMatrix (p : ℝ) (A : Matrix n n ℝ) : Matrix n n ℝ := 1 - p • A

/-- The covariance after a step with matrix `M` from a law with covariance `S`. -/
def stepCov (M S : Matrix n n ℝ) : Matrix n n ℝ := M * S * Mᵀ + (1 - M * Mᵀ)

variable {A B : Matrix n n ℝ} {p q : ℝ}

/-- **The gap of the means.** -/
theorem mean_gap (p q : ℝ) (A B : Matrix n n ℝ) :
    stepMatrix q B * stepMatrix p A - stepMatrix p A * stepMatrix q B = (p * q) • (B * A - A * B) := by
  simp only [stepMatrix, sub_mul, mul_sub, one_mul, mul_one, smul_mul_assoc, mul_smul_comm, smul_sub, smul_smul]
  rw [mul_comm q p]
  abel

theorem stepMatrix_sq (hA : A * A = A) : stepMatrix p A * stepMatrix p A = 1 - (p * (2 - p)) • A := by
  simp only [stepMatrix, sub_mul, mul_sub, one_mul, mul_one, smul_mul_assoc, mul_smul_comm, hA]
  module

omit [Fintype n] in
theorem transpose_stepMatrix (hA : Aᵀ = A) : (stepMatrix p A)ᵀ = stepMatrix p A := by
  simp [stepMatrix, transpose_sub, transpose_smul, hA]

/-- The covariance after two steps from a point. -/
theorem stepCov_two (hA' : Aᵀ = A) (hB' : Bᵀ = B) :
    stepCov (stepMatrix q B) (stepCov (stepMatrix p A) 0) =
      1 - stepMatrix q B * (stepMatrix p A * stepMatrix p A) * stepMatrix q B := by
  simp only [stepCov, transpose_stepMatrix hA', transpose_stepMatrix hB', mul_zero, zero_mul, zero_add]
  noncomm_ring

/-- **The gap of the covariances**, "`A`, then `B`" minus "`B`, then `A`", from any starting point. -/
theorem cov_gap (hA : A * A = A) (hB : B * B = B) (hA' : Aᵀ = A) (hB' : Bᵀ = B) :
    stepCov (stepMatrix q B) (stepCov (stepMatrix p A) 0) - stepCov (stepMatrix p A) (stepCov (stepMatrix q B) 0) =
      -(p * q) • ((q - p) • (A * B + B * A) + (p * (2 - q)) • (A * B * A) - (q * (2 - p)) • (B * A * B)) := by
  rw [stepCov_two hA' hB', stepCov_two hB' hA', stepMatrix_sq hA, stepMatrix_sq hB]
  simp only [stepMatrix, sub_mul, mul_sub, one_mul, mul_one, smul_mul_assoc, mul_smul_comm, mul_assoc, hA, hB]
  module

/-! ### Lines -/

section Lines

variable {a b : n → ℝ} {θ : ℝ}

/-- The projection onto the line of a unit vector. -/
def lineProj (a : n → ℝ) : Matrix n n ℝ := vecMulVec a a

omit [DecidableEq n] in
theorem lineProj_mul (a b : n → ℝ) : lineProj a * lineProj b = (a ⬝ᵥ b) • vecMulVec a b := by
  rw [lineProj, lineProj, vecMulVec_mul_vecMulVec, vecMulVec_smul]

omit [DecidableEq n] in
theorem lineProj_sq (ha : a ⬝ᵥ a = 1) : lineProj a * lineProj a = lineProj a := by rw [lineProj_mul, ha, one_smul, lineProj]

omit [Fintype n] [DecidableEq n] in
theorem transpose_lineProj (a : n → ℝ) : (lineProj a)ᵀ = lineProj a := by rw [lineProj, transpose_vecMulVec]

omit [DecidableEq n] in
theorem lineProj_mul_mul (a b : n → ℝ) : lineProj a * lineProj b * lineProj a = (a ⬝ᵥ b) ^ 2 • lineProj a := by
  rw [lineProj_mul, smul_mul_assoc, lineProj, vecMulVec_mul_vecMulVec, dotProduct_comm b a, vecMulVec_smul, smul_smul, sq]

omit [DecidableEq n] in
/-- **The commutator for two lines** at the angle `θ`, which is the gap of the means without the factor `p q`, has the length `|sin 2θ| / 2` for every unit vector `x = s a + r b` of their plane. The squares are stated. -/
theorem norm_commutator_apply (ha : a ⬝ᵥ a = 1) (hb : b ⬝ᵥ b = 1) (hab : a ⬝ᵥ b = Real.cos θ) (s r : ℝ) :
    let x := s • a + r • b
    let d := (lineProj b * lineProj a - lineProj a * lineProj b) *ᵥ x
    d ⬝ᵥ d = (Real.sin (2 * θ) / 2) ^ 2 * (x ⬝ᵥ x) := by
  have hba : b ⬝ᵥ a = Real.cos θ := by rw [dotProduct_comm, hab]
  have hs : Real.sin θ ^ 2 = 1 - Real.cos θ ^ 2 := by linarith [Real.sin_sq_add_cos_sq θ]
  have e : (lineProj b * lineProj a - lineProj a * lineProj b) *ᵥ (s • a + r • b) =
      (Real.cos θ * (s + r * Real.cos θ)) • b - (Real.cos θ * (s * Real.cos θ + r)) • a := by
    rw [lineProj_mul, lineProj_mul, hab, hba, sub_mulVec, smul_mulVec, smul_mulVec, vecMulVec_mulVec, vecMulVec_mulVec]
    simp only [dotProduct_add, dotProduct_smul, ha, hb, hab, hba, smul_eq_mul, mul_one, op_smul_eq_smul, smul_smul]
  simp only [e]
  simp only [dotProduct_add, add_dotProduct, dotProduct_sub, sub_dotProduct, dotProduct_smul, smul_dotProduct, ha, hb, hab, hba, smul_eq_mul, mul_one]
  rw [Real.sin_two_mul, show (2 * Real.sin θ * Real.cos θ / 2) ^ 2 = Real.sin θ ^ 2 * Real.cos θ ^ 2 by ring, hs]
  ring

/-- The gap of the covariances for two lines and equal strengths. -/
theorem cov_gap_lines (ha : a ⬝ᵥ a = 1) (hb : b ⬝ᵥ b = 1) (hab : a ⬝ᵥ b = Real.cos θ) (p : ℝ) :
    stepCov (stepMatrix p (lineProj b)) (stepCov (stepMatrix p (lineProj a)) 0) - stepCov (stepMatrix p (lineProj a)) (stepCov (stepMatrix p (lineProj b)) 0) =
      (p ^ 3 * (2 - p) * Real.cos θ ^ 2) • (lineProj b - lineProj a) := by
  rw [cov_gap (lineProj_sq ha) (lineProj_sq hb) (transpose_lineProj a) (transpose_lineProj b), lineProj_mul_mul, lineProj_mul_mul, dotProduct_comm b a, hab]
  module

omit [DecidableEq n] in
/-- The squared Frobenius norm of the difference of the two projections is `2 sin² θ`. -/
theorem frobenius_lines (ha : a ⬝ᵥ a = 1) (hb : b ⬝ᵥ b = 1) (hab : a ⬝ᵥ b = Real.cos θ) :
    ∑ i, ∑ j, (lineProj b - lineProj a) i j ^ 2 = 2 * Real.sin θ ^ 2 := by
  have e : ∀ i j, (lineProj b - lineProj a) i j ^ 2 = b i * b i * (b j * b j) - 2 * (a i * b i * (a j * b j)) + a i * a i * (a j * a j) := fun i j => by
    simp only [lineProj, Matrix.sub_apply, vecMulVec_apply]; ring
  simp only [e, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_mul]
  simp only [dotProduct] at ha hb hab
  rw [ha, hb, hab]
  linarith [Real.sin_sq_add_cos_sq θ]

end Lines

/-! ### Small times -/

/-- The strength of a step of time `u`. -/
noncomputable def stepStrength (u : ℝ) : ℝ := 1 - Real.exp (-u / 2)

theorem tendsto_stepStrength : Tendsto (fun u => stepStrength u / u) (𝓝[≠] 0) (𝓝 (1 / 2)) := by
  have h : HasDerivAt stepStrength (1 / 2) 0 := by
    have := ((HasDerivAt.div_const (hasDerivAt_neg (0 : ℝ)) 2).exp).const_sub 1
    refine this.congr_deriv ?_
    norm_num
  have h2 := hasDerivAt_iff_tendsto_slope.1 h
  refine h2.congr fun u => ?_
  simp [slope_def_field, stepStrength]

theorem tendsto_stepStrength_zero : Tendsto stepStrength (𝓝[≠] 0) (𝓝 0) := by
  have h : Continuous stepStrength := by unfold stepStrength; fun_prop
  simpa [stepStrength] using (h.tendsto 0).mono_left nhdsWithin_le_nhds

/-- The factor `p q` of the gap of the means, for `u = v → 0`: with `norm_commutator_apply` the gap is `u² |sin 2θ| / 8` to leading order. -/
theorem tendsto_mean_gap : Tendsto (fun u => stepStrength u ^ 2 * (1 / 2) / u ^ 2) (𝓝[≠] 0) (𝓝 (1 / 8)) := by
  have := (tendsto_stepStrength.pow 2).mul_const (1 / 2 : ℝ)
  norm_num at this ⊢
  refine this.congr fun u => ?_
  ring

/-- The factor of the gap of the covariances times `√2`, for `u = v → 0`: with `cov_gap_lines` and `frobenius_lines` the Frobenius norm of the gap is
`√2 / 4 u³ cos² θ |sin θ|` to leading order. -/
theorem tendsto_cov_gap : Tendsto (fun u => stepStrength u ^ 3 * (2 - stepStrength u) * √2 / u ^ 3) (𝓝[≠] 0) (𝓝 (√2 / 4)) := by
  have := ((tendsto_stepStrength.pow 3).mul ((tendsto_const_nhds (x := (2 : ℝ))).sub tendsto_stepStrength_zero)).mul_const √2
  refine (this.congr fun u => ?_).trans_eq ?_
  · ring
  · congr 1; ring

end Lenticulum
