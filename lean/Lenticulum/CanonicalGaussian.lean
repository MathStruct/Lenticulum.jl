import Lenticulum.GaussianInversion
import Lenticulum.SquareRootFactors
import Mathlib.Analysis.Matrix.Order
import Mathlib.Analysis.Matrix.PosDef

/-!
# Gaussian beliefs in canonical form

`vault/Gaussian Graphs/Beliefs/Gaussian Belief.md`. The belief `(η, Λ)` is the function `exp (-xᵀ Λ x / 2 + ηᵀ x)`; it need not be normalisable.

* `canonical_mul`: pooling adds the parameters.
* `integral_canonical`, `log_integral_canonical`: the log partition for `Λ ≻ 0`.
* `canonical_finite_iff`: for `Λ ⪰ 0` the mass is finite exactly if `Λ ≻ 0`, whatever `η` is.
* `mean_isMax`: `Λ⁻¹ η` is the only maximum.
* `sharp_belief_dominates`: if one of two pooled beliefs keeps its mean and its precision grows, the pooled mean goes to that mean.
-/

open MeasureTheory Matrix Filter Topology Module
open scoped InnerProductSpace

namespace Lenticulum.CanonicalGaussian

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The unnormalised belief with the information vector `η` and the precision `Λ`. -/
noncomputable def canonical (η : ι → ℝ) (Λ : Matrix ι ι ℝ) (x : EuclideanSpace ℝ ι) : ℝ := Real.exp (-(x.ofLp ⬝ᵥ (Λ *ᵥ x.ofLp)) / 2 + η ⬝ᵥ x.ofLp)

omit [DecidableEq ι] in
/-- **Pooling is addition**, for all parameters. -/
theorem canonical_mul (η η' : ι → ℝ) (Λ Λ' : Matrix ι ι ℝ) (x : EuclideanSpace ℝ ι) :
    canonical η Λ x * canonical η' Λ' x = canonical (η + η') (Λ + Λ') x := by
  rw [canonical, canonical, canonical, ← Real.exp_add, add_mulVec, dotProduct_add, add_dotProduct]
  congr 1
  ring

omit [DecidableEq ι] in
theorem continuous_canonical (η : ι → ℝ) (Λ : Matrix ι ι ℝ) : Continuous (canonical η Λ) := by
  unfold canonical
  simp only [dotProduct, mulVec]
  fun_prop

/-- Completing the square, for a symmetric and invertible precision. -/
theorem canonical_eq {Λ : Matrix ι ι ℝ} (hs : Λᵀ = Λ) (hu : IsUnit Λ.det) (η : ι → ℝ) (x : EuclideanSpace ℝ ι) :
    canonical η Λ x = Real.exp (η ⬝ᵥ (Λ⁻¹ *ᵥ η) / 2) * Real.exp (-((x.ofLp - Λ⁻¹ *ᵥ η) ⬝ᵥ (Λ *ᵥ (x.ofLp - Λ⁻¹ *ᵥ η))) / 2) := by
  rw [canonical, ← Real.exp_add]
  congr 1
  have h1 : Λ *ᵥ (Λ⁻¹ *ᵥ η) = η := by rw [mulVec_mulVec, mul_nonsing_inv _ hu, one_mulVec]
  have h2 : (Λ⁻¹ *ᵥ η) ⬝ᵥ (Λ *ᵥ x.ofLp) = η ⬝ᵥ x.ofLp := by
    rw [dotProduct_mulVec, ← mulVec_transpose, hs, h1]
  rw [mulVec_sub, h1, dotProduct_sub, sub_dotProduct, sub_dotProduct, h2, dotProduct_comm x.ofLp η, dotProduct_comm (Λ⁻¹ *ᵥ η) η]
  ring

/-- **The mean is the only maximum.** -/
theorem mean_isMax {Λ : Matrix ι ι ℝ} (hΛ : Λ.PosDef) (η : ι → ℝ) {x : EuclideanSpace ℝ ι} (hx : x.ofLp ≠ Λ⁻¹ *ᵥ η) :
    canonical η Λ x < canonical η Λ (WithLp.toLp 2 (Λ⁻¹ *ᵥ η)) := by
  have hs : Λᵀ = Λ := by rw [← conjTranspose_eq_transpose_of_trivial]; exact hΛ.isHermitian
  have h1 := hΛ.dotProduct_mulVec_pos (sub_ne_zero.2 hx)
  rw [star_trivial] at h1
  rw [canonical_eq hs hΛ.det_pos.ne'.isUnit, canonical_eq hs hΛ.det_pos.ne'.isUnit]
  refine mul_lt_mul_of_pos_left (Real.exp_lt_exp.2 ?_) (Real.exp_pos _)
  simp only [sub_self, zero_dotProduct]
  linarith

section
open scoped MatrixOrder ComplexOrder Matrix.Norms.L2Operator

theorem exists_factor {Λ : Matrix ι ι ℝ} (hΛ : Λ.PosDef) : ∃ B : Matrix ι ι ℝ, B.det ≠ 0 ∧ Λ = Bᵀ * B := by
  obtain ⟨B, hB, h⟩ := CStarAlgebra.isStrictlyPositive_iff_eq_star_mul_self.1 hΛ.isStrictlyPositive
  exact ⟨B, (Matrix.isUnit_iff_isUnit_det _ |>.1 hB).ne_zero, by rw [h, star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial]⟩

end

/-- The mass of a proper belief. -/
theorem integral_canonical {Λ : Matrix ι ι ℝ} (hΛ : Λ.PosDef) (η : ι → ℝ) :
    ∫ x, canonical η Λ x = Real.exp (η ⬝ᵥ (Λ⁻¹ *ᵥ η) / 2) * ((2 * Real.pi) ^ (Fintype.card ι / 2 : ℝ) / √Λ.det) := by
  have hs : Λᵀ = Λ := by rw [← conjTranspose_eq_transpose_of_trivial]; exact hΛ.isHermitian
  obtain ⟨B, hBdet, hΛB⟩ := exists_factor hΛ
  have hdet : √Λ.det = |B.det| := by rw [hΛB, det_mul, det_transpose, ← sq, Real.sqrt_sq_eq_abs]
  let L : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι := toEuclideanCLM (n := ι) (𝕜 := ℝ) B
  have hL : LinearMap.det (L : EuclideanSpace ℝ ι →ₗ[ℝ] EuclideanSpace ℝ ι) = B.det := by
    simp only [L]
    rw [coe_toEuclideanCLM_eq_toEuclideanLin]; exact LinearMap.det_toLpLin 2 B
  let T : EuclideanSpace ℝ ι ≃L[ℝ] EuclideanSpace ℝ ι := (LinearEquiv.ofIsUnitDet (f := (L : EuclideanSpace ℝ ι →ₗ[ℝ] EuclideanSpace ℝ ι))
    (v := (EuclideanSpace.basisFun ι ℝ).toBasis) (v' := (EuclideanSpace.basisFun ι ℝ).toBasis) (by rw [LinearMap.det_toMatrix, hL]; exact hBdet.isUnit)).toContinuousLinearEquiv
  have hT : ∀ x, T x = L x := fun x => rfl
  have h1 : ∀ x, canonical η Λ x = Real.exp (η ⬝ᵥ (Λ⁻¹ *ᵥ η) / 2) * Real.exp (-(1 / 2) * ‖T (x - WithLp.toLp 2 (Λ⁻¹ *ᵥ η))‖ ^ 2) := fun x => by
    rw [canonical_eq hs hΛ.det_pos.ne'.isUnit]
    congr 2
    have h2 : ‖T (x - WithLp.toLp 2 (Λ⁻¹ *ᵥ η))‖ ^ 2 = (B *ᵥ (x.ofLp - Λ⁻¹ *ᵥ η)) ⬝ᵥ (B *ᵥ (x.ofLp - Λ⁻¹ *ᵥ η)) := by
      rw [EuclideanSpace.real_norm_sq_eq, dotProduct]
      exact Finset.sum_congr rfl fun i _ => sq _
    rw [h2, hΛB, ← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose]
    ring
  have hTdet : LinearMap.det (T : EuclideanSpace ℝ ι →ₗ[ℝ] EuclideanSpace ℝ ι) = B.det := hL
  simp only [h1]
  rw [integral_const_mul, integral_sub_right_eq_self fun x => Real.exp (-(1 / 2) * ‖T x‖ ^ 2), SquareRoot.integral_comp_equiv T fun y => Real.exp (-(1 / 2) * ‖y‖ ^ 2),
    GaussianFourier.integral_rexp_neg_mul_sq_norm one_half_pos, show Real.pi / (1 / 2) = 2 * Real.pi by ring, hTdet, hdet, finrank_euclideanSpace]
  ring

/-- **The log partition.** -/
theorem log_integral_canonical {Λ : Matrix ι ι ℝ} (hΛ : Λ.PosDef) (η : ι → ℝ) :
    Real.log (∫ x, canonical η Λ x) = η ⬝ᵥ (Λ⁻¹ *ᵥ η) / 2 - Real.log Λ.det / 2 + Fintype.card ι / 2 * Real.log (2 * Real.pi) := by
  have h := hΛ.det_pos
  rw [integral_canonical hΛ, Real.log_mul (Real.exp_pos _).ne' (by positivity), Real.log_exp, Real.log_div (by positivity) (by positivity),
    Real.log_rpow (by positivity), Real.log_sqrt h.le]
  ring

/-- **A belief is proper exactly if its precision is positive definite.** The precision is positive semidefinite here, as for likelihoods. -/
theorem canonical_finite_iff {Λ : Matrix ι ι ℝ} (hΛ : Λ.PosSemidef) (η : ι → ℝ) : ∫⁻ x, ENNReal.ofReal (canonical η Λ x) ≠ ⊤ ↔ Λ.PosDef := by
  constructor
  · intro hfin
    by_contra hnot
    have h0 : ∃ v : ι → ℝ, v ≠ 0 ∧ Λ *ᵥ v = 0 := by
      refine Matrix.exists_mulVec_eq_zero_iff.2 ?_
      by_contra hdet
      exact hnot (hΛ.posDef_iff_isUnit.2 (Matrix.isUnit_iff_isUnit_det _ |>.2 (isUnit_iff_ne_zero.2 hdet)))
    obtain ⟨v, hv, hΛv⟩ := h0
    wlog hη : 0 ≤ η ⬝ᵥ v generalizing v
    · exact this (-v) (neg_ne_zero.2 hv) (by rw [mulVec_neg, hΛv, neg_zero]) (by rw [dotProduct_neg]; linarith)
    refine hfin (SquareRoot.lintegral_eq_top_of_shift (ENNReal.continuous_ofReal.comp (continuous_canonical η Λ)).measurable
      (fun x => (ENNReal.ofReal_pos.2 (Real.exp_pos _)).ne') (v := WithLp.toLp 2 v) (fun h => hv (by simpa using congrArg WithLp.ofLp h)) fun r hr x => ?_)
    refine ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 ?_)
    have hs : Λᵀ = Λ := by rw [← conjTranspose_eq_transpose_of_trivial]; exact hΛ.isHermitian
    have h1 : v ⬝ᵥ (Λ *ᵥ x.ofLp) = 0 := by rw [dotProduct_mulVec, ← mulVec_transpose, hs, hΛv, zero_dotProduct]
    have h2 : (x + r • WithLp.toLp 2 v).ofLp = x.ofLp + r • v := rfl
    rw [h2, mulVec_add, mulVec_smul, hΛv, smul_zero, add_zero, add_dotProduct, smul_dotProduct, h1, dotProduct_add, dotProduct_smul]
    simp only [smul_eq_mul, mul_zero, add_zero]
    nlinarith [mul_nonneg hr hη]
  · intro h
    have h1 : Integrable (canonical η Λ) := Integrable.of_integral_ne_zero (by rw [integral_canonical h]; have := h.det_pos; positivity)
    rw [← ofReal_integral_eq_lintegral_ofReal h1 (.of_forall fun x => (Real.exp_pos _).le)]
    exact ENNReal.ofReal_ne_top

theorem smul_inv_eq {t : ℝ} (ht : t ≠ 0) (M : Matrix ι ι ℝ) : (t • M)⁻¹ = t⁻¹ • M⁻¹ := by
  have hd : (t • M).det = t ^ Fintype.card ι * M.det := det_smul M t
  rcases eq_or_ne M.det 0 with h | h
  · have h1 : ¬IsUnit M.det := by rw [h]; exact not_isUnit_zero
    have h2 : ¬IsUnit (t • M).det := by rw [hd, h, mul_zero]; exact not_isUnit_zero
    rw [nonsing_inv_apply_not_isUnit _ h1, nonsing_inv_apply_not_isUnit _ h2, smul_zero]
  · exact Matrix.inv_smul' M (Units.mk0 t ht) h.isUnit

theorem continuousAt_inv_line {P : Matrix ι ι ℝ} (hP : IsUnit P.det) (Λ : Matrix ι ι ℝ) : Tendsto (fun s : ℝ => (P + s • Λ)⁻¹) (𝓝 0) (𝓝 P⁻¹) := by
  have h1 : Tendsto (fun s : ℝ => P + s • Λ) (𝓝 0) (𝓝 P) := by
    have h := (by fun_prop : Continuous fun s : ℝ => P + s • Λ).tendsto 0
    rwa [zero_smul, add_zero] at h
  have h2 : ContinuousAt Ring.inverse P.det := by
    rw [Ring.inverse_eq_inv']; exact continuousAt_inv₀ hP.ne_zero
  exact (continuousAt_matrix_inv P h2).tendsto.comp h1

theorem tendsto_solve {P : Matrix ι ι ℝ} (hP : IsUnit P.det) (Λ : Matrix ι ι ℝ) (μ η : ι → ℝ) :
    Tendsto (fun s : ℝ => (P + s • Λ)⁻¹ *ᵥ (P *ᵥ μ + s • η)) (𝓝 0) (𝓝 μ) := by
  have h4 : Tendsto (fun s : ℝ => P *ᵥ μ + s • η) (𝓝 0) (𝓝 (P *ᵥ μ)) := by
    have h := (by fun_prop : Continuous fun s : ℝ => P *ᵥ μ + s • η).tendsto 0
    rwa [zero_smul, add_zero] at h
  have hμ : μ = P⁻¹ *ᵥ (P *ᵥ μ) := by rw [mulVec_mulVec, nonsing_inv_mul _ hP, one_mulVec]
  have h3 := continuousAt_inv_line hP Λ
  rw [tendsto_pi_nhds]
  intro i
  have h5 : μ i = ∑ j, P⁻¹ i j * (P *ᵥ μ) j := congrFun hμ i
  rw [h5]
  refine tendsto_finsetSum _ fun j _ => Tendsto.mul ?_ ?_
  · exact tendsto_pi_nhds.1 (tendsto_pi_nhds.1 h3 i) j
  · exact tendsto_pi_nhds.1 h4 j

/-- **A sharp belief dominates**: pool a belief with the mean `μ` and the precision `t P` with any `(η, Λ)`. As `t` grows, the mean goes to `μ`. -/
theorem sharp_belief_dominates {P : Matrix ι ι ℝ} (hP : IsUnit P.det) (μ η : ι → ℝ) (Λ : Matrix ι ι ℝ) :
    Tendsto (fun t : ℝ => (t • P + Λ)⁻¹ *ᵥ ((t • P) *ᵥ μ + η)) atTop (𝓝 μ) := by
  refine ((tendsto_solve hP Λ μ η).comp tendsto_inv_atTop_zero).congr' ((eventually_gt_atTop 0).mono fun t ht => ?_)
  have h5 : t • P + Λ = t • (P + t⁻¹ • Λ) := by rw [smul_add, smul_smul, mul_inv_cancel₀ ht.ne', one_smul]
  have h6 : (t • P) *ᵥ μ + η = t • (P *ᵥ μ + t⁻¹ • η) := by rw [smul_add, smul_smul, mul_inv_cancel₀ ht.ne', one_smul, smul_mulVec]
  change (P + t⁻¹ • Λ)⁻¹ *ᵥ (P *ᵥ μ + t⁻¹ • η) = (t • P + Λ)⁻¹ *ᵥ ((t • P) *ᵥ μ + η)
  rw [h5, h6, smul_inv_eq ht.ne', smul_mulVec, mulVec_smul, smul_smul, inv_mul_cancel₀ ht.ne', one_smul]

end Lenticulum.CanonicalGaussian
