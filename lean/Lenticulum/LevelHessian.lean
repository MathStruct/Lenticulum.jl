import Lenticulum.NodeAverage

/-!
# The Hessian of the learner's potential

`vault/Relation Learners/The Implicit Diffusion Factor as a Statistical Game.md` §6, item 1. For data in a ball of radius `R` the potential
`Φ = -log p_s` has a continuous Hessian, `(1 - Cov / s²) / s²`, with `Cov` the covariance of the clean point given the noised one, and it is bounded:
`‖Φ''‖ ≤ (1 + 2 R² / s²) / s²`. So `GaussianStationary.lean` applies to the learner.
-/

open MeasureTheory ProbabilityTheory Module Filter Topology
open scoped InnerProductSpace

namespace Lenticulum

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E]

omit [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] in
@[fun_prop]
theorem continuous_rankOne_comp {T : Type*} [TopologicalSpace T] {f g : T → E} (hf : Continuous f) (hg : Continuous g) :
    Continuous fun t => InnerProductSpace.rankOne ℝ (f t) (g t) :=
  ((InnerProductSpace.rankOne ℝ : E →L[ℝ] E →L⋆[ℝ] E →L[ℝ] E).continuous.comp hf).clm_apply hg

/-- `E[y; x] p(x)`, the first moment of the clean point. -/
noncomputable def firstMoment (μ : Measure E) (s : ℝ) (x : E) : E := ∫ y, gaussianDensity s (x - y) • y ∂μ

/-- `v ↦ E[⟪y, v⟫ y; x] p(x)`, the second moment. -/
noncomputable def secondMoment (μ : Measure E) (s : ℝ) (x : E) : E →L[ℝ] E := ∫ y, gaussianDensity s (x - y) • InnerProductSpace.rankOne ℝ y y ∂μ

/-- The covariance of the clean point given the noised point `x`. -/
noncomputable def posteriorCov (μ : Measure E) (s : ℝ) (x : E) : E →L[ℝ] E :=
  (noisedDensity μ 1 s x)⁻¹ • secondMoment μ s x -
    InnerProductSpace.rankOne ℝ ((noisedDensity μ 1 s x)⁻¹ • firstMoment μ s x) ((noisedDensity μ 1 s x)⁻¹ • firstMoment μ s x)

/-- The Hessian of `Φ = -log p_s`. -/
noncomputable def levelHessian (μ : Measure E) (s : ℝ) (x : E) : E →L[ℝ] E := (s ^ 2)⁻¹ • (.id ℝ E - (s ^ 2)⁻¹ • posteriorCov μ s x)

/-- The gradient of `Φ`: the noised point minus the posterior mean, over `s²`. -/
noncomputable def levelGradient (μ : Measure E) (s : ℝ) (x : E) : E := (s ^ 2)⁻¹ • (x - (noisedDensity μ 1 s x)⁻¹ • firstMoment μ s x)

variable {μ : Measure E} [IsProbabilityMeasure μ] {s R : ℝ}

omit [FiniteDimensional ℝ E] [BorelSpace E] [IsProbabilityMeasure μ] in
theorem noisedDensity_eq (x : E) : noisedDensity μ 1 s x = ∫ y, gaussianDensity s (x - y) ∂μ := by simp [noisedDensity]

theorem integrable_kernel (hs : 0 < s) (x : E) : Integrable (fun y => gaussianDensity s (x - y)) μ := by
  simpa using integrable_gaussianDensity_sub (μ := μ) (α := 1) hs x

/-- A bounded factor under the posterior weights. -/
theorem integrable_kernel_smul {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F] (hs : 0 < s) (x : E) {φ : E → F} (hφ : Continuous φ) {B : ℝ}
    (hB : ∀ᵐ y ∂μ, ‖φ y‖ ≤ B) : Integrable (fun y => gaussianDensity s (x - y) • φ y) μ := by
  refine ((integrable_kernel hs x).mul_const B).mono' (by fun_prop : Continuous _).aestronglyMeasurable (hB.mono fun y hy => ?_)
  rw [norm_smul, Real.norm_of_nonneg (gaussianDensity_pos hs _).le]
  exact mul_le_mul_of_nonneg_left hy (gaussianDensity_pos hs _).le

theorem norm_kernel_integral_le {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F] (hs : 0 < s) (x : E) {φ : E → F} {B : ℝ}
    (hB : ∀ᵐ y ∂μ, ‖φ y‖ ≤ B) : ‖∫ y, gaussianDensity s (x - y) • φ y ∂μ‖ ≤ noisedDensity μ 1 s x * B := by
  rw [noisedDensity_eq, ← integral_mul_const]
  refine norm_integral_le_of_norm_le ((integrable_kernel hs x).mul_const B) (hB.mono fun y hy => ?_)
  rw [norm_smul, Real.norm_of_nonneg (gaussianDensity_pos hs _).le]
  exact mul_le_mul_of_nonneg_left hy (gaussianDensity_pos hs _).le

theorem continuous_kernel_integral {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F] (hs : 0 < s) {φ : E → F} (hφ : Continuous φ) {B : ℝ}
    (hB : ∀ᵐ y ∂μ, ‖φ y‖ ≤ B) : Continuous fun x => ∫ y, gaussianDensity s (x - y) • φ y ∂μ := by
  refine continuous_of_dominated (bound := fun _ => ((√(2 * Real.pi) * s) ^ finrank ℝ E)⁻¹ * B)
    (fun x => (by fun_prop : Continuous _).aestronglyMeasurable) (fun x => hB.mono fun y hy => ?_) (integrable_const _)
    (.of_forall fun y => by fun_prop)
  rw [norm_smul, Real.norm_of_nonneg (gaussianDensity_pos hs _).le]
  exact mul_le_mul (gaussianDensity_le hs _) hy (norm_nonneg _) (by positivity)

/-- **The gradient of the potential.** -/
theorem hasGradientAt_levelPotential (hs : 0 < s) (hR : ∀ᵐ y ∂μ, ‖y‖ ≤ R) (x : E) :
    HasGradientAt (levelPotential μ s) (levelGradient μ s x) x := by
  have hp := noisedDensity_pos (μ := μ) (α := 1) hs x
  have h := (hasGradientAt_log_noisedDensity (μ := μ) (α := 1) hs x).hasFDerivAt.neg
  rw [hasGradientAt_iff_hasFDerivAt]
  refine h.congr_fderiv ?_
  rw [← map_neg]
  congr 1
  have h1 : ∫ y, gaussianDensity s (x - (1 : ℝ) • y) • (s⁻¹ • (x - (1 : ℝ) • y)) ∂μ = s⁻¹ • (noisedDensity μ 1 s x • x - firstMoment μ s x) := by
    have i1 : Integrable (fun y => gaussianDensity s (x - y) • y) μ := integrable_kernel_smul hs x continuous_id hR
    rw [noisedDensity_eq, firstMoment, ← integral_smul_const, ← integral_sub ((integrable_kernel hs x).smul_const x) i1, ← integral_smul]
    refine integral_congr_ae (.of_forall fun y => ?_)
    simp only [one_smul]
    module
  rw [posteriorNoise, h1, levelGradient]
  match_scalars <;> field_simp

theorem hasFDerivAt_noisedDensity_one (hs : 0 < s) (hR : ∀ᵐ y ∂μ, ‖y‖ ≤ R) (x : E) :
    HasFDerivAt (noisedDensity μ 1 s) (-innerSL ℝ (noisedDensity μ 1 s x • levelGradient μ s x)) x := by
  have hp := noisedDensity_pos (μ := μ) (α := 1) hs x
  have h := (hasGradientAt_levelPotential hs hR x).hasFDerivAt.neg.exp
  have h1 : (fun x => Real.exp (-levelPotential μ s x)) = noisedDensity μ 1 s := by
    ext x; rw [levelPotential, neg_neg, Real.exp_log (noisedDensity_pos hs x)]
  simp only [Pi.neg_apply] at h
  rw [h1] at h
  refine h.congr_fderiv ?_
  have h2 : Real.exp (-levelPotential μ s x) = noisedDensity μ 1 s x := congrFun h1 x
  rw [h2]
  ext v
  simp

theorem hasFDerivAt_firstMoment (hs : 0 < s) (hR : ∀ᵐ y ∂μ, ‖y‖ ≤ R) (x : E) :
    HasFDerivAt (firstMoment μ s) ((s ^ 2)⁻¹ • (secondMoment μ s x - (InnerProductSpace.rankOne ℝ (firstMoment μ s x) x))) x := by
  have hcr : Continuous fun y : E => InnerProductSpace.rankOne ℝ y y := by fun_prop
  have hB2 : ∀ᵐ y ∂μ, ‖InnerProductSpace.rankOne ℝ y y‖ ≤ R ^ 2 := hR.mono fun y hy => by
    rw [InnerProductSpace.norm_rankOne, sq]
    exact mul_le_mul hy hy (norm_nonneg _) ((norm_nonneg _).trans hy)
  have key := hasFDerivAt_integral_of_dominated_of_fderiv_le (𝕜 := ℝ) (μ := μ) (F := fun x y => gaussianDensity s (x - y) • y)
    (F' := fun x y => -(s ^ 2)⁻¹ • gaussianDensity s (x - y) • InnerProductSpace.rankOne ℝ y (x - y)) (x₀ := x) (s := Set.univ)
    (bound := fun _ => (s ^ 2)⁻¹ * (((√(2 * Real.pi) * s) ^ finrank ℝ E)⁻¹ * s * R)) univ_mem
    (.of_forall fun x => (by fun_prop : Continuous _).aestronglyMeasurable) (integrable_kernel_smul hs x continuous_id hR)
    (by fun_prop : Continuous _).aestronglyMeasurable (hR.mono fun y hy x _ => ?_) (integrable_const _) (.of_forall fun y x _ => ?_)
  · refine key.congr_fderiv ?_
    rw [integral_smul, neg_smul, ← smul_neg]
    congr 1
    have h1 : ∫ y, gaussianDensity s (x - y) • InnerProductSpace.rankOne ℝ y (x - y) ∂μ =
        InnerProductSpace.rankOne ℝ (firstMoment μ s x) x - secondMoment μ s x := by
      have i1 : Integrable (fun y => gaussianDensity s (x - y) • y) μ := integrable_kernel_smul hs x continuous_id hR
      have h2 : InnerProductSpace.rankOne ℝ (firstMoment μ s x) x = ∫ y, gaussianDensity s (x - y) • InnerProductSpace.rankOne ℝ y x ∂μ := by
        have h3 := (((InnerProductSpace.rankOne ℝ : E →L[ℝ] E →L⋆[ℝ] E →L[ℝ] E)).flip x).integral_comp_comm i1
        rw [firstMoment]
        refine Eq.trans h3.symm (integral_congr_ae (.of_forall fun y => ?_))
        simp
      rw [h2, secondMoment, ← integral_sub (integrable_kernel_smul hs x (by fun_prop) (B := R * ‖x‖) (hR.mono fun y hy => ?_))
        (integrable_kernel_smul hs x hcr hB2)]
      · refine integral_congr_ae (.of_forall fun y => ?_)
        simp only [map_sub, smul_sub]
      · rw [InnerProductSpace.norm_rankOne]; gcongr
    rw [h1]; abel
  · rw [norm_smul, norm_smul, InnerProductSpace.norm_rankOne, Real.norm_of_nonneg (gaussianDensity_pos hs _).le, norm_neg,
      Real.norm_of_nonneg (by positivity)]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    calc gaussianDensity s (x - y) * (‖y‖ * ‖x - y‖) = gaussianDensity s (x - y) * ‖x - y‖ * ‖y‖ := by ring
      _ ≤ _ := mul_le_mul (gaussianDensity_mul_norm_le hs (x - y)) hy (norm_nonneg _) (by positivity)
  · have h1 : HasFDerivAt (fun x => gaussianDensity s (x - y)) (-(s ^ 2)⁻¹ • innerSL ℝ (gaussianDensity s (x - y) • (x - y))) x := by
      refine ((hasFDerivAt_gaussianDensity hs (x - y)).comp x ((hasFDerivAt_id x).sub_const y)).congr_fderiv ?_
      ext v; simp
    refine (h1.smul_const y).congr_fderiv ?_
    ext v
    simp only [ContinuousLinearMap.smulRight_apply, _root_.smul_apply, innerSL_apply_apply, inner_smul_left, InnerProductSpace.rankOne_apply,
      smul_smul, smul_eq_mul, conj_trivial, mul_assoc]

/-- **The Hessian of the potential**: the identity minus the covariance of the clean point over `s²`, all over `s²`. -/
theorem hasFDerivAt_levelGradient (hs : 0 < s) (hR : ∀ᵐ y ∂μ, ‖y‖ ≤ R) (x : E) :
    HasFDerivAt (levelGradient μ s) (levelHessian μ s x) x := by
  have hp := noisedDensity_pos (μ := μ) (α := 1) hs x
  have h1 := (hasDerivAt_inv hp.ne').comp_hasFDerivAt x (hasFDerivAt_noisedDensity_one hs hR x)
  have h2 := ((hasFDerivAt_id x).sub (h1.smul (hasFDerivAt_firstMoment hs hR x))).const_smul (s ^ 2)⁻¹
  refine h2.congr_fderiv ?_
  rw [levelHessian]
  congr 2
  ext1 v
  simp only [posteriorCov, levelGradient, Function.comp_apply, _root_.add_apply, _root_.smul_apply, _root_.sub_apply, _root_.neg_apply,
    ContinuousLinearMap.smulRight_apply, InnerProductSpace.rankOne_apply, innerSL_apply_apply, inner_smul_left, inner_sub_left, smul_eq_mul]
  simp only [map_inv₀, conj_trivial]
  match_scalars <;> field_simp <;> ring

theorem norm_levelHessian_le (hs : 0 < s) (hR : ∀ᵐ y ∂μ, ‖y‖ ≤ R) (x : E) :
    ‖levelHessian μ s x‖ ≤ (s ^ 2)⁻¹ * (1 + (s ^ 2)⁻¹ * (2 * R ^ 2)) := by
  have hp := noisedDensity_pos (μ := μ) (α := 1) hs x
  have hB2 : ∀ᵐ y ∂μ, ‖InnerProductSpace.rankOne ℝ y y‖ ≤ R ^ 2 := hR.mono fun y hy => by
    rw [InnerProductSpace.norm_rankOne, sq]
    exact mul_le_mul hy hy (norm_nonneg _) ((norm_nonneg _).trans hy)
  have h1 : ‖(noisedDensity μ 1 s x)⁻¹ • secondMoment μ s x‖ ≤ R ^ 2 := by
    rw [norm_smul, Real.norm_of_nonneg (inv_pos.mpr hp).le, inv_mul_le_iff₀ hp]
    exact norm_kernel_integral_le hs x hB2
  have h2 : ‖(noisedDensity μ 1 s x)⁻¹ • firstMoment μ s x‖ ≤ R := by
    rw [norm_smul, Real.norm_of_nonneg (inv_pos.mpr hp).le, inv_mul_le_iff₀ hp]
    exact norm_kernel_integral_le hs x hR
  have h3 : ‖posteriorCov μ s x‖ ≤ 2 * R ^ 2 := by
    refine (norm_sub_le _ _).trans ?_
    rw [InnerProductSpace.norm_rankOne]
    nlinarith [mul_le_mul h2 h2 (norm_nonneg _) ((norm_nonneg _).trans h2)]
  rw [levelHessian, norm_smul, Real.norm_of_nonneg (by positivity)]
  gcongr
  refine (norm_sub_le _ _).trans (add_le_add ContinuousLinearMap.norm_id_le ?_)
  rw [norm_smul, Real.norm_of_nonneg (by positivity)]
  gcongr

theorem continuous_levelHessian (hs : 0 < s) (hR : ∀ᵐ y ∂μ, ‖y‖ ≤ R) : Continuous (levelHessian μ s) := by
  have hB2 : ∀ᵐ y ∂μ, ‖InnerProductSpace.rankOne ℝ y y‖ ≤ R ^ 2 := hR.mono fun y hy => by
    rw [InnerProductSpace.norm_rankOne, sq]
    exact mul_le_mul hy hy (norm_nonneg _) ((norm_nonneg _).trans hy)
  have h1 : Continuous (secondMoment μ s) := continuous_kernel_integral hs (by fun_prop) hB2
  have h2 : Continuous (firstMoment μ s) := continuous_kernel_integral hs continuous_id hR
  have h3 : Continuous fun x => (noisedDensity μ 1 s x)⁻¹ := (continuous_noisedDensity hs).inv₀ fun x => (noisedDensity_pos hs x).ne'
  unfold levelHessian posteriorCov
  fun_prop

end Lenticulum
