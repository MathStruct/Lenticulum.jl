import Lenticulum.Tweedie
import Mathlib.Analysis.Calculus.MeanValue

/-!
# The stop-gradient field with an expectation

`vault/Relation Learners/Implicit Diffusion Learners.md` §3. `ImplicitDiffusion.lean` has the theorem for finitely many noise nodes. Here the
average over `(t, ε)` is an integral over a measure space `Ω`, with weights `c`.

* `hasGradientAt_meanPotential`: the field is a gradient if on every ball the terms have an integrable bound (`Dominated`). Without a bound of this
  kind the integral need not commute with the gradient.
* `norm_posteriorNoise_le`, `dominated_posteriorNoise`: the bound holds for data in a ball if the weights `c` and `c α / σ` are integrable over the
  levels. `hasGradientAt_meanPotential_posteriorNoise` is the theorem for this case.

The potential is taken relative to its value at `z = 0`. So nothing has to be assumed about the integral of `log p_t` itself.
-/

open MeasureTheory ProbabilityTheory Filter Topology Module
open scoped InnerProductSpace

namespace Lenticulum

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E]

section General

variable {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω) (c α σ : Ω → ℝ) (e : Ω → E)

/-- The field `E[c (ε_θ(α z + σ ε) - ε)]`. -/
noncomputable def meanField (eps : Ω → E → E) (z : E) : E := ∫ ω, c ω • (eps ω (α ω • z + σ ω • e ω) - e ω) ∂ν

/-- Its potential, `-E[c (σ/α) (log p(α z + σ ε) - log p(σ ε))]` and a linear term. -/
noncomputable def meanPotential (logp : Ω → E → ℝ) (z : E) : ℝ :=
  -∫ ω, c ω * (σ ω / α ω) * (logp ω (α ω • z + σ ω • e ω) - logp ω (σ ω • e ω)) ∂ν - ⟪∫ ω, c ω • e ω ∂ν, z⟫_ℝ

/-- On every ball the terms of the field have an integrable bound. -/
def Dominated (eps : Ω → E → E) : Prop :=
  ∀ R : ℝ, ∃ b : Ω → ℝ, Integrable b ν ∧ ∀ᵐ ω ∂ν, ∀ z, ‖z‖ ≤ R → ‖c ω • eps ω (α ω • z + σ ω • e ω)‖ ≤ b ω

variable {ν c α σ e}

omit [MeasurableSpace E] [BorelSpace E] in
/-- **The field with an expectation is conservative.** `eps ω` is the exact predictor of the density with the logarithm `logp ω`, as in Tweedie's
formula. -/
theorem hasGradientAt_meanPotential {logp : Ω → E → ℝ} {eps : Ω → E → E} (hα : ∀ ω, α ω ≠ 0) (hσ : ∀ ω, σ ω ≠ 0)
    (hs : ∀ ω x, HasGradientAt (logp ω) (-(σ ω)⁻¹ • eps ω x) x) (hdom : Dominated ν c α σ e eps) (he : Integrable (fun ω => c ω • e ω) ν)
    (hm : ∀ z, AEStronglyMeasurable (fun ω => c ω * (σ ω / α ω) * (logp ω (α ω • z + σ ω • e ω) - logp ω (σ ω • e ω))) ν)
    (hm' : ∀ z, AEStronglyMeasurable (fun ω => c ω • eps ω (α ω • z + σ ω • e ω)) ν) (z : E) :
    HasGradientAt (meanPotential ν c α σ e logp) (meanField ν c α σ e eps z) z := by
  obtain ⟨b, hb, hbz⟩ := hdom (‖z‖ + 1)
  set P : E → Ω → ℝ := fun z ω => c ω * (σ ω / α ω) * (logp ω (α ω • z + σ ω • e ω) - logp ω (σ ω • e ω)) with hP
  have hd : ∀ ω y, HasFDerivAt (fun y => P y ω) (-innerSL ℝ (c ω • eps ω (α ω • y + σ ω • e ω))) y := fun ω y => by
    have h1 : HasFDerivAt (fun y : E => α ω • y + σ ω • e ω) (α ω • ContinuousLinearMap.id ℝ E) y :=
      ((hasFDerivAt_id y).const_smul (α ω)).add_const _
    refine ((((hs ω _).hasFDerivAt.comp y h1).sub_const _).const_mul (c ω * (σ ω / α ω))).congr_fderiv ?_
    ext v
    have h2 := hα ω
    have h3 := hσ ω
    simp
    field_simp
  have hball : ∀ y ∈ Metric.ball z 1, ‖y‖ ≤ ‖z‖ + 1 := fun y hy => by
    have h1 : ‖y - z‖ < 1 := by rwa [← dist_eq_norm]
    linarith [norm_le_norm_add_norm_sub' y z]
  have hint : Integrable (P z) ν := by
    refine (hb.mul_const ‖z‖).mono' (hm z) (hbz.mono fun ω h => ?_)
    have h1 := (convex_closedBall (0 : E) (‖z‖ + 1)).norm_image_sub_le_of_norm_hasFDerivWithin_le (C := b ω)
      (fun y _ => (hd ω y).hasFDerivWithinAt) (fun y hy => by
        rw [norm_neg, innerSL_apply_norm]; exact h y (by simpa using hy)) (x := 0) (y := z) (by simp; positivity) (by simp)
    simpa [hP] using h1
  have h1 := hasFDerivAt_integral_of_dominated_of_fderiv_le (μ := ν) (F := P) (F' := fun y ω => -innerSL ℝ (c ω • eps ω (α ω • y + σ ω • e ω)))
    (x₀ := z) (bound := b) (Metric.ball_mem_nhds z one_pos) (.of_forall hm) hint ((innerSL ℝ).continuous.comp_aestronglyMeasurable (hm' z)).neg
    (hbz.mono fun ω h y hy => by rw [norm_neg, innerSL_apply_norm]; exact h y (hball y hy)) hb (.of_forall fun ω y _ => hd ω y)
  have hi : Integrable (fun ω => c ω • eps ω (α ω • z + σ ω • e ω)) ν := hb.mono' (hm' z) (hbz.mono fun ω h => h z (by linarith))
  rw [hasGradientAt_iff_hasFDerivAt]
  refine (h1.neg.sub (innerSL ℝ (∫ ω, c ω • e ω ∂ν)).hasFDerivAt).congr_fderiv ?_
  rw [integral_neg, ContinuousLinearMap.integral_comp_comm _ hi, neg_neg, ← map_sub, ← integral_sub hi he]
  simp only [meanField, smul_sub]
  rfl

end General

/-! ### Data in a ball -/

section Bounded

variable {μ : Measure E} [IsProbabilityMeasure μ] {B : ℝ}

/-- **The exact predictor grows linearly** if the data lie in a ball of radius `B`. -/
theorem norm_posteriorNoise_le (hB : ∀ᵐ y ∂μ, ‖y‖ ≤ B) {α σ : ℝ} (hσ : 0 < σ) (x : E) :
    ‖posteriorNoise μ α σ x‖ ≤ (‖x‖ + |α| * B) / σ := by
  have hp := noisedDensity_pos (μ := μ) (α := α) hσ x
  have h1 : ‖∫ y, gaussianDensity σ (x - α • y) • (σ⁻¹ • (x - α • y)) ∂μ‖ ≤ ∫ y, gaussianDensity σ (x - α • y) * ((‖x‖ + |α| * B) / σ) ∂μ := by
    refine norm_integral_le_of_norm_le ((integrable_gaussianDensity_sub hσ x).mul_const _) (hB.mono fun y hy => ?_)
    rw [norm_smul, Real.norm_of_nonneg (gaussianDensity_pos hσ _).le, norm_smul, Real.norm_of_nonneg (inv_pos.mpr hσ).le, div_eq_inv_mul]
    refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left ((norm_sub_le _ _).trans ?_) (inv_pos.mpr hσ).le) (gaussianDensity_pos hσ _).le
    rw [norm_smul, Real.norm_eq_abs]
    gcongr
  rw [integral_mul_const] at h1
  rw [posteriorNoise, norm_smul, Real.norm_of_nonneg (inv_pos.mpr hp).le, inv_mul_le_iff₀ hp]
  exact h1

variable {T : Type*} [MeasurableSpace T] {τ : Measure T} [SFinite τ] {c α σ : T → ℝ}

theorem stronglyMeasurable_noisedDensity (hα : Measurable α) (hσ : Measurable σ) {X : T × E → E} (hX : Measurable X) :
    StronglyMeasurable fun q : T × E => noisedDensity μ (α q.1) (σ q.1) (X q) := by
  unfold noisedDensity
  refine StronglyMeasurable.integral_prod_right (f := fun q y => gaussianDensity (σ q.1) (X q - α q.1 • y)) ?_
  unfold gaussianDensity Function.uncurry
  exact Measurable.stronglyMeasurable (by fun_prop)

theorem stronglyMeasurable_posteriorNoise (hα : Measurable α) (hσ : Measurable σ) {X : T × E → E} (hX : Measurable X) :
    StronglyMeasurable fun q : T × E => posteriorNoise μ (α q.1) (σ q.1) (X q) := by
  unfold posteriorNoise
  refine (stronglyMeasurable_noisedDensity hα hσ hX).measurable.inv.stronglyMeasurable.smul ?_
  refine StronglyMeasurable.integral_prod_right
    (f := fun q y => gaussianDensity (σ q.1) (X q - α q.1 • y) • ((σ q.1)⁻¹ • (X q - α q.1 • y))) ?_
  unfold gaussianDensity Function.uncurry
  exact Measurable.stronglyMeasurable (by fun_prop)

theorem integrable_norm_stdGaussian : Integrable (fun ε : E => ‖ε‖) (stdGaussian E) :=
  ((IsGaussian.memLp_id (stdGaussian E) 1 (by simp)).integrable le_rfl).norm

omit [SFinite τ] in
/-- The terms are dominated if the weights `c` and `c α / σ` are integrable over the levels. -/
theorem dominated_posteriorNoise (hB : ∀ᵐ y ∂μ, ‖y‖ ≤ B) (hσ : ∀ t, 0 < σ t) (hc : Integrable c τ) (hc' : Integrable (fun t => c t * (α t / σ t)) τ) :
    Dominated (τ.prod (stdGaussian E)) (fun q => c q.1) (fun q => α q.1) (fun q => σ q.1) (fun q => q.2)
      (fun q => posteriorNoise μ (α q.1) (σ q.1)) := by
  intro R
  refine ⟨fun q => ‖c q.1 * (α q.1 / σ q.1)‖ * (R + B) + ‖c q.1‖ * ‖q.2‖, ?_, .of_forall fun q z hz => ?_⟩
  · refine Integrable.add ?_ (hc.norm.mul_prod integrable_norm_stdGaussian)
    exact ((hc'.norm.mul_const (R + B)).mul_prod (integrable_const (μ := stdGaussian E) (1 : ℝ))).congr (.of_forall fun q => mul_one _)
  · have h0 := hσ q.1
    rw [norm_smul]
    have h1 := norm_posteriorNoise_le (α := α q.1) hB h0 (α q.1 • z + σ q.1 • q.2)
    have h2 : ‖α q.1 • z + σ q.1 • q.2‖ ≤ |α q.1| * R + σ q.1 * ‖q.2‖ := by
      refine (norm_add_le _ _).trans ?_
      rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_of_nonneg h0.le]
      gcongr
    calc _ ≤ ‖c q.1‖ * ((|α q.1| * R + σ q.1 * ‖q.2‖ + |α q.1| * B) / σ q.1) := by
          refine mul_le_mul_of_nonneg_left (h1.trans ?_) (norm_nonneg _)
          gcongr
      _ = ‖c q.1 * (α q.1 / σ q.1)‖ * (R + B) + ‖c q.1‖ * ‖q.2‖ := by
          rw [norm_mul (c q.1), norm_div, Real.norm_eq_abs (α q.1), Real.norm_of_nonneg h0.le]
          field_simp
          ring

omit [SFinite τ] in
/-- **The theorem for data in a ball**: the field with the exact predictor, averaged over the levels `t` and Gaussian noise `ε`, is a
gradient. -/
theorem hasGradientAt_meanPotential_posteriorNoise (hB : ∀ᵐ y ∂μ, ‖y‖ ≤ B) (hα : ∀ t, α t ≠ 0) (hσ : ∀ t, 0 < σ t) (hcm : Measurable c)
    (hαm : Measurable α) (hσm : Measurable σ) (hc : Integrable c τ) (hc' : Integrable (fun t => c t * (α t / σ t)) τ) (z : E) :
    HasGradientAt
      (meanPotential (τ.prod (stdGaussian E)) (fun q => c q.1) (fun q => α q.1) (fun q => σ q.1) (fun q => q.2)
        fun q x => Real.log (noisedDensity μ (α q.1) (σ q.1) x))
      (meanField (τ.prod (stdGaussian E)) (fun q => c q.1) (fun q => α q.1) (fun q => σ q.1) (fun q => q.2)
        (fun q => posteriorNoise μ (α q.1) (σ q.1)) z) z := by
  refine hasGradientAt_meanPotential (ν := τ.prod (stdGaussian E)) (c := fun q => c q.1) (α := fun q => α q.1) (σ := fun q => σ q.1)
    (e := fun q => q.2) (logp := fun q x => Real.log (noisedDensity μ (α q.1) (σ q.1) x)) (eps := fun q => posteriorNoise μ (α q.1) (σ q.1))
    (fun q => hα q.1) (fun q => (hσ q.1).ne') (fun q x => hasGradientAt_log_noisedDensity (hσ q.1) x)
    (dominated_posteriorNoise hB hσ hc hc') ?_ (fun z => ?_) (fun z => ?_) z
  · have h := hc.smul_prod ((IsGaussian.memLp_id (stdGaussian E) 1 (by simp)).integrable le_rfl)
    exact h
  · have h1 := (stronglyMeasurable_noisedDensity (μ := μ) hαm hσm (X := fun q => α q.1 • z + σ q.1 • q.2) (by fun_prop)).measurable.log
    have h2 := (stronglyMeasurable_noisedDensity (μ := μ) hαm hσm (X := fun q => σ q.1 • q.2) (by fun_prop)).measurable.log
    have h3 : Measurable fun q : T × E => c q.1 * (σ q.1 / α q.1) := by fun_prop
    exact (h3.mul (h1.sub h2)).aestronglyMeasurable
  · have h1 := (stronglyMeasurable_posteriorNoise (μ := μ) hαm hσm (X := fun q => α q.1 • z + σ q.1 • q.2) (by fun_prop)).measurable
    have h3 : Measurable fun q : T × E => c q.1 := by fun_prop
    exact (h3.smul h1).aestronglyMeasurable

end Bounded

end Lenticulum
