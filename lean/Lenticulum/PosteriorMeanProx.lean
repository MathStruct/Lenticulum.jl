import Lenticulum.Tweedie

/-!
# The posterior mean is a proximal operator, in general not that of the negative log-prior

`vault/Relation Learners/ProxDM and Proximal Alternatives.md` §2. A noised point is `x = α y + σ ε`, and the
denoiser that minimises the squared loss answers with the posterior mean of the signal `α y`.

* `posteriorSignal_eq`: this mean is `x - σ E[ε | x]`.
* `signalPenalty`: the penalty `φ(u) = sup_x (-σ² log p_t(x) - ½‖x - u‖²)`, which may be `∞`.
* `isProx_posteriorSignal`: the posterior mean is the only minimiser of `½‖x - u‖² + φ(u)`, for every data law
  (Gribonval 2011).
* `uniform_mode`, `uniform_mean_lt`: for data uniform on `[-1, 1]` the posterior mode, the proximal operator of the
  negative log-prior, is the end point `1` at every `x ≥ 1`. The posterior mean is always inside. So here `φ` is
  not the negative log-prior, up to a factor or a constant. For a Gaussian prior it is `σ²` times
  the negative log-density of the signal `α y`, up to a constant.
-/

open MeasureTheory ProbabilityTheory Module
open scoped InnerProductSpace ENNReal

namespace Lenticulum

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E]

/-- The posterior mean of the signal, `E[α y | α y + σ ε = x]`: `y` has the weight `N(x; α y, σ²) / p_t(x)`. -/
noncomputable def posteriorSignal (μ : Measure E) (α σ : ℝ) (x : E) : E :=
  (noisedDensity μ α σ x)⁻¹ • ∫ y, gaussianDensity σ (x - α • y) • (α • y) ∂μ

/-- The penalty `φ(u) = sup_x (-σ² log p_t(x) - ½‖x - u‖²)`. -/
noncomputable def signalPenalty (μ : Measure E) (α σ : ℝ) (u : E) : EReal :=
  ⨆ x, ((-(σ ^ 2 * Real.log (noisedDensity μ α σ x)) - ‖x - u‖ ^ 2 / 2 : ℝ) : EReal)

variable {μ : Measure E} [IsProbabilityMeasure μ] {α σ : ℝ}

theorem integrable_gaussianDensity_smul_signal (hσ : 0 < σ) (x : E) :
    Integrable (fun y => gaussianDensity σ (x - α • y) • (α • y)) μ := by
  refine (((integrable_gaussianDensity_sub (α := α) hσ x).smul_const x).sub
    (integrable_gaussianDensity_smul_sub (α := α) hσ x)).congr (.of_forall fun y => ?_)
  simp only [Pi.sub_apply, ← smul_sub, sub_sub_cancel]

/-- The mean of the signal and that of the noise add up to the point. -/
theorem posteriorSignal_eq (hσ : 0 < σ) (x : E) :
    posteriorSignal μ α σ x = x - σ • posteriorNoise μ α σ x := by
  have hp := (noisedDensity_pos (μ := μ) (α := α) hσ x).ne'
  have h1 : ∫ y, gaussianDensity σ (x - α • y) • (α • y) ∂μ = noisedDensity μ α σ x • x -
      ∫ y, gaussianDensity σ (x - α • y) • (x - α • y) ∂μ := by
    rw [noisedDensity, ← integral_smul_const, ← integral_sub
      ((integrable_gaussianDensity_sub hσ x).smul_const x) (integrable_gaussianDensity_smul_sub hσ x)]
    exact integral_congr_ae (.of_forall fun y => by simp only [← smul_sub, sub_sub_cancel])
  have h2 : ∫ y, gaussianDensity σ (x - α • y) • (σ⁻¹ • (x - α • y)) ∂μ =
      σ⁻¹ • ∫ y, gaussianDensity σ (x - α • y) • (x - α • y) ∂μ := by
    rw [← integral_smul]; exact integral_congr_ae (.of_forall fun y => smul_comm _ _ _)
  rw [posteriorSignal, posteriorNoise, h1, h2, smul_sub, inv_smul_smul₀ hp, smul_comm σ, smul_inv_smul₀ hσ.ne']

/-- Jensen's inequality for the posterior: `σ² log p_t + ½‖· - m‖²` is smallest at `x`, for the posterior mean `m`
at `x`. -/
theorem log_noisedDensity_add_le (hσ : 0 < σ) (x x' : E) :
    σ ^ 2 * Real.log (noisedDensity μ α σ x) + ‖x - posteriorSignal μ α σ x‖ ^ 2 / 2 ≤
      σ ^ 2 * Real.log (noisedDensity μ α σ x') + ‖x' - posteriorSignal μ α σ x‖ ^ 2 / 2 := by
  set m := posteriorSignal μ α σ x with hm
  have hp := noisedDensity_pos (μ := μ) (α := α) hσ x
  have hp' := noisedDensity_pos (μ := μ) (α := α) hσ x'
  set c := -(‖x' - m‖ ^ 2 - ‖x - m‖ ^ 2) / (2 * σ ^ 2) with hc
  have hw : ∀ y, gaussianDensity σ (x' - α • y) = Real.exp c *
      (gaussianDensity σ (x - α • y) * Real.exp ((σ ^ 2)⁻¹ * ⟪x' - x, α • y - m⟫_ℝ)) := fun y => by
    have e : ‖x' - α • y‖ ^ 2 - ‖x - α • y‖ ^ 2 =
        ‖x' - m‖ ^ 2 - ‖x - m‖ ^ 2 - 2 * ⟪x' - x, α • y - m⟫_ℝ := by
      simp only [norm_sub_sq_real, inner_sub_left, inner_sub_right]; ring
    rw [gaussianDensity, gaussianDensity, mul_assoc, ← Real.exp_add, mul_left_comm, ← Real.exp_add]
    congr 2
    have : ‖x' - α • y‖ ^ 2 = ‖x - α • y‖ ^ 2 + (‖x' - m‖ ^ 2 - ‖x - m‖ ^ 2 - 2 * ⟪x' - x, α • y - m⟫_ℝ) := by
      linarith
    rw [this, hc]; field_simp; ring
  have hi : Integrable (fun y => gaussianDensity σ (x - α • y) • (α • y - m)) μ := by
    simp only [smul_sub]
    exact (integrable_gaussianDensity_smul_signal hσ x).sub ((integrable_gaussianDensity_sub hσ x).smul_const m)
  have h0 : ∫ y, gaussianDensity σ (x - α • y) • (α • y - m) ∂μ = 0 := by
    simp only [smul_sub]
    rw [integral_sub (integrable_gaussianDensity_smul_signal hσ x)
      ((integrable_gaussianDensity_sub hσ x).smul_const m), integral_smul_const]
    change _ - noisedDensity μ α σ x • m = 0
    rw [hm, posteriorSignal, smul_inv_smul₀ hp.ne', sub_self]
  have hii : Integrable (fun y => (σ ^ 2)⁻¹ * ⟪x' - x, gaussianDensity σ (x - α • y) • (α • y - m)⟫_ℝ) μ :=
    (hi.const_inner (x' - x)).const_mul _
  have h1 : Real.exp c * noisedDensity μ α σ x ≤ noisedDensity μ α σ x' := by
    have e1 : ∫ y, Real.exp c * (gaussianDensity σ (x - α • y) +
        (σ ^ 2)⁻¹ * ⟪x' - x, gaussianDensity σ (x - α • y) • (α • y - m)⟫_ℝ) ∂μ =
        Real.exp c * noisedDensity μ α σ x := by
      rw [integral_const_mul, integral_add (integrable_gaussianDensity_sub hσ x) hii, integral_const_mul,
        integral_inner hi, h0, inner_zero_right, mul_zero, add_zero]
      rfl
    rw [← e1]
    refine integral_mono (((integrable_gaussianDensity_sub hσ x).add hii).const_mul _)
      (integrable_gaussianDensity_sub hσ x') fun y => ?_
    simp only [hw y, real_inner_smul_right]
    have h2 := Real.add_one_le_exp ((σ ^ 2)⁻¹ * ⟪x' - x, α • y - m⟫_ℝ)
    have h3 := mul_le_mul_of_nonneg_left h2 (gaussianDensity_pos hσ (x - α • y)).le
    refine mul_le_mul_of_nonneg_left (le_trans (le_of_eq ?_) h3) (Real.exp_pos c).le
    ring
  have h2 := Real.log_le_log (by positivity) h1
  rw [Real.log_mul (Real.exp_pos c).ne' hp.ne', Real.log_exp] at h2
  have h3 := mul_le_mul_of_nonneg_left h2 (sq_nonneg σ)
  have h4 : σ ^ 2 * c = -(‖x' - m‖ ^ 2 - ‖x - m‖ ^ 2) / 2 := by rw [hc]; field_simp
  rw [mul_add, h4] at h3
  linarith

/-- The penalty at a posterior mean, in closed form. -/
theorem signalPenalty_posteriorSignal (hσ : 0 < σ) (x : E) : signalPenalty μ α σ (posteriorSignal μ α σ x) =
    ((-(σ ^ 2 * Real.log (noisedDensity μ α σ x)) - ‖x - posteriorSignal μ α σ x‖ ^ 2 / 2 : ℝ) : EReal) := by
  refine le_antisymm (iSup_le fun x' => EReal.coe_le_coe_iff.2 ?_) (le_iSup_of_le x le_rfl)
  have := log_noisedDensity_add_le (μ := μ) (α := α) hσ x x'
  linarith

/-- **The posterior mean is the proximal operator of `signalPenalty`**: the only minimiser of `½‖x - u‖² + φ(u)`. No
assumption on the data law. -/
theorem isProx_posteriorSignal (hσ : 0 < σ) (x : E) {u : E} (hu : u ≠ posteriorSignal μ α σ x) :
    ((‖x - posteriorSignal μ α σ x‖ ^ 2 / 2 : ℝ) : EReal) + signalPenalty μ α σ (posteriorSignal μ α σ x) <
      ((‖x - u‖ ^ 2 / 2 : ℝ) : EReal) + signalPenalty μ α σ u := by
  rw [signalPenalty_posteriorSignal hσ, ← EReal.coe_add]
  -- the point `x` alone gives `≤`; if no other point gave more, the gradient at `x` would vanish
  obtain ⟨x', hx'⟩ : ∃ x', σ ^ 2 * Real.log (noisedDensity μ α σ x') + ‖x' - u‖ ^ 2 / 2 <
      σ ^ 2 * Real.log (noisedDensity μ α σ x) + ‖x - u‖ ^ 2 / 2 := by
    by_contra! hmin
    have hd : HasFDerivAt (fun x => σ ^ 2 * Real.log (noisedDensity μ α σ x) + ‖x - u‖ ^ 2 / 2)
        (innerSL ℝ (x - u - σ • posteriorNoise μ α σ x)) x := by
      have h1 := (hasGradientAt_log_noisedDensity (μ := μ) (α := α) hσ x).hasFDerivAt.const_mul (σ ^ 2)
      have h2 := (((hasFDerivAt_id x).sub_const u).norm_sq).mul_const (2⁻¹ : ℝ)
      simp only [← div_eq_mul_inv] at h2
      refine (h1.add h2).congr_fderiv ?_
      ext v
      simp
      field_simp
      ring
    have h0 := IsLocalMin.hasFDerivAt_eq_zero (Filter.Eventually.of_forall hmin) hd
    have h1 := congrArg (fun L : E →L[ℝ] ℝ => L (x - u - σ • posteriorNoise μ α σ x)) h0
    replace h1 : x - u - σ • posteriorNoise μ α σ x = 0 := inner_self_eq_zero (𝕜 := ℝ).1 h1
    refine hu ?_
    rw [posteriorSignal_eq hσ]
    have h2 : x - σ • posteriorNoise μ α σ x - u = 0 := by rw [← h1]; abel
    exact (sub_eq_zero.1 h2).symm
  refine lt_of_lt_of_le ?_ (add_le_add_right (le_iSup_of_le x' le_rfl :
    ((-(σ ^ 2 * Real.log (noisedDensity μ α σ x')) - ‖x' - u‖ ^ 2 / 2 : ℝ) : EReal) ≤ signalPenalty μ α σ u) _)
  rw [← EReal.coe_add, EReal.coe_lt_coe_iff]
  linarith

/-! ### In general it is not the negative log-prior -/

/-- The uniform law on `[-1, 1]`. -/
noncomputable def uniformLaw : Measure ℝ := (2⁻¹ : ℝ≥0∞) • volume.restrict (Set.Icc (-1) 1)

instance : IsProbabilityMeasure uniformLaw := ⟨by
  simp only [uniformLaw, smul_apply, Measure.restrict_apply_univ, Real.volume_Icc, smul_eq_mul]
  norm_num
  exact ENNReal.inv_mul_cancel two_ne_zero ENNReal.ofNat_ne_top⟩

/-- For the uniform prior the posterior density is proportional to `N(x; u, σ²)` on `[-1, 1]`. At `x ≥ 1` its only
maximum is `1`. -/
theorem uniform_mode {σ : ℝ} (hσ : 0 < σ) {x : ℝ} (hx : 1 ≤ x) {u : ℝ} (hu : u ∈ Set.Icc (-1 : ℝ) 1) (h1 : u ≠ 1) :
    gaussianDensity σ (x - u) < gaussianDensity σ (x - 1) := by
  have h2 : u < 1 := lt_of_le_of_ne hu.2 h1
  rw [gaussianDensity, gaussianDensity]
  refine mul_lt_mul_of_pos_left (Real.exp_lt_exp.2 ?_) (by positivity)
  rw [div_lt_div_iff_of_pos_right (by positivity), Real.norm_eq_abs, Real.norm_eq_abs, sq_abs, sq_abs]
  nlinarith

/-- The posterior mean is less than `1` at every `x`. -/
theorem uniform_mean_lt {σ : ℝ} (hσ : 0 < σ) (x : ℝ) : posteriorSignal uniformLaw 1 σ x < 1 := by
  have hp := noisedDensity_pos (μ := uniformLaw) (α := 1) hσ x
  have hi := integrable_gaussianDensity_sub (μ := uniformLaw) (α := 1) hσ x
  have hj := integrable_gaussianDensity_smul_signal (μ := uniformLaw) (α := 1) hσ x
  have hs : uniformLaw {y | ¬ y < 1} = 0 := by
    simp only [uniformLaw, smul_apply, smul_eq_mul, mul_eq_zero]
    right
    rw [Measure.restrict_apply (by measurability)]
    exact measure_mono_null (t := {1}) (fun y hy => le_antisymm hy.2.2 (not_lt.1 hy.1)) Real.volume_singleton
  have hlt : ∀ᵐ y ∂uniformLaw, y < 1 := hs
  have h1 : 0 < ∫ y, gaussianDensity σ (x - (1 : ℝ) • y) * (1 - y) ∂uniformLaw := by
    have hk : Integrable (fun y => gaussianDensity σ (x - (1 : ℝ) • y) * (1 - y)) uniformLaw :=
      (hi.sub hj).congr (.of_forall fun y => by simp; ring)
    refine (integral_pos_iff_support_of_nonneg_ae (hlt.mono fun y hy =>
      mul_nonneg (gaussianDensity_pos hσ _).le (sub_nonneg.2 hy.le)) hk).2 ?_
    refine pos_iff_ne_zero.2 fun h0 => ?_
    have h2 : ∀ᵐ y ∂uniformLaw, False := by
      filter_upwards [hlt, measure_eq_zero_iff_ae_notMem.1 h0] with y hy hy'
      exact hy' (mul_pos (gaussianDensity_pos hσ _) (sub_pos.2 hy)).ne'
    exact IsProbabilityMeasure.ne_zero uniformLaw (by simpa using h2)
  have h2 : ∫ y, gaussianDensity σ (x - (1 : ℝ) • y) * (1 - y) ∂uniformLaw = noisedDensity uniformLaw 1 σ x -
      ∫ y, gaussianDensity σ (x - (1 : ℝ) • y) • ((1 : ℝ) • y) ∂uniformLaw := by
    rw [noisedDensity, ← integral_sub hi hj]
    exact integral_congr_ae (.of_forall fun y => by simp; ring)
  rw [posteriorSignal, smul_eq_mul, inv_mul_lt_iff₀ hp]
  linarith

end Lenticulum
