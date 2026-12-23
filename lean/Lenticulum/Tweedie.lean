import Lenticulum.ImplicitDiffusion

/-!
# Tweedie's formula and the optimal noise predictor

Vault note: `Implicit Diffusion Learners`, §3, the first step of the proof of the theorem on the
stop-gradient field. Julia: `field_nodes` (`lib/VariationalDiffusion.jl/src/implicit.jl`), and the
closed-form predictor of `analytic.jl`.

The data law `μ` is any probability measure on a finite-dimensional inner product space: no density and
no moment is assumed. One noise level is a pair `(α, σ)` with `σ > 0`, and the noised point is
`x = α y + σ ε` with `y ∼ μ` and `ε` standard Gaussian, independent. The two definitions, the density
`noisedDensity` and the predictor `posteriorNoise`, are explicit integrals over `μ`, defined at every
`x`. That they mean what their names say is `map_noised` and `posteriorNoise_ae_eq_condExp`.
-/

open MeasureTheory ProbabilityTheory Module
open scoped InnerProductSpace ENNReal

namespace Lenticulum

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E]

/-- The density of `σ ε` for a standard Gaussian `ε`: `(2πσ²)^(-n/2) exp(-‖u‖² / (2σ²))`. -/
noncomputable def gaussianDensity (σ : ℝ) (u : E) : ℝ :=
  ((√(2 * Real.pi) * σ) ^ finrank ℝ E)⁻¹ * Real.exp (-‖u‖ ^ 2 / (2 * σ ^ 2))

/-- The density `p_t(x) = ∫ N(x; α y, σ²) dμ(y)` of the noised data law. -/
noncomputable def noisedDensity (μ : Measure E) (α σ : ℝ) (x : E) : ℝ :=
  ∫ y, gaussianDensity σ (x - α • y) ∂μ

/-- The posterior mean of the noise, `E[ε | α y + σ ε = x]`, by Bayes' rule: the noise that takes `y` to
`x` is `(x - α y) / σ`, and `y` has the posterior weight `N(x; α y, σ²) / p_t(x)`. -/
noncomputable def posteriorNoise (μ : Measure E) (α σ : ℝ) (x : E) : E :=
  (noisedDensity μ α σ x)⁻¹ • ∫ y, gaussianDensity σ (x - α • y) • (σ⁻¹ • (x - α • y)) ∂μ

/-- The noised point `α y + σ ε` of a pair `(y, ε)`. -/
def noised (α σ : ℝ) (p : E × E) : E := α • p.1 + σ • p.2

/-- The denoising loss `E ‖f(α y + σ ε) - ε‖²` of a predictor `f` at one noise level; `∞` if it
diverges. -/
noncomputable def noiseLoss (μ : Measure E) (α σ : ℝ) (f : E → E) : ℝ≥0∞ :=
  ∫⁻ p, ‖f (noised α σ p) - p.2‖ₑ ^ 2 ∂(μ.prod (stdGaussian E))

/-- `f` is an optimal noise predictor at one noise level: measurable, and no measurable predictor has a
smaller loss. Training averages the loss over levels; here every level is optimal by itself. -/
def IsOptimalPredictor (μ : Measure E) (α σ : ℝ) (f : E → E) : Prop :=
  Measurable f ∧ ∀ f', Measurable f' → noiseLoss μ α σ f ≤ noiseLoss μ α σ f'

/-! ### The Gaussian density -/

section Density

variable {σ : ℝ}

omit [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] in
theorem gaussianDensity_pos (hσ : 0 < σ) (u : E) : 0 < gaussianDensity σ u := by
  unfold gaussianDensity; positivity

omit [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] in
@[fun_prop]
theorem continuous_gaussianDensity : Continuous (gaussianDensity σ : E → ℝ) := by
  unfold gaussianDensity; fun_prop

omit [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] in
theorem gaussianDensity_le (hσ : 0 < σ) (u : E) :
    gaussianDensity σ u ≤ ((√(2 * Real.pi) * σ) ^ finrank ℝ E)⁻¹ := by
  unfold gaussianDensity
  refine mul_le_of_le_one_right (by positivity) (Real.exp_le_one_iff.2 ?_)
  rw [neg_div]; exact neg_nonpos.2 (by positivity)

omit [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] in
theorem gaussianDensity_mul_norm_le (hσ : 0 < σ) (u : E) :
    gaussianDensity σ u * ‖u‖ ≤ ((√(2 * Real.pi) * σ) ^ finrank ℝ E)⁻¹ * σ := by
  unfold gaussianDensity
  rw [mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  rw [neg_div, Real.exp_neg, inv_mul_le_iff₀ (Real.exp_pos _)]
  have h := Real.add_one_le_exp (‖u‖ ^ 2 / (2 * σ ^ 2))
  refine le_trans ?_ (mul_le_mul_of_nonneg_right h hσ.le)
  have : (‖u‖ ^ 2 / (2 * σ ^ 2) + 1) * σ - ‖u‖ = ((‖u‖ - σ) ^ 2 + σ ^ 2) / (2 * σ) := by
    field_simp; ring
  have h2 : 0 ≤ ((‖u‖ - σ) ^ 2 + σ ^ 2) / (2 * σ) := by positivity
  linarith

omit [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] in
theorem hasFDerivAt_gaussianDensity (hσ : 0 < σ) (u : E) :
    HasFDerivAt (gaussianDensity σ) (-(σ ^ 2)⁻¹ • innerSL ℝ (gaussianDensity σ u • u)) u := by
  have h1 : HasFDerivAt (fun u : E => ‖u‖ ^ 2) (2 • innerSL ℝ u) u := (hasStrictFDerivAt_norm_sq u).hasFDerivAt
  have h2 : HasFDerivAt (fun u : E => -‖u‖ ^ 2 / (2 * σ ^ 2)) ((-(2 * σ ^ 2)⁻¹) • (2 • innerSL ℝ u)) u := by
    refine (h1.const_mul (-(2 * σ ^ 2)⁻¹)).congr_of_eventuallyEq (.of_forall fun v => ?_)
    simp only []; ring
  refine (h2.exp.const_mul _).congr_fderiv ?_
  ext v
  simp [gaussianDensity]
  field_simp

/-- The standard Gaussian of Mathlib has the density `gaussianDensity 1`. -/
theorem stdGaussian_eq_withDensity :
    stdGaussian E = volume.withDensity fun u => ENNReal.ofReal (gaussianDensity 1 u) := by
  have hint : Integrable (gaussianDensity 1 : E → ℝ) := by
    have h : Integrable (fun u : E => Real.exp (-(1 / 2) * ‖u‖ ^ 2)) := by
      by_contra h
      have h0 := integral_undef h
      rw [GaussianFourier.integral_rexp_neg_mul_sq_norm (by norm_num)] at h0
      exact absurd h0 (by positivity)
    refine (h.const_mul ((√(2 * Real.pi) * 1) ^ finrank ℝ E)⁻¹).congr (.of_forall fun u => ?_)
    simp only [gaussianDensity]; congr 2; ring
  have : IsFiniteMeasure (volume.withDensity fun u : E => ENNReal.ofReal (gaussianDensity 1 u)) :=
    isFiniteMeasure_withDensity_ofReal hint.2
  refine Measure.ext_of_charFun (funext fun t => ?_)
  rw [charFun_stdGaussian, charFun_apply,
    integral_withDensity_eq_integral_toReal_smul (by fun_prop) (.of_forall fun _ => ENNReal.ofReal_lt_top)]
  have h := GaussianFourier.integral_cexp_neg_mul_sq_norm_add (V := E) (b := 1 / 2) (by norm_num) Complex.I t
  have hc : ((Real.pi : ℂ) / (1 / 2)) ^ (finrank ℝ E / 2 : ℂ) = ((√(2 * Real.pi) ^ finrank ℝ E : ℝ) : ℂ) := by
    rw [show (Real.pi : ℂ) / (1 / 2) = ((2 * Real.pi : ℝ) : ℂ) by push_cast; ring,
      show (finrank ℝ E / 2 : ℂ) = ((finrank ℝ E / 2 : ℝ) : ℂ) by push_cast; ring,
      ← Complex.ofReal_cpow (by positivity), Real.sqrt_eq_rpow, ← Real.rpow_mul_natCast (by positivity)]
    congr 2; ring
  rw [hc] at h
  calc _ = ((√(2 * Real.pi) ^ finrank ℝ E : ℝ) : ℂ)⁻¹ *
        (((√(2 * Real.pi) ^ finrank ℝ E : ℝ) : ℂ) * Complex.exp (Complex.I ^ 2 * ‖t‖ ^ 2 / (4 * (1 / 2)))) := by
        rw [inv_mul_cancel_left₀ (by exact_mod_cast (by positivity : √(2 * Real.pi) ^ finrank ℝ E ≠ 0))]
        congr 1; rw [Complex.I_sq]; ring
    _ = _ := by
        rw [← h, ← integral_const_mul]
        refine integral_congr_ae (.of_forall fun u => ?_)
        simp only [ENNReal.toReal_ofReal (gaussianDensity_pos one_pos u).le]
        simp only [gaussianDensity, Complex.real_smul, Complex.ofReal_mul, Complex.ofReal_inv,
          Complex.ofReal_exp, mul_one]
        rw [mul_assoc, ← Complex.exp_add]
        congr 2
        push_cast
        rw [real_inner_comm]; ring

end Density

/-! ### The law of the noised point -/

section Law

variable {μ : Measure E} [IsProbabilityMeasure μ] {α σ : ℝ}

omit [FiniteDimensional ℝ E] in
@[fun_prop]
theorem measurable_noised [SecondCountableTopology E] : Measurable (noised α σ : E × E → E) := by
  unfold noised; fun_prop

omit [IsProbabilityMeasure μ] in
/-- The joint law of the data point and the noised point. -/
theorem map_prodMk_noised (hσ : 0 < σ) :
    (μ.prod (stdGaussian E)).map (fun p => (p.1, noised α σ p)) =
      (μ.prod volume).withDensity fun q => ENNReal.ofReal (gaussianDensity σ (q.2 - α • q.1)) := by
  refine Measure.ext_of_lintegral _ fun φ hφ => ?_
  rw [lintegral_map hφ (by fun_prop), lintegral_prod _ (by unfold noised; fun_prop),
    lintegral_withDensity_eq_lintegral_mul _ (by fun_prop) hφ, lintegral_prod _ (by fun_prop)]
  refine lintegral_congr fun y => ?_
  rw [stdGaussian_eq_withDensity, lintegral_withDensity_eq_lintegral_mul _ (by fun_prop) (by unfold noised; fun_prop)]
  simp only [Pi.mul_apply, noised]
  rw [← lintegral_add_right_eq_self (μ := volume)
    (fun x => ENNReal.ofReal (gaussianDensity σ (x - α • y)) * φ (y, x)) (α • y)]
  have hm : Measurable fun u : E => ENNReal.ofReal (gaussianDensity σ (u + α • y - α • y)) * φ (y, u + α • y) := by
    fun_prop
  have h := lintegral_map (μ := volume) hm (measurable_const_smul σ)
  rw [Measure.map_addHaar_smul volume hσ.ne', lintegral_smul_measure] at h
  have hc : ENNReal.ofReal (σ ^ finrank ℝ E) * ENNReal.ofReal |(σ ^ finrank ℝ E)⁻¹| = 1 := by
    rw [abs_of_pos (by positivity), ← ENNReal.ofReal_mul (by positivity), mul_inv_cancel₀ (by positivity),
      ENNReal.ofReal_one]
  symm
  rw [← one_mul (∫⁻ u, _ ∂volume), ← hc, mul_assoc, ← smul_eq_mul (ENNReal.ofReal |_|), h,
    ← lintegral_const_mul _ (by fun_prop)]
  refine lintegral_congr fun u => ?_
  rw [← mul_assoc, ← ENNReal.ofReal_mul (by positivity), add_comm (α • y)]
  congr 2
  simp only [gaussianDensity, add_sub_cancel_right, norm_smul, Real.norm_eq_abs, abs_of_pos hσ]
  rw [← mul_assoc]
  congr 1
  · rw [mul_one, mul_pow]; field_simp
  · congr 1; field_simp

theorem integrable_gaussianDensity_sub (hσ : 0 < σ) (x : E) :
    Integrable (fun y => gaussianDensity σ (x - α • y)) μ :=
  Integrable.of_bound (by fun_prop) _ (.of_forall fun y => by
    rw [Real.norm_of_nonneg (gaussianDensity_pos hσ _).le]; exact gaussianDensity_le hσ _)

theorem integrable_gaussianDensity_smul_sub (hσ : 0 < σ) (x : E) :
    Integrable (fun y => gaussianDensity σ (x - α • y) • (x - α • y)) μ :=
  Integrable.of_bound (by fun_prop) _ (.of_forall fun y => by
    rw [norm_smul, Real.norm_of_nonneg (gaussianDensity_pos hσ _).le]
    exact gaussianDensity_mul_norm_le hσ _)

/-- The noised density is positive everywhere, whatever the support of the data. -/
theorem noisedDensity_pos (hσ : 0 < σ) (x : E) : 0 < noisedDensity μ α σ x := by
  refine (integral_pos_iff_support_of_nonneg (fun y => (gaussianDensity_pos hσ _).le)
    (integrable_gaussianDensity_sub hσ x)).2 ?_
  rw [Set.eq_univ_of_forall (s := Function.support _) fun y => (gaussianDensity_pos hσ _).ne']
  simp

theorem continuous_noisedDensity (hσ : 0 < σ) : Continuous (noisedDensity μ α σ) :=
  continuous_of_dominated (fun _ => by fun_prop)
    (fun x => .of_forall fun y => by
      rw [Real.norm_of_nonneg (gaussianDensity_pos hσ _).le]; exact gaussianDensity_le hσ _)
    (integrable_const _) (.of_forall fun y => by fun_prop)

/-- **`noisedDensity` is the density of the noised point** `α y + σ ε`. -/
theorem map_noised (hσ : 0 < σ) :
    (μ.prod (stdGaussian E)).map (noised α σ) =
      volume.withDensity fun x => ENNReal.ofReal (noisedDensity μ α σ x) := by
  have h : (μ.prod (stdGaussian E)).map (noised α σ) =
      ((μ.prod (stdGaussian E)).map (fun p => (p.1, noised α σ p))).map Prod.snd := by
    rw [Measure.map_map (by fun_prop) (by fun_prop)]; rfl
  rw [h, map_prodMk_noised hσ]
  refine Measure.ext_of_lintegral _ fun φ hφ => ?_
  rw [lintegral_map hφ (by fun_prop), lintegral_withDensity_eq_lintegral_mul _ (by fun_prop) (by fun_prop),
    lintegral_prod_symm' _ (by fun_prop), lintegral_withDensity_eq_lintegral_mul _
      (continuous_noisedDensity hσ).measurable.ennreal_ofReal hφ]
  refine lintegral_congr fun x => ?_
  simp only [Pi.mul_apply]
  rw [lintegral_mul_const _ (by fun_prop), noisedDensity, ofReal_integral_eq_lintegral_ofReal
    (integrable_gaussianDensity_sub hσ x) (.of_forall fun y => (gaussianDensity_pos hσ _).le)]

end Law

/-! ### Tweedie's formula -/

section Tweedie

variable {μ : Measure E} [IsProbabilityMeasure μ] {α σ : ℝ}

theorem continuous_posteriorNoise (hσ : 0 < σ) : Continuous (posteriorNoise μ α σ) := by
  refine ((continuous_noisedDensity hσ).inv₀ fun x => (noisedDensity_pos hσ x).ne').smul ?_
  refine continuous_of_dominated (bound := fun _ => σ⁻¹ * (((√(2 * Real.pi) * σ) ^ finrank ℝ E)⁻¹ * σ))
    (fun _ => by fun_prop) (fun x => .of_forall fun y => ?_) (integrable_const _)
    (.of_forall fun y => by fun_prop)
  rw [smul_comm, norm_smul, norm_smul, Real.norm_of_nonneg (gaussianDensity_pos hσ _).le,
    Real.norm_of_nonneg (inv_pos.2 hσ).le]
  exact mul_le_mul_of_nonneg_left (gaussianDensity_mul_norm_le hσ _) (inv_pos.2 hσ).le

/-- **Tweedie's formula**, at every point: `∇ log p_t(x) = -E[ε | x_t = x] / σ`. -/
theorem hasGradientAt_log_noisedDensity (hσ : 0 < σ) (x : E) :
    HasGradientAt (fun x => Real.log (noisedDensity μ α σ x)) (-σ⁻¹ • posteriorNoise μ α σ x) x := by
  have hd : HasFDerivAt (noisedDensity μ α σ)
      (∫ y, -(σ ^ 2)⁻¹ • innerSL ℝ (gaussianDensity σ (x - α • y) • (x - α • y)) ∂μ) x := by
    refine hasFDerivAt_integral_of_dominated_of_fderiv_le
      (F' := fun x y => -(σ ^ 2)⁻¹ • innerSL ℝ (gaussianDensity σ (x - α • y) • (x - α • y)))
      (bound := fun _ => (σ ^ 2)⁻¹ * (((√(2 * Real.pi) * σ) ^ finrank ℝ E)⁻¹ * σ))
      Filter.univ_mem (.of_forall fun _ => by fun_prop) (integrable_gaussianDensity_sub hσ x)
      (by fun_prop) (.of_forall fun y x _ => ?_) (integrable_const _) (.of_forall fun y x _ => ?_)
    · rw [norm_smul, norm_neg, Real.norm_of_nonneg (by positivity), innerSL_apply_norm, norm_smul,
        Real.norm_of_nonneg (gaussianDensity_pos hσ _).le]
      exact mul_le_mul_of_nonneg_left (gaussianDensity_mul_norm_le hσ _) (by positivity)
    · exact ((hasFDerivAt_gaussianDensity hσ (x - α • y)).comp x
        ((hasFDerivAt_id x).sub_const (α • y))).congr_fderiv (ContinuousLinearMap.comp_id _)
  rw [hasGradientAt_iff_hasFDerivAt]
  refine (hd.log (noisedDensity_pos hσ x).ne').congr_fderiv ?_
  rw [integral_smul, ContinuousLinearMap.integral_comp_comm _ (integrable_gaussianDensity_smul_sub hσ x)]
  have hs : ∫ y, gaussianDensity σ (x - α • y) • (σ⁻¹ • (x - α • y)) ∂μ =
      σ⁻¹ • ∫ y, gaussianDensity σ (x - α • y) • (x - α • y) ∂μ := by
    rw [← integral_smul]; exact integral_congr_ae (.of_forall fun y => smul_comm _ _ _)
  ext v
  simp [posteriorNoise, hs]
  field_simp
  rfl

/-- Tweedie's formula, solved for the predictor: `E[ε | x_t = x] = -σ ∇ log p_t(x)`. -/
theorem posteriorNoise_eq_neg_smul_gradient (hσ : 0 < σ) (x : E) :
    posteriorNoise μ α σ x = -σ • gradient (fun x => Real.log (noisedDensity μ α σ x)) x := by
  rw [(hasGradientAt_log_noisedDensity hσ x).gradient, smul_smul, neg_mul_neg, mul_inv_cancel₀ hσ.ne',
    one_smul]

end Tweedie

/-! ### The predictor is the conditional expectation, and the optimum of the loss -/

section Optimal

omit [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] in
theorem integrable_inner_of_memLp {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {f g : Ω → E}
    (hf : MemLp f 2 P) (hg : MemLp g 2 P) : Integrable (fun ω => ⟪f ω, g ω⟫_ℝ) P := by
  refine (L2.integrable_inner (𝕜 := ℝ) (hf.toLp f) (hg.toLp g)).congr ?_
  filter_upwards [hf.coeFn_toLp, hg.coeFn_toLp] with ω h1 h2
  rw [h1, h2]

omit [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] in
theorem memLp_two_iff_lintegral {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {f : Ω → E}
    (hf : AEStronglyMeasurable f P) : MemLp f 2 P ↔ ∫⁻ ω, ‖f ω‖ₑ ^ 2 ∂P < ∞ := by
  rw [memLp_iff_eLpNorm_of_ne_zero (by norm_num),
    eLpNorm_lt_top_iff_lintegral_rpow_eNorm_lt_top (by norm_num) (by norm_num) hf]
  simp

variable {μ : Measure E} [IsProbabilityMeasure μ] {α σ : ℝ}

theorem integrable_snd_noise : Integrable (fun p : E × E => p.2) (μ.prod (stdGaussian E)) :=
  (IsGaussian.integrable_id (μ := stdGaussian E)).comp_snd μ

theorem memLp_snd_noise : MemLp (fun p : E × E => p.2) 2 (μ.prod (stdGaussian E)) :=
  (IsGaussian.memLp_two_id (μ := stdGaussian E)).comp_snd μ

/-- **`posteriorNoise` is the conditional expectation** of the noise given the noised point. -/
theorem posteriorNoise_ae_eq_condExp (hσ : 0 < σ) :
    (fun p => posteriorNoise μ α σ (noised α σ p)) =ᵐ[μ.prod (stdGaussian E)]
      (μ.prod (stdGaussian E))[fun p => p.2 | MeasurableSpace.comap (noised α σ) inferInstance] := by
  set P := μ.prod (stdGaussian E) with hP
  have hX : Measurable (noised α σ : E × E → E) := by fun_prop
  -- the integrand on the space of data and noised points
  set N : E × E → E := fun q => gaussianDensity σ (q.2 - α • q.1) • (σ⁻¹ • (q.2 - α • q.1)) with hN
  have hinv : ∀ p : E × E, σ⁻¹ • (noised α σ p - α • p.1) = p.2 := fun p => by
    simp [noised, smul_smul, inv_mul_cancel₀ hσ.ne']
  have hT : Measurable fun p : E × E => (p.1, noised α σ p) := by fun_prop
  have hNi : Integrable N (μ.prod volume) := by
    have h : Integrable (fun q : E × E => σ⁻¹ • (q.2 - α • q.1)) (P.map fun p => (p.1, noised α σ p)) := by
      rw [integrable_map_measure (by fun_prop) (by fun_prop)]
      exact (integrable_snd_noise (μ := μ)).congr (.of_forall fun p => (hinv p).symm)
    rw [map_prodMk_noised hσ, integrable_withDensity_iff_integrable_smul' (by fun_prop)
      (.of_forall fun _ => ENNReal.ofReal_lt_top)] at h
    refine h.congr (.of_forall fun q => ?_)
    simp only [hN, ENNReal.toReal_ofReal (gaussianDensity_pos hσ _).le]
  have hpN : ∀ x, noisedDensity μ α σ x • posteriorNoise μ α σ x = ∫ y, N (y, x) ∂μ := fun x => by
    rw [posteriorNoise, smul_inv_smul₀ (noisedDensity_pos hσ x).ne']
  have hdm : Measurable fun x : E => ENNReal.ofReal (noisedDensity μ α σ x) :=
    (continuous_noisedDensity hσ).measurable.ennreal_ofReal
  have hgi : Integrable (fun p => posteriorNoise μ α σ (noised α σ p)) P := by
    refine (integrable_map_measure (f := noised α σ)
      (continuous_posteriorNoise hσ).aestronglyMeasurable hX.aemeasurable).1 ?_
    rw [map_noised hσ, integrable_withDensity_iff_integrable_smul' hdm (.of_forall fun _ => ENNReal.ofReal_lt_top)]
    refine hNi.integral_prod_right.congr (.of_forall fun x => ?_)
    simp only [ENNReal.toReal_ofReal (noisedDensity_pos hσ x).le, hpN]
  refine ae_eq_condExp_of_forall_setIntegral_eq hX.comap_le integrable_snd_noise
    (fun s _ _ => hgi.integrableOn) ?_
    ((continuous_posteriorNoise hσ).measurable.comp (comap_measurable _)).aestronglyMeasurable
  rintro s ⟨A, hA, rfl⟩ -
  have hl : ∫ p in noised α σ ⁻¹' A, posteriorNoise μ α σ (noised α σ p) ∂P = ∫ x in A, ∫ y, N (y, x) ∂μ := by
    rw [← setIntegral_map hA (continuous_posteriorNoise hσ).aestronglyMeasurable hX.aemeasurable, map_noised hσ,
      restrict_withDensity hA, integral_withDensity_eq_integral_toReal_smul hdm
        (.of_forall fun _ => ENNReal.ofReal_lt_top)]
    refine integral_congr_ae (.of_forall fun x => ?_)
    simp only [ENNReal.toReal_ofReal (noisedDensity_pos hσ x).le, hpN]
  have hr : ∫ p in noised α σ ⁻¹' A, p.2 ∂P = ∫ q in Prod.snd ⁻¹' A, N q ∂(μ.prod volume) := by
    have hA' : MeasurableSet (Prod.snd ⁻¹' A : Set (E × E)) := measurable_snd hA
    have h := setIntegral_map (μ := P) (f := fun q : E × E => σ⁻¹ • (q.2 - α • q.1)) hA' (by fun_prop)
      hT.aemeasurable
    simp only [hinv] at h
    refine h.symm.trans ?_
    rw [map_prodMk_noised hσ, restrict_withDensity hA',
      integral_withDensity_eq_integral_toReal_smul (by fun_prop) (.of_forall fun _ => ENNReal.ofReal_lt_top)]
    refine integral_congr_ae (.of_forall fun q => ?_)
    simp only [hN, ENNReal.toReal_ofReal (gaussianDensity_pos hσ _).le]
  rw [hl, hr, ← Set.univ_prod, ← Measure.prod_restrict, Measure.restrict_univ, integral_prod_symm]
  have h := hNi.integrableOn (s := Set.univ ×ˢ A)
  rwa [IntegrableOn, ← Measure.prod_restrict, Measure.restrict_univ] at h

theorem memLp_posteriorNoise (hσ : 0 < σ) :
    MemLp (fun p => posteriorNoise μ α σ (noised α σ p)) 2 (μ.prod (stdGaussian E)) :=
  (memLp_congr_ae (posteriorNoise_ae_eq_condExp hσ)).2 (memLp_snd_noise.condExp (by norm_num))

/-- The error of the posterior mean is orthogonal to every square-integrable function of the noised point. -/
theorem integral_inner_posteriorNoise_sub (hσ : 0 < σ) {h : E → E} (hm : Measurable h)
    (hL : MemLp (fun p => h (noised α σ p)) 2 (μ.prod (stdGaussian E))) :
    ∫ p, ⟪h (noised α σ p), posteriorNoise μ α σ (noised α σ p) - p.2⟫_ℝ ∂(μ.prod (stdGaussian E)) = 0 := by
  set P := μ.prod (stdGaussian E)
  have hX : Measurable (noised α σ : E × E → E) := by fun_prop
  have hi : Integrable (fun p : E × E => ⟪h (noised α σ p), p.2⟫_ℝ) P := integrable_inner_of_memLp hL memLp_snd_noise
  have hi' : Integrable (fun p : E × E => ⟪h (noised α σ p), posteriorNoise μ α σ (noised α σ p)⟫_ℝ) P :=
    integrable_inner_of_memLp hL (memLp_posteriorNoise hσ)
  have hc := condExp_bilin_of_stronglyMeasurable_left (m := MeasurableSpace.comap (noised α σ) inferInstance)
    (innerSL ℝ : E →L[ℝ] E →L[ℝ] ℝ)
    (hm.comp (comap_measurable (noised α σ))).stronglyMeasurable hi integrable_snd_noise
  simp only [inner_sub_right]
  rw [integral_sub hi' hi, sub_eq_zero, ← integral_condExp hX.comap_le (f := fun p : E × E => ⟪h (noised α σ p), p.2⟫_ℝ)]
  refine integral_congr_ae ?_
  filter_upwards [hc, posteriorNoise_ae_eq_condExp (μ := μ) (α := α) hσ] with p h1 h2
  rw [h2]; exact h1.symm

/-- The loss of any predictor is the loss of the posterior mean plus their mean squared distance. -/
theorem noiseLoss_eq_add (hσ : 0 < σ) {f : E → E} (hf : Measurable f) :
    noiseLoss μ α σ f = noiseLoss μ α σ (posteriorNoise μ α σ) +
      ∫⁻ p, ‖f (noised α σ p) - posteriorNoise μ α σ (noised α σ p)‖ₑ ^ 2 ∂(μ.prod (stdGaussian E)) := by
  set P := μ.prod (stdGaussian E) with hP
  have hq := memLp_posteriorNoise (μ := μ) (α := α) hσ
  have hqm := (continuous_posteriorNoise (μ := μ) (α := α) hσ).measurable
  have hreal : ∀ {g : E × E → E}, MemLp g 2 P → ∫⁻ p, ‖g p‖ₑ ^ 2 ∂P = ENNReal.ofReal (∫ p, ‖g p‖ ^ 2 ∂P) := by
    intro g hg
    rw [ofReal_integral_eq_lintegral_ofReal (hg.integrable_norm_pow (by norm_num)) (.of_forall fun _ => by positivity)]
    refine lintegral_congr fun p => ?_
    rw [ENNReal.ofReal_pow (norm_nonneg _), ofReal_norm]
  have htop : ∀ {g : E × E → E}, AEStronglyMeasurable g P → ¬ MemLp g 2 P → ∫⁻ p, ‖g p‖ₑ ^ 2 ∂P = ∞ := by
    intro g hgm hg
    by_contra h
    exact hg ((memLp_two_iff_lintegral hgm).2 (lt_top_iff_ne_top.2 h))
  have he := hq.sub memLp_snd_noise
  by_cases hL : MemLp (fun p => f (noised α σ p)) 2 P
  · have hd := hL.sub hq
    have hlhs := hreal (hL.sub memLp_snd_noise)
    have h1 := hreal he
    have h2 := hreal hd
    simp only [Pi.sub_apply] at hlhs h1 h2
    rw [noiseLoss, noiseLoss, hlhs, h1, h2, ← ENNReal.ofReal_add (by positivity) (by positivity)]
    congr 1
    have h0 := integral_inner_posteriorNoise_sub (μ := μ) (α := α) hσ (h := fun x => f x - posteriorNoise μ α σ x)
      (hf.sub hqm) hd
    have hi0 := integrable_inner_of_memLp hd he
    have hi1 := he.integrable_norm_pow (p := 2) (by norm_num)
    have hi2 := hd.integrable_norm_pow (p := 2) (by norm_num)
    simp only [Pi.sub_apply] at hi0 hi1 hi2
    rw [← add_zero (∫ p, _ ∂P + ∫ p, _ ∂P), ← mul_zero (2 : ℝ), ← h0, ← integral_const_mul,
      ← integral_add hi1 hi2]
    refine Eq.trans ?_ (integral_add (hi1.add hi2) (hi0.const_mul 2))
    refine integral_congr_ae (.of_forall fun p => ?_)
    have := norm_add_sq_real (f (noised α σ p) - posteriorNoise μ α σ (noised α σ p))
      (posteriorNoise μ α σ (noised α σ p) - p.2)
    rw [sub_add_sub_cancel] at this
    simp only [this]; ring
  · have hfm : Measurable fun p : E × E => f (noised α σ p) := hf.comp (by fun_prop)
    have hqm' : Measurable fun p : E × E => posteriorNoise μ α σ (noised α σ p) := hqm.comp (by fun_prop)
    rw [noiseLoss, htop (by fun_prop) fun h => hL ?_, htop (by fun_prop) fun h => hL ?_, add_top]
    · simpa [Pi.add_def] using h.add hq
    · simpa [Pi.add_def] using h.add memLp_snd_noise

/-- **The posterior mean is an optimal noise predictor.** -/
theorem isOptimalPredictor_posteriorNoise (hσ : 0 < σ) :
    IsOptimalPredictor μ α σ (posteriorNoise μ α σ) :=
  ⟨(continuous_posteriorNoise hσ).measurable, fun f hf => by rw [noiseLoss_eq_add hσ hf]; exact le_self_add⟩

/-- An optimal predictor is the posterior mean, up to a set of Lebesgue measure zero. -/
theorem IsOptimalPredictor.ae_eq (hσ : 0 < σ) {f : E → E} (hf : IsOptimalPredictor μ α σ f) :
    f =ᵐ[volume] posteriorNoise μ α σ := by
  have hqm := (continuous_posteriorNoise (μ := μ) (α := α) hσ).measurable
  have hfin : noiseLoss μ α σ (posteriorNoise μ α σ) ≠ ∞ := by
    have h := (memLp_posteriorNoise (μ := μ) (α := α) hσ).sub memLp_snd_noise
    exact ((memLp_two_iff_lintegral h.aestronglyMeasurable).1 h).ne
  have hle := hf.2 _ hqm
  rw [noiseLoss_eq_add hσ hf.1] at hle
  have h0 := nonpos_iff_eq_zero.1 ((ENNReal.add_le_add_iff_left hfin).1 (hle.trans (add_zero _).ge))
  have hm : Measurable fun x => ‖f x - posteriorNoise μ α σ x‖ₑ ^ 2 := by
    have := hf.1; fun_prop
  rw [← lintegral_map (g := noised α σ) hm (by fun_prop), map_noised hσ, lintegral_eq_zero_iff hm] at h0
  have hac : (volume : Measure E) ≪ volume.withDensity fun x => ENNReal.ofReal (noisedDensity μ α σ x) :=
    withDensity_absolutelyContinuous' (continuous_noisedDensity hσ).measurable.ennreal_ofReal.aemeasurable
      (.of_forall fun x => (ENNReal.ofReal_pos.2 (noisedDensity_pos hσ x)).ne')
  filter_upwards [hac.ae_le h0] with x hx
  simpa [sub_eq_zero] using hx

/-- **A continuous optimal predictor is the posterior mean everywhere**, so off the data too. -/
theorem IsOptimalPredictor.eq_of_continuous (hσ : 0 < σ) {f : E → E} (hf : IsOptimalPredictor μ α σ f)
    (hc : Continuous f) : f = posteriorNoise μ α σ :=
  (hc.ae_eq_iff_eq volume (continuous_posteriorNoise hσ)).1 (hf.ae_eq hσ)

end Optimal

/-- **The stop-gradient field of an optimal predictor is conservative**: the theorem of the note at fixed
nodes, with no hypothesis on scores. The predictor at every level is continuous, as a network is, and
minimises the denoising loss; the potential is built from the log-densities of the noised data law. -/
theorem hasGradientAt_nodePotential_of_isOptimal {K : Type*} [Fintype K] (μ : Measure E)
    [IsProbabilityMeasure μ] (c α σ : K → ℝ) (hα : ∀ k, α k ≠ 0) (hσ : ∀ k, 0 < σ k) (e : K → E)
    (eps : K → E → E) (hc : ∀ k, Continuous (eps k)) (ho : ∀ k, IsOptimalPredictor μ (α k) (σ k) (eps k))
    (z : E) :
    HasGradientAt (nodePotential c α σ e fun k x => Real.log (noisedDensity μ (α k) (σ k) x))
      (nodeField c α σ e eps z) z := by
  refine hasGradientAt_nodePotential c α σ hα e _
    (fun k x => -(σ k)⁻¹ • posteriorNoise μ (α k) (σ k) x) eps
    (fun k x => hasGradientAt_log_noisedDensity (hσ k) x) (fun k x => ?_) z
  rw [(ho k).eq_of_continuous (hσ k) (hc k), smul_smul, neg_mul_neg, mul_inv_cancel₀ (hσ k).ne', one_smul]

end Lenticulum
