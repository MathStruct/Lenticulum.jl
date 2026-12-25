import Lenticulum.ComposingModifiers
import Mathlib.Analysis.Calculus.ImplicitFunction.ProdDomain
import Mathlib.Probability.Moments.MGFAnalytic

/-!
# Why a learned loss must be anchored

`vault/Structure and Regimes/The Regulariser and the Loss.md`, §3–§5.

* `momentum_fixed_iff`, `nesterov_fixed_iff`: the optimisers rest exactly at the stationary points.
* `fitEnergy_mono`, `hasDerivAt_fitEnergy`: the optimal tempered objective grows with the weight of the fit, so learning the weight by it gives `0`.
* `value_le`, `le_value`, `penalty_antitone`, `hasDerivAt_value`: the same for the weight of a penalty, with the envelope theorem.
* `normalised_interior`, `normalised_joint_unbounded`: the normalised penalty has one best precision for a parameter other than `0`, but the joint point objective
  has no lower bound.
* `evidence_interior`, `evidence_boundary`: integrated over the parameter, the best prior variance is `|y|² / d - σ²` if this is positive, and else `0`.
* `hypergradient`: the implicit function theorem for the nested problem.
-/

open MeasureTheory ProbabilityTheory Filter Topology Function

namespace Lenticulum.LearnedLoss

/-! ### The optimisers -/

section Optimisers

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- `Momentum η γ`, on the state `(θ, s)`. -/
def momentum (η γ : ℝ) (g : E → E) (p : E × E) : E × E := (p.1 + (γ • p.2 - η • g p.1), γ • p.2 - η • g p.1)

/-- `Nesterov η γ`: the gradient is taken at `θ + γ s`. -/
def nesterov (η γ : ℝ) (g : E → E) (p : E × E) : E × E := (p.1 + (γ • p.2 - η • g (p.1 + γ • p.2)), γ • p.2 - η • g (p.1 + γ • p.2))

theorem momentum_fixed_iff {η : ℝ} (hη : η ≠ 0) (γ : ℝ) (g : E → E) (θ s : E) : IsFixedPt (momentum η γ g) (θ, s) ↔ g θ = 0 ∧ s = 0 := by
  simp only [IsFixedPt, momentum, Prod.mk.injEq, add_eq_left]
  constructor
  · rintro ⟨h1, h2⟩
    have hs : s = 0 := h2.symm.trans h1
    subst hs
    rw [smul_zero, zero_sub, neg_eq_zero] at h1
    exact ⟨(smul_eq_zero.1 h1).resolve_left hη, rfl⟩
  · rintro ⟨h1, rfl⟩; simp [h1]

theorem nesterov_fixed_iff {η : ℝ} (hη : η ≠ 0) (γ : ℝ) (g : E → E) (θ s : E) : IsFixedPt (nesterov η γ g) (θ, s) ↔ g θ = 0 ∧ s = 0 := by
  simp only [IsFixedPt, nesterov, Prod.mk.injEq, add_eq_left]
  constructor
  · rintro ⟨h1, h2⟩
    have hs : s = 0 := h2.symm.trans h1
    subst hs
    rw [smul_zero, add_zero, zero_sub, neg_eq_zero] at h1
    exact ⟨(smul_eq_zero.1 h1).resolve_left hη, rfl⟩
  · rintro ⟨h1, rfl⟩; simp [h1]

end Optimisers

/-! ### The weight of the fit -/

section Fit

variable {Ω : Type*} [MeasurableSpace Ω] {π : Measure Ω} {l : Ω → ℝ}

/-- The least value of the tempered objective, `-log ∫ exp (-w l) dπ`. -/
noncomputable def fitEnergy (π : Measure Ω) (l : Ω → ℝ) (w : ℝ) : ℝ := -Real.log (∫ x, Real.exp (-(w * l x)) ∂π)

theorem integrable_exp [IsFiniteMeasure π] (hl : AEStronglyMeasurable l π) (h0 : ∀ x, 0 ≤ l x) {w : ℝ} (hw : 0 ≤ w) : Integrable (fun x => Real.exp (-(w * l x))) π :=
  (integrable_const (1 : ℝ)).mono' (Real.continuous_exp.comp_aestronglyMeasurable (hl.const_mul w).neg) (ae_of_all _ fun x => by
    rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
    exact Real.exp_le_one_iff.2 (neg_nonpos.2 (mul_nonneg hw (h0 x))))

/-- **It grows with the weight**, and it is `0` at the weight `0`: trust no data. -/
theorem fitEnergy_mono [IsProbabilityMeasure π] (hl : AEStronglyMeasurable l π) (h0 : ∀ x, 0 ≤ l x) {w w' : ℝ} (hw : 0 ≤ w) (hww : w ≤ w') :
    fitEnergy π l w ≤ fitEnergy π l w' ∧ fitEnergy π l 0 = 0 := by
  refine ⟨neg_le_neg (Real.log_le_log (integral_exp_pos (integrable_exp hl h0 (hw.trans hww))) ?_), by simp [fitEnergy]⟩
  exact integral_mono (integrable_exp hl h0 (hw.trans hww)) (integrable_exp hl h0 hw) fun x =>
    Real.exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_right hww (h0 x)))

/-- **Its derivative is the expected loss** under the tempered posterior. -/
theorem hasDerivAt_fitEnergy [IsProbabilityMeasure π] (hl : AEStronglyMeasurable l π) (h0 : ∀ x, 0 ≤ l x) {w : ℝ} (hw : 0 < w) :
    HasDerivAt (fitEnergy π l) ((∫ x, l x * Real.exp (-(w * l x)) ∂π) / ∫ x, Real.exp (-(w * l x)) ∂π) w := by
  have hint : w ∈ interior (integrableExpSet (fun x => -l x) π) := by
    refine mem_interior.2 ⟨Set.Ioi 0, fun v hv => ?_, isOpen_Ioi, hw⟩
    simpa only [integrableExpSet, Set.mem_ofPred_eq, mul_neg] using integrable_exp hl h0 (le_of_lt hv)
  have h1 := ((hasDerivAt_mgf hint).log (mgf_pos (by simpa only [mul_neg] using integrable_exp hl h0 hw.le)).ne').neg
  have h2 : (fun v => -Real.log (mgf (fun x => -l x) π v)) = fitEnergy π l := by
    funext v; simp only [fitEnergy, mgf, mul_neg]
  rw [show (-fun v => Real.log (mgf (fun x => -l x) π v)) = fitEnergy π l from h2] at h1
  refine h1.congr_deriv ?_
  simp only [mgf, mul_neg, neg_mul, integral_neg, neg_div, neg_neg]

end Fit

/-! ### The weight of a penalty -/

section Penalty

variable {Θ : Type*} {l R : Θ → ℝ}

/-- `θ` is a minimiser of `l + c R`. -/
def IsBest (l R : Θ → ℝ) (c : ℝ) (θ : Θ) : Prop := ∀ θ', l θ + c * R θ ≤ l θ' + c * R θ'

/-- The value at `c'` is below the tangent at `c`. -/
theorem value_le {c c' : ℝ} {θ θ' : Θ} (h' : IsBest l R c' θ') : l θ' + c' * R θ' ≤ l θ + c * R θ + (c' - c) * R θ := by linarith [h' θ]

/-- **The value grows with the weight** of a penalty `R ≥ 0`: no regularisation is best. -/
theorem le_value {c c' : ℝ} (hc : c ≤ c') {θ θ' : Θ} (h : IsBest l R c θ) (hR : 0 ≤ R θ') : l θ + c * R θ ≤ l θ' + c' * R θ' := by
  linarith [h θ', mul_le_mul_of_nonneg_right hc hR]

/-- The penalty at the minimiser falls with the weight. -/
theorem penalty_antitone {c c' : ℝ} (hc : c < c') {θ θ' : Θ} (h : IsBest l R c θ) (h' : IsBest l R c' θ') : R θ' ≤ R θ := by
  have h1 := h θ'
  have h2 := h' θ
  by_contra h3
  nlinarith [mul_pos (sub_pos.2 hc) (sub_pos.2 (not_le.1 h3))]

/-- **The envelope theorem.** It needs no derivative of `l`, `R` or the minimiser, only that the penalty at the minimiser is continuous. -/
theorem hasDerivAt_value {θ : ℝ → Θ} {c : ℝ} (h : ∀ᶠ t in 𝓝 c, IsBest l R t (θ t)) (hR : ContinuousAt (fun t => R (θ t)) c) :
    HasDerivAt (fun t => l (θ t) + t * R (θ t)) (R (θ c)) c := by
  rw [hasDerivAt_iff_isLittleO, Asymptotics.isLittleO_iff]
  intro ε hε
  have hc : IsBest l R c (θ c) := h.self_of_nhds
  filter_upwards [h, Metric.continuousAt_iff'.1 hR ε hε] with t ht hd
  rw [Real.dist_eq] at hd
  have h1 := value_le (c := c) (θ := θ c) ht
  have h2 := value_le (c := t) (θ := θ t) hc
  rw [smul_eq_mul, Real.norm_eq_abs, Real.norm_eq_abs]
  have h3 : |(t - c) * (R (θ t) - R (θ c))| ≤ ε * |t - c| := by
    rw [abs_mul, mul_comm]; exact mul_le_mul_of_nonneg_right hd.le (abs_nonneg _)
  refine le_trans ?_ h3
  have h4 := neg_abs_le ((t - c) * (R (θ t) - R (θ c)))
  rw [abs_le]
  constructor <;> nlinarith [abs_nonneg ((t - c) * (R (θ t) - R (θ c)))]

end Penalty

/-! ### The normalised version -/

/-- `c a / 2 - d / 2 log c` for a Gaussian prior of the precision `c` on `d` parameters with `|θ|² = a`. -/
noncomputable def priorEnergy (d a c : ℝ) : ℝ := c * a / 2 - d / 2 * Real.log c

/-- **For fixed `θ ≠ 0`** one precision is best, `d / |θ|²`. -/
theorem normalised_interior {d a c : ℝ} (hd : 0 < d) (ha : 0 < a) (hc : 0 < c) : priorEnergy d a (d / a) ≤ priorEnergy d a c := by
  have h := Real.log_le_sub_one_of_pos (show 0 < c * a / d by positivity)
  rw [show c * a / d = c / (d / a) by field_simp, Real.log_div hc.ne' (by positivity)] at h
  have h1 := mul_le_mul_of_nonneg_left h (by positivity : 0 ≤ d / 2)
  have h2 : d / 2 * (c / (d / a) - 1) = c * a / 2 - d / a * a / 2 := by field_simp
  rw [h2] at h1
  rw [priorEnergy, priorEnergy]
  linarith

/-- **As points together they collapse**: at `θ = 0` the objective goes to `-∞` with the precision, whatever the fit costs there. -/
theorem normalised_joint_unbounded {d : ℝ} (hd : 0 < d) (l₀ : ℝ) : Tendsto (fun c => l₀ + priorEnergy d 0 c) atTop atBot := by
  have h : Tendsto (fun c => -(d / 2 * Real.log c)) atTop atBot := tendsto_neg_atTop_atBot.comp (Real.tendsto_log_atTop.const_mul_atTop (by positivity))
  refine (tendsto_atBot_add_const_left _ l₀ h).congr fun c => ?_
  rw [priorEnergy]; ring

/-- Minus the log evidence of `y ~ N(θ, σ² I)`, `θ ~ N(0, t I)` in `d` dimensions with `|y|² = a`, up to a constant, as a function of `v = σ² + t`. -/
noncomputable def evidenceEnergy (d a v : ℝ) : ℝ := d / 2 * Real.log v + a / (2 * v)

theorem evidenceEnergy_strict {d a v w : ℝ} (hd : 0 < d) (hv : 0 < v) (hav : a ≤ d * v) (hvw : v < w) : evidenceEnergy d a v < evidenceEnergy d a w := by
  have hw := hv.trans hvw
  have h := Real.log_lt_sub_one_of_pos (div_pos hv hw) (div_lt_one hw |>.2 hvw).ne
  rw [Real.log_div hv.ne' hw.ne'] at h
  have h1 := mul_lt_mul_of_pos_left h (by positivity : 0 < d / 2)
  have h2 : a / (2 * v) - a / (2 * w) ≤ d / 2 * (1 - v / w) := by
    have h3 : a / (2 * v) - a / (2 * w) = a / v * ((1 - v / w) / 2) := by field_simp
    have h4 : a / v ≤ d := (div_le_iff₀ hv).2 hav
    have h5 : 0 ≤ (1 - v / w) / 2 := by have := (div_lt_one hw).2 hvw; linarith
    rw [h3]; nlinarith
  rw [evidenceEnergy, evidenceEnergy]
  linarith

/-- **The evidence has an interior optimum if the data exceed the noise**, `d σ² < |y|²`: the prior variance `|y|² / d - σ²`. -/
theorem evidence_interior {d a s t : ℝ} (hd : 0 < d) (ha : d * s < a) (hs : 0 < s) (ht : 0 ≤ t) :
    0 < a / d - s ∧ evidenceEnergy d a (s + (a / d - s)) ≤ evidenceEnergy d a (s + t) := by
  have ha0 : 0 < a := (mul_pos hd hs).trans ha
  refine ⟨sub_pos.2 ((lt_div_iff₀ hd).2 (by linarith)), ?_⟩
  have hv : 0 < s + t := by linarith
  have h := normalised_interior hd ha0 (inv_pos.2 hv)
  rw [add_sub_cancel, evidenceEnergy, evidenceEnergy]
  rw [priorEnergy, priorEnergy, Real.log_inv, show d / a = (a / d)⁻¹ by rw [inv_div], Real.log_inv] at h
  have e1 : a / (2 * (a / d)) = (a / d)⁻¹ * a / 2 := by field_simp
  have e2 : a / (2 * (s + t)) = (s + t)⁻¹ * a / 2 := by field_simp
  rw [e1, e2]; linarith

/-- **Otherwise the best prior variance is `0`**, that is, an infinite precision: the parameter is switched off. -/
theorem evidence_boundary {d a s t : ℝ} (hd : 0 < d) (ha : a ≤ d * s) (hs : 0 < s) (ht : 0 < t) : evidenceEnergy d a (s + 0) < evidenceEnergy d a (s + t) := by
  rw [add_zero]; exact evidenceEnergy_strict hd hs ha (by linarith)

/-! ### The nested problem -/

section Hyper

variable {Λ Θ F : Type*} [NormedAddCommGroup Λ] [NormedSpace ℝ Λ] [CompleteSpace Λ] [NormedAddCommGroup Θ] [NormedSpace ℝ Θ] [CompleteSpace Θ] [NormedAddCommGroup F]
  [NormedSpace ℝ F] [CompleteSpace F]

/-- **The hypergradient.** `G` is the gradient of the inner objective, `H` its derivative in `θ` (the Hessian) and `D` the one in `λ`. If `H` is invertible, the
solutions of `G (λ, θ) = 0` near the given one form a branch, and an outer loss has along it, at the given point `l₀` itself, the derivative `∂λ L - ∂θ L ∘ H⁻¹ ∘ D`. If the inner
problem has beliefs too, `Θ` has to contain them. -/
theorem hypergradient {G : Λ × Θ → F} {l₀ : Λ} {θ₀ : Θ} {D : Λ →L[ℝ] F} {H : Θ ≃L[ℝ] F} (hG : HasStrictFDerivAt G (D.coprod (H : Θ →L[ℝ] F)) (l₀, θ₀))
    (h0 : G (l₀, θ₀) = 0) {L : Λ × Θ → ℝ} {Ll : Λ →L[ℝ] ℝ} {Lt : Θ →L[ℝ] ℝ} (hL : HasFDerivAt L (Ll.coprod Lt) (l₀, θ₀)) :
    ∃ θ : Λ → Θ, θ l₀ = θ₀ ∧ (∀ᶠ l in 𝓝 l₀, G (l, θ l) = 0) ∧ (∀ᶠ p in 𝓝 (l₀, θ₀), G p = 0 → p.2 = θ p.1) ∧
      HasFDerivAt (fun l => L (l, θ l)) (Ll - Lt ∘L (H.symm : F →L[ℝ] Θ) ∘L D) l₀ := by
  have hr : (D.coprod (H : Θ →L[ℝ] F)) ∘L .inr ℝ Λ Θ = (H : Θ →L[ℝ] F) := by ext x; simp
  have hinv : ((D.coprod (H : Θ →L[ℝ] F)) ∘L .inr ℝ Λ Θ).IsInvertible := ⟨H, hr.symm⟩
  have hbase : hG.implicitFunctionOfProdDomain hinv l₀ = θ₀ := (hG.eventually_apply_eq_iff_implicitFunctionOfProdDomain hinv).self_of_nhds.mp rfl
  have hd := (hG.hasStrictFDerivAt_implicitFunctionOfProdDomain hinv).hasFDerivAt
  refine ⟨hG.implicitFunctionOfProdDomain hinv, hbase, ?_, ?_, ?_⟩
  · filter_upwards [hG.eventually_apply_implicitFunctionOfProdDomain hinv] with l hl
    exact hl.trans h0
  · filter_upwards [hG.eventually_apply_eq_iff_implicitFunctionOfProdDomain hinv] with p hp h
    exact (hp.1 (h.trans h0.symm)).symm
  · have h1 := (hasFDerivAt_id l₀).prodMk hd
    have h2 : HasFDerivAt L (Ll.coprod Lt) (id l₀, hG.implicitFunctionOfProdDomain hinv l₀) := by rw [hbase]; exact hL
    refine (h2.comp l₀ h1).congr_fderiv ?_
    rw [hr, ContinuousLinearMap.inverse_equiv]
    ext x
    simp [sub_eq_add_neg]

end Hyper

end Lenticulum.LearnedLoss
