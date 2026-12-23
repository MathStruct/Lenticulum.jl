import Lenticulum.DiffusionGame

/-!
# Prior and observation as a variational game

Vault note: `The Implicit Diffusion Factor as a Statistical Game`, §2, the decomposition of
`KL(q ‖ p(z | w))` into a likelihood energy, a prior energy and an entropy.

A prior with density `p` and an observation with density `ℓ` give a game whose energies are `-log p` and
`-log ℓ` and whose entropy is Shannon's. Its loss is then the variational free energy: the relative entropy
of the inversion to the exact posterior, minus the log-evidence. The reference measure `ν` is any σ-finite
one; the learner takes Lebesgue measure (`GaussianGame.lean`).
-/

open MeasureTheory ProbabilityTheory InformationTheory
open scoped ENNReal

namespace Lenticulum

section

variable {Z W : Type} [MeasurableSpace Z] [MeasurableSpace W]

/-- Shannon's (differential) entropy `-∫ log (dq/dν) dq` of `q` relative to the reference measure `ν`. It
means something only for `q ≪ ν` with an integrable `log (dq/dν)`: for a Dirac law and Lebesgue measure the
value is the junk value `0`, not `-∞`, so every theorem below assumes both. A density
with bounded support can fail the second condition: `2 / (x (log x)²)` on `(0, e⁻²)`. -/
noncomputable def shannonEntropy (ν q : Measure Z) : ℝ := -∫ z, llr q ν z ∂q

/-- The evidence `∫ p(z) ℓ(w | z) dν(z)`: the density of the observation `w`. -/
noncomputable def evidence (ν : Measure Z) (p : Z → ℝ) (ℓ : Z → W → ℝ) (w : W) : ℝ :=
  ∫ z, p z * ℓ z w ∂ν

/-- Bayes' rule: the law with density `p(z) ℓ(w | z) / evidence w` for `ν`. -/
noncomputable def bayesPosterior (ν : Measure Z) [SFinite ν] (p : Z → ℝ) (ℓ : Z → W → ℝ) : Kernel W Z :=
  (Kernel.const W ν).withDensity fun w z => ENNReal.ofReal (p z * ℓ z w / evidence ν p ℓ w)

/-- The variational game of a prior law `π` with density `p` and an observation kernel `obs` with density
`ℓ`, for any family of inversions: energies `-log p` and `-log ℓ`, entropy Shannon's. -/
noncomputable def variationalGame (ν : Measure Z) (π : ProbabilityMeasure Z) (p : Z → ℝ)
    (obs : Kernel Z W) [IsMarkovKernel obs] (ℓ : Z → W → ℝ)
    (inv : ProbabilityMeasure Z → Kernel W Z) [∀ π, IsMarkovKernel (inv π)] : Game Unit W :=
  (pureGame obs inv (fun z w => -Real.log (ℓ z w)) fun π w => shannonEntropy ν (inv π w)).comp
    (priorGame π fun z => -Real.log (p z))

variable {ν : Measure Z} [SigmaFinite ν] {p : Z → ℝ} {ℓ : Z → W → ℝ}

omit [SigmaFinite ν] [MeasurableSpace W] in
theorem evidence_pos [NeZero ν] (hp0 : ∀ z, 0 < p z) (hℓ0 : ∀ z w, 0 < ℓ z w) (w : W)
    (hi : Integrable (fun z => p z * ℓ z w) ν) : 0 < evidence ν p ℓ w := by
  refine (integral_pos_iff_support_of_nonneg (fun z => (mul_pos (hp0 z) (hℓ0 z w)).le) hi).2 ?_
  rw [Set.eq_univ_of_forall (s := Function.support _) fun z => (mul_pos (hp0 z) (hℓ0 z w)).ne']
  exact Measure.measure_univ_pos.2 (NeZero.ne ν)

theorem measurable_evidence (hp : Measurable p) (hℓ : Measurable (Function.uncurry ℓ)) :
    Measurable (evidence ν p ℓ) := by
  have h : StronglyMeasurable fun q : W × Z => p q.2 * ℓ q.2 q.1 := by
    refine Measurable.stronglyMeasurable ?_
    exact (hp.comp measurable_snd).mul (hℓ.comp measurable_swap)
  exact h.integral_prod_right'.measurable

theorem measurable_posteriorDensity (hp : Measurable p) (hℓ : Measurable (Function.uncurry ℓ)) :
    Measurable (Function.uncurry fun w z => ENNReal.ofReal (p z * ℓ z w / evidence ν p ℓ w)) :=
  (((hp.comp measurable_snd).mul (hℓ.comp measurable_swap)).div
    ((measurable_evidence hp hℓ).comp measurable_fst)).ennreal_ofReal

theorem bayesPosterior_apply (hp : Measurable p) (hℓ : Measurable (Function.uncurry ℓ)) (w : W) :
    bayesPosterior ν p ℓ w =
      ν.withDensity fun z => ENNReal.ofReal (p z * ℓ z w / evidence ν p ℓ w) := by
  rw [bayesPosterior, Kernel.withDensity_apply _ (measurable_posteriorDensity hp hℓ), Kernel.const_apply]

theorem isMarkovKernel_bayesPosterior [NeZero ν] (hp : Measurable p) (hℓ : Measurable (Function.uncurry ℓ))
    (hp0 : ∀ z, 0 < p z) (hℓ0 : ∀ z w, 0 < ℓ z w) (hi : ∀ w, Integrable (fun z => p z * ℓ z w) ν) :
    IsMarkovKernel (bayesPosterior ν p ℓ) := by
  refine ⟨fun w => ⟨?_⟩⟩
  have he := evidence_pos hp0 hℓ0 w (hi w)
  rw [bayesPosterior_apply hp hℓ, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ,
    ← ofReal_integral_eq_lintegral_ofReal ((hi w).div_const _)
      (.of_forall fun z => (div_pos (mul_pos (hp0 z) (hℓ0 z w)) he).le),
    integral_div]
  change ENNReal.ofReal (evidence ν p ℓ w / evidence ν p ℓ w) = 1
  rw [div_self he.ne', ENNReal.ofReal_one]

/-- **The evidence is the density of the observation**, and prior times observation is evidence times
posterior. So `bayesPosterior` is the exact inversion of the model at its prior. -/
theorem compProd_eq_swap_bayesPosterior [NeZero ν] {π : Measure Z} [IsProbabilityMeasure π]
    {obs : Kernel Z W} [IsMarkovKernel obs] {lam : Measure W} [SigmaFinite lam]
    (hp : Measurable p) (hℓ : Measurable (Function.uncurry ℓ))
    (hp0 : ∀ z, 0 < p z) (hℓ0 : ∀ z w, 0 < ℓ z w) (hi : ∀ w, Integrable (fun z => p z * ℓ z w) ν)
    (hπ : π = ν.withDensity fun z => ENNReal.ofReal (p z))
    (hobs : ∀ z, obs z = lam.withDensity fun w => ENNReal.ofReal (ℓ z w)) :
    obs ∘ₘ π = lam.withDensity (fun w => ENNReal.ofReal (evidence ν p ℓ w)) ∧
      (obs ∘ₘ π) ⊗ₘ bayesPosterior ν p ℓ = (π ⊗ₘ obs).map Prod.swap := by
  have : IsMarkovKernel (bayesPosterior ν p ℓ) := isMarkovKernel_bayesPosterior hp hℓ hp0 hℓ0 hi
  have hem := measurable_evidence (ν := ν) hp hℓ
  have hℓz : ∀ z, Measurable (ℓ z) := fun z => hℓ.comp measurable_prodMk_left
  have hℓw : ∀ w, Measurable fun z => ℓ z w := fun w => hℓ.comp measurable_prodMk_right
  -- a test function against the joint law, with the observation outside
  have key : ∀ f : W × Z → ℝ≥0∞, Measurable f → ∫⁻ z, ∫⁻ w, f (w, z) ∂obs z ∂π =
      ∫⁻ w, ∫⁻ z, ENNReal.ofReal (p z * ℓ z w) * f (w, z) ∂ν ∂lam := by
    intro f hf
    have h1 : Measurable fun q : Z × W => ENNReal.ofReal (ℓ q.1 q.2) * f (q.2, q.1) :=
      hℓ.ennreal_ofReal.mul (hf.comp measurable_swap)
    have h2 : ∀ z, ∫⁻ w, f (w, z) ∂obs z = ∫⁻ w, ENNReal.ofReal (ℓ z w) * f (w, z) ∂lam := fun z => by
      rw [hobs z, lintegral_withDensity_eq_lintegral_mul _ (hℓz z).ennreal_ofReal (by fun_prop)]; rfl
    simp only [h2]
    rw [hπ, lintegral_withDensity_eq_lintegral_mul _ hp.ennreal_ofReal h1.lintegral_prod_right',
      lintegral_lintegral_swap]
    · refine lintegral_congr fun z => ?_
      simp only [Pi.mul_apply]
      have h1z : Measurable fun w => ENNReal.ofReal (ℓ z w) * f (w, z) := h1.comp measurable_prodMk_left
      rw [← lintegral_const_mul _ h1z]
      refine lintegral_congr fun w => ?_
      rw [← mul_assoc, ← ENNReal.ofReal_mul (hp0 z).le]
    · refine Measurable.aemeasurable ?_
      exact (((hp.comp measurable_snd).mul (hℓ.comp measurable_swap)).ennreal_ofReal).mul hf
  have hev : ∀ w, ∫⁻ z, ENNReal.ofReal (p z * ℓ z w) ∂ν = ENNReal.ofReal (evidence ν p ℓ w) := fun w =>
    (ofReal_integral_eq_lintegral_ofReal (hi w) (.of_forall fun z => (mul_pos (hp0 z) (hℓ0 z w)).le)).symm
  have hlaw : obs ∘ₘ π = lam.withDensity fun w => ENNReal.ofReal (evidence ν p ℓ w) := by
    refine Measure.ext_of_lintegral _ fun f hf => ?_
    rw [Measure.lintegral_bind obs.aemeasurable hf.aemeasurable, key (fun q => f q.1) (by fun_prop),
      lintegral_withDensity_eq_lintegral_mul _ hem.ennreal_ofReal hf]
    refine lintegral_congr fun w => ?_
    have hm : Measurable fun z => ENNReal.ofReal (p z * ℓ z w) := (hp.mul (hℓw w)).ennreal_ofReal
    refine (lintegral_mul_const (f w) hm).trans ?_
    rw [hev]; rfl
  refine ⟨hlaw, Measure.ext_of_lintegral _ fun f hf => ?_⟩
  rw [Measure.lintegral_compProd hf, lintegral_map hf measurable_swap,
    Measure.lintegral_compProd (f := fun q : Z × W => f q.swap) (hf.comp measurable_swap)]
  refine Eq.trans ?_ (key f hf).symm
  rw [hlaw, lintegral_withDensity_eq_lintegral_mul _ hem.ennreal_ofReal hf.lintegral_kernel_prod_right']
  refine lintegral_congr fun w => ?_
  have he := evidence_pos hp0 hℓ0 w (hi w)
  have hd : Measurable fun z => ENNReal.ofReal (p z * ℓ z w / evidence ν p ℓ w) :=
    ((hp.mul (hℓw w)).div_const _).ennreal_ofReal
  have hfw : Measurable fun z => f (w, z) := hf.comp measurable_prodMk_left
  simp only [Pi.mul_apply]
  rw [bayesPosterior_apply hp hℓ, lintegral_withDensity_eq_lintegral_mul _ hd hfw,
    ← lintegral_const_mul _ (hd.mul hfw)]
  refine lintegral_congr fun z => ?_
  simp only [Pi.mul_apply]
  rw [← mul_assoc, ← ENNReal.ofReal_mul he.le, mul_div_cancel₀ _ he.ne']

/-- The log-ratio to the posterior, split into the parts of the free energy. -/
theorem llr_bayesPosterior (hp : Measurable p) (hℓ : Measurable (Function.uncurry ℓ)) (hp0 : ∀ z, 0 < p z)
    (hℓ0 : ∀ z w, 0 < ℓ z w) (w : W) (he : 0 < evidence ν p ℓ w) (q : Measure Z) [SigmaFinite q]
    (hq : q ≪ ν) :
    llr q (bayesPosterior ν p ℓ w) =ᵐ[q] fun z =>
      llr q ν z - Real.log (p z) - Real.log (ℓ z w) + Real.log (evidence ν p ℓ w) := by
  have hℓw : Measurable fun z => ℓ z w := hℓ.comp measurable_prodMk_right
  have hpos : ∀ z, 0 < p z * ℓ z w / evidence ν p ℓ w := fun z => div_pos (mul_pos (hp0 z) (hℓ0 z w)) he
  have h := Measure.rnDeriv_withDensity_right q ν (f := fun z => ENNReal.ofReal (p z * ℓ z w / evidence ν p ℓ w))
    ((hp.mul hℓw).div_const _).ennreal_ofReal.aemeasurable
    (.of_forall fun z => (ENNReal.ofReal_pos.2 (hpos z)).ne') (.of_forall fun z => ENNReal.ofReal_ne_top)
  filter_upwards [hq.ae_le h, Measure.rnDeriv_pos hq, hq.ae_le (Measure.rnDeriv_lt_top q ν)] with z hz hp1 hp2
  have hpz : 0 < (q.rnDeriv ν z).toReal := ENNReal.toReal_pos hp1.ne' hp2.ne
  rw [llr, llr, bayesPosterior_apply hp hℓ, hz, ENNReal.toReal_mul, ENNReal.toReal_inv,
    ENNReal.toReal_ofReal (hpos z).le, Real.log_mul (inv_pos.2 (hpos z)).ne' hpz.ne', Real.log_inv,
    Real.log_div (mul_pos (hp0 z) (hℓ0 z w)).ne' he.ne', Real.log_mul (hp0 z).ne' (hℓ0 z w).ne']
  ring

variable (π : ProbabilityMeasure Z) (obs : Kernel Z W) [IsMarkovKernel obs]
  (inv : ProbabilityMeasure Z → Kernel W Z) [∀ π, IsMarkovKernel (inv π)] (π₀ : ProbabilityMeasure Unit)
  (w : W)

section Loss

variable [MeasurableSingletonClass Z]

omit [SigmaFinite ν] in
/-- The loss is mean prior energy plus mean likelihood energy minus entropy. -/
theorem scalarLoss_variationalGame_eq (h1 : Integrable (fun z => Real.log (p z)) (inv π w))
    (h2 : Integrable (fun z => Real.log (ℓ z w)) (inv π w)) :
    (variationalGame ν π p obs ℓ inv).scalarLoss π₀ w =
      ∫ z, -Real.log (p z) ∂inv π w + (∫ z, -Real.log (ℓ z w) ∂inv π w - shannonEntropy ν (inv π w)) :=
  congrArg (fun e : ℝ × ℝ => e.1 + e.2) (loss_pureGame_comp_priorGame π (fun z => -Real.log (p z)) obs inv
    (fun z w => -Real.log (ℓ z w)) (fun π w => shannonEntropy ν (inv π w)) π₀ w h1.neg h2.neg)

variable (hp : Measurable p) (hℓ : Measurable (Function.uncurry ℓ)) (hp0 : ∀ z, 0 < p z)
  (hℓ0 : ∀ z w, 0 < ℓ z w) (he : 0 < evidence ν p ℓ w) (hq : inv π w ≪ ν)
  (h1 : Integrable (fun z => Real.log (p z)) (inv π w)) (h2 : Integrable (fun z => Real.log (ℓ z w)) (inv π w))
  (h3 : Integrable (llr (inv π w) ν) (inv π w))
include hp hℓ hp0 hℓ0 he hq h1 h2 h3

/-- **The loss is the variational free energy**: the relative entropy of the inversion to the exact
posterior, minus the log-evidence. -/
theorem scalarLoss_variationalGame [IsProbabilityMeasure (bayesPosterior ν p ℓ w)] :
    (variationalGame ν π p obs ℓ inv).scalarLoss π₀ w =
      (klDiv (inv π w) (bayesPosterior ν p ℓ w)).toReal - Real.log (evidence ν p ℓ w) := by
  have hac : inv π w ≪ bayesPosterior ν p ℓ w := by
    rw [bayesPosterior_apply hp hℓ]
    exact hq.trans (withDensity_absolutelyContinuous'
      ((hp.mul (hℓ.comp measurable_prodMk_right)).div_const _).ennreal_ofReal.aemeasurable
      (.of_forall fun z => (ENNReal.ofReal_pos.2 (div_pos (mul_pos (hp0 z) (hℓ0 z w)) he)).ne'))
  have hs : ∫ z, llr (inv π w) ν z - Real.log (p z) - Real.log (ℓ z w) + Real.log (evidence ν p ℓ w) ∂inv π w =
      ∫ z, llr (inv π w) ν z ∂inv π w - ∫ z, Real.log (p z) ∂inv π w - ∫ z, Real.log (ℓ z w) ∂inv π w +
        Real.log (evidence ν p ℓ w) := by
    have e1 := integral_add ((h3.sub h1).sub h2) (integrable_const (μ := inv π w) (Real.log (evidence ν p ℓ w)))
    have e2 := integral_sub (h3.sub h1) h2
    have e3 := integral_sub h3 h1
    simp only [Pi.sub_apply, integral_const, probReal_univ, one_smul] at e1 e2 e3
    rw [e1, e2, e3]
  rw [scalarLoss_variationalGame_eq π obs inv π₀ w h1 h2, toReal_klDiv_of_measure_eq hac (by simp),
    integral_congr_ae (llr_bayesPosterior hp hℓ hp0 hℓ0 w he _ hq), hs, integral_neg, integral_neg,
    shannonEntropy]
  ring

/-- The loss bounds the negative log-evidence from above. -/
theorem neg_log_evidence_le_scalarLoss [IsProbabilityMeasure (bayesPosterior ν p ℓ w)] :
    -Real.log (evidence ν p ℓ w) ≤ (variationalGame ν π p obs ℓ inv).scalarLoss π₀ w := by
  rw [scalarLoss_variationalGame π obs inv π₀ w hp hℓ hp0 hℓ0 he hq h1 h2 h3]
  linarith [ENNReal.toReal_nonneg (a := klDiv (inv π w) (bayesPosterior ν p ℓ w))]

/-- The bound is attained by the exact posterior and by nothing else. -/
theorem scalarLoss_eq_neg_log_evidence_iff [IsProbabilityMeasure (bayesPosterior ν p ℓ w)] :
    (variationalGame ν π p obs ℓ inv).scalarLoss π₀ w = -Real.log (evidence ν p ℓ w) ↔
      inv π w = bayesPosterior ν p ℓ w := by
  have hac : inv π w ≪ bayesPosterior ν p ℓ w := by
    rw [bayesPosterior_apply hp hℓ]
    exact hq.trans (withDensity_absolutelyContinuous'
      ((hp.mul (hℓ.comp measurable_prodMk_right)).div_const _).ennreal_ofReal.aemeasurable
      (.of_forall fun z => (ENNReal.ofReal_pos.2 (div_pos (mul_pos (hp0 z) (hℓ0 z w)) he)).ne'))
  have hint : Integrable (llr (inv π w) (bayesPosterior ν p ℓ w)) (inv π w) :=
    (((h3.sub h1).sub h2).add (integrable_const _)).congr (llr_bayesPosterior hp hℓ hp0 hℓ0 w he _ hq).symm
  rw [scalarLoss_variationalGame π obs inv π₀ w hp hℓ hp0 hℓ0 he hq h1 h2 h3, sub_eq_neg_self,
    ENNReal.toReal_eq_zero_iff, or_iff_left (klDiv_ne_top hac hint), klDiv_eq_zero_iff]

end Loss

end

end Lenticulum
