import Lenticulum.StatisticalGame
import Lenticulum.ImplicitDiffusion

/-!
# The implicit diffusion learner as a statistical game

Vault note: `The Implicit Diffusion Factor as a Statistical Game`, §2. The learner is the composite of

* `priorGame`, from the one-point space: the prior law with energy `Φ`, the potential of the field;
* `clampGame`: the evidence `z₀` with energy `½ ∑ ρᵢ² (zᵢ - z₀ᵢ)²`, inverted by some kernel.

Both entropies are `0`. That is a choice: the Shannon entropy of a Dirac inversion is `-∞`
(`klDiv_dirac_eq_top`), so the loss below is a generalised free energy and not a bound on the evidence.
The observation kernel `obs` and the prior law stay parameters that the energies are not derived from.
`GaussianGame.lean` has the version with Shannon's entropy and all parts tied together.
Julia: `implicit_infer`, `implicit_energy` (`lib/VariationalDiffusion.jl/src`).
-/

open MeasureTheory ProbabilityTheory

namespace Lenticulum

section

variable {Z W : Type} [MeasurableSpace Z] [MeasurableSpace W]

/-- A prior as a game from the one-point space, with trivial inversion and entropy `0` (AutoBayes,
Remark 24). -/
noncomputable def priorGame (π : ProbabilityMeasure Z) (Φ : Z → ℝ) : Game Unit Z where
  Latent := Unit
  model := Kernel.const Unit ((π : Measure Z).map fun z => ((), z))
  markovModel := by
    have : IsProbabilityMeasure ((π : Measure Z).map fun z => ((), z)) := inferInstance
    infer_instance
  inv _ := Kernel.const Z (Measure.dirac ((), ()))
  E := ℝ
  energy _ z := Φ z
  entropy _ _ := 0
  scal := id

/-- An observation without latent space: any energy, any inversion, any entropy, `0` by default. -/
noncomputable def pureGame (obs : Kernel Z W) [IsMarkovKernel obs]
    (inv : ProbabilityMeasure Z → Kernel W Z) [∀ π, IsMarkovKernel (inv π)] (l : Z → W → ℝ)
    (H : ProbabilityMeasure Z → W → ℝ := fun _ _ => 0) : Game Z W where
  Latent := Unit
  model := obs.map fun w => ((), w)
  markovModel := Kernel.IsMarkovKernel.map _ (by fun_prop)
  inv π := (inv π).map fun z => (z, ())
  markovInv _ := Kernel.IsMarkovKernel.map _ (by fun_prop)
  E := ℝ
  energy p w := l p.1 w
  entropy := H
  scal := id

theorem push_priorGame (π : ProbabilityMeasure Z) (Φ : Z → ℝ) (π₀ : ProbabilityMeasure Unit) :
    (priorGame π Φ).push π₀ = π := by
  apply Subtype.ext
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  refine (BayesianLens.lintegral_push _ _ hf).trans ?_
  change ∫⁻ _, ∫⁻ q : Unit × Z, f q.2 ∂((π : Measure Z).map fun z => ((), z)) ∂(π₀ : Measure Unit) = _
  rw [lintegral_const, lintegral_map (by fun_prop) (by fun_prop)]
  simp

/-- The loss of prior and observation is the pair of the two mean energies under the inversion, the second
less the entropy. -/
theorem loss_pureGame_comp_priorGame [MeasurableSingletonClass Z] (π : ProbabilityMeasure Z) (Φ : Z → ℝ)
    (obs : Kernel Z W) [IsMarkovKernel obs]
    (inv : ProbabilityMeasure Z → Kernel W Z) [∀ π, IsMarkovKernel (inv π)] (l : Z → W → ℝ)
    (H : ProbabilityMeasure Z → W → ℝ) (π₀ : ProbabilityMeasure Unit) (w : W)
    (hΦ : Integrable Φ (inv π w)) (hl : Integrable (fun z => l z w) (inv π w)) :
    ((pureGame obs inv l H).comp (priorGame π Φ)).loss π₀ w =
      (∫ z, Φ z ∂inv π w, ∫ z, l z w ∂inv π w - H π w) := by
  have hp : (priorGame π Φ).push π₀ = π := push_priorGame π Φ π₀
  have hm : Measurable fun z : Z => (z, ()) := by fun_prop
  have hinv : ∀ π, (pureGame obs inv l H).inv π w = (inv π w).map fun z => (z, ()) := fun π =>
    Kernel.map_apply _ hm w
  have hem : MeasurableEmbedding fun z : Z => (z, ()) :=
    (MeasurableEquiv.prodPUnit.{_, 0} (α := Z)).symm.measurableEmbedding
  have h := Game.loss_comp (pureGame obs inv l H) (priorGame π Φ) π₀ w ?_ ?_ ?_
  · refine h.trans ?_
    rw [hp]
    refine Prod.ext ?_ ?_
    · change ∫ yb, vectorLoss _ _ _ yb.1 ∂(pureGame obs inv l H).inv π w = _
      rw [hinv]
      refine (hem.integral_map _).trans (integral_congr_ae (Filter.Eventually.of_forall fun z => ?_))
      change ∫ _, Φ z ∂(Measure.dirac ((), ())) - (0 : ℝ) = Φ z
      simp
    · change ∫ yb, l yb.1 w ∂(pureGame obs inv l H).inv π w - H π w = _
      rw [hinv]
      exact congrArg (· - H π w) (hem.integral_map _)
  · let e : (Z × Unit) × Unit × Unit ≃ᵐ Unit × Unit × Z × Unit :=
      { toFun := fun p => (p.2.1, p.2.2, p.1)
        invFun := fun p => (p.2.2, p.1, p.2.1)
        left_inv := fun _ => rfl
        right_inv := fun _ => rfl
        measurable_toFun := by simp only [Equiv.coe_fn_mk]; fun_prop
        measurable_invFun := by simp only [Equiv.coe_fn_symm_mk]; fun_prop }
    rw [Game.comp_inv_apply, hp, hinv]
    refine (e.measurableEmbedding.integrable_map_iff (g := fun p => Φ p.2.2.1)).2 ?_
    change Integrable (fun p : (Z × Unit) × Unit × Unit => Φ p.1.1)
      (((inv π w).map fun z => (z, ())) ⊗ₘ Kernel.const (Z × Unit) (Measure.dirac ((), ())))
    rw [Measure.compProd_const]
    exact (hem.integrable_map_iff (g := fun p : Z × Unit => Φ p.1) |>.2 hΦ).comp_fst _
  · rw [hp]
    change Integrable (fun yb : Z × Unit => l yb.1 w) ((pureGame obs inv l H).inv π w)
    rw [hinv]
    exact hem.integrable_map_iff.2 hl
  · exact integrable_const (0 : ℝ)

end

section Diffusion

variable {ι : Type} [Fintype ι]

/-- The learner as a game: the prior with energy `Φ`, then the clamp with precisions `ρ²`. -/
noncomputable def diffusionGame (π : ProbabilityMeasure (EuclideanSpace ℝ ι))
    (Φ : EuclideanSpace ℝ ι → ℝ) (ρ : ι → ℝ)
    (obs : Kernel (EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι)) [IsMarkovKernel obs]
    (inv : ProbabilityMeasure (EuclideanSpace ℝ ι) → Kernel (EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι))
    [∀ π, IsMarkovKernel (inv π)] : Game Unit (EuclideanSpace ℝ ι) :=
  (pureGame obs inv fun z z₀ => 1 / 2 * ∑ i, ρ i ^ 2 * (z i - z₀ i) ^ 2).comp (priorGame π Φ)

variable (π : ProbabilityMeasure (EuclideanSpace ℝ ι)) (Φ : EuclideanSpace ℝ ι → ℝ) (ρ : ι → ℝ)
  (obs : Kernel (EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι)) [IsMarkovKernel obs]
  (inv : ProbabilityMeasure (EuclideanSpace ℝ ι) → Kernel (EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι))
  [∀ π, IsMarkovKernel (inv π)] (π₀ : ProbabilityMeasure Unit) (z₀ : EuclideanSpace ℝ ι)

/-- The scalar loss is the mean of the query's energy under the inversion. -/
theorem scalarLoss_diffusionGame (hΦ : Integrable Φ (inv π z₀))
    (hc : Integrable (fun z => 1 / 2 * ∑ i, ρ i ^ 2 * (z i - z₀ i) ^ 2) (inv π z₀)) :
    (diffusionGame π Φ ρ obs inv).scalarLoss π₀ z₀ = ∫ z, queryEnergy Φ ρ z₀ z ∂inv π z₀ := by
  have h := loss_pureGame_comp_priorGame π Φ obs inv
    (fun z z₀ => 1 / 2 * ∑ i, ρ i ^ 2 * (z i - z₀ i) ^ 2) (fun _ _ => 0) π₀ z₀ hΦ hc
  rw [sub_zero] at h
  refine (congrArg (fun e : ℝ × ℝ => e.1 + e.2) h).trans ?_
  exact (integral_add hΦ hc).symm

variable (sol : ProbabilityMeasure (EuclideanSpace ℝ ι) → EuclideanSpace ℝ ι → EuclideanSpace ℝ ι)
  (hsol : ∀ π, Measurable (sol π))

/-- With the deterministic inversion `z₀ ↦ sol z₀` the loss is the energy at the answer. -/
theorem scalarLoss_diffusionGame_deterministic :
    (diffusionGame π Φ ρ obs fun π => Kernel.deterministic (sol π) (hsol π)).scalarLoss π₀ z₀ =
      queryEnergy Φ ρ z₀ (sol π z₀) := by
  rw [scalarLoss_diffusionGame]
  · rw [Kernel.deterministic_apply, integral_dirac]
  · rw [Kernel.deterministic_apply]; exact integrable_dirac eNorm_lt_top
  · rw [Kernel.deterministic_apply]; exact integrable_dirac eNorm_lt_top

variable {g : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι} {F : Set ι} {Φ ρ z₀}

/-- **The proximal inversion is optimal.** For a convex potential, no inversion that respects the
evidence on the clamped coordinates, random or not, has a smaller loss than the one returning the
answer. -/
theorem scalarLoss_prox_le (hconv : ConvexOn ℝ Set.univ Φ) (hg : ∀ z, HasGradientAt Φ (g z) z)
    (hans : IsAnswer g F ρ z₀ (sol π z₀))
    (hclamp : ∀ᵐ z ∂inv π z₀, IsClamped F z₀ z) (hΦ : Integrable Φ (inv π z₀))
    (hc : Integrable (fun z => 1 / 2 * ∑ i, ρ i ^ 2 * (z i - z₀ i) ^ 2) (inv π z₀)) :
    (diffusionGame π Φ ρ obs fun π => Kernel.deterministic (sol π) (hsol π)).scalarLoss π₀ z₀ ≤
      (diffusionGame π Φ ρ obs inv).scalarLoss π₀ z₀ := by
  rw [scalarLoss_diffusionGame_deterministic, scalarLoss_diffusionGame π Φ ρ obs inv π₀ z₀ hΦ hc]
  have h := integral_mono_ae (integrable_const (queryEnergy Φ ρ z₀ (sol π z₀))) (hΦ.add hc)
    (hclamp.mono fun z hz => isMinOn_of_isAnswer hconv (hg _) hans z hz)
  rw [integral_const, probReal_univ, one_smul] at h
  exact h

/-- **And it is the only optimal one** when every free coordinate is anchored: an inversion with the
same loss is the Dirac law at the answer. -/
theorem inv_eq_dirac_of_scalarLoss_le (hconv : ConvexOn ℝ Set.univ Φ)
    (hg : ∀ z, HasGradientAt Φ (g z) z) (hρ : ∀ i ∈ F, ρ i ≠ 0)
    (hans : IsAnswer g F ρ z₀ (sol π z₀))
    (hclamp : ∀ᵐ z ∂inv π z₀, IsClamped F z₀ z) (hΦ : Integrable Φ (inv π z₀))
    (hc : Integrable (fun z => 1 / 2 * ∑ i, ρ i ^ 2 * (z i - z₀ i) ^ 2) (inv π z₀))
    (hle : (diffusionGame π Φ ρ obs inv).scalarLoss π₀ z₀ ≤
      (diffusionGame π Φ ρ obs fun π => Kernel.deterministic (sol π) (hsol π)).scalarLoss π₀ z₀) :
    inv π z₀ = Measure.dirac (sol π z₀) := by
  rw [scalarLoss_diffusionGame_deterministic, scalarLoss_diffusionGame π Φ ρ obs inv π₀ z₀ hΦ hc]
    at hle
  set e := queryEnergy Φ ρ z₀ (sol π z₀)
  have hi : Integrable (queryEnergy Φ ρ z₀) (inv π z₀) := hΦ.add hc
  have h0 : 0 ≤ᵐ[inv π z₀] fun z => queryEnergy Φ ρ z₀ z - e :=
    hclamp.mono fun z hz => sub_nonneg.2 (isMinOn_of_isAnswer hconv (hg _) hans z hz)
  have hz : ∫ z, (queryEnergy Φ ρ z₀ z - e) ∂inv π z₀ = 0 := by
    refine le_antisymm ?_ (integral_nonneg_of_ae h0)
    rw [integral_sub hi (integrable_const _)]
    simpa using hle
  have hae := (integral_eq_zero_iff_of_nonneg_ae h0 (hi.sub (integrable_const _))).1 hz
  have hpt : ∀ᵐ z ∂inv π z₀, z = sol π z₀ := by
    filter_upwards [hae, hclamp] with z h1 h2
    have h3 := queryEnergy_add_le hconv (hg _) hans h2
    have h4 : queryEnergy Φ ρ z₀ z - e = 0 := h1
    have hn : ∀ i ∈ Finset.univ, 0 ≤ ρ i ^ 2 * (z i - sol π z₀ i) ^ 2 := fun i _ => by positivity
    have h5 : ∑ i, ρ i ^ 2 * (z i - sol π z₀ i) ^ 2 = 0 :=
      le_antisymm (by linarith) (Finset.sum_nonneg hn)
    ext i
    by_cases hi : i ∈ F
    · have := (Finset.sum_eq_zero_iff_of_nonneg hn).1 h5 i (Finset.mem_univ i)
      have := (mul_eq_zero.1 this).resolve_left (pow_ne_zero 2 (hρ i hi))
      linarith [pow_eq_zero_iff (two_ne_zero) |>.1 this]
    · rw [h2 i hi, hans.1 i hi]
  have := Measure.map_congr (mβ := inferInstance) (f := id) (g := fun _ => sol π z₀) hpt
  simpa [Measure.map_const] using this

end Diffusion

/-- The entropy of a Dirac inversion, relative to a law without atoms such as Lebesgue measure, is
`-∞`: its relative entropy is `∞`. -/
theorem klDiv_dirac_eq_top {Z : Type*} [MeasurableSpace Z] [MeasurableSingletonClass Z] (μ : Measure Z)
    [NullSingletonClass μ] (z : Z) : InformationTheory.klDiv (Measure.dirac z) μ = ⊤ := by
  refine InformationTheory.klDiv_of_not_ac fun h => ?_
  have := h (measure_singleton z)
  simp at this

end Lenticulum
