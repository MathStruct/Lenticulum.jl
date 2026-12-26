import Mathlib.MeasureTheory.Function.Jacobian
import Mathlib.Probability.Kernel.Composition.WithDensity
import Mathlib.Tactic

/-!
# When an energy on an embedding is a density on the data

An encoder `φ` maps data to an embedding, and `E` is an energy there. `boltz E` is `exp (-E)`. See `vault/Relation Learners/Energies on Embeddings.md`.

* `tracked_mass`, `tracked_law`: for an encoder that is differentiable and injective on `s` the density `exp (-E (φ x)) |det φ' x|` has the mass of the latent density on the image, and `φ`
  takes it to the latent law there. `conditional_mass`: for a query only the encoder of the free channel has to be tracked.
* `untracked_law`, `untracked_iff`: without the determinant the latent law is another one, unless `|det φ'|` is constant almost everywhere and the constant is not zero.
* `sheets_mass`: an encoder with several sheets counts a latent point once per sheet.
* `mass_eq_map`, `mass_top_of_bounded`, `mass_top_of_nuisance`: what `exp (-E (φ x))` weighs in general, and when it cannot be normalised: a bounded energy on infinitely much data, or
  coordinates that the encoder drops.
* `reference_mass`, `reference_fibres`: a reference law repairs this. It also decides the law along the fibres, which the energy does not change.
-/

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal

namespace Lenticulum.LatentDensity

/-- The weight `exp (-E)`. -/
noncomputable def boltz {Z : Type*} (E : Z → ℝ) (z : Z) : ℝ≥0∞ := ENNReal.ofReal (Real.exp (-E z))

theorem boltz_pos {Z : Type*} (E : Z → ℝ) (z : Z) : 0 < boltz E z := ENNReal.ofReal_pos.2 (Real.exp_pos _)

theorem boltz_ne_top {Z : Type*} (E : Z → ℝ) (z : Z) : boltz E z ≠ ∞ := ENNReal.ofReal_ne_top

theorem measurable_boltz {Z : Type*} [MeasurableSpace Z] {E : Z → ℝ} (hE : Measurable E) : Measurable (boltz E) := by unfold boltz; fun_prop

/-! ### Encoders between spaces of the same dimension -/

section Tracked

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V] [FiniteDimensional ℝ V] [MeasurableSpace V] [BorelSpace V] {μ : Measure V} [μ.IsAddHaarMeasure]
  {s : Set V} {φ : V → V} {φ' : V → V →L[ℝ] V}

/-- How much the encoder expands volume. -/
noncomputable def vol (φ' : V → V →L[ℝ] V) (x : V) : ℝ≥0∞ := ENNReal.ofReal |(φ' x).det|

/-- **The mass on the data is the latent mass of the image.** So the density with the determinant is proper exactly if the latent one is integrable where the data go. -/
theorem tracked_mass (hs : MeasurableSet s) (hφ : ∀ x ∈ s, HasFDerivWithinAt φ (φ' x) s x) (hi : InjOn φ s) (E : V → ℝ) :
    ∫⁻ x in s, vol φ' x * boltz E (φ x) ∂μ = ∫⁻ z in φ '' s, boltz E z ∂μ := (lintegral_image_eq_lintegral_abs_det_fderiv_mul μ hs hφ hi _).symm

/-- A proper latent energy is enough. -/
theorem tracked_mass_lt_top (hs : MeasurableSet s) (hφ : ∀ x ∈ s, HasFDerivWithinAt φ (φ' x) s x) (hi : InjOn φ s) {E : V → ℝ} (h : ∫⁻ z, boltz E z ∂μ < ∞) :
    ∫⁻ x in s, vol φ' x * boltz E (φ x) ∂μ < ∞ := (tracked_mass hs hφ hi E).trans_lt ((setLIntegral_le_lintegral _ _).trans_lt h)

/-- **The encoder takes it to the latent law**, restricted to the image. -/
theorem tracked_law (hs : MeasurableSet s) (hφ : ∀ x ∈ s, HasFDerivWithinAt φ (φ' x) s x) (hi : InjOn φ s) (hm : Measurable φ) {E : V → ℝ} (hE : Measurable E) :
    ((μ.restrict s).withDensity fun x => vol φ' x * boltz E (φ x)).map φ = (μ.restrict (φ '' s)).withDensity (boltz E) := by
  have hd : AEMeasurable (vol φ') (μ.restrict s) := aemeasurable_ofReal_abs_det_fderivWithin μ hs hφ
  have hb := measurable_boltz hE
  refine Measure.ext_of_lintegral _ fun g hg => ?_
  rw [lintegral_map hg hm, lintegral_withDensity_eq_lintegral_mul _ hb hg, lintegral_image_eq_lintegral_abs_det_fderiv_mul μ hs hφ hi]
  refine (lintegral_withDensity_eq_lintegral_mul₀ (hd.mul (hb.comp hm).aemeasurable) (hg.comp hm).aemeasurable).trans ?_
  exact lintegral_congr fun x => mul_assoc _ _ _

/-- **Without the determinant** the encoder leads to `exp (-E)` divided by the expansion at the data point `ψ z` behind `z`. -/
theorem untracked_law (hs : MeasurableSet s) (hφ : ∀ x ∈ s, HasFDerivWithinAt φ (φ' x) s x) (hi : InjOn φ s) (h0 : ∀ x ∈ s, (φ' x).det ≠ 0) {ψ : V → V} (hψ : ∀ x ∈ s, ψ (φ x) = x)
    (E : V → ℝ) {g : V → ℝ≥0∞} : ∫⁻ x in s, boltz E (φ x) * g (φ x) ∂μ = ∫⁻ z in φ '' s, boltz E z / vol φ' (ψ z) * g z ∂μ := by
  rw [lintegral_image_eq_lintegral_abs_det_fderiv_mul μ hs hφ hi]
  refine setLIntegral_congr_fun hs fun x hx => ?_
  have h1 : vol φ' x ≠ 0 := (ENNReal.ofReal_pos.2 (abs_pos.2 (h0 x hx))).ne'
  have h2 : vol φ' x ≠ ∞ := ENNReal.ofReal_ne_top
  change _ = vol φ' x * _
  simp only [hψ x hx]
  rw [← mul_assoc, ENNReal.mul_div_cancel h1 h2]

/-- **The determinant can be left out exactly if it is constant** almost everywhere: only then the two densities are proportional. For `c = 0` the tracked law is zero. -/
theorem untracked_iff (hs : MeasurableSet s) (hφ : ∀ x ∈ s, HasFDerivWithinAt φ (φ' x) s x) (hm : Measurable φ) {E : V → ℝ} (hE : Measurable E) (c : ℝ≥0∞) :
    ((μ.restrict s).withDensity fun x => vol φ' x * boltz E (φ x)) = c • (μ.restrict s).withDensity (fun x => boltz E (φ x)) ↔ ∀ᵐ x ∂μ.restrict s, vol φ' x = c := by
  have hd : AEMeasurable (vol φ') (μ.restrict s) := aemeasurable_ofReal_abs_det_fderivWithin μ hs hφ
  have hb : Measurable fun x => boltz E (φ x) := (measurable_boltz hE).comp hm
  rw [← withDensity_smul c hb]
  refine (withDensity_eq_iff_of_sigmaFinite (hd.mul hb.aemeasurable) (hb.const_smul c).aemeasurable).trans ?_
  refine Filter.eventually_congr (Filter.Eventually.of_forall fun x => ?_)
  exact ENNReal.mul_left_inj (boltz_pos E _).ne' (boltz_ne_top E _)

/-- **A query tracks the free channel only**: for an energy of two embeddings and a given `x`, the density of `y` needs the determinant of the encoder `ψ` of `y`, not that of `x`. -/
theorem conditional_mass {X W : Type*} {ψ : V → V} {ψ' : V → V →L[ℝ] V} (hs : MeasurableSet s) (hψ : ∀ y ∈ s, HasFDerivWithinAt ψ (ψ' y) s y) (hi : InjOn ψ s) (χ : X → W)
    (E : W → V → ℝ) (x : X) : ∫⁻ y in s, vol ψ' y * boltz (E (χ x)) (ψ y) ∂μ = ∫⁻ z in ψ '' s, boltz (E (χ x)) z ∂μ := tracked_mass hs hψ hi _

/-- **Several sheets**: if the encoder is injective on each of finitely many disjoint parts, a latent point is counted once for every part whose image contains it. -/
theorem sheets_mass {ι : Type*} (t : Finset ι) {S : ι → Set V} (hS : ∀ i ∈ t, MeasurableSet (S i)) (hd : (t : Set ι).PairwiseDisjoint S)
    (hφ : ∀ i ∈ t, ∀ x ∈ S i, HasFDerivWithinAt φ (φ' x) (S i) x) (hi : ∀ i ∈ t, InjOn φ (S i)) (E : V → ℝ) :
    ∫⁻ x in ⋃ i ∈ t, S i, vol φ' x * boltz E (φ x) ∂μ = ∑ i ∈ t, ∫⁻ z in φ '' S i, boltz E z ∂μ := by
  rw [lintegral_biUnion_finset hd hS]
  exact Finset.sum_congr rfl fun i h => tracked_mass (hS i h) (hφ i h) (hi i h) E

end Tracked

/-! ### Encoders in general -/

section General

variable {X Z N : Type*} [MeasurableSpace X] [MeasurableSpace Z] [MeasurableSpace N]

/-- **What `exp (-E ∘ φ)` weighs**: the latent weight against the volume `μ.map φ` of the fibres, and not against the volume of the embedding. -/
theorem mass_eq_map (μ : Measure X) {φ : X → Z} (hφ : Measurable φ) {E : Z → ℝ} (hE : Measurable E) : ∫⁻ x, boltz E (φ x) ∂μ = ∫⁻ z, boltz E z ∂μ.map φ :=
  (lintegral_map (measurable_boltz hE) hφ).symm

omit [MeasurableSpace Z] in
/-- **A bounded energy on infinitely much data is improper**, whatever the encoder is. This is the case for a constant encoder, and for a continuous energy on embeddings that are
normalised to a sphere of finite dimension. -/
theorem mass_top_of_bounded {μ : Measure X} {φ : X → Z} {E : Z → ℝ} {B : ℝ} (hB : ∀ x, E (φ x) ≤ B) (hμ : μ univ = ∞) : ∫⁻ x, boltz E (φ x) ∂μ = ∞ := by
  refine top_le_iff.1 ?_
  calc ∞ = ∫⁻ _, ENNReal.ofReal (Real.exp (-B)) ∂μ := by rw [lintegral_const, hμ, ENNReal.mul_top (ENNReal.ofReal_pos.2 (Real.exp_pos _)).ne']
    _ ≤ _ := lintegral_mono fun x => ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 (neg_le_neg (hB x)))

/-- **Coordinates that the encoder drops** make it improper as well, if there is infinitely much of them. -/
theorem mass_top_of_nuisance (ν : Measure Z) (ρ : Measure N) [SFinite ρ] (hν : ν ≠ 0) (hρ : ρ univ = ∞) {E : Z → ℝ} (hE : Measurable E) : ∫⁻ p : Z × N, boltz E p.1 ∂ν.prod ρ = ∞ := by
  refine (lintegral_prod _ ((measurable_boltz hE).comp measurable_fst).aemeasurable).trans ?_
  have h : ∀ z, ∫⁻ _ : N, boltz E z ∂ρ = ∞ := fun z => by rw [lintegral_const, hρ, ENNReal.mul_top (boltz_pos E z).ne']
  simp only [Function.comp_apply, h]
  rw [lintegral_const, ENNReal.top_mul (Measure.measure_univ_ne_zero.2 hν)]

/-- **A reference law repairs it**: against a probability law `π` on the data every measurable energy that is bounded below is proper, with any measurable encoder. -/
theorem reference_mass (π : Measure X) [IsProbabilityMeasure π] {φ : X → Z} (hφ : Measurable φ) {E : Z → ℝ} (hE : Measurable E) {b : ℝ} (hb : ∀ x, b ≤ E (φ x)) :
    0 < ∫⁻ x, boltz E (φ x) ∂π ∧ ∫⁻ x, boltz E (φ x) ∂π ≤ ENNReal.ofReal (Real.exp (-b)) := by
  constructor
  · refine (lintegral_pos_iff_support ((measurable_boltz hE).comp hφ)).2 ?_
    rw [show Function.support (boltz E ∘ φ) = univ from eq_univ_of_forall fun x => (boltz_pos E _).ne', measure_univ]
    exact one_pos
  · calc _ ≤ ∫⁻ _, ENNReal.ofReal (Real.exp (-b)) ∂π := lintegral_mono fun x => ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 (neg_le_neg (hb x)))
      _ = _ := by rw [lintegral_const, measure_univ, mul_one]

/-- **The fibres are those of the reference**: for a reference with the latent law `m` and the laws `κ` along the fibres the energy changes `m` only. -/
theorem reference_fibres (m : Measure Z) [SFinite m] (κ : Kernel Z N) [IsMarkovKernel κ] {E : Z → ℝ} (hE : Measurable E) :
    ((m ⊗ₘ κ).withDensity fun p => boltz E p.1) = m.withDensity (boltz E) ⊗ₘ κ := (Measure.withDensity_compProd (measurable_boltz hE)).symm

end General

end Lenticulum.LatentDensity
