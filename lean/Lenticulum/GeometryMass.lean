import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Analysis.Calculus.ContDiff.Polynomial
import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.SpecialFunctions.Gaussian.FourierTransform
import Mathlib.LinearAlgebra.Lagrange
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.MeasureTheory.Measure.Haar.InnerProductSpace
import Mathlib.MeasureTheory.Measure.Lebesgue.EqHaar
import Mathlib.Tactic

/-!
# Geometry and mass, I: regular roots

Vault note: `Relation Learners/Geometry and Mass of a Relation`. An energy `‖r‖² / (2 σ²)` with a density `f = exp (-U)` puts mass near the zero set of the residual `r`.
This file has as many equations as unknowns (a query whose free part is determined up to finitely many answers), so the zero set is a finite set of roots.

* `tendsto_root`, `tendsto_mass`, `tendsto_share`: as the width goes to zero, a regular root `c` gets the weight `f c / |det (r' c)|`. `tendsto_corrected`: with the determinant
  in the energy it gets the weight that one asks for.
* `Regular.gauge`, `tendsto_mass_gauge`, `shares_eq_iff`, `exists_factor`: a factor of the residual keeps the roots and divides the weights; the shares survive exactly if its
  determinant is the same at all roots, and any positive weights can be reached.
* `energy_gauge`, `energy_precision`: a factor of the residual and one of the precision are the same freedom.
* `hasFDerivAt_energy`, `stationary_across_iff`, `ridge_shift`: on the zero set the slope of the energy is that of `U`, so a slope across the relation moves the ridge.
* `mass_reparam`, `weight_reparam`, `mode_moves`: other coordinates of the state change no mass, but they can move a mode.

`GeometryMassFibres.lean` has relations of positive dimension, `GeometryMassSingular.lean` singular roots and crossings.
-/

open MeasureTheory Filter Set Metric Module
open scoped Topology InnerProductSpace ENNReal

namespace Lenticulum.GeometryMass

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] [FiniteDimensional ℝ V] [MeasurableSpace V] [BorelSpace V]

/-- The Gaussian weight of a scaled residual. -/
noncomputable def gauss {W : Type*} [Norm W] (w : W) : ℝ := Real.exp (-(1 / 2) * ‖w‖ ^ 2)

theorem gauss_pos {W : Type*} [Norm W] (w : W) : 0 < gauss w := Real.exp_pos _

theorem gauss_le_one {W : Type*} [NormedAddCommGroup W] (w : W) : gauss w ≤ 1 := by
  unfold gauss
  exact Real.exp_le_one_iff.2 (by nlinarith [sq_nonneg ‖w‖])

theorem continuous_gauss {W : Type*} [NormedAddCommGroup W] : Continuous (gauss : W → ℝ) := by unfold gauss; fun_prop

theorem gauss_anti {W W' : Type*} [NormedAddCommGroup W] [NormedAddCommGroup W'] {w : W} {w' : W'} (h : ‖w‖ ≤ ‖w'‖) : gauss w' ≤ gauss w := by
  unfold gauss
  refine Real.exp_le_exp.2 ?_
  nlinarith [pow_le_pow_left₀ (norm_nonneg w) h 2]

theorem integrable_exp_sq {b : ℝ} (hb : 0 < b) : Integrable fun v : V => Real.exp (-b * ‖v‖ ^ 2) := by
  by_contra h
  have h1 := GaussianFourier.integral_rexp_neg_mul_sq_norm (V := V) hb
  rw [integral_undef h] at h1
  exact (Real.rpow_pos_of_pos (div_pos Real.pi_pos hb) _).ne h1

theorem integrable_gauss : Integrable (gauss : V → ℝ) := integrable_exp_sq (by norm_num)

variable (V) in
/-- `∫ exp (-‖v‖² / 2)`. -/
noncomputable def total : ℝ := ∫ v : V, gauss v

variable (V) in
theorem total_eq : total V = (2 * Real.pi) ^ (finrank ℝ V / 2 : ℝ) := by
  have h := GaussianFourier.integral_rexp_neg_mul_sq_norm (V := V) (b := 1 / 2) (by norm_num)
  unfold total gauss
  rw [h]
  congr 1
  ring

variable (V) in
theorem total_pos : 0 < total V := by rw [total_eq]; positivity

/-- A linear map divides the volume by its determinant. -/
theorem integral_gauss_comp {A : V →L[ℝ] V} (hA : A.det ≠ 0) : ∫ t, gauss (A t) = total V / |A.det| := by
  have h := Measure.map_linearMap_addHaar_eq_smul_addHaar (volume : Measure V) (f := (A : V →ₗ[ℝ] V)) hA
  have h1 : ∫ v, gauss v ∂(Measure.map (A : V →ₗ[ℝ] V) volume) = ∫ t, gauss (A t) :=
    integral_map A.continuous.aemeasurable continuous_gauss.aestronglyMeasurable
  rw [← h1, h, integral_smul_measure, ENNReal.toReal_ofReal (abs_nonneg _), smul_eq_mul, abs_inv, total, inv_mul_eq_div]

/-! ### The limit at one regular root -/

/-- The mass that the energy `‖r‖² / (2 σ²)` with the density `f` gives to `S`, scaled by `σ` to the power of the number of equations. -/
noncomputable def mass (r : V → V) (f : V → ℝ) (S : Set V) (σ : ℝ) : ℝ := (σ ^ finrank ℝ V)⁻¹ * ∫ x in S, gauss (σ⁻¹ • r x) * f x

/-- The root in the coordinates `x = c + σ t`. -/
theorem mass_eq {r : V → V} {f : V → ℝ} {S : Set V} (hS : MeasurableSet S) (c : V) {σ : ℝ} (hσ : 0 < σ) :
    mass r f S σ = ∫ t, S.indicator (fun x => gauss (σ⁻¹ • r x) * f x) (c + σ • t) := by
  have h := Measure.integral_comp_smul (volume : Measure V) (fun y => S.indicator (fun x => gauss (σ⁻¹ • r x) * f x) (c + y)) σ
  rw [h, integral_add_left_eq_self (fun y => S.indicator (fun x => gauss (σ⁻¹ • r x) * f x) y) c, integral_indicator hS, mass,
    abs_of_pos (inv_pos.2 (pow_pos hσ _)), smul_eq_mul]

omit [FiniteDimensional ℝ V] [MeasurableSpace V] [BorelSpace V] in
theorem indicator_bound {r : V → V} {f : V → ℝ} {S : Set V} {c : V} {κ C : ℝ} (hκ : 0 < κ) (hr : ∀ x ∈ S, κ * ‖x - c‖ ≤ ‖r x‖) (hf : ∀ x ∈ S, |f x| ≤ C)
    (hC : 0 ≤ C) {σ : ℝ} (hσ : 0 < σ) (t : V) :
    ‖S.indicator (fun x => gauss (σ⁻¹ • r x) * f x) (c + σ • t)‖ ≤ Real.exp (-(κ ^ 2 / 2) * ‖t‖ ^ 2) * C := by
  by_cases h : c + σ • t ∈ S
  · rw [indicator_of_mem h, norm_mul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_pos (gauss_pos _)]
    refine mul_le_mul ?_ (hf _ h) (abs_nonneg _) (Real.exp_pos _).le
    have h1 := hr _ h
    rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_pos hσ] at h1
    have h2 : κ * ‖t‖ ≤ ‖σ⁻¹ • r (c + σ • t)‖ := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.2 hσ), ← div_eq_inv_mul, le_div_iff₀ hσ]
      linarith
    unfold gauss
    refine Real.exp_le_exp.2 ?_
    nlinarith [pow_le_pow_left₀ (by positivity) h2 2]
  · rw [indicator_of_notMem h, norm_zero]
    positivity

omit [FiniteDimensional ℝ V] [MeasurableSpace V] [BorelSpace V] in
/-- At a regular root the scaled integrand tends to that of the linearised residual. -/
theorem indicator_tendsto {r : V → V} {f : V → ℝ} {S : Set V} {c : V} {A : V →L[ℝ] V} (h0 : r c = 0) (hA : HasFDerivAt r A c) (hS : S ∈ 𝓝 c)
    (hf : ContinuousAt f c) (t : V) :
    Tendsto (fun σ : ℝ => S.indicator (fun x => gauss (σ⁻¹ • r x) * f x) (c + σ • t)) (𝓝[>] 0) (𝓝 (gauss (A t) * f c)) := by
  have h1 : Tendsto (fun σ : ℝ => c + σ • t) (𝓝[>] 0) (𝓝 c) := by
    have : Tendsto (fun σ : ℝ => c + σ • t) (𝓝 0) (𝓝 (c + (0 : ℝ) • t)) := by
      exact (Continuous.tendsto (by fun_prop) 0)
    rw [zero_smul, add_zero] at this
    exact this.mono_left nhdsWithin_le_nhds
  have h2 : HasDerivAt (fun σ : ℝ => c + σ • t) t 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const t).const_add c
  have h3 : HasDerivAt (fun σ : ℝ => r (c + σ • t)) (A t) 0 := by
    have hA' : HasFDerivAt r A (c + (0 : ℝ) • t) := by simpa using hA
    exact hA'.comp_hasDerivAt (0 : ℝ) h2
  have h4 : Tendsto (fun σ : ℝ => σ⁻¹ • r (c + σ • t)) (𝓝[>] 0) (𝓝 (A t)) := by
    have := (hasDerivAt_iff_tendsto_slope_zero.1 h3).mono_left (nhdsWithin_mono 0 (fun x hx => ne_of_gt hx : Ioi (0 : ℝ) ⊆ {0}ᶜ))
    simpa [h0] using this
  refine (((continuous_gauss.tendsto _).comp h4).mul (hf.tendsto.comp h1)).congr' ?_
  filter_upwards [h1.eventually_mem hS] with σ hσ
  rw [indicator_of_mem hσ]
  rfl

theorem measurable_scaled {W : Type*} [NormedAddCommGroup W] [NormedSpace ℝ W] {r : V → W} {f : V → ℝ} {S : Set V} (hr : AEStronglyMeasurable r (volume.restrict S))
    (hf : AEStronglyMeasurable f (volume.restrict S)) (σ : ℝ) : AEStronglyMeasurable (fun x => gauss (σ⁻¹ • r x) * f x) (volume.restrict S) :=
  (continuous_gauss.comp_aestronglyMeasurable (hr.const_smul _)).mul hf

theorem measurable_shifted {F : V → ℝ} (hF : AEStronglyMeasurable F volume) (c : V) {σ : ℝ} (hσ : 0 < σ) :
    AEStronglyMeasurable (fun t => F (c + σ • t)) volume := by
  refine hF.comp_quasiMeasurePreserving ((measurePreserving_add_left volume c).quasiMeasurePreserving.comp ⟨by fun_prop, ?_⟩)
  rw [Measure.map_addHaar_smul volume hσ.ne']
  exact Measure.smul_absolutelyContinuous

/-- **One regular root** gets the mass `f c / |det A|`, times the constant of the Gaussian, as the width goes to zero. `S` is any neighbourhood on which the residual
grows linearly. -/
theorem tendsto_root {r : V → V} {f : V → ℝ} {S : Set V} {c : V} {A : V →L[ℝ] V} {κ C : ℝ} (hS : MeasurableSet S) (hc : S ∈ 𝓝 c) (h0 : r c = 0)
    (hA : HasFDerivAt r A c) (hd : A.det ≠ 0) (hκ : 0 < κ) (hr : ∀ x ∈ S, κ * ‖x - c‖ ≤ ‖r x‖) (hrm : AEStronglyMeasurable r (volume.restrict S))
    (hfm : AEStronglyMeasurable f (volume.restrict S)) (hf : ContinuousAt f c) (hC : ∀ x ∈ S, |f x| ≤ C) :
    Tendsto (mass r f S) (𝓝[>] 0) (𝓝 (total V * (f c / |A.det|))) := by
  have hC0 : 0 ≤ C := (abs_nonneg _).trans (hC c (mem_of_mem_nhds hc))
  have h1 : total V * (f c / |A.det|) = ∫ t, gauss (A t) * f c := by rw [integral_mul_const, integral_gauss_comp hd]; ring
  rw [h1]
  have h2 : Tendsto (fun σ : ℝ => ∫ t, S.indicator (fun x => gauss (σ⁻¹ • r x) * f x) (c + σ • t)) (𝓝[>] 0) (𝓝 (∫ t, gauss (A t) * f c)) := by
    refine tendsto_integral_filter_of_dominated_convergence (fun t => Real.exp (-(κ ^ 2 / 2) * ‖t‖ ^ 2) * C) ?_ ?_ ?_ ?_
    · filter_upwards [self_mem_nhdsWithin] with σ hσ
      exact measurable_shifted ((aestronglyMeasurable_indicator_iff hS).2 (measurable_scaled hrm hfm σ)) c hσ
    · filter_upwards [self_mem_nhdsWithin] with σ hσ
      exact Eventually.of_forall fun t => indicator_bound hκ hr hC hC0 hσ t
    · exact (integrable_exp_sq (by positivity)).mul_const C
    · exact Eventually.of_forall fun t => indicator_tendsto h0 hA hc hf t
  refine h2.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with σ hσ
  exact (mass_eq hS c hσ).symm

omit [MeasurableSpace V] [BorelSpace V] in
/-- A regular root has a neighbourhood on which the residual grows linearly. -/
theorem exists_linear_growth {r : V → V} {c : V} {A : V →L[ℝ] V} (h0 : r c = 0) (hA : HasFDerivAt r A c) (hd : A.det ≠ 0) :
    ∃ κ > 0, ∀ᶠ x in 𝓝 c, κ * ‖x - c‖ ≤ ‖r x‖ := by
  have hinj : Function.Injective A := by
    have : LinearMap.ker (A : V →ₗ[ℝ] V) = ⊥ := by
      by_contra h
      exact hd (LinearMap.det_eq_zero_iff_ker_ne_bot.2 h)
    exact LinearMap.ker_eq_bot.1 this
  obtain ⟨K, hK, hK'⟩ := A.toLinearMap.exists_antilipschitzWith (LinearMap.ker_eq_bot.2 hinj)
  have hK0 : (0 : ℝ) < K := by exact_mod_cast hK
  refine ⟨(2 * K : ℝ)⁻¹, by positivity, ?_⟩
  have h1 := (hasFDerivAt_iff_isLittleO.1 hA).def (show (0 : ℝ) < (2 * K : ℝ)⁻¹ by positivity)
  filter_upwards [h1] with x hx
  rw [h0, sub_zero] at hx
  have h2 : ‖x - c‖ ≤ K * ‖A (x - c)‖ := by
    have := hK'.le_mul_dist (x - c) 0
    rwa [map_zero, dist_zero_right, dist_zero_right] at this
  have h3 : ‖A (x - c)‖ ≤ ‖r x‖ + ‖r x - A (x - c)‖ := by
    have := norm_sub_le (r x) (r x - A (x - c))
    rwa [sub_sub_cancel] at this
  have h4 : (K : ℝ)⁻¹ * ‖x - c‖ ≤ ‖A (x - c)‖ := by rw [inv_mul_le_iff₀ hK0]; exact h2
  rw [mul_inv] at hx ⊢
  linarith

/-! ### Several roots -/

/-- Away from the roots the mass vanishes. -/
theorem tendsto_away {r : V → V} {f : V → ℝ} {S : Set V} {δ : ℝ} (hδ : 0 < δ) (hS : MeasurableSet S) (hr : ∀ x ∈ S, δ ≤ ‖r x‖)
    (hi : IntegrableOn f S) : Tendsto (mass r f S) (𝓝[>] 0) (𝓝 0) := by
  have h1 : Tendsto (fun σ : ℝ => (σ ^ finrank ℝ V)⁻¹ * Real.exp (-(δ ^ 2 / 2) * σ⁻¹ ^ 2)) (𝓝[>] 0) (𝓝 0) := by
    have h2 : Tendsto (fun s : ℝ => s ^ finrank ℝ V * Real.exp (-(δ ^ 2 / 2) * s ^ 2)) atTop (𝓝 0) := by
      have := rpow_mul_exp_neg_mul_sq_isLittleO_exp_neg (b := δ ^ 2 / 2) (by positivity) (finrank ℝ V : ℝ)
      have h3 := this.trans_tendsto (Real.tendsto_exp_atBot.comp (tendsto_id.const_mul_atTop_of_neg (by norm_num : (-(1 / 2) : ℝ) < 0)))
      refine h3.congr fun s => ?_
      rw [Real.rpow_natCast]
    refine (h2.comp tendsto_inv_nhdsGT_zero).congr fun σ => ?_
    simp only [Function.comp, inv_pow]
  have h2 : Tendsto (fun σ : ℝ => (σ ^ finrank ℝ V)⁻¹ * Real.exp (-(δ ^ 2 / 2) * σ⁻¹ ^ 2) * ∫ x in S, |f x|) (𝓝[>] 0) (𝓝 0) := by
    simpa using h1.mul_const (∫ x in S, |f x|)
  refine squeeze_zero_norm' ?_ h2
  filter_upwards [self_mem_nhdsWithin] with σ hσ
  have hσ' : (0 : ℝ) < σ := hσ
  rw [mass, norm_mul, Real.norm_eq_abs, abs_of_pos (inv_pos.2 (pow_pos hσ' _)), mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  rw [← integral_const_mul]
  refine norm_integral_le_of_norm_le (hi.abs.const_mul _) ?_
  refine (ae_restrict_iff' hS).2 (Eventually.of_forall fun x hx => ?_)
  rw [norm_mul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_pos (gauss_pos _)]
  refine mul_le_mul_of_nonneg_right ?_ (abs_nonneg _)
  unfold gauss
  refine Real.exp_le_exp.2 ?_
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.2 hσ'), mul_pow]
  have h3 := pow_le_pow_left₀ hδ.le (hr x hx) 2
  have h4 : 0 ≤ σ⁻¹ ^ 2 := sq_nonneg _
  nlinarith [mul_le_mul_of_nonneg_left h3 h4]

theorem integrableOn_scaled {r : V → V} {f : V → ℝ} {S : Set V} (hr : AEStronglyMeasurable r (volume.restrict S)) (hi : IntegrableOn f S)
    (σ : ℝ) : IntegrableOn (fun x => gauss (σ⁻¹ • r x) * f x) S := by
  refine Integrable.mono' hi.abs (measurable_scaled hr hi.aestronglyMeasurable σ) (Eventually.of_forall fun x => ?_)
  rw [norm_mul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_pos (gauss_pos _)]
  exact mul_le_of_le_one_left (abs_nonneg _) (gauss_le_one _)

/-- The regular roots of `r` in `K` are the points of `s`, all of them inside `K`, and `A c` is the derivative at the root `c`. -/
structure Regular (r : V → V) (A : V → V →L[ℝ] V) (K : Set V) (s : Finset V) : Prop where
  compact : IsCompact K
  continuousOn : ContinuousOn r K
  zeros : ∀ x ∈ K, r x = 0 ↔ x ∈ s
  interior : ∀ c ∈ s, K ∈ 𝓝 c
  deriv : ∀ c ∈ s, HasFDerivAt r (A c) c
  det : ∀ c ∈ s, (A c).det ≠ 0

/-- **The volume correction at regular roots**: as the width goes to zero, the root `c` gets the weight `f c / |det (A c)|`. -/
theorem tendsto_mass {r : V → V} {A : V → V →L[ℝ] V} {K : Set V} {s : Finset V} (h : Regular r A K s) {f : V → ℝ} (hf : ContinuousOn f K) :
    Tendsto (mass r f K) (𝓝[>] 0) (𝓝 (total V * ∑ c ∈ s, f c / |(A c).det|)) := by
  have hi : IntegrableOn f K := hf.integrableOn_compact h.compact
  obtain ⟨C, hC⟩ := h.compact.exists_bound_of_continuousOn hf
  have hKm := h.compact.measurableSet
  have hrm : AEStronglyMeasurable r (volume.restrict K) := h.continuousOn.aestronglyMeasurable hKm
  -- a ball around each root, in `K`, with linear growth
  have hloc : ∀ c ∈ s, ∃ κ > 0, ∃ ρ > 0, ball c ρ ⊆ K ∧ ∀ x ∈ ball c ρ, κ * ‖x - c‖ ≤ ‖r x‖ := fun c hc => by
    have h0 : r c = 0 := (h.zeros c (mem_of_mem_nhds (h.interior c hc))).2 hc
    obtain ⟨κ, hκ, h1⟩ := exists_linear_growth h0 (h.deriv c hc) (h.det c hc)
    obtain ⟨ρ, hρ, h2⟩ := Metric.mem_nhds_iff.1 (inter_mem (h.interior c hc) h1)
    exact ⟨κ, hκ, ρ, hρ, fun x hx => (h2 hx).1, fun x hx => (h2 hx).2⟩
  choose! κ hκ ρ hρ hρK hgrow using hloc
  have hzero : ∀ c ∈ s, r c = 0 := fun c hc => (h.zeros c (mem_of_mem_nhds (h.interior c hc))).2 hc
  -- no other root in the ball, so the balls of half the radius are disjoint
  have hone : ∀ a ∈ s, ∀ b ∈ s, dist b a < ρ a → a = b := fun a ha b hb hab => by
    have h1 := hgrow a ha b hab
    rw [hzero b hb, norm_zero] at h1
    have h2 : ‖b - a‖ ≤ 0 := nonpos_of_mul_nonpos_right h1 (hκ a ha)
    exact (sub_eq_zero.1 (norm_le_zero_iff.1 h2)).symm
  set B : V → Set V := fun c => ball c (ρ c / 2) with hB
  have hBρ : ∀ c ∈ s, B c ⊆ ball c (ρ c) := fun c hc => ball_subset_ball (by linarith [hρ c hc])
  have hdisj : (s : Set V).PairwiseDisjoint B := fun a ha b hb hab => by
    refine Set.disjoint_left.2 fun x hxa hxb => hab ?_
    have h1 : dist b a < ρ a / 2 + ρ b / 2 := by
      have := dist_triangle_left b a x
      have hxa' : dist x a < ρ a / 2 := hxa
      have hxb' : dist x b < ρ b / 2 := hxb
      linarith
    rcases le_total (ρ a) (ρ b) with h2 | h2
    · exact (hone b hb a ha (by rw [dist_comm]; linarith)).symm
    · exact hone a ha b hb (by linarith)
  set T := K \ ⋃ c ∈ s, B c with hT
  have hBm : MeasurableSet (⋃ c ∈ s, B c) := Finset.measurableSet_biUnion _ fun c _ => measurableSet_ball
  have hBK : ⋃ c ∈ s, B c ⊆ K := iUnion₂_subset fun c hc => (hBρ c hc).trans (hρK c hc)
  have hsplit : ∀ σ, mass r f K σ = ∑ c ∈ s, mass r f (B c) σ + mass r f T σ := fun σ => by
    have hint := integrableOn_scaled hrm hi σ
    have h1 := integral_inter_add_sdiff (s := K) hBm hint
    rw [inter_eq_self_of_subset_right hBK, integral_biUnion_finset s (fun c _ => measurableSet_ball) hdisj
      (fun c hc => hint.mono_set ((hBρ c hc).trans (hρK c hc)))] at h1
    simp only [mass]
    rw [← h1, mul_add, Finset.mul_sum]
  have hfar : Tendsto (mass r f T) (𝓝[>] 0) (𝓝 0) := by
    have hTc : IsCompact T := h.compact.diff (isOpen_biUnion fun c _ => isOpen_ball)
    have hTK : T ⊆ K := sdiff_subset
    rcases T.eq_empty_or_nonempty with h1 | h1
    · have : mass r f T = fun _ => 0 := by ext σ; simp [mass, h1]
      rw [this]
      exact tendsto_const_nhds
    · obtain ⟨x₀, hx₀, hmin⟩ := hTc.exists_isMinOn h1 (h.continuousOn.mono hTK).norm
      have hpos : 0 < ‖r x₀‖ := norm_pos_iff.2 fun h2 =>
        hx₀.2 (mem_iUnion₂.2 ⟨x₀, (h.zeros x₀ hx₀.1).1 h2, mem_ball_self (by linarith [hρ x₀ ((h.zeros x₀ hx₀.1).1 h2)])⟩)
      exact tendsto_away hpos hTc.measurableSet (fun x hx => hmin hx) (hi.mono_set hTK)
  have hnear : ∀ c ∈ s, Tendsto (mass r f (B c)) (𝓝[>] 0) (𝓝 (total V * (f c / |(A c).det|))) := fun c hc => by
    have h1 : B c ⊆ K := (hBρ c hc).trans (hρK c hc)
    exact tendsto_root measurableSet_ball (ball_mem_nhds c (by linarith [hρ c hc])) (hzero c hc) (h.deriv c hc) (h.det c hc) (hκ c hc)
      (fun x hx => hgrow c hc x (hBρ c hc hx)) (hrm.mono_measure (Measure.restrict_mono h1 le_rfl))
      (hi.aestronglyMeasurable.mono_measure (Measure.restrict_mono h1 le_rfl)) (hf.continuousAt (h.interior c hc)) (fun x hx => hC x (h1 hx))
  have := (tendsto_finsetSum s hnear).add hfar
  rw [add_zero, ← Finset.mul_sum] at this
  exact this.congr fun σ => (hsplit σ).symm

/-- **The share of a part of the answers**, for example of one branch. -/
theorem tendsto_share {r : V → V} {A : V → V →L[ℝ] V} {K K' : Set V} {s s' : Finset V} (h : Regular r A K s) (h' : Regular r A K' s') {f : V → ℝ}
    (hf : ContinuousOn f K) (hf' : ContinuousOn f K') (h0 : ∑ c ∈ s, f c / |(A c).det| ≠ 0) :
    Tendsto (fun σ => mass r f K' σ / mass r f K σ) (𝓝[>] 0) (𝓝 ((∑ c ∈ s', f c / |(A c).det|) / ∑ c ∈ s, f c / |(A c).det|)) := by
  have := (tendsto_mass h' hf').div (tendsto_mass h hf) (mul_ne_zero (total_pos V).ne' h0)
  rwa [mul_div_mul_left _ _ (total_pos V).ne'] at this

/-- **The corrected density**: with the factor `|det (A c)|` in the energy the root `c` gets the wanted weight `q c`. -/
theorem tendsto_corrected {r : V → V} {A : V → V →L[ℝ] V} {K : Set V} {s : Finset V} (h : Regular r A K s) {f q : V → ℝ} (hf : ContinuousOn f K)
    (hq : ∀ c ∈ s, f c = q c * |(A c).det|) : Tendsto (mass r f K) (𝓝[>] 0) (𝓝 (total V * ∑ c ∈ s, q c)) := by
  have h1 : ∑ c ∈ s, q c = ∑ c ∈ s, f c / |(A c).det| := Finset.sum_congr rfl fun c hc => by
    rw [hq c hc, mul_div_cancel_right₀ _ (abs_ne_zero.2 (h.det c hc))]
  rw [h1]
  exact tendsto_mass h hf

/-! ### What changes the residual and not the relation -/

omit [MeasurableSpace V] [BorelSpace V] in
/-- **A gauge**: `L x` invertible leaves the zero set and multiplies the derivative at a root by `L c`. -/
theorem Regular.gauge {r : V → V} {A : V → V →L[ℝ] V} {K : Set V} {s : Finset V} (h : Regular r A K s) {L : V → V →L[ℝ] V} (hL : ContinuousOn L K)
    (hd : ∀ x ∈ K, (L x).det ≠ 0) : Regular (fun x => L x (r x)) (fun c => (L c).comp (A c)) K s where
  compact := h.compact
  continuousOn := hL.clm_apply h.continuousOn
  zeros x hx := by
    rw [← h.zeros x hx]
    refine ⟨fun h1 => ?_, fun h1 => by rw [h1, map_zero]⟩
    have h2 : LinearMap.ker (L x : V →ₗ[ℝ] V) = ⊥ := by
      by_contra h3
      exact hd x hx (LinearMap.det_eq_zero_iff_ker_ne_bot.2 h3)
    exact (LinearMap.ker_eq_bot'.1 h2) _ h1
  interior := h.interior
  deriv c hc := by
    have h0 : r c = 0 := (h.zeros c (mem_of_mem_nhds (h.interior c hc))).2 hc
    have h1 : (fun x => r x) =O[𝓝 c] fun x => x - c := by simpa [h0] using (h.deriv c hc).isBigO_sub
    have h2 : (fun x => L x - L c) =o[𝓝 c] fun _ => (1 : ℝ) := by
      rw [Asymptotics.isLittleO_one_iff]
      simpa using (hL.continuousAt (h.interior c hc)).tendsto.sub_const (L c)
    have h3 : (fun x => (L x - L c) (r x)) =o[𝓝 c] fun x => x - c := by
      refine (Asymptotics.IsBigO.of_bound 1 (Eventually.of_forall fun x => ?_)).trans_isLittleO
        ((h2.norm_left.mul_isBigO h1.norm_norm).trans_isBigO (Asymptotics.isBigO_of_le _ fun x => by simp))
      simpa using (L x - L c).le_opNorm (r x)
    have h4 := ((L c).hasFDerivAt.comp c (h.deriv c hc)).isLittleO
    refine .of_isLittleO ((h4.add h3).congr_left fun x => ?_)
    simp [h0]
  det c hc := by
    have : ((L c).comp (A c)).det = (L c).det * (A c).det := LinearMap.det_comp _ _
    rw [this]
    exact mul_ne_zero (hd c (mem_of_mem_nhds (h.interior c hc))) (h.det c hc)

/-- **The gauge divides the weight** of the root `c` by `|det (L c)|`. -/
theorem tendsto_mass_gauge {r : V → V} {A : V → V →L[ℝ] V} {K : Set V} {s : Finset V} (h : Regular r A K s) {L : V → V →L[ℝ] V} (hL : ContinuousOn L K)
    (hd : ∀ x ∈ K, (L x).det ≠ 0) {f : V → ℝ} (hf : ContinuousOn f K) :
    Tendsto (mass (fun x => L x (r x)) f K) (𝓝[>] 0) (𝓝 (total V * ∑ c ∈ s, f c / |(A c).det| / |(L c).det|)) := by
  have h1 : ∑ c ∈ s, f c / |(A c).det| / |(L c).det| = ∑ c ∈ s, f c / |((L c).comp (A c)).det| := Finset.sum_congr rfl fun c _ => by
    rw [show ((L c).comp (A c)).det = (L c).det * (A c).det from LinearMap.det_comp _ _, abs_mul, div_div, mul_comm]
  rw [h1]
  exact tendsto_mass (h.gauge hL hd) hf

/-- **The shares survive a gauge exactly if `|det (L c)|` is the same at all roots.** `w` are the weights before, `l` the factors. -/
theorem shares_eq_iff {ι : Type*} {s : Finset ι} (hs : s.Nonempty) {w l : ι → ℝ} (hw : ∀ i ∈ s, 0 < w i) (hl : ∀ i ∈ s, 0 < l i) :
    (∀ i ∈ s, w i / l i / ∑ j ∈ s, w j / l j = w i / ∑ j ∈ s, w j) ↔ ∃ k, ∀ i ∈ s, l i = k := by
  have h1 : 0 < ∑ j ∈ s, w j := Finset.sum_pos hw hs
  have h2 : 0 < ∑ j ∈ s, w j / l j := Finset.sum_pos (fun i hi => div_pos (hw i hi) (hl i hi)) hs
  constructor
  · refine fun h => ⟨(∑ j ∈ s, w j) / ∑ j ∈ s, w j / l j, fun i hi => ?_⟩
    have h3 := h i hi
    have h4 := hw i hi
    have h5 := hl i hi
    field_simp at h3 ⊢
    linarith
  · rintro ⟨k, hk⟩ i hi
    obtain ⟨j, hj⟩ := hs
    have hk0 : 0 < k := hk j hj ▸ hl j hj
    have h3 : ∑ j ∈ s, w j / l j = (∑ j ∈ s, w j) / k := by
      rw [Finset.sum_div]
      exact Finset.sum_congr rfl fun j hj => by rw [hk j hj]
    rw [h3, hk i hi]
    field_simp

/-- **The relation says nothing about the shares**: in one dimension a smooth positive factor of the residual gives the roots any positive weights. -/
theorem exists_factor (s : Finset ℝ) {v w : ℝ → ℝ} (hv : ∀ c ∈ s, 0 < v c) (hw : ∀ c ∈ s, 0 < w c) :
    ∃ φ : ℝ → ℝ, ContDiff ℝ ⊤ φ ∧ (∀ x, 0 < φ x) ∧ ∀ c ∈ s, v c / φ c = w c := by
  refine ⟨fun x => Real.exp ((Lagrange.interpolate s id fun c => Real.log (v c / w c)).eval x), ?_, fun x => Real.exp_pos _, fun c hc => ?_⟩
  · have h1 := Polynomial.contDiff_aeval (𝕜 := ℝ) (Lagrange.interpolate s id fun c => Real.log (v c / w c)) ⊤
    simp only [Polynomial.coe_aeval_eq_eval] at h1
    exact Real.contDiff_exp.comp h1
  · have h1 := Lagrange.eval_interpolate_at_node (s := s) (v := id) (fun c => Real.log (v c / w c)) Function.injective_id.injOn hc
    simp only [id] at h1
    have := hv c hc
    have := hw c hc
    change v c / Real.exp _ = w c
    rw [h1, Real.exp_log (by positivity)]
    field_simp

section Energy

variable {X W : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [NormedAddCommGroup W] [InnerProductSpace ℝ W]

/-- The energy of a residual `r` with the transverse precision `Λ` and the tangential energy `U`. -/
noncomputable def energy (Λ : X → W →L[ℝ] W) (r : X → W) (U : X → ℝ) (σ : ℝ) (x : X) : ℝ := ⟪r x, Λ x (r x)⟫_ℝ / (2 * σ ^ 2) + U x

omit [NormedAddCommGroup X] [NormedSpace ℝ X] in
/-- **The exact gauge**: `r ↦ L r` with `Λ ↦ L⁻ᵀ Λ L⁻¹` (`M x` is the inverse of `L x`) changes the energy nowhere, at any width. -/
theorem energy_gauge [CompleteSpace W] (Λ : X → W →L[ℝ] W) (r : X → W) (U : X → ℝ) (σ : ℝ) {L M : X → W →L[ℝ] W} (h : ∀ x w, M x (L x w) = w) :
    energy (fun x => (ContinuousLinearMap.adjoint (M x)).comp ((Λ x).comp (M x))) (fun x => L x (r x)) U σ = energy Λ r U σ := by
  ext x
  simp [energy, h, ContinuousLinearMap.adjoint_inner_right]

omit [NormedAddCommGroup X] [NormedSpace ℝ X] in
/-- **Scalar precision is a residual scale**, so precision and scaling are one freedom and not two. -/
theorem energy_precision (Λ : X → W →L[ℝ] W) {L : X → W →L[ℝ] W} (h : ∀ x w, ⟪w, Λ x w⟫_ℝ = ‖L x w‖ ^ 2) (r : X → W) (U : X → ℝ) (σ : ℝ) :
    energy Λ r U σ = energy (fun _ => ContinuousLinearMap.id ℝ W) (fun x => L x (r x)) U σ := by
  ext x
  simp [energy, h]

/-- **On the zero set the slope of the energy is that of `U`**, whatever the residual, the precision and the width. -/
theorem hasFDerivAt_energy {Λ : X → W →L[ℝ] W} {r : X → W} {U : X → ℝ} {Λ' : X →L[ℝ] W →L[ℝ] W} {r' : X →L[ℝ] W} {U' : X →L[ℝ] ℝ} {x : X} (h0 : r x = 0)
    (hΛ : HasFDerivAt Λ Λ' x) (hr : HasFDerivAt r r' x) (hU : HasFDerivAt U U' x) (σ : ℝ) : HasFDerivAt (energy Λ r U σ) U' x := by
  have h1 := ((HasFDerivAt.inner ℝ hr (hΛ.clm_apply hr)).const_mul (2 * σ ^ 2)⁻¹).add hU
  rw [show energy Λ r U σ = (fun x => (2 * σ ^ 2)⁻¹ * ⟪r x, Λ x (r x)⟫_ℝ) + U from funext fun x => by simp [energy, div_eq_inv_mul]]
  refine h1.congr_fderiv ?_
  ext v
  simp [h0]

/-- **So the zero set stays stationary across itself exactly if `U` has no slope there** in the directions `N` across it. -/
theorem stationary_across_iff {Λ : X → W →L[ℝ] W} {r : X → W} {U : X → ℝ} {Λ' : X →L[ℝ] W →L[ℝ] W} {r' : X →L[ℝ] W} {U' : X →L[ℝ] ℝ} {x : X} (h0 : r x = 0)
    (hΛ : HasFDerivAt Λ Λ' x) (hr : HasFDerivAt r r' x) (hU : HasFDerivAt U U' x) (σ : ℝ) (N : Submodule ℝ X) :
    (∀ v ∈ N, fderiv ℝ (energy Λ r U σ) x v = 0) ↔ ∀ v ∈ N, U' v = 0 := by rw [(hasFDerivAt_energy h0 hΛ hr hU σ).fderiv]

/-- **A slope `g` of `U` across the relation moves the ridge** by `-σ² g` (one equation of slope one). -/
theorem ridge_shift {σ : ℝ} (hσ : 0 < σ) (g x : ℝ) : (∀ y, x ^ 2 / (2 * σ ^ 2) + g * x ≤ y ^ 2 / (2 * σ ^ 2) + g * y) ↔ x = -σ ^ 2 * g := by
  have key : ∀ y, y ^ 2 / (2 * σ ^ 2) + g * y = (y + σ ^ 2 * g) ^ 2 / (2 * σ ^ 2) - σ ^ 2 * g ^ 2 / 2 := fun y => by field_simp; ring
  constructor
  · intro h
    have h1 := h (-σ ^ 2 * g)
    rw [key x, key (-σ ^ 2 * g)] at h1
    have h2 : (x + σ ^ 2 * g) ^ 2 / (2 * σ ^ 2) ≤ 0 := by
      have : (-σ ^ 2 * g + σ ^ 2 * g) = 0 := by ring
      rw [this] at h1
      linarith [show (0 : ℝ) ^ 2 / (2 * σ ^ 2) = 0 by simp]
    have h3 : (x + σ ^ 2 * g) ^ 2 = 0 := by
      refine le_antisymm ?_ (sq_nonneg _)
      by_contra h4
      exact absurd h2 (not_le.2 (div_pos (not_le.1 h4) (by positivity)))
    linarith [pow_eq_zero_iff (two_ne_zero) |>.1 h3]
  · rintro rfl y
    rw [key y, key]
    have : (-σ ^ 2 * g + σ ^ 2 * g) = 0 := by ring
    rw [this]
    have : 0 ≤ (y + σ ^ 2 * g) ^ 2 / (2 * σ ^ 2) := by positivity
    linarith [show (0 : ℝ) ^ 2 / (2 * σ ^ 2) = 0 by simp]

end Energy

/-! ### Other coordinates of the state -/

/-- **A change of coordinates `x = ψ y` changes no mass, at any width**, if the density carries `|det ψ'|`. -/
theorem mass_reparam {ψ : V → V} {ψ' : V → V →L[ℝ] V} {T : Set V} (hT : MeasurableSet T) (hψ : ∀ y ∈ T, HasFDerivWithinAt ψ (ψ' y) T y) (hi : InjOn ψ T)
    (r : V → V) (f : V → ℝ) (σ : ℝ) : mass (r ∘ ψ) (fun y => |(ψ' y).det| * f (ψ y)) T σ = mass r f (ψ '' T) σ := by
  rw [mass, mass, integral_image_eq_integral_abs_det_fderiv_smul volume hT hψ hi]
  congr 1
  refine integral_congr_ae (Eventually.of_forall fun y => ?_)
  simp only [Function.comp, smul_eq_mul]
  ring

omit [FiniteDimensional ℝ V] [MeasurableSpace V] [BorelSpace V] in
/-- **In the limit** the determinant of the coordinates cancels: the weight of a root is the same in both. -/
theorem weight_reparam (A P : V →L[ℝ] V) (hP : P.det ≠ 0) (a : ℝ) : |P.det| * a / |(A.comp P).det| = a / |A.det| := by
  rw [show (A.comp P).det = A.det * P.det from LinearMap.det_comp _ _, abs_mul, mul_comm |P.det| a, mul_div_mul_right _ _ (abs_ne_zero.2 hP)]

/-- **A mode is not invariant**: at the image of a mode of `p` the density in the coordinate `y` has the slope `p(ψ y) ψ''(y)`. -/
theorem mode_moves {p ψ ψ' : ℝ → ℝ} {y b : ℝ} (hp : HasDerivAt p 0 (ψ y)) (hψ : HasDerivAt ψ (ψ' y) y) (hψ' : HasDerivAt ψ' b y) :
    HasDerivAt (fun y => p (ψ y) * ψ' y) (p (ψ y) * b) y := by
  have h1 := (hp.comp y hψ).mul hψ'
  rw [zero_mul, zero_mul, zero_add] at h1
  exact h1

end Lenticulum.GeometryMass
