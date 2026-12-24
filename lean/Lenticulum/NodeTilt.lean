import Lenticulum.NodeAverage
import Mathlib.MeasureTheory.Measure.Tilted

/-!
# Noise nodes that do not cancel

`vault/Relation Learners/The Implicit Diffusion Factor as a Statistical Game.md` §6, item 1. If the weighted noise of the nodes does not add up to 0, the
potential of the field has a linear term `-⟪v, z⟫`, `v = ∑ c ε` (`nodePotential_eq_averagedPotential`).

* `nodeDensity_mul_exp`: the factor `e^{⟪v, z⟫}` is, up to a constant, a change of the data law and of the shifts: the data law is tilted by
  `e^{⟪v, y⟫ / W}`, with `W ≠ 0` the sum of the weights, and the node `k` is shifted by `-s_k² v / W`.
* `nodePotential_eq_tilted`: so the potential of the field is an `averagedPotential` for the tilted data law, up to a constant, and
  `NodeAverage.lean` applies to it, with its own conditions on the weights. The conditions here are that `W ≠ 0` and that `e^{⟪v, y⟫ / W}` is integrable under the data law, as it is for bounded data.
* `integrable_tilt_iff`: for one node of weight 1 the condition is necessary: otherwise `e^{-Φ}` is not integrable and there is no prior.
-/

open MeasureTheory ProbabilityTheory Module
open scoped InnerProductSpace ENNReal

namespace Lenticulum

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E]
  {μ : Measure E}

omit [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] in
/-- Completing the square. -/
theorem gaussianDensity_mul_exp {s : ℝ} (hs : 0 < s) (v b y z : E) :
    gaussianDensity s (z + b - y) * Real.exp ⟪v, z⟫_ℝ =
      Real.exp (s ^ 2 * ‖v‖ ^ 2 / 2 - ⟪v, b⟫_ℝ) * (Real.exp ⟪v, y⟫_ℝ * gaussianDensity s (z + (b - s ^ 2 • v) - y)) := by
  have h1 : z + (b - s ^ 2 • v) - y = (z + b - y) - s ^ 2 • v := by abel
  have h2 : ⟪v, z⟫_ℝ = ⟪v, z + b - y⟫_ℝ - ⟪v, b⟫_ℝ + ⟪v, y⟫_ℝ := by rw [inner_sub_right, inner_add_right]; ring
  rw [h1, h2]
  generalize z + b - y = u
  rw [gaussianDensity, gaussianDensity, norm_sub_sq_real, real_inner_smul_right, norm_smul, Real.norm_of_nonneg (sq_nonneg s), real_inner_comm]
  set c := ((√(2 * Real.pi) * s) ^ finrank ℝ E)⁻¹
  have h3 : ∀ p q r t k : ℝ, p + q = r + (t + k) → c * Real.exp p * Real.exp q = Real.exp r * (Real.exp t * (c * Real.exp k)) := fun p q r t k h => by
    rw [mul_assoc, ← Real.exp_add, h, Real.exp_add, Real.exp_add]; ring
  refine h3 _ _ _ _ _ ?_
  field_simp
  ring

variable [IsProbabilityMeasure μ]

/-- The constant of the tilt, for one node. -/
noncomputable def tiltConst (μ : Measure E) (s : ℝ) (b v : E) : ℝ :=
  Real.exp (s ^ 2 * ‖v‖ ^ 2 / 2 - ⟪v, b⟫_ℝ) * ∫ y, Real.exp ⟪v, y⟫_ℝ ∂μ

omit [FiniteDimensional ℝ E] [BorelSpace E] in
theorem tiltConst_pos {v : E} (hv : Integrable (fun y => Real.exp ⟪v, y⟫_ℝ) μ) (s : ℝ) (b : E) : 0 < tiltConst μ s b v :=
  mul_pos (Real.exp_pos _) (integral_exp_pos hv)

omit [FiniteDimensional ℝ E] [BorelSpace E] in
theorem noisedDensity_mul_exp {v : E} (hv : Integrable (fun y => Real.exp ⟪v, y⟫_ℝ) μ) {s : ℝ} (hs : 0 < s) (b z : E) :
    noisedDensity μ 1 s (z + b) * Real.exp ⟪v, z⟫_ℝ =
      tiltConst μ s b v * noisedDensity (μ.tilted fun y => ⟪v, y⟫_ℝ) 1 s (z + (b - s ^ 2 • v)) := by
  have h0 := (integral_exp_pos hv).ne'
  simp only [noisedDensity, one_smul, tiltConst]
  rw [integral_tilted, ← integral_mul_const, mul_assoc, ← integral_const_mul, ← integral_const_mul]
  refine integral_congr_ae (.of_forall fun y => ?_)
  simp only [smul_eq_mul]
  rw [gaussianDensity_mul_exp hs]
  field_simp

section Nodes

variable {K : Type*} [Fintype K] {w s : K → ℝ} {b : K → E}

/-- **A linear term is a change of the data law**: `e^{-Φ + ⟪v, z⟫}` is, up to a constant, the `e^{-Φ}` of the tilted data law with shifted nodes. -/
theorem nodeDensity_mul_exp (hs : ∀ k, 0 < s k) (hW : ∑ k, w k ≠ 0) {v : E}
    (hv : Integrable (fun y => Real.exp ⟪(∑ k, w k)⁻¹ • v, y⟫_ℝ) μ) (z : E) :
    nodeDensity μ w s b z * Real.exp ⟪v, z⟫_ℝ =
      (∏ k, tiltConst μ (s k) (b k) ((∑ k, w k)⁻¹ • v) ^ w k) *
        nodeDensity (μ.tilted fun y => ⟪(∑ k, w k)⁻¹ • v, y⟫_ℝ) w s (fun k => b k - s k ^ 2 • (∑ k, w k)⁻¹ • v) z := by
  have := isProbabilityMeasure_tilted hv
  set v' := (∑ k, w k)⁻¹ • v with hv'
  have h1 : Real.exp ⟪v, z⟫_ℝ = ∏ k, Real.exp ⟪v', z⟫_ℝ ^ w k := by
    simp only [← Real.exp_mul]
    rw [← Real.exp_sum, ← Finset.mul_sum, hv', real_inner_smul_left]
    congr 1; field_simp
  rw [nodeDensity, nodeDensity, h1, ← Finset.prod_mul_distrib, ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun k _ => ?_
  rw [← Real.mul_rpow (noisedDensity_pos (hs k) _).le (Real.exp_pos _).le, noisedDensity_mul_exp hv (hs k),
    Real.mul_rpow (tiltConst_pos hv _ _).le (noisedDensity_pos (hs k) _).le]

/-- The same for the potentials. -/
theorem averagedPotential_sub_inner (hs : ∀ k, 0 < s k) (hW : ∑ k, w k ≠ 0) {v : E}
    (hv : Integrable (fun y => Real.exp ⟪(∑ k, w k)⁻¹ • v, y⟫_ℝ) μ) (z : E) :
    averagedPotential μ w s b z - ⟪v, z⟫_ℝ =
      averagedPotential (μ.tilted fun y => ⟪(∑ k, w k)⁻¹ • v, y⟫_ℝ) w s (fun k => b k - s k ^ 2 • (∑ k, w k)⁻¹ • v) z -
        Real.log (∏ k, tiltConst μ (s k) (b k) ((∑ k, w k)⁻¹ • v) ^ w k) := by
  have := isProbabilityMeasure_tilted hv
  have h := congrArg Real.log (nodeDensity_mul_exp (b := b) hs hW hv z)
  have hc : 0 < ∏ k, tiltConst μ (s k) (b k) ((∑ k, w k)⁻¹ • v) ^ w k := Finset.prod_pos fun k _ => Real.rpow_pos_of_pos (tiltConst_pos hv _ _) _
  rw [Real.log_mul (nodeDensity_pos hs z).ne' (Real.exp_pos _).ne', Real.log_mul hc.ne' (nodeDensity_pos hs z).ne', log_nodeDensity hs,
    log_nodeDensity hs, Real.log_exp] at h
  linarith

/-- **The potential of the field for any nodes**, whether or not their noise cancels, is an averaged potential up to a constant. With weights that are
nonnegative and add up to at least 1 the learner's loss is therefore a variational free energy (`averagedGame_loss`), for a tilted data law. -/
theorem nodePotential_eq_tilted {c α σ : K → ℝ} {e : K → E} (hα : ∀ k, 0 < α k) (hσ : ∀ k, 0 < σ k) (hW : ∑ k, c k * (σ k / α k) ≠ 0)
    (hv : Integrable (fun y => Real.exp ⟪(∑ k, c k * (σ k / α k))⁻¹ • ∑ k, c k • e k, y⟫_ℝ) μ) :
    ∃ C : ℝ, ∀ z, nodePotential c α σ e (fun k x => Real.log (noisedDensity μ (α k) (σ k) x)) z =
      averagedPotential (μ.tilted fun y => ⟪(∑ k, c k * (σ k / α k))⁻¹ • ∑ k, c k • e k, y⟫_ℝ) (fun k => c k * (σ k / α k)) (fun k => σ k / α k)
        (fun k => (σ k / α k) • e k - (σ k / α k) ^ 2 • (∑ k, c k * (σ k / α k))⁻¹ • ∑ k, c k • e k) z + C := by
  have h := averagedPotential_sub_inner (b := fun k => (σ k / α k) • e k) (fun k => div_pos (hσ k) (hα k)) hW hv
  refine ⟨∑ k, c k * (σ k / α k) * (finrank ℝ E * Real.log (α k)) - Real.log (∏ k, tiltConst μ (σ k / α k) ((σ k / α k) • e k)
    ((∑ k, c k * (σ k / α k))⁻¹ • ∑ k, c k • e k) ^ (c k * (σ k / α k))), fun z => ?_⟩
  rw [nodePotential_eq_averagedPotential hα hσ, h]
  ring

end Nodes

/-- **The condition is necessary** for one node of weight 1: `e^{-Φ + ⟪v, z⟫}` is integrable if and only if `e^{⟪v, y⟫}` is under the data law. -/
theorem integrable_tilt_iff {s : ℝ} (hs : 0 < s) (v : E) :
    Integrable (fun z => noisedDensity μ 1 s z * Real.exp ⟪v, z⟫_ℝ) ↔ Integrable (fun y => Real.exp ⟪v, y⟫_ℝ) μ := by
  constructor
  · intro h
    refine ⟨by fun_prop, ?_⟩
    rw [hasFiniteIntegral_iff_ofReal (.of_forall fun y => (Real.exp_pos _).le)]
    have h1 := h.2
    rw [hasFiniteIntegral_iff_ofReal (.of_forall fun z => (mul_pos (noisedDensity_pos hs z) (Real.exp_pos _)).le)] at h1
    set I := ∫⁻ z : E, ENNReal.ofReal (gaussianDensity s z)
    have hI : I ≠ 0 := by
      refine (lintegral_pos_iff_support (by fun_prop)).mpr ?_ |>.ne'
      rw [Set.eq_univ_of_forall (s := Function.support _) fun z => (ENNReal.ofReal_pos.mpr (gaussianDensity_pos hs z)).ne']
      exact Measure.measure_univ_pos.mpr (NeZero.ne volume)
    have h2 : ∀ z : E, ENNReal.ofReal (noisedDensity μ 1 s z * Real.exp ⟪v, z⟫_ℝ) =
        ∫⁻ y, ENNReal.ofReal (gaussianDensity s (z - y) * Real.exp ⟪v, z⟫_ℝ) ∂μ := fun z => by
      have hi := integrable_gaussianDensity_sub (μ := μ) (α := 1) hs z
      simp only [one_smul] at hi
      rw [noisedDensity, ← integral_mul_const]
      simp only [one_smul]
      exact ofReal_integral_eq_lintegral_ofReal (hi.mul_const _) (.of_forall fun y => (mul_pos (gaussianDensity_pos hs _) (Real.exp_pos _)).le)
    have h3 : ∀ y : E, ∫⁻ z, ENNReal.ofReal (gaussianDensity s (z - y) * Real.exp ⟪v, z⟫_ℝ) =
        ENNReal.ofReal (Real.exp (s ^ 2 * ‖v‖ ^ 2 / 2)) * I * ENNReal.ofReal (Real.exp ⟪v, y⟫_ℝ) := fun y => by
      have h4 : ∀ z : E, ENNReal.ofReal (gaussianDensity s (z - y) * Real.exp ⟪v, z⟫_ℝ) =
          ENNReal.ofReal (Real.exp (s ^ 2 * ‖v‖ ^ 2 / 2)) * ENNReal.ofReal (Real.exp ⟪v, y⟫_ℝ) *
            ENNReal.ofReal (gaussianDensity s (z - (s ^ 2 • v + y))) := fun z => by
        have h5 := gaussianDensity_mul_exp hs v 0 y z
        rw [add_zero, inner_zero_right, sub_zero, zero_sub] at h5
        rw [h5, ENNReal.ofReal_mul (Real.exp_pos _).le, ENNReal.ofReal_mul (Real.exp_pos _).le, mul_assoc]
        congr 4; abel
      simp only [h4]
      rw [lintegral_const_mul _ (by fun_prop), lintegral_sub_right_eq_self (fun z => ENNReal.ofReal (gaussianDensity s z))]
      ring
    simp only [h2] at h1
    rw [lintegral_lintegral_swap (by fun_prop)] at h1
    simp only [h3] at h1
    rw [lintegral_const_mul _ (by fun_prop)] at h1
    refine lt_top_iff_ne_top.mpr fun htop => ?_
    rw [htop, ENNReal.mul_top (mul_ne_zero (ENNReal.ofReal_pos.mpr (Real.exp_pos _)).ne' hI)] at h1
    exact lt_irrefl _ h1
  · intro hv
    have := isProbabilityMeasure_tilted hv
    have h := fun z => noisedDensity_mul_exp hv hs 0 z
    simp only [add_zero] at h
    simp only [h]
    exact ((integrable_noisedDensity hs).comp_add_right _).const_mul _

end Lenticulum
