import Lenticulum.GaussianInversion
import Lenticulum.Tweedie
import Mathlib.Analysis.Calculus.LineDeriv.IntegrationByParts
import Mathlib.LinearAlgebra.Matrix.Charpoly.Coeff

/-!
# Stationary Gaussian answers and the Laplace covariance

`vault/Relation Learners/The Implicit Diffusion Factor as a Statistical Game.md` §6, item 1. With the inversion `N(m, A Aᵀ)` the loss of the
learner is `gaussianLoss f m A = E f(m + A u) - log |det A|` up to constants, with `f` the query energy (`HardInputs.lean`). Here `f` is any
function with a continuous and bounded Hessian `H`.

* `stein`: `E ⟪u, v⟫ φ(u) = E φ'(u) v` for a standard Gaussian `u`.
* `hasDerivAt_gaussianLoss`: the derivative along a line in `(m, A)`.
* `isStationaryGaussian_iff`: `(m, A)` is stationary if and only if the mean gradient is 0 and `(A Aᵀ)⁻¹` is the **mean** Hessian under the Gaussian. The
  Laplace approximation has the Hessian at one point instead, a zero of the gradient.
* `isStationaryGaussian_of_forall_le`: a minimum over all `m` and all invertible `A` is stationary.
* `isStationaryGaussian_iff_of_const`: for a constant Hessian the two agree.
* `norm_precision_sub_le`: in general they differ by at most `M (‖m - z‖ + ‖A‖ √n)`, if the Hessian is `M`-Lipschitz.
* `precision_lt_of_curvature_lt`: if the curvature in a direction is strictly larger at the answer than at every other point, the Laplace precision in that
  direction is larger than that of a stationary Gaussian.

A stationary point need not be a minimum, and none need exist.
-/

open MeasureTheory ProbabilityTheory Module Matrix Filter Topology
open scoped InnerProductSpace

namespace Lenticulum

section Stein

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E]

theorem integral_stdGaussian (φ : E → ℝ) : ∫ u, φ u ∂stdGaussian E = ∫ u, gaussianDensity 1 u * φ u := by
  rw [stdGaussian_eq_withDensity, integral_withDensity_eq_integral_toReal_smul (by fun_prop) (.of_forall fun _ => ENNReal.ofReal_lt_top)]
  simp only [ENNReal.toReal_ofReal (gaussianDensity_pos one_pos _).le, smul_eq_mul]

theorem integrable_stdGaussian_iff {φ : E → ℝ} : Integrable φ (stdGaussian E) ↔ Integrable fun u => gaussianDensity 1 u * φ u := by
  rw [stdGaussian_eq_withDensity, integrable_withDensity_iff_integrable_smul' (by fun_prop) (.of_forall fun _ => ENNReal.ofReal_lt_top)]
  simp only [ENNReal.toReal_ofReal (gaussianDensity_pos one_pos _).le, smul_eq_mul]

theorem integrable_norm_stdGaussian_one : Integrable (fun u : E => ‖u‖) (stdGaussian E) :=
  (IsGaussian.memLp_two_id (μ := stdGaussian E)).integrable (by norm_num) |>.norm

theorem integrable_sq_stdGaussian : Integrable (fun u : E => ‖u‖ ^ 2) (stdGaussian E) :=
  (IsGaussian.memLp_two_id (μ := stdGaussian E)).integrable_norm_pow (by norm_num)

/-- A continuous function of at most quadratic growth has a Gaussian mean. -/
theorem integrable_of_growth {F : Type*} [NormedAddCommGroup F] {φ : E → F} (hφ : Continuous φ) {a b c : ℝ}
    (h : ∀ u, ‖φ u‖ ≤ a + b * ‖u‖ + c * ‖u‖ ^ 2) : Integrable φ (stdGaussian E) :=
  (((integrable_const a).add (integrable_norm_stdGaussian_one.const_mul b)).add (integrable_sq_stdGaussian.const_mul c)).mono'
    hφ.aestronglyMeasurable (.of_forall h)

/-- **Stein's identity**, for a function with a bounded derivative. -/
theorem stein {φ : E → ℝ} {φ' : E → E →L[ℝ] ℝ} (hφ : ∀ u, HasFDerivAt φ (φ' u) u) (hc : Continuous φ') {C : ℝ} (hC : ∀ u, ‖φ' u‖ ≤ C) (v : E) :
    ∫ u, ⟪u, v⟫_ℝ * φ u ∂stdGaussian E = ∫ u, φ' u v ∂stdGaussian E := by
  have hφc : Continuous φ := continuous_iff_continuousAt.mpr fun u => (hφ u).continuousAt
  have hgr : ∀ u, ‖φ u‖ ≤ ‖φ 0‖ + C * ‖u‖ := fun u => by
    have h := Convex.norm_image_sub_le_of_norm_hasFDerivWithin_le (fun x _ => (hφ x).hasFDerivWithinAt) (fun x _ => hC x) convex_univ
      (Set.mem_univ (0 : E)) (Set.mem_univ u)
    rw [sub_zero] at h
    linarith [norm_le_norm_add_norm_sub' (φ u) (φ 0)]
  have hC0 : 0 ≤ C := (norm_nonneg _).trans (hC 0)
  have hd : ∀ u : E, HasFDerivAt (gaussianDensity 1) (-innerSL ℝ (gaussianDensity 1 u • u)) u := fun u => by
    simpa using hasFDerivAt_gaussianDensity one_pos u
  have i1 : Integrable (fun u => ⟪u, v⟫_ℝ * φ u) (stdGaussian E) := by
    refine integrable_of_growth (by fun_prop) (a := 0) (b := ‖v‖ * ‖φ 0‖) (c := ‖v‖ * C) fun u => ?_
    rw [norm_mul]
    refine (mul_le_mul (norm_inner_le_norm u v) (hgr u) (norm_nonneg _) (by positivity)).trans (le_of_eq (by ring))
  have i2 : Integrable (fun u => φ' u v) (stdGaussian E) := by
    refine integrable_of_growth (by fun_prop) (a := C * ‖v‖) (b := 0) (c := 0) fun u => ?_
    simpa using (φ' u).le_of_opNorm_le (hC u) v
  have i3 : Integrable φ (stdGaussian E) := integrable_of_growth hφc (c := 0) fun u => by simpa using hgr u
  have h := integral_bilinear_hasFDerivAt_right_eq_neg_left_of_integrable (μ := (volume : Measure E)) (B := ContinuousLinearMap.mul ℝ ℝ)
    (f := gaussianDensity 1) (f' := fun u => -innerSL ℝ (gaussianDensity 1 u • u)) (g := φ) (g' := φ') (v := v) ?_ ?_ ?_
    (fun u _ => hd u) fun u _ => hφ u
  · rw [integral_stdGaussian, integral_stdGaussian]
    simp only [ContinuousLinearMap.mul_apply'] at h
    rw [h, ← integral_neg]
    refine integral_congr_ae (.of_forall fun u => ?_)
    simp; ring
  · refine (integrable_stdGaussian_iff.mp i1).neg.congr (.of_forall fun u => ?_)
    simp; ring
  · exact integrable_stdGaussian_iff.mp i2
  · exact integrable_stdGaussian_iff.mp i3

end Stein

variable {ι : Type} [Fintype ι] [DecidableEq ι]

local notation "𝓥" => EuclideanSpace ℝ ι
local notation "𝔤" => stdGaussian (EuclideanSpace ℝ ι)
local notation "𝓛" => toEuclideanCLM (n := ι) (𝕜 := ℝ)

/-- The mean energy under `N(m, A Aᵀ)` minus the entropy, up to a constant, if `det A ≠ 0` and the energy is integrable. For `det A = 0` the formula stays
finite, since `Real.log 0 = 0`, and is not the loss. -/
noncomputable def gaussianLoss (f : 𝓥 → ℝ) (m : 𝓥) (A : Matrix ι ι ℝ) : ℝ := ∫ u, f (m + 𝓛 A u) ∂𝔤 - Real.log |A.det|

/-- The derivative along every line through `(m, A)` is 0. -/
def IsStationaryGaussian (f : 𝓥 → ℝ) (m : 𝓥) (A : Matrix ι ι ℝ) : Prop :=
  ∀ (h : 𝓥) (K : Matrix ι ι ℝ), HasDerivAt (fun t : ℝ => gaussianLoss f (m + t • h) (A + t • K)) 0 0

omit [Fintype ι] [DecidableEq ι] in
theorem exists_det_one_add [Fintype ι] [DecidableEq ι] (M : Matrix ι ι ℝ) :
    ∃ p : Polynomial ℝ, ∀ r : ℝ, (1 + r • M).det = 1 + M.trace * r + p.eval r * r ^ 2 := ⟨_, fun r => Matrix.det_one_add_smul r M⟩

theorem hasDerivAt_log_det {A : Matrix ι ι ℝ} (hA : A.det ≠ 0) (K : Matrix ι ι ℝ) :
    HasDerivAt (fun t : ℝ => Real.log |(A + t • K).det|) (A⁻¹ * K).trace 0 := by
  have h1 : ∀ t : ℝ, (A + t • K).det = A.det * (1 + t • (A⁻¹ * K)).det := fun t => by
    rw [← Matrix.det_mul, mul_add, mul_one, Matrix.mul_smul, ← mul_assoc, Matrix.mul_nonsing_inv _ (isUnit_iff_ne_zero.mpr hA), one_mul]
  have h2 : HasDerivAt (fun t : ℝ => (1 + t • (A⁻¹ * K)).det) (A⁻¹ * K).trace 0 := by
    obtain ⟨p, hp⟩ := exists_det_one_add (A⁻¹ * K)
    simp only [hp]
    have h3 := (((hasDerivAt_id (0 : ℝ)).const_mul (A⁻¹ * K).trace).const_add 1).add ((p.hasDerivAt 0).mul (hasDerivAt_pow 2 (0 : ℝ)))
    refine h3.congr_deriv ?_
    simp
  have h3 := (h2.const_mul A.det).log (by simpa using hA)
  simp only [← h1, Real.log_abs] at h3 ⊢
  refine h3.congr_deriv ?_
  simp [mul_div_cancel_left₀ _ hA]

section Loss

variable {f : EuclideanSpace ℝ ι → ℝ} {g : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι} {H : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι} {C : ℝ}

omit [DecidableEq ι] in
theorem gradient_growth (hH : ∀ z, HasFDerivAt g (H z) z) (hC : ∀ z, ‖H z‖ ≤ C) (z : 𝓥) : ‖g z‖ ≤ ‖g 0‖ + C * ‖z‖ := by
  have h := Convex.norm_image_sub_le_of_norm_hasFDerivWithin_le (fun x _ => (hH x).hasFDerivWithinAt) (fun x _ => hC x) convex_univ
    (Set.mem_univ (0 : 𝓥)) (Set.mem_univ z)
  rw [sub_zero] at h
  linarith [norm_le_norm_add_norm_sub' (g z) (g 0)]

omit [DecidableEq ι] in
theorem energy_growth (hg : ∀ z, HasGradientAt f (g z) z) (hH : ∀ z, HasFDerivAt g (H z) z) (hC : ∀ z, ‖H z‖ ≤ C) (z : 𝓥) :
    ‖f z‖ ≤ ‖f 0‖ + (‖g 0‖ + C * ‖z‖) * ‖z‖ := by
  have hC0 : 0 ≤ C := (norm_nonneg _).trans (hC 0)
  have h := Convex.norm_image_sub_le_of_norm_hasFDerivWithin_le (𝕜 := ℝ) (s := Metric.closedBall (0 : 𝓥) ‖z‖) (C := ‖g 0‖ + C * ‖z‖)
    (fun x _ => (hg x).hasFDerivAt.hasFDerivWithinAt) (fun x hx => ?_) (convex_closedBall _ _)
    (Metric.mem_closedBall_self (norm_nonneg z)) (by simp : z ∈ Metric.closedBall (0 : 𝓥) ‖z‖)
  · rw [sub_zero] at h
    linarith [norm_le_norm_add_norm_sub' (f z) (f 0)]
  · rw [LinearIsometryEquiv.norm_map]
    have h1 : ‖x‖ ≤ ‖z‖ := by simpa using hx
    exact (gradient_growth hH hC x).trans (by gcongr)

variable (hg : ∀ z, HasGradientAt f (g z) z) (hH : ∀ z, HasFDerivAt g (H z) z) (hC : ∀ z, ‖H z‖ ≤ C) (m : EuclideanSpace ℝ ι) {A : Matrix ι ι ℝ}
include hH hC

theorem integrable_gradient (A : Matrix ι ι ℝ) : Integrable (fun u => g (m + 𝓛 A u)) 𝔤 := by
  have hgc : Continuous g := continuous_iff_continuousAt.mpr fun u => (hH u).continuousAt
  have hC0 : 0 ≤ C := (norm_nonneg _).trans (hC 0)
  refine integrable_of_growth (by fun_prop) (a := ‖g 0‖ + C * ‖m‖) (b := C * ‖𝓛 A‖) (c := 0) fun u => ?_
  refine (gradient_growth hH hC _).trans ?_
  have h1 : ‖m + 𝓛 A u‖ ≤ ‖m‖ + ‖𝓛 A‖ * ‖u‖ := (norm_add_le _ _).trans (by gcongr; exact ContinuousLinearMap.le_opNorm _ _)
  nlinarith

include hg

/-- **The derivative along a line.** The first term is the mean energy, the second the entropy. -/
theorem hasDerivAt_gaussianLoss (hA : A.det ≠ 0) (h : 𝓥) (K : Matrix ι ι ℝ) :
    Integrable (fun u => ⟪g (m + 𝓛 A u), h + 𝓛 K u⟫_ℝ) 𝔤 ∧
    HasDerivAt (fun t : ℝ => gaussianLoss f (m + t • h) (A + t • K))
      (∫ u, ⟪g (m + 𝓛 A u), h + 𝓛 K u⟫_ℝ ∂𝔤 - (A⁻¹ * K).trace) 0 := by
  have hfc : Continuous f := continuous_iff_continuousAt.mpr fun u => (hg u).hasFDerivAt.continuousAt
  have hgc : Continuous g := continuous_iff_continuousAt.mpr fun u => (hH u).continuousAt
  have hC0 : 0 ≤ C := (norm_nonneg _).trans (hC 0)
  set a := ‖m‖ + ‖h‖
  set b := ‖𝓛 A‖ + ‖𝓛 K‖
  have hpt : ∀ (t : ℝ) (u : 𝓥), m + t • h + 𝓛 (A + t • K) u = m + 𝓛 A u + t • (h + 𝓛 K u) := fun t u => by
    simp only [map_add, map_smul, _root_.add_apply, _root_.smul_apply]; module
  have hdir : ∀ u : 𝓥, ‖h + 𝓛 K u‖ ≤ a + b * ‖u‖ := fun u => by
    refine (norm_add_le _ _).trans (add_le_add (by simp [a]) ?_)
    refine (ContinuousLinearMap.le_opNorm _ _).trans ?_
    gcongr; simp [b]
  have hbase : ∀ u : 𝓥, ‖m + 𝓛 A u‖ ≤ a + b * ‖u‖ := fun u => by
    refine (norm_add_le _ _).trans (add_le_add (by simp [a]) ?_)
    refine (ContinuousLinearMap.le_opNorm _ _).trans ?_
    gcongr; simp [b]
  have ha0 : 0 ≤ a := by positivity
  have hb0 : 0 ≤ b := by positivity
  have hX : ∀ t ∈ Metric.ball (0 : ℝ) 1, ∀ u : 𝓥, ‖m + 𝓛 A u + t • (h + 𝓛 K u)‖ ≤ 2 * (a + b * ‖u‖) := fun t ht u => by
    have ht1 : |t| ≤ 1 := by simpa using (Metric.mem_ball.mp ht).le
    refine (norm_add_le _ _).trans ?_
    rw [norm_smul, Real.norm_eq_abs]
    have := mul_le_mul ht1 (hdir u) (norm_nonneg _) zero_le_one
    linarith [hbase u]
  have key := hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := 𝔤) (F := fun (t : ℝ) u => f (m + 𝓛 A u + t • (h + 𝓛 K u)))
    (F' := fun t u => ⟪g (m + 𝓛 A u + t • (h + 𝓛 K u)), h + 𝓛 K u⟫_ℝ) (x₀ := 0)
    (bound := fun u => (‖g 0‖ + C * (2 * (a + b * ‖u‖))) * (a + b * ‖u‖)) (Metric.ball_mem_nhds 0 one_pos)
    (.of_forall fun t => (by fun_prop : Continuous fun u => f (m + 𝓛 A u + t • (h + 𝓛 K u))).aestronglyMeasurable) ?_
    (by fun_prop : Continuous fun u => ⟪g (m + 𝓛 A u + (0 : ℝ) • (h + 𝓛 K u)), h + 𝓛 K u⟫_ℝ).aestronglyMeasurable ?_ ?_ ?_
  · simp only [zero_smul, add_zero] at key
    refine ⟨key.1, ?_⟩
    have h1 := key.2.sub (hasDerivAt_log_det hA K)
    refine h1.congr_of_eventuallyEq (.of_forall fun t => ?_)
    simp only [gaussianLoss, hpt, Pi.sub_apply]
  · refine integrable_of_growth (by fun_prop) (a := ‖f 0‖ + (‖g 0‖ + C * a) * a) (b := (‖g 0‖ + C * a) * b + C * b * a) (c := C * b * b) fun u => ?_
    simp only [zero_smul, add_zero]
    refine (energy_growth hg hH hC _).trans ?_
    have h2 := hbase u
    have h3 : (‖g 0‖ + C * ‖m + 𝓛 A u‖) * ‖m + 𝓛 A u‖ ≤ (‖g 0‖ + C * (a + b * ‖u‖)) * (a + b * ‖u‖) := by gcongr
    linarith [h3, (by ring : ‖f 0‖ + (‖g 0‖ + C * (a + b * ‖u‖)) * (a + b * ‖u‖) =
      ‖f 0‖ + (‖g 0‖ + C * a) * a + ((‖g 0‖ + C * a) * b + C * b * a) * ‖u‖ + C * b * b * ‖u‖ ^ 2)]
  · refine .of_forall fun u t ht => (norm_inner_le_norm _ _).trans ?_
    have h2 := (gradient_growth hH hC (m + 𝓛 A u + t • (h + 𝓛 K u))).trans
      (add_le_add_right (mul_le_mul_of_nonneg_left (hX t ht u) hC0) ‖g 0‖)
    exact mul_le_mul h2 (hdir u) (norm_nonneg _) (by positivity)
  · refine integrable_of_growth (by fun_prop) (a := (‖g 0‖ + 2 * C * a) * a) (b := (‖g 0‖ + 2 * C * a) * b + 2 * C * b * a) (c := 2 * C * b * b)
      fun u => ?_
    rw [Real.norm_of_nonneg (by positivity)]
    exact le_of_eq (by ring)
  · refine .of_forall fun u t _ => ?_
    have h2 : HasDerivAt (fun t : ℝ => m + 𝓛 A u + t • (h + 𝓛 K u)) (h + 𝓛 K u) t := by
      simpa using ((hasDerivAt_id t).smul_const (h + 𝓛 K u)).const_add (m + 𝓛 A u)
    exact ((hg _).hasFDerivAt.comp_hasDerivAt t h2).congr_deriv (by simp)

theorem isStationaryGaussian_iff_eq (hA : A.det ≠ 0) :
    IsStationaryGaussian f m A ↔ ∀ (h : 𝓥) (K : Matrix ι ι ℝ), ∫ u, ⟪g (m + 𝓛 A u), h + 𝓛 K u⟫_ℝ ∂𝔤 = (A⁻¹ * K).trace := by
  refine forall₂_congr fun h K => ?_
  have h1 := (hasDerivAt_gaussianLoss hg hH hC m hA h K).2
  exact ⟨fun h2 => sub_eq_zero.mp (h1.unique h2), fun h2 => by rwa [h2, sub_self] at h1⟩

omit hg in
/-- The mean of the gradient against a linear map of the noise, by Stein's identity. -/
theorem integral_inner_gradient (hHc : Continuous H) (A K : Matrix ι ι ℝ) :
    ∫ u, ⟪g (m + 𝓛 A u), 𝓛 K u⟫_ℝ ∂𝔤 =
      ∑ j, ⟪(∫ u, H (m + 𝓛 A u) ∂𝔤) (𝓛 A (EuclideanSpace.single j 1)), 𝓛 K (EuclideanSpace.single j 1)⟫_ℝ := by
  have hgc : Continuous g := continuous_iff_continuousAt.mpr fun u => (hH u).continuousAt
  have hC0 : 0 ≤ C := (norm_nonneg _).trans (hC 0)
  have hHi : Integrable (fun u => H (m + 𝓛 A u)) 𝔤 :=
    integrable_of_growth (by fun_prop) (a := C) (b := 0) (c := 0) fun u => by simpa using hC _
  have hexp : ∀ u : EuclideanSpace ℝ ι, 𝓛 K u = ∑ j, ⟪u, EuclideanSpace.single j (1 : ℝ)⟫_ℝ • 𝓛 K (EuclideanSpace.single j 1) := fun u => by
    conv_lhs => rw [show u = ∑ j, ⟪u, EuclideanSpace.single j (1 : ℝ)⟫_ℝ • EuclideanSpace.single j (1 : ℝ) by
      ext i; simp [EuclideanSpace.inner_single_right, Finset.sum_apply, Pi.single_apply]]
    simp only [map_sum, map_smul]
  have hst : ∀ j, ∫ u, ⟪u, EuclideanSpace.single j (1 : ℝ)⟫_ℝ * ⟪g (m + 𝓛 A u), 𝓛 K (EuclideanSpace.single j 1)⟫_ℝ ∂𝔤 =
      ⟪(∫ u, H (m + 𝓛 A u) ∂𝔤) (𝓛 A (EuclideanSpace.single j 1)), 𝓛 K (EuclideanSpace.single j 1)⟫_ℝ := fun j => by
    set w := 𝓛 K (EuclideanSpace.single j 1)
    have hd : ∀ u : EuclideanSpace ℝ ι, HasFDerivAt (fun u => ⟪g (m + 𝓛 A u), w⟫_ℝ) ((innerSL ℝ w) ∘L (H (m + 𝓛 A u)) ∘L 𝓛 A) u := fun u => by
      have h1 : HasFDerivAt (fun u => m + 𝓛 A u) (𝓛 A) u := (𝓛 A).hasFDerivAt.const_add m
      have h2 := (innerSL ℝ w).hasFDerivAt.comp u ((hH _).comp u h1)
      refine h2.congr_of_eventuallyEq (.of_forall fun v => ?_)
      simp [real_inner_comm]
    refine (stein hd (by fun_prop) (C := ‖w‖ * (C * ‖𝓛 A‖)) (fun u => ?_) _).trans ?_
    · refine (ContinuousLinearMap.opNorm_comp_le _ _).trans ?_
      rw [innerSL_apply_norm]
      gcongr
      exact (ContinuousLinearMap.opNorm_comp_le _ _).trans (by gcongr; exact hC _)
    · rw [ContinuousLinearMap.integral_apply hHi, real_inner_comm, ← integral_inner (hHi.apply_continuousLinearMap _)]
      rfl
  rw [← Finset.sum_congr rfl fun j _ => hst j, ← integral_finsetSum _ fun j _ => ?_]
  · refine integral_congr_ae (.of_forall fun u => ?_)
    simp only []
    rw [hexp u, inner_sum]
    simp only [real_inner_smul_right]
  · refine integrable_of_growth (by fun_prop) (a := 0) (b := (‖g 0‖ + C * ‖m‖) * ‖𝓛 K (EuclideanSpace.single j 1)‖)
      (c := C * ‖𝓛 A‖ * ‖𝓛 K (EuclideanSpace.single j 1)‖) fun u => ?_
    rw [norm_mul]
    have h1 : ‖⟪u, EuclideanSpace.single j (1 : ℝ)⟫_ℝ‖ ≤ ‖u‖ := (norm_inner_le_norm _ _).trans (by simp)
    have h2 : ‖m + 𝓛 A u‖ ≤ ‖m‖ + ‖𝓛 A‖ * ‖u‖ := (norm_add_le _ _).trans (by gcongr; exact ContinuousLinearMap.le_opNorm _ _)
    have h3 : ‖g (m + 𝓛 A u)‖ ≤ ‖g 0‖ + C * (‖m‖ + ‖𝓛 A‖ * ‖u‖) := (gradient_growth hH hC _).trans (by gcongr)
    refine (mul_le_mul h1 ((norm_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right h3 (norm_nonneg _))) (norm_nonneg _) (norm_nonneg _)).trans ?_
    exact le_of_eq (by ring)

/-- **Stationary Gaussian answers.** `(m, A)` is stationary if and only if the mean gradient under `N(m, A Aᵀ)` is 0 and the precision `(A Aᵀ)⁻¹` is the
mean Hessian under `N(m, A Aᵀ)`. -/
theorem isStationaryGaussian_iff (hHc : Continuous H) (hA : A.det ≠ 0) :
    IsStationaryGaussian f m A ↔ ∫ u, g (m + 𝓛 A u) ∂𝔤 = 0 ∧ ∫ u, H (m + 𝓛 A u) ∂𝔤 = 𝓛 (A * Aᵀ)⁻¹ := by
  have hi := integrable_gradient hH hC m A
  have hu := isUnit_iff_ne_zero.mpr hA
  set P := ∫ u, H (m + 𝓛 A u) ∂𝔤 with hP
  -- the trace as a sum of inner products
  have htr : ∀ K : Matrix ι ι ℝ, (A⁻¹ * K).trace =
      ∑ j, ⟪𝓛 (A⁻¹)ᵀ (EuclideanSpace.single j 1), 𝓛 K (EuclideanSpace.single j 1)⟫_ℝ := fun K => by
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, PiLp.inner_apply, ofLp_toEuclideanCLM, PiLp.ofLp_single,
      Matrix.mulVec_single_one, Matrix.col_apply, Matrix.transpose_apply]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by simp [mul_comm]
  have hsplit : ∀ (h : EuclideanSpace ℝ ι) (K : Matrix ι ι ℝ), ∫ u, ⟪g (m + 𝓛 A u), h + 𝓛 K u⟫_ℝ ∂𝔤 =
      ⟪∫ u, g (m + 𝓛 A u) ∂𝔤, h⟫_ℝ + ∑ j, ⟪P (𝓛 A (EuclideanSpace.single j 1)), 𝓛 K (EuclideanSpace.single j 1)⟫_ℝ := fun h K => by
    rw [← integral_inner_gradient hH hC m hHc A K, real_inner_comm, ← integral_inner hi]
    have i1 : Integrable (fun u => ⟪h, g (m + 𝓛 A u)⟫_ℝ) 𝔤 := hi.const_inner h
    have i2 : Integrable (fun u => ⟪g (m + 𝓛 A u), 𝓛 K u⟫_ℝ) 𝔤 := by
      simpa using (hasDerivAt_gaussianLoss hg hH hC m hA 0 K).1
    rw [← integral_add i1 i2]
    refine integral_congr_ae (.of_forall fun u => ?_)
    simp only []
    rw [inner_add_right, real_inner_comm]
  have hinv : (A * Aᵀ)⁻¹ * A = (A⁻¹)ᵀ := by
    rw [Matrix.mul_inv_rev, mul_assoc, Matrix.nonsing_inv_mul _ hu, mul_one, Matrix.transpose_nonsing_inv]
  rw [isStationaryGaussian_iff_eq hg hH hC m hA]
  simp only [hsplit, htr]
  constructor
  · intro h
    have h0 : ∫ u, g (m + 𝓛 A u) ∂𝔤 = 0 := by
      have := h (∫ u, g (m + 𝓛 A u) ∂𝔤) 0
      simpa using this
    refine ⟨h0, ?_⟩
    obtain ⟨K, hK'⟩ := (toEuclideanCLM (n := ι) (𝕜 := ℝ)).surjective (P ∘L 𝓛 A - 𝓛 (A⁻¹)ᵀ)
    have hK : 𝓛 K = P ∘L 𝓛 A - 𝓛 (A⁻¹)ᵀ := hK'
    have h1 := h 0 K
    rw [inner_zero_right, zero_add, ← sub_eq_zero, ← Finset.sum_sub_distrib] at h1
    have h2 : ∀ j, ⟪P (𝓛 A (EuclideanSpace.single j 1)), 𝓛 K (EuclideanSpace.single j 1)⟫_ℝ -
        ⟪𝓛 (A⁻¹)ᵀ (EuclideanSpace.single j 1), 𝓛 K (EuclideanSpace.single j 1)⟫_ℝ = ‖𝓛 K (EuclideanSpace.single j 1)‖ ^ 2 := fun j => by
      rw [← inner_sub_left, ← real_inner_self_eq_norm_sq]
      congr 1
      rw [hK]; rfl
    simp only [h2] at h1
    have h3 : 𝓛 K = 0 := by
      have h4 := fun j => (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg ‖𝓛 K (EuclideanSpace.single j 1)‖).mp h1 j (Finset.mem_univ j)
      have h5 : K = 0 := by
        ext i j
        have h6 : 𝓛 K (EuclideanSpace.single j 1) = 0 := by simpa using h4 j
        have h7 := congrArg (fun x : EuclideanSpace ℝ ι => x i) h6
        simpa [ofLp_toEuclideanCLM] using h7
      rw [h5, map_zero]
    rw [h3] at hK
    have h5 : P * 𝓛 A = 𝓛 (A⁻¹)ᵀ := sub_eq_zero.mp hK.symm
    calc P = P * (𝓛 A * 𝓛 A⁻¹) := by rw [← map_mul, Matrix.mul_nonsing_inv _ hu, map_one, mul_one]
      _ = 𝓛 ((A⁻¹)ᵀ * A⁻¹) := by rw [← mul_assoc, h5, map_mul]
      _ = 𝓛 (A * Aᵀ)⁻¹ := by rw [Matrix.mul_inv_rev, Matrix.transpose_nonsing_inv]
  · rintro ⟨h0, h1⟩ h K
    rw [h0, inner_zero_left, zero_add, h1]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← hinv, map_mul]; rfl

omit hC hH in
/-- **A minimum is stationary**: over all means and all invertible `A`. -/
theorem isStationaryGaussian_of_forall_le (hH : ∀ z, HasFDerivAt g (H z) z) (hC : ∀ z, ‖H z‖ ≤ C) (hA : A.det ≠ 0)
    (hmin : ∀ m' A', A'.det ≠ 0 → gaussianLoss f m A ≤ gaussianLoss f m' A') : IsStationaryGaussian f m A := by
  intro h K
  have h1 := (hasDerivAt_gaussianLoss hg hH hC m hA h K).2
  have h2 : IsLocalMin (fun t : ℝ => gaussianLoss f (m + t • h) (A + t • K)) 0 := by
    have hc : Continuous fun t : ℝ => (A + t • K).det := Continuous.matrix_det (by fun_prop)
    have h3 : ∀ᶠ t in 𝓝 (0 : ℝ), (A + t • K).det ≠ 0 := hc.continuousAt.eventually_ne (by simpa using hA)
    filter_upwards [h3] with t ht
    simpa using hmin _ _ ht
  rwa [h2.hasDerivAt_eq_zero h1] at h1

/-- **For a constant Hessian** (as for a Gaussian posterior) the stationary Gaussians are the Laplace approximations: the zero of the gradient, and the inverse
Hessian there. -/
theorem isStationaryGaussian_iff_of_const {H₀ : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι} (h0 : ∀ z, H z = H₀) (hA : A.det ≠ 0) :
    IsStationaryGaussian f m A ↔ g m = 0 ∧ H₀ = 𝓛 (A * Aᵀ)⁻¹ := by
  have hHc : Continuous H := by rw [funext h0]; exact continuous_const
  have hlin : ∀ u, g (m + 𝓛 A u) = g m + H₀ (𝓛 A u) := fun u => by
    have h1 : ∀ z, HasFDerivAt (fun z => g z - H₀ z) (0 : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι) z := fun z => by
      have := (hH z).sub H₀.hasFDerivAt
      rwa [h0 z, sub_self] at this
    have h2 := is_const_of_fderiv_eq_zero (𝕜 := ℝ) (fun z => (h1 z).differentiableAt) (fun z => (h1 z).fderiv) (m + 𝓛 A u) m
    rw [map_add, sub_eq_iff_eq_add] at h2
    rw [h2]; abel
  have : CompleteSpace (EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι) := FiniteDimensional.completeSpace ℝ _
  rw [isStationaryGaussian_iff hg hH hC m hHc hA]
  simp only [h0, hlin, integral_const, probReal_univ, one_smul]
  rw [integral_add (integrable_const _) ?_, ContinuousLinearMap.integral_comp_comm _ ?_, ContinuousLinearMap.integral_comp_comm _ ?_]
  · simp [integral_id_stdGaussian]
  · exact (IsGaussian.memLp_two_id (μ := 𝔤)).integrable (by norm_num)
  · exact (𝓛 A).integrable_comp ((IsGaussian.memLp_two_id (μ := 𝔤)).integrable (by norm_num))
  · exact H₀.integrable_comp ((𝓛 A).integrable_comp ((IsGaussian.memLp_two_id (μ := 𝔤)).integrable (by norm_num)))

/-- **The gap to the Laplace approximation** at any point `z`, for a Hessian with the Lipschitz constant `M`. -/
theorem norm_precision_sub_le {M : ℝ} (hM0 : 0 ≤ M) (hM : ∀ x y, ‖H x - H y‖ ≤ M * ‖x - y‖) (hA : A.det ≠ 0) (hs : IsStationaryGaussian f m A) (z : EuclideanSpace ℝ ι) :
    ‖𝓛 (A * Aᵀ)⁻¹ - H z‖ ≤ M * (‖m - z‖ + ‖𝓛 A‖ * √(Fintype.card ι)) := by
  have hHc : Continuous H := by
    refine continuous_iff_continuousAt.mpr fun x => tendsto_iff_norm_sub_tendsto_zero.mpr ?_
    refine squeeze_zero (fun _ => norm_nonneg _) (fun y => hM y x) ?_
    have : Continuous fun y => M * ‖y - x‖ := by fun_prop
    simpa using this.tendsto x
  have hHi : Integrable (fun u => H (m + 𝓛 A u)) 𝔤 :=
    integrable_of_growth (by fun_prop) (a := C) (b := 0) (c := 0) fun u => by simpa using hC _
  rw [← ((isStationaryGaussian_iff hg hH hC m hHc hA).mp hs).2]
  have h1 : ∫ u, H (m + 𝓛 A u) ∂𝔤 - H z = ∫ u, (H (m + 𝓛 A u) - H z) ∂𝔤 := by
    have : CompleteSpace (EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι) := FiniteDimensional.completeSpace ℝ _
    rw [integral_sub hHi (integrable_const _), integral_const, probReal_univ, one_smul]
  have hnorm : ∫ u : EuclideanSpace ℝ ι, ‖u‖ ∂𝔤 ≤ √(Fintype.card ι) := by
    refine Real.le_sqrt_of_sq_le ?_
    have h2 : 0 ≤ ∫ u : EuclideanSpace ℝ ι, (‖u‖ - ∫ v : EuclideanSpace ℝ ι, ‖v‖ ∂𝔤) ^ 2 ∂𝔤 := integral_nonneg fun _ => sq_nonneg _
    set c := ∫ v : EuclideanSpace ℝ ι, ‖v‖ ∂𝔤 with hc
    have h3 : ∀ u : EuclideanSpace ℝ ι, (‖u‖ - c) ^ 2 = ‖u‖ ^ 2 - 2 * c * ‖u‖ + c ^ 2 := fun u => by ring
    simp only [h3] at h2
    have i1 : Integrable (fun u : EuclideanSpace ℝ ι => 2 * c * ‖u‖) 𝔤 := integrable_norm_stdGaussian_one.const_mul _
    have e1 := integral_add (μ := 𝔤) (integrable_sq_stdGaussian.sub i1) (integrable_const (c ^ 2))
    have e2 := integral_sub (μ := 𝔤) integrable_sq_stdGaussian i1
    simp only [Pi.sub_apply] at e1 e2
    rw [e1, e2, integral_const_mul, ← hc, integral_norm_sq_stdGaussian, integral_const, probReal_univ, one_smul] at h2
    linarith
  rw [h1]
  refine (norm_integral_le_of_norm_le (g := fun u => M * (‖m - z‖ + ‖𝓛 A‖ * ‖u‖)) ?_ (.of_forall fun u => ?_)).trans ?_
  · exact ((integrable_const _).add (integrable_norm_stdGaussian_one.const_mul _)).const_mul _
  · refine (hM _ _).trans ?_
    gcongr
    rw [show m + 𝓛 A u - z = (m - z) + 𝓛 A u by abel]
    exact (norm_add_le _ _).trans (by gcongr; exact ContinuousLinearMap.le_opNorm _ _)
  · rw [integral_const_mul, integral_add (integrable_const _) (integrable_norm_stdGaussian_one.const_mul _), integral_const_mul]
    simp only [integral_const, probReal_univ, one_smul]
    gcongr

/-- **Where the curvature is strictly largest at the answer, the Laplace precision is too large**: if in the direction `v` the curvature at `z` exceeds that at
every other point, the precision of a stationary Gaussian in that direction is smaller than the Hessian at `z`. This compares the quadratic forms at `v`; the
marginal variance in a direction can go the other way. -/
theorem precision_lt_of_curvature_lt [Nonempty ι] (hHc : Continuous H) (hA : A.det ≠ 0) (hs : IsStationaryGaussian f m A) (z v : EuclideanSpace ℝ ι)
    (hlt : ∀ x ≠ z, ⟪H x v, v⟫_ℝ < ⟪H z v, v⟫_ℝ) : ⟪𝓛 (A * Aᵀ)⁻¹ v, v⟫_ℝ < ⟪H z v, v⟫_ℝ := by
  have hHi : Integrable (fun u => H (m + 𝓛 A u)) 𝔤 :=
    integrable_of_growth (by fun_prop) (a := C) (b := 0) (c := 0) fun u => by simpa using hC _
  rw [← ((isStationaryGaussian_iff hg hH hC m hHc hA).mp hs).2, ContinuousLinearMap.integral_apply hHi, real_inner_comm,
    ← integral_inner (hHi.apply_continuousLinearMap v)]
  have hi : Integrable (fun u => ⟪v, H (m + 𝓛 A u) v⟫_ℝ) 𝔤 := (hHi.apply_continuousLinearMap v).const_inner v
  have hne : ∀ᵐ u ∂𝔤, m + 𝓛 A u ≠ z := by
    have h1 : (stdGaussian (EuclideanSpace ℝ ι)).map (fun u => m + 𝓛 A u) {z} = 0 := absolutelyContinuous_affine hA (measure_singleton z)
    rw [Measure.map_apply (by fun_prop) (measurableSet_singleton z)] at h1
    exact measure_eq_zero_iff_ae_notMem.mp h1
  have h2 : 0 < ∫ u, (⟪H z v, v⟫_ℝ - ⟪v, H (m + 𝓛 A u) v⟫_ℝ) ∂𝔤 := by
    have h3 : ∀ᵐ u ∂𝔤, 0 < ⟪H z v, v⟫_ℝ - ⟪v, H (m + 𝓛 A u) v⟫_ℝ := by
      filter_upwards [hne] with u hu
      rw [sub_pos, real_inner_comm]; exact hlt _ hu
    refine (integral_pos_iff_support_of_nonneg_ae (h3.mono fun _ h => h.le) ((integrable_const _).sub hi)).mpr ?_
    refine pos_iff_ne_zero.mpr fun h0 => ?_
    have h4 : ∀ᵐ u ∂𝔤, False := by
      filter_upwards [h3, measure_eq_zero_iff_ae_notMem.mp h0] with u h5 h6
      exact h6 h5.ne'
    exact (IsProbabilityMeasure.ne_zero (stdGaussian (EuclideanSpace ℝ ι))) (by simpa using h4)
  rw [integral_sub (integrable_const _) hi, integral_const, probReal_univ, one_smul] at h2
  linarith

end Loss

end Lenticulum
