import Lenticulum.GainBounds
import Mathlib.Analysis.InnerProductSpace.Projection.Minimal

/-!
# The projected step of a strongly monotone game

`vault/Foundations/Objectives and Owners in Statistical Games.md` §4. The joint gradient field `g` of the owners is `μ`-strongly monotone and
`L`-Lipschitz on a nonempty closed convex set `C` of strategies. It need not be the gradient of one function.

* `exists_projection`, `norm_sub_le_of_projection`: the nearest point of `C`, by its variational inequality, and that it is nonexpansive.
* `projectedStep_contracts`: for `η ≥ 0` the step `P (x - η g x)` has the Lipschitz constant `√(1 - 2 η μ + η² L²)`. It is below 1 only for
  `0 < η < 2 μ / L²`: with `g = id` and `η = 3` the step doubles distances.
* `exists_equilibrium`: for `0 < η < 2 μ / L²` it converges to the only solution of the variational inequality of `g` on `C`.
* `extragradient_example`: the rotation `(y, -x)`, where the plain step grows and for `0 < η < 1` the extragradient step shrinks.
-/

open Filter Topology Lenticulum.GainBounds
open scoped InnerProductSpace

namespace Lenticulum.ProjectedStep

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {C : Set E} {P g : E → E} {μ L η : ℝ}

/-- `P` maps every point to the nearest point of the convex set `C`, stated by the variational inequality. -/
def IsProjection (C : Set E) (P : E → E) : Prop := ∀ x, P x ∈ C ∧ ∀ w ∈ C, ⟪x - P x, w - P x⟫_ℝ ≤ 0

theorem exists_projection [CompleteSpace E] (hC : IsClosed C) (hc : Convex ℝ C) (hne : C.Nonempty) :
    ∃ P, IsProjection C P ∧ ∀ x, ∀ w ∈ C, ‖x - P x‖ ≤ ‖x - w‖ := by
  choose P hP h using fun x => exists_norm_eq_iInf_of_complete_convex hne hC.isComplete hc x
  refine ⟨P, fun x => ⟨hP x, (norm_eq_iInf_iff_real_inner_le_zero hc (hP x)).mp (h x)⟩, fun x w hw => ?_⟩
  rw [h x]
  exact ciInf_le ⟨0, by rintro _ ⟨_, rfl⟩; exact norm_nonneg _⟩ (⟨w, hw⟩ : C)

/-- **The projection is nonexpansive.** -/
theorem norm_sub_le_of_projection (hP : IsProjection C P) (x y : E) : ‖P x - P y‖ ≤ ‖x - y‖ := by
  have h1 := (hP x).2 _ (hP y).1
  have h2 := (hP y).2 _ (hP x).1
  have h3 : ‖P x - P y‖ ^ 2 ≤ ⟪x - y, P x - P y⟫_ℝ := by
    have h4 : ⟪x - y, P x - P y⟫_ℝ - ⟪P x - P y, P x - P y⟫_ℝ = -⟪x - P x, P y - P x⟫_ℝ - ⟪y - P y, P x - P y⟫_ℝ := by
      rw [← inner_sub_left, ← inner_neg_right, neg_sub, ← inner_sub_left]
      congr 1; abel
    rw [real_inner_self_eq_norm_sq] at h4
    linarith
  have h4 := h3.trans (real_inner_le_norm _ _)
  rcases (norm_nonneg (P x - P y)).eq_or_lt with h | h
  · rw [← h]; exact norm_nonneg _
  · exact le_of_mul_le_mul_right (by rwa [sq] at h4) h

/-- **The Lipschitz constant of the projected step.** The step contracts for `0 < η < 2 μ / L²`, which is not assumed. -/
theorem projectedStep_contracts (hP : IsProjection C P) (hη : 0 ≤ η) (hmono : ∀ x ∈ C, ∀ y ∈ C, μ * ‖x - y‖ ^ 2 ≤ ⟪g x - g y, x - y⟫_ℝ)
    (hlip : ∀ x ∈ C, ∀ y ∈ C, ‖g x - g y‖ ≤ L * ‖x - y‖) {x y : E} (hx : x ∈ C) (hy : y ∈ C) :
    ‖P (x - η • g x) - P (y - η • g y)‖ ≤ √(1 - 2 * η * μ + η ^ 2 * L ^ 2) * ‖x - y‖ := by
  refine (norm_sub_le_of_projection hP _ _).trans ?_
  have h1 : (x - η • g x) - (y - η • g y) = (x - y) - η • (g x - g y) := by module
  have h2 : ‖(x - y) - η • (g x - g y)‖ ^ 2 ≤ (1 - 2 * η * μ + η ^ 2 * L ^ 2) * ‖x - y‖ ^ 2 := by
    rw [norm_sub_sq_real, real_inner_smul_right, real_inner_comm, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]
    have h3 := mul_le_mul_of_nonneg_left (hmono x hx y hy) hη
    have h4 := pow_le_pow_left₀ (norm_nonneg _) (hlip x hx y hy) 2
    have h5 := mul_le_mul_of_nonneg_left h4 (sq_nonneg η)
    rw [mul_pow] at h5
    linarith
  rw [h1, ← Real.sqrt_sq (norm_nonneg (x - y)), ← Real.sqrt_mul' _ (sq_nonneg _)]
  exact Real.le_sqrt_of_sq_le h2

/-- A fixed point of the step is a solution of the variational inequality. -/
theorem fixed_iff (hP : IsProjection C P) (hη : 0 < η) {z : E} (hz : z ∈ C) : P (z - η • g z) = z ↔ ∀ w ∈ C, 0 ≤ ⟪g z, w - z⟫_ℝ := by
  have key : ∀ w, ⟪z - η • g z - z, w - z⟫_ℝ = -(η * ⟪g z, w - z⟫_ℝ) := fun w => by
    rw [sub_sub_cancel_left, inner_neg_left, real_inner_smul_left]
  constructor
  · intro h w hw
    have h1 := (hP (z - η • g z)).2 w hw
    rw [h, key] at h1
    exact nonneg_of_mul_nonneg_right (by linarith) hη
  · intro h
    set p := P (z - η • g z) with hp
    have h1 := (hP (z - η • g z)).2 z hz
    have h2 := h p (hP _).1
    rw [← hp] at h1
    have h3 : ‖z - p‖ ^ 2 = ⟪z - η • g z - p, z - p⟫_ℝ - η * ⟪g z, p - z⟫_ℝ := by
      rw [← real_inner_self_eq_norm_sq, show z - η • g z - p = (z - p) - η • g z by abel, inner_sub_left (z - p), real_inner_smul_left,
        ← neg_sub z p, inner_neg_right]
      ring
    have h4 : ‖z - p‖ ^ 2 ≤ 0 := by nlinarith
    have h5 : ‖z - p‖ = 0 := by nlinarith [norm_nonneg (z - p)]
    exact (sub_eq_zero.mp (norm_eq_zero.mp h5)).symm

/-- **A solver guarantee without a common objective.** For `0 < η < 2 μ / L²` the projected steps converge from every start in `C` to the only
solution of the variational inequality, at the rate of `projectedStep_contracts`. -/
theorem exists_equilibrium [CompleteSpace E] (hC : IsClosed C) (hne : C.Nonempty) (hP : IsProjection C P) (hL : 0 < L) (hη : 0 < η)
    (hη' : η < 2 * μ / L ^ 2) (hmono : ∀ x ∈ C, ∀ y ∈ C, μ * ‖x - y‖ ^ 2 ≤ ⟪g x - g y, x - y⟫_ℝ)
    (hlip : ∀ x ∈ C, ∀ y ∈ C, ‖g x - g y‖ ≤ L * ‖x - y‖) :
    ∃ z ∈ C, (∀ w ∈ C, 0 ≤ ⟪g z, w - z⟫_ℝ) ∧ (∀ y ∈ C, (∀ w ∈ C, 0 ≤ ⟪g y, w - y⟫_ℝ) → y = z) ∧ ∀ x ∈ C,
      (∀ n, ‖(fun x => P (x - η • g x))^[n] x - z‖ ≤ √(1 - 2 * η * μ + η ^ 2 * L ^ 2) ^ n * ‖x - z‖) ∧
        Tendsto (fun n => (fun x => P (x - η • g x))^[n] x) atTop (𝓝 z) := by
  have hq : √(1 - 2 * η * μ + η ^ 2 * L ^ 2) < 1 := by
    rw [Real.sqrt_lt' one_pos]
    rw [lt_div_iff₀ (by positivity)] at hη'
    nlinarith
  obtain ⟨z, hz, hfix, huniq, hrun⟩ := exists_fixedPoint_of_gauge hC.isComplete hne (T := fun x => P (x - η • g x)) (fun x _ => (hP _).1)
    (fun x y => dist x y) (C := 1) (C' := 1) (Real.sqrt_nonneg _) hq zero_le_one (fun _ _ => dist_nonneg) (fun _ _ => (one_mul _).ge)
    (fun _ _ => (one_mul _).ge) dist_triangle fun x hx y hy => by
      simpa only [dist_eq_norm] using projectedStep_contracts hP hη.le hmono hlip hx hy
  refine ⟨z, hz, (fixed_iff hP hη hz).mp hfix, fun y hy h => huniq y hy ((fixed_iff hP hη hy).mpr h), fun x hx => ⟨fun n => ?_, (hrun x hx).2.2⟩⟩
  simpa only [dist_eq_norm] using (hrun x hx).2.1 n

/-- **The rotation** `g (x, y) = (y, -x)` of the costs `x y` and `-x y`. A plain step multiplies the squared distance to the equilibrium 0 by
`1 + η²`, an extragradient step by `1 - η² + η⁴ < 1` for `0 < η < 1`. -/
theorem extragradient_example (x y η : ℝ) :
    (x - η * y) ^ 2 + (y + η * x) ^ 2 = (1 + η ^ 2) * (x ^ 2 + y ^ 2) ∧
      (x - η * (y + η * x)) ^ 2 + (y + η * (x - η * y)) ^ 2 = (1 - η ^ 2 + η ^ 4) * (x ^ 2 + y ^ 2) ∧
      (0 < η → η < 1 → 1 - η ^ 2 + η ^ 4 < 1) := by
  refine ⟨by ring, by ring, fun h0 h1 => ?_⟩
  have : η ^ 4 = η ^ 2 * η ^ 2 := by ring
  have h2 : η ^ 2 < 1 := by nlinarith
  nlinarith [pow_pos h0 2]

end Lenticulum.ProjectedStep
