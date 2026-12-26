import Lenticulum.ProjectedStep
import Mathlib.Tactic

/-!
# What a small projected residual says about a player

`vault/Research Questions/RQ-016 Choosing Solvers for Owned Objectives.md`. One player with the cost `f` over the closed convex set `C`, the other players held fixed. `g` is the
gradient at `x`, `P` the projection on `C` and `residual` the length of a projected step over its size `η`.

* `improvement_le`: for a convex cost no feasible change gains more than `residual * (η ‖g‖ + D)`, where `D` bounds the distances in `C`.
* `improvement_ge`: for an `L`-smooth cost, convex or not, the projected step itself gains at least `η (1 - η L / 2) residual²`.
* `nash_of_residuals`: with every player's residual small, no player gains more than `ε`.
* `nonconvex_example`: without convexity the residual can be zero while a player can still gain.
-/

open scoped InnerProductSpace

namespace Lenticulum.ResidualCertificate

open ProjectedStep

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {C : Set E} {P : E → E}

/-- The projected residual. -/
noncomputable def residual (P : E → E) (η : ℝ) (g x : E) : ℝ := ‖x - P (x - η • g)‖ / η

/-- **A small residual bounds the possible gain** of a convex cost, given by its first-order inequality. -/
theorem improvement_le (hP : IsProjection C P) {η : ℝ} (hη : 0 < η) {f : E → ℝ} {g x : E} {D : ℝ} (hD : ∀ y ∈ C, ∀ w ∈ C, ‖y - w‖ ≤ D)
    (hf : ∀ w ∈ C, f x + ⟪g, w - x⟫_ℝ ≤ f w) {w : E} (hw : w ∈ C) : f x - f w ≤ residual P η g x * (η * ‖g‖ + D) := by
  obtain ⟨hy, hv⟩ := hP (x - η • g)
  rw [residual]
  set y := P (x - η • g)
  have h1 := hv w hw
  rw [show x - η • g - y = (x - y) - η • g by abel, inner_sub_left, real_inner_smul_left] at h1
  have h2 : ⟪x - y, w - y⟫_ℝ ≥ -(‖x - y‖ * D) := by
    have a := neg_le_of_abs_le (abs_real_inner_le_norm (x - y) (w - y))
    have b := mul_le_mul_of_nonneg_left (hD w hw y hy) (norm_nonneg (x - y))
    linarith
  have h3 : ⟪g, x - y⟫_ℝ ≤ ‖g‖ * ‖x - y‖ := real_inner_le_norm g (x - y)
  have h4 : f x - f w ≤ ⟪g, x - y⟫_ℝ - ⟪g, w - y⟫_ℝ := by
    have a := hf w hw
    rw [← inner_sub_right, show x - y - (w - y) = -(w - x) by abel, inner_neg_right]; linarith
  have h5 : -⟪g, w - y⟫_ℝ ≤ ‖x - y‖ * D / η := by rw [le_div_iff₀ hη]; linarith
  calc f x - f w ≤ ‖g‖ * ‖x - y‖ + ‖x - y‖ * D / η := by linarith
    _ = ‖x - y‖ / η * (η * ‖g‖ + D) := by field_simp

/-- **A large residual gives a gain**: the projected step itself, for a cost with the descent inequality of the constant `L`. No convexity is used. -/
theorem improvement_ge (hP : IsProjection C P) {η L : ℝ} (hη : 0 < η) {f : E → ℝ} {g x : E} (hx : x ∈ C)
    (hf : ∀ w ∈ C, f w ≤ f x + ⟪g, w - x⟫_ℝ + L / 2 * ‖w - x‖ ^ 2) : η * (1 - η * L / 2) * residual P η g x ^ 2 ≤ f x - f (P (x - η • g)) := by
  obtain ⟨hy, hv⟩ := hP (x - η • g)
  rw [residual]
  set y := P (x - η • g)
  have h1 := hv x hx
  rw [show x - η • g - y = (x - y) - η • g by abel, inner_sub_left, real_inner_smul_left, real_inner_self_eq_norm_sq] at h1
  have h2 := hf y hy
  rw [show y - x = -(x - y) by abel, inner_neg_right, norm_neg] at h2
  have h3 : ‖x - y‖ ^ 2 / η ≤ ⟪g, x - y⟫_ℝ := by rw [div_le_iff₀ hη]; linarith
  have h4 : η * (1 - η * L / 2) * (‖x - y‖ / η) ^ 2 = ‖x - y‖ ^ 2 / η - L / 2 * ‖x - y‖ ^ 2 := by field_simp
  rw [h4]; linarith

/-- **An approximate Nash equilibrium** from the residuals of all players. `f i` is the cost of the player `i` in the own action, with the others fixed at the point.
The point `x` need not lie in the sets `C i`; it is an approximate equilibrium only if it does. -/
theorem nash_of_residuals {ι : Type*} {E : ι → Type*} [∀ i, NormedAddCommGroup (E i)] [∀ i, InnerProductSpace ℝ (E i)] {C : ∀ i, Set (E i)} {P : ∀ i, E i → E i}
    (hP : ∀ i, IsProjection (C i) (P i)) {η ε : ℝ} (hη : 0 < η) {f : ∀ i, E i → ℝ} {g x : ∀ i, E i} {D : ι → ℝ} (hD : ∀ i, ∀ y ∈ C i, ∀ w ∈ C i, ‖y - w‖ ≤ D i)
    (hf : ∀ i, ∀ w ∈ C i, f i (x i) + ⟪g i, w - x i⟫_ℝ ≤ f i w) (hr : ∀ i, residual (P i) η (g i) (x i) * (η * ‖g i‖ + D i) ≤ ε) (i : ι) {w : E i} (hw : w ∈ C i) :
    f i (x i) ≤ f i w + ε := by
  linarith [improvement_le (hP i) hη (hD i) (hf i) hw, hr i]

/-- **Without convexity it says nothing**: for `-x²` on `[-1, 1]` the residual at `0` vanishes for every step, and the change to `1` gains one. -/
theorem nonconvex_example {P : ℝ → ℝ} (hP : IsProjection (Set.Icc (-1) 1) P) (η : ℝ) :
    HasDerivAt (fun x : ℝ => -x ^ 2) 0 0 ∧ residual P η 0 0 = 0 ∧ (fun x : ℝ => -x ^ 2) 0 - (fun x : ℝ => -x ^ 2) 1 = 1 := by
  refine ⟨(hasDerivAt_pow 2 (0 : ℝ)).fun_neg.congr_deriv (by simp), ?_, by norm_num⟩
  have h := (hP 0).2 0 (by norm_num)
  rw [real_inner_self_eq_norm_sq] at h
  have h0 : ‖(0 : ℝ) - P 0‖ = 0 := pow_eq_zero_iff two_ne_zero |>.1 (le_antisymm h (sq_nonneg _))
  rw [residual, smul_zero, sub_zero, h0, zero_div]

end Lenticulum.ResidualCertificate
