import Mathlib.Topology.MetricSpace.HausdorffDistance
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# What approximate relations accept

Vault note: `Relation and Clock Experiments`, §1 (order of contact) and §3 (a model of a truncated relation).

* `abs_sub_le_of_contact`: two relations `y = f x` and `y = g x` that touch in one point with order `k`, each known up to `δ`, accept together only
  points within `(2δ/m)^(1/k)` of it. `exists_common_point`: approximations have a common point if `f - g` passes `± 2δ`.
  `no_common_point`: if `f - g ≥ 0` they may have none, for every `δ > 0`.
* `accepted_truncated`, `accepted_of_subset`: the thresholds for a model of the distance to a set `R'` near `R`.
-/

open Metric Set

namespace Lenticulum

/-! ### Order of contact -/

section Contact

variable {f g f' g' : ℝ → ℝ} {D : Set ℝ} {x₀ m k δ : ℝ}

/-- **Order of contact.** A point `x` that both relations accept with tolerance `δ`, for some `y`, is within `(2δ/m)^(1/k)` of the common point. -/
theorem abs_sub_le_of_contact (hm : 0 < m) (hk : 0 < k) (h : ∀ x ∈ D, m * |x - x₀| ^ k ≤ |f x - g x|) {x y : ℝ} (hx : x ∈ D)
    (hf : |y - f x| ≤ δ) (hg : |y - g x| ≤ δ) : |x - x₀| ≤ (2 * δ / m) ^ (1 / k) := by
  have h1 : |f x - g x| ≤ 2 * δ := by
    have := abs_sub_le (f x) y (g x)
    rw [abs_sub_comm (f x) y] at this
    linarith
  have h2 : |x - x₀| ^ k ≤ 2 * δ / m := by rw [le_div_iff₀ hm, mul_comm]; exact (h x hx).trans h1
  calc |x - x₀| = (|x - x₀| ^ k) ^ (1 / k) := by rw [← Real.rpow_mul (abs_nonneg _), mul_one_div_cancel hk.ne', Real.rpow_one]
    _ ≤ _ := Real.rpow_le_rpow (Real.rpow_nonneg (abs_nonneg _) _) h2 (by positivity)

/-- The same bound for a common point of two approximations. -/
theorem abs_sub_le_of_common (hm : 0 < m) (hk : 0 < k) (h : ∀ x ∈ D, m * |x - x₀| ^ k ≤ |f x - g x|) {x : ℝ} (hx : x ∈ D)
    (hf : |f' x - f x| ≤ δ) (hg : |g' x - g x| ≤ δ) (he : f' x = g' x) : |x - x₀| ≤ (2 * δ / m) ^ (1 / k) :=
  abs_sub_le_of_contact hm hk h hx hf (he ▸ hg)

/-- **Approximations have a common point** if `f - g` takes a value above `2δ` and one below `-2δ` on an interval. Only the approximations have to
be continuous. -/
theorem exists_common_point (hD : D.OrdConnected) (hf : ∀ x ∈ D, |f' x - f x| ≤ δ) (hg : ∀ x ∈ D, |g' x - g x| ≤ δ)
    (cf : ContinuousOn f' D) (cg : ContinuousOn g' D) {a b : ℝ} (ha : a ∈ D) (hb : b ∈ D) (h1 : f a - g a < -(2 * δ)) (h2 : 2 * δ < f b - g b) :
    ∃ x ∈ D, f' x = g' x := by
  have e1 := abs_le.1 (hf a ha)
  have e2 := abs_le.1 (hg a ha)
  have e3 := abs_le.1 (hf b hb)
  have e4 := abs_le.1 (hg b hb)
  obtain ⟨x, hx, h⟩ := hD.isPreconnected.intermediate_value ha hb (cf.sub cg) (show (0 : ℝ) ∈ Icc (f' a - g' a) (f' b - g' b) from
    ⟨by linarith [e1.2, e2.1], by linarith [e3.1, e4.2]⟩)
  exact ⟨x, hx, sub_eq_zero.1 h⟩

/-- **Without a change of sign there may be no common point**, for every `δ > 0`: raise `f` and lower `g` by `δ`. -/
theorem no_common_point (h : ∀ x, 0 ≤ f x - g x) (hδ : 0 < δ) :
    (∀ x, |(f x + δ) - f x| ≤ δ) ∧ (∀ x, |(g x - δ) - g x| ≤ δ) ∧ ∀ x, f x + δ ≠ g x - δ := by
  refine ⟨fun x => ?_, fun x => ?_, fun x he => ?_⟩
  · rw [add_sub_cancel_left, abs_of_pos hδ]
  · rw [sub_sub_cancel_left, abs_neg, abs_of_pos hδ]
  · linarith [h x]

end Contact

/-! ### A model of a truncated relation -/

section Truncated

variable {E : Type*} [PseudoMetricSpace E] {R R' : Set E} {u : E → ℝ} {ε ρ : ℝ}

/-- `u` is within `ε` of the distance to `R'`, and `R'` within `ρ` of `R`. Then `u` differs from the distance to `R` by at most `ε + ρ`. -/
theorem abs_sub_infDist_le (hfin : hausdorffEDist R R' ≠ ⊤) (hρ : hausdorffDist R R' ≤ ρ) (hu : ∀ x, |u x - infDist x R'| ≤ ε) (x : E) :
    |u x - infDist x R| ≤ ε + ρ := by
  have h1 := infDist_le_infDist_add_hausdorffDist (x := x) hfin
  have h2 := infDist_le_infDist_add_hausdorffDist (x := x) (s := R') (t := R) (by rwa [hausdorffEDist_comm])
  rw [hausdorffDist_comm] at h2
  have h3 := abs_le.1 (hu x)
  exact abs_le.2 ⟨by linarith [h3.1], by linarith [h3.2]⟩

/-- **The threshold `ε + ρ` accepts the whole relation**, and nothing beyond the distance `2 (ε + ρ)`. -/
theorem accepted_truncated (hfin : hausdorffEDist R R' ≠ ⊤) (hρ : hausdorffDist R R' ≤ ρ) (hu : ∀ x, |u x - infDist x R'| ≤ ε) :
    R ⊆ {x | u x ≤ ε + ρ} ∧ {x | u x ≤ ε + ρ} ⊆ {x | infDist x R ≤ 2 * (ε + ρ)} := by
  refine ⟨fun x hx => ?_, fun x (hx : u x ≤ ε + ρ) => ?_⟩
  · have := (abs_le.1 (abs_sub_infDist_le hfin hρ hu x)).2
    rw [infDist_zero_of_mem hx, sub_zero] at this
    exact this
  · have := (abs_le.1 (abs_sub_infDist_le hfin hρ hu x)).1
    change infDist x R ≤ _
    linarith

/-- **If the truncated relation contains `R`, the threshold `ε` is enough**, and it accepts nothing beyond the distance `2 ε + ρ`. -/
theorem accepted_of_subset (hR : R ⊆ R') (hfin : hausdorffEDist R R' ≠ ⊤) (hρ : hausdorffDist R R' ≤ ρ) (hu : ∀ x, |u x - infDist x R'| ≤ ε) :
    R ⊆ {x | u x ≤ ε} ∧ {x | u x ≤ ε} ⊆ {x | infDist x R ≤ 2 * ε + ρ} := by
  refine ⟨fun x hx => ?_, fun x (hx : u x ≤ ε) => ?_⟩
  · have := (abs_le.1 (hu x)).2
    rw [infDist_zero_of_mem (hR hx), sub_zero] at this
    exact this
  · have := (abs_le.1 (abs_sub_infDist_le hfin hρ hu x)).1
    change infDist x R ≤ _
    linarith

/-- Nonempty compact sets have a finite Hausdorff distance, as the theorems above need. -/
theorem hausdorffEDist_ne_top_of_isCompact (h : R.Nonempty) (h' : R'.Nonempty) (hc : IsCompact R) (hc' : IsCompact R') : hausdorffEDist R R' ≠ ⊤ :=
  hausdorffEDist_ne_top_of_nonempty_of_bounded h h' hc.isBounded hc'.isBounded

end Truncated

end Lenticulum
