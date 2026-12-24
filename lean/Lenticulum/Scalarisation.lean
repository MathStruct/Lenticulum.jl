import Mathlib.Analysis.Convex.Jensen
import Mathlib.Analysis.InnerProductSpace.Symmetric
import Mathlib.LinearAlgebra.AffineSpace.AffineMap

/-!
# When a scalarisation commutes with an expectation

`vault/Research Questions/RQ-015 Scalarisation Under Composition.md`. A cost `σ` of a random vector, against the cost of its mean.

* `exists_affine`: equality for every law on two points forces `σ` to be affine. `map_mean_of_pairs`: on a convex set it gives equality for every
  finite law.
* `quadratic_gap`: for a quadratic cost the difference is half the metric applied to the deviations from the mean.
* `preference_reversal`: the order of the two operations can reverse a preference.
-/

open Finset
open scoped InnerProductSpace

namespace Lenticulum.Scalarisation

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- **Equality for all two-point laws forces an affine scalarisation.** -/
theorem exists_affine {σ : E → ℝ} (h : ∀ x y : E, ∀ t : ℝ, 0 ≤ t → t ≤ 1 → σ (t • x + (1 - t) • y) = t * σ x + (1 - t) * σ y) :
    ∃ g : E →ᵃ[ℝ] ℝ, ∀ x, g x = σ x := by
  let L : E → ℝ := fun x => σ x - σ 0
  have h1 : ∀ x : E, ∀ t : ℝ, 0 ≤ t → t ≤ 1 → L (t • x) = t * L x := fun x t h0 h1 => by
    have := h x 0 t h0 h1
    simp only [smul_zero, add_zero] at this
    simp only [L, this]; ring
  have hadd : ∀ x y, L (x + y) = L x + L y := fun x y => by
    have h2 := h x y (1 / 2) (by norm_num) (by norm_num)
    have h3 := h1 (x + y) (1 / 2) (by norm_num) (by norm_num)
    rw [show (1 - 1 / 2 : ℝ) = 1 / 2 by norm_num, ← smul_add] at h2
    simp only [L] at h3 ⊢
    linarith
  have hpos : ∀ x : E, ∀ t : ℝ, 0 ≤ t → L (t • x) = t * L x := fun x t h0 => by
    rcases le_total t 1 with ht | ht
    · exact h1 x t h0 ht
    · have ht0 : 0 < t := by linarith
      have h2 := h1 (t • x) t⁻¹ (by positivity) (inv_le_one_of_one_le₀ ht)
      rw [smul_smul, inv_mul_cancel₀ ht0.ne', one_smul] at h2
      rw [h2, ← mul_assoc, mul_inv_cancel₀ ht0.ne', one_mul]
  have hneg : ∀ x, L (-x) = -L x := fun x => by
    have h2 := hadd x (-x)
    have h3 : L 0 = 0 := sub_self _
    rw [add_neg_cancel, h3] at h2
    linarith
  have hsmul : ∀ (t : ℝ) (x : E), L (t • x) = t * L x := fun t x => by
    rcases le_total 0 t with ht | ht
    · exact hpos x t ht
    · have h2 := hpos x (-t) (by linarith)
      rw [neg_smul, hneg] at h2
      linarith
  let g : E →ₗ[ℝ] ℝ := { toFun := L, map_add' := hadd, map_smul' := hsmul }
  exact ⟨g.toAffineMap + AffineMap.const ℝ E (σ 0), fun x => sub_add_cancel _ _⟩

/-- On a convex set, equality for all two-point laws gives equality for all finite laws. -/
theorem map_mean_of_pairs {C : Set E} (hC : Convex ℝ C) {σ : E → ℝ}
    (h : ∀ x ∈ C, ∀ y ∈ C, ∀ a b : ℝ, 0 ≤ a → 0 ≤ b → a + b = 1 → σ (a • x + b • y) = a * σ x + b * σ y)
    {I : Type*} [Fintype I] {p : I → ℝ} (hp0 : ∀ i, 0 ≤ p i) (hp : ∑ i, p i = 1) {z : I → E} (hz : ∀ i, z i ∈ C) :
    σ (∑ i, p i • z i) = ∑ i, p i * σ (z i) := by
  have h1 : ConvexOn ℝ C σ := ⟨hC, fun x hx y hy a b ha hb hab => (h x hx y hy a b ha hb hab).le⟩
  have h2 : ConcaveOn ℝ C σ := ⟨hC, fun x hx y hy a b ha hb hab => (h x hx y hy a b ha hb hab).ge⟩
  exact le_antisymm (h1.map_sum_le (fun i _ => hp0 i) hp fun i _ => hz i) (h2.le_map_sum (fun i _ => hp0 i) hp fun i _ => hz i)

/-- **The gap of a quadratic cost** `⟪M z, z⟫ / 2` is the mean cost of the deviation from the mean. -/
theorem quadratic_gap {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] {M : V →ₗ[ℝ] V} (hM : M.IsSymmetric)
    {I : Type*} [Fintype I] {p : I → ℝ} (hp : ∑ i, p i = 1) (z : I → V) {m : V} (hm : m = ∑ i, p i • z i) :
    ∑ i, p i * (⟪M (z i), z i⟫_ℝ / 2) - ⟪M m, m⟫_ℝ / 2 = (∑ i, p i * ⟪M (z i - m), z i - m⟫_ℝ) / 2 := by
  have h1 : ∀ i, p i * ⟪M (z i - m), z i - m⟫_ℝ = p i * ⟪M (z i), z i⟫_ℝ - 2 * ⟪M m, p i • z i⟫_ℝ + p i * ⟪M m, m⟫_ℝ := fun i => by
    have h2 : ⟪M (z i), m⟫_ℝ = ⟪M m, z i⟫_ℝ := (hM _ _).trans (real_inner_comm _ _)
    rw [map_sub, inner_sub_left, inner_sub_right, inner_sub_right, h2, real_inner_smul_right]; ring
  have h3 : ∑ i, ⟪M m, p i • z i⟫_ℝ = ⟪M m, m⟫_ℝ := by rw [← inner_sum, ← hm]
  simp_rw [h1]
  rw [sum_add_distrib, sum_sub_distrib, ← mul_sum, h3, ← sum_mul, hp]
  simp_rw [← mul_div_assoc]
  rw [← sum_div]
  ring

/-- **The preferred action can reverse.** With `σ z = z²`, a fair cost of 0 or 2 is worse than a sure 1.2 in the mean of the scalar costs, and
better in the scalar cost of the mean. -/
theorem preference_reversal : (1.2 : ℝ) ^ 2 < (0 ^ 2 + 2 ^ 2) / 2 ∧ ((0 + 2) / 2 : ℝ) ^ 2 < 1.2 ^ 2 := by norm_num

end Lenticulum.Scalarisation
