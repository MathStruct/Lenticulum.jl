import Mathlib.Analysis.Convex.StrictConvexBetween
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.Normed.Module.Connected
import Mathlib.Geometry.Euclidean.Sphere.Basic
import Mathlib.LinearAlgebra.AffineSpace.FiniteDimensional
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Tactic
import Mathlib.Topology.Separation.Connected

/-!
# What measurements add to a factor graph, and what they do not

`vault/Design/Composing Stochastic Factors.md` §2, "The quantum reading, done properly". `z̃ = (1, z)` is the homogeneous coordinate, and a positive semidefinite
quadratic `z̃ᵀ E z̃` is written as `|L z̃|²`.

* `born_marginal`: the marginal of a Born joint does not depend on the measurement. `born_marginal_weighted`: with weighted outcomes it is one quadratic tilt.
* `rank_one_zero`, `mixture_pos`: an outcome can have density zero on a hyperplane, where a mixture of positive densities is positive.
* `zeroSet_affine`: the zeros of such a quadratic form an affine subspace. `cover_circle`: finitely many affine subspaces that cover a circle in the plane include the
  whole plane.
* `product_not_circle`, `amplitude_circle`: so no product of such quadratics, whatever its length, vanishes on a circle without vanishing everywhere. The square of one
  polynomial does.
-/

open Finset

namespace Lenticulum.BornJoint

/-! ### The marginal -/

section Marginal

variable {n κ : Type*} [Fintype n] [Fintype κ]

/-- **The marginal does not see the measurement**: if the effects sum to one, the outcomes sum to `|z̃|²`. -/
theorem born_marginal [DecidableEq n] {E : κ → Matrix n n ℝ} (hE : ∑ k, E k = 1) (g : ℝ) (z : n → ℝ) : ∑ k, g * dotProduct z ((E k).mulVec z) = g * dotProduct z z := by
  rw [← mul_sum, ← dotProduct_sum, ← Matrix.sum_mulVec, hE, Matrix.one_mulVec]

/-- With weighted outcomes it is one quadratic tilt, with the matrix `∑ k, w k • E k`. -/
theorem born_marginal_weighted (E : κ → Matrix n n ℝ) (w : κ → ℝ) (g : ℝ) (z : n → ℝ) :
    ∑ k, w k * (g * dotProduct z ((E k).mulVec z)) = g * dotProduct z ((∑ k, w k • E k).mulVec z) := by
  rw [Matrix.sum_mulVec, dotProduct_sum, mul_sum]
  exact sum_congr rfl fun k _ => by rw [Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]; ring

end Marginal

/-! ### Zeros -/

section Zeros

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- The quadratic `|L (1, z)|²`. -/
noncomputable def quad (L : ℝ × E →ₗ[ℝ] F) (z : E) : ℝ := ‖L (1, z)‖ ^ 2

/-- **A rank-one outcome has density zero exactly where `⟪a, z⟫ = c`**, a hyperplane if `a ≠ 0`. -/
theorem rank_one_zero (a : E) (c : ℝ) {g : ℝ} (hg : 0 < g) (z : E) : g * (inner ℝ a z - c) ^ 2 = 0 ↔ inner ℝ a z = c := by
  rw [mul_eq_zero, or_iff_right hg.ne', pow_eq_zero_iff two_ne_zero, sub_eq_zero]

/-- A mixture of positive densities has no zero. -/
theorem mixture_pos {κ Z : Type*} [Fintype κ] {w : κ → ℝ} (hw : ∀ k, 0 ≤ w k) (hw1 : ∑ k, w k = 1) {p : κ → Z → ℝ} (hp : ∀ k z, 0 < p k z) (z : Z) :
    0 < ∑ k, w k * p k z := by
  obtain ⟨k, hk⟩ : ∃ k, 0 < w k := by
    by_contra h
    push Not at h
    have : ∑ k, w k ≤ 0 := sum_nonpos fun k _ => h k
    linarith
  exact sum_pos' (fun j _ => mul_nonneg (hw j) (hp j z).le) ⟨k, mem_univ k, mul_pos hk (hp k z)⟩

/-- **The zeros of a positive semidefinite quadratic** form an affine subspace. -/
def zeroSet (L : ℝ × E →ₗ[ℝ] F) : AffineSubspace ℝ E where
  carrier := {z | L (1, z) = 0}
  smul_vsub_vadd_mem' := by
    intro c x y z hx hy hz
    simp only [Set.mem_ofPred_eq] at hx hy hz ⊢
    have h : ((1 : ℝ), c • (x -ᵥ y) +ᵥ z) = c • ((1, x) - (1, y) : ℝ × E) + (1, z) := by simp
    rw [h, map_add, map_smul, map_sub, hx, hy, hz]; simp

theorem zeroSet_affine (L : ℝ × E →ₗ[ℝ] F) (z : E) : quad L z = 0 ↔ z ∈ zeroSet L := by
  rw [quad, pow_eq_zero_iff two_ne_zero, norm_eq_zero]; rfl

/-- **Finitely many affine subspaces that cover a circle** in the plane include the whole plane: any three points of a circle span it. -/
theorem cover_circle [FiniteDimensional ℝ E] (hE : Module.finrank ℝ E = 2) {ι : Type*} (s : Finset ι) (A : ι → AffineSubspace ℝ E) (c : E) {r : ℝ} (hr : 0 < r)
    (h : ∀ z, dist z c = r → ∃ i ∈ s, z ∈ A i) : ∃ i ∈ s, A i = ⊤ := by
  have hinf : (Metric.sphere c r).Infinite := by
    have hrank : 1 < Module.rank ℝ E := by rw [← Module.finrank_eq_rank, hE]; norm_num
    have : Nontrivial E := Module.nontrivial_of_finrank_pos (R := ℝ) (by rw [hE]; norm_num)
    obtain ⟨v, hv⟩ := exists_norm_eq E hr.le
    refine (isPreconnected_sphere hrank c r).infinite_of_nontrivial ⟨c + v, by simp [hv], c - v, by simp [hv], fun he => ?_⟩
    have h1 : v + v = 0 := by
      have h2 : c + v - (c - v) = 0 := sub_eq_zero.2 he
      rw [← h2]; abel
    have h2 : v = 0 := by rw [← two_smul ℝ v] at h1; exact (smul_eq_zero.1 h1).resolve_left two_ne_zero
    rw [h2, norm_zero] at hv
    exact hr.ne hv
  obtain ⟨i, hi, hAi⟩ : ∃ i ∈ s, (Metric.sphere c r ∩ (A i : Set E)).Infinite := by
    by_contra hc
    push Not at hc
    refine hinf ((s.finite_toSet.biUnion fun i hi => hc i hi).subset fun z hz => ?_)
    obtain ⟨i, hi, hz'⟩ := h z hz
    exact Set.mem_biUnion hi ⟨hz, hz'⟩
  refine ⟨i, hi, ?_⟩
  classical
  obtain ⟨t, ht, hcard⟩ := hAi.exists_subset_card_eq 3
  obtain ⟨p, q, u, hpq, hpu, hqu, rfl⟩ := Finset.card_eq_three.1 hcard
  have hp := ht (show p ∈ (({p, q, u} : Finset E) : Set E) by simp)
  have hq := ht (show q ∈ (({p, q, u} : Finset E) : Set E) by simp)
  have hu := ht (show u ∈ (({p, q, u} : Finset E) : Set E) by simp)
  have hcos : EuclideanGeometry.Cospherical ({p, q, u} : Set E) := ⟨c, r, by rintro x (rfl | rfl | rfl) <;> [exact hp.1; exact hq.1; exact hu.1]⟩
  have hind := hcos.affineIndependent_of_ne hpq hpu hqu
  have hspan : affineSpan ℝ (Set.range ![p, q, u]) = ⊤ := hind.affineSpan_eq_top_iff_card_eq_finrank_add_one.2 (by simp [hE])
  rw [eq_top_iff, ← hspan, affineSpan_le]
  rintro _ ⟨j, rfl⟩
  fin_cases j <;> [exact hp.2; exact hq.2; exact hu.2]

/-- **No product of measurements that are linear in `(1, z)` has a circle of zeros** (with other features, such as `|z|²`, it can): a product of positive semidefinite quadratics and a function without zeros that vanishes on a circle in the
plane vanishes everywhere. -/
theorem product_not_circle [FiniteDimensional ℝ E] (hE : Module.finrank ℝ E = 2) {ι : Type*} (s : Finset ι) (L : ι → ℝ × E →ₗ[ℝ] F) {g : E → ℝ} (hg : ∀ z, 0 < g z) (c : E)
    {r : ℝ} (hr : 0 < r) (h : ∀ z, dist z c = r → g z * ∏ i ∈ s, quad (L i) z = 0) (z : E) : g z * ∏ i ∈ s, quad (L i) z = 0 := by
  obtain ⟨i, hi, hA⟩ := cover_circle hE s (fun i => zeroSet (L i)) c hr fun z hz => by
    obtain ⟨i, hi, h1⟩ := prod_eq_zero_iff.1 ((mul_eq_zero.1 (h z hz)).resolve_left (hg z).ne')
    exact ⟨i, hi, (zeroSet_affine _ _).1 h1⟩
  rw [prod_eq_zero (f := fun i => quad (L i) z) hi ((zeroSet_affine _ _).2 (hA ▸ AffineSubspace.mem_top ℝ E z)), mul_zero]

omit [InnerProductSpace ℝ E] in
/-- **One squared amplitude has it**: `g (|z - c|² - r²)²` vanishes exactly on the circle. -/
theorem amplitude_circle {g : E → ℝ} (hg : ∀ z, 0 < g z) (c : E) {r : ℝ} (hr : 0 ≤ r) (z : E) : g z * (‖z - c‖ ^ 2 - r ^ 2) ^ 2 = 0 ↔ dist z c = r := by
  rw [mul_eq_zero, or_iff_right (hg z).ne', pow_eq_zero_iff two_ne_zero, sub_eq_zero, dist_eq_norm, sq_eq_sq₀ (norm_nonneg _) hr]

end Zeros

end Lenticulum.BornJoint
