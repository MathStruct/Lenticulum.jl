import Mathlib

/-!
# Persistence of one answer

Vault note: `Universal Approximation for Implicit Diffusion Learners`, Lemma 1, steps 1 to 3. The
query data `p` are fixed: `y₀` is a zero of the target's residual with derivative `J₀` there, and `r` is
the learner's residual `r̃(p, ·)`. In the lemma `‖∂r̃ - J₀‖ ≤ μ/2` on the ball follows from the choice of
`r₀` and `δ ≤ μ/4`, and `‖r̃(y₀)‖ ≤ δ` from `r(y₀) = 0`.

Not here: the choice of `μ`, `r₀`, `δ₀` uniformly over the compact query set, and step 4 (no other zeros).
-/

open Metric
open scoped InnerProductSpace NNReal

namespace Lenticulum

section Existence

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- The simplified Newton map `y ↦ y - J₀⁻¹ r(y)` contracts by `½` on the ball. -/
theorem newtonMap_contracts {r : V → V} {r' : V → V →L[ℝ] V} {J₀ : V ≃L[ℝ] V} {y₀ : V} {μ r₀ : ℝ}
    (hμ : 0 < μ) (hJ : ‖(J₀.symm : V →L[ℝ] V)‖ ≤ μ⁻¹)
    (hr : ∀ y ∈ closedBall y₀ r₀, HasFDerivAt r (r' y) y)
    (hr' : ∀ y ∈ closedBall y₀ r₀, ‖r' y - J₀‖ ≤ μ / 2)
    {y z : V} (hy : y ∈ closedBall y₀ r₀) (hz : z ∈ closedBall y₀ r₀) :
    ‖(y - J₀.symm (r y)) - (z - J₀.symm (r z))‖ ≤ 1 / 2 * ‖y - z‖ := by
  have hd : ∀ x ∈ closedBall y₀ r₀, HasFDerivWithinAt (fun x => x - J₀.symm (r x))
      (ContinuousLinearMap.id ℝ V - (J₀.symm : V →L[ℝ] V) ∘L r' x) (closedBall y₀ r₀) x := fun x hx =>
    ((hasFDerivAt_id x).sub ((J₀.symm : V →L[ℝ] V).hasFDerivAt.comp x (hr x hx))).hasFDerivWithinAt
  have hb : ∀ x ∈ closedBall y₀ r₀,
      ‖ContinuousLinearMap.id ℝ V - (J₀.symm : V →L[ℝ] V) ∘L r' x‖ ≤ 1 / 2 := fun x hx => by
    have : ContinuousLinearMap.id ℝ V - (J₀.symm : V →L[ℝ] V) ∘L r' x =
        -((J₀.symm : V →L[ℝ] V) ∘L (r' x - (J₀ : V →L[ℝ] V))) := by
      ext v; simp
    rw [this, norm_neg]
    calc _ ≤ ‖(J₀.symm : V →L[ℝ] V)‖ * ‖r' x - J₀‖ := ContinuousLinearMap.opNorm_comp_le _ _
      _ ≤ μ⁻¹ * (μ / 2) := mul_le_mul hJ (hr' x hx) (norm_nonneg _) (by positivity)
      _ = 1 / 2 := by field_simp
  exact (convex_closedBall y₀ r₀).norm_image_sub_le_of_norm_hasFDerivWithin_le hd hb hz hy

/-- **An answer persists.** The perturbed residual has exactly one zero in the ball `B(y₀, r₀)`, and it is
within `2δ/μ` of `y₀`. -/
theorem existsUnique_zero_near [CompleteSpace V] {r : V → V} {r' : V → V →L[ℝ] V} {J₀ : V ≃L[ℝ] V}
    {y₀ : V} {μ δ r₀ : ℝ} (hμ : 0 < μ) (hJ : ‖(J₀.symm : V →L[ℝ] V)‖ ≤ μ⁻¹)
    (hr : ∀ y ∈ closedBall y₀ r₀, HasFDerivAt r (r' y) y)
    (hr' : ∀ y ∈ closedBall y₀ r₀, ‖r' y - J₀‖ ≤ μ / 2)
    (h₀ : ‖r y₀‖ ≤ δ) (hδ : 2 * δ / μ ≤ r₀) :
    ∃ y ∈ closedBall y₀ (2 * δ / μ), r y = 0 ∧ ∀ z ∈ closedBall y₀ r₀, r z = 0 → z = y := by
  set N : V → V := fun y => y - J₀.symm (r y) with hN
  set R := 2 * δ / μ with hR
  have hδ0 : 0 ≤ δ := (norm_nonneg _).trans h₀
  have hR0 : 0 ≤ R := by positivity
  have hsub : closedBall y₀ R ⊆ closedBall y₀ r₀ := closedBall_subset_closedBall hδ
  have hc : ∀ {y z}, y ∈ closedBall y₀ r₀ → z ∈ closedBall y₀ r₀ → ‖N y - N z‖ ≤ 1 / 2 * ‖y - z‖ :=
    fun hy hz => newtonMap_contracts hμ hJ hr hr' hy hz
  have hN₀ : ‖N y₀ - y₀‖ ≤ R / 2 := by
    calc ‖N y₀ - y₀‖ = ‖J₀.symm (r y₀)‖ := by simp [hN]
      _ ≤ ‖(J₀.symm : V →L[ℝ] V)‖ * ‖r y₀‖ := (J₀.symm : V →L[ℝ] V).le_opNorm _
      _ ≤ μ⁻¹ * δ := mul_le_mul hJ h₀ (norm_nonneg _) (by positivity)
      _ = R / 2 := by rw [hR]; field_simp
  have hy₀ : y₀ ∈ closedBall y₀ R := mem_closedBall_self hR0
  have hmaps : Set.MapsTo N (closedBall y₀ R) (closedBall y₀ R) := fun y hy => by
    rw [mem_closedBall, dist_eq_norm] at hy ⊢
    calc ‖N y - y₀‖ ≤ ‖N y - N y₀‖ + ‖N y₀ - y₀‖ := norm_sub_le_norm_sub_add_norm_sub _ _ _
      _ ≤ 1 / 2 * R + R / 2 := by
        gcongr
        exact (hc (hsub (by simpa [dist_eq_norm] using hy)) (hsub hy₀)).trans (by gcongr)
      _ = R := by ring
  have hK : ContractingWith (1 / 2 : ℝ≥0) (hmaps.restrict N _ _) := by
    refine ⟨by norm_num, LipschitzWith.of_dist_le_mul fun y z => ?_⟩
    simpa [Subtype.dist_eq, dist_eq_norm] using hc (hsub y.2) (hsub z.2)
  obtain ⟨y, hy, hfix, -⟩ := hK.exists_fixedPoint' isClosed_closedBall.isComplete hmaps hy₀
    (edist_ne_top _ _)
  have hzero : ∀ {z}, N z = z ↔ r z = 0 := fun {z} => by simp [hN]
  refine ⟨y, hy, hzero.1 hfix, fun z hz hz0 => ?_⟩
  have h := hc hz (hsub hy)
  rw [hzero.2 hz0, hfix] at h
  exact sub_eq_zero.1 (norm_eq_zero.1 (by linarith [norm_nonneg (z - y)]))

end Existence

section Stability

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] {J J' : V →L[ℝ] V} {μ : ℝ}

theorem abs_inner_sub_le (h : ‖J' - J‖ ≤ μ / 2) (x : V) :
    |⟪x, J' x⟫_ℝ - ⟪x, J x⟫_ℝ| ≤ μ / 2 * ‖x‖ ^ 2 := by
  rw [← inner_sub_right, show J' x - J x = (J' - J) x by simp]
  calc _ ≤ ‖x‖ * ‖(J' - J) x‖ := abs_real_inner_le_norm _ _
    _ ≤ ‖x‖ * (μ / 2 * ‖x‖) := by gcongr; exact (J' - J).le_of_opNorm_le h x
    _ = _ := by ring

/-- A stable answer stays stable: `λ_min(sym J) ≥ μ` gives `λ_min(sym J') ≥ μ/2`. -/
theorem stable_of_near (h : ‖J' - J‖ ≤ μ / 2) (hs : ∀ x, μ * ‖x‖ ^ 2 ≤ ⟪x, J x⟫_ℝ) (x : V) :
    μ / 2 * ‖x‖ ^ 2 ≤ ⟪x, J' x⟫_ℝ := by
  linarith [hs x, (abs_le.1 (abs_inner_sub_le h x)).1]

/-- An unstable answer stays unstable: a direction with `⟪x, J x⟫ ≤ -μ‖x‖²` keeps half of it. -/
theorem unstable_of_near (h : ‖J' - J‖ ≤ μ / 2) {x : V} (hs : ⟪x, J x⟫_ℝ ≤ -μ * ‖x‖ ^ 2) :
    ⟪x, J' x⟫_ℝ ≤ -(μ / 2) * ‖x‖ ^ 2 := by
  linarith [(abs_le.1 (abs_inner_sub_le h x)).2]

end Stability

end Lenticulum
