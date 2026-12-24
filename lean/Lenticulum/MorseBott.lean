import Mathlib.Analysis.Calculus.LocalExtr.Basic
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv

/-!
# Morse–Bott critical sets and what a small residual certifies

Vault note: `Morse-Bott Critical Manifolds`, §1, §3 and §4. The normal form of §2 is in `MorseBottNormalForm.lean`.

A field `g` (the gradient of an energy) with derivative `H` is Morse–Bott along a set `M` of zeros if the kernel of `H p` consists of velocities of curves
in `M` (`IsMorseBott`). `M` is any set here: that it is a manifold is not needed for the certificates.

* `infDist_le_of_residual`: inside a tube the distance `d` to `M` is at most `2 ‖g h‖ / μ` if also `L d ≤ μ`, where `μ` bounds `H` below on the directions
  normal to its kernel and `L` is the Lipschitz constant of `H` seen from `M`.
* `infDist_le_of_approx_residual`: the same for an approximate field. `energy_ge_infDist_sq`: the energy grows at least like `μ d² / 3` at a minimum,
  under the same condition.
* `sphere_isMorseBott`: the example `(‖h‖² - b)² / 4`, in every dimension.
* `hessian_least_squares`, `ker_adjoint_comp_self`: for `‖r‖² / 2` at zero residual the Hessian is `Dr† Dr`, with the kernel of `Dr`, if `Dr`
  exists nearby and is continuous at the point.
-/

open Metric Set Filter Topology
open scoped InnerProductSpace

namespace Lenticulum

section Definition

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- The velocities at `p` of curves in `M`. -/
def curveTangent (M : Set V) (p : V) : Set V := {v | ∃ γ : ℝ → V, γ 0 = p ∧ HasDerivAt γ v 0 ∧ ∀ᶠ t in 𝓝 0, γ t ∈ M}

/-- `g` vanishes on `M`, and the kernel of its derivative `H` consists of velocities of curves in `M`. The other inclusion is automatic
(`apply_eq_zero_of_curveTangent`). -/
structure IsMorseBott (g : V → V) (H : V → V →L[ℝ] V) (M : Set V) : Prop where
  critical : ∀ p ∈ M, g p = 0
  kernel : ∀ p ∈ M, ∀ v, H p v = 0 → v ∈ curveTangent M p

/-- Differentiating `g = 0` along a curve in `M`. -/
theorem apply_eq_zero_of_curveTangent {g : V → V} {H : V →L[ℝ] V} {M : Set V} {p v : V} (hg : HasFDerivAt g H p) (h0 : ∀ q ∈ M, g q = 0)
    (hv : v ∈ curveTangent M p) : H v = 0 := by
  obtain ⟨γ, hγ, hd, hM⟩ := hv
  have h1 : HasDerivAt (g ∘ γ) (H v) 0 := by rw [← hγ] at hg; exact hg.comp_hasDerivAt 0 hd
  exact h1.unique ((hasDerivAt_const (0 : ℝ) (0 : V)).congr_of_eventuallyEq (hM.mono fun t ht => h0 _ ht))

/-- The segment to a nearest point is normal to every curve in `M` through it. -/
theorem inner_eq_zero_of_nearest {M : Set V} {p h v : V} (hp : infDist h M = dist h p) (hv : v ∈ curveTangent M p) : ⟪h - p, v⟫_ℝ = 0 := by
  obtain ⟨γ, hγ, hd, hM⟩ := hv
  have h1 : HasDerivAt (fun t => ‖h - γ t‖ ^ 2) (2 * ⟪h - γ 0, -v⟫_ℝ) 0 := (hd.const_sub h).norm_sq
  have h2 : IsLocalMin (fun t => ‖h - γ t‖ ^ 2) 0 := hM.mono fun t ht => by
    have h3 : dist h p ≤ dist h (γ t) := hp ▸ infDist_le_dist_of_mem ht
    rw [dist_eq_norm, dist_eq_norm] at h3
    simp only [hγ]
    exact pow_le_pow_left₀ (norm_nonneg _) h3 2
  have h3 := h2.hasDerivAt_eq_zero h1
  rw [hγ, inner_neg_right] at h3
  linarith

end Definition

section Segment

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] {g : V → V} {H : V → V →L[ℝ] V} {p n : V} {L : ℝ}

/-- `‖∇E(p + n) - H(p) n‖ ≤ L r² / 2`. -/
theorem residual_sub_le (hg : ∀ t ∈ Icc (0 : ℝ) 1, HasFDerivAt g (H (p + t • n)) (p + t • n)) (hp : g p = 0)
    (hH : ∀ t ∈ Icc (0 : ℝ) 1, ‖H (p + t • n) - H p‖ ≤ L * (t * ‖n‖)) : ‖g (p + n) - H p n‖ ≤ L * ‖n‖ ^ 2 / 2 := by
  have hl : ∀ t : ℝ, HasDerivAt (fun t : ℝ => p + t • n) n t := fun t => by simpa using ((hasDerivAt_id t).smul_const n).const_add p
  have hd : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t => g (p + t • n) - t • H p n) (H (p + t • n) n - H p n) t := fun t ht => by
    exact (((hg t ht).comp_hasDerivAt t (hl t)).sub ((hasDerivAt_id t).smul_const (H p n))).congr_deriv (by rw [one_smul])
  have hB : ∀ t : ℝ, HasDerivAt (fun t => L * ‖n‖ ^ 2 / 2 * t ^ 2) (L * (t * ‖n‖) * ‖n‖) t := fun t =>
    ((hasDerivAt_pow 2 t).const_mul (L * ‖n‖ ^ 2 / 2)).congr_deriv (by push_cast; ring)
  have h1 := image_norm_le_of_norm_deriv_right_le_deriv_boundary (fun t ht => (hd t ht).continuousAt.continuousWithinAt)
    (fun t ht => (hd t (Ico_subset_Icc_self ht)).hasDerivWithinAt) (by simp [hp]) hB (fun t ht => by
      change ‖(H (p + t • n) - H p) n‖ ≤ _
      exact (ContinuousLinearMap.le_opNorm _ _).trans (mul_le_mul_of_nonneg_right (hH t (Ico_subset_Icc_self ht)) (norm_nonneg _)))
    (right_mem_Icc.mpr zero_le_one)
  simpa using h1

/-- `E(p + n) - E(p) ≥ μ r² / 2 - L r³ / 6`, if the Hessian is at least `μ` in the direction `n`. -/
theorem energy_sub_ge {E : V → ℝ} (hE : ∀ t ∈ Icc (0 : ℝ) 1, HasFDerivAt E (innerSL ℝ (g (p + t • n))) (p + t • n))
    (hg : ∀ t ∈ Icc (0 : ℝ) 1, HasFDerivAt g (H (p + t • n)) (p + t • n)) (hp : g p = 0)
    (hH : ∀ t ∈ Icc (0 : ℝ) 1, ‖H (p + t • n) - H p‖ ≤ L * (t * ‖n‖)) {μ : ℝ} (hμ : μ * ‖n‖ ^ 2 ≤ ⟪H p n, n⟫_ℝ) :
    μ * ‖n‖ ^ 2 / 2 - L * ‖n‖ ^ 3 / 6 ≤ E (p + n) - E p := by
  have hl : ∀ t : ℝ, HasDerivAt (fun t : ℝ => p + t • n) n t := fun t => by simpa using ((hasDerivAt_id t).smul_const n).const_add p
  set f : ℝ → ℝ := fun t => E (p + t • n) - μ * ‖n‖ ^ 2 / 2 * t ^ 2 + L * ‖n‖ ^ 3 / 6 * t ^ 3 with hf
  have hd : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt f (⟪g (p + t • n), n⟫_ℝ - μ * ‖n‖ ^ 2 * t + L * ‖n‖ ^ 3 / 2 * t ^ 2) t := fun t ht => by
    refine ((((hE t ht).comp_hasDerivAt t (hl t)).sub ((hasDerivAt_pow 2 t).const_mul (μ * ‖n‖ ^ 2 / 2))).add
      ((hasDerivAt_pow 3 t).const_mul (L * ‖n‖ ^ 3 / 6))).congr_deriv ?_
    simp only [innerSL_apply_apply]; push_cast; ring
  have hpos : ∀ t ∈ Icc (0 : ℝ) 1, 0 ≤ ⟪g (p + t • n), n⟫_ℝ - μ * ‖n‖ ^ 2 * t + L * ‖n‖ ^ 3 / 2 * t ^ 2 := fun t ht => by
    have hs : ∀ u ∈ Icc (0 : ℝ) 1, u * t ∈ Icc (0 : ℝ) 1 := fun u hu => ⟨mul_nonneg hu.1 ht.1, mul_le_one₀ hu.2 ht.1 ht.2⟩
    have h1 := residual_sub_le (g := g) (H := H) (p := p) (n := t • n) (L := L) (fun u hu => by rw [smul_smul]; exact hg _ (hs u hu)) hp
      (fun u hu => by
        rw [smul_smul]; refine (hH _ (hs u hu)).trans_eq ?_
        rw [norm_smul, Real.norm_of_nonneg ht.1]; ring)
    have h2 : -(L * ‖t • n‖ ^ 2 / 2 * ‖n‖) ≤ ⟪g (p + t • n) - H p (t • n), n⟫_ℝ :=
      neg_le_of_abs_le ((abs_real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right h1 (norm_nonneg _)))
    rw [inner_sub_left, map_smul, real_inner_smul_left, norm_smul, Real.norm_of_nonneg ht.1] at h2
    have h3 := mul_le_mul_of_nonneg_left hμ ht.1
    nlinarith
  have hm : MonotoneOn f (Icc 0 1) := monotoneOn_of_deriv_nonneg (convex_Icc 0 1) (fun t ht => (hd t ht).continuousAt.continuousWithinAt)
    (fun t ht => (hd t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => by
      rw [(hd t (interior_subset ht)).deriv]; exact hpos t (interior_subset ht)
  have h4 := hm (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) zero_le_one
  simp only [hf, zero_smul, add_zero, one_smul] at h4
  linarith

end Segment

/-! ### Certificates -/

section Certificates

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] {g : V → V} {H : V → V →L[ℝ] V} {M : Set V} {μ L R : ℝ}

/-- `H p` is at least `μ` on the directions normal to its kernel: `μ` is the least singular value of the normal Hessian, or less. -/
def NormalBound (H : V → V →L[ℝ] V) (M : Set V) (μ : ℝ) : Prop := ∀ p ∈ M, ∀ n, (∀ v, H p v = 0 → ⟪n, v⟫_ℝ = 0) → μ * ‖n‖ ≤ ‖H p n‖

/-- The derivative `H` of `g` on the tube of radius `R`, and its Lipschitz constant `L` seen from `M`. -/
structure TubeBound (g : V → V) (H : V → V →L[ℝ] V) (M : Set V) (L R : ℝ) : Prop where
  hasFDerivAt : ∀ p ∈ M, ∀ x, ‖x - p‖ ≤ R → HasFDerivAt g (H x) x
  lipschitz : ∀ p ∈ M, ∀ x, ‖x - p‖ ≤ R → ‖H x - H p‖ ≤ L * ‖x - p‖

/-- The segment from a nearest point stays in the tube, and is normal to the kernel. -/
theorem exists_nearest (hM : IsCompact M) (hne : M.Nonempty) (hb : IsMorseBott g H M) (h : V) :
    ∃ p ∈ M, infDist h M = ‖h - p‖ ∧ ∀ v, H p v = 0 → ⟪h - p, v⟫_ℝ = 0 := by
  obtain ⟨p, hp, hd⟩ := hM.exists_infDist_eq_dist hne h
  exact ⟨p, hp, by rw [hd, dist_eq_norm], fun v hv => inner_eq_zero_of_nearest hd (hb.kernel p hp v hv)⟩

theorem norm_segment_le {p h : V} (hR : ‖h - p‖ ≤ R) {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) : ‖p + t • (h - p) - p‖ ≤ R := by
  rw [add_sub_cancel_left, norm_smul, Real.norm_of_nonneg ht.1]
  exact (mul_le_of_le_one_left (norm_nonneg _) ht.2).trans hR

theorem TubeBound.segment {p h : V} (ht : TubeBound g H M L R) (hp : p ∈ M) (hR : ‖h - p‖ ≤ R) {t : ℝ} (h01 : t ∈ Icc (0 : ℝ) 1) :
    HasFDerivAt g (H (p + t • (h - p))) (p + t • (h - p)) ∧ ‖H (p + t • (h - p)) - H p‖ ≤ L * (t * ‖h - p‖) := by
  refine ⟨ht.hasFDerivAt p hp _ (norm_segment_le hR h01), (ht.lipschitz p hp _ (norm_segment_le hR h01)).trans_eq ?_⟩
  rw [add_sub_cancel_left, norm_smul, Real.norm_of_nonneg h01.1]

/-- **A small residual bounds the distance to the critical set**, for a point that is already in the tube. -/
theorem infDist_le_of_residual (hM : IsCompact M) (hne : M.Nonempty) (hb : IsMorseBott g H M) (hμ : 0 < μ) (hn : NormalBound H M μ)
    (ht : TubeBound g H M L R) {h : V} (hR : infDist h M ≤ R) (hL : L * infDist h M ≤ μ) : infDist h M ≤ 2 * ‖g h‖ / μ := by
  obtain ⟨p, hp, hd, hv⟩ := exists_nearest hM hne hb h
  rw [hd] at hR hL ⊢
  have h1 := residual_sub_le (g := g) (H := H) (p := p) (n := h - p) (L := L) (fun t h01 => (ht.segment hp hR h01).1) (hb.critical p hp)
    fun t h01 => (ht.segment hp hR h01).2
  rw [add_sub_cancel] at h1
  have h2 := hn p hp _ hv
  have h3 := norm_le_norm_add_norm_sub' (H p (h - p)) (g h)
  rw [norm_sub_rev] at h3
  have h4 := mul_le_mul_of_nonneg_right hL (norm_nonneg (h - p))
  rw [le_div_iff₀ hμ]
  nlinarith

/-- The same for an approximate field, within `δ` of `g` at the point, and a measured residual at most `η`. -/
theorem infDist_le_of_approx_residual (hM : IsCompact M) (hne : M.Nonempty) (hb : IsMorseBott g H M) (hμ : 0 < μ) (hn : NormalBound H M μ)
    (ht : TubeBound g H M L R) {h : V} (hR : infDist h M ≤ R) (hL : L * infDist h M ≤ μ) {g' : V → V} {δ η : ℝ} (hδ : ‖g' h - g h‖ ≤ δ)
    (hη : ‖g' h‖ ≤ η) : infDist h M ≤ 2 * (η + δ) / μ := by
  refine (infDist_le_of_residual hM hne hb hμ hn ht hR hL).trans ?_
  have : ‖g h‖ ≤ η + δ := by
    have := norm_le_norm_add_norm_sub' (g h) (g' h)
    rw [norm_sub_rev] at this; linarith
  gcongr

/-- In a tube with `L R ≤ μ` and `R` within reach, `M` contains every zero. -/
theorem mem_of_residual_eq_zero (hM : IsCompact M) (hne : M.Nonempty) (hb : IsMorseBott g H M) (hμ : 0 < μ) (hn : NormalBound H M μ)
    (ht : TubeBound g H M L R) {h : V} (hR : infDist h M ≤ R) (hL : L * infDist h M ≤ μ) (h0 : g h = 0) : h ∈ M := by
  have h1 := infDist_le_of_residual hM hne hb hμ hn ht hR hL
  rw [h0, norm_zero, mul_zero, zero_div] at h1
  exact (hM.isClosed.mem_iff_infDist_zero hne).mpr (le_antisymm h1 infDist_nonneg)

/-- **The energy grows quadratically away from a minimum set** on which it is `c`. -/
theorem energy_ge_infDist_sq (hM : IsCompact M) (hne : M.Nonempty) (hb : IsMorseBott g H M)
    (hn : ∀ p ∈ M, ∀ n, (∀ v, H p v = 0 → ⟪n, v⟫_ℝ = 0) → μ * ‖n‖ ^ 2 ≤ ⟪H p n, n⟫_ℝ) (ht : TubeBound g H M L R) {E : V → ℝ} {c : ℝ}
    (hE : ∀ p ∈ M, ∀ x, ‖x - p‖ ≤ R → HasFDerivAt E (innerSL ℝ (g x)) x) (hc : ∀ p ∈ M, E p = c) {h : V} (hR : infDist h M ≤ R)
    (hL : L * infDist h M ≤ μ) : μ * infDist h M ^ 2 / 3 ≤ E h - c := by
  obtain ⟨p, hp, hd, hv⟩ := exists_nearest hM hne hb h
  rw [hd] at hR hL ⊢
  have h1 := energy_sub_ge (E := E) (g := g) (H := H) (p := p) (n := h - p) (L := L) (fun t h01 => hE p hp _ (norm_segment_le hR h01))
    (fun t h01 => (ht.segment hp hR h01).1) (hb.critical p hp) (fun t h01 => (ht.segment hp hR h01).2) (hn p hp _ hv)
  rw [add_sub_cancel, hc p hp] at h1
  have h2 := mul_le_mul_of_nonneg_right hL (sq_nonneg ‖h - p‖)
  nlinarith

/-- A readout that is constant on `M` inherits the bound on the distance. -/
theorem readout_le_of_infDist (hM : IsCompact M) (hne : M.Nonempty) {Y : Type*} [PseudoMetricSpace Y] {q : V → Y} {K : NNReal} (hq : LipschitzWith K q)
    {c : Y} (hc : ∀ p ∈ M, q p = c) (h : V) : dist (q h) c ≤ K * infDist h M := by
  obtain ⟨p, hp, hd⟩ := hM.exists_infDist_eq_dist hne h
  rw [hd, ← hc p hp]
  exact hq.dist_le_mul h p

end Certificates

/-! ### The circle, and every sphere -/

section Sphere

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- `(‖h‖² - b)² / 4`. -/
noncomputable def ringEnergy (b : ℝ) (h : V) : ℝ := (‖h‖ ^ 2 - b) ^ 2 / 4

/-- Its gradient `(‖h‖² - b) h`. -/
def ringGrad (b : ℝ) (h : V) : V := (‖h‖ ^ 2 - b) • h

/-- Its Hessian `2 h hᵀ + (‖h‖² - b) I`. -/
noncomputable def ringHess (b : ℝ) (h : V) : V →L[ℝ] V := (2 : ℝ) • (innerSL ℝ h).smulRight h + (‖h‖ ^ 2 - b) • ContinuousLinearMap.id ℝ V

theorem ringHess_apply (b : ℝ) (h v : V) : ringHess b h v = (2 * ⟪h, v⟫_ℝ) • h + (‖h‖ ^ 2 - b) • v := by
  simp [ringHess, smul_smul]

theorem hasFDerivAt_ringEnergy (b : ℝ) (h : V) : HasFDerivAt (ringEnergy b) (innerSL ℝ (ringGrad b h)) h := by
  have h1 := (((hasStrictFDerivAt_norm_sq h).hasFDerivAt.sub_const b).pow 2).mul_const (1 / 4 : ℝ)
  refine (h1.congr_fderiv ?_).congr_of_eventuallyEq (.of_forall fun x => by simp [ringEnergy]; ring)
  ext v
  simp [ringGrad, real_inner_smul_left]
  ring

theorem hasFDerivAt_ringGrad (b : ℝ) (h : V) : HasFDerivAt (ringGrad b) (ringHess b h) h := by
  refine (((hasStrictFDerivAt_norm_sq h).hasFDerivAt.sub_const b).smul (hasFDerivAt_id h)).congr_fderiv ?_
  ext v
  rw [ringHess_apply]
  simp [add_comm]

/-- **The energy `(‖h‖² - b)² / 4` is Morse–Bott along the sphere of radius `√b`.** -/
theorem sphere_isMorseBott {b : ℝ} (hb : 0 < b) : IsMorseBott (ringGrad b) (ringHess b) (sphere (0 : V) √b) := by
  have hs : ∀ p : V, p ∈ sphere (0 : V) √b ↔ ‖p‖ ^ 2 = b := fun p => by
    rw [mem_sphere_zero_iff_norm]
    exact ⟨fun h => by rw [h, Real.sq_sqrt hb.le], fun h => by rw [← h, Real.sqrt_sq (norm_nonneg p)]⟩
  refine ⟨fun p hp => by rw [ringGrad, (hs p).mp hp, sub_self, zero_smul], fun p hp v hv => ?_⟩
  have hp' := (hs p).mp hp
  have hp0 : p ≠ 0 := by rintro rfl; simp at hp'; exact hb.ne hp'
  rw [ringHess_apply, hp', sub_self, zero_smul, add_zero, smul_eq_zero, or_iff_left hp0] at hv
  have hpv : ⟪p, v⟫_ℝ = 0 := by linarith
  -- the great circle through `p` with velocity `v`
  rcases eq_or_ne v 0 with rfl | hv0
  · exact ⟨fun _ => p, rfl, hasDerivAt_const _ _, .of_forall fun _ => hp⟩
  set w := ‖v‖ / √b with hw
  have hb' : 0 < √b := Real.sqrt_pos.mpr hb
  have hv' : 0 < ‖v‖ := norm_pos_iff.mpr hv0
  have hw0 : w ≠ 0 := (div_pos hv' hb').ne'
  have hl : ∀ t : ℝ, HasDerivAt (fun t : ℝ => w * t) w t := fun t => by simpa using (hasDerivAt_id t).const_mul w
  refine ⟨fun t => Real.cos (w * t) • p + (Real.sin (w * t) / w) • v, by simp, ?_, .of_forall fun t => (hs _).mpr ?_⟩
  · have h1 := (((hl 0).cos).smul_const p).add ((((hl 0).sin).div_const w).smul_const v)
    exact h1.congr_deriv (by simp [hw0])
  · rw [norm_add_sq_real, norm_smul, norm_smul, mul_pow, mul_pow, real_inner_smul_left, real_inner_smul_right, hpv, hp', Real.norm_eq_abs,
      Real.norm_eq_abs, sq_abs, sq_abs, div_pow]
    have h1 : ‖v‖ ^ 2 = w ^ 2 * b := by rw [hw, div_pow, Real.sq_sqrt hb.le, div_mul_cancel₀ _ hb.ne']
    rw [h1]
    have h2 := Real.sin_sq_add_cos_sq (w * t)
    clear_value w
    field_simp
    linear_combination w * b * h2

/-- Its normal eigenvalue is `2 b`. -/
theorem sphere_normalBound {b : ℝ} (hb : 0 < b) : NormalBound (ringHess b) (sphere (0 : V) √b) (2 * b) := by
  intro p hp n hn
  have hp' : ‖p‖ ^ 2 = b := by rw [mem_sphere_zero_iff_norm.mp hp, Real.sq_sqrt hb.le]
  have hz : ∀ v, ringHess b p v = (2 * ⟪p, v⟫_ℝ) • p := fun v => by rw [ringHess_apply, hp', sub_self, zero_smul, add_zero]
  set v := n - (⟪p, n⟫_ℝ / b) • p with hv
  have h1 : ⟪p, v⟫_ℝ = 0 := by rw [hv, inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq, hp', div_mul_cancel₀ _ hb.ne', sub_self]
  have h2 : ⟪n, v⟫_ℝ = 0 := hn v (by rw [hz, h1, mul_zero, zero_smul])
  have h3 : v = 0 := by
    rw [← inner_self_eq_zero (𝕜 := ℝ)]
    nth_rewrite 1 [hv]
    rw [inner_sub_left, real_inner_smul_left, h1, h2, mul_zero, sub_zero]
  have h4 : (2 * ⟪p, n⟫_ℝ) • p = (2 * b) • n := by
    rw [sub_eq_zero.mp h3, real_inner_smul_right, real_inner_self_eq_norm_sq, hp', smul_smul]
    congr 1; field_simp
  rw [hz, h4, norm_smul, Real.norm_of_nonneg (by positivity)]

/-- At the origin the residual vanishes too, but the Hessian is `-b`: a root need not be a minimum. -/
theorem ring_origin (b : ℝ) (v : V) : ringGrad b (0 : V) = 0 ∧ ringHess b 0 v = -b • v := by
  constructor
  · simp [ringGrad]
  · rw [ringHess_apply]; simp

/-- For `b = 0` the distance from the minimum is the cube root of the residual, so no linear bound holds. -/
theorem ring_degenerate (h : V) : ‖ringGrad 0 h‖ = ‖h‖ ^ 3 := by
  rw [ringGrad, sub_zero, norm_smul, Real.norm_of_nonneg (sq_nonneg _)]; ring

end Sphere

/-! ### Least squares at zero residual -/

section LeastSquares

variable {V W : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] [CompleteSpace V] [NormedAddCommGroup W] [InnerProductSpace ℝ W] [CompleteSpace W]

/-- At zero residual the field `D† r` has the derivative `D† D`, if `D` is continuous at the point. It is the gradient of `‖r‖² / 2` where `D` is the
derivative of `r`; for the Hessian that has to hold near the point, and is assumed here only at it. -/
theorem hessian_least_squares {r : V → W} {D : V → V →L[ℝ] W} {h : V} (hr : HasFDerivAt r (D h) h) (hD : ContinuousAt D h) (h0 : r h = 0) :
    HasFDerivAt (fun x => ContinuousLinearMap.adjoint (D x) (r x)) (ContinuousLinearMap.adjoint (D h) ∘L D h) h := by
  have h1 : HasFDerivAt (fun x => ContinuousLinearMap.adjoint (D h) (r x)) (ContinuousLinearMap.adjoint (D h) ∘L D h) h :=
    (ContinuousLinearMap.adjoint (D h)).hasFDerivAt.comp h hr
  have h2 : HasFDerivAt (fun x => ContinuousLinearMap.adjoint (D x - D h) (r x)) (0 : V →L[ℝ] V) h := by
    rw [hasFDerivAt_iff_isLittleO]
    simp only [h0, map_zero, sub_zero]
    change (fun x => ContinuousLinearMap.adjoint (D x - D h) (r x) - 0) =o[𝓝 h] _
    simp only [sub_zero]
    have h3 : (fun x => r x) =O[𝓝 h] fun x => x - h := by simpa [h0] using hr.isBigO_sub
    have h4 : (fun x => D x - D h) =o[𝓝 h] fun _ => (1 : ℝ) := by
      rw [Asymptotics.isLittleO_one_iff]; simpa using hD.sub_const (D h)
    have h5 := h4.norm_left.mul_isBigO h3.norm_norm
    simp only [one_mul] at h5
    refine (Asymptotics.IsBigO.of_bound 1 (.of_forall fun x => ?_)).trans_isLittleO h5.of_norm_right
    rw [one_mul, norm_mul, norm_norm, norm_norm]
    exact (ContinuousLinearMap.le_opNorm _ _).trans_eq (by rw [(ContinuousLinearMap.adjoint (𝕜 := ℝ) (E := V) (F := W)).norm_map])
  refine ((h1.add h2).congr_fderiv (add_zero _)).congr_of_eventuallyEq (.of_forall fun x => ?_)
  simp [map_sub]

/-- **The kernel of `Dr† Dr` is the kernel of `Dr`.** -/
theorem ker_adjoint_comp_self (D : V →L[ℝ] W) (v : V) : (ContinuousLinearMap.adjoint D ∘L D) v = 0 ↔ D v = 0 := by
  refine ⟨fun h => ?_, fun h => by simp [h]⟩
  have : ⟪(ContinuousLinearMap.adjoint D ∘L D) v, v⟫_ℝ = ‖D v‖ ^ 2 := by
    rw [ContinuousLinearMap.comp_apply, ContinuousLinearMap.adjoint_inner_left, real_inner_self_eq_norm_sq]
  rw [h, inner_zero_left] at this
  exact norm_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp this.symm)

end LeastSquares

end Lenticulum
