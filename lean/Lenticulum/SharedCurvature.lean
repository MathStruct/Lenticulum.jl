import Lenticulum.SwitchDensity
import Mathlib.Analysis.Convex.Caratheodory
import Mathlib.Analysis.Convex.Topology
import Mathlib.Analysis.LocallyConvex.Separation
import Mathlib.LinearAlgebra.AffineSpace.FiniteDimensional
import Mathlib.MeasureTheory.Measure.Lebesgue.EqHaar

/-!
# What a shared curvature costs

`vault/Foundations/Universal Approximation by Switching Quadratics.md` §6. A hard switch `⨅ i, quad c l a z i` has finitely many quadratic branches
with the one curvature `l`.

* `best_offsets`: for given centres and curvature the smallest offsets that keep every branch above `f`, shifted together, give the smallest error.
* `error_limit_iff`: hard switches of curvature `l` come arbitrarily close to the error `ε` on a compact convex set exactly when a concave function lies
  between `f - l/2 ‖z‖²` and `f - l/2 ‖z‖² + 2 ε`. `gap_soft`: a soft switch needs this too. `quartic_not_attained`: the limit need not be reached.
* `volume_le_branches`: where `f` is concave each branch serves a part that lies in a ball of radius `2 √(ε / l)`, up to any small amount.
* `sphere_branches`: so the distance to a sphere needs `(1 / (4 ε)) ^ d` branches in dimension `d`.
-/

open Finset Filter Topology MeasureTheory Lenticulum.SoftSwitch Lenticulum.SwitchDensity
open scoped InnerProductSpace Pointwise

namespace Lenticulum.SharedCurvature

variable {E : Type*} [NormedAddCommGroup E] {ι : Type*} [Fintype ι] [Nonempty ι]

/-! ### The best offsets -/

/-- The smallest offset with which the branch at the centre `a` is above `f` on `K`, if `f - l/2 ‖· - a‖²` is
bounded above there (otherwise `sSup` gives 0). -/
noncomputable def bestOffset (f : E → ℝ) (l : ℝ) (K : Set E) (a : E) : ℝ := sSup ((fun z => f z - l / 2 * ‖z - a‖ ^ 2) '' K)

/-- The largest error of the switch with these offsets. It is never below `f`. Meant for a bounded error: `sSup` of an unbounded
set is 0. -/
noncomputable def bestGap (f : E → ℝ) (l : ℝ) (K : Set E) (a : ι → E) : ℝ :=
  sSup ((fun z => (⨅ i, quad (fun i => bestOffset f l K (a i)) l a z i) - f z) '' K)

theorem iInf_quad_sub (c : ι → ℝ) (l t : ℝ) (a : ι → E) (z : E) : ⨅ i, quad (fun i => c i - t) l a z i = (⨅ i, quad c l a z i) - t := by
  refine le_antisymm ?_ (le_ciInf fun i => ?_)
  · rw [le_sub_iff_add_le]
    refine le_ciInf fun i => ?_
    have := iInf_le_quad (quad (fun i => c i - t) l a z) i
    simp only [quad] at this ⊢
    linarith
  · have := iInf_le_quad (quad c l a z) i
    simp only [quad] at this ⊢
    linarith

/-- **The best offsets.** If some offsets give the error `ε`, then the offsets `bestOffset`, all lowered by half of `bestGap`, give an error that is not
larger. -/
theorem best_offsets {K : Set E} (hne : K.Nonempty) {f : E → ℝ} {l ε : ℝ} {a : ι → E} (hf : ∀ i, BddAbove ((fun z => f z - l / 2 * ‖z - a i‖ ^ 2) '' K))
    {c : ι → ℝ} (h : ∀ z ∈ K, |(⨅ i, quad c l a z i) - f z| ≤ ε) :
    (∀ z ∈ K, |(⨅ i, quad (fun i => bestOffset f l K (a i) - bestGap f l K a / 2) l a z i) - f z| ≤ bestGap f l K a / 2) ∧
      bestGap f l K a / 2 ≤ ε := by
  have h1 : ∀ i, bestOffset f l K (a i) ≤ c i + ε := fun i => by
    refine csSup_le (hne.image _) ?_
    rintro _ ⟨z, hz, rfl⟩
    have h2 := iInf_le_quad (quad c l a z) i
    have h3 := abs_le.1 (h z hz)
    have h4 : quad c l a z i = c i + l / 2 * ‖z - a i‖ ^ 2 := rfl
    linarith
  have h2 : ∀ z ∈ K, f z ≤ ⨅ i, quad (fun i => bestOffset f l K (a i)) l a z i := fun z hz => le_ciInf fun i => by
    have := le_csSup (hf i) ⟨z, hz, rfl⟩
    simp only [quad, bestOffset] at this ⊢
    linarith
  have h3 : ∀ z ∈ K, (⨅ i, quad (fun i => bestOffset f l K (a i)) l a z i) - f z ≤ 2 * ε := fun z hz => by
    have h4 : (⨅ i, quad (fun i => bestOffset f l K (a i)) l a z i) - ε ≤ ⨅ i, quad c l a z i := le_ciInf fun i => by
      have h5 := iInf_le_quad (quad (fun i => bestOffset f l K (a i)) l a z) i
      have h6 := h1 i
      simp only [quad] at h5 ⊢
      linarith
    have h5 := abs_le.1 (h z hz)
    linarith
  have hb : BddAbove ((fun z => (⨅ i, quad (fun i => bestOffset f l K (a i)) l a z i) - f z) '' K) := ⟨2 * ε, by rintro _ ⟨z, hz, rfl⟩; exact h3 z hz⟩
  have h4 : bestGap f l K a ≤ 2 * ε := csSup_le (hne.image _) (by rintro _ ⟨z, hz, rfl⟩; exact h3 z hz)
  refine ⟨fun z hz => ?_, by linarith⟩
  have h5 : (⨅ i, quad (fun i => bestOffset f l K (a i)) l a z i) - f z ≤ bestGap f l K a := le_csSup hb ⟨z, hz, rfl⟩
  have h6 := h2 z hz
  rw [iInf_quad_sub, abs_le]
  constructor <;> linarith

/-! ### The limit for any number of branches -/

variable [InnerProductSpace ℝ E]

/-- `f` without the shared curvature. -/
noncomputable def tilt (l : ℝ) (f : E → ℝ) (z : E) : ℝ := f z - l / 2 * ‖z‖ ^ 2

/-- A concave function lies between `f - l/2 ‖z‖²` and `f - l/2 ‖z‖² + 2 ε` on `K`. Equivalently, the smallest concave function above `f - l/2 ‖z‖²` is at most
`2 ε` above it. -/
def ConcaveGap (l : ℝ) (f : E → ℝ) (K : Set E) (ε : ℝ) : Prop := ∃ g : E → ℝ, ConcaveOn ℝ K g ∧ ∀ z ∈ K, tilt l f z ≤ g z ∧ g z ≤ tilt l f z + 2 * ε

omit [Fintype ι] [Nonempty ι] in
theorem quad_eq (c : ι → ℝ) (l : ℝ) (a : ι → E) (z : E) (i : ι) : quad c l a z i = c i + l / 2 * ‖a i‖ ^ 2 - l * ⟪a i, z⟫_ℝ + l / 2 * ‖z‖ ^ 2 := by
  rw [quad, norm_sub_sq_real, real_inner_comm]; ring

omit [Fintype ι] [Nonempty ι] in
theorem quad_combo (c : ι → ℝ) (l : ℝ) (a : ι → E) {x y : E} {p q : ℝ} (hpq : p + q = 1) (i : ι) :
    quad c l a (p • x + q • y) i - l / 2 * ‖p • x + q • y‖ ^ 2 = p * (quad c l a x i - l / 2 * ‖x‖ ^ 2) + q * (quad c l a y i - l / 2 * ‖y‖ ^ 2) := by
  obtain rfl : q = 1 - p := by linarith
  simp only [quad_eq, inner_add_right, inner_smul_right]
  ring

theorem concaveOn_hard (c : ι → ℝ) (l : ℝ) (a : ι → E) {K : Set E} (hK : Convex ℝ K) : ConcaveOn ℝ K (tilt l fun z => ⨅ i, quad c l a z i) := by
  refine ⟨hK, fun x _ y _ p q hp hq hpq => ?_⟩
  change _ ≤ (⨅ i, quad c l a (p • x + q • y) i) - l / 2 * ‖p • x + q • y‖ ^ 2
  rw [le_sub_iff_add_le]
  refine le_ciInf fun i => ?_
  have h1 := mul_le_mul_of_nonneg_left (iInf_le_quad (quad c l a x) i) hp
  have h2 := mul_le_mul_of_nonneg_left (iInf_le_quad (quad c l a y) i) hq
  have h3 := quad_combo c l a (x := x) (y := y) hpq i
  simp only [tilt, smul_eq_mul]
  linarith

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] in
/-- The soft minimum lies below its tangents. -/
theorem softMin_le_tangent {T : ℝ} (hT : 0 < T) (e d : ι → ℝ) : softMin T d ≤ softMin T e + ∑ i, Real.exp (-e i / T) / SoftSwitch.partition T e * (d i - e i) := by
  have hZ := partition_pos T e
  have hp : ∑ i, Real.exp (-e i / T) / SoftSwitch.partition T e = 1 := by rw [← sum_div]; exact div_self hZ.ne'
  have h1 := convexOn_exp.map_sum_le (t := univ) (w := fun i => Real.exp (-e i / T) / SoftSwitch.partition T e) (p := fun i => -(d i - e i) / T)
    (fun i _ => (div_pos (Real.exp_pos _) hZ).le) hp (fun _ _ => trivial)
  simp only [smul_eq_mul] at h1
  have h2 : ∑ i, Real.exp (-e i / T) / SoftSwitch.partition T e * Real.exp (-(d i - e i) / T) = SoftSwitch.partition T d / SoftSwitch.partition T e := by
    conv_rhs => rw [SoftSwitch.partition, sum_div]
    refine sum_congr rfl fun i _ => ?_
    rw [div_mul_eq_mul_div, ← Real.exp_add]
    congr 2
    ring
  rw [h2] at h1
  have h3 := (Real.le_log_iff_exp_le (div_pos (partition_pos T d) hZ)).2 h1
  rw [Real.log_div (partition_pos T d).ne' hZ.ne'] at h3
  have h4 : ∑ i, Real.exp (-e i / T) / SoftSwitch.partition T e * (-(d i - e i) / T) = -(∑ i, Real.exp (-e i / T) / SoftSwitch.partition T e * (d i - e i)) / T := by
    rw [← sum_neg_distrib, sum_div]
    exact sum_congr rfl fun i _ => by ring
  rw [h4, div_le_iff₀ hT] at h3
  simp only [softMin]
  linarith

theorem concaveOn_soft {T : ℝ} (hT : 0 < T) (c : ι → ℝ) (l : ℝ) (a : ι → E) {K : Set E} (hK : Convex ℝ K) :
    ConcaveOn ℝ K (tilt l fun z => softMin T (quad c l a z)) := by
  refine ⟨hK, fun x _ y _ p q hp hq hpq => ?_⟩
  set m := p • x + q • y with hm
  have hZ := partition_pos T (quad c l a m)
  set w : ι → ℝ := fun i => Real.exp (-quad c l a m i / T) / SoftSwitch.partition T (quad c l a m) with hw
  have hw1 : ∑ i, w i = 1 := by rw [hw, ← sum_div]; exact div_self hZ.ne'
  have h1 := mul_le_mul_of_nonneg_left (softMin_le_tangent hT (quad c l a m) (quad c l a x)) hp
  have h2 := mul_le_mul_of_nonneg_left (softMin_le_tangent hT (quad c l a m) (quad c l a y)) hq
  have h3 : p * ∑ i, w i * (quad c l a x i - quad c l a m i) + q * ∑ i, w i * (quad c l a y i - quad c l a m i) =
      p * (l / 2 * ‖x‖ ^ 2) + q * (l / 2 * ‖y‖ ^ 2) - l / 2 * ‖m‖ ^ 2 := by
    rw [mul_sum, mul_sum, ← sum_add_distrib]
    have h4 : ∀ i, p * (w i * (quad c l a x i - quad c l a m i)) + q * (w i * (quad c l a y i - quad c l a m i)) =
        w i * (p * (l / 2 * ‖x‖ ^ 2) + q * (l / 2 * ‖y‖ ^ 2) - l / 2 * ‖m‖ ^ 2) := fun i => by
      have h5 := quad_combo c l a (x := x) (y := y) hpq i
      rw [← hm] at h5
      have h6 : quad c l a m i = p * quad c l a m i + q * quad c l a m i := by rw [← add_mul, hpq, one_mul]
      linear_combination w i * (h6 - h5)
    simp only [h4]
    rw [← sum_mul, hw1, one_mul]
  have h7 : p * softMin T (quad c l a m) + q * softMin T (quad c l a m) = softMin T (quad c l a m) := by rw [← add_mul, hpq, one_mul]
  simp only [tilt, smul_eq_mul]
  simp only [mul_add] at h1 h2
  linarith

omit [Fintype ι] [Nonempty ι] in
theorem concaveGap_of_error {l ε : ℝ} {f S : E → ℝ} {K : Set E} (hS : ConcaveOn ℝ K (tilt l S)) (h : ∀ z ∈ K, |S z - f z| ≤ ε) : ConcaveGap l f K ε := by
  refine ⟨fun z => tilt l S z + ε, hS.add_const ε, fun z hz => ?_⟩
  have := abs_le.1 (h z hz)
  simp only [tilt]
  constructor <;> linarith

theorem gap_hard {l ε : ℝ} {f : E → ℝ} {K : Set E} (hK : Convex ℝ K) {c : ι → ℝ} {a : ι → E} (h : ∀ z ∈ K, |(⨅ i, quad c l a z i) - f z| ≤ ε) :
    ConcaveGap l f K ε := concaveGap_of_error (concaveOn_hard c l a hK) h

/-- **The same lower bound holds for soft switches**, at every temperature. Unlike for hard switches it need not be the infimum at a fixed temperature. -/
theorem gap_soft {T l ε : ℝ} (hT : 0 < T) {f : E → ℝ} {K : Set E} (hK : Convex ℝ K) {c : ι → ℝ} {a : ι → E}
    (h : ∀ z ∈ K, |softMin T (quad c l a z) - f z| ≤ ε) : ConcaveGap l f K ε := concaveGap_of_error (concaveOn_soft hT c l a hK) h

omit [Fintype ι] [Nonempty ι] in
/-- What the gap says about two points: the chord of `f - l/2 ‖z‖²` is at most `2 ε` above the function. -/
theorem ConcaveGap.chord {l ε : ℝ} {f : E → ℝ} {K : Set E} (h : ConcaveGap l f K ε) {x y : E} (hx : x ∈ K) (hy : y ∈ K) {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q)
    (hpq : p + q = 1) : p * tilt l f x + q * tilt l f y ≤ tilt l f (p • x + q • y) + 2 * ε := by
  obtain ⟨g, hg, h1⟩ := h
  have h2 := hg.2 hx hy hp hq hpq
  simp only [smul_eq_mul] at h2
  have h3 := mul_le_mul_of_nonneg_left (h1 x hx).1 hp
  have h4 := mul_le_mul_of_nonneg_left (h1 y hy).1 hq
  have h5 := (h1 _ (hg.1 hx hy hp hq hpq)).2
  linarith

omit [Fintype ι] [Nonempty ι] [NormedAddCommGroup E] [InnerProductSpace ℝ E] in
/-- In finite dimension the convex hull of a compact set is compact: by Carathéodory's theorem it is an image of finitely many copies of the set. -/
theorem isCompact_convexHull {G : Type*} [NormedAddCommGroup G] [NormedSpace ℝ G] [FiniteDimensional ℝ G] {K : Set G} (hK : IsCompact K) :
    IsCompact (convexHull ℝ K) := by
  classical
  rcases K.eq_empty_or_nonempty with rfl | ⟨x₀, hx₀⟩
  · simp
  let n := Module.finrank ℝ G + 1
  let φ : (Fin n → ℝ) × (Fin n → G) → G := fun p => ∑ i, p.1 i • p.2 i
  have hφ : Continuous φ := by fun_prop
  have hΔ : IsCompact {w : Fin n → ℝ | (∀ i, 0 ≤ w i) ∧ ∑ i, w i = 1} := by
    refine (isCompact_univ_pi fun _ : Fin n => isCompact_Icc (a := (0 : ℝ)) (b := 1)).of_isClosed_subset ?_ fun w hw i _ =>
      ⟨hw.1 i, hw.2 ▸ single_le_sum (fun j _ => hw.1 j) (mem_univ i)⟩
    exact (isClosed_le (continuous_const (y := (0 : Fin n → ℝ))) continuous_id).inter (isClosed_eq (by fun_prop) continuous_const)
  have hc : IsCompact ({w : Fin n → ℝ | (∀ i, 0 ≤ w i) ∧ ∑ i, w i = 1} ×ˢ Set.univ.pi fun _ : Fin n => K) := hΔ.prod (isCompact_univ_pi fun _ => hK)
  convert hc.image hφ using 1
  refine Set.Subset.antisymm (fun x hx => ?_) ?_
  · obtain ⟨κ, _, z, w, hz, hind, hw, hw1, rfl⟩ := eq_pos_convex_span_of_mem_convexHull hx
    have hcard : Fintype.card κ ≤ Fintype.card (Fin n) := by
      rw [Fintype.card_fin]
      rcases Nat.eq_zero_or_eq_succ_pred (Fintype.card κ) with h0 | h0
      · omega
      · have h1 := hind.finrank_vectorSpan h0
        have h2 := Submodule.finrank_le (vectorSpan ℝ (Set.range z))
        omega
    obtain ⟨j⟩ := Function.Embedding.nonempty_of_card_le hcard
    refine ⟨(Function.extend j w 0, Function.extend j z fun _ => x₀), ⟨⟨fun i => ?_, ?_⟩, fun i _ => ?_⟩, ?_⟩
    · by_cases h : ∃ k, j k = i
      · obtain ⟨k, rfl⟩ := h
        simpa [j.injective.extend_apply] using (hw k).le
      · simp [Function.extend_apply' _ _ _ h]
    · change ∑ i, Function.extend j w 0 i = 1
      rw [← hw1, ← sum_subset (subset_univ (univ.map j)) fun i _ hi => ?_, sum_map]
      · simp [j.injective.extend_apply]
      · exact Function.extend_apply' _ _ _ fun ⟨k, hk⟩ => hi (mem_map.2 ⟨k, mem_univ k, hk⟩)
    · by_cases h : ∃ k, j k = i
      · obtain ⟨k, rfl⟩ := h
        simpa [j.injective.extend_apply] using hz ⟨k, rfl⟩
      · simpa [Function.extend_apply' _ _ _ h] using hx₀
    · change ∑ i, Function.extend j w 0 i • Function.extend j z (fun _ => x₀) i = _
      rw [← sum_subset (subset_univ (univ.map j)) fun i _ hi => ?_, sum_map]
      · simp [j.injective.extend_apply]
      · rw [Function.extend_apply' _ _ _ fun ⟨k, hk⟩ => hi (mem_map.2 ⟨k, mem_univ k, hk⟩)]
        exact zero_smul _ _
  · rintro _ ⟨⟨w, z⟩, ⟨hw, hz⟩, rfl⟩
    exact (convex_convexHull ℝ K).sum_mem (fun i _ => hw.1 i) hw.2 fun i _ => subset_convexHull ℝ K (hz i trivial)

omit [Fintype ι] [Nonempty ι] in
/-- A concave function above a continuous `u` on a compact convex set can be replaced near each point by an affine one above `u`. -/
theorem exists_affine_above [FiniteDimensional ℝ E] {K : Set E} (hK : IsCompact K) {u g : E → ℝ} (hu : ContinuousOn u K)
    (hg : ConcaveOn ℝ K g) (hug : ∀ z ∈ K, u z ≤ g z) {z : E} (hz : z ∈ K) {t : ℝ} (ht : g z < t) :
    ∃ (v : E) (b : ℝ), (∀ x ∈ K, u x ≤ ⟪v, x⟫_ℝ + b) ∧ ⟪v, z⟫_ℝ + b < t := by
  let G : Set (E × ℝ) := convexHull ℝ ((fun x => (x, u x)) '' K)
  have hG : IsCompact G := isCompact_convexHull (hK.image_of_continuousOn (continuousOn_id.prodMk hu))
  let C : Set (E × ℝ) := G + ({0} : Set E) ×ˢ Set.Iic (0 : ℝ)
  have hCc : IsClosed C := (isClosed_singleton.prod isClosed_Iic).add_left_of_isCompact hG
  have hCv : Convex ℝ C := (convex_convexHull ℝ _).add ((convex_singleton 0).prod (convex_Iic 0))
  have hsub : G ⊆ {p | p.1 ∈ K ∧ p.2 ≤ g p.1} := convexHull_min (by rintro _ ⟨x, hx, rfl⟩; exact ⟨hx, hug x hx⟩) hg.convex_hypograph
  have hnot : (z, t) ∉ C := by
    rintro ⟨p, hp, q, ⟨hq1, hq2⟩, hpq⟩
    have h1 := hsub hp
    have h2 : p.1 + q.1 = z := congrArg Prod.fst hpq
    have h3 : p.2 + q.2 = t := congrArg Prod.snd hpq
    rw [Set.mem_singleton_iff.1 hq1, add_zero] at h2
    have h4 : q.2 ≤ 0 := hq2
    have h5 := h1.2
    rw [h2] at h5
    linarith
  obtain ⟨L, r, hL, hr⟩ := geometric_hahn_banach_closed_point hCv hCc hnot
  have hmem : ∀ x ∈ K, ∀ s ≤ (0 : ℝ), (x, u x + s) ∈ C := fun x hx s hs =>
    ⟨(x, u x), subset_convexHull ℝ _ ⟨x, hx, rfl⟩, (0, s), ⟨rfl, hs⟩, by simp⟩
  have hsplit : ∀ x s, L (x, s) = L (x, 0) + s * L (0, 1) := fun x s => by
    have : ((x, s) : E × ℝ) = (x, 0) + s • (0, 1) := by simp
    rw [this, map_add, map_smul, smul_eq_mul]
  have hα : 0 < L (0, 1) := by
    have h1 := hL _ (hmem z hz 0 le_rfl)
    rw [add_zero, hsplit] at h1
    rw [hsplit] at hr
    have h2 := (hug z hz).trans_lt ht
    nlinarith
  let A : E →L[ℝ] ℝ := L.comp (ContinuousLinearMap.inl ℝ E ℝ)
  have hA : ∀ x, L (x, 0) = ⟪(InnerProductSpace.toDual ℝ E).symm A, x⟫_ℝ := fun x => by
    rw [InnerProductSpace.toDual_symm_apply]; rfl
  refine ⟨-(L (0, 1))⁻¹ • (InnerProductSpace.toDual ℝ E).symm A, r / L (0, 1), fun x hx => ?_, ?_⟩
  · have h1 := hL _ (hmem x hx 0 le_rfl)
    rw [add_zero, hsplit, hA] at h1
    rw [inner_smul_left, conj_trivial, neg_mul, ← sub_eq_neg_add, inv_mul_eq_div, ← sub_div, le_div_iff₀ hα]
    linarith
  · rw [hsplit, hA] at hr
    rw [inner_smul_left, conj_trivial, neg_mul, ← sub_eq_neg_add, inv_mul_eq_div, ← sub_div, div_lt_iff₀ hα]
    linarith

omit [Fintype ι] [Nonempty ι] in
/-- **The limit of a shared curvature.** On a compact convex set, hard switches of curvature `l` with enough branches come arbitrarily close to the
error `ε`, exactly when a concave function lies between `f - l/2 ‖z‖²` and `f - l/2 ‖z‖² + 2 ε`. -/
theorem error_limit_iff [FiniteDimensional ℝ E] {K : Set E} (hK : IsCompact K) (hKc : Convex ℝ K) (hne : K.Nonempty) {f : E → ℝ} (hf : ContinuousOn f K)
    {l : ℝ} (hl : 0 < l) (ε : ℝ) :
    (∀ δ > 0, ∃ (ι : Type) (_ : Fintype ι) (_ : Nonempty ι) (c : ι → ℝ) (a : ι → E), ∀ z ∈ K, |(⨅ i, quad c l a z i) - f z| ≤ ε + δ) ↔
      ConcaveGap l f K ε := by
  constructor
  · intro h
    have h1 : ∀ n : ℕ, ConcaveGap l f K (ε + 1 / (n + 1 : ℝ)) := fun n => by
      obtain ⟨ι, _, _, c, a, h2⟩ := h (1 / (n + 1 : ℝ)) (by positivity)
      exact gap_hard hKc h2
    choose g hg hb using h1
    have hbdd : ∀ z ∈ K, BddBelow (Set.range fun n => g n z) := fun z hz => ⟨tilt l f z, by rintro _ ⟨n, rfl⟩; exact (hb n z hz).1⟩
    refine ⟨fun z => ⨅ n, g n z, ⟨hKc, fun x hx y hy p q hp hq hpq => le_ciInf fun n => ?_⟩, fun z hz => ⟨le_ciInf fun n => (hb n z hz).1, ?_⟩⟩
    · refine le_trans ?_ ((hg n).2 hx hy hp hq hpq)
      exact add_le_add (mul_le_mul_of_nonneg_left (ciInf_le (hbdd x hx) n) hp) (mul_le_mul_of_nonneg_left (ciInf_le (hbdd y hy) n) hq)
    · refine le_of_forall_pos_le_add fun η hη => ?_
      obtain ⟨n, hn⟩ := exists_nat_one_div_lt (half_pos hη)
      have h2 := (ciInf_le (hbdd z hz) n).trans (hb n z hz).2
      linarith
  · rintro ⟨g, hg, hb⟩ δ hδ
    have hu : ContinuousOn (tilt l f) K := hf.sub (by fun_prop)
    have h1 : ∀ z : K, ∃ (v : E) (b : ℝ), (∀ x ∈ K, tilt l f x ≤ ⟪v, x⟫_ℝ + b) ∧ ⟪v, (z : E)⟫_ℝ + b < tilt l f z + 2 * ε + 2 * δ := fun z =>
      exists_affine_above hK hu hg (fun x hx => (hb x hx).1) z.2 (by have := (hb z z.2).2; linarith)
    choose v b hvb hz using h1
    have h2 : ∀ z : K, ∀ᶠ x in 𝓝[K] (z : E), ⟪v z, x⟫_ℝ + b z < tilt l f x + 2 * ε + 2 * δ := fun z => by
      have h3 : ContinuousWithinAt (fun x => ⟪v z, x⟫_ℝ + b z) K z := by fun_prop
      have h4 : ContinuousWithinAt (fun x => tilt l f x + 2 * ε + 2 * δ) K z := ((hu z z.2).add_const _).add_const _
      exact h3.eventually_lt h4 (hz z)
    obtain ⟨s, hs⟩ := hK.elim_nhdsWithin_subcover' (fun z hz => {x | ⟪v ⟨z, hz⟩, x⟫_ℝ + b ⟨z, hz⟩ < tilt l f x + 2 * ε + 2 * δ}) fun z hz => h2 ⟨z, hz⟩
    have hsne : s.Nonempty := by
      obtain ⟨z, hz⟩ := hne
      obtain ⟨i, hi, -⟩ := Set.mem_iUnion₂.1 (hs hz)
      exact ⟨i, hi⟩
    have : Nonempty (Fin s.card) := ⟨⟨0, hsne.card_pos⟩⟩
    let w : Fin s.card → K := fun i => (s.equivFin.symm i : K)
    refine ⟨Fin s.card, inferInstance, inferInstance, fun i => b (w i) - ε - δ - l / 2 * ‖(-l⁻¹) • v (w i)‖ ^ 2, fun i => (-l⁻¹) • v (w i), fun z hz => ?_⟩
    have hq : ∀ i, quad (fun i => b (w i) - ε - δ - l / 2 * ‖(-l⁻¹) • v (w i)‖ ^ 2) l (fun i => (-l⁻¹) • v (w i)) z i =
        ⟪v (w i), z⟫_ℝ + b (w i) - ε - δ + l / 2 * ‖z‖ ^ 2 := fun i => by
      rw [quad_eq, inner_smul_left]
      simp only [conj_trivial]
      field_simp
      ring
    rw [abs_le]
    constructor
    · rw [le_sub_iff_add_le]
      refine le_ciInf fun i => ?_
      have := hvb (w i) z hz
      rw [hq]
      simp only [tilt] at this
      linarith
    · obtain ⟨i, hi, h3⟩ := Set.mem_iUnion₂.1 (hs hz)
      have h4 := iInf_le_quad (quad (fun i => b (w i) - ε - δ - l / 2 * ‖(-l⁻¹) • v (w i)‖ ^ 2) l (fun i => (-l⁻¹) • v (w i)) z) (s.equivFin ⟨i, hi⟩)
      have h5 : w (s.equivFin ⟨i, hi⟩) = i := by simp [w]
      rw [hq, h5] at h4
      have h6 : ⟪v i, z⟫_ℝ + b i < tilt l f z + 2 * ε + 2 * δ := h3
      simp only [tilt] at h6
      linarith

/-- **The limit need not be reached**: `l/2 z² - z⁴` on `[-1, 1]` has the limit 0 (`quartic_gap`), but no hard switch of curvature `l` equals it. -/
theorem quartic_not_attained (l : ℝ) (c : ι → ℝ) (a : ι → ℝ) : ¬∀ z ∈ Set.Icc (-1 : ℝ) 1, ⨅ i, quad c l a z i = l / 2 * z ^ 2 - z ^ 4 := by
  intro h
  have h1 : ∀ z : Set.Icc (-1 : ℝ) 1, ∃ i, quad c l a z i = l / 2 * (z : ℝ) ^ 2 - (z : ℝ) ^ 4 := fun z => by
    obtain ⟨i, hi⟩ := exists_eq_ciInf_of_finite (f := quad c l a (z : ℝ))
    exact ⟨i, hi.trans (h z z.2)⟩
  choose i hi using h1
  have : Infinite (Set.Icc (-1 : ℝ) 1) := (Set.Icc_infinite (by norm_num)).to_subtype
  obtain ⟨x, y, hxy, hi'⟩ := Finite.exists_ne_map_eq_of_infinite i
  have h2 := hi y
  rw [← hi'] at h2
  have hm : (1 / 2 : ℝ) • ((x : ℝ) + y) ∈ Set.Icc (-1 : ℝ) 1 := by
    obtain ⟨hx1, hx2⟩ := x.2
    obtain ⟨hy1, hy2⟩ := y.2
    constructor <;> simp only [smul_eq_mul] <;> linarith
  have h3 := iInf_le_quad (quad c l a ((1 / 2 : ℝ) • ((x : ℝ) + y))) (i x)
  rw [h _ hm, quad_midpoint, hi x, h2] at h3
  have h4 : (x : ℝ) - y ≠ 0 := sub_ne_zero.2 fun e => hxy (Subtype.ext e)
  simp only [smul_eq_mul, Real.norm_eq_abs, sq_abs] at h3
  have h5 : 0 < ((x : ℝ) - y) ^ 2 := by positivity
  nlinarith [mul_nonneg h5.le (sq_nonneg ((x : ℝ) + y)), mul_pos h5 h5]

omit [Fintype ι] [Nonempty ι] in
theorem quartic_gap (l : ℝ) : ConcaveGap l (fun z : ℝ => l / 2 * z ^ 2 - z ^ 4) (Set.Icc (-1) 1) 0 := by
  have h1 : ConvexOn ℝ (Set.Icc (-1 : ℝ) 1) fun z : ℝ => z ^ 4 := (Even.convexOn_pow (by decide)).subset (Set.subset_univ _) (convex_Icc _ _)
  refine ⟨fun z => -z ^ 4, h1.neg, fun z _ => ?_⟩
  simp only [tilt, Real.norm_eq_abs, sq_abs]
  constructor <;> linarith

/-! ### The number of branches -/

omit [Nonempty ι] in
/-- Where `f` is concave, the part served by one branch lies in a ball of any radius above `2 √(ε / l)`. -/
theorem cell_subset_ball {U : Set E} {f : E → ℝ} (hf : ConcaveOn ℝ U f) {l ε R : ℝ} (hl : 0 < l) (hR : 0 < R) (hlR : 4 * ε < l * R ^ 2) {c : ι → ℝ} {a : ι → E}
    (h : ∀ z ∈ U, |(⨅ i, quad c l a z i) - f z| ≤ ε) (i : ι) : ∃ x, {z ∈ U | ⨅ j, quad c l a z j = quad c l a z i} ⊆ Metric.closedBall x R := by
  rcases U.eq_empty_or_nonempty with rfl | hne
  · exact ⟨0, by simp⟩
  have hε : 0 ≤ ε := by obtain ⟨z, hz⟩ := hne; exact (abs_nonneg _).trans (h z hz)
  let e : E → ℝ := fun z => quad c l a z i - f z
  have he : ∀ z ∈ U, -ε ≤ e z := fun z hz => by
    have h1 := iInf_le_quad (quad c l a z) i
    have h2 := abs_le.1 (h z hz)
    simp only [e]; linarith
  have hb : BddBelow (e '' U) := ⟨-ε, by rintro _ ⟨z, hz, rfl⟩; exact he z hz⟩
  have hm : -ε ≤ sInf (e '' U) := le_csInf (hne.image _) (by rintro _ ⟨z, hz, rfl⟩; exact he z hz)
  set m := sInf (e '' U)
  set S := l * R ^ 2 / 2 with hS
  have hS0 : 0 < S := by positivity
  set ρ := S - 2 * ε with hρ
  have hρ0 : 0 < ρ := by rw [hρ, hS]; linarith
  set θ := ρ / (2 * S) with hθ
  have hθ0 : 0 < θ := by positivity
  have hθS : S * θ = ρ / 2 := by rw [hθ]; field_simp
  have hθ1 : θ < 1 := by rw [hθ, div_lt_one (by positivity)]; linarith
  obtain ⟨_, ⟨x, hx, rfl⟩, hxm⟩ := exists_lt_of_csInf_lt (hne.image e) (lt_add_of_pos_right m (by positivity : 0 < θ * (ρ / 2)))
  refine ⟨x, fun z hz => ?_⟩
  obtain ⟨hzU, hzi⟩ := hz
  have hez : e z ≤ ε := by
    have := abs_le.1 (h z hzU)
    rw [hzi] at this
    exact this.2
  have hw := hf.1 hx hzU (by linarith : (0 : ℝ) ≤ 1 - θ) hθ0.le (by ring)
  have h1 : m ≤ e ((1 - θ) • x + θ • z) := csInf_le hb ⟨_, hw, rfl⟩
  have h2 := hf.2 hx hzU (by linarith : (0 : ℝ) ≤ 1 - θ) hθ0.le (by ring)
  have h3 := quad_combo c l a (x := x) (y := z) (by ring : 1 - θ + θ = 1) i
  have h4 : ‖(1 - θ) • x + θ • z‖ ^ 2 = (1 - θ) * ‖x‖ ^ 2 + θ * ‖z‖ ^ 2 - θ * (1 - θ) * ‖x - z‖ ^ 2 := by
    rw [norm_add_sq_real, norm_sub_sq_real, norm_smul, norm_smul, inner_smul_left, inner_smul_right, mul_pow, mul_pow]
    simp only [Real.norm_eq_abs, sq_abs, conj_trivial]
    ring
  rw [h4] at h3
  simp only [smul_eq_mul] at h2
  have h5 : m ≤ (1 - θ) * e x + θ * e z - l / 2 * (θ * (1 - θ) * ‖x - z‖ ^ 2) := by
    simp only [e] at h1 ⊢
    linarith
  have h6 : (1 - θ) * e x ≤ (1 - θ) * (m + θ * (ρ / 2)) := mul_le_mul_of_nonneg_left hxm.le (by linarith)
  have h7 : θ * e z ≤ θ * ε := mul_le_mul_of_nonneg_left hez hθ0.le
  have h8 : θ * ((1 - θ) * (l / 2 * ‖x - z‖ ^ 2)) ≤ θ * ((1 - θ) * S) := by
    have h9 : (1 - θ) * S = 2 * ε + ρ / 2 := by rw [sub_mul, mul_comm θ S, hθS]; rw [hρ]; ring
    rw [h9]
    have h10 : θ * (-ε) ≤ θ * m := mul_le_mul_of_nonneg_left hm hθ0.le
    have h11 : 0 ≤ θ * θ * (ρ / 2) := by positivity
    nlinarith
  have h9 := le_of_mul_le_mul_left (le_of_mul_le_mul_left h8 hθ0) (by linarith : 0 < 1 - θ)
  rw [Metric.mem_closedBall, dist_comm, dist_eq_norm]
  refine abs_le_of_sq_le_sq' ?_ hR.le |>.2
  rw [hS] at h9
  nlinarith

variable [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E]

/-- **The number of branches.** On a set where `f` is concave, `N` branches with the shared curvature `l` and the error `ε` serve at most `N` times the
volume of a ball of radius `2 √(ε / l)`. -/
theorem volume_le_branches (μ : Measure E) [μ.IsAddHaarMeasure] {U : Set E} {f : E → ℝ} (hf : ConcaveOn ℝ U f) {l ε : ℝ} (hl : 0 < l) (hε : 0 ≤ ε)
    {c : ι → ℝ} {a : ι → E} (h : ∀ z ∈ U, |(⨅ i, quad c l a z i) - f z| ≤ ε) :
    μ.real U ≤ Fintype.card ι * (2 * √(ε / l)) ^ Module.finrank ℝ E * μ.real (Metric.ball 0 1) := by
  have h1 : ∀ R > 2 * √(ε / l), μ.real U ≤ Fintype.card ι * R ^ Module.finrank ℝ E * μ.real (Metric.ball 0 1) := fun R hR => by
    have hR0 : 0 < R := lt_of_le_of_lt (by positivity) hR
    have hlR : 4 * ε < l * R ^ 2 := by
      have h2 : (2 * √(ε / l)) ^ 2 < R ^ 2 := by gcongr
      rw [mul_pow, Real.sq_sqrt (by positivity)] at h2
      have h3 := mul_lt_mul_of_pos_left h2 hl
      have h4 : l * (2 ^ 2 * (ε / l)) = 4 * ε := by field_simp; ring
      linarith
    choose x hx using cell_subset_ball hf hl hR0 hlR h
    have h2 : U ⊆ ⋃ i, Metric.closedBall (x i) R := fun z hz => by
      obtain ⟨i, hi⟩ := exists_eq_ciInf_of_finite (f := quad c l a z)
      exact Set.mem_iUnion.2 ⟨i, hx i ⟨hz, hi.symm⟩⟩
    have h3 : ∀ i, μ.real (Metric.closedBall (x i) R) = R ^ Module.finrank ℝ E * μ.real (Metric.ball 0 1) := fun i => by
      rw [measureReal_def, Measure.addHaar_closedBall μ (x i) hR0.le, ENNReal.toReal_mul, ENNReal.toReal_ofReal (by positivity), measureReal_def]
    calc μ.real U ≤ μ.real (⋃ i, Metric.closedBall (x i) R) :=
          measureReal_mono h2 ((measure_iUnion_fintype_le _ _).trans_lt (ENNReal.sum_lt_top.2 fun i _ => measure_closedBall_lt_top)).ne
      _ ≤ ∑ i, μ.real (Metric.closedBall (x i) R) := measureReal_iUnion_fintype_le _
      _ = _ := by simp only [h3, sum_const, card_univ, nsmul_eq_mul]; ring
  have h2 : Tendsto (fun R : ℝ => Fintype.card ι * R ^ Module.finrank ℝ E * μ.real (Metric.ball (0 : E) 1)) (𝓝[>] (2 * √(ε / l)))
      (𝓝 (Fintype.card ι * (2 * √(ε / l)) ^ Module.finrank ℝ E * μ.real (Metric.ball 0 1))) := by
    have h3 : Continuous fun R : ℝ => Fintype.card ι * R ^ Module.finrank ℝ E * μ.real (Metric.ball (0 : E) 1) := by fun_prop
    exact (h3.tendsto _).mono_left nhdsWithin_le_nhds
  have h3 : ∀ᶠ R in 𝓝[>] (2 * √(ε / l)), R > 2 * √(ε / l) := self_mem_nhdsWithin
  exact ge_of_tendsto h2 (h3.mono h1)

omit [MeasurableSpace E] [BorelSpace E] in
/-- **The distance to a sphere needs `(1 / (4 ε)) ^ d` branches** in dimension `d`, and the curvature `1 / (4 ε)`, for every error `ε < 1/8`. -/
theorem sphere_branches [Nontrivial E] {l ε : ℝ} (hε : ε < 1 / 8) {c : ι → ℝ} {a : ι → E}
    (h : ∀ z ∈ Metric.closedBall (0 : E) (3 / 2), |(⨅ i, quad c l a z i) - abs (‖z‖ - 1)| ≤ ε) :
    1 ≤ 4 * ε * l ∧ 1 ≤ Fintype.card ι * (4 * ε) ^ Module.finrank ℝ E := by
  obtain ⟨u, hu⟩ := exists_norm_eq E zero_le_one
  have hg := gap_hard (convex_closedBall (0 : E) (3 / 2)) h
  have hr : ∀ s : ℝ, 0 < s → s ≤ 1 / 2 → s - l * s ^ 2 / 2 ≤ 2 * ε := fun s hs hs1 => by
    have h1 : ∀ r : ℝ, 0 ≤ r → ‖r • u‖ = r := fun r hr => by rw [norm_smul, hu, mul_one, Real.norm_of_nonneg hr]
    have h2 := hg.chord (x := (1 - s) • u) (y := (1 + s) • u) (p := 1 / 2) (q := 1 / 2) (by simp [h1 (1 - s) (by linarith)]; linarith)
      (by simp [h1 (1 + s) (by linarith)]; linarith) (by norm_num) (by norm_num) (by norm_num)
    rw [show (1 / 2 : ℝ) • (1 - s) • u + (1 / 2 : ℝ) • (1 + s) • u = (1 : ℝ) • u by module] at h2
    simp only [tilt, h1 (1 - s) (by linarith), h1 (1 + s) (by linarith), h1 1 zero_le_one] at h2
    rw [show 1 - s - 1 = -s by ring, show 1 + s - 1 = s by ring, abs_neg, abs_of_pos hs, sub_self, abs_zero] at h2
    linarith
  have hl : 2 < l := by
    have := hr (1 / 2) (by norm_num) le_rfl
    linarith
  have h1 : 1 ≤ 4 * ε * l := by
    have h2 := hr (1 / l) (by positivity) (by rw [div_le_div_iff₀ (by linarith) (by norm_num)]; linarith)
    have h3 : 1 / l - l * (1 / l) ^ 2 / 2 = 1 / (2 * l) := by field_simp; ring
    rw [h3, div_le_iff₀ (by linarith)] at h2
    linarith
  have hε0 : 0 < ε := by
    by_contra h2
    nlinarith
  refine ⟨h1, ?_⟩
  borelize E
  have hc : ConcaveOn ℝ (Metric.ball (0 : E) 1) fun z => abs (‖z‖ - 1) := by
    have h2 : ConcaveOn ℝ (Metric.ball (0 : E) 1) fun z => 1 - ‖z‖ := (concaveOn_const 1 (convex_ball 0 1)).sub (convexOn_norm (convex_ball 0 1))
    refine h2.congr fun z hz => ?_
    rw [mem_ball_zero_iff] at hz
    rw [abs_of_neg (by linarith)]
    ring
  have h2 := volume_le_branches (Measure.addHaar : Measure E) hc (by linarith) hε0.le fun z hz => h z
    (Metric.closedBall_subset_closedBall (by norm_num) (Metric.ball_subset_closedBall hz))
  have h3 : 0 < (Measure.addHaar : Measure E).real (Metric.ball 0 1) := ENNReal.toReal_pos (Metric.measure_ball_pos _ _ one_pos).ne' measure_ball_lt_top.ne
  have h4 : 1 ≤ Fintype.card ι * (2 * √(ε / l)) ^ Module.finrank ℝ E := by
    by_contra h5
    nlinarith
  refine h4.trans ?_
  have h5 : 2 * √(ε / l) ≤ 4 * ε := by
    have h6 : √(ε / l) ≤ 2 * ε := by
      rw [Real.sqrt_le_left (by positivity), div_le_iff₀ (by linarith)]
      nlinarith
    linarith
  gcongr

end Lenticulum.SharedCurvature
