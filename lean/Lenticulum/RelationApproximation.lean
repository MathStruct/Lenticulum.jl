import Mathlib.Analysis.SpecialFunctions.Pow.NNReal
import Mathlib.Topology.MetricSpace.Closeds
import Mathlib.Topology.MetricSpace.Thickening

/-!
# One scalar function for a relation in several polarities

`vault/Relation Learners/Uniform Approximation of Compact Relations.md` §1–§4. A relation is a compact nonempty set `R` in a metric
space `Z`. A polarity is an isometry `e : Z ≃ᵢ X × Y` onto queries and answers, with the maximum metric on the product (`polarity`: some
coordinates of a finite product are queried, the others are free). `fibre e R x` is the set of answers to the query `x`, and `dom e R` the set
of queries that have one.

* `accepted_bounds`: if `u` is within `ε` of the distance to `R`, the set `u ≤ ε` contains `R` and stays within `2 ε` of it.
* `fibre_error_le`: an outer approximation within `δ` has a fibre error of at most `δ + ω(δ)`, with the modulus `ω` of the fibres.
* `exists_accepted`: so one function of a uniformly dense class answers all of finitely many polarities with continuous fibres.
* `fibresContinuous_iff_isOpenMap`: the fibres vary continuously if and only if the projection `R → dom e R` is open.
  `fibresContinuous_of_thickening`: they do if the fibres of the thickened relation converge uniformly.
* `eventually_composite_subset`, `tendsto_composite`, `eventually_composite_eq_empty`, `tendsto_fibre_composite`: outer approximations of
  constraints, intersected and projected.
* `thickening_fails`, `composition_fails`, `tangency`, `fold_modulus`: the examples of the note.
-/

open Set Filter Topology Metric

namespace Lenticulum.RelationApproximation

variable {X Y Z : Type*} [MetricSpace X] [MetricSpace Y] [MetricSpace Z]

/-! ### Fibres -/

/-- The answers of `R` to the query `x`. -/
def fibre (e : Z ≃ᵢ X × Y) (R : Set Z) (x : X) : Set Y := {y | e.symm (x, y) ∈ R}

/-- The queries that have an answer. -/
def dom (e : Z ≃ᵢ X × Y) (R : Set Z) : Set X := (fun z => (e z).1) '' R

/-- The fibres vary continuously in the Hausdorff distance, over the queries that have an answer. -/
def FibresContinuous (e : Z ≃ᵢ X × Y) (R : Set Z) : Prop :=
  ∀ x ∈ dom e R, ∀ η > 0, ∃ δ > 0, ∀ x' ∈ dom e R, dist x' x < δ → hausdorffDist (fibre e R x') (fibre e R x) < η

/-- The modulus of continuity of the fibres. -/
noncomputable def modulus (e : Z ≃ᵢ X × Y) (R : Set Z) (r : ℝ) : ℝ :=
  sSup {d | ∃ x ∈ dom e R, ∃ x' ∈ dom e R, dist x x' ≤ r ∧ d = hausdorffDist (fibre e R x) (fibre e R x')}

/-- **A polarity of a finite product**: the coordinates with `p` are queried, the others are free. -/
def polarity {ι : Type*} [Fintype ι] {E : ι → Type*} [∀ i, MetricSpace (E i)] (p : ι → Prop) [DecidablePred p] :
    (∀ i, E i) ≃ᵢ (∀ i : {i // p i}, E i) × (∀ i : {i // ¬ p i}, E i) where
  toEquiv := Equiv.piEquivPiSubtypeProd p E
  isometry_toFun := Isometry.of_dist_eq fun a b => by
    refine le_antisymm (max_le ?_ ?_) ?_
    · exact (dist_pi_le_iff dist_nonneg).mpr fun i => dist_le_pi_dist a b i
    · exact (dist_pi_le_iff dist_nonneg).mpr fun i => dist_le_pi_dist a b i
    · refine (dist_pi_le_iff dist_nonneg).mpr fun i => ?_
      by_cases h : p i
      · exact (dist_le_pi_dist (fun i : {i // p i} => a i) (fun i => b i) ⟨i, h⟩).trans (le_max_left _ _)
      · exact (dist_le_pi_dist (fun i : {i // ¬ p i} => a i) (fun i => b i) ⟨i, h⟩).trans (le_max_right _ _)

variable {e : Z ≃ᵢ X × Y} {R S K : Set Z} {x x' : X} {y : Y} {δ ε r : ℝ}

theorem mem_dom_iff : x ∈ dom e R ↔ (fibre e R x).Nonempty := by
  constructor
  · rintro ⟨z, hz, rfl⟩
    exact ⟨(e z).2, by simpa [fibre] using hz⟩
  · rintro ⟨y, hy⟩
    exact ⟨_, hy, by simp⟩

theorem fibre_mono (h : R ⊆ S) : fibre e R x ⊆ fibre e S x := fun _ hy => h hy

theorem fibre_subset_image : fibre e R x ⊆ (fun z => (e z).2) '' R := fun y hy => ⟨_, hy, by simp⟩

theorem isBounded_fibre (hR : Bornology.IsBounded R) : Bornology.IsBounded (fibre e R x) :=
  ((LipschitzWith.prod_snd.comp e.isometry.lipschitzWith).isBounded_image hR).subset fibre_subset_image

theorem isCompact_fibre (hR : IsCompact R) : IsCompact (fibre e R x) :=
  (hR.image (continuous_snd.comp e.continuous)).of_isClosed_subset
    (hR.isClosed.preimage (e.symm.continuous.comp (Continuous.prodMk_right x))) fibre_subset_image

theorem isCompact_dom (hR : IsCompact R) : IsCompact (dom e R) := hR.image (continuous_fst.comp e.continuous)

theorem hausdorffEDist_fibre_ne_top (hR : Bornology.IsBounded R) (hS : Bornology.IsBounded S) (hx : x ∈ dom e R) (hx' : x' ∈ dom e S) :
    hausdorffEDist (fibre e R x) (fibre e S x') ≠ ⊤ :=
  hausdorffEDist_ne_top_of_nonempty_of_bounded (mem_dom_iff.mp hx) (mem_dom_iff.mp hx') (isBounded_fibre hR) (isBounded_fibre hS)

/-- A point near `R` has a point of `R` next to it, in both coordinates. -/
theorem exists_near (hR : IsCompact R) (hδ : 0 ≤ δ) (h : e.symm (x, y) ∈ cthickening δ R) :
    ∃ x' ∈ dom e R, ∃ y' ∈ fibre e R x', dist x x' ≤ δ ∧ dist y y' ≤ δ := by
  rw [hR.cthickening_eq_biUnion_closedBall hδ] at h
  obtain ⟨z, hz, h1⟩ := mem_iUnion₂.mp h
  have h2 : dist (x, y) (e z) ≤ δ := by
    rw [← e.symm.dist_eq, e.symm_apply_apply]; exact h1
  exact ⟨(e z).1, ⟨z, hz, rfl⟩, (e z).2, by simpa [fibre] using hz, (le_max_left _ _).trans h2, (le_max_right _ _).trans h2⟩

theorem mem_cthickening_of_near (h : y ∈ fibre e R x') (hx : dist x x' ≤ δ) : e.symm (x, y) ∈ cthickening δ R := by
  refine mem_cthickening_of_dist_le _ (e.symm (x', y)) _ _ h ?_
  rw [e.symm.dist_eq, Prod.dist_eq, dist_self]
  exact max_le hx (dist_nonneg.trans hx)

/-! ### The modulus -/

theorem hausdorffDist_le_modulus (hR : IsCompact R) (hx : x ∈ dom e R) (hx' : x' ∈ dom e R) (h : dist x x' ≤ r) :
    hausdorffDist (fibre e R x) (fibre e R x') ≤ modulus e R r := by
  refine le_csSup ⟨diam ((fun z => (e z).2) '' R), ?_⟩ ⟨x, hx, x', hx', h, rfl⟩
  have hb := (hR.image (continuous_snd.comp e.continuous)).isBounded
  rintro _ ⟨a, ha, b, hb', -, rfl⟩
  obtain ⟨p, hp⟩ := mem_dom_iff.mp ha
  obtain ⟨q, hq⟩ := mem_dom_iff.mp hb'
  exact hausdorffDist_le_of_mem_dist diam_nonneg
    (fun y hy => ⟨q, hq, dist_le_diam_of_mem hb (fibre_subset_image hy) (fibre_subset_image hq)⟩)
    fun y hy => ⟨p, hp, dist_le_diam_of_mem hb (fibre_subset_image hy) (fibre_subset_image hp)⟩

theorem modulus_le {w : ℝ} (hw : 0 ≤ w)
    (h : ∀ x ∈ dom e R, ∀ x' ∈ dom e R, dist x x' ≤ r → hausdorffDist (fibre e R x) (fibre e R x') ≤ w) : modulus e R r ≤ w :=
  Real.sSup_le (by rintro _ ⟨a, ha, b, hb, hab, rfl⟩; exact h a ha b hb hab) hw

theorem modulus_nonneg (e : Z ≃ᵢ X × Y) (R : Set Z) (r : ℝ) : 0 ≤ modulus e R r :=
  Real.sSup_nonneg (by rintro _ ⟨a, -, b, -, -, rfl⟩; exact hausdorffDist_nonneg)

/-- **Continuous fibres have a modulus that tends to 0**, since the queries form a compact set. -/
theorem tendsto_modulus (hR : IsCompact R) (hc : FibresContinuous e R) : Tendsto (modulus e R) (𝓝[≥] 0) (𝓝 0) := by
  let F : dom e R → TopologicalSpace.NonemptyCompacts Y := fun x => ⟨⟨fibre e R x, isCompact_fibre hR⟩, mem_dom_iff.mp x.2⟩
  have hF : ∀ a b, dist (F a) (F b) = hausdorffDist (fibre e R a) (fibre e R b) := fun _ _ => rfl
  have : CompactSpace (dom e R) := isCompact_iff_compactSpace.mp (isCompact_dom hR)
  have hcont : Continuous F := Metric.continuous_iff.mpr fun b η hη => by
    obtain ⟨δ, hδ, h⟩ := hc b b.2 η hη
    exact ⟨δ, hδ, fun a ha => by rw [hF]; exact h a a.2 ha⟩
  have huc := Metric.uniformContinuous_iff.mp (CompactSpace.uniformContinuous_of_continuous hcont)
  rw [Metric.tendsto_nhdsWithin_nhds]
  intro η hη
  obtain ⟨δ, hδ, h⟩ := huc (η / 2) (half_pos hη)
  refine ⟨δ, hδ, fun r hr hrδ => ?_⟩
  rw [Real.dist_eq, sub_zero, abs_of_nonneg (modulus_nonneg _ _ _)]
  rw [Real.dist_eq, sub_zero, abs_of_nonneg hr] at hrδ
  refine (modulus_le (half_pos hη).le fun a ha b hb hab => ?_).trans_lt (half_lt_self hη)
  have h1 := h (a := ⟨a, ha⟩) (b := ⟨b, hb⟩) (hab.trans_lt hrδ)
  rw [hF] at h1
  exact h1.le

/-! ### One sublevel set for several polarities -/

/-- **The graph.** If `u` is within `ε` of the distance to `R` on `K`, the accepted set `u ≤ ε` contains `R` and stays within `2 ε`. -/
theorem accepted_bounds (hne : R.Nonempty) (hRK : R ⊆ K) {u : Z → ℝ} (hu : ∀ z ∈ K, |u z - infDist z R| ≤ ε) :
    R ⊆ {z ∈ K | u z ≤ ε} ∧ {z ∈ K | u z ≤ ε} ⊆ cthickening (2 * ε) R := by
  constructor
  · intro z hz
    have h := abs_le.mp (hu z (hRK hz))
    rw [infDist_zero_of_mem hz] at h
    exact ⟨hRK hz, by linarith⟩
  · rintro z ⟨hz, h1⟩
    have h := abs_le.mp (hu z hz)
    rw [mem_cthickening_iff, ENNReal.le_ofReal_iff_toReal_le (infEDist_ne_top hne) (by linarith [abs_nonneg (u z - infDist z R)])]
    change infDist z R ≤ _
    linarith

/-- An outer approximation within `δ` has a Hausdorff error of at most `δ`. -/
theorem hausdorffDist_le_of_outer (hR : IsCompact R) (hδ : 0 ≤ δ) (h1 : R ⊆ S) (h2 : S ⊆ cthickening δ R) : hausdorffDist R S ≤ δ := by
  refine hausdorffDist_le_of_mem_dist hδ (fun z hz => ⟨z, h1 hz, by simpa⟩) fun z hz => ?_
  have := h2 hz
  rw [hR.cthickening_eq_biUnion_closedBall hδ] at this
  obtain ⟨w, hw, h⟩ := mem_iUnion₂.mp this
  exact ⟨w, hw, h⟩

/-- **The fibres.** An outer approximation within `δ` answers every query with an error of at most `δ + ω(δ)`. -/
theorem fibre_error_le (hR : IsCompact R) (hδ : 0 ≤ δ) (h1 : R ⊆ S) (h2 : S ⊆ cthickening δ R) (hx : x ∈ dom e R) :
    hausdorffDist (fibre e R x) (fibre e S x) ≤ δ + modulus e R δ := by
  have h0 : 0 ≤ δ + modulus e R δ := add_nonneg hδ (modulus_nonneg _ _ _)
  refine hausdorffDist_le_of_mem_dist h0 (fun y hy => ⟨y, fibre_mono h1 hy, by simpa⟩) fun y hy => ?_
  obtain ⟨x', hx', y', hy', hd, hd'⟩ := exists_near hR hδ (h2 hy)
  obtain ⟨w, hw, h3⟩ := (isCompact_fibre (e := e) (x := x) hR).exists_infDist_eq_dist (mem_dom_iff.mp hx) y'
  have h4 := infDist_le_hausdorffDist_of_mem hy' (hausdorffEDist_fibre_ne_top hR.isBounded hR.isBounded hx' hx)
  have h5 := hausdorffDist_le_modulus (r := δ) hR hx' hx (by rwa [dist_comm])
  exact ⟨w, hw, by linarith [dist_triangle y y' w]⟩

/-- **One sublevel set for several polarities.** Let `U` approximate every continuous function uniformly on `K ⊇ R`. For every `ε > 0` some
`u ∈ U` has an accepted set between `R` and its `2 ε`-neighbourhood, with fibre errors of at most `2 ε + ω(2 ε)` in every polarity. -/
theorem exists_accepted (hR : IsCompact R) (hne : R.Nonempty) (hRK : R ⊆ K) {U : Set (Z → ℝ)}
    (hU : ∀ f : Z → ℝ, Continuous f → ∀ ε > 0, ∃ u ∈ U, ∀ z ∈ K, |u z - f z| ≤ ε) (hε : 0 < ε) :
    ∃ u ∈ U, R ⊆ {z ∈ K | u z ≤ ε} ∧ {z ∈ K | u z ≤ ε} ⊆ cthickening (2 * ε) R ∧
      ∀ {X Y : Type*} [MetricSpace X] [MetricSpace Y] (e : Z ≃ᵢ X × Y), ∀ x ∈ dom e R,
        hausdorffDist (fibre e R x) (fibre e {z ∈ K | u z ≤ ε} x) ≤ 2 * ε + modulus e R (2 * ε) := by
  obtain ⟨u, hu, h⟩ := hU (infDist · R) (continuous_infDist_pt R) ε hε
  obtain ⟨h1, h2⟩ := accepted_bounds hne hRK h
  exact ⟨u, hu, h1, h2, fun e x hx => fibre_error_le hR (by positivity) h1 h2 hx⟩

/-- **Any accuracy** `η` for finitely many polarities with continuous fibres at once. -/
theorem exists_accepted_of_continuous {J : Type*} [Finite J] {X Y : J → Type*} [∀ j, MetricSpace (X j)] [∀ j, MetricSpace (Y j)]
    (e : ∀ j, Z ≃ᵢ X j × Y j) (hR : IsCompact R) (hne : R.Nonempty) (hRK : R ⊆ K) {U : Set (Z → ℝ)}
    (hU : ∀ f : Z → ℝ, Continuous f → ∀ ε > 0, ∃ u ∈ U, ∀ z ∈ K, |u z - f z| ≤ ε) (hc : ∀ j, FibresContinuous (e j) R)
    {η : ℝ} (hη : 0 < η) :
    ∃ u ∈ U, ∃ ε > 0, R ⊆ {z ∈ K | u z ≤ ε} ∧ {z ∈ K | u z ≤ ε} ⊆ cthickening η R ∧
      ∀ j, ∀ x ∈ dom (e j) R, hausdorffDist (fibre (e j) R x) (fibre (e j) {z ∈ K | u z ≤ ε} x) ≤ η := by
  have h1 : ∀ᶠ r in 𝓝[>] (0 : ℝ), ∀ j, r + modulus (e j) R r < η := eventually_all.mpr fun j => by
    have h2 : Tendsto (fun r => r + modulus (e j) R r) (𝓝[≥] 0) (𝓝 (0 + 0)) :=
      (tendsto_nhdsWithin_of_tendsto_nhds tendsto_id).add (tendsto_modulus hR (hc j))
    rw [add_zero] at h2
    exact (h2.mono_left (nhdsWithin_mono _ Ioi_subset_Ici_self)).eventually_lt_const hη
  obtain ⟨r, ⟨h2, h3⟩, h4 : 0 < r⟩ := ((h1.and (nhdsWithin_le_nhds (gt_mem_nhds hη))).and self_mem_nhdsWithin).exists
  obtain ⟨u, hu, h⟩ := hU (infDist · R) (continuous_infDist_pt R) (r / 2) (half_pos h4)
  obtain ⟨h5, h6⟩ := accepted_bounds hne hRK h
  rw [mul_div_cancel₀ r two_ne_zero] at h6
  exact ⟨u, hu, r / 2, half_pos h4, h5, h6.trans (cthickening_mono h3.le R),
    fun j x hx => (fibre_error_le hR h4.le h5 h6 hx).trans (h2 j).le⟩

/-- **A single polarity** can learn the distance to its fibre instead, with the error `2 ε` and no modulus. -/
theorem single_polarity (hR : IsCompact R) (hx : x ∈ dom e R) {Ys : Set Y} (hY : fibre e R x ⊆ Ys) {u : Y → ℝ} (hε : 0 ≤ ε)
    (hu : ∀ y ∈ Ys, |u y - infDist y (fibre e R x)| ≤ ε) : hausdorffDist (fibre e R x) {y ∈ Ys | u y ≤ ε} ≤ 2 * ε :=
  have h := accepted_bounds (mem_dom_iff.mp hx) hY hu
  hausdorffDist_le_of_outer (isCompact_fibre hR) (by positivity) h.1 h.2

/-- The target of a single polarity is as continuous as the fibres. -/
theorem infDist_fibre_le (hR : IsCompact R) (hx : x ∈ dom e R) (hx' : x' ∈ dom e R) (y y' : Y) :
    infDist y (fibre e R x) ≤ infDist y' (fibre e R x') + (dist y y' + hausdorffDist (fibre e R x') (fibre e R x)) := by
  have h1 := infDist_le_infDist_add_dist (s := fibre e R x) (x := y) (y := y')
  have h2 := infDist_le_infDist_add_hausdorffDist (x := y') (hausdorffEDist_fibre_ne_top hR.isBounded hR.isBounded hx' hx)
  linarith

/-! ### When the fibres are continuous -/

/-- A Lipschitz bound gives continuity, and the modulus `L r`. -/
theorem fibresContinuous_of_lipschitz {L : ℝ} (hL : 0 ≤ L)
    (h : ∀ x ∈ dom e R, ∀ x' ∈ dom e R, hausdorffDist (fibre e R x) (fibre e R x') ≤ L * dist x x') :
    FibresContinuous e R ∧ ∀ r, 0 ≤ r → modulus e R r ≤ L * r := by
  refine ⟨fun x hx η hη => ⟨η / (L + 1), by positivity, fun x' hx' hd => ?_⟩, fun r hr => modulus_le (by positivity) fun x hx x' hx' hd =>
    (h x hx x' hx').trans (mul_le_mul_of_nonneg_left hd hL)⟩
  rw [lt_div_iff₀ (by positivity)] at hd
  nlinarith [h x' hx' x hx, dist_nonneg (x := x') (y := x)]

/-- Nearby queries of a compact relation have no answers far from the old ones. -/
theorem eventually_infDist_lt (hR : IsCompact R) (x : X) {η : ℝ} (hη : 0 < η) :
    ∀ᶠ x' in 𝓝 x, ∀ y ∈ fibre e R x', infDist y (fibre e R x) < η := by
  have h := (hR.image (continuous_snd.comp e.continuous)).eventually_forall_of_forall_eventually (x₀ := x)
    (P := fun x' y => y ∈ fibre e R x' → infDist y (fibre e R x) < η) fun y _ => by
      by_cases hy : y ∈ fibre e R x
      · have h1 : ∀ᶠ p : X × Y in 𝓝 (x, y), infDist p.2 (fibre e R x) < η :=
          ((continuous_infDist_pt _).comp continuous_snd).continuousAt.eventually_lt_const (by simpa [infDist_zero_of_mem hy])
        exact h1.mono fun _ h _ => h
      · have h1 : ∀ᶠ p : X × Y in 𝓝 (x, y), e.symm p ∈ Rᶜ :=
          e.symm.continuous.continuousAt.eventually (hR.isClosed.isOpen_compl.mem_nhds hy)
        exact h1.mono fun _ h h' => absurd h' h
  exact h.mono fun x' h y hy => h y (fibre_subset_image hy) hy

/-- The projection of a relation to its queries. -/
def proj (e : Z ≃ᵢ X × Y) (R : Set Z) (z : R) : dom e R := ⟨(e z).1, z, z.2, rfl⟩

/-- **Continuous fibres mean an open projection**, for a compact relation. -/
theorem fibresContinuous_iff_isOpenMap (hR : IsCompact R) : FibresContinuous e R ↔ IsOpenMap (proj e R) := by
  constructor
  · intro hc
    refine IsOpenMap.of_nhds_le fun z s hs => ?_
    obtain ⟨η, hη, hs⟩ := Metric.mem_nhds_iff.mp (mem_map.mp hs)
    obtain ⟨δ, hδ, h⟩ := hc _ (proj e R z).2 η hη
    refine Metric.mem_nhds_iff.mpr ⟨min δ η, lt_min hδ hη, fun x' hx' => ?_⟩
    have h1 : dist (x' : X) (e z).1 < min δ η := hx'
    have hz : (e z).2 ∈ fibre e R (e z).1 := by simp [fibre]
    obtain ⟨y', hy', h2⟩ := exists_dist_lt_of_hausdorffDist_lt' hz (h x' x'.2 (h1.trans_le (min_le_left _ _)))
      (hausdorffEDist_fibre_ne_top hR.isBounded hR.isBounded x'.2 (proj e R z).2)
    have h3 : (⟨e.symm (x', y'), hy'⟩ : R) ∈ ball z η := by
      change dist (e.symm (x', y')) (z : Z) < η
      rw [← e.dist_eq, e.apply_symm_apply]
      exact max_lt (h1.trans_le (min_le_right _ _)) h2
    have h4 := hs h3
    have h5 : proj e R ⟨e.symm (x', y'), hy'⟩ = x' := Subtype.ext (by simp [proj])
    rwa [mem_preimage, h5] at h4
  · intro ho x hx η hη
    have h1 : ∀ᶠ x' : dom e R in 𝓝 ⟨x, hx⟩, ∀ y ∈ fibre e R x, ∃ y' ∈ fibre e R x', dist y y' < η / 2 := by
      refine (isCompact_fibre hR).eventually_forall_of_forall_eventually fun y hy => ?_
      let z : R := ⟨e.symm (x, y), hy⟩
      have h2 : proj e R '' ball z (η / 4) ∈ 𝓝 (⟨x, hx⟩ : dom e R) := by
        have := ho.image_mem_nhds (ball_mem_nhds z (by positivity : 0 < η / 4))
        rwa [show proj e R z = ⟨x, hx⟩ from Subtype.ext (by simp [proj, z])] at this
      rw [nhds_prod_eq]
      filter_upwards [prod_mem_prod h2 (ball_mem_nhds y (by positivity : 0 < η / 4))]
      rintro ⟨x', p⟩ ⟨⟨w, hw, rfl⟩, hp⟩
      refine ⟨(e w).2, by simp [fibre, proj], ?_⟩
      have h3 : dist (w : Z) (e.symm (x, y)) < η / 4 := hw
      rw [← e.dist_eq, e.apply_symm_apply] at h3
      have h4 : dist (e w).2 y < η / 4 := (le_max_right _ _).trans_lt h3
      have h5 : dist p y < η / 4 := hp
      change dist p (e w).2 < η / 2
      linarith [dist_triangle_right p (e w).2 y]
    have h2 : ∀ᶠ x' : dom e R in 𝓝 ⟨x, hx⟩, ∀ y ∈ fibre e R x', infDist y (fibre e R x) < η / 2 :=
      (continuous_subtypeVal.tendsto (⟨x, hx⟩ : dom e R)).eventually (eventually_infDist_lt hR x (half_pos hη))
    obtain ⟨δ, hδ, h⟩ := Metric.eventually_nhds_iff.mp (h1.and h2)
    refine ⟨δ, hδ, fun x' hx' hd => ?_⟩
    obtain ⟨h3, h4⟩ := h (y := ⟨x', hx'⟩) hd
    refine lt_of_le_of_lt (hausdorffDist_le_of_infDist (half_pos hη).le (fun y hy => (h4 y hy).le) fun y hy => ?_) (half_lt_self hη)
    obtain ⟨y', hy', h5⟩ := h3 y hy
    exact (infDist_le_dist_of_mem hy').trans h5.le

/-- **Thickening works only for continuous fibres**: if the fibres of the closed neighbourhoods of `R` converge uniformly to those of `R`, the
fibres of `R` vary continuously. -/
theorem fibresContinuous_of_thickening (hR : IsCompact R)
    (h : ∀ η > 0, ∃ r > 0, ∀ x ∈ dom e R, hausdorffDist (fibre e R x) (fibre e (cthickening r R) x) ≤ η) : FibresContinuous e R := by
  intro x hx η hη
  obtain ⟨r, hr, h1⟩ := h (η / 2) (half_pos hη)
  have key : ∀ a ∈ dom e R, ∀ b ∈ dom e R, dist a b < r → ∀ y ∈ fibre e R b, infDist y (fibre e R a) ≤ η / 2 := fun a ha b hb hab y hy => by
    have h2 : y ∈ fibre e (cthickening r R) a := mem_cthickening_of_near hy hab.le
    have h3 : a ∈ dom e (cthickening r R) := mem_dom_iff.mpr ⟨y, h2⟩
    have h4 := infDist_le_hausdorffDist_of_mem h2 (hausdorffEDist_fibre_ne_top hR.isBounded.cthickening hR.isBounded h3 ha)
    rw [hausdorffDist_comm] at h4
    exact h4.trans (h1 a ha)
  exact ⟨r, hr, fun x' hx' hd => lt_of_le_of_lt (hausdorffDist_le_of_infDist (half_pos hη).le
    (fun y hy => key x hx x' hx' (by rwa [dist_comm]) y hy) (key x' hx' x hx hd)) (half_lt_self hη)⟩

/-! ### Composition -/

section Composition

variable {I : Type*} {W : I → Type*} [∀ i, MetricSpace (W i)]

/-- The states in `K` that satisfy all constraints `C i`, each seen through its port `π i`. -/
def composite (K : Set Z) (π : ∀ i, Z → W i) (C : ∀ i, Set (W i)) : Set Z := {z ∈ K | ∀ i, π i z ∈ C i}

variable {π : ∀ i, Z → W i} {C : ∀ i, Set (W i)} {A : ℕ → ∀ i, Set (W i)} {t : ℕ → I → ℝ}

theorem isCompact_composite (hK : IsCompact K) (hπ : ∀ i, Continuous (π i)) (hC : ∀ i, IsClosed (C i)) : IsCompact (composite K π C) := by
  have : composite K π C = K ∩ ⋂ i, π i ⁻¹' C i := by ext; simp [composite]
  rw [this]
  exact hK.inter_right (isClosed_iInter fun i => (hC i).preimage (hπ i))

/-- The composite of approximations within `t n i → 0` ends up in every open set around the exact composite. -/
theorem eventually_composite_subset (hK : IsCompact K) (hπ : ∀ i, Continuous (π i)) (hC : ∀ i, IsClosed (C i))
    (hA : ∀ n i, A n i ⊆ cthickening (t n i) (C i)) (ht : ∀ i, Tendsto (t · i) atTop (𝓝 0)) {G : Set Z} (hG : IsOpen G)
    (h : composite K π C ⊆ G) : ∀ᶠ n in atTop, composite K π (A n) ⊆ G := by
  by_contra hcon
  obtain ⟨φ, hφ, h1⟩ := extraction_of_frequently_atTop (not_eventually.mp hcon)
  choose z hz hzG using fun n => not_subset.mp (h1 n)
  obtain ⟨a, haK, ψ, hψ, hlim⟩ := hK.tendsto_subseq fun n => (hz n).1
  refine hG.isClosed_compl.mem_of_tendsto hlim (Eventually.of_forall fun n => hzG _) (h ⟨haK, fun i => ?_⟩)
  have h2 : Tendsto (fun n => infEDist (π i (z (ψ n))) (C i)) atTop (𝓝 (infEDist (π i a) (C i))) :=
    ((continuous_infEDist.comp (hπ i)).tendsto a).comp hlim
  have h3 : Tendsto (fun n => ENNReal.ofReal (t (φ (ψ n)) i)) atTop (𝓝 0) := by
    simpa using ENNReal.tendsto_ofReal ((ht i).comp (hφ.tendsto_atTop.comp hψ.tendsto_atTop))
  have h4 : infEDist (π i a) (C i) ≤ 0 := le_of_tendsto_of_tendsto' h2 h3 fun n => hA _ i ((hz (ψ n)).2 i)
  exact (mem_iff_infEDist_zero_of_closed (hC i)).mpr (le_antisymm h4 zero_le)

/-- **An infeasible composite is detected** by all sufficiently good approximations. -/
theorem eventually_composite_eq_empty (hK : IsCompact K) (hπ : ∀ i, Continuous (π i)) (hC : ∀ i, IsClosed (C i))
    (hA : ∀ n i, A n i ⊆ cthickening (t n i) (C i)) (ht : ∀ i, Tendsto (t · i) atTop (𝓝 0)) (h : composite K π C = ∅) :
    ∀ᶠ n in atTop, composite K π (A n) = ∅ :=
  (eventually_composite_subset hK hπ hC hA ht isOpen_empty h.subset).mono fun _ => subset_empty_iff.mp

/-- The composites of outer approximations are outer approximations of the composite, with errors that tend to 0. -/
theorem eventually_composite_outer (hK : IsCompact K) (hπ : ∀ i, Continuous (π i)) (hC : ∀ i, IsClosed (C i)) (hCA : ∀ n i, C i ⊆ A n i)
    (hA : ∀ n i, A n i ⊆ cthickening (t n i) (C i)) (ht : ∀ i, Tendsto (t · i) atTop (𝓝 0)) {δ : ℝ} (hδ : 0 < δ) :
    ∀ᶠ n in atTop, composite K π C ⊆ composite K π (A n) ∧ composite K π (A n) ⊆ cthickening δ (composite K π C) :=
  (eventually_composite_subset hK hπ hC hA ht isOpen_thickening (self_subset_thickening hδ _)).mono fun n h =>
    ⟨fun _ hz => ⟨hz.1, fun i => hCA n i (hz.2 i)⟩, h.trans (thickening_subset_cthickening _ _)⟩

/-- **The composites converge** in the Hausdorff distance. -/
theorem tendsto_composite (hK : IsCompact K) (hπ : ∀ i, Continuous (π i)) (hC : ∀ i, IsClosed (C i)) (hCA : ∀ n i, C i ⊆ A n i)
    (hA : ∀ n i, A n i ⊆ cthickening (t n i) (C i)) (ht : ∀ i, Tendsto (t · i) atTop (𝓝 0)) :
    Tendsto (fun n => hausdorffDist (composite K π C) (composite K π (A n))) atTop (𝓝 0) := by
  rw [Metric.tendsto_atTop']
  intro η hη
  obtain ⟨N, hN⟩ := eventually_atTop.mp (eventually_composite_outer hK hπ hC hCA hA ht (half_pos hη))
  refine ⟨N, fun n hn => ?_⟩
  rw [Real.dist_eq, sub_zero, abs_of_nonneg hausdorffDist_nonneg]
  exact (hausdorffDist_le_of_outer (isCompact_composite hK hπ hC) (half_pos hη).le (hN n hn.le).1 (hN n hn.le).2).trans_lt (half_lt_self hη)

/-- Hiding variables by a map with Lipschitz constant 1 does not increase the error of an outer approximation. -/
theorem image_outer {V : Type*} [MetricSpace V] {f : Z → V} (hf : LipschitzWith 1 f) (hR : IsCompact R) (hδ : 0 ≤ δ)
    (h : S ⊆ cthickening δ R) : f '' S ⊆ cthickening δ (f '' R) := by
  rintro _ ⟨z, hz, rfl⟩
  have := h hz
  rw [hR.cthickening_eq_biUnion_closedBall hδ] at this
  obtain ⟨w, hw, h1⟩ := mem_iUnion₂.mp this
  exact mem_cthickening_of_dist_le _ (f w) _ _ ⟨w, hw, rfl⟩ ((by simpa using hf.dist_le_mul z w : dist (f z) (f w) ≤ dist z w).trans h1)

/-- **Uniform answers of a composite**, after hiding variables, if the fibres of the exact composite are continuous. -/
theorem tendsto_fibre_composite {V : Type*} [MetricSpace V] {f : Z → V} (hf : LipschitzWith 1 f) (e : V ≃ᵢ X × Y) (hK : IsCompact K)
    (hπ : ∀ i, Continuous (π i)) (hC : ∀ i, IsClosed (C i)) (hCA : ∀ n i, C i ⊆ A n i)
    (hA : ∀ n i, A n i ⊆ cthickening (t n i) (C i)) (ht : ∀ i, Tendsto (t · i) atTop (𝓝 0))
    (hc : FibresContinuous e (f '' composite K π C)) {η : ℝ} (hη : 0 < η) :
    ∀ᶠ n in atTop, ∀ x ∈ dom e (f '' composite K π C),
      hausdorffDist (fibre e (f '' composite K π C) x) (fibre e (f '' composite K π (A n)) x) ≤ η := by
  have hR := isCompact_composite hK hπ hC
  have hR' := hR.image hf.continuous
  have h2 : Tendsto (fun r => r + modulus e (f '' composite K π C) r) (𝓝[≥] 0) (𝓝 (0 + 0)) :=
    (tendsto_nhdsWithin_of_tendsto_nhds tendsto_id).add (tendsto_modulus hR' hc)
  rw [add_zero] at h2
  obtain ⟨r, h3, h4 : 0 < r⟩ :=
    (((h2.mono_left (nhdsWithin_mono _ Ioi_subset_Ici_self)).eventually_lt_const hη).and self_mem_nhdsWithin).exists
  filter_upwards [eventually_composite_outer hK hπ hC hCA hA ht h4] with n hn x hx
  exact (fibre_error_le hR' h4.le (image_mono hn.1) (image_outer hf hR h4.le hn.2) hx).trans h3.le

end Composition

/-! ### Examples in the plane -/

/-- Query the first coordinate. -/
abbrev first : ℝ × ℝ ≃ᵢ ℝ × ℝ := IsometryEquiv.refl _

/-- The answer 0 everywhere, and the answer 1 at the query 0 only. -/
def spike : Set (ℝ × ℝ) := {p | |p.1| ≤ 1 ∧ (p.2 = 0 ∨ p.1 = 0 ∧ p.2 = 1)}

/-- The answers 0 and 1 everywhere. -/
def rails : Set (ℝ × ℝ) := {p | |p.1| ≤ 1 ∧ (p.2 = 0 ∨ p.2 = 1)}

/-- The answers 0 and `1 - |x|`. -/
def tent : Set (ℝ × ℝ) := {p | |p.1| ≤ 1 ∧ (p.2 = 0 ∨ p.2 = 1 - |p.1|)}

theorem isBounded_plane {R : Set (ℝ × ℝ)} (h : ∀ p ∈ R, |p.1| ≤ 1 ∧ |p.2| ≤ 1) : Bornology.IsBounded R :=
  (isBounded_closedBall (x := (0 : ℝ × ℝ)) (r := 1)).subset fun p hp => by
    rw [mem_closedBall_zero_iff, Prod.norm_def]; exact max_le (h p hp).1 (h p hp).2

theorem isBounded_spike : Bornology.IsBounded spike := isBounded_plane (by
  rintro p ⟨h, h1 | ⟨-, h1⟩⟩ <;> simp [h, h1])

theorem isBounded_rails : Bornology.IsBounded rails := isBounded_plane (by
  rintro p ⟨h, h1 | h1⟩ <;> simp [h, h1])

theorem fibre_spike {x : ℝ} (h0 : x ≠ 0) (h1 : |x| ≤ 1) : fibre first spike x = {0} := by
  ext y
  change |x| ≤ 1 ∧ (y = 0 ∨ x = 0 ∧ y = 1) ↔ y = 0
  simp [h0, h1]

theorem one_le_error {S : Set (ℝ × ℝ)} (hS : Bornology.IsBounded S) {x : ℝ} (h0 : x ≠ 0) (h1 : |x| ≤ 1) (h : (x, (1 : ℝ)) ∈ S) :
    x ∈ dom first spike ∧ 1 ≤ hausdorffDist (fibre first spike x) (fibre first S x) := by
  have hx : x ∈ dom first spike := mem_dom_iff.mpr (by rw [fibre_spike h0 h1]; exact singleton_nonempty _)
  have h2 : (1 : ℝ) ∈ fibre first S x := h
  have h3 := infDist_le_hausdorffDist_of_mem h2 (hausdorffEDist_fibre_ne_top hS isBounded_spike (mem_dom_iff.mpr ⟨_, h2⟩) hx)
  rw [hausdorffDist_comm, fibre_spike h0 h1, infDist_singleton] at h3
  rw [fibre_spike h0 h1]
  exact ⟨hx, by simpa using h3⟩

theorem abs_half {r : ℝ} (hr : 0 < r) (hr1 : r ≤ 1) : |r / 2| ≤ 1 := by rw [abs_of_pos (by positivity)]; linarith

/-- **Thickening can fail**: however small the neighbourhood of `spike`, some query has a fibre error of at least 1. -/
theorem thickening_fails {r : ℝ} (hr : 0 < r) (hr1 : r ≤ 1) :
    r / 2 ∈ dom first spike ∧ 1 ≤ hausdorffDist (fibre first spike (r / 2)) (fibre first (cthickening r spike) (r / 2)) := by
  refine one_le_error isBounded_spike.cthickening (by positivity) (abs_half hr hr1) ?_
  refine mem_cthickening_of_dist_le _ ((0 : ℝ), (1 : ℝ)) _ _ (by simp [spike]) ?_
  rw [Prod.dist_eq]
  simp [abs_of_pos hr, hr.le]

/-- **Continuous parts are not enough.** The fibres of `rails` and `tent` are continuous, but they meet in `spike`, and the intersection of
their neighbourhoods has a fibre error of at least 1. -/
theorem composition_fails : FibresContinuous first rails ∧ FibresContinuous first tent ∧ rails ∩ tent = spike ∧
    ∀ r : ℝ, 0 < r → r ≤ 1 → r / 2 ∈ dom first spike ∧
      1 ≤ hausdorffDist (fibre first spike (r / 2)) (fibre first (cthickening r rails ∩ cthickening r tent) (r / 2)) := by
  have hdom : ∀ {S : Set (ℝ × ℝ)}, (∀ p ∈ S, |p.1| ≤ 1) → ∀ x ∈ dom first S, |x| ≤ 1 := by
    rintro S h _ ⟨p, hp, rfl⟩; exact h p hp
  refine ⟨(fibresContinuous_of_lipschitz (L := 0) le_rfl fun x hx x' hx' => ?_).1,
    (fibresContinuous_of_lipschitz (L := 1) zero_le_one fun x hx x' hx' => ?_).1, ?_, fun r hr hr1 => ?_⟩
  · have h1 := hdom (fun p (hp : _ ∧ _) => hp.1) x hx
    have h2 := hdom (fun p (hp : _ ∧ _) => hp.1) x' hx'
    have : fibre first rails x = fibre first rails x' := by
      ext y
      change |x| ≤ 1 ∧ (y = 0 ∨ y = 1) ↔ |x'| ≤ 1 ∧ (y = 0 ∨ y = 1)
      simp [h1, h2]
    simp [this]
  · have h1 := hdom (fun p (hp : _ ∧ _) => hp.1) x hx
    have h2 := hdom (fun p (hp : _ ∧ _) => hp.1) x' hx'
    have key : ∀ a b : ℝ, |b| ≤ 1 → ∀ y ∈ fibre first tent a, ∃ y' ∈ fibre first tent b, dist y y' ≤ 1 * dist a b := by
      rintro a b hb y ⟨-, h | h⟩
      · exact ⟨0, ⟨hb, .inl rfl⟩, by rw [show y = 0 from h]; simp⟩
      · refine ⟨1 - |b|, ⟨hb, .inr rfl⟩, ?_⟩
        rw [show y = 1 - |a| from h, one_mul, Real.dist_eq, Real.dist_eq, sub_sub_sub_cancel_left, abs_sub_comm a b]
        exact abs_abs_sub_abs_le b a
    exact hausdorffDist_le_of_mem_dist (by positivity) (key x x' h2) fun y hy => by
      obtain ⟨y', h3, h4⟩ := key x' x h1 y hy
      exact ⟨y', h3, by rwa [dist_comm x x']⟩
  · ext ⟨x, y⟩
    simp only [rails, tent, spike, mem_inter_iff, mem_ofPred_eq]
    constructor
    · rintro ⟨⟨h, h1⟩, -, h2⟩
      refine ⟨h, ?_⟩
      rcases h1 with h1 | h1
      · exact .inl h1
      · rcases h2 with h2 | h2
        · exact .inl h2
        · exact .inr ⟨abs_eq_zero.mp (by linarith), h1⟩
    · rintro ⟨h, h1 | ⟨rfl, h1⟩⟩
      · exact ⟨⟨h, .inl h1⟩, h, .inl h1⟩
      · exact ⟨⟨h, .inr h1⟩, h, .inr (by simp [h1])⟩
  · refine one_le_error (isBounded_rails.cthickening.subset inter_subset_left) (by positivity) (abs_half hr hr1) ⟨?_, ?_⟩
    · exact self_subset_cthickening _ ⟨abs_half hr hr1, .inr rfl⟩
    · refine mem_cthickening_of_dist_le _ ((r / 2 : ℝ), (1 - |r / 2| : ℝ)) _ _ ⟨abs_half hr hr1, .inr rfl⟩ ?_
      rw [Prod.dist_eq, dist_self, Real.dist_eq, sub_sub_cancel, abs_abs, abs_of_pos (half_pos hr)]
      exact max_le hr.le (half_le_self hr.le)

/-- **Tangency spoils a linear rate**: `y = 0` and `y = x²` with the vertical tolerance `δ` leave `|x| ≤ √(2 δ)`, and this is attained. -/
theorem tangency {δ : ℝ} (hδ : 0 ≤ δ) : (∀ x y : ℝ, |y| ≤ δ → |y - x ^ 2| ≤ δ → |x| ≤ √(2 * δ)) ∧
    |δ| ≤ δ ∧ |δ - √(2 * δ) ^ 2| ≤ δ := by
  refine ⟨fun x y h1 h2 => Real.abs_le_sqrt (by linarith [(abs_le.mp h1).2, (abs_le.mp h2).1]), (abs_of_nonneg hδ).le, ?_⟩
  rw [Real.sq_sqrt (by positivity), show δ - 2 * δ = -δ by ring, abs_neg, abs_of_nonneg hδ]

/-- The fold `x = y²` on `|y| ≤ 1`. -/
def fold : Set (ℝ × ℝ) := {p | p.1 = p.2 ^ 2 ∧ |p.2| ≤ 1}

/-- **The fold** has the modulus `√r` when `y` is asked for: the two branches may merge, no regular inverse is needed. -/
theorem fold_modulus {r : ℝ} : modulus first fold r ≤ √r := by
  have key : ∀ a ∈ dom first fold, ∀ b ∈ dom first fold, dist a b ≤ r → ∀ y ∈ fibre first fold a, ∃ y' ∈ fibre first fold b, dist y y' ≤ √r := by
    rintro a - b ⟨⟨b', c⟩, ⟨h0, hc⟩, h0'⟩ hab y ⟨h1, -⟩
    change b' = c ^ 2 at h0
    change b' = b at h0'
    change |c| ≤ 1 at hc
    change a = y ^ 2 at h1
    obtain rfl : b = c ^ 2 := h0'.symm.trans h0
    subst h1
    rw [Real.dist_eq] at hab
    -- take the root with the sign of `y`
    have h2 : ∀ d : ℝ, d ^ 2 = c ^ 2 → 0 ≤ y * d → |y - d| ≤ √r := fun d hd h => by
      refine Real.abs_le_sqrt (le_trans ?_ hab)
      rw [← hd]
      have h3 : |y - d| ≤ |y + d| := sq_le_sq.mp (by nlinarith)
      calc (y - d) ^ 2 = |y - d| * |y - d| := by rw [abs_mul_abs_self, sq]
        _ ≤ |y + d| * |y - d| := mul_le_mul_of_nonneg_right h3 (abs_nonneg _)
        _ = |y ^ 2 - d ^ 2| := by rw [← abs_mul]; ring_nf
    rcases le_total 0 (y * c) with h | h
    · exact ⟨c, ⟨rfl, hc⟩, h2 c rfl h⟩
    · exact ⟨-c, ⟨(neg_sq c).symm, (abs_neg c).le.trans hc⟩, h2 (-c) (neg_sq c) (by linarith [mul_neg y c])⟩
  refine modulus_le (Real.sqrt_nonneg _) fun a ha b hb hab => hausdorffDist_le_of_mem_dist (Real.sqrt_nonneg _) (key a ha b hb hab) ?_
  exact key b hb a ha (by rwa [dist_comm])

end Lenticulum.RelationApproximation
