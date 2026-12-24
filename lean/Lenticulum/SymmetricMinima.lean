import Lenticulum.RelationApproximation
import Lenticulum.SymmetricImplicit
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.MeasureTheory.Group.Integral
import Mathlib.MeasureTheory.Integral.Bochner.Basic

/-!
# Approximation modulo a symmetry

`vault/Relation Learners/Universal Approximation Modulo Latent Symmetries.md` §1–§4. A compact group acts on the latent space `E` by linear isometries
`ρ a`, as in `SymmetricImplicit.lean`.

* `orbitDist`: the distance of two orbits, with `orbitDist_comm`, `orbitDist_triangle`, `orbitDist_eq_zero_iff` and `infDist_eq_orbitDist`: the
  distance to an invariant set is the distance to the nearest orbit in it.
* `average`: the mean over the group. It is exactly invariant (`average_invariant`) and as close to an invariant target as before
  (`average_error`). `exists_invariant_accepted`: so a dense class gives exactly invariant sets of answers.
* `exists_persistent_minimum`: a minimum orbit survives a small invariant change of the energy. The hypotheses are bounds on the gradient and
  the Hessian on one slice; the conclusion holds on the whole tube around the orbit.
-/

open Filter Topology ContinuousLinearMap MeasureTheory Metric Lenticulum.SymmetricImplicit Lenticulum.RelationApproximation
open scoped InnerProductSpace

namespace Lenticulum.SymmetricMinima

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {G : Type*} [Group G] {ρ : G →* (E ≃ₗᵢ[ℝ] E)}

theorem rho_mul (ρ : G →* (E ≃ₗᵢ[ℝ] E)) (a b : G) (x : E) : ρ (a * b) x = ρ a (ρ b x) := by rw [map_mul]; rfl

theorem rho_inv_apply (ρ : G →* (E ≃ₗᵢ[ℝ] E)) (a : G) (x : E) : ρ a⁻¹ (ρ a x) = x := by rw [← rho_mul, inv_mul_cancel, map_one]; rfl

/-! ### The distance of orbits -/

/-- The distance of `x` from the orbit of `y`. -/
noncomputable def orbitDist (ρ : G →* (E ≃ₗᵢ[ℝ] E)) (x y : E) : ℝ := ⨅ a, ‖x - ρ a y‖

theorem orbitDist_le (ρ : G →* (E ≃ₗᵢ[ℝ] E)) (x y : E) (a : G) : orbitDist ρ x y ≤ ‖x - ρ a y‖ :=
  ciInf_le ⟨0, by rintro _ ⟨_, rfl⟩; exact norm_nonneg _⟩ a

variable [TopologicalSpace G] [CompactSpace G]

theorem exists_orbitDist (hρ : ∀ x, Continuous fun a => ρ a x) (x y : E) : ∃ a, orbitDist ρ x y = ‖x - ρ a y‖ := by
  obtain ⟨a, -, ha⟩ := isCompact_univ.exists_isMinOn ⟨1, trivial⟩ (continuous_const.sub (hρ y)).norm.continuousOn (s := (Set.univ : Set G))
  exact ⟨a, le_antisymm (orbitDist_le ρ x y a) (le_ciInf fun b => ha (Set.mem_univ b))⟩

theorem orbitDist_comm (hρ : ∀ x, Continuous fun a => ρ a x) (x y : E) : orbitDist ρ x y = orbitDist ρ y x := by
  have h : ∀ x y, orbitDist ρ x y ≤ orbitDist ρ y x := fun x y => by
    obtain ⟨a, ha⟩ := exists_orbitDist hρ y x
    refine (orbitDist_le ρ x y a⁻¹).trans ?_
    rw [ha, ← (ρ a).norm_map, map_sub, ← rho_mul, mul_inv_cancel, map_one, norm_sub_rev]; rfl
  exact le_antisymm (h x y) (h y x)

theorem orbitDist_triangle (hρ : ∀ x, Continuous fun a => ρ a x) (x y z : E) : orbitDist ρ x z ≤ orbitDist ρ x y + orbitDist ρ y z := by
  obtain ⟨a, ha⟩ := exists_orbitDist hρ x y
  obtain ⟨b, hb⟩ := exists_orbitDist hρ y z
  refine (orbitDist_le ρ x z (a * b)).trans ?_
  rw [ha, hb, ← (ρ a).norm_map (y - ρ b z), map_sub, rho_mul]
  exact norm_sub_le_norm_sub_add_norm_sub _ _ _

/-- The distance vanishes exactly on equal orbits. -/
theorem orbitDist_eq_zero_iff (hρ : ∀ x, Continuous fun a => ρ a x) (x y : E) : orbitDist ρ x y = 0 ↔ ∃ a, x = ρ a y := by
  constructor
  · intro h
    obtain ⟨a, ha⟩ := exists_orbitDist hρ x y
    exact ⟨a, sub_eq_zero.mp (norm_eq_zero.mp (ha.symm.trans h))⟩
  · rintro ⟨a, rfl⟩
    refine le_antisymm (by simpa using orbitDist_le ρ (ρ a y) y a) (Real.iInf_nonneg fun _ => norm_nonneg _)

/-- **For an invariant set the ordinary distance is the distance of orbits.** So the Hausdorff distance of invariant sets is that of
their sets of orbits. -/
theorem infDist_eq_orbitDist (hρ : ∀ x, Continuous fun a => ρ a x) {F : Set E} (hF : IsCompact F) (hne : F.Nonempty)
    (hinv : ∀ a, ∀ y ∈ F, ρ a y ∈ F) (x : E) : (∀ y ∈ F, infDist x F ≤ orbitDist ρ x y) ∧ ∃ y ∈ F, infDist x F = orbitDist ρ x y := by
  have h1 : ∀ y ∈ F, infDist x F ≤ orbitDist ρ x y := fun y hy => by
    obtain ⟨a, ha⟩ := exists_orbitDist hρ x y
    rw [ha, ← dist_eq_norm]
    exact infDist_le_dist_of_mem (hinv a y hy)
  obtain ⟨y, hy, h⟩ := hF.exists_infDist_eq_dist hne x
  refine ⟨h1, y, hy, le_antisymm (h1 y hy) ?_⟩
  rw [h, dist_eq_norm]
  have := orbitDist_le ρ x y 1
  rwa [map_one] at this

omit [TopologicalSpace G] [CompactSpace G] in
/-- The distance to an invariant set is invariant. -/
theorem infDist_invariant {F : Set E} (hinv : ∀ a, ∀ y ∈ F, ρ a y ∈ F) (a : G) (x : E) : infDist (ρ a x) F = infDist x F := by
  have h : ρ a '' F = F := by
    refine Set.Subset.antisymm (Set.image_subset_iff.mpr (hinv a)) fun y hy => ⟨ρ a⁻¹ y, hinv _ y hy, ?_⟩
    rw [← rho_mul, mul_inv_cancel, map_one]; rfl
  nth_rw 1 [← h]
  exact infDist_image (ρ a).isometry

/-! ### Averaging over the group -/

section Average

variable [MeasurableSpace G] [BorelSpace G] {ν : Measure G} [IsProbabilityMeasure ν] {X : Type*}

/-- The mean of `u` over the group, in the latent coordinate. -/
noncomputable def average (ν : Measure G) (ρ : G →* (E ≃ₗᵢ[ℝ] E)) (u : X × E → ℝ) (q : X × E) : ℝ := ∫ a, u (q.1, ρ a q.2) ∂ν

omit [CompactSpace G] [IsProbabilityMeasure ν] in
/-- **The average is exactly invariant.** -/
theorem average_invariant [IsTopologicalGroup G] [ν.IsMulRightInvariant] (u : X × E → ℝ) (x : X) (b : G) (h : E) :
    average ν ρ u (x, ρ b h) = average ν ρ u (x, h) := by
  have h1 := integral_mul_right_eq_self (μ := ν) (fun a => u (x, ρ a h)) b
  simp only [rho_mul] at h1
  exact h1

/-- **Averaging does not increase the error** against an invariant target, on an invariant set. -/
theorem average_error [TopologicalSpace X] (hρ : ∀ x, Continuous fun a => ρ a x) {u f : X × E → ℝ} (hu : Continuous u)
    (hf : ∀ x a h, f (x, ρ a h) = f (x, h)) {K : Set E} (hK : ∀ a, ∀ h ∈ K, ρ a h ∈ K) {ε : ℝ} {x : X} (h : ∀ k ∈ K, |u (x, k) - f (x, k)| ≤ ε)
    {k : E} (hk : k ∈ K) : |average ν ρ u (x, k) - f (x, k)| ≤ ε := by
  have hc : Continuous fun a => u (x, ρ a k) := hu.comp (continuous_const.prodMk (hρ k))
  have hi : Integrable (fun a => u (x, ρ a k)) ν := by
    obtain ⟨C, hC⟩ := isCompact_univ.exists_bound_of_continuousOn hc.continuousOn
    exact Integrable.of_bound hc.aestronglyMeasurable C (.of_forall fun a => hC a trivial)
  have h1 : average ν ρ u (x, k) - f (x, k) = ∫ a, (u (x, ρ a k) - f (x, k)) ∂ν := by
    rw [integral_sub hi (integrable_const _), integral_const, probReal_univ, one_smul]; rfl
  rw [h1, ← Real.norm_eq_abs]
  have h2 := norm_integral_le_of_norm_le_const (μ := ν) (f := fun a => u (x, ρ a k) - f (x, k)) (C := ε)
    (.of_forall fun a => by rw [Real.norm_eq_abs, ← hf x a k]; exact h _ (hK a k hk))
  simpa using h2

/-- **Sets of orbits.** Let the invariant compact sets `F x` vary continuously, and let `U` be a class of continuous functions that is uniformly
dense on `X × K`. For every `ε > 0` the average of some `u ∈ U` has invariant accepted sets within `2 ε` of `F x`, for all `x` at once. -/
theorem exists_invariant_accepted [IsTopologicalGroup G] [ν.IsMulRightInvariant] [PseudoMetricSpace X] (hρ : ∀ x, Continuous fun a => ρ a x)
    {F : X → Set E} (hF : ∀ x, IsCompact (F x)) (hne : ∀ x, (F x).Nonempty) (hinv : ∀ x a, ∀ y ∈ F x, ρ a y ∈ F x)
    (hcont : ∀ x, Tendsto (fun x' => hausdorffDist (F x) (F x')) (𝓝 x) (𝓝 0)) {K : Set E} (hK : ∀ a, ∀ h ∈ K, ρ a h ∈ K) (hFK : ∀ x, F x ⊆ K)
    {U : Set (X × E → ℝ)} (hUc : ∀ u ∈ U, Continuous u)
    (hU : ∀ f : X × E → ℝ, Continuous f → ∀ ε > 0, ∃ u ∈ U, ∀ x, ∀ h ∈ K, |u (x, h) - f (x, h)| ≤ ε) {ε : ℝ} (hε : 0 < ε) :
    ∃ u ∈ U, (∀ x a h, average ν ρ u (x, ρ a h) = average ν ρ u (x, h)) ∧
      ∀ x, hausdorffDist (F x) {h ∈ K | average ν ρ u (x, h) ≤ ε} ≤ 2 * ε := by
  have hfin : ∀ x x', hausdorffEDist (F x) (F x') ≠ ⊤ := fun x x' =>
    hausdorffEDist_ne_top_of_nonempty_of_bounded (hne x) (hne x') (hF x).isBounded (hF x').isBounded
  have hf : Continuous fun q : X × E => infDist q.2 (F q.1) := by
    refine continuous_iff_continuousAt.mpr fun q => ?_
    rw [ContinuousAt, tendsto_iff_dist_tendsto_zero]
    have h1 : Tendsto (fun q' : X × E => dist q'.2 q.2 + hausdorffDist (F q.1) (F q'.1)) (𝓝 q) (𝓝 0) := by
      have h2 := ((continuous_snd.dist continuous_const).tendsto q : Tendsto (fun q' : X × E => dist q'.2 q.2) (𝓝 q) _).add
        ((hcont q.1).comp (continuous_fst.tendsto q))
      simpa using h2
    refine squeeze_zero (fun _ => dist_nonneg) (fun q' => ?_) h1
    rw [Real.dist_eq, abs_le]
    have h2 := infDist_le_infDist_add_dist (s := F q'.1) (x := q'.2) (y := q.2)
    have h3 := infDist_le_infDist_add_hausdorffDist (x := q.2) (hfin q.1 q'.1)
    have h4 := infDist_le_infDist_add_dist (s := F q.1) (x := q.2) (y := q'.2)
    have h5 := infDist_le_infDist_add_hausdorffDist (x := q'.2) (hfin q'.1 q.1)
    rw [hausdorffDist_comm] at h5
    rw [dist_comm] at h4
    constructor <;> linarith
  obtain ⟨u, hu, h⟩ := hU _ hf ε hε
  refine ⟨u, hu, fun x a k => average_invariant u x a k, fun x => ?_⟩
  obtain ⟨h1, h2⟩ := accepted_bounds (u := fun k => average ν ρ u (x, k)) (hne x) (hFK x) fun k hk =>
    average_error (f := fun q : X × E => infDist q.2 (F q.1)) hρ (hUc u hu) (fun x a k => infDist_invariant (hinv x) a k) hK (h x) hk
  exact hausdorffDist_le_of_outer (hF x) (by positivity) h1 h2

end Average

/-! ### Persistence of a minimum orbit -/

section Persistence

variable {J : Type*} {A : J → E →L[ℝ] E} {p : E} {r μ δ : ℝ}

/-- A lower bound `m` for the Hessian on a slice makes the gradient strongly monotone there. -/
theorem monotone_slice {k : E → E} {K : E → E →L[ℝ] E} (hk : ∀ x, HasFDerivAt k (K x) x) {N : Submodule ℝ E} {m : ℝ}
    (hK : ∀ z ∈ N, ‖z‖ ≤ r → ∀ v ∈ N, m * ‖v‖ ^ 2 ≤ ⟪K (p + z) v, v⟫_ℝ) {z z' : E} (hz : z ∈ N) (hz' : z' ∈ N) (hr : ‖z‖ ≤ r) (hr' : ‖z'‖ ≤ r) :
    m * ‖z - z'‖ ^ 2 ≤ ⟪k (p + z) - k (p + z'), z - z'⟫_ℝ := by
  have h1 : ∀ t : ℝ, HasDerivAt (fun t : ℝ => p + (z' + t • (z - z'))) (z - z') t := fun t => by
    simpa using (((hasDerivAt_id t).smul_const (z - z')).const_add z').const_add p
  have h2 : ∀ t : ℝ, HasDerivAt (fun t : ℝ => ⟪k (p + (z' + t • (z - z'))), z - z'⟫_ℝ) ⟪K (p + (z' + t • (z - z'))) (z - z'), z - z'⟫_ℝ t :=
    fun t => by simpa using ((hk _).comp_hasDerivAt t (h1 t)).inner ℝ (hasDerivAt_const t (z - z'))
  obtain ⟨t, ht, h3⟩ := exists_hasDerivAt_eq_slope _ _ zero_lt_one (fun t _ => (h2 t).continuousAt.continuousWithinAt) fun t _ => h2 t
  have h4 : z' + t • (z - z') = (1 - t) • z' + t • z := by module
  have h5 : ‖z' + t • (z - z')‖ ≤ r := by
    rw [h4]
    calc _ ≤ ‖(1 - t) • z'‖ + ‖t • z‖ := norm_add_le _ _
      _ = (1 - t) * ‖z'‖ + t * ‖z‖ := by rw [norm_smul, norm_smul, Real.norm_of_nonneg (by linarith [ht.2]), Real.norm_of_nonneg ht.1.le]
      _ ≤ (1 - t) * r + t * r := by
          have := ht.1; have := ht.2
          gcongr
      _ = r := by ring
  have h6 := hK _ (N.add_mem hz' (N.smul_mem t (N.sub_mem hz hz'))) h5 _ (N.sub_mem hz hz')
  rw [h3] at h6
  simpa [inner_sub_left] using h6

variable [FiniteDimensional ℝ E]

/-- **A minimum orbit persists.** `e` is the gradient of the old energy and `H` its Hessian, `e'` and `H'` those of the new energy `f'`, which is
invariant. On the slice `p + z`, with `z` orthogonal to the orbit at `p` and `‖z‖ ≤ r`, let `H ≥ μ` in the slice directions, let the slice and the orbit
directions span the space, and let the gradients differ by at most `δ < μ r` and the Hessians by at most `μ / 2`. Then there is a point `q` of the slice
within `δ / μ` of `p` such that in the open tube of radius `r` around the old orbit

* the critical points of `f'` are exactly the orbit of `q`, and they are its minima there;
* the kernel of the new Hessian at `q` is the tangent space of its orbit. -/
theorem exists_persistent_minimum (hρ : ∀ x, Continuous fun a => ρ a x) (hA : ∀ j, IsGenerator ρ (A j)) {e e' : E → E} {H H' : E → E →L[ℝ] E}
    {f' : E → ℝ} (he : ∀ x, HasFDerivAt e (H x) x) (he' : ∀ x, HasFDerivAt e' (H' x) x) (hf' : ∀ x, HasGradientAt f' (e' x) x)
    (hinv : ∀ a x, f' (ρ a x) = f' x) (hp : e p = 0) (hr : 0 < r) (hμ : 0 < μ) (hδ : δ < μ * r)
    (hH : ∀ z ∈ (tangent A p)ᗮ, ‖z‖ ≤ r → ∀ v ∈ (tangent A p)ᗮ, μ * ‖v‖ ^ 2 ≤ ⟪H (p + z) v, v⟫_ℝ)
    (hspan : ∀ z ∈ (tangent A p)ᗮ, ‖z‖ ≤ r → (tangent A p)ᗮ ⊔ tangent A (p + z) = ⊤)
    (h1 : ∀ z ∈ (tangent A p)ᗮ, ‖z‖ ≤ r → ‖e' (p + z) - e (p + z)‖ ≤ δ)
    (h2 : ∀ z ∈ (tangent A p)ᗮ, ‖z‖ ≤ r → ‖H' (p + z) - H (p + z)‖ ≤ μ / 2) :
    ∃ q, q - p ∈ (tangent A p)ᗮ ∧ ‖q - p‖ ≤ δ / μ ∧ e' q = 0 ∧
      (∀ y, (∃ a, ‖ρ a y - p‖ < r) → (e' y = 0 ↔ ∃ a, y = ρ a q) ∧ f' q ≤ f' y) ∧ ∀ v, H' q v = 0 ↔ v ∈ tangent A q := by
  set N := (tangent A p)ᗮ with hN
  have hH' : ∀ z ∈ N, ‖z‖ ≤ r → ∀ v ∈ N, μ / 2 * ‖v‖ ^ 2 ≤ ⟪H' (p + z) v, v⟫_ℝ := fun z hz hzr v hv => by
    have h3 := (abs_le.mp ((abs_real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right
      ((H' (p + z) - H (p + z)).le_of_opNorm_le (h2 z hz hzr) v) (norm_nonneg v)))).1
    have h4 : ⟪(H' (p + z) - H (p + z)) v, v⟫_ℝ = ⟪H' (p + z) v, v⟫_ℝ - ⟪H (p + z) v, v⟫_ℝ := inner_sub_left _ _ _
    rw [h4] at h3
    nlinarith [hH z hz hzr v hv]
  -- the new gradient points outwards on the boundary of the slice
  have hout : ∀ z ∈ N, ‖z‖ ≤ r → μ * ‖z‖ ^ 2 - δ * ‖z‖ ≤ ⟪e' (p + z), z⟫_ℝ := fun z hz hzr => by
    have h3 := monotone_slice he hH hz N.zero_mem hzr (by simpa using hr.le)
    rw [add_zero, hp, sub_zero, sub_zero] at h3
    have h4 := (abs_le.mp ((abs_real_inner_le_norm (e' (p + z) - e (p + z)) z).trans (mul_le_mul_of_nonneg_right (h1 z hz hzr) (norm_nonneg z)))).1
    rw [inner_sub_left] at h4
    linarith
  -- the minimum on the closed slice
  set D : Set E := (N : Set E) ∩ closedBall 0 r with hD
  have hDmem : ∀ z, z ∈ D ↔ z ∈ N ∧ ‖z‖ ≤ r := fun z => by rw [hD, Set.mem_inter_iff, mem_closedBall_zero_iff]; rfl
  have hDc : IsCompact D := (isCompact_closedBall _ _).inter_left N.isClosed_of_finiteDimensional
  have hDv : Convex ℝ D := N.convex.inter (convex_closedBall _ _)
  have hφ : ∀ z, HasFDerivAt (fun z => f' (p + z)) (innerSL ℝ (e' (p + z))) z := fun z => by
    have h3 := (hf' (p + z)).hasFDerivAt.comp z ((hasFDerivAt_id z).const_add p)
    exact h3
  obtain ⟨z, hzD, hmin⟩ := hDc.exists_isMinOn ⟨0, (hDmem 0).mpr ⟨N.zero_mem, by simpa using hr.le⟩⟩
    (fun z _ => (hφ z).continuousAt.continuousWithinAt)
  obtain ⟨hz, hzr⟩ := (hDmem z).mp hzD
  have hvar : ∀ w ∈ D, 0 ≤ ⟪e' (p + z), w - z⟫_ℝ := fun w hw =>
    IsLocalMinOn.hasFDerivWithinAt_nonneg hmin.isLocalMinOn (hφ z).hasFDerivWithinAt (sub_mem_posTangentConeAt_of_segment_subset (hDv.segment_subset hzD hw))
  have hzδ : μ * ‖z‖ ≤ δ := by
    have h3 := hvar 0 ((hDmem 0).mpr ⟨N.zero_mem, by simpa using hr.le⟩)
    rw [zero_sub, inner_neg_right] at h3
    have h4 := hout z hz hzr
    rcases (norm_nonneg z).eq_or_lt with h5 | h5
    · rw [← h5, mul_zero]
      exact (norm_nonneg _).trans (h1 0 N.zero_mem (by simpa using hr.le))
    · nlinarith
  have hzr' : ‖z‖ < r := by nlinarith
  have hnormal : ∀ v ∈ N, ⟪e' (p + z), v⟫_ℝ = 0 := by
    have h3 : ∀ v ∈ N, 0 ≤ ⟪e' (p + z), v⟫_ℝ := fun v hv => by
      set s := (r - ‖z‖) / (‖v‖ + 1) with hs
      have hs0 : 0 < s := div_pos (by linarith) (by positivity)
      have h4 : ‖z + s • v‖ ≤ r := by
        refine (norm_add_le _ _).trans ?_
        rw [norm_smul, Real.norm_of_nonneg hs0.le]
        have h5 : s * (‖v‖ + 1) = r - ‖z‖ := div_mul_cancel₀ _ (by positivity)
        linarith
      have h5 := hvar _ ((hDmem _).mpr ⟨N.add_mem hz (N.smul_mem s hv), h4⟩)
      rw [add_sub_cancel_left, real_inner_smul_right] at h5
      exact nonneg_of_mul_nonneg_right h5 hs0
    intro v hv
    have h4 := h3 (-v) (N.neg_mem hv)
    rw [inner_neg_right] at h4
    linarith [h3 v hv]
  have horbit : ∀ x, ∀ w ∈ tangent A x, ⟪e' x, w⟫_ℝ = 0 := fun x w hw => by
    rw [real_inner_comm]
    exact inner_eq_zero_of_tangent (fun j => by
      rw [real_inner_comm]; exact inner_generator_eq_zero (hf' x) fun t => invariant_exp (hA j) hinv t x) hw
  have hcrit : e' (p + z) = 0 := by
    have h3 : e' (p + z) ∈ N ⊔ tangent A (p + z) := by rw [hspan z hz hzr]; trivial
    obtain ⟨n, hn, t, ht, h4⟩ := Submodule.mem_sup.mp h3
    have h5 : ⟪e' (p + z), n + t⟫_ℝ = 0 := by rw [inner_add_right, hnormal n hn, horbit _ t ht, add_zero]
    rw [h4] at h5
    exact inner_self_eq_zero.mp h5
  have hequi := gradient_equivariant (ρ := ρ) (g := e') hinv hf'
  refine ⟨p + z, by rwa [add_sub_cancel_left], ?_, hcrit, ?_, ?_⟩
  · rw [add_sub_cancel_left, le_div_iff₀ hμ]; linarith
  · rintro y ⟨b, hb⟩
    obtain ⟨a, ha, hn⟩ := exists_normal_representative hρ p y
    have hw : ρ a y - p ∈ N := (Submodule.mem_orthogonal _ _).mpr fun v hv => inner_eq_zero_of_tangent (fun j => hn _ (hA j)) hv
    have hwr : ‖ρ a y - p‖ ≤ r := ((ha b).trans_lt hb).le
    refine ⟨⟨fun hy => ⟨a⁻¹, ?_⟩, ?_⟩, ?_⟩
    · have h3 := monotone_slice he' hH' hw hz hwr hzr
      rw [add_sub_cancel, hequi, hy, map_zero, hcrit, sub_zero, inner_zero_left] at h3
      have h4 : ‖ρ a y - p - z‖ = 0 := by
        have : ‖ρ a y - p - z‖ ^ 2 ≤ 0 := by nlinarith
        nlinarith [norm_nonneg (ρ a y - p - z)]
      have h5 : ρ a y = p + z := by rw [norm_eq_zero, sub_sub, sub_eq_zero] at h4; exact h4
      rw [← h5, rho_inv_apply]
    · rintro ⟨c, rfl⟩
      rw [hequi, hcrit, map_zero]
    · have h3 : f' (p + z) ≤ f' (p + (ρ a y - p)) := hmin ((hDmem _).mpr ⟨hw, hwr⟩)
      rwa [add_sub_cancel, hinv] at h3
  · -- the kernel contains the orbit directions, since the whole orbit is critical
    have hker : ∀ w ∈ tangent A (p + z), H' (p + z) w = 0 := fun w hw => by
      induction hw using Submodule.span_induction with
      | mem w hw =>
        obtain ⟨j, rfl⟩ := hw
        have h3 := hasDerivAt_exp_apply (A j) (p + z)
        have h4 : HasFDerivAt e' (H' (p + z)) (NormedSpace.exp ((0 : ℝ) • A j) (p + z)) := by simpa using he' (p + z)
        have h5 := h4.comp_hasDerivAt (0 : ℝ) h3
        refine h5.unique ((hasDerivAt_const (0 : ℝ) (0 : E)).congr_of_eventuallyEq (.of_forall fun t => ?_))
        obtain ⟨a, ha⟩ := hA j t
        change e' (NormedSpace.exp (t • A j) (p + z)) = 0
        rw [← ha, hequi, hcrit, map_zero]
      | zero => exact map_zero _
      | add v w _ _ hv hw => rw [map_add, hv, hw, add_zero]
      | smul c v _ hv => rw [map_smul, hv, smul_zero]
    refine fun v => ⟨fun hv => ?_, hker v⟩
    have h3 : v ∈ N ⊔ tangent A (p + z) := by rw [hspan z hz hzr]; trivial
    obtain ⟨n, hn, t, ht, rfl⟩ := Submodule.mem_sup.mp h3
    rw [map_add, hker t ht, add_zero] at hv
    have h4 := hH' z hz hzr n hn
    rw [hv, inner_zero_left] at h4
    have h6 : ‖n‖ ^ 2 ≤ 0 := by nlinarith
    have h5 : ‖n‖ = 0 := pow_eq_zero_iff two_ne_zero |>.mp (le_antisymm h6 (sq_nonneg _))
    rw [norm_eq_zero.mp h5, zero_add]
    exact ht

end Persistence

end Lenticulum.SymmetricMinima
