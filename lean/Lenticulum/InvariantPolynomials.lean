import Lenticulum.PolynomialDensity
import Lenticulum.SymmetricMinima
import Mathlib.Topology.TietzeExtension

/-!
# Invariant polynomials

`vault/Relation Learners/Universal Approximation Modulo Latent Symmetries.md` §2–§4. A compact group acts on the latent space `E` by linear isometries and
leaves the query in `X` fixed.

* `average_derivatives`: averaging over the group does not increase the error of any derivative.
* `exists_invariant_polynomial`: so an invariant `Cᵐ` function has exactly invariant polynomials close to it, with all derivatives up to order `m`.
* `exists_invariant_polynomial_accepted`: compact sets of orbits, as the accepted sets of an invariant polynomial.
* `exists_polynomial_persistent_minima`: the minimum orbits of an invariant `C²` energy persist for an invariant polynomial, for all queries at once.
-/

open MeasureTheory Module Filter Topology Metric Set Lenticulum.SymmetricImplicit Lenticulum.SymmetricMinima
open scoped InnerProductSpace

namespace Lenticulum

/-! ### The derivatives of an average -/

section Average

variable {G : Type*} [TopologicalSpace G] [CompactSpace G] [MeasurableSpace G] [BorelSpace G] {ν : Measure G} [IsProbabilityMeasure ν]
  {V : Type} [NormedAddCommGroup V] [NormedSpace ℝ V] [FiniteDimensional ℝ V]

omit [CompactSpace G] [MeasurableSpace G] [BorelSpace G] in
/-- A strongly continuous family of contractions is jointly continuous. -/
theorem continuous_contraction_apply {F F' : Type} [NormedAddCommGroup F] [NormedSpace ℝ F] [NormedAddCommGroup F'] [NormedSpace ℝ F'] {B : G → F →L[ℝ] F'}
    (hB1 : ∀ a, ‖B a‖ ≤ 1) (hB : ∀ y, Continuous fun a => B a y) {T : Type*} [TopologicalSpace T] {α : T → G} (hα : Continuous α) {y : T → F}
    (hy : Continuous y) : Continuous fun t => B (α t) (y t) := by
  refine continuous_iff_continuousAt.mpr fun t₀ => ?_
  rw [ContinuousAt, tendsto_iff_norm_sub_tendsto_zero]
  have h1 : Tendsto (fun t => ‖y t - y t₀‖ + ‖B (α t) (y t₀) - B (α t₀) (y t₀)‖) (𝓝 t₀) (𝓝 0) := by
    have h2 := ((hy.sub continuous_const).norm.add ((((hB (y t₀)).comp hα).sub continuous_const).norm)).tendsto (f := fun t =>
      ‖y t - y t₀‖ + ‖B (α t) (y t₀) - B (α t₀) (y t₀)‖) t₀
    simpa using h2
  refine squeeze_zero (fun _ => norm_nonneg _) (fun t => ?_) h1
  have h3 : B (α t) (y t) - B (α t₀) (y t₀) = B (α t) (y t - y t₀) + (B (α t) (y t₀) - B (α t₀) (y t₀)) := by rw [map_sub]; abel
  rw [h3]
  refine (norm_add_le _ _).trans (add_le_add ?_ le_rfl)
  simpa using (B (α t)).le_of_opNorm_le (hB1 (α t)) (y t - y t₀)

variable {T : G → V →L[ℝ] V} (hT1 : ∀ a, ‖T a‖ ≤ 1) (hT : ∀ x, Continuous fun a => T a x)
include hT1 hT

/-- The bound for a derivative of `∫ B a (g (T a z)) da`, with contractions `B a` and `T a`. -/
theorem norm_iteratedFDeriv_mean_le (k : ℕ) : ∀ (F F' : Type) [NormedAddCommGroup F] [NormedSpace ℝ F] [NormedAddCommGroup F'] [NormedSpace ℝ F']
    [FiniteDimensional ℝ F] [FiniteDimensional ℝ F'] (g : V → F) (B : G → F →L[ℝ] F'), ContDiff ℝ k g → (∀ a, ‖B a‖ ≤ 1) → (∀ y, Continuous fun a => B a y) →
    ∀ (z : V) (ε : ℝ), (∀ a, ‖iteratedFDeriv ℝ k g (T a z)‖ ≤ ε) → ‖iteratedFDeriv ℝ k (fun z => ∫ a, B a (g (T a z)) ∂ν) z‖ ≤ ε := by
  induction k with
  | zero =>
    intro F F' _ _ _ _ _ _ g B hg hB1 hB z ε h
    simp only [norm_iteratedFDeriv_zero] at h ⊢
    refine (norm_integral_le_of_norm_le_const (C := ε) (.of_forall fun a => ?_)).trans (by simp)
    exact ((B a).le_of_opNorm_le (hB1 a) _).trans (by simpa using h a)
  | succ k ih =>
    intro F F' _ _ _ _ _ _ g B hg hB1 hB z ε h
    haveI := FiniteDimensional.proper_real F'
    haveI := FiniteDimensional.proper_real (V →L[ℝ] F')
    haveI := FiniteDimensional.proper_real V
    have hg1 : ContDiff ℝ 1 g := hg.of_le (by exact_mod_cast Nat.succ_le_succ (Nat.zero_le k))
    have hg' : Continuous (fderiv ℝ g) := hg1.continuous_fderiv one_ne_zero
    let B' : G → (V →L[ℝ] F) →L[ℝ] (V →L[ℝ] F') := fun a =>
      (ContinuousLinearMap.compL ℝ V F F' (B a)).comp ((ContinuousLinearMap.compL ℝ V V F).flip (T a))
    have hB'a : ∀ a X y, B' a X y = B a (X (T a y)) := fun a X y => rfl
    have hB'1 : ∀ a, ‖B' a‖ ≤ 1 := fun a => by
      refine ContinuousLinearMap.opNorm_le_bound _ zero_le_one fun X => ContinuousLinearMap.opNorm_le_bound _ (by positivity) fun y => ?_
      rw [hB'a, one_mul]
      refine ((B a).le_of_opNorm_le (hB1 a) _).trans ?_
      rw [one_mul]
      refine (X.le_opNorm _).trans (mul_le_mul_of_nonneg_left ?_ (norm_nonneg _))
      simpa using (T a).le_of_opNorm_le (hT1 a) y
    have hB' : ∀ X, Continuous fun a => B' a X := fun X =>
      continuous_clm_apply.mpr fun y => continuous_contraction_apply hB1 hB continuous_id (X.continuous.comp (hT y))
    have hd : ∀ z, HasFDerivAt (fun z => ∫ a, B a (g (T a z)) ∂ν) (∫ a, B' a (fderiv ℝ g (T a z)) ∂ν) z := fun z => by
      obtain ⟨C, hC⟩ := (isCompact_closedBall (0 : V) (‖z‖ + 1)).exists_bound_of_continuousOn hg'.continuousOn
      have c1 : ∀ z, Continuous fun a => B a (g (T a z)) := fun z => continuous_contraction_apply hB1 hB continuous_id (hg1.continuous.comp (hT z))
      have c2 : Continuous fun a => B' a (fderiv ℝ g (T a z)) := continuous_contraction_apply hB'1 hB' continuous_id (hg'.comp (hT z))
      refine hasFDerivAt_integral_of_dominated_of_fderiv_le (𝕜 := ℝ) (F := fun z a => B a (g (T a z))) (F' := fun z a => B' a (fderiv ℝ g (T a z)))
        (bound := fun _ => C) (ball_mem_nhds z one_pos) (.of_forall fun z => (c1 z).aestronglyMeasurable) ?_ c2.aestronglyMeasurable
        (.of_forall fun a x hx => ?_) (integrable_const _) (.of_forall fun a x _ => ?_)
      · obtain ⟨D, hD⟩ := isCompact_univ.exists_bound_of_continuousOn (c1 z).continuousOn
        exact Integrable.of_bound (c1 z).aestronglyMeasurable D (.of_forall fun a => hD a trivial)
      · refine ((B' a).le_of_opNorm_le (hB'1 a) _).trans ?_
        rw [one_mul]
        refine hC _ (mem_closedBall_zero_iff.mpr ?_)
        have h2 : ‖T a x‖ ≤ ‖x‖ := by simpa using (T a).le_of_opNorm_le (hT1 a) x
        have h3 : ‖x‖ ≤ ‖z‖ + 1 := by
          have := norm_le_norm_add_norm_sub' x z
          rw [mem_ball, dist_eq_norm] at hx
          linarith
        exact h2.trans h3
      · exact (B a).hasFDerivAt.comp x (((hg1.differentiable one_ne_zero _).hasFDerivAt).comp x (T a).hasFDerivAt)
    rw [← norm_iteratedFDeriv_fderiv, show fderiv ℝ (fun z => ∫ a, B a (g (T a z)) ∂ν) = fun z => ∫ a, B' a (fderiv ℝ g (T a z)) ∂ν from
      funext fun z => (hd z).fderiv]
    refine ih (V →L[ℝ] F) (V →L[ℝ] F') (fderiv ℝ g) B' (hg.fderiv_right (by norm_cast)) hB'1 hB' z ε fun a => ?_
    rw [norm_iteratedFDeriv_fderiv]
    exact h a

end Average

variable {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] {G : Type*} [Group G] {ρ : G →* (E ≃ₗᵢ[ℝ] E)}
  {X : Type} [NormedAddCommGroup X] [NormedSpace ℝ X] [FiniteDimensional ℝ X]

/-- The action on queries and latent vectors: the query stays fixed. -/
noncomputable def jointAction (X : Type) [NormedAddCommGroup X] [NormedSpace ℝ X] (ρ : G →* (E ≃ₗᵢ[ℝ] E)) (a : G) : X × E →L[ℝ] X × E :=
  (ContinuousLinearMap.id ℝ X).prodMap ((ρ a).toContinuousLinearEquiv : E →L[ℝ] E)

omit [FiniteDimensional ℝ E] [FiniteDimensional ℝ X] in
@[simp] theorem jointAction_apply (a : G) (q : X × E) : jointAction X ρ a q = (q.1, ρ a q.2) := rfl

omit [FiniteDimensional ℝ E] [FiniteDimensional ℝ X] in
theorem norm_jointAction_le (a : G) : ‖jointAction X ρ a‖ ≤ 1 :=
  ContinuousLinearMap.opNorm_le_bound _ zero_le_one fun q => by
    rw [jointAction_apply, one_mul, Prod.norm_def, Prod.norm_def, (ρ a).norm_map]

variable [TopologicalSpace G]

omit [FiniteDimensional ℝ E] [FiniteDimensional ℝ X] in
theorem continuous_jointAction (hρ : ∀ x, Continuous fun a => ρ a x) (q : X × E) : Continuous fun a => jointAction X ρ a q :=
  continuous_const.prodMk (hρ q.2)

variable [CompactSpace G] [MeasurableSpace G] [BorelSpace G] {ν : Measure G} [IsProbabilityMeasure ν]

/-- **Averaging does not increase the error of a derivative.** -/
theorem average_derivatives (hρ : ∀ x, Continuous fun a => ρ a x) {g : X × E → ℝ} {k : ℕ} (hg : ContDiff ℝ k g) {q : X × E} {ε : ℝ}
    (h : ∀ a, ‖iteratedFDeriv ℝ k g (q.1, ρ a q.2)‖ ≤ ε) : ‖iteratedFDeriv ℝ k (average ν ρ g) q‖ ≤ ε :=
  norm_iteratedFDeriv_mean_le (ν := ν) (T := jointAction X ρ) norm_jointAction_le (continuous_jointAction hρ) k ℝ ℝ g (fun _ => .id ℝ ℝ) hg
    (fun _ => ContinuousLinearMap.norm_id_le) (fun _ => continuous_const) q ε h

/-- **The average of a polynomial is a polynomial.** -/
theorem average_mem_polyFun (hρ : ∀ x, Continuous fun a => ρ a x) {u : X × E → ℝ} (hu : u ∈ polyFun (X × E)) : average ν ρ u ∈ polyFun (X × E) := by
  have h := integral_mem_polyFun (T := G) (ν := ν) (w := fun _ => 1) (M := jointAction X ρ) (v := fun _ => 0) (fun c hc => by
    obtain ⟨D, hD⟩ := isCompact_univ.exists_bound_of_continuousOn hc.continuousOn
    simpa using Integrable.of_bound hc.aestronglyMeasurable D (.of_forall fun a => hD a trivial)) (continuous_jointAction hρ) continuous_const hu
  simpa [SymmetricMinima.average] using! h

omit [FiniteDimensional ℝ E] [FiniteDimensional ℝ X] in
theorem integrable_action (hρ : ∀ x, Continuous fun a => ρ a x) {g : X × E → ℝ} (hg : Continuous g) (q : X × E) :
    Integrable (fun a => g (q.1, ρ a q.2)) ν := by
  have hc : Continuous fun a => g (q.1, ρ a q.2) := hg.comp (continuous_const.prodMk (hρ q.2))
  obtain ⟨D, hD⟩ := isCompact_univ.exists_bound_of_continuousOn hc.continuousOn
  exact Integrable.of_bound hc.aestronglyMeasurable D (.of_forall fun a => hD a trivial)

omit [FiniteDimensional ℝ E] [FiniteDimensional ℝ X] [CompactSpace G] [MeasurableSpace G] [BorelSpace G] in
theorem continuous_action (hρ : ∀ x, Continuous fun a => ρ a x) : Continuous fun p : (X × E) × G => (p.1.1, ρ p.2 p.1.2) := by
  have h := continuous_contraction_apply (B := jointAction X ρ) norm_jointAction_le (continuous_jointAction hρ)
    (continuous_snd : Continuous fun p : (X × E) × G => p.2) continuous_fst
  simpa only [jointAction_apply] using h

/-- **Exactly invariant polynomials approximate an invariant `Cᵐ` function**, with its derivatives up to order `m`, on an invariant compact set. The function
has to be `Cᵐ` and invariant on an open neighbourhood only. -/
theorem exists_invariant_polynomial [IsTopologicalGroup G] [ν.IsMulRightInvariant] (hρ : ∀ x, Continuous fun a => ρ a x) {m : ℕ} {U K : Set (X × E)}
    (hU : IsOpen U) (hK : IsCompact K) (hKi : ∀ a, ∀ q ∈ K, (q.1, ρ a q.2) ∈ K) (hKU : K ⊆ U)
    {f : X × E → ℝ} (hf : ContDiffOn ℝ m f U) (hfi : ∀ a, ∀ q ∈ U, f (q.1, ρ a q.2) = f q) {ε : ℝ} (hε : 0 < ε) :
    ∃ u ∈ polyFun (X × E), average ν ρ u ∈ polyFun (X × E) ∧ (∀ x a h, average ν ρ u (x, ρ a h) = average ν ρ u (x, h)) ∧
      ∀ k ≤ m, ∀ q ∈ K, ‖iteratedFDeriv ℝ k (average ν ρ u - f) q‖ ≤ ε := by
  obtain ⟨f', hf', hc, hff'⟩ := exists_hasCompactSupport_eventuallyEq hU hK hKU hf
  obtain ⟨u, hu, h1⟩ := exists_polyFun_close_of_hasCompactSupport hf' hc hK hε
  refine ⟨u, hu, average_mem_polyFun hρ hu, fun x a h => average_invariant u x a h, fun k hk q hq => ?_⟩
  have hum : ContDiff ℝ m u := contDiff_polyFun hu
  -- near `q` the average of the cut-off function is `f`
  have h2 : ∀ᶠ q' in 𝓝 q, ∀ a ∈ (univ : Set G), f' (q'.1, ρ a q'.2) = f (q'.1, ρ a q'.2) :=
    isCompact_univ.eventually_forall_of_forall_eventually fun a _ => by
      have h5 : ∀ᶠ y in 𝓝 (q.1, ρ a q.2), f' y = f y := hff'.filter_mono (nhds_le_nhdsSet (hKi a q hq))
      exact ((continuous_action hρ).tendsto (q, a)).eventually h5
  have h3 : average ν ρ u - f =ᶠ[𝓝 q] average ν ρ (u - f') := by
    filter_upwards [h2, hU.mem_nhds (hKU hq)] with q' hq' hqU
    have h4 : ∀ a, f' (q'.1, ρ a q'.2) = f q' := fun a => (hq' a trivial).trans (hfi a q' hqU)
    simp only [SymmetricMinima.average, Pi.sub_apply]
    rw [integral_sub (integrable_action hρ hum.continuous q') (integrable_action hρ hf'.continuous q')]
    simp [h4]
  rw [(h3.iteratedFDeriv ℝ k).eq_of_nhds]
  exact average_derivatives hρ ((hum.sub hf').of_le (by exact_mod_cast hk)) fun a => h1 k hk _ (hKi a q hq)

/-- **Compact sets of orbits as the accepted sets of an invariant polynomial.** -/
theorem exists_invariant_polynomial_accepted [IsTopologicalGroup G] [ν.IsMulRightInvariant] (hρ : ∀ x, Continuous fun a => ρ a x) {S : Set X}
    (hS : IsCompact S) {F : S → Set E} (hF : ∀ x, IsCompact (F x)) (hne : ∀ x, (F x).Nonempty) (hinv : ∀ x a, ∀ y ∈ F x, ρ a y ∈ F x)
    (hcont : ∀ x, Tendsto (fun x' => hausdorffDist (F x) (F x')) (𝓝 x) (𝓝 0)) {K : Set E} (hKc : IsCompact K) (hK : ∀ a, ∀ h ∈ K, ρ a h ∈ K)
    (hFK : ∀ x, F x ⊆ K) {ε : ℝ} (hε : 0 < ε) :
    ∃ v ∈ polyFun (X × E), (∀ x a h, v (x, ρ a h) = v (x, h)) ∧ ∀ x : S, hausdorffDist (F x) {h ∈ K | v (x, h) ≤ ε} ≤ 2 * ε := by
  have hι : IsClosedEmbedding (Prod.map Subtype.val id : S × E → X × E) := hS.isClosed.isClosedEmbedding_subtypeVal.prodMap .id
  obtain ⟨w, ⟨u, hu, rfl⟩, -, h⟩ := exists_invariant_accepted (ν := ν) hρ hF hne hinv hcont hK hFK
    (U := (fun u : X × E → ℝ => u ∘ (Prod.map Subtype.val id : S × E → X × E)) '' polyFun (X × E))
    (by rintro _ ⟨u, hu, rfl⟩; exact (contDiff_polyFun hu (m := 0)).continuous.comp hι.continuous)
    (fun f hf δ hδ => by
      obtain ⟨f', hf'⟩ := ContinuousMap.exists_extension' hι ⟨f, hf⟩
      obtain ⟨u, hu, h⟩ := exists_polyFun_near f'.continuous (hS.prod hKc) hδ
      refine ⟨_, ⟨u, hu, rfl⟩, fun x k hk => ?_⟩
      have h1 : f' (x, k) = f (x, k) := congrFun hf' (x, k)
      rw [← h1]
      exact h (x, k) ⟨x.2, hk⟩) hε
  exact ⟨average ν ρ u, average_mem_polyFun hρ hu, fun x a h => average_invariant u x a h, h⟩

omit [FiniteDimensional ℝ E] [FiniteDimensional ℝ X] in
/-- The derivatives along the latent coordinates are at most the full ones. -/
theorem norm_iteratedFDeriv_section_le {g : X × E → ℝ} {k : ℕ} (hg : ContDiff ℝ k g) (x : X) (h : E) :
    ‖iteratedFDeriv ℝ k (fun h => g (x, h)) h‖ ≤ ‖iteratedFDeriv ℝ k g (x, h)‖ := by
  have h1 : (fun h => g (x, h)) = (fun q => g (q + (x, 0))) ∘ ContinuousLinearMap.inr ℝ X E := by ext h; simp
  have h2 : ContDiff ℝ k fun q => g (q + (x, 0)) := hg.comp (contDiff_id.add contDiff_const)
  rw [h1, ContinuousLinearMap.iteratedFDeriv_comp_right _ h2 h le_rfl, iteratedFDeriv_comp_add_right]
  refine (ContinuousMultilinearMap.norm_compContinuousLinearMap_le _ _).trans ?_
  have h3 : ContinuousLinearMap.inr ℝ X E h + (x, 0) = (x, h) := by simp
  rw [h3]
  refine mul_le_of_le_one_right (norm_nonneg _) (Finset.prod_le_one₀ (fun _ _ => norm_nonneg _) fun _ _ => ContinuousLinearMap.norm_inr_le_one ℝ X E)

/-- **The minimum orbits persist for an invariant polynomial.** Let `Ψ` be an invariant `C²` energy, and let every index `i` (a query, or a query and a
branch) have a critical orbit of `Ψ (x i, ·)` at `p i`, with the curvature `μ` and the spanning condition of `exists_persistent_minimum` on the slice of
radius `r`. The queries lie in a compact set, and the slices in a compact invariant one. Then for every `δ` with `0 < δ < μ r` one invariant polynomial has, for all `i`,
exactly one critical orbit in the open tube of radius `r` around the old one. It is a minimum there, within `δ / μ`, and its Hessian is 0 only along the
orbit. -/
theorem exists_polynomial_persistent_minima [IsTopologicalGroup G] [ν.IsMulRightInvariant] (hρ : ∀ x, Continuous fun a => ρ a x)
    {J : Type*} {A : J → E →L[ℝ] E} (hA : ∀ j, IsGenerator ρ (A j)) {Ψ : X × E → ℝ} (hΨ : ContDiff ℝ 2 Ψ)
    (hinv : ∀ x a h, Ψ (x, ρ a h) = Ψ (x, h)) {S : Set X} (hS : IsCompact S) {K : Set E} (hK : IsCompact K) (hKi : ∀ a, ∀ h ∈ K, ρ a h ∈ K)
    {I : Type*} {x : I → X} (hx : ∀ i, x i ∈ S) {p : I → E} {r μ δ : ℝ} (hr : 0 < r) (hμ : 0 < μ) (hδ0 : 0 < δ) (hδ : δ < μ * r)
    (hslice : ∀ i, ∀ z ∈ (tangent A (p i))ᗮ, ‖z‖ ≤ r → p i + z ∈ K)
    (hp : ∀ i, gradient (fun h => Ψ (x i, h)) (p i) = 0)
    (hH : ∀ i, ∀ z ∈ (tangent A (p i))ᗮ, ‖z‖ ≤ r → ∀ v ∈ (tangent A (p i))ᗮ,
      μ * ‖v‖ ^ 2 ≤ ⟪fderiv ℝ (gradient fun h => Ψ (x i, h)) (p i + z) v, v⟫_ℝ)
    (hspan : ∀ i, ∀ z ∈ (tangent A (p i))ᗮ, ‖z‖ ≤ r → (tangent A (p i))ᗮ ⊔ tangent A (p i + z) = ⊤) :
    ∃ u ∈ polyFun (X × E), (∀ x a h, u (x, ρ a h) = u (x, h)) ∧ ∀ i, ∃ q, q - p i ∈ (tangent A (p i))ᗮ ∧ ‖q - p i‖ ≤ δ / μ ∧
      gradient (fun h => u (x i, h)) q = 0 ∧
      (∀ y, (∃ a, ‖ρ a y - p i‖ < r) → (gradient (fun h => u (x i, h)) y = 0 ↔ ∃ a, y = ρ a q) ∧ u (x i, q) ≤ u (x i, y)) ∧
      ∀ v, fderiv ℝ (gradient fun h => u (x i, h)) q v = 0 ↔ v ∈ tangent A q := by
  obtain ⟨u, -, hu, hui, h⟩ := exists_invariant_polynomial (ν := ν) (m := 2) (K := S ×ˢ K) hρ isOpen_univ (hS.prod hK)
    (fun a q hq => ⟨hq.1, hKi a _ hq.2⟩) (subset_univ _) hΨ.contDiffOn (fun a q _ => hinv q.1 a q.2) (lt_min hδ0 (half_pos hμ))
  refine ⟨_, hu, hui, fun i => ?_⟩
  have hu2 : ContDiff ℝ 2 (average ν ρ u) := contDiff_polyFun hu
  generalize average ν ρ u = w at *
  have hsec : ∀ g : X × E → ℝ, ContDiff ℝ 2 g → ContDiff ℝ 2 fun h => g (x i, h) := fun g hg => hg.comp (contDiff_const.prodMk contDiff_id)
  have hgr : ∀ g : X × E → ℝ, ContDiff ℝ 2 g → ContDiff ℝ 1 (gradient fun h => g (x i, h)) := fun g hg =>
    (InnerProductSpace.toDual ℝ E).symm.contDiff.comp ((hsec g hg).fderiv_right (by norm_num))
  have hdiff : ∀ y, gradient (fun h => w (x i, h)) y - gradient (fun h => Ψ (x i, h)) y = gradient (fun h => (w - Ψ) (x i, h)) y := fun y => by
    have h1 : fderiv ℝ (fun h => (w - Ψ) (x i, h)) y = fderiv ℝ (fun h => w (x i, h)) y - fderiv ℝ (fun h => Ψ (x i, h)) y :=
      fderiv_fun_sub ((hsec w hu2).differentiable two_ne_zero y) ((hsec Ψ hΨ).differentiable two_ne_zero y)
    rw [gradient, gradient, gradient, h1, map_sub]
  have hs := hsec _ (hu2.sub hΨ)
  have hb : ∀ k ≤ 2, ∀ y ∈ K, ‖iteratedFDeriv ℝ k (fun h => (w - Ψ) (x i, h)) y‖ ≤ min δ (μ / 2) := fun k hk y hy =>
    (norm_iteratedFDeriv_section_le ((hu2.sub hΨ).of_le (by exact_mod_cast hk)) _ _).trans (h k hk _ ⟨hx i, hy⟩)
  refine exists_persistent_minimum hρ hA (e := gradient fun h => Ψ (x i, h)) (e' := gradient fun h => w (x i, h))
    (H := fderiv ℝ (gradient fun h => Ψ (x i, h))) (H' := fderiv ℝ (gradient fun h => w (x i, h))) (f' := fun h => w (x i, h))
    (fun y => ((hgr Ψ hΨ).differentiable one_ne_zero y).hasFDerivAt) (fun y => ((hgr w hu2).differentiable one_ne_zero y).hasFDerivAt)
    (fun y => ((hsec w hu2).differentiable two_ne_zero y).hasGradientAt) (fun a y => hui _ a y) (hp i) hr hμ hδ (hH i) (hspan i) (fun z hz hzr => ?_)
    (fun z hz hzr => ?_)
  · have h1 := (hb 1 one_le_two _ (hslice i z hz hzr)).trans (min_le_left _ _)
    rw [hdiff, gradient, LinearIsometryEquiv.norm_map]
    rwa [norm_iteratedFDeriv_one] at h1
  · have h1 := (hb 2 le_rfl _ (hslice i z hz hzr)).trans (min_le_right _ _)
    have h2 : fderiv ℝ (gradient fun h => w (x i, h)) (p i + z) - fderiv ℝ (gradient fun h => Ψ (x i, h)) (p i + z) =
        fderiv ℝ (gradient fun h => (w - Ψ) (x i, h)) (p i + z) := by
      rw [← fderiv_sub ((hgr w hu2).differentiable one_ne_zero _) ((hgr Ψ hΨ).differentiable one_ne_zero _)]
      congr 1
      exact funext hdiff
    rw [← norm_iteratedFDeriv_fderiv (n := 1), norm_iteratedFDeriv_one] at h1
    rw [h2]
    refine le_trans (le_of_eq ?_) h1
    have h3 := (InnerProductSpace.toDual ℝ E).symm.norm_iteratedFDeriv_comp_left (fderiv ℝ fun h => (w - Ψ) (x i, h)) (p i + z) 1
    rw [norm_iteratedFDeriv_one, norm_iteratedFDeriv_one] at h3
    exact h3

end Lenticulum
