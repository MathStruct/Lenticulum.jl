import Lenticulum.ImplicitDiffusion

/-!
# The node sum can realise any target

Vault note: `Universal Approximation for Implicit Diffusion Learners`, §3, Lemma 2 (inverting a finite sum
of shifts) and Proposition 3 (exact realisation). Julia: `field_nodes`
(`lib/VariationalDiffusion.jl/src/implicit.jl`), the energy network of `energy_network.jl`.

The proof is the note's recursion, with one simplification: the shift `s₁` farthest from the origin is
itself a direction in which it lies strictly above all others, so no generic direction is chosen. Only
the weight of that shift has to be nonzero.
-/

open Filter Topology Set
open scoped InnerProductSpace ContDiff

namespace Lenticulum

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
  {G : Type*} [NormedAddCommGroup G] [NormedSpace ℝ G]

section Recursion

variable (S : Finset V) (γ : V → ℝ) (a : V) (f : V → G)

/-- The iterates of the note's recursion `H(u) = γ₁⁻¹ (f(u - s₁) - ∑_{j ≥ 2} γ_j H(u - s₁ + s_j))`. -/
noncomputable def shiftIter [DecidableEq V] : ℕ → V → G
  | 0, _ => 0
  | N + 1, u => (γ a)⁻¹ • (f (u - a) - ∑ s ∈ S.erase a, γ s • shiftIter N (u - a + s))

variable {S γ a f} [DecidableEq V]

theorem contDiff_shiftIter {n : ℕ∞ω} (hf : ContDiff ℝ n f) (N : ℕ) :
    ContDiff ℝ n (shiftIter S γ a f N) := by
  induction N with
  | zero => exact contDiff_const
  | succ N ih =>
    refine ContDiff.const_smul _ (ContDiff.sub (hf.comp (by fun_prop)) ?_)
    exact ContDiff.sum fun s _ => (ih.comp (by fun_prop : ContDiff ℝ n fun u => u - a + s)).const_smul _

/-- Below the slab `⟪u, a⟫ < m + N d` the iterates no longer change. -/
theorem shiftIter_stable {d m : ℝ} (hd : ∀ s ∈ S.erase a, ⟪s, a⟫_ℝ + d ≤ ⟪a, a⟫_ℝ)
    (hm : ∀ z, ⟪z, a⟫_ℝ < m - ⟪a, a⟫_ℝ → f z = 0) (N : ℕ) :
    ∀ u, ⟪u, a⟫_ℝ < m + N * d → shiftIter S γ a f (N + 1) u = shiftIter S γ a f N u := by
  induction N with
  | zero =>
    intro u hu
    have : f (u - a) = 0 := hm _ (by rw [inner_sub_left]; simp at hu; linarith)
    simp [shiftIter, this]
  | succ N ih =>
    intro u hu
    rw [shiftIter, shiftIter]
    congr 2
    refine Finset.sum_congr rfl fun s hs => ?_
    rw [ih]
    rw [inner_add_left, inner_sub_left]
    push_cast at hu
    linarith [hd s hs]

end Recursion

/-- **Lemma 2 (inverting a finite sum of shifts).** Any `Cⁿ` function with compact support is
`∑ γ_s H(· + s)` over the distinct shifts `s ∈ S`, for some `Cⁿ` function `H`. -/
theorem exists_shift_inverse {n : ℕ∞ω} {S : Finset V} (hS : S.Nonempty) {γ : V → ℝ}
    (hγ : ∀ s ∈ S, γ s ≠ 0) {f : V → G} (hf : ContDiff ℝ n f) (hc : HasCompactSupport f) :
    ∃ H : V → G, ContDiff ℝ n H ∧ ∀ z, ∑ s ∈ S, γ s • H (z + s) = f z := by
  classical
  obtain ⟨a, haS, hamax⟩ := S.exists_max_image (fun s => ‖s‖) hS
  -- `a` lies strictly above the other shifts in its own direction
  have hlt : ∀ s ∈ S.erase a, ⟪s, a⟫_ℝ < ⟪a, a⟫_ℝ := by
    intro s hs
    have hne := Finset.ne_of_mem_erase hs
    have hle := hamax s (Finset.mem_of_mem_erase hs)
    have h1 : 0 < ‖s - a‖ ^ 2 := by
      have := norm_pos_iff.2 (sub_ne_zero.2 hne); positivity
    rw [norm_sub_sq_real] at h1
    have h2 : ‖s‖ ^ 2 ≤ ‖a‖ ^ 2 := by gcongr
    rw [real_inner_self_eq_norm_sq]
    linarith
  obtain ⟨d, hd0, hd⟩ : ∃ d > 0, ∀ s ∈ S.erase a, ⟪s, a⟫_ℝ + d ≤ ⟪a, a⟫_ℝ := by
    rcases (S.erase a).eq_empty_or_nonempty with h | h
    · exact ⟨1, one_pos, by simp [h]⟩
    · obtain ⟨t, ht, htm⟩ := (S.erase a).exists_max_image (fun s => ⟪s, a⟫_ℝ) h
      exact ⟨⟪a, a⟫_ℝ - ⟪t, a⟫_ℝ, sub_pos.2 (hlt t ht), fun s hs => by linarith [htm s hs]⟩
  obtain ⟨m₀, hm₀⟩ : ∃ m₀, ∀ z ∈ tsupport f, m₀ ≤ ⟪z, a⟫_ℝ := by
    obtain ⟨m₀, h⟩ := (IsCompact.image hc
      (by fun_prop : Continuous fun z : V => ⟪z, a⟫_ℝ)).bddBelow
    exact ⟨m₀, fun z hz => h (mem_image_of_mem _ hz)⟩
  set m := m₀ + ⟪a, a⟫_ℝ with hmdef
  have hm : ∀ z, ⟪z, a⟫_ℝ < m - ⟪a, a⟫_ℝ → f z = 0 := fun z hz => by
    by_contra h
    have := hm₀ z (subset_tsupport f h)
    linarith
  have mono : ∀ {N M : ℕ}, N ≤ M → ∀ u, ⟪u, a⟫_ℝ < m + N * d →
      shiftIter S γ a f M u = shiftIter S γ a f N u := by
    intro N M hNM
    induction M, hNM using Nat.le_induction with
    | base => exact fun _ _ => rfl
    | succ M hM ih =>
      intro u hu
      have : (N : ℝ) * d ≤ M * d := by gcongr
      rw [shiftIter_stable hd hm M u (by linarith), ih u hu]
  have hex : ∀ u : V, ∃ N : ℕ, ⟪u, a⟫_ℝ < m + N * d := fun u => by
    obtain ⟨N, hN⟩ := exists_nat_gt ((⟪u, a⟫_ℝ - m) / d)
    exact ⟨N, by rw [div_lt_iff₀ hd0] at hN; linarith⟩
  choose N hN using hex
  set H : V → G := fun u => shiftIter S γ a f (N u) u with hH
  have hHeq : ∀ (M : ℕ) (u), ⟪u, a⟫_ℝ < m + M * d → H u = shiftIter S γ a f M u := by
    intro M u hu
    rcases le_total (N u) M with h | h
    · exact (mono h u (hN u)).symm
    · exact mono h u hu
  refine ⟨H, contDiff_iff_contDiffAt.2 fun u => ?_, fun z => ?_⟩
  · have hev : H =ᶠ[𝓝 u] shiftIter S γ a f (N u) := by
      have : ∀ᶠ u' in 𝓝 u, ⟪u', a⟫_ℝ < m + N u * d :=
        (by fun_prop : Continuous fun z : V => ⟪z, a⟫_ℝ).continuousAt.eventually_lt_const (hN u)
      exact this.mono fun u' hu' => hHeq _ u' hu'
    exact (contDiff_shiftIter hf _).contDiffAt.congr_of_eventuallyEq hev
  · set M := N (z + a)
    have hM : ⟪z + a, a⟫_ℝ < m + M * d := hN (z + a)
    have h1 : H (z + a) = shiftIter S γ a f (M + 1) (z + a) :=
      hHeq _ _ (by push_cast; linarith)
    have h2 : ∀ s ∈ S.erase a, H (z + s) = shiftIter S γ a f M (z + s) := fun s hs =>
      hHeq _ _ (by rw [inner_add_left] at hM ⊢; linarith [hlt s hs])
    have h3 : ∑ s ∈ S.erase a, γ s • H (z + s) =
        ∑ s ∈ S.erase a, γ s • shiftIter S γ a f M (z + s) :=
      Finset.sum_congr rfl fun s hs => by rw [h2 s hs]
    rw [← Finset.add_sum_erase S _ haS, h3, h1, shiftIter, smul_smul, mul_inv_cancel₀ (hγ a haS), one_smul]
    simp only [add_sub_cancel_right, sub_add_cancel]

variable {K : Type*} [Fintype K]
  {T : Type*} [NormedAddCommGroup T] [NormedSpace ℝ T] [HasContDiffBump T]

/-- **Proposition 3**, for values in any space: with positive weights, a network `E(u, τ)`, `Cⁿ` in both
arguments, has a node sum equal to the target near a compact set, and it vanishes at every node level
other than `τ⋆`. `τ k` is the level of node `k`, or its time features. -/
theorem exists_node_realisation [FiniteDimensional ℝ V] {n : ℕ∞} (c α σ : K → ℝ) (hc : ∀ k, 0 < c k)
    (e : K → V) (τ : K → T) (k₀ : K) (hα : α k₀ ≠ 0)
    (hlevel : ∀ k, τ k = τ k₀ → α k = α k₀ ∧ σ k = σ k₀)
    {C : Set V} (hC : IsCompact C) {f : V → G} (hf : ContDiff ℝ n f) :
    ∃ E : V × T → G, ContDiff ℝ n E ∧ (∀ k u, τ k ≠ τ k₀ → E (u, τ k) = 0) ∧
      ∀ᶠ z in 𝓝ˢ C, ∑ k, c k • E (α k • z + σ k • e k, τ k) = f z := by
  classical
  -- a cutoff that is `1` near `C`
  obtain ⟨χ, hχ, hχc, hχ1⟩ : ∃ χ : V → ℝ, ContDiff ℝ n χ ∧ HasCompactSupport χ ∧
      ∀ᶠ z in 𝓝ˢ C, χ z = 1 := by
    obtain ⟨C', hC', hCC'⟩ := exists_compact_superset hC
    obtain ⟨χ, hχ, -, hsup, hone⟩ := exists_contDiff_support_eq_eq_one_iff (E := V)
      (s := Metric.thickening 1 C') Metric.isOpen_thickening hC'.isClosed
      (Metric.self_subset_thickening one_pos C')
    refine ⟨χ, hχ.of_le (by exact_mod_cast le_top), ?_, ?_⟩
    · refine HasCompactSupport.of_support_subset_isCompact (hC'.cthickening (r := 1)) ?_
      rw [hsup]; exact Metric.thickening_subset_cthickening _ _
    · exact Filter.mem_of_superset (subset_interior_iff_mem_nhdsSet.1 hCC') fun z hz => (hone z).1 hz
  -- a bump in the level
  obtain ⟨b, hb, hb1, hb0⟩ : ∃ b : T → ℝ, ContDiff ℝ n b ∧ b (τ k₀) = 1 ∧
      ∀ k, τ k ≠ τ k₀ → b (τ k) = 0 := by
    obtain ⟨R, hR, hRk⟩ : ∃ R > 0, ∀ k, τ k ≠ τ k₀ → R ≤ dist (τ k) (τ k₀) := by
      rcases (Finset.univ.filter fun k => τ k ≠ τ k₀).eq_empty_or_nonempty with h | h
      · refine ⟨1, one_pos, fun k hk => ?_⟩
        have : k ∈ Finset.univ.filter fun k => τ k ≠ τ k₀ := by simp [hk]
        simp [h] at this
      · obtain ⟨t, ht, hmin⟩ := Finset.exists_min_image _ (fun k => dist (τ k) (τ k₀)) h
        exact ⟨_, dist_pos.2 (Finset.mem_filter.1 ht).2, fun k hk => hmin k (by simp [hk])⟩
    let B : ContDiffBump (τ k₀) := ⟨R / 2, R, half_pos hR, half_lt_self hR⟩
    exact ⟨B, B.contDiff, B.one_of_mem_closedBall (Metric.mem_closedBall_self (half_pos hR).le),
      fun k hk => B.zero_of_le_dist (hRk k hk)⟩
  -- group the equal shifts of level `τ⋆`
  set s : K → V := fun k => (σ k₀ / α k₀) • e k with hs
  set I := Finset.univ.filter fun k => τ k = τ k₀ with hI
  set γ : V → ℝ := fun v => ∑ k ∈ I with s k = v, c k with hγ
  have hk₀ : k₀ ∈ I := by simp [hI]
  obtain ⟨H, hH, hHs⟩ := exists_shift_inverse (S := I.image s) (γ := γ) ⟨s k₀, Finset.mem_image_of_mem _ hk₀⟩
    (fun v hv => by
      obtain ⟨k, hk, rfl⟩ := Finset.mem_image.1 hv
      exact (Finset.sum_pos (fun k _ => hc k) ⟨k, by simp [hk]⟩).ne')
    (hχ.smul hf) (hχc.smul_right (f' := f))
  refine ⟨fun p => b p.2 • H ((α k₀)⁻¹ • p.1), ?_, fun k u hk => by simp [hb0 k hk], ?_⟩
  · exact (hb.comp contDiff_snd).smul (hH.comp (contDiff_fst.const_smul _))
  · refine hχ1.mono fun z hz => ?_
    have h1 : ∑ k, c k • (b (τ k) • H ((α k₀)⁻¹ • (α k • z + σ k • e k))) =
        ∑ k ∈ I, c k • H (z + s k) := by
      rw [hI, Finset.sum_filter]
      refine Finset.sum_congr rfl fun k _ => ?_
      split_ifs with h
      · obtain ⟨h2, h3⟩ := hlevel k h
        rw [h, hb1, one_smul, h2, h3, smul_add, smul_smul, smul_smul, inv_mul_cancel₀ hα, one_smul]
        simp only [hs]
        rw [div_eq_inv_mul]
      · simp [hb0 k h]
    have h2 : ∑ k ∈ I, c k • H (z + s k) = ∑ v ∈ I.image s, γ v • H (z + v) := by
      rw [← Finset.sum_fiberwise_of_maps_to (t := I.image s) (g := s)
        fun k hk => Finset.mem_image_of_mem _ hk]
      refine Finset.sum_congr rfl fun v _ => ?_
      rw [hγ, Finset.sum_smul]
      refine Finset.sum_congr rfl fun k hk => ?_
      rw [(Finset.mem_filter.1 hk).2]
    change ∑ k, c k • (b (τ k) • H ((α k₀)⁻¹ • (α k • z + σ k • e k))) = f z
    rw [h1, h2, hHs z]
    simp [hz]

variable [FiniteDimensional ℝ V] {n : ℕ∞} (w α σ : K → ℝ) (hw : ∀ k, 0 < w k) (e : K → V) (τ : K → T)
  (k₀ : K) (hlevel : ∀ k, τ k = τ k₀ → α k = α k₀ ∧ σ k = σ k₀) {C : Set V} (hC : IsCompact C)

include hw hlevel hC

/-- **Proposition 3 for energy networks.** The learner's energy
`U(z) = ∑ c_k E(α_k z + σ_k ε_k, t_k) - ⟪ℓ, z⟫` can be any `Cⁿ` target near a compact set. -/
theorem exists_energy_realisation (hα : α k₀ ≠ 0) (l : V) {Ψ : V → ℝ} (hΨ : ContDiff ℝ n Ψ) :
    ∃ E : V × T → ℝ, ContDiff ℝ n E ∧ (∀ k u, τ k ≠ τ k₀ → E (u, τ k) = 0) ∧
      ∀ᶠ z in 𝓝ˢ C, ∑ k, w k * E (α k • z + σ k • e k, τ k) - ⟪l, z⟫_ℝ = Ψ z := by
  obtain ⟨E, hE, h0, h⟩ := exists_node_realisation w α σ hw e τ k₀ hα hlevel hC
    (hΨ.add (innerSL ℝ l).contDiff)
  exact ⟨E, hE, h0, h.mono fun z hz => by simp only [smul_eq_mul] at hz; rw [hz]; simp⟩

/-- **Proposition 3 for noise predictors.** The learner's field `nodeField` can be any `Cⁿ` vector field
near a compact set. `w k` stands for the note's `w_k λ_k`. -/
theorem exists_field_realisation (hα : α k₀ ≠ 0) {g : V → V} (hg : ContDiff ℝ n g) :
    ∃ eps : V × T → V, ContDiff ℝ n eps ∧ (∀ k u, τ k ≠ τ k₀ → eps (u, τ k) = 0) ∧
      ∀ᶠ z in 𝓝ˢ C, nodeField w α σ e (fun k u => eps (u, τ k)) z = g z := by
  obtain ⟨E, hE, h0, h⟩ := exists_node_realisation w α σ hw e τ k₀ hα hlevel hC
    (hg.add (contDiff_const (c := ∑ k, w k • e k)))
  exact ⟨E, hE, h0, h.mono fun z hz => by
    simp only [nodeField, smul_sub, Finset.sum_sub_distrib]; rw [hz]; simp⟩

end Lenticulum
