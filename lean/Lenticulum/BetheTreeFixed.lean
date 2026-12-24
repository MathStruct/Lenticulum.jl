import Lenticulum.BetheExistence

/-!
# On a tree belief propagation computes the exact marginals

Vault note: `Bethe Free Energy`, "Why it is exact on a tree". The setting is that of `BetheStationary.lean`, with
potentials `> 0` and a factor graph without cycles, connected or not.

* `beliefs_eq_marginals`: the beliefs of every fixed point of belief propagation with positive messages are the
  exact marginals of the normalised law.
* `betheFreeEnergy_of_isFixedPoint`: so its Bethe free energy is `-log Z`.
* `isStationary_marginals`, `stationary_unique`: the exact marginals are a stationary point of the Bethe free
  energy, and there is no other positive one.

* `floodSweep_eq_marginals`: flooding from positive messages gives them after at most `2 E` sweeps, with `E` the
  number of edges. The sweeps here are not normalised; a constant factor on a message changes no belief.

`stationary_unique` compares two stationary points by the symmetric divergences `J` of their beliefs. The two
equations give `∑ f, J_f + ∑ v, (1 - d_v) J_v = 0`, a marginal has a smaller `J` than its table, and on a forest
the left side is then at least each single `J` (`le_countingSum`). `isStationary_marginals` takes one leaf edge
at a time out of the junction-tree identity (`pairing_eq_zero`).
-/

namespace Lenticulum

open Finset Function

variable {F V : Type*} [Fintype F] [Fintype V] [DecidableEq F] [DecidableEq V]
  {X : V → Type*} [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)]
  {s : F → Finset V} {ψ : ∀ f, (∀ v : s f, X v) → ℝ} {bF cF : ∀ f, (∀ v : s f, X v) → ℝ}
  {bV cV : ∀ v, X v → ℝ}

/-! ### Counting numbers on a forest -/

/-- On a forest, numbers at the factors that dominate those at their variables, summed with the counting
numbers, are at least each single one. -/
theorem le_countingSum {s : F → Finset V} (hs : (factorGraph s).IsAcyclic) {J : F → ℝ} {j : V → ℝ}
    (hJ : ∀ f, 0 ≤ J f) (hj : ∀ v, 0 ≤ j v) (h : ∀ f, ∀ v ∈ s f, j v ≤ J f) :
    (∀ f, J f ≤ ∑ f, J f + ∑ v, (1 - (factorDegree s v : ℝ)) * j v) ∧
      ∀ v, j v ≤ ∑ f, J f + ∑ v, (1 - (factorDegree s v : ℝ)) * j v := by
  induction hn : ∑ f, #(s f) using Nat.strong_induction_on generalizing s J j with
  | _ n ih =>
  subst hn
  by_cases h₀ : ∃ f, (s f).Nonempty
  swap
  · have hs0 : ∀ f, s f = ∅ := by simpa [not_nonempty_iff_eq_empty] using h₀
    have hd : ∀ v, factorDegree s v = 0 := by simp [factorDegree, hs0]
    simp only [hd, Nat.cast_zero, sub_zero, one_mul]
    have h1 := sum_nonneg fun f (_ : f ∈ univ) => hJ f
    have h2 := sum_nonneg fun v (_ : v ∈ univ) => hj v
    exact ⟨fun f => by linarith [single_le_sum (fun f _ => hJ f) (mem_univ f)],
      fun v => by linarith [single_le_sum (fun v _ => hj v) (mem_univ v)]⟩
  obtain ⟨f₀, h₀⟩ := h₀
  obtain ⟨f, u, hu, hleaf⟩ := exists_leaf_edge hs h₀
  have hac := isAcyclic_eraseEdge hs f u
  have hlt := card_eraseEdge_lt hu
  have hdeg : ∀ v, v ≠ u → factorDegree s v = factorDegree (eraseEdge s f u) v := fun v hv => by
    rw [factorDegree_eraseEdge hu, ite_eq_right hv, add_zero]
  have hdegu : (factorDegree s u : ℝ) = factorDegree (eraseEdge s f u) u + 1 := by
    rw [factorDegree_eraseEdge hu, ite_eq_left rfl]; push_cast; ring
  rcases hleaf with hleaf | hleaf
  · -- the leaf is the variable `u`: its counting number is 0
    have hu0 : factorDegree (eraseEdge s f u) u = 0 := by
      rw [factorDegree, card_eq_zero, filter_eq_empty_iff]
      intro g _ hg
      by_cases hgf : g = f
      · subst hgf; simp [eraseEdge] at hg
      · exact hleaf g hgf (eraseEdge_subset s f u g hg)
    have h1 := ih _ hlt hac (J := J) (j := update j u 0) hJ
      (fun v => by by_cases hv : v = u <;> simp [hv, hj])
      (fun g v hv => by
        by_cases hvu : v = u
        · subst hvu; simpa using hJ g
        · rw [update_of_ne hvu]; exact h g v (eraseEdge_subset s f u g hv)) rfl
    have h2 : ∑ v, (1 - (factorDegree (eraseEdge s f u) v : ℝ)) * update j u 0 v =
        ∑ v, (1 - (factorDegree s v : ℝ)) * j v := by
      refine sum_congr rfl fun v _ => ?_
      by_cases hv : v = u
      · subst hv; rw [hdegu, hu0]; simp
      · rw [update_of_ne hv, hdeg v hv]
    rw [h2] at h1
    refine ⟨h1.1, fun v => ?_⟩
    by_cases hv : v = u
    · subst hv; exact (h f v hu).trans (h1.1 f)
    · simpa [update_of_ne hv] using h1.2 v
  · -- the leaf is the factor `f`, with the scope `{u}`
    have hju := h f u hu
    have h1 := ih _ hlt hac (J := update J f 0) (j := j)
      (fun g => by by_cases hg : g = f <;> simp [hg, hJ]) hj
      (fun g v hv => by
        by_cases hg : g = f
        · subst hg; simp [eraseEdge, hleaf] at hv
        · rw [update_of_ne hg]; exact h g v (eraseEdge_subset s f u g hv)) rfl
    have h2 : ∑ v, (1 - (factorDegree (eraseEdge s f u) v : ℝ)) * j v =
        ∑ v, (1 - (factorDegree s v : ℝ)) * j v + j u := by
      rw [← add_sum_erase _ _ (mem_univ u), ← add_sum_erase _ _ (mem_univ u), hdegu,
        sum_congr rfl fun v hv => by rw [← hdeg v (ne_of_mem_erase hv)]]
      ring
    have h3 : ∑ g, update J f 0 g = ∑ g, J g - J f := by
      rw [sum_update_of_mem (mem_univ f), ← add_sum_erase _ J (mem_univ f), sdiff_singleton_eq_erase]
      ring
    rw [h2, h3] at h1
    refine ⟨fun g => ?_, fun v => by linarith [h1.2 v]⟩
    by_cases hg : g = f
    · subst hg; linarith [h1.2 u]
    · have := h1.1 g
      rw [update_of_ne hg] at this
      linarith

/-! ### The symmetric divergence -/

/-- The symmetric divergence of two tables, `KL(b ‖ c) + KL(c ‖ b)`. -/
noncomputable def symmDivergence {α : Type*} [Fintype α] (b c : α → ℝ) : ℝ :=
  ∑ a, (b a - c a) * (Real.log (b a) - Real.log (c a))

theorem sub_mul_log_nonneg {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :
    0 ≤ (x - y) * (Real.log x - Real.log y) := by
  rcases le_total x y with h | h
  · exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr h) (sub_nonpos.mpr (Real.log_le_log hx h))
  · exact mul_nonneg (sub_nonneg.mpr h) (sub_nonneg.mpr (Real.log_le_log hy h))

theorem symmDivergence_nonneg {α : Type*} [Fintype α] {b c : α → ℝ} (hb : ∀ a, 0 < b a) (hc : ∀ a, 0 < c a) :
    0 ≤ symmDivergence b c := sum_nonneg fun a _ => sub_mul_log_nonneg (hb a) (hc a)

theorem eq_of_symmDivergence_eq_zero {α : Type*} [Fintype α] {b c : α → ℝ} (hb : ∀ a, 0 < b a)
    (hc : ∀ a, 0 < c a) (h : symmDivergence b c = 0) : b = c := by
  funext a
  have h1 := (sum_eq_zero_iff_of_nonneg fun a _ => sub_mul_log_nonneg (hb a) (hc a)).mp h a (mem_univ a)
  rcases mul_eq_zero.mp h1 with h1 | h1
  · exact sub_eq_zero.mp h1
  · exact Real.log_injOn_pos (hb a) (hc a) (sub_eq_zero.mp h1)

/-- The log-sum inequality. -/
theorem sum_mul_log_le {α : Type*} {S : Finset α} (hS : S.Nonempty) {b c : α → ℝ} (hb : ∀ a, 0 < b a)
    (hc : ∀ a, 0 < c a) :
    (∑ a ∈ S, b a) * (Real.log (∑ a ∈ S, b a) - Real.log (∑ a ∈ S, c a)) ≤
      ∑ a ∈ S, b a * (Real.log (b a) - Real.log (c a)) := by
  set B := ∑ a ∈ S, b a with hB
  set C := ∑ a ∈ S, c a with hC
  have hB0 : 0 < B := sum_pos (fun a _ => hb a) hS
  have hC0 : 0 < C := sum_pos (fun a _ => hc a) hS
  have h1 : ∀ a ∈ S, b a * (Real.log B - Real.log C) + b a - c a * (B / C) ≤
      b a * (Real.log (b a) - Real.log (c a)) := by
    intro a _
    have h2 := Real.one_sub_inv_le_log_of_pos (x := b a * C / (c a * B))
      (div_pos (mul_pos (hb a) hC0) (mul_pos (hc a) hB0))
    rw [Real.log_div (mul_pos (hb a) hC0).ne' (mul_pos (hc a) hB0).ne', Real.log_mul (hb a).ne' hC0.ne',
      Real.log_mul (hc a).ne' hB0.ne', inv_div] at h2
    have h3 := mul_le_mul_of_nonneg_left h2 (hb a).le
    have h4 : b a * (c a * B / (b a * C)) = c a * (B / C) := by
      have := (hb a).ne'
      field_simp
    rw [mul_sub, h4] at h3
    linarith
  have h2 := sum_le_sum h1
  rw [sum_sub_distrib, sum_add_distrib, ← sum_mul, ← sum_mul, ← hB, ← hC, mul_div_cancel₀ _ hC0.ne'] at h2
  linarith

omit [Fintype V] in
/-- Marginals are closer than their tables. -/
theorem symmDivergence_tableMarginal_le {A : Finset V} {b c : (∀ v : A, X v) → ℝ} (hb : ∀ a, 0 < b a)
    (hc : ∀ a, 0 < c a) (v : A) :
    symmDivergence (tableMarginal b v) (tableMarginal c v) ≤ symmDivergence b c := by
  have h0 : ∀ g : (∀ v : A, X v) → ℝ, ∀ t, tableMarginal g v t = ∑ a with a v = t, g a := fun g t => by
    rw [tableMarginal, sum_filter]
  have h1 : symmDivergence b c = ∑ t, ∑ a with a v = t, (b a - c a) * (Real.log (b a) - Real.log (c a)) :=
    (sum_fiberwise _ _ _).symm
  rw [h1, symmDivergence]
  refine sum_le_sum fun t _ => ?_
  rw [h0, h0]
  rcases (univ.filter fun a : ∀ v : A, X v => a v = t).eq_empty_or_nonempty with hS | hS
  · simp [hS]
  · have h2 := sum_mul_log_le hS hb hc
    have h3 := sum_mul_log_le hS hc hb
    have h4 : ∑ a with a v = t, (b a - c a) * (Real.log (b a) - Real.log (c a)) =
        ∑ a with a v = t, b a * (Real.log (b a) - Real.log (c a)) +
          ∑ a with a v = t, c a * (Real.log (c a) - Real.log (b a)) := by
      rw [← sum_add_distrib]
      exact sum_congr rfl fun a _ => by ring
    rw [h4]
    linarith

/-! ### One stationary point only -/

/-- **On a forest the Bethe free energy has at most one positive stationary point.** -/
theorem stationary_unique (hs : (factorGraph s).IsAcyclic) (hψ : ∀ f a, 0 < ψ f a)
    (hF : ∀ f a, 0 < bF f a) (hV : ∀ v t, 0 < bV v t) (hb : LocallyConsistent s bF bV)
    (hst : IsStationary s ψ bF bV) (hF' : ∀ f a, 0 < cF f a) (hV' : ∀ v t, 0 < cV v t)
    (hc : LocallyConsistent s cF cV) (hst' : IsStationary s ψ cF cV) : bF = cF ∧ bV = cV := by
  have hd : IsTangent s ψ (bF - cF) (bV - cV) := by
    refine ⟨fun f a h0 => absurd h0 (hψ f a).ne', fun f => ?_, fun v => ?_, fun f v t => ?_⟩
    · simp [hb.sum_factor, hc.sum_factor]
    · simp [hb.sum_var, hc.sum_var]
    · change tableMarginal (bF f - cF f) v t = bV v t - cV v t
      rw [← hb.marginal f v t, ← hc.marginal f v t]
      simp only [tableMarginal, ← sum_sub_distrib, Pi.sub_apply]
      exact sum_congr rfl fun a _ => by split_ifs <;> simp
  have h1 := (isStationary_iff_slope ((sameSupport_iff_of_pos hψ).mpr hF) hV).mp hst _ _ hd
  have h2 := (isStationary_iff_slope ((sameSupport_iff_of_pos hψ).mpr hF') hV').mp hst' _ _ hd
  have h3 : ∑ f, symmDivergence (bF f) (cF f) +
      ∑ v, (1 - (factorDegree s v : ℝ)) * symmDivergence (bV v) (cV v) = 0 := by
    rw [← sub_self (0 : ℝ)]
    nth_rw 1 [← h1]
    rw [← h2, betheSlope, betheSlope, add_sub_add_comm]
    simp only [symmDivergence, mul_sum, ← sum_sub_distrib]
    congr 1
    · exact sum_congr rfl fun f _ => sum_congr rfl fun a _ => by simp only [Pi.sub_apply]; ring
    · exact sum_congr rfl fun v _ => sum_congr rfl fun t _ => by simp only [Pi.sub_apply]; ring
  have hle : ∀ f, ∀ v ∈ s f, symmDivergence (bV v) (cV v) ≤ symmDivergence (bF f) (cF f) := by
    intro f v hv
    have := symmDivergence_tableMarginal_le (hF f) (hF' f) ⟨v, hv⟩
    rwa [show tableMarginal (bF f) ⟨v, hv⟩ = bV v from funext (hb.marginal f ⟨v, hv⟩),
      show tableMarginal (cF f) ⟨v, hv⟩ = cV v from funext (hc.marginal f ⟨v, hv⟩)] at this
  have h4 := le_countingSum hs (fun f => symmDivergence_nonneg (hF f) (hF' f))
    (fun v => symmDivergence_nonneg (hV v) (hV' v)) hle
  rw [h3] at h4
  exact ⟨funext fun f => eq_of_symmDivergence_eq_zero (hF f) (hF' f)
      ((h4.1 f).antisymm (symmDivergence_nonneg (hF f) (hF' f))),
    funext fun v => eq_of_symmDivergence_eq_zero (hV v) (hV' v)
      ((h4.2 v).antisymm (symmDivergence_nonneg (hV v) (hV' v)))⟩

/-! ### The exact marginals are stationary -/

omit [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)] in
theorem sum_vars_update (h : ∀ v, X v → ℝ) (x : ∀ v, X v) (u : V) (t : X u) :
    ∑ v, h v (update x u t v) = h u t + ∑ v ∈ univ.erase u, h v (x v) := by
  rw [← add_sum_erase _ _ (mem_univ u), update_self]
  congr 1
  exact sum_congr rfl fun v hv => by rw [update_of_ne (ne_of_mem_erase hv)]

/-- On a forest, if tables `g` at the factors and `h` at the variables add up to a constant function of the
assignment, they pair to 0 with every tangent direction. `A f` is the part of the scope on which `g f` still
depends. -/
theorem pairing_eq_zero [∀ v, Nonempty (X v)] {dF : ∀ f, (∀ v : s f, X v) → ℝ} {dV : ∀ v, X v → ℝ}
    (hd : IsTangent s ψ dF dV) (A : F → Finset V) (hA : ∀ f, A f ⊆ s f) (hac : (factorGraph A).IsAcyclic)
    (g : ∀ f, (∀ v : s f, X v) → ℝ) (h : ∀ v, X v → ℝ) (c : ℝ)
    (hg : ∀ f a b, (∀ v : s f, (v : V) ∈ A f → a v = b v) → g f a = g f b)
    (hc : ∀ x : ∀ v, X v, ∑ f, g f ((s f).restrict x) + ∑ v, h v (x v) = c) :
    ∑ f, ∑ a, dF f a * g f a + ∑ v, ∑ t, dV v t * h v t = 0 := by
  induction hn : ∑ f, #(A f) using Nat.strong_induction_on generalizing A g h with
  | _ n ih =>
  subst hn
  let x₀ : ∀ v, X v := fun v => Classical.arbitrary _
  by_cases h₀ : ∃ f, (A f).Nonempty
  swap
  · have hs0 : ∀ f, A f = ∅ := by simpa [not_nonempty_iff_eq_empty] using h₀
    have h1 : ∀ f a, g f a = g f ((s f).restrict x₀) := fun f a => hg f _ _ (by simp [hs0])
    have h2 : ∀ v t, h v t = h v (x₀ v) := by
      intro v t
      have e1 := hc x₀
      have e2 := hc (update x₀ v t)
      have e3 : ∑ f, g f ((s f).restrict (update x₀ v t)) = ∑ f, g f ((s f).restrict x₀) :=
        sum_congr rfl fun f _ => h1 f _
      rw [e3, sum_vars_update] at e2
      rw [← add_sum_erase _ (fun v => h v (x₀ v)) (mem_univ v)] at e1
      linarith
    have e1 : ∀ f, ∑ a, dF f a * g f a = 0 := fun f => by
      rw [sum_congr rfl fun a _ => by rw [h1 f a], ← sum_mul, hd.sum_factor, zero_mul]
    have e2 : ∀ v, ∑ t, dV v t * h v t = 0 := fun v => by
      rw [sum_congr rfl fun t _ => by rw [h2 v t], ← sum_mul, hd.sum_var, zero_mul]
    simp [e1, e2]
  obtain ⟨f₀, h₀⟩ := h₀
  obtain ⟨f, u, hu, hleaf⟩ := exists_leaf_edge hac h₀
  have hus : u ∈ s f := hA f hu
  have hsub := eraseEdge_subset A f u
  rcases hleaf with hleaf | hleaf
  · -- the leaf is the variable `u`: hold it at a value in the table of `f`
    set g' : ∀ f, (∀ v : s f, X v) → ℝ := update g f fun a => g f (update a ⟨u, hus⟩ (x₀ u)) with hg'
    set h' : ∀ v, X v → ℝ := update h u fun _ => h u (x₀ u) with hh'
    -- the other terms do not see `u`
    have key : ∀ x : ∀ v, X v, g f ((s f).restrict x) + h u (x u) =
        g f (update ((s f).restrict x) ⟨u, hus⟩ (x₀ u)) + h u (x₀ u) := by
      intro x
      have e1 := hc x
      have e2 := hc (update x u (x₀ u))
      have e3 : (s f).restrict (update x u (x₀ u)) = update ((s f).restrict x) ⟨u, hus⟩ (x₀ u) := by
        funext w
        by_cases hw : w = ⟨u, hus⟩
        · subst hw; simp
        · have : (w : V) ≠ u := fun e => hw (Subtype.ext e)
          simp [update_of_ne hw, update_of_ne this]
      have e4 : ∀ k ∈ univ.erase f, g k ((s k).restrict (update x u (x₀ u))) = g k ((s k).restrict x) :=
        fun k hk => hg k _ _ fun v hv => by
          have : (v : V) ≠ u := fun e => hleaf k (ne_of_mem_erase hk) (e ▸ hv)
          simp [update_of_ne this]
      rw [← add_sum_erase _ _ (mem_univ f), ← add_sum_erase _ (fun v => h v (x v)) (mem_univ u)] at e1
      rw [← add_sum_erase _ _ (mem_univ f), sum_congr rfl e4, e3, sum_vars_update] at e2
      linarith
    have hext : ∀ a : ∀ v : s f, X v, ∃ x : ∀ v, X v, (s f).restrict x = a := fun a =>
      ⟨fun v => if hv : v ∈ s f then a ⟨v, hv⟩ else x₀ v, by funext v; simp⟩
    have key' : ∀ a, g f a = g f (update a ⟨u, hus⟩ (x₀ u)) + h u (x₀ u) - h u (a ⟨u, hus⟩) := by
      intro a
      obtain ⟨x, rfl⟩ := hext a
      have := key x
      simp only [restrict] at this ⊢
      linarith
    have h1 := ih _ (card_eraseEdge_lt hu) (eraseEdge A f u) (fun k => (hsub k).trans (hA k))
      (isAcyclic_eraseEdge hac f u) g' h' ?_ ?_ rfl
    · rw [← h1, ← add_sum_erase _ _ (mem_univ f), ← add_sum_erase _ _ (mem_univ f),
        ← add_sum_erase _ _ (mem_univ u), ← add_sum_erase _ _ (mem_univ u)]
      have e1 : ∑ k ∈ univ.erase f, ∑ a, dF k a * g' k a = ∑ k ∈ univ.erase f, ∑ a, dF k a * g k a :=
        sum_congr rfl fun k hk => by rw [hg', update_of_ne (ne_of_mem_erase hk)]
      have e2 : ∑ v ∈ univ.erase u, ∑ t, dV v t * h' v t = ∑ v ∈ univ.erase u, ∑ t, dV v t * h v t :=
        sum_congr rfl fun v hv => by rw [hh', update_of_ne (ne_of_mem_erase hv)]
      have e3 : ∑ a, dF f a * g f a = ∑ a, dF f a * g' f a - ∑ t, dV u t * h u t := by
        have m1 := sum_mul_apply (dF f) ⟨u, hus⟩ (h u)
        simp only [hd.marginal f ⟨u, hus⟩] at m1
        rw [← m1, hg', update_self, ← sum_sub_distrib]
        have m2 : ∑ a, dF f a * h u (x₀ u) = 0 := by rw [← sum_mul, hd.sum_factor, zero_mul]
        rw [← add_zero (∑ a, (_ - _)), ← m2, ← sum_add_distrib]
        exact sum_congr rfl fun a _ => by rw [key' a]; ring
      have e4 : ∑ t, dV u t * h' u t = 0 := by
        rw [hh', update_self, ← sum_mul, hd.sum_var, zero_mul]
      rw [e1, e2, e3, e4]
      ring
    · intro k a b hab
      by_cases hk : k = f
      · subst hk
        rw [hg', update_self]
        refine hg k _ _ fun v hv => ?_
        by_cases hvu : v = ⟨u, hus⟩
        · subst hvu; simp
        · rw [update_of_ne hvu, update_of_ne hvu]
          exact hab v (by simpa [eraseEdge, hv] using fun e => hvu (Subtype.ext e))
      · rw [hg', update_of_ne hk]
        exact hg k _ _ fun v hv => hab v (by simpa [eraseEdge, hk] using hv)
    · intro x
      rw [← hc x, ← add_sum_erase _ _ (mem_univ f), ← add_sum_erase _ _ (mem_univ f),
        ← add_sum_erase _ _ (mem_univ u), ← add_sum_erase _ (fun v => h v (x v)) (mem_univ u)]
      have e1 : ∑ k ∈ univ.erase f, g' k ((s k).restrict x) = ∑ k ∈ univ.erase f, g k ((s k).restrict x) :=
        sum_congr rfl fun k hk => by rw [hg', update_of_ne (ne_of_mem_erase hk)]
      have e2 : ∑ v ∈ univ.erase u, h' v (x v) = ∑ v ∈ univ.erase u, h v (x v) :=
        sum_congr rfl fun v hv => by rw [hh', update_of_ne (ne_of_mem_erase hv)]
      have := key x
      rw [e1, e2, hg', hh', update_self, update_self]
      linarith
  · -- the leaf is the factor `f`: its table is a function of `u` alone
    set φ : X u → ℝ := fun t => g f (update ((s f).restrict x₀) ⟨u, hus⟩ t) with hφ
    have hgf : ∀ a, g f a = φ (a ⟨u, hus⟩) := fun a => hg f _ _ fun v hv => by
      have : v = ⟨u, hus⟩ := Subtype.ext (by simpa [hleaf] using hv)
      subst this; simp
    set g' : ∀ f, (∀ v : s f, X v) → ℝ := update g f fun _ => 0 with hg'
    set h' : ∀ v, X v → ℝ := update h u fun t => h u t + φ t with hh'
    have h1 := ih _ (card_eraseEdge_lt hu) (eraseEdge A f u) (fun k => (hsub k).trans (hA k))
      (isAcyclic_eraseEdge hac f u) g' h' ?_ ?_ rfl
    · rw [← h1, ← add_sum_erase _ _ (mem_univ f), ← add_sum_erase _ _ (mem_univ f),
        ← add_sum_erase _ _ (mem_univ u), ← add_sum_erase _ _ (mem_univ u)]
      have e1 : ∑ k ∈ univ.erase f, ∑ a, dF k a * g' k a = ∑ k ∈ univ.erase f, ∑ a, dF k a * g k a :=
        sum_congr rfl fun k hk => by rw [hg', update_of_ne (ne_of_mem_erase hk)]
      have e2 : ∑ v ∈ univ.erase u, ∑ t, dV v t * h' v t = ∑ v ∈ univ.erase u, ∑ t, dV v t * h v t :=
        sum_congr rfl fun v hv => by rw [hh', update_of_ne (ne_of_mem_erase hv)]
      have e3 : ∑ a, dF f a * g f a = ∑ t, dV u t * φ t := by
        have m1 := sum_mul_apply (dF f) ⟨u, hus⟩ φ
        simp only [hd.marginal f ⟨u, hus⟩] at m1
        rw [← m1]
        exact sum_congr rfl fun a _ => by rw [hgf]
      rw [e1, e2, e3, hg', hh', update_self, update_self]
      simp only [mul_add, sum_add_distrib, mul_zero, sum_const_zero]
      ring
    · intro k a b hab
      by_cases hk : k = f
      · subst hk; simp [hg']
      · rw [hg', update_of_ne hk]
        exact hg k _ _ fun v hv => hab v (by simpa [eraseEdge, hk] using hv)
    · intro x
      rw [← hc x, ← add_sum_erase _ _ (mem_univ f), ← add_sum_erase _ _ (mem_univ f),
        ← add_sum_erase _ _ (mem_univ u), ← add_sum_erase _ (fun v => h v (x v)) (mem_univ u)]
      have e1 : ∑ k ∈ univ.erase f, g' k ((s k).restrict x) = ∑ k ∈ univ.erase f, g k ((s k).restrict x) :=
        sum_congr rfl fun k hk => by rw [hg', update_of_ne (ne_of_mem_erase hk)]
      have e2 : ∑ v ∈ univ.erase u, h' v (x v) = ∑ v ∈ univ.erase u, h v (x v) :=
        sum_congr rfl fun v hv => by rw [hh', update_of_ne (ne_of_mem_erase hv)]
      rw [e1, e2, hg', hh', update_self, update_self, hgf]
      simp only [restrict]
      ring

section Marginals

variable [∀ v, Nonempty (X v)]

omit [DecidableEq F] [Fintype V] [DecidableEq V] [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)]
  [∀ v, Nonempty (X v)] in
theorem weight_pos (hψ : ∀ f a, 0 < ψ f a) (x : ∀ v, X v) : 0 < weight s ψ x := prod_pos fun f _ => hψ f _

omit [DecidableEq F] [∀ v, DecidableEq (X v)] in
theorem partitionFunction_pos (hψ : ∀ f a, 0 < ψ f a) : 0 < partitionFunction s ψ :=
  sum_pos (fun x _ => weight_pos hψ x) univ_nonempty

omit [DecidableEq F] in
theorem belief_gibbs_pos (hψ : ∀ f a, 0 < ψ f a) (f : F) (a : ∀ v : s f, X v) :
    0 < belief (s f) (gibbs s ψ) a := by
  have h0 : ∀ x, 0 < gibbs s ψ x := fun x => div_pos (weight_pos hψ x) (partitionFunction_pos hψ)
  let x : ∀ v, X v := fun v => if hv : v ∈ s f then a ⟨v, hv⟩ else Classical.arbitrary _
  refine sum_pos' (fun y _ => ?_) ⟨x, mem_univ x, ?_⟩
  · split_ifs
    · exact (h0 y).le
    · exact le_rfl
  · rw [ite_eq_left (by funext v; simp [x])]
    exact h0 x

omit [DecidableEq F] in
theorem varBelief_gibbs_pos (hψ : ∀ f a, 0 < ψ f a) (v : V) (t : X v) : 0 < varBelief (gibbs s ψ) v t := by
  have h0 : ∀ x, 0 < gibbs s ψ x := fun x => div_pos (weight_pos hψ x) (partitionFunction_pos hψ)
  refine sum_pos' (fun y _ => ?_) ⟨update (fun _ => Classical.arbitrary _) v t, mem_univ _, ?_⟩
  · split_ifs
    · exact (h0 y).le
    · exact le_rfl
  · rw [ite_eq_left (by simp)]
    exact h0 _

omit [DecidableEq F] in
/-- The exact marginals are locally consistent, on any graph. -/
theorem locallyConsistent_marginals (hψ : ∀ f a, 0 < ψ f a) :
    LocallyConsistent s (fun f => belief (s f) (gibbs s ψ)) (varBelief (gibbs s ψ)) := by
  have h1 := sum_gibbs (partitionFunction_pos (s := s) hψ).ne'
  refine ⟨fun f => ?_, fun v => by rw [sum_varBelief, h1], fun f v t => ?_⟩
  · simpa [h1] using sum_belief_mul (s f) (gibbs s ψ) fun _ => 1
  · have h2 := sum_belief_mul (s f) (gibbs s ψ) fun a => if a v = t then 1 else 0
    simp only [mul_ite, mul_one, mul_zero] at h2
    exact h2

/-- **On a forest the exact marginals are a stationary point of the Bethe free energy.** -/
theorem isStationary_marginals (hs : (factorGraph s).IsAcyclic) (hψ : ∀ f a, 0 < ψ f a) :
    IsStationary s ψ (fun f => belief (s f) (gibbs s ψ)) (varBelief (gibbs s ψ)) := by
  have hF := belief_gibbs_pos (s := s) hψ
  have hV := varBelief_gibbs_pos (s := s) hψ
  refine (isStationary_iff_slope ((sameSupport_iff_of_pos hψ).mpr hF) hV).mpr fun dF dV hd => ?_
  rw [betheSlope]
  refine pairing_eq_zero hd s (fun f => subset_rfl) hs _ _
    (∑ _f : F, (1 : ℝ) + ∑ v, (1 - (factorDegree s v : ℝ)) - Real.log (partitionFunction s ψ))
    (fun f a b hab => by rw [funext fun v => hab v v.2]) fun x => ?_
  have h1 := congrArg Real.log (junction_tree hs (fun f a => (hψ f a).le) (partitionFunction_pos hψ).ne' x)
  rw [gibbs, Real.log_div (weight_pos hψ x).ne' (partitionFunction_pos hψ).ne', weight,
    Real.log_prod fun f _ => (hψ f _).ne',
    Real.log_mul (prod_pos fun f _ => hF f _).ne' (prod_pos fun v _ => zpow_pos (hV v _) _).ne',
    Real.log_prod fun f _ => (hF f _).ne', Real.log_prod fun v _ => (zpow_pos (hV v _) _).ne'] at h1
  simp only [Real.log_zpow] at h1
  push_cast at h1
  simp only [mul_add, mul_one, sum_add_distrib, sum_sub_distrib] at h1 ⊢
  linarith

/-- **On a tree belief propagation is exact.** On a factor graph without cycles, with positive potentials, the
beliefs of every fixed point with positive messages are the marginals of the normalised law. -/
theorem beliefs_eq_marginals (hs : (factorGraph s).IsAcyclic) (hψ : ∀ f a, 0 < ψ f a)
    {toVar toFac : F → ∀ v, X v → ℝ} (h : IsFixedPoint s ψ toVar toFac) :
    (∀ f, factorBeliefOf s ψ toFac f = belief (s f) (gibbs s ψ)) ∧
      ∀ v, varBeliefOf s toVar v = varBelief (gibbs s ψ) v := by
  obtain ⟨h1, h2, h3, h4⟩ := (isStationary_iff_exists_isFixedPoint hψ).mpr ⟨toVar, toFac, h, rfl, rfl⟩
  have := stationary_unique hs hψ h1 h2 h3 h4 (belief_gibbs_pos hψ) (varBelief_gibbs_pos hψ)
    (locallyConsistent_marginals hψ) (isStationary_marginals hs hψ)
  exact ⟨congrFun this.1, congrFun this.2⟩

/-- On a tree the Bethe free energy of a fixed point is `-log Z`. -/
theorem betheFreeEnergy_of_isFixedPoint (hs : (factorGraph s).IsAcyclic) (hψ : ∀ f a, 0 < ψ f a)
    {toVar toFac : F → ∀ v, X v → ℝ} (h : IsFixedPoint s ψ toVar toFac) :
    betheFreeEnergy s ψ (factorBeliefOf s ψ toFac) (varBeliefOf s toVar) =
      -Real.log (partitionFunction s ψ) := by
  rw [funext (beliefs_eq_marginals hs hψ h).1, funext (beliefs_eq_marginals hs hψ h).2]
  exact betheFreeEnergy_eq_neg_log hs (fun f a => (hψ f a).le) (partitionFunction_pos hψ).ne'

end Marginals

/-! ### Flooding reaches the fixed point -/

/-- One flooding sweep without normalisation: all messages are renewed at once from the previous ones. The
first component holds the messages to the variables, the second those to the factors. -/
noncomputable def floodSweep (s : F → Finset V) (ψ : ∀ f, (∀ v : s f, X v) → ℝ)
    (m : (F → ∀ v, X v → ℝ) × (F → ∀ v, X v → ℝ)) : (F → ∀ v, X v → ℝ) × (F → ∀ v, X v → ℝ) :=
  (fun f v t => if h : v ∈ s f then
      ∑ a : ∀ w : s f, X w, if a ⟨v, h⟩ = t then ψ f a * ∏ w : s f with w ≠ ⟨v, h⟩, m.2 f w (a w) else 0 else 1,
    fun f v t => ∏ g with v ∈ s g ∧ g ≠ f, m.1 g v t)

/-- On a forest the messages can be ranked so that each depends on lower ones only: `ρ f v` is the rank of
the message from `f` to `v` and `σ f v` that of the message back. -/
theorem exists_message_rank {s : F → Finset V} (hs : (factorGraph s).IsAcyclic) :
    ∃ ρ σ : F → V → ℕ, (∀ f, ∀ v ∈ s f, ρ f v < 2 * ∑ g, #(s g) ∧ σ f v < 2 * ∑ g, #(s g)) ∧
      (∀ f, ∀ v ∈ s f, ∀ w ∈ s f, w ≠ v → σ f w < ρ f v) ∧
      ∀ f, ∀ v ∈ s f, ∀ g, v ∈ s g → g ≠ f → ρ g v < σ f v := by
  induction hn : ∑ f, #(s f) using Nat.strong_induction_on generalizing s with
  | _ n ih =>
  subst hn
  by_cases h₀ : ∃ f, (s f).Nonempty
  swap
  · have hs0 : ∀ f, s f = ∅ := by simpa [not_nonempty_iff_eq_empty] using h₀
    exact ⟨0, 0, by simp [hs0], by simp [hs0], by simp [hs0]⟩
  obtain ⟨f₀, h₀⟩ := h₀
  obtain ⟨f, u, hu, hleaf⟩ := exists_leaf_edge hs h₀
  have hlt := card_eraseEdge_lt hu
  obtain ⟨ρ, σ, h1, h2, h3⟩ := ih _ hlt (isAcyclic_eraseEdge hs f u) rfl
  set E := ∑ g, #(s g)
  set E' := ∑ g, #(eraseEdge s f u g)
  have hmem : ∀ g v, v ∈ s g → ¬(g = f ∧ v = u) → v ∈ eraseEdge s f u g := by
    intro g v hv hne
    by_cases hg : g = f
    · subst hg; simpa [eraseEdge, hv] using fun e => hne ⟨rfl, e⟩
    · simpa [eraseEdge, hg] using hv
  rcases hleaf with hleaf | hleaf
  · -- the message from the leaf variable comes first, the one to it last
    refine ⟨fun g v => if g = f ∧ v = u then 2 * E' + 1 else ρ g v + 1,
      fun g v => if g = f ∧ v = u then 0 else σ g v + 1, fun g v hv => ?_, fun g v hv w hw hwv => ?_,
      fun g v hv k hk hkg => ?_⟩
    · dsimp only
      by_cases h : g = f ∧ v = u
      · simp only [h, and_self, ite_true]; omega
      · have := h1 g v (hmem g v hv h)
        simp only [h, ite_false]; omega
    · dsimp only
      by_cases h : g = f ∧ v = u
      · have hw' : ¬(g = f ∧ w = u) := fun e => hwv (e.2.trans h.2.symm)
        have := h1 g w (hmem g w hw hw')
        rw [ite_eq_right hw', ite_eq_left h]; omega
      · by_cases hw' : g = f ∧ w = u
        · rw [ite_eq_left hw', ite_eq_right h]; omega
        · have := h2 g v (hmem g v hv h) w (hmem g w hw hw') hwv
          rw [ite_eq_right hw', ite_eq_right h]; omega
    · dsimp only
      have h : ¬(g = f ∧ v = u) := fun e => hleaf k (e.1 ▸ hkg) (e.2 ▸ hk)
      have h' : ¬(k = f ∧ v = u) := fun e => hleaf g (fun e' => hkg (e.1.trans e'.symm)) (e.2 ▸ hv)
      have := h3 g v (hmem g v hv h) k (hmem k v hk h') hkg
      rw [ite_eq_right h', ite_eq_right h]; omega
  · -- the message from the leaf factor comes first, the one to it last
    have huf : ∀ v, v ∈ s f → v = u := fun v hv => by simpa [hleaf] using hv
    refine ⟨fun g v => if g = f ∧ v = u then 0 else ρ g v + 1,
      fun g v => if g = f ∧ v = u then 2 * E' + 1 else σ g v + 1, fun g v hv => ?_, fun g v hv w hw hwv => ?_,
      fun g v hv k hk hkg => ?_⟩
    · dsimp only
      by_cases h : g = f ∧ v = u
      · simp only [h, and_self, ite_true]; omega
      · have := h1 g v (hmem g v hv h)
        simp only [h, ite_false]; omega
    · dsimp only
      have hg : g ≠ f := by
        rintro rfl
        exact hwv ((huf w hw).trans (huf v hv).symm)
      have := h2 g v (hmem g v hv fun e => hg e.1) w (hmem g w hw fun e => hg e.1) hwv
      rw [ite_eq_right fun e => hg e.1, ite_eq_right fun e => hg e.1]; omega
    · dsimp only
      by_cases h : g = f ∧ v = u
      · have h' : ¬(k = f ∧ v = u) := fun e => hkg (e.1.trans h.1.symm)
        have := h1 k v (hmem k v hk h')
        rw [ite_eq_right h', ite_eq_left h]; omega
      · by_cases h' : k = f ∧ v = u
        · rw [ite_eq_left h', ite_eq_right h]; omega
        · have := h3 g v (hmem g v hv h) k (hmem k v hk h') hkg
          rw [ite_eq_right h', ite_eq_right h]; omega

omit [Fintype V] in
/-- After more sweeps than its rank a message no longer depends on the start. -/
theorem floodSweep_iterate_congr {ρ σ : F → V → ℕ} (h2 : ∀ f, ∀ v ∈ s f, ∀ w ∈ s f, w ≠ v → σ f w < ρ f v)
    (h3 : ∀ f, ∀ v ∈ s f, ∀ g, v ∈ s g → g ≠ f → ρ g v < σ f v)
    (m m' : (F → ∀ v, X v → ℝ) × (F → ∀ v, X v → ℝ)) (n : ℕ) (f : F) (v : V) (hv : v ∈ s f) :
    (ρ f v < n → ((floodSweep s ψ)^[n] m).1 f v = ((floodSweep s ψ)^[n] m').1 f v) ∧
      (σ f v < n → ((floodSweep s ψ)^[n] m).2 f v = ((floodSweep s ψ)^[n] m').2 f v) := by
  induction n generalizing f v with
  | zero => simp
  | succ n ih =>
    rw [iterate_succ_apply', iterate_succ_apply']
    refine ⟨fun h => funext fun t => ?_, fun h => funext fun t => ?_⟩
    · simp only [floodSweep, hv, dite_true]
      refine sum_congr rfl fun a _ => ?_
      congr 2
      refine prod_congr rfl fun w hw => ?_
      have hwv : (w : V) ≠ v := fun e => (mem_filter.mp hw).2 (Subtype.ext e)
      rw [(ih f w w.2).2 (by have := h2 f v hv w w.2 hwv; omega)]
    · simp only [floodSweep]
      refine prod_congr rfl fun g hg => ?_
      obtain ⟨hg1, hg2⟩ := (mem_filter.mp hg).2
      rw [(ih g v hg1).1 (by have := h3 f v hv g hg1 hg2; omega)]

omit [Fintype V] in
theorem floodSweep_pos (hψ : ∀ f a, 0 < ψ f a) [∀ v, Nonempty (X v)]
    {m : (F → ∀ v, X v → ℝ) × (F → ∀ v, X v → ℝ)}
    (h : ∀ f, ∀ v ∈ s f, ∀ t, 0 < m.1 f v t ∧ 0 < m.2 f v t) :
    ∀ f, ∀ v ∈ s f, ∀ t, 0 < (floodSweep s ψ m).1 f v t ∧ 0 < (floodSweep s ψ m).2 f v t := by
  intro f v hv t
  constructor
  · simp only [floodSweep, hv, dite_true]
    have h1 : ∀ a : ∀ w : s f, X w, 0 < ψ f a * ∏ w : s f with w ≠ ⟨v, hv⟩, m.2 f w (a w) := fun a =>
      mul_pos (hψ f a) (prod_pos fun (w : s f) _ => (h f w w.2 _).2)
    refine sum_pos' (fun a _ => ?_) ⟨update (fun _ => Classical.arbitrary _) ⟨v, hv⟩ t, mem_univ _, ?_⟩
    · split_ifs
      · exact (h1 a).le
      · exact le_rfl
    · rw [ite_eq_left (by simp)]
      exact h1 _
  · exact prod_pos fun g hg => (h g v (mem_filter.mp hg).2.1 t).1

/-- **On a forest flooding stops.** From positive messages, after twice as many sweeps as the graph has
edges, the messages are a fixed point. -/
theorem isFixedPoint_floodSweep (hs : (factorGraph s).IsAcyclic) (hψ : ∀ f a, 0 < ψ f a) [∀ v, Nonempty (X v)]
    {m : (F → ∀ v, X v → ℝ) × (F → ∀ v, X v → ℝ)}
    (h : ∀ f, ∀ v ∈ s f, ∀ t, 0 < m.1 f v t ∧ 0 < m.2 f v t) {n : ℕ} (hn : 2 * ∑ f, #(s f) ≤ n) :
    IsFixedPoint s ψ ((floodSweep s ψ)^[n] m).1 ((floodSweep s ψ)^[n] m).2 := by
  obtain ⟨ρ, σ, h1, h2, h3⟩ := exists_message_rank hs
  have hpos : ∀ n, ∀ f, ∀ v ∈ s f, ∀ t,
      0 < ((floodSweep s ψ)^[n] m).1 f v t ∧ 0 < ((floodSweep s ψ)^[n] m).2 f v t := by
    intro n
    induction n with
    | zero => exact h
    | succ n ih => rw [iterate_succ_apply']; exact floodSweep_pos hψ ih
  -- one sweep more changes nothing
  have hstop : ∀ f, ∀ v ∈ s f,
      ((floodSweep s ψ)^[n] m).1 f v = (floodSweep s ψ ((floodSweep s ψ)^[n] m)).1 f v ∧
        ((floodSweep s ψ)^[n] m).2 f v = (floodSweep s ψ ((floodSweep s ψ)^[n] m)).2 f v := by
    intro f v hv
    have h4 := floodSweep_iterate_congr (ψ := ψ) h2 h3 m (floodSweep s ψ m) n f v hv
    rw [← iterate_succ_apply, iterate_succ_apply'] at h4
    exact ⟨h4.1 ((h1 f v hv).1.trans_le hn), h4.2 ((h1 f v hv).2.trans_le hn)⟩
  refine ⟨fun f v hv t => (hpos n f v hv t).1, fun f v hv t => (hpos n f v hv t).2,
    fun f v hv => ⟨1, fun t => ?_⟩, fun f v => ⟨1, fun t => ?_⟩⟩
  · rw [one_mul]
    exact congrFun (hstop f v hv).2 t
  · rw [one_mul]
    refine (congrFun (hstop f v v.2).1 t).trans ?_
    simp only [floodSweep, v.2, dite_true]

/-- **Belief propagation on a tree gives the exact marginals** after finitely many flooding sweeps, from all
positive messages. -/
theorem floodSweep_eq_marginals (hs : (factorGraph s).IsAcyclic) (hψ : ∀ f a, 0 < ψ f a)
    [∀ v, Nonempty (X v)] {m : (F → ∀ v, X v → ℝ) × (F → ∀ v, X v → ℝ)}
    (h : ∀ f, ∀ v ∈ s f, ∀ t, 0 < m.1 f v t ∧ 0 < m.2 f v t) {n : ℕ} (hn : 2 * ∑ f, #(s f) ≤ n) :
    (∀ f, factorBeliefOf s ψ ((floodSweep s ψ)^[n] m).2 f = belief (s f) (gibbs s ψ)) ∧
      ∀ v, varBeliefOf s ((floodSweep s ψ)^[n] m).1 v = varBelief (gibbs s ψ) v :=
  beliefs_eq_marginals hs hψ (isFixedPoint_floodSweep hs hψ h hn)

end Lenticulum
