import Mathlib

/-!
# The Bethe free energy is exact on a tree

Vault note: `Bethe Free Energy`, "Why it is exact on a tree". Julia: `bethe_free_energy`
(`lib/Mycelium.jl/src/free_energy.jl`).

Finitely many variables `v` with values in finite types `X v`, and finitely many factors `f` with a scope
`s f : Finset V` and a potential `ψ f ≥ 0` on the assignments of the scope. The beliefs are the exact
marginals of the normalised law. When the factor graph has no cycle:

* `junction_tree`: the law is the product of the factor marginals times `∏ v, b_v ^ (1 - d_v)`;
* `betheFreeEnergy_eq_neg_log`: the Bethe free energy of the exact marginals is `-log Z`.

The graph may be a forest, a scope may be empty and a variable may be in no scope.

The proof removes a leaf edge `(f, u)` at a time. If the leaf is the variable `u`, the law is replaced by the
one in which `u` is independent of the rest, with the same marginal (`decouple`): all marginals that the
smaller graph needs stay the same. If the leaf is the factor `f`, its potential moves into the variable.
-/

namespace Lenticulum

open Finset Function

variable {F V : Type*} [Fintype F] [Fintype V] [DecidableEq F] [DecidableEq V]
  {X : V → Type*} [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)]

/-! ### The factor graph -/

/-- The bipartite graph of factors and variables, with an edge when the variable is in the scope. -/
def factorGraph (s : F → Finset V) : SimpleGraph (F ⊕ V) where
  Adj
    | .inl f, .inr v => v ∈ s f
    | .inr v, .inl f => v ∈ s f
    | _, _ => False
  symm := ⟨by rintro (f | v) (g | w) h <;> exact h⟩
  loopless := ⟨by rintro (f | v) h <;> exact h⟩

/-- The number of factors at `v`. -/
def factorDegree (s : F → Finset V) (v : V) : ℕ := #{f | v ∈ s f}

/-- A finite forest with an edge has a vertex with exactly one neighbour. -/
theorem exists_leaf {W : Type*} [Finite W] {G : SimpleGraph W} (hG : G.IsAcyclic) {a b : W}
    (hab : G.Adj a b) : ∃ u, ∃! w, G.Adj u w := by
  have : Nonempty W := ⟨a⟩
  have ⟨u, v, p, hp, hmax⟩ := SimpleGraph.Walk.exists_isPath_forall_isPath_length_le_length G
  have hnil : ¬p.Nil := by
    intro h
    have h1 := hmax a b (.cons hab .nil) (by simp [hab.ne])
    have h0 := SimpleGraph.Walk.length_eq_zero_iff.mpr h
    simp [h0] at h1
  refine ⟨u, _, p.adj_snd hnil, fun w hadj => ?_⟩
  apply hG.eq_snd_of_adj_start hp hadj
  have : ¬(p.cons hadj.symm).IsPath := by grind [SimpleGraph.Walk.length_cons]
  grind [hp.cons]

omit [DecidableEq F] [DecidableEq V] in
/-- A forest of factors with a nonempty scope has a leaf edge: a variable in one scope only, or a scope
with one variable. -/
theorem exists_leaf_edge {s : F → Finset V} (hs : (factorGraph s).IsAcyclic) {f₀ : F}
    (h₀ : (s f₀).Nonempty) : ∃ f, ∃ u ∈ s f, (∀ g, g ≠ f → u ∉ s g) ∨ s f = {u} := by
  obtain ⟨v₀, hv₀⟩ := h₀
  obtain ⟨u | u, w, hw, huniq⟩ := exists_leaf hs (a := .inl f₀) (b := .inr v₀) hv₀
  · obtain w | w := w
    · exact hw.elim
    · refine ⟨u, w, hw, .inr ?_⟩
      ext v
      rw [mem_singleton]
      refine ⟨fun hv => Sum.inr_injective (huniq (.inr v) hv), ?_⟩
      rintro rfl
      exact hw
  · obtain w | w := w
    · exact ⟨w, u, hw, .inl fun g hg hu => hg (Sum.inl_injective (huniq (.inl g) hu))⟩
    · exact hw.elim

/-- The scopes with the edge `(f, u)` removed. -/
def eraseEdge (s : F → Finset V) (f : F) (u : V) : F → Finset V := update s f ((s f).erase u)

omit [Fintype F] [Fintype V] in
theorem eraseEdge_subset (s : F → Finset V) (f : F) (u : V) (g : F) : eraseEdge s f u g ⊆ s g := by
  by_cases h : g = f
  · subst h; simp [eraseEdge, erase_subset]
  · simp [eraseEdge, h]

omit [Fintype F] [Fintype V] in
theorem isAcyclic_eraseEdge {s : F → Finset V} (hs : (factorGraph s).IsAcyclic) (f : F) (u : V) :
    (factorGraph (eraseEdge s f u)).IsAcyclic := by
  refine hs.anti fun a b h => ?_
  rcases a with a | a <;> rcases b with b | b
  · exact h
  · exact eraseEdge_subset s f u a h
  · exact eraseEdge_subset s f u b h
  · exact h

omit [Fintype V] in
theorem card_eraseEdge_lt {s : F → Finset V} {f : F} {u : V} (hu : u ∈ s f) :
    ∑ g, #(eraseEdge s f u g) < ∑ g, #(s g) :=
  sum_lt_sum (fun g _ => card_le_card (eraseEdge_subset s f u g))
    ⟨f, mem_univ f, by simpa [eraseEdge] using card_erase_lt_of_mem hu⟩

omit [Fintype V] in
theorem factorDegree_eraseEdge {s : F → Finset V} {f : F} {u : V} (hu : u ∈ s f) (v : V) :
    factorDegree s v = factorDegree (eraseEdge s f u) v + if v = u then 1 else 0 := by
  unfold factorDegree
  simp only [card_filter]
  rw [← add_sum_erase _ _ (mem_univ f), ← add_sum_erase _ _ (mem_univ f)]
  have h : ∀ g ∈ univ.erase f, (if v ∈ eraseEdge s f u g then 1 else 0) = if v ∈ s g then 1 else 0 := by
    intro g hg
    simp [eraseEdge, ne_of_mem_erase hg]
  rw [sum_congr rfl h]
  by_cases hv : v = u
  · subst hv; simp [eraseEdge, hu]; ring
  · simp [eraseEdge, hv]

theorem prod_pow_factorDegree {s : F → Finset V} {f : F} {u : V} (hu : u ∈ s f) (b : V → ℝ) :
    ∏ v, b v ^ factorDegree s v = b u * ∏ v, b v ^ factorDegree (eraseEdge s f u) v := by
  simp only [factorDegree_eraseEdge hu, pow_add, prod_mul_distrib]
  rw [mul_comm]
  congr 1
  simp [pow_ite]

/-! ### Marginals -/

/-- The marginal of `p` on the variables in `A`, at the values that `x` gives them. -/
def marg (A : Finset V) (p : (∀ v, X v) → ℝ) (x : ∀ v, X v) : ℝ :=
  ∑ y, if ∀ v ∈ A, y v = x v then p y else 0

/-- The marginal of `p` on the variables in `A`, as a function of their values: the belief of a factor
with scope `A`. -/
def belief (A : Finset V) (p : (∀ v, X v) → ℝ) (a : ∀ v : A, X v) : ℝ :=
  ∑ y, if A.restrict y = a then p y else 0

/-- The marginal of `p` on the variable `v`. -/
def varBelief (p : (∀ v, X v) → ℝ) (v : V) (t : X v) : ℝ := ∑ y, if y v = t then p y else 0

theorem belief_restrict (A : Finset V) (p : (∀ v, X v) → ℝ) (x : ∀ v, X v) :
    belief A p (A.restrict x) = marg A p x := by
  simp [belief, marg, funext_iff]

theorem marg_singleton (p : (∀ v, X v) → ℝ) (v : V) (x : ∀ v, X v) :
    marg {v} p x = varBelief p v (x v) := by
  simp [varBelief, marg]

theorem marg_empty (p : (∀ v, X v) → ℝ) (x : ∀ v, X v) : marg ∅ p x = ∑ y, p y := by simp [marg]

theorem sum_belief_mul (A : Finset V) (p : (∀ v, X v) → ℝ) (h : (∀ v : A, X v) → ℝ) :
    ∑ a, belief A p a * h a = ∑ x, p x * h (A.restrict x) := by
  simp only [belief, sum_mul]
  rw [sum_comm]
  simp [ite_mul]

theorem sum_varBelief_mul (p : (∀ v, X v) → ℝ) (v : V) (h : X v → ℝ) :
    ∑ t, varBelief p v t * h t = ∑ x, p x * h (x v) := by
  simp only [varBelief, sum_mul]
  rw [sum_comm]
  simp [ite_mul]

theorem sum_varBelief (p : (∀ v, X v) → ℝ) (v : V) : ∑ t, varBelief p v t = ∑ x, p x := by
  simpa using sum_varBelief_mul p v fun _ => 1

omit [∀ v, DecidableEq (X v)] in
/-- Exchanging the value of `u` with a free one. -/
theorem sum_swap (u : V) (h : (∀ v, X v) → X u → ℝ) :
    ∑ y : ∀ v, X v, ∑ t, h (update y u t) (y u) = ∑ y, ∑ t, h y t := by
  rw [← Fintype.sum_prod_type', ← Fintype.sum_prod_type']
  let e : (∀ v, X v) × X u → (∀ v, X v) × X u := fun q => (update q.1 u q.2, q.1 u)
  have he : Involutive e := fun q => by simp [e]
  exact Fintype.sum_equiv he.toPerm _ _ fun q => rfl

theorem marg_nonneg (A : Finset V) {p : (∀ v, X v) → ℝ} (h0 : ∀ x, 0 ≤ p x) (x : ∀ v, X v) :
    0 ≤ marg A p x := sum_nonneg fun y _ => by split_ifs <;> simp [h0]

theorem marg_le_marg {A B : Finset V} (h : B ⊆ A) {p : (∀ v, X v) → ℝ} (h0 : ∀ x, 0 ≤ p x)
    (x : ∀ v, X v) : marg A p x ≤ marg B p x := by
  refine sum_le_sum fun y _ => ?_
  by_cases hA : ∀ v ∈ A, y v = x v
  · rw [ite_eq_left hA, ite_eq_left fun v hv => hA v (h hv)]
  · rw [ite_eq_right hA]
    split_ifs <;> simp [h0]

theorem le_marg (A : Finset V) {p : (∀ v, X v) → ℝ} (h0 : ∀ x, 0 ≤ p x) (x : ∀ v, X v) :
    p x ≤ marg A p x := by
  have := single_le_sum (f := fun y => if ∀ v ∈ A, y v = x v then p y else 0)
    (fun y _ => by split_ifs <;> simp [h0]) (mem_univ x)
  simpa [marg] using this

/-! ### Making one variable independent -/

/-- The law with the variable `u` made independent of the others, with the same marginals. -/
def decouple (u : V) (p : (∀ v, X v) → ℝ) (x : ∀ v, X v) : ℝ :=
  (∑ t, p (update x u t)) * varBelief p u (x u)

theorem marg_decouple_of_notMem {u : V} {A : Finset V} (hu : u ∉ A) {p : (∀ v, X v) → ℝ}
    (hp : ∑ x, p x = 1) (x : ∀ v, X v) : marg A (decouple u p) x = marg A p x := by
  have h := sum_swap u fun y t => if ∀ v ∈ A, y v = x v then p y * varBelief p u t else 0
  have h1 : ∀ (y : ∀ v, X v) (t : X u), (∀ v ∈ A, update y u t v = x v) ↔ ∀ v ∈ A, y v = x v :=
    fun y t => forall₂_congr fun v hv => by rw [update_of_ne (ne_of_mem_of_not_mem hv hu)]
  simp only [h1] at h
  calc marg A (decouple u p) x
      = ∑ y : ∀ v, X v, ∑ t, if ∀ v ∈ A, y v = x v then p (update y u t) * varBelief p u (y u) else 0 := by
        refine sum_congr rfl fun y _ => ?_
        split_ifs <;> simp [decouple, sum_mul]
    _ = _ := h
    _ = marg A p x := by
        refine sum_congr rfl fun y _ => ?_
        split_ifs
        · rw [← mul_sum, sum_varBelief, hp, mul_one]
        · simp

theorem varBelief_decouple_self (u : V) {p : (∀ v, X v) → ℝ} (hp : ∑ x, p x = 1) (a : X u) :
    varBelief (decouple u p) u a = varBelief p u a := by
  have h := sum_swap u fun y t => if t = a then p y else 0
  calc varBelief (decouple u p) u a
      = ∑ y : ∀ v, X v, (∑ t, if y u = a then p (update y u t) else 0) * varBelief p u a := by
        refine sum_congr rfl fun y _ => ?_
        split_ifs with hy
        · simp [decouple, hy]
        · simp
    _ = _ := by
        rw [← sum_mul, h]
        simp [hp]

theorem marg_singleton_decouple (u v : V) {p : (∀ v, X v) → ℝ} (hp : ∑ x, p x = 1) (x : ∀ v, X v) :
    marg {v} (decouple u p) x = marg {v} p x := by
  by_cases h : u = v
  · subst h
    rw [marg_singleton, marg_singleton, varBelief_decouple_self u hp]
  · exact marg_decouple_of_notMem (by simpa using h) hp x

/-- If `u` meets the other variables only through `S`, it is independent of the rest given `S \ {u}`. -/
theorem mul_marg_erase {u : V} {S : Finset V} (hu : u ∈ S) {p G R : (∀ v, X v) → ℝ}
    (hG : DependsOn G (S : Set V)) (hR : ∀ x t, R (update x u t) = R x) (hp : ∀ x, p x = G x * R x)
    (x : ∀ v, X v) :
    p x * marg (S.erase u) p x = marg S p x * ∑ t, p (update x u t) := by
  have h := sum_swap u fun y t => if ∀ v ∈ S, y v = x v then R y * G (update x u t) else 0
  have h1 : ∀ (y : ∀ v, X v) (t : X u),
      (∀ v ∈ S, update y u t v = x v) ↔ t = x u ∧ ∀ v ∈ S.erase u, y v = x v := by
    intro y t
    constructor
    · intro h
      refine ⟨by simpa using h u hu, fun v hv => ?_⟩
      simpa [ne_of_mem_erase hv] using h v (mem_of_mem_erase hv)
    · rintro ⟨rfl, h⟩ v hv
      by_cases hvu : v = u
      · subst hvu; simp
      · simpa [hvu] using h v (mem_erase.mpr ⟨hvu, hv⟩)
  have h2 : marg (S.erase u) p x =
      ∑ y : ∀ v, X v, ∑ t, if ∀ v ∈ S, y v = x v then R y * G (update x u t) else 0 := by
    rw [← h]
    refine sum_congr rfl fun y _ => ?_
    simp only [h1, hR, ite_and, sum_ite_eq', mem_univ, ite_true]
    split_ifs with hy
    · rw [hp, mul_comm]
      congr 1
      refine hG fun v hv => ?_
      by_cases hvu : v = u
      · subst hvu; simp
      · simpa [hvu] using hy v (mem_erase.mpr ⟨hvu, hv⟩)
    · rfl
  rw [h2, marg, sum_mul, mul_sum]
  refine sum_congr rfl fun y _ => ?_
  split_ifs with hy
  · rw [mul_sum, mul_sum]
    refine sum_congr rfl fun t _ => ?_
    rw [hp, hp, hp, hR, hG (fun v hv => hy v hv : ∀ v ∈ (S : Set V), y v = x v)]
    ring
  · simp

/-! ### The junction-tree factorisation -/

/-- A law without interactions is the product of its marginals. -/
theorem eq_prod_varBelief {p : (∀ v, X v) → ℝ} {K : ℝ} {φ : ∀ v, X v → ℝ}
    (hp : ∀ x, p x = K * ∏ v, φ v (x v)) (h1 : ∑ x, p x = 1) (x : ∀ v, X v) :
    p x = ∏ v, varBelief p v (x v) := by
  have hZ : K * ∏ v, ∑ t, φ v t = 1 := by
    rw [prod_univ_sum, Fintype.piFinset_univ, mul_sum, ← h1]
    exact sum_congr rfl fun y _ => (hp y).symm
  have hm : ∀ v, ∑ t, φ v t ≠ 0 := by
    intro v hv
    rw [prod_eq_zero (mem_univ v) hv] at hZ
    simp at hZ
  have hb : ∀ v a, varBelief p v a = φ v a / ∑ t, φ v t := by
    intro v a
    have h2 : varBelief p v a = K * ∏ w, ∑ t, φ w t * if h : w = v then if h ▸ t = a then 1 else 0 else 1 := by
      rw [prod_univ_sum, Fintype.piFinset_univ, mul_sum]
      refine sum_congr rfl fun y _ => ?_
      rw [prod_mul_distrib, hp]
      have : (∏ w, if h : w = v then if h ▸ y w = a then (1 : ℝ) else 0 else 1) = if y v = a then 1 else 0 := by
        rw [prod_eq_single v] <;> simp +contextual
      rw [this]
      split_ifs <;> simp
    rw [h2, eq_div_iff (hm v), ← mul_prod_erase _ _ (mem_univ v)]
    have h3 : ∏ w ∈ univ.erase v, ∑ t, φ w t * (if h : w = v then if h ▸ t = a then 1 else 0 else 1) =
        ∏ w ∈ univ.erase v, ∑ t, φ w t :=
      prod_congr rfl fun w hw => by simp [ne_of_mem_erase hw]
    rw [h3]
    rw [← mul_prod_erase _ _ (mem_univ v)] at hZ
    simp only [dite_true, mul_ite, mul_one, mul_zero, sum_ite_eq', mem_univ, ite_true]
    linear_combination φ v a * hZ
  simp only [hb, prod_div_distrib]
  rw [hp, eq_div_iff (prod_ne_zero_iff.mpr fun v _ => hm v)]
  linear_combination (∏ v, φ v (x v)) * hZ

omit [Fintype V] [DecidableEq V] [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)] in
theorem prod_factors_update (ψ : F → (∀ v, X v) → ℝ) (f : F) (ψ' x) :
    ∏ g, update ψ f ψ' g x = ψ' x * ∏ g ∈ univ.erase f, ψ g x := by
  rw [← mul_prod_erase _ _ (mem_univ f), update_self]
  congr 1
  exact prod_congr rfl fun g hg => by rw [update_of_ne (ne_of_mem_erase hg)]

omit [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)] in
theorem prod_vars_update (φ : ∀ v, X v → ℝ) (u : V) (φ' : X u → ℝ) (x : ∀ v, X v) :
    ∏ v, update φ u φ' v (x v) = φ' (x u) * ∏ v ∈ univ.erase u, φ v (x v) := by
  rw [← mul_prod_erase _ _ (mem_univ u), update_self]
  congr 1
  exact prod_congr rfl fun v hv => by rw [update_of_ne (ne_of_mem_erase hv)]

/-- The junction-tree factorisation without a division. Unary potentials `φ` are kept apart, for the
induction. -/
theorem junction_tree_mul (s : F → Finset V) (hs : (factorGraph s).IsAcyclic)
    (ψ : F → (∀ v, X v) → ℝ) (φ : ∀ v, X v → ℝ) (p : (∀ v, X v) → ℝ)
    (hψ : ∀ f, DependsOn (ψ f) (s f : Set V)) (hp : ∀ x, p x = (∏ f, ψ f x) * ∏ v, φ v (x v))
    (h0 : ∀ x, 0 ≤ p x) (h1 : ∑ x, p x = 1) (x : ∀ v, X v) :
    p x * ∏ v, marg {v} p x ^ factorDegree s v = (∏ f, marg (s f) p x) * ∏ v, marg {v} p x := by
  induction hn : ∑ f, #(s f) using Nat.strong_induction_on generalizing s ψ φ p with
  | _ n ih =>
  subst hn
  by_cases h₀ : ∃ f, (s f).Nonempty
  swap
  · have hs0 : ∀ f, s f = ∅ := by simpa [not_nonempty_iff_eq_empty] using h₀
    have hd : ∀ v, factorDegree s v = 0 := by simp [factorDegree, hs0]
    have hK : ∀ y, p y = (∏ f, ψ f x) * ∏ v, φ v (y v) := by
      intro y
      rw [hp y]
      congr 1
      exact prod_congr rfl fun f _ => hψ f (by simp [hs0])
    simp only [hd, hs0, marg_empty, h1, marg_singleton, pow_zero, prod_const_one, mul_one, one_mul]
    exact eq_prod_varBelief hK h1 x
  obtain ⟨f₀, h₀⟩ := h₀
  obtain ⟨f, u, hu, hleaf⟩ := exists_leaf_edge hs h₀
  have hac := isAcyclic_eraseEdge hs f u
  have hlt := card_eraseEdge_lt hu
  have hscope : ∀ g ∈ univ.erase f, eraseEdge s f u g = s g := fun g hg => by
    simp [eraseEdge, ne_of_mem_erase hg]
  have hscopef : eraseEdge s f u f = (s f).erase u := by simp [eraseEdge]
  rw [prod_pow_factorDegree hu, ← mul_prod_erase _ _ (mem_univ f)]
  rcases hleaf with hleaf | hleaf
  · -- the leaf is the variable `u`
    set R : (∀ v, X v) → ℝ := fun x => (∏ g ∈ univ.erase f, ψ g x) * ∏ v ∈ univ.erase u, φ v (x v)
    set G : (∀ v, X v) → ℝ := fun x => ψ f x * φ u (x u)
    have hR : ∀ x t, R (update x u t) = R x := by
      intro x t
      simp only [R]
      congr 1
      · refine prod_congr rfl fun g hg => hψ g fun v hv => ?_
        rw [update_of_ne]
        rintro rfl
        exact hleaf g (ne_of_mem_erase hg) hv
      · exact prod_congr rfl fun v hv => by rw [update_of_ne (ne_of_mem_erase hv)]
    have hG : DependsOn G (s f : Set V) := fun y z h => by
      simp only [G]
      rw [hψ f h, h u hu]
    have hGR : ∀ x, p x = G x * R x := by
      intro x
      rw [hp, ← mul_prod_erase _ _ (mem_univ f), ← mul_prod_erase _ _ (mem_univ u)]
      simp only [G, R]
      ring
    have h1' : ∑ x, decouple u p x = 1 := by
      have := marg_decouple_of_notMem (notMem_empty u) h1 x
      rwa [marg_empty, marg_empty, h1] at this
    have h0' : ∀ x, 0 ≤ decouple u p x := fun x =>
      mul_nonneg (sum_nonneg fun t _ => h0 _) (by rw [← marg_singleton]; exact marg_nonneg _ h0 x)
    have key := mul_marg_erase hu hG hR hGR x
    have := ih _ hlt (eraseEdge s f u) hac (update ψ f fun x => ∑ t, G (update x u t))
      (update φ u (varBelief p u)) (decouple u p) ?_ ?_ h0' h1' rfl
    · have hrest : ∏ g ∈ univ.erase f, marg (eraseEdge s f u g) (decouple u p) x =
          ∏ g ∈ univ.erase f, marg (s g) p x := prod_congr rfl fun g hg => by
        rw [hscope g hg, marg_decouple_of_notMem (hleaf g (ne_of_mem_erase hg)) h1]
      simp only [marg_singleton_decouple u _ h1] at this
      rw [← mul_prod_erase _ _ (mem_univ f), hscopef, marg_decouple_of_notMem (notMem_erase u _) h1,
        hrest, decouple, ← marg_singleton] at this
      by_cases hz : marg ((s f).erase u) p x = 0
      · have hx : p x = 0 := le_antisymm (hz ▸ le_marg _ h0 x) (h0 x)
        have hS : marg (s f) p x = 0 :=
          le_antisymm (hz ▸ marg_le_marg (erase_subset u _) h0 x) (marg_nonneg _ h0 x)
        rw [hx, hS]
        ring
      · refine mul_left_cancel₀ hz ?_
        linear_combination (marg {u} p x * ∏ v, marg {v} p x ^ factorDegree (eraseEdge s f u) v) * key +
          marg (s f) p x * this
    · intro g
      by_cases hg : g = f
      · subst hg
        rw [update_self, hscopef]
        intro y z h
        refine sum_congr rfl fun t _ => hG fun v hv => ?_
        by_cases hvu : v = u
        · subst hvu; simp
        · simpa [hvu] using h v (by simpa [hvu] using hv)
      · rw [update_of_ne hg, hscope g (by simp [hg])]
        exact hψ g
    · intro x
      rw [prod_factors_update, prod_vars_update, decouple]
      simp only [hGR, hR, ← sum_mul]
      simp only [R]
      ring
  · -- the leaf is the factor `f`
    have hf : ∀ y z : ∀ v, X v, y u = z u → ψ f y = ψ f z := fun y z h =>
      hψ f (by simpa [hleaf] using h)
    have := ih _ hlt (eraseEdge s f u) hac (update ψ f 1)
      (update φ u fun t => ψ f (update x u t) * φ u t) p ?_ ?_ h0 h1 rfl
    · have hrest : ∏ g ∈ univ.erase f, marg (eraseEdge s f u g) p x =
          ∏ g ∈ univ.erase f, marg (s g) p x := prod_congr rfl fun g hg => by rw [hscope g hg]
      rw [← mul_prod_erase _ _ (mem_univ f), hscopef, hleaf, erase_singleton, marg_empty, h1, one_mul,
        hrest] at this
      rw [hleaf]
      linear_combination marg {u} p x * this
    · intro g
      by_cases hg : g = f
      · subst hg
        rw [update_self]
        exact fun _ _ _ => rfl
      · rw [update_of_ne hg, hscope g (by simp [hg])]
        exact hψ g
    · intro y
      rw [prod_factors_update, prod_vars_update, hp, ← mul_prod_erase _ _ (mem_univ f),
        ← mul_prod_erase _ _ (mem_univ u), hf (update x u (y u)) y (by simp)]
      simp only [Pi.one_apply]
      ring

/-! ### The normalised law and its Bethe free energy -/

section Bethe

variable (s : F → Finset V) (ψ : ∀ f, (∀ v : s f, X v) → ℝ)

/-- The product of the potentials. -/
def weight (x : ∀ v, X v) : ℝ := ∏ f, ψ f ((s f).restrict x)

/-- The normalisation constant `Z`. -/
def partitionFunction : ℝ := ∑ x, weight s ψ x

/-- The normalised law of the graph. -/
noncomputable def gibbs (x : ∀ v, X v) : ℝ := weight s ψ x / partitionFunction s ψ

/-- Shannon's entropy, with `0 log 0 = 0`. -/
noncomputable def entropy {α : Type*} [Fintype α] (b : α → ℝ) : ℝ := ∑ a, Real.negMulLog (b a)

/-- The Bethe free energy of factor beliefs `bF` and variable beliefs `bV`:
`∑ f, (E_{b_f}[-log ψ_f] - H(b_f)) + ∑ v, (1 - d_v) (-H(b_v))`. -/
noncomputable def betheFreeEnergy (bF : ∀ f, (∀ v : s f, X v) → ℝ) (bV : ∀ v, X v → ℝ) : ℝ :=
  ∑ f, (∑ a, bF f a * -Real.log (ψ f a) - entropy (bF f)) +
    ∑ v, (1 - (factorDegree s v : ℝ)) * -entropy (bV v)

variable {s ψ}

omit [DecidableEq F] [∀ v, DecidableEq (X v)] in
theorem gibbs_nonneg (hψ : ∀ f a, 0 ≤ ψ f a) (x : ∀ v, X v) : 0 ≤ gibbs s ψ x :=
  div_nonneg (prod_nonneg fun f _ => hψ f _) (sum_nonneg fun _ _ => prod_nonneg fun f _ => hψ f _)

omit [DecidableEq F] [∀ v, DecidableEq (X v)] in
theorem sum_gibbs (hZ : partitionFunction s ψ ≠ 0) : ∑ x, gibbs s ψ x = 1 := by
  simp only [gibbs, ← sum_div]
  exact div_self hZ

/-- `junction_tree_mul` for the normalised law. -/
theorem gibbs_mul_prod (hs : (factorGraph s).IsAcyclic) (hψ : ∀ f a, 0 ≤ ψ f a)
    (hZ : partitionFunction s ψ ≠ 0) (x : ∀ v, X v) :
    gibbs s ψ x * ∏ v, varBelief (gibbs s ψ) v (x v) ^ factorDegree s v =
      (∏ f, belief (s f) (gibbs s ψ) ((s f).restrict x)) * ∏ v, varBelief (gibbs s ψ) v (x v) := by
  classical
  simp only [belief_restrict, ← marg_singleton]
  by_cases hF : Nonempty F
  · obtain ⟨f₀⟩ := hF
    refine junction_tree_mul s hs
      (update (fun f y => ψ f ((s f).restrict y)) f₀
        fun y => ψ f₀ ((s f₀).restrict y) / partitionFunction s ψ)
      (fun _ _ => 1) (gibbs s ψ) ?_ ?_ (gibbs_nonneg hψ) (sum_gibbs hZ) x
    · intro f y z h
      have h' : (s f).restrict y = (s f).restrict z := funext fun v => h v v.2
      by_cases hf : f = f₀
      · subst hf; simp [h']
      · simp [hf, h']
    · intro y
      rw [prod_factors_update, gibbs, weight, ← mul_prod_erase _ _ (mem_univ f₀)]
      simp only [prod_const_one, mul_one]
      ring
  · rw [not_nonempty_iff] at hF
    have hd : ∀ v, factorDegree s v = 0 := by simp [factorDegree]
    simp only [hd, pow_zero, prod_const_one, mul_one, univ_eq_empty, prod_empty, one_mul,
      marg_singleton]
    exact eq_prod_varBelief (K := (partitionFunction s ψ)⁻¹) (φ := fun _ _ => 1)
      (by simp [gibbs, weight]) (sum_gibbs hZ) x

/-- **The junction-tree factorisation.** On a factor graph without cycles the normalised law is
`∏ f, b_f(x_f) * ∏ v, b_v(x_v) ^ (1 - d_v)`, with `b` its exact marginals. -/
theorem junction_tree (hs : (factorGraph s).IsAcyclic) (hψ : ∀ f a, 0 ≤ ψ f a)
    (hZ : partitionFunction s ψ ≠ 0) (x : ∀ v, X v) :
    gibbs s ψ x = (∏ f, belief (s f) (gibbs s ψ) ((s f).restrict x)) *
      ∏ v, varBelief (gibbs s ψ) v (x v) ^ (1 - (factorDegree s v : ℤ)) := by
  have h0 := gibbs_nonneg hψ
  rcases (h0 x).eq_or_lt with hx | hx
  · -- some potential vanishes at `x`, and with it the belief of its factor
    obtain ⟨f, -, hf⟩ := prod_eq_zero_iff.mp ((div_eq_zero_iff.mp hx.symm).resolve_right hZ)
    have hb : belief (s f) (gibbs s ψ) ((s f).restrict x) = 0 := by
      refine sum_eq_zero fun y _ => ?_
      split_ifs with hy
      · rw [gibbs, weight, prod_eq_zero (mem_univ f) (by rw [hy, hf]), zero_div]
      · rfl
    rw [prod_eq_zero (mem_univ f) hb, zero_mul, ← hx]
  · have hv : ∀ v, varBelief (gibbs s ψ) v (x v) ≠ 0 := fun v => by
      rw [← marg_singleton]
      exact (hx.trans_le (le_marg _ h0 x)).ne'
    simp only [zpow_sub₀ (hv _), zpow_one, zpow_natCast, prod_div_distrib]
    rw [← mul_div_assoc, eq_div_iff (prod_ne_zero_iff.mpr fun v _ => pow_ne_zero _ (hv v))]
    exact gibbs_mul_prod hs hψ hZ x

/-- **The Bethe free energy is exact on a tree**: at the exact marginals it is `-log Z`. -/
theorem betheFreeEnergy_eq_neg_log (hs : (factorGraph s).IsAcyclic) (hψ : ∀ f a, 0 ≤ ψ f a)
    (hZ : partitionFunction s ψ ≠ 0) :
    betheFreeEnergy s ψ (fun f => belief (s f) (gibbs s ψ)) (varBelief (gibbs s ψ)) =
      -Real.log (partitionFunction s ψ) := by
  set p := gibbs s ψ with hp
  have h0 : ∀ x, 0 ≤ p x := gibbs_nonneg hψ
  have hF : ∀ f, ∑ a, belief (s f) p a * -Real.log (ψ f a) - entropy (belief (s f) p) =
      ∑ x, p x * (Real.log (belief (s f) p ((s f).restrict x)) - Real.log (ψ f ((s f).restrict x))) := by
    intro f
    rw [← sum_belief_mul (s f) p fun a => Real.log (belief (s f) p a) - Real.log (ψ f a), entropy,
      ← sum_sub_distrib]
    exact sum_congr rfl fun a _ => by rw [Real.negMulLog]; ring
  have hV : ∀ v, (1 - (factorDegree s v : ℝ)) * -entropy (varBelief p v) =
      ∑ x, p x * ((1 - (factorDegree s v : ℝ)) * Real.log (varBelief p v (x v))) := by
    intro v
    rw [← sum_varBelief_mul p v fun t => (1 - (factorDegree s v : ℝ)) * Real.log (varBelief p v t),
      entropy, ← sum_neg_distrib, mul_sum]
    exact sum_congr rfl fun a _ => by rw [Real.negMulLog]; ring
  simp only [betheFreeEnergy, hF, hV]
  rw [sum_comm, sum_comm (s := (univ : Finset V)), ← sum_add_distrib]
  have hx : ∀ x, (∑ f, p x * (Real.log (belief (s f) p ((s f).restrict x)) -
        Real.log (ψ f ((s f).restrict x))) +
      ∑ v, p x * ((1 - (factorDegree s v : ℝ)) * Real.log (varBelief p v (x v)))) =
      p x * -Real.log (partitionFunction s ψ) := by
    intro x
    rw [← mul_sum, ← mul_sum, ← mul_add]
    rcases (h0 x).eq_or_lt with hx | hx
    · rw [← hx, zero_mul, zero_mul]
    congr 1
    have hb : ∀ f, belief (s f) p ((s f).restrict x) ≠ 0 := fun f => by
      rw [belief_restrict]
      exact (hx.trans_le (le_marg _ h0 x)).ne'
    have hv : ∀ v, varBelief p v (x v) ≠ 0 := fun v => by
      rw [← marg_singleton]
      exact (hx.trans_le (le_marg _ h0 x)).ne'
    have hw : weight s ψ x ≠ 0 := fun h => hx.ne' (by rw [hp, gibbs, h, zero_div])
    have hlog := congrArg Real.log (gibbs_mul_prod hs hψ hZ x)
    rw [← hp, Real.log_mul hx.ne' (prod_ne_zero_iff.mpr fun v _ => pow_ne_zero _ (hv v)),
      Real.log_mul (prod_ne_zero_iff.mpr fun f _ => hb f) (prod_ne_zero_iff.mpr fun v _ => hv v),
      Real.log_prod fun v _ => pow_ne_zero _ (hv v), Real.log_prod fun f _ => hb f,
      Real.log_prod fun v _ => hv v] at hlog
    have hlogp : Real.log (p x) = ∑ f, Real.log (ψ f ((s f).restrict x)) -
        Real.log (partitionFunction s ψ) := by
      rw [hp, gibbs, Real.log_div hw hZ, weight, Real.log_prod (prod_ne_zero_iff.mp hw)]
    simp only [Real.log_pow] at hlog
    simp only [sum_sub_distrib, sub_mul, one_mul]
    linarith
  rw [sum_congr rfl fun x _ => hx x, ← sum_mul, hp, sum_gibbs hZ, one_mul]

end Bethe

end Lenticulum
