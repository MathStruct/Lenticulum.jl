import Lenticulum.BetheTreeFixed

/-!
# The free energy of a graph with mean-field nodes, on a forest

Vault note: `L-SPEC-005 The Hybrid Free Energy`, §1. Julia: `bethe_free_energy` for a graph with `MeanField` nodes.

Finite discrete variables. Belief-propagation nodes `f` with scopes `s f` and mean-field nodes `n` with scopes `t n`. The free energy is equation (17) of
Riegler et al. (2013): the Bethe free energy of the belief-propagation part, minus the averages of the log-potentials of the mean-field nodes
under the product of the variable beliefs.

* `belief_junctionLaw`, `varBelief_junctionLaw`: on a forest, positive locally consistent beliefs are the marginals of one law, `junctionLaw`.
* `hybridFreeEnergy_eq`: if every mean-field node connects different trees, the free energy is `KL(junctionLaw ‖ p) - log Z`.
* `neg_log_le_hybridFreeEnergy`: so it is an upper bound on `-log Z`.
-/

namespace Lenticulum

open Finset Function

/-- A graph is acyclic if it is without its vertices of degree at most 1. -/
theorem isAcyclic_of_pendant {W : Type*} {G : SimpleGraph W} (P : Set W) (hP : ∀ p ∈ P, ∀ a b, G.Adj p a → G.Adj p b → a = b)
    (h : (G.induce Pᶜ).IsAcyclic) : G.IsAcyclic := by
  classical
  intro v c hc
  have h1 : ∀ x ∈ c.support, x ∈ Pᶜ := fun x hx hp => by
    have hr := hc.rotate hx
    have hn := hr.not_nil
    exact hr.snd_ne_penultimate (hP x hp _ _ ((c.rotate x hx).adj_snd hn) ((c.rotate x hx).adj_penultimate hn).symm)
  have h2 := SimpleGraph.Walk.map_induce c h1
  refine h (c.induce Pᶜ h1) ((SimpleGraph.Walk.isCycle_map_iff_of_injective (f := (SimpleGraph.Embedding.induce Pᶜ).toHom) Subtype.val_injective).1 ?_)
  rw [h2]; exact hc

variable {F V : Type*} [Fintype F] [Fintype V] [DecidableEq F] [DecidableEq V]
  {X : V → Type*} [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)]

/-! ### One more factor at every variable -/

/-- The scopes with one more factor for each variable. -/
def withUnary (s : F → Finset V) : F ⊕ V → Finset V := Sum.elim s fun v => {v}

/-- Tables for the factors and one for each variable. -/
def unaryTables {s : F → Finset V} (bF : ∀ f, (∀ v : s f, X v) → ℝ) (m : ∀ v, X v → ℝ) : ∀ f, (∀ v : withUnary s f, X v) → ℝ
  | .inl f => bF f
  | .inr v => fun a => m v (a ⟨v, mem_singleton_self v⟩)

omit [Fintype F] [Fintype V] [DecidableEq F] [DecidableEq V] in
theorem isAcyclic_withUnary {s : F → Finset V} (hs : (factorGraph s).IsAcyclic) : (factorGraph (withUnary s)).IsAcyclic := by
  refine isAcyclic_of_pendant (Set.range fun v => Sum.inl (Sum.inr v)) ?_ ?_
  · rintro _ ⟨v, rfl⟩ (a | a) (b | b) ha hb
    · exact ha.elim
    · exact ha.elim
    · exact hb.elim
    · rw [mem_singleton.1 (show a ∈ ({v} : Finset V) from ha), mem_singleton.1 (show b ∈ ({v} : Finset V) from hb)]
  · let φ : ((Set.range fun v : V => (Sum.inl (Sum.inr v) : (F ⊕ V) ⊕ V))ᶜ : Set _) → F ⊕ V := fun x =>
      match x with
      | ⟨.inl (.inl f), _⟩ => .inl f
      | ⟨.inl (.inr v), _⟩ => .inr v
      | ⟨.inr v, _⟩ => .inr v
    refine SimpleGraph.IsAcyclic.comap ⟨φ, ?_⟩ ?_ hs
    · rintro ⟨(a | a) | a, ha⟩ ⟨(b | b) | b, hb⟩ h
      · exact h.elim
      · exact h.elim
      · exact h
      · exact h.elim
      · exact h.elim
      · exact absurd ⟨a, rfl⟩ ha
      · exact h
      · exact absurd ⟨b, rfl⟩ hb
      · exact h.elim
    · rintro ⟨(a | a) | a, ha⟩ ⟨(b | b) | b, hb⟩ h
      · simpa [φ] using h
      · exact absurd ⟨b, rfl⟩ hb
      · simp [φ] at h
      · exact absurd ⟨a, rfl⟩ ha
      · exact absurd ⟨a, rfl⟩ ha
      · exact absurd ⟨a, rfl⟩ ha
      · simp [φ] at h
      · exact absurd ⟨b, rfl⟩ hb
      · simpa [φ] using h

omit [DecidableEq F] in
theorem factorDegree_withUnary (s : F → Finset V) (v : V) : factorDegree (withUnary s) v = factorDegree s v + 1 := by
  rw [factorDegree, card_filter, Fintype.sum_sum_type, factorDegree, card_filter]
  congr 1
  have : ∀ w : V, (if v ∈ withUnary s (.inr w) then 1 else 0) = if v = w then 1 else 0 := fun w => by simp [withUnary]
  rw [sum_congr rfl fun w _ => this w, sum_ite_eq, ite_eq_left (mem_univ v)]

omit [Fintype V] [∀ v, DecidableEq (X v)] in
theorem sum_unary (v : V) (h : X v → ℝ) : ∑ a : ∀ w : ({v} : Finset V), X w, h (a ⟨v, mem_singleton_self v⟩) = ∑ t, h t := by
  refine Fintype.sum_bijective (fun a : ∀ w : ({v} : Finset V), X w => a ⟨v, mem_singleton_self v⟩) ⟨fun a b hab => ?_, fun t => ?_⟩ _ _ fun _ => rfl
  · funext ⟨w, hw⟩
    obtain rfl := mem_singleton.1 hw
    exact hab
  · exact ⟨fun w => (mem_singleton.1 w.2).symm ▸ t, rfl⟩

variable {s : F → Finset V} {ψ bF dF : ∀ f, (∀ v : s f, X v) → ℝ} {bV dV m : ∀ v, X v → ℝ}

omit [Fintype V] in
theorem tableMarginal_unary (v : V) (h : X v → ℝ) (w : ({v} : Finset V)) (t : X w) :
    tableMarginal (A := {v}) (fun a : ∀ w : ({v} : Finset V), X w => h (a ⟨v, mem_singleton_self v⟩)) w t =
      h ((mem_singleton.1 w.2) ▸ t) := by
  obtain ⟨w, hw⟩ := w
  obtain rfl := mem_singleton.1 hw
  have := sum_unary w fun u : X w => if u = t then h u else 0
  simpa [tableMarginal] using this

omit [Fintype F] [Fintype V] [DecidableEq F] in
theorem locallyConsistent_withUnary (h : LocallyConsistent s bF bV) : LocallyConsistent (withUnary s) (unaryTables bF bV) bV where
  sum_factor
    | .inl f => h.sum_factor f
    | .inr v => (sum_unary v (bV v)).trans (h.sum_var v)
  sum_var := h.sum_var
  marginal
    | .inl f => h.marginal f
    | .inr v => fun w t => by
      refine (tableMarginal_unary v (bV v) w t).trans ?_
      obtain ⟨w, hw⟩ := w
      obtain rfl := mem_singleton.1 hw
      rfl

omit [Fintype F] [Fintype V] [DecidableEq F] in
/-- In a tangent direction the change of a unary belief is that of its variable. -/
theorem IsTangent.unary_eq {ψ' dF' : ∀ f, (∀ v : withUnary s f, X v) → ℝ} (h : IsTangent (withUnary s) ψ' dF' dV) (v : V)
    (a : ∀ w : withUnary s (.inr v), X w) : dF' (.inr v) a = dV v (a ⟨v, mem_singleton_self v⟩) := by
  rw [← h.marginal (.inr v) ⟨v, mem_singleton_self v⟩]
  symm
  refine (sum_eq_single a (fun b _ hb => ite_eq_right fun h' => hb ?_) (by simp)).trans (ite_eq_left rfl)
  funext ⟨w, hw⟩
  obtain rfl := mem_singleton.1 hw
  exact h'

omit [DecidableEq F] [∀ v, DecidableEq (X v)] in
/-- The slope with unary potentials `m`: minus the average change of `log m`. -/
theorem betheSlope_withUnary (dF' : ∀ f, (∀ v : withUnary s f, X v) → ℝ)
    (h : ∀ v a, dF' (.inr v) a = dV v (a ⟨v, mem_singleton_self v⟩)) :
    betheSlope (withUnary s) (unaryTables ψ m) (unaryTables bF bV) bV dF' dV =
      betheSlope s ψ bF bV (fun f => dF' (.inl f)) dV - ∑ v, ∑ t, dV v t * Real.log (m v t) := by
  have e : ∀ v, ∑ a, dF' (.inr v) a * (Real.log (unaryTables bF bV (.inr v) a) - Real.log (unaryTables ψ m (.inr v) a) + 1) =
      ∑ t, dV v t * (Real.log (bV v t) - Real.log (m v t) + 1) := fun v => by
    simp only [h]
    exact sum_unary v fun t => dV v t * (Real.log (bV v t) - Real.log (m v t) + 1)
  rw [betheSlope, Fintype.sum_sum_type]
  simp only [e, factorDegree_withUnary, betheSlope]
  rw [add_assoc, add_sub_assoc, ← sum_add_distrib, ← sum_sub_distrib]
  congr 1
  refine sum_congr rfl fun v _ => ?_
  rw [← sum_add_distrib, ← sum_sub_distrib]
  refine sum_congr rfl fun t _ => ?_
  push_cast
  ring

/-! ### The law of locally consistent beliefs on a forest -/

/-- The product of the factor beliefs times the powers `1 - d_v` of the variable beliefs. -/
noncomputable def junctionLaw (s : F → Finset V) (bF : ∀ f, (∀ v : s f, X v) → ℝ) (bV : ∀ v, X v → ℝ) (x : ∀ v, X v) : ℝ :=
  (∏ f, bF f ((s f).restrict x)) * ∏ v, bV v (x v) ^ (1 - (factorDegree s v : ℤ))

omit [DecidableEq F] [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)] in
theorem junctionLaw_pos (hF : ∀ f a, 0 < bF f a) (hV : ∀ v t, 0 < bV v t) (x : ∀ v, X v) : 0 < junctionLaw s bF bV x :=
  mul_pos (prod_pos fun f _ => hF f _) (prod_pos fun v _ => zpow_pos (hV v _) _)

variable [∀ v, Nonempty (X v)]

/-- **On a forest, positive locally consistent beliefs are the marginals of one law**, their `junctionLaw`. -/
theorem marginals_junctionLaw (hs : (factorGraph s).IsAcyclic) (hF : ∀ f a, 0 < bF f a) (hV : ∀ v t, 0 < bV v t)
    (hb : LocallyConsistent s bF bV) :
    ∑ x, junctionLaw s bF bV x = 1 ∧ (∀ f, belief (s f) (junctionLaw s bF bV) = bF f) ∧ ∀ v, varBelief (junctionLaw s bF bV) v = bV v := by
  set φ : ∀ v, X v → ℝ := fun v t => bV v t ^ (1 - (factorDegree s v : ℤ)) with hφ
  have hψ' : ∀ f a, 0 < unaryTables bF φ f a := by
    rintro (f | v) a
    · exact hF f a
    · exact zpow_pos (hV v _) _
  have hF' : ∀ f a, 0 < unaryTables bF bV f a := by
    rintro (f | v) a
    · exact hF f a
    · exact hV v _
  have hs' := isAcyclic_withUnary hs
  have hb' := locallyConsistent_withUnary hb
  have hw : ∀ x, weight (withUnary s) (unaryTables bF φ) x = junctionLaw s bF bV x := fun x => by
    rw [weight, Fintype.prod_sum_type]; rfl
  have hst : IsStationary (withUnary s) (unaryTables bF φ) (unaryTables bF bV) bV := by
    refine (isStationary_iff_slope ((sameSupport_iff_of_pos hψ').2 hF') hV).2 fun dF dV hd => ?_
    rw [betheSlope_withUnary dF fun v a => hd.unary_eq v a]
    unfold betheSlope
    simp only [sub_self, zero_add, mul_one]
    refine (congrArg₂ (· - ·) (congrArg₂ (· + ·) (sum_eq_zero fun f _ => hd.sum_factor (.inl f)) rfl) rfl).trans ?_
    rw [zero_add, ← sum_sub_distrib]
    refine sum_eq_zero fun v _ => ?_
    have e2 : ∀ t, dV v t * ((1 - (factorDegree s v : ℝ)) * (Real.log (bV v t) + 1)) - dV v t * Real.log (φ v t) =
        (1 - (factorDegree s v : ℝ)) * dV v t := fun t => by
      rw [hφ, Real.log_zpow]; push_cast; ring
    rw [← sum_sub_distrib, sum_congr rfl fun t _ => e2 t, ← mul_sum, hd.sum_var, mul_zero]
  obtain ⟨h1, h2⟩ := stationary_unique hs' hψ' hF' hV hb' hst (belief_gibbs_pos hψ') (varBelief_gibbs_pos hψ')
    (locallyConsistent_marginals hψ') (isStationary_marginals hs' hψ')
  have hZ0 := partitionFunction_pos (s := withUnary s) hψ'
  have hE := betheFreeEnergy_eq_neg_log hs' (fun f a => (hψ' f a).le) hZ0.ne'
  rw [← h1, ← h2] at hE
  have hE0 : betheFreeEnergy (withUnary s) (unaryTables bF φ) (unaryTables bF bV) bV = 0 := by
    rw [betheFreeEnergy, Fintype.sum_sum_type]
    have e1 : ∀ f, ∑ a, unaryTables bF bV (.inl f) a * -Real.log (unaryTables bF φ (.inl f) a) - entropy (unaryTables bF bV (.inl f)) = 0 := fun f => by
      rw [entropy, ← sum_sub_distrib]
      exact sum_eq_zero fun a _ => by simp only [unaryTables, Real.negMulLog]; ring
    have e2 : ∀ v, ∑ a, unaryTables bF bV (.inr v) a * -Real.log (unaryTables bF φ (.inr v) a) - entropy (unaryTables bF bV (.inr v)) =
        -(factorDegree s v : ℝ) * entropy (bV v) := fun v => by
      have a1 : entropy (unaryTables bF bV (.inr v)) = entropy (bV v) := sum_unary v fun t => Real.negMulLog (bV v t)
      have a2 : ∑ a, unaryTables bF bV (.inr v) a * -Real.log (unaryTables bF φ (.inr v) a) = ∑ t, bV v t * -Real.log (φ v t) :=
        sum_unary v fun t => bV v t * -Real.log (φ v t)
      rw [a1, a2, entropy, mul_sum, ← sum_sub_distrib]
      refine sum_congr rfl fun t _ => ?_
      rw [hφ, Real.log_zpow, Real.negMulLog]; push_cast; ring
    simp only [e1, e2, sum_const_zero, zero_add, factorDegree_withUnary]
    rw [← sum_add_distrib]
    exact sum_eq_zero fun v _ => by push_cast; ring
  have hZ : partitionFunction (withUnary s) (unaryTables bF φ) = 1 :=
    Real.eq_one_of_pos_of_log_eq_zero hZ0 (by linarith)
  have hg : gibbs (withUnary s) (unaryTables bF φ) = junctionLaw s bF bV := by
    funext x; rw [gibbs, hZ, div_one, hw]
  rw [hg] at h1 h2
  refine ⟨?_, fun f => (congrFun h1 (.inl f)).symm, fun v => (congrFun h2 v).symm⟩
  rw [← hg]; exact sum_gibbs hZ0.ne'

/-! ### Mean-field nodes -/

/-- The scopes with one more factor, on the variables in `A`. -/
def withNode (s : F → Finset V) (A : Finset V) : Option F → Finset V
  | none => A
  | some f => s f

/-- Tables for the factors and one for the additional factor. -/
def nodeTables {A : Finset V} (bF : ∀ f, (∀ v : s f, X v) → ℝ) (b : (∀ v : A, X v) → ℝ) : ∀ o, (∀ v : withNode s A o, X v) → ℝ
  | none => b
  | some f => bF f

/-- The product of the variable beliefs over a scope: what a mean-field node averages with. -/
def productBelief (bV : ∀ v, X v → ℝ) (A : Finset V) (a : ∀ v : A, X v) : ℝ := ∏ v : A, bV v (a v)

omit [DecidableEq F] [Fintype V] in
theorem factorDegree_withNode (s : F → Finset V) (A : Finset V) (v : V) :
    factorDegree (withNode s A) v = factorDegree s v + if v ∈ A then 1 else 0 := by
  rw [factorDegree, card_filter, Fintype.sum_option, factorDegree, card_filter, add_comm]
  rfl

omit [Fintype V] [∀ v, Nonempty (X v)] [∀ v, DecidableEq (X v)] in
theorem sum_productBelief (h : ∀ v, ∑ t, bV v t = 1) (A : Finset V) : ∑ a, productBelief bV A a = 1 := by
  have := Finset.prod_univ_sum (fun _ : A => univ) fun (v : A) (t : X v) => bV v t
  rw [Fintype.piFinset_univ] at this
  simp only [productBelief, ← this, h, prod_const_one]

omit [Fintype V] [∀ v, Nonempty (X v)] in
theorem tableMarginal_productBelief (h : ∀ v, ∑ t, bV v t = 1) (A : Finset V) (v : A) (t : X v) :
    tableMarginal (productBelief bV A) v t = bV v t := by
  set k : ∀ w : A, X w → ℝ := update (fun w u => bV w u) v fun u => if u = t then bV v u else 0 with hk
  have h1 := Finset.prod_univ_sum (fun _ : A => univ) k
  rw [Fintype.piFinset_univ] at h1
  have e : ∀ a : ∀ w : A, X w, (if a v = t then productBelief bV A a else 0) = ∏ w : A, k w (a w) := fun a => by
    have h2 : ∏ w ∈ univ.erase v, k w (a w) = ∏ w ∈ univ.erase v, bV w (a w) :=
      prod_congr rfl fun w hw => by rw [hk, update_of_ne (ne_of_mem_erase hw)]
    rw [productBelief, ← mul_prod_erase _ _ (mem_univ v), ← mul_prod_erase univ (fun w => k w (a w)) (mem_univ v), h2, hk, update_self]
    split_ifs <;> simp
  have h3 : ∏ w ∈ univ.erase v, ∑ u, k w u = 1 := prod_eq_one fun w hw => by rw [hk, update_of_ne (ne_of_mem_erase hw)]; exact h w
  rw [tableMarginal, sum_congr rfl fun a _ => e a, ← h1, ← mul_prod_erase _ _ (mem_univ v), h3, hk, update_self]
  simp

omit [Fintype V] [DecidableEq F] [Fintype F] [∀ v, Nonempty (X v)] in
theorem locallyConsistent_withNode (h : LocallyConsistent s bF bV) (A : Finset V) :
    LocallyConsistent (withNode s A) (nodeTables bF (productBelief bV A)) bV where
  sum_factor
    | none => sum_productBelief h.sum_var A
    | some f => h.sum_factor f
  sum_var := h.sum_var
  marginal
    | none => tableMarginal_productBelief h.sum_var A
    | some f => h.marginal f

omit [DecidableEq F] [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)] [∀ v, Nonempty (X v)] in
theorem junctionLaw_withNode (hV : ∀ v t, 0 < bV v t) (A : Finset V) (x : ∀ v, X v) :
    junctionLaw (withNode s A) (nodeTables bF (productBelief bV A)) bV x = junctionLaw s bF bV x := by
  have e : ∀ v, bV v (x v) ^ (1 - (factorDegree (withNode s A) v : ℤ)) =
      bV v (x v) ^ (1 - (factorDegree s v : ℤ)) * (if v ∈ A then (bV v (x v))⁻¹ else 1) := fun v => by
    rw [factorDegree_withNode]
    split_ifs
    · rw [← zpow_sub_one₀ (hV v _).ne']; congr 1; push_cast; ring
    · simp
  have e2 : productBelief bV A (A.restrict x) = ∏ v ∈ A, bV v (x v) := prod_coe_sort A fun v => bV v (x v)
  have h0 : ∏ v ∈ A, bV v (x v) ≠ 0 := (prod_pos fun v _ => hV v _).ne'
  rw [junctionLaw, Fintype.prod_option, prod_congr rfl fun v _ => e v, prod_mul_distrib, prod_ite_mem, univ_inter, prod_inv_distrib]
  change productBelief bV A (A.restrict x) * _ * _ = _
  rw [e2, junctionLaw]
  have e3 : ∏ f, nodeTables bF (productBelief bV A) (some f) ((withNode s A (some f)).restrict x) = ∏ f, bF f ((s f).restrict x) := rfl
  rw [e3]
  field_simp

/-- Variables in different trees are independent: if a further factor on `A` leaves the graph a forest, the law of the variables in `A` is the
product of their beliefs. -/
theorem belief_eq_productBelief (hF : ∀ f a, 0 < bF f a) (hV : ∀ v t, 0 < bV v t) (hb : LocallyConsistent s bF bV) {A : Finset V}
    (hA : (factorGraph (withNode s A)).IsAcyclic) : belief A (junctionLaw s bF bV) = productBelief bV A := by
  have h := (marginals_junctionLaw hA (bF := nodeTables bF (productBelief bV A)) (bV := bV) (by
    rintro (_ | f) a
    · exact prod_pos fun v _ => hV v _
    · exact hF f a) hV (locallyConsistent_withNode hb A)).2.1 none
  rw [funext (junctionLaw_withNode hV A)] at h
  exact h

variable {N : Type*} [Fintype N] {t : N → Finset V} {g : ∀ n, (∀ v : t n, X v) → ℝ}

/-- **The free energy of a graph with mean-field nodes** (Riegler et al. 2013, equation (17)): the Bethe free energy of the belief-propagation
nodes `(s, ψ)`, minus the average of each mean-field node's log-potential `g n` under the product of its variables' beliefs. The counting numbers
`1 - d_v` in `betheFreeEnergy s` count the belief-propagation nodes only. -/
noncomputable def hybridFreeEnergy (s : F → Finset V) (ψ : ∀ f, (∀ v : s f, X v) → ℝ) (t : N → Finset V) (g : ∀ n, (∀ v : t n, X v) → ℝ)
    (bF : ∀ f, (∀ v : s f, X v) → ℝ) (bV : ∀ v, X v → ℝ) : ℝ :=
  betheFreeEnergy s ψ bF bV - ∑ n, ∑ a, productBelief bV (t n) a * g n a

/-- The product of all potentials. -/
noncomputable def hybridWeight (s : F → Finset V) (ψ : ∀ f, (∀ v : s f, X v) → ℝ) (t : N → Finset V) (g : ∀ n, (∀ v : t n, X v) → ℝ)
    (x : ∀ v, X v) : ℝ := weight s ψ x * Real.exp (∑ n, g n ((t n).restrict x))

omit [DecidableEq F] [∀ v, Nonempty (X v)] [Fintype V] [DecidableEq V] [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)] in
theorem hybridWeight_pos (hψ : ∀ f a, 0 < ψ f a) (x : ∀ v, X v) : 0 < hybridWeight s ψ t g x :=
  mul_pos (prod_pos fun f _ => hψ f _) (Real.exp_pos _)

/-- The free energy is the average of `log q - log (product of the potentials)` under the joint law `q` of the beliefs. -/
theorem hybridFreeEnergy_eq_sum (hs : (factorGraph s).IsAcyclic) (ht : ∀ n, (factorGraph (withNode s (t n))).IsAcyclic)
    (hψ : ∀ f a, 0 < ψ f a) (hF : ∀ f a, 0 < bF f a) (hV : ∀ v t, 0 < bV v t) (hb : LocallyConsistent s bF bV) :
    hybridFreeEnergy s ψ t g bF bV =
      ∑ x, junctionLaw s bF bV x * (Real.log (junctionLaw s bF bV x) - Real.log (hybridWeight s ψ t g x)) := by
  obtain ⟨-, h2, h3⟩ := marginals_junctionLaw hs hF hV hb
  set q := junctionLaw s bF bV with hq
  have e1 : ∀ f, ∑ a, bF f a * -Real.log (ψ f a) - entropy (bF f) =
      ∑ x, q x * (Real.log (bF f ((s f).restrict x)) - Real.log (ψ f ((s f).restrict x))) := fun f => by
    rw [← sum_belief_mul (s f) q fun a => Real.log (bF f a) - Real.log (ψ f a), h2, entropy, ← sum_sub_distrib]
    exact sum_congr rfl fun a _ => by rw [Real.negMulLog]; ring
  have e2 : ∀ v, (1 - (factorDegree s v : ℝ)) * -entropy (bV v) = ∑ x, q x * ((1 - (factorDegree s v : ℝ)) * Real.log (bV v (x v))) := fun v => by
    rw [← sum_varBelief_mul q v fun u => (1 - (factorDegree s v : ℝ)) * Real.log (bV v u), h3, entropy, ← sum_neg_distrib, mul_sum]
    exact sum_congr rfl fun a _ => by rw [Real.negMulLog]; ring
  have e3 : ∀ n, ∑ a, productBelief bV (t n) a * g n a = ∑ x, q x * g n ((t n).restrict x) := fun n => by
    rw [← sum_belief_mul (t n) q (g n), belief_eq_productBelief hF hV hb (ht n)]
  have e4 : ∀ x, Real.log (q x) = ∑ f, Real.log (bF f ((s f).restrict x)) + ∑ v, (1 - (factorDegree s v : ℝ)) * Real.log (bV v (x v)) := fun x => by
    rw [hq, junctionLaw, Real.log_mul (prod_pos fun f _ => hF f _).ne' (prod_pos fun v _ => zpow_pos (hV v _) _).ne',
      Real.log_prod fun f _ => (hF f _).ne', Real.log_prod fun v _ => (zpow_pos (hV v _) _).ne']
    simp only [Real.log_zpow]
    push_cast
    rfl
  have e5 : ∀ x, Real.log (hybridWeight s ψ t g x) = ∑ f, Real.log (ψ f ((s f).restrict x)) + ∑ n, g n ((t n).restrict x) := fun x => by
    rw [hybridWeight, weight, Real.log_mul (prod_pos fun f _ => hψ f _).ne' (Real.exp_pos _).ne', Real.log_exp, Real.log_prod fun f _ => (hψ f _).ne']
  rw [hybridFreeEnergy, betheFreeEnergy]
  simp only [e1, e2, e3, e4, e5]
  rw [sum_comm, sum_comm (s := univ (α := V)), sum_comm (s := univ (α := N)), ← sum_add_distrib, ← sum_sub_distrib]
  refine sum_congr rfl fun x _ => ?_
  rw [← mul_sum, ← mul_sum, ← mul_sum, sum_sub_distrib]
  ring

/-- **The free energy of a graph with mean-field nodes is a divergence minus `log Z`**, when the belief-propagation nodes form a forest and every
mean-field node has at most one variable in each tree (adding the node leaves a forest). `q` is the law whose marginals the beliefs are; it is a
product over the trees. -/
theorem hybridFreeEnergy_eq (hs : (factorGraph s).IsAcyclic) (ht : ∀ n, (factorGraph (withNode s (t n))).IsAcyclic)
    (hψ : ∀ f a, 0 < ψ f a) (hF : ∀ f a, 0 < bF f a) (hV : ∀ v t, 0 < bV v t) (hb : LocallyConsistent s bF bV) :
    hybridFreeEnergy s ψ t g bF bV =
      ∑ x, junctionLaw s bF bV x * Real.log (junctionLaw s bF bV x / (hybridWeight s ψ t g x / ∑ y, hybridWeight s ψ t g y)) -
        Real.log (∑ x, hybridWeight s ψ t g x) := by
  have hZ : 0 < ∑ y, hybridWeight s ψ t g y := sum_pos (fun x _ => hybridWeight_pos hψ x) univ_nonempty
  have h1 := (marginals_junctionLaw hs hF hV hb).1
  have e : ∀ x, junctionLaw s bF bV x * Real.log (junctionLaw s bF bV x / (hybridWeight s ψ t g x / ∑ y, hybridWeight s ψ t g y)) =
      junctionLaw s bF bV x * (Real.log (junctionLaw s bF bV x) - Real.log (hybridWeight s ψ t g x)) +
        junctionLaw s bF bV x * Real.log (∑ y, hybridWeight s ψ t g y) := fun x => by
    rw [Real.log_div (junctionLaw_pos hF hV x).ne' (div_pos (hybridWeight_pos hψ x) hZ).ne', Real.log_div (hybridWeight_pos hψ x).ne' hZ.ne']
    ring
  rw [sum_congr rfl fun x _ => e x, sum_add_distrib, ← sum_mul, h1, hybridFreeEnergy_eq_sum hs ht hψ hF hV hb]
  ring

/-- **An upper bound on `-log Z`**, under the same conditions. -/
theorem neg_log_le_hybridFreeEnergy (hs : (factorGraph s).IsAcyclic) (ht : ∀ n, (factorGraph (withNode s (t n))).IsAcyclic)
    (hψ : ∀ f a, 0 < ψ f a) (hF : ∀ f a, 0 < bF f a) (hV : ∀ v t, 0 < bV v t) (hb : LocallyConsistent s bF bV) :
    -Real.log (∑ x, hybridWeight s ψ t g x) ≤ hybridFreeEnergy s ψ t g bF bV := by
  have hZ : 0 < ∑ y, hybridWeight s ψ t g y := sum_pos (fun x _ => hybridWeight_pos hψ x) univ_nonempty
  have h1 := (marginals_junctionLaw hs hF hV hb).1
  rw [hybridFreeEnergy_eq hs ht hψ hF hV hb]
  have h : ∀ x, junctionLaw s bF bV x - hybridWeight s ψ t g x / ∑ y, hybridWeight s ψ t g y ≤
      junctionLaw s bF bV x * Real.log (junctionLaw s bF bV x / (hybridWeight s ψ t g x / ∑ y, hybridWeight s ψ t g y)) := fun x => by
    have hq := junctionLaw_pos hF hV x
    have hp := div_pos (hybridWeight_pos (t := t) (g := g) hψ x) hZ
    have := Real.log_le_sub_one_of_pos (div_pos hp hq)
    have h3 : Real.log (junctionLaw s bF bV x / (hybridWeight s ψ t g x / ∑ y, hybridWeight s ψ t g y)) =
        -Real.log (hybridWeight s ψ t g x / (∑ y, hybridWeight s ψ t g y) / junctionLaw s bF bV x) := by rw [← Real.log_inv, inv_div]
    rw [h3]
    have h2 : junctionLaw s bF bV x * (hybridWeight s ψ t g x / (∑ y, hybridWeight s ψ t g y) / junctionLaw s bF bV x) =
      hybridWeight s ψ t g x / ∑ y, hybridWeight s ψ t g y := mul_div_cancel₀ _ hq.ne'
    nlinarith
  have h2 := sum_le_sum fun x (_ : x ∈ univ) => h x
  rw [sum_sub_distrib, h1, ← sum_div, div_self hZ.ne', sub_self] at h2
  linarith

end Lenticulum
