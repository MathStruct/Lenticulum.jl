import Lenticulum.HybridFreeEnergy

/-!
# The stationary points of the hybrid free energy (Riegler et al. 2013, Theorem 2)

Vault note: `L-SPEC-005 The Hybrid Free Energy`, §1 and §3. Finite discrete variables, any graph, with or without cycles.

`isHybridStationary_iff_exists_isFixedPoint`: the positive stationary points of the free energy with mean-field nodes are the fixed points of the
hybrid message passing. There every mean-field node sends each of its variables `exp E[log f | x_v]`, the average under the product of the other
variables' beliefs, and belief propagation treats these messages as one more factor on that variable.
-/

namespace Lenticulum

open Finset Function

variable {F V N : Type*} [Fintype F] [Fintype V] [Fintype N] [DecidableEq F] [DecidableEq V]
  {X : V → Type*} [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)]
  {s : F → Finset V} {ψ bF : ∀ f, (∀ v : s f, X v) → ℝ} {bV : ∀ v, X v → ℝ} {t : N → Finset V} {g : ∀ n, (∀ v : t n, X v) → ℝ}

/-- The average of the log-potential `g` of a node with scope `A` when `x_v = u` and the other variables of the scope are drawn from their
beliefs; 0 if `v` is not in the scope. -/
def scopeField (bV : ∀ v, X v → ℝ) {A : Finset V} (g : (∀ v : A, X v) → ℝ) (v : V) (u : X v) : ℝ :=
  if h : v ∈ A then ∑ a : ∀ w : A, X w, if a ⟨v, h⟩ = u then (∏ w ∈ univ.erase (⟨v, h⟩ : A), bV w (a w)) * g a else 0 else 0

/-- The product of the messages of all mean-field nodes to the variable `v`. -/
noncomputable def nodeMessage (t : N → Finset V) (g : ∀ n, (∀ v : t n, X v) → ℝ) (bV : ∀ v, X v → ℝ) (v : V) (u : X v) : ℝ :=
  ∏ n, Real.exp (scopeField bV (g n) v u)

omit [Fintype V] in
theorem nodeMessage_pos (v : V) (u : X v) : 0 < nodeMessage t g bV v u := prod_pos fun _ _ => Real.exp_pos _

/-- The hybrid free energy has the derivative 0 along every line of locally consistent beliefs. -/
def IsHybridStationary (s : F → Finset V) (ψ : ∀ f, (∀ v : s f, X v) → ℝ) (t : N → Finset V) (g : ∀ n, (∀ v : t n, X v) → ℝ)
    (bF : ∀ f, (∀ v : s f, X v) → ℝ) (bV : ∀ v, X v → ℝ) : Prop :=
  ∀ dF dV, IsTangent s ψ dF dV → HasDerivAt (fun r : ℝ => hybridFreeEnergy s ψ t g (bF + r • dF) (bV + r • dV)) 0 0

theorem hasDerivAt_node (dV : ∀ v, X v → ℝ) {A : Finset V} (g : (∀ v : A, X v) → ℝ) :
    HasDerivAt (fun r : ℝ => ∑ a, productBelief (bV + r • dV) A a * g a) (∑ v, ∑ u, dV v u * scopeField bV g v u) 0 := by
  have h1 : ∀ a : ∀ v : A, X v, HasDerivAt (fun r : ℝ => productBelief (bV + r • dV) A a * g a)
      ((∑ v : A, (∏ w ∈ univ.erase v, bV w (a w)) * dV v (a v)) * g a) 0 := fun a => by
    have h2 : ∀ v ∈ (univ : Finset A), HasDerivAt (fun r : ℝ => (bV + r • dV) v (a v)) (dV v (a v)) 0 := fun v _ => by
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (dV v (a v))).const_add (bV v (a v))
    have h3 := (HasDerivAt.fun_finsetProd h2).mul_const (g a)
    refine h3.congr_deriv ?_
    simp only [zero_smul, add_zero, smul_eq_mul]
  refine (HasDerivAt.fun_sum fun a (_ : a ∈ univ) => h1 a).congr_deriv ?_
  have e1 : ∀ v : V, ∑ u, dV v u * scopeField bV g v u =
      if h : v ∈ A then ∑ a : ∀ w : A, X w, (∏ w ∈ univ.erase (⟨v, h⟩ : A), bV w (a w)) * dV v (a ⟨v, h⟩) * g a else 0 := fun v => by
    by_cases h : v ∈ A
    · simp only [scopeField, h, dite_true, mul_sum]
      rw [sum_comm]
      refine sum_congr rfl fun a _ => ?_
      rw [sum_eq_single (a ⟨v, h⟩) (fun u _ hu => by rw [ite_eq_right (Ne.symm hu), mul_zero]) (by simp), ite_eq_left rfl]
      ring
    · simp [scopeField, h]
  simp only [e1]
  have e2 : ∀ v : A, (if h : v.1 ∈ A then ∑ a : ∀ w : A, X w, (∏ w ∈ univ.erase (⟨v, h⟩ : A), bV w (a w)) * dV v (a ⟨v, h⟩) * g a else 0) =
      ∑ a : ∀ w : A, X w, (∏ w ∈ univ.erase v, bV w (a w)) * dV v (a v) * g a := fun v => dite_eq_left v.2
  rw [← sum_subset (subset_univ A) fun v _ hv => dite_eq_right hv]
  refine Eq.trans ?_ (sum_coe_sort A _)
  rw [sum_congr rfl fun v _ => e2 v]
  simp only [sum_mul]
  rw [sum_comm]

omit [DecidableEq F] in
theorem hasDerivAt_hybrid (hψ : ∀ f a, 0 < ψ f a) (hF : ∀ f a, 0 < bF f a) (hV : ∀ v u, 0 < bV v u) {dF : ∀ f, (∀ v : s f, X v) → ℝ}
    {dV : ∀ v, X v → ℝ} (hd : IsTangent s ψ dF dV) :
    HasDerivAt (fun r : ℝ => hybridFreeEnergy s ψ t g (bF + r • dF) (bV + r • dV))
      (betheSlope s ψ bF bV dF dV - ∑ v, ∑ u, dV v u * Real.log (nodeMessage t g bV v u)) 0 := by
  have h1 := (hasDerivAt_line ((sameSupport_iff_of_pos hψ).2 hF) hV hd).sub
    (HasDerivAt.fun_sum fun n (_ : n ∈ univ) => hasDerivAt_node (bV := bV) dV (g n))
  refine h1.congr_deriv ?_
  congr 1
  rw [sum_comm]
  refine sum_congr rfl fun v _ => ?_
  rw [sum_comm]
  refine sum_congr rfl fun u _ => ?_
  rw [nodeMessage, ← Real.exp_sum, Real.log_exp, mul_sum]

omit [DecidableEq F] in
/-- Stationary points of the hybrid free energy are stationary points of the Bethe free energy with the messages of the mean-field nodes as fixed
unary potentials. -/
theorem isHybridStationary_iff (hψ : ∀ f a, 0 < ψ f a) (hF : ∀ f a, 0 < bF f a) (hV : ∀ v u, 0 < bV v u) :
    IsHybridStationary s ψ t g bF bV ↔
      IsStationary (withUnary s) (unaryTables ψ (nodeMessage t g bV)) (unaryTables bF bV) bV := by
  have hψ' : ∀ f a, 0 < unaryTables ψ (nodeMessage t g bV) f a := by
    rintro (f | v) a
    · exact hψ f a
    · exact nodeMessage_pos v _
  have hF' : ∀ f a, 0 < unaryTables bF bV f a := by
    rintro (f | v) a
    · exact hF f a
    · exact hV v _
  rw [isStationary_iff_slope ((sameSupport_iff_of_pos hψ').2 hF') hV]
  constructor
  · intro h dF dV hd
    have hd' : IsTangent s ψ (fun f => dF (.inl f)) dV :=
      ⟨fun f a h0 => absurd h0 (hψ f a).ne', fun f => hd.sum_factor (.inl f), hd.sum_var, fun f => hd.marginal (.inl f)⟩
    rw [betheSlope_withUnary dF fun v a => hd.unary_eq v a]
    exact (hasDerivAt_hybrid hψ hF hV hd').unique (h _ _ hd')
  · intro h dF dV hd
    have hd' : IsTangent (withUnary s) (unaryTables ψ (nodeMessage t g bV)) (unaryTables dF dV) dV := by
      refine ⟨fun f a h0 => absurd h0 (hψ' f a).ne', ?_, hd.sum_var, ?_⟩
      · rintro (f | v)
        · exact hd.sum_factor f
        · exact (sum_unary v (dV v)).trans (hd.sum_var v)
      · rintro (f | v)
        · exact hd.marginal f
        · intro w u
          refine (tableMarginal_unary v (dV v) w u).trans ?_
          obtain ⟨w, hw⟩ := w
          obtain rfl := mem_singleton.1 hw
          rfl
    have h1 := h _ _ hd'
    rw [betheSlope_withUnary _ fun v a => rfl] at h1
    exact (hasDerivAt_hybrid hψ hF hV hd).congr_deriv h1

/-- **The stationary points of the hybrid free energy are the fixed points of the hybrid message passing** (Riegler et al. 2013, Theorem 2), for
positive potentials and on any graph. On the right, belief propagation has a fixed point on the graph with one more factor at each variable, whose
potential is the product of the mean-field messages; these messages are computed from the beliefs of the same fixed point. -/
theorem isHybridStationary_iff_exists_isFixedPoint [∀ v, Nonempty (X v)] (hψ : ∀ f a, 0 < ψ f a) :
    ((∀ f a, 0 < bF f a) ∧ (∀ v u, 0 < bV v u) ∧ LocallyConsistent s bF bV ∧ IsHybridStationary s ψ t g bF bV) ↔
      ∃ toVar toFac, IsFixedPoint (withUnary s) (unaryTables ψ (nodeMessage t g bV)) toVar toFac ∧
        unaryTables bF bV = factorBeliefOf (withUnary s) (unaryTables ψ (nodeMessage t g bV)) toFac ∧ bV = varBeliefOf (withUnary s) toVar := by
  have hψ' : ∀ f a, 0 < unaryTables ψ (nodeMessage t g bV) f a := by
    rintro (f | v) a
    · exact hψ f a
    · exact nodeMessage_pos v _
  rw [← isStationary_iff_exists_isFixedPoint hψ']
  constructor
  · rintro ⟨hF, hV, hb, hst⟩
    refine ⟨?_, hV, locallyConsistent_withUnary hb, (isHybridStationary_iff hψ hF hV).1 hst⟩
    rintro (f | v) a
    · exact hF f a
    · exact hV v _
  · rintro ⟨hF, hV, hb, hst⟩
    have hF0 : ∀ f a, 0 < bF f a := fun f => hF (.inl f)
    exact ⟨hF0, hV, ⟨fun f => hb.sum_factor (.inl f), hb.sum_var, fun f => hb.marginal (.inl f)⟩, (isHybridStationary_iff hψ hF0 hV).2 hst⟩

end Lenticulum
