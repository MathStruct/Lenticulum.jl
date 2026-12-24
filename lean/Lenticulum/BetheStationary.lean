import Lenticulum.BetheTree

/-!
# Fixed points of belief propagation are the stationary points of the Bethe free energy

Vault note: `Bethe Free Energy`, "On a loopy graph" and "The gradient" (Yedidia, Freeman & Weiss 2005).

Any factor graph, with cycles or not, with finitely many variables with finitely many values. The beliefs
`bF f`, `bV v` are free tables, not marginals of one law; they are `LocallyConsistent` when each sums to 1 and
each factor belief has the variable beliefs as its marginals.

* `isStationary_iff_exists_isFixedPoint`: for potentials `> 0`, positive, locally consistent beliefs are a
  stationary point of `betheFreeEnergy` among the locally consistent ones if and only if they are the beliefs
  of a fixed point of belief propagation with positive messages.
* `isStationary_iff_exists_isFixedPoint_of_nonneg`: the same for potentials with zeros, none 0 throughout, with the
  factor beliefs positive exactly where the potentials are and the variable beliefs positive everywhere. The
  latter is needed: the potential `(1, 0)` on one variable has the stationary belief `(1, 0)`.
* `IsFixedPoint.unique`: for potentials `> 0` that fixed point is unique, up to a constant factor on each
  message. With zeros it need not be: a factor that forces two variables to be equal sees only the product of
  their messages.
* `hasDerivAt_betheFreeEnergy_of_isStationary`: the envelope theorem. Along a differentiable family of
  locally consistent beliefs, at a stationary point only the potentials contribute to the derivative.

Nothing is said about whether a sweep converges, or whether a stationary point is a minimum. That a fixed
point exists is in `BetheExistence.lean`.
-/

namespace Lenticulum

open Finset Filter Topology

variable {F V : Type*} [Fintype F] [Fintype V] [DecidableEq F] [DecidableEq V]
  {X : V → Type*} [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)]

/-! ### Locally consistent beliefs -/

/-- The marginal of a table on the scope `A` at the variable `v` of the scope. -/
def tableMarginal {A : Finset V} (b : (∀ v : A, X v) → ℝ) (v : A) (t : X v) : ℝ :=
  ∑ a, if a v = t then b a else 0

/-- Beliefs that sum to 1 and agree on the variables. -/
structure LocallyConsistent (s : F → Finset V) (bF : ∀ f, (∀ v : s f, X v) → ℝ) (bV : ∀ v, X v → ℝ) :
    Prop where
  sum_factor : ∀ f, ∑ a, bF f a = 1
  sum_var : ∀ v, ∑ t, bV v t = 1
  marginal : ∀ f (v : s f) t, tableMarginal (bF f) v t = bV v t

/-- The potentials are nonnegative and the factor beliefs are positive exactly where the potentials are. -/
def SameSupport (s : F → Finset V) (ψ bF : ∀ f, (∀ v : s f, X v) → ℝ) : Prop :=
  ∀ f a, (0 < ψ f a ∧ 0 < bF f a) ∨ (ψ f a = 0 ∧ bF f a = 0)

/-- The directions in which locally consistent beliefs can move: the same equations with 0 for 1, and no
change where a potential is 0. -/
structure IsTangent (s : F → Finset V) (ψ dF : ∀ f, (∀ v : s f, X v) → ℝ) (dV : ∀ v, X v → ℝ) : Prop where
  support : ∀ f a, ψ f a = 0 → dF f a = 0
  sum_factor : ∀ f, ∑ a, dF f a = 0
  sum_var : ∀ v, ∑ t, dV v t = 0
  marginal : ∀ f (v : s f) t, tableMarginal (dF f) v t = dV v t

/-- The Bethe free energy has the derivative 0 along every line of locally consistent beliefs that are 0
where the potentials are. -/
def IsStationary (s : F → Finset V) (ψ : ∀ f, (∀ v : s f, X v) → ℝ) (bF : ∀ f, (∀ v : s f, X v) → ℝ)
    (bV : ∀ v, X v → ℝ) : Prop :=
  ∀ dF dV, IsTangent s ψ dF dV →
    HasDerivAt (fun r : ℝ => betheFreeEnergy s ψ (bF + r • dF) (bV + r • dV)) 0 0

/-! ### Belief propagation -/

/-- A positive fixed point of belief propagation. `toVar f v` is the message from the factor `f` to the
variable `v` and `toFac f v` the one from `v` to `f`; only `v ∈ s f` matters. Each message is given by the
others up to a constant factor, so any normalisation of the messages is allowed. The potentials are not
restricted: a factor with an empty scope and the potential 0 satisfies this vacuously, although its belief cannot be
normalised. The theorems exclude it, by `0 < ψ` or by asking for an entry that is not 0. -/
structure IsFixedPoint (s : F → Finset V) (ψ : ∀ f, (∀ v : s f, X v) → ℝ) (toVar toFac : F → ∀ v, X v → ℝ) :
    Prop where
  toVar_pos : ∀ f, ∀ v ∈ s f, ∀ t, 0 < toVar f v t
  toFac_pos : ∀ f, ∀ v ∈ s f, ∀ t, 0 < toFac f v t
  toFac_eq : ∀ f, ∀ v ∈ s f, ∃ c, ∀ t, toFac f v t = c * ∏ g with v ∈ s g ∧ g ≠ f, toVar g v t
  toVar_eq : ∀ f (v : s f), ∃ c, ∀ t, toVar f v t =
    c * ∑ a : ∀ w : s f, X w, if a v = t then ψ f a * ∏ w with w ≠ v, toFac f w (a w) else 0

/-- A table divided by its sum. -/
noncomputable def normalised {α : Type*} [Fintype α] (b : α → ℝ) (a : α) : ℝ := b a / ∑ a', b a'

/-- The belief of a factor: its potential times the messages into it, normalised. -/
noncomputable def factorBeliefOf (s : F → Finset V) (ψ : ∀ f, (∀ v : s f, X v) → ℝ)
    (toFac : F → ∀ v, X v → ℝ) (f : F) : (∀ v : s f, X v) → ℝ :=
  normalised fun a => ψ f a * ∏ v : s f, toFac f v (a v)

/-- The belief of a variable: the product of the messages into it, normalised. -/
noncomputable def varBeliefOf (s : F → Finset V) (toVar : F → ∀ v, X v → ℝ) (v : V) : X v → ℝ :=
  normalised fun t => ∏ f with v ∈ s f, toVar f v t

/-! ### The derivative of the Bethe free energy -/

variable {s : F → Finset V} {ψ : ∀ f, (∀ v : s f, X v) → ℝ} {bF : ∀ f, (∀ v : s f, X v) → ℝ}
  {bV : ∀ v, X v → ℝ}

/-- The derivative of the Bethe free energy in the beliefs, in the direction `(dF, dV)`. -/
noncomputable def betheSlope (s : F → Finset V) (ψ : ∀ f, (∀ v : s f, X v) → ℝ)
    (bF : ∀ f, (∀ v : s f, X v) → ℝ) (bV : ∀ v, X v → ℝ) (dF : ∀ f, (∀ v : s f, X v) → ℝ)
    (dV : ∀ v, X v → ℝ) : ℝ :=
  ∑ f, ∑ a, dF f a * (Real.log (bF f a) - Real.log (ψ f a) + 1) +
    ∑ v, ∑ t, dV v t * ((1 - (factorDegree s v : ℝ)) * (Real.log (bV v t) + 1))

omit [DecidableEq F] [∀ v, DecidableEq (X v)] in
/-- The derivative when beliefs and potentials move together. An entry of a factor belief is positive, with
a positive potential, or stays 0. -/
theorem hasDerivAt_betheFreeEnergy {ψ : ℝ → ∀ f, (∀ v : s f, X v) → ℝ}
    {bF : ℝ → ∀ f, (∀ v : s f, X v) → ℝ} {bV : ℝ → ∀ v, X v → ℝ} {dψ dF : ∀ f, (∀ v : s f, X v) → ℝ}
    {dV : ∀ v, X v → ℝ} {r : ℝ} (hψ : ∀ f a, HasDerivAt (fun r => ψ r f a) (dψ f a) r)
    (hF : ∀ f a, HasDerivAt (fun r => bF r f a) (dF f a) r)
    (hV : ∀ v t, HasDerivAt (fun r => bV r v t) (dV v t) r)
    (hF0 : ∀ f a, (0 < ψ r f a ∧ 0 < bF r f a) ∨ ∀ᶠ q in 𝓝 r, bF q f a = 0) (hV0 : ∀ v t, 0 < bV r v t) :
    HasDerivAt (fun r => betheFreeEnergy s (ψ r) (bF r) (bV r))
      (betheSlope s (ψ r) (bF r) (bV r) dF dV + ∑ f, ∑ a, bF r f a * -(dψ f a / ψ r f a)) r := by
  have h1 : ∀ f a, HasDerivAt
      (fun r => bF r f a * -Real.log (ψ r f a) - Real.negMulLog (bF r f a))
      (dF f a * (Real.log (bF r f a) - Real.log (ψ r f a) + 1) + bF r f a * -(dψ f a / ψ r f a)) r := by
    intro f a
    rcases hF0 f a with ⟨hp, hb⟩ | h0
    · refine (((hF f a).mul ((hψ f a).log hp.ne').neg).sub
        (HasDerivAt.comp (h₂ := Real.negMulLog) r (Real.hasDerivAt_negMulLog hb.ne') (hF f a))).congr_deriv ?_
      simp only [Pi.neg_apply]
      ring
    · have hd : dF f a = 0 := (hF f a).unique ((hasDerivAt_const r (0 : ℝ)).congr_of_eventuallyEq h0)
      rw [hd, h0.self_of_nhds, zero_mul, zero_mul, add_zero]
      refine (hasDerivAt_const r (0 : ℝ)).congr_of_eventuallyEq ?_
      filter_upwards [h0] with q hq
      simp [hq]
  have h2 : ∀ v, HasDerivAt (fun r => (1 - (factorDegree s v : ℝ)) * -entropy (bV r v))
      ((1 - (factorDegree s v : ℝ)) * -∑ t, (-Real.log (bV r v t) - 1) * dV v t) r := fun v =>
    (HasDerivAt.fun_sum fun t _ =>
      HasDerivAt.comp (h₂ := Real.negMulLog) r
        (Real.hasDerivAt_negMulLog (hV0 v t).ne') (hV v t)).neg.const_mul _
  have h3 := (HasDerivAt.fun_sum fun f (_ : f ∈ univ) => HasDerivAt.fun_sum fun a (_ : a ∈ univ) => h1 f a).add
    (HasDerivAt.fun_sum fun v (_ : v ∈ univ) => h2 v)
  have hfun : (fun r => betheFreeEnergy s (ψ r) (bF r) (bV r)) = fun r =>
      ∑ f, ∑ a, (bF r f a * -Real.log (ψ r f a) - Real.negMulLog (bF r f a)) +
        ∑ v, (1 - (factorDegree s v : ℝ)) * -entropy (bV r v) := by
    funext q
    simp only [betheFreeEnergy, entropy, sum_sub_distrib]
  rw [hfun]
  refine h3.congr_deriv (Eq.symm ?_)
  rw [betheSlope, add_right_comm, ← sum_add_distrib]
  congr 1
  · exact sum_congr rfl fun f _ => by rw [← sum_add_distrib]
  · refine sum_congr rfl fun v _ => ?_
    rw [← sum_neg_distrib, mul_sum]
    exact sum_congr rfl fun t _ => by ring

omit [DecidableEq F] in
/-- The derivative along a line of beliefs. -/
theorem hasDerivAt_line (hF : SameSupport s ψ bF) (hV : ∀ v t, 0 < bV v t)
    {dF : ∀ f, (∀ v : s f, X v) → ℝ} {dV : ∀ v, X v → ℝ} (hd : IsTangent s ψ dF dV) :
    HasDerivAt (fun r : ℝ => betheFreeEnergy s ψ (bF + r • dF) (bV + r • dV)) (betheSlope s ψ bF bV dF dV) 0 := by
  have h := hasDerivAt_betheFreeEnergy (s := s) (ψ := fun _ => ψ) (dψ := fun _ _ => 0)
    (bF := fun r => bF + r • dF) (bV := fun r => bV + r • dV) (dF := dF) (dV := dV) (r := 0)
    (fun f a => hasDerivAt_const _ _)
    (fun f a => by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (dF f a)).const_add (bF f a))
    (fun v t => by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (dV v t)).const_add (bV v t))
    (fun f a => (hF f a).imp (by simp) fun h0 => .of_forall fun q => by simp [h0.2, hd.support f a h0.1])
    (by simpa using hV)
  simpa only [zero_smul, add_zero, zero_div, neg_zero, mul_zero, sum_const_zero] using h

omit [DecidableEq F] in
theorem isStationary_iff_slope (hF : SameSupport s ψ bF) (hV : ∀ v t, 0 < bV v t) :
    IsStationary s ψ bF bV ↔ ∀ dF dV, IsTangent s ψ dF dV → betheSlope s ψ bF bV dF dV = 0 :=
  forall₂_congr fun _ _ => imp_congr_right fun hd =>
    ⟨fun h => (hasDerivAt_line hF hV hd).unique h, fun h => h ▸ hasDerivAt_line hF hV hd⟩

/-! ### Lagrange multipliers -/

omit [Fintype V] in
theorem sum_mul_apply {A : Finset V} (d : (∀ v : A, X v) → ℝ) (v : A) (l : X v → ℝ) :
    ∑ a, d a * l (a v) = ∑ t, tableMarginal d v t * l t := by
  simp only [tableMarginal, sum_mul]
  rw [sum_comm]
  simp [ite_mul]

omit [DecidableEq F] in
theorem sum_edges (g : F → V → ℝ) : ∑ f, ∑ v : s f, g f v = ∑ v, ∑ f with v ∈ s f, g f v := by
  simp only [fun f => sum_coe_sort (s f) (g f)]
  exact sum_comm' (by simp)

/-- The equations of the multipliers: `γ`, `δ` for the sums and `l` for the marginals. -/
structure IsMultiplier (s : F → Finset V) (ψ : ∀ f, (∀ v : s f, X v) → ℝ)
    (bF : ∀ f, (∀ v : s f, X v) → ℝ) (bV : ∀ v, X v → ℝ) (γ : F → ℝ) (δ : V → ℝ) (l : F → ∀ v, X v → ℝ) :
    Prop where
  factor : ∀ f a, ψ f a ≠ 0 → Real.log (bF f a) - Real.log (ψ f a) + 1 = γ f + ∑ v : s f, l f v (a v)
  var : ∀ v t, (1 - (factorDegree s v : ℝ)) * (Real.log (bV v t) + 1) = δ v - ∑ f with v ∈ s f, l f v t

omit [DecidableEq F] in
/-- Summation by parts over the edges. -/
theorem sum_multipliers (γ : F → ℝ) (δ : V → ℝ) (l : F → ∀ v, X v → ℝ) (dF : ∀ f, (∀ v : s f, X v) → ℝ)
    (dV : ∀ v, X v → ℝ) :
    ∑ f, ∑ a, dF f a * (γ f + ∑ v : s f, l f v (a v)) +
        ∑ v, ∑ t, dV v t * (δ v - ∑ f with v ∈ s f, l f v t) =
      ∑ f, γ f * ∑ a, dF f a + ∑ v, δ v * ∑ t, dV v t +
        ∑ f, ∑ v : s f, ∑ t, l f v t * (tableMarginal (dF f) v t - dV v t) := by
  have h1 : ∀ f, ∑ a, dF f a * (γ f + ∑ v : s f, l f v (a v)) =
      γ f * ∑ a, dF f a + ∑ v : s f, ∑ t, l f v t * tableMarginal (dF f) v t := by
    intro f
    simp only [mul_add, sum_add_distrib, mul_sum]
    congr 1
    · exact sum_congr rfl fun a _ => mul_comm _ _
    · rw [sum_comm]
      refine sum_congr rfl fun v _ => ?_
      rw [sum_mul_apply]
      exact sum_congr rfl fun t _ => mul_comm _ _
  have h2 : ∑ v, ∑ t, dV v t * ∑ f with v ∈ s f, l f v t =
      ∑ f, ∑ v : s f, ∑ t, l f v t * dV v t := by
    rw [sum_edges fun f v => ∑ t, l f v t * dV v t]
    refine sum_congr rfl fun v _ => ?_
    rw [sum_comm]
    refine sum_congr rfl fun t _ => ?_
    rw [mul_sum]
    exact sum_congr rfl fun f _ => mul_comm _ _
  have h3 : ∑ v, ∑ t, dV v t * δ v = ∑ v, δ v * ∑ t, dV v t :=
    sum_congr rfl fun v _ => by rw [← sum_mul, mul_comm]
  simp only [h1, mul_sub, sum_sub_distrib, sum_add_distrib, h2, h3]
  ring

omit [DecidableEq F] in
theorem IsMultiplier.slope_eq_zero {γ : F → ℝ} {δ : V → ℝ} {l : F → ∀ v, X v → ℝ}
    (h : IsMultiplier s ψ bF bV γ δ l) {dF : ∀ f, (∀ v : s f, X v) → ℝ} {dV : ∀ v, X v → ℝ}
    (hd : IsTangent s ψ dF dV) : betheSlope s ψ bF bV dF dV = 0 := by
  have h1 : ∀ f a, dF f a * (Real.log (bF f a) - Real.log (ψ f a) + 1) =
      dF f a * (γ f + ∑ v : s f, l f v (a v)) := by
    intro f a
    by_cases h0 : ψ f a = 0
    · rw [hd.support f a h0, zero_mul, zero_mul]
    · rw [h.factor f a h0]
  simp only [betheSlope, h1, h.var]
  rw [sum_multipliers]
  simp [hd.sum_factor, hd.sum_var, hd.marginal]

/-- The linear equations of `IsTangent`, one functional for each. -/
noncomputable def constraint (s : F → Finset V) (ψ : ∀ f, (∀ v : s f, X v) → ℝ) :
    F ⊕ V ⊕ (Σ f, Σ v : s f, X v) ⊕ (Σ f, ∀ v : s f, X v) → ((∀ f, (∀ v : s f, X v) → ℝ) × (∀ v, X v → ℝ)) →ₗ[ℝ] ℝ
  | .inl f =>
    { toFun := fun d => ∑ a, d.1 f a
      map_add' := fun _ _ => by simp [sum_add_distrib]
      map_smul' := fun _ _ => by simp [mul_sum] }
  | .inr (.inl v) =>
    { toFun := fun d => ∑ t, d.2 v t
      map_add' := fun _ _ => by simp [sum_add_distrib]
      map_smul' := fun _ _ => by simp [mul_sum] }
  | .inr (.inr (.inl e)) =>
    { toFun := fun d => tableMarginal (d.1 e.1) e.2.1 e.2.2 - d.2 e.2.1 e.2.2
      map_add' := fun _ _ => by
        simp only [tableMarginal, Prod.fst_add, Prod.snd_add, Pi.add_apply, ite_add_zero, sum_add_distrib]
        ring
      map_smul' := fun _ _ => by simp [tableMarginal, mul_sum, mul_sub] }
  | .inr (.inr (.inr e)) =>
    { toFun := fun d => if ψ e.1 e.2 = 0 then d.1 e.1 e.2 else 0
      map_add' := fun _ _ => by split_ifs <;> simp
      map_smul' := fun _ _ => by split_ifs <;> simp }

omit [DecidableEq F] in
theorem exists_isMultiplier (h : ∀ dF dV, IsTangent s ψ dF dV → betheSlope s ψ bF bV dF dV = 0) :
    ∃ γ δ l, IsMultiplier s ψ bF bV γ δ l := by
  let K : ((∀ f, (∀ v : s f, X v) → ℝ) × (∀ v, X v → ℝ)) →ₗ[ℝ] ℝ :=
    { toFun := fun d => betheSlope s ψ bF bV d.1 d.2
      map_add' := fun _ _ => by simp only [betheSlope, Prod.fst_add, Prod.snd_add, Pi.add_apply, add_mul,
                                  sum_add_distrib]; ring
      map_smul' := fun _ _ => by simp [betheSlope, mul_sum, mul_add, mul_assoc] }
  have hK : K ∈ Submodule.span ℝ (Set.range (constraint s ψ)) := by
    refine mem_span_of_iInf_ker_le_ker fun d hd => ?_
    rw [Submodule.mem_iInf] at hd
    refine h d.1 d.2 ⟨fun f a h0 => ?_, fun f => hd (.inl f), fun v => hd (.inr (.inl v)),
      fun f v t => sub_eq_zero.mp (hd (.inr (.inr (.inl ⟨f, v, t⟩))))⟩
    have h1 : (if ψ f a = 0 then d.1 f a else 0) = 0 := hd (.inr (.inr (.inr ⟨f, a⟩)))
    rwa [ite_eq_left h0] at h1
  obtain ⟨c, hc⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).mp hK
  set γ : F → ℝ := fun f => c (.inl f)
  set δ : V → ℝ := fun v => c (.inr (.inl v))
  set l : F → ∀ v, X v → ℝ := fun f v t => if h : v ∈ s f then c (.inr (.inr (.inl ⟨f, ⟨v, h⟩, t⟩))) else 0
  have hl : ∀ f (v : s f) t, l f v t = c (.inr (.inr (.inl ⟨f, v, t⟩))) := fun f v t => by simp [l]
  have key : ∀ dF dV, (∀ f a, ψ f a = 0 → dF f a = 0) → betheSlope s ψ bF bV dF dV =
      ∑ f, ∑ a, dF f a * (γ f + ∑ v : s f, l f v (a v)) +
        ∑ v, ∑ t, dV v t * (δ v - ∑ f with v ∈ s f, l f v t) := by
    intro dF dV hsupp
    rw [sum_multipliers]
    have h0 : ∑ f, ∑ a, c (.inr (.inr (.inr ⟨f, a⟩))) * (if ψ f a = 0 then dF f a else 0) = 0 :=
      sum_eq_zero fun f _ => sum_eq_zero fun a _ => by
        split_ifs with h0
        · rw [hsupp f a h0, mul_zero]
        · rw [mul_zero]
    have := (LinearMap.congr_fun hc (dF, dV)).symm
    rw [LinearMap.sum_apply] at this
    simp only [Fintype.sum_sum_type, Fintype.sum_sigma] at this
    simp only [hl, add_assoc]
    have e : betheSlope s ψ bF bV dF dV = ∑ f, c (.inl f) * ∑ a, dF f a +
        (∑ v, c (.inr (.inl v)) * ∑ t, dV v t +
          (∑ f, ∑ v : s f, ∑ t, c (.inr (.inr (.inl ⟨f, v, t⟩))) * (tableMarginal (dF f) v t - dV v t) +
            ∑ f, ∑ a, c (.inr (.inr (.inr ⟨f, a⟩))) * (if ψ f a = 0 then dF f a else 0))) := this
    rw [e, h0, add_zero]
  -- the gap itself is a direction, and along it the two sides differ by the sum of its squares
  set eF : ∀ f, (∀ v : s f, X v) → ℝ := fun f a => if ψ f a = 0 then 0 else
    (Real.log (bF f a) - Real.log (ψ f a) + 1) - (γ f + ∑ v : s f, l f v (a v)) with heF
  set eV : ∀ v, X v → ℝ := fun v t => (1 - (factorDegree s v : ℝ)) * (Real.log (bV v t) + 1) -
    (δ v - ∑ f with v ∈ s f, l f v t) with heV
  have h0 : ∑ f, ∑ a, eF f a * eF f a + ∑ v, ∑ t, eV v t * eV v t = 0 := by
    have := key eF eV fun f a h0 => by simp [heF, h0]
    rw [betheSlope] at this
    have e1 : ∑ f, ∑ a, eF f a * eF f a = ∑ f, ∑ a, eF f a * (Real.log (bF f a) - Real.log (ψ f a) + 1) -
        ∑ f, ∑ a, eF f a * (γ f + ∑ v : s f, l f v (a v)) := by
      simp only [← sum_sub_distrib, ← mul_sub]
      refine sum_congr rfl fun f _ => sum_congr rfl fun a _ => ?_
      by_cases h0 : ψ f a = 0 <;> simp [heF, h0]
    have e2 : ∑ v, ∑ t, eV v t * eV v t =
        ∑ v, ∑ t, eV v t * ((1 - (factorDegree s v : ℝ)) * (Real.log (bV v t) + 1)) -
        ∑ v, ∑ t, eV v t * (δ v - ∑ f with v ∈ s f, l f v t) := by
      simp only [← sum_sub_distrib, ← mul_sub]; rfl
    linarith
  have hF0 : ∀ f, 0 ≤ ∑ a, eF f a * eF f a := fun f => sum_nonneg fun a _ => mul_self_nonneg _
  have hV0 : ∀ v, 0 ≤ ∑ t, eV v t * eV v t := fun v => sum_nonneg fun t _ => mul_self_nonneg _
  have h1 := (add_eq_zero_iff_of_nonneg (sum_nonneg fun f _ => hF0 f) (sum_nonneg fun v _ => hV0 v)).mp h0
  refine ⟨γ, δ, l, fun f a h0 => ?_, fun v t => ?_⟩
  · have h2 := (sum_eq_zero_iff_of_nonneg fun f _ => hF0 f).mp h1.1 f (mem_univ f)
    have h3 := mul_self_eq_zero.mp
      ((sum_eq_zero_iff_of_nonneg fun a _ => mul_self_nonneg _).mp h2 a (mem_univ a))
    simp only [heF, ite_eq_right h0] at h3
    exact sub_eq_zero.mp h3
  · have h2 := (sum_eq_zero_iff_of_nonneg fun v _ => hV0 v).mp h1.2 v (mem_univ v)
    exact sub_eq_zero.mp (mul_self_eq_zero.mp
      ((sum_eq_zero_iff_of_nonneg fun t _ => mul_self_nonneg _).mp h2 t (mem_univ t)))

/-! ### Multipliers and messages -/

theorem eq_normalised {α : Type*} [Fintype α] {b m : α → ℝ} {c : ℝ} (h : ∀ a, b a = c * m a)
    (h1 : ∑ a, b a = 1) : b = normalised m := by
  have h2 : c * ∑ a, m a = 1 := by rw [mul_sum, ← h1]; exact sum_congr rfl fun a _ => (h a).symm
  have h3 : ∑ a, m a ≠ 0 := right_ne_zero_of_mul_eq_one h2
  funext a
  rw [normalised, eq_div_iff h3, h]
  linear_combination m a * h2

theorem sum_normalised {α : Type*} [Fintype α] [Nonempty α] {m : α → ℝ} (h : ∀ a, 0 < m a) :
    ∑ a, normalised m a = 1 := by
  simp only [normalised, ← sum_div]
  exact div_self (sum_pos (fun a _ => h a) univ_nonempty).ne'

theorem normalised_pos {α : Type*} [Fintype α] {m : α → ℝ} (h : ∀ a, 0 < m a) (a : α) :
    0 < normalised m a := div_pos (h a) (sum_pos (fun a _ => h a) ⟨a, mem_univ a⟩)

omit [Fintype V] [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)] in
theorem prod_at_split (m : F → ∀ v, X v → ℝ) {f : F} {v : V} (hv : v ∈ s f) (t : X v) :
    ∏ g with v ∈ s g, m g v t = m f v t * ∏ g with v ∈ s g ∧ g ≠ f, m g v t := by
  rw [← mul_prod_erase _ _ (mem_filter.mpr ⟨mem_univ f, hv⟩)]
  congr 2
  ext g
  simp [and_comm]

omit [Fintype V] in
/-- A factor's message table summed with the value of `v` held: the incoming message comes out. -/
theorem tableMarginal_messages {A : Finset V} (φ : (∀ v : A, X v) → ℝ) (m : ∀ v : A, X v → ℝ) (v : A)
    (t : X v) :
    tableMarginal (fun a => φ a * ∏ w, m w (a w)) v t =
      m v t * ∑ a : ∀ w : A, X w, if a v = t then φ a * ∏ w with w ≠ v, m w (a w) else 0 := by
  rw [tableMarginal, mul_sum]
  refine sum_congr rfl fun a _ => ?_
  split_ifs with h
  · rw [← mul_prod_erase univ _ (mem_univ v), h, filter_ne' univ v]
    ring
  · simp

omit [Fintype V] in
/-- The messages of a stationary point. -/
theorem IsMultiplier.exists_isFixedPoint {γ : F → ℝ} {δ : V → ℝ} {l : F → ∀ v, X v → ℝ}
    (h : IsMultiplier s ψ bF bV γ δ l) (hF : SameSupport s ψ bF)
    (hV : ∀ v t, 0 < bV v t) (hb : LocallyConsistent s bF bV) :
    ∃ toVar toFac, IsFixedPoint s ψ toVar toFac ∧ bF = factorBeliefOf s ψ toFac ∧
      bV = varBeliefOf s toVar := by
  set toFac : F → ∀ v, X v → ℝ := fun f v t => Real.exp (l f v t) with htoFac
  set toVar : F → ∀ v, X v → ℝ := fun f v t => bV v t / toFac f v t with htoVar
  have hfac0 : ∀ f v t, 0 < toFac f v t := fun f v t => Real.exp_pos _
  have hbF : ∀ f a, bF f a = Real.exp (γ f - 1) * (ψ f a * ∏ v : s f, toFac f v (a v)) := by
    intro f a
    rcases hF f a with ⟨hp, hb0⟩ | ⟨hp, hb0⟩
    swap
    · rw [hp, hb0, zero_mul, mul_zero]
    rw [← Real.exp_log hb0, ← Real.exp_log hp, ← Real.exp_sum, ← Real.exp_add, ← Real.exp_add]
    congr 1
    linarith [h.factor f a hp.ne']
  have hbV : ∀ v t, ∏ f with v ∈ s f, toVar f v t =
      Real.exp ((1 - (factorDegree s v : ℝ)) - δ v) * bV v t := by
    intro v t
    simp only [htoVar, prod_div_distrib, prod_const, htoFac, ← Real.exp_sum]
    change bV v t ^ factorDegree s v / _ = _
    rw [div_eq_iff (Real.exp_pos _).ne']
    nth_rw 1 2 [← Real.exp_log (hV v t)]
    rw [← Real.exp_natCast_mul, ← Real.exp_add, ← Real.exp_add]
    congr 1
    linarith [h.var v t]
  refine ⟨toVar, toFac, ⟨fun f v _ t => div_pos (hV v t) (hfac0 f v t), fun f v _ => hfac0 f v, ?_, ?_⟩, ?_, ?_⟩
  · intro f v hv
    refine ⟨(Real.exp ((1 - (factorDegree s v : ℝ)) - δ v))⁻¹, fun t => ?_⟩
    have h1 := hbV v t
    rw [prod_at_split toVar hv] at h1
    have h2 : toVar f v t * toFac f v t = bV v t := div_mul_cancel₀ _ (hfac0 f v t).ne'
    have h3 : toVar f v t ≠ 0 := (div_pos (hV v t) (hfac0 f v t)).ne'
    rw [eq_inv_mul_iff_mul_eq₀ (Real.exp_pos _).ne']
    refine mul_left_cancel₀ h3 ?_
    rw [h1, ← h2]
    ring
  · intro f v
    refine ⟨Real.exp (γ f - 1), fun t => ?_⟩
    have h1 := hb.marginal f v t
    have h2 : tableMarginal (bF f) v t =
        Real.exp (γ f - 1) * tableMarginal (fun a => ψ f a * ∏ w : s f, toFac f w (a w)) v t := by
      simp only [tableMarginal, hbF, mul_sum, mul_ite, mul_zero]
    rw [h2, tableMarginal_messages (ψ f) (fun w : s f => toFac f w)] at h1
    simp only [htoVar]
    rw [div_eq_iff (hfac0 f v t).ne', ← h1]
    ring
  · funext f
    exact eq_normalised (hbF f) (hb.sum_factor f)
  · funext v
    refine eq_normalised (c := (Real.exp ((1 - (factorDegree s v : ℝ)) - δ v))⁻¹) (fun t => ?_) (hb.sum_var v)
    rw [hbV, inv_mul_cancel_left₀ (Real.exp_pos _).ne']

section FixedPoint

variable {toVar toFac : F → ∀ v, X v → ℝ}

omit [Fintype V] in
theorem IsFixedPoint.prod_toFac_pos (h : IsFixedPoint s ψ toVar toFac) (f : F) (a : ∀ v : s f, X v) :
    0 < ∏ v : s f, toFac f v (a v) := prod_pos fun (v : s f) _ => h.toFac_pos f v v.2 (a v)

omit [Fintype V] in
/-- The sum that normalises a factor belief is positive. -/
theorem IsFixedPoint.sum_weight_pos (h : IsFixedPoint s ψ toVar toFac) (hψ : ∀ f a, 0 ≤ ψ f a)
    (hne : ∀ f, ∃ a, ψ f a ≠ 0) (f : F) : 0 < ∑ a : ∀ v : s f, X v, ψ f a * ∏ v : s f, toFac f v (a v) := by
  obtain ⟨a, ha⟩ := hne f
  exact sum_pos' (fun a _ => mul_nonneg (hψ f a) (h.prod_toFac_pos f a).le)
    ⟨a, mem_univ a, mul_pos ((hψ f a).lt_of_ne' ha) (h.prod_toFac_pos f a)⟩

omit [Fintype V] in
theorem IsFixedPoint.sameSupport (h : IsFixedPoint s ψ toVar toFac) (hψ : ∀ f a, 0 ≤ ψ f a)
    (hne : ∀ f, ∃ a, ψ f a ≠ 0) : SameSupport s ψ (factorBeliefOf s ψ toFac) := by
  intro f a
  rcases (hψ f a).eq_or_lt with h0 | h0
  · exact .inr ⟨h0.symm, by simp [factorBeliefOf, normalised, ← h0]⟩
  · exact .inl ⟨h0, div_pos (mul_pos h0 (h.prod_toFac_pos f a)) (h.sum_weight_pos hψ hne f)⟩

omit [Fintype V] in
theorem IsFixedPoint.varBeliefOf_pos (h : IsFixedPoint s ψ toVar toFac) (v : V) (t : X v) :
    0 < varBeliefOf s toVar v t :=
  normalised_pos (fun t => prod_pos fun f hf => h.toVar_pos f v (mem_filter.mp hf).2 t) t

omit [Fintype V] in
/-- On an edge the two messages multiply to the belief of the variable, up to a constant. -/
theorem IsFixedPoint.exists_mul_eq [∀ v, Nonempty (X v)] (h : IsFixedPoint s ψ toVar toFac) {f : F} {v : V}
    (hv : v ∈ s f) : ∃ c, 0 < c ∧ ∀ t, toVar f v t * toFac f v t = c * varBeliefOf s toVar v t := by
  obtain ⟨c, hc⟩ := h.toFac_eq f v hv
  set Z := ∑ t, ∏ g with v ∈ s g, toVar g v t with hZ
  have hZ0 : 0 < Z :=
    sum_pos (fun t _ => prod_pos fun g hg => h.toVar_pos g v (mem_filter.mp hg).2 t) univ_nonempty
  have h1 : ∀ t, toVar f v t * toFac f v t = c * Z * varBeliefOf s toVar v t := by
    intro t
    rw [varBeliefOf, normalised, ← hZ, prod_at_split toVar hv, hc]
    field_simp
  refine ⟨c * Z, ?_, h1⟩
  obtain ⟨t⟩ := ‹∀ v, Nonempty (X v)› v
  have h2 := mul_pos (h.toVar_pos f v hv t) (h.toFac_pos f v hv t)
  rw [h1] at h2
  exact pos_of_mul_pos_left h2 (h.varBeliefOf_pos v t).le

omit [Fintype V] in
theorem IsFixedPoint.locallyConsistent [∀ v, Nonempty (X v)] (h : IsFixedPoint s ψ toVar toFac)
    (hψ : ∀ f a, 0 ≤ ψ f a) (hne : ∀ f, ∃ a, ψ f a ≠ 0) :
    LocallyConsistent s (factorBeliefOf s ψ toFac) (varBeliefOf s toVar) := by
  have hF : ∀ f, ∑ a, factorBeliefOf s ψ toFac f a = 1 := fun f => by
    simp only [factorBeliefOf, normalised, ← sum_div]
    exact div_self (h.sum_weight_pos hψ hne f).ne'
  have hV : ∀ v, ∑ t, varBeliefOf s toVar v t = 1 := fun v =>
    sum_normalised fun t => prod_pos fun f hf => h.toVar_pos f v (mem_filter.mp hf).2 t
  refine ⟨hF, hV, fun f v t => ?_⟩
  obtain ⟨c, hc⟩ := h.toVar_eq f v
  obtain ⟨k, -, hk⟩ := h.exists_mul_eq v.2
  set S : X v → ℝ := fun t =>
    ∑ a : ∀ w : s f, X w, if a v = t then ψ f a * ∏ w with w ≠ v, toFac f w (a w) else 0
  have hc0 : c ≠ 0 := by
    rintro rfl
    have := h.toVar_pos f v v.2 t
    simp [hc] at this
  set Z := ∑ a : ∀ w : s f, X w, ψ f a * ∏ w : s f, toFac f w (a w) with hZ
  -- both tables are multiples of `toVar * toFac` and sum to 1
  have h1 : ∀ t, tableMarginal (factorBeliefOf s ψ toFac f) v t = k / (c * Z) * varBeliefOf s toVar v t := by
    intro t
    have e1 : tableMarginal (factorBeliefOf s ψ toFac f) v t =
        tableMarginal (fun a => ψ f a * ∏ w : s f, toFac f w (a w)) v t / Z := by
      simp only [tableMarginal, factorBeliefOf, normalised, sum_div, ← hZ, ite_div, zero_div]
    rw [e1, tableMarginal_messages (ψ f) (fun w : s f => toFac f w)]
    change toFac f v t * S t / Z = _
    have e2 : S t = toVar f v t / c := by rw [hc t]; field_simp; rfl
    rw [e2, div_mul_eq_mul_div, ← hk]
    field_simp
  have h2 : ∑ t, tableMarginal (factorBeliefOf s ψ toFac f) v t = 1 := by
    have := sum_mul_apply (factorBeliefOf s ψ toFac f) v fun _ => 1
    simpa [hF] using this.symm
  have h3 : k / (c * Z) = 1 := by
    simp only [h1, ← mul_sum, hV, mul_one] at h2
    exact h2
  rw [h1, h3, one_mul]

omit [Fintype V] in
theorem IsFixedPoint.isMultiplier [∀ v, Nonempty (X v)] (h : IsFixedPoint s ψ toVar toFac)
    (hψ : ∀ f a, 0 ≤ ψ f a) (hne : ∀ f, ∃ a, ψ f a ≠ 0) :
    ∃ γ δ, IsMultiplier s ψ (factorBeliefOf s ψ toFac) (varBeliefOf s toVar) γ δ
      fun f v t => Real.log (toFac f v t) := by
  have hk : ∀ f v, ∃ k, v ∈ s f → 0 < k ∧ ∀ t, toVar f v t * toFac f v t = k * varBeliefOf s toVar v t := by
    intro f v
    by_cases hv : v ∈ s f
    · obtain ⟨k, hk⟩ := h.exists_mul_eq hv
      exact ⟨k, fun _ => hk⟩
    · exact ⟨0, fun h => absurd h hv⟩
  choose k hk using hk
  refine ⟨fun f => 1 - Real.log (∑ a : ∀ w : s f, X w, ψ f a * ∏ w : s f, toFac f w (a w)),
    fun v => (1 - (factorDegree s v : ℝ)) + ∑ f with v ∈ s f, Real.log (k f v) -
      Real.log (∑ t, ∏ g with v ∈ s g, toVar g v t), fun f a h0 => ?_, fun v t => ?_⟩
  · have hm := h.prod_toFac_pos f a
    rw [factorBeliefOf, normalised, Real.log_div (mul_ne_zero h0 hm.ne') (h.sum_weight_pos hψ hne f).ne',
      Real.log_mul h0 hm.ne', Real.log_prod fun (v : s f) _ => (h.toFac_pos f v v.2 (a v)).ne']
    ring
  · have hm : ∀ t, 0 < ∏ g with v ∈ s g, toVar g v t := fun t =>
      prod_pos fun g hg => h.toVar_pos g v (mem_filter.mp hg).2 t
    have h1 : Real.log (varBeliefOf s toVar v t) =
        ∑ g with v ∈ s g, Real.log (toVar g v t) - Real.log (∑ t, ∏ g with v ∈ s g, toVar g v t) := by
      rw [varBeliefOf, normalised, Real.log_div (hm t).ne' (sum_pos (fun t _ => hm t) ⟨t, mem_univ t⟩).ne',
        Real.log_prod fun g hg => (h.toVar_pos g v (mem_filter.mp hg).2 t).ne']
    have h2 : ∑ f with v ∈ s f, Real.log (toFac f v t) =
        ∑ f with v ∈ s f, Real.log (k f v) + factorDegree s v * Real.log (varBeliefOf s toVar v t) -
          ∑ f with v ∈ s f, Real.log (toVar f v t) := by
      rw [factorDegree, ← nsmul_eq_mul, ← sum_const, ← sum_add_distrib, ← sum_sub_distrib]
      refine sum_congr rfl fun f hf => ?_
      have hv := (mem_filter.mp hf).2
      have h3 := congrArg Real.log ((hk f v hv).2 t)
      rw [Real.log_mul (h.toVar_pos f v hv t).ne' (h.toFac_pos f v hv t).ne',
        Real.log_mul (hk f v hv).1.ne' (h.varBeliefOf_pos v t).ne'] at h3
      linarith
    rw [h2]
    linarith

omit [Fintype V] in
/-- The factor beliefs determine the messages into the factors up to a constant on each. -/
theorem IsFixedPoint.toFac_unique [∀ v, Nonempty (X v)] {toVar' toFac' : F → ∀ v, X v → ℝ}
    (h : IsFixedPoint s ψ toVar toFac) (h' : IsFixedPoint s ψ toVar' toFac') (hψ : ∀ f a, 0 < ψ f a)
    (hF : factorBeliefOf s ψ toFac = factorBeliefOf s ψ toFac') {f : F} {v : V} (hv : v ∈ s f) :
    ∃ c, 0 < c ∧ ∀ t, toFac' f v t = c * toFac f v t := by
  classical
  let a₀ : ∀ w : s f, X w := fun w => Classical.arbitrary _
  let u : s f := ⟨v, hv⟩
  have hpos : ∀ {tV tF : F → ∀ v, X v → ℝ}, IsFixedPoint s ψ tV tF →
      0 < ∑ a : ∀ w : s f, X w, ψ f a * ∏ w : s f, tF f w (a w) := fun hh =>
    sum_pos (fun a _ => mul_pos (hψ f a) (prod_pos fun (v : s f) _ => hh.toFac_pos f v v.2 (a v))) ⟨a₀, mem_univ _⟩
  have hsplit : ∀ (tF : F → ∀ v, X v → ℝ) t, ∏ w : s f, tF f w (Function.update a₀ u t w) =
      tF f v t * ∏ w ∈ univ.erase u, tF f w (a₀ w) := by
    intro tF t
    rw [← mul_prod_erase _ _ (mem_univ u), Function.update_self]
    congr 1
    exact prod_congr rfl fun w hw => by rw [Function.update_of_ne (ne_of_mem_erase hw)]
  have hP : ∀ {tV tF : F → ∀ v, X v → ℝ}, IsFixedPoint s ψ tV tF →
      0 < ∏ w ∈ univ.erase u, tF f w (a₀ w) := fun hh => prod_pos fun w _ => hh.toFac_pos f w w.2 _
  have hZ := hpos h
  have hZ' := hpos h'
  have hQ := hP h
  have hQ' := hP h'
  refine ⟨_, div_pos (mul_pos hZ' hQ) (mul_pos hZ hQ'), fun t => ?_⟩
  have h1 := congrFun (congrFun hF f) (Function.update a₀ u t)
  simp only [factorBeliefOf, normalised] at h1
  rw [div_eq_div_iff hZ.ne' hZ'.ne', hsplit, hsplit] at h1
  rw [div_mul_eq_mul_div, eq_div_iff (mul_pos hZ hQ').ne']
  refine mul_left_cancel₀ (hψ f (Function.update a₀ u t)).ne' ?_
  linear_combination -h1

omit [Fintype V] in
/-- **The beliefs determine the fixed point**, up to a constant factor on each message. -/
theorem IsFixedPoint.unique [∀ v, Nonempty (X v)] {toVar' toFac' : F → ∀ v, X v → ℝ}
    (h : IsFixedPoint s ψ toVar toFac) (h' : IsFixedPoint s ψ toVar' toFac') (hψ : ∀ f a, 0 < ψ f a)
    (hF : factorBeliefOf s ψ toFac = factorBeliefOf s ψ toFac')
    (hV : varBeliefOf s toVar = varBeliefOf s toVar') {f : F} {v : V} (hv : v ∈ s f) :
    (∃ c, 0 < c ∧ ∀ t, toFac' f v t = c * toFac f v t) ∧ ∃ c, 0 < c ∧ ∀ t, toVar' f v t = c * toVar f v t := by
  obtain ⟨c, hc, h1⟩ := h.toFac_unique h' hψ hF hv
  refine ⟨⟨c, hc, h1⟩, ?_⟩
  obtain ⟨k, hk, h2⟩ := h.exists_mul_eq hv
  obtain ⟨k', hk', h3⟩ := h'.exists_mul_eq hv
  refine ⟨k' / (k * c), by positivity, fun t => ?_⟩
  have h4 := h2 t
  have h5 := h3 t
  rw [← hV, h1] at h5
  have h6 := (h.toFac_pos f v hv t).ne'
  rw [div_mul_eq_mul_div, eq_div_iff (by positivity)]
  refine mul_right_cancel₀ h6 ?_
  linear_combination k * h5 - k' * h4

end FixedPoint

/-! ### The theorems -/

/-- **Fixed points of belief propagation are the stationary points of the Bethe free energy**, for potentials
that may be 0 in some entries: variable beliefs positive, factor beliefs positive where the potentials are. -/
theorem isStationary_iff_exists_isFixedPoint_of_nonneg [∀ v, Nonempty (X v)] (hψ : ∀ f a, 0 ≤ ψ f a)
    (hne : ∀ f, ∃ a, ψ f a ≠ 0) :
    (SameSupport s ψ bF ∧ (∀ v t, 0 < bV v t) ∧ LocallyConsistent s bF bV ∧ IsStationary s ψ bF bV) ↔
      ∃ toVar toFac, IsFixedPoint s ψ toVar toFac ∧ bF = factorBeliefOf s ψ toFac ∧
        bV = varBeliefOf s toVar := by
  constructor
  · rintro ⟨hF, hV, hb, hst⟩
    obtain ⟨γ, δ, l, h⟩ := exists_isMultiplier ((isStationary_iff_slope hF hV).mp hst)
    exact h.exists_isFixedPoint hF hV hb
  · rintro ⟨toVar, toFac, h, rfl, rfl⟩
    obtain ⟨γ, δ, hm⟩ := h.isMultiplier hψ hne
    exact ⟨h.sameSupport hψ hne, h.varBeliefOf_pos, h.locallyConsistent hψ hne,
      (isStationary_iff_slope (h.sameSupport hψ hne) h.varBeliefOf_pos).mpr
        fun _ _ hd => hm.slope_eq_zero hd⟩

omit [Fintype F] [Fintype V] [DecidableEq F] [DecidableEq V] [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)] in
theorem sameSupport_iff_of_pos (hψ : ∀ f a, 0 < ψ f a) : SameSupport s ψ bF ↔ ∀ f a, 0 < bF f a :=
  forall₂_congr fun f a => by simp [hψ f a, (hψ f a).ne']

/-- **Fixed points of belief propagation are the interior stationary points of the Bethe free energy**
(Yedidia, Freeman & Weiss 2005), on any factor graph with positive potentials. -/
theorem isStationary_iff_exists_isFixedPoint [∀ v, Nonempty (X v)] (hψ : ∀ f a, 0 < ψ f a) :
    ((∀ f a, 0 < bF f a) ∧ (∀ v t, 0 < bV v t) ∧ LocallyConsistent s bF bV ∧ IsStationary s ψ bF bV) ↔
      ∃ toVar toFac, IsFixedPoint s ψ toVar toFac ∧ bF = factorBeliefOf s ψ toFac ∧
        bV = varBeliefOf s toVar := by
  rw [← sameSupport_iff_of_pos hψ]
  exact isStationary_iff_exists_isFixedPoint_of_nonneg (fun f a => (hψ f a).le)
    fun f => ⟨fun _ => Classical.arbitrary _, (hψ f _).ne'⟩

omit [DecidableEq F] in
/-- **The envelope theorem.** For locally consistent beliefs that depend differentiably on a parameter and
are stationary at `r`, the derivative of the Bethe free energy is that of the energies at fixed beliefs. -/
theorem hasDerivAt_betheFreeEnergy_of_isStationary {ψ : ℝ → ∀ f, (∀ v : s f, X v) → ℝ}
    {bF : ℝ → ∀ f, (∀ v : s f, X v) → ℝ} {bV : ℝ → ∀ v, X v → ℝ} {dψ dF : ∀ f, (∀ v : s f, X v) → ℝ}
    {dV : ∀ v, X v → ℝ} {r : ℝ} (hψ : ∀ f a, HasDerivAt (fun r => ψ r f a) (dψ f a) r)
    (hF : ∀ f a, HasDerivAt (fun r => bF r f a) (dF f a) r)
    (hV : ∀ v t, HasDerivAt (fun r => bV r v t) (dV v t) r)
    (hF0 : ∀ f a, (0 < ψ r f a ∧ 0 < bF r f a) ∨ (ψ r f a = 0 ∧ ∀ᶠ q in 𝓝 r, bF q f a = 0))
    (hV0 : ∀ v t, 0 < bV r v t) (hb : ∀ᶠ q in 𝓝 r, LocallyConsistent s (bF q) (bV q)) (hst : IsStationary s (ψ r) (bF r) (bV r)) :
    HasDerivAt (fun r => betheFreeEnergy s (ψ r) (bF r) (bV r))
      (∑ f, ∑ a, bF r f a * -(dψ f a / ψ r f a)) r := by
  have hconst : ∀ {g : ℝ → ℝ} {g' c : ℝ}, HasDerivAt g g' r → (∀ᶠ q in 𝓝 r, g q = c) → g' = 0 :=
    fun h h0 => h.unique ((hasDerivAt_const r _).congr_of_eventuallyEq h0)
  have hd : IsTangent s (ψ r) dF dV := by
    refine ⟨fun f a h0 => ?_, fun f => ?_, fun v => ?_, fun f v t => ?_⟩
    · exact hconst (hF f a) ((hF0 f a).resolve_left fun h => h.1.ne' h0).2
    · exact hconst (HasDerivAt.fun_sum fun a (_ : a ∈ univ) => hF f a) (hb.mono fun q h => h.sum_factor f)
    · exact hconst (HasDerivAt.fun_sum fun t (_ : t ∈ univ) => hV v t) (hb.mono fun q h => h.sum_var v)
    · have h : HasDerivAt (fun r => tableMarginal (bF r f) v t) (tableMarginal (dF f) v t) r := by
        refine HasDerivAt.fun_sum fun a _ => ?_
        split_ifs
        · exact hF f a
        · exact hasDerivAt_const _ _
      exact h.unique ((hV v t).congr_of_eventuallyEq (hb.mono fun q h => h.marginal f v t))
  have h := hasDerivAt_betheFreeEnergy hψ hF hV (fun f a => (hF0 f a).imp_right And.right) hV0
  have hs : SameSupport s (ψ r) (bF r) := fun f a =>
    (hF0 f a).imp_right fun h => ⟨h.1, h.2.self_of_nhds⟩
  rwa [(isStationary_iff_slope hs hV0).mp hst dF dV hd, zero_add] at h

end Lenticulum
