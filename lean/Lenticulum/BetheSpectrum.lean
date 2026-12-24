import Lenticulum.BetheImplicit
import Lenticulum.BetheTreeFixed

/-!
# A degenerate fixed point is one where the sweep has the eigenvalue 1

`vault/Gaussian Graphs/Bethe Free Energy.md`, "The gradient". Finite discrete variables, potentials `> 0`.

* `messageJacobian`: the derivative of a flooding sweep in the logarithms of the messages
  (`hasDerivAt_log_floodSweep_fst`, `hasDerivAt_log_floodSweep_snd`).
* `HasUnitEigenvector`: it has an eigenvector to the eigenvalue 1, among messages up to a constant factor. In the
  logarithms such a factor is an added constant, and a normalised sweep acts on the messages up to it.
* `not_betheNondegenerate_iff`: at positive, locally consistent beliefs this is so exactly where the second
  derivative of the Bethe free energy is degenerate on the tangent directions.

`messageJacobian` is defined from factor beliefs alone. It is the linearised sweep at messages that induce them, for example at
a fixed point. Beliefs that no messages induce are allowed in `not_betheNondegenerate_iff`, and there it says nothing about a sweep.

A kernel direction `d` of the second derivative has Lagrange multipliers `l`. They are the change of the messages to
the factors, and `dV / bV - l` that of the messages to the variables.
-/

namespace Lenticulum

open Finset Function

variable {F V : Type*} [Fintype F] [Fintype V] [DecidableEq F] [DecidableEq V]
  {X : V → Type*} [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)]
  {s : F → Finset V} {ψ bF : ∀ f, (∀ v : s f, X v) → ℝ} {bV : ∀ v, X v → ℝ}

/-- The derivative of a flooding sweep in the logarithms of the messages, at messages with the factor beliefs `bF`.
The change of the message from `f` to `v` at `t` is the conditional mean, given `x_v = t` under the belief of `f`, of
the sum of the changes at the other variables of `f`. -/
noncomputable def messageJacobian (s : F → Finset V) (bF : ∀ f, (∀ v : s f, X v) → ℝ)
    (d : (F → ∀ v, X v → ℝ) × (F → ∀ v, X v → ℝ)) : (F → ∀ v, X v → ℝ) × (F → ∀ v, X v → ℝ) :=
  (fun f v t => if h : v ∈ s f then
      tableMarginal (fun a => bF f a * ∑ w : s f with w ≠ ⟨v, h⟩, d.2 f w (a w)) ⟨v, h⟩ t /
        tableMarginal (bF f) ⟨v, h⟩ t else 0,
    fun f v t => ∑ g with v ∈ s g ∧ g ≠ f, d.1 g v t)

/-- The message change `d` is constant on every edge: it changes the messages by constant factors only. -/
def IsConstantChange (s : F → Finset V) (d : (F → ∀ v, X v → ℝ) × (F → ∀ v, X v → ℝ)) : Prop :=
  ∀ f, ∀ v ∈ s f, (∃ c, ∀ t, d.1 f v t = c) ∧ ∃ c, ∀ t, d.2 f v t = c

/-- The linearised sweep has the eigenvalue 1 on the messages up to constant factors. -/
def HasUnitEigenvector (s : F → Finset V) (bF : ∀ f, (∀ v : s f, X v) → ℝ) : Prop :=
  ∃ d : (F → ∀ v, X v → ℝ) × (F → ∀ v, X v → ℝ), ¬ IsConstantChange s d ∧
    IsConstantChange s (messageJacobian s bF d - d)

/-! ### It is the derivative -/

/-- Messages multiplied by `exp (r d)`: the logarithms move along `d`. -/
noncomputable def moved (m d : F → ∀ v, X v → ℝ) (r : ℝ) : F → ∀ v, X v → ℝ :=
  fun f v t => m f v t * Real.exp (r * d f v t)

omit [Fintype V] [∀ v, DecidableEq (X v)] [∀ v, Fintype (X v)] [Fintype F] [DecidableEq F] [DecidableEq V] in
theorem hasDerivAt_moved (m d : F → ∀ v, X v → ℝ) (f : F) (v : V) (t : X v) :
    HasDerivAt (fun r => moved m d r f v t) (m f v t * d f v t) 0 := by
  have h := (((hasDerivAt_id (0 : ℝ)).mul_const (d f v t)).exp).const_mul (m f v t)
  simpa [moved] using h

omit [Fintype V] in
theorem hasDerivAt_log_floodSweep_snd {m d : (F → ∀ v, X v → ℝ) × (F → ∀ v, X v → ℝ)}
    (hm : ∀ f, ∀ v ∈ s f, ∀ t, 0 < m.1 f v t) (f : F) (v : V) (t : X v) :
    HasDerivAt (fun r => Real.log ((floodSweep s ψ (moved m.1 d.1 r, moved m.2 d.2 r)).2 f v t))
      ((messageJacobian s bF d).2 f v t) 0 := by
  have h1 : (fun r => Real.log ((floodSweep s ψ (moved m.1 d.1 r, moved m.2 d.2 r)).2 f v t)) = fun r =>
      ∑ g with v ∈ s g ∧ g ≠ f, (Real.log (m.1 g v t) + r * d.1 g v t) := by
    funext r
    simp only [floodSweep, moved]
    rw [Real.log_prod fun g hg => (mul_pos (hm g v (mem_filter.mp hg).2.1 t) (Real.exp_pos _)).ne']
    exact sum_congr rfl fun g hg => by
      rw [Real.log_mul (hm g v (mem_filter.mp hg).2.1 t).ne' (Real.exp_pos _).ne', Real.log_exp]
  rw [h1]
  exact HasDerivAt.fun_sum fun g _ => by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (d.1 g v t)).const_add (Real.log (m.1 g v t))

omit [Fintype V] in
theorem hasDerivAt_log_floodSweep_fst (hψ : ∀ f a, 0 < ψ f a) [∀ v, Nonempty (X v)]
    {m d : (F → ∀ v, X v → ℝ) × (F → ∀ v, X v → ℝ)}
    (hm : ∀ f, ∀ v ∈ s f, ∀ t, 0 < m.2 f v t) (f : F) (v : V) (hv : v ∈ s f) (t : X v) :
    HasDerivAt (fun r => Real.log ((floodSweep s ψ (moved m.1 d.1 r, moved m.2 d.2 r)).1 f v t))
      ((messageJacobian s (factorBeliefOf s ψ m.2) d).1 f v t) 0 := by
  set u : s f := ⟨v, hv⟩ with hu
  let P : (∀ w : s f, X w) → ℝ := fun a => ψ f a * ∏ w : s f with w ≠ u, m.2 f w (a w)
  have hP : ∀ a, 0 < P a := fun a => mul_pos (hψ f a) (prod_pos fun (w : s f) _ => hm f w w.2 _)
  have h1 : ∀ a : ∀ w : s f, X w, HasDerivAt
      (fun r => if a u = t then ψ f a * ∏ w : s f with w ≠ u, moved m.2 d.2 r f w (a w) else 0)
      (if a u = t then P a * ∑ w : s f with w ≠ u, d.2 f w (a w) else 0) 0 := by
    intro a
    split_ifs
    · have h2 : (fun r => ψ f a * ∏ w : s f with w ≠ u, moved m.2 d.2 r f w (a w)) = fun r =>
          P a * Real.exp (r * ∑ w : s f with w ≠ u, d.2 f w (a w)) := by
        funext r
        simp only [moved, prod_mul_distrib, ← Real.exp_sum, mul_sum, P, mul_assoc]
      rw [h2]
      simpa using (((hasDerivAt_id (0 : ℝ)).mul_const (∑ w : s f with w ≠ u, d.2 f w (a w))).exp).const_mul (P a)
    · exact hasDerivAt_const _ _
  have h3 := HasDerivAt.fun_sum fun a (_ : a ∈ univ) => h1 a
  have hpos : 0 < tableMarginal P u t := by
    refine sum_pos' (fun a _ => by split_ifs; exacts [(hP a).le, le_rfl])
      ⟨update (fun _ => Classical.arbitrary _) u t, mem_univ _, ?_⟩
    rw [ite_eq_left (by simp)]
    exact hP _
  have h0 : (∑ a : ∀ w : s f, X w, if a u = t then ψ f a * ∏ w : s f with w ≠ u, moved m.2 d.2 0 f w (a w) else 0) =
      tableMarginal P u t := by simp [moved, tableMarginal, P]
  have h4 := h3.log (by rw [h0]; exact hpos.ne')
  rw [h0] at h4
  have h5 : (fun r => Real.log ((floodSweep s ψ (moved m.1 d.1 r, moved m.2 d.2 r)).1 f v t)) = fun r =>
      Real.log (∑ a : ∀ w : s f, X w, if a u = t then ψ f a * ∏ w : s f with w ≠ u, moved m.2 d.2 r f w (a w)
        else 0) := by
    funext r; simp only [floodSweep, hv, dite_true]; rfl
  rw [h5]
  refine h4.congr_deriv ?_
  -- on `x_v = t` the belief is `P` times a constant
  set S := ∑ a : ∀ w : s f, X w, ψ f a * ∏ w : s f, m.2 f w (a w) with hS
  have hSpos : 0 < S := sum_pos (fun a _ => mul_pos (hψ f a) (prod_pos fun (w : s f) _ => hm f w w.2 _))
    univ_nonempty
  set k := m.2 f v t / S with hk
  have hkpos : 0 < k := div_pos (hm f v hv t) hSpos
  have hb : ∀ a : ∀ w : s f, X w, a u = t → factorBeliefOf s ψ m.2 f a = k * P a := by
    intro a ha
    have e : ∏ w : s f, m.2 f w (a w) = m.2 f v t * ∏ w : s f with w ≠ u, m.2 f w (a w) := by
      rw [← mul_prod_erase univ (fun w : s f => m.2 f w (a w)) (mem_univ u), filter_ne', ha]
    simp only [factorBeliefOf, normalised, ← hS, P, e, hk]
    ring
  have h6 : ∀ g : (∀ w : s f, X w) → ℝ, tableMarginal (fun a => factorBeliefOf s ψ m.2 f a * g a) u t =
      k * ∑ a, if a u = t then P a * g a else 0 := by
    intro g
    rw [tableMarginal, mul_sum]
    refine sum_congr rfl fun a _ => ?_
    split_ifs with ha
    · rw [hb a ha, mul_assoc]
    · rw [mul_zero]
  have h7 : tableMarginal (factorBeliefOf s ψ m.2 f) u t = k * tableMarginal P u t := by
    have := h6 fun _ => 1
    simpa [tableMarginal] using this
  simp only [messageJacobian, hv, dite_true, ← hu]
  rw [h6, h7, mul_div_mul_left _ _ hkpos.ne']

/-! ### Kernel directions and eigenvectors -/

omit [DecidableEq F] in
/-- The equations of the multipliers of a kernel direction of the second derivative. -/
theorem exists_hessian_multiplier {dF : ∀ f, (∀ v : s f, X v) → ℝ} {dV : ∀ v, X v → ℝ} (hψ : ∀ f a, 0 < ψ f a)
    (h : ∀ eF eV, IsTangent s ψ eF eV → betheHessian s bF bV dF eF dV eV = 0) :
    ∃ (γ : F → ℝ) (δ : V → ℝ) (l : F → ∀ v, X v → ℝ),
      (∀ f a, dF f a / bF f a = γ f + ∑ v : s f, l f v (a v)) ∧
      ∀ v t, (1 - (factorDegree s v : ℝ)) * (dV v t / bV v t) = δ v - ∑ f with v ∈ s f, l f v t := by
  -- it is the slope at other beliefs, with the potentials 1
  obtain ⟨γ, δ, l, hl⟩ := exists_isMultiplier (s := s) (ψ := fun _ _ => 1)
    (bF := fun f a => Real.exp (dF f a / bF f a - 1)) (bV := fun v t => Real.exp (dV v t / bV v t - 1))
    fun eF eV he => by
      have := h eF eV ⟨fun f a h0 => absurd h0 (hψ f a).ne', he.sum_factor, he.sum_var, he.marginal⟩
      simpa [betheSlope, betheHessian] using this
  exact ⟨γ, δ, l, fun f a => by simpa using hl.factor f a one_ne_zero, fun v t => by simpa using hl.var v t⟩

omit [DecidableEq F] in
theorem hessian_eq_zero_of_multiplier {dF eF : ∀ f, (∀ v : s f, X v) → ℝ} {dV eV : ∀ v, X v → ℝ}
    {γ : F → ℝ} {δ : V → ℝ} {l : F → ∀ v, X v → ℝ} (hF : ∀ f a, dF f a / bF f a = γ f + ∑ v : s f, l f v (a v))
    (hV : ∀ v t, (1 - (factorDegree s v : ℝ)) * (dV v t / bV v t) = δ v - ∑ f with v ∈ s f, l f v t)
    (he : IsTangent s ψ eF eV) : betheHessian s bF bV dF eF dV eV = 0 := by
  simp only [betheHessian, hF, hV]
  rw [sum_multipliers]
  simp [he.sum_factor, he.sum_var, he.marginal]

omit [Fintype V] in
theorem tableMarginal_mul_apply {A : Finset V} (b g : (∀ v : A, X v) → ℝ) (v : A) (l : X v → ℝ) (t : X v) :
    tableMarginal (fun a => b a * (l (a v) + g a)) v t =
      l t * tableMarginal b v t + tableMarginal (fun a => b a * g a) v t := by
  simp only [tableMarginal, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun a _ => ?_
  split_ifs with h
  · rw [h]; ring
  · ring

omit [Fintype V] [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)] in
/-- The changes at all variables of a factor, seen from one of them. -/
theorem sum_split {A : Finset V} (l : ∀ v, X v → ℝ) (v : A) (a : ∀ w : A, X w) :
    ∑ w : A, l w (a w) = l v (a v) + ∑ w : A with w ≠ v, l w (a w) := by
  rw [← add_sum_erase univ (fun w : A => l w (a w)) (mem_univ v), filter_ne']

omit [Fintype V] [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)] in
theorem sum_split_factor (x : F → ∀ v, X v → ℝ) {f : F} {v : V} (hv : v ∈ s f) (t : X v) :
    ∑ g with v ∈ s g, x g v t = x f v t + ∑ g with v ∈ s g ∧ g ≠ f, x g v t := by
  rw [← add_sum_erase _ (fun g => x g v t) (mem_filter.mpr ⟨mem_univ f, hv⟩)]
  congr 2
  ext g; simp [and_comm]

/-- **Degenerate means eigenvalue 1.** At positive and locally consistent beliefs the second derivative of the Bethe
free energy has a kernel on the tangent directions if and only if `messageJacobian`, at a fixed point the linearised sweep, has the
eigenvalue 1. -/
theorem not_betheNondegenerate_iff [∀ v, Nonempty (X v)] (hψ : ∀ f a, 0 < ψ f a) (hF : ∀ f a, 0 < bF f a)
    (hV : ∀ v t, 0 < bV v t) (hc : LocallyConsistent s bF bV) :
    ¬ BetheNondegenerate s ψ bF bV ↔ HasUnitEigenvector s bF := by
  constructor
  · intro h
    simp only [BetheNondegenerate, not_forall] at h
    obtain ⟨dF, dV, hd, hk, hne⟩ := h
    obtain ⟨γ, δ, l, h1, h2⟩ := exists_hessian_multiplier hψ hk
    refine ⟨(fun f v t => dV v t / bV v t - l f v t, l), fun hconst => hne ?_, fun f v hv => ⟨⟨-γ f, fun t => ?_⟩,
      ⟨-δ v, fun t => ?_⟩⟩⟩
    · have hF0 : ∀ f a, dF f a = 0 := by
        intro f
        choose c hc' using fun v : s f => (hconst f v v.2).2
        have e : ∀ a, dF f a = (γ f + ∑ v, c v) * bF f a := fun a => by
          have := h1 f a
          rw [div_eq_iff (hF f a).ne'] at this
          rw [this]; congr 2; exact sum_congr rfl fun v _ => hc' v _
        have e0 := hd.sum_factor f
        simp only [e, ← mul_sum, hc.sum_factor f, mul_one] at e0
        intro a; rw [e, e0, zero_mul]
      refine ⟨funext fun f => funext (hF0 f), funext fun v => funext fun t => ?_⟩
      by_cases hv : ∃ f, v ∈ s f
      · obtain ⟨f, hv⟩ := hv
        rw [← hd.marginal f ⟨v, hv⟩ t]
        simp [tableMarginal, hF0]
      · push Not at hv
        have e : ∀ t, dV v t = δ v * bV v t := fun t => by
          have := h2 v t
          simp only [factorDegree, hv, filter_false, card_empty, sum_empty, Nat.cast_zero, sub_zero, one_mul] at this
          rwa [div_eq_iff (hV v t).ne'] at this
        have e0 := hd.sum_var v
        simp only [e, ← mul_sum, hc.sum_var v, mul_one] at e0
        rw [e, e0]; simp
    · simp only [messageJacobian, Prod.fst_sub, Pi.sub_apply, hv, dite_true]
      rw [hc.marginal f ⟨v, hv⟩ t]
      have e := tableMarginal_mul_apply (bF f) (fun a => γ f + ∑ w : s f with w ≠ ⟨v, hv⟩, l f w (a w)) ⟨v, hv⟩
        (l f v) t
      have e1 : tableMarginal (fun a => bF f a * (l f v (a ⟨v, hv⟩) +
          (γ f + ∑ w : s f with w ≠ ⟨v, hv⟩, l f w (a w)))) ⟨v, hv⟩ t = dV v t := by
        rw [← hd.marginal f ⟨v, hv⟩ t]
        refine congrArg (fun b => tableMarginal (A := s f) b ⟨v, hv⟩ t) (funext fun a => ?_)
        have := h1 f a
        rw [sum_split (l f) ⟨v, hv⟩ a, div_eq_iff (hF f a).ne'] at this
        rw [this]; ring
      have e2 := tableMarginal_mul_apply (bF f) (fun a => ∑ w : s f with w ≠ ⟨v, hv⟩, l f w (a w)) ⟨v, hv⟩
        (fun _ => γ f) t
      rw [e1, e2, hc.marginal f ⟨v, hv⟩ t] at e
      have := (hV v t).ne'
      field_simp
      linarith
    · simp only [messageJacobian, Prod.snd_sub, Pi.sub_apply]
      have e := sum_split_factor (fun _ v t => dV v t / bV v t) hv t
      have e1 := sum_split_factor l hv t
      have e2 := h2 v t
      rw [sum_const, nsmul_eq_mul] at e
      simp only [factorDegree] at e2
      rw [sum_sub_distrib]
      linarith
  · rintro ⟨⟨x, y⟩, hne, hconst⟩ hnd
    have hc1 : ∀ f v, v ∈ s f → ∃ c, ∀ t, (messageJacobian s bF (x, y) - (x, y)).1 f v t = c :=
      fun f v hv => (hconst f v hv).1
    have hc2 : ∀ f v, v ∈ s f → ∃ c, ∀ t, (messageJacobian s bF (x, y) - (x, y)).2 f v t = c :=
      fun f v hv => (hconst f v hv).2
    choose! p hp using hc1
    choose! q hq using hc2
    simp only [Prod.fst_sub, Prod.snd_sub, Pi.sub_apply] at hp hq
    -- the change of the log-beliefs, before centring
    let U : ∀ v, X v → ℝ := fun v t => ∑ g with v ∈ s g, x g v t
    let W : ∀ f, (∀ v : s f, X v) → ℝ := fun f a => ∑ w : s f, y f w (a w)
    let mV : V → ℝ := fun v => ∑ t, bV v t * U v t
    let mF : F → ℝ := fun f => ∑ a, bF f a * W f a
    have hy : ∀ f, ∀ v ∈ s f, ∀ t, y f v t = U v t - x f v t - q f v := fun f v hv t => by
      have e := hq f v hv t
      have e1 := sum_split_factor x hv t
      simp only [messageJacobian] at e
      simp only [U]; linarith
    have hmarg : ∀ f (v : s f) t, tableMarginal (fun a => bF f a * W f a) v t =
        bV v t * (U v t + (p f v - q f v)) := by
      intro f v t
      have e := hp f v v.2 t
      simp only [messageJacobian, v.2, dite_true] at e
      rw [hc.marginal f v t, sub_eq_iff_eq_add, div_eq_iff (hV v t).ne'] at e
      have e1 := tableMarginal_mul_apply (bF f) (fun a => ∑ w : s f with w ≠ v, y f w (a w)) v (y f v) t
      rw [hc.marginal f v t] at e1
      have e2 : (fun a => bF f a * W f a) = fun a => bF f a * (y f v (a v) + ∑ w : s f with w ≠ v, y f w (a w)) :=
        funext fun a => by simp only [W]; rw [sum_split (y f) v a]
      rw [e2, e1]
      refine (congrArg _ e).trans ?_
      rw [hy f v v.2 t]; ring
    have hmean : ∀ f (v : s f), mF f = mV v + (p f v - q f v) := by
      intro f v
      have e : ∑ t, tableMarginal (fun a => bF f a * W f a) v t = mF f := sum_tableMarginal _ v
      rw [← e]
      simp only [hmarg, mul_add, sum_add_distrib, ← sum_mul, hc.sum_var, one_mul, mV]
    let dF : ∀ f, (∀ v : s f, X v) → ℝ := fun f a => bF f a * (-mF f + W f a)
    let dV : ∀ v, X v → ℝ := fun v t => bV v t * (U v t - mV v)
    have hd : IsTangent s ψ dF dV := by
      refine ⟨fun f a h0 => absurd h0 (hψ f a).ne', fun f => ?_, fun v => ?_, fun f v t => ?_⟩
      · simp only [dF, mul_add, sum_add_distrib, ← sum_mul, hc.sum_factor, one_mul]
        exact neg_add_cancel _
      · simp only [dV, mul_sub, sum_sub_distrib, ← sum_mul, hc.sum_var, one_mul]
        exact sub_self _
      · have e := tableMarginal_mul_apply (bF f) (W f) v (fun _ => -mF f) t
        refine e.trans ?_
        rw [hmarg, hc.marginal f v t, hmean f v]
        simp only [dV]; ring
    have h0 := hnd dF dV hd fun eF eV he => hessian_eq_zero_of_multiplier (γ := fun f => -mF f)
      (δ := fun v => -((1 - (factorDegree s v : ℝ)) * mV v) - ∑ f with v ∈ s f, q f v) (l := y)
      (fun f a => by simp only [dF, W]; rw [mul_div_cancel_left₀ _ (hF f a).ne'])
      (fun v t => by
        have e : ∑ f with v ∈ s f, y f v t = (factorDegree s v : ℝ) * U v t - U v t - ∑ f with v ∈ s f, q f v := by
          rw [sum_congr rfl fun f hf => hy f v (mem_filter.mp hf).2 t, sum_sub_distrib, sum_sub_distrib, sum_const,
            nsmul_eq_mul]
          rfl
        simp only [dV]
        rw [mul_div_cancel_left₀ _ (hV v t).ne', e]; ring) he
    refine hne fun f v hv => ?_
    have hyc : ∃ c, ∀ t, y f v t = c := by
      have e : ∀ a, W f a = mF f := fun a => by
        have := congrFun (congrFun h0.1 f) a
        simp only [dF, Pi.zero_apply, mul_eq_zero, (hF f a).ne', false_or] at this
        linarith
      let a₀ : ∀ w : s f, X w := fun _ => Classical.arbitrary _
      refine ⟨mF f - ∑ w : s f with w ≠ ⟨v, hv⟩, y f w (a₀ w), fun t => ?_⟩
      have e1 := e (update a₀ ⟨v, hv⟩ t)
      simp only [W] at e1
      rw [sum_split (y f) ⟨v, hv⟩, update_self] at e1
      have e2 : ∑ w : s f with w ≠ ⟨v, hv⟩, y f w (update a₀ ⟨v, hv⟩ t w) =
          ∑ w : s f with w ≠ ⟨v, hv⟩, y f w (a₀ w) :=
        sum_congr rfl fun w hw => by rw [update_of_ne (mem_filter.mp hw).2]
      rw [e2] at e1; linarith
    obtain ⟨c, hc'⟩ := hyc
    refine ⟨⟨mV v - c - q f v, fun t => ?_⟩, c, hc'⟩
    have e := congrFun (congrFun h0.2 v) t
    simp only [dV, Pi.zero_apply, mul_eq_zero, (hV v t).ne', false_or] at e
    have e1 := hy f v hv t
    rw [hc'] at e1
    simp only
    linarith

end Lenticulum
