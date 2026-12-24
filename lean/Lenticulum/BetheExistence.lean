import Lenticulum.BetheStationary

/-!
# Belief propagation has a fixed point

Vault note: `Bethe Free Energy`, "On a loopy graph". The setting is that of `BetheStationary.lean`, with
potentials `> 0`.

* `exists_isMinOn_localPolytope`: the Bethe free energy has a global minimum among the locally consistent
  beliefs.
* `pos_of_isMinOn`: every global minimum has positive beliefs.
* `exists_isFixedPoint`: so belief propagation has a fixed point with positive messages, whose beliefs are a
  global minimum.

Nothing is said about whether a sweep finds it, or about how many fixed points there are.

For the second part a belief with a zero is moved towards another one. If `b_v(t) = 0`, all mass of `v` is
moved towards `t` in every factor of `v`, with the other variables kept: the entropies change by `-r log r` in
each of the `d_v` factors and by the same at the variable, which counts `1 - d_v` times, so once in total. If
only a factor belief has a zero, it is moved towards the product of its variable beliefs.
-/

namespace Lenticulum

open Finset Filter Topology Asymptotics

variable {F V : Type*} [Fintype F] [Fintype V] [DecidableEq F] [DecidableEq V]
  {X : V → Type*} [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)]
  {s : F → Finset V} {ψ : ∀ f, (∀ v : s f, X v) → ℝ} {bF uF : ∀ f, (∀ v : s f, X v) → ℝ}
  {bV uV : ∀ v, X v → ℝ}

/-- The local polytope: the nonnegative, locally consistent beliefs. -/
def localPolytope (s : F → Finset V) (X : V → Type*) [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)] :
    Set ((∀ f, (∀ v : s f, X v) → ℝ) × (∀ v, X v → ℝ)) :=
  {b | (∀ f a, 0 ≤ b.1 f a) ∧ (∀ v t, 0 ≤ b.2 v t) ∧ LocallyConsistent s b.1 b.2}

/-! ### A global minimum -/

omit [DecidableEq F] [∀ v, DecidableEq (X v)] in
theorem continuous_betheFreeEnergy :
    Continuous fun b : (∀ f, (∀ v : s f, X v) → ℝ) × (∀ v, X v → ℝ) => betheFreeEnergy s ψ b.1 b.2 := by
  have h1 : ∀ f a, Continuous fun b : (∀ f, (∀ v : s f, X v) → ℝ) × (∀ v, X v → ℝ) => b.1 f a :=
    fun f a => (continuous_apply a).comp ((continuous_apply f).comp continuous_fst)
  have h2 : ∀ v t, Continuous fun b : (∀ f, (∀ v : s f, X v) → ℝ) × (∀ v, X v → ℝ) => b.2 v t :=
    fun v t => (continuous_apply t).comp ((continuous_apply v).comp continuous_snd)
  unfold betheFreeEnergy entropy
  refine (continuous_finsetSum _ fun f _ => ((continuous_finsetSum _ fun a _ => (h1 f a).mul_const _).sub
    (continuous_finsetSum _ fun a _ => Real.continuous_negMulLog.comp (h1 f a)))).add
    (continuous_finsetSum _ fun v _ => ((continuous_finsetSum _ fun t _ =>
      Real.continuous_negMulLog.comp (h2 v t)).neg.const_mul _))

omit [Fintype F] [Fintype V] [DecidableEq F] in
theorem isCompact_localPolytope : IsCompact (localPolytope s X) := by
  have h1 : ∀ f a, Continuous fun b : (∀ f, (∀ v : s f, X v) → ℝ) × (∀ v, X v → ℝ) => b.1 f a :=
    fun f a => (continuous_apply a).comp ((continuous_apply f).comp continuous_fst)
  have h2 : ∀ v t, Continuous fun b : (∀ f, (∀ v : s f, X v) → ℝ) × (∀ v, X v → ℝ) => b.2 v t :=
    fun v t => (continuous_apply t).comp ((continuous_apply v).comp continuous_snd)
  have hbox : IsCompact ((Set.univ.pi fun f => Set.univ.pi fun _ : (∀ v : s f, X v) => Set.Icc (0 : ℝ) 1) ×ˢ
      (Set.univ.pi fun v => Set.univ.pi fun _ : X v => Set.Icc (0 : ℝ) 1)) :=
    (isCompact_univ_pi fun _ => isCompact_univ_pi fun _ => isCompact_Icc).prod
      (isCompact_univ_pi fun _ => isCompact_univ_pi fun _ => isCompact_Icc)
  refine hbox.of_isClosed_subset ?_ ?_
  · have e : localPolytope s X = {b | ∀ f a, 0 ≤ b.1 f a} ∩ {b | ∀ v t, 0 ≤ b.2 v t} ∩
        {b | ∀ f, ∑ a, b.1 f a = 1} ∩ {b | ∀ v, ∑ t, b.2 v t = 1} ∩
        {b | ∀ f (v : s f) t, tableMarginal (b.1 f) v t = b.2 v t} := by
      ext b
      exact ⟨fun h => ⟨⟨⟨⟨h.1, h.2.1⟩, h.2.2.1⟩, h.2.2.2⟩, h.2.2.3⟩,
        fun h => ⟨h.1.1.1.1, h.1.1.1.2, h.1.1.2, h.1.2, h.2⟩⟩
    rw [e]
    simp only [Set.ofPred_forall]
    refine (((IsClosed.inter ?_ ?_).inter ?_).inter ?_).inter ?_
    · exact isClosed_iInter fun f => isClosed_iInter fun a => isClosed_le continuous_const (h1 f a)
    · exact isClosed_iInter fun v => isClosed_iInter fun t => isClosed_le continuous_const (h2 v t)
    · exact isClosed_iInter fun f =>
        isClosed_eq (continuous_finsetSum _ fun a _ => h1 f a) continuous_const
    · exact isClosed_iInter fun v =>
        isClosed_eq (continuous_finsetSum _ fun t _ => h2 v t) continuous_const
    · refine isClosed_iInter fun f => isClosed_iInter fun v => isClosed_iInter fun t =>
        isClosed_eq (continuous_finsetSum _ fun a _ => ?_) (h2 v t)
      split_ifs
      · exact h1 f a
      · exact continuous_const
  · rintro b ⟨hF, hV, hb⟩
    refine ⟨fun f _ a _ => ⟨hF f a, ?_⟩, fun v _ t _ => ⟨hV v t, ?_⟩⟩
    · rw [← hb.sum_factor f]
      exact single_le_sum (f := b.1 f) (fun a _ => hF f a) (mem_univ a)
    · rw [← hb.sum_var v]
      exact single_le_sum (f := b.2 v) (fun t _ => hV v t) (mem_univ t)

omit [Fintype F] [Fintype V] [DecidableEq F] in
theorem localPolytope_nonempty [∀ v, Nonempty (X v)] : (localPolytope s X).Nonempty := by
  let x : ∀ v, X v := fun v => Classical.arbitrary _
  refine ⟨(fun f a => if a = (s f).restrict x then 1 else 0, fun v t => if t = x v then 1 else 0),
    fun f a => ?_, fun v t => ?_, fun f => ?_, fun v => ?_, fun f v t => ?_⟩
  · dsimp only; split_ifs <;> norm_num
  · dsimp only; split_ifs <;> norm_num
  · simp
  · simp
  · simp only [tableMarginal]
    rw [sum_eq_single ((s f).restrict x) (fun a _ ha => by simp [ha]) (by simp)]
    simp [eq_comm]

omit [DecidableEq F] in
theorem exists_isMinOn_localPolytope [∀ v, Nonempty (X v)] :
    ∃ b ∈ localPolytope s X, IsMinOn (fun b => betheFreeEnergy s ψ b.1 b.2) (localPolytope s X) b :=
  isCompact_localPolytope.exists_isMinOn localPolytope_nonempty continuous_betheFreeEnergy.continuousOn

/-! ### Moving away from a zero -/

/-- Near `r = 0` an entropy term changes by `O(r)`, but by `-y r log r` more if it starts at 0. -/
theorem negMulLog_segment (x y : ℝ) :
    (fun r : ℝ => Real.negMulLog (x + r * (y - x)) - Real.negMulLog x +
      (if x = 0 then y else 0) * (r * Real.log r)) =O[𝓝[>] 0] fun r => r := by
  by_cases hx : x = 0
  · subst hx
    by_cases hy : y = 0
    · subst hy; simpa using isBigO_zero _ _
    · refine IsBigO.congr' (f₁ := fun r => (-(y * Real.log y)) * r) (isBigO_const_mul_self _ _ _) ?_ .rfl
      filter_upwards [self_mem_nhdsWithin] with r hr
      have hr0 : r ≠ 0 := (Set.mem_Ioi.mp hr).ne'
      simp only [zero_add, sub_zero, ite_true, Real.negMulLog]
      rw [Real.log_mul hr0 hy]
      ring
  · have h1 : HasDerivAt (fun r : ℝ => x + r * (y - x)) (y - x) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (y - x)).const_add x
    have h2 : HasDerivAt Real.negMulLog (-Real.log x - 1) (x + 0 * (y - x)) := by
      rw [zero_mul, add_zero]; exact Real.hasDerivAt_negMulLog hx
    have h3 : HasDerivAt (fun r : ℝ => Real.negMulLog (x + r * (y - x))) ((-Real.log x - 1) * (y - x)) 0 :=
      HasDerivAt.comp (h₂ := Real.negMulLog) (0 : ℝ) h2 h1
    have h4 := h3.isBigO_sub.mono (nhdsWithin_le_nhds (s := Set.Ioi (0 : ℝ)))
    simp only [zero_mul, add_zero, sub_zero] at h4
    simpa only [hx, ite_false, zero_mul, add_zero] using h4

/-- The rate of `r log r` in the Bethe free energy when the beliefs `b` move towards `u`. -/
def zeroRate (s : F → Finset V) (bF uF : ∀ f, (∀ v : s f, X v) → ℝ) (bV uV : ∀ v, X v → ℝ)
    [∀ f, DecidablePred fun a => bF f a = 0] [∀ v, DecidablePred fun t => bV v t = 0] : ℝ :=
  ∑ f, ∑ a, (if bF f a = 0 then uF f a else 0) +
    ∑ v, (1 - (factorDegree s v : ℝ)) * ∑ t, if bV v t = 0 then uV v t else 0

omit [DecidableEq F] [∀ v, DecidableEq (X v)] in
open Classical in
theorem betheFreeEnergy_segment :
    (fun r : ℝ => betheFreeEnergy s ψ (bF + r • (uF - bF)) (bV + r • (uV - bV)) - betheFreeEnergy s ψ bF bV -
      zeroRate s bF uF bV uV * (r * Real.log r)) =O[𝓝[>] 0] fun r => r := by
  have h1 : ∀ f a, (fun r : ℝ => r * (uF f a - bF f a) * -Real.log (ψ f a) -
      (Real.negMulLog (bF f a + r * (uF f a - bF f a)) - Real.negMulLog (bF f a) +
        (if bF f a = 0 then uF f a else 0) * (r * Real.log r))) =O[𝓝[>] 0] fun r => r := fun f a => by
    refine IsBigO.sub ?_ (negMulLog_segment _ _)
    exact (isBigO_const_mul_self ((uF f a - bF f a) * -Real.log (ψ f a)) _ _).congr_left fun r => by ring
  have h2 : ∀ v t, (fun r : ℝ => (1 - (factorDegree s v : ℝ)) *
      -(Real.negMulLog (bV v t + r * (uV v t - bV v t)) - Real.negMulLog (bV v t) +
        (if bV v t = 0 then uV v t else 0) * (r * Real.log r))) =O[𝓝[>] 0] fun r => r := fun v t =>
    (negMulLog_segment _ _).neg_left.const_mul_left _
  have h3 := (IsBigO.fun_sum fun f (_ : f ∈ univ) => IsBigO.fun_sum fun a (_ : a ∈ univ) => h1 f a).add
    (IsBigO.fun_sum fun v (_ : v ∈ univ) => IsBigO.fun_sum fun t (_ : t ∈ univ) => h2 v t)
  refine h3.congr_left fun r => ?_
  have e1 : ∀ f, ∑ a, (r * (uF f a - bF f a) * -Real.log (ψ f a) -
      (Real.negMulLog (bF f a + r * (uF f a - bF f a)) - Real.negMulLog (bF f a) +
        (if bF f a = 0 then uF f a else 0) * (r * Real.log r))) =
      (∑ a, (bF f a + r * (uF f a - bF f a)) * -Real.log (ψ f a) -
        ∑ a, Real.negMulLog (bF f a + r * (uF f a - bF f a))) -
      (∑ a, bF f a * -Real.log (ψ f a) - ∑ a, Real.negMulLog (bF f a)) -
      (∑ a, if bF f a = 0 then uF f a else 0) * (r * Real.log r) := by
    intro f
    simp only [sum_mul, ← sum_sub_distrib]
    exact sum_congr rfl fun a _ => by ring
  have e2 : ∀ v, ∑ t, (1 - (factorDegree s v : ℝ)) *
      -(Real.negMulLog (bV v t + r * (uV v t - bV v t)) - Real.negMulLog (bV v t) +
        (if bV v t = 0 then uV v t else 0) * (r * Real.log r)) =
      (1 - (factorDegree s v : ℝ)) * -∑ t, Real.negMulLog (bV v t + r * (uV v t - bV v t)) -
      (1 - (factorDegree s v : ℝ)) * -∑ t, Real.negMulLog (bV v t) -
      ((1 - (factorDegree s v : ℝ)) * ∑ t, if bV v t = 0 then uV v t else 0) * (r * Real.log r) := by
    intro v
    simp only [mul_sum, sum_mul, ← sum_neg_distrib, ← sum_sub_distrib]
    exact sum_congr rfl fun t _ => by ring
  simp only [e1, e2, sum_sub_distrib, ← sum_mul, betheFreeEnergy, entropy, zeroRate, Pi.add_apply,
    Pi.smul_apply, Pi.sub_apply, smul_eq_mul]
  ring

omit [DecidableEq F] [∀ v, DecidableEq (X v)] in
open Classical in
/-- With a positive rate the free energy falls. -/
theorem exists_lt_of_zeroRate_pos (h : 0 < zeroRate s bF uF bV uV) :
    ∃ r : ℝ, 0 < r ∧ r < 1 ∧
      betheFreeEnergy s ψ (bF + r • (uF - bF)) (bV + r • (uV - bV)) < betheFreeEnergy s ψ bF bV := by
  obtain ⟨K, hK⟩ := (betheFreeEnergy_segment (s := s) (ψ := ψ) (bF := bF) (uF := uF) (bV := bV)
    (uV := uV)).bound
  have h1 := Real.tendsto_log_nhdsGT_zero.eventually (eventually_lt_atBot (-K / zeroRate s bF uF bV uV))
  obtain ⟨r, ⟨h2, h3⟩, h4⟩ := ((hK.and h1).and (Ioo_mem_nhdsGT (zero_lt_one' ℝ))).exists
  refine ⟨r, h4.1, h4.2, ?_⟩
  rw [lt_div_iff₀ h] at h3
  rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_pos h4.1] at h2
  have h5 := (abs_le.mp h2).2
  have h6 := mul_lt_mul_of_pos_left h3 h4.1
  nlinarith

omit [Fintype V] in
theorem tableMarginal_segment {A : Finset V} (b u : (∀ v : A, X v) → ℝ) (r : ℝ) (v : A) (t : X v) :
    tableMarginal (b + r • (u - b)) v t =
      tableMarginal b v t + r * (tableMarginal u v t - tableMarginal b v t) := by
  simp only [tableMarginal, mul_sub, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun a _ => ?_
  split_ifs <;> simp [mul_sub]

omit [Fintype F] [Fintype V] [DecidableEq F] in
theorem segment_mem (hb : (bF, bV) ∈ localPolytope s X) (hu : (uF, uV) ∈ localPolytope s X) {r : ℝ}
    (h0 : 0 < r) (h1 : r < 1) : (bF + r • (uF - bF), bV + r • (uV - bV)) ∈ localPolytope s X := by
  obtain ⟨hF, hV, hb⟩ := hb
  obtain ⟨hF', hV', hu⟩ := hu
  have key : ∀ x y : ℝ, 0 ≤ x → 0 ≤ y → 0 ≤ x + r * (y - x) := fun x y hx hy => by nlinarith
  refine ⟨fun f a => key _ _ (hF f a) (hF' f a), fun v t => key _ _ (hV v t) (hV' v t), fun f => ?_,
    fun v => ?_, fun f v t => ?_⟩
  · have e1 := hb.sum_factor f
    have e2 := hu.sum_factor f
    simp only [Pi.add_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul, sum_add_distrib, ← mul_sum,
      sum_sub_distrib] at e1 e2 ⊢
    rw [e1, e2]; ring
  · have e1 := hb.sum_var v
    have e2 := hu.sum_var v
    simp only [Pi.add_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul, sum_add_distrib, ← mul_sum,
      sum_sub_distrib] at e1 e2 ⊢
    rw [e1, e2]; ring
  · have := tableMarginal_segment (bF f) (uF f) r v t
    rw [hb.marginal f v t, hu.marginal f v t] at this
    exact this

omit [Fintype V] in
/-- Moving all mass of `u` to the value `t₀`. -/
theorem sum_concentrate {A : Finset V} (g : (∀ v : A, X v) → ℝ) (u : A) (t₀ : X u) :
    ∑ a : ∀ v : A, X v, (if a u = t₀ then ∑ t, g (Function.update a u t) else 0) = ∑ a, g a := by
  have h := sum_swap (V := A) (X := fun v => X v) u fun y t => if t = t₀ then g y else 0
  simp only [sum_ite_eq', mem_univ, ite_true] at h
  rw [← h]
  refine sum_congr rfl fun a _ => ?_
  split_ifs <;> simp

omit [Fintype V] in
theorem sum_tableMarginal {A : Finset V} (b : (∀ v : A, X v) → ℝ) (v : A) :
    ∑ t, tableMarginal b v t = ∑ a, b a := by
  simpa using (sum_mul_apply b v fun _ => 1).symm

omit [DecidableEq F] in
/-- A minimum has no zero in a variable belief. -/
theorem varBelief_pos_of_isMinOn (hb : (bF, bV) ∈ localPolytope s X)
    (hmin : IsMinOn (fun b => betheFreeEnergy s ψ b.1 b.2) (localPolytope s X) (bF, bV)) (v₀ : V) (t₀ : X v₀) :
    0 < bV v₀ t₀ := by
  classical
  have hF : ∀ f a, 0 ≤ bF f a := hb.1
  have hV : ∀ v t, 0 ≤ bV v t := hb.2.1
  have hc : LocallyConsistent s bF bV := hb.2.2
  refine (hV v₀ t₀).lt_of_ne' fun h0 => ?_
  set uF : ∀ f, (∀ v : s f, X v) → ℝ := fun f a =>
    if h : v₀ ∈ s f then if a ⟨v₀, h⟩ = t₀ then ∑ t, bF f (Function.update a ⟨v₀, h⟩ t) else 0 else bF f a
    with huF
  set uV : ∀ v, X v → ℝ := Function.update bV v₀ fun t => if t = t₀ then 1 else 0 with huV
  have hsum : ∀ f, ∑ a, uF f a = 1 := by
    intro f
    by_cases h : v₀ ∈ s f
    · simp only [huF, h, dite_true]
      rw [sum_concentrate (bF f) ⟨v₀, h⟩ t₀, hc.sum_factor]
    · simp only [huF, h, dite_false, hc.sum_factor]
  have hu : (uF, uV) ∈ localPolytope s X := by
    refine ⟨fun f a => ?_, fun v t => ?_, hsum, fun v => ?_, fun f v t => ?_⟩
    · simp only [huF]
      split_ifs
      · exact sum_nonneg fun t _ => hF _ _
      · exact le_rfl
      · exact hF _ _
    · by_cases hv : v = v₀
      · subst hv; simp only [huV, Function.update_self]; split_ifs <;> norm_num
      · simp only [huV, Function.update_of_ne hv, hV]
    · by_cases hv : v = v₀
      · subst hv; simp [huV]
      · simp only [huV, Function.update_of_ne hv, hc.sum_var]
    · by_cases h : v₀ ∈ s f
      · by_cases hv : v = ⟨v₀, h⟩
        · subst hv
          simp only [huV, Function.update_self]
          by_cases ht : t = t₀
          · subst ht
            rw [ite_eq_left rfl, ← hsum f, tableMarginal]
            refine sum_congr rfl fun a _ => ?_
            simp only [huF, h, dite_true]
            split_ifs <;> rfl
          · rw [ite_eq_right ht, tableMarginal]
            refine sum_eq_zero fun a _ => ?_
            simp only [huF, h, dite_true]
            split_ifs with h1 h2
            · exact absurd (h1.symm.trans h2) ht
            · rfl
            · rfl
        · have hv' : (v : V) ≠ v₀ := fun e => hv (Subtype.ext e)
          simp only [huV, Function.update_of_ne hv']
          rw [← hc.marginal f v t, tableMarginal, tableMarginal,
            ← sum_concentrate (fun a => if a v = t then bF f a else 0) ⟨v₀, h⟩ t₀]
          refine sum_congr rfl fun a _ => ?_
          simp only [huF, h, dite_true, Function.update_of_ne hv]
          split_ifs <;> simp
      · have hv' : (v : V) ≠ v₀ := fun e => h (e ▸ v.2)
        simp only [huV, Function.update_of_ne hv', ← hc.marginal f v t, tableMarginal, huF, h, dite_false]
  have hrate : zeroRate s bF uF bV uV = 1 := by
    have e1 : ∀ f, ∑ a, (if bF f a = 0 then uF f a else 0) = if v₀ ∈ s f then 1 else 0 := by
      intro f
      by_cases h : v₀ ∈ s f
      · rw [ite_eq_left h, ← hsum f]
        refine sum_congr rfl fun a _ => ?_
        by_cases ha : a ⟨v₀, h⟩ = t₀
        · -- the belief of the factor vanishes there with that of the variable
          have h1 := hc.marginal f ⟨v₀, h⟩ t₀
          rw [show bV (⟨v₀, h⟩ : s f) t₀ = 0 from h0, tableMarginal, sum_eq_zero_iff_of_nonneg
            fun a _ => by split_ifs <;> simp [hF]] at h1
          have h2 := h1 a (mem_univ a)
          rw [ite_eq_left ha] at h2
          rw [ite_eq_left h2]
        · simp [huF, h, ha]
      · rw [ite_eq_right h]
        refine sum_eq_zero fun a _ => ?_
        simp only [huF, h, dite_false]
        split_ifs with h1
        · exact h1
        · rfl
    have e2 : ∑ v, (1 - (factorDegree s v : ℝ)) * ∑ t, (if bV v t = 0 then uV v t else 0) =
        1 - (factorDegree s v₀ : ℝ) := by
      rw [sum_eq_single v₀]
      · have : ∑ t, (if bV v₀ t = 0 then uV v₀ t else 0) = 1 := by
          rw [sum_eq_single t₀] <;> simp +contextual [huV, h0]
        rw [this, mul_one]
      · intro v _ hv
        rw [sum_eq_zero, mul_zero]
        intro t _
        simp only [huV, Function.update_of_ne hv]
        split_ifs with h1
        · exact h1
        · rfl
      · simp
    rw [zeroRate, e2, sum_congr rfl fun f _ => e1 f, factorDegree, card_filter]
    push_cast
    ring
  obtain ⟨r, hr0, hr1, hlt⟩ := exists_lt_of_zeroRate_pos (ψ := ψ) (hrate ▸ one_pos)
  exact absurd (hmin (segment_mem hb hu hr0 hr1)) (not_le.mpr hlt)

omit [Fintype V] in
/-- The product of variable beliefs has them as marginals. -/
theorem tableMarginal_prod {A : Finset V} {b : ∀ v, X v → ℝ} (hb : ∀ v, ∑ t, b v t = 1) (v : A) (t : X v) :
    tableMarginal (fun a : ∀ v : A, X v => ∏ w : A, b w (a w)) v t = b v t := by
  have h1 : tableMarginal (fun a : ∀ v : A, X v => ∏ w : A, b w (a w)) v t =
      ∏ w : A, ∑ x, Function.update (fun w : A => b w) v (fun x => if x = t then b v x else 0) w x := by
    rw [prod_univ_sum, Fintype.piFinset_univ, tableMarginal]
    refine sum_congr rfl fun a _ => ?_
    rw [← mul_prod_erase univ (fun w : A => b w (a w)) (mem_univ v), ← mul_prod_erase univ _ (mem_univ v),
      Function.update_self]
    have : ∏ w ∈ univ.erase v,
        Function.update (fun w : A => b w) v (fun x => if x = t then b v x else 0) w (a w) =
        ∏ w ∈ univ.erase v, b (w : A) (a w) :=
      prod_congr rfl fun w hw => by rw [Function.update_of_ne (ne_of_mem_erase hw)]
    rw [this]
    split_ifs <;> simp
  rw [h1, prod_eq_single v]
  · simp
  · intro w _ hw
    rw [Function.update_of_ne hw, hb]
  · simp

/-- **A global minimum of the Bethe free energy has positive beliefs.** The potentials enter only through
`Real.log`, so they may be 0 here, but then this energy is not the intended one. -/
theorem pos_of_isMinOn (hb : (bF, bV) ∈ localPolytope s X)
    (hmin : IsMinOn (fun b => betheFreeEnergy s ψ b.1 b.2) (localPolytope s X) (bF, bV)) :
    (∀ f a, 0 < bF f a) ∧ ∀ v t, 0 < bV v t := by
  classical
  have hV0 := varBelief_pos_of_isMinOn hb hmin
  refine ⟨fun f₀ a₀ => ?_, hV0⟩
  have hF : ∀ f a, 0 ≤ bF f a := hb.1
  have hV : ∀ v t, 0 ≤ bV v t := hb.2.1
  have hc : LocallyConsistent s bF bV := hb.2.2
  refine (hF f₀ a₀).lt_of_ne' fun h0 => ?_
  set P : (∀ v : s f₀, X v) → ℝ := fun a => ∏ w : s f₀, bV w (a w) with hP
  have hP0 : ∀ a, 0 < P a := fun a => prod_pos fun (w : s f₀) _ => hV0 w (a w)
  have hu : (Function.update bF f₀ P, bV) ∈ localPolytope s X := by
    refine ⟨fun f a => ?_, hV, fun f => ?_, hc.sum_var, fun f v t => ?_⟩
    · by_cases hf : f = f₀
      · subst hf; simpa using (hP0 a).le
      · simpa [Function.update_of_ne hf] using hF f a
    · by_cases hf : f = f₀
      · subst hf
        simp only [Function.update_self, hP]
        rw [← Fintype.piFinset_univ, ← prod_univ_sum]
        exact prod_eq_one fun w _ => hc.sum_var w
      · simp only [Function.update_of_ne hf, hc.sum_factor]
    · by_cases hf : f = f₀
      · subst hf
        simp only [Function.update_self, hP]
        exact tableMarginal_prod hc.sum_var v t
      · simp only [Function.update_of_ne hf, hc.marginal]
  have hrate : 0 < zeroRate s bF (Function.update bF f₀ P) bV bV := by
    have e2 : ∑ v, (1 - (factorDegree s v : ℝ)) * ∑ t, (if bV v t = 0 then bV v t else 0) = 0 :=
      sum_eq_zero fun v _ => by simp [(hV0 v _).ne']
    rw [zeroRate, e2, add_zero]
    refine sum_pos' (fun f _ => sum_nonneg fun a _ => ?_) ⟨f₀, mem_univ _, ?_⟩
    · split_ifs
      · exact hu.1 f a
      · exact le_rfl
    · refine sum_pos' (fun a _ => ?_) ⟨a₀, mem_univ _, ?_⟩
      · split_ifs
        · exact hu.1 f₀ a
        · exact le_rfl
      · simpa [h0] using hP0 a₀
  obtain ⟨r, hr0, hr1, hlt⟩ := exists_lt_of_zeroRate_pos (ψ := ψ) hrate
  exact absurd (hmin (segment_mem hb hu hr0 hr1)) (not_le.mpr hlt)

/-! ### The fixed point -/

omit [Fintype F] [Fintype V] [DecidableEq F] in
/-- Locally consistent beliefs stay so along a tangent direction. -/
theorem LocallyConsistent.add_smul (hc : LocallyConsistent s bF bV) {dF : ∀ f, (∀ v : s f, X v) → ℝ}
    {dV : ∀ v, X v → ℝ} (hd : IsTangent s ψ dF dV) (r : ℝ) :
    LocallyConsistent s (bF + r • dF) (bV + r • dV) := by
  refine ⟨fun f => ?_, fun v => ?_, fun f v t => ?_⟩
  · simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, sum_add_distrib, ← mul_sum]
    rw [hc.sum_factor, hd.sum_factor]; ring
  · simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, sum_add_distrib, ← mul_sum]
    rw [hc.sum_var, hd.sum_var]; ring
  · have e : tableMarginal (bF f + r • dF f) v t = tableMarginal (bF f) v t + r * tableMarginal (dF f) v t := by
      simp only [tableMarginal, mul_sum, ← sum_add_distrib]
      exact sum_congr rfl fun a _ => by split_ifs <;> simp
    rw [hc.marginal, hd.marginal] at e
    exact e

/-- A positive minimum is stationary. -/
theorem isStationary_of_isMinOn (hψ : ∀ f a, 0 < ψ f a) (hb : (bF, bV) ∈ localPolytope s X)
    (hmin : IsMinOn (fun b => betheFreeEnergy s ψ b.1 b.2) (localPolytope s X) (bF, bV)) :
    IsStationary s ψ bF bV := by
  obtain ⟨hF, hV⟩ := pos_of_isMinOn hb hmin
  intro dF dV hd
  have h := hasDerivAt_line ((sameSupport_iff_of_pos hψ).mpr hF) hV hd
  have hnear : ∀ x y : ℝ, 0 < x → ∀ᶠ r : ℝ in 𝓝 0, 0 ≤ x + r * y := fun x y hx => by
    have hc : Continuous fun r : ℝ => x + r * y := by fun_prop
    exact (hc.tendsto 0).eventually (le_mem_nhds (by simpa using hx))
  have hmem : ∀ᶠ r : ℝ in 𝓝 0, (bF + r • dF, bV + r • dV) ∈ localPolytope s X := by
    have h1 : ∀ᶠ r : ℝ in 𝓝 0, ∀ f a, 0 ≤ bF f a + r * dF f a :=
      eventually_all.mpr fun f => eventually_all.mpr fun a => hnear _ _ (hF f a)
    have h2 : ∀ᶠ r : ℝ in 𝓝 0, ∀ v t, 0 ≤ bV v t + r * dV v t :=
      eventually_all.mpr fun v => eventually_all.mpr fun t => hnear _ _ (hV v t)
    filter_upwards [h1, h2] with r h1 h2
    exact ⟨h1, h2, hb.2.2.add_smul hd r⟩
  have hloc : IsLocalMin (fun r : ℝ => betheFreeEnergy s ψ (bF + r • dF) (bV + r • dV)) 0 := by
    filter_upwards [hmem] with r hr
    simpa using hmin hr
  rwa [hloc.hasDerivAt_eq_zero h] at h

/-- **Belief propagation has a fixed point with positive messages**, on every factor graph with positive
potentials, whose beliefs are a global minimum of the Bethe free energy. -/
theorem exists_isFixedPoint [∀ v, Nonempty (X v)] (hψ : ∀ f a, 0 < ψ f a) :
    ∃ toVar toFac, IsFixedPoint s ψ toVar toFac ∧
      IsMinOn (fun b => betheFreeEnergy s ψ b.1 b.2) (localPolytope s X)
        (factorBeliefOf s ψ toFac, varBeliefOf s toVar) := by
  obtain ⟨⟨bF, bV⟩, hb, hmin⟩ := exists_isMinOn_localPolytope (s := s) (ψ := ψ)
  obtain ⟨hF, hV⟩ := pos_of_isMinOn hb hmin
  obtain ⟨toVar, toFac, h, rfl, rfl⟩ := (isStationary_iff_exists_isFixedPoint hψ).mp
    ⟨hF, hV, hb.2.2, isStationary_of_isMinOn hψ hb hmin⟩
  exact ⟨toVar, toFac, h, hmin⟩

end Lenticulum
