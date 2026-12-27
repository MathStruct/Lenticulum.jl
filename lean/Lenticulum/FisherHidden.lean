import Lenticulum.FisherLoop
import Mathlib.Algebra.BigOperators.Fin

/-!
# The Fisher metric of trees, of loops of any length, and with hidden variables

`vault/Research Questions/RQ-005 A Chain Rule for the Fisher Metric on Factor Graphs.md`, after `FisherLoop.lean`. Finite variables; on graphs, spins with one coupling per edge and no fields.

* `forest_metric`: on a tree of any shape the metric of the couplings is diagonal, with the local entries `1 - tanh² J`.
* `loop_offdiag`, `loop_diag`: a loop of any length in closed form. `loop_split`: it is a diagonal matrix plus one product `u a * u b`.
  `loop_error_offdiag`, `loop_error_diag`: the error of the local metric falls exponentially with the length.
* `observed_eq`: with hidden variables the metric is that of all variables minus the mean of the conditional covariance. `observed_le`: so it is never larger.
* `ends_metric`: a chain that is observed at its two ends only. The metric is a single product, so it is not local and, for two or more couplings, not invertible. `ends_singular`: its principal minors of two couplings vanish.
-/

open Finset

namespace Lenticulum.FisherHidden

open FisherLoop

/-! ### Signs -/

section Signs

variable {X κ : Type*} [Fintype X] [Nonempty X] [Fintype κ] [DecidableEq κ]

/-- The unnormalised weight in the `tanh` of the couplings. -/
noncomputable def flat (e : κ → X → ℝ) (J : κ → ℝ) (x : X) : ℝ := ∏ a, (1 + Real.tanh (J a) * e a x)

omit [Fintype X] [Nonempty X] [DecidableEq κ] in
theorem weight_flat {e : κ → X → ℝ} (he : ∀ a x, e a x = 1 ∨ e a x = -1) (J : κ → ℝ) (x : X) : weight e J x = (∏ a, Real.cosh (J a)) * flat e J x := by
  rw [weight, Real.exp_sum, flat, ← prod_mul_distrib]
  exact prod_congr rfl fun a _ => exp_coupling (J a) (he a x)

omit [DecidableEq κ] in
theorem flat_sum_pos {e : κ → X → ℝ} (he : ∀ a x, e a x = 1 ∨ e a x = -1) (J : κ → ℝ) : 0 < ∑ x, flat e J x := by
  have h := Z_pos e J
  simp only [Z, weight_flat he, ← mul_sum] at h
  exact pos_of_mul_pos_right h (prod_nonneg fun a _ => (Real.cosh_pos _).le)

omit [Nonempty X] [DecidableEq κ] in
theorem mean_flat {e : κ → X → ℝ} (he : ∀ a x, e a x = 1 ∨ e a x = -1) (J : κ → ℝ) (f : X → ℝ) : mean e J f = (∑ x, flat e J x * f x) / ∑ x, flat e J x := by
  have hc : ∏ a, Real.cosh (J a) ≠ 0 := (prod_pos fun a _ => Real.cosh_pos _).ne'
  simp only [mean, prob, Z, weight_flat he, ← mul_sum, sum_div]
  exact sum_congr rfl fun x _ => by rw [mul_div_mul_left _ _ hc]; ring

omit [Fintype X] [Nonempty X] in
/-- A feature times the weight changes the factor of its own coupling. -/
theorem flat_mul {e : κ → X → ℝ} (he : ∀ a x, e a x = 1 ∨ e a x = -1) (α β : κ → ℝ) (a : κ) (x : X) :
    (∏ c, (α c + β c * e c x)) * e a x = ∏ c, (Function.update α a (β a) c + Function.update β a (α a) c * e c x) := by
  rw [← mul_prod_erase univ _ (mem_univ a), ← mul_prod_erase univ (fun c => Function.update α a (β a) c + _) (mem_univ a), Function.update_self, Function.update_self]
  have h1 : ∏ c ∈ univ.erase a, (Function.update α a (β a) c + Function.update β a (α a) c * e c x) = ∏ c ∈ univ.erase a, (α c + β c * e c x) :=
    prod_congr rfl fun c hc => by rw [Function.update_of_ne (ne_of_mem_erase hc), Function.update_of_ne (ne_of_mem_erase hc)]
  rw [h1]
  rcases he a x with h | h <;> rw [h] <;> ring

omit [Nonempty X] in
/-- Products of features that average to zero, except for those of the sets in `K`. -/
theorem sum_expand (e : κ → X → ℝ) {K : Finset (Finset κ)} (hK : ∀ s : Finset κ, ∑ x, ∏ a ∈ s, e a x = if s ∈ K then (Fintype.card X : ℝ) else 0) (α β : κ → ℝ) :
    ∑ x, ∏ a, (α a + β a * e a x) = Fintype.card X * ∑ s ∈ K, (∏ a ∈ s, β a) * ∏ a ∈ univ \ s, α a := by
  have h1 : ∀ x, ∏ a, (α a + β a * e a x) = ∑ s : Finset κ, (∏ a ∈ s, β a) * (∏ a ∈ univ \ s, α a) * ∏ a ∈ s, e a x := fun x => by
    simp only [add_comm (α _)]
    rw [prod_add, powerset_univ]
    exact sum_congr rfl fun s _ => by rw [prod_mul_distrib]; ring
  simp only [h1]
  rw [sum_comm]
  simp only [← mul_sum, hK, mul_ite, mul_zero]
  rw [sum_ite_mem, univ_inter, ← sum_mul, mul_comm]

/-- The means of a feature and of two features, if only the empty product and that of all features do not average to zero (`r = 1`), or only the empty one (`r = 0`). -/
theorem means {e : κ → X → ℝ} (he : ∀ a x, e a x = 1 ∨ e a x = -1) {r : ℝ} (h : ∀ α β : κ → ℝ, ∑ x, ∏ a, (α a + β a * e a x) = Fintype.card X * (∏ a, α a + r * ∏ a, β a)) (J : κ → ℝ) :
    0 < 1 + r * ∏ c, Real.tanh (J c) ∧ (∀ a, mean e J (e a) = (Real.tanh (J a) + r * ∏ c ∈ univ.erase a, Real.tanh (J c)) / (1 + r * ∏ c, Real.tanh (J c))) ∧
      ∀ a b, a ≠ b → mean e J (fun x => e a x * e b x) = (Real.tanh (J a) * Real.tanh (J b) + r * ∏ c ∈ (univ.erase a).erase b, Real.tanh (J c)) / (1 + r * ∏ c, Real.tanh (J c)) := by
  have hX : (0 : ℝ) < Fintype.card X := by exact_mod_cast Fintype.card_pos
  have h0 : ∑ x, flat e J x = Fintype.card X * (1 + r * ∏ c, Real.tanh (J c)) := by
    have := h (fun _ => 1) fun a => Real.tanh (J a)
    rwa [prod_const_one] at this
  have hu : ∀ (α : κ → ℝ) (a : κ) (z : ℝ), ∏ c, Function.update α a z c = z * ∏ c ∈ univ.erase a, α c := fun α a z => by
    rw [← mul_prod_erase univ _ (mem_univ a), Function.update_self]
    exact congrArg _ (prod_congr rfl fun c hc => Function.update_of_ne (ne_of_mem_erase hc) _ _)
  refine ⟨?_, fun a => ?_, fun a b hab => ?_⟩
  · have := flat_sum_pos he J
    rw [h0] at this
    exact pos_of_mul_pos_right this hX.le
  · rw [mean_flat he, h0]
    simp only [flat, flat_mul he (fun _ => 1) (fun a => Real.tanh (J a)) a]
    rw [h, hu, hu, prod_const_one, mul_one, one_mul, mul_div_mul_left _ _ hX.ne']
  · rw [mean_flat he, h0]
    simp only [flat, ← mul_assoc, flat_mul he (fun _ => 1) (fun a => Real.tanh (J a)) a, flat_mul he _ _ b]
    rw [h, hu, hu, Function.update_of_ne hab.symm, Function.update_of_ne hab.symm, mul_div_mul_left _ _ hX.ne']
    have h1 : ∏ c ∈ univ.erase b, Function.update (fun _ : κ => (1 : ℝ)) a (Real.tanh (J a)) c = Real.tanh (J a) := by
      rw [← mul_prod_erase _ _ (mem_erase.2 ⟨hab, mem_univ a⟩), Function.update_self, prod_eq_one fun c hc => Function.update_of_ne (ne_of_mem_erase hc) _ _, mul_one]
    have h2 : ∏ c ∈ univ.erase b, Function.update (fun a => Real.tanh (J a)) a 1 c = ∏ c ∈ (univ.erase a).erase b, Real.tanh (J c) := by
      rw [← mul_prod_erase _ _ (mem_erase.2 ⟨hab, mem_univ a⟩), Function.update_self, one_mul, erase_right_comm]
      exact prod_congr rfl fun c hc => Function.update_of_ne (ne_of_mem_erase (mem_of_mem_erase hc)) _ _
    rw [h1, h2, one_mul, mul_comm (Real.tanh (J b))]

/-- The metric in both cases. -/
theorem metric {e : κ → X → ℝ} (he : ∀ a x, e a x = 1 ∨ e a x = -1) {r : ℝ} (hr : r = 0 ∨ r = 1) (h : ∀ α β : κ → ℝ, ∑ x, ∏ a, (α a + β a * e a x) = Fintype.card X * (∏ a, α a + r * ∏ a, β a)) (J : κ → ℝ) :
    (∀ a, fisher e J a a = (1 - Real.tanh (J a) ^ 2) * (1 - r * (∏ c ∈ univ.erase a, Real.tanh (J c)) ^ 2) / (1 + r * ∏ c, Real.tanh (J c)) ^ 2) ∧
      ∀ a b, a ≠ b → fisher e J a b = r * (∏ c ∈ (univ.erase a).erase b, Real.tanh (J c)) * (1 - Real.tanh (J a) ^ 2) * (1 - Real.tanh (J b) ^ 2) / (1 + r * ∏ c, Real.tanh (J c)) ^ 2 := by
  obtain ⟨h0, h1, h2⟩ := means he h J
  have hr2 : r ^ 2 = r := by rcases hr with rfl | rfl <;> norm_num
  refine ⟨fun a => ?_, fun a b hab => ?_⟩
  · have h3 : mean e J (fun x => e a x * e a x) = 1 := by
      have : (fun x => e a x * e a x) = fun _ => (1 : ℝ) := funext fun x => by rcases he a x with h | h <;> rw [h] <;> norm_num
      rw [this, mean_const]
    have h0' := h0.ne'
    rw [← mul_prod_erase univ _ (mem_univ a)] at h0'
    rw [fisher_eq_cov, h3, h1, ← mul_prod_erase univ _ (mem_univ a)]
    generalize ∏ c ∈ univ.erase a, Real.tanh (J c) = Q at *
    generalize Real.tanh (J a) = z at *
    have h4 : 1 - (z + r * Q) / (1 + r * (z * Q)) * ((z + r * Q) / (1 + r * (z * Q))) = ((1 + r * (z * Q)) ^ 2 - (z + r * Q) ^ 2) / (1 + r * (z * Q)) ^ 2 := by
      rw [div_mul_div_comm, ← pow_two, ← pow_two, eq_div_iff (pow_ne_zero 2 h0'), sub_mul, div_mul_cancel₀ _ (pow_ne_zero 2 h0'), one_mul]
    rw [h4]
    congr 1
    linear_combination (Q ^ 2 * (z ^ 2 - 1)) * hr2
  · have hb : ∏ c ∈ univ.erase a, Real.tanh (J c) = Real.tanh (J b) * ∏ c ∈ (univ.erase a).erase b, Real.tanh (J c) := (mul_prod_erase _ _ (mem_erase.2 ⟨hab.symm, mem_univ b⟩)).symm
    have ha : ∏ c ∈ univ.erase b, Real.tanh (J c) = Real.tanh (J a) * ∏ c ∈ (univ.erase a).erase b, Real.tanh (J c) := by
      rw [erase_right_comm]; exact (mul_prod_erase _ _ (mem_erase.2 ⟨hab, mem_univ a⟩)).symm
    have h0' := h0.ne'
    rw [← mul_prod_erase univ _ (mem_univ a), hb] at h0'
    rw [fisher_eq_cov, h2 a b hab, h1, h1, ← mul_prod_erase univ _ (mem_univ a), hb, ha]
    generalize ∏ c ∈ (univ.erase a).erase b, Real.tanh (J c) = Q at *
    field_simp
    ring

end Signs

/-! ### Spins on a graph -/

section Graph

variable {I κ : Type*} [Fintype I] [DecidableEq I] [Fintype κ] [DecidableEq κ]

/-- The product of the two spins of an edge. -/
def link (s t : κ → I) (a : κ) (x : I → Bool) : ℝ := sgn (x (s a)) * sgn (x (t a))

omit [Fintype I] [DecidableEq I] [Fintype κ] [DecidableEq κ] in
theorem link_sign (s t : κ → I) (a : κ) (x : I → Bool) : link s t a x = 1 ∨ link s t a x = -1 := sgn_mul_sgn _ _

/-- Turn the spin at `v`. -/
def turn (v : I) (x : I → Bool) : I → Bool := Function.update x v (!x v)

omit [Fintype I] in
theorem turn_turn (v : I) (x : I → Bool) : turn v (turn v x) = x := by simp [turn]

/-- The sign an edge gets when the spin at `v` turns. -/
def flip (s t : κ → I) (v : I) (a : κ) : ℝ := (if s a = v then -1 else 1) * if t a = v then -1 else 1

omit [Fintype I] [Fintype κ] [DecidableEq κ] in
theorem link_turn (s t : κ → I) (v : I) (a : κ) (x : I → Bool) : link s t a (turn v x) = flip s t v a * link s t a x := by
  have h : ∀ u, sgn (turn v x u) = (if u = v then -1 else 1) * sgn (x u) := fun u => by
    by_cases hu : u = v
    · subst hu; rw [turn, Function.update_self, ite_eq_left rfl]; cases x u <;> norm_num [sgn]
    · rw [turn, Function.update_of_ne hu, ite_eq_right hu, one_mul]
  rw [link, h, h, link, flip]; ring

omit [Fintype κ] [DecidableEq κ] in
/-- **A product of edges averages to zero** if a spin turns its sign. -/
theorem sum_zero (s t : κ → I) {A : Finset κ} {v : I} (h : ∏ a ∈ A, flip s t v a = -1) : ∑ x, ∏ a ∈ A, link s t a x = 0 := by
  have h1 : ∑ x, ∏ a ∈ A, link s t a x = ∑ x, ∏ a ∈ A, link s t a (turn v x) := (Equiv.sum_comp (Function.Involutive.toPerm (turn v) (turn_turn v)) fun x => ∏ a ∈ A, link s t a x).symm
  simp only [link_turn, prod_mul_distrib, h, ← mul_sum] at h1
  linarith

/-- **A graph without loops**: every nonempty set of edges has a variable that lies on exactly one of them. -/
def Forest (s t : κ → I) : Prop := ∀ A : Finset κ, A.Nonempty → ∃ a ∈ A, ∃ v, (s a = v ∧ t a ≠ v ∨ s a ≠ v ∧ t a = v) ∧ ∀ b ∈ A, b ≠ a → s b ≠ v ∧ t b ≠ v

theorem forest_expand {s t : κ → I} (h : Forest s t) (α β : κ → ℝ) : ∑ x, ∏ a, (α a + β a * link s t a x) = Fintype.card (I → Bool) * (∏ a, α a + 0 * ∏ a, β a) := by
  have hK : ∀ A : Finset κ, ∑ x, ∏ a ∈ A, link s t a x = if A ∈ ({∅} : Finset (Finset κ)) then (Fintype.card (I → Bool) : ℝ) else 0 := fun A => by
    rcases A.eq_empty_or_nonempty with rfl | hA
    · simp
    · rw [ite_eq_right (by rw [mem_singleton]; exact hA.ne_empty)]
      obtain ⟨a, ha, v, h1, h2⟩ := h A hA
      refine sum_zero s t (v := v) ?_
      rw [← mul_prod_erase A _ ha, prod_eq_one fun b hb => ?_, mul_one]
      · rcases h1 with ⟨h1, h3⟩ | ⟨h1, h3⟩ <;> simp [flip, h1, h3]
      · obtain ⟨h3, h4⟩ := h2 b (mem_of_mem_erase hb) (ne_of_mem_erase hb)
        simp [flip, h3, h4]
  rw [sum_expand _ hK, sum_singleton, prod_empty, sdiff_empty]; ring

/-- **On every tree the metric of the couplings is local**: diagonal, and each entry depends on its own coupling only. -/
theorem forest_metric {s t : κ → I} (h : Forest s t) (J : κ → ℝ) (a b : κ) : fisher (link s t) J a b = if a = b then 1 - Real.tanh (J a) ^ 2 else 0 := by
  obtain ⟨h1, h2⟩ := metric (link_sign s t) (Or.inl rfl) (forest_expand h) J
  split_ifs with hab
  · subst hab; rw [h1]; ring
  · rw [h2 a b hab]; ring

end Graph

/-! ### A loop of any length -/

section Loop

variable {n : ℕ}

/-- The edges of a loop with `n + 1` spins: `a` joins the spins `a` and `a + 1`. -/
def cycle (n : ℕ) : Fin (n + 1) → (Fin (n + 1) → Bool) → ℝ := link id fun a => a + 1

theorem cycle_expand (α β : Fin (n + 1) → ℝ) : ∑ x, ∏ a, (α a + β a * cycle n a x) = Fintype.card (Fin (n + 1) → Bool) * (∏ a, α a + 1 * ∏ a, β a) := by
  have hK : ∀ A : Finset (Fin (n + 1)), ∑ x, ∏ a ∈ A, cycle n a x = if A ∈ ({∅, univ} : Finset (Finset (Fin (n + 1)))) then (Fintype.card (Fin (n + 1) → Bool) : ℝ) else 0 := fun A => by
    by_cases h : ∀ a, a ∈ A ↔ a + 1 ∈ A
    · have h1 : ∀ a, a ∈ A ↔ (0 : Fin (n + 1)) ∈ A := fun a => by
        induction a using Fin.induction with
        | zero => rfl
        | succ a ih => rw [← ih, h a.castSucc, Fin.coeSucc_eq_succ]
      by_cases h0 : (0 : Fin (n + 1)) ∈ A
      · have hA : A = univ := eq_univ_iff_forall.2 fun a => (h1 a).2 h0
        rw [hA, ite_eq_left (by simp)]
        have h2 : ∀ x : Fin (n + 1) → Bool, ∏ a, cycle n a x = 1 := fun x => by
          have h3 : ∏ a, sgn (x (a + 1)) = ∏ a, sgn (x a) := Equiv.prod_comp (Equiv.addRight (1 : Fin (n + 1))) fun a => sgn (x a)
          simp only [cycle, link, prod_mul_distrib, id]
          rw [h3, ← prod_mul_distrib]
          exact prod_eq_one fun a _ => by cases x a <;> norm_num [sgn]
        simp [h2]
      · have hA : A = ∅ := eq_empty_iff_forall_notMem.2 fun a ha => h0 ((h1 a).1 ha)
        rw [hA, ite_eq_left (by simp)]; simp
    · rw [ite_eq_right]
      · push Not at h
        obtain ⟨a, ha⟩ := h
        have hne : a ≠ a + 1 := fun h => by rw [← h] at ha; tauto
        refine sum_zero id (fun a => a + 1) (v := a + 1) ?_
        have hf : ∀ c, flip id (fun a : Fin (n + 1) => a + 1) (a + 1) c = (if c = a + 1 then -1 else 1) * if c = a then -1 else 1 := fun c => by rw [flip]; simp
        simp only [hf, prod_mul_distrib, prod_ite_eq']
        rcases ha with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> simp [h1, h2]
      · intro h1
        rw [mem_insert, mem_singleton] at h1
        rcases h1 with h1 | h1 <;> exact h fun a => by simp [h1]
  rw [sum_expand _ hK, sum_pair univ_nonempty.ne_empty.symm]; simp

/-- The product of all couplings, as `tanh`. -/
noncomputable def around (J : Fin (n + 1) → ℝ) : ℝ := ∏ c, Real.tanh (J c)

theorem around_pos (J : Fin (n + 1) → ℝ) : 0 < 1 + around J := by
  have := (means (link_sign _ _) cycle_expand J).1
  rwa [one_mul] at this

/-- **The entry between two couplings of a loop** carries the product of all other ones. -/
theorem loop_offdiag (J : Fin (n + 1) → ℝ) {a b : Fin (n + 1)} (hab : a ≠ b) :
    fisher (cycle n) J a b = (∏ c ∈ (univ.erase a).erase b, Real.tanh (J c)) * (1 - Real.tanh (J a) ^ 2) * (1 - Real.tanh (J b) ^ 2) / (1 + around J) ^ 2 := by
  have := (metric (link_sign _ _) (Or.inr rfl) cycle_expand J).2 a b hab
  simp only [one_mul] at this
  exact this

/-- **The entry of one coupling of a loop.** -/
theorem loop_diag (J : Fin (n + 1) → ℝ) (a : Fin (n + 1)) :
    fisher (cycle n) J a a = (1 - Real.tanh (J a) ^ 2) * (1 - (∏ c ∈ univ.erase a, Real.tanh (J c)) ^ 2) / (1 + around J) ^ 2 := by
  have := (metric (link_sign _ _) (Or.inr rfl) cycle_expand J).1 a
  simp only [one_mul] at this
  exact this

/-- **A loop adds one product.** If no coupling is zero, the metric is a diagonal matrix plus a multiple of `u a * u b` with `u a = (1 - tanh² J a) / tanh J a`. The loop enters only through the product of all couplings. -/
theorem loop_split (J : Fin (n + 1) → ℝ) (h : ∀ a, Real.tanh (J a) ≠ 0) (a b : Fin (n + 1)) : fisher (cycle n) J a b =
    (if a = b then (1 - Real.tanh (J a) ^ 2) * (1 - around J / Real.tanh (J a) ^ 2) / (1 + around J) else 0) +
      around J / (1 + around J) ^ 2 * ((1 - Real.tanh (J a) ^ 2) / Real.tanh (J a)) * ((1 - Real.tanh (J b) ^ 2) / Real.tanh (J b)) := by
  have hP := (around_pos J).ne'
  have ha := h a
  have hb := h b
  have h1 : around J = Real.tanh (J a) * ∏ c ∈ univ.erase a, Real.tanh (J c) := (mul_prod_erase univ _ (mem_univ a)).symm
  split_ifs with hab
  · subst hab
    have h2 : ∏ c ∈ univ.erase a, Real.tanh (J c) = around J / Real.tanh (J a) := by rw [h1]; field_simp
    rw [loop_diag, h2]
    field_simp
    ring
  · have h2 : ∏ c ∈ (univ.erase a).erase b, Real.tanh (J c) = around J / (Real.tanh (J a) * Real.tanh (J b)) := by
      rw [h1, ← mul_prod_erase (univ.erase a) _ (mem_erase.2 ⟨Ne.symm hab, mem_univ b⟩)]; field_simp
    rw [loop_offdiag J hab, h2]
    field_simp
    ring

theorem abs_prod_le (J : Fin (n + 1) → ℝ) {ρ : ℝ} (h : ∀ a, |Real.tanh (J a)| ≤ ρ) (A : Finset (Fin (n + 1))) : |∏ c ∈ A, Real.tanh (J c)| ≤ ρ ^ A.card := by
  rw [abs_prod]
  rw [← prod_const]
  gcongr with c
  exact h c

theorem tanh_sq_le (x : ℝ) : 0 ≤ 1 - Real.tanh x ^ 2 ∧ 1 - Real.tanh x ^ 2 ≤ 1 := by
  have := (sq_lt_one_iff_abs_lt_one _).2 (Real.abs_tanh_lt_one x)
  constructor <;> nlinarith [sq_nonneg (Real.tanh x)]

theorem around_sq_ge (J : Fin (n + 1) → ℝ) {ρ : ℝ} (h1 : ρ < 1) (h : ∀ a, |Real.tanh (J a)| ≤ ρ) : 0 < (1 - ρ ^ (n + 1)) ^ 2 ∧ (1 - ρ ^ (n + 1)) ^ 2 ≤ (1 + around J) ^ 2 := by
  have h0 : 0 ≤ ρ := (abs_nonneg _).trans (h 0)
  have h2 : ρ ^ (n + 1) < 1 := pow_lt_one₀ h0 h1 (Nat.succ_ne_zero n)
  have h3 := abs_prod_le J h univ
  rw [card_univ, Fintype.card_fin] at h3
  have h4 := (abs_le.1 h3).1
  exact ⟨by have : 0 < 1 - ρ ^ (n + 1) := by linarith
            positivity, pow_le_pow_left₀ (by linarith) (by change _ ≤ 1 + ∏ c, Real.tanh (J c); linarith) 2⟩

/-- **The entries that the local metric leaves out** fall exponentially with the length of the loop. -/
theorem loop_error_offdiag (J : Fin (n + 1) → ℝ) {ρ : ℝ} (h1 : ρ < 1) (h : ∀ a, |Real.tanh (J a)| ≤ ρ) {a b : Fin (n + 1)} (hab : a ≠ b) : |fisher (cycle n) J a b| ≤ ρ ^ (n - 1) / (1 - ρ ^ (n + 1)) ^ 2 := by
  obtain ⟨h2, h3⟩ := around_sq_ge J h1 h
  have h4 := abs_prod_le J h ((univ.erase a).erase b)
  rw [card_erase_of_mem (mem_erase.2 ⟨hab.symm, mem_univ b⟩), card_erase_of_mem (mem_univ a), card_univ, Fintype.card_fin, Nat.add_sub_cancel] at h4
  have ha := tanh_sq_le (J a)
  have hb := tanh_sq_le (J b)
  rw [loop_offdiag J hab, abs_div, abs_of_pos (h2.trans_le h3), abs_mul, abs_mul, abs_of_nonneg ha.1, abs_of_nonneg hb.1]
  refine div_le_div₀ ((abs_nonneg _).trans h4) ?_ h2 h3
  calc _ ≤ |∏ c ∈ (univ.erase a).erase b, Real.tanh (J c)| * 1 * 1 := by
        refine mul_le_mul (mul_le_mul_of_nonneg_left ha.2 (abs_nonneg _)) hb.2 hb.1 (by positivity)
    _ ≤ _ := by rw [mul_one, mul_one]; exact h4

/-- **The error of the local entry** `1 - tanh² J`, relative to it, falls exponentially with the length of the loop. -/
theorem loop_error_diag (J : Fin (n + 1) → ℝ) {ρ : ℝ} (h1 : ρ < 1) (h : ∀ a, |Real.tanh (J a)| ≤ ρ) (a : Fin (n + 1)) :
    |fisher (cycle n) J a a - (1 - Real.tanh (J a) ^ 2)| ≤ (1 - Real.tanh (J a) ^ 2) * (4 * ρ ^ n / (1 - ρ ^ (n + 1)) ^ 2) := by
  obtain ⟨h2, h3⟩ := around_sq_ge J h1 h
  have h0 : 0 ≤ ρ := (abs_nonneg _).trans (h 0)
  have h4 := abs_prod_le J h (univ.erase a)
  rw [card_erase_of_mem (mem_univ a), card_univ, Fintype.card_fin, Nat.add_sub_cancel] at h4
  have ha := tanh_sq_le (J a)
  have hP := (around_pos J).ne'
  have h5 : around J = Real.tanh (J a) * ∏ c ∈ univ.erase a, Real.tanh (J c) := (mul_prod_erase univ _ (mem_univ a)).symm
  have h6 : |around J| ≤ |∏ c ∈ univ.erase a, Real.tanh (J c)| := by
    rw [h5, abs_mul]; exact mul_le_of_le_one_left (abs_nonneg _) (Real.abs_tanh_lt_one _).le
  have h7 : ρ ^ n ≤ 1 := pow_le_one₀ h0 h1.le
  rw [loop_diag]
  generalize ∏ c ∈ univ.erase a, Real.tanh (J c) = Q at *
  have e : (1 - Real.tanh (J a) ^ 2) * (1 - Q ^ 2) / (1 + around J) ^ 2 - (1 - Real.tanh (J a) ^ 2) = (1 - Real.tanh (J a) ^ 2) * (-(Q ^ 2 + 2 * around J + around J ^ 2) / (1 + around J) ^ 2) := by field_simp; ring
  rw [e, abs_mul, abs_of_nonneg ha.1]
  refine mul_le_mul_of_nonneg_left ?_ ha.1
  rw [abs_div, abs_neg, abs_of_pos (h2.trans_le h3)]
  refine div_le_div₀ (by positivity) ?_ h2 h3
  have h8 : Q ^ 2 ≤ ρ ^ n := by rw [← sq_abs]; nlinarith [abs_nonneg Q]
  have h9 : around J ^ 2 ≤ ρ ^ n := by rw [← sq_abs]; nlinarith [abs_nonneg Q, abs_nonneg (around J)]
  have h10 := abs_le.1 (h6.trans h4)
  rw [abs_le]
  constructor <;> nlinarith [sq_nonneg Q, sq_nonneg (around J), h10.1, h10.2]

end Loop

/-! ### Hidden variables -/

section Hidden

variable {X Y κ : Type*} [Fintype X] [Nonempty X] [Fintype Y] [DecidableEq Y] [Fintype κ] [DecidableEq κ]

/-- The part of a sum with the observation `y`. -/
noncomputable def seen (φ : κ → X → ℝ) (θ : κ → ℝ) (o : X → Y) (y : Y) (f : X → ℝ) : ℝ := ∑ x, if o x = y then weight φ θ x * f x else 0

/-- The probability of the observation `y`, that is, the model evidence. -/
noncomputable def evidence (φ : κ → X → ℝ) (θ : κ → ℝ) (o : X → Y) (y : Y) : ℝ := seen φ θ o y (fun _ => 1) / Z φ θ

/-- The expectation of `f`, given the observation `y`. -/
noncomputable def given (φ : κ → X → ℝ) (θ : κ → ℝ) (o : X → Y) (y : Y) (f : X → ℝ) : ℝ := seen φ θ o y f / seen φ θ o y fun _ => 1

/-- The derivative of the logarithm of the evidence. -/
noncomputable def observedScore (φ : κ → X → ℝ) (θ : κ → ℝ) (o : X → Y) (a : κ) (y : Y) : ℝ := deriv (fun t : ℝ => Real.log (evidence φ (Function.update θ a t) o y)) (θ a)

/-- The Fisher metric of the evidence. -/
noncomputable def observed (φ : κ → X → ℝ) (θ : κ → ℝ) (o : X → Y) (a b : κ) : ℝ := ∑ y, evidence φ θ o y * (observedScore φ θ o a y * observedScore φ θ o b y)

variable (φ : κ → X → ℝ) (θ : κ → ℝ) (o : X → Y)

omit [Nonempty X] [Fintype Y] [DecidableEq κ] in
theorem seen_pos {y : Y} (h : ∃ x, o x = y) : 0 < seen φ θ o y fun _ => 1 := by
  obtain ⟨x, hx⟩ := h
  refine sum_pos' (fun x _ => ?_) ⟨x, mem_univ x, ?_⟩
  · split_ifs
    · rw [mul_one]; exact (weight_pos φ θ x).le
    · exact le_rfl
  · rw [ite_eq_left hx, mul_one]; exact weight_pos φ θ x

omit [Nonempty X] [Fintype Y] [DecidableEq κ] in
theorem seen_empty {y : Y} (h : ¬ ∃ x, o x = y) (f : X → ℝ) : seen φ θ o y f = 0 := sum_eq_zero fun x _ => ite_eq_right fun hx => h ⟨x, hx⟩

omit [Nonempty X] [DecidableEq κ] in
/-- The observations together give all. -/
theorem sum_seen (f : X → ℝ) : ∑ y, seen φ θ o y f = Z φ θ * mean φ θ f := by
  simp only [seen]
  rw [sum_comm, mean, mul_sum]
  refine sum_congr rfl fun x _ => ?_
  rw [sum_ite_eq univ (o x), ite_eq_left (mem_univ _), prob]
  by_cases h : Z φ θ = 0
  · have : weight φ θ x = 0 := (sum_eq_zero_iff_of_nonneg fun x _ => (weight_pos φ θ x).le).1 h x (mem_univ x)
    exact absurd this (weight_pos φ θ x).ne'
  · field_simp

omit [Fintype Y] in
/-- **The score of the evidence** is the mean of the feature given the observation, minus its mean. -/
theorem observedScore_eq (a : κ) {y : Y} (h : ∃ x, o x = y) : observedScore φ θ o a y = given φ θ o y (φ a) - mean φ θ (φ a) := by
  have h1 : HasDerivAt (fun t : ℝ => seen φ (Function.update θ a t) o y fun _ => 1) (seen φ θ o y (φ a)) (θ a) := by
    refine HasDerivAt.fun_sum fun x _ => ?_
    split_ifs
    · simpa only [mul_one] using hasDerivAt_weight φ θ a x
    · exact hasDerivAt_const _ _
  have h2 : HasDerivAt (fun t : ℝ => Z φ (Function.update θ a t)) (∑ y, weight φ θ y * φ a y) (θ a) := HasDerivAt.fun_sum fun y _ => hasDerivAt_weight φ θ a y
  have e : (fun t : ℝ => Real.log (evidence φ (Function.update θ a t) o y)) = fun t => Real.log (seen φ (Function.update θ a t) o y fun _ => 1) - Real.log (Z φ (Function.update θ a t)) :=
    funext fun t => Real.log_div (seen_pos _ _ _ h).ne' (Z_pos _ _).ne'
  have h3 := (h1.log (seen_pos _ _ _ h).ne').sub (h2.log (Z_pos _ _).ne')
  rw [observedScore, e]
  refine h3.deriv.trans ?_
  simp only [Function.update_eq_self]
  rw [given, mean, sum_div]
  exact congrArg _ (sum_congr rfl fun y _ => by rw [prob]; ring)

/-- The covariance of two features, given the observation. -/
noncomputable def givenCov (y : Y) (a b : κ) : ℝ := given φ θ o y (fun x => φ a x * φ b x) - given φ θ o y (φ a) * given φ θ o y (φ b)

/-- **The metric with hidden variables** is the metric of all variables minus the mean of the covariance that the observation leaves. -/
theorem observed_eq (a b : κ) : observed φ θ o a b = fisher φ θ a b - ∑ y, evidence φ θ o y * givenCov φ θ o y a b := by
  have hZ := (Z_pos φ θ).ne'
  have h1 : ∀ f : X → ℝ, ∑ y, seen φ θ o y f / Z φ θ = mean φ θ f := fun f => by rw [← sum_div, sum_seen, mul_div_cancel_left₀ _ hZ]
  have h2 : ∀ y, evidence φ θ o y * (observedScore φ θ o a y * observedScore φ θ o b y) + evidence φ θ o y * givenCov φ θ o y a b =
      seen φ θ o y (fun x => φ a x * φ b x) / Z φ θ - mean φ θ (φ b) * (seen φ θ o y (φ a) / Z φ θ) - mean φ θ (φ a) * (seen φ θ o y (φ b) / Z φ θ) +
        mean φ θ (φ a) * mean φ θ (φ b) * (seen φ θ o y (fun _ => 1) / Z φ θ) := fun y => by
    by_cases h : ∃ x, o x = y
    · have h3 := (seen_pos φ θ o h).ne'
      rw [observedScore_eq φ θ o a h, observedScore_eq φ θ o b h, givenCov, given, given, given, evidence]
      field_simp; ring
    · simp only [evidence, seen_empty φ θ o h]; ring
  rw [eq_sub_iff_add_eq, observed, ← sum_add_distrib]
  simp only [h2, sum_add_distrib, sum_sub_distrib, ← mul_sum, h1]
  rw [fisher_eq_cov, mean_const]; ring

omit [Nonempty X] [Fintype Y] [DecidableEq κ] in
/-- The conditional covariance is positive semidefinite. -/
theorem givenCov_nonneg {y : Y} (h : ∃ x, o x = y) (v : κ → ℝ) : 0 ≤ ∑ a, ∑ b, v a * v b * givenCov φ θ o y a b := by
  obtain ⟨g, hg⟩ : ∃ g : X → ℝ, g = fun x => ∑ a, v a * φ a x := ⟨_, rfl⟩
  have hs := seen_pos φ θ o h
  have hlin : ∀ (c : κ → ℝ) (f : κ → X → ℝ), ∑ a, c a * given φ θ o y (f a) = given φ θ o y fun x => ∑ a, c a * f a x := fun c f => by
    simp only [given, seen, ← mul_div_assoc, ← sum_div, mul_sum]
    rw [sum_comm]
    refine congrArg (· / _) (sum_congr rfl fun x _ => ?_)
    split_ifs
    · exact sum_congr rfl fun a _ => by ring
    · simp
  have h1 : ∑ a, ∑ b, v a * v b * givenCov φ θ o y a b = given φ θ o y (fun x => g x ^ 2) - given φ θ o y g ^ 2 := by
    have e1 : ∀ a, ∑ b, v a * v b * givenCov φ θ o y a b = v a * given φ θ o y (fun x => φ a x * g x) - v a * given φ θ o y (φ a) * given φ θ o y g := fun a => by
      have e2 : ∑ b, v b * given φ θ o y (fun x => φ a x * φ b x) = given φ θ o y fun x => φ a x * g x := by
        rw [hlin, hg]; exact congrArg _ (funext fun x => by rw [mul_sum]; exact sum_congr rfl fun b _ => by ring)
      have e3 : ∑ b, v b * given φ θ o y (φ b) = given φ θ o y g := by rw [hlin, hg]
      rw [← e2, ← e3, mul_sum, mul_sum, ← sum_sub_distrib]
      exact sum_congr rfl fun b _ => by rw [givenCov]; ring
    simp only [e1, sum_sub_distrib, ← sum_mul]
    rw [hlin, hlin, pow_two]
    have e4 : (fun x => ∑ a, v a * (φ a x * g x)) = fun x => g x ^ 2 := funext fun x => by
      rw [pow_two]; nth_rewrite 2 [hg]; rw [sum_mul]; exact sum_congr rfl fun a _ => by ring
    rw [e4, ← hg]
  have h2 : given φ θ o y (fun x => g x ^ 2) - given φ θ o y g ^ 2 = seen φ θ o y (fun x => (g x - given φ θ o y g) ^ 2) / seen φ θ o y fun _ => 1 := by
    obtain ⟨m, hm⟩ : ∃ m, m = given φ θ o y g := ⟨_, rfl⟩
    have e1 : seen φ θ o y (fun x => (g x - m) ^ 2) = seen φ θ o y (fun x => g x ^ 2) - 2 * m * seen φ θ o y g + m ^ 2 * seen φ θ o y fun _ => 1 := by
      simp only [seen, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
      refine sum_congr rfl fun x _ => ?_
      split_ifs <;> ring
    have e2 : seen φ θ o y g = m * seen φ θ o y fun _ => 1 := by rw [hm, given, div_mul_cancel₀ _ hs.ne']
    rw [← hm, e1, e2, given]
    field_simp; ring
  rw [h1, h2]
  refine div_nonneg (sum_nonneg fun x _ => ?_) hs.le
  split_ifs
  · exact mul_nonneg (weight_pos φ θ x).le (sq_nonneg _)
  · exact le_rfl

/-- **Hiding variables never makes the metric larger.** -/
theorem observed_le (v : κ → ℝ) : ∑ a, ∑ b, v a * v b * observed φ θ o a b ≤ ∑ a, ∑ b, v a * v b * fisher φ θ a b := by
  have h1 : ∑ a, ∑ b, v a * v b * fisher φ θ a b - ∑ a, ∑ b, v a * v b * observed φ θ o a b = ∑ y, evidence φ θ o y * ∑ a, ∑ b, v a * v b * givenCov φ θ o y a b := by
    have e : ∀ a b, v a * v b * fisher φ θ a b - v a * v b * observed φ θ o a b = ∑ y, evidence φ θ o y * (v a * v b * givenCov φ θ o y a b) := fun a b => by
      rw [observed_eq, mul_sub, sub_sub_cancel, mul_sum]
      exact sum_congr rfl fun y _ => by ring
    simp only [← sum_sub_distrib, e, mul_sum]
    refine Eq.trans (sum_congr rfl fun a _ => sum_comm) sum_comm
  have h2 : 0 ≤ ∑ y, evidence φ θ o y * ∑ a, ∑ b, v a * v b * givenCov φ θ o y a b := sum_nonneg fun y _ => by
    by_cases h : ∃ x, o x = y
    · exact mul_nonneg (div_nonneg (seen_pos φ θ o h).le (Z_pos φ θ).le) (givenCov_nonneg φ θ o h v)
    · rw [evidence, seen_empty φ θ o h, zero_div, zero_mul]
  linarith

end Hidden

/-! ### A chain that is observed at its ends -/

section Ends

variable {n : ℕ}

/-- The edges of a chain with `n + 2` spins: `a` joins the spins `a` and `a + 1`. -/
def path (n : ℕ) : Fin (n + 1) → (Fin (n + 2) → Bool) → ℝ := link Fin.castSucc Fin.succ

/-- The two end spins. -/
def ends (x : Fin (n + 2) → Bool) : Bool × Bool := (x 0, x (Fin.last _))

theorem path_forest (n : ℕ) : Forest (Fin.castSucc : Fin (n + 1) → Fin (n + 2)) Fin.succ := fun A hA => by
  refine ⟨A.max' hA, A.max'_mem hA, (A.max' hA).succ, Or.inr ⟨(Fin.castSucc_lt_succ (i := A.max' hA)).ne, rfl⟩, fun b hb hne => ?_⟩
  have h1 : b < A.max' hA := lt_of_le_of_ne (A.le_max' b hb) hne
  refine ⟨fun h => ?_, fun h => hne (Fin.succ_injective _ h)⟩
  have h2 := congrArg Fin.val h
  have h3 := Fin.lt_def.1 h1
  simp only [Fin.val_castSucc, Fin.val_succ] at h2
  omega

theorem path_prod (x : Fin (n + 2) → Bool) : ∏ a, path n a x = sgn (x 0) * sgn (x (Fin.last _)) := by
  have hs : ∀ b, sgn b * sgn b = 1 := fun b => by cases b <;> norm_num [sgn]
  have h1 : (∏ a : Fin (n + 1), sgn (x a.castSucc)) * sgn (x (Fin.last _)) = sgn (x 0) * ∏ a : Fin (n + 1), sgn (x a.succ) := by
    rw [← Fin.prod_univ_castSucc (fun a => sgn (x a)), Fin.prod_univ_succ]
  have h2 : (∏ a : Fin (n + 1), sgn (x a.succ)) * ∏ a : Fin (n + 1), sgn (x a.succ) = 1 := by rw [← prod_mul_distrib]; exact prod_eq_one fun a _ => hs _
  simp only [path, link, prod_mul_distrib]
  calc _ = (∏ a : Fin (n + 1), sgn (x a.castSucc)) * sgn (x (Fin.last _)) * (∏ a : Fin (n + 1), sgn (x a.succ)) * sgn (x (Fin.last _)) := by
        linear_combination (-(∏ a : Fin (n + 1), sgn (x a.castSucc)) * ∏ a : Fin (n + 1), sgn (x a.succ)) * hs (x (Fin.last _))
    _ = _ := by rw [h1]; linear_combination (sgn (x 0) * sgn (x (Fin.last _))) * h2

/-- The sum over the hidden spins. -/
theorem ends_sum (α β : Fin (n + 1) → ℝ) (y : Bool × Bool) : ∑ x, (if ends x = y then ∏ a, (α a + β a * path n a x) else 0) =
    (Fintype.card (Fin (n + 2) → Bool) : ℝ) / 4 * (∏ a, α a + sgn y.1 * sgn y.2 * ∏ a, β a) := by
  have hi : ∀ x : Fin (n + 2) → Bool, (if ends x = y then ∏ a, (α a + β a * path n a x) else 0) = 1 / 4 * (∏ a, (α a + β a * path n a x) + sgn y.1 * (sgn (x 0) * ∏ a, (α a + β a * path n a x)) +
      sgn y.2 * (sgn (x (Fin.last _)) * ∏ a, (α a + β a * path n a x)) + sgn y.1 * sgn y.2 * ∏ a, (β a + α a * path n a x)) := fun x => by
    have h1 : ∏ a, (β a + α a * path n a x) = sgn (x 0) * sgn (x (Fin.last _)) * ∏ a, (α a + β a * path n a x) := by
      rw [← path_prod, ← prod_mul_distrib]
      refine prod_congr rfl fun a _ => ?_
      rcases link_sign Fin.castSucc Fin.succ a x with h | h <;> rw [path, h] <;> ring
    rw [h1]
    obtain ⟨y1, y2⟩ := y
    generalize ∏ a, (α a + β a * path n a x) = Q
    simp only [ends, Prod.mk.injEq]
    cases x 0 <;> cases x (Fin.last _) <;> cases y1 <;> cases y2 <;> norm_num [sgn] <;> ring
  have h0 : ∀ v : Fin (n + 2), ∑ x : Fin (n + 2) → Bool, sgn (x v) * ∏ a, (α a + β a * path n a x) = 0 := fun v => by
    let σ : Equiv.Perm (Fin (n + 2) → Bool) := Function.Involutive.toPerm (fun x u => !x u) fun x => by simp
    have hs : ∀ b, sgn (!b) = -sgn b := fun b => by cases b <;> norm_num [sgn]
    have h3 : ∀ a x, path n a (σ x) = path n a x := fun a x => by
      change sgn (!x _) * sgn (!x _) = sgn (x _) * sgn (x _); rw [hs, hs, neg_mul_neg]
    have h1 := Equiv.sum_comp σ fun x : Fin (n + 2) → Bool => sgn (x v) * ∏ a, (α a + β a * path n a x)
    have h2 : ∀ x : Fin (n + 2) → Bool, sgn (σ x v) * ∏ a, (α a + β a * path n a (σ x)) = -(sgn (x v) * ∏ a, (α a + β a * path n a x)) := fun x => by
      simp only [h3]
      change sgn (!x v) * _ = _
      rw [hs, neg_mul]
    simp only [h2, sum_neg_distrib] at h1
    linarith
  simp only [hi, ← mul_sum, sum_add_distrib, h0]
  have h1 := forest_expand (path_forest n) α β
  have h2 := forest_expand (path_forest n) β α
  change ∑ x, ∏ a, (α a + β a * path n a x) = _ at h1
  change ∑ x, ∏ a, (β a + α a * path n a x) = _ at h2
  rw [h1, h2]; ring

theorem abs_around_lt (J : Fin (n + 1) → ℝ) : |around J| < 1 := by
  have h1 := abs_prod_le J (fun a => (Real.abs_tanh_lt_one (J a)).le) (univ.erase 0)
  rw [one_pow] at h1
  rw [around, ← mul_prod_erase univ _ (mem_univ 0), abs_mul]
  exact (mul_le_of_le_one_right (abs_nonneg _) h1).trans_lt (Real.abs_tanh_lt_one _)

/-- What a coupling contributes: `1 - tanh²` of it, times the `tanh` of all others. -/
noncomputable def passed (J : Fin (n + 1) → ℝ) (a : Fin (n + 1)) : ℝ := (1 - Real.tanh (J a) ^ 2) * ∏ c ∈ univ.erase a, Real.tanh (J c)

/-- **A chain that is observed at its ends**: the metric of the couplings is a single product. -/
theorem ends_metric (J : Fin (n + 1) → ℝ) (a b : Fin (n + 1)) : observed (path n) J ends a b = passed J a * passed J b / (1 - around J ^ 2) := by
  have he : ∀ a x, path n a x = 1 ∨ path n a x = -1 := link_sign _ _
  have hc : ∏ a, Real.cosh (J a) ≠ 0 := (prod_pos fun a _ => Real.cosh_pos _).ne'
  have hX : (Fintype.card (Fin (n + 2) → Bool) : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have hP := abs_lt.1 (abs_around_lt J)
  have hseen : ∀ y f, seen (path n) J ends y f = (∏ a, Real.cosh (J a)) * ∑ x, if ends x = y then flat (path n) J x * f x else 0 := fun y f => by
    rw [seen, mul_sum]
    refine sum_congr rfl fun x _ => ?_
    split_ifs
    · rw [weight_flat he, mul_assoc]
    · rw [mul_zero]
  have hu : ∀ (α : Fin (n + 1) → ℝ) (a : Fin (n + 1)) (z : ℝ), ∏ c, Function.update α a z c = z * ∏ c ∈ univ.erase a, α c := fun α a z => by
    rw [← mul_prod_erase univ _ (mem_univ a), Function.update_self]
    exact congrArg _ (prod_congr rfl fun c hc => Function.update_of_ne (ne_of_mem_erase hc) _ _)
  have h1 : ∀ y, seen (path n) J ends y (fun _ => 1) = (∏ a, Real.cosh (J a)) * ((Fintype.card (Fin (n + 2) → Bool) : ℝ) / 4 * (1 + sgn y.1 * sgn y.2 * around J)) := fun y => by
    have := ends_sum (fun _ => 1) (fun a => Real.tanh (J a)) y
    rw [prod_const_one] at this
    rw [hseen]; simp only [mul_one, flat]; rw [this]; rfl
  have h2 : ∀ y a, seen (path n) J ends y (path n a) =
      (∏ a, Real.cosh (J a)) * ((Fintype.card (Fin (n + 2) → Bool) : ℝ) / 4 * (Real.tanh (J a) + sgn y.1 * sgn y.2 * ∏ c ∈ univ.erase a, Real.tanh (J c))) := fun y a => by
    have := ends_sum (Function.update (fun _ => 1) a (Real.tanh (J a))) (Function.update (fun a => Real.tanh (J a)) a 1) y
    rw [hu, hu, prod_const_one, mul_one, one_mul] at this
    rw [hseen]; simp only [flat, flat_mul he (fun _ => 1) (fun a => Real.tanh (J a)) a]; rw [this]
  have hZ : Z (path n) J = (∏ a, Real.cosh (J a)) * Fintype.card (Fin (n + 2) → Bool) := by
    have := forest_expand (path_forest n) (fun _ => 1) fun a => Real.tanh (J a)
    rw [prod_const_one, zero_mul, add_zero, mul_one] at this
    simp only [Z, weight_flat he, ← mul_sum]; exact congrArg _ this
  have hm : ∀ a, mean (path n) J (path n a) = Real.tanh (J a) := fun a => by
    have := (means he (forest_expand (path_forest n)) J).2.1 a
    rw [zero_mul, zero_mul, add_zero, add_zero, div_one] at this; exact this
  have hy : ∀ y : Bool × Bool, ∃ x : Fin (n + 2) → Bool, ends x = y := fun y => by
    refine ⟨fun u => if u = 0 then y.1 else y.2, ?_⟩
    simp [ends, Fin.last_eq_zero_iff]
  have hs : ∀ y : Bool × Bool, sgn y.1 * sgn y.2 = 1 ∨ sgn y.1 * sgn y.2 = -1 := fun y => sgn_mul_sgn _ _
  have ha : ∀ a, around J = Real.tanh (J a) * ∏ c ∈ univ.erase a, Real.tanh (J c) := fun a => (mul_prod_erase univ _ (mem_univ a)).symm
  have h3 : ∀ y : Bool × Bool, 1 + sgn y.1 * sgn y.2 * around J ≠ 0 := fun y => by rcases hs y with h | h <;> rw [h] <;> [skip; skip] <;> intro h4 <;> linarith [hP.1, hP.2]
  have h4 : ∀ y a, observedScore (path n) J ends a y = sgn y.1 * sgn y.2 * passed J a / (1 + sgn y.1 * sgn y.2 * around J) := fun y a => by
    have h5 := h3 y
    rw [observedScore_eq _ _ _ a (hy y), hm, given, h1, h2, mul_div_mul_left _ _ hc, mul_div_mul_left _ _ (by positivity), div_sub' h5, passed]
    congr 1
    rw [ha a]; ring
  have h5 : ∀ y, evidence (path n) J ends y = (1 + sgn y.1 * sgn y.2 * around J) / 4 := fun y => by rw [evidence, h1, hZ, mul_div_mul_left _ _ hc]; field_simp
  have h6 : ∀ y, evidence (path n) J ends y * (observedScore (path n) J ends a y * observedScore (path n) J ends b y) = passed J a * passed J b / (4 * (1 + sgn y.1 * sgn y.2 * around J)) := fun y => by
    have h7 := h3 y
    have h8 : (sgn y.1 * sgn y.2) ^ 2 = 1 := by rcases hs y with h | h <;> rw [h] <;> norm_num
    rw [h4, h4, h5]
    generalize sgn y.1 * sgn y.2 = σ at *
    have h9 : (1 + σ * around J) / 4 * (σ * passed J a / (1 + σ * around J) * (σ * passed J b / (1 + σ * around J))) = σ ^ 2 * (passed J a * passed J b) / (4 * (1 + σ * around J)) := by field_simp
    rw [h9, h8, one_mul]
  simp only [observed, h6, Fintype.sum_prod_type, Fintype.sum_bool, sgn]
  have p1 : 1 + around J ≠ 0 := by linarith [hP.1]
  have p2 : 1 - around J ≠ 0 := by linarith [hP.2]
  have p3 : 1 - around J ^ 2 ≠ 0 := by rw [show 1 - around J ^ 2 = (1 + around J) * (1 - around J) by ring]; exact mul_ne_zero p1 p2
  have p4 : 1 + -around J ≠ 0 := by rwa [← sub_eq_add_neg]
  norm_num
  field_simp
  ring

/-- **The principal minors of two couplings vanish.** That the metric of two or more couplings has no inverse follows from the product in `ends_metric`, not from this statement alone. -/
theorem ends_singular (J : Fin (n + 1) → ℝ) (a b : Fin (n + 1)) : observed (path n) J ends a a * observed (path n) J ends b b = observed (path n) J ends a b * observed (path n) J ends b a := by
  simp only [ends_metric]; ring

end Ends

end Lenticulum.FisherHidden
