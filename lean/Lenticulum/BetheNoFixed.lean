import Lenticulum.BetheStationary

/-!
# Potentials with zeros can have no positive fixed point

`vault/Gaussian Graphs/Bethe Free Energy.md`, "On a loopy graph". For positive potentials belief propagation always has a positive fixed point
(`exists_isFixedPoint`). With zeros it need not, even if there are locally consistent beliefs that are positive wherever the potentials are.

The example has two binary variables and two factors, both on the pair. Each factor forces `x = y`; one also prefers the value 1 by a factor of 2.
Around the loop the odds of every message are doubled, so no positive messages reproduce themselves.
Messages with zeros can: `(0, 1)` on every edge does.
-/

namespace Lenticulum.BetheNoFixed

open Finset

/-- Both factors have both variables. -/
def scope (_ : Fin 2) : Finset (Fin 2) := univ

/-- The potential: 0 unless the variables are equal; the factor 0 has the value 2 at `x = y = 1`. -/
def pot (f : Fin 2) (a : ∀ _ : scope f, Fin 2) : ℝ :=
  if a ⟨0, mem_univ _⟩ = a ⟨1, mem_univ _⟩ then (if f = 0 ∧ a ⟨0, mem_univ _⟩ = 1 then 2 else 1) else 0

/-- A table on the pair, as a sum over the two values. -/
theorem sum_scope (f : Fin 2) (G : (∀ _ : scope f, Fin 2) → ℝ) :
    ∑ a, G a = ∑ x : Fin 2, ∑ y : Fin 2, G fun v => if (v : Fin 2) = 0 then x else y := by
  rw [← Fintype.sum_prod_type']
  refine (Fintype.sum_equiv
    { toFun := fun q : Fin 2 × Fin 2 => fun v : scope f => if (v : Fin 2) = 0 then q.1 else q.2
      invFun := fun a => (a ⟨0, mem_univ _⟩, a ⟨1, mem_univ _⟩)
      left_inv := fun q => by simp
      right_inv := fun a => by
        funext ⟨v, hv⟩
        fin_cases v <;> simp } _ _ fun q => rfl).symm

theorem scope_ne (f : Fin 2) : (⟨0, mem_univ _⟩ : scope f) ≠ ⟨1, mem_univ _⟩ := fun h =>
  zero_ne_one (α := Fin 2) (congrArg Subtype.val h)

theorem prod_scope (f : Fin 2) (G : scope f → ℝ) : ∏ w, G w = G ⟨0, mem_univ _⟩ * G ⟨1, mem_univ _⟩ := by
  have h : (univ : Finset (scope f)) = {⟨0, mem_univ _⟩, ⟨1, mem_univ _⟩} := by
    ext ⟨v, hv⟩
    fin_cases v <;> simp
  rw [h, prod_pair (scope_ne f)]

/-- The potentials are nonnegative and none is 0 throughout. -/
theorem pot_nonneg (f : Fin 2) (a : ∀ _ : scope f, Fin 2) : 0 ≤ pot f a := by unfold pot; split_ifs <;> norm_num

/-- The uniform law on `x = y`. -/
noncomputable def beliefF (f : Fin 2) (a : ∀ _ : scope f, Fin 2) : ℝ := if a ⟨0, mem_univ _⟩ = a ⟨1, mem_univ _⟩ then 1 / 2 else 0

/-- **There are locally consistent beliefs, positive wherever the potentials are.** -/
theorem exists_locallyConsistent :
    LocallyConsistent (X := fun _ => Fin 2) scope beliefF (fun _ _ => 1 / 2) ∧ SameSupport (X := fun _ => Fin 2) scope pot beliefF ∧ ∀ (_ _ : Fin 2), (0 : ℝ) < 1 / 2 := by
  refine ⟨⟨fun f => ?_, fun v => ?_, fun f v t => ?_⟩, fun f a => ?_, fun _ _ => by norm_num⟩
  · rw [sum_scope]; simp [beliefF]
  · simp
  · obtain ⟨v, hv⟩ := v
    rw [tableMarginal, sum_scope]
    fin_cases v <;> fin_cases t <;> simp [beliefF]
  · unfold pot beliefF
    split_ifs <;> norm_num

/-- **But belief propagation has no positive fixed point.** -/
theorem not_isFixedPoint (toVar toFac : Fin 2 → ∀ _ : Fin 2, Fin 2 → ℝ) : ¬ IsFixedPoint scope pot toVar toFac := by
  intro h
  have pV := fun f v t => h.toVar_pos f v (mem_univ v) t
  have pF := fun f v t => h.toFac_pos f v (mem_univ v) t
  -- a message to a factor has the odds of the message of the other factor
  have h1 : ∀ v, toFac 0 v 1 * toVar 1 v 0 = toFac 0 v 0 * toVar 1 v 1 := fun v => by
    obtain ⟨c, hc⟩ := h.toFac_eq 0 v (mem_univ v)
    have hs : (univ.filter fun g : Fin 2 => v ∈ scope g ∧ g ≠ 0) = {1} := by ext g; fin_cases g <;> simp [scope]
    simp only [hs, prod_singleton] at hc
    rw [hc, hc]; ring
  have h2 : ∀ v, toFac 1 v 1 * toVar 0 v 0 = toFac 1 v 0 * toVar 0 v 1 := fun v => by
    obtain ⟨c, hc⟩ := h.toFac_eq 1 v (mem_univ v)
    have hs : (univ.filter fun g : Fin 2 => v ∈ scope g ∧ g ≠ 1) = {0} := by ext g; fin_cases g <;> simp [scope]
    simp only [hs, prod_singleton] at hc
    rw [hc, hc]; ring
  -- the messages to the variable 1 pass on the odds of the variable 0, doubled by the factor 0
  have hset : ∀ f : Fin 2, (univ.filter fun w : scope f => w ≠ ⟨1, mem_univ _⟩) = {⟨0, mem_univ _⟩} := fun f => by
    ext ⟨w, hw⟩
    fin_cases w
    · exact iff_of_true (by simpa using scope_ne f) (by simp)
    · exact iff_of_false (by simp) (by simpa using (scope_ne f).symm)
  have hset' : ∀ f : Fin 2, (univ.filter fun w : scope f => w ≠ ⟨0, mem_univ _⟩) = {⟨1, mem_univ _⟩} := fun f => by
    ext ⟨w, hw⟩
    fin_cases w
    · exact iff_of_false (by simp) (by simpa using scope_ne f)
    · exact iff_of_true (by simpa using (scope_ne f).symm) (by simp)
  have h3 : toVar 0 1 1 * toFac 0 0 0 = 2 * (toVar 0 1 0 * toFac 0 0 1) := by
    obtain ⟨c, hc⟩ := h.toVar_eq 0 ⟨1, mem_univ _⟩
    simp only [sum_scope, hset, prod_singleton] at hc
    have a0 := hc 0
    have a1 := hc 1
    simp [pot] at a0 a1
    rw [a0, a1]; ring
  have h4 : toVar 1 0 1 * toFac 1 1 0 = toVar 1 0 0 * toFac 1 1 1 := by
    obtain ⟨c, hc⟩ := h.toVar_eq 1 ⟨0, mem_univ _⟩
    simp only [sum_scope, hset', prod_singleton] at hc
    have a0 := hc 0
    have a1 := hc 1
    simp [pot] at a0 a1
    rw [a0, a1]; ring
  -- once around the loop
  have e1 : toFac 0 0 1 / toFac 0 0 0 = toVar 1 0 1 / toVar 1 0 0 := by
    rw [div_eq_div_iff (pF 0 0 0).ne' (pV 1 0 0).ne']; linarith [h1 0]
  have e2 : toVar 1 0 1 / toVar 1 0 0 = toFac 1 1 1 / toFac 1 1 0 := by
    rw [div_eq_div_iff (pV 1 0 0).ne' (pF 1 1 0).ne']; linarith
  have e3 : toFac 1 1 1 / toFac 1 1 0 = toVar 0 1 1 / toVar 0 1 0 := by
    rw [div_eq_div_iff (pF 1 1 0).ne' (pV 0 1 0).ne']; linarith [h2 1]
  have e4 : toVar 0 1 1 / toVar 0 1 0 = 2 * (toFac 0 0 1 / toFac 0 0 0) := by
    rw [← mul_div_assoc, div_eq_div_iff (pV 0 1 0).ne' (pF 0 0 0).ne']; linarith
  have h5 : 0 < toFac 0 0 1 / toFac 0 0 0 := div_pos (pF 0 0 1) (pF 0 0 0)
  linarith

/-- So no locally consistent beliefs with the support of the potentials and positive variable beliefs are stationary. -/
theorem not_isStationary {bF : ∀ f, (∀ _ : scope f, Fin 2) → ℝ} {bV : ∀ _ : Fin 2, Fin 2 → ℝ} (hF : SameSupport (X := fun _ => Fin 2) scope pot bF)
    (hV : ∀ v t, 0 < bV v t) (hc : LocallyConsistent (X := fun _ => Fin 2) scope bF bV) : ¬ IsStationary (X := fun _ => Fin 2) scope pot bF bV := fun h => by
  obtain ⟨toVar, toFac, hfix, -⟩ := (isStationary_iff_exists_isFixedPoint_of_nonneg (X := fun _ => Fin 2) pot_nonneg
    (fun f => ⟨fun _ => 0, by simp [pot]⟩)).mp ⟨hF, hV, hc, h⟩
  exact not_isFixedPoint _ _ hfix

end Lenticulum.BetheNoFixed
