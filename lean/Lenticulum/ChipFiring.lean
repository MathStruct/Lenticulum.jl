import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.List.Count
import Mathlib.Data.List.Perm.Basic
import Mathlib.Tactic

/-!
# Chip firing with a rule that depends on the configuration

`vault/Research Questions/RQ-029 Confluence Under Switching.md`. A site `v` can fire if it holds at least `loss v` chips. It then loses them and sends `gain v u`
chips to `u`. The rule is chosen by the configuration: `rule c`. A constant `rule` is ordinary chip firing.

* `confluent`: if the rule does not change whenever two different sites can fire, all complete legal orders end in the same configuration and fire each site
  equally often, and no legal order is longer. `steady_fixed`, `steady_one_site`: a fixed rule and a single site are special cases.
* `least_action`: for a fixed rule, the counts of a legal order are at most those of any stabilising vector. So they are the least if the order stabilises.
* `pair_confluent_iff`: the exact condition for a switch between two thresholds on two sites. `t13_two_ends`, `t13_equal_counts`, `t13_confluent`: rules on two sites that lose both properties, that lose one, and that lose none.
-/

open Finset

namespace Lenticulum.ChipFiring

variable {V : Type*} [DecidableEq V]

/-- A toppling rule. -/
structure Rule (V : Type*) where
  /-- The threshold, and the number of chips that a firing removes. -/
  loss : V → ℤ
  /-- The chips that `u` receives when `v` fires. -/
  gain : V → V → ℤ
  gain_nonneg : ∀ v u, 0 ≤ gain v u

/-- `v` can fire. -/
def Legal (r : Rule V) (c : V → ℤ) (v : V) : Prop := r.loss v ≤ c v

/-- The configuration after `v` has fired. -/
def fire (r : Rule V) (c : V → ℤ) (v : V) : V → ℤ := fun u => c u - (if u = v then r.loss v else 0) + r.gain v u

/-- Nothing can fire. -/
def Stable (rule : (V → ℤ) → Rule V) (c : V → ℤ) : Prop := ∀ v, ¬Legal (rule c) c v

/-- `Run rule c w e`: firing the sites of `w` in this order is legal and leads from `c` to `e`. The rule is chosen anew before every firing. -/
inductive Run (rule : (V → ℤ) → Rule V) : (V → ℤ) → List V → (V → ℤ) → Prop
  | nil (c) : Run rule c [] c
  | cons {c v w e} (h : Legal (rule c) c v) (t : Run rule (fire (rule c) c v) w e) : Run rule c (v :: w) e

/-- **The condition**, on a set `S` of configurations: `S` is closed under legal firings, and a firing does not change the rule if a different site can fire
too. The rule may change whenever only one site can fire. -/
structure Steady (rule : (V → ℤ) → Rule V) (S : Set (V → ℤ)) : Prop where
  closed : ∀ c ∈ S, ∀ v, Legal (rule c) c v → fire (rule c) c v ∈ S
  same : ∀ c ∈ S, ∀ a b, a ≠ b → Legal (rule c) c a → Legal (rule c) c b → rule (fire (rule c) c a) = rule c

variable {rule : (V → ℤ) → Rule V} {S : Set (V → ℤ)}

theorem fire_comm (r : Rule V) (c : V → ℤ) (a b : V) : fire r (fire r c a) b = fire r (fire r c b) a := by
  funext u
  simp only [fire]
  ring

theorem legal_fire {r : Rule V} {c : V → ℤ} {a b : V} (hab : a ≠ b) (hb : Legal r c b) : Legal r (fire r c a) b := by
  have h := r.gain_nonneg a b
  simp only [Legal, fire, ite_eq_right hab.symm] at hb ⊢
  linarith

/-- If `c` can be stabilised by `w`, any legal first firing can be completed to the same end with the same firings. -/
theorem run_fire (hS : Steady rule S) {c e : V → ℤ} {w : List V} (hw : Run rule c w e) (he : Stable rule e) (hc : c ∈ S) {a : V} (ha : Legal (rule c) c a) :
    ∃ w', Run rule (fire (rule c) c a) w' e ∧ (a :: w').Perm w := by
  induction hw generalizing a with
  | nil c => exact absurd ha (he a)
  | @cons c b w e hb t ih =>
    rcases eq_or_ne a b with rfl | hab
    · exact ⟨w, t, List.Perm.refl _⟩
    · have ha' : Legal (rule (fire (rule c) c b)) (fire (rule c) c b) a := by
        rw [hS.same c hc b a hab.symm hb ha]; exact legal_fire hab.symm ha
      obtain ⟨w', hw', hp⟩ := ih he (hS.closed c hc b hb) ha'
      rw [hS.same c hc b a hab.symm hb ha, fire_comm] at hw'
      have hb' : Legal (rule (fire (rule c) c a)) (fire (rule c) c a) b := by
        rw [hS.same c hc a b hab ha hb]; exact legal_fire hab hb
      refine ⟨b :: w', Run.cons hb' (by rw [hS.same c hc a b hab ha hb]; exact hw'), ?_⟩
      exact (List.Perm.swap b a w').trans (hp.cons b)

/-- **Confluence.** Suppose that one legal order `w` stabilises `c`. Then every legal order `w'` can be completed to the same end, with the firings of `w` in some
order. In particular it is not longer, and if it stabilises as well, it ends in the same configuration and fires every site equally often. -/
theorem confluent (hS : Steady rule S) {c e : V → ℤ} {w : List V} (hw : Run rule c w e) (he : Stable rule e) (hc : c ∈ S) {e' : V → ℤ} {w' : List V}
    (hw' : Run rule c w' e') : (∃ t, Run rule e' t e ∧ (w' ++ t).Perm w) ∧ w'.length ≤ w.length ∧ (Stable rule e' → e' = e ∧ w'.Perm w) := by
  have key : ∃ t, Run rule e' t e ∧ (w' ++ t).Perm w := by
    induction hw' generalizing w with
    | nil c => exact ⟨w, hw, List.Perm.refl _⟩
    | @cons c a u e' ha t ih =>
      obtain ⟨w₁, h1, h2⟩ := run_fire hS hw he hc ha
      obtain ⟨s, h3, h4⟩ := ih h1 (hS.closed c hc a ha)
      exact ⟨s, h3, (h4.cons a).trans h2⟩
  refine ⟨key, ?_, fun h => ?_⟩
  · obtain ⟨t, -, h⟩ := key
    rw [← h.length_eq, List.length_append]
    exact Nat.le_add_right _ _
  · obtain ⟨t, h1, h2⟩ := key
    cases h1 with
    | nil => exact ⟨rfl, by simpa using h2⟩
    | cons hl _ => exact absurd hl (h _)

/-- **A fixed rule**, the abelian property. A mode that is an input and not a function of the configuration is this case. -/
theorem steady_fixed (r : Rule V) : Steady (fun _ => r) Set.univ := ⟨fun _ _ _ _ => trivial, fun _ _ _ _ _ _ _ => rfl⟩

/-- **A single site** is confluent for every choice of the rule. So an example without confluence needs two sites and two rules. -/
theorem steady_one_site [Subsingleton V] (rule : (V → ℤ) → Rule V) : Steady rule Set.univ :=
  ⟨fun _ _ _ _ => trivial, fun _ _ a b hab _ _ => absurd (Subsingleton.elim a b) hab⟩

/-! ### Least action for a fixed rule -/

/-- The configuration after every site `v` has fired `σ v` times, legally or not. -/
def fireAll [Fintype V] (r : Rule V) (c : V → ℤ) (σ : V → ℕ) : V → ℤ := fun u => c u - σ u * r.loss u + ∑ v, σ v * r.gain v u

/-- **Least action**: every legal order fires each site at most as often as any counts `σ` that stabilise. -/
theorem least_action [Fintype V] {r : Rule V} {c e : V → ℤ} {w : List V} (hw : Run (fun _ => r) c w e) {σ : V → ℕ} (hσ : Stable (fun _ => r) (fireAll r c σ)) (v : V) :
    w.count v ≤ σ v := by
  induction hw generalizing σ with
  | nil c => simp
  | @cons c a w e ha t ih =>
    have h1 : 1 ≤ σ a := by
      by_contra h0
      have h0' : σ a = 0 := by omega
      refine hσ a ?_
      have h2 : (0 : ℤ) ≤ ∑ v, (σ v : ℤ) * r.gain v a := sum_nonneg fun v _ => mul_nonneg (Int.natCast_nonneg _) (r.gain_nonneg v a)
      simp only [Legal, fireAll, h0', Nat.cast_zero, zero_mul, sub_zero] at ha ⊢
      linarith
    let σ' : V → ℕ := fun v => if v = a then σ v - 1 else σ v
    have hσ' : ∀ v, (σ v : ℤ) = σ' v + if v = a then 1 else 0 := fun v => by
      by_cases hv : v = a
      · subst hv; simp only [σ', ite_true]; omega
      · simp [σ', hv]
    have h3 : fireAll r (fire r c a) σ' = fireAll r c σ := by
      funext u
      simp only [fireAll, fire, hσ', add_mul, sum_add_distrib, ite_mul, one_mul, zero_mul, sum_ite_eq', mem_univ, ite_true]
      by_cases hu : u = a
      · subst hu; simp; ring
      · simp [hu]; ring
    have h4 := ih (σ := σ') (by rw [h3]; exact hσ)
    rw [List.count_cons]
    by_cases hv : v = a
    · subst hv; simp only [σ', ite_true] at h4; simp; omega
    · have : ¬(a = v) := fun h => hv h.symm
      simp only [σ', ite_eq_right hv] at h4
      simpa [this] using h4

/-! ### Two sites and a sink -/

/-- At the threshold `t` a firing removes `t` chips and sends one of them to the other site. -/
def pairRule (t : ℤ) : Rule (Fin 2) := ⟨fun _ => t, fun v u => if v = u then 0 else 1, fun v u => by split <;> norm_num⟩

/-- The threshold is `t` if there are at least `m` chips, else `t'`. -/
def pairSwitch (m t t' : ℤ) (c : Fin 2 → ℤ) : Rule (Fin 2) := pairRule (if m ≤ c 0 + c 1 then t else t')

theorem run_cons_eq {c d e : V → ℤ} {v : V} {w : List V} (h : Legal (rule c) c v) (hd : fire (rule c) c v = d) (t : Run rule d w e) : Run rule c (v :: w) e :=
  Run.cons h (by rw [hd]; exact t)

/-- **Both properties fail**: from `(2, 2)` with the threshold 2 for at least 4 chips and else 4, one firing ends in `(0, 3)` or in `(3, 0)`. The counts are `(1, 0)`
and `(0, 1)`, and neither is the smaller one. -/
theorem t13_two_ends : Run (pairSwitch 4 2 4) ![2, 2] [0] ![0, 3] ∧ Run (pairSwitch 4 2 4) ![2, 2] [1] ![3, 0] ∧
    Stable (pairSwitch 4 2 4) ![0, 3] ∧ Stable (pairSwitch 4 2 4) ![3, 0] := by
  refine ⟨run_cons_eq (d := ![0, 3]) ?_ ?_ (Run.nil _), run_cons_eq (d := ![3, 0]) ?_ ?_ (Run.nil _), ?_, ?_⟩
  · simp [Legal, pairSwitch, pairRule]
  · funext u; fin_cases u <;> simp [fire, pairSwitch, pairRule]
  · simp [Legal, pairSwitch, pairRule]
  · funext u; fin_cases u <;> simp [fire, pairSwitch, pairRule]
  · intro v; fin_cases v <;> simp [Legal, pairSwitch, pairRule]
  · intro v; fin_cases v <;> simp [Legal, pairSwitch, pairRule]

/-- **Only the end differs**: with 3 in place of 4 every complete order fires both sites once, but the ends are `(1, 0)` and `(0, 1)`. -/
theorem t13_equal_counts : Run (pairSwitch 4 2 3) ![2, 2] [0, 1] ![1, 0] ∧ Run (pairSwitch 4 2 3) ![2, 2] [1, 0] ![0, 1] ∧
    Stable (pairSwitch 4 2 3) ![1, 0] ∧ Stable (pairSwitch 4 2 3) ![0, 1] := by
  refine ⟨run_cons_eq (d := ![0, 3]) ?_ ?_ (run_cons_eq (d := ![1, 0]) ?_ ?_ (Run.nil _)),
    run_cons_eq (d := ![3, 0]) ?_ ?_ (run_cons_eq (d := ![0, 1]) ?_ ?_ (Run.nil _)), ?_, ?_⟩
  · simp [Legal, pairSwitch, pairRule]
  · funext u; fin_cases u <;> simp [fire, pairSwitch, pairRule]
  · simp [Legal, pairSwitch, pairRule]
  · funext u; fin_cases u <;> simp [fire, pairSwitch, pairRule]
  · simp [Legal, pairSwitch, pairRule]
  · funext u; fin_cases u <;> simp [fire, pairSwitch, pairRule]
  · simp [Legal, pairSwitch, pairRule]
  · funext u; fin_cases u <;> simp [fire, pairSwitch, pairRule]
  · intro v; fin_cases v <;> simp [Legal, pairSwitch, pairRule]
  · intro v; fin_cases v <;> simp [Legal, pairSwitch, pairRule]

/-- A firing at the threshold `s` lowers the number of chips by `s - 1`. -/
theorem sum_fire (s : ℤ) (c : Fin 2 → ℤ) (a : Fin 2) : fire (pairRule s) c a 0 + fire (pairRule s) c a 1 = c 0 + c 1 - s + 1 := by
  fin_cases a <;> simp [fire, pairRule] <;> ring

/-- **When the switch on two sites is harmless**: the threshold `t` holds for at least `m` chips, and `m ≤ t + 1`. While both sites hold `t` chips, a firing then
leaves at least `m`. Below `m` the threshold never changes again. -/
theorem steady_pair {m t t' : ℤ} (h1 : m ≤ t + 1) (h2 : 1 ≤ t') : Steady (pairSwitch m t t') Set.univ := by
  refine ⟨fun _ _ _ _ => trivial, fun c _ a b hab ha hb => ?_⟩
  by_cases hm : m ≤ c 0 + c 1
  · have hr : pairSwitch m t t' c = pairRule t := by rw [pairSwitch, ite_eq_left hm]
    rw [hr] at ha hb ⊢
    have h3 : 2 * t ≤ c 0 + c 1 := by
      simp only [Legal, pairRule] at ha hb
      fin_cases a <;> fin_cases b <;> simp at hab ha hb <;> linarith
    rw [pairSwitch, sum_fire, ite_eq_left (by linarith)]
  · have hr : pairSwitch m t t' c = pairRule t' := by rw [pairSwitch, ite_eq_right hm]
    rw [hr, pairSwitch, sum_fire, ite_eq_right (by linarith)]

/-- Below `m` chips the counts of a legal order determine its end. -/
theorem run_below {m t t' : ℤ} (h2 : 1 ≤ t') {c e : Fin 2 → ℤ} {w : List (Fin 2)} (h : Run (pairSwitch m t t') c w e) (hc : c 0 + c 1 < m) :
    e 0 = c 0 - t' * w.count 0 + w.count 1 := by
  induction h with
  | nil c => simp
  | @cons c v w e hl _ ih =>
    have hr : pairSwitch m t t' c = pairRule t' := by rw [pairSwitch, ite_eq_right (not_le.2 hc)]
    rw [hr] at ih
    rw [ih (by rw [sum_fire]; linarith)]
    fin_cases v <;> simp [fire, pairRule] <;> ring

/-- Below `m` chips every configuration without debts stabilises if each firing loses a chip to the sink. -/
theorem exists_stable {m t t' : ℤ} (h2 : 2 ≤ t') (n : ℕ) (c : Fin 2 → ℤ) (h0 : ∀ v, 0 ≤ c v) (hn : c 0 + c 1 ≤ n) (hc : c 0 + c 1 < m) :
    ∃ w e, Run (pairSwitch m t t') c w e ∧ Stable (pairSwitch m t t') e := by
  induction n generalizing c with
  | zero =>
    refine ⟨[], c, Run.nil c, fun v hv => ?_⟩
    rw [pairSwitch, ite_eq_right (not_le.2 hc)] at hv
    have h3 := h0 0
    have h4 := h0 1
    simp only [Legal, pairRule] at hv
    push_cast at hn
    fin_cases v <;> simp at hv <;> linarith
  | succ n ih =>
    by_cases hs : Stable (pairSwitch m t t') c
    · exact ⟨[], c, Run.nil c, hs⟩
    · simp only [Stable, not_forall, not_not] at hs
      obtain ⟨v, hv⟩ := hs
      have hr : pairSwitch m t t' c = pairRule t' := by rw [pairSwitch, ite_eq_right (not_le.2 hc)]
      have hv' : t' ≤ c v := by rw [hr] at hv; exact hv
      push_cast at hn
      obtain ⟨w, e, h3, h4⟩ := ih (fire (pairRule t') c v) (fun u => by
          have h5 := (pairRule t').gain_nonneg v u
          have h6 := h0 u
          by_cases hu : u = v
          · subst hu; simp only [fire, ite_true]; change 0 ≤ c u - t' + _; linarith
          · simp only [fire, ite_eq_right hu]; linarith)
        (by rw [sum_fire]; linarith) (by rw [sum_fire]; linarith)
      exact ⟨v :: w, e, run_cons_eq hv (by rw [hr]) h3, h4⟩

/-- **Two results.** One firing at the threshold `t` takes the total below `m`. If `t ≠ t'`, an order that fires one site first and an order that fires the other
one first never agree both in the end and in the counts: with equal counts the ends differ by `t - t'`. -/
theorem pair_two_results {m t t' : ℤ} (h2 : 1 ≤ t') (hne : t ≠ t') {c e e' : Fin 2 → ℤ} {w w' : List (Fin 2)} (hc : c 0 + c 1 - t + 1 < m)
    (h : Run (pairSwitch m t t') (fire (pairRule t) c 0) w e) (h' : Run (pairSwitch m t t') (fire (pairRule t) c 1) w' e') :
    ¬(e = e' ∧ (0 :: w).Perm (1 :: w')) := by
  rintro ⟨rfl, hp⟩
  have e1 := run_below h2 h (by rw [sum_fire]; exact hc)
  have e2 := run_below h2 h' (by rw [sum_fire]; exact hc)
  have c0 := hp.count_eq 0
  have c1 := hp.count_eq 1
  simp at c0 c1
  simp only [fire, pairRule] at e1 e2
  simp at e1 e2
  rw [← c0] at e2
  rw [c1] at e1
  push_cast at e1 e2
  apply hne
  linarith

/-- **The exact condition on two sites.** For two different thresholds of at least 2, the configuration alone determines the end and the counts of the complete legal
orders exactly if `m ≤ t + 1`. -/
theorem pair_confluent_iff {m t t' : ℤ} (ht : 2 ≤ t) (ht' : 2 ≤ t') (hne : t ≠ t') :
    (∀ c w e w' e', Run (pairSwitch m t t') c w e → Stable (pairSwitch m t t') e → Run (pairSwitch m t t') c w' e' → Stable (pairSwitch m t t') e' → e = e' ∧ w.Perm w') ↔
      m ≤ t + 1 := by
  constructor
  · intro h
    by_contra hm
    have hm' : t + 2 ≤ m := by omega
    set b : ℤ := max t (m - t) with hb
    have hb1 : t ≤ b := le_max_left _ _
    have hb2 : m - t ≤ b := le_max_right _ _
    have hb3 : b ≤ m - 2 := max_le (by linarith) (by linarith)
    let c : Fin 2 → ℤ := ![t, b]
    have hsum : c 0 + c 1 = t + b := rfl
    have hr : pairSwitch m t t' c = pairRule t := by rw [pairSwitch, ite_eq_left (by rw [hsum]; linarith)]
    have hl0 : Legal (pairSwitch m t t' c) c 0 := by rw [hr]; exact le_refl t
    have hl1 : Legal (pairSwitch m t t' c) c 1 := by rw [hr]; exact hb1
    have hlow : ∀ a, fire (pairRule t) c a 0 + fire (pairRule t) c a 1 < m := fun a => by rw [sum_fire, hsum]; linarith
    have hpos : ∀ a v, 0 ≤ fire (pairRule t) c a v := fun a v => by
      fin_cases a <;> fin_cases v <;> simp [fire, pairRule, c] <;> linarith
    obtain ⟨w, e, h3, h4⟩ := exists_stable (t := t) ht' _ (fire (pairRule t) c 0) (hpos 0) (Int.self_le_toNat _) (hlow 0)
    obtain ⟨w', e', h5, h6⟩ := exists_stable (t := t) ht' _ (fire (pairRule t) c 1) (hpos 1) (Int.self_le_toNat _) (hlow 1)
    refine pair_two_results (by linarith) hne (by rw [hsum]; linarith) h3 h5 ?_
    exact h c _ e _ e' (run_cons_eq hl0 (by rw [hr]) h3) h4 (run_cons_eq hl1 (by rw [hr]) h5) h6
  · intro h c w e w' e' h1 h2 h3 h4
    obtain ⟨h5, h6⟩ := (confluent (steady_pair h (by linarith)) h1 h2 (Set.mem_univ _) h3).2.2 h4
    exact ⟨h5.symm, h6.symm⟩

/-- **Neither fails**: with the threshold 2 for at least 3 chips and else 3, every legal order from `(2, 2)` can be completed to `(1, 1)`. The rule does change, but
never while both sites can fire. -/
theorem t13_confluent {w : List (Fin 2)} {e : Fin 2 → ℤ} (h : Run (pairSwitch 3 2 3) ![2, 2] w e) (he : Stable (pairSwitch 3 2 3) e) :
    e = ![1, 1] ∧ w.Perm [0, 1] := by
  have h1 : Run (pairSwitch 3 2 3) ![2, 2] [0, 1] ![1, 1] := by
    refine run_cons_eq (d := ![0, 3]) ?_ ?_ (run_cons_eq (d := ![1, 1]) ?_ ?_ (Run.nil _))
    · simp [Legal, pairSwitch, pairRule]
    · funext u; fin_cases u <;> simp [fire, pairSwitch, pairRule]
    · simp [Legal, pairSwitch, pairRule]
    · funext u; fin_cases u <;> simp [fire, pairSwitch, pairRule]
  have h2 : Stable (pairSwitch 3 2 3) ![1, 1] := by
    intro v; fin_cases v <;> simp [Legal, pairSwitch, pairRule]
  exact (confluent (steady_pair (by norm_num) (by norm_num)) h1 h2 (Set.mem_univ _) h).2.2 he

end Lenticulum.ChipFiring
