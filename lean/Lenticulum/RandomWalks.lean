import Lenticulum.CoverLimit
import Lenticulum.Margin
import Mathlib.LinearAlgebra.Matrix.Permutation

/-!
# Words in random permutations have few fixed points

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `NoMargin.lean`. For each edge an independent uniform permutation of `N` copies. "Share" is the share among all choices of the permutations.

* `count_step`, `count_trail`: a walk along a reduced word rarely comes back to a copy it has seen.
* `share_trace`: for a nonempty reduced word, the share of the choices whose normalised trace is larger than `e` tends to zero.
* `typical`: what holds for every sequence of permutation covers with vanishing traces from some point on, holds for a share of all covers that tends to one.
-/

open Matrix Filter Topology

namespace Lenticulum.RandomWalks

open LoopWords CoverLimit

variable {ι : Type*} [DecidableEq ι]

/-! ### Walks -/

section Walk

variable {X : Type*} [DecidableEq X]

/-- The permutation of a step. -/
def act (σ : ι → Equiv.Perm X) (l : ι × Bool) : Equiv.Perm X := bif l.2 then σ l.1 else (σ l.1)⁻¹

/-- Where the walk along a word ends. The last letter comes first. -/
def pos (σ : ι → Equiv.Perm X) (x : X) : List (ι × Bool) → X
  | [] => x
  | l :: u => act σ l (pos σ x u)

/-- All places of the walk, the last one first. -/
def trail (σ : ι → Equiv.Perm X) (x : X) : List (ι × Bool) → List X
  | [] => [x]
  | l :: u => act σ l (pos σ x u) :: trail σ x u

variable {σ : ι → Equiv.Perm X} {x y z : X}

omit [DecidableEq ι] [DecidableEq X] in
theorem trail_length (σ : ι → Equiv.Perm X) (x : X) : ∀ u, (trail σ x u).length = u.length + 1
  | [] => rfl
  | _ :: u => by rw [trail, List.length_cons, trail_length σ x u, List.length_cons]

omit [DecidableEq ι] [DecidableEq X] in
theorem pos_mem {v : List (ι × Bool)} : ∀ {u : List (ι × Bool)}, v <:+ u → pos σ x v ∈ trail σ x u
  | [], h => by rw [List.suffix_nil.1 h]; exact List.mem_singleton.2 rfl
  | l :: u, h => by
    rcases List.suffix_cons_iff.1 h with h1 | h1
    · rw [h1]; exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ (pos_mem h1)

omit [DecidableEq ι] [DecidableEq X] in
/-- A walk without repetitions is at its last place only at the end. -/
theorem pos_inj {u v : List (ι × Bool)} (hn : (trail σ x u).Nodup) (h : v <:+ u) (e : pos σ x v = pos σ x u) : v = u := by
  cases u with
  | nil => exact List.suffix_nil.1 h
  | cons l u =>
    rcases List.suffix_cons_iff.1 h with h1 | h1
    · exact h1
    · exact absurd (e ▸ pos_mem h1 : pos σ x (l :: u) ∈ trail σ x u) (List.nodup_cons.1 hn).1

/-- Exchange the ends `y` and `z` of the letter `l`. -/
def swapped (σ : ι → Equiv.Perm X) (l : ι × Bool) (y z : X) : ι → Equiv.Perm X := Function.update σ l.1 (bif l.2 then Equiv.swap y z * σ l.1 else σ l.1 * Equiv.swap y z)

theorem act_self (l : ι × Bool) : act (swapped σ l y z) l = Equiv.swap y z * act σ l := by
  obtain ⟨i, _ | _⟩ := l <;> simp [act, swapped]

theorem act_bar (l : ι × Bool) : act (swapped σ l y z) (bar l) = act σ (bar l) * Equiv.swap y z := by
  obtain ⟨i, _ | _⟩ := l <;> simp [act, swapped, bar]

theorem act_other {l a : ι × Bool} (h : a.1 ≠ l.1) : act (swapped σ l y z) a = act σ a := by simp [act, swapped, h]

theorem swapped_swapped (l : ι × Bool) : swapped (swapped σ l y z) l y z = σ := by
  obtain ⟨i, _ | _⟩ := l <;> simp [swapped, mul_assoc]

omit [DecidableEq ι] [DecidableEq X] in
theorem act_bar_act (l : ι × Bool) (x : X) : act σ (bar l) (act σ l x) = x := by
  obtain ⟨i, _ | _⟩ := l <;> simp [act, bar]

/-- **The exchange does not change the walk before**, if the word is reduced, the walk has no repetition, `y` is its next place, and `z` is new. -/
theorem trail_swapped {l : ι × Bool} {u : List (ι × Bool)} (hr : FreeGroup.IsReduced (l :: u)) (hn : (trail σ x u).Nodup) (hy : act σ l (pos σ x u) = y) (hz : z ∉ trail σ x u) :
    ∀ v, v <:+ u → pos (swapped σ l y z) x v = pos σ x v ∧ trail (swapped σ l y z) x v = trail σ x v
  | [], _ => ⟨rfl, rfl⟩
  | a :: v, h => by
    have hv : v <:+ u := (List.suffix_cons a v).trans h
    obtain ⟨h1, h2⟩ := trail_swapped hr hn hy hz v hv
    have key : act (swapped σ l y z) a (pos σ x v) = act σ a (pos σ x v) := by
      have hq : act σ a (pos σ x v) ∈ trail σ x u := pos_mem h
      have hp : pos σ x v ∈ trail σ x u := pos_mem hv
      by_cases hi : a.1 = l.1
      · by_cases hb : a.2 = l.2
        · obtain rfl : a = l := Prod.ext hi hb
          rw [act_self, Equiv.Perm.mul_apply]
          refine Equiv.swap_apply_of_ne_of_ne (fun e => ?_) fun e => hz (e ▸ hq)
          have h3 := pos_inj hn hv ((act σ a).injective (e.trans hy.symm))
          have h4 := h.length_le
          rw [h3, List.length_cons] at h4
          omega
        · obtain rfl : a = bar l := Prod.ext hi (by rw [bar]; revert hb; cases a.2 <;> cases l.2 <;> simp)
          rw [act_bar, Equiv.Perm.mul_apply]
          refine congrArg _ (Equiv.swap_apply_of_ne_of_ne (fun e => ?_) fun e => hz (e ▸ hp))
          have h3 : pos σ x (bar l :: v) = pos σ x u := by rw [pos, e, ← hy, act_bar_act]
          have h4 := pos_inj hn h h3
          rw [← h4] at hr
          exact ((reduced_cons _ _).1 hr).2 (by simp)
      · rw [act_other hi]
    rw [pos, pos, trail, trail, h1, h2, key]
    exact ⟨rfl, rfl⟩

variable [Fintype ι] [Fintype X]

/-- **One step rarely comes back.** -/
theorem count_step {l : ι × Bool} {u : List (ι × Bool)} (hr : FreeGroup.IsReduced (l :: u)) (x : X) :
    (Finset.univ.filter fun σ : ι → Equiv.Perm X => (trail σ x u).Nodup ∧ act σ l (pos σ x u) ∈ trail σ x u).card * (Fintype.card X - (u.length + 1)) ≤ (u.length + 1) * Fintype.card (ι → Equiv.Perm X) := by
  obtain ⟨C, hC⟩ : ∃ C, C = Finset.univ.filter fun σ : ι → Equiv.Perm X => (trail σ x u).Nodup ∧ act σ l (pos σ x u) ∈ trail σ x u := ⟨_, rfl⟩
  have hC' : ∀ σ ∈ C, (trail σ x u).Nodup ∧ act σ l (pos σ x u) ∈ trail σ x u := fun σ h => by rw [hC] at h; exact (Finset.mem_filter.1 h).2
  rw [← hC]
  have h1 : (C.sigma fun σ => (trail σ x u).toFinsetᶜ).card = C.card * (Fintype.card X - (u.length + 1)) := by
    rw [Finset.card_sigma]
    refine Finset.sum_const_nat fun σ h => ?_
    rw [Finset.card_compl, List.toFinset_card_of_nodup (hC' σ h).1, trail_length]
  have h2 : ((Finset.univ : Finset (ι → Equiv.Perm X)).sigma fun σ => (trail σ x u).toFinset).card ≤ (u.length + 1) * Fintype.card (ι → Equiv.Perm X) := by
    rw [Finset.card_sigma, mul_comm, ← Finset.card_univ, ← smul_eq_mul]
    refine Finset.sum_le_card_nsmul _ _ _ fun σ _ => ?_
    rw [← trail_length σ x u]; exact List.toFinset_card_le _
  rw [← h1]
  refine le_trans (Finset.card_le_card_of_injOn (fun q => ⟨swapped q.1 l (act q.1 l (pos q.1 x u)) q.2, act q.1 l (pos q.1 x u)⟩) ?_ ?_) h2
  · rintro ⟨σ, z⟩ h
    obtain ⟨h3, h4⟩ := Finset.mem_sigma.1 (Finset.mem_coe.1 h)
    rw [Finset.mem_compl, List.mem_toFinset] at h4
    refine Finset.mem_coe.2 (Finset.mem_sigma.2 ⟨Finset.mem_univ _, List.mem_toFinset.2 ?_⟩)
    change act σ l (pos σ x u) ∈ trail (swapped σ l (act σ l (pos σ x u)) z) x u
    rw [(trail_swapped hr (hC' σ h3).1 rfl h4 u List.suffix_rfl).2]
    exact (hC' σ h3).2
  · have key : ∀ (σ : ι → Equiv.Perm X) (z : X), σ ∈ C → z ∉ trail σ x u → act (swapped σ l (act σ l (pos σ x u)) z) l (pos (swapped σ l (act σ l (pos σ x u)) z) x u) = z := fun σ z h3 h4 => by
      rw [(trail_swapped hr (hC' σ h3).1 rfl h4 u List.suffix_rfl).1, act_self, Equiv.Perm.mul_apply, Equiv.swap_apply_left]
    rintro ⟨σ, z⟩ h ⟨σ', z'⟩ h' e
    obtain ⟨h3, h4⟩ := Finset.mem_sigma.1 (Finset.mem_coe.1 h)
    obtain ⟨h3', h4'⟩ := Finset.mem_sigma.1 (Finset.mem_coe.1 h')
    rw [Finset.mem_compl, List.mem_toFinset] at h4 h4'
    have e1 : swapped σ l (act σ l (pos σ x u)) z = swapped σ' l (act σ' l (pos σ' x u)) z' := congrArg Sigma.fst e
    have e2 : act σ l (pos σ x u) = act σ' l (pos σ' x u) := congrArg (fun q : (_ : ι → Equiv.Perm X) × X => q.2) e
    have e3 : z = z' := by rw [← key σ z h3 h4, e1, key σ' z' h3' h4']
    have e4 : σ = σ' := by
      rw [← swapped_swapped (σ := σ) (y := act σ l (pos σ x u)) (z := z) l, e1, e2, e3, swapped_swapped]
    rw [e3, e4]

/-- **A walk along a reduced word rarely repeats a place.** -/
theorem count_trail (x : X) {K : ℕ} : ∀ {u : List (ι × Bool)}, FreeGroup.IsReduced u → u.length ≤ K →
    (Finset.univ.filter fun σ : ι → Equiv.Perm X => ¬ (trail σ x u).Nodup).card * (Fintype.card X - K) ≤ u.length * K * Fintype.card (ι → Equiv.Perm X)
  | [], _, _ => by simp [trail]
  | l :: u, hr, hK => by
    rw [List.length_cons] at hK
    have h1 := count_trail x (K := K) ((reduced_cons l u).1 hr).1 (by omega)
    have h2 := count_step hr x
    have h3 : (Finset.univ.filter fun σ : ι → Equiv.Perm X => ¬ (trail σ x (l :: u)).Nodup).card ≤ (Finset.univ.filter fun σ : ι → Equiv.Perm X => ¬ (trail σ x u).Nodup).card +
        (Finset.univ.filter fun σ : ι → Equiv.Perm X => (trail σ x u).Nodup ∧ act σ l (pos σ x u) ∈ trail σ x u).card := by
      refine le_trans (Finset.card_le_card fun σ h => ?_) (Finset.card_union_le _ _)
      have h4 := (Finset.mem_filter.1 h).2
      rw [trail, List.nodup_cons] at h4
      by_cases h5 : (trail σ x u).Nodup
      · exact Finset.mem_union_right _ (Finset.mem_filter.2 ⟨Finset.mem_univ _, h5, by by_contra h6; exact h4 ⟨h6, h5⟩⟩)
      · exact Finset.mem_union_left _ (Finset.mem_filter.2 ⟨Finset.mem_univ _, h5⟩)
    refine (Nat.mul_le_mul_right _ h3).trans ?_
    rw [Nat.add_mul, List.length_cons, Nat.add_mul, Nat.add_mul]
    refine Nat.add_le_add h1 ?_
    rw [Nat.one_mul]
    exact (Nat.mul_le_mul_left _ (by omega)).trans (h2.trans (Nat.mul_le_mul_right _ hK))

/-- A nonempty reduced word rarely fixes a place. -/
theorem count_fixed (x : X) {u : List (ι × Bool)} (hr : FreeGroup.IsReduced u) (h0 : u ≠ []) :
    (Finset.univ.filter fun σ : ι → Equiv.Perm X => pos σ x u = x).card * (Fintype.card X - u.length) ≤ u.length ^ 2 * Fintype.card (ι → Equiv.Perm X) := by
  refine le_trans (Nat.mul_le_mul_right _ (Finset.card_le_card fun σ h => ?_)) ((count_trail x hr le_rfl).trans (by rw [pow_two]))
  have h1 := (Finset.mem_filter.1 h).2
  refine Finset.mem_filter.2 ⟨Finset.mem_univ _, fun hn => h0 ?_⟩
  exact (pos_inj (v := []) hn List.nil_suffix h1.symm).symm

omit [DecidableEq ι] [Fintype ι] [DecidableEq X] [Fintype X] in
theorem pos_concat (σ : ι → Equiv.Perm X) (x : X) (l : ι × Bool) : ∀ u, pos σ x (u ++ [l]) = pos σ (act σ l x) u
  | [] => rfl
  | a :: u => by rw [List.cons_append, pos, pos, pos_concat σ x l u]

/-- The unitary matrices of the permutations. -/
noncomputable def mats (σ : ι → Equiv.Perm X) (i : ι) : Matrix X X ℂ := (σ i).permMatrix ℂ

omit [DecidableEq ι] [Fintype ι] in
theorem mats_unitary (σ : ι → Equiv.Perm X) (i : ι) : mats σ i ∈ unitaryGroup X ℂ := by
  rw [mem_unitaryGroup_iff', star_eq_conjTranspose, mats, conjTranspose_permMatrix, ← permMatrix_mul, mul_inv_cancel, permMatrix_one]

omit [DecidableEq ι] [Fintype ι] in
/-- The trace of a word is its number of fixed places. -/
theorem trace_word (σ : ι → Equiv.Perm X) (w : List (ι × Bool)) : (w.map (unit (mats σ))).prod.trace = ((Finset.univ.filter fun x => pos σ x w.reverse = x).card : ℂ) := by
  have h1 : ∀ w : List (ι × Bool), ∃ τ : Equiv.Perm X, (w.map (unit (mats σ))).prod = τ.permMatrix ℂ ∧ ∀ x, τ x = pos σ x w.reverse := fun w => by
    induction w with
    | nil => exact ⟨1, by simp, fun x => rfl⟩
    | cons l w ih =>
      obtain ⟨τ, h2, h3⟩ := ih
      refine ⟨τ * act σ l, ?_, fun x => ?_⟩
      · have h4 : unit (mats σ) l = (act σ l).permMatrix ℂ := by
          obtain ⟨i, _ | _⟩ := l
          · exact conjTranspose_permMatrix _
          · rfl
        rw [List.map_cons, List.prod_cons, h2, h4, permMatrix_mul]
      · rw [List.reverse_cons, pos_concat, Equiv.Perm.mul_apply, h3]
  obtain ⟨τ, h2, h3⟩ := h1 w
  rw [h2, trace_permutation, Set.ncard_eq_toFinset_card']
  congr 2
  ext x
  simp [Function.IsFixedPt, h3]

end Walk

/-! ### Shares -/

section Share

variable {Ω : Type*} [Fintype Ω]

open Classical in
/-- The share of the choices with a property. -/
noncomputable def share (P : Ω → Prop) : ℝ := (Fintype.card Ω : ℝ)⁻¹ * (Finset.univ.filter P).card

theorem share_nonneg (P : Ω → Prop) : 0 ≤ share P := by rw [share]; positivity

theorem share_mono {P Q : Ω → Prop} (h : ∀ ω, P ω → Q ω) : share P ≤ share Q := by
  classical
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  exact_mod_cast Finset.card_le_card fun ω hω => Finset.mem_filter.2 ⟨Finset.mem_univ _, h ω (Finset.mem_filter.1 hω).2⟩

theorem share_exists {L : Type*} (F : Finset L) (P : L → Ω → Prop) : share (fun ω => ∃ a ∈ F, P a ω) ≤ ∑ a ∈ F, share (P a) := by
  classical
  simp only [share, ← Finset.mul_sum]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  have h1 : (Finset.univ.filter fun ω => ∃ a ∈ F, P a ω) ⊆ F.biUnion fun a => Finset.univ.filter (P a) := fun ω hω => by
    obtain ⟨a, ha, h⟩ := (Finset.mem_filter.1 hω).2
    exact Finset.mem_biUnion.2 ⟨a, ha, Finset.mem_filter.2 ⟨Finset.mem_univ _, h⟩⟩
  rw [← Nat.cast_sum, Nat.cast_le]
  convert (Finset.card_le_card h1).trans Finset.card_biUnion_le

/-- Markov's inequality. -/
theorem share_large (f : Ω → ℝ) (hf : ∀ ω, 0 ≤ f ω) (e : ℝ) : e * share (fun ω => e < f ω) ≤ (Fintype.card Ω : ℝ)⁻¹ * ∑ ω, f ω := by
  classical
  rw [share, mul_left_comm]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  rw [mul_comm, ← nsmul_eq_mul]
  refine (Finset.card_nsmul_le_sum _ f e fun ω hω => (Finset.mem_filter.1 hω).2.le).trans ?_
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) fun ω _ _ => hf ω

end Share

/-! ### Random covers -/

section Random

variable [Fintype ι]

/-- The normalised trace of a word. -/
noncomputable def meanTrace {N : ℕ} (σ : ι → Equiv.Perm (Fin (N + 1))) (w : List (ι × Bool)) : ℝ := ‖(Fintype.card (Fin (N + 1)) : ℂ)⁻¹ * (w.map (unit (mats σ))).prod.trace‖

/-- **The mean normalised trace of a nonempty reduced word** with `k` letters in `N + 1` copies is at most `k ^ 2 / (N + 1 - k)`. -/
theorem mean_trace {w : List (ι × Bool)} (hw : FreeGroup.IsReduced w) (h0 : w ≠ []) {N : ℕ} (hN : w.length ≤ N) :
    (Fintype.card (ι → Equiv.Perm (Fin (N + 1))) : ℝ)⁻¹ * ∑ σ : ι → Equiv.Perm (Fin (N + 1)), meanTrace σ w ≤ w.length ^ 2 / ((N : ℝ) + 1 - w.length) := by
  have h1 : ∀ σ : ι → Equiv.Perm (Fin (N + 1)), meanTrace σ w = ((N : ℝ) + 1)⁻¹ * ((Finset.univ.filter fun x => pos σ x w.reverse = x).card : ℝ) := fun σ => by
    rw [meanTrace, trace_word, norm_mul, norm_inv, Complex.norm_natCast, Complex.norm_natCast, Fintype.card_fin]; push_cast; rfl
  have h2 : ∑ σ : ι → Equiv.Perm (Fin (N + 1)), (Finset.univ.filter fun x => pos σ x w.reverse = x).card = ∑ x, (Finset.univ.filter fun σ : ι → Equiv.Perm (Fin (N + 1)) => pos σ x w.reverse = x).card := by
    simp only [Finset.card_filter]; exact Finset.sum_comm
  have h3 : (∑ σ : ι → Equiv.Perm (Fin (N + 1)), (Finset.univ.filter fun x => pos σ x w.reverse = x).card) * (N + 1 - w.length) ≤ (N + 1) * (w.length ^ 2 * Fintype.card (ι → Equiv.Perm (Fin (N + 1)))) := by
    rw [h2, Finset.sum_mul]
    refine (Finset.sum_le_card_nsmul Finset.univ _ (w.length ^ 2 * Fintype.card (ι → Equiv.Perm (Fin (N + 1)))) fun x _ => ?_).trans (by rw [Finset.card_univ, Fintype.card_fin, smul_eq_mul])
    have := count_fixed x (Margin.reduced_reverse hw) (by simpa using h0)
    rwa [List.length_reverse, Fintype.card_fin] at this
  have h4 : (0 : ℝ) < (N : ℝ) + 1 - w.length := by
    have : (w.length : ℝ) ≤ N := by exact_mod_cast hN
    linarith
  have h5 : (0 : ℝ) < Fintype.card (ι → Equiv.Perm (Fin (N + 1))) := by exact_mod_cast Fintype.card_pos
  have h6 : (∑ σ : ι → Equiv.Perm (Fin (N + 1)), ((Finset.univ.filter fun x => pos σ x w.reverse = x).card : ℝ)) * ((N : ℝ) + 1 - w.length) ≤ ((N : ℝ) + 1) * (w.length ^ 2 * Fintype.card (ι → Equiv.Perm (Fin (N + 1)))) := by
    have h7 : ((N + 1 - w.length : ℕ) : ℝ) = (N : ℝ) + 1 - w.length := by rw [Nat.cast_sub (by omega)]; push_cast; rfl
    rw [← h7]; exact_mod_cast h3
  simp only [h1]
  rw [← Finset.mul_sum, le_div_iff₀ h4]
  obtain ⟨A, hA⟩ : ∃ A, A = ∑ σ : ι → Equiv.Perm (Fin (N + 1)), ((Finset.univ.filter fun x => pos σ x w.reverse = x).card : ℝ) := ⟨_, rfl⟩
  rw [← hA] at h6 ⊢
  rw [mul_assoc, mul_assoc, inv_mul_le_iff₀ h5, inv_mul_le_iff₀ (by positivity)]
  linarith

/-- **The normalised traces of random covers vanish**: for each nonempty reduced word, the share of the choices with a larger trace than `e` tends to zero. -/
theorem share_trace {w : List (ι × Bool)} (hw : FreeGroup.IsReduced w) (h0 : w ≠ []) {e : ℝ} (he : 0 < e) : Tendsto (fun N => share fun σ : ι → Equiv.Perm (Fin (N + 1)) => e < meanTrace σ w) atTop (𝓝 0) := by
  have h1 : Tendsto (fun N : ℕ => (w.length : ℝ) ^ 2 / ((N : ℝ) + 1 - w.length) / e) atTop (𝓝 0) := by
    have h2 : Tendsto (fun N : ℕ => (N : ℝ) + 1 - w.length) atTop atTop := by
      simp only [add_sub_assoc]
      exact tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop
    simpa using (tendsto_const_nhds.div_atTop h2).div_const e
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds h1 (Eventually.of_forall fun N => share_nonneg _) ?_
  filter_upwards [eventually_ge_atTop w.length] with N hN
  rw [le_div_iff₀ he, mul_comm]
  exact (share_large (fun σ : ι → Equiv.Perm (Fin (N + 1)) => meanTrace σ w) (fun σ => norm_nonneg _) e).trans (mean_trace hw h0 hN)

/-- **From sequences to random covers.** If a property holds from some point on in every sequence of permutation covers with vanishing traces, then the share of the covers without it tends to zero. -/
theorem typical {P : ∀ N, (ι → Equiv.Perm (Fin (N + 1))) → Prop}
    (h : ∀ (k : ℕ → ℕ) (σ : ∀ a, ι → Equiv.Perm (Fin (k a + 1))), Vanishing (fun a => mats (σ a)) → ∀ᶠ a in atTop, P (k a) (σ a)) : Tendsto (fun N => share fun σ => ¬ P N σ) atTop (𝓝 0) := by
  classical
  have h1 : ∃ a : ℕ, ∀ N (σ : ι → Equiv.Perm (Fin (N + 1))), (∀ w : List (ι × Bool), w.length ≤ a → FreeGroup.IsReduced w → w ≠ [] → meanTrace σ w ≤ 1 / ((a : ℝ) + 1)) → P N σ := by
    by_contra hc
    push Not at hc
    choose k σ hσ hP using hc
    have h2 : Vanishing fun a => mats (σ a) := fun w hw h0 => by
      refine squeeze_zero_norm' ?_ (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ))
      filter_upwards [eventually_ge_atTop w.length] with a ha
      exact hσ a w ha hw h0
    obtain ⟨a, ha⟩ := (h k σ h2).exists
    exact hP a ha
  obtain ⟨a, ha⟩ := h1
  obtain ⟨F, hF⟩ : ∃ F, F = ((Finset.range (a + 1)).biUnion (words (ι × Bool))).filter fun w => FreeGroup.IsReduced w ∧ w ≠ [] := ⟨_, rfl⟩
  have h2 : Tendsto (fun N => ∑ w ∈ F, share fun σ : ι → Equiv.Perm (Fin (N + 1)) => 1 / ((a : ℝ) + 1) < meanTrace σ w) atTop (𝓝 0) := by
    rw [← Finset.sum_const_zero (s := F)]
    refine tendsto_finsetSum _ fun w hw => ?_
    rw [hF] at hw
    have := (Finset.mem_filter.1 hw).2
    exact share_trace this.1 this.2 (by positivity)
  refine squeeze_zero (fun N => share_nonneg _) (fun N => ?_) h2
  refine (share_mono fun σ hσ => ?_).trans (share_exists F fun w σ => 1 / ((a : ℝ) + 1) < meanTrace σ w)
  by_contra hc
  refine hσ (ha N σ fun w hw hr h0 => ?_)
  by_contra h3
  refine hc ⟨w, ?_, not_le.1 h3⟩
  rw [hF]
  exact Finset.mem_filter.2 ⟨Finset.mem_biUnion.2 ⟨w.length, Finset.mem_range.2 (by omega), Margin.mem_words.2 rfl⟩, hr, h0⟩

end Random

end Lenticulum.RandomWalks
