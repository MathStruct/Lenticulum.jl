import Lenticulum.SeveralLoops
import Mathlib.GroupTheory.FreeGroup.Reduce
import Mathlib.Analysis.CStarAlgebra.Matrix
import Mathlib.Analysis.Normed.Group.Tannery
import Mathlib.Data.List.OfFn
import Mathlib.Data.Set.Finite.List
import Mathlib.LinearAlgebra.Matrix.Permutation

/-!
# The words behind Gaussian belief propagation with several loops

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `SeveralLoops.lean`. The setting is several loops through one variable, with small transports. A word is
a list of loops with directions, and it is reduced if it never goes back at once along the loop it came from.

* `mul_words`: a sum over the reduced words inverts `S + ∑ a l`, in any complete topological ring.
* `twisted_inverse`, `trace_formula`: with unitary matrices on the loops, the exact covariance is a sum over reduced words, weighted with the traces of the words. **The empty word is belief propagation.**
* `tendsto_belief`: if the normalised traces of the other words vanish, the covariances converge to that of belief propagation.
* `exists_group`, `exists_covers`: there are permutation matrices with this property. So belief propagation is the limit of the exact covariances on finite covers.
-/

open Matrix Filter Topology
open scoped ComplexOrder Kronecker

universe u

namespace Lenticulum.LoopWords

open SeveralLoops

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-! ### Sums over words -/

/-- The same loop in the other direction. -/
def bar (l : ι × Bool) : ι × Bool := (l.1, !l.2)

omit [Fintype ι] [DecidableEq ι] in
@[simp] theorem bar_bar (l : ι × Bool) : bar (bar l) = l := by simp [bar]

omit [Fintype ι] [DecidableEq ι] in
theorem reduced_cons (l : ι × Bool) (w : List (ι × Bool)) : FreeGroup.IsReduced (l :: w) ↔ FreeGroup.IsReduced w ∧ w.head? ≠ some (bar l) := by
  cases w with
  | nil => simp
  | cons k w =>
    rw [FreeGroup.isReduced_cons_cons, and_comm]
    refine and_congr_right fun _ => ?_
    obtain ⟨i, b⟩ := l
    obtain ⟨j, c⟩ := k
    simp only [List.head?_cons, bar, ne_eq, Option.some.injEq, Prod.mk.injEq, not_and]
    constructor
    · rintro h rfl; have := h rfl; subst this; simp
    · rintro h rfl; have := h rfl; revert this; cases b <;> cases c <;> simp

/-- The product along a word, zero if it is not reduced. -/
noncomputable def along {𝔸 : Type*} [Ring 𝔸] (t : ι × Bool → 𝔸) (w : List (ι × Bool)) : 𝔸 :=
  @ite _ (FreeGroup.IsReduced w) (Classical.propDecidable _) (w.map t).prod 0

omit [Fintype ι] in
theorem along_cons {𝔸 : Type*} [Ring 𝔸] (t : ι × Bool → 𝔸) (l : ι × Bool) (w : List (ι × Bool)) :
    along t (l :: w) = t l * (along t w - if w.head? = some (bar l) then along t w else 0) := by
  by_cases h : w.head? = some (bar l)
  · rw [ite_eq_left h, sub_self, mul_zero, along, ite_eq_right (by rw [reduced_cons]; exact fun h1 => h1.2 h)]
  · rw [ite_eq_right h, sub_zero, along, along]
    by_cases h1 : FreeGroup.IsReduced w
    · rw [ite_eq_left ((reduced_cons l w).2 ⟨h1, h⟩), ite_eq_left h1, List.map_cons, List.prod_cons]
    · rw [ite_eq_right fun h2 => h1 ((reduced_cons l w).1 h2).1, ite_eq_right h1, mul_zero]

/-- A word is empty or has a first letter. -/
def consEquiv (L : Type*) : Unit ⊕ (L × List L) ≃ List L where
  toFun := Sum.elim (fun _ => []) fun q => q.1 :: q.2
  invFun
    | [] => Sum.inl ()
    | l :: w => Sum.inr (l, w)
  left_inv := by rintro (_ | _) <;> rfl
  right_inv := by rintro (_ | _) <;> rfl

theorem tsum_list {E : Type*} [AddCommGroup E] [UniformSpace E] [IsUniformAddGroup E] [CompleteSpace E] [T2Space E] {L : Type*} [Fintype L] {g : List L → E} (hg : Summable g) :
    ∑' w, g w = g [] + ∑ l, ∑' w, g (l :: w) := by
  have h1 : ∀ l, Summable fun w => g (l :: w) := fun l => hg.comp_injective fun a b h => (List.cons.inj h).2
  have h2 : HasSum (fun q : L × List L => g (q.1 :: q.2)) (∑ l, ∑' w, g (l :: w)) := by
    have h3 : Summable fun q : L × List L => g (q.1 :: q.2) := hg.comp_injective fun a b h => Prod.ext (List.cons.inj h).1 (List.cons.inj h).2
    have h4 := h3.hasSum.prod_fiberwise fun l => (h1 l).hasSum
    rw [(hasSum_fintype _).unique h4]
    exact h3.hasSum
  refine ((consEquiv L).hasSum_iff.1 ?_).tsum_eq
  exact HasSum.sum (f := g ∘ consEquiv L) (hasSum_unique _) h2

section Ring

variable {𝔸 : Type*} [Ring 𝔸] [UniformSpace 𝔸] [IsUniformAddGroup 𝔸] [CompleteSpace 𝔸] [T2Space 𝔸] [IsTopologicalRing 𝔸]

/-- **The sum over reduced words is an inverse.** For a fixed point of belief propagation with the transports `t`, whose words can be summed. -/
theorem mul_words {S B W : 𝔸} {a t V : ι × Bool → 𝔸} (hW : B * W = 1) (hV : ∀ l, V l = B - a l * t (bar l)) (ht : ∀ l, V l * t l = -a l) (hB : B = S + ∑ l, a l * t (bar l))
    (hs : Summable (along t)) : (S + ∑ l, a l) * ((∑' w, along t w) * W) = 1 := by
  set X := ∑' w, along t w with hX
  set Y : ι × Bool → 𝔸 := fun l => ∑' w, along t (l :: w) with hY
  have h1 : X = 1 + ∑ l, Y l := by rw [hX, tsum_list hs]; simp [along, hY]
  have hi : ∀ l, Summable fun w : List (ι × Bool) => if w.head? = some l then along t w else 0 := fun l => by
    have := hs.indicator {w : List (ι × Bool) | w.head? = some l}
    refine this.congr fun w => ?_
    simp [Set.indicator_apply]
  have h2 : ∀ l, (∑' w : List (ι × Bool), if w.head? = some l then along t w else 0) = Y l := fun l => by
    rw [tsum_list (hi l)]
    simp only [List.head?_nil, reduceCtorEq, ite_false, zero_add, List.head?_cons, Option.some.injEq]
    rw [Finset.sum_eq_single l (fun k _ hk => by simp [hk]) (by simp)]
    simp [hY]
  have h3 : ∀ l, Y l = t l * (X - Y (bar l)) := fun l => by
    rw [show Y l = ∑' w, t l * (along t w - if w.head? = some (bar l) then along t w else 0) from tsum_congr fun w => along_cons t l w, Summable.tsum_mul_left _ (hs.sub (hi (bar l))), Summable.tsum_sub hs (hi (bar l)), h2]
  have h4 : ∀ l, a l * X = a l * t (bar l) * X - B * Y l := fun l => by
    have e1 : V l * Y l = -a l * (X - Y (bar l)) := by conv_lhs => rw [h3 l]
                                                       rw [← mul_assoc, ht]
    have e2 : a l * Y (bar l) = a l * t (bar l) * (X - Y l) := by conv_lhs => rw [h3 (bar l), bar_bar]
                                                                  rw [mul_assoc]
    rw [hV l] at e1
    have e3 : a l * X = a l * Y (bar l) - (B - a l * t (bar l)) * Y l := by rw [e1]; noncomm_ring
    rw [e3, e2]; noncomm_ring
  have h5 : (S + ∑ l, a l) * X = B := by
    have e : ∑ l, Y l = X - 1 := by rw [h1]; abel
    rw [add_mul, Finset.sum_mul, Finset.sum_congr rfl fun l _ => h4 l, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.mul_sum, e]
    have : S * X + ((∑ l, a l * t (bar l)) * X - B * (X - 1)) = (S + ∑ l, a l * t (bar l)) * X - B * X + B := by noncomm_ring
    rw [this, ← hB]; abel
  rw [← mul_assoc, h5, hW]

end Ring

/-- Words of a small weight can be summed. -/
theorem summable_pow_length {L : Type*} [Fintype L] {q : ℝ} (hq : 0 ≤ q) (h : Fintype.card L * q < 1) : Summable fun w : List L => q ^ w.length := by
  rw [← List.equivSigmaTuple.symm.summable_iff]
  have e : ((fun w : List L => q ^ w.length) ∘ List.equivSigmaTuple.symm) = fun x : Σ k, Fin k → L => q ^ x.1 := by
    funext x; simp [List.equivSigmaTuple]
  rw [e, summable_sigma_of_nonneg fun x => by positivity]
  refine ⟨fun k => Summable.of_finite, ?_⟩
  simp only [tsum_fintype, Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_fin, nsmul_eq_mul, Nat.cast_pow, ← mul_pow]
  exact summable_geometric_of_lt_one (by positivity) h

/-! ### Matrices -/

section Matrices

variable {n p : Type*} [Fintype n] [DecidableEq n] [Fintype p] [DecidableEq p]

/-- The coupling of a loop in a direction. -/
def coupling (R : ι → Matrix n n ℂ) (l : ι × Bool) : Matrix n n ℂ := bif l.2 then R l.1 else (R l.1)ᴴ

/-- The transport of a loop in a direction. -/
noncomputable def turn (R V V' : ι → Matrix n n ℂ) (l : ι × Bool) : Matrix n n ℂ := -((bif l.2 then V' l.1 else V l.1)⁻¹ * coupling R l)

/-- A unitary matrix for each loop, or its inverse. -/
def unit (U : ι → Matrix p p ℂ) (l : ι × Bool) : Matrix p p ℂ := bif l.2 then U l.1 else (U l.1)ᴴ

/-- The joint precision with unitary matrices on the loops. -/
def twisted (S : Matrix n n ℂ) (R : ι → Matrix n n ℂ) (U : ι → Matrix p p ℂ) : Matrix (n × p) (n × p) ℂ := S ⊗ₖ 1 + ∑ i, (R i ⊗ₖ U i + (R i)ᴴ ⊗ₖ (U i)ᴴ)

/-- The rows of the transports are smaller than `q`. -/
def Small (R V V' : ι → Matrix n n ℂ) (q : ℝ) : Prop := 0 ≤ q ∧ Fintype.card (ι × Bool) * q < 1 ∧ ∀ l i, ∑ j, ‖turn R V V' l i j‖ ≤ q

omit [Fintype n] [DecidableEq n] [Fintype p] [DecidableEq p] in
theorem sub_kron (M N : Matrix n n ℂ) (W : Matrix p p ℂ) : (M - N) ⊗ₖ W = M ⊗ₖ W - N ⊗ₖ W := by ext x y; simp [kroneckerMap_apply, sub_mul]

omit [Fintype n] [DecidableEq n] [Fintype p] [DecidableEq p] in
theorem neg_kron (M : Matrix n n ℂ) (W : Matrix p p ℂ) : (-M) ⊗ₖ W = -(M ⊗ₖ W) := by ext x y; simp [kroneckerMap_apply]

omit [Fintype n] [DecidableEq n] [Fintype p] [DecidableEq p] in
theorem sum_kron {L : Type*} (s : Finset L) (M : L → Matrix n n ℂ) (W : Matrix p p ℂ) : (∑ l ∈ s, M l) ⊗ₖ W = ∑ l ∈ s, M l ⊗ₖ W := by
  ext x y; simp [kroneckerMap_apply, Matrix.sum_apply, Finset.sum_mul]

omit [Fintype ι] [DecidableEq ι] [DecidableEq p] in
theorem unit_mul_bar {U : ι → Matrix p p ℂ} [DecidableEq p] (hU : ∀ i, U i ∈ unitaryGroup p ℂ) (l : ι × Bool) : unit U l * unit U (bar l) = 1 := by
  obtain ⟨i, b⟩ := l
  cases b
  · exact mem_unitaryGroup_iff'.1 (hU i)
  · exact mem_unitaryGroup_iff.1 (hU i)

omit [Fintype ι] [DecidableEq ι] in
theorem unit_mem {U : ι → Matrix p p ℂ} (hU : ∀ i, U i ∈ unitaryGroup p ℂ) (l : ι × Bool) : unit U l ∈ unitaryGroup p ℂ := by
  obtain ⟨i, b⟩ := l
  cases b
  · exact Unitary.star_mem (hU i)
  · exact hU i

omit [Fintype ι] [DecidableEq ι] in
theorem prod_mem {U : ι → Matrix p p ℂ} (hU : ∀ i, U i ∈ unitaryGroup p ℂ) (w : List (ι × Bool)) : (w.map (unit U)).prod ∈ unitaryGroup p ℂ :=
  Submonoid.list_prod_mem _ fun x hx => by obtain ⟨l, _, rfl⟩ := List.mem_map.1 hx; exact unit_mem hU l

omit [Fintype ι] [DecidableEq ι] in
theorem row_le {T : ι × Bool → Matrix n n ℂ} {q : ℝ} (hq : 0 ≤ q) (h : ∀ l i, ∑ j, ‖T l i j‖ ≤ q) : ∀ (w : List (ι × Bool)) (i : n), ∑ j, ‖(w.map T).prod i j‖ ≤ q ^ w.length
  | [], i => by
    simp only [List.map_nil, List.prod_nil, List.length_nil, pow_zero, Matrix.one_apply]
    rw [Finset.sum_eq_single i (fun j _ hj => by simp [hj.symm]) (by simp)]; simp
  | l :: w, i => by
    rw [List.map_cons, List.prod_cons, List.length_cons, pow_succ']
    calc ∑ j, ‖(T l * (w.map T).prod) i j‖ ≤ ∑ j, ∑ k, ‖T l i k‖ * ‖(w.map T).prod k j‖ := Finset.sum_le_sum fun j _ => by
          rw [Matrix.mul_apply]; exact (norm_sum_le _ _).trans (Finset.sum_le_sum fun k _ => norm_mul_le _ _)
      _ = ∑ k, ‖T l i k‖ * ∑ j, ‖(w.map T).prod k j‖ := by rw [Finset.sum_comm]; simp only [Finset.mul_sum]
      _ ≤ ∑ k, ‖T l i k‖ * q ^ w.length := Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (row_le hq h w k) (norm_nonneg _)
      _ ≤ q * q ^ w.length := by rw [← Finset.sum_mul]; exact mul_le_mul_of_nonneg_right (h l i) (by positivity)

omit [Fintype ι] [DecidableEq ι] in
theorem along_row_le {T : ι × Bool → Matrix n n ℂ} {q : ℝ} (hq : 0 ≤ q) (h : ∀ l i, ∑ j, ‖T l i j‖ ≤ q) (w : List (ι × Bool)) (i : n) : ∑ j, ‖along T w i j‖ ≤ q ^ w.length := by
  by_cases hw : FreeGroup.IsReduced w
  · rw [along, ite_eq_left hw]; exact row_le hq h w i
  · rw [along, ite_eq_right hw]; simp only [Matrix.zero_apply, norm_zero, Finset.sum_const_zero]; positivity

omit [Fintype ι] [DecidableEq ι] in
theorem along_kronecker (T : ι × Bool → Matrix n n ℂ) (U : ι × Bool → Matrix p p ℂ) (w : List (ι × Bool)) : along (fun l => T l ⊗ₖ U l) w = along T w ⊗ₖ (w.map U).prod := by
  by_cases hw : FreeGroup.IsReduced w
  · rw [along, along, ite_eq_left hw, ite_eq_left hw]
    clear hw
    induction w with
    | nil => simp
    | cons l w ih => rw [List.map_cons, List.prod_cons, ih, List.map_cons, List.prod_cons, List.map_cons, List.prod_cons, mul_kronecker_mul]
  · rw [along, along, ite_eq_right hw, ite_eq_right hw, zero_kronecker]

variable {S B : Matrix n n ℂ} {R V V' : ι → Matrix n n ℂ} {U : ι → Matrix p p ℂ} {q : ℝ}

omit [DecidableEq ι] in
theorem summable_along (hU : ∀ i, U i ∈ unitaryGroup p ℂ) (hq : Small R V V' q) : Summable (along fun l => turn R V V' l ⊗ₖ unit U l) := by
  refine Pi.summable.2 fun x => Pi.summable.2 fun y => ?_
  refine Summable.of_norm_bounded (summable_pow_length hq.1 hq.2.1) fun w => ?_
  rw [along_kronecker, kroneckerMap_apply, norm_mul]
  have h1 := (Finset.single_le_sum (f := fun j => ‖along (turn R V V') w x.1 j‖) (fun j _ => norm_nonneg _) (Finset.mem_univ y.1)).trans (along_row_le hq.1 hq.2.2 w x.1)
  have h2 := entry_norm_bound_of_unitary (prod_mem hU w) x.2 y.2
  calc _ ≤ q ^ w.length * 1 := mul_le_mul h1 h2 (norm_nonneg _) (pow_nonneg hq.1 _)
    _ = _ := mul_one _

/-- **The exact covariance is a sum over reduced words**, for all unitary matrices on the loops. -/
theorem twisted_inverse (h : Bouquet S R V V' B) (hU : ∀ i, U i ∈ unitaryGroup p ℂ) (hq : Small R V V' q) :
    (twisted S R U)⁻¹ = (∑' w, along (fun l => turn R V V' l ⊗ₖ unit U l) w) * (B⁻¹ ⊗ₖ 1) := by
  refine inv_eq_right_inv ?_
  set C : ι × Bool → Matrix n n ℂ := fun l => bif l.2 then V' l.1 else V l.1 with hC
  have hCu : ∀ l, IsUnit (C l).det := fun l => by
    obtain ⟨i, b⟩ := l
    cases b
    · exact VectorLoop.det_unit (h.posV i)
    · exact VectorLoop.det_unit (h.posV' i)
  have hm : ∀ l, coupling R l * turn R V V' (bar l) = B - C l := fun l => by
    obtain ⟨i, b⟩ := l
    cases b
    · simp only [coupling, turn, bar, hC, Bool.cond_false, Bool.cond_true, Bool.not_false, Matrix.mul_neg]; rw [h.cavity i]; noncomm_ring
    · simp only [coupling, turn, bar, hC, Bool.cond_false, Bool.cond_true, Bool.not_true, Matrix.mul_neg]; rw [h.cavity' i]; noncomm_ring
  have hk : ∀ l, (coupling R l ⊗ₖ unit U l) * (turn R V V' (bar l) ⊗ₖ unit U (bar l)) = (B - C l) ⊗ₖ 1 := fun l => by rw [← mul_kronecker_mul, hm, unit_mul_bar hU]
  have hs : ∑ l, (B - C l) = B - S := by
    rw [Fintype.sum_prod_type]
    simp only [Fintype.sum_bool, hC, Bool.cond_true, Bool.cond_false]
    have e1 : ∀ i, B - V' i + (B - V i) = -(R i * (V i)⁻¹ * (R i)ᴴ + (R i)ᴴ * (V' i)⁻¹ * R i) := fun i => by
      have a : B - V' i = -(R i * (V i)⁻¹ * (R i)ᴴ) := by rw [sub_eq_iff_eq_add]; conv_rhs => rw [h.cavity' i]
                                                          abel
      have b : B - V i = -((R i)ᴴ * (V' i)⁻¹ * R i) := by rw [sub_eq_iff_eq_add]; conv_rhs => rw [h.cavity i]
                                                          abel
      rw [a, b]; abel
    have e2 : B - S = -∑ i, (R i * (V i)⁻¹ * (R i)ᴴ + (R i)ᴴ * (V' i)⁻¹ * R i) := by rw [sub_eq_iff_eq_add]; exact h.belief.trans (by abel)
    rw [e2, ← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun i _ => e1 i
  have e : twisted S R U = S ⊗ₖ 1 + ∑ l, coupling R l ⊗ₖ unit U l := by
    rw [twisted, Fintype.sum_prod_type]; simp only [Fintype.sum_bool, coupling, unit, Bool.cond_true, Bool.cond_false]
  rw [e]
  refine mul_words (B := B ⊗ₖ 1) (V := fun l => C l ⊗ₖ 1) ?_ (fun l => ?_) (fun l => ?_) ?_ (summable_along hU hq)
  · rw [← mul_kronecker_mul, mul_nonsing_inv _ (VectorLoop.det_unit h.pos), Matrix.one_mul, one_kronecker_one]
  · rw [hk, ← sub_kron, sub_sub_cancel]
  · rw [← mul_kronecker_mul, Matrix.one_mul, turn, Matrix.mul_neg, ← Matrix.mul_assoc, mul_nonsing_inv _ (hCu l), Matrix.one_mul, neg_kron]
  · simp only [hk]
    rw [← sum_kron, hs, ← add_kronecker, add_sub_cancel]

/-- The average over the copies. -/
noncomputable def average (M : Matrix (n × p) (n × p) ℂ) : Matrix n n ℂ := fun i j => (Fintype.card p : ℂ)⁻¹ * ∑ a, M (i, a) (j, a)

omit [Fintype n] [DecidableEq n] [DecidableEq p] in
theorem average_kronecker (T : Matrix n n ℂ) (W : Matrix p p ℂ) (i j : n) : average (T ⊗ₖ W) i j = T i j * ((Fintype.card p : ℂ)⁻¹ * W.trace) := by
  simp only [average, kroneckerMap_apply, ← Finset.mul_sum, trace, diag_apply]; ring

/-- **The trace formula.** The empty word contributes the covariance of belief propagation, and every other word its normalised trace. -/
theorem trace_formula (h : Bouquet S R V V' B) (hU : ∀ i, U i ∈ unitaryGroup p ℂ) (hq : Small R V V' q) (i j : n) :
    average (twisted S R U)⁻¹ i j = ∑' w, (along (turn R V V') w * B⁻¹) i j * ((Fintype.card p : ℂ)⁻¹ * (w.map (unit U)).prod.trace) := by
  have hs := (summable_along hU hq).hasSum.mul_right (B⁻¹ ⊗ₖ (1 : Matrix p p ℂ))
  rw [← twisted_inverse h hU hq] at hs
  let φ : Matrix (n × p) (n × p) ℂ →+ ℂ :=
    { toFun := fun M => average M i j
      map_zero' := by simp [average]
      map_add' := fun M N => by simp [average, Finset.sum_add_distrib, mul_add] }
  have hφ : Continuous φ := by change Continuous fun M : Matrix (n × p) (n × p) ℂ => (Fintype.card p : ℂ)⁻¹ * ∑ a, M (i, a) (j, a); fun_prop
  have h1 := hs.map φ hφ
  refine h1.tsum_eq.symm.trans (tsum_congr fun w => ?_)
  change average _ i j = _
  rw [along_kronecker, ← mul_kronecker_mul, Matrix.mul_one, average_kronecker]

omit [Fintype ι] [DecidableEq ι] in
theorem norm_trace_le (hU : ∀ i, U i ∈ unitaryGroup p ℂ) (w : List (ι × Bool)) : ‖(Fintype.card p : ℂ)⁻¹ * (w.map (unit U)).prod.trace‖ ≤ 1 := by
  rw [norm_mul, norm_inv, Complex.norm_natCast]
  have h1 : ‖(w.map (unit U)).prod.trace‖ ≤ Fintype.card p := by
    refine (norm_sum_le _ _).trans ((Finset.sum_le_sum fun a _ => entry_norm_bound_of_unitary (prod_mem hU w) a a).trans ?_)
    simp
  rcases (Nat.cast_nonneg (α := ℝ) (Fintype.card p)).eq_or_lt with h0 | h0
  · rw [← h0]; simp
  · rw [inv_mul_le_iff₀ h0, mul_one]; exact h1

end Matrices

/-- **The limit is belief propagation**, if the normalised traces of all nonempty reduced words vanish. -/
theorem tendsto_belief {n : Type*} [Fintype n] [DecidableEq n] {S B : Matrix n n ℂ} {R V V' : ι → Matrix n n ℂ} {q : ℝ} (h : Bouquet S R V V' B) (hq : Small R V V' q)
    {p : ℕ → Type*} [∀ N, Fintype (p N)] [∀ N, DecidableEq (p N)] [∀ N, Nonempty (p N)] {U : ∀ N, ι → Matrix (p N) (p N) ℂ} (hU : ∀ N i, U N i ∈ unitaryGroup (p N) ℂ)
    (ht : ∀ w : List (ι × Bool), FreeGroup.IsReduced w → w ≠ [] → Tendsto (fun N => (Fintype.card (p N) : ℂ)⁻¹ * (w.map (unit (U N))).prod.trace) atTop (𝓝 0)) (i j : n) :
    Tendsto (fun N => average (twisted S R (U N))⁻¹ i j) atTop (𝓝 (B⁻¹ i j)) := by
  classical
  simp only [trace_formula h (hU _) hq]
  have e : B⁻¹ i j = ∑' w : List (ι × Bool), if w = [] then B⁻¹ i j else 0 := (tsum_ite_eq [] fun _ => B⁻¹ i j).symm
  rw [e]
  set c := ∑ k, ‖B⁻¹ k j‖ with hc
  refine tendsto_tsum_of_dominated_convergence ((summable_pow_length (L := ι × Bool) hq.1 hq.2.1).mul_right c) (fun w => ?_) (Eventually.of_forall fun N w => ?_)
  · by_cases hw : w = []
    · subst hw
      rw [ite_eq_left rfl]
      refine tendsto_const_nhds.congr fun N => ?_
      have : (Fintype.card (p N) : ℂ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
      simp [along, trace_one, this]
    · rw [ite_eq_right hw]
      by_cases hr : FreeGroup.IsReduced w
      · simpa using (ht w hr hw).const_mul ((along (turn R V V') w * B⁻¹) i j)
      · simp [along, hr]
  · rw [norm_mul]
    refine (mul_le_of_le_one_right (norm_nonneg _) (norm_trace_le (hU N) w)).trans ?_
    rw [Matrix.mul_apply]
    calc _ ≤ ∑ k, ‖along (turn R V V') w i k‖ * ‖B⁻¹ k j‖ := (norm_sum_le _ _).trans (Finset.sum_le_sum fun k _ => norm_mul_le _ _)
      _ ≤ ∑ k, ‖along (turn R V V') w i k‖ * c := Finset.sum_le_sum fun k _ =>
          mul_le_mul_of_nonneg_left (Finset.single_le_sum (f := fun k => ‖B⁻¹ k j‖) (fun k _ => norm_nonneg _) (Finset.mem_univ k)) (norm_nonneg _)
      _ ≤ _ := by rw [← Finset.sum_mul]; exact mul_le_mul_of_nonneg_right (along_row_le hq.1 hq.2.2 w i) (Finset.sum_nonneg fun k _ => norm_nonneg _)

/-! ### Finite covers -/

/-- A generator or its inverse. -/
def letter {G : Type*} [Group G] (g : ι → G) (l : ι × Bool) : G := bif l.2 then g l.1 else (g l.1)⁻¹

/-- **Short words can be seen in a finite group**: for each length `K` there is a finite group with elements `g i` in which no nonempty reduced word up to this length is one. -/
theorem exists_group {ι : Type u} [Finite ι] (K : ℕ) : ∃ (G : Type u) (_ : Group G) (_ : Finite G) (g : ι → G), ∀ w : List (ι × Bool), FreeGroup.IsReduced w → w ≠ [] → w.length ≤ K →
    (w.map (letter g)).prod ≠ 1 := by
  classical
  let F := {x : FreeGroup ι // x.toWord.length ≤ K}
  have hF : Finite F := by
    have : Finite {l : List (ι × Bool) // l.length ≤ K} := (List.finite_length_le (ι × Bool) K).to_subtype
    exact Finite.of_injective (fun x : F => (⟨x.1.toWord, x.2⟩ : {l : List (ι × Bool) // l.length ≤ K})) fun x y h => Subtype.ext (FreeGroup.toWord_injective (congrArg Subtype.val h))
  have := Fintype.ofFinite F
  let e : ∀ i, {x : F // (FreeGroup.of i * x.1).toWord.length ≤ K} ≃ {y : F // ((FreeGroup.of i)⁻¹ * y.1).toWord.length ≤ K} := fun i =>
    { toFun := fun x => ⟨⟨FreeGroup.of i * x.1.1, x.2⟩, by rw [inv_mul_cancel_left]; exact x.1.2⟩
      invFun := fun y => ⟨⟨(FreeGroup.of i)⁻¹ * y.1.1, y.2⟩, by rw [mul_inv_cancel_left]; exact y.1.2⟩
      left_inv := fun x => by simp
      right_inv := fun y => by simp }
  refine ⟨Equiv.Perm F, inferInstance, inferInstance, fun i => (e i).extendSubtype, fun w hw h0 hK => ?_⟩
  have key : ∀ v : List (ι × Bool), ∀ hv : v.length ≤ K, (v.map (letter fun i => (e i).extendSubtype)).prod ⟨1, by simp⟩ = ⟨FreeGroup.mk v, FreeGroup.norm_mk_le.trans hv⟩ := fun v => by
    induction v with
    | nil => intro _; rfl
    | cons l v ih =>
      intro hv
      have hv' : v.length ≤ K := (Nat.le_succ _).trans hv
      rw [List.map_cons, List.prod_cons, Equiv.Perm.mul_apply, ih hv']
      obtain ⟨i, b⟩ := l
      have hmk : FreeGroup.mk ((i, b) :: v) = (bif b then FreeGroup.of i else (FreeGroup.of i)⁻¹) * FreeGroup.mk v := by
        cases b <;> simp [FreeGroup.of, FreeGroup.inv_mk, FreeGroup.mul_mk, FreeGroup.invRev]
      have hl : (FreeGroup.mk ((i, b) :: v)).toWord.length ≤ K := FreeGroup.norm_mk_le.trans hv
      cases b
      · change (e i).extendSubtype⁻¹ _ = _
        rw [Equiv.Perm.inv_eq_iff_eq, Equiv.extendSubtype_apply_of_mem _ _ (by change (FreeGroup.of i * FreeGroup.mk ((i, false) :: v)).toWord.length ≤ K
                                                                               rw [hmk, Bool.cond_false, mul_inv_cancel_left]; exact FreeGroup.norm_mk_le.trans hv')]
        refine Subtype.ext ?_
        change FreeGroup.mk v = FreeGroup.of i * FreeGroup.mk ((i, false) :: v)
        rw [hmk]; simp
      · change (e i).extendSubtype _ = _
        rw [Equiv.extendSubtype_apply_of_mem _ _ (by change (FreeGroup.of i * FreeGroup.mk v).toWord.length ≤ K; rw [hmk] at hl; exact hl)]
        exact Subtype.ext hmk.symm
  intro h1
  have h2 := key w hK
  rw [h1] at h2
  have h3 : FreeGroup.mk w = 1 := (congrArg Subtype.val h2).symm
  have h4 := congrArg FreeGroup.toWord h3
  rw [FreeGroup.toWord_mk, hw.reduce_eq, FreeGroup.toWord_one] at h4
  exact h0 h4

section Regular

variable {G : Type*} [Group G] [Fintype G] [DecidableEq G]

/-- The permutation of a group by a multiplication, as a matrix. -/
def regular (g : G) : Matrix G G ℂ := (Equiv.mulLeft g⁻¹).permMatrix ℂ

omit [Fintype G] in
theorem regular_apply (g a b : G) : regular g a b = if a = g * b then 1 else 0 := by
  rw [regular, Equiv.Perm.permMatrix, PEquiv.toMatrix_apply]
  simp [Equiv.toPEquiv_apply, inv_mul_eq_iff_eq_mul]

theorem regular_mul (g h : G) : regular (g * h) = regular g * regular h := by
  ext a b
  simp [Matrix.mul_apply, regular_apply, mul_assoc]

omit [Fintype G] in
theorem regular_one : regular (1 : G) = 1 := by ext a b; simp [regular_apply, Matrix.one_apply]

omit [Fintype G] in
theorem regular_star (g : G) : (regular g)ᴴ = regular g⁻¹ := by
  ext a b
  simp only [conjTranspose_apply, regular_apply, eq_inv_mul_iff_mul_eq, eq_comm (a := b)]
  split_ifs <;> simp

theorem regular_mem (g : G) : regular g ∈ unitaryGroup G ℂ := by
  rw [mem_unitaryGroup_iff, star_eq_conjTranspose, regular_star, ← regular_mul, mul_inv_cancel, regular_one]

theorem regular_trace {g : G} (hg : g ≠ 1) : (regular g).trace = 0 := by simp [trace, regular_apply, hg]

theorem prod_regular {ι : Type*} (g : ι → G) (w : List (ι × Bool)) : (w.map (unit fun i => regular (g i))).prod = regular (w.map (letter g)).prod := by
  induction w with
  | nil => simp [regular_one]
  | cons l w ih =>
    obtain ⟨i, b⟩ := l
    rw [List.map_cons, List.prod_cons, List.map_cons, List.prod_cons, regular_mul, ih]
    cases b <;> simp [unit, letter, regular_star]

end Regular

/-- **Belief propagation is the limit of finite covers.** There are permutations of finite sets, the same for all models with loops in `ι`, such that the exact covariances of the covers, averaged over
the copies of the variable, converge to the covariance of belief propagation. -/
theorem exists_covers (ι : Type u) [Fintype ι] [DecidableEq ι] : ∃ (p : ℕ → Type u) (_ : ∀ N, Fintype (p N)) (_ : ∀ N, DecidableEq (p N)) (σ : ∀ N, ι → Equiv.Perm (p N)),
    ∀ (n : Type) [Fintype n] [DecidableEq n] (S B : Matrix n n ℂ) (R V V' : ι → Matrix n n ℂ) (q : ℝ), Bouquet S R V V' B → Small R V V' q → ∀ i j,
      Tendsto (fun N => average (twisted S R fun i => (σ N i).permMatrix ℂ)⁻¹ i j) atTop (𝓝 (B⁻¹ i j)) := by
  classical
  choose G hG hf g hg using fun K => exists_group (ι := ι) K
  let hF : ∀ N, Fintype (G N) := fun N => Fintype.ofFinite _
  refine ⟨G, hF, fun N => Classical.decEq _, fun N i => Equiv.mulLeft (g N i)⁻¹, fun n _ _ S B R V V' q h hq i j => ?_⟩
  refine tendsto_belief (U := fun N i => regular (g N i)) h hq (fun N i => regular_mem _) (fun w hw h0 => ?_) i j
  refine tendsto_const_nhds.congr' ?_
  filter_upwards [eventually_ge_atTop w.length] with N hN
  rw [prod_regular, regular_trace (hg N w hw h0 hN), mul_zero]

/-- **An example within the bound**: two scalar loops with the coupling `2/13`. Propagation gives the precision `35/39`. -/
theorem small_example : Bouquet (1 : Matrix (Fin 1) (Fin 1) ℂ) (fun _ : Fin 2 => (2 / 13 : ℂ) • 1) (fun _ => (12 / 13 : ℂ) • 1) (fun _ => (12 / 13 : ℂ) • 1) ((35 / 39 : ℂ) • 1) ∧
    Small (fun _ : Fin 2 => (2 / 13 : ℂ) • (1 : Matrix (Fin 1) (Fin 1) ℂ)) (fun _ => (12 / 13 : ℂ) • 1) (fun _ => (12 / 13 : ℂ) • 1) (1 / 6) := by
  have hi : ((12 / 13 : ℂ) • (1 : Matrix (Fin 1) (Fin 1) ℂ))⁻¹ = (13 / 12 : ℂ) • 1 := by rw [VectorLoop.inv_smul_one (by norm_num)]; norm_num
  have hR : ((2 / 13 : ℂ) • (1 : Matrix (Fin 1) (Fin 1) ℂ))ᴴ = (2 / 13 : ℂ) • 1 := by rw [conjTranspose_smul, conjTranspose_one]; simp
  have hV : ((12 / 13 : ℂ) • (1 : Matrix (Fin 1) (Fin 1) ℂ)).PosDef := by simpa using VectorLoop.posDef_smul_one (n := Fin 1) (c := 12 / 13) (by norm_num)
  refine ⟨⟨?_, fun _ => ?_, fun _ => ?_, ?_, fun _ => hV, fun _ => hV⟩, by norm_num, by norm_num [Fintype.card_prod], ?_⟩
  · rw [hi, hR]; ext i j; fin_cases i; fin_cases j; simp only [Fin.sum_univ_two, Matrix.sub_apply, Matrix.add_apply]; norm_num
  · rw [hi, hR]; ext i j; fin_cases i; fin_cases j; norm_num
  · rw [hi, hR]; ext i j; fin_cases i; fin_cases j; norm_num
  · simpa using VectorLoop.posDef_smul_one (n := Fin 1) (c := 35 / 39) (by norm_num)
  · rintro ⟨_, b⟩ i
    fin_cases i
    cases b <;> simp only [turn, coupling, Bool.cond_true, Bool.cond_false, hR, hi] <;> norm_num

end Lenticulum.LoopWords
