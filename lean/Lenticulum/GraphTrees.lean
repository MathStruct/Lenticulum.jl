import Lenticulum.SmallBounds
import Mathlib.Analysis.CStarAlgebra.ContinuousFunctionalCalculus.Order

/-!
# Exactly when Gaussian belief propagation has a fixed point

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `GraphExistence.lean`. A graph is unrolled from a variable `v` into a tree: from each variable the tree goes on along all edges except the
one it came from, up to the depth `k`. Every variable and every edge of the tree carries the matrix of the model.

* `tree`: the joint precision of the unrolled tree.
* `root_variance`: the exact covariance at the root of the tree of depth `k`, if this tree is positive definite, is the one of propagation after `k` steps.
* `fixed_iff_trees`: there is a fixed point with positive precisions if and only if all these trees are positive definite and the covariances at their roots stay bounded.
* `fixed_phase`: phases, such as signs, of the couplings do not matter.
-/

open Matrix Filter Topology
open scoped ComplexOrder MatrixOrder Matrix.Norms.L2Operator

namespace Lenticulum.GraphTrees

open SeveralLoops LoopWords GraphWords GraphExistence SmallCouplings SmallBounds

/-! ### Block matrices -/

section Blocks

variable {n k : Type*} [Fintype n] [DecidableEq n] [Fintype k] [DecidableEq k]

theorem posDef_blocks {A : Matrix n n ℂ} {B : Matrix n k ℂ} {D : Matrix k k ℂ} (hD : D.PosDef) : (fromBlocks A B Bᴴ D).PosDef ↔ (A - B * D⁻¹ * Bᴴ).PosDef := by
  have := hD.isUnit.invertible
  have h1 := hD.fromBlocks₂₂ A B
  have h2 : (fromBlocks A B Bᴴ D).det = D.det * (A - B * D⁻¹ * Bᴴ).det := by rw [det_fromBlocks₂₂, invOf_eq_nonsing_inv]
  constructor
  · intro h
    refine (h1.1 h.posSemidef).posDef_iff_isUnit.2 ((isUnit_iff_isUnit_det _).2 ?_)
    have h3 := VectorLoop.det_unit h
    rw [h2] at h3; exact isUnit_of_mul_isUnit_right h3
  · intro h
    refine (h1.2 h.posSemidef).posDef_iff_isUnit.2 ((isUnit_iff_isUnit_det _).2 ?_)
    rw [h2]; exact (VectorLoop.det_unit hD).mul (VectorLoop.det_unit h)

theorem inv_blocks {A : Matrix n n ℂ} {B : Matrix n k ℂ} {D : Matrix k k ℂ} (hD : D.PosDef) (h : (A - B * D⁻¹ * Bᴴ).PosDef) : (fromBlocks A B Bᴴ D)⁻¹.toBlocks₁₁ = (A - B * D⁻¹ * Bᴴ)⁻¹ := by
  have := hD.isUnit.invertible
  have h' : (A - B * ⅟D * Bᴴ).PosDef := by rwa [invOf_eq_nonsing_inv]
  have := h'.isUnit.invertible
  have := ((posDef_blocks hD).2 h).isUnit.invertible
  rw [← invOf_eq_nonsing_inv, invOf_fromBlocks₂₂_eq, toBlocks_fromBlocks₁₁]
  simp only [invOf_eq_nonsing_inv]

/-- A row of blocks. -/
def row {L : Type*} {p : L → Type*} (A : ∀ l, Matrix n (p l) ℂ) : Matrix n (Σ l, p l) ℂ := fun i j => A j.1 i j.2

omit [Fintype n] [DecidableEq n] in
theorem row_blocks {L : Type*} [Fintype L] [DecidableEq L] {p : L → Type*} [∀ l, Fintype (p l)] (A : ∀ l, Matrix n (p l) ℂ) (E : ∀ l, Matrix (p l) (p l) ℂ) :
    row A * blockDiagonal' E * (row A)ᴴ = ∑ l, A l * E l * (A l)ᴴ := by
  have h1 : row A * blockDiagonal' E = row fun l => A l * E l := by
    ext i ⟨l, j⟩
    rw [Matrix.mul_apply, Fintype.sum_sigma, Finset.sum_eq_single l (fun a _ ha => Finset.sum_eq_zero fun k _ => by rw [blockDiagonal'_apply_ne _ _ _ ha, mul_zero]) (by simp)]
    simp only [blockDiagonal'_apply_eq]; rfl
  rw [h1]
  ext i j
  rw [Matrix.mul_apply, Fintype.sum_sigma, Matrix.sum_apply]
  exact Finset.sum_congr rfl fun l _ => rfl

omit [Fintype n] [DecidableEq n] [DecidableEq k] in
theorem corner {q : Type*} [Fintype q] (C : Matrix n k ℂ) (E : Matrix (k ⊕ q) (k ⊕ q) ℂ) : fromCols C 0 * E * (fromCols C (0 : Matrix n q ℂ))ᴴ = C * E.toBlocks₁₁ * Cᴴ := by
  rw [conjTranspose_fromCols_eq_fromRows_conjTranspose]
  conv_lhs => rw [← fromBlocks_toBlocks E]
  rw [fromCols_mul_fromBlocks, fromCols_mul_fromRows]
  simp

/-- A bound for the inverse is a lower bound for the matrix. -/
theorem le_of_inv_norm {X : Matrix n n ℂ} (hX : X.PosDef) {c : ℝ} (hc : 0 < c) (h : ‖X⁻¹‖ ≤ c) : ((c⁻¹ : ℝ) : ℂ) • 1 ≤ X := by
  have h1 : X⁻¹ ≤ (c : ℂ) • 1 := by
    have h2 := IsSelfAdjoint.le_algebraMap_norm_self X⁻¹ hX.inv.isHermitian
    refine (h2.trans (le_of_eq ?_)).trans (smul_mono h)
    rw [Algebra.algebraMap_eq_smul_one]; ext i j; simp
  have h2 := VectorLoop.inv_antitone hX.inv (VectorLoop.posDef_smul_one hc) (le_iff.1 h1)
  rw [nonsing_inv_nonsing_inv _ (VectorLoop.det_unit hX), VectorLoop.inv_smul_one (by exact_mod_cast hc.ne'), ← Complex.ofReal_inv] at h2
  exact le_iff.2 h2

end Blocks

universe u₁ u₂ u₃

variable {I : Type u₁} [DecidableEq I] {m : I → Type u₂} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type u₃} [Fintype ι] [DecidableEq ι] {s t : ι → I}
  {S : ∀ v, Matrix (m v) (m v) ℂ} {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {x y : Messages m s t}

/-! ### The tree -/

/-- The steps that start at `v`, without the step `a`. -/
abbrev Steps (s t : ι → I) (v : I) (a : Option (ι × Bool)) := {l : ι × Bool // start s t l = v ∧ a ≠ some l}

/-- The indices of the tree below its root `v`, up to the depth `k`, if the step `a` is not allowed at the root. For each step there is the variable where it ends, and the tree below that one, where the way back is not allowed. -/
def Below (m : I → Type u₂) (s t : ι → I) : ℕ → I → Option (ι × Bool) → Type (max u₂ u₃)
  | 0, _, _ => PEmpty
  | k + 1, v, a => Σ l : Steps s t v a, m (start s t (bar l.1)) ⊕ Below m s t k (start s t (bar l.1)) (some (bar l.1))

instance fintypeBelow : ∀ k v a, Fintype (Below m s t k v a)
  | 0, _, _ => inferInstanceAs (Fintype PEmpty)
  | k + 1, v, a =>
    letI := fun l : Steps s t v a => fintypeBelow k (start s t (bar l.1)) (some (bar l.1))
    inferInstanceAs (Fintype (Σ l : Steps s t v a, m (start s t (bar l.1)) ⊕ Below m s t k (start s t (bar l.1)) (some (bar l.1))))

instance decidableBelow : ∀ k v a, DecidableEq (Below m s t k v a)
  | 0, _, _ => inferInstanceAs (DecidableEq PEmpty)
  | k + 1, v, a =>
    letI := fun l : Steps s t v a => decidableBelow k (start s t (bar l.1)) (some (bar l.1))
    inferInstanceAs (DecidableEq (Σ l : Steps s t v a, m (start s t (bar l.1)) ⊕ Below m s t k (start s t (bar l.1)) (some (bar l.1))))

/-- The coupling along a step, from where it starts to where it ends. -/
def coup (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) : ∀ l : ι × Bool, Matrix (m (start s t l)) (m (start s t (bar l))) ℂ
  | (i, true) => R i
  | (i, false) => (R i)ᴴ

/-- The coupling along a step that starts at `v`. -/
def coupAt (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) {v : I} (l : ι × Bool) (h : start s t l = v) : Matrix (m v) (m (start s t (bar l))) ℂ := fun i j => coup R l (h.symm ▸ i) j

/-- The couplings of the root with the tree below it: each step couples it with the variable where the step ends, and with nothing further below. -/
def link (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) : ∀ k v a, Matrix (m v) (Below m s t k v a) ℂ
  | 0, _, _ => 0
  | _ + 1, _, _ => row fun l => fromCols (coupAt R l.1 l.2.1) 0

/-- The precision of the tree without its root. -/
def below (S : ∀ v, Matrix (m v) (m v) ℂ) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) : ∀ k v a, Matrix (Below m s t k v a) (Below m s t k v a) ℂ
  | 0, _, _ => 0
  | k + 1, _, _ => blockDiagonal' fun l => fromBlocks (S _) (link R k (start s t (bar l.1)) (some (bar l.1))) (link R k (start s t (bar l.1)) (some (bar l.1)))ᴴ (below S R k (start s t (bar l.1)) (some (bar l.1)))

/-- **The joint precision of the unrolled tree** with the root `v` and the depth `k`. If `a` is a step, the root does not go on along it. -/
def tree (S : ∀ v, Matrix (m v) (m v) ℂ) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (k : ℕ) (v : I) (a : Option (ι × Bool)) : Matrix (m v ⊕ Below m s t k v a) (m v ⊕ Below m s t k v a) ℂ :=
  fromBlocks (S v) (link R k v a) (link R k v a)ᴴ (below S R k v a)

/-! ### What is left at the root -/

/-- What the messages leave of the precision at `v`, without the message of the step `a`. -/
def left (S : ∀ v, Matrix (m v) (m v) ℂ) (x : Messages m s t) (v : I) (a : Option (ι × Bool)) : Matrix (m v) (m v) ℂ :=
  S v - ∑ l, if a = some l then 0 else (Pi.single (start s t l) (messageM x l) : ∀ v, Matrix (m v) (m v) ℂ) v

/-- The cavity precision where a step starts. -/
def cav (S : ∀ v, Matrix (m v) (m v) ℂ) (x : Messages m s t) : ∀ l : ι × Bool, Matrix (m (start s t l)) (m (start s t l)) ℂ
  | (i, true) => atStart S x i
  | (i, false) => atEnd S x i

omit [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] in
theorem left_none (v : I) : left S x v none = S v - load x v := by rw [left, load_steps]; simp

omit [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] in
theorem left_some (l : ι × Bool) : left S x (start s t l) (some l) = cav S x l := by
  have h1 : cav S x l = S (start s t l) - load x (start s t l) + messageM x l := by obtain ⟨i, _ | _⟩ := l <;> rfl
  have h2 : ∑ l', (if some l = some l' then 0 else (Pi.single (start s t l') (messageM x l') : ∀ v, Matrix (m v) (m v) ℂ) (start s t l)) =
      ∑ l' ∈ Finset.univ.erase l, (Pi.single (start s t l') (messageM x l') : ∀ v, Matrix (m v) (m v) ℂ) (start s t l) := by
    rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ l), ite_eq_left rfl, zero_add]
    exact Finset.sum_congr rfl fun l' hl' => ite_eq_right fun h => Finset.ne_of_mem_erase hl' (Option.some.inj h).symm
  rw [h1, left, h2, load_steps, ← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ l), Pi.single_eq_same]; abel

omit [DecidableEq ι] in
theorem message_next (l : ι × Bool) : messageM (next S R x) l = coup R l * (cav S x (bar l))⁻¹ * (coup R l)ᴴ := by
  obtain ⟨i, _ | _⟩ := l
  · change (R i)ᴴ * (atStart S x i)⁻¹ * R i = (R i)ᴴ * (atStart S x i)⁻¹ * (R i)ᴴᴴ
    rw [conjTranspose_conjTranspose]
  · rfl

omit [Fintype ι] [DecidableEq ι] [∀ v, DecidableEq (m v)] in
theorem coupAt_conj {v : I} (l : ι × Bool) (h : start s t l = v) (X : Matrix (m (start s t (bar l))) (m (start s t (bar l))) ℂ) :
    coupAt R l h * X * (coupAt R l h)ᴴ = (Pi.single (start s t l) (coup R l * X * (coup R l)ᴴ) : ∀ v, Matrix (m v) (m v) ℂ) v := by
  subst h; rw [Pi.single_eq_same]; rfl

theorem tree_pos_iff {k : ℕ} {v : I} {a : Option (ι × Bool)} (h : (below S R k v a).PosDef) : (tree S R k v a).PosDef ↔ (S v - link R k v a * (below S R k v a)⁻¹ * (link R k v a)ᴴ).PosDef := posDef_blocks h

omit [DecidableEq I] [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] [Fintype ι] in
theorem below_of_tree {k : ℕ} {v : I} {a : Option (ι × Bool)} (h : (tree S R k v a).PosDef) : (below S R k v a).PosDef := h.submatrix Sum.inr_injective

omit [DecidableEq I] [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] [Fintype ι] in
theorem tree_of_below {k : ℕ} {v : I} {a : Option (ι × Bool)} (h : (below S R (k + 1) v a).PosDef) (l : Steps s t v a) : (tree S R k (start s t (bar l.1)) (some (bar l.1))).PosDef := by
  have h1 := h.submatrix (e := fun j => (⟨l, j⟩ : Below m s t (k + 1) v a)) fun i j hij => eq_of_heq (Sigma.mk.inj hij).2
  refine (congrArg PosDef ?_).mp h1
  ext i j
  exact blockDiagonal'_apply_eq (fun l : Steps s t v a => tree S R k (start s t (bar l.1)) (some (bar l.1))) l i j

/-- **What is left at the root** of a tree of depth `k`, after everything below it is eliminated, is what `k` steps of propagation leave. -/
theorem root_left : ∀ (k : ℕ) (v : I) (a : Option (ι × Bool)), (below S R k v a).PosDef → S v - link R k v a * (below S R k v a)⁻¹ * (link R k v a)ᴴ = left S ((next S R)^[k] 0) v a
  | 0, v, a, _ => by
    have h1 : link R 0 v a = 0 := rfl
    have h2 : ∀ l, messageM (0 : Messages m s t) l = 0 := fun l => by obtain ⟨i, _ | _⟩ := l <;> rfl
    rw [h1, Matrix.zero_mul, Matrix.zero_mul, left, Function.iterate_zero_apply]
    simp [h2]
  | k + 1, v, a, h => by
    have hT := tree_of_below h
    have e1 : (below S R (k + 1) v a)⁻¹ = blockDiagonal' fun l : Steps s t v a => (tree S R k (start s t (bar l.1)) (some (bar l.1)))⁻¹ := block_inv hT
    have e2 : link R (k + 1) v a * (below S R (k + 1) v a)⁻¹ * (link R (k + 1) v a)ᴴ =
        ∑ l : Steps s t v a, fromCols (coupAt R l.1 l.2.1) 0 * (tree S R k (start s t (bar l.1)) (some (bar l.1)))⁻¹ * (fromCols (coupAt R l.1 l.2.1) 0)ᴴ := by
      rw [e1]; exact row_blocks (fun l : Steps s t v a => fromCols (coupAt R l.1 l.2.1) 0) _
    have e3 : ∀ l : Steps s t v a, fromCols (coupAt R l.1 l.2.1) 0 * (tree S R k (start s t (bar l.1)) (some (bar l.1)))⁻¹ * (fromCols (coupAt R l.1 l.2.1) 0)ᴴ =
        if a = some l.1 then 0 else (Pi.single (start s t l.1) (messageM ((next S R)^[k + 1] 0) l.1) : ∀ v, Matrix (m v) (m v) ℂ) v := fun l => by
      have hb := below_of_tree (hT l)
      have h1 := (tree_pos_iff hb).1 (hT l)
      rw [corner, tree, inv_blocks hb h1, root_left k _ _ hb, left_some, coupAt_conj, ite_eq_right l.2.2, Function.iterate_succ_apply', message_next]
    rw [e2, left, Finset.sum_congr rfl fun l _ => e3 l]
    congr 1
    rw [← Finset.sum_subtype (Finset.univ.filter fun l => start s t l = v ∧ a ≠ some l) (by simp)
      fun l => if a = some l then 0 else (Pi.single (start s t l) (messageM ((next S R)^[k + 1] 0) l) : ∀ v, Matrix (m v) (m v) ℂ) v, Finset.sum_filter]
    refine Finset.sum_congr rfl fun l _ => ?_
    by_cases h1 : a = some l
    · simp [h1]
    · by_cases h2 : start s t l = v
      · rw [ite_eq_left ⟨h2, h1⟩]
      · rw [ite_eq_right fun h => h2 h.1, ite_eq_right h1, Pi.single_eq_of_ne (Ne.symm h2)]

theorem below_pos : ∀ k : ℕ, (∀ j < k, ∀ l, (cav S ((next S R)^[j] 0) l).PosDef) → ∀ v a, (below S R k v a).PosDef
  | 0, _, _, _ => PosDef.of_dotProduct_mulVec_pos (Matrix.ext fun i => i.elim) fun x hx => (hx (funext fun i => i.elim)).elim
  | k + 1, h, v, a => by
    refine block_posDef (D := fun l : Steps s t v a => tree S R k (start s t (bar l.1)) (some (bar l.1))) fun l => ?_
    have hb := below_pos k (fun j hj => h j (hj.trans (Nat.lt_succ_self k))) (start s t (bar l.1)) (some (bar l.1))
    rw [tree_pos_iff hb, root_left k _ _ hb, left_some]
    exact h k (Nat.lt_succ_self k) _

/-- **The tree of depth `k` computes `k` steps of propagation**, if its joint precision is positive definite: its covariance at the root is the covariance of the belief. -/
theorem root_variance {k : ℕ} {v : I} (h : (tree S R k v none).PosDef) :
    (S v - load ((next S R)^[k] 0) v).PosDef ∧ (tree S R k v none)⁻¹.toBlocks₁₁ = (S v - load ((next S R)^[k] 0) v)⁻¹ := by
  have hb := below_of_tree h
  have h1 := (tree_pos_iff hb).1 h
  have h2 := root_left k v none hb
  rw [left_none] at h2
  refine ⟨h2 ▸ h1, ?_⟩
  rw [tree, inv_blocks hb h1, h2]

/-! ### The criterion -/

/-- With positive trees and bounded covariances at their roots, the messages from zero converge to a fixed point. -/
theorem fixed_of_trees (h : ∀ k v, (tree S R k v none).PosDef) {c : ℝ} (hc : ∀ k v, ‖(tree S R k v none)⁻¹.toBlocks₁₁‖ ≤ c) :
    ∃ x, Tendsto (fun k => (next S R)^[k] 0) atTop (𝓝 x) ∧ next S R x = x ∧ 0 ≤ x ∧ ∀ v, (S v - load x v).PosDef := by
  have hp : ∀ k v, (S v - load ((next S R)^[k] 0) v).PosDef := fun k v => (root_variance (h k v)).1
  have hd : 0 < max c 1 := lt_max_of_lt_right one_pos
  have hl : ∀ k v, (((max c 1)⁻¹ : ℝ) : ℂ) • 1 ≤ S v - load ((next S R)^[k] 0) v := fun k v =>
    le_of_inv_norm (hp k v) hd (by rw [← (root_variance (h k v)).2]; exact (hc k v).trans (le_max_left _ _))
  have hq : ∀ v, (0 : Matrix (m v) (m v) ℂ) ≤ (((max c 1)⁻¹ : ℝ) : ℂ) • 1 := fun v => nonneg_iff_posSemidef.2 (VectorLoop.posDef_smul_one (inv_pos.2 hd)).posSemidef
  have h0 : ∀ k, 0 ≤ (next S R)^[k] 0 := fun k => by
    induction k with
    | zero => exact le_rfl
    | succ k ih => rw [Function.iterate_succ_apply']; exact next_nonneg ih (hp k)
  have hm : ∀ k, (next S R)^[k] 0 ≤ (next S R)^[k + 1] 0 := fun k => by
    induction k with
    | zero => exact h0 1
    | succ k ih =>
      have := next_mono (R := R) (h0 (k + 1)) (hp (k + 1)) ih
      rwa [← Function.iterate_succ_apply' (next S R), ← Function.iterate_succ_apply' (next S R)] at this
  have hb : ∀ k v, load ((next S R)^[k] 0) v ≤ S v := fun k v => sub_nonneg.1 ((hq v).trans (hl k v))
  choose a ha using fun i => exists_limit (fun k => (h0 k).1 i) (fun k => (hm k).1 i) fun k => (le_load (h0 k) i).1.trans (hb k _)
  choose b hb' using fun i => exists_limit (fun k => (h0 k).2 i) (fun k => (hm k).2 i) fun k => (le_load (h0 k) i).2.trans (hb k _)
  have ht : Tendsto (fun k => (next S R)^[k] 0) atTop (𝓝 (a, b)) := (tendsto_pi_nhds.2 ha).prodMk_nhds (tendsto_pi_nhds.2 hb')
  have h0' : (0 : Messages m s t) ≤ (a, b) := ⟨fun i => ge_of_tendsto' (ha i) fun k => (h0 k).1 i, fun i => ge_of_tendsto' (hb' i) fun k => (h0 k).2 i⟩
  have hp' : ∀ v, (S v - load ((a, b) : Messages m s t) v).PosDef := fun v => posDef_of_le (VectorLoop.posDef_smul_one (inv_pos.2 hd))
    (ge_of_tendsto' ((tendsto_const_nhds (x := S v)).sub (((continuous_load v).tendsto _).comp ht)) fun k => hl k v)
  refine ⟨(a, b), ht, ?_, h0', hp'⟩
  refine tendsto_nhds_unique ((continuousAt_next (R := R) h0' hp').tendsto.comp ht) ((ht.comp (tendsto_add_atTop_nat 1)).congr fun k => ?_)
  exact Function.iterate_succ_apply' (next S R) k 0

/-- With a fixed point, all trees are positive definite, and their covariances at the root converge. -/
theorem trees_of_upper (h : Upper S R y) : (∀ k v, (tree S R k v none).PosDef) ∧ ∃ x, (GraphFixed S s t R (atEnd S x) (atStart S x) (S - load x)) ∧
    ∀ v, Tendsto (fun k => (tree S R k v none)⁻¹.toBlocks₁₁) atTop (𝓝 (S v - load x v)⁻¹) := by
  have hb := iterate_bounds h
  have hc : ∀ k l, (cav S ((next S R)^[k] 0) l).PosDef := fun k l => by
    have := cavity_pos (hb k).1 (belief_pos h.pos (hb k).2.2)
    obtain ⟨i, _ | _⟩ := l
    · exact (this i).2
    · exact (this i).1
  have hT : ∀ k v, (tree S R k v none).PosDef := fun k v => by
    have h1 := below_pos k (fun j _ => hc j) v none
    rw [tree_pos_iff h1, root_left k v none h1, left_none]
    exact belief_pos h.pos (hb k).2.2 v
  obtain ⟨x, h1, h2, h3, h4, _⟩ := messages_converge h
  refine ⟨hT, x, fixed_of_messages h2 h3 h4, fun v => ?_⟩
  have h5 := (inv_continuousAt (h4 v)).tendsto.comp ((tendsto_const_nhds (x := S v)).sub (((continuous_load v).tendsto x).comp h1))
  exact h5.congr fun k => (root_variance (hT k v)).2.symm

/-- **Exactly when there is a fixed point.** Gaussian belief propagation has a fixed point with positive precisions if and only if every unrolled tree has a positive definite joint precision and the covariances at the roots
stay bounded. -/
theorem fixed_iff_trees [Finite I] : (∃ V V' B, GraphFixed S s t R V V' B) ↔ (∀ k v, (tree S R k v none).PosDef) ∧ ∃ c : ℝ, ∀ k v, ‖(tree S R k v none)⁻¹.toBlocks₁₁‖ ≤ c := by
  have := Fintype.ofFinite I
  constructor
  · intro h
    obtain ⟨y, hy⟩ := exists_fixed_iff.1 h
    obtain ⟨h1, x, _, h2⟩ := trees_of_upper hy
    refine ⟨h1, ?_⟩
    choose c hc using fun v => (h2 v).norm.bddAbove_range
    refine ⟨∑ v, |c v|, fun k v => ((hc v ⟨k, rfl⟩).trans (le_abs_self _)).trans (Finset.single_le_sum (f := fun v => |c v|) (fun v _ => abs_nonneg _) (Finset.mem_univ v))⟩
  · rintro ⟨h, c, hc⟩
    obtain ⟨x, _, h1, h2, h3⟩ := fixed_of_trees h hc
    exact ⟨_, _, _, fixed_of_messages h1 h2 h3⟩

omit [DecidableEq ι] in
/-- **Phases of the couplings do not matter**, so in particular their signs do not. -/
theorem fixed_phase {u : ι → ℂ} (hu : ∀ i, ‖u i‖ = 1) : (∃ V V' B, GraphFixed S s t (fun i => u i • R i) V V' B) ↔ ∃ V V' B, GraphFixed S s t R V V' B := by
  have h1 : ∀ i, u i * star (u i) = 1 := fun i => by rw [Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq, hu]; simp
  have h2 : next S (fun i => u i • R i) = next S R := by
    funext x
    refine Prod.ext (funext fun i => ?_) (funext fun i => ?_)
    · simp only [next, conjTranspose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul]; rw [mul_comm (star (u i)), h1, one_smul]
    · simp only [next, conjTranspose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul]; rw [h1, one_smul]
  rw [exists_fixed_iff, exists_fixed_iff]
  exact exists_congr fun y => ⟨fun h => ⟨h.nonneg, h.pos, h2 ▸ h.next_le⟩, fun h => ⟨h.nonneg, h.pos, h2 ▸ h.next_le⟩⟩

end Lenticulum.GraphTrees
