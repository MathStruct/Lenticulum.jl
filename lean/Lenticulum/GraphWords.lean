import Lenticulum.LoopWords
import Mathlib.Data.Matrix.Block
import Mathlib.Data.Fin.Tuple.Basic

/-!
# The words behind Gaussian belief propagation on a graph

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `LoopWords.lean`. Variables `v : I` of any sizes, and edges `i : ι` from `s i` to `t i`. Several edges between two
variables and edges from a variable to itself are allowed.

* `GraphFixed.bouquet`: all variables taken as one, a fixed point on a graph is a fixed point for loops through one variable. So the theorems of `LoopWords.lean` hold for graphs.
* `Contracting.summing`: a condition for the sum over words that does not get worse with the number of edges.
* `walk_of_ne_zero`: only words that are walks on the graph contribute.
* `graph_formula`, `graph_error`, `exact_of_no_walk`, `graph_tendsto`, `graph_covers`: the covariance as a sum over walks, the error of propagation, and its limit on finite covers.
-/

open Matrix Filter Topology
open scoped ComplexOrder Kronecker

universe u

namespace Lenticulum.GraphWords

open SeveralLoops LoopWords

/-! ### When the sum converges -/

section Contracting

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {n : Type*} [Fintype n] [DecidableEq n]

/-- There are positive weights that shrink by a factor `q < 1` with each step that does not go back. The first index of a step has to be reached by the step before it. -/
def Contracting (T : ι × Bool → Matrix n n ℂ) : Prop :=
  ∃ (ρ : ι × Bool → n → ℝ) (q : ℝ), (∀ l i, 0 < ρ l i) ∧ 0 ≤ q ∧ q < 1 ∧ ∀ l i, (∃ k, T l k i ≠ 0) → ∑ l', (if l' = bar l then 0 else ∑ j, ‖T l' i j‖ * ρ l' j) ≤ q * ρ l i

/-- The weight of all ways to go on with a word after the step `l`. -/
noncomputable def cost (T : ι × Bool → Matrix n n ℂ) (ρ : ι × Bool → n → ℝ) : List (ι × Bool) → ι × Bool → n → ℝ
  | [], l, i => ρ l i
  | l' :: w, l, i => if l' = bar l then 0 else ∑ j, ‖T l' i j‖ * cost T ρ w l' j

omit [Fintype ι] [DecidableEq n] in
theorem cost_nonneg {T : ι × Bool → Matrix n n ℂ} {ρ : ι × Bool → n → ℝ} (hρ : ∀ l i, 0 < ρ l i) : ∀ w l i, 0 ≤ cost T ρ w l i
  | [], l, i => (hρ l i).le
  | l' :: w, l, i => by
    rw [cost]
    split_ifs
    · exact le_rfl
    · exact Finset.sum_nonneg fun j _ => mul_nonneg (norm_nonneg _) (cost_nonneg hρ w l' j)

omit [DecidableEq n] in
theorem cost_sum_le {T : ι × Bool → Matrix n n ℂ} {ρ : ι × Bool → n → ℝ} {q : ℝ} (hq : 0 ≤ q)
    (h : ∀ l i, (∃ k, T l k i ≠ 0) → ∑ l', (if l' = bar l then 0 else ∑ j, ‖T l' i j‖ * ρ l' j) ≤ q * ρ l i) :
    ∀ (k : ℕ) (l : ι × Bool) (i : n), (∃ k, T l k i ≠ 0) → ∑ f : Fin k → ι × Bool, cost T ρ (List.ofFn f) l i ≤ q ^ k * ρ l i
  | 0, l, i, _ => by simp [cost]
  | k + 1, l, i, hl => by
    have e : ∑ f : Fin (k + 1) → ι × Bool, cost T ρ (List.ofFn f) l i = ∑ l', if l' = bar l then 0 else ∑ j, ‖T l' i j‖ * ∑ f : Fin k → ι × Bool, cost T ρ (List.ofFn f) l' j := by
      rw [← (Fin.consEquiv fun _ : Fin (k + 1) => ι × Bool).sum_comp, Fintype.sum_prod_type]
      refine Finset.sum_congr rfl fun l' _ => ?_
      have e1 : ∀ f : Fin k → ι × Bool, List.ofFn ((Fin.consEquiv fun _ : Fin (k + 1) => ι × Bool) (l', f)) = l' :: List.ofFn f := fun f => by
        rw [List.ofFn_succ]; simp [Fin.consEquiv]
      simp only [e1, cost]
      by_cases hb : l' = bar l
      · simp [hb]
      · simp only [hb, ite_false, Finset.mul_sum]; rw [Finset.sum_comm]
    rw [e]
    calc _ ≤ ∑ l', q ^ k * (if l' = bar l then 0 else ∑ j, ‖T l' i j‖ * ρ l' j) := Finset.sum_le_sum fun l' _ => by
          split_ifs
          · simp
          · rw [Finset.mul_sum]
            refine Finset.sum_le_sum fun j _ => ?_
            by_cases h0 : T l' i j = 0
            · simp [h0]
            · calc _ ≤ ‖T l' i j‖ * (q ^ k * ρ l' j) := mul_le_mul_of_nonneg_left (cost_sum_le hq h k l' j ⟨i, h0⟩) (norm_nonneg _)
                _ = _ := by ring
      _ ≤ q ^ k * (q * ρ l i) := by rw [← Finset.mul_sum]; exact mul_le_mul_of_nonneg_left (h l i hl) (by positivity)
      _ = _ := by ring

omit [DecidableEq n] in
theorem summable_cost {T : ι × Bool → Matrix n n ℂ} {ρ : ι × Bool → n → ℝ} {q : ℝ} (hρ : ∀ l i, 0 < ρ l i) (hq : 0 ≤ q) (h1 : q < 1)
    (h : ∀ l i, (∃ k, T l k i ≠ 0) → ∑ l', (if l' = bar l then 0 else ∑ j, ‖T l' i j‖ * ρ l' j) ≤ q * ρ l i) {l : ι × Bool} {i : n} (hl : ∃ k, T l k i ≠ 0) :
    Summable fun w => cost T ρ w l i := by
  rw [← List.equivSigmaTuple.symm.summable_iff]
  have e : ((fun w => cost T ρ w l i) ∘ List.equivSigmaTuple.symm) = fun x : Σ k, Fin k → ι × Bool => cost T ρ (List.ofFn x.2) l i := by funext x; simp [List.equivSigmaTuple]
  rw [e, summable_sigma_of_nonneg fun x => cost_nonneg hρ _ _ _]
  refine ⟨fun k => Summable.of_finite, ?_⟩
  simp only [tsum_fintype]
  exact Summable.of_nonneg_of_le (fun k => Finset.sum_nonneg fun f _ => cost_nonneg hρ _ _ _) (fun k => cost_sum_le hq h k l i hl) ((summable_geometric_of_lt_one hq h1).mul_right _)

omit [Fintype ι] in
theorem along_le_cost {T : ι × Bool → Matrix n n ℂ} {ρ : ι × Bool → n → ℝ} {c : ℝ} (hc : 0 < c) (hρ : ∀ l i, c ≤ ρ l i) :
    ∀ (w : List (ι × Bool)) (l : ι × Bool) (i j : n), w.head? ≠ some (bar l) → c * ‖along T w i j‖ ≤ cost T ρ w l i
  | [], l, i, j, _ => by
    have h1 : ‖along T [] i j‖ ≤ 1 := by simp only [along, FreeGroup.IsReduced.nil, ite_true, List.map_nil, List.prod_nil, Matrix.one_apply]; split_ifs <;> simp
    exact (mul_le_of_le_one_right hc.le h1).trans (hρ l i)
  | l' :: w, l, i, j, hw => by
    have hl : l' ≠ bar l := fun h => hw (by rw [h]; rfl)
    have hρ' : ∀ l i, 0 < ρ l i := fun l i => hc.trans_le (hρ l i)
    rw [cost, ite_eq_right hl, along_cons]
    by_cases hb : w.head? = some (bar l')
    · rw [ite_eq_left hb, sub_self, Matrix.mul_zero, Matrix.zero_apply, norm_zero, mul_zero]
      exact Finset.sum_nonneg fun j _ => mul_nonneg (norm_nonneg _) (cost_nonneg hρ' w l' j)
    · rw [ite_eq_right hb, sub_zero, Matrix.mul_apply]
      calc _ ≤ c * ∑ k, ‖T l' i k‖ * ‖along T w k j‖ := mul_le_mul_of_nonneg_left ((norm_sum_le _ _).trans (Finset.sum_le_sum fun k _ => norm_mul_le _ _)) hc.le
        _ = ∑ k, ‖T l' i k‖ * (c * ‖along T w k j‖) := by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun k _ => by ring
        _ ≤ _ := Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (along_le_cost hc hρ w l' k j hb) (norm_nonneg _)

/-- **The sum over the words converges absolutely** if the steps contract for some weights. -/
theorem Contracting.summing {T : ι × Bool → Matrix n n ℂ} (h : Contracting T) : Summing T := fun i j => by
  obtain ⟨ρ, q, hρ, hq, h1, h⟩ := h
  obtain ⟨c, hc, hcρ⟩ : ∃ c : ℝ, 0 < c ∧ ∀ l i, c ≤ ρ l i := by
    rcases isEmpty_or_nonempty ((ι × Bool) × n) with he | he
    · exact ⟨1, one_pos, fun l i => (he.false (l, i)).elim⟩
    · obtain ⟨x, hx⟩ := Finite.exists_min fun x : (ι × Bool) × n => ρ x.1 x.2
      exact ⟨ρ x.1 x.2, hρ _ _, fun l i => hx (l, i)⟩
  rw [← (consEquiv (ι × Bool)).summable_iff]
  refine Summable.sum (f := (fun w => ‖along T w i j‖) ∘ consEquiv (ι × Bool)) Summable.of_finite ?_
  change Summable fun x : (ι × Bool) × List (ι × Bool) => ‖along T (x.1 :: x.2) i j‖
  have h2 : ∀ l k, Summable fun w => ‖T l i k‖ * (c⁻¹ * cost T ρ w l k) := fun l k => by
    by_cases h0 : T l i k = 0
    · simp [h0, summable_zero]
    · exact ((summable_cost hρ hq h1 h ⟨i, h0⟩).mul_left _).mul_left _
  have h3 : ∀ l, Summable fun w => ‖along T (l :: w) i j‖ := fun l => by
    refine Summable.of_nonneg_of_le (fun _ => norm_nonneg _) (fun w => ?_) (summable_sum fun k (_ : k ∈ Finset.univ) => h2 l k)
    rw [along_cons]
    by_cases hb : w.head? = some (bar l)
    · rw [ite_eq_left hb, sub_self, Matrix.mul_zero, Matrix.zero_apply, norm_zero]
      exact Finset.sum_nonneg fun k _ => mul_nonneg (norm_nonneg _) (mul_nonneg (inv_nonneg.2 hc.le) (cost_nonneg hρ _ _ _))
    · rw [ite_eq_right hb, sub_zero, Matrix.mul_apply]
      refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun k _ => (norm_mul_le _ _).trans (mul_le_mul_of_nonneg_left ?_ (norm_nonneg _)))
      rw [le_inv_mul_iff₀ hc]
      exact along_le_cost hc hcρ w l k j hb
  rw [summable_prod_of_nonneg fun x => norm_nonneg _]
  exact ⟨h3, Summable.of_finite⟩

end Contracting

/-! ### A graph as loops through one variable -/

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)]

/-- A variable in the list of all variables. -/
def inc (v : I) : Matrix (Σ v, m v) (m v) ℂ := fun x j => if x = ⟨v, j⟩ then 1 else 0

omit [Fintype I] in
theorem place_apply {u v : I} (M : Matrix (m u) (m v) ℂ) (i : m u) (j : m v) : (inc u * M * (inc v)ᴴ : Matrix (Σ v, m v) (Σ v, m v) ℂ) ⟨u, i⟩ ⟨v, j⟩ = M i j := by
  simp [Matrix.mul_apply, inc, apply_ite]

omit [Fintype I] in
theorem place_ne {u v : I} (M : Matrix (m u) (m v) ℂ) {x y : Σ v, m v} (h : (inc u * M * (inc v)ᴴ : Matrix (Σ v, m v) (Σ v, m v) ℂ) x y ≠ 0) : x.1 = u ∧ y.1 = v := by
  constructor
  · by_contra hx
    refine h ?_
    have : ∀ a, inc u x a = 0 := fun a => ite_eq_right fun e => hx (by rw [e])
    simp [Matrix.mul_apply, this]
  · by_contra hy
    refine h ?_
    have : ∀ a, inc v y a = 0 := fun a => ite_eq_right fun e => hy (by rw [e])
    simp [Matrix.mul_apply, this]

theorem inc_block (D : ∀ v, Matrix (m v) (m v) ℂ) (v : I) : (inc v)ᴴ * blockDiagonal' D * inc v = D v := by
  ext i j
  simp [Matrix.mul_apply, inc, apply_ite]

omit [Fintype I] in
theorem block_single (v : I) (M : Matrix (m v) (m v) ℂ) : blockDiagonal' (Pi.single v M) = inc v * M * (inc v)ᴴ := by
  ext x y
  by_cases h : x.1 = v ∧ y.1 = v
  · obtain ⟨a, i⟩ := x; obtain ⟨b, j⟩ := y
    obtain ⟨rfl, h2⟩ := h
    change b = a at h2; subst h2
    rw [place_apply, blockDiagonal'_apply_eq, Pi.single_eq_same]
  · have h0 : (inc v * M * (inc v)ᴴ : Matrix (Σ v, m v) (Σ v, m v) ℂ) x y = 0 := by by_contra h1; exact h (place_ne M h1)
    rw [h0]
    obtain ⟨a, i⟩ := x; obtain ⟨b, j⟩ := y
    by_cases hab : a = b
    · subst hab
      rw [blockDiagonal'_apply_eq, Pi.single_eq_of_ne fun e => h ⟨e, e⟩]; rfl
    · exact blockDiagonal'_apply_ne _ _ _ hab

theorem block_inv {D : ∀ v, Matrix (m v) (m v) ℂ} (h : ∀ v, (D v).PosDef) : (blockDiagonal' D)⁻¹ = blockDiagonal' fun v => (D v)⁻¹ := by
  refine inv_eq_right_inv ?_
  rw [← blockDiagonal'_mul, ← blockDiagonal'_one]
  exact congrArg _ (funext fun v => mul_nonsing_inv _ (VectorLoop.det_unit (h v)))

omit [Fintype I] [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] in
theorem block_sum {L : Type*} (a : Finset L) (D : L → ∀ v, Matrix (m v) (m v) ℂ) : ∑ i ∈ a, blockDiagonal' (D i) = blockDiagonal' (∑ i ∈ a, D i) :=
  (map_sum (blockDiagonal'AddMonoidHom m m ℂ) D a).symm

omit [∀ v, DecidableEq (m v)] in
theorem block_posDef {D : ∀ v, Matrix (m v) (m v) ℂ} (h : ∀ v, (D v).PosDef) : (blockDiagonal' D).PosDef := by
  refine PosDef.of_dotProduct_mulVec_pos ?_ fun x hx => ?_
  · rw [IsHermitian, blockDiagonal'_conjTranspose]; exact congrArg _ (funext fun v => (h v).1)
  · have e : star x ⬝ᵥ (blockDiagonal' D *ᵥ x) = ∑ v, star (fun i => x ⟨v, i⟩) ⬝ᵥ (D v *ᵥ fun i => x ⟨v, i⟩) := by
      simp only [dotProduct, mulVec, Fintype.sum_sigma]
      refine Finset.sum_congr rfl fun v _ => Finset.sum_congr rfl fun i _ => ?_
      congr 1
      rw [Finset.sum_eq_single v (fun u _ hu => Finset.sum_eq_zero fun j _ => by rw [blockDiagonal'_apply_ne _ _ _ hu.symm, zero_mul]) (by simp)]
      simp only [blockDiagonal'_apply_eq]
    rw [e]
    obtain ⟨⟨v, i⟩, hv⟩ := Function.ne_iff.1 hx
    refine Finset.sum_pos' (fun u _ => (h u).posSemidef.dotProduct_mulVec_nonneg _) ⟨v, Finset.mem_univ _, (h v).dotProduct_mulVec_pos ?_⟩
    exact Function.ne_iff.2 ⟨i, hv⟩

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I}

/-- The couplings of the edges as matrices on all variables. -/
def join (s t : ι → I) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (i : ι) : Matrix (Σ v, m v) (Σ v, m v) ℂ := inc (s i) * R i * (inc (t i))ᴴ

/-- A fixed point of belief propagation on a graph: diagonal blocks `S`, couplings `R i` from `s i` to `t i`, cavity precisions `V i` at `t i` and `V' i` at `s i` without the message of the edge `i`, and
beliefs `B`. -/
structure GraphFixed (S : ∀ v, Matrix (m v) (m v) ℂ) (s t : ι → I) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (V : ∀ i, Matrix (m (t i)) (m (t i)) ℂ) (V' : ∀ i, Matrix (m (s i)) (m (s i)) ℂ)
    (B : ∀ v, Matrix (m v) (m v) ℂ) : Prop where
  belief : B = S - ∑ i, (Pi.single (s i) (R i * (V i)⁻¹ * (R i)ᴴ) + Pi.single (t i) ((R i)ᴴ * (V' i)⁻¹ * R i))
  cavity : ∀ i, V i = B (t i) + (R i)ᴴ * (V' i)⁻¹ * R i
  cavity' : ∀ i, V' i = B (s i) + R i * (V i)⁻¹ * (R i)ᴴ
  pos : ∀ v, (B v).PosDef
  posV : ∀ i, (V i).PosDef
  posV' : ∀ i, (V' i).PosDef

/-- The beliefs, with a cavity precision at one variable. -/
def with' (B : ∀ v, Matrix (m v) (m v) ℂ) (v : I) (M : Matrix (m v) (m v) ℂ) : Matrix (Σ v, m v) (Σ v, m v) ℂ := blockDiagonal' (Function.update B v M)

/-- The precision of all variables, with unitary matrices on the edges. -/
def joint {p : Type*} [DecidableEq p] (S : ∀ v, Matrix (m v) (m v) ℂ) (s t : ι → I) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (U : ι → Matrix p p ℂ) : Matrix ((Σ v, m v) × p) ((Σ v, m v) × p) ℂ :=
  twisted (blockDiagonal' S) (join s t R) U

/-- The transports of the edges as matrices on all variables. -/
noncomputable def steps (s t : ι → I) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (V : ∀ i, Matrix (m (t i)) (m (t i)) ℂ) (V' : ∀ i, Matrix (m (s i)) (m (s i)) ℂ) (B : ∀ v, Matrix (m v) (m v) ℂ) :
    ι × Bool → Matrix (Σ v, m v) (Σ v, m v) ℂ := turn (join s t R) (fun i => with' B (t i) (V i)) fun i => with' B (s i) (V' i)

variable {S : ∀ v, Matrix (m v) (m v) ℂ} {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {V : ∀ i, Matrix (m (t i)) (m (t i)) ℂ} {V' : ∀ i, Matrix (m (s i)) (m (s i)) ℂ} {B : ∀ v, Matrix (m v) (m v) ℂ}

omit [Fintype I] [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] in
theorem update_pos (h : ∀ v, (B v).PosDef) {v : I} {M : Matrix (m v) (m v) ℂ} (hM : M.PosDef) (u : I) : (Function.update B v M u).PosDef := by
  by_cases hu : u = v
  · subst hu; rwa [Function.update_self]
  · rw [Function.update_of_ne hu]; exact h u

theorem inc_with (h : ∀ v, (B v).PosDef) {v : I} {M : Matrix (m v) (m v) ℂ} (hM : M.PosDef) : (inc v)ᴴ * (with' B v M)⁻¹ * inc v = M⁻¹ := by
  rw [with', block_inv (update_pos h hM), inc_block, Function.update_self]

omit [Fintype I] in
theorem with_add (v : I) (M : Matrix (m v) (m v) ℂ) : with' B v (B v + M) = blockDiagonal' B + inc v * M * (inc v)ᴴ := by
  rw [with', ← block_single, ← blockDiagonal'_add]
  refine congrArg _ (funext fun u => ?_)
  by_cases hu : u = v
  · subst hu; simp
  · simp [hu]

omit [DecidableEq ι] in
/-- **A graph is a set of loops through one variable**, the list of all its variables. -/
theorem GraphFixed.bouquet (h : GraphFixed S s t R V V' B) :
    Bouquet (blockDiagonal' S) (join s t R) (fun i => with' B (t i) (V i)) (fun i => with' B (s i) (V' i)) (blockDiagonal' B) := by
  have h1 : ∀ i, join s t R i * (with' B (t i) (V i))⁻¹ * (join s t R i)ᴴ = inc (s i) * (R i * (V i)⁻¹ * (R i)ᴴ) * (inc (s i))ᴴ := fun i => by
    rw [← inc_with h.pos (h.posV i)]
    simp only [join, conjTranspose_mul, conjTranspose_conjTranspose, Matrix.mul_assoc]
  have h2 : ∀ i, (join s t R i)ᴴ * (with' B (s i) (V' i))⁻¹ * join s t R i = inc (t i) * ((R i)ᴴ * (V' i)⁻¹ * R i) * (inc (t i))ᴴ := fun i => by
    rw [← inc_with h.pos (h.posV' i)]
    simp only [join, conjTranspose_mul, conjTranspose_conjTranspose, Matrix.mul_assoc]
  refine ⟨?_, fun i => ?_, fun i => ?_, block_posDef h.pos, fun i => block_posDef (update_pos h.pos (h.posV i)), fun i => block_posDef (update_pos h.pos (h.posV' i))⟩
  · simp only [h1, h2, ← block_single, ← blockDiagonal'_add]
    rw [block_sum, ← blockDiagonal'_sub, ← h.belief]
  · rw [h2, ← with_add, ← h.cavity]
  · rw [h1, ← with_add, ← h.cavity']

theorem diag_inc (D : ∀ v, Matrix (m v) (m v) ℂ) (v : I) : blockDiagonal' D * inc v = inc v * D v := by
  ext ⟨u, i⟩ j
  rw [Matrix.mul_apply, Matrix.mul_apply, Finset.sum_eq_single ⟨v, j⟩ (fun y _ hy => by simp [inc, hy]) (by simp)]
  by_cases hu : u = v
  · subst hu; rw [blockDiagonal'_apply_eq]; simp [inc]
  · rw [blockDiagonal'_apply_ne _ _ _ hu, zero_mul]
    exact (Finset.sum_eq_zero fun k _ => by rw [inc, ite_eq_right fun e => hu (congrArg Sigma.fst e), zero_mul]).symm

omit [Fintype ι] [DecidableEq ι] in
/-- A step along an edge: the inverse cavity precision where it starts, times the coupling, with a minus sign. -/
theorem step_along (h : ∀ v, (B v).PosDef) (hV' : ∀ i, (V' i).PosDef) (i : ι) : steps s t R V V' B (i, true) = inc (s i) * (-((V' i)⁻¹ * R i)) * (inc (t i))ᴴ := by
  simp only [steps, turn, coupling, Bool.cond_true, join]
  rw [with', block_inv (update_pos h (hV' i)), ← Matrix.mul_assoc, ← Matrix.mul_assoc, diag_inc, Function.update_self]
  simp only [Matrix.mul_assoc, Matrix.neg_mul, Matrix.mul_neg]

omit [Fintype ι] [DecidableEq ι] in
/-- A step against the direction of an edge. -/
theorem step_against (h : ∀ v, (B v).PosDef) (hV : ∀ i, (V i).PosDef) (i : ι) : steps s t R V V' B (i, false) = inc (t i) * (-((V i)⁻¹ * (R i)ᴴ)) * (inc (s i))ᴴ := by
  simp only [steps, turn, coupling, Bool.cond_false, join, conjTranspose_mul, conjTranspose_conjTranspose]
  rw [with', block_inv (update_pos h (hV i)), ← Matrix.mul_assoc, diag_inc, Function.update_self]
  simp only [Matrix.mul_assoc, Matrix.neg_mul, Matrix.mul_neg]

/-! ### Walks -/

/-- Where a step starts. -/
def start (s t : ι → I) (l : ι × Bool) : I := bif l.2 then s l.1 else t l.1

/-- A list of steps is a walk from `v` to `u`. -/
def Walk (s t : ι → I) : I → List (ι × Bool) → I → Prop
  | v, [], u => v = u
  | v, l :: w, u => start s t l = v ∧ Walk s t (start s t (bar l)) w u

omit [Fintype ι] [DecidableEq ι] in
theorem step_ne (h : ∀ v, (B v).PosDef) (hV : ∀ i, (V i).PosDef) (hV' : ∀ i, (V' i).PosDef) {l : ι × Bool} {x y : Σ v, m v} (h0 : steps s t R V V' B l x y ≠ 0) :
    x.1 = start s t l ∧ y.1 = start s t (bar l) := by
  obtain ⟨i, b⟩ := l
  cases b
  · rw [step_against h hV] at h0; exact place_ne _ h0
  · rw [step_along h hV'] at h0; exact place_ne _ h0

omit [DecidableEq ι] in
/-- **Only walks on the graph contribute.** -/
theorem walk_of_ne_zero (h : GraphFixed S s t R V V' B) : ∀ (w : List (ι × Bool)) (x y : Σ v, m v), (w.map (steps s t R V V' B)).prod x y ≠ 0 → Walk s t x.1 w y.1
  | [], x, y, h0 => by
    by_contra hxy
    exact h0 (by rw [List.map_nil, List.prod_nil, Matrix.one_apply, ite_eq_right fun e => hxy (by rw [e]; rfl)])
  | l :: w, x, y, h0 => by
    rw [List.map_cons, List.prod_cons, Matrix.mul_apply] at h0
    obtain ⟨z, _, hz⟩ := Finset.exists_ne_zero_of_sum_ne_zero h0
    have h1 := step_ne h.pos h.posV h.posV' (left_ne_zero_of_mul hz)
    have h2 := walk_of_ne_zero h w z y (right_ne_zero_of_mul hz)
    rw [h1.2] at h2
    exact ⟨h1.1.symm, h2⟩

/-! ### The covariance on a graph -/

/-- **The covariance on a graph as a sum over reduced words**, for all unitary matrices on the edges. -/
theorem graph_formula {p : Type*} [Fintype p] [DecidableEq p] {U : ι → Matrix p p ℂ} (h : GraphFixed S s t R V V' B) (hU : ∀ i, U i ∈ unitaryGroup p ℂ) (hs : Summing (steps s t R V V' B))
    (x y : Σ v, m v) : average (joint S s t R U)⁻¹ x y =
      ∑' w, (along (steps s t R V V' B) w * blockDiagonal' fun v => (B v)⁻¹) x y * ((Fintype.card p : ℂ)⁻¹ * (w.map (unit U)).prod.trace) := by
  rw [← block_inv h.pos]
  exact trace_formula h.bouquet hU hs x y

/-- **The error of propagation** on the graph itself: the sum over the nonempty reduced words. By `walk_of_ne_zero` only closed walks contribute. -/
theorem graph_error (h : GraphFixed S s t R V V' B) (hs : Summing (steps s t R V V' B)) (v : I) (i j : m v) :
    (blockDiagonal' S + ∑ i, (join s t R i + (join s t R i)ᴴ))⁻¹ ⟨v, i⟩ ⟨v, j⟩ - (B v)⁻¹ i j =
      ∑' w, if w = [] then 0 else (along (steps s t R V V' B) w * blockDiagonal' fun v => (B v)⁻¹) ⟨v, i⟩ ⟨v, j⟩ := by
  have hU : ∀ i : ι, (fun _ => (1 : Matrix Unit Unit ℂ)) i ∈ unitaryGroup Unit ℂ := fun _ => one_mem _
  have hu : ∀ w : List (ι × Bool), (w.map (unit fun _ => (1 : Matrix Unit Unit ℂ))).prod = 1 := fun w => by
    refine List.prod_eq_one fun x hx => ?_
    obtain ⟨⟨_, b⟩, _, rfl⟩ := List.mem_map.1 hx
    cases b <;> simp [unit]
  have h1 := (summable_along hU hs).hasSum.mul_right ((blockDiagonal' B)⁻¹ ⊗ₖ (1 : Matrix Unit Unit ℂ))
  have h2 := twisted_inverse h.bouquet hU hs
  change _ = (∑' w, along (fun l => steps s t R V V' B l ⊗ₖ _) w) * _ at h2
  rw [← h2] at h1
  have h3 := Pi.hasSum.1 (Pi.hasSum.1 h1 (⟨v, i⟩, ())) (⟨v, j⟩, ())
  have e1 : ∀ w, (along (fun l => steps s t R V V' B l ⊗ₖ unit (fun _ => (1 : Matrix Unit Unit ℂ)) l) w * (blockDiagonal' B)⁻¹ ⊗ₖ (1 : Matrix Unit Unit ℂ)) (⟨v, i⟩, ()) (⟨v, j⟩, ()) =
      (along (steps s t R V V' B) w * blockDiagonal' fun v => (B v)⁻¹) ⟨v, i⟩ ⟨v, j⟩ := fun w => by
    rw [along_kronecker, ← mul_kronecker_mul, hu, Matrix.one_mul, kroneckerMap_apply, Matrix.one_apply_eq, mul_one, block_inv h.pos]
  simp only [e1] at h3
  have e2 : (twisted (blockDiagonal' S) (join s t R) fun _ => (1 : Matrix Unit Unit ℂ))⁻¹ (⟨v, i⟩, ()) (⟨v, j⟩, ()) =
      (blockDiagonal' S + ∑ i, (join s t R i + (join s t R i)ᴴ))⁻¹ ⟨v, i⟩ ⟨v, j⟩ := by
    have e3 : (twisted (blockDiagonal' S) (join s t R) fun _ => (1 : Matrix Unit Unit ℂ)) = (blockDiagonal' S + ∑ i, (join s t R i + (join s t R i)ᴴ)) ⊗ₖ 1 := by
      simp only [twisted, conjTranspose_one, ← add_kronecker]
      rw [← sum_kron, ← add_kronecker]
    rw [e3, inv_kronecker, inv_one, kroneckerMap_apply, Matrix.one_apply_eq, mul_one]
  rw [e2] at h3
  have h4 := h3.update [] 0
  rw [zero_sub] at h4
  have e5 : (along (steps s t R V V' B) [] * blockDiagonal' fun v => (B v)⁻¹) ⟨v, i⟩ ⟨v, j⟩ = (B v)⁻¹ i j := by simp [along]
  rw [e5] at h4
  rw [sub_eq_neg_add, ← h4.tsum_eq]
  refine tsum_congr fun w => ?_
  simp [Function.update_apply]

/-- **Propagation is exact at a variable that no nonempty reduced walk returns to**, for example on a tree. -/
theorem exact_of_no_walk (h : GraphFixed S s t R V V' B) (hs : Summing (steps s t R V V' B)) (v : I) (h0 : ∀ w, FreeGroup.IsReduced w → Walk s t v w v → w = []) (i j : m v) :
    (blockDiagonal' S + ∑ i, (join s t R i + (join s t R i)ᴴ))⁻¹ ⟨v, i⟩ ⟨v, j⟩ = (B v)⁻¹ i j := by
  rw [← sub_eq_zero, graph_error h hs]
  refine (tsum_congr fun w => ?_).trans tsum_zero
  split_ifs with hw
  · rfl
  · by_contra h1
    rw [Matrix.mul_apply] at h1
    obtain ⟨z, _, hz⟩ := Finset.exists_ne_zero_of_sum_ne_zero h1
    have h2 := left_ne_zero_of_mul hz
    have h3 : z.1 = v := by
      by_contra h4
      obtain ⟨c, k⟩ := z
      exact right_ne_zero_of_mul hz (blockDiagonal'_apply_ne _ _ _ h4)
    by_cases hr : FreeGroup.IsReduced w
    · rw [along, ite_eq_left hr] at h2
      have h5 := walk_of_ne_zero h w _ _ h2
      rw [h3] at h5
      exact hw (h0 w hr h5)
    · rw [along, ite_eq_right hr] at h2; exact h2 rfl

/-- **The limit on a graph**: if the normalised traces of the nonempty reduced words vanish, the covariance of each variable converges to that of propagation. -/
theorem graph_tendsto (h : GraphFixed S s t R V V' B) (hs : Summing (steps s t R V V' B)) {p : ℕ → Type*} [∀ N, Fintype (p N)] [∀ N, DecidableEq (p N)] [∀ N, Nonempty (p N)]
    {U : ∀ N, ι → Matrix (p N) (p N) ℂ} (hU : ∀ N i, U N i ∈ unitaryGroup (p N) ℂ)
    (ht : ∀ w : List (ι × Bool), FreeGroup.IsReduced w → w ≠ [] → Tendsto (fun N => (Fintype.card (p N) : ℂ)⁻¹ * (w.map (unit (U N))).prod.trace) atTop (𝓝 0)) (v : I) (i j : m v) :
    Tendsto (fun N => average (joint S s t R (U N))⁻¹ ⟨v, i⟩ ⟨v, j⟩) atTop (𝓝 ((B v)⁻¹ i j)) := by
  have h1 := tendsto_belief h.bouquet hs hU ht ⟨v, i⟩ ⟨v, j⟩
  rw [block_inv h.pos, blockDiagonal'_apply_eq] at h1
  exact h1

/-- **Belief propagation on a graph is the limit of finite covers.** The permutations depend only on the set of edges. -/
theorem graph_covers (ι : Type u) [Fintype ι] [DecidableEq ι] : ∃ (p : ℕ → Type u) (_ : ∀ N, Fintype (p N)) (_ : ∀ N, DecidableEq (p N)) (σ : ∀ N, ι → Equiv.Perm (p N)),
    ∀ (I : Type) [Fintype I] [DecidableEq I] (m : I → Type) [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] (s t : ι → I) (S : ∀ v, Matrix (m v) (m v) ℂ) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ)
      (V : ∀ i, Matrix (m (t i)) (m (t i)) ℂ) (V' : ∀ i, Matrix (m (s i)) (m (s i)) ℂ) (B : ∀ v, Matrix (m v) (m v) ℂ), GraphFixed S s t R V V' B → Summing (steps s t R V V' B) → ∀ v i j,
      Tendsto (fun N => average (joint S s t R fun i => (σ N i).permMatrix ℂ)⁻¹ ⟨v, i⟩ ⟨v, j⟩) atTop (𝓝 ((B v)⁻¹ i j)) := by
  obtain ⟨p, h1, h2, σ, h⟩ := exists_covers ι
  refine ⟨p, h1, h2, σ, fun I _ _ m _ _ s t S R V V' B hf hs v i j => ?_⟩
  have h3 := h _ _ _ _ _ _ hf.bouquet hs ⟨v, i⟩ ⟨v, j⟩
  rw [block_inv hf.pos, blockDiagonal'_apply_eq] at h3
  exact h3

/-! ### An example -/

/-- The edges of the complete graph with four vertices. -/
def fromV : Fin 6 → Fin 4 := ![0, 0, 0, 1, 1, 2]

/-- The other ends of the edges. -/
def toV : Fin 6 → Fin 4 := ![1, 2, 3, 2, 3, 3]

/-- A number as a matrix. -/
def num (c : ℂ) : Matrix (Fin 1) (Fin 1) ℂ := c • 1

theorem num_inv {c : ℂ} (h : c ≠ 0) : (num c)⁻¹ = num c⁻¹ := VectorLoop.inv_smul_one h

/-- **The complete graph with four scalar variables**, `1` on the diagonal and all couplings `2/9`: the beliefs have the precision `5/6`, and the steps contract. -/
theorem complete_example : GraphFixed (m := fun _ : Fin 4 => Fin 1) (fun _ => num 1) fromV toV (fun _ => num (2 / 9)) (fun _ => num (8 / 9)) (fun _ => num (8 / 9)) (fun _ => num (5 / 6)) ∧
    Contracting (steps (m := fun _ : Fin 4 => Fin 1) fromV toV (fun _ => num (2 / 9)) (fun _ => num (8 / 9)) (fun _ => num (8 / 9)) fun _ => num (5 / 6)) := by
  have hi : (num (8 / 9))⁻¹ = num (9 / 8) := by rw [num_inv (by norm_num)]; norm_num
  have hR : (num (2 / 9))ᴴ = num (2 / 9) := by rw [num, conjTranspose_smul, conjTranspose_one]; simp
  have hm : ∀ a b : ℂ, num a * num b = num (a * b) := fun a b => by simp [num, smul_smul, mul_comm]
  have ha : ∀ a b : ℂ, num a + num b = num (a + b) := fun a b => (add_smul a b _).symm
  have h8 : (num (8 / 9)).PosDef := by simpa [num] using VectorLoop.posDef_smul_one (n := Fin 1) (c := 8 / 9) (by norm_num)
  have h5 : (num (5 / 6)).PosDef := by simpa [num] using VectorLoop.posDef_smul_one (n := Fin 1) (c := 5 / 6) (by norm_num)
  have hf : GraphFixed (m := fun _ : Fin 4 => Fin 1) (fun _ => num 1) fromV toV (fun _ => num (2 / 9)) (fun _ => num (8 / 9)) (fun _ => num (8 / 9)) (fun _ => num (5 / 6)) := by
    refine ⟨?_, fun _ => ?_, fun _ => ?_, fun _ => h5, fun _ => h8, fun _ => h8⟩
    · funext v
      ext a b
      fin_cases a; fin_cases b
      simp only [hi, hR, hm, Pi.sub_apply, Finset.sum_apply, Pi.add_apply, Pi.single_apply, Matrix.sub_apply, Matrix.sum_apply, Matrix.add_apply]
      fin_cases v <;> simp [Fin.sum_univ_succ, fromV, toV, num] <;> norm_num
    · rw [hi, hR, hm, hm, ha]; norm_num
    · rw [hi, hR, hm, hm, ha]; norm_num
  refine ⟨hf, fun _ _ => 1, 1 / 2, fun _ _ => one_pos, by norm_num, by norm_num, fun l x hx => ?_⟩
  set T := steps (m := fun _ : Fin 4 => Fin 1) fromV toV (fun _ => num (2 / 9)) (fun _ => num (8 / 9)) (fun _ => num (8 / 9)) fun _ => num (5 / 6) with hT
  have hx1 : x.1 = start fromV toV (bar l) := by obtain ⟨k, hk⟩ := hx; exact (step_ne hf.pos hf.posV hf.posV' hk).2
  have hn : ∀ l' (y : Σ _ : Fin 4, Fin 1), ‖T l' x y‖ ≤ if start fromV toV l' = x.1 ∧ start fromV toV (bar l') = y.1 then 1 / 4 else 0 := fun l' y => by
    split_ifs with h1
    · obtain ⟨i, b⟩ := l'
      obtain ⟨u, a⟩ := x
      obtain ⟨w, c⟩ := y
      obtain ⟨h2, h3⟩ := h1
      have h4 : -(num (9 / 8) * num (2 / 9)) = num (-1 / 4) := by rw [hm, num, num, ← neg_smul]; norm_num
      have h6 : ‖num (-1 / 4) a c‖ ≤ 1 / 4 := by fin_cases a; fin_cases c; simp [num]
      cases b
      · change toV i = u at h2; change fromV i = w at h3
        subst h2; subst h3
        rw [hT, step_against hf.pos hf.posV, hi, hR, h4, place_apply (m := fun _ : Fin 4 => Fin 1)]; exact h6
      · change fromV i = u at h2; change toV i = w at h3
        subst h2; subst h3
        rw [hT, step_along hf.pos hf.posV', hi, h4, place_apply (m := fun _ : Fin 4 => Fin 1)]; exact h6
    · have : T l' x y = 0 := by by_contra h2; have h3 := step_ne hf.pos hf.posV hf.posV' h2; exact h1 ⟨h3.1.symm, h3.2.symm⟩
      rw [this, norm_zero]
  have hj : ∀ l', ∑ y, ‖T l' x y‖ * 1 ≤ if start fromV toV l' = x.1 then 1 / 4 else 0 := fun l' => by
    simp only [mul_one]
    refine (Finset.sum_le_sum fun y _ => hn l' y).trans ?_
    rw [Fintype.sum_sigma]
    by_cases h1 : start fromV toV l' = x.1 <;> simp [h1]
  have hc : ∀ l : Fin 6 × Bool, (Finset.univ.filter fun l' : Fin 6 × Bool => l' ≠ bar l ∧ start fromV toV l' = start fromV toV (bar l)).card ≤ 2 := by decide
  calc _ ≤ ∑ l' : Fin 6 × Bool, if l' ≠ bar l ∧ start fromV toV l' = start fromV toV (bar l) then (1 / 4 : ℝ) else 0 := Finset.sum_le_sum fun l' _ => by
        by_cases h1 : l' = bar l
        · simp [h1]
        · simpa [h1, hx1] using hj l'
    _ = (Finset.univ.filter fun l' : Fin 6 × Bool => l' ≠ bar l ∧ start fromV toV l' = start fromV toV (bar l)).card * (1 / 4 : ℝ) := by rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul]
    _ ≤ 2 * (1 / 4 : ℝ) := mul_le_mul_of_nonneg_right (by exact_mod_cast hc l) (by norm_num)
    _ = _ := by norm_num

end Lenticulum.GraphWords
