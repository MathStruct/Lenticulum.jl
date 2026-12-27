import Lenticulum.GraphWords
import Lenticulum.VectorLoopFixed
import Mathlib.Analysis.Matrix.Order

/-!
# When Gaussian belief propagation on a graph has a fixed point

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `GraphWords.lean`. Matrices are compared in the Loewner order: `X ≤ Y` if `Y - X` is positive semidefinite.

* `next_mono`: larger messages give larger messages, if the larger ones are positive semidefinite and leave positive beliefs.
* `Upper`: a certificate, messages that one step does not make larger and that leave positive beliefs.
* `messages_converge`: with a certificate, the messages that start at zero increase to a fixed point, the least one.
* `exists_fixed_iff`: there is a fixed point if and only if there is a certificate.
* `upper_of_pairs`: a certificate, if the joint precision is a sum of positive semidefinite terms of the edges and positive definite terms of the variables.
-/

open Matrix Filter Topology
open scoped ComplexOrder MatrixOrder

namespace Lenticulum.GraphExistence

open SeveralLoops LoopWords GraphWords

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I}

/-- The messages of all edges: into the start `s i`, and into the end `t i`. A message is what the edge takes from the precision. -/
abbrev Messages (m : I → Type*) (s t : ι → I) := (∀ i, Matrix (m (s i)) (m (s i)) ℂ) × (∀ i, Matrix (m (t i)) (m (t i)) ℂ)

/-- The sum of all messages into each variable. -/
def load (x : Messages m s t) : ∀ v, Matrix (m v) (m v) ℂ := ∑ i, (Pi.single (s i) (x.1 i) + Pi.single (t i) (x.2 i))

/-- The cavity precision at the start of an edge. -/
def atStart (S : ∀ v, Matrix (m v) (m v) ℂ) (x : Messages m s t) (i : ι) : Matrix (m (s i)) (m (s i)) ℂ := S (s i) - load x (s i) + x.1 i

/-- The cavity precision at the end of an edge. -/
def atEnd (S : ∀ v, Matrix (m v) (m v) ℂ) (x : Messages m s t) (i : ι) : Matrix (m (t i)) (m (t i)) ℂ := S (t i) - load x (t i) + x.2 i

/-- One step of belief propagation, for all messages at once. -/
noncomputable def next (S : ∀ v, Matrix (m v) (m v) ℂ) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (x : Messages m s t) : Messages m s t :=
  (fun i => R i * (atEnd S x i)⁻¹ * (R i)ᴴ, fun i => (R i)ᴴ * (atStart S x i)⁻¹ * R i)

/-- **A certificate**: messages that leave positive beliefs, and that one step does not make larger. -/
structure Upper (S : ∀ v, Matrix (m v) (m v) ℂ) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (y : Messages m s t) : Prop where
  nonneg : 0 ≤ y
  pos : ∀ v, (S v - load y v).PosDef
  next_le : next S R y ≤ y

variable {S : ∀ v, Matrix (m v) (m v) ℂ} {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {x y : Messages m s t}

omit [∀ v, DecidableEq (m v)] [∀ v, Fintype (m v)] [Fintype I] [DecidableEq ι] in
theorem load_sub (x y : Messages m s t) : load (y - x) = load y - load x := by
  simp only [load, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Prod.fst_sub, Prod.snd_sub, Pi.sub_apply, Pi.sub_apply, Pi.single_sub, Pi.single_sub]; abel

omit [∀ v, DecidableEq (m v)] [∀ v, Fintype (m v)] [Fintype I] [Fintype ι] [DecidableEq ι] in
theorem single_nonneg {v : I} {M : Matrix (m v) (m v) ℂ} (h : 0 ≤ M) (u : I) : 0 ≤ (Pi.single v M : ∀ v, Matrix (m v) (m v) ℂ) u := by
  by_cases hu : u = v
  · subst hu; rwa [Pi.single_eq_same]
  · rw [Pi.single_eq_of_ne hu]

/-- The messages of one edge into a variable. -/
def part (x : Messages m s t) (i : ι) (v : I) : Matrix (m v) (m v) ℂ := (Pi.single (s i) (x.1 i) : ∀ v, Matrix (m v) (m v) ℂ) v + (Pi.single (t i) (x.2 i) : ∀ v, Matrix (m v) (m v) ℂ) v

omit [∀ v, DecidableEq (m v)] [∀ v, Fintype (m v)] [Fintype I] [DecidableEq ι] in
theorem load_eq (x : Messages m s t) (v : I) : load x v = ∑ i, part x i v := by rw [load, Finset.sum_apply]; rfl

omit [∀ v, DecidableEq (m v)] [∀ v, Fintype (m v)] [Fintype I] [Fintype ι] [DecidableEq ι] in
theorem part_nonneg (h : 0 ≤ x) (i : ι) (v : I) : 0 ≤ part x i v := by
  have h1 : 0 ≤ x.1 i := h.1 i
  have h2 : 0 ≤ x.2 i := h.2 i
  exact add_nonneg (single_nonneg h1 v) (single_nonneg h2 v)

omit [∀ v, DecidableEq (m v)] [∀ v, Fintype (m v)] [Fintype I] [DecidableEq ι] in
theorem load_nonneg (h : 0 ≤ x) (v : I) : 0 ≤ load x v := by
  rw [load_eq]; exact Finset.sum_nonneg fun i _ => part_nonneg h i v

omit [∀ v, DecidableEq (m v)] [∀ v, Fintype (m v)] [Fintype I] [DecidableEq ι] in
theorem part_le (h : 0 ≤ x) (i : ι) (v : I) : part x i v ≤ load x v := by
  rw [load_eq]; exact Finset.single_le_sum (f := fun j => part x j v) (fun j _ => part_nonneg h j v) (Finset.mem_univ i)

omit [∀ v, DecidableEq (m v)] [∀ v, Fintype (m v)] [Fintype I] [DecidableEq ι] in
theorem le_load (h : 0 ≤ x) (i : ι) : x.1 i ≤ load x (s i) ∧ x.2 i ≤ load x (t i) := by
  have h1 : 0 ≤ x.1 i := h.1 i
  have h2 : 0 ≤ x.2 i := h.2 i
  constructor
  · refine le_trans ?_ (part_le h i (s i))
    rw [part, Pi.single_eq_same]
    exact le_add_of_nonneg_right (single_nonneg h2 (s i))
  · refine le_trans ?_ (part_le h i (t i))
    rw [part, Pi.single_eq_same (t i)]
    exact le_add_of_nonneg_left (single_nonneg h1 (t i))

omit [∀ v, DecidableEq (m v)] [Fintype I] [DecidableEq ι] in
/-- Larger messages leave less precision. -/
theorem cavity_anti (h : x ≤ y) (i : ι) : atStart S y i ≤ atStart S x i ∧ atEnd S y i ≤ atEnd S x i := by
  have h1 := le_load (sub_nonneg.2 h) i
  rw [load_sub] at h1
  constructor
  · rw [← sub_nonneg]
    have e : atStart S x i - atStart S y i = (load y - load x) (s i) - (y - x).1 i := by simp only [atStart, Pi.sub_apply, Prod.fst_sub]; abel
    rw [e]; exact sub_nonneg.2 h1.1
  · rw [← sub_nonneg]
    have e : atEnd S x i - atEnd S y i = (load y - load x) (t i) - (y - x).2 i := by simp only [atEnd, Pi.sub_apply, Prod.snd_sub]; abel
    rw [e]; exact sub_nonneg.2 h1.2

theorem posDef_of_le {n : Type*} [Fintype n] {X Y : Matrix n n ℂ} (hX : X.PosDef) (h : X ≤ Y) : Y.PosDef := by
  have := hX.add_posSemidef (le_iff.1 h); rwa [add_sub_cancel] at this

theorem conj_inv_le {n k : Type*} [Fintype n] [DecidableEq n] [Fintype k] {X Y : Matrix n n ℂ} (hX : X.PosDef) (h : X ≤ Y) (A : Matrix k n ℂ) : A * Y⁻¹ * Aᴴ ≤ A * X⁻¹ * Aᴴ := by
  have h1 := (VectorLoop.inv_antitone hX (posDef_of_le hX h) (le_iff.1 h)).mul_mul_conjTranspose_same A
  rwa [Matrix.mul_sub, Matrix.sub_mul, ← le_iff] at h1

theorem conj_inv_nonneg {n k : Type*} [Fintype n] [DecidableEq n] [Fintype k] {X : Matrix n n ℂ} (hX : X.PosDef) (A : Matrix k n ℂ) : 0 ≤ A * X⁻¹ * Aᴴ :=
  nonneg_iff_posSemidef.2 (hX.inv.posSemidef.mul_mul_conjTranspose_same A)

omit [Fintype I] [DecidableEq ι] [∀ v, DecidableEq (m v)] in
theorem cavity_pos (h : 0 ≤ y) (hp : ∀ v, (S v - load y v).PosDef) (i : ι) : (atStart S y i).PosDef ∧ (atEnd S y i).PosDef :=
  ⟨posDef_of_le (hp _) (le_add_of_nonneg_right (h.1 i)), posDef_of_le (hp _) (le_add_of_nonneg_right (h.2 i))⟩

omit [Fintype I] [DecidableEq ι] in
theorem next_nonneg (h : 0 ≤ y) (hp : ∀ v, (S v - load y v).PosDef) : 0 ≤ next S R y := by
  refine ⟨fun i => conj_inv_nonneg (cavity_pos h hp i).2 _, fun i => ?_⟩
  have := conj_inv_nonneg (cavity_pos h hp i).1 (R i)ᴴ
  rwa [conjTranspose_conjTranspose] at this

omit [Fintype I] [DecidableEq ι] in
/-- **Larger messages give larger messages**, if the larger ones `y` are positive semidefinite and leave positive beliefs. Without `0 ≤ y` a cavity precision can fail to be positive although the beliefs are, and then it is false. -/
theorem next_mono (h0 : 0 ≤ y) (hp : ∀ v, (S v - load y v).PosDef) (h : x ≤ y) : next S R x ≤ next S R y := by
  refine ⟨fun i => conj_inv_le (cavity_pos h0 hp i).2 (cavity_anti h i).2 _, fun i => ?_⟩
  have := conj_inv_le (cavity_pos h0 hp i).1 (cavity_anti (S := S) h i).1 (R i)ᴴ
  rwa [conjTranspose_conjTranspose] at this

omit [Fintype I] [DecidableEq ι] [∀ v, DecidableEq (m v)] in
theorem belief_pos (hp : ∀ v, (S v - load y v).PosDef) (h : x ≤ y) (v : I) : (S v - load x v).PosDef := by
  refine posDef_of_le (hp v) (sub_le_sub_left ?_ _)
  have := load_nonneg (sub_nonneg.2 h) v
  rw [load_sub] at this
  exact sub_nonneg.1 this

omit [Fintype I] [DecidableEq ι] in
/-- The messages that start at zero increase, and stay below every certificate. -/
theorem iterate_bounds (h : Upper S R y) : ∀ k, 0 ≤ (next S R)^[k] 0 ∧ (next S R)^[k] 0 ≤ (next S R)^[k + 1] 0 ∧ (next S R)^[k] 0 ≤ y
  | 0 => ⟨le_rfl, by simpa using next_nonneg le_rfl (belief_pos h.pos h.nonneg), h.nonneg⟩
  | k + 1 => by
    obtain ⟨h1, h2, h3⟩ := iterate_bounds h k
    rw [Function.iterate_succ_apply' (next S R) (k + 1), Function.iterate_succ_apply' (next S R) k] at *
    have h4 : next S R ((next S R)^[k] 0) ≤ y := (next_mono h.nonneg h.pos h3).trans h.next_le
    exact ⟨h1.trans h2, next_mono (h1.trans h2) (belief_pos h.pos h4) h2, h4⟩

/-- An increasing sequence of matrices with a bound converges. -/
theorem exists_limit {n : Type*} [Fintype n] [DecidableEq n] {M : ℕ → Matrix n n ℂ} {N : Matrix n n ℂ} (h0 : ∀ k, 0 ≤ M k) (h1 : ∀ k, M k ≤ M (k + 1)) (h2 : ∀ k, M k ≤ N) : ∃ K, Tendsto M atTop (𝓝 K) := by
  have key : ∀ {X Y : Matrix n n ℂ}, X ≤ Y → ∀ x, (VectorLoop.form X x x).re ≤ (VectorLoop.form Y x x).re := fun {X Y} h x => by
    have h3 := (le_iff.1 h).re_dotProduct_nonneg x
    change 0 ≤ (VectorLoop.form (Y - X) x x).re at h3
    rw [VectorLoop.form_sub, Complex.sub_re] at h3; linarith
  refine VectorLoop.tendsto_of_forms (fun k => (nonneg_iff_posSemidef.1 (h0 k)).1) fun x => ⟨_, tendsto_atTop_ciSup (monotone_nat_of_le_succ fun k => key (h1 k) x) ?_⟩
  exact ⟨_, by rintro _ ⟨k, rfl⟩; exact key (h2 k) x⟩

omit [Fintype I] [DecidableEq ι] [∀ v, DecidableEq (m v)] [∀ v, Fintype (m v)] in
theorem continuous_load (v : I) : Continuous fun x : Messages m s t => load x v := by
  simp only [load, Finset.sum_apply, Pi.add_apply]
  refine continuous_finsetSum _ fun i _ => Continuous.add ?_ ?_
  · by_cases h : v = s i
    · subst h; simp only [Pi.single_eq_same]; fun_prop
    · simp only [Pi.single_eq_of_ne h]; fun_prop
  · by_cases h : v = t i
    · subst h; simp only [Pi.single_eq_same]; fun_prop
    · simp only [Pi.single_eq_of_ne h]; fun_prop

theorem continuous_conj {n k : Type*} [Fintype n] (A : Matrix k n ℂ) (B : Matrix n k ℂ) : Continuous fun X : Matrix n n ℂ => A * X * B :=
  (continuous_const.matrix_mul continuous_id).matrix_mul continuous_const

theorem inv_continuousAt {n : Type*} [Fintype n] [DecidableEq n] {X : Matrix n n ℂ} (hX : X.PosDef) : ContinuousAt (fun Y : Matrix n n ℂ => Y⁻¹) X := by
  refine continuousAt_matrix_inv X ?_
  rw [Ring.inverse_eq_inv']
  exact continuousAt_inv₀ (VectorLoop.det_unit hX).ne_zero

omit [Fintype I] [DecidableEq ι] in
theorem continuousAt_next (h0 : 0 ≤ x) (hp : ∀ v, (S v - load x v).PosDef) : ContinuousAt (next S R) x := by
  have hs : ∀ i, Continuous fun x : Messages m s t => atStart S x i := fun i => by
    unfold atStart; exact (continuous_const.sub (continuous_load (s i))).add (by fun_prop)
  have ht : ∀ i, Continuous fun x : Messages m s t => atEnd S x i := fun i => by
    unfold atEnd; exact (continuous_const.sub (continuous_load (t i))).add (by fun_prop)
  refine ContinuousAt.prodMk (continuousAt_pi.2 fun i => ?_) (continuousAt_pi.2 fun i => ?_)
  · have h1 : Tendsto (fun x : Messages m s t => (atEnd S x i)⁻¹) (𝓝 x) (𝓝 (atEnd S x i)⁻¹) := (inv_continuousAt (cavity_pos h0 hp i).2).tendsto.comp ((ht i).tendsto x)
    exact ((continuous_conj (R i) (R i)ᴴ).tendsto _).comp h1
  · have h1 : Tendsto (fun x : Messages m s t => (atStart S x i)⁻¹) (𝓝 x) (𝓝 (atStart S x i)⁻¹) := (inv_continuousAt (cavity_pos h0 hp i).1).tendsto.comp ((hs i).tendsto x)
    exact ((continuous_conj (R i)ᴴ (R i)).tendsto _).comp h1

omit [Fintype I] [DecidableEq ι] in
/-- **With a certificate, belief propagation converges**: the messages that start at zero increase to a fixed point with positive beliefs, and it lies below every certificate. -/
theorem messages_converge (h : Upper S R y) :
    ∃ x, Tendsto (fun k => (next S R)^[k] 0) atTop (𝓝 x) ∧ next S R x = x ∧ 0 ≤ x ∧ (∀ v, (S v - load x v).PosDef) ∧ ∀ z, Upper S R z → x ≤ z := by
  have hb := iterate_bounds h
  have h1 : ∀ i, ∃ K, Tendsto (fun k => ((next S R)^[k] 0).1 i) atTop (𝓝 K) := fun i => exists_limit (fun k => (hb k).1.1 i) (fun k => (hb k).2.1.1 i) fun k => (hb k).2.2.1 i
  have h2 : ∀ i, ∃ K, Tendsto (fun k => ((next S R)^[k] 0).2 i) atTop (𝓝 K) := fun i => exists_limit (fun k => (hb k).1.2 i) (fun k => (hb k).2.1.2 i) fun k => (hb k).2.2.2 i
  choose a ha using h1
  choose b hb' using h2
  have hl : Tendsto (fun k => (next S R)^[k] 0) atTop (𝓝 (a, b)) := (tendsto_pi_nhds.2 ha).prodMk_nhds (tendsto_pi_nhds.2 hb')
  have hle : ∀ z, Upper S R z → (a, b) ≤ z := fun z hz =>
    ⟨fun i => le_of_tendsto' (ha i) fun k => (iterate_bounds hz k).2.2.1 i, fun i => le_of_tendsto' (hb' i) fun k => (iterate_bounds hz k).2.2.2 i⟩
  have h0 : (0 : Messages m s t) ≤ (a, b) := ⟨fun i => ge_of_tendsto' (ha i) fun k => (hb k).1.1 i, fun i => ge_of_tendsto' (hb' i) fun k => (hb k).1.2 i⟩
  have hp := belief_pos h.pos (hle y h)
  refine ⟨(a, b), hl, ?_, h0, hp, hle⟩
  have h3 := (continuousAt_next (R := R) h0 hp).tendsto.comp hl
  have h4 := hl.comp (tendsto_add_atTop_nat 1)
  refine tendsto_nhds_unique h3 (h4.congr fun k => ?_)
  exact Function.iterate_succ_apply' (next S R) k 0

omit [Fintype I] [DecidableEq ι] in
/-- A fixed point of the messages is a fixed point of belief propagation on the graph. -/
theorem fixed_of_messages (hx : next S R x = x) (h0 : 0 ≤ x) (hp : ∀ v, (S v - load x v).PosDef) : GraphFixed S s t R (atEnd S x) (atStart S x) (S - load x) := by
  have h1 : ∀ i, R i * (atEnd S x i)⁻¹ * (R i)ᴴ = x.1 i := fun i => congrFun (congrArg Prod.fst hx) i
  have h2 : ∀ i, (R i)ᴴ * (atStart S x i)⁻¹ * R i = x.2 i := fun i => congrFun (congrArg Prod.snd hx) i
  refine ⟨?_, fun i => ?_, fun i => ?_, hp, fun i => (cavity_pos h0 hp i).2, fun i => (cavity_pos h0 hp i).1⟩
  · simp only [h1, h2, load]
  · rw [h2]; rfl
  · rw [h1]; rfl

omit [Fintype I] [DecidableEq ι] in
/-- **There is a fixed point with positive precisions if and only if there is a certificate.** -/
theorem exists_fixed_iff : (∃ V V' B, GraphFixed S s t R V V' B) ↔ ∃ y : Messages m s t, Upper S R y := by
  constructor
  · rintro ⟨V, V', B, h⟩
    obtain ⟨y, hy⟩ : ∃ y : Messages m s t, y = (fun i => R i * (V i)⁻¹ * (R i)ᴴ, fun i => (R i)ᴴ * (V' i)⁻¹ * R i) := ⟨_, rfl⟩
    have hB : B = S - load y := by rw [hy]; exact h.belief
    have h1 : ∀ i, atEnd S y i = V i := fun i => by rw [h.cavity i, hB, hy]; rfl
    have h2 : ∀ i, atStart S y i = V' i := fun i => by rw [h.cavity' i, hB, hy]; rfl
    refine ⟨y, ⟨?_, fun v => ?_, le_of_eq ?_⟩⟩
    · rw [hy]
      refine ⟨fun i => conj_inv_nonneg (h.posV i) _, fun i => ?_⟩
      have := conj_inv_nonneg (h.posV' i) (R i)ᴴ
      rwa [conjTranspose_conjTranspose] at this
    · have := h.pos v; rw [hB] at this; exact this
    · simp only [next, h1, h2]; exact hy.symm
  · rintro ⟨y, h⟩
    obtain ⟨x, _, h1, h2, h3, _⟩ := messages_converge h
    exact ⟨_, _, _, fixed_of_messages h1 h2 h3⟩

omit [Fintype I] [DecidableEq ι] in
/-- **A certificate from a sum of edge terms.** Each edge has a positive semidefinite matrix with the coupling in its corner, and what is left on the diagonal is positive definite.
The matrix has one block for each end, also for an edge from a variable to itself. -/
theorem upper_of_pairs (h1 : ∀ i, (y.1 i).PosDef) (h2 : ∀ i, (y.2 i).PosDef) (h : ∀ i, (fromBlocks (y.1 i) (R i) (R i)ᴴ (y.2 i)).PosSemidef) (hp : ∀ v, (S v - load y v).PosDef) : Upper S R y := by
  refine ⟨⟨fun i => nonneg_iff_posSemidef.2 (h1 i).posSemidef, fun i => nonneg_iff_posSemidef.2 (h2 i).posSemidef⟩, hp, fun i => ?_, fun i => ?_⟩
  · refine (conj_inv_le (h2 i) (le_add_of_nonneg_left (nonneg_iff_posSemidef.2 (hp _).posSemidef)) (R i)).trans ?_
    have := (h2 i).isUnit.invertible
    exact ((h2 i).fromBlocks₂₂ (y.1 i) (R i)).1 (h i)
  · have h3 := conj_inv_le (h1 i) (le_add_of_nonneg_left (nonneg_iff_posSemidef.2 (hp (s i)).posSemidef)) (R i)ᴴ
    rw [conjTranspose_conjTranspose] at h3
    refine h3.trans ?_
    have := (h1 i).isUnit.invertible
    exact ((h1 i).fromBlocks₁₁ (R i) (y.2 i)).1 (h i)

end Lenticulum.GraphExistence
