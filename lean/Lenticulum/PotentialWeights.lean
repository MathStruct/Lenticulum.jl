import Mathlib.Analysis.Calculus.FDeriv.Symmetric
import Mathlib.Analysis.Calculus.Gradient.Basic
import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.InnerProductSpace.Symmetric
import Mathlib.Analysis.Matrix.Hermitian
import Mathlib.Analysis.Matrix.Spectrum
import Mathlib.Combinatorics.SimpleGraph.Connectivity.Connected
import Mathlib.Tactic

/-!
# Weights that make a game a potential game

`vault/Research Questions/RQ-013 Potential Games Under Wiring.md`. Player `i` has the weight `w i > 0`, and the ratio `ρ i j = w i / w j` is prescribed on the edges
of the interaction graph.

* `exists_weights_iff`: such weights exist exactly if the product of the ratios along every closed walk is `1`. The graph need not be finite or connected.
* `weights_unique`: on a connected graph they are unique up to a common factor.
* `exists_block_weights_iff`: for matrix-valued mixed blocks each block has to be a positive multiple of the transposed opposite one, and then the same test holds.
* `exists_potential_iff`: a linear field is a gradient exactly if it is symmetric. `game_potential_iff`: the test for quadratic games with scalar players.
* `triangle`: ratios `2, 3, 1/6` pass and `2, 3, 1/5` fail.
-/

open Matrix

namespace Lenticulum.PotentialWeights

variable {V : Type*} {G : SimpleGraph V}

/-- The product of the ratios along a walk. -/
def walkProd (ρ : V → V → ℝ) : ∀ {a b : V}, G.Walk a b → ℝ
  | _, _, .nil => 1
  | a, _, .cons (v := v) _ p => ρ a v * walkProd ρ p

theorem walkProd_append (ρ : V → V → ℝ) {a b c : V} (p : G.Walk a b) (q : G.Walk b c) : walkProd ρ (p.append q) = walkProd ρ p * walkProd ρ q := by
  induction p with
  | nil => simp [walkProd]
  | cons h p ih => simp only [SimpleGraph.Walk.cons_append, walkProd, ih, mul_assoc]

theorem walkProd_pos {ρ : V → V → ℝ} (h0 : ∀ a b, G.Adj a b → 0 < ρ a b) {a b : V} (p : G.Walk a b) : 0 < walkProd ρ p := by
  induction p with
  | nil => exact one_pos
  | cons h p ih => exact mul_pos (h0 _ _ h) ih

/-- Along weights the product telescopes. -/
theorem walkProd_of_weights {ρ : V → V → ℝ} {w : V → ℝ} (h : ∀ a b, G.Adj a b → w a = ρ a b * w b) {a b : V} (p : G.Walk a b) :
    walkProd ρ p * w b = w a := by
  induction p with
  | nil => simp [walkProd]
  | cons hab p ih => rw [walkProd, mul_assoc, ih, ← h _ _ hab]

/-- **The cycle test.** The positive ratios `ρ a b` come from weights exactly if every closed walk has the product `1`. The walk
along an edge and back is one of them. -/
theorem exists_weights_iff {ρ : V → V → ℝ} (h0 : ∀ a b, G.Adj a b → 0 < ρ a b) :
    (∃ w : V → ℝ, (∀ a, 0 < w a) ∧ ∀ a b, G.Adj a b → w a = ρ a b * w b) ↔ ∀ (a : V) (p : G.Walk a a), walkProd ρ p = 1 := by
  constructor
  · rintro ⟨w, hw, h⟩ a p
    have h1 := walkProd_of_weights h p
    exact mul_right_cancel₀ (hw a).ne' (h1.trans (one_mul _).symm)
  · intro h
    let r : V → V := fun a => (G.connectedComponentMk a).out
    have hr : ∀ a, G.Reachable a (r a) := fun a => (SimpleGraph.ConnectedComponent.exact (Quot.out_eq (G.connectedComponentMk a))).symm
    choose W _ using fun a => (hr a).exists_isPath
    refine ⟨fun a => walkProd ρ (W a), fun a => walkProd_pos h0 _, fun a b hab => ?_⟩
    have hrr : r a = r b := congrArg Quot.out (SimpleGraph.ConnectedComponent.sound hab.reachable)
    have key : ∀ {c d : V} (e : c = d) (p : G.Walk a c) (q : G.Walk b d), walkProd ρ p = ρ a b * walkProd ρ q := by
      rintro c _ rfl p q
      obtain ⟨s⟩ := p.reachable.symm
      have h1 := h a (p.append s)
      have h2 := h a ((SimpleGraph.Walk.cons hab q).append s)
      rw [walkProd_append] at h1 h2
      exact mul_right_cancel₀ (walkProd_pos h0 s).ne' (h1.trans h2.symm)
    exact key hrr _ _

/-- On a connected graph the weights are unique up to a factor. -/
theorem weights_unique (hG : G.Connected) {ρ : V → V → ℝ} {w w' : V → ℝ} (hw : ∀ a, 0 < w a) (hw' : ∀ a, 0 < w' a) (h : ∀ a b, G.Adj a b → w a = ρ a b * w b)
    (h' : ∀ a b, G.Adj a b → w' a = ρ a b * w' b) : ∃ c, 0 < c ∧ ∀ a, w' a = c * w a := by
  obtain ⟨o⟩ := hG.nonempty
  refine ⟨w' o / w o, div_pos (hw' o) (hw o), fun a => ?_⟩
  obtain ⟨p⟩ := hG.preconnected a o
  rw [← walkProd_of_weights h p, ← walkProd_of_weights h' p]
  have := (hw o).ne'
  field_simp

/-! ### Mixed blocks -/

/-- **The test for matrix-valued blocks.** `A i j` is the derivative of the gradient of player `i` in the variable of `j`, and two players interact if their blocks are
not both zero. Weights with `A i j / w i = (A j i)ᵀ / w j` exist exactly if on every edge `A i j = ρ i j (A j i)ᵀ` with a number `ρ i j > 0`, and these numbers pass the cycle test. -/
theorem exists_block_weights_iff {d : V → Type*} (A : ∀ i j, Matrix (d i) (d j) ℝ) :
    (∃ w : V → ℝ, (∀ i, 0 < w i) ∧ ∀ i j, i ≠ j → (w i)⁻¹ • A i j = (w j)⁻¹ • (A j i)ᵀ) ↔
      ∃ ρ : V → V → ℝ, (∀ i j, i ≠ j → 0 < ρ i j ∧ A i j = ρ i j • (A j i)ᵀ) ∧
        ∀ (i : V) (p : (SimpleGraph.fromRel fun i j => A i j ≠ 0).Walk i i), walkProd ρ p = 1 := by
  constructor
  · rintro ⟨w, hw, h⟩
    refine ⟨fun i j => w i / w j, fun i j hij => ⟨div_pos (hw i) (hw j), ?_⟩, ?_⟩
    · change A i j = (w i / w j) • (A j i)ᵀ
      rw [div_eq_mul_inv, mul_smul, ← h i j hij, smul_smul, mul_inv_cancel₀ (hw i).ne', one_smul]
    · intro i p
      have h1 := walkProd_of_weights (ρ := fun i j => w i / w j) (fun a b _ => (div_mul_cancel₀ _ (hw b).ne').symm) p
      exact mul_right_cancel₀ (hw i).ne' (h1.trans (one_mul _).symm)
  · rintro ⟨ρ, hρ, h⟩
    obtain ⟨w, hw, h1⟩ := (exists_weights_iff fun a b hab => (hρ a b hab.ne).1).2 h
    refine ⟨w, hw, fun i j hij => ?_⟩
    by_cases hA : A i j = 0
    · have h2 : (A j i)ᵀ = 0 := by
        have h3 := (hρ i j hij).2
        rw [hA] at h3
        exact (smul_eq_zero.1 h3.symm).resolve_left (hρ i j hij).1.ne'
      rw [hA, h2, smul_zero, smul_zero]
    · have h2 := h1 i j ((SimpleGraph.fromRel_adj _ _ _).2 ⟨hij, Or.inl hA⟩)
      rw [(hρ i j hij).2, smul_smul, h2, mul_inv, mul_assoc, mul_comm (w j)⁻¹, ← mul_assoc, inv_mul_cancel₀ (hρ i j hij).1.ne', one_mul]

/-! ### The potential -/

/-- **A linear field is a gradient exactly if it is symmetric.** -/
theorem exists_potential_iff {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E] (L : E →L[ℝ] E) :
    (∃ U : E → ℝ, ∀ x, HasGradientAt U (L x) x) ↔ ∀ x y, inner ℝ (L x) y = inner ℝ x (L y) := by
  constructor
  · rintro ⟨U, hU⟩ x y
    let D : E →L[ℝ] StrongDual ℝ E := LinearMap.mkContinuous
      { toFun := fun z => InnerProductSpace.toDual ℝ E (L z), map_add' := fun a b => by simp, map_smul' := fun c a => by simp } ‖L‖
      fun z => by simpa using L.le_opNorm z
    have h1 : HasFDerivAt (fun z => InnerProductSpace.toDual ℝ E (L z)) D 0 := D.hasFDerivAt
    have h2 := second_derivative_symmetric (fun z => (hU z).hasFDerivAt) h1 x y
    have h3 : inner ℝ (L x) y = inner ℝ (L y) x := h2
    rw [h3, real_inner_comm]
  · intro h
    refine ⟨fun x => 1 / 2 * inner ℝ (L x) x, fun x => ?_⟩
    rw [hasGradientAt_iff_hasFDerivAt]
    refine (((L.hasFDerivAt (x := x)).inner ℝ (hasFDerivAt_id x)).const_mul (1 / 2)).congr_fderiv ?_
    ext y
    simp [h y x, real_inner_comm]
    ring

/-- **Quadratic games with scalar players.** The gradient of player `i` in its own variable is `∑ j, A i j x j`. Weights and a potential `U` with `∂ᵢ U` equal to it divided
by `w i` exist exactly if the weights solve the ratios. -/
theorem game_potential_iff {n : Type*} [Fintype n] [DecidableEq n] (A : Matrix n n ℝ) (w : n → ℝ) (hw : ∀ i, 0 < w i) :
    (∃ U : EuclideanSpace ℝ n → ℝ, ∀ x, HasGradientAt U (WithLp.toLp 2 fun i => (A *ᵥ x.ofLp) i / w i) x) ↔ ∀ i j, A i j * w j = A j i * w i := by
  set M : Matrix n n ℝ := .of fun i j => A i j / w i with hM
  set L : EuclideanSpace ℝ n →L[ℝ] EuclideanSpace ℝ n := LinearMap.toContinuousLinearMap (Matrix.toEuclideanLin M) with hL
  have hLx : ∀ x : EuclideanSpace ℝ n, L x = WithLp.toLp 2 fun i => (A *ᵥ x.ofLp) i / w i := fun x => by
    ext i
    simp [hL, hM, Matrix.toLpLin_apply, mulVec, dotProduct, Finset.sum_div, div_mul_eq_mul_div]
  simp only [← hLx]
  rw [exists_potential_iff]
  have hsym : (∀ x y, inner ℝ (L x) y = inner ℝ x (L y)) ↔ M.IsHermitian := by
    rw [← Matrix.isSymmetric_toEuclideanLin_iff]; rfl
  rw [hsym]
  constructor
  · intro h i j
    have h1 := h.apply i j
    simp only [hM, of_apply, star_trivial] at h1
    rw [div_eq_div_iff (hw j).ne' (hw i).ne'] at h1
    exact h1.symm
  · intro h
    ext i j
    simp only [hM, conjTranspose_apply, of_apply, star_trivial]
    rw [div_eq_div_iff (hw j).ne' (hw i).ne']
    exact (h i j).symm

/-- Every edge alone is admissible, and the cycle decides. -/
theorem triangle : (∃ w : Fin 3 → ℝ, (∀ i, 0 < w i) ∧ w 0 = 2 * w 1 ∧ w 1 = 3 * w 2 ∧ w 2 = 1 / 6 * w 0) ∧
    ¬∃ w : Fin 3 → ℝ, (∀ i, 0 < w i) ∧ w 0 = 2 * w 1 ∧ w 1 = 3 * w 2 ∧ w 2 = 1 / 5 * w 0 := by
  constructor
  · refine ⟨![6, 3, 1], fun i => by fin_cases i <;> simp, ?_, ?_, ?_⟩ <;> norm_num [Matrix.cons_val_two]
  · rintro ⟨w, hw, h1, h2, h3⟩
    have := hw 0
    linarith

end Lenticulum.PotentialWeights
