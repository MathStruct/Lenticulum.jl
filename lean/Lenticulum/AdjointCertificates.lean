import Mathlib.Analysis.Normed.Operator.Mul
import Mathlib.Analysis.Normed.Group.Bounded
import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.Tactic

/-!
# Certificates for a gradient after a graph edit

`vault/Research Questions/RQ-011 Local Gradients After Graph Edits.md` and `vault/Design/Backward Signatures.md` §3.3. The converged messages solve `m = T (m, θ)`,
`J` is the derivative of `T` in `m`, and the adjoint solves `l = g + J' l` with the transpose `J'`.

* `adjoint_error`, `gradient_error`: a bound for a guessed adjoint from its residual, if `J'` contracts.
* `block_certificate`: a bound from blocks, for every `v ≥ 0` with `v ≥ b + K v`. It needs no assumption on the spectrum of `K`.
* `block_error`: the blocks of the adjoint equation satisfy its assumption. `doubler`: the bound can be attained.
* `sweep_error`, `sweep_exact`: `n` backward sweeps leave the error `J' ^ n (l - l₀)`, so they are exact if every path of messages is shorter than `n`.
* `unrolled_eq`: differentiating `n` forward sweeps at the fixed point gives the same number as `n` backward sweeps from zero.
-/

open Finset Matrix

namespace Lenticulum.Adjoint

section Norm

variable {E P : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup P] [NormedSpace ℝ P]

/-- The residual of a guess `x` for the adjoint equation `l = g + J' l`. -/
def residual (J' : E →L[ℝ] E) (g x : E) : E := g - (x - J' x)

/-- **The error of the adjoint** is at most its residual over `1 - q`. -/
theorem adjoint_error {J' : E →L[ℝ] E} {q : ℝ} (hJ : ‖J'‖ ≤ q) (hq : q < 1) {g l : E} (hl : l = g + J' l) (x : E) : ‖l - x‖ ≤ ‖residual J' g x‖ / (1 - q) := by
  have h1 : l - x = residual J' g x + J' (l - x) := by
    rw [residual, map_sub]
    nth_rw 1 [hl]
    abel
  have h2 : ‖l - x‖ ≤ ‖residual J' g x‖ + q * ‖l - x‖ := by
    calc ‖l - x‖ = ‖residual J' g x + J' (l - x)‖ := by rw [← h1]
      _ ≤ ‖residual J' g x‖ + ‖J' (l - x)‖ := norm_add_le _ _
      _ ≤ _ := by gcongr; exact (J'.le_opNorm _).trans (mul_le_mul_of_nonneg_right hJ (norm_nonneg _))
  rw [le_div_iff₀ (by linarith)]
  linarith

/-- **The error of the gradient**, also if the cut changes `B'` to `C'`. -/
theorem gradient_error {J' : E →L[ℝ] E} {q : ℝ} (hJ : ‖J'‖ ≤ q) (hq : q < 1) {g l : E} (hl : l = g + J' l) (B' C' : E →L[ℝ] P) (x : E) :
    ‖B' l - C' x‖ ≤ ‖B'‖ * ‖residual J' g x‖ / (1 - q) + ‖(B' - C') x‖ := by
  have h : B' l - C' x = B' (l - x) + (B' - C') x := by rw [map_sub, _root_.sub_apply]; abel
  rw [h, mul_div_assoc]
  exact (norm_add_le _ _).trans (add_le_add ((B'.le_opNorm _).trans (mul_le_mul_of_nonneg_left (adjoint_error hJ hq hl x) (norm_nonneg _))) le_rfl)

theorem pow_succ_apply' (J' : E →L[ℝ] E) (n : ℕ) (x : E) : (J' ^ (n + 1)) x = J' ((J' ^ n) x) := by rw [pow_succ']; rfl

theorem pow_succ_apply (J' : E →L[ℝ] E) (n : ℕ) (x : E) : (J' ^ (n + 1)) x = (J' ^ n) (J' x) := by rw [pow_succ]; rfl

/-- One backward sweep. -/
def sweep (J' : E →L[ℝ] E) (g x : E) : E := g + J' x

/-- **What `n` backward sweeps leave.** -/
theorem sweep_error {J' : E →L[ℝ] E} {g l : E} (hl : l = g + J' l) (n : ℕ) (x : E) : l - (sweep J' g)^[n] x = (J' ^ n) (l - x) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Function.iterate_succ_apply', sweep, pow_succ_apply', ← ih, map_sub]
    nth_rw 1 [hl]
    abel

theorem sweep_sub (J' : E →L[ℝ] E) (g x y : E) (n : ℕ) : (sweep J' g)^[n] x - (sweep J' g)^[n] y = (J' ^ n) (x - y) := by
  induction n with
  | zero => simp
  | succ n ih => rw [Function.iterate_succ_apply', Function.iterate_succ_apply', sweep, sweep, pow_succ_apply', ← ih, map_sub]; abel

/-- **On a tree**, without damping, a message depends on no message after enough steps `n`, `J' ^ n = 0`. Then `n` sweeps from every start give the only solution. -/
theorem sweep_exact {J' : E →L[ℝ] E} {n : ℕ} (hJ : J' ^ n = 0) (g x l : E) : l = g + J' l ↔ l = (sweep J' g)^[n] x := by
  constructor
  · intro hl
    have h := sweep_error hl n x
    rwa [hJ, _root_.zero_apply, sub_eq_zero] at h
  · rintro rfl
    have h := sweep_sub J' g (sweep J' g x) x n
    rw [hJ, _root_.zero_apply, sub_eq_zero, ← Function.iterate_succ_apply, Function.iterate_succ_apply'] at h
    exact h.symm

/-- **Unrolling at the fixed point.** The derivative `D (k+1) = J D k + B` of `n` forward sweeps, paired with a cotangent `g`, is `B` paired with `n` backward
sweeps from zero. `J`, `J'` and `B`, `B'` are adjoint for the pairings `p` of the messages and `r` of the parameters. -/
theorem unrolled_eq {F Q : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F] [NormedAddCommGroup Q] [NormedSpace ℝ Q] {p : E →L[ℝ] F →L[ℝ] ℝ} {r : P →L[ℝ] Q →L[ℝ] ℝ}
    {J' : E →L[ℝ] E} {J : F →L[ℝ] F} {B' : E →L[ℝ] P} {B : Q →L[ℝ] F} (hJ : ∀ x y, p (J' x) y = p x (J y)) (hB : ∀ x y, r (B' x) y = p x (B y)) (g : E) (y : Q)
    (n : ℕ) : p g ((fun z => J z + B y)^[n] 0) = r (B' ((sweep J' g)^[n] 0)) y := by
  have h1 : ∀ (n : ℕ) (g : E), p g ((fun z => J z + B y)^[n] 0) = ∑ k ∈ range n, p ((J' ^ k) g) (B y) := fun n => by
    induction n with
    | zero => simp
    | succ n ih =>
      intro g
      rw [Function.iterate_succ_apply', map_add, ← hJ, ih, sum_range_succ']
      simp [pow_succ_apply]
  have h2 : ∀ n : ℕ, (sweep J' g)^[n] 0 = ∑ k ∈ range n, (J' ^ k) g := fun n => by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Function.iterate_succ_apply', ih, sweep, map_sum, sum_range_succ', add_comm]
      simp [pow_succ_apply']
  rw [h1, hB, h2, map_sum, _root_.sum_apply]

end Norm

section Blocks

variable {ι : Type*} [Fintype ι]

/-- **The local certificate.** `e i` bounds the error of the block `i`, `s i` its residual, `K i j` the gain from `j` to `i`, and `b i` the size of the block of `B`.
Every `v ≥ 0` with `v ≥ b + K v` bounds the error of the gradient by `v ⬝ s`. -/
theorem block_certificate {K : Matrix ι ι ℝ} {b s e v : ι → ℝ} (he : ∀ i, 0 ≤ e i) (hv : ∀ i, 0 ≤ v i) (h : ∀ i, e i ≤ s i + (Kᵀ *ᵥ e) i) (hc : ∀ i, b i + (K *ᵥ v) i ≤ v i) :
    b ⬝ᵥ e ≤ v ⬝ᵥ s := by
  have h1 : b ⬝ᵥ e + (K *ᵥ v) ⬝ᵥ e ≤ v ⬝ᵥ e := by
    rw [← add_dotProduct]; exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (hc i) (he i)
  have h2 : v ⬝ᵥ e ≤ v ⬝ᵥ s + v ⬝ᵥ (Kᵀ *ᵥ e) := by
    rw [← dotProduct_add]; exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (h i) (hv i)
  have h3 : (K *ᵥ v) ⬝ᵥ e = v ⬝ᵥ (Kᵀ *ᵥ e) := by rw [mulVec_transpose, dotProduct_comm, dotProduct_mulVec, dotProduct_comm]
  linarith

/-- **From the equation to the blocks**: the norms of the blocks of `l = g + J' l` and of a guess satisfy the inequality of `block_certificate`. -/
theorem block_error {E : ι → Type*} [∀ i, NormedAddCommGroup (E i)] [∀ i, NormedSpace ℝ (E i)] {J' : ∀ i j, E j →L[ℝ] E i} {K : Matrix ι ι ℝ} (hK : ∀ i j, ‖J' i j‖ ≤ K j i)
    {g l : ∀ i, E i} (hl : ∀ i, l i = g i + ∑ j, J' i j (l j)) (x : ∀ i, E i) (i : ι) :
    ‖l i - x i‖ ≤ ‖g i - (x i - ∑ j, J' i j (x j))‖ + (Kᵀ *ᵥ fun j => ‖l j - x j‖) i := by
  have h1 : l i - x i = (g i - (x i - ∑ j, J' i j (x j))) + ∑ j, J' i j (l j - x j) := by
    simp only [map_sub, sum_sub_distrib]
    nth_rw 1 [hl i]
    abel
  rw [h1]
  refine (norm_add_le _ _).trans (add_le_add le_rfl ((norm_sum_le _ _).trans (sum_le_sum fun j _ => ?_)))
  exact ((J' i j).le_opNorm _).trans (mul_le_mul_of_nonneg_right (hK i j) (norm_nonneg _))

/-- The doubler of the note, `y = 2 u` in the order `(u, y)`, with the error `(4, 0)` of the guess `(0, 2)`: `v = (1, 2)` is a certificate, and its bound `4` is the
lost gradient. The gain `2` is no contraction. -/
theorem doubler : (∀ i, ![1, 0] i + ((!![0, 0; 2, 0] : Matrix (Fin 2) (Fin 2) ℝ) *ᵥ ![1, 2]) i ≤ (![1, 2] : Fin 2 → ℝ) i) ∧
    (![1, 2] : Fin 2 → ℝ) ⬝ᵥ ![4, 0] = 4 ∧ (![1, 0] : Fin 2 → ℝ) ⬝ᵥ ![4, 0] = 4 := by
  refine ⟨fun i => ?_, by simp [dotProduct], by simp [dotProduct]⟩
  fin_cases i <;> simp [mulVec, dotProduct]

end Blocks

end Lenticulum.Adjoint
