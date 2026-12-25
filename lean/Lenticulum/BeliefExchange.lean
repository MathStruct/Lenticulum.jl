import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Field
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

/-!
# Exchanging beliefs between frozen models

`vault/Foundations/Exchanging Beliefs Between Frozen Models.md` §1–§3. Two models have private states `i` and `j`, frozen emissions `A i x` and `B j y`, and a
joint table `C i j`.

* `predictive_eq`, `fused_eq`, `fused_own_priors`: passing a posterior through the table, and fusing it with the one of the recipient.
* `echo_example`: multiplying two posteriors counts the prior twice.
* `sum_em`, `em_monotone`, `em_fixed_max`: expectation maximisation keeps the table normalised, never lowers the likelihood, and a positive table that it does
  not change is a global maximum. They hold for all mixtures with fixed components.
* `em_product`: from a product prior, the first update averages the outer products of the posteriors.
* `table_injective`: the law of the pairs determines the table if the emissions have right inverses.
* `unpaired`: two tables with the same marginals and opposite answers.
-/

open Finset Matrix

namespace Lenticulum.BeliefExchange

variable {I J X Y : Type*} [Fintype I] [Fintype J]

/-! ### Passing a belief once -/

/-- `π i`. -/
def rowPrior (C : I → J → ℝ) (i : I) : ℝ := ∑ j, C i j

/-- `ρ j`. -/
def colPrior (C : I → J → ℝ) (j : J) : ℝ := ∑ i, C i j

/-- The probability of the observation `x` under the prior `a`. -/
def evidence (a : I → ℝ) (A : I → X → ℝ) (x : X) : ℝ := ∑ i, a i * A i x

/-- The posterior of the state under the prior `a`. -/
noncomputable def posterior (a : I → ℝ) (A : I → X → ℝ) (x : X) (i : I) : ℝ := a i * A i x / evidence a A x

/-- The belief `r` that a posterior `q` of `i` induces on the other side. -/
noncomputable def predictive (C : I → J → ℝ) (q : I → ℝ) (j : J) : ℝ := ∑ i, C i j * (q i / rowPrior C i)

omit [Fintype I] in
theorem eq_zero_of_rowPrior {C : I → J → ℝ} (hC : ∀ i j, 0 ≤ C i j) {i : I} (h : rowPrior C i = 0) (j : J) : C i j = 0 :=
  (sum_eq_zero_iff_of_nonneg fun j _ => hC i j).1 h j (mem_univ j)

omit [Fintype J] in
theorem eq_zero_of_colPrior {C : I → J → ℝ} (hC : ∀ i j, 0 ≤ C i j) {j : J} (h : colPrior C j = 0) (i : I) : C i j = 0 :=
  (sum_eq_zero_iff_of_nonneg fun i _ => hC i j).1 h i (mem_univ i)

/-- **The predictive belief is `p (j | x)`.** -/
theorem predictive_eq {C : I → J → ℝ} (hC : ∀ i j, 0 ≤ C i j) (A : I → X → ℝ) (x : X) (j : J) :
    predictive C (posterior (rowPrior C) A x) j = (∑ i, C i j * A i x) / ∑ j, ∑ i, C i j * A i x := by
  have h : ∑ j, ∑ i, C i j * A i x = evidence (rowPrior C) A x := by
    rw [sum_comm]; simp only [evidence, rowPrior, sum_mul]
  rw [predictive, h, sum_div]
  refine sum_congr rfl fun i _ => ?_
  rcases eq_or_ne (rowPrior C i) 0 with h0 | h0
  · rw [eq_zero_of_rowPrior hC h0]; simp
  · rw [posterior]; field_simp

/-- **Fusion divides by the prior of the recipient.** The left side is `p (j, x, y)`, so `s j * r j / ρ j` is `p (j | x, y)` up to a factor without `j`. -/
theorem fused_eq {C : I → J → ℝ} (hC : ∀ i j, 0 ≤ C i j) (A : I → X → ℝ) (B : J → Y → ℝ) (x : X) (y : Y) (hx : evidence (rowPrior C) A x ≠ 0)
    (hy : evidence (colPrior C) B y ≠ 0) (j : J) :
    ∑ i, C i j * A i x * B j y =
      evidence (rowPrior C) A x * evidence (colPrior C) B y *
        (posterior (colPrior C) B y j * predictive C (posterior (rowPrior C) A x) j / colPrior C j) := by
  rw [← sum_mul]
  rcases eq_or_ne (colPrior C j) 0 with h0 | h0
  · rw [h0]; simp [eq_zero_of_colPrior hC h0]
  · have h : ∑ j, ∑ i, C i j * A i x = evidence (rowPrior C) A x := by
      rw [sum_comm]; simp only [evidence, rowPrior, sum_mul]
    rw [predictive_eq hC, h, posterior]
    field_simp

/-- **Models with training priors `a` and `b` of their own**: each posterior is divided by its own prior. -/
theorem fused_own_priors (C : I → J → ℝ) (A : I → X → ℝ) (B : J → Y → ℝ) (a : I → ℝ) (b : J → ℝ) (x : X) (y : Y) (hx : evidence a A x ≠ 0)
    (hy : evidence b B y ≠ 0) (i : I) (j : J) (ha : C i j ≠ 0 → a i ≠ 0) (hb : C i j ≠ 0 → b j ≠ 0) :
    C i j * A i x * B j y = evidence a A x * evidence b B y * (C i j * (posterior a A x i / a i) * (posterior b B y j / b j)) := by
  rcases eq_or_ne (C i j) 0 with h | h
  · simp [h]
  · have := ha h
    have := hb h
    rw [posterior, posterior]
    field_simp

/-- A shared binary state with the prior `(0.9, 0.1)` and two observations without information: the product of the posteriors gives `81/82`, the fused answer
`0.9`. -/
theorem echo_example : (0.9 * 0.9 : ℝ) / (0.9 * 0.9 + 0.1 * 0.1) = 81 / 82 ∧ (0.9 * 0.9 / 0.9 : ℝ) / (0.9 * 0.9 / 0.9 + 0.1 * 0.1 / 0.1) = 0.9 := by
  constructor <;> norm_num

/-! ### Estimating the table -/

section EM

variable {N K : Type*} [Fintype N] [Fintype K]

/-- The probability of the observation `n` under the weights `c`; `l n k` is its probability in the component `k`. -/
def mix (l : N → K → ℝ) (c : K → ℝ) (n : N) : ℝ := ∑ k, c k * l n k

/-- One update of expectation maximisation: the mean responsibility. -/
noncomputable def em (l : N → K → ℝ) (c : K → ℝ) (k : K) : ℝ := (∑ n, c k * l n k / mix l c n) / Fintype.card N

theorem em_nonneg {l : N → K → ℝ} (hl : ∀ n k, 0 ≤ l n k) {c : K → ℝ} (hc : ∀ k, 0 ≤ c k) (k : K) : 0 ≤ em l c k :=
  div_nonneg (sum_nonneg fun n _ => div_nonneg (mul_nonneg (hc k) (hl n k)) (sum_nonneg fun k _ => mul_nonneg (hc k) (hl n k))) (Nat.cast_nonneg _)

theorem sum_em [Nonempty N] {l : N → K → ℝ} {c : K → ℝ} (hp : ∀ n, mix l c n ≠ 0) : ∑ k, em l c k = 1 := by
  simp only [em]
  rw [← sum_div, sum_comm]
  have h : ∀ n, ∑ k, c k * l n k / mix l c n = 1 := fun n => by rw [← sum_div]; exact div_self (hp n)
  simp only [h]
  simp

/-- **The likelihood never falls.** -/
theorem em_monotone [Nonempty N] {l : N → K → ℝ} (hl : ∀ n k, 0 ≤ l n k) {c : K → ℝ} (hc : ∀ k, 0 ≤ c k) (hc1 : ∑ k, c k = 1) (hp : ∀ n, 0 < mix l c n) :
    ∑ n, Real.log (mix l c n) ≤ ∑ n, Real.log (mix l (em l c) n) := by
  have hN : (0 : ℝ) < Fintype.card N := by exact_mod_cast Fintype.card_pos
  set r : N → K → ℝ := fun n k => c k * l n k / mix l c n with hr
  have hr0 : ∀ n k, 0 ≤ r n k := fun n k => div_nonneg (mul_nonneg (hc k) (hl n k)) (hp n).le
  have hr1 : ∀ n, ∑ k, r n k = 1 := fun n => by simp only [hr]; rw [← sum_div]; exact div_self (hp n).ne'
  have hsum : ∀ k, ∑ n, r n k = Fintype.card N * em l c k := fun k => by rw [em]; field_simp; rfl
  set u : K → ℝ := fun k => em l c k / c k with hu
  have hu0 : ∀ k, 0 ≤ u k := fun k => div_nonneg (em_nonneg hl hc k) (hc k)
  have hem : ∀ k, em l c k = c k * u k := fun k => by
    rcases eq_or_ne (c k) 0 with h | h
    · simp [em, h]
    · simp only [hu]; field_simp
  -- a component with a positive responsibility keeps a positive weight
  have hupos : ∀ n k, 0 < r n k → 0 < u k := fun n k h => by
    have h1 : 0 < em l c k := by
      have h2 : r n k ≤ ∑ n, r n k := single_le_sum (f := fun n => r n k) (fun n _ => hr0 n k) (mem_univ n)
      rw [hsum] at h2
      exact pos_of_mul_pos_right (h.trans_le h2) hN.le
    rw [hem] at h1
    exact pos_of_mul_pos_right h1 (hc k)
  have hmix : ∀ n, mix l (em l c) n = mix l c n * ∑ k, r n k * u k := fun n => by
    rw [mix, mul_sum]
    refine sum_congr rfl fun k _ => ?_
    have := (hp n).ne'
    simp only [hr, hem k]
    field_simp
  have hP : ∀ n, 0 < ∑ k, r n k * u k := fun n => by
    obtain ⟨k, -, hk⟩ := exists_ne_zero_of_sum_ne_zero (s := univ) (f := r n) (by rw [hr1]; exact one_ne_zero)
    have hk' := lt_of_le_of_ne (hr0 n k) hk.symm
    exact sum_pos' (fun k _ => mul_nonneg (hr0 n k) (hu0 k)) ⟨k, mem_univ k, mul_pos hk' (hupos n k hk')⟩
  -- Jensen for one observation
  have hJ : ∀ n, ∑ k, r n k * Real.log (u k) ≤ Real.log (∑ k, r n k * u k) := fun n => by
    set P := ∑ k, r n k * u k with hPdef
    have h1 : ∑ k, r n k * (Real.log (u k) - Real.log P) ≤ ∑ k, r n k * (u k / P - 1) := sum_le_sum fun k _ => by
      rcases (hr0 n k).eq_or_lt with h | h
      · rw [← h, zero_mul, zero_mul]
      · refine mul_le_mul_of_nonneg_left ?_ h.le
        rw [← Real.log_div (hupos n k h).ne' (hP n).ne']
        exact Real.log_le_sub_one_of_pos (div_pos (hupos n k h) (hP n))
    have h2 : ∑ k, r n k * (u k / P - 1) = 0 := by
      simp only [mul_sub, mul_one, sum_sub_distrib, hr1, ← mul_div_assoc]
      rw [← sum_div, ← hPdef, div_self (hP n).ne', sub_self]
    rw [h2] at h1
    simp only [mul_sub, sum_sub_distrib, ← sum_mul, hr1, one_mul] at h1
    linarith
  -- the relative entropy of the new weights is not negative
  have hG : 0 ≤ ∑ k, em l c k * Real.log (u k) := by
    have h1 : ∑ k, (em l c k - c k) ≤ ∑ k, em l c k * Real.log (u k) := sum_le_sum fun k _ => by
      rcases (hu0 k).eq_or_lt with h | h
      · rw [hem, ← h]; simpa using hc k
      · have h2 := Real.one_sub_inv_le_log_of_pos h
        have h3 := mul_le_mul_of_nonneg_left h2 (em_nonneg hl hc k)
        have h4 : em l c k * (1 - (u k)⁻¹) = em l c k - c k := by rw [hem]; field_simp
        linarith
    rwa [sum_sub_distrib, sum_em fun n => (hp n).ne', hc1, sub_self] at h1
  have h1 : ∑ n, Real.log (mix l (em l c) n) = ∑ n, Real.log (mix l c n) + ∑ n, Real.log (∑ k, r n k * u k) := by
    rw [← sum_add_distrib]
    exact sum_congr rfl fun n _ => by rw [hmix, Real.log_mul (hp n).ne' (hP n).ne']
  have h2 : Fintype.card N * ∑ k, em l c k * Real.log (u k) ≤ ∑ n, Real.log (∑ k, r n k * u k) := by
    calc _ = ∑ n, ∑ k, r n k * Real.log (u k) := by
          rw [sum_comm, mul_sum]
          exact sum_congr rfl fun k _ => by rw [← sum_mul, hsum, mul_assoc]
      _ ≤ _ := sum_le_sum fun n _ => hJ n
  have h3 := mul_nonneg hN.le hG
  linarith

/-- **A positive table that the update does not change is a global maximum** of the likelihood. -/
theorem em_fixed_max [Nonempty N] {l : N → K → ℝ} {c : K → ℝ} (hc : ∀ k, 0 < c k) (hp : ∀ n, 0 < mix l c n) (hfix : ∀ k, em l c k = c k)
    {c' : K → ℝ} (hc1 : ∑ k, c' k = 1) (hp' : ∀ n, 0 < mix l c' n) : ∑ n, Real.log (mix l c' n) ≤ ∑ n, Real.log (mix l c n) := by
  have hN : (0 : ℝ) < Fintype.card N := by exact_mod_cast Fintype.card_pos
  have h1 : ∀ k, ∑ n, l n k / mix l c n = Fintype.card N := fun k => by
    have h2 := hfix k
    rw [em, div_eq_iff hN.ne'] at h2
    simp only [mul_div_assoc] at h2
    rw [← mul_sum] at h2
    exact mul_left_cancel₀ (hc k).ne' h2
  have h2 : ∑ n, (Real.log (mix l c' n) - Real.log (mix l c n)) ≤ ∑ n, (mix l c' n / mix l c n - 1) := sum_le_sum fun n _ => by
    rw [← Real.log_div (hp' n).ne' (hp n).ne']
    exact Real.log_le_sub_one_of_pos (div_pos (hp' n) (hp n))
  have h3 : ∑ n, mix l c' n / mix l c n = Fintype.card N := by
    simp only [mix, sum_div]
    rw [sum_comm]
    have h4 : ∀ k, ∑ n, c' k * l n k / ∑ k, c k * l n k = c' k * Fintype.card N := fun k => by
      rw [← h1 k, mul_sum]; exact sum_congr rfl fun n _ => mul_div_assoc _ _ _
    simp only [h4]
    rw [← sum_mul, hc1, one_mul]
  rw [sum_sub_distrib, sum_sub_distrib, h3] at h2
  simp only [sum_const, card_univ, nsmul_eq_mul, mul_one, sub_self] at h2
  linarith

/-- **From a product prior** the first update of the table is the mean of the outer products of the two posteriors. -/
theorem em_product (A : I → X → ℝ) (B : J → Y → ℝ) (a : I → ℝ) (b : J → ℝ) (x : N → X) (y : N → Y) (i : I) (j : J) :
    em (fun n (k : I × J) => A k.1 (x n) * B k.2 (y n)) (fun k => a k.1 * b k.2) (i, j) =
      (∑ n, posterior a A (x n) i * posterior b B (y n) j) / Fintype.card N := by
  rw [em]
  congr 1
  refine sum_congr rfl fun n _ => ?_
  have h : mix (fun n (k : I × J) => A k.1 (x n) * B k.2 (y n)) (fun k => a k.1 * b k.2) n = evidence a A (x n) * evidence b B (y n) := by
    rw [mix, evidence, evidence, sum_mul_sum, Fintype.sum_prod_type]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  rw [h, posterior, posterior, div_mul_div_comm]
  congr 1
  ring

end EM

/-- **The law of the pairs determines the table** if both emissions have a right inverse, which is full row rank. -/
theorem table_injective [Fintype X] [Fintype Y] [DecidableEq I] [DecidableEq J] {A : Matrix I X ℝ} {B : Matrix J Y ℝ} {A' : Matrix X I ℝ} {B' : Matrix Y J ℝ}
    (hA : A * A' = 1) (hB : B * B' = 1) : Function.Injective fun C : Matrix I J ℝ => Aᵀ * C * B := by
  refine Function.LeftInverse.injective (g := fun P => A'ᵀ * P * B') fun C => ?_
  change A'ᵀ * (Aᵀ * C * B) * B' = C
  calc A'ᵀ * (Aᵀ * C * B) * B' = (A * A')ᵀ * C * (B * B') := by rw [transpose_mul]; simp only [Matrix.mul_assoc]
    _ = C := by rw [hA, hB, transpose_one, Matrix.one_mul, Matrix.mul_one]

/-- **What unpaired data cannot determine**: the same marginals, and opposite answers to the query `i = 0`. -/
theorem unpaired : let C : Fin 2 → Fin 2 → ℝ := ![![1 / 2, 0], ![0, 1 / 2]]; let D : Fin 2 → Fin 2 → ℝ := ![![0, 1 / 2], ![1 / 2, 0]]
    rowPrior C = rowPrior D ∧ colPrior C = colPrior D ∧ predictive C ![1, 0] = ![1, 0] ∧ predictive D ![1, 0] = ![0, 1] := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> funext i <;> fin_cases i <;> simp [rowPrior, colPrior, predictive]

end Lenticulum.BeliefExchange
