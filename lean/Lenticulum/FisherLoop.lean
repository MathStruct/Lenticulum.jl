import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic

/-!
# The Fisher metric of a factor graph with one loop

`vault/Research Questions/RQ-005 A Chain Rule for the Fisher Metric on Factor Graphs.md`: is there a local formula? All variables are finite and observed.

* `score_eq`, `fisher_eq_cov`: for factors `exp (θ a * φ a x)` the Fisher metric is the covariance of the `φ a`.
* `triangle_offdiag`, `triangle_diag`: for three spins with one coupling per pair, in closed form. `triangle_diagonal_iff`: the metric has no entry between two couplings exactly if
  the loop is open. `chain_metric`: then it is diagonal, and each entry depends on its own coupling only.
* `chain_fields`, `chain_marginals`: between the fields at the two ends of a chain the entry is the product of the couplings, although both ends are uniform. So the entry of two
  factors is no function of the beliefs at these factors, on a tree already.
* `preconditioned_fixed_iff`: an injective preconditioner does not move the fixed points.
-/

open Finset

namespace Lenticulum.FisherLoop

/-! ### The metric is a covariance -/

section General

variable {X κ : Type*} [Fintype X] [Nonempty X] [Fintype κ] [DecidableEq κ]

/-- The unnormalised weight. -/
noncomputable def weight (φ : κ → X → ℝ) (θ : κ → ℝ) (x : X) : ℝ := Real.exp (∑ a, θ a * φ a x)

/-- The partition function. -/
noncomputable def Z (φ : κ → X → ℝ) (θ : κ → ℝ) : ℝ := ∑ x, weight φ θ x

/-- The probability of `x`. -/
noncomputable def prob (φ : κ → X → ℝ) (θ : κ → ℝ) (x : X) : ℝ := weight φ θ x / Z φ θ

/-- The expectation of `f`. -/
noncomputable def mean (φ : κ → X → ℝ) (θ : κ → ℝ) (f : X → ℝ) : ℝ := ∑ x, prob φ θ x * f x

/-- The derivative of `log p` in the parameter `a`. -/
noncomputable def score (φ : κ → X → ℝ) (θ : κ → ℝ) (a : κ) (x : X) : ℝ := deriv (fun t : ℝ => Real.log (prob φ (Function.update θ a t) x)) (θ a)

/-- The Fisher metric. -/
noncomputable def fisher (φ : κ → X → ℝ) (θ : κ → ℝ) (a b : κ) : ℝ := mean φ θ fun x => score φ θ a x * score φ θ b x

omit [Fintype X] [Nonempty X] [DecidableEq κ] in
theorem weight_pos (φ : κ → X → ℝ) (θ : κ → ℝ) (x : X) : 0 < weight φ θ x := Real.exp_pos _

omit [DecidableEq κ] in
theorem Z_pos (φ : κ → X → ℝ) (θ : κ → ℝ) : 0 < Z φ θ := sum_pos (fun _ _ => weight_pos φ θ _) univ_nonempty

omit [DecidableEq κ] in
theorem mean_const (φ : κ → X → ℝ) (θ : κ → ℝ) (c : ℝ) : mean φ θ (fun _ => c) = c := by
  simp only [mean, prob]; rw [← sum_mul, ← sum_div, ← Z, div_self (Z_pos φ θ).ne', one_mul]

omit [Fintype X] [Nonempty X] in
theorem hasDerivAt_weight (φ : κ → X → ℝ) (θ : κ → ℝ) (a : κ) (x : X) : HasDerivAt (fun t : ℝ => weight φ (Function.update θ a t) x) (weight φ θ x * φ a x) (θ a) := by
  have h : ∀ t : ℝ, ∑ b, Function.update θ a t b * φ b x = t * φ a x + ∑ b ∈ univ.erase a, θ b * φ b x := fun t => by
    rw [← add_sum_erase univ _ (mem_univ a), Function.update_self]
    exact congrArg _ (sum_congr rfl fun b hb => by rw [Function.update_of_ne (ne_of_mem_erase hb)])
  have h1 : HasDerivAt (fun t : ℝ => ∑ b, Function.update θ a t b * φ b x) (φ a x) (θ a) := by
    simp only [h]; simpa using ((hasDerivAt_id (θ a)).mul_const (φ a x)).add_const (∑ b ∈ univ.erase a, θ b * φ b x)
  have h2 := h1.exp
  rwa [Function.update_eq_self] at h2

/-- **The score** is the feature minus its mean. -/
theorem score_eq (φ : κ → X → ℝ) (θ : κ → ℝ) (a : κ) (x : X) : score φ θ a x = φ a x - mean φ θ (φ a) := by
  have h1 := hasDerivAt_weight φ θ a x
  have h2 : HasDerivAt (fun t : ℝ => Z φ (Function.update θ a t)) (∑ y, weight φ θ y * φ a y) (θ a) := HasDerivAt.fun_sum fun y _ => hasDerivAt_weight φ θ a y
  have e : (fun t : ℝ => Real.log (prob φ (Function.update θ a t) x)) = fun t => Real.log (weight φ (Function.update θ a t) x) - Real.log (Z φ (Function.update θ a t)) :=
    funext fun t => Real.log_div (weight_pos _ _ _).ne' (Z_pos _ _).ne'
  have h3 := (h1.log (weight_pos _ _ _).ne').sub (h2.log (Z_pos _ _).ne')
  rw [score, e]
  refine h3.deriv.trans ?_
  simp only [Function.update_eq_self]
  rw [mul_div_cancel_left₀ _ (weight_pos φ θ x).ne', mean, sum_div]
  exact congrArg _ (sum_congr rfl fun y _ => by rw [prob]; ring)

/-- **The Fisher metric is the covariance** of the features. -/
theorem fisher_eq_cov (φ : κ → X → ℝ) (θ : κ → ℝ) (a b : κ) :
    fisher φ θ a b = mean φ θ (fun x => φ a x * φ b x) - mean φ θ (φ a) * mean φ θ (φ b) := by
  have h : ∀ x, prob φ θ x * (score φ θ a x * score φ θ b x) =
      prob φ θ x * (φ a x * φ b x) - mean φ θ (φ b) * (prob φ θ x * φ a x) - mean φ θ (φ a) * (prob φ θ x * φ b x) + prob φ θ x * (mean φ θ (φ a) * mean φ θ (φ b)) := fun x => by
    rw [score_eq, score_eq]; ring
  have h1 := mean_const φ θ (mean φ θ (φ a) * mean φ θ (φ b))
  rw [mean] at h1
  rw [fisher, mean]
  simp only [h, sum_add_distrib, sum_sub_distrib, ← mul_sum, h1]
  simp only [mean]; ring

end General

/-! ### Three spins -/

/-- The value of a spin. -/
def sgn (b : Bool) : ℝ := if b then 1 else -1

/-- The products along the three edges of a triangle. -/
def edge (a : Fin 3) (x : Bool × Bool × Bool) : ℝ := ![sgn x.1 * sgn x.2.1, sgn x.2.1 * sgn x.2.2, sgn x.2.2 * sgn x.1] a

theorem exp_eq_cosh (J : ℝ) : Real.exp J = Real.cosh J * (1 + Real.tanh J) ∧ Real.exp (-J) = Real.cosh J * (1 - Real.tanh J) := by
  have h := (Real.cosh_pos J).ne'
  rw [Real.tanh_eq_sinh_div_cosh]
  constructor
  · rw [mul_add, mul_one, mul_div_cancel₀ _ h, Real.cosh_add_sinh]
  · rw [mul_sub, mul_one, mul_div_cancel₀ _ h, Real.cosh_sub_sinh]

theorem one_add_prod_pos (J : Fin 3 → ℝ) : 0 < 1 + Real.tanh (J 0) * Real.tanh (J 1) * Real.tanh (J 2) := by
  have h : ∀ x : ℝ, |Real.tanh x| < 1 := Real.abs_tanh_lt_one
  have h1 : |Real.tanh (J 0) * Real.tanh (J 1) * Real.tanh (J 2)| < 1 := by
    rw [abs_mul, abs_mul]
    have h2 := mul_le_mul (h (J 0)).le (h (J 1)).le (abs_nonneg _) zero_le_one
    calc _ ≤ 1 * 1 * |Real.tanh (J 2)| := mul_le_mul_of_nonneg_right h2 (abs_nonneg _)
      _ < 1 := by rw [one_mul, one_mul]; exact h _
  linarith [(abs_lt.1 h1).1]

theorem sgn_mul_sgn (a b : Bool) : sgn a * sgn b = 1 ∨ sgn a * sgn b = -1 := by cases a <;> cases b <;> norm_num [sgn]

/-- A coupling as a multiple of `1 + t s s'`. -/
theorem exp_coupling (J : ℝ) {e : ℝ} (he : e = 1 ∨ e = -1) : Real.exp (J * e) = Real.cosh J * (1 + Real.tanh J * e) := by
  rcases he with rfl | rfl
  · rw [mul_one, mul_one]; exact (exp_eq_cosh J).1
  · rw [mul_neg_one, mul_neg_one, ← sub_eq_add_neg]; exact (exp_eq_cosh J).2

/-- Expectations over the triangle, written in the `tanh` of the couplings. -/
theorem triangle_mean (J : Fin 3 → ℝ) (f : Bool × Bool × Bool → ℝ) : mean edge J f =
    (∑ x, (1 + Real.tanh (J 0) * edge 0 x) * (1 + Real.tanh (J 1) * edge 1 x) * (1 + Real.tanh (J 2) * edge 2 x) * f x) /
      (8 * (1 + Real.tanh (J 0) * Real.tanh (J 1) * Real.tanh (J 2))) := by
  have hw : ∀ x, weight edge J x = Real.cosh (J 0) * Real.cosh (J 1) * Real.cosh (J 2) *
      ((1 + Real.tanh (J 0) * edge 0 x) * (1 + Real.tanh (J 1) * edge 1 x) * (1 + Real.tanh (J 2) * edge 2 x)) := fun x => by
    rw [weight, Fin.sum_univ_three, Real.exp_add, Real.exp_add, exp_coupling (J 0) (e := edge 0 x) (sgn_mul_sgn _ _), exp_coupling (J 1) (e := edge 1 x) (sgn_mul_sgn _ _),
      exp_coupling (J 2) (e := edge 2 x) (sgn_mul_sgn _ _)]
    ring
  have hc : Real.cosh (J 0) * Real.cosh (J 1) * Real.cosh (J 2) ≠ 0 := by have := Real.cosh_pos (J 0); have := Real.cosh_pos (J 1); have := Real.cosh_pos (J 2); positivity
  have hZ : Z edge J = Real.cosh (J 0) * Real.cosh (J 1) * Real.cosh (J 2) * (8 * (1 + Real.tanh (J 0) * Real.tanh (J 1) * Real.tanh (J 2))) := by
    simp only [Z, hw, ← mul_sum]
    congr 1
    simp only [Fintype.sum_prod_type, Fintype.sum_bool, edge, sgn]
    simp; ring
  simp only [mean, prob, hw, hZ, sum_div]
  exact sum_congr rfl fun x _ => by rw [mul_div_mul_left _ _ hc]; ring

/-- The means of the products along two edges, and of their product. -/
theorem triangle_means (J : Fin 3 → ℝ) : let t := fun a => Real.tanh (J a); let P := 1 + t 0 * t 1 * t 2
    mean edge J (edge 0) = (t 0 + t 1 * t 2) / P ∧ mean edge J (edge 1) = (t 1 + t 0 * t 2) / P ∧ mean edge J (fun x => edge 0 x * edge 1 x) = (t 2 + t 0 * t 1) / P ∧
      mean edge J (fun x => edge 0 x * edge 0 x) = 1 := by
  have hP := (one_add_prod_pos J).ne'
  refine ⟨?_, ?_, ?_, ?_⟩ <;> rw [triangle_mean, div_eq_iff (by positivity)] <;> simp only [Fintype.sum_prod_type, Fintype.sum_bool, edge, sgn] <;> simp <;> field_simp <;> ring

/-- **The entry between two couplings**: it carries the third one as a factor. -/
theorem triangle_offdiag (J : Fin 3 → ℝ) : fisher edge J 0 1 =
    Real.tanh (J 2) * (1 - Real.tanh (J 0) ^ 2) * (1 - Real.tanh (J 1) ^ 2) / (1 + Real.tanh (J 0) * Real.tanh (J 1) * Real.tanh (J 2)) ^ 2 := by
  have hP := (one_add_prod_pos J).ne'
  obtain ⟨h0, h1, h01, -⟩ := triangle_means J
  rw [fisher_eq_cov, h0, h1, h01]
  field_simp; ring

/-- **The entry of one coupling.** The belief of an edge on a tree would give `1 - tanh² J`. -/
theorem triangle_diag (J : Fin 3 → ℝ) : fisher edge J 0 0 =
    (1 - Real.tanh (J 0) ^ 2) * (1 - (Real.tanh (J 1) * Real.tanh (J 2)) ^ 2) / (1 + Real.tanh (J 0) * Real.tanh (J 1) * Real.tanh (J 2)) ^ 2 := by
  have hP := (one_add_prod_pos J).ne'
  obtain ⟨h0, -, -, h00⟩ := triangle_means J
  rw [fisher_eq_cov, h0, h00]
  field_simp; ring

/-- **Two couplings are orthogonal exactly if the loop is open.** -/
theorem triangle_diagonal_iff (J : Fin 3 → ℝ) : fisher edge J 0 1 = 0 ↔ J 2 = 0 := by
  have hs : ∀ x : ℝ, 0 < 1 - Real.tanh x ^ 2 := fun x => by have := (sq_lt_one_iff_abs_lt_one _).2 (Real.abs_tanh_lt_one x); linarith
  rw [triangle_offdiag, div_eq_zero_iff, or_iff_left (pow_ne_zero 2 (one_add_prod_pos J).ne'), mul_eq_zero, or_iff_left (hs _).ne', mul_eq_zero, or_iff_left (hs _).ne', Real.tanh_eq_sinh_div_cosh,
    div_eq_zero_iff, or_iff_left (Real.cosh_pos _).ne', Real.sinh_eq_zero]

/-- **On the chain the metric is local**: each entry depends on its own coupling only. -/
theorem chain_metric {J : Fin 3 → ℝ} (h : J 2 = 0) : fisher edge J 0 1 = 0 ∧ fisher edge J 0 0 = 1 - Real.tanh (J 0) ^ 2 := by
  refine ⟨(triangle_diagonal_iff J).2 h, ?_⟩
  rw [triangle_diag, h, Real.tanh_zero]; ring

/-! ### A chain with fields at its ends -/

/-- The features of a chain of three spins: the two couplings and the values of the end spins. -/
def chain (a : Fin 4) (x : Bool × Bool × Bool) : ℝ := ![sgn x.1 * sgn x.2.1, sgn x.2.1 * sgn x.2.2, sgn x.1, sgn x.2.2] a

theorem chain_mean (J K : ℝ) (f : Bool × Bool × Bool → ℝ) : mean chain ![J, K, 0, 0] f =
    (∑ x, (1 + Real.tanh J * (sgn x.1 * sgn x.2.1)) * (1 + Real.tanh K * (sgn x.2.1 * sgn x.2.2)) * f x) / 8 := by
  have hw : ∀ x, weight chain ![J, K, 0, 0] x = Real.cosh J * Real.cosh K * ((1 + Real.tanh J * (sgn x.1 * sgn x.2.1)) * (1 + Real.tanh K * (sgn x.2.1 * sgn x.2.2))) := fun x => by
    have h : ∑ a, (![J, K, 0, 0] : Fin 4 → ℝ) a * chain a x = J * (sgn x.1 * sgn x.2.1) + K * (sgn x.2.1 * sgn x.2.2) := by simp [Fin.sum_univ_four, chain]
    rw [weight, h, Real.exp_add, exp_coupling J (sgn_mul_sgn _ _), exp_coupling K (sgn_mul_sgn _ _)]
    ring
  have hc : Real.cosh J * Real.cosh K ≠ 0 := by have := Real.cosh_pos J; have := Real.cosh_pos K; positivity
  have hZ : Z chain ![J, K, 0, 0] = Real.cosh J * Real.cosh K * 8 := by
    simp only [Z, hw, ← mul_sum]
    congr 1
    simp only [Fintype.sum_prod_type, Fintype.sum_bool, sgn]
    simp; ring
  simp only [mean, prob, hw, hZ, sum_div]
  exact sum_congr rfl fun x _ => by rw [mul_div_mul_left _ _ hc]; ring

/-- **Between the two end fields** the entry is the product of the couplings on the way. -/
theorem chain_fields (J K : ℝ) : fisher chain ![J, K, 0, 0] 2 3 = Real.tanh J * Real.tanh K := by
  rw [fisher_eq_cov, chain_mean, chain_mean, chain_mean]
  simp only [Fintype.sum_prod_type, Fintype.sum_bool, sgn, chain]
  simp; ring

/-- But both ends are uniform, whatever the couplings are. -/
theorem chain_marginals (J K : ℝ) (b : Bool) : mean chain ![J, K, 0, 0] (fun x => if x.1 = b then 1 else 0) = 1 / 2 ∧
    mean chain ![J, K, 0, 0] (fun x => if x.2.2 = b then 1 else 0) = 1 / 2 := by
  constructor <;> rw [chain_mean] <;> cases b <;> simp only [Fintype.sum_prod_type, Fintype.sum_bool, sgn] <;> simp <;> ring

/-! ### The points it converges to -/

/-- **A preconditioner does not move the fixed points** of a gradient step, if it is injective. An inexact metric changes the path; an inexact gradient changes the points. -/
theorem preconditioned_fixed_iff {E : Type*} [AddCommGroup E] [Module ℝ E] {η : ℝ} (hη : η ≠ 0) (M : E → E →ₗ[ℝ] E) (g : E → E) (θ : E) (hM : Function.Injective (M θ)) :
    θ - η • M θ (g θ) = θ ↔ g θ = 0 := by
  rw [sub_eq_self, smul_eq_zero, or_iff_right hη, map_eq_zero_iff _ hM]

end Lenticulum.FisherLoop
