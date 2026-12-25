import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
import Mathlib.MeasureTheory.Group.Convolution
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Tactic

/-!
# Operations on beliefs are messages of factors

`vault/Gaussian Graphs/Belief Algebra.md`.

* **Addition** `z = x + y`: `toSum` and `toSummand` are the messages to `z` and to `x`. `evidence_eq`: all readings give one evidence. `toSummand_eq`: the backward message is
  a convolution too, with the reflected belief. `gaussian_toSum`, `gaussian_toSummand`: for Gaussians the variances add in both directions, so
  `gaussian_round_trip` does not return the belief it started with.
* **Fusion**: `fuse_mixture`, `fuse_contradictory`, `fuse_temper`.
* **Max instead of sum**: `sum_eq_max` for Gaussians, `max_ne_sum` for a table with three entries.
* **Logic**: the messages of AND, OR, XOR and of the implication.
-/

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal

namespace Lenticulum.BeliefOperations

/-! ### Addition -/

section Addition

variable {G : Type*} [AddCommGroup G] [MeasurableSpace G] [MeasurableAdd₂ G] [MeasurableNeg G] {μ : Measure G}

/-- The message to `z = x + y`. -/
noncomputable def toSum (μ : Measure G) (p q : G → ℝ≥0∞) (z : G) : ℝ≥0∞ := ∫⁻ y, p (z - y) * q y ∂μ

/-- The message to the summand `x`, from the beliefs over `z` and `y`. -/
noncomputable def toSummand (μ : Measure G) (r q : G → ℝ≥0∞) (x : G) : ℝ≥0∞ := ∫⁻ y, r (x + y) * q y ∂μ

/-- **One relation, one evidence**: each message, integrated against the belief at its own end, gives the same number. -/
theorem evidence_eq [SFinite μ] [μ.IsAddLeftInvariant] {p q r : G → ℝ≥0∞} (hp : Measurable p) (hq : Measurable q) (hr : Measurable r) :
    ∫⁻ x, toSummand μ r q x * p x ∂μ = ∫⁻ z, r z * toSum μ p q z ∂μ := by
  simp only [toSummand, toSum]
  have h1 : ∀ x, (∫⁻ y, r (x + y) * q y ∂μ) * p x = ∫⁻ y, r (x + y) * q y * p x ∂μ := fun x => (lintegral_mul_const _ (by fun_prop)).symm
  have h2 : ∀ z, r z * ∫⁻ y, p (z - y) * q y ∂μ = ∫⁻ y, r z * (p (z - y) * q y) ∂μ := fun z => (lintegral_const_mul _ (by fun_prop)).symm
  simp only [h1, h2]
  rw [lintegral_lintegral_swap (by fun_prop), lintegral_lintegral_swap (f := fun z y => r z * (p (z - y) * q y)) (by fun_prop)]
  refine lintegral_congr fun y => ?_
  rw [← lintegral_add_right_eq_self (fun z => r z * (p (z - y) * q y)) y]
  refine lintegral_congr fun x => ?_
  rw [add_sub_cancel_right]; ring

omit [MeasurableAdd₂ G] in
/-- **The backward message is a convolution as well**, with the reflected belief. It is not the inverse of the forward one. -/
theorem toSummand_eq [μ.IsNegInvariant] (r q : G → ℝ≥0∞) (x : G) : toSummand μ r q x = toSum μ r (fun y => q (-y)) x := by
  rw [toSummand, toSum, ← lintegral_neg_eq_self]
  simp only [sub_eq_add_neg]

/-- As laws: the message to `z` has the density of the convolution. -/
theorem withDensity_toSum [SFinite μ] [μ.IsAddLeftInvariant] {p q : G → ℝ≥0∞} (hp : Measurable p) (hq : Measurable q) [SFinite (μ.withDensity p)] [SFinite (μ.withDensity q)] :
    μ.withDensity (toSum μ p q) = (μ.withDensity p) ∗ (μ.withDensity q) := by
  rw [Measure.conv_comm, conv_withDensity_eq_lconvolution hq hp]
  congr 1
  ext z
  exact lintegral_congr fun y => by rw [mul_comm, neg_add_eq_sub]

end Addition

/-- **Forwards the variances add.** -/
theorem gaussian_toSum (m₁ m₂ : ℝ) (v₁ v₂ : ℝ≥0) : (gaussianReal m₁ v₁) ∗ (gaussianReal m₂ v₂) = gaussianReal (m₁ + m₂) (v₁ + v₂) :=
  gaussianReal_conv_gaussianReal

/-- **Backwards they add too**, and the means are subtracted. -/
theorem gaussian_toSummand (m₁ m₂ : ℝ) (v₁ v₂ : ℝ≥0) : (gaussianReal m₁ v₁) ∗ ((gaussianReal m₂ v₂).map fun y => -y) = gaussianReal (m₁ - m₂) (v₁ + v₂) := by
  rw [gaussianReal_map_neg, gaussianReal_conv_gaussianReal, sub_eq_add_neg]

/-- **There and back**: adding `y` and taking it away again keeps the mean and adds twice the variance of `y`. -/
theorem gaussian_round_trip (m m₂ : ℝ) (v v₂ : ℝ≥0) :
    ((gaussianReal m v) ∗ (gaussianReal m₂ v₂)) ∗ ((gaussianReal m₂ v₂).map fun y => -y) = gaussianReal m (v + 2 * v₂) := by
  rw [gaussian_toSum, gaussian_toSummand, add_sub_cancel_right, add_assoc, two_mul]

/-! ### Fusion -/

section Fusion

variable {X κ : Type*} [Fintype X] [Fintype κ]

/-- The total weight of a table. -/
def total (p : X → ℝ) : ℝ := ∑ x, p x

/-- The product of two beliefs, normalised. If the product vanishes everywhere the result is `0`, which is no belief. -/
noncomputable def fuse (p q : X → ℝ) (x : X) : ℝ := p x * q x / total fun x => p x * q x

theorem total_fuse {p q : X → ℝ} (h : (total fun x => p x * q x) ≠ 0) : total (fuse p q) = 1 := by
  simp only [total, fuse] at h ⊢
  rw [← sum_div, div_self h]

/-- **Fusing a mixture** is componentwise, and the weights are multiplied by the evidence of their component. -/
theorem fuse_mixture (w : κ → ℝ) (p : κ → X → ℝ) (q : X → ℝ) (hE : ∀ k, (total fun x => p k x * q x) ≠ 0) (x : X) :
    fuse (fun x => ∑ k, w k * p k x) q x =
      ∑ k, w k * (total fun x => p k x * q x) / (∑ j, w j * total fun x => p j x * q x) * fuse (p k) q x := by
  have h : (total fun x => (∑ k, w k * p k x) * q x) = ∑ j, w j * total fun x => p j x * q x := by
    simp only [total, sum_mul, mul_sum]
    rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  rw [fuse, h, sum_mul, sum_div]
  refine sum_congr rfl fun k _ => ?_
  rw [fuse, div_mul_div_comm, mul_assoc (w k), mul_assoc (w k), mul_left_comm (w k) (total _), mul_comm (∑ j, _) (total _), mul_div_mul_left _ _ (hE k)]

omit [Fintype X] in
/-- **Two contradictory certainties** have no fusion: the product is zero everywhere. -/
theorem fuse_contradictory [DecidableEq X] {a b : X} (hab : a ≠ b) (x : X) : (Pi.single a 1 : X → ℝ) x * (Pi.single b 1 : X → ℝ) x = 0 := by
  by_cases h : x = a
  · rw [h, Pi.single_eq_of_ne hab, mul_zero]
  · rw [Pi.single_eq_of_ne h, zero_mul]

/-- Splitting a belief into two powers and fusing them returns it. -/
theorem fuse_temper {p : X → ℝ} (hp : ∀ x, 0 < p x) (h1 : total p = 1) (α : ℝ) (x : X) : fuse (fun x => p x ^ α) (fun x => p x ^ (1 - α)) x = p x := by
  have h : ∀ x, p x ^ α * p x ^ (1 - α) = p x := fun x => by rw [← Real.rpow_add (hp x), add_sub_cancel, Real.rpow_one]
  simp only [fuse, h, h1, div_one]

end Fusion

/-! ### Max instead of sum -/

/-- The least value of a quadratic. -/
theorem quadratic_isLeast {a : ℝ} (ha : 0 < a) (b c : ℝ) : IsLeast (Set.range fun y : ℝ => a * y ^ 2 / 2 + b * y + c) (c - b ^ 2 / (2 * a)) := by
  constructor
  · exact ⟨-b / a, by field_simp; ring⟩
  · rintro _ ⟨y, rfl⟩
    have h : a * y ^ 2 / 2 + b * y + c - (c - b ^ 2 / (2 * a)) = a / 2 * (y + b / a) ^ 2 := by field_simp; ring
    have := mul_nonneg (half_pos ha).le (sq_nonneg (y + b / a))
    linarith

/-- **For Gaussians the sum and the maximum agree** up to a factor that depends on the curvature `a` only. In a joint Gaussian `b` and `c` depend on the other variables and `a` does not. -/
theorem sum_eq_max {a : ℝ} (ha : 0 < a) (b c : ℝ) :
    ∫ y : ℝ, Real.exp (-(a * y ^ 2 / 2 + b * y + c)) = Real.sqrt (2 * Real.pi / a) * Real.exp (-(c - b ^ 2 / (2 * a))) := by
  have h : ∀ y : ℝ, Real.exp (-(a * y ^ 2 / 2 + b * y + c)) = Real.exp (-(c - b ^ 2 / (2 * a))) * Real.exp (-(a / 2) * (y + b / a) ^ 2) := fun y => by
    rw [← Real.exp_add]; congr 1; field_simp; ring
  simp only [h]
  rw [integral_const_mul, integral_add_right_eq_self (fun y : ℝ => Real.exp (-(a / 2) * y ^ 2)), integral_gaussian, mul_comm]
  congr 2; field_simp

/-- The table `p(x, y)` with the entries `0.4, 0 / 0.3, 0.3`. -/
def table : Bool → Bool → ℝ
  | false, false => 0.4
  | false, true => 0
  | true, _ => 0.3

/-- **For tables they do not agree**: the most probable pair has `x = false`, and the more probable value of `x` is `true`. -/
theorem max_ne_sum : (∀ x y, table x y ≤ table false false) ∧ ∑ y, table false y < ∑ y, table true y := by
  constructor
  · intro x y; cases x <;> cases y <;> norm_num [table]
  · norm_num [table]

/-! ### Logic -/

/-- A Bernoulli belief with the probability `p` of `true`. -/
def bern (p : ℝ) : Bool → ℝ
  | true => p
  | false => 1 - p

/-- The message of the gate `c = f a b` to its output. -/
def gateOut (f : Bool → Bool → Bool) (p q : ℝ) (c : Bool) : ℝ := ∑ a, ∑ b, if f a b = c then bern p a * bern q b else 0

theorem gate_and (p q : ℝ) : gateOut and p q = bern (p * q) := by
  ext c; cases c <;> simp [gateOut, bern] <;> ring_nf

theorem gate_or (p q : ℝ) : gateOut or p q = bern (1 - (1 - p) * (1 - q)) := by
  ext c; cases c <;> simp [gateOut, bern] <;> ring_nf

/-- **XOR multiplies the biases** `1 - 2p`. -/
theorem gate_xor (p q : ℝ) : gateOut xor p q = bern ((1 - (1 - 2 * p) * (1 - 2 * q)) / 2) := by
  ext c; cases c <;> simp [gateOut, bern] <;> ring

/-- The implication `a → b` as a factor: the message to `b`. -/
def implyTo (p : ℝ) (b : Bool) : ℝ := ∑ a, if a = true → b = true then bern p a else 0

/-- The message to `a`. -/
def implyFrom (q : ℝ) (a : Bool) : ℝ := ∑ b, if a = true → b = true then bern q b else 0

/-- **Modus ponens and modus tollens, with degrees.** -/
theorem imply_messages (p q : ℝ) : (implyTo p true = 1 ∧ implyTo p false = 1 - p) ∧ (implyFrom q true = q ∧ implyFrom q false = 1) := by
  simp [implyTo, implyFrom, bern]

/-- A certain premise excludes `b = false`, an excluded one says nothing. A certain conclusion says nothing about the premise. -/
theorem imply_certain : implyTo 1 false = 0 ∧ implyTo 0 false = implyTo 0 true ∧ implyFrom 0 true = 0 ∧ implyFrom 1 true = implyFrom 1 false := by
  simp [implyTo, implyFrom, bern]

end Lenticulum.BeliefOperations
