import Mathlib.Algebra.BigOperators.Field
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic

/-!
# Gaussian messages from factors with their own noise times

`vault/Research Questions/RQ-019 Calibrating Local Diffusion Clocks.md`. A likelihood of a scalar clean variable has a precision `p` and a mean `m`. Its frozen factor smooths it by a
Gaussian of the variance `v`, which keeps the mean and makes the precision `smooth v p = p / (1 + p v)`. For the variance preserving process with the factor `α` this is after
rescaling, with `v = σ² / α²`.

* `clean_smooth`, `clean_sum`: with its own time each message can be cleaned, and the clean messages add up to the clean product, whatever the times are.
* `smooth_add_lt`: smoothing does not commute with products. The product of the smoothed messages is too certain. `smoothed_mean_iff`: its mean is wrong as well, unless the precisions or the means agree.
* `clean_wrong_time`, `clean_error_le`: the error from a wrong time.
* `posterior_count`: if every factor sends a posterior, the prior is counted once per factor.
-/

open Finset

namespace Lenticulum.LocalClocks

/-- The precision after adding noise of the variance `v`. -/
noncomputable def smooth (v p : ℝ) : ℝ := p / (1 + p * v)

/-- The precision before, for a known `v`. -/
noncomputable def clean (v s : ℝ) : ℝ := s / (1 - s * v)

/-- The variance grows by `v`. -/
theorem smooth_inv {v p : ℝ} (hp : 0 < p) : (smooth v p)⁻¹ = p⁻¹ + v := by rw [smooth, inv_div]; field_simp

theorem clean_smooth {v p : ℝ} (hv : 0 ≤ v) (hp : 0 ≤ p) : clean v (smooth v p) = p := by
  have h : 0 < 1 + p * v := by positivity
  have h1 : 1 - p / (1 + p * v) * v = 1 / (1 + p * v) := by field_simp; ring
  rw [clean, smooth, h1]; field_simp

/-- **Likelihood messages with their own times are enough**: cleaned, they add up to the clean precision, and their information vectors `p m` to the clean one. -/
theorem clean_sum {ι : Type*} (t : Finset ι) {v p : ι → ℝ} (m : ι → ℝ) (hv : ∀ i ∈ t, 0 ≤ v i) (hp : ∀ i ∈ t, 0 ≤ p i) :
    ∑ i ∈ t, clean (v i) (smooth (v i) (p i)) = ∑ i ∈ t, p i ∧ ∑ i ∈ t, clean (v i) (smooth (v i) (p i)) * m i = ∑ i ∈ t, p i * m i :=
  ⟨sum_congr rfl fun i hi => clean_smooth (hv i hi) (hp i hi), sum_congr rfl fun i hi => by rw [clean_smooth (hv i hi) (hp i hi)]⟩

/-- **Smoothing does not commute with products**, at equal times already: multiplying the smoothed messages gives more precision than smoothing the product. -/
theorem smooth_add_lt {v p q : ℝ} (hv : 0 < v) (hp : 0 < p) (hq : 0 < q) : smooth v (p + q) < smooth v p + smooth v q := by
  have h1 : p / (1 + (p + q) * v) < p / (1 + p * v) := div_lt_div_of_pos_left hp (by positivity) (by nlinarith [mul_pos hq hv])
  have h2 : q / (1 + (p + q) * v) < q / (1 + q * v) := div_lt_div_of_pos_left hq (by positivity) (by nlinarith [mul_pos hp hv])
  simp only [smooth]; rw [add_div]; exact add_lt_add h1 h2

/-- **The mean moves too**, towards the message that was less certain, unless the two precisions or the two means agree. -/
theorem smoothed_mean_iff {v p q m n : ℝ} (hv : 0 < v) (hp : 0 < p) (hq : 0 < q) :
    (smooth v p * m + smooth v q * n) / (smooth v p + smooth v q) = (p * m + q * n) / (p + q) ↔ p = q ∨ m = n := by
  have h1 : 0 < 1 + p * v := by positivity
  have h2 : 0 < 1 + q * v := by positivity
  have hs : 0 < smooth v p + smooth v q := add_pos (div_pos hp h1) (div_pos hq h2)
  have hpq : 0 < p + q := add_pos hp hq
  have key : (smooth v p * m + smooth v q * n) * (p + q) - (p * m + q * n) * (smooth v p + smooth v q) = p * q * v * (q - p) * (m - n) / ((1 + p * v) * (1 + q * v)) := by
    simp only [smooth]; field_simp; ring
  rw [div_eq_div_iff hs.ne' hpq.ne', ← sub_eq_zero, key, div_eq_zero_iff, or_iff_left (by positivity),
    mul_eq_zero, mul_eq_zero, or_iff_right (mul_pos (mul_pos hp hq) hv).ne', sub_eq_zero, sub_eq_zero]
  constructor
  · rintro (h | h)
    · exact Or.inl h.symm
    · exact Or.inr h
  · rintro (h | h)
    · exact Or.inl h.symm
    · exact Or.inr h

/-- **Cleaning with a wrong time** `w`. -/
theorem clean_wrong_time {v w p : ℝ} (hv : 0 ≤ v) (hp : 0 ≤ p) : clean w (smooth v p) = p / (1 + p * (v - w)) := by
  have h : 0 < 1 + p * v := by positivity
  have h1 : 1 - p / (1 + p * v) * w = (1 + p * (v - w)) / (1 + p * v) := by field_simp; ring
  rw [clean, smooth, h1, div_div_div_cancel_right₀ h.ne']

/-- **The error of the precision** is of the first order in the mismatch, relative to the variance `1 / p` of the message. -/
theorem clean_error_le {v w p : ℝ} (hv : 0 ≤ v) (hp : 0 ≤ p) (h : p * |v - w| < 1) : |clean w (smooth v p) - p| ≤ p * (p * |v - w| / (1 - p * |v - w|)) := by
  have h1 : p * |v - w| = |p * (v - w)| := by rw [abs_mul, abs_of_nonneg hp]
  rw [h1] at h ⊢
  have h2 : 0 < 1 - |p * (v - w)| := by linarith
  have h3 : 1 - |p * (v - w)| ≤ 1 + p * (v - w) := by linarith [neg_abs_le (p * (v - w))]
  have h4 : 0 < 1 + p * (v - w) := h2.trans_le h3
  have e : clean w (smooth v p) - p = p * -(p * (v - w) / (1 + p * (v - w))) := by rw [clean_wrong_time hv hp]; field_simp; ring
  rw [e, abs_mul, abs_of_nonneg hp, abs_neg, abs_div, abs_of_pos h4]
  exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left (abs_nonneg _) h2 h3) hp

/-- **Posteriors instead of likelihoods** count the prior once per factor. A receiver can correct this only if it knows the prior precision `p₀` in each of them. -/
theorem posterior_count {ι : Type*} (t : Finset ι) (p₀ : ℝ) (p : ι → ℝ) : ∑ i ∈ t, (p₀ + p i) = (p₀ + ∑ i ∈ t, p i) + ((t.card : ℝ) - 1) * p₀ := by
  rw [sum_add_distrib, sum_const, nsmul_eq_mul]; ring

end Lenticulum.LocalClocks
