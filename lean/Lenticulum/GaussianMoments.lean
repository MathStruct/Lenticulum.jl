import Mathlib.Probability.Distributions.Gaussian.Multivariate
import Mathlib.Probability.Moments.MGFAnalytic
import Mathlib.Tactic

/-!
# Third and fourth moments of a Gaussian

* `moment_three`, `moment_four`: the moments `0` and `3 v²` of a real Gaussian with mean zero and variance `v`.
* `wick_three`, `wick_four`: the mean of a product of three or four linear functions of a Gaussian vector.
* `quad_mean`, `quad_linear`, `quad_quad`: the means of a quadratic form, of its product with a linear one, and of the product of two quadratic forms.
-/

open Matrix MeasureTheory ProbabilityTheory
open scoped NNReal

namespace Lenticulum.GaussianMoments

/-! ### One variable -/

theorem derivs (v : ℝ) : iteratedDeriv 3 (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) 0 = 0 ∧ iteratedDeriv 4 (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) 0 = 3 * v ^ 2 := by
  have h0 : ∀ t : ℝ, HasDerivAt (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) (Real.exp (v * t ^ 2 / 2) * (v * t)) t := fun t => by
    have h : HasDerivAt (fun t : ℝ => v * t ^ 2 / 2) (v * t) t := by
      have := (((hasDerivAt_id' t).fun_pow 2).const_mul v).div_const 2
      convert this using 1
      simp; ring
    exact h.exp
  have hs : ∀ (p : ℝ → ℝ) (p' : ℝ → ℝ), (∀ t, HasDerivAt p (p' t) t) → deriv (fun t => Real.exp (v * t ^ 2 / 2) * p t) = fun t => Real.exp (v * t ^ 2 / 2) * (v * t * p t + p' t) := fun p p' hp => by
    funext t
    rw [((h0 t).fun_mul (hp t)).deriv]; ring
  have e1 : deriv (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) = fun t => Real.exp (v * t ^ 2 / 2) * (v * t) := funext fun t => (h0 t).deriv
  have e2 := hs (fun t => v * t) (fun _ => v) fun t => by simpa using (hasDerivAt_id' t).const_mul v
  have e3 := hs (fun t => v * t * (v * t) + v) (fun t => 2 * v ^ 2 * t) fun t => by
    have h := (hasDerivAt_id' t).const_mul v
    convert (h.fun_mul h).add_const v using 1
    ring
  have e4 := hs (fun t => v * t * (v * t * (v * t) + v) + 2 * v ^ 2 * t) (fun t => 3 * v ^ 3 * t ^ 2 + 3 * v ^ 2) fun t => by
    have h := (hasDerivAt_id' t).const_mul v
    convert (h.fun_mul ((h.fun_mul h).add_const v)).fun_add ((hasDerivAt_id' t).const_mul (2 * v ^ 2)) using 1
    ring
  constructor
  · rw [iteratedDeriv_succ, iteratedDeriv_succ, iteratedDeriv_one, e1, e2, e3]; simp
  · rw [iteratedDeriv_succ, iteratedDeriv_succ, iteratedDeriv_succ, iteratedDeriv_one, e1, e2, e3, e4]; simp

theorem moments (v : ℝ≥0) (n : ℕ) : ∫ x, x ^ n ∂gaussianReal 0 v = iteratedDeriv n (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) 0 := by
  have h1 := iteratedDeriv_mgf_zero (X := id) (μ := gaussianReal 0 v) (by rw [integrableExpSet_id_gaussianReal]; simp) n
  have h2 : mgf id (gaussianReal 0 v) = fun t : ℝ => Real.exp (v * t ^ 2 / 2) := by
    funext t; rw [mgf_gaussianReal (HasLaw.id)]; simp
  rw [h2] at h1
  rw [h1]; rfl

theorem moment_three (v : ℝ≥0) : ∫ x, x ^ 3 ∂gaussianReal 0 v = 0 := by rw [moments, (derivs v).1]

theorem moment_four (v : ℝ≥0) : ∫ x, x ^ 4 ∂gaussianReal 0 v = 3 * (v : ℝ) ^ 2 := by rw [moments, (derivs v).2]

theorem integrable_moment (v : ℝ≥0) (n : ℕ) : Integrable (fun x => x ^ n) (gaussianReal 0 v) :=
  integrable_pow_of_mem_interior_integrableExpSet (X := id) (by rw [integrableExpSet_id_gaussianReal]; simp) n

/-! ### Linear functions of a vector -/

variable {O : Type*} [Fintype O] [DecidableEq O] {S : Matrix O O ℝ} {μ : O → ℝ}

/-- A linear function of the centred vector. -/
def lin (μ : O → ℝ) (u : O → ℝ) (y : EuclideanSpace ℝ O) : ℝ := u ⬝ᵥ (y.ofLp - μ)

theorem lin_law (hS : S.PosSemidef) (u : O → ℝ) : MeasurePreserving (lin μ u) (multivariateGaussian (WithLp.toLp 2 μ) S) (gaussianReal 0 (u ⬝ᵥ S *ᵥ u).toNNReal) := by
  have h1 := measurePreserving_inner_multivariateGaussian (μ := WithLp.toLp 2 μ) hS (WithLp.toLp 2 u)
  have h2 : MeasurePreserving (fun x : ℝ => x - u ⬝ᵥ μ) (gaussianReal (u ⬝ᵥ μ) (u ⬝ᵥ S *ᵥ u).toNNReal) (gaussianReal 0 (u ⬝ᵥ S *ᵥ u).toNNReal) :=
    ⟨by fun_prop, by rw [gaussianReal_map_sub_const, sub_self]⟩
  have e : ∀ x : EuclideanSpace ℝ O, inner ℝ (WithLp.toLp 2 u) x = u ⬝ᵥ x.ofLp := fun x => by
    rw [EuclideanSpace.inner_eq_star_dotProduct]; simp [dotProduct_comm]
  simp only [e] at h1
  have h3 := h2.comp h1
  convert h3 using 1
  funext y; simp [lin, dotProduct_sub]

omit [DecidableEq O] in
theorem lin_nonneg (hS : S.PosSemidef) (u : O → ℝ) : (((u ⬝ᵥ S *ᵥ u).toNNReal : ℝ≥0) : ℝ) = u ⬝ᵥ S *ᵥ u := Real.coe_toNNReal _ (by simpa using hS.dotProduct_mulVec_nonneg u)

theorem lin_pow (hS : S.PosSemidef) (u : O → ℝ) (n : ℕ) : Integrable (fun y => lin μ u y ^ n) (multivariateGaussian (WithLp.toLp 2 μ) S) ∧
    ∫ y, lin μ u y ^ n ∂multivariateGaussian (WithLp.toLp 2 μ) S = ∫ x, x ^ n ∂gaussianReal 0 (u ⬝ᵥ S *ᵥ u).toNNReal := by
  have h := lin_law (μ := μ) hS u
  exact ⟨(h.integrable_comp (integrable_moment _ n).aestronglyMeasurable).2 (integrable_moment _ n), by
    rw [← h.map_eq, integral_map h.measurable.aemeasurable (by fun_prop)]⟩

omit [DecidableEq O] in
theorem lin_add (u v : O → ℝ) (y : EuclideanSpace ℝ O) : lin μ (u + v) y = lin μ u y + lin μ v y := add_dotProduct _ _ _

omit [DecidableEq O] in
theorem lin_sub (u v : O → ℝ) (y : EuclideanSpace ℝ O) : lin μ (u - v) y = lin μ u y - lin μ v y := sub_dotProduct _ _ _

omit [DecidableEq O] in
theorem symm_form (hS : S.PosSemidef) (u v : O → ℝ) : v ⬝ᵥ S *ᵥ u = u ⬝ᵥ S *ᵥ v := by
  have h : Sᵀ = S := by have := hS.isHermitian; rwa [IsHermitian, conjTranspose_eq_transpose_of_trivial] at this
  rw [dotProduct_mulVec, ← mulVec_transpose, h, dotProduct_comm]

theorem int_sub {X : Type*} [MeasurableSpace X] {ν : Measure X} {f g : X → ℝ} {a b : ℝ} (hf : Integrable f ν ∧ ∫ y, f y ∂ν = a) (hg : Integrable g ν ∧ ∫ y, g y ∂ν = b) :
    Integrable (fun y => f y - g y) ν ∧ ∫ y, f y - g y ∂ν = a - b := ⟨hf.1.sub hg.1, by rw [integral_sub hf.1 hg.1, hf.2, hg.2]⟩

theorem int_mul {X : Type*} [MeasurableSpace X] {ν : Measure X} {f : X → ℝ} {a : ℝ} (c : ℝ) (hf : Integrable f ν ∧ ∫ y, f y ∂ν = a) :
    Integrable (fun y => c * f y) ν ∧ ∫ y, c * f y ∂ν = c * a := ⟨hf.1.const_mul c, by rw [integral_const_mul, hf.2]⟩

theorem int_sum {X ι : Type*} [MeasurableSpace X] {ν : Measure X} (s : Finset ι) {f : ι → X → ℝ} {a : ι → ℝ} (h : ∀ i, Integrable (f i) ν ∧ ∫ y, f i y ∂ν = a i) :
    Integrable (fun y => ∑ i ∈ s, f i y) ν ∧ ∫ y, ∑ i ∈ s, f i y ∂ν = ∑ i ∈ s, a i :=
  ⟨integrable_finsetSum _ fun i _ => (h i).1, by rw [integral_finsetSum _ fun i _ => (h i).1]; exact Finset.sum_congr rfl fun i _ => (h i).2⟩

/-- **The mean of a product of three linear functions is zero.** -/
theorem wick_three (hS : S.PosSemidef) (a b c : O → ℝ) : Integrable (fun y => lin μ a y * lin μ b y * lin μ c y) (multivariateGaussian (WithLp.toLp 2 μ) S) ∧
    ∫ y, lin μ a y * lin μ b y * lin μ c y ∂multivariateGaussian (WithLp.toLp 2 μ) S = 0 := by
  have h := fun u => (⟨(lin_pow (μ := μ) hS u 3).1, (lin_pow (μ := μ) hS u 3).2.trans (moment_three _)⟩ : _ ∧ _ = (0 : ℝ))
  have h1 := int_mul (1 / 24) (int_sub (int_sub (h (a + b + c)) (h (a + b - c))) (int_sub (h (a - b + c)) (h (a - b - c))))
  have e : (fun y => lin μ a y * lin μ b y * lin μ c y) = fun y => (1 / 24 : ℝ) * (lin μ (a + b + c) y ^ 3 - lin μ (a + b - c) y ^ 3 - (lin μ (a - b + c) y ^ 3 - lin μ (a - b - c) y ^ 3)) := by
    funext y; simp only [lin_add, lin_sub]; ring
  rw [e]
  exact ⟨h1.1, h1.2.trans (by ring)⟩

/-- **The mean of a product of four linear functions** is the sum over the three ways to pair them. -/
theorem wick_four (hS : S.PosSemidef) (a b c d : O → ℝ) : Integrable (fun y => lin μ a y * lin μ b y * lin μ c y * lin μ d y) (multivariateGaussian (WithLp.toLp 2 μ) S) ∧
    ∫ y, lin μ a y * lin μ b y * lin μ c y * lin μ d y ∂multivariateGaussian (WithLp.toLp 2 μ) S =
      (a ⬝ᵥ S *ᵥ b) * (c ⬝ᵥ S *ᵥ d) + (a ⬝ᵥ S *ᵥ c) * (b ⬝ᵥ S *ᵥ d) + (a ⬝ᵥ S *ᵥ d) * (b ⬝ᵥ S *ᵥ c) := by
  have h := fun u => (⟨(lin_pow (μ := μ) hS u 4).1, (lin_pow (μ := μ) hS u 4).2.trans (by rw [moment_four, lin_nonneg hS])⟩ : _ ∧ _ = 3 * (u ⬝ᵥ S *ᵥ u) ^ 2)
  have h1 := int_mul (1 / 192) (int_sub (int_sub (int_sub (h (a + b + c + d)) (h (a + b + c - d))) (int_sub (h (a + b - c + d)) (h (a + b - c - d))))
    (int_sub (int_sub (h (a - b + c + d)) (h (a - b + c - d))) (int_sub (h (a - b - c + d)) (h (a - b - c - d)))))
  have e : (fun y => lin μ a y * lin μ b y * lin μ c y * lin μ d y) = fun y => (1 / 192 : ℝ) * (((lin μ (a + b + c + d) y ^ 4 - lin μ (a + b + c - d) y ^ 4) - (lin μ (a + b - c + d) y ^ 4 - lin μ (a + b - c - d) y ^ 4)) -
      ((lin μ (a - b + c + d) y ^ 4 - lin μ (a - b + c - d) y ^ 4) - (lin μ (a - b - c + d) y ^ 4 - lin μ (a - b - c - d) y ^ 4))) := by
    funext y; simp only [lin_add, lin_sub]; ring
  rw [e]
  refine ⟨h1.1, h1.2.trans ?_⟩
  simp only [mulVec_add, mulVec_sub, add_dotProduct, sub_dotProduct, dotProduct_add, dotProduct_sub]
  rw [symm_form hS a b, symm_form hS a c, symm_form hS a d, symm_form hS b c, symm_form hS b d, symm_form hS c d]
  ring

/-- The mean of a product of two linear functions. -/
theorem wick_two (hS : S.PosSemidef) (a b : O → ℝ) : Integrable (fun y => lin μ a y * lin μ b y) (multivariateGaussian (WithLp.toLp 2 μ) S) ∧
    ∫ y, lin μ a y * lin μ b y ∂multivariateGaussian (WithLp.toLp 2 μ) S = a ⬝ᵥ S *ᵥ b := by
  have h2 : ∀ v : ℝ≥0, ∫ x, x ^ 2 ∂gaussianReal 0 v = v := fun v => by
    have h := variance_id_gaussianReal (μ := 0) (v := v)
    rw [variance_eq_integral measurable_id.aemeasurable] at h
    simpa only [id, integral_id_gaussianReal, sub_zero] using h
  have h := fun u => (⟨(lin_pow (μ := μ) hS u 2).1, (lin_pow (μ := μ) hS u 2).2.trans (by rw [h2, lin_nonneg hS])⟩ : _ ∧ _ = u ⬝ᵥ S *ᵥ u)
  have h1 := int_mul (1 / 4) (int_sub (h (a + b)) (h (a - b)))
  have e : (fun y => lin μ a y * lin μ b y) = fun y => (1 / 4 : ℝ) * (lin μ (a + b) y ^ 2 - lin μ (a - b) y ^ 2) := by
    funext y; simp only [lin_add, lin_sub]; ring
  rw [e]
  refine ⟨h1.1, h1.2.trans ?_⟩
  simp only [mulVec_add, mulVec_sub, add_dotProduct, sub_dotProduct, dotProduct_add, dotProduct_sub]
  rw [symm_form hS a b]; ring

/-! ### Quadratic forms -/

/-- A quadratic form of the centred vector. -/
def quad (μ : O → ℝ) (X : Matrix O O ℝ) (y : EuclideanSpace ℝ O) : ℝ := (y.ofLp - μ) ⬝ᵥ X *ᵥ (y.ofLp - μ)

theorem quad_eq (X : Matrix O O ℝ) (y : EuclideanSpace ℝ O) : quad μ X y = ∑ i, ∑ j, X i j * (lin μ (Pi.single i 1) y * lin μ (Pi.single j 1) y) := by
  simp only [lin, single_dotProduct, one_mul]
  simp only [quad, dotProduct, mulVec, Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

theorem entry (S : Matrix O O ℝ) (i j : O) : Pi.single i 1 ⬝ᵥ S *ᵥ Pi.single j 1 = S i j := by simp

theorem quad_mean (hS : S.PosSemidef) (X : Matrix O O ℝ) : Integrable (quad μ X) (multivariateGaussian (WithLp.toLp 2 μ) S) ∧
    ∫ y, quad μ X y ∂multivariateGaussian (WithLp.toLp 2 μ) S = (X * S).trace := by
  have hs : ∀ i j, S i j = S j i := fun i j => by rw [← entry S i j, ← entry S j i, symm_form hS]
  have h := fun i j => wick_two (μ := μ) hS (Pi.single i 1) (Pi.single j 1)
  have h1 := int_sum Finset.univ fun i => int_sum Finset.univ fun j => int_mul (X i j) (h i j)
  have e : quad μ X = fun y => ∑ i, ∑ j, X i j * (lin μ (Pi.single i 1) y * lin μ (Pi.single j 1) y) := funext (quad_eq X)
  rw [e]
  refine ⟨h1.1, h1.2.trans ?_⟩
  simp only [trace, diag, Matrix.mul_apply]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by rw [entry, hs]

theorem quad_linear (hS : S.PosSemidef) (X : Matrix O O ℝ) (u : O → ℝ) : Integrable (fun y => quad μ X y * lin μ u y) (multivariateGaussian (WithLp.toLp 2 μ) S) ∧
    ∫ y, quad μ X y * lin μ u y ∂multivariateGaussian (WithLp.toLp 2 μ) S = 0 := by
  have h := fun i j => wick_three (μ := μ) hS (Pi.single i 1) (Pi.single j 1) u
  have e : (fun y => quad μ X y * lin μ u y) = fun y => ∑ i, ∑ j, X i j * (lin μ (Pi.single i 1) y * lin μ (Pi.single j 1) y * lin μ u y) := by
    funext y; rw [quad_eq]; simp only [Finset.sum_mul, mul_assoc]
  have h1 := int_sum Finset.univ fun i => int_sum Finset.univ fun j => int_mul (X i j) (h i j)
  rw [e]
  exact ⟨h1.1, h1.2.trans (by simp)⟩

/-- **The mean of the product of two quadratic forms**, the second one symmetric. -/
theorem quad_quad (hS : S.PosSemidef) (X Y : Matrix O O ℝ) (hY : Yᵀ = Y) : Integrable (fun y => quad μ X y * quad μ Y y) (multivariateGaussian (WithLp.toLp 2 μ) S) ∧
    ∫ y, quad μ X y * quad μ Y y ∂multivariateGaussian (WithLp.toLp 2 μ) S = (X * S).trace * (Y * S).trace + 2 * (X * S * Y * S).trace := by
  have hs : ∀ i j, S i j = S j i := fun i j => by rw [← entry S i j, ← entry S j i, symm_form hS]
  have hy : ∀ i j, Y i j = Y j i := fun i j => (congrFun (congrFun hY i) j).symm
  have h := fun i j k l => wick_four (μ := μ) hS (Pi.single i 1) (Pi.single j 1) (Pi.single k 1) (Pi.single l 1)
  have e : (fun y => quad μ X y * quad μ Y y) = fun y => ∑ i, ∑ j, ∑ k, ∑ l, X i j * Y k l * (lin μ (Pi.single i 1) y * lin μ (Pi.single j 1) y * lin μ (Pi.single k 1) y * lin μ (Pi.single l 1) y) := by
    funext y; rw [quad_eq, quad_eq]
    simp only [Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun l _ => by ring
  have h1 := int_sum Finset.univ fun i => int_sum Finset.univ fun j => int_sum Finset.univ fun k => int_sum Finset.univ fun l => int_mul (X i j * Y k l) (h i j k l)
  rw [e]
  refine ⟨h1.1, h1.2.trans ?_⟩
  simp only [entry]
  have t1 : (X * S).trace * (Y * S).trace = ∑ i, ∑ j, ∑ k, ∑ l, X i j * Y k l * (S i j * S k l) := by
    simp only [trace, diag, Matrix.mul_apply, Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun l _ => by rw [hs i j, hs k l]; ring
  have t2 : (X * S * Y * S).trace = ∑ i, ∑ j, ∑ k, ∑ l, X i j * Y k l * (S i l * S j k) := by
    simp only [trace, diag, Matrix.mul_apply, Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_comm]
    conv_rhs => rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun l _ => ?_
    rw [hs i l]; ring
  have t3 : (X * S * Y * S).trace = ∑ i, ∑ j, ∑ k, ∑ l, X i j * Y k l * (S i k * S j l) := by
    rw [t2]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun l _ => by rw [hy l k]
  rw [two_mul, t1]
  nth_rewrite 1 [t3]
  rw [t2]
  simp only [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun l _ => by ring

end Lenticulum.GaussianMoments
