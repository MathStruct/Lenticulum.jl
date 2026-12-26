import Lenticulum.DampingNumbers
import Lenticulum.Eigenvectors
import Lenticulum.VectorLoop
import Mathlib.Analysis.Matrix.Order

/-!
# One edge between variables with several components

For `DampingVector.lean`. The two variables of an edge are taken together: `P` is the matrix of the two cavity precisions, `K` the coupling as a Hermitian matrix, `m` the two means and `V` the two messages of an eigenvector for the
eigenvalue `z`.

* `simultaneous`: a matrix `T` that makes `P` the identity and `K` diagonal.
* `form_convex`, `three_bounds`, `weights`: the matrix `Tᴴ * T` does not commute with the diagonal matrix. It is compared with it through three bounds, in `weights` with the weights of `DampingNumbers.cert`.
* `edge`: the inequality for one edge.
-/

open Matrix
open scoped ComplexOrder MatrixOrder

namespace Lenticulum.DampingEdge

open DampingNumbers

variable {n : Type*} [Fintype n]

/-- The real part of the form of a matrix. -/
def rf (M : Matrix n n ℂ) (x y : n → ℂ) : ℝ := (star x ⬝ᵥ (M *ᵥ y)).re

/-- The squared length of a vector. -/
def len2 (x : n → ℂ) : ℝ := ∑ i, Complex.normSq (x i)

theorem len2_eq (x : n → ℂ) : (star x ⬝ᵥ x).re = len2 x := by
  simp only [dotProduct, Pi.star_apply, Complex.re_sum, len2]
  exact Finset.sum_congr rfl fun i _ => by simp [Complex.normSq_apply]

theorem len2_nonneg (x : n → ℂ) : 0 ≤ len2 x := Finset.sum_nonneg fun _ _ => Complex.normSq_nonneg _

theorem len2_zero {x : n → ℂ} (h : len2 x ≤ 0) : x = 0 := by
  have h1 := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => Complex.normSq_nonneg (x i)).1 (le_antisymm h (len2_nonneg x))
  exact funext fun i => Complex.normSq_eq_zero.1 (h1 i (Finset.mem_univ i))

theorem conj_form {k : Type*} [Fintype k] (T : Matrix n k ℂ) (M : Matrix n n ℂ) (x y : k → ℂ) : star (T *ᵥ x) ⬝ᵥ (M *ᵥ (T *ᵥ y)) = star x ⬝ᵥ ((Tᴴ * M * T) *ᵥ y) := by
  rw [star_mulVec, ← dotProduct_mulVec, mulVec_mulVec, mulVec_mulVec, Matrix.mul_assoc]

/-- The form of a positive matrix is convex; here for three vectors. -/
theorem form_convex {H : Matrix n n ℂ} (hH : ∀ x, 0 ≤ rf H x x) {a b d : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hd : 0 ≤ d) (h : a + b + d = 1) (x y w : n → ℂ) :
    rf H ((a : ℂ) • x + (b : ℂ) • y + (d : ℂ) • w) ((a : ℂ) • x + (b : ℂ) • y + (d : ℂ) • w) ≤ a * rf H x x + b * rf H y y + d * rf H w w := by
  have e : ∀ x y : n → ℂ, rf H (x - y) (x - y) = rf H x x - rf H x y - rf H y x + rf H y y := fun x y => by
    simp only [rf, star_sub, mulVec_sub, sub_dotProduct, dotProduct_sub, Complex.sub_re]; ring
  have e2 : rf H ((a : ℂ) • x + (b : ℂ) • y + (d : ℂ) • w) ((a : ℂ) • x + (b : ℂ) • y + (d : ℂ) • w) =
      a ^ 2 * rf H x x + b ^ 2 * rf H y y + d ^ 2 * rf H w w + a * b * (rf H x y + rf H y x) + a * d * (rf H x w + rf H w x) + b * d * (rf H y w + rf H w y) := by
    simp only [rf, star_add, star_smul, mulVec_add, mulVec_smul, add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, Complex.add_re, smul_eq_mul, Complex.star_def, Complex.conj_ofReal, Complex.re_ofReal_mul]; ring
  have h1 := mul_nonneg (mul_nonneg ha hb) (hH (x - y))
  have h2 := mul_nonneg (mul_nonneg ha hd) (hH (x - w))
  have h3 := mul_nonneg (mul_nonneg hb hd) (hH (y - w))
  rw [e] at h1 h2 h3
  rw [e2]
  obtain rfl : d = 1 - a - b := by linarith
  linarith

variable [DecidableEq n]

theorem simultaneous {P K : Matrix n n ℂ} (hP : P.PosDef) (hK : K.IsHermitian) : ∃ (T : Matrix n n ℂ) (l : n → ℝ), Tᴴ * P * T = 1 ∧ Tᴴ * K * T = diagonal (fun i => (l i : ℂ)) ∧ T * Tᴴ = P⁻¹ := by
  obtain ⟨W, hW⟩ : ∃ W, W = CFC.sqrt P⁻¹ := ⟨_, rfl⟩
  have h1 : W * W = P⁻¹ := by rw [hW]; exact CFC.sqrt_mul_sqrt_self _ (Matrix.nonneg_iff_posSemidef.2 hP.inv.posSemidef)
  have h2 : Wᴴ = W := by rw [hW]; exact (Matrix.nonneg_iff_posSemidef.1 (CFC.sqrt_nonneg P⁻¹)).isHermitian
  have h3 : W * P * W = 1 := by
    have : W * (W * P) = 1 := by rw [← Matrix.mul_assoc, h1, nonsing_inv_mul _ (VectorLoop.det_unit hP)]
    exact mul_eq_one_comm.1 this
  have hS : (W * K * W).IsHermitian := by rw [IsHermitian, conjTranspose_mul, conjTranspose_mul, h2, hK.eq, Matrix.mul_assoc]
  have h4 := CoverSpectrum.vecs_left hS
  have h5 := CoverSpectrum.vecs_right hS
  have h6 := CoverSpectrum.apply_id hS
  rw [CoverSpectrum.apply] at h6
  generalize CoverSpectrum.vecs hS = U at h4 h5 h6
  generalize hS.eigenvalues = l at h6
  refine ⟨W * U, l, ?_, ?_, ?_⟩
  · rw [conjTranspose_mul, h2, show Uᴴ * W * P * (W * U) = Uᴴ * (W * P * W) * U by simp only [Matrix.mul_assoc], h3, Matrix.mul_one, h4]
  · rw [conjTranspose_mul, h2, show Uᴴ * W * K * (W * U) = Uᴴ * (W * K * W) * U by simp only [Matrix.mul_assoc], ← h6]
    simp only [← Matrix.mul_assoc]; rw [h4, Matrix.one_mul, Matrix.mul_assoc, h4, Matrix.mul_one]
  · rw [conjTranspose_mul, h2, show W * U * (Uᴴ * W) = W * (U * Uᴴ) * W by simp only [Matrix.mul_assoc], h5, Matrix.mul_one, h1]

/-- What one edge takes in a direction with the number `l`. -/
noncomputable def taken (c nn ρ l : ℝ) : ℝ := l * (1 / 2 - c) + l ^ 2 - l * (1 - l ^ 2) * ((ρ - l) / (nn - 2 * l * ρ + l ^ 2))

/-- The numbers `l` of the coupling are at most `2 * c`. -/
theorem numbers_le {G : Matrix n n ℂ} {l : n → ℝ} {c : ℝ} (hc : 0 < c) (g2 : ∀ x, rf G x x ≤ 2 * len2 x) (g3 : ∀ x, |∑ i, l i * Complex.normSq (x i)| ≤ c * rf G x x) (i : n) : |l i| ≤ 2 * c := by
  have h1 := g3 (Pi.single i 1)
  have h2 := g2 (Pi.single i 1)
  have e1 : ∑ j, l j * Complex.normSq ((Pi.single i 1 : n → ℂ) j) = l i := by
    rw [Finset.sum_eq_single i (fun j _ hj => by rw [Pi.single_eq_of_ne hj, map_zero, mul_zero]) (by simp), Pi.single_eq_same, map_one, mul_one]
  have e2 : len2 (Pi.single i 1 : n → ℂ) = 1 := by
    rw [len2, Finset.sum_eq_single i (fun j _ hj => by rw [Pi.single_eq_of_ne hj, map_zero]) (by simp), Pi.single_eq_same, map_one]
  rw [e1] at h1; rw [e2] at h2
  nlinarith

omit [DecidableEq n] in
/-- **Three bounds together**: `G` need not commute with the diagonal matrix of the numbers `l = -(c * σ)`. It is at least one, at least `σ` and `-σ`, and at most two. Three weights `a`, `b`, `d` that do not depend on the
coordinate give a bound by a diagonal matrix. -/
theorem three_bounds {G : Matrix n n ℂ} {l σ k : n → ℝ} {c m a b d : ℝ} (hc : 0 < c) (hm : 0 < m) (hσ1 : ∀ i, l i = -(c * σ i)) (g1 : ∀ x, len2 x ≤ rf G x x) (g2 : ∀ x, rf G x x ≤ 2 * len2 x)
    (g3 : ∀ x, |∑ i, l i * Complex.normSq (x i)| ≤ c * rf G x x) (ha : 0 ≤ a) (hb : 0 ≤ b) (hd : 0 ≤ d) (habd : a + b + d = 1)
    (H : ∀ i, 0 < a * (4 - σ i ^ 2) + b * (2 + σ i) + d * (2 - σ i) ∧ m * (4 - σ i ^ 2) ≤ (a * (4 - σ i ^ 2) + b * (2 + σ i) + d * (2 - σ i)) * (m * 2 - k i)) (x : n → ℂ) :
    ∑ i, k i * Complex.normSq (x i) ≤ m * rf G x x := by
  classical
  obtain ⟨B, hB⟩ : ∃ B : n → ℝ, B = fun i => a * (4 - σ i ^ 2) + b * (2 + σ i) + d * (2 - σ i) := ⟨_, rfl⟩
  have B0 : ∀ i, 0 < B i := fun i => by rw [hB]; exact (H i).1
  -- the three vectors
  obtain ⟨y, hy⟩ : ∃ y : (n → ℝ) → n → ℂ, y = fun f i => ((f i / B i : ℝ) : ℂ) * x i := ⟨_, rfl⟩
  have yq : ∀ (f k : n → ℝ), ∑ i, k i * Complex.normSq (y f i) = ∑ i, k i * (f i / B i) ^ 2 * Complex.normSq (x i) := fun f k => Finset.sum_congr rfl fun i _ => by
    rw [hy]; simp only [map_mul, Complex.normSq_ofReal]; ring
  have hx : x = (a : ℂ) • y (fun i => 4 - σ i ^ 2) + (b : ℂ) • y (fun i => 2 + σ i) + (d : ℂ) • y (fun i => 2 - σ i) := by
    funext i
    simp only [hy, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    rw [← mul_assoc, ← mul_assoc, ← mul_assoc, ← add_mul, ← add_mul, ← Complex.ofReal_mul, ← Complex.ofReal_mul, ← Complex.ofReal_mul, ← Complex.ofReal_add, ← Complex.ofReal_add]
    have : a * ((4 - σ i ^ 2) / B i) + b * ((2 + σ i) / B i) + d * ((2 - σ i) / B i) = 1 := by
      rw [← mul_div_assoc, ← mul_div_assoc, ← mul_div_assoc, ← add_div, ← add_div, div_eq_one_iff_eq (B0 i).ne', hB]
    rw [this, Complex.ofReal_one, one_mul]
  have hD : ∀ p, rf ((2 : ℂ) • 1 - G) p p = 2 * len2 p - rf G p p := fun p => by
    rw [rf, sub_mulVec, smul_mulVec, one_mulVec, dotProduct_sub, dotProduct_smul, Complex.sub_re, smul_eq_mul, ← len2_eq, rf]
    simp [Complex.mul_re]
  have hconv := form_convex (H := (2 : ℂ) • 1 - G) (fun p => by rw [hD]; linarith [g2 p]) ha hb hd habd (y fun i => 4 - σ i ^ 2) (y fun i => 2 + σ i) (y fun i => 2 - σ i)
  rw [← hx] at hconv
  simp only [hD] at hconv
  -- a bound for each of them
  have sql : ∀ p : n → ℂ, ∑ i, l i * Complex.normSq (p i) = -(c * ∑ i, σ i * Complex.normSq (p i)) := fun p => by
    rw [Finset.mul_sum, ← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun i _ => by rw [hσ1]; ring
  have b1 : ∀ p : n → ℂ, |∑ i, σ i * Complex.normSq (p i)| ≤ rf G p p := fun p => by
    have := g3 p
    rw [sql, abs_neg, abs_mul, abs_of_pos hc] at this
    exact le_of_mul_le_mul_left this hc
  have d1 : 2 * len2 (y fun i => 4 - σ i ^ 2) - rf G (y fun i => 4 - σ i ^ 2) (y fun i => 4 - σ i ^ 2) ≤ ∑ i, 1 * ((4 - σ i ^ 2) / B i) ^ 2 * Complex.normSq (x i) := by
    rw [← yq]; simp only [one_mul]; have := g1 (y fun i => 4 - σ i ^ 2); rw [len2] at *; linarith
  have d2 : 2 * len2 (y fun i => 2 + σ i) - rf G (y fun i => 2 + σ i) (y fun i => 2 + σ i) ≤ ∑ i, (2 - σ i) * ((2 + σ i) / B i) ^ 2 * Complex.normSq (x i) := by
    rw [← yq]; simp only [sub_mul, Finset.sum_sub_distrib, ← Finset.mul_sum]; have := (abs_le.1 (b1 (y fun i => 2 + σ i))).2; rw [len2]; linarith
  have d3 : 2 * len2 (y fun i => 2 - σ i) - rf G (y fun i => 2 - σ i) (y fun i => 2 - σ i) ≤ ∑ i, (2 + σ i) * ((2 - σ i) / B i) ^ 2 * Complex.normSq (x i) := by
    rw [← yq]; simp only [add_mul, Finset.sum_add_distrib, ← Finset.mul_sum]; have := (abs_le.1 (b1 (y fun i => 2 - σ i))).1; rw [len2]; linarith
  have key : ∀ i, a * (1 * ((4 - σ i ^ 2) / B i) ^ 2 * Complex.normSq (x i)) + b * ((2 - σ i) * ((2 + σ i) / B i) ^ 2 * Complex.normSq (x i)) + d * ((2 + σ i) * ((2 - σ i) / B i) ^ 2 * Complex.normSq (x i)) ≤
      2 * Complex.normSq (x i) - k i * Complex.normSq (x i) / m := fun i => by
    have h1 := (H i).2
    have hBi : B i = a * (4 - σ i ^ 2) + b * (2 + σ i) + d * (2 - σ i) := by rw [hB]
    rw [← hBi] at h1
    have b2 := B0 i
    have e1 : a * (1 * ((4 - σ i ^ 2) / B i) ^ 2 * Complex.normSq (x i)) + b * ((2 - σ i) * ((2 + σ i) / B i) ^ 2 * Complex.normSq (x i)) + d * ((2 + σ i) * ((2 - σ i) / B i) ^ 2 * Complex.normSq (x i)) =
        (4 - σ i ^ 2) / B i * Complex.normSq (x i) := by
      have : (4 - σ i ^ 2) * (a * (4 - σ i ^ 2) + b * (2 + σ i) + d * (2 - σ i)) / B i ^ 2 = (4 - σ i ^ 2) / B i := by rw [← hBi]; field_simp
      refine Eq.trans ?_ (congrArg (fun w => w * Complex.normSq (x i)) this)
      ring
    have h2 : (4 - σ i ^ 2) / B i ≤ (m * 2 - k i) / m := by rw [div_le_div_iff₀ b2 hm]; linarith
    have e3 : 2 * Complex.normSq (x i) - k i * Complex.normSq (x i) / m = (m * 2 - k i) / m * Complex.normSq (x i) := by field_simp
    rw [e1, e3]
    exact mul_le_mul_of_nonneg_right h2 (Complex.normSq_nonneg _)
  have hsum := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => key i
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_div] at hsum
  have m1 := mul_le_mul_of_nonneg_left d1 ha
  have m2 := mul_le_mul_of_nonneg_left d2 hb
  have m3 := mul_le_mul_of_nonneg_left d3 hd
  have hfin : (∑ i, k i * Complex.normSq (x i)) / m ≤ rf G x x := by
    simp only [len2] at hconv m1 m2 m3 ⊢
    linarith
  rw [div_le_iff₀ hm] at hfin
  linarith

/-- **The comparison in coordinates**: `G` need not commute with the diagonal matrix of the numbers `l`. -/
theorem weights {G : Matrix n n ℂ} {l : n → ℝ} {c nn ρ : ℝ} (hc : 0 < c) (hc1 : c ≤ 7 / 20) (r1 : 30 * (1 - ρ) ≤ nn - 2 * ρ + 1) (r2 : nn ≤ 9) (r3 : ρ ^ 2 ≤ nn)
    (g1 : ∀ x, len2 x ≤ rf G x x) (g2 : ∀ x, rf G x x ≤ 2 * len2 x) (g3 : ∀ x, |∑ i, l i * Complex.normSq (x i)| ≤ c * rf G x x) (x : n → ℂ) :
    (∀ i, |l i| ≤ 2 * c) ∧ ∑ i, taken c nn ρ (l i) * Complex.normSq (x i) ≤ c * (1 / 2 + c) * rf G x x := by
  have hl := numbers_le hc g2 g3
  refine ⟨hl, ?_⟩
  by_cases hne : nn = ρ
  · -- the eigenvalue one
    have n1 := (region r1 r2 r3).1
    have hρ : ρ = 1 := by rw [hne] at r3 n1; nlinarith
    have h1 := (abs_le.1 (g3 x)).1
    have e : ∑ i, taken c nn ρ (l i) * Complex.normSq (x i) = -(1 / 2 + c) * ∑ i, l i * Complex.normSq (x i) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      have h2 : 0 < 1 - l i := by linarith [(abs_le.1 (hl i)).2]
      have h3 : (1 - l i) / (1 - 2 * l i * 1 + l i ^ 2) = 1 / (1 - l i) := by
        rw [show 1 - 2 * l i * 1 + l i ^ 2 = (1 - l i) * (1 - l i) by ring]; field_simp
      rw [taken, hne, hρ, h3]
      have h4 : l i * (1 - l i ^ 2) * (1 / (1 - l i)) = l i * (1 + l i) := by field_simp; ring
      rw [h4]; ring
    rw [e]
    have := mul_le_mul_of_nonneg_left h1 (by linarith : 0 ≤ 1 / 2 + c)
    linarith
  obtain ⟨a, b, d, ha, hb, hd, habd, H⟩ := cert hc hc1 r1 r2 r3 hne
  obtain ⟨σ, hσ⟩ : ∃ σ : n → ℝ, σ = fun i => -(l i) / c := ⟨_, rfl⟩
  have hσ1 : ∀ i, l i = -(c * σ i) := fun i => by rw [hσ]; field_simp
  have hσ2 : ∀ i, -2 ≤ σ i ∧ σ i ≤ 2 := fun i => by
    have h1 := abs_le.1 (hl i)
    rw [hσ1] at h1
    constructor <;> nlinarith
  have h := three_bounds (k := fun i => taken c nn ρ (l i) / c) (m := 1 / 2 + c) hc (by linarith) hσ1 g1 g2 g3 ha hb hd habd (fun i => ⟨(H _ (hσ2 i).1 (hσ2 i).2).1, (H _ (hσ2 i).1 (hσ2 i).2).2.2.trans_eq ?_⟩) x
  · have e : ∑ i, taken c nn ρ (l i) / c * Complex.normSq (x i) = (∑ i, taken c nn ρ (l i) * Complex.normSq (x i)) / c := by rw [Finset.sum_div]; exact Finset.sum_congr rfl fun i _ => by ring
    rw [e, div_le_iff₀ hc] at h; linarith
  · congr 1
    rw [taken, hσ1, show ρ - -(c * σ i) = ρ + c * σ i by ring, show nn - 2 * -(c * σ i) * ρ + (-(c * σ i)) ^ 2 = nn + 2 * (c * σ i) * ρ + (c * σ i) ^ 2 by ring]
    generalize (ρ + c * σ i) / (nn + 2 * (c * σ i) * ρ + (c * σ i) ^ 2) = Y
    field_simp; ring

/-- **One edge in coordinates.** There are real numbers `l` (the coupling), and coordinates `x` of `m`, in which the cavity precision is the identity. If no `l i` is the eigenvalue `z`, the messages `V` are a multiple of `x` in
each coordinate. -/
theorem coordinates {P K : Matrix n n ℂ} {z : ℂ} {m V : n → ℂ} (hP : P.PosDef) (hK : K.IsHermitian) (hV : z • V = -((K * P⁻¹) *ᵥ (P *ᵥ m - (K * P⁻¹ * K) *ᵥ m - V))) :
    ∃ (T : Matrix n n ℂ) (l : n → ℝ) (x : n → ℂ), m = T *ᵥ x ∧ (∀ y, rf K (T *ᵥ y) (T *ᵥ y) = ∑ i, l i * Complex.normSq (y i)) ∧ (∀ y, rf P (T *ᵥ y) (T *ᵥ y) = len2 y) ∧ (∀ y, rf (Tᴴ * T) y y = len2 (T *ᵥ y)) ∧
      ((∀ i, z - l i ≠ 0) → (star m ⬝ᵥ ((K * P⁻¹ * K) *ᵥ m + V)).re = ∑ i, (l i ^ 2 - l i * (1 - l i ^ 2) * ((z.re - l i) / (Complex.normSq z - 2 * l i * z.re + l i ^ 2))) * Complex.normSq (x i) ∧ (m = 0 → V = 0)) := by
  obtain ⟨T, l, t1, t2, t3⟩ := simultaneous hP hK
  have t4 : T * (Tᴴ * P) = 1 := by rw [← Matrix.mul_assoc, t3, nonsing_inv_mul _ (VectorLoop.det_unit hP)]
  have t5 : P * T * Tᴴ = 1 := by rw [Matrix.mul_assoc, t3, mul_nonsing_inv _ (VectorLoop.det_unit hP)]
  obtain ⟨x, hx⟩ : ∃ x, x = (Tᴴ * P) *ᵥ m := ⟨_, rfl⟩
  obtain ⟨ζ, hζ⟩ : ∃ ζ, ζ = Tᴴ *ᵥ V := ⟨_, rfl⟩
  have hm : m = T *ᵥ x := by rw [hx, mulVec_mulVec, t4, one_mulVec]
  have hV2 : V = (P * T) *ᵥ ζ := by rw [hζ, mulVec_mulVec, t5, one_mulVec]
  have formK : ∀ y, rf K (T *ᵥ y) (T *ᵥ y) = ∑ i, l i * Complex.normSq (y i) := fun y => by
    rw [rf, conj_form, t2]
    simp only [dotProduct, mulVec_diagonal, Complex.re_sum, Pi.star_apply]
    exact Finset.sum_congr rfl fun i _ => by simp [Complex.normSq_apply]; ring
  have formP : ∀ y, rf P (T *ᵥ y) (T *ᵥ y) = len2 y := fun y => by rw [rf, conj_form, t1, one_mulVec, len2_eq]
  have formG : ∀ y, rf (Tᴴ * T) y y = len2 (T *ᵥ y) := fun y => by
    have := conj_form T 1 y y
    rw [one_mulVec, Matrix.mul_one] at this
    rw [rf, ← this, len2_eq]
  refine ⟨T, l, x, hm, formK, formP, formG, fun hz => ?_⟩
  have hKK : Tᴴ *ᵥ ((K * P⁻¹ * K) *ᵥ m) = fun i => ((l i ^ 2 : ℝ) : ℂ) * x i := by
    rw [hm, mulVec_mulVec, mulVec_mulVec, ← t3, show Tᴴ * (K * (T * Tᴴ) * K) * T = (Tᴴ * K * T) * (Tᴴ * K * T) by simp only [Matrix.mul_assoc], t2, diagonal_mul_diagonal]
    funext i; rw [mulVec_diagonal]; push_cast; ring
  have hcoord : ∀ i, ζ i = -((l i * (1 - l i ^ 2) : ℝ) : ℂ) * (1 / (z - l i)) * x i := fun i => by
    have h1 := congrArg (fun y => (Tᴴ *ᵥ y) i) hV
    rw [mulVec_smul, ← hζ, mulVec_neg, mulVec_mulVec, ← t3, show Tᴴ * (K * (T * Tᴴ)) = (Tᴴ * K * T) * Tᴴ by simp only [Matrix.mul_assoc], t2, ← mulVec_mulVec, t3] at h1
    simp only [mulVec_sub] at h1
    rw [← hζ, hKK, mulVec_mulVec m Tᴴ P, ← hx] at h1
    simp only [Pi.smul_apply, Pi.neg_apply, mulVec_diagonal, Pi.sub_apply, smul_eq_mul] at h1
    have h2 : (z - l i) * ζ i = -((l i * (1 - l i ^ 2) : ℝ) : ℂ) * x i := by push_cast at h1 ⊢; linear_combination h1
    refine mul_left_cancel₀ (hz i) (h2.trans ?_)
    have := hz i
    field_simp
  constructor
  · have h1 : star m ⬝ᵥ ((K * P⁻¹ * K) *ᵥ m + V) = star x ⬝ᵥ (Tᴴ *ᵥ ((K * P⁻¹ * K) *ᵥ m) + ζ) := by
      rw [hζ, ← mulVec_add]; conv_lhs => rw [hm, star_mulVec, ← dotProduct_mulVec]
      rw [← hm]
    rw [h1, hKK]
    simp only [dotProduct, Complex.re_sum, Pi.star_apply, Pi.add_apply]
    refine Finset.sum_congr rfl fun i _ => ?_
    have h2 : (1 / (z - l i)).re = (z.re - l i) / (Complex.normSq z - 2 * l i * z.re + l i ^ 2) := by
      have e : Complex.normSq (z - l i) = Complex.normSq z - 2 * l i * z.re + l i ^ 2 := by
        simp only [Complex.normSq_apply, Complex.sub_re, Complex.sub_im, Complex.ofReal_re, Complex.ofReal_im]; ring
      rw [one_div, Complex.inv_re, e, Complex.sub_re, Complex.ofReal_re]
    rw [hcoord, ← h2]
    have h3 : star (x i) * (((l i ^ 2 : ℝ) : ℂ) * x i + -((l i * (1 - l i ^ 2) : ℝ) : ℂ) * (1 / (z - l i)) * x i) = ((Complex.normSq (x i) : ℝ) : ℂ) * (((l i ^ 2 : ℝ) : ℂ) - ((l i * (1 - l i ^ 2) : ℝ) : ℂ) * (1 / (z - l i))) := by
      rw [Complex.normSq_eq_conj_mul_self, Complex.star_def]; ring
    rw [h3, Complex.re_ofReal_mul, Complex.sub_re, Complex.ofReal_re, Complex.re_ofReal_mul]; ring
  · intro h
    have hx0 : x = 0 := by rw [hx, h, mulVec_zero]
    have : ζ = 0 := funext fun i => by rw [hcoord, hx0, Pi.zero_apply, mul_zero]
    rw [hV2, this, mulVec_zero]

/-- **The inequality for one edge**, for an eigenvalue `z` outside the disc in which the damping `1 / 15` contracts, and with an absolute value of at most three. -/
theorem edge {P K : Matrix n n ℂ} {c : ℝ} {z : ℂ} {m V : n → ℂ} (hc : 0 < c) (hc1 : c ≤ 7 / 20) (hP : P.PosDef) (hK : K.IsHermitian) (p1 : ∀ x, len2 x ≤ 2 * rf P x x) (p2 : ∀ x, rf P x x ≤ len2 x)
    (k1 : ∀ x, |rf K x x| ≤ c * len2 x) (r1 : 30 * (1 - z.re) ≤ Complex.normSq (z - 1)) (r2 : Complex.normSq z ≤ 9) (hV : z • V = -((K * P⁻¹) *ᵥ (P *ᵥ m - (K * P⁻¹ * K) *ᵥ m - V))) :
    (star m ⬝ᵥ ((K * P⁻¹ * K) *ᵥ m + V)).re + (1 / 2 - c) * rf K m m ≤ c * (1 / 2 + c) * len2 m ∧ (m = 0 → V = 0) := by
  obtain ⟨T, l, x, hm, formK, formP, formG, H⟩ := coordinates hP hK hV
  have e0 : Complex.normSq (z - 1) = Complex.normSq z - 2 * z.re + 1 := by simp only [Complex.normSq_apply, Complex.sub_re, Complex.sub_im, Complex.one_re, Complex.one_im]; ring
  rw [e0] at r1
  have r3 : z.re ^ 2 ≤ Complex.normSq z := by rw [Complex.normSq_apply]; nlinarith [sq_nonneg z.im]
  obtain ⟨hl, hw⟩ := weights (G := Tᴴ * T) (l := l) hc hc1 r1 r2 r3 (fun y => by rw [formG]; have := p2 (T *ᵥ y); rwa [formP] at this) (fun y => by rw [formG]; have := p1 (T *ᵥ y); rwa [formP] at this)
      (fun y => by rw [formG, ← formK]; exact k1 _) x
  have hz : ∀ i, z - l i ≠ 0 := fun i h => by
    have h1 : z = (l i : ℂ) := sub_eq_zero.1 h
    have h2 := (region r1 r2 r3).1
    rw [h1, Complex.normSq_ofReal] at h2
    have h3 := abs_le.1 (hl i)
    nlinarith
  obtain ⟨e1, e4⟩ := H hz
  refine ⟨?_, e4⟩
  rw [e1]
  have e2 : rf K m m = ∑ i, l i * Complex.normSq (x i) := by rw [hm, formK]
  have e3 : len2 m = rf (Tᴴ * T) x x := by rw [formG, ← hm]
  rw [e2, e3]
  refine le_trans (le_of_eq ?_) hw
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by rw [taken]; ring

end Lenticulum.DampingEdge
