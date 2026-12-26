import Lenticulum.DampingEdge
import Lenticulum.MeanConvergence

/-!
# The condition for damping, for variables with several components

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `DampingSize.lean`. A graph of Gaussian variables of any dimensions, with the identity as the precision of each variable and a coupling `R i` on
each edge. `c i` is a bound for
the length that `R i` gives to a vector of length one.

* `mixed`: the matrix of the condition.
* `eigen_zero`: an eigenvector of the sweep of the potentials is zero if its eigenvalue lies outside the disc in which the damping `1 / 15` contracts.
* `eigen_three`: every eigenvalue has an absolute value of at most three.
* `damping_vector`: the theorem, with the same numbers as for scalars.
-/

open Matrix Filter Topology
open scoped ComplexOrder MatrixOrder

namespace Lenticulum.DampingVector

open GraphExistence GraphMeans MeanConvergence DampingEdge

/-! ### Lengths -/

section Lengths

variable {n k : Type*} [Fintype n] [Fintype k]

theorem sq_add (x y : n → ℂ) : len2 (x + y) = len2 x + 2 * (star x ⬝ᵥ y).re + len2 y := by
  simp only [len2, dotProduct, Complex.re_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by simp [Complex.normSq_apply]; ring

theorem sq_smul (a : ℝ) (x : n → ℂ) : len2 ((a : ℂ) • x) = a ^ 2 * len2 x := by
  simp only [len2, Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by simp only [Pi.smul_apply, smul_eq_mul, map_mul, Complex.normSq_ofReal]; ring

theorem len2_coe (x : n → ℂ) : star x ⬝ᵥ x = ((len2 x : ℝ) : ℂ) := by
  simp only [dotProduct, len2, Complex.ofReal_sum]
  exact Finset.sum_congr rfl fun i _ => by rw [Complex.normSq_eq_conj_mul_self]; rfl

theorem two_re {e : ℝ} (he : 0 < e) (x y : n → ℂ) : |2 * (star x ⬝ᵥ y).re| ≤ e * len2 x + len2 y / e := by
  have h : ∀ a : ℝ, 0 ≤ a ^ 2 * len2 x + 2 * a * (star x ⬝ᵥ y).re + len2 y := fun a => by
    have h1 := len2_nonneg ((a : ℂ) • x + y)
    rw [sq_add, sq_smul, star_smul, smul_dotProduct, Complex.star_def, Complex.conj_ofReal, smul_eq_mul, Complex.re_ofReal_mul] at h1
    linarith
  have h1 := div_nonneg (h e) he.le
  have h2 := div_nonneg (h (-e)) he.le
  have e1 : (e ^ 2 * len2 x + 2 * e * (star x ⬝ᵥ y).re + len2 y) / e = e * len2 x + 2 * (star x ⬝ᵥ y).re + len2 y / e := by field_simp
  have e2 : ((-e) ^ 2 * len2 x + 2 * -e * (star x ⬝ᵥ y).re + len2 y) / e = e * len2 x - 2 * (star x ⬝ᵥ y).re + len2 y / e := by field_simp; ring
  rw [e1] at h1; rw [e2] at h2
  rw [abs_le]; constructor <;> linarith

theorem re_star (x y : n → ℂ) : (star x ⬝ᵥ y).re = (star y ⬝ᵥ x).re := by
  simp only [dotProduct, Complex.re_sum]
  exact Finset.sum_congr rfl fun i _ => by simp; ring

theorem re_adjoint (M : Matrix n k ℂ) (x : n → ℂ) (y : k → ℂ) : (star y ⬝ᵥ (Mᴴ *ᵥ x)).re = (star x ⬝ᵥ (M *ᵥ y)).re := by
  rw [re_star y (Mᴴ *ᵥ x), star_mulVec, conjTranspose_conjTranspose, ← dotProduct_mulVec]

variable [DecidableEq k] [DecidableEq n]

/-- The length of `M *ᵥ y`, from a bound for `Mᴴ * M`. -/
theorem sq_le {M : Matrix n k ℂ} {c : ℝ} (h : Mᴴ * M ≤ ((c ^ 2 : ℝ) : ℂ) • 1) (y : k → ℂ) : len2 (M *ᵥ y) ≤ c ^ 2 * len2 y := by
  have h1 := (le_iff.1 h).re_dotProduct_nonneg y
  rw [sub_mulVec, smul_mulVec, one_mulVec, dotProduct_sub, dotProduct_smul, smul_eq_mul] at h1
  have h2 := conj_form M 1 y y
  rw [one_mulVec, Matrix.mul_one] at h2
  rw [← h2] at h1
  have h3 : (((c ^ 2 : ℝ) : ℂ) * (star y ⬝ᵥ y) - star (M *ᵥ y) ⬝ᵥ (M *ᵥ y)).re = c ^ 2 * len2 y - len2 (M *ᵥ y) := by rw [Complex.sub_re, Complex.re_ofReal_mul, len2_eq, len2_eq]
  have h4 : 0 ≤ c ^ 2 * len2 y - len2 (M *ᵥ y) := by rw [← h3]; exact h1
  linarith

theorem sq_adjoint {M : Matrix n k ℂ} {c : ℝ} (hc : 0 < c) (h : Mᴴ * M ≤ ((c ^ 2 : ℝ) : ℂ) • 1) (x : n → ℂ) : len2 (Mᴴ *ᵥ x) ≤ c ^ 2 * len2 x := by
  have h1 := (abs_le.1 (two_re (by positivity : 0 < c ^ 2) x (M *ᵥ (Mᴴ *ᵥ x)))).2
  have h2 : (star x ⬝ᵥ (M *ᵥ (Mᴴ *ᵥ x))).re = len2 (Mᴴ *ᵥ x) := by rw [← re_adjoint, len2_eq]
  have h3 : len2 (M *ᵥ (Mᴴ *ᵥ x)) / c ^ 2 ≤ len2 (Mᴴ *ᵥ x) := by rw [div_le_iff₀ (by positivity)]; linarith [sq_le h (Mᴴ *ᵥ x)]
  rw [h2] at h1; linarith

theorem re_edge {M : Matrix n k ℂ} {c : ℝ} (hc : 0 < c) (h : Mᴴ * M ≤ ((c ^ 2 : ℝ) : ℂ) • 1) (x : n → ℂ) (y : k → ℂ) : |2 * (star x ⬝ᵥ (M *ᵥ y)).re| ≤ c * (len2 x + len2 y) := by
  have h1 : len2 (M *ᵥ y) / c ≤ c * len2 y := by rw [div_le_iff₀ hc]; linarith [sq_le h y]
  linarith [two_re hc x (M *ᵥ y)]

/-- The length of a vector. -/
noncomputable def len (x : n → ℂ) : ℝ := ‖WithLp.toLp 2 x‖

omit [DecidableEq n] in
theorem len_sq (x : n → ℂ) : len x ^ 2 = len2 x := by
  rw [len, EuclideanSpace.norm_sq_eq, len2]
  exact Finset.sum_congr rfl fun i _ => (Complex.normSq_eq_norm_sq _).symm

omit [DecidableEq n] in
theorem len_nonneg (x : n → ℂ) : 0 ≤ len x := norm_nonneg _

omit [DecidableEq n] in
theorem len_zero : len (0 : n → ℂ) = 0 := by rw [len, WithLp.toLp_zero, norm_zero]

omit [DecidableEq n] in
theorem len_smul (z : ℂ) (x : n → ℂ) : len (z • x) = ‖z‖ * len x := by rw [len, WithLp.toLp_smul, norm_smul, len]

omit [DecidableEq n] in
theorem len_neg (x : n → ℂ) : len (-x) = len x := by rw [len, WithLp.toLp_neg, norm_neg, len]

omit [DecidableEq n] in
theorem len_add (x y : n → ℂ) : len (x + y) ≤ len x + len y := by rw [len, WithLp.toLp_add]; exact norm_add_le _ _

omit [DecidableEq n] in
theorem len_sum {ι : Type*} (u : Finset ι) (f : ι → n → ℂ) : len (∑ i ∈ u, f i) ≤ ∑ i ∈ u, len (f i) := by
  classical
  induction u using Finset.induction_on with
  | empty => simp [len_zero]
  | insert a u ha ih => rw [Finset.sum_insert ha, Finset.sum_insert ha]; exact (len_add _ _).trans (by linarith)

omit [DecidableEq n] [DecidableEq k] in
theorem len_le {c : ℝ} (hc : 0 ≤ c) {x : n → ℂ} {y : k → ℂ} (h : len2 x ≤ c ^ 2 * len2 y) : len x ≤ c * len y := by
  refine le_of_sq_le_sq ?_ (mul_nonneg hc (len_nonneg y))
  rw [mul_pow, len_sq, len_sq]; exact h

/-- The inverse of a matrix that is at least `p` divides lengths by at least `p`. -/
theorem len_inv {P : Matrix n n ℂ} (hP : P.PosDef) {p : ℝ} (hp : 0 < p) (h : ∀ x, p * len2 x ≤ rf P x x) (x : n → ℂ) : len (P⁻¹ *ᵥ x) ≤ len x / p := by
  have h1 := h (P⁻¹ *ᵥ x)
  rw [rf, mulVec_mulVec, mul_nonsing_inv _ (VectorLoop.det_unit hP), one_mulVec] at h1
  have h2 := (abs_le.1 (two_re hp (P⁻¹ *ᵥ x) x)).2
  have h3 : len2 (P⁻¹ *ᵥ x) ≤ (1 / p) ^ 2 * len2 x := by
    have h4 : p * len2 (P⁻¹ *ᵥ x) ≤ len2 x / p := by linarith
    have h5 : (1 / p) ^ 2 * len2 x = len2 x / p / p := by field_simp
    rw [h5, le_div_iff₀ hp]; linarith
  have := len_le (by positivity) h3
  rwa [one_div_mul_eq_div] at this

end Lengths

/-! ### Sums over the ends of the edges -/

section Graph

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I}

/-- The sum of a number of each edge over the ends of edges at `v`. -/
def around (s t : ι → I) (f : ι → ℝ) (v : I) : ℝ := ∑ i, ((if s i = v then f i else 0) + if t i = v then f i else 0)

omit [DecidableEq ι] in
theorem around_sum (f : ι → ℝ) (g : I → ℝ) : ∑ v, around s t f v * g v = ∑ i, f i * (g (s i) + g (t i)) := by
  simp only [around, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]; ring

omit [Fintype I] [DecidableEq ι] in
theorem around_ge {f : ι → ℝ} (hf : ∀ i, 0 ≤ f i) (i : ι) : f i ≤ around s t f (s i) ∧ f i ≤ around s t f (t i) := by
  have h : ∀ v j, 0 ≤ (if s j = v then f j else 0) + if t j = v then f j else 0 := fun v j => add_nonneg (by split_ifs <;> simp [hf]) (by split_ifs <;> simp [hf])
  constructor
  · refine le_trans ?_ (Finset.single_le_sum (fun j _ => h (s i) j) (Finset.mem_univ i))
    rw [ite_eq_left rfl]; have : 0 ≤ if t i = s i then f i else 0 := by split_ifs <;> simp [hf]
    linarith
  · refine le_trans ?_ (Finset.single_le_sum (fun j _ => h (t i) j) (Finset.mem_univ i))
    rw [ite_eq_left (rfl : t i = t i)]; have : 0 ≤ if s i = t i then f i else 0 := by split_ifs <;> simp [hf]
    linarith

omit [DecidableEq ι] [∀ v, DecidableEq (m v)] in
theorem load_sum (ν : Potentials m s t) (μ : ∀ v, m v → ℂ) : ∑ v, (star (μ v) ⬝ᵥ loadPot ν v).re = ∑ i, ((star (μ (s i)) ⬝ᵥ ν.1 i).re + (star (μ (t i)) ⬝ᵥ ν.2 i).re) := by
  have h : ∀ (u : I) (w : m u → ℂ), ∑ v, (star (μ v) ⬝ᵥ (Pi.single u w : ∀ v, m v → ℂ) v).re = (star (μ u) ⬝ᵥ w).re := fun u w => by
    rw [Finset.sum_eq_single u (fun v _ hv => by rw [Pi.single_eq_of_ne hv, dotProduct_zero, Complex.zero_re]) (by simp), Pi.single_eq_same]
  simp only [loadPot, dotProduct_sum, Complex.re_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [dotProduct_add, Complex.add_re, Finset.sum_add_distrib, h]

omit [DecidableEq ι] in
/-- The form of the joint precision. -/
theorem whole_form (S : ∀ v, Matrix (m v) (m v) ℂ) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (μ : ∀ v, m v → ℂ) :
    rf (whole s t S R) (fun z => μ z.1 z.2) (fun z => μ z.1 z.2) = ∑ v, rf (S v) (μ v) (μ v) + ∑ i, 2 * (star (μ (s i)) ⬝ᵥ (R i *ᵥ μ (t i))).re := by
  have h1 : whole s t S R *ᵥ (fun z => μ z.1 z.2) = fun z => (S z.1 *ᵥ μ z.1 + loadPot (m := m) (s := s) (t := t) (fun i => R i *ᵥ μ (t i), fun i => (R i)ᴴ *ᵥ μ (s i)) z.1) z.2 := by
    funext ⟨v, a⟩
    rw [whole_mulVec, Pi.add_apply, loadPot, Finset.sum_apply]; rfl
  have h2 := load_sum (m := m) (s := s) (t := t) (fun i => R i *ᵥ μ (t i), fun i => (R i)ᴴ *ᵥ μ (s i)) μ
  rw [rf, h1, dotProduct, Fintype.sum_sigma, Complex.re_sum]
  have h3 : ∀ v, (∑ a, (star fun z : Σ v, m v => μ z.1 z.2) ⟨v, a⟩ * (S v *ᵥ μ v + loadPot (m := m) (s := s) (t := t) (fun i => R i *ᵥ μ (t i), fun i => (R i)ᴴ *ᵥ μ (s i)) v) a).re =
      rf (S v) (μ v) (μ v) + (star (μ v) ⬝ᵥ loadPot (m := m) (s := s) (t := t) (fun i => R i *ᵥ μ (t i), fun i => (R i)ᴴ *ᵥ μ (s i)) v).re := fun v => by
    rw [rf, ← Complex.add_re, ← dotProduct_add]; rfl
  refine (Finset.sum_congr rfl fun v _ => h3 v).trans ?_
  rw [Finset.sum_add_distrib, h2]
  congr 1
  exact Finset.sum_congr rfl fun i _ => by simp only [re_adjoint]; ring

/-! ### The condition -/

/-- The precisions of the variables: the identity. -/
abbrev ones (m : I → Type*) [∀ v, DecidableEq (m v)] (v : I) : Matrix (m v) (m v) ℂ := 1

/-- **The matrix of the condition**: `1 - ∑ c (1 + 2 c) / 2` times the identity for each variable, the sum over its edges, and `(1 - 2 c) / 2` times the coupling for each edge. -/
noncomputable def mixed (s t : ι → I) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (c : ι → ℝ) : Matrix (Σ v, m v) (Σ v, m v) ℂ :=
  whole s t (fun v => ((1 - around s t (fun i => c i * (1 / 2 + c i)) v : ℝ) : ℂ) • 1) fun i => ((1 / 2 - c i : ℝ) : ℂ) • R i

variable {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {c : ι → ℝ}

omit [DecidableEq ι] in
theorem mixed_form (μ : ∀ v, m v → ℂ) : rf (mixed s t R c) (fun z => μ z.1 z.2) (fun z => μ z.1 z.2) =
    ∑ v, len2 (μ v) - ∑ i, c i * (1 / 2 + c i) * (len2 (μ (s i)) + len2 (μ (t i))) + ∑ i, 2 * ((1 / 2 - c i) * (star (μ (s i)) ⬝ᵥ (R i *ᵥ μ (t i))).re) := by
  rw [mixed, whole_form, ← around_sum (fun i => c i * (1 / 2 + c i)) fun v => len2 (μ v), ← Finset.sum_sub_distrib]
  congr 1
  · refine Finset.sum_congr rfl fun v _ => ?_
    rw [rf, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul, Complex.re_ofReal_mul, len2_eq]; ring
  · refine Finset.sum_congr rfl fun i _ => ?_
    rw [smul_mulVec, dotProduct_smul, smul_eq_mul, Complex.re_ofReal_mul]

omit [DecidableEq ι] in
theorem mixed_pos (hM : (mixed s t R c).PosDef) {μ : ∀ v, m v → ℂ} (h : rf (mixed s t R c) (fun z => μ z.1 z.2) (fun z => μ z.1 z.2) ≤ 0) : μ = 0 := by
  by_contra h1
  have h2 : (fun z : Σ v, m v => μ z.1 z.2) ≠ 0 := fun h3 => h1 (funext fun v => funext fun a => congrFun h3 ⟨v, a⟩)
  have h3 := (Complex.lt_def.1 (hM.dotProduct_mulVec_pos h2)).1
  exact absurd h (not_le.2 h3)

omit [Fintype I] [DecidableEq ι] in
theorem whole_hermitian (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) : (whole s t (ones m) R).IsHermitian := by
  have h1 : (blockDiagonal' (ones m)).IsHermitian := by rw [IsHermitian, blockDiagonal'_conjTranspose]; congr 1; funext v; exact conjTranspose_one
  have h2 : ∀ M : Matrix (Σ v, m v) (Σ v, m v) ℂ, (M + Mᴴ).IsHermitian := fun M => by rw [IsHermitian, conjTranspose_add, conjTranspose_conjTranspose, add_comm]
  rw [whole]
  refine h1.add ?_
  rw [IsHermitian, conjTranspose_sum]
  exact Finset.sum_congr rfl fun i _ => (h2 _).eq

omit [DecidableEq ι] in
/-- The joint precision is positive definite. -/
theorem whole_pos (hc0 : ∀ i, 0 < c i) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (hM : (mixed s t R c).PosDef) : (whole s t (ones m) R).PosDef := by
  have hH := whole_hermitian R
  refine PosDef.of_dotProduct_mulVec_pos hH fun y hy => ?_
  have h1 : 0 < rf (whole s t (ones m) R) y y := by
    obtain ⟨μ, hμ⟩ : ∃ μ : ∀ v, m v → ℂ, μ = fun v a => y ⟨v, a⟩ := ⟨_, rfl⟩
    have hy2 : y = fun z => μ z.1 z.2 := by rw [hμ]
    have h2 : 0 < rf (mixed s t R c) (fun z => μ z.1 z.2) (fun z => μ z.1 z.2) := by
      by_contra h3
      exact hy (by rw [hy2, mixed_pos hM (not_lt.1 h3)]; rfl)
    rw [hy2, whole_form]
    rw [mixed_form] at h2
    have h3 : ∑ i, -(c i * (1 / 2 + c i) * (len2 (μ (s i)) + len2 (μ (t i)))) + ∑ i, 2 * ((1 / 2 - c i) * (star (μ (s i)) ⬝ᵥ (R i *ᵥ μ (t i))).re) ≤ ∑ i, 2 * (star (μ (s i)) ⬝ᵥ (R i *ᵥ μ (t i))).re := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun i _ => ?_
      have h4 := (abs_le.1 (re_edge (hc0 i) (hR i) (μ (s i)) (μ (t i)))).1
      nlinarith [mul_le_mul_of_nonneg_left h4 (by linarith [hc0 i] : 0 ≤ 1 / 2 + c i)]
    have h4 : ∀ v, rf (ones m v) (μ v) (μ v) = len2 (μ v) := fun v => by rw [rf, one_mulVec, len2_eq]
    simp only [h4]
    rw [Finset.sum_neg_distrib] at h3
    linarith
  have h2 := hH.im_star_dotProduct_mulVec_self y
  exact Complex.lt_def.2 ⟨h1, h2.symm⟩

/-! ### The fixed point of the precisions -/

omit [Fintype I] [∀ v, Fintype (m v)] [DecidableEq ι] in
theorem load_const (f : ι → ℝ) (v : I) : load (m := m) (s := s) (t := t) (fun i => ((f i : ℝ) : ℂ) • 1, fun i => ((f i : ℝ) : ℂ) • 1) v = ((around s t f v : ℝ) : ℂ) • 1 := by
  have h : ∀ (u : I) (a : ℝ), (Pi.single u ((a : ℂ) • 1) : ∀ v, Matrix (m v) (m v) ℂ) v = ((if u = v then a else 0 : ℝ) : ℂ) • 1 := fun u a => by
    by_cases h : u = v
    · subst h; rw [Pi.single_eq_same, ite_eq_left rfl]
    · rw [Pi.single_eq_of_ne (Ne.symm h), ite_eq_right h, Complex.ofReal_zero, zero_smul]
  rw [load, Finset.sum_apply, around, Complex.ofReal_sum, Finset.sum_smul]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Pi.add_apply, h, h, Complex.ofReal_add, add_smul]

/-- A multiple of the identity below a matrix, as an inequality of forms. -/
theorem form_ge {n : Type*} [Fintype n] [DecidableEq n] {P : Matrix n n ℂ} {p : ℝ} (h : (p : ℂ) • 1 ≤ P) (x : n → ℂ) : p * len2 x ≤ rf P x x := by
  have h1 : 0 ≤ rf (P - (p : ℂ) • 1) x x := (le_iff.1 h).re_dotProduct_nonneg x
  rw [rf, sub_mulVec, smul_mulVec, one_mulVec, dotProduct_sub, dotProduct_smul, smul_eq_mul, Complex.sub_re, Complex.re_ofReal_mul, len2_eq] at h1
  rw [rf]; linarith

theorem form_le {n : Type*} [Fintype n] [DecidableEq n] {P : Matrix n n ℂ} (h : P ≤ 1) (x : n → ℂ) : rf P x x ≤ len2 x := by
  have h1 : 0 ≤ rf (1 - P) x x := (le_iff.1 h).re_dotProduct_nonneg x
  rw [rf, sub_mulVec, one_mulVec, dotProduct_sub, Complex.sub_re, len2_eq] at h1
  rw [rf]; linarith

theorem smul_one_le {n : Type*} [Fintype n] [DecidableEq n] {a b : ℝ} (h : a ≤ b) : (a : ℂ) • (1 : Matrix n n ℂ) ≤ (b : ℂ) • 1 := by
  rw [← sub_nonneg, ← sub_smul, ← Complex.ofReal_sub]
  exact smul_nonneg (by exact_mod_cast sub_nonneg.2 h) (Matrix.nonneg_iff_posSemidef.2 PosSemidef.one)

theorem smul_one_pos {n : Type*} [Fintype n] [DecidableEq n] {a : ℝ} (h : 0 < a) : ((a : ℂ) • (1 : Matrix n n ℂ)).PosDef := PosDef.one.smul (by exact_mod_cast h)

/-- One step, from cavity precisions of at least one half. -/
theorem step_le {n k : Type*} [Fintype n] [DecidableEq n] [Fintype k] [DecidableEq k] {M : Matrix n k ℂ} {c : ℝ} (hM : ∀ x, len2 (Mᴴ *ᵥ x) ≤ c ^ 2 * len2 x) {P : Matrix k k ℂ} (hP : ((1 / 2 : ℝ) : ℂ) • 1 ≤ P) :
    M * P⁻¹ * Mᴴ ≤ ((2 * c ^ 2 : ℝ) : ℂ) • 1 := by
  refine (conj_inv_le (smul_one_pos (by norm_num : (0 : ℝ) < 1 / 2)) hP M).trans ?_
  have e : ((((1 / 2 : ℝ) : ℂ) • 1 : Matrix k k ℂ))⁻¹ = (2 : ℂ) • 1 := by
    refine inv_eq_right_inv ?_
    rw [smul_mul_smul_comm, Matrix.mul_one]; norm_num
  rw [e, le_iff]
  refine PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun x => ?_
  · refine IsHermitian.sub ?_ ?_
    · rw [IsHermitian, conjTranspose_smul, conjTranspose_one, Complex.star_def, Complex.conj_ofReal]
    · rw [IsHermitian]; simp
  · have h1 : star x ⬝ᵥ ((((2 * c ^ 2 : ℝ) : ℂ) • (1 : Matrix n n ℂ) - M * ((2 : ℂ) • (1 : Matrix k k ℂ)) * Mᴴ) *ᵥ x) = ((2 * c ^ 2 * len2 x - 2 * len2 (Mᴴ *ᵥ x) : ℝ) : ℂ) := by
      have h3 : star x ⬝ᵥ ((M * Mᴴ) *ᵥ x) = ((len2 (Mᴴ *ᵥ x) : ℝ) : ℂ) := by
        have := conj_form Mᴴ 1 x x
        rw [one_mulVec, Matrix.mul_one, conjTranspose_conjTranspose] at this
        rw [← this, len2_coe]
      rw [sub_mulVec, smul_mulVec, one_mulVec, dotProduct_sub, dotProduct_smul, len2_coe, Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul, smul_mulVec, dotProduct_smul, h3]
      push_cast; simp only [smul_eq_mul]
    rw [h1]
    exact_mod_cast (by linarith [hM x] : 0 ≤ 2 * c ^ 2 * len2 x - 2 * len2 (Mᴴ *ᵥ x))

/-- The bounds of the cavity precisions at the two ends of each edge. -/
structure Bounds (s t : ι → I) (c : ι → ℝ) (x : Messages m s t) : Prop where
  start : ∀ i, ((1 - 2 * (around s t (fun j => c j ^ 2) (s i) - c i ^ 2) : ℝ) : ℂ) • 1 ≤ atStart (ones m) x i
  finish : ∀ i, ((1 - 2 * (around s t (fun j => c j ^ 2) (t i) - c i ^ 2) : ℝ) : ℂ) • 1 ≤ atEnd (ones m) x i
  start_le : ∀ i, atStart (ones m) x i ≤ 1
  finish_le : ∀ i, atEnd (ones m) x i ≤ 1

omit [Fintype I] [DecidableEq ι] in
theorem precisions (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 7 / 20) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (h1 : ∀ i, around s t (fun j => c j ^ 2) (s i) - c i ^ 2 ≤ 1 / 4)
    (h2 : ∀ i, around s t (fun j => c j ^ 2) (t i) - c i ^ 2 ≤ 1 / 4) :
    ∃ x, Tendsto (fun k => (next (ones m) R)^[k] 0) atTop (𝓝 x) ∧ next (ones m) R x = x ∧ 0 ≤ x ∧ (∀ v, (ones m v - load x v).PosDef) ∧ Bounds s t c x := by
  obtain ⟨y, hy⟩ : ∃ y : Messages m s t, y = (fun i => ((2 * c i ^ 2 : ℝ) : ℂ) • 1, fun i => ((2 * c i ^ 2 : ℝ) : ℂ) • 1) := ⟨_, rfl⟩
  have hl : ∀ v, load y v = ((2 * around s t (fun j => c j ^ 2) v : ℝ) : ℂ) • 1 := fun v => by
    rw [hy, load_const (fun i => 2 * c i ^ 2)]; congr 2
    simp only [around, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by split_ifs <;> ring
  have h0 : 0 ≤ y := by
    have : ∀ (i : ι) (n : Type _) [Fintype n] [DecidableEq n], (0 : Matrix n n ℂ) ≤ ((2 * c i ^ 2 : ℝ) : ℂ) • 1 := fun i n _ _ => Matrix.nonneg_iff_posSemidef.2 (smul_one_pos (by have := hc0 i; positivity)).posSemidef
    rw [hy]; exact ⟨fun i => this i _, fun i => this i _⟩
  have hs : ∀ i, atStart (ones m) y i = ((1 - 2 * (around s t (fun j => c j ^ 2) (s i) - c i ^ 2) : ℝ) : ℂ) • 1 := fun i => by
    rw [atStart, hl, hy]; simp only [ones]; push_cast; module
  have he : ∀ i, atEnd (ones m) y i = ((1 - 2 * (around s t (fun j => c j ^ 2) (t i) - c i ^ 2) : ℝ) : ℂ) • 1 := fun i => by
    rw [atEnd, hl, hy]; simp only [ones]; push_cast; module
  have hsmall : ∀ v, around s t (fun j => c j ^ 2) v < 1 / 2 := fun v => by
    have h4 : ∀ i, c i ^ 2 ≤ 49 / 400 := fun i => by nlinarith [hc0 i, hc i]
    by_cases h : ∃ i, s i = v ∨ t i = v
    · obtain ⟨i, rfl | rfl⟩ := h
      · linarith [h1 i, h4 i]
      · linarith [h2 i, h4 i]
    · push Not at h
      rw [around, Finset.sum_eq_zero fun i _ => by rw [ite_eq_right (h i).1, ite_eq_right (h i).2, add_zero]]; norm_num
  have hU : Upper (ones m) R y := by
    refine ⟨h0, fun v => ?_, ?_⟩
    · have e : ones m v - load y v = ((1 - 2 * around s t (fun j => c j ^ 2) v : ℝ) : ℂ) • 1 := by rw [hl]; simp only [ones]; push_cast; module
      rw [e]; exact smul_one_pos (by linarith [hsmall v])
    · refine ⟨fun i => ?_, fun i => ?_⟩
      · have := step_le (P := atEnd (ones m) y i) (fun x => sq_adjoint (hc0 i) (hR i) x) (by rw [he]; exact smul_one_le (by linarith [h2 i]))
        change R i * (atEnd (ones m) y i)⁻¹ * (R i)ᴴ ≤ y.1 i
        rw [hy] at this ⊢; exact this
      · have := step_le (M := (R i)ᴴ) (P := atStart (ones m) y i) (fun x => by rw [conjTranspose_conjTranspose]; exact sq_le (hR i) x) (by rw [hs]; exact smul_one_le (by linarith [h1 i]))
        rw [conjTranspose_conjTranspose] at this
        change (R i)ᴴ * (atStart (ones m) y i)⁻¹ * R i ≤ y.2 i
        rw [hy] at this ⊢; exact this
  obtain ⟨x, a1, a2, a3, a4, a5⟩ := messages_converge hU
  have a6 := a5 y hU
  refine ⟨x, a1, a2, a3, a4, ⟨fun i => ?_, fun i => ?_, fun i => ?_, fun i => ?_⟩⟩
  · rw [← hs]; exact (cavity_anti a6 i).1
  · rw [← he]; exact (cavity_anti a6 i).2
  · rw [atStart, sub_add]; exact sub_le_self _ (sub_nonneg.2 (le_load a3 i).1)
  · rw [atEnd, sub_add]; exact sub_le_self _ (sub_nonneg.2 (le_load a3 i).2)

/-! ### The eigenvalues -/

/-- **An inequality for one edge** with the numbers `p` and `q`: for every cavity precision `P` between one half and one, every coupling `K` of size at most `c`, and all messages `V` with the eigenvalue `z` and means `m`.
`DampingEdge.edge` is the case
`p = 1 / 2 - c` and `q = c * (1 / 2 + c)`. -/
def EdgeBound (n : Type*) [Fintype n] [DecidableEq n] (c : ℝ) (z : ℂ) (p q : ℝ) : Prop :=
  ∀ (P K : Matrix n n ℂ) (m V : n → ℂ), P.PosDef → K.IsHermitian → (∀ x, len2 x ≤ 2 * rf P x x) → (∀ x, rf P x x ≤ len2 x) → (∀ x, |rf K x x| ≤ c * len2 x) → z • V = -((K * P⁻¹) *ᵥ (P *ᵥ m - (K * P⁻¹ * K) *ᵥ m - V)) →
    (star m ⬝ᵥ ((K * P⁻¹ * K) *ᵥ m + V)).re + p * rf K m m ≤ q * len2 m ∧ (m = 0 → V = 0)

/-- An inequality for one edge, for the two ends of an edge of the graph. -/
theorem edge_graph {n k : Type*} [Fintype n] [DecidableEq n] [Fintype k] [DecidableEq k] {A : Matrix n n ℂ} {B : Matrix k k ℂ} {M : Matrix n k ℂ} {c p q : ℝ} {z : ℂ} {a α : n → ℂ} {b β : k → ℂ} (hc : 0 < c) (H0 : EdgeBound (n ⊕ k) c z p q)
    (hA : A.PosDef) (hB : B.PosDef) (hM : Mᴴ * M ≤ ((c ^ 2 : ℝ) : ℂ) • 1) (a1 : ∀ x, 1 / 2 * len2 x ≤ rf A x x) (a2 : ∀ x, rf A x x ≤ len2 x) (b1 : ∀ x, 1 / 2 * len2 x ≤ rf B x x) (b2 : ∀ x, rf B x x ≤ len2 x)
    (h1 : z • α = -((M * B⁻¹) *ᵥ (B *ᵥ b - (Mᴴ * A⁻¹ * M) *ᵥ b - β))) (h2 : z • β = -((Mᴴ * A⁻¹) *ᵥ (A *ᵥ a - (M * B⁻¹ * Mᴴ) *ᵥ a - α))) :
    (star a ⬝ᵥ ((M * B⁻¹ * Mᴴ) *ᵥ a + α)).re + (star b ⬝ᵥ ((Mᴴ * A⁻¹ * M) *ᵥ b + β)).re + 2 * (p * (star a ⬝ᵥ (M *ᵥ b)).re) ≤ q * (len2 a + len2 b) ∧ (a = 0 → b = 0 → α = 0 ∧ β = 0) := by
  obtain ⟨P, hP⟩ : ∃ P : Matrix (n ⊕ k) (n ⊕ k) ℂ, P = fromBlocks A 0 0 B := ⟨_, rfl⟩
  obtain ⟨K, hK⟩ : ∃ K : Matrix (n ⊕ k) (n ⊕ k) ℂ, K = fromBlocks 0 M Mᴴ 0 := ⟨_, rfl⟩
  have sqs : ∀ (x : n → ℂ) (y : k → ℂ), len2 (Sum.elim x y) = len2 x + len2 y := fun x y => by simp [len2, Fintype.sum_sum_type]
  have dots : ∀ (x x' : n → ℂ) (y y' : k → ℂ), (star (Sum.elim x y) ⬝ᵥ Sum.elim x' y').re = (star x ⬝ᵥ x').re + (star y ⬝ᵥ y').re := fun x x' y y' => by simp [dotProduct, Fintype.sum_sum_type]
  have split : ∀ x : n ⊕ k → ℂ, x = Sum.elim (x ∘ Sum.inl) (x ∘ Sum.inr) := fun x => (Sum.elim_comp_inl_inr x).symm
  have formP : ∀ x y, rf P (Sum.elim x y) (Sum.elim x y) = rf A x x + rf B y y := fun x y => by
    rw [rf, hP, fromBlocks_mulVec]; simp only [Sum.elim_comp_inl, Sum.elim_comp_inr, zero_mulVec, add_zero, zero_add]; rw [dots]; rfl
  have formK : ∀ x y, rf K (Sum.elim x y) (Sum.elim x y) = 2 * (star x ⬝ᵥ (M *ᵥ y)).re := fun x y => by
    rw [rf, hK, fromBlocks_mulVec]; simp only [Sum.elim_comp_inl, Sum.elim_comp_inr, zero_mulVec, add_zero, zero_add]; rw [dots, re_adjoint]; ring
  have hPd : P.PosDef := by
    have hH : P.IsHermitian := by rw [hP]; exact IsHermitian.fromBlocks hA.isHermitian (by simp) hB.isHermitian
    refine PosDef.of_dotProduct_mulVec_pos hH fun x hx => Complex.lt_def.2 ⟨?_, (hH.im_star_dotProduct_mulVec_self x).symm⟩
    have h3 : rf P x x = rf A (x ∘ Sum.inl) (x ∘ Sum.inl) + rf B (x ∘ Sum.inr) (x ∘ Sum.inr) := by conv_lhs => rw [split x, formP]
    have h4 : 0 < len2 x := lt_of_le_of_ne (len2_nonneg x) fun h => hx (len2_zero h.symm.le)
    have h5 : len2 x = len2 (x ∘ Sum.inl) + len2 (x ∘ Sum.inr) := by conv_lhs => rw [split x, sqs]
    change 0 < rf P x x
    rw [h3]; linarith [a1 (x ∘ Sum.inl), b1 (x ∘ Sum.inr)]
  have hinv : P⁻¹ = fromBlocks A⁻¹ 0 0 B⁻¹ := by
    refine inv_eq_right_inv ?_
    rw [hP, fromBlocks_multiply]; simp [mul_nonsing_inv _ (VectorLoop.det_unit hA), mul_nonsing_inv _ (VectorLoop.det_unit hB)]
  have hKP : K * P⁻¹ = fromBlocks 0 (M * B⁻¹) (Mᴴ * A⁻¹) 0 := by rw [hinv, hK, fromBlocks_multiply]; simp
  have hKPK : K * P⁻¹ * K = fromBlocks (M * B⁻¹ * Mᴴ) 0 0 (Mᴴ * A⁻¹ * M) := by rw [hKP, hK, fromBlocks_multiply]; simp
  have H := H0 P K (Sum.elim a b) (Sum.elim α β) hPd (by rw [hK]; exact IsHermitian.fromBlocks (by simp) rfl (by simp))
    (fun x => by rw [split x, formP, sqs]; linarith [a1 (x ∘ Sum.inl), b1 (x ∘ Sum.inr)]) (fun x => by rw [split x, formP, sqs]; linarith [a2 (x ∘ Sum.inl), b2 (x ∘ Sum.inr)])
    (fun x => by rw [split x, formK, sqs]; exact re_edge hc hM _ _) (by
      rw [hKPK, hKP, hP, fromBlocks_mulVec, fromBlocks_mulVec _ _ _ _ (Sum.elim a b), fromBlocks_mulVec _ _ _ _ (Sum.elim a b)]
      simp only [Sum.elim_comp_inl, Sum.elim_comp_inr, zero_mulVec, add_zero, zero_add]
      have e : (Sum.elim (A *ᵥ a) (B *ᵥ b) - Sum.elim ((M * B⁻¹ * Mᴴ) *ᵥ a) ((Mᴴ * A⁻¹ * M) *ᵥ b) - Sum.elim α β : n ⊕ k → ℂ) = Sum.elim (A *ᵥ a - (M * B⁻¹ * Mᴴ) *ᵥ a - α) (B *ᵥ b - (Mᴴ * A⁻¹ * M) *ᵥ b - β) := by
        funext i; cases i <;> rfl
      rw [e]
      simp only [Sum.elim_comp_inl, Sum.elim_comp_inr]
      funext i
      rcases i with i | i
      · exact congrFun h1 i
      · exact congrFun h2 i)
  constructor
  · have h3 := H.1
    rw [formK, sqs, hKPK, fromBlocks_mulVec] at h3
    simp only [Sum.elim_comp_inl, Sum.elim_comp_inr, zero_mulVec, add_zero, zero_add] at h3
    have e : (Sum.elim ((M * B⁻¹ * Mᴴ) *ᵥ a) ((Mᴴ * A⁻¹ * M) *ᵥ b) + Sum.elim α β : n ⊕ k → ℂ) = Sum.elim ((M * B⁻¹ * Mᴴ) *ᵥ a + α) ((Mᴴ * A⁻¹ * M) *ᵥ b + β) := by funext i; cases i <;> rfl
    rw [e, dots] at h3; linarith
  · intro ha hb
    have h3 := H.2 (by rw [ha, hb]; funext i; cases i <;> rfl)
    exact ⟨funext fun i => congrFun h3 (Sum.inl i), funext fun i => congrFun h3 (Sum.inr i)⟩

omit [DecidableEq ι] in
/-- **From the edges to the graph.** For an eigenvector `V` of the sweep of the potentials there are means `μ` for which the inequalities of the edges add up. -/
theorem from_edges {p q : ι → ℝ} (hc0 : ∀ i, 0 < c i) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (h1 : ∀ i, around s t (fun j => c j ^ 2) (s i) - c i ^ 2 ≤ 1 / 4) (h2 : ∀ i, around s t (fun j => c j ^ 2) (t i) - c i ^ 2 ≤ 1 / 4)
    {x : Messages m s t} (hx : next (ones m) R x = x) (h0 : 0 ≤ x) (hp : ∀ v, (ones m v - load x v).PosDef) (hb : Bounds s t c x) {z : ℂ} (H0 : ∀ i, EdgeBound (m (s i) ⊕ m (t i)) (c i) z (p i) (q i)) {V : Potentials m s t}
        (hV : homog (ones m) R x V = z • V) :
    ∃ μ : ∀ v, m v → ℂ, ∑ v, len2 (μ v) + ∑ i, 2 * (p i * (star (μ (s i)) ⬝ᵥ (R i *ᵥ μ (t i))).re) ≤ ∑ i, q i * (len2 (μ (s i)) + len2 (μ (t i))) ∧ (μ = 0 → V = 0) := by
  obtain ⟨μ, hμ⟩ : ∃ μ : ∀ v, m v → ℂ, μ = fun v => (ones m v - load x v)⁻¹ *ᵥ loadPot V v := ⟨_, rfl⟩
  have hB : ∀ v, (ones m v - load x v) *ᵥ μ v = loadPot V v := fun v => by rw [hμ]; simp only; rw [mulVec_mulVec, mul_nonsing_inv _ (VectorLoop.det_unit (hp v)), one_mulVec]
  have x1 : ∀ i, R i * (atEnd (ones m) x i)⁻¹ * (R i)ᴴ = x.1 i := fun i => congrFun (congrArg Prod.fst hx) i
  have x2 : ∀ i, (R i)ᴴ * (atStart (ones m) x i)⁻¹ * R i = x.2 i := fun i => congrFun (congrArg Prod.snd hx) i
  have v1 : ∀ i, -((R i * (atEnd (ones m) x i)⁻¹) *ᵥ (0 + (loadPot V (t i) - V.2 i))) = z • V.1 i := fun i => congrFun (congrArg Prod.fst hV) i
  have v2 : ∀ i, -(((R i)ᴴ * (atStart (ones m) x i)⁻¹) *ᵥ (0 + (loadPot V (s i) - V.1 i))) = z • V.2 i := fun i => congrFun (congrArg Prod.snd hV) i
  have H := fun i => edge_graph (A := atStart (ones m) x i) (B := atEnd (ones m) x i) (M := R i) (z := z) (a := μ (s i)) (b := μ (t i)) (α := V.1 i) (β := V.2 i) (hc0 i) (H0 i) (cavity_pos h0 hp i).1 (cavity_pos h0 hp i).2 (hR i)
    (fun y => le_trans (mul_le_mul_of_nonneg_right (by linarith [h1 i]) (len2_nonneg y)) (form_ge (hb.start i) y)) (form_le (hb.start_le i))
    (fun y => le_trans (mul_le_mul_of_nonneg_right (by linarith [h2 i]) (len2_nonneg y)) (form_ge (hb.finish i) y)) (form_le (hb.finish_le i))
    (by rw [← v1, x2, zero_add, ← hB, atEnd, ← sub_mulVec, add_sub_cancel_right]) (by rw [← v2, x1, zero_add, ← hB, atStart, ← sub_mulVec, add_sub_cancel_right])
  simp only [x1, x2] at H
  refine ⟨μ, ?_, fun hμ0 => Prod.ext (funext fun i => ((H i).2 (by rw [hμ0]; rfl) (by rw [hμ0]; rfl)).1) (funext fun i => ((H i).2 (by rw [hμ0]; rfl) (by rw [hμ0]; rfl)).2)⟩
  have e1 : ∀ v, len2 (μ v) = (star (μ v) ⬝ᵥ loadPot (m := m) (s := s) (t := t) (fun i => x.1 i *ᵥ μ (s i) + V.1 i, fun i => x.2 i *ᵥ μ (t i) + V.2 i) v).re := fun v => by
    have e2 : loadPot (m := m) (s := s) (t := t) (fun i => x.1 i *ᵥ μ (s i) + V.1 i, fun i => x.2 i *ᵥ μ (t i) + V.2 i) v = load x v *ᵥ μ v + loadPot V v := by
      have e3 : load x v *ᵥ μ v = loadPot (m := m) (s := s) (t := t) (fun i => x.1 i *ᵥ μ (s i), fun i => x.2 i *ᵥ μ (t i)) v := by
        funext a; rw [load_mulVec, loadPot, Finset.sum_apply]; rfl
      rw [e3, ← loadPot_add]; rfl
    rw [e2, ← hB, ← add_mulVec, add_sub_cancel, one_mulVec, len2_eq]
  rw [Finset.sum_congr rfl fun v _ => e1 v, load_sum]
  have := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => (H i).1
  simp only [Finset.sum_add_distrib] at this ⊢
  linarith

omit [DecidableEq ι] in
/-- **No eigenvector outside the disc**: if the eigenvalue `z` is not in the disc in which the damping `1 / 15` contracts, and has an absolute value of at most three, then `V` is zero. -/
theorem eigen_zero (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 7 / 20) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (h1 : ∀ i, around s t (fun j => c j ^ 2) (s i) - c i ^ 2 ≤ 1 / 4)
    (h2 : ∀ i, around s t (fun j => c j ^ 2) (t i) - c i ^ 2 ≤ 1 / 4)
    (hM : (mixed s t R c).PosDef) {x : Messages m s t} (hx : next (ones m) R x = x) (h0 : 0 ≤ x) (hp : ∀ v, (ones m v - load x v).PosDef) (hb : Bounds s t c x) {z : ℂ} (r1 : 30 * (1 - z.re) ≤ Complex.normSq (z - 1))
        (r2 : Complex.normSq z ≤ 9)
    {V : Potentials m s t} (hV : homog (ones m) R x V = z • V) : V = 0 := by
  obtain ⟨μ, k1, k2⟩ := from_edges hc0 hR h1 h2 hx h0 hp hb (fun i _ _ _ _ a1 a2 a3 a4 a5 a6 => edge (hc0 i) (hc i) a1 a2 a3 a4 a5 r1 r2 a6) hV
  exact k2 (mixed_pos hM (by rw [mixed_form]; linarith))

omit [Fintype I] [∀ v, DecidableEq (m v)] in
/-- All messages into the end of an edge but its own. -/
theorem others_le {V : Potentials m s t} {B : ℝ} (h1 : ∀ i, len (V.1 i) ≤ c i * B) (h2 : ∀ i, len (V.2 i) ≤ c i * B) (i : ι) : len (loadPot V (t i) - V.2 i) ≤ (around s t c (t i) - c i) * B := by
  have hs : ∀ (u v : I) (w : m u → ℂ) (a : ℝ), len w ≤ a * B → len ((Pi.single u w : ∀ v, m v → ℂ) v) ≤ (if u = v then a else 0) * B := fun u v w a h => by
    by_cases h3 : u = v
    · subst h3; rwa [Pi.single_eq_same, ite_eq_left rfl]
    · rw [Pi.single_eq_of_ne (Ne.symm h3), ite_eq_right h3, len_zero, zero_mul]
  have e1 : loadPot V (t i) - V.2 i = ∑ j, (Pi.single (s j) (V.1 j) : ∀ v, m v → ℂ) (t i) + ∑ j ∈ Finset.univ.erase i, (Pi.single (t j) (V.2 j) : ∀ v, m v → ℂ) (t i) := by
    rw [loadPot, Finset.sum_add_distrib, ← Finset.add_sum_erase _ (fun j => (Pi.single (t j) (V.2 j) : ∀ v, m v → ℂ) (t i)) (Finset.mem_univ i), Pi.single_eq_same]; abel
  have e2 : around s t c (t i) - c i = ∑ j, (if s j = t i then c j else 0) + ∑ j ∈ Finset.univ.erase i, if t j = t i then c j else 0 := by
    rw [around, Finset.sum_add_distrib, ← Finset.add_sum_erase _ (fun j => if t j = t i then c j else 0) (Finset.mem_univ i), ite_eq_left (rfl : t i = t i)]; ring
  rw [e1, e2, add_mul, Finset.sum_mul, Finset.sum_mul]
  refine (len_add _ _).trans (add_le_add ?_ ?_)
  · exact (len_sum _ _).trans (Finset.sum_le_sum fun j _ => hs _ _ _ _ (h1 j))
  · exact (len_sum _ _).trans (Finset.sum_le_sum fun j _ => hs _ _ _ _ (h2 j))

omit [DecidableEq ι] in
/-- The diagonal of the condition. -/
theorem mixed_diag (hst : ∀ i, s i ≠ t i) (hM : (mixed s t R c).PosDef) (v : I) [Nonempty (m v)] : around s t (fun i => c i * (1 / 2 + c i)) v < 1 := by
  obtain ⟨a⟩ := ‹Nonempty (m v)›
  obtain ⟨μ, hμ⟩ : ∃ μ : ∀ v, m v → ℂ, μ = Pi.single v (Pi.single a 1) := ⟨_, rfl⟩
  by_contra h
  rw [not_lt] at h
  have e1 : ∀ u, len2 (μ u) = if u = v then 1 else 0 := fun u => by
    by_cases hu : u = v
    · subst hu
      rw [hμ, Pi.single_eq_same, ite_eq_left rfl, len2, Finset.sum_eq_single a (fun j _ hj => by rw [Pi.single_eq_of_ne hj, map_zero]) (by simp), Pi.single_eq_same, map_one]
    · rw [hμ, Pi.single_eq_of_ne hu, ite_eq_right hu]; simp [len2]
  have h1 := mixed_pos hM (μ := μ) (by
    rw [mixed_form, ← around_sum (fun i => c i * (1 / 2 + c i)) fun v => len2 (μ v), Finset.sum_eq_zero (s := Finset.univ) (f := fun i => 2 * ((1 / 2 - c i) * (star (μ (s i)) ⬝ᵥ (R i *ᵥ μ (t i))).re)) fun i _ => ?_]
    · simp only [e1, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true]; linarith
    · by_cases h2 : s i = v
      · have h3 : μ (t i) = 0 := by rw [hμ, Pi.single_eq_of_ne fun h4 => hst i (h2.trans h4.symm)]
        rw [h3, mulVec_zero, dotProduct_zero, Complex.zero_re, mul_zero, mul_zero]
      · have h3 : μ (s i) = 0 := by rw [hμ, Pi.single_eq_of_ne h2]
        rw [h3, star_zero, zero_dotProduct, Complex.zero_re, mul_zero, mul_zero])
  have h2 := e1 v
  rw [h1, ite_eq_left rfl] at h2
  simp [len2] at h2

/-- One message, in units of its coupling. -/
theorem message_le {n k : Type*} [Fintype n] [DecidableEq n] [Fintype k] [DecidableEq k] {M : Matrix n k ℂ} {c p q B : ℝ} (hc : 0 < c) (hM : ∀ y, len2 (M *ᵥ y) ≤ c ^ 2 * len2 y) {P : Matrix k k ℂ} (hP : P.PosDef) (hp : 0 < p)
    (h : ∀ x, p * len2 x ≤ rf P x x)
    (hB : 0 ≤ B) (hq : Nonempty k → q ≤ 3 * p) {z : ℂ} {α : n → ℂ} {w : k → ℂ} (hα : z • α = -((M * P⁻¹) *ᵥ w)) (hw : len w ≤ q * B) : ‖z‖ * len α ≤ 3 * (c * B) := by
  have h1 : len w ≤ 3 * p * B := by
    rcases isEmpty_or_nonempty k with hk | hk
    · rw [show w = 0 from funext fun i => (hk.false i).elim, len_zero]; positivity
    · exact hw.trans (mul_le_mul_of_nonneg_right (hq hk) hB)
  rw [← len_smul, hα, len_neg, ← mulVec_mulVec]
  refine (len_le hc.le (hM _)).trans ?_
  have h2 : len (P⁻¹ *ᵥ w) ≤ 3 * B := (len_inv hP hp h w).trans (by rw [div_le_iff₀ hp]; linarith)
  nlinarith

/-- **The eigenvalues of the sweep have an absolute value of at most three.** -/
theorem eigen_three (hst : ∀ i, s i ≠ t i) (hc0 : ∀ i, 0 < c i) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (h1 : ∀ i, around s t (fun j => c j ^ 2) (s i) - c i ^ 2 ≤ 1 / 4)
    (h2 : ∀ i, around s t (fun j => c j ^ 2) (t i) - c i ^ 2 ≤ 1 / 4)
    (hM : (mixed s t R c).PosDef) {x : Messages m s t} (h0 : 0 ≤ x) (hp : ∀ v, (ones m v - load x v).PosDef) (hb : Bounds s t c x) {z : ℂ} {V : Potentials m s t} (hV : homog (ones m) R x V = z • V) (hV0 : V ≠ 0) : ‖z‖ ≤ 3 := by
  have v1 : ∀ i, -((R i * (atEnd (ones m) x i)⁻¹) *ᵥ (0 + (loadPot V (t i) - V.2 i))) = z • V.1 i := fun i => congrFun (congrArg Prod.fst hV) i
  have v2 : ∀ i, -(((R i)ᴴ * (atStart (ones m) x i)⁻¹) *ᵥ (0 + (loadPot V (s i) - V.1 i))) = z • V.2 i := fun i => congrFun (congrArg Prod.snd hV) i
  simp only [zero_add] at v1 v2
  -- the row sums
  have hrow : ∀ v, Nonempty (m v) → around s t c v + 2 * around s t (fun j => c j ^ 2) v < 2 := fun v _ => by
    have h3 := mixed_diag hst hM v
    have e : around s t (fun i => c i * (1 / 2 + c i)) v = 1 / 2 * around s t c v + around s t (fun j => c j ^ 2) v := by
      simp only [around, Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by split_ifs <;> ring
    rw [e] at h3; linarith
  -- the largest message in units of its coupling
  obtain ⟨f, hf⟩ : ∃ f : ι ⊕ ι → ℝ, f = Sum.elim (fun i => len (V.1 i) / c i) fun i => len (V.2 i) / c i := ⟨_, rfl⟩
  have hne : (Finset.univ : Finset (ι ⊕ ι)).Nonempty := by
    by_contra h
    rw [Finset.not_nonempty_iff_eq_empty, Finset.univ_eq_empty_iff] at h
    exact hV0 (Prod.ext (funext fun i => (h.false (Sum.inl i)).elim) (funext fun i => (h.false (Sum.inl i)).elim))
  obtain ⟨e, -, he⟩ := Finset.exists_max_image Finset.univ f hne
  obtain ⟨B, hB⟩ : ∃ B, B = f e := ⟨_, rfl⟩
  have b1 : ∀ i, len (V.1 i) ≤ c i * B := fun i => by
    have := he (Sum.inl i) (Finset.mem_univ _)
    rw [← hB, hf, Sum.elim_inl, div_le_iff₀ (hc0 i)] at this; linarith
  have b2 : ∀ i, len (V.2 i) ≤ c i * B := fun i => by
    have := he (Sum.inr i) (Finset.mem_univ _)
    rw [← hB, hf, Sum.elim_inr, div_le_iff₀ (hc0 i)] at this; linarith
  have zero : ∀ {n : Type _} [Fintype n] {y : n → ℂ}, len y ≤ 0 → y = 0 := fun {n} _ {y} h => len2_zero (by rw [← len_sq, le_antisymm h (len_nonneg y)]; norm_num)
  have B0 : 0 < B := by
    by_contra h
    rw [not_lt] at h
    exact hV0 (Prod.ext (funext fun i => zero ((b1 i).trans (mul_nonpos_of_nonneg_of_nonpos (hc0 i).le h))) (funext fun i => zero ((b2 i).trans (mul_nonpos_of_nonneg_of_nonpos (hc0 i).le h))))
  have k1 : ∀ i, ‖z‖ * len (V.1 i) ≤ 3 * (c i * B) := fun i =>
    message_le (hc0 i) (sq_le (hR i)) (cavity_pos h0 hp i).2 (by linarith [h2 i]) (form_ge (hb.finish i)) B0.le (fun h => by linarith [hrow (t i) h, h2 i, hc0 i, sq_nonneg (c i)]) (v1 i).symm (others_le b1 b2 i)
  have k2 : ∀ i, ‖z‖ * len (V.2 i) ≤ 3 * (c i * B) := fun i => by
    have h3 := others_le (m := m) (s := t) (t := s) (c := c) (V := (V.2, V.1)) b2 b1 i
    have e1 : loadPot (m := m) (s := t) (t := s) (V.2, V.1) = loadPot V := by funext v; simp only [loadPot]; exact Finset.sum_congr rfl fun j _ => add_comm _ _
    have e2 : around t s c (s i) = around s t c (s i) := Finset.sum_congr rfl fun j _ => add_comm _ _
    rw [e1, e2] at h3
    exact message_le (hc0 i) (sq_adjoint (hc0 i) (hR i)) (cavity_pos h0 hp i).1 (by linarith [h1 i]) (form_ge (hb.start i)) B0.le (fun h => by linarith [hrow (s i) h, h1 i, hc0 i, sq_nonneg (c i)]) (v2 i).symm h3
  have key : ∀ (y a : ℝ), 0 < a → B = y / a → ‖z‖ * y ≤ 3 * (a * B) → ‖z‖ ≤ 3 := fun y a ha h3 h4 => by
    have h5 : y = a * B := by rw [h3]; field_simp
    rw [h5] at h4
    exact le_of_mul_le_mul_right h4 (mul_pos ha B0)
  rcases e with i | i
  · exact key _ _ (hc0 i) (by rw [hB, hf, Sum.elim_inl]) (k1 i)
  · exact key _ _ (hc0 i) (by rw [hB, hf, Sum.elim_inr]) (k2 i)

/-- **The condition for damping, for variables with several components.** The precision of each variable is the identity, no edge has both ends at one variable, and `c i` bounds the coupling `R i`. No `c i` is larger than `7 / 20`;
at each end of an edge
the squares of the other bounds add up to at most `1 / 4`; and `mixed s t R c` is positive definite. Then the joint precision is positive definite, the precisions converge from zero to a fixed point `x` with positive beliefs, for
every data the potentials
have one fixed point, and with every damping between zero and `1 / 15` they converge to it from every start. -/
theorem damping_vector (hst : ∀ i, s i ≠ t i) (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 7 / 20) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1)
    (h1 : ∀ i, around s t (fun j => c j ^ 2) (s i) - c i ^ 2 ≤ 1 / 4) (h2 : ∀ i, around s t (fun j => c j ^ 2) (t i) - c i ^ 2 ≤ 1 / 4) (hM : (mixed s t R c).PosDef) :
    (whole s t (ones m) R).PosDef ∧ ∃ x, Tendsto (fun k => (next (ones m) R)^[k] 0) atTop (𝓝 x) ∧ next (ones m) R x = x ∧ 0 ≤ x ∧ (∀ v, (ones m v - load x v).PosDef) ∧
      ∀ h, ∃! ν, nextPot (ones m) R h x ν = ν ∧ ∀ η : ℝ, 0 < η → η ≤ 1 / 15 → ∀ κ, Tendsto (fun k => (damp η (nextPot (ones m) R h x))^[k] κ) atTop (𝓝 ν) := by
  have hpos := whole_pos hc0 hR hM
  obtain ⟨x, a1, a2, a3, a4, hb⟩ := precisions hc0 hc hR h1 h2
  refine ⟨hpos, x, a1, a2, a3, a4, fun h => ?_⟩
  obtain ⟨ν, hν, hu⟩ := FisherLoopy.potential_exists a2 a3 a4 (VectorLoop.det_unit hpos) h
  refine ⟨ν, ⟨hν, fun η η0 η1 => (damp_iff (nextPot_eq hν) η).2 ((powers_iff _).2 fun w hw => ?_)⟩, fun κ hκ => hu κ hκ.1⟩
  obtain ⟨V, hV⟩ := hw.exists_hasEigenvector
  have hη : (η : ℂ) ≠ 0 := by exact_mod_cast η0.ne'
  obtain ⟨z, hz⟩ : ∃ z : ℂ, w = 1 - η + η * z := ⟨(w - 1 + η) / η, by rw [mul_div_cancel₀ _ hη]; ring⟩
  have h5 : homog (ones m) R x V = z • V := by
    have h6 := hV.apply_eq_smul
    simp only [LinearMap.add_apply, LinearMap.smul_apply, one_apply_eq_self] at h6
    have h7 : (η : ℂ) • homog (ones m) R x V = (η : ℂ) • (z • V) := by
      rw [eq_sub_of_add_eq' h6, hz, ← sub_smul, smul_smul]; congr 1; ring
    exact smul_right_injective _ hη h7
  have h6 := eigen_three hst hc0 hR h1 h2 hM a3 a4 hb h5 hV.2
  have h7 : Complex.normSq (z - 1) < 30 * (1 - z.re) := by
    by_contra h8
    exact hV.2 (eigen_zero hc0 hc hR h1 h2 hM a2 a3 a4 hb (not_lt.1 h8) (by rw [Complex.normSq_eq_norm_sq]; nlinarith [norm_nonneg z]) h5)
  have h8 : ‖w‖ ^ 2 < 1 := by
    have e : Complex.normSq w = 1 - 2 * η * (1 - z.re) + η ^ 2 * Complex.normSq (z - 1) := by rw [hz, Complex.normSq_apply, Complex.normSq_apply]; simp; ring
    rw [← Complex.normSq_eq_norm_sq, e]
    have h9 : 0 < 1 - z.re := by linarith [Complex.normSq_nonneg (z - 1)]
    have h10 : η ^ 2 * Complex.normSq (z - 1) < η ^ 2 * (30 * (1 - z.re)) := mul_lt_mul_of_pos_left h7 (by positivity)
    nlinarith [mul_nonneg (mul_nonneg η0.le h9.le) (sub_nonneg.2 η1)]
  nlinarith [norm_nonneg w]

end Graph

end Lenticulum.DampingVector
