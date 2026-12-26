import Lenticulum.DampingVector

/-!
# Bounds for the messages, with a number for the squares of the couplings

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, for `SweepRate.lean` and `SingleRate.lean`.

* `level`: messages that are a multiple of the square of the coupling of their edge.
* `upper_level`: if the squares of the other couplings at each end of an edge add up to at most `q * (1 - q)`, these messages bound the precisions, and the cavity precisions are at least `1 - q`.
-/

open Matrix
open scoped ComplexOrder MatrixOrder

namespace Lenticulum.SweepRate

open GraphExistence GraphMeans DampingEdge DampingVector

section Edge

variable {n k : Type*} [Fintype n] [DecidableEq n] [Fintype k] [DecidableEq k]

omit [DecidableEq n] in
theorem form_conj (M : Matrix n k ℂ) (x : n → ℂ) : star x ⬝ᵥ ((M * Mᴴ) *ᵥ x) = ((len2 (Mᴴ *ᵥ x) : ℝ) : ℂ) := by
  have := conj_form Mᴴ 1 x x
  rw [one_mulVec, Matrix.mul_one, conjTranspose_conjTranspose] at this
  rw [← this, len2_coe]

theorem conj_le {M : Matrix n k ℂ} {a : ℝ} (hM : ∀ x, len2 (Mᴴ *ᵥ x) ≤ a * len2 x) : M * Mᴴ ≤ (a : ℂ) • 1 := by
  rw [le_iff]
  refine PosSemidef.of_dotProduct_mulVec_nonneg (IsHermitian.sub ?_ (isHermitian_mul_conjTranspose_self M)) fun x => ?_
  · rw [IsHermitian, conjTranspose_smul, conjTranspose_one, Complex.star_def, Complex.conj_ofReal]
  · have h1 : star x ⬝ᵥ (((a : ℂ) • (1 : Matrix n n ℂ) - M * Mᴴ) *ᵥ x) = ((a * len2 x - len2 (Mᴴ *ᵥ x) : ℝ) : ℂ) := by
      rw [sub_mulVec, smul_mulVec, one_mulVec, dotProduct_sub, dotProduct_smul, len2_coe, form_conj, smul_eq_mul]; push_cast; ring
    rw [h1]
    exact_mod_cast (by linarith [hM x] : 0 ≤ a * len2 x - len2 (Mᴴ *ᵥ x))

omit [Fintype n] [DecidableEq n] [DecidableEq k] in
theorem conj_mono {A B : Matrix k k ℂ} (h : A ≤ B) (M : Matrix n k ℂ) : M * A * Mᴴ ≤ M * B * Mᴴ := by
  rw [le_iff] at h ⊢
  have := h.mul_mul_conjTranspose_same M
  rwa [Matrix.mul_sub, Matrix.sub_mul] at this

/-- The length after an inverse of at least `p`. -/
theorem len2_inv {P : Matrix k k ℂ} (hP : P.PosDef) {p : ℝ} (hp : 0 < p) (h : (p : ℂ) • 1 ≤ P) (x : k → ℂ) : len2 (P⁻¹ *ᵥ x) ≤ (1 / p) ^ 2 * len2 x := by
  have h1 := len_inv hP hp (form_ge h) x
  rw [← len_sq, ← len_sq, ← mul_pow, one_div_mul_eq_div]
  exact pow_le_pow_left₀ (len_nonneg _) h1 2

omit [Fintype k] [DecidableEq k] in
theorem adjoint_le {k : Type*} [Fintype k] [DecidableEq k] {M : Matrix n k ℂ} {c : ℝ} (h : Mᴴ * M ≤ ((c ^ 2 : ℝ) : ℂ) • 1) (y : k → ℂ) : len2 (Mᴴᴴ *ᵥ y) ≤ c ^ 2 * len2 y := by
  rw [conjTranspose_conjTranspose]; exact DampingVector.sq_le h y

/-- A message is at most `c ^ 2 / p` for a cavity precision of at least `p`. -/
theorem message_bound {M : Matrix n k ℂ} {c p : ℝ} (hM : ∀ x, len2 (Mᴴ *ᵥ x) ≤ c ^ 2 * len2 x) (hp : 0 < p) {P : Matrix k k ℂ} (hP : (p : ℂ) • 1 ≤ P) : M * P⁻¹ * Mᴴ ≤ ((c ^ 2 / p : ℝ) : ℂ) • 1 := by
  refine (conj_inv_le (smul_one_pos hp) hP M).trans ?_
  have hp' : (p : ℂ) ≠ 0 := by exact_mod_cast hp.ne'
  have e : ((p : ℂ) • (1 : Matrix k k ℂ))⁻¹ = ((1 / p : ℝ) : ℂ) • 1 := by
    refine inv_eq_right_inv ?_
    rw [smul_mul_smul_comm, Matrix.mul_one, show (p : ℂ) * ((1 / p : ℝ) : ℂ) = 1 by push_cast; field_simp, one_smul]
  have h1 := Matrix.nonneg_iff_posSemidef.2 ((le_iff.1 (conj_le hM)).smul (a := ((1 / p : ℝ) : ℂ)) (by exact_mod_cast (by positivity : 0 ≤ 1 / p)))
  rw [smul_sub, sub_nonneg, smul_smul, ← Complex.ofReal_mul, one_div_mul_eq_div] at h1
  rw [e, Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul]
  exact h1

end Edge

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I}
variable {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {c : ι → ℝ} {x : Messages m s t}

/-- Messages that are a number `D` times the square of the coupling of their edge. -/
noncomputable def level (m : I → Type*) [∀ v, DecidableEq (m v)] (s t : ι → I) (c : ι → ℝ) (D : ℝ) : Messages m s t := (fun i => ((D * c i ^ 2 : ℝ) : ℂ) • 1, fun i => ((D * c i ^ 2 : ℝ) : ℂ) • 1)

omit [Fintype I] [∀ v, Fintype (m v)] [DecidableEq ι] in
theorem load_level (D : ℝ) (v : I) : load (level m s t c D) v = ((D * around s t (fun j => c j ^ 2) v : ℝ) : ℂ) • 1 := by
  rw [level, load_const (fun i => D * c i ^ 2)]; congr 2
  simp only [around, Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by split_ifs <;> ring

omit [Fintype I] [DecidableEq ι] in
/-- The certificate for the precisions, with the number `q`. -/
theorem upper_level (hc0 : ∀ i, 0 < c i) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) {q : ℝ} (hq : q < 1) (h1 : ∀ i, around s t (fun j => c j ^ 2) (s i) - c i ^ 2 ≤ q * (1 - q))
    (h2 : ∀ i, around s t (fun j => c j ^ 2) (t i) - c i ^ 2 ≤ q * (1 - q)) :
    (∀ i, ((1 - q : ℝ) : ℂ) • 1 ≤ atStart (ones m) (level m s t c (1 / (1 - q))) i) ∧ (∀ i, ((1 - q : ℝ) : ℂ) • 1 ≤ atEnd (ones m) (level m s t c (1 / (1 - q))) i) ∧
      next (ones m) R (level m s t c (1 / (1 - q))) ≤ level m s t c (1 / (1 - q)) := by
  have hp : 0 < 1 - q := by linarith
  have key : ∀ b, b ≤ q * (1 - q) → 1 / (1 - q) * b ≤ q := fun b hb => by rw [one_div_mul_eq_div, div_le_iff₀ hp]; exact hb
  have hs : ∀ i, ((1 - q : ℝ) : ℂ) • 1 ≤ atStart (ones m) (level m s t c (1 / (1 - q))) i := fun i => by
    have e : atStart (ones m) (level m s t c (1 / (1 - q))) i = ((1 - 1 / (1 - q) * (around s t (fun j => c j ^ 2) (s i) - c i ^ 2) : ℝ) : ℂ) • 1 := by
      rw [atStart, load_level]; simp only [ones, level]; push_cast; module
    rw [e]; exact smul_one_le (by linarith [key _ (h1 i)])
  have ht : ∀ i, ((1 - q : ℝ) : ℂ) • 1 ≤ atEnd (ones m) (level m s t c (1 / (1 - q))) i := fun i => by
    have e : atEnd (ones m) (level m s t c (1 / (1 - q))) i = ((1 - 1 / (1 - q) * (around s t (fun j => c j ^ 2) (t i) - c i ^ 2) : ℝ) : ℂ) • 1 := by
      rw [atEnd, load_level]; simp only [ones, level]; push_cast; module
    rw [e]; exact smul_one_le (by linarith [key _ (h2 i)])
  have e : ∀ i, c i ^ 2 / (1 - q) = 1 / (1 - q) * c i ^ 2 := fun i => by ring
  refine ⟨hs, ht, fun i => ?_, fun i => ?_⟩
  · have := message_bound (fun y => sq_adjoint (hc0 i) (hR i) y) hp (ht i)
    rw [e] at this; exact this
  · have := message_bound (M := (R i)ᴴ) (c := c i) (adjoint_le (hR i)) hp (hs i)
    rw [e, conjTranspose_conjTranspose] at this; exact this

end Lenticulum.SweepRate
