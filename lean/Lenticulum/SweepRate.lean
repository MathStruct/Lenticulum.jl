import Lenticulum.DampingRate
import Lenticulum.DampingTogether

/-!
# How fast sweeps converge that update precisions and potentials together

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `DampingRate.lean` and `DampingTogether.lean`.

* `precision_rate`: if the squares of the other couplings at each end of an edge add up to at most `q * (1 - q)` with `q < 1 / 2`, the error of the precisions gets smaller for each sweep by the factor `1 - θ * (1 - 2 * q) / (1 -
q)`, from the first sweep on.
* `follow_rate`: the error of the potentials is small compared with the powers of `r` if this holds for the precisions, and for the potentials with the precisions at their fixed point.
* `together_rate`: both, and the means, under the condition of `damping_vector` with `q < 1 / 2`.
* `critical`: with `q = 1 / 2` there is no such factor. Five variables meet the condition of `damping_vector`, and the error of the precisions after `k` sweeps is `1 / (6 * (k + 1))`.
-/

open Matrix Filter Topology
open scoped ComplexOrder MatrixOrder

namespace Lenticulum.SweepRate

open GraphExistence GraphMeans MeanConvergence DampingEdge DampingVector DampingRate DampingTogether

/-! ### One edge -/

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
  have h1 := smul_matrix (by positivity : 0 ≤ 1 / p) (sub_nonneg.2 (conj_le hM))
  rw [smul_sub, sub_nonneg, smul_smul, ← Complex.ofReal_mul, one_div_mul_eq_div] at h1
  rw [e, Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul]
  exact h1

/-- The inverse is convex: the tangent at `B` lies below it. -/
theorem inv_tangent {A B : Matrix k k ℂ} (hA : A.PosDef) (hB : B.PosDef) : B⁻¹ - A⁻¹ ≤ B⁻¹ * (A - B) * B⁻¹ := by
  have a1 := mul_nonsing_inv _ (VectorLoop.det_unit hA)
  have a2 := nonsing_inv_mul _ (VectorLoop.det_unit hA)
  have b2 := nonsing_inv_mul _ (VectorLoop.det_unit hB)
  have h1 := hA.posSemidef.mul_mul_conjTranspose_same (A⁻¹ - B⁻¹)
  rw [conjTranspose_sub, hA.isHermitian.inv.eq, hB.isHermitian.inv.eq] at h1
  rw [le_iff]
  convert h1 using 1
  simp only [Matrix.sub_mul, Matrix.mul_sub, a2, b2, Matrix.one_mul, Matrix.mul_assoc, a1, Matrix.mul_one]
  abel

/-- **One edge**: how an error `e` of the cavity precision goes on. -/
theorem edge_step {M : Matrix n k ℂ} {c p e : ℝ} (hM : ∀ x, len2 (Mᴴ *ᵥ x) ≤ c ^ 2 * len2 x) (hp : 0 < p) (he : 0 ≤ e) {A B : Matrix k k ℂ} (hA : A.PosDef) (hB : B.PosDef) (hP : (p : ℂ) • 1 ≤ B) (h : A - B ≤ (e : ℂ) • 1) :
    M * B⁻¹ * Mᴴ - M * A⁻¹ * Mᴴ ≤ ((e * (c / p) ^ 2 : ℝ) : ℂ) • 1 := by
  have h1 := conj_mono (inv_tangent hA hB) M
  have hN : (M * B⁻¹)ᴴ = B⁻¹ * Mᴴ := by rw [conjTranspose_mul, hB.isHermitian.inv.eq]
  have h2 := conj_mono h (M * B⁻¹)
  have h3 : M * B⁻¹ * (M * B⁻¹)ᴴ ≤ (((c / p) ^ 2 : ℝ) : ℂ) • 1 := conj_le fun x => by
    rw [hN, ← mulVec_mulVec]
    refine (len2_inv hB hp hP _).trans ?_
    have := mul_le_mul_of_nonneg_left (hM x) (by positivity : 0 ≤ (1 / p) ^ 2)
    refine this.trans_eq ?_
    ring
  have h4 := smul_matrix he (sub_nonneg.2 h3)
  rw [smul_sub, sub_nonneg, smul_smul, ← Complex.ofReal_mul] at h4
  have e1 : M * B⁻¹ * Mᴴ - M * A⁻¹ * Mᴴ = M * (B⁻¹ - A⁻¹) * Mᴴ := by rw [Matrix.mul_sub, Matrix.sub_mul]
  have e2 : M * (B⁻¹ * (A - B) * B⁻¹) * Mᴴ = M * B⁻¹ * (A - B) * (M * B⁻¹)ᴴ := by rw [hN]; simp only [Matrix.mul_assoc]
  rw [e1]
  refine h1.trans (e2.le.trans (h2.trans ?_))
  rwa [Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul]

/-- The entries of a positive matrix below `a` times the identity. -/
theorem entry_le {H : Matrix n n ℂ} {a : ℝ} (h0 : 0 ≤ H) (h : H ≤ (a : ℂ) • 1) (i j : n) : ‖H i j‖ ≤ 2 * a := by
  have hp := Matrix.nonneg_iff_posSemidef.1 h0
  have hu : ∀ x, rf H x x ≤ a * len2 x := fun x => by
    have h1 : 0 ≤ rf ((a : ℂ) • 1 - H) x x := (le_iff.1 h).re_dotProduct_nonneg x
    rw [rf, sub_mulVec, smul_mulVec, one_mulVec, dotProduct_sub, dotProduct_smul, smul_eq_mul, Complex.sub_re, Complex.re_ofReal_mul, len2_eq] at h1
    rw [rf]; linarith
  have hs : ∀ x y, rf H y x = rf H x y := fun x y => by
    have := re_adjoint H x y; rwa [hp.isHermitian.eq] at this
  have key : ∀ x y, |2 * rf H x y| ≤ a * len2 x + a * len2 y := fun x y => by
    have p1 : 0 ≤ rf H (x + y) (x + y) := hp.re_dotProduct_nonneg _
    have p2 : 0 ≤ rf H (x - y) (x - y) := hp.re_dotProduct_nonneg _
    have e1 : rf H (x + y) (x + y) = rf H x x + rf H x y + (rf H y x + rf H y y) := by simp only [rf, star_add, mulVec_add, add_dotProduct, dotProduct_add, Complex.add_re]; ring
    have e2 : rf H (x - y) (x - y) = rf H x x - rf H x y - (rf H y x - rf H y y) := by simp only [rf, star_sub, mulVec_sub, sub_dotProduct, dotProduct_sub, Complex.sub_re]; ring
    rw [e1, hs x y] at p1; rw [e2, hs x y] at p2
    rw [abs_le]; constructor <;> linarith [hu x, hu y]
  have l1 : ∀ (i : n) (z : ℂ), len2 (Pi.single i z) = Complex.normSq z := fun i z => by
    rw [len2, Finset.sum_eq_single i (fun j _ hj => by rw [Pi.single_eq_of_ne hj, map_zero]) (by simp), Pi.single_eq_same]
  have l2 : ∀ z : ℂ, rf H (Pi.single i 1) (Pi.single j z) = (H i j * z).re := fun z => by
    rw [rf, ← Pi.single_star, star_one, single_dotProduct, one_mul, mulVec_single]; simp
  have r1 := key (Pi.single i 1) (Pi.single j 1)
  have r2 := key (Pi.single i 1) (Pi.single j Complex.I)
  rw [l1, l1, l2, map_one] at r1 r2
  rw [Complex.normSq_I] at r2
  rw [abs_mul, abs_two] at r1 r2
  have e3 : (H i j * Complex.I).re = -(H i j).im := by simp
  rw [e3, abs_neg] at r2
  rw [mul_one] at r1
  exact (Complex.norm_le_abs_re_add_abs_im _).trans (by linarith)

end Edge

/-! ### The precisions -/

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

omit [Fintype I] [DecidableEq ι] in
/-- **One sweep for the precisions.** If the error is at most `D` times the squares of the couplings, the next one is at most `q / (1 - q) * D` times them. -/
theorem precision_step (hc0 : ∀ i, 0 < c i) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) {q : ℝ} (hq : q < 1) (h1 : ∀ i, around s t (fun j => c j ^ 2) (s i) - c i ^ 2 ≤ q * (1 - q))
    (h2 : ∀ i, around s t (fun j => c j ^ 2) (t i) - c i ^ 2 ≤ q * (1 - q))
    (hx : next (ones m) R x = x) (h0 : 0 ≤ x) (hp : ∀ v, (ones m v - load x v).PosDef) (hl : x ≤ level m s t c (1 / (1 - q))) {X : Messages m s t} (hXx : X ≤ x) {D : ℝ} (hD : 0 ≤ D) (hX : x - X ≤ level m s t c D) :
    x - next (ones m) R X ≤ level m s t c (q / (1 - q) * D) := by
  have hp1 : 0 < 1 - q := by linarith
  obtain ⟨u1, u2, -⟩ := upper_level (m := m) hc0 hR hq h1 h2
  have pX : ∀ i, (atStart (ones m) X i).PosDef ∧ (atEnd (ones m) X i).PosDef := fun i => ⟨posDef_of_le (cavity_pos h0 hp i).1 (cavity_anti hXx i).1, posDef_of_le (cavity_pos h0 hp i).2 (cavity_anti hXx i).2⟩
  have c1 : ∀ i, atStart (ones m) X i - atStart (ones m) x i ≤ ((D * (q * (1 - q)) : ℝ) : ℂ) • 1 := fun i => by
    have h3 := (cavity_anti (S := ones m) hX i).1
    have e1 : atStart (ones m) X i - atStart (ones m) x i = ones m (s i) - atStart (ones m) (x - X) i := by simp only [atStart, load_sub, Pi.sub_apply, Prod.fst_sub]; abel
    have e2 : ones m (s i) - atStart (ones m) (level m s t c D) i = ((D * (around s t (fun j => c j ^ 2) (s i) - c i ^ 2) : ℝ) : ℂ) • 1 := by rw [atStart, load_level]; simp only [ones, level]; push_cast; module
    rw [e1]
    exact ((sub_le_sub_left h3 _).trans_eq e2).trans (smul_one_le (mul_le_mul_of_nonneg_left (h1 i) hD))
  have c2 : ∀ i, atEnd (ones m) X i - atEnd (ones m) x i ≤ ((D * (q * (1 - q)) : ℝ) : ℂ) • 1 := fun i => by
    have h3 := (cavity_anti (S := ones m) hX i).2
    have e1 : atEnd (ones m) X i - atEnd (ones m) x i = ones m (t i) - atEnd (ones m) (x - X) i := by simp only [atEnd, load_sub, Pi.sub_apply, Prod.snd_sub]; abel
    have e2 : ones m (t i) - atEnd (ones m) (level m s t c D) i = ((D * (around s t (fun j => c j ^ 2) (t i) - c i ^ 2) : ℝ) : ℂ) • 1 := by rw [atEnd, load_level]; simp only [ones, level]; push_cast; module
    rw [e1]
    exact ((sub_le_sub_left h3 _).trans_eq e2).trans (smul_one_le (mul_le_mul_of_nonneg_left (h2 i) hD))
  have b0 : ∀ i, 0 ≤ q * (1 - q) := fun i => by
    have := (around_ge (s := s) (t := t) (f := fun j => c j ^ 2) (fun j => sq_nonneg _) i).1
    linarith [h1 i]
  have e : ∀ i, D * (q * (1 - q)) * (c i / (1 - q)) ^ 2 = q / (1 - q) * D * c i ^ 2 := fun i => by field_simp
  have x1 : ∀ i, R i * (atEnd (ones m) x i)⁻¹ * (R i)ᴴ = x.1 i := fun i => congrFun (congrArg Prod.fst hx) i
  have x2 : ∀ i, (R i)ᴴ * (atStart (ones m) x i)⁻¹ * R i = x.2 i := fun i => congrFun (congrArg Prod.snd hx) i
  refine ⟨fun i => ?_, fun i => ?_⟩
  · have := edge_step (fun y => sq_adjoint (hc0 i) (hR i) y) hp1 (mul_nonneg hD (b0 i)) (pX i).2 (cavity_pos h0 hp i).2 ((u2 i).trans (cavity_anti hl i).2) (c2 i)
    rw [e, x1] at this; exact this
  · have := edge_step (M := (R i)ᴴ) (c := c i) (adjoint_le (hR i)) hp1 (mul_nonneg hD (b0 i)) (pX i).1 (cavity_pos h0 hp i).1 ((u1 i).trans (cavity_anti hl i).1) (c1 i)
    rw [e, conjTranspose_conjTranspose, x2] at this; exact this

omit [Fintype I] [DecidableEq ι] in
/-- **How fast the precisions converge.** At each end of an edge the squares of the other bounds add up to at most `q * (1 - q)`, with `q` at most `1 / 2`. Then the error after `k` sweeps with the damping `θ` is at most `(1 - θ *
(1 - 2 * q) / (1 - q)) ^ k / (1 - q)` times the squares of the couplings. -/
theorem precision_rate (hc0 : ∀ i, 0 < c i) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) {q : ℝ} (hq0 : 0 ≤ q) (hq : q < 1) (h1 : ∀ i, around s t (fun j => c j ^ 2) (s i) - c i ^ 2 ≤ q * (1 - q))
    (h2 : ∀ i, around s t (fun j => c j ^ 2) (t i) - c i ^ 2 ≤ q * (1 - q))
    (hx : next (ones m) R x = x) (h0 : 0 ≤ x) (hp : ∀ v, (ones m v - load x v).PosDef) (hl : x ≤ level m s t c (1 / (1 - q))) {θ : ℝ} (t0 : 0 ≤ θ) (t1 : θ ≤ 1) (k : ℕ) :
    0 ≤ x - (dampNext (ones m) R θ)^[k] 0 ∧ x - (dampNext (ones m) R θ)^[k] 0 ≤ level m s t c ((1 - θ * (1 - 2 * q) / (1 - q)) ^ k * (1 / (1 - q))) := by
  have hp1 : 0 < 1 - q := by linarith
  have hb := damped_bounds hx h0 hp t0 t1
  refine ⟨sub_nonneg.2 (hb k).2.2.2, ?_⟩
  have hρ : 1 - θ * (1 - 2 * q) / (1 - q) = (1 - θ) + θ * (q / (1 - q)) := by field_simp; ring
  have hρ0 : 0 ≤ 1 - θ * (1 - 2 * q) / (1 - q) := by rw [hρ]; have := div_nonneg hq0 hp1.le; have := mul_nonneg t0 this; linarith
  induction k with
  | zero => simpa using hl
  | succ k ih =>
    obtain ⟨D, hD⟩ : ∃ D, D = (1 - θ * (1 - 2 * q) / (1 - q)) ^ k * (1 / (1 - q)) := ⟨_, rfl⟩
    have hD0 : 0 ≤ D := by rw [hD]; positivity
    rw [← hD] at ih
    have h3 := precision_step hc0 hR hq h1 h2 hx h0 hp hl (hb k).2.2.2 hD0 ih
    rw [Function.iterate_succ_apply', pow_succ']
    obtain ⟨X, hX⟩ : ∃ X, X = (dampNext (ones m) R θ)^[k] 0 := ⟨_, rfl⟩
    rw [← hX] at ih h3 ⊢
    have e1 : x - dampNext (ones m) R θ X = ((1 - θ : ℝ) : ℂ) • (x - X) + (θ : ℂ) • (x - next (ones m) R X) := by rw [dampNext]; push_cast; module
    have e2 : level m s t c ((1 - θ * (1 - 2 * q) / (1 - q)) * (1 - θ * (1 - 2 * q) / (1 - q)) ^ k * (1 / (1 - q))) = ((1 - θ : ℝ) : ℂ) • level m s t c D + (θ : ℂ) • level m s t c (q / (1 - q) * D) := by
      have e3 : (1 - θ * (1 - 2 * q) / (1 - q)) * (1 - θ * (1 - 2 * q) / (1 - q)) ^ k * (1 / (1 - q)) = (1 - θ) * D + θ * (q / (1 - q) * D) := by rw [mul_assoc, ← hD, hρ]; ring
      rw [e3]
      refine Prod.ext (funext fun i => ?_) (funext fun i => ?_) <;>
      · simp only [level, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, Pi.add_apply, Pi.smul_apply, smul_smul, ← add_smul]
        congr 1; push_cast; ring
    rw [e1, e2]
    refine add_le_add ?_ ?_
    · have := smul_messages (by linarith : 0 ≤ 1 - θ) (sub_nonneg.2 ih); rwa [smul_sub, sub_nonneg] at this
    · have := smul_messages t0 (sub_nonneg.2 h3); rwa [smul_sub, sub_nonneg] at this

/-! ### The potentials and the means follow -/

section Follow

variable {S : ∀ v, Matrix (m v) (m v) ℂ} {h : ∀ v, m v → ℂ} {r : ℝ} {X : ℕ → Messages m s t}

omit [Fintype I] [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] [DecidableEq ι] in
theorem load_smul (a : ℂ) (Z : Messages m s t) (v : I) : load (a • Z) v = a • load Z v := by
  have h1 : ∀ (u : I) (M : Matrix (m u) (m u) ℂ), (Pi.single u (a • M) : ∀ v, Matrix (m v) (m v) ℂ) = a • Pi.single u M := fun u M => by
    funext v
    by_cases hv : v = u
    · subst hv; rw [Pi.smul_apply, Pi.single_eq_same, Pi.single_eq_same]
    · rw [Pi.smul_apply, Pi.single_eq_of_ne hv, Pi.single_eq_of_ne hv, smul_zero]
  simp only [load, Prod.smul_fst, Prod.smul_snd, Pi.smul_apply, h1, ← smul_add, ← Finset.smul_sum]

theorem mulVec_zero_tendsto {n k : Type*} [Fintype n] [Fintype k] {A : ℕ → Matrix k n ℂ} (h1 : Tendsto A atTop (𝓝 0)) (b : n → ℂ) : Tendsto (fun k => A k *ᵥ b) atTop (𝓝 0) := by
  refine tendsto_pi_nhds.2 fun i => ?_
  have h2 := tendsto_finsetSum (Finset.univ : Finset n) fun j _ => (tendsto_pi_nhds.1 (tendsto_pi_nhds.1 h1 i) j).mul_const (b j)
  simpa [mulVec, dotProduct] using h2

theorem mulVec_const_tendsto {n k : Type*} [Fintype n] [Fintype k] (A : Matrix k n ℂ) {b : ℕ → n → ℂ} (h1 : Tendsto b atTop (𝓝 0)) : Tendsto (fun k => A *ᵥ b k) atTop (𝓝 0) := by
  refine tendsto_pi_nhds.2 fun i => ?_
  have h2 := tendsto_finsetSum (Finset.univ : Finset n) fun j _ => (tendsto_pi_nhds.1 h1 j).const_mul (A i j)
  simpa [mulVec, dotProduct] using h2

/-- The error of an inverse, in units of a number `a k`. -/
theorem inv_error {n : Type*} [Fintype n] [DecidableEq n] {A : ℕ → Matrix n n ℂ} {B : Matrix n n ℂ} (hA : ∀ k, (A k).PosDef) (hB : B.PosDef) (h1 : Tendsto A atTop (𝓝 B)) {a : ℕ → ℂ} (h2 : Tendsto (fun k => a k • (A k - B)) atTop (𝓝 0)) :
    Tendsto (fun k => a k • ((A k)⁻¹ - B⁻¹)) atTop (𝓝 0) := by
  have h3 : ∀ k, a k • ((A k)⁻¹ - B⁻¹) = -((A k)⁻¹ * (a k • (A k - B)) * B⁻¹) := fun k => by
    rw [Matrix.mul_smul, Matrix.smul_mul, ← smul_neg, Matrix.mul_sub, Matrix.sub_mul, nonsing_inv_mul _ (VectorLoop.det_unit (hA k)), Matrix.one_mul, Matrix.mul_assoc, mul_nonsing_inv _ (VectorLoop.det_unit hB), Matrix.mul_one, neg_sub]
  have h4 := (((inv_tendsto hB h1).mul h2).mul_const B⁻¹).neg
  rw [Matrix.mul_zero, Matrix.zero_mul, neg_zero] at h4
  exact h4.congr fun k => (h3 k).symm

omit [Fintype I] [DecidableEq ι] in
/-- The error of one step for the potentials that comes from the precisions, in units of `a k`. -/
theorem nextPot_error (h0 : 0 ≤ x) (hp : ∀ v, (S v - load x v).PosDef) (hb : ∀ k, X k ≤ x) (hX : Tendsto X atTop (𝓝 x)) {a : ℕ → ℂ} (ha : Tendsto (fun k => a k • (X k - x)) atTop (𝓝 0)) (ν : Potentials m s t) :
    Tendsto (fun k => a k • (nextPot S R h (X k) ν - nextPot S R h x ν)) atTop (𝓝 0) := by
  have pX : ∀ k i, (atStart S (X k) i).PosDef ∧ (atEnd S (X k) i).PosDef := fun k i => ⟨posDef_of_le (cavity_pos h0 hp i).1 (cavity_anti (hb k) i).1, posDef_of_le (cavity_pos h0 hp i).2 (cavity_anti (hb k) i).2⟩
  have hs : ∀ i, Continuous fun x : Messages m s t => atStart S x i := fun i => by unfold atStart; exact (continuous_const.sub (continuous_load (s i))).add (by fun_prop)
  have ht : ∀ i, Continuous fun x : Messages m s t => atEnd S x i := fun i => by unfold atEnd; exact (continuous_const.sub (continuous_load (t i))).add (by fun_prop)
  have s1 : ∀ i, Tendsto (fun k => a k • (atStart S (X k) i - atStart S x i)) atTop (𝓝 0) := fun i => by
    have h1 : Continuous fun Z : Messages m s t => -load Z (s i) + Z.1 i := (continuous_load (s i)).neg.add (by fun_prop)
    have h2 := (h1.tendsto 0).comp ha
    have e0 : -load (0 : Messages m s t) (s i) + (0 : Messages m s t).1 i = 0 := by simp [load]
    rw [e0] at h2
    refine h2.congr fun k => ?_
    simp only [Function.comp, load_smul, load_sub, atStart, Prod.smul_fst, Prod.fst_sub, Pi.smul_apply, Pi.sub_apply, ← smul_neg, ← smul_add]
    congr 1; abel
  have s2 : ∀ i, Tendsto (fun k => a k • (atEnd S (X k) i - atEnd S x i)) atTop (𝓝 0) := fun i => by
    have h1 : Continuous fun Z : Messages m s t => -load Z (t i) + Z.2 i := (continuous_load (t i)).neg.add (by fun_prop)
    have h2 := (h1.tendsto 0).comp ha
    have e0 : -load (0 : Messages m s t) (t i) + (0 : Messages m s t).2 i = 0 := by simp [load]
    rw [e0] at h2
    refine h2.congr fun k => ?_
    simp only [Function.comp, load_smul, load_sub, atEnd, Prod.smul_snd, Prod.snd_sub, Pi.smul_apply, Pi.sub_apply, ← smul_neg, ← smul_add]
    congr 1; abel
  have h1 : ∀ i, Tendsto (fun k => (a k • (nextPot S R h (X k) ν - nextPot S R h x ν)).1 i) atTop (𝓝 0) := fun i => by
    have h2 := (mulVec_const_tendsto (R i) (mulVec_zero_tendsto (inv_error (fun k => (pX k i).2) (cavity_pos h0 hp i).2 (((ht i).tendsto x).comp hX) (s2 i)) (h (t i) + (loadPot ν (t i) - ν.2 i)))).neg
    rw [neg_zero] at h2
    refine h2.congr fun k => ?_
    change _ = a k • (-((R i * (atEnd S (X k) i)⁻¹) *ᵥ (h (t i) + (loadPot ν (t i) - ν.2 i))) - -((R i * (atEnd S x i)⁻¹) *ᵥ (h (t i) + (loadPot ν (t i) - ν.2 i))))
    rw [smul_mulVec, sub_mulVec, mulVec_smul, mulVec_sub, mulVec_mulVec, mulVec_mulVec, ← smul_neg]; congr 1; abel
  have h2 : ∀ i, Tendsto (fun k => (a k • (nextPot S R h (X k) ν - nextPot S R h x ν)).2 i) atTop (𝓝 0) := fun i => by
    have h2 := (mulVec_const_tendsto (R i)ᴴ (mulVec_zero_tendsto (inv_error (fun k => (pX k i).1) (cavity_pos h0 hp i).1 (((hs i).tendsto x).comp hX) (s1 i)) (h (s i) + (loadPot ν (s i) - ν.1 i)))).neg
    rw [neg_zero] at h2
    refine h2.congr fun k => ?_
    change _ = a k • (-(((R i)ᴴ * (atStart S (X k) i)⁻¹) *ᵥ (h (s i) + (loadPot ν (s i) - ν.1 i))) - -(((R i)ᴴ * (atStart S x i)⁻¹) *ᵥ (h (s i) + (loadPot ν (s i) - ν.1 i))))
    rw [smul_mulVec, sub_mulVec, mulVec_smul, mulVec_sub, mulVec_mulVec, mulVec_mulVec, ← smul_neg]; congr 1; abel
  exact (tendsto_pi_nhds.2 h1).prodMk_nhds (tendsto_pi_nhds.2 h2)

/-- An error divided by the powers of `r`, as a norm and as a vector. -/
theorem norm_iff {E : Type*} [NormedAddCommGroup E] [NormedSpace ℂ E] (hr : 0 < r) (e : ℕ → E) : Tendsto (fun k => ‖e k‖ / r ^ k) atTop (𝓝 0) ↔ Tendsto (fun k => ((r : ℂ) ^ k)⁻¹ • e k) atTop (𝓝 0) := by
  rw [tendsto_zero_iff_norm_tendsto_zero (f := fun k => ((r : ℂ) ^ k)⁻¹ • e k)]
  refine tendsto_congr fun k => ?_
  rw [norm_smul, norm_inv, norm_pow, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hr, div_eq_inv_mul]

omit [Fintype I] [DecidableEq ι] in
/-- **The potentials follow the precisions, with a rate.** If the error divided by `r ^ k` tends to zero for the precisions, and for the potentials from every start with the precisions at their fixed point, then it does for the
potentials with the changing precisions. -/
theorem follow_rate (h0 : 0 ≤ x) (hp : ∀ v, (S v - load x v).PosDef) {ν : Potentials m s t} (hν : nextPot S R h x ν = ν) {η : ℝ} (hr : 0 < r) (hc : ∀ κ, Tendsto (fun k => ‖(damp η (nextPot S R h x))^[k] κ - ν‖ / r ^ k) atTop (𝓝 0))
    (hb : ∀ k, X k ≤ x) (hX : Tendsto X atTop (𝓝 x)) (ha : Tendsto (fun k => ((r : ℂ) ^ k)⁻¹ • (X k - x)) atTop (𝓝 0)) {N : ℕ → Potentials m s t} (hN : ∀ k, N (k + 1) = damp η (nextPot S R h (X k)) (N k)) :
    Tendsto (fun k => ‖N k - ν‖ / r ^ k) atTop (𝓝 0) := by
  have hr' : (r : ℂ) ≠ 0 := by exact_mod_cast hr.ne'
  rw [norm_iff hr]
  have c1 : ∀ κ, Tendsto (fun k => nextPot S R 0 (X k) κ) atTop (𝓝 (nextPot S R 0 x κ)) := fun κ => (continuousAt_nextPot h0 hp κ).tendsto.comp hX
  refine perturbed (f := fun k => (r : ℂ)⁻¹ • ((1 - (η : ℂ)) • 1 + (η : ℂ) • homog S R (X k))) (g := (r : ℂ)⁻¹ • ((1 - (η : ℂ)) • 1 + (η : ℂ) • homog S R x))
      (d := fun k => ((r : ℂ)⁻¹ * (η : ℂ)) • (((r : ℂ) ^ k)⁻¹ • (nextPot S R h (X k) ν - nextPot S R h x ν)))
    (fun κ => ?_) (fun κ => ?_) ?_ fun k => ?_
  · simp only [LinearMap.add_apply, LinearMap.smul_apply, one_apply_eq_self]
    exact (tendsto_const_nhds.add ((c1 κ).const_smul _)).const_smul _
  · have h1 := (norm_iff hr _).1 (hc (ν + κ))
    refine h1.congr fun k => ?_
    rw [damp_iterate (nextPot_eq hν), smul_pow, LinearMap.smul_apply, inv_pow, add_sub_cancel_left, add_sub_cancel_left]
  · have h1 := (nextPot_error (h := h) (R := R) h0 hp hb hX ha ν).const_smul ((r : ℂ)⁻¹ * (η : ℂ))
    rwa [smul_zero] at h1
  · rw [hN, damp, nextPot_affine (X k) ν (N k), hν]
    simp only [LinearMap.add_apply, LinearMap.smul_apply, one_apply_eq_self, map_smul]
    have e1 : ((r : ℂ) ^ (k + 1))⁻¹ = (r : ℂ)⁻¹ * ((r : ℂ) ^ k)⁻¹ := by rw [pow_succ, mul_inv, mul_comm]
    rw [e1]
    module

omit [Fintype I] [DecidableEq ι] in
/-- The error of the means has the same rate. -/
theorem mean_rate (hp : ∀ v, (S v - load x v).PosDef) {ν : Potentials m s t} (hb : ∀ k, X k ≤ x) (hX : Tendsto X atTop (𝓝 x)) (hr : 0 < r) (ha : Tendsto (fun k => ((r : ℂ) ^ k)⁻¹ • (X k - x)) atTop (𝓝 0)) {N : ℕ → Potentials m s t}
    (hN : Tendsto (fun k => ‖N k - ν‖ / r ^ k) atTop (𝓝 0)) (v : I) : Tendsto (fun k => ‖mean S h (X k) (N k) v - mean S h x ν v‖ / r ^ k) atTop (𝓝 0) := by
  rw [norm_iff hr] at hN ⊢
  have pX : ∀ k, (S v - load (X k) v).PosDef := fun k => belief_pos hp (hb k) v
  have a1 : Tendsto (fun k => (S v - load (X k) v)⁻¹) atTop (𝓝 (S v - load x v)⁻¹) := inv_tendsto (hp v) ((((continuous_load v).tendsto x).comp hX).const_sub (S v))
  have a2 := ((continuous_loadPot v).tendsto (0 : Potentials m s t)).comp hN
  have a3 := ((continuous_load v).tendsto (0 : Messages m s t)).comp ha
  have z1 : loadPot (0 : Potentials m s t) v = 0 := by simp [loadPot]
  have z2 : load (0 : Messages m s t) v = 0 := by simp [load]
  rw [z1] at a2; rw [z2] at a3
  have a4 := mulVec_tendsto a1 (a2.add (mulVec_zero_tendsto a3 (mean S h x ν v)))
  rw [add_zero, mulVec_zero] at a4
  refine a4.congr fun k => ?_
  have e1 : (S v - load x v) *ᵥ mean S h x ν v = h v + loadPot ν v := by rw [mean, mulVec_mulVec, mul_nonsing_inv _ (VectorLoop.det_unit (hp v)), one_mulVec]
  have e2 : loadPot (N k - ν) v = loadPot (N k) v - loadPot ν v := by
    have := loadPot_add (N k - ν) ν v
    rw [sub_add_cancel] at this
    exact eq_sub_of_add_eq this.symm
  simp only [Function.comp, loadPot_smul, load_smul, load_sub, Pi.sub_apply, smul_mulVec, ← smul_add, mulVec_smul, e2]
  congr 1
  have e3 : loadPot (N k) v - loadPot ν v + (load (X k) v - load x v) *ᵥ mean S h x ν v = (h v + loadPot (N k) v) - (S v - load (X k) v) *ᵥ mean S h x ν v := by
    have e4 : (load (X k) v - load x v) *ᵥ mean S h x ν v = (S v - load x v) *ᵥ mean S h x ν v - (S v - load (X k) v) *ᵥ mean S h x ν v := by rw [← sub_mulVec]; congr 1; abel
    rw [e4, e1]; abel
  rw [e3, mulVec_sub, mulVec_mulVec, nonsing_inv_mul _ (VectorLoop.det_unit (pX k)), one_mulVec]; rfl

end Follow

omit [Fintype I] [DecidableEq I] [Fintype ι] [DecidableEq ι] in
/-- An error between zero and `D k` times the squares of the couplings is small compared with `r ^ k` if `D k` is. -/
theorem level_small {E : ℕ → Messages m s t} {D : ℕ → ℝ} {r : ℝ} (hr : 0 < r) (h0 : ∀ k, 0 ≤ E k) (h1 : ∀ k, E k ≤ level m s t c (D k))
    (hD : Tendsto (fun k => D k / r ^ k) atTop (𝓝 0)) : Tendsto (fun k => ((r : ℂ) ^ k)⁻¹ • E k) atTop (𝓝 0) := by
  have key : ∀ (b : ℝ) (z : ℕ → ℂ), (∀ k, ‖z k‖ ≤ 2 * (D k * b)) → Tendsto (fun k => ((r : ℂ) ^ k)⁻¹ * z k) atTop (𝓝 0) := fun b z hz => by
    refine squeeze_zero_norm (a := fun k => D k / r ^ k * (2 * b)) (fun k => ?_) (by simpa using hD.mul_const (2 * b))
    rw [norm_mul, norm_inv, norm_pow, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hr]
    have h2 : 0 < r ^ k := by positivity
    calc (r ^ k)⁻¹ * ‖z k‖ ≤ (r ^ k)⁻¹ * (2 * (D k * b)) := mul_le_mul_of_nonneg_left (hz k) (by positivity)
      _ = D k / r ^ k * (2 * b) := by ring
  refine Tendsto.prodMk_nhds (tendsto_pi_nhds.2 fun i => tendsto_pi_nhds.2 fun a => tendsto_pi_nhds.2 fun b => ?_) (tendsto_pi_nhds.2 fun i => tendsto_pi_nhds.2 fun a => tendsto_pi_nhds.2 fun b => ?_)
  · exact key (c i ^ 2) (fun k => (E k).1 i a b) fun k => entry_le ((h0 k).1 i) ((h1 k).1 i) a b
  · exact key (c i ^ 2) (fun k => (E k).2 i a b) fun k => entry_le ((h0 k).2 i) ((h1 k).2 i) a b

/-- **How fast sweeps for both converge.** The condition is the one of `damping_vector`, but at each end of an edge the squares of the other bounds add up to at most `q * (1 - q)` with `q < 1 / 2`, so to less than `1 / 4`. The
joint precision is at least `δ` times the identity. Each sweep
updates the precisions with a damping `θ` and the potentials with a damping `η < 1 / 15`. Then the error of the precisions is bounded after every sweep, and the errors of the potentials and of the means, divided by `r ^ k`, tend to
zero from every start of the potentials, for every `r` that is
at least `1 - η * (1 - 15 * η) * δ / 1350` and larger than `1 - θ * (1 - 2 * q) / (1 - q)`. -/
theorem together_rate (hst : ∀ i, s i ≠ t i) (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 7 / 20) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) {q : ℝ} (hq0 : 0 ≤ q) (hq : q < 1 / 2)
    (h1 : ∀ i, around s t (fun j => c j ^ 2) (s i) - c i ^ 2 ≤ q * (1 - q))
    (h2 : ∀ i, around s t (fun j => c j ^ 2) (t i) - c i ^ 2 ≤ q * (1 - q)) (hM : (mixed s t R c).PosDef) {δ : ℝ} (hδ0 : 0 < δ) (hδ : (δ : ℂ) • 1 ≤ whole s t (ones m) R) (h : ∀ v, m v → ℂ) :
    ∃ (x : Messages m s t) (ν : Potentials m s t) (μ : ∀ v, m v → ℂ), (∀ v, (ones m v - load x v).PosDef) ∧ (whole s t (ones m) R *ᵥ fun z => μ z.1 z.2) = (fun z => h z.1 z.2) ∧ ∀ θ η : ℝ, 0 < θ → θ ≤ 1 → 0 < η → η < 1 / 15 → ∀ κ,
      (∀ k, 0 ≤ x - ((sweep (ones m) R h θ η)^[k] (0, κ)).1 ∧ x - ((sweep (ones m) R h θ η)^[k] (0, κ)).1 ≤ level m s t c ((1 - θ * (1 - 2 * q) / (1 - q)) ^ k * (1 / (1 - q)))) ∧
      ∀ r : ℝ, 1 - η * (1 - 15 * η) * δ / 1350 ≤ r → 1 - θ * (1 - 2 * q) / (1 - q) < r → Tendsto (fun k => ‖((sweep (ones m) R h θ η)^[k] (0, κ)).2 - ν‖ / r ^ k) atTop (𝓝 0) ∧
        ∀ v, Tendsto (fun k => ‖mean (ones m) h ((sweep (ones m) R h θ η)^[k] (0, κ)).1 ((sweep (ones m) R h θ η)^[k] (0, κ)).2 v - μ v‖ / r ^ k) atTop (𝓝 0) := by
  have hq4 : q * (1 - q) ≤ 1 / 4 := by nlinarith [sq_nonneg (q - 1 / 2)]
  have g1 := fun i => (h1 i).trans hq4
  have g2 := fun i => (h2 i).trans hq4
  have hp1 : 0 < 1 - q := by linarith
  obtain ⟨x, a1, a2, a3, a4, -⟩ := precisions hc0 hc hR g1 g2
  obtain ⟨x', b1, b2, b3⟩ := damping_rate hst hc0 hc hR g1 g2 hM hδ0 hδ
  obtain rfl := tendsto_nhds_unique a1 b1
  obtain ⟨ν, hν, b4⟩ := b3 h
  have hl : x ≤ level m s t c (1 / (1 - q)) := by
    obtain ⟨-, -, u3⟩ := upper_level (m := m) hc0 hR (by linarith) h1 h2
    have hU : Upper (ones m) R (level m s t c (1 / (1 - q))) := by
      refine ⟨⟨fun i => ?_, fun i => ?_⟩, fun v => ?_, u3⟩
      · exact Matrix.nonneg_iff_posSemidef.2 (smul_one_pos (by have := hc0 i; positivity)).posSemidef
      · exact Matrix.nonneg_iff_posSemidef.2 (smul_one_pos (by have := hc0 i; positivity)).posSemidef
      · have e : ones m v - load (level m s t c (1 / (1 - q))) v = ((1 - 1 / (1 - q) * around s t (fun j => c j ^ 2) v : ℝ) : ℂ) • 1 := by rw [load_level]; simp only [ones]; push_cast; module
        rw [e]
        refine smul_one_pos ?_
        rw [one_div_mul_eq_div, sub_pos, div_lt_one hp1]
        by_cases hv : ∃ i, s i = v ∨ t i = v
        · have h4 : ∀ i, c i ^ 2 ≤ 49 / 400 := fun i => by nlinarith [hc0 i, hc i]
          obtain ⟨i, rfl | rfl⟩ := hv
          · nlinarith [h1 i, h4 i]
          · nlinarith [h2 i, h4 i]
        · push Not at hv
          rw [around, Finset.sum_eq_zero fun i _ => by rw [ite_eq_right (hv i).1, ite_eq_right (hv i).2, add_zero]]; exact hp1
    obtain ⟨x', c1, -, -, -, c2⟩ := messages_converge hU
    obtain rfl := tendsto_nhds_unique a1 c1
    exact c2 _ hU
  refine ⟨x, ν, mean (ones m) h x ν, a4, exact_means a2 a3 a4 hν, fun θ η t0 t1 e0 e1 κ => ?_⟩
  obtain ⟨P, hP⟩ : ∃ P : ℕ → Messages m s t × Potentials m s t, P = fun k => (sweep (ones m) R h θ η)^[k] (0, κ) := ⟨_, rfl⟩
  have p1 : ∀ k, (P k).1 = (dampNext (ones m) R θ)^[k] 0 := fun k => by
    rw [hP]
    induction k with
    | zero => rfl
    | succ k ih => simp only at ih ⊢; rw [Function.iterate_succ_apply', Function.iterate_succ_apply', sweep, ih]
  have p2 : ∀ k, (P (k + 1)).2 = damp η (nextPot (ones m) R h (P k).1) (P k).2 := fun k => by rw [hP]; simp only; rw [Function.iterate_succ_apply', sweep]
  have p3 : ∀ k, 0 ≤ x - (P k).1 ∧ x - (P k).1 ≤ level m s t c ((1 - θ * (1 - 2 * q) / (1 - q)) ^ k * (1 / (1 - q))) := fun k => by
    rw [p1]; exact precision_rate hc0 hR hq0 (by linarith) h1 h2 a2 a3 a4 hl t0.le t1 k
  have p4 : Tendsto (fun k => (P k).1) atTop (𝓝 x) := (precisions_damped a2 a3 a4 a1 t0 t1).congr fun k => (p1 k).symm
  have e2 : ∀ k, (sweep (ones m) R h θ η)^[k] (0, κ) = P k := fun k => by rw [hP]
  simp only [e2]
  refine ⟨p3, fun r r1 r2 => ?_⟩
  have hρ : 0 ≤ 1 - θ * (1 - 2 * q) / (1 - q) := by
    rw [sub_nonneg, div_le_one hp1]; nlinarith
  have hr : 0 < r := hρ.trans_lt r2
  have q1 : Tendsto (fun k => ((r : ℂ) ^ k)⁻¹ • ((P k).1 - x)) atTop (𝓝 0) := by
    have h3 := (level_small hr (fun k => (p3 k).1) (fun k => (p3 k).2) (by
      have h4 := (tendsto_pow_atTop_nhds_zero_of_lt_one (div_nonneg hρ hr.le) ((div_lt_one hr).2 r2)).mul_const (1 / (1 - q))
      rw [zero_mul] at h4
      refine h4.congr fun k => ?_
      rw [div_pow]; ring)).neg
    rw [neg_zero] at h3
    refine h3.congr fun k => ?_
    rw [← smul_neg, neg_sub]
  have hb : ∀ k, (P k).1 ≤ x := fun k => sub_nonneg.1 (p3 k).1
  have q2 : Tendsto (fun k => ‖(P k).2 - ν‖ / r ^ k) atTop (𝓝 0) := by
    rcases subsingleton_or_nontrivial (Potentials m s t) with hE | hE
    · have e : ∀ V : Potentials m s t, V = 0 := fun V => Subsingleton.elim _ _
      refine tendsto_const_nhds.congr fun k => ?_
      rw [e (_ - ν), norm_zero, zero_div]
    have hδ1 : δ ≤ 1 := by
      have hne : ∃ v, Nonempty (m v) := by
        by_contra h
        rw [not_exists] at h
        exact not_subsingleton (Potentials m s t) ⟨fun V W => Prod.ext (funext fun i => funext fun a => (h _ ⟨a⟩).elim) (funext fun i => funext fun a => (h _ ⟨a⟩).elim)⟩
      obtain ⟨v, hv⟩ := hne
      exact margin_le hst hδ v
    have hβ0 : 0 < η * (1 - 15 * η) := mul_pos e0 (by linarith)
    have hβ1 : η * (1 - 15 * η) ≤ 1 := by nlinarith
    have hr0 : 0 < 1 - η * (1 - 15 * η) * δ / 1350 := by nlinarith [mul_le_mul hβ1 hδ1 hδ0.le zero_le_one]
    refine follow_rate a3 a4 hν hr (fun κ => ?_) hb p4 q1 p2
    refine squeeze_zero (fun k => by positivity) (fun k => ?_) (b4 η e0 e1 κ)
    exact div_le_div_of_nonneg_left (norm_nonneg _) (pow_pos hr0 k) (pow_le_pow_left₀ hr0.le r1 k)
  exact ⟨q2, mean_rate a4 hb p4 hr q1 q2⟩

/-! ### Without a gap below one quarter -/

/-- The coupling of the example, the square root of one twelfth. -/
noncomputable def a₅ : ℝ := √(1 / 12)

/-- Five variables of dimension one, with the coupling `a₅` between each two. -/
noncomputable def R₅ : ∀ _ : Edge (Fin 5), Matrix Unit Unit ℂ := fun _ => (a₅ : ℂ) • 1

theorem a_sq : a₅ ^ 2 = 1 / 12 := Real.sq_sqrt (by norm_num)

theorem a_pos : 0 < a₅ := Real.sqrt_pos.2 (by norm_num)

theorem a_lt : a₅ < 3 / 10 := by nlinarith [a_sq, a_pos]

theorem around_five (b : ℝ) (v : Fin 5) : around src dst (fun _ : Edge (Fin 5) => b) v = 4 * b := by
  have h1 := pair_sum (I := Fin 5) (fun _ => b) v
  have h2 : (Finset.univ.filter fun u : Fin 5 => u ≠ v).card = 4 := (by decide : ∀ v : Fin 5, (Finset.univ.filter fun u : Fin 5 => u ≠ v).card = 4) v
  rw [Finset.sum_const, h2] at h1
  rw [around, h1]; simp

/-- The messages that are the number `b` everywhere. -/
noncomputable def flat (b : ℝ) : Messages (fun _ : Fin 5 => Unit) src dst := (fun _ => (b : ℂ) • 1, fun _ => (b : ℂ) • 1)

theorem next_flat {b : ℝ} (hb : b < 1 / 3) : next (ones fun _ => Unit) R₅ (flat b) = flat (1 / 12 / (1 - 3 * b)) := by
  have hl : ∀ v, load (flat b) v = ((4 * b : ℝ) : ℂ) • 1 := fun v => by rw [← around_five, ← load_const (m := fun _ : Fin 5 => Unit) (fun _ : Edge (Fin 5) => b) v]; rfl
  have h0 : (0 : ℝ) < 1 - 3 * b := by linarith
  have h1 : (((1 - 3 * b : ℝ) : ℂ)) ≠ 0 := by exact_mod_cast h0.ne'
  have hs : ∀ i, atStart (ones fun _ : Fin 5 => Unit) (flat b) i = ((1 - 3 * b : ℝ) : ℂ) • 1 := fun i => by rw [atStart, hl]; simp only [ones, flat]; push_cast; module
  have he : ∀ i, atEnd (ones fun _ : Fin 5 => Unit) (flat b) i = ((1 - 3 * b : ℝ) : ℂ) • 1 := fun i => by rw [atEnd, hl]; simp only [ones, flat]; push_cast; module
  have hi : (((1 - 3 * b : ℝ) : ℂ) • (1 : Matrix Unit Unit ℂ))⁻¹ = (((1 - 3 * b : ℝ) : ℂ)⁻¹) • 1 := inv_eq_right_inv (by rw [smul_mul_smul_comm, Matrix.mul_one, mul_inv_cancel₀ h1, one_smul])
  have ha : (a₅ : ℂ) * a₅ = ((1 / 12 : ℝ) : ℂ) := by rw [← a_sq]; push_cast; ring
  have hRs : ((a₅ : ℂ) • (1 : Matrix Unit Unit ℂ))ᴴ = (a₅ : ℂ) • 1 := by rw [conjTranspose_smul, conjTranspose_one, Complex.star_def, Complex.conj_ofReal]
  have e : ((a₅ : ℂ) • (1 : Matrix Unit Unit ℂ)) * ((((1 - 3 * b : ℝ) : ℂ)⁻¹) • 1) * ((a₅ : ℂ) • 1) = ((1 / 12 / (1 - 3 * b) : ℝ) : ℂ) • 1 := by
    rw [smul_mul_smul_comm, smul_mul_smul_comm, Matrix.mul_one, Matrix.mul_one]
    congr 1
    rw [mul_right_comm, ha]; push_cast; ring
  refine Prod.ext (funext fun i => ?_) (funext fun i => ?_)
  · change (a₅ : ℂ) • (1 : Matrix Unit Unit ℂ) * (atEnd (ones fun _ => Unit) (flat b) i)⁻¹ * ((a₅ : ℂ) • (1 : Matrix Unit Unit ℂ))ᴴ = _
    rw [he, hi, hRs, e]; rfl
  · change ((a₅ : ℂ) • (1 : Matrix Unit Unit ℂ))ᴴ * (atStart (ones fun _ => Unit) (flat b) i)⁻¹ * ((a₅ : ℂ) • (1 : Matrix Unit Unit ℂ)) = _
    rw [hs, hi, hRs, e]; rfl

/-- **The precisions of the example after `k` sweeps.** -/
theorem iterate_five (k : ℕ) : (next (ones fun _ => Unit) R₅)^[k] 0 = flat (1 / 6 - 1 / (6 * (k + 1))) := by
  induction k with
  | zero => simp [flat]; rfl
  | succ k ih =>
    have h1 : (0 : ℝ) < 1 / (6 * (k + 1)) := by positivity
    rw [Function.iterate_succ_apply', ih, next_flat (by linarith)]
    congr 1
    have h2 : (k : ℝ) + 1 ≠ 0 := by positivity
    have h3 : (k : ℝ) + 1 + 1 ≠ 0 := by positivity
    have h4 : 1 - 3 * (1 / 6 - 1 / (6 * ((k : ℝ) + 1))) = (k + 1 + 1) / (2 * (k + 1)) := by field_simp; ring
    rw [h4]; push_cast; field_simp; ring

/-- **The condition of `damping_vector` alone gives no rate.** The example meets all of it, with sums of squares of exactly `1 / 4`. The error of the precisions after `k` sweeps without damping is `1 / (6 * (k + 1))`, and divided
by the powers of any number below one it grows without bound. -/
theorem critical : (0 < a₅ ∧ a₅ ≤ 7 / 20) ∧ (∀ i, (R₅ i)ᴴ * R₅ i ≤ ((a₅ ^ 2 : ℝ) : ℂ) • 1) ∧ (∀ v, around src dst (fun _ : Edge (Fin 5) => a₅ ^ 2) v - a₅ ^ 2 = 1 / 4) ∧ (mixed (m := fun _ : Fin 5 => Unit) src dst R₅ fun _ => a₅).PosDef ∧
    (∀ k : ℕ, (next (ones fun _ => Unit) R₅)^[k] 0 = flat (1 / 6 - 1 / (6 * (k +
        1)))) ∧ Tendsto (fun k => (next (ones fun _ => Unit) R₅)^[k] 0) atTop (𝓝 (flat (1 / 6))) ∧ ∀ r : ℝ, 0 < r → r < 1 → Tendsto (fun k : ℕ => 1 / (6 * ((k : ℝ) + 1)) / r ^ k) atTop atTop := by
  refine ⟨⟨a_pos, by linarith [a_lt]⟩, fun i => le_of_eq ?_, fun v => by rw [around_five, a_sq]; norm_num, ?_, iterate_five, ?_, fun r r0 r1 => ?_⟩
  · rw [R₅, conjTranspose_smul, conjTranspose_one, Complex.star_def, Complex.conj_ofReal, smul_mul_smul_comm, Matrix.mul_one]; push_cast; rw [sq]
  · obtain ⟨J, hJ⟩ : ∃ J : Matrix (Fin 5) (Fin 5) ℝ, J = .of fun u v => if u = v then 2 / 3 - 2 * a₅ else a₅ / 2 - 1 / 12 := ⟨_, rfl⟩
    have e1 : mixed (m := fun _ : Fin 5 => Unit) src dst R₅ (fun _ => a₅) = whole src dst (own J) (coupling J) := by
      rw [mixed]
      congr 1
      · funext v
        have e3 : 1 - 4 * (a₅ * (1 / 2 + a₅)) = 2 / 3 - 2 * a₅ := by linear_combination (-4 : ℝ) * a_sq
        rw [around_five, own, hJ, of_apply, ite_eq_left rfl, e3]
        ext i j
        simp [MeanConvergence.one]
      · funext i
        have e3 : (1 / 2 - a₅) * a₅ = a₅ / 2 - 1 / 12 := by linear_combination (-1 : ℝ) * a_sq
        rw [coupling, hJ, of_apply, ite_eq_right i.2.ne, R₅, smul_smul, ← Complex.ofReal_mul, e3]
        ext u v
        simp [MeanConvergence.one]
    have hJs : Jᵀ = J := by rw [hJ]; ext u v; simp [eq_comm]
    have e2 : whole src dst (own J) (coupling J) = ((3 / 4 - 5 / 2 * a₅ : ℝ) : ℂ) • (1 : Matrix (Σ _ : Fin 5, Unit) (Σ _ : Fin 5, Unit) ℂ) + ((a₅ / 2 - 1 / 12 : ℝ) : ℂ) • vecMulVec (fun _ => 1) (star fun _ => 1) := by
      rw [whole_pair hJs, hJ]
      ext ⟨u, i⟩ ⟨v, j⟩
      by_cases h : u = v
      · subst h; simp [vecMulVec_apply]; ring
      · have : (⟨u, i⟩ : Σ _ : Fin 5, Unit) ≠ ⟨v, j⟩ := fun h1 => h (congrArg Sigma.fst h1)
        simp [vecMulVec_apply, h, this]
    rw [e1, e2]
    have h6 : 1 / 6 < a₅ := by nlinarith [a_sq, a_pos]
    exact (smul_one_pos (by linarith [a_lt])).add_posSemidef ((posSemidef_vecMulVec_self_star _).smul (by exact_mod_cast (by linarith : (0 : ℝ) ≤ a₅ / 2 - 1 / 12)))
  · have h1 : Continuous flat := by
      have : Continuous fun b : ℝ => (b : ℂ) • (1 : Matrix Unit Unit ℂ) := Complex.continuous_ofReal.smul continuous_const
      exact (continuous_pi fun _ => this).prodMk (continuous_pi fun _ => this)
    have h2 : Tendsto (fun k : ℕ => (1 : ℝ) / 6 - 1 / 6 * (1 / ((k : ℝ) + 1))) atTop (𝓝 (1 / 6)) := by
      have h3 := ((tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).const_mul (1 / 6)).const_sub (1 / 6)
      rwa [mul_zero, sub_zero] at h3
    refine ((h1.tendsto _).comp h2).congr fun k => ?_
    rw [iterate_five, Function.comp]; congr 1; field_simp
  · have h1 : Tendsto (fun k : ℕ => 6 * ((k : ℝ) + 1) * r ^ k) atTop (𝓝[>] 0) := by
      refine tendsto_nhdsWithin_iff.2 ⟨?_, Eventually.of_forall fun k => by simp only [Set.mem_Ioi]; positivity⟩
      have h2 := ((tendsto_self_mul_const_pow_of_lt_one r0.le r1).add (tendsto_pow_atTop_nhds_zero_of_lt_one r0.le r1)).const_mul 6
      simp only [add_zero, mul_zero] at h2
      exact h2.congr fun k => by ring
    refine (tendsto_inv_nhdsGT_zero.comp h1).congr fun k => ?_
    simp only [Function.comp]; rw [div_div, one_div]

end Lenticulum.SweepRate
