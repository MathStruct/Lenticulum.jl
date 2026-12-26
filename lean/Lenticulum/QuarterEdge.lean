import Lenticulum.DampingVector
import Lenticulum.QuarterNumbers

/-!
# The inequality for one edge with a coupling up to `1 / 4`

For `QuarterDamping.lean`. `P` is the matrix of the two cavity precisions of an edge, `K` its coupling and `μ` the two means. `edge_weight` is the inequality behind the energy, with the weight
`height c * ((1 - 4 * c) * z + 8 * c * P z)`: for small couplings it is nearly a multiple of the identity, and for the coupling `1 / 4` a multiple of `P`.
-/

open Matrix
open scoped ComplexOrder MatrixOrder

namespace Lenticulum.QuarterEdge

open DampingEdge DampingVector

/-- The height of the weight. For the multiplier `7 / 2` in `edge_weight`, the edge with the precisions `1 / 2` and the largest coupling leaves no other choice. -/
noncomputable def height (c : ℝ) : ℝ := (7 / 2 * (1 - 2 * c) - 1) / ((1 - 2 * c) ^ 2 * (1 + 2 * c))

section Abstract

variable {V : Type*} [AddCommGroup V] [Module ℝ V]

/-- The inequality for a bilinear form `B`, with the coupling `c * J`. -/
theorem abstract {B : LinearMap.BilinForm ℝ V} (hs : ∀ x y, B x y = B y x) (hB : ∀ x, 0 ≤ B x x) {J P : V →ₗ[ℝ] V} (jj : ∀ x y, B (J x) y = B x (J y)) (pp : ∀ x y, B (P x) y = B x (P y)) (j1 : ∀ x, B (J x) (J x) ≤ B x x)
    (p1 : ∀ x, 0 ≤ B (P x - (1 / 2 : ℝ) • x) (x - P x)) {c : ℝ} (c0 : 0 ≤ c) (c1 : c ≤ 1 / 4) {m v z w q : V} (hv : P v = J m) (hw : P w = z + c • J w) (hq : P q = c • (J v - (2 : ℝ) • J m) + z) :
    13 / 50 * ((1 - 2 * c) ^ 2 * (1 + 2 * c)) * B z z ≤ (1 - 2 * c) ^ 2 * (1 + 2 * c) * (B m z + c * B m (J w) + 7 / 2 * ((1 / 2 + c) * B m m - (1 / 2 - c) * B m (J m) - c * B m (J v) - B m z)) +
      (7 / 2 * (1 - 2 * c) - 1) * B ((1 - 4 * c) • z + (8 * c) • P z) (z + J m - c • (J q + (2 * c) • J v)) := by
  obtain ⟨y, hy⟩ : ∃ y, y = m - J m := ⟨_, rfl⟩
  obtain ⟨h, hh⟩ : ∃ h, h = (2 : ℝ) • J m - v := ⟨_, rfl⟩
  obtain ⟨k, hk⟩ : ∃ k, k = J v - (2 : ℝ) • J m := ⟨_, rfl⟩
  obtain ⟨p, hp⟩ : ∃ p, p = P z := ⟨_, rfl⟩
  obtain ⟨j, hj⟩ : ∃ j, j = J w := ⟨_, rfl⟩
  obtain ⟨r, hr⟩ : ∃ r, r = J q := ⟨_, rfl⟩
  have a1 : J m = m - y := by rw [hy]; abel
  have a2 : v = (2 : ℝ) • (m - y) - h := by rw [hh, a1]; abel
  have a3 : J v = k + (2 : ℝ) • (m - y) := by rw [hk, a1]; abel
  rw [← hk] at hq
  rw [← hj] at hw
  rw [a1] at hv
  have fJ := fun r1 r2 r3 r4 : ℝ => j1 (r1 • m + r2 • v + r3 • w + r4 • q)
  have fP := fun r1 r2 r3 r4 : ℝ => p1 (r1 • v + r2 • w + r3 • q + r4 • z)
  have u12 := jj m v
  have u13 := jj m w
  have u14 := jj m q
  have u23 := jj v w
  have u24 := jj v q
  have u34 := jj w q
  have v12 := pp v w
  have v13 := pp v q
  have v14 := pp v z
  have v23 := pp w q
  have v24 := pp w z
  have v34 := pp q z
  simp only [map_add, map_smul, hv, hw, hq, a1, a3, ← hj, ← hr, ← hp] at fJ fP u12 u13 u14 u23 u24 u34 v12 v13 v14 v23 v24 v34 ⊢
  simp only [a2] at fJ fP u12 u13 u14 u23 u24 u34 v12 v13 v14 v23 v24 v34
  have fH := fun r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 : ℝ => hB (r1 • m + r2 • y + r3 • h + r4 • k + r5 • z + r6 • p + r7 • w + r8 • j + r9 • q + r10 • r)
  clear hy hh hk hp hj hr a1 a2 a3 hv hw hq
  simp only [map_add, map_sub, map_smul, LinearMap.add_apply, LinearMap.sub_apply, LinearMap.smul_apply, smul_eq_mul, hs y m, hs h m, hs k m, hs z m, hs p m, hs w m, hs j m, hs q m, hs r m, hs h y, hs k y, hs z y, hs p y, hs w y, hs j y,
      hs q y, hs r y, hs k h, hs z h, hs p h, hs w h, hs j h, hs q h, hs r h, hs z k, hs p k, hs w k, hs j k, hs q k, hs r k, hs p z, hs w z, hs j z, hs q z, hs r z, hs w p, hs j p, hs q p, hs r p, hs j w, hs q w, hs r w, hs q j, hs r j,
      hs r q] at fH fJ fP u12 u13 u14 u23 u24 u34 v12 v13 v14 v23 v24 v34 ⊢
  have key := QuarterNumbers.certificate (mm := B m m) (my := B m y) (mh := B m h) (mk := B m k) (mz := B m z) (mp := B m p) (mw := B m w) (mj := B m j) (mq := B m q) (mr := B m r) (yy := B y y) (yh := B y h) (yk := B y k) (yz := B y z)
      (yp := B y p) (yw := B y w) (yj := B y j) (yq := B y q) (yr := B y r) (hh := B h h) (hk := B h k) (hz := B h z) (hp := B h p) (hw := B h w) (hj := B h j) (hq := B h q) (hr := B h r) (kk := B k k) (kz := B k z) (kp := B k p) (kw :=
      B k w) (kj := B k j) (kq := B k q) (kr := B k r) (zz := B z z) (zp := B z p) (zw := B z w) (zj := B z j) (zq := B z q) (zr := B z r) (pp := B p p) (pw := B p w) (pj := B p j) (pq := B p q) (pr := B p r) (ww := B w w) (wj := B w j)
      (wq := B w q) (wr := B w r) (jj := B j j) (jq := B j q) (jr := B j r) (qq := B q q) (qr := B q r) (rr := B r r) c0 c1 (H := fun r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 => (fH r1 r2 r3 r4 r5 r6 r7 r8 r9 r10).trans_eq (by ring))
      (fun r1 r2 r3 r4 => by linear_combination fJ r1 r2 r3 r4)
    (fun r1 r2 r3 r4 => by linear_combination fP r1 r2 r3 r4) (by linear_combination u12) (by linear_combination u13) (by linear_combination u14) (by linear_combination u23) (by linear_combination u24)
    (by linear_combination u34) (by linear_combination v12) (by linear_combination v13) (by linear_combination v14) (by linear_combination v23) (by linear_combination v24) (by linear_combination v34)
  linear_combination key

end Abstract

variable {n : Type*} [Fintype n]

/-- The real part of the inner product, as a real bilinear form. -/
noncomputable def pairing : LinearMap.BilinForm ℝ (n → ℂ) := LinearMap.mk₂ ℝ (fun x y => (star x ⬝ᵥ y).re) (fun x y z => by rw [star_add, add_dotProduct, Complex.add_re])
  (fun a x y => by simp [star_smul, smul_dotProduct]) (fun x y z => by rw [dotProduct_add, Complex.add_re]) (fun a x y => by simp [dotProduct_smul])

theorem pairing_apply (x y : n → ℂ) : pairing x y = (star x ⬝ᵥ y).re := rfl

/-- A matrix as a real linear map. -/
noncomputable def real (M : Matrix n n ℂ) : (n → ℂ) →ₗ[ℝ] (n → ℂ) := M.mulVecLin.restrictScalars ℝ

theorem real_apply (M : Matrix n n ℂ) (x : n → ℂ) : real M x = M *ᵥ x := rfl

theorem real_symm {M : Matrix n n ℂ} (h : M.IsHermitian) (x y : n → ℂ) : pairing (real M x) y = pairing x (real M y) := by
  rw [pairing_apply, pairing_apply, real_apply, real_apply, re_star, ← re_adjoint M y x, h.eq, re_star]

/-- A Hermitian matrix between `1 / 2` and `1`. -/
theorem between {P : Matrix n n ℂ} (hP : P.IsHermitian) (p1 : ∀ x, len2 x ≤ 2 * rf P x x) (p2 : ∀ x, rf P x x ≤ len2 x) (x : n → ℂ) : 0 ≤ pairing (real P x - (1 / 2 : ℝ) • x) (x - real P x) := by
  have q1 : ∀ x : n → ℂ, pairing x x ≤ 2 * pairing x (real P x) := fun x => by rw [pairing_apply, len2_eq]; exact p1 x
  have q2 : ∀ x : n → ℂ, pairing x (real P x) ≤ pairing x x := fun x => by rw [pairing_apply x x, len2_eq]; exact p2 x
  -- `b` is `(2 P - 1) x`
  obtain ⟨b, hb⟩ : ∃ b, b = (2 : ℝ) • real P x - x := ⟨_, rfl⟩
  have e : real P x = (1 / 2 : ℝ) • (x + b) := by rw [hb]; module
  have a1 := q1 (x - b)
  have a2 := q2 b
  have a3 := real_symm hP b x
  have a4 : ∀ x y : n → ℂ, pairing x y = pairing y x := fun x y => re_star x y
  rw [e] at a3 ⊢
  simp only [map_sub, map_add, map_smul, LinearMap.sub_apply, LinearMap.add_apply, LinearMap.smul_apply, smul_eq_mul, e, a4 b x, a4 (real P b) x] at a1 a2 a3 ⊢
  linarith

/-- **The inequality for one edge**, for couplings up to `1 / 4`. -/
theorem edge_weight {P K : Matrix n n ℂ} {c : ℝ} (hc : 0 < c) (h : c ≤ 1 / 4) (hP : P.IsHermitian) (hK : K.IsHermitian) (p1 : ∀ x, len2 x ≤ 2 * rf P x x) (p2 : ∀ x, rf P x x ≤ len2 x) (k1 : ∀ x, len2 (K *ᵥ x) ≤ c ^ 2 * len2 x)
    {μ z w v u : n → ℂ} (hw : P *ᵥ w = z + K *ᵥ w) (hv : P *ᵥ v = K *ᵥ μ) (hu : P *ᵥ u = P *ᵥ μ - K *ᵥ v - z) :
    13 / 50 / c * len2 z ≤ (star μ ⬝ᵥ (z + K *ᵥ w)).re + height c / c * ((1 - 4 * c) * (star z ⬝ᵥ (z + K *ᵥ u)).re + 8 * c * (star (P *ᵥ z) ⬝ᵥ (z + K *ᵥ u)).re) +
      7 / 2 * (c * (1 / 2 + c) * len2 μ - (1 / 2 - c) * rf K μ μ - (star μ ⬝ᵥ (K *ᵥ v)).re - (star μ ⬝ᵥ z).re) := by
  obtain ⟨a, ha⟩ : ∃ a, a = c⁻¹ := ⟨_, rfl⟩
  have ac : a * c = 1 := by rw [ha]; exact inv_mul_cancel₀ hc.ne'
  have ca : c * a = 1 := by rw [mul_comm, ac]
  obtain ⟨D, hD⟩ : ∃ D, D = (1 - 2 * c) ^ 2 * (1 + 2 * c) := ⟨_, rfl⟩
  have D0 : 0 < D := by rw [hD]; have : 0 < 1 - 2 * c := by linarith
                        positivity
  have key := abstract (B := pairing) (J := a • real K) (P := real P) (fun x y => re_star x y) (fun x => by rw [pairing_apply, len2_eq]; exact len2_nonneg x) (fun x y => by
      simp only [LinearMap.smul_apply, map_smul, real_symm hK]) (real_symm hP) (fun x => by
      simp only [LinearMap.smul_apply, map_smul, smul_eq_mul]
      have h1 := mul_le_mul_of_nonneg_left (k1 x) (sq_nonneg a)
      rw [← mul_assoc, ← mul_pow, ac, one_pow, one_mul, ← len2_eq, ← len2_eq] at h1
      exact le_of_eq_of_le (by rw [pairing_apply, real_apply]; ring) h1) (between hP p1 p2) hc.le h (m := μ) (v := a • v) (z := a • z) (w := a • w) (q := a • (μ - u) - (2 : ℝ) • v)
    (by simp only [map_smul, LinearMap.smul_apply, real_apply, hv]) (by
      simp only [map_smul, LinearMap.smul_apply, real_apply, hw, smul_add, smul_smul]
      rw [← mul_assoc, ca, one_mul]) (by
      simp only [map_smul, map_sub, LinearMap.smul_apply, real_apply, hv, hu, smul_sub, smul_smul]
      rw [show c * (a * a) = a by rw [← mul_assoc, ca, one_mul], show c * (2 * a) = 2 by linear_combination 2 * ca]
      module)
  have e : (a • z : n → ℂ) + (a • real K) μ - c • ((a • real K) (a • (μ - u) - (2 : ℝ) • v) + (2 * c) • (a • real K) (a • v)) = a • (z + K *ᵥ u) := by
    simp only [map_smul, map_sub, LinearMap.smul_apply, real_apply, smul_sub, smul_add, smul_smul]
    rw [show c * (a * a) = a by rw [← mul_assoc, ca, one_mul], show c * (2 * a) = 2 by linear_combination 2 * ca, show c * (2 * c * (a * a)) = 2 by linear_combination 2 * (c * a + 1) * ca]
    abel
  rw [e] at key
  simp only [map_smul, map_add, LinearMap.smul_apply, LinearMap.add_apply, smul_eq_mul, pairing_apply, real_apply, len2_eq] at key
  rw [← hD] at key
  have s1 : height c = (7 / 2 * (1 - 2 * c) - 1) / D := by rw [height, hD]
  have t : ∀ X : ℝ, c * (a * (a * X)) = a * X := fun X => by linear_combination a * X * ca
  simp only [t] at key
  rw [s1, div_eq_mul_inv (13 / 50 : ℝ), ← ha, rf, dotProduct_add (star μ), Complex.add_re]
  have d1 : D * D⁻¹ = 1 := mul_inv_cancel₀ D0.ne'
  have e2 : ∀ E : ℝ, E / D / c = E * D⁻¹ * a := fun E => by rw [ha]; ring
  rw [e2]
  refine le_of_mul_le_mul_left ?_ (mul_pos (ha ▸ inv_pos.2 hc : 0 < a) D0)
  simp only [dotProduct_add, Complex.add_re, len2_eq]
  linear_combination key - 7 / 2 * D * (1 / 2 + c) * len2 μ * ac - a * a * (7 / 2 * (1 - 2 * c) - 1) * ((1 - 4 * c) * (len2 z + (star z ⬝ᵥ (K *ᵥ u)).re) + 8 * c * ((star (P *ᵥ z) ⬝ᵥ z).re + (star (P *ᵥ z) ⬝ᵥ (K *ᵥ u)).re)) * d1

end Lenticulum.QuarterEdge
