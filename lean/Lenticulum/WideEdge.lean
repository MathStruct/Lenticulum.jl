import Lenticulum.DampingVector
import Lenticulum.FrequencyNumbers

/-!
# The inequality for one edge at one frequency

For `WideDamping.lean`. The two ends of an edge are taken together, as in `DampingEdge.lean`: `P` is the matrix of the two cavity precisions, `K` the coupling as a Hermitian matrix and `μ` the two means. The messages `z` solve the
equation of an eigenvector for the eigenvalue `1 - i ω`, up to an error `e`.

* `coordinate`: the inequality in one coordinate, where `P` is the identity and `K` is a number `l`.
* `edge_frequency`: the inequality for the edge. It holds for couplings up to `7 / 20` and keeps a part of the size of `z`, at the cost of a multiple of the size of `e`.
-/

open Matrix
open scoped ComplexOrder MatrixOrder

namespace Lenticulum.WideEdge

open DampingEdge DampingVector

/-- **One coordinate.** -/
theorem coordinate {c l ω : ℝ} {x z e : ℂ} (hc : 0 < c) (hc1 : c ≤ 7 / 20) (hl : |l| ≤ 2 * c) (h : z + (l : ℂ) * (x - (l : ℂ) ^ 2 * x - z) + e = ((ω : ℂ) * Complex.I) * z) :
    (l * (1 - l ^ 2) * (16 * (1 - l) - 1) - c / 8) * (1 / ((1 - l) ^ 2 + ω ^ 2)) * Complex.normSq x + 1 / 128 / c * Complex.normSq z ≤
      (1 / (1 - l) - 16) * (star x * z).re + 2049 / 2 / c * Complex.normSq e := by
  obtain ⟨l1, l2⟩ := abs_le.1 hl
  obtain ⟨s, hs⟩ : ∃ s, s = 1 - l := ⟨_, rfl⟩
  obtain ⟨p, hp⟩ : ∃ p, p = l * (1 - l ^ 2) := ⟨_, rfl⟩
  obtain ⟨N, hN⟩ : ∃ N, N = s ^ 2 + ω ^ 2 := ⟨_, rfl⟩
  have s0 : 3 / 10 ≤ s := by linarith
  have N0 : 9 / 100 ≤ N := by rw [hN]; nlinarith [sq_nonneg ω]
  have Np : 0 < N := by linarith
  have p2 : p ^ 2 ≤ 4 * c ^ 2 := by
    have a1 : l ^ 2 ≤ 4 * c ^ 2 := by nlinarith
    have a2 : (1 - l ^ 2) ^ 2 ≤ 1 := by
      have : l ^ 2 ≤ 1 := by nlinarith
      nlinarith [sq_nonneg l]
    rw [hp, mul_pow]; nlinarith [sq_nonneg l, sq_nonneg (1 - l ^ 2)]
  -- the two parts of `z`
  have r1 := congrArg Complex.re h
  have r2 := congrArg Complex.im h
  obtain ⟨xr, xi⟩ := x
  obtain ⟨zr, zi⟩ := z
  obtain ⟨er, ei⟩ := e
  simp [← Complex.ofReal_pow] at r1 r2
  have r1 : s * zr + p * xr + er = -(ω * zi) := by rw [hs, hp]; linarith
  have r2 : s * zi + p * xi + ei = ω * zr := by rw [hs, hp]; linarith
  have z1 : N * zr = -(s * (p * xr + er) - ω * (p * xi + ei)) := by rw [hN]; linear_combination s * r1 - ω * r2
  have z2 : N * zi = -(s * (p * xi + ei) + ω * (p * xr + er)) := by rw [hN]; linear_combination s * r2 + ω * r1
  simp only [Complex.normSq_apply, ← sq, Complex.star_def, Complex.mul_re, Complex.conj_re, Complex.conj_im]
  obtain ⟨X, hX⟩ : ∃ X, X = xr ^ 2 + xi ^ 2 := ⟨_, rfl⟩
  obtain ⟨Y, hY⟩ : ∃ Y, Y = er ^ 2 + ei ^ 2 := ⟨_, rfl⟩
  obtain ⟨Z, hZ⟩ : ∃ Z, Z = zr ^ 2 + zi ^ 2 := ⟨_, rfl⟩
  obtain ⟨D, hD⟩ : ∃ D, D = xr * zr + xi * zi := ⟨_, rfl⟩
  obtain ⟨F, hF⟩ : ∃ F, F = s * (xr * er + xi * ei) + ω * (xi * er - xr * ei) := ⟨_, rfl⟩
  have X0 : 0 ≤ X := by rw [hX]; positivity
  have Y0 : 0 ≤ Y := by rw [hY]; positivity
  have eD : N * D = -(p * s * X + F) := by rw [hD, hF, hX]; linear_combination xr * z1 + xi * z2
  have eZ : N * Z ≤ 2 * p ^ 2 * X + 2 * Y := by
    have a1 : N * (N * Z) = N * ((p * xr + er) ^ 2 + (p * xi + ei) ^ 2) := by
      have : N * (N * Z) = (N * zr) ^ 2 + (N * zi) ^ 2 := by rw [hZ]; ring
      rw [this, z1, z2, hN]; ring
    rw [mul_left_cancel₀ Np.ne' a1, hX, hY]
    nlinarith [sq_nonneg (p * xr - er), sq_nonneg (p * xi - ei)]
  have eF : F ^ 2 ≤ N * (X * Y) := by
    have : N * (X * Y) - F ^ 2 = (s * (xi * er - xr * ei) - ω * (xr * er + xi * ei)) ^ 2 := by rw [hF, hN, hX, hY]; ring
    linarith [sq_nonneg (s * (xi * er - xr * ei) - ω * (xr * er + xi * ei))]
  have F1 : (16 - 1 / s) * |F| ≤ c / 16 * X + 1024 / c * (N * Y) := by
    have a1 : (16 - 1 / s) * |F| ≤ 16 * |F| := mul_le_mul_of_nonneg_right (by linarith [show 0 < 1 / s by positivity]) (abs_nonneg _)
    refine a1.trans (abs_le_of_sq_le_sq' ?_ (by positivity)).2
    rw [mul_pow, sq_abs]
    have a2 : (c / 16 * X + 1024 / c * (N * Y)) ^ 2 = (c / 16 * X - 1024 / c * (N * Y)) ^ 2 + 256 * (N * (X * Y)) := by field_simp; ring
    rw [a2]; linarith [sq_nonneg (c / 16 * X - 1024 / c * (N * Y))]
  have F2 : -((16 - 1 / s) * |F|) ≤ (16 - 1 / s) * F := by
    have a1 : 0 ≤ 16 - 1 / s := by
      have : 1 / s ≤ 10 / 3 := by rw [div_le_iff₀ (by linarith)]; linarith
      linarith
    have := mul_le_mul_of_nonneg_left (neg_abs_le F) a1
    linarith
  have Z1 : 1 / 128 / c * (N * Z) ≤ c / 16 * X + 1 / 2 / c * (N * Y) := by
    have a1 := mul_le_mul_of_nonneg_left eZ (by positivity : 0 ≤ 1 / 128 / c)
    have a2 : 1 / 128 / c * (2 * p ^ 2 * X) ≤ c / 16 * X := by
      have := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right p2 X0) (by positivity : 0 ≤ 1 / 64 / c)
      have e1 : 1 / 64 / c * (4 * c ^ 2 * X) = c / 16 * X := by field_simp; ring
      have e2 : 1 / 128 / c * (2 * p ^ 2 * X) = 1 / 64 / c * (p ^ 2 * X) := by ring
      rw [e2, ← e1]; exact this
    have a3 : 1 / 128 / c * (2 * Y) ≤ 1 / 2 / c * (N * Y) := by
      have := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right N0 Y0) (by positivity : 0 ≤ 1 / 2 / c)
      have : 0 ≤ 1 / c * Y := by positivity
      have e1 : 1 / 128 / c * (2 * Y) = 1 / 64 * (1 / c * Y) := by ring
      have e2 : 1 / 2 / c * (9 / 100 * Y) = 9 / 200 * (1 / c * Y) := by ring
      linarith
    linarith
  rw [← hX, ← hY, ← hZ, ← hs, ← hN, ← hp, show xr * zr - -xi * zi = D by rw [hD]; ring]
  refine le_of_mul_le_mul_left ?_ Np
  have g1 : N * ((p * (16 * s - 1) - c / 8) * (1 / N) * X + 1 / 128 / c * Z) = (p * (16 * s - 1) - c / 8) * X + 1 / 128 / c * (N * Z) := by field_simp
  have g2 : N * ((1 / s - 16) * D + 2049 / 2 / c * Y) = (16 - 1 / s) * (p * s * X + F) + 2049 / 2 / c * (N * Y) := by linear_combination (1 / s - 16) * eD
  have g3 : (16 - 1 / s) * (p * s * X) = p * (16 * s - 1) * X := by
    have : 1 / s * s = 1 := one_div_mul_cancel (by linarith)
    linear_combination -(p * X) * this
  rw [g1, g2, mul_add, g3]
  have g4 : 2049 / 2 / c * (N * Y) = 1024 / c * (N * Y) + 1 / 2 / c * (N * Y) := by ring
  rw [g4]; linarith

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- **The inequality for one edge at the frequency `ω`.** `K` is the coupling, `P` the cavity precisions, `μ` the means, `z` the messages and `e` the error. -/
theorem edge_frequency {P K : Matrix n n ℂ} {c ω : ℝ} (hc : 0 < c) (hc1 : c ≤ 7 / 20) (hω : ω ≠ 0) (hP : P.PosDef) (hK : K.IsHermitian) (p1 : ∀ x, len2 x ≤ 2 * rf P x x) (p2 : ∀ x, rf P x x ≤ len2 x)
    (k1 : ∀ x, |rf K x x| ≤ c * len2 x) {μ z w v u e : n → ℂ} (hw : P *ᵥ w = z + K *ᵥ w) (hv : P *ᵥ v = K *ᵥ μ) (hu : P *ᵥ u = P *ᵥ μ - K *ᵥ v - z) (he : z + K *ᵥ u + e = ((ω : ℂ) * Complex.I) • z) :
    1 / 128 / c * len2 z ≤ (star μ ⬝ᵥ (z + K *ᵥ w)).re + 2049 / c * len2 e + 16 * (c * (1 / 2 + c) * len2 μ - (1 / 2 - c) * rf K μ μ - (star μ ⬝ᵥ (K *ᵥ v)).re - (star μ ⬝ᵥ z).re) := by
  obtain ⟨T, l, t1, t2, t3⟩ := simultaneous hP hK
  have t4 : T * (Tᴴ * P) = 1 := by rw [← Matrix.mul_assoc, t3, nonsing_inv_mul _ (VectorLoop.det_unit hP)]
  have back : ∀ y, y = T *ᵥ ((Tᴴ * P) *ᵥ y) := fun y => by rw [mulVec_mulVec, t4, one_mulVec]
  have TP : ∀ y, Tᴴ *ᵥ (P *ᵥ (T *ᵥ y)) = y := fun y => by rw [mulVec_mulVec, mulVec_mulVec, t1, one_mulVec]
  have TK : ∀ y, Tᴴ *ᵥ (K *ᵥ (T *ᵥ y)) = fun i => (l i : ℂ) * y i := fun y => by rw [mulVec_mulVec, mulVec_mulVec, t2]; funext i; rw [mulVec_diagonal]
  have dot : ∀ x y, star (T *ᵥ x) ⬝ᵥ y = star x ⬝ᵥ (Tᴴ *ᵥ y) := fun x y => by rw [star_mulVec, ← dotProduct_mulVec]
  -- the bounds for `Tᴴ * T`
  have formP : ∀ y, rf P (T *ᵥ y) (T *ᵥ y) = len2 y := fun y => by rw [rf, dot, TP, len2_eq]
  have formG : ∀ y, rf (Tᴴ * T) y y = len2 (T *ᵥ y) := fun y => by rw [rf, ← mulVec_mulVec, ← dot, len2_eq]
  have formK : ∀ y, rf K (T *ᵥ y) (T *ᵥ y) = ∑ i, l i * Complex.normSq (y i) := fun y => by
    rw [rf, dot, TK]; simp only [dotProduct, Complex.re_sum, Pi.star_apply]
    exact Finset.sum_congr rfl fun i _ => by simp [Complex.normSq_apply]; ring
  have g1 : ∀ y, len2 y ≤ rf (Tᴴ * T) y y := fun y => by rw [formG]; have := p2 (T *ᵥ y); rwa [formP] at this
  have g2 : ∀ y, rf (Tᴴ * T) y y ≤ 2 * len2 y := fun y => by rw [formG]; have := p1 (T *ᵥ y); rwa [formP] at this
  have g3 : ∀ y, |∑ i, l i * Complex.normSq (y i)| ≤ c * rf (Tᴴ * T) y y := fun y => by rw [formG, ← formK]; exact k1 _
  -- the coordinates
  obtain ⟨x, hx⟩ : ∃ x, μ = T *ᵥ x := ⟨_, back μ⟩
  obtain ⟨w', hw'⟩ : ∃ x, w = T *ᵥ x := ⟨_, back w⟩
  obtain ⟨v', hv'⟩ : ∃ x, v = T *ᵥ x := ⟨_, back v⟩
  obtain ⟨u', hu'⟩ : ∃ x, u = T *ᵥ x := ⟨_, back u⟩
  obtain ⟨ζ, hζ⟩ : ∃ ζ, ζ = Tᴴ *ᵥ z := ⟨_, rfl⟩
  obtain ⟨ε, hε⟩ : ∃ ε, ε = Tᴴ *ᵥ e := ⟨_, rfl⟩
  have cw : ∀ i, w' i = ζ i + l i * w' i := fun i => by have := congrFun (congrArg (Tᴴ *ᵥ ·) hw) i; simpa only [hw', TP, mulVec_add, TK, ← hζ, Pi.add_apply] using this
  have cv : ∀ i, v' i = l i * x i := fun i => by have := congrFun (congrArg (Tᴴ *ᵥ ·) hv) i; simpa only [hv', hx, TP, TK] using this
  have cu : ∀ i, u' i = x i - l i * v' i - ζ i := fun i => by have := congrFun (congrArg (Tᴴ *ᵥ ·) hu) i; simpa only [hu', hv', hx, TP, mulVec_sub, TK, ← hζ, Pi.sub_apply] using this
  have ce : ∀ i, ζ i + l i * u' i + ε i = ((ω : ℂ) * Complex.I) * ζ i := fun i => by
    have := congrFun (congrArg (Tᴴ *ᵥ ·) he) i; simpa only [hu', mulVec_add, TK, ← hζ, ← hε, Pi.add_apply, mulVec_smul, Pi.smul_apply, smul_eq_mul] using this
  have hl := numbers_le hc g2 g3
  have l1 : ∀ i, 0 < 1 - l i := fun i => by linarith [(abs_le.1 (hl i)).2]
  -- the sizes of `z` and `e`
  have cs : ∀ a b : n → ℂ, (star a ⬝ᵥ b).re ≤ len a * len b := fun a b => by
    have h := norm_inner_le_norm (𝕜 := ℂ) (WithLp.toLp 2 a) (WithLp.toLp 2 b)
    rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct_comm] at h
    exact (Complex.re_le_norm _).trans h
  have sz : len2 z ≤ len2 ζ := by
    obtain ⟨y, hy⟩ : ∃ y, z = T *ᵥ y := ⟨_, back z⟩
    have h1 : len y ≤ len z := by have := g1 y; rw [formG, ← hy, ← len_sq, ← len_sq] at this; exact le_of_sq_le_sq this (len_nonneg _)
    have h2 : len z ^ 2 ≤ len y * len ζ := by
      rw [len_sq, ← len2_eq]; nth_rewrite 1 [hy]; rw [dot, ← hζ]; exact cs _ _
    have h3 : len z ≤ len ζ := by
      rcases (len_nonneg z).eq_or_lt with h | h
      · rw [← h]; exact len_nonneg _
      · refine le_of_mul_le_mul_left ?_ h
        rw [← sq]; exact h2.trans (mul_le_mul_of_nonneg_right h1 (len_nonneg _))
    rw [← len_sq, ← len_sq]; exact pow_le_pow_left₀ (len_nonneg _) h3 2
  have se : len2 ε ≤ 2 * len2 e := by
    have h1 := g2 ε
    rw [formG, ← len_sq, ← len_sq] at h1
    have h2 : len ε ^ 2 ≤ len (T *ᵥ ε) * len e := by
      rw [len_sq, ← len2_eq]; nth_rewrite 2 [hε]; rw [← dot]; exact cs _ _
    have h3 := pow_le_pow_left₀ (sq_nonneg _) h2 2
    rw [mul_pow] at h3
    have h4 := mul_le_mul_of_nonneg_right h1 (sq_nonneg (len e))
    rw [← len_sq, ← len_sq]
    rcases (sq_nonneg (len ε)).eq_or_lt with h | h
    · rw [← h]; positivity
    · refine le_of_mul_le_mul_left ?_ h; linarith
  -- the weights
  obtain ⟨a, b, d, ha, hb, hd, habd, H⟩ := FrequencyNumbers.numbers hc hc1 hω
  obtain ⟨σ, hσ⟩ : ∃ σ : n → ℝ, σ = fun i => -(l i) / c := ⟨_, rfl⟩
  have hσ1 : ∀ i, l i = -(c * σ i) := fun i => by rw [hσ]; field_simp
  have hσ2 : ∀ i, -2 ≤ σ i ∧ σ i ≤ 2 := fun i => by
    have h1 := abs_le.1 (hl i)
    rw [hσ1] at h1
    constructor <;> nlinarith
  obtain ⟨k, hk⟩ : ∃ k : n → ℝ, k = fun i => (l i * (1 / 2 - c) + l i ^ 2 - (l i * (1 - l i ^ 2) * (16 * (1 - l i) - 1) - c / 8) * (1 / ((1 - l i) ^ 2 + ω ^ 2)) / 16) / c := ⟨_, rfl⟩
  have key := three_bounds (k := k) (m := 1 / 2 + c) hc (by linarith) hσ1 g1 g2 g3 ha hb hd habd (fun i => ⟨(H _ (hσ2 i).1 (hσ2 i).2).1, (H _ (hσ2 i).1 (hσ2 i).2).2.trans_eq (by
    congr 1
    simp only [hk]
    rw [hσ1, show 1 - -(c * σ i) = 1 + c * σ i by ring]
    generalize 1 / ((1 + c * σ i) ^ 2 + ω ^ 2) = Y
    field_simp; ring)⟩) x
  have parts := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => coordinate (x := x i) (z := ζ i) (e := ε i) hc hc1 (hl i) (by
    have h1 := ce i; rw [cu, cv] at h1; rw [← h1]; ring)
  -- everything in coordinates
  have e1 : (star μ ⬝ᵥ (z + K *ᵥ w)).re = ∑ i, 1 / (1 - l i) * (star (x i) * ζ i).re := by
    rw [hx, dot, mulVec_add, ← hζ, hw', TK, dotProduct, Complex.re_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    have h1 : ζ i + l i * w' i = ((1 / (1 - l i) : ℝ) : ℂ) * ζ i := by
      have h2 : ((1 - l i : ℝ) : ℂ) ≠ 0 := by exact_mod_cast (l1 i).ne'
      rw [← cw, Complex.ofReal_div, Complex.ofReal_one, one_div_mul_eq_div, eq_div_iff h2]
      have := cw i
      push_cast; linear_combination this
    rw [Pi.add_apply, h1, Pi.star_apply, mul_left_comm, Complex.re_ofReal_mul]
  have e2 : (star μ ⬝ᵥ (K *ᵥ v)).re = ∑ i, l i ^ 2 * Complex.normSq (x i) := by
    rw [hx, dot, hv', TK, dotProduct, Complex.re_sum]
    exact Finset.sum_congr rfl fun i _ => by rw [cv]; simp [Complex.normSq_apply]; ring
  have e3 : (star μ ⬝ᵥ z).re = ∑ i, (star (x i) * ζ i).re := by rw [hx, dot, ← hζ, dotProduct, Complex.re_sum]; rfl
  have e4 : rf K μ μ = ∑ i, l i * Complex.normSq (x i) := by rw [hx, formK]
  have e5 : len2 μ = rf (Tᴴ * T) x x := by rw [formG, ← hx]
  rw [e1, e2, e3, e4, e5]
  have e6 : ∑ i, (l i * (1 - l i ^ 2) * (16 * (1 - l i) - 1) - c / 8) * (1 / ((1 - l i) ^ 2 + ω ^ 2)) * Complex.normSq (x i) =
      16 * ((1 / 2 - c) * ∑ i, l i * Complex.normSq (x i) + ∑ i, l i ^ 2 * Complex.normSq (x i)) - 16 * c * ∑ i, k i * Complex.normSq (x i) := by
    simp only [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [hk]
    generalize 1 / ((1 - l i) ^ 2 + ω ^ 2) = Y
    field_simp; ring
  simp only [Finset.sum_add_distrib, sub_mul, Finset.sum_sub_distrib, ← Finset.mul_sum] at parts e6
  rw [← len2, ← len2] at parts
  have h1 := mul_le_mul_of_nonneg_left key (by positivity : 0 ≤ 16 * c)
  have h2 := mul_le_mul_of_nonneg_left sz (by positivity : 0 ≤ 1 / 128 / c)
  have h3 := mul_le_mul_of_nonneg_left se (by positivity : 0 ≤ 2049 / 2 / c)
  have h4 : 2049 / 2 / c * (2 * len2 e) = 2049 / c * len2 e := by ring
  linarith

end Lenticulum.WideEdge
