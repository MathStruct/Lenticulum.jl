import Lenticulum.MeanConvergence

/-!
# A condition on the model for damped Gaussian belief propagation

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `MeanConvergence.lean`. Scalar variables with a coupling for each pair, and a joint precision `J` with ones on the diagonal.

* `mix J`: a matrix halfway between `J` and the matrix that decides diagonal dominance.
* `pair_bound`: the inequality for one pair, for a number `z` with real part at least one.
* `eigen_re`: if `mix J` is positive definite, no eigenvalue of the sweep of the potentials has a real part of one or more.
* `damping`: then `J` is positive definite, the precisions converge from zero, and with every small damping the potentials converge from every start.
* `mix_dominant`: strict diagonal dominance is a special case. `mix_four`: the four variables of `MeanConvergence.four` are a case without it.
-/

open Matrix Filter Topology
open scoped ComplexOrder MatrixOrder

namespace Lenticulum.DampingCondition

open GraphExistence GraphMeans MeanConvergence

/-! ### One pair -/

theorem re_div (a : ℝ) (w : ℂ) : ((a : ℂ) / w).re = a * w.re / Complex.normSq w := by
  rw [Complex.div_re]; simp

/-- The inequality for one pair in real numbers: `r ^ 2` is the product of the two ratios, `x` the real part of `z - 1` and `N` its squared absolute value. -/
theorem pair_real {c r x N : ℝ} (hc : 0 < c) (hc1 : c ≤ 7 / 20) (hr : c ≤ r) (hr2 : r ≤ 2 * c) (hx : 0 ≤ x) (hN : 0 ≤ N) :
    8 * c * r * ((1 - r) * (1 + r)) * ((N + (1 - r) * x) * (N + (1 + r) * x)) ≤
      (1 + 2 * c) * ((2 * c + r) ^ 2 * (1 - r) * (N + (1 + r) * x) * (N + 2 * (1 - r) * x + (1 - r) ^ 2) - (2 * c - r) ^ 2 * (1 + r) * (N + (1 - r) * x) * (N + 2 * (1 + r) * x + (1 + r) ^ 2)) := by
  have hr0 : 0 < r := hc.trans_le hr
  have hr1 : 0 < 1 - r := by linarith
  have hu : r ^ 2 ≤ 4 * c ^ 2 := by nlinarith
  have hu2 : c ^ 2 ≤ r ^ 2 := by nlinarith
  -- the cubic condition
  have h1 : 0 ≤ 4 * c * (1 + 3 * r ^ 2) - (4 * c ^ 2 + r ^ 2) * (3 + r ^ 2) := by
    have e1 : 0 ≤ 4 * c * (1 - 2 * c) ^ 3 := by have : 0 ≤ 1 - 2 * c := by linarith
                                                positivity
    have e2 : 0 ≤ c * (4 - 15 * c + 12 * c ^ 2 - 5 * c ^ 3) := by
      refine mul_nonneg hc.le ?_
      nlinarith [mul_nonneg hc.le (sub_nonneg.2 hc1), mul_nonneg (sq_nonneg c) (sub_nonneg.2 hc1), sq_nonneg (c - 7 / 20)]
    have e3 : 3 * c ^ 2 * (4 * c * (1 + 3 * r ^ 2) - (4 * c ^ 2 + r ^ 2) * (3 + r ^ 2)) =
        (r ^ 2 - c ^ 2) * (4 * c * (1 - 2 * c) ^ 3) + (4 * c ^ 2 - r ^ 2) * (c * (4 - 15 * c + 12 * c ^ 2 - 5 * c ^ 3)) + 3 * c ^ 2 * ((r ^ 2 - c ^ 2) * (4 * c ^ 2 - r ^ 2)) := by ring
    have e4 : 0 ≤ 3 * c ^ 2 * (4 * c * (1 + 3 * r ^ 2) - (4 * c ^ 2 + r ^ 2) * (3 + r ^ 2)) := by
      rw [e3]
      have a1 := mul_nonneg (sub_nonneg.2 hu2) e1
      have a2 := mul_nonneg (sub_nonneg.2 hu) e2
      have a3 := mul_nonneg (by positivity : 0 ≤ 3 * c ^ 2) (mul_nonneg (sub_nonneg.2 hu2) (sub_nonneg.2 hu))
      linarith
    exact nonneg_of_mul_nonneg_right e4 (by positivity)
  have h2 : (2 * c - r) ^ 2 * (1 + r) ^ 3 ≤ (2 * c + r) ^ 2 * (1 - r) ^ 3 := by
    have e : (2 * c + r) ^ 2 * (1 - r) ^ 3 - (2 * c - r) ^ 2 * (1 + r) ^ 3 = 2 * r * (4 * c * (1 + 3 * r ^ 2) - (4 * c ^ 2 + r ^ 2) * (3 + r ^ 2)) := by ring
    have := mul_nonneg (by positivity : 0 ≤ 2 * r) h1
    linarith
  have h3 : (2 * c - r) ^ 2 * (1 + r) ^ 2 ≤ (2 * c + r) ^ 2 * (1 - r) ^ 2 := by
    refine le_of_mul_le_mul_right ?_ hr1
    calc (2 * c - r) ^ 2 * (1 + r) ^ 2 * (1 - r) ≤ (2 * c - r) ^ 2 * (1 + r) ^ 2 * (1 + r) := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
      _ ≤ _ := by linarith [h2]
  have h4 : (2 * c - r) ^ 2 * (1 + r) ^ 2 * (1 + r + x) ≤ (2 * c + r) ^ 2 * (1 - r) ^ 2 * (1 - r + x) := by nlinarith [mul_le_mul_of_nonneg_right h3 hx]
  have n1 : 0 ≤ N + (1 - r) * x := by positivity
  have n2 : N + (1 - r) * x ≤ N + (1 + r) * x := by nlinarith
  have h5 : (2 * c - r) ^ 2 * (1 + r) ^ 2 * (1 + r + x) * (N + (1 - r) * x) ≤ (2 * c + r) ^ 2 * (1 - r) ^ 2 * (1 - r + x) * (N + (1 + r) * x) := mul_le_mul h4 n2 n1 (by positivity)
  have h6 : 0 ≤ 2 * r * ((1 - 2 * c) * (4 * c ^ 2 - r ^ 2)) := mul_nonneg (by positivity) (mul_nonneg (by linarith) (by linarith))
  have h7 := mul_nonneg h6 (mul_nonneg n1 (n1.trans n2))
  have h8 := mul_nonneg (by linarith : 0 ≤ 1 + 2 * c) (sub_nonneg.2 h5)
  nlinarith [h7, h8]

/-- Bounds for the real part of `(1 - u) / (z ^ 2 - u)`, with `X` and `Y` the squares of the real and the imaginary part of `z`. -/
theorem quotient_bounds {X Y u : ℝ} (hX : 1 ≤ X) (hY : 0 ≤ Y) (hu : 0 ≤ u) (hu1 : u < 1) (hD : 0 < (X - Y - u) ^ 2 + 4 * X * Y) :
    (1 - u) * (X - Y - u) / ((X - Y - u) ^ 2 + 4 * X * Y) ≤ 1 ∧ -(1 / 8) ≤ (1 - u) * (X - Y - u) / ((X - Y - u) ^ 2 + 4 * X * Y) := by
  have hXY : Y ≤ X * Y := by nlinarith
  constructor
  · rw [div_le_one hD]
    obtain ⟨s, hs⟩ : ∃ s, s = X - Y - u := ⟨_, rfl⟩
    rw [← hs]
    rcases le_total s 0 with h | h
    · have := mul_nonneg (sub_nonneg.2 hu1.le) (neg_nonneg.2 h)
      nlinarith [sq_nonneg s]
    · have h1 : (1 - u) * s ≤ (s + Y) * s := mul_le_mul_of_nonneg_right (by linarith) h
      have h2 : Y * s ≤ Y * X := mul_le_mul_of_nonneg_left (by linarith) hY
      nlinarith
  · rw [le_div_iff₀ hD]
    obtain ⟨t, ht⟩ : ∃ t, t = Y + u - X := ⟨_, rfl⟩
    rw [show X - Y - u = -t by rw [ht]; ring]
    rcases le_total t 0 with h | h
    · have := mul_nonneg (sub_nonneg.2 hu1.le) (neg_nonneg.2 h)
      nlinarith [sq_nonneg t]
    · have h1 := mul_nonneg (sub_nonneg.2 hu1.le) (sq_nonneg (t - 2))
      have h2 := mul_nonneg hu (by positivity : 0 ≤ t ^ 2 + 4 * t)
      nlinarith

/-- The two poles `r` and `-r` of `(1 - r ^ 2) / (z ^ 2 - r ^ 2)`, for `z = x + 1 + y i` and `N = x ^ 2 + y ^ 2`. -/
theorem split {r x y N : ℝ} {z g : ℂ} (hzz : z = ⟨x + 1, y⟩) (hN : N = x ^ 2 + y ^ 2) (d1 : 0 < N + 2 * (1 - r) * x + (1 - r) ^ 2) (d2 : 0 < N + 2 * (1 + r) * x + (1 + r) ^ 2) (hg : g = ((1 - r ^ 2 : ℝ) : ℂ) / (z ^ 2 - (r ^ 2 : ℝ))) :
    (g * z).re = 1 - ((1 + r) * (N + (1 - r) * x) / (N + 2 * (1 - r) * x + (1 - r) ^ 2) + (1 - r) * (N + (1 + r) * x) / (N + 2 * (1 + r) * x + (1 + r) ^ 2)) / 2 ∧
      r * (1 - g.re) = ((1 + r) * (N + (1 - r) * x) / (N + 2 * (1 - r) * x + (1 - r) ^ 2) - (1 - r) * (N + (1 + r) * x) / (N + 2 * (1 + r) * x + (1 + r) ^ 2)) / 2 ∧
      g.re = (1 - r ^ 2) * ((x + 1) ^ 2 - y ^ 2 - r ^ 2) / (((x + 1) ^ 2 - y ^ 2 - r ^ 2) ^ 2 + 4 * (x + 1) ^ 2 * y ^ 2) ∧ 0 < ((x + 1) ^ 2 - y ^ 2 - r ^ 2) ^ 2 + 4 * (x + 1) ^ 2 * y ^ 2 := by
  have s1 : Complex.normSq (z - r) = N + 2 * (1 - r) * x + (1 - r) ^ 2 := by rw [hzz, Complex.normSq_apply, hN]; simp; ring
  have s2 : Complex.normSq (z + r) = N + 2 * (1 + r) * x + (1 + r) ^ 2 := by rw [hzz, Complex.normSq_apply, hN]; simp; ring
  have z1 : z - r ≠ 0 := fun h => by rw [h, map_zero] at s1; linarith
  have z2 : z + r ≠ 0 := fun h => by rw [h, map_zero] at s2; linarith
  have z3 : z ^ 2 - ((r ^ 2 : ℝ) : ℂ) = (z - r) * (z + r) := by push_cast; ring
  obtain ⟨E, hE⟩ : ∃ E, E = (1 + r) * (N + (1 - r) * x) / (N + 2 * (1 - r) * x + (1 - r) ^ 2) := ⟨_, rfl⟩
  obtain ⟨F, hF⟩ : ∃ F, F = (1 - r) * (N + (1 + r) * x) / (N + 2 * (1 + r) * x + (1 + r) ^ 2) := ⟨_, rfl⟩
  have p1 : (((1 - r ^ 2 : ℝ) : ℂ) / (z - r)).re = 1 + r - E := by
    rw [re_div, s1, hE, eq_sub_iff_add_eq, ← add_div, div_eq_iff d1.ne', hzz]; simp; ring
  have p2 : (((1 - r ^ 2 : ℝ) : ℂ) / (z + r)).re = 1 - r - F := by
    rw [re_div, s2, hF, eq_sub_iff_add_eq, ← add_div, div_eq_iff d2.ne', hzz]; simp; ring
  have g1 : (g * z).re = 1 - (E + F) / 2 := by
    have e : g * z = ((1 / 2 : ℝ) : ℂ) * (((1 - r ^ 2 : ℝ) : ℂ) / (z - r) + ((1 - r ^ 2 : ℝ) : ℂ) / (z + r)) := by rw [hg, z3]; field_simp; push_cast; ring
    rw [e, Complex.re_ofReal_mul, Complex.add_re, p1, p2]; ring
  have g2 : r * (1 - g.re) = (E - F) / 2 := by
    have e : ((r : ℝ) : ℂ) * g = ((1 / 2 : ℝ) : ℂ) * (((1 - r ^ 2 : ℝ) : ℂ) / (z - r) - ((1 - r ^ 2 : ℝ) : ℂ) / (z + r)) := by rw [hg, z3]; field_simp; push_cast; ring
    have e2 : r * g.re = ((r : ℂ) * g).re := (Complex.re_ofReal_mul _ _).symm
    rw [mul_sub, e2, e, Complex.re_ofReal_mul, Complex.sub_re, p1, p2]; ring
  rw [← hE, ← hF]
  have hgr : g.re = (1 - r ^ 2) * ((x + 1) ^ 2 - y ^ 2 - r ^ 2) / (((x + 1) ^ 2 - y ^ 2 - r ^ 2) ^ 2 + 4 * (x + 1) ^ 2 * y ^ 2) := by
    rw [hg, re_div, hzz, Complex.normSq_apply]; congr 1
    · simp [pow_two]
    · simp [pow_two]; ring
  have hD : 0 < ((x + 1) ^ 2 - y ^ 2 - r ^ 2) ^ 2 + 4 * (x + 1) ^ 2 * y ^ 2 := by
    have : Complex.normSq (z ^ 2 - ((r ^ 2 : ℝ) : ℂ)) = ((x + 1) ^ 2 - y ^ 2 - r ^ 2) ^ 2 + 4 * (x + 1) ^ 2 * y ^ 2 := by
      rw [hzz, Complex.normSq_apply]; simp [pow_two]; ring
    rw [← this, Complex.normSq_pos, z3]; exact mul_ne_zero z1 z2
  exact ⟨g1, g2, hgr, hD⟩

/-- The determinant of one pair, through `E` and `F`. -/
theorem pair_det {c p q r W E F : ℝ} (hr2 : r ^ 2 = p * q) (g2 : r * W = (E - F) / 2) :
    8 * c * r * ((((1 + 2 * c) / 2 - W * p) * ((1 + 2 * c) / 2 - W * q)) - (1 - (E + F) / 2 - (1 - 2 * c) / 2) ^ 2) =
      (1 + 2 * c) * ((2 * c + r) ^ 2 * F - (2 * c - r) ^ 2 * E) - 8 * c * r * (E * F) + 2 * (1 + 2 * c) * (r * W) * (4 * c ^ 2 + r ^ 2 - 2 * c * (p + q)) := by
  have e1 : ((1 + 2 * c) / 2 - W * p) * ((1 + 2 * c) / 2 - W * q) = ((1 + 2 * c) / 2) ^ 2 - (1 + 2 * c) / 2 * W * (p + q) + (r * W) ^ 2 := by rw [mul_pow, hr2]; ring
  have e2 : 8 * c * r * ((1 + 2 * c) / 2 * W * (p + q)) = 2 * (1 + 2 * c) * (r * W) * (2 * c * (p + q)) := by ring
  rw [e1, mul_sub, mul_add, mul_sub, e2, g2]; ring

/-- **One pair**: `c` is the size of the coupling, `p` and `q` are the ratios of the two directions, and `z` has a real part of at least one. -/
theorem pair_bound {c p q : ℝ} {z : ℂ} (hc : 0 < c) (hc1 : c ≤ 7 / 20) (hp : c ≤ p) (hp2 : p ≤ 2 * c) (hq : c ≤ q) (hq2 : q ≤ 2 * c) (hz : 1 ≤ z.re) {g : ℂ} (hg : g = ((1 - p * q : ℝ) : ℂ) / (z ^ 2 - (p * q : ℝ))) :
    0 ≤ (1 + 2 * c) / 2 - (1 - g.re) * p ∧ 0 ≤ (1 + 2 * c) / 2 - (1 - g.re) * q ∧
      ((g * z).re - (1 - 2 * c) / 2) ^ 2 ≤ ((1 + 2 * c) / 2 - (1 - g.re) * p) * ((1 + 2 * c) / 2 - (1 - g.re) * q) := by
  obtain ⟨r, hr⟩ : ∃ r, r = √(p * q) := ⟨_, rfl⟩
  have hp0 := hc.trans_le hp
  have hq0 := hc.trans_le hq
  have hr2 : r ^ 2 = p * q := by rw [hr]; exact Real.sq_sqrt (by positivity)
  have hr0 : 0 ≤ r := hr ▸ Real.sqrt_nonneg _
  have r1 : c ≤ r := by nlinarith
  have r2 : r ≤ 2 * c := by nlinarith
  have hr3 : 0 < r := hc.trans_le r1
  rw [← hr2] at hg
  obtain ⟨x, hx⟩ : ∃ x, x = z.re - 1 := ⟨_, rfl⟩
  obtain ⟨y, hy⟩ : ∃ y, y = z.im := ⟨_, rfl⟩
  have hx0 : 0 ≤ x := by linarith
  have hzz : z = ⟨x + 1, y⟩ := Complex.ext (by simp [hx]) (by simp [hy])
  obtain ⟨N, hN⟩ : ∃ N, N = x ^ 2 + y ^ 2 := ⟨_, rfl⟩
  have hN0 : 0 ≤ N := by rw [hN]; positivity
  -- the two poles
  have b0 : 0 < 1 - r := by linarith
  have d1 : 0 < N + 2 * (1 - r) * x + (1 - r) ^ 2 := by positivity
  have d2 : 0 < N + 2 * (1 + r) * x + (1 + r) ^ 2 := by positivity
  obtain ⟨g1, g2, hgr, hD⟩ := split hzz hN d1 d2 hg
  obtain ⟨E, hE⟩ : ∃ E, E = (1 + r) * (N + (1 - r) * x) / (N + 2 * (1 - r) * x + (1 - r) ^ 2) := ⟨_, rfl⟩
  obtain ⟨F, hF⟩ : ∃ F, F = (1 - r) * (N + (1 + r) * x) / (N + 2 * (1 + r) * x + (1 + r) ^ 2) := ⟨_, rfl⟩
  rw [← hE, ← hF] at g1 g2
  -- bounds for `g`
  obtain ⟨W, hW⟩ : ∃ W, W = 1 - g.re := ⟨_, rfl⟩
  have hr4 : r ^ 2 < 1 := by nlinarith
  have hq := quotient_bounds (X := (x + 1) ^ 2) (Y := y ^ 2) (u := r ^ 2) (by nlinarith) (sq_nonneg y) (sq_nonneg r) hr4 hD
  rw [← hgr] at hq
  have w1 : 0 ≤ W := by linarith [hq.1]
  have w2 : W ≤ 9 / 8 := by linarith [hq.2]
  rw [← hW] at g2 ⊢
  have q1 : 0 ≤ (1 + 2 * c) / 2 - W * p := by nlinarith
  have q2 : 0 ≤ (1 + 2 * c) / 2 - W * q := by nlinarith
  refine ⟨q1, q2, ?_⟩
  -- the determinant
  have k1 : 2 * c * (p + q) ≤ 4 * c ^ 2 + r ^ 2 := by nlinarith [mul_nonneg (sub_nonneg.2 hp2) (sub_nonneg.2 hq2)]
  have k2 : 0 ≤ (1 + 2 * c) * ((2 * c + r) ^ 2 * F - (2 * c - r) ^ 2 * E) - 8 * c * r * (E * F) := by
    have h := pair_real hc hc1 r1 r2 hx0 hN0
    have e : (1 + 2 * c) * ((2 * c + r) ^ 2 * F - (2 * c - r) ^ 2 * E) - 8 * c * r * (E * F) =
        ((1 + 2 * c) * ((2 * c + r) ^ 2 * (1 - r) * (N + (1 + r) * x) * (N + 2 * (1 - r) * x + (1 - r) ^ 2) - (2 * c - r) ^ 2 * (1 + r) * (N + (1 - r) * x) * (N + 2 * (1 + r) * x + (1 + r) ^ 2)) -
          8 * c * r * ((1 - r) * (1 + r)) * ((N + (1 - r) * x) * (N + (1 + r) * x))) / ((N + 2 * (1 - r) * x + (1 - r) ^ 2) * (N + 2 * (1 + r) * x + (1 + r) ^ 2)) := by
      rw [hE, hF]
      generalize N + 2 * (1 - r) * x + (1 - r) ^ 2 = a at *
      generalize N + 2 * (1 + r) * x + (1 + r) ^ 2 = b at *
      field_simp
    rw [e]; exact div_nonneg (sub_nonneg.2 h) (by positivity)
  have k3 := pair_det (c := c) hr2 g2
  have k4 : 0 ≤ 2 * (1 + 2 * c) * (r * W) * (4 * c ^ 2 + r ^ 2 - 2 * c * (p + q)) := mul_nonneg (by positivity) (sub_nonneg.2 k1)
  have k5 := nonneg_of_mul_nonneg_right (k3 ▸ add_nonneg k2 k4) (by positivity : 0 < 8 * c * r)
  rw [g1]; linarith

/-! ### The condition -/

section Condition

variable {I : Type*} [Fintype I] [LinearOrder I]

/-- The variables other than `v`. -/
abbrev rest (v : I) : Finset I := Finset.univ.filter fun w => w ≠ v

/-- **The matrix of the condition.** For small couplings it is close to the mean of `J` and of the diagonal matrix of dominance, with the entries `1 - ∑ |J w v|`. -/
noncomputable def mix (J : Matrix I I ℝ) : Matrix I I ℝ := .of fun u v => if u = v then 1 - ∑ w ∈ rest v, |J w v| * (1 + 2 * |J w v|) / 2 else J u v * (1 - 2 * |J u v|) / 2

theorem form_eq (M : Matrix I I ℝ) (y : I → ℝ) : y ⬝ᵥ M *ᵥ y = ∑ v, (M v v * y v ^ 2 + ∑ u ∈ rest v, M v u * (y u * y v)) := by
  simp only [dotProduct, mulVec, Finset.mul_sum]
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [← Finset.sum_filter_add_sum_filter_not Finset.univ (fun w => w ≠ v), add_comm]
  congr 1
  · rw [show Finset.univ.filter (fun w => ¬ w ≠ v) = {v} by ext w; simp, Finset.sum_singleton]; ring
  · exact Finset.sum_congr rfl fun u _ => by ring

theorem pairs_nonneg {D : I → I → ℝ} (h : ∀ u v, u ≠ v → 0 ≤ D u v + D v u) : 0 ≤ ∑ v, ∑ u ∈ rest v, D u v := by
  have e : ∑ v, ∑ u ∈ rest v, D u v = ∑ v, ∑ u ∈ rest v, D v u := by
    simp only [Finset.sum_filter]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun u _ => Finset.sum_congr rfl fun v _ => by simp only [ne_comm]
  have h1 : 0 ≤ ∑ v, ∑ u ∈ rest v, (D u v + D v u) := Finset.sum_nonneg fun v _ => Finset.sum_nonneg fun u hu => h u v (Finset.mem_filter.1 hu).2
  simp only [Finset.sum_add_distrib, ← e] at h1
  linarith

variable {J : Matrix I I ℝ}

theorem mix_form (y : I → ℝ) (hJ : Jᵀ = J) : y ⬝ᵥ mix J *ᵥ y = ∑ v, (y v ^ 2 + ∑ u ∈ rest v, (-(|J u v| * (1 + 2 * |J u v|) / 2) * y v ^ 2 + J u v * (1 - 2 * |J u v|) / 2 * (y u * y v))) := by
  have hs : ∀ u v, J u v = J v u := fun u v => congrFun (congrFun hJ v) u
  rw [form_eq]
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [Finset.sum_add_distrib, ← add_assoc, ← Finset.sum_mul, Finset.sum_neg_distrib]
  congr 1
  · simp only [mix, of_apply, ite_true]; ring
  · refine Finset.sum_congr rfl fun u hu => ?_
    have := (Finset.mem_filter.1 hu).2
    simp only [mix, of_apply, this.symm, ite_false, hs v u]

theorem mix_symm (hJ : Jᵀ = J) : (mix J).IsHermitian := by
  have hs : ∀ u v, J u v = J v u := fun u v => congrFun (congrFun hJ v) u
  ext u v
  rw [conjTranspose_apply, star_trivial]
  by_cases h : u = v
  · rw [h]
  · simp only [mix, of_apply, h, Ne.symm h, ite_false, hs v u]

/-- **Strict diagonal dominance is a special case.** -/
theorem mix_dominant (hJ : Jᵀ = J) (hc : ∀ u v, u ≠ v → |J u v| ≤ 1 / 2) (h : ∀ v, ∑ w ∈ rest v, |J w v| < 1) : (mix J).PosDef := by
  have hs : ∀ u v, J u v = J v u := fun u v => congrFun (congrFun hJ v) u
  refine PosDef.of_dotProduct_mulVec_pos (mix_symm hJ) fun y hy => ?_
  rw [star_trivial, mix_form y hJ]
  have h1 : 0 ≤ ∑ v, ∑ u ∈ rest v, (|J u v| * (1 - 2 * |J u v|) / 2 * y v ^ 2 + J u v * (1 - 2 * |J u v|) / 2 * (y u * y v)) := by
    refine pairs_nonneg fun u v huv => ?_
    rw [hs v u]
    have h2 := hc u v huv
    have h3 : 0 ≤ (1 - 2 * |J u v|) / 2 := by linarith
    have h4 : 0 ≤ |J u v| * (y u ^ 2 + y v ^ 2) + 2 * J u v * (y u * y v) := by
      rcases abs_cases (J u v) with ⟨h5, h6⟩ | ⟨h5, h6⟩ <;> rw [h5]
      · nlinarith [mul_nonneg h6 (sq_nonneg (y u + y v))]
      · nlinarith [mul_nonneg (neg_nonneg.2 h6.le) (sq_nonneg (y u - y v))]
    have := mul_nonneg h3 h4
    linarith
  obtain ⟨u, hu⟩ := Function.ne_iff.1 hy
  have h2 : 0 < ∑ v, (1 - ∑ w ∈ rest v, |J w v|) * y v ^ 2 := Finset.sum_pos' (fun v _ => mul_nonneg (sub_nonneg.2 (h v).le) (sq_nonneg _))
    ⟨u, Finset.mem_univ u, mul_pos (sub_pos.2 (h u)) (by have : y u ≠ 0 := hu; positivity)⟩
  refine (add_pos_of_pos_of_nonneg h2 h1).trans_eq ?_
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [sub_mul, _root_.one_mul, Finset.sum_mul, sub_add, ← Finset.sum_sub_distrib, sub_eq_add_neg, ← Finset.sum_neg_distrib]
  congr 1
  exact Finset.sum_congr rfl fun w _ => by ring

/-- `J` itself is positive definite. -/
theorem pos_of_mix (hJ : Jᵀ = J) (h1 : ∀ v, J v v = 1) (hM : (mix J).PosDef) : J.PosDef := by
  have hs : ∀ u v, J u v = J v u := fun u v => congrFun (congrFun hJ v) u
  refine PosDef.of_dotProduct_mulVec_pos (by rw [IsHermitian, conjTranspose_eq_transpose_of_trivial]; exact hJ) fun y hy => ?_
  have h2 := hM.dotProduct_mulVec_pos hy
  rw [star_trivial] at h2 ⊢
  rw [mix_form y hJ] at h2
  have h3 : 0 ≤ ∑ v, ∑ u ∈ rest v, (|J u v| * (1 + 2 * |J u v|) / 2 * y v ^ 2 + J u v * (1 + 2 * |J u v|) / 2 * (y u * y v)) := by
    refine pairs_nonneg fun u v huv => ?_
    rw [hs v u]
    have h3 : 0 ≤ (1 + 2 * |J u v|) / 2 := by positivity
    have h4 : 0 ≤ |J u v| * (y u ^ 2 + y v ^ 2) + 2 * J u v * (y u * y v) := by
      rcases abs_cases (J u v) with ⟨h5, h6⟩ | ⟨h5, h6⟩ <;> rw [h5]
      · nlinarith [mul_nonneg h6 (sq_nonneg (y u + y v))]
      · nlinarith [mul_nonneg (neg_nonneg.2 h6.le) (sq_nonneg (y u - y v))]
    have := mul_nonneg h3 h4
    linarith
  refine (add_pos_of_pos_of_nonneg h2 h3).trans_eq ?_
  rw [form_eq, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [h1, _root_.one_mul, add_assoc, ← Finset.sum_add_distrib]
  congr 1
  exact Finset.sum_congr rfl fun u _ => by rw [hs v u]; ring

/-- One pair of variables with the values `a` and `b`. -/
theorem pair_form {j p q w t : ℝ} {k : ℂ} (hP : 0 ≤ (1 + 2 * |j|) / 2 - w * p) (hQ : 0 ≤ (1 + 2 * |j|) / 2 - w * q)
    (ht : k.re = t) (h : (t - (1 - 2 * |j|) / 2) ^ 2 ≤ ((1 + 2 * |j|) / 2 - w * p) * ((1 + 2 * |j|) / 2 - w * q)) (a b : ℂ) :
    0 ≤ (|j| * ((1 + 2 * |j|) / 2 - w * p) * Complex.normSq b + j * ((k * (a * star b)).re - (1 - 2 * |j|) / 2 * (a * star b).re)) +
      (|j| * ((1 + 2 * |j|) / 2 - w * q) * Complex.normSq a + j * ((k * (b * star a)).re - (1 - 2 * |j|) / 2 * (b * star a).re)) := by
  generalize (1 + 2 * |j|) / 2 - w * p = P at *
  generalize (1 + 2 * |j|) / 2 - w * q = Q at *
  obtain ⟨T, hT⟩ : ∃ T, T = t - (1 - 2 * |j|) / 2 := ⟨_, rfl⟩
  rw [← hT] at h
  have e : (|j| * P * Complex.normSq b + j * ((k * (a * star b)).re - (1 - 2 * |j|) / 2 * (a * star b).re)) + (|j| * Q * Complex.normSq a + j * ((k * (b * star a)).re - (1 - 2 * |j|) / 2 * (b * star a).re)) =
      |j| * (P * b.re ^ 2 + Q * a.re ^ 2) + 2 * j * T * (a.re * b.re) + (|j| * (P * b.im ^ 2 + Q * a.im ^ 2) + 2 * j * T * (a.im * b.im)) := by
    rw [hT, ← ht]; simp [Complex.normSq_apply]; ring
  rw [e]
  have key : ∀ x y : ℝ, 0 ≤ |j| * (P * y ^ 2 + Q * x ^ 2) + 2 * j * T * (x * y) := fun x y => by
    have h1 : |T * (x * y)| ≤ (P * y ^ 2 + Q * x ^ 2) / 2 := by
      refine abs_le_of_sq_le_sq ?_ (by positivity)
      have h2 : (T * (x * y)) ^ 2 ≤ P * Q * (x * y) ^ 2 := by rw [mul_pow]; exact mul_le_mul_of_nonneg_right h (sq_nonneg _)
      nlinarith [sq_nonneg (P * y ^ 2 - Q * x ^ 2)]
    have h3 : -(|j| * |T * (x * y)|) ≤ j * (T * (x * y)) := by rw [← abs_mul]; exact neg_abs_le _
    nlinarith [mul_le_mul_of_nonneg_left h1 (abs_nonneg j)]
  exact add_nonneg (key _ _) (key _ _)

/-- **An eigenvector of the sweep is zero** if the inequality for one pair holds for its eigenvalue `z`, at a fixed point `X` of the precisions with cavity precisions between one half and one. -/
theorem no_eigen {X : I → I → ℝ} (hJ : Jᵀ = J) (h1 : ∀ v, J v v = 1) (hc : ∀ u v, u ≠ v → |J u v| ≤ 7 / 20) (hX : ∀ u v, u ≠ v → stepX J X u v = X u v)
    (hP : ∀ u v, u ≠ v → 1 / 2 ≤ cavity J X u v ∧ cavity J X u v ≤ 1) (hM : (mix J).PosDef) {z : ℂ} (hz : ∀ s : ℝ, 0 ≤ s → s < 1 → z ^ 2 ≠ (s : ℂ))
    (hb : ∀ c p q : ℝ, 0 < c → c ≤ 7 / 20 → c ≤ p → p ≤ 2 * c → c ≤ q → q ≤ 2 * c → ∀ g : ℂ, g = ((1 - p * q : ℝ) : ℂ) / (z ^ 2 - (p * q : ℝ)) →
      0 ≤ (1 + 2 * c) / 2 - (1 - g.re) * p ∧ 0 ≤ (1 + 2 * c) / 2 - (1 - g.re) * q ∧ ((g * z).re - (1 - 2 * c) / 2) ^ 2 ≤ ((1 + 2 * c) / 2 - (1 - g.re) * p) * ((1 + 2 * c) / 2 - (1 - g.re) * q))
    {V : I → I → ℂ} (hV : ∀ u v, u ≠ v → stepV J X V u v = z * V u v) : ∀ u v, u ≠ v → V u v = 0 := by
  by_contra h0
  push Not at h0
  have hs : ∀ u v, J u v = J v u := fun u v => congrFun (congrFun hJ v) u
  obtain ⟨u₀, v₀, huv₀, hV₀⟩ := h0
  have hother : ∀ v : I, ∃ w, w ≠ v := fun v => by
    by_cases h : u₀ = v
    · exact ⟨v₀, fun h2 => huv₀ (h.trans h2.symm)⟩
    · exact ⟨u₀, h⟩
  -- the ratios, the beliefs, the messages into a variable
  obtain ⟨p, hp⟩ : ∃ p : I → I → ℝ, p = fun u v => |J u v| / cavity J X u v := ⟨_, rfl⟩
  obtain ⟨β, hβ⟩ : ∃ β : I → ℝ, β = fun v => 1 - ∑ w ∈ rest v, X w v := ⟨_, rfl⟩
  obtain ⟨N, hN⟩ : ∃ N : I → ℂ, N = fun v => ∑ w ∈ rest v, V w v := ⟨_, rfl⟩
  have pos : ∀ u v, u ≠ v → 0 < cavity J X u v := fun u v h => by linarith [(hP u v h).1]
  have p1 : ∀ u v, u ≠ v → |J u v| ≤ p u v ∧ p u v ≤ 2 * |J u v| := fun u v h => by
    have h2 := hP u v h
    have h3 := pos u v h
    rw [hp]; constructor
    · rw [le_div_iff₀ h3]; nlinarith [abs_nonneg (J u v)]
    · rw [div_le_iff₀ h3]; nlinarith [abs_nonneg (J u v)]
  have X1 : ∀ u v, u ≠ v → X u v = |J u v| * p u v := fun u v h => by
    rw [← hX u v h, stepX, hp, ← sq_abs]; simp only; ring
  have β1 : ∀ u v, u ≠ v → cavity J X u v = β u + X v u := fun u v h => by
    rw [cavity, h1, hβ]; simp only; rw [others_sum (fun w => X w u) (Ne.symm h)]; ring
  have β2 : ∀ u v, u ≠ v → β u = cavity J X u v * (1 - p u v * p v u) := fun u v h => by
    have h2 := pos u v h
    have h3 : X v u = cavity J X u v * (p u v * p v u) := by
      rw [X1 v u h.symm, hs v u, hp]; simp only; field_simp
    linear_combination -(β1 u v h) - h3
  have pq : ∀ u v, u ≠ v → p u v * p v u < 1 := fun u v h => by
    have h2 := p1 u v h
    have h3 := p1 v u h.symm
    have h4 := hc u v h
    have h5 := hc v u h.symm
    have h6 := abs_nonneg (J u v)
    have h7 := abs_nonneg (J v u)
    nlinarith
  have β0 : ∀ u, 0 < β u := fun u => by
    obtain ⟨w, hw⟩ := hother u
    rw [β2 u w hw.symm]; exact mul_pos (pos u w hw.symm) (sub_pos.2 (pq u w hw.symm))
  obtain ⟨m, hm⟩ : ∃ m : I → ℂ, m = fun v => N v / (β v : ℂ) := ⟨_, rfl⟩
  have m1 : ∀ v, N v = β v * m v := fun v => by rw [hm]; simp only; rw [mul_div_cancel₀]; exact_mod_cast (β0 v).ne'
  obtain ⟨g, hg⟩ : ∃ g : I → I → ℂ, g = fun u v => ((1 - p u v * p v u : ℝ) : ℂ) / (z ^ 2 - (p u v * p v u : ℝ)) := ⟨_, rfl⟩
  have gs : ∀ u v, g u v = g v u := fun u v => by rw [hg]; simp only [mul_comm (p u v)]
  have z2 : ∀ u v, u ≠ v → z ^ 2 - ((p u v * p v u : ℝ) : ℂ) ≠ 0 := fun u v h => sub_ne_zero.2 (hz _ (mul_nonneg ((abs_nonneg _).trans (p1 u v h).1) ((abs_nonneg _).trans (p1 v u h.symm).1)) (pq u v h))
  -- the messages as functions of `m`
  have a1 : ∀ u v, u ≠ v → z * V u v = -((J u v / cavity J X u v : ℝ) : ℂ) * (N u - V v u) := fun u v h => by
    rw [← hV u v h, stepV, hN]; simp only; rw [others_sum (fun w => V w u) (Ne.symm h), add_sub_cancel_left]
  have a2 : ∀ u v, u ≠ v → V u v = -(g u v * (J u v * z * m u)) - g u v * (X u v * m v) := fun u v h => by
    have e1 : ((J u v / cavity J X u v : ℝ) : ℂ) * ((J v u / cavity J X v u : ℝ) : ℂ) = ((p u v * p v u : ℝ) : ℂ) := by
      rw [← Complex.ofReal_mul, hp]; congr 1; simp only; rw [hs v u, div_mul_div_comm, div_mul_div_comm, abs_mul_abs_self]
    have e2 : (z ^ 2 - ((p u v * p v u : ℝ) : ℂ)) * V u v = -((J u v / cavity J X u v : ℝ) : ℂ) * z * N u - ((p u v * p v u : ℝ) : ℂ) * N v := by
      rw [← e1]; linear_combination z * a1 u v h + ((J u v / cavity J X u v : ℝ) : ℂ) * a1 v u h.symm
    have e3 : ((J u v / cavity J X u v : ℝ) : ℂ) * (β u : ℂ) = ((1 - p u v * p v u : ℝ) : ℂ) * J u v := by
      rw [← Complex.ofReal_mul, ← Complex.ofReal_mul, β2 u v h]; congr 1; have := (pos u v h).ne'; field_simp
    have e4 : ((p u v * p v u : ℝ) : ℂ) * (β v : ℂ) = ((1 - p u v * p v u : ℝ) : ℂ) * X u v := by
      rw [← Complex.ofReal_mul, ← Complex.ofReal_mul, β2 v u h.symm, X1 u v h]; congr 1
      have h2 : p v u * cavity J X v u = |J u v| := by rw [hp]; simp only; rw [hs v u]; exact div_mul_cancel₀ _ (pos v u h.symm).ne'
      rw [← h2]; ring
    have e5 : g u v * (z ^ 2 - ((p u v * p v u : ℝ) : ℂ)) = ((1 - p u v * p v u : ℝ) : ℂ) := by rw [hg]; exact div_mul_cancel₀ _ (z2 u v h)
    refine mul_left_cancel₀ (z2 u v h) ?_
    rw [e2, m1, m1]
    linear_combination -(z * m u) * e3 - m v * e4 + (J u v * z * m u + X u v * m v) * e5
  -- the equation for `m`
  have a3 : ∀ v, m v + ∑ u ∈ rest v, (-((1 - g u v) * (X u v * m v)) + g u v * (J u v * z * m u)) = 0 := fun v => by
    have h2 : N v = ∑ u ∈ rest v, (-(g u v * (J u v * z * m u)) - g u v * (X u v * m v)) := by
      conv_lhs => rw [hN]
      exact Finset.sum_congr rfl fun u hu => a2 u v (Finset.mem_filter.1 hu).2
    have h3 : N v = m v - ∑ u ∈ rest v, X u v * m v := by rw [m1, hβ]; push_cast; rw [sub_mul, _root_.one_mul, Finset.sum_mul]
    have h4 : ∑ u ∈ rest v, (-((1 - g u v) * (X u v * m v)) + g u v * (J u v * z * m u)) = -(∑ u ∈ rest v, X u v * m v) - ∑ u ∈ rest v, (-(g u v * (J u v * z * m u)) - g u v * (X u v * m v)) := by
      rw [← Finset.sum_neg_distrib, ← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun u _ => by ring
    rw [h4, ← h2, h3]; ring
  have a4 : ∑ v, (Complex.normSq (m v) + ∑ u ∈ rest v, (-((1 - (g u v).re) * (|J u v| * p u v) * Complex.normSq (m v)) + J u v * (g u v * z * (m u * star (m v))).re)) = 0 := by
    refine Finset.sum_eq_zero fun v _ => ?_
    have h2 := congrArg (fun a : ℂ => (a * star (m v)).re) (a3 v)
    simp only [zero_mul, Complex.zero_re, add_mul, Finset.sum_mul, Complex.add_re, Complex.re_sum] at h2
    rw [← h2]
    congr 1
    · simp [Complex.normSq_apply]
    · refine Finset.sum_congr rfl fun u hu => ?_
      rw [X1 u v (Finset.mem_filter.1 hu).2]
      simp [Complex.normSq_apply]; ring
  -- some value of `m` is not zero
  have m0 : ∃ v, m v ≠ 0 := by
    by_contra h2
    push Not at h2
    exact hV₀ (by rw [a2 u₀ v₀ huv₀, h2, h2]; ring)
  have hform : 0 < ∑ v, (Complex.normSq (m v) + ∑ u ∈ rest v, (-(|J u v| * (1 + 2 * |J u v|) / 2) * Complex.normSq (m v) + J u v * (1 - 2 * |J u v|) / 2 * (m u * star (m v)).re)) := by
    have e : ∑ v, (Complex.normSq (m v) + ∑ u ∈ rest v, (-(|J u v| * (1 + 2 * |J u v|) / 2) * Complex.normSq (m v) + J u v * (1 - 2 * |J u v|) / 2 * (m u * star (m v)).re)) =
        (fun v => (m v).re) ⬝ᵥ mix J *ᵥ (fun v => (m v).re) + (fun v => (m v).im) ⬝ᵥ mix J *ᵥ fun v => (m v).im := by
      rw [mix_form _ hJ, mix_form _ hJ, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun v _ => ?_
      rw [add_add_add_comm, ← Finset.sum_add_distrib]
      congr 1
      · simp [Complex.normSq_apply]; ring
      · exact Finset.sum_congr rfl fun u _ => by simp [Complex.normSq_apply]; ring
    rw [e]
    obtain ⟨v, hv⟩ := m0
    have n1 := fun y : I → ℝ => hM.posSemidef.dotProduct_mulVec_nonneg y
    simp only [star_trivial] at n1
    by_cases h2 : (m v).re = 0
    · have h3 : (m v).im ≠ 0 := fun h4 => hv (Complex.ext h2 h4)
      have := hM.dotProduct_mulVec_pos (x := fun v => (m v).im) (Function.ne_iff.2 ⟨v, h3⟩)
      rw [star_trivial] at this
      linarith [n1 fun v => (m v).re]
    · have := hM.dotProduct_mulVec_pos (x := fun v => (m v).re) (Function.ne_iff.2 ⟨v, h2⟩)
      rw [star_trivial] at this
      linarith [n1 fun v => (m v).im]
  have hpair := pairs_nonneg (D := fun u v => |J u v| * ((1 + 2 * |J u v|) / 2 - (1 - (g u v).re) * p u v) * Complex.normSq (m v) +
      J u v * ((g u v * z * (m u * star (m v))).re - (1 - 2 * |J u v|) / 2 * (m u * star (m v)).re)) fun u v huv => by
    rw [gs v u, hs v u]
    by_cases hj : J u v = 0
    · simp [hj]
    have h2 := p1 u v huv
    have h3 := p1 v u huv.symm
    rw [hs v u] at h3
    have h4 := hb _ _ _ (abs_pos.2 hj) (hc u v huv) h2.1 h2.2 h3.1 h3.2 (g u v) (by rw [hg])
    exact pair_form h4.1 h4.2.1 rfl h4.2.2 (m u) (m v)
  have : 0 < ∑ v, (Complex.normSq (m v) + ∑ u ∈ rest v, (-((1 - (g u v).re) * (|J u v| * p u v) * Complex.normSq (m v)) + J u v * (g u v * z * (m u * star (m v))).re)) := by
    refine (add_pos_of_pos_of_nonneg hform hpair).trans_eq ?_
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun v _ => ?_
    rw [add_assoc, ← Finset.sum_add_distrib]
    congr 1
    exact Finset.sum_congr rfl fun u _ => by ring
  linarith

/-- **No eigenvalue of the sweep has a real part of one or more**, at a fixed point `X` of the precisions with cavity precisions between one half and one. -/
theorem eigen_re {X : I → I → ℝ} (hJ : Jᵀ = J) (h1 : ∀ v, J v v = 1) (hc : ∀ u v, u ≠ v → |J u v| ≤ 7 / 20) (hX : ∀ u v, u ≠ v → stepX J X u v = X u v)
    (hP : ∀ u v, u ≠ v → 1 / 2 ≤ cavity J X u v ∧ cavity J X u v ≤ 1) (hM : (mix J).PosDef)
    {z : ℂ} {V : I → I → ℂ} (hV : ∀ u v, u ≠ v → stepV J X V u v = z * V u v) (h0 : ∃ u v, u ≠ v ∧ V u v ≠ 0) : z.re < 1 := by
  by_contra hz
  rw [not_lt] at hz
  obtain ⟨u, v, huv, h⟩ := h0
  refine h (no_eigen hJ h1 hc hX hP hM (fun s hs hs1 h2 => ?_) (fun c p q h2 h3 h4 h5 h6 h7 g hg => pair_bound h2 h3 h4 h5 h6 h7 hz hg) hV u v huv)
  have h3 : ‖z ^ 2‖ = s := by rw [h2, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hs]
  rw [norm_pow] at h3
  have h4 := hz.trans (Complex.re_le_norm z)
  nlinarith

/-! ### The theorem -/

omit [Fintype I] in
theorem msg_le {X Y : I → I → ℝ} (h : ∀ u v, u ≠ v → X u v ≤ Y u v) : msg X ≤ msg Y := by
  have h1 : ∀ {a b : ℝ}, a ≤ b → one (a : ℂ) ≤ one b := fun {a b} hab => by
    have h2 := one_nonneg (sub_nonneg.2 hab)
    rw [← sub_nonneg]
    convert h2 using 1
    ext i j; simp [MeanConvergence.one]
  exact ⟨fun i => h1 (h _ _ (ne_of_gt i.2)), fun i => h1 (h _ _ (ne_of_lt i.2))⟩

omit [Fintype I] in
theorem entry_nonneg {M : Matrix Unit Unit ℂ} (h : 0 ≤ M) : 0 ≤ (M () ()).re ∧ M = one ((M () ()).re : ℂ) := by
  have h1 : 0 ≤ M () () := (Matrix.nonneg_iff_posSemidef.1 h).diag_nonneg
  have h2 := Complex.le_def.1 h1
  refine ⟨h2.1, ?_⟩
  ext i j
  exact Complex.ext rfl h2.2.symm

omit [Fintype I] in
/-- Messages between zero and `msg Y` are real numbers between zero and `Y`. -/
theorem msg_exists {x : Messages (fun _ : I => Unit) src dst} (h0 : 0 ≤ x) {Y : I → I → ℝ} (hY : x ≤ msg Y) : ∃ X, x = msg X ∧ (∀ u v, 0 ≤ X u v) ∧ ∀ u v, u ≠ v → X u v ≤ Y u v := by
  have le : ∀ {M : Matrix Unit Unit ℂ} {b : ℝ}, M ≤ one b → (M () ()).re ≤ b := fun {M b} h => by
    have := (entry_nonneg (sub_nonneg.2 h)).1
    simpa [MeanConvergence.one] using this
  refine ⟨fun u v => if h : u < v then (x.2 ⟨(u, v), h⟩ () ()).re else if h : v < u then (x.1 ⟨(v, u), h⟩ () ()).re else 0, Prod.ext (funext fun i => ?_) (funext fun i => ?_), fun u v => ?_, fun u v huv => ?_⟩
  · refine (entry_nonneg (h0.1 i)).2.trans (congrArg (fun a : ℝ => one a) ?_)
    simp only; rw [dite_eq_right (lt_asymm i.2), dite_eq_left i.2]
  · refine (entry_nonneg (h0.2 i)).2.trans (congrArg (fun a : ℝ => one a) ?_)
    simp only; rw [dite_eq_left i.2]
  · simp only; split_ifs with h h
    · exact (entry_nonneg (h0.2 _)).1
    · exact (entry_nonneg (h0.1 _)).1
    · exact le_rfl
  · simp only; split_ifs with h h2
    · exact le (hY.2 ⟨(u, v), h⟩)
    · exact le (hY.1 ⟨(v, u), h2⟩)
    · exact absurd (le_antisymm (not_lt.1 h2) (not_lt.1 h)) huv

/-- The fixed point of the precisions under the first two assumptions of `damping`: its messages are at most twice the squares of the couplings. -/
theorem fixed_point (hJ : Jᵀ = J) (h1 : ∀ v, J v v = 1) (hc : ∀ u v, u ≠ v → |J u v| ≤ 7 / 20) (h2 : ∀ u v, u ≠ v → ∑ w ∈ others u v, J w u ^ 2 ≤ 1 / 4) :
    ∃ X : I → I → ℝ, Tendsto (fun k => (next (own J) (coupling J))^[k] 0) atTop (𝓝 (msg X)) ∧ next (own J) (coupling J) (msg X) = msg X ∧ 0 ≤ msg X ∧ (∀ v, (own J v - load (msg X) v).PosDef) ∧ (∀ u v, u ≠ v → stepX J X u v = X u v) ∧
      (∀ u v, 0 ≤ X u v) ∧ (∀ u v, u ≠ v → X u v ≤ 2 * J u v ^ 2) ∧ (∀ v, 0 < J v v - ∑ w ∈ Finset.univ.filter fun w => w ≠ v, X w v) ∧ ∀ u v, u ≠ v → 1 / 2 ≤ cavity J X u v ∧ cavity J X u v ≤ 1 := by
  have hs : ∀ u v, J u v = J v u := fun u v => congrFun (congrFun hJ v) u
  have sq : ∀ u v, u ≠ v → J u v ^ 2 ≤ 49 / 400 := fun u v h => by
    have := hc u v h
    rw [← sq_abs]; nlinarith [abs_nonneg (J u v)]
  -- a bound for the messages
  obtain ⟨Y, hY⟩ : ∃ Y : I → I → ℝ, Y = fun u v => 2 * J u v ^ 2 := ⟨_, rfl⟩
  have c1 : ∀ X : I → I → ℝ, (∀ u v, u ≠ v → X u v ≤ Y u v) → ∀ u v, u ≠ v → 1 / 2 ≤ cavity J X u v := fun X hX u v h => by
    have h3 : ∑ w ∈ others u v, X w u ≤ 2 * ∑ w ∈ others u v, J w u ^ 2 := by
      rw [Finset.mul_sum]
      exact Finset.sum_le_sum fun w hw => by have := hX w u (Finset.mem_filter.1 hw).2.1; rwa [hY] at this
    rw [cavity, h1]; linarith [h2 u v h]
  have b1 : ∀ X : I → I → ℝ, (∀ u v, u ≠ v → X u v ≤ Y u v) → ∀ v, 0 < J v v - ∑ w ∈ Finset.univ.filter fun w => w ≠ v, X w v := fun X hX v => by
    by_cases h : ∃ u, u ≠ v
    · obtain ⟨u, hu⟩ := h
      have h3 := c1 X hX v u hu.symm
      have h4 := hX u v hu
      have h5 := sq u v hu
      rw [hY] at h4
      rw [others_sum (fun w => X w v) hu]
      rw [cavity] at h3
      simp only at h4
      linarith
    · push Not at h
      rw [Finset.sum_eq_zero fun w hw => absurd (h w) (Finset.mem_filter.1 hw).2, h1]; norm_num
  have hU : Upper (own J) (coupling J) (msg Y) := by
    refine ⟨⟨fun i => one_nonneg (by rw [hY]; positivity), fun i => one_nonneg (by rw [hY]; positivity)⟩, fun v => by rw [belief_msg]; exact one_posDef (b1 Y (fun _ _ _ => le_rfl) v), ?_⟩
    rw [next_msg hJ]
    refine msg_le fun u v h => ?_
    have h3 := c1 Y (fun _ _ _ => le_rfl) u v h
    rw [stepX, div_le_iff₀ (by linarith)]
    have : Y u v = 2 * J u v ^ 2 := by rw [hY]
    rw [this]; nlinarith [sq_nonneg (J u v)]
  obtain ⟨x, hx, hx1, hx2, hx3, hx4⟩ := messages_converge hU
  obtain ⟨X, rfl, X0, XY⟩ := msg_exists hx2 (hx4 _ hU)
  have hX : ∀ u v, u ≠ v → stepX J X u v = X u v := fun u v h => by
    rw [next_msg hJ] at hx1
    have inj : ∀ {a b : ℝ}, one (a : ℂ) = one b → a = b := fun {a b} h3 => Complex.ofReal_injective (congrFun (congrFun h3 ()) ())
    rcases lt_or_gt_of_ne h with h3 | h3
    · exact inj (congrFun (congrArg Prod.snd hx1) ⟨(u, v), h3⟩)
    · exact inj (congrFun (congrArg Prod.fst hx1) ⟨(v, u), h3⟩)
  refine ⟨X, hx, hx1, hx2, hx3, hX, X0, fun u v h => (XY u v h).trans_eq (by rw [hY]), b1 X XY, fun u v h => ⟨c1 X XY u v h, ?_⟩⟩
  rw [cavity, h1]; linarith [Finset.sum_nonneg fun w (_ : w ∈ others u v) => X0 w u]

/-- **A condition on the joint precision for damped belief propagation.** `J` has ones on the diagonal, no coupling is larger than `7 / 20`, and the squares of the couplings of a variable `u`, without that to any one other variable `v`,
add up to at most `1 / 4`, also for a `v` that is not coupled to `u`. If `mix J` is
positive definite, then `J` is, the precisions converge from zero to a fixed point `x` with positive beliefs, for every data the potentials have one fixed point, and with every small damping they converge to it from every start. -/
theorem damping (hJ : Jᵀ = J) (h1 : ∀ v, J v v = 1) (hc : ∀ u v, u ≠ v → |J u v| ≤ 7 / 20) (h2 : ∀ u v, u ≠ v → ∑ w ∈ others u v, J w u ^ 2 ≤ 1 / 4) (hM : (mix J).PosDef) :
    J.PosDef ∧ ∃ x : Messages (fun _ : I => Unit) src dst, Tendsto (fun k => (next (own J) (coupling J))^[k] 0) atTop (𝓝 x) ∧ next (own J) (coupling J) x = x ∧ 0 ≤ x ∧ (∀ v, (own J v - load x v).PosDef) ∧
      ∀ h, ∃! ν, nextPot (own J) (coupling J) h x ν = ν ∧ ∃ η₀ > 0, ∀ η : ℝ, 0 < η → η < η₀ → ∀ κ, Tendsto (fun k => (damp η (nextPot (own J) (coupling J) h x))^[k] κ) atTop (𝓝 ν) := by
  have hpos := pos_of_mix hJ h1 hM
  obtain ⟨X, hx, hx1, hx2, hx3, hX, X0, -, hb, hP⟩ := fixed_point hJ h1 hc h2
  refine ⟨hpos, msg X, hx, hx1, hx2, hx3, fun h => ?_⟩
  obtain ⟨ν, hν, hu⟩ := (potentials_unique hpos hX X0 hb).2.2.2 h
  refine ⟨ν, ⟨hν, (damped_iff hν).1.2 fun z hz => ?_⟩, fun κ hκ => hu κ hκ.1⟩
  obtain ⟨w, hw⟩ := hz.exists_hasEigenvector
  obtain ⟨V, rfl⟩ := pmsg_surjective w
  have h5 : pmsg (stepV J X V) = pmsg fun u v => z * V u v := by rw [← homog_msg hJ]; exact hw.apply_eq_smul
  refine eigen_re hJ h1 hc hX hP hM (V := V) (fun u v h => pmsg_injective h5 u v h) ?_
  by_contra h6
  push Not at h6
  exact hw.2 (pmsg_congr (V' := fun _ _ => 0) h6)

end Condition

/-- **The condition covers more than diagonal dominance**: the four variables of `MeanConvergence.four`, divided by `43`. Without damping their means do not converge. -/
theorem mix_four : (mix ((43 : ℝ)⁻¹ • J₄)).PosDef ∧ ∀ v, 1 < ∑ w ∈ rest v, |((43 : ℝ)⁻¹ • J₄) w v| := by
  have hj : ∀ u v, ((43 : ℝ)⁻¹ • J₄) u v = if u = v then 1 else 15 / 43 := fun u v => by
    rw [Matrix.smul_apply, J₄, of_apply, smul_eq_mul]; split_ifs <;> norm_num
  have h6 : ∀ v : Fin 4, (rest v).card = 3 := by decide
  have ha : |(15 / 43 : ℝ)| = 15 / 43 := abs_of_pos (by norm_num)
  have hJ : ((43 : ℝ)⁻¹ • J₄)ᵀ = (43 : ℝ)⁻¹ • J₄ := by ext u v; rw [transpose_apply, hj, hj]; simp only [eq_comm]
  constructor
  · refine PosDef.of_dotProduct_mulVec_pos (mix_symm hJ) fun x hx => ?_
    have e1 : ∀ u v, mix ((43 : ℝ)⁻¹ • J₄) u v = if u = v then 413 / 3698 else 195 / 3698 := fun u v => by
      have h7 : ∑ w ∈ rest v, |((43 : ℝ)⁻¹ • J₄) w v| * (1 + 2 * |((43 : ℝ)⁻¹ • J₄) w v|) / 2 = 3285 / 3698 := by
        rw [Finset.sum_congr rfl fun w hw => by rw [hj, ite_eq_right (Finset.mem_filter.1 hw).2, ha], Finset.sum_const, h6]; norm_num
      rw [mix, of_apply, h7]
      by_cases h : u = v
      · simp only [h, ite_true]; norm_num
      · rw [ite_eq_right h, ite_eq_right h, hj, ite_eq_right h, ha]; norm_num
    have e2 : star x ⬝ᵥ mix ((43 : ℝ)⁻¹ • J₄) *ᵥ x = 218 / 3698 * ∑ u, x u ^ 2 + 195 / 3698 * (∑ u, x u) ^ 2 := by
      simp [e1, dotProduct, mulVec, Fin.sum_univ_four]; ring
    obtain ⟨u, hu⟩ := Function.ne_iff.1 hx
    have h1 : 0 < ∑ u, x u ^ 2 := Finset.sum_pos' (fun _ _ => sq_nonneg _) ⟨u, Finset.mem_univ u, by have : x u ≠ 0 := hu; positivity⟩
    rw [e2]; positivity
  · intro v
    rw [Finset.sum_congr rfl fun w hw => by rw [hj, ite_eq_right (Finset.mem_filter.1 hw).2, ha], Finset.sum_const, h6]; norm_num

end Lenticulum.DampingCondition
