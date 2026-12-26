import Lenticulum.DampingCondition

/-!
# How much damping is enough

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `DampingCondition.lean`. Under the condition of that file the damping `1 / 15`, and every smaller one, makes the potentials converge from every start.
The number does not depend on the model, the number of its variables or their degrees.

* `eigen_le`: every eigenvalue of the sweep has an absolute value of at most three.
* `pair_size`: the inequality for one pair also holds a little to the left of the line of real part one.
* `damping_size`: the theorem.
-/

open Matrix Filter Topology
open scoped ComplexOrder MatrixOrder

namespace Lenticulum.DampingSize

open GraphExistence GraphMeans MeanConvergence DampingCondition

/-! ### Polynomials -/

/-- For numbers with a ratio between one and the root of two. -/
theorem ratio {s r : ℝ} (hr : r ≤ s) (hr0 : 0 ≤ r) (h : s ^ 2 ≤ 2 * r ^ 2) : 33 * (s - r) ^ 2 ≤ (s + r) ^ 2 := by
  have h1 : s ≤ 142 / 100 * r := by nlinarith
  nlinarith [mul_nonneg (sub_nonneg.2 hr) (sub_nonneg.2 h1)]

theorem cubes_half {r : ℝ} (hr0 : 0 ≤ r) (hr : r ≤ 1 / 2) : (1 + r) ^ 3 ≤ 33 * (94 / 100 * (1 - r) ^ 3) := by
  have h1 : (1 + r) ^ 3 ≤ (3 / 2) ^ 3 := pow_le_pow_left₀ (by linarith) (by linarith) 3
  have h2 : (1 / 2 : ℝ) ^ 3 ≤ (1 - r) ^ 3 := pow_le_pow_left₀ (by norm_num) (by linarith) 3
  norm_num at h1 h2; linarith

theorem cubes_small {r : ℝ} (hr0 : 0 ≤ r) (hr : r ≤ 2 / 5) : (1 + r) ^ 3 ≤ 33 * (94 / 100 * ((1 - r) ^ 2 * (7 / 10 - r))) := by
  have h1 : (1 + r) ^ 3 ≤ (7 / 5) ^ 3 := pow_le_pow_left₀ (by linarith) (by linarith) 3
  have h2 : (3 / 5 : ℝ) ^ 2 ≤ (1 - r) ^ 2 := pow_le_pow_left₀ (by norm_num) (by linarith) 2
  have h3 : (3 / 5 : ℝ) ^ 2 * (3 / 10) ≤ (1 - r) ^ 2 * (7 / 10 - r) := mul_le_mul h2 (by linarith) (by norm_num) (by positivity)
  norm_num at h1 h3; linarith

theorem cubes_large {r : ℝ} (hr0 : 1 / 2 ≤ r) (hr : r ≤ 7 / 10) : (7 / 10 - r) ^ 2 * (1 + r) ^ 3 ≤ 94 / 100 * (1 - r) ^ 3 * (7 / 10 + r) ^ 2 := by
  obtain ⟨q, rfl⟩ : ∃ q, r = 1 / 2 + q := ⟨r - 1 / 2, by ring⟩
  have q0 : 0 ≤ q := by linarith
  have q1 : 0 ≤ 1 / 5 - q := by linarith
  have h1 : (1 / 5 - q) * (2 / 5) * (3 / 2 + q) ^ 3 ≤ 94 / 100 * (1 / 2 - q) ^ 2 * (6 / 5 + q) ^ 2 := by
    nlinarith [mul_nonneg q0 q1, mul_nonneg (mul_nonneg q0 q1) q0, mul_nonneg (mul_nonneg q0 q1) (mul_nonneg q0 q1), mul_nonneg (mul_nonneg q0 q0) (mul_nonneg q0 q1), sq_nonneg (q - 1 / 10)]
  have h2 : (1 / 5 - q) * ((1 / 5 - q) * (3 / 2 + q) ^ 3) ≤ (2 / 5 * (1 / 2 - q)) * ((1 / 5 - q) * (3 / 2 + q) ^ 3) := mul_le_mul_of_nonneg_right (by linarith) (by positivity)
  have h3 := mul_le_mul_of_nonneg_left h1 (by linarith : 0 ≤ 1 / 2 - q)
  calc _ = (1 / 5 - q) * ((1 / 5 - q) * (3 / 2 + q) ^ 3) := by ring
    _ ≤ _ := h2
    _ = (1 / 2 - q) * ((1 / 5 - q) * (2 / 5) * (3 / 2 + q) ^ 3) := by ring
    _ ≤ _ := h3
    _ = _ := by ring

/-- The inequality for one pair as a polynomial, for general weights `a` and `b`; `t` is one minus the real part. -/
theorem poly {c r t N a b : ℝ} (hc : 0 < c) (hr : 0 ≤ r) (hr1 : r ≤ 7 / 10) (ht : 0 ≤ t) (ht1 : t ≤ 3 / 10) (hN : 30 * t ≤ N) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hH : 0 ≤ (1 + 2 * c) * (a * (1 - r) - b * (1 + r)) - 8 * c * r * (1 - r ^ 2))
    (h : b * (1 + r) ^ 3 ≤ 94 / 100 * (a * ((1 - r) ^ 2 * (7 / 10 - r))) ∨
      b * (1 + r) ^ 3 ≤ 94 / 100 * (a * (1 - r) ^ 3) ∧ (1 + 2 * c) * (b * (1 + r) ^ 3) ≤ 8 * ((1 + 2 * c) * (a * (1 - r) - b * (1 + r)) - 8 * c * r * (1 - r ^ 2))) :
    0 ≤ (1 + 2 * c) * (a * ((1 - r) * (N - (1 + r) * t)) * (N - 2 * (1 - r) * t + (1 - r) ^ 2) - b * ((1 + r) * (N - (1 - r) * t)) * (N - 2 * (1 + r) * t + (1 + r) ^ 2)) -
      8 * c * r * (((1 + r) * (N - (1 - r) * t)) * ((1 - r) * (N - (1 + r) * t))) := by
  obtain ⟨H, hH'⟩ : ∃ H, H = (1 + 2 * c) * (a * (1 - r) - b * (1 + r)) - 8 * c * r * (1 - r ^ 2) := ⟨_, rfl⟩
  rw [← hH'] at hH h
  have N0 : 0 ≤ N := by linarith
  obtain ⟨n1, hn1⟩ : ∃ n1, n1 = N - (1 - r) * t := ⟨_, rfl⟩
  obtain ⟨n2, hn2⟩ : ∃ n2, n2 = N - (1 + r) * t := ⟨_, rfl⟩
  have e : (1 + 2 * c) * (a * ((1 - r) * (N - (1 + r) * t)) * (N - 2 * (1 - r) * t + (1 - r) ^ 2) - b * ((1 + r) * (N - (1 - r) * t)) * (N - 2 * (1 + r) * t + (1 + r) ^ 2)) -
      8 * c * r * (((1 + r) * (N - (1 - r) * t)) * ((1 - r) * (N - (1 + r) * t))) =
      H * (n1 * n2) + (1 + 2 * c) * (a * (1 - r) ^ 2 * ((1 - r - t) * n2) - b * (1 + r) ^ 2 * ((1 + r - t) * n1)) := by rw [hH', hn1, hn2]; ring
  rw [e]
  have m1 : n1 ≤ N := by rw [hn1]; nlinarith
  have m2 : 96 / 100 * N ≤ n1 := by rw [hn1]; nlinarith
  have m3 : 94 / 100 * N ≤ n2 := by rw [hn2]; nlinarith
  have m4 : 0 ≤ n1 := by linarith
  have m5 : 0 ≤ n2 := by linarith
  have hB : b * (1 + r) ^ 2 * ((1 + r - t) * n1) ≤ b * (1 + r) ^ 3 * N := by
    have : (1 + r - t) * n1 ≤ (1 + r) * N := mul_le_mul (by linarith) m1 m4 (by linarith)
    calc _ ≤ b * (1 + r) ^ 2 * ((1 + r) * N) := mul_le_mul_of_nonneg_left this (by positivity)
      _ = _ := by ring
  have hc2 : 0 ≤ 1 + 2 * c := by linarith
  have hn : 0 ≤ H * (n1 * n2) := mul_nonneg hH (mul_nonneg m4 m5)
  rcases h with h | ⟨h, h'⟩
  · have h1 : (7 / 10 - r) * (94 / 100 * N) ≤ (1 - r - t) * n2 := mul_le_mul (by linarith) m3 (by linarith) (by linarith)
    have h2 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ a * (1 - r) ^ 2)
    have h3 := mul_le_mul_of_nonneg_right h N0
    refine add_nonneg hn (mul_nonneg hc2 ?_)
    linarith
  · obtain ⟨σ, hσ⟩ : ∃ σ, σ = 10 / 3 * t := ⟨_, rfl⟩
    have s0 : 0 ≤ σ := by linarith
    have s1 : 0 ≤ 1 - σ := by linarith
    have h1 : (1 - r) * (1 - σ) * (94 / 100 * N) ≤ (1 - r - t) * n2 := mul_le_mul (by nlinarith) m3 (by linarith) (by linarith)
    have h2 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ a * (1 - r) ^ 2)
    have h3 := mul_le_mul_of_nonneg_right h (mul_nonneg s1 N0)
    have h4 : 8 * (σ * N) ≤ n1 * n2 := by
      have h5 : 96 / 100 * N * (94 / 100 * N) ≤ n1 * n2 := mul_le_mul m2 m3 (by linarith) m4
      have h6 : 9 * σ * N ≤ N * N := mul_le_mul_of_nonneg_right (by linarith) N0
      nlinarith [mul_nonneg s0 N0]
    have h5 := mul_le_mul_of_nonneg_left h4 hH
    have h6 := mul_le_mul_of_nonneg_right h' (mul_nonneg s0 N0)
    have h7 : 0 ≤ (1 + 2 * c) * (a * (1 - r) ^ 2 * ((1 - r - t) * n2) - b * (1 + r) ^ 3 * ((1 - σ) * N)) := mul_nonneg hc2 (by linarith)
    have h8 := mul_nonneg hc2 (sub_nonneg.2 hB)
    linarith

/-- The first weights, for `r ^ 2` at most `2 * c ^ 2`. -/
theorem poly_low {c r t N : ℝ} (hc : 0 < c) (hc1 : c ≤ 7 / 20) (hr : c ≤ r) (hr2 : r ^ 2 ≤ 2 * c ^ 2) (ht : 0 ≤ t) (ht1 : t ≤ 3 / 10) (hN : 30 * t ≤ N) :
    0 ≤ (1 + 2 * c) * (2 * (r + c) ^ 2 * ((1 - r) * (N - (1 + r) * t)) * (N - 2 * (1 - r) * t + (1 - r) ^ 2) - 2 * (r - c) ^ 2 * ((1 + r) * (N - (1 - r) * t)) * (N - 2 * (1 + r) * t + (1 + r) ^ 2)) -
      8 * c * r * (((1 + r) * (N - (1 - r) * t)) * ((1 - r) * (N - (1 + r) * t))) := by
  have r0 : 0 < r := hc.trans_le hr
  have r1 : r ≤ 1 / 2 := by nlinarith
  have h1 := ratio hr hc.le hr2
  have e : (1 + 2 * c) * (2 * (r + c) ^ 2 * (1 - r) - 2 * (r - c) ^ 2 * (1 + r)) - 8 * c * r * (1 - r ^ 2) = 4 * r * (3 * c ^ 2 - r ^ 2 - 2 * c ^ 3) := by ring
  have h2 : 3 / 10 * c ^ 2 ≤ 3 * c ^ 2 - r ^ 2 - 2 * c ^ 3 := by nlinarith [mul_nonneg (sq_nonneg c) (sub_nonneg.2 hc1)]
  refine poly hc r0.le (by linarith) ht ht1 hN (by positivity) (by positivity) (by rw [e]; have := (by positivity : 0 ≤ 3 / 10 * c ^ 2).trans h2; positivity) ?_
  rcases le_total r (2 / 5) with h | h
  · left
    have h3 := mul_le_mul h1 (cubes_small r0.le h) (by positivity) (by positivity)
    linarith
  · right
    constructor
    · have h3 := mul_le_mul h1 (cubes_half r0.le r1) (by positivity) (by positivity)
      linarith
    · rw [e]
      have h3 : (r - c) ^ 2 ≤ 18 / 100 * c ^ 2 := by nlinarith
      have h4 : (1 + r) ^ 3 ≤ (3 / 2) ^ 3 := pow_le_pow_left₀ (by linarith) (by linarith) 3
      have h5 : (r - c) ^ 2 * (1 + r) ^ 3 ≤ 18 / 100 * c ^ 2 * (3 / 2) ^ 3 := mul_le_mul h3 h4 (by positivity) (by positivity)
      have h6 : 2 / 5 * (3 / 10 * c ^ 2) ≤ r * (3 * c ^ 2 - r ^ 2 - 2 * c ^ 3) := mul_le_mul h h2 (by positivity) r0.le
      have h7 : (1 + 2 * c) * (2 * (r - c) ^ 2 * (1 + r) ^ 3) ≤ 17 / 10 * (2 * (18 / 100 * c ^ 2 * (3 / 2) ^ 3)) := mul_le_mul (by linarith) (by linarith) (by positivity) (by norm_num)
      nlinarith [sq_nonneg c]

/-- The second weights, for `r ^ 2` at least `2 * c ^ 2`. -/
theorem poly_high {c r t N : ℝ} (hc : 0 < c) (hc1 : c ≤ 7 / 20) (hr0 : 0 < r) (hr : r ≤ 2 * c) (hr2 : 2 * c ^ 2 ≤ r ^ 2) (ht : 0 ≤ t) (ht1 : t ≤ 3 / 10) (hN : 30 * t ≤ N) :
    0 ≤ (1 + 2 * c) * ((2 * c + r) ^ 2 * ((1 - r) * (N - (1 + r) * t)) * (N - 2 * (1 - r) * t + (1 - r) ^ 2) - (2 * c - r) ^ 2 * ((1 + r) * (N - (1 - r) * t)) * (N - 2 * (1 + r) * t + (1 + r) ^ 2)) -
      8 * c * r * (((1 + r) * (N - (1 - r) * t)) * ((1 - r) * (N - (1 + r) * t))) := by
  have r1 : r ≤ 7 / 10 := by linarith
  have h1 := ratio hr hr0.le (by nlinarith)
  have e : (1 + 2 * c) * ((2 * c + r) ^ 2 * (1 - r) - (2 * c - r) ^ 2 * (1 + r)) - 8 * c * r * (1 - r ^ 2) = 2 * r * ((1 - 2 * c) * ((2 * c - r) * (2 * c + r))) := by ring
  have w0 : 0 ≤ 2 * c - r := by linarith
  have w1 : 0 ≤ 1 - 2 * c := by linarith
  refine poly hc hr0.le r1 ht ht1 hN (by positivity) (by positivity) (by rw [e]; positivity) ?_
  rcases le_total r (2 / 5) with h | h
  · left
    have h3 := mul_le_mul h1 (cubes_small hr0.le h) (by positivity) (by positivity)
    linarith
  · right
    constructor
    · rcases le_total r (1 / 2) with h2 | h2
      · have h3 := mul_le_mul h1 (cubes_half hr0.le h2) (by positivity) (by positivity)
        linarith
      · have h3 : (2 * c - r) * (7 / 10 + r) ≤ (7 / 10 - r) * (2 * c + r) := by nlinarith
        have h4 : ((2 * c - r) * (7 / 10 + r)) ^ 2 ≤ ((7 / 10 - r) * (2 * c + r)) ^ 2 := pow_le_pow_left₀ (by positivity) h3 2
        have h5 := mul_le_mul_of_nonneg_right h4 (by positivity : 0 ≤ (1 + r) ^ 3)
        have h6 := mul_le_mul_of_nonneg_left (cubes_large h2 r1) (sq_nonneg (2 * c + r))
        refine le_of_mul_le_mul_right ?_ (by positivity : 0 < (7 / 10 + r) ^ 2)
        linarith
    · rw [e]
      have h3 : (7 / 10 - r) * (1 + r) ^ 3 ≤ 9 / 10 := by
        obtain ⟨q, rfl⟩ : ∃ q, r = 2 / 5 + q := ⟨r - 2 / 5, by ring⟩
        have q0 : 0 ≤ q := by linarith
        nlinarith [mul_nonneg q0 q0, mul_nonneg (mul_nonneg q0 q0) q0, mul_nonneg (mul_nonneg q0 q0) (mul_nonneg q0 q0)]
      have h4 : (2 * c - r) * (1 + r) ^ 3 ≤ 9 / 10 := (mul_le_mul_of_nonneg_right (by linarith) (by positivity)).trans h3
      have h5 : (1 + 2 * c) * ((2 * c - r) * (1 + r) ^ 3) ≤ 17 / 10 * (9 / 10) := mul_le_mul (by linarith) h4 (by positivity) (by norm_num)
      have h6 : 3 / 10 * (4 / 5) ≤ (1 - 2 * c) * (2 * c + r) := mul_le_mul (by linarith) (by linarith) (by norm_num) w1
      have h7 : 2 / 5 * (3 / 10 * (4 / 5)) ≤ r * ((1 - 2 * c) * (2 * c + r)) := mul_le_mul h h6 (by norm_num) hr0.le
      have h8 : (1 + 2 * c) * ((2 * c - r) * (1 + r) ^ 3) ≤ 16 * (r * ((1 - 2 * c) * (2 * c + r))) := by norm_num at h5 h7; linarith
      have := mul_le_mul_of_nonneg_left h8 w0
      linarith

/-- `DampingCondition.quotient_bounds` to the left of the line. -/
theorem quotient_size {t N u : ℝ} (ht : 0 ≤ t) (ht1 : t ≤ 3 / 10) (hN : 30 * t ≤ N) (hu : 0 ≤ u) (hu1 : u ≤ 49 / 100) (hD : 0 < ((1 - t) ^ 2 - (N - t ^ 2) - u) ^ 2 + 4 * (1 - t) ^ 2 * (N - t ^ 2)) :
    (1 - u) * ((1 - t) ^ 2 - (N - t ^ 2) - u) / (((1 - t) ^ 2 - (N - t ^ 2) - u) ^ 2 + 4 * (1 - t) ^ 2 * (N - t ^ 2)) ≤ 1 ∧
      -(1 / 5) ≤ (1 - u) * ((1 - t) ^ 2 - (N - t ^ 2) - u) / (((1 - t) ^ 2 - (N - t ^ 2) - u) ^ 2 + 4 * (1 - t) ^ 2 * (N - t ^ 2)) := by
  obtain ⟨X, hX⟩ : ∃ X, X = (1 - t) ^ 2 := ⟨_, rfl⟩
  obtain ⟨Y, hY⟩ : ∃ Y, Y = N - t ^ 2 := ⟨_, rfl⟩
  rw [← hX, ← hY] at hD ⊢
  have x1 : 49 / 100 ≤ X := by rw [hX]; nlinarith
  have x2 : 1 - 2 * t ≤ X := by rw [hX]; nlinarith [sq_nonneg t]
  have y1 : 29 * t ≤ Y := by rw [hY]; nlinarith
  have y0 : 0 ≤ Y := by linarith
  constructor
  · rw [div_le_one hD]
    obtain ⟨s, hs⟩ : ∃ s, s = X - Y - u := ⟨_, rfl⟩
    rw [← hs]
    rcases le_total s 0 with h | h
    · have := mul_nonneg (by linarith : 0 ≤ 1 - u) (neg_nonneg.2 h)
      nlinarith [sq_nonneg s, mul_nonneg (by linarith : 0 ≤ X) y0]
    · have h1 : (1 - u - s) * s ≤ 2 * Y * s := mul_le_mul_of_nonneg_right (by linarith) h
      have h2 : 2 * Y * s ≤ 2 * Y * X := mul_le_mul_of_nonneg_left (by linarith) (by linarith)
      nlinarith [mul_nonneg (by linarith : 0 ≤ X) y0]
  · rw [le_div_iff₀ hD]
    obtain ⟨s, hs⟩ : ∃ s, s = Y + u - X := ⟨_, rfl⟩
    rw [show X - Y - u = -s by rw [hs]; ring]
    rcases le_total s 0 with h | h
    · have := mul_nonneg (by linarith : 0 ≤ 1 - u) (neg_nonneg.2 h)
      nlinarith [sq_nonneg s, mul_nonneg (by linarith : 0 ≤ X) y0]
    · have h1 : 14 / 15 - s / 15 ≤ X := by
        have : N ≤ s + 1 := by rw [hs, hX, hY]; nlinarith
        linarith
      have hYs : Y = s + X - u := by rw [hs]; ring
      have h2 : 0 ≤ (s + 2 * X) ^ 2 - 5 * s := by
        have : (13 / 15 * s + 28 / 15) ^ 2 ≤ (s + 2 * X) ^ 2 := pow_le_pow_left₀ (by positivity) (by linarith) 2
        nlinarith [sq_nonneg (s - 1)]
      have h3 : 0 ≤ s ^ 2 + 4 * X * (s + X - 49 / 100) - 51 / 20 * s := by
        rcases le_total s 1 with h4 | h4
        · have h5 : 13 / 15 ≤ X := by linarith
          nlinarith [mul_nonneg h (by linarith : 0 ≤ X - 13 / 15), mul_nonneg (by linarith : 0 ≤ X - 13 / 15) (by linarith : 0 ≤ X - 49 / 100), sq_nonneg s]
        · nlinarith [mul_nonneg h (by linarith : 0 ≤ X - 49 / 100), mul_nonneg (by linarith : 0 ≤ X) (by linarith : 0 ≤ X - 49 / 100)]
      have h4 : s ^ 2 + 4 * X * Y - 5 * (1 - u) * s = (1 - 100 / 49 * u) * ((s + 2 * X) ^ 2 - 5 * s) + 100 / 49 * u * (s ^ 2 + 4 * X * (s + X - 49 / 100) - 51 / 20 * s) := by rw [hYs]; ring
      have h5 := add_nonneg (mul_nonneg (by linarith : 0 ≤ 1 - 100 / 49 * u) h2) (mul_nonneg (by positivity : 0 ≤ 100 / 49 * u) h3)
      rw [← h4] at h5
      linarith

/-! ### One pair -/

/-- From the polynomial to the two fractions `E` and `F` of `DampingCondition.split`, with the denominators `A` and `B`. -/
theorem fractions {c r a b n1 n2 A B : ℝ} (hA : 0 < A) (hB : 0 < B) (h : 0 ≤ (1 + 2 * c) * (a * ((1 - r) * n2) * A - b * ((1 + r) * n1) * B) - 8 * c * r * (((1 + r) * n1) * ((1 - r) * n2))) :
    0 ≤ (1 + 2 * c) * (a * ((1 - r) * n2 / B) - b * ((1 + r) * n1 / A)) - 8 * c * r * (((1 + r) * n1 / A) * ((1 - r) * n2 / B)) := by
  have e : (1 + 2 * c) * (a * ((1 - r) * n2 / B) - b * ((1 + r) * n1 / A)) - 8 * c * r * (((1 + r) * n1 / A) * ((1 - r) * n2 / B)) =
      ((1 + 2 * c) * (a * ((1 - r) * n2) * A - b * ((1 + r) * n1) * B) - 8 * c * r * (((1 + r) * n1) * ((1 - r) * n2))) / (A * B) := by field_simp
  rw [e]; exact div_nonneg h (by positivity)

/-- The last step: `D` is the determinant, `R` the product of `r` and `1 - g.re`. -/
theorem weights {c p q r R E F : ℝ} (hc : 0 < c) (hr2 : r ^ 2 = p * q) (hp : c ≤ p) (hp2 : p ≤ 2 * c) (hq : c ≤ q) (hq2 : q ≤ 2 * c) (hR : 0 ≤ R) (g2 : R = (E - F) / 2)
    (h1 : r ^ 2 ≤ 2 * c ^ 2 → 0 ≤ (1 + 2 * c) * (2 * (r + c) ^ 2 * F - 2 * (r - c) ^ 2 * E) - 8 * c * r * (E * F))
    (h2 : 2 * c ^ 2 ≤ r ^ 2 → 0 ≤ (1 + 2 * c) * ((2 * c + r) ^ 2 * F - (2 * c - r) ^ 2 * E) - 8 * c * r * (E * F)) :
    0 ≤ (1 + 2 * c) * ((2 * c + r) ^ 2 * F - (2 * c - r) ^ 2 * E) - 8 * c * r * (E * F) + 2 * (1 + 2 * c) * R * (4 * c ^ 2 + r ^ 2 - 2 * c * (p + q)) := by
  have w3 : 0 ≤ (1 + 2 * c) * R := by positivity
  rcases le_total (r ^ 2) (2 * c ^ 2) with h | h
  · have h3 := h1 h
    have h4 : 2 * c ^ 2 - r ^ 2 ≤ 4 * c ^ 2 + r ^ 2 - 2 * c * (p + q) := by nlinarith [mul_nonneg (sub_nonneg.2 hp) (sub_nonneg.2 hq)]
    have h5 := mul_le_mul_of_nonneg_left h4 w3
    have h6 : 2 * ((1 + 2 * c) * R * (2 * c ^ 2 - r ^ 2)) = (1 + 2 * c) * ((E - F) * (2 * c ^ 2 - r ^ 2)) := by rw [g2]; ring
    linarith
  · have h3 := h2 h
    have h4 : 0 ≤ 4 * c ^ 2 + r ^ 2 - 2 * c * (p + q) := by nlinarith [mul_nonneg (sub_nonneg.2 hp2) (sub_nonneg.2 hq2)]
    have h5 := mul_nonneg w3 h4
    linarith

/-- **One pair, a little to the left of the line**: `z` has an absolute value of at most three and lies outside the disc in which the damping `1 / 15` contracts. -/
theorem pair_size {c p q : ℝ} {z : ℂ} (hc : 0 < c) (hc1 : c ≤ 7 / 20) (hp : c ≤ p) (hp2 : p ≤ 2 * c) (hq : c ≤ q) (hq2 : q ≤ 2 * c) (hz : 30 * (1 - z.re) ≤ Complex.normSq (z - 1)) (hz3 : Complex.normSq z ≤ 9) {g : ℂ}
    (hg : g = ((1 - p * q : ℝ) : ℂ) / (z ^ 2 - (p * q : ℝ))) :
    0 ≤ (1 + 2 * c) / 2 - (1 - g.re) * p ∧ 0 ≤ (1 + 2 * c) / 2 - (1 - g.re) * q ∧
      ((g * z).re - (1 - 2 * c) / 2) ^ 2 ≤ ((1 + 2 * c) / 2 - (1 - g.re) * p) * ((1 + 2 * c) / 2 - (1 - g.re) * q) := by
  rcases le_total 1 z.re with h | h
  · exact pair_bound hc hc1 hp hp2 hq hq2 h hg
  obtain ⟨r, hr⟩ : ∃ r, r = √(p * q) := ⟨_, rfl⟩
  have hp0 := hc.trans_le hp
  have hq0 := hc.trans_le hq
  have hr2 : r ^ 2 = p * q := by rw [hr]; exact Real.sq_sqrt (by positivity)
  have hr0 : 0 ≤ r := hr ▸ Real.sqrt_nonneg _
  have r1 : c ≤ r := by nlinarith
  have r2 : r ≤ 2 * c := by nlinarith
  have hr3 : 0 < r := hc.trans_le r1
  rw [← hr2] at hg
  obtain ⟨t, ht⟩ : ∃ t, t = 1 - z.re := ⟨_, rfl⟩
  obtain ⟨y, hy⟩ : ∃ y, y = z.im := ⟨_, rfl⟩
  have t0 : 0 ≤ t := by linarith
  have hzz : z = ⟨-t + 1, y⟩ := Complex.ext (by simp [ht]) (by simp [hy])
  obtain ⟨N, hN⟩ : ∃ N, N = (-t) ^ 2 + y ^ 2 := ⟨_, rfl⟩
  have n1 : Complex.normSq (z - 1) = N := by rw [hzz, Complex.normSq_apply, hN]; simp; ring
  have n2 : Complex.normSq z = N - 2 * t + 1 := by rw [hzz, Complex.normSq_apply, hN]; simp; ring
  rw [n1, ← ht] at hz
  rw [n2] at hz3
  have t1 : t ≤ 3 / 10 := by linarith
  have b0 : 0 < 1 - r := by linarith
  have d1 : 0 < N + 2 * (1 - r) * -t + (1 - r) ^ 2 := by nlinarith [mul_nonneg hr0 t0]
  have d2 : 0 < N + 2 * (1 + r) * -t + (1 + r) ^ 2 := by nlinarith [mul_nonneg hr0 t0]
  obtain ⟨g1, g2, hgr, hD⟩ := split hzz hN d1 d2 hg
  obtain ⟨E, hE⟩ : ∃ E, E = (1 + r) * (N + (1 - r) * -t) / (N + 2 * (1 - r) * -t + (1 - r) ^ 2) := ⟨_, rfl⟩
  obtain ⟨F, hF⟩ : ∃ F, F = (1 - r) * (N + (1 + r) * -t) / (N + 2 * (1 + r) * -t + (1 + r) ^ 2) := ⟨_, rfl⟩
  rw [← hE, ← hF] at g1 g2
  obtain ⟨W, hW⟩ : ∃ W, W = 1 - g.re := ⟨_, rfl⟩
  have hy2 : y ^ 2 = N - t ^ 2 := by rw [hN]; ring
  rw [show (-t + 1) ^ 2 = (1 - t) ^ 2 by ring, hy2] at hgr hD
  have hQ := quotient_size (u := r ^ 2) t0 t1 hz (sq_nonneg r) (by nlinarith) hD
  rw [← hgr] at hQ
  have w1 : 0 ≤ W := by linarith [hQ.1]
  have w2 : W ≤ 6 / 5 := by linarith [hQ.2]
  rw [← hW] at g2 ⊢
  have q1 : 0 ≤ (1 + 2 * c) / 2 - W * p := by nlinarith
  have q2 : 0 ≤ (1 + 2 * c) / 2 - W * q := by nlinarith
  refine ⟨q1, q2, ?_⟩
  -- `a F - b E` with common denominators
  have k0 : ∀ a b : ℝ, 0 ≤ (1 + 2 * c) * (a * ((1 - r) * (N - (1 + r) * t)) * (N - 2 * (1 - r) * t + (1 - r) ^ 2) - b * ((1 + r) * (N - (1 - r) * t)) * (N - 2 * (1 + r) * t + (1 + r) ^ 2)) -
      8 * c * r * (((1 + r) * (N - (1 - r) * t)) * ((1 - r) * (N - (1 + r) * t))) → 0 ≤ (1 + 2 * c) * (a * F - b * E) - 8 * c * r * (E * F) := fun a b h => by
    have h' := fractions (c := c) (r := r) (a := a) (b := b) (n1 := N + (1 - r) * -t) (n2 := N + (1 + r) * -t) d1 d2 (h.trans_eq (by ring))
    rwa [← hE, ← hF] at h'
  have k3 := pair_det (c := c) hr2 g2
  have k4 := weights hc hr2 hp hp2 hq hq2 (mul_nonneg hr0 w1) g2 (fun h2 => k0 _ _ (poly_low hc hc1 r1 h2 t0 t1 hz)) fun h2 => k0 _ _ (poly_high hc hc1 hr3 r2 h2 t0 t1 hz)
  rw [← k3] at k4
  have k6 := nonneg_of_mul_nonneg_right k4 (by positivity : 0 < 8 * c * r)
  rw [g1]; linarith

/-! ### The theorem -/

section Size

variable {I : Type*} [Fintype I] [LinearOrder I] {J : Matrix I I ℝ}

/-- **The eigenvalues of the sweep have an absolute value of at most three.** -/
theorem eigen_le {X : I → I → ℝ} (h1 : ∀ v, J v v = 1) (h2 : ∀ u v, u ≠ v → ∑ w ∈ others u v, J w u ^ 2 ≤ 1 / 4) (hX : ∀ u v, u ≠ v → X u v ≤ 2 * J u v ^ 2) (hM : (mix J).PosDef)
    {z : ℂ} {V : I → I → ℂ} (hV : ∀ u v, u ≠ v → stepV J X V u v = z * V u v) (h0 : ∃ u v, u ≠ v ∧ V u v ≠ 0) : ‖z‖ ≤ 3 := by
  obtain ⟨u₀, v₀, huv₀, hV₀⟩ := h0
  by_cases hz : z = 0
  · rw [hz, norm_zero]; norm_num
  -- the row sums
  have hrow : ∀ u v, u ≠ v → ∑ w ∈ others u v, |J w u| ≤ 3 * cavity J X u v ∧ 0 < cavity J X u v := fun u v huv => by
    have a1 := hM.diag_pos (i := u)
    rw [mix, of_apply, ite_eq_left rfl, others_sum (fun w => |J w u| * (1 + 2 * |J w u|) / 2) huv.symm] at a1
    have a2 : ∑ w ∈ others u v, |J w u| * (1 + 2 * |J w u|) / 2 = (∑ w ∈ others u v, |J w u|) / 2 + ∑ w ∈ others u v, J w u ^ 2 := by
      rw [Finset.sum_div, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun w _ => by rw [← sq_abs (J w u)]; ring
    have a3 : 0 ≤ |J v u| * (1 + 2 * |J v u|) / 2 := by positivity
    have a4 : ∑ w ∈ others u v, X w u ≤ 2 * ∑ w ∈ others u v, J w u ^ 2 := by
      rw [Finset.mul_sum]
      exact Finset.sum_le_sum fun w hw => hX w u (Finset.mem_filter.1 hw).2.1
    have a5 := h2 u v huv
    rw [cavity, h1]
    rw [a2] at a1
    constructor <;> linarith
  -- no message without a coupling
  have hzero : ∀ u v, u ≠ v → J u v = 0 → V u v = 0 := fun u v huv h => by
    have h3 := hV u v huv
    rw [stepV, h] at h3
    simp only [zero_div, Complex.ofReal_zero, neg_zero, zero_mul] at h3
    exact (mul_eq_zero.1 h3.symm).resolve_left hz
  -- the largest message in units of its coupling
  obtain ⟨e, he, hmax⟩ := Finset.exists_max_image (Finset.univ.filter fun e : I × I => e.1 ≠ e.2) (fun e => ‖V e.1 e.2‖ / |J e.1 e.2|) ⟨(u₀, v₀), by simpa using huv₀⟩
  obtain ⟨u, v⟩ := e
  have huv : u ≠ v := (Finset.mem_filter.1 he).2
  obtain ⟨B, hB⟩ : ∃ B, B = ‖V u v‖ / |J u v| := ⟨_, rfl⟩
  have b1 : ∀ a b, a ≠ b → ‖V a b‖ ≤ |J a b| * B := fun a b hab => by
    by_cases h : J a b = 0
    · rw [hzero a b hab h, norm_zero, h, abs_zero, zero_mul]
    · have := hmax (a, b) (by simpa using hab)
      simp only [← hB] at this
      rw [div_le_iff₀ (abs_pos.2 h)] at this
      linarith
  have b2 : 0 < B := by
    have := (norm_pos_iff.2 hV₀).trans_le (b1 u₀ v₀ huv₀)
    exact pos_of_mul_pos_right this (abs_nonneg _)
  have hj : 0 < |J u v| := by
    rcases (abs_nonneg (J u v)).eq_or_lt with h | h
    · rw [hB, ← h, div_zero] at b2; exact absurd b2 (lt_irrefl _)
    · exact h
  have b3 : ‖V u v‖ = |J u v| * B := by rw [hB]; field_simp
  obtain ⟨c1, c2⟩ := hrow u v huv
  have b4 : ‖∑ w ∈ others u v, V w u‖ ≤ 3 * cavity J X u v * B := by
    refine (norm_sum_le _ _).trans ((Finset.sum_le_sum fun w hw => b1 w u (Finset.mem_filter.1 hw).2.1).trans ?_)
    rw [← Finset.sum_mul]
    exact mul_le_mul_of_nonneg_right c1 b2.le
  have b5 : ‖z‖ * (|J u v| * B) ≤ 3 * (|J u v| * B) := by
    rw [← b3, ← norm_mul, ← hV u v huv, stepV, b3, norm_mul, norm_neg, Complex.norm_real, Real.norm_eq_abs, abs_div, abs_of_pos c2]
    calc _ ≤ |J u v| / cavity J X u v * (3 * cavity J X u v * B) := mul_le_mul_of_nonneg_left b4 (by positivity)
      _ = _ := by field_simp
  exact le_of_mul_le_mul_right b5 (by positivity)

/-- The eigenvalues lie in the disc in which every damping up to `1 / 15` contracts. -/
theorem eigen_disc {X : I → I → ℝ} (hJ : Jᵀ = J) (h1 : ∀ v, J v v = 1) (hc : ∀ u v, u ≠ v → |J u v| ≤ 7 / 20) (h2 : ∀ u v, u ≠ v → ∑ w ∈ others u v, J w u ^ 2 ≤ 1 / 4) (hX : ∀ u v, u ≠ v → stepX J X u v = X u v)
    (hX2 : ∀ u v, u ≠ v → X u v ≤ 2 * J u v ^ 2) (hP : ∀ u v, u ≠ v → 1 / 2 ≤ cavity J X u v ∧ cavity J X u v ≤ 1) (hM : (mix J).PosDef)
    {z : ℂ} {V : I → I → ℂ} (hV : ∀ u v, u ≠ v → stepV J X V u v = z * V u v) (h0 : ∃ u v, u ≠ v ∧ V u v ≠ 0) : Complex.normSq (z - 1) < 30 * (1 - z.re) := by
  by_contra hz
  rw [not_lt] at hz
  have h3 := eigen_le h1 h2 hX2 hM hV h0
  have h4 : Complex.normSq z ≤ 9 := by rw [Complex.normSq_eq_norm_sq]; nlinarith [norm_nonneg z]
  obtain ⟨u, v, huv, h⟩ := h0
  refine h (no_eigen hJ h1 hc hX hP hM (fun s hs hs1 h5 => ?_) (fun c p q a1 a2 a3 a4 a5 a6 g hg => pair_size a1 a2 a3 a4 a5 a6 hz h4 hg) hV u v huv)
  have e1 : z.re ^ 2 - z.im ^ 2 = s := by have := congrArg Complex.re h5; simpa [pow_two] using this
  have e2 : z.re * z.im = 0 := by have h6 := congrArg Complex.im h5; rw [pow_two, Complex.mul_im, Complex.ofReal_im] at h6; linarith
  have e3 : z.im = 0 := by
    rcases mul_eq_zero.1 e2 with h | h
    · rw [h] at e1; nlinarith [sq_nonneg z.im]
    · exact h
  rw [Complex.normSq_apply] at hz
  simp only [Complex.sub_re, Complex.one_re, Complex.sub_im, Complex.one_im, e3] at hz
  rw [e3] at e1
  have e4 : z.re < 1 := by nlinarith
  have e5 : -1 < z.re := by nlinarith
  nlinarith

/-- **The damping `1 / 15` is enough.** Under the condition of `DampingCondition.damping`, `J` is positive definite, the precisions converge from zero to a fixed point `x` with positive beliefs, for every data the potentials have one fixed point,
and with every damping between zero and `1 / 15` they converge to it from every start. -/
theorem damping_size (hJ : Jᵀ = J) (h1 : ∀ v, J v v = 1) (hc : ∀ u v, u ≠ v → |J u v| ≤ 7 / 20) (h2 : ∀ u v, u ≠ v → ∑ w ∈ others u v, J w u ^ 2 ≤ 1 / 4) (hM : (mix J).PosDef) :
    J.PosDef ∧ ∃ x : Messages (fun _ : I => Unit) src dst, Tendsto (fun k => (next (own J) (coupling J))^[k] 0) atTop (𝓝 x) ∧ next (own J) (coupling J) x = x ∧ 0 ≤ x ∧ (∀ v, (own J v - load x v).PosDef) ∧
      ∀ h, ∃! ν, nextPot (own J) (coupling J) h x ν = ν ∧ ∀ η : ℝ, 0 < η → η ≤ 1 / 15 → ∀ κ, Tendsto (fun k => (damp η (nextPot (own J) (coupling J) h x))^[k] κ) atTop (𝓝 ν) := by
  have hpos := pos_of_mix hJ h1 hM
  obtain ⟨X, hx, hx1, hx2, hx3, hX, X0, hX2, hb, hP⟩ := fixed_point hJ h1 hc h2
  refine ⟨hpos, msg X, hx, hx1, hx2, hx3, fun h => ?_⟩
  obtain ⟨ν, hν, hu⟩ := (potentials_unique hpos hX X0 hb).2.2.2 h
  refine ⟨ν, ⟨hν, fun η η0 η1 => (damp_iff (nextPot_eq hν) η).2 ((powers_iff _).2 fun w hw => ?_)⟩, fun κ hκ => hu κ hκ.1⟩
  obtain ⟨a, ha⟩ := hw.exists_hasEigenvector
  obtain ⟨V, rfl⟩ := pmsg_surjective a
  -- the eigenvalue of the sweep itself
  have hη : (η : ℂ) ≠ 0 := by exact_mod_cast η0.ne'
  obtain ⟨z, hz⟩ : ∃ z : ℂ, w = 1 - η + η * z := ⟨(w - 1 + η) / η, by rw [mul_div_cancel₀ _ hη]; ring⟩
  have h5 : homog (own J) (coupling J) (msg X) (pmsg V) = z • pmsg V := by
    have h6 := ha.apply_eq_smul
    simp only [LinearMap.add_apply, LinearMap.smul_apply, one_apply_eq_self] at h6
    have h7 : (η : ℂ) • homog (own J) (coupling J) (msg X) (pmsg V) = (η : ℂ) • (z • pmsg V) := by
      rw [eq_sub_of_add_eq' h6, hz, ← sub_smul, smul_smul]; congr 1; ring
    exact smul_right_injective _ hη h7
  have h6 : pmsg (stepV J X V) = pmsg fun u v => z * V u v := by rw [← homog_msg hJ]; exact h5
  have h7 := eigen_disc hJ h1 hc h2 hX hX2 hP hM (V := V) (fun u v h => pmsg_injective h6 u v h) (by
    by_contra h8
    push Not at h8
    exact ha.2 (pmsg_congr (V' := fun _ _ => 0) h8))
  have h8 : ‖w‖ ^ 2 < 1 := by
    have e : Complex.normSq w = 1 - 2 * η * (1 - z.re) + η ^ 2 * Complex.normSq (z - 1) := by rw [hz, Complex.normSq_apply, Complex.normSq_apply]; simp; ring
    rw [← Complex.normSq_eq_norm_sq, e]
    have h9 : 0 < 1 - z.re := by linarith [Complex.normSq_nonneg (z - 1)]
    have h10 : η ^ 2 * Complex.normSq (z - 1) < η ^ 2 * (30 * (1 - z.re)) := mul_lt_mul_of_pos_left h7 (by positivity)
    nlinarith [mul_nonneg (mul_nonneg η0.le h9.le) (sub_nonneg.2 η1)]
  nlinarith [norm_nonneg w]

end Size

end Lenticulum.DampingSize
