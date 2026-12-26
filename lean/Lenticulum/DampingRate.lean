import Lenticulum.RateNumbers

/-!
# How fast the damped sweeps converge

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `DampingVector.lean`. The condition is the same. `δ` is a number between zero and the smallest eigenvalue of the joint precision, scaled so that
each variable has the identity.

* `near`: the inequality for one edge, for an eigenvalue `z` in the disc and close to one.
* `gap`: the real part of every eigenvalue of the sweep is at most `1 - δ / 20`.
* `damping_rate`: the error of the potentials gets smaller by the factor `1 - η * (1 - 15 * η) * δ / 20` for each sweep.
-/

open Matrix Filter Topology
open scoped ComplexOrder MatrixOrder

namespace Lenticulum.DampingRate

open GraphExistence GraphMeans MeanConvergence DampingEdge DampingVector

/-! ### Powers of a linear map -/

/-- If all eigenvalues are smaller than `r` in absolute value, the powers are smaller than those of `r`. -/
theorem powers_rate {E : Type*} [NormedAddCommGroup E] [NormedSpace ℂ E] [FiniteDimensional ℂ E] (f : Module.End ℂ E) {r : ℝ} (hr : 0 < r) (h : ∀ z, f.HasEigenvalue z → ‖z‖ < r)
    (v : E) : Tendsto (fun k => ‖(f ^ k) v‖ / r ^ k) atTop (𝓝 0) := by
  have hr' : (r : ℂ) ≠ 0 := by exact_mod_cast hr.ne'
  have h1 := (powers_iff ((r : ℂ)⁻¹ • f)).2 (fun z hz => by
    obtain ⟨w, hw⟩ := hz.exists_hasEigenvector
    have h2 : f w = ((r : ℂ) * z) • w := by
      have h3 := hw.apply_eq_smul
      rw [LinearMap.smul_apply] at h3
      rw [mul_smul, ← h3, smul_smul, mul_inv_cancel₀ hr', one_smul]
    have h4 := h _ (Module.End.hasEigenvalue_of_hasEigenvector (Module.End.hasEigenvector_iff.2 ⟨Module.End.mem_eigenspace_iff.2 h2, hw.2⟩))
    rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hr] at h4
    nlinarith) v
  have h2 := h1.norm
  rw [norm_zero] at h2
  refine h2.congr fun k => ?_
  rw [smul_pow, LinearMap.smul_apply, norm_smul, norm_pow, norm_inv, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hr, inv_pow, div_eq_inv_mul]

/-! ### One edge -/

/-- A lower bound for the metric `G`, which is between one and two times the identity and larger than the diagonal matrix of the numbers `σ` and its negative. It need not commute with that matrix. -/
theorem lower {n : Type*} [Fintype n] [DecidableEq n] {G : Matrix n n ℂ} {σ : n → ℝ} {ε : ℝ} (he : 0 < ε) (he1 : ε < 1) (hσ : ∀ i, -2 ≤ σ i ∧ σ i ≤ 2) (g2 : ∀ x, rf G x x ≤ 2 * len2 x)
    (g3 : ∀ x, |∑ i, σ i * Complex.normSq (x i)| ≤ rf G x x) (x : n → ℂ) :
    ∑ i, σ i * (2 + σ i) * (2 * ε) / (2 - σ i + 2 * ε * σ i) * Complex.normSq (x i) ≤ rf G x x + ∑ i, σ i * Complex.normSq (x i) := by
  obtain ⟨B, hB⟩ : ∃ B : n → ℝ, B = fun i => 2 - σ i + 2 * ε * σ i := ⟨_, rfl⟩
  have hB' : ∀ i, B i = 2 - σ i + 2 * ε * σ i := fun i => by rw [hB]
  have B0 : ∀ i, 0 < B i := fun i => by
    rw [hB', show 2 - σ i + 2 * ε * σ i = (1 - ε) * (2 - σ i) + ε * (2 + σ i) by ring]
    rcases le_total (σ i) 0 with h | h
    · exact add_pos_of_pos_of_nonneg (mul_pos (by linarith) (by linarith)) (mul_nonneg he.le (by linarith [(hσ i).1]))
    · exact add_pos_of_nonneg_of_pos (mul_nonneg (by linarith) (by linarith [(hσ i).2])) (mul_pos he (by linarith))
  obtain ⟨y, hy⟩ : ∃ y : (n → ℝ) → n → ℂ, y = fun f i => ((f i / B i : ℝ) : ℂ) * x i := ⟨_, rfl⟩
  have yq : ∀ (f k : n → ℝ), ∑ i, k i * Complex.normSq (y f i) = ∑ i, k i * (f i / B i) ^ 2 * Complex.normSq (x i) := fun f k => Finset.sum_congr rfl fun i _ => by
    rw [hy]; simp only [map_mul, Complex.normSq_ofReal]; ring
  have hx : x = ((0 : ℝ) : ℂ) • (0 : n → ℂ) + (ε : ℂ) • y (fun i => 2 + σ i) + ((1 - ε : ℝ) : ℂ) • y (fun i => 2 - σ i) := by
    funext i
    simp only [hy, Pi.add_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply, mul_zero, zero_add]
    rw [← mul_assoc, ← mul_assoc, ← add_mul, ← Complex.ofReal_mul, ← Complex.ofReal_mul, ← Complex.ofReal_add]
    have : ε * ((2 + σ i) / B i) + (1 - ε) * ((2 - σ i) / B i) = 1 := by
      rw [← mul_div_assoc, ← mul_div_assoc, ← add_div, div_eq_one_iff_eq (B0 i).ne', hB']; ring
    rw [this, Complex.ofReal_one, one_mul]
  have hD : ∀ p, rf ((2 : ℂ) • 1 - G) p p = 2 * len2 p - rf G p p := fun p => by
    rw [rf, sub_mulVec, smul_mulVec, one_mulVec, dotProduct_sub, dotProduct_smul, Complex.sub_re, smul_eq_mul, ← len2_eq, rf]
    simp [Complex.mul_re]
  have hconv := form_convex (H := (2 : ℂ) • 1 - G) (fun p => by rw [hD]; linarith [g2 p]) le_rfl he.le (by linarith : 0 ≤ 1 - ε) (by ring) (0 : n → ℂ) (y fun i => 2 + σ i) (y fun i => 2 - σ i)
  rw [← hx, zero_mul, zero_add] at hconv
  simp only [hD] at hconv
  have d2 : 2 * len2 (y fun i => 2 + σ i) - rf G (y fun i => 2 + σ i) (y fun i => 2 + σ i) ≤ ∑ i, (2 - σ i) * ((2 + σ i) / B i) ^ 2 * Complex.normSq (x i) := by
    rw [← yq]; simp only [sub_mul, Finset.sum_sub_distrib, ← Finset.mul_sum]; have := (abs_le.1 (g3 (y fun i => 2 + σ i))).2; rw [len2]; linarith
  have d3 : 2 * len2 (y fun i => 2 - σ i) - rf G (y fun i => 2 - σ i) (y fun i => 2 - σ i) ≤ ∑ i, (2 + σ i) * ((2 - σ i) / B i) ^ 2 * Complex.normSq (x i) := by
    rw [← yq]; simp only [add_mul, Finset.sum_add_distrib, ← Finset.mul_sum]; have := (abs_le.1 (g3 (y fun i => 2 - σ i))).1; rw [len2]; linarith
  have key : ∀ i, ε * ((2 - σ i) * ((2 + σ i) / B i) ^ 2 * Complex.normSq (x i)) + (1 - ε) * ((2 + σ i) * ((2 - σ i) / B i) ^ 2 * Complex.normSq (x i)) =
      2 * Complex.normSq (x i) + σ i * Complex.normSq (x i) - σ i * (2 + σ i) * (2 * ε) / B i * Complex.normSq (x i) := fun i => by
    have b2 := (B0 i).ne'
    have h1 : ε * ((2 - σ i) * ((2 + σ i) / B i) ^ 2) + (1 - ε) * ((2 + σ i) * ((2 - σ i) / B i) ^ 2) = 2 + σ i - σ i * (2 + σ i) * (2 * ε) / B i := by
      have h2 : ε * ((2 - σ i) * ((2 + σ i) / B i) ^ 2) + (1 - ε) * ((2 + σ i) * ((2 - σ i) / B i) ^ 2) = (2 - σ i) * (2 + σ i) * (2 - σ i + 2 * ε * σ i) / B i ^ 2 := by ring
      rw [h2, ← hB', eq_sub_iff_add_eq, sq, ← div_div, mul_div_cancel_right₀ _ b2, ← add_div, div_eq_iff b2, hB']; ring
    linear_combination Complex.normSq (x i) * h1
  have hsum := Finset.sum_congr rfl fun i (_ : i ∈ Finset.univ) => key i
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum] at hsum
  have m2 := mul_le_mul_of_nonneg_left d2 he.le
  have m3 := mul_le_mul_of_nonneg_left d3 (by linarith : 0 ≤ 1 - ε)
  simp only [← hB']
  rw [len2] at hconv
  linarith

/-- **The inequality for one edge**, for an eigenvalue `z` in the disc in which the damping `1 / 15` contracts, and close to one. It is a mean of two inequalities, with the weight `κ` that is the same for all edges: with `κ = 1`
it is the one of the condition, and with `κ = 0` the coupling has its full weight and the bound is proportional to `1 - z.re`. -/
theorem near {n : Type*} [Fintype n] [DecidableEq n] {c κ : ℝ} {z : ℂ} (hc : 0 < c) (hc1 : c ≤ 7 / 20) (r1 : Complex.normSq (z - 1) ≤ 30 * (1 - z.re)) (r2 : 1 - z.re ≤ 1 / 20)
    (hκ : κ = Complex.normSq (z - 1) / (Complex.normSq (z - 1) + 1 / 25)) : EdgeBound n c z (1 - κ * (1 / 2 + c)) (c * (1 / 2 + c) * (κ + (1 - κ) * (20 * (1 - z.re)))) := by
  intro P K m V hP hK p1 p2 k1 hV
  obtain ⟨T, l, x, hm, formK, formP, formG, H⟩ := coordinates hP hK hV
  obtain ⟨g, hg⟩ : ∃ g, g = 1 - z.re := ⟨_, rfl⟩
  obtain ⟨N, hN⟩ : ∃ N, N = Complex.normSq (z - 1) := ⟨_, rfl⟩
  have e0 : N = Complex.normSq z - 2 * z.re + 1 := by rw [hN]; simp only [Complex.normSq_apply, Complex.sub_re, Complex.sub_im, Complex.one_re, Complex.one_im]; ring
  have r3 : g ^ 2 ≤ N := by rw [hN, hg, Complex.normSq_apply, Complex.sub_re, Complex.one_re]; nlinarith [mul_self_nonneg (z - 1).im]
  have N0 : 0 ≤ N := (sq_nonneg g).trans r3
  rw [← hN, ← hg] at r1
  rw [← hg] at r2
  rw [← hN] at hκ
  have N1 : N ≤ 3 / 2 := by linarith
  have hW : 0 < N + 1 / 25 := by linarith
  -- the metric
  have g1 : ∀ y, len2 y ≤ rf (Tᴴ * T) y y := fun y => by rw [formG]; have := p2 (T *ᵥ y); rwa [formP] at this
  have g2 : ∀ y, rf (Tᴴ * T) y y ≤ 2 * len2 y := fun y => by rw [formG]; have := p1 (T *ᵥ y); rwa [formP] at this
  obtain ⟨σ, hσ⟩ : ∃ σ : n → ℝ, σ = fun i => l i / c := ⟨_, rfl⟩
  have hσ1 : ∀ i, l i = c * σ i := fun i => by rw [hσ]; field_simp
  have sql : ∀ y : n → ℂ, ∑ i, l i * Complex.normSq (y i) = c * ∑ i, σ i * Complex.normSq (y i) := fun y => by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by rw [hσ1]; ring
  have g3 : ∀ y, |∑ i, σ i * Complex.normSq (y i)| ≤ rf (Tᴴ * T) y y := fun y => by
    have h1 := k1 (T *ᵥ y)
    rw [formK, sql, abs_mul, abs_of_pos hc, ← formG] at h1
    exact le_of_mul_le_mul_left h1 hc
  have hσ2 : ∀ i, -2 ≤ σ i ∧ σ i ≤ 2 := fun i => by
    have h1 := (g3 (Pi.single i 1)).trans (g2 (Pi.single i 1))
    have h3 : len2 (Pi.single i 1 : n → ℂ) = 1 := by rw [len2, Finset.sum_eq_single i (fun j _ hj => by rw [Pi.single_eq_of_ne hj, map_zero]) (by simp), Pi.single_eq_same, map_one]
    rw [h3, Finset.sum_eq_single i (fun j _ hj => by rw [Pi.single_eq_of_ne hj, map_zero, mul_zero]) (by simp), Pi.single_eq_same, map_one, mul_one, mul_one] at h1
    exact abs_le.1 h1
  have hz : ∀ i, z - l i ≠ 0 := fun i h => by
    have h1 := congrArg Complex.re h
    rw [Complex.sub_re, Complex.ofReal_re, Complex.zero_re, hσ1] at h1
    nlinarith [(hσ2 i).2]
  obtain ⟨e1, e4⟩ := H hz
  refine ⟨?_, e4⟩
  have e2 : rf K m m = ∑ i, l i * Complex.normSq (x i) := by rw [hm, formK]
  have e3 : len2 m = rf (Tᴴ * T) x x := by rw [formG, ← hm]
  -- the two inequalities
  have hv : 0 < (1 + 2 * c) * (1 + N) := by positivity
  obtain ⟨ε, hε⟩ : ∃ ε, ε = 11 / 10 * (N + 1 / 25) / ((1 + 2 * c) * (1 + N)) := ⟨_, rfl⟩
  have he : 0 < ε := by rw [hε]; positivity
  have he1 : ε < 1 := by rw [hε, div_lt_one hv]; nlinarith [mul_nonneg hc.le N0]
  have hlow := lower (G := Tᴴ * T) he he1 hσ2 g2 g3 x
  have key : ∀ i, (N + 1 / 25) * ((l i ^ 2 - l i * (1 - l i ^ 2) * ((z.re - l i) / (Complex.normSq z - 2 * l i * z.re + l i ^ 2)) + l i) * Complex.normSq (x i)) ≤
      c * (1 / 2 + c) * N * (σ i * (2 + σ i) * (2 * ε) / (2 - σ i + 2 * ε * σ i) * Complex.normSq (x i)) + c * (1 / 2 + c) * (4 / 5 * g) * Complex.normSq (x i) := fun i => by
    have h1 := RateNumbers.number (hσ2 i).1 (hσ2 i).2 hc.le hc1 r2 r3 r1
    have hD := RateNumbers.dist_pos (hσ2 i).1 (hσ2 i).2 hc.le hc1 r2 r3
    have hq := RateNumbers.den_pos (hσ2 i).1 (hσ2 i).2 hc.le N0 N1
    have h2 : Complex.normSq z - 2 * l i * z.re + l i ^ 2 = (1 - c * σ i) ^ 2 - 2 * g * (1 - c * σ i) + N := by rw [e0, hg, hσ1]; ring
    have h3 : l i ^ 2 - l i * (1 - l i ^ 2) * ((z.re - l i) / (Complex.normSq z - 2 * l i * z.re + l i ^ 2)) + l i =
        c * (σ i * (1 + c * σ i) * (N - g * (1 - c * σ i)) / ((1 - c * σ i) ^ 2 - 2 * g * (1 - c * σ i) + N)) := by
      have h4 : N = ((1 - c * σ i) ^ 2 - 2 * g * (1 - c * σ i) + N) - (1 - c * σ i) ^ 2 + 2 * g * (1 - c * σ i) := by ring
      rw [h2, hσ1, show z.re = 1 - g by rw [hg]; ring]
      generalize (1 - c * σ i) ^ 2 - 2 * g * (1 - c * σ i) + N = D at *
      rw [h4]; field_simp; ring
    have h5 : σ i * (2 + σ i) * (2 * ε) / (2 - σ i + 2 * ε * σ i) = σ i * (2 + σ i) * (11 / 5 * (N + 1 / 25)) / ((2 - σ i) * (1 + N) * (1 + 2 * c) + 11 / 5 * σ i * (N + 1 / 25)) := by
      have h6 : 2 * ε = 11 / 5 * (N + 1 / 25) / ((1 + 2 * c) * (1 + N)) := by rw [hε]; ring
      have h7 : 2 - σ i + 2 * ε * σ i = ((2 - σ i) * (1 + N) * (1 + 2 * c) + 11 / 5 * σ i * (N + 1 / 25)) / ((1 + 2 * c) * (1 + N)) := by rw [h6, eq_div_iff hv.ne', add_mul, div_mul_eq_mul_div, div_mul_cancel₀ _ hv.ne']; ring
      rw [h7, h6, ← mul_div_assoc, div_div_div_cancel_right₀ hv.ne']
    rw [h3, h5]
    have h8 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h1 hc.le) (Complex.normSq_nonneg (x i))
    linarith
  have hsum := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => key i
  simp only [Finset.sum_add_distrib, ← Finset.mul_sum, add_mul _ (l _)] at hsum
  have f1 := mul_le_mul_of_nonneg_left hlow (by positivity : 0 ≤ c * (1 / 2 + c) * N)
  have g0 : 0 ≤ g := by linarith
  have f2 := mul_le_mul_of_nonneg_left (g1 x) (by positivity : 0 ≤ c * (1 / 2 + c) * (4 / 5 * g))
  have e5 := sql x
  rw [len2] at f2
  rw [e1, e2, e3, ← hg]
  have hκ1 : κ * (N + 1 / 25) = N := by rw [hκ, div_mul_cancel₀ _ hW.ne']
  refine le_of_mul_le_mul_left ?_ hW
  generalize ∑ i, (l i ^ 2 - l i * (1 - l i ^ 2) * ((z.re - l i) / (Complex.normSq z - 2 * l i * z.re + l i ^ 2))) * Complex.normSq (x i) = F at *
  generalize ∑ i, σ i * (2 + σ i) * (2 * ε) / (2 - σ i + 2 * ε * σ i) * Complex.normSq (x i) = A at *
  generalize ∑ i, σ i * Complex.normSq (x i) = B at *
  generalize ∑ i, l i * Complex.normSq (x i) = L at *
  generalize rf (Tᴴ * T) x x = G at *
  have u1 : (N + 1 / 25) * (F + (1 - κ * (1 / 2 + c)) * L) = (N + 1 / 25) * (F + L) - (1 / 2 + c) * N * L := by linear_combination -(1 / 2 + c) * L * hκ1
  have u2 : (N + 1 / 25) * (c * (1 / 2 + c) * (κ + (1 - κ) * (20 * g)) * G) = c * (1 / 2 + c) * N * G + c * (1 / 2 + c) * (4 / 5 * g) * G := by
    linear_combination c * (1 / 2 + c) * (1 - 20 * g) * G * hκ1
  rw [u1, u2, e5]
  rw [e5] at hsum
  linarith

/-! ### The graph -/

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I} {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {c : ι → ℝ}

omit [DecidableEq ι] in
/-- The smallest eigenvalue of the joint precision is at most one. -/
theorem margin_le (hst : ∀ i, s i ≠ t i) {δ : ℝ} (hδ : (δ : ℂ) • 1 ≤ whole s t (ones m) R) (v : I) [Nonempty (m v)] : δ ≤ 1 := by
  obtain ⟨a⟩ := ‹Nonempty (m v)›
  obtain ⟨μ, hμ⟩ : ∃ μ : ∀ v, m v → ℂ, μ = Pi.single v (Pi.single a 1) := ⟨_, rfl⟩
  have e1 : ∀ u, len2 (μ u) = if u = v then 1 else 0 := fun u => by
    by_cases hu : u = v
    · subst hu
      rw [hμ, Pi.single_eq_same, ite_eq_left rfl, len2, Finset.sum_eq_single a (fun j _ hj => by rw [Pi.single_eq_of_ne hj, map_zero]) (by simp), Pi.single_eq_same, map_one]
    · rw [hμ, Pi.single_eq_of_ne hu, ite_eq_right hu]; simp [len2]
  have h1 := form_ge hδ fun z => μ z.1 z.2
  have e2 : len2 (fun z : Σ v, m v => μ z.1 z.2) = 1 := by
    have : len2 (fun z : Σ v, m v => μ z.1 z.2) = ∑ u, len2 (μ u) := by simp only [len2]; exact Fintype.sum_sigma _
    rw [this]; simp only [e1, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  have e3 : ∀ u, rf (ones m u) (μ u) (μ u) = len2 (μ u) := fun u => by rw [rf, one_mulVec, len2_eq]
  rw [e2, whole_form, Finset.sum_eq_zero (s := Finset.univ) (f := fun i => 2 * (star (μ (s i)) ⬝ᵥ (R i *ᵥ μ (t i))).re) fun i _ => ?_] at h1
  · simp only [e3, e1, Finset.sum_ite_eq', Finset.mem_univ, ite_true] at h1; linarith
  · by_cases h2 : s i = v
    · have h3 : μ (t i) = 0 := by rw [hμ, Pi.single_eq_of_ne fun h4 => hst i (h2.trans h4.symm)]
      rw [h3, mulVec_zero, dotProduct_zero, Complex.zero_re, mul_zero]
    · have h3 : μ (s i) = 0 := by rw [hμ, Pi.single_eq_of_ne h2]
      rw [h3, star_zero, zero_dotProduct, Complex.zero_re, mul_zero]

omit [DecidableEq ι] in
/-- **The gap.** The real part of every eigenvalue of the sweep is at most `1 - δ / 20`, where `δ` bounds the joint precision from below. The eigenvalue has to be in the disc in which the damping `1 / 15` contracts, and by
`eigen_zero` and `eigen_three` it is. -/
theorem gap (hst : ∀ i, s i ≠ t i) (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 7 / 20) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (h1 : ∀ i, around s t (fun j => c j ^ 2) (s i) - c i ^ 2 ≤ 1 / 4)
    (h2 : ∀ i, around s t (fun j => c j ^ 2) (t i) - c i ^ 2 ≤ 1 / 4)
    (hM : (mixed s t R c).PosDef) {δ : ℝ} (hδ : (δ : ℂ) • 1 ≤ whole s t (ones m) R) {x : Messages m s t} (hx : next (ones m) R x = x) (h0 : 0 ≤ x) (hp : ∀ v, (ones m v - load x v).PosDef) (hb : Bounds s t c x) {z : ℂ}
    (r1 : Complex.normSq (z - 1) ≤ 30 * (1 - z.re)) {V : Potentials m s t} (hV : homog (ones m) R x V = z • V) (hV0 : V ≠ 0) : δ / 20 ≤ 1 - z.re := by
  by_contra hcon
  rw [not_le] at hcon
  have g0 : 0 ≤ 1 - z.re := by linarith [Complex.normSq_nonneg (z - 1)]
  have hne : ∃ v, Nonempty (m v) := by
    by_contra h
    rw [not_exists] at h
    exact hV0 (Prod.ext (funext fun i => funext fun a => (h _ ⟨a⟩).elim) (funext fun i => funext fun a => (h _ ⟨a⟩).elim))
  obtain ⟨v, hv⟩ := hne
  have hδ1 := margin_le hst hδ v
  obtain ⟨κ, hκ⟩ : ∃ κ, κ = Complex.normSq (z - 1) / (Complex.normSq (z - 1) + 1 / 25) := ⟨_, rfl⟩
  have hκ1 : 0 ≤ κ ∧ κ < 1 := by
    have h := Complex.normSq_nonneg (z - 1)
    rw [hκ]
    exact ⟨by positivity, by rw [div_lt_one (by linarith)]; linarith⟩
  obtain ⟨μ, k1, k2⟩ := from_edges hc0 hR h1 h2 hx h0 hp hb (fun i => near (hc0 i) (hc i) r1 (by linarith) hκ) hV
  have hμ : 0 < ∑ v, len2 (μ v) := by
    refine lt_of_le_of_ne (Finset.sum_nonneg fun _ _ => len2_nonneg _) fun h => hV0 (k2 (funext fun u => len2_zero ?_))
    exact ((Finset.sum_eq_zero_iff_of_nonneg fun _ _ => len2_nonneg _).1 h.symm u (Finset.mem_univ u)).le
  have h3 := form_ge hδ fun z => μ z.1 z.2
  have e1 : len2 (fun z : Σ v, m v => μ z.1 z.2) = ∑ u, len2 (μ u) := by simp only [len2]; exact Fintype.sum_sigma _
  have e3 : ∀ u, rf (ones m u) (μ u) (μ u) = len2 (μ u) := fun u => by rw [rf, one_mulVec, len2_eq]
  rw [e1, whole_form] at h3
  simp only [e3] at h3
  have hM1 : 0 ≤ rf (mixed s t R c) (fun z => μ z.1 z.2) (fun z => μ z.1 z.2) := hM.posSemidef.re_dotProduct_nonneg _
  rw [mixed_form] at hM1
  have f1 : ∑ i, 2 * ((1 - κ * (1 / 2 + c i)) * (star (μ (s i)) ⬝ᵥ (R i *ᵥ μ (t i))).re) =
      (1 - κ) * ∑ i, 2 * (star (μ (s i)) ⬝ᵥ (R i *ᵥ μ (t i))).re + κ * ∑ i, 2 * ((1 / 2 - c i) * (star (μ (s i)) ⬝ᵥ (R i *ᵥ μ (t i))).re) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
  have f2 : ∑ i, c i * (1 / 2 + c i) * (κ + (1 - κ) * (20 * (1 - z.re))) * (len2 (μ (s i)) + len2 (μ (t i))) =
      (κ + (1 - κ) * (20 * (1 - z.re))) * ∑ i, c i * (1 / 2 + c i) * (len2 (μ (s i)) + len2 (μ (t i))) := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [f1, f2] at k1
  have k3 : ∑ v, len2 (μ v) + ∑ i, 2 * (star (μ (s i)) ⬝ᵥ (R i *ᵥ μ (t i))).re ≤ 20 * (1 - z.re) * ∑ i, c i * (1 / 2 + c i) * (len2 (μ (s i)) + len2 (μ (t i))) := by
    have h := mul_nonneg hκ1.1 hM1
    refine le_of_mul_le_mul_left ?_ (by linarith [hκ1.2] : 0 < 1 - κ)
    linarith
  rw [← around_sum (fun i => c i * (1 / 2 + c i)) fun v => len2 (μ v)] at k3
  have h4 : ∑ v, around s t (fun i => c i * (1 / 2 + c i)) v * len2 (μ v) ≤ ∑ v, len2 (μ v) := Finset.sum_le_sum fun u _ => by
    rcases isEmpty_or_nonempty (m u) with hu | hu
    · have : len2 (μ u) = 0 := by rw [len2]; exact Finset.sum_eq_zero fun a _ => (hu.false a).elim
      rw [this, mul_zero]
    · exact mul_le_of_le_one_left (len2_nonneg _) (mixed_diag hst hM u).le
  have h5 := mul_le_mul_of_nonneg_left h4 (by positivity : 0 ≤ 20 * (1 - z.re))
  have h6 : 20 * (1 - z.re) * ∑ v, len2 (μ v) < δ * ∑ v, len2 (μ v) := mul_lt_mul_of_pos_right (by linarith) hμ
  simp only [← Finset.mul_sum] at h3 k3
  linarith

/-- **How fast the damped sweeps converge.** The condition is the one of `damping_vector`, and the joint precision is at least `δ` times the identity, with `δ` positive. With a damping `η` below `1 / 15` the error of the potentials
gets smaller for each sweep by the factor
`1 - η * (1 - 15 * η) * δ / 20`: the error divided by the powers of this number tends to zero, from every start. -/
theorem damping_rate (hst : ∀ i, s i ≠ t i) (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 7 / 20) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (h1 : ∀ i, around s t (fun j => c j ^ 2) (s i) - c i ^ 2 ≤ 1 / 4)
    (h2 : ∀ i, around s t (fun j => c j ^ 2) (t i) - c i ^ 2 ≤ 1 / 4) (hM : (mixed s t R c).PosDef) {δ : ℝ} (hδ0 : 0 < δ) (hδ : (δ : ℂ) • 1 ≤ whole s t (ones m) R) :
    ∃ x, Tendsto (fun k => (next (ones m) R)^[k] 0) atTop (𝓝 x) ∧ next (ones m) R x = x ∧ ∀ h, ∃ ν, nextPot (ones m) R h x ν = ν ∧
      ∀ η : ℝ, 0 < η → η < 1 / 15 → ∀ κ, Tendsto (fun k => ‖(damp η (nextPot (ones m) R h x))^[k] κ - ν‖ / (1 - η * (1 - 15 * η) * δ / 20) ^ k) atTop (𝓝 0) := by
  obtain ⟨x, a1, a2, a3, a4, hb⟩ := precisions hc0 hc hR h1 h2
  refine ⟨x, a1, a2, fun h => ?_⟩
  obtain ⟨ν, hν, -⟩ := FisherLoopy.potential_exists a2 a3 a4 (VectorLoop.det_unit (whole_pos hc0 hR hM)) h
  refine ⟨ν, hν, fun η η0 η1 κ => ?_⟩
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
  have hβ0 : 0 < η * (1 - 15 * η) := mul_pos η0 (by linarith)
  have hβ1 : η * (1 - 15 * η) ≤ 1 := by nlinarith
  have hr : 0 < 1 - η * (1 - 15 * η) * δ / 20 := by nlinarith [mul_le_mul hβ1 hδ1 hδ0.le zero_le_one]
  simp only [damp_iterate (nextPot_eq hν), add_sub_cancel_left]
  refine powers_rate _ hr (fun w hw => ?_) _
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
  have h8 := gap hst hc0 hc hR h1 h2 hM hδ a2 a3 a4 hb h7.le h5 hV.2
  have h9 : ‖w‖ ^ 2 < 1 - 2 * (η * (1 - 15 * η) * δ / 20) := by
    have e : Complex.normSq w = 1 - 2 * η * (1 - z.re) + η ^ 2 * Complex.normSq (z - 1) := by rw [hz, Complex.normSq_apply, Complex.normSq_apply]; simp; ring
    rw [← Complex.normSq_eq_norm_sq, e]
    have h10 : η ^ 2 * Complex.normSq (z - 1) < η ^ 2 * (30 * (1 - z.re)) := mul_lt_mul_of_pos_left h7 (by positivity)
    have h11 := mul_le_mul_of_nonneg_left h8 hβ0.le
    nlinarith
  refine lt_of_pow_lt_pow_left₀ 2 hr.le ?_
  nlinarith [sq_nonneg (η * (1 - 15 * η) * δ / 20)]

end Lenticulum.DampingRate
