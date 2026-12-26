import Lenticulum.DampingVector

/-!
# How fast the damped sweeps converge

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `DampingVector.lean`. The condition is the same. `δ` is a number between zero and the smallest eigenvalue of the joint precision, scaled so that
each variable has the identity.

* `near`: the inequality for one edge, for an eigenvalue `z` in the disc and close to one.
* `gap`: the real part of every eigenvalue of the sweep is at most `1 - δ / 1350`.
* `damping_rate`: the error of the potentials gets smaller by the factor `1 - η * (1 - 15 * η) * δ / 1350` for each sweep.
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

/-- The inequality in one direction. `g` is `1 - Re z`, and `N` is the square of the distance of `z` from one. -/
theorem number {c g N l : ℝ} (hc : 0 < c) (hc1 : c ≤ 7 / 20) (hl : |l| ≤ 2 * c) (hg : 0 ≤ g) (hg1 : g ≤ 1 / 1350) (hN : g ^ 2 ≤ N) (hN1 : N ≤ 30 * g) :
    l ^ 2 - l * (1 - l ^ 2) * ((1 - g - l) / (N - 2 * g + 1 - 2 * l * (1 - g) + l ^ 2)) + l ≤ 1350 * g * (c * (1 / 2 + c)) := by
  obtain ⟨l1, l2⟩ := abs_le.1 hl
  obtain ⟨D, hD⟩ : ∃ D, D = N - 2 * g + 1 - 2 * l * (1 - g) + l ^ 2 := ⟨_, rfl⟩
  have hD1 : 4 / 45 ≤ D := by
    have h1 : 0 ≤ 1 - l - 3 / 10 := by linarith
    have h2 : (4 : ℝ) / 45 ≤ (1 - l - g) ^ 2 := by nlinarith
    have h3 : D = N - g ^ 2 + (1 - l - g) ^ 2 := by rw [hD]; ring
    linarith
  have hD0 : 0 < D := by linarith
  rw [← hD]
  have e : l ^ 2 - l * (1 - l ^ 2) * ((1 - g - l) / D) + l = l * (1 + l) * (N - g * (1 - l)) / D := by
    have : N = D + 2 * g - 1 + 2 * l * (1 - g) - l ^ 2 := by rw [hD]; ring
    rw [this]; field_simp; ring
  have hc2 : 0 < c * (1 + 2 * c) := by positivity
  have h4 : l * (1 + l) * (N - g * (1 - l)) ≤ 2 * (c * (1 + 2 * c)) * (30 * g) := by
    rcases le_total 0 l with h | h
    · have h5 : l * (1 + l) ≤ 2 * (c * (1 + 2 * c)) := by nlinarith
      have h6 : N - g * (1 - l) ≤ 30 * g := by nlinarith [mul_nonneg hg (by linarith : 0 ≤ 1 - l)]
      exact (mul_le_mul_of_nonneg_left h6 (by positivity)).trans (mul_le_mul_of_nonneg_right h5 (by positivity))
    · have h5 : 0 ≤ -l * (1 + l) := mul_nonneg (by linarith) (by linarith)
      have h6 : 0 ≤ N := (sq_nonneg g).trans hN
      have h7 : -l * (1 - l ^ 2) ≤ 2 * c := by nlinarith [mul_nonneg (neg_nonneg.2 h) (sq_nonneg l)]
      have h8 : 2 * c * g ≤ 2 * (c * (1 + 2 * c)) * (30 * g) := by nlinarith [mul_nonneg hc.le hg, mul_nonneg (mul_nonneg hc.le hc.le) hg]
      have h9 := mul_le_mul_of_nonneg_right h7 hg
      nlinarith [mul_nonneg h5 h6]
  rw [e, div_le_iff₀ hD0]
  have h5 : 1350 * g * (c * (1 / 2 + c)) * (4 / 45) ≤ 1350 * g * (c * (1 / 2 + c)) * D := mul_le_mul_of_nonneg_left hD1 (by positivity)
  linarith

/-- **The inequality for one edge**, for an eigenvalue `z` in the disc in which the damping `1 / 15` contracts, and close to one. Here the coupling has its full weight, and the bound is proportional to `1 - z.re`. -/
theorem near {n : Type*} [Fintype n] [DecidableEq n] {c : ℝ} {z : ℂ} (hc : 0 < c) (hc1 : c ≤ 7 / 20) (r1 : Complex.normSq (z - 1) ≤ 30 * (1 - z.re))
    (r2 : 1 - z.re ≤ 1 / 1350) : EdgeBound n c z 1 (1350 * (1 - z.re) * (c * (1 / 2 + c))) := by
  intro P K m V hP hK p1 p2 k1 hV
  obtain ⟨T, l, x, hm, formK, formP, formG, H⟩ := coordinates hP hK hV
  have g0 : 0 ≤ 1 - z.re := by linarith [Complex.normSq_nonneg (z - 1)]
  have e0 : Complex.normSq (z - 1) = Complex.normSq z - 2 * z.re + 1 := by simp only [Complex.normSq_apply, Complex.sub_re, Complex.sub_im, Complex.one_re, Complex.one_im]; ring
  have r3 : (1 - z.re) ^ 2 ≤ Complex.normSq (z - 1) := by rw [Complex.normSq_apply, Complex.sub_re, Complex.one_re]; nlinarith [mul_self_nonneg (z - 1).im]
  have hl : ∀ i, |l i| ≤ 2 * c := fun i => by
    have h1 := k1 (T *ᵥ Pi.single i 1)
    have h2 := p1 (T *ᵥ Pi.single i 1)
    have h3 : len2 (Pi.single i 1 : n → ℂ) = 1 := by rw [len2, Finset.sum_eq_single i (fun j _ hj => by rw [Pi.single_eq_of_ne hj, map_zero]) (by simp), Pi.single_eq_same, map_one]
    rw [formK, Finset.sum_eq_single i (fun j _ hj => by rw [Pi.single_eq_of_ne hj, map_zero, mul_zero]) (by simp), Pi.single_eq_same, map_one, mul_one] at h1
    rw [formP, h3] at h2
    nlinarith
  have hz : ∀ i, z - l i ≠ 0 := fun i h => by
    have h1 := congrArg Complex.re h
    rw [Complex.sub_re, Complex.ofReal_re, Complex.zero_re] at h1
    linarith [(abs_le.1 (hl i)).2]
  obtain ⟨e1, e4⟩ := H hz
  refine ⟨?_, e4⟩
  have e2 : rf K m m = ∑ i, l i * Complex.normSq (x i) := by rw [hm, formK]
  have e3 : len2 x ≤ len2 m := by have := p2 m; rwa [hm, formP, ← hm] at this
  have hq : 0 ≤ 1350 * (1 - z.re) * (c * (1 / 2 + c)) := by positivity
  rw [e1, e2, one_mul, ← Finset.sum_add_distrib]
  refine le_trans ?_ (mul_le_mul_of_nonneg_left e3 hq)
  rw [len2, Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [← add_mul]
  refine mul_le_mul_of_nonneg_right ?_ (Complex.normSq_nonneg _)
  have h1 := number hc hc1 (hl i) g0 r2 r3 r1
  have e5 : Complex.normSq (z - 1) - 2 * (1 - z.re) + 1 - 2 * l i * (1 - (1 - z.re)) + l i ^ 2 = Complex.normSq z - 2 * l i * z.re + l i ^ 2 := by rw [e0]; ring
  rw [e5, show 1 - (1 - z.re) - l i = z.re - l i by ring] at h1
  exact h1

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
/-- **The gap.** The real part of every eigenvalue of the sweep is at most `1 - δ / 1350`, where `δ` bounds the joint precision from below. The eigenvalue has to be in the disc in which the damping `1 / 15` contracts, and by
`eigen_zero` and `eigen_three` it is. -/
theorem gap (hst : ∀ i, s i ≠ t i) (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 7 / 20) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (h1 : ∀ i, around s t (fun j => c j ^ 2) (s i) - c i ^ 2 ≤ 1 / 4)
    (h2 : ∀ i, around s t (fun j => c j ^ 2) (t i) - c i ^ 2 ≤ 1 / 4)
    (hM : (mixed s t R c).PosDef) {δ : ℝ} (hδ : (δ : ℂ) • 1 ≤ whole s t (ones m) R) {x : Messages m s t} (hx : next (ones m) R x = x) (h0 : 0 ≤ x) (hp : ∀ v, (ones m v - load x v).PosDef) (hb : Bounds s t c x) {z : ℂ}
    (r1 : Complex.normSq (z - 1) ≤ 30 * (1 - z.re)) {V : Potentials m s t} (hV : homog (ones m) R x V = z • V) (hV0 : V ≠ 0) : δ / 1350 ≤ 1 - z.re := by
  by_contra hcon
  rw [not_le] at hcon
  have g0 : 0 ≤ 1 - z.re := by linarith [Complex.normSq_nonneg (z - 1)]
  have hne : ∃ v, Nonempty (m v) := by
    by_contra h
    rw [not_exists] at h
    exact hV0 (Prod.ext (funext fun i => funext fun a => (h _ ⟨a⟩).elim) (funext fun i => funext fun a => (h _ ⟨a⟩).elim))
  obtain ⟨v, hv⟩ := hne
  have hδ1 := margin_le hst hδ v
  obtain ⟨μ, k1, k2⟩ := from_edges hc0 hR h1 h2 hx h0 hp hb (fun i => near (hc0 i) (hc i) r1 (by linarith)) hV
  have hμ : 0 < ∑ v, len2 (μ v) := by
    refine lt_of_le_of_ne (Finset.sum_nonneg fun _ _ => len2_nonneg _) fun h => hV0 (k2 (funext fun u => len2_zero ?_))
    exact ((Finset.sum_eq_zero_iff_of_nonneg fun _ _ => len2_nonneg _).1 h.symm u (Finset.mem_univ u)).le
  have h3 := form_ge hδ fun z => μ z.1 z.2
  have e1 : len2 (fun z : Σ v, m v => μ z.1 z.2) = ∑ u, len2 (μ u) := by simp only [len2]; exact Fintype.sum_sigma _
  have e3 : ∀ u, rf (ones m u) (μ u) (μ u) = len2 (μ u) := fun u => by rw [rf, one_mulVec, len2_eq]
  rw [e1, whole_form] at h3
  simp only [e3] at h3
  simp only [one_mul, mul_assoc (1350 * (1 - z.re)), ← Finset.mul_sum] at k1
  rw [← around_sum (fun i => c i * (1 / 2 + c i)) fun v => len2 (μ v)] at k1
  have h4 : ∑ v, around s t (fun i => c i * (1 / 2 + c i)) v * len2 (μ v) ≤ ∑ v, len2 (μ v) := Finset.sum_le_sum fun u _ => by
    rcases isEmpty_or_nonempty (m u) with hu | hu
    · have : len2 (μ u) = 0 := by rw [len2]; exact Finset.sum_eq_zero fun a _ => (hu.false a).elim
      rw [this, mul_zero]
    · exact mul_le_of_le_one_left (len2_nonneg _) (mixed_diag hst hM u).le
  have h5 := mul_le_mul_of_nonneg_left h4 (by positivity : 0 ≤ 1350 * (1 - z.re))
  have h6 : 1350 * (1 - z.re) * ∑ v, len2 (μ v) < δ * ∑ v, len2 (μ v) := mul_lt_mul_of_pos_right (by linarith) hμ
  simp only [← Finset.mul_sum] at h3
  linarith

/-- **How fast the damped sweeps converge.** The condition is the one of `damping_vector`, and the joint precision is at least `δ` times the identity, with `δ` positive. With a damping `η` below `1 / 15` the error of the potentials
gets smaller for each sweep by the factor
`1 - η * (1 - 15 * η) * δ / 1350`: the error divided by the powers of this number tends to zero, from every start. -/
theorem damping_rate (hst : ∀ i, s i ≠ t i) (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 7 / 20) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (h1 : ∀ i, around s t (fun j => c j ^ 2) (s i) - c i ^ 2 ≤ 1 / 4)
    (h2 : ∀ i, around s t (fun j => c j ^ 2) (t i) - c i ^ 2 ≤ 1 / 4) (hM : (mixed s t R c).PosDef) {δ : ℝ} (hδ0 : 0 < δ) (hδ : (δ : ℂ) • 1 ≤ whole s t (ones m) R) :
    ∃ x, Tendsto (fun k => (next (ones m) R)^[k] 0) atTop (𝓝 x) ∧ next (ones m) R x = x ∧ ∀ h, ∃ ν, nextPot (ones m) R h x ν = ν ∧
      ∀ η : ℝ, 0 < η → η < 1 / 15 → ∀ κ, Tendsto (fun k => ‖(damp η (nextPot (ones m) R h x))^[k] κ - ν‖ / (1 - η * (1 - 15 * η) * δ / 1350) ^ k) atTop (𝓝 0) := by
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
  have hr : 0 < 1 - η * (1 - 15 * η) * δ / 1350 := by nlinarith [mul_le_mul hβ1 hδ1 hδ0.le zero_le_one]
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
  have h9 : ‖w‖ ^ 2 < 1 - 2 * (η * (1 - 15 * η) * δ / 1350) := by
    have e : Complex.normSq w = 1 - 2 * η * (1 - z.re) + η ^ 2 * Complex.normSq (z - 1) := by rw [hz, Complex.normSq_apply, Complex.normSq_apply]; simp; ring
    rw [← Complex.normSq_eq_norm_sq, e]
    have h10 : η ^ 2 * Complex.normSq (z - 1) < η ^ 2 * (30 * (1 - z.re)) := mul_lt_mul_of_pos_left h7 (by positivity)
    have h11 := mul_le_mul_of_nonneg_left h8 hβ0.le
    nlinarith
  refine lt_of_pow_lt_pow_left₀ 2 hr.le ?_
  nlinarith [sq_nonneg (η * (1 - 15 * η) * δ / 1350)]

end Lenticulum.DampingRate
