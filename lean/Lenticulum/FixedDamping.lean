import Lenticulum.SingleRate

/-!
# A damping of fixed size for updates of one message at a time

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `SingleRate.lean`. There the damping gets small at the edge of the condition, because it uses a margin of the sweep. Here the damping is `1 /
150` for every model with small couplings
that meets the condition of `DampingVector.lean`, at its edge too.

* `edge_fixed`, `edge_ends`: the inequality for one edge.
* `Energy`: a form `g` for which `g V (V - A V)` is an energy of the sweep `A`. `Energy.round`: every round of single updates makes the energy smaller, in any order, and this needs no margin.
* `form`: the form for a graph. Its energy is `⟪μ, J μ⟫ + 3 / 5 * ‖V - A V‖ ^ 2`, where `J` is the joint precision and `μ` are the means that belong to the potentials `V`. `Settled.answer_step` and `Settled.load_answer` are the
identity behind this.
* `fixed_damping`: the theorem.
-/

open Matrix Filter Topology
open scoped ComplexOrder MatrixOrder

namespace Lenticulum.FixedDamping

open DampingEdge GraphExistence GraphMeans MeanConvergence DampingVector DampingTogether SingleUpdates SweepRate SingleRate

/-! ### One edge -/

/-- The inequality for one edge in numbers: `z`, `y`, `u` and `Y` are the sizes of its vectors. -/
theorem sizes {c z y u Y : ℝ} (hc : 0 < c) (h : c ≤ 1 / 8) (hy : y ^ 2 ≤ 2 * c * Y) (hz : 0 ≤ z) (hu : 0 ≤ u) :
    7 / 100 / c * z ^ 2 ≤ 3 / 5 / c * z ^ 2 - 3 / 5 / c * (z * y) - 6 / 7 * z ^ 2 - (c / (7 / 10 - c) + 3 / 5 * c ^ 2 / (7 / 10) ^ 2) * (u * z) + 8 / 5 * c ^ 2 * (2 - 10 / 7) * u ^ 2 + (4 / 5 - 8 / 5 * c) * Y := by
  have hY : 0 ≤ Y := by by_contra h1; nlinarith [sq_nonneg y, mul_pos hc (neg_pos.2 (not_le.1 h1))]
  have h1 : 3 / 5 / c * (z * y) ≤ 3 / 10 / c * z ^ 2 + 3 / 5 * Y := by
    have e : 3 / 10 / c * z ^ 2 + 3 / 5 * Y - 3 / 5 / c * (z * y) = 3 / 10 / c * ((z - y) ^ 2 + (2 * c * Y - y ^ 2)) := by field_simp; ring
    have : 0 ≤ 3 / 10 / c * ((z - y) ^ 2 + (2 * c * Y - y ^ 2)) := mul_nonneg (by positivity) (add_nonneg (sq_nonneg _) (by linarith))
    linarith
  have h2 : 3 / 5 * Y ≤ (4 / 5 - 8 / 5 * c) * Y := mul_le_mul_of_nonneg_right (by linarith) hY
  have h3 : c / (7 / 10 - c) + 3 / 5 * c ^ 2 / (7 / 10) ^ 2 ≤ 1893 / 1000 * c := by
    have a1 : c / (7 / 10 - c) ≤ 40 / 23 * c := by rw [div_le_iff₀ (by linarith)]; nlinarith
    have a2 : 3 / 5 * c ^ 2 / (7 / 10) ^ 2 ≤ 60 / 49 * (1 / 8 * c) := by
      have : c ^ 2 ≤ 1 / 8 * c := by rw [sq]; exact mul_le_mul_of_nonneg_right h hc.le
      have e : 3 / 5 * c ^ 2 / (7 / 10) ^ 2 = 60 / 49 * c ^ 2 := by ring
      rw [e]; linarith
    linarith
  have h4 := mul_le_mul_of_nonneg_right h3 (mul_nonneg hu hz)
  have h5 : 0 ≤ (3 / 10 - 7 / 100) / c * z ^ 2 - 6 / 7 * z ^ 2 - 1893 / 1000 * c * (u * z) + 8 / 5 * c ^ 2 * (2 - 10 / 7) * u ^ 2 := by
    have a1 : 6 / 7 ≤ 3 / 28 / c := by rw [le_div_iff₀ hc]; linarith
    have a2 := mul_le_mul_of_nonneg_right a1 (sq_nonneg z)
    have e : (3 / 10 - 7 / 100) / c * z ^ 2 - 3 / 28 / c * z ^ 2 = 86 / 700 / c * z ^ 2 := by field_simp; ring
    have a4 : 1893 / 1000 * c * (u * z) ≤ 86 / 700 / c * z ^ 2 + 8 / 5 * c ^ 2 * (4 / 7) * u ^ 2 := by
      have b1 : 0 ≤ 1 / c * ((z - 771 / 100 * c ^ 2 * u) ^ 2) := by positivity
      have b2 : 1 / c * ((z - 771 / 100 * c ^ 2 * u) ^ 2) = 1 / c * z ^ 2 - 771 / 50 * c * (u * z) + 594441 / 10000 * c ^ 3 * u ^ 2 := by field_simp; ring
      have b3 : c ^ 3 * u ^ 2 ≤ 1 / 8 * (c ^ 2 * u ^ 2) := by have := mul_le_mul_of_nonneg_right h (by positivity : 0 ≤ c ^ 2 * u ^ 2); linarith
      have b4 : 0 ≤ c * (u * z) := by positivity
      have b5 : 86 / 700 / c * z ^ 2 = 86 / 700 * (1 / c * z ^ 2) := by ring
      rw [b5]; have b6 : 0 ≤ c ^ 2 * u ^ 2 := by positivity
      linarith
    linarith
  have e6 : (3 / 10 - 7 / 100) / c * z ^ 2 = 3 / 5 / c * z ^ 2 - 3 / 10 / c * z ^ 2 - 7 / 100 / c * z ^ 2 := by ring
  linarith

section Edge

variable {n k : Type*} [Fintype n] [Fintype k]

theorem re_len (x y : n → ℂ) : |(star x ⬝ᵥ y).re| ≤ len x * len y := by
  have h := norm_inner_le_norm (𝕜 := ℂ) (WithLp.toLp 2 x) (WithLp.toLp 2 y)
  rw [EuclideanSpace.inner_eq_star_dotProduct] at h
  refine (Complex.abs_re_le_norm _).trans (le_of_eq_of_le ?_ h)
  rw [dotProduct_comm]

variable [DecidableEq n]

/-- **The inequality for one edge.** `K` is the coupling, `P` the cavity precisions, `μ` the means and `z` any potentials. -/
theorem edge_fixed {P K : Matrix n n ℂ} {c : ℝ} (hc : 0 < c) (h : c ≤ 1 / 8) (hP : P.PosDef) (h1 : ((7 / 10 : ℝ) : ℂ) • 1 ≤ P) (hKc : ∀ x, len (K *ᵥ x) ≤ c * len x) {μ z w v u : n → ℂ}
    (hw : P *ᵥ w = z + K *ᵥ w) (hv : P *ᵥ v = K *ᵥ μ) (hu : P *ᵥ u = P *ᵥ μ - K *ᵥ v - z) :
    7 / 100 / c * len2 z ≤ (star μ ⬝ᵥ (z + K *ᵥ w)).re + 3 / 5 / c * (len2 z + (star z ⬝ᵥ (K *ᵥ u)).re) + 8 / 5 * (c * (1 / 2 + c) * len2 μ - (1 / 2 - c) * rf K μ μ - (star μ ⬝ᵥ (K *ᵥ v)).re - (star μ ⬝ᵥ z).re) := by
  have inv : ∀ {a b : n → ℂ}, P *ᵥ a = b → len a ≤ len b / (7 / 10) := fun {a b} hab => by
    have := len_inv hP (by norm_num) (form_ge h1) b
    rwa [← hab, mulVec_mulVec, nonsing_inv_mul _ (VectorLoop.det_unit hP), one_mulVec, hab] at this
  have Lμ := len_nonneg μ
  have Lz := len_nonneg z
  -- the sizes of `w`, `v` and `μ - u`
  have w1 : len w ≤ len z / (7 / 10 - c) := by
    have a1 := (inv hw).trans (div_le_div_of_nonneg_right ((len_add _ _).trans (add_le_add le_rfl (hKc w))) (by norm_num))
    rw [le_div_iff₀ (by linarith)]; rw [le_div_iff₀ (by norm_num)] at a1; linarith
  have v1 : len v ≤ c * len μ / (7 / 10) := (inv hv).trans (div_le_div_of_nonneg_right (hKc μ) (by norm_num))
  obtain ⟨u', hu'⟩ : ∃ u', u' = μ - u := ⟨_, rfl⟩
  have eu : u = μ - u' := by rw [hu', sub_sub_cancel]
  have u1 : len u' ≤ (c * (c * len μ / (7 / 10)) + len z) / (7 / 10) := by
    refine (inv (b := K *ᵥ v + z) ?_).trans (div_le_div_of_nonneg_right ((len_add _ _).trans (add_le_add ((hKc v).trans (mul_le_mul_of_nonneg_left v1 hc.le)) le_rfl)) (by norm_num))
    rw [hu', mulVec_sub, hu]; abel
  -- the terms
  have t1 := (abs_le.1 ((re_len μ (K *ᵥ w)).trans (mul_le_mul_of_nonneg_left ((hKc w).trans (mul_le_mul_of_nonneg_left w1 hc.le)) Lμ))).1
  have t2 := (abs_le.1 ((re_len z (K *ᵥ u')).trans (mul_le_mul_of_nonneg_left ((hKc u').trans (mul_le_mul_of_nonneg_left u1 hc.le)) Lz))).2
  have t3 := (abs_le.1 ((re_len μ (K *ᵥ v)).trans (mul_le_mul_of_nonneg_left ((hKc v).trans (mul_le_mul_of_nonneg_left v1 hc.le)) Lμ))).2
  -- `y = c μ - K μ`
  obtain ⟨y, hy⟩ : ∃ y, y = (c : ℂ) • μ - K *ᵥ μ := ⟨_, rfl⟩
  have y1 : (star μ ⬝ᵥ y).re = c * len2 μ - rf K μ μ := by rw [hy, dotProduct_sub, dotProduct_smul, smul_eq_mul, Complex.sub_re, Complex.re_ofReal_mul, len2_eq, rf]
  have y2 : len y ^ 2 ≤ 2 * c * (c * len2 μ - rf K μ μ) := by
    have a1 : len2 y = c ^ 2 * len2 μ - 2 * c * rf K μ μ + len2 (K *ᵥ μ) := by
      have : y = (c : ℂ) • μ + ((-1 : ℝ) : ℂ) • (K *ᵥ μ) := by rw [hy]; push_cast; module
      rw [this, sq_add, sq_smul, sq_smul, star_smul, smul_dotProduct, dotProduct_smul, Complex.star_def, Complex.conj_ofReal, smul_eq_mul, smul_eq_mul, Complex.re_ofReal_mul, Complex.re_ofReal_mul, rf]; ring
    have a2 := pow_le_pow_left₀ (len_nonneg _) (hKc μ) 2
    rw [mul_pow, len_sq, len_sq] at a2
    rw [len_sq, a1]; linarith
  have t4 := (abs_le.1 (re_len z y)).2
  have t5 : (star z ⬝ᵥ y).re = c * (star μ ⬝ᵥ z).re - (star z ⬝ᵥ (K *ᵥ μ)).re := by rw [hy, dotProduct_sub, dotProduct_smul, smul_eq_mul, Complex.sub_re, Complex.re_ofReal_mul, re_star z μ]
  have t6 : (star z ⬝ᵥ (K *ᵥ u)).re = (star z ⬝ᵥ (K *ᵥ μ)).re - (star z ⬝ᵥ (K *ᵥ u')).re := by rw [eu, mulVec_sub, dotProduct_sub, Complex.sub_re]
  have key := sizes hc h y2 Lz Lμ
  rw [len_sq, len_sq] at key
  rw [dotProduct_add, Complex.add_re, t6]
  have c1 := mul_le_mul_of_nonneg_left t4 (by positivity : 0 ≤ 3 / 5 / c)
  have c2 := mul_le_mul_of_nonneg_left t2 (by positivity : 0 ≤ 3 / 5 / c)
  rw [t5] at c1
  have d1 : 3 / 5 / c * (c * (star μ ⬝ᵥ z).re - (star z ⬝ᵥ (K *ᵥ μ)).re) = 3 / 5 * (star μ ⬝ᵥ z).re - 3 / 5 / c * (star z ⬝ᵥ (K *ᵥ μ)).re := by field_simp
  have d2 : 3 / 5 / c * (len z * (c * ((c * (c * len μ / (7 / 10)) + len z) / (7 / 10)))) = 6 / 7 * len2 z + 3 / 5 * c ^ 2 / (7 / 10) ^ 2 * (len μ * len z) := by rw [← len_sq]; field_simp; ring
  have d3 : len μ * (c * (c * len μ / (7 / 10))) = 10 / 7 * c ^ 2 * len2 μ := by rw [← len_sq]; ring
  have d4 : len μ * (c * (len z / (7 / 10 - c))) = c / (7 / 10 - c) * (len μ * len z) := by ring
  rw [d1] at c1; rw [d2] at c2; rw [d3] at t3; rw [d4] at t1
  linarith

end Edge

section Round

variable {E H J : Type*} [AddCommGroup E] [Module ℂ E] [NormedAddCommGroup H] [InnerProductSpace ℂ H] [Fintype J] [DecidableEq J]

/-- What an energy needs so that every round makes it smaller. The energy of `v` is `g v (v - f v)`, which is symmetric. The form `g` is at least `a` times the square of the norm, and bounded by `G`. -/
structure Energy (Φ : E →ₗ[ℂ] H) (f : Module.End ℂ E) (g : E → E → ℝ) (a G : ℝ) : Prop where
  addl : ∀ x y z, g (x + y) z = g x z + g y z
  addr : ∀ x y z, g x (y + z) = g x y + g x z
  smull : ∀ (r : ℝ) x z, g ((r : ℂ) • x) z = r * g x z
  smulr : ∀ (r : ℝ) x z, g x ((r : ℂ) • z) = r * g x z
  symm : ∀ x y, g x (y - f y) = g y (x - f x)
  lower : ∀ z, a * ‖Φ z‖ ^ 2 ≤ g z z
  upper : ∀ x z, |g x z| ≤ G * (‖Φ x‖ * ‖Φ z‖)
  gap : ∃ C : ℝ, 0 < C ∧ ∀ x, ‖Φ x‖ ^ 2 ≤ C * g x (x - f x)

variable {Φ : E →ₗ[ℂ] H} {P : J → Module.End ℂ E} {f : Module.End ℂ E} {κ : ℝ} {g : E → E → ℝ} {a G : ℝ}

theorem Energy.nonneg (hg : Energy Φ f g a G) (x : E) : 0 ≤ g x (x - f x) := by
  obtain ⟨C, C0, hC⟩ := hg.gap
  exact nonneg_of_mul_nonneg_right ((sq_nonneg _).trans (hC x)) C0

/-- The energy of a sum. -/
theorem Energy.sum (hg : Energy Φ f g a G) (x y : E) : g (x + y) ((x + y) - f (x + y)) = g x (x - f x) + 2 * g y (x - f x) + g y (y - f y) := by
  have e : (x + y) - f (x + y) = (x - f x) + (y - f y) := by rw [map_add]; abel
  rw [e, hg.addl, hg.addr, hg.addr, hg.symm x y]; ring

/-- **One round of single updates makes the energy smaller**, in any order. The order decides only the signs in the vector `(2 : ℂ) • u - f d` of `Splits.change`, so the bound of the sweep is needed once. -/
theorem Energy.round (hg : Energy Φ f g a G) (hS : Splits Φ P f κ) {η : ℝ} (h0 : 0 < η) (hη : η ≤ 2) {j : ℕ → J} (hj : Function.Bijective fun i : Fin (Fintype.card J) => j i) {e : ℕ → E}
    (he : ∀ i < Fintype.card J, e (i + 1) = e i + (η : ℂ) • P (j i) (f (e i) - e i)) :
    g (e (Fintype.card J)) (e (Fintype.card J) - f (e (Fintype.card J))) ≤ g (e 0) (e 0 - f (e 0)) - ((2 / η - 1) * a - 16 / 5 * G) * ‖Φ (e (Fintype.card J) - e 0)‖ ^ 2 ∧
      ‖Φ (e 0 - f (e 0))‖ ≤ (16 / 5 + 1 / η) * ‖Φ (e (Fintype.card J) - e 0)‖ := by
  obtain ⟨u, h1, h2, h6⟩ := hS.change hj he
  obtain ⟨v, hv⟩ : ∃ v, v = e (Fintype.card J) := ⟨_, rfl⟩
  rw [← hv] at h1 h2 h6 ⊢
  obtain ⟨d, hd⟩ : ∃ d, d = v - e 0 := ⟨_, rfl⟩
  have ev : v = e 0 + d := by rw [hd]; abel
  rw [← hd] at h1 h2 h6 ⊢
  have h3 : e 0 - f (e 0) = u + ((-(1 / η) : ℝ) : ℂ) • d := by
    have : (η : ℂ) ≠ 0 := by exact_mod_cast h0.ne'
    rw [h1]; push_cast
    rw [smul_add, smul_smul, smul_smul, show -(1 / (η : ℂ)) * η = -1 by field_simp]; module
  have n0 := norm_nonneg (Φ d)
  have G0 : 0 ≤ G * (‖Φ d‖ * ‖Φ d‖) := (abs_nonneg _).trans (hg.upper d d)
  have up : ∀ w (b : ℝ), ‖Φ w‖ ≤ b * ‖Φ d‖ → g d w ≤ b * (G * (‖Φ d‖ * ‖Φ d‖)) := fun w b hb => by
    refine (le_abs_self _).trans ((hg.upper d w).trans ?_)
    rcases n0.eq_or_lt with h | h
    · rw [← h]; simp
    · have : 0 ≤ G := nonneg_of_mul_nonneg_left G0 (by positivity)
      calc G * (‖Φ d‖ * ‖Φ w‖) ≤ G * (‖Φ d‖ * (b * ‖Φ d‖)) := by gcongr
        _ = _ := by ring
  constructor
  · have a5 : g d (d - f d) = g d d + (g d ((2 : ℂ) • u - f d) - 2 * g d u) := by
      have e1 : d - f d = d + (((2 : ℂ) • u - f d) + ((-2 : ℝ) : ℂ) • u) := by push_cast; module
      rw [e1, hg.addr, hg.addr, hg.smulr]; ring
    rw [ev, hg.sum (e 0) d, h3, hg.addr d u, hg.smulr, a5]
    have a1 := up _ _ h6
    have a3 := mul_le_mul_of_nonneg_left (hg.lower d) (by rw [sub_nonneg, le_div_iff₀ h0]; linarith : 0 ≤ 2 / η - 1)
    have a4 : ((2 / η - 1) * a - 16 / 5 * G) * ‖Φ d‖ ^ 2 = (2 / η - 1) * (a * ‖Φ d‖ ^ 2) - 16 / 5 * (G * (‖Φ d‖ * ‖Φ d‖)) := by ring
    have a6 : (2 / η - 1) * g d d = 2 * (1 / η * g d d) - g d d := by ring
    rw [a4]; linarith
  · rw [h3, map_add, map_smul]
    refine (norm_add_le _ _).trans ?_
    rw [norm_smul, Complex.norm_real, Real.norm_eq_abs, abs_neg, abs_of_pos (by positivity)]
    linarith

/-- The same as a factor, the same for all orders. -/
theorem Energy.factor (hg : Energy Φ f g a G) (hS : Splits Φ P f κ) {η : ℝ} (h0 : 0 < η) (hη : η ≤ 2) (h1 : 16 / 5 * G < (2 / η - 1) * a) : ∃ q : ℝ, 0 ≤ q ∧ q < 1 ∧ ∀ (j : ℕ → J), Function.Bijective (fun i : Fin (Fintype.card J) => j i) → ∀ e : ℕ → E,
    (∀ i < Fintype.card J, e (i + 1) = e i + (η : ℂ) • P (j i) (f (e i) - e i)) → g (e (Fintype.card J)) (e (Fintype.card J) - f (e (Fintype.card J))) ≤ q * g (e 0) (e 0 - f (e 0)) := by
  obtain ⟨C, C0, hC⟩ := hg.gap
  obtain ⟨b, hb⟩ : ∃ b, b = (2 / η - 1) * a - 16 / 5 * G := ⟨_, rfl⟩
  have b0 : 0 < b := by rw [hb]; linarith
  obtain ⟨D, hD⟩ : ∃ D, D = 16 / 5 + 1 / η := ⟨_, rfl⟩
  have D0 : 0 < D := by rw [hD]; positivity
  obtain ⟨K, hK⟩ : ∃ K, K = (G ^ 2 + 1) * C * D ^ 2 := ⟨_, rfl⟩
  have K0 : 0 < K := by rw [hK]; positivity
  refine ⟨max 0 (1 - b / K), le_max_left _ _, max_lt one_pos (by linarith [div_pos b0 K0]), fun j hj e he => ?_⟩
  obtain ⟨h2, h3⟩ := hg.round hS h0 hη hj he
  rw [← hb] at h2; rw [← hD] at h3
  have E0 := hg.nonneg (e 0)
  obtain ⟨W, hW⟩ : ∃ W, W = g (e 0) (e 0 - f (e 0)) := ⟨_, rfl⟩
  rw [← hW] at E0 h2 ⊢
  -- the energy is at most a constant times the square of what one full step changes
  have h4 : W ≤ G ^ 2 * C * ‖Φ (e 0 - f (e 0))‖ ^ 2 := by
    have a1 : W ≤ G * (‖Φ (e 0)‖ * ‖Φ (e 0 - f (e 0))‖) := hW ▸ (le_abs_self _).trans (hg.upper _ _)
    have a2 := pow_le_pow_left₀ E0 a1 2
    have a3 := mul_le_mul_of_nonneg_left (hC (e 0)) (by positivity : 0 ≤ G ^ 2 * ‖Φ (e 0 - f (e 0))‖ ^ 2)
    rw [← hW] at a3
    rcases E0.eq_or_lt with h | h
    · rw [← h]; positivity
    · refine le_of_mul_le_mul_right ?_ h
      linarith
  have h5 := pow_le_pow_left₀ (norm_nonneg _) h3 2
  have h6 : W ≤ K * ‖Φ (e (Fintype.card J) - e 0)‖ ^ 2 := by
    refine h4.trans ((mul_le_mul_of_nonneg_left h5 (by positivity)).trans ?_)
    rw [hK, mul_pow, mul_assoc _ (D ^ 2), ← mul_assoc]
    rw [← mul_assoc ((G ^ 2 + 1) * C) (D ^ 2)] at *
    have : 0 ≤ C * D ^ 2 * ‖Φ (e (Fintype.card J) - e 0)‖ ^ 2 := by positivity
    linarith
  have h7 : b / K * W ≤ b * ‖Φ (e (Fintype.card J) - e 0)‖ ^ 2 := by
    refine (mul_le_mul_of_nonneg_left h6 (div_pos b0 K0).le).trans_eq ?_
    field_simp
  refine (h2.trans (by linarith : _ ≤ (1 - b / K) * W)).trans (mul_le_mul_of_nonneg_right (le_max_right _ _) E0)

/-- **Many rounds, with errors** that are small compared with one plus the size of the vector. -/
theorem Energy.converge (hg : Energy Φ f g a G) (hS : Splits Φ P f κ) {η : ℝ} (h0 : 0 < η) (h1 : 16 / 5 * G < (2 / η - 1) * a) (h2 : η ≤ 1 / 50) {j : ℕ → J} (hj : ∀ k, Function.Bijective fun i : Fin (Fintype.card J) => j (k * Fintype.card J + i))
    {e d : ℕ → E} {δ : ℕ → ℝ} (hδ : Tendsto δ atTop (𝓝 0)) (hd : ∀ τ, ‖Φ (d τ)‖ ≤ δ τ * (1 + ‖Φ (e τ)‖)) (he : ∀ τ, e (τ + 1) = e τ + (η : ℂ) • P (j τ) (f (e τ) - e τ) + d τ) : Tendsto (fun τ => ‖Φ (e τ)‖) atTop (𝓝 0) := by
  refine hS.whole_rounds h0.le h2 hδ hd he fun ε ε0 εt near => ?_
  obtain ⟨q, q0, q1, hq⟩ := hg.factor hS h0 (h2.trans (by norm_num)) h1
  obtain ⟨C, C0, hC⟩ := hg.gap
  obtain ⟨n, hn⟩ : ∃ n, n = Fintype.card J := ⟨_, rfl⟩
  rw [← hn] at near hq ⊢
  obtain ⟨W, hW⟩ : ∃ W : E → ℝ, W = fun x => g x (x - f x) := ⟨_, rfl⟩
  have W0 : ∀ x, 0 ≤ W x := fun x => hW ▸ hg.nonneg x
  have hC : ∀ x, ‖Φ x‖ ^ 2 ≤ C * W x := fun x => hW ▸ hC x
  -- the energy of a sum
  obtain ⟨ω, hω⟩ : ∃ ω, ω = (1 - q) / 4 := ⟨_, rfl⟩
  have ω0 : 0 < ω := by rw [hω]; linarith
  have W1 : ∀ x y, W (x + y) ≤ (1 + ω) * W x + (1 + 1 / ω) * W y := fun x y => by
    have a1 : W (x + y) = W x + 2 * g y (x - f x) + W y := by rw [hW]; exact hg.sum x y
    have a2 : W (((-ω : ℝ) : ℂ) • x + y) = ω ^ 2 * W x - 2 * ω * g y (x - f x) + W y := by
      have a3 : ((-ω : ℝ) : ℂ) • x - f (((-ω : ℝ) : ℂ) • x) = ((-ω : ℝ) : ℂ) • (x - f x) := by rw [map_smul, smul_sub]
      rw [hW]; change g _ _ = _
      rw [hg.sum, a3, hg.smull, hg.smulr, hg.smulr]; ring
    have a4 := W0 (((-ω : ℝ) : ℂ) • x + y)
    rw [a2] at a4
    have a5 : 2 * g y (x - f x) ≤ ω * W x + 1 / ω * W y := by
      refine le_of_mul_le_mul_left ?_ ω0
      rw [mul_add, ← mul_assoc ω (1 / ω), mul_one_div_cancel ω0.ne']; linarith
    rw [a1]; linarith
  have G0 : ∀ x, W x ≤ |G| * (21 / 5) * ‖Φ x‖ ^ 2 := fun x => by
    have a1 : ‖Φ (x - f x)‖ ≤ 21 / 5 * ‖Φ x‖ := by rw [map_sub]; linarith [norm_sub_le (Φ x) (Φ (f x)), hS.sweep x]
    have a2 := hg.upper x (x - f x)
    have a3 : G * (‖Φ x‖ * ‖Φ (x - f x)‖) ≤ |G| * (‖Φ x‖ * (21 / 5 * ‖Φ x‖)) := mul_le_mul (le_abs_self G) (mul_le_mul_of_nonneg_left a1 (norm_nonneg _)) (by positivity) (abs_nonneg _)
    rw [hW]; exact ((le_abs_self _).trans (a2.trans a3)).trans_eq (by ring)
  obtain ⟨D, hD⟩ : ∃ D, D = (1 + 1 / ω) * (|G| * (21 / 5)) * (4 ^ n) ^ 2 * 2 := ⟨_, rfl⟩
  have D0 : 0 ≤ D := by rw [hD]; positivity
  have key : ∀ᶠ k in atTop, W (e ((k + 1) * n)) ≤ (1 - ω) * W (e (k * n)) + D * ε k ^ 2 := by
    have h6 : ∀ᶠ k in atTop, D * C * ε k ^ 2 < ω := by
      have := (εt.pow 2).const_mul (D * C)
      rw [zero_pow two_ne_zero, mul_zero] at this
      exact this.eventually (gt_mem_nhds ω0)
    filter_upwards [h6, εt.eventually (gt_mem_nhds one_pos)] with k c1 c2
    have c3 := near k c2.le
    have c4 := hq (fun i => j (k * n + i)) (hn ▸ hj k) (run P f η (fun i => j (k * n + i)) (e (k * n))) fun i _ => rfl
    obtain ⟨y, hy⟩ : ∃ y, y = run P f η (fun i => j (k * n + i)) (e (k * n)) n := ⟨_, rfl⟩
    rw [← hy] at c3 c4
    have c4 : W y ≤ q * W (e (k * n)) := by rw [hW]; exact c4
    have c5 := W1 y (e ((k + 1) * n) - y)
    rw [add_sub_cancel] at c5
    have c6 := G0 (e ((k + 1) * n) - y)
    rw [map_sub] at c6
    have c7 := pow_le_pow_left₀ (norm_nonneg _) c3 2
    obtain ⟨w, hw⟩ : ∃ w, w = ‖Φ (e (k * n))‖ := ⟨_, rfl⟩
    have c8 : w ^ 2 ≤ C * W (e (k * n)) := hw ▸ hC _
    rw [← hw] at c7
    have c9 : (4 ^ n * (ε k * (1 + w))) ^ 2 ≤ (4 ^ n) ^ 2 * 2 * ε k ^ 2 * (1 + w ^ 2) := by
      have : 0 ≤ (4 ^ n) ^ 2 * ε k ^ 2 * (1 - w) ^ 2 := by positivity
      linarith
    have d1 : (1 + 1 / ω) * W (e ((k + 1) * n) - y) ≤ D * ε k ^ 2 * (1 + w ^ 2) := by
      refine (mul_le_mul_of_nonneg_left (c6.trans (mul_le_mul_of_nonneg_left (c7.trans c9) (by positivity))) (by positivity)).trans_eq ?_
      rw [hD]; ring
    have d2 : D * ε k ^ 2 * w ^ 2 ≤ ω * W (e (k * n)) := by
      have := mul_le_mul_of_nonneg_left c8 (by positivity : 0 ≤ D * ε k ^ 2)
      have := mul_le_mul_of_nonneg_right c1.le (W0 (e (k * n)))
      linarith
    have d3 : (1 + ω) * W y ≤ (1 - 2 * ω) * W (e (k * n)) := by
      have a1 := mul_le_mul_of_nonneg_left c4 (by positivity : 0 ≤ 1 + ω)
      have a2 : (1 + ω) * q ≤ 1 - 2 * ω := by rw [hω]; nlinarith
      have a3 := mul_le_mul_of_nonneg_right a2 (W0 (e (k * n)))
      linarith
    linarith
  have h7 := shrink (a := fun k => W (e (k * n))) (q := 1 - ω) (by rw [hω]; linarith) (by linarith) (fun k => W0 _) (by simpa using (εt.pow 2).const_mul D) key
  have h8 : Tendsto (fun k => ‖Φ (e (k * n))‖ ^ 2) atTop (𝓝 0) := squeeze_zero (fun _ => sq_nonneg _) (fun k => hC _) (by simpa using h7.const_mul C)
  simpa using h8.sqrt

end Round

/-! ### The two ends of an edge -/

section Ends

variable {n k : Type*} [Fintype n] [Fintype k]

theorem len2_elim (x : n → ℂ) (y : k → ℂ) : len2 (Sum.elim x y) = len2 x + len2 y := by simp [len2, Fintype.sum_sum_type]

theorem dot_elim (x x' : n → ℂ) (y y' : k → ℂ) : (star (Sum.elim x y) ⬝ᵥ Sum.elim x' y').re = (star x ⬝ᵥ x').re + (star y ⬝ᵥ y').re := by simp [dotProduct, Fintype.sum_sum_type]

theorem diag_elim (A : Matrix n n ℂ) (B : Matrix k k ℂ) (x : n → ℂ) (y : k → ℂ) : fromBlocks A 0 0 B *ᵥ Sum.elim x y = Sum.elim (A *ᵥ x) (B *ᵥ y) := by
  rw [fromBlocks_mulVec]; simp

theorem swap_elim (M : Matrix n k ℂ) (x : n → ℂ) (y : k → ℂ) : fromBlocks 0 M Mᴴ 0 *ᵥ Sum.elim x y = Sum.elim (M *ᵥ y) (Mᴴ *ᵥ x) := by
  rw [fromBlocks_mulVec]; simp

omit [Fintype n] [Fintype k] in
theorem add_elim (x x' : n → ℂ) (y y' : k → ℂ) : Sum.elim x y + Sum.elim x' y' = Sum.elim (x + x') (y + y') := by funext i; cases i <;> rfl

omit [Fintype n] [Fintype k] in
theorem sub_elim (x x' : n → ℂ) (y y' : k → ℂ) : Sum.elim x y - Sum.elim x' y' = Sum.elim (x - x') (y - y') := by funext i; cases i <;> rfl

variable [DecidableEq n] [DecidableEq k] {A : Matrix n n ℂ} {B : Matrix k k ℂ} {M : Matrix n k ℂ} {c : ℝ}

omit [DecidableEq n] [DecidableEq k] in
/-- The two cavity precisions as one matrix. -/
theorem diag_pos (hA : A.PosDef) (hB : B.PosDef) : (fromBlocks A 0 0 B).PosDef := by
  refine PosDef.of_dotProduct_mulVec_pos (IsHermitian.fromBlocks hA.isHermitian (by simp) hB.isHermitian) fun x hx => ?_
  obtain ⟨a, ha⟩ : ∃ a, a = x ∘ Sum.inl := ⟨_, rfl⟩
  obtain ⟨b, hb⟩ : ∃ b, b = x ∘ Sum.inr := ⟨_, rfl⟩
  have e : x = Sum.elim a b := by rw [ha, hb]; exact (Sum.elim_comp_inl_inr x).symm
  have e1 : star (Sum.elim a b) ⬝ᵥ Sum.elim (A *ᵥ a) (B *ᵥ b) = star a ⬝ᵥ (A *ᵥ a) + star b ⬝ᵥ (B *ᵥ b) := by simp [dotProduct, Fintype.sum_sum_type]
  rw [e, diag_elim, e1]
  by_cases h : a = 0
  · have h1 : b ≠ 0 := fun h1 => hx (by rw [e, h, h1]; funext i; cases i <;> rfl)
    exact add_pos_of_nonneg_of_pos (hA.posSemidef.dotProduct_mulVec_nonneg a) (hB.dotProduct_mulVec_pos h1)
  · exact add_pos_of_pos_of_nonneg (hA.dotProduct_mulVec_pos h) (hB.posSemidef.dotProduct_mulVec_nonneg b)

theorem diag_ge {p : ℝ} (hA : (p : ℂ) • 1 ≤ A) (hB : (p : ℂ) • 1 ≤ B) : (p : ℂ) • 1 ≤ fromBlocks A 0 0 B := by
  have e : fromBlocks A 0 0 B - (p : ℂ) • 1 = fromBlocks (A - (p : ℂ) • 1) 0 0 (B - (p : ℂ) • 1) := by
    rw [← fromBlocks_one, fromBlocks_smul, smul_zero, smul_zero, sub_eq_iff_eq_add, fromBlocks_add]; simp
  rw [le_iff] at hA hB ⊢
  rw [e]
  refine PosSemidef.of_dotProduct_mulVec_nonneg (IsHermitian.fromBlocks hA.isHermitian (by simp) hB.isHermitian) fun x => ?_
  rw [show x = Sum.elim (x ∘ Sum.inl) (x ∘ Sum.inr) from (Sum.elim_comp_inl_inr x).symm, diag_elim]
  have e1 : ∀ (a a' : n → ℂ) (b b' : k → ℂ), star (Sum.elim a b) ⬝ᵥ Sum.elim a' b' = star a ⬝ᵥ a' + star b ⬝ᵥ b' := fun a a' b b' => by simp [dotProduct, Fintype.sum_sum_type]
  rw [e1]
  exact add_nonneg (hA.dotProduct_mulVec_nonneg _) (hB.dotProduct_mulVec_nonneg _)

theorem swap_le (hc : 0 < c) (hM : Mᴴ * M ≤ ((c ^ 2 : ℝ) : ℂ) • 1) (x : n ⊕ k → ℂ) : len (fromBlocks 0 M Mᴴ 0 *ᵥ x) ≤ c * len x := by
  refine len_le hc.le ?_
  rw [show x = Sum.elim (x ∘ Sum.inl) (x ∘ Sum.inr) from (Sum.elim_comp_inl_inr x).symm, swap_elim, len2_elim, len2_elim]
  linarith [DampingVector.sq_le hM (x ∘ Sum.inr), sq_adjoint hc hM (x ∘ Sum.inl)]

/-- **The inequality for one edge** between two variables. -/
theorem edge_ends (hc : 0 < c) (h : c ≤ 1 / 8) (hA : A.PosDef) (hB : B.PosDef) (a1 : ((7 / 10 : ℝ) : ℂ) • 1 ≤ A) (b1 : ((7 / 10 : ℝ) : ℂ) • 1 ≤ B) (hM : Mᴴ * M ≤ ((c ^ 2 : ℝ) : ℂ) • 1) {μ z w v u : n → ℂ} {μ' z' w' v' u' : k → ℂ}
    (w1 : A *ᵥ w = z + M *ᵥ w') (w2 : B *ᵥ w' = z' + Mᴴ *ᵥ w) (v1 : A *ᵥ v = M *ᵥ μ') (v2 : B *ᵥ v' = Mᴴ *ᵥ μ) (u1 : A *ᵥ u = A *ᵥ μ - M *ᵥ v' - z) (u2 : B *ᵥ u' = B *ᵥ μ' - Mᴴ *ᵥ v - z') :
    7 / 100 / c * (len2 z + len2 z') ≤ (star μ ⬝ᵥ (z + M *ᵥ w')).re + (star μ' ⬝ᵥ (z' + Mᴴ *ᵥ w)).re + 3 / 5 / c * (len2 z + len2 z' + ((star z ⬝ᵥ (M *ᵥ u')).re + (star z' ⬝ᵥ (Mᴴ *ᵥ u)).re)) +
      8 / 5 * (c * (1 / 2 + c) * (len2 μ + len2 μ') - 2 * ((1 / 2 - c) * (star μ ⬝ᵥ (M *ᵥ μ')).re) - ((star μ ⬝ᵥ (M *ᵥ v')).re + (star μ' ⬝ᵥ (Mᴴ *ᵥ v)).re) - ((star μ ⬝ᵥ z).re + (star μ' ⬝ᵥ z').re)) := by
  have key := edge_fixed (P := fromBlocks A 0 0 B) (K := fromBlocks 0 M Mᴴ 0) hc h (diag_pos hA hB) (diag_ge a1 b1) (swap_le hc hM) (μ := Sum.elim μ μ') (z := Sum.elim z z') (w := Sum.elim w w') (v := Sum.elim v v') (u := Sum.elim u u')
    (by rw [diag_elim, swap_elim, add_elim, w1, w2]) (by rw [diag_elim, swap_elim, v1, v2]) (by rw [diag_elim, diag_elim, swap_elim, sub_elim, sub_elim, u1, u2])
  rw [rf] at key
  simp only [swap_elim, add_elim, dot_elim, len2_elim, re_adjoint M μ μ'] at key
  refine key.trans_eq ?_
  ring

/-- What the two equations of an edge make of a vector is at most `b` times as long. -/
theorem ends_le (hc : 0 < c) {p b : ℝ} (h : c < p) (hb : p ≤ b * (p - c)) (hA : A.PosDef) (hB : B.PosDef) (a1 : (p : ℂ) • 1 ≤ A) (b1 : (p : ℂ) • 1 ≤ B) (hM : Mᴴ * M ≤ ((c ^ 2 : ℝ) : ℂ) • 1) {z w : n → ℂ} {z' w' : k → ℂ}
    (w1 : A *ᵥ w = z + M *ᵥ w')
    (w2 : B *ᵥ w' = z' + Mᴴ *ᵥ w) : len2 (z + M *ᵥ w') + len2 (z' + Mᴴ *ᵥ w) ≤ b ^ 2 * (len2 z + len2 z') := by
  have pp : 0 < p := hc.trans h
  obtain ⟨Z, hZ⟩ : ∃ Z, Z = Sum.elim z z' := ⟨_, rfl⟩
  obtain ⟨W, hW⟩ : ∃ W, W = Sum.elim w w' := ⟨_, rfl⟩
  have e1 : fromBlocks A 0 0 B *ᵥ W = Z + fromBlocks 0 M Mᴴ 0 *ᵥ W := by rw [hW, hZ, diag_elim, swap_elim, add_elim, w1, w2]
  have h1 := len_inv (diag_pos hA hB) pp (form_ge (diag_ge a1 b1)) (fromBlocks A 0 0 B *ᵥ W)
  rw [mulVec_mulVec, nonsing_inv_mul _ (VectorLoop.det_unit (diag_pos hA hB)), one_mulVec, e1, le_div_iff₀ pp] at h1
  have h2 := swap_le hc hM W
  have h3 := len_add Z (fromBlocks 0 M Mᴴ 0 *ᵥ W)
  have h5 : len (Z + fromBlocks 0 M Mᴴ 0 *ᵥ W) ≤ b * len Z := by
    have h4 : (p - c) * len W ≤ len Z := by linarith
    have h6 : (p - c) * len (Z + fromBlocks 0 M Mᴴ 0 *ᵥ W) ≤ p * len Z := by
      have a1 := mul_le_mul_of_nonneg_left (h3.trans (add_le_add le_rfl h2)) (by linarith : 0 ≤ p - c)
      have a2 := mul_le_mul_of_nonneg_left h4 hc.le
      linarith
    refine le_of_mul_le_mul_left ?_ (by linarith : 0 < p - c)
    have := mul_le_mul_of_nonneg_right hb (len_nonneg Z)
    linarith
  have h6 := pow_le_pow_left₀ (len_nonneg _) h5 2
  rw [mul_pow, len_sq, len_sq, hW, hZ, swap_elim, add_elim, len2_elim, len2_elim] at h6
  exact h6

omit [Fintype n] [DecidableEq n] in
/-- The two equations of an edge have one solution. -/
theorem solve [Fintype n] [DecidableEq n] {C : Matrix n n ℂ} (hB : IsUnit B.det) (hC : IsUnit C.det) (e : A - M * B⁻¹ * Mᴴ = C) {z w : n → ℂ} {z' w' : k → ℂ} : (A *ᵥ w = z + M *ᵥ w' ∧ B *ᵥ w' = z' + Mᴴ *ᵥ w) ↔
    (w = C⁻¹ *ᵥ (z + M *ᵥ (B⁻¹ *ᵥ z')) ∧ w' = B⁻¹ *ᵥ (z' + Mᴴ *ᵥ w)) := by
  have hb : B *ᵥ w' = z' + Mᴴ *ᵥ w ↔ w' = B⁻¹ *ᵥ (z' + Mᴴ *ᵥ w) := by
    constructor
    · intro h; rw [← h, mulVec_mulVec, nonsing_inv_mul _ hB, one_mulVec]
    · intro h; rw [h, mulVec_mulVec, mul_nonsing_inv _ hB, one_mulVec]
  rw [hb]
  refine and_congr_left fun h => ?_
  have e1 : M *ᵥ w' = M *ᵥ (B⁻¹ *ᵥ z') + (M * B⁻¹ * Mᴴ) *ᵥ w := by rw [h]; simp only [mulVec_add, mulVec_mulVec, Matrix.mul_assoc]
  have e2 : C *ᵥ w = A *ᵥ w - (M * B⁻¹ * Mᴴ) *ᵥ w := by rw [← e, sub_mulVec]
  constructor
  · intro h1
    have : C *ᵥ w = z + M *ᵥ (B⁻¹ *ᵥ z') := by rw [e2, h1, e1]; abel
    rw [← this, mulVec_mulVec, nonsing_inv_mul _ hC, one_mulVec]
  · intro h1
    have : C *ᵥ w = z + M *ᵥ (B⁻¹ *ᵥ z') := by rw [h1, mulVec_mulVec, mul_nonsing_inv _ hC, one_mulVec]
    rw [e2, sub_eq_iff_eq_add] at this
    rw [this, e1]; abel

end Ends

/-! ### The graph -/

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I}
variable {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {c : ι → ℝ} {x : Messages m s t}

/-- The precisions `x` are a fixed point, and the beliefs and the cavities are positive. -/
structure Settled (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (x : Messages m s t) : Prop where
  fixed : next (ones m) R x = x
  pos : ∀ v, (ones m v - load x v).PosDef
  start : ∀ i, (atStart (ones m) x i).PosDef
  finish : ∀ i, (atEnd (ones m) x i).PosDef

/-- What the proof needs of the precisions `x`: a fixed point, and cavity and belief precisions of at least `7 / 10`. -/
structure Steady (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (x : Messages m s t) : Prop extends Settled R x where
  cav : Cavities s t x (7 / 10)
  large : ∀ v, ((7 / 10 : ℝ) : ℂ) • 1 ≤ ones m v - load x v

/-- The means that belong to the potentials `V`, without data. -/
noncomputable def belief (x : Messages m s t) (V : Potentials m s t) (v : I) : m v → ℂ := (ones m v - load x v)⁻¹ *ᵥ loadPot V v

/-- The solution at the start of the edge `i`. -/
noncomputable def left (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (x : Messages m s t) (Z : Potentials m s t) (i : ι) : m (s i) → ℂ := (ones m (s i) - load x (s i))⁻¹ *ᵥ (Z.1 i + R i *ᵥ ((atEnd (ones m) x i)⁻¹ *ᵥ Z.2 i))

/-- The solution at the end of the edge `i`. -/
noncomputable def right (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (x : Messages m s t) (Z : Potentials m s t) (i : ι) : m (t i) → ℂ := (atEnd (ones m) x i)⁻¹ *ᵥ (Z.2 i + (R i)ᴴ *ᵥ left R x Z i)

/-- What the edges make of `Z`: both ends of an edge see each other. -/
noncomputable def answer (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (x : Messages m s t) (Z : Potentials m s t) : Potentials m s t := (fun i => Z.1 i + R i *ᵥ right R x Z i, fun i => Z.2 i + (R i)ᴴ *ᵥ left R x Z i)

/-- The form of the energy. -/
noncomputable def form (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (c : ι → ℝ) (x : Messages m s t) (X Z : Potentials m s t) : ℝ :=
  ∑ v, (star (belief x X v) ⬝ᵥ loadPot (answer R x Z) v).re + 3 / 5 * (inner ℂ (scaled c (X - homog (ones m) R x X)) (scaled c Z) : ℂ).re

omit [Fintype I] [DecidableEq ι] in
theorem Settled.ends (h : Settled R x) (i : ι) : atEnd (ones m) x i = ones m (t i) - load x (t i) + x.2 i ∧ atStart (ones m) x i - R i * (atEnd (ones m) x i)⁻¹ * (R i)ᴴ = ones m (s i) - load x (s i) := by
  have h1 : R i * (atEnd (ones m) x i)⁻¹ * (R i)ᴴ = x.1 i := congrFun (congrArg Prod.fst h.fixed) i
  rw [h1, atStart, atEnd]
  constructor <;> abel

omit [Fintype I] [DecidableEq ι] in
/-- `left` and `right` solve the equations of the edge. -/
theorem Settled.solved (h : Settled R x) (Z : Potentials m s t) (i : ι) : atStart (ones m) x i *ᵥ left R x Z i = Z.1 i + R i *ᵥ right R x Z i ∧ atEnd (ones m) x i *ᵥ right R x Z i = Z.2 i + (R i)ᴴ *ᵥ left R x Z i :=
  (solve (VectorLoop.det_unit (h.finish i)) (VectorLoop.det_unit (h.pos (s i))) (h.ends i).2).2 ⟨rfl, rfl⟩

omit [Fintype I] [∀ v, DecidableEq (m v)] [DecidableEq ι] in
theorem load_apply (x : Messages m s t) (μ : ∀ v, m v → ℂ) (v : I) : load x v *ᵥ μ v = loadPot (m := m) (s := s) (t := t) (fun i => x.1 i *ᵥ μ (s i), fun i => x.2 i *ᵥ μ (t i)) v := by
  funext a; rw [load_mulVec, loadPot, Finset.sum_apply]; rfl

omit [Fintype I] [DecidableEq ι] in
theorem Settled.belief_eq (h : Settled R x) (V : Potentials m s t) (v : I) : loadPot V v = belief x V v - load x v *ᵥ belief x V v := by
  have : (ones m v - load x v) *ᵥ belief x V v = loadPot V v := by rw [belief, mulVec_mulVec, mul_nonsing_inv _ (VectorLoop.det_unit (h.pos v)), one_mulVec]
  rw [← this, sub_mulVec]; simp only [ones, one_mulVec]

omit [Fintype I] [DecidableEq ι] in
/-- The one step of the potentials on one edge. -/
theorem step_ends (V : Potentials m s t) (i : ι) : (V - homog (ones m) R x V).1 i = V.1 i + R i *ᵥ ((atEnd (ones m) x i)⁻¹ *ᵥ (loadPot V (t i) - V.2 i)) ∧
    (V - homog (ones m) R x V).2 i = V.2 i + (R i)ᴴ *ᵥ ((atStart (ones m) x i)⁻¹ *ᵥ (loadPot V (s i) - V.1 i)) := by
  constructor
  · change V.1 i - (homog (ones m) R x V).1 i = _
    rw [homog_start, zero_add, sub_neg_eq_add, mulVec_mulVec]
  · change V.2 i - (homog (ones m) R x V).2 i = _
    rw [homog_end, zero_add, sub_neg_eq_add, mulVec_mulVec]

omit [Fintype I] [DecidableEq ι] in
theorem Settled.messages (h : Settled R x) (i : ι) (μ : ∀ v, m v → ℂ) : R i *ᵥ ((atEnd (ones m) x i)⁻¹ *ᵥ ((R i)ᴴ *ᵥ μ (s i))) = x.1 i *ᵥ μ (s i) ∧ (R i)ᴴ *ᵥ ((atStart (ones m) x i)⁻¹ *ᵥ (R i *ᵥ μ (t i))) = x.2 i *ᵥ μ (t i) := by
  have h1 : R i * (atEnd (ones m) x i)⁻¹ * (R i)ᴴ = x.1 i := congrFun (congrArg Prod.fst h.fixed) i
  have h2 : (R i)ᴴ * (atStart (ones m) x i)⁻¹ * R i = x.2 i := congrFun (congrArg Prod.snd h.fixed) i
  rw [← h1, ← h2]; simp only [mulVec_mulVec, Matrix.mul_assoc, and_self]

omit [Fintype I] [DecidableEq ι] in
theorem Settled.cavity (h : Settled R x) (V : Potentials m s t) (i : ι) : atStart (ones m) x i *ᵥ belief x V (s i) = loadPot V (s i) + x.1 i *ᵥ belief x V (s i) ∧ atEnd (ones m) x i *ᵥ belief x V (t i) = loadPot V (t i) +
    x.2 i *ᵥ belief x V (t i) := by
  have e1 : ∀ v (y : Matrix (m v) (m v) ℂ) μ, (ones m v - load x v + y) *ᵥ μ = μ - load x v *ᵥ μ + y *ᵥ μ := fun v y μ => by
    rw [add_mulVec, sub_mulVec]; simp only [ones, one_mulVec]
  rw [atStart, atEnd, e1, e1, ← h.belief_eq, ← h.belief_eq]; exact ⟨rfl, rfl⟩

omit [Fintype I] [DecidableEq ι] in
/-- **The identity behind the energy.** What the edges make of the error of one step are the potentials that the joint precision makes of the means. -/
theorem Settled.answer_step (h : Settled R x) (V : Potentials m s t) (i : ι) :
    (answer R x (V - homog (ones m) R x V)).1 i = V.1 i + R i *ᵥ belief x V (t i) + x.1 i *ᵥ belief x V (s i) ∧ (answer R x (V - homog (ones m) R x V)).2 i = V.2 i + (R i)ᴴ *ᵥ belief x V (s i) + x.2 i *ᵥ belief x V (t i) := by
  obtain ⟨Z, hZ⟩ : ∃ Z, Z = V - homog (ones m) R x V := ⟨_, rfl⟩
  obtain ⟨z1, z2⟩ := step_ends (R := R) (x := x) V i
  rw [← hZ] at z1 z2 ⊢
  obtain ⟨m1, m2⟩ := h.messages i (belief x V)
  obtain ⟨c1, c2⟩ := h.cavity V i
  have dA := VectorLoop.det_unit (h.start i)
  have dB := VectorLoop.det_unit (h.finish i)
  have hs := solve (z := Z.1 i) (z' := Z.2 i) dB (VectorLoop.det_unit (h.pos (s i))) (h.ends i).2
    (w := belief x V (s i) - (atStart (ones m) x i)⁻¹ *ᵥ (loadPot V (s i) - V.1 i) + (atStart (ones m) x i)⁻¹ *ᵥ (R i *ᵥ belief x V (t i)))
    (w' := belief x V (t i) - (atEnd (ones m) x i)⁻¹ *ᵥ (loadPot V (t i) - V.2 i) + (atEnd (ones m) x i)⁻¹ *ᵥ ((R i)ᴴ *ᵥ belief x V (s i)))
  have k1 : atStart (ones m) x i *ᵥ (belief x V (s i) - (atStart (ones m) x i)⁻¹ *ᵥ (loadPot V (s i) - V.1 i) + (atStart (ones m) x i)⁻¹ *ᵥ (R i *ᵥ belief x V (t i))) = V.1 i + R i *ᵥ belief x V (t i) + x.1 i *ᵥ belief x V (s i) := by
    rw [mulVec_add, mulVec_sub, mulVec_mulVec _ (atStart _ _ _), mul_nonsing_inv _ dA, one_mulVec, mulVec_mulVec _ (atStart _ _ _), mul_nonsing_inv _ dA, one_mulVec, c1]; abel
  have k2 : atEnd (ones m) x i *ᵥ (belief x V (t i) - (atEnd (ones m) x i)⁻¹ *ᵥ (loadPot V (t i) - V.2 i) + (atEnd (ones m) x i)⁻¹ *ᵥ ((R i)ᴴ *ᵥ belief x V (s i))) = V.2 i + (R i)ᴴ *ᵥ belief x V (s i) + x.2 i *ᵥ belief x V (t i) := by
    rw [mulVec_add, mulVec_sub, mulVec_mulVec _ (atEnd _ _ _), mul_nonsing_inv _ dB, one_mulVec, mulVec_mulVec _ (atEnd _ _ _), mul_nonsing_inv _ dB, one_mulVec, c2]; abel
  have k3 := hs.1 ⟨by rw [k1, z1, mulVec_add (R i), mulVec_sub (R i), m1]; abel, by rw [k2, z2, mulVec_add (R i)ᴴ, mulVec_sub (R i)ᴴ, m2]; abel⟩
  have l1 : left R x Z i = _ := k3.1.symm
  have l2 : right R x Z i = belief x V (t i) - (atEnd (ones m) x i)⁻¹ *ᵥ (loadPot V (t i) - V.2 i) + (atEnd (ones m) x i)⁻¹ *ᵥ ((R i)ᴴ *ᵥ belief x V (s i)) := by rw [right, l1]; exact k3.2.symm
  obtain ⟨s1, s2⟩ := h.solved Z i
  exact ⟨by rw [← k1, ← l1, s1]; rfl, by rw [← k2, ← l2, s2]; rfl⟩

omit [DecidableEq ι] in
/-- The energy sees the joint precision. -/
theorem Settled.load_answer (h : Settled R x) (V : Potentials m s t) (v : I) : loadPot (answer R x (V - homog (ones m) R x V)) v = fun a => (whole s t (ones m) R *ᵥ fun z => belief x V z.1 z.2) ⟨v, a⟩ := by
  have e : answer R x (V - homog (ones m) R x V) = V + (fun i => R i *ᵥ belief x V (t i), fun i => (R i)ᴴ *ᵥ belief x V (s i)) + (fun i => x.1 i *ᵥ belief x V (s i), fun i => x.2 i *ᵥ belief x V (t i)) :=
    Prod.ext (funext fun i => (h.answer_step V i).1) (funext fun i => (h.answer_step V i).2)
  rw [e, loadPot_add, loadPot_add, ← load_apply, h.belief_eq]
  funext a
  rw [whole_mulVec]
  simp only [Pi.add_apply, Pi.sub_apply, ones, one_mulVec, loadPot, Finset.sum_apply]
  ring

omit [DecidableEq ι] in
theorem Settled.first (h : Settled R x) (X Y : Potentials m s t) : ∑ v, (star (belief x X v) ⬝ᵥ loadPot (answer R x (Y -
    homog (ones m) R x Y)) v).re = rf (whole s t (ones m) R) (fun z => belief x X z.1 z.2) (fun z => belief x Y z.1 z.2) := by
  rw [rf, dotProduct, Fintype.sum_sigma, Complex.re_sum]
  exact Finset.sum_congr rfl fun v _ => by rw [h.load_answer Y v]; rfl

omit [DecidableEq ι] in
theorem Steady.symm (h : Steady R x) (hJ : (whole s t (ones m) R).IsHermitian) (X Y : Potentials m s t) : form R c x X (Y - homog (ones m) R x Y) = form R c x Y (X - homog (ones m) R x X) := by
  have e : ∀ a b : EuclideanSpace ℂ ((Σ i, m (s i)) ⊕ (Σ i, m (t i))), (inner ℂ a b : ℂ).re = (inner ℂ b a : ℂ).re := fun a b => by rw [← inner_conj_symm, Complex.conj_re]
  rw [form, form, h.first, h.first, rf_symm hJ, e]

omit [DecidableEq ι] in
/-- The parts of the edges that belong to the joint precision add up to the form of `mixed`. -/
theorem Settled.balance (h : Settled R x) (Z : Potentials m s t) {μ : ∀ v, m v → ℂ} (hμ : μ = belief x Z) :
    ∑ i, (c i * (1 / 2 + c i) * (len2 (μ (s i)) + len2 (μ (t i))) - 2 * ((1 / 2 - c i) * (star (μ (s i)) ⬝ᵥ (R i *ᵥ μ (t i))).re) - ((star (μ (s i)) ⬝ᵥ (x.1 i *ᵥ μ (s i))).re + (star (μ (t i)) ⬝ᵥ (x.2 i *ᵥ μ (t i))).re) -
      ((star (μ (s i)) ⬝ᵥ Z.1 i).re + (star (μ (t i)) ⬝ᵥ Z.2 i).re)) = -rf (mixed s t R c) (fun z => μ z.1 z.2) (fun z => μ z.1 z.2) := by
  have p2 := load_sum Z μ
  have p3 := load_sum (m := m) (s := s) (t := t) (fun i => x.1 i *ᵥ μ (s i), fun i => x.2 i *ᵥ μ (t i)) μ
  have p4 : ∑ v, (star (μ v) ⬝ᵥ loadPot Z v).re = ∑ v, len2 (μ v) - ∑ v, (star (μ v) ⬝ᵥ loadPot (m := m) (s := s) (t := t) (fun i => x.1 i *ᵥ μ (s i), fun i => x.2 i *ᵥ μ (t i)) v).re := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun v _ => by rw [← load_apply, hμ, h.belief_eq Z v, dotProduct_sub, Complex.sub_re, len2_eq]
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← p2, ← p3, p4, mixed_form]
  ring

omit [DecidableEq ι] in
/-- **The form is positive**: the edges add up. -/
theorem Steady.lower (h : Steady R x) (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 1 / 8) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (hM : (mixed s t R c).PosSemidef)
    (Z : Potentials m s t) : 7 / 100 * ‖scaled c Z‖ ^ 2 ≤ form R c x Z Z := by
  obtain ⟨μ, hμ⟩ : ∃ μ, μ = belief x Z := ⟨_, rfl⟩
  have key := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => edge_ends (hc0 i) (hc i) (h.cav.start i).1 (h.cav.finish i).1 (h.cav.start i).2.1 (h.cav.finish i).2.1 (hR i) (h.solved Z i).1 (h.solved Z i).2
    (μ := μ (s i)) (μ' := μ (t i)) (v := (atStart (ones m) x i)⁻¹ *ᵥ (R i *ᵥ μ (t i))) (v' := (atEnd (ones m) x i)⁻¹ *ᵥ ((R i)ᴴ *ᵥ μ (s i)))
    (u := (atStart (ones m) x i)⁻¹ *ᵥ (loadPot Z (s i) - Z.1 i)) (u' := (atEnd (ones m) x i)⁻¹ *ᵥ (loadPot Z (t i) - Z.2 i))
    (by rw [mulVec_mulVec, mul_nonsing_inv _ (VectorLoop.det_unit (h.cav.start i).1), one_mulVec]) (by rw [mulVec_mulVec, mul_nonsing_inv _ (VectorLoop.det_unit (h.cav.finish i).1), one_mulVec])
    (by rw [mulVec_mulVec, mul_nonsing_inv _ (VectorLoop.det_unit (h.cav.start i).1), one_mulVec, (h.messages i μ).1, hμ, (h.cavity Z i).1]; abel)
    (by rw [mulVec_mulVec, mul_nonsing_inv _ (VectorLoop.det_unit (h.cav.finish i).1), one_mulVec, (h.messages i μ).2, hμ, (h.cavity Z i).2]; abel)
  simp only [(h.messages _ μ).1, (h.messages _ μ).2] at key
  -- the parts
  have p1 := load_sum (answer R x Z) μ
  have p5 : 0 ≤ rf (mixed s t R c) (fun z => μ z.1 z.2) (fun z => μ z.1 z.2) := hM.re_dotProduct_nonneg _
  have p2 := h.balance (c := c) Z hμ
  have p6 : (inner ℂ (scaled c (Z - homog (ones m) R x Z)) (scaled c Z) : ℂ).re = ∑ i, 1 / c i * (len2 (Z.1 i) + len2 (Z.2 i) + ((star (Z.1 i) ⬝ᵥ (R i *ᵥ ((atEnd (ones m) x i)⁻¹ *ᵥ (loadPot Z (t i) - Z.2 i)))).re +
      (star (Z.2 i) ⬝ᵥ ((R i)ᴴ *ᵥ ((atStart (ones m) x i)⁻¹ *ᵥ (loadPot Z (s i) - Z.1 i)))).re)) := by
    rw [← inner_conj_symm, Complex.conj_re, scaled_inner hc0]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [(step_ends Z i).1, (step_ends Z i).2, dotProduct_add, dotProduct_add, Complex.add_re, Complex.add_re, len2_eq, len2_eq]; ring
  rw [scaled_sq hc0, size, form, ← hμ, p1, p6]
  have p7 : 7 / 100 * ∑ i, (len2 (Z.1 i) + len2 (Z.2 i)) / c i = ∑ i, 7 / 100 / c i * (len2 (Z.1 i) + len2 (Z.2 i)) := by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [p7]
  refine key.trans ?_
  have p8 : ∀ (a b d e : ι → ℝ), ∑ i, (a i + b i + 3 / 5 / c i * d i + 8 / 5 * e i) = ∑ i, (a i + b i) + 3 / 5 * ∑ i, 1 / c i * d i + 8 / 5 * ∑ i, e i := fun a b d e => by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  refine (p8 _ _ _ _).le.trans ?_
  rw [p2]; simp only [answer]; linarith

omit [Fintype I] [∀ v, DecidableEq (m v)] [DecidableEq ι] in
theorem loadPot_into (V : Potentials m s t) (v : I) : len (loadPot V v) ≤ into V v := by
  have hs : ∀ (u : I) (w : m u → ℂ), len ((Pi.single u w : ∀ v, m v → ℂ) v) ≤ if u = v then len w else 0 := fun u w => by
    by_cases h3 : u = v
    · subst h3; rw [Pi.single_eq_same, ite_eq_left rfl]
    · rw [Pi.single_eq_of_ne (Ne.symm h3), ite_eq_right h3, len_zero]
  exact (len_sum _ _).trans (Finset.sum_le_sum fun i _ => (len_add _ _).trans (add_le_add (hs _ _) (hs _ _)))

omit [DecidableEq ι] in
/-- The means are bounded by the potentials. -/
theorem Settled.belief_le (h : Settled R x) (hc0 : ∀ i, 0 < c i) {b : ℝ} {p : I → ℝ} (pp : ∀ v, 0 < p v) (hp : ∀ v, (p v : ℂ) • 1 ≤ ones m v - load x v) (hC : ∀ v, Nonempty (m v) → around s t c v ≤ b * p v)
    (X : Potentials m s t) : ∑ i, c i * (len2 (belief x X (s i)) + len2 (belief x X (t i))) ≤ b ^ 2 * size c X := by
  have e2 : size c X = ∑ v, ∑ i, ((if s i = v then len2 (X.1 i) / c i else 0) + if t i = v then len2 (X.2 i) / c i else 0) := by
    rw [Finset.sum_comm, size]
    exact Finset.sum_congr rfl fun i _ => by simp only [Finset.sum_add_distrib, Finset.sum_ite_eq, Finset.mem_univ, ite_true]; ring
  rw [← around_sum c fun v => len2 (belief x X v), e2, Finset.mul_sum]
  refine Finset.sum_le_sum fun v _ => le_trans ?_ (outgoing hc0 pp hC X v)
  refine mul_le_mul_of_nonneg_left ?_ (Finset.sum_nonneg fun i _ => by have := (hc0 i).le; split_ifs <;> positivity)
  rw [← div_pow, ← len_sq]
  exact pow_le_pow_left₀ (len_nonneg _) ((len_inv (h.pos v) (pp v) (form_ge (hp v)) _).trans (div_le_div_of_nonneg_right (loadPot_into X v) (pp v).le)) 2

omit [DecidableEq ι] in
/-- The first part of the form as an inner product. -/
theorem seen_eq (hc0 : ∀ i, 0 < c i) (X Z : Potentials m s t) : ∑ v, (star (belief x X v) ⬝ᵥ loadPot Z v).re =
    (inner ℂ (scaled c ((fun i => (c i : ℂ) • belief x X (s i), fun i => (c i : ℂ) • belief x X (t i)) : Potentials m s t)) (scaled c Z) : ℂ).re := by
  rw [load_sum, scaled_inner hc0]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [star_smul, smul_dotProduct, Complex.star_def, Complex.conj_ofReal, smul_eq_mul, Complex.re_ofReal_mul]
  rw [← mul_add, mul_div_cancel_left₀ _ (hc0 i).ne']

omit [DecidableEq ι] in
theorem Settled.spread_le (h : Settled R x) (hc0 : ∀ i, 0 < c i) {b : ℝ} (b0 : 0 ≤ b) {p : I → ℝ} (pp : ∀ v, 0 < p v) (hp : ∀ v, (p v : ℂ) • 1 ≤ ones m v - load x v) (hC : ∀ v, Nonempty (m v) → around s t c v ≤ b * p v)
    (X : Potentials m s t) :
    ‖scaled c ((fun i => (c i : ℂ) • belief x X (s i), fun i => (c i : ℂ) • belief x X (t i)) : Potentials m s t)‖ ≤ b * ‖scaled c X‖ := by
  refine le_of_sq_le_sq ?_ (by positivity)
  rw [mul_pow, scaled_sq hc0, scaled_sq hc0]
  refine le_of_eq_of_le ?_ (h.belief_le hc0 pp hp hC X)
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [sq_smul]
  have := (hc0 i).ne'
  field_simp

omit [Fintype I] [DecidableEq ι] in
theorem Settled.answer_le (h : Settled R x) (hc0 : ∀ i, 0 < c i) {p b : ℝ} (b0 : 0 ≤ b) (hcp : ∀ i, c i < p) (hb : ∀ i, p ≤ b * (p - c i)) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (a1 : ∀ i, (p : ℂ) • 1 ≤ atStart (ones m) x i)
    (b1 : ∀ i, (p : ℂ) • 1 ≤ atEnd (ones m) x i) (Z : Potentials m s t) : ‖scaled c (answer R x Z)‖ ≤ b * ‖scaled c Z‖ := by
  refine le_of_sq_le_sq ?_ (by positivity)
  rw [mul_pow, scaled_sq hc0, scaled_sq hc0, size, size, Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [← mul_div_assoc]
  exact div_le_div_of_nonneg_right (ends_le (hc0 i) (hcp i) (hb i) (h.start i) (h.finish i) (a1 i) (b1 i) (hR i) (h.solved Z i).1 (h.solved Z i).2) (hc0 i).le

omit [DecidableEq ι] in
/-- **The form is bounded.** -/
theorem Steady.upper (h : Steady R x) (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 1 / 8) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (hC : ∀ v, Nonempty (m v) → around s t c v ≤ 16 / 5 * (7 / 10))
    (hA : ∀ V, ‖scaled c (homog (ones m) R x V)‖ ≤ 16 / 5 * ‖scaled c V‖) (X Z : Potentials m s t) : |form R c x X Z| ≤ 642 / 100 * (‖scaled c X‖ * ‖scaled c Z‖) := by
  have e1 := seen_eq (x := x) hc0 X (answer R x Z)
  have e2 := h.spread_le hc0 (by norm_num) (p := fun _ => 7 / 10) (fun _ => by norm_num) h.large hC X
  have e3 := h.answer_le hc0 (by norm_num) (b := 28 / 23) (fun i => by linarith [hc i]) (fun i => by linarith [hc i]) hR (fun i => (h.cav.start i).2.1) (fun i => (h.cav.finish i).2.1) Z
  obtain ⟨U, hU⟩ : ∃ U : Potentials m s t, U = (fun i => (c i : ℂ) • belief x X (s i), fun i => (c i : ℂ) • belief x X (t i)) := ⟨_, rfl⟩
  rw [← hU] at e1 e2
  have e4 : ‖scaled c (X - homog (ones m) R x X)‖ ≤ 21 / 5 * ‖scaled c X‖ := by rw [map_sub]; linarith [norm_sub_le (scaled c X) (scaled c (homog (ones m) R x X)), hA X]
  have cs : ∀ a b : EuclideanSpace ℂ ((Σ i, m (s i)) ⊕ (Σ i, m (t i))), |(inner ℂ a b : ℂ).re| ≤ ‖a‖ * ‖b‖ := fun a b => (Complex.abs_re_le_norm _).trans (norm_inner_le_norm a b)
  have x0 := norm_nonneg (scaled c X)
  have z0 := norm_nonneg (scaled c Z)
  rw [form, e1]
  have f1 := (cs (scaled c U) (scaled c (answer R x Z))).trans (mul_le_mul e2 e3 (norm_nonneg _) (by positivity))
  have f2 := (cs (scaled c (X - homog (ones m) R x X)) (scaled c Z)).trans (mul_le_mul_of_nonneg_right e4 z0)
  have f3 := abs_add_le (inner ℂ (scaled c U) (scaled c (answer R x Z)) : ℂ).re (3 / 5 * (inner ℂ (scaled c (X - homog (ones m) R x X)) (scaled c Z) : ℂ).re)
  rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 3 / 5)] at f3
  have := mul_nonneg x0 z0
  linarith

omit [Fintype I] [DecidableEq ι] in
theorem belief_add (X Y : Potentials m s t) (v : I) : belief x (X + Y) v = belief x X v + belief x Y v := by rw [belief, loadPot_add, mulVec_add]; rfl

omit [Fintype I] [DecidableEq ι] in
theorem belief_smul (z : ℂ) (X : Potentials m s t) (v : I) : belief x (z • X) v = z • belief x X v := by rw [belief, loadPot_smul, mulVec_smul]; rfl

omit [Fintype I] [DecidableEq ι] in
theorem answer_add (X Y : Potentials m s t) : answer R x (X + Y) = answer R x X + answer R x Y := by
  have l : ∀ i, left R x (X + Y) i = left R x X i + left R x Y i := fun i => by
    simp only [left, Prod.fst_add, Prod.snd_add, Pi.add_apply, mulVec_add]; abel
  have r : ∀ i, right R x (X + Y) i = right R x X i + right R x Y i := fun i => by
    simp only [right, l, Prod.snd_add, Pi.add_apply, mulVec_add]; abel
  refine Prod.ext (funext fun i => ?_) (funext fun i => ?_)
  · simp only [answer, r, Prod.fst_add, Pi.add_apply, mulVec_add]; abel
  · simp only [answer, l, Prod.snd_add, Pi.add_apply, mulVec_add]; abel

omit [Fintype I] [DecidableEq ι] in
theorem answer_smul (z : ℂ) (X : Potentials m s t) : answer R x (z • X) = z • answer R x X := by
  have l : ∀ i, left R x (z • X) i = z • left R x X i := fun i => by
    simp only [left, Prod.smul_fst, Prod.smul_snd, Pi.smul_apply, mulVec_smul, ← smul_add]
  have r : ∀ i, right R x (z • X) i = z • right R x X i := fun i => by
    simp only [right, l, Prod.smul_snd, Pi.smul_apply, mulVec_smul, ← smul_add]
  refine Prod.ext (funext fun i => ?_) (funext fun i => ?_)
  · simp only [answer, r, Prod.smul_fst, Pi.smul_apply, mulVec_smul, smul_add]
  · simp only [answer, l, Prod.smul_snd, Pi.smul_apply, mulVec_smul, smul_add]

omit [Fintype I] [DecidableEq I] [∀ v, DecidableEq (m v)] [DecidableEq ι] in
theorem inner_sum (a b d : EuclideanSpace ℂ ((Σ i, m (s i)) ⊕ (Σ i, m (t i)))) : (inner ℂ (a + b) d : ℂ).re = (inner ℂ a d : ℂ).re + (inner ℂ b d : ℂ).re ∧ (inner ℂ d (a + b) : ℂ).re = (inner ℂ d a : ℂ).re + (inner ℂ d b : ℂ).re := by
  rw [inner_add_left, inner_add_right, Complex.add_re, Complex.add_re]; exact ⟨rfl, rfl⟩

omit [Fintype I] [DecidableEq I] [∀ v, DecidableEq (m v)] [DecidableEq ι] in
theorem inner_real (r : ℝ) (a d : EuclideanSpace ℂ ((Σ i, m (s i)) ⊕ (Σ i, m (t i)))) : (inner ℂ ((r : ℂ) • a) d : ℂ).re = r * (inner ℂ a d : ℂ).re ∧ (inner ℂ d ((r : ℂ) • a) : ℂ).re = r * (inner ℂ d a : ℂ).re := by
  rw [inner_smul_left, inner_smul_right, Complex.conj_ofReal, Complex.re_ofReal_mul, Complex.re_ofReal_mul]; exact ⟨rfl, rfl⟩

omit [DecidableEq ι] in
theorem form_addl (X Y Z : Potentials m s t) : form R c x (X + Y) Z = form R c x X Z + form R c x Y Z := by
  have e : (X + Y) - homog (ones m) R x (X + Y) = (X - homog (ones m) R x X) + (Y - homog (ones m) R x Y) := by rw [map_add]; abel
  have e1 : ∑ v, (star (belief x (X + Y) v) ⬝ᵥ loadPot (answer R x Z) v).re = ∑ v, (star (belief x X v) ⬝ᵥ loadPot (answer R x Z) v).re + ∑ v, (star (belief x Y v) ⬝ᵥ loadPot (answer R x Z) v).re := by
    rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun v _ => by rw [belief_add, star_add, add_dotProduct, Complex.add_re]
  rw [form, form, form, e, map_add, (inner_sum _ _ _).1, e1]; ring

omit [DecidableEq ι] in
theorem form_addr (X Y Z : Potentials m s t) : form R c x X (Y + Z) = form R c x X Y + form R c x X Z := by
  have e1 : ∑ v, (star (belief x X v) ⬝ᵥ loadPot (answer R x (Y + Z)) v).re = ∑ v, (star (belief x X v) ⬝ᵥ loadPot (answer R x Y) v).re + ∑ v, (star (belief x X v) ⬝ᵥ loadPot (answer R x Z) v).re := by
    rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun v _ => by rw [answer_add, loadPot_add, dotProduct_add, Complex.add_re]
  rw [form, form, form, map_add, (inner_sum _ _ _).2, e1]; ring

omit [DecidableEq ι] in
theorem form_smull (r : ℝ) (X Z : Potentials m s t) : form R c x ((r : ℂ) • X) Z = r * form R c x X Z := by
  have e : (r : ℂ) • X - homog (ones m) R x ((r : ℂ) • X) = (r : ℂ) • (X - homog (ones m) R x X) := by rw [map_smul, smul_sub]
  have e1 : ∑ v, (star (belief x ((r : ℂ) • X) v) ⬝ᵥ loadPot (answer R x Z) v).re = r * ∑ v, (star (belief x X v) ⬝ᵥ loadPot (answer R x Z) v).re := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun v _ => by rw [belief_smul, star_smul, smul_dotProduct, Complex.star_def, Complex.conj_ofReal, smul_eq_mul, Complex.re_ofReal_mul]
  rw [form, form, e, map_smul, (inner_real _ _ _).1, e1]; ring

omit [DecidableEq ι] in
theorem form_smulr (r : ℝ) (X Z : Potentials m s t) : form R c x X ((r : ℂ) • Z) = r * form R c x X Z := by
  have e1 : ∑ v, (star (belief x X v) ⬝ᵥ loadPot (answer R x ((r : ℂ) • Z)) v).re = r * ∑ v, (star (belief x X v) ⬝ᵥ loadPot (answer R x Z) v).re := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun v _ => by rw [answer_smul, loadPot_smul, dotProduct_smul, smul_eq_mul, Complex.re_ofReal_mul]
  rw [form, form, map_smul, (inner_real _ _ _).2, e1]; ring

/-- Two linear maps, the second of them injective: the first is bounded by the second. -/
theorem compare {E H : Type*} [NormedAddCommGroup E] [NormedSpace ℂ E] [FiniteDimensional ℂ E] [NormedAddCommGroup H] [NormedSpace ℂ H] (Φ T : E →ₗ[ℂ] H) (inj : ∀ v, T v = 0 → v = 0) : ∃ C : ℝ, 0 ≤ C ∧ ∀ v, ‖Φ v‖ ≤ C * ‖T v‖ := by
  obtain ⟨L, -, hL⟩ := T.exists_antilipschitzWith (LinearMap.ker_eq_bot'.2 inj)
  have hL' : ∀ v, ‖v‖ ≤ L * ‖T v‖ := fun v => by have := hL.le_mul_dist v 0; rwa [map_zero, dist_zero_right, dist_zero_right] at this
  obtain ⟨C, C0, hC⟩ : ∃ C : ℝ, 0 ≤ C ∧ ∀ v, ‖Φ v‖ ≤ C * ‖v‖ := ⟨_, norm_nonneg (LinearMap.toContinuousLinearMap Φ), (LinearMap.toContinuousLinearMap Φ).le_opNorm⟩
  exact ⟨C * L, mul_nonneg C0 L.2, fun v => (hC v).trans ((mul_le_mul_of_nonneg_left (hL' v) C0).trans_eq (mul_assoc _ _ _).symm)⟩

omit [DecidableEq ι] in
/-- The potentials are bounded by what one step changes. -/
theorem Settled.step_large (h : Settled R x) (h0 : 0 ≤ x) (hc0 : ∀ i, 0 < c i) (hJ : (whole s t (ones m) R).PosDef) : ∃ C : ℝ, 0 ≤ C ∧ ∀ V, ‖scaled c V‖ ≤ C * ‖scaled c (V - homog (ones m) R x V)‖ := by
  obtain ⟨C, C0, hC⟩ := compare (scaled c) ((scaled c).comp (LinearMap.id - homog (ones m) R x)) fun V hV => by
    have h1 := scaled_inj hc0 (V - homog (ones m) R x V) hV
    obtain ⟨ν, -, hu⟩ := FisherLoopy.potential_exists h.fixed h0 h.pos (VectorLoop.det_unit hJ) 0
    exact (hu V (sub_eq_zero.1 h1).symm).trans (hu 0 (map_zero (homog (ones m) R x))).symm
  refine ⟨C, C0, fun V => ?_⟩
  have hC := hC V
  rwa [show ((scaled c).comp (LinearMap.id - homog (ones m) R x)) V = scaled c (V - homog (ones m) R x V) from rfl] at hC

omit [DecidableEq ι] in
theorem Steady.gap (h : Steady R x) (h0 : 0 ≤ x) (hc0 : ∀ i, 0 < c i) (hJ : (whole s t (ones m) R).PosDef) : ∃ C : ℝ, 0 < C ∧ ∀ V, ‖scaled c V‖ ^ 2 ≤ C * form R c x V (V - homog (ones m) R x V) := by
  obtain ⟨C, C0, hC⟩ := h.step_large h0 hc0 hJ
  refine ⟨C ^ 2 * (5 / 3) + 1, by positivity, fun V => ?_⟩
  have hC := hC V
  have h2 : 0 ≤ rf (whole s t (ones m) R) (fun z => belief x V z.1 z.2) (fun z => belief x V z.1 z.2) := hJ.posSemidef.re_dotProduct_nonneg _
  obtain ⟨T, hT⟩ : ∃ T, T = scaled c (V - homog (ones m) R x V) := ⟨_, rfl⟩
  have h3 : (inner ℂ T T : ℂ).re = ‖T‖ ^ 2 := by rw [inner_self_eq_norm_sq_to_K]; norm_cast
  have h1 : 3 / 5 * ‖T‖ ^ 2 ≤ form R c x V (V - homog (ones m) R x V) := by rw [form, h.first, ← hT, h3]; linarith
  rw [← hT] at hC
  have h4 := pow_le_pow_left₀ (norm_nonneg _) hC 2
  rw [mul_pow] at h4
  have h5 := mul_le_mul_of_nonneg_left h1 (sq_nonneg C)
  have h6 : 0 ≤ ‖T‖ ^ 2 := sq_nonneg _
  linarith

/-- What the sweep has when only its size is known. -/
theorem crude (hc0 : ∀ i, 0 < c i) {p : I → ℝ} (pp : ∀ v, 0 < p v) (hC : ∀ v, Nonempty (m v) → around s t c v ≤ 16 / 5 * p v) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (hb : Lows s t x p) :
    Splits (scaled c) (pick (m := m) (s := s) (t := t)) (homog (ones m) R x) (-(11 / 5)) := by
  have sq : ∀ v : Potentials m s t, ‖scaled c v‖ ^ 2 = ∑ a, ‖scaled c (pick a v)‖ ^ 2 := fun v => by
    simp only [scaled_sq hc0, size_pick, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr]
    rw [size, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => add_div _ _ _
  have bd : ∀ (V : Potentials m s t) (U : ι ⊕ ι → Potentials m s t), (∀ a b, ‖scaled c (pick b (U a))‖ ≤ ‖scaled c (pick b V)‖) → ∑ a, ‖scaled c (pick a (homog (ones m) R x (U a)))‖ ^ 2 ≤ (16 / 5) ^ 2 * ‖scaled c V‖ ^ 2 := fun V U hU => by
    simp only [scaled_sq hc0]; exact bounded hc0 pp hC hR hb V U fun a b => by rw [← scaled_sq hc0, ← scaled_sq hc0]; exact pow_le_pow_left₀ (norm_nonneg _) (hU a b) 2
  have sw : ∀ V, ‖scaled c (homog (ones m) R x V)‖ ≤ 16 / 5 * ‖scaled c V‖ := fun V => by
    have h1 := bd V (fun _ => V) fun _ _ => le_rfl
    rw [← sq, ← mul_pow] at h1
    exact le_of_sq_le_sq h1 (by positivity)
  refine ⟨pick_sum, pick_same, pick_other, sq, fun v => ?_, bd⟩
  obtain ⟨T, hT⟩ : ∃ T, T = scaled c v := ⟨_, rfl⟩
  obtain ⟨U, hU⟩ : ∃ U, U = scaled c (homog (ones m) R x v) := ⟨_, rfl⟩
  have h0 := sw v
  rw [map_sub, ← hT, ← hU, inner_sub_right, RCLike.re_to_complex, Complex.sub_re]
  rw [← hT, ← hU] at h0
  have h1 := (abs_le.1 ((Complex.abs_re_le_norm _).trans (norm_inner_le_norm (𝕜 := ℂ) T U))).2
  have h2 := mul_le_mul_of_nonneg_left h0 (norm_nonneg T)
  have h3 : (inner ℂ T T : ℂ).re = ‖T‖ ^ 2 := by rw [inner_self_eq_norm_sq_to_K]; norm_cast
  rw [h3]; linarith

omit [DecidableEq ι] in
/-- The form is an energy of the sweep. -/
theorem Steady.energy (h : Steady R x) (h0 : 0 ≤ x) (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 1 / 8) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (hM : (mixed s t R c).PosDef)
    (hC : ∀ v, Nonempty (m v) → around s t c v ≤ 16 / 5 * (7 / 10))
    (hA : ∀ V, ‖scaled c (homog (ones m) R x V)‖ ≤ 16 / 5 * ‖scaled c V‖) : Energy (scaled c) (homog (ones m) R x) (form R c x) (7 / 100) (642 / 100) where
  addl := form_addl
  addr := form_addr
  smull := form_smull
  smulr := form_smulr
  symm := h.symm (whole_pos hc0 hR hM).isHermitian
  lower := h.lower hc0 hc hR hM.posSemidef
  upper := h.upper hc0 hc hR hC hA
  gap := h.gap h0 hc0 (whole_pos hc0 hR hM)

theorem around_eighth {I ι : Type*} [DecidableEq I] [Fintype ι] {s t : ι → I} {c : ι → ℝ} (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 1 / 8) {v : I}
    (h : around s t (fun i => c i * (1 / 2 + c i)) v < 1) : around s t c v ≤ 2 ∧ around s t (fun i => c i ^ 2) v ≤ 1 / 5 := by
  have e : around s t (fun i => c i * (1 / 2 + c i)) v = 1 / 2 * around s t c v + around s t (fun j => c j ^ 2) v := by
    simp only [around, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by split_ifs <;> ring
  have h1 : around s t (fun j => c j ^ 2) v ≤ 1 / 8 * around s t c v := by
    simp only [around, Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    have : c i ^ 2 ≤ 1 / 8 * c i := by rw [sq]; exact mul_le_mul_of_nonneg_right (hc i) (hc0 i).le
    split_ifs <;> linarith
  have h2 : 0 ≤ around s t (fun j => c j ^ 2) v := Finset.sum_nonneg fun i _ => by split_ifs <;> positivity
  rw [e] at h
  constructor <;> linarith

/-- **From an energy to the convergence**: with an energy of the sweep, every damping up to `θ` is small enough for single updates. -/
theorem from_energy (hc0 : ∀ i, 0 < c i) (hJ : (whole s t (ones m) R).PosDef) (a1 : Tendsto (fun k => (next (ones m) R)^[k] 0) atTop (𝓝 x)) (a2 : next (ones m) R x = x) (a3 : 0 ≤ x) (a4 : ∀ v, (ones m v - load x v).PosDef)
    {g : Potentials m s t → Potentials m s t → ℝ} {a G κ θ : ℝ} (ha : 0 ≤ a) (hS : Splits (scaled c) (pick (m := m) (s := s) (t := t)) (homog (ones m) R x) κ) (hE : Energy (scaled c) (homog (ones m) R x) g a G) (hθ : θ ≤ 1 / 50)
    (hb : 16 / 5 * G < (2 / θ - 1) * a) :
    ∃ W : Potentials m s t → ℝ, (∀ V, V ≠ 0 → 0 < W V) ∧ ∀ h : ∀ v, m v → ℂ, ∃ (ν : Potentials m s t) (μ : ∀ v, m v → ℂ),
      (whole s t (ones m) R *ᵥ fun z => μ z.1 z.2) = (fun z => h z.1 z.2) ∧ ∀ η : ℝ, 0 < η → η ≤ θ →
        (∀ j : ℕ → ι ⊕ ι, Rounds j → ∀ κ, Tendsto (singles (ones m) R h η j (0, κ)) atTop (𝓝 (x, ν)) ∧
          ∀ v, Tendsto (fun τ => mean (ones m) h (singles (ones m) R h η j (0, κ) τ).1 (singles (ones m) R h η j (0, κ) τ).2 v) atTop (𝓝 (μ v))) ∧
        ∃ q : ℝ, 0 ≤ q ∧ q < 1 ∧ ∀ j : ℕ → ι ⊕ ι, Rounds j → ∀ κ k, W ((singles (ones m) R h η j (x, κ) (k * Fintype.card (ι ⊕ ι))).2 - ν) ≤ q ^ k * W (κ - ν) := by
  refine ⟨fun V => g V (V - homog (ones m) R x V), fun V hV => ?_, fun h => ?_⟩
  · obtain ⟨C, C0, h1⟩ := hE.gap
    have h2 : 0 < ‖scaled c V‖ := norm_pos_iff.2 fun h2 => hV (scaled_inj hc0 V h2)
    exact pos_of_mul_pos_right ((by positivity : 0 < ‖scaled c V‖ ^ 2).trans_le (h1 V)) C0.le
  obtain ⟨ν, hν, -⟩ := FisherLoopy.potential_exists a2 a3 a4 (VectorLoop.det_unit hJ) h
  refine ⟨ν, mean (ones m) h x ν, exact_means a2 a3 a4 hν, fun η h3 h4 => ?_⟩
  have hη : 16 / 5 * G < (2 / η - 1) * a := lt_of_lt_of_le hb (mul_le_mul_of_nonneg_right (sub_le_sub_right (div_le_div_of_nonneg_left (by norm_num) h3 h4) 1) ha)
  refine ⟨fun j hj κ => ?_, ?_⟩
  · have h5 : Tendsto (singles (ones m) R h η j (0, κ)) atTop (𝓝 (x, ν)) := from_rounds a2 a3 a4 a1 h3 hj.again (fun _ _ _ hδ hd he => from_image (scaled_inj hc0)
      (fun _ _ _ => hE.converge hS h3 hη (h4.trans hθ) hj) hδ hd he) hν κ
    exact ⟨h5, fun v => mean_tendsto a4 ((continuous_fst.tendsto _).comp h5) ((continuous_snd.tendsto _).comp h5) v⟩
  · obtain ⟨q, q0, q1, hq⟩ := hE.factor hS h3 ((h4.trans hθ).trans (by norm_num)) hη
    refine ⟨q, q0, q1, fun j hj κ k => ?_⟩
    induction k with
    | zero => rw [zero_mul, pow_zero, one_mul]; exact le_rfl
    | succ k ih =>
      have h6 := hq (fun i => j (k * Fintype.card (ι ⊕ ι) + i)) (hj k) (fun i => (singles (ones m) R h η j (x, κ) (k * Fintype.card (ι ⊕ ι) + i)).2 - ν) fun i _ => singles_step a2 hν η j κ _
      rw [add_zero] at h6
      rw [Nat.succ_mul, pow_succ']
      exact h6.trans ((mul_le_mul_of_nonneg_left ih q0).trans_eq (mul_assoc _ _ _).symm)

/-- **A damping of fixed size for single updates.** The matrix `R i` of the edge `i` has the bound `c i ≤ 1 / 8`, and `mixed s t R c` is positive definite, however close it is to a matrix that is not. Then every damping `η` up to `1 / 150`
is small enough for updates of one message at a time, in rounds of any order: the precisions from zero and the potentials from every start converge, and the means tend to the solution `μ` of `J μ = h`, where `J` is the joint precision.
At the limit of the precisions there is an energy `W`, the same for all dampings and orders, that every round makes smaller by a factor `q < 1` that does not depend on the order. -/
theorem fixed_damping [∀ v, Nonempty (m v)] (hst : ∀ i, s i ≠ t i) (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 1 / 8) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (hM : (mixed s t R c).PosDef) :
    (whole s t (ones m) R).PosDef ∧ ∃ x : Messages m s t, (∀ v, (ones m v - load x v).PosDef) ∧ ∃ W : Potentials m s t → ℝ, (∀ V, V ≠ 0 → 0 < W V) ∧ ∀ h : ∀ v, m v → ℂ, ∃ (ν : Potentials m s t) (μ : ∀ v, m v → ℂ),
      (whole s t (ones m) R *ᵥ fun z => μ z.1 z.2) = (fun z => h z.1 z.2) ∧ ∀ η : ℝ, 0 < η → η ≤ 1 / 150 →
        (∀ j : ℕ → ι ⊕ ι, Rounds j → ∀ κ, Tendsto (singles (ones m) R h η j (0, κ)) atTop (𝓝 (x, ν)) ∧
          ∀ v, Tendsto (fun τ => mean (ones m) h (singles (ones m) R h η j (0, κ) τ).1 (singles (ones m) R h η j (0, κ) τ).2 v) atTop (𝓝 (μ v))) ∧
        ∃ q : ℝ, 0 ≤ q ∧ q < 1 ∧ ∀ j : ℕ → ι ⊕ ι, Rounds j → ∀ κ k, W ((singles (ones m) R h η j (x, κ) (k * Fintype.card (ι ⊕ ι))).2 - ν) ≤ q ^ k * W (κ - ν) := by
  have hd := fun v => around_eighth hc0 hc (mixed_diag hst hM v)
  have hJ := whole_pos hc0 hR hM
  obtain ⟨x, a1, a2, a3, a4, hb, a6⟩ := cavities (m := m) (R := R) (p := 7 / 10)
      (r := 1 / 8) hc0 (by norm_num) hc (by norm_num) hR (fun i => by linarith [(hd (s i)).2, sq_nonneg (c i)]) (fun i => by linarith [(hd (t i)).2, sq_nonneg (c i)])
  have hx : Steady R x := by
    refine ⟨⟨a2, a4, fun i => (hb.start i).1, fun i => (hb.finish i).1⟩, hb, fun v => ?_⟩
    have h1 : load x v ≤ _ := sub_nonneg.1 (by have := load_nonneg (sub_nonneg.2 a6) v; rwa [load_sub] at this)
    rw [load_level] at h1
    have h2 : ((7 / 10 : ℝ) : ℂ) • (1 : Matrix (m v) (m v) ℂ) ≤ ones m v - ((1 / (7 / 10) * around s t (fun j => c j ^ 2) v : ℝ) : ℂ) • 1 := by
      have e : ones m v - ((1 / (7 / 10) * around s t (fun j => c j ^ 2) v : ℝ) : ℂ) • 1 - ((7 / 10 : ℝ) : ℂ) • (1 : Matrix (m v) (m v) ℂ) = ((1 - 1 / (7 / 10) * around s t (fun j => c j ^ 2) v -
          7 / 10 : ℝ) : ℂ) • 1 := by simp only [ones]; push_cast; module
      rw [le_iff, e]
      exact (smul_one_pos (by linarith [(hd v).2])).posSemidef
    exact h2.trans (sub_le_sub_left h1 _)
  have hC : ∀ v, Nonempty (m v) → around s t c v ≤ 16 / 5 * (7 / 10) := fun v _ => (hd v).1.trans (by norm_num)
  have hS := crude hc0 (p := fun _ => 7 / 10) (fun _ => by norm_num) hC hR hb.lows
  have hE := hx.energy a3 hc0 hc hR hM hC hS.sweep
  exact ⟨hJ, x, a4, from_energy hc0 hJ a1 a2 a3 a4 (by norm_num) hS hE (by norm_num) (by norm_num)⟩

end Lenticulum.FixedDamping
