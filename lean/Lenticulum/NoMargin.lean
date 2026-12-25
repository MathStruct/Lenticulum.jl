import Lenticulum.CoverSpectrum

/-!
# The limit of covers without a margin

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `CoverSpectrum.lean`. A model with a fixed point of Gaussian belief propagation, with or without a margin, and covers whose word traces vanish.
`Largest` says that a fixed point has the largest beliefs of all fixed points of the model; there is always one (`exists_largest`).

* `graph_few_small`: the share of the eigenvalues of the joint precision below `c` is small if `c` is small.
* `graph_cut_tendsto`: the covariances without the eigenvalues below `c` come as close as one likes to those of the largest fixed point, for small `c` and large covers.
* `graph_tail_limit`: the full covariances have this limit if the eigenvalues near and below zero contribute little in the mean.
* `graph_limit_largest`: that is so if the full covariances are bounded in the mean over the copies. So `graph_limit` holds without the condition on the squares of the words.
-/

open Matrix Filter Topology
open scoped ComplexOrder Kronecker

namespace Lenticulum.NoMargin

open SeveralLoops LoopWords GraphWords CoverLimit CoverSpectrum

/-! ### One Hermitian matrix -/

section One

variable {q : Type*} [Fintype q] [DecidableEq q] {A A' : Matrix q q ℂ}

/-- If one Hermitian matrix is a function of another one, so are its functions. -/
theorem apply_transfer (hA : A.IsHermitian) (hA' : A'.IsHermitian) {a : ℝ → ℝ} (h : A' = apply hA a) (f : ℝ → ℝ) : apply hA' f = apply hA fun x => f (a x) := by
  obtain ⟨P, hP⟩ : ∃ P, P = (vecs hA')ᴴ * vecs hA := ⟨_, rfl⟩
  have h1 : diagonal (fun i => ((hA'.eigenvalues i : ℝ) : ℂ)) * P = P * diagonal (fun i => ((a (hA.eigenvalues i) : ℝ) : ℂ)) := by
    have h2 : (vecs hA')ᴴ * apply hA' (fun x => x) = diagonal (fun i => ((hA'.eigenvalues i : ℝ) : ℂ)) * (vecs hA')ᴴ := by rw [apply, ← Matrix.mul_assoc, ← Matrix.mul_assoc, vecs_left, Matrix.one_mul]
    have h3 : apply hA a * vecs hA = vecs hA * diagonal (fun i => ((a (hA.eigenvalues i) : ℝ) : ℂ)) := by rw [apply, Matrix.mul_assoc, vecs_left, Matrix.mul_one]
    rw [apply_id] at h2
    rw [hP, ← Matrix.mul_assoc, ← h2, Matrix.mul_assoc, Matrix.mul_assoc, ← h3, ← h]
  have h2 : diagonal (fun i => ((f (hA'.eigenvalues i) : ℝ) : ℂ)) * P = P * diagonal (fun i => ((f (a (hA.eigenvalues i)) : ℝ) : ℂ)) := by
    ext i j
    have h3 := congrFun (congrFun h1 i) j
    rw [diagonal_mul, mul_diagonal] at h3 ⊢
    by_cases h0 : P i j = 0
    · rw [h0, mul_zero, zero_mul]
    · rw [mul_comm] at h3
      have h4 : hA'.eigenvalues i = a (hA.eigenvalues j) := by exact_mod_cast mul_left_cancel₀ h0 h3
      rw [h4, mul_comm]
  have h3 : (vecs hA')ᴴ = P * (vecs hA)ᴴ := by rw [hP, Matrix.mul_assoc, vecs_right, Matrix.mul_one]
  have h4 : vecs hA' * P = vecs hA := by rw [hP, ← Matrix.mul_assoc, vecs_right, Matrix.one_mul]
  rw [apply, h3, Matrix.mul_assoc, ← Matrix.mul_assoc _ P, h2, Matrix.mul_assoc, ← Matrix.mul_assoc, h4, ← Matrix.mul_assoc]; rfl

theorem apply_shift (hA : A.IsHermitian) (t : ℝ) : A - (t : ℂ) • 1 = apply hA fun x => x - t := by
  have h1 : apply hA (fun x => x - t) + (t : ℂ) • 1 = A := by
    have h2 : (t : ℂ) • (1 : Matrix q q ℂ) = apply hA fun _ => t := by
      have e : (diagonal fun _ => (t : ℂ) : Matrix q q ℂ) = (t : ℂ) • 1 := by rw [smul_one_eq_diagonal]
      rw [apply, e, Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul, vecs_right]
    rw [h2, apply_add]
    simp only [sub_add_cancel]
    exact apply_id hA
  exact (eq_sub_of_add_eq h1).symm

/-- The inverse of `x + e`, without what is far below zero. -/
noncomputable def reg (e x : ℝ) : ℝ := if x + e < e / 2 then 0 else (x + e)⁻¹

theorem reg_nonneg {e : ℝ} (he : 0 < e) (x : ℝ) : 0 ≤ reg e x := by
  rw [reg]; split_ifs with h
  · exact le_rfl
  · exact inv_nonneg.2 (by linarith)

theorem reg_le {e : ℝ} (he : 0 < e) (x : ℝ) : reg e x ≤ 2 / e := by
  rw [reg]; split_ifs with h
  · positivity
  · rw [show 2 / e = (e / 2)⁻¹ by rw [inv_div]]
    exact inv_anti₀ (by positivity) (not_lt.1 h)

theorem reg_of_pos {e x : ℝ} (he : 0 < e) (hx : 0 < x) : reg e x = (x + e)⁻¹ := by rw [reg, ite_eq_right (by linarith)]

theorem cut_shift (hA : A.IsHermitian) {e : ℝ} (hA' : (A - ((-e : ℝ) : ℂ) • 1).IsHermitian) : cut hA' (e / 2) = apply hA (reg e) := by
  rw [cut, apply_transfer hA hA' (apply_shift hA _)]
  simp only [sub_neg_eq_add]; rfl

theorem apply_sub (hA : A.IsHermitian) (f g : ℝ → ℝ) : apply hA f - apply hA g = apply hA fun x => f x - g x := by
  rw [sub_eq_iff_eq_add, apply_add]; simp only [sub_add_cancel]

/-- Few eigenvalues are small, if the regularised inverse has a bounded trace. -/
theorem low_le_reg (hA : A.IsHermitian) {e : ℝ} (he : 0 < e) : low hA e ≤ low hA (-(e / 2)) + 2 * e * ∑ x, reg e (hA.eigenvalues x) := by
  rw [low, low, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have h0 := mul_nonneg (by positivity : 0 ≤ 2 * e) (reg_nonneg he (hA.eigenvalues i))
  by_cases h1 : hA.eigenvalues i < -(e / 2)
  · rw [ite_eq_left h1, ite_eq_left (by linarith)]; linarith
  · rw [ite_eq_right h1]
    split_ifs with h2
    · rw [reg, ite_eq_right (by linarith), zero_add, ← div_eq_mul_inv, le_div_iff₀ (by linarith)]; linarith
    · linarith

/-- The cut inverse and the regularised one. -/
theorem cut_sub_reg_le {c e e₀ : ℝ} (hc : 0 < c) (he : 0 < e) (he₀ : e ≤ e₀) (x : ℝ) : |(if x < c then 0 else x⁻¹) - reg e x| ≤ e / c ^ 2 + (reg e x - reg e₀ x) + 2 / e₀ * if x < c then 1 else 0 := by
  have hp := he.trans_le he₀
  split_ifs with h
  · rw [zero_sub, abs_neg, abs_of_nonneg (reg_nonneg he x)]
    have h1 := reg_le hp x
    have : 0 ≤ e / c ^ 2 := by positivity
    linarith
  · push Not at h
    have hx := hc.trans_le h
    rw [reg_of_pos he hx, reg_of_pos hp hx]
    have h1 : (x + e₀)⁻¹ ≤ (x + e)⁻¹ := inv_anti₀ (by positivity) (by linarith)
    have h2 : x⁻¹ - (x + e)⁻¹ = e / (x * (x + e)) := by field_simp; ring
    have h3 : e / (x * (x + e)) ≤ e / c ^ 2 := div_le_div_of_nonneg_left he.le (by positivity) (by nlinarith)
    rw [h2, abs_of_nonneg (by positivity)]
    linarith

theorem inv_eq_apply (hA : A.IsHermitian) (hu : IsUnit A.det) : A⁻¹ = apply hA fun x => x⁻¹ := by
  rw [inv_eq_cut hA hu 0, cut, apply_add]
  exact apply_congr hA fun i => by split_ifs <;> simp

theorem lowSum_mono (hA : A.IsHermitian) {b c : ℝ} (h : b ≤ c) : lowSum hA b ≤ lowSum hA c := by
  refine Finset.sum_le_sum fun i _ => ?_
  by_cases h1 : hA.eigenvalues i < b
  · rw [ite_eq_left h1, ite_eq_left (h1.trans_le h)]
  · rw [ite_eq_right h1]; split_ifs <;> positivity

/-- The contribution of the small eigenvalues, from their number and the mean squares of the inverse. -/
theorem lowSum_le (hA : A.IsHermitian) (hu : IsUnit A.det) {a : ℝ} (ha : 0 < a) (c : ℝ) : lowSum hA c ≤ a * CoverLimit.sq A⁻¹ + a⁻¹ * low hA c := by
  have h1 : CoverLimit.sq A⁻¹ = ∑ i, (hA.eigenvalues i)⁻¹ ^ 2 := by
    have h2 := sq_apply hA fun x => x⁻¹
    rwa [← inv_eq_apply hA hu] at h2
  rw [h1, lowSum, low, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  split_ifs
  · rw [← abs_inv, mul_one, ← sq_abs]
    have h2 : 0 ≤ (a * |(hA.eigenvalues i)⁻¹| - 1) ^ 2 := sq_nonneg _
    have h3 : a * |(hA.eigenvalues i)⁻¹| ^ 2 + a⁻¹ = a⁻¹ * ((a * |(hA.eigenvalues i)⁻¹| - 1) ^ 2) + 2 * |(hA.eigenvalues i)⁻¹| := by field_simp; ring
    have h4 : 0 ≤ a⁻¹ * ((a * |(hA.eigenvalues i)⁻¹| - 1) ^ 2) := by positivity
    rw [h3]; linarith [abs_nonneg (hA.eigenvalues i)⁻¹]
  · rw [mul_zero, add_zero]; positivity

end One

/-! ### Covers -/

section Covers

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {n : Type*} [Fintype n] [DecidableEq n] {S G : Matrix n n ℂ} {R : ι → Matrix n n ℂ}

omit [Fintype ι] [DecidableEq ι] [Fintype n] [DecidableEq n] in
theorem average_sub {q : Type*} [Fintype q] (M N : Matrix (n × q) (n × q) ℂ) (i j : n) : average (M - N) i j = average M i j - average N i j := by
  simp only [average, Matrix.sub_apply, Finset.sum_sub_distrib]; ring

omit [DecidableEq ι] [Fintype ι] in
/-- The mean of a function over the eigenvalues, from the averages over the copies. -/
theorem mean_eq {q : Type*} [Fintype q] [DecidableEq q] {A : Matrix (n × q) (n × q) ℂ} (hA : A.IsHermitian) (f : ℝ → ℝ) : (Fintype.card q : ℝ)⁻¹ * ∑ x, f (hA.eigenvalues x) = ∑ i, (average (apply hA f) i i).re := by
  have h1 : (((Fintype.card q : ℝ)⁻¹ * ∑ x, f (hA.eigenvalues x) : ℝ) : ℂ) = ∑ i, average (apply hA f) i i := by
    have h2 : (apply hA f).trace = ∑ x, ((f (hA.eigenvalues x) : ℝ) : ℂ) := by rw [apply, trace_mul_comm, ← Matrix.mul_assoc, vecs_left, Matrix.one_mul, trace_diagonal]
    rw [trace, Fintype.sum_prod_type] at h2
    simp only [average, ← Finset.mul_sum]
    push_cast
    rw [← h2]; rfl
  rw [← Complex.re_sum, ← h1, Complex.ofReal_re]

/-- Diagonals `S + e k` with `e k → 0`, whose fixed points have summable squares, and whose covariances tend to `G`. -/
def Approached (S : Matrix n n ℂ) (R : ι → Matrix n n ℂ) (G : Matrix n n ℂ) : Prop := ∃ (e : ℕ → ℝ) (B : ℕ → Matrix n n ℂ), (∀ k, 0 < e k) ∧ Antitone e ∧ Tendsto e atTop (𝓝 0) ∧
  (∀ k, ∃ V V', Bouquet (S - ((-e k : ℝ) : ℂ) • 1) R V V' (B k) ∧ Squares (turn R V V')) ∧ ∀ i j, Tendsto (fun k => (B k)⁻¹ i j) atTop (𝓝 (G i j))

variable {p : ℕ → Type*} [∀ N, Fintype (p N)] [∀ N, DecidableEq (p N)] [∀ N, Nonempty (p N)] {U : ∀ N, ι → Matrix (p N) (p N) ℂ}

theorem reg_limit (hS : S.IsHermitian) (hR : Regular S R 0) (hU : ∀ N i, U N i ∈ unitaryGroup (p N) ℂ) (ht : Vanishing U) {e : ℝ} (he : 0 < e) {V V' : ι → Matrix n n ℂ} {B : Matrix n n ℂ}
    (h : Bouquet (S - ((-e : ℝ) : ℂ) • 1) R V V' B) (hq : Squares (turn R V V')) (i j : n) :
    Tendsto (fun N => average (apply (twisted_hermitian (R := R) hS (U N)) (reg e)) i j) atTop (𝓝 (B⁻¹ i j)) := by
  have hS' : (S - ((-e : ℝ) : ℂ) • 1).IsHermitian := by
    refine hS.sub ?_
    rw [IsHermitian, conjTranspose_smul, conjTranspose_one, Complex.star_def, Complex.conj_ofReal]
  have hR' : Regular (S - ((-e : ℝ) : ℂ) • 1) R e := fun t hte => by
    have h1 := hR (t - e) (by linarith)
    have e1 : S - ((-e : ℝ) : ℂ) • 1 - (t : ℂ) • 1 = S - ((t - e : ℝ) : ℂ) • 1 := by
      rw [sub_sub, ← add_smul, ← Complex.ofReal_add]; congr 3; ring
    rwa [e1]
  refine (cut_limit hS' hR' hU ht (half_pos he) (half_lt_self he) h hq i j).congr fun N => ?_
  have key : ∀ {M : Matrix (n × p N) (n × p N) ℂ} (hM : M.IsHermitian), M = twisted S R (U N) - ((-e : ℝ) : ℂ) • 1 → cut hM (e / 2) = apply (twisted_hermitian (R := R) hS (U N)) (reg e) := fun {M} hM h => by
    subst h; exact cut_shift _ hM
  rw [key _ (twisted_shift _ _)]

/-- What the approach gives for one of its diagonals, in the mean over the eigenvalues. -/
theorem mean_limit (hS : S.IsHermitian) (hR : Regular S R 0) (hU : ∀ N i, U N i ∈ unitaryGroup (p N) ℂ) (ht : Vanishing U) {e : ℝ} (he : 0 < e) {V V' : ι → Matrix n n ℂ} {B : Matrix n n ℂ}
    (h : Bouquet (S - ((-e : ℝ) : ℂ) • 1) R V V' B) (hq : Squares (turn R V V')) :
    Tendsto (fun N => (Fintype.card (p N) : ℝ)⁻¹ * ∑ x, reg e ((twisted_hermitian (R := R) hS (U N)).eigenvalues x)) atTop (𝓝 (∑ i, (B⁻¹ i i).re)) := by
  simp only [mean_eq]
  exact tendsto_finsetSum _ fun i _ => (Complex.continuous_re.tendsto _).comp (reg_limit hS hR hU ht he h hq i i)

/-- **Few eigenvalues are small**, without a margin: the share of those below `c` is as small as one likes for small `c`. The same `c` is good for all covers. -/
theorem few_small (hS : S.IsHermitian) (hR : Regular S R 0) (hG : Approached S R G) {η : ℝ} (hη : 0 < η) : ∃ c : ℝ, 0 < c ∧
    ∀ {p : ℕ → Type*} [∀ N, Fintype (p N)] [∀ N, DecidableEq (p N)] [∀ N, Nonempty (p N)] {U : ∀ N, ι → Matrix (p N) (p N) ℂ}, (∀ N i, U N i ∈ unitaryGroup (p N) ℂ) → Vanishing U →
      ∀ᶠ N in atTop, (Fintype.card (p N) : ℝ)⁻¹ * low (twisted_hermitian (R := R) hS (U N)) c ≤ η := by
  obtain ⟨e, B, he, -, he0, hB, hBG⟩ := hG
  obtain ⟨β, hβ⟩ : ∃ β, β = ∑ i, (G i i).re := ⟨_, rfl⟩
  have hb : Tendsto (fun k => ∑ i, ((B k)⁻¹ i i).re) atTop (𝓝 β) := by rw [hβ]; exact tendsto_finsetSum _ fun i _ => (Complex.continuous_re.tendsto _).comp (hBG i i)
  have h1 : 0 < η / (4 * (|β| + 1)) := by positivity
  obtain ⟨k, hk1, hk2⟩ := ((he0.eventually (gt_mem_nhds h1)).and (hb.eventually (gt_mem_nhds (show β < |β| + 1 by linarith [le_abs_self β])))).exists
  obtain ⟨V, V', h, hq⟩ := hB k
  refine ⟨e k, he k, fun {p} _ _ _ {U} hU ht => ?_⟩
  have hp : ∀ N, (0 : ℝ) < Fintype.card (p N) := fun N => by exact_mod_cast Fintype.card_pos
  filter_upwards [(mean_limit hS hR hU ht (he k) h hq).eventually (gt_mem_nhds hk2), (few_low hS hR hU ht (show -(e k / 2) < 0 by linarith [he k])).eventually (gt_mem_nhds (half_pos hη))] with N hN1 hN2
  have h2 := mul_le_mul_of_nonneg_left (low_le_reg (twisted_hermitian (R := R) hS (U N)) (he k)) (inv_nonneg.2 (hp N).le)
  have h3 : 2 * e k * ((Fintype.card (p N) : ℝ)⁻¹ * ∑ x, reg (e k) ((twisted_hermitian (R := R) hS (U N)).eigenvalues x)) ≤ 2 * e k * (|β| + 1) := mul_le_mul_of_nonneg_left hN1.le (by linarith [he k])
  have h4 : 2 * e k * (|β| + 1) ≤ η / 2 := by
    have := (lt_div_iff₀ (by positivity)).1 hk1
    linarith
  rw [mul_add, mul_left_comm] at h2
  linarith

/-- **The limit without the small eigenvalues, without a margin.** The same `c₀` is good for all covers and all entries. -/
theorem cut_tendsto (hS : S.IsHermitian) (hR : Regular S R 0) (hG : Approached S R G) {η : ℝ} (hη : 0 < η) : ∃ c₀ : ℝ, 0 < c₀ ∧ ∀ c, 0 < c → c ≤ c₀ →
    ∀ {p : ℕ → Type*} [∀ N, Fintype (p N)] [∀ N, DecidableEq (p N)] [∀ N, Nonempty (p N)] {U : ∀ N, ι → Matrix (p N) (p N) ℂ}, (∀ N i, U N i ∈ unitaryGroup (p N) ℂ) → Vanishing U →
      ∀ i j, ∀ᶠ N in atTop, ‖average (cut (twisted_hermitian (R := R) hS (U N)) c) i j - G i j‖ ≤ η := by
  have hG' := hG
  obtain ⟨e, B, he, hea, he0, hB, hBG⟩ := hG
  obtain ⟨β, hβ⟩ : ∃ β, β = ∑ i, (G i i).re := ⟨_, rfl⟩
  obtain ⟨b, hb'⟩ : ∃ b : ℕ → ℝ, b = fun k => ∑ i, ((B k)⁻¹ i i).re := ⟨_, rfl⟩
  have hb : Tendsto b atTop (𝓝 β) := by rw [hβ, hb']; exact tendsto_finsetSum _ fun i _ => (Complex.continuous_re.tendsto _).comp (hBG i i)
  obtain ⟨k₀, hk₀⟩ := eventually_atTop.1 (hb.eventually (Metric.ball_mem_nhds _ (by positivity : 0 < η / 16)))
  obtain ⟨c₀, hc₀, hc₀'⟩ := few_small hS hR hG' (by have := he k₀; positivity : 0 < η * e k₀ / 16)
  refine ⟨c₀, hc₀, fun c hc hcc {p} _ _ _ {U} hU ht i j => ?_⟩
  have hp : ∀ N, (0 : ℝ) < Fintype.card (p N) := fun N => by exact_mod_cast Fintype.card_pos
  have h1 : 0 < η / 8 * c ^ 2 / (Fintype.card n + 1) := by positivity
  obtain ⟨k, hk1, hk2, hk3⟩ := ((he0.eventually (gt_mem_nhds h1)).and (((hBG i j).eventually (Metric.ball_mem_nhds _ (by positivity : 0 < η / 8))).and (eventually_ge_atTop k₀))).exists
  obtain ⟨V, V', h, hq⟩ := hB k
  obtain ⟨V₀, V₀', h₀, hq₀⟩ := hB k₀
  have hm := (mean_limit hS hR hU ht (he k) h hq).sub (mean_limit hS hR hU ht (he k₀) h₀ hq₀)
  have h2 : ∑ i, ((B k)⁻¹ i i).re - ∑ i, ((B k₀)⁻¹ i i).re < η / 4 := by
    have a1 := hk₀ k hk3
    have a2 := hk₀ k₀ le_rfl
    change dist _ _ < _ at a1 a2
    rw [Real.dist_eq, hb'] at a1 a2
    have a3 := abs_lt.1 a1
    have a4 := abs_lt.1 a2
    linarith [a3.2, a4.1]
  filter_upwards [hc₀' hU ht, hm.eventually (gt_mem_nhds h2), (reg_limit hS hR hU ht (he k) h hq i j).eventually (Metric.ball_mem_nhds _ (by positivity : 0 < η / 8))] with N hN1 hN2 hN3
  obtain ⟨hJ, hJ'⟩ : ∃ hJ : (twisted S R (U N)).IsHermitian, hJ = twisted_hermitian (R := R) hS (U N) := ⟨_, rfl⟩
  rw [← hJ'] at hN1 hN2 hN3 ⊢
  have h3 : ‖average (cut hJ c) i j - average (apply hJ (reg (e k))) i j‖ ≤ 5 * η / 8 := by
    rw [← average_sub, cut, apply_sub]
    refine (average_apply_le hJ _ i j).trans ?_
    have h4 := mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun x (_ : x ∈ Finset.univ) => cut_sub_reg_le hc (he k) (hea hk3) (hJ.eigenvalues x)) (inv_nonneg.2 (hp N).le)
    refine h4.trans ?_
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, mul_add, mul_add, mul_sub, Finset.sum_const, Finset.card_univ, Fintype.card_prod, nsmul_eq_mul]
    have h5 : (Fintype.card (p N) : ℝ)⁻¹ * (((Fintype.card n * Fintype.card (p N) : ℕ) : ℝ) * (e k / c ^ 2)) ≤ η / 8 := by
      have h6 : (Fintype.card (p N) : ℝ)⁻¹ * (((Fintype.card n * Fintype.card (p N) : ℕ) : ℝ) * (e k / c ^ 2)) = Fintype.card n * e k / c ^ 2 := by
        have := (hp N).ne'
        push_cast; field_simp
      rw [h6, div_le_iff₀ (by positivity)]
      have h7 := (lt_div_iff₀ (by positivity)).1 hk1
      nlinarith [he k]
    have h6 : (Fintype.card (p N) : ℝ)⁻¹ * (2 / e k₀ * low hJ c) ≤ η / 8 := by
      have h7 := (mul_le_mul_of_nonneg_left (low_mono hJ hcc) (inv_nonneg.2 (hp N).le)).trans hN1
      rw [mul_left_comm]
      refine (mul_le_mul_of_nonneg_left h7 (by have := he k₀; positivity)).trans (le_of_eq ?_)
      have := (he k₀).ne'
      field_simp; ring
    rw [low] at h6
    linarith
  change dist _ _ < _ at hN3 hk2
  rw [dist_eq_norm] at hN3 hk2
  calc _ = ‖(average (cut hJ c) i j - average (apply hJ (reg (e k))) i j) + ((average (apply hJ (reg (e k))) i j - (B k)⁻¹ i j) + ((B k)⁻¹ i j - G i j))‖ := by congr 1; ring
    _ ≤ _ := (norm_add_le _ _).trans (add_le_add_right (norm_add_le _ _) _)
    _ ≤ η := by linarith

/-- **The full covariances have the limit if the small eigenvalues contribute little in the mean.** -/
theorem tail_limit (hS : S.IsHermitian) (hR : Regular S R 0) (hG : Approached S R G) (hU : ∀ N i, U N i ∈ unitaryGroup (p N) ℂ) (ht : Vanishing U) (hu : ∀ᶠ N in atTop, IsUnit (twisted S R (U N)).det)
    (hl : ∀ η : ℝ, 0 < η → ∃ c : ℝ, 0 < c ∧ ∀ᶠ N in atTop, (Fintype.card (p N) : ℝ)⁻¹ * lowSum (twisted_hermitian (R := R) hS (U N)) c ≤ η) (i j : n) :
    Tendsto (fun N => average (twisted S R (U N))⁻¹ i j) atTop (𝓝 (G i j)) := by
  rw [Metric.tendsto_nhds]
  intro ε hε
  obtain ⟨c₀, hc₀, h1⟩ := cut_tendsto hS hR hG (by positivity : 0 < ε / 3)
  obtain ⟨c₁, hc₁, h2⟩ := hl (ε / 3) (by positivity)
  filter_upwards [hu, h1 (min c₀ c₁) (lt_min hc₀ hc₁) (min_le_left _ _) hU ht i j, h2] with N hN1 hN2 hN3
  obtain ⟨hJ, hJ'⟩ : ∃ hJ : (twisted S R (U N)).IsHermitian, hJ = twisted_hermitian (R := R) hS (U N) := ⟨_, rfl⟩
  rw [← hJ'] at hN2 hN3
  have h3 : ‖average (apply hJ fun x => if x < min c₀ c₁ then x⁻¹ else 0) i j‖ ≤ ε / 3 := by
    refine (average_apply_le hJ _ i j).trans (le_trans (mul_le_mul_of_nonneg_left (le_trans (le_of_eq ?_) (lowSum_mono hJ (min_le_right c₀ c₁))) (by positivity)) hN3)
    rw [lowSum]
    refine Finset.sum_congr rfl fun x _ => ?_
    split_ifs
    · exact abs_inv _
    · exact abs_zero
  have h4 : average (twisted S R (U N))⁻¹ i j = average (cut hJ (min c₀ c₁)) i j + average (apply hJ fun x => if x < min c₀ c₁ then x⁻¹ else 0) i j := by
    rw [inv_eq_cut hJ hN1 (min c₀ c₁)]
    simp only [average, Matrix.add_apply, Finset.sum_add_distrib]; ring
  rw [dist_eq_norm, h4, add_sub_right_comm]
  refine (norm_add_le _ _).trans_lt ?_
  linarith

/-- **Bounded mean squares are enough.** -/
theorem bounded_limit (hS : S.IsHermitian) (hR : Regular S R 0) (hG : Approached S R G) (hU : ∀ N i, U N i ∈ unitaryGroup (p N) ℂ) (ht : Vanishing U) {C : ℝ}
    (hC : ∀ᶠ N in atTop, IsUnit (twisted S R (U N)).det ∧ ∑ x, ∑ y, ‖(twisted S R (U N))⁻¹ x y‖ ^ 2 ≤ C * Fintype.card (p N)) (i j : n) :
    Tendsto (fun N => average (twisted S R (U N))⁻¹ i j) atTop (𝓝 (G i j)) := by
  have hp : ∀ N, (0 : ℝ) < Fintype.card (p N) := fun N => by exact_mod_cast Fintype.card_pos
  refine tail_limit hS hR hG hU ht (hC.mono fun _ h => h.1) (fun η hη => ?_) i j
  obtain ⟨a, ha⟩ : ∃ a, a = η / (2 * (|C| + 1)) := ⟨_, rfl⟩
  have ha0 : 0 < a := by rw [ha]; positivity
  obtain ⟨c, hc, h1⟩ := few_small hS hR hG (by positivity : 0 < a * (η / 2))
  refine ⟨c, hc, ?_⟩
  filter_upwards [hC, h1 hU ht] with N hN1 hN2
  have h2 := mul_le_mul_of_nonneg_left (lowSum_le (twisted_hermitian (R := R) hS (U N)) hN1.1 ha0 c) (inv_nonneg.2 (hp N).le)
  have h3 : (Fintype.card (p N) : ℝ)⁻¹ * CoverLimit.sq (twisted S R (U N))⁻¹ ≤ |C| + 1 := by
    rw [inv_mul_le_iff₀ (hp N), mul_comm]
    exact hN1.2.trans (mul_le_mul_of_nonneg_right (by linarith [le_abs_self C]) (hp N).le)
  have h4 : a * ((Fintype.card (p N) : ℝ)⁻¹ * CoverLimit.sq (twisted S R (U N))⁻¹) ≤ η / 2 := by
    refine (mul_le_mul_of_nonneg_left h3 ha0.le).trans (le_of_eq ?_)
    have : |C| + 1 ≠ 0 := by positivity
    rw [ha]; field_simp
  have h5 : a⁻¹ * ((Fintype.card (p N) : ℝ)⁻¹ * low (twisted_hermitian (R := R) hS (U N)) c) ≤ η / 2 := by rwa [inv_mul_le_iff₀ ha0]
  rw [mul_add, mul_left_comm, mul_left_comm _ a⁻¹] at h2
  linarith

end Covers

/-! ### Graphs -/

section Graph

open Margin GraphExistence
open scoped MatrixOrder

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I}
  {S : ∀ v, Matrix (m v) (m v) ℂ} {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {V : ∀ i, Matrix (m (t i)) (m (t i)) ℂ} {V' : ∀ i, Matrix (m (s i)) (m (s i)) ℂ} {B : ∀ v, Matrix (m v) (m v) ℂ}

/-- The fixed point has the largest beliefs of all fixed points of the model. -/
def Largest (S : ∀ v, Matrix (m v) (m v) ℂ) (s t : ι → I) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (B : ∀ v, Matrix (m v) (m v) ℂ) : Prop := ∀ V₂ V₂' B₂, GraphFixed S s t R V₂ V₂' B₂ → ∀ v, B₂ v ≤ B v

omit [Fintype I] [DecidableEq ι] [∀ v, DecidableEq (m v)] in
theorem load_mono {x y : Messages m s t} (h : x ≤ y) (v : I) : load x v ≤ load y v := by
  have := load_nonneg (sub_nonneg.2 h) v
  rw [load_sub] at this
  exact sub_nonneg.1 this

omit [Fintype I] [DecidableEq ι] in
/-- **Every model with a fixed point has a largest one.** -/
theorem exists_largest (h : ∃ V V' B, GraphFixed S s t R V V' B) : ∃ V V' B, GraphFixed S s t R V V' B ∧ Largest S s t R B := by
  obtain ⟨y, hy⟩ := exists_fixed_iff.1 h
  obtain ⟨x, _, h1, h2, h3, h4⟩ := messages_converge hy
  refine ⟨_, _, _, fixed_of_messages h1 h2 h3, fun V₂ V₂' B₂ h₂ v => ?_⟩
  obtain ⟨z, z1, z2, z3, -⟩ := messages_of_fixed h₂
  have hz : Upper S R z := ⟨z2, fun v => by have := h₂.pos v; rw [z3] at this; exact this, z1.le⟩
  rw [z3]
  exact sub_le_sub_left (load_mono (h4 z hz) v) _

omit [Fintype I] [DecidableEq ι] in
/-- The diagonal blocks of a model with a fixed point are Hermitian. -/
theorem diagonal_hermitian (h : GraphFixed S s t R V V' B) (v : I) : (S v).IsHermitian := by
  obtain ⟨x, _, h2, h3, -⟩ := messages_of_fixed h
  have h4 : S v = B v + load x v := by rw [h3, Pi.sub_apply, sub_add_cancel]
  rw [h4]
  exact (h.pos v).1.add (nonneg_iff_posSemidef.1 (load_nonneg h2 v)).1

omit [Fintype I] [DecidableEq ι] in
/-- A certificate stays one for a larger diagonal. -/
theorem upper_mono {S' : ∀ v, Matrix (m v) (m v) ℂ} (hS : ∀ v, S v ≤ S' v) {y : Messages m s t} (h : Upper S R y) : Upper S' R y := by
  have hc := cavity_pos h.nonneg h.pos
  refine ⟨h.nonneg, fun v => posDef_of_le (h.pos v) (sub_le_sub_right (hS v) _), le_trans ?_ h.next_le⟩
  refine ⟨fun i => conj_inv_le (hc i).2 (add_le_add_left (sub_le_sub_right (hS _) _) _) _, fun i => ?_⟩
  have := conj_inv_le (hc i).1 (add_le_add_left (sub_le_sub_right (hS _) _) _ : atStart S y i ≤ atStart S' y i) (R i)ᴴ
  rwa [conjTranspose_conjTranspose] at this

/-- **The largest fixed point is approached from larger diagonals**, whose squares can be summed. -/
theorem approached (hf : GraphFixed S s t R V V' B) (hl : Largest S s t R B) : Approached (blockDiagonal' S) (join s t R) (blockDiagonal' B)⁻¹ := by
  obtain ⟨e, he⟩ : ∃ e : ℕ → ℝ, e = fun k : ℕ => 1 / ((k : ℝ) + 1) := ⟨_, rfl⟩
  have he0 : ∀ k, 0 < e k := fun k => by rw [he]; positivity
  have hea : Antitone e := fun a b hab => by
    have h1 : (a : ℝ) ≤ b := by exact_mod_cast hab
    rw [he]; exact one_div_le_one_div_of_le (by positivity) (by linarith)
  have heT : Tendsto e atTop (𝓝 0) := by rw [he]; exact tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)
  obtain ⟨T, hT⟩ : ∃ T : ℕ → ∀ v, Matrix (m v) (m v) ℂ, T = fun k v => S v - ((-e k : ℝ) : ℂ) • 1 := ⟨_, rfl⟩
  have hx : ∀ k, ∃ x : Messages m s t, next (T k) R x = x ∧ 0 ≤ x ∧ (∀ v, (T k v - load x v).PosDef) ∧ (∀ z, Upper (T k) R z → x ≤ z) ∧ Squares (steps s t R (atEnd (T k) x) (atStart (T k) x) (T k - load x)) := fun k => by
    refine least_of_margin (he0 k) ?_
    have e1 : (fun v => T k v - ((e k : ℝ) : ℂ) • 1) = S := by
      funext v; rw [hT]; simp
    rw [e1]; exact ⟨V, V', B, hf⟩
  choose x h1 h2 h3 h4 h5 using hx
  obtain ⟨z, z1, z2, z3, -⟩ := messages_of_fixed hf
  have hz : Upper S R z := ⟨z2, fun v => by have := hf.pos v; rw [z3] at this; exact this, z1.le⟩
  have hTm : ∀ {a b : ℝ}, a ≤ b → ∀ v, S v - ((-a : ℝ) : ℂ) • 1 ≤ S v - ((-b : ℝ) : ℂ) • 1 := fun {a b} hab v => sub_le_sub_left (SmallCouplings.smul_mono (by linarith)) _
  have hxz : ∀ k, x k ≤ z := fun k => h4 k z (upper_mono (fun v => by have := hTm (he0 k).le v; rw [hT]; simpa using this) hz)
  have hxm : ∀ k, x k ≤ x (k + 1) := fun k => h4 k _ (upper_mono (fun v => by rw [hT]; exact hTm (hea (Nat.le_succ k)) v) ⟨h2 (k + 1), h3 (k + 1), (h1 (k + 1)).le⟩)
  have a1 : ∀ i, ∃ K, Tendsto (fun k => (x k).1 i) atTop (𝓝 K) := fun i => exists_limit (fun k => (h2 k).1 i) (fun k => (hxm k).1 i) fun k => (hxz k).1 i
  have a2 : ∀ i, ∃ K, Tendsto (fun k => (x k).2 i) atTop (𝓝 K) := fun i => exists_limit (fun k => (h2 k).2 i) (fun k => (hxm k).2 i) fun k => (hxz k).2 i
  choose y₁ hy₁ using a1
  choose y₂ hy₂ using a2
  obtain ⟨y, hy⟩ : ∃ y : Messages m s t, y = (y₁, y₂) := ⟨_, rfl⟩
  have hxy : Tendsto x atTop (𝓝 y) := by rw [hy]; exact (tendsto_pi_nhds.2 hy₁).prodMk_nhds (tendsto_pi_nhds.2 hy₂)
  have hy0 : 0 ≤ y := by rw [hy]; exact ⟨fun i => ge_of_tendsto' (hy₁ i) fun k => (h2 k).1 i, fun i => ge_of_tendsto' (hy₂ i) fun k => (h2 k).2 i⟩
  have hyz : y ≤ z := by rw [hy]; exact ⟨fun i => le_of_tendsto' (hy₁ i) fun k => (hxz k).1 i, fun i => le_of_tendsto' (hy₂ i) fun k => (hxz k).2 i⟩
  have hyp := belief_pos hz.pos hyz
  have hTT : ∀ v, Tendsto (fun k => T k v) atTop (𝓝 (S v)) := fun v => by
    rw [hT]
    have b1 : Tendsto (fun k => ((-e k : ℝ) : ℂ)) atTop (𝓝 0) := by
      have b2 := (Complex.continuous_ofReal.tendsto _).comp heT.neg
      rwa [neg_zero, Complex.ofReal_zero] at b2
    simpa using (tendsto_const_nhds (x := S v)).sub (b1.smul_const (1 : Matrix (m v) (m v) ℂ))
  have hBT : ∀ v, Tendsto (fun k => T k v - load (x k) v) atTop (𝓝 (S v - load y v)) := fun v => (hTT v).sub (((continuous_load v).tendsto y).comp hxy)
  have hyn : next S R y = y := by
    refine tendsto_nhds_unique ?_ hxy
    have b1 : ∀ i, Tendsto (fun k => (atEnd (T k) (x k) i)⁻¹) atTop (𝓝 (atEnd S y i)⁻¹) := fun i =>
      (inv_continuousAt (cavity_pos hy0 hyp i).2).tendsto.comp ((hBT (t i)).add (by rw [hy]; exact hy₂ i))
    have b2 : ∀ i, Tendsto (fun k => (atStart (T k) (x k) i)⁻¹) atTop (𝓝 (atStart S y i)⁻¹) := fun i =>
      (inv_continuousAt (cavity_pos hy0 hyp i).1).tendsto.comp ((hBT (s i)).add (by rw [hy]; exact hy₁ i))
    have b3 : Tendsto (fun k => next (T k) R (x k)) atTop (𝓝 (next S R y)) :=
      (tendsto_pi_nhds.2 fun i => ((continuous_conj (R i) (R i)ᴴ).tendsto _).comp (b1 i)).prodMk_nhds (tendsto_pi_nhds.2 fun i => ((continuous_conj (R i)ᴴ (R i)).tendsto _).comp (b2 i))
    exact b3.congr h1
  have hBy : ∀ v, S v - load y v = B v := fun v => by
    refine le_antisymm (hl _ _ _ (fixed_of_messages hyn hy0 hyp) v) ?_
    rw [z3]; exact sub_le_sub_left (load_mono hyz v) _
  refine ⟨e, fun k => blockDiagonal' (T k - load (x k)), he0, hea, heT, fun k => ?_, ?_⟩
  · have b1 := (fixed_of_messages (h1 k) (h2 k) (h3 k)).bouquet
    have b2 : blockDiagonal' (T k) = blockDiagonal' S - ((-e k : ℝ) : ℂ) • 1 := by rw [hT]; exact block_shift S _
    rw [b2] at b1
    exact ⟨_, _, b1, h5 k⟩
  · rintro ⟨u, i⟩ ⟨v, j⟩
    have b1 : ∀ k, (blockDiagonal' (T k - load (x k)))⁻¹ = blockDiagonal' fun v => (T k v - load (x k) v)⁻¹ := fun k => block_inv (h3 k)
    simp only [b1]
    rw [block_inv hf.pos]
    by_cases huv : u = v
    · subst huv
      simp only [blockDiagonal'_apply_eq]
      have b2 := (inv_continuousAt (hyp u)).tendsto.comp (hBT u)
      rw [hBy] at b2
      exact ((continuous_apply j).tendsto _).comp (((continuous_apply i).tendsto _).comp b2)
    · simp only [blockDiagonal'_apply_ne _ _ _ huv]
      exact tendsto_const_nhds

theorem regular_zero (h : GraphFixed S s t R V V' B) : Regular (blockDiagonal' S) (join s t R) 0 := by
  refine regular_of_margin ⟨V, V', B, ?_⟩
  have e : (fun v => S v - ((0 : ℝ) : ℂ) • 1) = S := by funext v; simp
  rwa [e]

variable {p : ℕ → Type*} [∀ N, Fintype (p N)] [∀ N, DecidableEq (p N)] [∀ N, Nonempty (p N)] {U : ∀ N, ι → Matrix (p N) (p N) ℂ}

/-- **Few eigenvalues are small**, for every model with a fixed point and all covers with vanishing traces. -/
theorem graph_few_small (hf : GraphFixed S s t R V V' B) {η : ℝ} (hη : 0 < η) : ∃ c : ℝ, 0 < c ∧
    ∀ {p : ℕ → Type*} [∀ N, Fintype (p N)] [∀ N, DecidableEq (p N)] [∀ N, Nonempty (p N)] {U : ∀ N, ι → Matrix (p N) (p N) ℂ}, (∀ N i, U N i ∈ unitaryGroup (p N) ℂ) → Vanishing U →
      ∀ᶠ N in atTop, (Fintype.card (p N) : ℝ)⁻¹ * low (joint_hermitian (s := s) (t := t) (R := R) (diagonal_hermitian hf) (U N)) c ≤ η := by
  obtain ⟨V₁, V₁', B₁, h1, h2⟩ := exists_largest ⟨V, V', B, hf⟩
  exact few_small (block_hermitian (diagonal_hermitian hf)) (regular_zero hf) (approached h1 h2) hη

/-- **The limit without the small eigenvalues**, for every model with a fixed point and all covers with vanishing traces: it is the covariance of the largest fixed point. -/
theorem graph_cut_tendsto (hf : GraphFixed S s t R V V' B) (hl : Largest S s t R B) {η : ℝ} (hη : 0 < η) : ∃ c₀ : ℝ, 0 < c₀ ∧ ∀ c, 0 < c → c ≤ c₀ →
    ∀ {p : ℕ → Type*} [∀ N, Fintype (p N)] [∀ N, DecidableEq (p N)] [∀ N, Nonempty (p N)] {U : ∀ N, ι → Matrix (p N) (p N) ℂ}, (∀ N i, U N i ∈ unitaryGroup (p N) ℂ) → Vanishing U →
      ∀ (v : I) (i j : m v), ∀ᶠ N in atTop, ‖average (cut (joint_hermitian (s := s) (t := t) (R := R) (diagonal_hermitian hf) (U N)) c) ⟨v, i⟩ ⟨v, j⟩ - (B v)⁻¹ i j‖ ≤ η := by
  obtain ⟨c₀, hc₀, h0⟩ := cut_tendsto (block_hermitian (diagonal_hermitian hf)) (regular_zero hf) (approached hf hl) hη
  refine ⟨c₀, hc₀, fun c hc hcc {p} _ _ _ {U} hU ht v i j => ?_⟩
  have h1 := h0 c hc hcc hU ht ⟨v, i⟩ ⟨v, j⟩
  rw [block_inv hf.pos, blockDiagonal'_apply_eq] at h1
  exact h1

/-- **The limit of the full covariances**, if the eigenvalues near and below zero contribute little in the mean over the copies. -/
theorem graph_tail_limit (hf : GraphFixed S s t R V V' B) (hl : Largest S s t R B) (hU : ∀ N i, U N i ∈ unitaryGroup (p N) ℂ) (ht : Vanishing U) (hu : ∀ᶠ N in atTop, IsUnit (joint S s t R (U N)).det)
    (hs : ∀ η : ℝ, 0 < η → ∃ c : ℝ, 0 < c ∧ ∀ᶠ N in atTop, (Fintype.card (p N) : ℝ)⁻¹ * lowSum (joint_hermitian (s := s) (t := t) (R := R) (diagonal_hermitian hf) (U N)) c ≤ η) (v : I) (i j : m v) :
    Tendsto (fun N => average (joint S s t R (U N))⁻¹ ⟨v, i⟩ ⟨v, j⟩) atTop (𝓝 ((B v)⁻¹ i j)) := by
  have h1 := tail_limit (block_hermitian (diagonal_hermitian hf)) (regular_zero hf) (approached hf hl) hU ht hu hs ⟨v, i⟩ ⟨v, j⟩
  rw [block_inv hf.pos, blockDiagonal'_apply_eq] at h1
  exact h1

/-- **The limit of covers for every model with a fixed point.** With vanishing traces and exact covariances that are bounded in the mean over the copies, their averages tend to the covariances of the largest fixed point. Neither a
margin nor a condition on the words is needed. -/
theorem graph_limit_largest (hf : GraphFixed S s t R V V' B) (hl : Largest S s t R B) (hU : ∀ N i, U N i ∈ unitaryGroup (p N) ℂ) (ht : Vanishing U) {C : ℝ}
    (hC : ∀ᶠ N in atTop, IsUnit (joint S s t R (U N)).det ∧ ∑ x, ∑ y, ‖(joint S s t R (U N))⁻¹ x y‖ ^ 2 ≤ C * Fintype.card (p N)) (v : I) (i j : m v) :
    Tendsto (fun N => average (joint S s t R (U N))⁻¹ ⟨v, i⟩ ⟨v, j⟩) atTop (𝓝 ((B v)⁻¹ i j)) := by
  have h1 := bounded_limit (block_hermitian (diagonal_hermitian hf)) (regular_zero hf) (approached hf hl) hU ht hC ⟨v, i⟩ ⟨v, j⟩
  rw [block_inv hf.pos, blockDiagonal'_apply_eq] at h1
  exact h1

end Graph

end Lenticulum.NoMargin
