import Lenticulum.FisherLoopy
import Mathlib.Analysis.Normed.Algebra.GelfandFormula
import Mathlib.Analysis.Normed.Module.FiniteDimension
import Mathlib.LinearAlgebra.Eigenspace.Minpoly

/-!
# When the means of Gaussian belief propagation converge

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `GraphMeans.lean`. The precision messages are at a fixed point; the messages for the potentials are then updated by an affine map.

* `powers_iff`: the powers of a linear map tend to zero if and only if all eigenvalues are smaller than one in absolute value.
* `means_iff`: the potentials converge from every start if and only if this holds for the linear part `homog`. `damped_converge`, `damped_re`: some damping makes them converge if and only if all eigenvalues have a real part below one.
* `next_msg`, `homog_msg`, `whole_pair`: scalar variables with one coupling for each pair. `precisions_converge`: a certificate for the convergence of the precisions from zero.
* `four`: four variables with a positive definite joint precision. The precisions converge, the potentials do not converge from every start, and with every small damping they do.
* `ten`: ten variables, the same, but the potentials do not converge from every start for any damping.
-/

open Matrix Filter Topology
open scoped ComplexOrder MatrixOrder ENNReal NNReal

namespace Lenticulum.MeanConvergence

open SeveralLoops LoopWords GraphWords GraphExistence GraphMeans

/-! ### Powers of a linear map -/

section Powers

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℂ E]

theorem pow_eigen {f : Module.End ℂ E} {z : ℂ} {v : E} (h : f v = z • v) (k : ℕ) : (f ^ k) v = z ^ k • v := by
  induction k with
  | zero => simp
  | succ k ih => rw [pow_succ', mul_apply_eq_comp, ih, map_smul, h, smul_smul, pow_succ]

theorem norm_lt_one {f : Module.End ℂ E} {z : ℂ} {v : E} (h : f v = z • v) (hv : v ≠ 0) (ht : Tendsto (fun k => (f ^ k) v) atTop (𝓝 0)) : ‖z‖ < 1 := by
  simp only [pow_eigen h] at ht
  have h1 := ht.norm
  simp only [norm_smul, norm_pow, norm_zero] at h1
  have h2 := h1.mul_const ‖v‖⁻¹
  simp only [mul_assoc, mul_inv_cancel₀ (norm_ne_zero_iff.2 hv), mul_one, zero_mul] at h2
  by_contra h3
  exact absurd (ge_of_tendsto' h2 fun k => one_le_pow₀ (not_lt.1 h3)) (by norm_num)

variable [FiniteDimensional ℂ E]

/-- **The powers of a linear map tend to zero** if and only if all its eigenvalues are smaller than one in absolute value. -/
theorem powers_iff (f : Module.End ℂ E) : (∀ v, Tendsto (fun k => (f ^ k) v) atTop (𝓝 0)) ↔ ∀ z, f.HasEigenvalue z → ‖z‖ < 1 := by
  constructor
  · intro h z hz
    obtain ⟨v, hv⟩ := hz.exists_hasEigenvector
    exact norm_lt_one hv.apply_eq_smul hv.2 (h v)
  · intro h v
    rcases subsingleton_or_nontrivial E with hE | hE
    · rw [Subsingleton.elim (fun k => (f ^ k) v) fun _ => 0]; exact tendsto_const_nhds
    have : CompleteSpace E := FiniteDimensional.completeSpace ℂ E
    obtain ⟨F, hF⟩ : ∃ F : E →L[ℂ] E, F = Module.End.toContinuousLinearMap E f := ⟨_, rfl⟩
    have hs : spectrum ℂ F = spectrum ℂ f := by rw [hF]; exact AlgEquiv.spectrum_eq (Module.End.toContinuousLinearMap E) f
    obtain ⟨z, hz, hr⟩ := spectrum.exists_eNorm_eq_spectralRadius F
    have h1 : ‖z‖ < 1 := h z (Module.End.hasEigenvalue_iff_mem_spectrum.2 (hs ▸ hz))
    obtain ⟨r, hr1, hr2⟩ := exists_between h1
    have hr0 : 0 ≤ r := (norm_nonneg z).trans hr1.le
    have h2 : ∀ᶠ k : ℕ in atTop, ‖F ^ k‖ ≤ r ^ k := by
      have h3 := spectrum.pow_norm_pow_one_div_tendsto_nhds_spectralRadius F
      rw [← hr] at h3
      have h4 : ((‖z‖₊ : ℝ≥0) : ℝ≥0∞) < ENNReal.ofReal r := by
        rw [← ENNReal.ofReal_coe_nnreal, coe_nnNorm]; exact (ENNReal.ofReal_lt_ofReal_iff_of_nonneg (norm_nonneg z)).2 hr1
      filter_upwards [h3.eventually (gt_mem_nhds h4), eventually_gt_atTop 0] with k hk hk0
      have h5 := (ENNReal.ofReal_lt_ofReal_iff_of_nonneg (by positivity)).1 hk
      calc ‖F ^ k‖ = (‖F ^ k‖ ^ (1 / k : ℝ)) ^ k := by rw [← Real.rpow_natCast, ← Real.rpow_mul (norm_nonneg _), one_div_mul_cancel (by positivity), Real.rpow_one]
        _ ≤ r ^ k := pow_le_pow_left₀ (by positivity) h5.le k
    have h3 : ∀ k, (f ^ k) v = (F ^ k) v := fun k => by rw [hF, ← map_pow]; rfl
    simp only [h3]
    refine squeeze_zero_norm' (a := fun k => r ^ k * ‖v‖) ?_ (by simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hr0 hr2).mul_const ‖v‖)
    filter_upwards [h2] with k hk
    exact ((F ^ k).le_opNorm v).trans (mul_le_mul_of_nonneg_right hk (norm_nonneg v))

/-- One damped step of an iteration `g`. -/
def damp (η : ℝ) (g : E → E) (v : E) : E := (1 - (η : ℂ)) • v + (η : ℂ) • g v

variable {g : E → E} {f : Module.End ℂ E} {p : E}

omit [FiniteDimensional ℂ E] in
theorem damp_iterate (hg : ∀ v, g v = p + f (v - p)) (η : ℝ) (v : E) (k : ℕ) : (damp η g)^[k] v = p + (((1 - (η : ℂ)) • 1 + (η : ℂ) • f : Module.End ℂ E) ^ k) (v - p) := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Function.iterate_succ_apply', ih, damp, hg, pow_succ', mul_apply_eq_comp, add_sub_cancel_left]
    generalize ((((1 - (η : ℂ)) • 1 + (η : ℂ) • f : Module.End ℂ E)) ^ k) (v - p) = w
    simp only [LinearMap.add_apply, LinearMap.smul_apply, one_apply_eq_self, smul_add]
    simp only [sub_smul, one_smul]
    abel

omit [FiniteDimensional ℂ E] in
theorem damp_iff (hg : ∀ v, g v = p + f (v - p)) (η : ℝ) : (∀ v, Tendsto (fun k => (damp η g)^[k] v) atTop (𝓝 p)) ↔ ∀ v, Tendsto (fun k => (((1 - (η : ℂ)) • 1 + (η : ℂ) • f : Module.End ℂ E) ^ k) v) atTop (𝓝 0) := by
  simp only [damp_iterate hg]
  constructor
  · intro h v
    have := (h (p + v)).sub_const p
    simpa using this
  · intro h v
    simpa using (h (v - p)).const_add p

omit [FiniteDimensional ℂ E] in
theorem damp_eigen {z : ℂ} {v : E} (h : f v = z • v) (η : ℝ) : ((1 - (η : ℂ)) • 1 + (η : ℂ) • f : Module.End ℂ E) v = (1 - η + η * z) • v := by
  simp only [LinearMap.add_apply, LinearMap.smul_apply, one_apply_eq_self, h, add_smul, smul_smul]

omit [FiniteDimensional ℂ E] in
/-- If a damped iteration converges from every start, all eigenvalues have a real part below one. -/
theorem damp_re (hg : ∀ v, g v = p + f (v - p)) {η : ℝ} (h0 : 0 < η) (h : ∀ v, Tendsto (fun k => (damp η g)^[k] v) atTop (𝓝 p)) {z : ℂ} {v : E} (hz : f v = z • v) (hv : v ≠ 0) : z.re < 1 := by
  have h1 := norm_lt_one (damp_eigen hz η) hv ((damp_iff hg η).1 h v)
  have h2 := (Complex.re_le_norm _).trans_lt h1
  simp only [Complex.add_re, Complex.sub_re, Complex.one_re, Complex.ofReal_re, Complex.mul_re, Complex.ofReal_im, zero_mul, sub_zero] at h2
  nlinarith

/-- If all eigenvalues have a real part below one, every small damping makes the iteration converge from every start. -/
theorem damp_converge (hg : ∀ v, g v = p + f (v - p)) (h : ∀ z, f.HasEigenvalue z → z.re < 1) : ∃ η₀ > 0, ∀ η : ℝ, 0 < η → η < η₀ → ∀ v, Tendsto (fun k => (damp η g)^[k] v) atTop (𝓝 p) := by
  have hfin : Set.Finite {z | f.HasEigenvalue z} := Module.End.finite_hasEigenvalue f
  have h1 : ∀ᶠ η : ℝ in 𝓝[>] 0, ∀ z ∈ {z | f.HasEigenvalue z}, η * ‖1 - z‖ ^ 2 < 2 * (1 - z.re) := by
    refine (eventually_all_finite hfin).2 fun z hz => ?_
    refine ((continuous_id.mul continuous_const).tendsto' (0 : ℝ) 0 (by simp)).mono_left nhdsWithin_le_nhds |>.eventually (gt_mem_nhds ?_)
    have := h z hz; linarith
  obtain ⟨η₀, h2, h3⟩ := mem_nhdsGT_iff_exists_Ioo_subset.1 h1
  refine ⟨η₀, h2, fun η h4 h5 => (damp_iff hg η).2 ((powers_iff _).2 fun w hw => ?_)⟩
  obtain ⟨v, hv⟩ := hw.exists_hasEigenvector
  have h6 := hv.apply_eq_smul
  have hη : (η : ℂ) ≠ 0 := by exact_mod_cast h4.ne'
  obtain ⟨z, hz⟩ : ∃ z, z = (w - (1 - η)) / η := ⟨_, rfl⟩
  have h7 : f v = z • v := by
    simp only [LinearMap.add_apply, LinearMap.smul_apply, one_apply_eq_self] at h6
    have h8 : (η : ℂ) • f v = (w - (1 - η)) • v := by rw [sub_smul w, ← h6]; abel
    rw [hz, div_eq_inv_mul, mul_smul, ← h8, smul_smul, inv_mul_cancel₀ hη, one_smul]
  have h9 := h3 ⟨h4, h5⟩ z (Module.End.hasEigenvalue_of_hasEigenvector ⟨Module.End.mem_eigenspace_iff.2 h7, hv.2⟩)
  have h10 : w = 1 - η * (1 - z) := by rw [hz]; field_simp; ring
  have h11 : ‖w‖ ^ 2 = 1 - η * (2 * (1 - z.re) - η * ‖1 - z‖ ^ 2) := by
    rw [h10, Complex.sq_norm, Complex.sq_norm, Complex.normSq_apply, Complex.normSq_apply]; simp; ring
  have h12 : ‖w‖ ^ 2 < 1 := by rw [h11]; nlinarith [mul_pos h4 (sub_pos.2 h9)]
  nlinarith [norm_nonneg w]

end Powers

/-! ### The potentials on a graph -/

section Graph

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type*} [Fintype ι] {s t : ι → I}

omit [Fintype I] [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] in
theorem loadPot_add (ν κ : Potentials m s t) (v : I) : loadPot (ν + κ) v = loadPot ν v + loadPot κ v := by
  simp only [loadPot, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Prod.fst_add, Prod.snd_add, Pi.add_apply, Pi.add_apply, Pi.single_add, Pi.single_add, Pi.add_apply, Pi.add_apply]; abel

omit [Fintype I] [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] in
theorem loadPot_smul (c : ℂ) (ν : Potentials m s t) (v : I) : loadPot (c • ν) v = c • loadPot ν v := by
  simp only [loadPot, Finset.smul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Prod.smul_fst, Prod.smul_snd, Pi.smul_apply, Pi.smul_apply, Pi.single_smul, Pi.single_smul, Pi.smul_apply, Pi.smul_apply, smul_add]

/-- The linear part of one step for the potentials: the step without data. -/
noncomputable def homog (S : ∀ v, Matrix (m v) (m v) ℂ) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (x : Messages m s t) : Module.End ℂ (Potentials m s t) where
  toFun := nextPot S R 0 x
  map_add' ν κ := by
    refine Prod.ext (funext fun i => ?_) (funext fun i => ?_)
    · simp only [nextPot, loadPot_add, Prod.fst_add, Prod.snd_add, Pi.add_apply, Pi.zero_apply, zero_add, ← neg_add, ← mulVec_add]; congr 2; abel
    · simp only [nextPot, loadPot_add, Prod.fst_add, Prod.snd_add, Pi.add_apply, Pi.zero_apply, zero_add, ← neg_add, ← mulVec_add]; congr 2; abel
  map_smul' c ν := by
    refine Prod.ext (funext fun i => ?_) (funext fun i => ?_)
    · simp only [nextPot, loadPot_smul, Prod.smul_fst, Prod.smul_snd, Pi.smul_apply, Pi.zero_apply, zero_add, ← smul_sub, mulVec_smul, RingHom.id_apply, smul_neg]
    · simp only [nextPot, loadPot_smul, Prod.smul_fst, Prod.smul_snd, Pi.smul_apply, Pi.zero_apply, zero_add, ← smul_sub, mulVec_smul, RingHom.id_apply, smul_neg]

variable {S : ∀ v, Matrix (m v) (m v) ℂ} {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {x : Messages m s t} {h : ∀ v, m v → ℂ} {ν : Potentials m s t}

omit [Fintype I] in
theorem nextPot_eq (hν : nextPot S R h x ν = ν) (κ : Potentials m s t) : nextPot S R h x κ = ν + homog S R x (κ - ν) := by
  have e : nextPot S R h x κ = nextPot S R h x ν + homog S R x (κ - ν) := by
    have h1 : ∀ κ, nextPot S R h x κ = nextPot S R h x 0 + homog S R x κ := fun κ => by
      have h0 : ∀ v, loadPot (0 : Potentials m s t) v = 0 := fun v => by simp [loadPot]
      refine Prod.ext (funext fun i => ?_) (funext fun i => ?_)
      · change _ = _ + (nextPot S R 0 x κ).1 i
        simp only [nextPot, h0, Prod.snd_zero, Pi.zero_apply, sub_zero, add_zero, zero_add, mulVec_add, neg_add]
      · change _ = _ + (nextPot S R 0 x κ).2 i
        simp only [nextPot, h0, Prod.fst_zero, Pi.zero_apply, sub_zero, add_zero, zero_add, mulVec_add, neg_add]
    rw [h1 κ, h1 ν, map_sub]; abel
  rw [e, hν]

omit [Fintype I] in
/-- **The potentials converge from every start if and only if all eigenvalues of the linear part are smaller than one in absolute value.** -/
theorem means_iff (hν : nextPot S R h x ν = ν) : (∀ κ, Tendsto (fun k => (nextPot S R h x)^[k] κ) atTop (𝓝 ν)) ↔ ∀ z, (homog S R x).HasEigenvalue z → ‖z‖ < 1 := by
  have e : damp 1 (nextPot S R h x) = nextPot S R h x := by funext κ; simp [damp]
  have h1 := damp_iff (nextPot_eq hν) 1
  rw [e] at h1
  rw [h1, ← powers_iff]
  simp

omit [Fintype I] in
/-- **Some damping makes the potentials converge from every start if and only if all eigenvalues have a real part below one.** Then every small damping does. -/
theorem damped_iff (hν : nextPot S R h x ν = ν) : ((∃ η₀ > 0, ∀ η : ℝ, 0 < η → η < η₀ → ∀ κ, Tendsto (fun k => (damp η (nextPot S R h x))^[k] κ) atTop (𝓝 ν)) ↔ ∀ z, (homog S R x).HasEigenvalue z → z.re < 1) ∧
    ((∃ η : ℝ, 0 < η ∧ ∀ κ, Tendsto (fun k => (damp η (nextPot S R h x))^[k] κ) atTop (𝓝 ν)) ↔ ∀ z, (homog S R x).HasEigenvalue z → z.re < 1) := by
  have h1 : ∀ η : ℝ, 0 < η → (∀ κ, Tendsto (fun k => (damp η (nextPot S R h x))^[k] κ) atTop (𝓝 ν)) → ∀ z, (homog S R x).HasEigenvalue z → z.re < 1 := fun η h0 h2 z hz => by
    obtain ⟨v, hv⟩ := hz.exists_hasEigenvector
    exact damp_re (nextPot_eq hν) h0 h2 hv.apply_eq_smul hv.2
  refine ⟨⟨fun ⟨η₀, h0, h2⟩ => h1 (η₀ / 2) (half_pos h0) (h2 _ (half_pos h0) (half_lt_self h0)), damp_converge (nextPot_eq hν)⟩, ⟨fun ⟨η, h0, h2⟩ => h1 η h0 h2, fun h2 => ?_⟩⟩
  obtain ⟨η₀, h0, h3⟩ := damp_converge (nextPot_eq hν) h2
  exact ⟨η₀ / 2, half_pos h0, h3 _ (half_pos h0) (half_lt_self h0)⟩

end Graph

/-! ### Scalar variables, one coupling for each pair -/

section Pairs

variable {I : Type*} [Fintype I] [LinearOrder I]

/-- The edges: one for each pair of variables. A pair with the coupling zero is a pair without a factor. -/
abbrev Edge (I : Type*) [LinearOrder I] := {p : I × I // p.1 < p.2}

abbrev src (i : Edge I) : I := i.1.1

abbrev dst (i : Edge I) : I := i.1.2

/-- A matrix with one entry. -/
def one (a : ℂ) : Matrix Unit Unit ℂ := .of fun _ _ => a

theorem one_inv (a : ℂ) : (one a)⁻¹ = one a⁻¹ := by
  ext i j; simp [one, Ring.inverse_eq_inv']

theorem one_mul_one (a b : ℂ) : one a * one b = one (a * b) := by ext i j; simp [one, Matrix.mul_apply]

theorem one_star (a : ℝ) : (one (a : ℂ))ᴴ = one a := by ext i j; simp [one, conjTranspose_apply]

theorem one_posDef {a : ℝ} (h : 0 < a) : (one (a : ℂ)).PosDef := by
  have e : one (a : ℂ) = (a : ℂ) • (1 : Matrix Unit Unit ℂ) := by ext i j; simp [one]
  rw [e]; exact PosDef.one.smul (by exact_mod_cast h)

theorem one_nonneg {a : ℝ} (h : 0 ≤ a) : 0 ≤ one (a : ℂ) := by
  have e : one (a : ℂ) = (a : ℂ) • (1 : Matrix Unit Unit ℂ) := by ext i j; simp [one]
  rw [e]; exact smul_nonneg (by exact_mod_cast h) (Matrix.nonneg_iff_posSemidef.2 PosSemidef.one)

variable (J : Matrix I I ℝ)

/-- The precisions of the variables. -/
def own (v : I) : Matrix Unit Unit ℂ := one (J v v)

/-- The couplings. -/
def coupling (i : Edge I) : Matrix Unit Unit ℂ := one (J (src i) (dst i))

/-- The precision messages `X u v` from `u` to `v`. -/
def msg (X : I → I → ℝ) : Messages (fun _ : I => Unit) src dst := (fun i => one (X (dst i) (src i)), fun i => one (X (src i) (dst i)))

/-- The potential messages `V u v` from `u` to `v`. -/
def pmsg (V : I → I → ℂ) : Potentials (fun _ : I => Unit) src dst := (fun i _ => V (dst i) (src i), fun i _ => V (src i) (dst i))

/-- The variables other than two given ones. -/
def others (u v : I) : Finset I := Finset.univ.filter fun w => w ≠ u ∧ w ≠ v

/-- The precision that `u` has without the message of `v`. -/
def cavity (X : I → I → ℝ) (u v : I) : ℝ := J u u - ∑ w ∈ others u v, X w u

/-- One step for the precisions. -/
noncomputable def stepX (X : I → I → ℝ) (u v : I) : ℝ := J u v ^ 2 / cavity J X u v

/-- One step for the potentials without data. -/
noncomputable def stepV (X : I → I → ℝ) (V : I → I → ℂ) (u v : I) : ℂ := -((J u v / cavity J X u v : ℝ) : ℂ) * ∑ w ∈ others u v, V w u

theorem pair_sum {N : Type*} [AddCommMonoid N] (G : I → N) (v : I) : (∑ i : Edge I, ((if src i = v then G (dst i) else 0) + if dst i = v then G (src i) else 0)) = ∑ w ∈ Finset.univ.filter fun w => w ≠ v, G w := by
  have h1 : (∑ i : Edge I, ((if src i = v then G (dst i) else 0) + if dst i = v then G (src i) else 0)) = ∑ p ∈ Finset.univ.filter fun p : I × I => p.1 < p.2, ((if p.1 = v then G p.2 else 0) + if p.2 = v then G p.1 else 0) :=
    (Finset.sum_subtype (Finset.univ.filter fun p : I × I => p.1 < p.2) (fun p => by simp) fun p : I × I => (if p.1 = v then G p.2 else 0) + if p.2 = v then G p.1 else 0).symm
  rw [h1, Finset.sum_filter, Fintype.sum_prod_type, Finset.sum_filter]
  have h2 : ∀ a b : I, (if a < b then ((if a = v then G b else 0) + if b = v then G a else 0) else 0) = (if a = v then (if v < b then G b else 0) else 0) + if b = v then (if a < v then G a else 0) else 0 := fun a b => by
    by_cases h3 : a = v <;> by_cases h4 : b = v <;> by_cases h5 : a < b <;> simp_all
  simp only [h2, Finset.sum_add_distrib]
  rw [Finset.sum_comm]
  simp only [Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun w _ => ?_
  rcases lt_trichotomy w v with h | h | h
  · simp [h, h.ne, h.not_gt]
  · simp [h]
  · simp [h, h.ne', h.not_gt]

theorem others_sum {N : Type*} [AddCommMonoid N] (G : I → N) {u v : I} (h : u ≠ v) : ∑ w ∈ Finset.univ.filter (fun w => w ≠ v), G w = G u + ∑ w ∈ others v u, G w := by
  have e : Finset.univ.filter (fun w => w ≠ v) = insert u (others v u) := by
    ext w; simp only [others, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert]
    by_cases hw : w = u
    · simp [hw, h]
    · simp [hw]
  rw [e, Finset.sum_insert (by simp [others])]

theorem load_msg (X : I → I → ℝ) (v : I) : load (msg X) v = one ((∑ w ∈ Finset.univ.filter fun w => w ≠ v, X w v : ℝ) : ℂ) := by
  rw [← pair_sum (fun w => X w v) v, load_eq]
  ext a b
  rw [Matrix.sum_apply]
  simp only [one, of_apply, Complex.ofReal_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [part, Matrix.add_apply, Complex.ofReal_add]
  congr 1
  · by_cases h : src i = v
    · subst h; simp [msg, one]
    · rw [Pi.single_eq_of_ne (Ne.symm h)]; simp [h]
  · by_cases h : dst i = v
    · subst h; simp [msg, one]
    · rw [Pi.single_eq_of_ne (Ne.symm h)]; simp [h]

theorem loadPot_pmsg (V : I → I → ℂ) (v : I) (a : Unit) : loadPot (pmsg V) v a = ∑ w ∈ Finset.univ.filter fun w => w ≠ v, V w v := by
  rw [← pair_sum (fun w => V w v) v, loadPot, Finset.sum_apply]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Pi.add_apply]
  congr 1
  · by_cases h : src i = v
    · subst h; simp [pmsg]
    · rw [Pi.single_eq_of_ne (Ne.symm h)]; simp [h]
  · by_cases h : dst i = v
    · subst h; simp [pmsg]
    · rw [Pi.single_eq_of_ne (Ne.symm h)]; simp [h]

theorem belief_msg (X : I → I → ℝ) (v : I) : own J v - load (msg X) v = one ((J v v - ∑ w ∈ Finset.univ.filter fun w => w ≠ v, X w v : ℝ) : ℂ) := by
  rw [load_msg]; ext a b; simp [own, one]

theorem start_msg (X : I → I → ℝ) (i : Edge I) : atStart (own J) (msg X) i = one (cavity J X (src i) (dst i)) := by
  rw [atStart, load_msg, others_sum (fun w => X w (src i)) (ne_of_gt i.2 : dst i ≠ src i)]
  ext a b; simp only [own, msg, one, cavity, Matrix.add_apply, Matrix.sub_apply, of_apply]; push_cast; ring

theorem end_msg (X : I → I → ℝ) (i : Edge I) : atEnd (own J) (msg X) i = one (cavity J X (dst i) (src i)) := by
  rw [atEnd, load_msg, others_sum (fun w => X w (dst i)) (ne_of_lt i.2 : src i ≠ dst i)]
  ext a b; simp only [own, msg, one, cavity, Matrix.add_apply, Matrix.sub_apply, of_apply]; push_cast; ring

variable {J}

/-- One step of belief propagation for the precisions, on scalars. -/
theorem next_msg (hJ : Jᵀ = J) (X : I → I → ℝ) : next (own J) (coupling J) (msg X) = msg (stepX J X) := by
  have hs : ∀ u v, J u v = J v u := fun u v => congrFun (congrFun hJ v) u
  refine Prod.ext (funext fun i => ?_) (funext fun i => ?_)
  · change coupling J i * (atEnd (own J) (msg X) i)⁻¹ * (coupling J i)ᴴ = one (stepX J X (dst i) (src i))
    rw [end_msg, coupling, one_star, one_inv, one_mul_one, one_mul_one, stepX, hs (dst i)]
    congr 1; push_cast; ring
  · change (coupling J i)ᴴ * (atStart (own J) (msg X) i)⁻¹ * coupling J i = one (stepX J X (src i) (dst i))
    rw [start_msg, coupling, one_star, one_inv, one_mul_one, one_mul_one, stepX]
    congr 1; push_cast; ring

/-- One step for the potentials without data, on scalars. -/
theorem homog_msg (hJ : Jᵀ = J) (X : I → I → ℝ) (V : I → I → ℂ) : homog (own J) (coupling J) (msg X) (pmsg V) = pmsg (stepV J X V) := by
  have hs : ∀ u v, J u v = J v u := fun u v => congrFun (congrFun hJ v) u
  refine Prod.ext (funext fun i => funext fun a => ?_) (funext fun i => funext fun a => ?_)
  · change (-((coupling J i * (atEnd (own J) (msg X) i)⁻¹) *ᵥ (0 + (loadPot (pmsg V) (dst i) - (pmsg V).2 i)))) a = stepV J X V (dst i) (src i)
    rw [end_msg, coupling, one_inv, one_mul_one, zero_add, stepV, hs (dst i)]
    simp only [Pi.neg_apply, mulVec, dotProduct, one, of_apply, Finset.univ_unique, Finset.sum_singleton, Pi.sub_apply, loadPot_pmsg]
    rw [others_sum (fun w => V w (dst i)) (ne_of_lt i.2 : src i ≠ dst i)]
    simp only [pmsg]; push_cast; ring
  · change (-(((coupling J i)ᴴ * (atStart (own J) (msg X) i)⁻¹) *ᵥ (0 + (loadPot (pmsg V) (src i) - (pmsg V).1 i)))) a = stepV J X V (src i) (dst i)
    rw [start_msg, coupling, one_star, one_inv, one_mul_one, zero_add, stepV]
    simp only [Pi.neg_apply, mulVec, dotProduct, one, of_apply, Finset.univ_unique, Finset.sum_singleton, Pi.sub_apply, loadPot_pmsg]
    rw [others_sum (fun w => V w (src i)) (ne_of_gt i.2 : dst i ≠ src i)]
    simp only [pmsg]; push_cast; ring

omit [Fintype I] in
theorem pmsg_congr {V V' : I → I → ℂ} (h : ∀ u v, u ≠ v → V u v = V' u v) : pmsg V = pmsg V' :=
  Prod.ext (funext fun i => funext fun _ => h _ _ (ne_of_gt i.2)) (funext fun i => funext fun _ => h _ _ (ne_of_lt i.2))

omit [Fintype I] in
theorem pmsg_injective {V V' : I → I → ℂ} (h : pmsg V = pmsg V') (u v : I) (huv : u ≠ v) : V u v = V' u v := by
  rcases lt_or_gt_of_ne huv with h1 | h1
  · exact congrFun (congrFun (congrArg Prod.snd h) ⟨(u, v), h1⟩) ()
  · exact congrFun (congrFun (congrArg Prod.fst h) ⟨(v, u), h1⟩) ()

omit [Fintype I] in
theorem pmsg_surjective (ν : Potentials (fun _ : I => Unit) src dst) : ∃ V, pmsg V = ν := by
  refine ⟨fun u v => if h : u < v then ν.2 ⟨(u, v), h⟩ () else if h : v < u then ν.1 ⟨(v, u), h⟩ () else 0, Prod.ext (funext fun i => funext fun _ => ?_) (funext fun i => funext fun _ => ?_)⟩
  · change (if h : dst i < src i then _ else if h : src i < dst i then _ else _) = _
    rw [dite_eq_right (lt_asymm i.2), dite_eq_left i.2]
  · change (if h : src i < dst i then _ else _) = _
    rw [dite_eq_left i.2]

/-- The joint precision of the graph is `J`. -/
theorem whole_pair (hJ : Jᵀ = J) : whole src dst (own J) (coupling J) = .of fun x y => (J x.1 y.1 : ℂ) := by
  have hs : ∀ u v, J u v = J v u := fun u v => congrFun (congrFun hJ v) u
  have hj : ∀ (i : Edge I) (u v : I), GraphWords.join (m := fun _ : I => Unit) src dst (coupling J) i ⟨u, ()⟩ ⟨v, ()⟩ = if src i = u ∧ dst i = v then (J u v : ℂ) else 0 := fun i u v => by
    by_cases h : src i = u ∧ dst i = v
    · obtain ⟨rfl, rfl⟩ := h
      rw [GraphWords.join, place_apply]; simp [coupling, one]
    · rw [GraphWords.join, FisherLoopy.place_ne _ (by
        rw [not_and_or] at h; exact h.imp Ne.symm Ne.symm)]; simp [h]
  ext ⟨u, ⟨⟩⟩ ⟨v, ⟨⟩⟩
  rw [whole, Matrix.add_apply, Matrix.sum_apply, of_apply]
  simp only [Matrix.add_apply, conjTranspose_apply, hj]
  by_cases h : u = v
  · subst h
    rw [Finset.sum_eq_zero fun i _ => ?_]
    · simp [blockDiagonal'_apply, own, one]
    · have h1 : ¬ (src i = u ∧ dst i = u) := fun h2 => (ne_of_lt i.2) (h2.1.trans h2.2.symm)
      simp [h1]
  · have h0 : blockDiagonal' (own J) ⟨u, ()⟩ ⟨v, ()⟩ = 0 := blockDiagonal'_apply_ne _ _ _ h
    rw [h0, zero_add]
    rcases lt_or_gt_of_ne h with h1 | h1
    · rw [Finset.sum_eq_single ⟨(u, v), h1⟩ (fun i _ hi => ?_) (by simp)]
      · simp [h, Ne.symm h]
      · have h2 : ¬ (src i = u ∧ dst i = v) := fun h3 => hi (Subtype.ext (Prod.ext h3.1 h3.2))
        have h4 : ¬ (src i = v ∧ dst i = u) := fun h3 => absurd (h3.1 ▸ h3.2 ▸ i.2 : v < u) (lt_asymm h1)
        simp [h2, h4]
    · rw [Finset.sum_eq_single ⟨(v, u), h1⟩ (fun i _ hi => ?_) (by simp)]
      · simp [h, Ne.symm h, hs v u]
      · have h2 : ¬ (src i = v ∧ dst i = u) := fun h3 => hi (Subtype.ext (Prod.ext h3.1 h3.2))
        have h4 : ¬ (src i = u ∧ dst i = v) := fun h3 => absurd (h3.1 ▸ h3.2 ▸ i.2 : u < v) (lt_asymm h1)
        simp [h2, h4]

/-- **A certificate for the convergence of the precisions from zero** to the fixed point `X`: weights `z` that the derivative of the step makes smaller. -/
theorem precisions_converge (hJ : Jᵀ = J) {X z : I → I → ℝ} {θ : ℝ} (hX : ∀ u v, u ≠ v → stepX J X u v = X u v) (h0 : ∀ u v, 0 ≤ X u v) (hc : ∀ u v, u ≠ v → 0 < cavity J X u v) (hz : ∀ u v, X u v ≤ z u v) (hθ : 0 ≤ θ) (hθ1 : θ < 1)
    (h : ∀ u v, u ≠ v → (J u v / cavity J X u v) ^ 2 * ∑ w ∈ others u v, z w u ≤ θ * z u v) : Tendsto (fun k => (next (own J) (coupling J))^[k] 0) atTop (𝓝 (msg X)) := by
  have h1 : ∀ k u v, u ≠ v → 0 ≤ (stepX J)^[k] 0 u v ∧ (stepX J)^[k] 0 u v ≤ X u v ∧ X u v - (stepX J)^[k] 0 u v ≤ θ ^ k * z u v := by
    intro k
    induction k with
    | zero => intro u v _; simpa using ⟨h0 u v, hz u v⟩
    | succ k ih =>
      intro u v huv
      rw [Function.iterate_succ_apply']
      generalize (stepX J)^[k] 0 = Y at ih
      have hw : ∀ w ∈ others u v, w ≠ u := fun w hw => (Finset.mem_filter.1 hw).2.1
      have a1 : cavity J X u v ≤ cavity J Y u v := sub_le_sub_left (Finset.sum_le_sum fun w hw' => (ih w u (hw w hw')).2.1) _
      have a2 := hc u v huv
      have a3 := a2.trans_le a1
      have a4 : cavity J Y u v - cavity J X u v ≤ θ ^ k * ∑ w ∈ others u v, z w u := by
        rw [cavity, cavity, sub_sub_sub_cancel_left, ← Finset.sum_sub_distrib, Finset.mul_sum]
        exact Finset.sum_le_sum fun w hw' => (ih w u (hw w hw')).2.2
      refine ⟨div_nonneg (sq_nonneg _) a3.le, ?_, ?_⟩
      · rw [← hX u v huv]; exact div_le_div_of_nonneg_left (sq_nonneg _) a2 a1
      · rw [← hX u v huv, stepX, stepX]
        have a5 : J u v ^ 2 / cavity J X u v - J u v ^ 2 / cavity J Y u v ≤ (J u v / cavity J X u v) ^ 2 * (cavity J Y u v - cavity J X u v) := by
          have e : (J u v / cavity J X u v) ^ 2 * (cavity J Y u v - cavity J X u v) - (J u v ^ 2 / cavity J X u v - J u v ^ 2 / cavity J Y u v) = J u v ^ 2 * (cavity J Y u v - cavity J X u v) ^ 2 / (cavity J X u v ^ 2 *
              cavity J Y u v) := by
            field_simp
          have : 0 ≤ J u v ^ 2 * (cavity J Y u v - cavity J X u v) ^ 2 / (cavity J X u v ^ 2 * cavity J Y u v) := by positivity
          linarith
        calc _ ≤ _ := a5
          _ ≤ (J u v / cavity J X u v) ^ 2 * (θ ^ k * ∑ w ∈ others u v, z w u) := mul_le_mul_of_nonneg_left a4 (sq_nonneg _)
          _ = θ ^ k * ((J u v / cavity J X u v) ^ 2 * ∑ w ∈ others u v, z w u) := by ring
          _ ≤ θ ^ k * (θ * z u v) := mul_le_mul_of_nonneg_left (h u v huv) (pow_nonneg hθ k)
          _ = θ ^ (k + 1) * z u v := by ring
  have h2 : ∀ k, (next (own J) (coupling J))^[k] 0 = msg ((stepX J)^[k] 0) := fun k => by
    induction k with
    | zero => refine Prod.ext (funext fun i => ?_) (funext fun i => ?_) <;> (ext a b; simp [msg, one])
    | succ k ih => rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ih, next_msg hJ]
  have h3 : ∀ u v, u ≠ v → Tendsto (fun k => (((stepX J)^[k] 0 u v : ℝ) : ℂ)) atTop (𝓝 (X u v : ℂ)) := fun u v huv => by
    refine (Complex.continuous_ofReal.tendsto _).comp ?_
    have h4 : Tendsto (fun k => X u v - θ ^ k * z u v) atTop (𝓝 (X u v)) := by simpa using ((tendsto_pow_atTop_nhds_zero_of_lt_one hθ hθ1).mul_const (z u v)).const_sub (X u v)
    exact tendsto_of_tendsto_of_tendsto_of_le_of_le h4 tendsto_const_nhds (fun k => by have := (h1 k u v huv).2.2; simp only; linarith) fun k => (h1 k u v huv).2.1
  simp only [h2]
  refine Tendsto.prodMk_nhds (tendsto_pi_nhds.2 fun i => tendsto_pi_nhds.2 fun _ => tendsto_pi_nhds.2 fun _ => h3 _ _ (ne_of_gt i.2)) (tendsto_pi_nhds.2 fun i => tendsto_pi_nhds.2 fun _ => tendsto_pi_nhds.2 fun _ => h3 _ _ (ne_of_lt i.2))

/-- **Exactly one fixed point of the potentials** for every data, at a fixed point `X` of the precisions with positive beliefs. -/
theorem potentials_unique (hJ : J.PosDef) {X : I → I → ℝ} (hX : ∀ u v, u ≠ v → stepX J X u v = X u v) (h0 : ∀ u v, 0 ≤ X u v) (hb : ∀ v, 0 < J v v - ∑ w ∈ Finset.univ.filter fun w => w ≠ v, X w v) :
    next (own J) (coupling J) (msg X) = msg X ∧ 0 ≤ msg X ∧ (∀ v, (own J v - load (msg X) v).PosDef) ∧ ∀ h, ∃! ν, nextPot (own J) (coupling J) h (msg X) ν = ν := by
  have hs : Jᵀ = J := by have := hJ.isHermitian; rwa [IsHermitian, conjTranspose_eq_transpose_of_trivial] at this
  have h1 : next (own J) (coupling J) (msg X) = msg X := by
    rw [next_msg hs]
    exact Prod.ext (funext fun i => congrArg (fun a : ℝ => one a) (hX _ _ (ne_of_gt i.2))) (funext fun i => congrArg (fun a : ℝ => one a) (hX _ _ (ne_of_lt i.2)))
  have h2 : 0 ≤ msg X := ⟨fun i => one_nonneg (h0 _ _), fun i => one_nonneg (h0 _ _)⟩
  have h3 : ∀ v, (own J v - load (msg X) v).PosDef := fun v => by rw [belief_msg]; exact one_posDef (hb v)
  refine ⟨h1, h2, h3, FisherLoopy.potential_exists h1 h2 h3 ?_⟩
  have e : whole src dst (own J) (coupling J) = (J.map (fun a : ℝ => (a : ℂ))).submatrix (Equiv.sigmaPUnit I) (Equiv.sigmaPUnit I) := by rw [whole_pair hs]; rfl
  have e2 : (J.map (fun a : ℝ => (a : ℂ))).det = ((J.det : ℝ) : ℂ) := (RingHom.map_det Complex.ofRealHom J).symm
  rw [e, det_submatrix_equiv_self, e2]
  exact isUnit_iff_ne_zero.2 (Complex.ofReal_ne_zero.2 hJ.det_pos.ne')

end Pairs

/-! ### Four variables: the means need damping -/

/-- Four variables, all coupled in the same way. -/
def J₄ : Matrix (Fin 4) (Fin 4) ℝ := .of fun u v => if u = v then 43 else 15

theorem others_four {N : Type*} [AddCommMonoid N] (c : N) {u v : Fin 4} (h : u ≠ v) : ∑ _w ∈ others u v, c = 2 • c := by
  have : ∀ u v : Fin 4, u ≠ v → (others u v).card = 2 := by decide
  rw [Finset.sum_const, this u v h]

theorem pos_four : J₄.PosDef := by
  refine PosDef.of_dotProduct_mulVec_pos (by ext u v; simp [J₄, eq_comm]) fun x hx => ?_
  have e : star x ⬝ᵥ J₄ *ᵥ x = 28 * ∑ u, x u ^ 2 + 15 * (∑ u, x u) ^ 2 := by
    simp [J₄, dotProduct, mulVec, Fin.sum_univ_four]; ring
  obtain ⟨u, hu⟩ := Function.ne_iff.1 hx
  have h1 : 0 < ∑ u, x u ^ 2 := Finset.sum_pos' (fun _ _ => sq_nonneg _) ⟨u, Finset.mem_univ u, by have : x u ≠ 0 := hu; positivity⟩
  rw [e]; positivity

/-- The eigenvalues of the sweep of four variables have a real part below one. -/
theorem four_re {z : ℂ} {V : Fin 4 → Fin 4 → ℂ} (h : ∀ u v, u ≠ v → -(3 / 5) * ∑ w ∈ others u v, V w u = z * V u v) (h0 : ∃ u v, u ≠ v ∧ V u v ≠ 0) : z.re < 1 := by
  by_contra hz
  rw [not_lt] at hz
  obtain ⟨N, hN⟩ : ∃ N : Fin 4 → ℂ, N = fun v => ∑ w ∈ Finset.univ.filter fun w => w ≠ v, V w v := ⟨_, rfl⟩
  have h1 : ∀ u v, u ≠ v → z * V u v = -(3 / 5) * (N u - V v u) := fun u v huv => by
    rw [← h u v huv, hN]; simp only; rw [others_sum (fun w => V w u) (Ne.symm huv), add_sub_cancel_left]
  have h2 : ∀ u v, u ≠ v → (z ^ 2 - 9 / 25) * V u v = -(3 / 5) * z * N u - 9 / 25 * N v := fun u v huv => by
    linear_combination z * h1 u v huv + (3 / 5) * h1 v u huv.symm
  have h3 : ∀ v, (z ^ 2 + 18 / 25 - 3 / 5 * z) * N v = -(3 / 5) * z * ∑ u, N u := fun v => by
    have h4 : (z ^ 2 - 9 / 25) * N v = ∑ u ∈ Finset.univ.filter fun u => u ≠ v, (-(3 / 5) * z * N u - 9 / 25 * N v) := by
      conv_lhs => rw [hN]
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun u hu => h2 u v (Finset.mem_filter.1 hu).2
    have h5 : ∑ u ∈ Finset.univ.filter (fun u => u ≠ v), N u = ∑ u, N u - N v := by
      rw [Finset.filter_ne' Finset.univ v, Finset.sum_erase_eq_sub (Finset.mem_univ v)]
    have h6 : (Finset.univ.filter fun u : Fin 4 => u ≠ v).card = 3 := (by decide : ∀ v : Fin 4, (Finset.univ.filter fun u : Fin 4 => u ≠ v).card = 3) v
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum, h5, Finset.sum_const, h6] at h4
    simp only [nsmul_eq_mul, Nat.cast_ofNat] at h4
    linear_combination h4
  have ne : ∀ a : ℝ, 0 ≤ a → z + a ≠ 0 := fun a ha h4 => by
    have := congrArg Complex.re h4; simp at this; linarith
  have h7 : ∑ u, N u = 0 := by
    have h8 : (z + (3 / 5 : ℝ)) * (z + (6 / 5 : ℝ)) * ∑ u, N u = 0 := by
      have h9 : ∑ v, (z ^ 2 + 18 / 25 - 3 / 5 * z) * N v = ∑ _v : Fin 4, -(3 / 5) * z * ∑ u, N u := Finset.sum_congr rfl fun v _ => h3 v
      rw [← Finset.mul_sum, Finset.sum_const, Finset.card_univ, Fintype.card_fin] at h9
      simp only [nsmul_eq_mul, Nat.cast_ofNat] at h9
      push_cast; linear_combination h9
    exact (mul_eq_zero.1 h8).resolve_left (mul_ne_zero (ne _ (by norm_num)) (ne _ (by norm_num)))
  have h8 : ∀ v, N v = 0 := fun v => by
    have h9 := h3 v
    rw [h7, mul_zero] at h9
    refine (mul_eq_zero.1 h9).resolve_left fun h10 => ?_
    have hr := congrArg Complex.re h10
    have hi := congrArg Complex.im h10
    simp [pow_two] at hr hi
    have h11 : z.im * (2 * z.re - 3 / 5) = 0 := by linarith
    rcases mul_eq_zero.1 h11 with h12 | h12
    · rw [h12] at hr; nlinarith
    · linarith
  obtain ⟨u, v, huv, hV⟩ := h0
  have h9 := h2 u v huv
  rw [h8, h8, mul_zero, mul_zero, sub_zero] at h9
  have h10 : (z - 3 / 5) * (z + (3 / 5 : ℝ)) = 0 := by push_cast; linear_combination (mul_eq_zero.1 h9).resolve_right hV
  have h11 := (mul_eq_zero.1 h10).resolve_right (ne _ (by norm_num))
  have := congrArg Complex.re h11; simp at this; linarith

/-- The precision messages of `J₄` are all `9`. -/
theorem fixed_four (u v : Fin 4) (h : u ≠ v) : cavity J₄ (fun _ _ => 9) u v = 25 ∧ stepX J₄ (fun _ _ => 9) u v = 9 := by
  have h1 : cavity J₄ (fun _ _ => 9) u v = 25 := by rw [cavity, others_four _ h]; simp [J₄]; norm_num
  exact ⟨h1, by rw [stepX, h1]; simp [J₄, h]; norm_num⟩

/-- **Four variables whose precisions converge and whose potentials need damping.** The joint precision `J₄` is positive definite. The precision messages converge from zero to a fixed point `x` with positive beliefs. For every
data `h` the messages for the
potentials have one fixed point. They do not converge to it from every start, and with every small damping they do. -/
theorem four : J₄.PosDef ∧ whole src dst (own J₄) (coupling J₄) = .of (fun x y => (J₄ x.1 y.1 : ℂ)) ∧ ∃ x : Messages (fun _ : Fin 4 => Unit) src dst, Tendsto (fun k => (next (own J₄) (coupling J₄))^[k] 0) atTop (𝓝 x) ∧
    next (own J₄) (coupling J₄) x = x ∧ 0 ≤ x ∧
    (∀ v, (own J₄ v - load x v).PosDef) ∧ ∀ h, ∃! ν, nextPot (own J₄) (coupling J₄) h x ν = ν ∧ (¬ ∀ κ, Tendsto (fun k => (nextPot (own J₄) (coupling J₄) h x)^[k] κ) atTop (𝓝 ν)) ∧
      ∃ η₀ > 0, ∀ η : ℝ, 0 < η → η < η₀ → ∀ κ, Tendsto (fun k => (damp η (nextPot (own J₄) (coupling J₄) h x))^[k] κ) atTop (𝓝 ν) := by
  have hs : J₄ᵀ = J₄ := by ext u v; simp [J₄, eq_comm]
  have hb : ∀ v : Fin 4, 0 < J₄ v v - ∑ w ∈ Finset.univ.filter fun w => w ≠ v, (9 : ℝ) := fun v => by
    have h6 : (Finset.univ.filter fun u : Fin 4 => u ≠ v).card = 3 := (by decide : ∀ v : Fin 4, (Finset.univ.filter fun u : Fin 4 => u ≠ v).card = 3) v
    rw [Finset.sum_const, h6]; simp [J₄]; norm_num
  obtain ⟨h1, h2, h3, h4⟩ := potentials_unique pos_four (X := fun _ _ => 9) (fun u v h => (fixed_four u v h).2) (fun _ _ => by norm_num) hb
  have hV : ∀ (V : Fin 4 → Fin 4 → ℂ) u v, u ≠ v → stepV J₄ (fun _ _ => 9) V u v = -(3 / 5) * ∑ w ∈ others u v, V w u := fun V u v h => by
    rw [stepV, (fixed_four u v h).1]; simp [J₄, h]; norm_num
  refine ⟨pos_four, whole_pair hs, msg fun _ _ => 9, ?_, h1, h2, h3, fun h => ?_⟩
  · refine precisions_converge hs (z := fun _ _ => 9) (θ := 18 / 25) (fun u v h => (fixed_four u v h).2) (fun _ _ => by norm_num) (fun u v h => by rw [(fixed_four u v h).1]; norm_num) (fun _ _ => le_rfl) (by norm_num) (by
      norm_num) fun u v h => ?_
    rw [(fixed_four u v h).1, others_four _ h]; simp [J₄, h]; norm_num
  · obtain ⟨ν, hν, hu⟩ := h4 h
    refine ⟨ν, ⟨hν, fun hc => ?_, (damped_iff hν).1.2 fun z hz => ?_⟩, fun κ hκ => hu κ hκ.1⟩
    · have h5 : homog (own J₄) (coupling J₄) (msg fun _ _ => 9) (pmsg fun _ _ => 1) = (-(6 / 5) : ℂ) • pmsg fun _ _ => 1 := by
        rw [homog_msg hs]
        refine (pmsg_congr (V' := fun _ _ => -(6 / 5)) fun u v h => ?_).trans ?_
        · rw [hV _ u v h, others_four _ h]; norm_num
        · refine Prod.ext (funext fun i => funext fun _ => ?_) (funext fun i => funext fun _ => ?_) <;> simp [pmsg]
      have h6 : (pmsg fun _ _ => 1 : Potentials (fun _ : Fin 4 => Unit) src dst) ≠ 0 := fun h7 => by
        have := congrFun (congrFun (congrArg Prod.snd h7) ⟨(0, 1), by decide⟩) (); simp [pmsg] at this
      have h7 := (means_iff hν).1 hc _ (Module.End.hasEigenvalue_of_hasEigenvector ⟨Module.End.mem_eigenspace_iff.2 h5, h6⟩)
      norm_num at h7
    · obtain ⟨w, hw⟩ := hz.exists_hasEigenvector
      obtain ⟨V, rfl⟩ := pmsg_surjective w
      have h5 : pmsg (stepV J₄ (fun _ _ => 9) V) = pmsg fun u v => z * V u v := by rw [← homog_msg hs]; exact hw.apply_eq_smul
      refine four_re (V := V) (fun u v h => by rw [← hV V u v h]; exact pmsg_injective h5 u v h) ?_
      by_contra h6
      push Not at h6
      exact hw.2 (pmsg_congr (V' := fun _ _ => 0) h6)

/-! ### Ten variables: no damping helps -/

/-- The partner of a variable: the pairs are `0, 1`, then `2, 3`, and so on. -/
def pt : Fin 10 → Fin 10 := ![1, 0, 3, 2, 5, 4, 7, 6, 9, 8]

/-- Ten variables. Partners are coupled with `1430`, all other pairs with `-784`. -/
def J₁₀ : Matrix (Fin 10) (Fin 10) ℝ := .of fun u v => if u = v then 4908 else if v = pt u then 1430 else -784

theorem others_ten {N : Type*} [AddCommMonoid N] (a b : N) {u v : Fin 10} (h : u ≠ v) : (∑ w ∈ others u v, if u = pt w then a else b) = if v = pt u then 8 • b else a + 7 • b := by
  have h1 : ∀ u v : Fin 10, u ≠ v → ((others u v).filter fun w => u = pt w).card = (if v = pt u then 0 else 1) ∧ ((others u v).filter fun w => ¬ u = pt w).card = if v = pt u then 8 else 7 := by decide
  rw [Finset.sum_ite, Finset.sum_const, Finset.sum_const, (h1 u v h).1, (h1 u v h).2]
  split_ifs <;> simp

theorem pos_ten : J₁₀.PosDef := by
  have hp : ∀ u, pt (pt u) = u := by decide
  have hn : ∀ u, pt u ≠ u := by decide
  refine PosDef.of_dotProduct_mulVec_pos (by
    have h1 : ∀ u v, v = pt u ↔ u = pt v := by decide
    ext u v; simp only [J₁₀, conjTranspose_apply, of_apply, star_trivial, h1 v u, eq_comm (a := v)]
    ) fun x hx => ?_
  obtain ⟨n, hn1⟩ : ∃ n, n = ∑ u, x u ^ 2 := ⟨_, rfl⟩
  obtain ⟨c, hc⟩ : ∃ c, c = ∑ u, x u * x (pt u) := ⟨_, rfl⟩
  have hσ : ∀ f : Fin 10 → ℝ, ∑ u, f (pt u) = ∑ u, f u := fun f => Equiv.sum_comp (Function.Involutive.toPerm pt hp) f
  have e1 : ∀ u v, J₁₀ u v = 5692 * (if u = v then 1 else 0) - 784 + 2214 * if v = pt u then 1 else 0 := fun u v => by
    simp only [J₁₀, of_apply]
    by_cases h1 : u = v
    · subst h1; simp [Ne.symm (hn u)]; norm_num
    · by_cases h2 : v = pt u
      · rw [ite_eq_right h1, ite_eq_left h2, ite_eq_right h1, ite_eq_left h2]; norm_num
      · rw [ite_eq_right h1, ite_eq_right h2, ite_eq_right h1, ite_eq_right h2]; norm_num
  have e2 : star x ⬝ᵥ J₁₀ *ᵥ x = 5692 * n - 784 * (∑ u, x u) ^ 2 + 2214 * c := by
    simp only [star_trivial, dotProduct, mulVec, e1, add_mul, sub_mul, Finset.sum_add_distrib, Finset.sum_sub_distrib, mul_assoc, ite_mul, one_mul, zero_mul, ← Finset.mul_sum, Finset.sum_ite_eq, Finset.sum_ite_eq',
        Finset.mem_univ, ite_true, mul_add, mul_sub]
    rw [hn1, hc, sq, Finset.sum_mul, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
    rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun u _ => ?_
    simp only [← Finset.mul_sum]
    ring
  have e3 : ∑ u, (x u + x (pt u)) ^ 2 = 2 * n + 2 * c := by
    have : ∀ u, (x u + x (pt u)) ^ 2 = x u ^ 2 + x (pt u) ^ 2 + 2 * (x u * x (pt u)) := fun u => by ring
    simp only [this, Finset.sum_add_distrib, ← Finset.mul_sum]
    rw [hσ fun u => x u ^ 2, ← hn1, ← hc]; ring
  have e4 : ∑ u, (x u - x (pt u)) ^ 2 = 2 * n - 2 * c := by
    have : ∀ u, (x u - x (pt u)) ^ 2 = x u ^ 2 + x (pt u) ^ 2 - 2 * (x u * x (pt u)) := fun u => by ring
    simp only [this, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rw [hσ fun u => x u ^ 2, ← hn1, ← hc]; ring
  have h1 : (∑ u, (x u + x (pt u))) ^ 2 ≤ 10 * ∑ u, (x u + x (pt u)) ^ 2 := by
    have := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 10)) (fun _ => (1 : ℝ)) (fun u => x u + x (pt u))
    simpa using this
  rw [Finset.sum_add_distrib, hσ, e3] at h1
  have h2 : 0 ≤ 2 * n - 2 * c := e4 ▸ Finset.sum_nonneg fun _ _ => sq_nonneg _
  obtain ⟨u, hu⟩ := Function.ne_iff.1 hx
  have h3 : 0 < n := hn1 ▸ Finset.sum_pos' (fun _ _ => sq_nonneg _) ⟨u, Finset.mem_univ u, by have : x u ≠ 0 := hu; positivity⟩
  rw [e2]; nlinarith

/-- The precision messages of `J₁₀`: `715` between partners and `256` between the others. -/
def X₁₀ (u v : Fin 10) : ℝ := if v = pt u then 715 else 256

theorem fixed_ten (u v : Fin 10) (h : u ≠ v) : cavity J₁₀ X₁₀ u v = (if v = pt u then 2860 else 2401) ∧ stepX J₁₀ X₁₀ u v = X₁₀ u v := by
  have h1 : cavity J₁₀ X₁₀ u v = if v = pt u then 2860 else 2401 := by
    simp only [cavity, X₁₀]; rw [others_ten _ _ h]; simp only [J₁₀, of_apply, ite_true]; split_ifs <;> norm_num
  refine ⟨h1, ?_⟩
  rw [stepX, h1]; simp only [J₁₀, X₁₀, of_apply, h, ite_false]; split_ifs <;> norm_num

/-- **Ten variables whose precisions converge and whose potentials do not converge from every start, with any damping.** The joint precision `J₁₀` is positive definite. The precision messages converge from zero to a fixed point `x` with positive beliefs.
For every data `h` the messages
for the potentials have one fixed point. Neither they nor the damped messages, for any `η > 0`, converge to it from every start. -/
theorem ten : J₁₀.PosDef ∧ whole src dst (own J₁₀) (coupling J₁₀) = .of (fun x y => (J₁₀ x.1 y.1 : ℂ)) ∧ ∃ x : Messages (fun _ : Fin 10 => Unit) src dst, Tendsto (fun k => (next (own J₁₀) (coupling J₁₀))^[k] 0) atTop (𝓝 x) ∧
    next (own J₁₀) (coupling J₁₀) x = x ∧ 0 ≤ x ∧
    (∀ v, (own J₁₀ v - load x v).PosDef) ∧ ∀ h, ∃! ν, nextPot (own J₁₀) (coupling J₁₀) h x ν = ν ∧
      ∀ η : ℝ, 0 < η → ¬ ∀ κ, Tendsto (fun k => (damp η (nextPot (own J₁₀) (coupling J₁₀) h x))^[k] κ) atTop (𝓝 ν) := by
  have hs : J₁₀ᵀ = J₁₀ := by have := pos_ten.isHermitian; rwa [IsHermitian, conjTranspose_eq_transpose_of_trivial] at this
  have hb : ∀ v : Fin 10, 0 < J₁₀ v v - ∑ w ∈ Finset.univ.filter fun w => w ≠ v, X₁₀ w v := fun v => by
    have hn : pt v ≠ v := by revert v; decide
    rw [others_sum (fun w => X₁₀ w v) hn]
    simp only [X₁₀]
    rw [others_ten _ _ hn.symm]
    have : v = pt (pt v) := by revert v; decide
    simp only [J₁₀, of_apply, ite_true, ← this]; norm_num
  obtain ⟨h1, h2, h3, h4⟩ := potentials_unique pos_ten (X := X₁₀) (fun u v h => (fixed_ten u v h).2) (fun _ _ => by rw [X₁₀]; split_ifs <;> norm_num) hb
  refine ⟨pos_ten, whole_pair hs, msg X₁₀, ?_, h1, h2, h3, fun h => ?_⟩
  · refine precisions_converge hs (z := fun u v => if v = pt u then 1025 else 500) (θ := 49 / 50) (fun u v h => (fixed_ten u v h).2) (fun _ _ => by rw [X₁₀]; split_ifs <;> norm_num)
      (fun u v h => by rw [(fixed_ten u v h).1]; split_ifs <;> norm_num) (fun _ _ => by rw [X₁₀]; split_ifs <;> norm_num) (by norm_num) (by norm_num) fun u v h => ?_
    rw [(fixed_ten u v h).1, others_ten _ _ h]; simp only [J₁₀, of_apply, h, ite_false]; split_ifs <;> norm_num
  · obtain ⟨ν, hν, hu⟩ := h4 h
    refine ⟨ν, ⟨hν, fun η hη hc => ?_⟩, fun κ hκ => hu κ hκ.1⟩
    have h5 : homog (own J₁₀) (coupling J₁₀) (msg X₁₀) (pmsg fun u v => if v = pt u then -7 else 2) = (8 / 7 : ℂ) • pmsg fun u v => if v = pt u then -7 else 2 := by
      rw [homog_msg hs]
      refine (pmsg_congr (V' := fun u v => (8 / 7 : ℂ) * if v = pt u then -7 else 2) fun u v h => ?_).trans rfl
      rw [stepV, (fixed_ten u v h).1, others_ten _ _ h]; simp only [J₁₀, of_apply, h, ite_false]; split_ifs <;> norm_num
    have h6 : (pmsg fun u v => if v = pt u then -7 else 2 : Potentials (fun _ : Fin 10 => Unit) src dst) ≠ 0 := fun h7 => by
      have := pmsg_injective (V' := fun _ _ => 0) h7 0 2 (by decide)
      rw [ite_eq_right (by decide)] at this; norm_num at this
    have h7 := damp_re (nextPot_eq hν) hη hc h5 h6
    norm_num at h7

end Lenticulum.MeanConvergence
