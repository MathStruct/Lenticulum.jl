import Lenticulum.SoftSwitch
import Mathlib.Analysis.SpecialFunctions.Gaussian.FourierTransform
import Mathlib.MeasureTheory.Function.SimpleFuncDense
import Mathlib.MeasureTheory.Measure.Haar.NormedSpace
import Mathlib.Topology.TietzeExtension
import Mathlib.Topology.UrysohnsLemma

/-!
# Switching quadratics approximate every continuous energy

`vault/Foundations/Universal Approximation by Switching Quadratics.md` §2–§5. The branches `quad c l a z = c i + l / 2 * ‖z - a i‖²` share one
curvature `l`.

* `convexOn_overlay`, `convexOn_partialMin`, `convex_minimisers`, `double_well_error`: affine wiring and partial minimisation keep convexity,
  so convex parts cannot approximate `(z² - 1)²` within less than `1/2`.
* `exists_hardSwitch`: minima of such branches are dense in the continuous functions on a compact set. `hardSwitch_lipschitz`: explicit
  constants for a Lipschitz target.
* `le_softMin`, `softMin_le`: the soft minimum is within `T log N` of the hard one.
* `exists_softSwitch`: soft minima are dense at any fixed temperature. The proof smooths `exp (-f / T)` with a Gaussian and replaces the
  integral by a finite sum with positive weights.
* `CurvatureCap`, `error_of_cap`: with curvatures of at most `L`, both kinds miss a steeper parabola by a fixed amount.
* `gibbs_ratio`: an energy error `ε` changes normalised Gibbs densities by a factor of at most `exp (2 ε / T)`.
-/

open Finset Filter Topology MeasureTheory Lenticulum.SoftSwitch
open scoped InnerProductSpace

namespace Lenticulum.SwitchDensity

/-! ### Convex parts -/

section Convex

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- **Affine wiring keeps convexity.** -/
theorem convexOn_overlay {I : Type*} [Fintype I] {G : I → Type*} [∀ i, AddCommGroup (G i)] [∀ i, Module ℝ (G i)] (A : ∀ i, E →ᵃ[ℝ] G i)
    {f : ∀ i, G i → ℝ} (hf : ∀ i, ConvexOn ℝ Set.univ (f i)) : ConvexOn ℝ Set.univ fun z => ∑ i, f i (A i z) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  simp only [smul_eq_mul, mul_sum, ← sum_add_distrib]
  refine sum_le_sum fun i _ => ?_
  rw [Convex.combo_affine_apply hab]
  exact (hf i).2 trivial trivial ha hb hab

/-- **Partial minimisation keeps joint convexity**, where the infimum is finite. -/
theorem convexOn_partialMin {H : Type*} [AddCommGroup H] [Module ℝ H] {f : E × H → ℝ} (hf : ConvexOn ℝ Set.univ f)
    (hb : ∀ x, BddBelow (Set.range fun h => f (x, h))) : ConvexOn ℝ Set.univ fun x => ⨅ h, f (x, h) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb' hab => le_of_forall_pos_le_add fun ε hε => ?_⟩
  obtain ⟨h, h1⟩ := exists_lt_of_ciInf_lt (lt_add_of_pos_right (⨅ h, f (x, h)) hε)
  obtain ⟨k, h2⟩ := exists_lt_of_ciInf_lt (lt_add_of_pos_right (⨅ h, f (y, h)) hε)
  have h3 := hf.2 (Set.mem_univ (x, h)) (Set.mem_univ (y, k)) ha hb' hab
  have h4 := ciInf_le (hb (a • x + b • y)) (a • h + b • k)
  simp only [smul_eq_mul, Prod.smul_mk, Prod.mk_add_mk] at h3 h4 ⊢
  have h5 := mul_le_mul_of_nonneg_left h1.le ha
  have h6 := mul_le_mul_of_nonneg_left h2.le hb'
  have h7 : a * ε + b * ε = ε := by rw [← add_mul, hab, one_mul]
  linarith

/-- The global minima of a convex energy form a convex set. -/
theorem convex_minimisers {f : E → ℝ} (hf : ConvexOn ℝ Set.univ f) : Convex ℝ {x | ∀ y, f x ≤ f y} := by
  intro x hx y hy a b ha hb hab z
  have h := hf.2 (Set.mem_univ x) (Set.mem_univ y) ha hb hab
  simp only [smul_eq_mul] at h
  have h1 := mul_le_mul_of_nonneg_left (hx z) ha
  have h2 := mul_le_mul_of_nonneg_left (hy z) hb
  have h3 : a * f z + b * f z = f z := by rw [← add_mul, hab, one_mul]
  linarith

/-- **Convex energies miss the double well** `(z² - 1)²` on `[-1, 1]` by at least `1/2`. -/
theorem double_well_error {f : ℝ → ℝ} (hf : ConvexOn ℝ (Set.Icc (-1) 1) f) {ε : ℝ}
    (h : ∀ z ∈ Set.Icc (-1 : ℝ) 1, |f z - (z ^ 2 - 1) ^ 2| ≤ ε) : 1 / 2 ≤ ε := by
  have h1 := hf.2 (x := -1) (y := 1) (by simp) (by simp) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)
  have h2 := abs_le.mp (h (-1) (by simp))
  have h3 := abs_le.mp (h 1 (by simp))
  have h4 := abs_le.mp (h 0 (by simp))
  norm_num at h1 h2 h3 h4
  linarith [h1, h2.2, h3.2, h4.1]

end Convex

/-! ### Hard switches -/

section Hard

variable {E : Type*} [NormedAddCommGroup E] {ι : Type*}

/-- Quadratic branches with the common curvature `l`. -/
noncomputable def quad (c : ι → ℝ) (l : ℝ) (a : ι → E) (z : E) (i : ι) : ℝ := c i + l / 2 * ‖z - a i‖ ^ 2

variable [Fintype ι]

theorem iInf_le_quad (e : ι → ℝ) (i : ι) : ⨅ j, e j ≤ e i := ciInf_le (Set.finite_range e).bddBelow i

variable [Nonempty ι]

/-- **Hard switches are dense**: on a nonempty compact set, minima of finitely many quadratics of one curvature approximate every continuous
function. The centres can be taken in the set and the offsets as the values there. -/
theorem exists_hardSwitch {K : Set E} (hK : IsCompact K) (hne : K.Nonempty) {f : E → ℝ} (hf : ContinuousOn f K) {ε : ℝ} (hε : 0 < ε) :
    ∃ s : Finset E, s.Nonempty ∧ (s : Set E) ⊆ K ∧ ∃ l > 0, ∀ z ∈ K,
      |(⨅ i, quad (fun a : s => f a) l (fun a : s => (a : E)) z i) - f z| < ε := by
  obtain ⟨δ, hδ, hosc⟩ := Metric.uniformContinuousOn_iff.mp (hK.uniformContinuousOn_of_continuous hf) (ε / 2) (half_pos hε)
  obtain ⟨p, hp, hmin⟩ := hK.exists_isMinOn hne hf
  obtain ⟨q, hq, hmax⟩ := hK.exists_isMaxOn hne hf
  have hD : 0 ≤ f q - f p := sub_nonneg.mpr (hmin hq)
  set l := 2 * (f q - f p + 1) / δ ^ 2 with hl
  have hl0 : 0 < l := by positivity
  have hlδ : l / 2 * δ ^ 2 = f q - f p + 1 := by rw [hl]; field_simp
  -- a net so fine that a quadratic stays below `ε / 2`
  obtain ⟨r, hr, hrδ, hrl⟩ : ∃ r > 0, r ≤ δ ∧ l / 2 * r ^ 2 ≤ ε / 2 := by
    refine ⟨min δ √(ε / l), lt_min hδ (Real.sqrt_pos.mpr (by positivity)), min_le_left _ _, ?_⟩
    have h1 : min δ √(ε / l) ^ 2 ≤ ε / l := by
      calc _ ≤ √(ε / l) ^ 2 := pow_le_pow_left₀ (le_min hδ.le (Real.sqrt_nonneg _)) (min_le_right _ _) 2
        _ = _ := Real.sq_sqrt (by positivity)
    calc _ ≤ l / 2 * (ε / l) := mul_le_mul_of_nonneg_left h1 (by positivity)
      _ = _ := by field_simp
  obtain ⟨t, htK, htf, hcov⟩ := hK.finite_cover_balls hr
  have hts : t.Nonempty := by
    obtain ⟨a, ha, -⟩ := Set.mem_iUnion₂.mp (hcov hp); exact ⟨a, ha⟩
  refine ⟨htf.toFinset, by simpa using hts, by simpa using htK, l, hl0, fun z hz => ?_⟩
  have : Nonempty htf.toFinset := by obtain ⟨a, ha⟩ := hts; exact ⟨⟨a, by simpa using ha⟩⟩
  obtain ⟨a, ha, hza⟩ := Set.mem_iUnion₂.mp (hcov hz)
  have hza' : ‖z - a‖ < r := by rwa [Metric.mem_ball, dist_eq_norm] at hza
  rw [abs_lt]
  constructor
  · have h1 : f z - ε / 2 ≤ ⨅ i, quad (fun a : htf.toFinset => f a) l (fun a : htf.toFinset => (a : E)) z i := by
      refine le_ciInf fun i => ?_
      have hi : (i : E) ∈ K := htK (htf.mem_toFinset.mp i.2)
      unfold quad
      rcases lt_or_ge ‖z - i‖ δ with h | h
      · have h2 := hosc z hz i hi (by rwa [dist_eq_norm])
        rw [Real.dist_eq, abs_lt] at h2
        have : 0 ≤ l / 2 * ‖z - i‖ ^ 2 := by positivity
        linarith [h2.2]
      · have h2 : l / 2 * δ ^ 2 ≤ l / 2 * ‖z - i‖ ^ 2 := by gcongr
        have h3 : f p ≤ f i := hmin hi
        have h4 : f z ≤ f q := hmax hz
        linarith
    linarith
  · have h1 := iInf_le_quad (quad (fun a : htf.toFinset => f a) l (fun a : htf.toFinset => (a : E)) z) ⟨a, by simpa using ha⟩
    have h2 := hosc a (htK ha) z hz (by rw [dist_comm, dist_eq_norm]; exact hza'.trans_le hrδ)
    rw [Real.dist_eq, abs_lt] at h2
    have h3 : l / 2 * ‖z - a‖ ^ 2 ≤ l / 2 * r ^ 2 := by gcongr
    simp only [quad] at h1 ⊢
    linarith [h2.2]

/-- **Explicit constants** for a target with Lipschitz constant `L > 0`: the curvature `L² / ε` and a net of mesh `ε / (2 L)`. -/
theorem hardSwitch_lipschitz {K : Set E} {f : E → ℝ} {L ε : ℝ} (hL : 0 < L) (hε : 0 < ε) (hf : ∀ x ∈ K, ∀ y ∈ K, |f x - f y| ≤ L * ‖x - y‖)
    {a : ι → E} (ha : ∀ i, a i ∈ K) (hnet : ∀ z ∈ K, ∃ i, ‖z - a i‖ ≤ ε / (2 * L)) {z : E} (hz : z ∈ K) :
    |(⨅ i, quad (fun i => f (a i)) (L ^ 2 / ε) a z i) - f z| < ε := by
  have h1 : f z - ε / 2 ≤ ⨅ i, quad (fun i => f (a i)) (L ^ 2 / ε) a z i := by
    refine le_ciInf fun i => ?_
    have h2 := (abs_le.mp (hf z hz _ (ha i))).2
    have h3 : L ^ 2 / ε / 2 * ‖z - a i‖ ^ 2 - L * ‖z - a i‖ + ε / 2 = (L * ‖z - a i‖ - ε) ^ 2 / (2 * ε) := by field_simp; ring
    have h4 : 0 ≤ (L * ‖z - a i‖ - ε) ^ 2 / (2 * ε) := by positivity
    unfold quad
    linarith
  obtain ⟨i, hi⟩ := hnet z hz
  have h2 := iInf_le_quad (quad (fun i => f (a i)) (L ^ 2 / ε) a z) i
  have h3 := (abs_le.mp (hf z hz _ (ha i))).1
  have h4 : L * ‖z - a i‖ ≤ ε / 2 := by
    calc _ ≤ L * (ε / (2 * L)) := by gcongr
      _ = _ := by field_simp
  have h5 : L ^ 2 / ε / 2 * ‖z - a i‖ ^ 2 = (L * ‖z - a i‖) ^ 2 / (2 * ε) := by field_simp
  have h6 : (L * ‖z - a i‖) ^ 2 / (2 * ε) ≤ ε / 8 := by
    rw [div_le_iff₀ (by positivity)]
    nlinarith [mul_nonneg hL.le (norm_nonneg (z - a i))]
  simp only [quad] at h1 h2 ⊢
  rw [h5] at h2
  rw [abs_lt]
  constructor <;> linarith

/-! ### Soft and hard minimum -/

/-- The soft minimum is below the hard one. -/
theorem softMin_le {T : ℝ} (hT : 0 < T) (e : ι → ℝ) : softMin T e ≤ ⨅ i, e i := by
  refine le_ciInf fun i => ?_
  have h1 : Real.exp (-e i / T) ≤ SoftSwitch.partition T e := single_le_sum (f := fun i => Real.exp (-e i / T)) (fun _ _ => (Real.exp_pos _).le) (mem_univ i)
  have h2 := (Real.le_log_iff_exp_le (partition_pos T e)).mpr h1
  rw [div_le_iff₀ hT] at h2
  unfold softMin
  linarith

/-- It is at most `T log N` below, for `N` branches. -/
theorem le_softMin {T : ℝ} (hT : 0 < T) (e : ι → ℝ) : (⨅ i, e i) - T * Real.log (Fintype.card ι) ≤ softMin T e := by
  have h1 : SoftSwitch.partition T e ≤ Fintype.card ι * Real.exp (-(⨅ i, e i) / T) := by
    calc _ ≤ ∑ _i : ι, Real.exp (-(⨅ i, e i) / T) := sum_le_sum fun i _ => by
          have := iInf_le_quad e i; gcongr
      _ = _ := by simp
  have hN : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have h2 := Real.log_le_log (partition_pos T e) h1
  rw [Real.log_mul hN.ne' (Real.exp_pos _).ne', Real.log_exp] at h2
  have h3 := mul_le_mul_of_nonneg_left h2 hT.le
  rw [mul_add, mul_div_cancel₀ _ hT.ne'] at h3
  unfold softMin
  linarith

end Hard

/-! ### Soft switches at a fixed temperature -/

section Soft

variable {E : Type*} [NormedAddCommGroup E]

/-- The Gaussian bump `exp (-b ‖v‖²)`. -/
noncomputable def bump (b : ℝ) (v : E) : ℝ := Real.exp (-b * ‖v‖ ^ 2)

theorem continuous_bump (b : ℝ) : Continuous (bump b : E → ℝ) := by unfold bump; fun_prop

theorem bump_pos (b : ℝ) (v : E) : 0 < bump b v := Real.exp_pos _

variable [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E]

theorem integrable_bump {b : ℝ} (hb : 0 < b) : Integrable (bump b : E → ℝ) := by
  have h := (GaussianFourier.integrable_cexp_neg_mul_sq_norm_add (V := E) (b := (b : ℂ)) (by simpa using hb) 0 0).norm
  refine h.congr (Eventually.of_forall fun v => ?_)
  simp only [Complex.norm_exp, bump, zero_mul, add_zero]
  congr 1
  rw [← Complex.ofReal_pow, ← Complex.ofReal_neg, ← Complex.ofReal_mul, Complex.ofReal_re]

theorem integral_bump_pos {b : ℝ} (hb : 0 < b) : 0 < ∫ v : E, bump b v :=
  integral_pos_of_integrable_nonneg_ne_zero (continuous_bump b) (integrable_bump hb) (fun v => (bump_pos b v).le) (bump_pos b 0).ne'

theorem integrable_norm_mul_bump {b : ℝ} (hb : 0 < b) : Integrable fun v : E => ‖v‖ * bump b v := by
  refine ((integrable_bump (E := E) (half_pos hb)).const_mul (1 + 1 / b)).mono'
    (continuous_norm.mul (continuous_bump b)).aestronglyMeasurable (Eventually.of_forall fun v => ?_)
  rw [Real.norm_of_nonneg (mul_nonneg (norm_nonneg _) (bump_pos _ _).le)]
  have h1 : bump b v = bump (b / 2) v * bump (b / 2) v := by unfold bump; rw [← Real.exp_add]; ring_nf
  have h2 : ‖v‖ * bump (b / 2) v ≤ 1 + 1 / b := by
    have h3 : b / 2 * ‖v‖ ^ 2 + 1 ≤ Real.exp (b / 2 * ‖v‖ ^ 2) := Real.add_one_le_exp _
    have h4 : ‖v‖ ≤ (1 + 1 / b) * (b / 2 * ‖v‖ ^ 2 + 1) := by
      have h5 : (1 + 1 / b) * (b / 2 * ‖v‖ ^ 2 + 1) = b / 2 * ‖v‖ ^ 2 + ‖v‖ ^ 2 / 2 + 1 + 1 / b := by field_simp; ring
      have : 0 ≤ b / 2 * ‖v‖ ^ 2 := by positivity
      have : 0 < 1 / b := by positivity
      nlinarith [sq_nonneg (‖v‖ - 1)]
    have h5 : bump (b / 2) v * Real.exp (b / 2 * ‖v‖ ^ 2) = 1 := by unfold bump; rw [← Real.exp_add]; simp
    calc _ ≤ ((1 + 1 / b) * Real.exp (b / 2 * ‖v‖ ^ 2)) * bump (b / 2) v := by
          gcongr
          · exact (bump_pos _ _).le
          · exact h4.trans (by gcongr)
      _ = (1 + 1 / b) * (bump (b / 2) v * Real.exp (b / 2 * ‖v‖ ^ 2)) := by ring
      _ = _ := by rw [h5, mul_one]
  rw [h1, ← mul_assoc]
  exact mul_le_mul_of_nonneg_right h2 (bump_pos _ _).le

/-- The mean length under a narrow bump is small. -/
theorem integral_norm_mul_bump {R : ℝ} (hR : 0 < R) :
    ∫ v : E, ‖v‖ * bump (R ^ 2) v = (∫ v : E, ‖v‖ * bump 1 v) / (∫ v : E, bump 1 v) / R * ∫ v : E, bump (R ^ 2) v := by
  have h0 : ∀ v : E, bump (R ^ 2) v = bump 1 (R • v) := fun v => by
    unfold bump; rw [norm_smul, Real.norm_of_nonneg hR.le]; ring_nf
  have h1 : ∀ v : E, ‖v‖ * bump (R ^ 2) v = R⁻¹ * (‖R • v‖ * bump 1 (R • v)) := fun v => by
    rw [h0, norm_smul, Real.norm_of_nonneg hR.le]; field_simp
  have h2 := (integral_bump_pos (E := E) one_pos).ne'
  simp_rw [h1, h0]
  rw [integral_const_mul, Measure.integral_comp_smul volume (fun v : E => ‖v‖ * bump 1 v) R, Measure.integral_comp_smul volume (bump 1 : E → ℝ) R,
    smul_eq_mul, smul_eq_mul]
  field_simp

/-- **Smoothing**: the mean of a continuous `g` with compact support under a narrow bump is uniformly close to `g`. -/
theorem exists_smoothing {g : E → ℝ} (hg : Continuous g) (hgs : HasCompactSupport g) {η : ℝ} (hη : 0 < η) :
    ∃ R > 0, ∀ z, |(∫ y, g y * bump (R ^ 2) (z - y)) - g z * ∫ v : E, bump (R ^ 2) v| ≤ η * ∫ v : E, bump (R ^ 2) v := by
  obtain ⟨M, hM⟩ := hg.bounded_above_of_compact_support hgs
  have hM0 : 0 ≤ M := (norm_nonneg _).trans (hM 0)
  obtain ⟨δ, hδ, hosc⟩ := Metric.uniformContinuous_iff.mp (hgs.uniformContinuous_of_continuous hg) (η / 2) (half_pos hη)
  set κ := (∫ v : E, ‖v‖ * bump 1 v) / (∫ v : E, bump 1 v) with hκ
  have hκ0 : 0 ≤ κ := div_nonneg (integral_nonneg fun v => mul_nonneg (norm_nonneg _) (bump_pos _ _).le) (integral_bump_pos one_pos).le
  set C := 2 * M / δ with hC
  have hC0 : 0 ≤ C := by positivity
  set R := 2 * C * κ / η + 1 with hRdef
  have hR : 0 < R := by positivity
  have hR2 : 0 < R ^ 2 := by positivity
  refine ⟨R, hR, fun z => ?_⟩
  have h1 : ∫ y, g y * bump (R ^ 2) (z - y) = ∫ v, g (z - v) * bump (R ^ 2) v := by
    rw [← integral_sub_left_eq_self (fun v => g (z - v) * bump (R ^ 2) v) volume z]
    simp
  have hi1 : Integrable fun v => g (z - v) * bump (R ^ 2) v :=
    (integrable_bump hR2).bdd_mul (c := M) (hg.comp (continuous_const.sub continuous_id)).aestronglyMeasurable (Eventually.of_forall fun v => hM _)
  rw [h1, ← integral_const_mul, ← integral_sub hi1 ((integrable_bump hR2).const_mul _)]
  have hpt : ∀ v, ‖g (z - v) * bump (R ^ 2) v - g z * bump (R ^ 2) v‖ ≤ η / 2 * bump (R ^ 2) v + C * (‖v‖ * bump (R ^ 2) v) := fun v => by
    rw [← sub_mul, norm_mul, Real.norm_of_nonneg (bump_pos _ _).le, ← mul_assoc, ← add_mul]
    refine mul_le_mul_of_nonneg_right ?_ (bump_pos _ _).le
    rcases lt_or_ge ‖v‖ δ with h | h
    · have h2 := hosc (a := z - v) (b := z) (by rw [dist_eq_norm]; simpa using h)
      rw [dist_eq_norm] at h2
      have : 0 ≤ C * ‖v‖ := by positivity
      linarith
    · have h2 : ‖g (z - v) - g z‖ ≤ 2 * M := (norm_sub_le _ _).trans (by linarith [hM (z - v), hM z])
      have h3 : 2 * M ≤ C * ‖v‖ := by
        rw [hC, div_mul_eq_mul_div, le_div_iff₀ hδ]; gcongr
      linarith
  have hi2 := (integrable_bump (E := E) hR2).const_mul (η / 2)
  have hi3 := (integrable_norm_mul_bump (E := E) hR2).const_mul C
  refine (norm_integral_le_of_norm_le (hi2.add hi3) (Eventually.of_forall hpt)).trans ?_
  have h4 : ∫ v : E, (η / 2 * bump (R ^ 2) v + C * (‖v‖ * bump (R ^ 2) v)) =
      (η / 2 + C * (κ / R)) * ∫ v : E, bump (R ^ 2) v := by
    rw [integral_add hi2 hi3, integral_const_mul, integral_const_mul, integral_norm_mul_bump hR]; ring
  refine h4.le.trans (mul_le_mul_of_nonneg_right ?_ (integral_bump_pos hR2).le)
  have h5 : C * (κ / R) ≤ η / 2 := by
    rw [← mul_div_assoc, div_le_iff₀ hR, hRdef]
    have : η / 2 * (2 * C * κ / η + 1) = C * κ + η / 2 := by field_simp
    linarith
  linarith

/-- **From an integral to a finite sum** with nonnegative weights, uniformly over all shifts of the bump. -/
theorem exists_finite_sum {g : E → ℝ} (hg : Continuous g) (hgs : HasCompactSupport g) (hg0 : ∀ y, 0 ≤ g y) {b : ℝ} (hb : 0 < b)
    {η : ℝ} (hη : 0 < η) :
    ∃ (N : ℕ) (a : ℕ → E) (w : ℕ → ℝ), (∀ n, 0 ≤ w n) ∧ ∀ z, |(∑ n ∈ range (N + 1), w n * bump b (z - a n)) - ∫ y, g y * bump b (z - y)| ≤ η := by
  have hint : Integrable g := hg.integrable_of_hasCompactSupport hgs
  set m := ∫ y, g y with hm
  have hm0 : 0 ≤ m := integral_nonneg hg0
  have hlim : Tendsto (bump b : E → ℝ) (cocompact E) (𝓝 0) := by
    refine Real.tendsto_exp_atBot.comp ?_
    have h1 : Tendsto (fun v : E => b * ‖v‖ ^ 2) (cocompact E) atTop :=
      ((tendsto_pow_atTop two_ne_zero).comp (tendsto_norm_cocompact_atTop)).const_mul_atTop hb
    exact (tendsto_neg_atTop_atBot.comp h1).congr fun v => by simp
  obtain ⟨δ, hδ, hosc⟩ := Metric.uniformContinuous_iff.mp ((continuous_bump b).uniformContinuous_of_tendsto_cocompact hlim) (η / (m + 1)) (by positivity)
  -- a finite net of the support, as a sequence
  obtain ⟨t, -, htf, hcov⟩ := hgs.isCompact.finite_cover_balls hδ
  obtain ⟨a, ha⟩ : ∃ a : ℕ → E, t ⊆ Set.range a := by
    rcases t.eq_empty_or_nonempty with rfl | ht
    · exact ⟨fun _ => 0, by simp⟩
    · obtain ⟨a, ha⟩ := htf.countable.exists_eq_range ht; exact ⟨a, ha.subset⟩
  obtain ⟨N, hN⟩ : ∃ N, ∀ x ∈ t, ∃ n ≤ N, a n = x := by
    choose! k hk using fun x (hx : x ∈ t) => ha hx
    obtain ⟨N, hN⟩ := (htf.image k).bddAbove
    exact ⟨N, fun x hx => ⟨k x, hN ⟨x, hx, rfl⟩, hk x hx⟩⟩
  let ind := SimpleFunc.nearestPtInd a N
  have hnear : ∀ y, g y ≠ 0 → dist (a (ind y)) y < δ := fun y hy => by
    obtain ⟨x, hx, hxy⟩ := Set.mem_iUnion₂.mp (hcov (subset_tsupport g hy))
    obtain ⟨n, hn, rfl⟩ := hN x hx
    have h1 := SimpleFunc.edist_nearestPt_le a y hn
    have h2 : edist (a (ind y)) y ≤ edist (a n) y := h1
    rw [edist_dist, edist_dist, ENNReal.ofReal_le_ofReal_iff dist_nonneg] at h2
    exact h2.trans_lt (by rwa [dist_comm])
  have hms : ∀ n, MeasurableSet (ind ⁻¹' {n}) := fun n => ind.measurableSet_fiber n
  refine ⟨N, a, fun n => ∫ y in ind ⁻¹' {n}, g y, fun n => integral_nonneg hg0, fun z => ?_⟩
  have hsum : ∑ n ∈ range (N + 1), (∫ y in ind ⁻¹' {n}, g y) * bump b (z - a n) = ∫ y, g y * bump b (z - a (ind y)) := by
    have h1 : ∀ y, g y * bump b (z - a (ind y)) = ∑ n ∈ range (N + 1), (ind ⁻¹' {n}).indicator (fun y => g y * bump b (z - a n)) y := fun y => by
      rw [sum_eq_single (ind y)]
      · simp
      · intro n _ hn; exact Set.indicator_of_notMem (fun h => hn (by simpa using h.symm)) _
      · intro h; exact absurd (mem_range.mpr (Nat.lt_succ_of_le (SimpleFunc.nearestPtInd_le a N y))) h
    simp_rw [h1]
    rw [integral_finsetSum _ fun n _ => (hint.mul_const _).indicator (hms n)]
    refine sum_congr rfl fun n _ => ?_
    rw [integral_indicator (hms n), integral_mul_const]
  have hb1 : ∀ v : E, ‖bump b v‖ ≤ 1 := fun v => by
    rw [Real.norm_of_nonneg (bump_pos _ _).le]
    exact Real.exp_le_one_iff.mpr (by nlinarith [sq_nonneg ‖v‖])
  have hmeas : Measurable fun y => bump b (z - a (ind y)) :=
    (continuous_bump b).measurable.comp (measurable_const.sub ((measurable_from_nat (f := a)).comp ind.measurable))
  have hi1 : Integrable fun y => g y * bump b (z - a (ind y)) :=
    hint.mul_bdd (c := 1) hmeas.aestronglyMeasurable (Eventually.of_forall fun _ => hb1 _)
  have hi2 : Integrable fun y => g y * bump b (z - y) :=
    hint.mul_bdd (c := 1) ((continuous_bump b).comp (continuous_const.sub continuous_id)).aestronglyMeasurable (Eventually.of_forall fun _ => hb1 _)
  rw [hsum, ← integral_sub hi1 hi2]
  have hpt : ∀ y, ‖g y * bump b (z - a (ind y)) - g y * bump b (z - y)‖ ≤ g y * (η / (m + 1)) := fun y => by
    rw [← mul_sub, norm_mul, Real.norm_of_nonneg (hg0 y)]
    by_cases hy : g y = 0
    · simp [hy]
    · refine mul_le_mul_of_nonneg_left ?_ (hg0 y)
      have := hosc (a := z - a (ind y)) (b := z - y) (by rw [dist_sub_left]; exact hnear y hy)
      rw [dist_eq_norm] at this
      exact this.le
  refine (norm_integral_le_of_norm_le (hint.mul_const _) (Eventually.of_forall hpt)).trans ?_
  rw [integral_mul_const, ← hm, ← mul_div_assoc, div_le_iff₀ (by positivity)]
  nlinarith

/-- **Soft switches are dense at any fixed temperature** `T > 0`: soft minima of finitely many quadratics of one curvature approximate every
continuous function on a compact set. The curvature and the number of branches depend on the accuracy. -/
theorem exists_softSwitch {K : Set E} (hK : IsCompact K) (hne : K.Nonempty) {f : E → ℝ} (hf : ContinuousOn f K) {T : ℝ} (hT : 0 < T)
    {ε : ℝ} (hε : 0 < ε) :
    ∃ (ι : Type) (_ : Fintype ι) (_ : Nonempty ι) (c : ι → ℝ) (a : ι → E) (l : ℝ), 0 < l ∧
      ∀ z ∈ K, |softMin T (quad c l a z) - f z| < ε := by
  -- a continuous extension with compact support of `exp (-f / T)`
  obtain ⟨F, hF⟩ := ContinuousMap.exists_restrict_eq hK.isClosed ⟨K.domRestrict f, hf.domRestrict⟩
  have hF' : ∀ z ∈ K, F z = f z := fun z hz => congrArg (fun h => h ⟨z, hz⟩) hF
  obtain ⟨χ, hχ1, hχs, -, hχ⟩ := exists_continuousMap_one_of_isCompact_subset_isOpen hK isOpen_univ K.subset_univ
  let g : E → ℝ := fun z => χ z * Real.exp (-F z / T)
  have hg : Continuous g := by fun_prop
  have hgs : HasCompactSupport g := HasCompactSupport.mul_right hχs
  have hg0 : ∀ y, 0 ≤ g y := fun y => mul_nonneg (hχ y).1 (Real.exp_pos _).le
  have hgK : ∀ z ∈ K, g z = Real.exp (-f z / T) := fun z hz => by
    simp only [g, hF' z hz, hχ1 hz, Pi.one_apply, one_mul]
  obtain ⟨p, hp, hmin⟩ := hK.exists_isMinOn hne hg.continuousOn
  set m := g p with hm
  have hm0 : 0 < m := by rw [hm, hgK p hp]; exact Real.exp_pos _
  -- the accuracy that the logarithm needs
  obtain ⟨η, hη, hηm, hηε⟩ : ∃ η > 0, η ≤ m / 2 ∧ T * (2 * η / m) < ε := by
    refine ⟨min (m / 2) (ε * m / (4 * T)), by positivity, min_le_left _ _, ?_⟩
    calc _ ≤ T * (2 * (ε * m / (4 * T)) / m) := by gcongr; exact min_le_right _ _
      _ = ε / 2 := by field_simp; norm_num
      _ < ε := half_lt_self hε
  obtain ⟨R, hR, hsm⟩ := exists_smoothing hg hgs (half_pos hη)
  have hR2 : 0 < R ^ 2 := by positivity
  set Z := ∫ v : E, bump (R ^ 2) v with hZ
  have hZ0 : 0 < Z := integral_bump_pos hR2
  obtain ⟨N, a, w, hw, hfin⟩ := exists_finite_sum hg hgs hg0 hR2 (mul_pos (half_pos hη) hZ0)
  let P : E → ℝ := fun z => ∑ n ∈ range (N + 1), w n / Z * bump (R ^ 2) (z - a n)
  have hP : ∀ z, |P z - g z| ≤ η := fun z => by
    have h1 : P z * Z = ∑ n ∈ range (N + 1), w n * bump (R ^ 2) (z - a n) := by
      simp only [P, sum_mul]; exact sum_congr rfl fun n _ => by field_simp
    have h2 := abs_le.mp (hsm z)
    have h3 := abs_le.mp (hfin z)
    rw [← h1] at h3
    rw [abs_le]
    constructor <;> refine le_of_mul_le_mul_right ?_ hZ0 <;> linarith [h2.1, h2.2, h3.1, h3.2]
  -- drop the branches of weight 0
  let s := (range (N + 1)).filter fun n => 0 < w n
  have hPs : ∀ z, P z = ∑ n : s, w n / Z * bump (R ^ 2) (z - a n) := fun z => by
    rw [sum_coe_sort s fun n => w n / Z * bump (R ^ 2) (z - a n), sum_filter]
    refine sum_congr rfl fun n _ => ?_
    split_ifs with h
    · rfl
    · rw [le_antisymm (not_lt.mp h) (hw n)]; simp
  have hPpos : ∀ z ∈ K, m / 2 ≤ P z := fun z hz => by
    have h1 : m ≤ g z := hmin hz
    linarith [(abs_le.mp (hP z)).1]
  have hsne : Nonempty s := by
    by_contra h
    rw [not_nonempty_iff] at h
    have h1 := hPpos p hp
    rw [hPs, Fintype.sum_empty] at h1
    linarith
  refine ⟨s, inferInstance, hsne, fun n => -T * Real.log (w n / Z), fun n => a n, 2 * T * R ^ 2, by positivity, fun z hz => ?_⟩
  have hpart : SoftSwitch.partition T (quad (fun n : s => -T * Real.log (w n / Z)) (2 * T * R ^ 2) (fun n => a n) z) = P z := by
    rw [hPs]
    refine sum_congr rfl fun n _ => ?_
    have hwn : 0 < w n / Z := div_pos (mem_filter.mp n.2).2 hZ0
    rw [quad, show -(-T * Real.log (w n / Z) + 2 * T * R ^ 2 / 2 * ‖z - a n‖ ^ 2) / T = Real.log (w n / Z) + -R ^ 2 * ‖z - a n‖ ^ 2 by
      field_simp; ring, Real.exp_add, Real.exp_log hwn, bump]
  have h1 := abs_le.mp (hP z)
  have h2 : m ≤ g z := hmin hz
  have h3 : 0 < P z := by linarith [hPpos z hz]
  have h4 : 0 < g z := hm0.trans_le h2
  have hlog : Real.log (g z) = -f z / T := by rw [hgK z hz, Real.log_exp]
  have h5 : Real.log (P z) - Real.log (g z) ≤ 2 * η / m := by
    rw [← Real.log_div h3.ne' h4.ne']
    refine (Real.log_le_sub_one_of_pos (div_pos h3 h4)).trans ?_
    rw [div_sub_one h4.ne', div_le_div_iff₀ h4 hm0]
    nlinarith [h1.2]
  have h6 : Real.log (g z) - Real.log (P z) ≤ 2 * η / m := by
    rw [← Real.log_div h4.ne' h3.ne']
    refine (Real.log_le_sub_one_of_pos (div_pos h4 h3)).trans ?_
    rw [div_sub_one h3.ne', div_le_div_iff₀ h3 hm0]
    nlinarith [h1.1, hPpos z hz]
  have h7 : softMin T (quad (fun n : s => -T * Real.log (w n / Z)) (2 * T * R ^ 2) (fun n => a n) z) - f z =
      -T * (Real.log (P z) - Real.log (g z)) := by
    rw [softMin, hpart, hlog]; field_simp; ring
  rw [h7, abs_mul, abs_neg, abs_of_pos hT]
  exact (mul_le_mul_of_nonneg_left (abs_le.mpr ⟨by linarith, h5⟩) hT.le).trans_lt hηε

end Soft

/-! ### A bound on the curvature -/

section Cap

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {ι : Type*} [Fintype ι] [Nonempty ι]

/-- `f - L / 2 ‖z‖²` is concave at midpoints. -/
def CurvatureCap (L : ℝ) (f : E → ℝ) : Prop := ∀ x y, (f x + f y) / 2 - L / 8 * ‖x - y‖ ^ 2 ≤ f ((1 / 2 : ℝ) • (x + y))

theorem norm_midpoint_sq (x y a : E) : ‖(1 / 2 : ℝ) • (x + y) - a‖ ^ 2 = (‖x - a‖ ^ 2 + ‖y - a‖ ^ 2) / 2 - ‖x - y‖ ^ 2 / 4 := by
  have h1 : (1 / 2 : ℝ) • (x + y) - a = (1 / 2 : ℝ) • ((x - a) + (y - a)) := by module
  have h2 : x - y = (x - a) - (y - a) := by abel
  have h3 := parallelogram_law_with_norm ℝ (x - a) (y - a)
  rw [← h2] at h3
  rw [h1, norm_smul, mul_pow]
  norm_num
  linarith

omit [Fintype ι] [Nonempty ι] in
theorem quad_midpoint (c : ι → ℝ) (l : ℝ) (a : ι → E) (x y : E) (i : ι) :
    quad c l a ((1 / 2 : ℝ) • (x + y)) i = (quad c l a x i + quad c l a y i) / 2 - l / 8 * ‖x - y‖ ^ 2 := by
  unfold quad; rw [norm_midpoint_sq]; ring

theorem cap_hard {c : ι → ℝ} {l L : ℝ} (hl : l ≤ L) (a : ι → E) : CurvatureCap L fun z => ⨅ i, quad c l a z i := fun x y => by
  refine le_ciInf fun i => ?_
  rw [quad_midpoint]
  have h1 := iInf_le_quad (quad c l a x) i
  have h2 := iInf_le_quad (quad c l a y) i
  have h3 : l / 8 * ‖x - y‖ ^ 2 ≤ L / 8 * ‖x - y‖ ^ 2 := by gcongr
  linarith

theorem cap_soft {T : ℝ} (hT : 0 < T) {c : ι → ℝ} {l L : ℝ} (hl : l ≤ L) (a : ι → E) :
    CurvatureCap L fun z => softMin T (quad c l a z) := fun x y => by
  set s := l / 8 * ‖x - y‖ ^ 2 with hs
  have h3 : s ≤ L / 8 * ‖x - y‖ ^ 2 := by rw [hs]; gcongr
  have hx := partition_pos T (quad c l a x)
  have hy := partition_pos T (quad c l a y)
  have h1 : SoftSwitch.partition T (quad c l a ((1 / 2 : ℝ) • (x + y))) ≤
      Real.exp (s / T) * (√(SoftSwitch.partition T (quad c l a x)) * √(SoftSwitch.partition T (quad c l a y))) := by
    have h2 := Real.sum_sqrt_mul_sqrt_le univ (f := fun i => Real.exp (-quad c l a x i / T)) (g := fun i => Real.exp (-quad c l a y i / T))
      (fun _ => (Real.exp_pos _).le) (fun _ => (Real.exp_pos _).le)
    refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left h2 (Real.exp_pos _).le)
    rw [mul_sum]
    refine sum_congr rfl fun i _ => ?_
    rw [quad_midpoint, ← hs, ← Real.exp_half, ← Real.exp_half, ← Real.exp_add, ← Real.exp_add]
    congr 1
    ring
  have h2 := Real.log_le_log (partition_pos T _) h1
  rw [Real.log_mul (Real.exp_pos _).ne' (by positivity), Real.log_exp, Real.log_mul (by positivity) (by positivity), Real.log_sqrt hx.le,
    Real.log_sqrt hy.le] at h2
  have h4 := mul_le_mul_of_nonneg_left h2 hT.le
  rw [mul_add, mul_div_cancel₀ _ hT.ne'] at h4
  simp only [softMin]
  linarith

/-- **More branches do not replace curvature.** With the cap `L`, the error against the parabola `m / 2 ‖z‖²` is at least
`(m - L) ‖x - y‖² / 16` on any set that contains `x`, `y` and their midpoint. -/
theorem error_of_cap {L m ε : ℝ} {f : E → ℝ} (hf : CurvatureCap L f) {K : Set E} {x y : E} (hx : x ∈ K) (hy : y ∈ K)
    (hxy : (1 / 2 : ℝ) • (x + y) ∈ K) (h : ∀ z ∈ K, |f z - m / 2 * ‖z‖ ^ 2| ≤ ε) : (m - L) * ‖x - y‖ ^ 2 / 16 ≤ ε := by
  have h1 := hf x y
  have h2 := norm_midpoint_sq x y 0
  simp only [sub_zero] at h2
  have h3 := (abs_le.mp (h _ hxy)).2
  rw [h2] at h3
  linarith [(abs_le.mp (h x hx)).1, (abs_le.mp (h y hy)).1]

end Cap

/-! ### Gibbs densities -/

/-- **An energy error of `ε`** changes the normalised density `exp (-f / T) / Z` by a factor between `exp (-2 ε / T)` and `exp (2 ε / T)`. By
symmetry one bound is enough. -/
theorem gibbs_ratio {X : Type*} [MeasurableSpace X] {μ : Measure X} [NeZero μ] {f g : X → ℝ} {T ε : ℝ} (hT : 0 < T) (h : ∀ x, |f x - g x| ≤ ε)
    (hf : Integrable (fun x => Real.exp (-f x / T)) μ) (hg : Integrable (fun x => Real.exp (-g x / T)) μ) (x : X) :
    Real.exp (-f x / T) / ∫ x, Real.exp (-f x / T) ∂μ ≤
      Real.exp (2 * ε / T) * (Real.exp (-g x / T) / ∫ x, Real.exp (-g x / T) ∂μ) := by
  have hZ : ∀ {k : X → ℝ}, Integrable (fun x => Real.exp (-k x / T)) μ → 0 < ∫ x, Real.exp (-k x / T) ∂μ := fun hk => integral_exp_pos hk
  have h1 : ∀ x, Real.exp (-f x / T) ≤ Real.exp (ε / T) * Real.exp (-g x / T) := fun x => by
    rw [← Real.exp_add, ← add_div]
    have := (abs_le.mp (h x)).1
    gcongr
    linarith
  have h2 : ∀ x, Real.exp (-g x / T) ≤ Real.exp (ε / T) * Real.exp (-f x / T) := fun x => by
    rw [← Real.exp_add, ← add_div]
    have := (abs_le.mp (h x)).2
    gcongr
    linarith
  have h3 : ∫ x, Real.exp (-g x / T) ∂μ ≤ Real.exp (ε / T) * ∫ x, Real.exp (-f x / T) ∂μ := by
    rw [← integral_const_mul]
    exact integral_mono hg (hf.const_mul _) h2
  rw [show 2 * ε / T = ε / T + ε / T by ring, Real.exp_add, div_le_iff₀ (hZ hf)]
  have hg' := hZ hg
  calc _ ≤ Real.exp (ε / T) * Real.exp (-g x / T) := h1 x
    _ = Real.exp (ε / T) * (Real.exp (-g x / T) / ∫ x, Real.exp (-g x / T) ∂μ) * ∫ x, Real.exp (-g x / T) ∂μ := by
        rw [mul_assoc, div_mul_cancel₀ _ hg'.ne']
    _ ≤ Real.exp (ε / T) * (Real.exp (-g x / T) / ∫ x, Real.exp (-g x / T) ∂μ) * (Real.exp (ε / T) * ∫ x, Real.exp (-f x / T) ∂μ) := by gcongr
    _ = _ := by ring

end Lenticulum.SwitchDensity
