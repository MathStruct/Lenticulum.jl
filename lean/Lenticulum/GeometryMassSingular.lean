import Lenticulum.GeometryMassFibres
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic

/-!
# Geometry and mass, III: singular roots and crossings

Vault note: `Relation Learners/Geometry and Mass of a Relation`. Where the derivative of the residual is singular the volume correction of `tendsto_mass` divides by zero.

* `tendsto_singular_root`, `share_to_singular`: a root with a singular derivative takes the whole mass in the limit. `cubic_share`, `circle_fold`: examples.
* `integral_homogeneous`, `isolated_point`: how the mass scales for a homogeneous residual; an isolated point can weigh as much as a curve.
* `crossMass_atTop`, `crossMass_away_le`, `cross_share_tendsto`: for `x y = 0` in a square the law concentrates at the crossing.
* `crossMass_corrected`: with the coarea factor in the energy the mass tends to the length of the two lines.
-/

open MeasureTheory Filter Set Metric Module
open scoped Topology InnerProductSpace ENNReal

namespace Lenticulum.GeometryMass

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] [FiniteDimensional ℝ V] [MeasurableSpace V] [BorelSpace V]

/-! ### A root where the derivative is singular -/

/-- Where a singular map stays small there is room for any volume. -/
theorem exists_large_set {A : V →L[ℝ] V} (hd : A.det = 0) (M : ℝ) : ∃ T : Set V, MeasurableSet T ∧ volume T < ∞ ∧ (∀ t ∈ T, ‖A t‖ ≤ 1) ∧ M < volume.real T := by
  obtain ⟨v, hv, hv0⟩ := Submodule.exists_mem_ne_zero_of_ne_bot (LinearMap.det_eq_zero_iff_ker_ne_bot.1 (show LinearMap.det (A : V →ₗ[ℝ] V) = 0 from hd))
  have hAv : A v = 0 := LinearMap.mem_ker.1 hv
  obtain ⟨δ, hδ, hball⟩ := Metric.mem_nhds_iff.1 ((A.continuous.norm.tendsto 0).eventually_lt_const (show ‖A 0‖ < 1 by simp))
  have hvn : 0 < ‖v‖ := norm_pos_iff.2 hv0
  set w : V := (2 * δ / ‖v‖) • v with hw
  have hwn : ‖w‖ = 2 * δ := by rw [hw, norm_smul, Real.norm_eq_abs, abs_of_pos (by positivity)]; field_simp
  have hAw : A w = 0 := by rw [hw, map_smul, hAv, smul_zero]
  have hβ : 0 < volume.real (ball (0 : V) δ) := ENNReal.toReal_pos (measure_ball_pos _ _ hδ).ne' measure_ball_lt_top.ne
  obtain ⟨N, hN⟩ := exists_nat_gt (M / volume.real (ball (0 : V) δ))
  have hdisj : ((Finset.range N : Finset ℕ) : Set ℕ).PairwiseDisjoint fun n : ℕ => ball ((n : ℝ) • w) δ := fun a _ b _ hab => by
    refine ball_disjoint_ball ?_
    rw [dist_eq_norm, ← sub_smul, norm_smul, hwn, Real.norm_eq_abs]
    have : (1 : ℝ) ≤ |(a : ℝ) - b| := by
      have h1 : (a : ℤ) - b ≠ 0 := sub_ne_zero.2 (by exact_mod_cast hab)
      exact_mod_cast Int.one_le_abs h1
    nlinarith
  refine ⟨⋃ n ∈ Finset.range N, ball ((n : ℝ) • w) δ, Finset.measurableSet_biUnion _ fun _ _ => measurableSet_ball, ?_, ?_, ?_⟩
  · exact (measure_biUnion_finset_le _ _).trans_lt (ENNReal.sum_lt_top.2 fun _ _ => measure_ball_lt_top)
  · intro t ht
    obtain ⟨n, -, hn⟩ := mem_iUnion₂.1 ht
    have h1 : t - (n : ℝ) • w ∈ ball (0 : V) δ := by rwa [mem_ball_zero_iff, ← dist_eq_norm]
    have h2 : ‖A (t - (n : ℝ) • w)‖ < 1 := hball h1
    rw [map_sub, map_smul, hAw, smul_zero, sub_zero] at h2
    exact h2.le
  · rw [measureReal_biUnion_finset hdisj (fun _ _ => measurableSet_ball) (fun _ _ => measure_ball_lt_top.ne)]
    have : ∀ n : ℕ, volume.real (ball ((n : ℝ) • w) δ) = volume.real (ball (0 : V) δ) := fun n => by
      rw [measureReal_def, Measure.addHaar_ball_center, ← measureReal_def]
    simp only [this, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    rwa [div_lt_iff₀ hβ] at hN

/-- **A singular root takes everything.** If the derivative at a root is singular and `f` is positive there, the scaled mass near the root is unbounded as the width goes
to zero. So a nonzero determinant is not only what the proof of `tendsto_root` needs. -/
theorem tendsto_singular_root {r : V → V} {f : V → ℝ} {S : Set V} {c : V} {A : V →L[ℝ] V} {C : ℝ} (hS : MeasurableSet S) (hc : S ∈ 𝓝 c) (h0 : r c = 0)
    (hA : HasFDerivAt r A c) (hd : A.det = 0) (hrm : AEStronglyMeasurable r (volume.restrict S)) (hi : IntegrableOn f S) (hf : ContinuousAt f c) (hfc : 0 < f c)
    (hf0 : ∀ x ∈ S, 0 ≤ f x) (hC : ∀ x ∈ S, f x ≤ C) : Tendsto (mass r f S) (𝓝[>] 0) atTop := by
  refine tendsto_atTop.2 fun M => ?_
  set g : ℝ := Real.exp (-(1 / 2)) with hg
  have hg0 : 0 < g := Real.exp_pos _
  obtain ⟨T, hTm, hTf, hT, hTM⟩ := exists_large_set hd (M / (g * f c))
  have hTint : IntegrableOn (fun t => gauss (A t) * f c) T := by
    refine Integrable.mono' (integrableOn_const (C := f c) hTf.ne) ((continuous_gauss.comp A.continuous).mul_const _).aestronglyMeasurable
      (Eventually.of_forall fun t => ?_)
    rw [Real.norm_eq_abs, abs_of_pos (mul_pos (gauss_pos _) hfc)]
    exact mul_le_of_le_one_left hfc.le (gauss_le_one _)
  have h1 : M < ∫ t in T, gauss (A t) * f c := by
    calc M < volume.real T * (g * f c) := by rwa [div_lt_iff₀ (by positivity)] at hTM
      _ = ∫ _ in T, g * f c := by rw [setIntegral_const, smul_eq_mul]
      _ ≤ _ := by
        refine setIntegral_mono_on (integrableOn_const hTf.ne) hTint hTm fun t ht => mul_le_mul_of_nonneg_right ?_ hfc.le
        rw [hg, gauss]
        refine Real.exp_le_exp.2 ?_
        nlinarith [pow_le_pow_left₀ (norm_nonneg (A t)) (hT t ht) 2]
  have hC0 : 0 ≤ C := (hf0 c (mem_of_mem_nhds hc)).trans (hC c (mem_of_mem_nhds hc))
  have h2 : Tendsto (fun σ : ℝ => ∫ t in T, S.indicator (fun x => gauss (σ⁻¹ • r x) * f x) (c + σ • t)) (𝓝[>] 0) (𝓝 (∫ t in T, gauss (A t) * f c)) := by
    refine tendsto_integral_filter_of_dominated_convergence (fun _ => C) ?_ ?_ (integrableOn_const hTf.ne) ?_
    · filter_upwards [self_mem_nhdsWithin] with σ hσ
      exact (measurable_shifted ((aestronglyMeasurable_indicator_iff hS).2 (measurable_scaled hrm hi.aestronglyMeasurable σ)) c hσ).restrict
    · refine Eventually.of_forall fun σ => Eventually.of_forall fun t => ?_
      by_cases h : c + σ • t ∈ S
      · rw [indicator_of_mem h, Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (gauss_pos _).le (hf0 _ h))]
        exact (mul_le_of_le_one_left (hf0 _ h) (gauss_le_one _)).trans (hC _ h)
      · rw [indicator_of_notMem h, norm_zero]
        exact hC0
    · exact Eventually.of_forall fun t => indicator_tendsto h0 hA hc hf t
  filter_upwards [h2.eventually_const_lt h1, self_mem_nhdsWithin] with σ h3 hσ
  have hσ' : (0 : ℝ) < σ := hσ
  rw [mass_eq hS c hσ']
  refine h3.le.trans (setIntegral_le_integral ?_ (Eventually.of_forall fun t => ?_))
  · have h4 := (integrable_indicator_iff hS).2 (integrableOn_scaled hrm hi σ)
    exact (h4.comp_add_left c).comp_smul hσ'.ne'
  · exact indicator_nonneg (fun x hx => mul_nonneg (gauss_pos _).le (hf0 x hx)) _

/-- So every part of the answers with regular roots only loses its share. -/
theorem share_to_singular {m m' : ℝ → ℝ} {a : ℝ} (h : Tendsto m (𝓝[>] 0) atTop) (h' : Tendsto m' (𝓝[>] 0) (𝓝 a)) :
    Tendsto (fun σ => m' σ / (m σ + m' σ)) (𝓝[>] 0) (𝓝 0) := h'.div_atTop (h.atTop_add h')

/-! ### Examples on the line -/

theorem hasFDerivAt_line {r : ℝ → ℝ} {a x : ℝ} (h : HasDerivAt r a x) : HasFDerivAt r (ContinuousLinearMap.toSpanSingleton ℝ a) x := h.hasFDerivAt

theorem hasDerivAt_cubic (c : ℝ) : HasDerivAt (fun x : ℝ => x ^ 3 - x) (3 * c ^ 2 - 1) c := by
  have h := (hasDerivAt_pow 3 c).sub (hasDerivAt_id c)
  norm_num at h
  exact h

/-- The cubic `x³ - x` satisfies the assumptions of `tendsto_mass` on `[-2, 2]`. -/
theorem cubic_regular : Regular (fun x : ℝ => x ^ 3 - x) (fun c => ContinuousLinearMap.toSpanSingleton ℝ (3 * c ^ 2 - 1)) (Icc (-2) 2) {-1, 0, 1} where
  compact := isCompact_Icc
  continuousOn := by fun_prop
  zeros x _ := by
    simp only [Finset.mem_insert, Finset.mem_singleton]
    constructor
    · intro h
      have : (x + 1) * (x * (x - 1)) = 0 := by linarith [show (x + 1) * (x * (x - 1)) = x ^ 3 - x by ring]
      rcases mul_eq_zero.1 this with h1 | h1
      · exact Or.inl (by linarith)
      · rcases mul_eq_zero.1 h1 with h2 | h2
        · exact Or.inr (Or.inl h2)
        · exact Or.inr (Or.inr (by linarith))
    · rintro (rfl | rfl | rfl) <;> norm_num
  interior c hc := by
    simp only [Finset.mem_insert, Finset.mem_singleton] at hc
    rcases hc with rfl | rfl | rfl <;> exact Icc_mem_nhds (by norm_num) (by norm_num)
  deriv c _ := hasFDerivAt_line (hasDerivAt_cubic c)
  det c hc := by
    rw [ContinuousLinearMap.det_toSpanSingleton]
    simp only [Finset.mem_insert, Finset.mem_singleton] at hc
    rcases hc with rfl | rfl | rfl <;> norm_num

/-- **The middle root of the cubic gets half of the mass**, not a third: the slopes at `-1, 0, 1` are `2, -1, 2`. -/
theorem cubic_share : Tendsto (fun σ => mass (fun x : ℝ => x ^ 3 - x) (fun _ => 1) (Icc (-(1 / 2)) (1 / 2)) σ / mass (fun x : ℝ => x ^ 3 - x) (fun _ => 1) (Icc (-2) 2) σ)
    (𝓝[>] 0) (𝓝 (1 / 2)) := by
  have h' : Regular (fun x : ℝ => x ^ 3 - x) (fun c => ContinuousLinearMap.toSpanSingleton ℝ (3 * c ^ 2 - 1)) (Icc (-(1 / 2)) (1 / 2)) {0} :=
    { compact := isCompact_Icc
      continuousOn := by fun_prop
      zeros := fun x hx => by
        rw [Finset.mem_singleton]
        constructor
        · intro h
          have : x * (x ^ 2 - 1) = 0 := by linarith [show x * (x ^ 2 - 1) = x ^ 3 - x by ring]
          rcases mul_eq_zero.1 this with h1 | h1
          · exact h1
          · nlinarith [hx.1, hx.2]
        · rintro rfl; norm_num
      interior := fun c hc => by rw [Finset.mem_singleton.1 hc]; exact Icc_mem_nhds (by norm_num) (by norm_num)
      deriv := fun c _ => hasFDerivAt_line (hasDerivAt_cubic c)
      det := fun c hc => by rw [Finset.mem_singleton.1 hc, ContinuousLinearMap.det_toSpanSingleton]; norm_num }
  have hs : ∑ c ∈ ({-1, 0, 1} : Finset ℝ), (1 : ℝ) / |(ContinuousLinearMap.toSpanSingleton ℝ (3 * c ^ 2 - 1)).det| = 2 := by
    simp only [ContinuousLinearMap.det_toSpanSingleton]
    rw [Finset.sum_insert (by norm_num), Finset.sum_insert (by norm_num), Finset.sum_singleton]
    norm_num
  have h := tendsto_share cubic_regular h' (f := fun _ => 1) continuousOn_const continuousOn_const (by rw [hs]; norm_num)
  rw [hs, Finset.sum_singleton, ContinuousLinearMap.det_toSpanSingleton] at h
  simpa using h

/-- **A fold of a regular relation.** The circle `x² + y² = 1` is regular everywhere, but on the clamp `x = 1` the residual in `y` is `y²`, and its root is singular:
the correction of this polarity fails at a point where that of the joint law does not. -/
theorem circle_fold : HasFDerivAt (fun p : ℝ × ℝ => p.1 ^ 2 + p.2 ^ 2 - 1) ((2 : ℝ) • ContinuousLinearMap.fst ℝ ℝ ℝ) (1, 0) ∧
    Tendsto (mass (fun y : ℝ => (1 : ℝ) ^ 2 + y ^ 2 - 1) (fun _ => 1) (Icc (-1) 1)) (𝓝[>] 0) atTop := by
  constructor
  · have h := ((hasFDerivAt_fst (𝕜 := ℝ) (E := ℝ) (F := ℝ) (p := (1, 0))).pow 2).add ((hasFDerivAt_snd (𝕜 := ℝ) (E := ℝ) (F := ℝ) (p := (1, 0))).pow 2) |>.sub_const 1
    refine h.congr_fderiv ?_
    ext <;> simp
  · refine tendsto_singular_root (c := 0) (A := ContinuousLinearMap.toSpanSingleton ℝ 0) (C := 1) measurableSet_Icc (Icc_mem_nhds (by norm_num) (by norm_num)) (by norm_num)
      (hasFDerivAt_line ?_) (by rw [ContinuousLinearMap.det_toSpanSingleton]) (by fun_prop) (integrableOn_const (by simp)) continuousAt_const one_pos
      (fun _ _ => zero_le_one) (fun _ _ => le_rfl)
    simpa using (((hasDerivAt_pow 2 (0 : ℝ)).const_add 1).sub_const 1)

/-! ### Homogeneous residuals -/

/-- **How the mass of a homogeneous residual scales** with the width `σ = t ^ d`: like `t` to the number `n` of unknowns. With `m` equations the scaled mass is
`σ ^ (n / d - m)` times a constant. -/
theorem integral_homogeneous {W : Type*} [NormedAddCommGroup W] [NormedSpace ℝ W] {r : V → W} {d : ℕ} (hr : ∀ t : ℝ, 0 < t → ∀ x, r (t • x) = t ^ d • r x) {t : ℝ}
    (ht : 0 < t) : ∫ x, gauss ((t ^ d)⁻¹ • r x) = t ^ finrank ℝ V * ∫ x, gauss (r x) := by
  have h := Measure.integral_comp_smul (volume : Measure V) (fun x => gauss ((t ^ d)⁻¹ • r x)) t
  simp only [hr t ht, inv_smul_smul₀ (pow_ne_zero d ht.ne')] at h
  rw [h, abs_of_pos (inv_pos.2 (pow_pos ht _)), smul_eq_mul, mul_inv_cancel_left₀ (pow_pos ht _).ne']

/-- **An isolated point with the mass of a curve.** One equation `‖x‖² = 0` in the plane has one solution, a set of length zero. Its scaled mass is a positive constant at
every width, like that of a curve. -/
theorem isolated_point (h2 : finrank ℝ V = 2) : {x : V | ‖x‖ ^ 2 = 0} = {0} ∧
    ∃ a > 0, ∀ σ > 0, σ⁻¹ * ∫ x : V, gauss (σ⁻¹ • ‖x‖ ^ 2) = a := by
  refine ⟨by ext x; simp, ∫ x : V, gauss (‖x‖ ^ 2), ?_, fun σ hσ => ?_⟩
  · have hc : Continuous fun x : V => gauss (‖x‖ ^ 2) := continuous_gauss.comp (by fun_prop)
    have hi : Integrable fun x : V => gauss (‖x‖ ^ 2) := by
      refine Integrable.mono' ((integrable_exp_sq (V := V) one_pos).const_mul (Real.exp (1 / 2))) hc.aestronglyMeasurable (Eventually.of_forall fun x => ?_)
      rw [Real.norm_eq_abs, abs_of_pos (gauss_pos _), gauss, ← Real.exp_add]
      refine Real.exp_le_exp.2 ?_
      rw [Real.norm_eq_abs, sq_abs]
      nlinarith [sq_nonneg (‖x‖ ^ 2 - 1)]
    rw [gt_iff_lt, integral_pos_iff_support_of_nonneg (fun x => (gauss_pos _).le) hi]
    rw [show Function.support (fun x : V => gauss (‖x‖ ^ 2)) = univ from eq_univ_of_forall fun x => (gauss_pos _).ne']
    exact Measure.measure_univ_pos.2 (NeZero.ne _)
  · have h := integral_homogeneous (V := V) (W := ℝ) (r := fun x => ‖x‖ ^ 2) (d := 2) (fun t ht x => by
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos ht, mul_pow, smul_eq_mul]) (Real.sqrt_pos.2 hσ)
    rw [h2, Real.sq_sqrt hσ.le] at h
    rw [h, inv_mul_cancel_left₀ hσ.ne']

/-! ### Two lines that cross: `x y = 0` -/

section Cross

/-- The square `[-1, 1]²`. -/
def box : Set (ℝ × ℝ) := Icc (-1) 1 ×ˢ Icc (-1) 1

/-- The scaled mass of the residual `x y` with the density `f`. Its zero set is the union of the two axes, and it is regular except at the origin. -/
noncomputable def crossMass (f : ℝ × ℝ → ℝ) (S : Set (ℝ × ℝ)) (σ : ℝ) : ℝ := σ⁻¹ * ∫ p in S, gauss (σ⁻¹ * (p.1 * p.2)) * f p

theorem isCompact_box : IsCompact box := isCompact_Icc.prod isCompact_Icc

theorem integrableOn_cross {f : ℝ × ℝ → ℝ} (hf : Continuous f) {S : Set (ℝ × ℝ)} (hS : S ⊆ box) (σ : ℝ) :
    IntegrableOn (fun p : ℝ × ℝ => gauss (σ⁻¹ * (p.1 * p.2)) * f p) S :=
  (((continuous_gauss.comp (by fun_prop)).mul hf).continuousOn.integrableOn_compact isCompact_box).mono_set hS

/-- **The mass near two crossing lines is unbounded**, at least like `log (1 / σ)`. The length of the lines in the square is `4`. -/
theorem crossMass_ge {σ : ℝ} (hσ : 0 < σ) (h1 : σ ≤ 1) : Real.exp (-(1 / 2)) * Real.log σ⁻¹ ≤ crossMass (fun _ => 1) box σ := by
  set T := regionBetween (fun _ => (0 : ℝ)) (fun x => σ / x) (Icc σ 1) with hT
  have hTbox : T ⊆ box := fun p hp => by
    have h2 : 0 < p.1 := hσ.trans_le hp.1.1
    have h3 : σ / p.1 ≤ 1 := (div_le_one h2).2 hp.1.1
    exact ⟨⟨by linarith, hp.1.2⟩, ⟨by linarith [hp.2.1], hp.2.2.le.trans h3⟩⟩
  have hint : IntegrableOn (fun x : ℝ => σ / x) (Icc σ 1) :=
    ContinuousOn.integrableOn_compact isCompact_Icc (continuousOn_const.div continuousOn_id fun x (hx : x ∈ Icc σ 1) => (hσ.trans_le hx.1).ne')
  have hTm : MeasurableSet T := measurableSet_regionBetween measurable_const (by fun_prop) measurableSet_Icc
  have hvol : volume.real T = σ * Real.log σ⁻¹ := by
    have h2 := volume_regionBetween_eq_integral (μ := (volume : Measure ℝ)) (f := fun _ => (0 : ℝ)) integrableOn_zero hint measurableSet_Icc
      (fun x hx => div_nonneg hσ.le (hσ.le.trans hx.1))
    have h3 : ∫ x in Icc σ 1, ((fun x => σ / x) - fun _ => (0 : ℝ) : ℝ → ℝ) x = σ * Real.log σ⁻¹ := by
      rw [integral_Icc_eq_integral_Ioc, ← intervalIntegral.integral_of_le h1]
      simp only [Pi.sub_apply, sub_zero, div_eq_mul_inv]
      rw [intervalIntegral.integral_const_mul, integral_inv_of_pos hσ one_pos, one_div]
    rw [h3] at h2
    rw [measureReal_def, Measure.volume_eq_prod, h2, ENNReal.toReal_ofReal]
    exact mul_nonneg hσ.le (Real.log_nonneg ((one_le_inv₀ hσ).2 h1))
  have h2 : ∫ _ in T, Real.exp (-(1 / 2)) ≤ ∫ p in T, gauss (σ⁻¹ * (p.1 * p.2)) * 1 := by
    refine setIntegral_mono_on (integrableOn_const ((measure_mono hTbox).trans_lt isCompact_box.measure_lt_top).ne)
      (integrableOn_cross continuous_const hTbox σ) hTm fun p hp => ?_
    have h3 : 0 < p.1 := hσ.trans_le hp.1.1
    have h4 : p.1 * p.2 < σ := by
      have := hp.2.2
      rwa [lt_div_iff₀ h3, mul_comm] at this
    have h5 : 0 < p.1 * p.2 := mul_pos h3 hp.2.1
    rw [mul_one, gauss]
    refine Real.exp_le_exp.2 ?_
    rw [Real.norm_eq_abs, abs_of_pos (mul_pos (inv_pos.2 hσ) h5)]
    have h6 : σ⁻¹ * (p.1 * p.2) ≤ 1 := by rw [inv_mul_le_iff₀ hσ]; linarith
    nlinarith [pow_le_pow_left₀ (mul_pos (inv_pos.2 hσ) h5).le h6 2]
  have h3 := setIntegral_mono_set (integrableOn_cross (f := fun _ => 1) continuous_const Subset.rfl σ)
    (Eventually.of_forall fun p => mul_nonneg (gauss_pos _).le zero_le_one) (Eventually.of_forall fun _ h => hTbox h)
  rw [setIntegral_const, hvol, smul_eq_mul] at h2
  rw [crossMass, le_inv_mul_iff₀ hσ]
  linarith

theorem crossMass_atTop : Tendsto (crossMass (fun _ => 1) box) (𝓝[>] 0) atTop := by
  refine tendsto_atTop_mono' _ ?_ ((Real.tendsto_log_atTop.comp tendsto_inv_nhdsGT_zero).const_mul_atTop (Real.exp_pos (-(1 / 2))))
  filter_upwards [Ioc_mem_nhdsGT one_pos] with σ hσ
  exact crossMass_ge hσ.1 hσ.2

/-- The part of the square that is not close to the crossing. -/
def away (ε : ℝ) : Set (ℝ × ℝ) := box ∩ {p | ε ≤ |p.1| ∨ ε ≤ |p.2|}

theorem integral_gauss_line {b : ℝ} (hb : 0 < b) : ∫ y : ℝ, gauss (b * y) = total ℝ / b := by
  have h := Measure.integral_comp_smul (volume : Measure ℝ) (gauss : ℝ → ℝ) b
  simp only [smul_eq_mul, finrank_self, pow_one, abs_of_pos (inv_pos.2 hb)] at h
  rw [h, total, inv_mul_eq_div]

/-- **Away from the crossing the mass stays bounded.** -/
theorem crossMass_away_le {ε σ : ℝ} (hε : 0 < ε) (hσ : 0 < σ) : crossMass (fun _ => 1) (away ε) σ ≤ 4 * total ℝ / ε := by
  have hb : 0 < σ⁻¹ * ε := by positivity
  set g : ℝ → ℝ := (Icc (-1 : ℝ) 1).indicator fun _ => 1 with hg
  have hg1 : Integrable g := (integrable_indicator_iff measurableSet_Icc).2 (integrableOn_const (by simp))
  have hg2 : ∫ x, g x = 2 := by rw [hg, integral_indicator measurableSet_Icc, setIntegral_const]; norm_num [measureReal_def]
  have hG : Integrable fun y : ℝ => gauss (σ⁻¹ * ε * y) := integrable_gauss.comp_mul_left' hb.ne'
  have hm : MeasurableSet (away ε) := isCompact_box.measurableSet.inter
    ((measurableSet_le measurable_const (measurable_fst.norm)).union (measurableSet_le measurable_const (measurable_snd.norm)))
  have hI1 : Integrable fun p : ℝ × ℝ => g p.1 * gauss (σ⁻¹ * ε * p.2) := hg1.mul_prod hG
  have hI2 : Integrable fun p : ℝ × ℝ => gauss (σ⁻¹ * ε * p.1) * g p.2 := hG.mul_prod hg1
  have hg0 : ∀ x, 0 ≤ g x := fun x => indicator_nonneg (fun _ _ => zero_le_one) x
  have key : ∀ a b : ℝ, ε ≤ |a| → gauss (σ⁻¹ * (a * b)) ≤ gauss (σ⁻¹ * ε * b) := fun a b h => by
    refine gauss_anti ?_
    simp only [Real.norm_eq_abs, abs_mul, abs_of_pos (inv_pos.2 hσ), abs_of_pos hε, mul_assoc]
    gcongr
  have h1 : ∫ p in away ε, gauss (σ⁻¹ * (p.1 * p.2)) * 1 ≤ ∫ p : ℝ × ℝ, (g p.1 * gauss (σ⁻¹ * ε * p.2) + gauss (σ⁻¹ * ε * p.1) * g p.2) := by
    refine (setIntegral_mono_on (integrableOn_cross continuous_const inter_subset_left σ) (hI1.add hI2).integrableOn hm fun p hp => ?_).trans
      (setIntegral_le_integral (hI1.add hI2) (Eventually.of_forall fun p =>
        add_nonneg (mul_nonneg (hg0 _) (gauss_pos _).le) (mul_nonneg (gauss_pos _).le (hg0 _))))
    have e1 : g p.1 = 1 := indicator_of_mem hp.1.1 _
    have e2 : g p.2 = 1 := indicator_of_mem hp.1.2 _
    simp only [Pi.add_apply, e1, e2, one_mul, mul_one]
    rcases hp.2 with h | h
    · linarith [key p.1 p.2 h, gauss_pos (σ⁻¹ * ε * p.1)]
    · have := key p.2 p.1 h
      rw [mul_comm p.2] at this
      linarith [gauss_pos (σ⁻¹ * ε * p.2)]
  have h2 : ∫ p : ℝ × ℝ, (g p.1 * gauss (σ⁻¹ * ε * p.2) + gauss (σ⁻¹ * ε * p.1) * g p.2) = 4 * (total ℝ / (σ⁻¹ * ε)) := by
    rw [integral_add hI1 hI2, Measure.volume_eq_prod, integral_prod_mul g fun y => gauss (σ⁻¹ * ε * y), integral_prod_mul (fun y => gauss (σ⁻¹ * ε * y)) g, hg2,
      integral_gauss_line hb]
    ring
  rw [crossMass, inv_mul_le_iff₀ hσ]
  refine (h1.trans_eq h2).trans_eq ?_
  field_simp

/-- **The law concentrates at the crossing**: the share of everything at a distance from it goes to zero. The zero set is still both lines. -/
theorem cross_share_tendsto {ε : ℝ} (hε : 0 < ε) : Tendsto (fun σ => crossMass (fun _ => 1) (away ε) σ / crossMass (fun _ => 1) box σ) (𝓝[>] 0) (𝓝 0) := by
  have h1 : Tendsto (fun σ => 4 * total ℝ / ε / crossMass (fun _ => 1) box σ) (𝓝[>] 0) (𝓝 0) := tendsto_const_nhds.div_atTop crossMass_atTop
  refine squeeze_zero' ?_ ?_ h1
  · filter_upwards [crossMass_atTop.eventually_gt_atTop 0, self_mem_nhdsWithin] with σ h2 hσ
    exact div_nonneg (mul_nonneg (inv_nonneg.2 (le_of_lt hσ)) (integral_nonneg fun p => mul_nonneg (gauss_pos _).le zero_le_one)) h2.le
  · filter_upwards [crossMass_atTop.eventually_gt_atTop 0, self_mem_nhdsWithin] with σ h2 hσ
    exact div_le_div_of_nonneg_right (crossMass_away_le hε hσ) h2.le

/-- The size of the gradient of `x y`, its coarea factor. -/
noncomputable def slope (p : ℝ × ℝ) : ℝ := √(p.1 ^ 2 + p.2 ^ 2)

theorem continuous_slope : Continuous slope := by unfold slope; fun_prop

/-- One of the two lines, with the points `S` closer to it than to the other one. -/
theorem half_tendsto {S : Set (ℝ × ℝ)} (hS : MeasurableSet S) (hle : ∀ p ∈ S, |p.2| ≤ |p.1|) (hnear : ∀ u : ℝ, u ≠ 0 → Prod.mk u ⁻¹' S ∈ 𝓝 (0 : ℝ)) :
    Tendsto (crossMass slope ((Icc (-1) 1 ×ˢ univ) ∩ S)) (𝓝[>] 0) (𝓝 (total ℝ * 2)) := by
  have hne : ∀ᵐ u ∂(volume.restrict (Icc (-1 : ℝ) 1)), u ≠ 0 := ae_restrict_of_ae (Measure.ae_ne volume 0)
  have hslope : ∀ u v : ℝ, |v| ≤ |u| → slope (u, v) ≤ 2 * |u| := fun u v h => by
    refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
    nlinarith [sq_abs u, sq_abs v, abs_nonneg u, abs_nonneg v]
  have hS0 : ∀ u : ℝ, slope (u, 0) = |u| := fun u => by simp [slope, Real.sqrt_sq_eq_abs]
  have hquot : ∀ᵐ u ∂(volume.restrict (Icc (-1 : ℝ) 1)), 2 * |u| / |u| ^ finrank ℝ ℝ = 2 := by
    filter_upwards [hne] with u hu
    rw [finrank_self, pow_one, mul_div_cancel_right₀ _ (abs_ne_zero.2 hu)]
  have h := tendsto_tube (ν := volume.restrict (Icc (-1 : ℝ) 1)) (r := fun u v => u * v) (f := fun u v => slope (u, v)) (S := S) (c := fun _ => 0)
    (A := fun u => ContinuousLinearMap.toSpanSingleton ℝ u) (κ := fun u => |u|) (C := fun u => 2 * |u|) hS (by fun_prop) continuous_slope.measurable
    (hne.mono hnear) (Eventually.of_forall fun u => mul_zero u)
    (Eventually.of_forall fun u => hasFDerivAt_line (by simpa using (hasDerivAt_id (0 : ℝ)).const_mul u))
    (hne.mono fun u hu => by rwa [ContinuousLinearMap.det_toSpanSingleton]) (hne.mono fun u hu => abs_pos.2 hu)
    (Eventually.of_forall fun u v _ => by rw [sub_zero, norm_mul, Real.norm_eq_abs, Real.norm_eq_abs])
    (Eventually.of_forall fun u => (continuous_slope.comp (by fun_prop : Continuous fun v : ℝ => (u, v))).continuousAt)
    (Eventually.of_forall fun u v huv => by rw [abs_of_nonneg (show 0 ≤ slope (u, v) from Real.sqrt_nonneg _)]; exact hslope u v (hle _ huv))
    ((integrable_const (2 : ℝ)).congr (hquot.mono fun u hu => hu.symm))
  have h2 : ∫ u in Icc (-1 : ℝ) 1, slope (u, 0) / |(ContinuousLinearMap.toSpanSingleton ℝ u).det| = 2 := by
    rw [integral_congr_ae (g := fun _ => (1 : ℝ)) (hne.mono fun u hu => ?_), setIntegral_const]
    · norm_num [measureReal_def]
    · simp only [hS0, ContinuousLinearMap.det_toSpanSingleton]
      exact div_self (abs_ne_zero.2 hu)
  rw [h2] at h
  refine h.congr fun σ => ?_
  have hsub : (Icc (-1 : ℝ) 1 ×ˢ univ) ∩ S ⊆ box := fun p hp => ⟨hp.1.1, abs_le.1 ((hle p hp.2).trans (abs_le.2 hp.1.1))⟩
  have hF := integrableOn_cross continuous_slope hsub σ
  rw [crossMass, ← setIntegral_indicator hS, Measure.volume_eq_prod, setIntegral_prod]
  · rw [← integral_const_mul]
    refine integral_congr_ae (Eventually.of_forall fun u => ?_)
    simp only [mass, finrank_self, pow_one, setIntegral_univ]
    rw [← integral_indicator (hS.preimage measurable_prodMk_left)]
    rfl
  · rw [← Measure.volume_eq_prod]
    rwa [IntegrableOn, integrable_indicator_iff hS, IntegrableOn, Measure.restrict_restrict hS, inter_comm]

/-- **With the coarea factor in the energy the crossing is repaired**: the scaled mass in the square tends to the length `4` of the two lines, times the constant of
the Gaussian. -/
theorem crossMass_corrected : Tendsto (crossMass slope box) (𝓝[>] 0) (𝓝 (total ℝ * 4)) := by
  set S₁ : Set (ℝ × ℝ) := {p | |p.2| ≤ |p.1|} with hS₁
  set S₂ : Set (ℝ × ℝ) := {p | |p.2| < |p.1|} with hS₂
  have hm₁ : MeasurableSet S₁ := measurableSet_le (by fun_prop) (by fun_prop)
  have hm₂ : MeasurableSet S₂ := measurableSet_lt (by fun_prop) (by fun_prop)
  have hn₂ : ∀ u : ℝ, u ≠ 0 → Prod.mk u ⁻¹' S₂ ∈ 𝓝 (0 : ℝ) := fun u hu =>
    (continuous_abs.tendsto (0 : ℝ)).eventually_lt_const (by rw [abs_zero]; exact abs_pos.2 hu)
  have h1 := half_tendsto hm₁ (fun p hp => hp) fun u hu => mem_of_superset (hn₂ u hu) fun v (hv : |v| < |u|) => (hv.le : |v| ≤ |u|)
  have h2 := half_tendsto hm₂ (fun p hp => le_of_lt hp) hn₂
  have h3 := h1.add h2
  rw [show total ℝ * 2 + total ℝ * 2 = total ℝ * 4 by ring] at h3
  refine h3.congr fun σ => ?_
  have hF := integrableOn_cross continuous_slope Subset.rfl σ
  have e1 : (Icc (-1 : ℝ) 1 ×ˢ univ) ∩ S₁ = box ∩ S₁ := by
    ext p
    exact ⟨fun hp => ⟨⟨hp.1.1, abs_le.1 (le_trans hp.2 (abs_le.2 hp.1.1))⟩, hp.2⟩, fun hp => ⟨⟨hp.1.1, mem_univ _⟩, hp.2⟩⟩
  have e2 : (Prod.swap : ℝ × ℝ → ℝ × ℝ) ⁻¹' ((Icc (-1 : ℝ) 1 ×ˢ univ) ∩ S₂) = box \ S₁ := by
    ext p
    constructor
    · intro hp
      have h4 : |p.1| < |p.2| := hp.2
      exact ⟨⟨abs_le.1 (h4.le.trans (abs_le.2 hp.1.1)), hp.1.1⟩, not_le.2 h4⟩
    · intro hp
      exact ⟨⟨hp.1.2, mem_univ _⟩, (not_le.1 hp.2 : |p.1| < |p.2|)⟩
  have h5 : crossMass slope ((Icc (-1) 1 ×ˢ univ) ∩ S₂) σ = crossMass slope (box \ S₁) σ := by
    have h6 := (Measure.measurePreserving_swap (μ := (volume : Measure ℝ)) (ν := (volume : Measure ℝ))).setIntegral_preimage_emb
      (MeasurableEquiv.prodComm (α := ℝ) (β := ℝ)).measurableEmbedding (fun p : ℝ × ℝ => gauss (σ⁻¹ * (p.1 * p.2)) * slope p) ((Icc (-1) 1 ×ˢ univ) ∩ S₂)
    rw [e2] at h6
    have h7 : ∀ p : ℝ × ℝ, gauss (σ⁻¹ * (p.swap.1 * p.swap.2)) * slope p.swap = gauss (σ⁻¹ * (p.1 * p.2)) * slope p := fun p => by
      simp only [Prod.fst_swap, Prod.snd_swap, slope]
      rw [mul_comm p.2, add_comm (p.2 ^ 2)]
    simp only [h7] at h6
    exact congrArg (σ⁻¹ * ·) h6.symm
  rw [h5, e1, crossMass, crossMass, crossMass, ← mul_add, integral_inter_add_sdiff hm₁ hF]

end Cross

end Lenticulum.GeometryMass
