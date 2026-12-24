import Lenticulum.GaussianGame
import Lenticulum.LogConcave

/-!
# When inference is a proximal point

`vault/Relation Learners/Implicit Diffusion Learners.md` §4–§5. The answers of an implicit diffusion learner
are the stationary points of `𝓔 = Φ + ½‖ρ (z - z₀)‖²` over the clamped set.

* `lt_queryEnergy_of_stable`: a stable answer is a strict local minimiser, for every potential.
* `convexOn_nodePotential`: for a **log-concave data law** `Φ` is convex, at every choice of nodes.
* `isMinOn_of_isOptimal`, `isAnswer_unique_of_isOptimal`: so for such data and an optimal predictor every
  answer is the proximal point of `Φ`, a global minimiser, and there is only one.
-/

open MeasureTheory ProbabilityTheory Module Filter Topology
open scoped InnerProductSpace ENNReal

namespace Lenticulum

/-! ### Stable answers -/

section Stable

variable {ι : Type*} [Fintype ι] {Φ : EuclideanSpace ℝ ι → ℝ}
  {g : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι} {A : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι}
  {F : Set ι} {ρ : ι → ℝ} {z₀ z : EuclideanSpace ℝ ι}

/-- The answer is stable: `vᵀ J v > 0` for `J = A + diag(ρ²)` and every `v ≠ 0` on the free coordinates.
That is `sym(J_FF) ≻ 0`, the `stable` of the code. -/
def StableOn (F : Set ι) (A : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι) (ρ : ι → ℝ) : Prop :=
  ∀ v : EuclideanSpace ℝ ι, (∀ i ∉ F, v i = 0) → v ≠ 0 → 0 < ⟪v, A v⟫_ℝ + ∑ i, ρ i ^ 2 * v i ^ 2

/-- On the free coordinates a stable form is bounded below by a multiple of the square of the norm. -/
theorem StableOn.exists_lower_bound (h : StableOn F A ρ) : ∃ m > 0, ∀ v : EuclideanSpace ℝ ι,
    (∀ i ∉ F, v i = 0) → m * ‖v‖ ^ 2 ≤ ⟪v, A v⟫_ℝ + ∑ i, ρ i ^ 2 * v i ^ 2 := by
  set q : EuclideanSpace ℝ ι → ℝ := fun v => ⟪v, A v⟫_ℝ + ∑ i, ρ i ^ 2 * v i ^ 2 with hq
  have hqc : Continuous q := by fun_prop
  set S : Set (EuclideanSpace ℝ ι) := Metric.sphere 0 1 ∩ {v | ∀ i ∉ F, v i = 0} with hS
  have hSc : IsCompact S := by
    refine (isCompact_sphere _ _).inter_right ?_
    have : {v : EuclideanSpace ℝ ι | ∀ i ∉ F, v i = 0} = ⋂ i, ⋂ (_ : i ∉ F), {v | v i = 0} := by ext; simp
    rw [this]
    exact isClosed_iInter fun i => isClosed_iInter fun _ => isClosed_eq (by fun_prop) continuous_const
  have hhom : ∀ (c : ℝ) v, q (c • v) = c ^ 2 * q v := fun c v => by
    simp only [hq, map_smul, inner_smul_left, inner_smul_right, PiLp.smul_apply, smul_eq_mul, conj_trivial]
    rw [mul_add, Finset.mul_sum]
    congr 1
    · ring
    · exact Finset.sum_congr rfl fun i _ => by ring
  obtain ⟨m, hm, hmS⟩ : ∃ m > 0, ∀ v ∈ S, m ≤ q v := by
    rcases S.eq_empty_or_nonempty with he | hne
    · exact ⟨1, one_pos, fun v hv => by simp [he] at hv⟩
    · obtain ⟨v, hv, hmin⟩ := hSc.exists_isMinOn hne hqc.continuousOn
      have hv0 : v ≠ 0 := fun h0 => by have := hv.1; simp [h0] at this
      exact ⟨q v, h v hv.2 hv0, fun w hw => hmin hw⟩
  refine ⟨m, hm, fun v hv => ?_⟩
  rcases eq_or_ne v 0 with rfl | hv0
  · simp
  have hn : ‖v‖ ≠ 0 := norm_ne_zero_iff.2 hv0
  have h1 := hmS (‖v‖⁻¹ • v) ⟨by simp [norm_smul, hn], fun i hi => by simp [hv i hi]⟩
  rw [hhom, inv_pow, ← div_eq_inv_mul, le_div_iff₀ (by positivity)] at h1
  exact h1

/-- **A stable answer is a strict local minimiser** of the energy over the clamped set. The potential
need not be convex; its gradient `g` has to be differentiable at the answer. -/
theorem lt_queryEnergy_of_stable (hg : ∀ᶠ y in 𝓝 z, HasGradientAt Φ (g y) y) (hA : HasFDerivAt g A z)
    (hz : IsAnswer g F ρ z₀ z) (hs : StableOn F A ρ) :
    ∀ᶠ z' in 𝓝 z, IsClamped F z₀ z' → z' ≠ z → queryEnergy Φ ρ z₀ z < queryEnergy Φ ρ z₀ z' := by
  obtain ⟨m, hm, hq⟩ := hs.exists_lower_bound
  obtain ⟨r, hr, hball⟩ := Metric.eventually_nhds_iff_ball.1 (hg.and (hA.isLittleO.def (half_pos hm)))
  filter_upwards [Metric.ball_mem_nhds z hr] with z' hz' hcl hne
  set v := z' - z with hv
  have hvF : ∀ i ∉ F, v i = 0 := fun i hi => by simp [hv, hcl i hi, hz.1 i hi]
  have hv0 : 0 < ‖v‖ := norm_pos_iff.2 (sub_ne_zero.2 hne)
  have hin : ∀ t ∈ Set.Icc (0 : ℝ) 1, z + t • v ∈ Metric.ball z r := fun t ht => by
    rw [mem_ball_iff_norm, add_sub_cancel_left, norm_smul, Real.norm_of_nonneg ht.1]
    exact (mul_le_of_le_one_left (norm_nonneg _) ht.2).trans_lt (mem_ball_iff_norm.1 hz')
  -- the energy along the segment, and its derivative
  let ψ : ℝ → ℝ := fun t => queryEnergy Φ ρ z₀ (z + t • v)
  have hd : ∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivAt ψ
      (⟪g (z + t • v), v⟫_ℝ + ∑ i, ρ i ^ 2 * (z i + t * v i - z₀ i) * v i) t := fun t ht => by
    have hline : HasDerivAt (fun t : ℝ => z + t • v) v t := by
      simpa using ((hasDerivAt_id t).smul_const v).const_add z
    have h1 : HasDerivAt (fun t : ℝ => Φ (z + t • v)) ⟪g (z + t • v), v⟫_ℝ t := by
      simpa [Function.comp_def] using (hball _ (hin t ht)).1.hasFDerivAt.comp_hasDerivAt t hline
    have h2 : ∀ i, HasDerivAt (fun t : ℝ => ρ i ^ 2 * ((z + t • v) i - z₀ i) ^ 2)
        (ρ i ^ 2 * (2 * (z i + t * v i - z₀ i) * v i)) t := fun i => by
      have h3 : HasDerivAt (fun t : ℝ => z i + t * v i - z₀ i) (v i) t := by
        simpa using (((hasDerivAt_id t).mul_const (v i)).const_add (z i)).sub_const (z₀ i)
      simpa using (h3.pow 2).const_mul (ρ i ^ 2)
    refine (h1.add ((HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => h2 i).const_mul (1 / 2))).congr_deriv ?_
    rw [Finset.mul_sum]
    congr 1
    exact Finset.sum_congr rfl fun i _ => by ring
  -- at the answer the derivative vanishes
  have h0 : ⟪g z, v⟫_ℝ + ∑ i, ρ i ^ 2 * (z i - z₀ i) * v i = 0 := by
    rw [PiLp.inner_apply, ← Finset.sum_add_distrib]
    refine Finset.sum_eq_zero fun i _ => ?_
    by_cases hi : i ∈ F
    · simp only [RCLike.inner_apply, conj_trivial]
      linear_combination v i * hz.2 i hi
    · simp [hvF i hi]
  have hpos : ∀ t ∈ Set.Ioo (0 : ℝ) 1,
      0 < ⟪g (z + t • v), v⟫_ℝ + ∑ i, ρ i ^ 2 * (z i + t * v i - z₀ i) * v i := fun t ht => by
    have h1 := (hball _ (hin t ⟨ht.1.le, ht.2.le⟩)).2
    rw [add_sub_cancel_left, norm_smul, Real.norm_of_nonneg ht.1.le] at h1
    have h2 := (abs_le.1 (abs_real_inner_le_norm (g (z + t • v) - g z - A (t • v)) v)).1
    have h3 : ‖g (z + t • v) - g z - A (t • v)‖ * ‖v‖ ≤ m / 2 * (t * ‖v‖) * ‖v‖ := by gcongr
    have h4 : ⟪g (z + t • v) - g z - A (t • v), v⟫_ℝ =
        ⟪g (z + t • v), v⟫_ℝ - ⟪g z, v⟫_ℝ - t * ⟪v, A v⟫_ℝ := by
      rw [inner_sub_left, inner_sub_left, map_smul, real_inner_smul_left, real_inner_comm (A v) v]
    have h5 : ∑ i, ρ i ^ 2 * (z i + t * v i - z₀ i) * v i =
        ∑ i, ρ i ^ 2 * (z i - z₀ i) * v i + t * ∑ i, ρ i ^ 2 * v i ^ 2 := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    have h6 := mul_le_mul_of_nonneg_left (hq v hvF) ht.1.le
    have h7 : 0 < m / 2 * (t * ‖v‖) * ‖v‖ := by have := ht.1; positivity
    rw [h5]
    nlinarith
  have hmono : StrictMonoOn ψ (Set.Icc 0 1) := by
    refine strictMonoOn_of_deriv_pos (convex_Icc 0 1)
      (fun t ht => (hd t ht).continuousAt.continuousWithinAt) fun t ht => ?_
    rw [interior_Icc] at ht
    rw [(hd t ⟨ht.1.le, ht.2.le⟩).deriv]
    exact hpos t ht
  have := hmono (Set.left_mem_Icc.2 zero_le_one) (Set.right_mem_Icc.2 zero_le_one) zero_lt_one
  simpa [ψ, hv] using this

end Stable

/-! ### Log-concave data -/

section LogConcave

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The Gaussian density is log-concave. -/
theorem gaussianDensity_rpow_mul_le {σ : ℝ} (hσ : 0 < σ) {a b : ℝ} (ha : 0 < a) (hb : 0 < b)
    (hab : a + b = 1) (u v : E) :
    gaussianDensity σ u ^ a * gaussianDensity σ v ^ b ≤ gaussianDensity σ (a • u + b • v) := by
  unfold gaussianDensity
  set C := ((√(2 * Real.pi) * σ) ^ finrank ℝ E)⁻¹
  have hC : 0 < C := by positivity
  rw [Real.mul_rpow hC.le (Real.exp_pos _).le, Real.mul_rpow hC.le (Real.exp_pos _).le, mul_mul_mul_comm,
    ← Real.rpow_add hC, hab, Real.rpow_one, ← Real.exp_mul, ← Real.exp_mul, ← Real.exp_add]
  refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) hC.le
  have h : ‖a • u + b • v‖ ^ 2 ≤ a * ‖u‖ ^ 2 + b * ‖v‖ ^ 2 := by
    have h1 : ‖a • u + b • v‖ ≤ a * ‖u‖ + b * ‖v‖ := by
      refine (norm_add_le _ _).trans_eq ?_
      rw [norm_smul, norm_smul, Real.norm_of_nonneg ha.le, Real.norm_of_nonneg hb.le]
    have h2 : (a * ‖u‖ + b * ‖v‖) ^ 2 ≤ a * ‖u‖ ^ 2 + b * ‖v‖ ^ 2 := by
      obtain rfl : b = 1 - a := by linarith
      nlinarith [mul_nonneg (mul_nonneg ha.le hb.le) (sq_nonneg (‖u‖ - ‖v‖))]
    exact (pow_le_pow_left₀ (norm_nonneg _) h1 2).trans h2
  have h3 := mul_le_mul_of_nonneg_left h (by positivity : 0 ≤ (2 * σ ^ 2)⁻¹)
  simp only [div_eq_mul_inv]
  linarith

variable [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] {μ : Measure E} [IsProbabilityMeasure μ]

/-- **Gaussian smoothing keeps log-concavity**: the density of the noised data law is log-concave. -/
theorem noisedDensity_rpow_mul_le (hμ : IsLogConcave μ) {α σ : ℝ} (hσ : 0 < σ) {a b : ℝ} (ha : 0 < a)
    (hb : 0 < b) (hab : a + b = 1) (x y : E) :
    noisedDensity μ α σ x ^ a * noisedDensity μ α σ y ^ b ≤ noisedDensity μ α σ (a • x + b • y) := by
  have hl : ∀ x, ENNReal.ofReal (noisedDensity μ α σ x) = ∫⁻ y, ENNReal.ofReal (gaussianDensity σ (x - α • y)) ∂μ :=
    fun x => ofReal_integral_eq_lintegral_ofReal (integrable_gaussianDensity_sub hσ x)
      (.of_forall fun y => (gaussianDensity_pos hσ _).le)
  have h := hμ.prekopaLeindler ha hb hab
    (f := fun w => ENNReal.ofReal (gaussianDensity σ (x - α • w)))
    (g := fun w => ENNReal.ofReal (gaussianDensity σ (y - α • w)))
    (h := fun w => ENNReal.ofReal (gaussianDensity σ (a • x + b • y - α • w)))
    (by fun_prop) (by fun_prop) (by fun_prop) fun u v => by
      rw [ENNReal.ofReal_rpow_of_pos (gaussianDensity_pos hσ _), ENNReal.ofReal_rpow_of_pos (gaussianDensity_pos hσ _),
        ← ENNReal.ofReal_mul (Real.rpow_nonneg (gaussianDensity_pos hσ _).le _)]
      refine ENNReal.ofReal_le_ofReal ((gaussianDensity_rpow_mul_le hσ ha hb hab _ _).trans_eq ?_)
      congr 1; module
  rw [← hl, ← hl, ← hl, ENNReal.ofReal_rpow_of_pos (noisedDensity_pos hσ _),
    ENNReal.ofReal_rpow_of_pos (noisedDensity_pos hσ _),
    ← ENNReal.ofReal_mul (Real.rpow_nonneg (noisedDensity_pos hσ _).le _)] at h
  exact (ENNReal.ofReal_le_ofReal_iff (noisedDensity_pos hσ _).le).1 h

/-- For log-concave data the negative log-density at every noise level is convex. -/
theorem convexOn_neg_log_noisedDensity (hμ : IsLogConcave μ) {α σ : ℝ} (hσ : 0 < σ) :
    ConvexOn ℝ Set.univ fun x => -Real.log (noisedDensity μ α σ x) := by
  refine convexOn_iff_forall_pos.2 ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  have hx := noisedDensity_pos (μ := μ) (α := α) hσ x
  have hy := noisedDensity_pos (μ := μ) (α := α) hσ y
  have h := Real.log_le_log (by positivity) (noisedDensity_rpow_mul_le hμ (α := α) hσ ha hb hab x y)
  rw [Real.log_mul (by positivity) (by positivity), Real.log_rpow hx, Real.log_rpow hy] at h
  simp only [smul_eq_mul]
  linarith

theorem convexOn_levelPotential (hμ : IsLogConcave μ) {s : ℝ} (hs : 0 < s) :
    ConvexOn ℝ Set.univ (levelPotential μ s) := convexOn_neg_log_noisedDensity hμ hs

/-- **For log-concave data the potential `Φ` of the learner is convex**, for every finite set of nodes with
nonnegative weights `c k = w_k λ_k`. -/
theorem convexOn_nodePotential {K : Type*} [Fintype K] (hμ : IsLogConcave μ) {c α σ : K → ℝ}
    (hc : ∀ k, 0 ≤ c k) (hα : ∀ k, 0 < α k) (hσ : ∀ k, 0 < σ k) (e : K → E) :
    ConvexOn ℝ Set.univ (nodePotential c α σ e fun k x => Real.log (noisedDensity μ (α k) (σ k) x)) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  have hk : ∀ k, c k * (σ k / α k) * -Real.log (noisedDensity μ (α k) (σ k) (α k • (a • x + b • y) + σ k • e k)) ≤
      a * (c k * (σ k / α k) * -Real.log (noisedDensity μ (α k) (σ k) (α k • x + σ k • e k))) +
      b * (c k * (σ k / α k) * -Real.log (noisedDensity μ (α k) (σ k) (α k • y + σ k • e k))) := fun k => by
    have h := (convexOn_neg_log_noisedDensity hμ (α := α k) (hσ k)).2 (Set.mem_univ (α k • x + σ k • e k))
      (Set.mem_univ (α k • y + σ k • e k)) ha hb hab
    have he : a • (α k • x + σ k • e k) + b • (α k • y + σ k • e k) = α k • (a • x + b • y) + σ k • e k := by
      obtain rfl : b = 1 - a := by linarith
      module
    rw [he] at h
    simp only [smul_eq_mul] at h
    have := mul_le_mul_of_nonneg_left h (mul_nonneg (hc k) (div_pos (hσ k) (hα k)).le)
    linarith
  have hs := Finset.sum_le_sum fun k (_ : k ∈ Finset.univ) => hk k
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at hs
  simp only [mul_neg, Finset.sum_neg_distrib] at hs
  simp only [nodePotential, inner_add_right, inner_smul_right, smul_eq_mul]
  linarith

end LogConcave

/-! ### The learner -/

section Learner

variable {ι K : Type*} [Fintype ι] [Fintype K] {μ : Measure (EuclideanSpace ℝ ι)} [IsProbabilityMeasure μ]
  {c α σ : K → ℝ} {e : K → EuclideanSpace ℝ ι} {eps : K → EuclideanSpace ℝ ι → EuclideanSpace ℝ ι}
  {F : Set ι} {ρ : ι → ℝ} {z₀ z : EuclideanSpace ℝ ι}

/-- **Inference is a proximal point for log-concave data.** With a continuous optimal predictor, every
answer of the learner minimises `Φ + ½‖ρ (z - z₀)‖²` over the whole clamped set. -/
theorem isMinOn_of_isOptimal (hμ : IsLogConcave μ) (hc : ∀ k, 0 ≤ c k) (hα : ∀ k, 0 < α k)
    (hσ : ∀ k, 0 < σ k) (hcont : ∀ k, Continuous (eps k))
    (ho : ∀ k, IsOptimalPredictor μ (α k) (σ k) (eps k)) (hz : IsAnswer (nodeField c α σ e eps) F ρ z₀ z) :
    ∀ z', IsClamped F z₀ z' →
      queryEnergy (nodePotential c α σ e fun k x => Real.log (noisedDensity μ (α k) (σ k) x)) ρ z₀ z ≤
        queryEnergy (nodePotential c α σ e fun k x => Real.log (noisedDensity μ (α k) (σ k) x)) ρ z₀ z' :=
  isMinOn_of_isAnswer (convexOn_nodePotential hμ hc hα hσ e)
    (hasGradientAt_nodePotential_of_isOptimal μ c α σ (fun k => (hα k).ne') hσ e eps hcont ho z) hz

/-- For log-concave data and anchored free coordinates a query has at most one answer. -/
theorem isAnswer_unique_of_isOptimal (hμ : IsLogConcave μ) (hc : ∀ k, 0 ≤ c k) (hα : ∀ k, 0 < α k)
    (hσ : ∀ k, 0 < σ k) (hcont : ∀ k, Continuous (eps k))
    (ho : ∀ k, IsOptimalPredictor μ (α k) (σ k) (eps k)) (hρ : ∀ i ∈ F, ρ i ≠ 0)
    {z' : EuclideanSpace ℝ ι} (hz : IsAnswer (nodeField c α σ e eps) F ρ z₀ z)
    (hz' : IsAnswer (nodeField c α σ e eps) F ρ z₀ z') : z = z' :=
  isAnswer_unique (convexOn_nodePotential hμ hc hα hσ e)
    (hasGradientAt_nodePotential_of_isOptimal μ c α σ (fun k => (hα k).ne') hσ e eps hcont ho) hρ hz hz'

end Learner

end Lenticulum
