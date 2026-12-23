import Lenticulum.GaussianInversion

/-!
# The learner's game with a Gaussian inversion

Vault note: `The Implicit Diffusion Factor as a Statistical Game`, §2 and §6 item 1. `diffusionGame` with its
parts tied together, at one noise level:

* the prior is the data law smoothed at scale `s = σ/α`, the law of `y + s ε`, and `Φ` is minus its
  log-density: the potential of the field at one noise-free node (`nodePotential_eq_levelPotential`);
* the observation is Gaussian with precision `ρᵢ²` on the coordinates with `ρᵢ ≠ 0`; a coordinate with
  `ρᵢ = 0` is not observed. A hard input (`ρᵢ = ∞`) is not covered;
* the entropy is Shannon's.

So the loss is a variational free energy: it bounds minus the log-evidence, for any inversion with a density,
second moments **and an integrable log-density** (a finite entropy: second moments alone do not give it), and for
a Gaussian one, `N(m, A Aᵀ)`, in particular. The data law `μ` is arbitrary.
Julia: `implicit_energy`, `density_lambda`, `laplace_belief` (`lib/VariationalDiffusion.jl/src`).
-/

open MeasureTheory ProbabilityTheory InformationTheory Module Matrix
open scoped InnerProductSpace ENNReal

namespace Lenticulum

/-! ### The prior at one noise level -/

section Prior

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] {μ : Measure E}

/-- The data law smoothed at scale `s`: the law of `y + s ε`. -/
noncomputable def smoothedLaw (μ : Measure E) [IsProbabilityMeasure μ] (s : ℝ) : ProbabilityMeasure E :=
  ⟨(μ.prod (stdGaussian E)).map (noised 1 s), inferInstance⟩

/-- `Φ = -log` of the density of the smoothed data law. -/
noncomputable def levelPotential (μ : Measure E) (s : ℝ) (z : E) : ℝ := -Real.log (noisedDensity μ 1 s z)

omit [FiniteDimensional ℝ E] [BorelSpace E] in
/-- The density `p_t(α z)` is that of the data law smoothed at scale `σ/α`, up to the factor `αⁿ`. -/
theorem noisedDensity_smul {α σ : ℝ} (hα : 0 < α) (hσ : 0 < σ) (z : E) :
    noisedDensity μ α σ (α • z) = (α ^ finrank ℝ E)⁻¹ * noisedDensity μ 1 (σ / α) z := by
  rw [noisedDensity, noisedDensity, ← integral_const_mul]
  refine integral_congr_ae (.of_forall fun y => ?_)
  simp only [gaussianDensity, ← smul_sub, one_smul, norm_smul, Real.norm_eq_abs, abs_of_pos hα]
  rw [← mul_assoc, ← mul_inv, ← mul_pow]
  congr 1
  · congr 2; field_simp
  · congr 1; rw [mul_pow, div_pow]; field_simp

/-- **`Φ` is the potential of the learner's field** at one noise-free node, `ε = 0`, with the weight
`c = α/σ`, up to a constant. The weight is `λ σ/α` at `λ = α²/σ²`, the `density_lambda` of one node of
weight 1. -/
theorem nodePotential_eq_levelPotential [IsProbabilityMeasure μ] {α σ : ℝ} (hα : 0 < α) (hσ : 0 < σ) (z : E) :
    nodePotential (fun _ : Unit => α / σ) (fun _ => α) (fun _ => σ) (fun _ => (0 : E))
      (fun _ x => Real.log (noisedDensity μ α σ x)) z =
      levelPotential μ (σ / α) z + finrank ℝ E * Real.log α := by
  have hp := noisedDensity_pos (μ := μ) (α := 1) (div_pos hσ hα) z
  have h1 : α / σ * (σ / α) = 1 := by field_simp
  simp only [nodePotential, Finset.univ_unique, Finset.sum_singleton, smul_zero, add_zero, inner_zero_left,
    sub_zero, h1, one_mul]
  rw [noisedDensity_smul hα hσ, Real.log_mul (by positivity) hp.ne', Real.log_inv, Real.log_pow, levelPotential]
  ring

variable [IsProbabilityMeasure μ] {s : ℝ}

theorem smoothedLaw_eq_withDensity (hs : 0 < s) :
    (smoothedLaw μ s : Measure E) = volume.withDensity fun z => ENNReal.ofReal (noisedDensity μ 1 s z) :=
  map_noised hs

theorem integrable_noisedDensity (hs : 0 < s) : Integrable (noisedDensity μ 1 s) := by
  have hc : Continuous (noisedDensity μ 1 s) := continuous_noisedDensity hs
  refine ⟨hc.aestronglyMeasurable, ?_⟩
  rw [hasFiniteIntegral_iff_ofReal (.of_forall fun z => (noisedDensity_pos hs z).le)]
  have h := congrArg (fun ν : Measure E => ν Set.univ) (smoothedLaw_eq_withDensity (μ := μ) hs)
  simp only [withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ] at h
  rw [← h]; exact measure_lt_top _ _

/-- `log p` grows at most quadratically, whatever the data law. -/
theorem exists_abs_log_noisedDensity_le (hs : 0 < s) :
    ∃ a b : ℝ, ∀ z : E, |Real.log (noisedDensity μ 1 s z)| ≤ a + b * ‖z‖ ^ 2 := by
  set c : ℝ := ((√(2 * Real.pi) * s) ^ finrank ℝ E)⁻¹ with hc
  have hc0 : 0 < c := by positivity
  obtain ⟨R, hR⟩ : ∃ R : ℕ, 0 < μ (Metric.closedBall (0 : E) R) := by
    by_contra! h
    have h0 : μ (⋃ R : ℕ, Metric.closedBall (0 : E) R) = 0 :=
      measure_iUnion_null fun R => nonpos_iff_eq_zero.1 (h R)
    rw [Metric.iUnion_closedBall_nat, measure_univ] at h0
    exact one_ne_zero h0
  set δ : ℝ := μ.real (Metric.closedBall (0 : E) R) with hδ
  have hδ0 : 0 < δ := ENNReal.toReal_pos hR.ne' (measure_ne_top _ _)
  refine ⟨|Real.log c| + |Real.log (δ * c)| + R ^ 2 / s ^ 2, 1 / s ^ 2, fun z => ?_⟩
  have hp := noisedDensity_pos (μ := μ) (α := 1) hs z
  have hup : noisedDensity μ 1 s z ≤ c := by
    have h := integral_mono (integrable_gaussianDensity_sub (μ := μ) (α := 1) hs z) (integrable_const c)
      fun y => gaussianDensity_le hs _
    exact h.trans_eq (by simp)
  have hlow : δ * c * Real.exp (-(‖z‖ ^ 2 + R ^ 2) / s ^ 2) ≤ noisedDensity μ 1 s z := by
    have h1 : ∀ y ∈ Metric.closedBall (0 : E) R,
        c * Real.exp (-(‖z‖ ^ 2 + R ^ 2) / s ^ 2) ≤ gaussianDensity s (z - (1 : ℝ) • y) := fun y hy => by
      have hy' : ‖y‖ ≤ R := by simpa using hy
      refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) hc0.le
      have h2 : ‖z - (1 : ℝ) • y‖ ^ 2 ≤ 2 * (‖z‖ ^ 2 + R ^ 2) := by
        rw [one_smul]
        have h3 := norm_sub_le z y
        nlinarith [norm_nonneg z, norm_nonneg y, norm_nonneg (z - y), sq_nonneg (‖z‖ - ‖y‖)]
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      nlinarith [sq_nonneg s]
    have hi := integrable_gaussianDensity_sub (μ := μ) (α := 1) hs z
    have h2 := setIntegral_mono_on (integrableOn_const (μ := μ) (s := Metric.closedBall (0 : E) R)
      (C := c * Real.exp (-(‖z‖ ^ 2 + R ^ 2) / s ^ 2)) (measure_ne_top _ _)) hi.integrableOn
      Metric.isClosed_closedBall.measurableSet h1
    rw [setIntegral_const, smul_eq_mul, ← mul_assoc] at h2
    exact h2.trans (setIntegral_le_integral hi (.of_forall fun y => (gaussianDensity_pos hs _).le))
  have hu := Real.log_le_log hp hup
  have hl := Real.log_le_log (by positivity) hlow
  rw [Real.log_mul (by positivity) (Real.exp_pos _).ne', Real.log_exp] at hl
  have e : -(‖z‖ ^ 2 + (R : ℝ) ^ 2) / s ^ 2 = -(1 / s ^ 2 * ‖z‖ ^ 2) - R ^ 2 / s ^ 2 := by ring
  rw [e] at hl
  have hz : 0 ≤ 1 / s ^ 2 * ‖z‖ ^ 2 := by positivity
  have hR0 : 0 ≤ (R : ℝ) ^ 2 / s ^ 2 := by positivity
  rw [abs_le]
  constructor
  · linarith [neg_abs_le (Real.log (δ * c)), abs_nonneg (Real.log c)]
  · linarith [le_abs_self (Real.log c), abs_nonneg (Real.log (δ * c))]

theorem integrable_log_noisedDensity (hs : 0 < s) {q : Measure E} [IsFiniteMeasure q] (hq : MemLp id 2 q) :
    Integrable (fun z => Real.log (noisedDensity μ 1 s z)) q := by
  obtain ⟨a, b, h⟩ := exists_abs_log_noisedDensity_le (μ := μ) hs
  have hc : Continuous fun z => Real.log (noisedDensity μ 1 s z) :=
    (continuous_noisedDensity hs).log fun z => (noisedDensity_pos hs z).ne'
  exact ((integrable_const a).add ((hq.integrable_norm_pow (by norm_num)).const_mul b)).mono'
    hc.aestronglyMeasurable (.of_forall h)

end Prior

/-! ### The Gaussian observation -/

section Observation

variable {ι : Type} [Fintype ι] [DecidableEq ι]

/-- The observed coordinates: those with a positive precision. -/
abbrev Observed (ρ : ι → ℝ) : Type := {i // ρ i ≠ 0}

/-- The observed part of a configuration. -/
noncomputable def observe (ρ : ι → ℝ) (z : EuclideanSpace ℝ ι) : EuclideanSpace ℝ (Observed ρ) :=
  WithLp.toLp 2 fun i => z i

/-- The standard deviations `1/ρᵢ` of the observed coordinates, as a matrix. -/
noncomputable def obsScale (ρ : ι → ℝ) : Matrix (Observed ρ) (Observed ρ) ℝ :=
  Matrix.diagonal fun i => (ρ i)⁻¹

/-- The observation `yᵢ = zᵢ + εᵢ/ρᵢ` of the coordinates with `ρᵢ ≠ 0`. -/
noncomputable def obsKernel (ρ : ι → ℝ) : Kernel (EuclideanSpace ℝ ι) (EuclideanSpace ℝ (Observed ρ)) :=
  gaussianKernel (observe ρ) fun _ => obsScale ρ

/-- The density of the observation `y` given `z`. -/
noncomputable def obsDensity (ρ : ι → ℝ) (z : EuclideanSpace ℝ ι) (y : EuclideanSpace ℝ (Observed ρ)) : ℝ :=
  gaussianPdf (observe ρ z) (obsScale ρ) y

/-- The normalising constant of the observation, `∑ (½ log 2π - log |ρᵢ|)` over the observed coordinates. -/
noncomputable def obsConst (ρ : ι → ℝ) : ℝ :=
  Fintype.card (Observed ρ) / 2 * Real.log (2 * Real.pi) - ∑ i : Observed ρ, Real.log |ρ i|

variable {ρ : ι → ℝ}

omit [Fintype ι] [DecidableEq ι] in
/-- Every observation is the observed part of some configuration. -/
theorem observe_surjective : Function.Surjective (observe ρ) := fun y => by
  classical
  refine ⟨WithLp.toLp 2 fun i => if h : ρ i ≠ 0 then y ⟨i, h⟩ else 0, ?_⟩
  ext i
  simp [observe, i.2]

omit [Fintype ι] [DecidableEq ι] in
theorem continuous_observe : Continuous (observe ρ) := by
  unfold observe; fun_prop

theorem det_obsScale : (obsScale ρ).det = ∏ i : Observed ρ, (ρ i)⁻¹ := Matrix.det_diagonal

theorem det_obsScale_ne_zero : (obsScale ρ).det ≠ 0 := by
  rw [det_obsScale]; exact Finset.prod_ne_zero_iff.2 fun i _ => inv_ne_zero i.2

theorem isMarkovKernel_obsKernel : IsMarkovKernel (obsKernel ρ) :=
  isMarkovKernel_gaussianKernel continuous_observe.measurable fun _ _ => measurable_const

theorem obsKernel_apply (z : EuclideanSpace ℝ ι) :
    obsKernel ρ z = volume.withDensity fun y => ENNReal.ofReal (obsDensity ρ z y) := by
  rw [obsKernel, gaussianKernel_apply (A := fun _ => obsScale ρ) continuous_observe.measurable
      fun _ _ => measurable_const,
    map_affine_eq_withDensity det_obsScale_ne_zero]
  rfl

theorem obsDensity_pos (z : EuclideanSpace ℝ ι) (y : EuclideanSpace ℝ (Observed ρ)) : 0 < obsDensity ρ z y :=
  gaussianPdf_pos det_obsScale_ne_zero _

theorem continuous_obsDensity : Continuous (Function.uncurry (obsDensity ρ)) := by
  have h : Continuous (observe ρ) := continuous_observe
  unfold obsDensity gaussianPdf Function.uncurry
  fun_prop

/-- **The clamp is minus the log-density of the observation**, up to the normalising constant. Coordinates
with `ρᵢ = 0` drop out of the sum, so `z₀` matters only through its observed part. -/
theorem neg_log_obsDensity (z z₀ : EuclideanSpace ℝ ι) :
    -Real.log (obsDensity ρ z (observe ρ z₀)) = 1 / 2 * ∑ i, ρ i ^ 2 * (z i - z₀ i) ^ 2 + obsConst ρ := by
  have hinv : (obsScale ρ)⁻¹ = Matrix.diagonal fun i : Observed ρ => ρ i := by
    refine Matrix.inv_eq_left_inv ?_
    rw [obsScale, Matrix.diagonal_mul_diagonal, ← Matrix.diagonal_one]
    congr 1; ext i; exact mul_inv_cancel₀ i.2
  have hsum : ‖toEuclideanCLM (𝕜 := ℝ) (obsScale ρ)⁻¹ (observe ρ z₀ - observe ρ z)‖ ^ 2 =
      ∑ i, ρ i ^ 2 * (z i - z₀ i) ^ 2 := by
    rw [hinv, EuclideanSpace.norm_sq_eq]
    have h0 : ∑ i, ρ i ^ 2 * (z i - z₀ i) ^ 2 = ∑ i : Observed ρ, ρ i ^ 2 * (z i - z₀ i) ^ 2 := by
      rw [← Finset.sum_subtype (Finset.univ.filter fun i => ρ i ≠ 0) (by simp)
        (fun i => ρ i ^ 2 * (z i - z₀ i) ^ 2), Finset.sum_filter]
      exact Finset.sum_congr rfl fun i _ => by by_cases h : ρ i = 0 <;> simp [h]
    rw [h0]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [ofLp_toEuclideanCLM, Matrix.mulVec_diagonal, observe, PiLp.sub_apply, Real.norm_eq_abs, sq_abs]
    ring
  have hdet : Real.log |(obsScale ρ).det| = -∑ i : Observed ρ, Real.log |ρ i| := by
    rw [det_obsScale, Finset.abs_prod, Real.log_prod fun i _ => abs_ne_zero.2 (inv_ne_zero i.2),
      ← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun i _ => by rw [abs_inv, Real.log_inv]
  rw [obsDensity, log_gaussianPdf det_obsScale_ne_zero, hsum, hdet, obsConst]
  ring

theorem obsDensity_le (z : EuclideanSpace ℝ ι) (y : EuclideanSpace ℝ (Observed ρ)) :
    obsDensity ρ z y ≤ |(obsScale ρ).det|⁻¹ *
      ((√(2 * Real.pi) * 1) ^ finrank ℝ (EuclideanSpace ℝ (Observed ρ)))⁻¹ :=
  mul_le_mul_of_nonneg_left (gaussianDensity_le one_pos _) (by positivity)

omit [DecidableEq ι] in
theorem integrable_clamp (z₀ : EuclideanSpace ℝ ι) {q : Measure (EuclideanSpace ℝ ι)} [IsFiniteMeasure q]
    (hq : MemLp id 2 q) : Integrable (fun z => 1 / 2 * ∑ i, ρ i ^ 2 * (z i - z₀ i) ^ 2) q := by
  have hi : ∀ i, Integrable (fun z : EuclideanSpace ℝ ι => ρ i ^ 2 * (z i - z₀ i) ^ 2) q := fun i => by
    have h1 : MemLp (fun z : EuclideanSpace ℝ ι => z i) 2 q := (EuclideanSpace.proj (𝕜 := ℝ) i).comp_memLp' hq
    have h2 : MemLp (fun z : EuclideanSpace ℝ ι => z i - z₀ i) 2 q := h1.sub (memLp_const (z₀ i))
    exact h2.integrable_sq.const_mul _
  exact (integrable_finsetSum Finset.univ fun i _ => hi i).const_mul (1 / 2)

theorem integrable_log_obsDensity (z₀ : EuclideanSpace ℝ ι) {q : Measure (EuclideanSpace ℝ ι)}
    [IsFiniteMeasure q] (hq : MemLp id 2 q) :
    Integrable (fun z => Real.log (obsDensity ρ z (observe ρ z₀))) q := by
  refine ((integrable_clamp (ρ := ρ) z₀ hq).add (integrable_const (obsConst ρ))).neg.congr (.of_forall fun z => ?_)
  have h := neg_log_obsDensity (ρ := ρ) z z₀
  simp only [Pi.neg_apply, Pi.add_apply]
  linarith

end Observation

/-! ### The game -/

section Game

variable {ι : Type} [Fintype ι] [DecidableEq ι]

/-- `N(m, A Aᵀ)` as an inversion that ignores the prior it is handed. -/
noncomputable def gaussianInversion {ρ : ι → ℝ} (m : EuclideanSpace ℝ (Observed ρ) → EuclideanSpace ℝ ι)
    (A : EuclideanSpace ℝ (Observed ρ) → Matrix ι ι ℝ) :
    ProbabilityMeasure (EuclideanSpace ℝ ι) → Kernel (EuclideanSpace ℝ (Observed ρ)) (EuclideanSpace ℝ ι) :=
  fun _ => gaussianKernel m A

instance (ρ : ι → ℝ) : IsMarkovKernel (obsKernel ρ) := isMarkovKernel_obsKernel

/-- **The learner's game**, all parts tied together: the data law smoothed at scale `s` as the prior, the
Gaussian observation of precision `ρ²`, minus their log-densities as energies, and Shannon's entropy. -/
noncomputable def learnerGame (μ : Measure (EuclideanSpace ℝ ι)) [IsProbabilityMeasure μ] (s : ℝ) (ρ : ι → ℝ)
    (inv : ProbabilityMeasure (EuclideanSpace ℝ ι) →
      Kernel (EuclideanSpace ℝ (Observed ρ)) (EuclideanSpace ℝ ι)) [∀ π, IsMarkovKernel (inv π)] :
    Game Unit (EuclideanSpace ℝ (Observed ρ)) :=
  variationalGame volume (smoothedLaw μ s) (noisedDensity μ 1 s) (obsKernel ρ) (obsDensity ρ) inv

/-- The evidence of the learner: the density of the observation under the smoothed data law. -/
noncomputable def learnerEvidence (μ : Measure (EuclideanSpace ℝ ι)) (s : ℝ) (ρ : ι → ℝ) :
    EuclideanSpace ℝ (Observed ρ) → ℝ :=
  evidence volume (noisedDensity μ 1 s) (obsDensity ρ)

/-- The exact posterior of the learner. -/
noncomputable def learnerPosterior (μ : Measure (EuclideanSpace ℝ ι)) (s : ℝ) (ρ : ι → ℝ) :
    Kernel (EuclideanSpace ℝ (Observed ρ)) (EuclideanSpace ℝ ι) :=
  bayesPosterior volume (noisedDensity μ 1 s) (obsDensity ρ)

variable (μ : Measure (EuclideanSpace ℝ ι)) [IsProbabilityMeasure μ] {s : ℝ} (ρ : ι → ℝ)

theorem integrable_joint (hs : 0 < s) (y : EuclideanSpace ℝ (Observed ρ)) :
    Integrable (fun z => noisedDensity μ 1 s z * obsDensity ρ z y) := by
  have hc : Continuous fun z => obsDensity ρ z y := by
    have h : Continuous (observe ρ) := continuous_observe
    unfold obsDensity gaussianPdf; fun_prop
  have hp : Continuous (noisedDensity μ 1 s) := continuous_noisedDensity hs
  refine ((integrable_noisedDensity (μ := μ) hs).mul_const (|(obsScale ρ).det|⁻¹ *
    ((√(2 * Real.pi) * 1) ^ finrank ℝ (EuclideanSpace ℝ (Observed ρ)))⁻¹)).mono'
    (hp.mul hc).aestronglyMeasurable (.of_forall fun z => ?_)
  rw [Real.norm_of_nonneg (mul_pos (noisedDensity_pos hs z) (obsDensity_pos z y)).le]
  exact mul_le_mul_of_nonneg_left (obsDensity_le z y) (noisedDensity_pos hs z).le

theorem learnerEvidence_pos (hs : 0 < s) (y : EuclideanSpace ℝ (Observed ρ)) : 0 < learnerEvidence μ s ρ y :=
  evidence_pos (noisedDensity_pos hs) obsDensity_pos y (integrable_joint μ ρ hs y)

theorem isMarkovKernel_learnerPosterior (hs : 0 < s) : IsMarkovKernel (learnerPosterior μ s ρ) :=
  isMarkovKernel_bayesPosterior (continuous_noisedDensity hs).measurable continuous_obsDensity.measurable
    (noisedDensity_pos hs) obsDensity_pos (integrable_joint μ ρ hs)

/-- **Evidence and posterior are what their names say**: the observation has the law with density
`learnerEvidence`, and `learnerPosterior` is Bayes' rule for the smoothed data law and the observation. -/
theorem learner_bayes (hs : 0 < s) :
    obsKernel ρ ∘ₘ (smoothedLaw μ s : Measure (EuclideanSpace ℝ ι)) =
        volume.withDensity (fun y => ENNReal.ofReal (learnerEvidence μ s ρ y)) ∧
      (obsKernel ρ ∘ₘ (smoothedLaw μ s : Measure (EuclideanSpace ℝ ι))) ⊗ₘ learnerPosterior μ s ρ =
        ((smoothedLaw μ s : Measure (EuclideanSpace ℝ ι)) ⊗ₘ obsKernel ρ).map Prod.swap :=
  compProd_eq_swap_bayesPosterior (continuous_noisedDensity hs).measurable continuous_obsDensity.measurable
    (noisedDensity_pos hs) obsDensity_pos (integrable_joint μ ρ hs) (smoothedLaw_eq_withDensity hs)
    obsKernel_apply

variable (inv : ProbabilityMeasure (EuclideanSpace ℝ ι) →
    Kernel (EuclideanSpace ℝ (Observed ρ)) (EuclideanSpace ℝ ι)) [∀ π, IsMarkovKernel (inv π)]
  (π₀ : ProbabilityMeasure Unit) (z₀ : EuclideanSpace ℝ ι)

/-- The loss is the mean of the query's energy, plus the observation's constant, minus the entropy. -/
theorem scalarLoss_learnerGame_eq (hs : 0 < s)
    (h2 : MemLp id 2 (inv (smoothedLaw μ s) (observe ρ z₀))) :
    (learnerGame μ s ρ inv).scalarLoss π₀ (observe ρ z₀) =
      ∫ z, queryEnergy (levelPotential μ s) ρ z₀ z ∂inv (smoothedLaw μ s) (observe ρ z₀) + obsConst ρ -
        shannonEntropy volume (inv (smoothedLaw μ s) (observe ρ z₀)) := by
  have hp := integrable_log_noisedDensity (μ := μ) hs h2
  have hc := integrable_clamp (ρ := ρ) z₀ h2
  refine (scalarLoss_variationalGame_eq (ν := volume) (p := noisedDensity μ 1 s) (ℓ := obsDensity ρ)
    (smoothedLaw μ s) (obsKernel ρ) inv π₀ (observe ρ z₀) hp (integrable_log_obsDensity z₀ h2)).trans ?_
  have e1 := integral_add hc (integrable_const (μ := inv (smoothedLaw μ s) (observe ρ z₀)) (obsConst ρ))
  have e2 := integral_add hp.neg hc
  simp only [integral_const, probReal_univ, one_smul] at e1
  simp only [neg_log_obsDensity, e1]
  simp only [queryEnergy, levelPotential]
  simp only [Pi.neg_apply] at e2
  rw [e2]
  ring

section Bound

variable (hs : 0 < s) (hac : inv (smoothedLaw μ s) (observe ρ z₀) ≪ volume)
  (h2 : MemLp id 2 (inv (smoothedLaw μ s) (observe ρ z₀)))
  (hH : Integrable (llr (inv (smoothedLaw μ s) (observe ρ z₀)) volume)
    (inv (smoothedLaw μ s) (observe ρ z₀)))
include hs hac h2 hH

/-- **The learner's loss is a variational free energy**, for an inversion with a density, second moments and
a finite entropy. -/
theorem scalarLoss_learnerGame :
    (learnerGame μ s ρ inv).scalarLoss π₀ (observe ρ z₀) =
      (klDiv (inv (smoothedLaw μ s) (observe ρ z₀)) (learnerPosterior μ s ρ (observe ρ z₀))).toReal -
        Real.log (learnerEvidence μ s ρ (observe ρ z₀)) := by
  have := isMarkovKernel_learnerPosterior μ ρ hs
  have : IsProbabilityMeasure (bayesPosterior volume (noisedDensity μ 1 s) (obsDensity ρ) (observe ρ z₀)) :=
    this.isProbabilityMeasure _
  exact scalarLoss_variationalGame _ _ inv π₀ _ (continuous_noisedDensity hs).measurable
    continuous_obsDensity.measurable (noisedDensity_pos hs) obsDensity_pos (learnerEvidence_pos μ ρ hs _) hac
    (integrable_log_noisedDensity hs h2) (integrable_log_obsDensity z₀ h2) hH

/-- It bounds minus the log-evidence, with equality for the exact posterior only. -/
theorem neg_log_evidence_le_learnerGame :
    -Real.log (learnerEvidence μ s ρ (observe ρ z₀)) ≤ (learnerGame μ s ρ inv).scalarLoss π₀ (observe ρ z₀) ∧
      ((learnerGame μ s ρ inv).scalarLoss π₀ (observe ρ z₀) = -Real.log (learnerEvidence μ s ρ (observe ρ z₀)) ↔
        inv (smoothedLaw μ s) (observe ρ z₀) = learnerPosterior μ s ρ (observe ρ z₀)) := by
  have := isMarkovKernel_learnerPosterior μ ρ hs
  have : IsProbabilityMeasure (bayesPosterior volume (noisedDensity μ 1 s) (obsDensity ρ) (observe ρ z₀)) :=
    this.isProbabilityMeasure _
  refine ⟨?_, ?_⟩
  · rw [scalarLoss_learnerGame μ ρ inv π₀ z₀ hs hac h2 hH]
    linarith [ENNReal.toReal_nonneg
      (a := klDiv (inv (smoothedLaw μ s) (observe ρ z₀)) (learnerPosterior μ s ρ (observe ρ z₀)))]
  · exact scalarLoss_eq_neg_log_evidence_iff _ _ inv π₀ _ (continuous_noisedDensity hs).measurable
      continuous_obsDensity.measurable (noisedDensity_pos hs) obsDensity_pos (learnerEvidence_pos μ ρ hs _) hac
      (integrable_log_noisedDensity hs h2) (integrable_log_obsDensity z₀ h2) hH

end Bound

omit [∀ π, IsMarkovKernel (inv π)] in
/-- **The bound is attained**: if the data law has second moments, the exact posterior is an inversion the
bound applies to, and its loss is minus the log-evidence. -/
theorem scalarLoss_learnerPosterior (hs : 0 < s) (hμ : MemLp id 2 μ) [IsMarkovKernel (learnerPosterior μ s ρ)] :
    (learnerGame μ s ρ fun _ => learnerPosterior μ s ρ).scalarLoss π₀ (observe ρ z₀) =
      -Real.log (learnerEvidence μ s ρ (observe ρ z₀)) := by
  set y := observe ρ z₀ with hy
  have hev := learnerEvidence_pos μ ρ hs y
  have hpc : Continuous (noisedDensity μ 1 s) := continuous_noisedDensity hs
  have hlc : Continuous fun z => obsDensity ρ z y := by
    have h : Continuous (observe ρ) := continuous_observe
    unfold obsDensity gaussianPdf; fun_prop
  have hpost : learnerPosterior μ s ρ y = volume.withDensity fun z =>
      ENNReal.ofReal (noisedDensity μ 1 s z * obsDensity ρ z y / learnerEvidence μ s ρ y) :=
    bayesPosterior_apply hpc.measurable continuous_obsDensity.measurable y
  have hpos : ∀ z, 0 < noisedDensity μ 1 s z * obsDensity ρ z y / learnerEvidence μ s ρ y := fun z =>
    div_pos (mul_pos (noisedDensity_pos hs z) (obsDensity_pos z y)) hev
  have hac : learnerPosterior μ s ρ y ≪ volume := by
    rw [hpost]; exact withDensity_absolutelyContinuous _ _
  -- the posterior is at most a multiple of the prior, which has second moments
  have hprior : MemLp id 2 (smoothedLaw μ s : Measure (EuclideanSpace ℝ ι)) := by
    refine (memLp_map_measure_iff aestronglyMeasurable_id (by fun_prop)).2 ?_
    have h1 : MemLp (fun p : EuclideanSpace ℝ ι × EuclideanSpace ℝ ι => p.1) 2
        (μ.prod (stdGaussian (EuclideanSpace ℝ ι))) := hμ.comp_fst _
    exact (h1.const_smul (1 : ℝ)).add ((memLp_snd_noise (μ := μ)).const_smul s)
  set C : ℝ := |(obsScale ρ).det|⁻¹ * ((√(2 * Real.pi) * 1) ^ finrank ℝ (EuclideanSpace ℝ (Observed ρ)))⁻¹
  have h2 : MemLp id 2 (learnerPosterior μ s ρ y) := by
    refine hprior.of_measure_le_smul (c := ENNReal.ofReal (C / learnerEvidence μ s ρ y)) ENNReal.ofReal_ne_top ?_
    rw [hpost, smoothedLaw_eq_withDensity hs, ← withDensity_smul _ hpc.measurable.ennreal_ofReal]
    refine withDensity_mono (.of_forall fun z => ?_)
    simp only [Pi.smul_apply, smul_eq_mul]
    rw [← ENNReal.ofReal_mul (div_pos ((obsDensity_pos z y).trans_le (obsDensity_le z y)) hev).le]
    refine ENNReal.ofReal_le_ofReal ?_
    rw [div_mul_eq_mul_div, mul_comm C]
    exact div_le_div_of_nonneg_right
      (mul_le_mul_of_nonneg_left (obsDensity_le z y) (noisedDensity_pos hs z).le) hev.le
  have hH : Integrable (llr (learnerPosterior μ s ρ y) volume) (learnerPosterior μ s ρ y) := by
    refine (((integrable_log_noisedDensity (μ := μ) hs h2).add (integrable_log_obsDensity (ρ := ρ) z₀ h2)).sub
      (integrable_const (Real.log (learnerEvidence μ s ρ y)))).congr ?_
    have hd := Measure.rnDeriv_withDensity (volume : Measure (EuclideanSpace ℝ ι))
      (f := fun z => ENNReal.ofReal (noisedDensity μ 1 s z * obsDensity ρ z y / learnerEvidence μ s ρ y))
      ((hpc.mul hlc).div_const _).measurable.ennreal_ofReal
    rw [← hpost] at hd
    filter_upwards [hac.ae_le hd] with z hz
    simp only [Pi.sub_apply, Pi.add_apply]
    rw [llr, hz, ENNReal.toReal_ofReal (hpos z).le,
      Real.log_div (mul_pos (noisedDensity_pos hs z) (obsDensity_pos z y)).ne' hev.ne',
      Real.log_mul (noisedDensity_pos hs z).ne' (obsDensity_pos z y).ne']
  exact ((neg_log_evidence_le_learnerGame μ ρ (fun _ => learnerPosterior μ s ρ) π₀ z₀ hs hac h2 hH).2).2 rfl

/-! ### The Gaussian inversion -/

section Gaussian

variable (m : EuclideanSpace ℝ (Observed ρ) → EuclideanSpace ℝ ι)
  (A : EuclideanSpace ℝ (Observed ρ) → Matrix ι ι ℝ)
  [∀ π, IsMarkovKernel (gaussianInversion m A π)]
  (hm : Measurable m) (hA : ∀ i j, Measurable fun y => A y i j) (hs : 0 < s)
  (hdet : (A (observe ρ z₀)).det ≠ 0)
include hm hA hs hdet

/-- **The loss with a Gaussian inversion** `N(m, A Aᵀ)`: the mean query energy under it, minus
`log |det A|`, plus constants. All hypotheses of the general case hold. -/
theorem scalarLoss_gaussianInversion_eq :
    (learnerGame μ s ρ (gaussianInversion m A)).scalarLoss π₀ (observe ρ z₀) =
      ∫ z, queryEnergy (levelPotential μ s) ρ z₀ z
          ∂multivariateGaussian (m (observe ρ z₀)) (A (observe ρ z₀) * (A (observe ρ z₀))ᵀ) -
        Real.log |(A (observe ρ z₀)).det| + obsConst ρ -
        Fintype.card ι / 2 * (1 + Real.log (2 * Real.pi)) := by
  have hq := gaussianKernel_apply hm hA (observe ρ z₀)
  have h2 : MemLp id 2 (gaussianInversion m A (smoothedLaw μ s) (observe ρ z₀)) := by
    rw [gaussianInversion, hq]; exact memLp_affine
  rw [scalarLoss_learnerGame_eq μ ρ _ π₀ z₀ hs h2, gaussianInversion, hq, shannonEntropy_affine hdet,
    map_affine_eq_multivariateGaussian]
  ring

/-- **With a Gaussian inversion the learner's loss is a variational free energy**: the relative entropy of
`N(m, A Aᵀ)` to the exact posterior minus the log-evidence, hence an upper bound on `-log` evidence. -/
theorem scalarLoss_gaussianInversion :
    (learnerGame μ s ρ (gaussianInversion m A)).scalarLoss π₀ (observe ρ z₀) =
        (klDiv (multivariateGaussian (m (observe ρ z₀)) (A (observe ρ z₀) * (A (observe ρ z₀))ᵀ))
          (learnerPosterior μ s ρ (observe ρ z₀))).toReal - Real.log (learnerEvidence μ s ρ (observe ρ z₀)) ∧
      -Real.log (learnerEvidence μ s ρ (observe ρ z₀)) ≤
        (learnerGame μ s ρ (gaussianInversion m A)).scalarLoss π₀ (observe ρ z₀) := by
  have hq : gaussianInversion m A (smoothedLaw μ s) (observe ρ z₀) = _ :=
    gaussianKernel_apply hm hA (observe ρ z₀)
  have hac : gaussianInversion m A (smoothedLaw μ s) (observe ρ z₀) ≪ volume := by
    rw [hq]; exact absolutelyContinuous_affine hdet
  have h2 : MemLp id 2 (gaussianInversion m A (smoothedLaw μ s) (observe ρ z₀)) := by
    rw [hq]; exact memLp_affine
  have hH : Integrable (llr (gaussianInversion m A (smoothedLaw μ s) (observe ρ z₀)) volume)
      (gaussianInversion m A (smoothedLaw μ s) (observe ρ z₀)) := by
    rw [hq]; exact integrable_llr_affine hdet
  refine ⟨?_, (neg_log_evidence_le_learnerGame μ ρ _ π₀ z₀ hs hac h2 hH).1⟩
  rw [scalarLoss_learnerGame μ ρ _ π₀ z₀ hs hac h2 hH, hq, map_affine_eq_multivariateGaussian]

end Gaussian

end Game

end Lenticulum
