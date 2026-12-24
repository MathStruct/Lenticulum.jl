import Lenticulum.Tweedie
import Lenticulum.VariationalGame

/-!
# Gaussian laws with a density: inversions and observations

The law of `m + A ε` for a standard Gaussian `ε` and a square matrix `A`, that is `N(m, A Aᵀ)`, as a
Markov kernel in `m` and `A`; for `det A ≠ 0` its density and its Shannon entropy. The learner's game
(`GaussianGame.lean`) uses it twice, for the observation and for the inversion.
-/

open MeasureTheory ProbabilityTheory Module Matrix
open scoped InnerProductSpace ENNReal

namespace Lenticulum

variable {ι : Type} [Fintype ι] [DecidableEq ι]

/-- The density of `m + A ε`: `|det A|⁻¹ (2π)^(-n/2) exp(-‖A⁻¹ (x - m)‖² / 2)`. -/
noncomputable def gaussianPdf (m : EuclideanSpace ℝ ι) (A : Matrix ι ι ℝ) (x : EuclideanSpace ℝ ι) : ℝ :=
  |A.det|⁻¹ * gaussianDensity 1 (toEuclideanCLM (𝕜 := ℝ) A⁻¹ (x - m))

theorem measurable_affine {W : Type} [MeasurableSpace W] {m : W → EuclideanSpace ℝ ι}
    {A : W → Matrix ι ι ℝ} (hm : Measurable m) (hA : ∀ i j, Measurable fun w => A w i j) :
    Measurable fun q : W × EuclideanSpace ℝ ι => m q.1 + toEuclideanCLM (𝕜 := ℝ) (A q.1) q.2 := by
  refine (hm.comp measurable_fst).add ?_
  refine (MeasurableEquiv.toLp 2 (ι → ℝ)).measurable.comp (measurable_pi_iff.2 fun i => ?_)
  change Measurable fun q : W × EuclideanSpace ℝ ι => ∑ j, A q.1 i j * q.2 j
  exact Finset.measurable_fun_sum _ fun j _ => ((hA i j).comp measurable_fst).mul (by fun_prop)

/-- The kernel `w ↦ law of m(w) + A(w) ε`, `ε` standard Gaussian. -/
noncomputable def gaussianKernel {W : Type} [MeasurableSpace W] (m : W → EuclideanSpace ℝ ι)
    (A : W → Matrix ι ι ℝ) : Kernel W (EuclideanSpace ℝ ι) :=
  (Kernel.id ×ₖ Kernel.const W (stdGaussian (EuclideanSpace ℝ ι))).map
    fun q => m q.1 + toEuclideanCLM (𝕜 := ℝ) (A q.1) q.2

section Kernel

variable {W : Type} [MeasurableSpace W] {m : W → EuclideanSpace ℝ ι} {A : W → Matrix ι ι ℝ}

theorem gaussianKernel_apply (hm : Measurable m) (hA : ∀ i j, Measurable fun w => A w i j) (w : W) :
    gaussianKernel m A w =
      (stdGaussian (EuclideanSpace ℝ ι)).map fun u => m w + toEuclideanCLM (𝕜 := ℝ) (A w) u := by
  have h := measurable_affine hm hA
  rw [gaussianKernel, Kernel.map_apply _ h, Kernel.prod_apply, Kernel.id_apply, Kernel.const_apply,
    Measure.dirac_prod, Measure.map_map h measurable_prodMk_left]
  rfl

theorem isMarkovKernel_gaussianKernel (hm : Measurable m) (hA : ∀ i j, Measurable fun w => A w i j) :
    IsMarkovKernel (gaussianKernel m A) :=
  Kernel.IsMarkovKernel.map _ (measurable_affine hm hA)

end Kernel

/-- The law of `m + A ε` is Mathlib's `N(m, A Aᵀ)`. -/
theorem map_affine_eq_multivariateGaussian (m : EuclideanSpace ℝ ι) (A : Matrix ι ι ℝ) :
    ((stdGaussian (EuclideanSpace ℝ ι)).map fun u => m + toEuclideanCLM (𝕜 := ℝ) A u) =
      multivariateGaussian m (A * Aᵀ) := by
  have : IsProbabilityMeasure ((stdGaussian (EuclideanSpace ℝ ι)).map fun u => m + toEuclideanCLM (𝕜 := ℝ) A u) :=
    inferInstance
  refine Measure.ext_of_charFun (funext fun t => ?_)
  have hS : (A * Aᵀ).PosSemidef := by simpa using Matrix.posSemidef_self_mul_conjTranspose A
  have hin : ∀ u, ⟪toEuclideanCLM (𝕜 := ℝ) A u, t⟫_ℝ = ⟪u, toEuclideanCLM (𝕜 := ℝ) Aᵀ t⟫_ℝ := fun u => by
    rw [real_inner_comm, inner_toEuclideanCLM, inner_toEuclideanCLM, Matrix.dotProduct_mulVec,
      ← Matrix.mulVec_transpose, dotProduct_comm]
  have hn : (t : ι → ℝ) ⬝ᵥ (A * Aᵀ) *ᵥ t = ‖toEuclideanCLM (𝕜 := ℝ) Aᵀ t‖ ^ 2 := by
    rw [← real_inner_self_eq_norm_sq, ← hin, real_inner_comm, inner_toEuclideanCLM, ofLp_toEuclideanCLM,
      Matrix.mulVec_mulVec]
  rw [charFun_multivariateGaussian hS, hn, charFun_apply, integral_map (by fun_prop) (by fun_prop)]
  have h := charFun_stdGaussian (toEuclideanCLM (𝕜 := ℝ) Aᵀ t)
  rw [charFun_apply] at h
  calc _ = ∫ u, Complex.exp (⟪t, m⟫_ℝ * Complex.I) *
        Complex.exp (⟪u, toEuclideanCLM (𝕜 := ℝ) Aᵀ t⟫_ℝ * Complex.I) ∂stdGaussian (EuclideanSpace ℝ ι) := by
        refine integral_congr_ae (.of_forall fun u => ?_)
        simp only []
        rw [← Complex.exp_add, inner_add_left, hin, real_inner_comm m t]
        congr 1; push_cast; ring
    _ = _ := by
        rw [integral_const_mul, h, ← Complex.exp_add]
        congr 1; push_cast; ring

section Density

variable {m : EuclideanSpace ℝ ι} {A : Matrix ι ι ℝ}

theorem gaussianPdf_pos (hA : A.det ≠ 0) (x : EuclideanSpace ℝ ι) : 0 < gaussianPdf m A x :=
  mul_pos (inv_pos.2 (abs_pos.2 hA)) (gaussianDensity_pos one_pos _)

theorem continuous_gaussianPdf : Continuous (gaussianPdf m A) := by
  unfold gaussianPdf; fun_prop

theorem inv_affine (hA : A.det ≠ 0) (u : EuclideanSpace ℝ ι) :
    toEuclideanCLM (𝕜 := ℝ) A⁻¹ (toEuclideanCLM (𝕜 := ℝ) A u) = u := by
  have h : toEuclideanCLM (𝕜 := ℝ) A⁻¹ * toEuclideanCLM (𝕜 := ℝ) A = 1 := by
    rw [← map_mul, Matrix.nonsing_inv_mul _ (isUnit_iff_ne_zero.2 hA), map_one]
  exact DFunLike.congr_fun h u

/-- `gaussianPdf m A` is the density of `m + A ε`. -/
theorem map_affine_eq_withDensity (hA : A.det ≠ 0) :
    ((stdGaussian (EuclideanSpace ℝ ι)).map fun u => m + toEuclideanCLM (𝕜 := ℝ) A u) =
      volume.withDensity fun x => ENNReal.ofReal (gaussianPdf m A x) := by
  have hcp : Continuous (gaussianPdf m A) := continuous_gaussianPdf
  refine Measure.ext_of_lintegral _ fun φ hφ => ?_
  rw [lintegral_map hφ (by fun_prop), stdGaussian_eq_withDensity,
    lintegral_withDensity_eq_lintegral_mul _ (by fun_prop) (by fun_prop),
    lintegral_withDensity_eq_lintegral_mul _ (by fun_prop) hφ]
  simp only [Pi.mul_apply]
  symm
  rw [← lintegral_add_left_eq_self (μ := volume) (fun x => ENNReal.ofReal (gaussianPdf m A x) * φ x) m]
  have hdet : LinearMap.det (toEuclideanCLM (𝕜 := ℝ) A : EuclideanSpace ℝ ι →ₗ[ℝ] EuclideanSpace ℝ ι) = A.det := by
    rw [coe_toEuclideanCLM_eq_toEuclideanLin]; exact LinearMap.det_toLpLin 2 A
  have h := lintegral_map (μ := (volume : Measure (EuclideanSpace ℝ ι)))
    (f := fun x => ENNReal.ofReal (gaussianPdf m A (m + x)) * φ (m + x)) (by fun_prop)
    (toEuclideanCLM (𝕜 := ℝ) A).continuous.measurable
  have hmap := Measure.map_linearMap_addHaar_eq_smul_addHaar (volume : Measure (EuclideanSpace ℝ ι))
    (f := (toEuclideanCLM (𝕜 := ℝ) A : EuclideanSpace ℝ ι →ₗ[ℝ] EuclideanSpace ℝ ι)) (by rwa [hdet])
  rw [hdet] at hmap
  change Measure.map (toEuclideanCLM (𝕜 := ℝ) A) volume = _ at hmap
  rw [hmap, lintegral_smul_measure] at h
  have hc : ENNReal.ofReal |A.det| * ENNReal.ofReal |(A.det)⁻¹| = 1 := by
    rw [← ENNReal.ofReal_mul (abs_nonneg _), ← abs_mul, mul_inv_cancel₀ hA, abs_one, ENNReal.ofReal_one]
  rw [← one_mul (∫⁻ x, _ ∂volume), ← hc, mul_assoc, ← smul_eq_mul (ENNReal.ofReal |_⁻¹|), h,
    ← lintegral_const_mul _ (by fun_prop)]
  refine lintegral_congr fun u => ?_
  rw [← mul_assoc, ← ENNReal.ofReal_mul (abs_nonneg _), gaussianPdf, add_sub_cancel_left, inv_affine hA,
    mul_inv_cancel_left₀ (abs_ne_zero.2 hA)]

theorem log_gaussianPdf (hA : A.det ≠ 0) (x : EuclideanSpace ℝ ι) :
    Real.log (gaussianPdf m A x) = -Real.log |A.det| - Fintype.card ι / 2 * Real.log (2 * Real.pi) -
      ‖toEuclideanCLM (𝕜 := ℝ) A⁻¹ (x - m)‖ ^ 2 / 2 := by
  rw [gaussianPdf, gaussianDensity, Real.log_mul (inv_ne_zero (abs_ne_zero.2 hA)) (by positivity),
    Real.log_mul (by positivity) (Real.exp_pos _).ne', Real.log_exp, Real.log_inv, Real.log_inv, Real.log_pow,
    mul_one, Real.log_sqrt (by positivity), finrank_euclideanSpace]
  ring

/-- The mean square of a standard Gaussian vector is the dimension. -/
theorem integral_norm_sq_stdGaussian :
    ∫ u, ‖u‖ ^ 2 ∂stdGaussian (EuclideanSpace ℝ ι) = Fintype.card ι := by
  have hi : ∀ i, MemLp (fun u : EuclideanSpace ℝ ι => u i) 2 (stdGaussian (EuclideanSpace ℝ ι)) := fun i =>
    (EuclideanSpace.proj (𝕜 := ℝ) i).comp_memLp' (IsGaussian.memLp_two_id (μ := stdGaussian (EuclideanSpace ℝ ι)))
  have h1 : ∀ i, ∫ u : EuclideanSpace ℝ ι, u i ^ 2 ∂stdGaussian (EuclideanSpace ℝ ι) = 1 := fun i => by
    have hv := variance_eval_multivariateGaussian (μ := (0 : EuclideanSpace ℝ ι)) (S := 1) Matrix.PosSemidef.one i
    rw [multivariateGaussian_zero_one, variance_eq_sub (hi i)] at hv
    have h0 := integral_strongDual_stdGaussian (E := EuclideanSpace ℝ ι) (EuclideanSpace.proj (𝕜 := ℝ) i)
    have h0' : ∫ u : EuclideanSpace ℝ ι, u i ∂stdGaussian (EuclideanSpace ℝ ι) = 0 := h0
    rw [h0'] at hv
    simpa using hv
  simp only [EuclideanSpace.norm_sq_eq, Real.norm_eq_abs, sq_abs]
  rw [integral_finsetSum _ fun i _ => (hi i).integrable_sq]
  simp [h1]

theorem memLp_affine : MemLp id 2 ((stdGaussian (EuclideanSpace ℝ ι)).map fun u => m + toEuclideanCLM (𝕜 := ℝ) A u) := by
  rw [map_affine_eq_multivariateGaussian]; exact IsGaussian.memLp_two_id

theorem absolutelyContinuous_affine (hA : A.det ≠ 0) :
    ((stdGaussian (EuclideanSpace ℝ ι)).map fun u => m + toEuclideanCLM (𝕜 := ℝ) A u) ≪ volume := by
  rw [map_affine_eq_withDensity hA]; exact withDensity_absolutelyContinuous _ _

theorem llr_affine (hA : A.det ≠ 0) :
    llr ((stdGaussian (EuclideanSpace ℝ ι)).map fun u => m + toEuclideanCLM (𝕜 := ℝ) A u) volume
      =ᵐ[(stdGaussian (EuclideanSpace ℝ ι)).map fun u => m + toEuclideanCLM (𝕜 := ℝ) A u]
      fun x => Real.log (gaussianPdf m A x) := by
  refine (absolutelyContinuous_affine hA).ae_le ?_
  have hc : Continuous (gaussianPdf m A) := continuous_gaussianPdf
  have h := Measure.rnDeriv_withDensity (volume : Measure (EuclideanSpace ℝ ι))
    (f := fun x => ENNReal.ofReal (gaussianPdf m A x)) (by fun_prop)
  filter_upwards [h] with x hx
  rw [llr, map_affine_eq_withDensity hA, hx, ENNReal.toReal_ofReal (gaussianPdf_pos hA x).le]

omit [DecidableEq ι] in
theorem integrable_norm_sq_stdGaussian :
    Integrable (fun u => ‖u‖ ^ 2) (stdGaussian (EuclideanSpace ℝ ι)) :=
  (IsGaussian.memLp_two_id (μ := stdGaussian (EuclideanSpace ℝ ι))).integrable_norm_pow (by norm_num)

theorem integrable_llr_affine (hA : A.det ≠ 0) :
    Integrable (llr ((stdGaussian (EuclideanSpace ℝ ι)).map fun u => m + toEuclideanCLM (𝕜 := ℝ) A u) volume)
      ((stdGaussian (EuclideanSpace ℝ ι)).map fun u => m + toEuclideanCLM (𝕜 := ℝ) A u) := by
  refine Integrable.congr ?_ (llr_affine hA).symm
  have hc : Continuous (gaussianPdf m A) := continuous_gaussianPdf
  rw [integrable_map_measure (hc.log fun x => (gaussianPdf_pos hA x).ne').aestronglyMeasurable (by fun_prop)]
  refine ((integrable_const (-Real.log |A.det| - Fintype.card ι / 2 * Real.log (2 * Real.pi))).sub
    (integrable_norm_sq_stdGaussian.div_const 2)).congr (.of_forall fun u => ?_)
  simp [log_gaussianPdf hA, inv_affine hA]

/-- **The entropy of `N(m, A Aᵀ)`** is `log |det A| + n/2 (1 + log 2π)`. -/
theorem shannonEntropy_affine (hA : A.det ≠ 0) :
    shannonEntropy volume ((stdGaussian (EuclideanSpace ℝ ι)).map fun u => m + toEuclideanCLM (𝕜 := ℝ) A u) =
      Real.log |A.det| + Fintype.card ι / 2 * (1 + Real.log (2 * Real.pi)) := by
  have hc : Continuous (gaussianPdf m A) := continuous_gaussianPdf
  rw [shannonEntropy, integral_congr_ae (llr_affine hA), integral_map (by fun_prop)
    (hc.log fun x => (gaussianPdf_pos hA x).ne').aestronglyMeasurable]
  simp only [log_gaussianPdf hA, add_sub_cancel_left, inv_affine hA]
  rw [integral_sub (integrable_const _) (integrable_norm_sq_stdGaussian.div_const 2), integral_div,
    integral_norm_sq_stdGaussian]
  simp only [integral_const, probReal_univ, one_smul]
  ring

end Density

end Lenticulum
