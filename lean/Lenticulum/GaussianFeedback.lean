import Lenticulum.AncestralSteps
import Lenticulum.FeedbackSchedules

/-!
# Block clocks of a Gaussian law, chosen with feedback

Vault note: `Relation and Clock Experiments`, §8 (F26), for the Gaussian laws of §6. The clocks of a run are the decays of the coordinates, see `Lenticulum.AncestralSteps`; the next ones may
depend on everything known so far (`IsRun`).

* `exact_feedback`: with exact reverse steps the end has the exact law given the start.
* `ancestral_feedback`: with ancestral steps and the exact denoiser the end has the exact conditional mean.
-/

open MeasureTheory ProbabilityTheory Matrix

namespace Lenticulum

variable {ι : Type} [Fintype ι] [DecidableEq ι] (m₀ : EuclideanSpace ℝ ι) (S₀ : Matrix ι ι ℝ)

/-! ### Measurability in the clocks -/

section Measurability

variable {Y : Type*} [MeasurableSpace Y]

omit [Fintype ι] in
theorem measurable_diagonal {d : Y → ι → ℝ} (hd : Measurable d) : Measurable fun y => diagonal (d y) :=
  measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => by
    by_cases h : i = j
    · subst h; simp only [diagonal_apply_eq]; exact (measurable_pi_apply i).comp hd
    · simp [h]

omit [DecidableEq ι] in
theorem measurable_mul_matrix {M N : Y → Matrix ι ι ℝ} (hM : Measurable M) (hN : Measurable N) : Measurable fun y => M y * N y :=
  measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => by
    simp only [Matrix.mul_apply]
    exact Finset.measurable_sum _ fun k _ => ((measurable_pi_apply k).comp ((measurable_pi_apply i).comp hM)).mul
      ((measurable_pi_apply j).comp ((measurable_pi_apply k).comp hN))

omit [Fintype ι] [DecidableEq ι] in
theorem measurable_add_matrix {M N : Y → Matrix ι ι ℝ} (hM : Measurable M) (hN : Measurable N) : Measurable fun y => M y + N y :=
  measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j =>
    ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp hM)).add ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp hN))

omit [Fintype ι] [DecidableEq ι] in
theorem measurable_sub_matrix {M N : Y → Matrix ι ι ℝ} (hM : Measurable M) (hN : Measurable N) : Measurable fun y => M y - N y :=
  measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j =>
    ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp hM)).sub ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp hN))

omit [Fintype ι] [DecidableEq ι] in
theorem measurable_transpose {M : Y → Matrix ι ι ℝ} (hM : Measurable M) : Measurable fun y => (M y)ᵀ :=
  measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => (measurable_pi_apply i).comp ((measurable_pi_apply j).comp hM)

theorem measurable_inv_matrix {M : Y → Matrix ι ι ℝ} (hM : Measurable M) : Measurable fun y => (M y)⁻¹ := by
  have h1 : Measurable fun A : ι → ι → ℝ => (Matrix.of A).det := (Continuous.matrix_det (continuous_id : Continuous fun A : Matrix ι ι ℝ => A)).measurable
  refine measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_
  have h2 : Measurable fun A : ι → ι → ℝ => (Matrix.of A).adjugate i j :=
    ((Continuous.matrix_adjugate (continuous_id : Continuous fun A : Matrix ι ι ℝ => A)).matrix_elem i j).measurable
  simp only [Matrix.inv_def, Ring.inverse_eq_inv', Matrix.smul_apply, smul_eq_mul]
  exact (h1.comp hM).inv.mul (h2.comp hM)

theorem measurable_gaussian {m : Y → EuclideanSpace ℝ ι} {S : Y → Matrix ι ι ℝ} (hm : Measurable m) (hS : Measurable S) :
    Measurable fun y => multivariateGaussian (m y) (S y) := by
  fun_prop

omit [DecidableEq ι] in
theorem measurable_matMap_apply {M : Y → Matrix ι ι ℝ} (hM : Measurable M) {x : Y → EuclideanSpace ℝ ι} (hx : Measurable x) :
    Measurable fun y => matMap (M y) (x y) := by
  refine (WithLp.measurable_toLp 2 (ι → ℝ)).comp (measurable_pi_iff.2 fun i => ?_)
  simp only [Matrix.mulVec, dotProduct]
  exact Finset.measurable_sum _ fun k _ => ((measurable_pi_apply k).comp ((measurable_pi_apply i).comp hM)).mul
    ((measurable_pi_apply k).comp ((WithLp.measurable_ofLp 2 (ι → ℝ)).comp hx))

variable {α a : Y → ι → ℝ} (hα : Measurable α) (ha : Measurable a)
include hα

theorem measurable_noisyCov : Measurable fun y => noisyCov S₀ (α y) :=
  measurable_add_matrix (measurable_mul_matrix (measurable_mul_matrix (measurable_diagonal hα) measurable_const) (measurable_diagonal hα))
    (measurable_diagonal (measurable_pi_iff.2 fun i => measurable_const.sub (((measurable_pi_apply i).comp hα).pow_const 2)))

theorem measurable_denoiseGain : Measurable fun y => denoiseGain S₀ (α y) :=
  measurable_mul_matrix (measurable_mul_matrix measurable_const (measurable_diagonal hα)) (measurable_inv_matrix (measurable_noisyCov S₀ hα))

include ha

omit [Fintype ι] [DecidableEq ι] in
theorem measurable_ratio (i : ι) : Measurable fun y => ratio (α y) (a y) i := ((measurable_pi_apply i).comp hα).div ((measurable_pi_apply i).comp ha)

omit [Fintype ι] in
theorem measurable_bridge : (Measurable fun y => bridgeNoisy (α y) (a y)) ∧ (Measurable fun y => bridgeClean (α y) (a y)) ∧
    Measurable fun y => bridgeCov (α y) (a y) := by
  have h1 : ∀ i, Measurable fun y => α y i := fun i => (measurable_pi_apply i).comp hα
  have h2 : ∀ i, Measurable fun y => a y i := fun i => (measurable_pi_apply i).comp ha
  have h3 := measurable_ratio hα ha
  refine ⟨measurable_diagonal (measurable_pi_iff.2 fun i => ?_), measurable_diagonal (measurable_pi_iff.2 fun i => ?_),
    measurable_diagonal (measurable_pi_iff.2 fun i => ?_)⟩
  · exact ((h3 i).mul (measurable_const.sub ((h2 i).pow_const 2))).div (measurable_const.sub ((h1 i).pow_const 2))
  · exact ((h2 i).mul (measurable_const.sub ((h3 i).pow_const 2))).div (measurable_const.sub ((h1 i).pow_const 2))
  · exact ((measurable_const.sub ((h2 i).pow_const 2)).mul (measurable_const.sub ((h3 i).pow_const 2))).div (measurable_const.sub ((h1 i).pow_const 2))

theorem measurable_stepGain : Measurable fun y => stepGain S₀ (α y) (a y) :=
  measurable_add_matrix (measurable_bridge hα ha).1 (measurable_mul_matrix (measurable_bridge hα ha).2.1 (measurable_denoiseGain S₀ hα))

theorem measurable_stepShift : Measurable fun y => stepShift m₀ S₀ (α y) (a y) :=
  measurable_matMap_apply (measurable_bridge hα ha).2.1
    (measurable_const.sub (measurable_matMap_apply (measurable_mul_matrix (measurable_denoiseGain S₀ hα) (measurable_diagonal hα)) measurable_const))

theorem measurable_exactCov : Measurable fun y => exactCov S₀ (α y) (a y) :=
  measurable_add_matrix (measurable_bridge hα ha).2.2 (measurable_mul_matrix (measurable_mul_matrix (measurable_bridge hα ha).2.1
    (measurable_sub_matrix measurable_const (measurable_mul_matrix (measurable_mul_matrix (measurable_denoiseGain S₀ hα) (measurable_noisyCov S₀ hα))
      (measurable_transpose (measurable_denoiseGain S₀ hα))))) (measurable_bridge hα ha).2.1)

end Measurability

/-! ### The steps as kernels of clocks and state -/

/-- The mean of a reverse step from the clocks `z.1.1` to `z.1.2`, at the state `z.2`. -/
noncomputable def stepMean (z : ((ι → ℝ) × (ι → ℝ)) × EuclideanSpace ℝ ι) : EuclideanSpace ℝ ι := matMap (stepGain S₀ z.1.1 z.1.2) z.2 + stepShift m₀ S₀ z.1.1 z.1.2

theorem measurable_stepMean : Measurable (stepMean m₀ S₀) :=
  (measurable_matMap_apply (measurable_stepGain S₀ (measurable_fst.comp measurable_fst) (measurable_snd.comp measurable_fst)) measurable_snd).add
    (measurable_stepShift m₀ S₀ (measurable_fst.comp measurable_fst) (measurable_snd.comp measurable_fst))

/-- `exactStep` as a kernel of the clocks and the state. -/
noncomputable def exactKernel : Kernel (((ι → ℝ) × (ι → ℝ)) × EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι) where
  toFun z := exactStep m₀ S₀ z.1.1 z.1.2 z.2
  measurable' := measurable_gaussian (measurable_stepMean m₀ S₀)
    (measurable_exactCov S₀ (measurable_fst.comp measurable_fst) (measurable_snd.comp measurable_fst))

/-- `ancestralStep` as a kernel of the clocks and the state. -/
noncomputable def ancestralKernel : Kernel (((ι → ℝ) × (ι → ℝ)) × EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι) where
  toFun z := ancestralStep m₀ S₀ z.1.1 z.1.2 z.2
  measurable' := measurable_gaussian (measurable_stepMean m₀ S₀)
    (measurable_bridge (measurable_fst.comp measurable_fst) (measurable_snd.comp measurable_fst)).2.2

theorem exactKernel_apply (α a : ι → ℝ) (x : EuclideanSpace ℝ ι) : exactKernel m₀ S₀ ((α, a), x) = exactStep m₀ S₀ α a x := rfl

theorem ancestralKernel_apply (α a : ι → ℝ) (x : EuclideanSpace ℝ ι) : ancestralKernel m₀ S₀ ((α, a), x) = ancestralStep m₀ S₀ α a x := rfl

instance : IsMarkovKernel (exactKernel m₀ S₀) := ⟨fun z => by change IsProbabilityMeasure (affineGaussian _ _ _ _); infer_instance⟩

instance : IsMarkovKernel (ancestralKernel m₀ S₀) := ⟨fun z => by change IsProbabilityMeasure (affineGaussian _ _ _ _); infer_instance⟩

/-! ### Feedback -/

variable {m₀ S₀} {Ω : Type*} {mΩ : MeasurableSpace Ω} {P : Measure Ω} [IsFiniteMeasure P] {ℱ : Filtration ℕ mΩ} {u : ℕ → Ω → ι → ℝ} {x : ℕ → Ω → EuclideanSpace ℝ ι} {n : ℕ}
  {e : ι → ℝ}

/-- **Exact reverse steps, chosen with feedback.** Whatever the choices of the clocks, on every event known at the start the end has the law of the one exact step from the
clocks of the start to the clocks `e` of the end. -/
theorem exact_feedback (hS : S₀.PosSemidef) (h : IsRun (exactKernel m₀ S₀) IsStep P ℱ u x (n + 1)) (he : ∀ᵐ ω ∂P, u (n + 1) ω = e) {A : Set Ω} (hA : MeasurableSet[ℱ 0] A)
    {s : Set (EuclideanSpace ℝ ι)} (hs : MeasurableSet s) : P (A ∩ x (n + 1) ⁻¹' s) = ∫⁻ ω in A, exactStep m₀ S₀ (u 0 ω) e (x 0 ω) s ∂P := by
  refine h.law_end (fun _ _ _ => IsStep.trans) rfl he (fun α a y t h1 h2 ht => ?_) hA hs
  simp only [exactKernel_apply]
  rw [← exactStep_comp h1 h2 hS, Kernel.comp_apply' _ _ _ ht]

/-- The mean of an affine Gaussian kernel after a Gaussian state. -/
theorem integral_matMap_add (G : Matrix ι ι ℝ) (c m : EuclideanSpace ℝ ι) (S : Matrix ι ι ℝ) :
    ∫ z, (matMap G z + c) ∂multivariateGaussian m S = matMap G m + c := by
  let L : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι := LinearMap.toContinuousLinearMap
    { toFun := matMap G, map_add' := matMap_add G, map_smul' := fun r x => by simp [matMap, Matrix.mulVec_smul] }
  have hi : Integrable (fun z : EuclideanSpace ℝ ι => z) (multivariateGaussian m S) := IsGaussian.integrable_id
  have h1 : ∫ z, matMap G z ∂multivariateGaussian m S = matMap G m := by
    have := L.integral_comp_comm hi
    rw [show ∫ z, z ∂multivariateGaussian m S = m from integral_id_multivariateGaussian] at this
    exact this
  have h2 : Integrable (fun z => matMap G z) (multivariateGaussian m S) := L.integrable_comp hi
  rw [integral_add h2 (integrable_const c), h1]
  simp

/-- **Ancestral steps, chosen with feedback.** With the exact denoiser the end has, given everything known at the start, the exact conditional mean, whatever the choices of the clocks.
The integrals along the run are assumed to exist. -/
theorem ancestral_feedback (hS : S₀.PosSemidef) (h : IsRun (ancestralKernel m₀ S₀) IsStep P ℱ u x (n + 1)) (he : ∀ᵐ ω ∂P, u (n + 1) ω = e) (hi : Integrable (x (n + 1)) P)
    (hi' : ∀ k ≤ n, Integrable (fun ω => matMap (stepGain S₀ (u k ω) e) (x k ω) + stepShift m₀ S₀ (u k ω) e) P) :
    P[x (n + 1) | ℱ 0] =ᵐ[P] fun ω => ∫ z, z ∂exactStep m₀ S₀ (u 0 ω) e (x 0 ω) := by
  have hmean : ∀ α y, ∫ z, z ∂exactStep m₀ S₀ α e y = matMap (stepGain S₀ α e) y + stepShift m₀ S₀ α e := fun α y => integral_id_multivariateGaussian
  simp only [hmean]
  refine h.condExp_eq (fun _ _ _ => IsStep.trans) rfl he (f := fun y => y) (v := fun α y => matMap (stepGain S₀ α e) y + stepShift m₀ S₀ α e) stronglyMeasurable_id
    ((measurable_stepMean m₀ S₀).comp (by fun_prop : Measurable fun z : (ι → ℝ) × EuclideanSpace ℝ ι => ((z.1, e), z.2))).stronglyMeasurable
    (fun α y _ => integral_id_multivariateGaussian) (fun α a y h1 h2 => ?_) hi hi'
  refine (integral_matMap_add _ _ _ _).trans ?_
  rw [matMap_add, matMap_matMap, stepGain_trans h1 h2 hS, add_assoc, stepShift_trans h1 h2 hS]

end Lenticulum
