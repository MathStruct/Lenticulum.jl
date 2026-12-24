import Lenticulum.HardInputs
import Lenticulum.LevelHessian

/-!
# The Gaussian loss with hard inputs, compared with the Laplace covariance

`vault/Relation Learners/The Implicit Diffusion Factor as a Statistical Game.md` §6, item 1. For data in a ball the learner's loss with a Gaussian inversion
on the free coordinates (`clampedGame_gaussian`) is stationary in `(m, A)` if and only if

* the mean gradient of the query energy over the inversion is 0, and
* the precision `(A Aᵀ)⁻¹` is the mean of `J_FF` over the inversion (`isStationaryGaussian_clamped_iff`).

`laplace_belief` has instead a zero gradient at the answer and `J_FF` at the answer. The two agree if `J_FF` is constant (`isStationaryGaussian_iff_of_const`), and
differ by at most the Lipschitz constant of `J_FF` times the distance and the width (`norm_precision_sub_le`).
-/

open MeasureTheory ProbabilityTheory Module Matrix
open scoped InnerProductSpace

namespace Lenticulum

variable {ι : Type} [Fintype ι] [DecidableEq ι] (hard : ι → Prop) [DecidablePred hard]
  (μ : Measure (EuclideanSpace ℝ ι)) {K : Type*} [Fintype K] {w s : K → ℝ} (b : K → EuclideanSpace ℝ ι) (ρ : ι → ℝ)

/-- The diagonal matrix of the precisions `ρ²`. -/
noncomputable def softPrecision (ρ : ι → ℝ) : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι :=
  toEuclideanCLM (n := ι) (𝕜 := ℝ) (Matrix.diagonal fun i => ρ i ^ 2)

/-- The Hessian of the learner's potential plus the diagonal of `ρ²`, on all coordinates. -/
noncomputable def queryHessian (w s : K → ℝ) (z : EuclideanSpace ℝ ι) : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι :=
  ∑ k, w k • levelHessian μ (s k) (z + b k) + softPrecision ρ

/-- The block of an operator on the free coordinates. -/
noncomputable def freeBlock (T : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι) : EuclideanSpace ℝ (Free hard) →L[ℝ] EuclideanSpace ℝ (Free hard) :=
  (padZero fun i => ¬hard i).adjoint.comp (T.comp (padZero fun i => ¬hard i))

omit [DecidableEq ι] in
/-- Its quadratic form is that of the operator on configurations that are 0 at the hard inputs. -/
theorem inner_freeBlock (T : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι) (x x' : EuclideanSpace ℝ (Free hard)) :
    ⟪freeBlock hard T x, x'⟫_ℝ = ⟪T (padZero (fun i => ¬hard i) x), padZero (fun i => ¬hard i) x'⟫_ℝ := by
  rw [freeBlock, ContinuousLinearMap.comp_apply, ContinuousLinearMap.adjoint_inner_left, ContinuousLinearMap.comp_apply]

/-- **The block `J_FF` that `laplace_belief` inverts**, at the configuration `z`: the Hessian of the learner's potential plus the diagonal of `ρ²`, on the
free coordinates. -/
noncomputable def freeJacobian (w s : K → ℝ) (z : EuclideanSpace ℝ ι) : EuclideanSpace ℝ (Free hard) →L[ℝ] EuclideanSpace ℝ (Free hard) :=
  freeBlock hard (queryHessian μ b ρ w s z)

/-- The gradient of the query energy on all coordinates. -/
noncomputable def queryGradient (w s : K → ℝ) (z₀ z : EuclideanSpace ℝ ι) : EuclideanSpace ℝ ι :=
  ∑ k, w k • levelGradient μ (s k) (z + b k) + softPrecision ρ (z - z₀)

omit [DecidableEq ι] in
theorem hasFDerivAt_free {G : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι} {T : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι}
    {x : EuclideanSpace ℝ (Free hard)} {y : EuclideanSpace ℝ {i // hard i}} (h : HasFDerivAt G T (glue hard x y)) :
    HasFDerivAt (fun x => (padZero fun i => ¬hard i).adjoint (G (glue hard x y))) (freeBlock hard T) x := by
  unfold freeBlock
  generalize (padZero fun i => ¬hard i).adjoint = L
  have h3 : HasFDerivAt (fun x => glue hard x y) (padZero fun i => ¬hard i) x := (padZero fun i => ¬hard i).hasFDerivAt.add_const _
  have h5 : HasFDerivAt (fun x => G (glue hard x y)) (T.comp (padZero fun i => ¬hard i)) x := h.comp x h3
  exact L.hasFDerivAt.comp x h5

/-- The gradient of the query energy along the free coordinates. -/
noncomputable def freeGradient (w s : K → ℝ) (z₀ : EuclideanSpace ℝ ι) (x : EuclideanSpace ℝ (Free hard)) : EuclideanSpace ℝ (Free hard) :=
  (padZero fun i => ¬hard i).adjoint (queryGradient μ b ρ w s z₀ (glue hard x (part hard z₀)))

theorem hasGradientAt_softPenalty (z₀ z : EuclideanSpace ℝ ι) :
    HasGradientAt (fun z : EuclideanSpace ℝ ι => 1 / 2 * ∑ i, ρ i ^ 2 * (z i - z₀ i) ^ 2) (softPrecision ρ (z - z₀)) z := by
  rw [hasGradientAt_iff_hasFDerivAt]
  have h1 : ∀ i, HasFDerivAt (fun z : EuclideanSpace ℝ ι => z i) (EuclideanSpace.proj i : EuclideanSpace ℝ ι →L[ℝ] ℝ) z := fun i =>
    (EuclideanSpace.proj i : EuclideanSpace ℝ ι →L[ℝ] ℝ).hasFDerivAt
  refine ((HasFDerivAt.fun_sum fun i _ => (((h1 i).sub_const (z₀ i)).pow 2).const_mul (ρ i ^ 2)).const_mul (1 / 2)).congr_fderiv ?_
  ext v
  simp only [softPrecision, InnerProductSpace.toDual_apply_apply, PiLp.inner_apply, _root_.smul_apply, _root_.sum_apply, smul_eq_mul, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp [Matrix.mulVec_diagonal]
  ring

variable [IsProbabilityMeasure μ] (hs : ∀ k, 0 < s k) (z₀ : EuclideanSpace ℝ ι) {R : ℝ} (hR : ∀ᵐ y ∂μ, ‖y‖ ≤ R)
include hs hR

theorem hasGradientAt_queryEnergy_glue (x : EuclideanSpace ℝ (Free hard)) :
    HasGradientAt (fun x => queryEnergy (averagedPotential μ w s b) ρ z₀ (glue hard x (part hard z₀))) (freeGradient hard μ b ρ w s z₀ x) x := by
  set z := glue hard x (part hard z₀)
  have h1 : ∀ k, HasFDerivAt (fun z => levelPotential μ (s k) (z + b k)) (innerSL ℝ (levelGradient μ (s k) (z + b k))) z := fun k =>
    (hasFDerivAt_comp_add_right (b k)).mpr (hasGradientAt_levelPotential (hs k) hR (z + b k)).hasFDerivAt
  have h2 : HasFDerivAt (averagedPotential μ w s b) (∑ k, w k • innerSL ℝ (levelGradient μ (s k) (z + b k))) z :=
    HasFDerivAt.fun_sum fun k _ => (h1 k).const_mul (w k)
  have h3 : HasFDerivAt (fun x => glue hard x (part hard z₀)) (padZero fun i => ¬hard i) x := (padZero fun i => ¬hard i).hasFDerivAt.add_const _
  rw [hasGradientAt_iff_hasFDerivAt]
  refine ((h2.add (hasGradientAt_softPenalty ρ z₀ z).hasFDerivAt).comp x h3).congr_fderiv ?_
  ext v
  simp only [ContinuousLinearMap.comp_apply, freeGradient, queryGradient, InnerProductSpace.toDual_apply_apply, ContinuousLinearMap.adjoint_inner_left, inner_add_left,
    sum_inner, _root_.add_apply, _root_.sum_apply, _root_.smul_apply, innerSL_apply_apply, inner_smul_left, conj_trivial, smul_eq_mul, z]

theorem hasFDerivAt_queryGradient (z : EuclideanSpace ℝ ι) : HasFDerivAt (queryGradient μ b ρ w s z₀) (queryHessian μ b ρ w s z) z := by
  have h1 : ∀ k, HasFDerivAt (fun z => levelGradient μ (s k) (z + b k)) (levelHessian μ (s k) (z + b k)) z := fun k =>
    (hasFDerivAt_comp_add_right (b k)).mpr (hasFDerivAt_levelGradient (hs k) hR (z + b k))
  have h2 : HasFDerivAt (fun z => ∑ k, w k • levelGradient μ (s k) (z + b k)) (∑ k, w k • levelHessian μ (s k) (z + b k)) z :=
    HasFDerivAt.fun_sum fun k _ => (h1 k).const_smul (w k)
  have h4 : HasFDerivAt (fun z => softPrecision ρ (z - z₀)) (softPrecision ρ) z := by
    generalize softPrecision ρ = L
    exact (L.hasFDerivAt.comp z ((hasFDerivAt_id z).sub_const z₀)).congr_fderiv (ContinuousLinearMap.comp_id L)
  exact h2.add h4

theorem hasFDerivAt_freeGradient (x : EuclideanSpace ℝ (Free hard)) :
    HasFDerivAt (freeGradient hard μ b ρ w s z₀) (freeJacobian hard μ b ρ w s (glue hard x (part hard z₀))) x := by
  refine hasFDerivAt_free hard (G := queryGradient μ b ρ w s z₀) (T := queryHessian μ b ρ w s (glue hard x (part hard z₀))) ?_
  exact hasFDerivAt_queryGradient μ b ρ hs z₀ hR _

theorem exists_norm_freeJacobian_le : ∃ C : ℝ, ∀ z, ‖freeJacobian hard μ b ρ w s z‖ ≤ C := by
  refine ⟨‖(padZero fun i => ¬hard i).adjoint‖ * ((∑ k, |w k| * ((s k ^ 2)⁻¹ * (1 + (s k ^ 2)⁻¹ * (2 * R ^ 2))) + ‖softPrecision ρ‖) *
    ‖padZero fun i => ¬hard i‖), fun z => ?_⟩
  refine (ContinuousLinearMap.opNorm_comp_le _ _).trans (mul_le_mul_of_nonneg_left ((ContinuousLinearMap.opNorm_comp_le _ _).trans ?_) (norm_nonneg _))
  refine mul_le_mul_of_nonneg_right ((norm_add_le _ _).trans (add_le_add_left ((norm_sum_le _ _).trans (Finset.sum_le_sum fun k _ => ?_)) _)) (norm_nonneg _)
  rw [norm_smul, Real.norm_eq_abs]
  exact mul_le_mul_of_nonneg_left (norm_levelHessian_le (hs k) hR _) (abs_nonneg _)

theorem continuous_freeJacobian : Continuous (freeJacobian hard μ b ρ w s) := by
  have h1 : Continuous (queryHessian μ b ρ w s) :=
    (continuous_finsetSum _ fun k _ => ((continuous_levelHessian (hs k) hR).comp (continuous_id.add continuous_const)).const_smul (w k)).add
      continuous_const
  exact continuous_const.clm_comp (h1.clm_comp continuous_const)

/-- **The stationary points of the learner's Gaussian loss**, for data in a ball. The mean gradient over the inversion is 0, and the precision is the mean of
`J_FF` over the inversion. `laplace_belief` has instead a zero gradient at one point, the answer, and `J_FF` at that point. -/
theorem isStationaryGaussian_clamped_iff (m : EuclideanSpace ℝ (Free hard)) {A : Matrix (Free hard) (Free hard) ℝ} (hA : A.det ≠ 0) :
    IsStationaryGaussian (fun x => queryEnergy (averagedPotential μ w s b) ρ z₀ (glue hard x (part hard z₀))) m A ↔
      ∫ u, freeGradient hard μ b ρ w s z₀ (m + toEuclideanCLM (n := Free hard) (𝕜 := ℝ) A u) ∂stdGaussian (EuclideanSpace ℝ (Free hard)) = 0 ∧
        ∫ u, freeJacobian hard μ b ρ w s (glue hard (m + toEuclideanCLM (n := Free hard) (𝕜 := ℝ) A u) (part hard z₀))
          ∂stdGaussian (EuclideanSpace ℝ (Free hard)) = toEuclideanCLM (n := Free hard) (𝕜 := ℝ) (A * Aᵀ)⁻¹ := by
  obtain ⟨C, hC⟩ := exists_norm_freeJacobian_le (w := w) hard μ b ρ hs hR
  exact isStationaryGaussian_iff (hasGradientAt_queryEnergy_glue hard μ b ρ hs z₀ hR) (hasFDerivAt_freeGradient hard μ b ρ hs z₀ hR) (fun x => hC _) m
    ((continuous_freeJacobian hard μ b ρ hs hR).comp (by fun_prop)) hA

end Lenticulum
