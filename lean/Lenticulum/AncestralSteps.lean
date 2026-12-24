import Lenticulum.GaussianInversion

/-!
# Ancestral steps with an exact denoiser

Vault note: `Relation and Clock Experiments`, §6 (F23). The clean law is `N(m₀, S₀)` on `ℝⁿ`, every coordinate has its own clock, and the decays `α i = exp (-u i / 2)`
say how much of coordinate `i` is left: `x = α x₀ + √(1 - α²) ε`. A reverse step goes from decays `α` to larger ones `a`.

* `gaussian_bayes`: when an affine Gaussian kernel inverts another one.
* `denoise_exact`: the posterior of `x₀` given `x`, with mean `denoised`; `bridge_exact`: the law of `x_a` given `x_α` and `x₀`.
* `ancestralStep` puts the denoised state into the bridge; `exactStep_exact`: the exact reverse kernel has the same mean and a larger covariance.
* `ancestral_chain`: along every path the composed ancestral steps have the exact conditional mean of the end given the start, and a covariance that
  is at most the exact one.
-/

open MeasureTheory ProbabilityTheory Matrix Complex
open scoped InnerProductSpace MatrixOrder

namespace Lenticulum

variable {ι κ : Type} [Fintype ι] [DecidableEq ι] [Fintype κ] [DecidableEq κ]

/-! ### Affine Gaussian kernels -/

/-- A matrix as a linear map of Euclidean spaces. -/
noncomputable def matMap (M : Matrix κ ι ℝ) (x : EuclideanSpace ℝ ι) : EuclideanSpace ℝ κ := WithLp.toLp 2 (M *ᵥ x.ofLp)

omit [DecidableEq ι] [DecidableEq κ] in
theorem inner_matMap (M : Matrix κ ι ℝ) (t : EuclideanSpace ℝ κ) (x : EuclideanSpace ℝ ι) : ⟪t, matMap M x⟫_ℝ = ⟪matMap Mᵀ t, x⟫_ℝ := by
  simp only [EuclideanSpace.inner_eq_star_dotProduct, matMap, star_trivial]
  rw [dotProduct_comm, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, dotProduct_comm]

omit [DecidableEq ι] [Fintype κ] [DecidableEq κ] in
theorem continuous_matMap (M : Matrix κ ι ℝ) : Continuous (matMap M) := by
  unfold matMap
  exact (PiLp.continuous_toLp 2 _).comp (continuous_const.matrix_mulVec (PiLp.continuous_ofLp 2 _))

theorem measurable_multivariateGaussian_left (S : Matrix κ κ ℝ) : Measurable fun m : EuclideanSpace ℝ κ => multivariateGaussian m S :=
  (measurable_multivariateGaussian (ι := κ)).of_uncurry_right

omit [DecidableEq ι] [DecidableEq κ] in
theorem measurable_matMap_add (M : Matrix κ ι ℝ) (c : EuclideanSpace ℝ κ) : Measurable fun x => matMap M x + c :=
  (continuous_matMap M).measurable.add_const c

omit [DecidableEq ι] [Fintype κ] [DecidableEq κ] in
theorem matMap_add (M : Matrix κ ι ℝ) (x y : EuclideanSpace ℝ ι) : matMap M (x + y) = matMap M x + matMap M y := by
  simp [matMap, Matrix.mulVec_add]

omit [DecidableEq ι] [Fintype κ] [DecidableEq κ] in
theorem matMap_sub (M : Matrix κ ι ℝ) (x y : EuclideanSpace ℝ ι) : matMap M (x - y) = matMap M x - matMap M y := by
  simp [matMap, Matrix.mulVec_sub]

omit [DecidableEq ι] [Fintype κ] [DecidableEq κ] in
theorem add_matMap (M N : Matrix κ ι ℝ) (x : EuclideanSpace ℝ ι) : matMap (M + N) x = matMap M x + matMap N x := by
  simp [matMap, Matrix.add_mulVec]

omit [DecidableEq ι] [DecidableEq κ] in
theorem matMap_matMap {l : Type} (M : Matrix l κ ℝ) (N : Matrix κ ι ℝ) (x : EuclideanSpace ℝ ι) : matMap M (matMap N x) = matMap (M * N) x := by
  simp [matMap, Matrix.mulVec_mulVec]

/-- The kernel `x ↦ N(M x + c, S)`. -/
noncomputable def affineGaussian (M : Matrix κ ι ℝ) (c : EuclideanSpace ℝ κ) (S : Matrix κ κ ℝ) : Kernel (EuclideanSpace ℝ ι) (EuclideanSpace ℝ κ) where
  toFun x := multivariateGaussian (matMap M x + c) S
  measurable' := (measurable_multivariateGaussian_left S).comp (measurable_matMap_add M c)

omit [DecidableEq ι] in
theorem affineGaussian_apply (M : Matrix κ ι ℝ) (c : EuclideanSpace ℝ κ) (S : Matrix κ κ ℝ) (x : EuclideanSpace ℝ ι) :
    affineGaussian M c S x = multivariateGaussian (matMap M x + c) S := rfl

instance (M : Matrix κ ι ℝ) (c : EuclideanSpace ℝ κ) (S : Matrix κ κ ℝ) : IsMarkovKernel (affineGaussian M c S) :=
  ⟨fun x => by rw [affineGaussian_apply]; infer_instance⟩

/-- The characteristic function of a prior followed by an affine Gaussian kernel. -/
theorem integral_exp_affineGaussian {m : EuclideanSpace ℝ ι} {S : Matrix ι ι ℝ} (hS : S.PosSemidef) (F : Matrix κ ι ℝ) (c : EuclideanSpace ℝ κ)
    {N : Matrix κ κ ℝ} (hN : N.PosSemidef) (s : EuclideanSpace ℝ ι) (t : EuclideanSpace ℝ κ) :
    ∫ x, ∫ y, cexp ((⟪s, x⟫_ℝ + ⟪t, y⟫_ℝ : ℝ) * I) ∂affineGaussian F c N x ∂multivariateGaussian m S =
      cexp ((⟪s, m⟫_ℝ + ⟪t, matMap F m + c⟫_ℝ : ℝ) * I -
        ((s + matMap Fᵀ t).ofLp ⬝ᵥ S *ᵥ (s + matMap Fᵀ t).ofLp + t.ofLp ⬝ᵥ N *ᵥ t.ofLp : ℝ) / 2) := by
  have h1 : ∀ x, ∫ y, cexp ((⟪s, x⟫_ℝ + ⟪t, y⟫_ℝ : ℝ) * I) ∂affineGaussian F c N x =
      cexp ((⟪s + matMap Fᵀ t, x⟫_ℝ : ℝ) * I) * cexp ((⟪t, c⟫_ℝ : ℝ) * I - (t.ofLp ⬝ᵥ N *ᵥ t.ofLp : ℝ) / 2) := fun x => by
    have h2 := charFun_multivariateGaussian (μ := matMap F x + c) hN t
    rw [charFun_apply] at h2
    have h3 : ∀ y : EuclideanSpace ℝ κ, cexp ((⟪s, x⟫_ℝ + ⟪t, y⟫_ℝ : ℝ) * I) = cexp ((⟪s, x⟫_ℝ : ℝ) * I) * cexp ((⟪y, t⟫_ℝ : ℝ) * I) := fun y => by
      rw [← Complex.exp_add, real_inner_comm y t]; congr 1; push_cast; ring
    simp only [h3]
    rw [integral_const_mul, affineGaussian_apply, h2, ← Complex.exp_add, ← Complex.exp_add, inner_add_right, inner_matMap, inner_add_left]
    congr 1; push_cast; ring
  simp only [h1]
  rw [integral_mul_const]
  have h2 := charFun_multivariateGaussian (μ := m) hS (s + matMap Fᵀ t)
  rw [charFun_apply] at h2
  simp only [real_inner_comm (s + matMap Fᵀ t)] at h2
  rw [show (∫ x : EuclideanSpace ℝ ι, cexp ((⟪s + matMap Fᵀ t, x⟫_ℝ : ℝ) * I) ∂multivariateGaussian m S) = _ from h2, ← Complex.exp_add,
    inner_add_right, inner_matMap, inner_add_left]
  congr 1; push_cast; ring

omit [Fintype ι] [DecidableEq ι] in
theorem transpose_of_posSemidef {S : Matrix ι ι ℝ} (hS : S.PosSemidef) : Sᵀ = S := by
  rw [← Matrix.conjTranspose_eq_transpose_of_trivial]; exact hS.isHermitian

omit [DecidableEq ι] [DecidableEq κ] in
/-- The quadratic forms on the two sides of Bayes' rule agree. -/
theorem quadratic_bayes {S V : Matrix ι ι ℝ} {N S' : Matrix κ κ ℝ} {F : Matrix κ ι ℝ} {G : Matrix ι κ ℝ} (hS : Sᵀ = S)
    (hS' : S' = F * S * Fᵀ + N) (hN : Nᵀ = N) (hG : G * S' = S * Fᵀ) (hVe : V = S - G * S' * Gᵀ) (s : ι → ℝ) (t : κ → ℝ) :
    (s + Fᵀ *ᵥ t) ⬝ᵥ S *ᵥ (s + Fᵀ *ᵥ t) + t ⬝ᵥ N *ᵥ t = (t + Gᵀ *ᵥ s) ⬝ᵥ S' *ᵥ (t + Gᵀ *ᵥ s) + s ⬝ᵥ V *ᵥ s := by
  have hS't : S'ᵀ = S' := by rw [hS']; simp [Matrix.transpose_mul, hS, hN, Matrix.mul_assoc]
  have hG' : S' * Gᵀ = F * S := by have := congrArg transpose hG; simpa [Matrix.transpose_mul, hS, hS't] using this
  have a1 : (Fᵀ *ᵥ t) ⬝ᵥ S *ᵥ s = t ⬝ᵥ (F * S) *ᵥ s := by rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec t F, ← Matrix.mulVec_transpose]
  have a2 : s ⬝ᵥ S *ᵥ (Fᵀ *ᵥ t) = t ⬝ᵥ (F * S) *ᵥ s := by
    rw [← a1, Matrix.dotProduct_mulVec s S, ← Matrix.mulVec_transpose, hS, dotProduct_comm]
  have a3 : (Fᵀ *ᵥ t) ⬝ᵥ S *ᵥ (Fᵀ *ᵥ t) = t ⬝ᵥ (F * S * Fᵀ) *ᵥ t := by
    rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec t F, ← Matrix.mulVec_transpose]
  have b1 : t ⬝ᵥ S' *ᵥ (Gᵀ *ᵥ s) = t ⬝ᵥ (F * S) *ᵥ s := by rw [Matrix.mulVec_mulVec, hG']
  have b2 : (Gᵀ *ᵥ s) ⬝ᵥ S' *ᵥ t = t ⬝ᵥ (F * S) *ᵥ s := by
    rw [← b1, Matrix.dotProduct_mulVec t S', ← Matrix.mulVec_transpose, hS't, dotProduct_comm]
  have b3 : (Gᵀ *ᵥ s) ⬝ᵥ S' *ᵥ (Gᵀ *ᵥ s) = s ⬝ᵥ (G * S' * Gᵀ) *ᵥ s := by
    rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec s G, ← Matrix.mulVec_transpose]
  simp only [Matrix.mulVec_add, add_dotProduct, dotProduct_add, a1, a2, a3, b1, b2, b3, hVe, Matrix.sub_mulVec, dotProduct_sub]
  rw [hS', Matrix.add_mulVec, dotProduct_add]
  ring

/-- **Bayes' rule for affine Gaussian kernels.** With the prior `N(m, S)` and the likelihood `y ~ N(F x + c, N)`, the kernel `N(G y + h, V)` is the
exact inversion if `G` is the regression matrix, `h` corrects the mean and `V` is the remaining covariance. -/
theorem gaussian_bayes {m h : EuclideanSpace ℝ ι} {c : EuclideanSpace ℝ κ} {S V : Matrix ι ι ℝ} {N : Matrix κ κ ℝ} {F : Matrix κ ι ℝ} {G : Matrix ι κ ℝ}
    {S' : Matrix κ κ ℝ} (hS : S.PosSemidef) (hN : N.PosSemidef) (hV : V.PosSemidef) (hS' : S' = F * S * Fᵀ + N) (hG : G * S' = S * Fᵀ)
    (hh : matMap G (matMap F m + c) + h = m) (hVe : V = S - G * S' * Gᵀ) :
    multivariateGaussian m S ⊗ₘ affineGaussian F c N =
      (multivariateGaussian (matMap F m + c) S' ⊗ₘ affineGaussian G h V).map Prod.swap := by
  have hS'p : S'.PosSemidef := by
    rw [hS']; exact Matrix.PosSemidef.add (by simpa using hS.mul_mul_conjTranspose_same F) hN
  refine Measure.ext_of_charFunDual (funext fun L => ?_)
  obtain ⟨s, t, hL⟩ : ∃ (s : EuclideanSpace ℝ ι) (t : EuclideanSpace ℝ κ), ∀ x y, L (x, y) = ⟪s, x⟫_ℝ + ⟪t, y⟫_ℝ := by
    refine ⟨(InnerProductSpace.toDual ℝ _).symm (L.comp (.inl ℝ _ _)), (InnerProductSpace.toDual ℝ _).symm (L.comp (.inr ℝ _ _)), fun x y => ?_⟩
    simp only [InnerProductSpace.toDual_symm_apply, ContinuousLinearMap.comp_apply, ContinuousLinearMap.inl_apply, ContinuousLinearMap.inr_apply,
      ← map_add, Prod.mk_add_mk, add_zero, zero_add]
  have hb : ∀ (ρ : Measure (EuclideanSpace ℝ ι × EuclideanSpace ℝ κ)) [IsFiniteMeasure ρ], Integrable (fun z => cexp (L z * I)) ρ := fun ρ _ =>
    Integrable.of_bound (by fun_prop) 1 (.of_forall fun z => by rw [Complex.norm_exp_ofReal_mul_I])
  have hb' : Integrable (fun z : EuclideanSpace ℝ κ × EuclideanSpace ℝ ι => cexp (L z.swap * I))
      (multivariateGaussian (matMap F m + c) S' ⊗ₘ affineGaussian G h V) :=
    Integrable.of_bound (by fun_prop) 1 (.of_forall fun z => by rw [Complex.norm_exp_ofReal_mul_I])
  rw [charFunDual_apply, charFunDual_apply, integral_map (by fun_prop) (by fun_prop), Measure.integral_compProd (hb _), Measure.integral_compProd hb']
  simp only [Prod.swap_prod_mk, hL]
  rw [integral_exp_affineGaussian hS F c hN]
  simp only [fun (x : EuclideanSpace ℝ ι) (y : EuclideanSpace ℝ κ) => add_comm ⟪s, x⟫_ℝ ⟪t, y⟫_ℝ]
  rw [integral_exp_affineGaussian hS'p G h hV, hh]
  have hq := quadratic_bayes (transpose_of_posSemidef hS) hS' (transpose_of_posSemidef hN) hG hVe s.ofLp t.ofLp
  have e1 : (s + matMap Fᵀ t).ofLp = s.ofLp + Fᵀ *ᵥ t.ofLp := rfl
  have e2 : (t + matMap Gᵀ s).ofLp = t.ofLp + Gᵀ *ᵥ s.ofLp := rfl
  rw [e1, e2, hq]

omit [DecidableEq ι] in
/-- **Two affine Gaussian kernels compose.** -/
theorem affineGaussian_comp {l : Type} [Fintype l] [DecidableEq l] (M : Matrix κ ι ℝ) (c : EuclideanSpace ℝ κ) {S : Matrix κ κ ℝ} (hS : S.PosSemidef)
    (M' : Matrix l κ ℝ) (c' : EuclideanSpace ℝ l) {S' : Matrix l l ℝ} (hS' : S'.PosSemidef) :
    affineGaussian M' c' S' ∘ₖ affineGaussian M c S = affineGaussian (M' * M) (matMap M' c + c') (M' * S * M'ᵀ + S') := by
  have hp : (M' * S * M'ᵀ + S').PosSemidef := Matrix.PosSemidef.add (by simpa using hS.mul_mul_conjTranspose_same M') hS'
  ext1 x
  refine Measure.ext_of_charFun (funext fun t => ?_)
  have h := integral_exp_affineGaussian (m := matMap M x + c) hS M' c' hS' 0 t
  simp only [inner_zero_left, zero_add] at h
  rw [affineGaussian_apply, charFun_multivariateGaussian hp, charFun_apply, ProbabilityTheory.Kernel.integral_comp (Integrable.of_bound (by fun_prop) 1
    (.of_forall fun z => by rw [Complex.norm_exp_ofReal_mul_I]))]
  simp only [real_inner_comm t]
  refine h.trans ?_
  have e1 : (matMap M'ᵀ t).ofLp = M'ᵀ *ᵥ t.ofLp := rfl
  have e2 : (M'ᵀ *ᵥ t.ofLp) ⬝ᵥ S *ᵥ (M'ᵀ *ᵥ t.ofLp) = t.ofLp ⬝ᵥ (M' * S * M'ᵀ) *ᵥ t.ofLp := by
    rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec t.ofLp M', ← Matrix.mulVec_transpose]
  rw [e1, e2, matMap_add, matMap_matMap, Matrix.add_mulVec, dotProduct_add, add_assoc]

/-! ### Clocks, the denoiser and the bridge -/

section Ring

variable {R : Type*} [Ring R]

theorem ring_schur {P Q K T Kt SD DS : R} (e1 : K * T = SD) (e2 : T * Kt = DS) :
    (P + Q * K) * T * (P + Kt * Q) = P * T * P + P * DS * Q + Q * SD * P + Q * (K * T * Kt) * Q := by
  rw [← e1, ← e2]; noncomm_ring

theorem ring_joseph (K D S T Kt : R) :
    (1 - K * D) * S * (1 - D * Kt) + K * (T - D * S * D) * Kt = S - K * (D * S) - S * D * Kt + K * (T * Kt) := by
  noncomm_ring

end Ring

section Steps

variable (m₀ : EuclideanSpace ℝ ι) (S₀ : Matrix ι ι ℝ) (α a : ι → ℝ)

/-- The covariance of the noise at the decays `α`. -/
def noiseCov : Matrix ι ι ℝ := diagonal fun i => 1 - α i ^ 2

/-- The covariance of the noisy state. -/
noncomputable def noisyCov : Matrix ι ι ℝ := diagonal α * S₀ * diagonal α + noiseCov α

/-- The law of the state at the decays `α`. -/
noncomputable def noisyLaw : Measure (EuclideanSpace ℝ ι) := multivariateGaussian (matMap (diagonal α) m₀) (noisyCov S₀ α)

/-- Diffusion from the clean state to the decays `α`. -/
noncomputable def diffuse : Kernel (EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι) := affineGaussian (diagonal α) 0 (noiseCov α)

/-- The decays left between `a` and `α`. -/
noncomputable def ratio : ι → ℝ := fun i => α i / a i

/-- The gain of the denoiser. -/
noncomputable def denoiseGain : Matrix ι ι ℝ := S₀ * diagonal α * (noisyCov S₀ α)⁻¹

/-- The exact denoiser `E[x₀ | x]`, see `denoise_exact`. -/
noncomputable def denoised (x : EuclideanSpace ℝ ι) : EuclideanSpace ℝ ι :=
  matMap (denoiseGain S₀ α) x + (m₀ - matMap (denoiseGain S₀ α * diagonal α) m₀)

/-- The covariance of `x₀` given `x`. -/
noncomputable def denoiseCov : Matrix ι ι ℝ := S₀ - denoiseGain S₀ α * noisyCov S₀ α * (denoiseGain S₀ α)ᵀ

/-- The weight of the noisy state in the bridge. -/
noncomputable def bridgeNoisy : Matrix ι ι ℝ := diagonal fun i => ratio α a i * (1 - a i ^ 2) / (1 - α i ^ 2)

/-- The weight of the clean state in the bridge. -/
noncomputable def bridgeClean : Matrix ι ι ℝ := diagonal fun i => a i * (1 - ratio α a i ^ 2) / (1 - α i ^ 2)

/-- The covariance of the bridge. -/
noncomputable def bridgeCov : Matrix ι ι ℝ := diagonal fun i => (1 - a i ^ 2) * (1 - ratio α a i ^ 2) / (1 - α i ^ 2)

/-- The linear part of a reverse step. -/
noncomputable def stepGain : Matrix ι ι ℝ := bridgeNoisy α a + bridgeClean α a * denoiseGain S₀ α

/-- The constant part of a reverse step. -/
noncomputable def stepShift : EuclideanSpace ℝ ι := matMap (bridgeClean α a) (m₀ - matMap (denoiseGain S₀ α * diagonal α) m₀)

/-- The covariance of the exact reverse step. -/
noncomputable def exactCov : Matrix ι ι ℝ := bridgeCov α a + bridgeClean α a * denoiseCov S₀ α * bridgeClean α a

/-- **The ancestral step** from the decays `α` to `a`; see `ancestralStep_apply`. -/
noncomputable def ancestralStep : Kernel (EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι) := affineGaussian (stepGain S₀ α a) (stepShift m₀ S₀ α a) (bridgeCov α a)

/-- The exact reverse step; see `exactStep_exact`. -/
noncomputable def exactStep : Kernel (EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι) := affineGaussian (stepGain S₀ α a) (stepShift m₀ S₀ α a) (exactCov S₀ α a)

/-- The ancestral step puts the denoised state into the bridge. -/
theorem ancestralStep_apply (x : EuclideanSpace ℝ ι) :
    ancestralStep m₀ S₀ α a x = multivariateGaussian (matMap (bridgeNoisy α a) x + matMap (bridgeClean α a) (denoised m₀ S₀ α x)) (bridgeCov α a) := by
  rw [ancestralStep, affineGaussian_apply, stepGain, stepShift, denoised, add_matMap, matMap_add, matMap_matMap, add_assoc]

/-- Two consecutive decays of a path: the start is noisy in every coordinate, and no clock goes back. -/
structure IsStep : Prop where
  pos : ∀ i, 0 < α i
  lt : ∀ i, α i < 1
  le : ∀ i, α i ≤ a i
  le_one : ∀ i, a i ≤ 1

variable {m₀ S₀ α a}

namespace IsStep

variable (h : IsStep α a)
include h

omit [Fintype ι] [DecidableEq ι] in
theorem noise_pos (i : ι) : 0 < 1 - α i ^ 2 := by nlinarith [h.pos i, h.lt i]
omit [Fintype ι] [DecidableEq ι] in
theorem noise_nonneg (i : ι) : 0 ≤ 1 - a i ^ 2 := by nlinarith [h.pos i, h.le i, h.le_one i]
omit [Fintype ι] [DecidableEq ι] in
theorem pos' (i : ι) : 0 < a i := (h.pos i).trans_le (h.le i)
omit [Fintype ι] [DecidableEq ι] in
theorem ratio_mul (i : ι) : ratio α a i * a i = α i := div_mul_cancel₀ _ (h.pos' i).ne'
omit [Fintype ι] [DecidableEq ι] in
theorem ratio_nonneg (i : ι) : 0 ≤ 1 - ratio α a i ^ 2 := by
  have h1 : 0 ≤ ratio α a i := (div_pos (h.pos i) (h.pos' i)).le
  have h2 : ratio α a i ≤ 1 := (div_le_one (h.pos' i)).2 (h.le i)
  nlinarith

theorem bridge_mean : bridgeNoisy α a * diagonal α + bridgeClean α a = diagonal a := by
  rw [bridgeNoisy, bridgeClean, diagonal_mul_diagonal, diagonal_add]
  congr 1; funext i
  have := (h.noise_pos i).ne'
  rw [← h.ratio_mul i] at this ⊢
  rw [div_mul_eq_mul_div, ← add_div, div_eq_iff this]; ring

theorem bridge_gain : bridgeNoisy α a * noiseCov α = noiseCov a * diagonal (ratio α a) := by
  rw [bridgeNoisy, noiseCov, noiseCov, diagonal_mul_diagonal, diagonal_mul_diagonal]
  congr 1; funext i
  rw [div_mul_cancel₀ _ (h.noise_pos i).ne', mul_comm]

theorem bridge_cov : noiseCov a = bridgeCov α a + bridgeNoisy α a * noiseCov α * bridgeNoisy α a := by
  rw [h.bridge_gain, bridgeNoisy, bridgeCov, noiseCov, diagonal_mul_diagonal, diagonal_mul_diagonal, diagonal_add]
  congr 1; funext i
  have := (h.noise_pos i).ne'
  rw [← h.ratio_mul i] at this ⊢
  rw [mul_div_assoc', ← add_div, eq_div_iff this]; ring

theorem ratio_decay : diagonal a * diagonal (ratio α a) = diagonal α := by
  rw [diagonal_mul_diagonal]; congr 1; funext i; rw [mul_comm, h.ratio_mul]

theorem ratio_decay' : diagonal (ratio α a) * diagonal a = diagonal α := by
  rw [diagonal_mul_diagonal]; congr 1; funext i; rw [h.ratio_mul]

theorem noise_step : noiseCov α = diagonal (ratio α a) * noiseCov a * diagonal (ratio α a) + noiseCov (ratio α a) := by
  rw [noiseCov, noiseCov, noiseCov, diagonal_mul_diagonal, diagonal_mul_diagonal, diagonal_add]
  congr 1; funext i
  rw [← h.ratio_mul i]; ring

theorem posDef_noisyCov (hS : S₀.PosSemidef) : (noisyCov S₀ α).PosDef :=
  Matrix.PosDef.posSemidef_add (by simpa using hS.mul_mul_conjTranspose_same (diagonal α)) (Matrix.PosDef.diagonal h.noise_pos)

omit [Fintype ι] in
theorem posSemidef_noise : (noiseCov α).PosSemidef := Matrix.PosSemidef.diagonal fun i => (h.noise_pos i).le
omit [Fintype ι] in
theorem posSemidef_noise' : (noiseCov a).PosSemidef := Matrix.PosSemidef.diagonal h.noise_nonneg
omit [Fintype ι] in
theorem posSemidef_ratio : (noiseCov (ratio α a)).PosSemidef := Matrix.PosSemidef.diagonal h.ratio_nonneg
omit [Fintype ι] in
theorem posSemidef_bridgeCov : (bridgeCov α a).PosSemidef := Matrix.PosSemidef.diagonal fun i =>
  div_nonneg (mul_nonneg (h.noise_nonneg i) (h.ratio_nonneg i)) (h.noise_pos i).le

theorem posSemidef_noisyCov' (hS : S₀.PosSemidef) : (noisyCov S₀ a).PosSemidef :=
  Matrix.PosSemidef.add (by simpa using hS.mul_mul_conjTranspose_same (diagonal a)) h.posSemidef_noise'

theorem denoiseGain_mul (hS : S₀.PosSemidef) : denoiseGain S₀ α * noisyCov S₀ α = S₀ * diagonal α := by
  rw [denoiseGain, Matrix.mul_assoc, Matrix.nonsing_inv_mul _ ((Matrix.isUnit_iff_isUnit_det _).1 (h.posDef_noisyCov hS).isUnit), Matrix.mul_one]

omit h in
theorem noisyCov_transpose (hS : S₀.PosSemidef) : (noisyCov S₀ α)ᵀ = noisyCov S₀ α := by
  simp only [noisyCov, noiseCov, transpose_add, transpose_mul, diagonal_transpose, transpose_of_posSemidef hS, Matrix.mul_assoc]

theorem mul_denoiseGain_transpose (hS : S₀.PosSemidef) : noisyCov S₀ α * (denoiseGain S₀ α)ᵀ = diagonal α * S₀ := by
  have := congrArg transpose (h.denoiseGain_mul hS)
  simpa only [transpose_mul, diagonal_transpose, transpose_of_posSemidef hS, noisyCov_transpose hS] using this

/-- The gain of a reverse step is the regression of the earlier state on the later one. -/
theorem stepGain_mul (hS : S₀.PosSemidef) : stepGain S₀ α a * noisyCov S₀ α = noisyCov S₀ a * diagonal (ratio α a) := by
  rw [stepGain, Matrix.add_mul, Matrix.mul_assoc _ (denoiseGain S₀ α), h.denoiseGain_mul hS, noisyCov, noisyCov, Matrix.add_mul, Matrix.mul_assoc _ (diagonal a), h.ratio_decay,
    Matrix.mul_add, h.bridge_gain, ← h.bridge_mean]
  noncomm_ring

/-- The exact covariance of a step is the Schur complement. -/
theorem exactCov_eq (hS : S₀.PosSemidef) : exactCov S₀ α a = noisyCov S₀ a - stepGain S₀ α a * noisyCov S₀ α * (stepGain S₀ α a)ᵀ := by
  have e1 := h.denoiseGain_mul hS
  have e2 := h.mul_denoiseGain_transpose hS
  have tP : (bridgeNoisy α a)ᵀ = bridgeNoisy α a := diagonal_transpose _
  have tQ : (bridgeClean α a)ᵀ = bridgeClean α a := diagonal_transpose _
  have e3 : stepGain S₀ α a * noisyCov S₀ α * (stepGain S₀ α a)ᵀ = bridgeNoisy α a * noisyCov S₀ α * bridgeNoisy α a +
      bridgeNoisy α a * (diagonal α * S₀) * bridgeClean α a + bridgeClean α a * (S₀ * diagonal α) * bridgeNoisy α a +
      bridgeClean α a * (denoiseGain S₀ α * noisyCov S₀ α * (denoiseGain S₀ α)ᵀ) * bridgeClean α a := by
    rw [stepGain, transpose_add, transpose_mul, tP, tQ, ring_schur e1 e2]
  have c1 : diagonal α * bridgeNoisy α a = bridgeNoisy α a * diagonal α := by
    simp only [bridgeNoisy, diagonal_mul_diagonal, mul_comm]
  have e4 : diagonal a * S₀ * diagonal a = (bridgeNoisy α a * diagonal α + bridgeClean α a) * S₀ * (diagonal α * bridgeNoisy α a + bridgeClean α a) := by
    rw [c1, h.bridge_mean]
  have e5 : noisyCov S₀ a = diagonal a * S₀ * diagonal a + noiseCov a := rfl
  have e6 : bridgeNoisy α a * noisyCov S₀ α * bridgeNoisy α a = bridgeNoisy α a * (diagonal α * S₀ * diagonal α) * bridgeNoisy α a +
      bridgeNoisy α a * noiseCov α * bridgeNoisy α a := by rw [noisyCov, Matrix.mul_add, Matrix.add_mul]
  rw [e3, exactCov, denoiseCov, e5, e4, h.bridge_cov, e6]
  noncomm_ring

/-- The remaining covariance of the clean state is positive semidefinite. -/
theorem posSemidef_denoiseCov (hS : S₀.PosSemidef) : (denoiseCov S₀ α).PosSemidef := by
  have e : denoiseCov S₀ α = (1 - denoiseGain S₀ α * diagonal α) * S₀ * (1 - denoiseGain S₀ α * diagonal α)ᵀ +
      denoiseGain S₀ α * noiseCov α * (denoiseGain S₀ α)ᵀ := by
    have e1 := h.denoiseGain_mul hS
    have e2 := h.mul_denoiseGain_transpose hS
    have e3 : denoiseGain S₀ α * (noisyCov S₀ α * (denoiseGain S₀ α)ᵀ) = S₀ * diagonal α * (denoiseGain S₀ α)ᵀ := by rw [← Matrix.mul_assoc, e1]
    have e4 : noiseCov α = noisyCov S₀ α - diagonal α * S₀ * diagonal α := by rw [noisyCov]; abel
    have e5 : denoiseGain S₀ α * (diagonal α * S₀) = S₀ * diagonal α * (denoiseGain S₀ α)ᵀ := by rw [← e3, e2]
    rw [denoiseCov, e4, transpose_sub, transpose_one, transpose_mul, diagonal_transpose]
    rw [ring_joseph, e5, Matrix.mul_assoc (denoiseGain S₀ α) (noisyCov S₀ α), e3]
    abel
  rw [e]
  have p1 := hS.mul_mul_conjTranspose_same (1 - denoiseGain S₀ α * diagonal α)
  have p2 := h.posSemidef_noise.mul_mul_conjTranspose_same (denoiseGain S₀ α)
  rw [conjTranspose_eq_transpose_of_trivial] at p1 p2
  exact p1.add p2

theorem posSemidef_exactCov (hS : S₀.PosSemidef) : (exactCov S₀ α a).PosSemidef := by
  have tQ : (bridgeClean α a)ᵀ = bridgeClean α a := diagonal_transpose _
  exact Matrix.PosSemidef.add h.posSemidef_bridgeCov (by simpa [tQ] using (h.posSemidef_denoiseCov hS).mul_mul_conjTranspose_same (bridgeClean α a))

include h in
theorem noisyCov_step : noisyCov S₀ α = diagonal (ratio α a) * noisyCov S₀ a * (diagonal (ratio α a))ᵀ + noiseCov (ratio α a) := by
  have e : diagonal α * S₀ * diagonal α = diagonal (ratio α a) * (diagonal a * S₀ * diagonal a) * diagonal (ratio α a) := by
    rw [Matrix.mul_assoc (diagonal (ratio α a)), Matrix.mul_assoc (diagonal a * S₀), h.ratio_decay, ← Matrix.mul_assoc, ← Matrix.mul_assoc, h.ratio_decay']
  rw [diagonal_transpose, noisyCov, noisyCov, e, h.noise_step, Matrix.mul_add, Matrix.add_mul, add_assoc]

theorem stepShift_eq : stepShift m₀ S₀ α a = matMap (diagonal a) m₀ - matMap (stepGain S₀ α a * diagonal α) m₀ := by
  rw [stepShift, ← h.bridge_mean, stepGain, matMap_sub, matMap_matMap, Matrix.add_mul, add_matMap, add_matMap, Matrix.mul_assoc]
  abel

/-- **The denoiser is exact**: `denoised` and `denoiseCov` are the posterior mean and covariance of the clean state. -/
theorem denoise_exact (hS : S₀.PosSemidef) :
    multivariateGaussian m₀ S₀ ⊗ₘ diffuse α = (noisyLaw m₀ S₀ α ⊗ₘ
      affineGaussian (denoiseGain S₀ α) (m₀ - matMap (denoiseGain S₀ α * diagonal α) m₀) (denoiseCov S₀ α)).map Prod.swap := by
  have := gaussian_bayes (m := m₀) (h := m₀ - matMap (denoiseGain S₀ α * diagonal α) m₀) (c := 0) (F := diagonal α) (G := denoiseGain S₀ α)
    (S' := noisyCov S₀ α) (V := denoiseCov S₀ α) hS h.posSemidef_noise (h.posSemidef_denoiseCov hS) (by rw [diagonal_transpose, noisyCov])
    (by rw [diagonal_transpose, h.denoiseGain_mul hS]) (by rw [add_zero, matMap_matMap]; abel) rfl
  rw [add_zero] at this
  exact this

/-- **The bridge is exact**: given the clean state `x₀` and the state `x` at the decays `α`, the state at the decays `a` is `N(P x + Q x₀, D)`. -/
theorem bridge_exact (x₀ : EuclideanSpace ℝ ι) :
    diffuse a x₀ ⊗ₘ diffuse (ratio α a) =
      (diffuse α x₀ ⊗ₘ affineGaussian (bridgeNoisy α a) (matMap (bridgeClean α a) x₀) (bridgeCov α a)).map Prod.swap := by
  have tP : (bridgeNoisy α a)ᵀ = bridgeNoisy α a := diagonal_transpose _
  have := gaussian_bayes (m := matMap (diagonal a) x₀) (h := matMap (bridgeClean α a) x₀) (c := 0) (F := diagonal (ratio α a)) (G := bridgeNoisy α a)
    (S' := noiseCov α) (V := bridgeCov α a) h.posSemidef_noise' h.posSemidef_ratio h.posSemidef_bridgeCov (by rw [diagonal_transpose, ← h.noise_step])
    (by rw [diagonal_transpose, h.bridge_gain]) (by simp only [add_zero, matMap_matMap, h.ratio_decay']; rw [← add_matMap, h.bridge_mean])
    (by rw [tP]; exact eq_sub_of_add_eq h.bridge_cov.symm)
  rw [add_zero, matMap_matMap, h.ratio_decay'] at this
  simpa only [diffuse, affineGaussian_apply, add_zero] using this

/-- **The exact reverse step inverts the diffusion** from the decays `a` to `α`. -/
theorem exactStep_exact (hS : S₀.PosSemidef) :
    noisyLaw m₀ S₀ a ⊗ₘ diffuse (ratio α a) = (noisyLaw m₀ S₀ α ⊗ₘ exactStep m₀ S₀ α a).map Prod.swap := by
  have := gaussian_bayes (m := matMap (diagonal a) m₀) (h := stepShift m₀ S₀ α a) (c := 0) (F := diagonal (ratio α a)) (G := stepGain S₀ α a)
    (S' := noisyCov S₀ α) (V := exactCov S₀ α a) (h.posSemidef_noisyCov' hS) h.posSemidef_ratio (h.posSemidef_exactCov hS) h.noisyCov_step
    (by rw [diagonal_transpose, h.stepGain_mul hS]) (by rw [h.stepShift_eq]; simp only [add_zero, matMap_matMap, h.ratio_decay']; abel)
    (h.exactCov_eq hS)
  rw [add_zero, matMap_matMap, h.ratio_decay'] at this
  exact this

end IsStep

/-! ### Paths -/

variable {b : ι → ℝ}

omit [Fintype ι] [DecidableEq ι] in
theorem IsStep.trans (h : IsStep α a) (h' : IsStep a b) : IsStep α b := ⟨h.pos, h.lt, fun i => (h.le i).trans (h'.le i), h'.le_one⟩

theorem stepGain_trans (h : IsStep α a) (h' : IsStep a b) (hS : S₀.PosSemidef) : stepGain S₀ a b * stepGain S₀ α a = stepGain S₀ α b := by
  have hu : IsUnit (noisyCov S₀ α).det := (Matrix.isUnit_iff_isUnit_det _).1 (h.posDef_noisyCov hS).isUnit
  have e : diagonal (ratio a b) * diagonal (ratio α a) = diagonal (ratio α b) := by
    rw [diagonal_mul_diagonal]; congr 1; funext i
    simp only [ratio]; field_simp [(h.pos' i).ne', (h'.pos' i).ne']
  have e2 : stepGain S₀ a b * stepGain S₀ α a * noisyCov S₀ α = stepGain S₀ α b * noisyCov S₀ α := by
    rw [Matrix.mul_assoc, h.stepGain_mul hS, ← Matrix.mul_assoc, h'.stepGain_mul hS, (h.trans h').stepGain_mul hS, Matrix.mul_assoc, e]
  have := congrArg (· * (noisyCov S₀ α)⁻¹) e2
  simpa only [Matrix.mul_nonsing_inv_cancel_right _ _ hu] using this

theorem stepShift_trans (h : IsStep α a) (h' : IsStep a b) (hS : S₀.PosSemidef) :
    matMap (stepGain S₀ a b) (stepShift m₀ S₀ α a) + stepShift m₀ S₀ a b = stepShift m₀ S₀ α b := by
  rw [h.stepShift_eq, h'.stepShift_eq, (h.trans h').stepShift_eq, matMap_sub, matMap_matMap, matMap_matMap, ← Matrix.mul_assoc, stepGain_trans h h' hS]
  abel

theorem exactCov_trans (h : IsStep α a) (h' : IsStep a b) (hS : S₀.PosSemidef) :
    stepGain S₀ a b * exactCov S₀ α a * (stepGain S₀ a b)ᵀ + exactCov S₀ a b = exactCov S₀ α b := by
  rw [h.exactCov_eq hS, h'.exactCov_eq hS, (h.trans h').exactCov_eq hS, ← stepGain_trans h h' hS, transpose_mul]
  noncomm_ring

/-- **Exact reverse steps do not see the path**: two of them are the exact step from the first to the last decays. -/
theorem exactStep_comp (h : IsStep α a) (h' : IsStep a b) (hS : S₀.PosSemidef) :
    exactStep m₀ S₀ a b ∘ₖ exactStep m₀ S₀ α a = exactStep m₀ S₀ α b := by
  rw [exactStep, exactStep, affineGaussian_comp _ _ (h.posSemidef_exactCov hS) _ _ (h'.posSemidef_exactCov hS), stepGain_trans h h' hS,
    stepShift_trans h h' hS, exactCov_trans h h' hS, exactStep]

/-- The composed ancestral steps along the decays `c 0, …, c (n + 1)`. -/
noncomputable def ancestralChain (m₀ : EuclideanSpace ℝ ι) (S₀ : Matrix ι ι ℝ) (c : ℕ → ι → ℝ) : ℕ → Kernel (EuclideanSpace ℝ ι) (EuclideanSpace ℝ ι)
  | 0 => ancestralStep m₀ S₀ (c 0) (c 1)
  | n + 1 => ancestralStep m₀ S₀ (c (n + 1)) (c (n + 2)) ∘ₖ ancestralChain m₀ S₀ c n

omit [Fintype ι] [DecidableEq ι] in
theorem isStep_path {c : ℕ → ι → ℝ} : ∀ {n : ℕ}, (∀ k ≤ n, IsStep (c k) (c (k + 1))) → IsStep (c 0) (c (n + 1))
  | 0, h => h 0 le_rfl
  | n + 1, h => (isStep_path fun k hk => h k (hk.trans n.le_succ)).trans (h (n + 1) le_rfl)

/-- **Ancestral steps with an exact denoiser.** Along every path of the clocks the composed steps are an affine Gaussian kernel whose mean, for every
start, is that of the exact reverse kernel from the first to the last decays. Its covariance is at most the exact one. -/
theorem ancestral_chain {c : ℕ → ι → ℝ} (hS : S₀.PosSemidef) : ∀ {n : ℕ}, (∀ k ≤ n, IsStep (c k) (c (k + 1))) →
    ∃ V : Matrix ι ι ℝ, V.PosSemidef ∧ (exactCov S₀ (c 0) (c (n + 1)) - V).PosSemidef ∧
      ancestralChain m₀ S₀ c n = affineGaussian (stepGain S₀ (c 0) (c (n + 1))) (stepShift m₀ S₀ (c 0) (c (n + 1))) V
  | 0, h => by
    have h0 := h 0 le_rfl
    refine ⟨bridgeCov (c 0) (c 1), h0.posSemidef_bridgeCov, ?_, rfl⟩
    have tQ : (bridgeClean (c 0) (c 1))ᵀ = bridgeClean (c 0) (c 1) := diagonal_transpose _
    rw [zero_add, exactCov, add_sub_cancel_left]
    simpa [tQ] using (h0.posSemidef_denoiseCov hS).mul_mul_conjTranspose_same (bridgeClean (c 0) (c 1))
  | n + 1, h => by
    obtain ⟨V, hV, hle, he⟩ := ancestral_chain (c := c) hS (n := n) fun k hk => h k (hk.trans n.le_succ)
    have h1 := isStep_path (c := c) (n := n) fun k hk => h k (hk.trans n.le_succ)
    have h2 := h (n + 1) le_rfl
    set G := stepGain S₀ (c (n + 1)) (c (n + 2)) with hG
    refine ⟨G * V * Gᵀ + bridgeCov (c (n + 1)) (c (n + 2)),
      Matrix.PosSemidef.add (by simpa using hV.mul_mul_conjTranspose_same G) h2.posSemidef_bridgeCov, ?_, ?_⟩
    · have tQ : (bridgeClean (c (n + 1)) (c (n + 2)))ᵀ = bridgeClean (c (n + 1)) (c (n + 2)) := diagonal_transpose _
      have e : exactCov S₀ (c 0) (c (n + 1 + 1)) - (G * V * Gᵀ + bridgeCov (c (n + 1)) (c (n + 2))) =
          G * (exactCov S₀ (c 0) (c (n + 1)) - V) * Gᵀ +
            bridgeClean (c (n + 1)) (c (n + 2)) * denoiseCov S₀ (c (n + 1)) * bridgeClean (c (n + 1)) (c (n + 2)) := by
        have e0 : exactCov S₀ (c (n + 1)) (c (n + 2)) = bridgeCov (c (n + 1)) (c (n + 2)) +
          bridgeClean (c (n + 1)) (c (n + 2)) * denoiseCov S₀ (c (n + 1)) * bridgeClean (c (n + 1)) (c (n + 2)) := rfl
        rw [← exactCov_trans h1 h2 hS, ← hG, e0]
        noncomm_ring
      rw [e]
      exact Matrix.PosSemidef.add (by simpa using hle.mul_mul_conjTranspose_same G)
        (by simpa [tQ] using (h2.posSemidef_denoiseCov hS).mul_mul_conjTranspose_same (bridgeClean (c (n + 1)) (c (n + 2))))
    · rw [ancestralChain, he, ancestralStep, affineGaussian_comp _ _ hV _ _ h2.posSemidef_bridgeCov, stepGain_trans h1 h2 hS, stepShift_trans h1 h2 hS]

end Steps

end Lenticulum
