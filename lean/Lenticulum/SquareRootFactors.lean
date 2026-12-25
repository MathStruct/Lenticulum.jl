import Lenticulum.GaussianStationary
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.LinearAlgebra.Matrix.Block

/-!
# Square-root factors and Gaussian branches

`vault/Design/Square-Root Factors and Gaussian Branches.md` §1–§4. A branch has the energy `c + ‖R x - d‖² / 2` with rows `R` and offsets `d`. A thin
QR factorisation is `R = U T` with an isometry `U` and an invertible `T`; the theorems on it do not need `T` to be triangular.

* `ker_overlay`: a stack of rows fixes a direction as soon as one of its members does.
* `qr_energy`, `qr_solve_unique`: the minimiser is `qrSolve U T d = T⁻¹ Uᵀ d`, and what is left is the residual.
* `integral_branch`: the evidence of a branch. `lintegral_branch_eq_top`: it is infinite if `R` has a kernel, by
  `lintegral_eq_top_of_shift`. `log_abs_det_triangular`: `log |det T|` for a
  triangular `T`. `integral_branch_div`: the probabilities of branches with the same rows. `evidence_example`: the branch with the smallest energy need not have the largest evidence.
* `map_sample`, `covariance_sample`: `T⁻¹ (Uᵀ d + ξ)` with a standard Gaussian `ξ` is an exact sample, and its covariance is `(Rᵀ R)⁻¹`.
* `lowRank_inv`, `lowRank_det`: the precision `D + B Bᵀ`.
* `hasDerivAt_loss_lsq`: the gradient of a loss of the answer in the rows and the offsets.
-/

open MeasureTheory ProbabilityTheory Module Matrix Filter Topology
open scoped InnerProductSpace

namespace Lenticulum.SquareRoot

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [NormedAddCommGroup F] [InnerProductSpace ℝ F]
  [FiniteDimensional ℝ F]

/-! ### Rows -/

omit [FiniteDimensional ℝ E] [FiniteDimensional ℝ F] in
/-- The rows of the members, stacked: the directions that no row sees are those that no member sees. -/
theorem ker_overlay {I : Type*} [Fintype I] {G : I → Type*} [∀ i, NormedAddCommGroup (G i)] [∀ i, InnerProductSpace ℝ (G i)] (R : ∀ i, E →L[ℝ] G i) (x : E) :
    ∑ i, ‖R i x‖ ^ 2 = 0 ↔ ∀ i, R i x = 0 := by
  rw [Finset.sum_eq_zero_iff_of_nonneg fun _ _ => by positivity]
  simp

variable (R : E →L[ℝ] F) (U : E →ₗᵢ[ℝ] F) (T : E ≃L[ℝ] E)

/-- `Uᵀ`. -/
noncomputable def coords (d : F) : E := ContinuousLinearMap.adjoint U.toContinuousLinearMap d

/-- The part of `d` that the rows cannot reach. -/
noncomputable def residual (d : F) : F := d - U (coords U d)

/-- The answer of the triangular solve. -/
noncomputable def qrSolve (d : F) : E := T.symm (coords U d)

theorem inner_coords (d : F) (x : E) : ⟪U x, d⟫_ℝ = ⟪x, coords U d⟫_ℝ := (ContinuousLinearMap.adjoint_inner_right U.toContinuousLinearMap x d).symm

variable {R U T}

/-- **The energy splits** into a full-rank square and the residual. -/
theorem qr_energy (h : ∀ x, R x = U (T x)) (d : F) (x : E) : ‖R x - d‖ ^ 2 = ‖T x - coords U d‖ ^ 2 + ‖residual U d‖ ^ 2 := by
  have h1 : R x - d = U (T x - coords U d) - residual U d := by rw [h, residual, map_sub]; abel
  have h2 : ⟪U (T x - coords U d), residual U d⟫_ℝ = 0 := by
    rw [residual, inner_sub_right, inner_coords, U.inner_map_map, sub_self]
  rw [h1, norm_sub_sq_real, h2, U.norm_map]
  ring

/-- **The solve gives the only minimiser.** -/
theorem qr_solve_unique (h : ∀ x, R x = U (T x)) (d : F) (x : E) : ‖R (qrSolve U T d) - d‖ ≤ ‖R x - d‖ ∧ (‖R x - d‖ ≤ ‖R (qrSolve U T d) - d‖ → x = qrSolve U T d) := by
  have h1 : ‖R (qrSolve U T d) - d‖ ^ 2 = ‖residual U d‖ ^ 2 := by rw [qr_energy h, qrSolve, T.apply_symm_apply, sub_self]; simp
  have h2 := qr_energy h d x
  constructor
  · refine abs_le_of_sq_le_sq' ?_ (norm_nonneg _) |>.2
    rw [h1, h2]
    exact le_add_of_nonneg_left (by positivity)
  · intro h3
    have h4 : ‖R x - d‖ ^ 2 ≤ ‖R (qrSolve U T d) - d‖ ^ 2 := by gcongr
    have h5 : ‖T x - coords U d‖ = 0 := by
      have := sq_nonneg ‖T x - coords U d‖
      exact pow_eq_zero_iff two_ne_zero |>.1 (by linarith)
    rw [qrSolve, ← sub_eq_zero.1 (norm_eq_zero.1 h5), T.symm_apply_apply]

/-! ### The evidence of a branch -/

variable [MeasurableSpace E] [BorelSpace E]

/-- The energy of a branch. -/
noncomputable def branchEnergy (R : E →L[ℝ] F) (c : ℝ) (d : F) (x : E) : ℝ := c + ‖R x - d‖ ^ 2 / 2

theorem integral_comp_equiv (T : E ≃L[ℝ] E) (φ : E → ℝ) : ∫ x, φ (T x) = |LinearMap.det (T : E →ₗ[ℝ] E)|⁻¹ * ∫ y, φ y := by
  have hdet : LinearMap.det (T : E →ₗ[ℝ] E) ≠ 0 := (LinearEquiv.isUnit_det' T.toLinearEquiv).ne_zero
  have h1 := Measure.map_linearMap_addHaar_eq_smul_addHaar (volume : Measure E) hdet
  have h2 := integral_map_equiv (μ := (volume : Measure E)) T.toHomeomorph.toMeasurableEquiv φ
  have h3 : Measure.map T.toHomeomorph.toMeasurableEquiv (volume : Measure E) = Measure.map (T : E →ₗ[ℝ] E) volume := rfl
  rw [h3, h1, integral_smul_measure, ENNReal.toReal_ofReal (abs_nonneg _), abs_inv, smul_eq_mul] at h2
  exact h2.symm

/-- **The evidence of a branch.** -/
theorem integral_branch (h : ∀ x, R x = U (T x)) (c : ℝ) (d : F) :
    ∫ x, Real.exp (-branchEnergy R c d x) =
      Real.exp (-c - ‖residual U d‖ ^ 2 / 2) * (2 * Real.pi) ^ (finrank ℝ E / 2 : ℝ) / |LinearMap.det (T : E →ₗ[ℝ] E)| := by
  have h1 : ∀ x, Real.exp (-branchEnergy R c d x) = Real.exp (-c - ‖residual U d‖ ^ 2 / 2) * Real.exp (-(1 / 2) * ‖T x - coords U d‖ ^ 2) := fun x => by
    rw [← Real.exp_add, branchEnergy, qr_energy h]
    congr 1
    ring
  simp only [h1]
  rw [integral_const_mul, integral_comp_equiv T fun y => Real.exp (-(1 / 2) * ‖y - coords U d‖ ^ 2), integral_sub_right_eq_self fun y : E => Real.exp (-(1 / 2) * ‖y‖ ^ 2),
    GaussianFourier.integral_rexp_neg_mul_sq_norm one_half_pos, show Real.pi / (1 / 2) = 2 * Real.pi by ring]
  ring

/-- **One factorisation serves all branches with the same rows**: the determinant cancels, and only the costs and the residuals count. -/
theorem integral_branch_div {κ : Type*} [Fintype κ] (h : ∀ x, R x = U (T x)) (c : κ → ℝ) (d : κ → F) (k : κ) :
    (∫ x, Real.exp (-branchEnergy R (c k) (d k) x)) / ∑ j, ∫ x, Real.exp (-branchEnergy R (c j) (d j) x) =
      Real.exp (-c k - ‖residual U (d k)‖ ^ 2 / 2) / ∑ j, Real.exp (-c j - ‖residual U (d j)‖ ^ 2 / 2) := by
  have hdet : |LinearMap.det (T : E →ₗ[ℝ] E)| ≠ 0 := abs_ne_zero.2 (LinearEquiv.isUnit_det' T.toLinearEquiv).ne_zero
  have hpi : (2 * Real.pi) ^ (finrank ℝ E / 2 : ℝ) ≠ 0 := (Real.rpow_pos_of_pos (by positivity) _).ne'
  simp only [integral_branch h]
  rw [← Finset.sum_div, ← Finset.sum_mul, div_div_div_cancel_right₀ hdet, mul_div_mul_right _ _ hpi]

/-- For a triangular matrix with a diagonal without zeros. -/
theorem log_abs_det_triangular {n : ℕ} {M : Matrix (Fin n) (Fin n) ℝ} (hM : M.BlockTriangular id) (h0 : ∀ j, M j j ≠ 0) :
    Real.log |M.det| = ∑ j, Real.log |M j j| := by
  rw [Matrix.det_of_isUpperTriangular hM, Finset.abs_prod, Real.log_prod fun j _ => abs_ne_zero.2 (h0 j)]

/-- A positive function that does not fall along some direction has an infinite integral. -/
theorem lintegral_eq_top_of_shift {e : E → ENNReal} (hem : Measurable e) (hpos : ∀ x, e x ≠ 0) {v : E} (hv : v ≠ 0)
    (h : ∀ r : ℝ, 0 ≤ r → ∀ x, e x ≤ e (x + r • v)) : ∫⁻ x, e x = ⊤ := by
  let w : E := (2 / ‖v‖) • v
  have hw : ‖w‖ = 2 := by rw [norm_smul, Real.norm_of_nonneg (by positivity), div_mul_cancel₀ _ (norm_ne_zero_iff.2 hv)]
  have hinv : ∀ (n : ℕ) (x : E), e x ≤ e (x + (n : ℝ) • w) := fun n x => by
    rw [smul_smul]; exact h _ (by positivity) x
  let B : ℕ → Set E := fun n => Metric.ball ((n : ℝ) • w) 1
  have hdisj : Pairwise (Function.onFun Disjoint B) := fun m n hmn => by
    refine Metric.ball_disjoint_ball ?_
    rw [dist_eq_norm, ← sub_smul, norm_smul, hw, Real.norm_eq_abs]
    have h1 : (1 : ℝ) ≤ |(m : ℝ) - n| := by
      have h2 : (1 : ℤ) ≤ |(m : ℤ) - n| := Int.one_le_abs (sub_ne_zero.2 (by exact_mod_cast hmn))
      exact_mod_cast h2
    linarith
  have hB : ∀ n, ∫⁻ x in B 0, e x ≤ ∫⁻ x in B n, e x := fun n => by
    have h1 : MeasurePreserving (fun x : E => x + (n : ℝ) • w) volume volume := measurePreserving_add_right _ _
    have h2 := h1.setLIntegral_comp_preimage (s := B n) Metric.isOpen_ball.measurableSet hem
    rw [← h2]
    have h3 : (fun x : E => x + (n : ℝ) • w) ⁻¹' B n = B 0 := by ext x; simp [B, dist_eq_norm]
    rw [h3]
    exact lintegral_mono fun x => hinv n x
  have hpos' : ∫⁻ x in B 0, e x ≠ 0 := by
    rw [Ne, lintegral_eq_zero_iff hem]
    intro h1
    have h2 : (volume : Measure E).restrict (B 0) Set.univ = 0 := by
      have h3 : ∀ᵐ x ∂(volume : Measure E).restrict (B 0), False := h1.mono fun x hx => hpos x hx
      simpa [ae_iff] using h3
    rw [Measure.restrict_apply_univ] at h2
    exact (Metric.measure_ball_pos _ _ one_pos).ne' h2
  refine top_unique ?_
  calc (⊤ : ENNReal) = ∑' _ : ℕ, ∫⁻ x in B 0, e x := (ENNReal.tsum_const_eq_top_of_ne_zero hpos').symm
    _ ≤ ∑' n, ∫⁻ x in B n, e x := ENNReal.tsum_le_tsum hB
    _ = ∫⁻ x in ⋃ n, B n, e x := (lintegral_iUnion (fun n => Metric.isOpen_ball.measurableSet) hdisj _).symm
    _ ≤ ∫⁻ x, e x := setLIntegral_le_lintegral _ _

omit [FiniteDimensional ℝ F] in
/-- **The evidence is infinite if the rows do not see some direction.** -/
theorem lintegral_branch_eq_top {v : E} (hv : v ≠ 0) (hR : R v = 0) (c : ℝ) (d : F) : ∫⁻ x, ENNReal.ofReal (Real.exp (-branchEnergy R c d x)) = ⊤ := by
  have hcont : Continuous fun x => Real.exp (-branchEnergy R c d x) := by unfold branchEnergy; fun_prop
  refine lintegral_eq_top_of_shift (ENNReal.continuous_ofReal.comp hcont).measurable (fun x => (ENNReal.ofReal_pos.2 (Real.exp_pos _)).ne') hv fun r _ x => ?_
  simp only [branchEnergy, map_add, map_smul, hR, smul_zero, add_zero, le_refl]

/-- The energies `x² / 2` and `1 + x² / 32`: the first has the smaller minimum, the second `4 / e` times the evidence. -/
theorem evidence_example : (∫ x : ℝ, Real.exp (-(1 + x ^ 2 / 32))) = 4 / Real.exp 1 * ∫ x : ℝ, Real.exp (-(x ^ 2 / 2)) := by
  have h1 := integral_gaussian (1 / 2)
  have h2 := integral_gaussian (1 / 32)
  have e1 : ∀ x : ℝ, Real.exp (-(x ^ 2 / 2)) = Real.exp (-(1 / 2) * x ^ 2) := fun x => by congr 1; ring
  have e2 : ∀ x : ℝ, Real.exp (-(1 + x ^ 2 / 32)) = (Real.exp 1)⁻¹ * Real.exp (-(1 / 32) * x ^ 2) := fun x => by
    rw [← Real.exp_neg, ← Real.exp_add]; congr 1; ring
  simp only [e1, e2]
  rw [integral_const_mul, h1, h2, show Real.pi / (1 / 32) = 4 ^ 2 * (Real.pi / (1 / 2)) by ring, Real.sqrt_mul (by positivity), Real.sqrt_sq (by norm_num)]
  ring

/-! ### Sampling -/

/-- **An exact sample**: the law of `T⁻¹ (Uᵀ d + ξ)` has the normalised density of the branch. -/
theorem map_sample (h : ∀ x, R x = U (T x)) (c : ℝ) (d : F) :
    (stdGaussian E).map (fun ξ => T.symm (coords U d + ξ)) =
      volume.withDensity fun x => ENNReal.ofReal (Real.exp (-branchEnergy R c d x) / ∫ x, Real.exp (-branchEnergy R c d x)) := by
  have hdet : LinearMap.det (T : E →ₗ[ℝ] E) ≠ 0 := (LinearEquiv.isUnit_det' T.toLinearEquiv).ne_zero
  have hcont : Continuous fun x => Real.exp (-branchEnergy R c d x) := by unfold branchEnergy; fun_prop
  let Φ : E ≃ᵐ E := ((Homeomorph.addLeft (coords U d)).trans T.symm.toHomeomorph).toMeasurableEquiv
  refine Measure.ext fun s hs => ?_
  have hΦ : Measurable fun ξ => T.symm (coords U d + ξ) := by fun_prop
  rw [Measure.map_apply hΦ hs, stdGaussian_eq_withDensity, withDensity_apply _ (hΦ hs), withDensity_apply _ hs]
  have h1 : MeasurePreserving (fun x : E => -coords U d + x) volume volume := measurePreserving_add_left _ _
  rw [← h1.setLIntegral_comp_preimage (hΦ hs) (by fun_prop)]
  have h2 : (fun x : E => -coords U d + x) ⁻¹' ((fun ξ => T.symm (coords U d + ξ)) ⁻¹' s) = T.symm ⁻¹' s := by ext x; simp
  rw [h2]
  have h3 := Measure.map_linearMap_addHaar_eq_smul_addHaar (volume : Measure E) hdet
  have h4 : (volume : Measure E) = ENNReal.ofReal |LinearMap.det (T : E →ₗ[ℝ] E)| • Measure.map (T : E →ₗ[ℝ] E) volume := by
    rw [h3, smul_smul, ← ENNReal.ofReal_mul (abs_nonneg _), abs_inv, mul_inv_cancel₀ (abs_ne_zero.2 hdet), ENNReal.ofReal_one, one_smul]
  have hTm : Measurable (T : E →ₗ[ℝ] E) := T.continuous.measurable
  conv_lhs => rw [h4]
  rw [Measure.restrict_smul, lintegral_smul_measure, setLIntegral_map (T.symm.continuous.measurable hs) (by fun_prop) hTm]
  have h5 : (T : E →ₗ[ℝ] E) ⁻¹' (T.symm ⁻¹' s) = s := by ext x; simp
  rw [h5, smul_eq_mul, ← lintegral_const_mul _ (by fun_prop)]
  refine lintegral_congr fun x => ?_
  rw [← ENNReal.ofReal_mul (abs_nonneg _)]
  congr 1
  have h6 : (2 * Real.pi) ^ (finrank ℝ E / 2 : ℝ) = √(2 * Real.pi) ^ finrank ℝ E := by
    rw [Real.sqrt_eq_rpow, ← Real.rpow_natCast, ← Real.rpow_mul (by positivity)]
    congr 1
    ring
  have h7 : Real.exp (-(c + (‖T x - coords U d‖ ^ 2 + ‖residual U d‖ ^ 2) / 2)) =
      Real.exp (-c - ‖residual U d‖ ^ 2 / 2) * Real.exp (-‖T x - coords U d‖ ^ 2 / (2 * 1 ^ 2)) := by
    rw [← Real.exp_add]; congr 1; ring
  have h8 : -coords U d + (T : E →ₗ[ℝ] E) x = T x - coords U d := by rw [neg_add_eq_sub]; rfl
  have h9 : 0 < √(2 * Real.pi) := by positivity
  have h10 := abs_pos.2 hdet
  rw [integral_branch h, gaussianDensity, branchEnergy, qr_energy h, h6, h7, h8, mul_one]
  field_simp

/-- The covariance of the sample is the inverse of the precision `Rᵀ R`. -/
theorem covariance_sample (h : ∀ x, R x = U (T x)) (d : F) (v w : E) :
    covarianceBilin ((stdGaussian E).map fun ξ => T.symm (coords U d + ξ)) (ContinuousLinearMap.adjoint R (R v)) w = ⟪v, w⟫_ℝ := by
  have h1 : (stdGaussian E).map (fun ξ => T.symm (coords U d + ξ)) = ((stdGaussian E).map (T.symm : E →L[ℝ] E)).map fun x => T.symm (coords U d) + x := by
    rw [Measure.map_map (by fun_prop) (by fun_prop)]
    congr 1
    ext ξ
    simp
  have : IsProbabilityMeasure ((stdGaussian E).map (T.symm : E →L[ℝ] E)) :=
    ⟨by rw [Measure.map_apply (by fun_prop) MeasurableSet.univ, Set.preimage_univ, measure_univ]⟩
  have h2 : ContinuousLinearMap.adjoint (T.symm : E →L[ℝ] E) (ContinuousLinearMap.adjoint R (R v)) = T v := by
    refine ext_inner_right ℝ fun z => ?_
    rw [ContinuousLinearMap.adjoint_inner_left, ContinuousLinearMap.adjoint_inner_left, h, h, U.inner_map_map]
    simp
  rw [h1, covarianceBilin_map_const_add, covarianceBilin_map IsGaussian.memLp_two_id, covarianceBilin_stdGaussian, innerSL_apply_apply, h2,
    ContinuousLinearMap.adjoint_inner_right]
  simp

/-! ### Diagonal plus low rank -/

section LowRank

variable {n r : Type*} [Fintype n] [DecidableEq n] [Fintype r] [DecidableEq r]

/-- The small matrix `S = I + Bᵀ D⁻¹ B`. -/
noncomputable def smallMatrix (D : Matrix n n ℝ) (B : Matrix n r ℝ) : Matrix r r ℝ := 1 + Bᵀ * D⁻¹ * B

omit [Fintype r] in
theorem smallMatrix_posDef {D : Matrix n n ℝ} (hD : D.PosDef) (B : Matrix n r ℝ) : (smallMatrix D B).PosDef := by
  have h1 := hD.inv.posSemidef.conjTranspose_mul_mul_same B
  rw [conjTranspose_eq_transpose_of_trivial] at h1
  exact Matrix.PosDef.one.add_posSemidef h1

/-- **Solves** with `D + B Bᵀ` need `D⁻¹` and the small matrix only. -/
theorem lowRank_inv {D : Matrix n n ℝ} (hD : D.PosDef) (B : Matrix n r ℝ) :
    (D + B * Bᵀ)⁻¹ = D⁻¹ - (D⁻¹ * B) * (smallMatrix D B)⁻¹ * (D⁻¹ * B)ᵀ := by
  have h1 := Matrix.add_mul_mul_inv_eq_sub (A := D) (U := B) (C := 1) (V := Bᵀ) hD.isUnit isUnit_one (by
    rw [inv_one]; exact (smallMatrix_posDef hD B).isUnit)
  have h2 : D⁻¹ᵀ = D⁻¹ := by rw [← conjTranspose_eq_transpose_of_trivial]; exact hD.inv.isHermitian
  rw [Matrix.mul_one, inv_one] at h1
  rw [h1, transpose_mul, h2, smallMatrix]
  simp only [Matrix.mul_assoc]

/-- **The determinant** of `D + B Bᵀ`. -/
theorem lowRank_det {D : Matrix n n ℝ} (hD : D.PosDef) (B : Matrix n r ℝ) : (D + B * Bᵀ).det = D.det * (smallMatrix D B).det :=
  Matrix.det_add_mul B Bᵀ (Matrix.isUnit_iff_isUnit_det _ |>.1 hD.isUnit)

end LowRank

/-! ### The gradient of a loss of the answer -/

section Gradient

omit [MeasurableSpace E] [BorelSpace E]

/-- The precision `Rᵀ R`. -/
noncomputable def precision (R : E →L[ℝ] F) : E →L[ℝ] E := ContinuousLinearMap.adjoint R ∘L R

/-- The least-squares answer `(Rᵀ R)⁻¹ Rᵀ d`. -/
noncomputable def lsq (R : E →L[ℝ] F) (d : F) : E := Ring.inverse (precision R) (ContinuousLinearMap.adjoint R d)

theorem isUnit_precision (hR : ∀ x, R x = 0 → x = 0) : IsUnit (precision R) := by
  have h1 : Function.Injective (precision R) := by
    rw [injective_iff_map_eq_zero]
    intro x hx
    refine hR x (norm_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 ?_))
    rw [← real_inner_self_eq_norm_sq, ← ContinuousLinearMap.adjoint_inner_right]
    change ⟪x, precision R x⟫_ℝ = 0
    rw [hx, inner_zero_right]
  have h2 : Function.Injective (precision R).toLinearMap := h1
  let e := (LinearEquiv.ofInjectiveEndo _ h2).toContinuousLinearEquiv
  exact ⟨ContinuousLinearEquiv.toUnit e, by ext x; rfl⟩

theorem precision_lsq (h : IsUnit (precision R)) (d : F) : precision R (lsq R d) = ContinuousLinearMap.adjoint R d := by
  change (precision R * Ring.inverse (precision R)) _ = _
  rw [Ring.mul_inverse_cancel _ h]
  rfl

/-- The answer is differentiable along curves of rows and offsets, and its derivative solves the differentiated normal equations. -/
theorem exists_hasDerivAt_lsq {R : ℝ → E →L[ℝ] F} {R' : E →L[ℝ] F} {d : ℝ → F} {d' : F} {t : ℝ} (hR : HasDerivAt R R' t) (hd : HasDerivAt d d' t)
    (hinj : ∀ x, R t x = 0 → x = 0) :
    HasDerivAt (fun q => precision (R q)) (ContinuousLinearMap.adjoint R' ∘L R t + ContinuousLinearMap.adjoint (R t) ∘L R') t ∧
    ∃ x', HasDerivAt (fun q => lsq (R q) (d q)) x' t ∧
      (ContinuousLinearMap.adjoint R' ∘L R t + ContinuousLinearMap.adjoint (R t) ∘L R') (lsq (R t) (d t)) + precision (R t) x' =
        ContinuousLinearMap.adjoint R' (d t) + ContinuousLinearMap.adjoint (R t) d' := by
  have hu := isUnit_precision hinj
  have hA : HasDerivAt (fun q => ContinuousLinearMap.adjoint (R q)) (ContinuousLinearMap.adjoint R') t := by
    let A : (E →L[ℝ] F) →L[ℝ] (F →L[ℝ] E) := LinearMap.toContinuousLinearMap
      { toFun := fun S => ContinuousLinearMap.adjoint S, map_add' := fun a b => map_add _ a b, map_smul' := fun a b => by simp }
    exact A.hasFDerivAt.comp_hasDerivAt t hR
  have hJ : HasDerivAt (fun q => precision (R q)) (ContinuousLinearMap.adjoint R' ∘L R t + ContinuousLinearMap.adjoint (R t) ∘L R') t := hA.clm_comp hR
  have hb : HasDerivAt (fun q => ContinuousLinearMap.adjoint (R q) (d q)) (ContinuousLinearMap.adjoint R' (d t) + ContinuousLinearMap.adjoint (R t) d') t :=
    hA.clm_apply hd
  have hI : DifferentiableAt ℝ (fun q => Ring.inverse (precision (R q))) t := by
    obtain ⟨u, hu'⟩ := hu
    have h1 := hasFDerivAt_ringInverse (𝕜 := ℝ) u
    rw [hu'] at h1
    exact (h1.comp_hasDerivAt t hJ).differentiableAt
  have hx := (hI.hasDerivAt.clm_apply hb)
  set x' := deriv (fun q => Ring.inverse (precision (R q))) t (ContinuousLinearMap.adjoint (R t) (d t)) +
    Ring.inverse (precision (R t)) (ContinuousLinearMap.adjoint R' (d t) + ContinuousLinearMap.adjoint (R t) d')
  have hx' : HasDerivAt (fun q => lsq (R q) (d q)) x' t := hx
  -- the derivative of the normal equations
  have hev : ∀ᶠ q in 𝓝 t, precision (R q) (lsq (R q) (d q)) = ContinuousLinearMap.adjoint (R q) (d q) :=
    (hJ.continuousAt.eventually (Units.isOpen.mem_nhds hu)).mono fun q hq => precision_lsq hq _
  refine ⟨hJ, x', hx', ?_⟩
  exact ((hJ.clm_apply hx').congr_of_eventuallyEq (hev.mono fun _ h => h.symm)).unique hb

/-- **Training through a branch.** The rows `R` and the offsets `d` move along curves with the derivatives `R'` and `d'`, and `R` has full column rank. If `g` is
the gradient of a loss at the answer and `Rᵀ R w = g`, the loss moves by `⟪R w, d'⟫ - ⟪e, R' w⟫ - ⟪R w, R' x⟫` with the residual `e = R x - d`. So the gradients
are `R w` for the offsets and `-e wᵀ - (R w) xᵀ` for the rows. -/
theorem hasDerivAt_loss_lsq {R : ℝ → E →L[ℝ] F} {R' : E →L[ℝ] F} {d : ℝ → F} {d' : F} {t : ℝ} (hR : HasDerivAt R R' t) (hd : HasDerivAt d d' t)
    (hinj : ∀ x, R t x = 0 → x = 0) {loss : E → ℝ} {g w : E} (hg : HasGradientAt loss g (lsq (R t) (d t))) (hw : precision (R t) w = g) :
    HasDerivAt (fun q => loss (lsq (R q) (d q)))
      (⟪R t w, d'⟫_ℝ - ⟪R t (lsq (R t) (d t)) - d t, R' w⟫_ℝ - ⟪R t w, R' (lsq (R t) (d t))⟫_ℝ) t := by
  obtain ⟨-, x', hx', h1⟩ := exists_hasDerivAt_lsq hR hd hinj
  have h2 : ⟪g, x'⟫_ℝ = ⟪w, precision (R t) x'⟫_ℝ := by
    rw [← hw, precision, ContinuousLinearMap.comp_apply, ContinuousLinearMap.comp_apply, ContinuousLinearMap.adjoint_inner_left,
      ContinuousLinearMap.adjoint_inner_right]
  have h3 := hg.hasFDerivAt.comp_hasDerivAt t hx'
  refine h3.congr_deriv ?_
  rw [InnerProductSpace.toDual_apply_apply, h2, eq_sub_of_add_eq' h1]
  simp only [_root_.add_apply, ContinuousLinearMap.comp_apply, inner_sub_right, inner_add_right, ContinuousLinearMap.adjoint_inner_right,
    inner_sub_left]
  rw [real_inner_comm (R' w) (d t), real_inner_comm (R' w)]
  ring

end Gradient

end Lenticulum.SquareRoot
