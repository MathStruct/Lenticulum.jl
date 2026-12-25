import Lenticulum.SquareRootFactors

/-!
# The gradient of the log evidence of a Gaussian branch

`vault/Design/Square-Root Factors and Gaussian Branches.md` §4. The log evidence of the energy `c + ‖R x - d‖² / 2` is `log ∫ exp (-energy)`. With the answer
`x = J⁻¹ Rᵀ d`, the precision `J = Rᵀ R` and the residual `e = R x - d`, its gradient is `e` in the offsets and `-e xᵀ - R J⁻¹` in the rows.

* `exists_qr`: rows of full column rank have a factorisation `R = U T` with an isometry `U` and an invertible `T`.
* `log_evidence_eq`: the log evidence through the answer and the precision, without a factorisation.
* `hasDerivAt_log_evidence`: the gradient, along curves of rows, offsets and costs.
-/

open MeasureTheory Module Matrix Topology
open scoped InnerProductSpace

namespace Lenticulum.SquareRoot

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [NormedAddCommGroup F] [InnerProductSpace ℝ F]
  [FiniteDimensional ℝ F]

omit [FiniteDimensional ℝ F] in
theorem exists_qr {R : E →L[ℝ] F} (hR : ∀ x, R x = 0 → x = 0) : ∃ (U : E →ₗᵢ[ℝ] F) (T : E ≃L[ℝ] E), ∀ x, R x = U (T x) := by
  have hinj : Function.Injective (R : E →ₗ[ℝ] F) := (injective_iff_map_eq_zero _).2 hR
  let e : E ≃ₗ[ℝ] LinearMap.range (R : E →ₗ[ℝ] F) := LinearEquiv.ofInjective _ hinj
  let φ : E ≃ₗᵢ[ℝ] LinearMap.range (R : E →ₗ[ℝ] F) := (stdOrthonormalBasis ℝ E).equiv (stdOrthonormalBasis ℝ _) (finCongr e.finrank_eq)
  refine ⟨(LinearMap.range (R : E →ₗ[ℝ] F)).subtypeₗᵢ.comp φ.toLinearIsometry, (e.trans φ.symm.toLinearEquiv).toContinuousLinearEquiv, fun x => ?_⟩
  change R x = ((φ (φ.symm (e x)) : LinearMap.range (R : E →ₗ[ℝ] F)) : F)
  rw [φ.apply_symm_apply]
  rfl

theorem precision_eq {R : E →L[ℝ] F} {U : E →ₗᵢ[ℝ] F} {T : E ≃L[ℝ] E} (h : ∀ x, R x = U (T x)) :
    precision R = ContinuousLinearMap.adjoint (T : E →L[ℝ] E) ∘L (T : E →L[ℝ] E) := by
  ext x
  refine ext_inner_right ℝ fun z => ?_
  rw [precision, ContinuousLinearMap.comp_apply, ContinuousLinearMap.comp_apply, ContinuousLinearMap.adjoint_inner_left, ContinuousLinearMap.adjoint_inner_left,
    h, h, U.inner_map_map]
  rfl

omit [FiniteDimensional ℝ E] in
theorem injective_of_isUnit {A : E →L[ℝ] E} (hA : IsUnit A) : Function.Injective A := by
  refine Function.LeftInverse.injective (g := fun y => (Ring.inverse A : E →L[ℝ] E) y) fun x => ?_
  exact congrArg (fun B : E →L[ℝ] E => B x) (Ring.inverse_mul_cancel A hA)

/-- The matrix of an operator in an orthonormal basis. -/
noncomputable def mat (A : E →L[ℝ] E) : Matrix (Fin (finrank ℝ E)) (Fin (finrank ℝ E)) ℝ :=
  LinearMap.toMatrix (stdOrthonormalBasis ℝ E).toBasis (stdOrthonormalBasis ℝ E).toBasis (A : E →ₗ[ℝ] E)

theorem mat_apply (A : E →L[ℝ] E) (i j) : mat A i j = ⟪stdOrthonormalBasis ℝ E i, A (stdOrthonormalBasis ℝ E j)⟫_ℝ := by
  simp [mat, LinearMap.toMatrix_apply, OrthonormalBasis.repr_apply_apply]

theorem mat_mul (A B : E →L[ℝ] E) : mat (A ∘L B) = mat A * mat B := LinearMap.toMatrix_comp _ _ _ _ _

theorem mat_adjoint (A : E →L[ℝ] E) : mat (ContinuousLinearMap.adjoint A) = (mat A)ᵀ := by
  ext i j
  rw [transpose_apply, mat_apply, mat_apply, ContinuousLinearMap.adjoint_inner_right, real_inner_comm]

theorem det_mat (A : E →L[ℝ] E) : (mat A).det = LinearMap.det (A : E →ₗ[ℝ] E) := LinearMap.det_toMatrix _ _

theorem trace_mat (A : E →L[ℝ] E) : (mat A).trace = LinearMap.trace ℝ E A := (LinearMap.trace_eq_matrix_trace ℝ _ _).symm

theorem differentiable_det : Differentiable ℝ fun A : E →L[ℝ] E => (mat A).det := by
  have h : ∀ i j, Differentiable ℝ fun A : E →L[ℝ] E => mat A i j := fun i j => by
    simp only [mat_apply]
    exact ((innerSL ℝ (stdOrthonormalBasis ℝ E i)).comp (ContinuousLinearMap.apply ℝ E (stdOrthonormalBasis ℝ E j))).differentiable
  simp only [Matrix.det_apply, Units.smul_def, zsmul_eq_mul]
  fun_prop

/-- Jacobi's formula along a curve of operators. -/
theorem hasDerivAt_log_det_curve {J : ℝ → E →L[ℝ] E} {J' : E →L[ℝ] E} {t : ℝ} (hJ : HasDerivAt J J' t) (h0 : (mat (J t)).det ≠ 0) :
    HasDerivAt (fun q => Real.log |(mat (J q)).det|) ((mat (J t))⁻¹ * mat J').trace t := by
  have hf : DifferentiableAt ℝ (fun A : E →L[ℝ] E => Real.log |(mat A).det|) (J t) := by
    simp only [Real.log_abs]
    exact (differentiable_det _).log h0
  have hl : HasDerivAt (fun r : ℝ => J t + r • J') J' 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const J').const_add (J t)
  have h1 : HasDerivAt (fun r : ℝ => Real.log |(mat (J t + r • J')).det|) (fderiv ℝ (fun A : E →L[ℝ] E => Real.log |(mat A).det|) (J t) J') 0 := by
    have h2 : HasFDerivAt (fun A : E →L[ℝ] E => Real.log |(mat A).det|) (fderiv ℝ (fun A : E →L[ℝ] E => Real.log |(mat A).det|) (J t)) (J t + (0 : ℝ) • J') := by
      rw [zero_smul, add_zero]; exact hf.hasFDerivAt
    exact h2.comp_hasDerivAt 0 hl
  have h3 : ∀ r : ℝ, mat (J t + r • J') = mat (J t) + r • mat J' := fun r => by
    ext i j; simp [mat_apply, inner_add_right, inner_smul_right]
  simp only [h3] at h1
  rw [← h1.unique (hasDerivAt_log_det h0 (mat J'))]
  exact hf.hasFDerivAt.comp_hasDerivAt t hJ

variable [MeasurableSpace E] [BorelSpace E]

/-- **The log evidence**: the energy of the answer, and the determinant of the precision. -/
theorem log_evidence_eq {R : E →L[ℝ] F} (hR : ∀ x, R x = 0 → x = 0) (c : ℝ) (d : F) :
    Real.log (∫ x, Real.exp (-branchEnergy R c d x)) =
      -branchEnergy R c d (lsq R d) + finrank ℝ E / 2 * Real.log (2 * Real.pi) - Real.log |(mat (precision R)).det| / 2 := by
  obtain ⟨U, T, h⟩ := exists_qr hR
  have hdet : LinearMap.det (T : E →ₗ[ℝ] E) ≠ 0 := (LinearEquiv.isUnit_det' T.toLinearEquiv).ne_zero
  have h1 : lsq R d = qrSolve U T d := by
    refine (injective_of_isUnit (isUnit_precision hR)) ?_
    rw [precision_lsq (isUnit_precision hR)]
    refine ext_inner_right ℝ fun z => ?_
    rw [precision, ContinuousLinearMap.comp_apply, ContinuousLinearMap.adjoint_inner_left, ContinuousLinearMap.adjoint_inner_left, h, h, U.inner_map_map, qrSolve,
      T.apply_symm_apply, real_inner_comm, inner_coords, real_inner_comm]
  have h2 : |(mat (precision R)).det| = |LinearMap.det (T : E →ₗ[ℝ] E)| ^ 2 := by
    rw [precision_eq h, mat_mul, mat_adjoint, det_mul, det_transpose, det_mat, abs_mul, sq]
    rfl
  have h3 : branchEnergy R c d (qrSolve U T d) = c + ‖residual U d‖ ^ 2 / 2 := by
    rw [branchEnergy, qr_energy h, qrSolve, T.apply_symm_apply, sub_self]; simp
  rw [integral_branch h, h1, h2, h3, Real.log_div (by positivity) (abs_ne_zero.2 hdet), Real.log_mul (Real.exp_pos _).ne' (by positivity), Real.log_exp,
    Real.log_rpow (by positivity), Real.log_pow]
  push_cast
  ring

/-- **The gradient of the log evidence.** The rows `R`, the offsets `d` and the cost `c` move along curves, and `R` has full column rank. With the answer `x`, the
residual `e = R x - d` and the precision `J = Rᵀ R`, the derivative is `-c' + ⟪e, d'⟫ - ⟪e, R' x⟫ - tr (J⁻¹ Rᵀ R')`. So the gradients are `e` for the offsets
and `-e xᵀ - R J⁻¹` for the rows. -/
theorem hasDerivAt_log_evidence {R : ℝ → E →L[ℝ] F} {R' : E →L[ℝ] F} {d : ℝ → F} {d' : F} {c : ℝ → ℝ} {c' t : ℝ} (hR : HasDerivAt R R' t)
    (hd : HasDerivAt d d' t) (hc : HasDerivAt c c' t) (hinj : ∀ x, R t x = 0 → x = 0) :
    HasDerivAt (fun q => Real.log (∫ x, Real.exp (-branchEnergy (R q) (c q) (d q) x)))
      (-c' + ⟪R t (lsq (R t) (d t)) - d t, d'⟫_ℝ - ⟪R t (lsq (R t) (d t)) - d t, R' (lsq (R t) (d t))⟫_ℝ -
        LinearMap.trace ℝ E (Ring.inverse (precision (R t)) ∘L ContinuousLinearMap.adjoint (R t) ∘L R')) t := by
  obtain ⟨hJ, x', hx, -⟩ := exists_hasDerivAt_lsq hR hd hinj
  have hu := isUnit_precision hinj
  set x := lsq (R t) (d t) with hxdef
  set e := R t x - d t with he
  -- near `t` the rows keep full column rank
  have hev : ∀ᶠ q in 𝓝 t, Real.log (∫ x, Real.exp (-branchEnergy (R q) (c q) (d q) x)) =
      -(c q + ‖R q (lsq (R q) (d q)) - d q‖ ^ 2 / 2) + finrank ℝ E / 2 * Real.log (2 * Real.pi) - Real.log |(mat (precision (R q))).det| / 2 := by
    refine (hJ.continuousAt.eventually (Units.isOpen.mem_nhds hu)).mono fun q hq => ?_
    rw [log_evidence_eq (fun y hy => injective_of_isUnit hq ?_)]
    · rfl
    · rw [map_zero, precision, ContinuousLinearMap.comp_apply, hy, map_zero]
  -- the energy of the answer: moving the answer costs nothing
  have horth : ⟪e, R t x'⟫_ℝ = 0 := by
    have h1 := precision_lsq hu (d t)
    rw [precision, ContinuousLinearMap.comp_apply] at h1
    rw [← ContinuousLinearMap.adjoint_inner_left, he, map_sub, hxdef, h1, sub_self, inner_zero_left]
  have h1 := (((hR.clm_apply hx).sub hd).norm_sq.div_const 2)
  -- the determinant of the precision
  have hmul : mat (Ring.inverse (precision (R t))) * mat (precision (R t)) = 1 := by
    rw [← mat_mul]
    change mat (Ring.inverse (precision (R t)) * precision (R t)) = 1
    rw [Ring.inverse_mul_cancel _ hu]
    exact LinearMap.toMatrix_id _
  have h0 : (mat (precision (R t))).det ≠ 0 := fun h => by
    have := congrArg Matrix.det hmul
    rw [det_mul, h, mul_zero, det_one] at this
    exact zero_ne_one this
  have h2 := hasDerivAt_log_det_curve hJ h0
  have hinv : (mat (precision (R t)))⁻¹ = mat (Ring.inverse (precision (R t))) := Matrix.inv_eq_left_inv hmul
  have hsymm : (mat (precision (R t)))ᵀ = mat (precision (R t)) := by
    rw [← mat_adjoint, precision, ContinuousLinearMap.adjoint_comp, ContinuousLinearMap.adjoint_adjoint]
  have hN : mat (ContinuousLinearMap.adjoint R' ∘L R t) = (mat (ContinuousLinearMap.adjoint (R t) ∘L R'))ᵀ := by
    rw [← mat_adjoint, ContinuousLinearMap.adjoint_comp, ContinuousLinearMap.adjoint_adjoint]
  have hadd : mat (ContinuousLinearMap.adjoint R' ∘L R t + ContinuousLinearMap.adjoint (R t) ∘L R') =
      mat (ContinuousLinearMap.adjoint R' ∘L R t) + mat (ContinuousLinearMap.adjoint (R t) ∘L R') := map_add (LinearMap.toMatrix _ _) _ _
  have h3 : ((mat (precision (R t)))⁻¹ * mat (ContinuousLinearMap.adjoint R' ∘L R t + ContinuousLinearMap.adjoint (R t) ∘L R')).trace =
      2 * LinearMap.trace ℝ E (Ring.inverse (precision (R t)) ∘L ContinuousLinearMap.adjoint (R t) ∘L R') := by
    rw [← trace_mat, mat_mul, ← hinv, hadd, hN, mul_add, trace_add]
    have h4 : ((mat (precision (R t)))⁻¹ * (mat (ContinuousLinearMap.adjoint (R t) ∘L R'))ᵀ).trace =
        ((mat (precision (R t)))⁻¹ * mat (ContinuousLinearMap.adjoint (R t) ∘L R')).trace := by
      rw [← trace_transpose, transpose_mul, transpose_transpose, transpose_nonsing_inv, hsymm, trace_mul_comm]
    rw [h4]
    ring
  rw [h3] at h2
  refine ((((hc.add h1).neg.add_const (finrank ℝ E / 2 * Real.log (2 * Real.pi))).sub (h2.div_const 2)).congr_of_eventuallyEq hev).congr_deriv ?_
  change -(c' + 2 * ⟪e, R' x + R t x' - d'⟫_ℝ / 2) - _ = _
  rw [inner_sub_right, inner_add_right, horth]
  ring

end Lenticulum.SquareRoot
