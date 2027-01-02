import Lenticulum.GeometryMass
import Mathlib.Analysis.InnerProductSpace.ProdL2
import Mathlib.LinearAlgebra.Matrix.SchurComplement

/-!
# Geometry and mass, II: relations of positive dimension

Vault note: `Relation Learners/Geometry and Mass of a Relation`. Fewer equations than unknowns.

* `tendsto_tube`: for a relation that is a graph `v = c u`, the mass near it tends to the integral of `f / |det (∂r / ∂v)|` over `u`.
* `coarea_eq_chart`: the coarea factor is that determinant times the factor of the volume of the graph, so the same limit is the integral of `f / J` over the
  volume of the relation. The area formula for graphs, which this last step needs, is not proved here.
* `linear_coarea`: the coarea formula for a linear residual, with the factor `√ det (A Aᵀ)`.
-/

open MeasureTheory Filter Set Metric Module
open scoped Topology InnerProductSpace ENNReal

namespace Lenticulum.GeometryMass

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] [FiniteDimensional ℝ V] [MeasurableSpace V] [BorelSpace V]

/-! ### A relation of positive dimension -/

theorem integral_exp_scaled {κ : ℝ} (hκ : 0 < κ) : ∫ t : V, Real.exp (-(κ ^ 2 / 2) * ‖t‖ ^ 2) = total V / κ ^ finrank ℝ V := by
  have h := Measure.integral_comp_smul (volume : Measure V) (gauss : V → ℝ) κ
  rw [abs_of_pos (inv_pos.2 (pow_pos hκ _)), smul_eq_mul] at h
  rw [show total V = ∫ v : V, gauss v from rfl, div_eq_inv_mul (∫ v : V, gauss v), ← h]
  refine integral_congr_ae (Eventually.of_forall fun t => ?_)
  simp only [gauss, norm_smul, Real.norm_eq_abs, abs_of_pos hκ]
  congr 1
  ring

theorem mass_bound {r : V → V} {f : V → ℝ} {S : Set V} {c : V} {κ C : ℝ} (hS : MeasurableSet S) (hκ : 0 < κ) (hr : ∀ x ∈ S, κ * ‖x - c‖ ≤ ‖r x‖)
    (hf : ∀ x ∈ S, |f x| ≤ C) (hC : 0 ≤ C) {σ : ℝ} (hσ : 0 < σ) : ‖mass r f S σ‖ ≤ total V * (C / κ ^ finrank ℝ V) := by
  rw [mass_eq hS c hσ]
  refine (norm_integral_le_of_norm_le ((integrable_exp_sq (by positivity)).mul_const C)
    (Eventually.of_forall fun t => indicator_bound hκ hr hf hC hσ t)).trans_eq ?_
  rw [integral_mul_const, integral_exp_scaled hκ]
  ring

/-- **The volume correction along a relation.** The state is `(u, v)`, the relation is the graph `v = c u`, and `A u` is the derivative of the residual in `v`.
As the width goes to zero, the mass that `f` puts near the relation tends to the integral of `f / |det (A u)|` over `u`. The residual may grow at a rate `κ u` that
is not bounded below, as long as `C / κ ^ n` is integrable. -/
theorem tendsto_tube {U : Type*} [MeasurableSpace U] {ν : Measure U} {r : U → V → V} {f : U → V → ℝ} {S : Set (U × V)} {c : U → V}
    {A : U → V →L[ℝ] V} {κ C : U → ℝ} (hS : MeasurableSet S) (hr : Measurable (Function.uncurry r)) (hf : Measurable (Function.uncurry f))
    (hc : ∀ᵐ u ∂ν, Prod.mk u ⁻¹' S ∈ 𝓝 (c u)) (h0 : ∀ᵐ u ∂ν, r u (c u) = 0) (hA : ∀ᵐ u ∂ν, HasFDerivAt (r u) (A u) (c u)) (hd : ∀ᵐ u ∂ν, (A u).det ≠ 0)
    (hκ : ∀ᵐ u ∂ν, 0 < κ u) (hg : ∀ᵐ u ∂ν, ∀ v, (u, v) ∈ S → κ u * ‖v - c u‖ ≤ ‖r u v‖) (hfc : ∀ᵐ u ∂ν, ContinuousAt (f u) (c u))
    (hC : ∀ᵐ u ∂ν, ∀ v, (u, v) ∈ S → |f u v| ≤ C u) (hi : Integrable (fun u => C u / κ u ^ finrank ℝ V) ν) :
    Tendsto (fun σ => ∫ u, mass (r u) (f u) (Prod.mk u ⁻¹' S) σ ∂ν) (𝓝[>] 0) (𝓝 (total V * ∫ u, f u (c u) / |(A u).det| ∂ν)) := by
  have hSu : ∀ u, MeasurableSet (Prod.mk u ⁻¹' S) := fun u => hS.preimage measurable_prodMk_left
  rw [← integral_const_mul]
  refine tendsto_integral_filter_of_dominated_convergence (fun u => total V * (C u / κ u ^ finrank ℝ V)) ?_ ?_ (hi.const_mul _) ?_
  · refine Eventually.of_forall fun σ => ?_
    have h1 : Measurable fun p : U × V => S.indicator (fun p => gauss (σ⁻¹ • r p.1 p.2) * f p.1 p.2) p :=
      ((continuous_gauss.measurable.comp (hr.const_smul σ⁻¹)).mul hf).indicator hS
    have h2 := (h1.stronglyMeasurable.integral_prod_right' (ν := (volume : Measure V))).const_mul (σ ^ finrank ℝ V)⁻¹
    refine h2.aestronglyMeasurable.congr (Eventually.of_forall fun u => ?_)
    simp only [mass]
    rw [← integral_indicator (hSu u)]
    rfl
  · filter_upwards [self_mem_nhdsWithin] with σ hσ
    filter_upwards [hκ, hg, hC, hc] with u h1 h2 h3 h4
    have h5 : (u, c u) ∈ S := mem_preimage.1 (mem_of_mem_nhds h4)
    exact mass_bound (hSu u) h1 h2 h3 ((abs_nonneg _).trans (h3 _ h5)) hσ
  · filter_upwards [hc, h0, hA, hd, hκ, hg, hfc, hC] with u h1 h2 h3 h4 h5 h6 h7 h8
    exact tendsto_root (hSu u) h1 h2 h3 h4 h5 h6 (hr.comp measurable_prodMk_left).aestronglyMeasurable (hf.comp measurable_prodMk_left).aestronglyMeasurable h7 h8

/-- **From the coordinate `u` to the volume of the relation.** Let `[B C]` be the derivative of the residual in `(u, v)` and `D` that of the graph, so `B = -C D`.
Then the coarea factor `det ([B C] [B C]ᵀ)` is `det C ²` times the factor `det (1 + Dᵀ D)` of the volume of the graph. -/
theorem coarea_eq_chart {m k : Type*} [Fintype m] [DecidableEq m] [Fintype k] [DecidableEq k] (C : Matrix m m ℝ) (D : Matrix m k ℝ) :
    (Matrix.fromCols (-(C * D)) C * (Matrix.fromCols (-(C * D)) C).transpose).det = C.det ^ 2 * (1 + D.transpose * D).det := by
  have h1 : Matrix.fromCols (-(C * D)) C * (Matrix.fromCols (-(C * D)) C).transpose = C * (1 + D * D.transpose) * C.transpose := by
    rw [Matrix.transpose_fromCols, Matrix.fromCols_mul_fromRows, Matrix.transpose_neg, Matrix.neg_mul, Matrix.mul_neg, neg_neg, Matrix.transpose_mul]
    simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_one, Matrix.mul_assoc]
    abel
  rw [h1, Matrix.det_mul, Matrix.det_mul, Matrix.det_transpose, Matrix.det_one_add_mul_comm]
  ring

/-! ### Linear residuals: the coarea formula -/

section Linear

variable {W : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W] [FiniteDimensional ℝ W] [MeasurableSpace W] [BorelSpace W]

/-- The coarea factor of a linear residual: `√ det (A Aᵀ)`. -/
noncomputable def coarea (A : V →L[ℝ] W) : ℝ := √ (A.comp (ContinuousLinearMap.adjoint A)).det

/-- **The coarea formula for a linear residual** with more unknowns than equations. The integral over the states is one over the levels `w` and along the level
sets `s w + ker A`, divided by the coarea factor. `s` is any linear right inverse. -/
theorem linear_coarea {A : V →L[ℝ] W} (hA : Function.Surjective A) {s : W →L[ℝ] V} (hs : ∀ w, A (s w) = w) {F : V → ℝ≥0∞} (hF : Measurable F) :
    0 < coarea A ∧ ∫⁻ x, F x = (ENNReal.ofReal (coarea A))⁻¹ * ∫⁻ w, ∫⁻ k : LinearMap.ker (A : V →ₗ[ℝ] W), F (s w + k) := by
  set K := LinearMap.ker (A : V →ₗ[ℝ] W) with hK
  have hmemK : ∀ x, x ∈ K ↔ A x = 0 := fun x => LinearMap.mem_ker
  have hdim : finrank ℝ W = finrank ℝ Kᗮ := by
    have h1 := K.finrank_add_finrank_orthogonal
    have h2 := (A : V →ₗ[ℝ] W).finrank_range_add_finrank_ker
    rw [LinearMap.range_eq_top.2 hA, finrank_top, ← hK] at h2
    omega
  let φ : W ≃ₗᵢ[ℝ] Kᗮ := (stdOrthonormalBasis ℝ W).equiv (stdOrthonormalBasis ℝ Kᗮ) (finCongr hdim)
  let B : W →L[ℝ] W := A.comp (Kᗮ.subtypeL.comp (φ : W →L[ℝ] Kᗮ))
  have hBA : ∀ w, B w = A (φ w : V) := fun w => rfl
  -- `B Bᵀ = A Aᵀ`
  have hadj : ∀ w, ((φ (ContinuousLinearMap.adjoint B w) : Kᗮ) : V) = ContinuousLinearMap.adjoint A w := fun w => by
    have hmem : ContinuousLinearMap.adjoint A w ∈ Kᗮ := (Submodule.mem_orthogonal _ _).2 fun k hk => by
      rw [ContinuousLinearMap.adjoint_inner_right, (hmemK k).1 hk, inner_zero_left]
    have h1 : ContinuousLinearMap.adjoint B w = φ.symm ⟨_, hmem⟩ := by
      refine ext_inner_right ℝ fun v => ?_
      rw [ContinuousLinearMap.adjoint_inner_left, hBA, ← ContinuousLinearMap.adjoint_inner_left, ← φ.inner_map_map (φ.symm _), φ.apply_symm_apply]
      rfl
    rw [h1, φ.apply_symm_apply]
  have hBB : B.comp (ContinuousLinearMap.adjoint B) = A.comp (ContinuousLinearMap.adjoint A) := by
    ext1 w
    simp only [ContinuousLinearMap.comp_apply]
    rw [hBA, hadj]
  have hBinj : Function.Injective B := by
    refine (injective_iff_map_eq_zero _).2 fun w hw => ?_
    have h1 : ((φ w : Kᗮ) : V) ∈ K := (hmemK _).2 hw
    have h2 := Submodule.inner_right_of_mem_orthogonal h1 (φ w).2
    have h3 : φ w = 0 := Subtype.ext (inner_self_eq_zero.1 h2)
    simpa using h3
  have hBdet : B.det ≠ 0 := fun h => by
    have := LinearMap.det_eq_zero_iff_ker_ne_bot.1 (show LinearMap.det (B : W →ₗ[ℝ] W) = 0 from h)
    exact this (LinearMap.ker_eq_bot.2 hBinj)
  have hco : coarea A = |B.det| := by
    have h1 : (B.comp (ContinuousLinearMap.adjoint B)).det = B.det * (ContinuousLinearMap.adjoint B).det := LinearMap.det_comp _ _
    have h2 : (ContinuousLinearMap.adjoint B).det = B.det := by
      change LinearMap.det (LinearMap.adjoint (B : W →ₗ[ℝ] W)) = LinearMap.det (B : W →ₗ[ℝ] W)
      let b := stdOrthonormalBasis ℝ W
      rw [← LinearMap.det_toMatrix b.toBasis, ← LinearMap.det_toMatrix b.toBasis, LinearMap.toMatrix_adjoint, Matrix.det_conjTranspose, star_trivial]
    rw [coarea, ← hBB, h1, h2, Real.sqrt_mul_self_eq_abs]
  refine ⟨hco ▸ abs_pos.2 hBdet, ?_⟩
  -- the integral over the states, split along the kernel
  have h1 : ∫⁻ x, F x = ∫⁻ p : Kᗮ, ∫⁻ k : K, F (k + p) := by
    have hm := (WithLp.volume_preserving_ofLp K Kᗮ).comp K.orthogonalDecomposition.measurePreserving
    have hg : Measurable fun p : K × Kᗮ => F (p.1 + p.2) := by fun_prop
    have h := hm.lintegral_comp hg
    rw [Measure.volume_eq_prod, lintegral_prod_symm' _ hg] at h
    rw [← h]
    refine lintegral_congr fun x => ?_
    congr 1
    simp
  have h2 : ∫⁻ p : Kᗮ, ∫⁻ k : K, F (k + p) = ∫⁻ w : W, ∫⁻ k : K, F (k + (φ w : V)) :=
    (φ.measurePreserving.lintegral_comp (f := fun p : Kᗮ => ∫⁻ k : K, F (k + p))
      (Measurable.lintegral_prod_right' (f := fun p : Kᗮ × K => F (p.2 + p.1)) (by fun_prop))).symm
  have h3 : ∀ w, ∫⁻ k : K, F (k + (φ w : V)) = ∫⁻ k : K, F (s (B w) + k) := fun w => by
    have hd : s (B w) - φ w ∈ K := (hmemK _).2 (by rw [map_sub, hs, hBA, sub_self])
    rw [← lintegral_add_right_eq_self (fun k : K => F (k + (φ w : V))) ⟨_, hd⟩]
    refine lintegral_congr fun k => ?_
    congr 1
    simp only [Submodule.coe_add]
    abel
  have hG : Measurable fun w : W => ∫⁻ k : K, F (s w + k) := by
    refine Measurable.lintegral_prod_right' (f := fun p : W × K => F (s p.1 + p.2)) ?_
    fun_prop
  rw [h1, h2, lintegral_congr h3, hco, ← lintegral_map hG B.continuous.measurable]
  have h4 := Measure.map_linearMap_addHaar_eq_smul_addHaar (volume : Measure W) (f := (B : W →ₗ[ℝ] W)) hBdet
  rw [show (volume : Measure W).map B = (volume : Measure W).map (B : W →ₗ[ℝ] W) from rfl, h4, lintegral_smul_measure, smul_eq_mul, abs_inv,
    ENNReal.ofReal_inv_of_pos (abs_pos.2 hBdet)]

end Linear

end Lenticulum.GeometryMass
