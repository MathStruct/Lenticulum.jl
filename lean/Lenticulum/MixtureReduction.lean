import Lenticulum.SwitchingFactors
import Mathlib.InformationTheory.KullbackLeibler.DataProcessing

/-!
# Merging components of a Gaussian mixture (Runnalls 2007)

`reduce_mixture` replaces pairs of components by one Gaussian with the weight, mean and covariance of the pair. Here:

* the relative entropy of sums of measures is at most the sum of the relative entropies (`klDiv_add_le`, `klDiv_sum_le`);
* the relative entropy of two Gaussians (`toReal_klDiv_gaussian`);
* the Gaussian with the mean and covariance of a law is the closest one in relative entropy, and by how much
  (`klDiv_eq_add_of_hasMoments`): the projection step of expectation propagation (`moment_match`);
* Runnalls' bound for any grouping of the components (`klDiv_merge_le`), which adds up over several merges (`IsMerge.comp`), and the
  code's formula for a pair (`isMerge_pair`);
* a merge keeps the mean and the second moments of the mixture (`integral_merge`, `integral_merge_mul`);
* dropping components and renormalising changes no probability by more than the dropped mass (`abs_prune_sub_le`), but it can move the mean by any amount
  (`integral_prune_sub`, `exists_prune_mean`).
-/

open MeasureTheory ProbabilityTheory InformationTheory Matrix
open scoped ENNReal NNReal MatrixOrder

namespace Lenticulum

/-! ### Relative entropy of sums -/

section Sums

variable {α : Type*} [MeasurableSpace α]

/-- Two measures side by side on the disjoint union. -/
noncomputable def sideBySide (μ₁ μ₂ : Measure α) : Measure (α ⊕ α) := μ₁.map Sum.inl + μ₂.map Sum.inr

instance (μ₁ μ₂ : Measure α) [IsFiniteMeasure μ₁] [IsFiniteMeasure μ₂] : IsFiniteMeasure (sideBySide μ₁ μ₂) := by
  unfold sideBySide; infer_instance

theorem lintegral_sideBySide (μ₁ μ₂ : Measure α) {g : α ⊕ α → ℝ≥0∞} (hg : Measurable g) :
    ∫⁻ z, g z ∂sideBySide μ₁ μ₂ = ∫⁻ x, g (.inl x) ∂μ₁ + ∫⁻ x, g (.inr x) ∂μ₂ := by
  rw [sideBySide, lintegral_add_measure, lintegral_map hg measurable_inl, lintegral_map hg measurable_inr]

theorem map_sideBySide (μ₁ μ₂ : Measure α) : (sideBySide μ₁ μ₂).map (Sum.elim id id) = μ₁ + μ₂ := by
  have h : Measurable (Sum.elim id id : α ⊕ α → α) := measurable_id.sumElim measurable_id
  rw [sideBySide, Measure.map_add _ _ h, Measure.map_map h measurable_inl, Measure.map_map h measurable_inr]
  simp

theorem klDiv_sideBySide {μ₁ μ₂ ν₁ ν₂ : Measure α} [IsFiniteMeasure μ₁] [IsFiniteMeasure μ₂] [IsFiniteMeasure ν₁]
    [IsFiniteMeasure ν₂] (h₁ : μ₁ ≪ ν₁) (h₂ : μ₂ ≪ ν₂) :
    klDiv (sideBySide μ₁ μ₂) (sideBySide ν₁ ν₂) = klDiv μ₁ ν₁ + klDiv μ₂ ν₂ := by
  set f : α ⊕ α → ℝ≥0∞ := Sum.elim (μ₁.rnDeriv ν₁) (μ₂.rnDeriv ν₂) with hf
  have hfm : Measurable f := (Measure.measurable_rnDeriv _ _).sumElim (Measure.measurable_rnDeriv _ _)
  have e : sideBySide μ₁ μ₂ = (sideBySide ν₁ ν₂).withDensity f := by
    refine Measure.ext_of_lintegral _ fun φ hφ => ?_
    rw [lintegral_withDensity_eq_lintegral_mul _ hfm hφ, lintegral_sideBySide _ _ hφ, lintegral_sideBySide _ _ (hfm.mul hφ)]
    simp only [Pi.mul_apply, hf, Sum.elim_inl, Sum.elim_inr]
    have e₁ := lintegral_rnDeriv_mul h₁ (hφ.comp measurable_inl).aemeasurable
    have e₂ := lintegral_rnDeriv_mul h₂ (hφ.comp measurable_inr).aemeasurable
    simp only [Function.comp_apply] at e₁ e₂
    rw [e₁, e₂]
  have hac : sideBySide μ₁ μ₂ ≪ sideBySide ν₁ ν₂ := e ▸ withDensity_absolutelyContinuous _ _
  have hr : (sideBySide μ₁ μ₂).rnDeriv (sideBySide ν₁ ν₂) =ᵐ[sideBySide ν₁ ν₂] f := by
    rw [e]; exact Measure.rnDeriv_withDensity _ hfm
  have hk : Measurable fun z => ENNReal.ofReal (klFun (f z).toReal) := (measurable_klFun.comp hfm.ennreal_toReal).ennreal_ofReal
  rw [klDiv_eq_lintegral_klFun_of_ac hac, klDiv_eq_lintegral_klFun_of_ac h₁, klDiv_eq_lintegral_klFun_of_ac h₂,
    lintegral_congr_ae (hr.mono fun z hz => by rw [hz]), lintegral_sideBySide _ _ hk]
  simp [hf]

/-- **The relative entropy of a sum** is at most the sum of the relative entropies, for finite measures. -/
theorem klDiv_add_le (μ₁ μ₂ ν₁ ν₂ : Measure α) [IsFiniteMeasure μ₁] [IsFiniteMeasure μ₂] [IsFiniteMeasure ν₁]
    [IsFiniteMeasure ν₂] : klDiv (μ₁ + μ₂) (ν₁ + ν₂) ≤ klDiv μ₁ ν₁ + klDiv μ₂ ν₂ := by
  by_cases h₁ : μ₁ ≪ ν₁
  swap; · simp [h₁]
  by_cases h₂ : μ₂ ≪ ν₂
  swap; · simp [h₂]
  rw [← klDiv_sideBySide h₁ h₂, ← map_sideBySide, ← map_sideBySide]
  exact klDiv_map_le _ _ (measurable_id.sumElim measurable_id)

theorem klDiv_sum_le {κ : Type*} (s : Finset κ) (μ ν : κ → Measure α) [∀ k, IsFiniteMeasure (μ k)] [∀ k, IsFiniteMeasure (ν k)] :
    klDiv (∑ k ∈ s, μ k) (∑ k ∈ s, ν k) ≤ ∑ k ∈ s, klDiv (μ k) (ν k) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert k s hk ih =>
    rw [Finset.sum_insert hk, Finset.sum_insert hk, Finset.sum_insert hk]
    exact (klDiv_add_le _ _ _ _).trans (by gcongr)

end Sums

/-! ### Gaussians -/

section Gaussians

variable {ι : Type} [Fintype ι] [DecidableEq ι]

/-- `p` has second moments, the mean `m` and the covariance matrix `S`. -/
structure HasMoments (p : Measure (EuclideanSpace ℝ ι)) (m : EuclideanSpace ℝ ι) (S : Matrix ι ι ℝ) : Prop where
  memLp : MemLp (fun x : EuclideanSpace ℝ ι => x) 2 p
  mean : ∀ i, ∫ x : EuclideanSpace ℝ ι, x i ∂p = m i
  cov : ∀ i j, cov[fun x : EuclideanSpace ℝ ι => x i, fun x => x j; p] = S i j

omit [DecidableEq ι] in
theorem HasMoments.memLp_apply {p : Measure (EuclideanSpace ℝ ι)} {m : EuclideanSpace ℝ ι} {S : Matrix ι ι ℝ} (h : HasMoments p m S) (i : ι) :
    MemLp (fun x : EuclideanSpace ℝ ι => x i) 2 p := (EuclideanSpace.proj (𝕜 := ℝ) i).comp_memLp' h.memLp

theorem hasMoments_gaussian (m : EuclideanSpace ℝ ι) {S : Matrix ι ι ℝ} (hS : S.PosSemidef) : HasMoments (multivariateGaussian m S) m S where
  memLp := IsGaussian.memLp_two_id
  mean i := by
    have h := (EuclideanSpace.proj (𝕜 := ℝ) i).integral_comp_comm (μ := multivariateGaussian m S) (φ := fun x : EuclideanSpace ℝ ι => x)
      IsGaussian.integrable_fun_id
    rw [integral_id_multivariateGaussian] at h
    simpa using h
  cov i j := covariance_eval_multivariateGaussian hS i j

/-- The density of `N(m, S)`. -/
theorem multivariateGaussian_eq_withDensity (m : EuclideanSpace ℝ ι) {S : Matrix ι ι ℝ} (hS : S.PosDef) :
    multivariateGaussian m S = volume.withDensity fun x => ENNReal.ofReal (normalDensity S (x - m).ofLp) := by
  have h0 : 0 ≤ S := Matrix.nonneg_iff_posSemidef.2 hS.posSemidef
  have h1 : CFC.sqrt S * CFC.sqrt S = S := CFC.sqrt_mul_sqrt_self _ h0
  have h2 : (CFC.sqrt S)ᵀ = CFC.sqrt S := by
    have := (Matrix.nonneg_iff_posSemidef.1 (CFC.sqrt_nonneg S)).isHermitian
    simpa [Matrix.IsHermitian] using this
  have hd : (CFC.sqrt S).det ≠ 0 := fun h => hS.det_pos.ne' (by rw [← h1, det_mul, h, zero_mul])
  rw [multivariateGaussian, map_affine_eq_withDensity hd]
  congr 1
  funext x
  rw [gaussianPdf_eq_normalDensity _ hd, h2, h1]

theorem continuous_normalDensity (S : Matrix ι ι ℝ) (m : EuclideanSpace ℝ ι) : Continuous fun x : EuclideanSpace ℝ ι => normalDensity S (x - m).ofLp := by
  unfold normalDensity
  refine continuous_const.mul (Real.continuous_exp.comp ?_)
  have h : Continuous fun x : EuclideanSpace ℝ ι => (x - m).ofLp := (PiLp.continuous_ofLp 2 _).comp (continuous_id.sub continuous_const)
  exact ((h.dotProduct (continuous_const.matrix_mulVec h)).neg).div_const 2

theorem gaussian_eq_withDensity_gaussian (m m' : EuclideanSpace ℝ ι) {S S' : Matrix ι ι ℝ} (hS : S.PosDef) (hS' : S'.PosDef) :
    multivariateGaussian m S = (multivariateGaussian m' S').withDensity fun x =>
      ENNReal.ofReal (normalDensity S (x - m).ofLp / normalDensity S' (x - m').ofLp) := by
  have c := continuous_normalDensity S m
  have c' := continuous_normalDensity S' m'
  have c2 : Continuous fun x : EuclideanSpace ℝ ι => normalDensity S (x - m).ofLp / normalDensity S' (x - m').ofLp :=
    c.div c' fun x => (normalDensity_pos hS' _).ne'
  rw [multivariateGaussian_eq_withDensity m' hS', ← withDensity_mul _ c'.measurable.ennreal_ofReal c2.measurable.ennreal_ofReal,
    multivariateGaussian_eq_withDensity m hS]
  congr 1
  funext x
  rw [Pi.mul_apply, ← ENNReal.ofReal_mul (normalDensity_pos hS' _).le, mul_div_cancel₀ _ (normalDensity_pos hS' _).ne']

theorem gaussian_ac_gaussian (m m' : EuclideanSpace ℝ ι) {S S' : Matrix ι ι ℝ} (hS : S.PosDef) (hS' : S'.PosDef) :
    multivariateGaussian m S ≪ multivariateGaussian m' S' :=
  gaussian_eq_withDensity_gaussian m m' hS hS' ▸ withDensity_absolutelyContinuous _ _

theorem llr_gaussian (m m' : EuclideanSpace ℝ ι) {S S' : Matrix ι ι ℝ} (hS : S.PosDef) (hS' : S'.PosDef) :
    llr (multivariateGaussian m S) (multivariateGaussian m' S') =ᵐ[multivariateGaussian m' S']
      fun x => Real.log (normalDensity S (x - m).ofLp) - Real.log (normalDensity S' (x - m').ofLp) := by
  have c2 : Continuous fun x : EuclideanSpace ℝ ι => normalDensity S (x - m).ofLp / normalDensity S' (x - m').ofLp :=
    (continuous_normalDensity S m).div (continuous_normalDensity S' m') fun x => (normalDensity_pos hS' _).ne'
  have h := Measure.rnDeriv_withDensity (multivariateGaussian m' S') c2.measurable.ennreal_ofReal
  rw [← gaussian_eq_withDensity_gaussian m m' hS hS'] at h
  filter_upwards [h] with x hx
  rw [llr, hx, ENNReal.toReal_ofReal (div_pos (normalDensity_pos hS _) (normalDensity_pos hS' _)).le,
    Real.log_div (normalDensity_pos hS _).ne' (normalDensity_pos hS' _).ne']

/-- The mean of the logarithm of a Gaussian density depends on the law only through its mean and covariance. -/
theorem integral_log_normalDensity {p : Measure (EuclideanSpace ℝ ι)} [IsProbabilityMeasure p] {m : EuclideanSpace ℝ ι} {S : Matrix ι ι ℝ} (hp : HasMoments p m S)
    (c : EuclideanSpace ℝ ι) {Q : Matrix ι ι ℝ} (hQ : Q.PosDef) :
    Integrable (fun x : EuclideanSpace ℝ ι => Real.log (normalDensity Q (x - c).ofLp)) p ∧
    ∫ x : EuclideanSpace ℝ ι, Real.log (normalDensity Q (x - c).ofLp) ∂p =
      -((m - c).ofLp ⬝ᵥ Q⁻¹ *ᵥ (m - c).ofLp + (Q⁻¹ * S).trace) / 2 - 1 / 2 * Real.log ((2 * Real.pi) • Q).det := by
  have hi : ∀ i, MemLp (fun x : EuclideanSpace ℝ ι => (x - c).ofLp i) 2 p := fun i => (hp.memLp_apply i).sub (memLp_const (c i))
  have hm : meanResidual p (fun _ => 1) (fun x : EuclideanSpace ℝ ι => (x - c).ofLp) = (m - c).ofLp := by
    funext i
    simp only [meanResidual, one_mul, WithLp.ofLp_sub, Pi.sub_apply]
    rw [integral_sub ((hp.memLp_apply i).integrable one_le_two) (integrable_const _), hp.mean]
    simp
  have hc : covResidual p (fun _ => 1) (fun x : EuclideanSpace ℝ ι => (x - c).ofLp) = S := by
    ext i j
    rw [covResidual, of_apply, ← hp.cov, covariance, hp.mean, hp.mean, hm]
    simp
  obtain ⟨h1, h2⟩ := integral_quadratic (ν := p) (ρ := fun _ => 1) (r := fun x : EuclideanSpace ℝ ι => (x - c).ofLp) Q⁻¹ (by simp)
    (integrable_const _) (fun i => by simpa using (hi i).integrable one_le_two)
    (fun i j => by simpa [Pi.mul_def] using (hi i).integrable_mul (hi j))
  rw [hm, hc] at h2
  simp only [one_mul] at h1 h2
  simp only [log_normalDensity hQ]
  have h3 : Integrable (fun x : EuclideanSpace ℝ ι => -((x - c).ofLp ⬝ᵥ Q⁻¹ *ᵥ (x - c).ofLp) / 2) p := h1.neg.div_const 2
  refine ⟨h3.sub (integrable_const _), ?_⟩
  rw [integral_sub h3 (integrable_const _), integral_div, integral_neg, h2]
  simp

/-- **The relative entropy of two Gaussians**, finite and in closed form. -/
theorem toReal_klDiv_gaussian (m m' : EuclideanSpace ℝ ι) {S S' : Matrix ι ι ℝ} (hS : S.PosDef) (hS' : S'.PosDef) :
    klDiv (multivariateGaussian m S) (multivariateGaussian m' S') ≠ ∞ ∧
    (klDiv (multivariateGaussian m S) (multivariateGaussian m' S')).toReal =
      1 / 2 * (Real.log S'.det - Real.log S.det - Fintype.card ι + (S'⁻¹ * S).trace + (m - m').ofLp ⬝ᵥ S'⁻¹ *ᵥ (m - m').ofLp) := by
  have hac := gaussian_ac_gaussian m m' hS hS'
  have hl : llr (multivariateGaussian m S) (multivariateGaussian m' S') =ᵐ[multivariateGaussian m S] _ := hac.ae_le (llr_gaussian m m' hS hS')
  have hM := hasMoments_gaussian m hS.posSemidef
  obtain ⟨a1, a2⟩ := integral_log_normalDensity hM m hS
  obtain ⟨b1, b2⟩ := integral_log_normalDensity hM m' hS'
  refine ⟨klDiv_ne_top hac ((a1.sub b1).congr hl.symm), ?_⟩
  rw [toReal_klDiv_of_measure_eq hac (by simp), integral_congr_ae hl, integral_sub a1 b1, a2, b2, det_smul, det_smul,
    Real.log_mul (by positivity) hS.det_pos.ne', Real.log_mul (by positivity) hS'.det_pos.ne',
    Matrix.nonsing_inv_mul _ (isUnit_iff_ne_zero.2 hS.det_pos.ne')]
  simp
  ring

theorem llr_add_of_ac {α : Type*} [MeasurableSpace α] {p N N' : Measure α} [IsFiniteMeasure p] [IsFiniteMeasure N] [IsFiniteMeasure N']
    (h : p ≪ N) (hac : N ≪ N') : llr p N' =ᵐ[p] fun x => llr p N x + llr N N' x := by
  have h' : p ≪ N' := h.trans hac
  have e1 := h'.ae_le (Measure.rnDeriv_mul_rnDeriv (κ := N') h)
  have e2 := Measure.rnDeriv_pos h
  have e3 := h.ae_le (Measure.rnDeriv_ne_top p N)
  have e4 := h.ae_le (Measure.rnDeriv_pos hac)
  have e5 := h'.ae_le (Measure.rnDeriv_ne_top N N')
  filter_upwards [e1, e2, e3, e4, e5] with x h1 h2 h3 h4 h5
  simp only [llr]
  rw [← h1, Pi.mul_apply, ENNReal.toReal_mul, Real.log_mul (ENNReal.toReal_pos h2.ne' h3).ne' (ENNReal.toReal_pos h4.ne' h5).ne']

/-- **The projection onto Gaussians** (the step `moment_match` of expectation propagation). For a law `p` with mean `m` and covariance `S`, the
relative entropy to any Gaussian is the one to `N(m, S)` plus the one from `N(m, S)`. So `N(m, S)` is the closest Gaussian. `p` need not
have a density; then both sides are infinite. -/
theorem klDiv_eq_add_of_hasMoments {p : Measure (EuclideanSpace ℝ ι)} [IsProbabilityMeasure p] {m : EuclideanSpace ℝ ι} {S : Matrix ι ι ℝ} (hp : HasMoments p m S)
    (hS : S.PosDef) (m' : EuclideanSpace ℝ ι) {S' : Matrix ι ι ℝ} (hS' : S'.PosDef) :
    klDiv p (multivariateGaussian m' S') =
      klDiv p (multivariateGaussian m S) + klDiv (multivariateGaussian m S) (multivariateGaussian m' S') := by
  set N := multivariateGaussian m S with hN
  set N' := multivariateGaussian m' S' with hN'
  have : IsProbabilityMeasure N := by rw [hN]; infer_instance
  have : IsProbabilityMeasure N' := by rw [hN']; infer_instance
  have hac : N ≪ N' := gaussian_ac_gaussian m m' hS hS'
  have hac' : N' ≪ N := gaussian_ac_gaussian m' m hS' hS
  by_cases h : p ≪ N
  swap
  · rw [klDiv_of_not_ac h, klDiv_of_not_ac fun h' => h (h'.trans hac'), top_add]
  have h' : p ≪ N' := h.trans hac
  have hM := hasMoments_gaussian m hS.posSemidef
  obtain ⟨a1, a2⟩ := integral_log_normalDensity hp m hS
  obtain ⟨b1, b2⟩ := integral_log_normalDensity hp m' hS'
  obtain ⟨c1, c2⟩ := integral_log_normalDensity hM m hS
  obtain ⟨d1, d2⟩ := integral_log_normalDensity hM m' hS'
  have hl := llr_gaussian m m' hS hS'
  have hl1 : llr N N' =ᵐ[p] _ := h'.ae_le hl
  have hl2 : llr N N' =ᵐ[N] _ := hac.ae_le hl
  have hlp : Integrable (llr N N') p := (a1.sub b1).congr hl1.symm
  have hlN : Integrable (llr N N') N := (c1.sub d1).congr hl2.symm
  have heq : ∫ x, llr N N' x ∂p = ∫ x, llr N N' x ∂N := by
    rw [integral_congr_ae hl1, integral_congr_ae hl2, integral_sub a1 b1, integral_sub c1 d1, a2, b2, c2, d2]
  have hsum : llr p N' =ᵐ[p] fun x => llr p N x + llr N N' x := llr_add_of_ac h hac
  by_cases hi : Integrable (llr p N) p
  swap
  · have : ¬ Integrable (llr p N') p := fun hc => hi (((hc.congr hsum).sub hlp).congr (.of_forall fun x => by simp))
    rw [klDiv_of_not_integrable hi, klDiv_of_not_integrable this, top_add]
  have hi' : Integrable (llr p N') p := (hi.add hlp).congr hsum.symm
  rw [← ENNReal.toReal_eq_toReal_iff' (klDiv_ne_top h' hi') (ENNReal.add_ne_top.2 ⟨klDiv_ne_top h hi, klDiv_ne_top hac hlN⟩),
    ENNReal.toReal_add (klDiv_ne_top h hi) (klDiv_ne_top hac hlN), toReal_klDiv_of_measure_eq h' (by simp [hN']),
    toReal_klDiv_of_measure_eq h (by simp [hN]), toReal_klDiv_of_measure_eq hac (by simp [hN, hN']), integral_congr_ae hsum,
    integral_add hi hlp, heq]

theorem klDiv_moment_match_le {p : Measure (EuclideanSpace ℝ ι)} [IsProbabilityMeasure p] {m : EuclideanSpace ℝ ι} {S : Matrix ι ι ℝ} (hp : HasMoments p m S)
    (hS : S.PosDef) (m' : EuclideanSpace ℝ ι) {S' : Matrix ι ι ℝ} (hS' : S'.PosDef) :
    klDiv p (multivariateGaussian m S) ≤ klDiv p (multivariateGaussian m' S') := by
  rw [klDiv_eq_add_of_hasMoments hp hS m' hS']; exact le_self_add

/-! ### Merging components -/

variable {κ γ δ : Type*} [Fintype κ] [Fintype γ] [Fintype δ]

/-- A mixture of Gaussians with weights `w`, means `m` and covariances `S`; the weights need not add up to 1. -/
noncomputable def gaussianMix (w : κ → ℝ) (m : κ → EuclideanSpace ℝ ι) (S : κ → Matrix ι ι ℝ) : Measure (EuclideanSpace ℝ ι) :=
  ∑ k, ENNReal.ofReal (w k) • multivariateGaussian (m k) (S k)

open Classical in
/-- The components `k` with `f k = g` are merged into the component `g`: it has their weight, their mean and their second moments. -/
structure IsMerge (f : κ → γ) (w : κ → ℝ) (m : κ → EuclideanSpace ℝ ι) (S : κ → Matrix ι ι ℝ) (w' : γ → ℝ) (m' : γ → EuclideanSpace ℝ ι) (S' : γ → Matrix ι ι ℝ) : Prop where
  weight : ∀ g, w' g = ∑ k with f k = g, w k
  mean : ∀ g i, w' g * m' g i = ∑ k with f k = g, w k * m k i
  moment : ∀ g i j, w' g * (S' g i j + m' g i * m' g j) = ∑ k with f k = g, w k * (S k i j + m k i * m k j)

/-- Runnalls' cost, `(∑ w' log det S' - ∑ w log det S) / 2`. -/
noncomputable def mergeCost (w : κ → ℝ) (S : κ → Matrix ι ι ℝ) (w' : γ → ℝ) (S' : γ → Matrix ι ι ℝ) : ℝ :=
  1 / 2 * (∑ g, w' g * Real.log (S' g).det - ∑ k, w k * Real.log (S k).det)

variable {f : κ → γ} {w : κ → ℝ} {m : κ → EuclideanSpace ℝ ι} {S : κ → Matrix ι ι ℝ} {w' : γ → ℝ} {m' : γ → EuclideanSpace ℝ ι} {S' : γ → Matrix ι ι ℝ}

omit [Fintype ι] [DecidableEq ι] [Fintype γ] in
open Classical in
/-- The second moments about the new mean add up to the new covariance. -/
theorem IsMerge.centred (h : IsMerge f w m S w' m' S') (g : γ) (i j : ι) :
    ∑ k with f k = g, w k * (S k i j + (m k i - m' g i) * (m k j - m' g j)) = w' g * S' g i j := by
  have e : ∀ k, w k * (S k i j + (m k i - m' g i) * (m k j - m' g j)) =
      w k * (S k i j + m k i * m k j) - w k * m k i * m' g j - w k * m k j * m' g i + w k * (m' g i * m' g j) := fun k => by ring
  simp only [e, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, ← h.weight, ← h.mean, ← h.moment]
  ring

omit [DecidableEq ι] [Fintype γ] in
open Classical in
theorem IsMerge.sum_trace (h : IsMerge f w m S w' m' S') (P : Matrix ι ι ℝ) (g : γ) :
    ∑ k with f k = g, w k * ((P * S k).trace + (m k - m' g).ofLp ⬝ᵥ P *ᵥ (m k - m' g).ofLp) = w' g * (P * S' g).trace := by
  have e : ∀ k, w k * ((P * S k).trace + (m k - m' g).ofLp ⬝ᵥ P *ᵥ (m k - m' g).ofLp) =
      ∑ i, ∑ j, P i j * (w k * (S k j i + (m k j - m' g j) * (m k i - m' g i))) := fun k => by
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, dotProduct, mulVec, ← Finset.sum_add_distrib, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by simp; ring
  simp only [e]
  rw [Finset.sum_comm]
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [← Finset.mul_sum, h.centred]
  ring

omit [DecidableEq ι] [Fintype γ] in
/-- The merged covariances are positive definite again. -/
theorem IsMerge.posDef (h : IsMerge f w m S w' m' S') (hf : Function.Surjective f) (hw : ∀ k, 0 < w k) (hS : ∀ k, (S k).PosDef) (g : γ) :
    (S' g).PosDef := by
  classical
  obtain ⟨k₀, hk₀⟩ := hf g
  have hne : ({k | f k = g} : Finset κ).Nonempty := ⟨k₀, by simpa using hk₀⟩
  have hw' : 0 < w' g := by rw [h.weight]; exact Finset.sum_pos (fun k _ => hw k) hne
  refine Matrix.PosDef.of_dotProduct_mulVec_pos ?_ fun x hx => ?_
  · ext i j
    have h1 := h.centred g i j
    have h2 := h.centred g j i
    have h3 : ∀ k, S k j i = S k i j := fun k => by simpa using (hS k).isHermitian.apply i j
    simp only [h3, mul_comm (m _ j - m' g j)] at h2
    rw [h1] at h2
    simpa using (mul_left_cancel₀ hw'.ne' h2).symm
  · have e : w' g * (star x ⬝ᵥ S' g *ᵥ x) = ∑ k with f k = g, w k * (star x ⬝ᵥ S k *ᵥ x + (∑ i, x i * (m k i - m' g i)) ^ 2) := by
      have e1 : ∀ k, w k * (star x ⬝ᵥ S k *ᵥ x + (∑ i, x i * (m k i - m' g i)) ^ 2) =
          ∑ i, ∑ j, x i * x j * (w k * (S k i j + (m k i - m' g i) * (m k j - m' g j))) := fun k => by
        rw [sq, Finset.sum_mul_sum]
        simp only [dotProduct, mulVec, Finset.mul_sum, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by simp; ring
      simp only [e1]
      rw [Finset.sum_comm]
      simp only [dotProduct, mulVec, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [← Finset.mul_sum, h.centred]
      simp; ring
    refine pos_of_mul_pos_right (a := w' g) ?_ hw'.le
    rw [e]
    exact Finset.sum_pos (fun k _ => mul_pos (hw k) (add_pos_of_pos_of_nonneg ((hS k).dotProduct_mulVec_pos hx) (sq_nonneg _))) hne

omit [Fintype ι] [DecidableEq ι] [Fintype δ] in
/-- **Merges compose**: merging merged components is one merge of the original ones. -/
theorem IsMerge.comp {f₂ : γ → δ} {w'' : δ → ℝ} {m'' : δ → EuclideanSpace ℝ ι} {S'' : δ → Matrix ι ι ℝ} (h : IsMerge f w m S w' m' S')
    (h₂ : IsMerge f₂ w' m' S' w'' m'' S'') : IsMerge (f₂ ∘ f) w m S w'' m'' S'' := by
  classical
  have e : ∀ (φ : κ → ℝ) (d : δ), ∑ g with f₂ g = d, ∑ k with f k = g, φ k = ∑ k with (f₂ ∘ f) k = d, φ k := fun φ d => by
    rw [← Finset.sum_fiberwise_of_maps_to (s := {k | (f₂ ∘ f) k = d}) (t := {g | f₂ g = d}) (g := f) (by simp)]
    refine Finset.sum_congr rfl fun g hg => Finset.sum_congr ?_ fun _ _ => rfl
    ext k
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Function.comp_apply] at hg ⊢
    exact ⟨fun hk => ⟨hk ▸ hg, hk⟩, fun hk => hk.2⟩
  constructor
  · intro d; rw [h₂.weight, ← e]; exact Finset.sum_congr (by congr) fun g _ => by rw [h.weight]
  · intro d i; rw [h₂.mean, ← e]; exact Finset.sum_congr (by congr) fun g _ => by rw [h.mean]
  · intro d i j; rw [h₂.moment, ← e]; exact Finset.sum_congr (by congr) fun g _ => by rw [h.moment]

/-- The costs of successive merges add up. -/
theorem mergeCost_add (w : κ → ℝ) (S : κ → Matrix ι ι ℝ) (w' : γ → ℝ) (S' : γ → Matrix ι ι ℝ) (w'' : δ → ℝ) (S'' : δ → Matrix ι ι ℝ) :
    mergeCost w S w' S' + mergeCost w' S' w'' S'' = mergeCost w S w'' S'' := by
  unfold mergeCost; ring

theorem IsMerge.gaussianMix_eq (h : IsMerge f w m S w' m' S') (hw : ∀ k, 0 ≤ w k) :
    gaussianMix w' m' S' = ∑ k, ENNReal.ofReal (w k) • multivariateGaussian (m' (f k)) (S' (f k)) := by
  classical
  rw [gaussianMix, ← Finset.sum_fiberwise (g := f) (f := fun k => ENNReal.ofReal (w k) • multivariateGaussian (m' (f k)) (S' (f k)))]
  refine Finset.sum_congr rfl fun g _ => ?_
  rw [h.weight, ENNReal.ofReal_sum_of_nonneg fun k _ => hw k, Finset.sum_smul]
  refine Finset.sum_congr (by congr) fun k hk => ?_
  rw [(Finset.mem_filter.1 hk).2]

/-- **Runnalls' bound.** The relative entropy of a Gaussian mixture to the one with merged components is at most the cost. The components
may be merged in any groups, and by `IsMerge.comp` and `mergeCost_add` the costs of successive merges may be added. -/
theorem klDiv_merge_le (h : IsMerge f w m S w' m' S') (hw : ∀ k, 0 ≤ w k) (hS : ∀ k, (S k).PosDef) (hS' : ∀ g, (S' g).PosDef) :
    klDiv (gaussianMix w m S) (gaussianMix w' m' S') ≤ ENNReal.ofReal (mergeCost w S w' S') := by
  classical
  have hk : ∀ k, klDiv (ENNReal.ofReal (w k) • multivariateGaussian (m k) (S k))
      (ENNReal.ofReal (w k) • multivariateGaussian (m' (f k)) (S' (f k))) =
      ENNReal.ofReal (w k * (klDiv (multivariateGaussian (m k) (S k)) (multivariateGaussian (m' (f k)) (S' (f k)))).toReal) := fun k => by
    have h1 := klDiv_smul_same (μ := multivariateGaussian (m k) (S k)) (ν := multivariateGaussian (m' (f k)) (S' (f k))) (w k).toNNReal
    rw [ENNReal.ofReal_mul (hw k), ENNReal.ofReal_toReal (toReal_klDiv_gaussian _ _ (hS k) (hS' _)).1]
    exact h1
  have : ∀ k, IsFiniteMeasure (ENNReal.ofReal (w k) • multivariateGaussian (m k) (S k)) := fun k =>
    Measure.smul_finite _ ENNReal.ofReal_ne_top
  have : ∀ k, IsFiniteMeasure (ENNReal.ofReal (w k) • multivariateGaussian (m' (f k)) (S' (f k))) := fun k =>
    Measure.smul_finite _ ENNReal.ofReal_ne_top
  rw [h.gaussianMix_eq hw]
  refine (klDiv_sum_le _ _ _).trans (le_of_eq ?_)
  simp only [hk]
  rw [← ENNReal.ofReal_sum_of_nonneg fun k _ => mul_nonneg (hw k) ENNReal.toReal_nonneg]
  congr 1
  simp only [fun k => (toReal_klDiv_gaussian (m k) (m' (f k)) (hS k) (hS' (f k))).2]
  have e : ∀ k, w k * (1 / 2 * (Real.log (S' (f k)).det - Real.log (S k).det - Fintype.card ι + ((S' (f k))⁻¹ * S k).trace +
      (m k - m' (f k)).ofLp ⬝ᵥ (S' (f k))⁻¹ *ᵥ (m k - m' (f k)).ofLp)) =
      1 / 2 * (w k * (Real.log (S' (f k)).det - Fintype.card ι) + w k * (((S' (f k))⁻¹ * S k).trace +
        (m k - m' (f k)).ofLp ⬝ᵥ (S' (f k))⁻¹ *ᵥ (m k - m' (f k)).ofLp)) - 1 / 2 * (w k * Real.log (S k).det) := fun k => by ring
  simp only [e]
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, mergeCost, mul_sub, ← Finset.sum_fiberwise (g := f)]
  congr 2
  refine Finset.sum_congr rfl fun g _ => ?_
  have e2 : ∀ k ∈ ({k | f k = g} : Finset κ), w k * (Real.log (S' (f k)).det - Fintype.card ι) + w k * (((S' (f k))⁻¹ * S k).trace +
        (m k - m' (f k)).ofLp ⬝ᵥ (S' (f k))⁻¹ *ᵥ (m k - m' (f k)).ofLp) =
      w k * (Real.log (S' g).det - Fintype.card ι) + w k * (((S' g)⁻¹ * S k).trace + (m k - m' g).ofLp ⬝ᵥ (S' g)⁻¹ *ᵥ (m k - m' g).ofLp) :=
    fun k hk => by rw [(Finset.mem_filter.1 hk).2]
  have h3 := h.sum_trace (S' g)⁻¹ g
  have h4 := h.weight g
  rw [Matrix.nonsing_inv_mul _ (isUnit_iff_ne_zero.2 (hS' g).det_pos.ne'), Matrix.trace_one] at h3
  rw [Finset.sum_congr rfl e2, Finset.sum_add_distrib, ← Finset.sum_mul]
  convert congrArg₂ (fun a b => a * (Real.log (S' g).det - Fintype.card ι) + b) h4.symm h3 using 1
  ring
omit [DecidableEq ι] in
theorem HasMoments.integral_mul {p : Measure (EuclideanSpace ℝ ι)} [IsProbabilityMeasure p] {m : EuclideanSpace ℝ ι} {S : Matrix ι ι ℝ} (h : HasMoments p m S) (i j : ι) :
    Integrable (fun x : EuclideanSpace ℝ ι => x i * x j) p ∧ ∫ x : EuclideanSpace ℝ ι, x i * x j ∂p = S i j + m i * m j := by
  refine ⟨(h.memLp_apply i).integrable_mul (h.memLp_apply j), ?_⟩
  have := covariance_eq_sub (h.memLp_apply i) (h.memLp_apply j)
  rw [h.cov, h.mean, h.mean] at this
  simp only [Pi.mul_apply] at this
  linarith

theorem integral_gaussianMix {φ : EuclideanSpace ℝ ι → ℝ} (hw : ∀ k, 0 ≤ w k) (hφ : ∀ k, Integrable φ (multivariateGaussian (m k) (S k))) :
    ∫ x, φ x ∂gaussianMix w m S = ∑ k, w k * ∫ x, φ x ∂multivariateGaussian (m k) (S k) := by
  rw [gaussianMix, integral_finsetSum_measure fun k _ => (hφ k).smul_measure ENNReal.ofReal_ne_top]
  exact Finset.sum_congr rfl fun k _ => by rw [integral_smul_measure, ENNReal.toReal_ofReal (hw k), smul_eq_mul]

/-- A merge keeps the mean of the whole mixture. -/
theorem integral_merge (h : IsMerge f w m S w' m' S') (hw : ∀ k, 0 ≤ w k) (hS : ∀ k, (S k).PosDef) (hS' : ∀ g, (S' g).PosDef) (i : ι) :
    ∫ x : EuclideanSpace ℝ ι, x i ∂gaussianMix w' m' S' = ∫ x : EuclideanSpace ℝ ι, x i ∂gaussianMix w m S := by
  classical
  have M := fun k => hasMoments_gaussian (m k) (hS k).posSemidef
  have M' := fun g => hasMoments_gaussian (m' g) (hS' g).posSemidef
  have hw' : ∀ g, 0 ≤ w' g := fun g => by rw [h.weight]; exact Finset.sum_nonneg fun k _ => hw k
  rw [integral_gaussianMix hw fun k => ((M k).memLp_apply i).integrable one_le_two,
    integral_gaussianMix hw' fun k => ((M' k).memLp_apply i).integrable one_le_two]
  simp only [fun k => (M k).mean i, fun g => (M' g).mean i, h.mean]
  rw [← Finset.sum_fiberwise (g := f)]

/-- A merge keeps the second moments of the whole mixture, so with `integral_merge` its covariance. -/
theorem integral_merge_mul (h : IsMerge f w m S w' m' S') (hw : ∀ k, 0 ≤ w k) (hS : ∀ k, (S k).PosDef) (hS' : ∀ g, (S' g).PosDef) (i j : ι) :
    ∫ x : EuclideanSpace ℝ ι, x i * x j ∂gaussianMix w' m' S' = ∫ x : EuclideanSpace ℝ ι, x i * x j ∂gaussianMix w m S := by
  classical
  have M := fun k => (hasMoments_gaussian (m k) (hS k).posSemidef).integral_mul i j
  have M' := fun g => (hasMoments_gaussian (m' g) (hS' g).posSemidef).integral_mul i j
  have hw' : ∀ g, 0 ≤ w' g := fun g => by rw [h.weight]; exact Finset.sum_nonneg fun k _ => hw k
  rw [integral_gaussianMix hw fun k => (M k).1, integral_gaussianMix hw' fun k => (M' k).1]
  simp only [fun k => (M k).2, fun g => (M' g).2, h.moment]
  rw [← Finset.sum_fiberwise (g := f)]

/-! ### The merge of one pair, as in the code -/

section Pair

variable [DecidableEq κ] {a b : κ}

/-- Component `b` goes into component `a`, the others stay. -/
def mergeInto (hab : a ≠ b) (k : κ) : {k // k ≠ b} := if h : k = b then ⟨a, hab⟩ else ⟨k, h⟩

/-- The mean of the pair. -/
noncomputable def pairMean (w : κ → ℝ) (m : κ → EuclideanSpace ℝ ι) (a b : κ) : EuclideanSpace ℝ ι := (w a + w b)⁻¹ • (w a • m a + w b • m b)

/-- The covariance of the pair, as `reduce_mixture` computes it. -/
noncomputable def pairCov (w : κ → ℝ) (m : κ → EuclideanSpace ℝ ι) (S : κ → Matrix ι ι ℝ) (a b : κ) : Matrix ι ι ℝ :=
  let d := fun k => (m k - pairMean w m a b).ofLp
  (w a + w b)⁻¹ • (w a • (S a + vecMulVec (d a) (d a)) + w b • (S b + vecMulVec (d b) (d b)))

omit [Fintype ι] [DecidableEq ι] in
/-- The code's formulas are a merge in the sense of `IsMerge`. -/
theorem isMerge_pair (hab : a ≠ b) (hw : 0 < w a + w b) :
    IsMerge (mergeInto hab) w m S (fun g => if g.1 = a then w a + w b else w g) (fun g => if g.1 = a then pairMean w m a b else m g)
      (fun g => if g.1 = a then pairCov w m S a b else S g) := by
  have e : ∀ (φ : κ → ℝ) (g : {k // k ≠ b}) [DecidablePred fun k => mergeInto hab k = g],
      ∑ k with mergeInto hab k = g, φ k = if g.1 = a then φ a + φ b else φ g := fun φ g _ => by
    by_cases hg : g.1 = a
    · have : ({k | mergeInto hab k = g} : Finset κ) = {a, b} := by
        ext k
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, Finset.mem_singleton, mergeInto, Subtype.ext_iff, hg]
        by_cases hk : k = b <;> simp [hk]
      rw [this, Finset.sum_pair hab, ite_eq_left hg]
    · have : ({k | mergeInto hab k = g} : Finset κ) = {g.1} := by
        ext k
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton, mergeInto, Subtype.ext_iff]
        by_cases hk : k = b
        · simp only [hk, dite_true]; exact ⟨fun h => absurd h.symm hg, fun h => absurd h.symm g.2⟩
        · simp [hk]
      rw [this, Finset.sum_singleton, ite_eq_right hg]
  have hc : (w a + w b) * (w a + w b)⁻¹ = 1 := mul_inv_cancel₀ hw.ne'
  have hm : ∀ i, (w a + w b) * pairMean w m a b i = w a * m a i + w b * m b i := fun i => by
    simp only [pairMean, WithLp.ofLp_smul, WithLp.ofLp_add, Pi.smul_apply, Pi.add_apply, smul_eq_mul]
    linear_combination (w a * m a i + w b * m b i) * hc
  constructor
  · intro g; rw [e]
  · intro g i; rw [e]; split_ifs
    · exact hm i
    · rfl
  · intro g i j; rw [e]; split_ifs
    · have h1 : (w a + w b) * pairCov w m S a b i j =
          w a * (S a i j + (m a i - pairMean w m a b i) * (m a j - pairMean w m a b j)) +
          w b * (S b i j + (m b i - pairMean w m a b i) * (m b j - pairMean w m a b j)) := by
        simp only [pairCov, vecMulVec_apply, Matrix.smul_apply, Matrix.add_apply, smul_eq_mul, WithLp.ofLp_sub, Pi.sub_apply]
        linear_combination (w a * (S a i j + (m a i - pairMean w m a b i) * (m a j - pairMean w m a b j)) +
          w b * (S b i j + (m b i - pairMean w m a b i) * (m b j - pairMean w m a b j))) * hc
      have h2 := hm i
      have h3 := hm j
      rw [mul_add, h1]
      linear_combination pairMean w m a b j * h2 + pairMean w m a b i * h3
    · rfl

/-- The cost of a pair is the expression in the code. -/
theorem mergeCost_pair (hab : a ≠ b) :
    mergeCost w S (fun g : {k // k ≠ b} => if g.1 = a then w a + w b else w g) (fun g => if g.1 = a then pairCov w m S a b else S g) =
      1 / 2 * ((w a + w b) * Real.log (pairCov w m S a b).det - w a * Real.log (S a).det - w b * Real.log (S b).det) := by
  have h1 : ∑ g : {k // k ≠ b}, (if g.1 = a then w a + w b else w g) * Real.log (if g.1 = a then pairCov w m S a b else S g).det =
      (w a + w b) * Real.log (pairCov w m S a b).det - w a * Real.log (S a).det + ∑ g : {k // k ≠ b}, w g * Real.log (S g).det := by
    rw [← sub_eq_iff_eq_add, ← Finset.sum_sub_distrib, Finset.sum_eq_single ⟨a, hab⟩]
    · simp
    · intro g _ hg
      have : g.1 ≠ a := fun h => hg (Subtype.ext h)
      simp [this]
    · simp
  have h2 : ∑ k, w k * Real.log (S k).det = w b * Real.log (S b).det + ∑ g : {k // k ≠ b}, w g * Real.log (S g).det := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ b)]
    congr 1
    exact (Finset.sum_subtype _ (by simp) fun k => w k * Real.log (S k).det)
  rw [mergeCost, h1, h2]
  ring

/-- **Runnalls' bound for one step of `reduce_mixture`**, with the cost as the code computes it. The other components of the mixture do not
enter the bound. -/
theorem klDiv_merge_pair_le (hab : a ≠ b) (hw : ∀ k, 0 < w k) (hS : ∀ k, (S k).PosDef) :
    klDiv (gaussianMix w m S) (gaussianMix (fun g : {k // k ≠ b} => if g.1 = a then w a + w b else w g)
        (fun g => if g.1 = a then pairMean w m a b else m g) (fun g => if g.1 = a then pairCov w m S a b else S g)) ≤
      ENNReal.ofReal (1 / 2 * ((w a + w b) * Real.log (pairCov w m S a b).det - w a * Real.log (S a).det - w b * Real.log (S b).det)) := by
  have h := isMerge_pair (m := m) (S := S) hab (add_pos (hw a) (hw b))
  have hf : Function.Surjective (mergeInto hab) := fun g => ⟨g.1, by simp [mergeInto, g.2]⟩
  rw [← mergeCost_pair (m := m) (S := S) hab]
  exact klDiv_merge_le h (fun k => (hw k).le) hS (h.posDef hf hw hS)

end Pair

end Gaussians

/-! ### Dropping components -/

/-- **Pruning.** Split a probability law into a kept part `μ` and a dropped part `ν`. After dropping `ν` and renormalising no probability has
changed by more than the dropped mass. -/
theorem abs_prune_sub_le {α : Type*} [MeasurableSpace α] (μ ν : Measure α) [IsFiniteMeasure μ] [IsFiniteMeasure ν]
    (h1 : (μ + ν).real Set.univ = 1) (h0 : 0 < μ.real Set.univ) (B : Set α) :
    |((μ Set.univ)⁻¹ • μ).real B - (μ + ν).real B| ≤ ν.real Set.univ := by
  have e : ((μ Set.univ)⁻¹ • μ).real B = (μ.real Set.univ)⁻¹ * μ.real B := by simp [measureReal_def]
  have a1 : (μ + ν).real B = μ.real B + ν.real B := measureReal_add_apply
  have a2 : (μ + ν).real Set.univ = μ.real Set.univ + ν.real Set.univ := measureReal_add_apply
  have b1 : μ.real B ≤ μ.real Set.univ := measureReal_mono (Set.subset_univ _)
  have b2 : ν.real B ≤ ν.real Set.univ := measureReal_mono (Set.subset_univ _)
  have c1 : 0 ≤ μ.real B := measureReal_nonneg
  have c2 : 0 ≤ ν.real B := measureReal_nonneg
  rw [e, a1]
  rw [a2] at h1
  set M := μ.real Set.univ
  set x := M⁻¹ * μ.real B with hx
  have d1 : M * x = μ.real B := by rw [hx, mul_inv_cancel_left₀ h0.ne']
  have d2 : 0 ≤ x := mul_nonneg (inv_nonneg.2 h0.le) c1
  have d3 : x ≤ 1 := by rw [hx, inv_mul_le_iff₀ h0]; linarith
  have d4 : ν.real Set.univ = 1 - M := by linarith
  rw [d4, abs_le]
  rw [d4] at b2
  constructor <;> nlinarith

/-- **Pruning moves the mean** by the dropped weight times the distance between the mean of the dropped part `ν` and the mean of the kept part `μ`. -/
theorem integral_prune_sub {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [MeasurableSpace E] {μ ν : Measure E} {r : ℝ} (h0 : 0 ≤ r) (h1 : r ≤ 1)
    (hμ : Integrable id μ) (hν : Integrable id ν) :
    ∫ x, x ∂μ - ∫ x, x ∂(ENNReal.ofReal (1 - r) • μ + ENNReal.ofReal r • ν) = r • (∫ x, x ∂μ - ∫ x, x ∂ν) := by
  have a1 : Integrable (fun x : E => x) (ENNReal.ofReal (1 - r) • μ) := hμ.smul_measure ENNReal.ofReal_ne_top
  have a2 : Integrable (fun x : E => x) (ENNReal.ofReal r • ν) := hν.smul_measure ENNReal.ofReal_ne_top
  rw [integral_add_measure a1 a2, integral_smul_measure, integral_smul_measure, ENNReal.toReal_ofReal (by linarith), ENNReal.toReal_ofReal h0]
  module

/-- **The mean can move by any amount,** however small the dropped weight `r`: here both components have the variance 1. -/
theorem exists_prune_mean {r : ℝ} (h0 : 0 < r) (h1 : r ≤ 1) (m M : ℝ) :
    ∃ m', ∫ x, x ∂gaussianReal m 1 - ∫ x, x ∂(ENNReal.ofReal (1 - r) • gaussianReal m 1 + ENNReal.ofReal r • gaussianReal m' 1) = M := by
  refine ⟨m - M / r, ?_⟩
  have hi : ∀ m : ℝ, Integrable id (gaussianReal m 1) := fun m => (memLp_id_gaussianReal 1).integrable le_rfl
  rw [integral_prune_sub h0.le h1 (hi _) (hi _), integral_id_gaussianReal, integral_id_gaussianReal, smul_eq_mul]
  field_simp
  ring

end Lenticulum
