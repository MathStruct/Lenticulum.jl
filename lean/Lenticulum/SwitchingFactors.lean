import Lenticulum.GaussianSites

/-!
# Switching constraint factors

`vault/Structure and Regimes/Switching Constraint Factors.md`, §1, §4 and §5. The factor has continuous
channels, together the vector `x`, a discrete channel `k`, and the potential `w k · N(A k x - b k; 0, Q k)`.

* `isGaussianMixture_graph`: a graph of such factors has a finite Gaussian mixture as joint, one component for
  each configuration of the outcomes; `gaussianMixture_eq_switching`: every mixture of Gaussians with
  nonsingular covariances is one factor.
* `isSiteSum_message`, `isSiteSum_forall_message_iff`: when the messages stay finite sums of sites.
* `freeEnergy_switching`: the local free energy in closed form; `freeEnergy_eq_kl`: when it is a divergence.
* `switching_normalisable_iff`: the potential has finite mass exactly when `A` is injective on **all** continuous
  channels together.
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal MatrixOrder

namespace Lenticulum

/-! ### The factor -/

section Factor

variable {ι : Type} [Fintype ι] [DecidableEq ι]

/-- The density of `N(0, Q)` at `r`. -/
noncomputable def normalDensity (Q : Matrix ι ι ℝ) (r : ι → ℝ) : ℝ :=
  (√((2 * Real.pi) • Q).det)⁻¹ * Real.exp (-(r ⬝ᵥ Q⁻¹ *ᵥ r) / 2)

theorem det_two_pi_smul_pos {Q : Matrix ι ι ℝ} (hQ : Q.PosDef) : 0 < ((2 * Real.pi) • Q).det := by
  rw [det_smul]; exact mul_pos (by positivity) hQ.det_pos

theorem normalDensity_pos {Q : Matrix ι ι ℝ} (hQ : Q.PosDef) (r : ι → ℝ) : 0 < normalDensity Q r :=
  mul_pos (inv_pos.2 (Real.sqrt_pos.2 (det_two_pi_smul_pos hQ))) (Real.exp_pos _)

theorem log_normalDensity {Q : Matrix ι ι ℝ} (hQ : Q.PosDef) (r : ι → ℝ) :
    Real.log (normalDensity Q r) = -(r ⬝ᵥ Q⁻¹ *ᵥ r) / 2 - 1 / 2 * Real.log ((2 * Real.pi) • Q).det := by
  have h := Real.sqrt_pos.2 (det_two_pi_smul_pos hQ)
  rw [normalDensity, Real.log_mul (inv_pos.2 h).ne' (Real.exp_pos _).ne', Real.log_exp, Real.log_inv,
    Real.log_sqrt (det_two_pi_smul_pos hQ).le]
  ring

/-- The density of `N(m, A Aᵀ)` in the two forms used here. -/
theorem gaussianPdf_eq_normalDensity (m : EuclideanSpace ℝ ι) {A : Matrix ι ι ℝ} (hA : A.det ≠ 0)
    (x : EuclideanSpace ℝ ι) : gaussianPdf m A x = normalDensity (A * Aᵀ) (x - m).ofLp := by
  have hu : IsUnit A := (Matrix.isUnit_iff_isUnit_det A).2 (isUnit_iff_ne_zero.2 hA)
  have hP : (A * Aᵀ).PosDef := by
    have := Matrix.PosDef.mul_conjTranspose_self A (Matrix.vecMul_injective_of_isUnit hu)
    simpa using this
  have h1 : ‖toEuclideanCLM (𝕜 := ℝ) A⁻¹ (x - m)‖ ^ 2 = (x - m).ofLp ⬝ᵥ (A * Aᵀ)⁻¹ *ᵥ (x - m).ofLp := by
    rw [EuclideanSpace.real_norm_sq_eq, Matrix.mul_inv_rev, ← Matrix.mulVec_mulVec, ← Matrix.transpose_nonsing_inv,
      Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]
    simp [dotProduct, sq, Matrix.ofLp_toEuclideanCLM, Matrix.mulVec_sub]
  have h2 : Real.log ((2 * Real.pi) • (A * Aᵀ)).det =
      Fintype.card ι * Real.log (2 * Real.pi) + 2 * Real.log |A.det| := by
    rw [det_smul, det_mul, det_transpose, ← abs_mul_abs_self A.det,
      Real.log_mul (by positivity) (mul_self_ne_zero.2 (abs_ne_zero.2 hA)), Real.log_pow,
      Real.log_mul (abs_ne_zero.2 hA) (abs_ne_zero.2 hA)]
    ring
  rw [← Real.exp_log (gaussianPdf_pos hA x), ← Real.exp_log (normalDensity_pos hP _), log_gaussianPdf hA,
    log_normalDensity hP, h1, h2]
  congr 1
  ring

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The potential of a switching constraint factor (general form) at the outcome `k`, with `x` all continuous
channels together: `w k · N(A k x - b k; 0, Q k)`. For one outcome it is the linear constraint. -/
noncomputable def switchingFactor {κ : Type*} (w : κ → ℝ) (A : κ → E →ₗ[ℝ] ι → ℝ) (b : κ → ι → ℝ)
    (Q : κ → Matrix ι ι ℝ) (k : κ) (x : E) : ℝ≥0∞ :=
  ENNReal.ofReal (w k * normalDensity (Q k) (A k x - b k))

theorem exists_switchingFactor_eq_site {κ : Type*} {w : κ → ℝ} (A : κ → E →ₗ[ℝ] ι → ℝ) (b : κ → ι → ℝ)
    (Q : κ → Matrix ι ι ℝ) {k : κ} (hw : 0 < w k) (hQ : (Q k).PosDef) :
    ∃ (q : QuadraticForm ℝ (ι → ℝ)) (ℓ : E →ₗ[ℝ] ℝ) (c : ℝ), q.PosDef ∧
      switchingFactor w A b Q k = site (q.comp (A k)) ℓ c := by
  let q : QuadraticForm ℝ (ι → ℝ) := 
    (1 / 2 : ℝ) • LinearMap.BilinMap.toQuadraticMap (Matrix.toLinearMap₂' ℝ (Q k)⁻¹)
  have hq : ∀ r, q r = (r ⬝ᵥ (Q k)⁻¹ *ᵥ r) / 2 := fun r => by
    simp [q, Matrix.toLinearMap₂'_apply']
    ring
  let a : E →ᵃ[ℝ] ι → ℝ := (A k).toAffineMap + AffineMap.const ℝ E (-b k)
  obtain ⟨ℓ, c, h⟩ := exists_site_comp_affine q 0 (1 / 2 * Real.log ((2 * Real.pi) • Q k).det - Real.log (w k)) a
  refine ⟨q, ℓ, c, fun r hr => ?_, ?_⟩
  · rw [hq]
    have := hQ.inv.dotProduct_mulVec_pos hr
    simp at this
    linarith
  · have ha : (A k : E →ₗ[ℝ] ι → ℝ) = a.linear := by simp [a]
    rw [ha, ← h]
    funext x
    have hx : a x = A k x - b k := by simp [a, sub_eq_add_neg]
    rw [switchingFactor, site, hx, hq, ← Real.exp_log (mul_pos hw (normalDensity_pos hQ _)),
      Real.log_mul hw.ne' (normalDensity_pos hQ _).ne', log_normalDensity hQ]
    congr 2
    simp
    ring

theorem isSite_switchingFactor {κ : Type*} {w : κ → ℝ} (A : κ → E →ₗ[ℝ] ι → ℝ) (b : κ → ι → ℝ)
    (Q : κ → Matrix ι ι ℝ) {k : κ} (hw : 0 < w k) (hQ : (Q k).PosDef) : IsSite (switchingFactor w A b Q k) := by
  obtain ⟨q, ℓ, c, -, h⟩ := exists_switchingFactor_eq_site A b Q hw hQ
  exact ⟨_, _, _, h⟩

variable [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E]

/-- **When the potential is normalisable**: exactly when no direction of the joint space of the continuous
channels is invisible to the constraint. With two or more channels as wide as the constraint this never holds,
even if the matrix of every single channel is invertible. -/
theorem switching_normalisable_iff (μ : Measure E) [μ.IsAddHaarMeasure] {κ : Type*} {w : κ → ℝ}
    (A : κ → E →ₗ[ℝ] ι → ℝ) (b : κ → ι → ℝ) (Q : κ → Matrix ι ι ℝ) {k : κ} (hw : 0 < w k) (hQ : (Q k).PosDef) :
    ∫⁻ x, switchingFactor w A b Q k x ∂μ ≠ ⊤ ↔ Function.Injective (A k) := by
  obtain ⟨q, ℓ, c, hq, h⟩ := exists_switchingFactor_eq_site A b Q hw hQ
  rw [h, lintegral_site_ne_top_iff, ← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
  constructor
  · intro hp x hx
    by_contra h0
    have := hp x h0
    rw [QuadraticMap.comp_apply, hx, QuadraticMap.map_zero] at this
    exact lt_irrefl _ this
  · intro hA x hx
    exact hq _ fun h0 => hx (hA x h0)

end Factor

/-! ### Composition gives finite mixtures -/

section Mixtures

variable {E S : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [MeasurableSpace E] [BorelSpace E]
  [NormedAddCommGroup S] [NormedSpace ℝ S] [FiniteDimensional ℝ S] [MeasurableSpace S] [BorelSpace S]

/-- `ν` is a mixture of Gaussian laws, possibly degenerate, with one component for each `c : C`; weights may be
`0`, so it has at most as many components as `C` has elements. -/
def IsGaussianMixture (C : Type*) [Fintype C] (ν : Measure E) : Prop :=
  ∃ (w : C → ℝ≥0∞) (γ : C → Measure E), ∑ c, w c = 1 ∧ (∀ c, IsGaussian (γ c)) ∧ ν = ∑ c, w c • γ c

theorem jointMeasure_weighted_sum [FiniteDimensional ℝ E] (μ : Measure S) (a : S →ᵃ[ℝ] E) {C : Type*} [Fintype C]
    (W : C → ℝ≥0∞) {g : C → E → ℝ≥0∞} (hg : ∀ c, Measurable (g c)) :
    jointMeasure μ a (fun x => ∑ c, W c * g c x) = ∑ c, W c • jointMeasure μ a (g c) := by
  have ham : Measurable a := measurable_affineMap a
  refine Measure.ext_of_lintegral _ fun φ hφ => ?_
  have hm : ∀ c, Measurable fun s => g c (a s) := fun c => (hg c).comp ham
  have h1 : ∀ f : E → ℝ≥0∞, Measurable f → ∫⁻ x, φ x ∂jointMeasure μ a f = ∫⁻ s, f (a s) * φ (a s) ∂μ := fun f hf => by
    rw [jointMeasure, lintegral_map hφ ham]
    exact lintegral_withDensity_eq_lintegral_mul μ (hf.comp ham) (hφ.comp ham)
  rw [h1 _ (Finset.measurable_fun_sum _ fun c _ => (hg c).const_mul _), lintegral_finsetSum_measure]
  simp only [lintegral_smul_measure, h1 _ (hg _), Finset.sum_mul, smul_eq_mul]
  have h2 := lintegral_finsetSum (μ := μ) Finset.univ (f := fun c s => W c * g c (a s) * φ (a s)) fun c _ =>
    ((hm c).const_mul _).mul (hφ.comp ham)
  rw [h2]
  refine Finset.sum_congr rfl fun c _ => ?_
  refine (lintegral_congr fun s => mul_assoc _ _ _).trans ?_
  exact lintegral_const_mul (W c) ((hm c).mul (hφ.comp ham))

/-- **A graph of switching factors is a finite Gaussian mixture.** The factor `l` has the outcomes `κ l` and, at the
outcome `k`, the site `φ l k` in the joint variable; `χ` are the linear-Gaussian factors and priors. `W` is any
table of weights for the configurations of outcomes, so the outcomes may have priors and discrete
factors among them. If the total mass is finite and not zero, the joint of the continuous variables is a mixture
with at most one component for each configuration, `∏ l, card (κ l)` of them. -/
theorem isGaussianMixture_graph [FiniteDimensional ℝ E] (μ : Measure S) [μ.IsAddHaarMeasure] (a : S →ᵃ[ℝ] E)
    {Λ α : Type*} [Fintype Λ] [DecidableEq Λ] [Fintype α] {κ : Λ → Type*} [∀ l, Fintype (κ l)]
    {φ : ∀ l, κ l → E → ℝ≥0∞} (hφ : ∀ l k, IsSite (φ l k)) {χ : α → E → ℝ≥0∞} (hχ : ∀ j, IsSite (χ j))
    {W : (∀ l, κ l) → ℝ≥0∞}
    (h0 : jointMeasure μ a (fun x => ∑ k, W k * ((∏ l, φ l (k l) x) * ∏ j, χ j x)) Set.univ ≠ 0)
    (ht : jointMeasure μ a (fun x => ∑ k, W k * ((∏ l, φ l (k l) x) * ∏ j, χ j x)) Set.univ ≠ ⊤) :
    IsGaussianMixture (∀ l, κ l)
      (normalise (jointMeasure μ a fun x => ∑ k, W k * ((∏ l, φ l (k l) x) * ∏ j, χ j x))) := by
  have hs : ∀ k : ∀ l, κ l, IsSite fun x => (∏ l, φ l (k l) x) * ∏ j, χ j x := fun k =>
    (isSite_prod _ fun l => hφ l (k l)).mul (isSite_prod _ hχ)
  rw [jointMeasure_weighted_sum μ a W fun k => (hs k).measurable] at h0 ht ⊢
  set J := fun k : ∀ l, κ l => jointMeasure μ a fun x => (∏ l, φ l (k l) x) * ∏ j, χ j x
  have hc : ∀ k, ∃ (r : ℝ≥0∞) (γ : Measure E), IsGaussian γ ∧ W k • J k = r • γ := fun k => by
    by_cases hk : W k = 0
    · exact ⟨0, Measure.dirac 0, inferInstance, by simp [hk]⟩
    have hfin : J k Set.univ ≠ ⊤ := fun htop => ht <| by
      rw [sum_apply]
      refine ENNReal.sum_eq_top.2 ⟨k, Finset.mem_univ k, ?_⟩
      change W k * J k Set.univ = ⊤
      rw [htop, ENNReal.mul_top hk]
    obtain ⟨r, γ, -, -, hγ, h⟩ := exists_isGaussian_jointMeasure μ a (hs k) hfin
    exact ⟨W k * r, γ, hγ, by rw [← smul_smul]; exact congrArg _ h⟩
  choose r γ hγ hr using hc
  have hsum : ∑ k, W k • J k = ∑ k, r k • γ k := Finset.sum_congr rfl fun k _ => hr k
  rw [hsum] at h0 ht ⊢
  have hmass : (∑ k, r k • γ k) Set.univ = ∑ k, r k := by
    rw [sum_apply]
    exact Finset.sum_congr rfl fun k _ => by simp
  rw [hmass] at h0 ht
  refine ⟨fun k => (∑ k, r k)⁻¹ * r k, γ, ?_, hγ, ?_⟩
  · rw [← Finset.mul_sum, ENNReal.inv_mul_cancel h0 ht]
  · rw [normalise, hmass, Finset.smul_sum]
    exact Finset.sum_congr rfl fun k _ => smul_smul _ _ _

/-- **Every finite mixture of Gaussians with nonsingular covariances is one switching factor** (general form):
the constraint `x = m k` with the covariance `S k`. A component on a proper subspace has no density and is not
of this form. -/
theorem gaussianMixture_eq_switching {ι : Type} [Fintype ι] [DecidableEq ι] {κ : Type*} [Fintype κ] {w : κ → ℝ}
    (hw : ∀ k, 0 ≤ w k) (m : κ → EuclideanSpace ℝ ι) {S : κ → Matrix ι ι ℝ} (hS : ∀ k, (S k).PosDef) :
    ∑ k, ENNReal.ofReal (w k) • multivariateGaussian (m k) (S k) =
      (volume : Measure (EuclideanSpace ℝ ι)).withDensity fun x =>
        ∑ k, switchingFactor w (fun _ => (WithLp.linearEquiv 2 ℝ (ι → ℝ)).toLinearMap) (fun k => (m k).ofLp) S k x := by
  have hd : ∀ k, (CFC.sqrt (S k)).det ≠ 0 ∧ CFC.sqrt (S k) * (CFC.sqrt (S k))ᵀ = S k := fun k => by
    have h0 : 0 ≤ S k := Matrix.nonneg_iff_posSemidef.2 (hS k).posSemidef
    have h1 : CFC.sqrt (S k) * CFC.sqrt (S k) = S k := CFC.sqrt_mul_sqrt_self _ h0
    have h2 : (CFC.sqrt (S k))ᵀ = CFC.sqrt (S k) := by
      have := (Matrix.nonneg_iff_posSemidef.1 (CFC.sqrt_nonneg (S k))).isHermitian
      simpa [Matrix.IsHermitian] using this
    refine ⟨fun h => (hS k).det_pos.ne' ?_, by rw [h2, h1]⟩
    rw [← h1, det_mul, h, zero_mul]
  have hc : ∀ k, multivariateGaussian (m k) (S k) =
      volume.withDensity fun x => ENNReal.ofReal (normalDensity (S k) (x - m k).ofLp) := fun k => by
    rw [multivariateGaussian, map_affine_eq_withDensity (hd k).1]
    congr 1
    funext x
    rw [gaussianPdf_eq_normalDensity _ (hd k).1, (hd k).2]
  have hm : ∀ k, Measurable fun x : EuclideanSpace ℝ ι => ENNReal.ofReal (normalDensity (S k) (x - m k).ofLp) :=
    fun k => by
      have h := (continuous_gaussianPdf (m := m k) (A := CFC.sqrt (S k))).measurable.ennreal_ofReal
      have e : (fun x => ENNReal.ofReal (gaussianPdf (m k) (CFC.sqrt (S k)) x)) =
          fun x => ENNReal.ofReal (normalDensity (S k) (x - m k).ofLp) := by
        funext x
        rw [gaussianPdf_eq_normalDensity _ (hd k).1, (hd k).2]
      rwa [e] at h
  refine Measure.ext_of_lintegral _ fun φ hφ => ?_
  have hsw : ∀ k x, switchingFactor w (fun _ => (WithLp.linearEquiv 2 ℝ (ι → ℝ)).toLinearMap) (fun k => (m k).ofLp) S k x =
      ENNReal.ofReal (w k) * ENNReal.ofReal (normalDensity (S k) (x - m k).ofLp) := fun k x => by
    rw [switchingFactor, ENNReal.ofReal_mul (hw k)]; rfl
  simp only [hsw]
  rw [lintegral_finsetSum_measure, lintegral_withDensity_eq_lintegral_mul _
    (Finset.measurable_fun_sum _ fun k _ => (hm k).const_mul _) hφ]
  simp only [Pi.mul_apply, Finset.sum_mul]
  have h2 := lintegral_finsetSum (μ := (volume : Measure (EuclideanSpace ℝ ι))) Finset.univ
    (f := fun k x => ENNReal.ofReal (w k) * ENNReal.ofReal (normalDensity (S k) (x - m k).ofLp) * φ x) fun k _ =>
    ((hm k).const_mul _).mul hφ
  rw [h2]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [lintegral_smul_measure, hc, lintegral_withDensity_eq_lintegral_mul _ (hm k) hφ, smul_eq_mul,
    ← lintegral_const_mul _ ((hm k).mul hφ)]
  exact lintegral_congr fun x => (mul_assoc _ _ _).symm

end Mixtures

/-! ### Which potentials keep the messages in the family -/

section Closure

variable {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F]
  {κ : Type*} [Fintype κ]

/-- A finite sum of sites whose quadratic forms are nonnegative: an unnormalised mixture of possibly improper
Gaussians. -/
def IsSiteSum (f : E → ℝ≥0∞) : Prop :=
  f ∈ AddSubmonoid.closure {g : E → ℝ≥0∞ | ∃ Q ℓ c, (∀ x, 0 ≤ Q x) ∧ g = site Q ℓ c}

theorem isSiteSum_zero : IsSiteSum fun _ : E => 0 := AddSubmonoid.zero_mem _

theorem IsSiteSum.add {f g : E → ℝ≥0∞} (hf : IsSiteSum f) (hg : IsSiteSum g) : IsSiteSum fun x => f x + g x :=
  AddSubmonoid.add_mem _ hf hg

theorem IsSiteSum.const_mul {f : E → ℝ≥0∞} (hf : IsSiteSum f) {r : ℝ≥0∞} (hr : r ≠ ⊤) :
    IsSiteSum fun x => r * f x := by
  by_cases h0 : r = 0
  · simpa [h0] using isSiteSum_zero
  induction hf using AddSubmonoid.closure_induction with
  | mem g hg =>
    obtain ⟨Q, ℓ, c, hQ, rfl⟩ := hg
    exact AddSubmonoid.subset_closure ⟨Q, ℓ, _, hQ, funext fun x => mul_site h0 hr Q ℓ c x⟩
  | zero => simpa using isSiteSum_zero
  | add f g _ _ hf hg => simpa only [Pi.add_apply, mul_add] using IsSiteSum.add hf hg

theorem isSiteSum_sum {f : κ → E → ℝ≥0∞} (hf : ∀ k, IsSiteSum (f k)) : IsSiteSum fun x => ∑ k, f k x := by
  have h : (fun x => ∑ k, f k x) = ∑ k, f k := by ext x; simp
  rw [h]
  exact AddSubmonoid.sum_mem _ fun k _ => hf k

/-- **Messages stay in the family.** `x` is the target channel and `y` all other continuous channels. If every
`ψ k` is a finite sum of sites, then for every message `p` on the outcome and every proper Gaussian message
`g` on `y` (a positive definite site) the message to `x` is a finite sum of sites. -/
theorem isSiteSum_message [FiniteDimensional ℝ E] [FiniteDimensional ℝ F] [MeasurableSpace F] [BorelSpace F]
    (ν : Measure F) [ν.IsAddHaarMeasure] {ψ : κ → E × F → ℝ≥0∞} (hψ : ∀ k, IsSiteSum (ψ k)) {p : κ → ℝ≥0∞}
    (hp : ∀ k, p k ≠ ⊤) {R : QuadraticForm ℝ F} (hR : R.PosDef) (m : F →ₗ[ℝ] ℝ) (d : ℝ) :
    IsSiteSum fun x => ∑ k, p k * ∫⁻ y, ψ k (x, y) * site R m d y ∂ν := by
  borelize E
  have hint : ∀ f : E × F → ℝ≥0∞, IsSiteSum f →
      Measurable f ∧ IsSiteSum fun x => ∫⁻ y, f (x, y) * site R m d y ∂ν := fun f hf => by
    induction hf using AddSubmonoid.closure_induction with
    | mem g hg =>
      obtain ⟨Q, ℓ, c, hQ, rfl⟩ := hg
      refine ⟨measurable_site Q ℓ c, ?_⟩
      set R' := R.comp (LinearMap.snd ℝ E F)
      have h1 : ∀ x y, site Q ℓ c (x, y) * site R m d y =
          site (Q + R') (ℓ + m ∘ₗ LinearMap.snd ℝ E F) (c + d) (x, y) := fun x y => by
        rw [← site_mul]; rfl
      have h2 : ((Q + R').comp (LinearMap.inr ℝ E F)).PosDef := fun y hy => by
        have h3 := hR y hy
        have h4 := hQ (0, y)
        change 0 < Q (0, y) + R y
        linarith
      obtain ⟨Q', ℓ', c', h, hmin⟩ := exists_marginal_site ν h2 (ℓ + m ∘ₗ LinearMap.snd ℝ E F) (c + d)
      refine AddSubmonoid.subset_closure ⟨Q', ℓ', c', fun x => ?_, funext fun x => ?_⟩
      · obtain ⟨y, hy⟩ := hmin x
        have h3 : 0 ≤ R y := by
          by_cases h0 : y = 0
          · simp [h0]
          · exact (hR y h0).le
        rw [hy]
        exact add_nonneg (hQ _) h3
      · simp only [h1, h]
    | zero => exact ⟨measurable_zero, by simpa using isSiteSum_zero⟩
    | add f g _ _ hf hg =>
      refine ⟨hf.1.add hg.1, ?_⟩
      have h : (fun x => ∫⁻ y, (f + g) (x, y) * site R m d y ∂ν) =
          (fun x => ∫⁻ y, f (x, y) * site R m d y ∂ν) + fun x => ∫⁻ y, g (x, y) * site R m d y ∂ν := by
        funext x
        simp only [Pi.add_apply, add_mul]
        exact lintegral_add_left ((hf.1.comp measurable_prodMk_left).mul (measurable_site R m d)) _
      rw [h]
      exact AddSubmonoid.add_mem _ hf.2 hg.2
  exact isSiteSum_sum fun k => (hint _ (hψ k)).2.const_mul (hp k)

/-- **And only then**, for a factor with one continuous channel: its message is `∑ k, p k · ψ k`, and it is a finite sum
of sites for every message `p` exactly when every `ψ k` is one. -/
theorem isSiteSum_forall_message_iff (ψ : κ → E → ℝ≥0∞) :
    (∀ p : κ → ℝ≥0∞, (∀ k, p k ≠ ⊤) → IsSiteSum fun x => ∑ k, p k * ψ k x) ↔ ∀ k, IsSiteSum (ψ k) := by
  classical
  refine ⟨fun h k => ?_, fun h p hp => isSiteSum_sum fun k => (h k).const_mul (hp k)⟩
  have h1 := h (Pi.single k 1) fun j => by by_cases hj : j = k <;> simp [hj]
  simpa [Pi.single_apply] using h1

end Closure

/-! ### The local free energy -/

section FreeEnergy

variable {Z : Type*} [MeasurableSpace Z] {ν : Measure Z} {κ : Type*} [Fintype κ]

/-- The entropy of a belief on `Z × κ` with the density `β k z` (Lebesgue or any `ν` on `Z`, counting on `κ`). -/
noncomputable def mixedEntropy (ν : Measure Z) (β : κ → Z → ℝ) : ℝ := -∑ k, ∫ z, β k z * Real.log (β k z) ∂ν

/-- The local functional `E_b[-log f] - H(b)`. -/
noncomputable def localFreeEnergy (ν : Measure Z) (β f : κ → Z → ℝ) : ℝ :=
  ∑ k, ∫ z, β k z * -Real.log (f k z) ∂ν - mixedEntropy ν β

/-- The entropy of the density `ρ`. -/
noncomputable def densityEntropy (ν : Measure Z) (ρ : Z → ℝ) : ℝ := -∫ z, ρ z * Real.log (ρ z) ∂ν

theorem integral_add_three {f g h : Z → ℝ} (hf : Integrable f ν) (hg : Integrable g ν) (hh : Integrable h ν) :
    ∫ z, f z + g z + h z ∂ν = ∫ z, f z ∂ν + ∫ z, g z ∂ν + ∫ z, h z ∂ν :=
  (integral_add (hf.add hg) hh).trans (congrArg (· + ∫ z, h z ∂ν) (integral_add hf hg))

theorem mul_mul_log (q r : ℝ) : q * r * Real.log (q * r) = r * (q * Real.log q) + q * (r * Real.log r) := by
  rcases eq_or_ne q 0 with rfl | hq
  · simp
  rcases eq_or_ne r 0 with rfl | hr
  · simp
  rw [Real.log_mul hq hr]; ring

/-- **The entropy splits**: `H(b) = H(q) + H(x | k)` for the belief `q k · ρ k`. -/
theorem mixedEntropy_eq {q : κ → ℝ} {ρ : κ → Z → ℝ} (h1 : ∀ k, ∫ z, ρ k z ∂ν = 1)
    (hi : ∀ k, Integrable (ρ k) ν) (hl : ∀ k, Integrable (fun z => ρ k z * Real.log (ρ k z)) ν) :
    mixedEntropy ν (fun k z => q k * ρ k z) =
      -∑ k, q k * Real.log (q k) + ∑ k, q k * densityEntropy ν (ρ k) := by
  have h : ∀ k, ∫ z, q k * ρ k z * Real.log (q k * ρ k z) ∂ν =
      q k * Real.log (q k) - q k * densityEntropy ν (ρ k) := fun k => by
    simp only [mul_mul_log]
    rw [integral_add ((hi k).mul_const _) ((hl k).const_mul _), integral_mul_const, integral_const_mul, h1,
      densityEntropy]
    ring
  simp only [mixedEntropy, h, Finset.sum_sub_distrib]
  ring

variable {ι : Type} [Fintype ι] [DecidableEq ι]

/-- The mean of the residual `r` under the density `ρ`. -/
noncomputable def meanResidual (ν : Measure Z) (ρ : Z → ℝ) (r : Z → ι → ℝ) (i : ι) : ℝ := ∫ z, ρ z * r z i ∂ν

/-- The covariance matrix of the residual `r` under the density `ρ`. -/
noncomputable def covResidual (ν : Measure Z) (ρ : Z → ℝ) (r : Z → ι → ℝ) : Matrix ι ι ℝ :=
  .of fun i j => ∫ z, ρ z * ((r z i - meanResidual ν ρ r i) * (r z j - meanResidual ν ρ r j)) ∂ν

omit [DecidableEq ι] in
/-- The mean of a quadratic form: the form of the mean plus a trace. -/
theorem integral_quadratic (P : Matrix ι ι ℝ) {ρ : Z → ℝ} {r : Z → ι → ℝ} (h1 : ∫ z, ρ z ∂ν = 1)
    (hi : Integrable ρ ν) (hr : ∀ i, Integrable (fun z => ρ z * r z i) ν)
    (hrr : ∀ i j, Integrable (fun z => ρ z * (r z i * r z j)) ν) :
    Integrable (fun z => ρ z * (r z ⬝ᵥ P *ᵥ r z)) ν ∧
    ∫ z, ρ z * (r z ⬝ᵥ P *ᵥ r z) ∂ν =
      meanResidual ν ρ r ⬝ᵥ P *ᵥ meanResidual ν ρ r + (P * covResidual ν ρ r).trace := by
  set m := meanResidual ν ρ r with hm
  have hcov : ∀ i j, covResidual ν ρ r i j = ∫ z, ρ z * (r z i * r z j) ∂ν - m i * m j := fun i j => by
    have e : ∀ z, ρ z * ((r z i - m i) * (r z j - m j)) =
        ρ z * (r z i * r z j) + -m j * (ρ z * r z i) + (-m i * (ρ z * r z j) + m i * m j * ρ z) := fun z => by ring
    simp only [covResidual, of_apply, ← hm, e]
    have h2 : ∫ z, (-m i * (ρ z * r z j) + m i * m j * ρ z) ∂ν =
        ∫ z, -m i * (ρ z * r z j) ∂ν + ∫ z, m i * m j * ρ z ∂ν :=
      integral_add ((hr j).const_mul _) (hi.const_mul _)
    have h3 := integral_add_three (h := fun z => -m i * (ρ z * r z j) + m i * m j * ρ z) (hrr i j)
      ((hr i).const_mul (-m j)) (((hr j).const_mul _).add (hi.const_mul _))
    rw [h3, h2, integral_const_mul, integral_const_mul, integral_const_mul, h1]
    simp only [hm, meanResidual]
    ring
  have e : ∀ z, ρ z * (r z ⬝ᵥ P *ᵥ r z) = ∑ i, ∑ j, P i j * (ρ z * (r z i * r z j)) := fun z => by
    simp only [dotProduct, mulVec, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  have hint : ∀ i, Integrable (fun z => ∑ j, P i j * (ρ z * (r z i * r z j))) ν := fun i =>
    integrable_finsetSum _ fun j _ => (hrr i j).const_mul _
  simp only [e]
  refine ⟨integrable_finsetSum _ fun i _ => hint i, ?_⟩
  rw [integral_finsetSum _ fun i _ => hint i]
  have hsymm : ∀ i j, covResidual ν ρ r j i = covResidual ν ρ r i j := fun i j => by
    rw [hcov, hcov]; simp only [mul_comm]
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, dotProduct, mulVec, ← Finset.sum_add_distrib,
    Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [integral_finsetSum _ fun j _ => (hrr i j).const_mul _]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [integral_const_mul, hsymm, hcov]
  ring

/-- **The local free energy in closed form** (general form of the factor, one covariance `Q k` for each outcome):
fit plus complexity minus the two entropies. The belief is `q k` times a density `ρ k` with second moments
of the residual and an integrable `ρ k log ρ k`; it need
not be Gaussian, and the residual `r k` need not be linear. -/
theorem freeEnergy_switching {q w : κ → ℝ} {ρ : κ → Z → ℝ} {r : κ → Z → ι → ℝ} {Q : κ → Matrix ι ι ℝ}
    (hw : ∀ k, 0 < w k) (hQ : ∀ k, (Q k).PosDef) (h1 : ∀ k, ∫ z, ρ k z ∂ν = 1) (hi : ∀ k, Integrable (ρ k) ν)
    (hl : ∀ k, Integrable (fun z => ρ k z * Real.log (ρ k z)) ν)
    (hr : ∀ k i, Integrable (fun z => ρ k z * r k z i) ν)
    (hrr : ∀ k i j, Integrable (fun z => ρ k z * (r k z i * r k z j)) ν) :
    localFreeEnergy ν (fun k z => q k * ρ k z) (fun k z => w k * normalDensity (Q k) (r k z)) =
      ∑ k, q k * (1 / 2 * (meanResidual ν (ρ k) (r k) ⬝ᵥ (Q k)⁻¹ *ᵥ meanResidual ν (ρ k) (r k) +
        ((Q k)⁻¹ * covResidual ν (ρ k) (r k)).trace)) +
      (∑ k, q k * (1 / 2 * Real.log ((2 * Real.pi) • Q k).det) - ∑ k, q k * Real.log (w k)) -
      -∑ k, q k * Real.log (q k) - ∑ k, q k * densityEntropy ν (ρ k) := by
  have h : ∀ k, ∫ z, q k * ρ k z * -Real.log (w k * normalDensity (Q k) (r k z)) ∂ν =
      q k * (1 / 2 * (meanResidual ν (ρ k) (r k) ⬝ᵥ (Q k)⁻¹ *ᵥ meanResidual ν (ρ k) (r k) +
        ((Q k)⁻¹ * covResidual ν (ρ k) (r k)).trace)) +
      (q k * (1 / 2 * Real.log ((2 * Real.pi) • Q k).det) - q k * Real.log (w k)) := fun k => by
    obtain ⟨hint, hval⟩ := integral_quadratic (Q k)⁻¹ (h1 k) (hi k) (hr k) (hrr k)
    have e : ∀ z, q k * ρ k z * -Real.log (w k * normalDensity (Q k) (r k z)) =
        q k / 2 * (ρ k z * (r k z ⬝ᵥ (Q k)⁻¹ *ᵥ r k z)) +
          q k * (1 / 2 * Real.log ((2 * Real.pi) • Q k).det - Real.log (w k)) * ρ k z := fun z => by
      rw [Real.log_mul (hw k).ne' (normalDensity_pos (hQ k) _).ne', log_normalDensity (hQ k)]; ring
    simp only [e]
    rw [integral_add (hint.const_mul _) ((hi k).const_mul _), integral_const_mul, integral_const_mul, hval, h1]
    ring
  rw [localFreeEnergy, mixedEntropy_eq h1 hi hl]
  simp only [h, Finset.sum_add_distrib, Finset.sum_sub_distrib]
  ring

/-- The free energy relative to `f / Zf`, for **any** positive number `Zf`: an algebraic identity. The sum is a
divergence only if `Zf` is the mass of `f`, see `freeEnergy_eq_kl`. -/
theorem freeEnergy_eq_shift {β f : κ → Z → ℝ} {Zf : ℝ} (hZ : 0 < Zf) (hf : ∀ k z, 0 < f k z)
    (hβ : ∑ k, ∫ z, β k z ∂ν = 1) (hi : ∀ k, Integrable (β k) ν)
    (hl : ∀ k, Integrable (fun z => β k z * Real.log (β k z)) ν)
    (he : ∀ k, Integrable (fun z => β k z * -Real.log (f k z)) ν) :
    localFreeEnergy ν β f = ∑ k, ∫ z, β k z * Real.log (β k z / (f k z / Zf)) ∂ν - Real.log Zf := by
  have e : ∀ k z, β k z * Real.log (β k z / (f k z / Zf)) =
      β k z * Real.log (β k z) + β k z * -Real.log (f k z) + β k z * Real.log Zf := fun k z => by
    rcases eq_or_ne (β k z) 0 with h0 | h0
    · simp [h0]
    rw [Real.log_div h0 (div_pos (hf k z) hZ).ne', Real.log_div (hf k z).ne' hZ.ne']
    ring
  have h : ∀ k, ∫ z, β k z * Real.log (β k z / (f k z / Zf)) ∂ν = ∫ z, β k z * Real.log (β k z) ∂ν +
      ∫ z, β k z * -Real.log (f k z) ∂ν + (∫ z, β k z ∂ν) * Real.log Zf := fun k => by
    simp only [e]
    rw [integral_add_three (hl k) (he k) ((hi k).mul_const _), integral_mul_const]
  simp only [h, Finset.sum_add_distrib, ← Finset.sum_mul, hβ, localFreeEnergy, mixedEntropy]
  ring

/-- Gibbs' inequality for it: the free energy is at least `-log Zf`. -/
theorem neg_log_le_freeEnergy {β f : κ → Z → ℝ} {Zf : ℝ} (hZ : 0 < Zf) (hf : ∀ k z, 0 < f k z)
    (hfi : ∀ k, Integrable (f k) ν) (hfZ : ∑ k, ∫ z, f k z ∂ν = Zf) (hβ0 : ∀ k z, 0 ≤ β k z)
    (hβ : ∑ k, ∫ z, β k z ∂ν = 1) (hi : ∀ k, Integrable (β k) ν)
    (hl : ∀ k, Integrable (fun z => β k z * Real.log (β k z)) ν)
    (he : ∀ k, Integrable (fun z => β k z * -Real.log (f k z)) ν) :
    -Real.log Zf ≤ localFreeEnergy ν β f := by
  have hpt : ∀ k z, β k z - f k z / Zf ≤ β k z * Real.log (β k z) + β k z * -Real.log (f k z) + β k z * Real.log Zf :=
    fun k z => by
      have hg := div_pos (hf k z) hZ
      rcases (hβ0 k z).eq_or_lt with h0 | h0
      · simp [← h0]; positivity
      have h1 := Real.log_le_sub_one_of_pos (div_pos hg h0)
      rw [Real.log_div hg.ne' h0.ne', Real.log_div (hf k z).ne' hZ.ne'] at h1
      have h2 := mul_le_mul_of_nonneg_left h1 h0.le
      have h3 : β k z * (f k z / Zf / β k z - 1) = f k z / Zf - β k z := by field_simp
      rw [h3] at h2
      linarith
  have h : ∀ k, ∫ z, β k z ∂ν - (∫ z, f k z ∂ν) / Zf ≤ ∫ z, β k z * Real.log (β k z) ∂ν +
      ∫ z, β k z * -Real.log (f k z) ∂ν + (∫ z, β k z ∂ν) * Real.log Zf := fun k => by
    rw [← integral_mul_const, ← integral_add_three (hl k) (he k) ((hi k).mul_const _),
      ← integral_div, ← integral_sub (hi k) ((hfi k).div_const _)]
    exact integral_mono ((hi k).sub ((hfi k).div_const _)) (((hl k).add (he k)).add ((hi k).mul_const _)) (hpt k)
  have hs := Finset.sum_le_sum fun k (_ : k ∈ Finset.univ) => h k
  simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_div, hβ, hfZ,
    div_self hZ.ne'] at hs
  rw [localFreeEnergy, mixedEntropy]
  linarith

/-- **The free energy as a divergence.** If `f` has the finite mass `Zf` and `β` is a probability density, the
functional is `KL(b ‖ f / Zf) - log Zf`: the divergence of two probability densities, which is nonnegative, and a
shift. The free energy itself can be negative. -/
theorem freeEnergy_eq_kl {β f : κ → Z → ℝ} {Zf : ℝ} (hZ : 0 < Zf) (hf : ∀ k z, 0 < f k z)
    (hfi : ∀ k, Integrable (f k) ν) (hfZ : ∑ k, ∫ z, f k z ∂ν = Zf) (hβ0 : ∀ k z, 0 ≤ β k z)
    (hβ : ∑ k, ∫ z, β k z ∂ν = 1) (hi : ∀ k, Integrable (β k) ν)
    (hl : ∀ k, Integrable (fun z => β k z * Real.log (β k z)) ν)
    (he : ∀ k, Integrable (fun z => β k z * -Real.log (f k z)) ν) :
    localFreeEnergy ν β f = ∑ k, ∫ z, β k z * Real.log (β k z / (f k z / Zf)) ∂ν - Real.log Zf ∧
      0 ≤ ∑ k, ∫ z, β k z * Real.log (β k z / (f k z / Zf)) ∂ν ∧ ∑ k, ∫ z, f k z / Zf ∂ν = 1 := by
  have h1 := freeEnergy_eq_shift hZ hf hβ hi hl he
  refine ⟨h1, by linarith [neg_log_le_freeEnergy hZ hf hfi hfZ hβ0 hβ hi hl he], ?_⟩
  simp only [integral_div]
  rw [← Finset.sum_div, hfZ, div_self hZ.ne']

end FreeEnergy

end Lenticulum
