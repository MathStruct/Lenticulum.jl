import Lenticulum.GaussianInversion

/-!
# Gaussian sites, and graphs of them

`vault/Structure and Regimes/Switching Constraint Factors.md`, §1. A *site* is the exponential of a
quadratic polynomial: a Gaussian density, a linear constraint `N(A x; c, Q)`, or an improper Gaussian.

* `lintegral_site_ne_top_iff`: a site has finite mass exactly when its quadratic form is positive definite.
* `isGaussian_graph`: a product of sites on an affine subspace, normalised, is a Gaussian law, possibly
  degenerate. This is the joint of a linear-Gaussian factor graph; clamped and exactly constrained
  variables are what makes the subspace.
* `isGaussian_tilt`: the same for sites times any Gaussian prior, which may itself be degenerate.
* `exists_marginal_site`: integrating a variable out of a site gives a site.
-/

open MeasureTheory ProbabilityTheory Filter Topology Matrix
open scoped ENNReal MatrixOrder

namespace Lenticulum

variable {E F S : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E]
  [BorelSpace E] [NormedAddCommGroup F] [NormedSpace ℝ F] [FiniteDimensional ℝ F] [MeasurableSpace F]
  [BorelSpace F] [NormedAddCommGroup S] [NormedSpace ℝ S] [FiniteDimensional ℝ S] [MeasurableSpace S]
  [BorelSpace S]

section Algebra

omit [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] [FiniteDimensional ℝ S] [MeasurableSpace S]
  [BorelSpace S]

/-- The exponential of a quadratic polynomial, `exp(-(Q x + ℓ x + c))`. `Q` need not be positive. -/
noncomputable def site (Q : QuadraticForm ℝ E) (ℓ : E →ₗ[ℝ] ℝ) (c : ℝ) (x : E) : ℝ≥0∞ :=
  ENNReal.ofReal (Real.exp (-(Q x + ℓ x + c)))

/-- `f` is a site. -/
def IsSite (f : E → ℝ≥0∞) : Prop := ∃ Q ℓ c, f = site Q ℓ c

theorem site_pos (Q : QuadraticForm ℝ E) (ℓ : E →ₗ[ℝ] ℝ) (c : ℝ) (x : E) : 0 < site Q ℓ c x :=
  ENNReal.ofReal_pos.2 (Real.exp_pos _)

theorem site_mul (Q Q' : QuadraticForm ℝ E) (ℓ ℓ' : E →ₗ[ℝ] ℝ) (c c' : ℝ) (x : E) :
    site Q ℓ c x * site Q' ℓ' c' x = site (Q + Q') (ℓ + ℓ') (c + c') x := by
  rw [site, site, site, ← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add]
  congr 2
  simp only [add_apply, LinearMap.add_apply]
  ring

theorem isSite_one : IsSite fun _ : E => 1 := ⟨0, 0, 0, by ext x; simp [site]⟩

theorem IsSite.mul {f g : E → ℝ≥0∞} (hf : IsSite f) (hg : IsSite g) : IsSite fun x => f x * g x := by
  obtain ⟨Q, ℓ, c, rfl⟩ := hf
  obtain ⟨Q', ℓ', c', rfl⟩ := hg
  exact ⟨_, _, _, funext fun x => site_mul Q Q' ℓ ℓ' c c' x⟩

theorem isSite_prod {α : Type*} (s : Finset α) {f : α → E → ℝ≥0∞} (hf : ∀ a, IsSite (f a)) :
    IsSite fun x => ∏ a ∈ s, f a x := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using isSite_one
  | insert a s ha ih => simpa only [Finset.prod_insert ha] using (hf a).mul ih

theorem mul_site {r : ℝ≥0∞} (h0 : r ≠ 0) (ht : r ≠ ⊤) (Q : QuadraticForm ℝ E) (ℓ : E →ₗ[ℝ] ℝ) (c : ℝ) (x : E) :
    r * site Q ℓ c x = site Q ℓ (c - Real.log r.toReal) x := by
  have hr := ENNReal.toReal_pos h0 ht
  rw [site, site]
  conv_lhs => rw [← ENNReal.ofReal_toReal ht, ← ENNReal.ofReal_mul hr.le]
  congr 1
  rw [show -(Q x + ℓ x + (c - Real.log r.toReal)) = Real.log r.toReal + -(Q x + ℓ x + c) by ring, Real.exp_add,
    Real.exp_log hr]

theorem IsSite.const_mul {f : E → ℝ≥0∞} (hf : IsSite f) {r : ℝ≥0∞} (h0 : r ≠ 0) (ht : r ≠ ⊤) :
    IsSite fun x => r * f x := by
  obtain ⟨Q, ℓ, c, rfl⟩ := hf
  exact ⟨Q, ℓ, _, funext fun x => mul_site h0 ht Q ℓ c x⟩

/-- A site along an affine map is a site: this is how a factor on some variables, seen through linear maps and
offsets, becomes a site on all of them. -/
theorem exists_site_comp_affine (Q : QuadraticForm ℝ E) (ℓ : E →ₗ[ℝ] ℝ) (c : ℝ) (a : S →ᵃ[ℝ] E) :
    ∃ ℓ' c', (fun s => site Q ℓ c (a s)) = site (Q.comp a.linear) ℓ' c' := by
  refine ⟨ℓ ∘ₗ a.linear + (QuadraticMap.polarBilin Q).flip (a 0) ∘ₗ a.linear, Q (a 0) + ℓ (a 0) + c,
    funext fun s => ?_⟩
  have h : a s = a.linear s + a 0 := by simpa using a.map_vadd 0 s
  rw [site, site, h, QuadraticMap.map_add Q, map_add]
  congr 2
  simp [QuadraticMap.comp_apply]
  ring

theorem IsSite.comp_affine {f : E → ℝ≥0∞} (hf : IsSite f) (a : S →ᵃ[ℝ] E) : IsSite fun s => f (a s) := by
  obtain ⟨Q, ℓ, c, rfl⟩ := hf
  obtain ⟨ℓ', c', h⟩ := exists_site_comp_affine Q ℓ c a
  exact ⟨_, ℓ', c', h⟩

end Algebra

omit [MeasurableSpace E] [BorelSpace E] in
theorem continuous_site (Q : QuadraticForm ℝ E) (ℓ : E →ₗ[ℝ] ℝ) (c : ℝ) : Continuous (site Q ℓ c) := by
  have h1 : Continuous Q := by
    have h : (Q : E → ℝ) = fun x => (1 / 2 : ℝ) * QuadraticMap.polarBilin Q x x := by
      ext x; simp [QuadraticMap.polar_self]
    rw [h]
    have h2 : Continuous fun p : E × E => QuadraticMap.polarBilin Q p.1 p.2 :=
      ((QuadraticMap.polarBilin Q).toContinuousBilinearMap).continuous₂
    exact continuous_const.mul (h2.comp (continuous_id.prodMk continuous_id))
  exact ENNReal.continuous_ofReal.comp
    (Real.continuous_exp.comp ((h1.add ℓ.continuous_of_finiteDimensional).add continuous_const).neg)

theorem measurable_site (Q : QuadraticForm ℝ E) (ℓ : E →ₗ[ℝ] ℝ) (c : ℝ) : Measurable (site Q ℓ c) :=
  (continuous_site Q ℓ c).measurable

theorem IsSite.measurable {f : E → ℝ≥0∞} (hf : IsSite f) : Measurable f := by
  obtain ⟨Q, ℓ, c, rfl⟩ := hf; exact measurable_site Q ℓ c

/-! ### Mass -/

omit [NormedSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] in
theorem two_exp_le (u v w : ℝ) (h : 2 * w ≤ u + v) : 2 * Real.exp w ≤ Real.exp u + Real.exp v := by
  have h1 : Real.exp w ≤ Real.exp (u / 2) * Real.exp (v / 2) := by
    rw [← Real.exp_add]; exact Real.exp_le_exp.2 (by linarith)
  have h2 : Real.exp u = Real.exp (u / 2) ^ 2 := by rw [← Real.exp_natCast_mul]; ring_nf
  have h3 : Real.exp v = Real.exp (v / 2) ^ 2 := by rw [← Real.exp_natCast_mul]; ring_nf
  nlinarith [sq_nonneg (Real.exp (u / 2) - Real.exp (v / 2))]

/-- Along a direction in which the form is not positive a site has infinite mass. -/
theorem posDef_of_lintegral_ne_top (μ : Measure E) [μ.IsAddHaarMeasure] {Q : QuadraticForm ℝ E} {ℓ : E →ₗ[ℝ] ℝ}
    {c : ℝ} (h : ∫⁻ x, site Q ℓ c x ∂μ ≠ ⊤) : Q.PosDef := by
  intro v hv
  by_contra! hQ
  set f := site Q ℓ c with hf
  have hfm : Measurable f := measurable_site Q ℓ c
  set ν := μ.withDensity f with hν
  have : IsFiniteMeasure ν := ⟨by rw [hν, withDensity_apply _ .univ, setLIntegral_univ]; exact h.lt_top⟩
  set B : Set E := Metric.closedBall 0 1
  have hB : MeasurableSet B := measurableSet_closedBall
  have hshift : ∀ w : E, ∫⁻ x in B, f (x + w) ∂μ = ν ((fun x => x - w) ⁻¹' B) := fun w => by
    have hs : MeasurableSet ((fun x => x - w) ⁻¹' B) := hB.preimage (by fun_prop)
    rw [hν, withDensity_apply _ hs, ← lintegral_indicator hB, ← lintegral_indicator hs,
      ← lintegral_add_right_eq_self (μ := μ) (Set.indicator ((fun x => x - w) ⁻¹' B) f) w]
    refine lintegral_congr fun x => ?_
    have hx : x + w ∈ (fun x => x - w) ⁻¹' B ↔ x ∈ B := by simp
    by_cases h0 : x ∈ B
    · rw [Set.indicator_of_mem h0, Set.indicator_of_mem (hx.2 h0)]
    · rw [Set.indicator_of_notMem h0, Set.indicator_of_notMem (mt hx.1 h0)]
  have hpt : ∀ (t : ℝ) x, 2 * f x ≤ f (x + t • v) + f (x + -(t • v)) := fun t x => by
    simp only [hf, site]
    rw [← ENNReal.ofReal_add (Real.exp_pos _).le (Real.exp_pos _).le, ← ENNReal.ofReal_ofNat 2,
      ← ENNReal.ofReal_mul (by norm_num)]
    refine ENNReal.ofReal_le_ofReal (two_exp_le _ _ _ ?_)
    rw [QuadraticMap.map_add Q, QuadraticMap.map_add Q, QuadraticMap.map_neg, QuadraticMap.polar_neg_right, map_add,
      map_add, map_neg, QuadraticMap.map_smul, smul_eq_mul]
    nlinarith [mul_nonneg (mul_self_nonneg t) (neg_nonneg.2 hQ)]
  have hpos : 0 < ∫⁻ x in B, f x ∂μ := by
    rw [lintegral_pos_iff_support hfm, Set.eq_univ_of_forall (s := Function.support f) fun x => (site_pos Q ℓ c x).ne',
      Measure.restrict_apply_univ]
    exact Metric.measure_closedBall_pos μ 0 one_pos
  -- the mass far out vanishes
  have hfar : Tendsto (fun n : ℕ => ν (Metric.closedBall 0 (n : ℝ))ᶜ) atTop (𝓝 0) := by
    have h1 := tendsto_measure_iInter_atTop (μ := ν) (s := fun n : ℕ => (Metric.closedBall (0 : E) (n : ℝ))ᶜ)
      (fun n => measurableSet_closedBall.compl.nullMeasurableSet)
      (fun m n hmn => Set.compl_subset_compl.2 (Metric.closedBall_subset_closedBall (by exact_mod_cast hmn)))
      ⟨0, measure_ne_top _ _⟩
    rwa [← Set.compl_iUnion, Metric.iUnion_closedBall_nat, Set.compl_univ, measure_empty] at h1
  obtain ⟨n, hn⟩ := (hfar.eventually (gt_mem_nhds hpos)).exists
  have hv' : 0 < ‖v‖ := norm_pos_iff.2 hv
  set t : ℝ := (n + 2) / ‖v‖ with ht
  have htv : ‖t • v‖ = n + 2 := by
    rw [norm_smul, Real.norm_of_nonneg (by positivity), ht]; field_simp
  have hsub : ∀ w : E, ‖w‖ = n + 2 → (fun x => x - w) ⁻¹' B ⊆ (Metric.closedBall 0 (n : ℝ))ᶜ := fun w hw x hx => by
    simp only [B, Set.mem_preimage, mem_closedBall_zero_iff, Set.mem_compl_iff, not_le] at hx ⊢
    have := norm_sub_norm_le w x
    rw [norm_sub_rev] at this
    linarith
  have h1 : 2 * ∫⁻ x in B, f x ∂μ ≤ ν (Metric.closedBall 0 (n : ℝ))ᶜ + ν (Metric.closedBall 0 (n : ℝ))ᶜ := by
    rw [← lintegral_const_mul _ hfm]
    refine (lintegral_mono fun x => hpt t x).trans ?_
    have h2 := lintegral_add_left (μ := μ.restrict B) (f := fun x => f (x + t • v))
      (hfm.comp (measurable_add_const _)) fun x => f (x + -(t • v))
    rw [h2, hshift, hshift]
    exact add_le_add (measure_mono (hsub _ htv)) (measure_mono (hsub _ (by rw [norm_neg, htv])))
  rw [← two_mul] at h1
  exact absurd hn (not_lt.2 ((ENNReal.mul_le_mul_iff_right two_ne_zero ENNReal.ofNat_ne_top).1 h1))

omit [MeasurableSpace E] [BorelSpace E] in
/-- A positive definite form is half a squared norm in suitable coordinates. -/
theorem exists_whitening {Q : QuadraticForm ℝ E} (hQ : Q.PosDef) :
    ∃ T : E ≃L[ℝ] EuclideanSpace ℝ (Fin (Module.finrank ℝ E)), ∀ x, Q x = ‖T x‖ ^ 2 / 2 := by
  obtain ⟨w, ⟨e⟩⟩ := Q.equivalent_weightedSumSquares
  have hw : ∀ i, 0 < w i := fun i => by
    have h := hQ (e.symm (Pi.single i 1)) (by simp)
    rwa [← e.map_app, QuadraticMap.IsometryEquiv.apply_symm_apply, QuadraticMap.weightedSumSquares_apply,
      Finset.sum_eq_single i (by intro j _ hj; simp [hj]) (by simp), Pi.single_eq_same, mul_one, smul_eq_mul,
      mul_one] at h
  have hs : ∀ i, √(2 * w i) ≠ 0 := fun i => (Real.sqrt_pos.2 (by linarith [hw i])).ne'
  let T : E ≃ₗ[ℝ] EuclideanSpace ℝ (Fin (Module.finrank ℝ E)) :=
    e.toLinearEquiv ≪≫ₗ LinearEquiv.piCongrRight (fun i => LinearEquiv.smulOfNeZero ℝ ℝ _ (hs i)) ≪≫ₗ
      (WithLp.linearEquiv 2 ℝ (Fin (Module.finrank ℝ E) → ℝ)).symm
  refine ⟨T.toContinuousLinearEquiv, fun x => ?_⟩
  have hT : ∀ i, T x i = √(2 * w i) * e x i := fun i => rfl
  change Q x = ‖T x‖ ^ 2 / 2
  rw [EuclideanSpace.real_norm_sq_eq, ← e.map_app, QuadraticMap.weightedSumSquares_apply, Finset.sum_div]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [hT, mul_pow, Real.sq_sqrt (by linarith [hw i]), smul_eq_mul]
  ring

/-- The measure with a positive definite site as density is a finite multiple of a Gaussian law. -/
theorem exists_isGaussian_of_posDef (μ : Measure E) [μ.IsAddHaarMeasure] {Q : QuadraticForm ℝ E} (hQ : Q.PosDef)
    (ℓ : E →ₗ[ℝ] ℝ) (c : ℝ) :
    ∃ (r : ℝ≥0∞) (γ : Measure E), r ≠ 0 ∧ r ≠ ⊤ ∧ IsGaussian γ ∧ μ.withDensity (site Q ℓ c) = r • γ := by
  obtain ⟨T, hT⟩ := exists_whitening hQ
  set V := EuclideanSpace ℝ (Fin (Module.finrank ℝ E))
  -- complete the square
  obtain ⟨a, ha⟩ : ∃ a : V, ∀ x, ℓ x = -inner ℝ a (T x) := by
    refine ⟨-(InnerProductSpace.toDual ℝ V).symm (LinearMap.toContinuousLinearMap (ℓ ∘ₗ T.symm.toLinearEquiv.toLinearMap)),
      fun x => ?_⟩
    rw [inner_neg_left, neg_neg, InnerProductSpace.toDual_symm_apply]
    simp
  have hdet : (1 : Matrix (Fin (Module.finrank ℝ E)) (Fin (Module.finrank ℝ E)) ℝ).det ≠ 0 := by simp
  set K : ℝ := Real.exp (‖a‖ ^ 2 / 2 - c + (Module.finrank ℝ E : ℝ) / 2 * Real.log (2 * Real.pi)) with hK
  have hf : ∀ x, site Q ℓ c x = ENNReal.ofReal K * ENNReal.ofReal (gaussianPdf a 1 (T x)) := fun x => by
    have h1 := log_gaussianPdf (m := a) hdet (T x)
    rw [← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_log (gaussianPdf_pos hdet (T x)), ← Real.exp_add,
      site, h1]
    congr 2
    have h2 := norm_sub_sq_real (T x) a
    rw [real_inner_comm] at h2
    simp only [Matrix.det_one, abs_one, Real.log_one, inv_one, map_one, Fintype.card_fin, hT, ha,
      one_apply_eq_self]
    rw [h2]
    ring
  set γ₀ := (stdGaussian V).map fun u => a + toEuclideanCLM (𝕜 := ℝ) (1 : Matrix (Fin _) (Fin _) ℝ) u with hγ₀
  have hγ₀G : IsGaussian γ₀ := by rw [hγ₀, map_affine_eq_multivariateGaussian]; infer_instance
  obtain ⟨k, hk0, hkt, hk⟩ : ∃ k : ℝ≥0∞, k ≠ 0 ∧ k ≠ ⊤ ∧ μ.map T = k • (volume : Measure V) := by
    have : (μ.map T).IsAddHaarMeasure := T.isAddHaarMeasure_map μ
    exact ⟨_, by exact_mod_cast (Measure.addHaarScalarFactor_pos_of_isAddHaarMeasure (μ.map T) volume).ne',
      ENNReal.coe_ne_top, Measure.isAddLeftInvariant_eq_smul (μ.map T) volume⟩
  have hpm : Measurable fun y : V => ENNReal.ofReal (gaussianPdf a 1 y) :=
    (continuous_gaussianPdf (m := a) (A := 1)).measurable.ennreal_ofReal
  refine ⟨k * ENNReal.ofReal K, γ₀.map T.symm, mul_ne_zero hk0 (ENNReal.ofReal_pos.2 (Real.exp_pos _)).ne',
    ENNReal.mul_ne_top hkt ENNReal.ofReal_ne_top, inferInstance, ?_⟩
  refine Measure.ext_of_lintegral _ fun φ hφ => ?_
  have hTm : Measurable T := T.continuous.measurable
  have hTm' : Measurable T.symm := T.symm.continuous.measurable
  have hs : ∀ g : V → ℝ≥0∞, k * ∫⁻ y, g y = ∫⁻ y, g y ∂μ.map T := fun g => by
    rw [hk, lintegral_smul_measure, smul_eq_mul]
  have he : ∫⁻ y, φ (T.symm y) ∂(volume : Measure V).withDensity (fun y => ENNReal.ofReal (gaussianPdf a 1 y)) =
      ∫⁻ y, ((fun y => ENNReal.ofReal (gaussianPdf a 1 y)) * (φ ∘ T.symm)) y :=
    lintegral_withDensity_eq_lintegral_mul _ hpm (hφ.comp hTm')
  rw [lintegral_withDensity_eq_lintegral_mul _ (measurable_site Q ℓ c) hφ, lintegral_smul_measure,
    lintegral_map hφ hTm', hγ₀, map_affine_eq_withDensity hdet, he, smul_eq_mul, mul_assoc,
    ← lintegral_const_mul _ (hpm.mul (hφ.comp hTm')), hs,
    lintegral_map ((hpm.mul (hφ.comp hTm')).const_mul _) hTm]
  refine lintegral_congr fun x => ?_
  simp [hf, mul_assoc]

/-- **A site has finite mass exactly when its quadratic form is positive definite.** -/
theorem lintegral_site_ne_top_iff (μ : Measure E) [μ.IsAddHaarMeasure] {Q : QuadraticForm ℝ E} {ℓ : E →ₗ[ℝ] ℝ}
    {c : ℝ} : ∫⁻ x, site Q ℓ c x ∂μ ≠ ⊤ ↔ Q.PosDef := by
  refine ⟨posDef_of_lintegral_ne_top μ, fun hQ => ?_⟩
  obtain ⟨r, γ, -, hr, hγ, h⟩ := exists_isGaussian_of_posDef μ hQ ℓ c
  rw [← setLIntegral_univ, ← withDensity_apply _ .univ, h]
  simpa using hr

/-! ### Graphs -/

/-- A measure divided by its mass. -/
noncomputable def normalise {X : Type*} [MeasurableSpace X] (ν : Measure X) : Measure X := (ν Set.univ)⁻¹ • ν

/-- The joint measure of a graph with the product of factors `f`, whose variables are confined to the image of
the affine map `a`. The base measure `μ` lives on the free coordinates `S`. Without hard constraints `a` is the
identity; clamping and exact linear constraints give an affine subspace. -/
noncomputable def jointMeasure (μ : Measure S) (a : S →ᵃ[ℝ] E) (f : E → ℝ≥0∞) : Measure E :=
  (μ.withDensity fun s => f (a s)).map a

omit [FiniteDimensional ℝ E] in
theorem measurable_affineMap (a : S →ᵃ[ℝ] E) : Measurable a :=
  a.continuous_of_finiteDimensional.measurable

omit [FiniteDimensional ℝ E] in
theorem isGaussian_map_affine {γ : Measure S} [IsGaussian γ] (a : S →ᵃ[ℝ] E) : IsGaussian (γ.map a) := by
  have h : (a : S → E) = (fun x => x + a 0) ∘ (LinearMap.toContinuousLinearMap a.linear) := by
    ext s; simpa using a.map_vadd 0 s
  rw [h, ← Measure.map_map (measurable_add_const _) (by fun_prop)]
  infer_instance

omit [FiniteDimensional ℝ E] in
/-- A site on an affine subspace is a finite multiple of a Gaussian law, if its mass is finite. -/
theorem exists_isGaussian_jointMeasure (μ : Measure S) [μ.IsAddHaarMeasure] (a : S →ᵃ[ℝ] E) {f : E → ℝ≥0∞}
    (hf : IsSite f) (hZ : jointMeasure μ a f Set.univ ≠ ⊤) :
    ∃ (r : ℝ≥0∞) (γ : Measure E), r ≠ 0 ∧ r ≠ ⊤ ∧ IsGaussian γ ∧ jointMeasure μ a f = r • γ := by
  obtain ⟨Q, ℓ, c, h⟩ := hf.comp_affine a
  have ham : Measurable a := measurable_affineMap a
  rw [jointMeasure, Measure.map_apply ham .univ, Set.preimage_univ, h, withDensity_apply _ .univ,
    setLIntegral_univ, lintegral_site_ne_top_iff] at hZ
  obtain ⟨r, γ, h0, ht, hγ, he⟩ := exists_isGaussian_of_posDef μ hZ ℓ c
  exact ⟨r, γ.map a, h0, ht, isGaussian_map_affine a, by
    rw [jointMeasure, h, he, Measure.map_smul]; exact ham.aemeasurable⟩

theorem normalise_smul {X : Type*} [MeasurableSpace X] {r : ℝ≥0∞} (h0 : r ≠ 0) (ht : r ≠ ⊤) (γ : Measure X)
    [IsProbabilityMeasure γ] : normalise (r • γ) = γ := by
  rw [normalise, smul_smul]
  simp [ENNReal.inv_mul_cancel h0 ht]

omit [FiniteDimensional ℝ E] in
/-- **Linear-Gaussian graphs stay Gaussian.** Factors `φ i` that are sites in the joint variable, any number of
them and wired in any way, and any affine confinement: if the product is normalisable, the joint is a
Gaussian law, possibly degenerate. Its marginals are Gaussian (`isGaussian_marginal`), and fixing some
variables is another affine confinement, so its conditionals are too. -/
theorem isGaussian_graph (μ : Measure S) [μ.IsAddHaarMeasure] (a : S →ᵃ[ℝ] E) {α : Type*} [Fintype α]
    {φ : α → E → ℝ≥0∞} (hφ : ∀ i, IsSite (φ i)) (hZ : jointMeasure μ a (fun x => ∏ i, φ i x) Set.univ ≠ ⊤) :
    IsGaussian (normalise (jointMeasure μ a fun x => ∏ i, φ i x)) := by
  obtain ⟨r, γ, h0, ht, hγ, h⟩ := exists_isGaussian_jointMeasure μ a (isSite_prod _ hφ) hZ
  rw [h, normalise_smul h0 ht]
  exact hγ

omit [FiniteDimensional ℝ E] [FiniteDimensional ℝ F] in
theorem isGaussian_marginal (μ : Measure S) [μ.IsAddHaarMeasure] (a : S →ᵃ[ℝ] E) {α : Type*} [Fintype α]
    {φ : α → E → ℝ≥0∞} (hφ : ∀ i, IsSite (φ i)) (hZ : jointMeasure μ a (fun x => ∏ i, φ i x) Set.univ ≠ ⊤)
    (P : E →L[ℝ] F) : IsGaussian ((normalise (jointMeasure μ a fun x => ∏ i, φ i x)).map P) :=
  have := isGaussian_graph μ a hφ hZ
  inferInstance

/-- **Every section of a normalisable site is normalisable**: if the joint of `(x, y)` has finite mass, so has
the conditional of `x` for every value of `y`, which is therefore Gaussian. -/
theorem isGaussian_section (μ : Measure E) [μ.IsAddHaarMeasure] (ν : Measure F) [ν.IsAddHaarMeasure]
    {f : E × F → ℝ≥0∞} (hf : IsSite f) (hZ : ∫⁻ p, f p ∂μ.prod ν ≠ ⊤) (y : F) :
    IsGaussian (normalise (μ.withDensity fun x => f (x, y))) := by
  obtain ⟨Q, ℓ, c, rfl⟩ := hf
  have hQ := (lintegral_site_ne_top_iff (μ.prod ν)).1 hZ
  let a : E →ᵃ[ℝ] E × F := (LinearMap.inl ℝ E F).toAffineMap + AffineMap.const ℝ E (0, y)
  have ha : ∀ x, a x = (x, y) := fun x => by simp [a]
  obtain ⟨ℓ', c', h⟩ := exists_site_comp_affine Q ℓ c a
  simp only [ha] at h
  have hQ' : (Q.comp a.linear).PosDef := fun x hx => by
    have : a.linear x = (x, 0) := by simp [a]
    rw [QuadraticMap.comp_apply, this]
    exact hQ _ (by simpa using hx)
  obtain ⟨r, γ, h0, ht, hγ, he⟩ := exists_isGaussian_of_posDef μ hQ' ℓ' c'
  rw [h, he, normalise_smul h0 ht]
  exact hγ

/-- A Gaussian law on a finite-dimensional space is the image of a standard normal law under an affine map. -/
theorem exists_affine_stdGaussian (γ : Measure E) [IsGaussian γ] :
    ∃ a : EuclideanSpace ℝ (Fin (Module.finrank ℝ E)) →ᵃ[ℝ] E, γ = (stdGaussian _).map a := by
  set V := EuclideanSpace ℝ (Fin (Module.finrank ℝ E))
  let T : E ≃L[ℝ] V := ContinuousLinearEquiv.ofFinrankEq (by simp [V])
  set γ' := γ.map T with hγ'
  let S : Matrix (Fin (Module.finrank ℝ E)) (Fin (Module.finrank ℝ E)) ℝ :=
    .of fun i j => covarianceBilin γ' (EuclideanSpace.single i 1) (EuclideanSpace.single j 1)
  have hexp : ∀ x : V, x = ∑ i, x i • EuclideanSpace.single i (1 : ℝ) := fun x => by
    ext j; simp [Finset.sum_apply, Pi.single_apply]
  have hbil : ∀ x y : V, covarianceBilin γ' x y = x.ofLp ⬝ᵥ S *ᵥ y.ofLp := fun x y => by
    conv_lhs => rw [hexp x, hexp y]
    simp [dotProduct, mulVec, S, Finset.mul_sum, mul_comm, mul_left_comm]
    exact Finset.sum_comm
  have hS : S.PosSemidef := by
    refine Matrix.PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun x => ?_
    · ext i j
      simp only [S, conjTranspose_apply, of_apply, star_trivial]
      exact covarianceBilin_comm _ _
    · have h := (isPosSemidef_covarianceBilin (μ := γ')).nonneg (WithLp.toLp 2 x)
      simpa [hbil] using h
  have h1 : γ' = multivariateGaussian (∫ x, x ∂γ') S := by
    refine IsGaussian.ext (by rw [integral_id_multivariateGaussian']; rfl) ?_
    ext x y
    rw [covarianceBilin_multivariateGaussian hS, hbil]
  refine ⟨T.symm.toLinearEquiv.toLinearMap.toAffineMap.comp ((toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt S)).toLinearMap.toAffineMap +
    AffineMap.const ℝ V (∫ x, x ∂γ')), ?_⟩
  have h2 : γ = γ'.map T.symm := by
    rw [hγ', Measure.map_map (by fun_prop) (by fun_prop)]; simp
  rw [h2]
  conv_lhs => rw [h1]
  rw [multivariateGaussian, Measure.map_map (by fun_prop) (by fun_prop)]
  congr 1
  ext u
  simp [add_comm]
  rfl

/-- **A Gaussian prior times sites is Gaussian**, also for a prior without a density: a Dirac law, or a law on an
affine subspace. -/
theorem isGaussian_tilt (γ : Measure E) [IsGaussian γ] {f : E → ℝ≥0∞} (hf : IsSite f)
    (hZ : ∫⁻ x, f x ∂γ ≠ ⊤) : IsGaussian (normalise (γ.withDensity f)) := by
  obtain ⟨a, ha⟩ := exists_affine_stdGaussian γ
  set V := EuclideanSpace ℝ (Fin (Module.finrank ℝ E))
  have ham : Measurable a := measurable_affineMap a
  have hstd : (stdGaussian V) = volume.withDensity fun x => ENNReal.ofReal (gaussianPdf (0 : V) 1 x) := by
    rw [← map_affine_eq_withDensity (by simp)]; simp; rfl
  obtain ⟨g, hg, hgs⟩ : ∃ g : V → ℝ≥0∞, IsSite g ∧ stdGaussian V = volume.withDensity g := by
    refine ⟨_, ⟨(1 / 2 : ℝ) • LinearMap.BilinMap.toQuadraticMap (innerₗ V), 0,
      (Module.finrank ℝ E : ℝ) / 2 * Real.log (2 * Real.pi), funext fun x => ?_⟩, hstd⟩
    rw [site, ← Real.exp_log (gaussianPdf_pos (by simp) x), log_gaussianPdf (by simp)]
    congr 2
    simp
    ring
  have hfm := hf.measurable
  have h1 : γ.withDensity f = (volume.withDensity fun s => g s * f (a s)).map a := by
    refine Measure.ext_of_lintegral _ fun φ hφ => ?_
    have h2 := lintegral_withDensity_eq_lintegral_mul volume (hg.measurable.mul (hfm.comp ham)) (hφ.comp ham)
    have h3 := lintegral_withDensity_eq_lintegral_mul volume hg.measurable ((hfm.mul hφ).comp ham)
    rw [lintegral_withDensity_eq_lintegral_mul _ hfm hφ, lintegral_map hφ ham]
    conv_lhs => rw [ha, lintegral_map (hfm.mul hφ) ham, hgs]
    refine h3.trans (Eq.trans ?_ h2.symm)
    exact lintegral_congr fun s => by simp [mul_assoc]
  obtain ⟨Q, ℓ, c, h⟩ := hg.mul (hf.comp_affine a)
  have hQ : Q.PosDef := by
    rw [← lintegral_site_ne_top_iff (ℓ := ℓ) (c := c) volume, ← h, ← setLIntegral_univ, ← withDensity_apply _ .univ]
    rw [← setLIntegral_univ, ← withDensity_apply _ .univ, h1, Measure.map_apply ham .univ, Set.preimage_univ] at hZ
    exact hZ
  obtain ⟨r, γ₁, h0, ht, hγ₁, he⟩ := exists_isGaussian_of_posDef volume hQ ℓ c
  have hG : IsGaussian (γ₁.map a) := isGaussian_map_affine a
  rw [h1, h, he, Measure.map_smul _ ham.aemeasurable, normalise_smul h0 ht]
  exact hG

/-! ### Integrating a variable out -/

omit [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] [MeasurableSpace F] [BorelSpace F] in
/-- Completing the square in `y`: a shift `L x` of `y` separates the two variables. -/
theorem exists_schur {Q : QuadraticForm ℝ (E × F)} (hQ : (Q.comp (LinearMap.inr ℝ E F)).PosDef) :
    ∃ L : E →ₗ[ℝ] F, ∀ x y, Q (x, y + L x) = Q (x, L x) + Q (0, y) := by
  set B := QuadraticMap.polarBilin Q
  let G : F →ₗ[ℝ] Module.Dual ℝ F := (B.compl₁₂ (LinearMap.inr ℝ E F) (LinearMap.inr ℝ E F))
  have hG : Function.Injective G := by
    rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
    intro y hy
    by_contra h0
    have h1 : G y y = 2 * Q (0, y) := by
      simp [G, B, QuadraticMap.polar_self]
    have h2 : 0 < Q (0, y) := hQ y h0
    rw [hy] at h1
    simp at h1
    linarith
  have hfin : Module.finrank ℝ F = Module.finrank ℝ (Module.Dual ℝ F) := Subspace.dual_finrank_eq.symm
  let e := LinearEquiv.ofInjectiveOfFinrankEq G hG hfin
  let C : E →ₗ[ℝ] Module.Dual ℝ F := B.compl₁₂ (LinearMap.inl ℝ E F) (LinearMap.inr ℝ E F)
  refine ⟨-(e.symm.toLinearMap ∘ₗ C), fun x y => ?_⟩
  set L := -(e.symm.toLinearMap ∘ₗ C) with hL
  have h1 : G (L x) = -C x := by
    have : G (e.symm (C x)) = C x := e.apply_symm_apply (C x)
    simp [hL, this]
  have h2 : QuadraticMap.polar Q (x, L x) (0, y) = 0 := by
    have h3 := LinearMap.congr_fun h1 y
    have h4 : ((x, L x) : E × F) = (x, 0) + (0, L x) := by simp
    rw [h4, QuadraticMap.polar_add_left]
    have h5 : G (L x) y = QuadraticMap.polar Q (0, L x) (0, y) := rfl
    have h6 : C x y = QuadraticMap.polar Q (x, 0) (0, y) := rfl
    rw [← h5, ← h6, h3]
    simp
  have h3 : ((x, y + L x) : E × F) = (x, L x) + (0, y) := by simp [add_comm]
  rw [h3, QuadraticMap.map_add Q, h2, add_zero]

omit [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] in
/-- **Integrating a variable out of a site gives a site**, if the form is positive definite in that variable. The
new form is the least value of the old one over `y`, so it is nonnegative if the old one was. -/
theorem exists_marginal_site (ν : Measure F) [ν.IsAddHaarMeasure] {Q : QuadraticForm ℝ (E × F)}
    (hQ : (Q.comp (LinearMap.inr ℝ E F)).PosDef) (ℓ : E × F →ₗ[ℝ] ℝ) (c : ℝ) :
    ∃ Q' ℓ' c', (∀ x, ∫⁻ y, site Q ℓ c (x, y) ∂ν = site Q' ℓ' c' x) ∧ ∀ x, ∃ y, Q' x = Q (x, y) := by
  obtain ⟨L, hL⟩ := exists_schur hQ
  let P : E →ₗ[ℝ] E × F := LinearMap.id.prod L
  set Z := ∫⁻ y, site (Q.comp (LinearMap.inr ℝ E F)) (ℓ ∘ₗ LinearMap.inr ℝ E F) 0 y ∂ν with hZ
  have hZt : Z ≠ ⊤ := (lintegral_site_ne_top_iff ν).2 hQ
  have hZ0 : Z ≠ 0 := by
    have hm := measurable_site (Q.comp (LinearMap.inr ℝ E F)) (ℓ ∘ₗ LinearMap.inr ℝ E F) 0
    rw [hZ, ← pos_iff_ne_zero, lintegral_pos_iff_support hm,
      Set.eq_univ_of_forall (s := Function.support _) fun x => (site_pos _ _ _ x).ne']
    exact Measure.measure_univ_pos.2 (NeZero.ne ν)
  have key : ∀ x, ∫⁻ y, site Q ℓ c (x, y) ∂ν = Z * site (Q.comp P) (ℓ ∘ₗ P) c x := fun x => by
    rw [← lintegral_add_right_eq_self _ (L x), hZ, ← lintegral_mul_const _ (measurable_site _ _ _)]
    refine lintegral_congr fun y => ?_
    have h3 : ((x, y + L x) : E × F) = P x + (0, y) := by simp [P, add_comm]
    have h4 : ℓ (x, y + L x) = ℓ (P x) + ℓ (0, y) := by rw [h3, map_add]
    have h5 : Q (x, y + L x) = Q (P x) + Q (0, y) := hL x y
    rw [site, site, site, ← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add, h4, h5]
    congr 2
    simp [QuadraticMap.comp_apply]
    ring
  refine ⟨Q.comp P, ℓ ∘ₗ P, c - Real.log Z.toReal, fun x => ?_, fun x => ⟨L x, rfl⟩⟩
  rw [key, mul_site hZ0 hZt]

end Lenticulum
