import Lenticulum.BlockClocks
import Lenticulum.FeedbackSchedules

/-!
# The reverse kernels of independent block noise, for any law of the data

Vault note: `Relation and Clock Experiments`, §8 (F26), part 2. The clean law `μ` on `ι → ℝ` is any probability measure. A state has one decay `α i` for every coordinate:
`x i = α i * z i + √(1 - α i ^ 2) * ε i` with the clean state `z`. A reverse step from the decays `α` to `a` draws the clean state from its posterior given `x`, and then the state at the
decays `a` from its law given both.

* `reverse_exact`: this kernel inverts the diffusion from `a` to `α`.
* `reverse_comp_apply`: reverse steps compose at **every** state, not only almost everywhere, also if a step leaves some coordinates alone.
* `block_feedback`: so the law of the end is the exact one when the next clocks are chosen from everything known so far.
-/

open MeasureTheory ProbabilityTheory Complex
open scoped ENNReal NNReal

namespace Lenticulum.BlockReverse

/-! ### One coordinate -/

/-- The variance of the noise at the decay `t`. -/
noncomputable def noiseVar (t : ℝ) : ℝ≥0 := (1 - t ^ 2).toNNReal

/-- The weight of the noisy state in the law of the state at the decay `a`, given the state at the decay `α` and the clean state. -/
noncomputable def noisyWeight (α a : ℝ) : ℝ := α / a * (1 - a ^ 2) / (1 - α ^ 2)

/-- The weight of the clean state. -/
noncomputable def cleanWeight (α a : ℝ) : ℝ := a * (1 - (α / a) ^ 2) / (1 - α ^ 2)

/-- The variance of that law. -/
noncomputable def bridgeVar (α a : ℝ) : ℝ≥0 := ((1 - a ^ 2) * (1 - (α / a) ^ 2) / (1 - α ^ 2)).toNNReal

/-- A step of one coordinate. -/
structure Step (α a : ℝ) : Prop where
  pos : 0 < α
  lt : α < 1
  le : α ≤ a
  le_one : a ≤ 1

/-- Completing the square, for the exponents of `pdf_bayes`. -/
theorem square_bayes {A R V r : ℝ} (hA : A ≠ 0) (hR : R ≠ 0) (hV : V ≠ 0) (e : V = A * r ^ 2 + R) (m x y : ℝ) :
    -(x - r * m) ^ 2 / (2 * V) + -(y - (r * A / V * x + R / V * m)) ^ 2 / (2 * (A * R / V)) = -(y - m) ^ 2 / (2 * A) + -(x - r * y) ^ 2 / (2 * R) := by
  have h1 : y - (r * A / V * x + R / V * m) = (V * y - r * A * x - R * m) / V := by field_simp; ring
  rw [h1]
  field_simp
  rw [e]
  ring

/-- Bayes' formula for real Gaussian densities: the prior `N(m, A)` and the observation `x ~ N(r y, R)`. -/
theorem pdfReal_bayes {A R V D : ℝ≥0} (hA : 0 < A) (hR : 0 < R) {r : ℝ} (hV : (V : ℝ) = A * r ^ 2 + R) (hD : (D : ℝ) = A * R / V) (m x y : ℝ) :
    gaussianPDFReal (r * m) V x * gaussianPDFReal (r * A / V * x + R / V * m) D y = gaussianPDFReal m A y * gaussianPDFReal (r * y) R x := by
  have hA' : (0 : ℝ) < A := hA
  have hR' : (0 : ℝ) < R := hR
  have hV' : (0 : ℝ) < V := by rw [hV]; positivity
  simp only [gaussianPDFReal]
  rw [mul_mul_mul_comm _ (Real.exp _), mul_mul_mul_comm _ (Real.exp _), ← Real.exp_add, ← Real.exp_add, hD, square_bayes hA'.ne' hR'.ne' hV'.ne' hV m x y]
  congr 1
  rw [← mul_inv, ← mul_inv, ← Real.sqrt_mul (by positivity), ← Real.sqrt_mul (by positivity)]
  congr 2
  field_simp

section Scalar

variable {α a b : ℝ} (h : Step α a)
include h

theorem Step.pos' : 0 < a := h.pos.trans_le h.le
theorem Step.noise_pos : 0 < 1 - α ^ 2 := by nlinarith [h.pos, h.lt]
theorem Step.noise_nonneg : 0 ≤ 1 - a ^ 2 := by nlinarith [h.pos', h.le_one]
theorem Step.ratio_nonneg : 0 ≤ 1 - (α / a) ^ 2 := by
  have h1 : 0 ≤ α / a := (div_pos h.pos h.pos').le
  have h2 : α / a ≤ 1 := (div_le_one h.pos').2 h.le
  nlinarith

theorem Step.coe_noiseVar : (noiseVar α : ℝ) = 1 - α ^ 2 := Real.coe_toNNReal _ h.noise_pos.le
theorem Step.coe_noiseVar' : (noiseVar a : ℝ) = 1 - a ^ 2 := Real.coe_toNNReal _ h.noise_nonneg
theorem Step.coe_noiseVar_ratio : (noiseVar (α / a) : ℝ) = 1 - (α / a) ^ 2 := Real.coe_toNNReal _ h.ratio_nonneg
theorem Step.coe_bridgeVar : (bridgeVar α a : ℝ) = (1 - a ^ 2) * (1 - (α / a) ^ 2) / (1 - α ^ 2) :=
  Real.coe_toNNReal _ (div_nonneg (mul_nonneg h.noise_nonneg h.ratio_nonneg) h.noise_pos.le)

theorem Step.noiseVar_ne : noiseVar α ≠ 0 := fun h0 => h.noise_pos.ne' (by rw [← h.coe_noiseVar, h0]; rfl)

/-- The law of a coordinate at the decay `a`, given the noisy one `x` and the clean one `z`, after a further step. -/
theorem bridge_bind (h' : Step a b) (x z : ℝ) :
    (gaussianReal (noisyWeight α a * x + cleanWeight α a * z) (bridgeVar α a)).bind
      (fun y => gaussianReal (noisyWeight a b * y + cleanWeight a b * z) (bridgeVar a b)) =
      gaussianReal (noisyWeight α b * x + cleanWeight α b * z) (bridgeVar α b) := by
  have h'' : Step α b := ⟨h.pos, h.lt, h.le.trans h'.le, h'.le_one⟩
  have ha := h.pos'.ne'
  have hb := h'.pos'.ne'
  have n1 := h.noise_pos.ne'
  have n2 := h'.noise_pos.ne'
  have e : ∀ y, gaussianReal (noisyWeight a b * y + cleanWeight a b * z) (bridgeVar a b) =
      (gaussianReal (noisyWeight a b * y) (bridgeVar a b)).map (· + cleanWeight a b * z) := fun y => (gaussianReal_map_add_const _).symm
  have hm : Measurable fun y : ℝ => gaussianReal (noisyWeight a b * y) (bridgeVar a b) :=
    measurable_gaussianReal.comp ((measurable_const.mul measurable_id).prodMk measurable_const)
  have e2 : (gaussianReal (noisyWeight α a * x + cleanWeight α a * z) (bridgeVar α a)).bind
      (fun y => (gaussianReal (noisyWeight a b * y) (bridgeVar a b)).map (· + cleanWeight a b * z)) =
      ((gaussianReal (noisyWeight α a * x + cleanWeight α a * z) (bridgeVar α a)).bind fun y => gaussianReal (noisyWeight a b * y) (bridgeVar a b)).map
        (· + cleanWeight a b * z) := by
    ext s hs
    have hf : Measurable fun t : ℝ => t + cleanWeight a b * z := by fun_prop
    have hm2 : Measurable fun y : ℝ => (gaussianReal (noisyWeight a b * y) (bridgeVar a b)).map (· + cleanWeight a b * z) :=
      (Measure.measurable_map _ hf).comp hm
    rw [Measure.map_apply hf hs, Measure.bind_apply hs hm2.aemeasurable, Measure.bind_apply (hf hs) hm.aemeasurable]
    simp only [Measure.map_apply hf hs]
  simp only [e]
  rw [e2, BlockClocks.gaussian_step, gaussianReal_map_add_const]
  congr 1
  · simp only [noisyWeight, cleanWeight]
    field_simp
    ring
  · refine NNReal.coe_injective ?_
    rw [NNReal.coe_add, NNReal.coe_mul, NNReal.coe_mk, h.coe_bridgeVar, h'.coe_bridgeVar, h''.coe_bridgeVar, noisyWeight]
    field_simp
    ring

/-- Bayes' formula for the densities of one coordinate, if the step changes it and stays noisy. -/
theorem pdf_bayes (hlt : α < a) (ha1 : a < 1) (x y z : ℝ) :
    gaussianPDF (α * z) (noiseVar α) x * gaussianPDF (noisyWeight α a * x + cleanWeight α a * z) (bridgeVar α a) y =
      gaussianPDF (a * z) (noiseVar a) y * gaussianPDF (α / a * y) (noiseVar (α / a)) x := by
  have ha := h.pos'
  have p1 := h.noise_pos
  have p2 : 0 < 1 - a ^ 2 := by nlinarith
  have p3 : 0 < 1 - (α / a) ^ 2 := by
    have : α / a < 1 := (div_lt_one ha).2 hlt
    nlinarith [div_pos h.pos ha]
  have hv : (noiseVar α : ℝ) = noiseVar a * (α / a) ^ 2 + noiseVar (α / a) := by
    rw [h.coe_noiseVar, h.coe_noiseVar', h.coe_noiseVar_ratio]; field_simp; ring
  have hd : (bridgeVar α a : ℝ) = noiseVar a * noiseVar (α / a) / noiseVar α := by
    rw [h.coe_noiseVar, h.coe_noiseVar', h.coe_noiseVar_ratio, h.coe_bridgeVar]
  have hA : 0 < noiseVar a := Real.toNNReal_pos.2 p2
  have hR : 0 < noiseVar (α / a) := Real.toNNReal_pos.2 p3
  have e1 : α / a * (a * z) = α * z := by field_simp
  have e2 : α / a * (noiseVar a : ℝ) / noiseVar α * x + noiseVar (α / a) / noiseVar α * (a * z) = noisyWeight α a * x + cleanWeight α a * z := by
    rw [h.coe_noiseVar, h.coe_noiseVar', h.coe_noiseVar_ratio, noisyWeight, cleanWeight]; ring
  have key := pdfReal_bayes hA hR hv hd (a * z) x y
  rw [e1, e2] at key
  rw [gaussianPDF, gaussianPDF, gaussianPDF, gaussianPDF, ← ENNReal.ofReal_mul (gaussianPDFReal_nonneg _ _ _), ← ENNReal.ofReal_mul (gaussianPDFReal_nonneg _ _ _), key]

/-- What the clean state sees of a step: the density of the new state times a measure that does not depend on the clean state. -/
theorem exists_reference (hs : a < 1) (x : ℝ) : ∃ ρ : Measure ℝ, SigmaFinite ρ ∧ ∀ z,
    gaussianPDF (α * z) (noiseVar α) x • gaussianReal (noisyWeight α a * x + cleanWeight α a * z) (bridgeVar α a) =
      ρ.withDensity (gaussianPDF (a * z) (noiseVar a)) := by
  have ha := h.pos'
  rcases h.le.eq_or_lt with heq | hlt
  · subst heq
    have e1 : noisyWeight α α = 1 := by rw [noisyWeight, div_self ha.ne', one_mul, div_self h.noise_pos.ne']
    have e2 : cleanWeight α α = 0 := by rw [cleanWeight, div_self ha.ne']; simp
    have e3 : bridgeVar α α = 0 := by rw [bridgeVar, div_self ha.ne']; simp
    refine ⟨Measure.dirac x, inferInstance, fun z => ?_⟩
    rw [e1, e2, e3, gaussianReal_zero_var, one_mul, zero_mul, add_zero]
    ext s hs
    classical
    rw [withDensity_apply _ hs, _root_.smul_apply, smul_eq_mul, Measure.dirac_apply' _ hs, setLIntegral_dirac' (measurable_gaussianPDF _ _) hs]
    by_cases hx : x ∈ s <;> simp [hx]
  · have hv : bridgeVar α a ≠ 0 := by
      have p2 : 0 < 1 - a ^ 2 := by nlinarith
      have p3 : 0 < 1 - (α / a) ^ 2 := by
        have : α / a < 1 := (div_lt_one ha).2 hlt
        nlinarith [div_pos h.pos ha]
      exact (Real.toNNReal_pos.2 (div_pos (mul_pos p2 p3) h.noise_pos)).ne'
    have hm : Measurable fun y => gaussianPDF (α / a * y) (noiseVar (α / a)) x := by
      simp only [gaussianPDF, gaussianPDFReal]; fun_prop
    obtain ⟨g, hg⟩ : ∃ g : ℝ → ℝ≥0∞, g = fun y => gaussianPDF (α / a * y) (noiseVar (α / a)) x := ⟨_, rfl⟩
    rw [← hg] at hm
    have hσ : SigmaFinite (volume.withDensity g) := SigmaFinite.withDensity_of_ne_top (.of_forall fun y => by rw [hg]; exact gaussianPDF_lt_top.ne)
    refine ⟨volume.withDensity g, hσ, fun z => ?_⟩
    rw [gaussianReal_of_var_ne_zero _ hv, ← withDensity_smul _ (measurable_gaussianPDF _ _), ← withDensity_mul _ hm (measurable_gaussianPDF _ _)]
    congr 1
    funext y
    simp only [Pi.smul_apply, Pi.mul_apply, smul_eq_mul]
    rw [pdf_bayes h hlt hs, mul_comm, hg]

/-- The two orders of drawing the states at the decays `a` and `α` of one coordinate, given its clean state. -/
theorem bridge_exact_real (z : ℝ) :
    ∀ f : ℝ → ℝ → ℝ≥0∞, Measurable (Function.uncurry f) →
    ∫⁻ y, ∫⁻ x, f x y ∂gaussianReal (α / a * y) (noiseVar (α / a)) ∂gaussianReal (a * z) (noiseVar a) =
      ∫⁻ x, ∫⁻ y, f x y ∂gaussianReal (noisyWeight α a * x + cleanWeight α a * z) (bridgeVar α a) ∂gaussianReal (α * z) (noiseVar α) := by
  intro f hf
  have ha := h.pos'
  have hx : ∀ y, Measurable fun x => f x y := fun y => hf.comp (measurable_id.prodMk measurable_const)
  have hy : ∀ x, Measurable fun y => f x y := fun x => hf.comp (measurable_const.prodMk measurable_id)
  rcases h.le_one.eq_or_lt with h1 | h1
  · subst h1
    have e1 : noiseVar 1 = 0 := by simp [noiseVar]
    have e2 : noisyWeight α 1 = 0 := by simp [noisyWeight]
    have e3 : cleanWeight α 1 = 1 := by rw [cleanWeight, div_one, one_mul, div_self h.noise_pos.ne']
    have e4 : bridgeVar α 1 = 0 := by simp [bridgeVar]
    have hm : Measurable fun y => ∫⁻ x, f x y ∂gaussianReal (α / 1 * y) (noiseVar (α / 1)) := by
      have hk : Measurable fun y : ℝ => gaussianReal (α / 1 * y) (noiseVar (α / 1)) :=
        measurable_gaussianReal.comp ((measurable_const.mul measurable_id).prodMk measurable_const)
      let κ : Kernel ℝ ℝ := ⟨_, hk⟩
      have : IsMarkovKernel κ := ⟨fun y => by change IsProbabilityMeasure (gaussianReal _ _); infer_instance⟩
      exact Measurable.lintegral_kernel_prod_right' (κ := κ) (f := fun p : ℝ × ℝ => f p.2 p.1) (hf.comp measurable_swap)
    simp only [e1, e2, e3, e4, gaussianReal_zero_var, one_mul, zero_mul, zero_add]
    rw [lintegral_dirac' _ hm, div_one]
    refine lintegral_congr fun x => ?_
    rw [lintegral_dirac' _ (hy _)]
  rcases h.le.eq_or_lt with heq | hlt
  · subst heq
    have e1 : noisyWeight α α = 1 := by rw [noisyWeight, div_self ha.ne', one_mul, div_self h.noise_pos.ne']
    have e2 : cleanWeight α α = 0 := by rw [cleanWeight, div_self ha.ne']; simp
    have e3 : bridgeVar α α = 0 := by rw [bridgeVar, div_self ha.ne']; simp
    have e5 : noiseVar 1 = 0 := by simp [noiseVar]
    simp only [e1, e2, e3, e5, div_self ha.ne', gaussianReal_zero_var, one_mul, zero_mul, add_zero]
    refine lintegral_congr fun x => ?_
    rw [lintegral_dirac' _ (hx _), lintegral_dirac' _ (hy _)]
  · have p2 : 0 < 1 - a ^ 2 := by nlinarith
    have p3 : 0 < 1 - (α / a) ^ 2 := by
      have : α / a < 1 := (div_lt_one ha).2 hlt
      nlinarith [div_pos h.pos ha]
    have v1 : bridgeVar α a ≠ 0 := (Real.toNNReal_pos.2 (div_pos (mul_pos p2 p3) h.noise_pos)).ne'
    have v2 : noiseVar a ≠ 0 := (Real.toNNReal_pos.2 p2).ne'
    have v3 : noiseVar (α / a) ≠ 0 := (Real.toNNReal_pos.2 p3).ne'
    have e1 : ∀ (m : ℝ) {v : ℝ≥0}, v ≠ 0 → ∀ g : ℝ → ℝ≥0∞, ∫⁻ t, g t ∂gaussianReal m v = ∫⁻ t, gaussianPDF m v t * g t := fun m v hv g => by
      rw [gaussianReal_of_var_ne_zero _ hv, lintegral_withDensity_eq_lintegral_mul_non_measurable _ (measurable_gaussianPDF _ _)
        (.of_forall fun t => gaussianPDF_lt_top)]
      rfl
    simp only [e1 _ v1, e1 _ v2, e1 _ v3, e1 _ h.noiseVar_ne]
    simp only [← lintegral_const_mul' _ _ gaussianPDF_lt_top.ne, ← mul_assoc]
    rw [lintegral_lintegral_swap]
    · refine lintegral_congr fun x => lintegral_congr fun y => ?_
      rw [pdf_bayes h hlt h1]
    · refine Measurable.aemeasurable ?_
      refine Measurable.mul ?_ (hf.comp measurable_swap)
      simp only [gaussianPDF, gaussianPDFReal]
      fun_prop

end Scalar

/-! ### Products -/

/-- A product of functions of separate coordinates integrates to the product, for σ-finite measures. -/
theorem lintegral_fin_prod : ∀ {n : ℕ} (ν : Fin n → Measure ℝ) [∀ i, SigmaFinite (ν i)] {f : Fin n → ℝ → ℝ≥0∞}, (∀ i, Measurable (f i)) →
    ∫⁻ x, ∏ i, f i (x i) ∂Measure.pi ν = ∏ i, ∫⁻ t, f i t ∂ν i
  | 0, ν, _, f, _ => by simp
  | n + 1, ν, _, f, hf => by
    have h1 := ((measurePreserving_piFinSuccAbove ν 0).symm).lintegral_comp (f := fun x => ∏ i, f i (x i))
      (Finset.measurable_prod _ fun i _ => (hf i).comp (measurable_pi_apply i))
    rw [← h1]
    have h2 : ∀ p : ℝ × (Fin n → ℝ), ∏ i, f i ((MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) 0).symm p i) = f 0 p.1 * ∏ i, f i.succ (p.2 i) := fun p => by
      rw [Fin.prod_univ_succ]
      simp [MeasurableEquiv.piFinSuccAbove]
    simp only [h2]
    have hm : Measurable fun x : Fin n → ℝ => ∏ i, f i.succ (x i) := Finset.measurable_prod _ fun i _ => (hf i.succ).comp (measurable_pi_apply i)
    have h3 := lintegral_prod_mul (μ := ν 0) (ν := Measure.pi fun j : Fin n => ν (Fin.succAbove 0 j)) (hf 0).aemeasurable hm.aemeasurable
    refine h3.trans ?_
    rw [Fin.prod_univ_succ]
    congr 1
    exact lintegral_fin_prod (fun i => ν i.succ) fun i => hf i.succ

variable {ι : Type*} [Fintype ι]

theorem lintegral_prod_pi (ν : ι → Measure ℝ) [∀ i, SigmaFinite (ν i)] {f : ι → ℝ → ℝ≥0∞} (hf : ∀ i, Measurable (f i)) :
    ∫⁻ x, ∏ i, f i (x i) ∂Measure.pi ν = ∏ i, ∫⁻ t, f i t ∂ν i := by
  let e := (Fintype.equivFin ι).symm
  have hm : Measurable fun x : ι → ℝ => ∏ i, f i (x i) := Finset.measurable_prod _ fun i _ => (hf i).comp (measurable_pi_apply i)
  rw [← (measurePreserving_piCongrLeft ν e).lintegral_comp hm]
  have h : ∀ x : Fin (Fintype.card ι) → ℝ, ∏ i, f i (MeasurableEquiv.piCongrLeft (fun _ => ℝ) e x i) = ∏ j, f (e j) (x j) := fun x => by
    rw [← e.prod_comp]
    refine Finset.prod_congr rfl fun j _ => ?_
    rw [MeasurableEquiv.coe_piCongrLeft, Equiv.piCongrLeft_apply_apply]
  simp only [h]
  rw [lintegral_fin_prod (fun j => ν (e j)) fun j => hf (e j), e.prod_comp (fun i => ∫⁻ t, f i t ∂ν i)]

/-- Densities of products. -/
theorem withDensity_pi (ν : ι → Measure ℝ) [∀ i, SigmaFinite (ν i)] {f : ι → ℝ → ℝ≥0∞} (hf : ∀ i, Measurable (f i))
    [∀ i, SigmaFinite ((ν i).withDensity (f i))] :
    (Measure.pi ν).withDensity (fun x => ∏ i, f i (x i)) = Measure.pi fun i => (ν i).withDensity (f i) := by
  symm
  refine Measure.pi_eq fun s hs => ?_
  rw [withDensity_apply _ (MeasurableSet.univ_pi hs), Measure.restrict_pi_pi, lintegral_prod_pi _ hf]
  exact Finset.prod_congr rfl fun i _ => (withDensity_apply _ (hs i)).symm

/-- Constants of products. -/
theorem smul_pi (ν : ι → Measure ℝ) [∀ i, SigmaFinite (ν i)] (c : ι → ℝ≥0∞) [∀ i, SigmaFinite (c i • ν i)] :
    (∏ i, c i) • Measure.pi ν = Measure.pi fun i => c i • ν i := by
  symm
  refine Measure.pi_eq fun s hs => ?_
  rw [_root_.smul_apply, Measure.pi_pi, smul_eq_mul, ← Finset.prod_mul_distrib]
  rfl

/-! ### The kernels -/

/-- The density of the noisy state `x` at the decays `α`, given the clean state `z`. -/
noncomputable def likelihood (α z x : ι → ℝ) : ℝ≥0∞ := ∏ i, gaussianPDF (α i * z i) (noiseVar (α i)) (x i)

/-- The density of the noisy state. -/
noncomputable def evidence (μ : Measure (ι → ℝ)) (α x : ι → ℝ) : ℝ≥0∞ := ∫⁻ z, likelihood α z x ∂μ

theorem measurable_likelihood : Measurable fun p : ((ι → ℝ) × (ι → ℝ)) × (ι → ℝ) => likelihood p.1.1 p.2 p.1.2 := by
  refine Finset.measurable_prod _ fun i _ => ?_
  simp only [gaussianPDF, gaussianPDFReal, noiseVar]
  fun_prop

theorem measurable_likelihood_clean (α x : ι → ℝ) : Measurable fun z => likelihood α z x := by
  refine Finset.measurable_prod _ fun i _ => ?_
  simp only [gaussianPDF, gaussianPDFReal]
  fun_prop

theorem measurable_likelihood_noisy (α z : ι → ℝ) : Measurable fun x => likelihood α z x :=
  Finset.measurable_prod _ fun i _ => (measurable_gaussianPDF _ _).comp (measurable_pi_apply i)

/-- For a fixed clock, jointly in the clean and the noisy state. -/
theorem measurable_likelihood_pair (α : ι → ℝ) : Measurable fun p : (ι → ℝ) × (ι → ℝ) => likelihood α p.1 p.2 := by
  refine Finset.measurable_prod _ fun i _ => ?_
  simp only [gaussianPDF, gaussianPDFReal]
  fun_prop

variable (μ : Measure (ι → ℝ)) [IsProbabilityMeasure μ]

theorem measurable_evidence : Measurable fun p : (ι → ℝ) × (ι → ℝ) => evidence μ p.1 p.2 :=
  measurable_likelihood.lintegral_prod_right'

theorem gaussianPDF_le (m : ℝ) (v : ℝ≥0) (x : ℝ) : gaussianPDF m v x ≤ ENNReal.ofReal (√(2 * Real.pi * v))⁻¹ := by
  refine ENNReal.ofReal_le_ofReal ?_
  rw [gaussianPDFReal]
  refine mul_le_of_le_one_right (by positivity) (Real.exp_le_one_iff.2 ?_)
  exact div_nonpos_of_nonpos_of_nonneg (neg_nonpos.2 (sq_nonneg _)) (by positivity)

theorem evidence_ne_top (α x : ι → ℝ) : evidence μ α x ≠ ∞ := by
  refine ne_top_of_le_ne_top (b := ∏ i, ENNReal.ofReal (√(2 * Real.pi * noiseVar (α i)))⁻¹) (ENNReal.prod_ne_top fun i _ => ENNReal.ofReal_ne_top) ?_
  calc _ ≤ ∫⁻ _, ∏ i, ENNReal.ofReal (√(2 * Real.pi * noiseVar (α i)))⁻¹ ∂μ :=
        lintegral_mono fun z => Finset.prod_le_prod fun i _ => gaussianPDF_le _ _ _
    _ = _ := by simp

theorem evidence_ne_zero {α : ι → ℝ} (h : ∀ i, noiseVar (α i) ≠ 0) (x : ι → ℝ) : evidence μ α x ≠ 0 := by
  intro h0
  rw [evidence, lintegral_eq_zero_iff (measurable_likelihood_clean α x)] at h0
  obtain ⟨z, hz⟩ := h0.exists
  exact (Finset.prod_ne_zero_iff.2 fun i _ => (gaussianPDF_pos _ (h i) _).ne') hz

open Classical in
/-- The posterior of the clean state given the decays and the noisy state. Where the noisy state has no positive density, which does not happen while every coordinate is noisy,
the value is arbitrary. -/
noncomputable def posterior : Kernel ((ι → ℝ) × (ι → ℝ)) (ι → ℝ) where
  toFun p := if evidence μ p.1 p.2 = 0 then Measure.dirac 0 else (evidence μ p.1 p.2)⁻¹ • μ.withDensity fun z => likelihood p.1 z p.2
  measurable' := by
    refine Measurable.ite (measurable_evidence μ (measurableSet_singleton 0)) measurable_const ?_
    refine Measure.measurable_of_measurable_coe _ fun s hs => ?_
    have e : ∀ p : (ι → ℝ) × (ι → ℝ), ((evidence μ p.1 p.2)⁻¹ • μ.withDensity fun z => likelihood p.1 z p.2) s =
        (evidence μ p.1 p.2)⁻¹ * ∫⁻ z in s, likelihood p.1 z p.2 ∂μ := fun p => by
      rw [_root_.smul_apply, smul_eq_mul, withDensity_apply _ hs]
    simp only [e]
    exact (measurable_evidence μ).inv.mul measurable_likelihood.lintegral_prod_right'

theorem posterior_apply {α x : ι → ℝ} (h : evidence μ α x ≠ 0) :
    posterior μ (α, x) = (evidence μ α x)⁻¹ • μ.withDensity fun z => likelihood α z x := ite_eq_right h

instance : IsMarkovKernel (posterior μ) := ⟨fun p => by
  by_cases h : evidence μ p.1 p.2 = 0
  · have : posterior μ p = Measure.dirac 0 := ite_eq_left h
    rw [this]; infer_instance
  · refine ⟨?_⟩
    rw [show posterior μ p = _ from posterior_apply μ h, _root_.smul_apply, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ, smul_eq_mul]
    exact ENNReal.inv_mul_cancel h (evidence_ne_top μ _ _)⟩

/-- The law of the state at the decays `p.1.1.2`, given the state `p.1.2` at the decays `p.1.1.1` and the clean state `p.2`. -/
noncomputable def bridge : Kernel ((((ι → ℝ) × (ι → ℝ)) × (ι → ℝ)) × (ι → ℝ)) (ι → ℝ) where
  toFun p := Measure.pi fun i =>
    gaussianReal (noisyWeight (p.1.1.1 i) (p.1.1.2 i) * p.1.2 i + cleanWeight (p.1.1.1 i) (p.1.1.2 i) * p.2 i) (bridgeVar (p.1.1.1 i) (p.1.1.2 i))
  measurable' := by
    refine Measurable.measure_of_isPiSystem_of_isProbabilityMeasure generateFrom_pi.symm isPiSystem_pi ?_
    rintro _ ⟨s, hs, rfl⟩
    simp only [Measure.pi_pi]
    refine Finset.measurable_prod _ fun i _ => ?_
    have h : Measurable fun p : (((ι → ℝ) × (ι → ℝ)) × (ι → ℝ)) × (ι → ℝ) =>
        (noisyWeight (p.1.1.1 i) (p.1.1.2 i) * p.1.2 i + cleanWeight (p.1.1.1 i) (p.1.1.2 i) * p.2 i, bridgeVar (p.1.1.1 i) (p.1.1.2 i)) := by
      simp only [noisyWeight, cleanWeight, bridgeVar]
      fun_prop
    exact (Measure.measurable_coe (hs i trivial)).comp (measurable_gaussianReal.comp h)

theorem bridge_apply (α a x z : ι → ℝ) : bridge (((α, a), x), z) = Measure.pi fun i =>
    gaussianReal (noisyWeight (α i) (a i) * x i + cleanWeight (α i) (a i) * z i) (bridgeVar (α i) (a i)) := rfl

instance : IsMarkovKernel (bridge (ι := ι)) := ⟨fun p => by
  change IsProbabilityMeasure (Measure.pi _); infer_instance⟩

/-- **The reverse kernel** from the decays `p.1.1` to `p.1.2` at the state `p.2`: draw the clean state from its posterior, then the new state given both. -/
noncomputable def reverse : Kernel (((ι → ℝ) × (ι → ℝ)) × (ι → ℝ)) (ι → ℝ) :=
  (((posterior μ).comap (fun p : ((ι → ℝ) × (ι → ℝ)) × (ι → ℝ) => (p.1.1, p.2)) (by fun_prop)) ⊗ₖ bridge).snd

instance : IsMarkovKernel (reverse μ) := by unfold reverse; infer_instance

theorem lintegral_reverse {α a x : ι → ℝ} (h : evidence μ α x ≠ 0) {f : (ι → ℝ) → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ y, f y ∂reverse μ ((α, a), x) = (evidence μ α x)⁻¹ * ∫⁻ z, likelihood α z x * ∫⁻ y, f y ∂bridge (((α, a), x), z) ∂μ := by
  have hz : Measurable fun z : ι → ℝ => (((α, a), x), z) := by fun_prop
  have hm : Measurable fun z => ∫⁻ y, f y ∂bridge (((α, a), x), z) := (hf.lintegral_kernel (κ := bridge)).comp hz
  have hf2 : Measurable fun p : (ι → ℝ) × (ι → ℝ) => f p.2 := hf.comp measurable_snd
  rw [reverse, Kernel.lintegral_snd _ _ hf, Kernel.lintegral_compProd _ _ _ hf2, Kernel.comap_apply, posterior_apply μ h, lintegral_smul_measure,
    lintegral_withDensity_eq_lintegral_mul _ (measurable_likelihood_clean α x) hm]
  rfl

theorem reverse_apply {α a x : ι → ℝ} (h : evidence μ α x ≠ 0) {s : Set (ι → ℝ)} (hs : MeasurableSet s) :
    reverse μ ((α, a), x) s = (evidence μ α x)⁻¹ * ∫⁻ z, likelihood α z x * bridge (((α, a), x), z) s ∂μ := by
  have := lintegral_reverse μ (a := a) h (measurable_one.indicator hs)
  simpa only [lintegral_indicator_one hs] using this

theorem measurable_reverse_apply (α a : ι → ℝ) {s : Set (ι → ℝ)} (hs : MeasurableSet s) : Measurable fun x => reverse μ ((α, a), x) s := by
  have h : Measurable fun x : ι → ℝ => ((α, a), x) := by fun_prop
  exact ((reverse μ).measurable_coe hs).comp h

theorem measurable_bridge_pair (α a : ι → ℝ) {s : Set (ι → ℝ)} (hs : MeasurableSet s) :
    Measurable fun p : (ι → ℝ) × (ι → ℝ) => bridge (((α, a), p.2), p.1) s := by
  have h : Measurable fun p : (ι → ℝ) × (ι → ℝ) => (((α, a), p.2), p.1) := by fun_prop
  exact (bridge.measurable_coe hs).comp h

theorem measurable_bridge_noisy (α a z : ι → ℝ) {s : Set (ι → ℝ)} (hs : MeasurableSet s) : Measurable fun x => bridge (((α, a), x), z) s := by
  have h : Measurable fun x : ι → ℝ => (((α, a), x), z) := by fun_prop
  exact (bridge.measurable_coe hs).comp h

omit [Fintype ι] [IsProbabilityMeasure μ] in
/-- The evidence cancels: `G` is the mean of `B` under the posterior with the likelihood `L`. -/
theorem lintegral_evidence_cancel [SFinite μ] {ρ : Measure (ι → ℝ)} [SFinite ρ] {L B : (ι → ℝ) → (ι → ℝ) → ℝ≥0∞} {G ev : (ι → ℝ) → ℝ≥0∞}
    (hL : Measurable fun p : (ι → ℝ) × (ι → ℝ) => L p.1 p.2) (hB : Measurable fun p : (ι → ℝ) × (ι → ℝ) => B p.1 p.2) (hGm : Measurable G)
    (hev : ∀ y, ev y = ∫⁻ z, L z y ∂μ) (h0 : ∀ y, ev y ≠ 0) (ht : ∀ y, ev y ≠ ∞) (hG : ∀ y, G y = (ev y)⁻¹ * ∫⁻ z, L z y * B z y ∂μ) :
    ∫⁻ z, ∫⁻ y, L z y * G y ∂ρ ∂μ = ∫⁻ z, ∫⁻ y, L z y * B z y ∂ρ ∂μ := by
  have m1 : Measurable fun p : (ι → ℝ) × (ι → ℝ) => L p.1 p.2 * G p.2 := hL.mul (hGm.comp measurable_snd)
  have m2 : Measurable fun p : (ι → ℝ) × (ι → ℝ) => L p.1 p.2 * B p.1 p.2 := hL.mul hB
  rw [lintegral_lintegral_swap (f := fun z y => L z y * G y) m1.aemeasurable, lintegral_lintegral_swap (f := fun z y => L z y * B z y) m2.aemeasurable]
  refine lintegral_congr fun y => ?_
  have m3 : Measurable fun z => L z y := hL.comp measurable_prodMk_right
  rw [lintegral_mul_const _ m3, ← hev, hG, ← mul_assoc, ENNReal.mul_inv_cancel (h0 y) (ht y), one_mul]

/-! ### Reverse steps compose -/

variable {α a b : ι → ℝ}

/-- `exists_reference` for all coordinates. -/
theorem exists_reference_pi (h : ∀ i, Step (α i) (a i)) (hs : ∀ i, a i < 1) (x : ι → ℝ) : ∃ ρ : Measure (ι → ℝ), SFinite ρ ∧ ∀ z,
    likelihood α z x • bridge (((α, a), x), z) = ρ.withDensity (likelihood a z) := by
  choose ρ hρ he using fun i => exists_reference (h i) (hs i) (x i)
  refine ⟨Measure.pi ρ, inferInstance, fun z => ?_⟩
  have h1 : ∀ i, SigmaFinite ((ρ i).withDensity (gaussianPDF (a i * z i) (noiseVar (a i)))) := fun i =>
    SigmaFinite.withDensity_of_ne_top (.of_forall fun y => gaussianPDF_lt_top.ne)
  have h2 : ∀ i, SigmaFinite (gaussianPDF (α i * z i) (noiseVar (α i)) (x i) •
      gaussianReal (noisyWeight (α i) (a i) * x i + cleanWeight (α i) (a i) * z i) (bridgeVar (α i) (a i))) := fun i => by rw [he i]; exact h1 i
  rw [bridge_apply, likelihood, smul_pi]
  simp only [he]
  rw [← withDensity_pi ρ fun i => measurable_gaussianPDF _ _]
  rfl

theorem bridge_comp (h : ∀ i, Step (α i) (a i)) (h' : ∀ i, Step (a i) (b i)) (x z : ι → ℝ) {s : Set (ι → ℝ)} (hs : MeasurableSet s) :
    ∫⁻ y, bridge (((a, b), y), z) s ∂bridge (((α, a), x), z) = bridge (((α, b), x), z) s := by
  let κ : Kernel (ι → ℝ) (ι → ℝ) := bridge.comap (fun y => (((a, b), y), z)) (by fun_prop)
  change ∫⁻ y, κ y s ∂_ = _
  rw [← Measure.bind_apply hs κ.aemeasurable]
  congr 1
  symm
  refine Measure.pi_eq fun t ht => ?_
  rw [Measure.bind_apply (MeasurableSet.univ_pi ht) κ.aemeasurable]
  have hm : ∀ i, Measurable fun y : ℝ => gaussianReal (noisyWeight (a i) (b i) * y + cleanWeight (a i) (b i) * z i) (bridgeVar (a i) (b i)) := fun i =>
    measurable_gaussianReal.comp (by fun_prop : Measurable fun y : ℝ => (noisyWeight (a i) (b i) * y + cleanWeight (a i) (b i) * z i, bridgeVar (a i) (b i)))
  have e : ∀ y, κ y (Set.univ.pi t) = ∏ i, gaussianReal (noisyWeight (a i) (b i) * y i + cleanWeight (a i) (b i) * z i) (bridgeVar (a i) (b i)) (t i) := fun y => by
    change bridge (((a, b), y), z) _ = _
    rw [bridge_apply, Measure.pi_pi]
  simp only [e]
  rw [bridge_apply, lintegral_prod_pi _ (f := fun i y => gaussianReal (noisyWeight (a i) (b i) * y + cleanWeight (a i) (b i) * z i) (bridgeVar (a i) (b i)) (t i))
    fun i => (Measure.measurable_coe (ht i)).comp (hm i)]
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [← Measure.bind_apply (ht i) (hm i).aemeasurable, bridge_bind (h i) (h' i)]

/-- **Exact reverse steps compose, at every state.** A step from `α` to `a` followed by one from `a` to `b` has the law of the step from `α` to `b`. Coordinates may stay as they are. -/
theorem reverse_comp_apply (h : ∀ i, Step (α i) (a i)) (h' : ∀ i, Step (a i) (b i)) (x : ι → ℝ) {s : Set (ι → ℝ)} (hs : MeasurableSet s) :
    ∫⁻ y, reverse μ ((a, b), y) s ∂reverse μ ((α, a), x) = reverse μ ((α, b), x) s := by
  have h1 : ∀ x, evidence μ α x ≠ 0 := evidence_ne_zero μ fun i => (h i).noiseVar_ne
  have h2 : ∀ y, evidence μ a y ≠ 0 := evidence_ne_zero μ fun i => (h' i).noiseVar_ne
  have hR := measurable_reverse_apply μ a b hs
  obtain ⟨ρ, hρ, hr⟩ := exists_reference_pi h (fun i => (h' i).lt) x
  have hr' : ∀ z {f : (ι → ℝ) → ℝ≥0∞}, Measurable f → likelihood α z x * ∫⁻ y, f y ∂bridge (((α, a), x), z) = ∫⁻ y, likelihood a z y * f y ∂ρ := fun z f hf => by
    rw [← smul_eq_mul, ← lintegral_smul_measure, hr z, lintegral_withDensity_eq_lintegral_mul _ (measurable_likelihood_noisy a z) hf]
    rfl
  have key := lintegral_evidence_cancel μ (ρ := ρ) (L := likelihood a) (B := fun z y => bridge (((a, b), y), z) s) (measurable_likelihood_pair a) (measurable_bridge_pair a b hs) hR
    (ev := evidence μ a) (fun _ => rfl) h2 (evidence_ne_top μ a) fun y => reverse_apply μ (h2 y) hs
  rw [lintegral_reverse μ (h1 x) hR, reverse_apply μ (h1 x) hs]
  congr 1
  rw [lintegral_congr fun z => hr' z hR, key]
  refine lintegral_congr fun z => ?_
  rw [← hr' z (measurable_bridge_noisy a b z hs), bridge_comp h h' x z hs]

/-! ### The kernel is the reverse one -/

/-- Diffusion of all coordinates: from the clean state to the decays `α`, or by the ratio of two decays. -/
noncomputable def diffusion (α : ι → ℝ) : Kernel (ι → ℝ) (ι → ℝ) where
  toFun z := Measure.pi fun i => gaussianReal (α i * z i) (noiseVar (α i))
  measurable' := by
    refine Measurable.measure_of_isPiSystem_of_isProbabilityMeasure generateFrom_pi.symm isPiSystem_pi ?_
    rintro _ ⟨s, hs, rfl⟩
    simp only [Measure.pi_pi]
    refine Finset.measurable_prod _ fun i _ => ?_
    have h : Measurable fun z : ι → ℝ => (α i * z i, noiseVar (α i)) := by fun_prop
    exact (Measure.measurable_coe (hs i trivial)).comp (measurable_gaussianReal.comp h)

theorem diffusion_apply (α z : ι → ℝ) : diffusion α z = Measure.pi fun i => gaussianReal (α i * z i) (noiseVar (α i)) := rfl

instance (α : ι → ℝ) : IsMarkovKernel (diffusion α) := ⟨fun z => by rw [diffusion_apply]; infer_instance⟩

/-- `bridge_exact_real` for all coordinates. -/
theorem bridge_exact_pi (h : ∀ i, Step (α i) (a i)) (z : ι → ℝ) {s t : Set (ι → ℝ)} (hs : MeasurableSet s) (ht : MeasurableSet t) :
    ∫⁻ y in s, diffusion (fun i => α i / a i) y t ∂diffusion a z = ∫⁻ x in t, bridge (((α, a), x), z) s ∂diffusion α z := by
  have hq : Measurable fun x : ι → ℝ => (((α, a), x), z) := by fun_prop
  let κ : Kernel (ι → ℝ) (ι → ℝ) := bridge.comap _ hq
  have m1 : Measurable fun p : (ι → ℝ) × (ι → ℝ) => fun i => (p.2 i, p.1 i) := by fun_prop
  have m2 : Measurable fun p : (ι → ℝ) × (ι → ℝ) => fun i => (p.1 i, p.2 i) := by fun_prop
  have hG : ∀ {k v : ℝ} (c : ℝ) {S : Set (ℝ × ℝ)}, MeasurableSet S → Measurable fun y : ℝ => gaussianReal (k * y + c) v.toNNReal {x | (x, y) ∈ S} := by
    intro k v c S hS
    have hk : Measurable fun y : ℝ => gaussianReal (k * y + c) v.toNNReal := by
      have : Measurable fun y : ℝ => (k * y + c, v.toNNReal) := by fun_prop
      exact measurable_gaussianReal.comp this
    let η : Kernel ℝ ℝ := ⟨_, hk⟩
    have : IsMarkovKernel η := ⟨fun y => by change IsProbabilityMeasure (gaussianReal _ _); infer_instance⟩
    exact Kernel.measurable_kernel_prodMk_left (κ := η) (measurable_swap hS)
  have key : (diffusion a z ⊗ₘ diffusion fun i => α i / a i).map (fun p => fun i => (p.2 i, p.1 i)) = (diffusion α z ⊗ₘ κ).map fun p => fun i => (p.1 i, p.2 i) := by
    have p1 : IsProbabilityMeasure ((diffusion a z ⊗ₘ diffusion fun i => α i / a i).map (fun p => fun i => (p.2 i, p.1 i))) := (Measure.isProbabilityMeasure_map_iff m1.aemeasurable).2 inferInstance
    have p2 : IsProbabilityMeasure ((diffusion α z ⊗ₘ κ).map fun p => fun i => (p.1 i, p.2 i)) := (Measure.isProbabilityMeasure_map_iff m2.aemeasurable).2 inferInstance
    refine ext_of_generate_finite _ generateFrom_pi.symm isPiSystem_pi ?_ (by rw [measure_univ, measure_univ])
    rintro _ ⟨S, hS, rfl⟩
    have hS' : ∀ i, MeasurableSet (S i) := fun i => hS i trivial
    have hU := MeasurableSet.univ_pi hS'
    rw [Measure.map_apply m1 hU, Measure.map_apply m2 hU, Measure.compProd_apply (m1 hU), Measure.compProd_apply (m2 hU)]
    have e1 : ∀ y, diffusion (fun i => α i / a i) y (Prod.mk y ⁻¹' ((fun p : (ι → ℝ) × (ι → ℝ) => fun i => (p.2 i, p.1 i)) ⁻¹' Set.univ.pi S)) =
        ∏ i, gaussianReal (α i / a i * y i) (noiseVar (α i / a i)) {x | (x, y i) ∈ S i} := fun y => by
      rw [diffusion_apply, ← Measure.pi_pi]
      congr 1
    have e2 : ∀ x, κ x (Prod.mk x ⁻¹' ((fun p : (ι → ℝ) × (ι → ℝ) => fun i => (p.1 i, p.2 i)) ⁻¹' Set.univ.pi S)) =
        ∏ i, gaussianReal (noisyWeight (α i) (a i) * x i + cleanWeight (α i) (a i) * z i) (bridgeVar (α i) (a i)) {y | (x i, y) ∈ S i} := fun x => by
      change bridge (((α, a), x), z) _ = _
      rw [bridge_apply, ← Measure.pi_pi]
      congr 1
    simp only [e1, e2]
    simp only [diffusion_apply]
    rw [lintegral_prod_pi _ (f := fun i y => gaussianReal (α i / a i * y) (noiseVar (α i / a i)) {x | (x, y) ∈ S i}) fun i => by
        have := hG (k := α i / a i) (v := 1 - (α i / a i) ^ 2) 0 (hS' i)
        simp only [add_zero] at this
        exact this,
      lintegral_prod_pi _ (f := fun i x => gaussianReal (noisyWeight (α i) (a i) * x + cleanWeight (α i) (a i) * z i) (bridgeVar (α i) (a i)) {y | (x, y) ∈ S i}) fun i =>
        hG (S := Prod.swap ⁻¹' S i) _ (measurable_swap (hS' i))]
    refine Finset.prod_congr rfl fun i _ => ?_
    have := bridge_exact_real (h i) (z i) (fun x y => (S i).indicator 1 (x, y)) (measurable_one.indicator (hS' i))
    have c1 : ∀ (y : ℝ) (ν : Measure ℝ), ∫⁻ x, (S i).indicator 1 (x, y) ∂ν = ν {x | (x, y) ∈ S i} := fun y ν =>
      lintegral_indicator_one (measurable_prodMk_right (hS' i))
    have c2 : ∀ (x : ℝ) (ν : Measure ℝ), ∫⁻ y, (S i).indicator 1 (x, y) ∂ν = ν {y | (x, y) ∈ S i} := fun x ν =>
      lintegral_indicator_one (measurable_prodMk_left (hS' i))
    simpa only [c1, c2] using this
  have hst : MeasurableSet {w : ι → ℝ × ℝ | (fun i => (w i).1) ∈ t ∧ (fun i => (w i).2) ∈ s} := by
    have n1 : Measurable fun w : ι → ℝ × ℝ => fun i => (w i).1 := by fun_prop
    have n2 : Measurable fun w : ι → ℝ × ℝ => fun i => (w i).2 := by fun_prop
    exact (n1 ht).inter (n2 hs)
  have := congrArg (fun ν => ν {w : ι → ℝ × ℝ | (fun i => (w i).1) ∈ t ∧ (fun i => (w i).2) ∈ s}) key
  simp only [Measure.map_apply m1 hst, Measure.map_apply m2 hst] at this
  have s1 : (fun p : (ι → ℝ) × (ι → ℝ) => fun i => (p.2 i, p.1 i)) ⁻¹' {w : ι → ℝ × ℝ | (fun i => (w i).1) ∈ t ∧ (fun i => (w i).2) ∈ s} = s ×ˢ t := by
    ext p; simp [and_comm]
  have s2 : (fun p : (ι → ℝ) × (ι → ℝ) => fun i => (p.1 i, p.2 i)) ⁻¹' {w : ι → ℝ × ℝ | (fun i => (w i).1) ∈ t ∧ (fun i => (w i).2) ∈ s} = t ×ˢ s := by
    ext p; simp
  rw [s1, s2, Measure.compProd_apply_prod hs ht, Measure.compProd_apply_prod ht hs] at this
  exact this

/-- The diffusion to noisy decays has the density `likelihood`. -/
theorem diffusion_eq_withDensity (hα : ∀ i, noiseVar (α i) ≠ 0) (z : ι → ℝ) : diffusion α z = volume.withDensity (likelihood α z) := by
  have h1 : ∀ i, (volume : Measure ℝ).withDensity (gaussianPDF (α i * z i) (noiseVar (α i))) = gaussianReal (α i * z i) (noiseVar (α i)) := fun i =>
    (gaussianReal_of_var_ne_zero _ (hα i)).symm
  have h2 : ∀ i, SigmaFinite ((volume : Measure ℝ).withDensity (gaussianPDF (α i * z i) (noiseVar (α i)))) := fun i => by rw [h1 i]; infer_instance
  have := withDensity_pi (fun _ : ι => (volume : Measure ℝ)) (f := fun i => gaussianPDF (α i * z i) (noiseVar (α i))) fun i => measurable_gaussianPDF _ _
  simp only [h1] at this
  rw [diffusion_apply, ← this, volume_pi]
  rfl

/-- **`reverse` inverts the diffusion.** Draw a state at the decays `a` and diffuse it to `α`, or draw a state at the decays `α` and take a reverse step to `a`: the pair has the same law. -/
theorem reverse_exact (h : ∀ i, Step (α i) (a i)) :
    μ.bind (diffusion a) ⊗ₘ diffusion (fun i => α i / a i) =
      (μ.bind (diffusion α) ⊗ₘ (reverse μ).comap (fun x => ((α, a), x)) (by fun_prop)).map Prod.swap := by
  have hv : ∀ i, noiseVar (α i) ≠ 0 := fun i => (h i).noiseVar_ne
  have h1 := evidence_ne_zero μ hv
  have : IsProbabilityMeasure (μ.bind (diffusion a)) := inferInstance
  have : IsProbabilityMeasure (μ.bind (diffusion α)) := inferInstance
  refine Measure.ext_prod fun {s t} hs ht => ?_
  have hD : Measurable fun y => diffusion (fun i => α i / a i) y t := (diffusion _).measurable_coe ht
  have hR := measurable_reverse_apply μ α a hs
  rw [Measure.map_apply measurable_swap (hs.prod ht), Set.preimage_swap_prod, Measure.compProd_apply_prod hs ht, Measure.compProd_apply_prod ht hs]
  simp only [Kernel.comap_apply]
  rw [← lintegral_indicator hs, ← lintegral_indicator ht, Measure.lintegral_bind (diffusion a).aemeasurable (hD.indicator hs).aemeasurable,
    Measure.lintegral_bind (diffusion α).aemeasurable (hR.indicator ht).aemeasurable]
  simp only [lintegral_indicator hs, lintegral_indicator ht]
  have a0 : ∀ z {f : (ι → ℝ) → ℝ≥0∞}, Measurable f → ∫⁻ x in t, f x ∂diffusion α z = ∫⁻ x in t, likelihood α z x * f x := fun z f hf => by
    rw [diffusion_eq_withDensity hv, restrict_withDensity ht, lintegral_withDensity_eq_lintegral_mul _ (measurable_likelihood_noisy α z) hf]
    rfl
  have key := lintegral_evidence_cancel μ (ρ := volume.restrict t) (L := likelihood α) (B := fun z x => bridge (((α, a), x), z) s) (measurable_likelihood_pair α)
    (measurable_bridge_pair α a hs) hR (ev := evidence μ α) (fun _ => rfl) h1 (evidence_ne_top μ α) fun x => reverse_apply μ (h1 x) hs
  rw [lintegral_congr fun z => (bridge_exact_pi h z hs ht).trans (a0 z (measurable_bridge_noisy α a z hs)), lintegral_congr fun z => a0 z hR, key]

/-! ### Feedback -/

/-- **Reverse block clocks may be chosen with feedback, for any law of the data.** Every step is the exact reverse kernel, and the next clocks may depend on everything known so
far. Then, on every event known at the start, the end has the law of the one exact step from the clocks of the start to the clocks `e` of the end. -/
theorem block_feedback {Ω : Type*} {mΩ : MeasurableSpace Ω} {P : Measure Ω} [IsFiniteMeasure P] {ℱ : Filtration ℕ mΩ} {u x : ℕ → Ω → ι → ℝ} {n : ℕ} {e : ι → ℝ}
    (h : IsRun (reverse μ) (fun α a => ∀ i, Step (α i) (a i)) P ℱ u x (n + 1)) (he : ∀ᵐ ω ∂P, u (n + 1) ω = e) {A : Set Ω} (hA : MeasurableSet[ℱ 0] A)
    {s : Set (ι → ℝ)} (hs : MeasurableSet s) : P (A ∩ x (n + 1) ⁻¹' s) = ∫⁻ ω in A, reverse μ ((u 0 ω, e), x 0 ω) s ∂P :=
  h.law_end (fun _ _ _ h1 h2 i => ⟨(h1 i).pos, (h1 i).lt, (h1 i).le.trans (h2 i).le, (h2 i).le_one⟩) rfl he
    (fun _ _ y _ h1 h2 hs => reverse_comp_apply μ h1 h2 y hs) hA hs

end Lenticulum.BlockReverse
