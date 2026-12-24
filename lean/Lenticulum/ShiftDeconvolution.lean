import Lenticulum.ExponentialIntegral
import Lenticulum.ShiftSymbol
import Mathlib.Analysis.Calculus.BumpFunction.FiniteDimension
import Mathlib.Analysis.Calculus.BumpFunction.InnerProduct
import Mathlib.Analysis.Complex.MeanValue
import Mathlib.Analysis.Distribution.SchwartzSpace.Fourier

/-!
# Shift deconvolution with bounded norms

Vault note: `RQ-002 Shift Deconvolution with Three or More Noise Draws`, "A contour construction for fixed draws". For distinct shifts `h a₁, …, h a_q` and weights
with nonzero sum, the equation `∑ⱼ γⱼ H (u + h aⱼ) = g u` has an exact smooth solution whose derivatives stay bounded on every ball as `h → 0`.

* `exists_shift_solution`: for a Schwartz function `g`, one family of solutions for all orders and all balls.
* `exists_shift_solution_of_smooth`: for a real smooth `g` and a bounded set on which the equation is asked for.
-/

open MeasureTheory Filter Topology FourierTransform SchwartzMap

namespace Lenticulum

variable {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {q : ℕ}

/-- The real linear form `⟨x, ·⟩` with complex values. -/
noncomputable def innerC (x : E) : E →L[ℝ] ℂ := Complex.ofRealCLM.comp (innerSL ℝ x)

theorem innerC_apply (x u : E) : innerC x u = ((inner ℝ x u : ℝ) : ℂ) := rfl

theorem norm_innerC_le (x : E) : ‖innerC x‖ ≤ ‖x‖ := by
  refine ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg _) fun u => ?_
  rw [innerC_apply, Complex.norm_real]
  exact norm_inner_le_norm x u

theorem continuous_innerC : Continuous (innerC : E → E →L[ℝ] ℂ) :=
  continuous_const.clm_comp (innerSL ℝ).continuous

/-- The exponent `2πi ⟨ξ, ·⟩ + z ⟨v, ·⟩` of the wave with frequency `ξ` at the point `z = ρ(ξ) e^{iθ}` of its circle. -/
noncomputable def waveForm (v : E) (ρ : E → ℝ) (x : E × ℝ) : E →L[ℝ] ℂ :=
  (2 * Real.pi * Complex.I : ℂ) • innerC x.1 + circleMap 0 (ρ x.1) x.2 • innerC v

theorem waveForm_apply (v : E) (ρ : E → ℝ) (x : E × ℝ) (u : E) :
    waveForm v ρ x u = 2 * Real.pi * Complex.I * (inner ℝ x.1 u : ℝ) + circleMap 0 (ρ x.1) x.2 * (inner ℝ v u : ℝ) := rfl

theorem norm_circle {ρ : E → ℝ} (hρ : ∀ ξ, 0 ≤ ρ ξ ∧ ρ ξ ≤ 2) (x : E × ℝ) : ‖circleMap 0 (ρ x.1) x.2‖ = ρ x.1 := by
  rw [norm_circleMap_zero, abs_of_nonneg (hρ _).1]

theorem norm_waveForm_le (v : E) {ρ : E → ℝ} (hρ : ∀ ξ, 0 ≤ ρ ξ ∧ ρ ξ ≤ 2) (x : E × ℝ) :
    ‖waveForm v ρ x‖ ≤ (2 * Real.pi + 2 * ‖v‖) * (1 + ‖x.1‖) := by
  have h1 : ‖(2 * Real.pi * Complex.I : ℂ)‖ = 2 * Real.pi := by simp [abs_of_pos Real.pi_pos]
  have h2 : ‖waveForm v ρ x‖ ≤ 2 * Real.pi * ‖x.1‖ + 2 * ‖v‖ := by
    refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
    · rw [norm_smul, h1]; have := norm_innerC_le x.1; have := Real.pi_pos; gcongr
    · rw [norm_smul, norm_circle hρ]; exact mul_le_mul (hρ _).2 (norm_innerC_le v) (norm_nonneg _) zero_le_two
  have h3 := norm_nonneg x.1
  have h4 := norm_nonneg v
  have := Real.pi_pos
  nlinarith [mul_nonneg h4 h3]

theorem waveForm_re_le (v : E) {ρ : E → ℝ} (hρ : ∀ ξ, 0 ≤ ρ ξ ∧ ρ ξ ≤ 2) (x : E × ℝ) (u : E) : (waveForm v ρ x u).re ≤ 2 * ‖v‖ * ‖u‖ := by
  have h1 : (waveForm v ρ x u).re = (circleMap 0 (ρ x.1) x.2 * (inner ℝ v u : ℝ)).re := by rw [waveForm_apply]; simp
  rw [h1]
  refine (Complex.re_le_norm _).trans ?_
  rw [norm_mul, norm_circle hρ, Complex.norm_real, mul_assoc]
  exact mul_le_mul (hρ _).2 (norm_inner_le_norm v u) (norm_nonneg _) zero_le_two

/-- Translating the wave by the shifts and summing with the weights gives the symbol. -/
theorem sum_shift_wave (v : E) (ρ : E → ℝ) (g : Fin q → ℝ) (a : Fin q → E) (h : ℝ) (x : E × ℝ) (u : E) :
    ∑ j, (g j : ℂ) * Complex.exp (waveForm v ρ x (u + h • a j)) =
      Complex.exp (waveForm v ρ x u) * shiftSymbol (fun j => inner ℝ v (a j)) h (shiftCoeff g a h x.1) (circleMap 0 (ρ x.1) x.2) := by
  rw [shiftSymbol, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  have e : waveForm v ρ x (u + h • a j) = waveForm v ρ x u + ((2 * Real.pi * (h * inner ℝ x.1 (a j)) : ℝ) * Complex.I +
      h * (inner ℝ v (a j) : ℝ) * circleMap 0 (ρ x.1) x.2) := by
    simp only [waveForm_apply, inner_add_right, inner_smul_right]
    push_cast; ring
  rw [e, Complex.exp_add, Complex.exp_add, shiftCoeff]
  ring

/-- The waves, divided by the symbol, add up to the plane wave times `exp (z ⟨v, u⟩)`. -/
theorem sum_shift_wave_div (v : E) (ρ : E → ℝ) (g : Fin q → ℝ) (a : Fin q → E) (h : ℝ) (x : E × ℝ) (u : E) (y : ℂ)
    (hm : shiftSymbol (fun j => inner ℝ v (a j)) h (shiftCoeff g a h x.1) (circleMap 0 (ρ x.1) x.2) ≠ 0) :
    ∑ j, (g j : ℂ) * (Complex.exp (waveForm v ρ x (u + h • a j)) •
        ((2 * Real.pi : ℂ)⁻¹ * (y / shiftSymbol (fun j => inner ℝ v (a j)) h (shiftCoeff g a h x.1) (circleMap 0 (ρ x.1) x.2)))) =
      (2 * Real.pi : ℂ)⁻¹ * (Complex.exp ((2 * Real.pi * inner ℝ x.1 u : ℝ) * Complex.I) • y) *
        Complex.exp (circleMap 0 (ρ x.1) x.2 * (inner ℝ v u : ℝ)) := by
  have e2 : Complex.exp (waveForm v ρ x u) = Complex.exp ((2 * Real.pi * inner ℝ x.1 u : ℝ) * Complex.I) *
      Complex.exp (circleMap 0 (ρ x.1) x.2 * (inner ℝ v u : ℝ)) := by
    rw [← Complex.exp_add, waveForm_apply]; congr 1; push_cast; ring
  simp only [smul_eq_mul, ← mul_assoc]
  rw [← Finset.sum_mul, ← Finset.sum_mul, sum_shift_wave, e2]
  generalize shiftSymbol (fun j => inner ℝ v (a j)) h (shiftCoeff g a h x.1) (circleMap 0 (ρ x.1) x.2) = m at hm ⊢
  rw [mul_div_assoc', div_eq_mul_inv]
  field_simp

/-- The mean of `exp (t z)` over a circle around 0 is 1. -/
theorem circle_mean_exp (r t : ℝ) : ∫ θ in Set.Ioc 0 (2 * Real.pi), Complex.exp (circleMap 0 r θ * t) = 2 * Real.pi := by
  have h1 : Real.circleAverage (fun z : ℂ => Complex.exp (z * t)) 0 r = 1 := by
    rw [DiffContOnCl.circleAverage (Differentiable.diffContOnCl (by fun_prop))]; simp
  rw [Real.circleAverage_def, intervalIntegral.integral_of_le (by positivity)] at h1
  have hp : (2 * Real.pi : ℝ) ≠ 0 := by positivity
  have h2 := congrArg (fun y : ℂ => (2 * Real.pi : ℝ) • y) h1
  simp only [smul_smul, mul_inv_cancel₀ hp, one_smul] at h2
  rw [h2]; simp

variable [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E]

theorem integrable_weight_schwartz (G : 𝓢(E, ℂ)) (N : ℕ) : Integrable fun ξ => (1 + ‖ξ‖) ^ N * ‖G ξ‖ := by
  have h1 : Integrable fun ξ => 2 ^ (N - 1) * (‖G ξ‖ + ‖ξ‖ ^ N * ‖G ξ‖) :=
    (G.integrable.norm.add (G.integrable_pow_mul volume N)).const_mul _
  refine h1.mono' (by have := G.continuous; fun_prop) (ae_of_all _ fun ξ => ?_)
  rw [Real.norm_of_nonneg (by positivity)]
  have := add_pow_le (zero_le_one' ℝ) (norm_nonneg ξ) N
  rw [one_pow] at this
  calc _ ≤ 2 ^ (N - 1) * (1 + ‖ξ‖ ^ N) * ‖G ξ‖ := by gcongr
    _ = _ := by ring

theorem measurable_circle {ρ : E → ℝ} (hρ : Measurable ρ) : Measurable fun x : E × ℝ => circleMap 0 (ρ x.1) x.2 := by
  unfold circleMap; fun_prop

theorem stronglyMeasurable_waveForm (v : E) {ρ : E → ℝ} (hρ : Measurable ρ) : StronglyMeasurable (waveForm v ρ) := by
  have hc : Continuous fun p : E × ℂ => (2 * Real.pi * Complex.I : ℂ) • innerC p.1 + p.2 • innerC v :=
    by have := continuous_innerC (E := E); fun_prop
  have h1 : StronglyMeasurable fun x : E × ℝ => x.1 := measurable_fst.stronglyMeasurable
  have h2 : StronglyMeasurable fun x : E × ℝ => circleMap 0 (ρ x.1) x.2 := (measurable_circle hρ).stronglyMeasurable
  have h3 := hc.comp_stronglyMeasurable (h1.prodMk h2)
  exact h3

theorem measurable_symbol (b : Fin q → ℝ) (g : Fin q → ℝ) (a : Fin q → E) (h : ℝ) {ρ : E → ℝ} (hρ : Measurable ρ) :
    Measurable fun x : E × ℝ => shiftSymbol b h (shiftCoeff g a h x.1) (circleMap 0 (ρ x.1) x.2) := by
  unfold shiftSymbol
  refine Finset.measurable_sum _ fun j _ => ?_
  refine ((continuous_shiftCoeff g a h j).measurable.comp measurable_fst).mul ?_
  exact Complex.continuous_exp.measurable.comp ((measurable_circle hρ).const_mul _)

/-- Frequencies times angles. -/
noncomputable def waveMeasure (E : Type) [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] :
    Measure (E × ℝ) := (volume : Measure E).prod (volume.restrict (Set.Ioc 0 (2 * Real.pi)))

/-- The amplitude of the wave: the transform of the forcing, divided by the symbol, and by `2π` for the mean over the circle. -/
noncomputable def waveAmplitude (G : 𝓢(E, ℂ)) (v : E) (g : Fin q → ℝ) (a : Fin q → E) (h : ℝ) (ρ : E → ℝ) (x : E × ℝ) : ℂ :=
  (2 * Real.pi : ℂ)⁻¹ * (G x.1 / shiftSymbol (fun j => inner ℝ v (a j)) h (shiftCoeff g a h x.1) (circleMap 0 (ρ x.1) x.2))

/-- A bound on the `n`-th moment of the amplitude, without `h`. -/
noncomputable def waveBound (G : 𝓢(E, ℂ)) (v : E) (C : ℝ) (q n : ℕ) (x : E × ℝ) : ℝ :=
  (2 * Real.pi + 2 * ‖v‖) ^ n * ((2 * Real.pi)⁻¹ * C) * ((1 + ‖x.1‖) ^ (n + (q - 1)) * ‖G x.1‖)

theorem integrable_waveBound (G : 𝓢(E, ℂ)) (v : E) (C : ℝ) (q n : ℕ) : Integrable (waveBound G v C q n) (waveMeasure E) :=
  ((integrable_weight_schwartz G (n + (q - 1))).comp_fst _).const_mul _

theorem measurable_waveAmplitude (G : 𝓢(E, ℂ)) (v : E) (g : Fin q → ℝ) (a : Fin q → E) (h : ℝ) {ρ : E → ℝ} (hρ : Measurable ρ) :
    Measurable (waveAmplitude G v g a h ρ) :=
  ((G.continuous.measurable.comp measurable_fst).div (measurable_symbol _ g a h hρ)).const_mul _

/-- What `exists_radius` gives for one `h`. -/
structure GoodRadius (v : E) (g : Fin q → ℝ) (a : Fin q → E) (h C : ℝ) (ρ : E → ℝ) : Prop where
  measurable : Measurable ρ
  mem : ∀ ξ, 0 ≤ ρ ξ ∧ ρ ξ ≤ 2
  lower : ∀ ξ z, ‖z‖ = ρ ξ → 1 ≤ C * (1 + ‖ξ‖) ^ (q - 1) * ‖shiftSymbol (fun j => inner ℝ v (a j)) h (shiftCoeff g a h ξ) z‖

variable {v : E} {g : Fin q → ℝ} {a : Fin q → E} {h C : ℝ} {ρ : E → ℝ}

theorem GoodRadius.symbol_ne_zero (hr : GoodRadius v g a h C ρ) (x : E × ℝ) :
    shiftSymbol (fun j => inner ℝ v (a j)) h (shiftCoeff g a h x.1) (circleMap 0 (ρ x.1) x.2) ≠ 0 := fun h0 => by
  have h3 := hr.lower x.1 _ (norm_circle hr.mem x)
  rw [h0, norm_zero, mul_zero] at h3; linarith

theorem GoodRadius.moment_le (hr : GoodRadius v g a h C ρ) (G : 𝓢(E, ℂ)) (n : ℕ) (x : E × ℝ) :
    ((2 * Real.pi + 2 * ‖v‖) * (1 + ‖x.1‖)) ^ n * ‖waveAmplitude G v g a h ρ x‖ ≤ waveBound G v C q n x := by
  have h3 := hr.lower x.1 _ (norm_circle hr.mem x)
  have hm0 := norm_pos_iff.mpr (hr.symbol_ne_zero x)
  have hpi := Real.pi_pos
  unfold waveAmplitude waveBound
  generalize shiftSymbol (fun j => inner ℝ v (a j)) h (shiftCoeff g a h x.1) (circleMap 0 (ρ x.1) x.2) = m at h3 hm0 ⊢
  have e : ‖(2 * Real.pi : ℂ)⁻¹ * (G x.1 / m)‖ = (2 * Real.pi)⁻¹ * (‖G x.1‖ / ‖m‖) := by
    simp only [norm_mul, norm_inv, norm_div]; simp [abs_of_pos hpi]
  have h4 : ‖G x.1‖ / ‖m‖ ≤ C * (1 + ‖x.1‖) ^ (q - 1) * ‖G x.1‖ := by
    rw [div_le_iff₀ hm0]
    have := mul_le_mul_of_nonneg_right h3 (norm_nonneg (G x.1))
    linarith
  rw [e]
  calc _ ≤ ((2 * Real.pi + 2 * ‖v‖) * (1 + ‖x.1‖)) ^ n * ((2 * Real.pi)⁻¹ * (C * (1 + ‖x.1‖) ^ (q - 1) * ‖G x.1‖)) := by gcongr
    _ = _ := by rw [mul_pow, pow_add]; ring

theorem GoodRadius.integrable_moment (hr : GoodRadius v g a h C ρ) (G : 𝓢(E, ℂ)) (n : ℕ) :
    Integrable (fun x : E × ℝ => ((2 * Real.pi + 2 * ‖v‖) * (1 + ‖x.1‖)) ^ n * ‖waveAmplitude G v g a h ρ x‖) (waveMeasure E) := by
  have hm : Measurable fun x : E × ℝ => ((2 * Real.pi + 2 * ‖v‖) * (1 + ‖x.1‖)) ^ n := by fun_prop
  refine (integrable_waveBound G v C q n).mono' (hm.mul (measurable_waveAmplitude G v g a h hr.measurable).norm).aestronglyMeasurable
    (ae_of_all _ fun x => ?_)
  have hpi := Real.pi_pos
  rw [Real.norm_of_nonneg (by positivity)]
  exact hr.moment_le G n x

/-- **The solution**: the inverse transform, with a mean over a circle for every frequency. -/
noncomputable def shiftSolution (f : 𝓢(E, ℂ)) (v : E) (g : Fin q → ℝ) (a : Fin q → E) (h : ℝ) (ρ : E → ℝ) (u : E) : ℂ :=
  ∫ x, Complex.exp (waveForm v ρ x u) • waveAmplitude (𝓕 f) v g a h ρ x ∂(waveMeasure E)

theorem GoodRadius.solution_bound (hr : GoodRadius v g a h C ρ) (f : 𝓢(E, ℂ)) (k : ℕ) :
    ContDiff ℝ k (shiftSolution f v g a h ρ) ∧ ∀ u, ‖iteratedFDeriv ℝ k (shiftSolution f v g a h ρ) u‖ ≤
      Real.exp (2 * ‖v‖ * ‖u‖) * ∫ x, waveBound (𝓕 f) v C q k x ∂(waveMeasure E) := by
  obtain ⟨h1, h2⟩ := contDiff_exp_integral (μ := waveMeasure E) (stronglyMeasurable_waveForm v hr.measurable)
    (w := fun x => (2 * Real.pi + 2 * ‖v‖) * (1 + ‖x.1‖)) (by fun_prop) (norm_waveForm_le v hr.mem) (waveForm_re_le v hr.mem) k
    (measurable_waveAmplitude (𝓕 f) v g a h hr.measurable).aestronglyMeasurable (hr.integrable_moment (𝓕 f))
  exact ⟨h1, fun u => (h2 u).trans (mul_le_mul_of_nonneg_left
    (integral_mono (hr.integrable_moment (𝓕 f) k) (integrable_waveBound _ v C q k) fun x => hr.moment_le (𝓕 f) k x) (Real.exp_pos _).le)⟩

/-- The plane wave with frequency `ξ` times `exp (z ⟨v, u⟩)`, as a function of `ξ` and the angle. -/
noncomputable def planeWave (G : 𝓢(E, ℂ)) (v : E) (ρ : E → ℝ) (u : E) (x : E × ℝ) : ℂ :=
  (2 * Real.pi : ℂ)⁻¹ * (Complex.exp ((2 * Real.pi * inner ℝ x.1 u : ℝ) * Complex.I) • G x.1) *
    Complex.exp (circleMap 0 (ρ x.1) x.2 * (inner ℝ v u : ℝ))

theorem integral_planeWave_angle (G : 𝓢(E, ℂ)) (v : E) (ρ : E → ℝ) (u ξ : E) :
    ∫ θ in Set.Ioc 0 (2 * Real.pi), planeWave G v ρ u (ξ, θ) = Complex.exp ((2 * Real.pi * inner ℝ ξ u : ℝ) * Complex.I) • G ξ := by
  unfold planeWave
  dsimp only
  rw [integral_const_mul, circle_mean_exp]
  have : (2 * Real.pi : ℂ) ≠ 0 := by exact_mod_cast (by positivity : (2 * Real.pi : ℝ) ≠ 0)
  field_simp

/-- The mean over the circles removes the second factor, and what is left is the inversion formula. -/
theorem integral_planeWave (f : 𝓢(E, ℂ)) (v : E) (ρ : E → ℝ) (u : E) (hI : Integrable (planeWave (𝓕 f) v ρ u) (waveMeasure E)) :
    ∫ x, planeWave (𝓕 f) v ρ u x ∂(waveMeasure E) = f u := by
  have h1 : ∫ x, planeWave (𝓕 f) v ρ u x ∂(waveMeasure E) = ∫ ξ : E, Complex.exp ((2 * Real.pi * inner ℝ ξ u : ℝ) * Complex.I) • (𝓕 f) ξ :=
    (integral_prod _ hI).trans (integral_congr_ae (ae_of_all _ fun ξ => integral_planeWave_angle (𝓕 f) v ρ u ξ))
  have h2 : (𝓕⁻ (𝓕 f)) u = ∫ ξ : E, Complex.exp ((2 * Real.pi * inner ℝ ξ u : ℝ) * Complex.I) • (𝓕 f) ξ := by
    rw [SchwartzMap.fourierInv_coe, Real.fourierInv_eq']
  rw [h1, ← h2, FourierTransform.fourierInv_fourier_eq f]

theorem GoodRadius.sum_waves (hr : GoodRadius v g a h C ρ) (G : 𝓢(E, ℂ)) (u : E) (x : E × ℝ) :
    ∑ j, (g j : ℂ) * (Complex.exp (waveForm v ρ x (u + h • a j)) • waveAmplitude G v g a h ρ x) = planeWave G v ρ u x :=
  sum_shift_wave_div v ρ g a h x u (G x.1) (hr.symbol_ne_zero x)

theorem GoodRadius.integrable_wave (hr : GoodRadius v g a h C ρ) (G : 𝓢(E, ℂ)) (u : E) :
    Integrable (fun x => Complex.exp (waveForm v ρ x u) • waveAmplitude G v g a h ρ x) (waveMeasure E) := by
  have hA : Integrable (waveAmplitude G v g a h ρ) (waveMeasure E) :=
    (integrable_norm_iff (measurable_waveAmplitude G v g a h hr.measurable).aestronglyMeasurable).mp (by simpa using hr.integrable_moment G 0)
  exact integrable_exp_smul (stronglyMeasurable_waveForm v hr.measurable) (waveForm_re_le v hr.mem) hA u

/-- **The solution solves the equation** on the whole space. -/
theorem GoodRadius.solution_eq (hr : GoodRadius v g a h C ρ) (f : 𝓢(E, ℂ)) (u : E) :
    ∑ j, (g j : ℂ) * shiftSolution f v g a h ρ (u + h • a j) = f u := by
  have hI := fun j => (hr.integrable_wave (𝓕 f) (u + h • a j)).const_mul (g j : ℂ)
  have h1 : Integrable (planeWave (𝓕 f) v ρ u) (waveMeasure E) :=
    (integrable_finsetSum Finset.univ fun j _ => hI j).congr (ae_of_all _ fun x => hr.sum_waves (𝓕 f) u x)
  rw [← integral_planeWave f v ρ u h1, ← integral_congr_ae (ae_of_all _ fun x => hr.sum_waves (𝓕 f) u x), integral_finsetSum _ fun j _ => hI j]
  exact Finset.sum_congr rfl fun j _ => (integral_const_mul _ _).symm

/-- **Shift deconvolution.** For distinct `a j` and weights with nonzero sum there is `h₀ > 0` such that every Schwartz function `f` has one family of smooth
solutions of `∑ⱼ γⱼ H (u + h aⱼ) = f u` on the whole space, `0 < h ≤ h₀`, all of whose derivatives are bounded on every ball uniformly in `h`. -/
theorem exists_shift_solution {a : Fin q → E} (ha : Function.Injective a) {g : Fin q → ℝ} (hg : ∑ j, g j ≠ 0) :
    ∃ h₀ > 0, ∀ f : 𝓢(E, ℂ), ∃ H : ℝ → E → ℂ,
      (∀ h, 0 < h → h ≤ h₀ → (∀ k : ℕ, ContDiff ℝ k (H h)) ∧ ∀ u, ∑ j, (g j : ℂ) * H h (u + h • a j) = f u) ∧
      ∀ (k : ℕ) (R : ℝ), ∃ C, ∀ h, 0 < h → h ≤ h₀ → ∀ u, ‖u‖ ≤ R → ‖iteratedFDeriv ℝ k (H h) u‖ ≤ C := by
  obtain ⟨v, hv⟩ := exists_separating_direction ha
  obtain ⟨C, hC, h₀, hh₀, hρ⟩ := exists_radius hv a hg
  have hgood : ∀ h, 0 < h → h ≤ h₀ → ∃ ρ : E → ℝ, GoodRadius v g a h C ρ := fun h h1 h2 => by
    obtain ⟨ρ, r1, r2, r3⟩ := hρ h h1 h2
    exact ⟨ρ, r1, r2, r3⟩
  choose! ρ hρ using hgood
  refine ⟨h₀, hh₀, fun f => ⟨fun h => shiftSolution f v g a h (ρ h), fun h h1 h2 => ⟨fun k => ((hρ h h1 h2).solution_bound f k).1, (hρ h h1 h2).solution_eq f⟩,
    fun k R => ⟨Real.exp (2 * ‖v‖ * R) * ∫ x, waveBound (𝓕 f) v C q k x ∂(waveMeasure E), fun h h1 h2 u hu => ?_⟩⟩⟩
  refine (((hρ h h1 h2).solution_bound f k).2 u).trans (mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr ?_) (integral_nonneg fun x => ?_))
  · exact mul_le_mul_of_nonneg_left hu (by positivity)
  · have := Real.pi_pos
    unfold waveBound; positivity

/-- **The equation of the note.** For a real smooth `f` and a bounded set `K`: real smooth solutions of the equation on `K` for all `0 < h ≤ h₀`, with every derivative
bounded on every ball uniformly in `h`; and `h₀` depends on the shifts and the weights only. -/
theorem exists_shift_solution_of_smooth {a : Fin q → E} (ha : Function.Injective a) {g : Fin q → ℝ} (hg : ∑ j, g j ≠ 0) :
    ∃ h₀ > 0, ∀ (f : E → ℝ), (∀ k : ℕ, ContDiff ℝ k f) → ∀ K : Set E, Bornology.IsBounded K → ∃ H : ℝ → E → ℝ,
      (∀ h, 0 < h → h ≤ h₀ → (∀ k : ℕ, ContDiff ℝ k (H h)) ∧ ∀ u ∈ K, ∑ j, g j * H h (u + h • a j) = f u) ∧
      ∀ (k : ℕ) (R : ℝ), ∃ C, ∀ h, 0 < h → h ≤ h₀ → ∀ u, ‖u‖ ≤ R → ‖iteratedFDeriv ℝ k (H h) u‖ ≤ C := by
  obtain ⟨h₀, hh₀, main⟩ := exists_shift_solution ha hg
  refine ⟨h₀, hh₀, fun f hf K hK => ?_⟩
  obtain ⟨r, hr0, hr⟩ := hK.subset_closedBall_lt 0 0
  let β : ContDiffBump (0 : E) := ⟨r, r + 1, hr0, by linarith⟩
  have hsm : ContDiff ℝ (⊤ : ℕ∞) fun u => ((β u * f u : ℝ) : ℂ) :=
    Complex.ofRealCLM.contDiff.comp (β.contDiff.mul (contDiff_infty.mpr hf))
  have hcs : HasCompactSupport fun u => ((β u * f u : ℝ) : ℂ) :=
    (β.hasCompactSupport.mul_right (f' := f)).comp_left (g := fun t : ℝ => (t : ℂ)) Complex.ofReal_zero
  obtain ⟨H, h1, h2⟩ := main (hcs.toSchwartzMap hsm)
  have hre : ∀ (k : ℕ) h, 0 < h → h ≤ h₀ → ∀ u, ‖iteratedFDeriv ℝ k (fun u => (H h u).re) u‖ ≤ ‖iteratedFDeriv ℝ k (H h) u‖ := fun k h hh hh' u => by
    have := Complex.reCLM.norm_iteratedFDeriv_comp_left (((h1 h hh hh').1 k).contDiffAt (x := u)) (n := k) le_rfl
    refine this.trans (mul_le_of_le_one_left (norm_nonneg _) (ContinuousLinearMap.opNorm_le_bound _ zero_le_one fun z => ?_))
    rw [one_mul]; exact Complex.abs_re_le_norm z
  refine ⟨fun h u => (H h u).re, fun h hh hh' => ⟨fun k => Complex.reCLM.contDiff.comp ((h1 h hh hh').1 k), fun u hu => ?_⟩, fun k R => ?_⟩
  · have h3 := congrArg Complex.re ((h1 h hh hh').2 u)
    have h4 : β u = 1 := β.one_of_mem_closedBall (hr hu)
    simp only [Complex.re_sum, Complex.re_ofReal_mul] at h3
    rw [h3, HasCompactSupport.toSchwartzMap_toFun, Complex.ofReal_re, h4, one_mul]
  · obtain ⟨C, hC⟩ := h2 k R
    exact ⟨C, fun h hh hh' u hu => (hre k h hh hh' u).trans (hC h hh hh' u hu)⟩

end Lenticulum
