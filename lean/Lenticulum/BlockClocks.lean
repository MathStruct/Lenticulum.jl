import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.Independence.InfinitePi
import Mathlib.Probability.Independence.Integration
import Mathlib.Probability.Kernel.Composition.Comp
import Mathlib.LinearAlgebra.Matrix.Notation

/-!
# Block clocks of a diffusion

`vault/Relation Learners/Local Clocks for Diffusion Factors.md` §2–§5. `clock u` is the transition of the VP diffusion over the integrated time
`u ≥ 0`: `x ↦ N(exp (-u/2) x, 1 - exp (-u))`. `blockClock u` gives every coordinate its own time, with independent innovations; coordinates of
one block get the same one.

* `blockClock_comp`, `blockClock_comm`, `blockClock_zero`: the kernels add their times, so they commute.
* `reverse_comp`: the cancellation behind the composition of exact reverse steps: in Bayes' formula the density in the middle drops out. The reverse
  kernels themselves are not constructed.
* `diffuse_gaussian`, `product_gap`: diffusing the product of two experts is not the product of the diffused experts.
* `port_law`, `port_message`: a noisy copy of a shared clean variable, and the message that it sends.
* `order_gap`, `order_gap_example`: noise along overlapping directions depends on the order.
* `adaptive_choice`: a choice between two kernels that preserve a law can break it.
-/

open MeasureTheory ProbabilityTheory
open scoped NNReal ENNReal

namespace Lenticulum.BlockClocks

/-! ### One clock -/

/-- **A Gaussian step** `y ↦ N(a y, w)` after a Gaussian. -/
theorem gaussian_step (m a : ℝ) (v w : ℝ≥0) :
    (gaussianReal m v).bind (fun y => gaussianReal (a * y) w) = gaussianReal (a * m) (.mk (a ^ 2) (sq_nonneg _) * v + w) := by
  have hm : Measurable fun y : ℝ => gaussianReal (a * y) w :=
    measurable_gaussianReal.comp ((measurable_const.mul measurable_id).prodMk measurable_const)
  have h := gaussianReal_conv_gaussianReal (m₁ := a * m) (m₂ := 0) (v₁ := .mk (a ^ 2) (sq_nonneg _) * v) (v₂ := w)
  rw [add_zero, ← gaussianReal_map_const_mul] at h
  rw [← h]
  ext s hs
  rw [Measure.bind_apply hs hm.aemeasurable, Measure.conv, Measure.map_apply measurable_add hs, Measure.prod_apply (measurable_add hs),
    lintegral_map (measurable_measure_prodMk_left (measurable_add hs)) (by fun_prop)]
  refine lintegral_congr fun y => ?_
  have h1 := gaussianReal_map_const_add (μ := 0) (v := w) (a * y)
  rw [zero_add] at h1
  rw [← h1, Measure.map_apply (by fun_prop) hs]
  rfl

/-- The variance `1 - exp (-u)` that is added over the time `u`. -/
noncomputable def var (u : ℝ) : ℝ≥0 := (1 - Real.exp (-u)).toNNReal

theorem coe_var {u : ℝ} (hu : 0 ≤ u) : (var u : ℝ) = 1 - Real.exp (-u) :=
  Real.coe_toNNReal _ (sub_nonneg.mpr (Real.exp_le_one_iff.mpr (by linarith)))

/-- The transition over the integrated time `u`. -/
noncomputable def clock (u : ℝ) : Kernel ℝ ℝ where
  toFun x := gaussianReal (Real.exp (-u / 2) * x) (var u)
  measurable' := measurable_gaussianReal.comp ((measurable_const.mul measurable_id).prodMk measurable_const)

theorem clock_apply (u x : ℝ) : clock u x = gaussianReal (Real.exp (-u / 2) * x) (var u) := rfl

instance (u : ℝ) : IsMarkovKernel (clock u) := ⟨fun x => by rw [clock_apply]; infer_instance⟩

/-- A diffused Gaussian: the mean shrinks and the variance moves towards 1. -/
theorem diffuse_gaussian {u : ℝ} (hu : 0 ≤ u) (m : ℝ) (v : ℝ≥0) :
    ∃ v' : ℝ≥0, (v' : ℝ) = Real.exp (-u) * v + (1 - Real.exp (-u)) ∧
      (gaussianReal m v).bind (clock u) = gaussianReal (Real.exp (-u / 2) * m) v' := by
  refine ⟨_, ?_, gaussian_step m (Real.exp (-u / 2)) v (var u)⟩
  rw [NNReal.coe_add, NNReal.coe_mul, coe_var hu, NNReal.coe_mk, ← Real.exp_natCast_mul]
  congr 3
  push_cast; ring

/-- **The times add.** -/
theorem clock_bind {u v : ℝ} (hu : 0 ≤ u) (hv : 0 ≤ v) (x : ℝ) : (clock u x).bind (clock v) = clock (u + v) x := by
  obtain ⟨w, hw, h⟩ := diffuse_gaussian hv (Real.exp (-u / 2) * x) (var u)
  rw [clock_apply, h, clock_apply, ← mul_assoc, ← Real.exp_add]
  congr 1
  · ring_nf
  · refine NNReal.coe_injective ?_
    rw [hw, coe_var hu, coe_var (add_nonneg hu hv), neg_add, Real.exp_add]
    ring

/-! ### A clock for every coordinate -/

variable {ι : Type*} [Fintype ι]

/-- **Block clocks**: the coordinate `i` diffuses over the time `u i`, with independent innovations. -/
noncomputable def blockClock (u : ι → ℝ) : Kernel (ι → ℝ) (ι → ℝ) where
  toFun x := Measure.pi fun i => clock (u i) (x i)
  measurable' := by
    refine Measurable.measure_of_isPiSystem_of_isProbabilityMeasure generateFrom_pi.symm isPiSystem_pi ?_
    rintro _ ⟨s, hs, rfl⟩
    simp only [Measure.pi_pi]
    exact Finset.measurable_prod _ fun i _ => ((clock (u i)).measurable_coe (hs i trivial)).comp (measurable_pi_apply i)

theorem blockClock_apply (u x : ι → ℝ) : blockClock u x = Measure.pi fun i => clock (u i) (x i) := rfl

/-- A product of functions of separate coordinates integrates to the product. -/
theorem lintegral_pi_prod {μ : ι → Measure ℝ} [∀ i, IsProbabilityMeasure (μ i)] {f : ι → ℝ → ℝ≥0∞} (hf : ∀ i, Measurable (f i)) :
    ∫⁻ x, ∏ i, f i (x i) ∂Measure.pi μ = ∏ i, ∫⁻ t, f i t ∂μ i := by
  have h := lintegral_prod_eq_prod_lintegral_of_indepFun Finset.univ (fun i (x : ι → ℝ) => f i (x i))
    (iIndepFun_pi (μ := μ) (X := f) fun i => (hf i).aemeasurable) fun i => (hf i).comp (measurable_pi_apply i)
  rw [h]
  exact Finset.prod_congr rfl fun i _ => (measurePreserving_eval μ i).lintegral_comp (hf i)

/-- **The forward kernels form an action**: the times add, coordinate by coordinate. -/
theorem blockClock_comp {u v : ι → ℝ} (hu : ∀ i, 0 ≤ u i) (hv : ∀ i, 0 ≤ v i) : blockClock v ∘ₖ blockClock u = blockClock (u + v) := by
  ext x : 1
  rw [Kernel.comp_apply, blockClock_apply, blockClock_apply]
  symm
  refine Measure.pi_eq fun s hs => ?_
  rw [Measure.bind_apply (MeasurableSet.univ_pi hs) (Kernel.aemeasurable _)]
  simp only [blockClock_apply, Measure.pi_pi]
  rw [lintegral_pi_prod (f := fun i t => clock (v i) t (s i)) fun i => (clock (v i)).measurable_coe (hs i)]
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [← Measure.bind_apply (hs i) (Kernel.aemeasurable _), clock_bind (hu i) (hv i)]
  rfl

/-- **The order does not matter**, from every start. -/
theorem blockClock_comm {u v : ι → ℝ} (hu : ∀ i, 0 ≤ u i) (hv : ∀ i, 0 ≤ v i) : blockClock v ∘ₖ blockClock u = blockClock u ∘ₖ blockClock v := by
  rw [blockClock_comp hu hv, blockClock_comp hv hu, add_comm]

/-- No time, no change. A coordinate with the time 0 is held. -/
theorem clock_zero (x : ℝ) : clock 0 x = Measure.dirac x := by
  have : var 0 = 0 := by simp [var]
  rw [clock_apply, this, gaussianReal_zero_var]; simp

theorem blockClock_zero : blockClock (0 : ι → ℝ) = Kernel.id := by
  ext x : 1
  rw [blockClock_apply, Kernel.id_apply]
  refine Measure.pi_eq fun s hs => ?_
  simp only [Pi.zero_apply, clock_zero]
  rw [Measure.dirac_apply' _ (MeasurableSet.univ_pi hs)]
  simp only [Measure.dirac_apply' _ (hs _)]
  by_cases h : ∀ i, x i ∈ s i
  · rw [Set.indicator_of_mem (Set.mem_univ_pi.mpr h)]
    exact (Finset.prod_eq_one fun i _ => Set.indicator_of_mem (h i) _).symm
  · rw [Set.indicator_of_notMem (fun h' => h (Set.mem_univ_pi.mp h'))]
    obtain ⟨i, hi⟩ := not_forall.mp h
    exact (Finset.prod_eq_zero (Finset.mem_univ i) (Set.indicator_of_notMem hi _)).symm

/-- **The cancellation behind composing exact reverse steps.** The marginal `p₁` in the middle cancels in Bayes' formula. -/
theorem reverse_comp {Y : Type*} [MeasurableSpace Y] (μ : Measure Y) (p₀ p₂ : ℝ) {p₁ K₁ K₂ : Y → ℝ} (h : ∀ y, p₁ y ≠ 0) :
    ∫ y, p₀ * K₁ y / p₁ y * (p₁ y * K₂ y / p₂) ∂μ = p₀ * (∫ y, K₁ y * K₂ y ∂μ) / p₂ := by
  rw [← integral_const_mul, ← integral_div]
  refine integral_congr_ae (.of_forall fun y => ?_)
  have := h y
  field_simp

/-! ### Products and ports -/

/-- **The product of diffused experts is not the diffused product.** Two experts `N(0, 1)` are left unchanged by every clock. The product
of their densities is that of `N(0, 1/2)` up to a constant, and this law does change. -/
theorem product_gap {u : ℝ} (hu : 0 < u) :
    (gaussianReal 0 1).bind (clock u) = gaussianReal 0 1 ∧
      (∀ x, gaussianPDFReal 0 1 x * gaussianPDFReal 0 1 x = (√(4 * Real.pi))⁻¹ * gaussianPDFReal 0 (1 / 2) x) ∧
      (∃ v : ℝ≥0, (v : ℝ) = 1 - Real.exp (-u) / 2 ∧ (gaussianReal 0 (1 / 2)).bind (clock u) = gaussianReal 0 v) ∧
      (gaussianReal 0 (1 / 2)).bind (clock u) ≠ gaussianReal 0 (1 / 2) := by
  obtain ⟨v, hv, h1⟩ := diffuse_gaussian hu.le 0 1
  obtain ⟨w, hw, h2⟩ := diffuse_gaussian hu.le 0 (1 / 2)
  rw [mul_zero] at h1 h2
  have hv1 : v = 1 := NNReal.coe_injective (by rw [hv]; push_cast; ring)
  have hw1 : (w : ℝ) = 1 - Real.exp (-u) / 2 := by rw [hw]; push_cast; ring
  refine ⟨by rw [h1, hv1], fun x => ?_, ⟨w, hw1, h2⟩, fun h => ?_⟩
  · simp only [gaussianPDFReal]
    push_cast
    rw [mul_mul_mul_comm, ← Real.exp_add, ← mul_assoc]
    congr 1
    · rw [← mul_inv, ← mul_inv, ← Real.sqrt_mul (by positivity), ← Real.sqrt_mul (by positivity)]
      ring_nf
    · ring_nf
  · rw [h2, gaussianReal_ext_iff] at h
    have h3 := congrArg NNReal.toReal h.2
    rw [hw1] at h3
    push_cast at h3
    have : Real.exp (-u) < 1 := Real.exp_lt_one_iff.mpr (by linarith)
    linarith

/-- **A port**: a copy of `y` that has been diffused over the time `u` and is then read with the variance `r`. -/
theorem port_law {u : ℝ} (hu : 0 ≤ u) (y : ℝ) (r : ℝ≥0) :
    ∃ V : ℝ≥0, (V : ℝ) = r + (1 - Real.exp (-u)) ∧
      (clock u y).bind (fun z => gaussianReal z r) = gaussianReal (Real.exp (-u / 2) * y) V := by
  have h := gaussian_step (Real.exp (-u / 2) * y) 1 (var u) r
  simp only [one_mul] at h
  refine ⟨_, ?_, h⟩
  rw [NNReal.coe_add, NNReal.coe_mul, coe_var hu, NNReal.coe_mk]; ring

/-- **The message of a port** as a function of the clean `y`: for `V > 0` the precision `a² / V` and the information `a m / V`. The
identity itself needs no condition on `V`. -/
theorem port_message (a m y V : ℝ) :
    Real.exp (-(m - a * y) ^ 2 / (2 * V)) = Real.exp (-m ^ 2 / (2 * V)) * Real.exp (a * m / V * y - a ^ 2 / V * y ^ 2 / 2) := by
  rw [← Real.exp_add]; congr 1; ring

/-! ### Overlapping generators -/

/-- **The gap between two orders** of shrinking along `A` by `p` and along `B` by `q`. The note has projectors `A`, `B`, `p = exp (-u/2)` and
`q = exp (-v/2)`. -/
theorem order_gap {R : Type*} [Ring R] [Algebra ℝ R] (A B : R) (p q : ℝ) :
    (1 + (q - 1) • B) * (1 + (p - 1) • A) - (1 + (p - 1) • A) * (1 + (q - 1) • B) = ((1 - p) * (1 - q)) • (B * A - A * B) := by
  simp only [mul_add, add_mul, one_mul, mul_one, smul_mul_assoc, mul_smul_comm]
  module

/-- The projectors onto `(1, 0)` and `(1, 1) / √2` do not commute. Started at `(1, 0)` the gap is a multiple of `(0, 1/2)`. -/
theorem order_gap_example :
    (!![1 / 2, 1 / 2; 1 / 2, 1 / 2] * !![1, 0; 0, 0] - !![1, 0; 0, 0] * !![1 / 2, 1 / 2; 1 / 2, 1 / 2] : Matrix (Fin 2) (Fin 2) ℝ).mulVec ![1, 0] =
      ![0, 1 / 2] := by
  ext i; fin_cases i <;> simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two]

/-- **An adaptive choice needs its own check.** Keeping and flipping a fair bit both preserve its law, but flipping exactly when the bit
is 1 always gives 0. -/
theorem adaptive_choice :
    (∀ b : Bool, (Finset.univ.filter fun a : Bool => id a = b).card = 1) ∧ (∀ b : Bool, (Finset.univ.filter fun a : Bool => (!a) = b).card = 1) ∧
      ∀ a : Bool, (if a then !a else id a) = false := by decide

end Lenticulum.BlockClocks
