import Mathlib.MeasureTheory.Integral.Layercake
import Mathlib.MeasureTheory.Measure.Dirac
import Mathlib.MeasureTheory.Measure.Real
import Mathlib.Probability.ConditionalProbability

/-!
# Approximate conditionals from an approximate joint law

`vault/Research Questions/Relation and Clock Experiments.md` §4 and `vault/Relation Learners/Uniform Approximation of Compact Relations.md` §5. Two finite
measures differ by at most `δ` on every event.

* `cond_real_sub_le_max`: their conditionals on `A` differ by at most `δ / max (p A) (q A)` on every event.
* `cond_real_sub_le`: with a cutoff `m > δ` on the mass of `A` under the first measure, by at most `δ / m`; the second conditional is then defined.
* `cond_bound_attained`: the constant is the best one, for every `0 ≤ δ ≤ m ≤ 1` with `m > 0`.
* `integral_cond_sub_le`: the integrals of a function whose values lie in an interval of length `D` differ by at most `D δ / max (p A) (q A)`. For Lipschitz functions
  with constant 1 on a set of diameter `D` this is the bound on `W₁` in its dual form.
-/

open MeasureTheory ProbabilityTheory

namespace Lenticulum.ConditionalVariation

variable {Ω : Type*} [MeasurableSpace Ω]

theorem cond_real_eq (r : Measure Ω) {A : Set Ω} (hA : MeasurableSet A) (B : Set Ω) : (r[|A]).real B = r.real (A ∩ B) / r.real A := by
  rw [Measure.real, cond_apply hA, ENNReal.toReal_mul, ENNReal.toReal_inv, div_eq_inv_mul]; rfl

/-- The case in which the first measure gives `A` the larger mass. -/
theorem cond_real_sub_le_of_le {p q : Measure Ω} [IsFiniteMeasure p] [IsFiniteMeasure q] {δ : ℝ}
    (h : ∀ B, MeasurableSet B → |p.real B - q.real B| ≤ δ) {A : Set Ω} (hA : MeasurableSet A) (hq : 0 < q.real A) (hqp : q.real A ≤ p.real A)
    {B : Set Ω} (hB : MeasurableSet B) : |(p[|A]).real B - (q[|A]).real B| ≤ δ / p.real A := by
  have hp := hq.trans_le hqp
  have one : ∀ C, MeasurableSet C → p.real (A ∩ C) / p.real A - q.real (A ∩ C) / q.real A ≤ δ / p.real A := fun C hC => by
    have h1 : q.real (A ∩ C) / p.real A ≤ q.real (A ∩ C) / q.real A := div_le_div_of_nonneg_left measureReal_nonneg hq hqp
    have h2 : (p.real (A ∩ C) - q.real (A ∩ C)) / p.real A ≤ δ / p.real A :=
      div_le_div_of_nonneg_right ((le_abs_self _).trans (h _ (hA.inter hC))) hp.le
    rw [sub_div] at h2
    linarith
  have compl : ∀ r : Measure Ω, IsFiniteMeasure r → 0 < r.real A → r.real (A ∩ Bᶜ) / r.real A = 1 - r.real (A ∩ B) / r.real A := fun r _ hr => by
    have h3 : r.real (A ∩ B) + r.real (A ∩ Bᶜ) = r.real A := by
      rw [← Set.diff_eq]; exact measureReal_inter_add_diff hB
    rw [eq_sub_iff_add_eq, ← add_div, add_comm, h3, div_self hr.ne']
  rw [cond_real_eq p hA, cond_real_eq q hA, abs_le]
  have h4 := one Bᶜ hB.compl
  rw [compl p inferInstance hp, compl q inferInstance hq] at h4
  exact ⟨by linarith, one B hB⟩

/-- **The error of a conditional law** is at most the error of the joint law, divided by the larger mass of the condition. -/
theorem cond_real_sub_le_max {p q : Measure Ω} [IsFiniteMeasure p] [IsFiniteMeasure q] {δ : ℝ}
    (h : ∀ B, MeasurableSet B → |p.real B - q.real B| ≤ δ) {A : Set Ω} (hA : MeasurableSet A) (hp : 0 < p.real A) (hq : 0 < q.real A)
    {B : Set Ω} (hB : MeasurableSet B) : |(p[|A]).real B - (q[|A]).real B| ≤ δ / max (p.real A) (q.real A) := by
  rcases le_total (q.real A) (p.real A) with hle | hle
  · rw [max_eq_left hle]
    exact cond_real_sub_le_of_le h hA hq hle hB
  · rw [max_eq_right hle, abs_sub_comm]
    exact cond_real_sub_le_of_le (fun C hC => abs_sub_comm (p.real C) (q.real C) ▸ h C hC) hA hp hle hB

/-- **One bound for all queries above a cutoff.** The second measure need not be close in any other sense, and its conditional is defined. -/
theorem cond_real_sub_le {p q : Measure Ω} [IsFiniteMeasure p] [IsFiniteMeasure q] {δ m : ℝ}
    (h : ∀ B, MeasurableSet B → |p.real B - q.real B| ≤ δ) {A : Set Ω} (hA : MeasurableSet A) (hm : δ < m) (hpA : m ≤ p.real A)
    {B : Set Ω} (hB : MeasurableSet B) : 0 < q.real A ∧ |(p[|A]).real B - (q[|A]).real B| ≤ δ / m := by
  have h1 := h A hA
  have hδ : 0 ≤ δ := (abs_nonneg _).trans h1
  have hm0 : 0 < m := hδ.trans_lt hm
  have hq : 0 < q.real A := by linarith [(abs_le.mp h1).2]
  exact ⟨hq, (cond_real_sub_le_max h hA (hm0.trans_le hpA) hq hB).trans (div_le_div_of_nonneg_left hδ hm0 (hpA.trans (le_max_left _ _)))⟩

/-! ### The constant is the best one -/

/-- The measure with the masses `w` on three points. -/
noncomputable def threePoint (w : Fin 3 → ℝ) : Measure (Fin 3) := ∑ i, ENNReal.ofReal (w i) • Measure.dirac i

instance (w : Fin 3 → ℝ) : IsFiniteMeasure (threePoint w) := by
  refine ⟨?_⟩
  simp [threePoint, Fin.sum_univ_three]

open Classical in
theorem threePoint_real {w : Fin 3 → ℝ} (hw : ∀ i, 0 ≤ w i) (B : Set (Fin 3)) : (threePoint w).real B = ∑ i, if i ∈ B then w i else 0 := by
  rw [Measure.real, threePoint, Measure.finsetSum_apply, ENNReal.toReal_sum fun i _ => by simp [Set.indicator_apply]; split_ifs <;> simp]
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases h : i ∈ B <;> simp [h, hw i]

/-- **The bound is attained** for every error `δ` and every mass `m ≥ δ` of the condition, by probability measures. -/
theorem cond_bound_attained {δ m : ℝ} (hδ : 0 ≤ δ) (hm0 : 0 < m) (hδm : δ ≤ m) (hm : m ≤ 1) :
    ∃ p q : Measure (Fin 3), IsProbabilityMeasure p ∧ IsProbabilityMeasure q ∧ (∀ B, |p.real B - q.real B| ≤ δ) ∧
      ∃ A B, p.real A = m ∧ q.real A = m ∧ |(p[|A]).real B - (q[|A]).real B| = δ / m := by
  classical
  have hp : ∀ i, 0 ≤ (![m, 0, 1 - m] : Fin 3 → ℝ) i := fun i => by fin_cases i <;> simp [hm0.le, hm]
  have hq : ∀ i, 0 ≤ (![m - δ, δ, 1 - m] : Fin 3 → ℝ) i := fun i => by fin_cases i <;> simp [hδm, hδ, hm]
  have hpr : ∀ w : Fin 3 → ℝ, (∀ i, 0 ≤ w i) → w 0 + w 1 + w 2 = 1 → IsProbabilityMeasure (threePoint w) := fun w hw h1 => by
    have : (threePoint w).real Set.univ = 1 := by rw [threePoint_real hw]; simpa [Fin.sum_univ_three] using h1
    exact ⟨by rw [← ENNReal.ofReal_toReal (measure_ne_top (threePoint w) Set.univ), ← Measure.real, this, ENNReal.ofReal_one]⟩
  refine ⟨threePoint ![m, 0, 1 - m], threePoint ![m - δ, δ, 1 - m], hpr _ hp (by simp), hpr _ hq (by simp), fun B => ?_, {0, 1}, {1}, ?_, ?_, ?_⟩
  · rw [threePoint_real hp, threePoint_real hq, abs_le]
    simp only [Fin.sum_univ_three, Matrix.cons_val]
    constructor <;> split_ifs <;> linarith
  · rw [threePoint_real hp]; simp [Fin.sum_univ_three]
  · rw [threePoint_real hq]; simp [Fin.sum_univ_three]
  · rw [cond_real_eq _ (Set.toFinite _).measurableSet, cond_real_eq _ (Set.toFinite _).measurableSet, threePoint_real hp, threePoint_real hp,
      threePoint_real hq, threePoint_real hq]
    simp [Fin.sum_univ_three, abs_of_nonneg, hδ, hm0.le, div_nonneg]

/-! ### Integrals -/

/-- Probability measures that differ by at most `ε` on every event integrate a function with values in `[a, a + D]` to values that differ by at most `D ε`. -/
theorem integral_sub_le {p q : Measure Ω} [IsProbabilityMeasure p] [IsProbabilityMeasure q] {ε : ℝ}
    (h : ∀ B, MeasurableSet B → |p.real B - q.real B| ≤ ε) {f : Ω → ℝ} (hf : Measurable f) {a D : ℝ} (hD : 0 ≤ D)
    (hfp : ∀ᵐ x ∂p, f x ∈ Set.Icc a (a + D)) (hfq : ∀ᵐ x ∂q, f x ∈ Set.Icc a (a + D)) : |∫ x, f x ∂p - ∫ x, f x ∂q| ≤ D * ε := by
  have key : ∀ r : Measure Ω, IsProbabilityMeasure r → (∀ᵐ x ∂r, f x ∈ Set.Icc a (a + D)) →
      ∫ x, f x ∂r = a + ∫ t in (0 : ℝ)..D, r.real {x | t ≤ f x - a} := fun r _ hr => by
    have hi : Integrable f r := Integrable.of_mem_Icc a (a + D) hf.aemeasurable hr
    have hg : Integrable (fun x => f x - a) r := hi.sub (integrable_const a)
    have h1 : ∫ x, (f x - a) ∂r = ∫ t in Set.Ioc 0 D, r.real {x | t ≤ f x - a} :=
      hg.integral_eq_integral_Ioc_meas_le (hr.mono fun x hx => sub_nonneg.mpr hx.1) (hr.mono fun x hx => by
        change f x - a ≤ D; linarith [hx.2])
    rw [integral_sub hi (integrable_const a), integral_const, probReal_univ, one_smul] at h1
    rw [intervalIntegral.integral_of_le hD, ← h1]; ring
  have hint : ∀ r : Measure Ω, IsProbabilityMeasure r → IntervalIntegrable (fun t => r.real {x | t ≤ f x - a}) volume 0 D := fun r _ =>
    Antitone.intervalIntegrable fun s t hst => measureReal_mono fun x (hx : t ≤ f x - a) => hst.trans hx
  rw [key p inferInstance hfp, key q inferInstance hfq, add_sub_add_left_eq_sub,
    ← intervalIntegral.integral_sub (hint p inferInstance) (hint q inferInstance)]
  have := intervalIntegral.norm_integral_le_of_norm_le_const (a := 0) (b := D) (C := ε)
    (f := fun t => p.real {x | t ≤ f x - a} - q.real {x | t ≤ f x - a}) fun t _ => h _ (measurableSet_le measurable_const (hf.sub_const a))
  rwa [Real.norm_eq_abs, sub_zero, abs_of_nonneg hD, mul_comm] at this

/-- **Integrals under approximate conditionals.** If `f` has its values on `A` in an interval of length `D`, its conditional expectations given `A` differ by at
most `D δ / max (p A) (q A)`. -/
theorem integral_cond_sub_le {p q : Measure Ω} [IsFiniteMeasure p] [IsFiniteMeasure q] {δ : ℝ}
    (h : ∀ B, MeasurableSet B → |p.real B - q.real B| ≤ δ) {A : Set Ω} (hA : MeasurableSet A) (hp : 0 < p.real A) (hq : 0 < q.real A)
    {f : Ω → ℝ} (hf : Measurable f) {a D : ℝ} (hD : 0 ≤ D) (hfA : ∀ x ∈ A, f x ∈ Set.Icc a (a + D)) :
    |∫ x, f x ∂(p[|A]) - ∫ x, f x ∂(q[|A])| ≤ D * (δ / max (p.real A) (q.real A)) := by
  have hne : ∀ r : Measure Ω, 0 < r.real A → r A ≠ 0 := fun r hr h0 => by simp [Measure.real, h0] at hr
  haveI := cond_isProbabilityMeasure (hne p hp)
  haveI := cond_isProbabilityMeasure (hne q hq)
  exact integral_sub_le (fun B hB => cond_real_sub_le_max h hA hp hq hB) hf hD ((ae_cond_mem hA).mono hfA) ((ae_cond_mem hA).mono hfA)

end Lenticulum.ConditionalVariation
