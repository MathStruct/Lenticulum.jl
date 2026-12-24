import Mathlib.MeasureTheory.Measure.Real
import Mathlib.Probability.ConditionalProbability

/-!
# Approximate conditionals from an approximate joint law

`vault/Relation Learners/Uniform Approximation of Compact Relations.md` §5. `cond_real_sub_le`: if two laws differ by at most `δ` on every event, their
conditionals on an event of mass at least `m > δ` differ by at most `2 δ / m` on every event.
-/

open MeasureTheory ProbabilityTheory

namespace Lenticulum.ConditionalVariation

/-- **One bound for all queries above a cutoff.** The second law need not be close in any other sense, and its conditional is defined. -/
theorem cond_real_sub_le {Ω : Type*} [MeasurableSpace Ω] {p q : Measure Ω} [IsFiniteMeasure p] [IsFiniteMeasure q] {δ m : ℝ}
    (h : ∀ B, MeasurableSet B → |p.real B - q.real B| ≤ δ) {A : Set Ω} (hA : MeasurableSet A) (hm : δ < m) (hpA : m ≤ p.real A)
    {B : Set Ω} (hB : MeasurableSet B) : 0 < q.real A ∧ |(p[|A]).real B - (q[|A]).real B| ≤ 2 * δ / m := by
  have h1 := h A hA
  have h2 := h (A ∩ B) (hA.inter hB)
  have hδ : 0 ≤ δ := (abs_nonneg _).trans h1
  have hm0 : 0 < m := hδ.trans_lt hm
  have hp : 0 < p.real A := hm0.trans_le hpA
  have hq : 0 < q.real A := by linarith [(abs_le.mp h1).2]
  refine ⟨hq, ?_⟩
  have hcond : ∀ r : Measure Ω, (r[|A]).real B = r.real (A ∩ B) / r.real A := fun r => by
    rw [Measure.real, cond_apply hA, ENNReal.toReal_mul, ENNReal.toReal_inv, div_eq_inv_mul]; rfl
  rw [hcond, hcond]
  have hq1 : q.real (A ∩ B) ≤ q.real A := measureReal_mono Set.inter_subset_left
  have hq0 : 0 ≤ q.real (A ∩ B) := measureReal_nonneg
  have h3 : p.real (A ∩ B) / p.real A - q.real (A ∩ B) / q.real A =
      ((p.real (A ∩ B) - q.real (A ∩ B)) - q.real (A ∩ B) / q.real A * (p.real A - q.real A)) / p.real A := by field_simp; ring
  have h4 : |q.real (A ∩ B) / q.real A * (p.real A - q.real A)| ≤ δ := by
    rw [abs_mul, abs_of_nonneg (by positivity)]
    calc _ ≤ 1 * δ := mul_le_mul ((div_le_one hq).mpr hq1) h1 (abs_nonneg _) zero_le_one
      _ = δ := one_mul δ
  rw [h3, abs_div, abs_of_pos hp]
  calc _ ≤ 2 * δ / p.real A := by
        gcongr
        exact (abs_sub _ _).trans (by linarith)
    _ ≤ 2 * δ / m := by gcongr

end Lenticulum.ConditionalVariation
