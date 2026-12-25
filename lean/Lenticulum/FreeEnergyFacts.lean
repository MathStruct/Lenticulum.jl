import Mathlib.InformationTheory.KullbackLeibler.Basic
import Mathlib.MeasureTheory.Measure.Prod
import Mathlib.MeasureTheory.Measure.Typeclasses.NullSingletonClass
import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog
import Mathlib.Topology.Algebra.Order.LiminfLimsup
import Mathlib.Tactic

/-!
# Energies and entropies: the facts behind the table

`vault/Foundations/Energies and Entropies.md`, on finite sets except where a measure is named.

* `freeEnergy_eq`, `freeEnergy_ge`, `freeEnergy_eq_iff`: at the temperature `T` the free energy is `-T log Z` plus `T` times a divergence, so its only minimiser is the Gibbs
  distribution. `freeEnergy_min_tendsto`: for `T → 0` the least free energy becomes the least energy. `gibbs_tendsto_zero`,
  `gibbs_eq_of_energy_eq`: and the belief concentrates on the states with the least energy, with equal shares.
* `predictive_cancels`: with an unobserved output the expected energy cancels a conditional entropy.
* `entropy_nonneg`, `entropy_eq_zero_iff`, `copy_divergence`, `copy_divergence_top`: Shannon's entropy is the divergence of a copied variable from two independent ones, and this
  divergence is infinite for every law that gives no mass to single points.
* `merit_not_energy`: a squared gradient norm is not the potential.
-/

open Finset MeasureTheory Filter Topology InformationTheory
open scoped ENNReal

namespace Lenticulum.FreeEnergyFacts

variable {X Y : Type*} [Fintype X] [Fintype Y]

/-- Shannon's entropy. -/
noncomputable def entropy (q : X → ℝ) : ℝ := ∑ x, Real.negMulLog (q x)

/-! ### Temperature -/

/-- The partition function. -/
noncomputable def Z (E : X → ℝ) (T : ℝ) : ℝ := ∑ x, Real.exp (-E x / T)

/-- The Gibbs distribution. -/
noncomputable def gibbs (E : X → ℝ) (T : ℝ) (x : X) : ℝ := Real.exp (-E x / T) / Z E T

/-- The free energy of the belief `q`, `𝔼 E - T H`. -/
noncomputable def freeEnergy (E : X → ℝ) (T : ℝ) (q : X → ℝ) : ℝ := ∑ x, q x * E x - T * entropy q

theorem Z_pos [Nonempty X] (E : X → ℝ) (T : ℝ) : 0 < Z E T := sum_pos (fun _ _ => Real.exp_pos _) univ_nonempty

theorem gibbs_pos [Nonempty X] (E : X → ℝ) (T : ℝ) (x : X) : 0 < gibbs E T x := div_pos (Real.exp_pos _) (Z_pos E T)

theorem sum_gibbs [Nonempty X] (E : X → ℝ) (T : ℝ) : ∑ x, gibbs E T x = 1 := by
  simp only [gibbs]; rw [← sum_div]; exact div_self (Z_pos E T).ne'

/-- **The free energy is a constant plus a divergence** from the Gibbs distribution `g`, written with `klFun t = t log t + 1 - t`. -/
theorem freeEnergy_eq [Nonempty X] (E : X → ℝ) {T : ℝ} (hT : 0 < T) {q : X → ℝ} (h1 : ∑ x, q x = 1) :
    freeEnergy E T q = -T * Real.log (Z E T) + T * ∑ x, gibbs E T x * klFun (q x / gibbs E T x) := by
  have h : ∀ x, gibbs E T x * klFun (q x / gibbs E T x) = q x * E x / T + q x * Real.log (Z E T) - Real.negMulLog (q x) + gibbs E T x - q x := fun x => by
    have hg := gibbs_pos E T x
    have hl : Real.log (gibbs E T x) = -E x / T - Real.log (Z E T) := by rw [gibbs, Real.log_div (Real.exp_pos _).ne' (Z_pos E T).ne', Real.log_exp]
    rcases eq_or_ne (q x) 0 with h0 | h0
    · simp [h0, klFun]
    · rw [klFun, Real.log_div h0 hg.ne', hl, Real.negMulLog]
      field_simp; ring
  simp only [h, sum_sub_distrib, sum_add_distrib, ← sum_mul, ← sum_div, h1, sum_gibbs, freeEnergy, entropy]
  field_simp; ring

theorem freeEnergy_ge [Nonempty X] (E : X → ℝ) {T : ℝ} (hT : 0 < T) {q : X → ℝ} (h0 : ∀ x, 0 ≤ q x) (h1 : ∑ x, q x = 1) : -T * Real.log (Z E T) ≤ freeEnergy E T q := by
  rw [freeEnergy_eq E hT h1, le_add_iff_nonneg_right]
  exact mul_nonneg hT.le (sum_nonneg fun x _ => mul_nonneg (gibbs_pos E T x).le (klFun_nonneg (div_nonneg (h0 x) (gibbs_pos E T x).le)))

/-- **The Gibbs distribution is the only minimiser.** -/
theorem freeEnergy_eq_iff [Nonempty X] (E : X → ℝ) {T : ℝ} (hT : 0 < T) {q : X → ℝ} (h0 : ∀ x, 0 ≤ q x) (h1 : ∑ x, q x = 1) :
    freeEnergy E T q = -T * Real.log (Z E T) ↔ q = gibbs E T := by
  have hn : ∀ x, 0 ≤ q x / gibbs E T x := fun x => div_nonneg (h0 x) (gibbs_pos E T x).le
  rw [freeEnergy_eq E hT h1, add_eq_left, mul_eq_zero, or_iff_right hT.ne', sum_eq_zero_iff_of_nonneg fun x _ => mul_nonneg (gibbs_pos E T x).le (klFun_nonneg (hn x))]
  simp only [mem_univ, true_implies, mul_eq_zero, (gibbs_pos E T _).ne', false_or, klFun_eq_zero_iff (hn _), div_eq_one_iff_eq (gibbs_pos E T _).ne']
  exact funext_iff.symm

/-- The least free energy lies below the least energy, by at most `T log |X|`. -/
theorem freeEnergy_min_bounds [Nonempty X] (E : X → ℝ) {T : ℝ} (hT : 0 < T) {x₀ : X} (hx : ∀ x, E x₀ ≤ E x) :
    E x₀ - T * Real.log (Fintype.card X) ≤ -T * Real.log (Z E T) ∧ -T * Real.log (Z E T) ≤ E x₀ := by
  have hc : (0 : ℝ) < Fintype.card X := by exact_mod_cast Fintype.card_pos
  constructor
  · have h1 : Z E T ≤ Fintype.card X * Real.exp (-E x₀ / T) := by
      refine (sum_le_card_nsmul univ _ _ fun x _ => ?_).trans_eq (by rw [card_univ, nsmul_eq_mul])
      exact Real.exp_le_exp.2 (div_le_div_of_nonneg_right (neg_le_neg (hx x)) hT.le)
    have h2 := Real.log_le_log (Z_pos E T) h1
    rw [Real.log_mul hc.ne' (Real.exp_pos _).ne', Real.log_exp] at h2
    have h3 := mul_le_mul_of_nonneg_left h2 hT.le
    have h4 : T * (Real.log (Fintype.card X) + -E x₀ / T) = T * Real.log (Fintype.card X) - E x₀ := by field_simp; ring
    linarith
  · have h1 : Real.exp (-E x₀ / T) ≤ Z E T := single_le_sum (f := fun x => Real.exp (-E x / T)) (fun _ _ => (Real.exp_pos _).le) (mem_univ x₀)
    have h2 := Real.log_le_log (Real.exp_pos _) h1
    rw [Real.log_exp, div_le_iff₀ hT] at h2
    linarith

/-- **At temperature zero** free-energy minimisation is energy minimisation. -/
theorem freeEnergy_min_tendsto [Nonempty X] (E : X → ℝ) {x₀ : X} (hx : ∀ x, E x₀ ≤ E x) :
    Tendsto (fun T => -T * Real.log (Z E T)) (𝓝[>] 0) (𝓝 (E x₀)) := by
  have h : Tendsto (fun T : ℝ => E x₀ - T * Real.log (Fintype.card X)) (𝓝[>] 0) (𝓝 (E x₀)) := by
    have : Tendsto (fun T : ℝ => E x₀ - T * Real.log (Fintype.card X)) (𝓝 0) (𝓝 (E x₀ - 0 * Real.log (Fintype.card X))) :=
      tendsto_const_nhds.sub (tendsto_id.mul_const _)
    rw [zero_mul, sub_zero] at this
    exact this.mono_left nhdsWithin_le_nhds
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' h tendsto_const_nhds ?_ ?_
  · filter_upwards [self_mem_nhdsWithin] with T hT using (freeEnergy_min_bounds E hT hx).1
  · filter_upwards [self_mem_nhdsWithin] with T hT using (freeEnergy_min_bounds E hT hx).2

/-- What the Gibbs belief gives to a state decays with its distance in energy. -/
theorem gibbs_le [Nonempty X] (E : X → ℝ) (T : ℝ) (x₀ x : X) : gibbs E T x ≤ Real.exp (-(E x - E x₀) / T) := by
  have h : Real.exp (-E x₀ / T) ≤ Z E T := single_le_sum (f := fun x => Real.exp (-E x / T)) (fun _ _ => (Real.exp_pos _).le) (mem_univ x₀)
  rw [gibbs, div_le_iff₀ (Z_pos E T)]
  refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left h (Real.exp_pos _).le)
  rw [← Real.exp_add]; congr 1; ring

/-- **At temperature zero the belief concentrates on the least energies**, on a point if there is only one. -/
theorem gibbs_tendsto_zero [Nonempty X] (E : X → ℝ) {x₀ x : X} (hx : E x₀ < E x) : Tendsto (fun T => gibbs E T x) (𝓝[>] 0) (𝓝 0) := by
  have h : Tendsto (fun T : ℝ => Real.exp (-(E x - E x₀) / T)) (𝓝[>] 0) (𝓝 0) := by
    refine Real.tendsto_exp_atBot.comp ?_
    change Tendsto (fun T : ℝ => -(E x - E x₀) * T⁻¹) _ _
    exact tendsto_inv_nhdsGT_zero.const_mul_atTop_of_neg (by linarith)
  exact squeeze_zero (fun T => (gibbs_pos E T x).le) (fun T => gibbs_le E T x₀ x) h

/-- States with the same energy keep the same share, at every temperature. -/
theorem gibbs_eq_of_energy_eq (E : X → ℝ) (T : ℝ) {x y : X} (h : E x = E y) : gibbs E T x = gibbs E T y := by rw [gibbs, gibbs, h]

/-! ### Entropies -/

/-- **The predictive case**: for a likelihood `k` whose output is not observed, the expected energy cancels the conditional entropy and the entropy of the input is left. -/
theorem predictive_cancels (m : X → ℝ) {k : X → Y → ℝ} (hk : ∀ x, ∑ y, k x y = 1) :
    ∑ x, ∑ y, m x * k x y * -Real.log (k x y) - ∑ x, ∑ y, Real.negMulLog (m x * k x y) = -entropy m := by
  have h : ∀ x, ∑ y, m x * k x y * -Real.log (k x y) - ∑ y, Real.negMulLog (m x * k x y) = -Real.negMulLog (m x) := fun x => by
    rw [← sum_sub_distrib, ← one_mul (Real.negMulLog (m x)), ← hk x, sum_mul, ← sum_neg_distrib]
    exact sum_congr rfl fun y _ => by rw [Real.negMulLog_mul, Real.negMulLog, Real.negMulLog]; ring
  rw [← sum_sub_distrib, entropy, ← sum_neg_distrib]
  exact sum_congr rfl fun x _ => h x

theorem entropy_nonneg {q : X → ℝ} (h0 : ∀ x, 0 ≤ q x) (h1 : ∑ x, q x = 1) : 0 ≤ entropy q :=
  sum_nonneg fun x _ => Real.negMulLog_nonneg (h0 x) (h1 ▸ single_le_sum (fun y _ => h0 y) (mem_univ x))

/-- It vanishes exactly for the certain laws. -/
theorem entropy_eq_zero_iff [DecidableEq X] {q : X → ℝ} (h0 : ∀ x, 0 ≤ q x) (h1 : ∑ x, q x = 1) : entropy q = 0 ↔ ∃ x, q = Pi.single x 1 := by
  have hle : ∀ x, q x ≤ 1 := fun x => h1 ▸ single_le_sum (fun y _ => h0 y) (mem_univ x)
  constructor
  · intro h
    rw [entropy, sum_eq_zero_iff_of_nonneg fun x _ => Real.negMulLog_nonneg (h0 x) (hle x)] at h
    obtain ⟨x, hx⟩ : ∃ x, q x ≠ 0 := by
      by_contra hc
      push Not at hc
      simp [hc] at h1
    have hx1 : q x = 1 := by
      have h2 := h x (mem_univ x)
      rw [Real.negMulLog, neg_mul, neg_eq_zero, mul_eq_zero, or_iff_right hx, Real.log_eq_zero] at h2
      rcases h2 with h2 | h2 | h2
      · exact absurd h2 hx
      · exact h2
      · linarith [h0 x]
    refine ⟨x, funext fun y => ?_⟩
    by_cases hy : y = x
    · rw [hy, hx1, Pi.single_eq_same]
    · rw [Pi.single_eq_of_ne hy]
      have h3 : ∑ y ∈ univ.erase x, q y = 0 := by have := add_sum_erase univ q (mem_univ x); linarith
      exact (sum_eq_zero_iff_of_nonneg fun y _ => h0 y).1 h3 y (mem_erase.2 ⟨hy, mem_univ y⟩)
  · rintro ⟨x, rfl⟩
    exact sum_eq_zero fun y _ => by by_cases hy : y = x <;> simp [hy]

/-- **Entropy is the failure of copying**: the divergence of `(x, x)` from two independent draws is Shannon's entropy. -/
theorem copy_divergence [DecidableEq X] {q : X → ℝ} : ∑ z : X × X, (if z.1 = z.2 then q z.1 else 0) * Real.log ((if z.1 = z.2 then q z.1 else 0) / (q z.1 * q z.2)) = entropy q := by
  rw [Fintype.sum_prod_type]
  refine sum_congr rfl fun x _ => ?_
  rw [sum_eq_single x (fun y _ hy => by simp [Ne.symm hy]) (by simp)]
  rcases eq_or_ne (q x) 0 with h | h
  · simp [h]
  · simp only [ite_true]
    rw [div_mul_cancel_left₀ h, Real.log_inv, Real.negMulLog]; ring

/-- **For a law that gives no mass to single points it is infinite**: the diagonal has mass one under the copy and mass zero under two independent draws. -/
theorem copy_divergence_top {Ω : Type*} [MeasurableSpace Ω] [StandardBorelSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ] [NullSingletonClass μ] :
    klDiv (μ.map fun x => (x, x)) (μ.prod μ) = ∞ := by
  refine klDiv_of_not_ac fun h => ?_
  have hd : MeasurableSet (Set.diagonal Ω) := measurableSet_diagonal
  have h0 : (μ.prod μ) (Set.diagonal Ω) = 0 := by
    rw [Measure.prod_apply hd]
    have : ∀ x, Prod.mk x ⁻¹' Set.diagonal Ω = {x} := fun x => by ext y; simp [eq_comm]
    simp [this]
  have h1 := h h0
  rw [Measure.map_apply (by fun_prop) hd] at h1
  have : (fun x : Ω => (x, x)) ⁻¹' Set.diagonal Ω = Set.univ := by ext; simp
  rw [this, measure_univ] at h1
  exact one_ne_zero h1

/-! ### Residual and potential -/

/-- **The squared gradient norm is not the potential**: for the double well `(z² - 1)² / 4` it vanishes at `0` as at the two minima, but `0` is a local maximum. -/
theorem merit_not_energy : (∀ z : ℝ, HasDerivAt (fun z : ℝ => (z ^ 2 - 1) ^ 2 / 4) (z * (z ^ 2 - 1)) z) ∧ (∀ z : ℝ, (z * (z ^ 2 - 1)) ^ 2 / 2 = 0 ↔ z = 0 ∨ z = 1 ∨ z = -1) ∧
    ∀ z : ℝ, z ≠ 0 → |z| ≤ 1 → (z ^ 2 - 1) ^ 2 / 4 < ((0 : ℝ) ^ 2 - 1) ^ 2 / 4 := by
  refine ⟨fun z => ?_, fun z => ?_, fun z h0 h1 => ?_⟩
  · refine ((((hasDerivAt_pow 2 z).sub_const 1).pow 2).div_const 4).congr_deriv ?_
    simp; ring
  · rw [div_eq_zero_iff, or_iff_left two_ne_zero, pow_eq_zero_iff two_ne_zero, mul_eq_zero, sub_eq_zero, sq_eq_one_iff]
  · have h2 : 0 < z ^ 2 := by positivity
    have h3 : z ^ 2 ≤ 1 := (sq_le_one_iff_abs_le_one z).2 h1
    nlinarith

end Lenticulum.FreeEnergyFacts
