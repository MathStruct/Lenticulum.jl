import Mathlib.Analysis.Calculus.ContDiff.FTaylorSeries
import Mathlib.Analysis.Calculus.ContDiff.Basic
import Mathlib.Analysis.Calculus.ParametricIntegral
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Tactic

/-!
# Integrals of exponentials of linear forms

`u ↦ ∫ exp (L x u) • φ x ∂μ` for linear forms `L x` of bounded real part is smooth as soon as all moments `∫ ‖L x‖ ^ k ‖φ x‖` are finite, and its `k`-th derivative
at `u` is at most `exp (B ‖u‖)` times the `k`-th moment. Fourier integrals are the case in which `L x` is purely imaginary (`B = 0`).
-/

open MeasureTheory Filter Topology

namespace Lenticulum

variable {X E : Type} [MeasurableSpace X] {μ : Measure X} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]

/-- **Smoothness and bounds.** `w` bounds the norms of the linear forms, `B` their real parts. -/
theorem contDiff_exp_integral {L : X → E →L[ℝ] ℂ} (hL : StronglyMeasurable L) {w : X → ℝ} (hw : Measurable w) (hLw : ∀ x, ‖L x‖ ≤ w x) {B : ℝ}
    (hB : ∀ x u, (L x u).re ≤ B * ‖u‖) (k : ℕ) : ∀ {F : Type} [NormedAddCommGroup F] [NormedSpace ℂ F] [CompleteSpace F] {φ : X → F},
    AEStronglyMeasurable φ μ → (∀ n : ℕ, Integrable (fun x => w x ^ n * ‖φ x‖) μ) →
      ContDiff ℝ k (fun u => ∫ x, Complex.exp (L x u) • φ x ∂μ) ∧
      ∀ u, ‖iteratedFDeriv ℝ k (fun u => ∫ x, Complex.exp (L x u) • φ x ∂μ) u‖ ≤ Real.exp (B * ‖u‖) * ∫ x, w x ^ k * ‖φ x‖ ∂μ := by
  have hw0 : ∀ x, 0 ≤ w x := fun x => (norm_nonneg _).trans (hLw x)
  have hexp : ∀ x u, ‖Complex.exp (L x u)‖ ≤ Real.exp (B * ‖u‖) := fun x u => by
    rw [Complex.norm_exp]; exact Real.exp_le_exp.mpr (hB x u)
  have hmexp : ∀ u, StronglyMeasurable fun x => Complex.exp (L x u) := fun u =>
    (Complex.continuous_exp.comp (ContinuousLinearMap.apply ℝ ℂ u).continuous).comp_stronglyMeasurable hL
  induction k with
  | zero =>
    intro F _ _ _ φ hφ hint
    have h0 : Integrable φ μ := (hint 0).mono' hφ (ae_of_all _ fun x => by simp)
    have hb : ∀ (r : ℝ) (u : E), ‖u‖ ≤ r → ∀ x, ‖Complex.exp (L x u) • φ x‖ ≤ Real.exp (|B| * r) * ‖φ x‖ := fun r u hu x => by
      rw [norm_smul]
      refine mul_le_mul_of_nonneg_right ((hexp x u).trans (Real.exp_le_exp.mpr ?_)) (norm_nonneg _)
      exact (mul_le_mul_of_nonneg_right (le_abs_self B) (norm_nonneg u)).trans (mul_le_mul_of_nonneg_left hu (abs_nonneg B))
    constructor
    · rw [Nat.cast_zero, contDiff_zero]
      refine continuous_iff_continuousAt.mpr fun u => ?_
      refine continuousAt_of_dominated (bound := fun x => Real.exp (|B| * (‖u‖ + 1)) * ‖φ x‖)
        (Eventually.of_forall fun u' => (hmexp u').aestronglyMeasurable.smul hφ) ?_ (h0.norm.const_mul _)
        (ae_of_all _ fun x => ((Complex.continuous_exp.comp (L x).continuous).smul continuous_const).continuousAt)
      filter_upwards [Metric.ball_mem_nhds u one_pos] with u' hu'
      refine ae_of_all _ fun x => hb _ _ ?_ x
      have h1 := norm_sub_norm_le u' u
      rw [Metric.mem_ball, dist_eq_norm] at hu'
      linarith
    · intro u
      rw [norm_iteratedFDeriv_zero, ← integral_const_mul]
      refine norm_integral_le_of_norm_le (by simpa using h0.norm.const_mul (Real.exp (B * ‖u‖))) (ae_of_all _ fun x => ?_)
      rw [norm_smul, pow_zero, one_mul]
      exact mul_le_mul_of_nonneg_right (hexp x u) (norm_nonneg _)
  | succ k ih =>
    intro F _ _ _ φ hφ hint
    let φ' : X → E →L[ℝ] F := fun x => ((ContinuousLinearMap.lsmul ℝ ℂ : ℂ →L[ℝ] F →L[ℝ] F).flip (φ x)).comp (L x)
    have hφa : ∀ x y, φ' x y = L x y • φ x := fun x y => rfl
    have hn : ∀ x, ‖φ' x‖ ≤ w x * ‖φ x‖ := fun x => by
      refine ContinuousLinearMap.opNorm_le_bound _ (mul_nonneg (hw0 x) (norm_nonneg _)) fun y => ?_
      rw [hφa, norm_smul]
      calc ‖L x y‖ * ‖φ x‖ ≤ (w x * ‖y‖) * ‖φ x‖ := by
            gcongr; exact ((L x).le_opNorm y).trans (mul_le_mul_of_nonneg_right (hLw x) (norm_nonneg y))
        _ = _ := by ring
    have hcont : Continuous fun p : F × (E →L[ℝ] ℂ) => ((ContinuousLinearMap.lsmul ℝ ℂ : ℂ →L[ℝ] F →L[ℝ] F).flip p.1).comp p.2 :=
      ((ContinuousLinearMap.continuous _).comp continuous_fst).clm_comp continuous_snd
    have hφ' : AEStronglyMeasurable φ' μ := hcont.comp_aestronglyMeasurable (hφ.prodMk hL.aestronglyMeasurable)
    have hle : ∀ (n : ℕ) x, w x ^ n * ‖φ' x‖ ≤ w x ^ (n + 1) * ‖φ x‖ := fun n x => by
      rw [pow_succ, mul_assoc]; exact mul_le_mul_of_nonneg_left (hn x) (pow_nonneg (hw0 x) n)
    have hint' : ∀ n : ℕ, Integrable (fun x => w x ^ n * ‖φ' x‖) μ := fun n =>
      (hint (n + 1)).mono' ((hw.pow_const n).aestronglyMeasurable.mul hφ'.norm) (ae_of_all _ fun x => by
        rw [Real.norm_of_nonneg (mul_nonneg (pow_nonneg (hw0 x) n) (norm_nonneg _))]; exact hle n x)
    have h0 : Integrable φ μ := (hint 0).mono' hφ (ae_of_all _ fun x => by simp)
    have hd : ∀ u, HasFDerivAt (fun u => ∫ x, Complex.exp (L x u) • φ x ∂μ) (∫ x, Complex.exp (L x u) • φ' x ∂μ) u := fun u => by
      refine hasFDerivAt_integral_of_dominated_of_fderiv_le (𝕜 := ℝ) (F' := fun u x => Complex.exp (L x u) • φ' x)
        (bound := fun x => Real.exp (|B| * (‖u‖ + 1)) * (w x * ‖φ x‖)) (Metric.ball_mem_nhds u one_pos)
        (Eventually.of_forall fun u' => (hmexp u').aestronglyMeasurable.smul hφ) ?_ ((hmexp u).aestronglyMeasurable.smul hφ') ?_ ?_ ?_
      · refine (h0.norm.const_mul (Real.exp (B * ‖u‖))).mono' ((hmexp u).aestronglyMeasurable.smul hφ) (ae_of_all _ fun x => ?_)
        rw [norm_smul]; exact mul_le_mul_of_nonneg_right (hexp x u) (norm_nonneg _)
      · refine ae_of_all _ fun x u' hu' => ?_
        rw [norm_smul]
        refine mul_le_mul ((hexp x u').trans (Real.exp_le_exp.mpr ?_)) (hn x) (norm_nonneg _) (Real.exp_pos _).le
        have h1 := norm_sub_norm_le u' u
        rw [Metric.mem_ball, dist_eq_norm] at hu'
        exact (mul_le_mul_of_nonneg_right (le_abs_self B) (norm_nonneg u')).trans (mul_le_mul_of_nonneg_left (by linarith) (abs_nonneg B))
      · simpa using (hint 1).const_mul (Real.exp (|B| * (‖u‖ + 1)))
      · refine ae_of_all _ fun x u' _ => ?_
        have h1 : HasFDerivAt (fun u => Complex.exp (L x u)) (Complex.exp (L x u') • L x) u' := (L x).hasFDerivAt.cexp
        refine (h1.smul_const (φ x)).congr_fderiv ?_
        ext y
        change (Complex.exp (L x u') • L x y) • φ x = Complex.exp (L x u') • (φ' x y)
        rw [hφa, smul_eq_mul, mul_smul]
    obtain ⟨c1, c2⟩ := ih hφ' hint'
    have hfd : fderiv ℝ (fun u => ∫ x, Complex.exp (L x u) • φ x ∂μ) = fun u => ∫ x, Complex.exp (L x u) • φ' x ∂μ := funext fun u => (hd u).fderiv
    constructor
    · push_cast
      refine contDiff_succ_iff_fderiv.mpr ⟨fun u => (hd u).differentiableAt, by simp, ?_⟩
      rw [hfd]; exact c1
    · intro u
      rw [← norm_iteratedFDeriv_fderiv, hfd]
      refine (c2 u).trans (mul_le_mul_of_nonneg_left (integral_mono (hint' k) (hint (k + 1)) fun x => hle k x) (Real.exp_pos _).le)

/-- The integrand is integrable. -/
theorem integrable_exp_smul {L : X → E →L[ℝ] ℂ} (hL : StronglyMeasurable L) {B : ℝ} (hB : ∀ x u, (L x u).re ≤ B * ‖u‖) {φ : X → ℂ} (hφ : Integrable φ μ)
    (u : E) : Integrable (fun x => Complex.exp (L x u) • φ x) μ := by
  have hme : StronglyMeasurable fun x => Complex.exp (L x u) :=
    (Complex.continuous_exp.comp (ContinuousLinearMap.apply ℝ ℂ u).continuous).comp_stronglyMeasurable hL
  refine (hφ.norm.const_mul (Real.exp (B * ‖u‖))).mono' (hme.aestronglyMeasurable.smul hφ.aestronglyMeasurable) (ae_of_all _ fun x => ?_)
  rw [norm_smul, Complex.norm_exp]
  exact mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr (hB x u)) (norm_nonneg _)

end Lenticulum
