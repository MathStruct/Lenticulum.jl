import Lenticulum.SoftSwitch
import Lenticulum.SquareRootFactors

/-!
# Overlays, switches and their tropical limit

`vault/Research Questions/RQ-008 Overlays, Mixtures and Tropical Limits.md`, "What is known" 1–3 and the generative overlay. The metric of the noise is
absorbed in the inner product, so `y` and the offsets `b k` are whitened, and `s` is the noise level.

* `convexOn_overlay`, `convex_minimiser_unique`: an overlay of convex energies is convex, and has at most one minimiser if one member is strictly convex.
* `switchEnergy_eq`: a switch with its outcome summed out is a convex quadratic minus `logSumExp`. `convexOn_logSumExp`, `convexOn_tropical`: both subtracted
  functions are convex.
* `logSumExp_bounds`, `tendsto_switchEnergy`: at low noise it goes to a quadratic minus a tropical polynomial, with a bound that does not depend on `y`.
* `softPair_not_convex`: a switch with two separated branches is not an overlay of convex energies.
* `overlay_switch_law`: the law of the switches of an overlay, given the clamped channels.
-/

open Finset Filter Topology MeasureTheory
open scoped InnerProductSpace

namespace Lenticulum.Overlay

variable {κ E : Type*} [Fintype κ] [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-! ### Convex overlays -/

omit [Fintype κ] in
/-- **An overlay of convex energies is convex.** -/
theorem convexOn_overlay (t : Finset κ) {f : κ → E → ℝ} (h : ∀ k ∈ t, ConvexOn ℝ Set.univ (f k)) : ConvexOn ℝ Set.univ fun z => ∑ k ∈ t, f k z := by
  classical
  induction t using Finset.induction_on with
  | empty => simpa using convexOn_const (0 : ℝ) convex_univ
  | insert k t hk ih =>
    simp only [sum_insert hk]
    exact (h k (mem_insert_self k t)).add (ih fun j hj => h j (mem_insert_of_mem hj))

/-- It has at most one minimiser if one member is strictly convex. -/
theorem convex_minimiser_unique {f g : E → ℝ} (hf : StrictConvexOn ℝ Set.univ f) (hg : ConvexOn ℝ Set.univ g) {z z' : E}
    (h : ∀ y, f z + g z ≤ f y + g y) (h' : ∀ y, f z' + g z' ≤ f y + g y) : z = z' :=
  (hf.add_convexOn hg).eq_of_isMinOn (fun y _ => h y) (fun y _ => h' y) (Set.mem_univ z) (Set.mem_univ z')

/-! ### A switch with its outcome summed out -/

/-- `log ∑ k, w k exp (v k)`. -/
noncomputable def logSumExp (w v : κ → ℝ) : ℝ := Real.log (∑ k, w k * Real.exp (v k))

/-- The affine function of the outcome `k`. -/
noncomputable def affine (b : κ → E) (k : κ) (y : E) : ℝ := ⟪b k, y⟫_ℝ - ‖b k‖ ^ 2 / 2

/-- The energy of the switch without the normaliser of the noise. -/
noncomputable def switchEnergy (w : κ → ℝ) (b : κ → E) (s : ℝ) (y : E) : ℝ := -Real.log (∑ k, w k * Real.exp (-(‖y - b k‖ ^ 2 / (2 * s))))

theorem sum_exp_pos [Nonempty κ] {w : κ → ℝ} (hw : ∀ k, 0 < w k) (v : κ → ℝ) : 0 < ∑ k, w k * Real.exp (v k) :=
  sum_pos (fun k _ => mul_pos (hw k) (Real.exp_pos _)) univ_nonempty

/-- **A convex quadratic minus a log-sum-exp of affine functions.** -/
theorem switchEnergy_eq [Nonempty κ] {w : κ → ℝ} (hw : ∀ k, 0 < w k) (b : κ → E) {s : ℝ} (hs : s ≠ 0) (y : E) :
    switchEnergy w b s y = ‖y‖ ^ 2 / (2 * s) - logSumExp w fun k => affine b k y / s := by
  have h1 : ∀ k, w k * Real.exp (-(‖y - b k‖ ^ 2 / (2 * s))) = Real.exp (-(‖y‖ ^ 2 / (2 * s))) * (w k * Real.exp (affine b k y / s)) := fun k => by
    rw [mul_left_comm, ← Real.exp_add]
    congr 2
    rw [affine, norm_sub_sq_real, real_inner_comm]
    field_simp
    ring
  rw [switchEnergy, logSumExp]
  simp only [h1]
  rw [← mul_sum, Real.log_mul (Real.exp_pos _).ne' (sum_exp_pos hw _).ne', Real.log_exp]
  ring

/-- `logSumExp` is convex in its arguments. -/
theorem logSumExp_convex [Nonempty κ] {w : κ → ℝ} (hw : ∀ k, 0 < w k) (u v : κ → ℝ) {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (hpq : p + q = 1) :
    logSumExp w (fun k => p * u k + q * v k) ≤ p * logSumExp w u + q * logSumExp w v := by
  set U := logSumExp w u
  set V := logSumExp w v
  have hU : ∑ k, w k * Real.exp (u k) = Real.exp U := (Real.exp_log (sum_exp_pos hw u)).symm
  have hV : ∑ k, w k * Real.exp (v k) = Real.exp V := (Real.exp_log (sum_exp_pos hw v)).symm
  have h1 : ∀ k, Real.exp (p * u k + q * v k) ≤ Real.exp (p * U + q * V) * (p * (Real.exp (-U) * Real.exp (u k)) + q * (Real.exp (-V) * Real.exp (v k))) := fun k => by
    have h2 := convexOn_exp.2 (Set.mem_univ (u k - U)) (Set.mem_univ (v k - V)) hp hq hpq
    simp only [smul_eq_mul] at h2
    have h3 : Real.exp (p * u k + q * v k) = Real.exp (p * U + q * V) * Real.exp (p * (u k - U) + q * (v k - V)) := by
      rw [← Real.exp_add]; congr 1; ring
    rw [h3, show Real.exp (-U) * Real.exp (u k) = Real.exp (u k - U) by rw [← Real.exp_add, neg_add_eq_sub],
      show Real.exp (-V) * Real.exp (v k) = Real.exp (v k - V) by rw [← Real.exp_add, neg_add_eq_sub]]
    exact mul_le_mul_of_nonneg_left h2 (Real.exp_pos _).le
  have h4 : ∑ k, w k * Real.exp (p * u k + q * v k) ≤ Real.exp (p * U + q * V) := by
    calc _ ≤ ∑ k, w k * (Real.exp (p * U + q * V) * (p * (Real.exp (-U) * Real.exp (u k)) + q * (Real.exp (-V) * Real.exp (v k)))) :=
          sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (h1 k) (hw k).le
      _ = Real.exp (p * U + q * V) * (p * (Real.exp (-U) * ∑ k, w k * Real.exp (u k)) + q * (Real.exp (-V) * ∑ k, w k * Real.exp (v k))) := by
          simp only [mul_sum, ← sum_add_distrib]
          exact sum_congr rfl fun k _ => by ring
      _ = Real.exp (p * U + q * V) := by
          rw [hU, hV, ← Real.exp_add, ← Real.exp_add, neg_add_cancel, neg_add_cancel, Real.exp_zero, mul_one, mul_one, hpq, mul_one]
  exact (Real.log_le_log (sum_exp_pos hw _) h4).trans_eq (Real.log_exp _)

omit [Fintype κ] in
theorem affine_combo (b : κ → E) (k : κ) (x y : E) {p q : ℝ} (hpq : p + q = 1) : affine b k (p • x + q • y) = p * affine b k x + q * affine b k y := by
  rw [affine, affine, affine, inner_add_right, inner_smul_right, inner_smul_right]
  linear_combination (‖b k‖ ^ 2 / 2) * hpq

theorem convexOn_logSumExp [Nonempty κ] {w : κ → ℝ} (hw : ∀ k, 0 < w k) (b : κ → E) (s : ℝ) :
    ConvexOn ℝ Set.univ fun y => logSumExp w fun k => affine b k y / s := by
  refine ⟨convex_univ, fun x _ y _ p q hp hq hpq => ?_⟩
  have h : (fun k => affine b k (p • x + q • y) / s) = fun k => p * (affine b k x / s) + q * (affine b k y / s) := funext fun k => by
    rw [affine_combo b k x y hpq]; ring
  change logSumExp w (fun k => affine b k (p • x + q • y) / s) ≤ _
  rw [h]
  exact logSumExp_convex hw _ _ hp hq hpq

/-- The tropical polynomial: the largest of the affine functions. -/
noncomputable def tropical (b : κ → E) (y : E) : ℝ := ⨆ k, affine b k y

theorem affine_le_tropical (b : κ → E) (k : κ) (y : E) : affine b k y ≤ tropical b y := le_ciSup (f := fun k => affine b k y) (Set.finite_range _).bddAbove k

theorem convexOn_tropical [Nonempty κ] (b : κ → E) : ConvexOn ℝ Set.univ (tropical b) := by
  refine ⟨convex_univ, fun x _ y _ p q hp hq hpq => ciSup_le fun k => ?_⟩
  rw [affine_combo b k x y hpq]
  exact add_le_add (mul_le_mul_of_nonneg_left (affine_le_tropical b k x) hp) (mul_le_mul_of_nonneg_left (affine_le_tropical b k y) hq)

/-- **From log-sum-exp to the maximum**, with bounds that do not depend on `y`. -/
theorem logSumExp_bounds [Nonempty κ] {w : κ → ℝ} {m : ℝ} (hm : 0 < m) (hw : ∀ k, m ≤ w k) (b : κ → E) {s : ℝ} (hs : 0 < s) (y : E) :
    tropical b y + s * Real.log m ≤ s * logSumExp w (fun k => affine b k y / s) ∧
      s * logSumExp w (fun k => affine b k y / s) ≤ tropical b y + s * Real.log (∑ k, w k) := by
  have hw0 : ∀ k, 0 < w k := fun k => hm.trans_le (hw k)
  constructor
  · obtain ⟨k, hk⟩ := exists_eq_ciSup_of_finite (f := fun k => affine b k y)
    have h1 : m * Real.exp (affine b k y / s) ≤ ∑ k, w k * Real.exp (affine b k y / s) :=
      (mul_le_mul_of_nonneg_right (hw k) (Real.exp_pos _).le).trans
        (single_le_sum (f := fun k => w k * Real.exp (affine b k y / s)) (fun j _ => (mul_pos (hw0 j) (Real.exp_pos _)).le) (mem_univ k))
    have h2 := Real.log_le_log (mul_pos hm (Real.exp_pos _)) h1
    rw [Real.log_mul hm.ne' (Real.exp_pos _).ne', Real.log_exp] at h2
    have h3 := mul_le_mul_of_nonneg_left h2 hs.le
    have h4 : s * (Real.log m + affine b k y / s) = affine b k y + s * Real.log m := by field_simp; ring
    rw [h4] at h3
    rw [tropical, ← hk]
    exact h3
  · have h1 : ∑ k, w k * Real.exp (affine b k y / s) ≤ (∑ k, w k) * Real.exp (tropical b y / s) := by
      rw [sum_mul]
      refine sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) (hw0 k).le
      exact div_le_div_of_nonneg_right (affine_le_tropical b k y) hs.le
    have h2 := Real.log_le_log (sum_exp_pos hw0 _) h1
    rw [Real.log_mul (sum_pos (fun k _ => hw0 k) univ_nonempty).ne' (Real.exp_pos _).ne', Real.log_exp] at h2
    have h3 := mul_le_mul_of_nonneg_left h2 hs.le
    have h4 : s * (Real.log (∑ k, w k) + tropical b y / s) = tropical b y + s * Real.log (∑ k, w k) := by field_simp; ring
    rw [h4] at h3
    exact h3

/-- **The low-noise limit is tropical.** `n / 2 * log (2 π s) + c` is the normaliser of the noise `s Q₀` in `n` dimensions. The weights drop out. -/
theorem tendsto_switchEnergy [Nonempty κ] {w : κ → ℝ} (hw : ∀ k, 0 < w k) (b : κ → E) (n c : ℝ) (y : E) :
    Tendsto (fun s : ℝ => s * (switchEnergy w b s y + (n / 2 * Real.log (2 * Real.pi * s) + c))) (𝓝[>] 0) (𝓝 (‖y‖ ^ 2 / 2 - tropical b y)) := by
  obtain ⟨j, hj⟩ := exists_eq_ciInf_of_finite (f := w)
  have hm : ∀ k, w j ≤ w k := fun k => hj ▸ ciInf_le (Set.finite_range w).bddBelow k
  have hid : Tendsto (fun s : ℝ => s) (𝓝[>] 0) (𝓝 0) := tendsto_nhdsWithin_of_tendsto_nhds tendsto_id
  have hlin : ∀ a : ℝ, Tendsto (fun s : ℝ => tropical b y + s * a) (𝓝[>] 0) (𝓝 (tropical b y)) := fun a => by
    simpa using (hid.mul_const a).const_add (tropical b y)
  have h1 : Tendsto (fun s : ℝ => s * logSumExp w fun k => affine b k y / s) (𝓝[>] 0) (𝓝 (tropical b y)) :=
    tendsto_of_tendsto_of_tendsto_of_le_of_le' (hlin (Real.log (w j))) (hlin (Real.log (∑ k, w k)))
      (eventually_mem_nhdsWithin.mono fun s hs => (logSumExp_bounds (hw j) hm b hs y).1)
      (eventually_mem_nhdsWithin.mono fun s hs => (logSumExp_bounds (hw j) hm b hs y).2)
  have h2 : Tendsto (fun s : ℝ => s * Real.log s) (𝓝[>] 0) (𝓝 0) := by
    have h := Real.continuous_mul_log.tendsto 0
    rw [zero_mul] at h
    exact tendsto_nhdsWithin_of_tendsto_nhds h
  have h3 : Tendsto (fun s : ℝ => ‖y‖ ^ 2 / 2 - s * logSumExp w (fun k => affine b k y / s) + (n / 2 * (s * Real.log s) + s * (n / 2 * Real.log (2 * Real.pi) + c)))
      (𝓝[>] 0) (𝓝 (‖y‖ ^ 2 / 2 - tropical b y + (n / 2 * 0 + 0 * (n / 2 * Real.log (2 * Real.pi) + c)))) :=
    (h1.const_sub _).add ((h2.const_mul _).add (hid.mul_const _))
  simp only [mul_zero, zero_mul, add_zero] at h3
  refine h3.congr' (eventually_mem_nhdsWithin.mono fun s (hs : 0 < s) => ?_)
  simp only [switchEnergy_eq hw b hs.ne']
  rw [Real.log_mul (by positivity) hs.ne']
  field_simp
  ring

/-- **What a convex overlay cannot represent**: two branches at `±a` with the curvature `l`, at a temperature below `l a²`. -/
theorem softPair_not_convex {T l a : ℝ} (hT : 0 < T) (h : T < l * a ^ 2) : ¬ConvexOn ℝ Set.univ (SoftSwitch.softPair T l a) := by
  intro hc
  have hd : Differentiable ℝ (SoftSwitch.softPair T l a) := fun x => (SoftSwitch.hasDerivAt_softPair hT.ne' l a x).differentiableAt
  have h1 : MonotoneOn (deriv (SoftSwitch.softPair T l a)) Set.univ := hc.monotoneOn_deriv fun x _ => hd x
  have h2 : 0 ≤ deriv (deriv (SoftSwitch.softPair T l a)) 0 := (monotoneOn_univ.1 h1).deriv_nonneg
  rw [SoftSwitch.deriv_deriv_softPair_zero hT.ne'] at h2
  have hl : 0 < l := by
    by_contra hl
    nlinarith [sq_nonneg a, mul_nonneg (neg_nonneg.2 (not_lt.1 hl)) (sq_nonneg a)]
  have h3 : l ^ 2 * a ^ 2 / T ≤ l := by linarith
  rw [div_le_iff₀ hT] at h3
  nlinarith [mul_lt_mul_of_pos_left h hl]

/-! ### The generative overlay -/

/-- **The law of the switches given the clamped channels.** `B = U T` are the columns of the free channels, `d k` what the clamped channels and the outcome `k`
leave of the offsets, and `w k` the product of the prior weights. -/
theorem overlay_switch_law {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F] [FiniteDimensional ℝ F] [FiniteDimensional ℝ E] [MeasurableSpace E]
    [BorelSpace E] {B : E →L[ℝ] F} {U : E →ₗᵢ[ℝ] F} {T : E ≃L[ℝ] E} (h : ∀ x, B x = U (T x)) {w : κ → ℝ} (hw : ∀ k, 0 < w k) (d : κ → F) (k : κ) :
    (∫ x, w k * Real.exp (-(‖B x - d k‖ ^ 2 / 2))) / ∑ j, ∫ x, w j * Real.exp (-(‖B x - d j‖ ^ 2 / 2)) =
      w k * Real.exp (-(‖SquareRoot.residual U (d k)‖ ^ 2 / 2)) / ∑ j, w j * Real.exp (-(‖SquareRoot.residual U (d j)‖ ^ 2 / 2)) := by
  have h1 := SquareRoot.integral_branch_div h (fun k => -Real.log (w k)) d k
  have h2 : ∀ k x, Real.exp (-SquareRoot.branchEnergy B (-Real.log (w k)) (d k) x) = w k * Real.exp (-(‖B x - d k‖ ^ 2 / 2)) := fun k x => by
    rw [SquareRoot.branchEnergy, neg_add, neg_neg, Real.exp_add, Real.exp_log (hw k)]
  have h3 : ∀ k, Real.exp (- -Real.log (w k) - ‖SquareRoot.residual U (d k)‖ ^ 2 / 2) = w k * Real.exp (-(‖SquareRoot.residual U (d k)‖ ^ 2 / 2)) := fun k => by
    rw [neg_neg, sub_eq_add_neg, Real.exp_add, Real.exp_log (hw k)]
  simpa only [h2, h3] using h1

end Lenticulum.Overlay
