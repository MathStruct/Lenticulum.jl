import Lenticulum.SwitchInertia
import Mathlib.Analysis.Calculus.DerivativeTest
import Mathlib.Analysis.Calculus.Gradient.Basic
import Mathlib.Analysis.Calculus.LHopital
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Series

/-!
# The curvature of a soft switch

`vault/Design/Curvature of Soft Switches.md` §1–§3. Finitely many branch energies `f i` on the same coordinates, joined at the
temperature `T > 0` to `softMin T f = -T log ∑ exp (-f i / T)`.

* `hasGradientAt_softMin`: the gradient is the mean of the branch gradients under the branch probabilities `prob`.
* `hasFDerivAt_meanGradient`: the Hessian is `A - U Uᵀ`, with `A` the mean of the branch Hessians and `U = spread` built from
  the deviations of the branch gradients from their mean. The matrices are those of `SwitchInertia.lean`.
* `negCount_hessian_le`: with branches of nonnegative curvature on average it has at most `K - 1` negative directions.
* `softPair`: two equal parabolas at `±a` with curvature `l`. The curvature at the middle is `l - l² a² / T`
  (`deriv_deriv_softPair_zero`); the middle is a global minimum if `0 ≤ l` and `l a² ≤ T`, and a local maximum if `T < l a²`.
* `tendsto_softPair_quartic`: the next term there is `l⁴ a⁴ / (12 T³) x⁴`.
-/

open Module ContinuousLinearMap Lenticulum.SwitchInertia
open Filter Topology
open scoped InnerProductSpace

namespace Lenticulum.SoftSwitch

variable {ι : Type*} [Fintype ι] {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The sum of the weights `exp (-e i / T)`. -/
noncomputable def partition (T : ℝ) (e : ι → ℝ) : ℝ := ∑ i, Real.exp (-e i / T)

/-- The energy of the switch with its outcome summed out. -/
noncomputable def softMin (T : ℝ) (e : ι → ℝ) : ℝ := -T * Real.log (partition T e)

/-- The probability of the branch `i`. -/
noncomputable def prob (T : ℝ) (e : ι → ℝ) (i : ι) : ℝ := Real.exp (-e i / T) / partition T e

/-- The mean of vectors `g` under weights `p`. -/
noncomputable def mean (p : ι → ℝ) (g : ι → E) : E := ∑ i, p i • g i

/-- The matrix `U` with the columns `√(p i / T) (g i - mean)`. -/
noncomputable def spread (T : ℝ) (p : ι → ℝ) (g : ι → E) : EuclideanSpace ℝ ι →L[ℝ] E :=
  ∑ i, (EuclideanSpace.proj i : EuclideanSpace ℝ ι →L[ℝ] ℝ).smulRight (√(p i / T) • (g i - mean p g))

theorem spread_apply (T : ℝ) (p : ι → ℝ) (g : ι → E) (c : EuclideanSpace ℝ ι) :
    spread T p g c = ∑ i, c i • √(p i / T) • (g i - mean p g) := by
  simp [spread, _root_.sum_apply]

theorem partition_pos [Nonempty ι] (T : ℝ) (e : ι → ℝ) : 0 < partition T e :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty

theorem prob_pos [Nonempty ι] (T : ℝ) (e : ι → ℝ) (i : ι) : 0 < prob T e i :=
  div_pos (Real.exp_pos _) (partition_pos T e)

theorem sum_prob [Nonempty ι] (T : ℝ) (e : ι → ℝ) : ∑ i, prob T e i = 1 := by
  simp only [prob, ← Finset.sum_div]
  exact div_self (partition_pos T e).ne'

/-- The deviations from the mean have mean 0. -/
theorem sum_smul_sub_mean {p : ι → ℝ} (hp : ∑ i, p i = 1) (g : ι → E) : ∑ i, p i • (g i - mean p g) = 0 := by
  simp only [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, hp, one_smul]
  exact sub_self _

/-- The columns of `spread` have the linear relation `√p`. -/
theorem spread_sqrt {T : ℝ} {p : ι → ℝ} (hp0 : ∀ i, 0 ≤ p i) (hp : ∑ i, p i = 1) (g : ι → E) :
    spread T p g (WithLp.toLp 2 fun i => √(p i)) = 0 := by
  rw [spread_apply]
  have h : ∀ i, √(p i) • √(p i / T) • (g i - mean p g) = (√T)⁻¹ • p i • (g i - mean p g) := fun i => by
    rw [smul_smul, smul_smul, Real.sqrt_div (hp0 i), ← mul_div_assoc, Real.mul_self_sqrt (hp0 i), div_eq_inv_mul]
  simp only [h, ← Finset.smul_sum, sum_smul_sub_mean hp, smul_zero]

/-! ### Derivatives -/

section Deriv

variable [FiniteDimensional ℝ E] {T : ℝ} {f : ι → E → ℝ} {x : E}

theorem hasFDerivAt_partition {g : ι → E} (hf : ∀ i, HasGradientAt (f i) (g i) x) :
    HasFDerivAt (fun y => partition T (f · y)) (∑ i, (Real.exp (-f i x / T) * -T⁻¹) • innerSL ℝ (g i)) x := by
  refine HasFDerivAt.fun_sum fun i _ => ?_
  have h1 : HasFDerivAt (f i) (innerSL ℝ (g i)) x := hf i
  have h2 : HasFDerivAt (fun y => -f i y / T) (-T⁻¹ • innerSL ℝ (g i)) x := by
    refine (h1.const_mul (-T⁻¹)).congr_of_eventuallyEq (.of_forall fun y => ?_)
    simp only [neg_mul, div_eq_inv_mul, mul_neg]
  have h3 := h2.exp
  rwa [smul_smul] at h3

/-- **The gradient of a soft switch** is the mean of the branch gradients. -/
theorem hasGradientAt_softMin [Nonempty ι] (hT : T ≠ 0) {g : ι → E} (hf : ∀ i, HasGradientAt (f i) (g i) x) :
    HasGradientAt (fun y => softMin T (f · y)) (mean (prob T (f · x)) g) x := by
  have hZ := (partition_pos T (f · x)).ne'
  have h := ((hasFDerivAt_partition (T := T) hf).log hZ).const_mul (-T)
  refine HasFDerivAt.congr_fderiv h ?_
  ext v
  simp only [mean, prob, _root_.sum_apply, smul_apply, innerSL_apply_apply, smul_eq_mul, Finset.mul_sum,
    InnerProductSpace.toDual_apply_apply, sum_inner, real_inner_smul_left]
  refine Finset.sum_congr rfl fun i _ => ?_
  field_simp

/-- The derivative of a branch probability. -/
theorem hasFDerivAt_prob [Nonempty ι] {g : ι → E} (hf : ∀ i, HasGradientAt (f i) (g i) x) (i : ι) :
    HasFDerivAt (fun y => prob T (f · y) i)
      ((-(prob T (f · x) i / T)) • innerSL ℝ (g i - mean (prob T (f · x)) g)) x := by
  have hZ := (partition_pos T (f · x)).ne'
  have h1 : HasFDerivAt (f i) (innerSL ℝ (g i)) x := hf i
  have h2 : HasFDerivAt (fun y => -f i y / T) (-T⁻¹ • innerSL ℝ (g i)) x := by
    refine (h1.const_mul (-T⁻¹)).congr_of_eventuallyEq (.of_forall fun y => ?_)
    simp only [neg_mul, div_eq_inv_mul, mul_neg]
  have h := h2.exp.mul ((hasDerivAt_inv hZ).comp_hasFDerivAt x (hasFDerivAt_partition (T := T) hf))
  have e : (fun y => prob T (f · y) i) = fun y => Real.exp (-f i y / T) * (partition T (f · y))⁻¹ := by
    ext y; rw [prob, div_eq_mul_inv]
  rw [e]
  refine h.congr_fderiv ?_
  ext v
  have hm : ⟪mean (prob T (f · x)) g, v⟫_ℝ = (partition T (f · x))⁻¹ * ∑ j, Real.exp (-f j x / T) * ⟪g j, v⟫_ℝ := by
    simp only [mean, prob, sum_inner, real_inner_smul_left, Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  have hs : ∑ j, Real.exp (-f j x / T) * -T⁻¹ * ⟪g j, v⟫_ℝ = -T⁻¹ * ∑ j, Real.exp (-f j x / T) * ⟪g j, v⟫_ℝ := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring
  simp only [add_apply, smul_apply, _root_.sum_apply, innerSL_apply_apply, smul_eq_mul, inner_sub_left, hm, hs, prob,
    Function.comp_apply]
  field_simp
  ring

theorem adjoint_spread_apply (T : ℝ) (p : ι → ℝ) (g : ι → E) (v : E) (i : ι) :
    adjoint (spread T p g) v i = √(p i / T) * ⟪g i - mean p g, v⟫_ℝ := by
  classical
  have h := adjoint_inner_right (spread T p g) (EuclideanSpace.single i (1 : ℝ)) v
  rw [EuclideanSpace.inner_single_left, spread_apply] at h
  simp only [map_one, one_mul] at h
  rw [h, Finset.sum_eq_single i (fun j _ hj => by simp [hj]) (by simp)]
  simp [real_inner_smul_left]

/-- **The Hessian of a soft switch** is `A - U Uᵀ`: the mean of the branch Hessians, minus the spread of the branch gradients. -/
theorem hasFDerivAt_meanGradient [Nonempty ι] (hT : 0 < T) {g : ι → E → E} {H : ι → E →L[ℝ] E}
    (hf : ∀ i, HasGradientAt (f i) (g i x) x) (hg : ∀ i, HasFDerivAt (g i) (H i) x) :
    HasFDerivAt (fun y => mean (prob T (f · y)) (g · y))
      (downdate (∑ i, prob T (f · x) i • H i) (spread T (prob T (f · x)) (g · x))) x := by
  set p := prob T (f · x) with hp
  set U := spread T p (g · x) with hU
  have h : HasFDerivAt (fun y => mean (prob T (f · y)) (g · y)) (∑ i, (p i • H i +
      ((-(p i / T)) • innerSL ℝ (g i x - mean p (g · x))).smulRight (g i x))) x :=
    HasFDerivAt.fun_sum fun i _ => (hasFDerivAt_prob hf i).smul (hg i)
  refine h.congr_fderiv ?_
  ext v
  have h0 : ∀ i, 0 ≤ p i / T := fun i => (div_pos (prob_pos T _ i) hT).le
  have h1 : U (adjoint U v) = ∑ i, (p i / T * ⟪g i x - mean p (g · x), v⟫_ℝ) • (g i x - mean p (g · x)) := by
    rw [hU, spread_apply]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [adjoint_spread_apply, smul_smul, mul_right_comm, Real.mul_self_sqrt (h0 i)]
  have h2 : ∑ i, p i / T * ⟪g i x - mean p (g · x), v⟫_ℝ = 0 := by
    have h3 := congrArg (fun w => T⁻¹ * ⟪w, v⟫_ℝ) (sum_smul_sub_mean (sum_prob T (f · x)) (g · x))
    simp only [sum_inner, real_inner_smul_left, inner_zero_left, mul_zero, Finset.mul_sum] at h3
    rw [← h3]
    exact Finset.sum_congr rfl fun i _ => by rw [hp]; ring
  rw [downdate_apply, h1]
  simp only [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, h2, zero_smul, sub_zero]
  simp only [_root_.sum_apply, add_apply, smul_apply, smulRight_apply, innerSL_apply_apply, Finset.sum_add_distrib,
    neg_smul, smul_eq_mul, sub_eq_add_neg, neg_apply, Finset.sum_neg_distrib]

/-- **At most `K - 1` negative directions** at a point where the mean of the branch Hessians is nonnegative, for example if
every branch is convex. -/
theorem negCount_hessian_le [Nonempty ι] {g : ι → E} {H : ι → E →L[ℝ] E}
    (hH : ∀ v, 0 ≤ ⟪(∑ i, prob T (f · x) i • H i) v, v⟫_ℝ) :
    negCount (downdate (∑ i, prob T (f · x) i • H i) (spread T (prob T (f · x)) g)) ≤
      min (finrank ℝ E) (Fintype.card ι - 1) := by
  have h := negCount_downdate_le hH (U := spread T (prob T (f · x)) g) (q := WithLp.toLp 2 fun i => √(prob T (f · x) i))
    (fun h0 => ?_) (spread_sqrt (fun i => (prob_pos T _ i).le) (sum_prob T _) g)
  · simpa using h
  · obtain ⟨i⟩ := ‹Nonempty ι›
    have := congrArg (fun q : EuclideanSpace ℝ ι => q i) h0
    exact (Real.sqrt_pos.mpr (prob_pos T (f · x) i)).ne' this

end Deriv

/-! ### Two equal parabolas -/

/-- The branches `l (x ∓ a)² / 2`. -/
noncomputable def pairEnergy (l a x : ℝ) (b : Bool) : ℝ := l * (x - if b then a else -a) ^ 2 / 2

/-- The soft switch between them. -/
noncomputable def softPair (T l a x : ℝ) : ℝ := softMin T (pairEnergy l a x)

theorem softPair_eq {T : ℝ} (hT : T ≠ 0) (l a x : ℝ) :
    softPair T l a x = l * (x ^ 2 + a ^ 2) / 2 - T * Real.log (2 * Real.cosh (l * a * x / T)) := by
  have h : partition T (pairEnergy l a x) =
      Real.exp (-(l * (x ^ 2 + a ^ 2) / 2) / T) * (2 * Real.cosh (l * a * x / T)) := by
    rw [partition, Fintype.sum_bool, Real.cosh_eq, mul_div_cancel₀ _ two_ne_zero, mul_add, ← Real.exp_add, ← Real.exp_add]
    simp only [pairEnergy]
    congr 2 <;> simp <;> field_simp <;> ring
  rw [softPair, softMin, h, Real.log_mul (Real.exp_pos _).ne' (by positivity), Real.log_exp]
  field_simp
  ring

theorem hasDerivAt_softPair {T : ℝ} (hT : T ≠ 0) (l a x : ℝ) :
    HasDerivAt (softPair T l a) (l * x - l * a * Real.tanh (l * a * x / T)) x := by
  rw [show softPair T l a = _ from funext (softPair_eq hT l a)]
  have h1 : HasDerivAt (fun x => l * a * x / T) (l * a / T) x := by
    simpa using ((hasDerivAt_id x).const_mul (l * a)).div_const T
  have hc : HasDerivAt (fun x => Real.cosh (l * a * x / T)) (Real.sinh (l * a * x / T) * (l * a / T)) x :=
    (Real.hasDerivAt_cosh _).comp x h1
  have h2 := ((hc.const_mul 2).log (by positivity)).const_mul T
  have h3 : HasDerivAt (fun x => l * (x ^ 2 + a ^ 2) / 2) (l * x) x :=
    ((((hasDerivAt_pow 2 x).add_const (a ^ 2)).const_mul l).div_const 2).congr_deriv (by simp; ring)
  refine (h3.sub h2).congr_deriv ?_
  rw [Real.tanh_eq_sinh_div_cosh]
  field_simp

/-- **The curvature in the middle**: positive when hot, negative when cold. -/
theorem deriv_deriv_softPair_zero {T : ℝ} (hT : T ≠ 0) (l a : ℝ) :
    deriv (deriv (softPair T l a)) 0 = l - l ^ 2 * a ^ 2 / T := by
  rw [show deriv (softPair T l a) = _ from funext fun x => (hasDerivAt_softPair hT l a x).deriv]
  have h1 : HasDerivAt (fun x => l * a * x / T) (l * a / T) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).const_mul (l * a)).div_const T
  have h2 : HasDerivAt (fun x => Real.tanh (l * a * x / T)) (l * a / T) 0 := by
    have h3 : HasDerivAt (fun x => Real.sinh (l * a * x / T) / Real.cosh (l * a * x / T)) _ 0 :=
      HasDerivAt.div ((Real.hasDerivAt_sinh _).comp (0 : ℝ) h1) ((Real.hasDerivAt_cosh _).comp (0 : ℝ) h1)
        (Real.cosh_pos _).ne'
    simp only [Real.tanh_eq_sinh_div_cosh]
    exact h3.congr_deriv (by simp)
  have h4 := ((hasDerivAt_id (0 : ℝ)).const_mul l).sub (h2.const_mul (l * a))
  refine HasDerivAt.deriv (h4.congr_deriv ?_)
  ring

/-- **Above the threshold, and at it, the middle is a global minimum**, for `0 ≤ l`. -/
theorem softPair_zero_le {T l : ℝ} (hT : 0 < T) (hl : 0 ≤ l) {a : ℝ} (h : l * a ^ 2 ≤ T) (x : ℝ) :
    softPair T l a 0 ≤ softPair T l a x := by
  rw [softPair_eq hT.ne', softPair_eq hT.ne']
  have h1 : Real.log (2 * Real.cosh (l * a * x / T)) ≤ Real.log 2 + (l * a * x / T) ^ 2 / 2 := by
    rw [Real.log_mul two_ne_zero (Real.cosh_pos _).ne']
    gcongr
    exact (Real.log_le_iff_le_exp (Real.cosh_pos _)).mpr (Real.cosh_le_exp_half_sq _)
  have h2 : T * ((l * a * x / T) ^ 2 / 2) ≤ l * x ^ 2 / 2 := by
    have e : T * ((l * a * x / T) ^ 2 / 2) = l * x ^ 2 / 2 * (l * a ^ 2 / T) := by field_simp
    rw [e]
    exact mul_le_of_le_one_right (by positivity) ((div_le_one hT).mpr h)
  have h3 := mul_le_mul_of_nonneg_left h1 hT.le
  simp only [mul_zero, zero_div, Real.cosh_zero, mul_one]
  linarith

/-- **Below the threshold the middle is a local maximum**, although both branches are convex. -/
theorem isLocalMax_softPair {T l a : ℝ} (hT : 0 < T) (h : T < l * a ^ 2) : IsLocalMax (softPair T l a) 0 := by
  have hl : 0 < l := by
    by_contra h0
    nlinarith [sq_nonneg a]
  refine isLocalMax_of_deriv_deriv_neg ?_ ?_ (hasDerivAt_softPair hT.ne' l a 0).continuousAt
  · rw [deriv_deriv_softPair_zero hT.ne', sub_neg, lt_div_iff₀ hT]
    nlinarith
  · rw [(hasDerivAt_softPair hT.ne' l a 0).deriv]; simp

/-- `log (cosh u) = u² / 2 - u⁴ / 12 + o(u⁴)`. -/
theorem tendsto_log_cosh : Tendsto (fun u : ℝ => (Real.log (Real.cosh u) - u ^ 2 / 2) / u ^ 4) (𝓝[≠] 0) (𝓝 (-(1 / 12))) := by
  have ht : ∀ u : ℝ, HasDerivAt Real.tanh (1 - Real.tanh u ^ 2) u := fun u => by
    have h := (Real.hasDerivAt_sinh u).div (Real.hasDerivAt_cosh u) (Real.cosh_pos u).ne'
    rw [show Real.sinh / Real.cosh = Real.tanh from funext fun v => (Real.tanh_eq_sinh_div_cosh v).symm] at h
    refine h.congr_deriv ?_
    rw [Real.tanh_eq_sinh_div_cosh]
    have := (Real.cosh_pos u).ne'
    field_simp
  have hc : ∀ u : ℝ, HasDerivAt (fun u : ℝ => Real.log (Real.cosh u) - u ^ 2 / 2) (Real.tanh u - u) u := fun u => by
    refine (((Real.hasDerivAt_cosh u).log (Real.cosh_pos u).ne').sub ((hasDerivAt_pow 2 u).div_const 2)).congr_deriv ?_
    rw [Real.tanh_eq_sinh_div_cosh]
    norm_num
  have hne : ∀ᶠ u : ℝ in 𝓝[≠] 0, u ≠ 0 := self_mem_nhdsWithin
  have hz : ∀ {f : ℝ → ℝ}, Continuous f → f 0 = 0 → Tendsto f (𝓝[≠] 0) (𝓝 0) := fun h h0 => by
    have := (h.tendsto 0).mono_left (nhdsWithin_le_nhds (s := {0}ᶜ)); rwa [h0] at this
  have hs : Continuous Real.tanh := continuous_iff_continuousAt.2 fun u => (ht u).continuousAt
  have hl : Continuous fun u : ℝ => Real.log (Real.cosh u) - u ^ 2 / 2 := continuous_iff_continuousAt.2 fun u => (hc u).continuousAt
  -- `tanh u / u → 1`
  have h1 : Tendsto (fun u : ℝ => u⁻¹ * Real.tanh u) (𝓝[≠] 0) (𝓝 1) := by
    have h := hasDerivAt_iff_tendsto_slope_zero.1 (ht 0)
    simpa using h
  refine HasDerivAt.lhopital_zero_nhdsNE (f' := fun u => Real.tanh u - u) (g' := fun u => 4 * u ^ 3) (.of_forall hc)
    (.of_forall fun u => by simpa using hasDerivAt_pow 4 u) (hne.mono fun u hu => by positivity) (hz hl (by simp)) (hz (by fun_prop) (by simp)) ?_
  refine HasDerivAt.lhopital_zero_nhdsNE (f' := fun u => 1 - Real.tanh u ^ 2 - 1) (g' := fun u => 12 * u ^ 2) (.of_forall fun u => (ht u).sub (hasDerivAt_id u))
    (.of_forall fun u => ((hasDerivAt_pow 3 u).const_mul 4).congr_deriv (by norm_num; ring)) (hne.mono fun u hu => by positivity)
    (hz (hs.sub continuous_id) (by simp)) (hz (by fun_prop) (by simp)) ?_
  have h2 := (h1.pow 2).const_mul (-(1 / 12))
  rw [one_pow, mul_one] at h2
  refine h2.congr' (hne.mono fun u hu => ?_)
  field_simp
  ring

/-- **The quartic coefficient.** Beyond the quadratic term of `deriv_deriv_softPair_zero` the energy is `l⁴ a⁴ / (12 T³) x⁴ + o(x⁴)`. At `T = l a²` the
quadratic term is 0, so the minimum there is flat. -/
theorem tendsto_softPair_quartic {T l a : ℝ} (hT : T ≠ 0) :
    Tendsto (fun x => (softPair T l a x - softPair T l a 0 - (l - l ^ 2 * a ^ 2 / T) / 2 * x ^ 2) / x ^ 4) (𝓝[≠] 0) (𝓝 (l ^ 4 * a ^ 4 / (12 * T ^ 3))) := by
  have hE : ∀ x, softPair T l a x - softPair T l a 0 - (l - l ^ 2 * a ^ 2 / T) / 2 * x ^ 2 =
      -T * (Real.log (Real.cosh (l * a / T * x)) - (l * a / T * x) ^ 2 / 2) := fun x => by
    rw [softPair_eq hT, softPair_eq hT, Real.log_mul two_ne_zero (Real.cosh_pos _).ne', Real.log_mul two_ne_zero (Real.cosh_pos _).ne',
      show l * a * x / T = l * a / T * x by ring]
    simp only [mul_zero, zero_div, Real.cosh_zero, Real.log_one]
    field_simp
    ring
  simp only [hE]
  by_cases hc : l * a / T = 0
  · have h0 : l * a = 0 := by simpa [hT] using hc
    rw [show l ^ 4 * a ^ 4 / (12 * T ^ 3) = 0 by rw [← mul_pow, h0]; simp]
    simp [hc]
  · have hne : ∀ᶠ x : ℝ in 𝓝[≠] 0, x ≠ 0 := self_mem_nhdsWithin
    have h1 : Tendsto (fun x : ℝ => l * a / T * x) (𝓝[≠] 0) (𝓝[≠] 0) := by
      refine tendsto_nhdsWithin_iff.2 ⟨?_, hne.mono fun x hx => mul_ne_zero hc hx⟩
      have h : Continuous fun x : ℝ => l * a / T * x := by fun_prop
      simpa using (h.tendsto 0).mono_left nhdsWithin_le_nhds
    have h2 := (tendsto_log_cosh.comp h1).const_mul (-T * (l * a / T) ^ 4)
    rw [show -T * (l * a / T) ^ 4 * -(1 / 12) = l ^ 4 * a ^ 4 / (12 * T ^ 3) by field_simp] at h2
    refine h2.congr' (hne.mono fun x hx => ?_)
    simp only [Function.comp_apply]
    generalize l * a / T = c at hc ⊢
    rw [mul_pow c x 4]
    field_simp

end Lenticulum.SoftSwitch
