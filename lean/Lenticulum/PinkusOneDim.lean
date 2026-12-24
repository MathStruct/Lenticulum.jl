import Mathlib.Analysis.Calculus.BumpFunction.Convolution
import Mathlib.Analysis.Calculus.BumpFunction.FiniteDimension
import Mathlib.Analysis.Calculus.ContDiff.Convolution
import Mathlib.Analysis.Calculus.FDeriv.Symmetric
import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Topology.ContinuousMap.Compact

/-!
# One hidden layer in one dimension

The one-dimensional part of Pinkus 1999, Theorem 4.1 (`Pinkus.lean`): if the `Cᵐ` activation `σ` is not a polynomial, every monomial is a limit of sums
`∑ c σ(λ t + b)`, with its derivatives up to order `m`, uniformly on a compact set (`good_pow`).

The limits are taken in the space of jets `C(K, Fin (m + 1) → ℝ)`; `Good σ m K f` says that the jet of `f` is in the closed span of the jets of the
`σ(λ t + b)`.

* `good_mollified`: a smoothing `ψ = φ ⋆ σ` is good, since it is an integral of shifts of `σ`.
* `good_partial`: the derivative in `λ` of a smooth family of good functions is good.
* `good_pow_mul`: so `t^k ψ^{(k)}(λ t + b)` is good, and for `λ = 0` this is a multiple of `t^k`.
* `eq_polynomial_of_mollified`: if `ψ^{(k)} = 0` for every `φ`, then `σ` is a polynomial.
-/

open MeasureTheory Filter Topology Set Function
open scoped ContDiff

namespace Lenticulum.Pinkus

/-! ### Jets -/

section Jets

variable (σ : ℝ → ℝ) (m : ℕ) (K : Set ℝ) [CompactSpace K]

/-- The closed span of the jets of `t ↦ σ(λ t + b)`. -/
noncomputable def jetSpan : Submodule ℝ C(K, Fin (m + 1) → ℝ) :=
  (Submodule.span ℝ {g | ∃ l b : ℝ, ∀ (t : K) (i : Fin (m + 1)), g t i = iteratedDeriv i (fun t => σ (l * t + b)) t}).topologicalClosure

/-- `f` is a limit of sums `∑ c σ(λ t + b)`, with its derivatives up to order `m`, uniformly on `K`. -/
def Good (f : ℝ → ℝ) : Prop := ∃ g ∈ jetSpan σ m K, ∀ (t : K) (i : Fin (m + 1)), g t i = iteratedDeriv i f t

variable {σ m K}

theorem isClosed_jetSpan : IsClosed (jetSpan σ m K : Set C(K, Fin (m + 1) → ℝ)) := Submodule.isClosed_topologicalClosure _

theorem good_iff {f : ℝ → ℝ} (g : C(K, Fin (m + 1) → ℝ)) (hg : ∀ t i, g t i = iteratedDeriv i f t) : Good σ m K f ↔ g ∈ jetSpan σ m K := by
  refine ⟨fun ⟨g', hg', h⟩ => ?_, fun h => ⟨g, h, hg⟩⟩
  have : g = g' := by ext t i; rw [hg, h]
  rwa [this]

theorem Good.add {f g : ℝ → ℝ} (hf : Good σ m K f) (hg : Good σ m K g) (hfm : ContDiff ℝ m f) (hgm : ContDiff ℝ m g) : Good σ m K (f + g) := by
  obtain ⟨a, ha, ha'⟩ := hf
  obtain ⟨b, hb, hb'⟩ := hg
  refine ⟨a + b, Submodule.add_mem _ ha hb, fun t i => ?_⟩
  have hi : ((i : ℕ) : WithTop ℕ∞) ≤ m := by exact_mod_cast Nat.lt_succ_iff.mp i.2
  rw [iteratedDeriv_add (hfm.of_le hi).contDiffAt (hgm.of_le hi).contDiffAt, ← ha', ← hb']
  rfl

theorem Good.smul {f : ℝ → ℝ} (hf : Good σ m K f) (c : ℝ) : Good σ m K (c • f) := by
  obtain ⟨a, ha, ha'⟩ := hf
  refine ⟨c • a, Submodule.smul_mem _ c ha, fun t i => ?_⟩
  rw [iteratedDeriv_const_smul_field, ← ha']
  rfl

/-- A jointly continuous family of jets, as a curve. -/
noncomputable def jetCurve (F : ℝ → ℝ → Fin (m + 1) → ℝ) (hF : Continuous fun p : ℝ × ℝ => F p.1 p.2) : C(ℝ, C(K, Fin (m + 1) → ℝ)) :=
  ContinuousMap.curry ⟨fun p : ℝ × K => F p.1 p.2, hF.comp (continuous_fst.prodMk (continuous_subtypeVal.comp continuous_snd))⟩

/-- Evaluation of a jet. -/
noncomputable def evalJet (t : K) (i : Fin (m + 1)) : C(K, Fin (m + 1) → ℝ) →L[ℝ] ℝ :=
  (ContinuousLinearMap.proj i).comp (ContinuousMap.evalCLM ℝ t)

/-- An integral of good functions is good. -/
theorem good_integral {F : ℝ → ℝ → ℝ} (hF : Continuous fun p : ℝ × ℝ => fun i : Fin (m + 1) => iteratedDeriv i (F p.1) p.2) (hG : ∀ y, Good σ m K (F y))
    {w : ℝ → ℝ} (hw : Continuous w) (hwc : HasCompactSupport w) {f : ℝ → ℝ} (hf : ∀ i ≤ m, ∀ t, iteratedDeriv i f t = ∫ y, w y * iteratedDeriv i (F y) t) :
    Good σ m K f := by
  set W := jetSpan σ m K with hW
  set c := jetCurve (K := K) (fun y t i => iteratedDeriv i (F y) t) hF
  have hc : ∀ y, c y ∈ W := fun y => (good_iff (c y) fun t i => rfl).mp (hG y)
  let c' : ℝ → W := fun y => ⟨c y, hc y⟩
  have hc' : Continuous c' := c.continuous.subtype_mk _
  have : CompleteSpace W := isClosed_jetSpan.completeSpace_coe
  have hi : Integrable (fun y => w y • c' y) := (hw.smul hc').integrable_of_hasCompactSupport hwc.smul_right
  refine ⟨((∫ y, w y • c' y : W) : C(K, Fin (m + 1) → ℝ)), Submodule.coe_mem _, fun t i => ?_⟩
  have h1 := ContinuousLinearMap.integral_comp_comm (𝕜 := ℝ) (E := W) (Fₗ := ℝ) ((evalJet t i).comp W.subtypeL) hi
  rw [hf i (Nat.lt_succ_iff.mp i.2)]
  exact h1.symm

end Jets

/-! ### Families that are smooth in both variables -/

section Families

/-- The partial derivatives. -/
noncomputable def d₁ (F : ℝ × ℝ → ℝ) (p : ℝ × ℝ) : ℝ := fderiv ℝ F p (1, 0)
/-- The partial derivative in the second variable. -/
noncomputable def d₂ (F : ℝ × ℝ → ℝ) (p : ℝ × ℝ) : ℝ := fderiv ℝ F p (0, 1)

theorem contDiff_d₁ {F : ℝ × ℝ → ℝ} (hF : ContDiff ℝ ∞ F) : ContDiff ℝ ∞ (d₁ F) := (hF.fderiv_right (by simp)).clm_apply contDiff_const
theorem contDiff_d₂ {F : ℝ × ℝ → ℝ} (hF : ContDiff ℝ ∞ F) : ContDiff ℝ ∞ (d₂ F) := (hF.fderiv_right (by simp)).clm_apply contDiff_const

theorem hasDerivAt_d₁ {F : ℝ × ℝ → ℝ} (hF : ContDiff ℝ ∞ F) (l t : ℝ) : HasDerivAt (fun l => F (l, t)) (d₁ F (l, t)) l :=
  (hF.differentiable (by simp) (l, t)).hasFDerivAt.comp_hasDerivAt l ((hasDerivAt_id l).prodMk (hasDerivAt_const l t))
theorem hasDerivAt_d₂ {F : ℝ × ℝ → ℝ} (hF : ContDiff ℝ ∞ F) (l t : ℝ) : HasDerivAt (fun t => F (l, t)) (d₂ F (l, t)) t :=
  (hF.differentiable (by simp) (l, t)).hasFDerivAt.comp_hasDerivAt t ((hasDerivAt_const t l).prodMk (hasDerivAt_id t))

theorem d₁_d₂ {F : ℝ × ℝ → ℝ} (hF : ContDiff ℝ ∞ F) : d₁ (d₂ F) = d₂ (d₁ F) := by
  have h1 : Differentiable ℝ (fderiv ℝ F) := (hF.fderiv_right (m := 1) (by norm_cast)).differentiable one_ne_zero
  have h2 : ∀ p v w, fderiv ℝ (fun p => fderiv ℝ F p v) p w = fderiv ℝ (fderiv ℝ F) p w v := fun p v w => by
    rw [((h1 p).hasFDerivAt.clm_apply (hasFDerivAt_const v p)).fderiv]
    simp
  funext p
  have h3 := second_derivative_symmetric (f := F) (f' := fderiv ℝ F) (f'' := fderiv ℝ (fderiv ℝ F) p) (x := p)
    (fun y => (hF.differentiable (by simp) y).hasFDerivAt) (h1 p).hasFDerivAt (1, 0) (0, 1)
  change fderiv ℝ (fun p => fderiv ℝ F p (0, 1)) p (1, 0) = fderiv ℝ (fun p => fderiv ℝ F p (1, 0)) p (0, 1)
  rw [h2, h2, h3]

theorem iterate_d₂ (i : ℕ) : ∀ {F : ℝ × ℝ → ℝ}, ContDiff ℝ ∞ F → ContDiff ℝ ∞ (d₂^[i] F) ∧ d₁ (d₂^[i] F) = d₂^[i] (d₁ F) ∧
    ∀ l t, iteratedDeriv i (fun t => F (l, t)) t = d₂^[i] F (l, t) := by
  induction i with
  | zero => intro F hF; exact ⟨hF, rfl, fun l t => by simp⟩
  | succ i ih =>
    intro F hF
    obtain ⟨h1, h2, h3⟩ := ih (contDiff_d₂ hF)
    refine ⟨h1, h2.trans (by rw [d₁_d₂ hF]; rfl), fun l t => ?_⟩
    rw [iteratedDeriv_succ', show deriv (fun t => F (l, t)) = fun t => d₂ F (l, t) from funext fun t => (hasDerivAt_d₂ hF l t).deriv, h3]
    rfl

variable {σ : ℝ → ℝ} {m : ℕ} {K : Set ℝ} [CompactSpace K]

/-- **The derivative in the parameter of a smooth family of good functions is good.** -/
theorem good_partial {F : ℝ × ℝ → ℝ} (hF : ContDiff ℝ ∞ F) (hG : ∀ l, Good σ m K fun t => F (l, t)) (l : ℝ) : Good σ m K fun t => d₁ F (l, t) := by
  have hcF : Continuous fun p : ℝ × ℝ => fun i : Fin (m + 1) => d₂^[i] F (p.1, p.2) := continuous_pi fun i => (iterate_d₂ i hF).1.continuous
  have hcD : Continuous fun p : ℝ × ℝ => fun i : Fin (m + 1) => d₂^[i] (d₁ F) (p.1, p.2) :=
    continuous_pi fun i => (iterate_d₂ i (contDiff_d₁ hF)).1.continuous
  set c := jetCurve (K := K) (fun l t i => d₂^[i] F (l, t)) hcF
  set d := jetCurve (K := K) (fun l t i => d₂^[i] (d₁ F) (l, t)) hcD
  have h1 : ∀ u, c u - c l = ∫ s in l..u, d s := fun u => by
    ext t i
    have h2 := (evalJet t i).intervalIntegral_comp_comm (d.continuous.intervalIntegrable (μ := volume) l u)
    have h3 : ∀ s, HasDerivAt (fun s => d₂^[i] F (s, (t : ℝ))) (d₂^[i] (d₁ F) (s, t)) s := fun s => by
      have := hasDerivAt_d₁ (iterate_d₂ i hF).1 s t
      rwa [(iterate_d₂ i hF).2.1] at this
    have h4 : Continuous fun s => d₂^[i] (d₁ F) (s, (t : ℝ)) := (iterate_d₂ i (contDiff_d₁ hF)).1.continuous.comp (continuous_id.prodMk continuous_const)
    exact (intervalIntegral.integral_eq_sub_of_hasDerivAt (fun s _ => h3 s) (h4.intervalIntegrable l u)).symm.trans h2
  have h5 : HasDerivAt c (d l) l := by
    have h6 := (intervalIntegral.integral_hasDerivAt_right (d.continuous.intervalIntegrable (μ := volume) l l)
      d.continuous.aestronglyMeasurable.stronglyMeasurableAtFilter d.continuous.continuousAt).add_const (c l)
    refine h6.congr_of_eventuallyEq (.of_forall fun u => ?_)
    simp only [← h1 u, sub_add_cancel]
  have hc : ∀ u, c u ∈ jetSpan σ m K := fun u => (good_iff (c u) fun t i => ((iterate_d₂ i hF).2.2 u t).symm).mp (hG u)
  refine (good_iff (d l) fun t i => ((iterate_d₂ i (contDiff_d₁ hF)).2.2 l t).symm).mpr ?_
  refine isClosed_jetSpan.mem_of_tendsto (hasDerivAt_iff_tendsto_slope.mp h5) (.of_forall fun u => ?_)
  rw [slope_def_module]
  exact Submodule.smul_mem _ _ (Submodule.sub_mem _ (hc u) (hc l))

end Families

/-! ### Smoothing the activation -/

section Mollify

/-- `∫ φ(y) σ(u - y) dy`. -/
noncomputable def mollified (φ σ : ℝ → ℝ) (u : ℝ) : ℝ := ∫ y, φ y * σ (u - y)

variable {φ σ : ℝ → ℝ}

theorem contDiff_mollified (hφ : ContDiff ℝ ∞ φ) (hc : HasCompactSupport φ) (hσ : Continuous σ) : ContDiff ℝ ∞ (mollified φ σ) :=
  hc.contDiff_convolution_left (ContinuousLinearMap.mul ℝ ℝ) hφ (hσ.locallyIntegrable (μ := volume))

theorem hasDerivAt_mollified (hφ : Continuous φ) (hc : HasCompactSupport φ) (hσ : ContDiff ℝ 1 σ) (u : ℝ) :
    HasDerivAt (mollified φ σ) (mollified φ (deriv σ) u) u := by
  have hσ' : Continuous (deriv σ) := hσ.continuous_deriv le_rfl
  obtain ⟨C, hC⟩ := (((isCompact_closedBall u 1).prod hc.isCompact).image continuous_sub).exists_bound_of_continuousOn hσ'.continuousOn
  have c1 : ∀ v, Continuous fun y => φ y * σ (v - y) := fun v => hφ.mul (hσ.continuous.comp (continuous_const.sub continuous_id))
  have c2 : Continuous fun y => φ y * deriv σ (u - y) := hφ.mul (hσ'.comp (continuous_const.sub continuous_id))
  refine (hasDerivAt_integral_of_dominated_loc_of_deriv_le (F := fun v y => φ y * σ (v - y)) (F' := fun v y => φ y * deriv σ (v - y))
    (bound := fun y => ‖φ y‖ * C) (Metric.ball_mem_nhds u one_pos) (.of_forall fun v => (c1 v).aestronglyMeasurable)
    ((c1 u).integrable_of_hasCompactSupport hc.mul_right) c2.aestronglyMeasurable (.of_forall fun y v hv => ?_)
    ((hφ.norm.integrable_of_hasCompactSupport hc.norm).mul_const C) (.of_forall fun y v _ => ?_)).2
  · rw [norm_mul]
    by_cases hy : y ∈ tsupport φ
    · exact mul_le_mul_of_nonneg_left (hC _ ⟨(v, y), ⟨Metric.ball_subset_closedBall hv, hy⟩, rfl⟩) (norm_nonneg _)
    · rw [image_eq_zero_of_notMem_tsupport hy]; simp
  · have h1 := ((hσ.differentiable one_ne_zero (v - y)).hasDerivAt.comp v ((hasDerivAt_id v).sub_const y)).const_mul (φ y)
    simpa using h1

theorem iteratedDeriv_mollified (hφ : Continuous φ) (hc : HasCompactSupport φ) (i : ℕ) :
    ∀ {σ : ℝ → ℝ}, ContDiff ℝ i σ → iteratedDeriv i (mollified φ σ) = mollified φ (iteratedDeriv i σ) := by
  induction i with
  | zero => intro σ _; simp
  | succ i ih =>
    intro σ hσ
    have h1 : ContDiff ℝ 1 σ := hσ.of_le (by exact_mod_cast Nat.succ_le_succ (Nat.zero_le i))
    rw [iteratedDeriv_succ', iteratedDeriv_succ', funext fun u => (hasDerivAt_mollified hφ hc h1 u).deriv]
    exact ih ((contDiff_succ_iff_deriv.mp (by exact_mod_cast hσ)).2.2)

theorem iteratedDeriv_affine {i : ℕ} {g : ℝ → ℝ} (hg : ContDiff ℝ i g) (l b t : ℝ) :
    iteratedDeriv i (fun t => g (l * t + b)) t = l ^ i * iteratedDeriv i g (l * t + b) := by
  have h1 : ContDiff ℝ i fun u => g (u + b) := hg.comp (contDiff_id.add contDiff_const)
  have h2 := congrFun (iteratedDeriv_comp_const_mul h1 l) t
  rw [h2, iteratedDeriv_comp_add_const]

variable {m : ℕ} {K : Set ℝ} [CompactSpace K]

theorem good_shift (l b : ℝ) (hσ : ContDiff ℝ m σ) : Good σ m K fun t => σ (l * t + b) := by
  have hc : Continuous fun p : ℝ × ℝ => fun i : Fin (m + 1) => iteratedDeriv i (fun t => σ (l * t + b)) p.2 := by
    refine continuous_pi fun i => ?_
    have h1 : ContDiff ℝ m fun t => σ (l * t + b) := hσ.comp ((contDiff_const.mul contDiff_id).add contDiff_const)
    exact (h1.continuous_iteratedDeriv i (by exact_mod_cast Nat.lt_succ_iff.mp i.2)).comp continuous_snd
  exact ⟨jetCurve (K := K) (fun _ t i => iteratedDeriv i (fun t => σ (l * t + b)) t) hc 0,
    Submodule.le_topologicalClosure _ (Submodule.subset_span ⟨l, b, fun t i => rfl⟩), fun t i => rfl⟩

/-- **The smoothed activation is good.** -/
theorem good_mollified (hσ : ContDiff ℝ m σ) (hφ : ContDiff ℝ ∞ φ) (hc : HasCompactSupport φ) (l b : ℝ) :
    Good σ m K fun t => mollified φ σ (l * t + b) := by
  have hle : ∀ i ≤ m, ((i : ℕ) : WithTop ℕ∞) ≤ m := fun i hi => by exact_mod_cast hi
  have h1 : ∀ i ≤ m, ∀ y t, iteratedDeriv i (fun t => σ (l * t + (b - y))) t = l ^ i * iteratedDeriv i σ (l * t + (b - y)) := fun i hi y t =>
    iteratedDeriv_affine (hσ.of_le (hle i hi)) l (b - y) t
  refine good_integral (F := fun y t => σ (l * t + (b - y))) (w := φ) (continuous_pi fun i => ?_) (fun y => good_shift l (b - y) hσ) hφ.continuous hc
    fun i hi t => ?_
  · have hi := Nat.lt_succ_iff.mp i.2
    simp only [h1 i hi]
    exact continuous_const.mul ((hσ.continuous_iteratedDeriv i (hle i hi)).comp (by fun_prop))
  · rw [iteratedDeriv_affine ((contDiff_mollified hφ hc hσ.continuous).of_le (by exact_mod_cast le_top)),
      iteratedDeriv_mollified hφ.continuous hc i (hσ.of_le (hle i hi)), mollified, ← integral_const_mul]
    refine integral_congr_ae (.of_forall fun y => ?_)
    beta_reduce
    rw [h1 i hi, add_sub_assoc]
    ring

/-- `t^k ψ^{(k)}(λ t + b)` is good, for a smooth `ψ` whose dilations and shifts are good. -/
theorem good_pow_mul {ψ : ℝ → ℝ} (hψ : ContDiff ℝ ∞ ψ) (hG : ∀ l b, Good σ m K fun t => ψ (l * t + b)) (b : ℝ) (k : ℕ) :
    ∀ l, Good σ m K fun t => t ^ k * iteratedDeriv k ψ (l * t + b) := by
  induction k with
  | zero => intro l; simpa using hG l b
  | succ k ih =>
    intro l
    have h1 : ContDiff ℝ ∞ (iteratedDeriv k ψ) := by
      rw [iteratedDeriv_eq_iterate]; exact hψ.iterate_deriv k
    have h2 : ContDiff ℝ ∞ fun p : ℝ × ℝ => p.2 ^ k * iteratedDeriv k ψ (p.1 * p.2 + b) :=
      (contDiff_snd.pow k).mul (h1.comp ((contDiff_fst.mul contDiff_snd).add contDiff_const))
    have h3 := good_partial (F := fun p : ℝ × ℝ => p.2 ^ k * iteratedDeriv k ψ (p.1 * p.2 + b)) h2 ih l
    convert h3 using 2 with t
    have h4 : HasDerivAt (fun l => t ^ k * iteratedDeriv k ψ (l * t + b)) (t ^ k * (deriv (iteratedDeriv k ψ) (l * t + b) * (1 * t))) l :=
      (((h1.differentiable (by simp) _).hasDerivAt).comp l (((hasDerivAt_id l).mul_const t).add_const b)).const_mul _
    rw [(hasDerivAt_d₁ h2 l t).unique h4, iteratedDeriv_succ]
    ring

end Mollify

/-! ### Polynomials -/

section Polynomials

/-- The polynomial functions of degree less than `k`. -/
noncomputable def polys (k : ℕ) : Submodule ℝ (ℝ → ℝ) := Submodule.span ℝ (range fun (j : Fin k) (x : ℝ) => x ^ (j : ℕ))

theorem mem_polys_of_iteratedDeriv (k : ℕ) : ∀ {ψ : ℝ → ℝ}, ContDiff ℝ ∞ ψ → (∀ x, iteratedDeriv k ψ x = 0) → ψ ∈ polys k := by
  induction k with
  | zero =>
    intro ψ _ h
    have : ψ = 0 := funext fun x => by simpa using h x
    rw [this]; exact Submodule.zero_mem _
  | succ k ih =>
    intro ψ hψ h
    have h1 := ih (ψ := deriv ψ) ((contDiff_infty_iff_deriv.mp hψ).2) fun x => by rw [← iteratedDeriv_succ']; exact h x
    obtain ⟨a, ha⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).mp h1
    set q : ℝ → ℝ := fun x => ∑ j, a j / ((j : ℕ) + 1) * x ^ ((j : ℕ) + 1) with hq
    have hq' : ∀ x, HasDerivAt q (deriv ψ x) x := fun x => by
      rw [← ha, Finset.sum_apply]
      refine HasDerivAt.fun_sum fun j _ => ?_
      refine ((hasDerivAt_pow ((j : ℕ) + 1) x).const_mul (a j / ((j : ℕ) + 1))).congr_deriv ?_
      have : ((j : ℕ) + 1 : ℝ) ≠ 0 := by positivity
      simp only [Pi.smul_apply, smul_eq_mul, Nat.cast_add, Nat.cast_one, Nat.add_sub_cancel]
      field_simp
    have h2 : ∀ x, HasDerivAt (fun x => ψ x - q x) 0 x := fun x => by
      exact ((hψ.differentiable (by simp) x).hasDerivAt.sub (hq' x)).congr_deriv (sub_self _)
    have h3 : ψ = q + (ψ 0 - q 0) • fun x : ℝ => x ^ 0 := by
      funext x
      have := is_const_of_deriv_eq_zero (fun x => (h2 x).differentiableAt) (fun x => (h2 x).deriv) x 0
      simp only [Pi.add_apply, Pi.smul_apply, pow_zero, smul_eq_mul, mul_one]
      linarith
    have hmem : ∀ j : ℕ, j < k + 1 → (fun x : ℝ => x ^ j) ∈ polys (k + 1) := fun j hj => Submodule.subset_span ⟨⟨j, hj⟩, rfl⟩
    have h4 : q = ∑ j : Fin k, (a j / ((j : ℕ) + 1)) • fun x : ℝ => x ^ ((j : ℕ) + 1) := by
      funext x; simp [hq]
    rw [h3, h4]
    exact Submodule.add_mem _ (Submodule.sum_mem _ fun j _ => Submodule.smul_mem _ _ (hmem _ (Nat.succ_lt_succ j.2)))
      (Submodule.smul_mem _ _ (hmem 0 (Nat.succ_pos k)))

theorem exists_polynomial_of_mem {k : ℕ} {f : ℝ → ℝ} (h : f ∈ polys k) : ∃ p : Polynomial ℝ, ∀ x, f x = p.eval x := by
  obtain ⟨a, rfl⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).mp h
  exact ⟨∑ j, Polynomial.C (a j) * Polynomial.X ^ (j : ℕ), fun x => by simp [Polynomial.eval_finsetSum]⟩

/-- **If a derivative of every smoothing vanishes, the function is a polynomial.** -/
theorem eq_polynomial_of_mollified {σ : ℝ → ℝ} (hσ : Continuous σ) {k : ℕ}
    (h : ∀ φ : ℝ → ℝ, ContDiff ℝ ∞ φ → HasCompactSupport φ → ∀ b, iteratedDeriv k (mollified φ σ) b = 0) : ∃ p : Polynomial ℝ, ∀ x, σ x = p.eval x := by
  have hr : ∀ n : ℕ, (0 : ℝ) < 1 / (n + 1) := fun n => Nat.one_div_pos_of_nat
  let φ : ℕ → ContDiffBump (0 : ℝ) := fun n => ⟨1 / (n + 1) / 2, 1 / (n + 1), half_pos (hr n), half_lt_self (hr n)⟩
  have h1 : ∀ n, mollified ((φ n).normed volume) σ ∈ polys k := fun n =>
    mem_polys_of_iteratedDeriv k (contDiff_mollified (φ n).contDiff_normed (φ n).hasCompactSupport_normed hσ)
      (h _ (φ n).contDiff_normed (φ n).hasCompactSupport_normed)
  have h2 : Tendsto (fun n => mollified ((φ n).normed volume) σ) atTop (𝓝 σ) := tendsto_pi_nhds.mpr fun x =>
    ContDiffBump.convolution_tendsto_right_of_continuous (φ := φ) (μ := volume) (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)) hσ x
  have : FiniteDimensional ℝ (polys k) := FiniteDimensional.span_of_finite ℝ (finite_range _)
  exact exists_polynomial_of_mem ((polys k).isClosed_of_finiteDimensional.mem_of_tendsto h2 (.of_forall h1))

/-- **Every monomial is good**, if the activation is not a polynomial. -/
theorem good_pow {σ : ℝ → ℝ} {m : ℕ} (hσ : ContDiff ℝ m σ) (hσp : ¬ ∃ p : Polynomial ℝ, ∀ x, σ x = p.eval x) (K : Set ℝ) [CompactSpace K] (k : ℕ) :
    Good σ m K fun t => t ^ k := by
  have h1 : ∃ φ : ℝ → ℝ, ContDiff ℝ ∞ φ ∧ HasCompactSupport φ ∧ ∃ b, iteratedDeriv k (mollified φ σ) b ≠ 0 := by
    by_contra h
    push Not at h
    exact hσp (eq_polynomial_of_mollified hσ.continuous h)
  obtain ⟨φ, hφ, hc, b, hb⟩ := h1
  have h2 := (good_pow_mul (contDiff_mollified hφ hc hσ.continuous) (fun l b => good_mollified (K := K) hσ hφ hc l b) b k 0).smul
    (iteratedDeriv k (mollified φ σ) b)⁻¹
  convert h2 using 1
  funext t
  simp only [Pi.smul_apply, zero_mul, zero_add, smul_eq_mul]
  field_simp

end Polynomials

end Lenticulum.Pinkus
