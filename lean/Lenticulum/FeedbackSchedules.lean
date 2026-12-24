import Mathlib.Probability.Kernel.Invariance
import Mathlib.Probability.Kernel.Composition.IntegralCompProd
import Mathlib.Probability.Process.Filtration
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic

/-!
# Schedules that look at the sample

Vault note: `Relation and Clock Experiments`, §8 (F26). A scheduler picks the next block, or the next clocks, from the current sample.

* `invariant_feedbackKernel`: kernels `K i` that change only block `i` and preserve `π`, chosen with a probability that does not see block `i`, preserve `π`.
  `invariant_updateKernel`: if only the updates are counted, the law with the density `∑ i, w i` is preserved instead.
* `IsRun`: a run with random clocks. The next clocks may depend on everything known so far, and the next state has the law of the step between the two.
* `IsRun.integral_eq`: a quantity whose mean no step changes has the same mean at the end. `IsRun.law_end`: if exact steps compose, the
  end has the exact law given the start, whatever the choices.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal

namespace Lenticulum

/-! ### Invariant kernels -/

section Invariant

variable {ι : Type*} [Fintype ι] {E : ι → Type*} [∀ i, MeasurableSpace (E i)] {π : Measure (∀ i, E i)}
  {K : ι → Kernel (∀ i, E i) (∀ i, E i)} {w : ι → (∀ i, E i) → ℝ≥0∞}

/-- Block `i` is updated with probability `w i x`; else nothing happens. -/
noncomputable def feedbackKernel (K : ι → Kernel (∀ i, E i) (∀ i, E i)) (w : ι → (∀ i, E i) → ℝ≥0∞) (hw : ∀ i, Measurable (w i)) :
    Kernel (∀ i, E i) (∀ i, E i) where
  toFun x := ∑ i, w i x • K i x + (1 - ∑ i, w i x) • Measure.dirac x
  measurable' := by
    refine Measure.measurable_of_measurable_coe _ fun s hs => ?_
    simp only [FunLike.coe_add, FunLike.coe_sum, FunLike.coe_smul, Pi.add_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    exact (Finset.measurable_sum _ fun i _ => (hw i).mul ((K i).measurable_coe hs)).add
      ((measurable_const.sub (Finset.measurable_sum _ fun i _ => hw i)).mul ((Measure.measurable_coe hs).comp Measure.measurable_dirac))

/-- The chain of the updates alone: block `i` with probability `w i x / ∑ j, w j x`. -/
noncomputable def updateKernel (K : ι → Kernel (∀ i, E i) (∀ i, E i)) (w : ι → (∀ i, E i) → ℝ≥0∞) (hw : ∀ i, Measurable (w i)) :
    Kernel (∀ i, E i) (∀ i, E i) where
  toFun x := (∑ i, w i x)⁻¹ • ∑ i, w i x • K i x
  measurable' := by
    refine Measure.measurable_of_measurable_coe _ fun s hs => ?_
    simp only [FunLike.coe_sum, FunLike.coe_smul, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    exact (Finset.measurable_sum _ fun i _ => hw i).inv.mul (Finset.measurable_sum _ fun i _ => (hw i).mul ((K i).measurable_coe hs))

omit [Fintype ι] in
/-- A weight that does not see block `i` passes through an update of block `i`. -/
theorem lintegral_weight_mul {i : ι} (hK : (K i).Invariant π) (hblock : ∀ x, ∀ᵐ y ∂K i x, ∀ j ≠ i, y j = x j) (hw : Measurable (w i))
    (hsee : ∀ x y : ∀ i, E i, (∀ j ≠ i, y j = x j) → w i y = w i x) {s : Set (∀ i, E i)} (hs : MeasurableSet s) :
    ∫⁻ x, w i x * K i x s ∂π = ∫⁻ x in s, w i x ∂π := by
  have h1 : ∀ x, w i x * K i x s = ∫⁻ y, s.indicator (w i) y ∂K i x := fun x => by
    rw [lintegral_indicator hs, ← setLIntegral_const]
    exact setLIntegral_congr_fun_ae hs ((hblock x).mono fun y hy _ => (hsee x y hy).symm)
  simp only [h1]
  rw [← Measure.lintegral_bind (K i).measurable.aemeasurable (hw.indicator hs).aemeasurable, hK.def, lintegral_indicator hs]

/-- **Invariant kernels chosen with feedback.** Every `K i` changes only block `i` and preserves `π`; the probability `w i` does not look at block `i`. Then the
chain that waits with the probability left over preserves `π`. -/
theorem invariant_feedbackKernel (hK : ∀ i, (K i).Invariant π) (hblock : ∀ i x, ∀ᵐ y ∂K i x, ∀ j ≠ i, y j = x j) (hw : ∀ i, Measurable (w i))
    (hsee : ∀ i, ∀ x y : ∀ i, E i, (∀ j ≠ i, y j = x j) → w i y = w i x) (h1 : ∀ x, ∑ i, w i x ≤ 1) :
    (feedbackKernel K w hw).Invariant π := by
  refine Measure.ext fun s hs => ?_
  rw [Measure.bind_apply hs (Kernel.aemeasurable _)]
  have e : ∀ x, feedbackKernel K w hw x s = ∑ i, w i x * K i x s + s.indicator (fun x => 1 - ∑ i, w i x) x := fun x => by
    change (∑ i, w i x • K i x + (1 - ∑ i, w i x) • Measure.dirac x) s = _
    simp only [FunLike.coe_add, FunLike.coe_sum, FunLike.coe_smul, Pi.add_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Measure.dirac_apply' _ hs]
    by_cases hx : x ∈ s <;> simp [hx]
  have hm : Measurable fun x => ∑ i, w i x := Finset.measurable_sum _ fun i _ => hw i
  have hwK : ∀ s, MeasurableSet s → ∀ i, Measurable fun x => w i x * K i x s := fun s hs i => (hw i).mul ((K i).measurable_coe hs)
  simp only [e]
  rw [lintegral_add_left (Finset.measurable_sum _ fun i _ => hwK s hs i),
    lintegral_finsetSum _ fun i _ => hwK s hs i, lintegral_indicator hs]
  simp only [fun i => lintegral_weight_mul (hK i) (hblock i) (hw i) (hsee i) hs]
  rw [← lintegral_finsetSum _ fun i _ => hw i, ← lintegral_add_left hm]
  simp only [fun x => add_tsub_cancel_of_le (h1 x), lintegral_one, Measure.restrict_apply_univ]

/-- **If only the updates are counted**, the law with the density `∑ i, w i` with respect to `π` is preserved, not `π`. -/
theorem invariant_updateKernel (hK : ∀ i, (K i).Invariant π) (hblock : ∀ i x, ∀ᵐ y ∂K i x, ∀ j ≠ i, y j = x j) (hw : ∀ i, Measurable (w i))
    (hsee : ∀ i, ∀ x y : ∀ i, E i, (∀ j ≠ i, y j = x j) → w i y = w i x) (h1 : ∀ x, ∑ i, w i x ≤ 1) (h0 : ∀ᵐ x ∂π, 0 < ∑ i, w i x) :
    (updateKernel K w hw).Invariant (π.withDensity fun x => ∑ i, w i x) := by
  have hm : Measurable fun x => ∑ i, w i x := Finset.measurable_sum _ fun i _ => hw i
  have hwK : ∀ s, MeasurableSet s → ∀ i, Measurable fun x => w i x * K i x s := fun s hs i => (hw i).mul ((K i).measurable_coe hs)
  refine Measure.ext fun s hs => ?_
  rw [Measure.bind_apply hs (Kernel.aemeasurable _), lintegral_withDensity_eq_lintegral_mul _ hm (Kernel.measurable_coe _ hs), withDensity_apply _ hs]
  have e : ∀ᵐ x ∂π, ((fun x => ∑ i, w i x) * fun x => updateKernel K w hw x s) x = ∑ i, w i x * K i x s := h0.mono fun x hx => by
    change (∑ i, w i x) * ((∑ i, w i x)⁻¹ • ∑ i, w i x • K i x) s = _
    simp only [FunLike.coe_sum, FunLike.coe_smul, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    rw [← mul_assoc, ENNReal.mul_inv_cancel hx.ne' ((h1 x).trans_lt ENNReal.one_lt_top).ne, one_mul]
  rw [lintegral_congr_ae e, lintegral_finsetSum _ fun i _ => hwK s hs i]
  simp only [fun i => lintegral_weight_mul (hK i) (hblock i) (hw i) (hsee i) hs]
  rw [← lintegral_finsetSum _ fun i _ => hw i]

end Invariant

/-! ### Runs with chosen clocks -/

section Run

variable {Ω C X : Type*} {mΩ : MeasurableSpace Ω} [MeasurableSpace C] [MeasurableSpace X]

/-- **A run of `n` steps with chosen clocks.** `κ ((u, v), x)` is the law of a step from the state `x` at the clocks `u` to the clocks `v`, and `adm u v` says that such a
step is allowed. `ℱ k` is what is known after `k` steps, own randomness of the scheduler included: the state `x k` and the *next* clocks `u (k + 1)` are known then, and
given all of `ℱ k` the state `x (k + 1)` has the law of the step. -/
structure IsRun (κ : Kernel ((C × C) × X) X) (adm : C → C → Prop) (P : Measure Ω) (ℱ : Filtration ℕ mΩ) (u : ℕ → Ω → C) (x : ℕ → Ω → X) (n : ℕ) : Prop where
  clock : ∀ k ≤ n, Measurable[ℱ k] (u k)
  choice : ∀ k < n, Measurable[ℱ k] (u (k + 1))
  state : ∀ k ≤ n, Measurable[ℱ k] (x k)
  allowed : ∀ k < n, ∀ᵐ ω ∂P, adm (u k ω) (u (k + 1) ω)
  step : ∀ k < n, ∀ A, MeasurableSet[ℱ k] A → ∀ s, MeasurableSet s →
    P (A ∩ x (k + 1) ⁻¹' s) = ∫⁻ ω in A, κ ((u k ω, u (k + 1) ω), x k ω) s ∂P

variable {κ : Kernel ((C × C) × X) X} {adm : C → C → Prop} {P : Measure Ω} {ℱ : Filtration ℕ mΩ} {u : ℕ → Ω → C} {x : ℕ → Ω → X} {n : ℕ}
  {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]

namespace IsRun

variable (h : IsRun κ adm P ℱ u x n)
include h

theorem measurable_now {k : ℕ} (hk : k < n) : Measurable[ℱ k] fun ω => ((u k ω, u (k + 1) ω), x k ω) :=
  ((h.clock k hk.le).prodMk (h.choice k hk)).prodMk (h.state k hk.le)

/-- The joint law of what a step sees and of its result, on an event `A` known before. -/
theorem map_step [IsFiniteMeasure P] [IsMarkovKernel κ] {k : ℕ} (hk : k < n) {A : Set Ω} (hA : MeasurableSet[ℱ k] A) :
    (P.restrict A).map (fun ω => (((u k ω, u (k + 1) ω), x k ω), x (k + 1) ω)) =
      ((P.restrict A).map fun ω => ((u k ω, u (k + 1) ω), x k ω)) ⊗ₘ κ := by
  have hZ := h.measurable_now hk
  have hZ' := hZ.mono (ℱ.le k) le_rfl
  have hx := (h.state (k + 1) hk).mono (ℱ.le (k + 1)) le_rfl
  refine Measure.ext_prod fun {B s} hB hs => ?_
  rw [Measure.map_apply (hZ'.prodMk hx) (hB.prod hs), Measure.compProd_apply_prod hB hs, Measure.restrict_apply ((hZ'.prodMk hx) (hB.prod hs)),
    setLIntegral_map hB (κ.measurable_coe hs) hZ', Measure.restrict_restrict (hZ' hB),
    ← h.step k hk _ (MeasurableSet.inter (hZ hB) hA) s hs]
  congr 1
  ext ω
  simp only [Set.mem_inter_iff, Set.mem_preimage, Set.mem_prod]
  tauto

/-- The mean of a function of what a step sees and of its result. -/
theorem integral_step [IsFiniteMeasure P] [IsMarkovKernel κ] {k : ℕ} (hk : k < n) {A : Set Ω} (hA : MeasurableSet[ℱ k] A) {g : ((C × C) × X) × X → F}
    (hg : StronglyMeasurable g) (hi : Integrable (fun ω => g (((u k ω, u (k + 1) ω), x k ω), x (k + 1) ω)) P) :
    ∫ ω in A, g (((u k ω, u (k + 1) ω), x k ω), x (k + 1) ω) ∂P =
      ∫ ω in A, ∫ y, g (((u k ω, u (k + 1) ω), x k ω), y) ∂κ ((u k ω, u (k + 1) ω), x k ω) ∂P := by
  have hZ' := (h.measurable_now hk).mono (ℱ.le k) le_rfl
  have hx := (h.state (k + 1) hk).mono (ℱ.le (k + 1)) le_rfl
  have hm := hZ'.prodMk hx
  have hi2 : Integrable g ((P.restrict A).map (fun ω => (((u k ω, u (k + 1) ω), x k ω), x (k + 1) ω))) :=
    (integrable_map_measure hg.aestronglyMeasurable hm.aemeasurable).2 hi.integrableOn
  rw [← integral_map (f := g) hm.aemeasurable hg.aestronglyMeasurable, h.map_step hk hA, Measure.integral_compProd (h.map_step hk hA ▸ hi2),
    integral_map hZ'.aemeasurable (hg.integral_kernel_prod_right' (κ := κ)).aestronglyMeasurable]

/-- **What no step changes on average is the same at the end.** `v u x` is the value of the state `x` at the clocks `u`: its mean is kept by every allowed step, and the mean of `f`
after the last step, to the fixed clocks `e`, is `v`. Then, on every event known at the start, the mean of `f` at the end is that of `v` at the start, however the clocks
were chosen. -/
theorem integral_eq [IsFiniteMeasure P] [IsMarkovKernel κ] (htrans : ∀ a b c, adm a b → adm b c → adm a c) {m : ℕ} (hn : n = m + 1) {e : C} (he : ∀ᵐ ω ∂P, u n ω = e)
    {f : X → F} {v : C → X → F} (hf : StronglyMeasurable f) (hv : StronglyMeasurable fun z : C × X => v z.1 z.2)
    (hlast : ∀ a y, adm a e → ∫ z, f z ∂κ ((a, e), y) = v a y) (hstep : ∀ a b y, adm a b → adm b e → ∫ z, v b z ∂κ ((a, b), y) = v a y)
    (hfi : Integrable (fun ω => f (x n ω)) P) (hvi : ∀ k ≤ m, Integrable (fun ω => v (u k ω) (x k ω)) P) {A : Set Ω} (hA : MeasurableSet[ℱ 0] A) :
    ∫ ω in A, f (x n ω) ∂P = ∫ ω in A, v (u 0 ω) (x 0 ω) ∂P := by
  subst hn
  have hadm : ∀ j ≤ m, ∀ᵐ ω ∂P, adm (u (m - j) ω) e := by
    intro j
    induction j with
    | zero => intro _; filter_upwards [h.allowed m (Nat.lt_succ_self m), he] with ω h1 h2; rw [Nat.sub_zero, ← h2]; exact h1
    | succ j ih =>
      intro hj
      filter_upwards [ih (by omega), h.allowed (m - (j + 1)) (by omega)] with ω h1 h2
      rw [show m - (j + 1) + 1 = m - j by omega] at h2
      exact htrans _ _ _ h2 h1
  have hadm' : ∀ k ≤ m, ∀ᵐ ω ∂P, adm (u k ω) e := fun k hk => by
    have := hadm (m - k) (by omega)
    rwa [show m - (m - k) = k by omega] at this
  have key : ∀ k ≤ m, ∫ ω in A, v (u k ω) (x k ω) ∂P = ∫ ω in A, v (u 0 ω) (x 0 ω) ∂P := by
    intro k
    induction k with
    | zero => intro _; rfl
    | succ k ih =>
      intro hk
      rw [← ih (by omega)]
      have := h.integral_step (k := k) (by omega) (ℱ.mono (Nat.zero_le k) _ hA) (g := fun z => v z.1.1.2 z.2)
        (hv.comp_measurable (by fun_prop : Measurable fun z : ((C × C) × X) × X => (z.1.1.2, z.2))) (hvi (k + 1) hk)
      refine this.trans (integral_congr_ae (ae_restrict_of_ae ?_))
      filter_upwards [h.allowed k (by omega), hadm' (k + 1) hk] with ω h1 h2
      exact hstep _ _ _ h1 h2
  rw [← key m le_rfl]
  have := h.integral_step (k := m) (Nat.lt_succ_self m) (ℱ.mono (Nat.zero_le m) _ hA) (g := fun z => f z.2) (hf.comp_measurable measurable_snd) hfi
  refine this.trans (integral_congr_ae (ae_restrict_of_ae ?_))
  filter_upwards [hadm' m le_rfl, he] with ω h1 h2
  rw [h2]
  exact hlast _ _ h1

/-- `integral_eq` as a conditional expectation. -/
theorem condExp_eq [CompleteSpace F] [IsFiniteMeasure P] [IsMarkovKernel κ] (htrans : ∀ a b c, adm a b → adm b c → adm a c) {m : ℕ} (hn : n = m + 1) {e : C}
    (he : ∀ᵐ ω ∂P, u n ω = e) {f : X → F} {v : C → X → F} (hf : StronglyMeasurable f) (hv : StronglyMeasurable fun z : C × X => v z.1 z.2)
    (hlast : ∀ a y, adm a e → ∫ z, f z ∂κ ((a, e), y) = v a y) (hstep : ∀ a b y, adm a b → adm b e → ∫ z, v b z ∂κ ((a, b), y) = v a y)
    (hfi : Integrable (fun ω => f (x n ω)) P) (hvi : ∀ k ≤ m, Integrable (fun ω => v (u k ω) (x k ω)) P) :
    P[fun ω => f (x n ω) | ℱ 0] =ᵐ[P] fun ω => v (u 0 ω) (x 0 ω) := by
  have hm0 : StronglyMeasurable[ℱ 0] fun ω => v (u 0 ω) (x 0 ω) :=
    hv.comp_measurable ((h.clock 0 (Nat.zero_le n)).prodMk (h.state 0 (Nat.zero_le n)))
  exact (ae_eq_condExp_of_forall_setIntegral_eq (ℱ.le 0) hfi (fun A _ _ => (hvi 0 (Nat.zero_le m)).integrableOn)
    (fun A hA _ => (h.integral_eq htrans hn he hf hv hlast hstep hfi hvi hA).symm) hm0.aestronglyMeasurable).symm

/-- **Exact steps may be chosen with feedback.** If exact steps compose, so that their law does not depend on the path, then the end has the exact law given everything known
at the start, however the clocks were chosen. -/
theorem law_end [IsFiniteMeasure P] [IsMarkovKernel κ] (htrans : ∀ a b c, adm a b → adm b c → adm a c) {m : ℕ} (hn : n = m + 1) {e : C} (he : ∀ᵐ ω ∂P, u n ω = e)
    (hcomp : ∀ a b y s, adm a b → adm b e → MeasurableSet s → ∫⁻ z, κ ((b, e), z) s ∂κ ((a, b), y) = κ ((a, e), y) s)
    {A : Set Ω} (hA : MeasurableSet[ℱ 0] A) {s : Set X} (hs : MeasurableSet s) :
    P (A ∩ x n ⁻¹' s) = ∫⁻ ω in A, κ ((u 0 ω, e), x 0 ω) s ∂P := by
  have hx : Measurable (x n) := (h.state n le_rfl).mono (ℱ.le n) le_rfl
  have hκ : Measurable fun z => (κ z).real s := (κ.measurable_coe hs).ennreal_toReal
  have hb : ∀ z, ‖(κ z).real s‖ ≤ 1 := fun z => by rw [Real.norm_of_nonneg measureReal_nonneg]; exact measureReal_le_one
  have hu : ∀ k ≤ m, Measurable fun ω => ((u k ω, e), x k ω) := fun k hk =>
    (((h.clock k (by omega)).mono (ℱ.le k) le_rfl).prodMk measurable_const).prodMk ((h.state k (by omega)).mono (ℱ.le k) le_rfl)
  have hind : Measurable (s.indicator (1 : X → ℝ)) := measurable_one.indicator hs
  have key := h.integral_eq htrans hn he (f := s.indicator (1 : X → ℝ)) (v := fun a y => (κ ((a, e), y)).real s) hind.stronglyMeasurable
    (hκ.comp (by fun_prop : Measurable fun z : C × X => ((z.1, e), z.2))).stronglyMeasurable (fun a y _ => integral_indicator_one hs)
    (fun a b y h1 h2 => by
      rw [Measure.real, ← hcomp a b y s h1 h2 hs]
      exact integral_toReal ((κ.measurable_coe hs).comp (by fun_prop : Measurable fun z : X => ((b, e), z))).aemeasurable (.of_forall fun z => measure_lt_top _ _))
    (Integrable.of_bound (hind.comp hx).aestronglyMeasurable 1 (.of_forall fun ω => by
      by_cases hω : x n ω ∈ s <;> simp [hω]))
    (fun k hk => Integrable.of_bound (hκ.comp (hu k hk)).aestronglyMeasurable 1 (.of_forall fun ω => hb _)) hA
  have e1 : ∫ ω in A, s.indicator (1 : X → ℝ) (x n ω) ∂P = (P (A ∩ x n ⁻¹' s)).toReal := by
    have : (fun ω => s.indicator (1 : X → ℝ) (x n ω)) = (x n ⁻¹' s).indicator 1 := by ext ω; rfl
    rw [this, integral_indicator_one (hx hs), Measure.real, Measure.restrict_apply (hx hs), Set.inter_comm]
  have e2 : ∫ ω in A, (κ ((u 0 ω, e), x 0 ω)).real s ∂P = (∫⁻ ω in A, κ ((u 0 ω, e), x 0 ω) s ∂P).toReal :=
    integral_toReal ((κ.measurable_coe hs).comp (hu 0 (Nat.zero_le m))).aemeasurable (.of_forall fun ω => measure_lt_top _ _)
  rw [e1, e2] at key
  refine (ENNReal.toReal_eq_toReal_iff' (measure_ne_top _ _) (ne_top_of_le_ne_top (measure_ne_top (P.restrict A) Set.univ) ?_)).1 key
  calc _ ≤ ∫⁻ _ in A, 1 ∂P := lintegral_mono fun ω => prob_le_one
    _ = _ := by simp

end IsRun

end Run

end Lenticulum
