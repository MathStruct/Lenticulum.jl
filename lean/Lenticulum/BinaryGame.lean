import Lenticulum.LocalGradients

/-!
# Two games for which Definition 29 is not the gradient

`vault/Research Questions/RQ-003 When Local Gradients Are Exact.md`. The binary example of `LocalGradients` as two games: the first emits
`y` with `P(y = true) = 3/4`, the second `z` with `P(z = true | y = true) = σ t` and `P(z = true | y = false) = 1/2`, observed at
`z = true`. Both inversions are Bayes' rule for every `t`.

* `binaryGames_exact`: they are.
* `frozen_eq`, `binaryGames_localGradient`: at `t = 0`, where `σ` has the value `1/2` and the slope `1/4`, the frozen local
  gradient is `-3/8`, and AutoBayes' Definition 29 gives `-3/8 + 3/32 log 3`.
* `binaryGames_not_gradient`: so Definition 29 is not the gradient of the negative log-evidence, although all inversions are exact.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal

namespace Lenticulum

/-- The inversion is Bayes' rule if it is so for every pair of values. -/
theorem isExactAt_of_real {X Y A : Type} [Fintype X] [MeasurableSpace X] [MeasurableSingletonClass X]
    [Fintype Y] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Fintype A] [MeasurableSpace A] [MeasurableSingletonClass A]
    {m : Kernel X (A × Y)} [IsMarkovKernel m] {r : ProbabilityMeasure X → Kernel Y (X × A)} [∀ π, IsMarkovKernel (r π)]
    {π : ProbabilityMeasure X}
    (h : ∀ y q, ((likelihoodGame m r).push π : Measure Y).real {y} * (r π y).real {q} =
      (π : Measure X).real {q.1} * (m q.1).real {(q.2, y)}) : (likelihoodGame m r).IsExactAt π := by
  change ((likelihoodGame m r).push π : Measure Y) ⊗ₘ r π = ((π : Measure X) ⊗ₘ m).map fun p => (p.2.2, p.1, p.2.1)
  refine Measure.ext_of_singleton fun ⟨y, q⟩ => ?_
  have h2 : (fun p : X × A × Y => (p.2.2, p.1, p.2.1)) ⁻¹' {(y, q)} = {q.1} ×ˢ {(q.2, y)} := by
    ext ⟨x, a, y'⟩; obtain ⟨x', a'⟩ := q
    simp; tauto
  have e1 := Measure.compProd_apply_prod (μ := ((likelihoodGame m r).push π : Measure Y)) (κ := r π)
    (measurableSet_singleton y) (measurableSet_singleton q)
  have e2 := Measure.compProd_apply_prod (μ := (π : Measure X)) (κ := m)
    (measurableSet_singleton q.1) (measurableSet_singleton (q.2, y))
  rw [lintegral_singleton] at e1 e2
  rw [Measure.map_apply (by fun_prop) (measurableSet_singleton _), h2, e2, ← Set.singleton_prod_singleton, e1]
  have h3 := h y q
  simp only [Measure.real, ← ENNReal.toReal_mul] at h3
  rw [mul_comm, (ENNReal.toReal_eq_toReal_iff' (ENNReal.mul_ne_top (measure_ne_top _ _) (measure_ne_top _ _))
    (ENNReal.mul_ne_top (measure_ne_top _ _) (measure_ne_top _ _))).1 h3, mul_comm]

namespace BinaryGame

/-- The law on two values with the probability `p` of the first. -/
noncomputable def coin {W : Type} [MeasurableSpace W] (p : Set.Icc (0 : ℝ) 1) (a b : W) : Measure W :=
  ENNReal.ofReal p • Measure.dirac a + ENNReal.ofReal (1 - p) • Measure.dirac b

instance {W : Type} [MeasurableSpace W] (p : Set.Icc (0 : ℝ) 1) (a b : W) : IsProbabilityMeasure (coin p a b) := ⟨by
  simp only [coin, add_apply, smul_apply, measure_univ, smul_eq_mul, mul_one]
  rw [← ENNReal.ofReal_add p.2.1 (sub_nonneg.2 p.2.2), add_sub_cancel, ENNReal.ofReal_one]⟩

theorem coin_real {W : Type} [MeasurableSpace W] [MeasurableSingletonClass W] [DecidableEq W] (p : Set.Icc (0 : ℝ) 1)
    (a b w : W) : (coin p a b).real {w} = (if a = w then (p : ℝ) else 0) + if b = w then 1 - (p : ℝ) else 0 := by
  have h1 : (0 : ℝ) ≤ 1 - p := sub_nonneg.2 p.2.2
  have h0 : (0 : ℝ) ≤ p := p.2.1
  rw [Measure.real, coin, add_apply, smul_apply, smul_apply,
    Measure.dirac_apply' _ (measurableSet_singleton w), Measure.dirac_apply' _ (measurableSet_singleton w)]
  by_cases ha : a = w <;> by_cases hb : b = w <;>
    simp [ha, hb, ENNReal.toReal_add, h0, h1]

/-- The first model: `y = true` with probability `3/4`. -/
noncomputable def first : Kernel Unit (Unit × Bool) := Kernel.const _ (coin ⟨3 / 4, by norm_num⟩ ((), true) ((), false))

instance : IsMarkovKernel first := by unfold first; infer_instance

/-- Its inversion; there is nothing to infer. -/
noncomputable def firstInv (_ : ProbabilityMeasure Unit) : Kernel Bool (Unit × Unit) := Kernel.const _ (Measure.dirac ((), ()))

instance (π : ProbabilityMeasure Unit) : IsMarkovKernel (firstInv π) := by unfold firstInv; infer_instance

/-- The probability of `z = true` given `y`. -/
noncomputable def success (p : Set.Icc (0 : ℝ) 1) (y : Bool) : Set.Icc (0 : ℝ) 1 := if y then p else ⟨1 / 2, by norm_num⟩

/-- The second model. -/
noncomputable def second (p : Set.Icc (0 : ℝ) 1) : Kernel Bool (Unit × Bool) :=
  Kernel.ofFunOfCountable fun y => coin (success p y) ((), true) ((), false)

instance (p : Set.Icc (0 : ℝ) 1) : IsMarkovKernel (second p) := ⟨fun y => by
  change IsProbabilityMeasure (coin (success p y) ((), true) ((), false)); infer_instance⟩

/-- The probability of `z`, and that of `y = true` given `z`. -/
noncomputable def evidence (p : ℝ) (z : Bool) : ℝ := 3 / 4 * (if z then p else 1 - p) + 1 / 8

/-- The probability of `y = true` given `z`. -/
noncomputable def posterior (p : Set.Icc (0 : ℝ) 1) (z : Bool) : Set.Icc (0 : ℝ) 1 :=
  ⟨3 / 4 * (if z then (p : ℝ) else 1 - p) / evidence p z, by
    have h : (0 : ℝ) ≤ if z then (p : ℝ) else 1 - p := by split_ifs; exacts [p.2.1, sub_nonneg.2 p.2.2]
    have h1 : 0 < evidence p z := by unfold evidence; linarith
    exact ⟨div_nonneg (by linarith) h1.le, (div_le_one h1).2 (by unfold evidence; linarith)⟩⟩

/-- The inversion of the second model for the prior that the first one gives it. -/
noncomputable def secondInv (p : Set.Icc (0 : ℝ) 1) (_ : ProbabilityMeasure Bool) : Kernel Bool (Bool × Unit) :=
  Kernel.ofFunOfCountable fun z => coin (posterior p z) (true, ()) (false, ())

instance (p : Set.Icc (0 : ℝ) 1) (ν : ProbabilityMeasure Bool) : IsMarkovKernel (secondInv p ν) := ⟨fun z => by
  change IsProbabilityMeasure (coin (posterior p z) (true, ()) (false, ())); infer_instance⟩

/-- The prior that the first game gives the second. -/
noncomputable def mid : ProbabilityMeasure Bool := (likelihoodGame first firstInv).push pointLaw

theorem point_real (x : Unit) : (pointLaw : Measure Unit).real {x} = 1 := by
  change (Measure.dirac ()).real {x} = 1
  simp [Measure.real]

theorem first_real (x a : Unit) (y : Bool) : (first x).real {(a, y)} = if y then 3 / 4 else 1 / 4 := by
  change (coin _ _ _).real _ = _
  rw [coin_real]; cases y <;> norm_num

theorem second_real (p : Set.Icc (0 : ℝ) 1) (y : Bool) (b : Unit) (z : Bool) :
    (second p y).real {(b, z)} = if z then (success p y : ℝ) else 1 - success p y := by
  change (coin _ _ _).real _ = _
  rw [coin_real]; cases z <;> simp

theorem secondInv_real (p : Set.Icc (0 : ℝ) 1) (ν : ProbabilityMeasure Bool) (z y : Bool) (b : Unit) :
    (secondInv p ν z).real {(y, b)} = if y then (posterior p z : ℝ) else 1 - posterior p z := by
  change (coin _ _ _).real _ = _
  rw [coin_real]; cases y <;> simp

theorem mid_real (y : Bool) : (mid : Measure Bool).real {y} = if y then 3 / 4 else 1 / 4 := by
  rw [mid, real_push, Fintype.sum_prod_type]
  simp only [point_real, first_real, one_mul, Finset.univ_unique, Finset.sum_singleton]

/-- **Both inversions are Bayes' rule**, whatever the parameter of the second model. -/
theorem binaryGames_exact (p : Set.Icc (0 : ℝ) 1) : (likelihoodGame first firstInv).IsExactAt pointLaw ∧
    (likelihoodGame (second p) (secondInv p)).IsExactAt mid := by
  constructor
  · refine isExactAt_of_real fun y q => ?_
    have h : (firstInv pointLaw y).real {q} = 1 := by
      change (Measure.dirac ((), ())).real {q} = 1
      simp [Measure.real]
    rw [h, mul_one, point_real, one_mul, first_real]
    exact mid_real y
  · refine isExactAt_of_real fun z ⟨y, b⟩ => ?_
    have h : (0 : ℝ) ≤ if z then (p : ℝ) else 1 - p := by split_ifs; exacts [p.2.1, sub_nonneg.2 p.2.2]
    have h1 : evidence p z ≠ 0 := by unfold evidence; linarith
    have h2 : ((likelihoodGame (second p) (secondInv p)).push mid : Measure Bool).real {z} = evidence p z := by
      rw [real_push, Fintype.sum_prod_type]
      simp only [Fintype.sum_bool, Finset.univ_unique, Finset.sum_singleton, mid_real, second_real, success, evidence]
      cases z <;> norm_num
    rw [h2, secondInv_real, mid_real, second_real]
    have h3 : evidence p z * posterior p z = 3 / 4 * if z then (p : ℝ) else 1 - p := mul_div_cancel₀ _ h1
    cases y
    · simp only [Bool.false_eq_true, ↓reduceIte, success]
      rw [mul_sub, h3, evidence]
      cases z <;> norm_num
    · simp only [↓reduceIte, success]
      exact h3

section Gradients

variable {σ : ℝ → Set.Icc (0 : ℝ) 1}

theorem hasDerivAt_posterior (h0 : (σ 0 : ℝ) = 1 / 2) (h1 : HasDerivAt (fun t => (σ t : ℝ)) (1 / 4) 0) :
    HasDerivAt (fun t => (posterior (σ t) true : ℝ)) (3 / 32) 0 := by
  have h2 : HasDerivAt (fun t => evidence (σ t) true) (3 / 4 * (1 / 4)) 0 := by
    simpa [evidence] using (h1.const_mul (3 / 4)).add_const (1 / 8 : ℝ)
  have h3 : evidence (σ 0) true = 1 / 2 := by simp [evidence, h0]; norm_num
  have h4 := (h1.const_mul (3 / 4)).div h2 (by rw [h3]; norm_num)
  have h5 : (fun t => (posterior (σ t) true : ℝ)) = (fun t => 3 / 4 * (σ t : ℝ)) / fun t => evidence (σ t) true := by
    ext t; simp [posterior]
  rw [h5]
  exact h4.congr_deriv (by rw [h3, h0]; norm_num)

theorem priorTerm_eq (h0 : (σ 0 : ℝ) = 1 / 2) (h1 : HasDerivAt (fun t => (σ t : ℝ)) (1 / 4) 0) :
    priorTerm (fun _ => first) (fun _ => firstInv) (fun t => secondInv (σ t)) pointLaw true (0 : ℝ) 1 =
      3 / 32 * Real.log 3 := by
  have h2 := hasDerivAt_posterior h0 h1
  have h3 : ∀ y : Bool, fderiv ℝ (fun t => (secondInv (σ t) mid true).real {(y, ())}) 0 1 =
      if y then 3 / 32 else -(3 / 32) := fun y => by
    simp only [secondInv_real]
    rw [fderiv_apply_one_eq_deriv]
    cases y
    · simpa using (h2.const_sub 1).deriv
    · simpa using h2.deriv
  have h4 : Real.log (3 / 4) - Real.log (1 / 4) = Real.log 3 := by
    rw [← Real.log_div (by norm_num) (by norm_num)]; norm_num
  change ((∑ yb : Bool × Unit, _ • ∑ q : Unit × Unit, _ • fderiv ℝ (fun _ : ℝ => _) 0) +
    ∑ yb : Bool × Unit, Real.log ((mid : Measure Bool).real {yb.1}) •
      fderiv ℝ (fun t => (secondInv (σ t) mid true).real {yb}) 0 : ℝ →L[ℝ] ℝ) 1 = _
  simp only [fderiv_fun_const, smul_zero, Finset.sum_const_zero, zero_add]
  rw [Fintype.sum_prod_type]
  simp only [Fintype.sum_bool, Finset.univ_unique, Finset.sum_singleton, mid_real, add_apply, smul_apply, smul_eq_mul]
  change Real.log _ * fderiv ℝ (fun t => (secondInv (σ t) mid true).real {(true, ())}) 0 1 +
    Real.log _ * fderiv ℝ (fun t => (secondInv (σ t) mid true).real {(false, ())}) 0 1 = _
  rw [h3, h3, ← h4]
  simp only [↓reduceIte, Bool.false_eq_true]
  ring

theorem second_pos (h0 : (σ 0 : ℝ) = 1 / 2) (y : Bool) (b : Unit) : 0 < (second (σ 0) y).real {(b, true)} := by
  rw [second_real]; cases y <;> simp [success, h0]

theorem first_pos (x : Unit) (ay : Unit × Bool) : 0 < (first x).real {ay} := by
  obtain ⟨a, y⟩ := ay
  rw [first_real]; split_ifs <;> norm_num

theorem point_pos (x : Unit) : 0 < (pointLaw : Measure Unit).real {x} := by rw [point_real]; exact one_pos

theorem differentiableAt_second (h1 : HasDerivAt (fun t => (σ t : ℝ)) (1 / 4) 0) (y : Bool) (b : Unit) :
    DifferentiableAt ℝ (fun t => (second (σ t) y).real {(b, true)}) (0 : ℝ) := by
  simp only [second_real, ↓reduceIte]
  cases y
  · simp [success]
  · simpa [success] using h1.differentiableAt

theorem differentiableAt_secondInv (h0 : (σ 0 : ℝ) = 1 / 2) (h1 : HasDerivAt (fun t => (σ t : ℝ)) (1 / 4) 0)
    (ν : ProbabilityMeasure Bool) (yb : Bool × Unit) :
    DifferentiableAt ℝ (fun t => (secondInv (σ t) ν true).real {yb}) (0 : ℝ) := by
  obtain ⟨y, b⟩ := yb
  simp only [secondInv_real]
  have h2 := (hasDerivAt_posterior h0 h1).differentiableAt
  cases y
  · simpa using h2.const_sub 1
  · simpa using h2

theorem evidence_eq (t : ℝ) :
    compositeEvidence pointLaw first (second (σ t)) true = binaryEvidence (fun t => (σ t : ℝ)) t := by
  rw [compositeEvidence, Fintype.sum_prod_type, Fintype.sum_prod_type]
  simp only [jointProb, Fintype.sum_bool, Fintype.sum_prod_type, Finset.univ_unique, Finset.sum_singleton, point_real, first_real,
    second_real, success, binaryEvidence, one_mul, ↓reduceIte, Bool.false_eq_true]
  norm_num

/-- The frozen local gradient is the gradient of the negative log-evidence. -/
theorem hasFDerivAt_frozen (h0 : (σ 0 : ℝ) = 1 / 2) (h1 : HasDerivAt (fun t => (σ t : ℝ)) (1 / 4) 0) :
    HasFDerivAt (fun t => -Real.log (compositeEvidence pointLaw first (second (σ t)) true))
      (frozenLocalGradient (fun _ => first) (fun t => second (σ t)) (fun _ => firstInv) (fun t => secondInv (σ t)) pointLaw true (0 : ℝ)) 0 :=
  hasFDerivAt_neg_log_evidence (m := fun _ : ℝ => first) (n := fun t => second (σ t)) (r := fun _ => firstInv)
    (s := fun t => secondInv (σ t)) (z := true) point_pos first_pos (second_pos h0) (fun _ _ => differentiableAt_const _)
    (differentiableAt_second h1) (binaryGames_exact (σ 0)).1 (binaryGames_exact (σ 0)).2

/-- It is `-3/8`. -/
theorem frozen_eq (h0 : (σ 0 : ℝ) = 1 / 2) (h1 : HasDerivAt (fun t => (σ t : ℝ)) (1 / 4) 0) :
    frozenLocalGradient (fun _ => first) (fun t => second (σ t)) (fun _ => firstInv) (fun t => secondInv (σ t)) pointLaw true (0 : ℝ) 1 = -(3 / 8) := by
  have h2 := (hasFDerivAt_frozen h0 h1).hasDerivAt
  simp only [evidence_eq] at h2
  exact h2.unique (binary_composite (σ := fun t => (σ t : ℝ)) h0 h1)

theorem local_eq (h0 : (σ 0 : ℝ) = 1 / 2) (h1 : HasDerivAt (fun t => (σ t : ℝ)) (1 / 4) 0) :
    localGradient (fun _ => first) (fun t => second (σ t)) (fun _ => firstInv) (fun t => secondInv (σ t)) pointLaw true (0 : ℝ) =
      frozenLocalGradient (fun _ => first) (fun t => second (σ t)) (fun _ => firstInv) (fun t => secondInv (σ t)) pointLaw true (0 : ℝ) +
        priorTerm (fun _ => first) (fun _ => firstInv) (fun t => secondInv (σ t)) pointLaw true (0 : ℝ) :=
  localGradient_eq_of_exact (m := fun _ : ℝ => first) (n := fun t => second (σ t)) (r := fun _ => firstInv)
    (s := fun t => secondInv (σ t)) (z := true) point_pos first_pos (second_pos h0) (fun _ _ => differentiableAt_const _)
    (differentiableAt_second h1) (fun _ _ => differentiableAt_const _) (differentiableAt_secondInv h0 h1 _)
    (binaryGames_exact (σ 0)).1 (binaryGames_exact (σ 0)).2

/-- **Definition 29 gives another number**: `-3/8 + 3/32 log 3`. -/
theorem binaryGames_localGradient (h0 : (σ 0 : ℝ) = 1 / 2) (h1 : HasDerivAt (fun t => (σ t : ℝ)) (1 / 4) 0) :
    localGradient (fun _ => first) (fun t => second (σ t)) (fun _ => firstInv) (fun t => secondInv (σ t)) pointLaw true (0 : ℝ) 1 = -(3 / 8) + 3 / 32 * Real.log 3 := by
  rw [local_eq h0 h1, add_apply, frozen_eq h0 h1, priorTerm_eq h0 h1]

/-- **Exact inversions do not make Definition 29 exact.** -/
theorem binaryGames_not_gradient (h0 : (σ 0 : ℝ) = 1 / 2) (h1 : HasDerivAt (fun t => (σ t : ℝ)) (1 / 4) 0) :
    ¬HasFDerivAt (fun t => -Real.log (compositeEvidence pointLaw first (second (σ t)) true))
      (localGradient (fun _ => first) (fun t => second (σ t)) (fun _ => firstInv) (fun t => secondInv (σ t)) pointLaw true (0 : ℝ)) 0 := fun h => by
  have h4 := binaryGames_localGradient h0 h1
  rw [h.unique (hasFDerivAt_frozen h0 h1), frozen_eq h0 h1] at h4
  linarith [Real.log_pos (by norm_num : (1 : ℝ) < 3)]

end Gradients

end BinaryGame

end Lenticulum
