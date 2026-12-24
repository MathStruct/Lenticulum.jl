import Lenticulum.DiffusionGame

/-!
# When local gradients are exact

`vault/Research Questions/RQ-003 When Local Gradients Are Exact.md`, for finite discrete games. AutoBayes
(arXiv:2503.18608, Definition 29) composes the gradients of two games `c : X → Y` and `d : Y → Z` locally: the
upstream gradient is averaged over the downstream inversion, and the downstream prior `c_*π` is held fixed.

**The operator here is not Definition 29.** `frozenLocalGradient` is Lenticulum's convention: it also holds each
game's **own** inversion fixed when that game's loss is differentiated. Definition 29 differentiates the loss
`F c(π, y; θ)`, in which the inversion may depend on `θ`. The two differ, and exact inversions are not enough for
Definition 29: `binary_composite` and `binary_downstream` give an example.

* `hasFDerivAt_loss_of_exact`: **if both inversions are exact at the parameter, nothing is lost**: the
  frozen local gradient is the gradient of the composite free energy.
* `hasFDerivAt_loss_of_eventually_exact`: the same if they are exact at every nearby parameter, without
  asking that they depend differentiably on it.
* `localGradient` is Definition 29. `localGradient_eq_of_exact`, `hasFDerivAt_neg_log_evidence_localGradient_iff`: with exact
  inversions it differs from the gradient by the change of the mean log-priors (`priorTerm`), so it is exact if and only
  if this is zero, as for uniform priors or inversions without parameters.
* `hasFDerivAt_neg_log_evidence`: and it is the gradient of `-log p(z)` (Fisher's identity).
* `hasFDerivAt_loss`: for any inversions with positive probabilities, the dropped term is
  `∑ (log q - log p) dq`, for the composite inversion `q` and the joint probability `p`.

`t` is the parameter of both games; for separate parameters `θ`, `φ` take `t = (θ, φ)`. All probabilities of
the models have to be positive, so deterministic models are not covered.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal

namespace Lenticulum

/-! ### Finite sums -/

section Finite

variable {W P : Type*} [Fintype W] [NormedAddCommGroup P] [NormedSpace ℝ P]

/-- `∑ q (log q - log p)`, for a law `q` and an unnormalised `p`. -/
noncomputable def finiteFreeEnergy (q p : W → ℝ) : ℝ := ∑ w, q w * (Real.log (q w) - Real.log (p w))

variable {q p : P → W → ℝ} {q' p' : W → P →L[ℝ] ℝ} {t₀ : P}

theorem hasFDerivAt_finiteFreeEnergy (hq : ∀ w, HasFDerivAt (fun t => q t w) (q' w) t₀)
    (hp : ∀ w, HasFDerivAt (fun t => p t w) (p' w) t₀) (hq0 : ∀ w, 0 < q t₀ w) (hp0 : ∀ w, 0 < p t₀ w)
    (h1 : ∀ t, ∑ w, q t w = 1) :
    HasFDerivAt (fun t => finiteFreeEnergy (q t) (p t))
      (∑ w, (Real.log (q t₀ w) - Real.log (p t₀ w)) • q' w + -∑ w, (q t₀ w * (p t₀ w)⁻¹) • p' w) t₀ := by
  have hs : ∑ w, q' w = 0 :=
    (HasFDerivAt.fun_sum fun w (_ : w ∈ Finset.univ) => hq w).unique
      ((hasFDerivAt_const (1 : ℝ) t₀).congr_of_eventuallyEq (.of_forall h1))
  have h := HasFDerivAt.fun_sum fun w (_ : w ∈ Finset.univ) =>
    (hq w).mul (((hq w).log (hq0 w).ne').sub ((hp w).log (hp0 w).ne'))
  refine h.congr_fderiv ?_
  rw [← sub_eq_zero, ← hs, ← Finset.sum_neg_distrib, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun w _ => ?_
  have := (hq0 w).ne'
  ext v
  simp
  field_simp
  ring

theorem hasFDerivAt_finiteFreeEnergy_frozen (r : W → ℝ) (hp : ∀ w, HasFDerivAt (fun t => p t w) (p' w) t₀)
    (hp0 : ∀ w, 0 < p t₀ w) :
    HasFDerivAt (fun t => finiteFreeEnergy r (p t)) (-∑ w, (r w * (p t₀ w)⁻¹) • p' w) t₀ := by
  have h := HasFDerivAt.fun_sum fun w (_ : w ∈ Finset.univ) =>
    (((hp w).log (hp0 w).ne').const_sub (Real.log (r w))).const_mul (r w)
  refine h.congr_fderiv ?_
  rw [← Finset.sum_neg_distrib]
  exact Finset.sum_congr rfl fun w _ => by rw [smul_neg, smul_smul]

end Finite

/-! ### Discrete games -/

variable {X Y Z A B : Type}
  [Fintype X] [MeasurableSpace X] [MeasurableSingletonClass X]
  [Fintype Y] [MeasurableSpace Y] [MeasurableSingletonClass Y]
  [Fintype Z] [MeasurableSpace Z] [MeasurableSingletonClass Z]
  [Fintype A] [MeasurableSpace A] [MeasurableSingletonClass A]
  [Fintype B] [MeasurableSpace B] [MeasurableSingletonClass B]

/-- The inversion is Bayes' rule for this prior. `IsExact` asks it for all of them. -/
def BayesianLens.IsExactAt {X Y : Type} [MeasurableSpace X] [MeasurableSpace Y] (c : BayesianLens X Y)
    (π : ProbabilityMeasure X) : Prop :=
  (c.push π : Measure Y) ⊗ₘ c.inv π = ((π : Measure X) ⊗ₘ c.model).map fun p => (p.2.2, p.1, p.2.1)

/-- The free-energy game of a finite model `m(a, y | x)` with an inversion `r`: the energy is
`-log m(a, y | x)` and the entropy is Shannon's entropy of the inversion. The prior is not in the energy;
it comes in through `priorGame`. -/
noncomputable def likelihoodGame (m : Kernel X (A × Y)) [IsMarkovKernel m]
    (r : ProbabilityMeasure X → Kernel Y (X × A)) [∀ π, IsMarkovKernel (r π)] : Game X Y where
  Latent := A
  model := m
  inv := r
  E := ℝ
  energy p y := -Real.log ((m p.1).real {(p.2, y)})
  entropy π y := -∑ q, (r π y).real {q} * Real.log ((r π y).real {q})
  scal := id

/-- The composite `d ⋄ c ⋄ π` with the prior as a game from a point, whose energy is `-log π(x)`
(AutoBayes, Remark 24). Its loss at `z` is the free energy of the whole model. -/
noncomputable def compositeGame (π : ProbabilityMeasure X) (c : Game X Y) (d : Game Y Z) : Game Unit Z :=
  d.comp (c.comp (priorGame π fun x => -Real.log ((π : Measure X).real {x})))

/-- The only law on a point. -/
noncomputable def pointLaw : ProbabilityMeasure Unit := ⟨Measure.dirac (), inferInstance⟩

/-- **The local gradient at frozen beliefs**: each game differentiates its own loss with the inversion held at
`t₀`, and the upstream gradient is averaged over the downstream inversion. The prior of the downstream game is
held at the pushforward at `t₀`. AutoBayes, Definition 29, does not hold a game's own inversion. -/
noncomputable def frozenLocalGradient {P : Type*} [NormedAddCommGroup P] [NormedSpace ℝ P]
    (m : P → Kernel X (A × Y)) [∀ t, IsMarkovKernel (m t)] (n : P → Kernel Y (B × Z)) [∀ t, IsMarkovKernel (n t)]
    (r : P → ProbabilityMeasure X → Kernel Y (X × A)) [∀ t π, IsMarkovKernel (r t π)]
    (s : P → ProbabilityMeasure Y → Kernel Z (Y × B)) [∀ t ν, IsMarkovKernel (s t ν)]
    (π : ProbabilityMeasure X) (z : Z) (t₀ : P) : P →L[ℝ] ℝ :=
  let ν := (likelihoodGame (m t₀) (r t₀)).push π
  ∫ yb, fderiv ℝ (fun t => (likelihoodGame (m t) (fun _ => r t₀ π)).scalarLoss π yb.1) t₀ ∂s t₀ ν z +
    fderiv ℝ (fun t => (likelihoodGame (n t) (fun _ => s t₀ ν)).scalarLoss ν z) t₀

/-! ### The free energy as a finite sum -/

theorem integral_eq_sum {W : Type*} [Fintype W] [MeasurableSpace W] [MeasurableSingletonClass W]
    {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F] [CompleteSpace F]
    (μ : Measure W) [IsFiniteMeasure μ] (f : W → F) : ∫ w, f w ∂μ = ∑ w, μ.real {w} • f w :=
  integral_fintype .of_finite

theorem sum_real_singleton {W : Type*} [Fintype W] [MeasurableSpace W] [MeasurableSingletonClass W]
    (μ : Measure W) [IsProbabilityMeasure μ] : ∑ w, μ.real {w} = 1 := by
  have h := integral_eq_sum μ fun _ => (1 : ℝ)
  simp only [integral_const, probReal_univ, smul_eq_mul, mul_one] at h
  exact h.symm

omit [Fintype Y] [MeasurableSingletonClass Y] in
theorem scalarLoss_likelihoodGame (m : Kernel X (A × Y)) [IsMarkovKernel m]
    (r : ProbabilityMeasure X → Kernel Y (X × A)) [∀ π, IsMarkovKernel (r π)] (π : ProbabilityMeasure X) (y : Y) :
    (likelihoodGame m r).scalarLoss π y =
      finiteFreeEnergy (fun q => (r π y).real {q}) (fun q => (m q.1).real {(q.2, y)}) := by
  change ∫ q, -Real.log ((m q.1).real {(q.2, y)}) ∂r π y - -∑ q, (r π y).real {q} * Real.log ((r π y).real {q}) = _
  rw [integral_eq_sum, sub_neg_eq_add, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun q _ => by rw [smul_eq_mul]; ring

section Instances

variable (m : Kernel X (A × Y)) [IsMarkovKernel m] (r : ProbabilityMeasure X → Kernel Y (X × A))
  [∀ π, IsMarkovKernel (r π)]

instance : Finite (likelihoodGame m r).Latent := inferInstanceAs (Finite A)
instance : MeasurableSingletonClass (likelihoodGame m r).Latent := inferInstanceAs (MeasurableSingletonClass A)
instance (π : ProbabilityMeasure X) (Φ : X → ℝ) : Finite (priorGame π Φ).Latent := inferInstanceAs (Finite Unit)
instance (π : ProbabilityMeasure X) (Φ : X → ℝ) : MeasurableSingletonClass (priorGame π Φ).Latent :=
  inferInstanceAs (MeasurableSingletonClass Unit)
instance (d : Game Y Z) (c : Game X Y) [Finite c.Latent] [Finite d.Latent] : Finite (d.comp c).Latent :=
  inferInstanceAs (Finite (c.Latent × Y × d.Latent))
instance (d : Game Y Z) (c : Game X Y) [MeasurableSingletonClass c.Latent] [MeasurableSingletonClass d.Latent] :
    MeasurableSingletonClass (d.comp c).Latent :=
  inferInstanceAs (MeasurableSingletonClass (c.Latent × Y × d.Latent))

end Instances

/-- The composite inversion as a function: `s(y, b) r(x, a | y)`. -/
noncomputable def jointInv (r : Kernel Y (X × A)) (s : Measure (Y × B)) (w : (Y × B) × X × A) : ℝ :=
  s.real {w.1} * (r w.1.1).real {w.2}

/-- The joint probability `π(x) m(a, y | x) n(b, z | y)` of all variables and the observation `z`. -/
noncomputable def jointProb (π : ProbabilityMeasure X) (m : Kernel X (A × Y)) (n : Kernel Y (B × Z)) (z : Z)
    (w : (Y × B) × X × A) : ℝ :=
  (π : Measure X).real {w.2.1} * (m w.2.1).real {(w.2.2, w.1.1)} * (n w.1.1).real {(w.1.2, z)}

theorem sum_jointInv (r : Kernel Y (X × A)) [IsMarkovKernel r] (s : Measure (Y × B)) [IsProbabilityMeasure s] :
    ∑ w, jointInv r s w = 1 := by
  rw [Fintype.sum_prod_type]
  simp only [jointInv, ← Finset.mul_sum, sum_real_singleton, mul_one]

omit [Fintype Z] [MeasurableSingletonClass Z] in
/-- **The loss of the composite game is the free energy** `𝔼_q[log q - log p]`. -/
theorem scalarLoss_compositeGame (π : ProbabilityMeasure X) (m : Kernel X (A × Y)) [IsMarkovKernel m]
    (r : ProbabilityMeasure X → Kernel Y (X × A)) [∀ π, IsMarkovKernel (r π)]
    (n : Kernel Y (B × Z)) [IsMarkovKernel n] (s : ProbabilityMeasure Y → Kernel Z (Y × B))
    [∀ ν, IsMarkovKernel (s ν)] (z : Z) (hπ : ∀ x, 0 < (π : Measure X).real {x})
    (hm : ∀ x ay, 0 < (m x).real {ay}) (hn : ∀ y b, 0 < (n y).real {(b, z)}) :
    (compositeGame π (likelihoodGame m r) (likelihoodGame n s)).scalarLoss pointLaw z =
      finiteFreeEnergy (jointInv (r π) (s ((likelihoodGame m r).push π) z)) (jointProb π m n z) := by
  set Φ : X → ℝ := fun x => -Real.log ((π : Measure X).real {x}) with hΦ
  set ν := (likelihoodGame m r).push π
  have hpush : ((likelihoodGame m r).comp (priorGame π Φ)).push pointLaw = ν := by
    refine (BayesianLens.push_comp _ _ _).trans ?_
    rw [push_priorGame]
  have hin : ∀ y, ((likelihoodGame m r).comp (priorGame π Φ)).scalarLoss pointLaw y =
      ∑ q, (r π y).real {q} * Φ q.1 +
        finiteFreeEnergy (fun q => (r π y).real {q}) (fun q => (m q.1).real {(q.2, y)}) := fun y => by
    have h := Game.scalarLoss_comp_of_linear (likelihoodGame m r) (priorGame π Φ) pointLaw y
      (ContinuousLinearMap.id ℝ ℝ) rfl .of_finite .of_finite .of_finite .of_finite
    rw [h, push_priorGame, scalarLoss_likelihoodGame]
    congr 1
    have h1 : ∀ x, (priorGame π Φ).scalarLoss pointLaw x = Φ x := fun x => by
      change ∫ _, Φ x ∂(Measure.dirac ((), ())) - 0 = Φ x
      simp
    simp only [h1]
    exact integral_eq_sum (r π y) fun q => Φ q.1
  have hout := Game.scalarLoss_comp_of_linear (likelihoodGame n s) ((likelihoodGame m r).comp (priorGame π Φ))
      pointLaw z (ContinuousLinearMap.fst ℝ ℝ ℝ + ContinuousLinearMap.snd ℝ ℝ ℝ) rfl
      .of_finite .of_finite .of_finite .of_finite
  refine hout.trans ?_
  rw [hpush, scalarLoss_likelihoodGame]
  simp only [hin]
  have h2 : ∫ yb : Y × B, (∑ q, (r π yb.1).real {q} * Φ q.1 +
        finiteFreeEnergy (fun q => (r π yb.1).real {q}) (fun q => (m q.1).real {(q.2, yb.1)})) ∂s ν z =
      ∑ yb, (s ν z).real {yb} • (∑ q, (r π yb.1).real {q} * Φ q.1 +
        finiteFreeEnergy (fun q => (r π yb.1).real {q}) (fun q => (m q.1).real {(q.2, yb.1)})) :=
    integral_eq_sum (s ν z) _
  refine (congrArg (· + _) h2).trans ?_
  unfold finiteFreeEnergy
  rw [Fintype.sum_prod_type (f := fun w : (Y × B) × X × A => _), ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun yb _ => ?_
  have h1 := sum_real_singleton (r π yb.1)
  have h3 : (s ν z).real {yb} * (Real.log ((s ν z).real {yb}) - Real.log ((n yb.1).real {(yb.2, z)})) =
      ∑ q, (s ν z).real {yb} * ((r π yb.1).real {q} *
        (Real.log ((s ν z).real {yb}) - Real.log ((n yb.1).real {(yb.2, z)}))) := by
    rw [← Finset.mul_sum, ← Finset.sum_mul, h1, one_mul]
  rw [h3, ← Finset.sum_add_distrib, smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun q _ => ?_
  simp only [jointInv, jointProb]
  rw [Real.log_mul (mul_pos (hπ _) (hm _ _)).ne' (hn _ _).ne', Real.log_mul (hπ _).ne' (hm _ _).ne']
  rcases eq_or_ne ((s ν z).real {yb}) 0 with h | h
  · simp [h]
  rcases eq_or_ne ((r π yb.1).real {q}) 0 with h' | h'
  · simp [h']
  rw [Real.log_mul h h']
  simp only [hΦ]
  ring

/-! ### Exact inversions -/

theorem real_push (m : Kernel X (A × Y)) [IsMarkovKernel m] (r : ProbabilityMeasure X → Kernel Y (X × A))
    [∀ π, IsMarkovKernel (r π)] (π : ProbabilityMeasure X) (y : Y) :
    ((likelihoodGame m r).push π : Measure Y).real {y} =
      ∑ q : X × A, (π : Measure X).real {q.1} * (m q.1).real {(q.2, y)} := by
  classical
  have h := BayesianLens.lintegral_push (likelihoodGame m r).toBayesianLens π
    (f := Set.indicator {y} 1) (measurable_one.indicator (measurableSet_singleton y))
  rw [lintegral_indicator_one (measurableSet_singleton y), lintegral_fintype] at h
  have h1 : ∀ x, ∫⁻ q : A × Y, Set.indicator {y} (1 : Y → ℝ≥0∞) q.2 ∂m x = ∑ a, m x {(a, y)} := fun x => by
    rw [lintegral_fintype, Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.sum_eq_single y] <;> simp +contextual
  have h2 : ((likelihoodGame m r).push π : Measure Y) {y} = ∑ q : X × A, (π : Measure X) {q.1} * m q.1 {(q.2, y)} := by
    refine h.trans ?_
    rw [Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun x _ => ?_
    refine (congrArg (· * _) (h1 x)).trans ?_
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun a _ => mul_comm _ _
  rw [Measure.real, h2, ENNReal.toReal_sum fun q _ => ENNReal.mul_ne_top (measure_ne_top _ _) (measure_ne_top _ _)]
  exact Finset.sum_congr rfl fun q _ => ENNReal.toReal_mul

/-- Bayes' rule for a finite game: `p(y) r(x, a | y) = π(x) m(a, y | x)`. -/
theorem real_push_mul_inv {m : Kernel X (A × Y)} [IsMarkovKernel m]
    {r : ProbabilityMeasure X → Kernel Y (X × A)} [∀ π, IsMarkovKernel (r π)] {π : ProbabilityMeasure X}
    (h : (likelihoodGame m r).IsExactAt π) (y : Y) (q : X × A) :
    ((likelihoodGame m r).push π : Measure Y).real {y} * (r π y).real {q} =
      (π : Measure X).real {q.1} * (m q.1).real {(q.2, y)} := by
  have h1 := congrArg (fun M : Measure (Y × X × A) => M ({y} ×ˢ {q})) h
  have h2 : (fun p : X × A × Y => (p.2.2, p.1, p.2.1)) ⁻¹' ({y} ×ˢ {q}) = {q.1} ×ˢ {(q.2, y)} := by
    ext ⟨x, a, y'⟩; obtain ⟨x', a'⟩ := q
    simp; tauto
  have h3 : ((likelihoodGame m r).push π : Measure Y) {y} * r π y {q} = (π : Measure X) {q.1} * m q.1 {(q.2, y)} := by
    have e1 := Measure.compProd_apply_prod (μ := ((likelihoodGame m r).push π : Measure Y)) (κ := r π)
      (measurableSet_singleton y) (measurableSet_singleton q)
    have e2 := Measure.compProd_apply_prod (μ := (π : Measure X)) (κ := m)
      (measurableSet_singleton q.1) (measurableSet_singleton (q.2, y))
    rw [lintegral_singleton] at e1 e2
    rw [mul_comm, ← e1, mul_comm, ← e2, ← h2, ← Measure.map_apply (by fun_prop) (by measurability)]
    exact h1
  simp only [Measure.real, ← ENNReal.toReal_mul, h3]

/-- The evidence `p(z)` of the composite model. -/
noncomputable def compositeEvidence (π : ProbabilityMeasure X) (m : Kernel X (A × Y)) (n : Kernel Y (B × Z))
    (z : Z) : ℝ := ∑ w, jointProb π m n z w

/-- It is the probability of `z` under the prior pushed through both models. -/
theorem compositeEvidence_eq_push (π : ProbabilityMeasure X) (m : Kernel X (A × Y)) [IsMarkovKernel m]
    (r : ProbabilityMeasure X → Kernel Y (X × A)) [∀ π, IsMarkovKernel (r π)]
    (n : Kernel Y (B × Z)) [IsMarkovKernel n] (s : ProbabilityMeasure Y → Kernel Z (Y × B))
    [∀ ν, IsMarkovKernel (s ν)] (z : Z) :
    compositeEvidence π m n z = (((likelihoodGame n s).comp (likelihoodGame m r)).push π : Measure Z).real {z} := by
  have h : ((likelihoodGame n s).comp (likelihoodGame m r)).push π =
      (likelihoodGame n s).push ((likelihoodGame m r).push π) := BayesianLens.push_comp _ _ _
  rw [h, real_push, compositeEvidence, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun yb _ => ?_
  rw [real_push, Finset.sum_mul]
  rfl

theorem jointInv_mul_evidence {π : ProbabilityMeasure X} {m : Kernel X (A × Y)} [IsMarkovKernel m]
    {r : ProbabilityMeasure X → Kernel Y (X × A)} [∀ π, IsMarkovKernel (r π)]
    {n : Kernel Y (B × Z)} [IsMarkovKernel n] {s : ProbabilityMeasure Y → Kernel Z (Y × B)}
    [∀ ν, IsMarkovKernel (s ν)] (hr : (likelihoodGame m r).IsExactAt π)
    (hs : (likelihoodGame n s).IsExactAt ((likelihoodGame m r).push π)) (z : Z) (w : (Y × B) × X × A) :
    compositeEvidence π m n z * jointInv (r π) (s ((likelihoodGame m r).push π) z) w = jointProb π m n z w := by
  have h : compositeEvidence π m n z =
      ((likelihoodGame n s).push ((likelihoodGame m r).push π) : Measure Z).real {z} := by
    rw [compositeEvidence_eq_push π m r n s]
    exact congrArg (fun ν : ProbabilityMeasure Z => (ν : Measure Z).real {z}) (BayesianLens.push_comp _ _ _)
  have h1 := real_push_mul_inv hs z w.1
  have h2 := real_push_mul_inv hr w.1.1 w.2
  rw [h, jointInv, ← mul_assoc, h1, jointProb, ← h2]
  ring

/-! ### The gradients -/

section Gradients

variable {P : Type*} [NormedAddCommGroup P] [NormedSpace ℝ P]
  {m : P → Kernel X (A × Y)} [∀ t, IsMarkovKernel (m t)] {n : P → Kernel Y (B × Z)} [∀ t, IsMarkovKernel (n t)]
  {r : P → ProbabilityMeasure X → Kernel Y (X × A)} [∀ t π, IsMarkovKernel (r t π)]
  {s : P → ProbabilityMeasure Y → Kernel Z (Y × B)} [∀ t ν, IsMarkovKernel (s t ν)]
  {π : ProbabilityMeasure X} {z : Z} {t₀ : P}

/-- The free energy of the composite as a function of the parameter, through the models, the inversions
and the pushforward prior. -/
noncomputable def compositeLoss (m : P → Kernel X (A × Y)) [∀ t, IsMarkovKernel (m t)]
    (n : P → Kernel Y (B × Z)) [∀ t, IsMarkovKernel (n t)]
    (r : P → ProbabilityMeasure X → Kernel Y (X × A)) [∀ t π, IsMarkovKernel (r t π)]
    (s : P → ProbabilityMeasure Y → Kernel Z (Y × B)) [∀ t ν, IsMarkovKernel (s t ν)]
    (π : ProbabilityMeasure X) (z : Z) (t : P) : ℝ :=
  (compositeGame π (likelihoodGame (m t) (r t)) (likelihoodGame (n t) (s t))).scalarLoss pointLaw z

/-- The composite inversion at the parameter `t`. -/
noncomputable def compositeInv (m : P → Kernel X (A × Y)) [∀ t, IsMarkovKernel (m t)]
    (r : P → ProbabilityMeasure X → Kernel Y (X × A)) [∀ t π, IsMarkovKernel (r t π)]
    (s : P → ProbabilityMeasure Y → Kernel Z (Y × B)) (π : ProbabilityMeasure X) (z : Z) (t : P) :
    (Y × B) × X × A → ℝ :=
  jointInv (r t π) (s t ((likelihoodGame (m t) (r t)).push π) z)

omit [Fintype X] [MeasurableSingletonClass X] [Fintype Y] [MeasurableSingletonClass Y] [Fintype Z]
  [MeasurableSingletonClass Z] [Fintype A] [MeasurableSingletonClass A] [Fintype B]
  [MeasurableSingletonClass B] [∀ t, IsMarkovKernel (m t)] [∀ t, IsMarkovKernel (n t)] in
/-- The derivative of the joint probability in the parameter. -/
theorem hasFDerivAt_jointProb (hm : ∀ x ay, DifferentiableAt ℝ (fun t => (m t x).real {ay}) t₀)
    (hn : ∀ y b, DifferentiableAt ℝ (fun t => (n t y).real {(b, z)}) t₀) (w : (Y × B) × X × A) :
    HasFDerivAt (fun t => jointProb π (m t) (n t) z w)
      ((π : Measure X).real {w.2.1} • ((m t₀ w.2.1).real {(w.2.2, w.1.1)} •
          fderiv ℝ (fun t => (n t w.1.1).real {(w.1.2, z)}) t₀ +
        (n t₀ w.1.1).real {(w.1.2, z)} • fderiv ℝ (fun t => (m t w.2.1).real {(w.2.2, w.1.1)}) t₀)) t₀ := by
  have h := ((hm w.2.1 (w.2.2, w.1.1)).hasFDerivAt.mul (hn w.1.1 w.1.2).hasFDerivAt).const_mul
    ((π : Measure X).real {w.2.1})
  refine h.congr_of_eventuallyEq (.of_forall fun t => ?_)
  exact mul_assoc _ _ _

omit [Fintype Z] [MeasurableSingletonClass Z] in
/-- The local gradient as a finite sum over the composite inversion. -/
theorem frozenLocalGradient_eq (hπ : ∀ x, 0 < (π : Measure X).real {x}) (hm0 : ∀ x ay, 0 < (m t₀ x).real {ay})
    (hn0 : ∀ y b, 0 < (n t₀ y).real {(b, z)})
    (hm : ∀ x ay, DifferentiableAt ℝ (fun t => (m t x).real {ay}) t₀)
    (hn : ∀ y b, DifferentiableAt ℝ (fun t => (n t y).real {(b, z)}) t₀) :
    frozenLocalGradient m n r s π z t₀ = -∑ w, (compositeInv m r s π z t₀ w * (jointProb π (m t₀) (n t₀) z w)⁻¹) •
      fderiv ℝ (fun t => jointProb π (m t) (n t) z w) t₀ := by
  set ν := (likelihoodGame (m t₀) (r t₀)).push π with hν
  have h1 : ∀ y, fderiv ℝ (fun t => (likelihoodGame (m t) (fun _ => r t₀ π)).scalarLoss π y) t₀ =
      -∑ q : X × A, ((r t₀ π y).real {q} * ((m t₀ q.1).real {(q.2, y)})⁻¹) •
        fderiv ℝ (fun t => (m t q.1).real {(q.2, y)}) t₀ := fun y => by
    simp only [scalarLoss_likelihoodGame]
    exact (hasFDerivAt_finiteFreeEnergy_frozen (p := fun t (q : X × A) => (m t q.1).real {(q.2, y)})
      (fun q => (r t₀ π y).real {q}) (fun q => (hm q.1 (q.2, y)).hasFDerivAt) fun q => hm0 _ _).fderiv
  have h2 : fderiv ℝ (fun t => (likelihoodGame (n t) (fun _ => s t₀ ν)).scalarLoss ν z) t₀ =
      -∑ yb : Y × B, ((s t₀ ν z).real {yb} * ((n t₀ yb.1).real {(yb.2, z)})⁻¹) •
        fderiv ℝ (fun t => (n t yb.1).real {(yb.2, z)}) t₀ := by
    simp only [scalarLoss_likelihoodGame]
    exact (hasFDerivAt_finiteFreeEnergy_frozen (p := fun t (yb : Y × B) => (n t yb.1).real {(yb.2, z)})
      (fun yb => (s t₀ ν z).real {yb}) (fun yb => (hn yb.1 yb.2).hasFDerivAt) fun yb => hn0 _ _).fderiv
  change ∫ yb : Y × B, fderiv ℝ (fun t => (likelihoodGame (m t) (fun _ => r t₀ π)).scalarLoss π yb.1) t₀
    ∂s t₀ ν z + fderiv ℝ (fun t => (likelihoodGame (n t) (fun _ => s t₀ ν)).scalarLoss ν z) t₀ = _
  rw [h2]
  simp only [h1]
  rw [integral_eq_sum, Fintype.sum_prod_type (f := fun w : (Y × B) × X × A => _), ← Finset.sum_neg_distrib,
    ← Finset.sum_neg_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun yb _ => ?_
  have h3 : ((s t₀ ν z).real {yb} * ((n t₀ yb.1).real {(yb.2, z)})⁻¹) •
        fderiv ℝ (fun t => (n t yb.1).real {(yb.2, z)}) t₀ =
      ∑ q, (r t₀ π yb.1).real {q} • ((s t₀ ν z).real {yb} * ((n t₀ yb.1).real {(yb.2, z)})⁻¹) •
        fderiv ℝ (fun t => (n t yb.1).real {(yb.2, z)}) t₀ := by
    rw [← Finset.sum_smul, sum_real_singleton, one_smul]
  rw [h3, smul_neg, ← neg_add, Finset.smul_sum, ← Finset.sum_add_distrib]
  congr 1
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [(hasFDerivAt_jointProb hm hn (yb, q)).fderiv]
  have e1 := (hπ q.1).ne'
  have e2 := (hm0 q.1 (q.2, yb.1)).ne'
  have e3 := (hn0 yb.1 yb.2).ne'
  ext v
  simp only [compositeInv, jointInv, jointProb, ← hν, add_apply, smul_apply, smul_eq_mul]
  field_simp
  ring

omit [Fintype Z] [MeasurableSingletonClass Z] in
/-- **What the local gradient drops**, for any inversions with positive probabilities: the change of the
composite inversion `q`, weighted by `log q - log p`. -/
theorem hasFDerivAt_loss (hπ : ∀ x, 0 < (π : Measure X).real {x}) (hm0 : ∀ t x ay, 0 < (m t x).real {ay})
    (hn0 : ∀ t y b, 0 < (n t y).real {(b, z)})
    (hm : ∀ x ay, DifferentiableAt ℝ (fun t => (m t x).real {ay}) t₀)
    (hn : ∀ y b, DifferentiableAt ℝ (fun t => (n t y).real {(b, z)}) t₀)
    (hq : ∀ w, DifferentiableAt ℝ (fun t => compositeInv m r s π z t w) t₀)
    (hq0 : ∀ w, 0 < compositeInv m r s π z t₀ w) :
    HasFDerivAt (compositeLoss m n r s π z)
      (∑ w, (Real.log (compositeInv m r s π z t₀ w) - Real.log (jointProb π (m t₀) (n t₀) z w)) •
        fderiv ℝ (fun t => compositeInv m r s π z t w) t₀ + frozenLocalGradient m n r s π z t₀) t₀ := by
  rw [frozenLocalGradient_eq hπ (hm0 t₀) (hn0 t₀) hm hn]
  have h := hasFDerivAt_finiteFreeEnergy (q := fun t => compositeInv m r s π z t)
    (p := fun t => jointProb π (m t) (n t) z) (fun w => (hq w).hasFDerivAt)
    (fun w => (hasFDerivAt_jointProb hm hn w).differentiableAt.hasFDerivAt) hq0
    (fun w => mul_pos (mul_pos (hπ _) (hm0 _ _ _)) (hn0 _ _ _)) (fun t => sum_jointInv _ _)
  exact h.congr_of_eventuallyEq (.of_forall fun t =>
    scalarLoss_compositeGame π (m t) (r t) (n t) (s t) z hπ (hm0 t) (hn0 t))

/-- **Fisher's identity**: with exact inversions the local gradient is the gradient of the negative
log-evidence. The inversions need not be differentiable, and exactness is only used at `t₀`. -/
theorem hasFDerivAt_neg_log_evidence (hπ : ∀ x, 0 < (π : Measure X).real {x})
    (hm0 : ∀ x ay, 0 < (m t₀ x).real {ay}) (hn0 : ∀ y b, 0 < (n t₀ y).real {(b, z)})
    (hm : ∀ x ay, DifferentiableAt ℝ (fun t => (m t x).real {ay}) t₀)
    (hn : ∀ y b, DifferentiableAt ℝ (fun t => (n t y).real {(b, z)}) t₀)
    (hr : (likelihoodGame (m t₀) (r t₀)).IsExactAt π)
    (hs : (likelihoodGame (n t₀) (s t₀)).IsExactAt ((likelihoodGame (m t₀) (r t₀)).push π)) :
    HasFDerivAt (fun t => -Real.log (compositeEvidence π (m t) (n t) z)) (frozenLocalGradient m n r s π z t₀) t₀ := by
  have hp0 : ∀ w, 0 < jointProb π (m t₀) (n t₀) z w := fun w => mul_pos (mul_pos (hπ _) (hm0 _ _)) (hn0 _ _)
  have he : ∀ w, compositeEvidence π (m t₀) (n t₀) z * compositeInv m r s π z t₀ w =
      jointProb π (m t₀) (n t₀) z w := jointInv_mul_evidence hr hs z
  have hne : compositeEvidence π (m t₀) (n t₀) z ≠ 0 := fun h0 => by
    have h1 : ∑ w, compositeInv m r s π z t₀ w = 1 := sum_jointInv _ _
    obtain ⟨w, -, -⟩ := Finset.exists_ne_zero_of_sum_ne_zero (h1.trans_ne one_ne_zero)
    have := he w
    rw [h0, zero_mul] at this
    exact (hp0 w).ne this
  have hev : HasFDerivAt (fun t => compositeEvidence π (m t) (n t) z)
      (∑ w, fderiv ℝ (fun t => jointProb π (m t) (n t) z w) t₀) t₀ :=
    HasFDerivAt.fun_sum fun w _ => (hasFDerivAt_jointProb hm hn w).differentiableAt.hasFDerivAt
  refine (hev.log hne).neg.congr_fderiv ?_
  rw [frozenLocalGradient_eq hπ hm0 hn0 hm hn, Finset.smul_sum]
  congr 1
  refine Finset.sum_congr rfl fun w _ => ?_
  have hq : compositeInv m r s π z t₀ w ≠ 0 := fun h => by
    have := he w; rw [h, mul_zero] at this; exact (hp0 w).ne this
  rw [← he w, mul_inv, mul_comm, mul_assoc, inv_mul_cancel₀ hq, mul_one]

/-- **Local gradients are exact when the inversions are.** If both inversions are Bayes' rule at `t₀`
and the composite inversion is differentiable there, the derivative of the composite free energy, with
the inversions and the pushforward prior moving, is the local gradient. -/
theorem hasFDerivAt_loss_of_exact (hπ : ∀ x, 0 < (π : Measure X).real {x})
    (hm0 : ∀ t x ay, 0 < (m t x).real {ay}) (hn0 : ∀ t y b, 0 < (n t y).real {(b, z)})
    (hm : ∀ x ay, DifferentiableAt ℝ (fun t => (m t x).real {ay}) t₀)
    (hn : ∀ y b, DifferentiableAt ℝ (fun t => (n t y).real {(b, z)}) t₀)
    (hq : ∀ w, DifferentiableAt ℝ (fun t => compositeInv m r s π z t w) t₀)
    (hr : (likelihoodGame (m t₀) (r t₀)).IsExactAt π)
    (hs : (likelihoodGame (n t₀) (s t₀)).IsExactAt ((likelihoodGame (m t₀) (r t₀)).push π)) :
    HasFDerivAt (compositeLoss m n r s π z) (frozenLocalGradient m n r s π z t₀) t₀ := by
  have hp0 : ∀ w, 0 < jointProb π (m t₀) (n t₀) z w := fun w => mul_pos (mul_pos (hπ _) (hm0 _ _ _)) (hn0 _ _ _)
  have he : ∀ w, compositeEvidence π (m t₀) (n t₀) z * compositeInv m r s π z t₀ w =
      jointProb π (m t₀) (n t₀) z w := jointInv_mul_evidence hr hs z
  have hev : 0 ≤ compositeEvidence π (m t₀) (n t₀) z := Finset.sum_nonneg fun w _ => (hp0 w).le
  have hq0 : ∀ w, 0 < compositeInv m r s π z t₀ w := fun w =>
    pos_of_mul_pos_right ((hp0 w).trans_eq (he w).symm) hev
  have hev' : ∀ _ : (Y × B) × X × A, compositeEvidence π (m t₀) (n t₀) z ≠ 0 := fun w h => by
    have := he w; rw [h, zero_mul] at this; exact (hp0 w).ne this
  refine (hasFDerivAt_loss hπ hm0 hn0 hm hn hq hq0).congr_fderiv ?_
  -- `log q - log p` is constant, and the probabilities `q` sum to one
  have hs0 : ∑ w, fderiv ℝ (fun t => compositeInv m r s π z t w) t₀ = 0 :=
    (HasFDerivAt.fun_sum fun w (_ : w ∈ Finset.univ) => (hq w).hasFDerivAt).unique
      ((hasFDerivAt_const (1 : ℝ) t₀).congr_of_eventuallyEq (.of_forall fun t => sum_jointInv _ _))
  have hc : ∀ w, Real.log (compositeInv m r s π z t₀ w) - Real.log (jointProb π (m t₀) (n t₀) z w) =
      -Real.log (compositeEvidence π (m t₀) (n t₀) z) := fun w => by
    rw [← he w, Real.log_mul (hev' w) (hq0 w).ne']; ring
  simp only [hc]
  rw [← Finset.smul_sum, hs0, smul_zero, zero_add]

omit [NormedAddCommGroup P] [NormedSpace ℝ P] in
/-- With exact inversions the free energy of the composite is the negative log-evidence. -/
theorem compositeLoss_eq_of_exact {t : P} (hπ : ∀ x, 0 < (π : Measure X).real {x})
    (hm0 : ∀ x ay, 0 < (m t x).real {ay}) (hn0 : ∀ y b, 0 < (n t y).real {(b, z)})
    (hr : (likelihoodGame (m t) (r t)).IsExactAt π)
    (hs : (likelihoodGame (n t) (s t)).IsExactAt ((likelihoodGame (m t) (r t)).push π)) :
    compositeLoss m n r s π z t = -Real.log (compositeEvidence π (m t) (n t) z) := by
  refine (scalarLoss_compositeGame π (m t) (r t) (n t) (s t) z hπ hm0 hn0).trans ?_
  have hp0 : ∀ w, 0 < jointProb π (m t) (n t) z w := fun w => mul_pos (mul_pos (hπ _) (hm0 _ _)) (hn0 _ _)
  have h1 := sum_jointInv (r t π) (s t ((likelihoodGame (m t) (r t)).push π) z)
  rw [← mul_one (-Real.log _), ← h1, Finset.mul_sum]
  refine Finset.sum_congr rfl fun w _ => ?_
  have he := jointInv_mul_evidence hr hs z w
  have hne := (hp0 w).ne'
  rw [← he] at hne ⊢
  rw [Real.log_mul (left_ne_zero_of_mul hne) (right_ne_zero_of_mul hne)]
  ring

/-- **The same with inversions that are exact for every nearby parameter**, as in exact inference: then
nothing has to be assumed about how they depend on the parameter. -/
theorem hasFDerivAt_loss_of_eventually_exact (hπ : ∀ x, 0 < (π : Measure X).real {x})
    (hm0 : ∀ t x ay, 0 < (m t x).real {ay}) (hn0 : ∀ t y b, 0 < (n t y).real {(b, z)})
    (hm : ∀ x ay, DifferentiableAt ℝ (fun t => (m t x).real {ay}) t₀)
    (hn : ∀ y b, DifferentiableAt ℝ (fun t => (n t y).real {(b, z)}) t₀)
    (he : ∀ᶠ t in nhds t₀, (likelihoodGame (m t) (r t)).IsExactAt π ∧
      (likelihoodGame (n t) (s t)).IsExactAt ((likelihoodGame (m t) (r t)).push π)) :
    HasFDerivAt (compositeLoss m n r s π z) (frozenLocalGradient m n r s π z t₀) t₀ :=
  (hasFDerivAt_neg_log_evidence hπ (hm0 t₀) (hn0 t₀) hm hn he.self_of_nhds.1 he.self_of_nhds.2).congr_of_eventuallyEq
    (he.mono fun t h => compositeLoss_eq_of_exact hπ (hm0 t) (hn0 t) h.1 h.2)

/-! ### Definition 29 as an operator on games -/

/-- **The local gradient of AutoBayes, Definition 29**: each game differentiates its own loss, with its inversion moving;
the upstream gradient is averaged over the downstream inversion at `t₀`, and the prior of the downstream game is held at
the pushforward at `t₀`. -/
noncomputable def localGradient (m : P → Kernel X (A × Y)) [∀ t, IsMarkovKernel (m t)]
    (n : P → Kernel Y (B × Z)) [∀ t, IsMarkovKernel (n t)]
    (r : P → ProbabilityMeasure X → Kernel Y (X × A)) [∀ t π, IsMarkovKernel (r t π)]
    (s : P → ProbabilityMeasure Y → Kernel Z (Y × B)) [∀ t ν, IsMarkovKernel (s t ν)]
    (π : ProbabilityMeasure X) (z : Z) (t₀ : P) : P →L[ℝ] ℝ :=
  let ν := (likelihoodGame (m t₀) (r t₀)).push π
  ∫ yb, fderiv ℝ (fun t => (likelihoodGame (m t) (r t)).scalarLoss π yb.1) t₀ ∂s t₀ ν z +
    fderiv ℝ (fun t => (likelihoodGame (n t) (s t)).scalarLoss ν z) t₀

/-- How the mean log-prior of each game changes with its own inversion, the priors held: `log π(x)` upstream, averaged
over the downstream inversion, and `log ν(y)` downstream, for the pushforward `ν`. -/
noncomputable def priorTerm (m : P → Kernel X (A × Y)) [∀ t, IsMarkovKernel (m t)]
    (r : P → ProbabilityMeasure X → Kernel Y (X × A)) [∀ t π, IsMarkovKernel (r t π)]
    (s : P → ProbabilityMeasure Y → Kernel Z (Y × B)) (π : ProbabilityMeasure X) (z : Z) (t₀ : P) : P →L[ℝ] ℝ :=
  let ν := (likelihoodGame (m t₀) (r t₀)).push π
  ∑ yb : Y × B, (s t₀ ν z).real {yb} • ∑ q : X × A,
      Real.log ((π : Measure X).real {q.1}) • fderiv ℝ (fun t => (r t π yb.1).real {q}) t₀ +
    ∑ yb : Y × B, Real.log ((ν : Measure Y).real {yb.1}) • fderiv ℝ (fun t => (s t ν z).real {yb}) t₀

theorem sum_sub_smul {ι G : Type*} [Fintype ι] [AddCommGroup G] [Module ℝ G] (a : ι → ℝ) (e : ℝ) (D : ι → G)
    (h : ∑ i, D i = 0) : ∑ i, (a i - e) • D i = ∑ i, a i • D i := by
  simp only [sub_smul, Finset.sum_sub_distrib, ← Finset.smul_sum, h, smul_zero, sub_zero]

/-- One game with an exact inversion: letting the inversion move adds the change of the mean log-prior. -/
theorem fderiv_scalarLoss_of_exact {X Y A : Type}
    [Fintype X] [MeasurableSpace X] [MeasurableSingletonClass X] [Fintype Y] [MeasurableSpace Y] [MeasurableSingletonClass Y]
    [Fintype A] [MeasurableSpace A] [MeasurableSingletonClass A]
    {m : P → Kernel X (A × Y)} [∀ t, IsMarkovKernel (m t)]
    {r : P → ProbabilityMeasure X → Kernel Y (X × A)} [∀ t π, IsMarkovKernel (r t π)] {π : ProbabilityMeasure X} {y : Y}
    (hπ : ∀ x, 0 < (π : Measure X).real {x}) (hm0 : ∀ x a, 0 < (m t₀ x).real {(a, y)})
    (hm : ∀ x a, DifferentiableAt ℝ (fun t => (m t x).real {(a, y)}) t₀)
    (hr : ∀ q, DifferentiableAt ℝ (fun t => (r t π y).real {q}) t₀) (he : (likelihoodGame (m t₀) (r t₀)).IsExactAt π) :
    fderiv ℝ (fun t => (likelihoodGame (m t) (r t)).scalarLoss π y) t₀ =
      fderiv ℝ (fun t => (likelihoodGame (m t) (fun _ => r t₀ π)).scalarLoss π y) t₀ +
        ∑ q : X × A, Real.log ((π : Measure X).real {q.1}) • fderiv ℝ (fun t => (r t π y).real {q}) t₀ := by
  set e := ((likelihoodGame (m t₀) (r t₀)).push π : Measure Y).real {y}
  have h1 : ∀ q : X × A, e * (r t₀ π y).real {q} = (π : Measure X).real {q.1} * (m t₀ q.1).real {(q.2, y)} :=
    real_push_mul_inv he y
  have h2 : ∀ q : X × A, 0 < e * (r t₀ π y).real {q} := fun q => by rw [h1]; exact mul_pos (hπ _) (hm0 _ _)
  have hq0 : ∀ q : X × A, 0 < (r t₀ π y).real {q} := fun q => pos_of_mul_pos_right (h2 q) measureReal_nonneg
  have hs0 : ∑ q, fderiv ℝ (fun t => (r t π y).real {q}) t₀ = 0 :=
    (HasFDerivAt.fun_sum fun q (_ : q ∈ Finset.univ) => (hr q).hasFDerivAt).unique
      ((hasFDerivAt_const (1 : ℝ) t₀).congr_of_eventuallyEq (.of_forall fun t => sum_real_singleton _))
  simp only [scalarLoss_likelihoodGame]
  rw [(hasFDerivAt_finiteFreeEnergy (q := fun t q => (r t π y).real {q})
      (p := fun t (q : X × A) => (m t q.1).real {(q.2, y)}) (fun q => (hr q).hasFDerivAt)
      (fun q => (hm q.1 q.2).hasFDerivAt) hq0 (fun q => hm0 _ _) fun t => sum_real_singleton _).fderiv,
    (hasFDerivAt_finiteFreeEnergy_frozen (p := fun t (q : X × A) => (m t q.1).real {(q.2, y)})
      (fun q => (r t₀ π y).real {q}) (fun q => (hm q.1 q.2).hasFDerivAt) fun q => hm0 _ _).fderiv, add_comm]
  congr 1
  have h3 : ∀ q : X × A, Real.log ((r t₀ π y).real {q}) - Real.log ((m t₀ q.1).real {(q.2, y)}) =
      Real.log ((π : Measure X).real {q.1}) - Real.log e := fun q => by
    have he0 : e ≠ 0 := left_ne_zero_of_mul (h2 q).ne'
    have h4 := congrArg Real.log (h1 q)
    rw [Real.log_mul he0 (hq0 q).ne', Real.log_mul (hπ _).ne' (hm0 _ _).ne'] at h4
    linarith
  simp only [h3]
  exact sum_sub_smul _ _ _ hs0

/-- **What Definition 29 adds when the inversions are exact**: the change of the mean log-priors. -/
theorem localGradient_eq_of_exact (hπ : ∀ x, 0 < (π : Measure X).real {x}) (hm0 : ∀ x ay, 0 < (m t₀ x).real {ay})
    (hn0 : ∀ y b, 0 < (n t₀ y).real {(b, z)})
    (hm : ∀ x ay, DifferentiableAt ℝ (fun t => (m t x).real {ay}) t₀)
    (hn : ∀ y b, DifferentiableAt ℝ (fun t => (n t y).real {(b, z)}) t₀)
    (hr' : ∀ y q, DifferentiableAt ℝ (fun t => (r t π y).real {q}) t₀)
    (hs' : ∀ yb, DifferentiableAt ℝ (fun t => (s t ((likelihoodGame (m t₀) (r t₀)).push π) z).real {yb}) t₀)
    (hr : (likelihoodGame (m t₀) (r t₀)).IsExactAt π)
    (hs : (likelihoodGame (n t₀) (s t₀)).IsExactAt ((likelihoodGame (m t₀) (r t₀)).push π)) :
    localGradient m n r s π z t₀ = frozenLocalGradient m n r s π z t₀ + priorTerm m r s π z t₀ := by
  set ν := (likelihoodGame (m t₀) (r t₀)).push π with hν
  have hν0 : ∀ y, 0 < (ν : Measure Y).real {y} := fun y => by
    have h1 := real_push (m t₀) (r t₀) π y
    have h2 : 0 ≤ (ν : Measure Y).real {y} := measureReal_nonneg
    refine h2.lt_of_ne fun h0 => ?_
    have h3 := sum_real_singleton (r t₀ π y)
    obtain ⟨q, -, -⟩ := Finset.exists_ne_zero_of_sum_ne_zero (h3.trans_ne one_ne_zero)
    have h4 := real_push_mul_inv hr y q
    rw [← hν, ← h0, zero_mul] at h4
    exact (mul_pos (hπ q.1) (hm0 q.1 (q.2, y))).ne h4
  have h1 := fun y => fderiv_scalarLoss_of_exact (y := y) hπ (fun x a => hm0 x (a, y)) (fun x a => hm x (a, y)) (hr' y) hr
  have h2 := fderiv_scalarLoss_of_exact (y := z) hν0 hn0 hn hs' hs
  change ∫ yb : Y × B, fderiv ℝ (fun t => (likelihoodGame (m t) (r t)).scalarLoss π yb.1) t₀ ∂s t₀ ν z +
      fderiv ℝ (fun t => (likelihoodGame (n t) (s t)).scalarLoss ν z) t₀ =
    (∫ yb : Y × B, fderiv ℝ (fun t => (likelihoodGame (m t) (fun _ => r t₀ π)).scalarLoss π yb.1) t₀ ∂s t₀ ν z +
      fderiv ℝ (fun t => (likelihoodGame (n t) (fun _ => s t₀ ν)).scalarLoss ν z) t₀) + priorTerm m r s π z t₀
  rw [h2]
  simp only [h1]
  rw [integral_eq_sum, integral_eq_sum]
  simp only [smul_add, Finset.sum_add_distrib, priorTerm, ← hν]
  abel

/-- **When Definition 29 is exact**, for exact inversions: exactly when the mean log-priors do not change. Then, and only then,
it is the gradient of the negative log-evidence. -/
theorem hasFDerivAt_neg_log_evidence_localGradient_iff (hπ : ∀ x, 0 < (π : Measure X).real {x})
    (hm0 : ∀ x ay, 0 < (m t₀ x).real {ay}) (hn0 : ∀ y b, 0 < (n t₀ y).real {(b, z)})
    (hm : ∀ x ay, DifferentiableAt ℝ (fun t => (m t x).real {ay}) t₀)
    (hn : ∀ y b, DifferentiableAt ℝ (fun t => (n t y).real {(b, z)}) t₀)
    (hr' : ∀ y q, DifferentiableAt ℝ (fun t => (r t π y).real {q}) t₀)
    (hs' : ∀ yb, DifferentiableAt ℝ (fun t => (s t ((likelihoodGame (m t₀) (r t₀)).push π) z).real {yb}) t₀)
    (hr : (likelihoodGame (m t₀) (r t₀)).IsExactAt π)
    (hs : (likelihoodGame (n t₀) (s t₀)).IsExactAt ((likelihoodGame (m t₀) (r t₀)).push π)) :
    HasFDerivAt (fun t => -Real.log (compositeEvidence π (m t) (n t) z)) (localGradient m n r s π z t₀) t₀ ↔
      priorTerm m r s π z t₀ = 0 := by
  have h1 := hasFDerivAt_neg_log_evidence hπ hm0 hn0 hm hn hr hs
  rw [localGradient_eq_of_exact hπ hm0 hn0 hm hn hr' hs' hr hs]
  constructor
  · intro h
    exact add_eq_left.1 (h.unique h1)
  · intro h
    rwa [h, add_zero]

omit [MeasurableSingletonClass X] [MeasurableSingletonClass Y] [MeasurableSingletonClass A] [MeasurableSingletonClass B]
  [Fintype Z] [MeasurableSingletonClass Z] [∀ t ν, IsMarkovKernel (s t ν)] in
/-- It is exact if no inversion depends on the parameter. -/
theorem priorTerm_eq_zero_of_const (hr' : ∀ t, r t = r t₀) (hs' : ∀ t, s t = s t₀) : priorTerm m r s π z t₀ = 0 := by
  simp [priorTerm, hr', hs']

omit [Fintype Z] [MeasurableSingletonClass Z] in
/-- It is exact if the prior and its pushforward are uniform. -/
theorem priorTerm_eq_zero_of_uniform {a b : ℝ} (hπ : ∀ x, (π : Measure X).real {x} = a)
    (hν : ∀ y, ((likelihoodGame (m t₀) (r t₀)).push π : Measure Y).real {y} = b)
    (hr' : ∀ y q, DifferentiableAt ℝ (fun t => (r t π y).real {q}) t₀)
    (hs' : ∀ yb, DifferentiableAt ℝ (fun t => (s t ((likelihoodGame (m t₀) (r t₀)).push π) z).real {yb}) t₀) :
    priorTerm m r s π z t₀ = 0 := by
  have h1 : ∀ y, ∑ q, fderiv ℝ (fun t => (r t π y).real {q}) t₀ = 0 := fun y =>
    (HasFDerivAt.fun_sum fun q (_ : q ∈ Finset.univ) => (hr' y q).hasFDerivAt).unique
      ((hasFDerivAt_const (1 : ℝ) t₀).congr_of_eventuallyEq (.of_forall fun t => sum_real_singleton _))
  have h2 : ∑ yb, fderiv ℝ (fun t => (s t ((likelihoodGame (m t₀) (r t₀)).push π) z).real {yb}) t₀ = 0 :=
    (HasFDerivAt.fun_sum fun q (_ : q ∈ Finset.univ) => (hs' q).hasFDerivAt).unique
      ((hasFDerivAt_const (1 : ℝ) t₀).congr_of_eventuallyEq (.of_forall fun t => sum_real_singleton _))
  simp only [priorTerm, hπ, hν, ← Finset.smul_sum, h1, h2, smul_zero, Finset.sum_const_zero, add_zero]

end Gradients

/-! ### Definition 29 is a different operator

A game that emits `y ∈ {0, 1}` with `P(y = 1) = 3/4`, and a second one with `P(z = 1 | y = 1) = σ t` and
`P(z = 1 | y = 0) = 1/2`, observed at `z = 1`; both inversions are exact for every `t`. The losses are written out
as functions of `t`; that they are the losses of `likelihoodGame` is not proved. `σ` is the logistic function, or
any other with the same value and slope at zero. -/

section Binary

/-- The evidence `P(z = 1)`. -/
noncomputable def binaryEvidence (σ : ℝ → ℝ) (t : ℝ) : ℝ := 3 / 4 * σ t + 1 / 8

/-- The exact inversion of the second game: `P(y = 1 | z = 1)`. -/
noncomputable def binaryPosterior (σ : ℝ → ℝ) (t : ℝ) : ℝ := 3 / 4 * σ t / binaryEvidence σ t

/-- The loss of the second game, energy minus entropy, with its inversion `q` moving. -/
noncomputable def binaryDownstream (σ : ℝ → ℝ) (t : ℝ) : ℝ :=
  binaryPosterior σ t * Real.log (binaryPosterior σ t / σ t) +
    (1 - binaryPosterior σ t) * Real.log (2 * (1 - binaryPosterior σ t))

variable {σ : ℝ → ℝ}

/-- The gradient of the composite free energy, which is minus the log-evidence. -/
theorem binary_composite (h0 : σ 0 = 1 / 2) (h1 : HasDerivAt σ (1 / 4) 0) :
    HasDerivAt (fun t => -Real.log (binaryEvidence σ t)) (-(3 / 8)) 0 := by
  have h2 : HasDerivAt (binaryEvidence σ) (3 / 4 * (1 / 4)) 0 := (h1.const_mul (3 / 4)).add_const (1 / 8)
  have h3 : binaryEvidence σ 0 = 1 / 2 := by rw [binaryEvidence, h0]; norm_num
  exact ((h2.log (by rw [h3]; norm_num)).neg).congr_deriv (by rw [h3]; norm_num)

/-- With the inversion frozen at its value `3/4`, the second game has the same derivative. -/
theorem binary_frozen (h0 : σ 0 = 1 / 2) (h1 : HasDerivAt σ (1 / 4) 0) :
    HasDerivAt (fun t => 3 / 4 * Real.log (3 / 4 / σ t) + (1 - 3 / 4) * Real.log (2 * (1 - 3 / 4))) (-(3 / 8)) 0 := by
  have h2 : HasDerivAt (fun t => 3 / 4 / σ t) (-(3 / 4)) 0 :=
    ((hasDerivAt_const (0 : ℝ) (3 / 4 : ℝ)).div h1 (by rw [h0]; norm_num)).congr_deriv (by rw [h0]; norm_num)
  exact (((h2.log (by rw [h0]; norm_num)).const_mul (3 / 4)).add_const _).congr_deriv (by rw [h0]; norm_num)

/-- **With the inversion moving, as in Definition 29, it has another one**, although every inversion is exact. -/
theorem binary_downstream (h0 : σ 0 = 1 / 2) (h1 : HasDerivAt σ (1 / 4) 0) :
    HasDerivAt (binaryDownstream σ) (-(3 / 8) + 3 / 32 * Real.log 3) 0 := by
  have h2 : HasDerivAt (binaryEvidence σ) (3 / 4 * (1 / 4)) 0 := (h1.const_mul (3 / 4)).add_const (1 / 8)
  have h3 : binaryEvidence σ 0 = 1 / 2 := by rw [binaryEvidence, h0]; norm_num
  have hq0 : binaryPosterior σ 0 = 3 / 4 := by rw [binaryPosterior, h3, h0]; norm_num
  have hq : HasDerivAt (binaryPosterior σ) (3 / 32) 0 :=
    ((h1.const_mul (3 / 4)).div h2 (by rw [h3]; norm_num)).congr_deriv (by rw [h3, h0]; norm_num)
  have h4 : HasDerivAt (fun t => Real.log (binaryPosterior σ t / σ t)) (-(3 / 8)) 0 :=
    ((hq.div h1 (by rw [h0]; norm_num)).log (by rw [Pi.div_apply, hq0, h0]; norm_num)).congr_deriv (by
      simp only [Pi.div_apply]
      rw [hq0, h0]; norm_num)
  have h5 : HasDerivAt (fun t => Real.log (2 * (1 - binaryPosterior σ t))) (-(3 / 8)) 0 :=
    (((hq.const_sub 1).const_mul 2).log (by rw [hq0]; norm_num)).congr_deriv (by rw [hq0]; norm_num)
  refine ((hq.mul h4).add ((hq.const_sub 1).mul h5)).congr_deriv ?_
  have h6 : Real.log (3 / 4 / (1 / 2)) = Real.log 3 - Real.log 2 := by
    rw [← Real.log_div (by norm_num) (by norm_num)]; norm_num
  have h7 : Real.log (2 * (1 - 3 / 4)) = -Real.log 2 := by rw [← Real.log_inv]; norm_num
  rw [hq0, h0, h6, h7]
  ring

end Binary

end Lenticulum
