import Lenticulum.SwitchingFactors
import Mathlib.InformationTheory.KullbackLeibler.Basic
import Mathlib.MeasureTheory.Integral.Pi

/-!
# Mean-field nodes

Vault notes: `L-SPEC-005 The Hybrid Free Energy`, `Switching Constraint Factors` §6. Julia: `MeanField`, `mean_field_message`,
`mean_field_energy`, `bethe_free_energy`.

Finitely many blocks `j` with values in any measurable spaces `X j`, reference measures `ν j`, a joint potential `exp G` and a belief that is a
product of probability laws `q j`. A block is one variable, or all variables of one cluster of a graph.

* `meanFieldEnergy_eq`: the free energy `∑ (-entropy) - E_q G` is `KL(q ‖ p) - log Z`; so it is at least `-log Z`, with equality only for `q = p`.
* `meanFieldEnergy_update`, `meanFieldEnergy_update_le`: with the other blocks fixed, the law proportional to `exp E_q[G | x_j]` is the best one for
  block `j`, and the only best one. `coordField_sum`: this law is a product of one message per factor.
* `coordField_linear`: for a linear-Gaussian factor the message needs only the means of the other inputs.
-/

open MeasureTheory InformationTheory Function Matrix
open scoped ENNReal

namespace Lenticulum

variable {J : Type*} [Fintype J] [DecidableEq J] {X : J → Type*} [∀ j, MeasurableSpace (X j)]

/-! ### Products of laws -/

section Products

variable {ν q : ∀ j, Measure (X j)} [∀ j, SigmaFinite (ν j)] [∀ j, IsProbabilityMeasure (q j)]

omit [DecidableEq J] in
theorem pi_eq_withDensity (h : ∀ j, q j ≪ ν j) :
    Measure.pi q = (Measure.pi ν).withDensity fun x => ENNReal.ofReal (∏ j, ((q j).rnDeriv (ν j) (x j)).toReal) := by
  refine Measure.pi_eq fun s hs => ?_
  have hi : ∀ j, Integrable ((s j).indicator fun x => ((q j).rnDeriv (ν j) x).toReal) (ν j) := fun j =>
    Measure.integrable_toReal_rnDeriv.indicator (hs j)
  have h0 : ∀ x : ∀ j, X j, 0 ≤ ∏ j, (s j).indicator (fun x => ((q j).rnDeriv (ν j) x).toReal) (x j) := fun x =>
    Finset.prod_nonneg fun j _ => Set.indicator_nonneg (fun _ _ => ENNReal.toReal_nonneg) _
  have e : ∀ x : ∀ j, X j, (Set.univ.pi s).indicator (fun x => ENNReal.ofReal (∏ j, ((q j).rnDeriv (ν j) (x j)).toReal)) x =
      ENNReal.ofReal (∏ j, (s j).indicator (fun x => ((q j).rnDeriv (ν j) x).toReal) (x j)) := fun x => by
    by_cases hx : x ∈ Set.univ.pi s
    · rw [Set.indicator_of_mem hx]
      congr 1
      exact Finset.prod_congr rfl fun j _ => by rw [Set.indicator_of_mem (hx j trivial)]
    · rw [Set.indicator_of_notMem hx]
      obtain ⟨j, hj⟩ : ∃ j, x j ∉ s j := by simpa [Set.mem_pi] using hx
      rw [Finset.prod_eq_zero (Finset.mem_univ j) (Set.indicator_of_notMem hj _), ENNReal.ofReal_zero]
  rw [withDensity_apply _ (MeasurableSet.univ_pi hs), ← lintegral_indicator (MeasurableSet.univ_pi hs), lintegral_congr e,
    ← ofReal_integral_eq_lintegral_ofReal (Integrable.fintype_prod_dep hi) (.of_forall h0),
    integral_fintype_prod_eq_prod, ENNReal.ofReal_prod_of_nonneg fun j _ =>
      integral_nonneg fun x => Set.indicator_nonneg (fun _ _ => ENNReal.toReal_nonneg) _]
  refine Finset.prod_congr rfl fun j _ => ?_
  rw [integral_indicator (hs j), Measure.setIntegral_toReal_rnDeriv (h j), ofReal_measureReal]

omit [DecidableEq J] in
theorem pi_ac_pi (h : ∀ j, q j ≪ ν j) : Measure.pi q ≪ Measure.pi ν := pi_eq_withDensity h ▸ withDensity_absolutelyContinuous _ _

omit [DecidableEq J] in
/-- The log-density of a product is the sum of the log-densities. -/
theorem llr_pi (h : ∀ j, q j ≪ ν j) :
    llr (Measure.pi q) (Measure.pi ν) =ᵐ[Measure.pi q] fun x => ∑ j, llr (q j) (ν j) (x j) := by
  have hm : Measurable fun x : ∀ j, X j => ENNReal.ofReal (∏ j, ((q j).rnDeriv (ν j) (x j)).toReal) := by
    refine (Finset.measurable_fun_prod _ fun j _ => ?_).ennreal_ofReal
    exact ((Measure.measurable_rnDeriv _ _).comp (measurable_pi_apply j)).ennreal_toReal
  have h1 := Measure.rnDeriv_withDensity (Measure.pi ν) hm
  rw [← pi_eq_withDensity h] at h1
  have h2 : ∀ᵐ x ∂Measure.pi q, ∀ j, 0 < ((q j).rnDeriv (ν j) (x j)).toReal := by
    rw [ae_all_iff]
    intro j
    have h3 : ∀ᵐ y ∂q j, 0 < ((q j).rnDeriv (ν j) y).toReal := by
      filter_upwards [Measure.rnDeriv_pos (h j), (h j).ae_le (Measure.rnDeriv_lt_top (q j) (ν j))] with y a b
      exact ENNReal.toReal_pos a.ne' b.ne
    exact (measurePreserving_eval q j).quasiMeasurePreserving.ae h3
  filter_upwards [(pi_ac_pi h).ae_le h1, h2] with x hx hp
  rw [llr, hx, ENNReal.toReal_ofReal (Finset.prod_nonneg fun j _ => (hp j).le), Real.log_prod fun j _ => (hp j).ne']
  rfl

omit [DecidableEq J] in
theorem integral_llr_pi (h : ∀ j, q j ≪ ν j) (hl : ∀ j, Integrable (llr (q j) (ν j)) (q j)) :
    Integrable (llr (Measure.pi q) (Measure.pi ν)) (Measure.pi q) ∧
    ∫ x, llr (Measure.pi q) (Measure.pi ν) x ∂Measure.pi q = ∑ j, ∫ x, llr (q j) (ν j) x ∂q j := by
  have hi : ∀ j, Integrable (fun x : ∀ j, X j => llr (q j) (ν j) (x j)) (Measure.pi q) := fun j => integrable_comp_eval (hl j)
  refine ⟨(integrable_finsetSum _ fun j _ => hi j).congr (llr_pi h).symm, ?_⟩
  rw [integral_congr_ae (llr_pi h), integral_finsetSum _ fun j _ => hi j]
  exact Finset.sum_congr rfl fun j _ => integral_comp_eval (hl j).aestronglyMeasurable

omit [Fintype J] in
theorem measurable_overwrite (j : J) : Measurable fun z : X j × (∀ i, X i) => update z.2 j z.1 := by
  refine measurable_pi_iff.2 fun i => ?_
  by_cases h : i = j
  · subst h; simpa using measurable_fst
  · simp only [update_of_ne h]; fun_prop

omit [∀ j, SigmaFinite (ν j)] in
/-- Draw `x` from `r` and overwrite block `j` of a draw from `q`: the product with `q j` replaced by `r`. -/
theorem map_overwrite (j : J) (r : Measure (X j)) [IsProbabilityMeasure r] :
    (r.prod (Measure.pi q)).map (fun z => update z.2 j z.1) = Measure.pi (update q j r) := by
  have : ∀ i, IsProbabilityMeasure (update q j r i) := fun i => by
    by_cases h : i = j
    · subst h; simpa
    · simpa [h] using (inferInstance : IsProbabilityMeasure (q i))
  symm
  refine Measure.pi_eq fun s hs => ?_
  rw [Measure.map_apply (measurable_overwrite j) (MeasurableSet.univ_pi hs)]
  have e : (fun z : X j × (∀ i, X i) => update z.2 j z.1) ⁻¹' Set.univ.pi s = s j ×ˢ Set.univ.pi (update s j Set.univ) := by
    ext z
    simp only [Set.mem_preimage, Set.mem_pi, Set.mem_univ, true_implies, Set.mem_prod]
    refine ⟨fun h => ⟨by simpa using h j, fun i => ?_⟩, fun h i => ?_⟩
    · by_cases hi : i = j
      · subst hi; simp
      · simpa [hi] using h i
    · by_cases hi : i = j
      · subst hi; simpa using h.1
      · simpa [hi] using h.2 i
  rw [e, Measure.prod_prod, Measure.pi_pi, ← Finset.mul_prod_erase _ _ (Finset.mem_univ j), ← Finset.mul_prod_erase _ _ (Finset.mem_univ j)]
  simp only [update_self, measure_univ, one_mul]
  congr 1
  exact Finset.prod_congr rfl fun i hi => by rw [update_of_ne (Finset.ne_of_mem_erase hi), update_of_ne (Finset.ne_of_mem_erase hi)]

end Products

/-! ### The free energy -/

section Energy

variable {ν q : ∀ j, Measure (X j)} [∀ j, SigmaFinite (ν j)] [∀ j, IsProbabilityMeasure (q j)] {G : (∀ j, X j) → ℝ}

/-- The free energy of a product belief: minus the entropies of the blocks (relative to `ν`), minus the average of the log-potential `G`. -/
noncomputable def meanFieldEnergy (ν q : ∀ j, Measure (X j)) (G : (∀ j, X j) → ℝ) : ℝ :=
  ∑ j, ∫ x, llr (q j) (ν j) x ∂q j - ∫ x, G x ∂Measure.pi q

omit [DecidableEq J] in
/-- **The free energy is a divergence minus `log Z`**, with `p = exp G / Z`, the law `(Measure.pi ν).tilted G`. -/
theorem meanFieldEnergy_eq (h : ∀ j, q j ≪ ν j) (hl : ∀ j, Integrable (llr (q j) (ν j)) (q j)) (hG : Integrable G (Measure.pi q))
    (hZ : Integrable (fun x => Real.exp (G x)) (Measure.pi ν)) :
    klDiv (Measure.pi q) ((Measure.pi ν).tilted G) ≠ ∞ ∧
    meanFieldEnergy ν q G = (klDiv (Measure.pi q) ((Measure.pi ν).tilted G)).toReal - Real.log (∫ x, Real.exp (G x) ∂Measure.pi ν) := by
  have hac := pi_ac_pi h
  obtain ⟨h1, h2⟩ := integral_llr_pi h hl
  have hne : NeZero (Measure.pi ν) := ⟨fun h0 => IsProbabilityMeasure.ne_zero (Measure.pi q) (Measure.absolutelyContinuous_zero_iff.1 (h0 ▸ hac))⟩
  have : IsProbabilityMeasure ((Measure.pi ν).tilted G) := isProbabilityMeasure_tilted hZ
  have hac' : Measure.pi q ≪ (Measure.pi ν).tilted G := hac.trans (absolutelyContinuous_tilted hZ)
  refine ⟨klDiv_ne_top hac' (integrable_llr_tilted_right hac hG h1 hZ), ?_⟩
  rw [toReal_klDiv_of_measure_eq hac' (by simp), integral_llr_tilted_right hac hG hZ h1, h2, meanFieldEnergy]
  ring

omit [DecidableEq J] in
/-- **The free energy bounds the evidence**: it is at least `-log Z`. -/
theorem neg_log_le_meanFieldEnergy (h : ∀ j, q j ≪ ν j) (hl : ∀ j, Integrable (llr (q j) (ν j)) (q j)) (hG : Integrable G (Measure.pi q))
    (hZ : Integrable (fun x => Real.exp (G x)) (Measure.pi ν)) :
    -Real.log (∫ x, Real.exp (G x) ∂Measure.pi ν) ≤ meanFieldEnergy ν q G := by
  rw [(meanFieldEnergy_eq h hl hG hZ).2]
  linarith [ENNReal.toReal_nonneg (a := klDiv (Measure.pi q) ((Measure.pi ν).tilted G))]

omit [DecidableEq J] in
/-- The bound is attained exactly when the normalised potential is the product belief itself. -/
theorem meanFieldEnergy_eq_neg_log_iff (h : ∀ j, q j ≪ ν j) (hl : ∀ j, Integrable (llr (q j) (ν j)) (q j)) (hG : Integrable G (Measure.pi q))
    (hZ : Integrable (fun x => Real.exp (G x)) (Measure.pi ν)) :
    meanFieldEnergy ν q G = -Real.log (∫ x, Real.exp (G x) ∂Measure.pi ν) ↔ Measure.pi q = (Measure.pi ν).tilted G := by
  obtain ⟨h1, h2⟩ := meanFieldEnergy_eq h hl hG hZ
  have hne : NeZero (Measure.pi ν) :=
    ⟨fun h0 => IsProbabilityMeasure.ne_zero (Measure.pi q) (Measure.absolutelyContinuous_zero_iff.1 (h0 ▸ pi_ac_pi h))⟩
  have : IsProbabilityMeasure ((Measure.pi ν).tilted G) := isProbabilityMeasure_tilted hZ
  rw [h2, sub_eq_neg_self, ENNReal.toReal_eq_zero_iff, or_iff_left h1, klDiv_eq_zero_iff]

end Energy

/-! ### The update of one block -/

section Update

variable {ν q : ∀ j, Measure (X j)} [∀ j, SigmaFinite (ν j)] [∀ j, IsProbabilityMeasure (q j)] {G : (∀ j, X j) → ℝ} {j : J}

/-- The average of `G` over the other blocks, as a function of block `j`. Block `j` of the draw from `q` is overwritten, so `q j` does not matter. -/
noncomputable def coordField (q : ∀ j, Measure (X j)) (G : (∀ j, X j) → ℝ) (j : J) (x : X j) : ℝ := ∫ y, G (update y j x) ∂Measure.pi q

instance (r : Measure (X j)) [IsProbabilityMeasure r] (i : J) : IsProbabilityMeasure (update q j r i) := by
  by_cases h : i = j
  · subst h; simpa
  · simpa [h] using (inferInstance : IsProbabilityMeasure (q i))

omit [∀ j, SigmaFinite (ν j)] in
/-- The average of `G` with `q j` replaced by `r` is the average of the field under `r`. -/
theorem integral_coordField (r : Measure (X j)) [IsProbabilityMeasure r] (hG : Integrable G (Measure.pi (update q j r))) :
    Integrable (coordField q G j) r ∧ ∫ x, G x ∂Measure.pi (update q j r) = ∫ x, coordField q G j x ∂r := by
  rw [← map_overwrite] at hG ⊢
  have h1 := (integrable_map_measure hG.aestronglyMeasurable (measurable_overwrite j).aemeasurable).1 hG
  refine ⟨h1.integral_prod_left, ?_⟩
  rw [integral_map (measurable_overwrite j).aemeasurable hG.aestronglyMeasurable]
  exact integral_prod _ h1

/-- The free energy as a function of the law of block `j`: a divergence from the best law, plus terms without it. -/
theorem meanFieldEnergy_update (r : Measure (X j)) [IsProbabilityMeasure r] (hr : r ≪ ν j) (hl : Integrable (llr r (ν j)) r)
    (hG : Integrable G (Measure.pi (update q j r))) (hZ : Integrable (fun x => Real.exp (coordField q G j x)) (ν j)) :
    klDiv r ((ν j).tilted (coordField q G j)) ≠ ∞ ∧
    meanFieldEnergy ν (update q j r) G = (klDiv r ((ν j).tilted (coordField q G j))).toReal +
      (∑ i ∈ Finset.univ.erase j, ∫ x, llr (q i) (ν i) x ∂q i - Real.log (∫ x, Real.exp (coordField q G j x) ∂ν j)) := by
  obtain ⟨h1, h2⟩ := integral_coordField r hG
  have hne : NeZero (ν j) := ⟨fun h0 => IsProbabilityMeasure.ne_zero r (Measure.absolutelyContinuous_zero_iff.1 (h0 ▸ hr))⟩
  have : IsProbabilityMeasure ((ν j).tilted (coordField q G j)) := isProbabilityMeasure_tilted hZ
  have hac' : r ≪ (ν j).tilted (coordField q G j) := hr.trans (absolutelyContinuous_tilted hZ)
  refine ⟨klDiv_ne_top hac' (integrable_llr_tilted_right hr h1 hl hZ), ?_⟩
  have e : ∑ i ∈ Finset.univ.erase j, ∫ x, llr (update q j r i) (ν i) x ∂update q j r i =
      ∑ i ∈ Finset.univ.erase j, ∫ x, llr (q i) (ν i) x ∂q i :=
    Finset.sum_congr rfl fun i hi => by rw [update_of_ne (Finset.ne_of_mem_erase hi)]
  rw [toReal_klDiv_of_measure_eq hac' (by simp), integral_llr_tilted_right hr h1 hZ hl, meanFieldEnergy, h2,
    ← Finset.add_sum_erase _ _ (Finset.mem_univ j), e, update_self]
  ring

/-- The best law for block `j`: proportional to `exp` of the averaged log-potential. -/
noncomputable def bestBlock (ν q : ∀ j, Measure (X j)) (G : (∀ j, X j) → ℝ) (j : J) : Measure (X j) := (ν j).tilted (coordField q G j)

/-- **The mean-field update is the best one.** With the other blocks fixed no law of block `j` has a smaller free energy than
`bestBlock`, and only `bestBlock` attains it. In particular the update never raises the free energy (`r = q j`). -/
theorem meanFieldEnergy_update_le [NeZero (ν j)] (hZ : Integrable (fun x => Real.exp (coordField q G j x)) (ν j))
    (hB : Integrable G (Measure.pi (update q j (bestBlock ν q G j)))) (r : Measure (X j)) [IsProbabilityMeasure r] (hr : r ≪ ν j)
    (hl : Integrable (llr r (ν j)) r) (hG : Integrable G (Measure.pi (update q j r))) :
    meanFieldEnergy ν (update q j (bestBlock ν q G j)) G ≤ meanFieldEnergy ν (update q j r) G ∧
    (meanFieldEnergy ν (update q j r) G = meanFieldEnergy ν (update q j (bestBlock ν q G j)) G ↔ r = bestBlock ν q G j) := by
  have hP : IsProbabilityMeasure (bestBlock ν q G j) := isProbabilityMeasure_tilted hZ
  have hac : bestBlock ν q G j ≪ ν j := tilted_absolutelyContinuous _ _
  have hi := (integral_coordField (bestBlock ν q G j) hB).1
  have hll : llr (bestBlock ν q G j) (ν j) =ᵐ[bestBlock ν q G j] _ := hac.ae_le (log_rnDeriv_tilted_left_self hZ)
  have hlB : Integrable (llr (bestBlock ν q G j) (ν j)) (bestBlock ν q G j) :=
    (hi.sub (integrable_const (Real.log (∫ x, Real.exp (coordField q G j x) ∂ν j)))).congr hll.symm
  have h1 := (meanFieldEnergy_update (bestBlock ν q G j) hac hlB hB hZ).2
  obtain ⟨h3, h2⟩ := meanFieldEnergy_update r hr hl hG hZ
  change klDiv r (bestBlock ν q G j) ≠ ∞ at h3
  rw [← bestBlock, klDiv_self, ENNReal.toReal_zero, zero_add] at h1
  rw [← bestBlock] at h2
  rw [h1, h2]
  refine ⟨le_add_of_nonneg_left ENNReal.toReal_nonneg, ?_⟩
  rw [add_eq_right, ENNReal.toReal_eq_zero_iff, or_iff_left h3, klDiv_eq_zero_iff]

omit [∀ j, SigmaFinite (ν j)] [∀ j, IsProbabilityMeasure (q j)] in
/-- One message per factor: the field of a sum of log-potentials is the sum of their fields, so `exp` of it is a product of messages. -/
theorem coordField_sum {A : Type*} [Fintype A] (g : A → (∀ j, X j) → ℝ) (x : X j)
    (hg : ∀ a, Integrable (fun y => g a (update y j x)) (Measure.pi q)) :
    Real.exp (coordField q (fun x => ∑ a, g a x) j x) = ∏ a, Real.exp (coordField q (g a) j x) := by
  rw [← Real.exp_sum]
  congr 1
  exact integral_finsetSum _ fun a _ => hg a

omit [∀ j, SigmaFinite (ν j)] [∀ j, IsProbabilityMeasure (q j)] in
/-- A factor without block `j` sends it a constant. -/
theorem coordField_const {g : (∀ j, X j) → ℝ} (h : ∀ y x, g (update y j x) = g y) (x : X j) : coordField q g j x = ∫ y, g y ∂Measure.pi q := by
  simp only [coordField, h]

end Update

/-! ### A linear-Gaussian factor -/

section Linear

variable {ι : Type} [Fintype ι] [DecidableEq ι] {q : ∀ j, Measure (X j)} [∀ j, IsProbabilityMeasure (q j)] {j : J}

/-- The message of a factor `N(r; 0, Q)` whose residual is `r = u x + s y`, with `s` free of block `j`: the density at the residual with `s`
replaced by its mean, times a constant. The spread of the other inputs only enters the constant. -/
theorem coordField_linear {Q : Matrix ι ι ℝ} (hQ : Q.PosDef) (u : X j → ι → ℝ) (s : (∀ j, X j) → ι → ℝ)
    (hs : ∀ y x, s (update y j x) = s y) (h2 : ∀ i, MemLp (fun y => s y i) 2 (Measure.pi q)) (x : X j) :
    Real.exp (coordField q (fun y => Real.log (normalDensity Q (u (y j) + s y))) j x) =
      Real.exp (-(Q⁻¹ * covResidual (Measure.pi q) (fun _ => 1) s).trace / 2) *
        normalDensity Q (u x + fun i => ∫ y, s y i ∂Measure.pi q) := by
  set P := Measure.pi q with hP
  have hr : ∀ i, MemLp (fun y => (u x + s y) i) 2 P := fun i => (memLp_const (u x i)).add (h2 i)
  have hm : meanResidual P (fun _ => 1) (fun y => u x + s y) = u x + fun i => ∫ y, s y i ∂P := by
    funext i
    simp only [meanResidual, one_mul, Pi.add_apply]
    rw [integral_add (integrable_const _) ((h2 i).integrable one_le_two)]
    simp
  have hc : covResidual P (fun _ => 1) (fun y => u x + s y) = covResidual P (fun _ => 1) s := by
    ext i k
    simp only [covResidual, of_apply, hm]
    simp [meanResidual]
  obtain ⟨a, b⟩ := integral_quadratic (ν := P) (ρ := fun _ => 1) (r := fun y => u x + s y) Q⁻¹ (by simp) (integrable_const _)
    (fun i => by simpa using (hr i).integrable one_le_two) (fun i k => by simpa [Pi.mul_def] using (hr i).integrable_mul (hr k))
  rw [hm, hc] at b
  simp only [one_mul] at a b
  rw [← Real.exp_log (normalDensity_pos hQ (u x + fun i => ∫ y, s y i ∂P)), ← Real.exp_add]
  congr 1
  simp only [coordField, update_self, hs, log_normalDensity hQ]
  have a' : Integrable (fun y => -((u x + s y) ⬝ᵥ Q⁻¹ *ᵥ (u x + s y)) / 2) P := a.neg.div_const 2
  rw [integral_sub a' (integrable_const _), integral_div, integral_neg, b]
  simp
  ring

end Linear

end Lenticulum
