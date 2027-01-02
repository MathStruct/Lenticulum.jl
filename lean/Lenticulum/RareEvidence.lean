import Lenticulum.ConditionalVariation
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Probability.Kernel.Composition.IntegralCompProd

/-!
# Rare evidence: shrinking neighbourhoods of a query

Vault note: `vault/Research Questions/Rare Evidence and Shrinking Neighbourhoods.md`, for `RQ-018 Compatible Conditional Measures`. The truth is a joint law `μ ⊗ κ` of
evidence and answer, the model a finite measure `q`. The query is a point `x₀`; the model is asked for the answer given a neighbourhood of it.

* `smoothing_bias`: the neighbourhood is not a point. The error is at most the oscillation of `κ` in `W₁`; no model and no mass enters.
* `model_error`: the joint law is only approximate. The error is at most `D δ / max (p A) (q A)`; no regularity enters. `total_error` adds the two.
* `ball_error`, `mass_error`, `rate`, `uniform_rate`: with coverage `μ (ball r) ≥ c r ^ d` and a Hölder condition of order `β` at `x₀`, the error in terms of the mass,
  and `2 L (D δ / (c L)) ^ (β / (β + d))` at the best radius.
* `lower_bound`, `rate_optimal`: the exponent is the best one for any method that sees only a joint law within `δ`.
* `any_answer_inside`, `no_bound_without_coverage`, `two_point_counterexample`: without coverage, wrong by the full distance at every radius, at a joint error as small as
  one likes. `no_bound_without_regularity`: an exact model and full coverage are not enough either. `version_unique`: continuity and mass in every ball fix the version.
* `soft_bias`, `soft_model_error`, `soft_error`: a joint error in `W₁` needs a soft neighbourhood, and costs one more power of the radius. `hard_ball_jumps`: a hard ball fails.

`W₁` is used in its dual form throughout (`W1Le`). A transport plan gives it (`W1Le.of_coupling`); the converse, the duality theorem, is not in Mathlib and is not used.
-/

open MeasureTheory ProbabilityTheory Set Metric

namespace Lenticulum.RareEvidence

variable {X Y : Type*} [MeasurableSpace X] [MeasurableSpace Y]

/-- The law of the answer, given that the evidence lies in `A`. -/
noncomputable def answerGiven (p : Measure (X × Y)) (A : Set X) : Measure Y := (p[|A ×ˢ univ]).map Prod.snd

/-- The mass of the evidence `A`. -/
noncomputable def evidenceMass (p : Measure (X × Y)) (A : Set X) : ℝ := p.real (A ×ˢ univ)

/-- The two laws differ by at most `δ` on every event: a bound on the total variation. -/
def TVLe {Ω : Type*} [MeasurableSpace Ω] (p q : Measure Ω) (δ : ℝ) : Prop := ∀ B, MeasurableSet B → |p.real B - q.real B| ≤ δ

/-- `W₁ ≤ c` in its dual form: the integrals of a bounded function with Lipschitz constant 1 differ by at most `c`. -/
def W1Le [PseudoMetricSpace Y] (μ ν : Measure Y) (c : ℝ) : Prop :=
  ∀ f : Y → ℝ, LipschitzWith 1 f → (∃ C, ∀ y, |f y| ≤ C) → |∫ y, f y ∂μ - ∫ y, f y ∂ν| ≤ c

theorem TVLe.symm {Ω : Type*} [MeasurableSpace Ω] {p q : Measure Ω} {δ : ℝ} (h : TVLe p q δ) : TVLe q p δ := fun B hB => by
  rw [abs_sub_comm]; exact h B hB

section Dual

variable [PseudoMetricSpace Y] {μ ν ρ : Measure Y} {a b c : ℝ}

theorem W1Le.symm (h : W1Le μ ν c) : W1Le ν μ c := fun f hf hb => by rw [abs_sub_comm]; exact h f hf hb

theorem W1Le.trans (h : W1Le μ ν a) (h' : W1Le ν ρ b) : W1Le μ ρ (a + b) := fun f hf hb =>
  (abs_sub_le _ _ _).trans (add_le_add (h f hf hb) (h' f hf hb))

theorem W1Le.mono (h : W1Le μ ν a) (hab : a ≤ b) : W1Le μ ν b := fun f hf hb => (h f hf hb).trans hab

theorem W1Le.refl (μ : Measure Y) : W1Le μ μ 0 := fun f _ _ => by simp

variable [OpensMeasurableSpace Y]

theorem integrable_of_bounded [IsFiniteMeasure μ] {f : Y → ℝ} (hf : LipschitzWith 1 f) (hb : ∃ C, ∀ y, |f y| ≤ C) : Integrable f μ := by
  obtain ⟨C, hC⟩ := hb
  exact Integrable.of_bound hf.continuous.measurable.aestronglyMeasurable C (ae_of_all _ hC)

/-- **A transport plan of cost `c` gives the bound** (the easy half of the Kantorovich–Rubinstein duality). -/
theorem W1Le.of_coupling (π : Measure (Y × Y)) [IsFiniteMeasure π] (h1 : π.map Prod.fst = μ) (h2 : π.map Prod.snd = ν)
    (hi : Integrable (fun z => dist z.1 z.2) π) (hc : ∫ z, dist z.1 z.2 ∂π ≤ c) : W1Le μ ν c := fun f hf hb => by
  have hm := hf.continuous.measurable
  have hbd : ∀ g : Y × Y → Y, Measurable g → Integrable (fun z => f (g z)) π := fun g hg => by
    obtain ⟨C, hC⟩ := hb
    exact Integrable.of_bound (hm.comp hg).aestronglyMeasurable C (ae_of_all _ fun z => hC _)
  rw [← h1, ← h2, integral_map measurable_fst.aemeasurable hm.aestronglyMeasurable, integral_map measurable_snd.aemeasurable hm.aestronglyMeasurable,
    ← integral_sub (hbd _ measurable_fst) (hbd _ measurable_snd)]
  refine (abs_integral_le_integral_abs).trans ((integral_mono ((hbd _ measurable_fst).sub (hbd _ measurable_snd)).abs hi fun z => ?_).trans hc)
  simpa [Real.dist_eq] using hf.dist_le_mul z.1 z.2

end Dual

/-! ### Conditioning on a set of evidence -/

theorem evidenceMass_compProd (μ : Measure X) [IsFiniteMeasure μ] (κ : Kernel X Y) [IsMarkovKernel κ] {A : Set X} (hA : MeasurableSet A) :
    evidenceMass (μ ⊗ₘ κ) A = μ.real A := by
  simp [evidenceMass, Measure.real, Measure.compProd_apply_prod hA MeasurableSet.univ]

theorem isProbabilityMeasure_answerGiven {p : Measure (X × Y)} [IsFiniteMeasure p] {A : Set X} (h : 0 < evidenceMass p A) :
    IsProbabilityMeasure (answerGiven p A) := by
  have : p (A ×ˢ univ) ≠ 0 := fun h0 => by simp [evidenceMass, Measure.real, h0] at h
  have := cond_isProbabilityMeasure (μ := p) this
  exact (Measure.isProbabilityMeasure_map_iff measurable_snd.aemeasurable).mpr this

theorem answerGiven_real {p : Measure (X × Y)} {A : Set X} (hA : MeasurableSet A) {B : Set Y} (hB : MeasurableSet B) :
    (answerGiven p A).real B = p.real (A ×ˢ B) / evidenceMass p A := by
  rw [answerGiven, map_measureReal_apply measurable_snd hB, ConditionalVariation.cond_real_eq p (hA.prod .univ), evidenceMass]
  congr 2; ext z; simp

/-- For the joint law `μ ⊗ κ` the answer given `A` has the mean of `x ↦ ∫ f dκ(x)` over `A`. -/
theorem integral_answerGiven {μ : Measure X} [IsFiniteMeasure μ] {κ : Kernel X Y} [IsMarkovKernel κ] {A : Set X} (hA : MeasurableSet A)
    {f : Y → ℝ} (hf : Measurable f) {C : ℝ} (hC : ∀ y, |f y| ≤ C) :
    ∫ y, f y ∂(answerGiven (μ ⊗ₘ κ) A) = ∫ x, ∫ y, f y ∂(κ x) ∂(μ[|A]) := by
  have hi : Integrable (fun z : X × Y => f z.2) (μ ⊗ₘ κ) := Integrable.of_bound (hf.comp measurable_snd).aestronglyMeasurable C (ae_of_all _ fun z => hC _)
  have h1 : (μ ⊗ₘ κ) (A ×ˢ univ) = μ A := by simp [Measure.compProd_apply_prod hA MeasurableSet.univ]
  rw [answerGiven, integral_map measurable_snd.aemeasurable hf.aestronglyMeasurable, ProbabilityTheory.cond, ProbabilityTheory.cond, integral_smul_measure,
    integral_smul_measure, h1, Measure.setIntegral_compProd hA MeasurableSet.univ hi.integrableOn]
  simp

section Metric

variable [PseudoMetricSpace Y] [OpensMeasurableSpace Y] {μ : Measure X} [IsFiniteMeasure μ] {κ : Kernel X Y} [IsMarkovKernel κ] {A : Set X}

/-- **Smoothing bias.** If the conditional laws at the evidence in `A` are within `ω` of the target `ν`, so is the law given `A`. Neither the mass of `A` nor
a model enters. -/
theorem smoothing_bias (hA : MeasurableSet A) (hm : 0 < μ.real A) {ν : Measure Y} {ω : ℝ} (hω : ∀ x ∈ A, W1Le (κ x) ν ω) :
    W1Le (answerGiven (μ ⊗ₘ κ) A) ν ω := fun f hf hb => by
  obtain ⟨C, hC⟩ := hb
  have := cond_isProbabilityMeasure (μ := μ) (s := A) fun h0 => by simp [Measure.real, h0] at hm
  have hfm := hf.continuous.measurable
  have hF : Integrable (fun x => ∫ y, f y ∂(κ x)) (μ[|A]) :=
    Integrable.of_bound (hfm.stronglyMeasurable.integral_kernel (κ := κ)).aestronglyMeasurable C (ae_of_all _ fun x => by
      simpa using norm_integral_le_of_norm_le_const (μ := κ x) (f := f) (C := C) (ae_of_all _ hC))
  rw [integral_answerGiven hA hfm hC]
  have := norm_integral_le_of_norm_le_const (μ := μ[|A]) (f := fun x => ∫ y, f y ∂(κ x) - ∫ y, f y ∂ν) (C := ω)
    ((ae_cond_mem hA).mono fun x hx => hω x hx f hf ⟨C, hC⟩)
  rwa [integral_sub hF (integrable_const _), integral_const, probReal_univ, one_smul, mul_one] at this

omit [IsFiniteMeasure μ] in
/-- **Model error.** Two joint laws within `δ`, whose answers to `A` lie in a set of diameter `D`: the laws given `A` are within `D δ / max (p A) (q A)`. No
regularity is used. -/
theorem model_error {p q : Measure (X × Y)} [IsFiniteMeasure p] [IsFiniteMeasure q] {δ D : ℝ} (h : TVLe p q δ) (hA : MeasurableSet A)
    (hp : 0 < evidenceMass p A) (hq : 0 < evidenceMass q A) {S : Set Y} (hS : MeasurableSet S) (hD : 0 ≤ D) (hSD : ∀ y ∈ S, ∀ y' ∈ S, dist y y' ≤ D)
    (hpS : p (A ×ˢ Sᶜ) = 0) (hqS : q (A ×ˢ Sᶜ) = 0) :
    W1Le (answerGiven q A) (answerGiven p A) (D * (δ / max (evidenceMass p A) (evidenceMass q A))) := fun f hf ⟨C, hC⟩ => by
  have := isProbabilityMeasure_answerGiven hp
  have := isProbabilityMeasure_answerGiven hq
  have hle : TVLe (answerGiven p A) (answerGiven q A) (δ / max (evidenceMass p A) (evidenceMass q A)) := fun B hB => by
    rw [answerGiven, answerGiven, map_measureReal_apply measurable_snd hB, map_measureReal_apply measurable_snd hB]
    exact ConditionalVariation.cond_real_sub_le_max h (hA.prod .univ) hp hq (measurable_snd hB)
  have hbdd : BddBelow (f '' S) := ⟨-C, by rintro _ ⟨y, _, rfl⟩; exact (abs_le.mp (hC y)).1⟩
  have hrange : ∀ y ∈ S, f y ∈ Icc (sInf (f '' S)) (sInf (f '' S) + D) := fun y hy =>
    ⟨csInf_le hbdd ⟨y, hy, rfl⟩, by
      rw [← sub_le_iff_le_add]
      refine le_csInf ⟨_, y, hy, rfl⟩ ?_
      rintro _ ⟨y', hy', rfl⟩
      have h1 := hf.dist_le_mul y y'
      rw [Real.dist_eq, NNReal.coe_one, one_mul] at h1
      linarith [le_abs_self (f y - f y'), hSD y hy y' hy']⟩
  have hae : ∀ r : Measure (X × Y), r (A ×ˢ Sᶜ) = 0 → ∀ᵐ y ∂(answerGiven r A), f y ∈ Icc (sInf (f '' S)) (sInf (f '' S) + D) := fun r hr => by
    have h0 : answerGiven r A Sᶜ = 0 := by
      rw [answerGiven, Measure.map_apply measurable_snd hS.compl, cond_apply (hA.prod .univ)]
      have : A ×ˢ univ ∩ Prod.snd ⁻¹' Sᶜ = A ×ˢ Sᶜ := by ext z; simp
      rw [this, hr, mul_zero]
    exact (measure_eq_zero_iff_ae_notMem.mp h0).mono fun y hy => hrange y (by simpa using hy)
  rw [abs_sub_comm]
  exact ConditionalVariation.integral_sub_le hle hf.continuous.measurable hD (hae p hpS) (hae q hqS)

/-- **The two errors add up**: the model's answer to a neighbourhood against the exact answer at the point. -/
theorem total_error (hA : MeasurableSet A) {ν : Measure Y} {ω : ℝ} (hω : ∀ x ∈ A, W1Le (κ x) ν ω) {q : Measure (X × Y)} [IsFiniteMeasure q] {δ D m : ℝ}
    (h : TVLe (μ ⊗ₘ κ) q δ) (hδ : δ < m) (hm : m ≤ μ.real A) {S : Set Y} (hS : MeasurableSet S) (hD : 0 ≤ D) (hSD : ∀ y ∈ S, ∀ y' ∈ S, dist y y' ≤ D)
    (hpS : (μ ⊗ₘ κ) (A ×ˢ Sᶜ) = 0) (hqS : q (A ×ˢ Sᶜ) = 0) :
    0 < evidenceMass q A ∧ W1Le (answerGiven q A) ν (ω + D * (δ / m)) := by
  have h1 := h _ (hA.prod .univ)
  have hδ0 : 0 ≤ δ := (abs_nonneg _).trans h1
  have hp : m ≤ evidenceMass (μ ⊗ₘ κ) A := by rwa [evidenceMass_compProd μ κ hA]
  have hq : 0 < evidenceMass q A := by unfold evidenceMass at hp ⊢; linarith [(abs_le.mp h1).2]
  refine ⟨hq, ?_⟩
  rw [add_comm]
  refine W1Le.trans (W1Le.mono (model_error h hA (by linarith) hq hS hD hSD hpS hqS) ?_) (smoothing_bias hA (by linarith) hω)
  exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left hδ0 (by linarith) (hp.trans (le_max_left _ _))) hD

end Metric

/-! ### Shrinking balls: coverage, regularity and the rate -/

section Rate

variable [PseudoMetricSpace X]

/-- **Coverage** of `x₀`: the ball of radius `r ≤ R` has at least the mass `c r ^ d`. For a density bounded below near `x₀`, `d` is the dimension. -/
def Covered (μ : Measure X) (x₀ : X) (c d R : ℝ) : Prop := ∀ r, 0 < r → r ≤ R → c * r ^ d ≤ μ.real (closedBall x₀ r)

/-- **Regularity** at `x₀`: within the radius `R` the conditional law moves by at most `L (dist x x₀) ^ β` in `W₁`. -/
def RegularAt [PseudoMetricSpace Y] (κ : Kernel X Y) (x₀ : X) (L β R : ℝ) : Prop := ∀ x ∈ closedBall x₀ R, W1Le (κ x) (κ x₀) (L * dist x x₀ ^ β)

variable [OpensMeasurableSpace X] [PseudoMetricSpace Y] [OpensMeasurableSpace Y] {μ : Measure X} [IsFiniteMeasure μ] {κ : Kernel X Y} [IsMarkovKernel κ]
  {x₀ : X} {c d R L β : ℝ} {q : Measure (X × Y)} [IsFiniteMeasure q] {δ D r : ℝ} {S : Set Y}

/-- **Bias plus model error on a ball**, with the mass of the ball. -/
theorem ball_error (hκ : RegularAt κ x₀ L β R) (hL : 0 ≤ L) (hβ : 0 ≤ β) (hrR : r ≤ R) (h : TVLe (μ ⊗ₘ κ) q δ)
    (hδ : δ < μ.real (closedBall x₀ r)) (hS : MeasurableSet S) (hD : 0 ≤ D) (hSD : ∀ y ∈ S, ∀ y' ∈ S, dist y y' ≤ D)
    (hpS : (μ ⊗ₘ κ) (closedBall x₀ r ×ˢ Sᶜ) = 0) (hqS : q (closedBall x₀ r ×ˢ Sᶜ) = 0) :
    0 < evidenceMass q (closedBall x₀ r) ∧
      W1Le (answerGiven q (closedBall x₀ r)) (κ x₀) (L * r ^ β + D * (δ / μ.real (closedBall x₀ r))) :=
  total_error isClosed_closedBall.measurableSet (fun x hx => (hκ x (closedBall_subset_closedBall hrR hx)).mono
    (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow dist_nonneg hx hβ) hL)) h hδ le_rfl hS hD hSD hpS hqS

/-- **The rate in the mass `m` of the neighbourhood**: coverage bounds the radius, so the bias is at most `L (m / c) ^ (β / d)`. -/
theorem mass_error (hκ : RegularAt κ x₀ L β R) (hμ : Covered μ x₀ c d R) (hL : 0 ≤ L) (hβ : 0 ≤ β) (hc : 0 < c) (hd : 0 < d) (hr : 0 < r) (hrR : r ≤ R)
    (h : TVLe (μ ⊗ₘ κ) q δ) {m : ℝ} (hm : m = μ.real (closedBall x₀ r)) (hδ : δ < m) (hS : MeasurableSet S) (hD : 0 ≤ D)
    (hSD : ∀ y ∈ S, ∀ y' ∈ S, dist y y' ≤ D) (hpS : (μ ⊗ₘ κ) (closedBall x₀ r ×ˢ Sᶜ) = 0) (hqS : q (closedBall x₀ r ×ˢ Sᶜ) = 0) :
    W1Le (answerGiven q (closedBall x₀ r)) (κ x₀) (L * (m / c) ^ (β / d) + D * (δ / m)) := by
  subst hm
  refine (ball_error hκ hL hβ hrR h hδ hS hD hSD hpS hqS).2.mono (add_le_add_left (mul_le_mul_of_nonneg_left ?_ hL) _)
  have h1 : r ^ d ≤ μ.real (closedBall x₀ r) / c := by rw [le_div_iff₀ hc, mul_comm]; exact hμ r hr hrR
  calc r ^ β = (r ^ d) ^ (β / d) := by rw [← Real.rpow_mul hr.le, mul_div_cancel₀ _ hd.ne']
    _ ≤ _ := Real.rpow_le_rpow (by positivity) h1 (by positivity)

/-- The radius at which the two bounds agree. -/
theorem balanced_radius (hL : 0 < L) (hc : 0 < c) (hD : 0 < D) (hδ : 0 < δ) (hs : 0 < β + d) (hr : r = (D * δ / (c * L)) ^ (1 / (β + d))) :
    0 < r ∧ r ^ β = (D * δ / (c * L)) ^ (β / (β + d)) ∧ D * (δ / (c * r ^ d)) = L * r ^ β := by
  have ht : 0 < D * δ / (c * L) := by positivity
  have hr0 : 0 < r := hr ▸ Real.rpow_pos_of_pos ht _
  have h1 : r ^ (β + d) = D * δ / (c * L) := by rw [hr, ← Real.rpow_mul ht.le, one_div_mul_cancel hs.ne', Real.rpow_one]
  refine ⟨hr0, by rw [hr, ← Real.rpow_mul ht.le]; congr 1; ring, ?_⟩
  rw [Real.rpow_add hr0] at h1
  have hb := Real.rpow_pos_of_pos hr0 β
  have hdd := Real.rpow_pos_of_pos hr0 d
  field_simp at h1 ⊢
  linarith

/-- **The rate at the best radius** is `δ ^ (β / (β + d))`. The condition `hsmall` keeps
the bound below `2 D`; no two laws on `S` are further apart than `D`. -/
theorem rate (hκ : RegularAt κ x₀ L β R) (hμ : Covered μ x₀ c d R) (hL : 0 < L) (hβ : 0 ≤ β) (hc : 0 < c) (hs : 0 < β + d) (hD : 0 < D) (hδ : 0 < δ)
    (h : TVLe (μ ⊗ₘ κ) q δ) (hr : r = (D * δ / (c * L)) ^ (1 / (β + d))) (hrR : r ≤ R) (hsmall : L * (D * δ / (c * L)) ^ (β / (β + d)) < D)
    (hS : MeasurableSet S) (hSD : ∀ y ∈ S, ∀ y' ∈ S, dist y y' ≤ D)
    (hpS : (μ ⊗ₘ κ) (closedBall x₀ r ×ˢ Sᶜ) = 0) (hqS : q (closedBall x₀ r ×ˢ Sᶜ) = 0) :
    0 < evidenceMass q (closedBall x₀ r) ∧ W1Le (answerGiven q (closedBall x₀ r)) (κ x₀) (2 * L * (D * δ / (c * L)) ^ (β / (β + d))) := by
  obtain ⟨hr0, h1, h2⟩ := balanced_radius hL hc hD hδ hs hr
  have hcr : 0 < c * r ^ d := mul_pos hc (Real.rpow_pos_of_pos hr0 d)
  have hδc : δ < c * r ^ d := by
    rw [← h1, ← h2] at hsmall
    have : δ / (c * r ^ d) < 1 := by by_contra hge; push Not at hge; nlinarith
    rwa [div_lt_one hcr] at this
  have hcov := hμ r hr0 hrR
  obtain ⟨h3, h4⟩ := ball_error hκ hL.le hβ hrR h (hδc.trans_le hcov) hS hD.le hSD hpS hqS
  refine ⟨h3, h4.mono ?_⟩
  have h5 : D * (δ / μ.real (closedBall x₀ r)) ≤ D * (δ / (c * r ^ d)) := mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left hδ.le hcr hcov) hD.le
  rw [h2] at h5
  rw [← h1]; linarith

/-- **One bound for all queries of a domain `K`**, if coverage and regularity hold there with the same constants. The radius is the same everywhere. -/
theorem uniform_rate {K : Set X} (hκ : ∀ x₀ ∈ K, RegularAt κ x₀ L β R) (hμ : ∀ x₀ ∈ K, Covered μ x₀ c d R) (hL : 0 < L) (hβ : 0 ≤ β) (hc : 0 < c)
    (hs : 0 < β + d) (hD : 0 < D) (hYD : ∀ y y' : Y, dist y y' ≤ D) (hδ : 0 < δ) (h : TVLe (μ ⊗ₘ κ) q δ)
    (hr : r = (D * δ / (c * L)) ^ (1 / (β + d))) (hrR : r ≤ R) (hsmall : L * (D * δ / (c * L)) ^ (β / (β + d)) < D) :
    ∀ x₀ ∈ K, W1Le (answerGiven q (closedBall x₀ r)) (κ x₀) (2 * L * (D * δ / (c * L)) ^ (β / (β + d))) := fun x₀ hx =>
  (rate (hκ x₀ hx) (hμ x₀ hx) hL hβ hc hs hD hδ h hr hrR hsmall MeasurableSet.univ (fun y _ y' _ => hYD y y') (by simp) (by simp)).2

end Rate

/-! ### Without coverage -/

section Counterexamples

/-- Kernels that agree off `A`, and differ on it by at most `ε` on every event, give joint laws within `ε μ(A)`. -/
theorem tvLe_compProd {μ : Measure X} [IsFiniteMeasure μ] {κ η : Kernel X Y} [IsMarkovKernel κ] [IsMarkovKernel η] {A : Set X}
    {ε : ℝ} (h : ∀ x ∈ A, TVLe (κ x) (η x) ε) (h' : ∀ x ∉ A, κ x = η x) : TVLe (μ ⊗ₘ κ) (μ ⊗ₘ η) (ε * μ.real A) := fun B hB => by
  have key : ∀ ξ : Kernel X Y, IsMarkovKernel ξ → (μ ⊗ₘ ξ).real B = ∫ x, (ξ x).real (Prod.mk x ⁻¹' B) ∂μ ∧
      Integrable (fun x => (ξ x).real (Prod.mk x ⁻¹' B)) μ := fun ξ _ => by
    have hm := Kernel.measurable_kernel_prodMk_left (κ := ξ) hB
    refine ⟨?_, Integrable.of_bound hm.ennreal_toReal.aestronglyMeasurable 1 (ae_of_all _ fun x => by simp [abs_of_nonneg, measureReal_le_one])⟩
    rw [Measure.real, Measure.compProd_apply hB, ← integral_toReal hm.aemeasurable (ae_of_all _ fun x => measure_lt_top _ _)]; rfl
  obtain ⟨h1, i1⟩ := key κ inferInstance
  obtain ⟨h2, i2⟩ := key η inferInstance
  rw [h1, h2, ← integral_sub i1 i2, ← setIntegral_eq_integral_of_forall_compl_eq_zero (s := A) fun x hx => by rw [h' x hx, sub_self]]
  exact norm_setIntegral_le_of_norm_le_const (f := fun x => (κ x).real (Prod.mk x ⁻¹' B) - (η x).real (Prod.mk x ⁻¹' B)) (measure_lt_top μ A)
    fun x hx => h x hx _ (measurable_prodMk_left hB)

theorem tvLe_one (μ ν : Measure Y) [IsProbabilityMeasure μ] [IsProbabilityMeasure ν] : TVLe μ ν 1 := fun B _ => by
  rw [abs_le]
  constructor <;> linarith [measureReal_nonneg (μ := μ) (s := B), measureReal_nonneg (μ := ν) (s := B), measureReal_le_one (μ := μ) (s := B),
    measureReal_le_one (μ := ν) (s := B)]

variable [PseudoMetricSpace Y] [OpensMeasurableSpace Y]

/-- **A joint error as large as the mass of `A` allows any answer in `A`.** Some model with the right law of the evidence, within `μ(A)` of the truth, gives the
prescribed answer `ν` on `A` and on every part of `A` that has mass. -/
theorem any_answer_inside (μ : Measure X) [IsProbabilityMeasure μ] (κ : Kernel X Y) [IsMarkovKernel κ] {A : Set X} (hA : MeasurableSet A)
    (ν : Measure Y) [IsProbabilityMeasure ν] :
    ∃ η : Kernel X Y, IsMarkovKernel η ∧ TVLe (μ ⊗ₘ κ) (μ ⊗ₘ η) (μ.real A) ∧ (∀ x ∈ A, η x = ν) ∧
      ∀ A' ⊆ A, MeasurableSet A' → 0 < μ.real A' → W1Le (answerGiven (μ ⊗ₘ η) A') ν 0 := by
  classical
  have hη : ∀ x ∈ A, Kernel.piecewise hA (Kernel.const X ν) κ x = ν := fun x hx => by simp [Kernel.piecewise_apply, hx]
  refine ⟨Kernel.piecewise hA (Kernel.const X ν) κ, inferInstance, ?_, hη, fun A' hA' hm hpos => smoothing_bias hm hpos fun x hx => ?_⟩
  · have := tvLe_compProd (μ := μ) (κ := κ) (η := Kernel.piecewise hA (Kernel.const X ν) κ) (A := A) (ε := 1) (fun x _ => tvLe_one _ _)
      fun x hx => by simp [Kernel.piecewise_apply, hx]
    rwa [one_mul] at this
  · rw [hη x (hA' hx)]; exact W1Le.refl ν

/-- Two sure answers at the distance `D` have `W₁ = D`. -/
theorem dist_le_of_w1Le_dirac {a b : Y} {c : ℝ} (h : W1Le (Measure.dirac a) (Measure.dirac b) c) : dist a b ≤ c := by
  have hf : LipschitzWith 1 fun y => min (dist y b) (dist a b) := (LipschitzWith.dist_left b).min_const _
  have h1 := h _ hf ⟨dist a b, fun y => by rw [abs_of_nonneg (le_min dist_nonneg dist_nonneg)]; exact min_le_right _ _⟩
  rw [integral_dirac' _ _ hf.continuous.stronglyMeasurable, integral_dirac' _ _ hf.continuous.stronglyMeasurable] at h1
  simpa using h1

/-- **No bound without coverage.** The truth answers `a` everywhere, so there is no smoothing bias at all. If a neighbourhood `A` of the query has mass at most
`δ`, a model within `δ` of the truth is wrong by the full distance `dist b a` on `A` and on every smaller neighbourhood with mass. -/
theorem no_bound_without_coverage (μ : Measure X) [IsProbabilityMeasure μ] {A : Set X} (hA : MeasurableSet A) {δ : ℝ} (hδ : μ.real A ≤ δ) (a b : Y) :
    ∃ q : Measure (X × Y), IsProbabilityMeasure q ∧ TVLe (μ ⊗ₘ Kernel.const X (Measure.dirac a)) q δ ∧
      ∀ A' ⊆ A, MeasurableSet A' → 0 < μ.real A' → evidenceMass q A' = μ.real A' ∧ ∀ c, W1Le (answerGiven q A') (Measure.dirac a) c → dist b a ≤ c := by
  obtain ⟨η, _, h1, -, h2⟩ := any_answer_inside μ (Kernel.const X (Measure.dirac a)) hA (Measure.dirac b)
  refine ⟨μ ⊗ₘ η, inferInstance, fun B hB => (h1 B hB).trans hδ, fun A' hA' hm hpos => ⟨evidenceMass_compProd μ η hm, fun c hc => ?_⟩⟩
  simpa using dist_le_of_w1Le_dirac ((h2 A' hA' hm hpos).symm.trans hc)

/-- **The finite instance**: evidence at `0` with mass `δ`, at `1` with mass `1 - δ`, and the answers `0` and `1`. For every `δ`, however small, a model within `δ` is
wrong by 1 in every ball of radius `r < 1` around `0`, although the conditional law is constant. So no bound in terms of the joint error, the regularity and the
diameter of the answers tends to zero with the joint error. -/
theorem two_point_counterexample {δ : ℝ} (hδ : 0 < δ) (hδ1 : δ ≤ 1) :
    ∃ (μ : Measure ℝ) (q : Measure (ℝ × ℝ)), IsProbabilityMeasure μ ∧ IsProbabilityMeasure q ∧ μ {0} = ENNReal.ofReal δ ∧ μ {1} = ENNReal.ofReal (1 - δ) ∧
      TVLe (μ ⊗ₘ Kernel.const ℝ (Measure.dirac 0)) q δ ∧
      ∀ r, 0 < r → r < 1 → evidenceMass q (closedBall 0 r) = δ ∧ ∀ c, W1Le (answerGiven q (closedBall 0 r)) (Measure.dirac 0) c → 1 ≤ c := by
  let μ : Measure ℝ := ENNReal.ofReal δ • Measure.dirac 0 + ENNReal.ofReal (1 - δ) • Measure.dirac 1
  have hμ : IsProbabilityMeasure μ := ⟨by simp [μ, ← ENNReal.ofReal_add hδ.le (sub_nonneg.mpr hδ1)]⟩
  have hball : ∀ r : ℝ, 0 < r → r < 1 → μ.real (closedBall 0 r) = δ := fun r h0 h1 => by
    simp [μ, Measure.real, h0.le, not_le.mpr h1, hδ.le, isClosed_closedBall.measurableSet]
  obtain ⟨q, hq, h1, h2⟩ := no_bound_without_coverage μ (A := ball (0 : ℝ) 1) isOpen_ball.measurableSet (δ := δ)
    (by simp [μ, Measure.real, hδ.le, isOpen_ball.measurableSet]) (0 : ℝ) 1
  refine ⟨μ, q, hμ, hq, by simp [μ], by simp [μ], h1, fun r h0 hr => ?_⟩
  obtain ⟨h3, h4⟩ := h2 (closedBall 0 r) (closedBall_subset_ball hr) isClosed_closedBall.measurableSet (by rw [hball r h0 hr]; exact hδ)
  exact ⟨h3.trans (hball r h0 hr), fun c hc => by simpa using h4 c hc⟩

/-- **No bound without regularity.** The evidence `x₀` has mass zero. The conditional law is `b` at `x₀` and `a` elsewhere. The model is exact, every neighbourhood may
have as much mass as one likes, and the answer given any `A` with mass stays at the distance `dist a b` from the law at `x₀`. -/
theorem no_bound_without_regularity (μ : Measure X) [IsProbabilityMeasure μ] {x₀ : X} (hx : MeasurableSet {x₀}) (h0 : μ {x₀} = 0) (a b : Y) :
    ∃ κ : Kernel X Y, IsMarkovKernel κ ∧ κ x₀ = Measure.dirac b ∧ μ ⊗ₘ κ = μ ⊗ₘ Kernel.const X (Measure.dirac a) ∧
      ∀ A, MeasurableSet A → 0 < μ.real A → ∀ c, W1Le (answerGiven (μ ⊗ₘ κ) A) (κ x₀) c → dist a b ≤ c := by
  classical
  have hκ : Kernel.piecewise hx (Kernel.const X (Measure.dirac b)) (Kernel.const X (Measure.dirac a)) x₀ = Measure.dirac b := by simp [Kernel.piecewise_apply]
  have he : μ ⊗ₘ Kernel.piecewise hx (Kernel.const X (Measure.dirac b)) (Kernel.const X (Measure.dirac a)) = μ ⊗ₘ Kernel.const X (Measure.dirac a) :=
    Measure.compProd_congr <| (measure_eq_zero_iff_ae_notMem.mp h0).mono fun x hx' => by
      have : x ≠ x₀ := hx'
      simp [Kernel.piecewise_apply, this]
  refine ⟨_, inferInstance, hκ, he, fun A hA hpos c hc => dist_le_of_w1Le_dirac ?_⟩
  rw [he, hκ] at hc
  have h1 := smoothing_bias (κ := Kernel.const X (Measure.dirac a)) hA hpos (ν := Measure.dirac a) fun x _ => by simpa using W1Le.refl _
  rw [← zero_add c]
  exact h1.symm.trans hc

/-- **Regularity picks the version.** The joint law determines the conditional laws only up to sets of evidence without mass. If every ball around `x₀` has mass, two
versions that are both continuous in `W₁` at `x₀` give the same integrals of bounded Lipschitz functions there. -/
theorem version_unique [PseudoMetricSpace X] [OpensMeasurableSpace X] {μ : Measure X} [IsFiniteMeasure μ] {κ η : Kernel X Y} [IsMarkovKernel κ]
    [IsMarkovKernel η] (he : μ ⊗ₘ κ = μ ⊗ₘ η) {x₀ : X} (hμ : ∀ r, 0 < r → 0 < μ.real (closedBall x₀ r))
    (hκ : ∀ ε > 0, ∃ r > 0, ∀ x ∈ closedBall x₀ r, W1Le (κ x) (κ x₀) ε) (hη : ∀ ε > 0, ∃ r > 0, ∀ x ∈ closedBall x₀ r, W1Le (η x) (η x₀) ε) :
    W1Le (κ x₀) (η x₀) 0 := fun f hf hb => by
  refine le_of_forall_pos_le_add fun ε hε => ?_
  obtain ⟨r, hr, h1⟩ := hκ (ε / 2) (half_pos hε)
  obtain ⟨s, hs, h2⟩ := hη (ε / 2) (half_pos hε)
  have hm : MeasurableSet (closedBall x₀ (min r s)) := isClosed_closedBall.measurableSet
  have hpos := hμ _ (lt_min hr hs)
  have h3 := smoothing_bias hm hpos fun x hx => h1 x (closedBall_subset_closedBall (min_le_left _ _) hx)
  have h4 := smoothing_bias hm hpos fun x hx => h2 x (closedBall_subset_closedBall (min_le_right _ _) hx)
  rw [he] at h3
  have := h3.symm.trans h4 f hf hb
  linarith

end Counterexamples

/-! ### No method does better in the exponent -/

section LowerBound

/-- The law that answers `b` with the probability `t` and `a` otherwise. -/
noncomputable def mix (a b : Y) (t : ℝ) : Measure Y := ENNReal.ofReal (1 - t) • Measure.dirac a + ENNReal.ofReal t • Measure.dirac b

theorem isProbabilityMeasure_mix (a b : Y) {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 1) : IsProbabilityMeasure (mix a b t) :=
  ⟨by simp [mix, ← ENNReal.ofReal_add (sub_nonneg.mpr h1) h0]⟩

theorem mix_real_sub (a b : Y) {s t : ℝ} (hs : s ∈ Icc (0 : ℝ) 1) (ht : t ∈ Icc (0 : ℝ) 1) : TVLe (mix a b s) (mix a b t) |s - t| := fun B hB => by
  have key : ∀ u ∈ Icc (0 : ℝ) 1, (mix a b u).real B = (1 - u) * B.indicator 1 a + u * B.indicator 1 b := fun u hu => by
    have hf : ∀ y : Y, B.indicator (1 : Y → ENNReal) y ≠ ⊤ := fun y => by by_cases h : y ∈ B <;> simp [h]
    have hr : ∀ y : Y, (B.indicator (1 : Y → ENNReal) y).toReal = B.indicator (1 : Y → ℝ) y := fun y => by by_cases h : y ∈ B <;> simp [h]
    simp only [mix, Measure.real, add_apply, smul_apply, Measure.dirac_apply' _ hB, smul_eq_mul]
    rw [ENNReal.toReal_add (ENNReal.mul_ne_top ENNReal.ofReal_ne_top (hf a)) (ENNReal.mul_ne_top ENNReal.ofReal_ne_top (hf b)), ENNReal.toReal_mul,
      ENNReal.toReal_mul, ENNReal.toReal_ofReal (sub_nonneg.mpr hu.2), ENNReal.toReal_ofReal hu.1, hr, hr]
  rw [key s hs, key t ht]
  by_cases ha : a ∈ B <;> by_cases hb : b ∈ B <;> simp [ha, hb, abs_sub_comm]

variable [PseudoMetricSpace Y] [OpensMeasurableSpace Y]

theorem integral_mix (a b : Y) {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) {f : Y → ℝ} (hf : LipschitzWith 1 f) : ∫ y, f y ∂(mix a b t) = (1 - t) * f a + t * f b := by
  have hs := hf.continuous.stronglyMeasurable
  have hi : ∀ y : Y, Integrable f (Measure.dirac y) := fun y => integrable_dirac' hs (by simp)
  rw [mix, integral_add_measure ((hi a).smul_measure ENNReal.ofReal_ne_top) ((hi b).smul_measure ENNReal.ofReal_ne_top), integral_smul_measure,
    integral_smul_measure, integral_dirac' _ _ hs, integral_dirac' _ _ hs, ENNReal.toReal_ofReal (sub_nonneg.mpr ht.2), ENNReal.toReal_ofReal ht.1]
  simp

/-- For laws on two points `W₁` is the distance times the difference of the weights. -/
theorem w1Le_mix_iff (a b : Y) {s t : ℝ} (hs : s ∈ Icc (0 : ℝ) 1) (ht : t ∈ Icc (0 : ℝ) 1) {c : ℝ} :
    W1Le (mix a b s) (mix a b t) c ↔ |s - t| * dist a b ≤ c := by
  constructor
  · intro h
    have hf : LipschitzWith 1 fun y => min (dist y b) (dist a b) := (LipschitzWith.dist_left b).min_const _
    have h1 := h _ hf ⟨dist a b, fun y => by rw [abs_of_nonneg (le_min dist_nonneg dist_nonneg)]; exact min_le_right _ _⟩
    rw [integral_mix a b hs hf, integral_mix a b ht hf] at h1
    have : (1 - s) * min (dist a b) (dist a b) + s * min (dist b b) (dist a b) - ((1 - t) * min (dist a b) (dist a b) + t * min (dist b b) (dist a b)) =
        -((s - t) * dist a b) := by simp; ring
    rwa [this, abs_neg, abs_mul, abs_of_nonneg dist_nonneg] at h1
  · intro h f hf _
    rw [integral_mix a b hs hf, integral_mix a b ht hf]
    have h1 := hf.dist_le_mul a b
    rw [Real.dist_eq, NNReal.coe_one, one_mul] at h1
    calc |(1 - s) * f a + s * f b - ((1 - t) * f a + t * f b)| = |s - t| * |f a - f b| := by rw [← abs_mul, ← abs_neg]; congr 1; ring
      _ ≤ |s - t| * dist a b := mul_le_mul_of_nonneg_left h1 (abs_nonneg _)
      _ ≤ c := h

/-- **Two regular worlds that a joint error `δ` cannot tell apart.** Both have the evidence `μ`, one answers `a` everywhere, the other shifts at `x₀` the weight
`L r ^ β / D` to `b`, less further away. If the ball of radius `r` has mass at most `C r ^ d`, their joint laws are within `L C r ^ (β + d) / D`, but whatever answer
`ν` is given at `x₀`, it is off by at least `L r ^ β / 2` in one of them. -/
theorem lower_bound [PseudoMetricSpace X] [OpensMeasurableSpace X] (μ : Measure X) [IsProbabilityMeasure μ] (x₀ : X) {L β C d r : ℝ} (hL : 0 ≤ L) (hβ : 0 < β)
    (hr : 0 < r) {a b : Y} (hD : 0 < dist a b) (hsmall : L * r ^ β ≤ dist a b) (hC : μ.real (closedBall x₀ r) ≤ C * r ^ d) :
    ∃ κ : Kernel X Y, IsMarkovKernel κ ∧ (∀ x, W1Le (κ x) (κ x₀) (L * dist x x₀ ^ β)) ∧ (∀ x, ∃ t ∈ Icc (0 : ℝ) 1, κ x = mix a b t) ∧
      TVLe (μ ⊗ₘ Kernel.const X (Measure.dirac a)) (μ ⊗ₘ κ) (L * C * r ^ (β + d) / dist a b) ∧
      ∀ (ν : Measure Y) (e : ℝ), W1Le ν (Measure.dirac a) e → W1Le ν (κ x₀) e → L * r ^ β / 2 ≤ e := by
  let h : X → ℝ := fun x => L * max 0 (r ^ β - dist x x₀ ^ β) / dist a b
  have hrβ := Real.rpow_nonneg hr.le β
  have hmax : ∀ x, max 0 (r ^ β - dist x x₀ ^ β) ≤ r ^ β := fun x => max_le hrβ (by linarith [Real.rpow_nonneg (dist_nonneg (x := x) (y := x₀)) β])
  have hh : ∀ x, h x ∈ Icc (0 : ℝ) 1 := fun x => ⟨by positivity, by
    rw [div_le_one hD]; exact (mul_le_mul_of_nonneg_left (hmax x) hL).trans hsmall⟩
  have hhm : Measurable h := by
    have : Continuous fun x : X => dist x x₀ ^ β := (continuous_id.dist continuous_const).rpow_const fun _ => Or.inr hβ.le
    exact (((continuous_const.max (continuous_const.sub this)).const_mul L).div_const _).measurable
  let κ : Kernel X Y := ⟨fun x => mix a b (h x), by
    refine Measure.measurable_of_measurable_coe _ fun B hB => ?_
    simp only [mix, add_apply, smul_apply, smul_eq_mul]
    exact ((ENNReal.measurable_ofReal.comp (measurable_const.sub hhm)).mul_const _).add ((ENNReal.measurable_ofReal.comp hhm).mul_const _)⟩
  have hκ : ∀ x, κ x = mix a b (h x) := fun _ => rfl
  have hM : IsMarkovKernel κ := ⟨fun x => isProbabilityMeasure_mix a b (hh x).1 (hh x).2⟩
  have h0 : Measure.dirac a = mix a b 0 := by simp [mix]
  have hx₀ : h x₀ = L * r ^ β / dist a b := by simp [h, Real.zero_rpow hβ.ne', hrβ]
  have h00 : (0 : ℝ) ∈ Icc (0 : ℝ) 1 := ⟨le_rfl, zero_le_one⟩
  refine ⟨κ, hM, fun x => ?_, fun x => ⟨h x, hh x, hκ x⟩, ?_, fun ν e h1 h2 => ?_⟩
  · rw [hκ, hκ, w1Le_mix_iff a b (hh x) (hh x₀), hx₀]
    have hdx := Real.rpow_nonneg (dist_nonneg (x := x) (y := x₀)) β
    have h3 : |max 0 (r ^ β - dist x x₀ ^ β) - r ^ β| ≤ dist x x₀ ^ β := by
      rcases le_total 0 (r ^ β - dist x x₀ ^ β) with h | h
      · rw [max_eq_right h, abs_le]; constructor <;> linarith
      · rw [max_eq_left h, abs_le]; constructor <;> linarith
    calc |h x - L * r ^ β / dist a b| * dist a b = L * |max 0 (r ^ β - dist x x₀ ^ β) - r ^ β| := by
          rw [← abs_of_pos hD, ← abs_mul, ← abs_of_nonneg hL, ← abs_mul, abs_of_nonneg hL, abs_of_pos hD]; congr 1; simp only [h]; field_simp
      _ ≤ _ := mul_le_mul_of_nonneg_left h3 hL
  · have := tvLe_compProd (μ := μ) (κ := Kernel.const X (Measure.dirac a)) (η := κ) (A := closedBall x₀ r)
      (ε := L * r ^ β / dist a b) (fun x _ B hB => by
        rw [Kernel.const_apply, h0, hκ]
        refine (mix_real_sub a b h00 (hh x) B hB).trans ?_
        rw [zero_sub, abs_neg, abs_of_nonneg (hh x).1]
        exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left (hmax x) hL) hD.le) fun x hx => by
        rw [mem_closedBall, not_le] at hx
        have : h x = 0 := by
          have : max 0 (r ^ β - dist x x₀ ^ β) = 0 := max_eq_left (by linarith [Real.rpow_le_rpow hr.le hx.le hβ.le])
          simp only [h, this, mul_zero, zero_div]
        rw [Kernel.const_apply, h0, hκ, this]
    refine fun B hB => (this B hB).trans ?_
    calc L * r ^ β / dist a b * μ.real (closedBall x₀ r) ≤ L * r ^ β / dist a b * (C * r ^ d) := mul_le_mul_of_nonneg_left hC (by positivity)
      _ = _ := by rw [Real.rpow_add hr]; ring
  · have h3 := h1.symm.trans h2
    rw [h0, hκ, w1Le_mix_iff a b h00 (hh x₀), hx₀, zero_sub, abs_neg, abs_of_nonneg (by positivity), div_mul_cancel₀ _ hD.ne'] at h3
    linarith

/-- **The exponent `β / (β + d)` is the best one.** For every `δ` small enough, two worlds of the same regularity have joint laws within `δ`, and any answer
at `x₀` is off by at least `½ L (D δ / (C L)) ^ (β / (β + d))` in one of them. `rate` has the factor 2 instead of ½, and the lower mass constant `c`. -/
theorem rate_optimal [PseudoMetricSpace X] [OpensMeasurableSpace X] (μ : Measure X) [IsProbabilityMeasure μ] (x₀ : X) {L β C d R δ r : ℝ} (hL : 0 < L)
    (hβ : 0 < β) (hd : 0 ≤ d) (hC0 : 0 < C) (hδ : 0 < δ) {a b : Y} (hD : 0 < dist a b) (hC : ∀ r, 0 < r → r ≤ R → μ.real (closedBall x₀ r) ≤ C * r ^ d)
    (hr : r = (dist a b * δ / (C * L)) ^ (1 / (β + d))) (hrR : r ≤ R) (hsmall : L * (dist a b * δ / (C * L)) ^ (β / (β + d)) ≤ dist a b) :
    ∃ κ : Kernel X Y, IsMarkovKernel κ ∧ (∀ x, W1Le (κ x) (κ x₀) (L * dist x x₀ ^ β)) ∧ (∀ x, ∃ t ∈ Icc (0 : ℝ) 1, κ x = mix a b t) ∧
      TVLe (μ ⊗ₘ Kernel.const X (Measure.dirac a)) (μ ⊗ₘ κ) δ ∧
      ∀ (ν : Measure Y) (e : ℝ), W1Le ν (Measure.dirac a) e → W1Le ν (κ x₀) e → L * (dist a b * δ / (C * L)) ^ (β / (β + d)) / 2 ≤ e := by
  have hs : 0 < β + d := by linarith
  obtain ⟨hr0, h1, -⟩ := balanced_radius hL hC0 hD hδ hs hr
  have h2 : r ^ (β + d) = dist a b * δ / (C * L) := by rw [hr, ← Real.rpow_mul (by positivity), one_div_mul_cancel hs.ne', Real.rpow_one]
  have h3 : L * C * r ^ (β + d) / dist a b = δ := by rw [h2]; field_simp
  rw [← h1] at hsmall ⊢
  have := lower_bound μ x₀ hL.le hβ hr0 hD hsmall (hC r hr0 hrR)
  rwa [h3] at this

end LowerBound

/-! ### A joint error in `W₁`: soft neighbourhoods -/

section Soft

/-- The mean of `f` over the answers, with the weight `w x` for the evidence `x`. -/
noncomputable def softMean (p : Measure (X × Y)) (w : X → ℝ) (f : Y → ℝ) : ℝ := (∫ z, w z.1 * f z.2 ∂p) / ∫ z, w z.1 ∂p

/-- With the indicator of `A` as weight this is conditioning on `A`. -/
theorem softMean_indicator (p : Measure (X × Y)) {A : Set X} (hA : MeasurableSet A) {f : Y → ℝ} (hf : Measurable f) :
    softMean p (A.indicator 1) f = ∫ y, f y ∂(answerGiven p A) := by
  have hm : MeasurableSet (A ×ˢ (univ : Set Y)) := hA.prod .univ
  have h1 : (fun z : X × Y => A.indicator (1 : X → ℝ) z.1 * f z.2) = (A ×ˢ univ).indicator fun z => f z.2 := by
    ext z; by_cases h : z.1 ∈ A <;> simp [h]
  have h2 : (fun z : X × Y => A.indicator (1 : X → ℝ) z.1) = (A ×ˢ univ).indicator 1 := by
    ext z; by_cases h : z.1 ∈ A <;> simp [h]
  rw [softMean, h1, h2, integral_indicator hm, integral_indicator_one hm, answerGiven, integral_map measurable_snd.aemeasurable hf.aestronglyMeasurable,
    ProbabilityTheory.cond, integral_smul_measure, ENNReal.toReal_inv, div_eq_inv_mul, smul_eq_mul]
  rfl

variable [PseudoMetricSpace Y] [OpensMeasurableSpace Y]

/-- **Smoothing bias of a soft neighbourhood**: as `smoothing_bias`, over the evidence of positive weight. -/
theorem soft_bias {μ : Measure X} [IsFiniteMeasure μ] {κ : Kernel X Y} [IsMarkovKernel κ] {w : X → ℝ} (hw : Measurable w) (hw0 : ∀ x, 0 ≤ w x)
    (hw1 : ∀ x, w x ≤ 1) (hm : 0 < ∫ x, w x ∂μ) {ν : Measure Y} {ω : ℝ} (hω : ∀ x, 0 < w x → W1Le (κ x) ν ω) {f : Y → ℝ} (hf : LipschitzWith 1 f)
    (hb : ∃ C, ∀ y, |f y| ≤ C) : |softMean (μ ⊗ₘ κ) w f - ∫ y, f y ∂ν| ≤ ω := by
  obtain ⟨C, hC⟩ := hb
  have hfm := hf.continuous.measurable
  have hiw : Integrable w μ := Integrable.of_bound hw.aestronglyMeasurable 1 (ae_of_all _ fun x => by simpa [abs_of_nonneg (hw0 x)] using hw1 x)
  have hC0 : ∀ x, |∫ y, f y ∂(κ x)| ≤ C := fun x => by
    simpa using norm_integral_le_of_norm_le_const (μ := κ x) (f := f) (C := C) (ae_of_all _ hC)
  have hiF : Integrable (fun x => w x * ∫ y, f y ∂(κ x)) μ :=
    hiw.mul_bdd (c := C) (hfm.stronglyMeasurable.integral_kernel (κ := κ)).aestronglyMeasurable (ae_of_all _ hC0)
  have hi1 : Integrable (fun z : X × Y => w z.1) (μ ⊗ₘ κ) :=
    Integrable.of_bound (hw.comp measurable_fst).aestronglyMeasurable 1 (ae_of_all _ fun z => by simpa [abs_of_nonneg (hw0 z.1)] using hw1 z.1)
  have hi2 : Integrable (fun z : X × Y => w z.1 * f z.2) (μ ⊗ₘ κ) := hi1.mul_bdd (c := C) (hfm.comp measurable_snd).aestronglyMeasurable (ae_of_all _ fun z => hC _)
  have h1 : ∫ z, w z.1 ∂(μ ⊗ₘ κ) = ∫ x, w x ∂μ := by rw [Measure.integral_compProd hi1]; simp
  have h2 : ∫ z, w z.1 * f z.2 ∂(μ ⊗ₘ κ) = ∫ x, w x * ∫ y, f y ∂(κ x) ∂μ := by rw [Measure.integral_compProd hi2]; simp [integral_const_mul]
  have h3 : ∫ x, w x * ∫ y, f y ∂(κ x) ∂μ - (∫ y, f y ∂ν) * ∫ x, w x ∂μ = ∫ x, w x * (∫ y, f y ∂(κ x) - ∫ y, f y ∂ν) ∂μ := by
    rw [← integral_const_mul, ← integral_sub hiF (hiw.const_mul _)]; congr 1; ext x; ring
  have h4 : |∫ x, w x * (∫ y, f y ∂(κ x) - ∫ y, f y ∂ν) ∂μ| ≤ ∫ x, w x * ω ∂μ := by
    refine norm_integral_le_of_norm_le (f := fun x => w x * (∫ y, f y ∂(κ x) - ∫ y, f y ∂ν)) (hiw.mul_const ω) (ae_of_all _ fun x => ?_)
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hw0 x)]
    rcases (hw0 x).eq_or_lt with h | h
    · simp [← h]
    · exact mul_le_mul_of_nonneg_left (hω x h f hf ⟨C, hC⟩) h.le
  rw [integral_mul_const, mul_comm] at h4
  rw [softMean, h1, h2, div_sub' hm.ne', abs_div, abs_of_pos hm, div_le_iff₀ hm, mul_comm (∫ x, w x ∂μ), h3]
  exact h4

theorem W1Le.of_lipschitz {Z : Type*} [MeasurableSpace Z] [PseudoMetricSpace Z] {p q : Measure Z} {ε K : ℝ} (h : W1Le p q ε) (hK : 0 < K) {g : Z → ℝ}
    (hg : ∀ z z', |g z - g z'| ≤ K * dist z z') (hb : ∃ C, ∀ z, |g z| ≤ C) : |∫ z, g z ∂p - ∫ z, g z ∂q| ≤ K * ε := by
  obtain ⟨C, hC⟩ := hb
  have h1 := h (fun z => K⁻¹ * g z) (LipschitzWith.of_dist_le_mul fun z z' => by
    rw [Real.dist_eq, ← mul_sub, abs_mul, abs_of_pos (inv_pos.mpr hK), NNReal.coe_one, one_mul, inv_mul_le_iff₀ hK]; exact hg z z')
    ⟨K⁻¹ * C, fun z => by rw [abs_mul, abs_of_pos (inv_pos.mpr hK)]; exact mul_le_mul_of_nonneg_left (hC z) (inv_pos.mpr hK).le⟩
  rwa [integral_const_mul, integral_const_mul, ← mul_sub, abs_mul, abs_of_pos (inv_pos.mpr hK), inv_mul_le_iff₀ hK] at h1

variable [PseudoMetricSpace X] [OpensMeasurableSpace X]

/-- **Model error for a joint error in `W₁`**, with the larger of the two distances as the distance of pairs. The weight has the Lipschitz constant `1 / r`, and
the answers have diameter `D`. The factor `1 + D / r` is the price for a joint error that only bounds how far mass was moved. -/
theorem soft_model_error {p q : Measure (X × Y)} [IsFiniteMeasure p] [IsFiniteMeasure q] {ε r D : ℝ} (h : W1Le p q ε) (hr : 0 < r) (hD : 0 ≤ D)
    (hYD : ∀ y y' : Y, dist y y' ≤ D) {w : X → ℝ} (hw0 : ∀ x, 0 ≤ w x) (hw1 : ∀ x, w x ≤ 1) (hwr : ∀ x x', |w x - w x'| ≤ dist x x' / r)
    (hp : 0 < ∫ z, w z.1 ∂p) (hq : 0 < ∫ z, w z.1 ∂q) {f : Y → ℝ} (hf : LipschitzWith 1 f) :
    |softMean p w f - softMean q w f| ≤ ε * (1 + D / r) / ∫ z, w z.1 ∂p := by
  rcases isEmpty_or_nonempty Y with hY | ⟨⟨y₀⟩⟩
  · simp [Measure.eq_zero_of_isEmpty p] at hp
  have hfd : ∀ y y', |f y - f y'| ≤ dist y y' := fun y y' => by simpa [Real.dist_eq] using hf.dist_le_mul y y'
  -- the middle of the values of `f`
  obtain ⟨m, hm⟩ : ∃ m, ∀ y, |f y - m| ≤ D / 2 := by
    have hb1 : BddBelow (range f) := ⟨f y₀ - D, by rintro _ ⟨y, rfl⟩; linarith [(abs_le.mp ((hfd y y₀).trans (hYD _ _))).1]⟩
    refine ⟨sInf (range f) + D / 2, fun y => ?_⟩
    have h1 : sInf (range f) ≤ f y := csInf_le hb1 ⟨y, rfl⟩
    have h2 : f y - D ≤ sInf (range f) := le_csInf ⟨_, y₀, rfl⟩ (by rintro _ ⟨y', rfl⟩; linarith [(abs_le.mp ((hfd y y').trans (hYD _ _))).2])
    rw [abs_le]; constructor <;> linarith
  have hwm : Measurable w := (LipschitzWith.of_dist_le_mul (K := (1 / r).toNNReal) fun x x' => by
    rw [Real.dist_eq]; exact (hwr x x').trans (le_of_eq (by rw [Real.coe_toNNReal _ (by positivity), one_div, div_eq_inv_mul]))).continuous.measurable
  have hfm := hf.continuous.measurable
  have hd1 : ∀ z z' : X × Y, dist z.1 z'.1 ≤ dist z z' := fun z z' => le_max_left _ _
  have hd2 : ∀ z z' : X × Y, dist z.2 z'.2 ≤ dist z z' := fun z z' => le_max_right _ _
  have hw : ∀ x, |w x| ≤ 1 := fun x => by rw [abs_of_nonneg (hw0 x)]; exact hw1 x
  have hiw : ∀ s : Measure (X × Y), IsFiniteMeasure s → Integrable (fun z => w z.1) s := fun s _ =>
    Integrable.of_bound (hwm.comp measurable_fst).aestronglyMeasurable 1 (ae_of_all _ fun z => hw _)
  have hig : ∀ s : Measure (X × Y), IsFiniteMeasure s → Integrable (fun z => w z.1 * (f z.2 - m)) s := fun s hs =>
    (hiw s hs).mul_bdd (c := D / 2) ((hfm.comp measurable_snd).sub_const m).aestronglyMeasurable (ae_of_all _ fun z => hm _)
  have hsoft : ∀ s : Measure (X × Y), IsFiniteMeasure s → 0 < ∫ z, w z.1 ∂s → softMean s w f = (∫ z, w z.1 * (f z.2 - m) ∂s) / (∫ z, w z.1 ∂s) + m :=
    fun s hs h0 => by
      have : ∫ z, w z.1 * f z.2 ∂s = ∫ z, w z.1 * (f z.2 - m) ∂s + m * ∫ z, w z.1 ∂s := by
        rw [← integral_const_mul, ← integral_add (hig s hs) ((hiw s hs).const_mul m)]; congr 1; ext z; ring
      rw [softMean, this]; field_simp
  have hN : |∫ z, w z.1 * (f z.2 - m) ∂p - ∫ z, w z.1 * (f z.2 - m) ∂q| ≤ (1 + D / 2 / r) * ε := by
    refine h.of_lipschitz (by positivity) (fun z z' => ?_) ⟨1 * (D / 2), fun z => ?_⟩
    · have e : w z.1 * (f z.2 - m) - w z'.1 * (f z'.2 - m) = w z.1 * (f z.2 - f z'.2) + (w z.1 - w z'.1) * (f z'.2 - m) := by ring
      have e1 : |w z.1 * (f z.2 - f z'.2)| ≤ 1 * dist z z' := by
        rw [abs_mul]; exact mul_le_mul (hw _) ((hfd _ _).trans (hd2 z z')) (abs_nonneg _) zero_le_one
      have e2 : |(w z.1 - w z'.1) * (f z'.2 - m)| ≤ dist z z' / r * (D / 2) := by
        rw [abs_mul]
        exact mul_le_mul ((hwr _ _).trans (div_le_div_of_nonneg_right (hd1 z z') hr.le)) (hm _) (abs_nonneg _) (by positivity)
      rw [e]
      refine (abs_add_le _ _).trans ((add_le_add e1 e2).trans (le_of_eq ?_))
      ring
    · rw [abs_mul]; exact mul_le_mul (hw _) (hm _) (abs_nonneg _) zero_le_one
  have hM : |∫ z, w z.1 ∂p - ∫ z, w z.1 ∂q| ≤ 1 / r * ε := by
    refine h.of_lipschitz (by positivity) (fun z z' => ?_) ⟨1, fun z => hw _⟩
    refine (hwr _ _).trans ((div_le_div_of_nonneg_right (hd1 z z') hr.le).trans (le_of_eq ?_))
    ring
  have hq' : |(∫ z, w z.1 * (f z.2 - m) ∂q) / ∫ z, w z.1 ∂q| ≤ D / 2 := by
    rw [abs_div, abs_of_pos hq, div_le_iff₀ hq, ← integral_const_mul]
    refine norm_integral_le_of_norm_le (f := fun z : X × Y => w z.1 * (f z.2 - m)) ((hiw q inferInstance).const_mul _) (ae_of_all _ fun z => ?_)
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hw0 _), mul_comm]
    exact mul_le_mul_of_nonneg_right (hm _) (hw0 _)
  rw [hsoft p inferInstance hp, hsoft q inferInstance hq, add_sub_add_right_eq_sub, le_div_iff₀ hp]
  set Np := ∫ z, w z.1 * (f z.2 - m) ∂p
  set Nq := ∫ z, w z.1 * (f z.2 - m) ∂q
  set Mp := ∫ z, w z.1 ∂p
  set Mq := ∫ z, w z.1 ∂q
  have e : (Np / Mp - Nq / Mq) * Mp = (Np - Nq) + Nq / Mq * (Mq - Mp) := by field_simp; ring
  calc |Np / Mp - Nq / Mq| * Mp = |(Np / Mp - Nq / Mq) * Mp| := by rw [abs_mul, abs_of_pos hp]
    _ ≤ |Np - Nq| + |Nq / Mq| * |Mq - Mp| := by rw [e, ← abs_mul]; exact abs_add_le _ _
    _ ≤ (1 + D / 2 / r) * ε + D / 2 * (1 / r * ε) := add_le_add hN (mul_le_mul hq' (by rw [abs_sub_comm]; exact hM) (abs_nonneg _) (by positivity))
    _ = ε * (1 + D / r) := by ring

/-- The weight that falls linearly from 1 at `x₀` to 0 at the distance `r`. -/
noncomputable def tent (x₀ : X) (r : ℝ) (x : X) : ℝ := max 0 (1 - dist x x₀ / r)

omit [MeasurableSpace X] [OpensMeasurableSpace X] in
theorem tent_facts (x₀ : X) {r : ℝ} (hr : 0 < r) : (∀ x, 0 ≤ tent x₀ r x) ∧ (∀ x, tent x₀ r x ≤ 1) ∧ (∀ x x', |tent x₀ r x - tent x₀ r x'| ≤ dist x x' / r) ∧
    (∀ x, 0 < tent x₀ r x → dist x x₀ < r) ∧ ∀ x ∈ closedBall x₀ (r / 2), 1 / 2 ≤ tent x₀ r x := by
  refine ⟨fun x => le_max_left _ _, fun x => max_le zero_le_one (sub_le_self _ (by positivity)), fun x x' => ?_, fun x hx => ?_, fun x hx => ?_⟩
  · refine (abs_max_sub_max_le_max _ _ _ _).trans (max_le (by simp; positivity) ?_)
    rw [sub_sub_sub_cancel_left, ← sub_div, abs_div, abs_of_pos hr, dist_comm x x']
    exact div_le_div_of_nonneg_right (abs_dist_sub_le _ _ _) hr.le
  · rcases lt_max_iff.mp hx with h | h
    · exact absurd h (lt_irrefl _)
    · rwa [sub_pos, div_lt_one hr] at h
  · refine le_max_of_le_right ?_
    have : dist x x₀ / r ≤ 1 / 2 := by rw [div_le_iff₀ hr]; linarith [mem_closedBall.mp hx]
    linarith

omit [PseudoMetricSpace Y] [OpensMeasurableSpace Y] in
/-- The tent has at least half the mass of the ball of half the radius. -/
theorem tent_mass (μ : Measure X) [IsFiniteMeasure μ] (x₀ : X) {r : ℝ} (hr : 0 < r) : μ.real (closedBall x₀ (r / 2)) / 2 ≤ ∫ x, tent x₀ r x ∂μ := by
  obtain ⟨h0, h1, h2, -, h4⟩ := tent_facts x₀ hr
  have hm : MeasurableSet (closedBall x₀ (r / 2)) := isClosed_closedBall.measurableSet
  have hc : Continuous (tent x₀ r) := by unfold tent; fun_prop
  have hi : Integrable (tent x₀ r) μ := Integrable.of_bound hc.measurable.aestronglyMeasurable 1 (ae_of_all _ fun x => by
    rw [Real.norm_eq_abs, abs_of_nonneg (h0 x)]; exact h1 x)
  calc μ.real (closedBall x₀ (r / 2)) / 2 = ∫ x in closedBall x₀ (r / 2), (1 / 2 : ℝ) ∂μ := by simp; ring
    _ ≤ ∫ x in closedBall x₀ (r / 2), tent x₀ r x ∂μ := setIntegral_mono_on (integrableOn_const (measure_ne_top _ _)) hi.integrableOn hm h4
    _ ≤ _ := setIntegral_le_integral hi (ae_of_all _ h0)

/-- **Bias plus model error of a soft neighbourhood**, for a joint error `ε` in `W₁`. With `r ≤ D` the second term is at most a constant times
`D ε / r ^ (d + 1)`: one power of `r` worse than for the total variation. -/
theorem soft_error {μ : Measure X} [IsFiniteMeasure μ] {κ : Kernel X Y} [IsMarkovKernel κ] {x₀ : X} {c d R L β : ℝ} (hκ : RegularAt κ x₀ L β R)
    (hμ : Covered μ x₀ c d R) (hL : 0 ≤ L) (hβ : 0 ≤ β) (hc : 0 < c) {q : Measure (X × Y)} [IsFiniteMeasure q] {ε r D : ℝ} (h : W1Le (μ ⊗ₘ κ) q ε)
    (hr : 0 < r) (hrR : r ≤ R) (hD : 0 ≤ D) (hYD : ∀ y y' : Y, dist y y' ≤ D) (hε : ε / r < c * (r / 2) ^ d / 2) {f : Y → ℝ} (hf : LipschitzWith 1 f)
    (hb : ∃ C, ∀ y, |f y| ≤ C) :
    |softMean q (tent x₀ r) f - ∫ y, f y ∂(κ x₀)| ≤ L * r ^ β + ε * (1 + D / r) / (c * (r / 2) ^ d / 2) := by
  obtain ⟨h0, h1, h2, h3, -⟩ := tent_facts x₀ hr
  have hwm : Measurable (tent x₀ r) := (by unfold tent; fun_prop : Continuous (tent x₀ r)).measurable
  have hcov : c * (r / 2) ^ d / 2 ≤ ∫ x, tent x₀ r x ∂μ :=
    (div_le_div_of_nonneg_right (hμ (r / 2) (half_pos hr) (by linarith)) zero_le_two).trans (tent_mass μ x₀ hr)
  have hpos : 0 < c * (r / 2) ^ d / 2 := by positivity
  have hw : ∀ z : X × Y, |tent x₀ r z.1| ≤ 1 := fun z => by rw [abs_of_nonneg (h0 _)]; exact h1 _
  have hpm : ∫ z, tent x₀ r z.1 ∂(μ ⊗ₘ κ) = ∫ x, tent x₀ r x ∂μ := by
    rw [Measure.integral_compProd (f := fun z : X × Y => tent x₀ r z.1)
      (Integrable.of_bound (hwm.comp measurable_fst).aestronglyMeasurable 1 (ae_of_all _ hw))]; simp
  have hdiff : |∫ z, tent x₀ r z.1 ∂(μ ⊗ₘ κ) - ∫ z, tent x₀ r z.1 ∂q| ≤ 1 / r * ε :=
    h.of_lipschitz (by positivity) (fun z z' => (h2 _ _).trans (by
      rw [one_div, ← div_eq_inv_mul]; exact div_le_div_of_nonneg_right (le_max_left _ _) hr.le)) ⟨1, hw⟩
  have hp : 0 < ∫ z, tent x₀ r z.1 ∂(μ ⊗ₘ κ) := by rw [hpm]; linarith
  have hq : 0 < ∫ z, tent x₀ r z.1 ∂q := by
    rw [hpm, one_div, ← div_eq_inv_mul] at hdiff
    linarith [(abs_le.mp hdiff).2]
  have hε0 : 0 ≤ ε := by
    have := (abs_nonneg _).trans (h (fun _ => 0) (LipschitzWith.const' 0) ⟨0, by simp⟩)
    exact this
  have e1 := soft_model_error h hr hD hYD h0 h1 h2 hp hq hf
  have e2 := soft_bias (μ := μ) (κ := κ) hwm h0 h1 (by rw [← hpm]; exact hp) (ν := κ x₀) (ω := L * r ^ β) (fun x hx =>
    (hκ x (mem_closedBall.mpr ((h3 x hx).le.trans hrR))).mono (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow dist_nonneg (h3 x hx).le hβ) hL)) hf hb
  have e3 : ε * (1 + D / r) / ∫ z, tent x₀ r z.1 ∂(μ ⊗ₘ κ) ≤ ε * (1 + D / r) / (c * (r / 2) ^ d / 2) :=
    div_le_div_of_nonneg_left (by positivity) hpos (by rw [hpm]; exact hcov)
  rw [abs_sub_comm] at e1
  linarith [abs_sub_le (softMean q (tent x₀ r) f) (softMean (μ ⊗ₘ κ) (tent x₀ r) f) (∫ y, f y ∂(κ x₀))]

/-- **A hard ball does not work here.** Mass ½ sits on the edge of the ball. The model moves it out by `ε`, a joint error of `ε / 2` in `W₁`, and the answer
given the ball jumps from the even mixture to a sure one: an error of ½ for every `ε > 0`. -/
theorem hard_ball_jumps {ε : ℝ} (hε : 0 < ε) :
    ∃ p q : Measure (ℝ × ℝ), IsProbabilityMeasure p ∧ IsProbabilityMeasure q ∧ W1Le p q (ε / 2) ∧
      ∀ c, W1Le (answerGiven q (closedBall 0 1)) (answerGiven p (closedBall 0 1)) c → 1 / 2 ≤ c := by
  let P : ℝ → Measure (ℝ × ℝ) := fun s => ENNReal.ofReal (1 / 2) • Measure.dirac (0, 0) + ENNReal.ofReal (1 / 2) • Measure.dirac (1 + s, 1)
  have hP : ∀ s, IsProbabilityMeasure (P s) := fun s =>
    ⟨by simp only [P, add_apply, smul_apply, measure_univ, smul_eq_mul, mul_one]; rw [← ENNReal.ofReal_add] <;> norm_num⟩
  have hI : ∀ (s : ℝ) (g : ℝ × ℝ → ℝ), ∫ z, g z ∂(P s) = g (0, 0) / 2 + g (1 + s, 1) / 2 := fun s g => by
    have hi : ∀ z, Integrable g (Measure.dirac z) := fun z => integrable_dirac (by simp)
    simp only [P]
    rw [integral_add_measure ((hi _).smul_measure ENNReal.ofReal_ne_top) ((hi _).smul_measure ENNReal.ofReal_ne_top), integral_smul_measure,
      integral_smul_measure, integral_dirac, integral_dirac, ENNReal.toReal_ofReal (by norm_num), smul_eq_mul, smul_eq_mul]
    ring
  refine ⟨P 0, P ε, hP 0, hP ε, fun g hg _ => ?_, fun c hc => ?_⟩
  · rw [hI, hI, add_sub_add_left_eq_sub, ← sub_div, abs_div, abs_two]
    refine div_le_div_of_nonneg_right ?_ zero_le_two
    have h1 := hg.dist_le_mul (1 + 0, 1) (1 + ε, 1)
    rwa [Real.dist_eq, NNReal.coe_one, one_mul, Prod.dist_eq, dist_self, dist_add_left, Real.dist_eq, zero_sub, abs_neg, abs_of_pos hε, max_eq_left hε.le] at h1
  · have hf : LipschitzWith 1 fun y : ℝ => min (dist y 0) 1 := (LipschitzWith.dist_left 0).min_const _
    have h1 := hc _ hf ⟨1, fun y => by rw [abs_of_nonneg (le_min dist_nonneg zero_le_one)]; exact min_le_right _ _⟩
    have hm : MeasurableSet (closedBall (0 : ℝ) 1) := isClosed_closedBall.measurableSet
    rw [← softMean_indicator _ hm hf.continuous.measurable, ← softMean_indicator _ hm hf.continuous.measurable, softMean, softMean, hI, hI, hI, hI] at h1
    have hout : (1 + ε) ∉ closedBall (0 : ℝ) 1 := by
      rw [mem_closedBall, Real.dist_eq, sub_zero, abs_of_pos (by linarith)]; linarith
    rw [indicator_of_notMem hout] at h1
    norm_num at h1
    linarith

end Soft

end Lenticulum.RareEvidence
