import Mathlib.MeasureTheory.Integral.MeanInequalities
import Mathlib.Probability.Moments.Basic
import Mathlib.Analysis.Convex.Integral
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Tactic

/-!
# Local bounds for the risk of a sum of energies

`vault/Research Questions/RQ-007 Risk Scalarisations and Local Decomposition.md`. `μ` is the joint law, and `E a` are the energies of the factors, which may depend
on each other.

* `risk`: the entropic risk. `risk_add_of_indep`: it is additive for independent parts. `risk_not_additive`: not in general.
* `mean_le_risk`, `risk_sum_le`: for dependent parts it lies between the sum of the means and the sum of local risks at the higher levels `β / c a`, for all shares `c a > 0`
  with the sum `1`. `risk_share`: the upper bound can be attained.
* `cvar`: the conditional value at risk. `mean_le_cvar`, `cvar_add_le`, `cvar_sum_le`: the same for it, at the same level.
* `cvar_le_risk`: it is at most the entropic risk plus `log (1 / (1 - α)) / β`.
-/

open MeasureTheory ProbabilityTheory Finset

namespace Lenticulum.Risk

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

/-! ### The entropic risk -/

/-- `log 𝔼 exp (β E) / β`. -/
noncomputable def risk (μ : Measure Ω) (β : ℝ) (E : Ω → ℝ) : ℝ := cgf E μ β / β

/-- **A ratio of partition functions**, for the law `ψ dν / ∫ ψ dν`. -/
theorem risk_eq_log_ratio {ν : Measure Ω} {ψ : Ω → ℝ} (E : Ω → ℝ) (β : ℝ) (hμ : ∀ f : Ω → ℝ, ∫ x, f x ∂μ = (∫ x, ψ x * f x ∂ν) / ∫ x, ψ x ∂ν)
    (h0 : 0 < ∫ x, ψ x ∂ν) (h1 : 0 < ∫ x, ψ x * Real.exp (β * E x) ∂ν) :
    risk μ β E = (Real.log (∫ x, ψ x * Real.exp (β * E x) ∂ν) - Real.log (∫ x, ψ x ∂ν)) / β := by
  rw [risk, cgf, mgf, hμ, Real.log_div h1.ne' h0.ne']

/-- **Independent parts add.** -/
theorem risk_add_of_indep {β : ℝ} {X Y : Ω → ℝ} (h : IndepFun X Y μ) (hX : Integrable (fun x => Real.exp (β * X x)) μ) (hY : Integrable (fun x => Real.exp (β * Y x)) μ) :
    risk μ β (X + Y) = risk μ β X + risk μ β Y := by
  rw [risk, h.cgf_add hX hY, add_div, risk, risk]

/-- **It is at least the mean.** -/
theorem mean_le_risk [IsProbabilityMeasure μ] {β : ℝ} (hβ : 0 < β) {X : Ω → ℝ} (hX : Integrable X μ) (hE : Integrable (fun x => Real.exp (β * X x)) μ) :
    ∫ x, X x ∂μ ≤ risk μ β X := by
  have h : Real.exp (∫ x, β * X x ∂μ) ≤ ∫ x, Real.exp (β * X x) ∂μ :=
    convexOn_exp.map_integral_le Real.continuous_exp.continuousOn isClosed_univ (Filter.Eventually.of_forall fun _ => Set.mem_univ _) (hX.const_mul β) hE
  rw [risk, le_div_iff₀ hβ, mul_comm, ← integral_const_mul]
  exact (Real.le_log_iff_exp_le (integral_exp_pos hE)).2 h

/-- **A local upper bound without independence**, by Hölder's inequality. The factor `a` gets the share `c a` and is charged at the level `β / c a`. -/
theorem risk_sum_le [NeZero μ] {ι : Type*} (s : Finset ι) {β : ℝ} (hβ : 0 < β) {c : ι → ℝ} (hc : ∀ a ∈ s, 0 < c a) (hc1 : ∑ a ∈ s, c a = 1) {E : ι → Ω → ℝ}
    (hE : ∀ a ∈ s, Integrable (fun x => Real.exp (β / c a * E a x)) μ) (hS : AEStronglyMeasurable (fun x => ∑ a ∈ s, E a x) μ) :
    risk μ β (fun x => ∑ a ∈ s, E a x) ≤ ∑ a ∈ s, risk μ (β / c a) (E a) := by
  have hpt : ∀ x, ENNReal.ofReal (Real.exp (β * ∑ a ∈ s, E a x)) = ∏ a ∈ s, ENNReal.ofReal (Real.exp (β / c a * E a x)) ^ c a := fun x => by
    rw [mul_sum, Real.exp_sum, ENNReal.ofReal_prod_of_nonneg fun a _ => (Real.exp_pos _).le]
    refine prod_congr rfl fun a ha => ?_
    rw [ENNReal.ofReal_rpow_of_pos (Real.exp_pos _), ← Real.exp_mul]
    congr 2
    have := (hc a ha).ne'
    field_simp
  have hH : ∫⁻ x, ENNReal.ofReal (Real.exp (β * ∑ a ∈ s, E a x)) ∂μ ≤ ∏ a ∈ s, (∫⁻ x, ENNReal.ofReal (Real.exp (β / c a * E a x)) ∂μ) ^ c a := by
    simp only [hpt]
    exact ENNReal.lintegral_prod_norm_pow_le s (fun a ha => (hE a ha).1.aemeasurable.ennreal_ofReal) hc1 fun a ha => (hc a ha).le
  have hI : ∀ a ∈ s, ∫⁻ x, ENNReal.ofReal (Real.exp (β / c a * E a x)) ∂μ = ENNReal.ofReal (mgf (E a) μ (β / c a)) := fun a ha =>
    (ofReal_integral_eq_lintegral_ofReal (hE a ha) (Filter.Eventually.of_forall fun _ => (Real.exp_pos _).le)).symm
  have hP : ∏ a ∈ s, (∫⁻ x, ENNReal.ofReal (Real.exp (β / c a * E a x)) ∂μ) ^ c a = ENNReal.ofReal (∏ a ∈ s, mgf (E a) μ (β / c a) ^ c a) := by
    rw [ENNReal.ofReal_prod_of_nonneg fun a _ => Real.rpow_nonneg mgf_nonneg _]
    exact prod_congr rfl fun a ha => by rw [hI a ha, ENNReal.ofReal_rpow_of_nonneg mgf_nonneg (hc a ha).le]
  rw [hP] at hH
  have hSm : AEStronglyMeasurable (fun x => Real.exp (β * ∑ a ∈ s, E a x)) μ := Real.continuous_exp.comp_aestronglyMeasurable (hS.const_mul β)
  have hSi : Integrable (fun x => Real.exp (β * ∑ a ∈ s, E a x)) μ :=
    ⟨hSm, (hasFiniteIntegral_iff_ofReal (Filter.Eventually.of_forall fun _ => (Real.exp_pos _).le)).2 (hH.trans_lt ENNReal.ofReal_lt_top)⟩
  rw [← ofReal_integral_eq_lintegral_ofReal hSi (Filter.Eventually.of_forall fun _ => (Real.exp_pos _).le)] at hH
  have hpos : ∀ a ∈ s, 0 < mgf (E a) μ (β / c a) := fun a ha => mgf_pos' (NeZero.ne μ) (hE a ha)
  have hle := (ENNReal.ofReal_le_ofReal_iff (prod_nonneg fun a _ => Real.rpow_nonneg mgf_nonneg _)).1 hH
  have hlog := Real.log_le_log (integral_exp_pos hSi) hle
  rw [Real.log_prod fun a ha => (Real.rpow_pos_of_pos (hpos a ha) _).ne'] at hlog
  rw [risk, div_le_iff₀ hβ, sum_mul]
  refine hlog.trans_eq (sum_congr rfl fun a ha => ?_)
  rw [Real.log_rpow (hpos a ha), risk, cgf]
  have := (hc a ha).ne'
  field_simp

/-- **The bound is attained** by parts that are proportional to their shares, `E a = c a Z`: each then has the risk `c a * risk μ β Z`. -/
theorem risk_share {β c : ℝ} (hc : c ≠ 0) (Z : Ω → ℝ) : risk μ (β / c) (fun x => c * Z x) = c * risk μ β Z := by
  have h : cgf (fun x => c * Z x) μ (β / c) = cgf Z μ β := by
    have h1 : ∀ x, β / c * (c * Z x) = β * Z x := fun x => by rw [← mul_assoc, div_mul_cancel₀ _ hc]
    simp only [cgf, mgf, h1]
  rw [risk, risk, h, div_div_eq_mul_div, mul_comm, mul_div_assoc]

/-- **Dependent parts do not add**: a fair coin that pays `0` or `1`, counted twice. -/
theorem risk_not_additive : ∃ (μ : Measure Bool) (_ : IsProbabilityMeasure μ) (X : Bool → ℝ), risk μ 1 X + risk μ 1 X < risk μ 1 (X + X) := by
  set μ : Measure Bool := (2⁻¹ : ENNReal) • Measure.dirac true + (2⁻¹ : ENNReal) • Measure.dirac false with hμ
  have hI : ∀ f : Bool → ℝ, ∫ b, f b ∂μ = (f true + f false) / 2 := fun f => by
    rw [hμ, integral_add_measure (Integrable.of_finite.smul_measure (by simp)) (Integrable.of_finite.smul_measure (by simp)), integral_smul_measure, integral_smul_measure,
      integral_dirac, integral_dirac]
    simp; ring
  refine ⟨μ, ⟨by simp [hμ, ENNReal.inv_two_add_inv_two]⟩, fun b => if b then 1 else 0, ?_⟩
  have h1 : mgf (fun b : Bool => if b then (1 : ℝ) else 0) μ 1 = (Real.exp 1 + 1) / 2 := by rw [mgf, hI]; simp
  have h2 : mgf ((fun b : Bool => if b then (1 : ℝ) else 0) + fun b : Bool => if b then (1 : ℝ) else 0) μ 1 = (Real.exp 1 ^ 2 + 1) / 2 := by
    rw [mgf, hI, sq, ← Real.exp_add]; simp
  have he : 1 < Real.exp 1 := Real.one_lt_exp_iff.2 one_pos
  rw [risk, risk, cgf, cgf, h1, h2, div_one, div_one, ← Real.log_mul (by positivity) (by positivity)]
  exact Real.log_lt_log (by positivity) (by nlinarith [sq_pos_of_pos (sub_pos.2 he)])

/-! ### Conditional value at risk -/

/-- The objective of Rockafellar and Uryasev. -/
noncomputable def cvarObj (μ : Measure Ω) (α : ℝ) (X : Ω → ℝ) (t : ℝ) : ℝ := t + (1 - α)⁻¹ * ∫ x, max (X x - t) 0 ∂μ

/-- The conditional value at risk. -/
noncomputable def cvar (μ : Measure Ω) (α : ℝ) (X : Ω → ℝ) : ℝ := ⨅ t, cvarObj μ α X t

theorem integrable_excess [IsFiniteMeasure μ] {X : Ω → ℝ} (hX : Integrable X μ) (t : ℝ) : Integrable (fun x => max (X x - t) 0) μ :=
  (hX.sub (integrable_const t)).pos_part

theorem mean_le_cvarObj [IsProbabilityMeasure μ] {α : ℝ} (h0 : 0 ≤ α) (h1 : α < 1) {X : Ω → ℝ} (hX : Integrable X μ) (t : ℝ) : ∫ x, X x ∂μ ≤ cvarObj μ α X t := by
  have h2 : ∫ x, X x ∂μ - t ≤ ∫ x, max (X x - t) 0 ∂μ := by
    have h : ∫ x, (X x - t) ∂μ ≤ ∫ x, max (X x - t) 0 ∂μ := integral_mono (hX.sub (integrable_const t)) (integrable_excess hX t) fun x => le_max_left _ _
    rwa [integral_sub hX (integrable_const t), integral_const, probReal_univ, one_smul] at h
  have h3 : 0 ≤ ∫ x, max (X x - t) 0 ∂μ := integral_nonneg fun x => le_max_right _ _
  have h4 : 1 ≤ (1 - α)⁻¹ := (one_le_inv₀ (by linarith)).2 (by linarith)
  rw [cvarObj]
  nlinarith

theorem bddBelow_cvarObj [IsProbabilityMeasure μ] {α : ℝ} (h0 : 0 ≤ α) (h1 : α < 1) {X : Ω → ℝ} (hX : Integrable X μ) : BddBelow (Set.range (cvarObj μ α X)) :=
  ⟨∫ x, X x ∂μ, by rintro _ ⟨t, rfl⟩; exact mean_le_cvarObj h0 h1 hX t⟩

/-- **It is at least the mean.** -/
theorem mean_le_cvar [IsProbabilityMeasure μ] {α : ℝ} (h0 : 0 ≤ α) (h1 : α < 1) {X : Ω → ℝ} (hX : Integrable X μ) : ∫ x, X x ∂μ ≤ cvar μ α X :=
  le_ciInf fun t => mean_le_cvarObj h0 h1 hX t

/-- **Subadditive**, without independence. -/
theorem cvar_add_le [IsProbabilityMeasure μ] {α : ℝ} (h0 : 0 ≤ α) (h1 : α < 1) {X Y : Ω → ℝ} (hX : Integrable X μ) (hY : Integrable Y μ) :
    cvar μ α (X + Y) ≤ cvar μ α X + cvar μ α Y := by
  refine le_ciInf_add_ciInf fun s t => (ciInf_le (bddBelow_cvarObj h0 h1 (hX.add hY)) (s + t)).trans ?_
  have h2 : ∫ x, max ((X + Y) x - (s + t)) 0 ∂μ ≤ ∫ x, max (X x - s) 0 ∂μ + ∫ x, max (Y x - t) 0 ∂μ := by
    rw [← integral_add (integrable_excess hX s) (integrable_excess hY t)]
    refine integral_mono (integrable_excess (hX.add hY) _) ((integrable_excess hX s).add (integrable_excess hY t)) fun x => max_le ?_ ?_
    · have := le_max_left (X x - s) 0
      have := le_max_left (Y x - t) 0
      simp only [Pi.add_apply]; linarith
    · exact add_nonneg (le_max_right _ _) (le_max_right _ _)
  have h3 := mul_le_mul_of_nonneg_left h2 (inv_nonneg.2 (by linarith : 0 ≤ 1 - α))
  rw [cvarObj, cvarObj, cvarObj]
  linarith

theorem cvar_zero [IsProbabilityMeasure μ] {α : ℝ} (h0 : 0 ≤ α) (h1 : α < 1) : cvar μ α (fun _ => 0) = 0 := by
  refine le_antisymm ((ciInf_le (bddBelow_cvarObj h0 h1 (integrable_const (0 : ℝ))) 0).trans_eq (by simp [cvarObj])) ?_
  simpa using mean_le_cvar h0 h1 (integrable_const (μ := μ) (0 : ℝ))

/-- **The sum of the local risks bounds the risk of the sum**, at the same level. -/
theorem cvar_sum_le [IsProbabilityMeasure μ] {α : ℝ} (h0 : 0 ≤ α) (h1 : α < 1) {ι : Type*} (s : Finset ι) {E : ι → Ω → ℝ} (hE : ∀ a ∈ s, Integrable (E a) μ) :
    cvar μ α (fun x => ∑ a ∈ s, E a x) ≤ ∑ a ∈ s, cvar μ α (E a) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [cvar_zero h0 h1]
  | insert a s ha ih =>
    simp only [sum_insert ha]
    refine (cvar_add_le h0 h1 (hE a (mem_insert_self a s)) (integrable_finsetSum _ fun b hb => hE b (mem_insert_of_mem hb))).trans ?_
    exact add_le_add le_rfl (ih fun b hb => hE b (mem_insert_of_mem hb))

/-- **The entropic risk bounds the conditional value at risk**, for every level `β`. -/
theorem cvar_le_risk [IsProbabilityMeasure μ] {α β : ℝ} (h0 : 0 ≤ α) (h1 : α < 1) (hβ : 0 < β) {X : Ω → ℝ} (hX : Integrable X μ)
    (hE : Integrable (fun x => Real.exp (β * X x)) μ) : cvar μ α X ≤ risk μ β X + Real.log (1 - α)⁻¹ / β := by
  have hα : 0 < (1 - α)⁻¹ := inv_pos.2 (by linarith)
  have hM : 0 < mgf X μ β := mgf_pos hE
  set t : ℝ := (Real.log (1 - α)⁻¹ + Real.log (mgf X μ β) - 1) / β with ht
  refine (ciInf_le (bddBelow_cvarObj h0 h1 hX) t).trans ?_
  have hpt : ∀ x, max (X x - t) 0 ≤ Real.exp (-(β * t) - 1) / β * Real.exp (β * X x) := fun x => by
    have h2 : Real.exp (-(β * t) - 1) / β * Real.exp (β * X x) = Real.exp (β * (X x - t) - 1) / β := by
      rw [div_mul_eq_mul_div, ← Real.exp_add]; congr 2; ring
    rw [h2, le_div_iff₀ hβ]
    rcases max_cases (X x - t) 0 with ⟨h, -⟩ | ⟨h, -⟩
    · rw [h]; linarith [Real.add_one_le_exp (β * (X x - t) - 1)]
    · rw [h, zero_mul]; exact (Real.exp_pos _).le
  have h2 : ∫ x, max (X x - t) 0 ∂μ ≤ Real.exp (-(β * t) - 1) / β * mgf X μ β := by
    rw [mgf, ← integral_const_mul]
    exact integral_mono (integrable_excess hX t) (hE.const_mul _) hpt
  have h3 : (1 - α)⁻¹ * (Real.exp (-(β * t) - 1) / β * mgf X μ β) = 1 / β := by
    have h4 : -(β * t) - 1 = -(Real.log (1 - α)⁻¹ + Real.log (mgf X μ β)) := by rw [ht]; field_simp; ring
    rw [h4, Real.exp_neg, Real.exp_add, Real.exp_log hα, Real.exp_log hM]
    have := hα.ne'; have := hM.ne'
    field_simp
  have h5 := mul_le_mul_of_nonneg_left h2 hα.le
  rw [h3] at h5
  have h6 : t + 1 / β = risk μ β X + Real.log (1 - α)⁻¹ / β := by rw [ht, risk, cgf]; ring
  rw [cvarObj, ← h6]
  linarith

end Lenticulum.Risk
