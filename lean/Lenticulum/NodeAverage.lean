import Lenticulum.GaussianGame
import Mathlib.Analysis.MeanInequalities

/-!
# The learner's game with several noise nodes

`vault/Relation Learners/The Implicit Diffusion Factor as a Statistical Game.md` §6, item 1. `GaussianGame.lean` has one noise-free node, whose
potential is `-log` of a density. With several nodes `Φ` is a weighted sum of such terms at shifted points, `averagedPotential`, and `e^{-Φ}` is a
product of powers of densities (`nodeDensity`). It is not normalised.

* `nodePotential_eq_averagedPotential`: this `Φ` is the potential of the field over the nodes, up to a constant and the linear term `⟪∑ c ε, z⟫`,
  which vanishes for antithetic nodes.
* `integrable_nodeDensity`: `e^{-Φ}` is integrable for any data law if the weights are nonnegative and add up to at least 1.
* `averagedGame_loss`: with the prior `e^{-Φ} / Z` the loss is again a variational free energy, so at least the negative log-evidence, if the inversion has
  a density, second moments and an integrable log-density ratio.
* `averagedGame_loss_eq`: the mean query energy minus the entropy is this loss minus `log Z` and the observation's constant, if the inversion has second
  moments. `Z` does not depend on the query.
-/

open MeasureTheory ProbabilityTheory InformationTheory Module
open scoped InnerProductSpace ENNReal

namespace Lenticulum

section Density

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E]
  {K : Type*} [Fintype K]

/-- `Φ(z) = -∑ w_k log p_{s_k}(z + b_k)`, with `p_s` the density of the data law smoothed at scale `s`. -/
noncomputable def averagedPotential (μ : Measure E) (w s : K → ℝ) (b : K → E) (z : E) : ℝ := ∑ k, w k * levelPotential μ (s k) (z + b k)

/-- `e^{-Φ} = ∏ p_{s_k}(z + b_k)^{w_k}`. -/
noncomputable def nodeDensity (μ : Measure E) (w s : K → ℝ) (b : K → E) (z : E) : ℝ := ∏ k, noisedDensity μ 1 (s k) (z + b k) ^ w k

variable {μ : Measure E} [IsProbabilityMeasure μ] {w s : K → ℝ} {b : K → E}

theorem nodeDensity_pos (hs : ∀ k, 0 < s k) (z : E) : 0 < nodeDensity μ w s b z :=
  Finset.prod_pos fun k _ => Real.rpow_pos_of_pos (noisedDensity_pos (hs k) _) _

theorem log_nodeDensity (hs : ∀ k, 0 < s k) (z : E) : Real.log (nodeDensity μ w s b z) = -averagedPotential μ w s b z := by
  rw [nodeDensity, Real.log_prod fun k _ => (Real.rpow_pos_of_pos (noisedDensity_pos (hs k) _) _).ne', averagedPotential, ← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Real.log_rpow (noisedDensity_pos (hs k) _), levelPotential]
  ring

theorem continuous_nodeDensity (hs : ∀ k, 0 < s k) : Continuous (nodeDensity μ w s b) :=
  continuous_finsetProd _ fun k _ => ((continuous_noisedDensity (hs k)).comp (continuous_id.add continuous_const)).rpow_const
    fun _ => .inl (noisedDensity_pos (hs k) _).ne'

/-- **The potential of the field over the nodes** is this one, with the weights `c σ/α`, the scales `σ/α` and the shifts `(σ/α) ε`. -/
theorem nodePotential_eq_averagedPotential {c α σ : K → ℝ} {e : K → E} (hα : ∀ k, 0 < α k) (hσ : ∀ k, 0 < σ k) (z : E) :
    nodePotential c α σ e (fun k x => Real.log (noisedDensity μ (α k) (σ k) x)) z =
      averagedPotential μ (fun k => c k * (σ k / α k)) (fun k => σ k / α k) (fun k => (σ k / α k) • e k) z - ⟪∑ k, c k • e k, z⟫_ℝ +
        ∑ k, c k * (σ k / α k) * (finrank ℝ E * Real.log (α k)) := by
  rw [nodePotential, averagedPotential, sub_add_eq_add_sub, ← Finset.sum_add_distrib, ← Finset.sum_neg_distrib]
  congr 1
  refine Finset.sum_congr rfl fun k _ => ?_
  have h1 : α k • z + σ k • e k = α k • (z + (σ k / α k) • e k) := by rw [smul_add, smul_smul, mul_div_cancel₀ _ (hα k).ne']
  have hp := noisedDensity_pos (μ := μ) (α := 1) (div_pos (hσ k) (hα k)) (z + (σ k / α k) • e k)
  have h2 : (α k ^ finrank ℝ E)⁻¹ ≠ 0 := inv_ne_zero (pow_ne_zero _ (hα k).ne')
  rw [h1, noisedDensity_smul (hα k) (hσ k), Real.log_mul h2 hp.ne', Real.log_inv, Real.log_pow, levelPotential]
  ring

theorem noisedDensity_le {t : ℝ} (ht : 0 < t) (z : E) : noisedDensity μ 1 t z ≤ ((√(2 * Real.pi) * t) ^ finrank ℝ E)⁻¹ := by
  have h := integral_mono (integrable_gaussianDensity_sub (μ := μ) (α := 1) ht z) (integrable_const _) fun y => gaussianDensity_le ht (z - (1 : ℝ) • y)
  simpa [noisedDensity] using h

/-- `e^{-Φ}` is at most a multiple of a mixture of the densities of the nodes, if the weights are nonnegative and add up to at least 1. -/
theorem exists_nodeDensity_le (hs : ∀ k, 0 < s k) (hw : ∀ k, 0 ≤ w k) (hW : 1 ≤ ∑ k, w k) :
    ∃ D : ℝ, ∀ z, nodeDensity μ w s b z ≤ D * ∑ k, w k / (∑ k, w k) * noisedDensity μ 1 (s k) (z + b k) := by
  set S := ∑ k, w k with hS
  have hS0 : 0 < S := one_pos.trans_le hW
  set C : K → ℝ := fun k => ((√(2 * Real.pi) * s k) ^ finrank ℝ E)⁻¹ with hC
  refine ⟨∏ k, C k ^ (w k * (1 - 1 / S)), fun z => ?_⟩
  rw [nodeDensity]
  have hp : ∀ k, 0 < noisedDensity μ 1 (s k) (z + b k) := fun k => noisedDensity_pos (hs k) _
  have h1 : ∀ k, noisedDensity μ 1 (s k) (z + b k) ^ w k =
      noisedDensity μ 1 (s k) (z + b k) ^ (w k * (1 - 1 / S)) * noisedDensity μ 1 (s k) (z + b k) ^ (w k / S) := fun k => by
    rw [← Real.rpow_add (hp k)]; congr 1; ring
  rw [Finset.prod_congr rfl fun k _ => h1 k, Finset.prod_mul_distrib]
  have hexp : 0 ≤ 1 - 1 / S := by rw [sub_nonneg, div_le_one hS0]; exact hW
  refine mul_le_mul ?_ ?_ (Finset.prod_nonneg fun k _ => (Real.rpow_pos_of_pos (hp k) _).le)
    (Finset.prod_nonneg fun k _ => Real.rpow_nonneg (by have := hs k; positivity) _)
  · gcongr with k
    · exact fun k _ => (Real.rpow_pos_of_pos (hp k) _).le
    · exact (hp k).le
    · exact mul_nonneg (hw k) hexp
    · exact noisedDensity_le (hs k) _
  · exact Real.geom_mean_le_arith_mean_weighted _ _ _ (fun k _ => div_nonneg (hw k) hS0.le)
      (by rw [← Finset.sum_div, div_self hS0.ne']) fun k _ => (hp k).le

/-- **`e^{-Φ}` is integrable** if the weights are nonnegative and add up to at least 1. The data law is arbitrary. -/
theorem integrable_nodeDensity (hs : ∀ k, 0 < s k) (hw : ∀ k, 0 ≤ w k) (hW : 1 ≤ ∑ k, w k) : Integrable (nodeDensity μ w s b) := by
  obtain ⟨D, hD⟩ := exists_nodeDensity_le (μ := μ) (b := b) hs hw hW
  have hsum : Integrable fun z => ∑ k, w k / (∑ k, w k) * noisedDensity μ 1 (s k) (z + b k) :=
    integrable_finsetSum _ fun k _ => ((integrable_noisedDensity (hs k)).comp_add_right (b k)).const_mul _
  refine (hsum.const_mul D).mono' (continuous_nodeDensity hs).aestronglyMeasurable (.of_forall fun z => ?_)
  rw [Real.norm_of_nonneg (nodeDensity_pos hs z).le]
  exact hD z

/-- The normalising constant `Z`. -/
noncomputable def nodeMass (μ : Measure E) (w s : K → ℝ) (b : K → E) : ℝ := ∫ z, nodeDensity μ w s b z

theorem nodeMass_pos (hs : ∀ k, 0 < s k) (hw : ∀ k, 0 ≤ w k) (hW : 1 ≤ ∑ k, w k) : 0 < nodeMass μ w s b := by
  refine (integral_pos_iff_support_of_nonneg (fun z => (nodeDensity_pos hs z).le) (integrable_nodeDensity hs hw hW)).mpr ?_
  rw [Set.eq_univ_of_forall (s := Function.support _) fun z => (nodeDensity_pos hs z).ne']
  exact Measure.measure_univ_pos.mpr (NeZero.ne volume)

/-- The prior of the game: the law with density `e^{-Φ} / Z`. -/
noncomputable def nodeLaw (hs : ∀ k, 0 < s k) (hw : ∀ k, 0 ≤ w k) (hW : 1 ≤ ∑ k, w k) : ProbabilityMeasure E :=
  ⟨volume.withDensity fun z => ENNReal.ofReal (nodeDensity μ w s b z / nodeMass μ w s b), by
    have h0 := nodeMass_pos (μ := μ) (b := b) hs hw hW
    refine ⟨?_⟩
    rw [withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ, ← ofReal_integral_eq_lintegral_ofReal ((integrable_nodeDensity hs hw hW).div_const _)
      (.of_forall fun z => (div_pos (nodeDensity_pos hs z) h0).le), integral_div]
    change ENNReal.ofReal (nodeMass μ w s b / nodeMass μ w s b) = 1
    rw [div_self h0.ne', ENNReal.ofReal_one]⟩

theorem integrable_averagedPotential (hs : ∀ k, 0 < s k) {q : Measure E} [IsProbabilityMeasure q] (hq : MemLp id 2 q) :
    Integrable (averagedPotential μ w s b) q := by
  refine integrable_finsetSum _ fun k _ => Integrable.const_mul ?_ _
  have h1 : MemLp id 2 (q.map fun z => z + b k) :=
    (memLp_map_measure_iff aestronglyMeasurable_id (by fun_prop)).mpr (hq.add (memLp_const (b k)))
  have h2 : IsFiniteMeasure (q.map fun z => z + b k) := inferInstance
  have h3 := (integrable_log_noisedDensity (μ := μ) (hs k) h1).neg
  exact h3.comp_measurable (by fun_prop)

end Density

section Game

variable {ι : Type} [Fintype ι] [DecidableEq ι] {K : Type*} [Fintype K] (μ : Measure (EuclideanSpace ℝ ι)) [IsProbabilityMeasure μ] {w s : K → ℝ}
  (b : K → EuclideanSpace ℝ ι) (ρ : ι → ℝ) (hs : ∀ k, 0 < s k) (hw : ∀ k, 0 ≤ w k) (hW : 1 ≤ ∑ k, w k)
  (inv : ProbabilityMeasure (EuclideanSpace ℝ ι) → Kernel (EuclideanSpace ℝ (Observed ρ)) (EuclideanSpace ℝ ι)) [∀ π, IsMarkovKernel (inv π)]

/-- **The learner's game with several nodes**: the prior `e^{-Φ} / Z`, the Gaussian observation, minus their log-densities and Shannon's entropy. -/
noncomputable def averagedGame : Game Unit (EuclideanSpace ℝ (Observed ρ)) :=
  variationalGame volume (nodeLaw (μ := μ) (b := b) hs hw hW) (fun z => nodeDensity μ w s b z / nodeMass μ w s b) (obsKernel ρ) (obsDensity ρ) inv

/-- The density of the observation under this prior. -/
noncomputable def averagedEvidence (μ : Measure (EuclideanSpace ℝ ι)) (w s : K → ℝ) (b : K → EuclideanSpace ℝ ι) (ρ : ι → ℝ) :
    EuclideanSpace ℝ (Observed ρ) → ℝ :=
  evidence volume (fun z => nodeDensity μ w s b z / nodeMass μ w s b) (obsDensity ρ)

/-- The exact posterior under this prior. -/
noncomputable def averagedPosterior (μ : Measure (EuclideanSpace ℝ ι)) (w s : K → ℝ) (b : K → EuclideanSpace ℝ ι) (ρ : ι → ℝ) :
    Kernel (EuclideanSpace ℝ (Observed ρ)) (EuclideanSpace ℝ ι) :=
  bayesPosterior volume (fun z => nodeDensity μ w s b z / nodeMass μ w s b) (obsDensity ρ)

include hs hw hW

theorem integrable_averagedJoint (y : EuclideanSpace ℝ (Observed ρ)) :
    Integrable fun z => nodeDensity μ w s b z / nodeMass μ w s b * obsDensity ρ z y := by
  have h0 := nodeMass_pos (μ := μ) (b := b) hs hw hW
  have hc : Continuous fun z => obsDensity ρ z y := by
    have h : Continuous (observe ρ) := continuous_observe
    unfold obsDensity gaussianPdf; fun_prop
  refine (((integrable_nodeDensity (μ := μ) (b := b) hs hw hW).div_const (nodeMass μ w s b)).mul_const (|(obsScale ρ).det|⁻¹ *
    ((√(2 * Real.pi) * 1) ^ finrank ℝ (EuclideanSpace ℝ (Observed ρ)))⁻¹)).mono'
    (((continuous_nodeDensity hs).div_const _).mul hc).aestronglyMeasurable (.of_forall fun z => ?_)
  have hz := div_pos (nodeDensity_pos (μ := μ) (w := w) (b := b) hs z) h0
  rw [Real.norm_of_nonneg (mul_pos hz (obsDensity_pos z y)).le]
  exact mul_le_mul_of_nonneg_left (obsDensity_le z y) hz.le

variable (π₀ : ProbabilityMeasure Unit) (z₀ : EuclideanSpace ℝ ι)

/-- **What the learner minimises** differs from the loss by a constant that does not depend on the inversion: mean query energy minus entropy is the
loss minus `log Z` and the observation's constant. -/
theorem averagedGame_loss_eq (h2 : MemLp id 2 (inv (nodeLaw (μ := μ) (b := b) hs hw hW) (observe ρ z₀))) :
    (averagedGame μ b ρ hs hw hW inv).scalarLoss π₀ (observe ρ z₀) =
      ∫ z, queryEnergy (averagedPotential μ w s b) ρ z₀ z ∂inv (nodeLaw (μ := μ) (b := b) hs hw hW) (observe ρ z₀) -
        shannonEntropy volume (inv (nodeLaw (μ := μ) (b := b) hs hw hW) (observe ρ z₀)) + Real.log (nodeMass μ w s b) + obsConst ρ := by
  set q := inv (nodeLaw (μ := μ) (b := b) hs hw hW) (observe ρ z₀) with hq
  have h0 := nodeMass_pos (μ := μ) (b := b) hs hw hW
  have hlog : ∀ z, Real.log (nodeDensity μ w s b z / nodeMass μ w s b) = -averagedPotential μ w s b z - Real.log (nodeMass μ w s b) := fun z => by
    rw [Real.log_div (nodeDensity_pos hs z).ne' h0.ne', log_nodeDensity hs]
  have hp : Integrable (averagedPotential μ w s b) q := integrable_averagedPotential hs h2
  have hc := integrable_clamp (ρ := ρ) z₀ h2
  have hp' : Integrable (fun z => Real.log (nodeDensity μ w s b z / nodeMass μ w s b)) q := by
    simp only [hlog]; exact hp.neg.sub (integrable_const _)
  refine (scalarLoss_variationalGame_eq (ν := volume) (p := fun z => nodeDensity μ w s b z / nodeMass μ w s b) (ℓ := obsDensity ρ)
    (nodeLaw (μ := μ) (b := b) hs hw hW) (obsKernel ρ) inv π₀ (observe ρ z₀) hp' (integrable_log_obsDensity z₀ h2)).trans ?_
  have e1 := integral_add hc (integrable_const (μ := q) (obsConst ρ))
  have e2 := integral_add hp hc
  have e3 := integral_add hp (integrable_const (μ := q) (Real.log (nodeMass μ w s b)))
  simp only [integral_const, probReal_univ, one_smul] at e1 e3
  have e4 : ∀ z, -(-averagedPotential μ w s b z - Real.log (nodeMass μ w s b)) = averagedPotential μ w s b z + Real.log (nodeMass μ w s b) :=
    fun z => by ring
  simp only [neg_log_obsDensity, hlog, e4]
  rw [← hq, e1, e3]
  simp only [queryEnergy]
  rw [e2]
  ring

/-- **With several nodes the loss is a variational free energy**, for the prior `e^{-Φ} / Z`; it bounds minus the log-evidence, with equality for the exact
posterior only. -/
theorem averagedGame_loss (hac : inv (nodeLaw (μ := μ) (b := b) hs hw hW) (observe ρ z₀) ≪ volume)
    (h2 : MemLp id 2 (inv (nodeLaw (μ := μ) (b := b) hs hw hW) (observe ρ z₀)))
    (hH : Integrable (llr (inv (nodeLaw (μ := μ) (b := b) hs hw hW) (observe ρ z₀)) volume)
      (inv (nodeLaw (μ := μ) (b := b) hs hw hW) (observe ρ z₀))) :
    (averagedGame μ b ρ hs hw hW inv).scalarLoss π₀ (observe ρ z₀) =
        (klDiv (inv (nodeLaw (μ := μ) (b := b) hs hw hW) (observe ρ z₀)) (averagedPosterior μ w s b ρ (observe ρ z₀))).toReal -
          Real.log (averagedEvidence μ w s b ρ (observe ρ z₀)) ∧
      -Real.log (averagedEvidence μ w s b ρ (observe ρ z₀)) ≤ (averagedGame μ b ρ hs hw hW inv).scalarLoss π₀ (observe ρ z₀) ∧
      ((averagedGame μ b ρ hs hw hW inv).scalarLoss π₀ (observe ρ z₀) = -Real.log (averagedEvidence μ w s b ρ (observe ρ z₀)) ↔
        inv (nodeLaw (μ := μ) (b := b) hs hw hW) (observe ρ z₀) = averagedPosterior μ w s b ρ (observe ρ z₀)) := by
  have h0 := nodeMass_pos (μ := μ) (b := b) hs hw hW
  have hpos : ∀ z, 0 < nodeDensity μ w s b z / nodeMass μ w s b := fun z => div_pos (nodeDensity_pos hs z) h0
  have hm : Measurable fun z => nodeDensity μ w s b z / nodeMass μ w s b := ((continuous_nodeDensity hs).div_const _).measurable
  have hmk : IsMarkovKernel (averagedPosterior μ w s b ρ) :=
    isMarkovKernel_bayesPosterior hm continuous_obsDensity.measurable hpos obsDensity_pos (integrable_averagedJoint μ b ρ hs hw hW)
  have : IsProbabilityMeasure (bayesPosterior volume (fun z => nodeDensity μ w s b z / nodeMass μ w s b) (obsDensity ρ) (observe ρ z₀)) :=
    hmk.isProbabilityMeasure _
  have hev : 0 < averagedEvidence μ w s b ρ (observe ρ z₀) :=
    evidence_pos hpos obsDensity_pos _ (integrable_averagedJoint μ b ρ hs hw hW _)
  have hlog : ∀ z, Real.log (nodeDensity μ w s b z / nodeMass μ w s b) = -averagedPotential μ w s b z - Real.log (nodeMass μ w s b) := fun z => by
    rw [Real.log_div (nodeDensity_pos hs z).ne' h0.ne', log_nodeDensity hs]
  have hp' : Integrable (fun z => Real.log (nodeDensity μ w s b z / nodeMass μ w s b)) (inv (nodeLaw (μ := μ) (b := b) hs hw hW) (observe ρ z₀)) := by
    simp only [hlog]; exact (integrable_averagedPotential hs h2).neg.sub (integrable_const _)
  have key := scalarLoss_variationalGame (nodeLaw (μ := μ) (b := b) hs hw hW) (obsKernel ρ) inv π₀ (observe ρ z₀) hm
    continuous_obsDensity.measurable hpos obsDensity_pos hev hac hp' (integrable_log_obsDensity z₀ h2) hH
  refine ⟨key, ?_, ?_⟩
  · refine le_trans ?_ key.ge
    have := ENNReal.toReal_nonneg (a := klDiv (inv (nodeLaw (μ := μ) (b := b) hs hw hW) (observe ρ z₀)) (averagedPosterior μ w s b ρ (observe ρ z₀)))
    change -Real.log (averagedEvidence μ w s b ρ (observe ρ z₀)) ≤ _ - Real.log (averagedEvidence μ w s b ρ (observe ρ z₀))
    simp only [averagedPosterior] at this
    linarith
  · exact scalarLoss_eq_neg_log_evidence_iff (nodeLaw (μ := μ) (b := b) hs hw hW) (obsKernel ρ) inv π₀ _ hm
      continuous_obsDensity.measurable hpos obsDensity_pos hev hac hp' (integrable_log_obsDensity z₀ h2) hH

end Game

end Lenticulum
