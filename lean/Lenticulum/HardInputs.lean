import Lenticulum.GaussianStationary
import Lenticulum.GaussianGame
import Lenticulum.NodeAverage
import Mathlib.Probability.Kernel.Disintegration.StandardBorel

/-!
# Hard inputs

`vault/Relation Learners/The Implicit Diffusion Factor as a Statistical Game.md` §6, item 1. A hard input (`ρ = ∞`) fixes a coordinate exactly. It is not an
observation with noise, so it has no density given the full configuration. The game is therefore one on the free coordinates `x` alone: its output is the
clamped part `y`, its model the joint law of `x` and `y`, its energy minus the log of the joint density, and its exact inversion the conditional law.

* `hardGame`, `hard_bayes`, `hardGame_loss`: for any joint law with a positive density `p(x, y)` that is integrable in `x` for every `y`. The loss is the
  relative entropy to the conditional law minus `log p(y)`, with `p(y) = ∫ p(x, y) dx` the density of the clamped part, if the inversion has a density and
  `log p` and its own log-density are integrable under it. `hardGame_loss` alone is about the conditional law of `p`; `hardGame_loss_of_density` adds that `p`
  is the density of the model `J`, and then this is the conditional law of `J`.
* `glue`, `clampedGame`, `clampedGame_loss`, `clampedGame_loss_eq`: the learner with several nodes, hard inputs on the coordinates `hard` and soft ones with
  the precisions `ρ²`. The loss is the mean query energy of the completed configuration minus the entropy, up to constants, for an inversion with second
  moments (`clampedGame_loss_eq`); it is a variational free energy if the inversion also has a density and an integrable log-density (`clampedGame_loss`).
* `clamped_bayes`: the exact inversion of `clampedGame` is the conditional law under the prior.
* `clampedGame_gaussian`: with a Gaussian inversion on the free coordinates the loss is a `gaussianLoss`. `HardStationary.lean` has its stationary points.
-/

open MeasureTheory ProbabilityTheory InformationTheory Module Matrix
open scoped InnerProductSpace ENNReal

namespace Lenticulum

/-! ### Conditioning on a part of the variables -/

section General

variable {X Y : Type} [MeasurableSpace X] [MeasurableSpace Y] {ν : Measure X} [SigmaFinite ν] {lam : Measure Y} [SigmaFinite lam]

/-- The conditional law of `x` given `y`: the density `p(x, y) / ∫ p(x', y) dx'`. -/
noncomputable def conditionalLaw (ν : Measure X) [SFinite ν] (p : X → Y → ℝ) : Kernel Y X := bayesPosterior ν (fun _ => 1) p

/-- The density of the clamped part. -/
noncomputable def clampedDensity (ν : Measure X) (p : X → Y → ℝ) (y : Y) : ℝ := ∫ x, p x y ∂ν

omit [SigmaFinite ν] [MeasurableSpace Y] in
theorem evidence_one (p : X → Y → ℝ) (y : Y) : evidence ν (fun _ => 1) p y = clampedDensity ν p y := by simp [evidence, clampedDensity]

/-- **What the names say**: if `J` has the density `p`, its second part has the density `clampedDensity`, and `conditionalLaw` disintegrates it. -/
theorem hard_bayes [NeZero ν] {J : Measure (X × Y)} {p : X → Y → ℝ} (hp : Measurable (Function.uncurry p)) (hp0 : ∀ x y, 0 < p x y)
    (hi : ∀ y, Integrable (fun x => p x y) ν) (hJ : J = (ν.prod lam).withDensity fun q => ENNReal.ofReal (p q.1 q.2)) :
    J.snd = lam.withDensity (fun y => ENNReal.ofReal (clampedDensity ν p y)) ∧ J.snd ⊗ₘ conditionalLaw ν p = J.map Prod.swap := by
  have hi' : ∀ y, Integrable (fun x => 1 * p x y) ν := by simpa using hi
  have hmk : IsMarkovKernel (conditionalLaw ν p) := isMarkovKernel_bayesPosterior measurable_const hp (fun _ => one_pos) hp0 hi'
  have hpy : ∀ y, Measurable fun x => p x y := fun y => hp.comp measurable_prodMk_right
  have hem : Measurable (clampedDensity ν p) := by
    have h := measurable_evidence (ν := ν) (p := fun _ => (1 : ℝ)) measurable_const hp
    rwa [show evidence ν (fun _ => (1 : ℝ)) p = clampedDensity ν p from funext (evidence_one p)] at h
  have hpos : ∀ y, 0 < clampedDensity ν p y := fun y => by
    rw [← evidence_one]; exact evidence_pos (fun _ => one_pos) hp0 y (hi' y)
  have key : ∀ f : Y × X → ℝ≥0∞, Measurable f → ∫⁻ q, f q.swap ∂J = ∫⁻ y, ∫⁻ x, ENNReal.ofReal (p x y) * f (y, x) ∂ν ∂lam := fun f hf => by
    have hm : Measurable fun q : X × Y => ENNReal.ofReal (p q.1 q.2) := hp.ennreal_ofReal
    have hfs : Measurable fun q : X × Y => f q.swap := hf.comp measurable_swap
    rw [hJ, lintegral_withDensity_eq_lintegral_mul _ hm hfs, lintegral_prod_symm _ (hm.mul hfs).aemeasurable]
    rfl
  have hlaw : J.snd = lam.withDensity fun y => ENNReal.ofReal (clampedDensity ν p y) := by
    refine Measure.ext_of_lintegral _ fun f hf => ?_
    rw [Measure.snd, lintegral_map hf measurable_snd, lintegral_withDensity_eq_lintegral_mul _ hem.ennreal_ofReal hf]
    refine (key (fun q => f q.1) (by fun_prop)).trans (lintegral_congr fun y => ?_)
    refine (lintegral_mul_const (f y) (hpy y).ennreal_ofReal).trans ?_
    rw [← ofReal_integral_eq_lintegral_ofReal (hi y) (.of_forall fun x => (hp0 x y).le)]
    rfl
  have hsf : SFinite J.snd := by rw [hlaw]; infer_instance
  refine ⟨hlaw, Measure.ext_of_lintegral _ fun f hf => ?_⟩
  rw [Measure.lintegral_compProd hf, lintegral_map hf measurable_swap, key f hf, hlaw,
    lintegral_withDensity_eq_lintegral_mul _ hem.ennreal_ofReal hf.lintegral_kernel_prod_right']
  refine lintegral_congr fun y => ?_
  have hd : Measurable fun x => ENNReal.ofReal (1 * p x y / evidence ν (fun _ => 1) p y) := ((measurable_const.mul (hpy y)).div_const _).ennreal_ofReal
  have hfy : Measurable fun x => f (y, x) := hf.comp measurable_prodMk_left
  simp only [Pi.mul_apply]
  rw [conditionalLaw, bayesPosterior_apply measurable_const hp, lintegral_withDensity_eq_lintegral_mul _ hd hfy, ← lintegral_const_mul _ (hd.mul hfy)]
  refine lintegral_congr fun x => ?_
  simp only [Pi.mul_apply]
  rw [← mul_assoc, ← ENNReal.ofReal_mul (hpos y).le, evidence_one, one_mul, mul_div_cancel₀ _ (hpos y).ne']

variable [StandardBorelSpace Y] [Nonempty Y]

/-- **The game of a hard input.** The model is the joint law `J` of the free part `x` and the clamped part `y`, drawn as `x` and then `y` given `x`. The
energy is `-log p(x, y)` and the entropy is Shannon's. `p` is meant to be the density of `J`; the definition does not ask for it, `hardGame_loss_of_density`
does. -/
noncomputable def hardGame (ν : Measure X) (J : ProbabilityMeasure (X × Y)) (p : X → Y → ℝ) (inv : ProbabilityMeasure X → Kernel Y X)
    [∀ π, IsMarkovKernel (inv π)] : Game Unit Y :=
  variationalGame ν ⟨(J : Measure (X × Y)).fst, inferInstance⟩ (fun _ => 1) (J : Measure (X × Y)).condKernel p inv

variable (J : ProbabilityMeasure (X × Y)) {p : X → Y → ℝ} (q : Kernel Y X) [IsMarkovKernel q] (π₀ : ProbabilityMeasure Unit) (y : Y)

variable [MeasurableSingletonClass X]

omit [SigmaFinite ν] in
/-- The loss is the mean energy minus the entropy. -/
theorem hardGame_loss_eq (h2 : Integrable (fun x => Real.log (p x y)) (q y)) :
    (hardGame ν J p fun _ => q).scalarLoss π₀ y = ∫ x, -Real.log (p x y) ∂q y - shannonEntropy ν (q y) := by
  refine (scalarLoss_variationalGame_eq (ν := ν) (p := fun _ => (1 : ℝ)) (ℓ := p) _ _ (fun _ => q) π₀ y (by simp) h2).trans ?_
  simp

/-- The loss is the relative entropy to the conditional law of `p`, minus the log of `∫ p(x, y) dx`. It bounds minus that logarithm, with equality for this
conditional law only. Nothing here ties `p` to the model `J`; see `hardGame_loss_of_density`. -/
theorem hardGame_loss [NeZero ν] (hp : Measurable (Function.uncurry p)) (hp0 : ∀ x y, 0 < p x y) (hi : ∀ y, Integrable (fun x => p x y) ν)
    (hq : q y ≪ ν) (h2 : Integrable (fun x => Real.log (p x y)) (q y)) (h3 : Integrable (llr (q y) ν) (q y)) :
    (hardGame ν J p fun _ => q).scalarLoss π₀ y = (klDiv (q y) (conditionalLaw ν p y)).toReal - Real.log (clampedDensity ν p y) ∧
      -Real.log (clampedDensity ν p y) ≤ (hardGame ν J p fun _ => q).scalarLoss π₀ y ∧
      ((hardGame ν J p fun _ => q).scalarLoss π₀ y = -Real.log (clampedDensity ν p y) ↔ q y = conditionalLaw ν p y) := by
  have hi' : ∀ y, Integrable (fun x => 1 * p x y) ν := by simpa using hi
  have hmk : IsMarkovKernel (bayesPosterior ν (fun _ => 1) p) := isMarkovKernel_bayesPosterior measurable_const hp (fun _ => one_pos) hp0 hi'
  have := hmk.isProbabilityMeasure y
  have he := evidence_pos (p := fun _ => (1 : ℝ)) (fun _ => one_pos) hp0 y (hi' y)
  have h1 : Integrable (fun x : X => Real.log ((fun _ => (1 : ℝ)) x)) (q y) := by simp
  rw [← evidence_one]
  exact ⟨scalarLoss_variationalGame _ _ (fun _ => q) π₀ y measurable_const hp (fun _ => one_pos) hp0 he hq h1 h2 h3,
    neg_log_evidence_le_scalarLoss _ _ (fun _ => q) π₀ y measurable_const hp (fun _ => one_pos) hp0 he hq h1 h2 h3,
    scalarLoss_eq_neg_log_evidence_iff _ _ (fun _ => q) π₀ y measurable_const hp (fun _ => one_pos) hp0 he hq h1 h2 h3⟩

/-- **With hard inputs the loss is a variational free energy.** If `p` is the density of the model `J`, then `clampedDensity` is the density of the clamped
part, `conditionalLaw` is the conditional law of `J`, and the loss is the relative entropy to it minus the log of that density. -/
theorem hardGame_loss_of_density [NeZero ν] (hp : Measurable (Function.uncurry p)) (hp0 : ∀ x y, 0 < p x y) (hi : ∀ y, Integrable (fun x => p x y) ν)
    (hJ : (J : Measure (X × Y)) = (ν.prod lam).withDensity fun q => ENNReal.ofReal (p q.1 q.2))
    (hq : q y ≪ ν) (h2 : Integrable (fun x => Real.log (p x y)) (q y)) (h3 : Integrable (llr (q y) ν) (q y)) :
    ((J : Measure (X × Y)).snd = lam.withDensity (fun y => ENNReal.ofReal (clampedDensity ν p y)) ∧
      (J : Measure (X × Y)).snd ⊗ₘ conditionalLaw ν p = (J : Measure (X × Y)).map Prod.swap) ∧
    (hardGame ν J p fun _ => q).scalarLoss π₀ y = (klDiv (q y) (conditionalLaw ν p y)).toReal - Real.log (clampedDensity ν p y) ∧
      -Real.log (clampedDensity ν p y) ≤ (hardGame ν J p fun _ => q).scalarLoss π₀ y ∧
      ((hardGame ν J p fun _ => q).scalarLoss π₀ y = -Real.log (clampedDensity ν p y) ↔ q y = conditionalLaw ν p y) :=
  ⟨hard_bayes hp hp0 hi hJ, hardGame_loss J q π₀ y hp hp0 hi hq h2 h3⟩

end General

/-! ### The learner with hard and soft inputs -/

section Learner

variable {ι : Type} [Fintype ι] [DecidableEq ι]

/-- The coordinates in `q`, put into a configuration that is 0 elsewhere. -/
noncomputable def padZero (q : ι → Prop) [DecidablePred q] : EuclideanSpace ℝ {i // q i} →L[ℝ] EuclideanSpace ℝ ι :=
  LinearMap.toContinuousLinearMap
    { toFun := fun x => WithLp.toLp 2 fun i => if h : q i then x ⟨i, h⟩ else 0
      map_add' := fun x y => by ext i; by_cases h : q i <;> simp [h]
      map_smul' := fun c x => by ext i; by_cases h : q i <;> simp [h] }

/-- The coordinates in `q` of a configuration. -/
noncomputable def part (q : ι → Prop) (z : EuclideanSpace ℝ ι) : EuclideanSpace ℝ {i // q i} := WithLp.toLp 2 fun i => z i

omit [DecidableEq ι] in
theorem padZero_apply (q : ι → Prop) [DecidablePred q] (x : EuclideanSpace ℝ {i // q i}) (i : ι) : padZero q x i = if h : q i then x ⟨i, h⟩ else 0 := rfl

omit [Fintype ι] [DecidableEq ι] in
@[fun_prop]
theorem continuous_part (q : ι → Prop) : Continuous (part q) := by unfold part; fun_prop

variable (hard : ι → Prop) [DecidablePred hard]

/-- The free coordinates. -/
abbrev Free (hard : ι → Prop) : Type := {i // ¬hard i}

/-- The configuration with the free part `x` and the clamped part `y`. -/
noncomputable def glue (x : EuclideanSpace ℝ (Free hard)) (y : EuclideanSpace ℝ {i // hard i}) : EuclideanSpace ℝ ι :=
  padZero (fun i => ¬hard i) x + padZero hard y

omit [DecidableEq ι] in
theorem glue_free (x : EuclideanSpace ℝ (Free hard)) (y : EuclideanSpace ℝ {i // hard i}) (i : Free hard) : glue hard x y i = x i := by
  simp [glue, padZero_apply, i.2]

omit [DecidableEq ι] in
theorem glue_hard (x : EuclideanSpace ℝ (Free hard)) (y : EuclideanSpace ℝ {i // hard i}) (i : {i // hard i}) : glue hard x y i = y i := by
  simp [glue, padZero_apply, i.2]

omit [DecidableEq ι] in
theorem part_glue (x : EuclideanSpace ℝ (Free hard)) (y : EuclideanSpace ℝ {i // hard i}) : part (fun i => ¬hard i) (glue hard x y) = x := by
  ext i; exact glue_free hard x y i

omit [DecidableEq ι] in
theorem part_glue_hard (x : EuclideanSpace ℝ (Free hard)) (y : EuclideanSpace ℝ {i // hard i}) : part hard (glue hard x y) = y := by
  ext i; exact glue_hard hard x y i

omit [DecidableEq ι] in
@[fun_prop]
theorem continuous_glue {T : Type*} [TopologicalSpace T] {f : T → EuclideanSpace ℝ (Free hard)} {g : T → EuclideanSpace ℝ {i // hard i}}
    (hf : Continuous f) (hg : Continuous g) : Continuous fun t => glue hard (f t) (g t) := by unfold glue; fun_prop

omit [DecidableEq ι] in
/-- Gluing preserves the volume. -/
theorem measurePreserving_glue : MeasurePreserving fun q : EuclideanSpace ℝ (Free hard) × EuclideanSpace ℝ {i // hard i} => glue hard q.1 q.2 := by
  have h1 := (volume_preserving_piEquivPiSubtypeProd (fun _ : ι => ℝ) hard).symm
  have h2 := ((PiLp.volume_preserving_ofLp {i // hard i}).prod (PiLp.volume_preserving_ofLp (Free hard)))
  have h3 := (PiLp.volume_preserving_toLp ι).comp ((h1.comp h2).comp Measure.measurePreserving_swap)
  have h4 : (fun q : EuclideanSpace ℝ (Free hard) × EuclideanSpace ℝ {i // hard i} => glue hard q.1 q.2) =
      WithLp.toLp 2 ∘ ((MeasurableEquiv.piEquivPiSubtypeProd (fun _ : ι => ℝ) hard).symm ∘ Prod.map WithLp.ofLp WithLp.ofLp) ∘ Prod.swap := by
    funext q
    ext i
    by_cases h : hard i
    · simp [glue, padZero_apply, h, MeasurableEquiv.piEquivPiSubtypeProd]
    · simp [glue, padZero_apply, h, MeasurableEquiv.piEquivPiSubtypeProd]
  rw [h4]; exact h3

omit [DecidableEq ι] in
theorem norm_part_le (z : EuclideanSpace ℝ ι) : ‖part (fun i => ¬hard i) z‖ ≤ ‖z‖ := by
  rw [EuclideanSpace.norm_eq, EuclideanSpace.norm_eq]
  refine Real.sqrt_le_sqrt ?_
  rw [← Fintype.sum_subtype_add_sum_subtype hard fun i => ‖z i‖ ^ 2]
  exact le_add_of_nonneg_left (Finset.sum_nonneg fun i _ => sq_nonneg _)

variable (μ : Measure (EuclideanSpace ℝ ι)) [IsProbabilityMeasure μ] {K : Type*} [Fintype K] {w s : K → ℝ} (b : K → EuclideanSpace ℝ ι) (ρ : ι → ℝ)

omit [DecidableEq ι] in
/-- Along the free coordinates the smoothed density is integrable, for every value of the others. -/
theorem integrable_noisedDensity_glue {t : ℝ} (ht : 0 < t) (c : EuclideanSpace ℝ ι) (y : EuclideanSpace ℝ {i // hard i}) :
    Integrable fun x => noisedDensity μ 1 t (glue hard x y + c) := by
  set P := part (fun i => ¬hard i) with hP
  have hPm : Measurable P := (continuous_part _).measurable
  have : IsProbabilityMeasure (μ.map P) := inferInstance
  set C := ((√(2 * Real.pi) * t) ^ finrank ℝ (EuclideanSpace ℝ ι))⁻¹ * (√(2 * Real.pi) * t) ^ finrank ℝ (EuclideanSpace ℝ (Free hard))
  have hc : Continuous fun x => noisedDensity μ 1 t (glue hard x y + c) := (continuous_noisedDensity ht).comp (by fun_prop)
  refine (((integrable_noisedDensity (μ := μ.map P) ht).comp_add_right (P c)).const_mul C).mono' hc.aestronglyMeasurable (.of_forall fun x => ?_)
  rw [Real.norm_of_nonneg (noisedDensity_pos ht _).le, noisedDensity, noisedDensity, integral_map hPm.aemeasurable
    (by fun_prop : Continuous _).aestronglyMeasurable, ← integral_const_mul]
  have hi := (integrable_gaussianDensity_sub (μ := μ.map P) (α := 1) ht (x + P c)).comp_measurable hPm
  refine integral_mono (integrable_gaussianDensity_sub ht _) (hi.const_mul C) fun d => ?_
  simp only [one_smul, gaussianDensity, C]
  have h1 : x + P c - P d = P (glue hard x y + c - d) := by
    ext i; simp [hP, part, glue_free]
  rw [h1, show ∀ a b c e : ℝ, a * b * (c * e) = a * (b * c) * e from fun a b c e => by ring, mul_inv_cancel₀ (by positivity), mul_one]
  have h2 := norm_part_le hard (glue hard x y + c - d)
  gcongr

variable (hs : ∀ k, 0 < s k) (hw : ∀ k, 0 ≤ w k) (hW : 1 ≤ ∑ k, w k)

/-- What is given in a query: the hard inputs, exactly, and the soft inputs. -/
abbrev Given (hard : ι → Prop) (ρ : ι → ℝ) : Type := EuclideanSpace ℝ {i // hard i} × EuclideanSpace ℝ (Observed ρ)

/-- The joint law of the free part and of what is given, under the prior of the learner. -/
noncomputable def clampedLaw : ProbabilityMeasure (EuclideanSpace ℝ (Free hard) × Given hard ρ) :=
  ⟨((nodeLaw (μ := μ) (b := b) hs hw hW : Measure (EuclideanSpace ℝ ι)) ⊗ₘ obsKernel ρ).map
    fun q => (part (fun i => ¬hard i) q.1, part hard q.1, q.2), inferInstance⟩

/-- Its density. -/
noncomputable def clampedJoint (w s : K → ℝ) (x : EuclideanSpace ℝ (Free hard)) (g : Given hard ρ) : ℝ :=
  nodeDensity μ w s b (glue hard x g.1) / nodeMass μ w s b * obsDensity ρ (glue hard x g.1) g.2

/-- What is given in the query `z₀`. -/
noncomputable def given (z₀ : EuclideanSpace ℝ ι) : Given hard ρ := (part hard z₀, observe ρ z₀)

include hs hw hW

theorem clampedJoint_pos (x : EuclideanSpace ℝ (Free hard)) (g : Given hard ρ) : 0 < clampedJoint hard μ b ρ w s x g :=
  mul_pos (div_pos (nodeDensity_pos hs _) (nodeMass_pos hs hw hW)) (obsDensity_pos _ _)

omit hw hW in
theorem continuous_clampedJoint : Continuous (Function.uncurry (clampedJoint hard μ b ρ w s)) := by
  have h1 : Continuous (nodeDensity μ w s b) := continuous_nodeDensity hs
  have h2 : Continuous (Function.uncurry (obsDensity ρ)) := continuous_obsDensity
  have h3 : Continuous fun q : EuclideanSpace ℝ (Free hard) × Given hard ρ => glue hard q.1 q.2.1 := by fun_prop
  have h4 : Continuous fun q : EuclideanSpace ℝ (Free hard) × Given hard ρ => q.2.2 := continuous_snd.comp continuous_snd
  have h5 : Continuous fun q : EuclideanSpace ℝ (Free hard) × Given hard ρ => obsDensity ρ (glue hard q.1 q.2.1) q.2.2 := by
    have h7 := h3.prodMk h4
    have h8 := h2.comp h7
    exact h8
  have h6 : Continuous fun q : EuclideanSpace ℝ (Free hard) × Given hard ρ => nodeDensity μ w s b (glue hard q.1 q.2.1) / nodeMass μ w s b :=
    (h1.comp h3).div_const _
  exact h6.mul h5

theorem integrable_clampedJoint (g : Given hard ρ) : Integrable fun x => clampedJoint hard μ b ρ w s x g := by
  obtain ⟨D, hD⟩ := exists_nodeDensity_le (μ := μ) (b := b) hs hw hW
  have h0 := nodeMass_pos (μ := μ) (b := b) hs hw hW
  have h1 : Integrable fun x => D * ∑ k, w k / (∑ k, w k) * noisedDensity μ 1 (s k) (glue hard x g.1 + b k) :=
    (integrable_finsetSum _ fun k _ => (integrable_noisedDensity_glue hard μ (hs k) (b k) g.1).const_mul _).const_mul D
  refine ((h1.div_const (nodeMass μ w s b)).mul_const (|(obsScale ρ).det|⁻¹ *
    ((√(2 * Real.pi) * 1) ^ finrank ℝ (EuclideanSpace ℝ (Observed ρ)))⁻¹)).mono'
    ((continuous_clampedJoint hard μ b ρ hs).comp (by fun_prop : Continuous fun x => (x, g))).aestronglyMeasurable (.of_forall fun x => ?_)
  rw [Real.norm_of_nonneg (clampedJoint_pos hard μ b ρ hs hw hW x g).le]
  have h3 : nodeDensity μ w s b (glue hard x g.1) / nodeMass μ w s b ≤
      (D * ∑ k, w k / (∑ k, w k) * noisedDensity μ 1 (s k) (glue hard x g.1 + b k)) / nodeMass μ w s b := div_le_div_of_nonneg_right (hD _) h0.le
  have h4 : 0 < nodeDensity μ w s b (glue hard x g.1) / nodeMass μ w s b := div_pos (nodeDensity_pos hs _) h0
  exact mul_le_mul h3 (obsDensity_le _ _) (obsDensity_pos _ _).le (h4.le.trans h3)

/-- `clampedJoint` is the density of the joint law. -/
theorem clampedLaw_eq_withDensity : (clampedLaw hard μ b ρ hs hw hW : Measure (EuclideanSpace ℝ (Free hard) × Given hard ρ)) =
    (volume.prod volume).withDensity fun q => ENNReal.ofReal (clampedJoint hard μ b ρ w s q.1 q.2) := by
  have h0 := nodeMass_pos (μ := μ) (b := b) hs hw hW
  have hJ : Measurable fun q : EuclideanSpace ℝ (Free hard) × Given hard ρ => ENNReal.ofReal (clampedJoint hard μ b ρ w s q.1 q.2) :=
    (continuous_clampedJoint hard μ b ρ hs).measurable.ennreal_ofReal
  have hN : Measurable fun z => ENNReal.ofReal (nodeDensity μ w s b z / nodeMass μ w s b) := ((continuous_nodeDensity hs).div_const _).measurable.ennreal_ofReal
  have hO : Measurable (Function.uncurry (obsDensity ρ)) := continuous_obsDensity.measurable
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  change ∫⁻ q, f q ∂((nodeLaw (μ := μ) (b := b) hs hw hW : Measure (EuclideanSpace ℝ ι)) ⊗ₘ obsKernel ρ).map _ = _
  have hm : Measurable fun q : EuclideanSpace ℝ ι × EuclideanSpace ℝ (Observed ρ) => (part (fun i => ¬hard i) q.1, part hard q.1, q.2) := by fun_prop
  have hfm : Measurable fun q : EuclideanSpace ℝ ι × EuclideanSpace ℝ (Observed ρ) => f (part (fun i => ¬hard i) q.1, part hard q.1, q.2) := hf.comp hm
  rw [lintegral_map hf hm, Measure.lintegral_compProd hfm]
  have hF : Measurable fun q : EuclideanSpace ℝ ι × EuclideanSpace ℝ (Observed ρ) =>
      ENNReal.ofReal (obsDensity ρ q.1 q.2) * f (part (fun i => ¬hard i) q.1, part hard q.1, q.2) := hO.ennreal_ofReal.mul (hf.comp hm)
  have h1 : ∀ z, ∫⁻ o, f (part (fun i => ¬hard i) z, part hard z, o) ∂obsKernel ρ z =
      ∫⁻ o, ENNReal.ofReal (obsDensity ρ z o) * f (part (fun i => ¬hard i) z, part hard z, o) := fun z => by
    have m1 : Measurable fun o => ENNReal.ofReal (obsDensity ρ z o) := (hO.comp measurable_prodMk_left).ennreal_ofReal
    have m2 : Measurable fun o : EuclideanSpace ℝ (Observed ρ) => f (part (fun i => ¬hard i) z, part hard z, o) := by fun_prop
    rw [obsKernel_apply, lintegral_withDensity_eq_lintegral_mul _ m1 m2]
    rfl
  simp only [h1]
  change ∫⁻ z, _ ∂(volume.withDensity fun z => ENNReal.ofReal (nodeDensity μ w s b z / nodeMass μ w s b)) = _
  rw [lintegral_withDensity_eq_lintegral_mul _ hN hF.lintegral_prod_right', ← (measurePreserving_glue hard).lintegral_comp (hN.mul hF.lintegral_prod_right'),
    lintegral_withDensity_eq_lintegral_mul _ hJ hf, Measure.volume_eq_prod, lintegral_prod _ (by fun_prop), lintegral_prod _ (hJ.mul hf).aemeasurable]
  refine lintegral_congr fun x => ?_
  have m3 : Measurable fun g : Given hard ρ => ((fun q : EuclideanSpace ℝ (Free hard) × Given hard ρ => ENNReal.ofReal (clampedJoint hard μ b ρ w s q.1 q.2)) * f) (x, g) :=
    (hJ.mul hf).comp measurable_prodMk_left
  rw [Measure.volume_eq_prod, lintegral_prod _ m3.aemeasurable]
  refine lintegral_congr fun y => ?_
  simp only [Pi.mul_apply, part_glue, part_glue_hard]
  rw [← lintegral_const_mul _ (by fun_prop)]
  refine lintegral_congr fun o => ?_
  rw [← mul_assoc, ← ENNReal.ofReal_mul (div_pos (nodeDensity_pos hs _) h0).le]
  rfl

/-- The exact inversion is the conditional law of the free coordinates given the hard inputs and the soft observation, under the prior of the learner. -/
theorem clamped_bayes :
    (clampedLaw hard μ b ρ hs hw hW : Measure (EuclideanSpace ℝ (Free hard) × Given hard ρ)).snd ⊗ₘ conditionalLaw volume (clampedJoint hard μ b ρ w s) =
      (clampedLaw hard μ b ρ hs hw hW : Measure (EuclideanSpace ℝ (Free hard) × Given hard ρ)).map Prod.swap :=
  (hard_bayes (ν := volume) (lam := volume) (continuous_clampedJoint hard μ b ρ hs).measurable (clampedJoint_pos hard μ b ρ hs hw hW)
    (integrable_clampedJoint hard μ b ρ hs hw hW) (clampedLaw_eq_withDensity hard μ b ρ hs hw hW)).2

/-- **The learner's game with hard and soft inputs**: the free coordinates given the hard inputs exactly and the soft inputs with noise. -/
noncomputable def clampedGame (q : Kernel (Given hard ρ) (EuclideanSpace ℝ (Free hard))) [IsMarkovKernel q] : Game Unit (Given hard ρ) :=
  hardGame volume (clampedLaw hard μ b ρ hs hw hW) (clampedJoint hard μ b ρ w s) fun _ => q

omit hw hW in
/-- **The energy**, minus the log of the joint density, is the query energy of the completed configuration, up to constants. -/
theorem neg_log_clampedJoint (h0 : 0 < nodeMass μ w s b) (x : EuclideanSpace ℝ (Free hard)) (z₀ : EuclideanSpace ℝ ι) :
    -Real.log (clampedJoint hard μ b ρ w s x (given hard ρ z₀)) =
      queryEnergy (averagedPotential μ w s b) ρ z₀ (glue hard x (part hard z₀)) + (Real.log (nodeMass μ w s b) + obsConst ρ) := by
  have h1 := neg_log_obsDensity (ρ := ρ) (glue hard x (part hard z₀)) z₀
  rw [clampedJoint, given, Real.log_mul (div_pos (nodeDensity_pos hs _) h0).ne' (obsDensity_pos _ _).ne', Real.log_div (nodeDensity_pos hs _).ne' h0.ne',
    log_nodeDensity hs, queryEnergy]
  linarith

variable (q : Kernel (Given hard ρ) (EuclideanSpace ℝ (Free hard))) [IsMarkovKernel q] (π₀ : ProbabilityMeasure Unit) (z₀ : EuclideanSpace ℝ ι)

omit hw hW [DecidableEq ι] in
theorem integrable_queryEnergy_glue {r : Measure (EuclideanSpace ℝ (Free hard))} [IsProbabilityMeasure r] (h2 : MemLp id 2 r) :
    Integrable (fun x => queryEnergy (averagedPotential μ w s b) ρ z₀ (glue hard x (part hard z₀))) r := by
  have hm : Measurable fun x => glue hard x (part hard z₀) := (by fun_prop : Continuous _).measurable
  have h3 : MemLp id 2 (r.map fun x => glue hard x (part hard z₀)) := by
    refine (memLp_map_measure_iff aestronglyMeasurable_id hm.aemeasurable).mpr ?_
    exact ((padZero fun i => ¬hard i).comp_memLp' h2).add (memLp_const _)
  have : IsProbabilityMeasure (r.map fun x => glue hard x (part hard z₀)) := inferInstance
  exact ((integrable_averagedPotential (μ := μ) (w := w) (b := b) hs h3).add (integrable_clamp z₀ h3)).comp_measurable hm

/-- **What the learner minimises over the free coordinates**: the mean query energy of the completed configuration minus the entropy, up to constants that
do not depend on the inversion. -/
theorem clampedGame_loss_eq (h2 : MemLp id 2 (q (given hard ρ z₀))) :
    (clampedGame hard μ b ρ hs hw hW q).scalarLoss π₀ (given hard ρ z₀) =
      ∫ x, queryEnergy (averagedPotential μ w s b) ρ z₀ (glue hard x (part hard z₀)) ∂q (given hard ρ z₀) - shannonEntropy volume (q (given hard ρ z₀)) +
        (Real.log (nodeMass μ w s b) + obsConst ρ) := by
  have h0 := nodeMass_pos (μ := μ) (b := b) hs hw hW
  have hi := integrable_queryEnergy_glue (w := w) hard μ b ρ hs z₀ h2
  have hlog := fun x => neg_log_clampedJoint hard μ b ρ hs h0 x z₀
  have hi' : Integrable (fun x => Real.log (clampedJoint hard μ b ρ w s x (given hard ρ z₀))) (q (given hard ρ z₀)) := by
    refine (hi.add (integrable_const (Real.log (nodeMass μ w s b) + obsConst ρ))).neg.congr (.of_forall fun x => ?_)
    simp only [Pi.neg_apply, Pi.add_apply, ← hlog, neg_neg]
  rw [clampedGame, hardGame_loss_eq _ q π₀ _ hi']
  simp only [hlog]
  rw [integral_add hi (integrable_const _), integral_const, probReal_univ, one_smul]
  ring

/-- **With hard and soft inputs the learner's loss is a variational free energy** for the conditional law of the free coordinates given the hard inputs and
the soft observation. The inversion needs a density, second moments and an integrable log-density. -/
theorem clampedGame_loss (hac : q (given hard ρ z₀) ≪ volume) (h2 : MemLp id 2 (q (given hard ρ z₀)))
    (hH : Integrable (llr (q (given hard ρ z₀)) volume) (q (given hard ρ z₀))) :
    (clampedGame hard μ b ρ hs hw hW q).scalarLoss π₀ (given hard ρ z₀) =
        (klDiv (q (given hard ρ z₀)) (conditionalLaw volume (clampedJoint hard μ b ρ w s) (given hard ρ z₀))).toReal -
          Real.log (clampedDensity volume (clampedJoint hard μ b ρ w s) (given hard ρ z₀)) ∧
      -Real.log (clampedDensity volume (clampedJoint hard μ b ρ w s) (given hard ρ z₀)) ≤
        (clampedGame hard μ b ρ hs hw hW q).scalarLoss π₀ (given hard ρ z₀) ∧
      ((clampedGame hard μ b ρ hs hw hW q).scalarLoss π₀ (given hard ρ z₀) =
          -Real.log (clampedDensity volume (clampedJoint hard μ b ρ w s) (given hard ρ z₀)) ↔
        q (given hard ρ z₀) = conditionalLaw volume (clampedJoint hard μ b ρ w s) (given hard ρ z₀)) := by
  have h0 := nodeMass_pos (μ := μ) (b := b) hs hw hW
  have hi' : Integrable (fun x => Real.log (clampedJoint hard μ b ρ w s x (given hard ρ z₀))) (q (given hard ρ z₀)) := by
    refine ((integrable_queryEnergy_glue (w := w) hard μ b ρ hs z₀ h2).add (integrable_const (Real.log (nodeMass μ w s b) + obsConst ρ))).neg.congr
      (.of_forall fun x => ?_)
    simp only [Pi.neg_apply, Pi.add_apply, ← neg_log_clampedJoint hard μ b ρ hs h0 x z₀, neg_neg]
  exact hardGame_loss _ q π₀ _ (continuous_clampedJoint hard μ b ρ hs).measurable (clampedJoint_pos hard μ b ρ hs hw hW)
    (integrable_clampedJoint hard μ b ρ hs hw hW) hac hi' hH

/-- **With a Gaussian inversion** `N(m, A Aᵀ)` on the free coordinates the loss is `gaussianLoss` of the query energy, up to constants. -/
theorem clampedGame_gaussian {m : Given hard ρ → EuclideanSpace ℝ (Free hard)} {A : Given hard ρ → Matrix (Free hard) (Free hard) ℝ} (hm : Measurable m)
    (hA : ∀ i j, Measurable fun g => A g i j) [IsMarkovKernel (gaussianKernel m A)] (hdet : (A (given hard ρ z₀)).det ≠ 0) :
    (clampedGame hard μ b ρ hs hw hW (gaussianKernel m A)).scalarLoss π₀ (given hard ρ z₀) =
      gaussianLoss (fun x => queryEnergy (averagedPotential μ w s b) ρ z₀ (glue hard x (part hard z₀))) (m (given hard ρ z₀)) (A (given hard ρ z₀)) +
        (Real.log (nodeMass μ w s b) + obsConst ρ - Fintype.card (Free hard) / 2 * (1 + Real.log (2 * Real.pi))) := by
  have hq := gaussianKernel_apply hm hA (given hard ρ z₀)
  have h2 : MemLp id 2 (gaussianKernel m A (given hard ρ z₀)) := by rw [hq]; exact memLp_affine
  have hi := integrable_queryEnergy_glue (w := w) hard μ b ρ hs z₀ h2
  rw [clampedGame_loss_eq hard μ b ρ hs hw hW _ π₀ z₀ h2, hq, shannonEntropy_affine hdet, gaussianLoss]
  rw [hq] at hi
  rw [integral_map (by fun_prop) hi.aestronglyMeasurable]
  ring

end Learner

end Lenticulum
