import Lenticulum.GameCategory
import Mathlib.InformationTheory.KullbackLeibler.ChainRule
import Mathlib.InformationTheory.KullbackLeibler.DataProcessing
import Mathlib.Probability.Kernel.Disintegration.StandardBorel

/-!
# Mutual information measures the error of inverting side by side

`vault/Foundations/Scalar and Multivariate Energy.md` §4; AutoBayes (St Clere Smithe & Perin, arXiv:2503.18608), the remark after the parallel
composition of games. In `c ⊗ d` each inversion sees its own marginal of the joint prior `ω`. If both are exact at their marginals, the pair is exact
for a product prior. For any other prior its error is a difference of mutual informations:

`I(ω) = I((c ⊗ d)_* ω) + KL(joint law ‖ joint law with the paired inversion)` (`mutualInfo_eq_add`).

There are no conditions of integrability: all terms may be infinite. The observations have to keep all the mutual information for the pair to be
exact (`isExactAt_tensor_iff`).
-/

open MeasureTheory ProbabilityTheory InformationTheory
open scoped ENNReal

namespace Lenticulum.BayesianLens

universe u

variable {X Y X' Y' : Type u} [MeasurableSpace X] [MeasurableSpace Y] [MeasurableSpace X'] [MeasurableSpace Y']

/-- The mutual information of the two parts under a joint law. -/
noncomputable def mutualInfo (ω : ProbabilityMeasure (X × X')) : ℝ≥0∞ :=
  klDiv (ω : Measure (X × X')) (indep (margFst ω) (margSnd ω) : Measure (X × X'))

/-- The joint law of output, input and latent value under the model. -/
noncomputable def modelJoint (c : BayesianLens X Y) (π : ProbabilityMeasure X) : Measure (Y × X × c.Latent) :=
  ((π : Measure X) ⊗ₘ c.model).map fun p => (p.2.2, p.1, p.2.1)

/-- The same with the inversion: the output from the model, input and latent value from the inversion. -/
noncomputable def invJoint (c : BayesianLens X Y) (π : ProbabilityMeasure X) : Measure (Y × X × c.Latent) := (c.push π : Measure Y) ⊗ₘ c.inv π

theorem isExactAt_iff_joint (c : BayesianLens X Y) (π : ProbabilityMeasure X) : c.IsExactAt π ↔ c.invJoint π = c.modelJoint π := Iff.rfl

instance (c : BayesianLens X Y) (π : ProbabilityMeasure X) : IsProbabilityMeasure (c.modelJoint π) :=
  inferInstanceAs (IsProbabilityMeasure (((π : Measure X) ⊗ₘ c.model).map fun p => (p.2.2, p.1, p.2.1)))

instance (c : BayesianLens X Y) (π : ProbabilityMeasure X) : IsProbabilityMeasure (c.invJoint π) := by unfold invJoint; infer_instance

theorem modelJoint_fst (c : BayesianLens X Y) (π : ProbabilityMeasure X) : (c.modelJoint π).fst = (c.push π : Measure Y) := by
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  rw [Measure.fst, lintegral_map hf measurable_fst, modelJoint, lintegral_map (by fun_prop) (by fun_prop), Measure.lintegral_compProd (by fun_prop)]
  exact (lintegral_push c π hf).symm

/-- The relative entropy of two priors is that of the joint laws they give with the model. -/
theorem klDiv_modelJoint (c : BayesianLens X Y) (π π' : ProbabilityMeasure X) :
    klDiv (c.modelJoint π) (c.modelJoint π') = klDiv (π : Measure X) (π' : Measure X) := by
  let e : X × c.Latent × Y ≃ᵐ Y × X × c.Latent :=
    { toFun := fun p => (p.2.2, p.1, p.2.1)
      invFun := fun p => (p.2.1, p.2.2, p.1)
      left_inv := fun _ => rfl
      right_inv := fun _ => rfl
      measurable_toFun := by simp only [Equiv.coe_fn_mk]; fun_prop
      measurable_invFun := by simp only [Equiv.coe_fn_symm_mk]; fun_prop }
  have h : klDiv (((π : Measure X) ⊗ₘ c.model).map e) (((π' : Measure X) ⊗ₘ c.model).map e) =
      klDiv ((π : Measure X) ⊗ₘ c.model) ((π' : Measure X) ⊗ₘ c.model) := by
    refine le_antisymm (klDiv_map_le _ _ e.measurable) ?_
    have h1 := klDiv_map_le (((π : Measure X) ⊗ₘ c.model).map e) (((π' : Measure X) ⊗ₘ c.model).map e) e.symm.measurable
    rwa [MeasurableEquiv.map_symm_map, MeasurableEquiv.map_symm_map] at h1
  refine h.trans ?_
  rw [klDiv_compProd_eq_add, klDiv_self, add_zero]

theorem tensor_inv_indep (c : BayesianLens X Y) (d : BayesianLens X' Y') (ω : ProbabilityMeasure (X × X')) :
    (c.tensor d).inv (indep (margFst ω) (margSnd ω)) = (c.tensor d).inv ω := by
  change ((c.inv (margFst (indep _ _)) ∥ₖ d.inv (margSnd (indep _ _))).map fun p => ((p.1.1, p.2.1), p.1.2, p.2.2)) = _
  rw [margFst_indep, margSnd_indep]
  rfl

/-- **The outputs have at most the mutual information of the inputs.** No inversion is involved. -/
theorem mutualInfo_push_le (c : BayesianLens X Y) (d : BayesianLens X' Y') (ω : ProbabilityMeasure (X × X')) :
    mutualInfo ((c.tensor d).push ω) ≤ mutualInfo ω := by
  rw [mutualInfo, margFst_push, margSnd_push, ← push_indep]
  exact (klDiv_map_le _ _ measurable_snd).trans (klDiv_comp_right_le _ _ _)

variable {c : BayesianLens X Y} {d : BayesianLens X' Y'} [StandardBorelSpace X] [StandardBorelSpace X'] [StandardBorelSpace c.Latent]
  [StandardBorelSpace d.Latent]

/-- **The error of inverting side by side.** `c` and `d` are exact at the marginals of `ω`. The mutual information of the prior is that of the
outputs plus the relative entropy of the true joint law to the one with the paired inversion. -/
theorem mutualInfo_eq_add {ω : ProbabilityMeasure (X × X')} (hc : c.IsExactAt (margFst ω)) (hd : d.IsExactAt (margSnd ω)) :
    mutualInfo ω = mutualInfo ((c.tensor d).push ω) + klDiv ((c.tensor d).modelJoint ω) ((c.tensor d).invJoint ω) := by
  have : StandardBorelSpace (c.tensor d).Latent := inferInstanceAs (StandardBorelSpace (c.Latent × d.Latent))
  have : Nonempty ((X × X') × (c.tensor d).Latent) := by
    by_contra h
    rw [not_nonempty_iff] at h
    exact IsProbabilityMeasure.ne_zero ((c.tensor d).modelJoint ω).snd (Measure.eq_zero_of_isEmpty _)
  set ω₀ := indep (margFst ω) (margSnd ω) with hω₀
  -- for the product of the marginals the pair is exact
  have h0 : (c.tensor d).modelJoint ω₀ = ((indep (margFst ((c.tensor d).push ω)) (margSnd ((c.tensor d).push ω)) : ProbabilityMeasure (Y × Y')) :
      Measure (Y × Y')) ⊗ₘ (c.tensor d).inv ω := by
    have h1 : (c.tensor d).invJoint ω₀ = (c.tensor d).modelJoint ω₀ := hc.tensor hd
    rw [← h1, invJoint, hω₀, push_indep, tensor_inv_indep, margFst_push, margSnd_push]
  have h1 := klDiv_modelJoint (c.tensor d) ω ω₀
  have h2 : (c.tensor d).modelJoint ω = ((c.tensor d).push ω : Measure (Y × Y')) ⊗ₘ ((c.tensor d).modelJoint ω).condKernel := by
    rw [← modelJoint_fst]
    exact (Measure.disintegrate _ _).symm
  rw [mutualInfo, ← h1, h0]
  nth_rw 1 [h2]
  rw [klDiv_compProd_eq_add, ← h2]
  rfl

/-- **The pair is exact at `ω` if and only if the outputs keep all the mutual information**, if theirs is finite. -/
theorem isExactAt_tensor_iff {ω : ProbabilityMeasure (X × X')} (hc : c.IsExactAt (margFst ω)) (hd : d.IsExactAt (margSnd ω))
    (hfin : mutualInfo ((c.tensor d).push ω) ≠ ⊤) :
    (c.tensor d).IsExactAt ω ↔ mutualInfo ω = mutualInfo ((c.tensor d).push ω) := by
  rw [isExactAt_iff_joint, mutualInfo_eq_add hc hd, eq_comm (a := (c.tensor d).invJoint ω), ← klDiv_eq_zero_iff]
  constructor
  · intro h; rw [h, add_zero]
  · intro h
    refine (ENNReal.add_right_inj hfin).mp ?_
    rw [h, add_zero]

end Lenticulum.BayesianLens
