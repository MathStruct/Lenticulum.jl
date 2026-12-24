import Lenticulum.MultivariateGame

/-!
# Multivariate statistical games

Vault note: `Scalar and Multivariate Energy`, §3 (definition), §4 (composition, chain rule), §5
(scalarisation). The model, its inversion and their composites are Definitions 1, 4, 9 and 12 of
AutoBayes (St Clere Smithe & Perin, arXiv:2503.18608), exactness Definition 10, and `IsExact.comp`
its Theorem 13. Julia: `compose_energy`, `compose_entropy`, `compose_free_energy`, `ComposedFactor`
(`lib/LenticulumCore.jl/src/statistical_game.jl`).

As in the paper, **nothing ties the energy, the entropy or the inversion to the model**: they are data.
That something is a game is therefore a weak statement; `IsExact` and the theorems about particular
games carry the content.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal

namespace Lenticulum

universe u

/-- An open model `X → ⟦c⟧ × Y` with an inversion for every prior on `X` (a Bayesian lens). -/
structure BayesianLens (X Y : Type u) [MeasurableSpace X] [MeasurableSpace Y] where
  /-- the latent space `⟦c⟧` -/
  Latent : Type u
  [measurableLatent : MeasurableSpace Latent]
  /-- the model `c(da, dy | x)` -/
  model : Kernel X (Latent × Y)
  [markovModel : IsMarkovKernel model]
  /-- the inversion `c'_π(dx, da | y)` -/
  inv : ProbabilityMeasure X → Kernel Y (X × Latent)
  [markovInv : ∀ π, IsMarkovKernel (inv π)]

attribute [instance] BayesianLens.measurableLatent BayesianLens.markovModel BayesianLens.markovInv

/-- A multivariate statistical game: a lens with a vector energy and a vector entropy in one Banach
space, and a scalarisation of it. -/
structure Game (X Y : Type u) [MeasurableSpace X] [MeasurableSpace Y] extends BayesianLens X Y where
  /-- the energy space `E_c` -/
  E : Type u
  [normedE : NormedAddCommGroup E]
  [spaceE : NormedSpace ℝ E]
  [completeE : CompleteSpace E]
  /-- the vector energy `𝐥(x, a, y)` -/
  energy : X × Latent → Y → E
  /-- the vector entropy `𝐇(π, y)` -/
  entropy : ProbabilityMeasure X → Y → E
  /-- the scalarisation `σ` -/
  scal : E → ℝ

attribute [instance] Game.normedE Game.spaceE Game.completeE

variable {X Y Z : Type u} [MeasurableSpace X] [MeasurableSpace Y] [MeasurableSpace Z]

namespace BayesianLens

/-- The pushforward prior `c_*π` on the observed space. -/
noncomputable def push (c : BayesianLens X Y) (π : ProbabilityMeasure X) : ProbabilityMeasure Y :=
  ⟨(c.model ∘ₘ (π : Measure X)).map Prod.snd, inferInstance⟩

/-- The composite model `(d ∘ c)(da, dy, db, dz | x) = d(db, dz | y) c(da, dy | x)`. -/
noncomputable def compModel (d : BayesianLens Y Z) (c : BayesianLens X Y) :
    Kernel X ((c.Latent × Y × d.Latent) × Z) :=
  (c.model ⊗ₖ d.model.comap (fun p : X × c.Latent × Y => p.2.2) (by fun_prop)).map
    fun p => ((p.1.1, p.1.2, p.2.1), p.2.2)

/-- The composite inversion `c'_π(dx, da | y) d'_{c_*π}(dy, db | z)`. -/
noncomputable def compInv (d : BayesianLens Y Z) (c : BayesianLens X Y) (π : ProbabilityMeasure X) :
    Kernel Z (X × c.Latent × Y × d.Latent) :=
  (d.inv (c.push π) ⊗ₖ (c.inv π).comap (fun p : Z × Y × d.Latent => p.2.1) (by fun_prop)).map
    fun p => (p.2.1, p.2.2, p.1)

instance (d : BayesianLens Y Z) (c : BayesianLens X Y) : IsMarkovKernel (d.compModel c) :=
  Kernel.IsMarkovKernel.map _ (by fun_prop)

instance (d : BayesianLens Y Z) (c : BayesianLens X Y) (π : ProbabilityMeasure X) :
    IsMarkovKernel (d.compInv c π) :=
  Kernel.IsMarkovKernel.map _ (by fun_prop)

/-- `d ⋄ c`: the shared variable `Y` becomes latent, and the inversions compose backwards, the
downstream one at the pushforward prior. -/
noncomputable def comp (d : BayesianLens Y Z) (c : BayesianLens X Y) : BayesianLens X Z where
  Latent := c.Latent × Y × d.Latent
  model := d.compModel c
  inv := d.compInv c

/-- The inversion is Bayes' rule: model and inversion disintegrate the same joint law, for every prior. -/
def IsExact (c : BayesianLens X Y) : Prop :=
  ∀ π : ProbabilityMeasure X, (c.push π : Measure Y) ⊗ₘ c.inv π =
    ((π : Measure X) ⊗ₘ c.model).map fun p => (p.2.2, p.1, p.2.1)

/-- The inversion is Bayes' rule for this prior. `IsExact` asks it for all of them. -/
def IsExactAt (c : BayesianLens X Y) (π : ProbabilityMeasure X) : Prop :=
  (c.push π : Measure Y) ⊗ₘ c.inv π = ((π : Measure X) ⊗ₘ c.model).map fun p => (p.2.2, p.1, p.2.1)

theorem lintegral_push (c : BayesianLens X Y) (π : ProbabilityMeasure X) {f : Y → ℝ≥0∞}
    (hf : Measurable f) :
    ∫⁻ y, f y ∂(c.push π : Measure Y) = ∫⁻ x, ∫⁻ q, f q.2 ∂c.model x ∂(π : Measure X) := by
  change ∫⁻ y, f y ∂(c.model ∘ₘ (π : Measure X)).map Prod.snd = _
  rw [lintegral_map hf measurable_snd, Measure.lintegral_bind c.model.aemeasurable (by fun_prop)]

/-- An exact inversion, against a test function. -/
theorem IsExact.lintegral {c : BayesianLens X Y} (hc : c.IsExact) (π : ProbabilityMeasure X)
    {f : Y × X × c.Latent → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ y, ∫⁻ q, f (y, q) ∂c.inv π y ∂(c.push π : Measure Y) =
      ∫⁻ x, ∫⁻ q, f (q.2, x, q.1) ∂c.model x ∂(π : Measure X) := by
  rw [← Measure.lintegral_compProd hf, hc π, lintegral_map hf (by fun_prop),
    Measure.lintegral_compProd (by fun_prop)]

theorem lintegral_comp_model (d : BayesianLens Y Z) (c : BayesianLens X Y) (x : X)
    {f : (c.Latent × Y × d.Latent) × Z → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ q, f q ∂d.compModel c x =
      ∫⁻ ay, ∫⁻ bz, f ((ay.1, ay.2, bz.1), bz.2) ∂d.model ay.2 ∂c.model x := by
  rw [compModel, Kernel.map_apply _ (by fun_prop), lintegral_map hf (by fun_prop),
    Kernel.lintegral_compProd _ _ _ (by fun_prop)]
  rfl

theorem lintegral_comp_inv (d : BayesianLens Y Z) (c : BayesianLens X Y) (π : ProbabilityMeasure X)
    (z : Z) {f : X × c.Latent × Y × d.Latent → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ q, f q ∂d.compInv c π z =
      ∫⁻ yb, ∫⁻ xa, f (xa.1, xa.2, yb) ∂c.inv π yb.1 ∂d.inv (c.push π) z := by
  rw [compInv, Kernel.map_apply _ (by fun_prop), lintegral_map hf (by fun_prop),
    Kernel.lintegral_compProd _ _ _ (by fun_prop)]
  rfl

/-- Pushing a prior through a composite is pushing it through both parts. -/
theorem push_comp (d : BayesianLens Y Z) (c : BayesianLens X Y) (π : ProbabilityMeasure X) :
    (d.comp c).push π = d.push (c.push π) := by
  apply Subtype.ext
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  have h := lintegral_push (d.comp c) π hf
  have h' := lintegral_push d (c.push π) hf
  have hm : Measurable fun y => ∫⁻ q, f q.2 ∂d.model y :=
    Measurable.lintegral_kernel (f := fun q : d.Latent × Z => f q.2) (by fun_prop)
  refine h.trans (Eq.trans ?_ h'.symm)
  rw [lintegral_push c π hm]
  exact lintegral_congr fun x => lintegral_comp_model d c x (f := fun q => f q.2) (by fun_prop)

section exact

variable {A B : Type u} [MeasurableSpace A] [MeasurableSpace B] {f : Z × X × A × Y × B → ℝ≥0∞}

private theorem measurable_inner_inv (κ : Kernel Y (X × A)) [IsSFiniteKernel κ] (hf : Measurable f) :
    Measurable fun p : Z × Y × B => ∫⁻ xa, f (p.1, xa.1, xa.2, p.2) ∂κ p.2.1 :=
  Measurable.lintegral_kernel_prod_right
    (κ := κ.comap (fun p : Z × Y × B => p.2.1) (by fun_prop))
    (f := fun p xa => f (p.1, xa.1, xa.2, p.2)) (by fun_prop)

private theorem measurable_inner_model (η : Kernel Y (B × Z)) [IsSFiniteKernel η] (hf : Measurable f) :
    Measurable fun p : Y × X × A => ∫⁻ bz, f (bz.2, p.2.1, p.2.2, p.1, bz.1) ∂η p.1 :=
  Measurable.lintegral_kernel_prod_right
    (κ := η.comap (fun p : Y × X × A => p.1) (by fun_prop))
    (f := fun p bz => f (bz.2, p.2.1, p.2.2, p.1, bz.1)) (by fun_prop)

private theorem inner_swap (κ : Kernel Y (X × A)) [IsSFiniteKernel κ] (η : Kernel Y (B × Z))
    [IsSFiniteKernel η] (hf : Measurable f) (y : Y) :
    ∫⁻ bz, ∫⁻ xa, f (bz.2, xa.1, xa.2, y, bz.1) ∂κ y ∂η y =
      ∫⁻ xa, ∫⁻ bz, f (bz.2, xa.1, xa.2, y, bz.1) ∂η y ∂κ y :=
  lintegral_lintegral_swap (Measurable.aemeasurable (by unfold Function.uncurry; fun_prop))

end exact

/-- **Exact inversions compose** (AutoBayes, Theorem 13): Bayes' rule for each part gives Bayes' rule
for the composite. -/
theorem IsExact.comp {d : BayesianLens Y Z} {c : BayesianLens X Y} (hd : d.IsExact) (hc : c.IsExact) :
    (d.comp c).IsExact := by
  intro π
  suffices h : (d.push (c.push π) : Measure Z) ⊗ₘ d.compInv c π =
      ((π : Measure X) ⊗ₘ d.compModel c).map fun p => (p.2.2, p.1, p.2.1) by
    rw [push_comp]; exact h
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  rw [Measure.lintegral_compProd hf, lintegral_map hf (by fun_prop),
    Measure.lintegral_compProd (by fun_prop)]
  have h1 := lintegral_congr (μ := (d.push (c.push π) : Measure Z)) fun z =>
    lintegral_comp_inv d c π z (f := fun q => f (z, q)) (by fun_prop)
  have h2 := hd.lintegral (c.push π) (f := fun p => ∫⁻ xa, f (p.1, xa.1, xa.2, p.2) ∂c.inv π p.2.1)
    (measurable_inner_inv (c.inv π) hf)
  have h3 := lintegral_congr (μ := (c.push π : Measure Y)) fun y =>
    inner_swap (c.inv π) d.model hf y
  have h4 := hc.lintegral π
    (f := fun p => ∫⁻ bz, f (bz.2, p.2.1, p.2.2, p.1, bz.1) ∂d.model p.1)
    (measurable_inner_model d.model hf)
  have h5 := lintegral_congr (μ := (π : Measure X)) fun x =>
    lintegral_comp_model d c x (f := fun q => f (q.2, x, q.1)) (by fun_prop)
  exact h1.trans (h2.trans (h3.trans (h4.trans h5.symm)))

end BayesianLens

namespace Game

/-- The vector loss `𝐅(π, y) = 𝔼_{c'_π(y)}[𝐥] - 𝐇(π, y)`. -/
noncomputable def loss (c : Game X Y) (π : ProbabilityMeasure X) (y : Y) : c.E :=
  vectorLoss (c.inv π) c.energy (c.entropy π) y

/-- The scalar loss `F = σ ∘ 𝐅`. -/
noncomputable def scalarLoss (c : Game X Y) (π : ProbabilityMeasure X) (y : Y) : ℝ :=
  c.scal (c.loss π y)

/-- The composite game: the energies are paired, the upstream entropy is averaged over the downstream
inversion at the pushforward prior, and the scalarisations add. -/
noncomputable def comp (d : Game Y Z) (c : Game X Y) : Game X Z where
  toBayesianLens := d.toBayesianLens.comp c.toBayesianLens
  E := c.E × d.E
  energy p z := (c.energy (p.1, p.2.1) p.2.2.1, d.energy p.2.2 z)
  entropy π z := (∫ yb, c.entropy π yb.1 ∂d.inv (c.push π) z, d.entropy (c.push π) z)
  scal e := c.scal e.1 + d.scal e.2

/-- The composite inversion at `z`, as the law `multivariate_chain_rule` is stated for. -/
theorem comp_inv_apply (d : Game Y Z) (c : Game X Y) (π : ProbabilityMeasure X) (z : Z) :
    d.compInv c.toBayesianLens π z = ((d.inv (c.push π) z) ⊗ₘ (c.inv π).prodMkRight d.Latent).map
      fun p => (p.2.1, p.2.2, p.1) := by
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  rw [lintegral_map hf (by fun_prop), Measure.lintegral_compProd (by fun_prop)]
  exact BayesianLens.lintegral_comp_inv _ _ π z hf

/-- **The chain rule for games.** The loss of a composite is the pair of the upstream loss, averaged
over the downstream inversion, and the downstream loss at the pushforward prior. The energies
and the upstream entropy have to be integrable. -/
theorem loss_comp (d : Game Y Z) (c : Game X Y) (π : ProbabilityMeasure X) (z : Z)
    (hlc : Integrable (fun p : X × c.Latent × Y × d.Latent => c.energy (p.1, p.2.1) p.2.2.1)
      (d.compInv c.toBayesianLens π z))
    (hld : Integrable (fun yb => d.energy yb z) (d.inv (c.push π) z))
    (hH : Integrable (fun yb : Y × d.Latent => c.entropy π yb.1) (d.inv (c.push π) z)) :
    (d.comp c).loss π z =
      (∫ yb, c.loss π yb.1 ∂d.inv (c.push π) z, d.loss (c.push π) z) := by
  set e : (Y × d.Latent) × X × c.Latent ≃ᵐ X × c.Latent × Y × d.Latent :=
    { toFun := fun p => (p.2.1, p.2.2, p.1)
      invFun := fun p => (p.2.2, p.1, p.2.1)
      left_inv := fun _ => rfl
      right_inv := fun _ => rfl
      measurable_toFun := by simp only [Equiv.coe_fn_mk]; fun_prop
      measurable_invFun := by simp only [Equiv.coe_fn_symm_mk]; fun_prop } with he
  have hinv : d.compInv c.toBayesianLens π z =
      ((d.inv (c.push π) z) ⊗ₘ (c.inv π).prodMkRight d.Latent).map e := comp_inv_apply d c π z
  have hlc' : Integrable (fun p : (Y × d.Latent) × X × c.Latent => c.energy p.2 p.1.1)
      ((d.inv (c.push π) z) ⊗ₘ (c.inv π).prodMkRight d.Latent) := by
    rw [hinv, integrable_map_equiv] at hlc; exact hlc
  have key := multivariate_chain_rule (d.inv (c.push π) z) (c.inv π) c.energy (c.entropy π)
    (fun yb => d.energy yb z) (d.entropy (c.push π) z) hlc' hld hH
  refine Eq.trans ?_ key
  change ∫ p : X × c.Latent × Y × d.Latent, (c.energy (p.1, p.2.1) p.2.2.1, d.energy p.2.2 z)
    ∂d.compInv c.toBayesianLens π z - _ = _
  rw [hinv, integral_map_equiv]
  rfl

variable (d : Game Y Z) (c : Game X Y) (π : ProbabilityMeasure X) (z : Z)

/-- With a linear upstream scalarisation the scalar losses obey the chain rule of AutoBayes'
Theorem 23. The paper's games are the case `E = ℝ`, `σ = id`. -/
theorem scalarLoss_comp_of_linear (σ : c.E →L[ℝ] ℝ) (hσ : c.scal = σ)
    (hlc : Integrable (fun p : X × c.Latent × Y × d.Latent => c.energy (p.1, p.2.1) p.2.2.1)
      (d.compInv c.toBayesianLens π z))
    (hld : Integrable (fun yb => d.energy yb z) (d.inv (c.push π) z))
    (hH : Integrable (fun yb : Y × d.Latent => c.entropy π yb.1) (d.inv (c.push π) z))
    (hF : Integrable (fun yb : Y × d.Latent => c.loss π yb.1) (d.inv (c.push π) z)) :
    (d.comp c).scalarLoss π z =
      ∫ yb, c.scalarLoss π yb.1 ∂d.inv (c.push π) z + d.scalarLoss (c.push π) z := by
  have h := scalarise_average_of_linear (d.inv (c.push π) z) σ (fun yb => c.loss π yb.1) hF
    (d.scalarLoss (c.push π) z)
  simp only [scalarLoss, loss_comp d c π z hlc hld hH, hσ] at h ⊢
  simpa [comp, hσ] using h

/-- With a convex one the composite's scalar loss is at most that of Theorem 23. -/
theorem scalarLoss_comp_le_of_convex (hσ : ConvexOn ℝ Set.univ c.scal) (hc : Continuous c.scal)
    (hlc : Integrable (fun p : X × c.Latent × Y × d.Latent => c.energy (p.1, p.2.1) p.2.2.1)
      (d.compInv c.toBayesianLens π z))
    (hld : Integrable (fun yb => d.energy yb z) (d.inv (c.push π) z))
    (hH : Integrable (fun yb : Y × d.Latent => c.entropy π yb.1) (d.inv (c.push π) z))
    (hF : Integrable (fun yb : Y × d.Latent => c.loss π yb.1) (d.inv (c.push π) z))
    (hs : Integrable (fun yb : Y × d.Latent => c.scalarLoss π yb.1) (d.inv (c.push π) z)) :
    (d.comp c).scalarLoss π z ≤
      ∫ yb, c.scalarLoss π yb.1 ∂d.inv (c.push π) z + d.scalarLoss (c.push π) z := by
  have h := scalarise_average_le_of_convex (d.inv (c.push π) z) c.scal hσ hc
    (fun yb => c.loss π yb.1) hF hs (d.scalarLoss (c.push π) z)
  simp only [scalarLoss, loss_comp d c π z hlc hld hH] at h ⊢
  exact h

/-- The cones of the note: if energy and entropy take values in a closed convex set with `0`, so do
those of the composite, in the product. The average of the entropy is where closed and convex are
needed. -/
theorem comp_mem_cone {Kc : Set c.E} {Kd : Set d.E} (hKc : Convex ℝ Kc) (hcl : IsClosed Kc)
    (h0 : 0 ∈ Kc) (hlc : ∀ p y, c.energy p y ∈ Kc) (hld : ∀ p z, d.energy p z ∈ Kd)
    (hHc : ∀ π y, c.entropy π y ∈ Kc) (hHd : ∀ π z, d.entropy π z ∈ Kd) :
    (∀ p z, (d.comp c).energy p z ∈ Kc ×ˢ Kd) ∧ ∀ π z, (d.comp c).entropy π z ∈ Kc ×ˢ Kd := by
  refine ⟨fun p z => ⟨hlc _ _, hld _ _⟩, fun π z => ⟨?_, hHd _ _⟩⟩
  change ∫ yb, c.entropy π yb.1 ∂d.inv (c.push π) z ∈ Kc
  by_cases hi : Integrable (fun yb : Y × d.Latent => c.entropy π yb.1) (d.inv (c.push π) z)
  · exact hKc.integral_mem hcl (Filter.Eventually.of_forall fun _ => hHc _ _) hi
  · rw [integral_undef hi]; exact h0

end Game

end Lenticulum
