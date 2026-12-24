import Lenticulum.StatisticalGame

/-!
# Identity games, associativity, and games side by side

`vault/Foundations/Scalar and Multivariate Energy.md` §4; AutoBayes (St Clere Smithe & Perin, arXiv:2503.18608):
the composition of games "yields a bicategory" with the identity game of zero energy and entropy (remark after
the chain rule), and the parallel composition of lenses and games.

* `Regrouping c c'`: the lens `c'` is `c` with its latent space rewritten, by a map that may also look at the two
  end points and can be undone. `Game.Regrouping` adds a linear equivalence of the energy spaces.
* `compId`, `idComp`, `assoc`: the laws, for lenses and for games. The unit laws are **not** a renaming of the
  latent space: composing with an identity stores a second copy of the end point there. They go from the lens to the
  composite only, since `back` has to undo `fwd` at every latent value.
* `tensor`: two lenses, or games, side by side; `interchange`; `Game.loss_tensor`.
* `isExactAt_tensor`, `not_isExact_tensor`: side by side, exact inversions are exact for independent priors, and in
  general not for others, since each inversion sees its own marginal only.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal

namespace Lenticulum

universe u

variable {X Y Z W X' Y' Z' : Type u} [MeasurableSpace X] [MeasurableSpace Y] [MeasurableSpace Z]
  [MeasurableSpace W] [MeasurableSpace X'] [MeasurableSpace Y'] [MeasurableSpace Z']

namespace BayesianLens

/-- `c'` is `c` with its latent space rewritten by `fwd`, which `back` undoes. Both may look at the end points. -/
structure Regrouping (c c' : BayesianLens X Y) where
  /-- the new latent value -/
  fwd : X × c.Latent × Y → c'.Latent
  /-- the old latent value -/
  back : X × c'.Latent × Y → c.Latent
  measurable_fwd : Measurable fwd
  measurable_back : Measurable back
  back_fwd : ∀ x a y, back (x, fwd (x, a, y), y) = a
  model_eq : ∀ x, c'.model x = (c.model x).map fun p => (fwd (x, p.1, p.2), p.2)
  inv_eq : ∀ π y, c'.inv π y = (c.inv π y).map fun p => (p.1, fwd (p.1, p.2, y))

namespace Regrouping

variable {c c' c'' : BayesianLens X Y}

/-- Nothing is lost: `back` gives the old model from the new one. -/
theorem model_back (r : Regrouping c c') (x : X) :
    (c'.model x).map (fun p => (r.back (x, p.1, p.2), p.2)) = c.model x := by
  have h1 := r.measurable_fwd
  have h2 := r.measurable_back
  rw [r.model_eq, Measure.map_map (by fun_prop) (by fun_prop)]
  simp [Function.comp_def, r.back_fwd]

/-- Nothing is lost: `back` gives the old inversion from the new one. -/
theorem inv_back (r : Regrouping c c') (π : ProbabilityMeasure X) (y : Y) :
    (c'.inv π y).map (fun p => (p.1, r.back (p.1, p.2, y))) = c.inv π y := by
  have h1 := r.measurable_fwd
  have h2 := r.measurable_back
  rw [r.inv_eq, Measure.map_map (by fun_prop) (by fun_prop)]
  simp [Function.comp_def, r.back_fwd]

/-- `fwd` also undoes `back`, almost surely. -/
theorem fwd_back_ae [MeasurableEq c'.Latent] (r : Regrouping c c') (x : X) :
    ∀ᵐ p ∂c'.model x, r.fwd (x, r.back (x, p.1, p.2), p.2) = p.1 := by
  have h1 := r.measurable_fwd
  have h2 := r.measurable_back
  rw [r.model_eq, ae_map_iff (by fun_prop) (measurableSet_eq_fun (by fun_prop) (by fun_prop))]
  exact .of_forall fun p => by simp [r.back_fwd]

/-- Regroupings can be done one after the other. -/
def trans (r : Regrouping c c') (s : Regrouping c' c'') : Regrouping c c'' where
  fwd p := s.fwd (p.1, r.fwd p, p.2.2)
  back p := r.back (p.1, s.back p, p.2.2)
  measurable_fwd := by have := r.measurable_fwd; have := s.measurable_fwd; fun_prop
  measurable_back := by have := r.measurable_back; have := s.measurable_back; fun_prop
  back_fwd x a y := by simp [s.back_fwd, r.back_fwd]
  model_eq x := by
    have h1 := r.measurable_fwd
    have h2 := s.measurable_fwd
    rw [s.model_eq, r.model_eq, Measure.map_map (by fun_prop) (by fun_prop)]; rfl
  inv_eq π y := by
    have h1 := r.measurable_fwd
    have h2 := s.measurable_fwd
    rw [s.inv_eq, r.inv_eq, Measure.map_map (by fun_prop) (by fun_prop)]; rfl

end Regrouping

/-! ### Identities -/

variable (X) in
/-- The identity lens: the model and the inversion pass their input on. -/
noncomputable def id : BayesianLens X X where
  Latent := PUnit
  model := Kernel.deterministic (fun x => (PUnit.unit, x)) (by fun_prop)
  inv _ := Kernel.deterministic (fun x => (x, PUnit.unit)) (by fun_prop)

theorem lintegral_id_model (x : X) {f : (id X).Latent × X → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ q, f q ∂(id X).model x = f (PUnit.unit, x) := by
  exact lintegral_dirac' _ hf

theorem lintegral_id_inv (π : ProbabilityMeasure X) (x : X) {f : X × (id X).Latent → ℝ≥0∞}
    (hf : Measurable f) : ∫⁻ q, f q ∂(id X).inv π x = f (x, PUnit.unit) := by
  exact lintegral_dirac' _ hf

theorem push_id (π : ProbabilityMeasure X) : (id X).push π = π := by
  apply Subtype.ext
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  refine (lintegral_push (id X) π hf).trans (lintegral_congr fun x => ?_)
  exact lintegral_id_model x (f := fun q => f q.2) (by fun_prop)

/-- The identity's inversion is exact. -/
theorem isExact_id : (id X).IsExact := by
  intro π
  rw [push_id]
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  rw [Measure.lintegral_compProd hf, lintegral_map hf (by fun_prop),
    Measure.lintegral_compProd (by fun_prop)]
  refine lintegral_congr fun x => ?_
  rw [lintegral_id_inv π x (f := fun q => f (x, q)) (by fun_prop),
    lintegral_id_model x (f := fun q => f (q.2, x, q.1)) (by fun_prop)]

/-- **Right unit law**: `d ⋄ id` is `d`, with a copy of `x` in the latent space. -/
def compId (d : BayesianLens X Y) : Regrouping d (d.comp (id X)) where
  fwd p := (PUnit.unit, p.1, p.2.1)
  back p := p.2.1.2.2
  measurable_fwd := Measurable.prodMk measurable_const (by fun_prop)
  measurable_back := measurable_snd.comp (measurable_snd.comp (measurable_fst.comp measurable_snd))
  back_fwd _ _ _ := rfl
  model_eq x := by
    refine Measure.ext_of_lintegral _ fun f hf => ?_
    refine (lintegral_comp_model d (id X) x hf).trans ?_
    refine Eq.trans ?_ (lintegral_map hf
      (Measurable.prodMk (Measurable.prodMk measurable_const (by fun_prop)) (by fun_prop))).symm
    exact lintegral_id_model x (f := fun ay => ∫⁻ bz, f ((ay.1, ay.2, bz.1), bz.2) ∂d.model ay.2)
      (Measurable.lintegral_kernel_prod_right (κ := d.model.comap Prod.snd measurable_snd)
        (f := fun ay bz => f ((ay.1, ay.2, bz.1), bz.2)) (by fun_prop))
  inv_eq π z := by
    refine Measure.ext_of_lintegral _ fun f hf => ?_
    refine (lintegral_comp_inv d (id X) π z hf).trans ?_
    rw [push_id]
    refine Eq.trans ?_ (lintegral_map hf
      (Measurable.prodMk (by fun_prop) (Measurable.prodMk measurable_const (by fun_prop)))).symm
    exact lintegral_congr fun yb =>
      lintegral_id_inv π yb.1 (f := fun xa => f (xa.1, xa.2, yb)) (by fun_prop)

/-- **Left unit law**: `id ⋄ c` is `c`, with a copy of `y` in the latent space. -/
def idComp (c : BayesianLens X Y) : Regrouping c ((id Y).comp c) where
  fwd p := (p.2.1, p.2.2, PUnit.unit)
  back p := p.2.1.1
  measurable_fwd := Measurable.prodMk (by fun_prop) (Measurable.prodMk (by fun_prop) measurable_const)
  measurable_back := measurable_fst.comp (measurable_fst.comp measurable_snd)
  back_fwd _ _ _ := rfl
  model_eq x := by
    refine Measure.ext_of_lintegral _ fun f hf => ?_
    refine (lintegral_comp_model (id Y) c x hf).trans ?_
    refine Eq.trans ?_ (lintegral_map hf (Measurable.prodMk
      (Measurable.prodMk (by fun_prop) (Measurable.prodMk (by fun_prop) measurable_const)) (by fun_prop))).symm
    exact lintegral_congr fun ay =>
      lintegral_id_model ay.2 (f := fun bz => f ((ay.1, ay.2, bz.1), bz.2)) (by fun_prop)
  inv_eq π z := by
    refine Measure.ext_of_lintegral _ fun f hf => ?_
    refine (lintegral_comp_inv (id Y) c π z hf).trans ?_
    refine Eq.trans ?_ (lintegral_map hf (Measurable.prodMk (by fun_prop)
      (Measurable.prodMk (by fun_prop) (Measurable.prodMk (by fun_prop) measurable_const)))).symm
    exact lintegral_id_inv (c.push π) z (f := fun yb => ∫⁻ xa, f (xa.1, xa.2, yb) ∂c.inv π yb.1)
      (Measurable.lintegral_kernel_prod_right (κ := (c.inv π).comap Prod.fst measurable_fst)
        (f := fun yb xa => f (xa.1, xa.2, yb)) (by fun_prop))

/-! ### Associativity -/

/-- **Associativity**, by moving a bracket in the latent space. -/
def assoc (e : BayesianLens Z W) (d : BayesianLens Y Z) (c : BayesianLens X Y) :
    Regrouping ((e.comp d).comp c) (e.comp (d.comp c)) where
  fwd p := ((p.2.1.1, p.2.1.2.1, p.2.1.2.2.1), p.2.1.2.2.2)
  back p := (p.2.1.1.1, p.2.1.1.2.1, p.2.1.1.2.2, p.2.1.2)
  measurable_fwd := by
    change Measurable fun p : X × (c.Latent × Y × d.Latent × Z × e.Latent) × W =>
      ((p.2.1.1, p.2.1.2.1, p.2.1.2.2.1), p.2.1.2.2.2)
    fun_prop
  measurable_back := by
    change Measurable fun p : X × ((c.Latent × Y × d.Latent) × Z × e.Latent) × W =>
      (p.2.1.1.1, p.2.1.1.2.1, p.2.1.1.2.2, p.2.1.2)
    fun_prop
  back_fwd _ _ _ := rfl
  model_eq x := by
    refine Measure.ext_of_lintegral _ fun f hf => ?_
    have hf' : Measurable fun q : ((c.Latent × Y × d.Latent) × Z × e.Latent) × W => f q := hf
    refine (lintegral_comp_model e (d.comp c) x hf).trans ?_
    refine (lintegral_comp_model d c x (f := fun ay => ∫⁻ bz, f ((ay.1, ay.2, bz.1), bz.2) ∂e.model ay.2)
      (Measurable.lintegral_kernel_prod_right (κ := e.model.comap Prod.snd measurable_snd)
        (f := fun ay bz => f ((ay.1, ay.2, bz.1), bz.2)) (by fun_prop))).trans ?_
    refine Eq.symm ((lintegral_map (μ := (e.comp d).compModel c x)
      (g := fun p : (c.Latent × Y × d.Latent × Z × e.Latent) × W =>
        (((p.1.1, p.1.2.1, p.1.2.2.1), p.1.2.2.2), p.2)) hf' (by fun_prop)).trans ?_)
    refine (lintegral_comp_model (e.comp d) c x (f := fun p : (c.Latent × Y × d.Latent × Z × e.Latent) × W =>
        f (((p.1.1, p.1.2.1, p.1.2.2.1), p.1.2.2.2), p.2)) (by fun_prop)).trans ?_
    exact lintegral_congr fun ay => lintegral_comp_model e d ay.2
      (f := fun q : (d.Latent × Z × e.Latent) × W => f (((ay.1, ay.2, q.1.1), q.1.2), q.2)) (by fun_prop)
  inv_eq π w := by
    refine Measure.ext_of_lintegral _ fun f hf => ?_
    have hf' : Measurable fun q : X × (c.Latent × Y × d.Latent) × Z × e.Latent => f q := hf
    refine (lintegral_comp_inv e (d.comp c) π w hf).trans ?_
    rw [push_comp]
    refine Eq.symm ((lintegral_map (μ := (e.comp d).compInv c π w)
      (g := fun p : X × c.Latent × Y × d.Latent × Z × e.Latent =>
        (p.1, (p.2.1, p.2.2.1, p.2.2.2.1), p.2.2.2.2)) hf' (by fun_prop)).trans ?_)
    refine (lintegral_comp_inv (e.comp d) c π w (f := fun p : X × c.Latent × Y × d.Latent × Z × e.Latent =>
        f (p.1, (p.2.1, p.2.2.1, p.2.2.2.1), p.2.2.2.2)) (by fun_prop)).trans ?_
    refine (lintegral_comp_inv e d (c.push π) w
      (f := fun yb : Y × d.Latent × Z × e.Latent =>
        ∫⁻ xa, f (xa.1, (xa.2, yb.1, yb.2.1), yb.2.2) ∂c.inv π yb.1)
      (Measurable.lintegral_kernel_prod_right (κ := (c.inv π).comap Prod.fst measurable_fst)
        (f := fun (yb : Y × d.Latent × Z × e.Latent) xa => f (xa.1, (xa.2, yb.1, yb.2.1), yb.2.2))
        (by fun_prop))).trans ?_
    exact lintegral_congr fun zb => (lintegral_comp_inv d c π zb.1
      (f := fun q : X × c.Latent × Y × d.Latent => f (q.1, q.2, zb)) (by fun_prop)).symm

/-! ### Side by side -/

/-- The first marginal of a joint prior. -/
noncomputable def margFst (ω : ProbabilityMeasure (X × X')) : ProbabilityMeasure X :=
  ⟨(ω : Measure (X × X')).map Prod.fst, inferInstance⟩

/-- The second marginal of a joint prior. -/
noncomputable def margSnd (ω : ProbabilityMeasure (X × X')) : ProbabilityMeasure X' :=
  ⟨(ω : Measure (X × X')).map Prod.snd, inferInstance⟩

/-- Two lenses side by side. The models are independent given `(x, x')`; each inversion is taken at its own
marginal of the joint prior, which is all it can see. -/
noncomputable def tensor (c : BayesianLens X Y) (d : BayesianLens X' Y') : BayesianLens (X × X') (Y × Y') where
  Latent := c.Latent × d.Latent
  model := (c.model ∥ₖ d.model).map fun p => ((p.1.1, p.2.1), p.1.2, p.2.2)
  markovModel := Kernel.IsMarkovKernel.map _ (by fun_prop)
  inv ω := (c.inv (margFst ω) ∥ₖ d.inv (margSnd ω)).map fun p => ((p.1.1, p.2.1), p.1.2, p.2.2)
  markovInv _ := Kernel.IsMarkovKernel.map _ (by fun_prop)

theorem lintegral_tensor_model (c : BayesianLens X Y) (d : BayesianLens X' Y') (x : X × X')
    {f : (c.Latent × d.Latent) × Y × Y' → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ q, f q ∂(c.tensor d).model x =
      ∫⁻ p, ∫⁻ p', f ((p.1, p'.1), p.2, p'.2) ∂d.model x.2 ∂c.model x.1 := by
  change ∫⁻ q, f q ∂((c.model ∥ₖ d.model).map fun p => ((p.1.1, p.2.1), p.1.2, p.2.2)) x = _
  rw [Kernel.map_apply _ (by fun_prop), lintegral_map hf (by fun_prop),
    Kernel.lintegral_parallelComp _ (by fun_prop)]

theorem lintegral_tensor_inv (c : BayesianLens X Y) (d : BayesianLens X' Y') (ω : ProbabilityMeasure (X × X'))
    (y : Y × Y') {f : (X × X') × c.Latent × d.Latent → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ q, f q ∂(c.tensor d).inv ω y =
      ∫⁻ p, ∫⁻ p', f ((p.1, p'.1), p.2, p'.2) ∂d.inv (margSnd ω) y.2 ∂c.inv (margFst ω) y.1 := by
  change ∫⁻ q, f q ∂((c.inv (margFst ω) ∥ₖ d.inv (margSnd ω)).map
    fun p => ((p.1.1, p.2.1), p.1.2, p.2.2)) y = _
  rw [Kernel.map_apply _ (by fun_prop), lintegral_map hf (by fun_prop),
    Kernel.lintegral_parallelComp _ (by fun_prop)]

/-- The marginal of the pushforward is the pushforward of the marginal. -/
theorem margFst_push (c : BayesianLens X Y) (d : BayesianLens X' Y') (ω : ProbabilityMeasure (X × X')) :
    margFst ((c.tensor d).push ω) = c.push (margFst ω) := by
  apply Subtype.ext
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  have hm : Measurable fun x => ∫⁻ q, f q.2 ∂c.model x :=
    Measurable.lintegral_kernel (f := fun q : c.Latent × Y => f q.2) (by fun_prop)
  refine (lintegral_map hf measurable_fst).trans ?_
  refine (lintegral_push (c.tensor d) ω (f := fun y => f y.1) (by fun_prop)).trans ?_
  refine Eq.trans ?_ (lintegral_push c (margFst ω) hf).symm
  refine Eq.trans ?_ (lintegral_map hm measurable_fst).symm
  refine lintegral_congr fun x => ?_
  refine (lintegral_tensor_model c d x (f := fun q => f q.2.1) (by fun_prop)).trans ?_
  simp

theorem margSnd_push (c : BayesianLens X Y) (d : BayesianLens X' Y') (ω : ProbabilityMeasure (X × X')) :
    margSnd ((c.tensor d).push ω) = d.push (margSnd ω) := by
  apply Subtype.ext
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  have hm : Measurable fun x => ∫⁻ q, f q.2 ∂d.model x :=
    Measurable.lintegral_kernel (f := fun q : d.Latent × Y' => f q.2) (by fun_prop)
  refine (lintegral_map hf measurable_snd).trans ?_
  refine (lintegral_push (c.tensor d) ω (f := fun y => f y.2) (by fun_prop)).trans ?_
  refine Eq.trans ?_ (lintegral_push d (margSnd ω) hf).symm
  refine Eq.trans ?_ (lintegral_map hm measurable_snd).symm
  refine lintegral_congr fun x => ?_
  refine (lintegral_tensor_model c d x (f := fun q => f q.2.2) (by fun_prop)).trans ?_
  simp

private theorem measurable_swapped {A B C D Q : Type*} [MeasurableSpace A] [MeasurableSpace B]
    [MeasurableSpace C] [MeasurableSpace D] [MeasurableSpace Q] (κ : Kernel Q D) [IsSFiniteKernel κ]
    {g : C → Q} (hg : Measurable g) {F : A × C × B × D → ℝ≥0∞} (hF : Measurable F) :
    Measurable fun p : A × B × C => ∫⁻ d, F (p.1, p.2.2, p.2.1, d) ∂κ (g p.2.2) :=
  Measurable.lintegral_kernel_prod_right' (κ := κ.comap (fun p : A × B × C => g p.2.2) (by fun_prop))
    (f := fun q => F (q.1.1, q.1.2.2, q.1.2.1, q.2)) (by fun_prop)

private theorem measurable_swapped' {A B C D Q : Type*} [MeasurableSpace A] [MeasurableSpace B]
    [MeasurableSpace C] [MeasurableSpace D] [MeasurableSpace Q] (κ : Kernel Q D) [IsSFiniteKernel κ]
    {g : C → Q} (hg : Measurable g) {F : B × D × A × C → ℝ≥0∞} (hF : Measurable F) :
    Measurable fun p : A × B × C => ∫⁻ d, F (p.2.1, d, p.1, p.2.2) ∂κ (g p.2.2) :=
  Measurable.lintegral_kernel_prod_right' (κ := κ.comap (fun p : A × B × C => g p.2.2) (by fun_prop))
    (f := fun q => F (q.1.2.1, q.2, q.1.1, q.1.2.2)) (by fun_prop)

private theorem measurable_partial {A B C : Type*} [MeasurableSpace A] [MeasurableSpace B]
    [MeasurableSpace C] (μ : Measure B) [IsProbabilityMeasure μ] {F : A × B → C} {G : C → ℝ≥0∞}
    (hF : Measurable F) (hG : Measurable G) : Measurable fun a => ∫⁻ b, G (F (a, b)) ∂μ :=
  Measurable.lintegral_prod_right' (f := fun q => G (F q)) (hG.comp hF)

private theorem lintegral_swapped {A B C D Q : Type*} [MeasurableSpace A] [MeasurableSpace B]
    [MeasurableSpace C] [MeasurableSpace D] [MeasurableSpace Q] (κ : Kernel Q D) [IsSFiniteKernel κ]
    (μ : Measure C) [SFinite μ] (ν : Measure B) [SFinite ν] {g : C → Q} (hg : Measurable g)
    {F : A × C × B × D → ℝ≥0∞} (hF : Measurable F) (a : A) :
    ∫⁻ c, ∫⁻ b, ∫⁻ d, F (a, c, b, d) ∂κ (g c) ∂ν ∂μ =
      ∫⁻ b, ∫⁻ c, ∫⁻ d, F (a, c, b, d) ∂κ (g c) ∂μ ∂ν :=
  lintegral_lintegral_swap (Measurable.aemeasurable ((measurable_swapped κ hg hF).comp
    (f := fun q : C × B => (a, q.2, q.1)) (by fun_prop)))

private theorem lintegral_swapped' {A B C D Q : Type*} [MeasurableSpace A] [MeasurableSpace B]
    [MeasurableSpace C] [MeasurableSpace D] [MeasurableSpace Q] (κ : Kernel Q D) [IsSFiniteKernel κ]
    (μ : Measure C) [SFinite μ] (ν : Measure B) [SFinite ν] {g : C → Q} (hg : Measurable g)
    {F : B × D × A × C → ℝ≥0∞} (hF : Measurable F) (a : A) :
    ∫⁻ c, ∫⁻ b, ∫⁻ d, F (b, d, a, c) ∂κ (g c) ∂ν ∂μ =
      ∫⁻ b, ∫⁻ c, ∫⁻ d, F (b, d, a, c) ∂κ (g c) ∂μ ∂ν :=
  lintegral_lintegral_swap (Measurable.aemeasurable ((measurable_swapped' κ hg hF).comp
    (f := fun q : C × B => (a, q.2, q.1)) (by fun_prop)))

/-- **Interchange**: composing two side-by-side lenses is putting the two composites side by side, for every
joint prior, up to the order of the latent variables. -/
def interchange (c : BayesianLens X Y) (d : BayesianLens Y Z) (c' : BayesianLens X' Y')
    (d' : BayesianLens Y' Z') :
    Regrouping ((d.tensor d').comp (c.tensor c')) ((d.comp c).tensor (d'.comp c')) where
  fwd p := ((p.2.1.1.1, p.2.1.2.1.1, p.2.1.2.2.1), p.2.1.1.2, p.2.1.2.1.2, p.2.1.2.2.2)
  back p := ((p.2.1.1.1, p.2.1.2.1), (p.2.1.1.2.1, p.2.1.2.2.1), p.2.1.1.2.2, p.2.1.2.2.2)
  measurable_fwd := by
    change Measurable fun p : (X × X') × ((c.Latent × c'.Latent) × (Y × Y') × d.Latent × d'.Latent) × Z × Z' =>
      ((p.2.1.1.1, p.2.1.2.1.1, p.2.1.2.2.1), p.2.1.1.2, p.2.1.2.1.2, p.2.1.2.2.2)
    fun_prop
  measurable_back := by
    change Measurable fun p : (X × X') × ((c.Latent × Y × d.Latent) × c'.Latent × Y' × d'.Latent) × Z × Z' =>
      ((p.2.1.1.1, p.2.1.2.1), (p.2.1.1.2.1, p.2.1.2.2.1), p.2.1.1.2.2, p.2.1.2.2.2)
    fun_prop
  back_fwd _ _ _ := rfl
  model_eq x := by
    refine Measure.ext_of_lintegral _ fun f hf => ?_
    have hf' : Measurable fun q : ((c.Latent × Y × d.Latent) × c'.Latent × Y' × d'.Latent) × Z × Z' => f q := hf
    let F : (c.Latent × Y) × (c'.Latent × Y') × (d.Latent × Z) × (d'.Latent × Z') → ℝ≥0∞ := fun p =>
      f (((p.1.1, p.1.2, p.2.2.1.1), p.2.1.1, p.2.1.2, p.2.2.2.1), p.2.2.1.2, p.2.2.2.2)
    have hF : Measurable F := by unfold F; fun_prop
    trans ∫⁻ ay, ∫⁻ bz, ∫⁻ ay', ∫⁻ bz', F (ay, ay', bz, bz') ∂d'.model ay'.2 ∂c'.model x.2 ∂d.model ay.2
      ∂c.model x.1
    · refine (lintegral_tensor_model (d.comp c) (d'.comp c') x hf).trans ?_
      refine (lintegral_comp_model d c x.1
        (f := fun p => ∫⁻ p', f ((p.1, p'.1), p.2, p'.2) ∂(d'.comp c').model x.2)
        (measurable_partial ((d'.compModel c') x.2) (F := fun q : ((c.Latent × Y × d.Latent) × Z) ×
          ((c'.Latent × Y' × d'.Latent) × Z') => ((q.1.1, q.2.1), q.1.2, q.2.2)) (by fun_prop) hf)).trans ?_
      refine lintegral_congr fun ay => lintegral_congr fun bz => ?_
      exact lintegral_comp_model d' c' x.2 (f := fun p' : (c'.Latent × Y' × d'.Latent) × Z' =>
        f (((ay.1, ay.2, bz.1), p'.1), bz.2, p'.2)) (by fun_prop)
    · refine Eq.symm ((lintegral_map (μ := ((d.tensor d').comp (c.tensor c')).model x)
        (g := fun p : ((c.Latent × c'.Latent) × (Y × Y') × d.Latent × d'.Latent) × Z × Z' =>
          (((p.1.1.1, p.1.2.1.1, p.1.2.2.1), p.1.1.2, p.1.2.1.2, p.1.2.2.2), p.2)) hf' (by fun_prop)).trans ?_)
      let G : ((c.Latent × c'.Latent) × Y × Y') × (d.Latent × d'.Latent) × Z × Z' → ℝ≥0∞ := fun p =>
        F ((p.1.1.1, p.1.2.1), (p.1.1.2, p.1.2.2), (p.2.1.1, p.2.2.1), (p.2.1.2, p.2.2.2))
      have hG : Measurable G := by unfold G; fun_prop
      have hGin : Measurable fun ay : (c.Latent × c'.Latent) × Y × Y' =>
          ∫⁻ bz, G (ay, bz) ∂(d.tensor d').model ay.2 :=
        Measurable.lintegral_kernel_prod_right' (κ := (d.tensor d').model.comap Prod.snd measurable_snd) hG
      refine (lintegral_comp_model (d.tensor d') (c.tensor c') x
        (f := fun p : ((c.Latent × c'.Latent) × (Y × Y') × d.Latent × d'.Latent) × Z × Z' =>
          f (((p.1.1.1, p.1.2.1.1, p.1.2.2.1), p.1.1.2, p.1.2.1.2, p.1.2.2.2), p.2)) (by fun_prop)).trans ?_
      refine (lintegral_tensor_model c c' x (f := fun ay => ∫⁻ bz, G (ay, bz) ∂(d.tensor d').model ay.2)
        hGin).trans ?_
      refine lintegral_congr fun ay => ?_
      refine Eq.trans (lintegral_congr fun ay' => lintegral_tensor_model d d' (ay.2, ay'.2)
        (f := fun bz => G (((ay.1, ay'.1), ay.2, ay'.2), bz)) (by fun_prop)) ?_
      exact lintegral_swapped d'.model (c'.model x.2) (d.model ay.2) measurable_snd hF ay
  inv_eq ω z := by
    refine Measure.ext_of_lintegral _ fun f hf => ?_
    have hf' : Measurable fun q : (X × X') × (c.Latent × Y × d.Latent) × c'.Latent × Y' × d'.Latent => f q := hf
    let F : (X × c.Latent) × (X' × c'.Latent) × (Y × d.Latent) × (Y' × d'.Latent) → ℝ≥0∞ := fun p =>
      f ((p.1.1, p.2.1.1), (p.1.2, p.2.2.1), p.2.1.2, p.2.2.2)
    have hF : Measurable F := by unfold F; fun_prop
    trans ∫⁻ yb, ∫⁻ xa, ∫⁻ yb', ∫⁻ xa', F (xa, xa', yb, yb') ∂c'.inv (margSnd ω) yb'.1
      ∂d'.inv (c'.push (margSnd ω)) z.2 ∂c.inv (margFst ω) yb.1 ∂d.inv (c.push (margFst ω)) z.1
    · refine (lintegral_tensor_inv (d.comp c) (d'.comp c') ω z hf).trans ?_
      refine (lintegral_comp_inv d c (margFst ω) z.1
        (f := fun p => ∫⁻ p', f ((p.1, p'.1), p.2, p'.2) ∂(d'.comp c').inv (margSnd ω) z.2)
        (measurable_partial ((d'.compInv c' (margSnd ω)) z.2) (F := fun q : (X × c.Latent × Y × d.Latent) ×
          (X' × c'.Latent × Y' × d'.Latent) => ((q.1.1, q.2.1), q.1.2, q.2.2)) (by fun_prop) hf)).trans ?_
      refine lintegral_congr fun yb => lintegral_congr fun xa => ?_
      exact lintegral_comp_inv d' c' (margSnd ω) z.2 (f := fun p' : X' × c'.Latent × Y' × d'.Latent =>
        f ((xa.1, p'.1), (xa.2, yb), p'.2)) (by fun_prop)
    · refine Eq.symm ((lintegral_map (μ := ((d.tensor d').comp (c.tensor c')).inv ω z)
        (g := fun p : (X × X') × (c.Latent × c'.Latent) × (Y × Y') × d.Latent × d'.Latent =>
          (p.1, (p.2.1.1, p.2.2.1.1, p.2.2.2.1), p.2.1.2, p.2.2.1.2, p.2.2.2.2)) hf' (by fun_prop)).trans ?_)
      let G : ((X × X') × c.Latent × c'.Latent) × (Y × Y') × d.Latent × d'.Latent → ℝ≥0∞ := fun p =>
        F ((p.1.1.1, p.1.2.1), (p.1.1.2, p.1.2.2), (p.2.1.1, p.2.2.1), (p.2.1.2, p.2.2.2))
      have hG : Measurable G := by unfold G; fun_prop
      refine (lintegral_comp_inv (d.tensor d') (c.tensor c') ω z
        (f := fun p : (X × X') × (c.Latent × c'.Latent) × (Y × Y') × d.Latent × d'.Latent =>
          f (p.1, (p.2.1.1, p.2.2.1.1, p.2.2.2.1), p.2.1.2, p.2.2.1.2, p.2.2.2.2)) (by fun_prop)).trans ?_
      refine (lintegral_tensor_inv d d' _ z (f := fun yb => ∫⁻ xa, G (xa, yb) ∂(c.tensor c').inv ω yb.1)
        (Measurable.lintegral_kernel_prod_right (κ := ((c.tensor c').inv ω).comap Prod.fst measurable_fst)
          (f := fun yb xa => G (xa, yb)) (by exact hG.comp measurable_swap))).trans ?_
      rw [margFst_push, margSnd_push]
      refine lintegral_congr fun yb => ?_
      refine Eq.trans (lintegral_congr fun yb' => lintegral_tensor_inv c c' ω (yb.1, yb'.1)
        (f := fun xa => G (xa, ((yb.1, yb'.1), yb.2, yb'.2))) (by fun_prop)) ?_
      exact lintegral_swapped' (c'.inv (margSnd ω)) (d'.inv (c'.push (margSnd ω)) z.2)
        (c.inv (margFst ω) yb.1) measurable_fst hF yb

/-! ### Exactness side by side -/

theorem isExact_iff (c : BayesianLens X Y) : c.IsExact ↔ ∀ π, c.IsExactAt π := Iff.rfl

theorem IsExactAt.lintegral {c : BayesianLens X Y} {π : ProbabilityMeasure X} (hc : c.IsExactAt π)
    {f : Y × X × c.Latent → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ y, ∫⁻ q, f (y, q) ∂c.inv π y ∂(c.push π : Measure Y) =
      ∫⁻ x, ∫⁻ q, f (q.2, x, q.1) ∂c.model x ∂(π : Measure X) := by
  rw [← Measure.lintegral_compProd hf, hc, lintegral_map hf (by fun_prop),
    Measure.lintegral_compProd (by fun_prop)]

/-- The joint prior of two independent variables. -/
noncomputable def indep (π : ProbabilityMeasure X) (π' : ProbabilityMeasure X') : ProbabilityMeasure (X × X') :=
  ⟨(π : Measure X).prod (π' : Measure X'), inferInstance⟩

theorem margFst_indep (π : ProbabilityMeasure X) (π' : ProbabilityMeasure X') :
    margFst (indep π π') = π := Subtype.ext (by
  change ((π : Measure X).prod (π' : Measure X')).map Prod.fst = _
  simp [Measure.map_fst_prod])

theorem margSnd_indep (π : ProbabilityMeasure X) (π' : ProbabilityMeasure X') :
    margSnd (indep π π') = π' := Subtype.ext (by
  change ((π : Measure X).prod (π' : Measure X')).map Prod.snd = _
  simp [Measure.map_snd_prod])

/-- Independent priors are pushed forward to independent ones. -/
theorem push_indep (c : BayesianLens X Y) (d : BayesianLens X' Y') (π : ProbabilityMeasure X)
    (π' : ProbabilityMeasure X') : (c.tensor d).push (indep π π') = indep (c.push π) (d.push π') := by
  apply Subtype.ext
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  have hm : Measurable fun x : X × X' => ∫⁻ q, f q.2 ∂(c.tensor d).model x :=
    Measurable.lintegral_kernel (f := fun q : (c.tensor d).Latent × Y × Y' => f q.2) (by fun_prop)
  have hd : ∀ y, ∫⁻ y', f (y, y') ∂(d.push π' : Measure Y') =
      ∫⁻ x', ∫⁻ q', f (y, q'.2) ∂d.model x' ∂(π' : Measure X') := fun y =>
    lintegral_push d π' (f := fun y' => f (y, y')) (by fun_prop)
  have hin : Measurable fun y => ∫⁻ y', f (y, y') ∂(d.push π' : Measure Y') :=
    Measurable.lintegral_prod_right' hf
  refine (lintegral_push (c.tensor d) (indep π π') hf).trans ?_
  refine (lintegral_prod _ hm.aemeasurable).trans ?_
  refine Eq.trans ?_ (lintegral_prod _ hf.aemeasurable).symm
  refine Eq.trans ?_ (lintegral_push c π hin).symm
  refine lintegral_congr fun x => ?_
  refine Eq.trans (lintegral_congr fun x' =>
    lintegral_tensor_model c d (x, x') (f := fun q => f q.2) (by fun_prop)) ?_
  refine (lintegral_swapped d.model (π' : Measure X') (c.model x) (g := fun x' => x') measurable_id
    (F := fun q : X × X' × (c.Latent × Y) × (d.Latent × Y') => f (q.2.2.1.2, q.2.2.2.2)) (by fun_prop) x).trans ?_
  exact lintegral_congr fun q => (hd q.2).symm

/-- **Exact inversions side by side are exact for independent priors.** -/
theorem IsExactAt.tensor {c : BayesianLens X Y} {d : BayesianLens X' Y'} {π : ProbabilityMeasure X}
    {π' : ProbabilityMeasure X'} (hc : c.IsExactAt π) (hd : d.IsExactAt π') :
    (c.tensor d).IsExactAt (indep π π') := by
  unfold IsExactAt
  rw [push_indep]
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  have hf' : Measurable fun q : (Y × Y') × (X × X') × c.Latent × d.Latent => f q := hf
  let F : (Y × X × c.Latent) × (Y' × X' × d.Latent) → ℝ≥0∞ := fun q =>
    f ((q.1.1, q.2.1), (q.1.2.1, q.2.2.1), q.1.2.2, q.2.2.2)
  have hF : Measurable F := by unfold F; fun_prop
  -- the joint law of `(y', x', a')`, from the side of `y'` and from the side of `x'`
  let R : Y × X × c.Latent → ℝ≥0∞ := fun p =>
    ∫⁻ x', ∫⁻ q', F (p, (q'.2, x', q'.1)) ∂d.model x' ∂(π' : Measure X')
  have hR : Measurable R := by
    have h1 : Measurable fun p : (Y × X × c.Latent) × X' =>
        ∫⁻ q', F (p.1, (q'.2, p.2, q'.1)) ∂d.model p.2 :=
      Measurable.lintegral_kernel_prod_right' (κ := d.model.comap Prod.snd measurable_snd)
        (f := fun q : ((Y × X × c.Latent) × X') × (d.Latent × Y') => F (q.1.1, (q.2.2, q.1.2, q.2.1)))
        (by fun_prop)
    exact Measurable.lintegral_prod_right' h1
  have hd' : ∀ p, ∫⁻ y', ∫⁻ q', F (p, (y', q')) ∂d.inv π' y' ∂(d.push π' : Measure Y') = R p := fun p =>
    hd.lintegral (f := fun q => F (p, q)) (by fun_prop)
  have hin : Measurable fun y : Y × Y' => ∫⁻ q, f (y, q) ∂(c.tensor d).inv (indep π π') y :=
    Measurable.lintegral_kernel_prod_right' hf
  have hmod : Measurable fun x : X × X' =>
      ∫⁻ q : (c.tensor d).Latent × Y × Y', f (q.2, x, q.1) ∂(c.tensor d).model x :=
    Measurable.lintegral_kernel_prod_right' (κ := (c.tensor d).model)
      (f := fun q : (X × X') × (c.tensor d).Latent × Y × Y' => f (q.2.2, q.1, q.2.1)) (by fun_prop)
  trans ∫⁻ y, ∫⁻ p, R (y, p) ∂c.inv π y ∂(c.push π : Measure Y)
  · refine (Measure.lintegral_compProd hf).trans ((lintegral_prod _ hin.aemeasurable).trans ?_)
    refine lintegral_congr fun y => ?_
    refine Eq.trans (lintegral_congr fun y' => (lintegral_tensor_inv c d (indep π π') (y, y')
      (f := fun q => f ((y, y'), q)) (by fun_prop))) ?_
    rw [margFst_indep, margSnd_indep]
    refine (lintegral_swapped (d.inv π') (d.push π' : Measure Y') (c.inv π y) (g := fun y' => y') measurable_id
      (F := fun q : Y × Y' × (X × c.Latent) × (X' × d.Latent) => F ((q.1, q.2.2.1), (q.2.1, q.2.2.2)))
      (by fun_prop) y).trans ?_
    exact lintegral_congr fun p => hd' (y, p)
  · refine (hc.lintegral hR).trans ?_
    refine Eq.symm ((lintegral_map (g := fun p : (X × X') × (c.Latent × d.Latent) × Y × Y' =>
      (p.2.2, p.1, p.2.1)) hf' (by fun_prop)).trans ?_)
    refine (Measure.lintegral_compProd (κ := (c.tensor d).model)
      (f := fun p : (X × X') × (c.tensor d).Latent × Y × Y' => f (p.2.2, p.1, p.2.1)) (by fun_prop)).trans
      ((lintegral_prod _ hmod.aemeasurable).trans ?_)
    refine lintegral_congr fun x => ?_
    refine Eq.trans (lintegral_congr fun x' => lintegral_tensor_model c d (x, x')
      (f := fun q => f (q.2, (x, x'), q.1)) (by fun_prop)) ?_
    exact lintegral_swapped d.model (π' : Measure X') (c.model x) (g := fun x' => x') measurable_id
      (F := fun q : X × X' × (c.Latent × Y) × (d.Latent × Y') =>
        F ((q.2.2.1.2, q.1, q.2.2.1.1), (q.2.2.2.2, q.2.1, q.2.2.2.1))) (by fun_prop) x

variable (X) in
/-- The lens that observes nothing. Its inversion returns the prior. -/
noncomputable def discard : BayesianLens X PUnit where
  Latent := PUnit
  model := Kernel.deterministic (fun _ => (PUnit.unit, PUnit.unit)) (by fun_prop)
  inv π := Kernel.const _ ((π : Measure X).map fun x => (x, PUnit.unit))
  markovInv π := by
    have : IsProbabilityMeasure ((π : Measure X).map fun x => (x, (PUnit.unit : PUnit.{u + 1}))) :=
      (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance
    infer_instance

theorem lintegral_discard_inv (π : ProbabilityMeasure X) (y : PUnit) {f : X × (discard X).Latent → ℝ≥0∞}
    (hf : Measurable f) : ∫⁻ q, f q ∂(discard X).inv π y = ∫⁻ x, f (x, PUnit.unit) ∂(π : Measure X) :=
  lintegral_map (μ := (π : Measure X)) (g := fun x => (x, (PUnit.unit : PUnit.{u + 1}))) hf (by fun_prop)

theorem lintegral_discard_model (x : X) {f : (discard X).Latent × PUnit → ℝ≥0∞}
    (hf : Measurable f) : ∫⁻ q, f q ∂(discard X).model x = f (PUnit.unit, PUnit.unit) :=
  lintegral_dirac' _ hf

theorem isExact_discard : (discard X).IsExact := by
  intro π
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  rw [Measure.lintegral_compProd hf, lintegral_map hf (by fun_prop),
    Measure.lintegral_compProd (by fun_prop)]
  have h1 : ∀ y, ∫⁻ q, f (y, q) ∂(discard X).inv π y = ∫⁻ x, f (PUnit.unit, x, PUnit.unit) ∂(π : Measure X) :=
    fun y => lintegral_discard_inv π y (f := fun q => f (y, q)) (by fun_prop)
  have h2 : ∀ x, ∫⁻ q, f (q.2, x, q.1) ∂(discard X).model x = f (PUnit.unit, x, PUnit.unit) :=
    fun x => lintegral_discard_model x (f := fun q => f (q.2, x, q.1)) (by fun_prop)
  rw [lintegral_congr h1, lintegral_congr h2]
  simp

/-- Two equal fair coins. -/
noncomputable def equalCoins : ProbabilityMeasure (Bool × Bool) :=
  ⟨(2⁻¹ : ℝ≥0∞) • Measure.dirac (true, true) + (2⁻¹ : ℝ≥0∞) • Measure.dirac (false, false),
    ⟨by simp [ENNReal.inv_two_add_inv_two]⟩⟩

theorem lintegral_equalCoins (f : Bool × Bool → ℝ≥0∞) :
    ∫⁻ x, f x ∂(equalCoins : Measure (Bool × Bool)) = 2⁻¹ * f (true, true) + 2⁻¹ * f (false, false) := by
  change ∫⁻ x, f x ∂((2⁻¹ : ℝ≥0∞) • Measure.dirac (true, true) + (2⁻¹ : ℝ≥0∞) • Measure.dirac (false, false)) = _
  simp [lintegral_add_measure, lintegral_smul_measure]

/-- **In general exact inversions side by side are not exact** (AutoBayes, the remark on the lax tensor): with two
equal coins as the prior and nothing observed, the inversion returns two independent coins. -/
theorem not_isExact_tensor :
    (discard Bool).IsExact ∧ ¬ ((discard Bool).tensor (discard Bool)).IsExactAt equalCoins := by
  refine ⟨isExact_discard, fun h => ?_⟩
  let g : Bool × Bool → ℝ≥0∞ := fun b => if b = (true, false) then 1 else 0
  have hg : Measurable g := .of_discrete
  have h1 := h.lintegral (f := fun q => g q.2.1) (by fun_prop)
  have hu : ∀ u : Bool → ℝ≥0∞, ∫⁻ b, u b ∂(margFst equalCoins : Measure Bool) = 2⁻¹ * u true + 2⁻¹ * u false :=
    fun u => (lintegral_map .of_discrete measurable_fst).trans (lintegral_equalCoins fun b => u b.1)
  have hv : ∀ u : Bool → ℝ≥0∞, ∫⁻ b, u b ∂(margSnd equalCoins : Measure Bool) = 2⁻¹ * u true + 2⁻¹ * u false :=
    fun u => (lintegral_map .of_discrete measurable_snd).trans (lintegral_equalCoins fun b => u b.2)
  have h2 : ∀ y, ∫⁻ q, g q.1 ∂((discard Bool).tensor (discard Bool)).inv equalCoins y = 2⁻¹ * 2⁻¹ := fun y => by
    refine (lintegral_tensor_inv (discard Bool) (discard Bool) equalCoins y (f := fun q => g q.1)
      (by fun_prop)).trans ?_
    have h3 : ∀ p : Bool × (discard Bool).Latent, ∫⁻ p' : Bool × (discard Bool).Latent, g (p.1, p'.1)
        ∂(discard Bool).inv (margSnd equalCoins) y.2 = 2⁻¹ * g (p.1, true) + 2⁻¹ * g (p.1, false) := fun p =>
      (lintegral_discard_inv _ _ (f := fun p' => g (p.1, p'.1)) (by fun_prop)).trans (hv _)
    refine (lintegral_congr h3).trans ((lintegral_discard_inv _ _
      (f := fun p => 2⁻¹ * g (p.1, true) + 2⁻¹ * g (p.1, false)) (by fun_prop)).trans ((hu _).trans ?_))
    simp [g]
  rw [lintegral_congr h2, lintegral_equalCoins] at h1
  simp [g] at h1

end BayesianLens

namespace Game

/-- `c'` is `c` with its latent space and its energy space rewritten. -/
structure Regrouping (c c' : Game X Y) extends
    BayesianLens.Regrouping c.toBayesianLens c'.toBayesianLens where
  /-- the energy spaces are linearly equivalent -/
  onEnergy : c.E ≃L[ℝ] c'.E
  energy_eq : ∀ x a y, c'.energy (x, fwd (x, a, y)) y = onEnergy (c.energy (x, a) y)
  entropy_eq : ∀ π y, c'.entropy π y = onEnergy (c.entropy π y)
  scal_eq : ∀ v, c'.scal (onEnergy v) = c.scal v

/-- **A regrouped game has the same loss.** The new energy has to be integrable. -/
theorem Regrouping.loss_eq {c c' : Game X Y} (r : Regrouping c c') (π : ProbabilityMeasure X) (y : Y)
    (h : Integrable (fun q => c'.energy q y) (c'.inv π y)) : c'.loss π y = r.onEnergy (c.loss π y) := by
  have hm := r.measurable_fwd
  have h' := h.aestronglyMeasurable
  rw [r.inv_eq] at h'
  simp only [loss, vectorLoss]
  rw [r.inv_eq, integral_map (by fun_prop) h', r.entropy_eq, map_sub, ← ContinuousLinearEquiv.integral_comp_comm]
  simp only [r.energy_eq]

theorem Regrouping.scalarLoss_eq {c c' : Game X Y} (r : Regrouping c c') (π : ProbabilityMeasure X) (y : Y)
    (h : Integrable (fun q => c'.energy q y) (c'.inv π y)) : c'.scalarLoss π y = c.scalarLoss π y := by
  simp only [scalarLoss, r.loss_eq π y h, r.scal_eq]

variable (X) in
/-- The identity game: no energy, no entropy. -/
noncomputable def id : Game X X where
  toBayesianLens := BayesianLens.id X
  E := PUnit
  spaceE := { norm_smul_le := fun _ _ => by simp }
  energy _ _ := 0
  entropy _ _ := 0
  scal _ := 0

/-- **Right unit law** for games. -/
noncomputable def compId (d : Game X Y) : Regrouping d (d.comp (id X)) where
  toRegrouping := d.toBayesianLens.compId
  onEnergy := (ContinuousLinearEquiv.uniqueProd ℝ d.E PUnit.{u + 1}).symm
  energy_eq _ _ _ := rfl
  entropy_eq π y := by
    refine Prod.ext (Subsingleton.elim (α := PUnit.{u + 1}) _ _) ?_
    change d.entropy ((BayesianLens.id X).push π) y = d.entropy π y
    rw [BayesianLens.push_id]
  scal_eq v := by change (0 : ℝ) + d.scal v = d.scal v; simp

/-- **Left unit law** for games. The averaged entropy is that at the point `y`, for which `{y}` has to be measurable. -/
noncomputable def idComp [MeasurableSingletonClass Y] (c : Game X Y) : Regrouping c ((id Y).comp c) where
  toRegrouping := c.toBayesianLens.idComp
  onEnergy := (ContinuousLinearEquiv.prodUnique ℝ c.E PUnit.{u + 1}).symm
  energy_eq _ _ _ := rfl
  entropy_eq π y := by
    refine Prod.ext ?_ (Subsingleton.elim (α := PUnit.{u + 1}) _ _)
    exact integral_dirac (fun yb : Y × PUnit.{u + 1} => c.entropy π yb.1) (y, PUnit.unit)
  scal_eq v := by change c.scal v + (0 : ℝ) = c.scal v; simp

/-- **Associativity** for games. The averaged entropies have to be integrable. -/
noncomputable def assoc (e : Game Z W) (d : Game Y Z) (c : Game X Y)
    (hc : ∀ π w, Integrable (fun yb : Y × d.Latent × Z × e.Latent => c.entropy π yb.1)
      ((e.toBayesianLens.compInv d.toBayesianLens (c.push π)) w))
    (hd : ∀ π w, Integrable (fun zb : Z × e.Latent => d.entropy (c.push π) zb.1)
      (e.inv (d.push (c.push π)) w)) :
    Regrouping ((e.comp d).comp c) (e.comp (d.comp c)) where
  toRegrouping := BayesianLens.assoc e.toBayesianLens d.toBayesianLens c.toBayesianLens
  onEnergy := (ContinuousLinearEquiv.prodAssoc ℝ c.E d.E e.E).symm
  energy_eq _ _ _ := rfl
  entropy_eq π w := by
    change (∫ zb, ((d.comp c).entropy π zb.1) ∂e.inv ((d.toBayesianLens.comp c.toBayesianLens).push π) w,
      e.entropy ((d.toBayesianLens.comp c.toBayesianLens).push π) w) =
      ((∫ yb, c.entropy π yb.1 ∂(e.toBayesianLens.compInv d.toBayesianLens (c.push π)) w,
        ∫ zb, d.entropy (c.push π) zb.1 ∂e.inv (d.push (c.push π)) w), e.entropy (d.push (c.push π)) w)
    rw [BayesianLens.push_comp]
    refine Prod.ext ?_ rfl
    have h := hc π w
    rw [comp_inv_apply] at h ⊢
    have hm : Measurable fun p : (Z × e.Latent) × Y × d.Latent => (p.2.1, p.2.2, p.1) := by fun_prop
    have h' := h.comp_measurable hm
    have h2 : ∫ yb : Y × d.Latent × Z × e.Latent, c.entropy π yb.1
        ∂((e.inv (d.push (c.push π)) w) ⊗ₘ (d.inv (c.push π)).prodMkRight e.Latent).map
          (fun p => (p.2.1, p.2.2, p.1)) =
        ∫ zb : Z × e.Latent, ∫ yb : Y × d.Latent, c.entropy π yb.1 ∂d.inv (c.push π) zb.1
          ∂e.inv (d.push (c.push π)) w := by
      rw [integral_map hm.aemeasurable h.aestronglyMeasurable]
      exact Measure.integral_compProd h'
    refine Eq.trans ?_ (congrArg (fun v => (v, ∫ zb, d.entropy (c.push π) zb.1 ∂e.inv (d.push (c.push π)) w)) h2.symm)
    exact integral_pair (Integrable.integral_compProd (κ := Kernel.const Unit (e.inv (d.push (c.push π)) w))
      (η := Kernel.prodMkLeft Unit ((d.inv (c.push π)).prodMkRight e.Latent)) (a := ()) h') (hd π w)
  scal_eq v := by
    change c.scal v.1 + d.scal v.2.1 + e.scal v.2.2 = c.scal v.1 + (d.scal v.2.1 + e.scal v.2.2)
    ring

/-- Two games side by side: energies and entropies are paired, the scalarisations add. -/
noncomputable def tensor (c : Game X Y) (d : Game X' Y') : Game (X × X') (Y × Y') where
  toBayesianLens := c.toBayesianLens.tensor d.toBayesianLens
  E := c.E × d.E
  energy p y := (c.energy (p.1.1, p.2.1) y.1, d.energy (p.1.2, p.2.2) y.2)
  entropy ω y := (c.entropy (BayesianLens.margFst ω) y.1, d.entropy (BayesianLens.margSnd ω) y.2)
  scal v := c.scal v.1 + d.scal v.2

/-- **The loss of two games side by side** is the pair of their losses, each at its own marginal of the prior. -/
theorem loss_tensor (c : Game X Y) (d : Game X' Y') (ω : ProbabilityMeasure (X × X')) (y : Y × Y')
    (hc : Integrable (fun p => c.energy p y.1) (c.inv (BayesianLens.margFst ω) y.1))
    (hd : Integrable (fun p => d.energy p y.2) (d.inv (BayesianLens.margSnd ω) y.2)) :
    (c.tensor d).loss ω y = (c.loss (BayesianLens.margFst ω) y.1, d.loss (BayesianLens.margSnd ω) y.2) := by
  set μ := c.inv (BayesianLens.margFst ω) y.1
  set ν := d.inv (BayesianLens.margSnd ω) y.2
  let e : (X × c.Latent) × X' × d.Latent ≃ᵐ (X × X') × c.Latent × d.Latent :=
    { toFun := fun p => ((p.1.1, p.2.1), p.1.2, p.2.2)
      invFun := fun p => ((p.1.1, p.2.1), p.1.2, p.2.2)
      left_inv := fun _ => rfl
      right_inv := fun _ => rfl
      measurable_toFun := by simp only [Equiv.coe_fn_mk]; fun_prop
      measurable_invFun := by simp only [Equiv.coe_fn_symm_mk]; fun_prop }
  have hinv : (c.tensor d).inv ω y = (μ.prod ν).map e := by
    change ((c.inv (BayesianLens.margFst ω) ∥ₖ d.inv (BayesianLens.margSnd ω)).map
      fun p => ((p.1.1, p.2.1), p.1.2, p.2.2)) y = _
    rw [Kernel.map_apply _ (by fun_prop), Kernel.parallelComp_apply]
    rfl
  have key : ∫ q, (c.tensor d).energy q y ∂(c.tensor d).inv ω y =
      (∫ p, c.energy p y.1 ∂μ, ∫ p, d.energy p y.2 ∂ν) := by
    rw [hinv]
    refine (integral_map_equiv _ _).trans ?_
    refine (integral_pair (hc.comp_fst ν) (hd.comp_snd μ)).trans ?_
    refine Prod.ext ((integral_fun_fst fun p => c.energy p y.1).trans ?_)
      ((integral_fun_snd fun p => d.energy p y.2).trans ?_) <;> simp
  change _ - _ = _
  rw [key]
  rfl

theorem scalarLoss_tensor (c : Game X Y) (d : Game X' Y') (ω : ProbabilityMeasure (X × X')) (y : Y × Y')
    (hc : Integrable (fun p => c.energy p y.1) (c.inv (BayesianLens.margFst ω) y.1))
    (hd : Integrable (fun p => d.energy p y.2) (d.inv (BayesianLens.margSnd ω) y.2)) :
    (c.tensor d).scalarLoss ω y =
      c.scalarLoss (BayesianLens.margFst ω) y.1 + d.scalarLoss (BayesianLens.margSnd ω) y.2 := by
  simp only [scalarLoss, loss_tensor c d ω y hc hd]; rfl

end Game
end Lenticulum
