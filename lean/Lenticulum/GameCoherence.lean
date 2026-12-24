import Lenticulum.GameCategory

/-!
# Regroupings inside composites, and their coherence

`vault/Foundations/Scalar and Multivariate Energy.md` §4. `GameCategory.lean` has the unit and associativity laws as `Regrouping`s. Here:

* `whiskerLeft`, `whiskerRight`: a regrouping of one part regroups the composite, for lenses and for games. `Game.whiskerRight` needs the entropy of the first
  game to be measurable under the inversion of the regrouped second one.
* `whisker_exchange`, `assoc_natural`, `pentagon`, `triangle`: the coherence laws, for lenses. Two regroupings count as equal if their maps `fwd` are, since `fwd`
  determines `back` almost everywhere (`back_ae_unique`, for `MeasurableEq c.Latent`). In `triangle` the maps `back` do differ, off the support of the model.
* `Game.interchange`: composing games side by side is putting composites side by side, up to regrouping.

The unit laws only go from a lens to its composite with the identity (`GameCategory.lean`), so with these 2-cells the unit laws are not isomorphisms.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal

namespace Lenticulum

universe u

variable {X Y Z W U X' Y' Z' : Type u} [MeasurableSpace X] [MeasurableSpace Y] [MeasurableSpace Z] [MeasurableSpace W] [MeasurableSpace U]
  [MeasurableSpace X'] [MeasurableSpace Y'] [MeasurableSpace Z']

namespace BayesianLens

variable {c c' c'' : BayesianLens X Y} {d d' : BayesianLens Y Z}

namespace Regrouping

theorem lintegral_model (r : Regrouping c c') (x : X) {f : c'.Latent × Y → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ q, f q ∂c'.model x = ∫⁻ p, f (r.fwd (x, p.1, p.2), p.2) ∂c.model x := by
  have hm := r.measurable_fwd
  rw [r.model_eq, lintegral_map hf (by fun_prop)]

theorem lintegral_inv (r : Regrouping c c') (π : ProbabilityMeasure X) (y : Y) {f : X × c'.Latent → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ q, f q ∂c'.inv π y = ∫⁻ p, f (p.1, r.fwd (p.1, p.2, y)) ∂c.inv π y := by
  have hm := r.measurable_fwd
  rw [r.inv_eq, lintegral_map hf (by fun_prop)]

/-- A regrouping does not change the law of the output. -/
theorem push_eq (r : Regrouping c c') (π : ProbabilityMeasure X) : c'.push π = c.push π := by
  apply Subtype.ext
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  refine (lintegral_push c' π hf).trans (Eq.trans ?_ (lintegral_push c π hf).symm)
  exact lintegral_congr fun x => r.lintegral_model x (f := fun q => f q.2) (by fun_prop)

variable (c) in
/-- The identity regrouping. -/
def refl : Regrouping c c where
  fwd p := p.2.1
  back p := p.2.1
  measurable_fwd := by fun_prop
  measurable_back := by fun_prop
  back_fwd _ _ _ := rfl
  model_eq x := by simp
  inv_eq π y := by simp

/-- `back` is determined by `fwd`, at almost every value of the new latent space. -/
theorem back_ae_unique [MeasurableEq c.Latent] (r s : Regrouping c c') (h : r.fwd = s.fwd) (x : X) :
    ∀ᵐ p ∂c'.model x, r.back (x, p.1, p.2) = s.back (x, p.1, p.2) := by
  have h1 := r.measurable_fwd
  have h2 := r.measurable_back
  have h3 := s.measurable_back
  rw [r.model_eq, ae_map_iff (by fun_prop) (measurableSet_eq_fun (by fun_prop) (by fun_prop))]
  refine .of_forall fun p => ?_
  simp only [r.back_fwd]
  rw [h, s.back_fwd]

/-- **A regrouping of the first part** regroups the composite. -/
def whiskerLeft (d : BayesianLens Y Z) (r : Regrouping c c') : Regrouping (d.comp c) (d.comp c') where
  fwd p := (r.fwd (p.1, p.2.1.1, p.2.1.2.1), p.2.1.2.1, p.2.1.2.2)
  back p := (r.back (p.1, p.2.1.1, p.2.1.2.1), p.2.1.2.1, p.2.1.2.2)
  measurable_fwd := by
    have := r.measurable_fwd
    change Measurable fun p : X × (c.Latent × Y × d.Latent) × Z => (r.fwd (p.1, p.2.1.1, p.2.1.2.1), p.2.1.2.1, p.2.1.2.2)
    fun_prop
  measurable_back := by
    have := r.measurable_back
    change Measurable fun p : X × (c'.Latent × Y × d.Latent) × Z => (r.back (p.1, p.2.1.1, p.2.1.2.1), p.2.1.2.1, p.2.1.2.2)
    fun_prop
  back_fwd := by
    rintro x ⟨a, y, b⟩ z
    change (r.back (x, r.fwd (x, a, y), y), y, b) = _
    rw [r.back_fwd]
  model_eq x := by
    have hm := r.measurable_fwd
    refine Measure.ext_of_lintegral _ fun f hf => ?_
    have hf' : Measurable fun q : (c'.Latent × Y × d.Latent) × Z => f q := hf
    have hin : Measurable fun ay : c'.Latent × Y => ∫⁻ bz, f ((ay.1, ay.2, bz.1), bz.2) ∂d.model ay.2 :=
      Measurable.lintegral_kernel_prod_right (κ := d.model.comap Prod.snd measurable_snd)
        (f := fun ay bz => f ((ay.1, ay.2, bz.1), bz.2)) (by fun_prop)
    refine (lintegral_comp_model d c' x hf).trans ?_
    refine (r.lintegral_model x hin).trans ?_
    refine Eq.symm ((lintegral_map (μ := d.compModel c x)
      (g := fun p : (c.Latent × Y × d.Latent) × Z => ((r.fwd (x, p.1.1, p.1.2.1), p.1.2.1, p.1.2.2), p.2)) hf' (by fun_prop)).trans ?_)
    exact lintegral_comp_model d c x (f := fun p : (c.Latent × Y × d.Latent) × Z =>
      f ((r.fwd (x, p.1.1, p.1.2.1), p.1.2.1, p.1.2.2), p.2)) (by fun_prop)
  inv_eq π z := by
    have hm := r.measurable_fwd
    refine Measure.ext_of_lintegral _ fun f hf => ?_
    have hf' : Measurable fun q : X × c'.Latent × Y × d.Latent => f q := hf
    refine (lintegral_comp_inv d c' π z hf).trans ?_
    rw [r.push_eq]
    refine Eq.symm ((lintegral_map (μ := d.compInv c π z)
      (g := fun p : X × c.Latent × Y × d.Latent => (p.1, r.fwd (p.1, p.2.1, p.2.2.1), p.2.2.1, p.2.2.2)) hf' (by fun_prop)).trans ?_)
    refine (lintegral_comp_inv d c π z (f := fun p : X × c.Latent × Y × d.Latent =>
      f (p.1, r.fwd (p.1, p.2.1, p.2.2.1), p.2.2.1, p.2.2.2)) (by fun_prop)).trans ?_
    exact lintegral_congr fun yb => (r.lintegral_inv π yb.1 (f := fun xa : X × c'.Latent => f (xa.1, xa.2, yb)) (by fun_prop)).symm

/-- **A regrouping of the second part** regroups the composite. -/
def whiskerRight (s : Regrouping d d') (c : BayesianLens X Y) : Regrouping (d.comp c) (d'.comp c) where
  fwd p := (p.2.1.1, p.2.1.2.1, s.fwd (p.2.1.2.1, p.2.1.2.2, p.2.2))
  back p := (p.2.1.1, p.2.1.2.1, s.back (p.2.1.2.1, p.2.1.2.2, p.2.2))
  measurable_fwd := by
    have := s.measurable_fwd
    change Measurable fun p : X × (c.Latent × Y × d.Latent) × Z => (p.2.1.1, p.2.1.2.1, s.fwd (p.2.1.2.1, p.2.1.2.2, p.2.2))
    fun_prop
  measurable_back := by
    have := s.measurable_back
    change Measurable fun p : X × (c.Latent × Y × d'.Latent) × Z => (p.2.1.1, p.2.1.2.1, s.back (p.2.1.2.1, p.2.1.2.2, p.2.2))
    fun_prop
  back_fwd := by
    rintro x ⟨a, y, b⟩ z
    change (a, y, s.back (y, s.fwd (y, b, z), z)) = _
    rw [s.back_fwd]
  model_eq x := by
    have hm := s.measurable_fwd
    refine Measure.ext_of_lintegral _ fun f hf => ?_
    have hf' : Measurable fun q : (c.Latent × Y × d'.Latent) × Z => f q := hf
    refine (lintegral_comp_model d' c x hf).trans ?_
    refine Eq.symm ((lintegral_map (μ := d.compModel c x)
      (g := fun p : (c.Latent × Y × d.Latent) × Z => ((p.1.1, p.1.2.1, s.fwd (p.1.2.1, p.1.2.2, p.2)), p.2)) hf' (by fun_prop)).trans ?_)
    refine (lintegral_comp_model d c x (f := fun p : (c.Latent × Y × d.Latent) × Z =>
      f ((p.1.1, p.1.2.1, s.fwd (p.1.2.1, p.1.2.2, p.2)), p.2)) (by fun_prop)).trans ?_
    exact lintegral_congr fun ay => (s.lintegral_model ay.2 (f := fun bz : d'.Latent × Z => f ((ay.1, ay.2, bz.1), bz.2)) (by fun_prop)).symm
  inv_eq π z := by
    have hm := s.measurable_fwd
    refine Measure.ext_of_lintegral _ fun f hf => ?_
    have hf' : Measurable fun q : X × c.Latent × Y × d'.Latent => f q := hf
    have hin : Measurable fun yb : Y × d'.Latent => ∫⁻ xa, f (xa.1, xa.2, yb) ∂c.inv π yb.1 :=
      Measurable.lintegral_kernel_prod_right (κ := (c.inv π).comap Prod.fst measurable_fst)
        (f := fun yb xa => f (xa.1, xa.2, yb)) (by fun_prop)
    refine (lintegral_comp_inv d' c π z hf).trans ?_
    refine (s.lintegral_inv (c.push π) z hin).trans ?_
    refine Eq.symm ((lintegral_map (μ := d.compInv c π z)
      (g := fun p : X × c.Latent × Y × d.Latent => (p.1, p.2.1, p.2.2.1, s.fwd (p.2.2.1, p.2.2.2, z))) hf' (by fun_prop)).trans ?_)
    exact lintegral_comp_inv d c π z (f := fun p : X × c.Latent × Y × d.Latent =>
      f (p.1, p.2.1, p.2.2.1, s.fwd (p.2.2.1, p.2.2.2, z))) (by fun_prop)

/-! ### Coherence -/

theorem whiskerLeft_trans (d : BayesianLens Y Z) (r : Regrouping c c') (r' : Regrouping c' c'') :
    (whiskerLeft d (r.trans r')).fwd = ((whiskerLeft d r).trans (whiskerLeft d r')).fwd := rfl

theorem whiskerRight_trans {d'' : BayesianLens Y Z} (s : Regrouping d d') (s' : Regrouping d' d'') (c : BayesianLens X Y) :
    (whiskerRight (s.trans s') c).fwd = ((whiskerRight s c).trans (whiskerRight s' c)).fwd := rfl

/-- **The two parts can be regrouped in either order.** -/
theorem whisker_exchange (s : Regrouping d d') (r : Regrouping c c') :
    ((whiskerLeft d r).trans (whiskerRight s c')).fwd = ((whiskerRight s c).trans (whiskerLeft d' r)).fwd := rfl

/-- Regrouping the parts commutes with moving the brackets. -/
theorem assoc_natural {e e' : BayesianLens Z W} (t : Regrouping e e') (s : Regrouping d d') (r : Regrouping c c') :
    (((whiskerLeft (e.comp d) r).trans (whiskerRight ((whiskerLeft e s).trans (whiskerRight t d')) c')).trans (assoc e' d' c')).fwd =
      ((assoc e d c).trans ((whiskerLeft e ((whiskerLeft d r).trans (whiskerRight s c'))).trans (whiskerRight t (d'.comp c')))).fwd := rfl

/-- **The pentagon**: the two ways to move the brackets of four lenses agree. -/
theorem pentagon (f : BayesianLens W U) (e : BayesianLens Z W) (d : BayesianLens Y Z) (c : BayesianLens X Y) :
    ((assoc (f.comp e) d c).trans (assoc f e (d.comp c))).fwd =
      (((whiskerRight (assoc f e d) c).trans (assoc f (e.comp d) c)).trans (whiskerLeft f (assoc e d c))).fwd := rfl

/-- **The triangle**: the two ways to insert an identity between two lenses agree. -/
theorem triangle (d : BayesianLens Y Z) (c : BayesianLens X Y) :
    ((whiskerRight (compId d) c).trans (assoc d (id Y) c)).fwd = (whiskerLeft d (idComp c)).fwd := rfl

end Regrouping

end BayesianLens

/-! ### Games -/

namespace Game

namespace Regrouping

/-- A regrouping of the first game regroups the composite. -/
noncomputable def whiskerLeft {c c' : Game X Y} (d : Game Y Z) (r : Regrouping c c') : Regrouping (d.comp c) (d.comp c') where
  toRegrouping := BayesianLens.Regrouping.whiskerLeft d.toBayesianLens r.toRegrouping
  onEnergy := r.onEnergy.prodCongr (.refl ℝ d.E)
  energy_eq x a z := Prod.ext (r.energy_eq x a.1 a.2.1) rfl
  entropy_eq π z := by
    change (∫ yb, c'.entropy π yb.1 ∂d.inv (c'.push π) z, d.entropy (c'.push π) z) =
      (r.onEnergy (∫ yb, c.entropy π yb.1 ∂d.inv (c.push π) z), d.entropy (c.push π) z)
    rw [r.toRegrouping.push_eq, ← ContinuousLinearEquiv.integral_comp_comm]
    simp only [r.entropy_eq]
  scal_eq v := by
    change c'.scal (r.onEnergy v.1) + d.scal v.2 = c.scal v.1 + d.scal v.2
    rw [r.scal_eq]

/-- A regrouping of the second game regroups the composite. The averaged entropy of the first game is an integral over the new latent space, so it has
to be measurable there. -/
noncomputable def whiskerRight {d d' : Game Y Z} (s : Regrouping d d') (c : Game X Y)
    (hc : ∀ π z, AEStronglyMeasurable (fun yb : Y × d'.Latent => c.entropy π yb.1) (d'.inv (c.push π) z)) :
    Regrouping (d.comp c) (d'.comp c) where
  toRegrouping := BayesianLens.Regrouping.whiskerRight s.toRegrouping c.toBayesianLens
  onEnergy := (ContinuousLinearEquiv.refl ℝ c.E).prodCongr s.onEnergy
  energy_eq x a z := Prod.ext rfl (s.energy_eq a.2.1 a.2.2 z)
  entropy_eq π z := by
    have hm := s.measurable_fwd
    refine Prod.ext ?_ (s.entropy_eq _ z)
    change ∫ yb, c.entropy π yb.1 ∂d'.inv (c.push π) z = ∫ yb, c.entropy π yb.1 ∂d.inv (c.push π) z
    have h := hc π z
    rw [s.inv_eq] at h ⊢
    rw [integral_map (by fun_prop) h]
  scal_eq v := by
    change c.scal v.1 + d'.scal (s.onEnergy v.2) = c.scal v.1 + d.scal v.2
    rw [s.scal_eq]

end Regrouping

/-- **Interchange for games.** The averaged entropies of the first games have to be integrable. -/
noncomputable def interchange (c : Game X Y) (d : Game Y Z) (c' : Game X' Y') (d' : Game Y' Z')
    (hc : ∀ π z, Integrable (fun yb : Y × d.Latent => c.entropy π yb.1) (d.inv (c.push π) z))
    (hc' : ∀ π z, Integrable (fun yb : Y' × d'.Latent => c'.entropy π yb.1) (d'.inv (c'.push π) z)) :
    Regrouping ((d.tensor d').comp (c.tensor c')) ((d.comp c).tensor (d'.comp c')) where
  toRegrouping := BayesianLens.interchange c.toBayesianLens d.toBayesianLens c'.toBayesianLens d'.toBayesianLens
  onEnergy := ContinuousLinearEquiv.prodProdProdComm ℝ c.E c'.E d.E d'.E
  energy_eq _ _ _ := rfl
  entropy_eq ω z := by
    set μ := d.inv (c.push (BayesianLens.margFst ω)) z.1 with hμ
    set ν := d'.inv (c'.push (BayesianLens.margSnd ω)) z.2 with hν
    have hinv : (d.tensor d').inv ((c.tensor c').push ω) z = (μ.prod ν).map fun p => ((p.1.1, p.2.1), p.1.2, p.2.2) := by
      change ((d.inv (BayesianLens.margFst ((c.toBayesianLens.tensor c'.toBayesianLens).push ω)) ∥ₖ
        d'.inv (BayesianLens.margSnd ((c.toBayesianLens.tensor c'.toBayesianLens).push ω))).map fun p => ((p.1.1, p.2.1), p.1.2, p.2.2)) z = _
      rw [BayesianLens.margFst_push, BayesianLens.margSnd_push, Kernel.map_apply _ (by fun_prop), Kernel.parallelComp_apply]
    let e : (Y × d.Latent) × Y' × d'.Latent ≃ᵐ (Y × Y') × d.Latent × d'.Latent :=
      { toFun := fun p => ((p.1.1, p.2.1), p.1.2, p.2.2)
        invFun := fun p => ((p.1.1, p.2.1), p.1.2, p.2.2)
        left_inv := fun _ => rfl
        right_inv := fun _ => rfl
        measurable_toFun := by simp only [Equiv.coe_fn_mk]; fun_prop
        measurable_invFun := by simp only [Equiv.coe_fn_symm_mk]; fun_prop }
    have key : ∫ yb, (c.tensor c').entropy ω yb.1 ∂(d.tensor d').inv ((c.tensor c').push ω) z =
        (∫ yb, c.entropy (BayesianLens.margFst ω) yb.1 ∂μ, ∫ yb, c'.entropy (BayesianLens.margSnd ω) yb.1 ∂ν) := by
      rw [hinv]
      refine (integral_map_equiv e _).trans ?_
      refine (integral_pair ((hc _ _).comp_fst ν) ((hc' _ _).comp_snd μ)).trans ?_
      refine Prod.ext ((integral_fun_fst fun p : Y × d.Latent => c.entropy (BayesianLens.margFst ω) p.1).trans ?_)
        ((integral_fun_snd fun p : Y' × d'.Latent => c'.entropy (BayesianLens.margSnd ω) p.1).trans ?_) <;> simp [hμ, hν]
    have h2 : (d.tensor d').entropy ((c.tensor c').push ω) z =
        (d.entropy (c.push (BayesianLens.margFst ω)) z.1, d'.entropy (c'.push (BayesianLens.margSnd ω)) z.2) := by
      change (d.entropy (BayesianLens.margFst ((c.toBayesianLens.tensor c'.toBayesianLens).push ω)) z.1,
        d'.entropy (BayesianLens.margSnd ((c.toBayesianLens.tensor c'.toBayesianLens).push ω)) z.2) = _
      rw [BayesianLens.margFst_push, BayesianLens.margSnd_push]
    have h3 : ((d.tensor d').comp (c.tensor c')).entropy ω z =
        ((∫ yb, c.entropy (BayesianLens.margFst ω) yb.1 ∂μ, ∫ yb, c'.entropy (BayesianLens.margSnd ω) yb.1 ∂ν),
          (d.entropy (c.push (BayesianLens.margFst ω)) z.1, d'.entropy (c'.push (BayesianLens.margSnd ω)) z.2)) :=
      (congrArg (fun v => (v, (d.tensor d').entropy ((c.tensor c').push ω) z)) key).trans (congrArg (fun v => (_, v)) h2)
    exact (congrArg (ContinuousLinearEquiv.prodProdProdComm ℝ c.E c'.E d.E d'.E) h3).symm
  scal_eq v := by
    change (c.scal v.1.1 + d.scal v.2.1) + (c'.scal v.1.2 + d'.scal v.2.2) = (c.scal v.1.1 + c'.scal v.1.2) + (d.scal v.2.1 + d'.scal v.2.2)
    ring

end Game

end Lenticulum
