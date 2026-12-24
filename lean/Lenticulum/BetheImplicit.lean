import Lenticulum.BetheExistence
import Mathlib.Analysis.Calculus.ImplicitFunction.ProdDomain

/-!
# How a fixed point of belief propagation moves with the potentials

Vault note: `Bethe Free Energy`, "The gradient". The setting is that of `BetheStationary.lean`, with potentials
`> 0` that depend on one real parameter.

* `exists_stationary_family`: a positive stationary point that is `BetheNondegenerate` continues to a family of
  positive stationary points for nearby parameters, differentiable at the parameter it starts from.
* `exists_hasDerivAt_betheFreeEnergy`: along that family the derivative of the Bethe free energy is that of the
  energies at fixed beliefs. This is the envelope theorem without a hypothesis on the beliefs' derivative.

`BetheNondegenerate` asks that the second derivative of the Bethe free energy, as a bilinear form on the tangent
directions, has no kernel. Where it fails a fixed point can branch or vanish.
-/

namespace Lenticulum

open Finset Filter Topology

variable {F V : Type*} [Fintype F] [Fintype V] [DecidableEq F] [DecidableEq V]
  {X : V → Type*} [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)]
  {s : F → Finset V} {bF : ∀ f, (∀ v : s f, X v) → ℝ} {bV : ∀ v, X v → ℝ}

/-- The second derivative of the Bethe free energy in the beliefs, in the directions `d` and `e`. -/
noncomputable def betheHessian (s : F → Finset V) (bF : ∀ f, (∀ v : s f, X v) → ℝ) (bV : ∀ v, X v → ℝ)
    (dF eF : ∀ f, (∀ v : s f, X v) → ℝ) (dV eV : ∀ v, X v → ℝ) : ℝ :=
  ∑ f, ∑ a, eF f a * (dF f a / bF f a) +
    ∑ v, ∑ t, eV v t * ((1 - (factorDegree s v : ℝ)) * (dV v t / bV v t))

/-- No tangent direction but 0 is orthogonal to all tangent directions for the second derivative. (With
potentials `> 0` the tangent directions do not depend on them.) -/
def BetheNondegenerate (s : F → Finset V) (ψ bF : ∀ f, (∀ v : s f, X v) → ℝ) (bV : ∀ v, X v → ℝ) : Prop :=
  ∀ dF dV, IsTangent s ψ dF dV → (∀ eF eV, IsTangent s ψ eF eV → betheHessian s bF bV dF eF dV eV = 0) →
    dF = 0 ∧ dV = 0

/-- The tangent directions as a linear subspace. -/
noncomputable def tangentSpace (s : F → Finset V) (ψ : ∀ f, (∀ v : s f, X v) → ℝ) :
    Submodule ℝ ((∀ f, (∀ v : s f, X v) → ℝ) × (∀ v, X v → ℝ)) :=
  ⨅ i, LinearMap.ker (constraint s ψ i)

omit [Fintype F] [Fintype V] [DecidableEq F] in
theorem mem_tangentSpace {ψ : ∀ f, (∀ v : s f, X v) → ℝ}
    {d : (∀ f, (∀ v : s f, X v) → ℝ) × (∀ v, X v → ℝ)} :
    d ∈ tangentSpace s ψ ↔ IsTangent s ψ d.1 d.2 := by
  rw [tangentSpace, Submodule.mem_iInf]
  constructor
  · intro hd
    refine ⟨fun f a h0 => ?_, fun f => hd (.inl f), fun v => hd (.inr (.inl v)),
      fun f v t => sub_eq_zero.mp (hd (.inr (.inr (.inl ⟨f, v, t⟩))))⟩
    have h1 : (if ψ f a = 0 then d.1 f a else 0) = 0 := hd (.inr (.inr (.inr ⟨f, a⟩)))
    rwa [ite_eq_left h0] at h1
  · rintro hd (f | v | ⟨f, v, t⟩ | ⟨f, a⟩)
    · exact hd.sum_factor f
    · exact hd.sum_var v
    · exact sub_eq_zero.mpr (hd.marginal f v t)
    · change (if ψ f a = 0 then d.1 f a else 0) = 0
      split_ifs with h0
      · exact hd.support f a h0
      · rfl

/-- The implicit function theorem for an equation `∑ i, G i (r, d) * p i e = 0` for all `e`, with unknown `d`
in the same space as `e`. -/
theorem exists_implicit_of_forms {T ι : Type*} [NormedAddCommGroup T] [NormedSpace ℝ T] [FiniteDimensional ℝ T]
    [Fintype ι] {p : ι → T →L[ℝ] ℝ} {G : ι → ℝ × T → ℝ} {G' : ι → ℝ × T →L[ℝ] ℝ} {r₀ : ℝ}
    (hG : ∀ i, HasStrictFDerivAt (G i) (G' i) (r₀, 0)) (h0 : ∀ e, ∑ i, G i (r₀, 0) * p i e = 0)
    (hnd : ∀ d, (∀ e, ∑ i, G' i (0, d) * p i e = 0) → d = 0) :
    ∃ D : ℝ → T, D r₀ = 0 ∧ (∃ D', HasDerivAt D D' r₀) ∧ ∀ᶠ r in 𝓝 r₀, ∀ e, ∑ i, G i (r, D r) * p i e = 0 := by
  have : CompleteSpace T := FiniteDimensional.completeSpace ℝ T
  have hΦ : HasStrictFDerivAt (fun x => ∑ i, G i x • p i) (∑ i, (G' i).smulRight (p i)) (r₀, (0 : T)) :=
    HasStrictFDerivAt.fun_sum fun i _ => (hG i).smul_const (p i)
  have hH : ∀ d e : T, ((∑ i, (G' i).smulRight (p i)) ∘L .inr ℝ ℝ T) d e = ∑ i, G' i (0, d) * p i e := by
    intro d e
    simp
  have hinv : ((∑ i, (G' i).smulRight (p i)) ∘L .inr ℝ ℝ T).IsInvertible := by
    have hinj : Function.Injective ((∑ i, (G' i).smulRight (p i)) ∘L .inr ℝ ℝ T).toLinearMap := by
      rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
      intro d hd
      exact hnd d fun e => by rw [← hH]; exact DFunLike.congr_fun hd e
    have hrank : Module.finrank ℝ T = Module.finrank ℝ (T →L[ℝ] ℝ) := by
      rw [← (LinearMap.toContinuousLinearMap : (T →ₗ[ℝ] ℝ) ≃ₗ[ℝ] (T →L[ℝ] ℝ)).finrank_eq]
      exact (Subspace.dual_finrank_eq (K := ℝ) (V := T)).symm
    exact ⟨(LinearMap.linearEquivOfInjective _ hinj hrank).toContinuousLinearEquiv, by ext; rfl⟩
  refine ⟨hΦ.implicitFunctionOfProdDomain hinv,
    (hΦ.eventually_apply_eq_iff_implicitFunctionOfProdDomain hinv).self_of_nhds.mp rfl,
    ⟨_, (hΦ.hasStrictFDerivAt_implicitFunctionOfProdDomain hinv).hasFDerivAt.hasDerivAt⟩, ?_⟩
  filter_upwards [hΦ.eventually_apply_implicitFunctionOfProdDomain hinv] with r hr e
  have := DFunLike.congr_fun hr e
  simpa [h0] using this

omit [DecidableEq F] in
/-- **A nondegenerate stationary point continues to a family of stationary points, differentiable at `r₀`.** -/
theorem exists_stationary_family {ψ : ℝ → ∀ f, (∀ v : s f, X v) → ℝ} {dψ : ∀ f, (∀ v : s f, X v) → ℝ} {r₀ : ℝ}
    (hψ : ∀ f a, HasStrictDerivAt (fun r => ψ r f a) (dψ f a) r₀) (hψ0 : ∀ f a, 0 < ψ r₀ f a)
    (hF : ∀ f a, 0 < bF f a) (hV : ∀ v t, 0 < bV v t) (hb : LocallyConsistent s bF bV)
    (hst : IsStationary s (ψ r₀) bF bV) (hnd : BetheNondegenerate s (ψ r₀) bF bV) :
    ∃ (cF : ℝ → ∀ f, (∀ v : s f, X v) → ℝ) (cV : ℝ → ∀ v, X v → ℝ),
      cF r₀ = bF ∧ cV r₀ = bV ∧
      (∃ dF : ∀ f, (∀ v : s f, X v) → ℝ, ∀ f a, HasDerivAt (fun r => cF r f a) (dF f a) r₀) ∧
      (∃ dV : ∀ v, X v → ℝ, ∀ v t, HasDerivAt (fun r => cV r v t) (dV v t) r₀) ∧
      ∀ᶠ r in 𝓝 r₀, (∀ f a, 0 < ψ r f a) ∧ (∀ f a, 0 < cF r f a) ∧ (∀ v t, 0 < cV r v t) ∧
        LocallyConsistent s (cF r) (cV r) ∧ IsStationary s (ψ r) (cF r) (cV r) := by
  set T := tangentSpace s (ψ r₀) with hT
  -- coordinates of a tangent direction
  let pF : ∀ f, (∀ v : s f, X v) → T →L[ℝ] ℝ := fun f a => LinearMap.toContinuousLinearMap
    { toFun := fun d : T => d.1.1 f a, map_add' := fun _ _ => rfl, map_smul' := fun _ _ => rfl }
  let pV : ∀ v, X v → T →L[ℝ] ℝ := fun v t => LinearMap.toContinuousLinearMap
    { toFun := fun d : T => d.1.2 v t, map_add' := fun _ _ => rfl, map_smul' := fun _ _ => rfl }
  have hpF : ∀ f a (d : T), pF f a d = d.1.1 f a := fun _ _ _ => rfl
  have hpV : ∀ v t (d : T), pV v t d = d.1.2 v t := fun _ _ _ => rfl
  -- the entries of the gradient of the free energy
  let p : (Σ f, ∀ v : s f, X v) ⊕ (Σ v, X v) → T →L[ℝ] ℝ := Sum.elim (fun i => pF i.1 i.2) fun i => pV i.1 i.2
  let G : (Σ f, ∀ v : s f, X v) ⊕ (Σ v, X v) → ℝ × T → ℝ := Sum.elim
    (fun i x => Real.log (bF i.1 i.2 + pF i.1 i.2 x.2) - Real.log (ψ x.1 i.1 i.2) + 1)
    fun i x => (1 - (factorDegree s i.1 : ℝ)) * (Real.log (bV i.1 i.2 + pV i.1 i.2 x.2) + 1)
  let G' : (Σ f, ∀ v : s f, X v) ⊕ (Σ v, X v) → ℝ × T →L[ℝ] ℝ := Sum.elim
    (fun i => (bF i.1 i.2)⁻¹ • (pF i.1 i.2).comp (.snd ℝ ℝ T) - (ψ r₀ i.1 i.2)⁻¹ • dψ i.1 i.2 • .fst ℝ ℝ T)
    fun i => (1 - (factorDegree s i.1 : ℝ)) • (bV i.1 i.2)⁻¹ • (pV i.1 i.2).comp (.snd ℝ ℝ T)
  have hG : ∀ i, HasStrictFDerivAt (G i) (G' i) (r₀, 0) := by
    rintro (⟨f, a⟩ | ⟨v, t⟩)
    · have h1 : HasStrictFDerivAt (fun x : ℝ × T => bF f a + pF f a x.2) ((pF f a).comp (.snd ℝ ℝ T)) (r₀, 0) :=
        ((pF f a).comp (.snd ℝ ℝ T)).hasStrictFDerivAt.const_add (bF f a)
      have h2 : HasStrictFDerivAt (fun x : ℝ × T => ψ x.1 f a) (dψ f a • .fst ℝ ℝ T) (r₀, 0) :=
        HasStrictDerivAt.comp_hasStrictFDerivAt (r₀, (0 : T)) (h₂ := fun r => ψ r f a) (hψ f a)
          (ContinuousLinearMap.fst ℝ ℝ T).hasStrictFDerivAt
      have h3 := (h1.log (by simpa using (hF f a).ne')).sub (h2.log (hψ0 f a).ne')
      refine (h3.add_const 1).congr_fderiv ?_
      simp [G']
    · have h1 : HasStrictFDerivAt (fun x : ℝ × T => bV v t + pV v t x.2) ((pV v t).comp (.snd ℝ ℝ T)) (r₀, 0) :=
        ((pV v t).comp (.snd ℝ ℝ T)).hasStrictFDerivAt.const_add (bV v t)
      refine (((h1.log (by simpa using (hV v t).ne')).add_const 1).const_mul _).congr_fderiv ?_
      simp [G']
  have hslope : ∀ r (d e : T), ∑ i, G i (r, d) * p i e =
      betheSlope s (ψ r) (bF + d.1.1) (bV + d.1.2) e.1.1 e.1.2 := by
    intro r d e
    rw [betheSlope, Fintype.sum_sum_type, Fintype.sum_sigma, Fintype.sum_sigma]
    congr 1
    · exact sum_congr rfl fun f _ => sum_congr rfl fun a _ => mul_comm _ _
    · exact sum_congr rfl fun v _ => sum_congr rfl fun t _ => mul_comm _ _
  have hhess : ∀ d e : T, ∑ i, G' i (0, d) * p i e = betheHessian s bF bV d.1.1 e.1.1 d.1.2 e.1.2 := by
    intro d e
    rw [betheHessian, Fintype.sum_sum_type, Fintype.sum_sigma, Fintype.sum_sigma]
    congr 1
    · refine sum_congr rfl fun f _ => sum_congr rfl fun a _ => ?_
      simp [G', p, hpF, div_eq_inv_mul, mul_comm]
    · refine sum_congr rfl fun v _ => sum_congr rfl fun t _ => ?_
      simp [G', p, hpV, div_eq_inv_mul, mul_comm]
  obtain ⟨D, hD0, ⟨D', hDd⟩, hDr⟩ := exists_implicit_of_forms (p := p) hG
    (fun e => by
      rw [hslope]
      simpa using (isStationary_iff_slope ((sameSupport_iff_of_pos hψ0).mpr hF) hV).mp hst e.1.1 e.1.2
        (mem_tangentSpace.mp e.2))
    fun d hd => by
      have h1 := hnd d.1.1 d.1.2 (mem_tangentSpace.mp d.2) fun eF eV he => by
        have := hhess d ⟨(eF, eV), mem_tangentSpace.mpr he⟩
        rw [← this]
        exact hd _
      exact Subtype.ext (Prod.ext h1.1 h1.2)
  have hcF : ∀ f a, HasDerivAt (fun r => bF f a + pF f a (D r)) _ r₀ := fun f a =>
    ((pF f a).hasFDerivAt.comp_hasDerivAt r₀ hDd).const_add _
  have hcV : ∀ v t, HasDerivAt (fun r => bV v t + pV v t (D r)) _ r₀ := fun v t =>
    ((pV v t).hasFDerivAt.comp_hasDerivAt r₀ hDd).const_add _
  refine ⟨fun r => bF + (D r).1.1, fun r => bV + (D r).1.2, by simp [hD0], by simp [hD0],
    ⟨_, hcF⟩, ⟨_, hcV⟩, ?_⟩
  have e1 : ∀ᶠ r in 𝓝 r₀, ∀ f a, 0 < ψ r f a := eventually_all.mpr fun f => eventually_all.mpr fun a =>
    (hψ f a).hasDerivAt.continuousAt.eventually (lt_mem_nhds (hψ0 f a))
  have e2 : ∀ᶠ r in 𝓝 r₀, ∀ f a, 0 < bF f a + pF f a (D r) :=
    eventually_all.mpr fun f => eventually_all.mpr fun a =>
      (hcF f a).continuousAt.eventually (lt_mem_nhds (by simpa [hD0] using hF f a))
  have e3 : ∀ᶠ r in 𝓝 r₀, ∀ v t, 0 < bV v t + pV v t (D r) :=
    eventually_all.mpr fun v => eventually_all.mpr fun t =>
      (hcV v t).continuousAt.eventually (lt_mem_nhds (by simpa [hD0] using hV v t))
  filter_upwards [e1, e2, e3, hDr] with r h1 h2 h3 h4
  refine ⟨h1, h2, h3, by simpa using hb.add_smul (mem_tangentSpace.mp (D r).2) 1, ?_⟩
  refine (isStationary_iff_slope ((sameSupport_iff_of_pos h1).mpr h2) h3).mpr fun eF eV he => ?_
  have he' : IsTangent s (ψ r₀) eF eV :=
    ⟨fun f a h0 => absurd h0 (hψ0 f a).ne', he.sum_factor, he.sum_var, he.marginal⟩
  have h5 := h4 ⟨(eF, eV), mem_tangentSpace.mpr he'⟩
  rwa [hslope] at h5

omit [DecidableEq F] in
/-- **The envelope gradient at a nondegenerate fixed point.** The Bethe free energy of the stationary points
near `(bF, bV)` is differentiable, with the derivative of the energies at the fixed beliefs `bF`. -/
theorem exists_hasDerivAt_betheFreeEnergy {ψ : ℝ → ∀ f, (∀ v : s f, X v) → ℝ}
    {dψ : ∀ f, (∀ v : s f, X v) → ℝ} {r₀ : ℝ}
    (hψ : ∀ f a, HasStrictDerivAt (fun r => ψ r f a) (dψ f a) r₀) (hψ0 : ∀ f a, 0 < ψ r₀ f a)
    (hF : ∀ f a, 0 < bF f a) (hV : ∀ v t, 0 < bV v t) (hb : LocallyConsistent s bF bV)
    (hst : IsStationary s (ψ r₀) bF bV) (hnd : BetheNondegenerate s (ψ r₀) bF bV) :
    ∃ (cF : ℝ → ∀ f, (∀ v : s f, X v) → ℝ) (cV : ℝ → ∀ v, X v → ℝ), cF r₀ = bF ∧ cV r₀ = bV ∧
      (∀ᶠ r in 𝓝 r₀, (∀ f a, 0 < cF r f a) ∧ (∀ v t, 0 < cV r v t) ∧
        LocallyConsistent s (cF r) (cV r) ∧ IsStationary s (ψ r) (cF r) (cV r)) ∧
      HasDerivAt (fun r => betheFreeEnergy s (ψ r) (cF r) (cV r))
        (∑ f, ∑ a, bF f a * -(dψ f a / ψ r₀ f a)) r₀ := by
  obtain ⟨cF, cV, h1, h2, ⟨dF, hdF⟩, ⟨dV, hdV⟩, h⟩ := exists_stationary_family hψ hψ0 hF hV hb hst hnd
  refine ⟨cF, cV, h1, h2, h.mono fun r h => h.2, ?_⟩
  subst h1 h2
  exact hasDerivAt_betheFreeEnergy_of_isStationary (fun f a => (hψ f a).hasDerivAt) hdF hdV
    (fun f a => .inl ⟨hψ0 f a, hF f a⟩) hV (h.mono fun r h => h.2.2.2.1) hst

end Lenticulum
