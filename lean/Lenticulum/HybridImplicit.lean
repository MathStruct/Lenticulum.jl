import Lenticulum.BetheImplicit
import Lenticulum.HybridStationary
import Mathlib.Analysis.Calculus.ImplicitContDiff

/-!
# How converged beliefs move with the parameters, with mean-field nodes

Vault note: `L-SPEC-005 The Hybrid Free Energy`, §1 and §3. Finite discrete variables, any graph, potentials `> 0` that depend on a parameter `r` of any
Banach space. Without mean-field nodes (`N` empty) this is belief propagation.

* `exists_hybrid_family`: a positive stationary point that is `HybridNondegenerate` continues to a family of stationary points for nearby parameters. The
  family is as smooth as the potentials, and there are no other stationary points near it.
* `contDiffAt_of_continuousAt`: so beliefs that are stationary for every parameter near `r₀` and continuous at `r₀` are as smooth as the potentials.
* `hasFDerivAt_hybridFreeEnergy`: their free energy has the derivative of the potentials at fixed beliefs, at every parameter near `r₀`.

`HybridNondegenerate` asks that the second derivative of the free energy, as a bilinear form on the tangent directions, has no kernel
(`hasDerivAt_hybridSlope`: `hybridHessian` is that derivative). Where it fails a stationary point can branch or vanish.
-/

namespace Lenticulum

open Finset Filter Topology

/-- A linear map from a finite-dimensional space to its dual is invertible if it has no kernel. -/
theorem isInvertible_of_forms {T : Type*} [NormedAddCommGroup T] [NormedSpace ℝ T] [FiniteDimensional ℝ T] {A : T →L[ℝ] T →L[ℝ] ℝ}
    (h : ∀ d, A d = 0 → d = 0) : A.IsInvertible := by
  have hinj : Function.Injective A.toLinearMap := by
    rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
    exact h
  have hrank : Module.finrank ℝ T = Module.finrank ℝ (T →L[ℝ] ℝ) := by
    rw [← (LinearMap.toContinuousLinearMap : (T →ₗ[ℝ] ℝ) ≃ₗ[ℝ] (T →L[ℝ] ℝ)).finrank_eq]
    exact (Subspace.dual_finrank_eq (K := ℝ) (V := T)).symm
  exact ⟨(LinearMap.linearEquivOfInjective _ hinj hrank).toContinuousLinearEquiv, by ext; rfl⟩

/-- The implicit function theorem for an equation `∑ i, G i (r, d) * p i e = 0` for all `e`, with the unknown `d` in the same space as `e`. `H` is the
derivative in `d`. -/
theorem exists_contDiffAt_of_forms {P T ι : Type*} [NormedAddCommGroup P] [NormedSpace ℝ P] [CompleteSpace P] [NormedAddCommGroup T] [NormedSpace ℝ T]
    [FiniteDimensional ℝ T] [Fintype ι] {k : WithTop ℕ∞} (hk : k ≠ 0) {p : ι → T →L[ℝ] ℝ} {G : ι → P × T → ℝ} {r₀ : P} {H : T → T → ℝ}
    (hG : ∀ i, ContDiffAt ℝ k (G i) (r₀, 0)) (h0 : ∀ e, ∑ i, G i (r₀, 0) * p i e = 0)
    (hH : ∀ d e, HasDerivAt (fun q : ℝ => ∑ i, G i (r₀, q • d) * p i e) (H d e) 0) (hnd : ∀ d, (∀ e, H d e = 0) → d = 0) :
    ∃ D : P → T, D r₀ = 0 ∧ ContDiffAt ℝ k D r₀ ∧ ∀ᶠ x in 𝓝 (r₀, (0 : T)), (∀ e, ∑ i, G i x * p i e = 0) ↔ D x.1 = x.2 := by
  have : CompleteSpace T := FiniteDimensional.completeSpace ℝ T
  let Φ : P × T → T →L[ℝ] ℝ := fun x => ∑ i, G i x • p i
  have hΦe : ∀ x e, Φ x e = ∑ i, G i x * p i e := fun x e => by simp [Φ]
  have hΦ : ContDiffAt ℝ k Φ (r₀, (0 : T)) := ContDiffAt.sum fun i _ => (hG i).smul contDiffAt_const
  have hA : ∀ d e : T, (fderiv ℝ Φ (r₀, 0) ∘L .inr ℝ P T) d e = H d e := by
    intro d e
    have hl : HasDerivAt (fun q : ℝ => (r₀, q • d)) ((0 : P), d) 0 :=
      (hasDerivAt_const 0 r₀).prodMk (by simpa using (hasDerivAt_id (0 : ℝ)).smul_const d)
    have h1 : HasFDerivAt Φ (fderiv ℝ Φ (r₀, 0)) ((fun q : ℝ => (r₀, q • d)) 0) := by
      simpa using (hΦ.differentiableAt hk).hasFDerivAt
    have h2 := (ContinuousLinearMap.apply ℝ ℝ e).hasFDerivAt.comp_hasDerivAt 0 (h1.comp_hasDerivAt 0 hl)
    refine h2.unique ((hH d e).congr_of_eventuallyEq (.of_forall fun q => ?_))
    exact hΦe _ _
  have hinv : (fderiv ℝ Φ (r₀, 0) ∘L .inr ℝ P T).IsInvertible :=
    isInvertible_of_forms fun d hd => hnd d fun e => by rw [← hA, hd]; rfl
  have h00 : Φ (r₀, 0) = 0 := by ext e; rw [hΦe, h0]; rfl
  refine ⟨hΦ.implicitFunction hk hinv, hΦ.implicitFunction_apply_self hk hinv, hΦ.contDiffAt_implicitFunction hk hinv, ?_⟩
  filter_upwards [hΦ.eventually_apply_eq_iff_implicitFunction hk hinv] with x hx
  rw [← hx, h00, ContinuousLinearMap.ext_iff]
  exact forall_congr' fun e => by rw [hΦe]; rfl

variable {F V N : Type*} [Fintype F] [Fintype V] [Fintype N] [DecidableEq F] [DecidableEq V]
  {X : V → Type*} [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)]
  {s : F → Finset V} {t : N → Finset V}

/-! ### The first and the second derivative of the free energy in the beliefs -/

/-- The derivative of the hybrid free energy in the beliefs, in the direction `(dF, dV)`. -/
noncomputable def hybridSlope (s : F → Finset V) (ψ : ∀ f, (∀ v : s f, X v) → ℝ) (t : N → Finset V) (g : ∀ n, (∀ v : t n, X v) → ℝ)
    (bF : ∀ f, (∀ v : s f, X v) → ℝ) (bV : ∀ v, X v → ℝ) (dF : ∀ f, (∀ v : s f, X v) → ℝ) (dV : ∀ v, X v → ℝ) : ℝ :=
  betheSlope s ψ bF bV dF dV - ∑ v, ∑ u, dV v u * ∑ n, scopeField bV (g n) v u

/-- How `scopeField bV g v u` moves when the beliefs `bV` move in the direction `dV`: one of the other variables of the node is averaged with `dV`. -/
def scopeFieldDeriv (bV dV : ∀ v, X v → ℝ) {A : Finset V} (g : (∀ v : A, X v) → ℝ) (v : V) (u : X v) : ℝ :=
  if h : v ∈ A then ∑ a : ∀ w : A, X w, if a ⟨v, h⟩ = u then
    (∑ w ∈ univ.erase (⟨v, h⟩ : A), (∏ w' ∈ (univ.erase (⟨v, h⟩ : A)).erase w, bV w' (a w')) * dV w (a w)) * g a else 0 else 0

/-- The second derivative of the hybrid free energy in the beliefs, in the directions `d` and `e`. -/
noncomputable def hybridHessian (s : F → Finset V) (t : N → Finset V) (g : ∀ n, (∀ v : t n, X v) → ℝ)
    (bF : ∀ f, (∀ v : s f, X v) → ℝ) (bV : ∀ v, X v → ℝ) (dF eF : ∀ f, (∀ v : s f, X v) → ℝ) (dV eV : ∀ v, X v → ℝ) : ℝ :=
  betheHessian s bF bV dF eF dV eV - ∑ v, ∑ u, eV v u * ∑ n, scopeFieldDeriv bV dV (g n) v u

/-- No tangent direction but 0 is orthogonal to all tangent directions for the second derivative. -/
def HybridNondegenerate (s : F → Finset V) (ψ : ∀ f, (∀ v : s f, X v) → ℝ) (t : N → Finset V) (g : ∀ n, (∀ v : t n, X v) → ℝ)
    (bF : ∀ f, (∀ v : s f, X v) → ℝ) (bV : ∀ v, X v → ℝ) : Prop :=
  ∀ dF dV, IsTangent s ψ dF dV → (∀ eF eV, IsTangent s ψ eF eV → hybridHessian s t g bF bV dF eF dV eV = 0) → dF = 0 ∧ dV = 0

variable {ψ bF : ∀ f, (∀ v : s f, X v) → ℝ} {bV : ∀ v, X v → ℝ} {g : ∀ n, (∀ v : t n, X v) → ℝ}

omit [DecidableEq F] in
theorem isHybridStationary_iff_slope (hψ : ∀ f a, 0 < ψ f a) (hF : ∀ f a, 0 < bF f a) (hV : ∀ v u, 0 < bV v u) :
    IsHybridStationary s ψ t g bF bV ↔ ∀ dF dV, IsTangent s ψ dF dV → hybridSlope s ψ t g bF bV dF dV = 0 := by
  have h : ∀ dF dV, IsTangent s ψ dF dV →
      HasDerivAt (fun r : ℝ => hybridFreeEnergy s ψ t g (bF + r • dF) (bV + r • dV)) (hybridSlope s ψ t g bF bV dF dV) 0 := fun dF dV hd => by
    refine (hasDerivAt_hybrid hψ hF hV hd).congr_deriv ?_
    simp only [hybridSlope, nodeMessage, ← Real.exp_sum, Real.log_exp]
  exact forall₂_congr fun _ _ => imp_congr_right fun hd => ⟨fun h0 => (h _ _ hd).unique h0, fun h0 => h0 ▸ h _ _ hd⟩

omit [Fintype V] in
theorem hasDerivAt_scopeField (dV : ∀ v, X v → ℝ) {A : Finset V} (g : (∀ v : A, X v) → ℝ) (v : V) (u : X v) :
    HasDerivAt (fun q : ℝ => scopeField (bV + q • dV) g v u) (scopeFieldDeriv bV dV g v u) 0 := by
  by_cases h : v ∈ A
  · simp only [scopeField, scopeFieldDeriv, h, dite_true]
    refine HasDerivAt.fun_sum fun a _ => ?_
    by_cases ha : a ⟨v, h⟩ = u
    · simp only [ha, ite_true]
      have h2 : ∀ w ∈ univ.erase (⟨v, h⟩ : A), HasDerivAt (fun q : ℝ => (bV + q • dV) w (a w)) (dV w (a w)) 0 := fun w _ => by
        simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (dV w (a w))).const_add (bV w (a w))
      refine ((HasDerivAt.fun_finsetProd h2).mul_const (g a)).congr_deriv ?_
      simp only [zero_smul, add_zero, smul_eq_mul]
    · simp only [ha, ite_false]
      exact hasDerivAt_const _ _
  · simp only [scopeField, scopeFieldDeriv, h, dite_false]
    exact hasDerivAt_const _ _

omit [DecidableEq F] in
/-- `hybridHessian` is the derivative of `hybridSlope`. -/
theorem hasDerivAt_hybridSlope (hF : ∀ f a, 0 < bF f a) (hV : ∀ v u, 0 < bV v u) (dF eF : ∀ f, (∀ v : s f, X v) → ℝ) (dV eV : ∀ v, X v → ℝ) :
    HasDerivAt (fun q : ℝ => hybridSlope s ψ t g (bF + q • dF) (bV + q • dV) eF eV) (hybridHessian s t g bF bV dF eF dV eV) 0 := by
  have hline : ∀ b d : ℝ, HasDerivAt (fun q : ℝ => b + q * d) d 0 := fun b d => by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const d).const_add b
  refine HasDerivAt.sub (HasDerivAt.add ?_ ?_) ?_
  · refine HasDerivAt.fun_sum fun f _ => HasDerivAt.fun_sum fun a _ => ?_
    have h := (((hline (bF f a) (dF f a)).log (by simpa using (hF f a).ne')).sub_const (Real.log (ψ f a))).add_const 1
    simpa using h.const_mul (eF f a)
  · refine HasDerivAt.fun_sum fun v _ => HasDerivAt.fun_sum fun u _ => ?_
    have h := ((hline (bV v u) (dV v u)).log (by simpa using (hV v u).ne')).add_const 1
    simpa using (h.const_mul (1 - (factorDegree s v : ℝ))).const_mul (eV v u)
  · exact HasDerivAt.fun_sum fun v _ => HasDerivAt.fun_sum fun u _ => (HasDerivAt.fun_sum fun n _ => hasDerivAt_scopeField dV (g n) v u).const_mul _

omit [DecidableEq F] in
/-- Without mean-field nodes the condition is the one for belief propagation. -/
theorem hybridNondegenerate_iff_of_isEmpty [IsEmpty N] : HybridNondegenerate s ψ t g bF bV ↔ BetheNondegenerate s ψ bF bV := by
  simp [HybridNondegenerate, BetheNondegenerate, hybridHessian]

omit [DecidableEq F] in
/-- Without mean-field nodes the stationary points are those of the Bethe free energy. -/
theorem isHybridStationary_iff_of_isEmpty [IsEmpty N] : IsHybridStationary s ψ t g bF bV ↔ IsStationary s ψ bF bV := by
  simp [IsHybridStationary, IsStationary, hybridFreeEnergy]

/-! ### The family of stationary points -/

variable {P : Type*} [NormedAddCommGroup P] [NormedSpace ℝ P] {k : WithTop ℕ∞} {r₀ : P}

omit [Fintype V] in
theorem contDiffAt_scopeField {c : P → ∀ v, X v → ℝ} {A : Finset V} {g : P → (∀ v : A, X v) → ℝ} (hc : ∀ v u, ContDiffAt ℝ k (fun r => c r v u) r₀)
    (hg : ∀ a, ContDiffAt ℝ k (fun r => g r a) r₀) (v : V) (u : X v) : ContDiffAt ℝ k (fun r => scopeField (c r) (g r) v u) r₀ := by
  by_cases h : v ∈ A
  · simp only [scopeField, h, dite_true]
    refine ContDiffAt.sum fun a _ => ?_
    by_cases ha : a ⟨v, h⟩ = u
    · simp only [ha, ite_true]
      exact (contDiffAt_prod fun (w : A) _ => hc w (a w)).mul (hg a)
    · simp only [ha, ite_false]
      exact contDiffAt_const
  · simp only [scopeField, h, dite_false]
    exact contDiffAt_const

variable {Ψ : P → ∀ f, (∀ v : s f, X v) → ℝ} {Γ : P → ∀ n, (∀ v : t n, X v) → ℝ}

omit [DecidableEq F] in
/-- **A nondegenerate stationary point continues to a family of stationary points that is as smooth as the potentials, and the only one near it.** -/
theorem exists_hybrid_family [CompleteSpace P] (hk : k ≠ 0) (hΨ : ∀ f a, ContDiffAt ℝ k (fun r => Ψ r f a) r₀)
    (hΓ : ∀ n a, ContDiffAt ℝ k (fun r => Γ r n a) r₀) (hΨ0 : ∀ f a, 0 < Ψ r₀ f a) (hF : ∀ f a, 0 < bF f a) (hV : ∀ v u, 0 < bV v u)
    (hb : LocallyConsistent s bF bV) (hst : IsHybridStationary s (Ψ r₀) t (Γ r₀) bF bV) (hnd : HybridNondegenerate s (Ψ r₀) t (Γ r₀) bF bV) :
    ∃ (cF : P → ∀ f, (∀ v : s f, X v) → ℝ) (cV : P → ∀ v, X v → ℝ), cF r₀ = bF ∧ cV r₀ = bV ∧
      (∀ f a, ContDiffAt ℝ k (fun r => cF r f a) r₀) ∧ (∀ v u, ContDiffAt ℝ k (fun r => cV r v u) r₀) ∧
      (∀ᶠ r in 𝓝 r₀, (∀ f a, 0 < cF r f a) ∧ (∀ v u, 0 < cV r v u) ∧ LocallyConsistent s (cF r) (cV r) ∧
        IsHybridStationary s (Ψ r) t (Γ r) (cF r) (cV r)) ∧
      ∀ᶠ x in 𝓝 (r₀, (bF, bV)), (∀ f a, 0 < x.2.1 f a) → (∀ v u, 0 < x.2.2 v u) → LocallyConsistent s x.2.1 x.2.2 →
        IsHybridStationary s (Ψ x.1) t (Γ x.1) x.2.1 x.2.2 → x.2.1 = cF x.1 ∧ x.2.2 = cV x.1 := by
  set T := tangentSpace s (Ψ r₀) with hT
  let pF : ∀ f, (∀ v : s f, X v) → T →L[ℝ] ℝ := fun f a => LinearMap.toContinuousLinearMap
    { toFun := fun d : T => d.1.1 f a, map_add' := fun _ _ => rfl, map_smul' := fun _ _ => rfl }
  let pV : ∀ v, X v → T →L[ℝ] ℝ := fun v u => LinearMap.toContinuousLinearMap
    { toFun := fun d : T => d.1.2 v u, map_add' := fun _ _ => rfl, map_smul' := fun _ _ => rfl }
  let p : (Σ f, ∀ v : s f, X v) ⊕ (Σ v, X v) → T →L[ℝ] ℝ := Sum.elim (fun i => pF i.1 i.2) fun i => pV i.1 i.2
  let G : (Σ f, ∀ v : s f, X v) ⊕ (Σ v, X v) → P × T → ℝ := Sum.elim
    (fun i x => Real.log (bF i.1 i.2 + pF i.1 i.2 x.2) - Real.log (Ψ x.1 i.1 i.2) + 1)
    fun i x => (1 - (factorDegree s i.1 : ℝ)) * (Real.log (bV i.1 i.2 + pV i.1 i.2 x.2) + 1) - ∑ n, scopeField (bV + x.2.1.2) (Γ x.1 n) i.1 i.2
  have hcoF : ∀ f a, ContDiffAt ℝ k (fun x : P × T => bF f a + pF f a x.2) (r₀, 0) := fun f a =>
    contDiffAt_const.add ((pF f a).contDiff.contDiffAt.comp _ contDiffAt_snd)
  have hcoV : ∀ v u, ContDiffAt ℝ k (fun x : P × T => bV v u + pV v u x.2) (r₀, 0) := fun v u =>
    contDiffAt_const.add ((pV v u).contDiff.contDiffAt.comp _ contDiffAt_snd)
  have hG : ∀ i, ContDiffAt ℝ k (G i) (r₀, 0) := by
    rintro (⟨f, a⟩ | ⟨v, u⟩)
    · exact (((hcoF f a).log (by simpa using (hF f a).ne')).sub
        ((ContDiffAt.comp (r₀, (0 : T)) (g := fun r => Ψ r f a) (hΨ f a) contDiffAt_fst).log (hΨ0 f a).ne')).add contDiffAt_const
    · refine (contDiffAt_const.mul (((hcoV v u).log (by simpa using (hV v u).ne')).add contDiffAt_const)).sub (ContDiffAt.sum fun n _ => ?_)
      exact contDiffAt_scopeField (c := fun x : P × T => bV + x.2.1.2) (g := fun x => Γ x.1 n) (fun v u => hcoV v u)
        (fun a => ContDiffAt.comp (r₀, (0 : T)) (g := fun r => Γ r n a) (hΓ n a) contDiffAt_fst) v u
  have hslope : ∀ (x : P × T) (e : T), ∑ i, G i x * p i e =
      hybridSlope s (Ψ x.1) t (Γ x.1) (bF + x.2.1.1) (bV + x.2.1.2) e.1.1 e.1.2 := by
    intro x e
    rw [hybridSlope, betheSlope, Fintype.sum_sum_type, Fintype.sum_sigma, Fintype.sum_sigma, add_sub_assoc, ← sum_sub_distrib]
    congr 1
    · exact sum_congr rfl fun f _ => sum_congr rfl fun a _ => mul_comm _ _
    · refine sum_congr rfl fun v _ => ?_
      rw [← sum_sub_distrib]
      refine sum_congr rfl fun u _ => ?_
      rw [← mul_sub]
      exact mul_comm _ _
  have hsupp : ∀ {r dF dV}, (∀ f a, 0 < Ψ r f a) → (IsTangent s (Ψ r) dF dV ↔ IsTangent s (Ψ r₀) dF dV) := fun {r dF dV} h =>
    ⟨fun d => ⟨fun f a h0 => absurd h0 (hΨ0 f a).ne', d.sum_factor, d.sum_var, d.marginal⟩,
      fun d => ⟨fun f a h0 => absurd h0 (h f a).ne', d.sum_factor, d.sum_var, d.marginal⟩⟩
  -- positive beliefs near `(bF, bV)` are stationary exactly when the equation holds
  have hiff : ∀ x : P × T, (∀ f a, 0 < Ψ x.1 f a) → (∀ f a, 0 < (bF + x.2.1.1) f a) → (∀ v u, 0 < (bV + x.2.1.2) v u) →
      (IsHybridStationary s (Ψ x.1) t (Γ x.1) (bF + x.2.1.1) (bV + x.2.1.2) ↔ ∀ e, ∑ i, G i x * p i e = 0) := by
    intro x h1 h2 h3
    rw [isHybridStationary_iff_slope h1 h2 h3]
    constructor
    · intro h e
      rw [hslope]
      exact h _ _ ((hsupp h1).2 (mem_tangentSpace.1 e.2))
    · intro h eF eV he
      have := h ⟨(eF, eV), mem_tangentSpace.2 ((hsupp h1).1 he)⟩
      rwa [hslope] at this
  obtain ⟨D, hD0, hDk, hD⟩ := exists_contDiffAt_of_forms (p := p) (H := fun d e => hybridHessian s t (Γ r₀) bF bV d.1.1 e.1.1 d.1.2 e.1.2) hk hG
    ((hiff (r₀, 0) hΨ0 (by simpa using hF) (by simpa using hV)).1 (by simpa using hst))
    (fun d e => by
      simp only [hslope]
      exact hasDerivAt_hybridSlope hF hV d.1.1 e.1.1 d.1.2 e.1.2)
    fun d hd => by
      have h1 := hnd d.1.1 d.1.2 (mem_tangentSpace.mp d.2) fun eF eV he => hd ⟨(eF, eV), mem_tangentSpace.mpr he⟩
      exact Subtype.ext (Prod.ext h1.1 h1.2)
  have hcF : ∀ f a, ContDiffAt ℝ k (fun r => bF f a + pF f a (D r)) r₀ := fun f a =>
    contDiffAt_const.add ((pF f a).contDiff.contDiffAt.comp _ hDk)
  have hcV : ∀ v u, ContDiffAt ℝ k (fun r => bV v u + pV v u (D r)) r₀ := fun v u =>
    contDiffAt_const.add ((pV v u).contDiff.contDiffAt.comp _ hDk)
  have e1 : ∀ᶠ r in 𝓝 r₀, ∀ f a, 0 < Ψ r f a := eventually_all.mpr fun f => eventually_all.mpr fun a =>
    (hΨ f a).continuousAt.eventually (lt_mem_nhds (hΨ0 f a))
  refine ⟨fun r => bF + (D r).1.1, fun r => bV + (D r).1.2, by simp [hD0], by simp [hD0], hcF, hcV, ?_, ?_⟩
  · have e2 : ∀ᶠ r in 𝓝 r₀, ∀ f a, 0 < bF f a + pF f a (D r) := eventually_all.mpr fun f => eventually_all.mpr fun a =>
      (hcF f a).continuousAt.eventually (lt_mem_nhds (by simpa [hD0] using hF f a))
    have e3 : ∀ᶠ r in 𝓝 r₀, ∀ v u, 0 < bV v u + pV v u (D r) := eventually_all.mpr fun v => eventually_all.mpr fun u =>
      (hcV v u).continuousAt.eventually (lt_mem_nhds (by simpa [hD0] using hV v u))
    have h4 : Tendsto (fun r => (r, D r)) (𝓝 r₀) (𝓝 (r₀, 0)) := by
      have := (continuousAt_id (x := r₀)).prodMk hDk.continuousAt
      rwa [ContinuousAt, hD0] at this
    filter_upwards [e1, e2, e3, h4.eventually hD] with r h1 h2 h3 h4
    exact ⟨h2, h3, by simpa using hb.add_smul (mem_tangentSpace.mp (D r).2) 1, (hiff (r, D r) h1 h2 h3).2 (h4.2 rfl)⟩
  · obtain ⟨Q, hQ⟩ := T.subtype.exists_leftInverse_of_injective T.ker_subtype
    have hQ' : ∀ d : T, Q d.1 = d := fun d => LinearMap.congr_fun hQ d
    have h4 : Tendsto (fun x : P × ((∀ f, (∀ v : s f, X v) → ℝ) × (∀ v, X v → ℝ)) => (x.1, Q (x.2 - (bF, bV)))) (𝓝 (r₀, (bF, bV))) (𝓝 (r₀, 0)) := by
      have h5 : Continuous fun x : P × ((∀ f, (∀ v : s f, X v) → ℝ) × (∀ v, X v → ℝ)) => (x.1, Q (x.2 - (bF, bV))) :=
        continuous_fst.prodMk (Q.continuous_of_finiteDimensional.comp (continuous_snd.sub continuous_const))
      simpa using h5.tendsto (r₀, (bF, bV))
    filter_upwards [h4.eventually hD, continuousAt_fst.eventually e1] with x hx h1 h2 h3 hc hs
    have hm : x.2 - (bF, bV) ∈ T := by
      refine mem_tangentSpace.2 ⟨fun f a h0 => absurd h0 (hΨ0 f a).ne', fun f => ?_, fun v => ?_, fun f v u => ?_⟩
      · simp [sum_sub_distrib, hc.sum_factor, hb.sum_factor]
      · simp [sum_sub_distrib, hc.sum_var, hb.sum_var]
      · have h6 := hc.marginal f v u
        have h7 := hb.marginal f v u
        simp only [tableMarginal, ← sum_filter] at h6 h7 ⊢
        simp [sum_sub_distrib, h6, h7]
    rw [hQ' ⟨_, hm⟩] at hx
    have hF' : bF + (x.2 - (bF, bV)).1 = x.2.1 := by simp
    have hV' : bV + (x.2 - (bF, bV)).2 = x.2.2 := by simp
    have h8 := hx.1 ((hiff (x.1, ⟨_, hm⟩) h1 (by simpa [hF'] using h2) (by simpa [hV'] using h3)).1 (by simpa only [hF', hV'] using hs))
    simp only [h8, hF', hV', and_self]

/-! ### The gradient of the free energy -/

omit [Fintype F] [Fintype V] [DecidableEq F] in
/-- The derivative of locally consistent beliefs is a tangent direction. -/
theorem isTangent_of_hasDerivAt {cF : ℝ → ∀ f, (∀ v : s f, X v) → ℝ} {cV : ℝ → ∀ v, X v → ℝ} {dF : ∀ f, (∀ v : s f, X v) → ℝ} {dV : ∀ v, X v → ℝ}
    {q : ℝ} (hψ : ∀ f a, 0 < ψ f a) (hF : ∀ f a, HasDerivAt (fun r => cF r f a) (dF f a) q) (hV : ∀ v u, HasDerivAt (fun r => cV r v u) (dV v u) q)
    (hb : ∀ᶠ r in 𝓝 q, LocallyConsistent s (cF r) (cV r)) : IsTangent s ψ dF dV := by
  have hconst : ∀ {g : ℝ → ℝ} {g' c : ℝ}, HasDerivAt g g' q → (∀ᶠ r in 𝓝 q, g r = c) → g' = 0 :=
    fun h h0 => h.unique ((hasDerivAt_const q _).congr_of_eventuallyEq h0)
  refine ⟨fun f a h0 => absurd h0 (hψ f a).ne', fun f => ?_, fun v => ?_, fun f v u => ?_⟩
  · exact hconst (HasDerivAt.fun_sum fun a (_ : a ∈ univ) => hF f a) (hb.mono fun r h => h.sum_factor f)
  · exact hconst (HasDerivAt.fun_sum fun u (_ : u ∈ univ) => hV v u) (hb.mono fun r h => h.sum_var v)
  · have h : HasDerivAt (fun r => tableMarginal (cF r f) v u) (tableMarginal (dF f) v u) q := by
      refine HasDerivAt.fun_sum fun a _ => ?_
      split_ifs
      · exact hF f a
      · exact hasDerivAt_const _ _
    exact h.unique ((hV v u).congr_of_eventuallyEq (hb.mono fun r h => h.marginal f v u))

/-- The derivative of a node's average when the beliefs and the log-potential move together. -/
theorem hasDerivAt_nodeAverage {b : ℝ → ∀ v, X v → ℝ} {dV : ∀ v, X v → ℝ} {A : Finset V} {h : ℝ → (∀ v : A, X v) → ℝ} {dh : (∀ v : A, X v) → ℝ} {q : ℝ}
    (hb : ∀ v u, HasDerivAt (fun r => b r v u) (dV v u) q) (hh : ∀ a, HasDerivAt (fun r => h r a) (dh a) q) :
    HasDerivAt (fun r => ∑ a, productBelief (b r) A a * h r a)
      (∑ v, ∑ u, dV v u * scopeField (b q) (h q) v u + ∑ a, productBelief (b q) A a * dh a) q := by
  have h1 : ∀ a : ∀ v : A, X v, HasDerivAt (fun r => productBelief (b r) A a) (∑ v : A, (∏ w ∈ univ.erase v, b q w (a w)) * dV v (a v)) q := fun a =>
    HasDerivAt.fun_finsetProd fun v _ => hb v (a v)
  have h2 : ∀ a : ∀ v : A, X v, HasDerivAt (fun r : ℝ => productBelief (b q + r • dV) A a) (∑ v : A, (∏ w ∈ univ.erase v, b q w (a w)) * dV v (a v)) 0 :=
    fun a => by
      have h3 : ∀ v ∈ (univ : Finset A), HasDerivAt (fun r : ℝ => (b q + r • dV) v (a v)) (dV v (a v)) 0 := fun v _ => by
        simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (dV v (a v))).const_add (b q v (a v))
      refine (HasDerivAt.fun_finsetProd h3).congr_deriv ?_
      simp only [zero_smul, add_zero, smul_eq_mul]
  have h4 := (HasDerivAt.fun_sum fun a (_ : a ∈ univ) => (h2 a).mul_const (h q a)).unique (hasDerivAt_node dV (h q))
  refine (HasDerivAt.fun_sum fun a (_ : a ∈ univ) => (h1 a).mul (hh a)).congr_deriv ?_
  rw [sum_add_distrib, h4]

omit [DecidableEq F] in
/-- The envelope theorem along a curve of parameters. -/
theorem hasDerivAt_hybridFreeEnergy_of_isHybridStationary {ψ : ℝ → ∀ f, (∀ v : s f, X v) → ℝ} {g : ℝ → ∀ n, (∀ v : t n, X v) → ℝ}
    {cF : ℝ → ∀ f, (∀ v : s f, X v) → ℝ} {cV : ℝ → ∀ v, X v → ℝ} {dψ dF : ∀ f, (∀ v : s f, X v) → ℝ} {dg : ∀ n, (∀ v : t n, X v) → ℝ}
    {dV : ∀ v, X v → ℝ} {q : ℝ} (hψ : ∀ f a, HasDerivAt (fun r => ψ r f a) (dψ f a) q) (hg : ∀ n a, HasDerivAt (fun r => g r n a) (dg n a) q)
    (hF : ∀ f a, HasDerivAt (fun r => cF r f a) (dF f a) q) (hV : ∀ v u, HasDerivAt (fun r => cV r v u) (dV v u) q)
    (hψ0 : ∀ f a, 0 < ψ q f a) (hF0 : ∀ f a, 0 < cF q f a) (hV0 : ∀ v u, 0 < cV q v u) (hb : ∀ᶠ r in 𝓝 q, LocallyConsistent s (cF r) (cV r))
    (hst : IsHybridStationary s (ψ q) t (g q) (cF q) (cV q)) :
    HasDerivAt (fun r => hybridFreeEnergy s (ψ r) t (g r) (cF r) (cV r))
      (∑ f, ∑ a, cF q f a * -(dψ f a / ψ q f a) - ∑ n, ∑ a, productBelief (cV q) (t n) a * dg n a) q := by
  have h1 := (isHybridStationary_iff_slope hψ0 hF0 hV0).1 hst dF dV (isTangent_of_hasDerivAt hψ0 hF hV hb)
  refine ((hasDerivAt_betheFreeEnergy hψ hF hV (fun f a => .inl ⟨hψ0 f a, hF0 f a⟩) hV0).sub
    (HasDerivAt.fun_sum fun n (_ : n ∈ univ) => hasDerivAt_nodeAverage hV (hg n))).congr_deriv ?_
  have h2 : ∑ n, ∑ v, ∑ u, dV v u * scopeField (cV q) (g q n) v u = ∑ v, ∑ u, dV v u * ∑ n, scopeField (cV q) (g q n) v u := by
    rw [sum_comm]
    refine sum_congr rfl fun v _ => ?_
    rw [sum_comm]
    exact sum_congr rfl fun u _ => (mul_sum _ _ _).symm
  rw [sum_add_distrib, h2]
  rw [hybridSlope] at h1
  linarith

omit [DecidableEq F] [∀ v, DecidableEq (X v)] in
/-- The free energy is as smooth as the beliefs and the potentials. -/
theorem contDiffAt_hybridFreeEnergy {cF : P → ∀ f, (∀ v : s f, X v) → ℝ} {cV : P → ∀ v, X v → ℝ} (hΨ : ∀ f a, ContDiffAt ℝ k (fun r => Ψ r f a) r₀)
    (hΓ : ∀ n a, ContDiffAt ℝ k (fun r => Γ r n a) r₀) (hF : ∀ f a, ContDiffAt ℝ k (fun r => cF r f a) r₀)
    (hV : ∀ v u, ContDiffAt ℝ k (fun r => cV r v u) r₀) (hΨ0 : ∀ f a, 0 < Ψ r₀ f a) (hF0 : ∀ f a, 0 < cF r₀ f a) (hV0 : ∀ v u, 0 < cV r₀ v u) :
    ContDiffAt ℝ k (fun r => hybridFreeEnergy s (Ψ r) t (Γ r) (cF r) (cV r)) r₀ := by
  have hent : ∀ {α : Type _} [Fintype α] {b : P → α → ℝ}, (∀ a, ContDiffAt ℝ k (fun r => b r a) r₀) → (∀ a, 0 < b r₀ a) →
      ContDiffAt ℝ k (fun r => entropy (b r)) r₀ := fun {α _ b} h h0 => by
    simp only [entropy, Real.negMulLog]
    exact ContDiffAt.sum fun a _ => (h a).neg.mul ((h a).log (h0 a).ne')
  have hent' : ∀ v, ContDiffAt ℝ k (fun r => entropy (cV r v)) r₀ := fun v => by
    simp only [entropy, Real.negMulLog]
    exact ContDiffAt.sum fun a _ => (hV v a).neg.mul ((hV v a).log (hV0 v a).ne')
  refine ContDiffAt.sub (ContDiffAt.add ?_ ?_) ?_
  · exact ContDiffAt.sum fun f _ => (ContDiffAt.sum fun a _ => (hF f a).mul ((hΨ f a).log (hΨ0 f a).ne').neg).sub (hent (hF f) (hF0 f))
  · exact ContDiffAt.sum fun v _ => contDiffAt_const.mul (hent' v).neg
  · exact ContDiffAt.sum fun n _ => ContDiffAt.sum fun a _ => (contDiffAt_prod fun (w : t n) _ => hV w (a w)).mul (hΓ n a)

theorem tendsto_line (r₀ p : P) : Tendsto (fun q : ℝ => r₀ + q • p) (𝓝 0) (𝓝 r₀) := by
  have h : Continuous fun q : ℝ => r₀ + q • p := by fun_prop
  simpa using h.tendsto 0

theorem hasDerivAt_on_line {φ : P → ℝ} {L : P →L[ℝ] ℝ} (h : HasFDerivAt φ L r₀) (p : P) : HasDerivAt (fun q : ℝ => φ (r₀ + q • p)) (L p) 0 := by
  have hl : HasDerivAt (fun q : ℝ => r₀ + q • p) p 0 := by
    have h2 : HasDerivAt (fun q : ℝ => q • p) ((1 : ℝ) • p) 0 := (hasDerivAt_id (0 : ℝ)).smul_const p
    rw [one_smul] at h2
    exact h2.const_add r₀
  have e0 : r₀ = r₀ + (0 : ℝ) • p := by rw [zero_smul, add_zero]
  exact HasFDerivAt.comp_hasDerivAt_of_eq (0 : ℝ) h hl e0

theorem hasFDerivAt_of_lines {φ : P → ℝ} {L : P →L[ℝ] ℝ} (hd : DifferentiableAt ℝ φ r₀) (h : ∀ p, HasDerivAt (fun q : ℝ => φ (r₀ + q • p)) (L p) 0) :
    HasFDerivAt φ L r₀ :=
  hd.hasFDerivAt.congr_fderiv (ContinuousLinearMap.ext fun p => (hasDerivAt_on_line hd.hasFDerivAt p).unique (h p))

/-- The derivative of the potentials at fixed beliefs: `-E[d log ψ]` over the belief-propagation factors and `-E[dg]` over the mean-field nodes. -/
noncomputable def hybridGradient (Ψ : P → ∀ f, (∀ v : s f, X v) → ℝ) (Γ : P → ∀ n, (∀ v : t n, X v) → ℝ) (bF : ∀ f, (∀ v : s f, X v) → ℝ)
    (bV : ∀ v, X v → ℝ) (r : P) : P →L[ℝ] ℝ :=
  -∑ f, ∑ a, (bF f a / Ψ r f a) • fderiv ℝ (fun r => Ψ r f a) r - ∑ n, ∑ a, productBelief bV (t n) a • fderiv ℝ (fun r => Γ r n a) r

omit [DecidableEq F] in
/-- **The envelope gradient.** Where the beliefs are stationary and differentiable, the free energy has the derivative of the potentials at fixed
beliefs. -/
theorem hasFDerivAt_hybridFreeEnergy {cF : P → ∀ f, (∀ v : s f, X v) → ℝ} {cV : P → ∀ v, X v → ℝ} (hΨ : ∀ f a, ContDiffAt ℝ 1 (fun r => Ψ r f a) r₀)
    (hΓ : ∀ n a, ContDiffAt ℝ 1 (fun r => Γ r n a) r₀) (hF : ∀ f a, ContDiffAt ℝ 1 (fun r => cF r f a) r₀)
    (hV : ∀ v u, ContDiffAt ℝ 1 (fun r => cV r v u) r₀) (hΨ0 : ∀ f a, 0 < Ψ r₀ f a) (hF0 : ∀ f a, 0 < cF r₀ f a) (hV0 : ∀ v u, 0 < cV r₀ v u)
    (hb : ∀ᶠ r in 𝓝 r₀, LocallyConsistent s (cF r) (cV r)) (hst : IsHybridStationary s (Ψ r₀) t (Γ r₀) (cF r₀) (cV r₀)) :
    HasFDerivAt (fun r => hybridFreeEnergy s (Ψ r) t (Γ r) (cF r) (cV r)) (hybridGradient Ψ Γ (cF r₀) (cV r₀) r₀) r₀ := by
  refine hasFDerivAt_of_lines ((contDiffAt_hybridFreeEnergy hΨ hΓ hF hV hΨ0 hF0 hV0).differentiableAt one_ne_zero) fun p => ?_
  have e0 : r₀ + (0 : ℝ) • p = r₀ := by rw [zero_smul, add_zero]
  have hc : ∀ {φ : P → ℝ}, ContDiffAt ℝ 1 φ r₀ → HasDerivAt (fun q : ℝ => φ (r₀ + q • p)) (fderiv ℝ φ r₀ p) 0 := fun h =>
    hasDerivAt_on_line (h.differentiableAt one_ne_zero).hasFDerivAt p
  have h1 := hasDerivAt_hybridFreeEnergy_of_isHybridStationary (ψ := fun q => Ψ (r₀ + q • p)) (g := fun q => Γ (r₀ + q • p))
    (cF := fun q => cF (r₀ + q • p)) (cV := fun q => cV (r₀ + q • p)) (q := 0) (fun f a => hc (hΨ f a)) (fun n a => hc (hΓ n a))
    (fun f a => hc (hF f a)) (fun v u => hc (hV v u)) (by rw [e0]; exact hΨ0) (by rw [e0]; exact hF0) (by rw [e0]; exact hV0)
    ((tendsto_line r₀ p).eventually hb) (by rw [e0]; exact hst)
  refine h1.congr_deriv ?_
  simp only [e0, hybridGradient, sub_apply, neg_apply, sum_apply, smul_apply, smul_eq_mul]
  congr 1
  rw [← sum_neg_distrib]
  refine sum_congr rfl fun f _ => ?_
  rw [← sum_neg_distrib]
  exact sum_congr rfl fun a _ => by ring

omit [DecidableEq F] in
/-- **Converged beliefs are as smooth as the potentials, and their free energy has the gradient at fixed beliefs.** The beliefs are positive, locally
consistent and stationary for all parameters near `r₀`, for instance fixed points of the hybrid message passing. They are continuous at `r₀`, so that they
do not jump to another stationary point, and nondegenerate there. -/
theorem contDiffAt_of_continuousAt [CompleteSpace P] {cF : P → ∀ f, (∀ v : s f, X v) → ℝ} {cV : P → ∀ v, X v → ℝ} (hk : k ≠ 0)
    (hΨ : ∀ f a, ContDiffAt ℝ k (fun r => Ψ r f a) r₀) (hΓ : ∀ n a, ContDiffAt ℝ k (fun r => Γ r n a) r₀) (hΨ0 : ∀ f a, 0 < Ψ r₀ f a)
    (h : ∀ᶠ r in 𝓝 r₀, (∀ f a, 0 < cF r f a) ∧ (∀ v u, 0 < cV r v u) ∧ LocallyConsistent s (cF r) (cV r) ∧
      IsHybridStationary s (Ψ r) t (Γ r) (cF r) (cV r))
    (hcF : ∀ f a, ContinuousAt (fun r => cF r f a) r₀) (hcV : ∀ v u, ContinuousAt (fun r => cV r v u) r₀)
    (hnd : HybridNondegenerate s (Ψ r₀) t (Γ r₀) (cF r₀) (cV r₀)) :
    (∀ f a, ContDiffAt ℝ k (fun r => cF r f a) r₀) ∧ (∀ v u, ContDiffAt ℝ k (fun r => cV r v u) r₀) ∧
      ∀ᶠ r in 𝓝 r₀, HasFDerivAt (fun r => hybridFreeEnergy s (Ψ r) t (Γ r) (cF r) (cV r)) (hybridGradient Ψ Γ (cF r) (cV r) r) r := by
  obtain ⟨h1, h2, h3, h4⟩ := h.self_of_nhds
  obtain ⟨eF, eV, -, -, heF, heV, -, hu⟩ := exists_hybrid_family hk hΨ hΓ hΨ0 h1 h2 h3 h4 hnd
  have hc : Tendsto (fun r => (r, (cF r, cV r))) (𝓝 r₀) (𝓝 (r₀, (cF r₀, cV r₀))) :=
    continuousAt_id.prodMk ((continuousAt_pi.2 fun f => continuousAt_pi.2 (hcF f)).prodMk (continuousAt_pi.2 fun v => continuousAt_pi.2 (hcV v)))
  have he : ∀ᶠ r in 𝓝 r₀, cF r = eF r ∧ cV r = eV r := by
    filter_upwards [h, hc.eventually hu] with r a b using b a.1 a.2.1 a.2.2.1 a.2.2.2
  have hF : ∀ f a, ContDiffAt ℝ k (fun r => cF r f a) r₀ := fun f a => (heF f a).congr_of_eventuallyEq (he.mono fun r h => congrFun (congrFun h.1 f) a)
  have hV : ∀ v u, ContDiffAt ℝ k (fun r => cV r v u) r₀ := fun v u => (heV v u).congr_of_eventuallyEq (he.mono fun r h => congrFun (congrFun h.2 v) u)
  refine ⟨hF, hV, ?_⟩
  have hev : ∀ {φ : P → ℝ}, ContDiffAt ℝ k φ r₀ → ∀ᶠ r in 𝓝 r₀, ContDiffAt ℝ 1 φ r := fun h =>
    (h.of_le (ENat.one_le_iff_ne_zero_withTop.mpr hk)).eventually (by simp)
  filter_upwards [h, h.eventually_nhds, eventually_all.2 fun f => eventually_all.2 fun a => hev (hΨ f a),
    eventually_all.2 fun n => eventually_all.2 fun a => hev (hΓ n a), eventually_all.2 fun f => eventually_all.2 fun a => hev (hF f a),
    eventually_all.2 fun v => eventually_all.2 fun u => hev (hV v u),
    eventually_all.2 fun f => eventually_all.2 fun a => (hΨ f a).continuousAt.eventually (lt_mem_nhds (hΨ0 f a))] with r a b c d e f g
  exact hasFDerivAt_hybridFreeEnergy c d e f g a.1 a.2.1 (b.mono fun _ h => h.2.2.1) a.2.2.2

end Lenticulum
