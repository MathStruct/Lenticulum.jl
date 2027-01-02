import Lenticulum.SymmetricImplicit
import Mathlib.Analysis.Calculus.Deriv.Abs
import Mathlib.Analysis.LocallyConvex.HahnBanach

/-!
# Derivatives of an observable when the hidden state is not unique

`vault/Design/Observable Derivatives at Constant Rank.md`. The hidden state `h` solves `F (h, θ) = 0`, an observable `L (h, θ)` is asked for. The
Jacobian `stateDeriv F` in the hidden state may be singular, so `h` is not unique.

* `mem_compatible_iff`, `change_const_iff`, `exists_derivative_iff`, `exists_adjoint_iff`, `change_eq_adjoint`: the linearised problem, over any field.
* `RankAlong`, `invariant_iff`, `exists_observable`, `exists_solutions`: the nonlinear problem, if the rank is constant.
* `RankAlong.of_eventually`, `RankAlong.of_reduced`, `reduced_of_generators`: where the rank is constant.
* `quartic_fold`, `cubed_square`, `pointwise_only`, `compatible_not_solvable`, `tilted_circle`: what goes wrong without each hypothesis.
-/

open Filter Topology Module Metric
open scoped InnerProductSpace

namespace Lenticulum.ObservableDerivatives

/-! ### The linearised problem -/

section Linear

variable {𝕜 E P G Y : Type*} [Field 𝕜] [AddCommGroup E] [Module 𝕜 E] [AddCommGroup P] [Module 𝕜 P] [AddCommGroup G] [Module 𝕜 G]
  [AddCommGroup Y] [Module 𝕜 Y]

/-- The perturbations `v` of the parameter that some change of the state can answer: `B v` lies in the range of `J`. -/
def compatible (J : E →ₗ[𝕜] G) (B : P →ₗ[𝕜] G) : Submodule 𝕜 P := (LinearMap.range J).comap B

variable {J : E →ₗ[𝕜] G} {B : P →ₗ[𝕜] G} {g : E →ₗ[𝕜] Y} {c : P →ₗ[𝕜] Y}

theorem mem_compatible_iff {v : P} : v ∈ compatible J B ↔ ∃ u, J u + B v = 0 := by
  constructor
  · rintro ⟨u, hu⟩
    exact ⟨-u, by rw [map_neg, hu, neg_add_cancel]⟩
  · rintro ⟨u, hu⟩
    exact ⟨-u, by rw [map_neg, neg_eq_of_add_eq_zero_right hu]⟩

/-- **One compatible perturbation.** All tangents `u` give the same change of the observable exactly if it vanishes on the kernel. -/
theorem change_const_iff {u : E} {v : P} (hu : J u + B v = 0) :
    (∀ u', J u' + B v = 0 → g u' + c v = g u + c v) ↔ LinearMap.ker J ≤ LinearMap.ker g := by
  constructor
  · intro h k hk
    have h1 := h (u + k) (by rw [map_add, LinearMap.mem_ker.1 hk, add_zero, hu])
    rwa [map_add, add_left_inj, add_eq_left] at h1
  · intro h u' hu'
    have h1 : u' - u ∈ LinearMap.ker J := by rw [LinearMap.mem_ker, map_sub, sub_eq_zero]; exact add_right_cancel (hu'.trans hu.symm)
    have h2 := h h1
    rw [LinearMap.mem_ker, map_sub, sub_eq_zero] at h2
    rw [h2]

/-- **The adjoint equation** `W J = g` is solvable exactly if the observable vanishes on the kernel. -/
theorem exists_adjoint_iff : (∃ W : G →ₗ[𝕜] Y, W ∘ₗ J = g) ↔ LinearMap.ker J ≤ LinearMap.ker g := by
  constructor
  · rintro ⟨W, rfl⟩ k hk
    rw [LinearMap.mem_ker, LinearMap.comp_apply, LinearMap.mem_ker.1 hk, map_zero]
  · intro h
    obtain ⟨W, hW⟩ := (((LinearMap.ker J).liftQ g h) ∘ₗ (J.quotKerEquivRange.symm : LinearMap.range J →ₗ[𝕜] _)).exists_extend
    refine ⟨W, LinearMap.ext fun u => ?_⟩
    have h1 := LinearMap.congr_fun hW ⟨J u, u, rfl⟩
    have h2 : J.quotKerEquivRange.symm ⟨J u, u, rfl⟩ = (LinearMap.ker J).mkQ u := by
      rw [LinearEquiv.symm_apply_eq]; rfl
    simpa [h2] using h1

/-- Any adjoint gives the change of the observable for every tangent of a compatible perturbation. -/
theorem change_eq_adjoint {W : G →ₗ[𝕜] Y} (hW : W ∘ₗ J = g) {u : E} {v : P} (hu : J u + B v = 0) : g u + c v = c v - W (B v) := by
  rw [← hW, LinearMap.comp_apply, eq_neg_of_add_eq_zero_left hu, map_neg]
  abel

/-- **The derivative of the observable exists**, as one linear map on the compatible perturbations that agrees with every tangent, exactly if the
observable vanishes on the kernel. It is then unique. -/
theorem exists_derivative_iff :
    (∃! D : compatible J B →ₗ[𝕜] Y, ∀ (v : compatible J B) (u : E), J u + B v = 0 → D v = g u + c v) ↔ LinearMap.ker J ≤ LinearMap.ker g := by
  constructor
  · rintro ⟨D, hD, -⟩
    have h0 : J 0 + B ((0 : compatible J B) : P) = 0 := by simp
    exact (change_const_iff (c := c) h0).1 fun u' hu' => by rw [← hD 0 u' hu', hD 0 0 h0]
  · intro h
    obtain ⟨W, hW⟩ := exists_adjoint_iff.2 h
    refine ⟨(c - W ∘ₗ B) ∘ₗ (compatible J B).subtype, fun v u hu => (change_eq_adjoint hW hu).symm, fun D hD => LinearMap.ext fun v => ?_⟩
    obtain ⟨u, hu⟩ := mem_compatible_iff.1 v.2
    rw [hD v u hu, change_eq_adjoint hW hu]
    rfl

end Linear

/-! ### The nonlinear problem -/

section Nonlinear

variable {E P G Y : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup P] [NormedSpace ℝ P] [NormedAddCommGroup G] [NormedSpace ℝ G]
  [NormedAddCommGroup Y] [NormedSpace ℝ Y]

/-- The derivative in the hidden state. -/
noncomputable def stateDeriv (F : E × P → G) (x : E × P) : E →ₗ[ℝ] G := (fderiv ℝ F x ∘L .inl ℝ E P : E →L[ℝ] G)

/-- The derivative in the parameter. -/
noncomputable def paramDeriv (F : E × P → G) (x : E × P) : P →ₗ[ℝ] G := (fderiv ℝ F x ∘L .inr ℝ E P : P →L[ℝ] G)

theorem stateDeriv_apply (F : E × P → G) (x : E × P) (u : E) : stateDeriv F x u = fderiv ℝ F x (u, 0) := rfl

theorem paramDeriv_apply (F : E × P → G) (x : E × P) (v : P) : paramDeriv F x v = fderiv ℝ F x (0, v) := rfl

theorem stateDeriv_add_paramDeriv (F : E × P → G) (x : E × P) (u : E) (v : P) : stateDeriv F x u + paramDeriv F x v = fderiv ℝ F x (u, v) := by
  rw [stateDeriv_apply, paramDeriv_apply, ← map_add]; simp

/-- `Q` is a projection onto the range of the Jacobian at `x₀`. The equations `Q (F x) = 0` are as many as its rank. -/
def IsReduction (F : E × P → G) (x₀ : E × P) (Q : G →L[ℝ] G) : Prop :=
  (∀ y, Q y ∈ LinearMap.range (stateDeriv F x₀)) ∧ ∀ u, Q (stateDeriv F x₀ u) = stateDeriv F x₀ u

/-- **Constant rank**, asked for near `x₀` where the reduced equations `Q (F x) = 0` hold. -/
def RankAlong (F : E × P → G) (x₀ : E × P) (Q : G →L[ℝ] G) : Prop :=
  ∀ᶠ x in 𝓝 x₀, Q (F x) = 0 → finrank ℝ (LinearMap.range (stateDeriv F x)) = finrank ℝ (LinearMap.range (stateDeriv F x₀))

/-- Constant rank in a neighbourhood is enough. -/
theorem RankAlong.of_eventually {F : E × P → G} {x₀ : E × P} (Q : G →L[ℝ] G)
    (h : ∀ᶠ x in 𝓝 x₀, finrank ℝ (LinearMap.range (stateDeriv F x)) = finrank ℝ (LinearMap.range (stateDeriv F x₀))) : RankAlong F x₀ Q :=
  h.mono fun _ hx _ => hx

theorem eq_of_hasFDerivAt_zero {K : Type*} [NormedAddCommGroup K] [NormedSpace ℝ K] {f : K → Y} {k₀ : K} {ε : ℝ}
    (hf : ∀ k ∈ ball k₀ ε, HasFDerivAt f (0 : K →L[ℝ] Y) k) {k k' : K} (hk : k ∈ ball k₀ ε) (hk' : k' ∈ ball k₀ ε) : f k = f k' := by
  have h := (convex_ball k₀ ε).norm_image_sub_le_of_norm_hasFDerivWithin_le (f := f) (f' := fun _ => 0) (C := 0)
    (fun x hx => (hf x hx).hasFDerivWithinAt) (fun _ _ => by simp) hk' hk
  rw [zero_mul, norm_le_zero_iff, sub_eq_zero] at h
  exact h

variable [FiniteDimensional ℝ E]

theorem exists_kernel_projection (J : E →ₗ[ℝ] G) : ∃ π : E →L[ℝ] LinearMap.ker J, ∀ k : LinearMap.ker J, π k = k := by
  obtain ⟨π, hπ⟩ := (LinearMap.ker J).subtype.exists_leftInverse_of_injective (Submodule.ker_subtype _)
  exact ⟨LinearMap.toContinuousLinearMap π, fun k => LinearMap.congr_fun hπ k⟩

/-- Such a projection always exists. -/
theorem exists_reduction (F : E × P → G) (x₀ : E × P) : ∃ Q, IsReduction F x₀ Q := by
  obtain ⟨p, hp⟩ := Submodule.ClosedComplemented.of_finiteDimensional (𝕜 := ℝ) (LinearMap.range (stateDeriv F x₀))
  exact ⟨(LinearMap.range (stateDeriv F x₀)).subtypeL ∘L p, fun y => (p y).2, fun u => congrArg Subtype.val (hp ⟨_, u, rfl⟩)⟩

variable [CompleteSpace P]

/-- **The reduced equations have a chart**, whatever the rank does: near `x₀` their solutions are the points `(φ (k, θ), θ)`, with `k` in the kernel at
`x₀`, and the derivative of `φ` in `k` runs through the kernel of the reduced Jacobian. -/
theorem exists_slice {F : E × P → G} {x₀ : E × P} {Q : G →L[ℝ] G} (hF : ContDiffAt ℝ 1 F x₀) (h0 : F x₀ = 0) (hQ : IsReduction F x₀ Q)
    {π : E →L[ℝ] LinearMap.ker (stateDeriv F x₀)} (hπ : ∀ k : LinearMap.ker (stateDeriv F x₀), π k = k) {U : Set (E × P)} (hU : U ∈ 𝓝 x₀) :
    ∃ (φ : LinearMap.ker (stateDeriv F x₀) × P → E) (ε : ℝ), 0 < ε ∧ φ (π x₀.1, x₀.2) = x₀.1 ∧
      (∀ k ∈ ball (π x₀.1) ε, ∀ θ ∈ ball x₀.2 ε, ContDiffAt ℝ 1 φ (k, θ) ∧ (φ (k, θ), θ) ∈ U ∧ Q (F (φ (k, θ), θ)) = 0 ∧
        (∀ w, Q (stateDeriv F (φ (k, θ), θ) (fderiv ℝ φ (k, θ) (w, 0))) = 0) ∧ (∀ w, π (fderiv ℝ φ (k, θ) (w, 0)) = w) ∧
        ∀ u, Q (stateDeriv F (φ (k, θ), θ) u) = 0 → fderiv ℝ φ (k, θ) (π u, 0) = u) ∧
      ∀ᶠ x in 𝓝 x₀, π x.1 ∈ ball (π x₀.1) ε ∧ x.2 ∈ ball x₀.2 ε ∧ (Q (F x) = 0 → φ (π x.1, x.2) = x.1) := by
  obtain ⟨h₀, θ₀⟩ := x₀
  let J := stateDeriv F (h₀, θ₀)
  let K := LinearMap.ker J
  -- the reduced equations, corestricted to the range, completed by the coordinate in the kernel
  let q : G →L[ℝ] LinearMap.range J := Q.codRestrict (LinearMap.range J) hQ.1
  have hq0 : ∀ y, q y = 0 ↔ Q y = 0 := fun y => by rw [← Submodule.coe_eq_zero]; rfl
  let s : (K × P) × E → E × P := fun z => (z.2, z.1.2)
  let sL : (K × P) × E →L[ℝ] E × P := (ContinuousLinearMap.snd ℝ (K × P) E).prod (.snd ℝ K P ∘L .fst ℝ (K × P) E)
  let Φ : (K × P) × E → LinearMap.range J × K := fun z => (q (F (s z)), π z.2 - z.1.1)
  have hs : ∀ z, HasFDerivAt s sL z := fun z => sL.hasFDerivAt
  let ΦL : (E × P →L[ℝ] G) → (K × P) × E →L[ℝ] LinearMap.range J × K := fun F' =>
    (q ∘L F' ∘L sL).prod (π ∘L .snd ℝ (K × P) E - .fst ℝ K P ∘L .fst ℝ (K × P) E)
  have hΦd : ∀ z, DifferentiableAt ℝ F (s z) → HasFDerivAt Φ (ΦL (fderiv ℝ F (s z))) z := fun z hz =>
    ((q.hasFDerivAt).comp z (hz.hasFDerivAt.comp z (hs z))).prodMk
      ((π.hasFDerivAt.comp z hasFDerivAt_snd).sub (hasFDerivAt_fst.comp z hasFDerivAt_fst))
  let z₀ : (K × P) × E := ((π h₀, θ₀), h₀)
  have hz₀ : s z₀ = (h₀, θ₀) := rfl
  have hΦ : ContDiffAt ℝ 1 Φ z₀ := by
    refine ContDiffAt.prodMk (q.contDiff.contDiffAt.comp z₀ (ContDiffAt.comp z₀ (by rw [hz₀]; exact hF) sL.contDiff.contDiffAt)) ?_
    exact (π.contDiff.contDiffAt.comp z₀ contDiffAt_snd).sub (contDiffAt_fst.comp z₀ contDiffAt_fst)
  have hΦ0 : Φ z₀ = 0 := by
    change (q (F (h₀, θ₀)), π h₀ - π h₀) = 0
    rw [h0, map_zero, sub_self]; rfl
  -- the derivative in the state is `u ↦ (J u, π u)`
  have hMa : ∀ (F' : E × P →L[ℝ] G) u, (ΦL F' ∘L .inr ℝ (K × P) E) u = (q (F' (u, 0)), π u) := fun F' u => by
    change (q (F' (u, 0)), π u - 0) = _
    rw [sub_zero]
  have hinj : Function.Injective (ΦL (fderiv ℝ F (h₀, θ₀)) ∘L .inr ℝ (K × P) E) := (injective_iff_map_eq_zero _).2 fun u hu => by
    rw [hMa, Prod.mk_eq_zero, hq0] at hu
    have h1 : J u = 0 := by rw [← hQ.2 u]; exact hu.1
    have h2 := hπ ⟨u, h1⟩
    rw [show π ((⟨u, h1⟩ : K) : E) = π u from rfl, hu.2] at h2
    exact (congrArg Subtype.val h2).symm
  have hinv : (fderiv ℝ Φ z₀ ∘L .inr ℝ (K × P) E).IsInvertible := by
    rw [(hΦd z₀ (hF.differentiableAt one_ne_zero)).fderiv, hz₀]
    have hdim : finrank ℝ E = finrank ℝ (LinearMap.range J × K) := by rw [finrank_prod]; exact (LinearMap.finrank_range_add_finrank_ker J).symm
    exact ⟨(LinearEquiv.ofInjectiveOfFinrankEq
      ((ΦL (fderiv ℝ F (h₀, θ₀)) ∘L .inr ℝ (K × P) E : E →L[ℝ] LinearMap.range J × K) : E →ₗ[ℝ] LinearMap.range J × K) hinj hdim).toContinuousLinearEquiv,
      by ext v <;> rfl⟩
  set φ := hΦ.implicitFunction one_ne_zero hinv with hφ
  have hbase : φ (π h₀, θ₀) = h₀ := hΦ.implicitFunction_apply_self one_ne_zero hinv
  have hC1 : ContDiffAt ℝ 1 φ (π h₀, θ₀) := hΦ.contDiffAt_implicitFunction one_ne_zero hinv
  have hzero : ∀ᶠ y in 𝓝 (π h₀, θ₀), Φ (y, φ y) = 0 := by
    simpa only [hΦ0] using hΦ.eventually_apply_implicitFunction one_ne_zero hinv
  have huniq : ∀ᶠ z in 𝓝 z₀, Φ z = 0 ↔ φ z.1 = z.2 := by
    simpa only [hΦ0] using hΦ.eventually_apply_eq_iff_implicitFunction one_ne_zero hinv
  -- what holds near `x₀`
  have hdiff : ∀ᶠ x in 𝓝 (h₀, θ₀), DifferentiableAt ℝ F x := (hF.eventually (by simp)).mono fun x hx => hx.differentiableAt one_ne_zero
  have hinj' : ∀ᶠ x in 𝓝 (h₀, θ₀), Function.Injective (ΦL (fderiv ℝ F x) ∘L .inr ℝ (K × P) E) := by
    let M : (E × P →L[ℝ] G) → E →L[ℝ] LinearMap.range J × K := fun F' =>
      .inl ℝ (LinearMap.range J) K ∘L q ∘L F' ∘L .inl ℝ E P + .inr ℝ (LinearMap.range J) K ∘L π
    have hM : ∀ F', M F' = ΦL F' ∘L .inr ℝ (K × P) E := fun F' => ContinuousLinearMap.ext fun u => by
      rw [hMa]
      change (q (F' (u, 0)), 0) + (0, π u) = (_, _)
      rw [Prod.mk_add_mk, add_zero, zero_add]
    have h1 : ContinuousAt (fderiv ℝ F) (h₀, θ₀) := (hF.fderiv_right (m := 0) (by simp)).continuousAt
    have h2 : Continuous M := by fun_prop
    have h3 := (h2.continuousAt.comp h1).eventually (ContinuousLinearMap.isOpen_injective.mem_nhds (show Function.Injective (M _) by rw [hM]; exact hinj))
    exact h3.mono fun x hx => by rw [← hM]; exact hx
  have hlim : ContinuousAt (fun y : K × P => (φ y, y.2)) (π h₀, θ₀) := hC1.continuousAt.prodMk continuousAt_snd
  have hall := (((hC1.eventually (by simp)).and hzero.eventually_nhds).and
    (hlim.eventually (show ∀ᶠ x in 𝓝 (φ (π h₀, θ₀), θ₀), _ by rw [hbase]; exact (Filter.Eventually.and hU hdiff).and hinj')))
  obtain ⟨ε, hε, hball⟩ := Metric.eventually_nhds_iff_ball.1 hall
  refine ⟨φ, ε, hε, hbase, fun k hk θ hθ => ?_, ?_⟩
  · obtain ⟨⟨hd, hz⟩, ⟨hUx, hFx⟩, hi⟩ := hball (k, θ) (by rw [← ball_prod_same]; exact ⟨hk, hθ⟩)
    have hz1 := hz.self_of_nhds
    rw [Prod.mk_eq_zero, hq0] at hz1
    -- differentiate the equations along `k`
    have h1 : HasFDerivAt (fun y : K × P => Φ (y, φ y)) (ΦL (fderiv ℝ F (φ (k, θ), θ)) ∘L (ContinuousLinearMap.id ℝ (K × P)).prod (fderiv ℝ φ (k, θ))) (k, θ) :=
      (hΦd ((k, θ), φ (k, θ)) hFx).comp (k, θ) ((hasFDerivAt_id _).prodMk (hd.differentiableAt one_ne_zero).hasFDerivAt)
    have h2 := h1.unique ((hasFDerivAt_const (0 : LinearMap.range J × K) (k, θ)).congr_of_eventuallyEq hz)
    have h3 : ∀ w : K, (q (fderiv ℝ F (φ (k, θ), θ) (fderiv ℝ φ (k, θ) (w, 0), 0)), π (fderiv ℝ φ (k, θ) (w, 0)) - w) = 0 := fun w =>
      congrArg (fun l : K × P →L[ℝ] LinearMap.range J × K => l (w, 0)) h2
    have h4 : ∀ w : K, Q (stateDeriv F (φ (k, θ), θ) (fderiv ℝ φ (k, θ) (w, 0))) = 0 ∧ π (fderiv ℝ φ (k, θ) (w, 0)) = w := fun w => by
      have := h3 w
      rw [Prod.mk_eq_zero, hq0, sub_eq_zero] at this
      exact this
    refine ⟨hd, hUx, hz1.1, fun w => (h4 w).1, fun w => (h4 w).2, fun u hu => hi ?_⟩
    have h5 := (hq0 _).2 (h4 (π u)).1
    have h6 := (hq0 _).2 hu
    rw [hMa, hMa, (h4 _).2]
    exact Prod.ext (h5.trans h6.symm) rfl
  · have hc : ContinuousAt (fun x : E × P => (((π x.1, x.2), x.1) : (K × P) × E)) (h₀, θ₀) := by fun_prop
    have h1 : ∀ᶠ x in 𝓝 (h₀, θ₀), π x.1 ∈ ball (π h₀) ε :=
      (show Continuous fun x : E × P => π x.1 by fun_prop).continuousAt.eventually (ball_mem_nhds (π h₀) hε)
    have h2 : ∀ᶠ x in 𝓝 (h₀, θ₀), x.2 ∈ ball θ₀ ε := continuousAt_snd.eventually (ball_mem_nhds θ₀ hε)
    filter_upwards [h1, h2, hc.eventually huniq] with x hx1 hx2 hx3
    exact ⟨hx1, hx2, fun hx => hx3.1 (Prod.mk_eq_zero.2 ⟨(hq0 _).2 hx, sub_self _⟩)⟩

/-- **If every solution of the reduced equations solves all of them, the rank is constant along them.** This is the case of a residual whose other
equations follow from these, near `x₀`. -/
theorem RankAlong.of_reduced {F : E × P → G} {x₀ : E × P} {Q : G →L[ℝ] G} (hF : ContDiffAt ℝ 1 F x₀) (h0 : F x₀ = 0) (hQ : IsReduction F x₀ Q)
    (h : ∀ᶠ x in 𝓝 x₀, Q (F x) = 0 → F x = 0) : RankAlong F x₀ Q := by
  obtain ⟨π, hπ⟩ := exists_kernel_projection (stateDeriv F x₀)
  have hd : ∀ᶠ x in 𝓝 x₀, DifferentiableAt ℝ F x := (hF.eventually (by simp)).mono fun x hx => hx.differentiableAt one_ne_zero
  obtain ⟨φ, ε, hε, -, hφ, hN⟩ := exists_slice hF h0 hQ hπ (h.and hd)
  filter_upwards [hN] with x hx hQx
  obtain ⟨hk, hθ, hx⟩ := hx
  have hx1 := hx hQx
  obtain ⟨hC, ⟨-, hdx⟩, -, hA, hB, hC'⟩ := hφ _ hk _ hθ
  rw [hx1] at hdx hA hC'
  have hker : ∀ w, stateDeriv F x (fderiv ℝ φ (π x.1, x.2) (w, 0)) = 0 := fun w => by
    have h1 : HasFDerivAt (fun k => F (φ (k, x.2), x.2)) (fderiv ℝ F x ∘L (fderiv ℝ φ (π x.1, x.2) ∘L .inl ℝ _ P).prod 0) (π x.1) := by
      refine HasFDerivAt.comp (g := F) (f := fun k => (φ (k, x.2), x.2)) (π x.1) (by rw [hx1]; exact hdx.hasFDerivAt) (HasFDerivAt.prodMk ?_ (hasFDerivAt_const _ _))
      exact ((hC.differentiableAt one_ne_zero).hasFDerivAt).comp (π x.1) (hasFDerivAt_prodMk_left _ _)
    have h2 : (fun k => F (φ (k, x.2), x.2)) =ᶠ[𝓝 (π x.1)] fun _ => 0 := by
      filter_upwards [isOpen_ball.mem_nhds hk] with k hk'
      obtain ⟨-, ⟨h3, -⟩, h4, -⟩ := hφ k hk' _ hθ
      exact h3 h4
    exact congrArg (fun l : _ →L[ℝ] G => l w) (h1.unique ((hasFDerivAt_const 0 _).congr_of_eventuallyEq h2))
  -- the kernels at `x` and at `x₀` have the same dimension
  have h3 : finrank ℝ (LinearMap.ker (stateDeriv F x)) = finrank ℝ (LinearMap.ker (stateDeriv F x₀)) := by
    apply le_antisymm
    · refine LinearMap.finrank_le_finrank_of_injective (f := (π : E →ₗ[ℝ] _) ∘ₗ (LinearMap.ker (stateDeriv F x)).subtype) fun a b hab => ?_
      have h5 : ∀ a : LinearMap.ker (stateDeriv F x), fderiv ℝ φ (π x.1, x.2) (π a, 0) = a := fun a => hC' a (by rw [LinearMap.mem_ker.1 a.2, map_zero])
      apply Subtype.ext
      rw [← h5 a, ← h5 b, show π a = π b from hab]
    · refine LinearMap.finrank_le_finrank_of_injective
        (f := LinearMap.codRestrict (LinearMap.ker (stateDeriv F x)) (fderiv ℝ φ (π x.1, x.2) ∘L .inl ℝ _ P : _ →L[ℝ] E).toLinearMap hker) fun a b hab => ?_
      have h5 : fderiv ℝ φ (π x.1, x.2) (a, 0) = fderiv ℝ φ (π x.1, x.2) (b, 0) := congrArg Subtype.val hab
      rw [← hB a, ← hB b, h5]
  have h4 := LinearMap.finrank_range_add_finrank_ker (stateDeriv F x)
  have h5 := LinearMap.finrank_range_add_finrank_ker (stateDeriv F x₀)
  omega

/-- **The chart of the solutions at constant rank.** Along `φ` the residual depends on the parameter only, and the derivative of `φ` in `k` runs
through the kernel of the full Jacobian. -/
theorem exists_chart {F : E × P → G} {x₀ : E × P} {Q : G →L[ℝ] G} (hF : ContDiffAt ℝ 1 F x₀) (h0 : F x₀ = 0) (hQ : IsReduction F x₀ Q)
    (hr : RankAlong F x₀ Q) {π : E →L[ℝ] LinearMap.ker (stateDeriv F x₀)} (hπ : ∀ k : LinearMap.ker (stateDeriv F x₀), π k = k)
    {U : Set (E × P)} (hU : U ∈ 𝓝 x₀) :
    ∃ (φ : LinearMap.ker (stateDeriv F x₀) × P → E) (ε : ℝ), 0 < ε ∧ φ (π x₀.1, x₀.2) = x₀.1 ∧
      (∀ k ∈ ball (π x₀.1) ε, ∀ θ ∈ ball x₀.2 ε, ContDiffAt ℝ 1 φ (k, θ) ∧ (φ (k, θ), θ) ∈ U ∧ Q (F (φ (k, θ), θ)) = 0 ∧
        F (φ (k, θ), θ) = F (φ (π x₀.1, θ), θ) ∧
        (∀ w, stateDeriv F (φ (k, θ), θ) (fderiv ℝ φ (k, θ) (w, 0)) = 0) ∧
        ∀ u, stateDeriv F (φ (k, θ), θ) u = 0 → fderiv ℝ φ (k, θ) (π u, 0) = u) ∧
      ∀ᶠ x in 𝓝 x₀, π x.1 ∈ ball (π x₀.1) ε ∧ x.2 ∈ ball x₀.2 ε ∧ (F x = 0 → φ (π x.1, x.2) = x.1) := by
  have hd : ∀ᶠ x in 𝓝 x₀, DifferentiableAt ℝ F x := (hF.eventually (by simp)).mono fun x hx => hx.differentiableAt one_ne_zero
  obtain ⟨φ, ε, hε, hb, hφ, hN⟩ := exists_slice hF h0 hQ hπ (inter_mem hU (hr.and hd))
  have hker : ∀ k ∈ ball (π x₀.1) ε, ∀ θ ∈ ball x₀.2 ε, ∀ w, stateDeriv F (φ (k, θ), θ) (fderiv ℝ φ (k, θ) (w, 0)) = 0 := fun k hk θ hθ w => by
    obtain ⟨-, ⟨-, hrx, -⟩, hQx, hA, -, hC⟩ := hφ k hk θ hθ
    set x := (φ (k, θ), θ)
    have h1 : LinearMap.ker (stateDeriv F x) ≤ LinearMap.ker ((Q : G →ₗ[ℝ] G) ∘ₗ stateDeriv F x) := LinearMap.ker_le_ker_comp _ _
    have h2 : finrank ℝ (LinearMap.ker ((Q : G →ₗ[ℝ] G) ∘ₗ stateDeriv F x)) ≤ finrank ℝ (LinearMap.ker (stateDeriv F x)) := by
      have h3 : finrank ℝ (LinearMap.ker ((Q : G →ₗ[ℝ] G) ∘ₗ stateDeriv F x)) ≤ finrank ℝ (LinearMap.ker (stateDeriv F x₀)) := by
        refine LinearMap.finrank_le_finrank_of_injective (f := (π : E →ₗ[ℝ] _) ∘ₗ (LinearMap.ker ((Q : G →ₗ[ℝ] G) ∘ₗ stateDeriv F x)).subtype) fun a b hab => ?_
        have h5 : ∀ a : LinearMap.ker ((Q : G →ₗ[ℝ] G) ∘ₗ stateDeriv F x), fderiv ℝ φ (k, θ) (π a, 0) = a := fun a => hC a a.2
        apply Subtype.ext
        rw [← h5 a, ← h5 b, show π a = π b from hab]
      have h4 := LinearMap.finrank_range_add_finrank_ker (stateDeriv F x)
      have h5 := LinearMap.finrank_range_add_finrank_ker (stateDeriv F x₀)
      have h6 := hrx hQx
      omega
    have h3 : fderiv ℝ φ (k, θ) (w, 0) ∈ LinearMap.ker ((Q : G →ₗ[ℝ] G) ∘ₗ stateDeriv F x) := hA w
    rw [← Submodule.eq_of_le_of_finrank_le h1 h2] at h3
    exact h3
  refine ⟨φ, ε, hε, hb, fun k hk θ hθ => ?_, hN.mono fun x hx => ⟨hx.1, hx.2.1, fun h => hx.2.2 (by rw [h, map_zero])⟩⟩
  obtain ⟨h1, h2, h3, -, -, h6⟩ := hφ k hk θ hθ
  refine ⟨h1, h2.1, h3, ?_, hker k hk θ hθ, fun u hu => h6 u (by rw [hu, map_zero])⟩
  refine eq_of_hasFDerivAt_zero (f := fun k => F (φ (k, θ), θ)) (fun k hk => ?_) hk (mem_ball_self hε)
  obtain ⟨hC, ⟨-, -, hdx⟩, -⟩ := hφ k hk θ hθ
  have h7 : HasFDerivAt (fun k => F (φ (k, θ), θ)) (fderiv ℝ F (φ (k, θ), θ) ∘L (fderiv ℝ φ (k, θ) ∘L .inl ℝ _ P).prod 0) k :=
    HasFDerivAt.comp (g := F) (f := fun k => (φ (k, θ), θ)) k hdx.hasFDerivAt
      ((((hC.differentiableAt one_ne_zero).hasFDerivAt).comp k (hasFDerivAt_prodMk_left _ _)).prodMk (hasFDerivAt_const _ _))
  exact h7.congr_fderiv (ContinuousLinearMap.ext fun w => hker k hk θ hθ w)

omit [FiniteDimensional ℝ E] [CompleteSpace P] in
/-- The derivative of the observable along a fibre of the chart. -/
theorem hasFDerivAt_along {K : Type*} [NormedAddCommGroup K] [NormedSpace ℝ K] {φ : K × P → E} {L : E × P → Y} {k : K} {θ : P}
    (hφ : ContDiffAt ℝ 1 φ (k, θ)) (hL : DifferentiableAt ℝ L (φ (k, θ), θ)) :
    HasFDerivAt (fun k => L (φ (k, θ), θ)) (fderiv ℝ L (φ (k, θ), θ) ∘L (fderiv ℝ φ (k, θ) ∘L .inl ℝ K P).prod 0) k :=
  HasFDerivAt.comp (g := L) (f := fun k => (φ (k, θ), θ)) k hL.hasFDerivAt
    ((((hφ.differentiableAt one_ne_zero).hasFDerivAt).comp k (hasFDerivAt_prodMk_left _ _)).prodMk (hasFDerivAt_const _ _))

/-- **Invariance along the fibres.** At constant rank, the observable has one value for all solutions near `x₀` with the same parameter exactly if its
derivative vanishes on the kernel at **every** solution near `x₀`. -/
theorem invariant_iff {F : E × P → G} {x₀ : E × P} {Q : G →L[ℝ] G} (hF : ContDiffAt ℝ 1 F x₀) (h0 : F x₀ = 0) (hQ : IsReduction F x₀ Q)
    (hr : RankAlong F x₀ Q) {L : E × P → Y} (hL : ContDiffAt ℝ 1 L x₀) :
    (∃ N ∈ 𝓝 x₀, ∀ x ∈ N, ∀ x' ∈ N, x.2 = x'.2 → F x = 0 → F x' = 0 → L x = L x') ↔
      ∀ᶠ x in 𝓝 x₀, F x = 0 → LinearMap.ker (stateDeriv F x) ≤ LinearMap.ker (stateDeriv L x) := by
  obtain ⟨π, hπ⟩ := exists_kernel_projection (stateDeriv F x₀)
  have hd : ∀ᶠ x in 𝓝 x₀, DifferentiableAt ℝ L x := (hL.eventually (by simp)).mono fun x hx => hx.differentiableAt one_ne_zero
  constructor
  · rintro ⟨N, hN, hinv⟩
    obtain ⟨φ, ε, hε, -, hφ, hx⟩ := exists_chart hF h0 hQ hr hπ (inter_mem hN hd)
    filter_upwards [hx] with x hx hFx u hu
    obtain ⟨hk, hθ, hx⟩ := hx
    have hx1 := hx hFx
    obtain ⟨hC, ⟨hxN, hdx⟩, -, hc, -, hB⟩ := hφ _ hk _ hθ
    rw [hx1] at hxN hB hc
    have h1 := hasFDerivAt_along hC hdx
    have h2 : (fun k => L (φ (k, x.2), x.2)) =ᶠ[𝓝 (π x.1)] fun _ => L x := by
      filter_upwards [isOpen_ball.mem_nhds hk] with k hk'
      obtain ⟨-, ⟨h3, -⟩, -, h4, -⟩ := hφ k hk' _ hθ
      exact hinv _ h3 _ hxN rfl (by rw [h4, ← hc]; exact hFx) hFx
    have h3 := congrArg (fun l : _ →L[ℝ] Y => l (π u)) (h1.unique ((hasFDerivAt_const (L x) _).congr_of_eventuallyEq h2))
    have h4 : fderiv ℝ L (φ (π x.1, x.2), x.2) (fderiv ℝ φ (π x.1, x.2) (π u, 0), 0) = 0 := h3
    rw [hx1, hB u hu] at h4
    exact h4
  · intro hk
    obtain ⟨φ, ε, hε, -, hφ, hx⟩ := exists_chart hF h0 hQ hr hπ (inter_mem hk hd)
    refine ⟨_, hx, ?_⟩
    rintro ⟨h, θ⟩ ⟨h1, h2, h3⟩ ⟨h', θ'⟩ ⟨h1', -, h3'⟩ rfl hFx hFx'
    have hzero : ∀ k ∈ ball (π x₀.1) ε, F (φ (k, θ), θ) = 0 := fun k hk' => by
      rw [(hφ k hk' θ h2).2.2.2.1, ← (hφ _ h1 θ h2).2.2.2.1, h3 hFx]; exact hFx
    have h4 := eq_of_hasFDerivAt_zero (f := fun k => L (φ (k, θ), θ)) (fun k hk' => by
      obtain ⟨hC, ⟨hker, hdx⟩, -, -, hA, -⟩ := hφ k hk' θ h2
      exact (hasFDerivAt_along hC hdx).congr_fderiv (ContinuousLinearMap.ext fun w => hker (hzero k hk') (hA w))) h1 h1'
    simp only at h4
    rw [h3 hFx, h3' hFx'] at h4
    exact h4

/-- **Which parameters keep a solution.** There are functions `c` and `h`, `C¹` near the parameter, with `h` through `x₀`: near `x₀` a parameter with
`c θ = 0` has the solution `h θ`, and one with `c θ ≠ 0` has none. The derivative of `c` vanishes exactly on the compatible perturbations. -/
theorem exists_solutions {F : E × P → G} {x₀ : E × P} {Q : G →L[ℝ] G} (hF : ContDiffAt ℝ 1 F x₀) (h0 : F x₀ = 0) (hQ : IsReduction F x₀ Q)
    (hr : RankAlong F x₀ Q) :
    ∃ (c : P → G) (h : P → E), ContDiffAt ℝ 1 c x₀.2 ∧ ContDiffAt ℝ 1 h x₀.2 ∧ c x₀.2 = 0 ∧ h x₀.2 = x₀.1 ∧ (∀ᶠ θ in 𝓝 x₀.2, F (h θ, θ) = c θ) ∧
      (∀ᶠ θ in 𝓝 x₀.2, Q (c θ) = 0) ∧ (∀ᶠ x in 𝓝 x₀, F x = 0 → c x.2 = 0) ∧
      ∀ v, fderiv ℝ c x₀.2 v = 0 ↔ v ∈ compatible (stateDeriv F x₀) (paramDeriv F x₀) := by
  obtain ⟨π, hπ⟩ := exists_kernel_projection (stateDeriv F x₀)
  obtain ⟨φ, ε, hε, hb, hφ, hx⟩ := exists_chart hF h0 hQ hr hπ univ_mem
  have hθ : ∀ᶠ θ in 𝓝 x₀.2, θ ∈ ball x₀.2 ε := ball_mem_nhds _ hε
  have hk := mem_ball_self (x := π x₀.1) hε
  have hh : ContDiffAt ℝ 1 (fun θ => φ (π x₀.1, θ)) x₀.2 :=
    (hφ _ hk _ (mem_ball_self hε)).1.comp x₀.2 (contDiffAt_const.prodMk contDiffAt_id)
  have hp : ContDiffAt ℝ 1 (fun θ => (φ (π x₀.1, θ), θ)) x₀.2 := hh.prodMk contDiffAt_id
  have hc : ContDiffAt ℝ 1 (fun θ => F (φ (π x₀.1, θ), θ)) x₀.2 :=
    ContDiffAt.comp (g := F) (f := fun θ => (φ (π x₀.1, θ), θ)) x₀.2 (by rw [hb]; exact hF) hp
  have hQc : ∀ᶠ θ in 𝓝 x₀.2, Q (F (φ (π x₀.1, θ), θ)) = 0 := hθ.mono fun θ h => (hφ _ hk θ h).2.2.1
  refine ⟨fun θ => F (φ (π x₀.1, θ), θ), fun θ => φ (π x₀.1, θ), hc, hh, by simp only [hb]; exact h0, hb, .of_forall fun _ => rfl, hQc, ?_, fun v => ?_⟩
  · filter_upwards [hx] with x hx hFx
    rw [← (hφ _ hx.1 _ hx.2.1).2.2.2.1, hx.2.2 hFx]; exact hFx
  · set u := fderiv ℝ (fun θ => φ (π x₀.1, θ)) x₀.2 v
    have h1 : HasFDerivAt (fun θ => F (φ (π x₀.1, θ), θ))
        (fderiv ℝ F x₀ ∘L (fderiv ℝ (fun θ => φ (π x₀.1, θ)) x₀.2).prod (.id ℝ P)) x₀.2 :=
      HasFDerivAt.comp (g := F) (f := fun θ => (φ (π x₀.1, θ), θ)) x₀.2 (by rw [hb]; exact (hF.differentiableAt one_ne_zero).hasFDerivAt)
        ((hh.differentiableAt one_ne_zero).hasFDerivAt.prodMk (hasFDerivAt_id _))
    have h2 : fderiv ℝ (fun θ => F (φ (π x₀.1, θ), θ)) x₀.2 v = stateDeriv F x₀ u + paramDeriv F x₀ v := by
      rw [h1.fderiv, stateDeriv_add_paramDeriv]; rfl
    rw [h2]
    constructor
    · exact fun h => mem_compatible_iff.2 ⟨u, h⟩
    · rintro ⟨w, hw⟩
      have h3 : Q (stateDeriv F x₀ u + paramDeriv F x₀ v) = 0 := by
        rw [← h2]
        exact congrArg (fun l : P →L[ℝ] G => l v) ((Q.hasFDerivAt.comp x₀.2 (hc.differentiableAt one_ne_zero).hasFDerivAt).unique
          ((hasFDerivAt_const (0 : G) _).congr_of_eventuallyEq hQc))
      rw [← hw, ← map_add, hQ.2] at h3
      rw [← hw, ← map_add]
      exact h3

/-- **Every perturbation is allowed** if the reduced equations imply the others: the solution continues for all parameters near by. -/
theorem exists_solutions_of_reduced {F : E × P → G} {x₀ : E × P} {Q : G →L[ℝ] G} (hF : ContDiffAt ℝ 1 F x₀) (h0 : F x₀ = 0)
    (hQ : IsReduction F x₀ Q) (h : ∀ᶠ x in 𝓝 x₀, Q (F x) = 0 → F x = 0) :
    (∃ s : P → E, ContDiffAt ℝ 1 s x₀.2 ∧ s x₀.2 = x₀.1 ∧ ∀ᶠ θ in 𝓝 x₀.2, F (s θ, θ) = 0) ∧
      compatible (stateDeriv F x₀) (paramDeriv F x₀) = ⊤ := by
  obtain ⟨c, s, -, hs, -, hb, hc, hQc, -, hv⟩ := exists_solutions hF h0 hQ (.of_reduced hF h0 hQ h)
  have h1 : ContinuousAt (fun θ => (s θ, θ)) x₀.2 := hs.continuousAt.prodMk continuousAt_id
  have h2 : ∀ᶠ θ in 𝓝 x₀.2, F (s θ, θ) = 0 := by
    filter_upwards [hc, hQc, h1.eventually (show ∀ᶠ x in 𝓝 (s x₀.2, x₀.2), _ by rw [hb]; exact h)] with θ h3 h4 h5
    exact h5 (by rw [h3]; exact h4)
  refine ⟨⟨s, hs, hb, h2⟩, eq_top_iff.2 fun v _ => (hv v).1 ?_⟩
  have h3 : c =ᶠ[𝓝 x₀.2] fun _ => 0 := by filter_upwards [hc, h2] with θ h4 h5; rw [← h4, h5]
  rw [h3.fderiv_eq]; simp

omit [FiniteDimensional ℝ E] [CompleteSpace P] in
/-- The derivative along a family `h` of states. -/
theorem fderiv_along_family {f : E × P → Y} {h : P → E} {x₀ : E × P} (hh : ContDiffAt ℝ 1 h x₀.2) (hb : h x₀.2 = x₀.1) (hf : DifferentiableAt ℝ f x₀)
    (v : P) : fderiv ℝ (fun θ => f (h θ, θ)) x₀.2 v = stateDeriv f x₀ (fderiv ℝ h x₀.2 v) + paramDeriv f x₀ v := by
  have h2 : HasFDerivAt (fun θ => f (h θ, θ)) (fderiv ℝ f x₀ ∘L (fderiv ℝ h x₀.2).prod (.id ℝ P)) x₀.2 :=
    HasFDerivAt.comp (g := f) (f := fun θ => (h θ, θ)) x₀.2 (by rw [hb]; exact hf.hasFDerivAt)
      ((hh.differentiableAt one_ne_zero).hasFDerivAt.prodMk (hasFDerivAt_id _))
  rw [h2.fderiv, stateDeriv_add_paramDeriv]; rfl

/-- **The derivative of the observable at constant rank.** If its derivative vanishes on the kernel at every solution near `x₀`, there is one function `ℓ`
of the parameter, `C¹` near it, whose value is that of the observable at every solution near `x₀`. In a compatible direction `v` its derivative is
the linearised change, for every tangent `u`. -/
theorem exists_observable {F : E × P → G} {x₀ : E × P} {Q : G →L[ℝ] G} (hF : ContDiffAt ℝ 1 F x₀) (h0 : F x₀ = 0) (hQ : IsReduction F x₀ Q)
    (hr : RankAlong F x₀ Q) {L : E × P → Y} (hL : ContDiffAt ℝ 1 L x₀)
    (hk : ∀ᶠ x in 𝓝 x₀, F x = 0 → LinearMap.ker (stateDeriv F x) ≤ LinearMap.ker (stateDeriv L x)) :
    ∃ ℓ : P → Y, ContDiffAt ℝ 1 ℓ x₀.2 ∧ (∀ᶠ x in 𝓝 x₀, F x = 0 → L x = ℓ x.2) ∧
      ∀ u v, stateDeriv F x₀ u + paramDeriv F x₀ v = 0 → fderiv ℝ ℓ x₀.2 v = stateDeriv L x₀ u + paramDeriv L x₀ v := by
  obtain ⟨N, hN, hinv⟩ := (invariant_iff hF h0 hQ hr hL).2 hk
  obtain ⟨c, h, -, hh, hc0, hb, hc, -, hz, hv⟩ := exists_solutions hF h0 hQ hr
  have hp : ContDiffAt ℝ 1 (fun θ => (h θ, θ)) x₀.2 := hh.prodMk contDiffAt_id
  refine ⟨fun θ => L (h θ, θ), ContDiffAt.comp (g := L) (f := fun θ => (h θ, θ)) x₀.2 (by rw [hb]; exact hL) hp, ?_, fun u v huv => ?_⟩
  · have h1 : ∀ᶠ x in 𝓝 x₀, (h x.2, x.2) ∈ N ∧ F (h x.2, x.2) = c x.2 :=
      continuousAt_snd.eventually ((hp.continuousAt.eventually (show N ∈ 𝓝 (h x₀.2, x₀.2) by rw [hb]; exact hN)).and hc)
    filter_upwards [hN, h1, hz] with x hx h1 hz hFx
    exact hinv x hx _ h1.1 rfl hFx (by rw [h1.2, hz hFx])
  · set w := fderiv ℝ h x₀.2 v
    have h2 : stateDeriv F x₀ w + paramDeriv F x₀ v = 0 := by
      have h3 : (fun θ => F (h θ, θ)) =ᶠ[𝓝 x₀.2] c := hc
      rw [← fderiv_along_family hh hb (hF.differentiableAt one_ne_zero), h3.fderiv_eq]
      exact (hv v).2 (mem_compatible_iff.2 ⟨u, huv⟩)
    rw [fderiv_along_family hh hb (hL.differentiableAt one_ne_zero)]
    exact (change_const_iff huv).2 (hk.self_of_nhds h0) w h2

end Nonlinear

/-! ### A symmetry gives constant rank -/

section Symmetry

variable {E P : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [NormedAddCommGroup P] [NormedSpace ℝ P]
  {J : Type*} [Fintype J]

/-- **The critical points of an energy with known generators.** Near `x₀` the residual is orthogonal to the directions `A j h`, as the gradient of an
invariant energy is, for **all** parameters near by. The Hessian at `x₀` is symmetric and its kernel is spanned by these directions. Then the equations
across the orbit imply the others. -/
theorem reduced_of_generators {F : E × P → E} {x₀ : E × P} {A : J → E →L[ℝ] E} (hA : ∀ᶠ x in 𝓝 x₀, ∀ j, ⟪F x, A j x.1⟫_ℝ = 0)
    (hs : ∀ u v, ⟪stateDeriv F x₀ u, v⟫_ℝ = ⟪u, stateDeriv F x₀ v⟫_ℝ) (hker : LinearMap.ker (stateDeriv F x₀) = SymmetricImplicit.tangent A x₀.1) :
    IsReduction F x₀ (SymmetricImplicit.tangent A x₀.1)ᗮ.starProjection ∧
      ∀ᶠ x in 𝓝 x₀, (SymmetricImplicit.tangent A x₀.1)ᗮ.starProjection (F x) = 0 → F x = 0 := by
  set T := SymmetricImplicit.tangent A x₀.1
  have h1 : (LinearMap.range (stateDeriv F x₀))ᗮ = T := by
    rw [← hker]
    ext w
    rw [Submodule.mem_orthogonal, LinearMap.mem_ker]
    constructor
    · intro h
      have := h _ ⟨stateDeriv F x₀ w, rfl⟩
      rwa [hs, inner_self_eq_zero] at this
    · rintro h _ ⟨u, rfl⟩
      rw [hs, h, inner_zero_right]
  have h2 : Tᗮ = LinearMap.range (stateDeriv F x₀) := by rw [← h1, Submodule.orthogonal_orthogonal]
  refine ⟨⟨fun y => ?_, fun u => ?_⟩, ?_⟩
  · rw [← h2]; exact Submodule.starProjection_apply_mem _ _
  · exact Submodule.starProjection_eq_self_iff.2 (by rw [h2]; exact ⟨u, rfl⟩)
  · filter_upwards [hA, continuousAt_fst.eventually (SymmetricImplicit.eventually_separates A x₀.1)] with x hx h3 h4
    rw [Submodule.starProjection_apply_eq_zero_iff, Submodule.orthogonal_orthogonal] at h4
    exact h3 _ h4 hx

end Symmetry

/-! ### What goes wrong without the hypotheses -/

section Examples

theorem hasFDerivAt_quartic (x : ℝ × ℝ) : HasFDerivAt (fun x : ℝ × ℝ => x.1 ^ 4 - x.2 ^ 2)
    ((4 * x.1 ^ 3) • ContinuousLinearMap.fst ℝ ℝ ℝ - (2 * x.2) • ContinuousLinearMap.snd ℝ ℝ ℝ) x := by
  have h1 := (hasFDerivAt_fst (𝕜 := ℝ) (p := x)).pow 4
  have h2 := (hasFDerivAt_snd (𝕜 := ℝ) (p := x)).pow 2
  exact (h1.sub h2).congr_fderiv (by ext <;> simp)

theorem hasFDerivAt_fst_sq (x : ℝ × ℝ) : HasFDerivAt (fun x : ℝ × ℝ => x.1 ^ 2) ((2 * x.1) • ContinuousLinearMap.fst ℝ ℝ ℝ) x :=
  ((hasFDerivAt_fst (𝕜 := ℝ) (p := x)).pow 2).congr_fderiv (by ext <;> simp)

/-- **The rank changes: every linear test passes and there is no derivative.** For `F = h⁴ - θ²` and the observable `h²`: every parameter has a solution;
at every solution all perturbations are compatible and the observable vanishes on the kernel; its value is the same at all solutions. That value is
`|θ|`. At `0` the linearised change is `0`. -/
theorem quartic_fold :
    (∀ θ : ℝ, ∃ h : ℝ, h ^ 4 - θ ^ 2 = 0) ∧
    (∀ x : ℝ × ℝ, x.1 ^ 4 - x.2 ^ 2 = 0 →
      compatible (stateDeriv (fun x : ℝ × ℝ => x.1 ^ 4 - x.2 ^ 2) x) (paramDeriv (fun x : ℝ × ℝ => x.1 ^ 4 - x.2 ^ 2) x) = ⊤ ∧
      LinearMap.ker (stateDeriv (fun x : ℝ × ℝ => x.1 ^ 4 - x.2 ^ 2) x) ≤ LinearMap.ker (stateDeriv (fun x : ℝ × ℝ => x.1 ^ 2) x) ∧ x.1 ^ 2 = |x.2|) ∧
    fderiv ℝ (fun x : ℝ × ℝ => x.1 ^ 2) 0 = 0 ∧
    ∀ ℓ : ℝ → ℝ, (∀ᶠ x in 𝓝 (0 : ℝ × ℝ), x.1 ^ 4 - x.2 ^ 2 = 0 → x.1 ^ 2 = ℓ x.2) → ¬DifferentiableAt ℝ ℓ 0 := by
  have hval : ∀ x : ℝ × ℝ, x.1 ^ 4 - x.2 ^ 2 = 0 → x.1 ^ 2 = |x.2| := fun x hx => by
    rw [← abs_of_nonneg (sq_nonneg x.1), ← sq_eq_sq_iff_abs_eq_abs]; linarith [hx, show (x.1 ^ 2) ^ 2 = x.1 ^ 4 by ring]
  have hsol : ∀ θ : ℝ, √|θ| ^ 4 - θ ^ 2 = 0 := fun θ => by
    rw [show √|θ| ^ 4 = (√|θ| ^ 2) ^ 2 by ring, Real.sq_sqrt (abs_nonneg _), sq_abs, sub_self]
  refine ⟨fun θ => ⟨_, hsol θ⟩, fun x hx => ⟨?_, ?_, hval x hx⟩, by rw [(hasFDerivAt_fst_sq 0).fderiv]; simp, fun ℓ hℓ hd => ?_⟩
  · refine eq_top_iff.2 fun v _ => mem_compatible_iff.2 ?_
    simp only [stateDeriv_add_paramDeriv, (hasFDerivAt_quartic x).fderiv]
    by_cases h : x.1 = 0
    · have h2 : x.2 = 0 := by simpa [h] using hx
      exact ⟨0, by simp [h, h2]⟩
    · refine ⟨2 * x.2 * v / (4 * x.1 ^ 3), ?_⟩
      have : 4 * x.1 ^ 3 ≠ 0 := by positivity
      simp only [sub_apply, smul_apply, ContinuousLinearMap.coe_fst', ContinuousLinearMap.coe_snd', smul_eq_mul]
      field_simp
      ring
  · intro u hu
    rw [LinearMap.mem_ker, stateDeriv_apply, (hasFDerivAt_quartic x).fderiv] at hu
    rw [LinearMap.mem_ker, stateDeriv_apply, (hasFDerivAt_fst_sq x).fderiv]
    simp only [sub_apply, smul_apply, ContinuousLinearMap.coe_fst', ContinuousLinearMap.coe_snd', smul_eq_mul,
      mul_zero, sub_zero, mul_eq_zero, pow_eq_zero_iff (three_ne_zero), OfNat.ofNat_ne_zero, false_or] at hu ⊢
    exact hu
  · have hc : ContinuousAt (fun θ : ℝ => ((√|θ|, θ) : ℝ × ℝ)) 0 := by fun_prop
    have h1 : ∀ᶠ θ in 𝓝 (0 : ℝ), |θ| = ℓ θ := by
      have h2 := hc.eventually (show ∀ᶠ x in 𝓝 ((√|(0 : ℝ)|, (0 : ℝ)) : ℝ × ℝ), _ by rw [abs_zero, Real.sqrt_zero]; exact hℓ)
      filter_upwards [h2] with θ hθ
      rw [← hval (√|θ|, θ) (hsol θ)]; exact hθ (hsol θ)
    exact not_differentiableAt_abs_zero (hd.congr_of_eventuallyEq h1)

/-- **Constant rank on the solutions only is not enough: a wrong derivative.** For `F = (h³ - θ)²` and the observable `h³`: every parameter has exactly
one solution, the derivative of `F` is `0` at each, and the observable is `θ`, with the derivative `1`. At `0` the linear test passes, and the
linearised change is `0`. -/
theorem cubed_square :
    (∀ θ : ℝ, ∃! h : ℝ, (h ^ 3 - θ) ^ 2 = 0) ∧
    (∀ x : ℝ × ℝ, (x.1 ^ 3 - x.2) ^ 2 = 0 → fderiv ℝ (fun x : ℝ × ℝ => (x.1 ^ 3 - x.2) ^ 2) x = 0 ∧ x.1 ^ 3 = x.2) ∧
    fderiv ℝ (fun x : ℝ × ℝ => x.1 ^ 3) 0 = 0 := by
  have h3 : Odd 3 := by decide
  have hsurj : ∀ θ : ℝ, ∃ h : ℝ, h ^ 3 = θ := fun θ => by
    obtain ⟨h, -, hh⟩ := intermediate_value_Icc (a := -(1 + |θ|)) (b := 1 + |θ|) (by linarith [abs_nonneg θ])
      (f := fun h : ℝ => h ^ 3) (by fun_prop) (show θ ∈ _ from ⟨by nlinarith [neg_abs_le θ, abs_nonneg θ, sq_nonneg |θ|, pow_nonneg (abs_nonneg θ) 3],
        by nlinarith [le_abs_self θ, abs_nonneg θ, sq_nonneg |θ|, pow_nonneg (abs_nonneg θ) 3]⟩)
    exact ⟨h, hh⟩
  refine ⟨fun θ => ?_, fun x hx => ?_, ?_⟩
  · obtain ⟨h, hh⟩ := hsurj θ
    refine ⟨h, by simp only [hh]; ring, fun h' hh' => h3.strictMono_pow.injective ?_⟩
    exact (sub_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 hh')).trans hh.symm
  · have h1 : x.1 ^ 3 - x.2 = 0 := pow_eq_zero_iff two_ne_zero |>.1 hx
    have h2 := (((hasFDerivAt_fst (𝕜 := ℝ) (p := x)).pow 3).sub (hasFDerivAt_snd (𝕜 := ℝ) (p := x))).pow 2
    refine ⟨?_, sub_eq_zero.1 h1⟩
    refine (h2.congr_fderiv (g' := 0) ?_).fderiv
    simp [h1]
  · have h2 := (hasFDerivAt_fst (𝕜 := ℝ) (p := (0 : ℝ × ℝ))).pow 3
    refine (h2.congr_fderiv (g' := 0) ?_).fderiv
    simp

/-- **The test at one solution is not enough.** For `F = h₁ - θ` on `h = (h₁, h₂)`, of rank 1 everywhere, the observable `h₁ + h₂²` vanishes on the kernel
at `0`, and it is not a function of the parameter near `0`. -/
theorem pointwise_only :
    (∀ x, finrank ℝ (LinearMap.range (stateDeriv (fun x : (ℝ × ℝ) × ℝ => x.1.1 - x.2) x)) = 1) ∧
    LinearMap.ker (stateDeriv (fun x : (ℝ × ℝ) × ℝ => x.1.1 - x.2) 0) ≤ LinearMap.ker (stateDeriv (fun x : (ℝ × ℝ) × ℝ => x.1.1 + x.1.2 ^ 2) 0) ∧
    ¬∃ ℓ : ℝ → ℝ, ∀ᶠ x in 𝓝 (0 : (ℝ × ℝ) × ℝ), x.1.1 - x.2 = 0 → x.1.1 + x.1.2 ^ 2 = ℓ x.2 := by
  have hF : ∀ (x : (ℝ × ℝ) × ℝ) (u : ℝ × ℝ), stateDeriv (fun x : (ℝ × ℝ) × ℝ => x.1.1 - x.2) x u = u.1 := fun x u => by
    have h1 : HasFDerivAt (fun x : (ℝ × ℝ) × ℝ => x.1.1 - x.2)
        (ContinuousLinearMap.fst ℝ ℝ ℝ ∘L .fst ℝ (ℝ × ℝ) ℝ - .snd ℝ (ℝ × ℝ) ℝ) x := (hasFDerivAt_fst.comp x hasFDerivAt_fst).sub hasFDerivAt_snd
    rw [stateDeriv_apply, h1.fderiv]; simp
  refine ⟨fun x => ?_, fun u hu => ?_, ?_⟩
  · rw [LinearMap.range_eq_top.2 fun y => ⟨(y, 0), hF x _⟩, finrank_top, finrank_self]
  · rw [LinearMap.mem_ker, hF] at hu
    have h1 : HasFDerivAt (fun x : (ℝ × ℝ) × ℝ => x.1.1 + x.1.2 ^ 2) (ContinuousLinearMap.fst ℝ ℝ ℝ ∘L .fst ℝ (ℝ × ℝ) ℝ) 0 := by
      have h2 := (hasFDerivAt_snd (𝕜 := ℝ).comp (0 : (ℝ × ℝ) × ℝ) hasFDerivAt_fst).pow 2
      exact ((hasFDerivAt_fst.comp (0 : (ℝ × ℝ) × ℝ) hasFDerivAt_fst).add h2).congr_fderiv (by simp)
    rw [LinearMap.mem_ker, stateDeriv_apply, h1.fderiv]
    exact hu
  · rintro ⟨ℓ, hℓ⟩
    have hc : ContinuousAt (fun t : ℝ => (((0, t), 0) : (ℝ × ℝ) × ℝ)) 0 := by fun_prop
    have h1 := hc.eventually (show ∀ᶠ x in 𝓝 (((0, 0), 0) : (ℝ × ℝ) × ℝ), _ from hℓ)
    obtain ⟨ε, hε, h2⟩ := Metric.eventually_nhds_iff_ball.1 h1
    have h3 := h2 0 (mem_ball_self hε) (by simp)
    have h4 := h2 (ε / 2) (by rw [mem_ball, dist_zero_right, Real.norm_of_nonneg (by positivity)]; linarith) (by simp)
    simp only at h3 h4
    rw [← h3] at h4
    nlinarith [h4]

/-- **Compatible to first order, and no solution.** `F = θ²` does not depend on the state. Its rank is 0 everywhere and every perturbation is
compatible at `θ = 0`, but no other parameter has a solution. -/
theorem compatible_not_solvable :
    (∀ x, stateDeriv (fun x : ℝ × ℝ => x.2 ^ 2) x = 0) ∧
    compatible (stateDeriv (fun x : ℝ × ℝ => x.2 ^ 2) 0) (paramDeriv (fun x : ℝ × ℝ => x.2 ^ 2) 0) = ⊤ ∧ ∀ x : ℝ × ℝ, x.2 ^ 2 = 0 ↔ x.2 = 0 := by
  have h1 : ∀ x : ℝ × ℝ, HasFDerivAt (fun x : ℝ × ℝ => x.2 ^ 2) ((2 * x.2) • ContinuousLinearMap.snd ℝ ℝ ℝ) x := fun x =>
    ((hasFDerivAt_snd (𝕜 := ℝ) (p := x)).pow 2).congr_fderiv (by ext <;> simp)
  refine ⟨fun x => LinearMap.ext fun u => ?_, eq_top_iff.2 fun v _ => mem_compatible_iff.2 ⟨0, ?_⟩, fun x => pow_eq_zero_iff two_ne_zero⟩
  · rw [stateDeriv_apply, (h1 x).fderiv]; simp
  · rw [stateDeriv_add_paramDeriv, (h1 0).fderiv]; simp

/-- The gradient of `¼(‖h‖² - 1)² + ε h₁` on the plane. -/
def tilted (x : (ℝ × ℝ) × ℝ) : ℝ × ℝ := ((x.1.1 ^ 2 + x.1.2 ^ 2 - 1) * x.1.1 + x.2, (x.1.1 ^ 2 + x.1.2 ^ 2 - 1) * x.1.2)

/-- `‖h‖²`. -/
def radiusSq (x : (ℝ × ℝ) × ℝ) : ℝ := x.1.1 ^ 2 + x.1.2 ^ 2

theorem fderiv_radiusSq (x : (ℝ × ℝ) × ℝ) (u : ℝ × ℝ) (v : ℝ) : fderiv ℝ radiusSq x (u, v) = 2 * (x.1.1 * u.1 + x.1.2 * u.2) := by
  have h1 := (hasFDerivAt_fst (𝕜 := ℝ).comp x hasFDerivAt_fst).pow 2
  have h2 := (hasFDerivAt_snd (𝕜 := ℝ).comp x hasFDerivAt_fst).pow 2
  have h3 : HasFDerivAt radiusSq _ x := h1.add h2
  rw [h3.fderiv]
  simp
  ring

theorem fderiv_tilted {x : (ℝ × ℝ) × ℝ} (hx : radiusSq x = 1) (u : ℝ × ℝ) (v : ℝ) :
    fderiv ℝ tilted x (u, v) = (2 * (x.1.1 * u.1 + x.1.2 * u.2) * x.1.1 + v, 2 * (x.1.1 * u.1 + x.1.2 * u.2) * x.1.2) := by
  have ha := hasFDerivAt_fst (𝕜 := ℝ).comp x hasFDerivAt_fst
  have hb := hasFDerivAt_snd (𝕜 := ℝ).comp x hasFDerivAt_fst
  have hr : HasFDerivAt radiusSq (fderiv ℝ radiusSq x) x := ((ha.pow 2).add (hb.pow 2)).differentiableAt.hasFDerivAt
  have h0 : radiusSq x - 1 = 0 := by rw [hx, sub_self]
  have h1 : HasFDerivAt tilted _ x := (((hr.sub_const 1).mul ha).add hasFDerivAt_snd).prodMk ((hr.sub_const 1).mul hb)
  rw [h1.fderiv]
  simp [h0, fderiv_radiusSq]
  constructor <;> ring

/-- **A perturbation that breaks the symmetry.** At `ε = 0` the solutions on the unit circle have one value of `‖h‖²`, and it vanishes on the kernel at
each. The tilt `ε h₁` is a compatible perturbation at `(1, 0)` and at `(-1, 0)`, where the linearised changes are `-v` and `v`. At
`(0, 1)` it is not compatible. -/
theorem tilted_circle :
    (∀ x, x.2 = 0 → radiusSq x = 1 → tilted x = 0 ∧ LinearMap.ker (stateDeriv tilted x) ≤ LinearMap.ker (stateDeriv radiusSq x)) ∧
    (∀ s : ℝ, s ^ 2 = 1 → compatible (stateDeriv tilted ((s, 0), 0)) (paramDeriv tilted ((s, 0), 0)) = ⊤ ∧
      ∀ u v, fderiv ℝ tilted ((s, 0), 0) (u, v) = 0 → fderiv ℝ radiusSq ((s, 0), 0) (u, v) = -s * v) ∧
    compatible (stateDeriv tilted ((0, 1), 0)) (paramDeriv tilted ((0, 1), 0)) = ⊥ := by
  refine ⟨fun x h0 hx => ⟨?_, fun u hu => ?_⟩, fun s hs => ⟨?_, fun u v h => ?_⟩, ?_⟩
  · have h1 : x.1.1 ^ 2 + x.1.2 ^ 2 - 1 = 0 := sub_eq_zero.2 hx
    simp [tilted, h1, h0]
  · rw [LinearMap.mem_ker, stateDeriv_apply, fderiv_tilted hx, Prod.mk_eq_zero] at hu
    rw [LinearMap.mem_ker, stateDeriv_apply, fderiv_radiusSq]
    have h1 : x.1.1 ^ 2 + x.1.2 ^ 2 = 1 := hx
    linear_combination x.1.1 * hu.1 + x.1.2 * hu.2 - 2 * (x.1.1 * u.1 + x.1.2 * u.2) * h1
  · refine eq_top_iff.2 fun v _ => mem_compatible_iff.2 ⟨(-v / 2, 0), ?_⟩
    rw [stateDeriv_add_paramDeriv, fderiv_tilted (by simp [radiusSq, hs])]
    ext
    · simp only [Prod.fst_zero]; linear_combination -v * hs
    · simp
  · rw [fderiv_tilted (by simp [radiusSq, hs]), Prod.mk_eq_zero] at h
    rw [fderiv_radiusSq]
    have h1 := h.1
    simp only at h1 ⊢
    linear_combination s * h1 - 2 * s * u.1 * hs
  · refine eq_bot_iff.2 fun v hv => ?_
    obtain ⟨u, hu⟩ := mem_compatible_iff.1 hv
    rw [stateDeriv_add_paramDeriv, fderiv_tilted (by simp [radiusSq]), Prod.mk_eq_zero] at hu
    simpa using hu.1

end Examples

end Lenticulum.ObservableDerivatives
