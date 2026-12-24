import Lenticulum.PersistenceUniform
import Lenticulum.ShiftInversion

/-!
# Universal approximation of answers

Vault note: `Universal Approximation for Implicit Diffusion Learners`, §4, Theorem 4. Julia:
`implicit_infer`, `field_nodes`, `implicit_energy` (`lib/VariationalDiffusion.jl/src`).

The density of one-hidden-layer networks in `Cᵐ` (Pinkus 1999, Theorem 4.1) is the hypothesis `PinkusDensity`
here. It is proved in `Pinkus.lean` (`pinkusDensity`), with the theorems of this file without the hypothesis.

The theorem is about expressiveness: parameters exist. It says nothing about training.
-/

open Metric Set Filter Topology
open scoped InnerProductSpace ContDiff

namespace Lenticulum

universe u

/-! ### Queries -/

/-- A query of a relation on `V`: compact data `P`, a free space `W` included in `V` by `L`, a clamped part
`a p`, an anchor `b p` with precision operator `D`, and an answer window `Y`. -/
structure Query (V : Type u) [NormedAddCommGroup V] [InnerProductSpace ℝ V] where
  P : Type u
  [topP : TopologicalSpace P]
  [compP : CompactSpace P]
  W : Type u
  [normW : NormedAddCommGroup W]
  [innerW : InnerProductSpace ℝ W]
  [finW : FiniteDimensional ℝ W]
  L : W →ₗᵢ[ℝ] V
  D : W →L[ℝ] W
  a : P → V
  b : P → W
  ha : Continuous a
  hb : Continuous b
  Y : Set W
  hY : IsCompact Y

attribute [instance] Query.topP Query.compP Query.normW Query.innerW Query.finW

namespace Query

variable {V : Type u} [NormedAddCommGroup V] [InnerProductSpace ℝ V] [FiniteDimensional ℝ V] (q : Query V)

/-- The full configuration of data `p` and free part `y`. -/
def point (p : q.P) (y : q.W) : V := q.a p + q.L y

/-- The inclusion as a continuous linear map. -/
noncomputable def incl : q.W →L[ℝ] V := q.L.toContinuousLinearMap

/-- The projection onto the free part. -/
noncomputable def proj : V →L[ℝ] q.W := ContinuousLinearMap.adjoint q.incl

/-- The residual `r_g(p, y) = g_F(z_C, y) + ρ² ⊙ (y - z₀)`. -/
noncomputable def residual (g : V → V) (p : q.P) (y : q.W) : q.W :=
  q.proj (g (q.point p y)) + q.D (y - q.b p)

/-- Its derivative in `y`. -/
noncomputable def residual' (g : V → V) (p : q.P) (y : q.W) : q.W →L[ℝ] q.W :=
  q.proj ∘L fderiv ℝ g (q.point p y) ∘L q.incl + q.D

/-- The answers in the window. -/
def Answer (g : V → V) (p : q.P) : Type u := {y : q.W // y ∈ q.Y ∧ q.residual g p y = 0}

/-- The note's regularity: (R1) at every answer the derivative is invertible with `λ_min(sym J) ≠ 0`; (R2) no
answer lies on the boundary of the window. -/
def Regular (g : V → V) : Prop := ∀ p, ∀ y ∈ q.Y, q.residual g p y = 0 →
  y ∈ interior q.Y ∧ (∃ J : q.W ≃L[ℝ] q.W, (J : q.W →L[ℝ] q.W) = q.residual' g p y) ∧
    (IsStable (q.residual' g p y) ∨ ∃ x, ⟪x, q.residual' g p y x⟫_ℝ < 0)

/-- For every query datum the answers of `g` and `g₁` are in a bijection that moves none by more than `η`
and preserves stability. -/
def AnswersMatch (g g₁ : V → V) (η : ℝ) : Prop :=
  ∀ p, ∃ e : q.Answer g p ≃ q.Answer g₁ p, ∀ y, dist (e y).1 y.1 ≤ η ∧
    (IsStable (q.residual' g p y.1) ↔ IsStable (q.residual' g₁ p (e y).1))

/-- The configurations the query looks at. -/
def window : Set V := (fun x : q.P × q.W => q.point x.1 x.2) '' (univ ×ˢ q.Y)

omit [FiniteDimensional ℝ V] in
theorem continuous_point : Continuous fun x : q.P × q.W => q.point x.1 x.2 :=
  (q.ha.comp continuous_fst).add (q.L.continuous.comp continuous_snd)

omit [FiniteDimensional ℝ V] in
theorem isCompact_window : IsCompact q.window := (isCompact_univ.prod q.hY).image q.continuous_point

omit [FiniteDimensional ℝ V] in
theorem norm_incl_le : ‖q.incl‖ ≤ 1 := q.L.norm_toContinuousLinearMap_le

theorem norm_proj_le : ‖q.proj‖ ≤ 1 := by
  rw [proj, LinearIsometryEquiv.norm_map]; exact q.norm_incl_le

theorem continuous_residual {g : V → V} (hg : Continuous g) :
    Continuous fun x : q.P × q.W => q.residual g x.1 x.2 :=
  (q.proj.continuous.comp (hg.comp q.continuous_point)).add
    (q.D.continuous.comp (continuous_snd.sub (q.hb.comp continuous_fst)))

theorem continuous_residual' {g : V → V} (hg : ContDiff ℝ 1 g) :
    Continuous fun x : q.P × q.W => q.residual' g x.1 x.2 := by
  have h : Continuous fun x : q.P × q.W => fderiv ℝ g (q.point x.1 x.2) :=
    (hg.continuous_fderiv one_ne_zero).comp q.continuous_point
  exact (continuous_const.clm_comp (h.clm_comp continuous_const)).add continuous_const

theorem hasFDerivAt_residual {g : V → V} (hg : ContDiff ℝ 1 g) (p : q.P) (y : q.W) :
    HasFDerivAt (q.residual g p) (q.residual' g p y) y := by
  have h1 : HasFDerivAt (fun y => q.point p y) q.incl y := q.incl.hasFDerivAt.const_add (q.a p)
  have h2 : HasFDerivAt g (fderiv ℝ g (q.point p y)) (q.point p y) :=
    (hg.differentiable one_ne_zero _).hasFDerivAt
  have h3 := q.proj.hasFDerivAt.comp y (h2.comp y h1)
  have h4 := q.D.hasFDerivAt.comp y ((hasFDerivAt_id y).sub_const (q.b p))
  exact h3.add h4

/-- One query: fields that are `C¹`-close on the window have matching answers. -/
theorem exists_close {g : V → V} (hg : ContDiff ℝ 1 g) (hr : q.Regular g) {η : ℝ} (hη : 0 < η) :
    ∃ β > 0, ∀ g₁ : V → V, ContDiff ℝ 1 g₁ →
      (∀ z ∈ q.window, ‖g₁ z - g z‖ ≤ β ∧ ‖fderiv ℝ g₁ z - fderiv ℝ g z‖ ≤ β) →
      q.AnswersMatch g g₁ η := by
  obtain ⟨μ, hμ, hc⟩ := exists_uniform_conditioned (r := q.residual g) (r' := q.residual' g) q.hY
    (q.continuous_residual hg.continuous).continuousOn (q.continuous_residual' hg).continuousOn
    (fun p y hy h0 => by
      obtain ⟨-, ⟨J, hJ⟩, hs⟩ := hr p y hy h0
      have := exists_conditioned J (by rw [hJ]; exact hs.imp id fun ⟨x, hx⟩ => ⟨x, by
        have : J x = q.residual' g p y x := by rw [← hJ]; rfl
        rw [this]; exact hx⟩)
      rwa [hJ] at this)
  obtain ⟨δ₀, hδ₀, h⟩ := persistence_of_answers (r := q.residual g) (r' := q.residual' g) hμ q.hY
    (q.continuous_residual hg.continuous).continuousOn (q.continuous_residual' hg).continuousOn
    (fun p y _ => q.hasFDerivAt_residual hg p y) hc (fun p y hy h0 => (hr p y hy h0).1)
  set δ := min δ₀ (μ * η / 2) with hδ
  have hδpos : 0 < δ := lt_min hδ₀ (by positivity)
  refine ⟨δ / 2, by positivity, fun g₁ hg₁ hclose p => ?_⟩
  have hb : ∀ p, ∀ y ∈ q.Y, ‖q.residual g₁ p y - q.residual g p y‖ +
      ‖q.residual' g₁ p y - q.residual' g p y‖ ≤ δ := by
    intro p y hy
    obtain ⟨h0, h1⟩ := hclose (q.point p y) ⟨(p, y), ⟨mem_univ _, hy⟩, rfl⟩
    have e0 : q.residual g₁ p y - q.residual g p y =
        q.proj (g₁ (q.point p y) - g (q.point p y)) := by simp [residual]
    have e1 : q.residual' g₁ p y - q.residual' g p y =
        q.proj ∘L (fderiv ℝ g₁ (q.point p y) - fderiv ℝ g (q.point p y)) ∘L q.incl := by
      ext x; simp [residual']
    have b0 : ‖q.residual g₁ p y - q.residual g p y‖ ≤ δ / 2 := by
      rw [e0]
      calc _ ≤ ‖q.proj‖ * _ := q.proj.le_opNorm _
        _ ≤ 1 * (δ / 2) := by gcongr; exact q.norm_proj_le
        _ = _ := one_mul _
    have b1 : ‖q.residual' g₁ p y - q.residual' g p y‖ ≤ δ / 2 := by
      rw [e1]
      calc _ ≤ ‖q.proj‖ * (‖fderiv ℝ g₁ (q.point p y) - fderiv ℝ g (q.point p y)‖ * ‖q.incl‖) :=
            (ContinuousLinearMap.opNorm_comp_le _ _).trans
              (by gcongr; exact ContinuousLinearMap.opNorm_comp_le _ _)
        _ ≤ 1 * (δ / 2 * 1) := by gcongr; exacts [q.norm_proj_le, q.norm_incl_le]
        _ = _ := by ring
    linarith
  obtain ⟨⟨e, he⟩, -⟩ := h δ (min_le_left _ _) (q.residual g₁) (q.residual' g₁)
    (fun p y _ => q.hasFDerivAt_residual hg₁ p y) hb p
  refine ⟨e, fun y => ⟨(he y).1.trans ?_, (he y).2⟩⟩
  rw [div_le_iff₀ hμ]
  linarith [min_le_right δ₀ (μ * η / 2)]

end Query

variable {V : Type u} [NormedAddCommGroup V] [InnerProductSpace ℝ V] [FiniteDimensional ℝ V]

/-- Finitely many queries at once. -/
theorem exists_close_queries {J : Type*} [Finite J] (q : J → Query V) {g : V → V} (hg : ContDiff ℝ 1 g)
    (hr : ∀ j, (q j).Regular g) {η : ℝ} (hη : 0 < η) :
    ∃ β > 0, ∀ g₁ : V → V, ContDiff ℝ 1 g₁ →
      (∀ z ∈ ⋃ j, (q j).window, ‖g₁ z - g z‖ ≤ β ∧ ‖fderiv ℝ g₁ z - fderiv ℝ g z‖ ≤ β) →
      ∀ j, (q j).AnswersMatch g g₁ η := by
  choose β hβ h using fun j => (q j).exists_close hg (hr j) hη
  obtain ⟨b, hb, hbj⟩ : ∃ b > 0, ∀ j, b ≤ β j := by
    rcases isEmpty_or_nonempty J with hJ | hJ
    · exact ⟨1, one_pos, fun j => hJ.elim j⟩
    · obtain ⟨j, hj⟩ := Finite.exists_min β
      exact ⟨β j, hβ j, hj⟩
  exact ⟨b, hb, fun g₁ hg₁ hc j => h j g₁ hg₁ fun z hz =>
    ⟨(hc z (mem_iUnion_of_mem j hz)).1.trans (hbj j), (hc z (mem_iUnion_of_mem j hz)).2.trans (hbj j)⟩⟩

/-! ### Networks -/

section Networks

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- One hidden layer with activation `s`: `x ↦ ∑ c_j s(w_j x + b_j)`. -/
def shallowNets (E : Type*) [NormedAddCommGroup E] [NormedSpace ℝ E] (s : ℝ → ℝ) : Set (E → ℝ) :=
  {N | ∃ (h : ℕ) (c b : Fin h → ℝ) (w : Fin h → E →L[ℝ] ℝ), N = fun x => ∑ j, c j * s (w j x + b j)}

/-- Density in `Cᵐ` on compact sets: all derivatives up to order `m` are approximated. -/
def DenseC (m : ℕ) (𝒩 : Set (E → ℝ)) : Prop :=
  ∀ f : E → ℝ, ContDiff ℝ m f → ∀ S : Set E, IsCompact S → ∀ β > 0,
    ∃ N ∈ 𝒩, ContDiff ℝ m N ∧ ∀ i ≤ m, ∀ x ∈ S, ‖iteratedFDeriv ℝ i (N - f) x‖ ≤ β

/-- **Pinkus 1999, Theorem 4.1, as a statement**: one hidden layer with a `Cᵐ` activation that is not a
polynomial is dense in `Cᵐ`. It is a hypothesis of the theorems below, and a theorem for finite-dimensional `E`
(`pinkusDensity`). Finite dimension is needed: on `ℓ²`, for `m = 2` and the compact set `{0}`, the second derivative
of a network vanishes in some direction, and that of `‖x‖²` is `2` in every direction. -/
def PinkusDensity (m : ℕ) (E : Type*) [NormedAddCommGroup E] [NormedSpace ℝ E] : Prop :=
  ∀ s : ℝ → ℝ, ContDiff ℝ m s → (¬ ∃ p : Polynomial ℝ, ∀ x, s x = p.eval x) → DenseC m (shallowNets E s)

end Networks

section Nodes

variable {K : Type*} [Fintype K] {T : Type*} [NormedAddCommGroup T] [NormedSpace ℝ T]
  {G : Type*} [NormedAddCommGroup G] [NormedSpace ℝ G]

/-- The network input of node `k`. -/
def nodeInput (α σ : K → ℝ) (e : K → V) (τ : K → T) (k : K) (z : V) : V × T :=
  (α k • z + σ k • e k, τ k)

omit [FiniteDimensional ℝ V] [Fintype K] in
theorem hasFDerivAt_nodeInput (α σ : K → ℝ) (e : K → V) (τ : K → T) (k : K) (z : V) :
    HasFDerivAt (nodeInput α σ e τ k) (α k • ContinuousLinearMap.inl ℝ V T) z := by
  have h : HasFDerivAt (fun z : V => α k • z + σ k • e k) (α k • ContinuousLinearMap.id ℝ V) z :=
    ((hasFDerivAt_id z).const_smul (α k)).add_const _
  refine (h.prodMk (hasFDerivAt_const (τ k) z)).congr_fderiv ?_
  ext x <;> simp

omit [FiniteDimensional ℝ V] [Fintype K] in
theorem contDiff_nodeInput (α σ : K → ℝ) (e : K → V) (τ : K → T) (k : K) {n : ℕ∞ω} :
    ContDiff ℝ n (nodeInput α σ e τ k) := by unfold nodeInput; fun_prop

omit [FiniteDimensional ℝ V] in
/-- A small network has a small node sum, in `C¹`. -/
theorem nodeSum_small (c α σ : K → ℝ) (e : K → V) (τ : K → T) {D : V × T → G} (hD : ContDiff ℝ 1 D)
    {β : ℝ} (hβ : 0 ≤ β) {z : V} (h : ∀ k, ‖D (nodeInput α σ e τ k z)‖ ≤ β ∧
      ‖fderiv ℝ D (nodeInput α σ e τ k z)‖ ≤ β) :
    ‖∑ k, c k • D (nodeInput α σ e τ k z)‖ ≤ β * ∑ k, |c k| * (1 + |α k|) ∧
      ‖fderiv ℝ (fun z => ∑ k, c k • D (nodeInput α σ e τ k z)) z‖ ≤ β * ∑ k, |c k| * (1 + |α k|) := by
  have hd : HasFDerivAt (fun z => ∑ k, c k • D (nodeInput α σ e τ k z))
      (∑ k, c k • (fderiv ℝ D (nodeInput α σ e τ k z) ∘L (α k • ContinuousLinearMap.inl ℝ V T))) z :=
    HasFDerivAt.fun_sum fun k _ => (((hD.differentiable one_ne_zero _).hasFDerivAt).comp z
      (hasFDerivAt_nodeInput α σ e τ k z)).const_smul (c k)
  rw [hd.fderiv, Finset.mul_sum]
  constructor
  · refine norm_sum_le_of_le _ fun k _ => ?_
    rw [norm_smul, Real.norm_eq_abs]
    calc |c k| * _ ≤ |c k| * β := by gcongr; exact (h k).1
      _ ≤ |c k| * β * (1 + |α k|) := le_mul_of_one_le_right (by positivity) (by simp)
      _ = _ := by ring
  · refine norm_sum_le_of_le _ fun k _ => ?_
    rw [norm_smul, Real.norm_eq_abs]
    have hi : ‖α k • ContinuousLinearMap.inl ℝ V T‖ ≤ |α k| := by
      refine ContinuousLinearMap.opNorm_le_bound _ (abs_nonneg _) fun x => ?_
      change ‖α k • ((x, 0) : V × T)‖ ≤ _
      rw [norm_smul, Real.norm_eq_abs, Prod.norm_mk, norm_zero, max_eq_left (norm_nonneg x)]
    calc |c k| * _ ≤ |c k| * (β * |α k|) := by
          gcongr
          exact (ContinuousLinearMap.opNorm_comp_le _ _).trans
            (mul_le_mul (h k).2 hi (norm_nonneg _) hβ)
      _ ≤ |c k| * (β * (1 + |α k|)) := by gcongr; linarith
      _ = _ := by ring

/-- The Riesz isomorphism of a real space, from functionals to vectors. -/
noncomputable def riesz (V : Type*) [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    [FiniteDimensional ℝ V] : (V →L[ℝ] ℝ) →L[ℝ] V :=
  LinearMap.mkContinuous
    { toFun := fun A => (InnerProductSpace.toDual ℝ V).symm A
      map_add' := fun A B => map_add _ A B
      map_smul' := fun a A => by simp } 1 fun A => by simp

/-- `∇_u E`, the gradient of an energy network in its first argument, as a linear image of `DE`. -/
noncomputable def partialGradL (V T : Type*) [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    [FiniteDimensional ℝ V] [NormedAddCommGroup T] [NormedSpace ℝ T] : (V × T →L[ℝ] ℝ) →L[ℝ] V :=
  riesz V ∘L
    (ContinuousLinearMap.compL ℝ V (V × T) ℝ).flip (ContinuousLinearMap.inl ℝ V T)

theorem norm_partialGradL_le (A : V × T →L[ℝ] ℝ) : ‖partialGradL V T A‖ ≤ ‖A‖ := by
  change ‖(InnerProductSpace.toDual ℝ V).symm (A ∘L ContinuousLinearMap.inl ℝ V T)‖ ≤ _
  rw [LinearIsometryEquiv.norm_map]
  exact (ContinuousLinearMap.opNorm_comp_le _ _).trans
    (mul_le_of_le_one_right (norm_nonneg _) (ContinuousLinearMap.norm_inl_le_one ℝ V T))

/-- The learner's energy `U(z) = ∑ c_k E(α_k z + σ_k ε_k, t_k) - ⟪ℓ, z⟫`. -/
noncomputable def nodeEnergy (c α σ : K → ℝ) (e : K → V) (τ : K → T) (l : V) (E : V × T → ℝ) (z : V) : ℝ :=
  ∑ k, c k * E (nodeInput α σ e τ k z) - ⟪l, z⟫_ℝ

/-- Its gradient is a node sum of `∇_u E`. -/
theorem gradient_nodeEnergy (c α σ : K → ℝ) (e : K → V) (τ : K → T) (l : V) {E : V × T → ℝ}
    (hE : ContDiff ℝ 2 E) (z : V) :
    gradient (nodeEnergy c α σ e τ l E) z =
      ∑ k, (c k * α k) • partialGradL V T (fderiv ℝ E (nodeInput α σ e τ k z)) - l := by
  refine HasGradientAt.gradient ?_
  rw [hasGradientAt_iff_hasFDerivAt]
  have hd := (HasFDerivAt.fun_sum fun k (_ : k ∈ Finset.univ) =>
    (((hE.differentiable two_ne_zero _).hasFDerivAt).comp z
      (hasFDerivAt_nodeInput α σ e τ k z)).const_mul (c k)).sub (innerSL ℝ l).hasFDerivAt
  refine hd.congr_fderiv ?_
  ext x
  have hp : ∀ A : V × T →L[ℝ] ℝ, ⟪partialGradL V T A, x⟫_ℝ = A (x, 0) := fun A => by
    change ⟪(InnerProductSpace.toDual ℝ V).symm (A ∘L ContinuousLinearMap.inl ℝ V T), x⟫_ℝ = _
    rw [InnerProductSpace.toDual_symm_apply]; simp
  simp [hp, mul_assoc]

theorem contDiff_partialGrad {E : V × T → ℝ} (hE : ContDiff ℝ 2 E) :
    ContDiff ℝ 1 fun x => partialGradL V T (fderiv ℝ E x) :=
  (partialGradL V T).contDiff.comp (hE.fderiv_right (by norm_num))

end Nodes

omit [FiniteDimensional ℝ V] in
/-- Two fields whose difference is a small node sum near `z` are `C¹`-close at `z`. -/
theorem close_of_eventuallyEq {f g d : V → V} {z : V} {β B M : ℝ} (hf : ContDiff ℝ 1 f)
    (hg : ContDiff ℝ 1 g) (h : ∀ᶠ z' in 𝓝 z, f z' - g z' = d z')
    (hd : ‖d z‖ ≤ B * M ∧ ‖fderiv ℝ d z‖ ≤ B * M) (hle : B * M ≤ β) :
    ‖f z - g z‖ ≤ β ∧ ‖fderiv ℝ f z - fderiv ℝ g z‖ ≤ β := by
  have h1 : fderiv ℝ f z - fderiv ℝ g z = fderiv ℝ d z := by
    rw [← fderiv_sub (hf.differentiable one_ne_zero _) (hg.differentiable one_ne_zero _)]
    exact Filter.EventuallyEq.fderiv_eq h
  rw [h.self_of_nhds, h1]
  exact ⟨hd.1.trans hle, hd.2.trans hle⟩

/-! ### The theorem -/

section Main

variable {K : Type*} [Fintype K] {T : Type*} [NormedAddCommGroup T] [NormedSpace ℝ T] [HasContDiffBump T]
  (c α σ : K → ℝ) (hc : ∀ k, 0 < c k) (e : K → V) (τ : K → T) (k₀ : K) (hα : α k₀ ≠ 0)
  (hlevel : ∀ k, τ k = τ k₀ → α k = α k₀ ∧ σ k = σ k₀)
  {J : Type*} [Finite J] (q : J → Query V) {η : ℝ} (hη : 0 < η)

omit [HasContDiffBump T] in
/-- **The approximation step for a target that is realised**: if the node energy of some `C²` function is `Ψ` near a compact set, that of some network has its
gradient within `β` of the gradient of `Ψ` there, and so has the derivative of the gradient. The weights and the schedule are arbitrary. -/
theorem exists_energy_close_of_realisation {𝒩 : Set (V × T → ℝ)} (h𝒩 : DenseC 2 𝒩) (l : V) {Ψ : V → ℝ} (hΨ : ContDiff ℝ 2 Ψ) {C : Set V}
    (hCc : IsCompact C) {E : V × T → ℝ} (hE : ContDiff ℝ 2 E) (hreal : ∀ᶠ z in 𝓝ˢ C, nodeEnergy c α σ e τ l E z = Ψ z) {β : ℝ} (hβ : 0 < β) :
    ∃ N ∈ 𝒩, ContDiff ℝ 2 N ∧ ContDiff ℝ 1 (gradient (nodeEnergy c α σ e τ l N)) ∧
      ∀ z ∈ C, ‖gradient (nodeEnergy c α σ e τ l N) z - gradient Ψ z‖ ≤ β ∧
        ‖fderiv ℝ (gradient (nodeEnergy c α σ e τ l N)) z - fderiv ℝ (gradient Ψ) z‖ ≤ β := by
  have hgrad : ContDiff ℝ 1 (gradient Ψ) :=
    (InnerProductSpace.toDual ℝ V).symm.contDiff.comp (hΨ.fderiv_right (by norm_num))
  set M := ∑ k, |c k * α k| * (1 + |α k|) with hM
  have hM0 : 0 ≤ M := Finset.sum_nonneg fun k _ => by positivity
  set S := ⋃ k, nodeInput α σ e τ k '' C with hS
  have hSc : IsCompact S := isCompact_iUnion fun k =>
    hCc.image (contDiff_nodeInput α σ e τ k (n := 0)).continuous
  obtain ⟨N, hN, hNc, hNd⟩ := h𝒩 E hE S hSc (β / (M + 1)) (by positivity)
  have hNc' : ContDiff ℝ 2 N := hNc
  have hE' : ContDiff ℝ 2 E := hE
  have hcd : ContDiff ℝ 1 (gradient (nodeEnergy c α σ e τ l N)) := by
    have : gradient (nodeEnergy c α σ e τ l N) = fun z =>
        ∑ k, (c k * α k) • partialGradL V T (fderiv ℝ N (nodeInput α σ e τ k z)) - l :=
      funext fun z => gradient_nodeEnergy c α σ e τ l hNc' z
    rw [this]
    exact (ContDiff.sum fun k _ => ((contDiff_partialGrad hNc').comp
      (contDiff_nodeInput α σ e τ k)).const_smul _).sub contDiff_const
  refine ⟨N, hN, hNc', hcd, fun z hz => ?_⟩
  · -- near `z` the target is the learner of `E`, so the difference is the node sum of `∇_u (N - E)`
    set D : V × T → V := fun x => partialGradL V T (fderiv ℝ (N - E) x) with hD
    have hDc : ContDiff ℝ 1 D := contDiff_partialGrad (hNc'.sub hE')
    have hev : ∀ᶠ z' in 𝓝 z, gradient (nodeEnergy c α σ e τ l N) z' - gradient Ψ z' =
        ∑ k, (c k * α k) • D (nodeInput α σ e τ k z') := by
      have h1 : ∀ᶠ z' in 𝓝 z, nodeEnergy c α σ e τ l E z' = Ψ z' :=
        (Filter.Eventually.filter_mono (nhds_le_nhdsSet hz) hreal)
      filter_upwards [h1.eventually_nhds] with z' hz'
      have h2 : gradient Ψ z' = gradient (nodeEnergy c α σ e τ l E) z' := by
        unfold gradient; rw [Filter.EventuallyEq.fderiv_eq hz']
      rw [h2, gradient_nodeEnergy c α σ e τ l hNc', gradient_nodeEnergy c α σ e τ l hE',
        sub_sub_sub_cancel_right, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [← smul_sub, ← map_sub, hD]
      congr 2
      exact (fderiv_sub (hNc'.differentiable two_ne_zero _) (hE'.differentiable two_ne_zero _)).symm
    have hb : ∀ k, ‖D (nodeInput α σ e τ k z)‖ ≤ β / (M + 1) ∧
        ‖fderiv ℝ D (nodeInput α σ e τ k z)‖ ≤ β / (M + 1) := fun k => by
      have hx : nodeInput α σ e τ k z ∈ S := mem_iUnion_of_mem k (mem_image_of_mem _ hz)
      have hF : ContDiff ℝ 1 (fderiv ℝ (N - E)) := (hNc'.sub hE').fderiv_right (by norm_num)
      constructor
      · refine (norm_partialGradL_le _).trans ?_
        have := hNd 1 (by norm_num) _ hx
        rwa [← norm_iteratedFDeriv_fderiv, norm_iteratedFDeriv_zero] at this
      · have h2 := hNd 2 le_rfl _ hx
        rw [← norm_iteratedFDeriv_fderiv, ← norm_iteratedFDeriv_fderiv, norm_iteratedFDeriv_zero] at h2
        have h3 : fderiv ℝ D (nodeInput α σ e τ k z) =
            partialGradL V T ∘L fderiv ℝ (fderiv ℝ (N - E)) (nodeInput α σ e τ k z) :=
          ((partialGradL V T).hasFDerivAt.comp _
            (hF.differentiable one_ne_zero _).hasFDerivAt).fderiv
        rw [h3]
        refine (ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg _) fun x => ?_).trans h2
        exact (norm_partialGradL_le _).trans (ContinuousLinearMap.le_opNorm _ _)
    have hle : β / (M + 1) * M ≤ β := by
      rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]; nlinarith
    exact close_of_eventuallyEq hcd hgrad hev
      (nodeSum_small (fun k => c k * α k) α σ e τ hDc (by positivity) hb) hle

include hc hα hlevel

/-- **The approximation step**: on a compact set some network's node energy has its gradient within `β` of the gradient of `Ψ`, and
so has the derivative of the gradient. -/
theorem exists_energy_close {𝒩 : Set (V × T → ℝ)} (h𝒩 : DenseC 2 𝒩) (l : V) {Ψ : V → ℝ} (hΨ : ContDiff ℝ 2 Ψ) {C : Set V}
    (hCc : IsCompact C) {β : ℝ} (hβ : 0 < β) :
    ∃ N ∈ 𝒩, ContDiff ℝ 2 N ∧ ContDiff ℝ 1 (gradient (nodeEnergy c α σ e τ l N)) ∧
      ∀ z ∈ C, ‖gradient (nodeEnergy c α σ e τ l N) z - gradient Ψ z‖ ≤ β ∧
        ‖fderiv ℝ (gradient (nodeEnergy c α σ e τ l N)) z - fderiv ℝ (gradient Ψ) z‖ ≤ β := by
  obtain ⟨E, hE, -, hreal⟩ := exists_energy_realisation (n := 2) c α σ hc e τ k₀ hlevel hCc hα l hΨ
  exact exists_energy_close_of_realisation c α σ e τ h𝒩 l hΨ hCc hE hreal hβ

include hη in
/-- **Theorem 4 for energy networks**, for any class of networks that is dense in `C²`: some network's
learner has, for every query, answers matching those of the target energy `Ψ` within `η`. -/
theorem exists_energy_network {𝒩 : Set (V × T → ℝ)} (h𝒩 : DenseC 2 𝒩) (l : V) {Ψ : V → ℝ}
    (hΨ : ContDiff ℝ 2 Ψ) (hr : ∀ j, (q j).Regular (gradient Ψ)) :
    ∃ N ∈ 𝒩, ∀ j, (q j).AnswersMatch (gradient Ψ) (gradient (nodeEnergy c α σ e τ l N)) η := by
  have hgrad : ContDiff ℝ 1 (gradient Ψ) :=
    (InnerProductSpace.toDual ℝ V).symm.contDiff.comp (hΨ.fderiv_right (by norm_num))
  obtain ⟨β, hβ, hclose⟩ := exists_close_queries q hgrad hr hη
  obtain ⟨N, hN, -, hN1, h⟩ := exists_energy_close c α σ hc e τ k₀ hα hlevel h𝒩 l hΨ
    (isCompact_iUnion fun j => (q j).isCompact_window) hβ
  exact ⟨N, hN, hclose _ hN1 h⟩

/-- A `Cᵐ` activation and Pinkus' theorem give the class of networks. -/
theorem exists_energy_network_of_pinkus (hη : 0 < η) (hP : PinkusDensity 2 (V × T)) {s : ℝ → ℝ}
    (hs : ContDiff ℝ 2 s) (hs' : ¬ ∃ p : Polynomial ℝ, ∀ x, s x = p.eval x) (l : V) {Ψ : V → ℝ}
    (hΨ : ContDiff ℝ 2 Ψ) (hr : ∀ j, (q j).Regular (gradient Ψ)) :
    ∃ N ∈ shallowNets (V × T) s,
      ∀ j, (q j).AnswersMatch (gradient Ψ) (gradient (nodeEnergy c α σ e τ l N)) η :=
  exists_energy_network c α σ hc e τ k₀ hα hlevel q hη (hP s hs hs') l hΨ hr

end Main

section Field

variable {ι : Type u} [Fintype ι]

/-- Vector-valued networks: each output coordinate is a network of the class (one hidden layer, the union
of the coordinates' units). -/
def vectorNets {E : Type*} (𝒩 : Set (E → ℝ)) (ι : Type*) : Set (E → EuclideanSpace ℝ ι) :=
  {N | ∀ i, (fun x => N x i) ∈ 𝒩}

variable {K : Type*} [Fintype K] {T : Type*} [NormedAddCommGroup T] [NormedSpace ℝ T] [HasContDiffBump T]
  (w α σ : K → ℝ) (hw : ∀ k, 0 < w k) (e : K → EuclideanSpace ℝ ι) (τ : K → T) (k₀ : K) (hα : α k₀ ≠ 0)
  (hlevel : ∀ k, τ k = τ k₀ → α k = α k₀ ∧ σ k = σ k₀)
  {J : Type*} [Finite J] (q : J → Query (EuclideanSpace ℝ ι)) {η : ℝ} (hη : 0 < η)

/-- Scalar density in `C¹` gives vector density in `C¹`. -/
theorem exists_vector_net {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {𝒩 : Set (E → ℝ)}
    (h𝒩 : DenseC 1 𝒩) {f : E → EuclideanSpace ℝ ι} (hf : ContDiff ℝ 1 f) {S : Set E} (hS : IsCompact S)
    {β : ℝ} (hβ : 0 < β) :
    ∃ N ∈ vectorNets 𝒩 ι, ContDiff ℝ 1 N ∧ ∀ x ∈ S, ‖(N - f) x‖ ≤ β ∧ ‖fderiv ℝ (N - f) x‖ ≤ β := by
  classical
  set b := β / (Fintype.card ι + 1) with hb
  have hb0 : 0 < b := by positivity
  have hcard : ∑ _i : ι, b ≤ β := by
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, hb, mul_div_assoc', div_le_iff₀ (by positivity)]
    nlinarith
  have hfi : ∀ i, ContDiff ℝ 1 fun x => f x i := fun i => (contDiff_euclidean.1 hf) i
  choose N hN hNc hNd using fun i => h𝒩 (fun x => f x i) (hfi i) S hS b hb0
  have hNc' : ∀ i, ContDiff ℝ 1 (N i) := hNc
  set F : E → EuclideanSpace ℝ ι := fun x => WithLp.toLp 2 fun i => N i x with hF
  refine ⟨F, fun i => hN i, contDiff_euclidean.2 fun i => hNc' i, fun x hx => ?_⟩
  have hsum : (F - f) = fun x => ∑ i, (N i - fun x => f x i) x • EuclideanSpace.single i (1 : ℝ) := by
    funext x; ext j
    simp [hF, Finset.sum_apply, Pi.single_apply]
  have hd : HasFDerivAt (F - f) (∑ i, (fderiv ℝ (N i - fun x => f x i) x).smulRight
      (EuclideanSpace.single i (1 : ℝ))) x := by
    rw [hsum]
    exact HasFDerivAt.fun_sum fun i _ =>
      ((((hNc' i).sub (hfi i)).differentiable one_ne_zero x).hasFDerivAt).smul_const _
  constructor
  · rw [hsum]
    refine (norm_sum_le_of_le _ fun i _ => ?_).trans hcard
    have := hNd i 0 (by norm_num) x hx
    rw [norm_iteratedFDeriv_zero] at this
    simpa [norm_smul] using this
  · rw [hd.fderiv]
    refine (norm_sum_le_of_le _ fun i _ => ?_).trans hcard
    have := hNd i 1 le_rfl x hx
    rw [← norm_iteratedFDeriv_fderiv, norm_iteratedFDeriv_zero] at this
    simpa [ContinuousLinearMap.norm_smulRight_apply] using this

omit [HasContDiffBump T] in
/-- The approximation step for a field that is realised. The weights and the schedule are arbitrary. -/
theorem exists_field_close_of_realisation {𝒩 : Set (EuclideanSpace ℝ ι × T → ℝ)} (h𝒩 : DenseC 1 𝒩)
    {g : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι} (hg : ContDiff ℝ 1 g) {C : Set (EuclideanSpace ℝ ι)} (hCc : IsCompact C)
    {E : EuclideanSpace ℝ ι × T → EuclideanSpace ℝ ι} (hE' : ContDiff ℝ 1 E)
    (hreal : ∀ᶠ z in 𝓝ˢ C, nodeField w α σ e (fun k u => E (u, τ k)) z = g z) {β : ℝ} (hβ : 0 < β) :
    ∃ N ∈ vectorNets 𝒩 ι, ContDiff ℝ 1 (nodeField w α σ e fun k u => N (u, τ k)) ∧
      ∀ z ∈ C, ‖nodeField w α σ e (fun k u => N (u, τ k)) z - g z‖ ≤ β ∧
        ‖fderiv ℝ (nodeField w α σ e fun k u => N (u, τ k)) z - fderiv ℝ g z‖ ≤ β := by
  set M := ∑ k, |w k| * (1 + |α k|) with hM
  have hM0 : 0 ≤ M := Finset.sum_nonneg fun k _ => by positivity
  obtain ⟨N, hN, hNc, hNd⟩ := exists_vector_net h𝒩 hE' (S := ⋃ k, nodeInput α σ e τ k '' C)
    (isCompact_iUnion fun k => hCc.image (contDiff_nodeInput α σ e τ k (n := 0)).continuous)
    (β := β / (M + 1)) (by positivity)
  have hcd : ContDiff ℝ 1 (nodeField w α σ e fun k u => N (u, τ k)) :=
    ContDiff.sum fun k _ => ((hNc.comp (contDiff_nodeInput α σ e τ k)).sub contDiff_const).const_smul _
  refine ⟨N, hN, hcd, fun z hz => ?_⟩
  have hev : ∀ᶠ z' in 𝓝 z, nodeField w α σ e (fun k u => N (u, τ k)) z' - g z' =
      ∑ k, w k • (N - E) (nodeInput α σ e τ k z') := by
    filter_upwards [Filter.Eventually.filter_mono (nhds_le_nhdsSet hz) hreal] with z' hz'
    rw [← hz', nodeField, nodeField, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [← smul_sub, sub_sub_sub_cancel_right]; rfl
  have hle : β / (M + 1) * M ≤ β := by
    rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]; nlinarith
  exact close_of_eventuallyEq hcd hg hev (nodeSum_small w α σ e τ (hNc.sub hE') (by positivity)
    fun k => hNd _ (mem_iUnion_of_mem k (mem_image_of_mem _ hz))) hle

include hw hα hlevel hη

/-- **Theorem 4 for noise predictors**: the target is any `C¹` vector field, gradient or not. -/
theorem exists_field_network {𝒩 : Set (EuclideanSpace ℝ ι × T → ℝ)} (h𝒩 : DenseC 1 𝒩)
    {g : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι} (hg : ContDiff ℝ 1 g) (hr : ∀ j, (q j).Regular g) :
    ∃ N ∈ vectorNets 𝒩 ι,
      ∀ j, (q j).AnswersMatch g (nodeField w α σ e fun k u => N (u, τ k)) η := by
  obtain ⟨β, hβ, hclose⟩ := exists_close_queries q hg hr hη
  set C := ⋃ j, (q j).window with hC
  have hCc : IsCompact C := isCompact_iUnion fun j => (q j).isCompact_window
  obtain ⟨E, hE, -, hreal⟩ := exists_field_realisation (n := 1) w α σ hw e τ k₀ hlevel hCc hα hg
  obtain ⟨N, hN, hcd, h⟩ := exists_field_close_of_realisation w α σ e τ h𝒩 hg hCc hE hreal hβ
  exact ⟨N, hN, hclose _ hcd h⟩

omit hη in
theorem exists_field_network_of_pinkus (hη : 0 < η) (hP : PinkusDensity 1 (EuclideanSpace ℝ ι × T))
    {s : ℝ → ℝ} (hs : ContDiff ℝ 1 s) (hs' : ¬ ∃ p : Polynomial ℝ, ∀ x, s x = p.eval x)
    {g : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι} (hg : ContDiff ℝ 1 g) (hr : ∀ j, (q j).Regular g) :
    ∃ N ∈ vectorNets (shallowNets (EuclideanSpace ℝ ι × T) s) ι,
      ∀ j, (q j).AnswersMatch g (nodeField w α σ e fun k u => N (u, τ k)) η :=
  exists_field_network w α σ hw e τ k₀ hα hlevel q hη (hP s hs hs') hg hr

end Field

/-! ### The queries of the library -/

section Coordinates

variable {ι : Type u} [Fintype ι] [DecidableEq ι] (F : Finset ι)

/-- Extension of the free coordinates by zero. -/
noncomputable def extend : EuclideanSpace ℝ F →ₗᵢ[ℝ] EuclideanSpace ℝ ι where
  toFun y := WithLp.toLp 2 fun i => if h : i ∈ F then y ⟨i, h⟩ else 0
  map_add' x y := by ext i; by_cases h : i ∈ F <;> simp [h]
  map_smul' a x := by ext i; by_cases h : i ∈ F <;> simp [h]
  norm_map' y := by
    rw [EuclideanSpace.norm_eq, EuclideanSpace.norm_eq]
    congr 1
    change ∑ i, ‖(if h : i ∈ F then y ⟨i, h⟩ else 0 : ℝ)‖ ^ 2 = _
    rw [← Finset.sum_subset (Finset.subset_univ F) fun i _ h => by simp [h], ← Finset.sum_coe_sort]
    exact Finset.sum_congr rfl fun i _ => by simp

/-- Restriction to the free coordinates. -/
noncomputable def restrict : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ F :=
  LinearMap.toContinuousLinearMap
    { toFun := fun z => WithLp.toLp 2 fun i => z i
      map_add' := fun _ _ => rfl
      map_smul' := fun _ _ => rfl }

theorem extend_apply (y : EuclideanSpace ℝ F) (i : ι) :
    extend F y i = if h : i ∈ F then y ⟨i, h⟩ else 0 := rfl

omit [DecidableEq ι] in
theorem restrict_apply (z : EuclideanSpace ℝ ι) (i : F) : restrict F z i = z i := rfl

theorem adjoint_extend :
    ContinuousLinearMap.adjoint (extend F).toContinuousLinearMap = restrict F := by
  ext1 v
  refine ext_inner_left ℝ fun x => ?_
  rw [ContinuousLinearMap.adjoint_inner_right]
  change ⟪extend F x, v⟫_ℝ = _
  rw [PiLp.inner_apply, PiLp.inner_apply,
    ← Finset.sum_subset (Finset.subset_univ F) fun i _ h => by simp [extend_apply, h],
    ← Finset.sum_coe_sort]
  exact Finset.sum_congr rfl fun i _ => by simp [extend_apply, restrict_apply]

/-- The query of `implicit_infer`: the evidence `z₀` ranges over a compact set, its coordinates outside `F`
are clamped, and those in `F` are anchors with precisions `ρ²`. -/
noncomputable def coordQuery (ρ : ι → ℝ) {Q : Set (EuclideanSpace ℝ ι)} (hQ : IsCompact Q)
    {Y : Set (EuclideanSpace ℝ F)} (hY : IsCompact Y) : Query (EuclideanSpace ℝ ι) :=
  haveI := isCompact_iff_compactSpace.1 hQ
  { P := Q
    W := EuclideanSpace ℝ F
    L := extend F
    D := LinearMap.toContinuousLinearMap
      { toFun := fun y => WithLp.toLp 2 fun i => ρ i ^ 2 * y i
        map_add' := fun _ _ => by ext i; simp [mul_add]
        map_smul' := fun _ _ => by ext i; simp [mul_left_comm] }
    a := fun z₀ => z₀.1 - extend F (restrict F z₀.1)
    b := fun z₀ => restrict F z₀.1
    ha := continuous_subtypeVal.sub
      ((extend F).continuous.comp ((restrict F).continuous.comp continuous_subtypeVal))
    hb := (restrict F).continuous.comp continuous_subtypeVal
    Y := Y
    hY := hY }

/-- Its answers are those of `IsAnswer`: the clamped coordinates agree with the evidence, and the residual
`g + ρ² ⊙ (z - z₀)` vanishes on the free ones. -/
theorem coordQuery_residual_eq_zero_iff (ρ : ι → ℝ) {Q : Set (EuclideanSpace ℝ ι)} (hQ : IsCompact Q)
    {Y : Set (EuclideanSpace ℝ F)} (hY : IsCompact Y) (g : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι)
    (z₀ : Q) (y : EuclideanSpace ℝ F) :
    (coordQuery F ρ hQ hY).residual g z₀ y = 0 ↔
      IsAnswer g F ρ z₀.1 ((coordQuery F ρ hQ hY).point z₀ y) := by
  set z : EuclideanSpace ℝ ι := (coordQuery F ρ hQ hY).point z₀ y with hz
  have hzi : ∀ i, z i = if h : i ∈ F then y ⟨i, h⟩ else z₀.1 i := by
    intro i
    change z₀.1 i - extend F (restrict F z₀.1) i + extend F y i = _
    by_cases h : i ∈ F <;> simp [extend_apply, restrict_apply, h]
  let R : EuclideanSpace ℝ F := (coordQuery F ρ hQ hY).residual g z₀ y
  have hres : ∀ i : F, R i = g z i + ρ i ^ 2 * (z i - z₀.1 i) := by
    intro i
    change ContinuousLinearMap.adjoint (extend F).toContinuousLinearMap (g z) i +
      ρ i ^ 2 * (y i - restrict F z₀.1 i) = _
    rw [adjoint_extend, hzi i, dite_eq_left i.2]
    rfl
  change R = 0 ↔ _
  constructor
  · intro h
    refine ⟨fun i hi => by rw [hzi, dite_eq_right (by simpa using hi)], fun i hi => ?_⟩
    rw [← hres ⟨i, hi⟩, h]; rfl
  · intro h
    ext i
    rw [hres i]; exact h.2 i i.2

end Coordinates

end Lenticulum
