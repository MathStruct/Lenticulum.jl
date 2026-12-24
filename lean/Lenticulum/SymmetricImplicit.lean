import Mathlib.Analysis.Calculus.Gradient.Basic
import Mathlib.Analysis.Calculus.ImplicitContDiff
import Mathlib.Analysis.Calculus.LocalExtr.Basic
import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional
import Mathlib.Analysis.SpecialFunctions.Exponential

/-!
# Implicit differentiation modulo a symmetry

`vault/Design/Implicit Differentiation Modulo Latent Symmetries.md` §1–§2. A compact group `G` acts on the latent space `E` by linear isometries
`ρ a`. Finitely many generators `A j` have their one-parameter groups `exp (t A j)` in the image (`IsGenerator`). The energy `V θ` is invariant,
with the gradient `g (θ, x)`, and at a critical point `p` the kernel of the Hessian `H` is spanned by the `A j p`: the Hessian is singular along the
orbit and nowhere else.

* `exists_normal_representative`: every point has a representative of its orbit that is nearest to `p`, and its offset from `p` is normal to the
  orbit at `p`. This replaces a chart of the group.
* `exists_orbit_branch`: the critical orbit continues in one way only, with a `C¹` representative.
* `readout_eq`, `hasGradientAt_readout`: an invariant readout has one value on it, with the gradient `∇_θ L - Bᵀ w` for any solution of `H w = ∇_x L`.
* `bordered_existsUnique`, `bordered_multiplier`, `adjoint_error_le`: the bordered system for `w` and the error of an approximate solution.
-/

open Filter Topology ContinuousLinearMap Module
open scoped InnerProductSpace

namespace Lenticulum.SymmetricImplicit

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-! ### Generators -/

/-- `A` generates a one-parameter group inside the image of `ρ`. -/
def IsGenerator {G : Type*} [Group G] (ρ : G →* (E ≃ₗᵢ[ℝ] E)) (A : E →L[ℝ] E) : Prop :=
  ∀ t : ℝ, ∃ a, ∀ x, ρ a x = NormedSpace.exp (t • A) x

section Generators

variable [CompleteSpace E]

theorem hasDerivAt_exp_apply (A : E →L[ℝ] E) (x : E) : HasDerivAt (fun t : ℝ => NormedSpace.exp (t • A) x) (A x) 0 := by
  have h := (hasDerivAt_exp_smul_const (𝕂 := ℝ) A (0 : ℝ)).clm_apply (hasDerivAt_const (0 : ℝ) x)
  simpa using h

/-- The gradient of an invariant function is orthogonal to the orbit. -/
theorem inner_generator_eq_zero {A : E →L[ℝ] E} {f : E → ℝ} {x g : E} (hf : HasGradientAt f g x)
    (h : ∀ t : ℝ, f (NormedSpace.exp (t • A) x) = f x) : ⟪g, A x⟫_ℝ = 0 := by
  have h0 : NormedSpace.exp ((0 : ℝ) • A) x = x := by simp
  have h1 : HasFDerivAt f (InnerProductSpace.toDual ℝ E g) (NormedSpace.exp ((0 : ℝ) • A) x) := by rw [h0]; exact hf
  have h2 := h1.comp_hasDerivAt (0 : ℝ) (hasDerivAt_exp_apply A x)
  have h3 : HasDerivAt (fun _ : ℝ => f x) (⟪g, A x⟫_ℝ) 0 := h2.congr_of_eventuallyEq (.of_forall fun t => (h t).symm)
  exact h3.unique (hasDerivAt_const _ _)

variable {G : Type*} [Group G] {ρ : G →* (E ≃ₗᵢ[ℝ] E)} {A : E →L[ℝ] E}

/-- Generators of isometries are skew. -/
theorem IsGenerator.inner_self (hA : IsGenerator ρ A) (x : E) : ⟪x, A x⟫_ℝ = 0 := by
  have h := (hasDerivAt_exp_apply A x).norm_sq
  have h1 : (fun t : ℝ => ‖NormedSpace.exp (t • A) x‖ ^ 2) = fun _ => ‖x‖ ^ 2 := funext fun t => by
    obtain ⟨a, ha⟩ := hA t
    rw [← ha, (ρ a).norm_map]
  rw [h1] at h
  have h2 := h.unique (hasDerivAt_const _ _)
  simpa using h2

theorem IsGenerator.inner_swap (hA : IsGenerator ρ A) (x y : E) : ⟪x, A y⟫_ℝ = -⟪A x, y⟫_ℝ := by
  have h := hA.inner_self (x + y)
  rw [map_add, inner_add_left, inner_add_right, inner_add_right, hA.inner_self, hA.inner_self, real_inner_comm (A x) y] at h
  linarith

omit [CompleteSpace E] in
theorem invariant_exp (hA : IsGenerator ρ A) {f : E → ℝ} (hf : ∀ a x, f (ρ a x) = f x) (t : ℝ) (x : E) :
    f (NormedSpace.exp (t • A) x) = f x := by
  obtain ⟨a, ha⟩ := hA t
  rw [← ha, hf]

/-- **The gradient of an invariant function is equivariant.** -/
theorem gradient_equivariant {f : E → ℝ} {g : E → E} (hf : ∀ a x, f (ρ a x) = f x) (hg : ∀ x, HasGradientAt f (g x) x) (a : G) (x : E) :
    g (ρ a x) = ρ a (g x) := by
  have h1 : HasFDerivAt f ((InnerProductSpace.toDual ℝ E (g (ρ a x))).comp ((ρ a).toContinuousLinearEquiv : E →L[ℝ] E)) x :=
    ((hg (ρ a x)).hasFDerivAt.comp x ((ρ a).toContinuousLinearEquiv : E →L[ℝ] E).hasFDerivAt).congr_of_eventuallyEq
      (.of_forall fun y => (hf a y).symm)
  have h2 := h1.unique (hg x).hasFDerivAt
  refine ext_inner_right ℝ fun w => ?_
  have h3 := congrArg (fun l : E →L[ℝ] ℝ => l ((ρ a).symm w)) h2
  have h4 : ⟪g (ρ a x), ρ a ((ρ a).symm w)⟫_ℝ = ⟪g x, (ρ a).symm w⟫_ℝ := h3
  rw [(ρ a).apply_symm_apply] at h4
  rw [h4, ← (ρ a).inner_map_map, (ρ a).apply_symm_apply]

/-- **The nearest representative is normal.** Some point of the orbit of `x` is nearest to `p`, and its offset from `p` is orthogonal to all
`A p`. -/
theorem exists_normal_representative [TopologicalSpace G] [CompactSpace G] (hρ : ∀ x, Continuous fun a => ρ a x) (p x : E) :
    ∃ a, (∀ b, ‖ρ a x - p‖ ≤ ‖ρ b x - p‖) ∧ ∀ A : E →L[ℝ] E, IsGenerator ρ A → ⟪A p, ρ a x - p⟫_ℝ = 0 := by
  obtain ⟨a, -, ha⟩ := isCompact_univ.exists_isMinOn ⟨1, trivial⟩ ((hρ x).sub continuous_const).norm.continuousOn (s := (Set.univ : Set G))
  have ha' : ∀ b, ‖ρ a x - p‖ ≤ ‖ρ b x - p‖ := fun b => ha (Set.mem_univ b)
  refine ⟨a, ha', fun A hA => ?_⟩
  set y := ρ a x with hy
  have h1 : IsLocalMin (fun t : ℝ => ‖NormedSpace.exp (t • A) y - p‖ ^ 2) 0 := .of_forall fun t => by
    obtain ⟨b, hb⟩ := hA t
    have h2 := ha' (b * a)
    rw [map_mul, LinearIsometryEquiv.coe_mul, Function.comp_apply, ← hy, hb] at h2
    simpa using pow_le_pow_left₀ (norm_nonneg _) h2 2
  have h2 := h1.hasDerivAt_eq_zero ((hasDerivAt_exp_apply A y).sub_const p).norm_sq
  have h3 : ⟪y - p, A y⟫_ℝ = 0 := by simpa using h2
  rw [inner_sub_left, hA.inner_self, hA.inner_swap] at h3
  have h4 : ⟪A p, p⟫_ℝ = 0 := by rw [real_inner_comm]; exact hA.inner_self p
  rw [inner_sub_right, h4]
  linarith

end Generators

/-! ### Continuing a critical orbit -/

section Branch

variable {J : Type*} [Fintype J]

/-- The directions of the orbit at `x`. -/
def tangent (A : J → E →L[ℝ] E) (x : E) : Submodule ℝ E := Submodule.span ℝ (Set.range fun j => A j x)

omit [Fintype J] in
theorem inner_eq_zero_of_tangent {A : J → E →L[ℝ] E} {x u v : E} (h : ∀ j, ⟪A j x, u⟫_ℝ = 0) (hv : v ∈ tangent A x) : ⟪v, u⟫_ℝ = 0 := by
  induction hv using Submodule.span_induction with
  | mem v hv => obtain ⟨j, rfl⟩ := hv; exact h j
  | zero => exact inner_zero_left _
  | add v w _ _ hv hw => rw [inner_add_left, hv, hw, add_zero]
  | smul c v _ hv => rw [real_inner_smul_left, hv, mul_zero]

variable [FiniteDimensional ℝ E]

/-- Near `p`, the directions `A j x` still separate the tangent space at `p`. -/
theorem eventually_separates (A : J → E →L[ℝ] E) (p : E) :
    ∀ᶠ x in 𝓝 p, ∀ v ∈ tangent A p, (∀ j, ⟪v, A j x⟫_ℝ = 0) → v = 0 := by
  let F : tangent A p →ₗ[ℝ] J → ℝ := LinearMap.pi fun j => (innerₗ E).flip (A j p) ∘ₗ (tangent A p).subtype
  have hF : ∀ v j, F v j = ⟪(v : E), A j p⟫_ℝ := fun _ _ => rfl
  have hker : LinearMap.ker F = ⊥ := by
    rw [LinearMap.ker_eq_bot']
    intro v hv
    have h1 := inner_eq_zero_of_tangent (A := A) (x := p) (u := (v : E)) (fun j => by rw [real_inner_comm, ← hF, hv]; rfl) v.2
    exact Subtype.ext (inner_self_eq_zero.mp h1)
  obtain ⟨K, hK, hanti⟩ := F.exists_antilipschitzWith hker
  have h1 : Tendsto (fun x => (K : ℝ) * ((∑ j, ‖A j‖) * ‖p - x‖)) (𝓝 p) (𝓝 0) := by
    have : Continuous fun x => (K : ℝ) * ((∑ j, ‖A j‖) * ‖p - x‖) := by fun_prop
    simpa using this.tendsto p
  filter_upwards [h1.eventually_lt_const one_pos] with x hx v hv h
  have h2 : ‖F ⟨v, hv⟩‖ ≤ ‖v‖ * ((∑ j, ‖A j‖) * ‖p - x‖) := by
    refine (pi_norm_le_iff_of_nonneg (by positivity)).mpr fun j => ?_
    have h3 : F ⟨v, hv⟩ j = ⟪v, A j (p - x)⟫_ℝ := by rw [hF, map_sub, inner_sub_right, h j, sub_zero]
    rw [h3]
    calc _ ≤ ‖v‖ * ‖A j (p - x)‖ := norm_inner_le_norm _ _
      _ ≤ ‖v‖ * (‖A j‖ * ‖p - x‖) := by gcongr; exact (A j).le_opNorm _
      _ ≤ _ := by gcongr; exact Finset.single_le_sum (f := fun j => ‖A j‖) (fun _ _ => norm_nonneg _) (Finset.mem_univ j)
  have h3 := hanti.le_mul_dist ⟨v, hv⟩ 0
  rw [map_zero, dist_zero_right, dist_zero_right] at h3
  have h4 : ‖v‖ ≤ K * ‖F ⟨v, hv⟩‖ := h3
  by_contra hne
  have h5 : 0 < ‖v‖ := norm_pos_iff.mpr hne
  have h6 := mul_lt_mul_of_pos_left hx h5
  have h7 : (K : ℝ) * ‖F ⟨v, hv⟩‖ ≤ K * (‖v‖ * ((∑ j, ‖A j‖) * ‖p - x‖)) := mul_le_mul_of_nonneg_left h2 K.2
  linarith [mul_left_comm (K : ℝ) ‖v‖ ((∑ j, ‖A j‖) * ‖p - x‖)]

variable {Θ : Type*} [NormedAddCommGroup Θ] [NormedSpace ℝ Θ] [CompleteSpace Θ] {G : Type*} [Group G] [TopologicalSpace G] [CompactSpace G]
  {ρ : G →* (E ≃ₗᵢ[ℝ] E)} {A : J → E →L[ℝ] E} {V : Θ → E → ℝ} {g : Θ × E → E} {θ₀ : Θ} {p : E}

/-- **A critical orbit continues.** The energies `V θ` are invariant with the gradient `g`, which is `C¹` near `(θ₀, p)`. At the critical point `p`
the Hessian is symmetric and its kernel is the tangent space of the orbit. Then there is a function `h`, `C¹` near `θ₀`, of critical points through
`p`, and near `(θ₀, p)` the critical points are exactly the orbits of its values. -/
theorem exists_orbit_branch (hρ : ∀ x, Continuous fun a => ρ a x) (hA : ∀ j, IsGenerator ρ (A j)) (hV : ∀ θ a x, V θ (ρ a x) = V θ x)
    (hg : ∀ θ x, HasGradientAt (V θ) (g (θ, x)) x) (hC : ContDiffAt ℝ 1 g (θ₀, p)) (h0 : g (θ₀, p) = 0)
    (hsymm : ∀ u v, ⟪fderiv ℝ g (θ₀, p) (0, u), v⟫_ℝ = ⟪u, fderiv ℝ g (θ₀, p) (0, v)⟫_ℝ)
    (hker : ∀ v, fderiv ℝ g (θ₀, p) (0, v) = 0 ↔ v ∈ tangent A p) :
    ∃ h : Θ → E, h θ₀ = p ∧ ContDiffAt ℝ 1 h θ₀ ∧ (∀ᶠ θ in 𝓝 θ₀, g (θ, h θ) = 0) ∧
      ∀ᶠ q in 𝓝 (θ₀, p), g q = 0 ↔ ∃ a, q.2 = ρ a (h q.1) := by
  set T := tangent A p with hT
  -- the equation on the slice, completed by the condition to stay on it
  let Φ : Θ × E → E := fun q => Tᗮ.starProjection (g q) + T.starProjection (q.2 - p)
  have hΦ : ContDiffAt ℝ 1 Φ (θ₀, p) :=
    ((Tᗮ.starProjection).contDiff.contDiffAt.comp _ hC).add
      ((T.starProjection).contDiff.contDiffAt.comp _ (contDiffAt_snd.sub contDiffAt_const))
  have hd : HasFDerivAt Φ (Tᗮ.starProjection ∘L fderiv ℝ g (θ₀, p) + T.starProjection ∘L .snd ℝ Θ E) (θ₀, p) :=
    ((Tᗮ.starProjection).hasFDerivAt.comp _ (hC.differentiableAt one_ne_zero).hasFDerivAt).add
      ((T.starProjection).hasFDerivAt.comp _ (hasFDerivAt_snd.sub_const p))
  -- the two parts of `Φ` are orthogonal, so both vanish at a zero
  have hsplit : ∀ u w : E, Tᗮ.starProjection u + T.starProjection w = 0 → Tᗮ.starProjection u = 0 ∧ T.starProjection w = 0 := fun u w h => by
    have h1 : ⟪Tᗮ.starProjection u, T.starProjection w⟫_ℝ = 0 :=
      Submodule.inner_left_of_mem_orthogonal (Submodule.starProjection_apply_mem _ _) (Submodule.starProjection_apply_mem _ _)
    have h2 : T.starProjection w = -Tᗮ.starProjection u := by rw [eq_neg_iff_add_eq_zero, add_comm]; exact h
    rw [h2, inner_neg_right, neg_eq_zero, inner_self_eq_zero] at h1
    exact ⟨h1, by rw [h2, h1, neg_zero]⟩
  have hnormal : ∀ w : E, T.starProjection w = 0 ↔ w ∈ Tᗮ := fun w => Submodule.starProjection_apply_eq_zero_iff _
  have hinv : (fderiv ℝ Φ (θ₀, p) ∘L .inr ℝ Θ E).IsInvertible := by
    rw [hd.fderiv]
    set M := (Tᗮ.starProjection ∘L fderiv ℝ g (θ₀, p) + T.starProjection ∘L .snd ℝ Θ E) ∘L .inr ℝ Θ E with hM
    have hMa : ∀ v, M v = Tᗮ.starProjection (fderiv ℝ g (θ₀, p) (0, v)) + T.starProjection v := fun v => rfl
    have hinj : Function.Injective M := (injective_iff_map_eq_zero M).mpr fun v hv => by
      rw [hMa] at hv
      obtain ⟨h1, h2⟩ := hsplit _ _ hv
      have h3 : fderiv ℝ g (θ₀, p) (0, v) ∈ Tᗮ := (Submodule.mem_orthogonal _ _).mpr fun u hu => by
        rw [← hsymm, (hker u).mpr hu, inner_zero_left]
      rw [Submodule.starProjection_eq_self_iff.mpr h3] at h1
      exact inner_self_eq_zero.mp (Submodule.inner_right_of_mem_orthogonal ((hker v).mp h1) ((hnormal v).mp h2))
    exact ⟨(LinearEquiv.ofInjectiveEndo (M : E →ₗ[ℝ] E) hinj).toContinuousLinearEquiv, by ext v; rfl⟩
  have hΦ0 : Φ (θ₀, p) = 0 := by simp [Φ, h0]
  set h := hΦ.implicitFunction one_ne_zero hinv with hh
  have hbase : h θ₀ = p := hΦ.implicitFunction_apply_self one_ne_zero hinv
  have hC1 : ContDiffAt ℝ 1 h θ₀ := hΦ.contDiffAt_implicitFunction one_ne_zero hinv
  have hzero : ∀ᶠ θ in 𝓝 θ₀, Φ (θ, h θ) = 0 := by
    simpa only [hΦ0] using hΦ.eventually_apply_implicitFunction one_ne_zero hinv
  have huniq : ∀ᶠ q in 𝓝 (θ₀, p), Φ q = 0 ↔ h q.1 = q.2 := by
    simpa only [hΦ0] using hΦ.eventually_apply_eq_iff_implicitFunction one_ne_zero hinv
  have hlim : Tendsto h (𝓝 θ₀) (𝓝 p) := by simpa only [hbase] using hC1.continuousAt.tendsto
  -- a zero of the slice equation is a full critical point
  have hcrit : ∀ᶠ θ in 𝓝 θ₀, g (θ, h θ) = 0 := by
    filter_upwards [hzero, hlim.eventually (eventually_separates A p)] with θ h1 h2
    have h3 := (hsplit _ _ h1).1
    rw [Submodule.starProjection_apply_eq_zero_iff, Submodule.orthogonal_orthogonal] at h3
    exact h2 _ h3 fun j => inner_generator_eq_zero (hg θ (h θ)) fun t => invariant_exp (hA j) (hV θ) t _
  refine ⟨h, hbase, hC1, hcrit, ?_⟩
  obtain ⟨ε, hε, hball⟩ := Metric.eventually_nhds_iff.mp huniq
  filter_upwards [Metric.ball_mem_nhds (θ₀, p) hε, (continuous_fst.tendsto (θ₀, p)).eventually hcrit] with q hq hq'
  obtain ⟨θ, x⟩ := q
  constructor
  · intro hx
    obtain ⟨a, ha, hn⟩ := exists_normal_representative hρ p x
    have h1 : dist (θ, ρ a x) (θ₀, p) < ε := by
      have h2 : dist (ρ a x) p ≤ dist x p := by
        have := ha 1
        rw [map_one] at this
        rw [dist_eq_norm, dist_eq_norm]; exact this
      exact lt_of_le_of_lt (max_le_max le_rfl h2) hq
    have h2 : g (θ, ρ a x) = 0 := by rw [gradient_equivariant (g := fun x => g (θ, x)) (hV θ) (hg θ), hx, map_zero]
    have h3 : ρ a x - p ∈ Tᗮ := (Submodule.mem_orthogonal _ _).mpr fun v hv => inner_eq_zero_of_tangent (fun j => hn _ (hA j)) hv
    have h4 : h θ = ρ a x := (hball h1).mp (by simp only [Φ, h2, map_zero, zero_add]; exact (hnormal _).mpr h3)
    refine ⟨a⁻¹, ?_⟩
    change x = ρ a⁻¹ (h θ)
    rw [h4, ← Function.comp_apply (f := ρ a⁻¹), ← LinearIsometryEquiv.coe_mul, ← map_mul, inv_mul_cancel, map_one]; rfl
  · rintro ⟨a, ha⟩
    change x = ρ a (h θ) at ha
    rw [ha, gradient_equivariant (g := fun x => g (θ, x)) (hV θ) (hg θ), hq', map_zero]

end Branch

/-! ### The gradient of a readout -/

/-- **An invariant readout has one value** on all critical points near `(θ₀, p)` of the same query. -/
theorem readout_eq {Θ : Type*} [TopologicalSpace Θ] {G : Type*} [Group G] {ρ : G →* (E ≃ₗᵢ[ℝ] E)} {g : Θ × E → E} {h : Θ → E} {θ₀ : Θ} {p : E}
    (hb : ∀ᶠ q in 𝓝 (θ₀, p), g q = 0 ↔ ∃ a, q.2 = ρ a (h q.1)) {L : Θ × E → ℝ} (hL : ∀ θ a x, L (θ, ρ a x) = L (θ, x)) :
    ∀ᶠ q in 𝓝 (θ₀, p), g q = 0 → L q = L (q.1, h q.1) := by
  filter_upwards [hb] with q hq h0
  obtain ⟨a, ha⟩ := hq.mp h0
  rw [← hL q.1 a (h q.1), ← ha]

section Gradient

variable {Θ : Type*} [NormedAddCommGroup Θ] [InnerProductSpace ℝ Θ] [CompleteSpace Θ] [CompleteSpace E]

/-- **The gradient of a readout** along any differentiable choice `h` of critical points. The Hessian `H` may be singular: `w` is any
solution of `H w = ∇_x L`, for example the pseudoinverse solution, and `B` is the mixed derivative. -/
theorem hasGradientAt_readout {g : Θ × E → E} {h : Θ → E} {θ₀ : Θ} {B : Θ →L[ℝ] E} {H : E →L[ℝ] E}
    (hg : HasFDerivAt g (B.coprod H) (θ₀, h θ₀)) (hsymm : ∀ u v, ⟪H u, v⟫_ℝ = ⟪u, H v⟫_ℝ) (hh : DifferentiableAt ℝ h θ₀)
    (h0 : ∀ᶠ θ in 𝓝 θ₀, g (θ, h θ) = 0) {L : Θ × E → ℝ} {lθ : Θ} {lx w : E}
    (hL : HasFDerivAt L ((innerSL ℝ lθ).coprod (innerSL ℝ lx)) (θ₀, h θ₀)) (hw : H w = lx) :
    HasGradientAt (fun θ => L (θ, h θ)) (lθ - adjoint B w) θ₀ := by
  have hp : HasFDerivAt (fun θ => (θ, h θ)) ((ContinuousLinearMap.id ℝ Θ).prod (fderiv ℝ h θ₀)) θ₀ := (hasFDerivAt_id θ₀).prodMk hh.hasFDerivAt
  have h1 : HasFDerivAt (fun θ => g (θ, h θ)) ((B.coprod H).comp ((ContinuousLinearMap.id ℝ Θ).prod (fderiv ℝ h θ₀))) θ₀ := hg.comp θ₀ hp
  have h2 := h1.unique ((hasFDerivAt_const (0 : E) θ₀).congr_of_eventuallyEq h0)
  have h3 : ∀ v, B v + H (fderiv ℝ h θ₀ v) = 0 := fun v => congrArg (fun l : Θ →L[ℝ] E => l v) h2
  have h4 : HasFDerivAt (fun θ => L (θ, h θ)) (((innerSL ℝ lθ).coprod (innerSL ℝ lx)).comp ((ContinuousLinearMap.id ℝ Θ).prod (fderiv ℝ h θ₀))) θ₀ :=
    hL.comp θ₀ hp
  refine h4.congr_fderiv (ContinuousLinearMap.ext fun v => ?_)
  change ⟪lθ, v⟫_ℝ + ⟪lx, fderiv ℝ h θ₀ v⟫_ℝ = ⟪lθ - adjoint B w, v⟫_ℝ
  rw [← hw, hsymm, eq_neg_of_add_eq_zero_right (h3 v), inner_neg_right, inner_sub_left, adjoint_inner_left]
  ring

/-! ### The bordered system -/

omit [CompleteSpace Θ] [CompleteSpace E] in
/-- If the residual `g (θ, x)` is orthogonal to `t` for all `θ`, so is the mixed derivative. -/
theorem mixed_orthogonal {g : Θ → E} {B : Θ →L[ℝ] E} {θ₀ : Θ} (hg : HasFDerivAt g B θ₀) {t : E} (h : ∀ θ, ⟪g θ, t⟫_ℝ = 0) (v : Θ) :
    ⟪B v, t⟫_ℝ = 0 := by
  have h1 := (innerSL ℝ t).hasFDerivAt.comp θ₀ hg
  have h2 : HasFDerivAt (fun _ : Θ => (0 : ℝ)) ((innerSL ℝ t).comp B) θ₀ :=
    h1.congr_of_eventuallyEq (.of_forall fun θ => by change 0 = ⟪t, g θ⟫_ℝ; rw [real_inner_comm, h])
  have h3 := congrArg (fun l : Θ →L[ℝ] ℝ => l v) (h2.unique (hasFDerivAt_const _ _))
  rw [real_inner_comm]
  exact h3

/-- **The bordered system is invertible** although `H` is not: `U` is an isometry onto the kernel of `H`. -/
theorem bordered_existsUnique [FiniteDimensional ℝ E] {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F] [FiniteDimensional ℝ F]
    [CompleteSpace F] {H : E →L[ℝ] E} (hsymm : ∀ u v, ⟪H u, v⟫_ℝ = ⟪u, H v⟫_ℝ) (U : F →ₗᵢ[ℝ] E) (hU : ∀ v, H v = 0 ↔ ∃ c, U c = v)
    (b : E) (e : F) : ∃! q : E × F, H q.1 + U q.2 = b ∧ adjoint U.toContinuousLinearMap q.1 = e := by
  let M : E × F →ₗ[ℝ] E × F :=
    ((H : E →ₗ[ℝ] E).coprod U.toLinearMap).prod ((adjoint U.toContinuousLinearMap : E →ₗ[ℝ] F) ∘ₗ LinearMap.fst ℝ E F)
  have hM : ∀ q, M q = (H q.1 + U q.2, adjoint U.toContinuousLinearMap q.1) := fun _ => rfl
  have hinj : Function.Injective M := (injective_iff_map_eq_zero M).mpr fun q hq => by
    rw [hM, Prod.mk_eq_zero] at hq
    obtain ⟨h1, h2⟩ := hq
    have h3 : ⟪U q.2, U q.2⟫_ℝ = 0 := by
      have h4 : ⟪H q.1, U q.2⟫_ℝ = 0 := by rw [hsymm, (hU _).mpr ⟨_, rfl⟩, inner_zero_right]
      have h5 := congrArg (fun x => ⟪x, U q.2⟫_ℝ) h1
      simp only [inner_add_left, h4, zero_add, inner_zero_left] at h5
      exact h5
    have h4 : U q.2 = 0 := inner_self_eq_zero.mp h3
    rw [h4, add_zero] at h1
    obtain ⟨c, hc⟩ := (hU _).mp h1
    have h5 : ⟪q.1, q.1⟫_ℝ = 0 := by
      nth_rw 2 [← hc]
      change ⟪q.1, U.toContinuousLinearMap c⟫_ℝ = 0
      rw [← adjoint_inner_left, h2, inner_zero_left]
    exact Prod.ext (inner_self_eq_zero.mp h5) (U.injective (h4.trans U.map_zero.symm))
  obtain ⟨q, hq⟩ := (LinearMap.injective_iff_surjective.mp hinj) (b, e)
  refine ⟨q, Prod.mk_inj.mp ((hM q).symm.trans hq), fun q' hq' => hinj ?_⟩
  rw [hq, hM]
  exact Prod.ext hq'.1 hq'.2

omit [CompleteSpace E] in
/-- **The multiplier is a test.** It vanishes if the right-hand side is orthogonal to the kernel, as the gradient of an invariant readout is.
Then the first component solves the singular system. -/
theorem bordered_multiplier {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F] {H : E →L[ℝ] E}
    (hsymm : ∀ u v, ⟪H u, v⟫_ℝ = ⟪u, H v⟫_ℝ) (U : F →ₗᵢ[ℝ] E) (hU : ∀ c, H (U c) = 0) {b w : E} {c : F} (hb : ∀ c, ⟪b, U c⟫_ℝ = 0)
    (h : H w + U c = b) : c = 0 ∧ H w = b := by
  have h1 : ⟪U c, U c⟫_ℝ = 0 := by
    have h2 := hb c
    rw [← h, inner_add_left, hsymm, hU, inner_zero_right, zero_add] at h2
    exact h2
  have h2 : U c = 0 := inner_self_eq_zero.mp h1
  exact ⟨U.injective (h2.trans U.map_zero.symm), by rw [← h, h2, add_zero]⟩

/-- **An approximate adjoint.** If `H` stretches everything orthogonal to its kernel by at least `μ`, the residual of an approximate solution `w'`
bounds the error of the gradient. Only the linear solve is approximate here. -/
theorem adjoint_error_le [FiniteDimensional ℝ E] {H : E →L[ℝ] E} {B : Θ →L[ℝ] E} {μ : ℝ} (hμ : 0 < μ)
    (hB : ∀ θ v, H v = 0 → ⟪B θ, v⟫_ℝ = 0) (hgap : ∀ v, (∀ u, H u = 0 → ⟪u, v⟫_ℝ = 0) → μ * ‖v‖ ≤ ‖H v‖) {b w w' : E} (hw : H w = b) :
    ‖adjoint B w' - adjoint B w‖ ≤ ‖B‖ / μ * ‖H w' - b‖ := by
  let T : Submodule ℝ E := LinearMap.ker (H : E →ₗ[ℝ] E)
  have hT : ∀ v, v ∈ T ↔ H v = 0 := fun v => LinearMap.mem_ker
  set d := w' - w with hd
  -- split the error into a part in the kernel and a normal part
  set t := T.starProjection d with ht
  have ht0 : H t = 0 := (hT _).mp (Submodule.starProjection_apply_mem _ _)
  have hn : ∀ u, H u = 0 → ⟪u, d - t⟫_ℝ = 0 := fun u hu =>
    Submodule.inner_right_of_mem_orthogonal ((hT u).mpr hu) (Submodule.sub_starProjection_mem_orthogonal d)
  have h1 : adjoint B d = adjoint B (d - t) := by
    refine ext_inner_right ℝ fun θ => ?_
    have h2 : ⟪t, B θ⟫_ℝ = 0 := by rw [real_inner_comm, hB θ t ht0]
    rw [adjoint_inner_left, adjoint_inner_left, inner_sub_left d t, h2, sub_zero]
  have h2 : H (d - t) = H w' - b := by rw [map_sub, ht0, sub_zero, hd, map_sub, hw]
  have h3 := hgap _ hn
  rw [h2] at h3
  rw [← map_sub, h1]
  calc _ ≤ ‖adjoint B‖ * ‖d - t‖ := (adjoint B).le_opNorm _
    _ = ‖B‖ * ‖d - t‖ := by rw [LinearIsometryEquiv.norm_map]
    _ ≤ ‖B‖ * (‖H w' - b‖ / μ) := by gcongr; rw [le_div_iff₀ hμ]; linarith
    _ = _ := by ring

end Gradient

end Lenticulum.SymmetricImplicit
