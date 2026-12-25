import Lenticulum.SquareRootFactors

/-!
# Latent variables and identifiable answers

`vault/Design/Latent Variables and Identifiable Answers.md` §1–§3.

* `layers_bijective`, `layers_linear_bijective`: a feedforward network, written as constraints on its hidden states, has one solution for every perturbation of
  the constraints, and so an invertible Jacobian, whatever the widths and the layers.
* `least_squares_iff`, `readout_unique_iff`: the solutions of a least-squares problem, and when a linear readout does not depend on the solution.
* `control_unique`, `control_sum`, `control_ridge`, `control_mass`: the example with two variables.
* `quartic_mass`: `h⁴` has a finite Gibbs mass although its Hessian at the minimum is zero.
* `exists_adjoint_iff`, `tangent_loss_const_iff`, `tangent_loss_eq`, `adjoint_unique_value`, `hasDerivAt_loss_branch`: which derivative of a loss a singular Jacobian leaves determined.
-/

open MeasureTheory
open scoped InnerProductSpace

namespace Lenticulum.LatentAnswers

/-! ### Feedforward networks as constraints -/

section Layers

variable {n : ℕ} {H : Fin (n + 1) → Type*}

/-- The states of the layers after the input `x`. -/
def run (x : H 0) (g : ∀ i : Fin n, H i.castSucc → H i.succ) : ∀ i, H i := Fin.induction x g

variable [∀ i, AddCommGroup (H i)]

/-- The constraints `h 0 = x + r 0` and `h (i+1) - f i (h i) = r (i+1)`: the residuals `r` determine the states `h`. -/
theorem layers_bijective (x : H 0) (f : ∀ i : Fin n, H i.castSucc → H i.succ) :
    Function.Bijective fun (h : ∀ i, H i) => (h 0 - x, fun i : Fin n => h i.succ - f i (h i.castSucc)) := by
  constructor
  · intro h h' e
    have h0 := congrArg Prod.fst e
    have h1 := fun i => congrFun (congrArg Prod.snd e) i
    funext i
    induction i using Fin.induction with
    | zero => exact sub_left_injective h0
    | succ i ih => have := h1 i; simp only [ih] at this; exact sub_left_injective this
  · rintro ⟨r0, r⟩
    refine ⟨run (x + r0) fun i h => f i h + r i, ?_⟩
    ext i
    · simp [run]
    · simp [run]

/-- **The Jacobian in the hidden states is invertible**, for all layer Jacobians `A i`. The input is fixed, so its perturbation is `h 0`. -/
theorem layers_linear_bijective [∀ i, Module ℝ (H i)] (A : ∀ i : Fin n, H i.castSucc →ₗ[ℝ] H i.succ) :
    Function.Bijective fun (h : ∀ i, H i) => (h 0, fun i : Fin n => h i.succ - A i (h i.castSucc)) := by
  simpa using layers_bijective (0 : H 0) fun i => A i

end Layers

/-! ### Least squares and readouts -/

section Readout

variable {E F G : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [NormedAddCommGroup F] [InnerProductSpace ℝ F] [AddCommGroup G] [Module ℝ G]

/-- `h` minimises `‖A h - b‖`. -/
def IsLeastSquares (A : E →ₗ[ℝ] F) (b : F) (h : E) : Prop := ∀ h', ‖A h - b‖ ≤ ‖A h' - b‖

theorem least_squares_orth {A : E →ₗ[ℝ] F} {b : F} {h : E} (hh : IsLeastSquares A b h) (v : E) : ⟪A h - b, A v⟫_ℝ = 0 := by
  have h1 : ∀ t : ℝ, 0 ≤ ‖A v‖ ^ 2 * (t * t) + 2 * ⟪A h - b, A v⟫_ℝ * t + 0 := fun t => by
    have h2 := pow_le_pow_left₀ (norm_nonneg _) (hh (h + t • v)) 2
    rw [map_add, map_smul, add_sub_right_comm, norm_add_sq_real, norm_smul, inner_smul_right, mul_pow, Real.norm_eq_abs, sq_abs] at h2
    linarith
  have h3 := discrim_le_zero h1
  rw [discrim] at h3
  nlinarith [sq_nonneg ⟪A h - b, A v⟫_ℝ]

/-- **All solutions** are one solution plus the kernel. -/
theorem least_squares_iff {A : E →ₗ[ℝ] F} {b : F} {h : E} (hh : IsLeastSquares A b h) (h' : E) : IsLeastSquares A b h' ↔ h' - h ∈ LinearMap.ker A := by
  rw [LinearMap.mem_ker, map_sub, sub_eq_zero]
  constructor
  · intro hh'
    have h1 := least_squares_orth hh (h' - h)
    have h2 := least_squares_orth hh' (h' - h)
    have h3 : ⟪A (h' - h), A (h' - h)⟫_ℝ = 0 := by
      have : A (h' - h) = (A h' - b) - (A h - b) := by rw [map_sub]; abel
      nth_rewrite 1 [this]
      rw [inner_sub_left, h1, h2, sub_zero]
    rw [inner_self_eq_zero, map_sub, sub_eq_zero] at h3
    exact h3
  · intro e h''
    rw [e]
    exact hh h''

/-- **A readout is unique exactly if it does not see the kernel.** -/
theorem readout_unique_iff {A : E →ₗ[ℝ] F} {b : F} {h : E} (hh : IsLeastSquares A b h) (C : E →ₗ[ℝ] G) :
    (∀ h', IsLeastSquares A b h' → C h' = C h) ↔ LinearMap.ker A ≤ LinearMap.ker C := by
  constructor
  · intro hC v hv
    have h1 := hC (h + v) ((least_squares_iff hh _).2 (by simpa using hv))
    rwa [map_add, add_eq_left] at h1
  · intro hk h' hh'
    have h1 := hk ((least_squares_iff hh h').1 hh')
    rwa [LinearMap.mem_ker, map_sub, sub_eq_zero] at h1

end Readout

/-! ### The control with two variables -/

/-- The energy of the residuals `h₁ + h₂ - b` and `η (h₁ - h₂) - c`. -/
noncomputable def control (η b c h₁ h₂ : ℝ) : ℝ := (h₁ + h₂ - b) ^ 2 / 2 + (η * (h₁ - h₂) - c) ^ 2 / 2

/-- With a coupling, the sum is `b` and the difference `c / η`. -/
theorem control_unique {η : ℝ} (hη : η ≠ 0) (b c h₁ h₂ : ℝ) : (∀ x y, control η b c h₁ h₂ ≤ control η b c x y) ↔ h₁ + h₂ = b ∧ h₁ - h₂ = c / η := by
  constructor
  · intro h
    have h1 := h ((b + c / η) / 2) ((b - c / η) / 2)
    have h2 : control η b c ((b + c / η) / 2) ((b - c / η) / 2) = 0 := by unfold control; field_simp; ring
    rw [h2, control] at h1
    have h3 : h₁ + h₂ - b = 0 := pow_eq_zero_iff two_ne_zero |>.1 (by nlinarith [sq_nonneg (h₁ + h₂ - b), sq_nonneg (η * (h₁ - h₂) - c)])
    have h4 : η * (h₁ - h₂) - c = 0 := pow_eq_zero_iff two_ne_zero |>.1 (by nlinarith [sq_nonneg (h₁ + h₂ - b), sq_nonneg (η * (h₁ - h₂) - c)])
    exact ⟨by linarith, by rw [eq_div_iff hη]; linarith⟩
  · rintro ⟨h1, h2⟩ x y
    have h3 : control η b c h₁ h₂ = 0 := by rw [control, h1, h2]; field_simp; ring
    rw [h3, control]
    positivity

/-- Without the coupling the sum is still `b`, and nothing else is determined. -/
theorem control_sum (b c h₁ h₂ : ℝ) : (∀ x y, control 0 b c h₁ h₂ ≤ control 0 b c x y) ↔ h₁ + h₂ = b := by
  constructor
  · intro h
    have h1 := h b 0
    simp only [control] at h1
    have h3 : h₁ + h₂ - b = 0 := pow_eq_zero_iff two_ne_zero |>.1 (by nlinarith [sq_nonneg (h₁ + h₂ - b)])
    linarith
  · intro h x y
    simp only [control, h]
    nlinarith [sq_nonneg (x + y - b)]

/-- **A ridge on the whole state moves the determined sum** to `2 b / (2 + r)`. -/
theorem control_ridge {r : ℝ} (hr : 0 < r) (b c h₁ h₂ : ℝ) :
    (∀ x y, control 0 b c h₁ h₂ + r * (h₁ ^ 2 + h₂ ^ 2) / 2 ≤ control 0 b c x y + r * (x ^ 2 + y ^ 2) / 2) ↔ h₁ = b / (2 + r) ∧ h₂ = b / (2 + r) := by
  have key : ∀ x y, control 0 b c x y + r * (x ^ 2 + y ^ 2) / 2 =
      control 0 b c (b / (2 + r)) (b / (2 + r)) + r * ((b / (2 + r)) ^ 2 + (b / (2 + r)) ^ 2) / 2 +
        ((x + y - 2 * (b / (2 + r))) ^ 2 / 2 + r * ((x - b / (2 + r)) ^ 2 + (y - b / (2 + r)) ^ 2) / 2) := fun x y => by
    unfold control
    have : 2 + r ≠ 0 := by positivity
    field_simp
    ring
  constructor
  · intro h
    have h1 := h (b / (2 + r)) (b / (2 + r))
    rw [key h₁ h₂] at h1
    have h2 : r * ((h₁ - b / (2 + r)) ^ 2 + (h₂ - b / (2 + r)) ^ 2) ≤ 0 := by nlinarith [sq_nonneg (h₁ + h₂ - 2 * (b / (2 + r)))]
    have h3 := nonpos_of_mul_nonpos_right h2 hr
    constructor
    · exact sub_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 (by nlinarith [sq_nonneg (h₁ - b / (2 + r)), sq_nonneg (h₂ - b / (2 + r))]))
    · exact sub_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 (by nlinarith [sq_nonneg (h₁ - b / (2 + r)), sq_nonneg (h₂ - b / (2 + r))]))
  · rintro ⟨rfl, rfl⟩ x y
    rw [key x y]
    exact le_add_of_nonneg_right (by positivity)

/-- Without the coupling the Gibbs mass is infinite, for Lebesgue measure on the plane. -/
theorem control_mass (b c : ℝ) : ∫⁻ h : EuclideanSpace ℝ (Fin 2), ENNReal.ofReal (Real.exp (-control 0 b c (h 0) (h 1))) = ⊤ := by
  let R : EuclideanSpace ℝ (Fin 2) →L[ℝ] ℝ := EuclideanSpace.proj 0 + EuclideanSpace.proj 1
  have h1 := SquareRoot.lintegral_branch_eq_top (R := R) (v := WithLp.toLp 2 ![1, -1]) (fun h => by simpa using congrArg (fun x : EuclideanSpace ℝ (Fin 2) => x 0) h)
    (by simp [R]) (c ^ 2 / 2) b
  rw [← h1]
  refine lintegral_congr fun h => ?_
  congr 3
  have hR : R h = h 0 + h 1 := rfl
  rw [control, SquareRoot.branchEnergy, Real.norm_eq_abs, sq_abs, hR]
  ring

/-- **A zero Hessian is not a symmetry**: `h⁴` has one minimum and a finite mass. -/
theorem quartic_mass : (deriv (deriv fun h : ℝ => h ^ 4) 0 = 0) ∧ (∀ h : ℝ, h ^ 4 ≤ 0 → h = 0) ∧ Integrable fun h : ℝ => Real.exp (-h ^ 4) := by
  refine ⟨?_, fun h hh => ?_, ?_⟩
  · have h1 : deriv (fun h : ℝ => h ^ 4) = fun h => 4 * h ^ 3 := by ext h; simp
    rw [h1]; simp
  · exact pow_eq_zero_iff four_ne_zero |>.1 (le_antisymm hh (by positivity))
  · refine ((integrable_exp_neg_mul_sq one_pos).const_mul (Real.exp 1)).mono' (by fun_prop) (.of_forall fun h => ?_)
    rw [Real.norm_of_nonneg (Real.exp_pos _).le, ← Real.exp_add, Real.exp_le_exp]
    nlinarith [sq_nonneg (h ^ 2 - 1), sq_nonneg h]

/-! ### Which gradient is determined -/

section Adjoint

variable {E F P : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [NormedAddCommGroup F] [InnerProductSpace ℝ F]
  [FiniteDimensional ℝ F] [AddCommGroup P] [Module ℝ P] (J : E →ₗ[ℝ] F) (B : P →ₗ[ℝ] F) (g : E)

/-- **The adjoint equation is solvable exactly if the loss does not see the kernel.** -/
theorem exists_adjoint_iff : (∃ p, LinearMap.adjoint J p = g) ↔ ∀ k, J k = 0 → ⟪g, k⟫_ℝ = 0 := by
  constructor
  · rintro ⟨p, rfl⟩ k hk
    rw [LinearMap.adjoint_inner_left, hk, inner_zero_right]
  · intro h
    have h1 : g ∈ (LinearMap.ker J)ᗮ := fun k hk => by rw [real_inner_comm]; exact h k hk
    rwa [LinearMap.orthogonal_ker] at h1

variable {J B g}

/-- **All tangents give the same derivative of the loss exactly if the adjoint is solvable.** -/
theorem tangent_loss_const_iff {v : P} {u : E} (hu : J u = -B v) :
    (∀ u', J u' = -B v → ⟪g, u'⟫_ℝ = ⟪g, u⟫_ℝ) ↔ ∃ p, LinearMap.adjoint J p = g := by
  rw [exists_adjoint_iff]
  constructor
  · intro h k hk
    have := h (u + k) (by rw [map_add, hk, add_zero, hu])
    rwa [inner_add_right, add_eq_left] at this
  · intro h u' hu'
    have := h (u' - u) (by rw [map_sub, hu', hu, sub_self])
    rwa [inner_sub_right, sub_eq_zero] at this

/-- That derivative, through any adjoint `p`. -/
theorem tangent_loss_eq {v : P} {u : E} {p : F} (hu : J u = -B v) (hp : LinearMap.adjoint J p = g) : ⟪g, u⟫_ℝ = -⟪p, B v⟫_ℝ := by
  rw [← hp, LinearMap.adjoint_inner_left, hu, inner_neg_right]

/-- Two adjoints give the same value on every direction that has a tangent. -/
theorem adjoint_unique_value {v : P} {u : E} {p p' : F} (hu : J u = -B v) (hp : LinearMap.adjoint J p = g) (hp' : LinearMap.adjoint J p' = g) :
    ⟪p, B v⟫_ℝ = ⟪p', B v⟫_ℝ := neg_injective (by rw [← tangent_loss_eq hu hp, ← tangent_loss_eq hu hp'])

/-- **The derivative of the loss along a branch of solutions.** `h` and `θ` move along curves on which the constraint `K` stays 0. -/
theorem hasDerivAt_loss_branch {E F P : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [NormedAddCommGroup F]
    [InnerProductSpace ℝ F] [FiniteDimensional ℝ F] [NormedAddCommGroup P] [NormedSpace ℝ P] {K : E × P → F} {K' : E × P →L[ℝ] F} {L : E × P → ℝ}
    {L' : E × P →L[ℝ] ℝ} {h : ℝ → E} {θ : ℝ → P} {u : E} {v : P} {t : ℝ} (hh : HasDerivAt h u t) (hθ : HasDerivAt θ v t) (hK : HasFDerivAt K K' (h t, θ t))
    (hL : HasFDerivAt L L' (h t, θ t)) (h0 : ∀ s, K (h s, θ s) = 0) {p : F} (hp : ∀ k : E, ⟪p, K' (k, 0)⟫_ℝ = L' (k, 0)) :
    HasDerivAt (fun s => L (h s, θ s)) (L' (0, v) - ⟪p, K' (0, v)⟫_ℝ) t := by
  have h1 := hK.comp_hasDerivAt t (hh.prodMk hθ)
  have h2 : K' (u, v) = 0 := h1.unique ((hasDerivAt_const t (0 : F)).congr_of_eventuallyEq (.of_forall h0))
  have h3 : ((u, v) : E × P) = (u, 0) + (0, v) := by simp
  refine (hL.comp_hasDerivAt t (hh.prodMk hθ)).congr_deriv ?_
  rw [h3, map_add] at h2 ⊢
  rw [← hp, eq_neg_of_add_eq_zero_left h2, inner_neg_right]
  ring

end Adjoint

end Lenticulum.LatentAnswers
