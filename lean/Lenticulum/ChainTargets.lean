import Lenticulum.RegularTargets
import Mathlib.Analysis.Calculus.ImplicitFunction.ProdDomain

/-!
# Chains of learners, and how fast answers move

`vault/Relation Learners/Universal Approximation for Implicit Diffusion Learners.md` §5, what `RegularTargets.lean` leaves open.

* Item 4: `sum_close`: the errors of the factors add, with the weights `‖π k‖` and `‖π k‖²`. `exists_chain_network`: so one network per factor
  is enough for a target `∑ Ψ_k(π_k z) + Ψ₀(z)`, where `π k` picks the coordinates of the factor `k`.
* Item 1: `exists_answer_derivative`: the derivative of the answer in the query is close to that of the target's answer, if the derivatives of the
  residual at the learner's answer are close to the target's at the target's answer.
  `answer_derivative_function` is the case of a function, `y = f x`.
* Item 3: `circle_rate`: near the branch points of the circle the constant of regularity is `κ (2 - κ)`, attained.
-/

open Metric Set Filter Topology ContinuousLinearMap
open scoped InnerProductSpace ContDiff

namespace Lenticulum

universe u

/-! ### Item 4: chains and products -/

section Chain

variable {V : Type u} [NormedAddCommGroup V] [InnerProductSpace ℝ V] [FiniteDimensional ℝ V] {I : Type*} [Fintype I]
  {W : I → Type*} [∀ k, NormedAddCommGroup (W k)] [∀ k, InnerProductSpace ℝ (W k)] [∀ k, FiniteDimensional ℝ (W k)] (π : ∀ k, V →L[ℝ] W k)

/-- A sum of energies, each on its own coordinates, and a term `Ψ₀` such as the separators. -/
def chainEnergy (Ψ : ∀ k, W k → ℝ) (Ψ₀ : V → ℝ) (z : V) : ℝ := ∑ k, Ψ k (π k z) + Ψ₀ z

/-- The sum of fields, each pulled back from its coordinates. -/
noncomputable def chainField (g : ∀ k, W k → W k) (g₀ : V → V) (z : V) : V := ∑ k, adjoint (π k) (g k (π k z)) + g₀ z

theorem gradient_chainEnergy {Ψ : ∀ k, W k → ℝ} {Ψ₀ : V → ℝ} (hΨ : ∀ k, Differentiable ℝ (Ψ k)) (h₀ : Differentiable ℝ Ψ₀) :
    gradient (chainEnergy π Ψ Ψ₀) = chainField π (fun k => gradient (Ψ k)) (gradient Ψ₀) := by
  funext z
  refine HasGradientAt.gradient ?_
  rw [hasGradientAt_iff_hasFDerivAt]
  refine ((HasFDerivAt.fun_sum fun k (_ : k ∈ Finset.univ) => (hΨ k (π k z)).hasGradientAt.hasFDerivAt.comp z (π k).hasFDerivAt).add
    (h₀ z).hasGradientAt.hasFDerivAt).congr_fderiv ?_
  ext v
  simp [chainField, adjoint_inner_left]

theorem contDiff_chainField {g : ∀ k, W k → W k} {g₀ : V → V} (hg : ∀ k, ContDiff ℝ 1 (g k)) (h₀ : ContDiff ℝ 1 g₀) :
    ContDiff ℝ 1 (chainField π g g₀) :=
  (ContDiff.sum fun k _ => (adjoint (π k)).contDiff.comp ((hg k).comp (π k).contDiff)).add h₀

/-- **The errors add.** Fields that are within `β k` on the coordinates of each factor, with their derivatives, give sums that are within
`∑ ‖π k‖ β k` and, for the derivatives, `∑ ‖π k‖² β k`. -/
theorem sum_close {g g' : ∀ k, W k → W k} {g₀ : V → V} (hg : ∀ k, ContDiff ℝ 1 (g k)) (hg' : ∀ k, ContDiff ℝ 1 (g' k)) (h₀ : ContDiff ℝ 1 g₀)
    {β : I → ℝ} {z : V} (h : ∀ k, ‖g' k (π k z) - g k (π k z)‖ ≤ β k ∧ ‖fderiv ℝ (g' k) (π k z) - fderiv ℝ (g k) (π k z)‖ ≤ β k) :
    ‖chainField π g' g₀ z - chainField π g g₀ z‖ ≤ ∑ k, ‖π k‖ * β k ∧
      ‖fderiv ℝ (chainField π g' g₀) z - fderiv ℝ (chainField π g g₀) z‖ ≤ ∑ k, ‖π k‖ ^ 2 * β k := by
  have hn : ∀ k, ‖adjoint (π k)‖ = ‖π k‖ := fun k => LinearIsometryEquiv.norm_map _ _
  have hd : ∀ {g : ∀ k, W k → W k}, (∀ k, ContDiff ℝ 1 (g k)) → fderiv ℝ (chainField π g g₀) z =
      ∑ k, adjoint (π k) ∘L fderiv ℝ (g k) (π k z) ∘L π k + fderiv ℝ g₀ z := fun hg =>
    ((HasFDerivAt.fun_sum fun k (_ : k ∈ Finset.univ) => (adjoint (π k)).hasFDerivAt.comp z
      (((hg k).differentiable one_ne_zero _).hasFDerivAt.comp z (π k).hasFDerivAt)).add (h₀.differentiable one_ne_zero z).hasFDerivAt).fderiv
  constructor
  · rw [chainField, chainField, add_sub_add_right_eq_sub, ← Finset.sum_sub_distrib]
    refine norm_sum_le_of_le _ fun k _ => ?_
    rw [← map_sub, ← hn k]
    exact (adjoint (π k)).le_opNorm_of_le (h k).1
  · rw [hd hg, hd hg', add_sub_add_right_eq_sub, ← Finset.sum_sub_distrib]
    refine norm_sum_le_of_le _ fun k _ => ?_
    have h1 : adjoint (π k) ∘L fderiv ℝ (g' k) (π k z) ∘L π k - adjoint (π k) ∘L fderiv ℝ (g k) (π k z) ∘L π k =
        adjoint (π k) ∘L (fderiv ℝ (g' k) (π k z) - fderiv ℝ (g k) (π k z)) ∘L π k := by ext v; simp
    rw [h1]
    calc _ ≤ ‖adjoint (π k)‖ * (‖fderiv ℝ (g' k) (π k z) - fderiv ℝ (g k) (π k z)‖ * ‖π k‖) :=
          (opNorm_comp_le _ _).trans (by gcongr; exact opNorm_comp_le _ _)
      _ ≤ ‖π k‖ * (β k * ‖π k‖) := by rw [hn]; gcongr; exact (h k).2
      _ = _ := by ring

variable {K : Type*} [Fintype K] {T : Type*} [NormedAddCommGroup T] [NormedSpace ℝ T] [HasContDiffBump T]

/-- **Theorem 4 for chains and products**: one network per factor. All queries of the whole chain have answers matching those of the target, if
the target is regular for them. -/
theorem exists_chain_network (c α σ : K → ℝ) (hc : ∀ k, 0 < c k) (e : ∀ k, K → W k) (τ : K → T) (k₀ : K) (hα : α k₀ ≠ 0)
    (hlevel : ∀ k, τ k = τ k₀ → α k = α k₀ ∧ σ k = σ k₀) {J : Type*} [Finite J] (q : J → Query V) {η : ℝ} (hη : 0 < η)
    {𝒩 : ∀ k, Set (W k × T → ℝ)} (h𝒩 : ∀ k, DenseC 2 (𝒩 k)) (l : ∀ k, W k) {Ψ : ∀ k, W k → ℝ} {Ψ₀ : V → ℝ} (hΨ : ∀ k, ContDiff ℝ 2 (Ψ k))
    (h₀ : ContDiff ℝ 2 Ψ₀) (hr : ∀ j, (q j).Regular (gradient (chainEnergy π Ψ Ψ₀))) :
    ∃ N : ∀ k, W k × T → ℝ, (∀ k, N k ∈ 𝒩 k) ∧ ∀ j, (q j).AnswersMatch (gradient (chainEnergy π Ψ Ψ₀))
      (gradient (chainEnergy π (fun k => nodeEnergy c α σ (e k) τ (l k) (N k)) Ψ₀)) η := by
  have hg : ∀ k, ContDiff ℝ 1 (gradient (Ψ k)) := fun k => contDiff_gradient (hΨ k)
  have hg₀ := contDiff_gradient h₀
  have hF := gradient_chainEnergy π (fun k => (hΨ k).differentiable two_ne_zero) (h₀.differentiable two_ne_zero)
  rw [hF] at hr ⊢
  obtain ⟨β, hβ, hclose⟩ := exists_close_queries q (contDiff_chainField π hg hg₀) hr hη
  set M := ∑ k, (‖π k‖ + ‖π k‖ ^ 2) with hM
  have hM0 : 0 ≤ M := Finset.sum_nonneg fun k _ => by positivity
  have hCc : ∀ k, IsCompact (π k '' ⋃ j, (q j).window) := fun k => (isCompact_iUnion fun j => (q j).isCompact_window).image (π k).continuous
  choose N hN hN2 hN1 h using fun k => exists_energy_close c α σ hc (e k) τ k₀ hα hlevel (h𝒩 k) (l k) (hΨ k) (hCc k)
    (show 0 < β / (M + 1) by positivity)
  have hU : ∀ k, Differentiable ℝ (nodeEnergy c α σ (e k) τ (l k) (N k)) := fun k => by
    have : ContDiff ℝ 2 (nodeEnergy c α σ (e k) τ (l k) (N k)) := by
      unfold nodeEnergy
      exact (ContDiff.sum fun i _ => contDiff_const.mul ((hN2 k).comp (contDiff_nodeInput α σ (e k) τ i))).sub (contDiff_const.inner ℝ contDiff_id)
    exact this.differentiable two_ne_zero
  refine ⟨N, hN, ?_⟩
  rw [gradient_chainEnergy π hU (h₀.differentiable two_ne_zero)]
  refine hclose _ (contDiff_chainField π hN1 hg₀) fun z hz => ?_
  obtain ⟨h1, h2⟩ := sum_close π hg hN1 hg₀ (β := fun _ => β / (M + 1)) (z := z) fun k => h k _ (mem_image_of_mem _ hz)
  have hle : M * (β / (M + 1)) ≤ β := by rw [mul_div_assoc', div_le_iff₀ (by positivity)]; nlinarith
  have hb : 0 ≤ β / (M + 1) := by positivity
  constructor
  · refine h1.trans (le_trans ?_ hle)
    rw [hM, Finset.sum_mul]
    gcongr with k
    nlinarith [sq_nonneg ‖π k‖]
  · refine h2.trans (le_trans ?_ hle)
    rw [hM, Finset.sum_mul]
    gcongr with k
    nlinarith [norm_nonneg (π k)]

end Chain

/-! ### Item 1: the derivative of the answer in the query -/

section Derivative

variable {X W : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [NormedAddCommGroup W] [NormedSpace ℝ W]

/-- Two linearised answer equations `J L + B = 0` that differ by at most `δ` have solutions that differ by at most `δ (1 + ‖L₀‖) / (μ - δ)`. -/
theorem linear_answer_error {J₀ J : W →L[ℝ] W} {B₀ B L₀ L : X →L[ℝ] W} {μ δ : ℝ} (hδ : δ < μ) (hμ : ∀ v, μ * ‖v‖ ≤ ‖J₀ v‖)
    (hJ : ‖J - J₀‖ ≤ δ) (hB : ‖B - B₀‖ ≤ δ) (h₀ : ∀ v, J₀ (L₀ v) + B₀ v = 0) (h : ∀ v, J (L v) + B v = 0) :
    ‖L - L₀‖ ≤ δ * (1 + ‖L₀‖) / (μ - δ) := by
  have hδ0 : 0 ≤ δ := (norm_nonneg _).trans hJ
  refine opNorm_le_bound _ (div_nonneg (by positivity) (by linarith)) fun v => ?_
  set d := (L - L₀) v with hd
  have h1 : J₀ d = -((J - J₀) d + (J - J₀) (L₀ v) + (B - B₀) v) := by
    have h2 := h v
    have h3 := h₀ v
    have h4 : L v = d + L₀ v := by simp [hd]
    rw [h4, map_add] at h2
    simp only [sub_apply]
    rw [eq_neg_iff_add_eq_zero, ← sub_eq_zero.mpr (h2.trans h3.symm)]
    abel
  have h2 : μ * ‖d‖ ≤ δ * ‖d‖ + δ * (‖L₀‖ * ‖v‖) + δ * ‖v‖ := by
    refine (hμ d).trans ?_
    rw [h1, norm_neg]
    refine norm_add₃_le.trans ?_
    gcongr
    · exact le_of_opNorm_le _ hJ _
    · exact (le_of_opNorm_le _ hJ _).trans (by gcongr; exact L₀.le_opNorm v)
    · exact le_of_opNorm_le _ hB _
  rw [div_mul_eq_mul_div, le_div_iff₀ (by linarith)]
  linarith

variable [CompleteSpace X] [FiniteDimensional ℝ W]

/-- **The derivative of the answer in the query.** `r` is the residual of the learner, with an answer `y₀` at `x₀`; `J` and `B` are its derivatives in
the answer and in the query at `(x₀, y₀)`, within `δ` of `J₀` and `B₀`, those of the target at *its* answer. So `δ` also has to cover how far the target's
derivatives move between the two answers: closeness at every single point is not enough. The target's answer has the derivative `L₀`, and `J₀` stretches by at
least `μ > δ`. Then the learner's answer continues to a function `y` of the query, the only one near `(x₀, y₀)`, with a derivative within
`δ (1 + ‖L₀‖) / (μ - δ)` of `L₀`. -/
theorem exists_answer_derivative {r : X × W → W} {x₀ : X} {y₀ : W} {J₀ J : W →L[ℝ] W} {B₀ B L₀ : X →L[ℝ] W} {μ δ : ℝ}
    (hr : HasStrictFDerivAt r (B.coprod J) (x₀, y₀)) (h0 : r (x₀, y₀) = 0) (hδ : δ < μ) (hμ : ∀ v, μ * ‖v‖ ≤ ‖J₀ v‖)
    (hJ : ‖J - J₀‖ ≤ δ) (hB : ‖B - B₀‖ ≤ δ) (h₀ : ∀ v, J₀ (L₀ v) + B₀ v = 0) :
    ∃ (y : X → W) (L : X →L[ℝ] W), y x₀ = y₀ ∧ HasStrictFDerivAt y L x₀ ∧ (∀ᶠ x in 𝓝 x₀, r (x, y x) = 0) ∧
      (∀ᶠ q in 𝓝 (x₀, y₀), r q = 0 ↔ y q.1 = q.2) ∧ ‖L - L₀‖ ≤ δ * (1 + ‖L₀‖) / (μ - δ) := by
  have : CompleteSpace W := FiniteDimensional.completeSpace ℝ W
  have hinj : Function.Injective J := (injective_iff_map_eq_zero J).mpr fun v hv => by
    have h1 : (J - J₀) v = -J₀ v := by rw [sub_apply, hv, zero_sub]
    have h2 := (J - J₀).le_of_opNorm_le hJ v
    rw [h1, norm_neg] at h2
    have h3 := hμ v
    by_contra hne
    have := norm_pos_iff.mpr hne
    nlinarith
  have hinv : (B.coprod J ∘L .inr ℝ X W).IsInvertible := by
    rw [coprod_comp_inr]
    exact ⟨(LinearEquiv.ofInjectiveEndo (J : W →ₗ[ℝ] W) hinj).toContinuousLinearEquiv, by ext v; rfl⟩
  obtain ⟨L, hd⟩ : ∃ L, HasStrictFDerivAt (hr.implicitFunctionOfProdDomain hinv) L x₀ :=
    ⟨_, hr.hasStrictFDerivAt_implicitFunctionOfProdDomain hinv⟩
  set y := hr.implicitFunctionOfProdDomain hinv with hy
  have hbase : y x₀ = y₀ := (hr.eventually_apply_eq_iff_implicitFunctionOfProdDomain hinv).self_of_nhds.mp rfl
  have hz : ∀ᶠ x in 𝓝 x₀, r (x, y x) = 0 := by simpa only [h0] using hr.eventually_apply_implicitFunctionOfProdDomain hinv
  refine ⟨y, L, hbase, hd, hz, by simpa only [h0] using hr.eventually_apply_eq_iff_implicitFunctionOfProdDomain hinv, ?_⟩
  refine linear_answer_error hδ hμ hJ hB h₀ fun v => ?_
  have h1 : HasFDerivAt (fun x => r (x, y x)) ((B.coprod J).comp ((ContinuousLinearMap.id ℝ X).prod L)) x₀ := by
    have h2 : HasFDerivAt r (B.coprod J) (x₀, y x₀) := by rw [hbase]; exact hr.hasFDerivAt
    exact h2.comp x₀ ((hasFDerivAt_id x₀).prodMk hd.hasFDerivAt)
  have h2 := congrArg (fun l : X →L[ℝ] W => l v) (h1.unique ((hasFDerivAt_const (0 : W) x₀).congr_of_eventuallyEq hz))
  rw [add_comm]
  exact h2

/-- **The case of a function** `y = f x`, with the target residual `y - f x`: the derivative of the learner's answer is within
`δ (1 + ‖f' x₀‖) / (1 - δ)` of `f' x₀`. -/
theorem answer_derivative_function {r : X × W → W} {x₀ : X} {y₀ : W} {J : W →L[ℝ] W} {B f' : X →L[ℝ] W} {δ : ℝ}
    (hr : HasStrictFDerivAt r (B.coprod J) (x₀, y₀)) (h0 : r (x₀, y₀) = 0) (hδ : δ < 1) (hJ : ‖J - ContinuousLinearMap.id ℝ W‖ ≤ δ)
    (hB : ‖B + f'‖ ≤ δ) :
    ∃ (y : X → W) (L : X →L[ℝ] W), y x₀ = y₀ ∧ HasStrictFDerivAt y L x₀ ∧ (∀ᶠ x in 𝓝 x₀, r (x, y x) = 0) ∧
      (∀ᶠ q in 𝓝 (x₀, y₀), r q = 0 ↔ y q.1 = q.2) ∧ ‖L - f'‖ ≤ δ * (1 + ‖f'‖) / (1 - δ) :=
  exists_answer_derivative (B₀ := -f') hr h0 hδ (fun v => by simp) hJ (by rwa [sub_neg_eq_add]) fun v => by simp

end Derivative

/-! ### Item 3: the rate near the branch points of the circle -/

/-- The second derivative of the circle's fibre energy in `y`. -/
def circleCurvature (x y : ℝ) : ℝ := x ^ 2 + 3 * y ^ 2 - 1

/-- **The constant of regularity near the branch points.** For the queries `|x| ≤ 1 - κ` the curvature at the stable answers, `x² + y² = 1`, is at least
`2 κ (2 - κ)`, and at the unstable answer `y = 0` at most `-κ (2 - κ)`; both are attained at `x = 1 - κ`. So the best constant for all answers is
`μ = κ (2 - κ)`, between `κ` and `2 κ`. -/
theorem circle_rate {κ : ℝ} (h0 : 0 ≤ κ) (h1 : κ ≤ 1) :
    (∀ x y : ℝ, |x| ≤ 1 - κ → (x ^ 2 + y ^ 2 - 1) * y = 0 →
      (x ^ 2 + y ^ 2 = 1 ∧ 2 * (κ * (2 - κ)) ≤ circleCurvature x y) ∨ (y = 0 ∧ circleCurvature x y ≤ -(κ * (2 - κ)))) ∧
    (∃ y : ℝ, (1 - κ) ^ 2 + y ^ 2 = 1 ∧ circleCurvature (1 - κ) y = 2 * (κ * (2 - κ))) ∧
    circleCurvature (1 - κ) 0 = -(κ * (2 - κ)) ∧ κ ≤ κ * (2 - κ) ∧ κ * (2 - κ) ≤ 2 * κ := by
  unfold circleCurvature
  refine ⟨fun x y hx h => ?_, ⟨√(κ * (2 - κ)), ?_, ?_⟩, by ring, by nlinarith, by nlinarith⟩
  · have hx2 : x ^ 2 ≤ (1 - κ) ^ 2 := sq_le_sq' (abs_le.mp hx).1 (abs_le.mp hx).2
    rcases mul_eq_zero.mp h with h | rfl
    · exact .inl ⟨by linarith, by nlinarith⟩
    · exact .inr ⟨rfl, by nlinarith⟩
  · rw [Real.sq_sqrt (by nlinarith)]; ring
  · rw [Real.sq_sqrt (by nlinarith)]; ring

end Lenticulum
