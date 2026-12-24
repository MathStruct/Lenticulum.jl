import Lenticulum.GainBounds
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Gradient.Basic
import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.LinearAlgebra.SesquilinearForm.Basic

/-!
# Curvature under wiring, and the metric gradient step

`vault/Design/Compositional Inference and Optimisation.md` §2 and §4, `RQ-010 Composing Solver Guarantees`. Factors `f i` see the
shared state through affine ports `x ↦ A i x + b i`, and their energies add.

* `pullback A M`: the sum `∑ (A i)ᵀ M i (A i)`. `ker_pullback`: for `M i ≥ 0` its kernel is the intersection of the pulled-back kernels.
  `ker_stack`: the same for stacked rows. So parts that are flat in some direction can have a composite that is not.
* `hasGradientAt_wired`, `hasFDerivAt_wiredGradient`, `wired_bounds`: gradient, Hessian and curvature bounds of the composite are assembled
  from those of the factors.
* `metricStep_contracts`: if the Hessian lies between `m L` and `L`, the step `x - L⁻¹ ∇E(x)` moves two points to at most `1 - m`
  times their distance in the norm of `L`, a contraction if `m > 0`. The least eigenvalue of `L^{-1/2} M L^{-1/2}` in the note is the largest `m`
  with `m L ≤ M`, so the largest that the bound `M` certifies; the Hessian itself may allow a larger one. The note's factor is 1 minus it.
* `exists_minimiser`: so for `m > 0` there is exactly one stationary point, it is the global minimum, and the steps converge to it.
* `chain_eq_zero_iff`, `chain_translate`: three variables with an anchor have one minimiser, and without it a direction is free.
-/

open Finset Filter Topology ContinuousLinearMap Lenticulum.GainBounds
open scoped InnerProductSpace

namespace Lenticulum.CurvatureWiring

variable {I : Type*} [Fintype I] {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
  {G : I → Type*} [∀ i, NormedAddCommGroup (G i)] [∀ i, InnerProductSpace ℝ (G i)] [∀ i, CompleteSpace (G i)]

/-! ### Kernels -/

/-- Cauchy–Schwarz for a symmetric `B ≥ 0`. -/
theorem inner_sq_le {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F] {B : F →L[ℝ] F}
    (hB : (B : F →ₗ[ℝ] F).IsSymmetric) (h0 : ∀ u, 0 ≤ ⟪B u, u⟫_ℝ) (u v : F) : ⟪B u, v⟫_ℝ ^ 2 ≤ ⟪B u, u⟫_ℝ * ⟪B v, v⟫_ℝ := by
  have h := LinearMap.BilinForm.apply_mul_apply_le_of_forall_zero_le ((innerₗ F).comp (B : F →ₗ[ℝ] F)) h0 u v
  have h1 : ⟪B v, u⟫_ℝ = ⟪B u, v⟫_ℝ := (hB v u).trans (real_inner_comm _ _)
  change ⟪B u, v⟫_ℝ * ⟪B v, u⟫_ℝ ≤ _ at h
  rw [h1, ← sq] at h
  exact h

/-- A symmetric `B ≥ 0` vanishes where its quadratic form does. -/
theorem apply_eq_zero_of_inner {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F] {B : F →L[ℝ] F}
    (hB : (B : F →ₗ[ℝ] F).IsSymmetric) (h0 : ∀ u, 0 ≤ ⟪B u, u⟫_ℝ) {u : F} (hu : ⟪B u, u⟫_ℝ = 0) : B u = 0 := by
  have h := inner_sq_le hB h0 u (B u)
  rw [hu, zero_mul, real_inner_self_eq_norm_sq] at h
  have : ‖B u‖ = 0 := by
    by_contra hc
    have : 0 < ‖B u‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm hc)
    have : 0 < (‖B u‖ ^ 2) ^ 2 := by positivity
    linarith
  exact norm_eq_zero.mp this

/-- Curvatures `M i` of the factors, assembled on the shared state. -/
noncomputable def pullback (A : ∀ i, E →L[ℝ] G i) (M : ∀ i, G i →L[ℝ] G i) : E →L[ℝ] E := ∑ i, adjoint (A i) ∘L M i ∘L A i

theorem pullback_apply (A : ∀ i, E →L[ℝ] G i) (M : ∀ i, G i →L[ℝ] G i) (v : E) :
    pullback A M v = ∑ i, adjoint (A i) (M i (A i v)) := by
  rw [pullback, _root_.sum_apply]; rfl

theorem inner_pullback (A : ∀ i, E →L[ℝ] G i) (M : ∀ i, G i →L[ℝ] G i) (v w : E) :
    ⟪pullback A M v, w⟫_ℝ = ∑ i, ⟪M i (A i v), A i w⟫_ℝ := by
  rw [pullback_apply, sum_inner]
  exact sum_congr rfl fun i _ => adjoint_inner_left _ _ _

/-- **Rewiring.** Pulling back twice is pulling back along the composite. -/
theorem pullback_comp {E' : Type*} [NormedAddCommGroup E'] [InnerProductSpace ℝ E'] [CompleteSpace E'] (A : ∀ i, E →L[ℝ] G i)
    (M : ∀ i, G i →L[ℝ] G i) (B : E' →L[ℝ] E) : adjoint B ∘L pullback A M ∘L B = pullback (fun i => A i ∘L B) M := by
  refine ContinuousLinearMap.ext fun v => ext_inner_right ℝ fun w => ?_
  rw [inner_pullback]
  change ⟪adjoint B (pullback A M (B v)), w⟫_ℝ = _
  rw [adjoint_inner_left, inner_pullback]
  rfl

/-- **The kernel of the composite is the intersection of the pulled-back kernels**, for factors with `M i ≥ 0`. -/
theorem ker_pullback {A : ∀ i, E →L[ℝ] G i} {M : ∀ i, G i →L[ℝ] G i} (hM : ∀ i, (M i : G i →ₗ[ℝ] G i).IsSymmetric)
    (h0 : ∀ i u, 0 ≤ ⟪M i u, u⟫_ℝ) (v : E) : pullback A M v = 0 ↔ ∀ i, M i (A i v) = 0 := by
  constructor
  · intro h i
    have h1 := inner_pullback A M v v
    rw [h, inner_zero_left] at h1
    exact apply_eq_zero_of_inner (hM i) (h0 i) ((sum_eq_zero_iff_of_nonneg fun i _ => h0 i (A i v)).mp h1.symm i (mem_univ i))
  · intro h
    simp [pullback_apply, h]

/-- **Stacked rows**: `∑ (R i)ᵀ R i` vanishes exactly where every row does. -/
theorem ker_stack (R : ∀ i, E →L[ℝ] G i) (v : E) : pullback R (fun _ => .id ℝ _) v = 0 ↔ ∀ i, R i v = 0 :=
  ker_pullback (fun _ _ _ => rfl) (fun _ _ => real_inner_self_nonneg) v

/-! ### Assembling an energy -/

/-- The gradient of a wired energy. -/
theorem hasGradientAt_wired {f : ∀ i, G i → ℝ} {g : ∀ i, G i} (A : ∀ i, E →L[ℝ] G i) (b : ∀ i, G i) {x : E}
    (hf : ∀ i, HasGradientAt (f i) (g i) (A i x + b i)) :
    HasGradientAt (fun x => ∑ i, f i (A i x + b i)) (∑ i, adjoint (A i) (g i)) x := by
  have h : HasFDerivAt (fun x => ∑ i, f i (A i x + b i)) (∑ i, (InnerProductSpace.toDual ℝ (G i) (g i)).comp (A i)) x :=
    HasFDerivAt.fun_sum fun i _ => (hf i).hasFDerivAt.comp x ((A i).hasFDerivAt.add_const (b i))
  refine h.congr_fderiv (ContinuousLinearMap.ext fun v => ?_)
  rw [_root_.sum_apply, InnerProductSpace.toDual_apply_apply, sum_inner]
  exact sum_congr rfl fun i _ => (adjoint_inner_left (A i) v (g i)).symm

/-- The Hessian of a wired energy is the sum of the pulled-back Hessians. -/
theorem hasFDerivAt_wiredGradient {g : ∀ i, G i → G i} {H : ∀ i, G i →L[ℝ] G i} (A : ∀ i, E →L[ℝ] G i) (b : ∀ i, G i) {x : E}
    (hg : ∀ i, HasFDerivAt (g i) (H i) (A i x + b i)) :
    HasFDerivAt (fun x => ∑ i, adjoint (A i) (g i (A i x + b i))) (pullback A H) x :=
  HasFDerivAt.fun_sum fun i _ => (adjoint (A i)).hasFDerivAt.comp x ((hg i).comp x ((A i).hasFDerivAt.add_const (b i)))

omit [CompleteSpace E] in
/-- **Curvature bounds of the factors add up** to bounds of the composite. -/
theorem wired_bounds [CompleteSpace E] (A : ∀ i, E →L[ℝ] G i) {M M' : ∀ i, G i →L[ℝ] G i} (h : ∀ i u, ⟪M i u, u⟫_ℝ ≤ ⟪M' i u, u⟫_ℝ) (v : E) :
    ⟪pullback A M v, v⟫_ℝ ≤ ⟪pullback A M' v, v⟫_ℝ := by
  rw [inner_pullback, inner_pullback]
  exact sum_le_sum fun i _ => h i _

/-! ### The metric gradient step -/

section Step

omit [CompleteSpace E]

variable {L P : E →L[ℝ] E} {g : E → E} {H : E → E →L[ℝ] E} {m l : ℝ}

/-- The length of `v` in the metric `L`. -/
noncomputable def metricNorm (L : E →L[ℝ] E) (v : E) : ℝ := √⟪L v, v⟫_ℝ

theorem metricNorm_nonneg (L : E →L[ℝ] E) (v : E) : 0 ≤ metricNorm L v := Real.sqrt_nonneg _

theorem metricNorm_sq (h0 : ∀ u, 0 ≤ ⟪L u, u⟫_ℝ) (v : E) : metricNorm L v ^ 2 = ⟪L v, v⟫_ℝ := Real.sq_sqrt (h0 v)

/-- Cauchy–Schwarz for `B ≤ c L`. -/
theorem inner_le_of_le {B : E →L[ℝ] E} (hB : (B : E →ₗ[ℝ] E).IsSymmetric) (hB0 : ∀ u, 0 ≤ ⟪B u, u⟫_ℝ) (h0 : ∀ u, 0 ≤ ⟪L u, u⟫_ℝ)
    {c : ℝ} (hc : 0 ≤ c) (h : ∀ u, ⟪B u, u⟫_ℝ ≤ c * ⟪L u, u⟫_ℝ) (u v : E) :
    ⟪B u, v⟫_ℝ ≤ c * (metricNorm L u * metricNorm L v) := by
  refine le_of_sq_le_sq ?_ (mul_nonneg hc (mul_nonneg (metricNorm_nonneg _ _) (metricNorm_nonneg _ _)))
  calc _ ≤ ⟪B u, u⟫_ℝ * ⟪B v, v⟫_ℝ := inner_sq_le hB hB0 u v
    _ ≤ (c * ⟪L u, u⟫_ℝ) * (c * ⟪L v, v⟫_ℝ) := mul_le_mul (h u) (h v) (hB0 v) (mul_nonneg hc (h0 u))
    _ = _ := by rw [← metricNorm_sq h0, ← metricNorm_sq h0]; ring

theorem metricNorm_add_le (hL : (L : E →ₗ[ℝ] E).IsSymmetric) (h0 : ∀ u, 0 ≤ ⟪L u, u⟫_ℝ) (u v : E) :
    metricNorm L (u + v) ≤ metricNorm L u + metricNorm L v := by
  refine le_of_sq_le_sq ?_ (add_nonneg (metricNorm_nonneg _ _) (metricNorm_nonneg _ _))
  have h1 := inner_le_of_le hL h0 h0 zero_le_one (fun u => (one_mul _).ge) u v
  have h2 : ⟪L v, u⟫_ℝ = ⟪L u, v⟫_ℝ := (hL v u).trans (real_inner_comm _ _)
  rw [add_sq, metricNorm_sq h0, metricNorm_sq h0, metricNorm_sq h0, map_add, inner_add_left, inner_add_right, inner_add_right, h2]
  linarith

/-- **The metric gradient step has the Lipschitz constant `1 - m`** in the norm of `L`, if the Hessian lies between `m L` and `L`. It contracts if
`m > 0`, which is not assumed. Here `P` is the inverse of `L`: an exact solve. -/
theorem metricStep_contracts (hL : (L : E →ₗ[ℝ] E).IsSymmetric) (h0 : ∀ u, 0 ≤ ⟪L u, u⟫_ℝ) (hP : ∀ v, L (P v) = v)
    (hg : ∀ x, HasFDerivAt g (H x) x) (hH : ∀ x, (H x : E →ₗ[ℝ] E).IsSymmetric) (hm : m ≤ 1)
    (hlow : ∀ x v, m * ⟪L v, v⟫_ℝ ≤ ⟪H x v, v⟫_ℝ) (hup : ∀ x v, ⟪H x v, v⟫_ℝ ≤ ⟪L v, v⟫_ℝ) (x y : E) :
    metricNorm L ((x - P (g x)) - (y - P (g y))) ≤ (1 - m) * metricNorm L (x - y) := by
  set v := x - y with hv
  set u := (x - P (g x)) - (y - P (g y)) with hu
  -- the component of the step along `L u`, on the segment from `y` to `x`
  let φ : ℝ → ℝ := fun t => ⟪L u, (y + t • v) - P (g (y + t • v))⟫_ℝ
  have hφ : ∀ t, HasDerivAt φ ⟪(L - H (y + t • v)) v, u⟫_ℝ t := fun t => by
    have h1 : HasDerivAt (fun t : ℝ => y + t • v) v t := by
      simpa using ((hasDerivAt_id t).smul_const v).const_add y
    have h2 : HasDerivAt (fun t : ℝ => g (y + t • v)) (H (y + t • v) v) t := (hg _).comp_hasDerivAt t h1
    have h3 : HasDerivAt (fun t : ℝ => P (g (y + t • v))) (P (H (y + t • v) v)) t := P.hasFDerivAt.comp_hasDerivAt t h2
    have h4 := (innerSL ℝ (L u)).hasFDerivAt.comp_hasDerivAt t (h1.sub h3)
    refine h4.congr_deriv ?_
    change ⟪L u, v - P (H (y + t • v) v)⟫_ℝ = ⟪L v - H (y + t • v) v, u⟫_ℝ
    have h5 : ∀ w, ⟪L u, w⟫_ℝ = ⟪L w, u⟫_ℝ := fun w => (hL u w).trans (real_inner_comm _ _)
    rw [h5, map_sub, hP]
  obtain ⟨t, -, ht⟩ := exists_hasDerivAt_eq_slope φ _ zero_lt_one (fun t _ => (hφ t).continuousAt.continuousWithinAt) fun t _ => hφ t
  have h1 : φ 1 - φ 0 = metricNorm L u ^ 2 := by
    rw [metricNorm_sq h0]
    simp only [φ, one_smul, zero_smul, add_zero, ← inner_sub_right]
    congr 1
    rw [hu, hv]; simp
  rw [h1, sub_zero, div_one] at ht
  have hB : ((L - H (y + t • v) : E →L[ℝ] E) : E →ₗ[ℝ] E).IsSymmetric := fun a b => by
    change ⟪L a - H (y + t • v) a, b⟫_ℝ = ⟪a, L b - H (y + t • v) b⟫_ℝ
    rw [inner_sub_left, inner_sub_right]
    exact congrArg₂ _ (hL a b) (hH _ a b)
  have hf : ∀ a, ⟪(L - H (y + t • v)) a, a⟫_ℝ = ⟪L a, a⟫_ℝ - ⟪H (y + t • v) a, a⟫_ℝ := fun a => inner_sub_left _ _ _
  have h2 := inner_le_of_le hB (fun a => by rw [hf]; linarith [hup (y + t • v) a]) h0 (sub_nonneg.mpr hm)
    (fun a => by rw [hf]; linarith [hlow (y + t • v) a]) v u
  rw [ht] at h2
  rcases (metricNorm_nonneg L u).eq_or_lt with h3 | h3
  · rw [← h3]; exact mul_nonneg (sub_nonneg.mpr hm) (metricNorm_nonneg _ _)
  · refine le_of_mul_le_mul_right ?_ h3
    nlinarith

/-- **The convergence guarantee.** With `L ≥ l > 0` and curvature between `m L` and `L`, `0 < m`, there is exactly one stationary point. It is
the global minimum of the energy, the steps converge to it at the rate `1 - m`, and the length of a step over `m` bounds the distance to it. -/
theorem exists_minimiser [CompleteSpace E] {f : E → ℝ} (hL : (L : E →ₗ[ℝ] E).IsSymmetric) (hl : 0 < l) (h0 : ∀ u, l * ‖u‖ ^ 2 ≤ ⟪L u, u⟫_ℝ)
    (hP : ∀ v, L (P v) = v) (hf : ∀ x, HasGradientAt f (g x) x) (hg : ∀ x, HasFDerivAt g (H x) x)
    (hH : ∀ x, (H x : E →ₗ[ℝ] E).IsSymmetric) (hm0 : 0 < m) (hm : m ≤ 1)
    (hlow : ∀ x v, m * ⟪L v, v⟫_ℝ ≤ ⟪H x v, v⟫_ℝ) (hup : ∀ x v, ⟪H x v, v⟫_ℝ ≤ ⟪L v, v⟫_ℝ) :
    ∃ z, g z = 0 ∧ (∀ y, g y = 0 → y = z) ∧ (∀ x, f z ≤ f x) ∧ ∀ x,
      metricNorm L (x - z) ≤ metricNorm L (P (g x)) / m ∧
      (∀ n, metricNorm L ((fun x => x - P (g x))^[n] x - z) ≤ (1 - m) ^ n * metricNorm L (x - z)) ∧
      Tendsto (fun n => (fun x => x - P (g x))^[n] x) atTop (𝓝 z) := by
  have h00 : ∀ u, 0 ≤ ⟪L u, u⟫_ℝ := fun u => (by positivity : (0 : ℝ) ≤ l * ‖u‖ ^ 2).trans (h0 u)
  obtain ⟨z, -, hz, huniq, hrun⟩ := exists_fixedPoint_of_gauge (s := Set.univ) (T := fun x => x - P (g x)) isClosed_univ.isComplete
    ⟨0, trivial⟩ (Set.mapsTo_univ _ _) (fun x y => metricNorm L (x - y)) (q := 1 - m) (C := (√l)⁻¹) (C' := √‖L‖)
    (by linarith) (by linarith) (by positivity) (fun _ _ => metricNorm_nonneg _ _)
    (fun x y => by
      rw [dist_eq_norm, inv_mul_eq_div, le_div_iff₀ (Real.sqrt_pos.mpr hl)]
      refine Real.le_sqrt_of_sq_le ?_
      rw [mul_pow, Real.sq_sqrt hl.le, mul_comm]
      exact h0 _)
    (fun x y => by
      rw [dist_eq_norm]
      refine Real.sqrt_le_iff.mpr ⟨by positivity, ?_⟩
      rw [mul_pow, Real.sq_sqrt (norm_nonneg _)]
      calc _ ≤ ‖L (x - y)‖ * ‖x - y‖ := real_inner_le_norm _ _
        _ ≤ ‖L‖ * ‖x - y‖ * ‖x - y‖ := by gcongr; exact L.le_opNorm _
        _ = _ := by ring)
    (fun x y w => by
      have := metricNorm_add_le hL h00 (x - y) (y - w)
      rwa [sub_add_sub_cancel] at this)
    fun x _ y _ => metricStep_contracts hL h00 hP hg hH hm hlow hup x y
  have hzero : ∀ y, y - P (g y) = y ↔ g y = 0 := fun y => by
    rw [sub_eq_self]
    refine ⟨fun h => ?_, fun h => by rw [h, map_zero]⟩
    rw [← hP (g y), h, map_zero]
  refine ⟨z, (hzero z).mp hz, fun y hy => huniq y trivial ((hzero y).mpr hy), fun x => ?_, fun x => ?_⟩
  · -- the energy grows along the segment from `z`
    have h1 : ∀ t : ℝ, HasDerivAt (fun t : ℝ => z + t • (x - z)) (x - z) t := fun t => by
      simpa using ((hasDerivAt_id t).smul_const (x - z)).const_add z
    have h2 : ∀ t : ℝ, HasDerivAt (fun t : ℝ => f (z + t • (x - z))) ⟪g (z + t • (x - z)), x - z⟫_ℝ t := fun t =>
      (hf _).hasFDerivAt.comp_hasDerivAt t (h1 t)
    have h3 : ∀ t : ℝ, HasDerivAt (fun t : ℝ => ⟪g (z + t • (x - z)), x - z⟫_ℝ) ⟪H (z + t • (x - z)) (x - z), x - z⟫_ℝ t := fun t => by
      simpa using ((hg _).comp_hasDerivAt t (h1 t)).inner ℝ (hasDerivAt_const t (x - z))
    obtain ⟨t, ht, h4⟩ := exists_hasDerivAt_eq_slope _ _ zero_lt_one (fun t _ => (h2 t).continuousAt.continuousWithinAt) fun t _ => h2 t
    obtain ⟨c, hc, h5⟩ := exists_hasDerivAt_eq_slope _ _ ht.1 (fun t _ => (h3 t).continuousAt.continuousWithinAt) fun t _ => h3 t
    have h6 : 0 ≤ ⟪H (z + c • (x - z)) (x - z), x - z⟫_ℝ := (mul_nonneg hm0.le (h00 _)).trans (hlow _ _)
    rw [h5, le_div_iff₀ (by linarith [ht.1])] at h6
    simp only [zero_smul, add_zero, (hzero z).mp hz, inner_zero_left, zero_mul, sub_zero] at h6
    rw [h4] at h6
    simpa using h6
  · have h1 := hrun x trivial
    refine ⟨?_, h1.2.1, h1.2.2⟩
    have := h1.1
    rwa [sub_sub_cancel, sub_sub_cancel] at this

end Step

/-! ### Three variables and an anchor -/

/-- The energy `((x - y)² + (y - z)² + (z - 1)²) / 2`. -/
noncomputable def chain (x y z : ℝ) : ℝ := ((x - y) ^ 2 + (y - z) ^ 2 + (z - 1) ^ 2) / 2

/-- **One minimiser**, although every term alone is flat in two directions. -/
theorem chain_eq_zero_iff (x y z : ℝ) : 0 ≤ chain x y z ∧ (chain x y z = 0 ↔ x = 1 ∧ y = 1 ∧ z = 1) := by
  refine ⟨by unfold chain; positivity, fun h => ?_, ?_⟩
  · unfold chain at h
    have h1 : z - 1 = 0 := by nlinarith [sq_nonneg (x - y), sq_nonneg (y - z), sq_nonneg (z - 1)]
    have h2 : y - z = 0 := by nlinarith [sq_nonneg (x - y), sq_nonneg (y - z), sq_nonneg (z - 1)]
    have h3 : x - y = 0 := by nlinarith [sq_nonneg (x - y), sq_nonneg (y - z), sq_nonneg (z - 1)]
    exact ⟨by linarith, by linarith, by linarith⟩
  · rintro ⟨rfl, rfl, rfl⟩; norm_num [chain]

/-- **Without the anchor** a common translation changes nothing. -/
theorem chain_translate (x y z c : ℝ) :
    chain (x + c) (y + c) (z + c) - (z + c - 1) ^ 2 / 2 = chain x y z - (z - 1) ^ 2 / 2 := by
  unfold chain; ring

end Lenticulum.CurvatureWiring
