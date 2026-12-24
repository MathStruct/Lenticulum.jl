import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.LinearAlgebra.Matrix.Notation

/-!
# The adjoint gradient with tolerances, and with another Jacobian

`vault/Relation Learners/Backpropagation through Implicit Inference.md` §6 and §9. An answer `z⋆` is a root of a
residual `r` (its free part, at a fixed query), and the gradient of a loss `ℓ(z⋆)` in the inputs is
`c(z⋆) + B(z⋆)ᵀ λ⋆` with `J(z⋆)ᵀ λ⋆ = -∇ℓ(z⋆)`. Here `J` and `B` are the derivatives of `r` in the state and in
the inputs, and `c` is the part of the gradient that does not go through the free state.

* `norm_sub_root_le`: a state with residual `δ` is within `δ / μ` of the root, if `J ≥ μ` between them.
* `norm_adjoint_error_le`, `norm_gradient_error_le`: with a residual `δ` in the answer and `η` in the adjoint
  equation, the error of the gradient is at most a constant times `δ` plus a constant times `η`, explicitly.
* `norm_surrogate_error_le`, `inner_surrogate_pos`: the same for an adjoint solve with another Jacobian, and
  when the surrogate gradient is still a descent direction.
* `surrogate_not_descent`: that the other Jacobian is close to the right one is not enough for this. How close
  it has to be depends on `B` and on the size of the gradient.
-/

open ContinuousLinearMap
open scoped InnerProductSpace

namespace Lenticulum.AdjointError

variable {H P : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]
  [NormedAddCommGroup P] [InnerProductSpace ℝ P] [CompleteSpace P]

/-- `J ≥ μ`: the symmetric part of `J` is at least `μ`. With `μ > 0` this is the code's `stable`, with a
margin. -/
def Coercive (μ : ℝ) (J : H →L[ℝ] H) : Prop := ∀ v, μ * ‖v‖ ^ 2 ≤ ⟪v, J v⟫_ℝ

omit [CompleteSpace H] in
theorem le_of_mul_sq_le {μ x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) (h : μ * x ^ 2 ≤ x * y) : μ * x ≤ y := by
  rcases hx.eq_or_lt with rfl | hx
  · simpa using hy
  · exact le_of_mul_le_mul_left (by linarith [h, sq x]) hx

/-- The adjoint of a coercive map is bounded below. -/
theorem Coercive.mul_norm_le_adjoint {μ : ℝ} {J : H →L[ℝ] H} (h : Coercive μ J) (l : H) :
    μ * ‖l‖ ≤ ‖adjoint J l‖ := by
  refine le_of_mul_sq_le (norm_nonneg _) (norm_nonneg _) ((h l).trans ?_)
  rw [← adjoint_inner_left, mul_comm]
  exact real_inner_le_norm _ _

omit [CompleteSpace H] in
/-- **The error of the answer is at most its residual over the margin of stability.** -/
theorem norm_sub_root_le {r : H → H} {J : H → H →L[ℝ] H} {μ : ℝ} (hμ : 0 < μ) {z zs : H}
    (hr : ∀ y ∈ segment ℝ zs z, HasFDerivAt r (J y) y) (hJ : ∀ y ∈ segment ℝ zs z, Coercive μ (J y))
    (h0 : r zs = 0) : ‖z - zs‖ ≤ ‖r z‖ / μ := by
  rw [le_div_iff₀' hμ]
  refine le_of_mul_sq_le (norm_nonneg _) (norm_nonneg _) ?_
  set v := z - zs with hv
  have hseg : ∀ t ∈ Set.Icc (0 : ℝ) 1, zs + t • v ∈ segment ℝ zs z := fun t ht => by
    rw [segment_eq_image']; exact ⟨t, ht, rfl⟩
  have hd : ∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => ⟪v, r (zs + t • v)⟫_ℝ)
      ⟪v, J (zs + t • v) v⟫_ℝ t := by
    intro t ht
    have h1 : HasDerivAt (fun t : ℝ => zs + t • v) v t := by
      simpa using ((hasDerivAt_id t).smul_const v).const_add zs
    have h2 := (hr _ (hseg t ht)).comp_hasDerivAt t h1
    simpa using (hasDerivAt_const t v).inner ℝ h2
  obtain ⟨t, ht, h1⟩ := exists_hasDerivAt_eq_slope _ _ (zero_lt_one' ℝ)
    (fun t ht => (hd t ht).continuousAt.continuousWithinAt) fun t ht => hd t (Set.Ioo_subset_Icc_self ht)
  have h2 := hJ _ (hseg t (Set.Ioo_subset_Icc_self ht)) v
  rw [h1] at h2
  simp only [one_smul, zero_smul, add_zero, h0, inner_zero_right, sub_zero, div_one, hv,
    add_sub_cancel] at h2
  exact h2.trans (real_inner_le_norm _ _)

/-- **The error of the adjoint state.** `J`, `a` are the Jacobian and the loss gradient at the computed answer,
`Js`, `as` those at the root; `l` solves the adjoint equation up to `η`. -/
theorem norm_adjoint_error_le {μ : ℝ} (hμ : 0 < μ) {J Js : H →L[ℝ] H} (hJ : Coercive μ J) (hJs : Coercive μ Js)
    {a as l ls : H} (hs : adjoint Js ls = -as) :
    ‖l - ls‖ ≤ (‖adjoint J l + a‖ + ‖a - as‖ + ‖J - Js‖ * (‖as‖ / μ)) / μ := by
  have hls : ‖ls‖ ≤ ‖as‖ / μ := by
    rw [le_div_iff₀' hμ]
    simpa [hs] using hJs.mul_norm_le_adjoint ls
  rw [le_div_iff₀' hμ]
  refine (hJ.mul_norm_le_adjoint _).trans ?_
  have h1 : adjoint J (l - ls) = (adjoint J l + a) - (a - as) - adjoint (J - Js) ls := by
    simp only [map_sub, sub_apply, hs]
    abel
  rw [h1]
  refine (norm_sub_le _ _).trans (add_le_add (norm_sub_le _ _) ?_)
  refine (le_opNorm _ _).trans ?_
  rw [LinearIsometryEquiv.norm_map]
  gcongr

/-- **The error of the adjoint gradient with tolerances** (compare Pedregosa 2016). The computed answer `z` has
the residual `r z`, and the computed adjoint state `l` has the residual `adjoint (J z) l + a z`; `zs`, `ls` are
the exact ones. Between `zs` and `z` the residual has the derivative `J ≥ μ`; from `zs` to `z` the Jacobian, the
loss gradient, `B` and `c` change by at most `LJ`, `La`, `LB`, `Lc` times the distance. -/
theorem norm_gradient_error_le {r : H → H} {J : H → H →L[ℝ] H} {B : H → P →L[ℝ] H} {a : H → H} {c : H → P}
    {μ LJ La LB Lc : ℝ} (hμ : 0 < μ) (hLJ : 0 ≤ LJ) (hLa : 0 ≤ La) (hLB : 0 ≤ LB) (hLc : 0 ≤ Lc) {z zs l ls : H}
    (hr : ∀ y ∈ segment ℝ zs z, HasFDerivAt r (J y) y) (hJ : ∀ y ∈ segment ℝ zs z, Coercive μ (J y))
    (h0 : r zs = 0) (hls : adjoint (J zs) ls = -a zs)
    (h1 : ‖J z - J zs‖ ≤ LJ * ‖z - zs‖) (h2 : ‖a z - a zs‖ ≤ La * ‖z - zs‖)
    (h3 : ‖B z - B zs‖ ≤ LB * ‖z - zs‖) (h4 : ‖c z - c zs‖ ≤ Lc * ‖z - zs‖) :
    ‖(c z + adjoint (B z) l) - (c zs + adjoint (B zs) ls)‖ ≤
      (Lc + LB * (‖a zs‖ / μ) + ‖B z‖ * (La + LJ * (‖a zs‖ / μ)) / μ) * (‖r z‖ / μ) +
        ‖B z‖ / μ * ‖adjoint (J z) l + a z‖ := by
  have hd := norm_sub_root_le hμ hr hJ h0
  have hlsn : ‖ls‖ ≤ ‖a zs‖ / μ := by
    rw [le_div_iff₀' hμ]
    simpa [hls] using (hJ zs (left_mem_segment ℝ _ _)).mul_norm_le_adjoint ls
  have hl := norm_adjoint_error_le hμ (hJ z (right_mem_segment ℝ _ _)) (hJ zs (left_mem_segment ℝ _ _))
    (a := a z) (l := l) hls
  set D := ‖r z‖ / μ
  set M := ‖a zs‖ / μ
  set η := ‖adjoint (J z) l + a z‖
  have hM : 0 ≤ M := by positivity
  have e : (c z + adjoint (B z) l) - (c zs + adjoint (B zs) ls) =
      (c z - c zs) + adjoint (B z) (l - ls) + adjoint (B z - B zs) ls := by
    simp only [map_sub, sub_apply]
    abel
  have hl' : ‖l - ls‖ ≤ (η + La * D + LJ * D * M) / μ := by
    refine hl.trans ?_
    gcongr
    · exact h2.trans (by gcongr)
    · exact h1.trans (by gcongr)
  have n1 : ‖c z - c zs‖ ≤ Lc * D := h4.trans (by gcongr)
  have n2 : ‖adjoint (B z) (l - ls)‖ ≤ ‖B z‖ * ((η + La * D + LJ * D * M) / μ) := by
    refine (le_opNorm _ _).trans ?_
    rw [LinearIsometryEquiv.norm_map]
    gcongr
  have n3 : ‖adjoint (B z - B zs) ls‖ ≤ LB * D * M := by
    refine (le_opNorm _ _).trans ?_
    rw [LinearIsometryEquiv.norm_map]
    gcongr
    exact h3.trans (by gcongr)
  rw [e]
  refine (norm_add₃_le.trans (add_le_add (add_le_add n1 n2) n3)).trans (le_of_eq ?_)
  field_simp
  ring

/-! ### Another Jacobian in the backward pass -/

/-- The bias of the adjoint state when the Jacobian `Jb` is used instead of `J`. -/
theorem norm_surrogate_error_le {μ μb : ℝ} (hμ : 0 < μ) (hμb : 0 < μb) {J Jb : H →L[ℝ] H}
    (hJ : Coercive μ J) (hJb : Coercive μb Jb) {a l lb : H} (hl : adjoint J l = -a) (hlb : adjoint Jb lb = -a) :
    ‖lb - l‖ ≤ ‖Jb - J‖ * (‖a‖ / μ) / μb := by
  have hln : ‖l‖ ≤ ‖a‖ / μ := by
    rw [le_div_iff₀' hμ]
    simpa [hl] using hJ.mul_norm_le_adjoint l
  rw [le_div_iff₀' hμb]
  refine (hJb.mul_norm_le_adjoint _).trans ?_
  have h1 : adjoint Jb (lb - l) = -adjoint (Jb - J) l := by
    simp only [map_sub, sub_apply, hl, hlb]
    abel
  rw [h1, norm_neg]
  refine (le_opNorm _ _).trans ?_
  rw [LinearIsometryEquiv.norm_map]
  gcongr

/-- **When the surrogate gradient is a descent direction**: if the bias of the adjoint state, times `‖B‖`, is
smaller than the gradient itself. -/
theorem inner_surrogate_pos {μ μb : ℝ} (hμ : 0 < μ) (hμb : 0 < μb) {J Jb : H →L[ℝ] H}
    (hJ : Coercive μ J) (hJb : Coercive μb Jb) {B : P →L[ℝ] H} {a l lb : H} (hl : adjoint J l = -a)
    (hlb : adjoint Jb lb = -a) (h : ‖B‖ * (‖Jb - J‖ * (‖a‖ / μ) / μb) < ‖adjoint B l‖) :
    0 < ⟪adjoint B lb, adjoint B l⟫_ℝ := by
  have h1 := norm_surrogate_error_le hμ hμb hJ hJb hl hlb
  have h2 : ‖adjoint B (lb - l)‖ < ‖adjoint B l‖ := by
    refine lt_of_le_of_lt ((le_opNorm _ _).trans ?_) h
    rw [LinearIsometryEquiv.norm_map]
    gcongr
  have h3 : adjoint B lb = adjoint B l + adjoint B (lb - l) := by simp
  have h4 := neg_le_of_abs_le (abs_real_inner_le_norm (adjoint B (lb - l)) (adjoint B l))
  have h5 : 0 < ‖adjoint B l‖ := (norm_nonneg _).trans_lt h2
  rw [h3, inner_add_left, real_inner_self_eq_norm_sq]
  nlinarith

open Matrix in
/-- **A Jacobian close to the right one is not enough.** For every `ε` in `(0, 1)`: the right Jacobian is the
identity, the other one is symmetric with all entries within `ε` of it (and positive definite, with the
eigenvalues `1 ± ε`), and for some `B : ℝ → ℝ²`, written as the row `b` of `Bᵀ`, the surrogate gradient
`b ⬝ᵥ lb` points against the exact one, `b ⬝ᵥ l`. -/
theorem surrogate_not_descent {ε : ℝ} (h0 : 0 < ε) (h1 : ε < 1) :
    ∃ a l lb b : Fin 2 → ℝ, (1 : Matrix (Fin 2) (Fin 2) ℝ)ᵀ *ᵥ l = -a ∧ !![1, -ε; -ε, 1]ᵀ *ᵥ lb = -a ∧
      (b ⬝ᵥ lb) * (b ⬝ᵥ l) < 0 := by
  have h2 : 0 < 1 - ε ^ 2 := by nlinarith
  refine ⟨![-1, 0], ![1, 0], ![1 / (1 - ε ^ 2), ε / (1 - ε ^ 2)], ![1, -(2 / ε)], ?_, ?_, ?_⟩
  · ext i; fin_cases i <;> simp
  · ext i
    fin_cases i
    · simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two]
      field_simp
      ring
    · simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two]
      field_simp
      ring
  · have e : (![1, -(2 / ε)] ⬝ᵥ ![1 / (1 - ε ^ 2), ε / (1 - ε ^ 2)]) * (![1, -(2 / ε)] ⬝ᵥ ![1, 0]) =
        -(1 / (1 - ε ^ 2)) := by
      simp [dotProduct, Fin.sum_univ_two]
      field_simp
      ring
    rw [e]
    exact neg_neg_of_pos (by positivity)

end Lenticulum.AdjointError
