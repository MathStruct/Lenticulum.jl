import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Analysis.InnerProductSpace.Spectrum
import Mathlib.LinearAlgebra.Matrix.SchurComplement
import Mathlib.LinearAlgebra.QuadraticForm.Signature

/-!
# The inertia of a positive matrix minus a small Gram matrix

`vault/Design/Curvature of Soft Switches.md` §1–§3, the linear algebra. A soft switch has the Hessian
`H = A - U Uᵀ`, where `A` is the mean Hessian of the branches and `U` has one column for each branch
(`SoftSwitch.lean`). With `A W = U` the *switch matrix* is `S = 1 - Uᵀ W`.

* `negCount T`: the largest dimension of a subspace on which `⟪T x, x⟫` is negative, Mathlib's `sigNeg`. For a
  symmetric `T` it is the number of negative eigenvalues (`negCount_eq_card`).
* `negCount_downdate_le`, `negCount_sub_sum_le`: for `A ≥ 0` at most `K - 1` negative directions for a switch with `K`
  branches, and at most the sum of these numbers for several switches.
* `negCount_downdate`, `finrank_ker_downdate`, `posDef_downdate_iff`: `H` and `S` have the same number of negative
  directions if `A` is symmetric and `A ≥ 0`, and the same nullity if `A` is injective; if `A` is symmetric and `A > 0`, one is
  positive definite if and only if the other is. For `A = 0`, `U = W = 0` only the first holds: `H = 0` and `S = 1`.
* `downdate_ge_of_margin`: `S ≥ γ` gives `H ≥ γ A`. `downdate_solve`: a solve with `H` from one with `S`.
  `det_downdate`: `det H = det A * det S`.
* `norm_switch_sub_le`, `negCount_eq_of_certificate`: from an approximate `W`, a bound on the error of `S`, and the
  exact number of negative directions of `H` if no eigenvalue of the symmetric part of the computed `S` is within that bound of 0. The arithmetic is exact:
  rounding is not covered.
-/

open Module ContinuousLinearMap
open scoped InnerProductSpace

namespace Lenticulum.SwitchInertia

variable {E G : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [NormedAddCommGroup G] [InnerProductSpace ℝ G] [FiniteDimensional ℝ G]

/-! ### Counting negative directions -/

/-- The quadratic form `x ↦ ⟪T x, x⟫`. -/
noncomputable def quad (T : E →L[ℝ] E) : QuadraticForm ℝ E :=
  LinearMap.BilinMap.toQuadraticMap ((innerₗ E).comp (T : E →ₗ[ℝ] E))

omit [FiniteDimensional ℝ E] in
@[simp] theorem quad_apply (T : E →L[ℝ] E) (x : E) : quad T x = ⟪T x, x⟫_ℝ := rfl

omit [FiniteDimensional ℝ E] in
theorem inner_sub_smul_id (T : E →L[ℝ] E) (c : ℝ) (x : E) :
    ⟪(T - c • ContinuousLinearMap.id ℝ E) x, x⟫_ℝ = ⟪T x, x⟫_ℝ - c * ‖x‖ ^ 2 := by
  change ⟪T x - c • x, x⟫_ℝ = _
  rw [inner_sub_left, real_inner_smul_left, real_inner_self_eq_norm_sq]

/-- The largest dimension of a subspace on which `⟪T x, x⟫` is negative, except at 0. -/
noncomputable def negCount (T : E →L[ℝ] E) : ℕ := sigNeg (quad T)

theorem le_negCount {T : E →L[ℝ] E} {V : Submodule ℝ E} (hV : ∀ x ∈ V, x ≠ 0 → ⟪T x, x⟫_ℝ < 0) :
    finrank ℝ V ≤ negCount T := by
  refine le_sigNeg_of_negDef _ fun x hx => ?_
  have := hV x x.2 (by simpa using hx)
  simpa using this

theorem exists_negCount (T : E →L[ℝ] E) :
    ∃ V : Submodule ℝ E, finrank ℝ V = negCount T ∧ ∀ x ∈ V, x ≠ 0 → ⟪T x, x⟫_ℝ < 0 := by
  obtain ⟨V, h1, h2⟩ := exists_finrank_eq_sigNeg_and_negDef (quad T)
  refine ⟨V, h1, fun x hx h0 => ?_⟩
  have := h2 ⟨x, hx⟩ (by simpa using h0)
  simpa using this

/-- A linear map that keeps negative directions negative does not lose any. -/
theorem negCount_le_of_map {T : E →L[ℝ] E} {S : G →L[ℝ] G} (f : E →ₗ[ℝ] G)
    (h : ∀ x, ⟪T x, x⟫_ℝ < 0 → ⟪S (f x), f x⟫_ℝ < 0) : negCount T ≤ negCount S := by
  obtain ⟨V, h1, h2⟩ := exists_negCount T
  have hinj : Function.Injective (f.domRestrict V) := by
    rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
    intro x hx
    by_contra h0
    have h3 := h x (h2 x x.2 (by simpa using h0))
    rw [show f x = 0 from hx] at h3
    simp at h3
  rw [← h1, ← LinearMap.finrank_range_of_inj hinj]
  refine le_negCount ?_
  rintro _ ⟨x, rfl⟩ h0
  refine h x (h2 x x.2 fun h3 => h0 ?_)
  simp [LinearMap.domRestrict_apply, h3]

/-- If `T` is nonnegative on the kernel of `L`, it has at most `rank L` negative directions. -/
theorem negCount_le_finrank_range {T : E →L[ℝ] E} {F : Type*} [AddCommGroup F] [Module ℝ F] (L : E →ₗ[ℝ] F)
    (h : ∀ x, L x = 0 → 0 ≤ ⟪T x, x⟫_ℝ) : negCount T ≤ finrank ℝ (LinearMap.range L) := by
  obtain ⟨V, h1, h2⟩ := exists_negCount T
  have hinj : Function.Injective (L.domRestrict V) := by
    rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
    intro x hx
    by_contra h0
    exact absurd (h x hx) (not_le.mpr (h2 x x.2 (by simpa using h0)))
  rw [← h1, ← LinearMap.finrank_range_of_inj hinj]
  refine Submodule.finrank_mono ?_
  rintro _ ⟨x, rfl⟩
  exact ⟨x, rfl⟩

/-- **The negative directions of `T - c` are the eigenvalues of `T` below `c`**, for a symmetric `T`. -/
theorem negCount_sub_eq_card {T : E →L[ℝ] E} (hT : (T : E →ₗ[ℝ] E).IsSymmetric) {n : ℕ} (hn : finrank ℝ E = n) (c : ℝ) :
    negCount (T - c • ContinuousLinearMap.id ℝ E) = {i | hT.eigenvalues hn i < c}.ncard := by
  have h := QuadraticForm.sigNeg_of_equiv_weightedSumSquares
    (Q := quad (T - c • ContinuousLinearMap.id ℝ E)) (w := fun i => hT.eigenvalues hn i - c)
    ⟨{ ((hT.eigenvectorBasis hn).repr.toLinearEquiv.trans (WithLp.linearEquiv 2 ℝ (Fin n → ℝ))) with
      map_app' := fun x => by
        have h1 : ⟪T x, x⟫_ℝ = ∑ i, hT.eigenvalues hn i * ((hT.eigenvectorBasis hn).repr x i) ^ 2 := by
          rw [← (hT.eigenvectorBasis hn).repr.inner_map_map, PiLp.inner_apply]
          refine Finset.sum_congr rfl fun i _ => ?_
          have := hT.eigenvectorBasis_apply_self_apply hn x i
          simp only [ContinuousLinearMap.coe_coe] at this
          rw [this]
          simp only [RCLike.ofReal_real_eq_id, id_eq, RCLike.inner_apply, conj_trivial]; ring
        have h2 : ‖x‖ ^ 2 = ∑ i, ((hT.eigenvectorBasis hn).repr x i) ^ 2 := by
          rw [← (hT.eigenvectorBasis hn).repr.norm_map, EuclideanSpace.norm_sq_eq]
          simp
        rw [quad_apply, inner_sub_smul_id, h1, h2, Finset.mul_sum, ← Finset.sum_sub_distrib]
        refine (QuadraticMap.weightedSumSquares_apply _ _).trans (Finset.sum_congr rfl fun i _ => ?_)
        change (hT.eigenvalues hn i - c) • ((hT.eigenvectorBasis hn).repr x i * (hT.eigenvectorBasis hn).repr x i) = _
        rw [smul_eq_mul]; ring }⟩
  simpa [negCount, sub_neg] using h

/-- The number of negative eigenvalues, for a symmetric `T`. -/
theorem negCount_eq_card {T : E →L[ℝ] E} (hT : (T : E →ₗ[ℝ] E).IsSymmetric) {n : ℕ} (hn : finrank ℝ E = n) :
    negCount T = {i | hT.eigenvalues hn i < 0}.ncard := by
  simpa using negCount_sub_eq_card hT hn 0

/-! ### At most one direction less than there are branches -/

/-- The downdate `A - U Uᵀ`, the Hessian of a soft switch. -/
noncomputable def downdate (A : E →L[ℝ] E) (U : G →L[ℝ] E) : E →L[ℝ] E := A - U ∘L adjoint U

theorem inner_downdate (A : E →L[ℝ] E) (U : G →L[ℝ] E) (x : E) :
    ⟪downdate A U x, x⟫_ℝ = ⟪A x, x⟫_ℝ - ‖adjoint U x‖ ^ 2 := by
  change ⟪A x - U (adjoint U x), x⟫_ℝ = _
  rw [inner_sub_left, ← adjoint_inner_right U, real_inner_self_eq_norm_sq]

/-- In a direction that `A` does not see, the curvature is `-‖Uᵀ v‖²`. -/
theorem inner_downdate_of_apply_eq_zero {A : E →L[ℝ] E} (U : G →L[ℝ] E) {v : E} (hv : A v = 0) :
    ⟪downdate A U v, v⟫_ℝ = -‖adjoint U v‖ ^ 2 := by
  simp [inner_downdate, hv]

/-- A linear relation between the columns of `U` lowers the rank of `Uᵀ`. -/
theorem finrank_range_adjoint_add_one_le {U : G →L[ℝ] E} {q : G} (hq : q ≠ 0) (hU : U q = 0) :
    finrank ℝ (LinearMap.range (adjoint U : E →ₗ[ℝ] G)) + 1 ≤ finrank ℝ G := by
  have h1 : LinearMap.range (adjoint U : E →ₗ[ℝ] G) ≤ (ℝ ∙ q)ᗮ := by
    rintro _ ⟨x, rfl⟩
    rw [Submodule.mem_orthogonal_singleton_iff_inner_right]
    change ⟪q, adjoint U x⟫_ℝ = 0
    rw [adjoint_inner_right, hU, inner_zero_left]
  have h2 := Submodule.finrank_add_finrank_orthogonal (ℝ ∙ q)
  rw [finrank_span_singleton hq] at h2
  have := Submodule.finrank_mono h1
  omega

/-- **Several switches.** If `A ≥ 0` and the columns of every `V j` have a linear relation, `A - ∑ V j (V j)ᵀ` has at
most `∑ (K j - 1)` negative directions, where `V j` has `K j` columns. -/
theorem negCount_sub_sum_le {J : Type*} [Fintype J] {G : J → Type*} [∀ j, NormedAddCommGroup (G j)]
    [∀ j, InnerProductSpace ℝ (G j)] [∀ j, FiniteDimensional ℝ (G j)] {A : E →L[ℝ] E} (hA : ∀ x, 0 ≤ ⟪A x, x⟫_ℝ)
    {V : ∀ j, G j →L[ℝ] E} {q : ∀ j, G j} (hq : ∀ j, q j ≠ 0) (hV : ∀ j, V j (q j) = 0) :
    negCount (A - ∑ j, V j ∘L adjoint (V j)) ≤ ∑ j, (finrank ℝ (G j) - 1) := by
  let L : E →ₗ[ℝ] ∀ j, LinearMap.range (adjoint (V j) : E →ₗ[ℝ] G j) :=
    LinearMap.pi fun j => (adjoint (V j) : E →ₗ[ℝ] G j).rangeRestrict
  refine (negCount_le_finrank_range L fun x hx => ?_).trans ((Submodule.finrank_le _).trans ?_)
  · have h : ∀ j, adjoint (V j) x = 0 := fun j => congrArg Subtype.val (congrFun hx j)
    simpa [h] using hA x
  · rw [finrank_pi_fintype]
    refine Finset.sum_le_sum fun j _ => ?_
    have := finrank_range_adjoint_add_one_le (hq j) (hV j)
    omega

/-- **One switch**: at most `K - 1` negative directions, and at most the dimension of the space. -/
theorem negCount_downdate_le {A : E →L[ℝ] E} (hA : ∀ x, 0 ≤ ⟪A x, x⟫_ℝ) {U : G →L[ℝ] E} {q : G} (hq : q ≠ 0)
    (hU : U q = 0) : negCount (downdate A U) ≤ min (finrank ℝ E) (finrank ℝ G - 1) := by
  refine le_min ?_ ?_
  · obtain ⟨V, h1, -⟩ := exists_negCount (downdate A U)
    exact h1 ▸ Submodule.finrank_le V
  · have h := negCount_sub_sum_le (J := Unit) (G := fun _ => G) hA (V := fun _ => U) (q := fun _ => q)
      (fun _ => hq) fun _ => hU
    simpa [downdate] using h

/-! ### The switch matrix -/

/-- The switch matrix `S = 1 - Uᵀ W`. -/
noncomputable def switch (U W : G →L[ℝ] E) : G →L[ℝ] G := ContinuousLinearMap.id ℝ G - adjoint U ∘L W

variable {A : E →L[ℝ] E} {U W : G →L[ℝ] E}

theorem switch_apply (U W : G →L[ℝ] E) (y : G) : switch U W y = y - adjoint U (W y) := rfl

theorem downdate_apply (A : E →L[ℝ] E) (U : G →L[ℝ] E) (x : E) :
    downdate A U x = A x - U (adjoint U x) := rfl

/-- **The square, completed in two ways.** -/
theorem complete_square (hA : (A : E →ₗ[ℝ] E).IsSymmetric) (hW : ∀ y, A (W y) = U y) (x : E) (y : G) :
    ⟪downdate A U x, x⟫_ℝ + ‖y + adjoint U x‖ ^ 2 =
      ⟪A (x + W y), x + W y⟫_ℝ + ⟪switch U W y, y⟫_ℝ := by
  have h1 : ⟪A x, W y⟫_ℝ = ⟪x, U y⟫_ℝ := by rw [← hW]; exact hA x (W y)
  have h2 : ⟪adjoint U (W y), y⟫_ℝ = ⟪W y, U y⟫_ℝ := adjoint_inner_left U y (W y)
  have h3 : ⟪y, adjoint U x⟫_ℝ = ⟪x, U y⟫_ℝ := by rw [adjoint_inner_right, real_inner_comm]
  rw [inner_downdate, switch_apply, map_add, hW, inner_sub_left, h2, norm_add_sq_real, h3, real_inner_self_eq_norm_sq]
  simp only [inner_add_left, inner_add_right, h1]
  rw [real_inner_comm x (U y), real_inner_comm (W y) (U y)]
  ring

/-- **Equal inertia, the negative part.** -/
theorem negCount_downdate (hA : (A : E →ₗ[ℝ] E).IsSymmetric) (hpos : ∀ x, 0 ≤ ⟪A x, x⟫_ℝ)
    (hW : ∀ y, A (W y) = U y) : negCount (downdate A U) = negCount (switch U W) := by
  refine le_antisymm (negCount_le_of_map (-(adjoint U : E →ₗ[ℝ] G)) fun x hx => ?_)
    (negCount_le_of_map (-(W : G →ₗ[ℝ] E)) fun y hy => ?_)
  · have h := complete_square hA hW x (-(adjoint U x))
    have h2 := hpos (x + W (-(adjoint U x)))
    simp only [neg_add_cancel, norm_zero] at h
    change ⟪switch U W (-(adjoint U x)), -(adjoint U x)⟫_ℝ < 0
    linarith
  · have h := complete_square hA hW (-(W y)) y
    have h2 := sq_nonneg ‖y + adjoint U (-(W y))‖
    simp only [neg_add_cancel, map_zero, inner_zero_left] at h
    change ⟪downdate A U (-(W y)), -(W y)⟫_ℝ < 0
    linarith

/-- **Equal inertia, the null part.** -/
theorem finrank_ker_downdate (hinj : ∀ x, A x = 0 → x = 0) (hW : ∀ y, A (W y) = U y) :
    finrank ℝ (LinearMap.ker (downdate A U : E →ₗ[ℝ] E)) = finrank ℝ (LinearMap.ker (switch U W : G →ₗ[ℝ] G)) := by
  have key : ∀ x, downdate A U x = 0 → W (adjoint U x) = x := fun x hx => by
    rw [downdate_apply, sub_eq_zero] at hx
    refine sub_eq_zero.mp (hinj _ ?_)
    rw [map_sub, hW, hx, sub_self]
  have key2 : ∀ y, switch U W y = 0 → adjoint U (W y) = y := fun y hy => (sub_eq_zero.mp hy).symm
  refine LinearEquiv.finrank_eq
    { toFun := fun x => ⟨adjoint U x, ?_⟩
      invFun := fun y => ⟨W y, ?_⟩
      map_add' := fun _ _ => by ext; simp
      map_smul' := fun _ _ => by ext; simp
      left_inv := fun x => Subtype.ext (key x x.2)
      right_inv := fun y => Subtype.ext (key2 y y.2) }
  · change switch U W (adjoint U x) = 0
    rw [switch_apply, key x x.2, sub_self]
  · change downdate A U (W y) = 0
    rw [downdate_apply, hW, key2 y y.2, sub_self]

/-- **Positive definite together.** -/
theorem posDef_downdate_iff (hA : (A : E →ₗ[ℝ] E).IsSymmetric) (hpos : ∀ x, x ≠ 0 → 0 < ⟪A x, x⟫_ℝ)
    (hW : ∀ y, A (W y) = U y) :
    (∀ x, x ≠ 0 → 0 < ⟪downdate A U x, x⟫_ℝ) ↔ ∀ y, y ≠ 0 → 0 < ⟪switch U W y, y⟫_ℝ := by
  constructor
  · intro h y hy
    have h1 := complete_square hA hW (-(W y)) y
    simp only [neg_add_cancel, map_zero, inner_zero_left, zero_add] at h1
    rw [← h1]
    by_cases h0 : W y = 0
    · have : 0 < ‖y‖ := norm_pos_iff.mpr hy
      simp only [h0, neg_zero, map_zero, inner_zero_left, add_zero, zero_add]; positivity
    · have := h (-(W y)) (neg_ne_zero.mpr h0)
      positivity
  · intro h x hx
    have h1 := complete_square hA hW x (-(adjoint U x))
    simp only [neg_add_cancel, norm_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, add_zero] at h1
    rw [h1]
    by_cases h0 : adjoint U x = 0
    · simpa [h0] using hpos x hx
    · have h2 := h _ (neg_ne_zero.mpr h0)
      have h3 : 0 ≤ ⟪A (x + W (-(adjoint U x))), x + W (-(adjoint U x))⟫_ℝ := by
        by_cases h4 : x + W (-(adjoint U x)) = 0
        · rw [h4, map_zero, inner_zero_left]
        · exact (hpos _ h4).le
      linarith

/-- **A margin of the switch matrix is a relative margin of the Hessian**: `S ≥ γ` gives `H ≥ γ A`. -/
theorem downdate_ge_of_margin (hA : (A : E →ₗ[ℝ] E).IsSymmetric) (hpos : ∀ x, 0 ≤ ⟪A x, x⟫_ℝ)
    (hW : ∀ y, A (W y) = U y) {γ : ℝ} (hγ : 0 < γ) (hγ1 : γ ≤ 1) (hS : ∀ y, γ * ‖y‖ ^ 2 ≤ ⟪switch U W y, y⟫_ℝ) (x : E) :
    γ * ⟪A x, x⟫_ℝ ≤ ⟪downdate A U x, x⟫_ℝ := by
  set y := adjoint U x with hy
  -- the square at `-t y`, for the best `t`
  have h := fun t : ℝ => complete_square hA hW x (-(t • y))
  have h2 := fun t : ℝ => hpos (x + W (-(t • y)))
  have h3 := hS y
  have hsw : ∀ t : ℝ, ⟪switch U W (-(t • y)), -(t • y)⟫_ℝ = t ^ 2 * ⟪switch U W y, y⟫_ℝ := fun t => by
    rw [map_neg, map_smul, inner_neg_neg, inner_smul_left, inner_smul_right]; simp; ring
  have hn : ∀ t : ℝ, ‖-(t • y) + y‖ ^ 2 = (1 - t) ^ 2 * ‖y‖ ^ 2 := fun t => by
    rw [show -(t • y) + y = (1 - t) • y by rw [sub_smul, one_smul]; abel, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]
  rw [inner_downdate, ← hy]
  rcases eq_or_lt_of_le hγ1 with rfl | hlt
  · -- `γ = 1`: compare for all large `t`
    have hy0 : ‖y‖ ^ 2 ≤ 0 := by
      by_contra hc
      push Not at hc
      set a := ⟪A x, x⟫_ℝ
      have h4 := h (a / ‖y‖ ^ 2 + 1)
      rw [hsw, hn, inner_downdate, ← hy] at h4
      have h5 := h2 (a / ‖y‖ ^ 2 + 1)
      have h6 : a / ‖y‖ ^ 2 * ‖y‖ ^ 2 = a := div_mul_cancel₀ _ hc.ne'
      nlinarith [sq_nonneg (a / ‖y‖ ^ 2 + 1), mul_le_mul_of_nonneg_left h3 (sq_nonneg (a / ‖y‖ ^ 2 + 1)), hpos x]
    linarith
  · have h4 := h (1 / (1 - γ))
    rw [hsw, hn, inner_downdate, ← hy] at h4
    have h5 := h2 (1 / (1 - γ))
    have h6 : 0 < 1 - γ := by linarith
    have h7 := mul_le_mul_of_nonneg_left h3 (sq_nonneg (1 / (1 - γ)))
    have h8 : (1 / (1 - γ)) * ‖y‖ ^ 2 ≤ ⟪A x, x⟫_ℝ := by
      have e : (1 - 1 / (1 - γ)) ^ 2 * ‖y‖ ^ 2 - (1 / (1 - γ)) ^ 2 * (γ * ‖y‖ ^ 2) - ‖y‖ ^ 2 =
          -(1 / (1 - γ) * ‖y‖ ^ 2) := by field_simp; ring
      linarith
    rw [one_div, inv_mul_le_iff₀ h6] at h8
    linarith

/-- **A solve with the Hessian from one with `A` and one with the switch matrix.** -/
theorem downdate_solve (hW : ∀ y, A (W y) = U y) {b y : E} {z : G} (hy : A y = b)
    (hz : switch U W z = adjoint U y) : downdate A U (y + W z) = b := by
  rw [switch_apply, sub_eq_iff_eq_add] at hz
  rw [downdate_apply, map_add, map_add, hW, hy, ← hz]
  abel

/-- **The determinants multiply.** -/
theorem det_downdate (hW : ∀ y, A (W y) = U y) :
    LinearMap.det (downdate A U : E →ₗ[ℝ] E) =
      LinearMap.det (A : E →ₗ[ℝ] E) * LinearMap.det (switch U W : G →ₗ[ℝ] G) := by
  classical
  have h1 : (downdate A U : E →ₗ[ℝ] E) =
      (A : E →ₗ[ℝ] E) ∘ₗ (LinearMap.id - (W : G →ₗ[ℝ] E) ∘ₗ (adjoint U : E →ₗ[ℝ] G)) := by
    ext x; simp [downdate_apply, hW]
  have h2 : (switch U W : G →ₗ[ℝ] G) = LinearMap.id - (adjoint U : E →ₗ[ℝ] G) ∘ₗ (W : G →ₗ[ℝ] E) := by
    ext y; simp [switch_apply]
  rw [h1, h2, LinearMap.det_comp]
  congr 1
  let e := finBasis ℝ E
  let g := finBasis ℝ G
  rw [← LinearMap.det_toMatrix e, ← LinearMap.det_toMatrix g, map_sub, map_sub, LinearMap.toMatrix_id, LinearMap.toMatrix_id,
    LinearMap.toMatrix_comp e g e, LinearMap.toMatrix_comp g e g, Matrix.det_one_sub_mul_comm]

/-! ### A certificate from approximate solves -/

/-- The symmetric part of a matrix. -/
noncomputable def symPart (K : G →L[ℝ] G) : G →L[ℝ] G := (2⁻¹ : ℝ) • (K + adjoint K)

theorem isSymmetric_symPart (K : G →L[ℝ] G) : (symPart K : G →ₗ[ℝ] G).IsSymmetric := by
  intro x y
  simp only [symPart, ContinuousLinearMap.coe_coe, smul_apply, add_apply, inner_smul_left, inner_smul_right,
    inner_add_left, inner_add_right, adjoint_inner_left, adjoint_inner_right]
  simp; ring

theorem isSymmetric_switch (hA : (A : E →ₗ[ℝ] E).IsSymmetric) (hW : ∀ y, A (W y) = U y) :
    (switch U W : G →ₗ[ℝ] G).IsSymmetric := by
  intro x y
  simp only [ContinuousLinearMap.coe_coe, switch_apply, inner_sub_left, inner_sub_right, adjoint_inner_left,
    adjoint_inner_right]
  have h := hA (W x) (W y)
  simp only [ContinuousLinearMap.coe_coe, hW] at h
  rw [h]

/-- **The error of the switch matrix from approximate solves** `W'` with the residual `U - A W'`. -/
theorem norm_switch_sub_le (hA : (A : E →ₗ[ℝ] E).IsSymmetric) {μ : ℝ} (hμ : 0 < μ)
    (hAμ : ∀ x, μ * ‖x‖ ^ 2 ≤ ⟪A x, x⟫_ℝ) (hW : ∀ y, A (W y) = U y) (W' : G →L[ℝ] E) :
    ‖switch U W - symPart (switch U W')‖ ≤ ‖U‖ * ‖U - A ∘L W'‖ / μ := by
  have h1 : ‖W' - W‖ ≤ ‖U - A ∘L W'‖ / μ := by
    refine opNorm_le_bound _ (by positivity) fun y => ?_
    have h2 := hAμ ((W' - W) y)
    have h3 : A ((W' - W) y) = -((U - A ∘L W') y) := by simp [hW]
    have h4 := (real_inner_le_norm (A ((W' - W) y)) ((W' - W) y)).trans
      (mul_le_mul_of_nonneg_right (h3 ▸ (norm_neg _).le.trans ((U - A ∘L W').le_opNorm y)) (norm_nonneg _))
    rcases (norm_nonneg ((W' - W) y)).eq_or_lt with h0 | h0
    · rw [← h0]; positivity
    · rw [div_mul_eq_mul_div, le_div_iff₀ hμ]
      nlinarith
  have h2 : adjoint (switch U W) = switch U W :=
    ((ContinuousLinearMap.isSelfAdjoint_iff_isSymmetric).mpr (isSymmetric_switch hA hW))
  have h3 : switch U W - symPart (switch U W') = symPart (adjoint U ∘L (W' - W)) := by
    have e : adjoint U ∘L (W' - W) = switch U W - switch U W' := by ext y; simp [switch_apply]
    rw [e, symPart, symPart, map_sub, h2]
    module
  rw [h3, symPart, norm_smul]
  have h4 : ‖adjoint U ∘L (W' - W)‖ ≤ ‖U‖ * ‖U - A ∘L W'‖ / μ := by
    refine (opNorm_comp_le _ _).trans ?_
    rw [LinearIsometryEquiv.norm_map, mul_div_assoc]
    exact mul_le_mul_of_nonneg_left h1 (norm_nonneg _)
  have h5 := norm_add_le (adjoint U ∘L (W' - W)) (adjoint (adjoint U ∘L (W' - W)))
  rw [LinearIsometryEquiv.norm_map] at h5
  rw [Real.norm_of_nonneg (by norm_num)]
  linarith

/-- **Two symmetric matrices at distance `β`**: the negative directions of `T` are at least the eigenvalues of `T'` below
`-β` and at most those below `β`. -/
theorem negCount_mem_of_norm_sub_le {T T' : G →L[ℝ] G} (hT' : (T' : G →ₗ[ℝ] G).IsSymmetric) {β : ℝ} (hβ : ‖T - T'‖ ≤ β)
    {n : ℕ} (hn : finrank ℝ G = n) :
    {i | hT'.eigenvalues hn i < -β}.ncard ≤ negCount T ∧ negCount T ≤ {i | hT'.eigenvalues hn i < β}.ncard := by
  have h : ∀ y, |⟪T y, y⟫_ℝ - ⟪T' y, y⟫_ℝ| ≤ β * ‖y‖ ^ 2 := fun y => by
    rw [← inner_sub_left, ← sub_apply]
    calc _ ≤ ‖(T - T') y‖ * ‖y‖ := abs_real_inner_le_norm _ _
      _ ≤ (β * ‖y‖) * ‖y‖ := by gcongr; exact (T - T').le_of_opNorm_le hβ y
      _ = _ := by ring
  rw [← negCount_sub_eq_card hT' hn, ← negCount_sub_eq_card hT' hn]
  constructor
  · refine negCount_le_of_map LinearMap.id fun y hy => ?_
    have := abs_le.mp (h y)
    rw [inner_sub_smul_id] at hy
    simp only [LinearMap.id_apply]
    linarith
  · refine negCount_le_of_map LinearMap.id fun y hy => ?_
    have := abs_le.mp (h y)
    rw [LinearMap.id_apply, inner_sub_smul_id]
    linarith

/-- **The certificate.** From approximate solves `W'`, let `β` be at least `‖U‖ ‖U - A W'‖ / μ`. If no eigenvalue of the
symmetric part of the computed switch matrix is within `β` of 0, the Hessian has as many negative directions as that part has
negative eigenvalues. -/
theorem negCount_eq_of_certificate (hA : (A : E →ₗ[ℝ] E).IsSymmetric) {μ : ℝ} (hμ : 0 < μ)
    (hAμ : ∀ x, μ * ‖x‖ ^ 2 ≤ ⟪A x, x⟫_ℝ) (hW : ∀ y, A (W y) = U y) (W' : G →L[ℝ] E) {β : ℝ}
    (hβ : ‖U‖ * ‖U - A ∘L W'‖ / μ ≤ β) {n : ℕ} (hn : finrank ℝ G = n)
    (hgap : ∀ i, β < |(isSymmetric_symPart (switch U W')).eigenvalues hn i|) :
    negCount (downdate A U) = {i | (isSymmetric_symPart (switch U W')).eigenvalues hn i < 0}.ncard := by
  have hβ0 : 0 ≤ β := le_trans (by positivity) hβ
  have h := negCount_mem_of_norm_sub_le (isSymmetric_symPart (switch U W')) ((norm_switch_sub_le hA hμ hAμ hW W').trans hβ) hn
  rw [negCount_downdate hA (fun x => (by positivity : (0 : ℝ) ≤ μ * ‖x‖ ^ 2).trans (hAμ x)) hW]
  generalize (isSymmetric_symPart (switch U W')).eigenvalues hn = ev at hgap h ⊢
  have e1 : {i | ev i < -β} = {i | ev i < 0} := by
    ext i
    simp only [Set.mem_ofPred_eq]
    refine ⟨fun h => by linarith, fun h => ?_⟩
    have := hgap i
    rw [abs_of_neg h] at this
    linarith
  have e2 : {i | ev i < β} = {i | ev i < 0} := by
    ext i
    simp only [Set.mem_ofPred_eq]
    refine ⟨fun h => ?_, fun h => by linarith⟩
    by_contra h0
    have := hgap i
    rw [abs_of_nonneg (not_lt.mp h0)] at this
    linarith
  rw [e1, e2] at h
  exact le_antisymm h.2 h.1

end Lenticulum.SwitchInertia
