import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional
import Mathlib.Analysis.InnerProductSpace.ProdL2
import Mathlib.Analysis.Normed.Operator.Mul

/-!
# Linear readouts of least-squares problems with latent states

Vault note: `RQ-021 Observable Stability with Latent Variables`. The state `h` minimises `‖A h - b‖`; it need not be unique. The readout is `C h`.

* `exists_isReadoutMap_iff`: the readout is determined, `ker A ≤ ker C`, exactly when it is a linear map `W` of the data that vanishes on the data no state can reach. `W` is unique; it is `C A⁺`.
* `IsReadoutMap.eq_of_isMin`: every least-squares state has the readout `W b`. So `‖W‖` is the gain from the data to the readout.
* `IsReadoutMap.norm_le`: `W` is the smallest map with `W A = C`.
* `append_determined`, `append_gain_le`: new states and new rows keep the readout determined and do not raise its gain.
-/

open scoped InnerProductSpace

namespace Lenticulum

variable {E Z G K F : Type*} [AddCommGroup E] [Module ℝ E] [FiniteDimensional ℝ E] [AddCommGroup Z] [Module ℝ Z] [FiniteDimensional ℝ Z]
  [NormedAddCommGroup G] [InnerProductSpace ℝ G] [NormedAddCommGroup K] [InnerProductSpace ℝ K] [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- `W` reads the answer `C h` off the data: `W A = C`, and `W` ignores data orthogonal to the range of `A`. This is `W = C A⁺`. -/
structure IsReadoutMap (A : E →ₗ[ℝ] G) (C : E →ₗ[ℝ] F) (W : G →L[ℝ] F) : Prop where
  comp : ∀ h, W (A h) = C h
  zero : ∀ y ∈ (LinearMap.range A)ᗮ, W y = 0

variable {A : E →ₗ[ℝ] G} {C : E →ₗ[ℝ] F} {W : G →L[ℝ] F}

/-- The projection of the data onto what the states can reach decides the readout. -/
theorem IsReadoutMap.apply_eq (hW : IsReadoutMap A C W) (y : G) : W y = W ((LinearMap.range A).starProjection y) := by
  have h := hW.zero _ ((LinearMap.range A).sub_starProjection_mem_orthogonal y)
  rwa [map_sub, sub_eq_zero] at h

/-- **A readout is determined exactly when it is a map of the data.** -/
theorem exists_isReadoutMap_iff : (∃ W : G →L[ℝ] F, IsReadoutMap A C W) ↔ LinearMap.ker A ≤ LinearMap.ker C := by
  constructor
  · rintro ⟨W, hW⟩ h hh
    rw [LinearMap.mem_ker] at hh ⊢
    rw [← hW.comp, hh, map_zero]
  · intro hk
    obtain ⟨s, hs⟩ := A.rangeRestrict.exists_rightInverse_of_surjective A.range_rangeRestrict
    have hs' : ∀ y : LinearMap.range A, A (s y) = y := fun y => congrArg Subtype.val (LinearMap.congr_fun hs y)
    let L : LinearMap.range A →L[ℝ] F := LinearMap.toContinuousLinearMap (C ∘ₗ s)
    refine ⟨L ∘L (LinearMap.range A).orthogonalProjectionOnto, fun h => ?_, fun y hy => ?_⟩
    · have h1 : (LinearMap.range A).orthogonalProjectionOnto (A h) = ⟨A h, LinearMap.mem_range_self A h⟩ :=
        Submodule.orthogonalProjectionOnto_mem_subspace_eq_self (K := LinearMap.range A) ⟨A h, LinearMap.mem_range_self A h⟩
      rw [ContinuousLinearMap.comp_apply, h1]
      change C (s _) = C h
      rw [← sub_eq_zero, ← map_sub]
      exact hk (by rw [LinearMap.mem_ker, map_sub, hs', sub_self])
    · have h1 : (LinearMap.range A).orthogonalProjectionOnto y = 0 := by
        rw [← Submodule.ker_orthogonalProjectionOnto] at hy
        exact hy
      rw [ContinuousLinearMap.comp_apply, h1, map_zero]

/-- There is only one such map. -/
theorem IsReadoutMap.unique {W' : G →L[ℝ] F} (hW : IsReadoutMap A C W) (hW' : IsReadoutMap A C W') : W = W' := by
  ext y
  obtain ⟨h, hh⟩ := (LinearMap.range A).starProjection_apply_mem y
  rw [hW.apply_eq, hW'.apply_eq, ← hh, hW.comp, hW'.comp]

/-- **It is the smallest map with `W A = C`.** -/
theorem IsReadoutMap.norm_le (hW : IsReadoutMap A C W) {V : G →L[ℝ] F} (hV : ∀ h, V (A h) = C h) : ‖W‖ ≤ ‖V‖ := by
  refine W.opNorm_le_bound (norm_nonneg V) fun y => ?_
  obtain ⟨h, hh⟩ := (LinearMap.range A).starProjection_apply_mem y
  rw [hW.apply_eq, ← hh, hW.comp, ← hV, hh]
  exact (V.le_opNorm _).trans (mul_le_mul_of_nonneg_left ((LinearMap.range A).norm_starProjection_apply_le y) (norm_nonneg V))

/-- **Every least-squares state has the same readout**, `W b`. With `‖W y‖ ≤ ‖W‖ ‖y‖` the gain from the data to the readout is `‖W‖`. -/
theorem IsReadoutMap.eq_of_isMin (hW : IsReadoutMap A C W) {b : G} {h : E} (hmin : ∀ h', ‖A h - b‖ ≤ ‖A h' - b‖) : C h = W b := by
  obtain ⟨h₀, hh⟩ := (LinearMap.range A).starProjection_apply_mem b
  have horth : ⟪A h - A h₀, A h₀ - b⟫_ℝ = 0 := by
    have h1 := (LinearMap.range A).sub_starProjection_mem_orthogonal b
    rw [← hh] at h1
    have h2 := (Submodule.mem_orthogonal _ _).1 h1 (A h - A h₀) (by rw [← map_sub]; exact LinearMap.mem_range_self A _)
    rw [← neg_sub b, inner_neg_right, h2, neg_zero]
  have hp : ‖A h - b‖ * ‖A h - b‖ = ‖A h - A h₀‖ * ‖A h - A h₀‖ + ‖A h₀ - b‖ * ‖A h₀ - b‖ := by
    have := norm_add_sq_eq_norm_sq_add_norm_sq_real horth
    rwa [sub_add_sub_cancel] at this
  have hz : ‖A h - A h₀‖ = 0 := by
    have := mul_self_le_mul_self (norm_nonneg _) (hmin h₀)
    nlinarith [norm_nonneg (A h - A h₀)]
  rw [hW.apply_eq, ← hh, ← hW.comp, sub_eq_zero.1 (norm_eq_zero.1 hz)]

/-! ### Appending factors -/

/-- The old rows `A` on the old states, and new rows `B h + D z` that may use the old and the new states. -/
noncomputable def appendRows (A : E →ₗ[ℝ] G) (B : E →ₗ[ℝ] K) (D : Z →ₗ[ℝ] K) : E × Z →ₗ[ℝ] WithLp 2 (G × K) :=
  (WithLp.linearEquiv 2 ℝ (G × K)).symm.toLinearMap ∘ₗ (A ∘ₗ LinearMap.fst ℝ E Z).prod (B ∘ₗ LinearMap.fst ℝ E Z + D ∘ₗ LinearMap.snd ℝ E Z)

variable (B : E →ₗ[ℝ] K) (D : Z →ₗ[ℝ] K)

omit [FiniteDimensional ℝ E] [FiniteDimensional ℝ Z] in
theorem fst_appendRows (p : E × Z) : (appendRows A B D p).fst = A p.1 := rfl

omit [FiniteDimensional ℝ E] [FiniteDimensional ℝ Z] in
/-- **Appended factors keep a readout determined.** -/
theorem append_determined (h : LinearMap.ker A ≤ LinearMap.ker C) : LinearMap.ker (appendRows A B D) ≤ LinearMap.ker (C ∘ₗ LinearMap.fst ℝ E Z) := by
  intro p hp
  rw [LinearMap.mem_ker] at hp
  have h1 : A p.1 = 0 := by rw [← fst_appendRows B D p, hp]; rfl
  exact h (LinearMap.mem_ker.2 h1)

/-- **Appended factors do not raise the gain** from the data to the readout. -/
theorem append_gain_le (hW : IsReadoutMap A C W) {W' : WithLp 2 (G × K) →L[ℝ] F} (hW' : IsReadoutMap (appendRows A B D) (C ∘ₗ LinearMap.fst ℝ E Z) W') :
    ‖W'‖ ≤ ‖W‖ := by
  let V : WithLp 2 (G × K) →L[ℝ] F := W ∘L WithLp.fstL 2 ℝ G K
  have hV : ‖V‖ ≤ ‖W‖ := V.opNorm_le_bound (norm_nonneg W) fun y =>
    (W.le_opNorm _).trans (mul_le_mul_of_nonneg_left (WithLp.norm_fst_le (x := y)) (norm_nonneg W))
  exact (hW'.norm_le (V := V) fun p => hW.comp p.1).trans hV

end Lenticulum
