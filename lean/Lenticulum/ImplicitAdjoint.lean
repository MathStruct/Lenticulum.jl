import Mathlib.Analysis.Calculus.ImplicitFunction.ProdDomain
import Mathlib.Analysis.Calculus.Gradient.Basic
import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Analysis.InnerProductSpace.Calculus

/-!
# The adjoint of implicit inference

`vault/Relation Learners/Backpropagation through Implicit Inference.md` §2: the implicit diffusion learner
answers a query `(z₀, ρ, θ)` with a root `z⋆` of its residual, and one linear solve
`J_FFᵀ λ = -z̄_F` gives the derivative of a loss `ℓ(z⋆)` in every input. In Julia: `implicit_pullback`.

* `residual`: on a free coordinate `g_θ(z)ᵢ + ρᵢ² (zᵢ - z₀ᵢ)`, on a hard-clamped one `zᵢ - z₀ᵢ`.
* `hasFDerivAt_loss`: the table of §2, for **any** choice of answers that is continuous at the query.
* `exists_branch`: such a choice exists, and near the answer it is the only one.
* `existsUnique_adjointState`: the adjoint equation has exactly one solution.
* `hasFDerivAt_loss_nodeField`: the same for the field of the learner's noise nodes.

The hypotheses are that `z⋆` is a root (exactly, not up to a tolerance), that `J_FF` is invertible there,
and that the field is strictly differentiable there (`C¹` is enough). The adjoint solve is exact.
-/

open Filter Topology ContinuousLinearMap
open scoped InnerProductSpace

namespace Lenticulum.ImplicitAdjoint

variable {ι : Type*} [Fintype ι] {Θ : Type*} [NormedAddCommGroup Θ] [InnerProductSpace ℝ Θ]

/-- The inputs of a query: the targets `z₀`, the precisions `ρ` and the parameters `θ`. -/
abbrev Inputs (ι Θ : Type*) := EuclideanSpace ℝ ι × EuclideanSpace ℝ ι × Θ

variable [DecidableEq ι]

/-- The residual of a query with free coordinates `F`. The others are hard inputs (`ρᵢ = ∞` in the code):
there the equation is `zᵢ = z₀ᵢ`, and the number `ρᵢ` is not used. -/
noncomputable def residual (F : Finset ι) (g : Θ × EuclideanSpace ℝ ι → EuclideanSpace ℝ ι)
    (p : Inputs ι Θ) (z : EuclideanSpace ℝ ι) : EuclideanSpace ℝ ι :=
  WithLp.toLp 2 fun i => if i ∈ F then g (p.2.2, z) i + p.2.1 i ^ 2 * (z i - p.1 i) else z i - p.1 i

/-- `J = A + diag(ρ²)` for the Jacobian `A = ∂g/∂z` of the field. Its block on `F` is `J_FF`. -/
noncomputable def jacobian (A : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι) (ρ : EuclideanSpace ℝ ι) :
    EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι :=
  A + (Matrix.toEuclideanLin (Matrix.diagonal fun i => ρ i ^ 2)).toContinuousLinearMap

/-- The block `J_FF` is injective, that is, invertible. -/
def Nondegenerate (F : Finset ι) (J : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι) : Prop :=
  ∀ v : EuclideanSpace ℝ ι, (∀ i ∉ F, v i = 0) → (∀ i ∈ F, J v i = 0) → v = 0

/-- The adjoint equation `J_FFᵀ λ_F = -z̄_F`, with `λ` zero on the hard inputs. -/
def IsAdjointState (F : Finset ι) (J : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι)
    (zbar l : EuclideanSpace ℝ ι) : Prop :=
  (∀ i ∉ F, l i = 0) ∧ ∀ i ∈ F, adjoint J l i = -zbar i

/-- The cotangents that `implicit_pullback` returns, for `A = ∂g/∂z` and `B = ∂g/∂θ` at the answer `z`:
* `z₀`: `-ρᵢ² λᵢ` on a soft target, `z̄ᵢ + (Aᵀ λ)ᵢ` on a hard input;
* `ρ`: `2 ρᵢ (zᵢ - z₀ᵢ) λᵢ` on a free coordinate, `0` on a hard input;
* `θ`: `Bᵀ λ`. -/
noncomputable def pullback [CompleteSpace Θ] (F : Finset ι) (A : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι)
    (B : Θ →L[ℝ] EuclideanSpace ℝ ι) (p : Inputs ι Θ) (z zbar l : EuclideanSpace ℝ ι) : Inputs ι Θ :=
  (WithLp.toLp 2 fun i => if i ∈ F then -(p.2.1 i ^ 2 * l i) else zbar i + adjoint A l i,
   WithLp.toLp 2 fun i => if i ∈ F then 2 * p.2.1 i * (z i - p.1 i) * l i else 0,
   adjoint B l)

/-- A cotangent as a linear form: `(a, b, c) ↦ ⟪a, dz₀⟫ + ⟪b, dρ⟫ + ⟪c, dθ⟫`. -/
noncomputable def pairing (q : Inputs ι Θ) : Inputs ι Θ →L[ℝ] ℝ :=
  (innerSL ℝ q.1).coprod ((innerSL ℝ q.2.1).coprod (innerSL ℝ q.2.2))

@[simp] theorem jacobian_apply (A : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι) (ρ v : EuclideanSpace ℝ ι)
    (i : ι) : jacobian A ρ v i = A v i + ρ i ^ 2 * v i := by
  simp [jacobian, Matrix.toLpLin_apply, Matrix.mulVec_diagonal]

omit [DecidableEq ι] in
theorem pairing_apply (q d : Inputs ι Θ) :
    pairing q d = ⟪q.1, d.1⟫_ℝ + (⟪q.2.1, d.2.1⟫_ℝ + ⟪q.2.2, d.2.2⟫_ℝ) := by
  simp [pairing]

/-- A stable answer (`J_FF` positive definite on the free block, the code's `stable`) is nondegenerate. -/
theorem Nondegenerate.of_stable {F : Finset ι} {J : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι}
    (h : ∀ v : EuclideanSpace ℝ ι, (∀ i ∉ F, v i = 0) → v ≠ 0 → 0 < ⟪v, J v⟫_ℝ) : Nondegenerate F J := by
  intro v hv hJ
  by_contra hne
  refine (h v hv hne).ne' ?_
  rw [PiLp.inner_apply]
  refine Finset.sum_eq_zero fun i _ => ?_
  by_cases hi : i ∈ F
  · simp [hJ i hi]
  · simp [hv i hi]

/-- The Jacobian of the whole residual in `z`: the rows of `J` on `F`, those of the identity elsewhere. -/
noncomputable def fullJacobian (F : Finset ι) (J : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι) :
    EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι :=
  LinearMap.toContinuousLinearMap
    { toFun := fun v => WithLp.toLp 2 fun i => if i ∈ F then J v i else v i
      map_add' := fun v w => by ext i; by_cases hi : i ∈ F <;> simp [hi]
      map_smul' := fun c v => by ext i; by_cases hi : i ∈ F <;> simp [hi] }

theorem fullJacobian_apply (F : Finset ι) (J : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι)
    (v : EuclideanSpace ℝ ι) (i : ι) : fullJacobian F J v i = if i ∈ F then J v i else v i := rfl

theorem Nondegenerate.injective_full {F : Finset ι} {J : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι}
    (h : Nondegenerate F J) : Function.Injective (fullJacobian F J) := by
  refine (injective_iff_map_eq_zero _).2 fun v hv => ?_
  have hv' : ∀ i, (if i ∈ F then J v i else v i) = 0 := fun i => by
    rw [← fullJacobian_apply, hv]; rfl
  exact h v (fun i hi => by simpa [hi] using hv' i) fun i hi => by simpa [hi] using hv' i

theorem Nondegenerate.isInvertible {F : Finset ι} {J : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι}
    (h : Nondegenerate F J) : (fullJacobian F J).IsInvertible :=
  ⟨(LinearEquiv.ofInjectiveEndo (fullJacobian F J).toLinearMap h.injective_full).toContinuousLinearEquiv,
    by ext v; rfl⟩

/-- **The adjoint equation has exactly one solution** if `J_FF` is invertible. -/
theorem existsUnique_adjointState {F : Finset ι} {J : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι}
    (h : Nondegenerate F J) (zbar : EuclideanSpace ℝ ι) : ∃! l, IsAdjointState F J zbar l := by
  -- the map `l ↦ (Jᵀ l on F, l elsewhere)` is injective, since `J` maps onto the free block
  have hinj : Function.Injective (fullJacobian F (adjoint J)) := by
    refine (injective_iff_map_eq_zero _).2 fun l hl => ?_
    have hl' : ∀ i, (if i ∈ F then adjoint J l i else l i) = 0 := fun i => by
      rw [← fullJacobian_apply, hl]; rfl
    obtain ⟨v, hv⟩ := (LinearMap.injective_iff_surjective.1 h.injective_full) l
    have hv' : ∀ i, (if i ∈ F then J v i else v i) = l i := fun i => by
      rw [← fullJacobian_apply]; exact congrArg (fun w : EuclideanSpace ℝ ι => w i) hv
    have h1 : ⟪l, l⟫_ℝ = ⟪adjoint J l, v⟫_ℝ := by
      rw [adjoint_inner_left, PiLp.inner_apply, PiLp.inner_apply]
      refine Finset.sum_congr rfl fun i _ => ?_
      by_cases hi : i ∈ F
      · have := hv' i; simp only [hi, ite_true] at this; rw [this]
      · have := hl' i; simp only [hi, ite_false] at this; simp [this]
    have h2 : ⟪adjoint J l, v⟫_ℝ = 0 := by
      rw [PiLp.inner_apply]
      refine Finset.sum_eq_zero fun i _ => ?_
      by_cases hi : i ∈ F
      · have := hl' i; simp only [hi, ite_true] at this; simp [this]
      · have h3 := hl' i
        have h4 := hv' i
        simp only [hi, ite_false] at h3 h4
        simp [h4, h3]
    exact inner_self_eq_zero.1 (h1.trans h2)
  obtain ⟨l, hl⟩ := LinearMap.injective_iff_surjective.1 hinj
    (WithLp.toLp 2 fun i => if i ∈ F then -zbar i else 0)
  have key : ∀ m, IsAdjointState F J zbar m ↔
      fullJacobian F (adjoint J) m = WithLp.toLp 2 fun i => if i ∈ F then -zbar i else 0 := by
    intro m
    constructor
    · rintro ⟨h1, h2⟩
      ext i
      rw [fullJacobian_apply]
      by_cases hi : i ∈ F <;> simp [hi, h1, h2]
    · intro hm
      have hm' : ∀ i, (if i ∈ F then adjoint J m i else m i) = if i ∈ F then -zbar i else 0 := fun i => by
        rw [← fullJacobian_apply, hm]
      exact ⟨fun i hi => by simpa [hi] using hm' i, fun i hi => by simpa [hi] using hm' i⟩
  exact ⟨l, (key l).2 hl, fun m hm => hinj (((key m).1 hm).trans hl.symm)⟩

/-! ### The derivative of the residual -/

section Derivative

variable {F : Finset ι} {g : Θ × EuclideanSpace ℝ ι → EuclideanSpace ℝ ι}
  {g' : Θ × EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι} {p₀ : Inputs ι Θ} {z : EuclideanSpace ℝ ι}

theorem exists_hasStrictFDerivAt_residual (hg : HasStrictFDerivAt g g' (p₀.2.2, z)) :
    ∃ R : Inputs ι Θ × EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι,
      HasStrictFDerivAt (fun x : Inputs ι Θ × EuclideanSpace ℝ ι => residual F g x.1 x.2) R (p₀, z) ∧
      ∀ d v i, R (d, v) i = if i ∈ F then
        g' (d.2.2, v) i + (p₀.2.1 i ^ 2 * (v i - d.1 i) + 2 * p₀.2.1 i * d.2.1 i * (z i - p₀.1 i))
        else v i - d.1 i := by
  let X := Inputs ι Θ × EuclideanSpace ℝ ι
  let πz : ι → X →L[ℝ] ℝ := fun i => (EuclideanSpace.proj i).comp (snd ℝ _ _)
  let πa : ι → X →L[ℝ] ℝ := fun i => (EuclideanSpace.proj i).comp ((fst ℝ _ _).comp (fst ℝ _ _))
  let πρ : ι → X →L[ℝ] ℝ := fun i =>
    (EuclideanSpace.proj i).comp ((fst ℝ _ _).comp ((snd ℝ _ _).comp (fst ℝ _ _)))
  let πg : X →L[ℝ] Θ × EuclideanSpace ℝ ι :=
    (((snd ℝ _ _).comp ((snd ℝ _ _).comp (fst ℝ _ _))).prod (snd ℝ _ _))
  let D : ι → X →L[ℝ] ℝ := fun i => if i ∈ F then
      (EuclideanSpace.proj i).comp (g'.comp πg) +
        (p₀.2.1 i ^ 2 • (πz i - πa i) + (2 * p₀.2.1 i * (z i - p₀.1 i)) • πρ i)
    else πz i - πa i
  refine ⟨(EuclideanSpace.equiv ι ℝ).symm.toContinuousLinearMap.comp (ContinuousLinearMap.pi D), ?_, ?_⟩
  · refine hasStrictFDerivAt_euclidean.2 fun i => ?_
    have hz : HasStrictFDerivAt (fun x : X => x.2 i) (πz i) (p₀, z) := (πz i).hasStrictFDerivAt
    have ha : HasStrictFDerivAt (fun x : X => x.1.1 i) (πa i) (p₀, z) := (πa i).hasStrictFDerivAt
    have hρ : HasStrictFDerivAt (fun x : X => x.1.2.1 i) (πρ i) (p₀, z) := (πρ i).hasStrictFDerivAt
    have hgi : HasStrictFDerivAt (fun x : X => g (x.1.2.2, x.2) i)
        ((EuclideanSpace.proj i).comp (g'.comp πg)) (p₀, z) := by
      have h1 : HasStrictFDerivAt (fun x : X => (x.1.2.2, x.2)) πg (p₀, z) := πg.hasStrictFDerivAt
      have h2 : HasStrictFDerivAt (fun x : X => g (x.1.2.2, x.2)) (g'.comp πg) (p₀, z) :=
        HasStrictFDerivAt.comp (p₀, z) (g := g) hg h1
      exact hasStrictFDerivAt_euclidean.1 h2 i
    by_cases hi : i ∈ F
    · have h3 := hgi.add ((hρ.pow 2).mul (hz.sub ha))
      refine (h3.congr_fderiv ?_).congr_of_eventuallyEq (.of_forall fun x => ?_)
      · ext x <;> simp [D, hi, πz, πa, πρ, πg]; ring
      · simp [residual, hi]
    · refine ((hz.sub ha).congr_fderiv ?_).congr_of_eventuallyEq (.of_forall fun x => ?_)
      · ext x <;> simp [D, hi, πz, πa]
      · simp [residual, hi]
  · intro d v i
    by_cases hi : i ∈ F
    · simp [D, hi, πz, πa, πρ, πg]; ring
    · simp [D, hi, πz, πa]

variable [CompleteSpace Θ]

/-- **An answer extends to nearby queries**, continuously and in one way only. -/
theorem exists_branch (hg : HasStrictFDerivAt g g' (p₀.2.2, z)) (h0 : residual F g p₀ z = 0)
    (hJ : Nondegenerate F (jacobian (g'.comp (inr ℝ _ _)) p₀.2.1)) :
    ∃ zs : Inputs ι Θ → EuclideanSpace ℝ ι, zs p₀ = z ∧ (∃ D : Inputs ι Θ →L[ℝ] EuclideanSpace ℝ ι, HasStrictFDerivAt zs D p₀) ∧
      (∀ᶠ p in 𝓝 p₀, residual F g p (zs p) = 0) ∧
      ∀ᶠ x in 𝓝 (p₀, z), residual F g x.1 x.2 = 0 ↔ zs x.1 = x.2 := by
  obtain ⟨R, hR, hRa⟩ := exists_hasStrictFDerivAt_residual (F := F) hg
  have hinv : (R ∘L .inr ℝ _ _).IsInvertible := by
    convert hJ.isInvertible using 1
    ext v i
    rw [fullJacobian_apply, jacobian_apply]
    simp [hRa]
  have hu := hR.eventually_apply_eq_iff_implicitFunctionOfProdDomain hinv
  simp only [h0] at hu
  have hr := hR.eventually_apply_implicitFunctionOfProdDomain hinv
  simp only [h0] at hr
  exact ⟨hR.implicitFunctionOfProdDomain hinv, hu.self_of_nhds.1 h0,
    ⟨_, hR.hasStrictFDerivAt_implicitFunctionOfProdDomain hinv⟩, hr, hu⟩

/-- **The adjoint method is exact.** Let `zs` choose a root of the residual for every query near `p₀`,
continuously at `p₀`. If `J_FF` is invertible at the answer `zs p₀` and `λ` solves `J_FFᵀ λ = -z̄_F`, the
derivative of `ℓ(zs p)` in the targets, the precisions and the parameters is `pullback`. -/
theorem hasFDerivAt_loss {zs : Inputs ι Θ → EuclideanSpace ℝ ι}
    (hroot : ∀ᶠ p in 𝓝 p₀, residual F g p (zs p) = 0) (hc : ContinuousAt zs p₀)
    (hg : HasStrictFDerivAt g g' (p₀.2.2, zs p₀))
    (hJ : Nondegenerate F (jacobian (g'.comp (inr ℝ _ _)) p₀.2.1))
    {ℓ : EuclideanSpace ℝ ι → ℝ} {zbar l : EuclideanSpace ℝ ι} (hℓ : HasGradientAt ℓ zbar (zs p₀))
    (hl : IsAdjointState F (jacobian (g'.comp (inr ℝ _ _)) p₀.2.1) zbar l) :
    HasFDerivAt (fun p => ℓ (zs p))
      (pairing (pullback F (g'.comp (inr ℝ _ _)) (g'.comp (inl ℝ _ _)) p₀ (zs p₀) zbar l)) p₀ := by
  obtain ⟨ψ, -, ⟨D, hψ⟩, -, hu⟩ := exists_branch hg hroot.self_of_nhds hJ
  -- the given choice is the branch of the implicit function theorem
  have hlim : Tendsto (fun p => (p, zs p)) (𝓝 p₀) (𝓝 (p₀, zs p₀)) := tendsto_id.prodMk_nhds hc
  have heq : zs =ᶠ[𝓝 p₀] ψ := by
    filter_upwards [hroot, hlim.eventually hu] with p h1 h2 using (h2.1 h1).symm
  have hD : HasFDerivAt zs D p₀ := hψ.hasFDerivAt.congr_of_eventuallyEq heq
  -- differentiate `residual p (zs p) = 0`
  obtain ⟨R, hR, hRa⟩ := exists_hasStrictFDerivAt_residual (F := F) hg
  have hcomp : HasFDerivAt (fun p => residual F g p (zs p)) (R.comp ((ContinuousLinearMap.id ℝ _).prod D)) p₀ :=
    HasFDerivAt.comp p₀ (g := fun x : Inputs ι Θ × EuclideanSpace ℝ ι => residual F g x.1 x.2)
      hR.hasFDerivAt ((hasFDerivAt_id p₀).prodMk hD)
  have hzero := hcomp.unique ((hasFDerivAt_const (0 : EuclideanSpace ℝ ι) p₀).congr_of_eventuallyEq hroot)
  refine (hℓ.hasFDerivAt.comp p₀ hD).congr_fderiv ?_
  refine ContinuousLinearMap.ext fun d => ?_
  have hrow : ∀ i, R (d, D d) i = 0 := fun i => by
    have := DFunLike.congr_fun hzero d
    exact congrArg (fun w : EuclideanSpace ℝ ι => w i) this
  simp only [hRa] at hrow
  set A := g'.comp (inr ℝ Θ (EuclideanSpace ℝ ι)) with hA
  set B := g'.comp (inl ℝ Θ (EuclideanSpace ℝ ι)) with hB
  have hsplit : ∀ i, g' (d.2.2, D d) i = B d.2.2 i + A (D d) i := fun i => by
    have : g' (d.2.2, D d) = B d.2.2 + A (D d) := by simp [hA, hB, ← map_add]
    rw [this]; rfl
  -- two sums that pair `λ` with the linearised residual
  have hAadj : ∑ i, adjoint A l i * D d i = ∑ i, l i * A (D d) i := by
    have := adjoint_inner_left A (D d) l
    simpa [PiLp.inner_apply, mul_comm] using this
  have hBadj : ⟪adjoint B l, d.2.2⟫_ℝ = ∑ i, l i * B d.2.2 i := by
    rw [adjoint_inner_left]; simp [PiLp.inner_apply, mul_comm]
  have hJadj : ∀ i, adjoint (jacobian A p₀.2.1) l i = adjoint A l i + p₀.2.1 i ^ 2 * l i := fun i => by
    have h1 := adjoint_inner_left (jacobian A p₀.2.1) (EuclideanSpace.single i 1) l
    have h2 := adjoint_inner_left A (EuclideanSpace.single i 1) l
    rw [EuclideanSpace.inner_single_right] at h1 h2
    have h3 : jacobian A p₀.2.1 (EuclideanSpace.single i 1) =
        A (EuclideanSpace.single i 1) + p₀.2.1 i ^ 2 • EuclideanSpace.single i 1 := by
      ext j; rw [jacobian_apply]; by_cases hj : j = i <;> simp [hj]
    rw [h3, inner_add_right, ← h2, inner_smul_right, EuclideanSpace.inner_single_right] at h1
    simpa using h1
  have hlhs : (InnerProductSpace.toDual ℝ (EuclideanSpace ℝ ι) zbar) (D d) = ∑ i, zbar i * D d i := by
    simp [PiLp.inner_apply, mul_comm]
  rw [ContinuousLinearMap.comp_apply, hlhs, pairing_apply]
  simp only [pullback]
  rw [hBadj, PiLp.inner_apply, PiLp.inner_apply, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib,
    ← sub_eq_zero, ← Finset.sum_sub_distrib]
  replace hAadj := hAadj.symm
  rw [← sub_eq_zero, ← Finset.sum_sub_distrib] at hAadj
  rw [← hAadj]
  refine Finset.sum_congr rfl fun i _ => ?_
  have h1 := hrow i
  by_cases hi : i ∈ F
  · have h2 := hl.2 i hi
    rw [hJadj] at h2
    simp only [hi, ite_true, hsplit] at h1
    simp only [hi, ite_true, RCLike.inner_apply, conj_trivial]
    linear_combination D d i * h2 - l i * h1
  · have h2 := hl.1 i hi
    simp only [hi, ite_false] at h1
    simp only [hi, ite_false, RCLike.inner_apply, conj_trivial, h2]
    linear_combination (zbar i + adjoint A l i) * h1

end Derivative

/-! ### The learner's field -/

section Nodes

variable {K : Type*} [Fintype K]

/-- The field `g_θ(z) = ∑ₖ wₖ λₖ (ε_θ(αₖ z + σₖ eₖ, tₖ) - eₖ)`, with `ε k` the predictor at the time of
node `k`, as a function of the parameters and the state. -/
noncomputable def nodeField (w lam α σ : K → ℝ) (e : K → EuclideanSpace ℝ ι)
    (ε : K → Θ × EuclideanSpace ℝ ι → EuclideanSpace ℝ ι) (x : Θ × EuclideanSpace ℝ ι) : EuclideanSpace ℝ ι :=
  ∑ k, (w k * lam k) • (ε k (x.1, α k • x.2 + σ k • e k) - e k)

variable {w lam α σ : K → ℝ} {e : K → EuclideanSpace ℝ ι}
  {ε : K → Θ × EuclideanSpace ℝ ι → EuclideanSpace ℝ ι}
  {ε' : K → Θ × EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι}

omit [DecidableEq ι] in
theorem hasStrictFDerivAt_nodeField {θ : Θ} {z : EuclideanSpace ℝ ι}
    (hε : ∀ k, HasStrictFDerivAt (ε k) (ε' k) (θ, α k • z + σ k • e k)) :
    HasStrictFDerivAt (nodeField w lam α σ e ε)
      (∑ k, (w k * lam k) • (ε' k).comp ((fst ℝ _ _).prod (α k • snd ℝ _ _))) (θ, z) := by
  unfold nodeField
  refine HasStrictFDerivAt.fun_sum fun k _ => ?_
  have h1 : HasStrictFDerivAt (fun x : Θ × EuclideanSpace ℝ ι => (x.1, α k • x.2 + σ k • e k))
      ((fst ℝ _ _).prod (α k • snd ℝ _ _)) (θ, z) :=
    hasStrictFDerivAt_fst.prodMk ((hasStrictFDerivAt_snd.const_smul (α k)).add_const _)
  exact ((HasStrictFDerivAt.comp (θ, z) (g := ε k) (hε k) h1).sub_const (e k)).const_smul (w k * lam k)

/-- **The table of the note, for the learner**: `A = ∑ₖ wₖ λₖ αₖ ∂ₓε(xₖ)`, and the parameter cotangent is
`∑ₖ wₖ λₖ (∂_θ ε(xₖ))ᵀ λ`, one vector-Jacobian product per node, at `xₖ = αₖ z⋆ + σₖ eₖ`. -/
theorem hasFDerivAt_loss_nodeField [CompleteSpace Θ] {F : Finset ι} {p₀ : Inputs ι Θ}
    {zs : Inputs ι Θ → EuclideanSpace ℝ ι}
    (hroot : ∀ᶠ p in 𝓝 p₀, residual F (nodeField w lam α σ e ε) p (zs p) = 0) (hc : ContinuousAt zs p₀)
    (hε : ∀ k, HasStrictFDerivAt (ε k) (ε' k) (p₀.2.2, α k • zs p₀ + σ k • e k))
    {A : EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι}
    (hA : A = ∑ k, (w k * lam k * α k) • (ε' k).comp (inr ℝ _ _))
    (hJ : Nondegenerate F (jacobian A p₀.2.1))
    {ℓ : EuclideanSpace ℝ ι → ℝ} {zbar l : EuclideanSpace ℝ ι} (hℓ : HasGradientAt ℓ zbar (zs p₀))
    (hl : IsAdjointState F (jacobian A p₀.2.1) zbar l) :
    HasFDerivAt (fun p => ℓ (zs p)) (pairing
      (WithLp.toLp 2 fun i => if i ∈ F then -(p₀.2.1 i ^ 2 * l i) else zbar i + adjoint A l i,
       WithLp.toLp 2 fun i => if i ∈ F then 2 * p₀.2.1 i * (zs p₀ i - p₀.1 i) * l i else 0,
       ∑ k, (w k * lam k) • adjoint ((ε' k).comp (inl ℝ _ _)) l)) p₀ := by
  have hg := hasStrictFDerivAt_nodeField (w := w) (lam := lam) hε
  set g' := ∑ k, (w k * lam k) • (ε' k).comp ((fst ℝ Θ (EuclideanSpace ℝ ι)).prod (α k • snd ℝ _ _)) with hg'
  have hA' : g'.comp (inr ℝ _ _) = A := by
    rw [hA]
    refine ContinuousLinearMap.ext fun v => ?_
    have h : ∀ k, ε' k ((0 : Θ), α k • v) = α k • ε' k (0, v) := fun k => by
      rw [← map_smul]; simp
    simp [hg', h, mul_smul]
  have hB' : g'.comp (inl ℝ _ _) = ∑ k, (w k * lam k) • (ε' k).comp (inl ℝ _ _) := by
    refine ContinuousLinearMap.ext fun v => ?_
    simp [hg']
  have hmain := hasFDerivAt_loss hroot hc hg (by rwa [hA']) hℓ (by rwa [hA'])
  rw [hA', hB'] at hmain
  have hBl : adjoint (∑ k, (w k * lam k) • (ε' k).comp (inl ℝ Θ (EuclideanSpace ℝ ι))) l =
      ∑ k, (w k * lam k) • adjoint ((ε' k).comp (inl ℝ _ _)) l := by
    simp [map_sum]
  rw [pullback, hBl] at hmain
  exact hmain

end Nodes

end Lenticulum.ImplicitAdjoint
