import Mathlib.Analysis.Complex.Polynomial.Basic
import Mathlib.Analysis.Convex.Caratheodory
import Mathlib.Analysis.InnerProductSpace.JointEigenspace
import Mathlib.Analysis.LocallyConvex.Separation
import Mathlib.LinearAlgebra.AffineSpace.FiniteDimensional

/-!
# An inequality at all frequencies gives a weight

For `WideDamping.lean`. Two linear maps `h` and `y` go from a space `E` to a Hilbert space `H` of finite dimension, and `q` is a form on `E`. If `q` is positive at every vector `v` with `y v = i ω h v` for a real `ω`, or with
`h v = 0`, then there is a symmetric operator `L` on `H` such that `Re ⟪L (h v), y v⟫ + Re q v v` is not negative at any `v` (`exists_weight`). This is the lemma of Kalman, Yakubovich and Popov, in the form that the
proof needs. The operator is not given by a formula.

* `compact_hull`: in a real space of finite dimension the convex hull of a compact set is compact.
* `eigen_basis`: a linear isometry has an orthonormal basis of eigenvectors.
* `rotate`: vectors `z j` and `y j` for which `∑ Re ⟪L (z j), y j⟫` is zero for every symmetric `L` can be mixed by a unitary matrix so that each `y` is an imaginary multiple of its `z`, or `z` is zero.
-/

open Module Filter Topology
open scoped InnerProductSpace

namespace Lenticulum.WeightExists

theorem compact_hull {X : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [FiniteDimensional ℝ X] {s : Set X} (hs : IsCompact s) : IsCompact (convexHull ℝ s) := by
  obtain ⟨D, hD⟩ : ∃ D, D = finrank ℝ X + 1 := ⟨_, rfl⟩
  have h0 : IsCompact {w : Fin D → ℝ | (∀ i, 0 ≤ w i) ∧ ∑ i, w i = 1} := by
    refine (isCompact_Icc (a := (0 : Fin D → ℝ)) (b := 1)).of_isClosed_subset ?_ fun w hw => ⟨hw.1, fun i => ?_⟩
    · exact (isClosed_le continuous_const continuous_id).inter (isClosed_eq (by fun_prop) continuous_const)
    · exact (Finset.single_le_sum (fun j _ => hw.1 j) (Finset.mem_univ i)).trans_eq hw.2
  have h1 : IsCompact ({w : Fin D → ℝ | (∀ i, 0 ≤ w i) ∧ ∑ i, w i = 1} ×ˢ (Set.univ.pi fun _ : Fin D => s)) := h0.prod (isCompact_univ_pi fun _ => hs)
  have h2 : Continuous fun p : (Fin D → ℝ) × (Fin D → X) => ∑ i, p.1 i • p.2 i := by fun_prop
  have h3 := h1.image h2
  convert h3 using 1
  refine Set.Subset.antisymm (fun x hx => ?_) ?_
  · obtain ⟨ι, _, z, w, a1, a2, a3, a4, a5⟩ := eq_pos_convex_span_of_mem_convexHull hx
    have c1 : Fintype.card ι ≤ Fintype.card (Fin D) := by rw [Fintype.card_fin, hD]; exact (AffineIndependent.card_le_finrank_succ a2).trans (Nat.succ_le_succ (Submodule.finrank_le _))
    obtain ⟨e⟩ := Function.Embedding.nonempty_of_card_le c1
    have i0 : Nonempty ι := by
      by_contra h
      rw [not_nonempty_iff] at h
      simp at a4
    obtain ⟨i0⟩ := i0
    refine ⟨(Function.extend e w 0, Function.extend e z fun _ => z i0), ⟨⟨fun i => ?_, ?_⟩, fun i _ => ?_⟩, ?_⟩
    · by_cases h : ∃ a, e a = i
      · obtain ⟨a, rfl⟩ := h; simp only [e.injective.extend_apply]; exact (a3 a).le
      · simp only [Function.extend_apply' _ _ _ h]; exact le_rfl
    · rw [← a4]
      refine (Finset.sum_of_injOn e e.injective.injOn (fun _ _ => Finset.mem_coe.2 (Finset.mem_univ _)) (fun i _ h => ?_) fun a _ => (e.injective.extend_apply w 0 a).symm).symm
      exact Function.extend_apply' _ _ _ fun ⟨a, ha⟩ => h ⟨a, Finset.mem_coe.2 (Finset.mem_univ _), ha⟩
    · by_cases h : ∃ a, e a = i
      · obtain ⟨a, rfl⟩ := h; simp only [e.injective.extend_apply]; exact a1 ⟨a, rfl⟩
      · simp only [Function.extend_apply' _ _ _ h]; exact a1 ⟨i0, rfl⟩
    · rw [← a5]
      refine (Finset.sum_of_injOn e e.injective.injOn (fun _ _ => Finset.mem_coe.2 (Finset.mem_univ _)) (fun i _ h => ?_) fun a _ => ?_).symm
      · have : ¬ ∃ a, e a = i := fun ⟨a, ha⟩ => h ⟨a, Finset.mem_coe.2 (Finset.mem_univ _), ha⟩
        simp only [Function.extend_apply' _ _ _ this, Pi.zero_apply, zero_smul]
      · simp only [e.injective.extend_apply]
  · rintro x ⟨⟨w, z⟩, ⟨⟨w0, w1⟩, hz⟩, rfl⟩
    exact mem_convexHull_of_exists_fintype w z w0 w1 (fun i => hz i (Set.mem_univ i)) rfl

/-- A linear isometry of a space of finite dimension has an orthonormal basis of eigenvectors. -/
theorem eigen_basis {K : Type*} [NormedAddCommGroup K] [InnerProductSpace ℂ K] [FiniteDimensional ℂ K] (W : K →ₗᵢ[ℂ] K) : ∃ (b : OrthonormalBasis (Fin (finrank ℂ K)) ℂ K) (w : Fin (finrank ℂ K) → ℂ), ∀ i, W (b i) = w i • b i := by
  obtain ⟨f, hf⟩ : ∃ f : End ℂ K, f = W.toLinearMap := ⟨_, rfl⟩
  have fW : ∀ x, f x = W x := fun x => by rw [hf]; rfl
  have hin : ∀ x y, ⟪f x, f y⟫_ℂ = ⟪x, y⟫_ℂ := fun x y => by rw [fW, fW]; exact W.inner_map_map x y
  have ne : ∀ {a : ℂ} {x : K}, f x = a • x → x ≠ 0 → (starRingEnd ℂ) a * a = 1 := fun {a x} h hx => by
    have h1 := hin x x
    rw [h, inner_smul_left, inner_smul_right, ← mul_assoc] at h1
    exact mul_right_cancel₀ (inner_self_ne_zero.2 hx) (h1.trans (one_mul _).symm)
  have orth : ∀ {a b : ℂ} {x y : K}, a ≠ b → f x = a • x → f y = b • y → ⟪x, y⟫_ℂ = 0 := fun {a b x y} hab hx hy => by
    by_cases h0 : x = 0
    · rw [h0, inner_zero_left]
    have h1 := hin x y
    rw [hx, hy, inner_smul_left, inner_smul_right, ← mul_assoc] at h1
    by_contra h2
    have h3 : (starRingEnd ℂ) a * b = 1 := mul_right_cancel₀ h2 (h1.trans (one_mul _).symm)
    have h4 := ne hx h0
    have h5 : (starRingEnd ℂ) a ≠ 0 := left_ne_zero_of_mul_eq_one h4
    exact hab (mul_left_cancel₀ h5 (h4.trans h3.symm))
  have hO : OrthogonalFamily ℂ (fun a : f.Eigenvalues => f.eigenspace a) fun a => (f.eigenspace a).subtypeₗᵢ := by
    refine OrthogonalFamily.of_pairwise fun a b hab => ?_
    refine Submodule.isOrtho_iff_inner_eq.2 ?_
    exact fun x hx y hy => orth (fun h => hab (Subtype.ext h)) (End.mem_eigenspace_iff.1 hx) (End.mem_eigenspace_iff.1 hy)
  have hI : DirectSum.IsInternal fun a : f.Eigenvalues => f.eigenspace a := by
    rw [hO.isInternal_iff]
    obtain ⟨S, hS⟩ : ∃ S, S = (⨆ a : f.Eigenvalues, f.eigenspace (a : ℂ))ᗮ := ⟨_, rfl⟩
    rw [← hS]
    have mem : ∀ x, x ∈ S ↔ ∀ (a : f.Eigenvalues) u, f u = (a : ℂ) • u → ⟪u, x⟫_ℂ = 0 := fun x => by
      rw [hS, ← Submodule.iInf_orthogonal, Submodule.mem_iInf]
      exact forall_congr' fun a => by rw [Submodule.mem_orthogonal]; exact forall_congr' fun u => by rw [End.mem_eigenspace_iff]
    have inv : ∀ x ∈ S, f x ∈ S := fun x hx => (mem _).2 fun a u hu => by
      by_cases h0 : u = 0
      · rw [h0, inner_zero_left]
      have h1 := hin u x
      rw [(mem x).1 hx a u hu, hu, inner_smul_left] at h1
      exact (mul_eq_zero.1 h1).resolve_left (left_ne_zero_of_mul_eq_one (ne hu h0))
    by_contra hb
    have : Nontrivial S := Submodule.nontrivial_iff_ne_bot.2 hb
    obtain ⟨a, ha⟩ := End.exists_eigenvalue (f.restrict inv)
    obtain ⟨v, hv⟩ := ha.exists_hasEigenvector
    have h1 : f v = a • (v : K) := by have := congrArg Subtype.val hv.apply_eq_smul; simpa using this
    have h2 : (v : K) ≠ 0 := fun h => hv.2 (Subtype.ext h)
    have h3 : f.HasEigenvalue a := End.hasEigenvalue_of_hasEigenvector ⟨End.mem_eigenspace_iff.2 h1, h2⟩
    exact inner_self_ne_zero.2 h2 ((mem _).1 v.2 ⟨a, h3⟩ v h1)
  refine ⟨hI.subordinateOrthonormalBasis rfl hO, fun i => (hI.subordinateOrthonormalBasisIndex rfl i hO).val, fun i => ?_⟩
  rw [← fW]; exact End.mem_eigenspace_iff.1 (hI.subordinateOrthonormalBasis_subordinate rfl i hO)

section Weight

variable {E H : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E] [FiniteDimensional ℂ E] [NormedAddCommGroup H] [InnerProductSpace ℂ H] {J : Type*} [Fintype J]

/-- The products of a vector with the vectors `x j`. -/
noncomputable def products (x : J → H) : H →ₗ[ℂ] EuclideanSpace ℂ J where
  toFun u := WithLp.toLp 2 fun j => ⟪x j, u⟫_ℂ
  map_add' u v := by ext j; simp [inner_add_right]
  map_smul' a u := by ext j; simp [inner_smul_right]

/-- **Mixing.** If `∑ Re ⟪L (z j), y j⟫` is zero for every symmetric `L`, then there is an orthonormal basis `b` whose coordinates mix the vectors so that `y` is an imaginary multiple of `z`, or `z` is zero. -/
theorem rotate (z y : J → H) (hS : ∀ L : H →ₗ[ℂ] H, L.IsSymmetric → ∑ j, (⟪L (z j), y j⟫_ℂ).re = 0) : ∃ b : OrthonormalBasis (Fin (finrank ℂ (EuclideanSpace ℂ J))) ℂ (EuclideanSpace ℂ J),
    ∀ i, ∑ j, b i j • z j = 0 ∨ ∃ ω : ℝ, ∑ j, b i j • y j = (ω * Complex.I) • ∑ j, b i j • z j := by
  obtain ⟨P, hP⟩ : ∃ P, P = products fun j => z j + y j := ⟨_, rfl⟩
  obtain ⟨N, hN⟩ : ∃ N, N = products fun j => z j - y j := ⟨_, rfl⟩
  have nn : ∀ u, ‖P u‖ = ‖N u‖ := fun u => by
    have h1 := hS ((innerSL ℂ u).toLinearMap.smulRight u) fun a b => by
      simp only [LinearMap.smulRight_apply, ContinuousLinearMap.coe_coe, innerSL_apply_apply, inner_smul_left, inner_smul_right, inner_conj_symm]; ring
    rw [← sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _), EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq, ← sub_eq_zero, ← Finset.sum_sub_distrib, ← mul_zero 4, ← h1, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    have e : ∀ a b : ℂ, ‖a + b‖ ^ 2 - ‖a - b‖ ^ 2 = 4 * (a * (starRingEnd ℂ) b).re := fun a b => by
      rw [← Complex.normSq_eq_norm_sq, ← Complex.normSq_eq_norm_sq, Complex.normSq_add, Complex.normSq_sub]; ring
    have e1 : ‖P u j‖ ^ 2 - ‖N u j‖ ^ 2 = 4 * (⟪z j, u⟫_ℂ * (starRingEnd ℂ) ⟪y j, u⟫_ℂ).re := by
      rw [← e, hP, hN]; simp only [products, LinearMap.coe_mk, AddHom.coe_mk, inner_add_left, inner_sub_left]
    rw [e1]
    simp only [LinearMap.smulRight_apply, ContinuousLinearMap.coe_coe, innerSL_apply_apply, inner_smul_left, inner_conj_symm]
  have hk : LinearMap.ker N ≤ LinearMap.ker P := fun u hu => by
    rw [LinearMap.mem_ker] at hu ⊢; rw [← norm_eq_zero, nn, hu, norm_zero]
  obtain ⟨L, hL⟩ : ∃ L : LinearMap.range N →ₗᵢ[ℂ] EuclideanSpace ℂ J, ∀ u, L ⟨N u, u, rfl⟩ = P u := by
    obtain ⟨L, hL⟩ : ∃ L, L = ((LinearMap.ker N).liftQ P hk).comp N.quotKerEquivRange.symm.toLinearMap := ⟨_, rfl⟩
    have h1 : ∀ u, L ⟨N u, u, rfl⟩ = P u := fun u => by
      rw [hL, LinearMap.comp_apply, LinearEquiv.coe_toLinearMap]
      have : N.quotKerEquivRange.symm ⟨N u, u, rfl⟩ = (LinearMap.ker N).mkQ u := N.quotKerEquivRange_symm_apply_image u ⟨u, rfl⟩
      rw [this]; exact Submodule.liftQ_apply _ _ _
    exact ⟨⟨L, fun ⟨_, u, hu⟩ => by subst hu; rw [h1, nn]; rfl⟩, h1⟩
  obtain ⟨b, w, hb⟩ := eigen_basis L.extend
  refine ⟨b, fun i => ?_⟩
  obtain ⟨Z, hZ⟩ : ∃ Z, Z = ∑ j, b i j • z j := ⟨_, rfl⟩
  obtain ⟨Y, hY⟩ : ∃ Y, Y = ∑ j, b i j • y j := ⟨_, rfl⟩
  rw [← hZ, ← hY]
  have ip : ∀ (x : J → H) u, ⟪b i, products x u⟫_ℂ = ⟪∑ j, b i j • x j, u⟫_ℂ := fun x u => by
    rw [sum_inner, PiLp.inner_apply]
    exact Finset.sum_congr rfl fun j _ => by rw [inner_smul_left]; simp [products, mul_comm]
  have wn : (starRingEnd ℂ) (w i) * w i = 1 := by
    have h1 := L.extend.inner_map_map (b i) (b i)
    rw [hb, inner_smul_left, inner_smul_right, inner_self_eq_norm_sq_to_K, b.norm_eq_one] at h1
    simpa using h1
  obtain ⟨c, hc⟩ : ∃ c, c = (starRingEnd ℂ) (w i) := ⟨_, rfl⟩
  have hw : w i = (starRingEnd ℂ) c := by rw [hc, Complex.conj_conj]
  rw [hw, Complex.conj_conj] at wn
  have h1 : Z + Y = c • (Z - Y) := by
    refine ext_inner_right ℂ fun u => ?_
    have a1 : ⟪Z + Y, u⟫_ℂ = ⟪b i, P u⟫_ℂ := by rw [hP, ip]; simp only [smul_add, Finset.sum_add_distrib, hZ, hY]
    have a2 : ⟪Z - Y, u⟫_ℂ = ⟪b i, N u⟫_ℂ := by rw [hN, ip]; simp only [smul_sub, Finset.sum_sub_distrib, hZ, hY]
    have a3 : L.extend (N u) = P u := by rw [← hL u]; exact L.extend_apply ⟨N u, u, rfl⟩
    have a4 := L.extend.inner_map_map (b i) (N u)
    rw [a3, hb, inner_smul_left, hw, Complex.conj_conj] at a4
    rw [a1, inner_smul_left, a2, ← a4, ← mul_assoc, mul_comm _ c, wn, one_mul]
  have h2 : (c + 1) • Y = (c - 1) • Z := by
    have : (c + 1) • Y - (c - 1) • Z = Z + Y - c • (Z - Y) := by module
    rw [← sub_eq_zero, this, h1, sub_self]
  by_cases h3 : c + 1 = 0
  · left
    have h4 : c - 1 ≠ 0 := fun h => by
      have : (2 : ℂ) = 0 := by linear_combination h3 - h
      norm_num at this
    rw [h3, zero_smul] at h2
    exact (smul_eq_zero.1 h2.symm).resolve_left h4
  · right
    obtain ⟨r, hr⟩ : ∃ r, r = (c - 1) / (c + 1) := ⟨_, rfl⟩
    have h4 : Y = r • Z := by rw [hr, div_eq_inv_mul, mul_smul, ← h2, smul_smul, inv_mul_cancel₀ h3, one_smul]
    have h5 : (starRingEnd ℂ) r = -r := by
      have h6 : (starRingEnd ℂ) c + 1 ≠ 0 := fun h => h3 (by have := congrArg (starRingEnd ℂ) h; simpa using this)
      rw [hr, map_div₀, map_sub, map_add, map_one, ← neg_div, div_eq_div_iff h6 h3]
      linear_combination 2 * wn
    refine ⟨r.im, h4.trans ?_⟩
    congr 1
    have h7 := congrArg Complex.re h5
    rw [Complex.conj_re, Complex.neg_re] at h7
    apply Complex.ext <;> simp
    linarith

omit [FiniteDimensional ℂ E] in
/-- A form is summed over the mixed vectors as over the old ones. -/
theorem mixed_sum (C : E →ₗ[ℂ] E) (v : J → E) {n : ℕ} (b : OrthonormalBasis (Fin n) ℂ (EuclideanSpace ℂ J)) : ∑ i, ⟪∑ j, b i j • v j, C (∑ j, b i j • v j)⟫_ℂ = ∑ j, ⟪v j, C (v j)⟫_ℂ := by
  classical
  have h1 : ∀ j l, ∑ i, (starRingEnd ℂ) (b i j) * b i l = if j = l then 1 else 0 := fun j l => by
    have := b.sum_inner_mul_inner (EuclideanSpace.single l 1) (EuclideanSpace.single j 1)
    simp only [EuclideanSpace.inner_single_left, EuclideanSpace.inner_single_right, map_one, one_mul] at this
    rw [← Finset.sum_congr rfl fun i _ => mul_comm (b i l) _, this]
    simp
  simp only [map_sum, map_smul, sum_inner, inner_sum, inner_smul_left, inner_smul_right]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun l _ => ?_
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm]
  have h2 : ∀ j, ∑ i, b i l * ((starRingEnd ℂ) (b i j) * ⟪v j, C (v l)⟫_ℂ) = if j = l then ⟪v j, C (v l)⟫_ℂ else 0 := fun j => by
    rw [Finset.sum_congr rfl fun i _ => show b i l * ((starRingEnd ℂ) (b i j) * ⟪v j, C (v l)⟫_ℂ) = (starRingEnd ℂ) (b i j) * b i l * ⟪v j, C (v l)⟫_ℂ by ring, ← Finset.sum_mul, h1]
    split_ifs <;> simp
  simp only [h2, Finset.sum_ite_eq', Finset.mem_univ, ite_true]

/-- **An inequality at all frequencies gives a weight** (Kalman, Yakubovich, Popov). -/
theorem exists_weight [FiniteDimensional ℂ H] (h y : E →ₗ[ℂ] H) (C : E →ₗ[ℂ] E) (hq : ∀ v, v ≠ 0 → (h v = 0 ∨ ∃ ω : ℝ, y v = (ω * Complex.I) • h v) → 0 < (⟪v, C v⟫_ℂ).re) :
    ∃ L : H →ₗ[ℂ] H, L.IsSymmetric ∧ ∀ v, 0 ≤ (⟪L (h v), y v⟫_ℂ).re + (⟪v, C v⟫_ℂ).re := by
  have : FiniteDimensional ℝ (H →ₗ[ℂ] H) := Module.Finite.trans ℂ _
  -- the symmetric operators
  obtain ⟨S, hS⟩ : ∃ S : Submodule ℝ (H →ₗ[ℂ] H), ∀ L, L ∈ S ↔ L.IsSymmetric := ⟨{
    carrier := {L | L.IsSymmetric}
    add_mem' := fun ha hb => ha.add hb
    zero_mem' := LinearMap.IsSymmetric.zero
    smul_mem' := fun r L hL a b => by
      change ⟪(r : ℂ) • L a, b⟫_ℂ = ⟪a, (r : ℂ) • L b⟫_ℂ
      rw [inner_smul_left, inner_smul_right, Complex.conj_ofReal, hL a b] }, fun _ => Iff.rfl⟩
  obtain ⟨n, B, hB⟩ : ∃ (n : ℕ) (B : Fin n → H →ₗ[ℂ] H), (∀ k, (B k).IsSymmetric) ∧ ∀ L : H →ₗ[ℂ] H, L.IsSymmetric → ∃ g : Fin n → ℝ, L = ∑ k, (g k : ℂ) • B k :=
    ⟨_, fun k => finBasis ℝ S k, fun k => (hS _).1 (finBasis ℝ S k).2, fun L hL => ⟨(finBasis ℝ S).repr ⟨L, (hS _).2 hL⟩, by
      have := congrArg Subtype.val ((finBasis ℝ S).sum_repr ⟨L, (hS _).2 hL⟩)
      refine Eq.trans this.symm ?_
      simp only [Submodule.coe_sum, Submodule.coe_smul]; rfl⟩⟩
  obtain ⟨Ψ, hΨ⟩ : ∃ Ψ : E → (Fin n → ℝ) × ℝ, Ψ = fun v => (fun k => (⟪B k (h v), y v⟫_ℂ).re, (⟪v, C v⟫_ℂ).re) := ⟨_, rfl⟩
  have hc : Continuous Ψ := by
    rw [hΨ]
    exact (continuous_pi fun k =>
      Complex.continuous_re.comp (((B k).comp h).continuous_of_finiteDimensional.inner y.continuous_of_finiteDimensional)).prodMk (Complex.continuous_re.comp (continuous_id.inner C.continuous_of_finiteDimensional))
  have : ProperSpace E := FiniteDimensional.proper ℂ E
  have hK := (isCompact_sphere (0 : E) 1).image hc
  have disj : Disjoint (convexHull ℝ (Ψ '' Metric.sphere 0 1)) ({0} ×ˢ Set.Iic (0 : ℝ)) := by
    rw [Set.disjoint_left]
    rintro ⟨φ, r⟩ h1 ⟨h2, h3⟩
    obtain ⟨J, _, w, p, w0, w1, hp, hx⟩ := mem_convexHull_iff_exists_fintype.1 h1
    choose v hv hv' using hp
    obtain ⟨v', hv2⟩ : ∃ v' : J → E, v' = fun j => (Real.sqrt (w j) : ℂ) • v j := ⟨_, rfl⟩
    have sH : ∀ (f g : E →ₗ[ℂ] H) j, (⟪f (v' j), g (v' j)⟫_ℂ).re = w j * (⟪f (v j), g (v j)⟫_ℂ).re := fun f g j => by
      rw [hv2, map_smul, map_smul, inner_smul_left, inner_smul_right, Complex.conj_ofReal, ← mul_assoc, ← Complex.ofReal_mul, Real.mul_self_sqrt (w0 j), Complex.re_ofReal_mul]
    have sE : ∀ (g : E →ₗ[ℂ] E) j, (⟪v' j, g (v' j)⟫_ℂ).re = w j * (⟪v j, g (v j)⟫_ℂ).re := fun g j => by
      rw [hv2, map_smul, inner_smul_left, inner_smul_right, Complex.conj_ofReal, ← mul_assoc, ← Complex.ofReal_mul, Real.mul_self_sqrt (w0 j), Complex.re_ofReal_mul]
    have x1 : ∀ k, ∑ j, w j * (⟪B k (h (v j)), y (v j)⟫_ℂ).re = 0 := fun k => by
      have := congrFun (congrArg Prod.fst hx) k
      rw [Set.mem_singleton_iff.1 h2, Prod.fst_sum, Finset.sum_apply] at this
      rw [← Pi.zero_apply (M := fun _ => ℝ) k, ← this]
      exact Finset.sum_congr rfl fun j _ => by rw [← hv' j, hΨ]; rfl
    have x2 : ∑ j, w j * (⟪v j, C (v j)⟫_ℂ).re ≤ 0 := by
      have := congrArg Prod.snd hx
      rw [Prod.snd_sum] at this
      refine le_of_eq_of_le ?_ (this.le.trans h3)
      exact Finset.sum_congr rfl fun j _ => by rw [← hv' j, hΨ]; rfl
    obtain ⟨b, hb⟩ := rotate (fun j => h (v' j)) (fun j => y (v' j)) fun L hL => by
      obtain ⟨g, hg⟩ := hB.2 L hL
      have e : ∀ j, (⟪L (h (v' j)), y (v' j)⟫_ℂ).re = ∑ k, g k * (w j * (⟪B k (h (v j)), y (v j)⟫_ℂ).re) := fun j => by
        rw [hg, LinearMap.sum_apply, sum_inner, Complex.re_sum]
        refine Finset.sum_congr rfl fun k _ => ?_
        rw [LinearMap.smul_apply, inner_smul_left, Complex.conj_ofReal, Complex.re_ofReal_mul]
        exact congrArg (g k * ·) (sH ((B k).comp h) y j)
      simp only [e]
      rw [Finset.sum_comm]
      exact Finset.sum_eq_zero fun k _ => by rw [← Finset.mul_sum, x1, mul_zero]
    obtain ⟨u, hu⟩ : ∃ u, u = fun i => ∑ j, b i j • v' j := ⟨_, rfl⟩
    have pos : ∀ i, u i ≠ 0 → 0 < (⟪u i, C (u i)⟫_ℂ).re := fun i hi => hq _ hi (by
      have e : ∀ f : E →ₗ[ℂ] H, f (u i) = ∑ j, b i j • f (v' j) := fun f => by rw [hu]; simp only [map_sum, map_smul]
      rw [e, e]; exact hb i)
    have s1 := congrArg Complex.re (mixed_sum C v' b)
    have s2 := congrArg Complex.re (mixed_sum LinearMap.id v' b)
    rw [Complex.re_sum, Complex.re_sum, Finset.sum_congr rfl fun j _ => sE C j] at s1
    rw [Complex.re_sum, Complex.re_sum, Finset.sum_congr rfl fun j _ => sE LinearMap.id j] at s2
    have s3 : ∑ j, w j * (⟪v j, (LinearMap.id : E →ₗ[ℂ] E) (v j)⟫_ℂ).re = 1 := by
      rw [← w1]
      refine Finset.sum_congr rfl fun j _ => ?_
      have : ‖v j‖ = 1 := by simpa using hv j
      rw [LinearMap.id_apply, inner_self_eq_norm_sq_to_K, this]; simp
    have s4 : ∀ i, u i = 0 := fun i => by
      by_contra h4
      have : 0 < ∑ i, (⟪u i, C (u i)⟫_ℂ).re := Finset.sum_pos' (fun i _ => by
        by_cases h5 : u i = 0
        · rw [h5, inner_zero_left]; simp
        · exact (pos i h5).le) ⟨i, Finset.mem_univ i, pos i h4⟩
      rw [hu] at this
      linarith
    have s5 : ∀ i, ∑ j, b i j • v' j = 0 := fun i => (congrFun hu i).symm.trans (s4 i)
    simp only [s5, s3, inner_zero_left, Complex.zero_re, Finset.sum_const_zero] at s2
    exact zero_ne_one s2
  -- the hyperplane between them
  obtain ⟨f, a, a', h1, h2, h3⟩ := geometric_hahn_banach_compact_closed (convex_convexHull ℝ _) (compact_hull hK) ((convex_singleton _).prod (convex_Iic _)) (isClosed_singleton.prod isClosed_Iic) disj
  obtain ⟨g, hg⟩ : ∃ g : Fin n → ℝ, g = fun k => -f (Pi.single k 1, 0) := ⟨_, rfl⟩
  obtain ⟨r, hr⟩ : ∃ r, r = -f (0, 1) := ⟨_, rfl⟩
  have fe : ∀ φ t, f (φ, t) = -∑ k, g k * φ k - r * t := fun φ t => by
    have e : (φ, t) = ∑ k, φ k • ((Pi.single k 1, 0) : (Fin n → ℝ) × ℝ) + t • ((0, 1) : (Fin n → ℝ) × ℝ) := by
      refine Prod.ext (funext fun l => ?_) ?_
      · simp [Prod.fst_sum, Finset.sum_apply, Pi.single_apply]
      · simp [Prod.snd_sum]
    rw [e, map_add, map_sum, map_smul, hr, hg]
    simp only [map_smul, smul_eq_mul, neg_mul, Finset.sum_neg_distrib, neg_neg]
    rw [Finset.sum_congr rfl fun k _ => mul_comm (φ k) _]; ring
  have a0 : a' < 0 := by have := h3 (0, 0) ⟨rfl, Set.mem_Iic.2 le_rfl⟩; rw [fe] at this; simpa using this
  have r0 : 0 ≤ r := by
    by_contra h4
    have h5 := h3 (0, (a' - 1) / (-r)) ⟨rfl, Set.mem_Iic.2 (div_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith))⟩
    rw [fe] at h5
    have h6 : r * ((a' - 1) / -r) = 1 - a' := by
      rw [div_neg, mul_neg, mul_div_cancel₀ _ (by linarith : r ≠ 0)]; ring
    rw [h6] at h5
    simp only [Pi.zero_apply, mul_zero, Finset.sum_const_zero, neg_zero] at h5
    linarith
  obtain ⟨L, hL⟩ : ∃ L : H →ₗ[ℂ] H, L = ∑ k, (g k : ℂ) • B k := ⟨_, rfl⟩
  have Ls : L.IsSymmetric := by
    rw [hL]; exact LinearMap.isSymmetric_sum _ fun k _ => (hB.1 k).smul (Complex.conj_ofReal _)
  have base : ∀ v ∈ Metric.sphere (0 : E) 1, -a < (⟪L (h v), y v⟫_ℂ).re + r * (⟪v, C v⟫_ℂ).re := fun v hv => by
    have h4 := h1 _ (subset_convexHull ℝ _ ⟨v, hv, rfl⟩)
    have e : (⟪L (h v), y v⟫_ℂ).re = ∑ k, g k * (⟪B k (h v), y v⟫_ℂ).re := by
      rw [hL, LinearMap.sum_apply, sum_inner, Complex.re_sum]
      exact Finset.sum_congr rfl fun k _ => by rw [LinearMap.smul_apply, inner_smul_left, Complex.conj_ofReal, Complex.re_ofReal_mul]
    rw [hΨ] at h4
    simp only [fe] at h4
    rw [e]; linarith
  have low : ∀ (t : ℝ), ((t : ℂ) • L).IsSymmetric ∧ ∀ v, (⟪((t : ℂ) • L) (h v), y v⟫_ℂ).re = t * (⟪L (h v), y v⟫_ℂ).re := fun t =>
    ⟨Ls.smul (Complex.conj_ofReal _), fun v => by rw [LinearMap.smul_apply, inner_smul_left, Complex.conj_ofReal, Complex.re_ofReal_mul]⟩
  obtain ⟨t, ht⟩ : ∃ t : ℝ, ∀ v ∈ Metric.sphere (0 : E) 1, 0 ≤ t * (⟪L (h v), y v⟫_ℂ).re + (⟪v, C v⟫_ℂ).re := by
    rcases r0.eq_or_lt with h4 | h4
    · obtain ⟨M, hM⟩ := (isCompact_sphere (0 : E) 1).exists_bound_of_continuousOn (f := fun v => (⟪v, C v⟫_ℂ).re) (Complex.continuous_re.comp (continuous_id.inner C.continuous_of_finiteDimensional)).continuousOn
      refine ⟨|M| / (-a), fun v hv => ?_⟩
      have h5 := base v hv
      rw [← h4, zero_mul, add_zero] at h5
      have h6 := (abs_le.1 ((hM v hv).trans (le_abs_self M))).1
      have h7 := mul_le_mul_of_nonneg_left h5.le (div_nonneg (abs_nonneg M) (by linarith : 0 ≤ -a))
      rw [div_mul_cancel₀ _ (by linarith : -a ≠ 0)] at h7
      linarith
    · refine ⟨1 / r, fun v hv => ?_⟩
      have h5 := mul_le_mul_of_nonneg_left (base v hv).le (by positivity : 0 ≤ 1 / r)
      have h6 : 0 ≤ 1 / r * -a := mul_nonneg (by positivity) (by linarith)
      have h7 : 1 / r * (r * (⟪v, C v⟫_ℂ).re) = (⟪v, C v⟫_ℂ).re := by field_simp
      linarith
  refine ⟨(t : ℂ) • L, (low t).1, fun v => ?_⟩
  rw [(low t).2]
  by_cases h0 : v = 0
  · rw [h0]; simp
  obtain ⟨w, hw⟩ : ∃ w, w = ((‖v‖⁻¹ : ℝ) : ℂ) • v := ⟨_, rfl⟩
  have n0 := norm_pos_iff.2 h0
  have h4 := ht w (by rw [hw, mem_sphere_zero_iff_norm, norm_smul, Complex.norm_real, norm_inv, norm_norm, inv_mul_cancel₀ n0.ne'])
  rw [hw] at h4
  simp only [map_smul, inner_smul_left, inner_smul_right, Complex.conj_ofReal, Complex.re_ofReal_mul] at h4
  have h5 : 0 ≤ ‖v‖⁻¹ * ‖v‖⁻¹ * (t * (⟪L (h v), y v⟫_ℂ).re + (⟪v, C v⟫_ℂ).re) := by linarith
  exact nonneg_of_mul_nonneg_right h5 (by positivity)

/-- **A weight for one operator, with a bound.** The inequality is for `B z + e = i ω z` with `ω ≠ 0`, and an extra term `e` that costs `M * ‖e‖ ^ 2`. That `e` is arbitrary bounds the weight `L`. -/
theorem bounded_weight [FiniteDimensional ℂ H] (B T : H →ₗ[ℂ] H) {a a' M : ℝ} (hM : 0 < M) (ha : a' < a) (hq : ∀ (ω : ℝ) (z e : H), ω ≠ 0 → B z + e = (ω * Complex.I) • z → a * ‖z‖ ^ 2 ≤ (⟪z, T z⟫_ℂ).re + M * ‖e‖ ^ 2) :
    ∃ L : H →ₗ[ℂ] H, L.IsSymmetric ∧ ∀ z, ‖L z‖ ^ 2 ≤ 4 * M * ((⟪L z, B z⟫_ℂ).re + (⟪z, T z⟫_ℂ).re - a' * ‖z‖ ^ 2) := by
  -- the frequency zero is a limit
  have h0 : ∀ (ω : ℝ) (z e : H), B z + e = (ω * Complex.I) • z → a * ‖z‖ ^ 2 ≤ (⟪z, T z⟫_ℂ).re + M * ‖e‖ ^ 2 := fun ω z e he => by
    by_cases h : ω = 0
    · have h1 : Tendsto (fun t : ℝ => (⟪z, T z⟫_ℂ).re + M * ‖e + ((t : ℂ) * Complex.I) • z‖ ^ 2) (𝓝[≠] 0) (𝓝 ((⟪z, T z⟫_ℂ).re + M * ‖e‖ ^ 2)) := by
        have h2 : Continuous fun t : ℝ => (⟪z, T z⟫_ℂ).re + M * ‖e + ((t : ℂ) * Complex.I) • z‖ ^ 2 := by fun_prop
        have h3 := (h2.tendsto 0).mono_left (nhdsWithin_le_nhds (s := {0}ᶜ))
        simpa using h3
      refine ge_of_tendsto h1 (eventually_nhdsWithin_of_forall fun t ht => hq t z _ ht ?_)
      rw [← add_assoc, he, h]; simp
    · exact hq ω z e h he
  obtain ⟨h, hh⟩ : ∃ h : WithLp 2 (H × H) →ₗ[ℂ] H, ∀ v, h v = v.fst := ⟨WithLp.fstₗ 2 ℂ H H, fun _ => rfl⟩
  obtain ⟨g, hg⟩ : ∃ g : WithLp 2 (H × H) →ₗ[ℂ] H, ∀ v, g v = v.snd := ⟨WithLp.sndₗ 2 ℂ H H, fun _ => rfl⟩
  obtain ⟨C, hC⟩ : ∃ C : WithLp 2 (H × H) →ₗ[ℂ] WithLp 2 (H × H), ∀ v, C v = WithLp.toLp 2 (T v.fst - (a' : ℂ) • v.fst, (M : ℂ) • v.snd) :=
    ⟨(WithLp.linearEquiv 2 ℂ (H × H)).symm.toLinearMap.comp ((T.comp h - (a' : ℂ) • h).prod ((M : ℂ) • g)), fun v => by rw [← hh, ← hg]; rfl⟩
  have sq : ∀ z : H, (⟪z, z⟫_ℂ).re = ‖z‖ ^ 2 := fun z => by rw [inner_self_eq_norm_sq_to_K]; norm_cast
  have hF : ∀ v, (⟪v, C v⟫_ℂ).re = (⟪v.fst, T v.fst⟫_ℂ).re - a' * ‖v.fst‖ ^ 2 + M * ‖v.snd‖ ^ 2 := fun v => by
    rw [hC, WithLp.prod_inner_apply]
    change (⟪v.fst, T v.fst - (a' : ℂ) • v.fst⟫_ℂ + ⟪v.snd, (M : ℂ) • v.snd⟫_ℂ).re = _
    rw [Complex.add_re, inner_sub_right, inner_smul_right, inner_smul_right, Complex.sub_re, Complex.re_ofReal_mul, Complex.re_ofReal_mul, sq, sq]
  obtain ⟨L, hL, hw⟩ := exists_weight h (B.comp h + g) C fun v hv hω => by
    rw [hF]
    by_cases hz : v.fst = 0
    · have : v.snd ≠ 0 := fun h1 => hv (WithLp.ofLp_injective 2 (Prod.ext hz h1))
      rw [hz]; simp only [inner_zero_left, Complex.zero_re, norm_zero]; have := norm_pos_iff.2 this; simp; positivity
    · obtain hω | ⟨ω, hω⟩ := hω
      · exact absurd ((hh v).symm.trans hω) hz
      · have h1 := h0 ω v.fst v.snd (by rw [← hh, ← hω, LinearMap.add_apply, LinearMap.comp_apply, hg])
        have h2 : 0 < ‖v.fst‖ ^ 2 := by have := norm_pos_iff.2 hz; positivity
        have := mul_lt_mul_of_pos_right ha h2
        linarith
  refine ⟨L, hL, fun z => ?_⟩
  have h1 := hw (WithLp.toLp 2 (z, ((-(1 / (2 * M)) : ℝ) : ℂ) • L z))
  rw [hF, LinearMap.add_apply, LinearMap.comp_apply, hh, hg] at h1
  change 0 ≤ (⟪L z, B z + ((-(1 / (2 * M)) : ℝ) : ℂ) • L z⟫_ℂ).re + ((⟪z, T z⟫_ℂ).re - a' * ‖z‖ ^ 2 + M * ‖((-(1 / (2 * M)) : ℝ) : ℂ) • L z‖ ^ 2) at h1
  rw [inner_add_right, inner_smul_right, Complex.add_re, Complex.re_ofReal_mul, sq, norm_smul, Complex.norm_real, Real.norm_eq_abs, mul_pow, sq_abs] at h1
  have h2 := mul_nonneg (by positivity : 0 ≤ 4 * M) h1
  have h3 : 4 * M * (-(1 / (2 * M)) * ‖L z‖ ^ 2) = -2 * ‖L z‖ ^ 2 := by field_simp; ring
  have h4 : 4 * M * (M * ((-(1 / (2 * M))) ^ 2 * ‖L z‖ ^ 2)) = ‖L z‖ ^ 2 := by field_simp; ring
  linarith

/-- The same for a form that is the inner product of two linear maps, in coordinates `Φ`. -/
theorem weight_image {V : Type*} [AddCommGroup V] [Module ℂ V] [FiniteDimensional ℂ H] {Φ : V →ₗ[ℂ] H} (hΦ : Function.Bijective Φ) (f S Q : Module.End ℂ V) {a a' M : ℝ} (hM : 0 < M) (ha : a' < a)
    (hq : ∀ (ω : ℝ) (z e : V), ω ≠ 0 → z - f z + e = (ω * Complex.I) • z → a * ‖Φ z‖ ^ 2 ≤ (⟪Φ (S z), Φ (Q z)⟫_ℂ).re + M * ‖Φ e‖ ^ 2) :
    ∃ L : H →ₗ[ℂ] H, L.IsSymmetric ∧ ∀ z, ‖L (Φ z)‖ ^ 2 ≤ 4 * M * ((⟪L (Φ z), Φ (z - f z)⟫_ℂ).re + (⟪Φ (S z), Φ (Q z)⟫_ℂ).re - a' * ‖Φ z‖ ^ 2) := by
  obtain ⟨e, he⟩ : ∃ e : V ≃ₗ[ℂ] H, ∀ v, e v = Φ v := ⟨LinearEquiv.ofBijective Φ hΦ, fun _ => rfl⟩
  have back : ∀ z, Φ (e.symm z) = z := fun z => by rw [← he, e.apply_symm_apply]
  obtain ⟨B, hB⟩ : ∃ B : H →ₗ[ℂ] H, ∀ z, B z = Φ (e.symm z - f (e.symm z)) := ⟨Φ.comp ((LinearMap.id - f).comp e.symm.toLinearMap), fun _ => rfl⟩
  obtain ⟨T, hT⟩ : ∃ T : H →ₗ[ℂ] H, ∀ z, ⟪z, T z⟫_ℂ = ⟪Φ (S (e.symm z)), Φ (Q (e.symm z))⟫_ℂ :=
    ⟨(LinearMap.adjoint (Φ.comp (S.comp e.symm.toLinearMap))).comp (Φ.comp (Q.comp e.symm.toLinearMap)), fun z => LinearMap.adjoint_inner_right _ _ _⟩
  obtain ⟨L, hL, hw⟩ := bounded_weight B T hM ha fun ω z d hω hz => by
    have h1 := hq ω (e.symm z) (e.symm d) hω (e.injective (by rw [he, map_add, back, ← hB, hz, map_smul, e.apply_symm_apply]))
    rwa [back, back, ← hT] at h1
  refine ⟨L, hL, fun z => ?_⟩
  have h1 := hw (Φ z)
  rwa [hT, hB, show e.symm (Φ z) = z by rw [← he, e.symm_apply_apply]] at h1

end Weight

end Lenticulum.WeightExists
