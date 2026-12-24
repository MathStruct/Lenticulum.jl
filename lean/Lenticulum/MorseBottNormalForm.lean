import Lenticulum.MorseBott
import Lenticulum.UniversalApproximation
import Mathlib.Analysis.Calculus.InverseFunctionTheorem.ContDiff
import Mathlib.Analysis.Calculus.TaylorIntegral
import Mathlib.LinearAlgebra.QuadraticForm.Real

/-!
# The Morse–Bott lemma

Vault note: `Morse-Bott Critical Manifolds`, §2. Near a point of a critical manifold on which the kernel of the Hessian is the tangent space, there are
coordinates in which the energy is a constant plus a sum of squares with signs (`morseBott_lemma`).

The proof follows the note up to one step. Taylor's formula with integral remainder gives `E(z, s) = E(p) + ⟪A(z, s) z, z⟫`. The note then eliminates with
leading minors; here `A = Rᵀ J R` with `J = A(p)` and `R` a smooth square root of `J⁻¹ A` near the identity (`exists_symmetric_root`), so the coordinate is
`w = R(z, s) z`, and its derivative at the point is the identity.
-/

open Metric Set Filter Topology
open scoped InnerProductSpace ContDiff

namespace Lenticulum

/-! ### A smooth square root near the identity -/

section Root

variable {𝔸 : Type*} [NormedRing 𝔸] [NormedAlgebra ℝ 𝔸] [CompleteSpace 𝔸]

/-- Squaring has a smooth local inverse at `1`. -/
theorem exists_sqrt_near_one : ∃ ρ : 𝔸 → 𝔸, ρ 1 = 1 ∧ ContDiffAt ℝ ω ρ 1 ∧ (∀ᶠ y in 𝓝 1, ρ y * ρ y = y) ∧ ∀ᶠ x in 𝓝 1, ρ (x * x) = x := by
  let e : 𝔸 ≃L[ℝ] 𝔸 := ContinuousLinearEquiv.smulLeft (Units.mk0 (2 : ℝ) two_ne_zero)
  have hf : ContDiffAt ℝ ω (fun x : 𝔸 => x * x) 1 := (contDiff_id.mul contDiff_id).contDiffAt
  have hf' : HasFDerivAt (fun x : 𝔸 => x * x) (e : 𝔸 →L[ℝ] 𝔸) 1 := by
    refine ((hasFDerivAt_id (1 : 𝔸)).mul' (hasFDerivAt_id (1 : 𝔸))).congr_fderiv ?_
    ext v
    change (1 : 𝔸) * v + v * 1 = (2 : ℝ) • v
    rw [one_mul, mul_one, two_smul]
  have hs := hf.hasStrictFDerivAt hf' (by simp)
  have h1 : (1 : 𝔸) * 1 = 1 := one_mul 1
  refine ⟨hf.localInverse hf' (by simp), ?_, ?_, ?_, hs.eventually_left_inverse⟩
  · have := hf.localInverse_apply_image hf' (by simp)
    simpa only [h1] using this
  · have := hf.to_localInverse hf' (by simp)
    simpa only [h1] using this
  · have h3 : 𝓝 (1 : 𝔸) = 𝓝 ((1 : 𝔸) * 1) := by rw [h1]
    rw [h3]; exact hs.eventually_right_inverse

variable [StarRing 𝔸] [ContinuousStar 𝔸]

/-- **Symmetric elements near an invertible symmetric `J` are `Rᵀ J R`**, with `R` smooth in the element and `1` at `J`. -/
theorem exists_symmetric_root {J Ji : 𝔸} (h1 : J * Ji = 1) (h2 : Ji * J = 1) (hJ : star J = J) :
    ∃ R : 𝔸 → 𝔸, R J = 1 ∧ ContDiffAt ℝ ω R J ∧ ∀ᶠ A in 𝓝 J, star A = A → star (R A) * J * R A = A := by
  obtain ⟨ρ, hρ1, hρ, hsq, hleft⟩ := exists_sqrt_near_one (𝔸 := 𝔸)
  have hJi : star Ji = Ji := by
    have h3 : star Ji * J = 1 := by rw [← hJ, ← star_mul, h1, star_one]
    calc star Ji = star Ji * (J * Ji) := by rw [h1, mul_one]
      _ = Ji := by rw [← mul_assoc, h3, one_mul]
  have hl : ContDiffAt ℝ ω (fun A => Ji * A) J := (contDiff_const.mul contDiff_id).contDiffAt
  have hR : ContDiffAt ℝ ω (fun A => ρ (Ji * A)) J := ContDiffAt.comp J (by rwa [h2]) hl
  refine ⟨fun A => ρ (Ji * A), by simp only [h2, hρ1], hR, ?_⟩
  have t1 : Tendsto (fun A => Ji * A) (𝓝 J) (𝓝 1) := by simpa only [h2] using hl.continuousAt.tendsto
  have t2 : Tendsto (fun A => Ji * star (ρ (Ji * A)) * J) (𝓝 J) (𝓝 1) := by
    have h3 : Tendsto (fun A => ρ (Ji * A)) (𝓝 J) (𝓝 1) := by simpa only [h2, hρ1] using hR.continuousAt.tendsto
    have h4 := (h3.star.const_mul Ji).mul_const J
    rwa [star_one, mul_one, h2] at h4
  filter_upwards [t1.eventually hsq, t2.eventually hleft] with A hA hx hs
  set R := ρ (Ji * A)
  have h5 : Ji * star R * J * (Ji * star R * J) = Ji * A := by
    calc _ = Ji * star R * (J * Ji) * star R * J := by noncomm_ring
      _ = Ji * star (R * R) * J := by rw [h1, mul_one, star_mul]; noncomm_ring
      _ = Ji * A * (Ji * J) := by rw [hA, star_mul, hs, hJi]; noncomm_ring
      _ = _ := by rw [h2, mul_one]
  rw [h5] at hx
  change R = _ at hx
  have h6 : star R * J = J * R := by
    calc star R * J = J * Ji * (star R * J) := by rw [h1, one_mul]
      _ = J * (Ji * star R * J) := by noncomm_ring
      _ = J * R := congrArg _ hx.symm
  rw [h6, mul_assoc, hA, ← mul_assoc, h1, one_mul]

end Root

/-! ### Taylor's formula in the normal variable -/

section Taylor

variable {Z S : Type*} [NormedAddCommGroup Z] [InnerProductSpace ℝ Z] [FiniteDimensional ℝ Z] [NormedAddCommGroup S] [NormedSpace ℝ S]

/-- The normal block of the second derivative, as an operator. -/
noncomputable def normalBlock (E : Z × S → ℝ) (x : Z × S) : Z →L[ℝ] Z :=
  partialGradL Z S ∘L fderiv ℝ (fderiv ℝ E) x ∘L ContinuousLinearMap.inl ℝ Z S

theorem inner_normalBlock (E : Z × S → ℝ) (x : Z × S) (v w : Z) : ⟪normalBlock E x v, w⟫_ℝ = fderiv ℝ (fderiv ℝ E) x (v, 0) (w, 0) := by
  change ⟪(InnerProductSpace.toDual ℝ Z).symm (fderiv ℝ (fderiv ℝ E) x (v, 0) ∘L ContinuousLinearMap.inl ℝ Z S), w⟫_ℝ = _
  rw [InnerProductSpace.toDual_symm_apply]; simp

variable {n : ℕ∞} {E : Z × S → ℝ} {U : Set (Z × S)}

theorem contDiffOn_normalBlock (hU : IsOpen U) (hE : ContDiffOn ℝ (n + 2) E U) : ContDiffOn ℝ n (normalBlock E) U := by
  have h1 : ContDiffOn ℝ (n + 1) (fderiv ℝ E) U := hE.fderiv_of_isOpen hU (by rw [add_assoc, one_add_one_eq_two])
  have h2 := h1.fderiv_of_isOpen (m := (n : WithTop ℕ∞)) hU le_rfl
  exact contDiffOn_const.clm_comp (h2.clm_comp contDiffOn_const)

theorem normalBlock_symm (hU : IsOpen U) (hE : ContDiffOn ℝ (n + 2) E U) {x : Z × S} (hx : x ∈ U) (v w : Z) :
    ⟪normalBlock E x v, w⟫_ℝ = ⟪normalBlock E x w, v⟫_ℝ := by
  have h1 : IsSymmSndFDerivAt ℝ E x := (hE.contDiffAt (hU.mem_nhds hx)).isSymmSndFDerivAt (by simp)
  rw [inner_normalBlock, inner_normalBlock, h1.eq]

/-- The matrix `A` of the note. -/
noncomputable def remainder (E : Z × S → ℝ) (x : Z × S) : Z →L[ℝ] Z := ∫ t in (0 : ℝ)..1, (1 - t) • normalBlock E (t • x.1, x.2)

/-- A product of balls: with `(z, s)` it contains the segment from `(0, s)`. -/
theorem ball_segment_mem {r : ℝ} {s₀ : S} {x : Z × S} (hx : x ∈ ball (0 : Z) r ×ˢ ball s₀ r) {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) :
    (t • x.1, x.2) ∈ ball (0 : Z) r ×ˢ ball s₀ r := by
  refine ⟨?_, hx.2⟩
  rw [mem_ball_zero_iff, norm_smul, Real.norm_of_nonneg ht.1]
  exact (mul_le_of_le_one_left (norm_nonneg _) ht.2).trans_lt (mem_ball_zero_iff.mp hx.1)

variable {r : ℝ} {s₀ : S}

theorem contDiffOn_integrand (hE : ContDiffOn ℝ (n + 2) E (ball (0 : Z) r ×ˢ ball s₀ r)) :
    ContDiffOn ℝ n (Function.uncurry fun (x : Z × S) (t : ℝ) => (1 - t) • normalBlock E (t • x.1, x.2))
      ((ball (0 : Z) r ×ˢ ball s₀ r) ×ˢ uIcc (0 : ℝ) 1) := by
  have h1 : ContDiffOn ℝ n (fun q : (Z × S) × ℝ => (q.2 • q.1.1, q.1.2)) ((ball (0 : Z) r ×ˢ ball s₀ r) ×ˢ uIcc (0 : ℝ) 1) :=
    ((contDiff_snd.smul (contDiff_fst.comp contDiff_fst)).prodMk (contDiff_snd.comp contDiff_fst)).contDiffOn
  exact (contDiff_const.sub contDiff_snd).contDiffOn.smul ((contDiffOn_normalBlock (isOpen_ball.prod isOpen_ball) hE).comp h1 fun q hq =>
    ball_segment_mem hq.1 (by rw [← uIcc_of_le zero_le_one]; exact hq.2))

theorem contDiffOn_remainder (hE : ContDiffOn ℝ (n + 2) E (ball (0 : Z) r ×ˢ ball s₀ r)) :
    ContDiffOn ℝ n (remainder E) (ball (0 : Z) r ×ˢ ball s₀ r) :=
  (contDiffOn_integrand hE).parametric_intervalIntegral (isOpen_ball.prod isOpen_ball)

omit [FiniteDimensional ℝ Z] in
theorem inner_integral_apply [CompleteSpace Z] {B : ℝ → Z →L[ℝ] Z} (hB : ContinuousOn B (uIcc 0 1)) (v w : Z) :
    ⟪(∫ t in (0 : ℝ)..1, B t) v, w⟫_ℝ = ∫ t in (0 : ℝ)..1, ⟪B t v, w⟫_ℝ := by
  have h1 := ((innerSL ℝ w).comp (ContinuousLinearMap.apply ℝ Z v)).intervalIntegral_comp_comm (μ := MeasureTheory.volume) hB.intervalIntegrable
  rw [real_inner_comm]
  refine h1.symm.trans (intervalIntegral.integral_congr fun t _ => ?_)
  exact real_inner_comm _ _

theorem inner_remainder (hE : ContDiffOn ℝ (n + 2) E (ball (0 : Z) r ×ˢ ball s₀ r)) {x : Z × S} (hx : x ∈ ball (0 : Z) r ×ˢ ball s₀ r) (v w : Z) :
    ⟪remainder E x v, w⟫_ℝ = ∫ t in (0 : ℝ)..1, (1 - t) * ⟪normalBlock E (t • x.1, x.2) v, w⟫_ℝ := by
  have hc : ContinuousOn (fun t : ℝ => (1 - t) • normalBlock E (t • x.1, x.2)) (uIcc 0 1) :=
    (contDiffOn_integrand hE).continuousOn.comp (f := fun t : ℝ => (x, t)) (Continuous.prodMk_right x).continuousOn fun t ht => ⟨hx, ht⟩
  refine (inner_integral_apply hc v w).trans (intervalIntegral.integral_congr fun t _ => ?_)
  exact real_inner_smul_left _ _ _

theorem star_remainder (hE : ContDiffOn ℝ (n + 2) E (ball (0 : Z) r ×ˢ ball s₀ r)) {x : Z × S} (hx : x ∈ ball (0 : Z) r ×ˢ ball s₀ r) :
    star (remainder E x) = remainder E x := by
  rw [ContinuousLinearMap.star_eq_adjoint, eq_comm, ContinuousLinearMap.eq_adjoint_iff]
  intro v w
  rw [inner_remainder hE hx, real_inner_comm, inner_remainder hE hx]
  refine intervalIntegral.integral_congr fun t ht => ?_
  rw [uIcc_of_le zero_le_one] at ht
  simp only [normalBlock_symm (isOpen_ball.prod isOpen_ball) hE (ball_segment_mem hx ht) v w]

/-- `E(z, s) = E(0, s) + ⟪A(z, s) z, z⟫`, where the derivative vanishes at `(0, s)`. -/
theorem eq_add_remainder (hE : ContDiffOn ℝ (n + 2) E (ball (0 : Z) r ×ˢ ball s₀ r)) {x : Z × S} (hx : x ∈ ball (0 : Z) r ×ˢ ball s₀ r)
    (h0 : fderiv ℝ E (0, x.2) = 0) : E x = E (0, x.2) + ⟪remainder E x x.1, x.1⟫_ℝ := by
  have hp : ∀ t : ℝ, ((0 : Z), x.2) + t • (x.1, (0 : S)) = (t • x.1, x.2) := fun t => by ext <;> simp
  have h1 := map_add_eq_sum_add_integral_iteratedFDeriv (f := E) (x := ((0 : Z), x.2)) (y := (x.1, (0 : S))) (n := 1) fun t ht => by
    rw [hp]
    exact (hE.contDiffAt ((isOpen_ball.prod isOpen_ball).mem_nhds (ball_segment_mem hx ht))).of_le (by norm_num [one_add_one_eq_two])
  have h2 := hp 1
  rw [one_smul, one_smul] at h2
  rw [h2] at h1
  rw [inner_remainder hE hx]
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, iteratedFDeriv_one_apply, h0, hp, iteratedFDeriv_two_apply] at h1
  simp only [inner_normalBlock]
  have h3 : ∀ q : Z × S, iteratedFDeriv ℝ 2 E q (fun _ => (x.1, (0 : S))) = fderiv ℝ (fderiv ℝ E) q (x.1, 0) (x.1, 0) := fun q => by
    rw [iteratedFDeriv_two_apply]
  simpa [h3] using h1

theorem remainder_base (E : Z × S → ℝ) (s : S) : remainder E (0, s) = (1 / 2 : ℝ) • normalBlock E (0, s) := by
  simp only [remainder, smul_zero]
  rw [intervalIntegral.integral_smul_const]
  congr 1
  rw [intervalIntegral.integral_sub (by simp) (by simp)]
  norm_num

end Taylor

/-! ### The coordinates -/

section Coordinates

variable {Z S : Type*} [NormedAddCommGroup Z] [InnerProductSpace ℝ Z] [FiniteDimensional ℝ Z] [NormedAddCommGroup S] [NormedSpace ℝ S]
  [FiniteDimensional ℝ S]

/-- A map that is `Cⁿ` near a point, with an invertible derivative there, is a `Cⁿ` change of coordinates of an open set, inside any neighbourhood. -/
theorem exists_smooth_chart {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] [CompleteSpace X] [NormedAddCommGroup Y] [NormedSpace ℝ Y]
    {n : ℕ∞} (hn : 1 ≤ n) {f : X → Y} {a : X} {f' : X ≃L[ℝ] Y} {N : Set X} (hN : N ∈ 𝓝 a) (hf : ∀ x ∈ N, ContDiffAt ℝ n f x)
    (hf' : HasFDerivAt f (f' : X →L[ℝ] Y) a) : ∃ φ : OpenPartialHomeomorph X Y, (∀ x, φ x = f x) ∧ a ∈ φ.source ∧ φ.source ⊆ N ∧
      ContDiffOn ℝ n φ φ.source ∧ ContDiffOn ℝ n φ.symm φ.target := by
  have hn0 : (n : WithTop ℕ∞) ≠ 0 := by
    have : (1 : WithTop ℕ∞) ≤ n := by exact_mod_cast hn
    exact (lt_of_lt_of_le zero_lt_one this).ne'
  have ha := hf a (mem_of_mem_nhds hN)
  have hc : ContinuousAt (fderiv ℝ f) a := (ha.fderiv_right (m := 0) (by simpa using (show (1 : WithTop ℕ∞) ≤ n by exact_mod_cast hn))).continuousAt
  have hinv : ∀ᶠ x in 𝓝 a, fderiv ℝ f x ∈ range ((↑) : (X ≃L[ℝ] Y) → X →L[ℝ] Y) := hc.eventually (by rw [hf'.fderiv]; exact f'.nhds)
  obtain ⟨O, hO, hOo, haO⟩ := _root_.mem_nhds_iff.mp (inter_mem hN hinv)
  set ψ := ha.toOpenPartialHomeomorph f hf' hn0
  have hψ : ∀ x, (ψ.restrOpen O hOo) x = f x := fun x => rfl
  refine ⟨ψ.restrOpen O hOo, hψ, ⟨ha.mem_toOpenPartialHomeomorph_source hf' hn0, haO⟩, fun x hx => (hO hx.2).1,
    fun x hx => (hf x (hO hx.2).1).contDiffWithinAt, fun y hy => ?_⟩
  have hx := (ψ.restrOpen O hOo).map_target hy
  obtain ⟨e, he⟩ := (hO hx.2).2
  have hfx := hf _ (hO hx.2).1
  refine ((ψ.restrOpen O hOo).contDiffAt_symm (f₀' := e) hy ?_ hfx).contDiffWithinAt
  rw [he]
  exact (hfx.differentiableAt hn0).hasFDerivAt

variable {n : ℕ∞} {E : Z × S → ℝ} {U : Set (Z × S)} {s₀ : S}

/-- **The Morse–Bott lemma for a straightened critical set.** If the derivative of `E` vanishes on `z = 0` and the normal block of the second derivative is
nondegenerate at `(0, s₀)`, there are coordinates `(w, s)`, with the same `s`, in which `E` is its value plus half the second derivative at `(0, s₀)`. -/
theorem exists_normal_coordinates (hn : 1 ≤ n) (hU : IsOpen U) (hE : ContDiffOn ℝ (n + 2) E U) (h0 : ((0 : Z), s₀) ∈ U)
    (hc : ∀ s, ((0 : Z), s) ∈ U → fderiv ℝ E (0, s) = 0) (hker : ∀ z : Z, (∀ w : Z, fderiv ℝ (fderiv ℝ E) (0, s₀) (z, 0) (w, 0) = 0) → z = 0) :
    ∃ φ : OpenPartialHomeomorph (Z × S) (Z × S), (0, s₀) ∈ φ.source ∧ φ.source ⊆ U ∧ ContDiffOn ℝ n φ φ.source ∧ ContDiffOn ℝ n φ.symm φ.target ∧
      ∀ x ∈ φ.source, (φ x).2 = x.2 ∧ ((φ x).1 = 0 ↔ x.1 = 0) ∧ E x = E (0, s₀) + 1 / 2 * ⟪normalBlock E (0, s₀) (φ x).1, (φ x).1⟫_ℝ := by
  obtain ⟨r, hr, hrU⟩ := Metric.isOpen_iff.mp hU _ h0
  rw [← ball_prod_same] at hrU
  set B := ball (0 : Z) r ×ˢ ball s₀ r with hB
  have hEB := hE.mono hrU
  have hBo : IsOpen B := isOpen_ball.prod isOpen_ball
  have hpB : ((0 : Z), s₀) ∈ B := ⟨mem_ball_self hr, mem_ball_self hr⟩
  -- the value is constant on `z = 0`
  have hval : ∀ s ∈ ball s₀ r, E (0, s) = E (0, s₀) := fun s hs => by
    have hd : ∀ s ∈ ball s₀ r, HasFDerivAt (fun s => E ((0 : Z), s)) (0 : S →L[ℝ] ℝ) s := fun s hs => by
      have hsB : ((0 : Z), s) ∈ B := ⟨mem_ball_self hr, hs⟩
      have h1 := ((hEB.contDiffAt (hBo.mem_nhds hsB)).differentiableAt (by simp)).hasFDerivAt
      rw [hc s (hrU hsB)] at h1
      exact (h1.comp s ((hasFDerivAt_const (0 : Z) s).prodMk (hasFDerivAt_id s))).congr_fderiv (by ext; simp)
    exact (convex_ball s₀ r).is_const_of_fderivWithin_eq_zero (𝕜 := ℝ) (fun s hs => (hd s hs).differentiableAt.differentiableWithinAt)
      (fun s hs => by rw [fderivWithin_of_isOpen isOpen_ball hs, (hd s hs).fderiv]) hs (mem_ball_self hr)
  -- `J`, half the normal Hessian
  set J := remainder E (0, s₀) with hJ
  have hJ' : J = (1 / 2 : ℝ) • normalBlock E (0, s₀) := remainder_base E s₀
  have hinj : Function.Injective (J : Z →ₗ[ℝ] Z) := by
    rw [injective_iff_map_eq_zero]
    intro z hz
    refine hker z fun w => ?_
    have h1 : normalBlock E (0, s₀) z = 0 := by
      have h2 : ((1 / 2 : ℝ) • normalBlock E (0, s₀)) z = 0 := by rw [← hJ']; exact hz
      exact (smul_eq_zero.mp (show (1 / 2 : ℝ) • normalBlock E (0, s₀) z = 0 from h2)).resolve_left (by norm_num)
    rw [← inner_normalBlock, h1, inner_zero_left]
  let e : Z ≃L[ℝ] Z := (LinearEquiv.ofInjectiveEndo (J : Z →ₗ[ℝ] Z) hinj).toContinuousLinearEquiv
  have he : ∀ z, e z = J z := fun z => rfl
  obtain ⟨R, hR1, hR, hRA⟩ := exists_symmetric_root (J := J) (Ji := (e.symm : Z →L[ℝ] Z)) (by ext z; exact e.apply_symm_apply z)
    (by ext z; exact e.symm_apply_apply z) (star_remainder hEB hpB)
  have hA : ContDiffAt ℝ n (remainder E) (0, s₀) := (contDiffOn_remainder hEB).contDiffAt (hBo.mem_nhds hpB)
  have hAc : Tendsto (remainder E) (𝓝 (0, s₀)) (𝓝 J) := hA.continuousAt.tendsto
  have hRc : Tendsto (fun x => R (remainder E x)) (𝓝 (0, s₀)) (𝓝 1) := by
    have := hR.continuousAt.tendsto.comp hAc
    rwa [hR1] at this
  set f : Z × S → Z × S := fun x => (R (remainder E x) x.1, x.2) with hf
  have hfd : HasFDerivAt f ((ContinuousLinearEquiv.refl ℝ (Z × S) : (Z × S) ≃L[ℝ] (Z × S)) : (Z × S) →L[ℝ] (Z × S)) (0, s₀) := by
    have hn0 : (n : WithTop ℕ∞) ≠ 0 := by
      have : (1 : WithTop ℕ∞) ≤ n := by exact_mod_cast hn
      exact (lt_of_lt_of_le zero_lt_one this).ne'
    have h1 : DifferentiableAt ℝ (fun x => R (remainder E x)) (0, s₀) :=
      (hR.differentiableAt (by simp)).comp _ (hA.differentiableAt hn0)
    have h2 := (h1.hasFDerivAt.clm_apply (hasFDerivAt_fst (𝕜 := ℝ) (E := Z) (F := S) (p := (0, s₀)))).prodMk (hasFDerivAt_snd (𝕜 := ℝ) (E := Z) (F := S))
    refine h2.congr_fderiv ?_
    have h3 : R (remainder E (0, s₀)) = 1 := hR1
    ext v <;> simp [h3]
  have hN : {x | x ∈ B ∧ ContDiffAt ℝ n f x ∧ IsUnit (R (remainder E x)) ∧
      star (R (remainder E x)) * J * R (remainder E x) = remainder E x} ∈ 𝓝 ((0 : Z), s₀) := by
    have hR' : ∀ᶠ A in 𝓝 J, ContDiffAt ℝ ω R A := hR.eventually (by simp)
    filter_upwards [hBo.mem_nhds hpB, hAc.eventually hR', hAc.eventually hRA, hRc.eventually (Units.isOpen.mem_nhds isUnit_one)] with x hx h1 h2 h3
    refine ⟨hx, ?_, h3, h2 (star_remainder hEB hx)⟩
    have h4 : ContDiffAt ℝ n (fun x => R (remainder E x)) x :=
      (h1.of_le le_top).comp x ((contDiffOn_remainder hEB).contDiffAt (hBo.mem_nhds hx))
    exact (h4.clm_apply contDiffAt_fst).prodMk contDiffAt_snd
  obtain ⟨φ, hφ, h1, h2, h3, h4⟩ := exists_smooth_chart hn hN (fun x hx => hx.2.1) hfd
  refine ⟨φ, h1, fun x hx => hrU (h2 hx).1, h3, h4, fun x hx => ?_⟩
  obtain ⟨hxB, -, hu, hsq⟩ := h2 hx
  rw [hφ]
  refine ⟨rfl, ⟨fun h => ?_, fun h => by simp [hf, h]⟩, ?_⟩
  · obtain ⟨u, hu⟩ := hu
    have h5 : (↑u⁻¹ * R (remainder E x)) x.1 = 0 := by
      change (↑u⁻¹ : Z →L[ℝ] Z) (R (remainder E x) x.1) = 0
      rw [show R (remainder E x) x.1 = 0 from h, map_zero]
    rwa [← hu, Units.inv_mul] at h5
  · have hs0 : ((0 : Z), x.2) ∈ B := ⟨mem_ball_self hr, hxB.2⟩
    rw [eq_add_remainder hEB hxB (hc _ (hrU hs0)), hval _ hxB.2]
    congr 1
    nth_rewrite 1 [← hsq]
    change ⟪star (R (remainder E x)) (J (R (remainder E x) x.1)), x.1⟫_ℝ = _
    rw [ContinuousLinearMap.star_eq_adjoint, ContinuousLinearMap.adjoint_inner_left, hJ']
    exact real_inner_smul_left _ _ _

/-- A nondegenerate symmetric operator is, up to a linear change, a sum of squares with signs. -/
theorem exists_signs (H : Z →L[ℝ] Z) (hH : ∀ v w, ⟪H v, w⟫_ℝ = ⟪H w, v⟫_ℝ) (hinj : ∀ z, H z = 0 → z = 0) :
    ∃ (ε : Fin (Module.finrank ℝ Z) → ℝ) (T : Z ≃L[ℝ] (Fin (Module.finrank ℝ Z) → ℝ)), (∀ i, ε i = -1 ∨ ε i = 1) ∧
      ∀ z, 1 / 2 * ⟪H z, z⟫_ℝ = ∑ i, ε i * T z i ^ 2 := by
  let b : LinearMap.BilinForm ℝ Z := LinearMap.mk₂ ℝ (fun v w => 1 / 2 * ⟪H v, w⟫_ℝ) (fun v v' w => by simp [inner_add_left, mul_add])
    (fun c v w => by simp [real_inner_smul_left]; ring) (fun v w w' => by simp [inner_add_right, mul_add]) (fun c v w => by simp [real_inner_smul_right]; ring)
  have hb : ∀ v w, b v w = 1 / 2 * ⟪H v, w⟫_ℝ := fun v w => rfl
  have hsymm : ∀ v w, b v w = b w v := fun v w => by simp only [hb, hH v w]
  have hassoc : QuadraticMap.associated (R := ℝ) b.toQuadraticMap = b := QuadraticMap.associated_left_inverse ℝ hsymm
  obtain ⟨ε, hε, ⟨T⟩⟩ := QuadraticForm.equivalent_one_neg_one_weighted_sum_squared b.toQuadraticMap (by
    rw [hassoc]
    intro z hz
    refine hinj z (inner_self_eq_zero (𝕜 := ℝ).mp ?_)
    have := hz (H z); rw [hb] at this; linarith)
  refine ⟨ε, T.toLinearEquiv.toContinuousLinearEquiv, hε, fun z => ?_⟩
  have h1 := T.map_app z
  rw [QuadraticMap.weightedSumSquares_apply] at h1
  refine (hb z z).symm.trans (h1.symm.trans (Finset.sum_congr rfl fun i _ => ?_))
  change ε i * (T z i * T z i) = ε i * T z i ^ 2
  rw [sq]

end Coordinates

/-! ### A critical manifold -/

section Manifold

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] [FiniteDimensional ℝ V]
  {Z S : Type*} [NormedAddCommGroup Z] [InnerProductSpace ℝ Z] [FiniteDimensional ℝ Z] [NormedAddCommGroup S] [NormedSpace ℝ S] [FiniteDimensional ℝ S]

/-- `ψ` straightens `M` near `p`: it is a change of coordinates of class `m`, and `M` is `z = 0` in it. So `M` is an embedded submanifold near `p`, of
codimension `dim Z`. -/
structure IsSliceChart (m : WithTop ℕ∞) (M : Set V) (p : V) (ψ : OpenPartialHomeomorph V (Z × S)) : Prop where
  mem_source : p ∈ ψ.source
  contDiffOn : ContDiffOn ℝ m ψ ψ.source
  contDiffOn_symm : ContDiffOn ℝ m ψ.symm ψ.target
  mem_iff : ∀ x ∈ ψ.source, x ∈ M ↔ (ψ x).1 = 0

/-- The kernel condition in a slice chart. -/
theorem kernel_in_chart {E : V → ℝ} {M W : Set V} {p : V} {ψ : OpenPartialHomeomorph V (Z × S)} (hψ : IsSliceChart 2 M p ψ) (hW : IsOpen W) (hpW : p ∈ W)
    (hE : ContDiffOn ℝ 2 E W) (hp : p ∈ M) (hc : ∀ x ∈ M ∩ W, fderiv ℝ E x = 0) (hker : ∀ v, fderiv ℝ (fderiv ℝ E) p v = 0 → v ∈ curveTangent M p) (z : Z)
    (hz : ∀ w : Z, fderiv ℝ (fderiv ℝ (E ∘ ψ.symm)) (ψ p) (z, 0) (w, 0) = 0) : z = 0 := by
  set q := ψ p with hq
  have hqt : q ∈ ψ.target := ψ.map_source hψ.mem_source
  have hqp : ψ.symm q = p := ψ.left_inv hψ.mem_source
  have hp0 : q.1 = 0 := (hψ.mem_iff p hψ.mem_source).mp hp
  have hUo : IsOpen (ψ.target ∩ ψ.symm ⁻¹' W) := ψ.symm.isOpen_inter_preimage hW
  have hUq : ψ.target ∩ ψ.symm ⁻¹' W ∈ 𝓝 q := hUo.mem_nhds ⟨hqt, by rw [mem_preimage, hqp]; exact hpW⟩
  have hsy : ∀ y ∈ ψ.target, ContDiffAt ℝ 2 ψ.symm y := fun y hy => hψ.contDiffOn_symm.contDiffAt (ψ.open_target.mem_nhds hy)
  have hEy : ∀ x ∈ W, ContDiffAt ℝ 2 E x := fun x hx => hE.contDiffAt (hW.mem_nhds hx)
  have hG1 : ∀ y ∈ ψ.target ∩ ψ.symm ⁻¹' W, fderiv ℝ (E ∘ ψ.symm) y = fderiv ℝ E (ψ.symm y) ∘L fderiv ℝ ψ.symm y := fun y hy =>
    fderiv_comp y ((hEy _ hy.2).differentiableAt two_ne_zero) ((hsy y hy.1).differentiableAt two_ne_zero)
  set L := fderiv ℝ ψ.symm q with hL
  have hsL : HasFDerivAt ψ.symm L q := ((hsy q hqt).differentiableAt two_ne_zero).hasFDerivAt
  -- the second derivative at a critical point
  have hG2 : HasFDerivAt (fderiv ℝ (E ∘ ψ.symm)) (fderiv ℝ (fderiv ℝ (E ∘ ψ.symm)) q) q := by
    have h1 : ContDiffAt ℝ 2 (E ∘ ψ.symm) q := ContDiffAt.comp q (by rw [hqp]; exact hEy p hpW) (hsy q hqt)
    exact ((h1.fderiv_right (m := 1) (by norm_num)).differentiableAt one_ne_zero).hasFDerivAt
  have hsec : ∀ a b, fderiv ℝ (fderiv ℝ (E ∘ ψ.symm)) q a b = fderiv ℝ (fderiv ℝ E) p (L a) (L b) := fun a b => by
    have h1 : HasFDerivAt (fderiv ℝ E) (fderiv ℝ (fderiv ℝ E) p) (ψ.symm q) := by
      rw [hqp]; exact (((hEy p hpW).fderiv_right (m := 1) (by norm_num)).differentiableAt one_ne_zero).hasFDerivAt
    have h2 : HasFDerivAt (fderiv ℝ ψ.symm) (fderiv ℝ (fderiv ℝ ψ.symm) q) q :=
      (((hsy q hqt).fderiv_right (m := 1) (by norm_num)).differentiableAt one_ne_zero).hasFDerivAt
    have h3 := ((h1.comp q hsL).clm_comp h2).congr_of_eventuallyEq (Filter.eventually_of_mem hUq hG1)
    rw [hG2.unique h3]
    have h4 : fderiv ℝ E (ψ.symm q) = 0 := by rw [hqp]; exact hc p ⟨hp, hpW⟩
    simp [h4, hL]
  -- along `M` the derivative stays zero
  have htan : ∀ s : S, fderiv ℝ (fderiv ℝ (E ∘ ψ.symm)) q (0, s) = 0 := fun s => by
    have hl : HasDerivAt (fun t : ℝ => q + t • ((0 : Z), s)) ((0 : Z), s) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const ((0 : Z), s)).const_add q
    have hG2' : HasFDerivAt (fderiv ℝ (E ∘ ψ.symm)) (fderiv ℝ (fderiv ℝ (E ∘ ψ.symm)) q) (q + (0 : ℝ) • ((0 : Z), s)) := by simpa using hG2
    refine (hG2'.comp_hasDerivAt 0 hl).unique ((hasDerivAt_const (0 : ℝ) (0 : Z × S →L[ℝ] ℝ)).congr_of_eventuallyEq ?_)
    have h1 : ∀ᶠ t in 𝓝 (0 : ℝ), q + t • ((0 : Z), s) ∈ ψ.target ∩ ψ.symm ⁻¹' W := hl.continuousAt.eventually (by beta_reduce; rw [zero_smul, add_zero]; exact hUq)
    filter_upwards [h1] with t ht
    have h2 : ψ.symm (q + t • ((0 : Z), s)) ∈ M := by
      rw [hψ.mem_iff _ (ψ.map_target ht.1), ψ.right_inv ht.1]; simp [hp0]
    change fderiv ℝ (E ∘ ψ.symm) _ = 0
    rw [hG1 _ ht, hc _ ⟨h2, ht.2⟩, ContinuousLinearMap.zero_comp]
  have hsymm : IsSymmSndFDerivAt ℝ (E ∘ ψ.symm) q :=
    (ContDiffAt.comp q (by rw [hqp]; exact hEy p hpW) (hsy q hqt) : ContDiffAt ℝ 2 (E ∘ ψ.symm) q).isSymmSndFDerivAt (by simp)
  have hz' : ∀ b, fderiv ℝ (fderiv ℝ (E ∘ ψ.symm)) q (z, 0) b = 0 := fun b => by
    have h1 : b = (b.1, 0) + (0, b.2) := by ext <;> simp
    rw [h1, map_add, hz, zero_add, hsymm.eq, htan]
    rfl
  -- back in `V`
  have hdψ : HasFDerivAt ψ (fderiv ℝ ψ p) p := ((hψ.contDiffOn.contDiffAt (ψ.open_source.mem_nhds hψ.mem_source)).differentiableAt two_ne_zero).hasFDerivAt
  have hLψ : ∀ v, L (fderiv ℝ ψ p v) = v := fun v => by
    have h1 : HasFDerivAt (ψ.symm ∘ ψ) (L ∘L fderiv ℝ ψ p) p := HasFDerivAt.comp p hsL hdψ
    have h2 := h1.unique ((hasFDerivAt_id p).congr_of_eventuallyEq (ψ.eventually_left_inverse hψ.mem_source))
    exact congrArg (fun A : V →L[ℝ] V => A v) h2
  have hψL : ∀ a, fderiv ℝ ψ p (L a) = a := fun a => by
    have h1 : HasFDerivAt (ψ ∘ ψ.symm) (fderiv ℝ ψ p ∘L L) q := HasFDerivAt.comp q (by rw [hqp]; exact hdψ) hsL
    have h2 := h1.unique ((hasFDerivAt_id q).congr_of_eventuallyEq (ψ.eventually_right_inverse hqt))
    exact congrArg (fun A : Z × S →L[ℝ] Z × S => A a) h2
  have hv : fderiv ℝ (fderiv ℝ E) p (L (z, 0)) = 0 := by
    ext v
    rw [← hLψ v, ← hsec, hz']; rfl
  obtain ⟨γ, hγ0, hγ, hγM⟩ := hker _ hv
  have h1 : HasDerivAt (fun t => (ψ (γ t)).1) (fderiv ℝ ψ p (L (z, 0))).1 0 := by
    rw [← hγ0] at hdψ ⊢
    exact (hasFDerivAt_fst (𝕜 := ℝ) (E := Z) (F := S)).comp_hasDerivAt 0 (hdψ.comp_hasDerivAt 0 hγ)
  have h2 : ∀ᶠ t in 𝓝 (0 : ℝ), (ψ (γ t)).1 = 0 := by
    have h3 : ∀ᶠ t in 𝓝 (0 : ℝ), γ t ∈ ψ.source := hγ.continuousAt.eventually (by rw [hγ0]; exact ψ.open_source.mem_nhds hψ.mem_source)
    filter_upwards [hγM, h3] with t ht ht' using (hψ.mem_iff _ ht').mp ht
  have h3 := h1.unique ((hasDerivAt_const (0 : ℝ) (0 : Z)).congr_of_eventuallyEq h2)
  rwa [hψL] at h3

/-- **The Morse–Bott lemma.** `E` is `C^{n+2}` on a neighbourhood `W` of `p`, its derivative vanishes on `M ∩ W`, `M` is an embedded submanifold near `p`
of class `C^{n+2}` (the slice chart and its inverse), and the kernel of the Hessian at `p` consists of velocities of curves in `M`.
Then there are `Cⁿ` coordinates `Φ` near `p`, in which `M` is `y = 0`, and
`E = E(p) + ∑ ε_i y_i²` with signs `ε_i = ±1`. No other critical point is in their domain. -/
theorem morseBott_lemma {n : ℕ∞} (hn : 1 ≤ n) {E : V → ℝ} {M W : Set V} {p : V} {ψ : OpenPartialHomeomorph V (Z × S)} (hψ : IsSliceChart (n + 2) M p ψ)
    (hW : IsOpen W) (hpW : p ∈ W) (hE : ContDiffOn ℝ (n + 2) E W) (hp : p ∈ M) (hc : ∀ x ∈ M ∩ W, fderiv ℝ E x = 0)
    (hker : ∀ v, fderiv ℝ (fderiv ℝ E) p v = 0 → v ∈ curveTangent M p) :
    ∃ (ε : Fin (Module.finrank ℝ Z) → ℝ) (Φ : OpenPartialHomeomorph V ((Fin (Module.finrank ℝ Z) → ℝ) × S)), (∀ i, ε i = -1 ∨ ε i = 1) ∧
      p ∈ Φ.source ∧ Φ.source ⊆ W ∧ ContDiffOn ℝ n Φ Φ.source ∧ ContDiffOn ℝ n Φ.symm Φ.target ∧
      ∀ x ∈ Φ.source, (x ∈ M ↔ (Φ x).1 = 0) ∧ E x = E p + ∑ i, ε i * (Φ x).1 i ^ 2 ∧ (fderiv ℝ E x = 0 → x ∈ M) := by
  have h2n : (2 : WithTop ℕ∞) ≤ n + 2 := le_add_self
  have hnn : (n : WithTop ℕ∞) ≤ n + 2 := le_self_add
  have hn0 : (n : WithTop ℕ∞) ≠ 0 := by
    have : (1 : WithTop ℕ∞) ≤ n := by exact_mod_cast hn
    exact (lt_of_lt_of_le zero_lt_one this).ne'
  have hψ2 : IsSliceChart 2 M p ψ := ⟨hψ.mem_source, hψ.contDiffOn.of_le h2n, hψ.contDiffOn_symm.of_le h2n, hψ.mem_iff⟩
  set G := E ∘ ψ.symm with hG
  set U := ψ.target ∩ ψ.symm ⁻¹' W with hUdef
  have hUo : IsOpen U := ψ.symm.isOpen_inter_preimage hW
  have hGc : ContDiffOn ℝ (n + 2) G U := hE.comp (hψ.contDiffOn_symm.mono inter_subset_left) fun y hy => hy.2
  have hq : ψ p = ((0 : Z), (ψ p).2) := Prod.ext ((hψ.mem_iff p hψ.mem_source).mp hp) rfl
  have hqU : ((0 : Z), (ψ p).2) ∈ U := by
    rw [← hq]; exact ⟨ψ.map_source hψ.mem_source, by rw [mem_preimage, ψ.left_inv hψ.mem_source]; exact hpW⟩
  have hGcrit : ∀ s, ((0 : Z), s) ∈ U → fderiv ℝ G (0, s) = 0 := fun s hs => by
    have h1 : ψ.symm (0, s) ∈ M := by rw [hψ.mem_iff _ (ψ.map_target hs.1), ψ.right_inv hs.1]
    rw [hG, fderiv_comp _ ((hE.contDiffAt (hW.mem_nhds hs.2)).differentiableAt (by simp))
      ((hψ.contDiffOn_symm.contDiffAt (ψ.open_target.mem_nhds hs.1)).differentiableAt (by simp)), hc _ ⟨h1, hs.2⟩, ContinuousLinearMap.zero_comp]
  have hGker : ∀ z : Z, (∀ w : Z, fderiv ℝ (fderiv ℝ G) (0, (ψ p).2) (z, 0) (w, 0) = 0) → z = 0 := by
    rw [← hq]; exact kernel_in_chart hψ2 hW hpW (hE.of_le h2n) hp hc hker
  obtain ⟨φ, hφ1, hφ2, hφ3, hφ4, hφ5⟩ := exists_normal_coordinates hn hUo hGc hqU hGcrit hGker
  obtain ⟨ε, T, hε, hT⟩ := exists_signs (normalBlock G (0, (ψ p).2)) (normalBlock_symm hUo hGc hqU) fun z hz =>
    hGker z fun w => by rw [← inner_normalBlock, hz, inner_zero_left]
  let T' : (Z × S) ≃L[ℝ] ((Fin (Module.finrank ℝ Z) → ℝ) × S) := T.prodCongr (.refl ℝ S)
  let Φ := (ψ.trans φ).transHomeomorph T'.toHomeomorph
  have hΦ : ∀ x, Φ x = (T (φ (ψ x)).1, (φ (ψ x)).2) := fun x => rfl
  have hΦs : ∀ y, Φ.symm y = ψ.symm (φ.symm (T'.symm y)) := fun y => rfl
  have hsrc : ∀ x, x ∈ Φ.source ↔ x ∈ ψ.source ∧ ψ x ∈ φ.source := fun x => by
    change x ∈ (ψ.trans φ).source ↔ _
    rw [OpenPartialHomeomorph.trans_source]; rfl
  have htgt : ∀ y ∈ Φ.target, T'.symm y ∈ φ.target ∧ φ.symm (T'.symm y) ∈ ψ.target := fun y hy => by
    have h1 := (hsrc _).mp (Φ.map_target hy)
    have h2 : T'.symm y ∈ (ψ.trans φ).target := hy
    rw [OpenPartialHomeomorph.trans_target] at h2
    exact h2
  have hvals : ∀ x ∈ Φ.source, (x ∈ M ↔ (Φ x).1 = 0) ∧ E x = E p + ∑ i, ε i * (Φ x).1 i ^ 2 := fun x hx => by
    obtain ⟨hx1, hx2⟩ := (hsrc x).mp hx
    obtain ⟨-, h2, h3⟩ := hφ5 _ hx2
    rw [hΦ]
    refine ⟨?_, ?_⟩
    · rw [hψ.mem_iff x hx1, ← h2]; exact (map_eq_zero_iff T T.injective).symm
    · rw [hT, ← hq, hG, Function.comp_apply, Function.comp_apply, ψ.left_inv hx1, ψ.left_inv hψ.mem_source] at h3
      exact h3
  have hΦc : ContDiffOn ℝ n Φ.symm Φ.target := by
    have h1 : ContDiffOn ℝ n (fun y => φ.symm (T'.symm y)) Φ.target := hφ4.comp T'.symm.contDiff.contDiffOn fun y hy => (htgt y hy).1
    exact (hψ.contDiffOn_symm.of_le hnn).comp h1 fun y hy => (htgt y hy).2
  refine ⟨ε, Φ, hε, (hsrc p).mpr ⟨hψ.mem_source, by rw [hq]; exact hφ1⟩, fun x hx => ?_, ?_, hΦc, fun x hx =>
    ⟨(hvals x hx).1, (hvals x hx).2, fun h0 => ?_⟩⟩
  · obtain ⟨hx1, hx2⟩ := (hsrc x).mp hx
    have := (hφ2 hx2).2
    rwa [mem_preimage, ψ.left_inv hx1] at this
  · have h1 : ContDiffOn ℝ n (fun x => φ (ψ x)) Φ.source :=
      hφ3.comp ((hψ.contDiffOn.of_le hnn).mono fun x hx => ((hsrc x).mp hx).1) fun x hx => ((hsrc x).mp hx).2
    exact T'.contDiff.comp_contDiffOn h1
  · -- a critical point in the domain: move along `(ε y, 0)`
    set y := Φ x with hy
    have hyt : y ∈ Φ.target := Φ.map_source hx
    have hxy : Φ.symm y = x := Φ.left_inv hx
    set u : (Fin (Module.finrank ℝ Z) → ℝ) × S := (fun i => ε i * y.1 i, 0) with hu
    have hl : HasDerivAt (fun t : ℝ => y + t • u) u 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const u).const_add y
    have hd1 : HasDerivAt (fun t : ℝ => E (Φ.symm (y + t • u))) 0 0 := by
      have h1 : HasFDerivAt Φ.symm (fderiv ℝ Φ.symm y) (y + (0 : ℝ) • u) := by
        rw [zero_smul, add_zero]; exact ((hΦc.contDiffAt (Φ.open_target.mem_nhds hyt)).differentiableAt hn0).hasFDerivAt
      have hxW : x ∈ W := by
        obtain ⟨hx1, hx2⟩ := (hsrc x).mp hx
        have := (hφ2 hx2).2
        rwa [mem_preimage, ψ.left_inv hx1] at this
      have h2 : HasFDerivAt E (0 : V →L[ℝ] ℝ) (Φ.symm (y + (0 : ℝ) • u)) := by
        rw [zero_smul, add_zero, hxy, ← h0]; exact ((hE.contDiffAt (hW.mem_nhds hxW)).differentiableAt (by simp)).hasFDerivAt
      exact (h2.comp_hasDerivAt (0 : ℝ) (h1.comp_hasDerivAt (0 : ℝ) hl)).congr_deriv rfl
    have hd2 : HasDerivAt (fun t : ℝ => E p + ∑ i, ε i * (y.1 i + t * (ε i * y.1 i)) ^ 2) (∑ i, 2 * y.1 i ^ 2) 0 := by
      refine (HasDerivAt.fun_sum fun i _ => ?_).const_add (E p)
      have h1 : HasDerivAt (fun t : ℝ => y.1 i + t * (ε i * y.1 i)) (ε i * y.1 i) 0 := by
        simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (ε i * y.1 i)).const_add (y.1 i)
      refine ((h1.pow 2).const_mul (ε i)).congr_deriv ?_
      rcases hε i with h | h <;> simp [h] <;> ring
    have hev : (fun t : ℝ => E (Φ.symm (y + t • u))) =ᶠ[𝓝 0] fun t : ℝ => E p + ∑ i, ε i * (y.1 i + t * (ε i * y.1 i)) ^ 2 := by
      have h1 : ∀ᶠ t in 𝓝 (0 : ℝ), y + t • u ∈ Φ.target := hl.continuousAt.eventually (by simpa using Φ.open_target.mem_nhds hyt)
      filter_upwards [h1] with t ht
      rw [(hvals _ (Φ.map_target ht)).2, Φ.right_inv ht]
      simp [hu]
    have h3 := hd1.unique (hd2.congr_of_eventuallyEq hev)
    refine (hvals x hx).1.mpr (funext fun i => ?_)
    have h4 := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => by positivity).mp h3.symm i (Finset.mem_univ i)
    exact pow_eq_zero_iff two_ne_zero |>.mp (by linarith)

end Manifold

end Lenticulum
