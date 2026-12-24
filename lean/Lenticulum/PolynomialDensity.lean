import Lenticulum.UniversalApproximation
import Mathlib.Analysis.Calculus.BumpFunction.Convolution
import Mathlib.Analysis.Calculus.ContDiff.Convolution
import Mathlib.Geometry.Manifold.PartitionOfUnity
import Mathlib.Topology.ContinuousMap.StoneWeierstrass

/-!
# Polynomials are dense in `Cᵐ`

`vault/Relation Learners/Universal Approximation Modulo Latent Symmetries.md` §2. On a finite-dimensional space polynomials approximate a `Cᵐ` function and
its derivatives up to order `m`, uniformly on compact sets (`denseC_polyFun`). The function may be given on a neighbourhood of the compact set only
(`exists_polyFun_close`).

The proof is not the one with Bernstein polynomials. For `f` with compact support, `∫ q(x - y) f(y) dy` is a polynomial in `x` if `q` is one, and its
derivatives are the same integrals with those of `f`. So it is enough that `q` is close to a narrow bump, without derivatives, which is the theorem of
Stone and Weierstrass.
-/

open MeasureTheory Module Filter Topology Metric Function Set
open scoped ContDiff Pointwise

namespace Lenticulum

/-! ### Polynomial functions -/

section Poly

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The polynomial functions on `E`: polynomials in finitely many linear functionals. -/
def polyFun (E : Type*) [NormedAddCommGroup E] [NormedSpace ℝ E] : Set (E → ℝ) :=
  {u | ∃ (n : ℕ) (L : Fin n → E →L[ℝ] ℝ) (P : MvPolynomial (Fin n) ℝ), u = fun x => MvPolynomial.eval (fun i => L i x) P}

theorem contDiff_polyFun {u : E → ℝ} (hu : u ∈ polyFun E) {m : WithTop ℕ∞} : ContDiff ℝ m u := by
  obtain ⟨n, L, P, rfl⟩ := hu
  simp only [MvPolynomial.eval_eq']
  exact ContDiff.sum fun d _ => contDiff_const.mul (contDiff_prod fun i _ => (L i).contDiff.pow _)

variable [FiniteDimensional ℝ E]

/-- **The integral of a polynomial over affine substitutions is a polynomial.** -/
theorem integral_mem_polyFun {T : Type*} [TopologicalSpace T] [MeasurableSpace T] {ν : Measure T} {w : T → ℝ}
    (hw : ∀ c : T → ℝ, Continuous c → Integrable (fun t => w t * c t) ν) {M : T → E →L[ℝ] E} (hM : ∀ x, Continuous fun t => M t x) {v : T → E}
    (hv : Continuous v) {q : E → ℝ} (hq : q ∈ polyFun E) : (fun x => ∫ t, w t * q (M t x + v t) ∂ν) ∈ polyFun E := by
  obtain ⟨n, L, P, rfl⟩ := hq
  set b := finBasis ℝ E
  set c : Fin (finrank ℝ E) → E →L[ℝ] ℝ := fun j => LinearMap.toContinuousLinearMap (b.coord j) with hc
  set ψ : Fin n → MvPolynomial (Fin (finrank ℝ E)) C(T, ℝ) := fun i =>
    ∑ j, MvPolynomial.C ⟨fun t => L i (M t (b j)), (L i).continuous.comp (hM _)⟩ * MvPolynomial.X j +
      MvPolynomial.C ⟨fun t => L i (v t), (L i).continuous.comp hv⟩ with hψ
  set Q : MvPolynomial (Fin (finrank ℝ E)) C(T, ℝ) := MvPolynomial.aeval ψ P with hQ
  have h1 : ∀ x t, MvPolynomial.eval (fun i => L i (M t x + v t)) P =
      MvPolynomial.eval₂ (ContinuousMap.evalAlgHom ℝ ℝ t : C(T, ℝ) →+* ℝ) (fun j => c j x) Q := fun x t => by
    have h2 : ∀ i, L i (M t x + v t) = MvPolynomial.eval₂ (ContinuousMap.evalAlgHom ℝ ℝ t : C(T, ℝ) →+* ℝ) (fun j => c j x) (ψ i) := fun i => by
      have h3 : x = ∑ j, c j x • b j := (b.sum_repr x).symm
      conv_lhs => rw [h3]
      simp [hψ, MvPolynomial.eval₂_add, MvPolynomial.eval₂_sum, map_sum, mul_comm]
    simp only [h2]
    rw [hQ]
    clear hQ Q
    induction P using MvPolynomial.induction_on with
    | C a => simp [MvPolynomial.algebraMap_eq, MvPolynomial.aeval_C, IsScalarTower.algebraMap_apply ℝ C(T, ℝ) (MvPolynomial _ C(T, ℝ))]
    | add p q hp hq => simp only [map_add, MvPolynomial.eval₂_add, hp, hq]
    | mul_X p i hp => simp only [map_mul, MvPolynomial.eval₂_mul, hp, MvPolynomial.eval_X, MvPolynomial.aeval_X]
  refine ⟨finrank ℝ E, c, ∑ d ∈ Q.support, MvPolynomial.monomial d (∫ t, w t * Q.coeff d t ∂ν), funext fun x => ?_⟩
  simp only [h1, MvPolynomial.eval₂_eq', map_sum, MvPolynomial.eval_monomial, Finset.mul_sum]
  rw [integral_finsetSum]
  · refine Finset.sum_congr rfl fun d _ => ?_
    rw [Finsupp.prod_fintype _ _ (by simp), ← integral_mul_const]
    refine integral_congr_ae (.of_forall fun t => ?_)
    simp [mul_assoc]
  · intro d _
    have h2 := (hw _ (Q.coeff d).continuous).mul_const (∏ i, c i x ^ d i)
    refine h2.congr (.of_forall fun t => ?_)
    simp [mul_assoc]

/-- The theorem of Stone and Weierstrass, for polynomial functions. -/
theorem exists_polyFun_near {φ : E → ℝ} (hφ : Continuous φ) {S : Set E} (hS : IsCompact S) {ε : ℝ} (hε : 0 < ε) :
    ∃ q ∈ polyFun E, ∀ x ∈ S, |q x - φ x| ≤ ε := by
  set b := finBasis ℝ E
  set c : Fin (finrank ℝ E) → E →L[ℝ] ℝ := fun j => LinearMap.toContinuousLinearMap (b.coord j) with hc
  set Λ : MvPolynomial (Fin (finrank ℝ E)) ℝ →ₐ[ℝ] C(E, ℝ) := MvPolynomial.aeval fun j => (⟨c j, (c j).continuous⟩ : C(E, ℝ)) with hΛ
  have hsep : Λ.range.SeparatesPoints := fun x y hxy => by
    have h1 : ∃ j, c j x ≠ c j y := by
      by_contra h
      push Not at h
      exact hxy (b.repr.injective (Finsupp.ext h))
    obtain ⟨j, hj⟩ := h1
    exact ⟨c j, ⟨⟨c j, (c j).continuous⟩, ⟨MvPolynomial.X j, by simp [hΛ]⟩, rfl⟩, hj⟩
  obtain ⟨g, ⟨P, hP⟩, h⟩ := ContinuousMap.exists_mem_subalgebra_near_continuous_of_isCompact_of_separatesPoints hsep ⟨φ, hφ⟩ hS hε
  refine ⟨g, ⟨_, c, P, funext fun x => ?_⟩, fun x hx => ?_⟩
  · rw [← hP]
    change ContinuousMap.evalAlgHom ℝ ℝ x (Λ P) = _
    rw [hΛ]
    clear hP
    induction P using MvPolynomial.induction_on with
    | C a => simp [MvPolynomial.aeval_C]
    | add p q hp hq => simp only [map_add, hp, hq]
    | mul_X p i hp => rw [map_mul, map_mul, map_mul, hp, MvPolynomial.eval_X, MvPolynomial.aeval_X]; rfl
  · have := h x hx
    simpa [Real.norm_eq_abs, abs_sub_comm] using this.le

end Poly

/-! ### Smoothing with a kernel -/

section Kernel

variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] {μ : Measure E}
  [μ.IsAddHaarMeasure]

/-- `∫ g(x - y) f(y) dy`. -/
noncomputable def smoothing (μ : Measure E) {F : Type} [NormedAddCommGroup F] [NormedSpace ℝ F] (f : E → F) (g : E → ℝ) (x : E) : F :=
  ∫ y, g (x - y) • f y ∂μ

theorem hasFDerivAt_smoothing {F : Type} [NormedAddCommGroup F] [NormedSpace ℝ F] [CompleteSpace F] {f : E → F} (hf : ContDiff ℝ 1 f)
    (hc : HasCompactSupport f) {g : E → ℝ} (hg : Continuous g) (x : E) :
    HasFDerivAt (smoothing μ f g) (smoothing μ (fderiv ℝ f) g x) x := by
  refine (hc.hasFDerivAt_convolution_left (μ := μ) (ContinuousLinearMap.lsmul ℝ ℝ).flip hf hg.locallyIntegrable x).congr_fderiv ?_
  refine integral_congr_ae (.of_forall fun y => ?_)
  ext v
  simp [ContinuousLinearMap.precompL_apply]

/-- If smoothing with the kernels `g n` converges for all continuous functions supported in `S`, then so does every derivative. -/
theorem smoothing_derivatives {g : ℕ → E → ℝ} (hg : ∀ n, Continuous (g n)) {K S : Set E}
    (h : ∀ (F : Type) [NormedAddCommGroup F] [NormedSpace ℝ F] [CompleteSpace F] (f : E → F), Continuous f → HasCompactSupport f → tsupport f ⊆ S →
      ∀ ε > 0, ∀ᶠ n in atTop, ∀ x ∈ K, ‖smoothing μ f (g n) x - f x‖ ≤ ε) (k : ℕ) :
    ∀ (F : Type) [NormedAddCommGroup F] [NormedSpace ℝ F] [CompleteSpace F] (f : E → F), ContDiff ℝ k f → HasCompactSupport f → tsupport f ⊆ S →
      ∀ ε > 0, ∀ᶠ n in atTop, ∀ x ∈ K, ‖iteratedFDeriv ℝ k (smoothing μ f (g n) - f) x‖ ≤ ε := by
  induction k with
  | zero =>
    intro F _ _ _ f hf hc hS ε hε
    filter_upwards [h F f hf.continuous hc hS ε hε] with n hn x hx
    rw [norm_iteratedFDeriv_zero]
    exact hn x hx
  | succ k ih =>
    intro F _ _ _ f hf hc hS ε hε
    have h1 : ContDiff ℝ 1 f := hf.of_le (by exact_mod_cast Nat.succ_le_succ (Nat.zero_le k))
    filter_upwards [ih (E →L[ℝ] F) (fderiv ℝ f) (hf.fderiv_right (by norm_cast)) (hc.fderiv ℝ) ((tsupport_fderiv_subset ℝ).trans hS) ε hε] with n hn x hx
    have h2 : fderiv ℝ (smoothing μ f (g n) - f) = smoothing μ (fderiv ℝ f) (g n) - fderiv ℝ f := funext fun y =>
      ((hasFDerivAt_smoothing h1 hc (hg n) y).sub (h1.differentiable one_ne_zero y).hasFDerivAt).fderiv
    rw [← norm_iteratedFDeriv_fderiv, h2]
    exact hn x hx

/-- There are kernels in a class `𝒬`, uniformly dense on compact sets, for which smoothing converges, uniformly on `K`. -/
theorem exists_kernels {𝒬 : Set (E → ℝ)} (hqc : ∀ q ∈ 𝒬, Continuous q)
    (hd : ∀ φ : E → ℝ, Continuous φ → ∀ S : Set E, IsCompact S → ∀ ε > 0, ∃ q ∈ 𝒬, ∀ x ∈ S, |q x - φ x| ≤ ε)
    {K S : Set E} (hK : IsCompact K) (hS : IsCompact S) : ∃ g : ℕ → E → ℝ, (∀ n, g n ∈ 𝒬) ∧
    ∀ (F : Type) [NormedAddCommGroup F] [NormedSpace ℝ F] [CompleteSpace F] (f : E → F), Continuous f → HasCompactSupport f → tsupport f ⊆ S →
      ∀ ε > 0, ∀ᶠ n in atTop, ∀ x ∈ K, ‖smoothing μ f (g n) x - f x‖ ≤ ε := by
  have hr : ∀ n : ℕ, (0 : ℝ) < 1 / (n + 1) := fun n => Nat.one_div_pos_of_nat
  let φ : ℕ → ContDiffBump (0 : E) := fun n => ⟨1 / (n + 1) / 2, 1 / (n + 1), half_pos (hr n), half_lt_self (hr n)⟩
  have hφc : ∀ n, Continuous ((φ n).normed μ) := fun n => (φ n).continuous_normed
  choose g hgP hg using fun n => hd _ (hφc n) _ (hK.prod hS |>.image continuous_sub) _ (hr n)
  refine ⟨g, hgP, fun F _ _ _ f hf hc hfS ε hε => ?_⟩
  have hgc : ∀ n, Continuous (g n) := fun n => hqc _ (hgP n)
  have hint : ∀ a : E → ℝ, Continuous a → Integrable (fun y => a y • f y) μ := fun a ha =>
    (ha.smul hf).integrable_of_hasCompactSupport (hc.smul_left (f := a))
  have hI : 0 ≤ ∫ y, ‖f y‖ ∂μ := integral_nonneg fun _ => norm_nonneg _
  obtain ⟨d, hd, hu⟩ := Metric.uniformContinuous_iff.mp (hc.uniformContinuous_of_continuous hf) (ε / 2) (half_pos hε)
  have hlim := tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)
  have hlim2 : Tendsto (fun n : ℕ => 1 / ((n : ℝ) + 1) * ∫ y, ‖f y‖ ∂μ) atTop (𝓝 0) := by simpa using hlim.mul_const (∫ y, ‖f y‖ ∂μ)
  filter_upwards [hlim.eventually (gt_mem_nhds hd), hlim2.eventually (gt_mem_nhds (half_pos hε))] with n hn1 hn2 x hx
  have h1 : ‖smoothing μ f (g n) x - smoothing μ f ((φ n).normed μ) x‖ ≤ 1 / ((n : ℝ) + 1) * ∫ y, ‖f y‖ ∂μ := by
    have i1 : Integrable (fun y => g n (x - y) • f y) μ := hint (fun y => g n (x - y)) ((hgc n).comp (continuous_const.sub continuous_id))
    have i2 : Integrable (fun y => (φ n).normed μ (x - y) • f y) μ :=
      hint (fun y => (φ n).normed μ (x - y)) ((hφc n).comp (continuous_const.sub continuous_id))
    rw [smoothing, smoothing, ← integral_sub i1 i2, ← integral_const_mul]
    refine norm_integral_le_of_norm_le ((hf.norm.integrable_of_hasCompactSupport hc.norm).const_mul _) (.of_forall fun y => ?_)
    rw [← sub_smul, norm_smul]
    by_cases hy : y ∈ S
    · exact mul_le_mul_of_nonneg_right (hg n _ ⟨(x, y), ⟨hx, hy⟩, rfl⟩) (norm_nonneg _)
    · rw [image_eq_zero_of_notMem_tsupport fun h => hy (hfS h)]; simp
  have h2 : dist (smoothing μ f ((φ n).normed μ) x) (f x) ≤ ε / 2 := by
    have h3 : smoothing μ f ((φ n).normed μ) x = convolution ((φ n).normed μ) f (ContinuousLinearMap.lsmul ℝ ℝ) μ x := by
      rw [smoothing, convolution, ← integral_sub_left_eq_self _ μ x]
      simp
    rw [h3]
    refine dist_convolution_le (half_pos hε).le (R := 1 / ((n : ℝ) + 1)) (φ n).support_normed_eq.subset (fun x => (φ n).nonneg_normed x)
      (φ n).integral_normed hf.aestronglyMeasurable fun y hy => (hu ?_).le
    exact (mem_ball.mp hy).trans hn1
  rw [dist_eq_norm] at h2
  calc _ ≤ _ := norm_sub_le_norm_sub_add_norm_sub _ (smoothing μ f ((φ n).normed μ) x) _
    _ ≤ ε := by linarith

omit [MeasurableSpace E] [BorelSpace E] in
/-- **From uniform density to density in `Cᵐ`.** If a class of continuous functions is uniformly dense on compact sets, and closed under smoothing a
function of compact support with a kernel in the class, it approximates such functions with their derivatives up to order `m`. -/
theorem exists_close_of_smoothing {𝒬 : Set (E → ℝ)} (hqc : ∀ q ∈ 𝒬, Continuous q)
    (hd : ∀ φ : E → ℝ, Continuous φ → ∀ S : Set E, IsCompact S → ∀ ε > 0, ∃ q ∈ 𝒬, ∀ x ∈ S, |q x - φ x| ≤ ε)
    (hs : ∀ [MeasurableSpace E] [BorelSpace E] (μ : Measure E) [μ.IsAddHaarMeasure] (f : E → ℝ), Continuous f → HasCompactSupport f →
      ∀ q ∈ 𝒬, smoothing μ f q ∈ 𝒬) {m : ℕ} {f : E → ℝ} (hf : ContDiff ℝ m f) (hc : HasCompactSupport f) {K : Set E} (hK : IsCompact K)
    {ε : ℝ} (hε : 0 < ε) : ∃ u ∈ 𝒬, ∀ k ≤ m, ∀ x ∈ K, ‖iteratedFDeriv ℝ k (u - f) x‖ ≤ ε := by
  letI : MeasurableSpace E := borel E
  haveI : BorelSpace E := ⟨rfl⟩
  let μ : Measure E := Measure.addHaar
  obtain ⟨g, hgP, hg⟩ := exists_kernels (μ := μ) hqc hd hK hc
  have hgc : ∀ n, Continuous (g n) := fun n => hqc _ (hgP n)
  have h1 : ∀ᶠ n in atTop, ∀ k ∈ Finset.range (m + 1), ∀ x ∈ K, ‖iteratedFDeriv ℝ k (smoothing μ f (g n) - f) x‖ ≤ ε :=
    (Finset.eventually_all _).mpr fun k hk =>
      smoothing_derivatives hgc hg k ℝ f (hf.of_le (by exact_mod_cast Nat.lt_succ_iff.mp (Finset.mem_range.mp hk))) hc subset_rfl ε hε
  obtain ⟨n, hn⟩ := h1.exists
  exact ⟨smoothing μ f (g n), hs μ f hf.continuous hc _ (hgP n), fun k hk => hn k (Finset.mem_range.mpr (Nat.lt_succ_of_le hk))⟩

omit [MeasurableSpace E] [BorelSpace E] in
/-- Polynomials approximate a function with compact support. -/
theorem exists_polyFun_close_of_hasCompactSupport {m : ℕ} {f : E → ℝ} (hf : ContDiff ℝ m f) (hc : HasCompactSupport f) {K : Set E} (hK : IsCompact K)
    {ε : ℝ} (hε : 0 < ε) : ∃ u ∈ polyFun E, ∀ k ≤ m, ∀ x ∈ K, ‖iteratedFDeriv ℝ k (u - f) x‖ ≤ ε := by
  refine exists_close_of_smoothing (fun q hq => (contDiff_polyFun hq (m := 0)).continuous) (fun φ hφ S hS ε hε => exists_polyFun_near hφ hS hε)
    (fun μ _ f hf hc q hq => ?_) hf hc hK hε
  have h2 := integral_mem_polyFun (T := E) (ν := μ) (w := f) (M := fun _ => .id ℝ E) (v := fun y => -y)
    (fun c hc' => (hf.mul hc').integrable_of_hasCompactSupport hc.mul_right) (fun x => continuous_const) continuous_neg hq
  convert h2 using 2 with x
  simp [smoothing, sub_eq_add_neg, mul_comm]

omit [MeasurableSpace E] [BorelSpace E] in
/-- A `Cᵐ` function near a compact set agrees near it with one of compact support. -/
theorem exists_hasCompactSupport_eventuallyEq {m : ℕ} {U K : Set E} (hU : IsOpen U) (hK : IsCompact K) (hKU : K ⊆ U) {f : E → ℝ}
    (hf : ContDiffOn ℝ m f U) : ∃ f' : E → ℝ, ContDiff ℝ m f' ∧ HasCompactSupport f' ∧ ∀ᶠ x in 𝓝ˢ K, f' x = f x := by
  obtain ⟨t, ht, hKt, htU⟩ := exists_compact_between hK hU hKU
  obtain ⟨χ, h1, h0, -⟩ := exists_contMDiffMap_one_nhds_of_subset_interior (n := (m : ℕ∞)) (modelWithCornersSelf ℝ E) hK.isClosed hKt
  have hχ : ContDiff ℝ m χ := χ.contMDiff.contDiff
  refine ⟨fun x => χ x * f x, contDiff_iff_contDiffAt.mpr fun x => ?_, HasCompactSupport.intro ht fun x hx => by rw [h0 x hx, zero_mul],
    h1.mono fun x hx => by simp only [hx, one_mul]⟩
  by_cases hx : x ∈ U
  · exact hχ.contDiffAt.mul (hf.contDiffAt (hU.mem_nhds hx))
  · refine (contDiffAt_const (c := (0 : ℝ))).congr_of_eventuallyEq ?_
    filter_upwards [ht.isClosed.isOpen_compl.mem_nhds fun h => hx (htU h)] with y hy
    simp only [h0 y hy, zero_mul]

omit [MeasurableSpace E] [BorelSpace E] in
/-- **Polynomials approximate a `Cᵐ` function near a compact set**, with its derivatives up to order `m`. -/
theorem exists_polyFun_close {m : ℕ} {U K : Set E} (hU : IsOpen U) (hK : IsCompact K) (hKU : K ⊆ U) {f : E → ℝ} (hf : ContDiffOn ℝ m f U)
    {ε : ℝ} (hε : 0 < ε) : ∃ u ∈ polyFun E, ∀ k ≤ m, ∀ x ∈ K, ‖iteratedFDeriv ℝ k (u - f) x‖ ≤ ε := by
  obtain ⟨f', hf', hc, h⟩ := exists_hasCompactSupport_eventuallyEq hU hK hKU hf
  obtain ⟨u, hu, h1⟩ := exists_polyFun_close_of_hasCompactSupport hf' hc hK hε
  refine ⟨u, hu, fun k hk x hx => ?_⟩
  have h2 : u - f =ᶠ[𝓝 x] u - f' := (h.filter_mono (nhds_le_nhdsSet hx)).mono fun y hy => by simp [hy]
  rw [(h2.iteratedFDeriv ℝ k).eq_of_nhds]
  exact h1 k hk x hx

omit [MeasurableSpace E] [BorelSpace E] in
/-- **Polynomials are dense in `Cᵐ`.** -/
theorem denseC_polyFun (m : ℕ) : DenseC m (polyFun E) := fun f hf S hS β hβ => by
  obtain ⟨u, hu, h⟩ := exists_polyFun_close isOpen_univ hS (subset_univ S) hf.contDiffOn hβ
  exact ⟨u, hu, contDiff_polyFun hu, h⟩

end Kernel

end Lenticulum
