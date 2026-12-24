import Lenticulum.PinkusOneDim
import Lenticulum.PolynomialDensity

/-!
# The density theorem for one hidden layer

Pinkus 1999, *Approximation theory of the MLP model in neural networks*, Theorem 4.1, for the activations of `UniversalApproximation.lean`: if `σ` is `Cᵐ`
and not a polynomial, the networks `∑ c σ(w x + b)` approximate every `Cᵐ` function and its derivatives up to order `m`, uniformly on compact sets
(`pinkusDensity`). `exists_energy_network_unconditional` and `exists_field_network_unconditional` are Theorem 4 of the vault without that hypothesis;
the three corollaries in `RegularTargets.lean` take `pinkusDensity 2 _` for theirs.

* `expSums`: the span of the functions `e^{L x}` is an algebra, so it is uniformly dense, and it is closed under smoothing. So it is dense in `Cᵐ`
  (`exists_close_of_smoothing`).
* In one dimension `e^t` is a limit of polynomials, and these are limits of networks (`PinkusOneDim.lean`). Composing with `L` gives `e^{L x}`.
-/

open MeasureTheory Filter Topology Set Function Lenticulum.Pinkus
open scoped ContDiff

namespace Lenticulum

/-! ### Exponential sums -/

section Exp

variable (E : Type) [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The span of the functions `e^{L x}`. -/
noncomputable def expSums : Submodule ℝ (E → ℝ) := Submodule.span ℝ (range fun (L : E →L[ℝ] ℝ) (x : E) => Real.exp (L x))

variable {E}

theorem continuous_expSums {u : E → ℝ} (hu : u ∈ expSums E) : Continuous u := by
  induction hu using Submodule.span_induction with
  | mem u hu => obtain ⟨L, rfl⟩ := hu; exact Real.continuous_exp.comp L.continuous
  | zero => exact continuous_const
  | add u v _ _ hu hv => exact hu.add hv
  | smul c u _ hu => exact hu.const_smul c

variable [FiniteDimensional ℝ E]

theorem expSums_dense (φ : E → ℝ) (hφ : Continuous φ) (S : Set E) (hS : IsCompact S) (ε : ℝ) (hε : ε > 0) :
    ∃ q ∈ (expSums E : Set (E → ℝ)), ∀ x ∈ S, |q x - φ x| ≤ ε := by
  let e : (E →L[ℝ] ℝ) → C(E, ℝ) := fun L => ⟨fun x => Real.exp (L x), Real.continuous_exp.comp L.continuous⟩
  let A : Subalgebra ℝ C(E, ℝ) := (Submodule.span ℝ (range e)).toSubalgebra (Submodule.subset_span ⟨0, by ext x; simp [e]⟩) fun a b ha hb => by
    induction ha, hb using Submodule.span_induction₂ with
    | mem_mem a b ha hb =>
      obtain ⟨L, rfl⟩ := ha
      obtain ⟨M, rfl⟩ := hb
      exact Submodule.subset_span ⟨L + M, by ext x; simp [e, Real.exp_add]⟩
    | zero_left b _ => rw [zero_mul]; exact Submodule.zero_mem _
    | zero_right a _ => rw [mul_zero]; exact Submodule.zero_mem _
    | add_left a a' b _ _ _ h h' => rw [add_mul]; exact Submodule.add_mem _ h h'
    | add_right a b b' _ _ _ h h' => rw [mul_add]; exact Submodule.add_mem _ h h'
    | smul_left c a b _ _ h => rw [smul_mul_assoc]; exact Submodule.smul_mem _ c h
    | smul_right c a b _ _ h => rw [mul_smul_comm]; exact Submodule.smul_mem _ c h
  have hsep : A.SeparatesPoints := fun x y hxy => by
    obtain ⟨L, hL⟩ := SeparatingDual.exists_separating_of_ne (R := ℝ) hxy
    exact ⟨e L, ⟨e L, Submodule.subset_span ⟨L, rfl⟩, rfl⟩, fun h => hL (Real.exp_injective h)⟩
  obtain ⟨g, hg, h⟩ := ContinuousMap.exists_mem_subalgebra_near_continuous_of_isCompact_of_separatesPoints hsep ⟨φ, hφ⟩ hS hε
  refine ⟨g, ?_, fun x hx => (h x hx).le⟩
  have hg' : g ∈ Submodule.span ℝ (range e) := hg
  clear h hg
  induction hg' using Submodule.span_induction with
  | mem u hu => obtain ⟨L, rfl⟩ := hu; exact Submodule.subset_span ⟨L, rfl⟩
  | zero => exact Submodule.zero_mem _
  | add u v _ _ hu hv => exact Submodule.add_mem _ hu hv
  | smul c u _ hu => exact Submodule.smul_mem _ c hu

theorem smoothing_mem_expSums [MeasurableSpace E] [BorelSpace E] (μ : Measure E) [μ.IsAddHaarMeasure] (f : E → ℝ) (hf : Continuous f)
    (hc : HasCompactSupport f) (q : E → ℝ) (hq : q ∈ expSums E) : smoothing μ f q ∈ expSums E := by
  have hint : ∀ q ∈ expSums E, ∀ x, Integrable (fun y => q (x - y) • f y) μ := fun q hq x =>
    (((continuous_expSums hq).comp (continuous_const.sub continuous_id)).smul hf).integrable_of_hasCompactSupport hc.smul_left
  induction hq using Submodule.span_induction with
  | mem u hu =>
    obtain ⟨L, rfl⟩ := hu
    have h1 : smoothing μ f (fun x => Real.exp (L x)) = (∫ y, Real.exp (-L y) * f y ∂μ) • fun x => Real.exp (L x) := by
      funext x
      simp only [smoothing, Pi.smul_apply, smul_eq_mul]
      rw [← integral_mul_const]
      refine integral_congr_ae (.of_forall fun y => ?_)
      change Real.exp (L (x - y)) * f y = Real.exp (-L y) * f y * Real.exp (L x)
      rw [map_sub, sub_eq_add_neg, Real.exp_add]
      ring
    rw [h1]
    exact Submodule.smul_mem _ _ (Submodule.subset_span ⟨L, rfl⟩)
  | zero =>
    have h1 : smoothing μ f 0 = 0 := by funext x; simp [smoothing]
    rw [h1]; exact Submodule.zero_mem _
  | add u v hu hv h h' =>
    have h1 : smoothing μ f (u + v) = smoothing μ f u + smoothing μ f v := by
      funext x
      simp only [smoothing, Pi.add_apply, add_smul]
      exact integral_add (hint u hu x) (hint v hv x)
    rw [h1]; exact Submodule.add_mem _ h h'
  | smul c u hu h =>
    have h1 : smoothing μ f (c • u) = c • smoothing μ f u := by
      funext x
      simp only [smoothing, Pi.smul_apply, smul_eq_mul, mul_assoc]
      rw [integral_const_mul]
    rw [h1]; exact Submodule.smul_mem _ _ h

end Exp

/-! ### Networks -/

section Nets

/-- In one dimension every `Cᵐ` function is good. -/
theorem good_of_contDiff {σ : ℝ → ℝ} {m : ℕ} (hσ : ContDiff ℝ m σ) (hσp : ¬ ∃ p : Polynomial ℝ, ∀ x, σ x = p.eval x) {K : Set ℝ} [hK : CompactSpace K]
    {f : ℝ → ℝ} (hf : ContDiff ℝ m f) : Good σ m K f := by
  have hpoly : ∀ u ∈ polyFun ℝ, Good σ m K u := by
    rintro _ ⟨n, L, P, rfl⟩
    have h1 : (fun x => MvPolynomial.eval (fun i => L i x) P) = ∑ d ∈ P.support, (P.coeff d * ∏ i, L i 1 ^ d i) • fun x : ℝ => x ^ ∑ i, d i := by
      funext x
      have h2 : ∀ i, L i x = x * L i 1 := fun i => by
        have := (L i).map_smul x 1
        simpa using this
      simp only [MvPolynomial.eval_eq', Finset.sum_apply, Pi.smul_apply, smul_eq_mul, h2, mul_pow, Finset.prod_mul_distrib, Finset.prod_pow_eq_pow_sum]
      exact Finset.sum_congr rfl fun d _ => by ring
    rw [h1]
    have hpow : ∀ k : ℕ, ContDiff ℝ m fun x : ℝ => x ^ k := fun k => contDiff_id.pow k
    have hcs : ∀ (c : ℝ) (k : ℕ), ContDiff ℝ m (c • fun x : ℝ => x ^ k) := fun c k => contDiff_const.smul (hpow k)
    refine (Finset.sum_induction _ (fun u => Good σ m K u ∧ ContDiff ℝ m u) (fun u v hu hv => ⟨hu.1.add hv.1 hu.2 hv.2, hu.2.add hv.2⟩) ⟨?_, contDiff_const⟩
      fun d _ => ⟨(good_pow hσ hσp K _).smul _, hcs _ _⟩).1
    simpa using (good_pow hσ hσp K 0).smul 0
  -- the jet of `f` is a limit of jets of polynomials
  have hc : ∀ u : ℝ → ℝ, ContDiff ℝ m u → Continuous fun p : ℝ × ℝ => fun i : Fin (m + 1) => iteratedDeriv i u p.2 := fun u hu =>
    continuous_pi fun i => (hu.continuous_iteratedDeriv i (by exact_mod_cast Nat.lt_succ_iff.mp i.2)).comp continuous_snd
  refine (good_iff (jetCurve (K := K) (fun _ t i => iteratedDeriv i f t) (hc f hf) 0) fun t i => rfl).mpr ?_
  refine isClosed_jetSpan.closure_subset (Metric.mem_closure_iff.mpr fun ε hε => ?_)
  obtain ⟨u, hu, h⟩ := exists_polyFun_close isOpen_univ (isCompact_iff_compactSpace.mpr hK) (subset_univ K) hf.contDiffOn (half_pos hε)
  have hum : ContDiff ℝ m u := contDiff_polyFun hu
  refine ⟨jetCurve (K := K) (fun _ t i => iteratedDeriv i u t) (hc u hum) 0, (good_iff _ fun t i => rfl).mp (hpoly u hu), ?_⟩
  refine lt_of_le_of_lt ((ContinuousMap.dist_le (half_pos hε).le).mpr fun t => (dist_pi_le_iff (half_pos hε).le).mpr fun i => ?_) (half_lt_self hε)
  have hi : (i : ℕ) ≤ m := Nat.lt_succ_iff.mp i.2
  have h1 := h i hi t t.2
  rw [norm_iteratedFDeriv_eq_norm_iteratedDeriv, iteratedDeriv_sub (hum.of_le (by exact_mod_cast hi)).contDiffAt
    (hf.of_le (by exact_mod_cast hi)).contDiffAt] at h1
  rw [dist_comm, dist_eq_norm]
  exact h1

/-- The networks with one input. -/
noncomputable def nets₁ (σ : ℝ → ℝ) : Submodule ℝ (ℝ → ℝ) := Submodule.span ℝ (range fun (p : ℝ × ℝ) (t : ℝ) => σ (p.1 * t + p.2))

theorem contDiff_nets₁ {σ : ℝ → ℝ} {m : ℕ} (hσ : ContDiff ℝ m σ) {N : ℝ → ℝ} (hN : N ∈ nets₁ σ) : ContDiff ℝ m N := by
  induction hN using Submodule.span_induction with
  | mem u hu => obtain ⟨p, rfl⟩ := hu; exact hσ.comp ((contDiff_const.mul contDiff_id).add contDiff_const)
  | zero => exact contDiff_const
  | add u v _ _ hu hv => exact hu.add hv
  | smul c u _ hu => exact hu.const_smul c

/-- The theorem in one dimension. -/
theorem exists_nets₁_close {σ : ℝ → ℝ} {m : ℕ} (hσ : ContDiff ℝ m σ) (hσp : ¬ ∃ p : Polynomial ℝ, ∀ x, σ x = p.eval x) {K : Set ℝ} (hK : IsCompact K)
    {f : ℝ → ℝ} (hf : ContDiff ℝ m f) {ε : ℝ} (hε : 0 < ε) : ∃ N ∈ nets₁ σ, ∀ i ≤ m, ∀ t ∈ K, ‖iteratedFDeriv ℝ i (N - f) t‖ ≤ ε := by
  have : CompactSpace K := isCompact_iff_compactSpace.mp hK
  obtain ⟨g, hg, h⟩ := good_of_contDiff hσ hσp (K := K) hf
  obtain ⟨g', hg', h1⟩ := Metric.mem_closure_iff.mp hg ε hε
  have h2 : ∃ N ∈ nets₁ σ, ∀ (t : K) (i : Fin (m + 1)), g' t i = iteratedDeriv i N t := by
    clear h1
    induction hg' using Submodule.span_induction with
    | mem u hu => obtain ⟨l, b, h⟩ := hu; exact ⟨_, Submodule.subset_span ⟨(l, b), rfl⟩, h⟩
    | zero => exact ⟨0, Submodule.zero_mem _, fun t i => by
        rw [show (0 : ℝ → ℝ) = (0 : ℝ) • fun _ => 0 by ext; simp, iteratedDeriv_const_smul_field]; simp⟩
    | add u v _ _ hu hv =>
      obtain ⟨M, hM, h⟩ := hu
      obtain ⟨N, hN, h'⟩ := hv
      refine ⟨M + N, Submodule.add_mem _ hM hN, fun t i => ?_⟩
      have hi : ((i : ℕ) : WithTop ℕ∞) ≤ m := by exact_mod_cast Nat.lt_succ_iff.mp i.2
      rw [iteratedDeriv_add ((contDiff_nets₁ hσ hM).of_le hi).contDiffAt ((contDiff_nets₁ hσ hN).of_le hi).contDiffAt, ← h, ← h']
      rfl
    | smul c u _ hu =>
      obtain ⟨M, hM, h⟩ := hu
      exact ⟨c • M, Submodule.smul_mem _ c hM, fun t i => by rw [iteratedDeriv_const_smul_field, ← h]; rfl⟩
  obtain ⟨N, hN, h2⟩ := h2
  refine ⟨N, hN, fun i hi t ht => ?_⟩
  have hi' : ((i : ℕ) : WithTop ℕ∞) ≤ m := by exact_mod_cast hi
  rw [norm_iteratedFDeriv_eq_norm_iteratedDeriv, iteratedDeriv_sub ((contDiff_nets₁ hσ hN).of_le hi').contDiffAt (hf.of_le hi').contDiffAt]
  have h3 := h2 ⟨t, ht⟩ ⟨i, Nat.lt_succ_of_le hi⟩
  have h4 := h ⟨t, ht⟩ ⟨i, Nat.lt_succ_of_le hi⟩
  simp only at h3 h4
  rw [← h3, ← h4, ← dist_eq_norm, dist_comm]
  exact ((dist_le_pi_dist _ _ _).trans (ContinuousMap.dist_apply_le_dist (f := g) (g := g') ⟨t, ht⟩)).trans h1.le

variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The networks are a linear space. -/
theorem span_subset_shallowNets (σ : ℝ → ℝ) {N : E → ℝ} (hN : N ∈ Submodule.span ℝ (range fun (p : (E →L[ℝ] ℝ) × ℝ) (x : E) => σ (p.1 x + p.2))) :
    N ∈ shallowNets E σ := by
  obtain ⟨h, c, g, hg⟩ := (Submodule.mem_span_set' (R := ℝ)).mp hN
  choose p hp using fun j => (g j).2
  refine ⟨h, c, fun j => (p j).2, fun j => (p j).1, ?_⟩
  rw [← hg]
  funext x
  simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, ← hp]

variable [FiniteDimensional ℝ E]

/-- **Pinkus 1999, Theorem 4.1**, for an activation that is `Cᵐ`: one hidden layer is dense in `Cᵐ` on compact sets, unless the activation is a
polynomial. -/
theorem pinkusDensity (m : ℕ) (E : Type) [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E] : PinkusDensity m E := by
  intro σ hσ hσp f hf S hS β hβ
  set 𝒩 := Submodule.span ℝ (range fun (p : (E →L[ℝ] ℝ) × ℝ) (x : E) => σ (p.1 x + p.2))
  have hNm : ∀ N ∈ 𝒩, ContDiff ℝ m N := fun N hN => by
    induction hN using Submodule.span_induction with
    | mem u hu => obtain ⟨p, rfl⟩ := hu; exact hσ.comp (p.1.contDiff.add contDiff_const)
    | zero => exact contDiff_const
    | add u v _ _ hu hv => exact hu.add hv
    | smul c u _ hu => exact hu.const_smul c
  have hle : ∀ {i : ℕ}, i ≤ m → (i : WithTop ℕ∞) ≤ m := fun hi => by exact_mod_cast hi
  -- every exponential sum is a limit of networks
  have key : ∀ u ∈ expSums E, ContDiff ℝ m u ∧ ∀ ε > 0, ∃ N ∈ 𝒩, ∀ i ≤ m, ∀ x ∈ S, ‖iteratedFDeriv ℝ i (N - u) x‖ ≤ ε := fun u hu => by
    induction hu using Submodule.span_induction with
    | mem u hu =>
      obtain ⟨L, rfl⟩ := hu
      refine ⟨Real.contDiff_exp.comp L.contDiff, fun ε hε => ?_⟩
      set D := (1 + ‖L‖) ^ m
      have hD : 0 < D := by positivity
      obtain ⟨N, hN, h⟩ := exists_nets₁_close hσ hσp (hS.image L.continuous) (Real.contDiff_exp (n := m)) (div_pos hε hD)
      refine ⟨N ∘ L, ?_, fun i hi x hx => ?_⟩
      · clear h
        induction hN using Submodule.span_induction with
        | mem v hv => obtain ⟨p, rfl⟩ := hv; exact Submodule.subset_span ⟨(p.1 • L, p.2), rfl⟩
        | zero => exact Submodule.zero_mem _
        | add v w _ _ hv hw => exact Submodule.add_mem _ hv hw
        | smul c v _ hv => exact Submodule.smul_mem _ c hv
      · have h1 : (N ∘ L - fun x => Real.exp (L x)) = (N - Real.exp) ∘ L := rfl
        have h2 : ContDiff ℝ i (N - Real.exp) := ((contDiff_nets₁ hσ hN).sub Real.contDiff_exp).of_le (hle hi)
        rw [h1, L.iteratedFDeriv_comp_right h2 x le_rfl]
        refine (ContinuousMultilinearMap.norm_compContinuousLinearMap_le _ _).trans ?_
        rw [Finset.prod_const, Finset.card_univ, Fintype.card_fin]
        have h3 : ‖L‖ ^ i ≤ D := (pow_le_pow_left₀ (norm_nonneg _) (by linarith) i).trans (pow_le_pow_right₀ (by linarith [norm_nonneg L]) hi)
        calc _ ≤ ε / D * D := mul_le_mul (h i hi _ ⟨x, hx, rfl⟩) h3 (by positivity) (by positivity)
          _ = ε := div_mul_cancel₀ _ hD.ne'
    | zero => exact ⟨contDiff_const, fun ε hε => ⟨0, Submodule.zero_mem _, fun i _ x _ => by
        have h1 : iteratedFDeriv ℝ i ((0 : E → ℝ) - 0) x = 0 := by
          have h2 : ContDiffAt ℝ i (0 : E → ℝ) x := contDiffAt_const
          rw [sub_zero, ← zero_smul ℝ (0 : E → ℝ), iteratedFDeriv_const_smul_apply h2, zero_smul]
        rw [h1, norm_zero]; exact hε.le⟩⟩
    | add u v _ _ hu hv =>
      refine ⟨hu.1.add hv.1, fun ε hε => ?_⟩
      obtain ⟨M, hM, h⟩ := hu.2 _ (half_pos hε)
      obtain ⟨N, hN, h'⟩ := hv.2 _ (half_pos hε)
      refine ⟨M + N, Submodule.add_mem _ hM hN, fun i hi x hx => ?_⟩
      have h1 : M + N - (u + v) = (M - u) + (N - v) := by abel
      have c1 : ContDiff ℝ i (M - u) := ((hNm M hM).sub hu.1).of_le (hle hi)
      have c2 : ContDiff ℝ i (N - v) := ((hNm N hN).sub hv.1).of_le (hle hi)
      rw [h1, iteratedFDeriv_add_apply c1.contDiffAt c2.contDiffAt]
      exact (norm_add_le _ _).trans (by linarith [h i hi x hx, h' i hi x hx])
    | smul c u _ hu =>
      refine ⟨hu.1.const_smul c, fun ε hε => ?_⟩
      have hc : 0 < 1 + |c| := by positivity
      obtain ⟨M, hM, h⟩ := hu.2 _ (div_pos hε hc)
      refine ⟨c • M, Submodule.smul_mem _ c hM, fun i hi x hx => ?_⟩
      have c1 : ContDiff ℝ i (M - u) := ((hNm M hM).sub hu.1).of_le (hle hi)
      rw [← smul_sub, iteratedFDeriv_const_smul_apply c1.contDiffAt, norm_smul, Real.norm_eq_abs]
      calc _ ≤ (1 + |c|) * (ε / (1 + |c|)) := mul_le_mul (by linarith) (h i hi x hx) (norm_nonneg _) hc.le
        _ = ε := mul_div_cancel₀ _ hc.ne'
  obtain ⟨f', hf', hc, hff'⟩ := exists_hasCompactSupport_eventuallyEq isOpen_univ hS (subset_univ S) hf.contDiffOn
  obtain ⟨u, hu, h1⟩ := exists_close_of_smoothing (𝒬 := expSums E) (fun q hq => continuous_expSums hq) expSums_dense
    (fun μ _ f hf hc q hq => smoothing_mem_expSums μ f hf hc q hq) hf' hc hS (half_pos hβ)
  obtain ⟨hum, h2⟩ := key u hu
  obtain ⟨N, hN, h3⟩ := h2 _ (half_pos hβ)
  refine ⟨N, span_subset_shallowNets σ hN, hNm N hN, fun i hi x hx => ?_⟩
  have h4 : N - f =ᶠ[𝓝 x] (N - u) + (u - f') := (hff'.filter_mono (nhds_le_nhdsSet hx)).mono fun y hy => by simp [hy]
  have c1 : ContDiff ℝ i (N - u) := ((hNm N hN).sub hum).of_le (hle hi)
  have c2 : ContDiff ℝ i (u - f') := (hum.sub hf').of_le (hle hi)
  rw [(h4.iteratedFDeriv ℝ i).eq_of_nhds, iteratedFDeriv_add_apply c1.contDiffAt c2.contDiffAt]
  exact (norm_add_le _ _).trans (by linarith [h3 i hi x hx, h1 i hi x hx])

end Nets

/-! ### Theorem 4 without the hypothesis -/

section Unconditional

open Query

variable {K : Type*} [Fintype K] {T : Type} [NormedAddCommGroup T] [NormedSpace ℝ T] [FiniteDimensional ℝ T] (α σ : K → ℝ) (τ : K → T) (k₀ : K)
  (hα : α k₀ ≠ 0) (hlevel : ∀ k, τ k = τ k₀ → α k = α k₀ ∧ σ k = σ k₀) {J : Type*} [Finite J] {η : ℝ} (hη : 0 < η)

include hα hlevel hη

/-- **Theorem 4 for energy networks with one hidden layer**, without a density hypothesis. -/
theorem exists_energy_network_unconditional {V : Type} [NormedAddCommGroup V] [InnerProductSpace ℝ V] [FiniteDimensional ℝ V] {c : K → ℝ}
    (hc : ∀ k, 0 < c k) (e : K → V) (q : J → Query V) {s : ℝ → ℝ} (hs : ContDiff ℝ 2 s) (hs' : ¬ ∃ p : Polynomial ℝ, ∀ x, s x = p.eval x) (l : V)
    {Ψ : V → ℝ} (hΨ : ContDiff ℝ 2 Ψ) (hr : ∀ j, (q j).Regular (gradient Ψ)) :
    ∃ N ∈ shallowNets (V × T) s, ∀ j, (q j).AnswersMatch (gradient Ψ) (gradient (nodeEnergy c α σ e τ l N)) η :=
  exists_energy_network_of_pinkus c α σ hc e τ k₀ hα hlevel q hη (pinkusDensity 2 _) hs hs' l hΨ hr

/-- **Theorem 4 for noise predictors with one hidden layer**, without a density hypothesis. -/
theorem exists_field_network_unconditional {ι : Type} [Fintype ι] {w : K → ℝ} (hw : ∀ k, 0 < w k) (e : K → EuclideanSpace ℝ ι)
    (q : J → Query (EuclideanSpace ℝ ι)) {s : ℝ → ℝ} (hs : ContDiff ℝ 1 s) (hs' : ¬ ∃ p : Polynomial ℝ, ∀ x, s x = p.eval x)
    {g : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι} (hg : ContDiff ℝ 1 g) (hr : ∀ j, (q j).Regular g) :
    ∃ N ∈ vectorNets (shallowNets (EuclideanSpace ℝ ι × T) s) ι, ∀ j, (q j).AnswersMatch g (nodeField w α σ e fun k u => N (u, τ k)) η :=
  exists_field_network_of_pinkus w α σ hw e τ k₀ hα hlevel q hη (pinkusDensity 1 _) hs hs' hg hr

end Unconditional

end Lenticulum
