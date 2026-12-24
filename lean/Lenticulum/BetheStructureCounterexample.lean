import Lenticulum.BetheStructure
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import Mathlib.Probability.StrongLaw
import Mathlib.Probability.HasLaw

/-!
# The Bethe score prefers a wrong graph

Vault note: `RQ-004 Is the Bethe Criterion Consistent for Structure Learning`. The score of a graph: fit the precision matrix by exact maximum likelihood, then
replace `log Z` in the mean negative log-likelihood by the stationary Bethe value.

The data come from the triangle with precision matrix `1 + (2/3) 𝟙𝟙ᵀ` (diagonal `5/3`, couplings `2/3`, strictly diagonally dominant).

* `scores_nearby`: for all second moments near the true ones both scores exist, are unique, and the path beats the triangle by more than `1/40`, while the exact
  likelihood prefers the triangle by more than `1/40`.
* `bethe_score_inconsistent`: for i.i.d. Gaussian data and any penalty of size `o(N)`, almost surely the Bethe score prefers the path for all large `N`, and
  the exact score prefers the triangle.
* `matched_score_lt`: if instead the parameters are fitted by matching the Bethe beliefs to the data, the triangle beats the path whenever the ends are
  correlated, also when the path is the true graph.
-/

open Matrix Finset Filter Topology MeasureTheory ProbabilityTheory

namespace Lenticulum

/-- `s` is the Bethe score of the triangle on data with second moments `S`. -/
def IsTriangleScore (S : Six) (s : ℝ) : Prop :=
  ∃ θ b, IsMLFit Set.univ S θ ∧ TriangleStationary θ b ∧ s = energy θ S + betheTriangle θ b

/-- `s` is the Bethe score of the path on data with second moments `S`. -/
def IsPathScore (S : Six) (s : ℝ) : Prop :=
  ∃ θ b, IsMLFit pathGraph S θ ∧ PathStationary θ b ∧ s = energy θ S + bethePath θ b

/-- The triangle has at most one score. -/
theorem triangleScore_unique {S : Six} (hS : (symMat S).PosDef) {s t : ℝ} (hs : IsTriangleScore S s) (ht : IsTriangleScore S t) : s = t := by
  obtain ⟨θ, b, h1, h2, rfl⟩ := hs
  obtain ⟨θ', b', h1', h2', rfl⟩ := ht
  obtain rfl := ((isMLFit_univ_iff hS).mp h1).trans ((isMLFit_univ_iff hS).mp h1').symm
  obtain ⟨n, e⟩ := triangle_stationary_iff.mp h2
  obtain ⟨n', e'⟩ := triangle_stationary_iff.mp h2'
  rw [e, e', nodeEq_unique n n']

/-- **The path has exactly one score, the exact likelihood.** -/
theorem isPathScore_iff {S : Six} (hS : (symMat S).PosDef) {s : ℝ} : IsPathScore S s ↔ s = nll S (inv6 (pathMoments S)) := by
  obtain ⟨h0, h1, h2, h12, h23, -, -⟩ := minors_pos hS
  constructor
  · rintro ⟨θ, b, hθ, hb, rfl⟩
    rw [bethePath_eq_logZ hb, (isMLFit_path_iff hS).mp hθ, nll]
  · rintro rfl
    have hb : PathStationary (inv6 (pathMoments S)) S := path_stationary_iff.mpr ⟨⟨h0, h1, h2, h12, h23⟩, rfl⟩
    exact ⟨_, S, (isMLFit_path_iff hS).mpr rfl, hb, by rw [bethePath_eq_logZ hb, nll]⟩

theorem nll_path_fit {S : Six} (hS : (symMat S).PosDef) : nll S (inv6 (pathMoments S)) =
    3 / 2 * (Real.log (2 * Real.pi) + 1) + Real.log (minor12 S * minor23 S / S 1) / 2 := by
  have hP := posDef_pathMoments hS
  have h1 := (minors_pos hS).2.1.ne'
  rw [← nll_pathMoments (inv6_pathMoments_mem h1), (nll_ge hP (posDef_inv6 hP)).2.mpr (inv6_mul hP.det_pos.ne'), det_pathMoments h1]

theorem nll_triangle_fit {S : Six} (hS : (symMat S).PosDef) : nll S (inv6 S) =
    3 / 2 * (Real.log (2 * Real.pi) + 1) + Real.log (symMat S).det / 2 :=
  (nll_ge hS (posDef_inv6 hS)).2.mpr (inv6_mul hS.det_pos.ne')

/-! ### The example -/

/-- The true precision matrix `1 + (2/3) 𝟙𝟙ᵀ`: a triangle with equal couplings. -/
noncomputable def trianglePrec : Six := ![5 / 3, 5 / 3, 5 / 3, 2 / 3, 2 / 3, 2 / 3]

/-- Its covariance. -/
noncomputable def triangleCov : Six := ![7 / 9, 7 / 9, 7 / 9, -2 / 9, -2 / 9, -2 / 9]

theorem det_triangleCov : (symMat triangleCov).det = 1 / 3 := by
  rw [det_symMat]; simp [triangleCov]; norm_num

theorem posDef_triangleCov : (symMat triangleCov).PosDef :=
  posDef_symMat _ (by norm_num [triangleCov]) (by simp [triangleCov, minor12]; norm_num) (by rw [det_triangleCov]; norm_num)

theorem inv6_triangleCov : inv6 triangleCov = trianglePrec := by
  rw [inv6, det_triangleCov]
  funext i
  fin_cases i <;> simp [triangleCov, trianglePrec, minor12, minor23, minor13] <;> norm_num

/-- The Bethe beliefs of the triangle: variances 1 and covariances `-1/2`, instead of `7/9` and `-2/9`. -/
theorem triangle_beliefs : TriangleStationary trianglePrec ![1, 1, 1, -1 / 2, -1 / 2, -1 / 2] := by
  rw [triangleStationary_iff_grad, six_eq_zero_iff]
  refine ⟨⟨⟨?_, ?_, ?_, ?_, ?_⟩, ?_⟩, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    simp [triangleGrad, trianglePrec, minor12, minor23, minor13] <;> norm_num

theorem betheTriangle_value : betheTriangle trianglePrec ![1, 1, 1, -1 / 2, -1 / 2, -1 / 2] =
    3 / 2 * Real.log (2 * Real.pi) + 3 / 2 * Real.log (3 / 4) := by
  have h : ∀ x : ℝ, x = 3 / 4 → Real.log x = Real.log (3 / 4) := fun x h => by rw [h]
  rw [betheTriangle, h (minor12 _) (by simp [minor12]; norm_num), h (minor23 _) (by simp [minor23]; norm_num),
    h (minor13 _) (by simp [minor13]; norm_num)]
  simp [energy, trianglePrec]; ring

theorem gap_pos : 1 / 40 < (3 / 2 * Real.log (3 / 4) - Real.log (25 / 63) / 2) := by
  have h1 : 3 / 2 * Real.log (3 / 4) - Real.log (25 / 63) / 2 = Real.log (1701 / 1600) / 2 := by
    rw [show (1701 / 1600 : ℝ) = (3 / 4) ^ 3 / (25 / 63) by norm_num, Real.log_div (x := (3 / 4) ^ 3) (y := 25 / 63) (by norm_num) (by norm_num), Real.log_pow]
    push_cast; ring
  have h2 := Real.one_sub_inv_le_log_of_pos (show (0 : ℝ) < 1701 / 1600 by norm_num)
  rw [h1]; norm_num at h2 ⊢; linarith

theorem exact_gap_pos : 1 / 40 < Real.log (25 / 63) / 2 - Real.log (1 / 3) / 2 := by
  have h1 : Real.log (25 / 63) / 2 - Real.log (1 / 3) / 2 = Real.log (25 / 21) / 2 := by
    rw [show (25 / 21 : ℝ) = 25 / 63 / (1 / 3) by norm_num, Real.log_div (x := 25 / 63) (y := 1 / 3) (by norm_num) (by norm_num)]; ring
  have h2 := Real.one_sub_inv_le_log_of_pos (show (0 : ℝ) < 25 / 21 by norm_num)
  rw [h1]; norm_num at h2 ⊢; linarith

theorem continuous_det6 : Continuous fun S : Six => (symMat S).det := by
  simp only [det_symMat]; fun_prop

theorem eventually_posDef {S₀ : Six} (h : (symMat S₀).PosDef) : ∀ᶠ S in 𝓝 S₀, (symMat S).PosDef := by
  obtain ⟨h0, -, -, h12, -, -, hd⟩ := minors_pos h
  filter_upwards [(show Continuous fun S : Six => S 0 by fun_prop).continuousAt.eventually (lt_mem_nhds h0),
    (show Continuous minor12 by unfold minor12; fun_prop).continuousAt.eventually (lt_mem_nhds h12),
    continuous_det6.continuousAt.eventually (lt_mem_nhds hd)] with S a b c
  exact posDef_symMat S a b c

theorem continuousAt_inv6 {S₀ : Six} (h : (symMat S₀).det ≠ 0) : ContinuousAt inv6 S₀ := by
  have hd := continuous_det6.continuousAt (x := S₀)
  have q : ∀ f : Six → ℝ, Continuous f → ContinuousAt (fun S => f S / (symMat S).det) S₀ := fun f hf => hf.continuousAt.div hd h
  refine continuousAt_pi.mpr fun i => ?_
  fin_cases i
  · exact q minor23 (by unfold minor23; fun_prop)
  · exact q minor13 (by unfold minor13; fun_prop)
  · exact q minor12 (by unfold minor12; fun_prop)
  · exact q (fun S => S 4 * S 5 - S 3 * S 2) (by fun_prop)
  · exact q (fun S => S 3 * S 5 - S 0 * S 4) (by fun_prop)
  · exact q (fun S => S 3 * S 4 - S 1 * S 5) (by fun_prop)

theorem continuousAt_path_value {S₀ : Six} (h1 : 0 < S₀ 1) (h12 : 0 < minor12 S₀) (h23 : 0 < minor23 S₀) :
    ContinuousAt (fun S : Six => Real.log (minor12 S * minor23 S / S 1) / 2) S₀ := by
  have a : ContinuousAt (fun S : Six => minor12 S * minor23 S) S₀ :=
    (show Continuous fun S : Six => minor12 S * minor23 S by unfold minor12 minor23; fun_prop).continuousAt
  have b : ContinuousAt (fun S : Six => S 1) S₀ := (show Continuous fun S : Six => S 1 by fun_prop).continuousAt
  exact ((a.div b h1.ne').log (div_pos (mul_pos h12 h23) h1).ne').div_const 2

/-- **Near the true second moments the Bethe score prefers the path, and the exact score the triangle**, both by more than `1/40` per observation. -/
theorem scores_nearby : ∀ᶠ S in 𝓝 triangleCov, (symMat S).PosDef ∧ (∃ s, IsTriangleScore S s) ∧ (∃ t, IsPathScore S t) ∧
    (∀ s t, IsTriangleScore S s → IsPathScore S t → t + 1 / 40 < s) ∧
    ∀ θ θ', IsMLFit Set.univ S θ → IsMLFit pathGraph S θ' → nll S θ + 1 / 40 < nll S θ' := by
  have hpd := posDef_triangleCov
  obtain ⟨-, h1, -, h12, h23, -, -⟩ := minors_pos hpd
  set g := 3 / 2 * Real.log (3 / 4) - Real.log (25 / 63) / 2 - 1 / 40 with hg
  have hg0 : 0 < g := by linarith [gap_pos]
  set g' := Real.log (25 / 63) / 2 - Real.log (1 / 3) / 2 - 1 / 40 with hg'
  have hg0' : 0 < g' := by linarith [exact_gap_pos]
  have hstat : TriangleStationary (inv6 triangleCov) ![1, 1, 1, -1 / 2, -1 / 2, -1 / 2] := inv6_triangleCov ▸ triangle_beliefs
  have e1 := (continuousAt_inv6 hpd.det_pos.ne').eventually (triangle_value_nearby hstat (half_pos hg0))
  have hp := continuousAt_path_value h1 h12 h23
  have hpv : minor12 triangleCov * minor23 triangleCov / triangleCov 1 = 25 / 63 := by
    simp [triangleCov, minor12, minor23]; norm_num
  have hq : ContinuousAt (fun S : Six => Real.log (symMat S).det / 2) triangleCov :=
    (continuous_det6.continuousAt.log hpd.det_pos.ne').div_const 2
  have e2 := hp.eventually (Metric.ball_mem_nhds _ (half_pos (lt_min hg0 hg0')))
  have e3 := hq.eventually (Metric.ball_mem_nhds _ (half_pos hg0'))
  filter_upwards [eventually_posDef hpd, e1, e2, e3] with S hS h1 h2 h3
  rw [hpv, Real.dist_eq, abs_lt] at h2
  rw [det_triangleCov, Real.dist_eq, abs_lt] at h3
  have hm1 := min_le_left g g'
  have hm2 := min_le_right g g'
  obtain ⟨⟨b, hb⟩, hv⟩ := h1
  refine ⟨hS, ⟨_, _, b, (isMLFit_univ_iff hS).mpr rfl, hb, rfl⟩, ⟨_, (isPathScore_iff hS).mpr rfl⟩, ?_, ?_⟩
  · rintro s t ⟨θ, c, hθ, hc, rfl⟩ ht
    obtain rfl := (isMLFit_univ_iff hS).mp hθ
    rw [(isPathScore_iff hS).mp ht, nll_path_fit hS]
    have h4 := hv c hc
    rw [inv6_triangleCov, betheTriangle_value, abs_lt] at h4
    have h5 : energy (inv6 S) S = 3 / 2 := by rw [energy_eq_trace, inv6_mul hS.det_pos.ne', trace_one]; simp
    linarith [h4.1, h2.2]
  · intro θ θ' hθ hθ'
    rw [(isMLFit_univ_iff hS).mp hθ, (isMLFit_path_iff hS).mp hθ', nll_path_fit hS, nll_triangle_fit hS]
    linarith [h3.2, h2.1]

/-! ### Matching the Bethe beliefs instead -/

/-- For all second moments `S` there are parameters of the triangle, and of the path, whose stationary beliefs are `S`. -/
theorem exists_matched {S : Six} (hS : (symMat S).PosDef) :
    (∃ θ, TriangleStationary θ S) ∧ ∃ θ ∈ pathGraph, PathStationary θ S := by
  obtain ⟨h0, h1, h2, h12, h23, h13, -⟩ := minors_pos hS
  refine ⟨⟨![S 1 / minor12 S + S 2 / minor13 S - (S 0)⁻¹, S 0 / minor12 S + S 2 / minor23 S - (S 1)⁻¹, S 1 / minor23 S + S 0 / minor13 S - (S 2)⁻¹,
    -(S 3 / minor12 S), -(S 4 / minor23 S), -(S 5 / minor13 S)], ?_⟩, _, inv6_pathMoments_mem h1.ne', ?_⟩
  · rw [triangleStationary_iff_grad, six_eq_zero_iff]
    refine ⟨⟨⟨h0, h1, h2, h12, h23⟩, h13⟩, ?_⟩
    simp [triangleGrad]
  · exact path_stationary_iff.mpr ⟨⟨h0, h1, h2, h12, h23⟩, rfl⟩

/-- **With matched beliefs the triangle never loses**, and it wins if the ends are correlated: its score is lower than that of the path by
`-½ log (1 - ρ²)`, where `ρ` is the correlation of the ends, that is by their mutual information. So the triangle is preferred also when the path is the true graph, as soon as the ends are correlated. -/
theorem matched_score_lt {S θ θ' : Six} (h : TriangleStationary θ S) (h' : PathStationary θ' S) :
    (energy θ S + betheTriangle θ S) - (energy θ' S + bethePath θ' S) = Real.log (1 - S 5 ^ 2 / (S 0 * S 2)) / 2 ∧
      (S 5 ≠ 0 → energy θ S + betheTriangle θ S < energy θ' S + bethePath θ' S) := by
  have h02 := mul_pos h.1.pos0 h.1.pos2
  have e : 1 - S 5 ^ 2 / (S 0 * S 2) = minor13 S / (S 0 * S 2) := by rw [minor13, sub_div, div_self h02.ne']
  have hd : (energy θ S + betheTriangle θ S) - (energy θ' S + bethePath θ' S) = Real.log (1 - S 5 ^ 2 / (S 0 * S 2)) / 2 := by
    rw [e, Real.log_div h.1.edge13.ne' h02.ne', Real.log_mul h.1.pos0.ne' h.1.pos2.ne', betheTriangle, bethePath]; ring
  refine ⟨hd, fun h5 => ?_⟩
  have hl : Real.log (1 - S 5 ^ 2 / (S 0 * S 2)) < 0 := by
    refine Real.log_neg (e ▸ div_pos h.1.edge13 h02) ?_
    have : 0 < S 5 ^ 2 / (S 0 * S 2) := by positivity
    linarith
  linarith

/-! ### Samples -/

/-- The mean second moments of the first `N` observations. -/
noncomputable def sampleMoments (x : ℕ → EuclideanSpace ℝ (Fin 3)) (N : ℕ) : Six := fun a =>
  (∑ k ∈ range N, x k ((![0, 1, 2, 0, 1, 0] : Fin 6 → Fin 3) a) * x k ((![0, 1, 2, 1, 2, 2] : Fin 6 → Fin 3) a)) / N

variable {Ω : Type*} {mΩ : MeasurableSpace Ω} {P : Measure Ω}

theorem tendsto_sampleMoments {S : Six} (hS : (symMat S).PosDef) {X : ℕ → Ω → EuclideanSpace ℝ (Fin 3)}
    (hX : ∀ k, HasLaw (X k) (multivariateGaussian 0 (symMat S)) P) (hi : iIndepFun X P) :
    ∀ᵐ ω ∂P, Tendsto (fun N => sampleMoments (fun k => X k ω) N) atTop (𝓝 S) := by
  have hm : ∀ i j : Fin 3, ∫ x, x i * x j ∂(multivariateGaussian 0 (symMat S)) = symMat S i j ∧
      Integrable (fun x : EuclideanSpace ℝ (Fin 3) => x i * x j) (multivariateGaussian 0 (symMat S)) := fun i j => by
    have hL : ∀ i : Fin 3, MemLp (fun x : EuclideanSpace ℝ (Fin 3) => x i) 2 (multivariateGaussian 0 (symMat S)) := fun i =>
      IsGaussian.memLp_dual _ (EuclideanSpace.proj i : EuclideanSpace ℝ (Fin 3) →L[ℝ] ℝ) 2 (by simp)
    have h0 : ∀ i : Fin 3, ∫ x, x i ∂(multivariateGaussian 0 (symMat S)) = 0 := fun i => by
      have := (EuclideanSpace.proj i : EuclideanSpace ℝ (Fin 3) →L[ℝ] ℝ).integral_comp_comm
        (IsGaussian.integrable_fun_id (μ := multivariateGaussian 0 (symMat S)))
      rw [integral_id_multivariateGaussian] at this
      simpa using this
    have hc := covariance_eval_multivariateGaussian (μ := 0) hS.posSemidef i j
    rw [covariance_eq_sub (hL i) (hL j), h0, h0, mul_zero, sub_zero] at hc
    exact ⟨hc, (hL i).integrable_mul (hL j)⟩
  have key : ∀ i j : Fin 3, ∀ᵐ ω ∂P, Tendsto (fun N : ℕ => (∑ k ∈ range N, X k ω i * X k ω j) / N) atTop (𝓝 (symMat S i j)) := fun i j => by
    have hf : Measurable fun x : EuclideanSpace ℝ (Fin 3) => x i * x j := by fun_prop
    have hid : ∀ k, IdentDistrib (fun ω => X k ω i * X k ω j) (fun ω => X 0 ω i * X 0 ω j) P P := fun k =>
      ((hX k).identDistrib (hX 0)).comp hf
    have hint : Integrable (fun ω => X 0 ω i * X 0 ω j) P := by
      have := (hm i j).2
      rw [← (hX 0).map_eq] at this
      exact this.comp_aemeasurable (hX 0).aemeasurable
    have hE : ∫ ω, X 0 ω i * X 0 ω j ∂P = symMat S i j := by
      rw [← (hm i j).1, ← (hX 0).map_eq, integral_map (hX 0).aemeasurable hf.aestronglyMeasurable]
    have := strong_law_ae_real (fun k ω => X k ω i * X k ω j) hint
      (fun a b hab => (hi.indepFun hab).comp hf hf) hid
    rwa [hE] at this
  filter_upwards [key 0 0, key 1 1, key 2 2, key 0 1, key 1 2, key 0 2] with ω a0 a1 a2 a3 a4 a5
  refine tendsto_pi_nhds.mpr fun a => ?_
  fin_cases a
  exacts [a0, a1, a2, a3, a4, a5]

/-- **The Bethe score is not consistent.** For independent observations of the Gaussian with precision matrix `trianglePrec`, and any extra penalty `pen N` of the
triangle with `pen N / N → 0` (BIC: `½ log N`), almost surely for all large `N`: both Bethe scores exist, the penalised Bethe score of the path is below that of
the triangle, and the penalised exact score of the triangle is below that of the path. -/
theorem bethe_score_inconsistent {X : ℕ → Ω → EuclideanSpace ℝ (Fin 3)}
    (hX : ∀ k, HasLaw (X k) (multivariateGaussian 0 (symMat trianglePrec)⁻¹) P) (hi : iIndepFun X P)
    {pen : ℕ → ℝ} (hpen : Tendsto (fun N => pen N / N) atTop (𝓝 0)) :
    ∀ᵐ ω ∂P, ∀ᶠ N : ℕ in atTop, ∃ S, S = sampleMoments (fun k => X k ω) N ∧
      (∃ s, IsTriangleScore S s) ∧ (∃ t, IsPathScore S t) ∧
      (∀ s t, IsTriangleScore S s → IsPathScore S t → N * t < N * s + pen N) ∧
      ∀ θ θ', IsMLFit Set.univ S θ → IsMLFit pathGraph S θ' → N * nll S θ + pen N < N * nll S θ' := by
  have hinv : (symMat trianglePrec)⁻¹ = symMat triangleCov := by
    rw [← inv6_triangleCov]
    exact inv_eq_right_inv (inv6_mul posDef_triangleCov.det_pos.ne')
  rw [hinv] at hX
  filter_upwards [tendsto_sampleMoments posDef_triangleCov hX hi] with ω hω
  filter_upwards [hω.eventually scores_nearby, hpen.eventually (Metric.ball_mem_nhds 0 (show (0 : ℝ) < 1 / 40 by norm_num)), eventually_gt_atTop 0]
    with N hN hp hN0
  obtain ⟨-, h1, h2, h3, h4⟩ := hN
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN0
  rw [dist_zero_right, Real.norm_eq_abs, abs_lt, lt_div_iff₀ hN', div_lt_iff₀ hN'] at hp
  refine ⟨_, rfl, h1, h2, fun s t hs ht => ?_, fun θ θ' hθ hθ' => ?_⟩
  · have := mul_lt_mul_of_pos_left (h3 s t hs ht) hN'
    linarith [hp.1]
  · have := mul_lt_mul_of_pos_left (h4 θ θ' hθ hθ') hN'
    linarith [hp.2]

end Lenticulum
