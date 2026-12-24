import Mathlib

/-!
# The implicit diffusion learner: its field and its answers

Vault note: `Implicit Diffusion Learners`, §3 (Theorem, the stop-gradient field is conservative) and
§4 (inference is a proximal point). Julia: `field_nodes`, `implicit_infer`
(`lib/VariationalDiffusion.jl/src/implicit.jl`).

The nodes are fixed and finite, which is what the code evaluates. Tweedie's formula is the hypothesis
`hε`: the predictor is the exact one, `ε_θ(x, t_k) = -σ_k ∇log p_{t_k}(x)`. It is proved for optimal
predictors in `Tweedie.lean`.
-/

open scoped InnerProductSpace

namespace Lenticulum

section Field

variable {E K : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E] [Fintype K]

/-- The potential of the field over the nodes, linear term included. `c k` is the weight `w_k λ_k`. -/
noncomputable def nodePotential (c α σ : K → ℝ) (e : K → E) (logp : K → E → ℝ) (z : E) : ℝ :=
  -∑ k, c k * (σ k / α k) * logp k (α k • z + σ k • e k) - ⟪∑ k, c k • e k, z⟫_ℝ

/-- The field `g(z) = Σ_k w_k λ_k (ε_θ(α_k z + σ_k ε_k, t_k) - ε_k)`. -/
noncomputable def nodeField (c α σ : K → ℝ) (e : K → E) (eps : K → E → E) (z : E) : E :=
  ∑ k, c k • (eps k (α k • z + σ k • e k) - e k)

/-- **The stop-gradient field is conservative** when the predictor is the exact one. -/
theorem hasGradientAt_nodePotential (c α σ : K → ℝ) (hα : ∀ k, α k ≠ 0) (e : K → E)
    (logp : K → E → ℝ) (score eps : K → E → E)
    (hs : ∀ k x, HasGradientAt (logp k) (score k x) x) (hε : ∀ k x, eps k x = -σ k • score k x)
    (z : E) :
    HasGradientAt (nodePotential c α σ e logp) (nodeField c α σ e eps z) z := by
  rw [hasGradientAt_iff_hasFDerivAt]
  have hin : ∀ k, HasFDerivAt (fun z : E => α k • z + σ k • e k)
      (α k • ContinuousLinearMap.id ℝ E) z :=
    fun k => ((hasFDerivAt_id z).const_smul (α k)).add_const _
  have hk : ∀ k, HasFDerivAt (fun z => c k * (σ k / α k) * logp k (α k • z + σ k • e k)) _ z :=
    fun k => (((hs k _).hasFDerivAt.comp z (hin k)).const_mul (c k * (σ k / α k)))
  have hsum := (HasFDerivAt.fun_sum fun k (_ : k ∈ Finset.univ) => hk k).neg.sub
    (innerSL ℝ (∑ k, c k • e k)).hasFDerivAt
  refine hsum.congr_fderiv ?_
  ext v
  simp [nodeField, hε]
  rw [← Finset.sum_neg_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  field_simp [hα k]

end Field

section Answers

variable {ι : Type*} [Fintype ι]

/-- `𝓔(z) = Φ(z) + ½ Σ_i ρ_i² (z_i - z₀_i)²`, with finite precisions; hard inputs are clamped instead. -/
noncomputable def queryEnergy (Φ : EuclideanSpace ℝ ι → ℝ) (ρ : ι → ℝ) (z₀ z : EuclideanSpace ℝ ι) : ℝ :=
  Φ z + 1 / 2 * ∑ i, ρ i ^ 2 * (z i - z₀ i) ^ 2

/-- `z` agrees with the evidence on the clamped coordinates, those outside `F`. -/
def IsClamped (F : Set ι) (z₀ z : EuclideanSpace ℝ ι) : Prop := ∀ i ∉ F, z i = z₀ i

/-- `z` is an answer: clamped, and the residual `g + ρ² ⊙ (z - z₀)` vanishes on the free coordinates. -/
def IsAnswer (g : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι) (F : Set ι) (ρ : ι → ℝ) (z₀ z : EuclideanSpace ℝ ι) : Prop :=
  IsClamped F z₀ z ∧ ∀ i ∈ F, g z i + ρ i ^ 2 * (z i - z₀ i) = 0

variable {Φ : EuclideanSpace ℝ ι → ℝ} {g : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι} {F : Set ι} {ρ : ι → ℝ} {z₀ z : EuclideanSpace ℝ ι}

/-- Every minimiser over the clamped set is an answer; `Φ` need not be convex. -/
theorem isAnswer_of_isMinOn [DecidableEq ι] (hg : HasGradientAt Φ (g z) z) (hz : IsClamped F z₀ z)
    (hmin : ∀ z', IsClamped F z₀ z' → queryEnergy Φ ρ z₀ z ≤ queryEnergy Φ ρ z₀ z') :
    IsAnswer g F ρ z₀ z := by
  refine ⟨hz, fun i hi => ?_⟩
  set v : EuclideanSpace ℝ ι := EuclideanSpace.single i 1 with hv
  have hline : HasDerivAt (fun t : ℝ => z + t • v) v 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const v).const_add z
  have hΦ : HasDerivAt (fun t : ℝ => Φ (z + t • v)) (g z i) 0 := by
    have h := (show HasFDerivAt Φ _ (z + (0 : ℝ) • v) by simpa using hg.hasFDerivAt).comp_hasDerivAt
      (0 : ℝ) hline
    simpa [hv, Function.comp_def, EuclideanSpace.inner_single_right] using h
  have hq : HasDerivAt (fun t : ℝ => 1 / 2 * ∑ j, ρ j ^ 2 * ((z + t • v) j - z₀ j) ^ 2)
      (ρ i ^ 2 * (z i - z₀ i)) 0 := by
    have hj : ∀ j, HasDerivAt (fun t : ℝ => ρ j ^ 2 * ((z + t • v) j - z₀ j) ^ 2)
        (ρ j ^ 2 * (2 * (z j - z₀ j) * v j)) 0 := fun j => by
      have h1 : HasDerivAt (fun t : ℝ => z j + t * v j - z₀ j) (v j) 0 := by
        simpa using (((hasDerivAt_id (0 : ℝ)).mul_const (v j)).const_add (z j)).sub_const (z₀ j)
      simpa using (h1.pow 2).const_mul (ρ j ^ 2)
    have h := (HasDerivAt.fun_sum fun j (_ : j ∈ Finset.univ) => hj j).const_mul (1 / 2)
    convert h using 1
    rw [Finset.sum_eq_single i]
    · simp [hv]; ring
    · intro j _ hji; simp [hv, hji]
    · simp
  have hloc : IsLocalMin (fun t : ℝ => queryEnergy Φ ρ z₀ (z + t • v)) 0 :=
    Filter.Eventually.of_forall fun t => by
      simpa using hmin (z + t • v) fun j hj => by
        have : j ≠ i := fun h => hj (h ▸ hi)
        simp [hv, this, hz j hj]
  exact hloc.hasDerivAt_eq_zero (hΦ.add hq)

/-- The first-order inequality of a convex function. -/
theorem inner_gradient_le_sub (hΦ : ConvexOn ℝ Set.univ Φ) (hg : HasGradientAt Φ (g z) z) (z' : EuclideanSpace ℝ ι) :
    ⟪g z, z' - z⟫_ℝ ≤ Φ z' - Φ z := by
  have hc : ConvexOn ℝ Set.univ (fun t : ℝ => Φ (AffineMap.lineMap z z' t)) := by
    simpa [Function.comp_def] using hΦ.comp_affineMap (AffineMap.lineMap z z')
  have hd : HasDerivAt (fun t : ℝ => Φ (AffineMap.lineMap z z' t)) ⟪g z, z' - z⟫_ℝ 0 := by
    have hl : HasDerivAt (fun t : ℝ => AffineMap.lineMap z z' t) (z' - z) 0 :=
      AffineMap.hasDerivAt_lineMap
    have h := (show HasFDerivAt Φ _ (AffineMap.lineMap z z' (0 : ℝ)) by
      simpa using hg.hasFDerivAt).comp_hasDerivAt (0 : ℝ) hl
    simpa [Function.comp_def] using h
  simpa [slope_def_field] using
    hc.le_slope_of_hasDerivAt (Set.mem_univ 0) (Set.mem_univ 1) zero_lt_one hd

/-- For a convex potential an answer beats every clamped point by the squared distance in the metric
`ρ²`. -/
theorem queryEnergy_add_le (hΦ : ConvexOn ℝ Set.univ Φ) (hg : HasGradientAt Φ (g z) z)
    (hz : IsAnswer g F ρ z₀ z) {z' : EuclideanSpace ℝ ι} (hz' : IsClamped F z₀ z') :
    queryEnergy Φ ρ z₀ z + 1 / 2 * ∑ i, ρ i ^ 2 * (z' i - z i) ^ 2 ≤ queryEnergy Φ ρ z₀ z' := by
  have h1 := inner_gradient_le_sub hΦ hg z'
  have h2 : ⟪g z, z' - z⟫_ℝ = -∑ i, ρ i ^ 2 * (z i - z₀ i) * (z' i - z i) := by
    rw [PiLp.inner_apply, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    by_cases hi : i ∈ F
    · have := hz.2 i hi
      simp only [PiLp.sub_apply, RCLike.inner_apply, conj_trivial]
      linear_combination (z' i - z i) * this
    · simp [hz.1 i hi, hz' i hi]
  have h3 : (∑ i, ρ i ^ 2 * (z' i - z₀ i) ^ 2) = (∑ i, ρ i ^ 2 * (z i - z₀ i) ^ 2) +
      2 * (∑ i, ρ i ^ 2 * (z i - z₀ i) * (z' i - z i)) + ∑ i, ρ i ^ 2 * (z' i - z i) ^ 2 := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  simp only [queryEnergy]
  linarith

/-- **Inference is a proximal point, convex case.** An answer minimises `Φ + ½‖z - z₀‖²_{ρ²}` over the
clamped set, so it is the proximal point of `Φ` in the metric `ρ²`. -/
theorem isMinOn_of_isAnswer (hΦ : ConvexOn ℝ Set.univ Φ) (hg : HasGradientAt Φ (g z) z)
    (hz : IsAnswer g F ρ z₀ z) :
    ∀ z', IsClamped F z₀ z' → queryEnergy Φ ρ z₀ z ≤ queryEnergy Φ ρ z₀ z' := fun z' hz' => by
  have h := queryEnergy_add_le hΦ hg hz hz'
  have : 0 ≤ ∑ i, ρ i ^ 2 * (z' i - z i) ^ 2 := Finset.sum_nonneg fun i _ => by positivity
  linarith

/-- With every free coordinate anchored there is at most one answer. -/
theorem isAnswer_unique (hΦ : ConvexOn ℝ Set.univ Φ) (hg : ∀ z, HasGradientAt Φ (g z) z)
    (hρ : ∀ i ∈ F, ρ i ≠ 0) {z' : EuclideanSpace ℝ ι} (hz : IsAnswer g F ρ z₀ z) (hz' : IsAnswer g F ρ z₀ z') :
    z = z' := by
  have h := queryEnergy_add_le hΦ (hg z) hz hz'.1
  have h' := isMinOn_of_isAnswer hΦ (hg z') hz' z hz.1
  have hn : ∀ i ∈ Finset.univ, 0 ≤ ρ i ^ 2 * (z' i - z i) ^ 2 := fun i _ => by positivity
  have h0 : ∑ i, ρ i ^ 2 * (z' i - z i) ^ 2 = 0 :=
    le_antisymm (by linarith) (Finset.sum_nonneg hn)
  ext i
  by_cases hi : i ∈ F
  · have := (Finset.sum_eq_zero_iff_of_nonneg hn).1 h0 i (Finset.mem_univ i)
    have := (mul_eq_zero.1 this).resolve_left (pow_ne_zero 2 (hρ i hi))
    linarith [pow_eq_zero_iff (two_ne_zero) |>.1 this]
  · rw [hz.1 i hi, hz'.1 i hi]

end Answers

end Lenticulum
