import Lenticulum.ImplicitDiffusion

/-!
# One noise level without noise: a fixed point of the denoiser

`vault/Relation Learners/Deterministic Relaxation.md` §2, §3. `eps` is the noise predictor at one level with `α, σ`, and `denoiser` its Tweedie denoiser.

* `nodeField_single`: the field of one node with the noise 0. `nodeField_antithetic`: a pair of nodes `±e` has no control-variate term.
* `isAnswer_iff_fixed`: with free outputs the answers are the clamped fixed points of the denoiser on the free coordinates.
* `isAnswer_iff_anchored`: with a soft anchor they are anchored fixed points.
* `hasFDerivAt_layer`: the Jacobian of the field is `λ α / σ` times `1 - ∂T` for the layer `T z = denoiser (α z)`.
* `fixed_iff_score`: for the exact predictor the fixed points are the critical points of the density of that level.
-/

open scoped InnerProductSpace

namespace Lenticulum.ImplicitDiffusion

section Layer

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Tweedie's denoiser. -/
noncomputable def denoiser (α σ : ℝ) (eps : E → E) (x : E) : E := α⁻¹ • (x - σ • eps x)

/-- The equilibrium layer `T`. -/
noncomputable def layer (α σ : ℝ) (eps : E → E) (z : E) : E := denoiser α σ eps (α • z)

theorem layer_eq {α : ℝ} (hα : α ≠ 0) (σ : ℝ) (eps : E → E) (z : E) : layer α σ eps z = z - (σ / α) • eps (α • z) := by
  rw [layer, denoiser, smul_sub, smul_smul, smul_smul, inv_mul_cancel₀ hα, one_smul, div_eq_inv_mul]

/-- The predictor is 0 exactly at the fixed points of the layer. -/
theorem fixed_iff {α σ : ℝ} (hα : α ≠ 0) (hσ : σ ≠ 0) (eps : E → E) (z : E) : layer α σ eps z = z ↔ eps (α • z) = 0 := by
  rw [layer_eq hα, sub_eq_self, smul_eq_zero, or_iff_right (div_ne_zero hσ hα)]

/-- For the exact predictor these are the critical points of the noised density. -/
theorem fixed_iff_score {α σ : ℝ} (hα : α ≠ 0) (hσ : σ ≠ 0) {eps score : E → E} (h : ∀ x, eps x = -σ • score x) (z : E) :
    layer α σ eps z = z ↔ score (α • z) = 0 := by
  rw [fixed_iff hα hσ, h, smul_eq_zero, or_iff_right (neg_ne_zero.2 hσ)]

/-- The field of one node with the noise 0. -/
theorem nodeField_single (c α σ : ℝ) (eps : E → E) (z : E) :
    nodeField (fun _ : Unit => c) (fun _ => α) (fun _ => σ) (fun _ => 0) (fun _ => eps) z = c • eps (α • z) := by
  simp [nodeField]

/-- **Antithetic pairs cancel the control variate**: `k` runs over the pairs, and `±e k` are its two noises. -/
theorem nodeField_antithetic {K : Type*} [Fintype K] (c α σ : K → ℝ) (e : K → E) (eps : K → E → E) (z : E) :
    nodeField (fun k : K × Bool => c k.1) (fun k => α k.1) (fun k => σ k.1) (fun k => if k.2 then e k.1 else -e k.1) (fun k => eps k.1) z =
      ∑ k, c k • (eps k (α k • z + σ k • e k) + eps k (α k • z - σ k • e k)) := by
  rw [nodeField, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Fintype.sum_bool, ← smul_add]
  congr 1
  simp only [ite_true, Bool.false_eq_true, ite_false, smul_neg, ← sub_eq_add_neg]
  abel

/-- **The Jacobians agree up to a scale**: `J` is the derivative of the predictor at `α z`. -/
theorem hasFDerivAt_layer {c α σ : ℝ} (hα : α ≠ 0) (hσ : σ ≠ 0) {eps : E → E} {J : E →L[ℝ] E} {z : E} (h : HasFDerivAt eps J (α • z)) :
    HasFDerivAt (fun z => c • eps (α • z)) ((c * α) • J) z ∧ HasFDerivAt (layer α σ eps) (ContinuousLinearMap.id ℝ E - σ • J) z ∧
      (c * α) • J = (c * α / σ) • (ContinuousLinearMap.id ℝ E - (ContinuousLinearMap.id ℝ E - σ • J)) := by
  have h1 : HasFDerivAt (fun z => eps (α • z)) (α • J) z := by
    refine (h.comp z ((hasFDerivAt_id z).const_smul α)).congr_fderiv ?_
    ext v
    simp
  refine ⟨?_, ?_, ?_⟩
  · refine (h1.const_smul c).congr_fderiv ?_
    rw [smul_smul]
  · have h2 : layer α σ eps = fun z => z - (σ / α) • eps (α • z) := funext fun z => layer_eq hα σ eps z
    rw [h2]
    refine ((hasFDerivAt_id z).sub (h1.const_smul (σ / α))).congr_fderiv ?_
    rw [smul_smul, div_mul_cancel₀ _ hα]
  · rw [sub_sub_cancel, smul_smul, div_mul_cancel₀ _ hσ]

end Layer

section Query

variable {ι : Type*} [Fintype ι] {F : Set ι} {z₀ z : EuclideanSpace ℝ ι}

/-- **A deep equilibrium model whose layer is the denoiser**: with the anchor 0 on the free coordinates, the answers are the clamped points that the layer
leaves fixed there. -/
theorem isAnswer_iff_fixed {c α σ : ℝ} (hc : c ≠ 0) (hα : α ≠ 0) (hσ : σ ≠ 0) (eps : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι) {ρ : ι → ℝ} (hρ : ∀ i ∈ F, ρ i = 0) :
    IsAnswer (fun z => c • eps (α • z)) F ρ z₀ z ↔ IsClamped F z₀ z ∧ ∀ i ∈ F, layer α σ eps z i = z i := by
  refine and_congr_right fun _ => forall₂_congr fun i hi => ?_
  rw [hρ i hi, layer_eq hα]
  simp [hc, hα, hσ]

omit [Fintype ι] in
/-- **With a soft anchor** the answers are anchored fixed points. -/
theorem isAnswer_iff_anchored (c α : ℝ) (eps : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι) {ρ : ι → ℝ} (hρ : ∀ i ∈ F, ρ i ≠ 0) :
    IsAnswer (fun z => c • eps (α • z)) F ρ z₀ z ↔ IsClamped F z₀ z ∧ ∀ i ∈ F, z i = z₀ i - c / ρ i ^ 2 * eps (α • z) i := by
  refine and_congr_right fun _ => forall₂_congr fun i hi => ?_
  have h := hρ i hi
  rw [PiLp.smul_apply, smul_eq_mul]
  constructor
  · intro h1; field_simp; linarith
  · intro h1; rw [h1]; field_simp; ring

end Query

end Lenticulum.ImplicitDiffusion
