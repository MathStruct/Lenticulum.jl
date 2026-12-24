import Lenticulum.GaussianFit
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Order.FixedPoints
import Mathlib.Order.CompleteLatticeIntervals

/-!
# The Bethe partition function of three Gaussian variables

Vault note: `RQ-004 Is the Bethe Criterion Consistent for Structure Learning`. Beliefs are centred Gaussians, given by their second moments `b : Six`: the
node variances `b 0, b 1, b 2` and the covariance of each edge. A pair belief takes its variances from the nodes, so the beliefs agree on every node.

* `betheTriangle`, `bethePath`: entropy of the edges, minus the overcounted entropy of the nodes, minus the expected energy.
* `path_stationary_iff`, `bethePath_eq_logZ`: on the path the stationary beliefs are unique (up to the unused entry `13`) and the value is the exact `log Z`.
* `triangle_stationary_iff`: on the triangle the edge covariances are functions of the node variances, which solve `NodeEq`.
* `nodeEq_unique`: **the triangle has at most one stationary point**, for every precision matrix.
* `nodeEq_nearby`, `triangle_value_nearby`: a stationary point persists for nearby precisions, and its value is continuous.
-/

open Matrix Finset Filter Topology

namespace Lenticulum

/-- Valid beliefs: positive variances, and a positive definite covariance on each edge of the path. -/
structure PathBelief (b : Six) : Prop where
  pos0 : 0 < b 0
  pos1 : 0 < b 1
  pos2 : 0 < b 2
  edge12 : 0 < minor12 b
  edge23 : 0 < minor23 b

/-- Valid beliefs on the triangle. -/
structure TriangleBelief (b : Six) : Prop extends PathBelief b where
  edge13 : 0 < minor13 b

/-- The Bethe functional of the path `1 - 2 - 3`: the entropies `log (2πe) + ½ log det` of the edges, minus the entropy `½ log (2πe b₁)` of the middle node,
minus the expected energy. -/
noncomputable def bethePath (θ b : Six) : ℝ :=
  3 / 2 * (Real.log (2 * Real.pi) + 1) + (Real.log (minor12 b) + Real.log (minor23 b)) / 2 - Real.log (b 1) / 2 - energy θ b

/-- The Bethe functional of the triangle: three edges, and every node is overcounted once. -/
noncomputable def betheTriangle (θ b : Six) : ℝ :=
  3 / 2 * (Real.log (2 * Real.pi) + 1) + (Real.log (minor12 b) + Real.log (minor23 b) + Real.log (minor13 b)) / 2
    - (Real.log (b 0) + Real.log (b 1) + Real.log (b 2)) / 2 - energy θ b

/-- Stationary beliefs of the path. -/
def PathStationary (θ b : Six) : Prop := PathBelief b ∧ HasFDerivAt (bethePath θ) (0 : Six →L[ℝ] ℝ) b

/-- Stationary beliefs of the triangle. -/
def TriangleStationary (θ b : Six) : Prop := TriangleBelief b ∧ HasFDerivAt (betheTriangle θ) (0 : Six →L[ℝ] ℝ) b

/-! ### The gradients -/

/-- The linear form with the coefficients `g`. -/
noncomputable def form6 (g : Six) : Six →L[ℝ] ℝ := ∑ i, g i • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 6 => ℝ) i

theorem form6_apply (g x : Six) : form6 g x = g 0 * x 0 + g 1 * x 1 + g 2 * x 2 + g 3 * x 3 + g 4 * x 4 + g 5 * x 5 := by
  simp [form6, Fin.sum_univ_six]

theorem form6_eq_zero_iff (g : Six) : form6 g = 0 ↔ g = 0 := by
  constructor
  · intro h
    funext i
    have := congrArg (fun L : Six →L[ℝ] ℝ => L (Pi.single i 1)) h
    rw [form6_apply] at this
    fin_cases i <;> simpa using this
  · rintro rfl
    ext x
    simp [form6_apply]

theorem hasFDerivAt_coord (i : Fin 6) (b : Six) : HasFDerivAt (fun b : Six => b i) (form6 (Pi.single i 1)) b := by
  have h := (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 6 => ℝ) i).hasFDerivAt (x := b)
  refine h.congr_fderiv ?_
  ext x
  rw [form6_apply]
  fin_cases i <;> simp

theorem form6_combination (g₁ g₂ g₃ x : Six) (a c₁ c₂ c₃ : ℝ) :
    form6 (a • (c₁ • g₁ + c₂ • g₂ - c₃ • g₃)) x = a * (c₁ * form6 g₁ x + c₂ * form6 g₂ x - c₃ * form6 g₃ x) := by
  simp only [form6_apply, Pi.smul_apply, Pi.add_apply, Pi.sub_apply, smul_eq_mul]; ring

theorem hasFDerivAt_energy (θ b : Six) : HasFDerivAt (energy θ) (form6 ![θ 0 / 2, θ 1 / 2, θ 2 / 2, θ 3, θ 4, θ 5]) b := by
  have h := fun i => hasFDerivAt_coord i b
  have := ((((h 0).const_mul (θ 0)).add ((h 1).const_mul (θ 1))).add ((h 2).const_mul (θ 2))).mul_const (2⁻¹ : ℝ) |>.add
    ((((h 3).const_mul (θ 3)).add ((h 4).const_mul (θ 4))).add ((h 5).const_mul (θ 5)))
  refine (this.congr_fderiv ?_).congr_of_eventuallyEq (Eventually.of_forall fun x => ?_)
  · ext x; simp [form6_apply]; ring
  · simp [energy]; ring

/-- The derivative of `log (b i * b j - b k ^ 2)`. -/
theorem hasFDerivAt_log_minor (i j k : Fin 6) {b : Six} (h : 0 < b i * b j - b k ^ 2) :
    HasFDerivAt (fun b : Six => Real.log (b i * b j - b k ^ 2))
      (form6 ((b i * b j - b k ^ 2)⁻¹ • (b j • Pi.single i 1 + b i • Pi.single j 1 - (2 * b k) • Pi.single k 1))) b := by
  have := (((hasFDerivAt_coord i b).mul (hasFDerivAt_coord j b)).sub ((hasFDerivAt_coord k b).pow 2)).log h.ne'
  refine this.congr_fderiv ?_
  ext x
  rw [form6_combination]
  simp only [_root_.smul_apply, _root_.add_apply, _root_.sub_apply, Pi.sub_apply, Pi.mul_apply, smul_eq_mul, nsmul_eq_mul]
  push_cast; ring

theorem hasFDerivAt_log_coord (i : Fin 6) {b : Six} (h : 0 < b i) :
    HasFDerivAt (fun b : Six => Real.log (b i)) (form6 ((b i)⁻¹ • Pi.single i 1)) b := by
  refine ((hasFDerivAt_coord i b).log h.ne').congr_fderiv ?_
  ext x
  simp [form6, Pi.single_apply]

/-- The gradient of the Bethe functional of the path. -/
noncomputable def pathGrad (θ b : Six) : Six :=
  ![(b 1 / minor12 b - θ 0) / 2, (b 0 / minor12 b + b 2 / minor23 b - (b 1)⁻¹ - θ 1) / 2, (b 1 / minor23 b - θ 2) / 2,
    -(b 3 / minor12 b) - θ 3, -(b 4 / minor23 b) - θ 4, -θ 5]

theorem hasFDerivAt_bethePath (θ : Six) {b : Six} (h : PathBelief b) : HasFDerivAt (bethePath θ) (form6 (pathGrad θ b)) b := by
  have h1 := hasFDerivAt_log_minor 0 1 3 h.edge12
  have h2 := hasFDerivAt_log_minor 1 2 4 h.edge23
  have h3 := hasFDerivAt_log_coord 1 h.pos1
  have := ((((h1.add h2).mul_const (2⁻¹ : ℝ)).const_add (3 / 2 * (Real.log (2 * Real.pi) + 1))).sub (h3.mul_const (2⁻¹ : ℝ))).sub
    (hasFDerivAt_energy θ b)
  refine (this.congr_fderiv ?_).congr_of_eventuallyEq (Eventually.of_forall fun x => ?_)
  · ext x; simp [form6_apply, pathGrad, minor12, minor23]; ring
  · simp [bethePath, minor12, minor23]; ring

/-- The gradient of the Bethe functional of the triangle. -/
noncomputable def triangleGrad (θ b : Six) : Six :=
  ![(b 1 / minor12 b + b 2 / minor13 b - (b 0)⁻¹ - θ 0) / 2, (b 0 / minor12 b + b 2 / minor23 b - (b 1)⁻¹ - θ 1) / 2,
    (b 1 / minor23 b + b 0 / minor13 b - (b 2)⁻¹ - θ 2) / 2, -(b 3 / minor12 b) - θ 3, -(b 4 / minor23 b) - θ 4, -(b 5 / minor13 b) - θ 5]

theorem hasFDerivAt_betheTriangle (θ : Six) {b : Six} (h : TriangleBelief b) :
    HasFDerivAt (betheTriangle θ) (form6 (triangleGrad θ b)) b := by
  have h1 := hasFDerivAt_log_minor 0 1 3 h.edge12
  have h2 := hasFDerivAt_log_minor 1 2 4 h.edge23
  have h3 := hasFDerivAt_log_minor 0 2 5 h.edge13
  have g0 := hasFDerivAt_log_coord 0 h.pos0
  have g1 := hasFDerivAt_log_coord 1 h.pos1
  have g2 := hasFDerivAt_log_coord 2 h.pos2
  have := (((((h1.add h2).add h3).mul_const (2⁻¹ : ℝ)).const_add (3 / 2 * (Real.log (2 * Real.pi) + 1))).sub
    (((g0.add g1).add g2).mul_const (2⁻¹ : ℝ))).sub (hasFDerivAt_energy θ b)
  refine (this.congr_fderiv ?_).congr_of_eventuallyEq (Eventually.of_forall fun x => ?_)
  · ext x; simp [form6_apply, triangleGrad, minor12, minor23, minor13]; ring
  · simp [betheTriangle, minor12, minor23, minor13]; ring

theorem pathStationary_iff_grad {θ b : Six} : PathStationary θ b ↔ PathBelief b ∧ pathGrad θ b = 0 := by
  refine and_congr_right fun h => ?_
  rw [← form6_eq_zero_iff]
  exact ⟨fun h' => (hasFDerivAt_bethePath θ h).unique h', fun h' => h' ▸ hasFDerivAt_bethePath θ h⟩

theorem triangleStationary_iff_grad {θ b : Six} : TriangleStationary θ b ↔ TriangleBelief b ∧ triangleGrad θ b = 0 := by
  refine and_congr_right fun h => ?_
  rw [← form6_eq_zero_iff]
  exact ⟨fun h' => (hasFDerivAt_betheTriangle θ h).unique h', fun h' => h' ▸ hasFDerivAt_betheTriangle θ h⟩

theorem six_eq_zero_iff (g : Six) : g = 0 ↔ g 0 = 0 ∧ g 1 = 0 ∧ g 2 = 0 ∧ g 3 = 0 ∧ g 4 = 0 ∧ g 5 = 0 := by
  constructor
  · rintro rfl; simp
  · rintro ⟨h0, h1, h2, h3, h4, h5⟩
    funext i; fin_cases i <;> assumption

/-! ### The path is exact -/

theorem inv6_pathMoments {b : Six} (h : PathBelief b) : inv6 (pathMoments b) =
    ![b 1 / minor12 b, b 0 / minor12 b + b 2 / minor23 b - (b 1)⁻¹, b 1 / minor23 b, -(b 3 / minor12 b), -(b 4 / minor23 b), 0] := by
  have h1 := h.pos1.ne'
  have h2 := h.edge12.ne'
  have h3 := h.edge23.ne'
  have e12 : minor12 (pathMoments b) = minor12 b := rfl
  have e23 : minor23 (pathMoments b) = minor23 b := rfl
  have e13 : minor13 (pathMoments b) = b 0 * b 2 - (b 3 * b 4 / b 1) ^ 2 := rfl
  have p0 : pathMoments b 0 = b 0 := rfl
  have p1 : pathMoments b 1 = b 1 := rfl
  have p2 : pathMoments b 2 = b 2 := rfl
  have p3 : pathMoments b 3 = b 3 := rfl
  have p4 : pathMoments b 4 = b 4 := rfl
  have p5 : pathMoments b 5 = b 3 * b 4 / b 1 := rfl
  rw [inv6, det_pathMoments h1, e12, e23, e13, p0, p1, p2, p3, p4, p5]
  have a0 : minor23 b / (minor12 b * minor23 b / b 1) = b 1 / minor12 b := by field_simp
  have a2 : minor12 b / (minor12 b * minor23 b / b 1) = b 1 / minor23 b := by field_simp
  have a5 : (b 3 * b 4 - b 1 * (b 3 * b 4 / b 1)) / (minor12 b * minor23 b / b 1) = 0 := by
    rw [mul_div_cancel₀ _ h1, sub_self, zero_div]
  have a1 : (b 0 * b 2 - (b 3 * b 4 / b 1) ^ 2) / (minor12 b * minor23 b / b 1) = b 0 / minor12 b + b 2 / minor23 b - (b 1)⁻¹ := by
    field_simp; simp only [minor12, minor23]; ring
  have a3 : (b 4 * (b 3 * b 4 / b 1) - b 3 * b 2) / (minor12 b * minor23 b / b 1) = -(b 3 / minor12 b) := by
    field_simp; simp only [minor23]; ring
  have a4 : (b 3 * (b 3 * b 4 / b 1) - b 0 * b 4) / (minor12 b * minor23 b / b 1) = -(b 4 / minor23 b) := by
    field_simp; simp only [minor12]; ring
  rw [a0, a1, a2, a3, a4, a5]

/-- **Stationary beliefs of the path**: exactly those whose path precision is `θ`. -/
theorem path_stationary_iff {θ b : Six} : PathStationary θ b ↔ PathBelief b ∧ θ = inv6 (pathMoments b) := by
  rw [pathStationary_iff_grad]
  refine and_congr_right fun h => ?_
  rw [inv6_pathMoments h, ← sub_eq_zero (a := θ), six_eq_zero_iff, six_eq_zero_iff]
  simp only [pathGrad, Pi.sub_apply, Matrix.cons_val]
  constructor <;> rintro ⟨h0, h1, h2, h3, h4, h5⟩ <;> refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> linarith

theorem posDef_pathMoments' {b : Six} (h : PathBelief b) : (symMat (pathMoments b)).PosDef := by
  refine posDef_symMat _ h.pos0 h.edge12 ?_
  rw [det_pathMoments h.pos1.ne']
  exact div_pos (mul_pos h.edge12 h.edge23) h.pos1

/-- **On the path the Bethe value is the exact `log Z`.** -/
theorem bethePath_eq_logZ {θ b : Six} (h : PathStationary θ b) : bethePath θ b = logZ θ := by
  obtain ⟨hb, rfl⟩ := path_stationary_iff.mp h
  have hP := posDef_pathMoments' hb
  have h1 := (nll_ge hP (posDef_inv6 hP)).2.mpr (inv6_mul hP.det_pos.ne')
  have h2 : energy (inv6 (pathMoments b)) (pathMoments b) = energy (inv6 (pathMoments b)) b := by
    have h5 : inv6 (pathMoments b) 5 = 0 := inv6_pathMoments_mem hb.pos1.ne'
    generalize inv6 (pathMoments b) = θ at h5
    simp [energy, pathMoments, h5]
  have h3 : energy (inv6 (pathMoments b)) (pathMoments b) = 3 / 2 := by
    rw [energy_eq_trace, inv6_mul hP.det_pos.ne', trace_one]; simp
  rw [nll, h3, det_pathMoments hb.pos1.ne', Real.log_div (mul_pos hb.edge12 hb.edge23).ne' hb.pos1.ne',
    Real.log_mul hb.edge12.ne' hb.edge23.ne'] at h1
  rw [bethePath, ← h2, h3]
  linarith

/-! ### The triangle: an equation for the node variances -/

/-- `h(y) = (√(1 + 4y) - 1) / 2`, the root of `h (1 + h) = y`. -/
noncomputable def halfRoot (y : ℝ) : ℝ := (√(1 + 4 * y) - 1) / 2

theorem halfRoot_nonneg {y : ℝ} (h : 0 ≤ y) : 0 ≤ halfRoot y := by
  have : (1 : ℝ) ≤ √(1 + 4 * y) := Real.one_le_sqrt.mpr (by linarith)
  unfold halfRoot; linarith

theorem halfRoot_mul {y : ℝ} (h : 0 ≤ y) : halfRoot y * (1 + halfRoot y) = y := by
  have := Real.sq_sqrt (show (0 : ℝ) ≤ 1 + 4 * y by linarith)
  unfold halfRoot; nlinarith

theorem halfRoot_eq {g : ℝ} (h : 0 ≤ g) : halfRoot (g * (1 + g)) = g := by
  rw [halfRoot, show 1 + 4 * (g * (1 + g)) = (1 + 2 * g) ^ 2 by ring, Real.sqrt_sq (by linarith)]; ring

theorem halfRoot_mono : Monotone halfRoot := fun x y h => by
  have := Real.sqrt_le_sqrt (show 1 + 4 * x ≤ 1 + 4 * y by linarith)
  unfold halfRoot; linarith

theorem continuous_halfRoot : Continuous halfRoot := by unfold halfRoot; fun_prop

/-- Scaling both variances by `k > 1` scales `1 + 2 h` by less than `k`. -/
theorem halfRoot_scale {k y : ℝ} (hk : 1 < k) (hy : 0 ≤ y) : 1 + 2 * halfRoot (k ^ 2 * y) < k * (1 + 2 * halfRoot y) := by
  have h1 : 1 + 2 * halfRoot (k ^ 2 * y) = √(1 + 4 * (k ^ 2 * y)) := by unfold halfRoot; ring
  have h2 : k * (1 + 2 * halfRoot y) = √(k ^ 2 * (1 + 4 * y)) := by
    rw [Real.sqrt_mul (by positivity), Real.sqrt_sq (by linarith)]; unfold halfRoot; ring
  rw [h1, h2]
  exact Real.sqrt_lt_sqrt (by positivity) (by nlinarith)

/-- The covariance of an edge with coupling `j` between nodes of variance `v` and `w`. -/
noncomputable def edgeCov (j v w : ℝ) : ℝ := -(j * (v * w)) / (1 + halfRoot (j ^ 2 * (v * w)))

theorem edgeCov_mul {j v w : ℝ} (hv : 0 < v) (hw : 0 < w) :
    0 < 1 + halfRoot (j ^ 2 * (v * w)) ∧ edgeCov j v w * (1 + halfRoot (j ^ 2 * (v * w))) = -(j * (v * w)) ∧
      v * w - edgeCov j v w ^ 2 = v * w / (1 + halfRoot (j ^ 2 * (v * w))) := by
  have hy : 0 ≤ j ^ 2 * (v * w) := by positivity
  have h1 := halfRoot_mul hy
  have h2 : (0 : ℝ) < 1 + halfRoot (j ^ 2 * (v * w)) := by linarith [halfRoot_nonneg hy]
  have hc : edgeCov j v w * (1 + halfRoot (j ^ 2 * (v * w))) = -(j * (v * w)) := div_mul_cancel₀ _ h2.ne'
  refine ⟨h2, hc, ?_⟩
  generalize halfRoot (j ^ 2 * (v * w)) = g at h1 h2 hc ⊢
  generalize edgeCov j v w = c at hc ⊢
  rw [eq_div_iff h2.ne']
  refine mul_right_cancel₀ h2.ne' ?_
  linear_combination (v * w) * h1 - (c * (1 + g) - j * (v * w)) * hc

/-- One edge: its stationarity determines the covariance. -/
theorem edge_iff {j v w c : ℝ} (hv : 0 < v) (hw : 0 < w) :
    (0 < v * w - c ^ 2 ∧ -(c / (v * w - c ^ 2)) - j = 0) ↔ c = edgeCov j v w := by
  have hvw := mul_pos hv hw
  constructor
  · rintro ⟨hm, h⟩
    have hj : j = -(c / (v * w - c ^ 2)) := by linarith
    have hg : j ^ 2 * (v * w) = c ^ 2 / (v * w - c ^ 2) * (1 + c ^ 2 / (v * w - c ^ 2)) := by
      rw [hj]; field_simp; ring
    rw [edgeCov, hg, halfRoot_eq (by positivity), hj]
    field_simp; ring
  · rintro rfl
    obtain ⟨h2, hc, hm⟩ := edgeCov_mul (j := j) hv hw
    rw [hm, div_div_eq_mul_div, hc]
    refine ⟨div_pos hvw h2, ?_⟩
    field_simp; ring

theorem edge_ratio {j v w : ℝ} (hv : 0 < v) (hw : 0 < w) :
    w / (v * w - edgeCov j v w ^ 2) = (1 + halfRoot (j ^ 2 * (v * w))) / v := by
  obtain ⟨h2, -, hm⟩ := edgeCov_mul (j := j) hv hw
  rw [hm]; field_simp

/-- What the two edges of each node add. -/
noncomputable def nodeSum (θ : Six) (v : Fin 3 → ℝ) : Fin 3 → ℝ :=
  ![1 + halfRoot (θ 3 ^ 2 * (v 0 * v 1)) + halfRoot (θ 5 ^ 2 * (v 0 * v 2)),
    1 + halfRoot (θ 3 ^ 2 * (v 0 * v 1)) + halfRoot (θ 4 ^ 2 * (v 1 * v 2)),
    1 + halfRoot (θ 4 ^ 2 * (v 1 * v 2)) + halfRoot (θ 5 ^ 2 * (v 0 * v 2))]

/-- The diagonal of the precision matrix. -/
def diag3 (θ : Six) : Fin 3 → ℝ := ![θ 0, θ 1, θ 2]

/-- **The equation of the node variances** on the triangle. -/
def NodeEq (θ : Six) (v : Fin 3 → ℝ) : Prop := (∀ i, 0 < v i) ∧ ∀ i, diag3 θ i * v i = nodeSum θ v i

/-- The beliefs with the node variances `v`. -/
noncomputable def beliefOf (θ : Six) (v : Fin 3 → ℝ) : Six :=
  ![v 0, v 1, v 2, edgeCov (θ 3) (v 0) (v 1), edgeCov (θ 4) (v 1) (v 2), edgeCov (θ 5) (v 0) (v 2)]

/-- **Stationary beliefs of the triangle** are the solutions of `NodeEq`. -/
theorem triangle_stationary_iff {θ b : Six} : TriangleStationary θ b ↔ NodeEq θ ![b 0, b 1, b 2] ∧ b = beliefOf θ ![b 0, b 1, b 2] := by
  have key : 0 < b 0 → 0 < b 1 → 0 < b 2 → b 3 = edgeCov (θ 3) (b 0) (b 1) → b 4 = edgeCov (θ 4) (b 1) (b 2) → b 5 = edgeCov (θ 5) (b 0) (b 2) →
      ((b 1 / minor12 b + b 2 / minor13 b - (b 0)⁻¹ - θ 0) / 2 = 0 ↔ θ 0 * b 0 = nodeSum θ ![b 0, b 1, b 2] 0) ∧
      ((b 0 / minor12 b + b 2 / minor23 b - (b 1)⁻¹ - θ 1) / 2 = 0 ↔ θ 1 * b 1 = nodeSum θ ![b 0, b 1, b 2] 1) ∧
      ((b 1 / minor23 b + b 0 / minor13 b - (b 2)⁻¹ - θ 2) / 2 = 0 ↔ θ 2 * b 2 = nodeSum θ ![b 0, b 1, b 2] 2) := by
    intro p0 p1 p2 e3 e4 e5
    have r1 := edge_ratio (j := θ 3) p0 p1
    have r2 := edge_ratio (j := θ 3) p1 p0
    have r3 := edge_ratio (j := θ 4) p1 p2
    have r4 := edge_ratio (j := θ 4) p2 p1
    have r5 := edge_ratio (j := θ 5) p0 p2
    have r6 := edge_ratio (j := θ 5) p2 p0
    have sym : ∀ j v w : ℝ, edgeCov j v w = edgeCov j w v := fun j v w => by rw [edgeCov, edgeCov, mul_comm v w]
    rw [sym, mul_comm (b 1) (b 0), ← e3] at r2
    rw [sym, mul_comm (b 2) (b 1), ← e4] at r4
    rw [sym, mul_comm (b 2) (b 0), ← e5] at r6
    rw [← e3] at r1
    rw [← e4] at r3
    rw [← e5] at r5
    refine ⟨?_, ?_, ?_⟩
    · rw [minor12, minor13, r1, r5]
      change _ ↔ θ 0 * b 0 = 1 + halfRoot (θ 3 ^ 2 * (b 0 * b 1)) + halfRoot (θ 5 ^ 2 * (b 0 * b 2))
      field_simp; constructor <;> intro h <;> linarith
    · rw [minor12, minor23, r2, r3]
      change _ ↔ θ 1 * b 1 = 1 + halfRoot (θ 3 ^ 2 * (b 0 * b 1)) + halfRoot (θ 4 ^ 2 * (b 1 * b 2))
      field_simp; constructor <;> intro h <;> linarith
    · rw [minor23, minor13, r4, r6]
      change _ ↔ θ 2 * b 2 = 1 + halfRoot (θ 4 ^ 2 * (b 1 * b 2)) + halfRoot (θ 5 ^ 2 * (b 0 * b 2))
      field_simp; constructor <;> intro h <;> linarith
  rw [triangleStationary_iff_grad, six_eq_zero_iff]
  constructor
  · rintro ⟨hb, g0, g1, g2, g3, g4, g5⟩
    have e3 := (edge_iff hb.pos0 hb.pos1).mp ⟨hb.edge12, g3⟩
    have e4 := (edge_iff hb.pos1 hb.pos2).mp ⟨hb.edge23, g4⟩
    have e5 := (edge_iff hb.pos0 hb.pos2).mp ⟨hb.edge13, g5⟩
    obtain ⟨k0, k1, k2⟩ := key hb.pos0 hb.pos1 hb.pos2 e3 e4 e5
    refine ⟨⟨fun i => ?_, fun i => ?_⟩, funext fun i => ?_⟩
    · fin_cases i
      exacts [hb.pos0, hb.pos1, hb.pos2]
    · fin_cases i
      exacts [k0.mp g0, k1.mp g1, k2.mp g2]
    · fin_cases i
      exacts [rfl, rfl, rfl, e3, e4, e5]
  · rintro ⟨⟨hp, hn⟩, hb⟩
    have p0 : 0 < b 0 := hp 0
    have p1 : 0 < b 1 := hp 1
    have p2 : 0 < b 2 := hp 2
    have e3 : b 3 = edgeCov (θ 3) (b 0) (b 1) := congrFun hb 3
    have e4 : b 4 = edgeCov (θ 4) (b 1) (b 2) := congrFun hb 4
    have e5 : b 5 = edgeCov (θ 5) (b 0) (b 2) := congrFun hb 5
    obtain ⟨m3, g3⟩ := (edge_iff p0 p1).mpr e3
    obtain ⟨m4, g4⟩ := (edge_iff p1 p2).mpr e4
    obtain ⟨m5, g5⟩ := (edge_iff p0 p2).mpr e5
    obtain ⟨k0, k1, k2⟩ := key p0 p1 p2 e3 e4 e5
    exact ⟨⟨⟨p0, p1, p2, m3, m4⟩, m5⟩, k0.mpr (hn 0), k1.mpr (hn 1), k2.mpr (hn 2), g3, g4, g5⟩

theorem NodeEq.stationary {θ : Six} {v : Fin 3 → ℝ} (h : NodeEq θ v) : TriangleStationary θ (beliefOf θ v) := by
  have : (![beliefOf θ v 0, beliefOf θ v 1, beliefOf θ v 2] : Fin 3 → ℝ) = v := by
    funext i; fin_cases i <;> rfl
  rw [triangle_stationary_iff, this]
  exact ⟨h, rfl⟩

/-! ### Uniqueness and persistence -/

theorem nodeSum_mono (θ : Six) {v w : Fin 3 → ℝ} (hv : ∀ i, 0 ≤ v i) (h : v ≤ w) : nodeSum θ v ≤ nodeSum θ w := by
  have e : ∀ (j : ℝ) (a b : Fin 3), halfRoot (j ^ 2 * (v a * v b)) ≤ halfRoot (j ^ 2 * (w a * w b)) := fun j a b =>
    halfRoot_mono (mul_le_mul_of_nonneg_left (mul_le_mul (h a) (h b) (hv b) ((hv a).trans (h a))) (sq_nonneg j))
  have a1 := e (θ 3) 0 1
  have a2 := e (θ 4) 1 2
  have a3 := e (θ 5) 0 2
  intro i
  fin_cases i <;> simp [nodeSum] <;> linarith

/-- Scaling the variances by `k > 1` scales the right side by less than `k`: every node of a triangle has two edges. -/
theorem nodeSum_scale (θ : Six) {v : Fin 3 → ℝ} (hv : ∀ i, 0 ≤ v i) {k : ℝ} (hk : 1 < k) (i : Fin 3) :
    nodeSum θ (k • v) i < k * nodeSum θ v i := by
  have e : ∀ (j : ℝ) (a b : Fin 3), 1 + 2 * halfRoot (j ^ 2 * ((k • v) a * (k • v) b)) < k * (1 + 2 * halfRoot (j ^ 2 * (v a * v b))) :=
    fun j a b => by
      have := halfRoot_scale hk (y := j ^ 2 * (v a * v b)) (mul_nonneg (sq_nonneg j) (mul_nonneg (hv a) (hv b)))
      rwa [show k ^ 2 * (j ^ 2 * (v a * v b)) = j ^ 2 * ((k • v) a * (k • v) b) by simp only [Pi.smul_apply, smul_eq_mul]; ring] at this
  have a1 := e (θ 3) 0 1
  have a2 := e (θ 4) 1 2
  have a3 := e (θ 5) 0 2
  fin_cases i <;> simp only [nodeSum, Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk, Matrix.cons_val] <;> linarith

theorem nodeEq_le {θ : Six} {v w : Fin 3 → ℝ} (hv : NodeEq θ v) (hw : NodeEq θ w) : v ≤ w := by
  obtain ⟨i, -, hi⟩ := Finset.exists_max_image univ (fun i => v i / w i) univ_nonempty
  by_contra hne
  have hk : 1 < v i / w i := by
    by_contra hle
    refine hne fun j => ?_
    have := (hi j (mem_univ j)).trans (not_lt.mp hle)
    exact (div_le_one (hw.1 j)).mp this
  have h1 : v ≤ (v i / w i) • w := fun j => by
    have := hi j (mem_univ j)
    rw [div_le_iff₀ (hw.1 j)] at this
    exact this
  have h2 := (nodeSum_mono θ (fun j => (hv.1 j).le) h1 i).trans_lt (nodeSum_scale θ (fun j => (hw.1 j).le) hk i)
  rw [← hv.2 i, ← hw.2 i] at h2
  have h3 : v i / w i * (diag3 θ i * w i) = diag3 θ i * v i := by have := (hw.1 i).ne'; field_simp
  linarith

/-- **The triangle has at most one stationary point.** -/
theorem nodeEq_unique {θ : Six} {v w : Fin 3 → ℝ} (hv : NodeEq θ v) (hw : NodeEq θ w) : v = w :=
  le_antisymm (nodeEq_le hv hw) (nodeEq_le hw hv)

/-- Between a lower and an upper solution there is a solution. -/
theorem exists_nodeEq {θ : Six} {l u : Fin 3 → ℝ} (hl : ∀ i, 0 < l i) (hlu : l ≤ u) (hd : ∀ i, 0 < diag3 θ i)
    (h1 : ∀ i, diag3 θ i * l i ≤ nodeSum θ l i) (h2 : ∀ i, nodeSum θ u i ≤ diag3 θ i * u i) :
    ∃ v, l ≤ v ∧ v ≤ u ∧ NodeEq θ v := by
  haveI : Fact (l ≤ u) := ⟨hlu⟩
  have mono : ∀ v w : Fin 3 → ℝ, l ≤ v → v ≤ w → ∀ i, nodeSum θ v i / diag3 θ i ≤ nodeSum θ w i / diag3 θ i := fun v w hv hvw i =>
    div_le_div_of_nonneg_right (nodeSum_mono θ (fun j => (hl j).le.trans (hv j)) hvw i) (hd i).le
  let T : Set.Icc l u →o Set.Icc l u :=
    { toFun := fun v => ⟨fun i => nodeSum θ v i / diag3 θ i,
        fun i => ((le_div_iff₀' (hd i)).mpr (h1 i)).trans (mono l v le_rfl v.2.1 i),
        fun i => (mono v u v.2.1 v.2.2 i).trans ((div_le_iff₀' (hd i)).mpr (h2 i))⟩
      monotone' := fun v w h => mono v w v.2.1 h }
  have hf : T (OrderHom.lfp T) = OrderHom.lfp T := OrderHom.map_lfp T
  refine ⟨(OrderHom.lfp T : Set.Icc l u).1, (OrderHom.lfp T).2.1, (OrderHom.lfp T).2.2, fun i => (hl i).trans_le ((OrderHom.lfp T).2.1 i), fun i => ?_⟩
  have : nodeSum θ (OrderHom.lfp T : Set.Icc l u) i / diag3 θ i = (OrderHom.lfp T : Set.Icc l u).1 i := congrFun (congrArg Subtype.val hf) i
  rw [← this, mul_div_cancel₀ _ (hd i).ne']

theorem continuous_nodeSum (v : Fin 3 → ℝ) (i : Fin 3) : Continuous fun θ : Six => nodeSum θ v i := by
  have := continuous_halfRoot
  fin_cases i <;> simp [nodeSum] <;> fun_prop

theorem continuous_diag3 (i : Fin 3) : Continuous fun θ : Six => diag3 θ i := by
  fin_cases i <;> simp [diag3] <;> fun_prop

/-- **A solution persists**: precisions near `θ₀` have one, within the factor `k` of the solution at `θ₀`. -/
theorem nodeEq_nearby {θ₀ : Six} {v₀ : Fin 3 → ℝ} (h : NodeEq θ₀ v₀) {k : ℝ} (hk : 1 < k) :
    ∀ᶠ θ in 𝓝 θ₀, ∃ v, k⁻¹ • v₀ ≤ v ∧ v ≤ k • v₀ ∧ NodeEq θ v := by
  have hk0 : 0 < k := by linarith
  have hd : ∀ i, 0 < diag3 θ₀ i := fun i => by
    refine pos_of_mul_pos_left (b := v₀ i) ?_ (h.1 i).le
    rw [h.2 i]
    have := fun (j : ℝ) (a b : Fin 3) => halfRoot_nonneg (mul_nonneg (sq_nonneg j) (mul_nonneg (h.1 a).le (h.1 b).le))
    have a1 := this (θ₀ 3) 0 1
    have a2 := this (θ₀ 4) 1 2
    have a3 := this (θ₀ 5) 0 2
    fin_cases i <;> simp [nodeSum] <;> linarith
  have hup : ∀ i, nodeSum θ₀ (k • v₀) i < diag3 θ₀ i * (k • v₀) i := fun i => by
    have := nodeSum_scale θ₀ (fun j => (h.1 j).le) hk i
    rw [← h.2 i] at this
    simpa [mul_left_comm] using this
  have hlo : ∀ i, diag3 θ₀ i * (k⁻¹ • v₀) i < nodeSum θ₀ (k⁻¹ • v₀) i := fun i => by
    have := nodeSum_scale θ₀ (v := k⁻¹ • v₀) (fun j => by have := (h.1 j).le; simp; positivity) hk i
    rw [smul_smul, mul_inv_cancel₀ hk0.ne', one_smul, ← h.2 i] at this
    have h2 : diag3 θ₀ i * (k⁻¹ • v₀) i = k⁻¹ * (diag3 θ₀ i * v₀ i) := by simp [mul_left_comm]
    rw [h2, inv_mul_lt_iff₀ hk0]
    exact this
  have e1 : ∀ᶠ θ in 𝓝 θ₀, ∀ i, 0 < diag3 θ i := eventually_all.mpr fun i =>
    (continuous_diag3 i).continuousAt.eventually (lt_mem_nhds (hd i))
  have e2 : ∀ᶠ θ in 𝓝 θ₀, ∀ i, nodeSum θ (k • v₀) i < diag3 θ i * (k • v₀) i := eventually_all.mpr fun i =>
    (continuous_nodeSum _ i).continuousAt.eventually_lt ((continuous_diag3 i).mul continuous_const).continuousAt (hup i)
  have e3 : ∀ᶠ θ in 𝓝 θ₀, ∀ i, diag3 θ i * (k⁻¹ • v₀) i < nodeSum θ (k⁻¹ • v₀) i := eventually_all.mpr fun i =>
    ((continuous_diag3 i).mul continuous_const).continuousAt.eventually_lt (continuous_nodeSum _ i).continuousAt (hlo i)
  filter_upwards [e1, e2, e3] with θ h1 h2 h3
  refine exists_nodeEq (fun i => ?_) (fun i => ?_) h1 (fun i => (h3 i).le) fun i => (h2 i).le
  · have := h.1 i; simp; positivity
  · have h4 : k⁻¹ ≤ k := (inv_le_one_of_one_le₀ hk.le).trans hk.le
    exact mul_le_mul_of_nonneg_right h4 (h.1 i).le

theorem continuousAt_betheTriangle (θ₀ : Six) {b₀ : Six} (hc : TriangleBelief b₀) :
    ContinuousAt (fun p : Six × Six => betheTriangle p.1 p.2) (θ₀, b₀) := by
  have l : ∀ i j k : Fin 6, 0 < b₀ i * b₀ j - b₀ k ^ 2 →
      ContinuousAt (fun p : Six × Six => Real.log (p.2 i * p.2 j - p.2 k ^ 2)) (θ₀, b₀) := fun i j k h =>
    ContinuousAt.log (show Continuous fun p : Six × Six => p.2 i * p.2 j - p.2 k ^ 2 by fun_prop).continuousAt h.ne'
  have m : ∀ i : Fin 6, 0 < b₀ i → ContinuousAt (fun p : Six × Six => Real.log (p.2 i)) (θ₀, b₀) := fun i h =>
    ContinuousAt.log (show Continuous fun p : Six × Six => p.2 i by fun_prop).continuousAt h.ne'
  have e : ContinuousAt (fun p : Six × Six => energy p.1 p.2) (θ₀, b₀) :=
    (show Continuous fun p : Six × Six => energy p.1 p.2 by unfold energy; fun_prop).continuousAt
  have h1 := ((l 0 1 3 hc.edge12).add (l 1 2 4 hc.edge23)).add (l 0 2 5 hc.edge13)
  have h2 := ((m 0 hc.pos0).add (m 1 hc.pos1)).add (m 2 hc.pos2)
  have h3 := (((h1.div_const 2).const_add (3 / 2 * (Real.log (2 * Real.pi) + 1))).sub (h2.div_const 2)).sub e
  exact h3

theorem continuousAt_edgeCov (θ₀ : Six) {v₀ : Fin 3 → ℝ} (h : ∀ i, 0 < v₀ i) (a : Fin 6) (i j : Fin 3) :
    ContinuousAt (fun p : Six × (Fin 3 → ℝ) => edgeCov (p.1 a) (p.2 i) (p.2 j)) (θ₀, v₀) := by
  have hh := continuous_halfRoot
  have c1 : ContinuousAt (fun p : Six × (Fin 3 → ℝ) => -(p.1 a * (p.2 i * p.2 j))) (θ₀, v₀) := by fun_prop
  have c2 : ContinuousAt (fun p : Six × (Fin 3 → ℝ) => 1 + halfRoot (p.1 a ^ 2 * (p.2 i * p.2 j))) (θ₀, v₀) := by fun_prop
  exact c1.div c2 (edgeCov_mul (h i) (h j)).1.ne'

theorem continuousAt_beliefOf (θ₀ : Six) {v₀ : Fin 3 → ℝ} (h : ∀ i, 0 < v₀ i) :
    ContinuousAt (fun p : Six × (Fin 3 → ℝ) => beliefOf p.1 p.2) (θ₀, v₀) := by
  have he := continuousAt_edgeCov θ₀ h
  have hv : ∀ i : Fin 3, ContinuousAt (fun p : Six × (Fin 3 → ℝ) => p.2 i) (θ₀, v₀) := fun i => by fun_prop
  refine continuousAt_pi.mpr fun i => ?_
  fin_cases i
  exacts [hv 0, hv 1, hv 2, he 3 0 1, he 4 1 2, he 5 0 2]

theorem continuousAt_value {θ₀ : Six} {v₀ : Fin 3 → ℝ} (h : NodeEq θ₀ v₀) :
    ContinuousAt (fun p : Six × (Fin 3 → ℝ) => betheTriangle p.1 (beliefOf p.1 p.2)) (θ₀, v₀) :=
  ContinuousAt.comp (g := fun p : Six × Six => betheTriangle p.1 p.2) (f := fun p : Six × (Fin 3 → ℝ) => (p.1, beliefOf p.1 p.2))
    (continuousAt_betheTriangle θ₀ h.stationary.1) (continuousAt_fst.prodMk (continuousAt_beliefOf θ₀ h.1))

/-- **The stationary value of the triangle is continuous**: near `θ₀` there is a stationary point, and the value at every stationary point is close. -/
theorem triangle_value_nearby {θ₀ b₀ : Six} (h : TriangleStationary θ₀ b₀) {δ : ℝ} (hδ : 0 < δ) :
    ∀ᶠ θ in 𝓝 θ₀, (∃ b, TriangleStationary θ b) ∧ ∀ b, TriangleStationary θ b → |betheTriangle θ b - betheTriangle θ₀ b₀| < δ := by
  obtain ⟨hn, hb⟩ := triangle_stationary_iff.mp h
  set v₀ : Fin 3 → ℝ := ![b₀ 0, b₀ 1, b₀ 2] with hv₀
  have hc := Metric.continuousAt_iff.mp (continuousAt_value hn) δ hδ
  obtain ⟨r, hr, hc⟩ := hc
  have hlim : Tendsto (fun k : ℝ => (k⁻¹ • v₀, k • v₀)) (𝓝[>] 1) (𝓝 (v₀, v₀)) := by
    have h1 : ContinuousAt (fun k : ℝ => (k⁻¹ • v₀, k • v₀)) 1 :=
      ((continuousAt_inv₀ one_ne_zero).smul continuousAt_const).prodMk (continuousAt_id.smul continuousAt_const)
    have h2 := h1.tendsto
    simp only [inv_one, one_smul] at h2
    exact h2.mono_left nhdsWithin_le_nhds
  have hball : ∀ᶠ k : ℝ in 𝓝[>] 1, k⁻¹ • v₀ ∈ Metric.ball v₀ r ∧ k • v₀ ∈ Metric.ball v₀ r :=
    hlim.eventually (prod_mem_nhds (Metric.ball_mem_nhds _ hr) (Metric.ball_mem_nhds _ hr))
  obtain ⟨k, ⟨hk1, hk2⟩, hk⟩ := (hball.and self_mem_nhdsWithin).exists
  filter_upwards [nodeEq_nearby hn hk, Metric.ball_mem_nhds θ₀ hr] with θ hθ hθr
  obtain ⟨v, hl, hu, hv⟩ := hθ
  refine ⟨⟨_, hv.stationary⟩, fun b hbs => ?_⟩
  obtain ⟨hn', hb'⟩ := triangle_stationary_iff.mp hbs
  rw [hb', nodeEq_unique hn' hv, hb]
  have hvr : dist v v₀ < r := by
    refine (dist_pi_lt_iff hr).mpr fun i => ?_
    have a1 := (dist_le_pi_dist (k⁻¹ • v₀) v₀ i).trans_lt hk1
    have a2 := (dist_le_pi_dist (k • v₀) v₀ i).trans_lt hk2
    have := hl i
    have := hu i
    rw [Real.dist_eq, abs_lt] at a1 a2 ⊢
    constructor <;> linarith [a1.1, a2.2]
  have := hc (show dist (θ, v) (θ₀, v₀) < r from max_lt hθr hvr)
  simpa [Real.dist_eq] using this

end Lenticulum
