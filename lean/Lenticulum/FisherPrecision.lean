import Lenticulum.FisherLoopy
import Lenticulum.GaussianMoments
import Mathlib.Analysis.Calculus.Deriv.Polynomial

/-!
# The Fisher metric for parameters in the precisions

`vault/Research Questions/RQ-005 A Chain Rule for the Fisher Metric on Factor Graphs.md`, after `FisherLoopy.lean`. The precision `W` of the residuals and their offsets `f` both depend on the parameters. `H x` is observed.

* `gaussian_fisher`: the metric of a Gaussian whose mean and precision depend on the parameters, from the definition as the mean of a product of scores.
* `spread`: the covariance of the residuals that the observation can see, `A (Σ - C) Aᵀ`. `model_fisher`: the metric is a quadratic part `½ tr (Q W'ₐ Q W'ᵦ)` with `Q = spread`, plus the metric of the offsets.
* `spread_column`: each column of `spread` is the metric of the offsets times a vector, so `loopy_spread`: two runs of propagation give it exactly, with any number of loops.
* `local_le`: the trace term of the metric that each factor would have alone is never smaller. For the whole metric this is false in general, because of the term with the mean residuals. `loop_spread`: one loop of differences.
-/

open Matrix MeasureTheory ProbabilityTheory Filter Topology

namespace Lenticulum.FisherPrecision

open FisherGaussian FisherTree GaussianMoments

variable {V R O K : Type*} [Fintype V] [DecidableEq V] [Fintype R] [DecidableEq R] [Fintype O] [DecidableEq O] [DecidableEq K]

/-! ### Derivatives of matrices, entry by entry -/

/-- `M'` is the derivative of `M` at `t`, entry by entry. -/
def Der {n k : Type*} (M : ℝ → Matrix n k ℝ) (M' : Matrix n k ℝ) (t : ℝ) : Prop := ∀ i j, HasDerivAt (fun x => M x i j) (M' i j) t

section Der

variable {n k l : Type*} [Fintype k] {t : ℝ}

omit [Fintype k] in
theorem Der.const (M : Matrix n k ℝ) : Der (fun _ => M) 0 t := fun _ _ => hasDerivAt_const _ _

theorem Der.mul {M : ℝ → Matrix n k ℝ} {N : ℝ → Matrix k l ℝ} {M' N'} (h1 : Der M M' t) (h2 : Der N N' t) : Der (fun x => M x * N x) (M' * N t + M t * N') t := fun i j => by
  simp only [Matrix.mul_apply, Matrix.add_apply, ← Finset.sum_add_distrib]
  exact HasDerivAt.fun_sum fun a _ => (h1 i a).fun_mul (h2 a j)

theorem Der.mulVec {M : ℝ → Matrix n k ℝ} {v : ℝ → k → ℝ} {M'} {v' : k → ℝ} (h1 : Der M M' t) (h2 : ∀ i, HasDerivAt (fun x => v x i) (v' i) t) (i : n) :
    HasDerivAt (fun x => (M x *ᵥ v x) i) ((M' *ᵥ v t + M t *ᵥ v') i) t := by
  simp only [Matrix.mulVec, dotProduct, Pi.add_apply, ← Finset.sum_add_distrib]
  exact HasDerivAt.fun_sum fun a _ => (h1 i a).fun_mul (h2 a)

variable [DecidableEq k]

theorem differentiable_det : Differentiable ℝ fun M : k → k → ℝ => (Matrix.of M).det := by
  simp only [Matrix.det_apply, Units.smul_def, zsmul_eq_mul, Matrix.of_apply]
  fun_prop

omit [DecidableEq k] in
theorem Der.pi {M : ℝ → Matrix k k ℝ} {M'} (h : Der M M' t) : HasDerivAt (fun x => (fun i j => M x i j : k → k → ℝ)) (fun i j => M' i j) t := hasDerivAt_pi.2 fun i => hasDerivAt_pi.2 fun j => h i j

/-- The derivative of an inverse. -/
theorem Der.inv {M : ℝ → Matrix k k ℝ} {M'} (h : Der M M' t) (h0 : IsUnit (M t).det) : Der (fun x => (M x)⁻¹) (-((M t)⁻¹ * M' * (M t)⁻¹)) t := by
  have hdet : HasDerivAt (fun x => (M x).det) _ t :=
    HasFDerivAt.comp_hasDerivAt t (l := fun N : k → k → ℝ => (Matrix.of N).det) (f := fun x => (fun i j => M x i j : k → k → ℝ)) (differentiable_det _).hasFDerivAt h.pi
  have hdiff : ∀ i j, DifferentiableAt ℝ (fun x => (M x)⁻¹ i j) t := fun i j => by
    have h1 : DifferentiableAt ℝ (fun x => (M x).adjugate i j) t := by
      have h2 : ∀ a b, DifferentiableAt ℝ (fun x => (M x).updateRow j (Pi.single i 1) a b) t := fun a b => by
        by_cases ha : a = j
        · subst ha; simp only [updateRow_self]; exact differentiableAt_const _
        · simp only [updateRow_ne ha]; exact (h a b).differentiableAt
      simp only [adjugate_apply]
      exact (differentiable_det _).comp t (differentiableAt_pi.2 fun a => differentiableAt_pi.2 fun b => h2 a b)
    simp only [Matrix.inv_def, Ring.inverse_eq_inv', Matrix.smul_apply, smul_eq_mul]
    exact (hdet.differentiableAt.inv h0.ne_zero).mul h1
  obtain ⟨N', hN⟩ : ∃ N' : Matrix k k ℝ, Der (fun x => (M x)⁻¹) N' t := ⟨Matrix.of fun i j => deriv (fun x => (M x)⁻¹ i j) t, fun i j => (hdiff i j).hasDerivAt⟩
  have h3 := hN.mul h
  have h4 : ∀ᶠ x in 𝓝 t, IsUnit (M x).det := by
    filter_upwards [hdet.continuousAt.eventually_ne h0.ne_zero] with x hx using isUnit_iff_ne_zero.2 hx
  have h5 : N' * M t + (M t)⁻¹ * M' = 0 := by
    ext i j
    refine (h3 i j).unique ((hasDerivAt_const t ((1 : Matrix k k ℝ) i j)).congr_of_eventuallyEq ?_)
    filter_upwards [h4] with x hx
    rw [nonsing_inv_mul _ hx]
  have h6 : N' = -((M t)⁻¹ * M' * (M t)⁻¹) := by
    have := congrArg (· * (M t)⁻¹) (eq_neg_of_add_eq_zero_left h5)
    simpa only [Matrix.mul_assoc, mul_nonsing_inv _ h0, Matrix.mul_one, Matrix.neg_mul] using this
  rwa [← h6]

theorem log_det_smul {A : Matrix k k ℝ} (hA : A.det ≠ 0) (K : Matrix k k ℝ) :
    HasDerivAt (fun t : ℝ => Real.log |(A + t • K).det|) (A⁻¹ * K).trace 0 := by
  have h1 : ∀ t : ℝ, (A + t • K).det = A.det * (1 + t • (A⁻¹ * K)).det := fun t => by
    rw [← Matrix.det_mul, mul_add, mul_one, Matrix.mul_smul, ← mul_assoc, Matrix.mul_nonsing_inv _ (isUnit_iff_ne_zero.mpr hA), one_mul]
  have h2 : HasDerivAt (fun t : ℝ => (1 + t • (A⁻¹ * K)).det) (A⁻¹ * K).trace 0 := by
    obtain ⟨p, hp⟩ : ∃ p : Polynomial ℝ, ∀ r : ℝ, (1 + r • (A⁻¹ * K)).det = 1 + (A⁻¹ * K).trace * r + p.eval r * r ^ 2 := ⟨_, fun r => Matrix.det_one_add_smul r _⟩
    simp only [hp]
    have h3 := (((hasDerivAt_id (0 : ℝ)).const_mul (A⁻¹ * K).trace).const_add 1).add ((p.hasDerivAt 0).mul (hasDerivAt_pow 2 (0 : ℝ)))
    refine h3.congr_deriv ?_
    simp
  have h3 := (h2.const_mul A.det).log (by simpa using hA)
  simp only [← h1, Real.log_abs] at h3 ⊢
  refine h3.congr_deriv ?_
  simp [mul_div_cancel_left₀ _ hA]

theorem log_det_line {M : Matrix k k ℝ} (h0 : M.det ≠ 0) (M' : Matrix k k ℝ) : HasDerivAt (fun r : ℝ => Real.log |(Matrix.of fun i j => M i j + r * M' i j).det|) (M⁻¹ * M').trace 0 := by
  have h := log_det_smul h0 M'
  have e : ∀ r : ℝ, M + r • M' = Matrix.of fun i j => M i j + r * M' i j := fun r => by ext i j; simp
  simp only [e] at h
  exact h

/-- Jacobi's formula along a curve of matrices. -/
theorem Der.log_det {M : ℝ → Matrix k k ℝ} {M'} (h : Der M M' t) (h0 : (M t).det ≠ 0) : HasDerivAt (fun x => Real.log |(M x).det|) ((M t)⁻¹ * M').trace t := by
  obtain ⟨L, hL⟩ : ∃ L : (k → k → ℝ) →L[ℝ] ℝ, HasFDerivAt (fun N : k → k → ℝ => Real.log |(Matrix.of N).det|) L (fun i j => M t i j) := by
    have hf : DifferentiableAt ℝ (fun N : k → k → ℝ => Real.log |(Matrix.of N).det|) (fun i j => M t i j) := by
      simp only [Real.log_abs]; exact (differentiable_det _).log h0
    exact ⟨_, hf.hasFDerivAt⟩
  have hl : HasDerivAt (fun r : ℝ => (fun i j => M t i j + r * M' i j : k → k → ℝ)) (fun i j => M' i j) 0 := hasDerivAt_pi.2 fun i => hasDerivAt_pi.2 fun j => by
    simpa using ((hasDerivAt_id' (0 : ℝ)).mul_const (M' i j)).const_add (M t i j)
  have hL0 : HasFDerivAt (fun N : k → k → ℝ => Real.log |(Matrix.of N).det|) L ((fun r : ℝ => (fun i j => M t i j + r * M' i j : k → k → ℝ)) 0) := by simpa using hL
  have h2 : L (fun i j => M' i j) = ((M t)⁻¹ * M').trace := by
    have h3 : HasDerivAt (fun r : ℝ => Real.log |(Matrix.of fun i j => M t i j + r * M' i j).det|) (L fun i j => M' i j) 0 :=
      HasFDerivAt.comp_hasDerivAt (0 : ℝ) (l := fun N : k → k → ℝ => Real.log |(Matrix.of N).det|) (f := fun r : ℝ => (fun i j => M t i j + r * M' i j : k → k → ℝ)) hL0 hl
    exact h3.unique (log_det_line h0 M')
  rw [← h2]
  exact HasFDerivAt.comp_hasDerivAt t (f := fun x => (fun i j => M x i j : k → k → ℝ)) hL h.pi

end Der

/-! ### The metric of a Gaussian -/

/-- The logarithm of the density with mean `m θ` and precision `P θ`, up to a constant. -/
noncomputable def logDensity (P : (K → ℝ) → Matrix O O ℝ) (m : (K → ℝ) → O → ℝ) (θ : K → ℝ) (y : O → ℝ) : ℝ := 1 / 2 * Real.log |(P θ).det| - 1 / 2 * ((y - m θ) ⬝ᵥ P θ *ᵥ (y - m θ))

/-- The derivative of the logarithm of the density in the parameter `a`. -/
noncomputable def score (P : (K → ℝ) → Matrix O O ℝ) (m : (K → ℝ) → O → ℝ) (θ : K → ℝ) (a : K) (y : O → ℝ) : ℝ := deriv (fun t : ℝ => logDensity P m (Function.update θ a t) y) (θ a)

/-- The Fisher metric: the mean of the product of two scores. -/
noncomputable def fisher (P : (K → ℝ) → Matrix O O ℝ) (m : (K → ℝ) → O → ℝ) (θ : K → ℝ) (a b : K) : ℝ :=
  ∫ y, score P m θ a y.ofLp * score P m θ b y.ofLp ∂multivariateGaussian (WithLp.toLp 2 (m θ)) (P θ)⁻¹

variable {P : (K → ℝ) → Matrix O O ℝ} {m : (K → ℝ) → O → ℝ} {θ : K → ℝ}

theorem score_eq (hP : (P θ).PosDef) {a : K} {P' : Matrix O O ℝ} {m' : O → ℝ} (h1 : Der (fun t => P (Function.update θ a t)) P' (θ a)) (h2 : ∀ i, HasDerivAt (fun t => m (Function.update θ a t) i) (m' i) (θ a))
    (y : EuclideanSpace ℝ O) : score P m θ a y.ofLp = 1 / 2 * ((P θ)⁻¹ * P').trace - 1 / 2 * quad (m θ) P' y + lin (m θ) (P θ *ᵥ m') y := by
  have hs := symm_of hP
  have e1 := h1.log_det (by rw [Function.update_eq_self]; exact (unit_of hP).ne_zero)
  have e2 : ∀ i, HasDerivAt (fun t => (y.ofLp - m (Function.update θ a t)) i) ((-m') i) (θ a) := fun i => by simpa using (h2 i).const_sub (y.ofLp i)
  have e3 := Der.mulVec h1 e2
  have e4 : HasDerivAt (fun t => (y.ofLp - m (Function.update θ a t)) ⬝ᵥ P (Function.update θ a t) *ᵥ (y.ofLp - m (Function.update θ a t))) _ (θ a) := HasDerivAt.fun_sum fun i _ => (e2 i).fun_mul (e3 i)
  rw [score]
  refine ((e1.const_mul (1 / 2)).sub (e4.const_mul (1 / 2))).deriv.trans ?_
  simp only [Function.update_eq_self]
  have e5 : ∑ i, ((-m') i * (P θ *ᵥ (y.ofLp - m θ)) i + (y.ofLp - m θ) i * (P' *ᵥ (y.ofLp - m θ) + P θ *ᵥ (-m')) i) = quad (m θ) P' y - 2 * lin (m θ) (P θ *ᵥ m') y := by
    rw [Finset.sum_add_distrib]
    change (-m') ⬝ᵥ (P θ *ᵥ (y.ofLp - m θ)) + (y.ofLp - m θ) ⬝ᵥ (P' *ᵥ (y.ofLp - m θ) + P θ *ᵥ (-m')) = _
    have e6 : m' ⬝ᵥ (P θ *ᵥ (y.ofLp - m θ)) = lin (m θ) (P θ *ᵥ m') y := by rw [lin, dotProduct_mulVec, ← mulVec_transpose, hs]
    rw [dotProduct_add, neg_dotProduct, e6, mulVec_neg, dotProduct_neg, dotProduct_comm _ (P θ *ᵥ m'), quad, lin]; ring
  rw [e5]; ring

/-- **The metric of a Gaussian** whose mean and precision depend on the parameters. -/
theorem gaussian_fisher (hP : (P θ).PosDef) {P' : K → Matrix O O ℝ} {m' : K → O → ℝ} (h1 : ∀ a, Der (fun t => P (Function.update θ a t)) (P' a) (θ a)) (hs : ∀ a, (P' a)ᵀ = P' a)
    (h2 : ∀ a i, HasDerivAt (fun t => m (Function.update θ a t) i) (m' a i) (θ a)) (a b : K) :
    fisher P m θ a b = 1 / 2 * (P' a * (P θ)⁻¹ * P' b * (P θ)⁻¹).trace + m' a ⬝ᵥ P θ *ᵥ m' b := by
  have hS := hP.inv.posSemidef
  have hsy := symm_of hP
  have q0 := fun a => quad_mean (μ := m θ) hS (P' a)
  have q1 := fun a u => quad_linear (μ := m θ) hS (P' a) u
  have q2 := quad_quad (μ := m θ) hS (P' a) (P' b) (hs b)
  have l1 : ∀ u, Integrable (lin (m θ) u) (multivariateGaussian (WithLp.toLp 2 (m θ)) (P θ)⁻¹) ∧ ∫ y, lin (m θ) u y ∂multivariateGaussian (WithLp.toLp 2 (m θ)) (P θ)⁻¹ = 0 := fun u => by
    have h := lin_pow (μ := m θ) hS u 1
    simp only [pow_one] at h
    exact ⟨h.1, h.2.trans integral_id_gaussianReal⟩
  have l2 := wick_two (μ := m θ) hS (P θ *ᵥ m' a) (P θ *ᵥ m' b)
  obtain ⟨τ, hτ⟩ : ∃ τ : K → ℝ, τ = fun a => (P' a * (P θ)⁻¹).trace := ⟨_, rfl⟩
  have c1 : Integrable (fun _ : EuclideanSpace ℝ O => (1 : ℝ)) (multivariateGaussian (WithLp.toLp 2 (m θ)) (P θ)⁻¹) ∧ ∫ _, (1 : ℝ) ∂multivariateGaussian (WithLp.toLp 2 (m θ)) (P θ)⁻¹ = 1 := ⟨integrable_const _, by simp⟩
  have key := int_sub (int_sub (int_sub (int_mul (1 / 4 * (τ a * τ b)) c1) (int_mul (1 / 4 * τ a) (q0 b))) (int_sub (int_mul (1 / 4 * τ b) (q0 a)) (int_mul (1 / 4) q2)))
    (int_sub (int_sub (int_mul (-(1 / 2) * τ a) (l1 (P θ *ᵥ m' b))) (int_mul (1 / 2 * τ b) (l1 (P θ *ᵥ m' a)))) (int_sub (int_mul (1) l2) (int_sub (int_mul (1 / 2) (q1 a (P θ *ᵥ m' b))) (int_mul (-(1 / 2)) (q1 b (P θ *ᵥ m' a))))))
  have e : (fun y : EuclideanSpace ℝ O => score P m θ a y.ofLp * score P m θ b y.ofLp) = _ := funext fun y => by
    rw [score_eq hP (h1 a) (h2 a), score_eq hP (h1 b) (h2 b), trace_mul_comm, trace_mul_comm _ (P' b)]
  rw [fisher, e]
  refine Eq.trans (integral_congr_ae (Eventually.of_forall fun y => ?_)) (key.2.trans ?_)
  · simp only [hτ]; ring
  · have e1 : (P θ *ᵥ m' a) ⬝ᵥ (P θ)⁻¹ *ᵥ (P θ *ᵥ m' b) = m' a ⬝ᵥ P θ *ᵥ m' b := by
      rw [mulVec_mulVec, nonsing_inv_mul _ (unit_of hP), one_mulVec, dotProduct_mulVec, ← mulVec_transpose, hsy]
    rw [e1]; simp only [hτ]; ring

/-! ### A linear Gaussian factor graph -/

/-- The covariance of the residuals that the observation `H x` can see. -/
noncomputable def spread (W : Matrix R R ℝ) (A : Matrix R V ℝ) (H : Matrix O V ℝ) : Matrix R R ℝ := A * (prec W A)⁻¹ * Hᵀ * (H * (prec W A)⁻¹ * Hᵀ)⁻¹ * H * (prec W A)⁻¹ * Aᵀ

omit [DecidableEq R] [DecidableEq O] in
theorem form_conj (T : Matrix O R ℝ) (E : Matrix O O ℝ) (u v : R → ℝ) : (T *ᵥ u) ⬝ᵥ E *ᵥ (T *ᵥ v) = u ⬝ᵥ (Tᵀ * E * T) *ᵥ v := by
  rw [← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec u, vecMul_transpose]

section Model

variable {W : (K → ℝ) → Matrix R R ℝ} {f : (K → ℝ) → R → ℝ} {A : Matrix R V ℝ} {H : Matrix O V ℝ}

omit [DecidableEq R] in
/-- **The metric of the evidence for parameters in the precisions and in the offsets**, from the definition. Each parameter moves the precision by `W'` and the offsets by `f'`; the vector `W' (f - A μ) + W f'` is what it does to the
mean, with the mean `μ` of the variables. -/
theorem model_fisher (hW : (W θ).PosDef) (hA : Function.Injective A.mulVec) (hH : Function.Injective Hᵀ.mulVec) {W' : K → Matrix R R ℝ} {f' : K → R → ℝ} (h1 : ∀ a, Der (fun t => W (Function.update θ a t)) (W' a) (θ a))
    (hs : ∀ a, (W' a)ᵀ = W' a) (h2 : ∀ a i, HasDerivAt (fun t => f (Function.update θ a t) i) (f' a i) (θ a)) (a b : K) :
    fisher (fun θ => (H * (prec (W θ) A)⁻¹ * Hᵀ)⁻¹) (fun θ => (H * mid (W θ) A) *ᵥ f θ) θ a b = 1 / 2 * (W' a * spread (W θ) A H * W' b * spread (W θ) A H).trace +
      (W' a *ᵥ (f θ - A *ᵥ (mid (W θ) A *ᵥ f θ)) + W θ *ᵥ f' a) ⬝ᵥ spread (W θ) A H *ᵥ (W' b *ᵥ (f θ - A *ᵥ (mid (W θ) A *ᵥ f θ)) + W θ *ᵥ f' b) := by
  have hp := prec_posDef hW hA
  have hc := cov_posDef hW hA hH
  have s1 := symm_of hp.inv
  have s2 := symm_of hc.inv
  obtain ⟨G, hG⟩ : ∃ G, G = (prec (W θ) A)⁻¹ := ⟨_, rfl⟩
  obtain ⟨E, hE⟩ : ∃ E, E = (H * G * Hᵀ)⁻¹ := ⟨_, rfl⟩
  have d1 : ∀ a, Der (fun t => (prec (W (Function.update θ a t)) A)⁻¹) (-(G * (Aᵀ * W' a * A) * G)) (θ a) := fun a => by
    have h3 : Der (fun t => prec (W (Function.update θ a t)) A) (Aᵀ * W' a * A) (θ a) := by
      have := ((Der.const Aᵀ).mul (h1 a)).mul (Der.const (t := θ a) A)
      simp only [Matrix.zero_mul, zero_add, Matrix.mul_zero, add_zero] at this
      exact this
    have h4 := h3.inv (by rw [Function.update_eq_self]; exact unit_of hp)
    rwa [Function.update_eq_self, ← hG] at h4
  have d2 : ∀ a, Der (fun t => (H * (prec (W (Function.update θ a t)) A)⁻¹ * Hᵀ)⁻¹) (E * H * G * Aᵀ * W' a * (A * G * Hᵀ * E)) (θ a) := fun a => by
    have h3 := ((Der.const H).mul (d1 a)).mul (Der.const (t := θ a) Hᵀ)
    simp only [Matrix.zero_mul, zero_add, Matrix.mul_zero, add_zero] at h3
    have h4 := h3.inv (by rw [Function.update_eq_self]; exact unit_of hc)
    rw [Function.update_eq_self, ← hG, ← hE] at h4
    simpa only [Matrix.mul_neg, Matrix.neg_mul, neg_neg, Matrix.mul_assoc] using h4
  have d3 : ∀ a i, HasDerivAt (fun t => ((H * mid (W (Function.update θ a t)) A) *ᵥ f (Function.update θ a t)) i) (((H * G * Aᵀ) *ᵥ (W' a *ᵥ (f θ - A *ᵥ (mid (W θ) A *ᵥ f θ)) + W θ *ᵥ f' a)) i) (θ a) := fun a i => by
    have h3 := ((Der.const H).mul (((d1 a).mul (Der.const Aᵀ)).mul (h1 a))).mulVec (h2 a) i
    simp only [Function.update_eq_self, Matrix.zero_mul, zero_add, Matrix.mul_zero, add_zero, ← hG] at h3
    refine h3.congr_deriv (congrFun ?_ i)
    rw [mid, ← hG]
    simp only [mulVec_add, mulVec_sub, mulVec_mulVec, Matrix.mul_add, Matrix.mul_neg, Matrix.neg_mul, add_mulVec, neg_mulVec, Matrix.mul_assoc]
    abel
  have hsE : ∀ a, (E * H * G * Aᵀ * W' a * (A * G * Hᵀ * E))ᵀ = E * H * G * Aᵀ * W' a * (A * G * Hᵀ * E) := fun a => by
    rw [← hG] at s1 s2
    rw [← hE] at s2
    simp only [transpose_mul, transpose_transpose, s1, s2, hs, Matrix.mul_assoc]
  have hu : (H * G * Hᵀ) * E = 1 := by rw [hE, hG]; exact mul_nonsing_inv _ (unit_of hc)
  have hQ : spread (W θ) A H = A * G * Hᵀ * E * H * G * Aᵀ := by rw [spread, ← hG, ← hE]
  have hE' : ((H * G * Hᵀ)⁻¹)⁻¹ = H * G * Hᵀ := by rw [hG]; exact nonsing_inv_nonsing_inv _ (unit_of hc)
  rw [gaussian_fisher (P := fun θ => (H * (prec (W θ) A)⁻¹ * Hᵀ)⁻¹) hc.inv d2 hsE d3, ← hG, hE', ← hE, hQ]
  congr 1
  · congr 1
    have e1 : ∀ X : Matrix R R ℝ, E * H * G * Aᵀ * X * (A * G * Hᵀ * E) * (H * G * Hᵀ) = E * (H * G * Aᵀ * X * (A * G * Hᵀ)) := fun X => by
      have hu' : E * (H * G * Hᵀ) = 1 := by rw [hE, hG]; exact nonsing_inv_mul _ (unit_of hc)
      rw [show E * H * G * Aᵀ * X * (A * G * Hᵀ * E) * (H * G * Hᵀ) = E * H * G * Aᵀ * X * (A * G * Hᵀ) * (E * (H * G * Hᵀ)) by simp only [Matrix.mul_assoc], hu', Matrix.mul_one]
      simp only [Matrix.mul_assoc]
    rw [Matrix.mul_assoc _ _ (H * G * Hᵀ), e1, e1]
    rw [show E * (H * G * Aᵀ * W' a * (A * G * Hᵀ)) * (E * (H * G * Aᵀ * W' b * (A * G * Hᵀ))) = (E * H * G * Aᵀ) * (W' a * (A * G * Hᵀ * E * H * G * Aᵀ) * W' b * (A * G * Hᵀ)) by simp only [Matrix.mul_assoc], trace_mul_comm]
    simp only [Matrix.mul_assoc]
  · rw [← hG] at s1
    generalize W' a *ᵥ _ + _ = u
    generalize W' b *ᵥ _ + _ = v
    rw [show A * G * Hᵀ * E * H * G * Aᵀ = (H * G * Aᵀ)ᵀ * E * (H * G * Aᵀ) by simp only [transpose_mul, transpose_transpose, s1, Matrix.mul_assoc]]
    exact form_conj _ _ _ _

end Model

/-! ### Messages, bounds, one loop -/

section Spread

variable {W : Matrix R R ℝ} {A : Matrix R V ℝ} {H : Matrix O V ℝ}

/-- **The visible covariance is a metric of offsets**: that of the parameters `W⁻¹`. So V107 gives its columns from messages. -/
theorem spread_eq (hW : W.PosDef) (hA : Function.Injective A.mulVec) : spread W A H = seenMetric W A H W⁻¹ := by
  have s1 := symm_of (prec_posDef hW hA).inv
  have e : H * mid W A * W⁻¹ = H * (prec W A)⁻¹ * Aᵀ := by rw [mid]; simp only [Matrix.mul_assoc, mul_nonsing_inv _ (unit_of hW), Matrix.mul_one]
  rw [seenMetric, e, spread]
  simp only [transpose_mul, transpose_transpose, s1, Matrix.mul_assoc]

theorem spread_column (hW : W.PosDef) (hA : Function.Injective A.mulVec) (r s : R) : spread W A H r s = (seenMetric W A H W⁻¹ *ᵥ Pi.single s 1) r := by
  rw [spread_eq hW hA, mulVec_single_one]; rfl

theorem local_inv (hW : W.PosDef) : localMetric W W⁻¹ = W⁻¹ := by
  rw [localMetric, symm_of hW.inv, nonsing_inv_mul _ (unit_of hW), Matrix.one_mul]

open scoped MatrixOrder Matrix.Norms.L2Operator in
theorem trace_mul_nonneg {M N : Matrix R R ℝ} (hM : M.PosSemidef) (hN : N.PosSemidef) : 0 ≤ (M * N).trace := by
  obtain ⟨B, hB⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.1 (Matrix.nonneg_iff_posSemidef.2 hM)
  rw [star_eq_conjTranspose] at hB
  subst hB
  rw [Matrix.mul_assoc, trace_mul_comm]
  exact (hN.mul_mul_conjTranspose_same B).trace_nonneg

/-- **The trace term of the metric of a precision is never larger than the local one**, that of residuals that are observed themselves. `X` is the direction in which the precision moves.
The other term of the metric, with the mean residuals, is not covered: with it the exact metric can be larger. -/
theorem local_le (hW : W.PosDef) (hA : Function.Injective A.mulVec) (hH : Function.Injective Hᵀ.mulVec) {X : Matrix R R ℝ} (hX : Xᵀ = X) :
    (X * spread W A H * X * spread W A H).trace ≤ (X * W⁻¹ * X * W⁻¹).trace := by
  have h1 := local_sub_seen W⁻¹ hW hA hH
  rw [local_inv hW, ← spread_eq hW hA] at h1
  have h2 : (spread W A H).PosSemidef := by
    have := (cov_posDef hW hA hH).inv.posSemidef.conjTranspose_mul_mul_same (H * mid W A * W⁻¹)
    rw [conjTranspose_eq_transpose_of_trivial] at this
    rw [spread_eq hW hA]; exact this
  generalize spread W A H = Q at *
  have h3 : ∀ {M : Matrix R R ℝ}, M.PosSemidef → (X * M * X).PosSemidef := fun hM => by
    have := hM.conjTranspose_mul_mul_same X
    rwa [conjTranspose_eq_transpose_of_trivial, hX] at this
  have h4 := trace_mul_nonneg (h3 h1) h2
  have h5 := trace_mul_nonneg (h3 hW.inv.posSemidef) h1
  rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.sub_mul, trace_sub, sub_nonneg] at h4
  rw [Matrix.mul_sub, trace_sub, sub_nonneg] at h5
  exact h4.trans h5

/-- With everything observed: the covariance of the residuals. -/
theorem spread_full (hW : W.PosDef) (hA : Function.Injective A.mulVec) : spread W A (1 : Matrix V V ℝ) = W⁻¹ - W⁻¹ * rest W A * W⁻¹ := by
  have hp := prec_posDef hW hA
  have h1 : spread W A (1 : Matrix V V ℝ) = A * (prec W A)⁻¹ * Aᵀ := by
    rw [spread, transpose_one, Matrix.one_mul, Matrix.mul_one, Matrix.mul_one, Matrix.mul_one, nonsing_inv_nonsing_inv _ (unit_of hp), Matrix.mul_assoc A, nonsing_inv_mul _ (unit_of hp), Matrix.mul_one]
  rw [h1, rest, Matrix.mul_sub, Matrix.sub_mul, nonsing_inv_mul _ (unit_of hW), Matrix.one_mul, sub_sub_cancel]
  rw [show W⁻¹ * (W * A * (prec W A)⁻¹ * Aᵀ * W) * W⁻¹ = (W⁻¹ * W) * A * (prec W A)⁻¹ * Aᵀ * (W * W⁻¹) by simp only [Matrix.mul_assoc], nonsing_inv_mul _ (unit_of hW), mul_nonsing_inv _ (unit_of hW), Matrix.one_mul, Matrix.mul_one]

/-- **As many residuals as variables**: the local metric is exact for the precisions too. -/
theorem spread_exact (hW : W.PosDef) (hA : Function.Injective A.mulVec) (hc : Fintype.card R = Fintype.card V) : spread W A (1 : Matrix V V ℝ) = W⁻¹ := by
  rw [spread_full hW hA, (rest_eq_zero_iff hW hA).2 hc, Matrix.mul_zero, Matrix.zero_mul, sub_zero]

/-- **One loop of differences** with the variances `q`, everything observed. -/
theorem loop_spread {n : ℕ} {q : Option (Fin (n + 1)) → ℝ} (hq : ∀ r, 0 < q r) (r s : Option (Fin (n + 1))) :
    spread (diagonal fun r => (q r)⁻¹) (loop n) (1 : Matrix (Fin (n + 1)) (Fin (n + 1)) ℝ) r s = (if r = s then q r else 0) - if r = none ∨ s = none then 0 else q r * q s / ∑ a, q (some a) := by
  have hW : (diagonal fun r => (q r)⁻¹).PosDef := PosDef.diagonal fun r => inv_pos.2 (hq r)
  have hi : (diagonal fun r => (q r)⁻¹)⁻¹ = diagonal q := by
    refine inv_eq_right_inv ?_
    rw [diagonal_mul_diagonal, ← diagonal_one]
    exact congrArg _ (funext fun r => inv_mul_cancel₀ (hq r).ne')
  rw [spread_full hW loop_injective, hi, Matrix.sub_apply, diagonal_apply, mul_diagonal, diagonal_mul, loop_rest hq]
  congr 1
  split_ifs <;> ring

end Spread

/-! ### Loopy propagation -/

section Loopy

open SeveralLoops LoopWords GraphWords GraphExistence GraphMeans FisherLoopy
open scoped ComplexOrder MatrixOrder

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type*} [Fintype ι] {s t : ι → I} {hid : (Σ v, m v) → Prop} [DecidablePred hid]
  {W : Matrix R R ℝ} {A : Matrix R (Σ v, m v) ℝ} {S : ∀ v, Matrix (m v) (m v) ℂ} {C : ∀ i, Matrix (m (s i)) (m (t i)) ℂ}

/-- **The visible covariance from loopy propagation**: for each residual `r` two runs, with messages `ν r` and `ν' r` for the potentials. The messages for the precisions are the same for all residuals. At fixed points the result
is exact, for any number of loops, and with it the metric of `model_fisher`. -/
theorem loopy_spread (hW : W.PosDef) (hA : Function.Injective A.mulVec) (hΛ : (prec W A).map (fun a : ℝ => (a : ℂ)) = whole s t S C)
    {x : Messages m s t} (hx : next S C x = x) (h0 : 0 ≤ x) (hp : ∀ v, (S v - load x v).PosDef) {ν : R → Potentials m s t} (hν : ∀ r, nextPot S C (pot W A W⁻¹ (Pi.single r 1)) x (ν r) = ν r)
    {x' : Messages (Hidden hid) s t} (hx' : next (cutS hid S) (cutR hid C) x' = x') (h0' : 0 ≤ x') (hp' : ∀ v, (cutS hid S v - load x' v).PosDef) {ν' : R → Potentials (Hidden hid) s t}
    (hν' : ∀ r, nextPot (cutS hid S) (cutR hid C) (cutPot hid (pot W A W⁻¹ (Pi.single r 1))) x' (ν' r) = ν' r) :
    (Matrix.of fun q r => estimate hid W A W⁻¹ (mean S (pot W A W⁻¹ (Pi.single r 1)) x (ν r)) (mean (cutS hid S) (cutPot hid (pot W A W⁻¹ (Pi.single r 1))) x' (ν' r)) q) = spread W A (look hid) := by
  ext q r
  rw [of_apply, loopy_metric hW hA hΛ hx h0 hp (hν r) hx' h0' hp' (hν' r), spread_column hW hA]

end Loopy

end Lenticulum.FisherPrecision
