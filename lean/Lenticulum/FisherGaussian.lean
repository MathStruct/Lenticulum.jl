import Mathlib.Probability.Distributions.Gaussian.Multivariate
import Mathlib.Probability.Moments.CovarianceBilin
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Tactic

/-!
# The Fisher metric of linear Gaussian factor graphs

`vault/Research Questions/RQ-005 A Chain Rule for the Fisher Metric on Factor Graphs.md`. All residuals of a graph in one vector: `A x - f θ`, with the precision `W`. For a graph, `W` has one block per factor.
Then `x` has the precision `prec W A = Aᵀ W A` and the mean `mid W A *ᵥ f θ`.

* `gaussian_fisher`: for a Gaussian whose mean depends on the parameters the metric is `Dᵀ S⁻¹ D`, from the definition as the mean of a product of scores. `model_fisher`: for an observation `H x` of the graph.
* `localMetric`: `Jᵀ W J`, one Gauss-Newton block per factor. `local_sub_full`: with everything observed it is the exact metric plus `Jᵀ (rest W A) J`. `rest_rank`: the rank of `rest W A` is the number of residuals minus the
  number of variables, so `rest_eq_zero_iff`: the local metric is exact if there are as many residuals as variables. `loop_rest`: for one loop of differences, the error of two edges is one over the sum of the variances.
* `full_sub_seen`: with hidden variables the metric loses the covariance that the observation leaves (it is that if the rows of `H` are independent). `local_sub_seen`: so the local metric is never smaller than the exact one.
* `step_loss`, `steps_gradient`: so steps of size one with the local metric never raise the loss of a linear model, and the gradient goes to zero. `one_step`: if the parameters are the offsets of the residuals, one step is enough.
-/

open Matrix MeasureTheory ProbabilityTheory Filter Topology

namespace Lenticulum.FisherGaussian

variable {V R O K : Type*} [Fintype V] [DecidableEq V] [Fintype R] [DecidableEq R] [Fintype O] [DecidableEq O] [Fintype K] [DecidableEq K]

/-! ### The metric of a Gaussian mean -/

/-- The logarithm of the density with mean `m θ` and covariance `S`, up to a constant that does not depend on `θ`. -/
noncomputable def logDensity (S : Matrix O O ℝ) (m : (K → ℝ) → O → ℝ) (θ : K → ℝ) (y : O → ℝ) : ℝ := -(1 / 2) * ((y - m θ) ⬝ᵥ S⁻¹ *ᵥ (y - m θ))

/-- The derivative of the logarithm of the density in the parameter `a`. -/
noncomputable def score (S : Matrix O O ℝ) (m : (K → ℝ) → O → ℝ) (θ : K → ℝ) (a : K) (y : O → ℝ) : ℝ := deriv (fun t : ℝ => logDensity S m (Function.update θ a t) y) (θ a)

/-- The Fisher metric: the mean of the product of two scores. -/
noncomputable def fisher (S : Matrix O O ℝ) (m : (K → ℝ) → O → ℝ) (θ : K → ℝ) (a b : K) : ℝ :=
  ∫ y, score S m θ a y.ofLp * score S m θ b y.ofLp ∂multivariateGaussian (WithLp.toLp 2 (m θ)) S

omit [Fintype K] in
theorem score_eq {S : Matrix O O ℝ} (hS : S.PosDef) {m : (K → ℝ) → O → ℝ} {θ : K → ℝ} {D : Matrix O K ℝ} {a : K} (h : HasDerivAt (fun t : ℝ => m (Function.update θ a t)) (D.col a) (θ a)) (y : O → ℝ) :
    score S m θ a y = (S⁻¹ *ᵥ D.col a) ⬝ᵥ (y - m θ) := by
  have hs : S⁻¹ᵀ = S⁻¹ := by have := hS.inv.isHermitian; rwa [IsHermitian, conjTranspose_eq_transpose_of_trivial] at this
  have h1 : ∀ i, HasDerivAt (fun t : ℝ => (y - m (Function.update θ a t)) i) (-(D.col a i)) (θ a) := fun i => by
    simpa using (hasDerivAt_pi.1 h i).const_sub (y i)
  have h2 : HasDerivAt (fun t : ℝ => (y - m (Function.update θ a t)) ⬝ᵥ S⁻¹ *ᵥ (y - m (Function.update θ a t)))
      (∑ i, (-(D.col a i) * (S⁻¹ *ᵥ (y - m θ)) i + (y - m θ) i * ∑ j, S⁻¹ i j * -(D.col a j))) (θ a) := by
    refine HasDerivAt.fun_sum fun i _ => ?_
    have h3 : HasDerivAt (fun t : ℝ => (S⁻¹ *ᵥ (y - m (Function.update θ a t))) i) (∑ j, S⁻¹ i j * -(D.col a j)) (θ a) := HasDerivAt.fun_sum fun j _ => (h1 j).const_mul _
    have h4 := (h1 i).mul h3
    simp only [Function.update_eq_self] at h4
    exact h4
  have h5 : ∑ i, (-(D.col a i) * (S⁻¹ *ᵥ (y - m θ)) i + (y - m θ) i * ∑ j, S⁻¹ i j * -(D.col a j)) = -2 * ((S⁻¹ *ᵥ D.col a) ⬝ᵥ (y - m θ)) := by
    have e1 : ∑ i, D.col a i * (S⁻¹ *ᵥ (y - m θ)) i = (S⁻¹ *ᵥ D.col a) ⬝ᵥ (y - m θ) := by
      change D.col a ⬝ᵥ S⁻¹ *ᵥ (y - m θ) = _
      rw [dotProduct_mulVec, ← mulVec_transpose, hs]
    have e2 : ∑ i, (y - m θ) i * ∑ j, S⁻¹ i j * D.col a j = (S⁻¹ *ᵥ D.col a) ⬝ᵥ (y - m θ) := dotProduct_comm _ _
    simp only [mul_neg, Finset.sum_neg_distrib, neg_mul, Finset.sum_add_distrib, e1, e2]
    ring
  rw [score]
  refine (h2.const_mul (-(1 / 2))).deriv.trans ?_
  rw [h5]; ring

omit [Fintype K] in
/-- **The metric of a Gaussian mean.** -/
theorem gaussian_fisher {S : Matrix O O ℝ} (hS : S.PosDef) {m : (K → ℝ) → O → ℝ} {θ : K → ℝ} {D : Matrix O K ℝ} (h : ∀ a, HasDerivAt (fun t : ℝ => m (Function.update θ a t)) (D.col a) (θ a)) (a b : K) :
    fisher S m θ a b = (Dᵀ * S⁻¹ * D) a b := by
  have hs : S⁻¹ᵀ = S⁻¹ := by have := hS.inv.isHermitian; rwa [IsHermitian, conjTranspose_eq_transpose_of_trivial] at this
  have hd : IsUnit S.det := (Matrix.isUnit_iff_isUnit_det S).1 hS.isUnit
  have h1 := covarianceBilin_multivariateGaussian (μ := WithLp.toLp 2 (m θ)) hS.posSemidef (WithLp.toLp 2 (S⁻¹ *ᵥ D.col a)) (WithLp.toLp 2 (S⁻¹ *ᵥ D.col b))
  rw [covarianceBilin_apply IsGaussian.memLp_two_id] at h1
  have h2 : ∀ (a : K) (y : EuclideanSpace ℝ O), score S m θ a y.ofLp = inner ℝ (WithLp.toLp 2 (S⁻¹ *ᵥ D.col a)) (y - WithLp.toLp 2 (m θ)) := fun a y => by
    rw [score_eq hS (h a), EuclideanSpace.inner_eq_star_dotProduct]
    simp [dotProduct_comm]
  simp only [fisher, h2]
  rw [integral_id_multivariateGaussian'] at h1
  refine h1.trans ?_
  change (S⁻¹ *ᵥ D.col a) ⬝ᵥ S *ᵥ (S⁻¹ *ᵥ D.col b) = _
  rw [mulVec_mulVec, mul_nonsing_inv _ hd, one_mulVec, ← vecMul_transpose, hs, Matrix.mul_apply]
  rfl

/-! ### A linear Gaussian factor graph -/

/-- The precision of the variables. -/
def prec (W : Matrix R R ℝ) (A : Matrix R V ℝ) : Matrix V V ℝ := Aᵀ * W * A

/-- The mean of the variables is this matrix times the offsets `f`. -/
noncomputable def mid (W : Matrix R R ℝ) (A : Matrix R V ℝ) : Matrix V R ℝ := (prec W A)⁻¹ * Aᵀ * W

/-- What the variables cannot explain. For `W` and `A` it is the error of the local metric; for a covariance and `Hᵀ` it is the covariance that observing `H x` leaves. -/
noncomputable def rest (W : Matrix R R ℝ) (A : Matrix R V ℝ) : Matrix R R ℝ := W - W * A * (prec W A)⁻¹ * Aᵀ * W

section Rest

variable {W : Matrix R R ℝ} {A : Matrix R V ℝ}

omit [Fintype R] [DecidableEq R] in
theorem symm_of (hW : W.PosDef) : Wᵀ = W := by have := hW.isHermitian; rwa [IsHermitian, conjTranspose_eq_transpose_of_trivial] at this

omit [DecidableEq V] [DecidableEq R] in
theorem prec_posDef (hW : W.PosDef) (hA : Function.Injective A.mulVec) : (prec W A).PosDef := by
  have := hW.conjTranspose_mul_mul_same hA
  rwa [conjTranspose_eq_transpose_of_trivial] at this

theorem unit_of {n : Type*} [Fintype n] [DecidableEq n] {M : Matrix n n ℝ} (h : M.PosDef) : IsUnit M.det := (Matrix.isUnit_iff_isUnit_det M).1 h.isUnit

omit [DecidableEq R] in
theorem rest_mul (hW : W.PosDef) (hA : Function.Injective A.mulVec) : rest W A * A = 0 := by
  have h : W * A * (prec W A)⁻¹ * Aᵀ * W * A = W * A := by
    rw [show W * A * (prec W A)⁻¹ * Aᵀ * W * A = W * A * ((prec W A)⁻¹ * prec W A) by simp only [prec, Matrix.mul_assoc], nonsing_inv_mul _ (unit_of (prec_posDef hW hA)), Matrix.mul_one]
  rw [rest, Matrix.sub_mul, h, sub_self]

omit [DecidableEq R] in
theorem rest_symm (hW : W.PosDef) (hA : Function.Injective A.mulVec) : (rest W A)ᵀ = rest W A := by
  have h1 := symm_of hW
  have h2 := symm_of (prec_posDef hW hA).inv
  simp only [rest, transpose_sub, transpose_mul, transpose_transpose, h1, h2, Matrix.mul_assoc]

theorem rest_sq (hW : W.PosDef) (hA : Function.Injective A.mulVec) : (rest W A)ᵀ * W⁻¹ * rest W A = rest W A := by
  have h1 : rest W A * W⁻¹ * (W * A * (prec W A)⁻¹ * Aᵀ * W) = 0 := by
    rw [show rest W A * W⁻¹ * (W * A * (prec W A)⁻¹ * Aᵀ * W) = rest W A * (W⁻¹ * W) * A * ((prec W A)⁻¹ * Aᵀ * W) by simp only [Matrix.mul_assoc], nonsing_inv_mul _ (unit_of hW), Matrix.mul_one,
      rest_mul hW hA, Matrix.zero_mul]
  have h2 : rest W A * W⁻¹ * W = rest W A := by rw [Matrix.mul_assoc, nonsing_inv_mul _ (unit_of hW), Matrix.mul_one]
  rw [rest_symm hW hA]
  conv_lhs => rw [show rest W A * W⁻¹ * rest W A = rest W A * W⁻¹ * (W - W * A * (prec W A)⁻¹ * Aᵀ * W) from rfl, Matrix.mul_sub, h1, h2, sub_zero]

theorem rest_posSemidef (hW : W.PosDef) (hA : Function.Injective A.mulVec) : (rest W A).PosSemidef := by
  have := hW.inv.posSemidef.conjTranspose_mul_mul_same (rest W A)
  rwa [conjTranspose_eq_transpose_of_trivial, rest_sq hW hA] at this

theorem rest_mulVec_eq_zero_iff (hW : W.PosDef) (hA : Function.Injective A.mulVec) (r : R → ℝ) : rest W A *ᵥ r = 0 ↔ ∃ x, A *ᵥ x = r := by
  constructor
  · intro h
    refine ⟨mid W A *ᵥ r, ?_⟩
    rw [rest, sub_mulVec, sub_eq_zero] at h
    have h1 := congrArg (W⁻¹ *ᵥ ·) h
    simp only [mulVec_mulVec, nonsing_inv_mul _ (unit_of hW), one_mulVec] at h1
    rw [mulVec_mulVec, mid]
    simp only [← Matrix.mul_assoc, nonsing_inv_mul _ (unit_of hW), Matrix.one_mul] at h1 ⊢
    exact h1.symm
  · rintro ⟨x, rfl⟩
    rw [mulVec_mulVec, rest_mul hW hA, zero_mulVec]

theorem rank_eq (M : Matrix R R ℝ) : M.rank = Module.finrank ℝ (LinearMap.range M.mulVecLin) := by
  rw [Matrix.rank_eq_finrank_range_toLin M (Pi.basisFun ℝ R) (Pi.basisFun ℝ R), Matrix.toLin_eq_toLin']; rfl

/-- **The rank of the error** is the number of residuals minus the number of variables. -/
theorem rest_rank (hW : W.PosDef) (hA : Function.Injective A.mulVec) : (rest W A).rank + Fintype.card V = Fintype.card R := by
  have h1 : LinearMap.ker (rest W A).mulVecLin = LinearMap.range A.mulVecLin := by
    ext r; simp only [LinearMap.mem_ker, LinearMap.mem_range, mulVecLin_apply]; exact rest_mulVec_eq_zero_iff hW hA r
  have h2 := LinearMap.finrank_range_add_finrank_ker (rest W A).mulVecLin
  rw [h1, LinearMap.finrank_range_of_inj (f := A.mulVecLin) hA, Module.finrank_fintype_fun_eq_card, Module.finrank_fintype_fun_eq_card] at h2
  rw [rank_eq]
  exact h2

theorem rest_eq_zero_iff (hW : W.PosDef) (hA : Function.Injective A.mulVec) : rest W A = 0 ↔ Fintype.card R = Fintype.card V := by
  have h := rest_rank hW hA
  constructor
  · intro h0; rw [h0, Matrix.rank_zero, zero_add] at h; exact h.symm
  · intro h0
    have h1 : (rest W A).rank = 0 := by omega
    rw [rank_eq, Submodule.finrank_eq_zero, LinearMap.range_eq_bot] at h1
    exact Matrix.ext_of_mulVec_single fun i => by have := LinearMap.congr_fun h1 (Pi.single i 1); simpa using this

/-- **One residual too many**: the error is one product of a vector `k` with itself, where `k` is a relation between the residuals. -/
theorem rest_one (hW : W.PosDef) (hA : Function.Injective A.mulVec) (hc : Fintype.card R = Fintype.card V + 1) {k : R → ℝ} (hk : k ≠ 0) (h : k ᵥ* A = 0) :
    rest W A = (k ⬝ᵥ W⁻¹ *ᵥ k)⁻¹ • vecMulVec k k := by
  have hq : 0 < k ⬝ᵥ W⁻¹ *ᵥ k := by simpa using hW.inv.dotProduct_mulVec_pos hk
  have h0 : ∀ x, k ⬝ᵥ A *ᵥ x = 0 := fun x => by rw [dotProduct_mulVec, h, zero_dotProduct]
  let L : ((V → ℝ) × ℝ) →ₗ[ℝ] (R → ℝ) := A.mulVecLin.coprod (LinearMap.toSpanSingleton ℝ _ (W⁻¹ *ᵥ k))
  have hL : ∀ p, L p = A *ᵥ p.1 + p.2 • W⁻¹ *ᵥ k := fun p => by simp [L]
  have hi : Function.Injective L := by
    rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
    rintro ⟨x, c⟩ hp
    rw [hL] at hp
    have h1 := congrArg (k ⬝ᵥ ·) hp
    simp only [dotProduct_add, h0, dotProduct_smul, zero_add, dotProduct_zero, smul_eq_mul, mul_eq_zero, hq.ne', or_false] at h1
    subst h1
    simp only [zero_smul, add_zero] at hp
    rw [hA (hp.trans (mulVec_zero A).symm)]; rfl
  have hs : Function.Surjective L := (LinearMap.injective_iff_surjective_of_finrank_eq_finrank (by simp [hc])).1 hi
  have hk' : Aᵀ *ᵥ k = 0 := by rw [mulVec_transpose, h]
  refine Matrix.ext_of_mulVec_single fun i => ?_
  obtain ⟨⟨x, c⟩, hp⟩ := hs (Pi.single i 1)
  rw [← hp, hL]
  have h1 : rest W A *ᵥ (W⁻¹ *ᵥ k) = k := by
    rw [rest, sub_mulVec, mulVec_mulVec, mul_nonsing_inv _ (unit_of hW), one_mulVec, ← mulVec_mulVec _ _ W, mulVec_mulVec _ W, mul_nonsing_inv _ (unit_of hW), one_mulVec, ← mulVec_mulVec, hk', mulVec_zero, sub_zero]
  rw [mulVec_add, mulVec_smul, h1, (rest_mulVec_eq_zero_iff hW hA _).2 ⟨x, rfl⟩, zero_add, smul_mulVec, vecMulVec_mulVec, dotProduct_add, h0, zero_add, dotProduct_smul]
  ext j
  simp only [Pi.smul_apply, smul_eq_mul, MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]
  field_simp

/-- **The energy** of the residuals, as a function of the variables: a Gaussian with the precision `prec W A` and the mean `mid W A *ᵥ f`, and a constant. -/
theorem energy_split (hW : W.PosDef) (hA : Function.Injective A.mulVec) (x : V → ℝ) (f : R → ℝ) :
    (A *ᵥ x - f) ⬝ᵥ W *ᵥ (A *ᵥ x - f) = (x - mid W A *ᵥ f) ⬝ᵥ prec W A *ᵥ (x - mid W A *ᵥ f) + f ⬝ᵥ rest W A *ᵥ f := by
  have hr := rest_mul hW hA
  have hrs := rest_symm hW hA
  have e1 : A * mid W A = 1 - W⁻¹ * rest W A := by
    rw [rest, Matrix.mul_sub, nonsing_inv_mul _ (unit_of hW), sub_sub_cancel, mid]
    simp only [← Matrix.mul_assoc, nonsing_inv_mul _ (unit_of hW), Matrix.one_mul]
  have e2 : A *ᵥ x - f = A *ᵥ (x - mid W A *ᵥ f) - W⁻¹ *ᵥ (rest W A *ᵥ f) := by
    rw [mulVec_sub, mulVec_mulVec, e1, sub_mulVec, one_mulVec, mulVec_mulVec]; abel
  generalize x - mid W A *ᵥ f = z at *
  have e3 : W *ᵥ (A *ᵥ x - f) = W *ᵥ (A *ᵥ z) - rest W A *ᵥ f := by
    rw [e2, mulVec_sub, mulVec_mulVec _ W W⁻¹, mul_nonsing_inv _ (unit_of hW), one_mulVec]
  have e4 : ∀ z, (A *ᵥ z) ⬝ᵥ rest W A *ᵥ f = 0 := fun z => by
    rw [dotProduct_comm, dotProduct_mulVec, ← mulVec_transpose, mulVec_mulVec, ← hrs, ← transpose_mul, hr, transpose_zero, zero_mulVec, zero_dotProduct]
  have e5 : (W⁻¹ *ᵥ (rest W A *ᵥ f)) ⬝ᵥ W *ᵥ (A *ᵥ z) = 0 := by
    rw [dotProduct_mulVec, ← mulVec_transpose, symm_of hW, mulVec_mulVec, mul_nonsing_inv _ (unit_of hW), one_mulVec, dotProduct_comm, e4]
  have e6 : (W⁻¹ *ᵥ (rest W A *ᵥ f)) ⬝ᵥ rest W A *ᵥ f = f ⬝ᵥ rest W A *ᵥ f := by
    conv_rhs => rw [← rest_sq hW hA, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose, dotProduct_comm]
  have e7 : (A *ᵥ z) ⬝ᵥ W *ᵥ (A *ᵥ z) = z ⬝ᵥ prec W A *ᵥ z := by
    rw [prec, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec z, vecMul_transpose]
  rw [e3, e2, sub_dotProduct, dotProduct_sub, dotProduct_sub, e4, e5, e6, e7]; ring

end Rest

/-! ### Local and exact -/

/-- One Gauss-Newton block per factor: the metric that each factor would have with its variables observed and independent residuals. -/
def localMetric (W : Matrix R R ℝ) (J : Matrix R K ℝ) : Matrix K K ℝ := Jᵀ * W * J

/-- The metric with everything observed. -/
noncomputable def fullMetric (W : Matrix R R ℝ) (A : Matrix R V ℝ) (J : Matrix R K ℝ) : Matrix K K ℝ := (mid W A * J)ᵀ * prec W A * (mid W A * J)

/-- The metric with the observation `H x`. -/
noncomputable def seenMetric (W : Matrix R R ℝ) (A : Matrix R V ℝ) (H : Matrix O V ℝ) (J : Matrix R K ℝ) : Matrix K K ℝ := (H * mid W A * J)ᵀ * (H * (prec W A)⁻¹ * Hᵀ)⁻¹ * (H * mid W A * J)

section Metrics

variable {W : Matrix R R ℝ} {A : Matrix R V ℝ} {H : Matrix O V ℝ} (J : Matrix R K ℝ)

omit [DecidableEq R] [DecidableEq O] in
theorem cov_posDef (hW : W.PosDef) (hA : Function.Injective A.mulVec) (hH : Function.Injective Hᵀ.mulVec) : (H * (prec W A)⁻¹ * Hᵀ).PosDef := by
  have := prec_posDef (prec_posDef hW hA).inv hH
  rwa [prec, transpose_transpose] at this

omit [Fintype K] [DecidableEq R] in
/-- **The metric of the evidence**, from the definition: `f` are the offsets of the residuals, `J` their derivative, and `H x` is observed. -/
theorem model_fisher (hW : W.PosDef) (hA : Function.Injective A.mulVec) (hH : Function.Injective Hᵀ.mulVec) {f : (K → ℝ) → R → ℝ} {θ : K → ℝ}
    (h : ∀ a, HasDerivAt (fun t : ℝ => f (Function.update θ a t)) (J.col a) (θ a)) (a b : K) :
    fisher (H * (prec W A)⁻¹ * Hᵀ) (fun θ => (H * mid W A) *ᵥ f θ) θ a b = seenMetric W A H J a b := by
  refine gaussian_fisher (cov_posDef hW hA hH) (D := H * mid W A * J) (fun c => hasDerivAt_pi.2 fun i => ?_) a b
  exact HasDerivAt.fun_sum fun j _ => (hasDerivAt_pi.1 (h c) j).const_mul ((H * mid W A) i j)

omit [Fintype K] [DecidableEq K] [DecidableEq R] in
theorem full_eq (hW : W.PosDef) (hA : Function.Injective A.mulVec) : fullMetric W A J = (Aᵀ * W * J)ᵀ * (prec W A)⁻¹ * (Aᵀ * W * J) := by
  have hp := prec_posDef hW hA
  have h2 := symm_of hp.inv
  rw [fullMetric, mid, show ((prec W A)⁻¹ * Aᵀ * W * J) = (prec W A)⁻¹ * (Aᵀ * W * J) by simp only [Matrix.mul_assoc], transpose_mul, h2]
  rw [show (Aᵀ * W * J)ᵀ * (prec W A)⁻¹ * prec W A * ((prec W A)⁻¹ * (Aᵀ * W * J)) = (Aᵀ * W * J)ᵀ * ((prec W A)⁻¹ * prec W A) * (prec W A)⁻¹ * (Aᵀ * W * J) by simp only [Matrix.mul_assoc],
    nonsing_inv_mul _ (unit_of hp), Matrix.mul_one]

omit [Fintype K] [DecidableEq K] [DecidableEq R] in
/-- **The error of the local metric**, with everything observed. -/
theorem local_sub_full (hW : W.PosDef) (hA : Function.Injective A.mulVec) : localMetric W J - fullMetric W A J = Jᵀ * rest W A * J := by
  rw [full_eq J hW hA, localMetric, rest, Matrix.mul_sub, Matrix.sub_mul]
  simp only [transpose_mul, transpose_transpose, symm_of hW, Matrix.mul_assoc]

omit [Fintype K] [DecidableEq K] in
/-- **As many residuals as variables**: the local metric is exact. -/
theorem local_exact (hW : W.PosDef) (hA : Function.Injective A.mulVec) (hc : Fintype.card R = Fintype.card V) : fullMetric W A J = localMetric W J := by
  have h := local_sub_full J hW hA
  rw [(rest_eq_zero_iff hW hA).2 hc, Matrix.mul_zero, Matrix.zero_mul, sub_eq_zero] at h
  exact h.symm

omit [Fintype K] [DecidableEq K] [DecidableEq R] in
/-- **What hiding costs**: `rest (prec W A)⁻¹ Hᵀ`. If the rows of `H` are independent, this is the covariance that the observation leaves. -/
theorem full_sub_seen (hW : W.PosDef) (hA : Function.Injective A.mulVec) : fullMetric W A J - seenMetric W A H J = (Aᵀ * W * J)ᵀ * rest (prec W A)⁻¹ Hᵀ * (Aᵀ * W * J) := by
  have h2 := symm_of (prec_posDef hW hA).inv
  rw [full_eq J hW hA, rest, Matrix.mul_sub, Matrix.sub_mul, seenMetric, mid, show prec (prec W A)⁻¹ Hᵀ = H * (prec W A)⁻¹ * Hᵀ by rw [prec, transpose_transpose]]
  simp only [transpose_mul, transpose_transpose, h2, Matrix.mul_assoc]

omit [Fintype K] [DecidableEq K] in
/-- **The local metric is never smaller than the exact one**, with hidden variables or without. -/
theorem local_sub_seen (hW : W.PosDef) (hA : Function.Injective A.mulVec) (hH : Function.Injective Hᵀ.mulVec) : (localMetric W J - seenMetric W A H J).PosSemidef := by
  have h1 := (rest_posSemidef hW hA).conjTranspose_mul_mul_same J
  have h2 := (rest_posSemidef (prec_posDef hW hA).inv hH).conjTranspose_mul_mul_same (Aᵀ * W * J)
  rw [conjTranspose_eq_transpose_of_trivial, ← local_sub_full J hW hA] at h1
  rw [conjTranspose_eq_transpose_of_trivial, ← full_sub_seen J hW hA] at h2
  have := h1.add h2
  rwa [sub_add_sub_cancel] at this

end Metrics

/-! ### One loop of differences -/

section Loop

variable {n : ℕ}

/-- A loop of `n + 1` variables: the residual `none` is the first variable, `some a` is the difference of the variables `a + 1` and `a`. -/
def loop (n : ℕ) : Matrix (Option (Fin (n + 1))) (Fin (n + 1)) ℝ := fun r v => match r with
  | none => if v = 0 then 1 else 0
  | some a => (if v = a + 1 then 1 else 0) - if v = a then 1 else 0

theorem loop_mulVec (x : Fin (n + 1) → ℝ) (r : Option (Fin (n + 1))) : (loop n *ᵥ x) r = match r with
    | none => x 0
    | some a => x (a + 1) - x a := by
  rcases r with _ | a <;> simp [mulVec, dotProduct, loop, sub_mul, Finset.sum_sub_distrib]

theorem loop_injective : Function.Injective (loop n).mulVec := by
  have h : ∀ x, loop n *ᵥ x = 0 → x = 0 := fun x hx => by
    have h0 : x 0 = 0 := by have := congrFun hx none; rwa [loop_mulVec] at this
    funext a
    induction a using Fin.induction with
    | zero => exact h0
    | succ a ih =>
      have h1 := congrFun hx (some a.castSucc)
      rw [loop_mulVec] at h1
      simp only [Fin.coeSucc_eq_succ, ih, Pi.zero_apply, sub_zero] at h1
      exact h1
  intro x y hxy
  have := h (x - y) (by rw [mulVec_sub]; exact sub_eq_zero.2 hxy)
  exact sub_eq_zero.1 this

/-- **One loop**: the error of the local metric between any two edges is one over the sum of the variances `q` along the loop, and zero for the anchor. -/
theorem loop_rest {q : Option (Fin (n + 1)) → ℝ} (hq : ∀ r, 0 < q r) (r s : Option (Fin (n + 1))) :
    rest (diagonal fun r => (q r)⁻¹) (loop n) r s = if r = none ∨ s = none then 0 else (∑ a, q (some a))⁻¹ := by
  have hW : (diagonal fun r => (q r)⁻¹).PosDef := PosDef.diagonal fun r => inv_pos.2 (hq r)
  have hi : (diagonal fun r => (q r)⁻¹)⁻¹ = diagonal q := by
    refine inv_eq_right_inv ?_
    rw [diagonal_mul_diagonal, ← diagonal_one]
    exact congrArg _ (funext fun r => inv_mul_cancel₀ (hq r).ne')
  obtain ⟨k, hk⟩ : ∃ k : Option (Fin (n + 1)) → ℝ, k = fun r => if r = none then 0 else 1 := ⟨_, rfl⟩
  have h0 : k ≠ 0 := fun h => by have := congrFun h (some 0); simp [hk] at this
  have h1 : k ᵥ* loop n = 0 := by
    refine dotProduct_eq_zero _ fun x => ?_
    rw [← dotProduct_mulVec]
    simp only [dotProduct, Fintype.sum_option, loop_mulVec, hk]
    have := Equiv.sum_comp (Equiv.addRight (1 : Fin (n + 1))) x
    simp only [Equiv.coe_addRight] at this
    simp [Finset.sum_sub_distrib, this]
  rw [rest_one hW loop_injective (by simp) h0 h1, hi]
  have h2 : k ⬝ᵥ diagonal q *ᵥ k = ∑ a, q (some a) := by simp [dotProduct, mulVec_diagonal, Fintype.sum_option, hk]
  rw [h2]
  rcases r with _ | r <;> rcases s with _ | s <;> simp [vecMulVec_apply, hk]

end Loop

/-! ### Steps with the local metric -/

section Steps

variable (M : Matrix O K ℝ) (P : Matrix O O ℝ) (D : Matrix K K ℝ) (y : O → ℝ)

/-- Minus the logarithm of the evidence of a linear model `y ≈ M θ` with the precision `P`, up to a constant. -/
noncomputable def loss (θ : K → ℝ) : ℝ := 1 / 2 * ((y - M *ᵥ θ) ⬝ᵥ P *ᵥ (y - M *ᵥ θ))

/-- Minus the gradient of the loss. -/
def descent (θ : K → ℝ) : K → ℝ := Mᵀ *ᵥ (P *ᵥ (y - M *ᵥ θ))

/-- A step of size one with the metric `D`. -/
noncomputable def step (θ : K → ℝ) : K → ℝ := θ + D⁻¹ *ᵥ descent M P y θ

variable {M P D}

omit [DecidableEq O] [DecidableEq K] in
theorem loss_add (hP : Pᵀ = P) (θ d : K → ℝ) : loss M P y (θ + d) = loss M P y θ - d ⬝ᵥ descent M P y θ + 1 / 2 * (d ⬝ᵥ (Mᵀ * P * M) *ᵥ d) := by
  have h1 : y - M *ᵥ (θ + d) = (y - M *ᵥ θ) - M *ᵥ d := by rw [mulVec_add]; abel
  have h2 : ∀ u, (M *ᵥ d) ⬝ᵥ P *ᵥ u = d ⬝ᵥ Mᵀ *ᵥ (P *ᵥ u) := fun u => by rw [dotProduct_mulVec d, vecMul_transpose]
  have h3 : ∀ u, u ⬝ᵥ P *ᵥ (M *ᵥ d) = (M *ᵥ d) ⬝ᵥ P *ᵥ u := fun u => by rw [dotProduct_mulVec, ← mulVec_transpose, hP, dotProduct_comm]
  rw [loss, loss, h1, mulVec_sub, sub_dotProduct, dotProduct_sub, dotProduct_sub, h3, h2, h2, descent, ← mulVec_mulVec, ← mulVec_mulVec]; ring

omit [DecidableEq O] in
/-- **A step with a metric that is not smaller than the exact one lowers the loss**, by at least half the squared length of the gradient. -/
theorem step_loss (hP : Pᵀ = P) (hD : D.PosDef) (h : (D - Mᵀ * P * M).PosSemidef) (θ : K → ℝ) :
    loss M P y (step M P D y θ) ≤ loss M P y θ - 1 / 2 * (descent M P y θ ⬝ᵥ D⁻¹ *ᵥ descent M P y θ) := by
  rw [step, loss_add y hP]
  generalize descent M P y θ = u
  have h1 := h.dotProduct_mulVec_nonneg (D⁻¹ *ᵥ u)
  rw [star_trivial, sub_mulVec, dotProduct_sub, mulVec_mulVec _ D, mul_nonsing_inv _ (unit_of hD), one_mulVec, dotProduct_comm _ u] at h1
  rw [dotProduct_comm _ u]
  linarith

theorem coord_sq_le (hD : D.PosDef) (u : K → ℝ) (a : K) : u a ^ 2 ≤ D a a * (u ⬝ᵥ D⁻¹ *ᵥ u) := by
  have h0 : 0 < D a a := hD.diag_pos
  have h1 := hD.inv.posSemidef.dotProduct_mulVec_nonneg (u - (u a / D a a) • D.col a)
  have e : D⁻¹ *ᵥ D.col a = Pi.single a 1 := by rw [← mulVec_single_one, mulVec_mulVec, nonsing_inv_mul _ (unit_of hD), one_mulVec]
  have e2 : D.col a ⬝ᵥ D⁻¹ *ᵥ u = u a := by rw [dotProduct_mulVec, ← mulVec_transpose, symm_of hD.inv, e, single_dotProduct, one_mul]
  rw [star_trivial, mulVec_sub, mulVec_smul, e, sub_dotProduct, dotProduct_sub, dotProduct_sub, smul_dotProduct, smul_dotProduct, e2, dotProduct_smul, dotProduct_smul, dotProduct_single, dotProduct_single, col_apply] at h1
  simp only [smul_eq_mul, mul_one] at h1
  have e3 : u ⬝ᵥ D⁻¹ *ᵥ u - u a / D a a * u a - (u a / D a a * u a - u a / D a a * (u a / D a a * D a a)) = u ⬝ᵥ D⁻¹ *ᵥ u - u a ^ 2 / D a a := by field_simp; ring
  rw [e3, sub_nonneg, div_le_iff₀ h0] at h1
  linarith

omit [DecidableEq O] in
/-- **The gradient goes to zero** along steps of size one with such a metric. For the local metric see `local_sub_seen`. -/
theorem steps_gradient (hP : P.PosSemidef) (hD : D.PosDef) (h : (D - Mᵀ * P * M).PosSemidef) (θ : K → ℝ) :
    Tendsto (fun k : ℕ => descent M P y ((step M P D y)^[k] θ)) atTop (𝓝 0) := by
  have hs : Pᵀ = P := by have := hP.isHermitian; rwa [IsHermitian, conjTranspose_eq_transpose_of_trivial] at this
  obtain ⟨u, hu⟩ : ∃ u : ℕ → K → ℝ, u = fun k => descent M P y ((step M P D y)^[k] θ) := ⟨_, rfl⟩
  have h0 : ∀ θ, 0 ≤ loss M P y θ := fun θ => by have := hP.dotProduct_mulVec_nonneg (y - M *ᵥ θ); rw [star_trivial] at this; rw [loss]; linarith
  have h1 : ∀ k, 0 ≤ u k ⬝ᵥ D⁻¹ *ᵥ u k := fun k => by simpa using hD.inv.posSemidef.dotProduct_mulVec_nonneg (u k)
  have h2 : ∀ N, ∑ k ∈ Finset.range N, u k ⬝ᵥ D⁻¹ *ᵥ u k ≤ 2 * (loss M P y θ - loss M P y ((step M P D y)^[N] θ)) := fun N => by
    induction N with
    | zero => simp
    | succ N ih =>
      have := step_loss y hs hD h ((step M P D y)^[N] θ)
      rw [Finset.sum_range_succ, Function.iterate_succ_apply']
      simp only [hu] at ih ⊢
      linarith
  have h3 : Summable fun k => u k ⬝ᵥ D⁻¹ *ᵥ u k := summable_of_sum_range_le h1 fun N => (h2 N).trans (by linarith [h0 ((step M P D y)^[N] θ)] : _ ≤ 2 * loss M P y θ)
  rw [← hu, tendsto_pi_nhds]
  intro a
  have h4 : Tendsto (fun k => u k a ^ 2) atTop (𝓝 0) := by
    refine squeeze_zero (fun k => sq_nonneg _) (fun k => coord_sq_le hD (u k) a) ?_
    simpa using h3.tendsto_atTop_zero.const_mul (D a a)
  have h5 := h4.sqrt
  simp only [Real.sqrt_sq_eq_abs, Real.sqrt_zero] at h5
  exact (tendsto_zero_iff_abs_tendsto_zero _).2 h5

/-- **One step is enough**, if the parameters are the offsets of the residuals: the mean of the observation is then the data, for any number of loops and with hidden variables. -/
theorem one_step {W : Matrix R R ℝ} {A : Matrix R V ℝ} {H : Matrix O V ℝ} (hW : W.PosDef) (hA : Function.Injective A.mulVec) (hH : Function.Injective Hᵀ.mulVec) (y : O → ℝ) (θ : R → ℝ) :
    (H * mid W A) *ᵥ step (H * mid W A) (H * (prec W A)⁻¹ * Hᵀ)⁻¹ W y θ = y := by
  have hp := prec_posDef hW hA
  have e1 : H * mid W A * W⁻¹ * (H * mid W A)ᵀ = H * (prec W A)⁻¹ * Hᵀ := by
    rw [mid, show H * ((prec W A)⁻¹ * Aᵀ * W) * W⁻¹ * (H * ((prec W A)⁻¹ * Aᵀ * W))ᵀ = H * (prec W A)⁻¹ * Aᵀ * (W * W⁻¹) * (H * ((prec W A)⁻¹ * Aᵀ * W))ᵀ by simp only [Matrix.mul_assoc],
      mul_nonsing_inv _ (unit_of hW), Matrix.mul_one, transpose_mul, transpose_mul, transpose_mul, transpose_transpose, symm_of hW, symm_of hp.inv]
    rw [show H * (prec W A)⁻¹ * Aᵀ * (W * (A * (prec W A)⁻¹) * Hᵀ) = H * ((prec W A)⁻¹ * prec W A) * (prec W A)⁻¹ * Hᵀ by simp only [prec, Matrix.mul_assoc], nonsing_inv_mul _ (unit_of hp), Matrix.mul_one]
  rw [step, descent, mulVec_add, mulVec_mulVec, mulVec_mulVec, mulVec_mulVec, e1, mul_nonsing_inv _ (unit_of (cov_posDef hW hA hH)), one_mulVec]; abel

end Steps

end Lenticulum.FisherGaussian
