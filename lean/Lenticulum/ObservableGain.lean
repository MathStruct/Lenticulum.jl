import Lenticulum.ApproximateContact
import Mathlib.Analysis.Calculus.InverseFunctionTheorem.FDeriv
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.Normed.Module.FiniteDimension
import Mathlib.Analysis.SpecialFunctions.Pow.Continuity
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Tactic

/-!
# The error of an observable when relations are composed

Vault note: `Observable Error Under Composition` (backlog V126), with `RQ-010` and `RQ-017`. Relations are given by residuals on one shared state `w`:
`F i w = 0` is the true relation `i`, `M i` the model of it, `N i` what the inference scheme solves. `ws` is a true answer, `w` the returned state and
`h` the observable.

* `error_split`: `M i ws - M i w` is the sum of the model, the inference and the solver error. No linearisation.
* `IsCertificate`, `observable_signed`, `observable_error`: maps `W i` with `C ≈ ∑ W i ∘ A i` turn the errors of the factors into the error of the observable.
* `state_error`, `certified_bound`: a bound on the state, and the bound that `bench/observable_gain.jl` evaluates.
* `exists_answer`: a true relation that is close to its linearisation has exactly one answer near `w`.
* `local_gain_le`, `le_local_gain`: near a regular point the gain is `‖W‖` up to any `ε`, and with an invertible derivative no smaller number will do.
* `Transversal`, `composition_gain`, `answers_persist`: two relations that meet transversally.
* `chain_certificate`: the gains of a chain are products of the local ones. `graph_certificate_iff`: two graphs have a gain exactly if their slopes differ.
* `no_gain_of_contact`, `gain_of_contact`: at contact of order `k` an observable that moves like `|x - x₀| ^ j` has no gain if `j < k`, and one if it moves at most like `|x - x₀| ^ k`.
-/

open Filter Topology Metric Set

namespace Lenticulum.ObservableGain

/-! ### Three errors and the bound from a certificate -/

section Certificate

variable {ι : Type*} [Fintype ι] {E H : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup H] [NormedSpace ℝ H]
  {G : ι → Type*} [∀ i, NormedAddCommGroup (G i)] [∀ i, NormedSpace ℝ (G i)]

/-- The model error of factor `i`, seen at a true answer. -/
def modelError (F M : ∀ i, E → G i) (ws : E) (i : ι) : G i := M i ws - F i ws

/-- The inference error of factor `i`: the scheme solves `N` in place of the model `M`. Seen at the returned state. -/
def inferenceError (M N : ∀ i, E → G i) (w : E) (i : ι) : G i := N i w - M i w

/-- The solver error of factor `i`: what is left of the equations it was asked to solve. -/
def solverError (N : ∀ i, E → G i) (w : E) (i : ι) : G i := -N i w

omit [Fintype ι] [NormedAddCommGroup E] [NormedSpace ℝ E] [∀ i, NormedSpace ℝ (G i)] in
/-- **The three errors add up** to the difference of the model's residuals, exactly. -/
theorem error_split {F M N : ∀ i, E → G i} {ws w : E} (hF : ∀ i, F i ws = 0) (i : ι) :
    M i ws - M i w = modelError F M ws i + inferenceError M N w i + solverError N w i := by
  rw [modelError, inferenceError, solverError, hF]; abel

/-- `W` reads the linear observable `C` off the linearised factors `A i`, up to a defect `η`. With `η = 0` this is an exact dual solution. -/
def IsCertificate (A : ∀ i, E →L[ℝ] G i) (C : E →L[ℝ] H) (W : ∀ i, G i →L[ℝ] H) (η : ℝ) : Prop :=
  ∀ v, ‖C v - ∑ i, W i (A i v)‖ ≤ η * ‖v‖

variable {A : ∀ i, E →L[ℝ] G i} {C : E →L[ℝ] H} {W : ∀ i, G i →L[ℝ] H} {F M N : ∀ i, E → G i} {h : E → H} {ws w : E} {η : ℝ}

/-- **The signed first-order formula with its remainder**: `h ws - h w ≈ ∑ W i (M i ws - M i w)`. `R` bounds the curvature of the factors, weighted by
their gains, and `R₀` that of the observable. -/
theorem observable_signed {R R₀ : ℝ} (hW : IsCertificate A C W η) (hM : ∑ i, ‖W i‖ * ‖M i ws - M i w - A i (ws - w)‖ ≤ R)
    (hh : ‖h ws - h w - C (ws - w)‖ ≤ R₀) : ‖h ws - h w - ∑ i, W i (M i ws - M i w)‖ ≤ R₀ + η * ‖ws - w‖ + R := by
  have e : h ws - h w - ∑ i, W i (M i ws - M i w) = (h ws - h w - C (ws - w)) + (C (ws - w) - ∑ i, W i (A i (ws - w)))
      - ∑ i, W i (M i ws - M i w - A i (ws - w)) := by
    simp only [map_sub (W _) _ (A _ (ws - w)), Finset.sum_sub_distrib]; abel
  rw [e]
  refine (norm_sub_le _ _).trans (add_le_add ((norm_add_le _ _).trans (add_le_add hh (hW _))) (((norm_sum_le _ _).trans ?_).trans hM))
  exact Finset.sum_le_sum fun i _ => (W i).le_opNorm _

/-- **The error of the observable, by factor and by source.** `m`, `a` and `s` bound the model, inference and solver errors; `‖W i‖` is the gain of factor `i`. -/
theorem observable_error {R R₀ : ℝ} {m a s : ι → ℝ} (hW : IsCertificate A C W η) (hF : ∀ i, F i ws = 0) (hm : ∀ i, ‖modelError F M ws i‖ ≤ m i)
    (ha : ∀ i, ‖inferenceError M N w i‖ ≤ a i) (hs : ∀ i, ‖solverError N w i‖ ≤ s i)
    (hM : ∑ i, ‖W i‖ * ‖M i ws - M i w - A i (ws - w)‖ ≤ R) (hh : ‖h ws - h w - C (ws - w)‖ ≤ R₀) :
    ‖h ws - h w‖ ≤ ∑ i, ‖W i‖ * m i + ∑ i, ‖W i‖ * a i + ∑ i, ‖W i‖ * s i + (R₀ + η * ‖ws - w‖ + R) := by
  have h1 := observable_signed hW hM hh
  have h2 : ‖∑ i, W i (M i ws - M i w)‖ ≤ ∑ i, ‖W i‖ * m i + ∑ i, ‖W i‖ * a i + ∑ i, ‖W i‖ * s i := by
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun i _ => ((W i).le_opNorm _).trans ?_)
    rw [error_split (N := N) hF, ← mul_add, ← mul_add]
    exact mul_le_mul_of_nonneg_left (norm_add₃_le.trans (add_le_add (add_le_add (hm i) (ha i)) (hs i))) (norm_nonneg _)
  have h3 := norm_le_norm_add_norm_sub' (h ws - h w) (∑ i, W i (M i ws - M i w))
  linarith

/-- **A bound on the state** from the smallest singular value `1 / K` of the linearisation, while `K` times the curvature `c` stays below 1. -/
theorem state_error {G' : Type*} [NormedAddCommGroup G'] [NormedSpace ℝ G'] {B : E →L[ℝ] G'} {f : E → G'} {K c : ℝ} (hK0 : 0 ≤ K) (hK : ∀ v, ‖v‖ ≤ K * ‖B v‖)
    (hf : ‖f ws - f w - B (ws - w)‖ ≤ c * ‖ws - w‖) (hc : K * c < 1) : ‖ws - w‖ ≤ K * ‖f ws - f w‖ / (1 - K * c) := by
  rw [le_div_iff₀ (by linarith)]
  have h1 : ‖B (ws - w)‖ ≤ ‖f ws - f w‖ + c * ‖ws - w‖ := by
    have := norm_sub_norm_le (B (ws - w)) (f ws - f w)
    rw [norm_sub_rev (B _)] at this
    linarith
  nlinarith [hK (ws - w), mul_le_mul_of_nonneg_left h1 hK0]

/-- **The bound that the script computes.** `K` bounds the inverse of the stacked linearisation in the Euclidean norm, `Λ`, `L` and `L₀` are quadratic
curvature bounds between `w` and an answer `ws` at most `ρ` away, `δ i` bounds the three errors of factor `i` together. If `2 K Λ ρ ≤ 1`, every such answer
is within `2 K δ` of `w`, and the observable is known to the stated accuracy. That an answer exists is not claimed. -/
theorem certified_bound {K Λ L L₀ ρ : ℝ} {δ : ι → ℝ} (hW : IsCertificate A C W η) (hη : 0 ≤ η) (hK0 : 0 ≤ K) (hΛ : 0 ≤ Λ) (hL : 0 ≤ L) (hL₀ : 0 ≤ L₀)
    (hK : ∀ v, ‖v‖ ≤ K * √(∑ i, ‖A i v‖ ^ 2)) (hδ : ∀ i, ‖M i ws - M i w‖ ≤ δ i)
    (h1 : √(∑ i, ‖M i ws - M i w - A i (ws - w)‖ ^ 2) ≤ Λ * ‖ws - w‖ ^ 2) (h2 : ∑ i, ‖W i‖ * ‖M i ws - M i w - A i (ws - w)‖ ≤ L * ‖ws - w‖ ^ 2)
    (h3 : ‖h ws - h w - C (ws - w)‖ ≤ L₀ * ‖ws - w‖ ^ 2) (hρ : ‖ws - w‖ ≤ ρ) (hsmall : 2 * K * Λ * ρ ≤ 1) :
    ‖ws - w‖ ≤ 2 * K * √(∑ i, δ i ^ 2) ∧
      ‖h ws - h w‖ ≤ ∑ i, ‖W i‖ * δ i + η * (2 * K * √(∑ i, δ i ^ 2)) + (L₀ + L) * (2 * K * √(∑ i, δ i ^ 2)) ^ 2 := by
  have hδ' : √(∑ i, ‖M i ws - M i w‖ ^ 2) ≤ √(∑ i, δ i ^ 2) :=
    Real.sqrt_le_sqrt (Finset.sum_le_sum fun i _ => pow_le_pow_left₀ (norm_nonneg _) (hδ i) 2)
  have hr : ‖ws - w‖ ≤ 2 * K * √(∑ i, δ i ^ 2) := by
    let B : E →L[ℝ] PiLp 2 G := (PiLp.continuousLinearEquiv 2 ℝ G).symm.toContinuousLinearMap ∘L ContinuousLinearMap.pi A
    let f : E → PiLp 2 G := fun x => WithLp.toLp 2 fun i => M i x
    have hB : ∀ v, ‖v‖ ≤ K * ‖B v‖ := fun v => by rw [PiLp.norm_eq_of_L2]; exact hK v
    have hf : ‖f ws - f w - B (ws - w)‖ ≤ (Λ * ‖ws - w‖) * ‖ws - w‖ := by
      rw [PiLp.norm_eq_of_L2]; refine le_of_le_of_eq h1 (by ring)
    have hc : K * (Λ * ‖ws - w‖) ≤ 1 / 2 := by nlinarith [mul_le_mul_of_nonneg_left hρ (mul_nonneg hK0 hΛ)]
    have h4 := state_error hK0 hB hf (by linarith)
    have h5 : ‖f ws - f w‖ ≤ √(∑ i, δ i ^ 2) := by rw [PiLp.norm_eq_of_L2]; exact hδ'
    refine h4.trans ?_
    rw [div_le_iff₀ (by linarith)]
    have h6 := mul_le_mul_of_nonneg_left h5 hK0
    have h7 : 0 ≤ K * √(∑ i, δ i ^ 2) := mul_nonneg hK0 (Real.sqrt_nonneg _)
    nlinarith
  refine ⟨hr, ?_⟩
  have h4 := observable_signed hW h2 h3
  have h5 : ‖∑ i, W i (M i ws - M i w)‖ ≤ ∑ i, ‖W i‖ * δ i :=
    (norm_sum_le _ _).trans (Finset.sum_le_sum fun i _ => ((W i).le_opNorm _).trans (mul_le_mul_of_nonneg_left (hδ i) (norm_nonneg _)))
  have h6 := norm_le_norm_add_norm_sub' (h ws - h w) (∑ i, W i (M i ws - M i w))
  have h7 := mul_le_mul_of_nonneg_left hr hη
  have h8 := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) hr 2) (add_nonneg hL₀ hL)
  linarith

/-- A lower bound `τ` of the singular values from `Aᵀ A - τ² ≥ 0`, the test that a sparse Cholesky factorisation makes. -/
theorem sq_mul_le_of_gram {m n : Type*} [Fintype m] [Fintype n] [DecidableEq n] {A : Matrix m n ℝ} {τ : ℝ}
    (hA : (A.transpose * A - τ ^ 2 • (1 : Matrix n n ℝ)).PosSemidef) (v : n → ℝ) : τ ^ 2 * (v ⬝ᵥ v) ≤ A.mulVec v ⬝ᵥ A.mulVec v := by
  have h := hA.dotProduct_mulVec_nonneg v
  rw [Matrix.sub_mulVec, dotProduct_sub, Matrix.smul_mulVec, Matrix.one_mulVec, dotProduct_smul, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec,
    Matrix.vecMul_transpose] at h
  simpa using h

end Certificate

/-! ### Existence, and the local gain -/

section Local

variable {E G H : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup G] [NormedSpace ℝ G] [NormedAddCommGroup H] [NormedSpace ℝ H]

/-- **A true answer exists, and only one in the ball**, if the true relation `F` differs from an invertible linearisation by a map with the Lipschitz constant `c`
on the ball, and its residual at `w` is small against the radius. -/
theorem exists_answer [CompleteSpace E] (A : E ≃L[ℝ] G) {F : E → G} {w : E} {K c ρ : ℝ} (hK0 : 0 < K) (hc0 : 0 ≤ c) (hK : ∀ y, ‖A.symm y‖ ≤ K * ‖y‖)
    (hF : ∀ x ∈ closedBall w ρ, ∀ y ∈ closedBall w ρ, ‖F x - F y - A (x - y)‖ ≤ c * ‖x - y‖) (hc : K * c < 1) (hρ : K * ‖F w‖ ≤ (1 - K * c) * ρ) :
    ∃ ws ∈ closedBall w ρ, F ws = 0 ∧ ‖ws - w‖ ≤ K * ‖F w‖ / (1 - K * c) ∧ ∀ y ∈ closedBall w ρ, F y = 0 → y = ws := by
  have hq : 0 < 1 - K * c := by linarith
  have hr0 : 0 ≤ K * ‖F w‖ / (1 - K * c) := by positivity
  have hrρ : K * ‖F w‖ / (1 - K * c) ≤ ρ := by rw [div_le_iff₀ hq]; linarith
  let inv : (A : E →L[ℝ] G).NonlinearRightInverse :=
    { toFun := A.symm, nnNorm := ⟨K, hK0.le⟩, bound' := hK, right_inv' := A.apply_symm_apply }
  have hap : ApproximatesLinearOn F (A : E →L[ℝ] G) (closedBall w ρ) ⟨c, hc0⟩ := fun x hx y hy => hF x hx y hy
  obtain ⟨ws, hws, h0⟩ := hap.surjOn_closedBall_of_nonlinearRightInverse inv hr0 (closedBall_subset_closedBall hrρ)
    (show (0 : G) ∈ _ by
      rw [mem_closedBall, dist_zero_left]
      change ‖F w‖ ≤ (K⁻¹ - c) * (K * ‖F w‖ / (1 - K * c))
      apply le_of_eq
      field_simp)
  have hws' := closedBall_subset_closedBall hrρ hws
  refine ⟨ws, hws', h0, by rwa [mem_closedBall, dist_eq_norm] at hws, fun y hy hy0 => ?_⟩
  have h1 := state_error (B := (A : E →L[ℝ] G)) (f := F) hK0.le (fun v => by simpa using hK (A v)) (hF y hy ws hws') hc
  rw [hy0, h0, sub_zero, norm_zero, mul_zero, zero_div] at h1
  exact sub_eq_zero.1 (norm_le_zero_iff.1 h1)

variable {A : E →L[ℝ] G} {C : E →L[ℝ] H} {W : G →L[ℝ] H} {M : E → G} {h : E → H} {w₀ : E}

/-- **The local gain bound.** Near a point where the linearisation is bounded below, the observable moves by at most `‖W‖ + ε` times the residual. -/
theorem local_gain_le {K : ℝ} (hK : ∀ v, ‖v‖ ≤ K * ‖A v‖) (hW : ∀ v, W (A v) = C v) (hM : HasStrictFDerivAt M A w₀) (hh : HasStrictFDerivAt h C w₀)
    {ε : ℝ} (hε : 0 < ε) : ∀ᶠ p : E × E in 𝓝 (w₀, w₀), ‖h p.1 - h p.2‖ ≤ (‖W‖ + ε) * ‖M p.1 - M p.2‖ := by
  set K' := max K 1
  have hK1 : 1 ≤ K' := le_max_right _ _
  have hK' : ∀ v, ‖v‖ ≤ K' * ‖A v‖ := fun v => (hK v).trans (mul_le_mul_of_nonneg_right (le_max_left _ _) (norm_nonneg _))
  have hw := norm_nonneg W
  set c := min (1 / (2 * K')) (ε / (2 * K' * (‖W‖ + 1)))
  have hc : 0 < c := by positivity
  have c1 : K' * c ≤ 1 / 2 := by
    calc K' * c ≤ K' * (1 / (2 * K')) := mul_le_mul_of_nonneg_left (min_le_left _ _) (by linarith)
      _ = 1 / 2 := by field_simp
  have c2 : (‖W‖ + 1) * c * (2 * K') ≤ ε := by
    calc (‖W‖ + 1) * c * (2 * K') ≤ (‖W‖ + 1) * (ε / (2 * K' * (‖W‖ + 1))) * (2 * K') := by gcongr; exact min_le_right _ _
      _ = ε := by field_simp
  filter_upwards [hM.isLittleO.bound hc, hh.isLittleO.bound hc] with p h1 h2
  have h3 := state_error (by linarith) hK' h1 (by linarith)
  have h4 : ‖p.1 - p.2‖ ≤ 2 * K' * ‖M p.1 - M p.2‖ := by
    refine h3.trans ?_
    rw [div_le_iff₀ (by linarith)]
    nlinarith [mul_nonneg (by linarith : 0 ≤ K') (norm_nonneg (M p.1 - M p.2))]
  have h5 : ‖C (p.1 - p.2)‖ ≤ ‖W‖ * (‖M p.1 - M p.2‖ + c * ‖p.1 - p.2‖) := by
    rw [← hW]
    refine (W.le_opNorm _).trans (mul_le_mul_of_nonneg_left ?_ hw)
    have := norm_sub_norm_le (A (p.1 - p.2)) (M p.1 - M p.2)
    rw [norm_sub_rev (A _)] at this
    linarith
  have h6 := norm_le_norm_add_norm_sub' (h p.1 - h p.2) (C (p.1 - p.2))
  have h7 := mul_le_mul_of_nonneg_left h4 (by positivity : 0 ≤ (‖W‖ + 1) * c)
  have h8 := mul_le_mul_of_nonneg_right c2 (norm_nonneg (M p.1 - M p.2))
  nlinarith

/-- **No smaller gain.** If the linearisation is invertible, a number `g` that bounds the observable by the residual near `w₀` is at least `‖C A⁻¹‖`. -/
theorem le_local_gain [CompleteSpace E] {A : E ≃L[ℝ] G} (hM : HasStrictFDerivAt M (A : E →L[ℝ] G) w₀) (hh : HasStrictFDerivAt h C w₀) {g : ℝ} (hg0 : 0 ≤ g)
    (hg : ∀ᶠ w in 𝓝 w₀, ‖h w - h w₀‖ ≤ g * ‖M w - M w₀‖) : ‖C ∘L (A.symm : G →L[ℝ] E)‖ ≤ g := by
  have hinv := hM.to_localInverse
  have hval : hM.localInverse M A w₀ (M w₀) = w₀ := hM.localInverse_apply_image
  have hd : HasFDerivAt (h ∘ hM.localInverse M A w₀) (C ∘L (A.symm : G →L[ℝ] E)) (M w₀) := by
    refine HasFDerivAt.comp _ ?_ hinv.hasFDerivAt
    rw [hval]; exact hh.hasFDerivAt
  have hcont : Tendsto (hM.localInverse M A w₀) (𝓝 (M w₀)) (𝓝 w₀) := by
    have := hinv.hasFDerivAt.continuousAt.tendsto
    rwa [hval] at this
  refine hd.le_of_lip' hg0 ?_
  filter_upwards [hcont.eventually hg, hM.eventually_right_inverse] with y h1 h2
  rw [h2] at h1
  simpa only [Function.comp_apply, hval] using h1

end Local

/-! ### Two relations -/

section Two

variable {E G₁ G₂ H : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup G₁] [NormedSpace ℝ G₁] [NormedAddCommGroup G₂] [NormedSpace ℝ G₂]
  [NormedAddCommGroup H] [NormedSpace ℝ H]

/-- Two relations with the derivatives `A₁` and `A₂` meet transversally: their tangent spaces `ker A₁` and `ker A₂` span the state. -/
def Transversal (A₁ : E →L[ℝ] G₁) (A₂ : E →L[ℝ] G₂) : Prop := LinearMap.ker A₁.toLinearMap ⊔ LinearMap.ker A₂.toLinearMap = ⊤

/-- The answer is isolated to first order: no tangent direction is common to both relations. -/
def Isolated (A₁ : E →L[ℝ] G₁) (A₂ : E →L[ℝ] G₂) : Prop := LinearMap.ker A₁.toLinearMap ⊓ LinearMap.ker A₂.toLinearMap = ⊥

variable {A₁ : E →L[ℝ] G₁} {A₂ : E →L[ℝ] G₂}

/-- For relations that are regular by themselves, transversality is that the stacked derivative is onto. -/
theorem transversal_iff (h₁ : Function.Surjective A₁) (h₂ : Function.Surjective A₂) : Transversal A₁ A₂ ↔ Function.Surjective (A₁.prod A₂) := by
  constructor
  · rintro h ⟨a, b⟩
    obtain ⟨u, rfl⟩ := h₁ a
    obtain ⟨v, rfl⟩ := h₂ b
    have hm : v - u ∈ LinearMap.ker A₁.toLinearMap ⊔ LinearMap.ker A₂.toLinearMap := by rw [h]; trivial
    obtain ⟨p, hp, q, hq, hpq⟩ := Submodule.mem_sup.1 hm
    have hp' : A₁ p = 0 := hp
    have hq' : A₂ q = 0 := hq
    refine ⟨u + p, Prod.ext ?_ ?_⟩
    · simp [hp']
    · rw [show u + p = v - q by rw [eq_sub_iff_add_eq, add_assoc, hpq]; abel]
      simp [hq']
  · intro h
    rw [Transversal, eq_top_iff]
    intro v _
    obtain ⟨p, hp⟩ := h (0, A₂ v)
    have h1 : A₁ p = 0 := congrArg Prod.fst hp
    have h2 : A₂ p = A₂ v := congrArg Prod.snd hp
    refine Submodule.mem_sup.2 ⟨p, h1, v - p, ?_, by abel⟩
    change A₂ (v - p) = 0
    rw [map_sub, h2, sub_self]

theorem isolated_iff : Isolated A₁ A₂ ↔ Function.Injective (A₁.prod A₂) := by
  rw [Isolated, ← LinearMap.ker_prod]
  exact LinearMap.ker_eq_bot (f := (A₁.prod A₂).toLinearMap)

/-- **With as many equations as unknowns the two conditions agree.** -/
theorem isolated_iff_transversal [FiniteDimensional ℝ E] [FiniteDimensional ℝ G₁] [FiniteDimensional ℝ G₂]
    (hdim : Module.finrank ℝ E = Module.finrank ℝ G₁ + Module.finrank ℝ G₂) (h₁ : Function.Surjective A₁) (h₂ : Function.Surjective A₂) :
    Isolated A₁ A₂ ↔ Transversal A₁ A₂ := by
  rw [isolated_iff, transversal_iff h₁ h₂]
  exact LinearMap.injective_iff_surjective_of_finrank_eq_finrank (f := (A₁.prod A₂).toLinearMap) (by rw [hdim, Module.finrank_prod])

/-- **When an observable has a gain at all**, to first order: exactly if it is constant along the directions that both relations leave open. -/
theorem exists_certificate_iff [FiniteDimensional ℝ G₁] [FiniteDimensional ℝ G₂] {C : E →L[ℝ] H} :
    (∃ (W₁ : G₁ →L[ℝ] H) (W₂ : G₂ →L[ℝ] H), ∀ v, W₁ (A₁ v) + W₂ (A₂ v) = C v) ↔
      LinearMap.ker A₁.toLinearMap ⊓ LinearMap.ker A₂.toLinearMap ≤ LinearMap.ker C.toLinearMap := by
  constructor
  · rintro ⟨W₁, W₂, h⟩ v ⟨h1, h2⟩
    have h1' : A₁ v = 0 := h1
    have h2' : A₂ v = 0 := h2
    change C v = 0
    rw [← h, h1', h2', map_zero, map_zero, add_zero]
  · intro h
    rw [← LinearMap.ker_prod] at h
    let B := A₁.toLinearMap.prod A₂.toLinearMap
    let f : LinearMap.range B →ₗ[ℝ] H := (LinearMap.ker B).liftQ C.toLinearMap h ∘ₗ B.quotKerEquivRange.symm.toLinearMap
    obtain ⟨L, hL⟩ := f.exists_extend
    have hLB : ∀ v, L (B v) = C v := fun v => by
      have h1 := LinearMap.congr_fun hL ⟨B v, LinearMap.mem_range_self B v⟩
      have h2 : B.quotKerEquivRange.symm ⟨B v, LinearMap.mem_range_self B v⟩ = Submodule.Quotient.mk v := by
        rw [LinearEquiv.symm_apply_eq]; rfl
      change L (B v) = (LinearMap.ker B).liftQ C.toLinearMap h (B.quotKerEquivRange.symm _) at h1
      rw [h1, h2]; rfl
    refine ⟨LinearMap.toContinuousLinearMap (L ∘ₗ LinearMap.inl ℝ G₁ G₂), LinearMap.toContinuousLinearMap (L ∘ₗ LinearMap.inr ℝ G₁ G₂), fun v => ?_⟩
    rw [← hLB]
    change L (A₁ v, 0) + L (0, A₂ v) = L (A₁ v, A₂ v)
    rw [← map_add]; simp

theorem exists_state_gain [FiniteDimensional ℝ E] (hi : Isolated A₁ A₂) : ∃ K, 0 < K ∧ ∀ v, ‖v‖ ≤ K * ‖A₁.prod A₂ v‖ := by
  obtain ⟨K, hK, h⟩ := (A₁.prod A₂).toLinearMap.exists_antilipschitzWith (LinearMap.ker_eq_bot.2 (isolated_iff.1 hi))
  exact ⟨K, hK, fun v => by
    have h1 := h.le_mul_dist v 0
    rwa [map_zero, dist_zero_right, dist_zero_right] at h1⟩

/-- **The local gain bound for two relations.** At a point where the answer is isolated to first order (with as many equations as unknowns: where they meet
transversally), every differentiable observable has a gain for each relation: fixed maps `W₁`, `W₂`, and near the point the bound holds with `‖W i‖ + ε`. -/
theorem composition_gain [FiniteDimensional ℝ E] [FiniteDimensional ℝ G₁] [FiniteDimensional ℝ G₂] {r₁ : E → G₁} {r₂ : E → G₂} {h : E → H} {C : E →L[ℝ] H} {w₀ : E}
    (hi : Isolated A₁ A₂) (h₁ : HasStrictFDerivAt r₁ A₁ w₀) (h₂ : HasStrictFDerivAt r₂ A₂ w₀) (hh : HasStrictFDerivAt h C w₀) :
    ∃ (W₁ : G₁ →L[ℝ] H) (W₂ : G₂ →L[ℝ] H), (∀ v, W₁ (A₁ v) + W₂ (A₂ v) = C v) ∧ ∀ ε > 0, ∀ᶠ p : E × E in 𝓝 (w₀, w₀),
      ‖h p.1 - h p.2‖ ≤ (‖W₁‖ + ε) * ‖r₁ p.1 - r₁ p.2‖ + (‖W₂‖ + ε) * ‖r₂ p.1 - r₂ p.2‖ := by
  obtain ⟨W₁, W₂, hW⟩ := exists_certificate_iff.2 ((le_of_eq hi).trans (bot_le (a := LinearMap.ker C.toLinearMap)))
  obtain ⟨K, -, hK⟩ := exists_state_gain hi
  refine ⟨W₁, W₂, hW, fun ε hε => ?_⟩
  -- the observable `h - W₁ r₁ - W₂ r₂` has the derivative 0, so its gain is any `ε`
  have hd : HasStrictFDerivAt (fun w => h w - (W₁ (r₁ w) + W₂ (r₂ w))) (0 : E →L[ℝ] H) w₀ := by
    have h3 := hh.fun_sub ((W₁.hasStrictFDerivAt.comp w₀ h₁).fun_add (W₂.hasStrictFDerivAt.comp w₀ h₂))
    refine h3.congr_fderiv ?_
    ext v
    simp [hW]
  filter_upwards [local_gain_le (W := (0 : G₁ × G₂ →L[ℝ] H)) hK (by simp) (h₁.prodMk h₂) hd hε] with p hp
  have e : h p.1 - h p.2 = (h p.1 - (W₁ (r₁ p.1) + W₂ (r₂ p.1)) - (h p.2 - (W₁ (r₁ p.2) + W₂ (r₂ p.2)))) + (W₁ (r₁ p.1 - r₁ p.2) + W₂ (r₂ p.1 - r₂ p.2)) := by
    rw [map_sub, map_sub]; abel
  have hm : ‖(r₁ p.1, r₂ p.1) - (r₁ p.2, r₂ p.2)‖ ≤ ‖r₁ p.1 - r₁ p.2‖ + ‖r₂ p.1 - r₂ p.2‖ :=
    max_le (le_add_of_nonneg_right (norm_nonneg _)) (le_add_of_nonneg_left (norm_nonneg _))
  rw [norm_zero, zero_add] at hp
  have h5 := mul_le_mul_of_nonneg_left hm hε.le
  have h6 := W₁.le_opNorm (r₁ p.1 - r₁ p.2)
  have h7 := W₂.le_opNorm (r₂ p.1 - r₂ p.2)
  have h8 := norm_add_le (W₁ (r₁ p.1 - r₁ p.2)) (W₂ (r₂ p.1 - r₂ p.2))
  rw [e]
  refine (norm_add_le _ _).trans ?_
  linarith

/-- **A transversal answer survives small errors**: every small constant shift of the two residuals leaves an answer in any given neighbourhood. -/
theorem answers_persist [CompleteSpace E] [CompleteSpace G₁] [CompleteSpace G₂] {r₁ : E → G₁} {r₂ : E → G₂} {w₀ : E} (ht : Transversal A₁ A₂)
    (s₁ : Function.Surjective A₁) (s₂ : Function.Surjective A₂) (h₁ : HasStrictFDerivAt r₁ A₁ w₀) (h₂ : HasStrictFDerivAt r₂ A₂ w₀)
    {U : Set E} (hU : U ∈ 𝓝 w₀) : ∀ᶠ e : G₁ × G₂ in 𝓝 (r₁ w₀, r₂ w₀), ∃ w ∈ U, r₁ w = e.1 ∧ r₂ w = e.2 := by
  have h := (h₁.prodMk h₂).map_nhds_eq_of_surj (LinearMap.range_eq_top.2 ((transversal_iff s₁ s₂).1 ht))
  have h3 := image_mem_map (m := fun w => (r₁ w, r₂ w)) hU
  rw [h] at h3
  filter_upwards [h3] with e he
  obtain ⟨w, hw, rfl⟩ := he
  exact ⟨w, hw, rfl, rfl⟩

/-- **A chain**: the first relation `r (y)` determines the interface `y`, the second `s (y, z)` then determines `z`. The gain of the second is that of its own
solve, the gain of the first passes through the second. -/
theorem chain_certificate {Y Z : Type*} [NormedAddCommGroup Y] [NormedSpace ℝ Y] [NormedAddCommGroup Z] [NormedSpace ℝ Z] {R : Y →L[ℝ] G₁} {S : Y →L[ℝ] G₂}
    {T : Z →L[ℝ] G₂} {R' : G₁ →L[ℝ] Y} {T' : G₂ →L[ℝ] Z} (hR : ∀ y, R' (R y) = y) (hT : ∀ z, T' (T z) = z) (C : Z →L[ℝ] H) :
    (∀ y z, (-(C ∘L T' ∘L S ∘L R')) (R y) + (C ∘L T') (S y + T z) = C z) ∧ ‖-(C ∘L T' ∘L S ∘L R')‖ ≤ ‖C ∘L T'‖ * ‖S‖ * ‖R'‖ := by
  constructor
  · intro y z
    simp [hR, hT]
  · rw [norm_neg, ← ContinuousLinearMap.comp_assoc, mul_assoc]
    exact (ContinuousLinearMap.opNorm_comp_le _ _).trans (mul_le_mul_of_nonneg_left (ContinuousLinearMap.opNorm_comp_le _ _) (norm_nonneg _))

end Two

/-! ### Two graphs in the plane, and contact -/

section Contact

/-- **Two graphs** `y = f x` and `y = g x` with the slopes `a` and `b` determine `x` to first order exactly if `a ≠ b`. Both gains are then `1 / |b - a|`. -/
theorem graph_certificate_iff {a b W₁ W₂ : ℝ} :
    (∀ x y : ℝ, W₁ * (y - a * x) + W₂ * (y - b * x) = x) ↔ a ≠ b ∧ W₁ = 1 / (b - a) ∧ W₂ = -(1 / (b - a)) := by
  constructor
  · intro h
    have h1 := h 0 1
    have h2 := h 1 0
    have h3 : W₂ = -W₁ := by linarith
    subst h3
    have h4 : W₁ * (b - a) = 1 := by linarith
    have h5 : b - a ≠ 0 := right_ne_zero_of_mul_eq_one h4
    exact ⟨fun e => h5 (by rw [e, sub_self]), eq_div_of_mul_eq h5 h4, by rw [eq_div_of_mul_eq h5 h4]⟩
  · rintro ⟨hab, rfl, rfl⟩ x y
    have : b - a ≠ 0 := sub_ne_zero.2 hab.symm
    field_simp
    ring

variable {f g f' g' h : ℝ → ℝ} {D : Set ℝ} {x₀ m k a j δ : ℝ}

/-- **No gain at contact.** Let `|f - g| ≤ m |x - x₀| ^ k` near `x₀`, and let the observable move at least like `a |x - x₀| ^ j` with `j < k`. Then for every
proposed gain `B` and every `r > 0` a constant shift `s`, `|s| < r`, of `f` down and `g` up creates a common point `x` near `x₀` at which the observable is off by more
than `B |s|`. -/
theorem no_gain_of_contact (ha : 0 < a) (hk : 0 < k) (hj : j < k) (hc : ∀ᶠ x in 𝓝 x₀, |f x - g x| ≤ m * |x - x₀| ^ k)
    (hh : ∀ᶠ x in 𝓝 x₀, a * |x - x₀| ^ j ≤ |h x - h x₀|) (B : ℝ) {r : ℝ} (hr : 0 < r) :
    ∃ x s, x ≠ x₀ ∧ |x - x₀| < r ∧ |s| < r ∧ f x - s = g x + s ∧ B * |s| < |h x - h x₀| := by
  have hlim : ∀ q : ℝ, 0 < q → ∀ b : ℝ, ∀ u > 0, ∀ᶠ x in 𝓝 x₀, b * |x - x₀| ^ q < u := fun q hq b u hu => by
    have h1 : ContinuousAt (fun x => b * |x - x₀| ^ q) x₀ :=
      (continuous_const.mul ((Real.continuous_rpow_const hq.le).comp (continuous_id.sub continuous_const).abs)).continuousAt
    have h2 : b * |x₀ - x₀| ^ q < u := by simpa [Real.zero_rpow hq.ne'] using hu
    exact h1.eventually_lt_const h2
  have hall : ∀ᶠ x in 𝓝[≠] x₀, |f x - g x| ≤ m * |x - x₀| ^ k ∧ a * |x - x₀| ^ j ≤ |h x - h x₀| ∧ |B| * m * |x - x₀| ^ (k - j) < a ∧ m * |x - x₀| ^ k < r ∧ |x - x₀| < r :=
    (hc.and (hh.and ((hlim (k - j) (by linarith) _ a ha).and ((hlim k hk m r hr).and
      ((hlim 1 one_pos 1 r hr).mono fun x hx => by simpa using hx))))).filter_mono nhdsWithin_le_nhds
  obtain ⟨x, ⟨h1, h2, h3, h4, h5⟩, hx⟩ := (hall.and self_mem_nhdsWithin).exists
  have hpos : 0 < |x - x₀| := abs_pos.2 (sub_ne_zero.2 hx)
  have hs : |(f x - g x) / 2| ≤ m * |x - x₀| ^ k := by
    rw [abs_div, abs_two]; linarith [abs_nonneg (f x - g x)]
  refine ⟨x, (f x - g x) / 2, hx, h5, hs.trans_lt h4, by ring, ?_⟩
  have e : |x - x₀| ^ k = |x - x₀| ^ (k - j) * |x - x₀| ^ j := by rw [← Real.rpow_add hpos]; ring_nf
  calc B * |(f x - g x) / 2| ≤ |B| * (m * |x - x₀| ^ k) := mul_le_mul (le_abs_self B) hs (abs_nonneg _) (abs_nonneg _)
    _ = |B| * m * |x - x₀| ^ (k - j) * |x - x₀| ^ j := by rw [e]; ring
    _ < a * |x - x₀| ^ j := mul_lt_mul_of_pos_right h3 (Real.rpow_pos_of_pos hpos j)
    _ ≤ _ := h2

/-- **An observable that is flat enough keeps a gain at contact**: if it moves at most like `a |x - x₀| ^ k` where the relations separate at least like
`m |x - x₀| ^ k`, then errors `δ` of both move it by at most `(2 a / m) δ`, at every common point they leave. -/
theorem gain_of_contact (hm : 0 < m) (ha : 0 ≤ a) (hc : ∀ x ∈ D, m * |x - x₀| ^ k ≤ |f x - g x|) (hh : ∀ x ∈ D, |h x - h x₀| ≤ a * |x - x₀| ^ k)
    {x : ℝ} (hx : x ∈ D) (hf : |f' x - f x| ≤ δ) (hg : |g' x - g x| ≤ δ) (he : f' x = g' x) : |h x - h x₀| ≤ 2 * a / m * δ := by
  have h1 : |f x - g x| ≤ 2 * δ := by
    have h2 := abs_sub_le (f x) (f' x) (g x)
    rw [abs_sub_comm (f x) (f' x)] at h2
    rw [← he] at hg
    linarith
  have h2 : |x - x₀| ^ k ≤ 2 * δ / m := by rw [le_div_iff₀ hm, mul_comm]; exact (hc x hx).trans h1
  calc _ ≤ a * |x - x₀| ^ k := hh x hx
    _ ≤ a * (2 * δ / m) := mul_le_mul_of_nonneg_left h2 ha
    _ = _ := by ring

/-- **The parabola and its tangent**, and every higher power: the coordinate `x` has no gain at the contact of `y = x ^ n` with `y = 0`, `n ≥ 2`. The same shift with the
other sign leaves no answer if `n` is even (`Lenticulum.no_common_point`). -/
theorem no_gain_power {n : ℕ} (hn : 2 ≤ n) (B : ℝ) {r : ℝ} (hr : 0 < r) : ∃ x s : ℝ, x ≠ 0 ∧ |x| < r ∧ |s| < r ∧ x ^ n - s = 0 + s ∧ B * |s| < |x| := by
  have hn' : (1 : ℝ) < n := by exact_mod_cast hn
  simpa using no_gain_of_contact (f := fun x => x ^ n) (g := fun _ => 0) (h := id) (x₀ := 0) (m := 1) (a := 1) (k := n) (j := 1) one_pos
    (by linarith) hn' (Eventually.of_forall fun x => by simp [Real.rpow_natCast]) (Eventually.of_forall fun x => by simp) B hr

end Contact

end Lenticulum.ObservableGain
