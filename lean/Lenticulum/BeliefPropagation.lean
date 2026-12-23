import Mathlib

/-!
# Local convergence of belief propagation, and what damping does

`vault/Gaussian Graphs/Loopy Message Passing.md`, "Local convergence". A flooding sweep is a map `T` on the
messages, in natural parameters or any other smooth coordinates, and `x₀` is a fixed point of it.

* `linear_rate`: if every complex eigenvalue of the Jacobian at `x₀` has modulus below `q < 1`, the sweeps
  converge from every start near `x₀`, with error at most `C qⁿ`.
* `eigenvaluesBelow_of_acyclic`: if no message depends on itself, as on a tree, all eigenvalues are `0`.
* `exists_uniform_damping_iff`: damping **all** messages can make a fixed point stable exactly when every
  eigenvalue `λ` has `Re λ < 1`.
* `exists_oneSided_damping_iff`: damping only the factor-to-variable messages, as Mycelium does, can exactly
  when every eigenvalue `ν` of the round trip `B C` has `Re ν < 1`. That is weaker
  (`re_roundTrip_lt_one_of_uniform`), and it never destroys stability (`eigenvaluesBelow_dampedSweep`).
* `eigenvaluesBelow_sequential_iff`: one sequential sweep does the work of two flooding sweeps.
* `flood_converges`: for a pairwise model with binary variables a condition on the couplings alone gives
  convergence from **every** start, to a unique fixed point.
-/

open Filter Topology Matrix
open scoped Matrix.Norms.Operator

namespace Lenticulum.BeliefPropagation

/-! ### The local rate -/

section Rate

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {T : E → E} {J : E →L[ℝ] E} {x₀ : E}

/-- If some power of the derivative at a fixed point has norm below `q ^ N`, the iteration converges at
the rate `q` from every start near the fixed point. -/
theorem rate_of_norm_pow_lt (hfix : T x₀ = x₀) (hT : HasFDerivAt T J x₀) {q : ℝ} (hq : 0 < q) (hq1 : q < 1)
    {N : ℕ} (hN : 0 < N) (hJ : ‖J ^ N‖ < q ^ N) :
    ∃ C, ∀ᶠ x in 𝓝 x₀, ∀ n, ‖T^[n] x - x₀‖ ≤ C * q ^ n * ‖x - x₀‖ := by
  have hfixn : ∀ n, T^[n] x₀ = x₀ := fun n => Function.iterate_fixed hfix n
  have hd : ∀ n, HasFDerivAt T^[n] (J ^ n) x₀ := fun n => hT.iterate hfix n
  -- `N` sweeps contract by `q ^ N`
  have hcon : ∀ᶠ x in 𝓝 x₀, ‖T^[N] x - x₀‖ ≤ q ^ N * ‖x - x₀‖ := by
    filter_upwards [(hd N).isLittleO.def (sub_pos.2 hJ)] with x hx
    rw [hfixn] at hx
    have h1 := (J ^ N).le_opNorm (x - x₀)
    have h2 : ‖T^[N] x - x₀‖ ≤ ‖T^[N] x - x₀ - (J ^ N) (x - x₀)‖ + ‖(J ^ N) (x - x₀)‖ := by
      simpa using norm_add_le (T^[N] x - x₀ - (J ^ N) (x - x₀)) ((J ^ N) (x - x₀))
    nlinarith
  -- fewer sweeps expand by a bounded factor
  have hbd : ∀ k, ∀ᶠ x in 𝓝 x₀, ‖T^[k] x - x₀‖ ≤ (‖J ^ k‖ + 1) * ‖x - x₀‖ := fun k => by
    filter_upwards [(hd k).isLittleO.def one_pos] with x hx
    rw [hfixn] at hx
    have h1 := (J ^ k).le_opNorm (x - x₀)
    have h2 : ‖T^[k] x - x₀‖ ≤ ‖T^[k] x - x₀ - (J ^ k) (x - x₀)‖ + ‖(J ^ k) (x - x₀)‖ := by
      simpa using norm_add_le (T^[k] x - x₀ - (J ^ k) (x - x₀)) ((J ^ k) (x - x₀))
    linarith
  set K := ∑ k ∈ Finset.range N, (‖J ^ k‖ + 1) with hK
  have hall : ∀ᶠ x in 𝓝 x₀, ∀ k ∈ Finset.range N, ‖T^[k] x - x₀‖ ≤ (‖J ^ k‖ + 1) * ‖x - x₀‖ :=
    (Finset.eventually_all _).2 fun k _ => hbd k
  obtain ⟨r, hr, hball⟩ := Metric.eventually_nhds_iff_ball.1 (hcon.and hall)
  refine ⟨K * (q ^ N)⁻¹, ?_⟩
  filter_upwards [Metric.ball_mem_nhds x₀ hr] with x hx n
  have hqN : 0 < q ^ N := by positivity
  have hqN1 : q ^ N ≤ 1 := pow_le_one₀ hq.le hq1.le
  have hm : ∀ m : ℕ, ‖T^[N * m] x - x₀‖ ≤ (q ^ N) ^ m * ‖x - x₀‖ := by
    intro m
    induction m with
    | zero => simp
    | succ m ih =>
      have hin : T^[N * m] x ∈ Metric.ball x₀ r := by
        rw [mem_ball_iff_norm] at hx ⊢
        exact (ih.trans (mul_le_of_le_one_left (norm_nonneg _) (pow_le_one₀ hqN.le hqN1))).trans_lt hx
      rw [Nat.mul_succ, add_comm, Function.iterate_add_apply]
      calc _ ≤ q ^ N * ‖T^[N * m] x - x₀‖ := (hball _ hin).1
        _ ≤ q ^ N * ((q ^ N) ^ m * ‖x - x₀‖) := by gcongr
        _ = _ := by ring
  have hin : T^[N * (n / N)] x ∈ Metric.ball x₀ r := by
    rw [mem_ball_iff_norm] at hx ⊢
    exact ((hm _).trans (mul_le_of_le_one_left (norm_nonneg _) (pow_le_one₀ hqN.le hqN1))).trans_lt hx
  have hk := Finset.mem_range.2 (Nat.mod_lt n hN)
  have h1 : ‖J ^ (n % N)‖ + 1 ≤ K :=
    Finset.single_le_sum (f := fun k => ‖J ^ k‖ + 1) (fun _ _ => by positivity) hk
  have h2 : (q ^ N) ^ (n / N) ≤ (q ^ N)⁻¹ * q ^ n := by
    rw [← div_eq_inv_mul, le_div_iff₀ hqN, ← pow_mul]
    calc q ^ (N * (n / N)) * q ^ N ≤ q ^ (N * (n / N)) * q ^ (n % N) := by
          gcongr ?_ * ?_
          exact pow_le_pow_of_le_one hq.le hq1.le (Nat.mod_lt n hN).le
      _ = q ^ n := by rw [← pow_add, Nat.div_add_mod]
  have hK0 : 0 ≤ K := Finset.sum_nonneg fun _ _ => by positivity
  calc ‖T^[n] x - x₀‖ = ‖T^[n % N] (T^[N * (n / N)] x) - x₀‖ := by
        rw [← Function.iterate_add_apply, Nat.mod_add_div]
    _ ≤ (‖J ^ (n % N)‖ + 1) * ‖T^[N * (n / N)] x - x₀‖ := (hball _ hin).2 _ hk
    _ ≤ K * ((q ^ N) ^ (n / N) * ‖x - x₀‖) := by gcongr; exact hm _
    _ ≤ K * ((q ^ N)⁻¹ * q ^ n * ‖x - x₀‖) := by gcongr
    _ = _ := by ring

end Rate

/-! ### Eigenvalues -/

section Eigenvalues

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The complex eigenvalues of a real matrix. -/
def eigenvalues (M : Matrix ι ι ℝ) : Set ℂ := spectrum ℂ (M.map Complex.ofReal)

/-- Every complex eigenvalue has modulus below `q`: the spectral radius is below `q`. -/
def EigenvaluesBelow (M : Matrix ι ι ℝ) (q : ℝ) : Prop := ∀ μ ∈ eigenvalues M, ‖μ‖ < q

theorem mem_spectrum_iff {A : Matrix ι ι ℂ} {μ : ℂ} : μ ∈ spectrum ℂ A ↔ ∃ v ≠ 0, A *ᵥ v = μ • v := by
  rw [← Matrix.spectrum_mulVecLin, ← Module.End.hasEigenvalue_iff_mem_spectrum]
  constructor
  · intro h
    obtain ⟨v, hv⟩ := h.exists_hasEigenvector
    exact ⟨v, hv.2, by simpa using hv.apply_eq_smul⟩
  · rintro ⟨v, hv, h⟩
    exact Module.End.hasEigenvalue_of_hasEigenvector (x := v)
      ⟨Module.End.mem_eigenspace_iff.2 (by simpa using h), hv⟩

theorem finite_eigenvalues (M : Matrix ι ι ℝ) : (eigenvalues M).Finite := Matrix.finite_spectrum _

theorem EigenvaluesBelow.exists_lt {M : Matrix ι ι ℝ} (h : EigenvaluesBelow M 1) :
    ∃ q : ℝ, 0 < q ∧ q < 1 ∧ EigenvaluesBelow M q := by
  have h1 : ∀ᶠ q in 𝓝[<] (1 : ℝ), ∀ μ ∈ eigenvalues M, ‖μ‖ < q :=
    (eventually_all_finite (finite_eigenvalues M)).2 fun μ hμ =>
      nhdsWithin_le_nhds (lt_mem_nhds (h μ hμ))
  obtain ⟨q, hq, h2, h3⟩ := (h1.and (Ioo_mem_nhdsLT (zero_lt_one' ℝ))).exists
  exact ⟨q, h2, h3, hq⟩

/-- A matrix as a continuous linear map on the messages. -/
noncomputable def toCLM (M : Matrix ι ι ℝ) : (ι → ℝ) →L[ℝ] (ι → ℝ) := M.mulVecLin.toContinuousLinearMap

theorem toCLM_pow (M : Matrix ι ι ℝ) (n : ℕ) : toCLM M ^ n = toCLM (M ^ n) := by
  induction n with
  | zero => ext v i; simp [toCLM]
  | succ n ih =>
    rw [pow_succ, ih, pow_succ]
    refine ContinuousLinearMap.ext fun v => ?_
    change M ^ n *ᵥ (M *ᵥ v) = (M ^ n * M) *ᵥ v
    rw [Matrix.mulVec_mulVec]

theorem exists_norm_pow_lt {M : Matrix ι ι ℝ} {q : ℝ} (hq : 0 < q) (h : EigenvaluesBelow M q) :
    ∃ N, 0 < N ∧ ‖toCLM M ^ N‖ < q ^ N := by
  rcases isEmpty_or_nonempty ι with hι | hι
  · refine ⟨1, one_pos, ?_⟩
    rw [Subsingleton.elim (toCLM M ^ 1) 0, norm_zero]; positivity
  set A : Matrix ι ι ℂ := M.map Complex.ofReal with hA
  obtain ⟨r, rfl⟩ : ∃ r : NNReal, (r : ℝ) = q := ⟨⟨q, hq.le⟩, rfl⟩
  have h1 : spectralRadius ℂ A < (r : ENNReal) :=
    spectrum.spectralRadius_lt_of_forall_lt A fun μ hμ => by
      have : ‖μ‖₊ < r := by rw [← NNReal.coe_lt_coe]; exact h μ hμ
      exact ENNReal.coe_lt_coe.2 this
  have h2 := (spectrum.pow_nnNorm_pow_one_div_tendsto_nhds_spectralRadius A).eventually (gt_mem_nhds h1)
  obtain ⟨N, hN, hN0⟩ := (h2.and (eventually_gt_atTop 0)).exists
  refine ⟨N, hN0, ?_⟩
  have h3 : ‖A ^ N‖ < (r : ℝ) ^ N := by
    have hN' : (0 : ℝ) < N := by exact_mod_cast hN0
    have h4 := ENNReal.rpow_lt_rpow hN hN'
    rw [← ENNReal.rpow_mul, one_div, inv_mul_cancel₀ hN'.ne', ENNReal.rpow_one, ENNReal.rpow_natCast] at h4
    exact_mod_cast h4
  have h5 : ‖toCLM (M ^ N)‖ = ‖M ^ N‖ := (Matrix.linfty_opNorm_eq_opNorm (M ^ N)).symm
  have h6 : A ^ N = (M ^ N).map Complex.ofReal := (Matrix.map_pow M Complex.ofRealHom N).symm
  have h7 : ‖(M ^ N).map Complex.ofReal‖ = ‖M ^ N‖ := by
    simp [Matrix.linfty_opNorm_def]
  rw [toCLM_pow, h5, ← h7, ← h6]
  exact h3

/-- **Local convergence.** If every eigenvalue of the Jacobian of the sweep at a fixed point has modulus
below `q < 1`, the sweeps started near it converge to it, with error at most `C qⁿ` times the first. -/
theorem linear_rate {T : (ι → ℝ) → ι → ℝ} {M : Matrix ι ι ℝ} {x₀ : ι → ℝ} (hfix : T x₀ = x₀)
    (hT : HasFDerivAt T (toCLM M) x₀) {q : ℝ} (hq : 0 < q) (hq1 : q < 1) (h : EigenvaluesBelow M q) :
    ∃ C, ∀ᶠ x in 𝓝 x₀, ∀ n, ‖T^[n] x - x₀‖ ≤ C * q ^ n * ‖x - x₀‖ := by
  obtain ⟨N, hN, hJ⟩ := exists_norm_pow_lt hq h
  exact rate_of_norm_pow_lt hfix hT hq hq1 hN hJ

/-- If the messages can be ranked so that each depends on lower ones only, as on a tree, every
eigenvalue is `0`. -/
theorem eigenvaluesBelow_of_acyclic {M : Matrix ι ι ℝ} (rank : ι → ℕ) (h : ∀ i j, M i j ≠ 0 → rank j < rank i)
    {q : ℝ} (hq : 0 < q) : EigenvaluesBelow M q := by
  intro μ hμ
  obtain ⟨v, hv, he⟩ := mem_spectrum_iff.1 hμ
  by_contra hq'
  have hμ0 : μ ≠ 0 := fun h0 => hq' (by simpa [h0] using hq)
  refine hv (funext fun i => ?_)
  induction hi : rank i using Nat.strong_induction_on generalizing i with
  | _ r ih =>
    have h1 := congrFun he i
    have h2 : (M.map Complex.ofReal *ᵥ v) i = 0 := by
      refine Finset.sum_eq_zero fun j _ => ?_
      by_cases hj : M i j = 0
      · simp [hj]
      · have : v j = 0 := ih _ (hi ▸ h i j hj) j rfl
        simp [this]
    rw [h2] at h1
    simpa [hμ0] using h1.symm

end Eigenvalues

/-! ### Damping -/

section Damping

/-- Relaxation of a map: `x + D (T x - x)`. With `D = α` it damps every message by the same amount. -/
def relax {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (D : E →L[ℝ] E) (T : E → E) (x : E) : E :=
  x + D (T x - x)

theorem relax_eq_self_iff {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {D : E →L[ℝ] E}
    (hD : Function.Injective D) {T : E → E} {x : E} : relax D T x = x ↔ T x = x := by
  rw [relax, add_eq_left, map_eq_zero_iff D hD, sub_eq_zero]

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

theorem mem_eigenvalues_uniform {M : Matrix ι ι ℝ} {α : ℝ} (hα : α ≠ 0) {μ : ℂ} :
    1 - α + α * μ ∈ eigenvalues ((1 - α) • (1 : Matrix ι ι ℝ) + α • M) ↔ μ ∈ eigenvalues M := by
  have hα' : (α : ℂ) ≠ 0 := by exact_mod_cast hα
  have h : ((1 - α) • (1 : Matrix ι ι ℝ) + α • M).map Complex.ofReal =
      (1 - α : ℂ) • (1 : Matrix ι ι ℂ) + (α : ℂ) • M.map Complex.ofReal := by
    ext i j; by_cases hij : i = j <;> simp [hij]
  unfold eigenvalues
  rw [h, mem_spectrum_iff, mem_spectrum_iff]
  refine exists_congr fun v => and_congr_right fun _ => ?_
  rw [Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, add_smul, add_right_inj,
    mul_smul]
  exact ⟨fun h => smul_right_injective _ hα' h, fun h => by rw [h]⟩

/-- **Uniform damping** can make a fixed point stable exactly when every eigenvalue has real part below
`1`. The size of the eigenvalues does not matter. -/
theorem exists_uniform_damping_iff {M : Matrix ι ι ℝ} :
    (∃ α : ℝ, 0 < α ∧ α ≤ 1 ∧ EigenvaluesBelow ((1 - α) • (1 : Matrix ι ι ℝ) + α • M) 1) ↔
      ∀ μ ∈ eigenvalues M, μ.re < 1 := by
  constructor
  · rintro ⟨α, hα, -, h⟩ μ hμ
    have h0 : 1 - (α : ℂ) + α * μ ∈ eigenvalues ((1 - α) • (1 : Matrix ι ι ℝ) + α • M) :=
      (mem_eigenvalues_uniform hα.ne').2 hμ
    have h1 := (Complex.re_le_norm (1 - (α : ℂ) + α * μ)).trans_lt (h _ h0)
    simp at h1
    nlinarith
  · intro h
    have h1 : ∀ᶠ α in 𝓝[>] (0 : ℝ), ∀ μ ∈ eigenvalues M, α * ((1 - μ.re) ^ 2 + μ.im ^ 2) < 2 * (1 - μ.re) := by
      refine (eventually_all_finite (finite_eigenvalues M)).2 fun μ hμ => nhdsWithin_le_nhds ?_
      have hc : Tendsto (fun α : ℝ => α * ((1 - μ.re) ^ 2 + μ.im ^ 2)) (𝓝 0) (𝓝 0) := by
        have hc' : Continuous fun t : ℝ => t * ((1 - μ.re) ^ 2 + μ.im ^ 2) := by fun_prop
        simpa using hc'.tendsto 0
      exact hc.eventually (gt_mem_nhds (by linarith [h μ hμ]))
    obtain ⟨α, h2, h3, h4⟩ := (h1.and (Ioo_mem_nhdsGT (zero_lt_one' ℝ))).exists
    refine ⟨α, h3, h4.le, fun μ' hμ' => ?_⟩
    have hα' : (α : ℂ) ≠ 0 := by exact_mod_cast h3.ne'
    obtain ⟨μ, rfl⟩ : ∃ μ : ℂ, μ' = 1 - α + α * μ := ⟨(μ' - (1 - α)) / α, by field_simp; ring⟩
    have h5 := h2 μ ((mem_eigenvalues_uniform h3.ne').1 hμ')
    rw [← sq_lt_one_iff₀ (norm_nonneg _), ← Complex.normSq_eq_norm_sq, Complex.normSq_apply]
    simp
    nlinarith

variable {m n : Type*} [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]

/-- The Jacobian of a flooding sweep. The factor-to-variable messages (indices `m`) are computed from the
variable-to-factor ones (indices `n`) and the other way round, all from the previous sweep. -/
def sweepJacobian (B : Matrix m n ℝ) (C : Matrix n m ℝ) : Matrix (m ⊕ n) (m ⊕ n) ℝ := fromBlocks 0 B C 0

/-- The Jacobian if only the factor-to-variable messages are damped, with weight `δ` on the new message:
`δ = 1 - damping` in Mycelium. -/
def dampedJacobian (δ : ℝ) (B : Matrix m n ℝ) (C : Matrix n m ℝ) : Matrix (m ⊕ n) (m ⊕ n) ℝ :=
  fromBlocks ((1 - δ) • 1) (δ • B) C 0

/-- It is the Jacobian of the relaxed sweep, with the weight `δ` on the first block and `1` on the other. -/
theorem dampedJacobian_eq (δ : ℝ) (B : Matrix m n ℝ) (C : Matrix n m ℝ) :
    dampedJacobian δ B C = 1 + fromBlocks (δ • 1) 0 0 1 * (sweepJacobian B C - 1) := by
  have h : (1 : Matrix (m ⊕ n) (m ⊕ n) ℝ) = fromBlocks 1 0 0 1 := fromBlocks_one.symm
  rw [h, sweepJacobian, sub_eq_add_neg, fromBlocks_neg, fromBlocks_add, fromBlocks_multiply, fromBlocks_add,
    dampedJacobian]
  congr 1 <;> simp [add_smul, sub_eq_add_neg]

omit [Fintype m] [Fintype n] [DecidableEq n] in
theorem dampedJacobian_one (B : Matrix m n ℝ) (C : Matrix n m ℝ) : dampedJacobian 1 B C = sweepJacobian B C := by
  simp [dampedJacobian, sweepJacobian]

/-- **The spectrum of the damped sweep.** A number `μ ≠ 0` is an eigenvalue exactly when
`μ² - (1 - δ) μ = δ ν` for an eigenvalue `ν` of the round trip `B C`. -/
theorem mem_eigenvalues_dampedJacobian {δ : ℝ} (hδ : δ ≠ 0) (B : Matrix m n ℝ) (C : Matrix n m ℝ) {μ : ℂ}
    (hμ : μ ≠ 0) :
    μ ∈ eigenvalues (dampedJacobian δ B C) ↔ ∃ ν ∈ eigenvalues (B * C), μ ^ 2 - (1 - δ) * μ = δ * ν := by
  have hδ' : (δ : ℂ) ≠ 0 := by exact_mod_cast hδ
  set B' : Matrix m n ℂ := B.map Complex.ofReal
  set C' : Matrix n m ℂ := C.map Complex.ofReal
  have h1 : (dampedJacobian δ B C).map Complex.ofReal = fromBlocks ((1 - δ : ℂ) • 1) ((δ : ℂ) • B') C' 0 := by
    rw [dampedJacobian, fromBlocks_map]
    congr 1
    · ext i j; by_cases hij : i = j <;> simp [hij]
    · ext i j; simp [B']
  have h2 : (B * C).map Complex.ofReal = B' * C' := Matrix.map_mul (f := Complex.ofRealHom)
  unfold eigenvalues
  rw [h1, h2]
  constructor
  · intro h
    obtain ⟨w, hw, he⟩ := mem_spectrum_iff.1 h
    set u := w ∘ Sum.inl
    set v := w ∘ Sum.inr
    rw [fromBlocks_mulVec] at he
    have e1 : (1 - δ : ℂ) • u + (δ : ℂ) • B' *ᵥ v = μ • u := by
      ext i; simpa [Matrix.smul_mulVec, u, v] using congrFun he (Sum.inl i)
    have e2 : C' *ᵥ u = μ • v := by
      ext i; simpa [u, v] using congrFun he (Sum.inr i)
    have hu : u ≠ 0 := fun hu => hw <| by
      have hv : v = 0 := by
        rw [hu, Matrix.mulVec_zero] at e2
        exact (smul_eq_zero.1 e2.symm).resolve_left hμ
      ext (i | i)
      · exact congrFun hu i
      · exact congrFun hv i
    refine ⟨(μ ^ 2 - (1 - δ) * μ) / δ, mem_spectrum_iff.2 ⟨u, hu, ?_⟩, by field_simp⟩
    rw [← Matrix.mulVec_mulVec, e2, Matrix.mulVec_smul]
    ext i
    have := congrFun e1 i
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul] at this ⊢
    field_simp
    linear_combination this
  · rintro ⟨ν, hν, h⟩
    obtain ⟨u, hu, he⟩ := mem_spectrum_iff.1 hν
    refine mem_spectrum_iff.2 ⟨Sum.elim u (μ⁻¹ • C' *ᵥ u), fun h0 => hu ?_, ?_⟩
    · ext i; exact congrFun h0 (Sum.inl i)
    · rw [fromBlocks_mulVec]
      rw [← Matrix.mulVec_mulVec] at he
      ext (i | i)
      · have := congrFun he i
        rw [Matrix.mulVec_mulVec] at this
        simp only [Pi.smul_apply, smul_eq_mul] at this
        simp [Matrix.smul_mulVec, Matrix.mulVec_smul]
        field_simp
        linear_combination (-u i) * h + δ * this
      · simp [hμ]

/-- The Jacobian of a sequential sweep: first all factor-to-variable messages, then all variable-to-factor messages
from the new ones. It costs as many messages as one flooding sweep. -/
def sequentialJacobian (B : Matrix m n ℝ) (C : Matrix n m ℝ) : Matrix (m ⊕ n) (m ⊕ n) ℝ := fromBlocks 0 B 0 (C * B)

/-- Its nonzero eigenvalues are those of the round trip. -/
theorem mem_eigenvalues_sequentialJacobian (B : Matrix m n ℝ) (C : Matrix n m ℝ) {μ : ℂ} (hμ : μ ≠ 0) :
    μ ∈ eigenvalues (sequentialJacobian B C) ↔ μ ∈ eigenvalues (B * C) := by
  set B' : Matrix m n ℂ := B.map Complex.ofReal
  set C' : Matrix n m ℂ := C.map Complex.ofReal
  have h2 : (C * B).map Complex.ofReal = C' * B' := Matrix.map_mul (f := Complex.ofRealHom)
  have h3 : (B * C).map Complex.ofReal = B' * C' := Matrix.map_mul (f := Complex.ofRealHom)
  have h1 : (sequentialJacobian B C).map Complex.ofReal = fromBlocks 0 B' 0 (C' * B') := by
    rw [sequentialJacobian, fromBlocks_map, h2]
    congr 1
  unfold eigenvalues
  rw [h1, h3]
  constructor
  · intro h
    obtain ⟨w, hw, he⟩ := mem_spectrum_iff.1 h
    set u := w ∘ Sum.inl
    set v := w ∘ Sum.inr
    rw [fromBlocks_mulVec] at he
    have e1 : B' *ᵥ v = μ • u := by ext i; simpa [u, v] using congrFun he (Sum.inl i)
    have e2 : C' *ᵥ (B' *ᵥ v) = μ • v := by
      ext i; simpa [u, v, Matrix.mulVec_mulVec] using congrFun he (Sum.inr i)
    have hu : u ≠ 0 := fun hu => hw <| by
      have hv : v = 0 := by
        rw [e1, hu, smul_zero, Matrix.mulVec_zero] at e2
        exact (smul_eq_zero.1 e2.symm).resolve_left hμ
      ext (i | i)
      · exact congrFun hu i
      · exact congrFun hv i
    refine mem_spectrum_iff.2 ⟨u, hu, smul_right_injective _ hμ ?_⟩
    change μ • ((B' * C') *ᵥ u) = μ • (μ • u)
    rw [← Matrix.mulVec_smul, ← e1, ← Matrix.mulVec_mulVec, e2, Matrix.mulVec_smul]
  · intro h
    obtain ⟨u, hu, he⟩ := mem_spectrum_iff.1 h
    rw [← Matrix.mulVec_mulVec] at he
    refine mem_spectrum_iff.2 ⟨Sum.elim u (C' *ᵥ u), fun h0 => hu ?_, ?_⟩
    · ext i; exact congrFun h0 (Sum.inl i)
    · rw [fromBlocks_mulVec]
      have e2 : (C' * B') *ᵥ (C' *ᵥ u) = μ • (C' *ᵥ u) := by
        rw [← Matrix.mulVec_mulVec, he, Matrix.mulVec_smul]
      ext (i | i)
      · simpa using congrFun he i
      · simpa using congrFun e2 i

/-- **A sequential sweep does the work of two flooding sweeps**: its spectral radius is the square of theirs. -/
theorem eigenvaluesBelow_sequential_iff (B : Matrix m n ℝ) (C : Matrix n m ℝ) {q : ℝ} (hq : 0 < q) :
    EigenvaluesBelow (sequentialJacobian B C) (q ^ 2) ↔ EigenvaluesBelow (sweepJacobian B C) q := by
  have key : ∀ l : ℂ, l ≠ 0 → (l ∈ eigenvalues (sweepJacobian B C) ↔ l ^ 2 ∈ eigenvalues (sequentialJacobian B C)) :=
    fun l hl => by
      rw [mem_eigenvalues_sequentialJacobian B C (pow_ne_zero 2 hl), ← dampedJacobian_one,
        mem_eigenvalues_dampedJacobian one_ne_zero B C hl]
      simp
  constructor
  · intro h l hl
    rcases eq_or_ne l 0 with rfl | h0
    · simpa using hq
    · have h1 := h _ ((key l h0).1 hl)
      rw [norm_pow] at h1
      exact lt_of_pow_lt_pow_left₀ 2 hq.le h1
  · intro h μ hμ
    rcases eq_or_ne μ 0 with rfl | h0
    · simpa using pow_pos hq 2
    · obtain ⟨l, rfl⟩ := IsAlgClosed.exists_pow_nat_eq μ (zero_lt_two' ℕ)
      have hl : l ≠ 0 := fun h1 => h0 (by simp [h1])
      rw [norm_pow]
      exact pow_lt_pow_left₀ (h l ((key l hl).2 hμ)) (norm_nonneg _) two_ne_zero

/-- **One-sided damping keeps a stable fixed point stable**, whatever its strength. -/
theorem eigenvaluesBelow_dampedSweep {B : Matrix m n ℝ} {C : Matrix n m ℝ}
    (h : EigenvaluesBelow (sweepJacobian B C) 1) {δ : ℝ} (hδ : 0 < δ) (hδ1 : δ ≤ 1) :
    EigenvaluesBelow (dampedJacobian δ B C) 1 := by
  intro μ hμ
  by_contra! h1
  have hμ0 : μ ≠ 0 := fun h0 => by simp [h0] at h1; linarith
  obtain ⟨ν, hν, he⟩ := (mem_eigenvalues_dampedJacobian hδ.ne' B C hμ0).1 hμ
  have hν1 : ‖ν‖ < 1 := by
    rcases eq_or_ne ν 0 with rfl | hν0
    · simp
    obtain ⟨l, hl⟩ := IsAlgClosed.exists_pow_nat_eq ν (zero_lt_two' ℕ)
    have hl0 : l ≠ 0 := fun h0 => hν0 (by simp [← hl, h0])
    have h2 := h l (by
      rw [← dampedJacobian_one]
      exact (mem_eigenvalues_dampedJacobian one_ne_zero B C hl0).2 ⟨ν, hν, by simp [hl]⟩)
    rw [← hl, norm_pow]
    exact pow_lt_one₀ (norm_nonneg _) h2 two_ne_zero
  have h3 : ‖μ‖ ^ 2 ≤ (1 - δ) * ‖μ‖ + δ * ‖ν‖ := by
    have : μ ^ 2 = ((1 - δ : ℝ) : ℂ) * μ + (δ : ℂ) * ν := by push_cast; linear_combination he
    rw [← norm_pow, this]
    refine (norm_add_le _ _).trans_eq ?_
    rw [norm_mul, norm_mul, Complex.norm_real, Complex.norm_real, Real.norm_of_nonneg (by linarith),
      Real.norm_of_nonneg hδ.le]
  nlinarith

/-- **One-sided damping** can make a fixed point stable exactly when every eigenvalue of the round trip
has real part below `1`. -/
theorem exists_oneSided_damping_iff {B : Matrix m n ℝ} {C : Matrix n m ℝ} :
    (∃ δ : ℝ, 0 < δ ∧ δ ≤ 1 ∧ EigenvaluesBelow (dampedJacobian δ B C) 1) ↔ ∀ ν ∈ eigenvalues (B * C), ν.re < 1 := by
  constructor
  · rintro ⟨δ, hδ, -, h⟩ ν hν
    -- both roots of `r² - (1 - δ) r = δ ν` are in the disk
    obtain ⟨s, hs⟩ := IsAlgClosed.exists_pow_nat_eq ((1 - δ : ℂ) ^ 2 + 4 * δ * ν) (zero_lt_two' ℕ)
    have hroot : ∀ r : ℂ, r ^ 2 - (1 - δ) * r = δ * ν → ‖r‖ < 1 := fun r hr => by
      rcases eq_or_ne r 0 with rfl | hr0
      · simp
      · exact h r ((mem_eigenvalues_dampedJacobian hδ.ne' B C hr0).2 ⟨ν, hν, hr⟩)
    set r₁ : ℂ := (1 - δ + s) / 2 with hr₁
    set r₂ : ℂ := (1 - δ - s) / 2 with hr₂
    have h1 := (Complex.re_le_norm _).trans_lt (hroot r₁ (by rw [hr₁]; linear_combination hs / 4))
    have h2 := (Complex.re_le_norm _).trans_lt (hroot r₂ (by rw [hr₂]; linear_combination hs / 4))
    have h3 : r₁ + r₂ = ((1 - δ : ℝ) : ℂ) := by rw [hr₁, hr₂]; push_cast; ring
    have h4 : (1 - r₁) * (1 - r₂) = (δ : ℂ) * (1 - ν) := by rw [hr₁, hr₂]; linear_combination (-1 / 4) * hs
    have h5 := congrArg Complex.im h3
    have h6 := congrArg Complex.re h4
    simp only [Complex.add_im, Complex.ofReal_im] at h5
    simp only [Complex.mul_re, Complex.sub_re, Complex.one_re, Complex.sub_im, Complex.one_im, Complex.ofReal_re,
      Complex.ofReal_im] at h6
    have h7 : r₂.im = -r₁.im := by linarith
    rw [h7] at h6
    have h8 : 0 < δ * (1 - ν.re) := by
      have := mul_pos (sub_pos.2 h1) (sub_pos.2 h2)
      nlinarith [sq_nonneg r₁.im]
    linarith [pos_of_mul_pos_right h8 hδ.le]
  · intro h
    have h1 : ∀ᶠ δ in 𝓝[>] (0 : ℝ), ∀ ν ∈ eigenvalues (B * C),
        δ * (2 * ‖ν‖ * (‖ν‖ + 1) + (‖ν‖ + 1) ^ 2) < 2 * (1 - ν.re) := by
      refine (eventually_all_finite (finite_eigenvalues _)).2 fun ν hν => nhdsWithin_le_nhds ?_
      have hc : Tendsto (fun δ : ℝ => δ * (2 * ‖ν‖ * (‖ν‖ + 1) + (‖ν‖ + 1) ^ 2)) (𝓝 0) (𝓝 0) := by
        have hc' : Continuous fun t : ℝ => t * (2 * ‖ν‖ * (‖ν‖ + 1) + (‖ν‖ + 1) ^ 2) := by fun_prop
        simpa using hc'.tendsto 0
      exact hc.eventually (gt_mem_nhds (by linarith [h ν hν]))
    obtain ⟨δ, h2, h3, h4⟩ := (h1.and (Ioo_mem_nhdsGT (zero_lt_one' ℝ))).exists
    refine ⟨δ, h3, h4.le, fun μ hμ => ?_⟩
    by_contra! hge
    have hμ0 : μ ≠ 0 := fun h0 => by simp [h0] at hge; linarith
    obtain ⟨ν, hν, he⟩ := (mem_eigenvalues_dampedJacobian h3.ne' B C hμ0).1 hμ
    have h5 := h2 ν hν
    -- `μ = 1 + δ w` with `w = ν / μ - 1`, and `w` is close to `ν - 1`
    set w : ℂ := ν / μ - 1 with hw
    have h6 : μ = 1 + δ * w := by rw [hw]; field_simp; linear_combination he
    have hdiv : ∀ x : ℂ, ‖x / μ‖ ≤ ‖x‖ := fun x => by
      rw [norm_div]; exact div_le_self (norm_nonneg _) hge
    have h7 : ‖w‖ ≤ ‖ν‖ + 1 := by
      refine (norm_sub_le _ _).trans ?_
      rw [norm_one]; linarith [hdiv ν]
    have h8 : w.re ≤ ν.re - 1 + ‖ν‖ * (δ * (‖ν‖ + 1)) := by
      have e : w = ν - 1 + ν * (-(δ * w)) / μ := by
        have : -(δ * w) = 1 - μ := by linear_combination h6
        rw [this, hw]; field_simp; ring
      have e1 := (Complex.re_le_norm (ν * (-(δ * w)) / μ)).trans (hdiv _)
      rw [norm_mul, norm_neg, norm_mul, Complex.norm_real, Real.norm_of_nonneg h3.le] at e1
      have e2 : ‖ν‖ * (δ * ‖w‖) ≤ ‖ν‖ * (δ * (‖ν‖ + 1)) := by gcongr
      have e3 := congrArg Complex.re e
      simp only [Complex.add_re, Complex.sub_re, Complex.one_re] at e3
      linarith
    have h9 : ‖μ‖ ^ 2 = 1 + 2 * δ * w.re + δ ^ 2 * ‖w‖ ^ 2 := by
      rw [← Complex.normSq_eq_norm_sq, ← Complex.normSq_eq_norm_sq, h6, Complex.normSq_apply, Complex.normSq_apply]
      simp; ring
    have h10 : ‖w‖ ^ 2 ≤ (‖ν‖ + 1) ^ 2 := by gcongr
    have h11 : 1 ≤ ‖μ‖ ^ 2 := one_le_pow₀ hge
    have h12 := mul_le_mul_of_nonneg_left h8 (by positivity : 0 ≤ 2 * δ)
    have h13 := mul_le_mul_of_nonneg_left h10 (by positivity : 0 ≤ δ ^ 2)
    have h14 := mul_lt_mul_of_pos_left h5 h3
    nlinarith

/-- What uniform damping can stabilise, one-sided damping can. -/
theorem re_roundTrip_lt_one_of_uniform {B : Matrix m n ℝ} {C : Matrix n m ℝ}
    (h : ∀ μ ∈ eigenvalues (sweepJacobian B C), μ.re < 1) : ∀ ν ∈ eigenvalues (B * C), ν.re < 1 := by
  intro ν hν
  rcases eq_or_ne ν 0 with rfl | hν0
  · simp
  obtain ⟨l, hl⟩ := IsAlgClosed.exists_pow_nat_eq ν (zero_lt_two' ℕ)
  have hl0 : l ≠ 0 := fun h0 => hν0 (by simp [← hl, h0])
  have key : ∀ x : ℂ, x ≠ 0 → x ^ 2 = ν → x.re < 1 := fun x hx hx2 => h x (by
    rw [← dampedJacobian_one]
    exact (mem_eigenvalues_dampedJacobian one_ne_zero B C hx).2 ⟨ν, hν, by simp [hx2]⟩)
  have h1 := key l hl0 hl
  have h2 := key (-l) (neg_ne_zero.2 hl0) (by rw [neg_sq, hl])
  rw [Complex.neg_re] at h2
  rw [← hl, sq, Complex.mul_re]
  nlinarith [sq_nonneg l.im]

/-- **The two results together.** If every eigenvalue of the round trip has real part below `1`, some
damping of the factor-to-variable messages makes the sweeps converge linearly from every start near
the fixed point, which damping does not move. -/
theorem exists_damping_linear_rate {T : (m ⊕ n → ℝ) → m ⊕ n → ℝ} {B : Matrix m n ℝ} {C : Matrix n m ℝ}
    {x₀ : m ⊕ n → ℝ} (hfix : T x₀ = x₀) (hT : HasFDerivAt T (toCLM (sweepJacobian B C)) x₀)
    (h : ∀ ν ∈ eigenvalues (B * C), ν.re < 1) :
    ∃ δ : ℝ, 0 < δ ∧ δ ≤ 1 ∧ ∃ q : ℝ, 0 < q ∧ q < 1 ∧ ∃ K, ∀ᶠ x in 𝓝 x₀, ∀ k,
      ‖(relax (toCLM (fromBlocks (δ • 1) 0 0 1)) T)^[k] x - x₀‖ ≤ K * q ^ k * ‖x - x₀‖ := by
  obtain ⟨δ, hδ, hδ1, hb⟩ := exists_oneSided_damping_iff.2 h
  obtain ⟨q, hq, hq1, hb'⟩ := hb.exists_lt
  refine ⟨δ, hδ, hδ1, q, hq, hq1, linear_rate (M := dampedJacobian δ B C) (by simp [relax, hfix]) ?_ hq hq1 hb'⟩
  set D := toCLM (fromBlocks (δ • (1 : Matrix m m ℝ)) 0 0 (1 : Matrix n n ℝ))
  have h1 : HasFDerivAt (relax D T)
      (ContinuousLinearMap.id ℝ _ + D.comp (toCLM (sweepJacobian B C) - ContinuousLinearMap.id ℝ _)) x₀ :=
    (hasFDerivAt_id x₀).add (D.hasFDerivAt.comp x₀ (hT.sub (hasFDerivAt_id x₀)))
  refine h1.congr_fderiv ?_
  rw [dampedJacobian_eq]
  refine ContinuousLinearMap.ext fun v => ?_
  change v + _ *ᵥ (sweepJacobian B C *ᵥ v - v) = (1 + _ * (sweepJacobian B C - 1)) *ᵥ v
  rw [Matrix.add_mulVec, ← Matrix.mulVec_mulVec, Matrix.sub_mulVec, Matrix.one_mulVec]

end Damping

/-! ### Pairwise models with binary variables -/

section Pairwise

/-- The message of a factor `exp(J s t)` to `t = ±1` in log-odds form, `½ log (m(+1) / m(-1))` with
`m(t) = ∑ₛ exp(J s t + h s)`, when the variable `s = ±1` sends the **half** log-odds
`h = ½ log (p(+1) / p(-1))`. -/
noncomputable def pairMessage (J h : ℝ) : ℝ :=
  1 / 2 * Real.log ((Real.exp (J + h) + Real.exp (-J - h)) / (Real.exp (-J + h) + Real.exp (J - h)))

theorem pairMessage_eq (J h : ℝ) :
    pairMessage J h = 1 / 2 * (Real.log (Real.cosh (h + J)) - Real.log (Real.cosh (h - J))) := by
  have h1 : Real.exp (J + h) + Real.exp (-J - h) = 2 * Real.cosh (h + J) := by
    rw [Real.cosh_eq]; ring_nf
  have h2 : Real.exp (-J + h) + Real.exp (J - h) = 2 * Real.cosh (h - J) := by
    rw [Real.cosh_eq]; ring_nf
  rw [pairMessage, h1, h2, mul_div_mul_left _ _ two_ne_zero,
    Real.log_div (Real.cosh_pos _).ne' (Real.cosh_pos _).ne']

theorem hasDerivAt_pairMessage (J h : ℝ) :
    HasDerivAt (pairMessage J) (Real.sinh (2 * J) / (2 * (Real.cosh (h + J) * Real.cosh (h - J)))) h := by
  have h1 : HasDerivAt (fun h => Real.log (Real.cosh (h + J))) (Real.sinh (h + J) / Real.cosh (h + J)) h := by
    simpa using (((hasDerivAt_id h).add_const J).cosh).log (Real.cosh_pos _).ne'
  have h2 : HasDerivAt (fun h => Real.log (Real.cosh (h - J))) (Real.sinh (h - J) / Real.cosh (h - J)) h := by
    simpa using (((hasDerivAt_id h).sub_const J).cosh).log (Real.cosh_pos _).ne'
  refine (((h1.sub h2).const_mul (1 / 2)).congr_of_eventuallyEq
    (.of_forall fun h => pairMessage_eq J h)).congr_deriv ?_
  have h3 := (Real.cosh_pos (h + J)).ne'
  have h4 := (Real.cosh_pos (h - J)).ne'
  have h5 : Real.sinh (2 * J) = Real.sinh (h + J) * Real.cosh (h - J) - Real.cosh (h + J) * Real.sinh (h - J) := by
    rw [← Real.sinh_sub]; ring_nf
  rw [h5]
  field_simp

theorem abs_deriv_pairMessage_le (J h : ℝ) :
    |Real.sinh (2 * J) / (2 * (Real.cosh (h + J) * Real.cosh (h - J)))| ≤ Real.tanh |J| := by
  have h1 : Real.cosh (h + J) * Real.cosh (h - J) = Real.cosh J ^ 2 + Real.sinh h ^ 2 := by
    rw [Real.cosh_add, Real.cosh_sub]
    nlinarith [Real.cosh_sq h, Real.cosh_sq J]
  have hc := Real.cosh_pos J
  have h2 : |Real.sinh (2 * J)| = 2 * (Real.sinh |J| * Real.cosh J) := by
    rw [Real.sinh_two_mul, abs_mul, abs_mul, abs_two, abs_of_pos hc, Real.abs_sinh, mul_assoc]
  have hs : 0 ≤ Real.sinh |J| := Real.sinh_nonneg_iff.2 (abs_nonneg _)
  rw [h1, abs_div, h2, abs_of_pos (by positivity : 0 < 2 * (Real.cosh J ^ 2 + Real.sinh h ^ 2)),
    Real.tanh_eq_sinh_div_cosh, Real.cosh_abs, div_le_div_iff₀ (by positivity) hc]
  nlinarith [mul_nonneg hs (sq_nonneg (Real.sinh h))]

/-- A coupling `J` passes on at most the fraction `tanh |J|` of a change. -/
theorem abs_pairMessage_sub_le (J h h' : ℝ) :
    |pairMessage J h - pairMessage J h'| ≤ Real.tanh |J| * |h - h'| :=
  convex_univ.norm_image_sub_le_of_norm_hasDerivWithin_le
    (fun x _ => (hasDerivAt_pairMessage J x).hasDerivWithinAt) (fun x _ => abs_deriv_pairMessage_le J x)
    (Set.mem_univ h') (Set.mem_univ h)

variable {V : Type*} [Fintype V] [DecidableEq V]

/-- The neighbours of `i` except `j`: those whose messages `i` adds up when it answers `j`. -/
noncomputable def others (J : V → V → ℝ) (i j : V) : Finset V := {k | k ≠ j ∧ J k i ≠ 0}

/-- One flooding sweep for `p(s) ∝ exp(∑_{i<j} J i j sᵢ sⱼ + ∑ θ i sᵢ)` in half log-odds, for a **symmetric `J`
with a zero diagonal**; the definition does not enforce either, and a nonzero diagonal would add messages of a variable
to itself. `J i j = 0` means no edge. The state is a pair: `u i j` is the message to the variable `j` from the factor between `i` and
`j`, and `h i j` the message of the variable `i` to that factor, the sum of its field and of what it hears from
its other neighbours. -/
noncomputable def flood (J : V → V → ℝ) (θ : V → ℝ) (x : (V → V → ℝ) × (V → V → ℝ)) :
    (V → V → ℝ) × (V → V → ℝ) :=
  (fun i j => pairMessage (J i j) (x.2 i j), fun i j => θ i + ∑ k ∈ others J i j, x.1 k i)

/-- Two sweeps, seen at the factor-to-variable messages. -/
noncomputable def roundTrip (J : V → V → ℝ) (θ : V → ℝ) (u : V → V → ℝ) : V → V → ℝ :=
  fun i j => pairMessage (J i j) (θ i + ∑ k ∈ others J i j, u k i)

theorem flood_iterate_fst (J : V → V → ℝ) (θ : V → ℝ) (n : ℕ) (x : (V → V → ℝ) × (V → V → ℝ)) :
    ((flood J θ)^[2 * n] x).1 = (roundTrip J θ)^[n] x.1 := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih =>
    rw [Nat.mul_succ, Function.iterate_add_apply, ih, Function.iterate_succ_apply]
    rfl

/-- The round trip contracts the sum of the absolute changes. -/
theorem sum_abs_roundTrip_sub_le {J : V → V → ℝ} {θ : V → ℝ} {c : ℝ}
    (hc0 : 0 ≤ c) (hc : ∀ k i, J k i ≠ 0 → ∑ j ∈ Finset.univ.erase k, Real.tanh |J i j| ≤ c) (u u' : V → V → ℝ) :
    ∑ i, ∑ j, |roundTrip J θ u i j - roundTrip J θ u' i j| ≤ c * ∑ i, ∑ j, |u i j - u' i j| := by
  have ht : ∀ i j, 0 ≤ Real.tanh |J i j| := fun i j => by
    rw [Real.tanh_eq_sinh_div_cosh]
    exact div_nonneg (Real.sinh_nonneg_iff.2 (abs_nonneg _)) (Real.cosh_pos _).le
  have h1 : ∀ i j, |roundTrip J θ u i j - roundTrip J θ u' i j| ≤
      ∑ k, if k ≠ j ∧ J k i ≠ 0 then Real.tanh |J i j| * |u k i - u' k i| else 0 := fun i j => by
    refine (abs_pairMessage_sub_le _ _ _).trans ?_
    rw [add_sub_add_left_eq_sub, ← Finset.sum_sub_distrib, ← Finset.sum_filter, ← Finset.mul_sum]
    exact mul_le_mul_of_nonneg_left (Finset.abs_sum_le_sum_abs _ _) (ht i j)
  calc _ ≤ ∑ i, ∑ j, ∑ k, (if k ≠ j ∧ J k i ≠ 0 then Real.tanh |J i j| * |u k i - u' k i| else 0) :=
        Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => h1 i j
    _ = ∑ i, ∑ k, ∑ j, (if k ≠ j ∧ J k i ≠ 0 then Real.tanh |J i j| * |u k i - u' k i| else 0) :=
        Finset.sum_congr rfl fun i _ => Finset.sum_comm
    _ ≤ ∑ i, ∑ k, c * |u k i - u' k i| := by
        refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun k _ => ?_
        by_cases hk : J k i = 0
        · simp only [hk, ne_eq, not_true_eq_false, and_false, ite_false, Finset.sum_const_zero]
          exact mul_nonneg hc0 (abs_nonneg _)
        · refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_right (hc k i hk) (abs_nonneg _))
          rw [← Finset.sum_filter, Finset.sum_mul]
          refine Finset.sum_congr ?_ fun _ _ => rfl
          ext j; simp [hk, eq_comm]
    _ = _ := by rw [Finset.sum_comm]; simp only [Finset.mul_sum]

/-- **A condition on the couplings alone.** If at every variable `i` the numbers `tanh |J i j|` over all
neighbours but one, whichever it is, add up to at most `c < 1`, flooding converges from **every** start, to a unique fixed
point, and two sweeps shrink the error by the factor `c`. -/
theorem flood_converges (J : V → V → ℝ) (θ : V → ℝ) {c : ℝ} (hc0 : 0 ≤ c) (hc1 : c < 1)
    (hc : ∀ k i, J k i ≠ 0 → ∑ j ∈ Finset.univ.erase k, Real.tanh |J i j| ≤ c) :
    ∃! u₀, roundTrip J θ u₀ = u₀ ∧ ∀ x n,
      ∑ i, ∑ j, |((flood J θ)^[2 * n] x).1 i j - u₀ i j| ≤ c ^ n * ∑ i, ∑ j, |x.1 i j - u₀ i j| := by
  -- Banach's fixed-point theorem in the sum norm
  let S : PiLp 1 (fun _ : V × V => ℝ) → PiLp 1 (fun _ : V × V => ℝ) := fun x =>
    WithLp.toLp 1 fun p => roundTrip J θ (fun i j => x (i, j)) p.1 p.2
  have hd : ∀ x y : PiLp 1 (fun _ : V × V => ℝ), dist x y = ∑ i, ∑ j, |x (i, j) - y (i, j)| := fun x y => by
    rw [PiLp.dist_eq_of_L1, Fintype.sum_prod_type]; rfl
  have hS : ContractingWith ⟨c, hc0⟩ S := by
    refine ⟨hc1, LipschitzWith.of_dist_le_mul fun x y => ?_⟩
    have h := sum_abs_roundTrip_sub_le (θ := θ) hc0 hc (fun i j => x (i, j)) (fun i j => y (i, j))
    rw [hd, hd]
    exact h
  set f := ContractingWith.fixedPoint S hS
  have hf : roundTrip J θ (fun i j => f (i, j)) = fun i j => f (i, j) := by
    have h := hS.fixedPoint_isFixedPt
    funext i j
    exact congrArg (fun x : PiLp 1 (fun _ : V × V => ℝ) => x (i, j)) h
  have hrate : ∀ (u₀ : V → V → ℝ), roundTrip J θ u₀ = u₀ → ∀ u n,
      ∑ i, ∑ j, |(roundTrip J θ)^[n] u i j - u₀ i j| ≤ c ^ n * ∑ i, ∑ j, |u i j - u₀ i j| := by
    intro u₀ hu₀ u n
    induction n with
    | zero => simp
    | succ n ih =>
      have h := sum_abs_roundTrip_sub_le (θ := θ) hc0 hc ((roundTrip J θ)^[n] u) u₀
      rw [hu₀, ← Function.iterate_succ_apply' (roundTrip J θ)] at h
      refine h.trans ?_
      rw [pow_succ', mul_assoc]
      exact mul_le_mul_of_nonneg_left ih hc0
  refine ⟨fun i j => f (i, j), ⟨hf, fun x n => by rw [flood_iterate_fst]; exact hrate _ hf _ n⟩, ?_⟩
  rintro u ⟨hu, -⟩
  have hu' : S (WithLp.toLp 1 fun p => u p.1 p.2) = WithLp.toLp 1 fun p => u p.1 p.2 := by
    ext p; exact congrFun (congrFun hu p.1) p.2
  have := hS.fixedPoint_unique hu'
  funext i j
  exact congrArg (fun x : PiLp 1 (fun _ : V × V => ℝ) => x (i, j)) this

/-- **A single loop, or any graph with at most two neighbours each**: flooding converges from every start,
whatever the couplings and the fields. -/
theorem flood_converges_of_two_neighbours (J : V → V → ℝ) (θ : V → ℝ) (hsymm : ∀ i j, J i j = J j i)
    (hdeg : ∀ i, (Finset.univ.filter fun j => J i j ≠ 0).card ≤ 2) :
    ∃ c, 0 ≤ c ∧ c < 1 ∧ ∃! u₀, roundTrip J θ u₀ = u₀ ∧ ∀ x n,
      ∑ i, ∑ j, |((flood J θ)^[2 * n] x).1 i j - u₀ i j| ≤ c ^ n * ∑ i, ∑ j, |x.1 i j - u₀ i j| := by
  have hlt : ∀ x : ℝ, 0 ≤ Real.tanh |x| ∧ Real.tanh |x| < 1 := fun x => by
    rw [Real.tanh_eq_sinh_div_cosh]
    exact ⟨div_nonneg (Real.sinh_nonneg_iff.2 (abs_nonneg _)) (Real.cosh_pos _).le,
      (div_lt_one (Real.cosh_pos _)).2 (Real.sinh_lt_cosh _)⟩
  obtain ⟨c, hc0, hc1, hc⟩ : ∃ c : ℝ, 0 ≤ c ∧ c < 1 ∧ ∀ p : V × V, Real.tanh |J p.1 p.2| ≤ c := by
    have h : ∀ᶠ c in 𝓝[<] (1 : ℝ), ∀ p : V × V, Real.tanh |J p.1 p.2| < c :=
      eventually_all.2 fun p => nhdsWithin_le_nhds (lt_mem_nhds (hlt _).2)
    obtain ⟨c, h1, h2, h3⟩ := (h.and (Ioo_mem_nhdsLT (zero_lt_one' ℝ))).exists
    exact ⟨c, h2.le, h3, fun p => (h1 p).le⟩
  refine ⟨c, hc0, hc1, flood_converges J θ hc0 hc1 fun k i hk => ?_⟩
  have hsub : ∑ j ∈ Finset.univ.erase k, Real.tanh |J i j| =
      ∑ j ∈ (Finset.univ.filter fun j => J i j ≠ 0).erase k, Real.tanh |J i j| := by
    refine (Finset.sum_subset (Finset.erase_subset_erase _ (Finset.filter_subset _ _)) fun j hj hj' => ?_).symm
    have : J i j = 0 := by
      by_contra h0
      exact hj' (Finset.mem_erase.2 ⟨(Finset.mem_erase.1 hj).1, by simp [h0]⟩)
    simp [this]
  have hcard : ((Finset.univ.filter fun j => J i j ≠ 0).erase k).card ≤ 1 := by
    rw [Finset.card_erase_of_mem (by simpa [hsymm i k] using hk)]
    have := hdeg i
    omega
  rw [hsub]
  calc _ ≤ ∑ j ∈ (Finset.univ.filter fun j => J i j ≠ 0).erase k, c := Finset.sum_le_sum fun j _ => hc (i, j)
    _ = (((Finset.univ.filter fun j => J i j ≠ 0).erase k).card : ℝ) * c := by rw [Finset.sum_const, nsmul_eq_mul]
    _ ≤ 1 * c := mul_le_mul_of_nonneg_right (by exact_mod_cast hcard) hc0
    _ = c := one_mul c

end Pairwise

end Lenticulum.BeliefPropagation
