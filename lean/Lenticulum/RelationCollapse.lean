import Lenticulum.SquareRootFactors
import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# When a learned relation collapses

`vault/Relation Learners/Why Learned Relations Do Not Collapse.md` §1–§3. The free energy of a factor on observed data is the sum of its energies. It is `-log` of
a likelihood only if the factor is normalised in the data.

* `constant_relation_le`, `shrink_lt`: with fixed noise the relation with all coefficients 0 is the best one, and shrinking the coefficients always helps.
* `scale_noise`, `scale_noise_unbounded`: with learned noise, shrinking both lowers the free energy without bound.
* `normalised_conditional`: with the volume term `-log |det A|` of the data channel, the factor is a normalised conditional density.
* `crossEntropy_ge`: for a normalised model the expected energy is at least the one of the true density. `exact_fit_unbounded`: learned noise and an exact fit are
  still unbounded.
* `loglinear_unbounded`, `loglinear_nonneg`, `hasDerivAt_loglinear`: a log-linear potential without and with its log partition.
* `identity_cell`, `toward_identity`, `hasDerivAt_cell`: an equilibrium cell with an observed state.
-/

open MeasureTheory Matrix Filter Topology Module
open scoped InnerProductSpace

namespace Lenticulum.Collapse

/-! ### Constraint factors -/

section Constraint

variable {N X m : Type*} [Fintype N] [Fintype X] [Fintype m] [DecidableEq m]

/-- The energy of a residual `r` with the noise covariance `Q`. -/
noncomputable def residualEnergy (Q : Matrix m m ℝ) (r : m → ℝ) : ℝ := r ⬝ᵥ (Q⁻¹ *ᵥ r) / 2 + Real.log ((2 * Real.pi) • Q).det / 2

/-- The free energy of the relation `A x = b` on the data `x`, with nothing normalised over the data. -/
noncomputable def constraintLoss (x : N → X → ℝ) (A : Matrix m X ℝ) (b : m → ℝ) (Q : Matrix m m ℝ) : ℝ := ∑ i, residualEnergy Q (A *ᵥ x i - b)

/-- **The relation that holds everywhere is the best one**, for all data. -/
theorem constant_relation_le {Q : Matrix m m ℝ} (hQ : Q.PosDef) (x : N → X → ℝ) (A : Matrix m X ℝ) (b : m → ℝ) :
    constraintLoss x 0 0 Q ≤ constraintLoss x A b Q := by
  refine Finset.sum_le_sum fun i _ => ?_
  have h := hQ.inv.posSemidef.dotProduct_mulVec_nonneg (A *ᵥ x i - b)
  rw [star_trivial] at h
  simp only [residualEnergy, zero_mulVec, sub_zero, mulVec_zero, dotProduct_zero, zero_div, zero_add]
  linarith

/-- **Shrinking the coefficients always helps**, unless all residuals are zero already. -/
theorem shrink_lt {Q : Matrix m m ℝ} (hQ : Q.PosDef) (x : N → X → ℝ) (A : Matrix m X ℝ) (b : m → ℝ) (h : ∃ i, A *ᵥ x i - b ≠ 0) {c : ℝ} (hc0 : 0 ≤ c)
    (hc : c < 1) : constraintLoss x (c • A) (c • b) Q < constraintLoss x A b Q := by
  have h1 : ∀ i, (c • A) *ᵥ x i - c • b = c • (A *ᵥ x i - b) := fun i => by rw [smul_mulVec, smul_sub]
  have h2 : ∀ r : m → ℝ, residualEnergy Q (c • r) = c ^ 2 * (r ⬝ᵥ (Q⁻¹ *ᵥ r)) / 2 + Real.log ((2 * Real.pi) • Q).det / 2 := fun r => by
    rw [residualEnergy, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul]; ring
  have h3 : c ^ 2 < 1 := by nlinarith
  obtain ⟨j, hj⟩ := h
  refine Finset.sum_lt_sum (fun i _ => ?_) ⟨j, Finset.mem_univ _, ?_⟩
  · have h := hQ.inv.posSemidef.dotProduct_mulVec_nonneg (A *ᵥ x i - b)
    rw [star_trivial] at h
    rw [h1, h2, residualEnergy]
    nlinarith
  · have h := hQ.inv.dotProduct_mulVec_pos hj
    rw [star_trivial] at h
    rw [h1, h2, residualEnergy]
    nlinarith

/-- **Scaling the coefficients and the noise together** changes the free energy by `N m log c`, whatever the data. -/
theorem scale_noise {Q : Matrix m m ℝ} (hQ : Q.PosDef) (x : N → X → ℝ) (A : Matrix m X ℝ) (b : m → ℝ) {c : ℝ} (hc : 0 < c) :
    constraintLoss x (c • A) (c • b) (c ^ 2 • Q) = constraintLoss x A b Q + Fintype.card N * Fintype.card m * Real.log c := by
  have h1 : ∀ i, (c • A) *ᵥ x i - c • b = c • (A *ᵥ x i - b) := fun i => by rw [smul_mulVec, smul_sub]
  have hinv : (c ^ 2 • Q)⁻¹ = (c ^ 2)⁻¹ • Q⁻¹ := by
    refine Matrix.inv_eq_left_inv ?_
    rw [smul_mul_smul_comm, inv_mul_cancel₀ (by positivity), one_smul, Matrix.nonsing_inv_mul _ (Matrix.isUnit_iff_isUnit_det _ |>.1 hQ.isUnit)]
  have hdet : Real.log ((2 * Real.pi) • c ^ 2 • Q).det = 2 * Fintype.card m * Real.log c + Real.log ((2 * Real.pi) • Q).det := by
    have hp : 0 < ((2 * Real.pi) • Q).det := (hQ.smul (by positivity : 0 < 2 * Real.pi)).det_pos
    rw [smul_comm, det_smul, Real.log_mul (by positivity) hp.ne', ← pow_mul, Real.log_pow]
    push_cast
    ring
  have h2 : ∀ r : m → ℝ, residualEnergy (c ^ 2 • Q) (c • r) = residualEnergy Q r + Fintype.card m * Real.log c := fun r => by
    rw [residualEnergy, residualEnergy, hinv, hdet, smul_mulVec, mulVec_smul, dotProduct_smul, dotProduct_smul, smul_dotProduct]
    simp only [smul_eq_mul]
    field_simp
    ring
  simp only [constraintLoss, h1, h2]
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  ring

/-- **So learned noise has no minimum**: from any relation the free energy goes to `-∞`. -/
theorem scale_noise_unbounded [Nonempty N] [Nonempty m] {Q : Matrix m m ℝ} (hQ : Q.PosDef) (x : N → X → ℝ) (A : Matrix m X ℝ) (b : m → ℝ) :
    Tendsto (fun c : ℝ => constraintLoss x (c • A) (c • b) (c ^ 2 • Q)) (𝓝[>] 0) atBot := by
  have h1 : Tendsto (fun c : ℝ => constraintLoss x A b Q + Fintype.card N * Fintype.card m * Real.log c) (𝓝[>] 0) atBot :=
    tendsto_atBot_add_const_left _ _ (Real.tendsto_log_nhdsGT_zero.const_mul_atBot (by positivity))
  exact h1.congr' (eventually_mem_nhdsWithin.mono fun c hc => (scale_noise hQ x A b hc).symm)

/-- The same happens if the relation is fixed and holds exactly: an exact fit drives the noise to zero. This is overfitting, and also possible for a normalised
factor. -/
theorem exact_fit_unbounded [Nonempty N] [Nonempty m] {Q : Matrix m m ℝ} (hQ : Q.PosDef) {x : N → X → ℝ} {A : Matrix m X ℝ} {b : m → ℝ} (h : ∀ i, A *ᵥ x i = b) :
    Tendsto (fun c : ℝ => constraintLoss x A b (c ^ 2 • Q)) (𝓝[>] 0) atBot := by
  refine (scale_noise_unbounded hQ x A b).congr fun c => ?_
  have h1 : ∀ i, (c • A) *ᵥ x i - c • b = 0 := fun i => by rw [smul_mulVec, h, sub_self]
  simp only [constraintLoss, h1, h, sub_self]

end Constraint

/-! ### Normalised factors -/

section Normalised

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E]

/-- **With the volume of the data channel** the factor is a normalised conditional density of `y`, for every invertible coefficient `A` and every value `v` that
the other channels give. The residual is whitened. For an equilibrium cell `W y + v'`, `A` is `1 - W`. -/
theorem normalised_conditional (A : E ≃L[ℝ] E) (v : E) :
    ∫ y, Real.exp (-(‖A y + v‖ ^ 2 / 2 + finrank ℝ E / 2 * Real.log (2 * Real.pi) - Real.log |LinearMap.det (A : E →ₗ[ℝ] E)|)) = 1 := by
  have hdet : 0 < |LinearMap.det (A : E →ₗ[ℝ] E)| := abs_pos.2 (LinearEquiv.isUnit_det' A.toLinearEquiv).ne_zero
  have h1 := SquareRoot.integral_branch (R := (A : E →L[ℝ] E)) (U := LinearIsometry.id) (T := A) (fun _ => rfl) 0 (-v)
  have h2 : SquareRoot.residual (LinearIsometry.id : E →ₗᵢ[ℝ] E) (-v) = 0 := by
    have h3 : SquareRoot.coords (LinearIsometry.id : E →ₗᵢ[ℝ] E) (-v) = -v := by
      refine ext_inner_left ℝ fun z => ?_
      rw [← SquareRoot.inner_coords]; rfl
    rw [SquareRoot.residual, h3]; exact sub_self _
  have h4 : ∀ y, Real.exp (-(‖A y + v‖ ^ 2 / 2 + finrank ℝ E / 2 * Real.log (2 * Real.pi) - Real.log |LinearMap.det (A : E →ₗ[ℝ] E)|)) =
      |LinearMap.det (A : E →ₗ[ℝ] E)| * ((2 * Real.pi) ^ (finrank ℝ E / 2 : ℝ))⁻¹ * Real.exp (-SquareRoot.branchEnergy (A : E →L[ℝ] E) 0 (-v) y) := fun y => by
    rw [SquareRoot.branchEnergy, sub_neg_eq_add, Real.rpow_def_of_pos (by positivity), ← Real.exp_neg]
    conv_rhs => enter [1, 1]; rw [← Real.exp_log hdet]
    rw [← Real.exp_add, ← Real.exp_add]
    congr 1
    change _ = _ + -(0 + ‖A y + v‖ ^ 2 / 2)
    ring
  simp only [h4]
  rw [integral_const_mul, h1, h2, norm_zero]
  have h5 : (2 * Real.pi) ^ (finrank ℝ E / 2 : ℝ) ≠ 0 := (Real.rpow_pos_of_pos (by positivity) _).ne'
  field_simp
  simp

/-- **No normalised model beats the truth.** `p` is a positive density of the data and `V` the energy of a normalised model. -/
theorem crossEntropy_ge {Ω : Type*} [MeasurableSpace Ω] {ν : Measure Ω} {p V : Ω → ℝ} (hp : ∀ y, 0 < p y) (hp1 : ∫ y, p y ∂ν = 1) (hV : ∫ y, Real.exp (-V y) ∂ν = 1)
    (hi : Integrable (fun y => p y * V y) ν) (hi' : Integrable (fun y => p y * -Real.log (p y)) ν) :
    ∫ y, p y * -Real.log (p y) ∂ν ≤ ∫ y, p y * V y ∂ν := by
  have ip : Integrable p ν := Integrable.of_integral_ne_zero (by rw [hp1]; exact one_ne_zero)
  have iV : Integrable (fun y => Real.exp (-V y)) ν := Integrable.of_integral_ne_zero (by rw [hV]; exact one_ne_zero)
  have h1 : ∫ y, (p y - Real.exp (-V y)) ∂ν ≤ ∫ y, (p y * V y - p y * -Real.log (p y)) ∂ν := by
    refine integral_mono (ip.sub iV) (hi.sub hi') fun y => ?_
    have h2 := Real.add_one_le_exp (-V y - Real.log (p y))
    rw [Real.exp_sub, Real.exp_log (hp y), le_div_iff₀ (hp y)] at h2
    change p y - Real.exp (-V y) ≤ p y * V y - p y * -Real.log (p y)
    linarith
  rw [integral_sub ip iV, integral_sub hi hi', hp1, hV] at h1
  linarith

end Normalised

/-! ### Log-linear potentials -/

section LogLinear

variable {S E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Without the log partition** the energy of an observed state has no lower bound. -/
theorem loglinear_unbounded (a : S → E) {s : S} (hs : a s ≠ 0) : Tendsto (fun t : ℝ => -⟪t • a s, a s⟫_ℝ) atTop atBot := by
  have h1 : ∀ t : ℝ, -⟪t • a s, a s⟫_ℝ = -(t * ‖a s‖ ^ 2) := fun t => by rw [real_inner_smul_left, real_inner_self_eq_norm_sq]
  simp only [h1]
  exact tendsto_neg_atTop_atBot.comp (tendsto_id.atTop_mul_const (by positivity))

variable [Fintype S]

/-- The log partition. -/
noncomputable def logPartition (a : S → E) (η : E) : ℝ := Real.log (∑ s, Real.exp ⟪η, a s⟫_ℝ)

/-- **With it** the energy is `-log` of a probability, so it is not negative. -/
theorem loglinear_nonneg (a : S → E) (η : E) (s : S) : 0 ≤ -⟪η, a s⟫_ℝ + logPartition a η := by
  have h1 : Real.exp ⟪η, a s⟫_ℝ ≤ ∑ s, Real.exp ⟪η, a s⟫_ℝ := Finset.single_le_sum (f := fun s => Real.exp ⟪η, a s⟫_ℝ) (fun _ _ => (Real.exp_pos _).le) (Finset.mem_univ s)
  have h2 := Real.log_le_log (Real.exp_pos _) h1
  rw [Real.log_exp] at h2
  rw [logPartition]
  linarith

/-- **The gradient of the partition is the contrastive term**: the mean of the features under the model. -/
theorem hasDerivAt_loglinear [Nonempty S] (a : S → E) (η v : E) (s : S) :
    HasDerivAt (fun t : ℝ => -⟪η + t • v, a s⟫_ℝ + logPartition a (η + t • v))
      (-⟪v, a s⟫_ℝ + (∑ s, Real.exp ⟪η, a s⟫_ℝ * ⟪v, a s⟫_ℝ) / ∑ s, Real.exp ⟪η, a s⟫_ℝ) 0 := by
  have h1 : ∀ s, HasDerivAt (fun t : ℝ => ⟪η + t • v, a s⟫_ℝ) ⟪v, a s⟫_ℝ 0 := fun s => by
    have : ∀ t : ℝ, ⟪η + t • v, a s⟫_ℝ = ⟪η, a s⟫_ℝ + t * ⟪v, a s⟫_ℝ := fun t => by rw [inner_add_left, real_inner_smul_left]
    simp only [this]
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const ⟪v, a s⟫_ℝ).const_add ⟪η, a s⟫_ℝ
  have h2 := HasDerivAt.fun_sum (u := Finset.univ) fun s _ => (h1 s).exp
  have h3 := h2.log (Finset.sum_pos (fun s _ => Real.exp_pos _) Finset.univ_nonempty).ne'
  simp only [zero_smul, add_zero] at h3
  exact (h1 s).neg.add h3

end LogLinear

/-! ### Equilibrium cells -/

section Cell

variable {N Z X : Type*} [Fintype N] [NormedAddCommGroup Z] [InnerProductSpace ℝ Z]

/-- The free energy of the cell `g` on observed states and inputs. -/
noncomputable def cellLoss (g : Z → X → Z) (z : N → Z) (x : N → X) : ℝ := ∑ i, ‖z i - g (z i) (x i)‖ ^ 2 / 2

omit [InnerProductSpace ℝ Z] in
/-- **The identity cell** fits every data set exactly, and nothing is better. -/
theorem identity_cell (z : N → Z) (x : N → X) : cellLoss (fun z _ => z) z x = 0 ∧ ∀ g, 0 ≤ cellLoss g z x :=
  ⟨by simp [cellLoss], fun g => Finset.sum_nonneg fun _ _ => by positivity⟩

/-- **The way to the identity cell goes down all the time**: the loss of the mixture `(1 - t) g + t id` is `(1 - t)²` times the loss of `g`. For linear cells the
mixture is a line in the parameters. -/
theorem toward_identity (g : Z → X → Z) (z : N → Z) (x : N → X) (t : ℝ) :
    cellLoss (fun z x => (1 - t) • g z x + t • z) z x = (1 - t) ^ 2 * cellLoss g z x := by
  rw [cellLoss, cellLoss, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  have h : z i - ((1 - t) • g (z i) (x i) + t • z i) = (1 - t) • (z i - g (z i) (x i)) := by module
  rw [h, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]
  ring

/-- The derivative when the cell moves in the direction `z ↦ z` alone, which can have either sign: `-∑ ⟪r i, z i⟫` with the residuals `r`. -/
theorem hasDerivAt_cell (g : Z → X → Z) (z : N → Z) (x : N → X) :
    HasDerivAt (fun t : ℝ => cellLoss (fun z x => g z x + t • z) z x) (-∑ i, ⟪z i - g (z i) (x i), z i⟫_ℝ) 0 := by
  have h1 : ∀ i, HasDerivAt (fun t : ℝ => ‖z i - (g (z i) (x i) + t • z i)‖ ^ 2 / 2) (-⟪z i - g (z i) (x i), z i⟫_ℝ) 0 := fun i => by
    have h2 : HasDerivAt (fun t : ℝ => z i - (g (z i) (x i) + t • z i)) (-z i) 0 := by
      simpa using (((hasDerivAt_id (0 : ℝ)).smul_const (z i)).const_add (g (z i) (x i))).const_sub (z i)
    refine (h2.norm_sq.div_const 2).congr_deriv ?_
    simp
    ring
  refine (HasDerivAt.fun_sum (u := Finset.univ) fun i _ => h1 i).congr_deriv ?_
  rw [Finset.sum_neg_distrib]

end Cell

end Lenticulum.Collapse
