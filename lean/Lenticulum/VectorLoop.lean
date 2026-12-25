import Mathlib.Analysis.Complex.MeanValue
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Tactic

/-!
# Gaussian belief propagation on a loop of vector variables

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`. The loop of `LoopVariance.lean` with matrices as entries: it is cut at one variable with the
diagonal block `D`, and what is left is a list of pairs (edge block, diagonal block) and a last edge `A₀`. All blocks are complex, so that an edge can be multiplied by a phase. A
real loop is the case of real entries.

* `ports`, `energies_isLeast`, `exact_isLeast`: the elimination of the inner variables. `ports_phase`: a phase on the last edge multiplies `R` and nothing else.
* `leftward_eq`, `rightward_eq`: the messages around the loop.
* `twisted_inv`: the exact covariances for all phases in terms of the covariance of belief propagation and the transport around the loop.
* `covariance_eq_average`: **the covariance of belief propagation is the average of the exact covariances over all phases**.
* `covariance_error`, `exact_iff_transport`, `exact_though_coupled`: when it is exact, and a loop with couplings where it is.
-/

open Matrix Metric
open scoped ComplexOrder

namespace Lenticulum.VectorLoop

variable {n : Type*} [Fintype n] [DecidableEq n]

local notation "Mat" => Matrix n n ℂ

/-! ### Two facts on inverses -/

theorem woodbury {X Y U T : Mat} (hX : IsUnit X.det) (hY : IsUnit Y.det) (hT : T = Y - Uᴴ * X⁻¹ * U) (hu : IsUnit T.det) :
    (X - U * Y⁻¹ * Uᴴ)⁻¹ = X⁻¹ + X⁻¹ * U * T⁻¹ * Uᴴ * X⁻¹ := by
  refine inv_eq_right_inv ?_
  have h1 : Uᴴ * X⁻¹ * U = Y - T := by rw [hT]; abel
  have e : (X - U * Y⁻¹ * Uᴴ) * (X⁻¹ + X⁻¹ * U * T⁻¹ * Uᴴ * X⁻¹) =
      X * X⁻¹ + (X * X⁻¹) * U * T⁻¹ * Uᴴ * X⁻¹ - U * Y⁻¹ * Uᴴ * X⁻¹ - U * Y⁻¹ * (Uᴴ * X⁻¹ * U) * T⁻¹ * Uᴴ * X⁻¹ := by noncomm_ring
  rw [e, h1, mul_nonsing_inv _ hX]
  have e2 : U * Y⁻¹ * (Y - T) * T⁻¹ * Uᴴ * X⁻¹ = U * (Y⁻¹ * Y) * T⁻¹ * Uᴴ * X⁻¹ - U * Y⁻¹ * (T * T⁻¹) * Uᴴ * X⁻¹ := by noncomm_ring
  rw [e2, nonsing_inv_mul _ hY, mul_nonsing_inv _ hu]; noncomm_ring

theorem det_unit {X : Mat} (h : X.PosDef) : IsUnit X.det := (isUnit_iff_isUnit_det _).1 h.isUnit

/-- The other Schur complement is positive too. -/
theorem schur_posDef {X Y U : Mat} (hX : X.PosDef) (hY : Y.PosDef) (hT : (Y - Uᴴ * X⁻¹ * U).PosDef) : (X - U * Y⁻¹ * Uᴴ).PosDef := by
  have h := woodbury (det_unit hX) (det_unit hY) rfl (det_unit hT)
  have h1 : (X⁻¹ + X⁻¹ * U * (Y - Uᴴ * X⁻¹ * U)⁻¹ * Uᴴ * X⁻¹).PosDef := by
    refine hX.inv.add_posSemidef ?_
    have := hT.inv.posSemidef.mul_mul_conjTranspose_same (X⁻¹ * U)
    rwa [conjTranspose_mul, hX.inv.isHermitian.eq, ← Matrix.mul_assoc] at this
  rw [← h] at h1
  exact posDef_inv_iff.1 h1

/-! ### Elimination -/

/-- What the inner variables leave: `(P, Q, R)`. -/
noncomputable def ports : List (Mat × Mat) → Mat → Mat × Mat × Mat
  | [], A₀ => (0, 0, A₀)
  | (A, D) :: L, A₀ => (A * (D - (ports L A₀).1)⁻¹ * Aᴴ, (ports L A₀).2.1 + (ports L A₀).2.2ᴴ * (D - (ports L A₀).1)⁻¹ * (ports L A₀).2.2,
      -(A * (D - (ports L A₀).1)⁻¹ * (ports L A₀).2.2))

/-- All pivots of the elimination are positive definite. -/
def Good : List (Mat × Mat) → Mat → Prop
  | [], _ => True
  | (_, D) :: L, A₀ => (D - (ports L A₀).1).PosDef ∧ Good L A₀

/-- The form `x* M y`. -/
def form (M : Mat) (x y : n → ℂ) : ℂ := star x ⬝ᵥ (M *ᵥ y)

/-- The values of twice the energy of the chain over the inner variables, for ends `x` and `z`. -/
def energies : List (Mat × Mat) → Mat → (n → ℂ) → (n → ℂ) → Set ℝ
  | [], A₀, x, z => {2 * (form A₀ x z).re}
  | (A, D) :: L, A₀, x, z => {v | ∃ y, ∃ e ∈ energies L A₀ y z, v = 2 * (form A x y).re + (form D y y).re + e}

omit [DecidableEq n] in
theorem form_conj (M : Mat) (x y : n → ℂ) : (form Mᴴ y x).re = (form M x y).re := by
  have h : form Mᴴ y x = star (form M x y) := by
    rw [form, form, dotProduct_mulVec, ← star_mulVec, star_dotProduct]
  rw [h]; exact Complex.conj_re _

omit [DecidableEq n] in
theorem form_add_left (M : Mat) (x x' y : n → ℂ) : form M (x + x') y = form M x y + form M x' y := by simp only [form, star_add, add_dotProduct]

omit [DecidableEq n] in
theorem form_add_right (M : Mat) (x y y' : n → ℂ) : form M x (y + y') = form M x y + form M x y' := by simp only [form, mulVec_add, dotProduct_add]

omit [DecidableEq n] in
theorem form_mul_right (M N : Mat) (x y : n → ℂ) : form M x (N *ᵥ y) = form (M * N) x y := by simp only [form, mulVec_mulVec]

omit [DecidableEq n] in
theorem form_mul_left (M N : Mat) (x y : n → ℂ) : form M (N *ᵥ x) y = form (Nᴴ * M) x y := by
  rw [form, form, star_mulVec, ← dotProduct_mulVec, mulVec_mulVec]

/-- Completing the square. -/
theorem square {Δ A R : Mat} (hΔ : Δ.PosDef) (x y z : n → ℂ) :
    2 * (form A x y).re + (form Δ y y).re + 2 * (form R y z).re =
      (form Δ (y + ((Δ⁻¹ * Aᴴ) *ᵥ x + (Δ⁻¹ * R) *ᵥ z)) (y + ((Δ⁻¹ * Aᴴ) *ᵥ x + (Δ⁻¹ * R) *ᵥ z))).re - (form (A * Δ⁻¹ * Aᴴ) x x).re
        - (form (Rᴴ * Δ⁻¹ * R) z z).re - 2 * (form (A * Δ⁻¹ * R) x z).re := by
  have hu := det_unit hΔ
  have h1 : Δ * (Δ⁻¹ * Aᴴ) = Aᴴ := by rw [← Matrix.mul_assoc, mul_nonsing_inv _ hu, Matrix.one_mul]
  have h2 : Δ * (Δ⁻¹ * R) = R := by rw [← Matrix.mul_assoc, mul_nonsing_inv _ hu, Matrix.one_mul]
  have h3 : (Δ⁻¹ * Aᴴ)ᴴ = A * Δ⁻¹ := by rw [conjTranspose_mul, conjTranspose_conjTranspose, hΔ.inv.isHermitian.eq]
  have h4 : (Δ⁻¹ * R)ᴴ = Rᴴ * Δ⁻¹ := by rw [conjTranspose_mul, hΔ.inv.isHermitian.eq]
  have h5 : A * Δ⁻¹ * Δ = A := by rw [Matrix.mul_assoc, nonsing_inv_mul _ hu, Matrix.mul_one]
  have h6 : Rᴴ * Δ⁻¹ * Δ = Rᴴ := by rw [Matrix.mul_assoc, nonsing_inv_mul _ hu, Matrix.mul_one]
  simp only [form_add_left, form_add_right, form_mul_right, form_mul_left, h1, h2, h3, h4, h5, h6, Complex.add_re]
  have e1 := form_conj A x y
  have e2 := form_conj R y z
  have e3 := form_conj (A * Δ⁻¹ * R) x z
  rw [conjTranspose_mul, conjTranspose_mul, hΔ.inv.isHermitian.eq] at e3
  simp only [Matrix.mul_assoc] at *
  linarith

/-- **Elimination**: the least energy for given ends. -/
theorem energies_isLeast : ∀ {L : List (Mat × Mat)} {A₀ : Mat}, Good L A₀ → ∀ x z : n → ℂ,
    IsLeast (energies L A₀ x z) (-(form (ports L A₀).1 x x).re - (form (ports L A₀).2.1 z z).re + 2 * (form (ports L A₀).2.2 x z).re)
  | [], A₀, _, x, z => by simp [energies, ports, form]
  | (A, D) :: L, A₀, h, x, z => by
    obtain ⟨hD, hL⟩ := h
    have ih := energies_isLeast hL
    simp only [ports, energies]
    generalize (ports L A₀).1 = P at *
    generalize (ports L A₀).2.1 = Q at *
    generalize (ports L A₀).2.2 = R at *
    have hs := fun y => square (A := A) (R := R) hD x y z
    have a1 : ∀ y, (form (D - P) y y).re = (form D y y).re - (form P y y).re := fun y => by simp only [form, sub_mulVec, dotProduct_sub, Complex.sub_re]
    have a2 : (form (Q + Rᴴ * (D - P)⁻¹ * R) z z).re = (form Q z z).re + (form (Rᴴ * (D - P)⁻¹ * R) z z).re := by simp only [form, add_mulVec, dotProduct_add, Complex.add_re]
    have a3 : (form (-(A * (D - P)⁻¹ * R)) x z).re = -(form (A * (D - P)⁻¹ * R) x z).re := by simp only [form, neg_mulVec, dotProduct_neg, Complex.neg_re]
    rw [a2, a3]
    constructor
    · refine ⟨-(((D - P)⁻¹ * Aᴴ) *ᵥ x + ((D - P)⁻¹ * R) *ᵥ z), _, (ih _ z).1, ?_⟩
      have h1 := hs (-(((D - P)⁻¹ * Aᴴ) *ᵥ x + ((D - P)⁻¹ * R) *ᵥ z))
      rw [neg_add_cancel, a1, show form (D - P) 0 0 = 0 by simp [form], Complex.zero_re] at h1
      linarith
    · rintro _ ⟨y, e, hy, rfl⟩
      have h1 := (ih y z).2 hy
      have h2 := hs y
      have h3 := hD.posSemidef.re_dotProduct_nonneg (y + (((D - P)⁻¹ * Aᴴ) *ᵥ x + ((D - P)⁻¹ * R) *ᵥ z))
      change 0 ≤ (form (D - P) _ _).re at h3
      rw [a1 y] at h2
      linarith

/-- The exact precision of the cut variable, whose own diagonal block is `D`. -/
noncomputable def exact (L : List (Mat × Mat)) (A₀ D : Mat) : Mat := D - (ports L A₀).1 - (ports L A₀).2.1 + (ports L A₀).2.2 + (ports L A₀).2.2ᴴ

/-- **It is the exact one**: the least energy of the closed loop with the value `x` at the cut variable. -/
theorem exact_isLeast {L : List (Mat × Mat)} {A₀ : Mat} (h : Good L A₀) (D : Mat) (x : n → ℂ) :
    IsLeast ((fun e => (form D x x).re + e) '' energies L A₀ x x) (form (exact L A₀ D) x x).re := by
  have h1 := energies_isLeast h x x
  have h2 : (form (exact L A₀ D) x x).re = (form D x x).re + (-(form (ports L A₀).1 x x).re - (form (ports L A₀).2.1 x x).re + 2 * (form (ports L A₀).2.2 x x).re) := by
    have h3 := form_conj (ports L A₀).2.2 x x
    simp only [form, exact, add_mulVec, sub_mulVec, dotProduct_add, dotProduct_sub, Complex.add_re, Complex.sub_re] at h3 ⊢
    linarith
  rw [h2]
  exact ⟨⟨_, h1.1, rfl⟩, by rintro _ ⟨e, he, rfl⟩; exact add_le_add_right (h1.2 he) _⟩

/-- **A phase on the last edge** multiplies `R` and changes nothing else. -/
theorem ports_phase {z : ℂ} (hz : star z * z = 1) : ∀ (L : List (Mat × Mat)) (A₀ : Mat), ports L (z • A₀) = ((ports L A₀).1, (ports L A₀).2.1, z • (ports L A₀).2.2)
  | [], A₀ => rfl
  | (A, D) :: L, A₀ => by
    simp only [ports, ports_phase hz L A₀, conjTranspose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul, smul_neg]
    rw [mul_comm z (star z), hz, one_smul]

theorem good_phase {z : ℂ} (hz : star z * z = 1) : ∀ {L : List (Mat × Mat)} {A₀ : Mat}, Good L A₀ → Good L (z • A₀)
  | [], _, _ => trivial
  | (_, _) :: L, A₀, h => ⟨by rw [ports_phase hz]; exact h.1, good_phase hz h.2⟩

/-! ### Messages -/

/-- The message that arrives at the first end, if the variable at the other end sends the precision `X` into the last edge. -/
noncomputable def leftward : List (Mat × Mat) → Mat → Mat → Mat
  | [], A₀, X => A₀ * X⁻¹ * A₀ᴴ
  | (A, D) :: L, A₀, X => A * (D - leftward L A₀ X)⁻¹ * Aᴴ

/-- The same in the other direction. -/
noncomputable def rightward : List (Mat × Mat) → Mat → Mat → Mat
  | [], A₀, X => A₀ᴴ * X⁻¹ * A₀
  | (A, D) :: L, A₀, X => rightward L A₀ (D - Aᴴ * X⁻¹ * A)

theorem leftward_eq : ∀ {L : List (Mat × Mat)} {A₀ X : Mat}, Good L A₀ → (X - (ports L A₀).2.1).PosDef →
    leftward L A₀ X = (ports L A₀).1 + (ports L A₀).2.2 * (X - (ports L A₀).2.1)⁻¹ * (ports L A₀).2.2ᴴ
  | [], A₀, X, _, _ => by simp [leftward, ports]
  | (A, D) :: L, A₀, X, h, hX => by
    obtain ⟨hD, hL⟩ := h
    have ih := @leftward_eq L A₀ X hL
    simp only [ports, leftward] at hX ⊢
    generalize (ports L A₀).1 = P at *
    generalize (ports L A₀).2.1 = Q at *
    generalize (ports L A₀).2.2 = R at *
    have h1 : (X - Q).PosDef := by
      have := hX.add_posSemidef (hD.inv.posSemidef.conjTranspose_mul_mul_same R)
      rwa [show X - (Q + Rᴴ * (D - P)⁻¹ * R) + Rᴴ * (D - P)⁻¹ * R = X - Q by abel] at this
    rw [ih h1, ← sub_sub, woodbury (det_unit hD) (det_unit h1) (T := X - (Q + Rᴴ * (D - P)⁻¹ * R)) (by abel) (det_unit hX)]
    simp only [conjTranspose_neg, conjTranspose_mul, hD.inv.isHermitian.eq]
    noncomm_ring

theorem rightward_eq : ∀ {L : List (Mat × Mat)} {A₀ X : Mat}, Good L A₀ → X.PosDef → (X - (ports L A₀).1).PosDef →
    rightward L A₀ X = (ports L A₀).2.1 + (ports L A₀).2.2ᴴ * (X - (ports L A₀).1)⁻¹ * (ports L A₀).2.2
  | [], A₀, X, _, _, _ => by simp [rightward, ports]
  | (A, D) :: L, A₀, X, h, h0, hX => by
    obtain ⟨hD, hL⟩ := h
    have ih := @rightward_eq L A₀ (D - Aᴴ * X⁻¹ * A) hL
    have hP : (ports L A₀).1.PosSemidef := by
      cases L with
      | nil => exact PosSemidef.zero
      | cons e L => exact hL.1.inv.posSemidef.mul_mul_conjTranspose_same e.1
    simp only [ports, rightward] at hX ⊢
    generalize (ports L A₀).1 = P at *
    generalize (ports L A₀).2.1 = Q at *
    generalize (ports L A₀).2.2 = R at *
    have h1 : (D - P - Aᴴ * X⁻¹ * A).PosDef := by simpa using schur_posDef (U := Aᴴ) hD h0 (by simpa using hX)
    have h2 : D - Aᴴ * X⁻¹ * A - P = D - P - Aᴴ * X⁻¹ * A := by abel
    rw [h2] at ih
    have h3 : (D - Aᴴ * X⁻¹ * A).PosDef := by have := h1.add_posSemidef hP; rwa [show D - P - Aᴴ * X⁻¹ * A + P = D - Aᴴ * X⁻¹ * A by abel] at this
    have h4 := woodbury (U := Aᴴ) (det_unit hD) (det_unit h0) (T := X - A * (D - P)⁻¹ * Aᴴ) (by simp) (det_unit hX)
    rw [conjTranspose_conjTranspose] at h4
    rw [ih h3 h1, h4]
    simp only [conjTranspose_neg, conjTranspose_mul, hD.inv.isHermitian.eq]
    noncomm_ring

/-- A fixed point of the messages around the loop, with the own diagonal block `D` at the cut variable: `m` and `m'` arrive in the two directions. -/
structure Fixed (L : List (Mat × Mat)) (A₀ D m m' : Mat) : Prop where
  left : leftward L A₀ (D - m) = m
  right : rightward L A₀ (D - m') = m'
  pos : (D - m').PosDef
  cavity : (D - m - (ports L A₀).2.1).PosDef
  cavity' : (D - m' - (ports L A₀).1).PosDef

/-! ### All phases -/

/-- The transport of the mean once around the loop. -/
noncomputable def transport (V R : Mat) : Mat := -(V⁻¹ * Rᴴ)

section Factor

variable {T V V' R : Matrix n n ℂ}

/-- The two cavity precisions determine the covariance by one equation. -/
theorem stein (hV : V.PosDef) (hV' : V'.PosDef) (h : V + R * V⁻¹ * Rᴴ = T) (h' : V' + Rᴴ * V'⁻¹ * R = T) (hB : (V + V' - T).PosDef) :
    V⁻¹ = (V + V' - T)⁻¹ - transport V R * (V + V' - T)⁻¹ * (transport V R)ᴴ := by
  have e1 : V + V' - T = V - Rᴴ * V'⁻¹ * R := by rw [← h']; abel
  have e2 : V + V' - T = V' - R * V⁻¹ * Rᴴ := by rw [← h]; abel
  have hw := woodbury (X := V) (Y := V') (U := Rᴴ) (T := V + V' - T) (det_unit hV) (det_unit hV') (by rw [conjTranspose_conjTranspose]; exact e2) (det_unit hB)
  rw [conjTranspose_conjTranspose, ← e1] at hw
  rw [transport, conjTranspose_neg, conjTranspose_mul, conjTranspose_conjTranspose, hV.inv.isHermitian.eq]
  rw [eq_sub_iff_add_eq]
  refine Eq.trans ?_ hw.symm
  noncomm_ring

/-- `1 - w A` is invertible on the closed unit disc. -/
theorem det_ne_zero {A W K : Mat} (hW : W.PosDef) (hK : K.PosDef) (h : K = W - A * W * Aᴴ) {w : ℂ} (hw : ‖w‖ ≤ 1) : (1 - w • A).det ≠ 0 := by
  intro h0
  obtain ⟨v, hv, hv0⟩ := exists_vecMul_eq_zero_iff.2 h0
  set u := star v with hu
  have hu0 : u ≠ 0 := star_ne_zero.2 hv
  have hv1 : v = w • (v ᵥ* A) := by rw [vecMul_sub, vecMul_one, vecMul_smul, sub_eq_zero] at hv0; exact hv0
  have h1 : (form W u u).re = ‖w‖ ^ 2 * (form (A * W * Aᴴ) u u).re := by
    have e : form (A * W * Aᴴ) u u = form W (Aᴴ *ᵥ u) (Aᴴ *ᵥ u) := by
      rw [form_mul_right, form_mul_left, conjTranspose_conjTranspose, Matrix.mul_assoc]
    have e2 : u = star w • (Aᴴ *ᵥ u) := by
      rw [hu, mulVec_conjTranspose, star_star, ← star_smul]; exact congrArg star hv1
    have e3 : form W (star w • (Aᴴ *ᵥ u)) (star w • (Aᴴ *ᵥ u)) = ((‖w‖ ^ 2 : ℝ) : ℂ) * form W (Aᴴ *ᵥ u) (Aᴴ *ᵥ u) := by
      simp only [form, star_smul, star_star, mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul]
      rw [← mul_assoc]; congr 1
      rw [Complex.star_def, mul_comm, Complex.mul_conj, Complex.normSq_eq_norm_sq]
    rw [e, ← Complex.re_ofReal_mul, ← e3, ← e2]
  have h2 : 0 < (form K u u).re := hK.re_dotProduct_pos hu0
  have h3 : (form K u u).re = (form W u u).re - (form (A * W * Aᴴ) u u).re := by rw [h]; simp only [form, sub_mulVec, dotProduct_sub, Complex.sub_re]
  have h4 : 0 ≤ (form (A * W * Aᴴ) u u).re := (hW.posSemidef.mul_mul_conjTranspose_same A).re_dotProduct_nonneg u
  have h5 : ‖w‖ ^ 2 ≤ 1 := pow_le_one₀ (norm_nonneg _) hw
  nlinarith

/-- What a phase adds. -/
noncomputable def shift (A W : Mat) (w : ℂ) : Mat := w • (A * (1 - w • A)⁻¹ * W)

/-- **The exact covariance for the phase `z`** is that of belief propagation, plus a term of the transport and its adjoint. -/
theorem twisted_inv (hV : V.PosDef) (hV' : V'.PosDef) (h : V + R * V⁻¹ * Rᴴ = T) (h' : V' + Rᴴ * V'⁻¹ * R = T) (hB : (V + V' - T).PosDef) {z : ℂ} (hz : ‖z‖ = 1) :
    (T + z • R + star z • Rᴴ)⁻¹ = (V + V' - T)⁻¹ + shift (transport V R) (V + V' - T)⁻¹ (star z) + (shift (transport V R) (V + V' - T)⁻¹ (star z))ᴴ := by
  have hS := stein hV hV' h h' hB
  have hVu := det_unit hV
  have hzz : z * star z = 1 := by rw [Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq, hz]; norm_num
  have hd := det_ne_zero (w := star z) hB.inv hV.inv hS (by rw [norm_star, hz])
  have hWs : ((V + V' - T)⁻¹)ᴴ = (V + V' - T)⁻¹ := hB.inv.isHermitian.eq
  have hVs : Vᴴ = V := hV.isHermitian.eq
  have hVA : V * transport V R = -Rᴴ := by rw [transport, Matrix.mul_neg, ← Matrix.mul_assoc, mul_nonsing_inv _ hVu, Matrix.one_mul]
  have hAV : (transport V R)ᴴ * V = -R := by have := congrArg conjTranspose hVA; rwa [conjTranspose_mul, hVs, conjTranspose_neg, conjTranspose_conjTranspose] at this
  have hAVA : (transport V R)ᴴ * V * transport V R = R * V⁻¹ * Rᴴ := by rw [hAV, transport]; noncomm_ring
  generalize (V + V' - T)⁻¹ = W at *
  generalize transport V R = A at *
  have hf : T + z • R + star z • Rᴴ = (1 - star z • A)ᴴ * V * (1 - star z • A) := by
    rw [conjTranspose_sub, conjTranspose_one, conjTranspose_smul, star_star]
    have e : (1 - z • Aᴴ) * V * (1 - star z • A) = V - z • (Aᴴ * V) - star z • (V * A) + (z * star z) • (Aᴴ * V * A) := by
      simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one, Matrix.smul_mul, Matrix.mul_smul, smul_sub, smul_smul]
      rw [mul_comm z (star z)]; abel
    rw [e, hzz, hAVA, hAV, hVA, ← h, one_smul, smul_neg, smul_neg]; abel
  have hu : IsUnit (1 - star z • A).det := isUnit_iff_ne_zero.2 hd
  have hS' : V⁻¹ = W - (star z • A) * W * (star z • A)ᴴ := by
    rw [hS, conjTranspose_smul, star_star, Matrix.smul_mul, Matrix.smul_mul, Matrix.mul_smul, smul_smul, mul_comm, hzz, one_smul]
  have hsh : shift A W (star z) = (star z • A) * (1 - star z • A)⁻¹ * W := by rw [shift, Matrix.smul_mul, Matrix.smul_mul]
  rw [hf, hsh, Matrix.mul_inv_rev, Matrix.mul_inv_rev, hS', ← conjTranspose_nonsing_inv]
  generalize star z • A = a at *
  have g1 : (1 - a)⁻¹ * (1 - a) = 1 := nonsing_inv_mul _ hu
  have g2 : (1 - a) * (1 - a)⁻¹ = 1 := mul_nonsing_inv _ hu
  generalize (1 - a)⁻¹ = G at *
  have g3 : a * G = G - 1 := by rw [Matrix.sub_mul, Matrix.one_mul] at g2; rw [← g2]; abel
  have g4 : G * a = G - 1 := by rw [Matrix.mul_sub, Matrix.mul_one] at g1; rw [← g1]; abel
  have g5 : aᴴ * Gᴴ = Gᴴ - 1 := by have := congrArg conjTranspose g4; rwa [conjTranspose_mul, conjTranspose_sub, conjTranspose_one] at this
  rw [conjTranspose_mul, g3, conjTranspose_sub, conjTranspose_one, hWs]
  have e : G * ((W - a * W * aᴴ) * Gᴴ) = G * W * Gᴴ - (G * a) * W * (aᴴ * Gᴴ) := by noncomm_ring
  rw [e, g4, g5]; noncomm_ring

theorem differentiableAt_shift (A W : Mat) {w : ℂ} (h : (1 - w • A).det ≠ 0) (i j : n) : DifferentiableAt ℂ (fun w => shift A W w i j) w := by
  have hent : ∀ i j, DifferentiableAt ℂ (fun w : ℂ => (1 - w • A) i j) w := fun i j => by
    change DifferentiableAt ℂ (fun w : ℂ => (1 : Mat) i j - w * A i j) w
    fun_prop
  have hdet : ∀ M : ℂ → Mat, (∀ i j, DifferentiableAt ℂ (fun w => M w i j) w) → DifferentiableAt ℂ (fun w => (M w).det) w := fun M hM => by
    simp only [det_apply]
    exact DifferentiableAt.fun_sum fun σ _ => (DifferentiableAt.fun_finsetProd fun k _ => hM _ _).const_smul _
  have hadj : ∀ i j, DifferentiableAt ℂ (fun w : ℂ => (1 - w • A).adjugate i j) w := fun i j => by
    simp only [adjugate_apply]
    refine hdet _ fun k l => ?_
    simp only [updateRow_apply]
    split_ifs
    · exact differentiableAt_const _
    · exact hent k l
  have hinv : ∀ i j, DifferentiableAt ℂ (fun w : ℂ => (1 - w • A)⁻¹ i j) w := fun i j => by
    simp only [inv_def, Ring.inverse_eq_inv']
    exact ((hdet _ hent).inv h).mul (hadj i j)
  simp only [shift]
  refine differentiableAt_id.mul (DifferentiableAt.fun_sum fun k _ => DifferentiableAt.mul_const (DifferentiableAt.fun_sum fun l _ => ?_) _)
  exact (hinv l k).const_mul _

/-- Two terms without an average, one of them conjugated, do not count. -/
theorem average_aux {f F G : ℂ → ℂ} {c : ℂ} (hf : ∀ z : ℂ, ‖z‖ = 1 → f z = c + F (star z) + star (G (star z))) (hF : ContinuousOn F (sphere 0 |1|))
    (hG : ContinuousOn G (sphere 0 |1|)) (aF : Real.circleAverage F 0 1 = 0) (aG : Real.circleAverage G 0 1 = 0) : Real.circleAverage f 0 1 = c := by
  set G' : ℂ → ℂ := fun w => Complex.conjCLE (G w) with hG'
  have iF : CircleIntegrable F 0 1 := hF.circleIntegrable'
  have iG : CircleIntegrable G 0 1 := hG.circleIntegrable'
  have iG' : CircleIntegrable G' 0 1 := (Complex.conjCLE.continuous.comp_continuousOn hG).circleIntegrable'
  have aG' : Real.circleAverage G' 0 1 = 0 := by
    have h2 := (Complex.conjCLE : ℂ →L[ℝ] ℂ).circleAverage_comp_comm iG
    rw [aG, map_zero] at h2
    exact h2
  have ic : CircleIntegrable (fun _ : ℂ => c) 0 1 := circleIntegrable_const _ _ _
  have e : Set.EqOn f (fun z => ((fun _ => c : ℂ → ℂ) + F + G') z⁻¹) (sphere 0 |1|) := fun z hz => by
    have hz1 : ‖z‖ = 1 := by simpa using hz
    have hz2 : z⁻¹ = star z := by rw [Complex.inv_def, Complex.normSq_eq_norm_sq, hz1]; simp
    rw [hf z hz1]
    simp only [hz2, Pi.add_apply]
    rfl
  clear_value G'
  rw [Real.circleAverage_congr_sphere e, Real.circleAverage_zero_one_congr_inv (f := (fun _ => c : ℂ → ℂ) + F + G'), Real.circleAverage_add (ic.add iF) iG', Real.circleAverage_add ic iF,
    aF, aG', Real.circleAverage_const, add_zero, add_zero]

/-- **The average over all phases** of the exact covariances is the covariance of belief propagation. -/
theorem average (hV : V.PosDef) (hV' : V'.PosDef) (h : V + R * V⁻¹ * Rᴴ = T) (h' : V' + Rᴴ * V'⁻¹ * R = T) (hB : (V + V' - T).PosDef) (i j : n) :
    Real.circleAverage (fun z => (T + z • R + star z • Rᴴ)⁻¹ i j) 0 1 = (V + V' - T)⁻¹ i j := by
  have hS := stein hV hV' h h' hB
  have hd : ∀ w : ℂ, ‖w‖ ≤ 1 → ∀ i j, DifferentiableAt ℂ (fun w => shift (transport V R) (V + V' - T)⁻¹ w i j) w := fun w hw i j =>
    differentiableAt_shift _ _ (det_ne_zero hB.inv hV.inv hS hw) i j
  have hc : ∀ i j, ContinuousOn (fun w => shift (transport V R) (V + V' - T)⁻¹ w i j) (sphere 0 |1|) := fun i j w hw =>
    (hd w (by simpa using (mem_sphere_zero_iff_norm.1 hw).le) i j).continuousAt.continuousWithinAt
  have h0 : ∀ i j, Real.circleAverage (fun w => shift (transport V R) (V + V' - T)⁻¹ w i j) 0 1 = 0 := fun i j => by
    refine (DiffContOnCl.circleAverage ?_).trans (by simp [shift])
    refine DifferentiableOn.diffContOnCl fun w hw => (hd w ?_ i j).differentiableWithinAt
    have := closure_ball_subset_closedBall hw
    simpa using this
  exact average_aux (fun z hz => congrFun (congrFun (twisted_inv hV hV' h h' hB hz) i) j) (hc i j) (hc j i)
    (h0 i j) (h0 j i)

/-- **When it is exact**: the terms of the transport have to cancel. -/
theorem exact_iff_transport (hV : V.PosDef) (hV' : V'.PosDef) (h : V + R * V⁻¹ * Rᴴ = T) (h' : V' + Rᴴ * V'⁻¹ * R = T) (hB : (V + V' - T).PosDef) :
    T + R + Rᴴ = V + V' - T ↔ shift (transport V R) (V + V' - T)⁻¹ 1 + (shift (transport V R) (V + V' - T)⁻¹ 1)ᴴ = 0 := by
  have h1 := twisted_inv hV hV' h h' hB (z := 1) norm_one
  simp only [star_one, one_smul] at h1
  constructor
  · intro e
    rw [e, add_assoc _ (shift _ _ _), left_eq_add] at h1; exact h1
  · intro e
    rw [add_assoc _ (shift _ _ _), e, add_zero] at h1
    have hu : IsUnit (T + R + Rᴴ) := by
      rw [← isUnit_nonsing_inv_iff, h1]; exact hB.inv.isUnit
    have h2 := congrArg Inv.inv h1
    rwa [nonsing_inv_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 hu), nonsing_inv_nonsing_inv _ (det_unit hB)] at h2

end Factor

/-! ### Back to the loop -/

section Loop

variable {L : List (Matrix n n ℂ × Matrix n n ℂ)} {A₀ D m m' : Matrix n n ℂ}

theorem Fixed.equations (h : Good L A₀) (hf : Fixed L A₀ D m m') :
    (D - m - (ports L A₀).2.1) + (ports L A₀).2.2 * (D - m - (ports L A₀).2.1)⁻¹ * (ports L A₀).2.2ᴴ = D - (ports L A₀).1 - (ports L A₀).2.1 ∧
    (D - m' - (ports L A₀).1) + (ports L A₀).2.2ᴴ * (D - m' - (ports L A₀).1)⁻¹ * (ports L A₀).2.2 = D - (ports L A₀).1 - (ports L A₀).2.1 := by
  have h1 := leftward_eq h hf.cavity
  have h2 := rightward_eq h hf.pos hf.cavity'
  rw [hf.left] at h1
  rw [hf.right] at h2
  constructor
  · rw [← sub_eq_iff_eq_add'.2 h1]; abel
  · rw [← sub_eq_iff_eq_add'.2 h2]; abel

omit [Fintype n] [DecidableEq n] in
theorem sum_eq (P Q : Mat) : (D - m - Q) + (D - m' - P) - (D - P - Q) = D - m - m' := by abel

theorem exact_phase (D : Mat) {z : ℂ} (hz : ‖z‖ = 1) :
    exact L (z • A₀) D = D - (ports L A₀).1 - (ports L A₀).2.1 + z • (ports L A₀).2.2 + star z • (ports L A₀).2.2ᴴ := by
  have hzz : star z * z = 1 := by rw [Complex.star_def, mul_comm, Complex.mul_conj, Complex.normSq_eq_norm_sq, hz]; norm_num
  rw [exact, ports_phase hzz, conjTranspose_smul]

/-- **Belief propagation averages over all phases.** At a fixed point with a positive definite precision `D - m - m'`, its covariance of the cut variable is the average, over all phases
`z` on one edge, of the exact covariance. -/
theorem covariance_eq_average (h : Good L A₀) (hf : Fixed L A₀ D m m') (hB : (D - m - m').PosDef) (i j : n) :
    (D - m - m')⁻¹ i j = Real.circleAverage (fun z => (exact L (z • A₀) D)⁻¹ i j) 0 1 := by
  obtain ⟨h1, h2⟩ := hf.equations h
  rw [← sum_eq (ports L A₀).1 (ports L A₀).2.1] at hB ⊢
  rw [← average hf.cavity hf.cavity' h1 h2 hB i j]
  refine Real.circleAverage_congr_sphere fun z hz => ?_
  simp only [exact_phase D (show ‖z‖ = 1 by simpa using hz)]

/-- **The error**: the exact covariance minus that of belief propagation. -/
theorem covariance_error (h : Good L A₀) (hf : Fixed L A₀ D m m') (hB : (D - m - m').PosDef) :
    (exact L A₀ D)⁻¹ - (D - m - m')⁻¹ = shift (transport (D - m - (ports L A₀).2.1) (ports L A₀).2.2) (D - m - m')⁻¹ 1 +
      (shift (transport (D - m - (ports L A₀).2.1) (ports L A₀).2.2) (D - m - m')⁻¹ 1)ᴴ := by
  obtain ⟨h1, h2⟩ := hf.equations h
  rw [← sum_eq (ports L A₀).1 (ports L A₀).2.1] at hB ⊢
  have h3 := twisted_inv hf.cavity hf.cavity' h1 h2 hB (z := 1) norm_one
  simp only [star_one, one_smul] at h3
  rw [exact, h3]; abel

theorem inv_smul_one {c : ℂ} (hc : c ≠ 0) : (c • (1 : Matrix n n ℂ))⁻¹ = c⁻¹ • 1 :=
  inv_eq_right_inv (by rw [Matrix.smul_mul, Matrix.one_mul, smul_smul, mul_inv_cancel₀ hc, one_smul])

omit [Fintype n] in
theorem posDef_smul_one {c : ℝ} (hc : 0 < c) : ((c : ℂ) • (1 : Matrix n n ℂ)).PosDef := PosDef.one.smul (by exact_mod_cast hc)

/-- **Exact although coupled.** A real loop of three variables in the plane: diagonal blocks `190`, `2`, `2`, edges `3`, `1` and `15` times a rotation with the cosine `-3/5`. The precision `16` of
belief propagation is exact. With the sign of an edge flipped the exact precision is `52`. For scalars this happens only if an edge is missing. -/
theorem exact_though_coupled :
    let one : Matrix (Fin 2) (Fin 2) ℂ := 1
    let L := [((3 : ℂ) • one, (2 : ℂ) • one), (one, (2 : ℂ) • one)]
    let A₀ : Matrix (Fin 2) (Fin 2) ℂ := !![-9, -12; 12, -9]
    let D := (190 : ℂ) • one
    Good L A₀ ∧ Fixed L A₀ D ((15 : ℂ) • one) ((159 : ℂ) • one) ∧ D - (15 : ℂ) • one - (159 : ℂ) • one = (16 : ℂ) • one ∧
      exact L A₀ D = (16 : ℂ) • one ∧ exact L (-A₀) D = (52 : ℂ) • one := by
  intro one L A₀ D
  have hA : A₀ᴴ * A₀ = (225 : ℂ) • one := by
    ext i j; fin_cases i <;> fin_cases j <;> simp [A₀, one, Matrix.mul_apply, Fin.sum_univ_two, Complex.conj_ofNat] <;> norm_num
  have hA' : A₀ * A₀ᴴ = (225 : ℂ) • one := by
    ext i j; fin_cases i <;> fin_cases j <;> simp [A₀, one, Matrix.mul_apply, Fin.sum_univ_two, Complex.conj_ofNat] <;> norm_num
  have hS : A₀ + A₀ᴴ = (-18 : ℂ) • one := by
    ext i j; fin_cases i <;> fin_cases j <;> simp [A₀, one] <;> norm_num
  clear_value A₀
  have c1 : ∀ a b : ℂ, a • one - b • one = (a - b) • one := fun a b => (sub_smul a b one).symm
  have c2 : ∀ a b : ℂ, a • one + b • one = (a + b) • one := fun a b => (add_smul a b one).symm
  have p1 : ports [(one, (2 : ℂ) • one)] A₀ = ((1 / 2 : ℂ) • one, (225 / 2 : ℂ) • one, -((1 / 2 : ℂ) • A₀)) := by
    simp only [ports, sub_zero, zero_add, one, inv_smul_one (two_ne_zero' ℂ), conjTranspose_one, Matrix.one_mul, Matrix.mul_one, Matrix.smul_mul, Matrix.mul_smul]
    rw [hA, smul_smul]; norm_num [one]
  have p2 : ports L A₀ = ((6 : ℂ) • one, (150 : ℂ) • one, A₀) := by
    change ports (((3 : ℂ) • one, (2 : ℂ) • one) :: [(one, (2 : ℂ) • one)]) A₀ = _
    rw [ports, p1]
    have e : (2 : ℂ) • one - (1 / 2 : ℂ) • one = (3 / 2 : ℂ) • one := by rw [c1]; norm_num
    simp only [e, one, inv_smul_one (show (3 / 2 : ℂ) ≠ 0 by norm_num)]
    simp only [conjTranspose_smul, conjTranspose_neg, conjTranspose_one, Matrix.neg_mul, Matrix.mul_neg, neg_neg, Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, Matrix.mul_one,
      hA, smul_smul]
    refine Prod.ext ?_ (Prod.ext ?_ ?_)
    · simp only [Complex.star_def, map_ofNat]; norm_num
    · change _ + _ = _
      rw [smul_neg, neg_neg, smul_smul, ← add_smul, Complex.star_def, map_div₀, map_one, map_ofNat]; norm_num [one]
    · norm_num
  have hG : Good L A₀ := by
    refine ⟨?_, ?_, trivial⟩
    · rw [p1, c1]
      have := posDef_smul_one (n := Fin 2) (show (0 : ℝ) < 3 / 2 by norm_num)
      convert this using 2; norm_num
    · change ((2 : ℂ) • one - 0).PosDef
      rw [sub_zero]; exact_mod_cast posDef_smul_one (n := Fin 2) (show (0 : ℝ) < 2 by norm_num)
  have q1 : (D - (15 : ℂ) • one - (ports L A₀).2.1) = (25 : ℂ) • one := by rw [p2, c1, c1]; norm_num
  have q2 : (D - (159 : ℂ) • one - (ports L A₀).1) = (25 : ℂ) • one := by rw [p2, c1, c1]; norm_num
  have q0 : D - (159 : ℂ) • one = (31 : ℂ) • one := by rw [c1]; norm_num
  have h25 : ((25 : ℂ) • one).PosDef := by exact_mod_cast posDef_smul_one (n := Fin 2) (show (0 : ℝ) < 25 by norm_num)
  have h31 : (D - (159 : ℂ) • one).PosDef := by rw [q0]; exact_mod_cast posDef_smul_one (n := Fin 2) (show (0 : ℝ) < 31 by norm_num)
  have i25 : ((25 : ℂ) • one)⁻¹ = (25 : ℂ)⁻¹ • one := inv_smul_one (by norm_num)
  refine ⟨hG, ⟨?_, ?_, h31, q1 ▸ h25, q2 ▸ h25⟩, ?_, ?_, ?_⟩
  · rw [leftward_eq hG (q1 ▸ h25), q1, i25, p2]
    simp only [Matrix.mul_smul, Matrix.smul_mul, one, Matrix.mul_one, hA', smul_smul, ← add_smul]; norm_num
  · rw [rightward_eq hG h31 (q2 ▸ h25), q2, i25, p2]
    simp only [Matrix.mul_smul, Matrix.smul_mul, one, Matrix.mul_one, hA, smul_smul, ← add_smul]; norm_num
  · rw [c1, c1]; norm_num
  · rw [exact, p2, add_assoc]
    simp only [hS, D, c1, c2]; norm_num
  · have hz : star (-1 : ℂ) * (-1) = 1 := by simp
    rw [← neg_one_smul ℂ A₀, exact, ports_phase hz, p2, add_assoc, conjTranspose_smul, star_neg, star_one, ← smul_add, hS, smul_smul]
    simp only [D, c1, c2]; norm_num

end Loop

end Lenticulum.VectorLoop
