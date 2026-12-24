import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.Matrix.Spectrum
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Tactic

/-!
# Exact maximum likelihood for three Gaussian variables

Vault note: `RQ-004 Is the Bethe Criterion Consistent for Structure Learning`. This file has the exact side: the maximum-likelihood precision matrix with a
given set of edges, for the triangle and for the path `1 - 2 - 3`. The Bethe side is `BetheStructure.lean`.

* `card_le_trace_sub_log_det`: `tr(A S) - log det A - log det S ≥ n`, with equality exactly for `A S = 1`.
* A symmetric `3 × 3` matrix is six numbers (`Six`, `symMat`): the diagonal, then the entries `12`, `23`, `13`.
* `isMLFit_univ_iff`: the fit of the triangle is `S⁻¹`. `isMLFit_path_iff`: the fit of the path is the inverse of `S` with the entry `13` replaced by
  `S₁₂ S₂₃ / S₂₂`.
-/

open Matrix Finset

namespace Lenticulum

section TraceLogDet

variable {n : Type*} [Fintype n] [DecidableEq n]

theorem card_le_trace_sub_log_det_aux {M : Matrix n n ℝ} (hM : M.PosDef) :
    (Fintype.card n : ℝ) ≤ M.trace - Real.log M.det ∧ (M.trace - Real.log M.det = Fintype.card n → M = 1) := by
  have hpos := hM.eigenvalues_pos
  have ht : M.trace = ∑ i, hM.isHermitian.eigenvalues i := by simpa using hM.isHermitian.trace_eq_sum_eigenvalues
  have hd : Real.log M.det = ∑ i, Real.log (hM.isHermitian.eigenvalues i) := by
    rw [show M.det = ∏ i, hM.isHermitian.eigenvalues i by simpa using hM.isHermitian.det_eq_prod_eigenvalues]
    exact Real.log_prod fun i _ => (hpos i).ne'
  have hle : ∀ i ∈ univ, (1 : ℝ) ≤ hM.isHermitian.eigenvalues i - Real.log (hM.isHermitian.eigenvalues i) := fun i _ => by
    linarith [Real.log_le_sub_one_of_pos (hpos i)]
  have hc : (Fintype.card n : ℝ) = ∑ _i : n, (1 : ℝ) := by simp
  rw [ht, hd, ← sum_sub_distrib, hc]
  refine ⟨sum_le_sum hle, fun h => ?_⟩
  have h1 : ∀ i, hM.isHermitian.eigenvalues i = 1 := fun i => by
    by_contra hne
    have := (sum_eq_sum_iff_of_le hle).mp h.symm i (mem_univ i)
    linarith [Real.log_lt_sub_one_of_pos (hpos i) hne]
  rw [hM.isHermitian.spectral_theorem, show (RCLike.ofReal ∘ hM.isHermitian.eigenvalues : n → ℝ) = fun _ => 1 from funext fun i => by simp [h1 i],
    diagonal_one, map_one]

/-- **`tr(A S) - log det A - log det S ≥ n`** for positive definite matrices, with equality exactly for `A S = 1`. -/
theorem card_le_trace_sub_log_det {A S : Matrix n n ℝ} (hA : A.PosDef) (hS : S.PosDef) :
    (Fintype.card n : ℝ) ≤ (A * S).trace - Real.log A.det - Real.log S.det ∧
      ((A * S).trace - Real.log A.det - Real.log S.det = Fintype.card n ↔ A * S = 1) := by
  obtain ⟨B, hBu, hB⟩ : ∃ B : Matrix n n ℝ, IsUnit B ∧ S = Bᴴ * B := by
    obtain ⟨B, hB⟩ : ∃ B : Matrix n n ℝ, S = Bᴴ * B := by
      refine ⟨diagonal (fun i => √(hS.isHermitian.eigenvalues i)) * (star hS.isHermitian.eigenvectorUnitary : Matrix n n ℝ), ?_⟩
      conv_lhs => rw [hS.isHermitian.spectral_theorem, Unitary.conjStarAlgAut_apply]
      have hdd : diagonal (RCLike.ofReal ∘ hS.isHermitian.eigenvalues : n → ℝ) =
          diagonal (fun i => √(hS.isHermitian.eigenvalues i)) * diagonal (fun i => √(hS.isHermitian.eigenvalues i)) := by
        rw [diagonal_mul_diagonal]
        congr 1
        funext i
        simp [Real.mul_self_sqrt (hS.eigenvalues_pos i).le]
      rw [conjTranspose_mul, diagonal_conjTranspose, hdd, star_eq_conjTranspose, conjTranspose_conjTranspose]
      simp only [mul_assoc]
      rfl
    refine ⟨B, ?_, hB⟩
    have : IsUnit S.det := hS.det_pos.ne'.isUnit
    rw [hB, det_mul] at this
    exact (isUnit_iff_isUnit_det B).mpr (isUnit_of_mul_isUnit_right this)
  have hM : (B * A * Bᴴ).PosDef := hA.mul_mul_conjTranspose_same (vecMul_injective_of_isUnit hBu)
  have ht : (B * A * Bᴴ).trace = (A * S).trace := by rw [hB, mul_assoc, trace_mul_comm, mul_assoc]
  have hd : Real.log (B * A * Bᴴ).det = Real.log A.det + Real.log S.det := by
    rw [← Real.log_mul hA.det_pos.ne' hS.det_pos.ne', hB]
    congr 1
    simp only [det_mul]; ring
  obtain ⟨h1, h2⟩ := card_le_trace_sub_log_det_aux hM
  rw [ht, hd] at h1 h2
  refine ⟨by linarith, fun h => ?_, fun h => ?_⟩
  · have h3 := h2 (by linarith)
    obtain ⟨u, rfl⟩ := hBu
    have h4 : A * (u : Matrix n n ℝ)ᴴ = (↑u⁻¹ : Matrix n n ℝ) := by
      calc A * (u : Matrix n n ℝ)ᴴ = ↑u⁻¹ * (↑u * A * (u : Matrix n n ℝ)ᴴ) := by rw [mul_assoc, ← mul_assoc (↑u⁻¹ : Matrix n n ℝ), Units.inv_mul, one_mul]
        _ = _ := by rw [h3, mul_one]
    rw [hB, ← mul_assoc, h4, Units.inv_mul]
  · have h5 : A.det * S.det = 1 := by rw [← det_mul, h, det_one]
    have h6 : Real.log A.det + Real.log S.det = 0 := by rw [← Real.log_mul hA.det_pos.ne' hS.det_pos.ne', h5, Real.log_one]
    rw [h, trace_one]; linarith

end TraceLogDet

/-! ### Three variables -/

/-- A symmetric `3 × 3` matrix: the diagonal, then the entries `12`, `23`, `13`. -/
abbrev Six := Fin 6 → ℝ

/-- The matrix. -/
def symMat (θ : Six) : Matrix (Fin 3) (Fin 3) ℝ := !![θ 0, θ 3, θ 5; θ 3, θ 1, θ 4; θ 5, θ 4, θ 2]

/-- The minor of the variables 1 and 2. -/
def minor12 (θ : Six) : ℝ := θ 0 * θ 1 - θ 3 ^ 2
/-- The minor of the variables 2 and 3. -/
def minor23 (θ : Six) : ℝ := θ 1 * θ 2 - θ 4 ^ 2
/-- The minor of the variables 1 and 3. -/
def minor13 (θ : Six) : ℝ := θ 0 * θ 2 - θ 5 ^ 2

theorem det_symMat (θ : Six) : (symMat θ).det = θ 0 * θ 1 * θ 2 + 2 * θ 3 * θ 4 * θ 5 - θ 0 * θ 4 ^ 2 - θ 1 * θ 5 ^ 2 - θ 2 * θ 3 ^ 2 := by
  rw [symMat, det_fin_three]; simp; ring

theorem symMat_quadratic (θ : Six) (x : Fin 3 → ℝ) : star x ⬝ᵥ (symMat θ *ᵥ x) =
    θ 0 * x 0 ^ 2 + θ 1 * x 1 ^ 2 + θ 2 * x 2 ^ 2 + 2 * (θ 3 * x 0 * x 1 + θ 4 * x 1 * x 2 + θ 5 * x 0 * x 2) := by
  simp [symMat, dotProduct, mulVec, Fin.sum_univ_three]; ring

theorem isHermitian_symMat (θ : Six) : (symMat θ).IsHermitian := by
  ext i j; fin_cases i <;> fin_cases j <;> rfl

theorem symMat_injective : Function.Injective symMat := fun θ θ' h => by
  have h1 : ∀ i j, symMat θ i j = symMat θ' i j := fun i j => by rw [h]
  funext i
  fin_cases i
  · exact h1 0 0
  · exact h1 1 1
  · exact h1 2 2
  · exact h1 0 1
  · exact h1 1 2
  · exact h1 0 2

/-- Sylvester's criterion. -/
theorem posDef_symMat (θ : Six) (h0 : 0 < θ 0) (h1 : 0 < minor12 θ) (h2 : 0 < (symMat θ).det) : (symMat θ).PosDef := by
  refine PosDef.of_dotProduct_mulVec_pos (isHermitian_symMat θ) fun x hx => ?_
  have key : θ 0 * minor12 θ * (star x ⬝ᵥ (symMat θ *ᵥ x)) = minor12 θ * (θ 0 * x 0 + θ 3 * x 1 + θ 5 * x 2) ^ 2 +
      (minor12 θ * x 1 + (θ 0 * θ 4 - θ 3 * θ 5) * x 2) ^ 2 + θ 0 * (symMat θ).det * x 2 ^ 2 := by
    rw [symMat_quadratic, det_symMat, minor12]; ring
  have hp : 0 < θ 0 * minor12 θ := mul_pos h0 h1
  by_contra hneg
  have hle : θ 0 * minor12 θ * (star x ⬝ᵥ (symMat θ *ᵥ x)) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hp.le (not_lt.mp hneg)
  rw [key] at hle
  have a1 : 0 ≤ minor12 θ * (θ 0 * x 0 + θ 3 * x 1 + θ 5 * x 2) ^ 2 := by positivity
  have a2 : 0 ≤ (minor12 θ * x 1 + (θ 0 * θ 4 - θ 3 * θ 5) * x 2) ^ 2 := by positivity
  have a3 : 0 ≤ θ 0 * (symMat θ).det * x 2 ^ 2 := by positivity
  have x2 : x 2 = 0 := by
    have : θ 0 * (symMat θ).det * x 2 ^ 2 = 0 := by linarith
    exact pow_eq_zero_iff two_ne_zero |>.mp ((mul_eq_zero.mp this).resolve_left (mul_pos h0 h2).ne')
  have x1 : x 1 = 0 := by
    have : (minor12 θ * x 1 + (θ 0 * θ 4 - θ 3 * θ 5) * x 2) ^ 2 = 0 := by linarith
    rw [x2, mul_zero, add_zero] at this
    exact (mul_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp this)).resolve_left h1.ne'
  have x0 : x 0 = 0 := by
    have : minor12 θ * (θ 0 * x 0 + θ 3 * x 1 + θ 5 * x 2) ^ 2 = 0 := by linarith
    rw [x2, x1, mul_zero, mul_zero, add_zero, add_zero] at this
    exact (mul_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp ((mul_eq_zero.mp this).resolve_left h1.ne'))).resolve_left h0.ne'
  exact hx (funext fun i => by fin_cases i <;> assumption)

/-- The principal minors of a positive definite matrix. -/
theorem minors_pos {θ : Six} (h : (symMat θ).PosDef) :
    0 < θ 0 ∧ 0 < θ 1 ∧ 0 < θ 2 ∧ 0 < minor12 θ ∧ 0 < minor23 θ ∧ 0 < minor13 θ ∧ 0 < (symMat θ).det := by
  have q := fun x (hx : x ≠ 0) => (symMat_quadratic θ x) ▸ h.dotProduct_mulVec_pos hx
  have h0 : 0 < θ 0 := by simpa using q ![1, 0, 0] fun h => by simpa using congrFun h 0
  have h1 : 0 < θ 1 := by simpa using q ![0, 1, 0] fun h => by simpa using congrFun h 1
  have h2 : 0 < θ 2 := by simpa using q ![0, 0, 1] fun h => by simpa using congrFun h 2
  refine ⟨h0, h1, h2, ?_, ?_, ?_, h.det_pos⟩
  · have := q ![θ 3, -θ 0, 0] fun h => by have := congrFun h 1; simp at this; exact h0.ne' this
    simp at this
    exact pos_of_mul_pos_right (show 0 < θ 0 * minor12 θ by rw [minor12]; nlinarith) h0.le
  · have := q ![0, θ 4, -θ 1] fun h => by have := congrFun h 2; simp at this; exact h1.ne' this
    simp at this
    exact pos_of_mul_pos_right (show 0 < θ 1 * minor23 θ by rw [minor23]; nlinarith) h1.le
  · have := q ![θ 5, 0, -θ 0] fun h => by have := congrFun h 2; simp at this; exact h0.ne' this
    simp at this
    exact pos_of_mul_pos_right (show 0 < θ 0 * minor13 θ by rw [minor13]; nlinarith) h0.le

/-- The pairing `½ tr(θ S)`, the expected energy at second moments `S`. -/
noncomputable def energy (θ S : Six) : ℝ := (θ 0 * S 0 + θ 1 * S 1 + θ 2 * S 2) / 2 + (θ 3 * S 3 + θ 4 * S 4 + θ 5 * S 5)

theorem energy_eq_trace (θ S : Six) : energy θ S = (symMat θ * symMat S).trace / 2 := by
  simp [energy, symMat, trace, Fin.sum_univ_three, mul_apply]; ring

/-- The exact log partition function `log ∫ exp(-½ xᵀ θ x) dx`. -/
noncomputable def logZ (θ : Six) : ℝ := 3 / 2 * Real.log (2 * Real.pi) - Real.log (symMat θ).det / 2

/-- The mean negative log-likelihood of data with second moments `S`. -/
noncomputable def nll (S θ : Six) : ℝ := energy θ S + logZ θ

/-- **An exact maximum-likelihood fit** among the positive definite precision matrices in `𝒢`. -/
structure IsMLFit (𝒢 : Set Six) (S θ : Six) : Prop where
  mem : θ ∈ 𝒢
  posDef : (symMat θ).PosDef
  le : ∀ θ' ∈ 𝒢, (symMat θ').PosDef → nll S θ ≤ nll S θ'

/-- The graphs: the triangle has every edge, the path has no edge `13`. -/
def pathGraph : Set Six := {θ | θ 5 = 0}

/-- The inverse of a symmetric matrix. -/
noncomputable def inv6 (S : Six) : Six :=
  ![minor23 S / (symMat S).det, minor13 S / (symMat S).det, minor12 S / (symMat S).det, (S 4 * S 5 - S 3 * S 2) / (symMat S).det,
    (S 3 * S 5 - S 0 * S 4) / (symMat S).det, (S 3 * S 4 - S 1 * S 5) / (symMat S).det]

theorem inv6_mul {S : Six} (h : (symMat S).det ≠ 0) : symMat (inv6 S) * symMat S = 1 := by
  have hd := det_symMat S
  generalize (symMat S).det = d at h hd
  have hi : inv6 S = ![minor23 S / (symMat S).det, minor13 S / (symMat S).det, minor12 S / (symMat S).det, (S 4 * S 5 - S 3 * S 2) / (symMat S).det,
    (S 3 * S 5 - S 0 * S 4) / (symMat S).det, (S 3 * S 4 - S 1 * S 5) / (symMat S).det] := rfl
  rw [det_symMat, ← hd] at hi
  rw [hi]
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [symMat, mul_apply, Fin.sum_univ_three, minor12, minor23, minor13] <;> field_simp <;> (try rw [hd]) <;> ring

theorem posDef_inv6 {S : Six} (h : (symMat S).PosDef) : (symMat (inv6 S)).PosDef := by
  have h1 : symMat (inv6 S) = (symMat S)⁻¹ := (inv_eq_left_inv (inv6_mul h.det_pos.ne')).symm
  rw [h1]; exact h.inv

/-- The likelihood bound, with the case of equality. -/
theorem nll_ge {S θ : Six} (hS : (symMat S).PosDef) (hθ : (symMat θ).PosDef) :
    3 / 2 * (Real.log (2 * Real.pi) + 1) + Real.log (symMat S).det / 2 ≤ nll S θ ∧
      (nll S θ = 3 / 2 * (Real.log (2 * Real.pi) + 1) + Real.log (symMat S).det / 2 ↔ symMat θ * symMat S = 1) := by
  obtain ⟨h1, h2⟩ := card_le_trace_sub_log_det hθ hS
  rw [Fintype.card_fin] at h1 h2
  push_cast at h1 h2
  rw [nll, logZ, energy_eq_trace]
  refine ⟨by linarith, ?_⟩
  rw [← h2]
  constructor <;> intro h <;> linarith

theorem mul_symMat_eq_one_iff {S θ : Six} (hS : (symMat S).det ≠ 0) : symMat θ * symMat S = 1 ↔ θ = inv6 S := by
  refine ⟨fun h => symMat_injective ?_, fun h => h ▸ inv6_mul hS⟩
  rw [← inv_eq_left_inv h, ← inv_eq_left_inv (inv6_mul hS)]

/-- **The fit of the triangle is `S⁻¹`.** -/
theorem isMLFit_univ_iff {S θ : Six} (hS : (symMat S).PosDef) : IsMLFit Set.univ S θ ↔ θ = inv6 S := by
  have hi := posDef_inv6 hS
  have h0 := (nll_ge hS hi).2.mpr (inv6_mul hS.det_pos.ne')
  constructor
  · intro h
    have h1 := h.le _ (Set.mem_univ _) hi
    exact (mul_symMat_eq_one_iff hS.det_pos.ne').mp ((nll_ge hS h.posDef).2.mp (le_antisymm (h1.trans h0.le) (nll_ge hS h.posDef).1))
  · rintro rfl
    exact ⟨Set.mem_univ _, hi, fun θ' _ hθ' => h0.le.trans (nll_ge hS hθ').1⟩

/-- `S` with the entry `13` that makes 1 and 3 independent given 2. -/
noncomputable def pathMoments (S : Six) : Six := ![S 0, S 1, S 2, S 3, S 4, S 3 * S 4 / S 1]

theorem det_pathMoments {S : Six} (h1 : S 1 ≠ 0) : (symMat (pathMoments S)).det = minor12 S * minor23 S / S 1 := by
  rw [det_symMat]; simp [pathMoments, minor12, minor23]; field_simp; ring

theorem posDef_pathMoments {S : Six} (hS : (symMat S).PosDef) : (symMat (pathMoments S)).PosDef := by
  obtain ⟨h0, h1, -, h12, h23, -, -⟩ := minors_pos hS
  refine posDef_symMat _ (by simpa [pathMoments] using h0) (by simpa [pathMoments, minor12] using h12) ?_
  rw [det_pathMoments h1.ne']; positivity

theorem nll_pathMoments {S θ : Six} (h : θ ∈ pathGraph) : nll (pathMoments S) θ = nll S θ := by
  have h5 : θ 5 = 0 := h
  simp [nll, energy, pathMoments, h5]

theorem inv6_pathMoments_mem {S : Six} (h1 : S 1 ≠ 0) : inv6 (pathMoments S) ∈ pathGraph := by
  change inv6 (pathMoments S) 5 = 0
  have : pathMoments S 3 * pathMoments S 4 - pathMoments S 1 * pathMoments S 5 = 0 := by
    change S 3 * S 4 - S 1 * (S 3 * S 4 / S 1) = 0
    rw [mul_div_cancel₀ _ h1, sub_self]
  change (pathMoments S 3 * pathMoments S 4 - pathMoments S 1 * pathMoments S 5) / _ = 0
  rw [this, zero_div]

/-- **The fit of the path** is the inverse of `pathMoments S`. -/
theorem isMLFit_path_iff {S θ : Six} (hS : (symMat S).PosDef) : IsMLFit pathGraph S θ ↔ θ = inv6 (pathMoments S) := by
  have hP := posDef_pathMoments hS
  have h1 := (minors_pos hS).2.1.ne'
  rw [← isMLFit_univ_iff hP]
  constructor
  · intro h
    have h2 := h.le _ (inv6_pathMoments_mem h1) (posDef_inv6 hP)
    rw [← nll_pathMoments h.mem, ← nll_pathMoments (inv6_pathMoments_mem h1)] at h2
    have h3 := (isMLFit_univ_iff (θ := inv6 (pathMoments S)) hP).mpr rfl
    exact ⟨Set.mem_univ _, h.posDef, fun θ' hθ' hp => h2.trans (h3.le θ' hθ' hp)⟩
  · intro h
    have hm : θ ∈ pathGraph := by rw [(isMLFit_univ_iff hP).mp h]; exact inv6_pathMoments_mem h1
    refine ⟨hm, h.posDef, fun θ' hθ' hp => ?_⟩
    rw [← nll_pathMoments hm, ← nll_pathMoments hθ']
    exact h.le θ' (Set.mem_univ _) hp

end Lenticulum
