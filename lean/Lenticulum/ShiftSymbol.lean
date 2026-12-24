import Mathlib.Analysis.Complex.Exponential
import Mathlib.Analysis.InnerProductSpace.LinearMap
import Mathlib.Analysis.InnerProductSpace.Continuous
import Mathlib.Analysis.Normed.Module.FiniteDimension
import Mathlib.GroupTheory.CosetCover
import Mathlib.LinearAlgebra.Vandermonde
import Mathlib.MeasureTheory.Constructions.BorelSpace.Metric
import Mathlib.MeasureTheory.Constructions.BorelSpace.Order
import Mathlib.Tactic

/-!
# A circle on which the symbol of a sum of shifts is not small

Vault note: `RQ-002 Shift Deconvolution with Three or More Noise Draws`, "A circle for each frequency". The symbol `∑ⱼ cⱼ exp (h bⱼ z)` with distinct real `bⱼ` and
coefficients of fixed modulus: for every small `h` one of `q` fixed circles carries the lower bound `C h ^ (q - 1)`.

* `exists_circle`: a polynomial of degree below `q` is bounded below, by its largest coefficient, on one of `q` fixed circles.
* `exists_symbol_lower`: the bound for the symbol.
* `exists_radius`: a measurable choice of the radius for all frequencies `ξ`, with the bound `1 ≤ C (1 + ‖ξ‖) ^ (q - 1) |symbol|`, in which `h` does not occur.
-/

open Finset

namespace Lenticulum

variable {q : ℕ}

/-- The radii `1, 1 + 1/q, …` in `[1, 2)`. -/
noncomputable def circleRadius (q i : ℕ) : ℝ := 1 + i / q

theorem circleRadius_mem {i : ℕ} (hi : i < q) : 1 ≤ circleRadius q i ∧ circleRadius q i ≤ 2 := by
  have hq : (0 : ℝ) < q := by exact_mod_cast (Nat.zero_le i).trans_lt hi
  have h1 : (i : ℝ) / q ≤ 1 := (div_le_one hq).mpr (by exact_mod_cast hi.le)
  have h2 : (0 : ℝ) ≤ i / q := by positivity
  unfold circleRadius; constructor <;> linarith

/-- **A polynomial of degree below `q` is not small on all of `q` circles.** -/
theorem exists_circle (hq : 0 < q) : ∃ κ > 0, ∀ p : Fin q → ℂ, ∃ i : Fin q, ∀ z : ℂ, ‖z‖ = circleRadius q i →
    κ * ‖p‖ ≤ ‖∑ l, p l * z ^ (l : ℕ)‖ := by
  haveI : Nonempty (Fin q) := ⟨⟨0, hq⟩⟩
  have hq' : (0 : ℝ) < q := by exact_mod_cast hq
  set K : Set ((Fin q → ℂ) × (Fin q → ℂ)) := Metric.sphere 0 1 ×ˢ Set.univ.pi fun i : Fin q => Metric.sphere 0 (circleRadius q i) with hK
  have hKc : IsCompact K := (isCompact_sphere _ _).prod (isCompact_univ_pi fun i => isCompact_sphere _ _)
  have hr : ∀ i : Fin q, 0 ≤ circleRadius q i := fun i => zero_le_one.trans (circleRadius_mem i.2).1
  have hKn : K.Nonempty := by
    refine ⟨(fun _ => 1, fun i => (circleRadius q i : ℂ)), ?_, fun i _ => ?_⟩
    · simp [pi_norm_const]
    · simp [abs_of_nonneg (hr i)]
  let f : (Fin q → ℂ) × (Fin q → ℂ) → ℝ := fun x => ∑ i, ‖∑ l, x.1 l * x.2 i ^ (l : ℕ)‖
  have hf : Continuous f := by fun_prop
  obtain ⟨x, hx, hmin⟩ := hKc.exists_isMinOn hKn hf.continuousOn
  have hpos : 0 < f x := by
    refine lt_of_le_of_ne (sum_nonneg fun i _ => norm_nonneg _) fun h0 => ?_
    have h1 := (sum_eq_zero_iff_of_nonneg fun i _ => norm_nonneg _).mp h0.symm
    have hinj : Function.Injective x.2 := fun i j hij => by
      have hi : ‖x.2 i‖ = circleRadius q i := by simpa using hx.2 i (Set.mem_univ i)
      have hj : ‖x.2 j‖ = circleRadius q j := by simpa using hx.2 j (Set.mem_univ j)
      rw [hij, hj, circleRadius, circleRadius, add_right_inj, div_left_inj' hq'.ne'] at hi
      exact Fin.ext (by exact_mod_cast hi.symm)
    have h2 := Matrix.eq_zero_of_forall_index_sum_mul_pow_eq_zero hinj fun j => norm_eq_zero.mp (h1 j (mem_univ j))
    have h3 : ‖x.1‖ = 1 := by simpa using hx.1
    rw [h2, norm_zero] at h3
    exact zero_ne_one h3
  refine ⟨f x / (2 * q), by positivity, fun p => ?_⟩
  rcases eq_or_ne p 0 with rfl | hp
  · exact ⟨⟨0, hq⟩, fun z _ => by simp⟩
  have hpn : 0 < ‖p‖ := norm_pos_iff.mpr hp
  by_contra hcon
  push Not at hcon
  choose z hz hlt using hcon
  have hmem : ((‖p‖⁻¹ : ℂ) • p, z) ∈ K := by
    refine ⟨?_, fun i _ => by simpa using hz i⟩
    simp [norm_smul, hpn.ne']
  have h4 : f x ≤ ∑ i, ‖p‖⁻¹ * ‖∑ l, p l * z i ^ (l : ℕ)‖ := by
    refine (hmin hmem).trans (le_of_eq (sum_congr rfl fun i _ => ?_))
    simp only [Pi.smul_apply, smul_eq_mul, mul_assoc]
    rw [← mul_sum, norm_mul]
    simp
  have h5 : ∑ i, ‖p‖⁻¹ * ‖∑ l, p l * z i ^ (l : ℕ)‖ ≤ ∑ _i : Fin q, f x / (2 * q) := sum_le_sum fun i _ => by
    rw [inv_mul_le_iff₀ hpn, mul_comm]; exact (hlt i).le
  rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at h5
  have h6 : (q : ℝ) * (f x / (2 * q)) = f x / 2 := by field_simp
  linarith

/-- The moments of distinct points determine the coefficients, with a constant. -/
theorem exists_moments_lower {b : Fin q → ℝ} (hb : Function.Injective b) :
    ∃ κ > 0, ∀ c : Fin q → ℂ, κ * ‖c‖ ≤ ‖fun l : Fin q => ∑ j, c j * (b j : ℂ) ^ (l : ℕ)‖ := by
  let T : (Fin q → ℂ) →ₗ[ℂ] Fin q → ℂ :=
    { toFun := fun c l => ∑ j, c j * (b j : ℂ) ^ (l : ℕ)
      map_add' := fun c d => by funext l; simp [add_mul, sum_add_distrib]
      map_smul' := fun r c => by funext l; simp [mul_sum, mul_assoc] }
  have hT : LinearMap.ker T = ⊥ := LinearMap.ker_eq_bot'.mpr fun c hc =>
    Matrix.eq_zero_of_forall_pow_sum_mul_pow_eq_zero (fun i j hij => hb (Complex.ofReal_injective hij)) fun i => congrFun hc i
  obtain ⟨K, hK, hKT⟩ := T.exists_antilipschitzWith hT
  have hK' : (0 : ℝ) < K := hK
  refine ⟨(K : ℝ)⁻¹, by positivity, fun c => ?_⟩
  rw [inv_mul_le_iff₀ hK']
  have := hKT.le_mul_dist c 0
  simp only [dist_zero_right, map_zero] at this
  exact this

/-- The symbol `∑ⱼ cⱼ exp (h bⱼ z)`. -/
noncomputable def shiftSymbol (b : Fin q → ℝ) (h : ℝ) (c : Fin q → ℂ) (z : ℂ) : ℂ := ∑ j, c j * Complex.exp (h * b j * z)

/-- **The symbol on the best circle** is at least `κ h ^ (q - 1)`, uniformly over coefficients with the moduli `g`. -/
theorem exists_symbol_lower {b : Fin q → ℝ} (hb : Function.Injective b) {g : Fin q → ℝ} (hg : g ≠ 0) :
    ∃ κ > 0, ∃ h₀ > 0, h₀ ≤ 1 ∧ ∀ h, 0 < h → h ≤ h₀ → ∀ c : Fin q → ℂ, (∀ j, ‖c j‖ = |g j|) →
      ∃ i : Fin q, ∀ z : ℂ, ‖z‖ = circleRadius q i → κ * h ^ (q - 1) ≤ ‖shiftSymbol b h c z‖ := by
  have hq : 0 < q := by
    rcases Nat.eq_zero_or_pos q with rfl | h
    · exact absurd (Subsingleton.elim g 0) hg
    · exact h
  obtain ⟨κ₁, h₁, H₁⟩ := exists_circle hq
  obtain ⟨κ₂, h₂, H₂⟩ := exists_moments_lower hb
  have hgn : 0 < ‖g‖ := norm_pos_iff.mpr hg
  set B := ‖b‖ with hB
  have hB0 : 0 ≤ B := norm_nonneg b
  set A := κ₁ * (κ₂ * ‖g‖ / (q - 1).factorial) with hA
  have hA0 : 0 < A := by positivity
  set R := ∑ j, |g j| * ((2 * B) ^ q * Real.exp (2 * B)) with hR
  have hR0 : 0 ≤ R := sum_nonneg fun j _ => by positivity
  refine ⟨A / 2, by positivity, min 1 (A / (2 * (R + 1))), by positivity, min_le_left _ _, fun h hh hh0 c hc => ?_⟩
  have hh1 : h ≤ 1 := hh0.trans (min_le_left _ _)
  have hh2 : h * R ≤ A / 2 := by
    have : h * (2 * (R + 1)) ≤ A := (le_div_iff₀ (by positivity)).mp (hh0.trans (min_le_right _ _))
    nlinarith
  have hcn : ‖c‖ = ‖g‖ := by
    refine le_antisymm ((pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr fun j => ?_) ((pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr fun j => ?_)
    · rw [hc]; exact norm_le_pi_norm g j
    · rw [Real.norm_eq_abs, ← hc]; exact norm_le_pi_norm c j
  let p : Fin q → ℂ := fun l => (h ^ (l : ℕ) / (l : ℕ).factorial : ℝ) * ∑ j, c j * (b j : ℂ) ^ (l : ℕ)
  have hp : κ₂ * ‖g‖ / (q - 1).factorial * h ^ (q - 1) ≤ ‖p‖ := by
    have hf : (0 : ℝ) < (q - 1).factorial := by positivity
    have h3 := H₂ c
    rw [hcn] at h3
    have h4 : ‖fun l : Fin q => ∑ j, c j * (b j : ℂ) ^ (l : ℕ)‖ ≤ (q - 1).factorial / h ^ (q - 1) * ‖p‖ := by
      refine (pi_norm_le_iff_of_nonneg (by positivity)).mpr fun l => ?_
      have h5 : h ^ (q - 1) / (q - 1).factorial * ‖∑ j, c j * (b j : ℂ) ^ (l : ℕ)‖ ≤ ‖p l‖ := by
        have hl : (l : ℕ) ≤ q - 1 := Nat.le_sub_one_of_lt l.2
        rw [norm_mul, Complex.norm_real, Real.norm_of_nonneg (by positivity)]
        refine mul_le_mul_of_nonneg_right ?_ (norm_nonneg _)
        exact div_le_div₀ (by positivity) (pow_le_pow_of_le_one hh.le hh1 hl) (by positivity) (by exact_mod_cast Nat.factorial_le hl)
      have h6 := h5.trans (norm_le_pi_norm p l)
      have h7 : (0 : ℝ) < h ^ (q - 1) := by positivity
      rw [div_mul_eq_mul_div, div_le_iff₀ hf] at h6
      rw [div_mul_eq_mul_div, le_div_iff₀ h7]
      linarith
    have h8 := h3.trans h4
    have h7 : (0 : ℝ) < h ^ (q - 1) := by positivity
    rw [div_mul_eq_mul_div, le_div_iff₀ h7] at h8
    rw [div_mul_eq_mul_div, div_le_iff₀ hf]
    linarith
  obtain ⟨i, hi⟩ := H₁ p
  refine ⟨i, fun z hz => ?_⟩
  have hz2 : ‖z‖ ≤ 2 := hz ▸ (circleRadius_mem i.2).2
  have hrem : ‖shiftSymbol b h c z - ∑ l, p l * z ^ (l : ℕ)‖ ≤ h ^ q * R := by
    have e : ∑ l, p l * z ^ (l : ℕ) = ∑ j, c j * ∑ l ∈ range q, (h * b j * z) ^ l / l.factorial := by
      simp_rw [← Fin.sum_univ_eq_sum_range (fun l => (h * (b _ : ℂ) * z) ^ l / (l.factorial : ℂ)) q, mul_sum]
      rw [sum_comm]
      refine sum_congr rfl fun l _ => ?_
      simp only [p, mul_sum, sum_mul]
      refine sum_congr rfl fun j _ => ?_
      push_cast; ring
    rw [e, shiftSymbol, ← sum_sub_distrib, hR, mul_sum]
    refine norm_sum_le_of_le _ fun j _ => ?_
    have hw : ‖(h * b j * z : ℂ)‖ ≤ h * (2 * B) := by
      rw [norm_mul, norm_mul, Complex.norm_real, Complex.norm_real, Real.norm_of_nonneg hh.le]
      have := norm_le_pi_norm b j
      calc h * ‖b j‖ * ‖z‖ ≤ h * B * 2 := by gcongr
        _ = _ := by ring
    have hw' : h * (2 * B) ≤ 2 * B := by nlinarith
    rw [← mul_sub, norm_mul, hc]
    calc |g j| * _ ≤ |g j| * ((h * (2 * B)) ^ q * Real.exp (2 * B)) := by
          refine mul_le_mul_of_nonneg_left ((Complex.norm_exp_sub_sum_le_norm_mul_exp _ q).trans ?_) (abs_nonneg _)
          gcongr
          exact hw.trans hw'
      _ = _ := by rw [mul_pow]; ring
  have h9 := hi z hz
  have h10 : ‖∑ l, p l * z ^ (l : ℕ)‖ ≤ ‖shiftSymbol b h c z‖ + h ^ q * R := by
    have := norm_sub_norm_le (∑ l, p l * z ^ (l : ℕ)) (shiftSymbol b h c z)
    rw [norm_sub_rev] at this
    linarith
  have h11 : h ^ q * R ≤ A / 2 * h ^ (q - 1) := by
    have : h ^ q = h ^ (q - 1) * h := by rw [← pow_succ, Nat.sub_add_cancel hq]
    rw [this, mul_assoc, mul_comm (A / 2)]
    exact mul_le_mul_of_nonneg_left hh2 (by positivity)
  have h12 : A * h ^ (q - 1) ≤ κ₁ * ‖p‖ := by
    rw [hA, mul_assoc]; exact mul_le_mul_of_nonneg_left hp h₁.le
  linarith

section Frequencies

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A direction that separates finitely many points. -/
theorem exists_separating_direction {a : Fin q → E} (ha : Function.Injective a) : ∃ v : E, Function.Injective fun j => inner ℝ v (a j) := by
  by_contra hcon
  push Not at hcon
  have hcov : ⋃ x : {x : Fin q × Fin q // x.1 ≠ x.2}, ((LinearMap.ker (innerSL ℝ (a x.1.1 - a x.1.2)).toLinearMap : Submodule ℝ E) : Set E) =
      Set.univ := by
    refine Set.eq_univ_of_forall fun v => ?_
    obtain ⟨i, j, hij, hne⟩ := Function.not_injective_iff.mp (hcon v)
    refine Set.mem_iUnion.mpr ⟨⟨(i, j), hne⟩, ?_⟩
    simp only [SetLike.mem_coe, LinearMap.mem_ker, ContinuousLinearMap.coe_coe, innerSL_apply_apply]
    rw [real_inner_comm, inner_sub_right, sub_eq_zero]; exact hij
  obtain ⟨x, hx⟩ := Subspace.exists_eq_top_of_iUnion_eq_univ hcov
  have h1 : a x.1.1 - a x.1.2 ∈ LinearMap.ker (innerSL ℝ (a x.1.1 - a x.1.2)).toLinearMap := hx ▸ Submodule.mem_top
  have h2 : inner ℝ (a x.1.1 - a x.1.2) (a x.1.1 - a x.1.2) = (0 : ℝ) := LinearMap.mem_ker.mp h1
  exact x.2 (ha (sub_eq_zero.mp (inner_self_eq_zero.mp h2)))

/-- The coefficients of the symbol at the frequency `ξ`: weights times phases. -/
noncomputable def shiftCoeff (g : Fin q → ℝ) (a : Fin q → E) (h : ℝ) (ξ : E) (j : Fin q) : ℂ :=
  g j * Complex.exp ((2 * Real.pi * (h * inner ℝ ξ (a j)) : ℝ) * Complex.I)

theorem norm_shiftCoeff (g : Fin q → ℝ) (a : Fin q → E) (h : ℝ) (ξ : E) (j : Fin q) : ‖shiftCoeff g a h ξ j‖ = |g j| := by
  rw [shiftCoeff, norm_mul, Complex.norm_exp_ofReal_mul_I, mul_one, Complex.norm_real, Real.norm_eq_abs]

theorem continuous_shiftCoeff (g : Fin q → ℝ) (a : Fin q → E) (h : ℝ) (j : Fin q) : Continuous fun ξ => shiftCoeff g a h ξ j := by
  unfold shiftCoeff; fun_prop

/-- **A measurable radius for every frequency.** Radius 0 for low frequencies, one of the `q` circles for the others. The bound does not contain `h`. -/
theorem exists_radius [MeasurableSpace E] [BorelSpace E] {b : Fin q → ℝ} (hb : Function.Injective b) (a : Fin q → E) {g : Fin q → ℝ}
    (hg : ∑ j, g j ≠ 0) :
    ∃ C > 0, ∃ h₀ > 0, ∀ h, 0 < h → h ≤ h₀ → ∃ ρ : E → ℝ, Measurable ρ ∧ (∀ ξ, 0 ≤ ρ ξ ∧ ρ ξ ≤ 2) ∧
      ∀ ξ z, ‖z‖ = ρ ξ → 1 ≤ C * (1 + ‖ξ‖) ^ (q - 1) * ‖shiftSymbol b h (shiftCoeff g a h ξ) z‖ := by
  classical
  have hg0 : g ≠ 0 := fun h => hg (by simp [h])
  have hq : 0 < q := by
    rcases Nat.eq_zero_or_pos q with rfl | h
    · exact absurd (Subsingleton.elim g 0) hg0
    · exact h
  obtain ⟨κ, hκ, h₀, hh₀, hh₁, H⟩ := exists_symbol_lower hb hg0
  set G := |∑ j, g j| with hG
  have hG0 : 0 < G := abs_pos.mpr hg
  set Q := ∑ j, |g j| * (2 * (2 * Real.pi * ‖a j‖)) with hQ
  have hQ0 : 0 ≤ Q := sum_nonneg fun j _ => by have := Real.pi_pos; positivity
  set P := ∑ j, 2 * Real.pi * ‖a j‖ with hP
  have hP0 : 0 ≤ P := sum_nonneg fun j _ => by have := Real.pi_pos; positivity
  set δ := min (1 / (P + 1)) (G / (2 * (Q + 1))) with hδ
  have hδ0 : 0 < δ := by positivity
  have low : ∀ h, 0 < h → ∀ ξ : E, h * ‖ξ‖ ≤ δ → G / 2 ≤ ‖shiftSymbol b h (shiftCoeff g a h ξ) 0‖ := fun h hh ξ hξ => by
    have e0 : shiftSymbol b h (shiftCoeff g a h ξ) 0 = ∑ j, shiftCoeff g a h ξ j := by simp [shiftSymbol]
    have hin : ∀ j, ‖((2 * Real.pi * (h * inner ℝ ξ (a j)) : ℝ) * Complex.I : ℂ)‖ ≤ 2 * Real.pi * ‖a j‖ * (h * ‖ξ‖) := fun j => by
      rw [norm_mul, Complex.norm_I, mul_one, Complex.norm_real, norm_mul, norm_mul h, Real.norm_of_nonneg (by positivity), Real.norm_of_nonneg hh.le]
      have := norm_inner_le_norm (𝕜 := ℝ) ξ (a j)
      calc _ ≤ 2 * Real.pi * (h * (‖ξ‖ * ‖a j‖)) := by gcongr
        _ = _ := by ring
    have hsmall : ∀ j, 2 * Real.pi * ‖a j‖ * (h * ‖ξ‖) ≤ 1 := fun j => by
      have h1 : 2 * Real.pi * ‖a j‖ ≤ P := single_le_sum (f := fun j => 2 * Real.pi * ‖a j‖) (fun i _ => by have := Real.pi_pos; positivity) (mem_univ j)
      have h2 : h * ‖ξ‖ ≤ 1 / (P + 1) := hξ.trans (min_le_left _ _)
      calc _ ≤ P * (1 / (P + 1)) := by gcongr
        _ ≤ 1 := by rw [mul_one_div, div_le_one (by positivity)]; linarith
    have hdiff : ‖∑ j, shiftCoeff g a h ξ j - ((∑ j, g j : ℝ) : ℂ)‖ ≤ G / 2 := by
      push_cast
      rw [← sum_sub_distrib]
      calc _ ≤ ∑ j, |g j| * (2 * (2 * Real.pi * ‖a j‖)) * (h * ‖ξ‖) := norm_sum_le_of_le _ fun j _ => by
            rw [shiftCoeff, ← mul_sub_one, norm_mul, Complex.norm_real, Real.norm_eq_abs, mul_assoc |g j|]
            refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
            refine (Complex.norm_exp_sub_one_le ((hin j).trans (hsmall j))).trans ?_
            linarith [hin j]
        _ = Q * (h * ‖ξ‖) := by rw [hQ, sum_mul]
        _ ≤ Q * (G / (2 * (Q + 1))) := by gcongr; exact hξ.trans (min_le_right _ _)
        _ ≤ G / 2 := by
            rw [mul_div_assoc', div_le_div_iff₀ (by positivity) (by norm_num)]; nlinarith
    rw [e0]
    have h1 := norm_sub_norm_le (((∑ j, g j : ℝ) : ℂ)) (∑ j, shiftCoeff g a h ξ j)
    rw [norm_sub_rev, Complex.norm_real, Real.norm_eq_abs] at h1
    linarith
  refine ⟨max (2 / G) (1 / (κ * δ ^ (q - 1))), by positivity, h₀, hh₀, fun h hh hle => ?_⟩
  let good : E → ℕ → Prop := fun ξ i => ∀ z : ℂ, ‖z‖ = circleRadius q i → κ * h ^ (q - 1) ≤ ‖shiftSymbol b h (shiftCoeff g a h ξ) z‖
  have hex : ∀ ξ, ∃ i, good ξ i := fun ξ => by
    obtain ⟨i, hi⟩ := H h hh hle (shiftCoeff g a h ξ) (norm_shiftCoeff g a h ξ)
    exact ⟨i, hi⟩
  have hlt : ∀ ξ, Nat.find (hex ξ) < q := fun ξ => by
    obtain ⟨i, hi⟩ := H h hh hle (shiftCoeff g a h ξ) (norm_shiftCoeff g a h ξ)
    exact (Nat.find_min' (hex ξ) hi).trans_lt i.2
  have hgm : ∀ i, MeasurableSet {ξ | good ξ i} := fun i => by
    have : {ξ | good ξ i} = ⋂ z : {z : ℂ // ‖z‖ = circleRadius q i}, {ξ | κ * h ^ (q - 1) ≤ ‖shiftSymbol b h (shiftCoeff g a h ξ) z‖} := by
      ext ξ; simp [good]
    rw [this]
    refine (isClosed_iInter fun z => isClosed_le continuous_const ?_).measurableSet
    unfold shiftSymbol
    exact (continuous_finsetSum _ fun j _ => (continuous_shiftCoeff g a h j).mul continuous_const).norm
  have hfm : Measurable fun ξ => Nat.find (hex ξ) := measurable_find hex hgm
  refine ⟨fun ξ => if h * ‖ξ‖ ≤ δ then 0 else circleRadius q (Nat.find (hex ξ)), ?_, fun ξ => ?_, fun ξ z hz => ?_⟩
  · refine Measurable.ite (measurableSet_le (by fun_prop) measurable_const) measurable_const ?_
    exact (measurable_from_nat (f := circleRadius q)).comp hfm
  · dsimp only
    split_ifs
    · norm_num
    · have := circleRadius_mem (hlt ξ)
      exact ⟨by linarith [this.1], this.2⟩
  · dsimp only at hz
    have h1 : (1 : ℝ) ≤ (1 + ‖ξ‖) ^ (q - 1) := one_le_pow₀ (by linarith [norm_nonneg ξ])
    split_ifs at hz with hc
    · obtain rfl := norm_eq_zero.mp hz
      have h2 := low h hh ξ hc
      calc (1 : ℝ) = 2 / G * 1 * (G / 2) := by field_simp
        _ ≤ _ := by gcongr; exact le_max_left _ _
    · have h2 := Nat.find_spec (hex ξ) z hz
      have h3 : δ ≤ h * (1 + ‖ξ‖) := by nlinarith [not_le.mp hc]
      calc (1 : ℝ) = 1 / (κ * δ ^ (q - 1)) * (κ * δ ^ (q - 1)) := by field_simp
        _ ≤ 1 / (κ * δ ^ (q - 1)) * (κ * (h * (1 + ‖ξ‖)) ^ (q - 1)) := by gcongr
        _ = 1 / (κ * δ ^ (q - 1)) * (1 + ‖ξ‖) ^ (q - 1) * (κ * h ^ (q - 1)) := by rw [mul_pow]; ring
        _ ≤ _ := by gcongr; exact le_max_right _ _

end Frequencies

end Lenticulum
