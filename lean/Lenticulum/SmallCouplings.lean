import Lenticulum.GraphExistence
import Mathlib.Order.FixedPoints
import Mathlib.Order.CompleteLatticeIntervals

/-!
# Gaussian belief propagation on a graph with small couplings

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `GraphExistence.lean`. The norm of a coupling is the operator norm.

* `Dominant`: a scalar model on the same graph, with lower bounds for the diagonal blocks and upper bounds for the couplings, is diagonally dominant for some positive weights.
* `exists_cavity`, `contracting_scalar`: the scalar model has a fixed point, and its steps contract.
* `upper_scalar`, `word_le`: it is a certificate for the model with matrices and bounds each of its words.
* `small_couplings`, `small_covers`: so belief propagation converges, its sum over words converges absolutely, and its covariances are the limit of the exact ones on finite covers.
* `beliefs_unique`: two fixed points with absolutely convergent sums have the same beliefs.
-/

open Matrix Filter Topology
open scoped ComplexOrder

universe u

namespace Lenticulum.SmallCouplings

open SeveralLoops LoopWords GraphWords

/-! ### A scalar model on the same graph -/

section Scalar

variable {I : Type*} [Fintype I] [DecidableEq I] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I}

/-- **Small couplings**: `σ v` bounds the diagonal block of `v` from below and `r i` the norm of the coupling `i` from above, and for some positive weights the diagonal dominates. -/
structure Dominant (s t : ι → I) (σ : I → ℝ) (r : ι → ℝ) (x : I → ℝ) : Prop where
  weight : ∀ v, 0 < x v
  size : ∀ i, 0 ≤ r i
  dominant : ∀ v, ∑ l : ι × Bool, (if start s t l = v then r l.1 * x (start s t (bar l)) else 0) < σ v * x v

/-- The cavity precisions of the scalar model, at the start of each step: `w` solves its equations. -/
structure Cavity (s t : ι → I) (σ : I → ℝ) (r : ι → ℝ) (x : I → ℝ) (w : ι × Bool → ℝ) : Prop where
  eq : ∀ l, w l = σ (start s t l) - ∑ l', (if start s t l' = start s t l then r l'.1 ^ 2 / w (bar l') else 0) + r l.1 ^ 2 / w (bar l)
  belief : ∀ v, 0 < σ v - ∑ l, (if start s t l = v then r l.1 ^ 2 / w (bar l) else 0)
  large : ∀ l, r l.1 * x (start s t (bar l)) < w l * x (start s t l)

variable {σ : I → ℝ} {r : ι → ℝ} {x : I → ℝ}

omit [Fintype I] [DecidableEq ι] in
theorem Cavity.pos (h : Dominant s t σ r x) {w : ι × Bool → ℝ} (hw : Cavity s t σ r x w) (l : ι × Bool) : 0 < w l := by
  have h1 := (mul_nonneg (h.size l.1) (h.weight (start s t (bar l))).le).trans_lt (hw.large l)
  exact (mul_pos_iff_of_pos_right (h.weight _)).1 h1

omit [Fintype I] in
/-- **The scalar model has a fixed point.** -/
theorem exists_cavity (h : Dominant s t σ r x) : ∃ w, Cavity s t σ r x w := by
  obtain ⟨d, hd⟩ : ∃ d : ι × Bool → ℝ, d = fun l => r l.1 * x (start s t (bar l)) / x (start s t l) := ⟨_, rfl⟩
  obtain ⟨δ, hδ⟩ : ∃ δ : I → ℝ, δ = fun v => σ v - ∑ l, (if start s t l = v then d l else 0) := ⟨_, rfl⟩
  have hd0 : ∀ l, 0 ≤ d l := fun l => by rw [hd]; exact div_nonneg (mul_nonneg (h.size _) (h.weight _).le) (h.weight _).le
  have hδ0 : ∀ v, 0 < δ v := fun v => by
    have h1 : (∑ l, (if start s t l = v then d l else 0)) * x v = ∑ l : ι × Bool, (if start s t l = v then r l.1 * x (start s t (bar l)) else 0) := by
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun l _ => ?_
      split_ifs with hl
      · rw [hd]; subst hl; exact div_mul_cancel₀ _ (h.weight _).ne'
      · exact zero_mul _
    have h2 := h.dominant v
    rw [← h1] at h2
    rw [hδ]; exact sub_pos.2 (lt_of_mul_lt_mul_right h2 (h.weight v).le)
  let F : (ι × Bool → ℝ) → ι × Bool → ℝ := fun w l => σ (start s t l) - ∑ l' ∈ Finset.univ.erase l, (if start s t l' = start s t l then r l'.1 ^ 2 / w (bar l') else 0)
  let lo : ι × Bool → ℝ := fun l => d l + δ (start s t l)
  let hi : ι × Bool → ℝ := fun l => σ (start s t l)
  have hlo : ∀ l, 0 < lo l := fun l => add_pos_of_nonneg_of_pos (hd0 l) (hδ0 _)
  have hterm : ∀ {w : ι × Bool → ℝ}, lo ≤ w → ∀ l, r l.1 ^ 2 / w (bar l) ≤ d l := fun {w} hw l => by
    have h1 : d (bar l) ≤ w (bar l) := (le_add_of_nonneg_right (hδ0 _).le).trans (hw (bar l))
    have h2 : 0 < w (bar l) := (hlo _).trans_le (hw _)
    rw [div_le_iff₀ h2]
    refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left h1 (hd0 l))
    have h3 := (h.weight (start s t l)).ne'
    have h4 := (h.weight (start s t (bar l))).ne'
    rw [hd]; simp only [bar_bar]
    change _ = _ * (r l.1 * _ / _)
    field_simp
  have hsum : ∀ l, d l + δ (start s t l) = σ (start s t l) - ∑ l' ∈ Finset.univ.erase l, (if start s t l' = start s t l then d l' else 0) := fun l => by
    have h1 := Finset.add_sum_erase Finset.univ (fun l' => if start s t l' = start s t l then d l' else 0) (Finset.mem_univ l)
    simp only [ite_true] at h1
    rw [hδ]; simp only []; rw [← h1]; ring
  have hF : ∀ w, lo ≤ w → lo ≤ F w ∧ F w ≤ hi := fun w hw => by
    constructor
    · intro l
      change d l + δ (start s t l) ≤ σ (start s t l) - _
      rw [hsum]
      refine sub_le_sub_left (Finset.sum_le_sum fun l' _ => ?_) _
      split_ifs
      · exact hterm hw l'
      · exact le_rfl
    · intro l
      refine sub_le_self _ (Finset.sum_nonneg fun l' _ => ?_)
      split_ifs
      · exact div_nonneg (sq_nonneg _) ((hlo _).le.trans (hw _))
      · exact le_rfl
  have hlh : lo ≤ hi := (hF lo le_rfl).1.trans (hF lo le_rfl).2
  have : Fact (lo ≤ hi) := ⟨hlh⟩
  let G : Set.Icc lo hi →o Set.Icc lo hi :=
    { toFun := fun w => ⟨F w, hF w w.2.1⟩
      monotone' := fun a b hab l => by
        refine sub_le_sub_left (Finset.sum_le_sum fun l' _ => ?_) _
        split_ifs
        · exact div_le_div_of_nonneg_left (sq_nonneg _) ((hlo _).trans_le (a.2.1 _)) (hab _)
        · exact le_rfl }
  have hfix := congrArg Subtype.val G.map_lfp
  obtain ⟨w, hw, hw1⟩ : ∃ w : ι × Bool → ℝ, lo ≤ w ∧ F w = w := ⟨G.lfp, G.lfp.2.1, hfix⟩
  refine ⟨w, fun l => ?_, fun v => ?_, fun l => ?_⟩
  · have h1 := Finset.add_sum_erase Finset.univ (fun l' => if start s t l' = start s t l then r l'.1 ^ 2 / w (bar l') else 0) (Finset.mem_univ l)
    simp only [ite_true] at h1
    conv_lhs => rw [← hw1]
    change σ (start s t l) - _ = _
    rw [← h1]; ring
  · refine (hδ0 v).trans_le ?_
    rw [hδ]
    refine sub_le_sub_left (Finset.sum_le_sum fun l _ => ?_) _
    split_ifs
    · exact hterm hw l
    · exact le_rfl
  · have h1 : d l < w l := (lt_add_of_pos_right _ (hδ0 _)).trans_le (hw l)
    rw [hd] at h1
    exact (div_lt_iff₀ (h.weight _)).1 h1

/-- The steps of the scalar model, as matrices over the variables. -/
noncomputable def scalarStep (s t : ι → I) (r : ι → ℝ) (w : ι × Bool → ℝ) (l : ι × Bool) : Matrix I I ℂ := fun u v => if u = start s t l ∧ v = start s t (bar l) then ((r l.1 / w l : ℝ) : ℂ) else 0

/-- The precision of the belief of the scalar model. -/
noncomputable def scalarBelief (s t : ι → I) (σ : I → ℝ) (r : ι → ℝ) (w : ι × Bool → ℝ) (v : I) : ℝ := σ v - ∑ l, (if start s t l = v then r l.1 ^ 2 / w (bar l) else 0)

omit [Fintype I] [DecidableEq ι] in
/-- Weights for the steps of the scalar model: what is left of `x` where a step ends, and what the steps from a variable add up to. -/
theorem exists_end_weights (h : Dominant s t σ r x) {w : ι × Bool → ℝ} (hw : Cavity s t σ r x w) :
    ∃ ρ : ι × Bool → ℝ, (∀ l, 0 < ρ l) ∧ (∀ l, ρ l + r l.1 / w (bar l) * ρ (bar l) = x (start s t (bar l))) ∧
      ∀ v, scalarBelief s t σ r w v * ∑ l, (if start s t l = v then r l.1 / w l * ρ l else 0) =
        scalarBelief s t σ r w v * x v - (σ v * x v - ∑ l : ι × Bool, (if start s t l = v then r l.1 * x (start s t (bar l)) else 0)) := by
  have hw0 := hw.pos h
  obtain ⟨τ, hτ⟩ : ∃ τ : ι × Bool → ℝ, τ = fun l => r l.1 / w l := ⟨_, rfl⟩
  have hτ0 : ∀ l, 0 ≤ τ l := fun l => by rw [hτ]; exact div_nonneg (h.size _) (hw0 l).le
  have hτ1 : ∀ l, τ l * x (start s t (bar l)) < x (start s t l) := fun l => by
    rw [hτ]; simp only []; rw [div_mul_eq_mul_div, div_lt_iff₀ (hw0 l), mul_comm (x _)]; exact hw.large l
  have hD : ∀ l, 0 < 1 - τ l * τ (bar l) := fun l => by
    have h1 := hτ1 l
    have h2 := hτ1 (bar l)
    rw [bar_bar] at h2
    have h3 : τ l * τ (bar l) * x (start s t l) < x (start s t l) := by
      calc _ = τ l * (τ (bar l) * x (start s t l)) := by ring
        _ ≤ τ l * x (start s t (bar l)) := mul_le_mul_of_nonneg_left h2.le (hτ0 l)
        _ < _ := h1
    have h4 : τ l * τ (bar l) < 1 := by
      by_contra h5
      exact absurd h3 (not_lt.2 (le_mul_of_one_le_left (h.weight _).le (not_lt.1 h5)))
    linarith
  obtain ⟨ρ, hρ⟩ : ∃ ρ : ι × Bool → ℝ, ρ = fun l => (x (start s t (bar l)) - τ (bar l) * x (start s t l)) / (1 - τ l * τ (bar l)) := ⟨_, rfl⟩
  have hρ0 : ∀ l, 0 < ρ l := fun l => by
    rw [hρ]; refine div_pos (sub_pos.2 ?_) (hD l)
    have := hτ1 (bar l); rwa [bar_bar] at this
  obtain ⟨b, hb⟩ : ∃ b : I → ℝ, b = fun v => σ v - ∑ l : ι × Bool, (if start s t l = v then r l.1 * τ (bar l) else 0) := ⟨_, rfl⟩
  have hrτ : ∀ l : ι × Bool, r l.1 ^ 2 / w (bar l) = r l.1 * τ (bar l) := fun l => by rw [hτ]; change _ = r l.1 * (r l.1 / _); ring
  have hbw : ∀ l, b (start s t l) = w l - r l.1 * τ (bar l) := fun l => by
    have := hw.eq l; simp only [hrτ] at this; rw [hb]; simp only []; linarith
  -- what a step adds
  have hstep : ∀ l, b (start s t l) * (τ l * ρ l) = r l.1 * (x (start s t (bar l)) - τ (bar l) * x (start s t l)) := fun l => by
    have h1 : w l * τ l = r l.1 := by rw [hτ]; exact mul_div_cancel₀ _ (hw0 l).ne'
    have h2 : b (start s t l) * τ l = r l.1 * (1 - τ l * τ (bar l)) := by rw [hbw]; linear_combination h1
    rw [← mul_assoc, h2, hρ]; simp only []
    rw [mul_assoc, mul_div_cancel₀ _ (hD l).ne']
  have hback : ∀ l, ρ l + τ (bar l) * ρ (bar l) = x (start s t (bar l)) := fun l => by
    have h1 := (hD l).ne'
    rw [hρ]; simp only [bar_bar]
    rw [mul_comm (τ (bar l)) (τ l)]
    rw [mul_div_assoc', ← add_div, div_eq_iff h1]; ring
  have hbb : ∀ v, scalarBelief s t σ r w v = b v := fun v => by rw [scalarBelief, hb]; simp only [hrτ]
  refine ⟨ρ, hρ0, fun l => by have := hback l; rw [hτ] at this; exact this, fun v => ?_⟩
  rw [hbb]
  have hall : b v * ∑ l, (if start s t l = v then τ l * ρ l else 0) = b v * x v - (σ v * x v - ∑ l : ι × Bool, (if start s t l = v then r l.1 * x (start s t (bar l)) else 0)) := by
    rw [Finset.mul_sum]
    have h1 : ∑ l, b v * (if start s t l = v then τ l * ρ l else 0) =
        ∑ l : ι × Bool, (if start s t l = v then r l.1 * x (start s t (bar l)) else 0) - (∑ l : ι × Bool, (if start s t l = v then r l.1 * τ (bar l) else 0)) * x v := by
      rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun l _ => ?_
      split_ifs with hl
      · subst hl; rw [hstep]; ring
      · ring
    rw [h1, hb]; simp only []
    ring
  rw [hτ] at hall
  exact hall

/-- **The steps of the scalar model contract.** -/
theorem contracting_scalar (h : Dominant s t σ r x) {w : ι × Bool → ℝ} (hw : Cavity s t σ r x w) : Contracting (scalarStep s t r w) := by
  have hw0 := hw.pos h
  obtain ⟨ρ, hρ0, hback', hall'⟩ := exists_end_weights h hw
  obtain ⟨τ, hτ⟩ : ∃ τ : ι × Bool → ℝ, τ = fun l => r l.1 / w l := ⟨_, rfl⟩
  have hτ0 : ∀ l, 0 ≤ τ l := fun l => by rw [hτ]; exact div_nonneg (h.size _) (hw0 l).le
  have hback : ∀ l, ρ l + τ (bar l) * ρ (bar l) = x (start s t (bar l)) := fun l => by rw [hτ]; exact hback' l
  have hall : ∀ v, scalarBelief s t σ r w v * ∑ l, (if start s t l = v then τ l * ρ l else 0) < scalarBelief s t σ r w v * x v := fun v => by
    rw [hτ]; simp only []; rw [hall' v]; linarith [h.dominant v]
  have hstrict : ∀ l, ∑ l', (if l' = bar l then 0 else if start s t l' = start s t (bar l) then τ l' * ρ l' else 0) < ρ l := fun l => by
    have h1 : 0 < scalarBelief s t σ r w (start s t (bar l)) := hw.belief _
    have h2 := lt_of_mul_lt_mul_left (hall (start s t (bar l))) h1.le
    have h3 := Finset.add_sum_erase Finset.univ (fun l' => if start s t l' = start s t (bar l) then τ l' * ρ l' else 0) (Finset.mem_univ (bar l))
    simp only [ite_true] at h3
    have h4 : ∑ l', (if l' = bar l then 0 else if start s t l' = start s t (bar l) then τ l' * ρ l' else 0) = ∑ l' ∈ Finset.univ.erase (bar l), if start s t l' = start s t (bar l) then τ l' * ρ l' else 0 := by
      rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ (bar l))]
      simp only [ite_true, zero_add]
      exact Finset.sum_congr rfl fun l' hl' => ite_eq_right (Finset.ne_of_mem_erase hl')
    rw [h4]; linarith [hback l]
  have hnn : ∀ l, 0 ≤ ∑ l', (if l' = bar l then 0 else if start s t l' = start s t (bar l) then τ l' * ρ l' else 0) := fun l => Finset.sum_nonneg fun l' _ => by
    split_ifs
    · exact le_rfl
    · exact mul_nonneg (hτ0 _) (hρ0 _).le
    · exact le_rfl
  obtain ⟨q, hq0, hq1, hq⟩ : ∃ q : ℝ, 0 ≤ q ∧ q < 1 ∧ ∀ l, ∑ l', (if l' = bar l then 0 else if start s t l' = start s t (bar l) then τ l' * ρ l' else 0) ≤ q * ρ l := by
    rcases isEmpty_or_nonempty (ι × Bool) with he | he
    · exact ⟨0, le_rfl, one_pos, fun l => (he.false l).elim⟩
    · obtain ⟨k, hk⟩ := Finite.exists_max fun l => (∑ l', (if l' = bar l then 0 else if start s t l' = start s t (bar l) then τ l' * ρ l' else 0)) / ρ l
      exact ⟨_, div_nonneg (hnn k) (hρ0 k).le, (div_lt_one (hρ0 k)).2 (hstrict k), fun l => (div_le_iff₀ (hρ0 l)).1 (hk l)⟩
  refine ⟨fun l _ => ρ l, q, fun l _ => hρ0 l, hq0, hq1, fun l i hi => ?_⟩
  have hi' : i = start s t (bar l) := by
    obtain ⟨k, hk⟩ := hi
    by_contra h1
    exact hk (ite_eq_right fun h2 => h1 h2.2)
  refine le_trans (le_of_eq (Finset.sum_congr rfl fun l' _ => ?_)) (hq l)
  by_cases h1 : l' = bar l
  · rw [ite_eq_left h1, ite_eq_left h1]
  · rw [ite_eq_right h1, ite_eq_right h1, Finset.sum_eq_single (start s t (bar l')) (fun j _ hj => by simp [scalarStep, hj]) (by simp)]
    subst hi'
    by_cases h2 : start s t l' = start s t (bar l)
    · have e : scalarStep s t r w l' (start s t (bar l)) (start s t (bar l')) = ((τ l' : ℝ) : ℂ) := by rw [hτ]; exact ite_eq_left ⟨h2.symm, rfl⟩
      rw [e, Complex.norm_real, Real.norm_of_nonneg (hτ0 l'), ite_eq_left h2]
    · have e : scalarStep s t r w l' (start s t (bar l)) (start s t (bar l')) = 0 := ite_eq_right fun h3 => h2 h3.1.symm
      rw [e, norm_zero, zero_mul, ite_eq_right h2]

end Scalar

/-! ### Comparison with the scalar model -/

section Norms

open scoped Matrix.Norms.L2Operator

variable {n k : Type*} [Fintype n] [DecidableEq n] [Fintype k] [DecidableEq k]

omit [DecidableEq n] in
theorem norm_sq_form (x : n → ℂ) : (star x ⬝ᵥ x).re = ‖WithLp.toLp 2 x‖ ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq, dotProduct, Complex.re_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Pi.star_apply, Complex.star_def, ← Complex.normSq_eq_conj_mul_self, Complex.ofReal_re, Complex.normSq_eq_norm_sq]

theorem gram_le {A : Matrix k n ℂ} {r : ℝ} (hA : ‖A‖ ≤ r) : (((r ^ 2 : ℝ) : ℂ) • (1 : Matrix k k ℂ) - A * Aᴴ).PosSemidef := by
  refine VectorLoop.psd_of_re ?_ fun x => ?_
  · refine IsHermitian.sub ?_ (isHermitian_mul_conjTranspose_self A)
    rw [IsHermitian, conjTranspose_smul, conjTranspose_one, Complex.star_def, Complex.conj_ofReal]
  · have h1 : (VectorLoop.form (A * Aᴴ) x x).re = ‖WithLp.toLp 2 (Aᴴ *ᵥ x)‖ ^ 2 := by
      rw [← norm_sq_form, VectorLoop.form, ← mulVec_mulVec, dotProduct_mulVec, star_mulVec, conjTranspose_conjTranspose]
    have h2 : (VectorLoop.form (((r ^ 2 : ℝ) : ℂ) • (1 : Matrix k k ℂ)) x x).re = r ^ 2 * ‖WithLp.toLp 2 x‖ ^ 2 := by
      rw [← norm_sq_form, VectorLoop.form, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul, Complex.re_ofReal_mul]
    rw [VectorLoop.form_sub, Complex.sub_re, h1, h2, ← mul_pow, sub_nonneg]
    refine pow_le_pow_left₀ (norm_nonneg _) ((l2_opNorm_mulVec _ _).trans (mul_le_mul_of_nonneg_right ?_ (norm_nonneg _))) 2
    rwa [l2_opNorm_conjTranspose]

/-- A lower bound for a precision is an upper bound for what its inverse does to vectors. -/
theorem inv_mulVec_le {X : Matrix n n ℂ} (hX : X.PosDef) {c : ℝ} (hc : 0 < c) (h : (X - (c : ℂ) • 1).PosSemidef) (y : n → ℂ) : ‖WithLp.toLp 2 (X⁻¹ *ᵥ y)‖ ≤ ‖WithLp.toLp 2 y‖ / c := by
  obtain ⟨u, hu⟩ : ∃ u, u = X⁻¹ *ᵥ y := ⟨_, rfl⟩
  have hy : X *ᵥ u = y := by rw [hu, mulVec_mulVec, mul_nonsing_inv _ (VectorLoop.det_unit hX), one_mulVec]
  have h1 := h.re_dotProduct_nonneg u
  have h2 : (star u ⬝ᵥ ((X - (c : ℂ) • 1) *ᵥ u)).re = (star u ⬝ᵥ y).re - c * ‖WithLp.toLp 2 u‖ ^ 2 := by
    rw [sub_mulVec, dotProduct_sub, hy, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul, Complex.sub_re, Complex.re_ofReal_mul, norm_sq_form]
  change 0 ≤ (star u ⬝ᵥ ((X - (c : ℂ) • 1) *ᵥ u)).re at h1
  have h3 : (star u ⬝ᵥ y).re ≤ ‖WithLp.toLp 2 u‖ * ‖WithLp.toLp 2 y‖ := by
    have h4 : star u ⬝ᵥ y = inner ℂ (WithLp.toLp 2 u) (WithLp.toLp 2 y) := by rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct_comm]
    rw [h4]
    exact (Complex.re_le_norm _).trans (norm_inner_le_norm _ _)
  rw [← hu, le_div_iff₀ hc]
  rcases (norm_nonneg (WithLp.toLp 2 u)).eq_or_lt with h0 | h0
  · rw [← h0, zero_mul]; exact norm_nonneg _
  · refine le_of_mul_le_mul_left ?_ h0
    nlinarith

end Norms

section Compare

open scoped Matrix.Norms.L2Operator MatrixOrder

open GraphExistence

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I}
  {S : ∀ v, Matrix (m v) (m v) ℂ} {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {σ : I → ℝ} {r : ι → ℝ} {x : I → ℝ} {w : ι × Bool → ℝ}

/-- The messages of the scalar model, as multiples of the identity. -/
noncomputable def scalarMessages (m : I → Type*) [∀ v, DecidableEq (m v)] (s t : ι → I) (r : ι → ℝ) (w : ι × Bool → ℝ) : Messages m s t :=
  (fun i => ((r i ^ 2 / w (i, false) : ℝ) : ℂ) • 1, fun i => ((r i ^ 2 / w (i, true) : ℝ) : ℂ) • 1)

omit [Fintype I] [∀ v, Fintype (m v)] [DecidableEq ι] in
theorem load_scalar (v : I) : load (scalarMessages m s t r w) v = ((∑ l : ι × Bool, (if start s t l = v then r l.1 ^ 2 / w (bar l) else 0) : ℝ) : ℂ) • 1 := by
  have h1 : ∀ (u : I) (c : ℝ), (Pi.single u ((c : ℂ) • 1) : ∀ v, Matrix (m v) (m v) ℂ) v = (((if u = v then c else 0 : ℝ)) : ℂ) • 1 := fun u c => by
    by_cases h : u = v
    · subst h; simp
    · rw [Pi.single_eq_of_ne (Ne.symm h), ite_eq_right h]; simp
  rw [load, Finset.sum_apply, Fintype.sum_prod_type, Complex.ofReal_sum, Finset.sum_smul]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Pi.add_apply, scalarMessages, h1, h1, Fintype.sum_bool, Complex.ofReal_add, add_smul]
  rfl

theorem smul_mono {n : Type*} [Fintype n] [DecidableEq n] {a b : ℝ} (h : a ≤ b) : ((a : ℂ) • (1 : Matrix n n ℂ)) ≤ (b : ℂ) • 1 := by
  rw [le_iff, ← sub_smul, ← Complex.ofReal_sub]
  exact PosSemidef.one.smul (by exact_mod_cast sub_nonneg.2 h)

theorem small_message {n k : Type*} [Fintype n] [DecidableEq n] [Fintype k] [DecidableEq k] {X : Matrix n n ℂ} {A : Matrix k n ℂ} {c a : ℝ} (hc : 0 < c) (hX : (c : ℂ) • 1 ≤ X) (hA : ‖A‖ ≤ a) :
    A * X⁻¹ * Aᴴ ≤ ((a ^ 2 / c : ℝ) : ℂ) • 1 := by
  refine (conj_inv_le (VectorLoop.posDef_smul_one hc) hX A).trans ?_
  have hc' : (c : ℂ) ≠ 0 := by exact_mod_cast hc.ne'
  rw [VectorLoop.inv_smul_one hc', Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul, le_iff]
  have h1 := (gram_le hA).smul (a := (c : ℂ)⁻¹) (by rw [← Complex.ofReal_inv]; exact_mod_cast (inv_pos.2 hc).le)
  rw [smul_sub, smul_smul] at h1
  rwa [show ((a ^ 2 / c : ℝ) : ℂ) = (c : ℂ)⁻¹ * ((a ^ 2 : ℝ) : ℂ) by push_cast; ring]

omit [Fintype I] [DecidableEq ι] [∀ v, Fintype (m v)] in
/-- The cavity precisions are larger than those of the scalar model. -/
theorem scalar_le (hw : Cavity s t σ r x w) (hS : ∀ v, ((σ v : ℂ) • 1 : Matrix (m v) (m v) ℂ) ≤ S v) (i : ι) :
    ((w (i, true) : ℂ) • 1 ≤ atStart S (scalarMessages m s t r w) i) ∧ ((w (i, false) : ℂ) • 1 ≤ atEnd S (scalarMessages m s t r w) i) := by
  constructor
  · have h1 := hw.eq (i, true)
    rw [atStart, load_scalar, h1, Complex.ofReal_add, Complex.ofReal_sub, add_smul, sub_smul]
    exact add_le_add_left (sub_le_sub_right (hS (s i)) _) _
  · have h1 := hw.eq (i, false)
    rw [atEnd, load_scalar, h1, Complex.ofReal_add, Complex.ofReal_sub, add_smul, sub_smul]
    exact add_le_add_left (sub_le_sub_right (hS (t i)) _) _

omit [Fintype I] [DecidableEq ι] in
/-- **The scalar model gives a certificate.** -/
theorem upper_scalar (h : Dominant s t σ r x) (hw : Cavity s t σ r x w) (hS : ∀ v, ((σ v : ℂ) • 1 : Matrix (m v) (m v) ℂ) ≤ S v) (hR : ∀ i, ‖R i‖ ≤ r i) : Upper S R (scalarMessages m s t r w) := by
  have hw0 := hw.pos h
  have h0 : ∀ {k : Type _} [Fintype k] [DecidableEq k] (l : ι × Bool), 0 ≤ ((r l.1 ^ 2 / w l : ℝ) : ℂ) • (1 : Matrix k k ℂ) := fun {k} _ _ l => by
    have := smul_mono (n := k) (div_nonneg (sq_nonneg (r l.1)) (hw0 l).le)
    rwa [Complex.ofReal_zero, zero_smul] at this
  refine ⟨⟨fun i => h0 (i, false), fun i => h0 (i, true)⟩, fun v => ?_, fun i => ?_, fun i => ?_⟩
  · refine posDef_of_le (VectorLoop.posDef_smul_one (hw.belief v)) ?_
    rw [load_scalar, Complex.ofReal_sub, sub_smul]
    exact sub_le_sub_right (hS v) _
  · exact small_message (hw0 (i, false)) (scalar_le hw hS i).2 (hR i)
  · have := small_message (hw0 (i, true)) (scalar_le hw hS i).1 (A := (R i)ᴴ) (a := r i) ((l2_opNorm_conjTranspose (R i)).le.trans (hR i))
    rw [conjTranspose_conjTranspose] at this
    exact this

theorem place_mul {u v : I} (T : Matrix (m u) (m v) ℂ) (P : Matrix (Σ v, m v) (Σ v, m v) ℂ) (a : I) (i : m a) (y : Σ v, m v) :
    ((inc u * T * (inc v)ᴴ : Matrix (Σ v, m v) (Σ v, m v) ℂ) * P) ⟨a, i⟩ y = if h : a = u then (T *ᵥ fun k => P ⟨v, k⟩ y) (h ▸ i) else 0 := by
  rw [Matrix.mul_apply]
  split_ifs with h
  · subst h
    rw [Fintype.sum_sigma, Finset.sum_eq_single v (fun b _ hb => Finset.sum_eq_zero fun k _ => ?_) (by simp)]
    · simp only [place_apply]; rfl
    · have : (inc a * T * (inc v)ᴴ : Matrix (Σ v, m v) (Σ v, m v) ℂ) ⟨a, i⟩ ⟨b, k⟩ = 0 := by by_contra h1; exact hb (place_ne T h1).2
      rw [this, zero_mul]
  · refine Finset.sum_eq_zero fun z _ => ?_
    have : (inc u * T * (inc v)ᴴ : Matrix (Σ v, m v) (Σ v, m v) ℂ) ⟨a, i⟩ z = 0 := by by_contra h1; exact h (place_ne T h1).1
    rw [this, zero_mul]

omit [Fintype ι] [DecidableEq ι] in
/-- A word of the graph is bounded by the same word of the scalar model. -/
theorem word_le (T : ι × Bool → Matrix (Σ v, m v) (Σ v, m v) ℂ) (τ : ι × Bool → Matrix I I ℂ)
    (h : ∀ (l : ι × Bool) (P : Matrix (Σ v, m v) (Σ v, m v) ℂ) (v : I) (y : Σ v, m v),
      ‖WithLp.toLp 2 fun i => (T l * P) ⟨v, i⟩ y‖ ≤ if v = start s t l then ‖τ l v (start s t (bar l))‖ * ‖WithLp.toLp 2 fun i => P ⟨start s t (bar l), i⟩ y‖ else 0)
    (hτ : ∀ l u v, τ l u v ≠ 0 → u = start s t l ∧ v = start s t (bar l)) :
    ∀ (w : List (ι × Bool)) (v : I) (y : Σ v, m v), ‖WithLp.toLp 2 fun i => (w.map T).prod ⟨v, i⟩ y‖ ≤ ‖(w.map τ).prod v y.1‖
  | [], v, y => by
    obtain ⟨u, j⟩ := y
    simp only [List.map_nil, List.prod_nil]
    by_cases hv : v = u
    · subst hv
      have e : (fun i => (1 : Matrix (Σ v, m v) (Σ v, m v) ℂ) ⟨v, i⟩ ⟨v, j⟩) = Pi.single j 1 := by
        funext i; by_cases hi : i = j
        · subst hi; simp
        · simp [hi]
      rw [e, Matrix.one_apply_eq, norm_one]
      exact le_of_eq (by simp)
    · have e : (fun i => (1 : Matrix (Σ v, m v) (Σ v, m v) ℂ) ⟨v, i⟩ ⟨u, j⟩) = 0 := by
        funext i; exact Matrix.one_apply_ne fun h => hv (congrArg Sigma.fst h)
      rw [e]; simp
  | l :: w, v, y => by
    rw [List.map_cons, List.prod_cons, List.map_cons, List.prod_cons]
    refine (h l _ v y).trans ?_
    split_ifs with hv
    · rw [Matrix.mul_apply, Finset.sum_eq_single (start s t (bar l)) (fun u _ hu => ?_) (by simp), norm_mul]
      · exact mul_le_mul_of_nonneg_left (word_le T τ h hτ w _ y) (norm_nonneg _)
      · have : τ l v u = 0 := by by_contra h1; exact hu (hτ l v u h1).2
        rw [this, zero_mul]
    · exact norm_nonneg _

omit [Fintype I] [DecidableEq I] in
/-- One step against the scalar model. -/
theorem step_le {u v : I} {X : Matrix (m u) (m u) ℂ} {A : Matrix (m u) (m v) ℂ} {c a : ℝ} (hX : X.PosDef) (hc : 0 < c) (h : (c : ℂ) • 1 ≤ X) (hA : ‖A‖ ≤ a) (z : m v → ℂ) :
    ‖WithLp.toLp 2 ((-(X⁻¹ * A)) *ᵥ z)‖ ≤ a / c * ‖WithLp.toLp 2 z‖ := by
  rw [neg_mulVec, WithLp.toLp_neg, norm_neg, ← mulVec_mulVec]
  refine (inv_mulVec_le hX hc (le_iff.1 h) _).trans ?_
  rw [div_mul_eq_mul_div]
  exact div_le_div_of_nonneg_right ((l2_opNorm_mulVec _ _).trans (mul_le_mul_of_nonneg_right hA (norm_nonneg _))) hc.le

/-- **Small couplings suffice for everything.** If the scalar model dominates, the messages that start at zero converge to a fixed point with positive beliefs, and its sum over words converges
absolutely. -/
theorem small_couplings (h : Dominant s t σ r x) (hS : ∀ v, ((σ v : ℂ) • 1 : Matrix (m v) (m v) ℂ) ≤ S v) (hR : ∀ i, ‖R i‖ ≤ r i) :
    ∃ z : Messages m s t, Tendsto (fun k => (next S R)^[k] 0) atTop (𝓝 z) ∧ GraphFixed S s t R (atEnd S z) (atStart S z) (S - load z) ∧
      Summing (steps s t R (atEnd S z) (atStart S z) (S - load z)) := by
  obtain ⟨w, hw⟩ := exists_cavity h
  have hw0 := hw.pos h
  have hU := upper_scalar h hw hS hR
  obtain ⟨z, h1, h2, h3, h4, h5⟩ := messages_converge hU
  have hf := fixed_of_messages h2 h3 h4
  have hz := h5 _ hU
  refine ⟨z, h1, hf, fun a b => ?_⟩
  refine Summable.of_nonneg_of_le (fun _ => norm_nonneg _) (fun W => ?_) ((contracting_scalar h hw).summing a.1 b.1)
  by_cases hr : FreeGroup.IsReduced W
  swap
  · rw [along, ite_eq_right hr, Matrix.zero_apply, norm_zero]; exact norm_nonneg _
  rw [along, along, ite_eq_left hr, ite_eq_left hr]
  have hτ : ∀ l, ‖scalarStep s t r w l (start s t l) (start s t (bar l))‖ = r l.1 / w l := fun l => by
    have e : scalarStep s t r w l (start s t l) (start s t (bar l)) = ((r l.1 / w l : ℝ) : ℂ) := ite_eq_left ⟨rfl, rfl⟩
    rw [e, Complex.norm_real, Real.norm_of_nonneg (div_nonneg (h.size _) (hw0 l).le)]
  have key := word_le (s := s) (t := t) (steps s t R (atEnd S z) (atStart S z) (S - load z)) (scalarStep s t r w) (fun l P v y => ?_)
    (fun l u v h0 => by by_contra h6; exact h0 (ite_eq_right h6)) W a.1 b
  · refine le_trans ?_ key
    exact PiLp.norm_apply_le (WithLp.toLp 2 fun i => (W.map (steps s t R (atEnd S z) (atStart S z) (S - load z))).prod ⟨a.1, i⟩ b) a.2
  · split_ifs with hv
    · subst hv
      rw [hτ]
      obtain ⟨i, c⟩ := l
      cases c
      · rw [step_against hf.pos hf.posV]
        have e : (fun j => ((inc (t i) * (-((atEnd S z i)⁻¹ * (R i)ᴴ)) * (inc (s i))ᴴ : Matrix (Σ v, m v) (Σ v, m v) ℂ) * P) ⟨t i, j⟩ y) = (-((atEnd S z i)⁻¹ * (R i)ᴴ)) *ᵥ fun k => P ⟨s i, k⟩ y := by
          funext j; rw [place_mul, dite_eq_left rfl]
        refine le_trans (le_of_eq (congrArg (fun f => ‖WithLp.toLp 2 f‖) e)) ?_
        exact step_le (hf.posV i) (hw0 (i, false)) ((scalar_le hw hS i).2.trans (cavity_anti hz i).2) (by rw [l2_opNorm_conjTranspose]; exact hR i) _
      · rw [step_along hf.pos hf.posV']
        have e : (fun j => ((inc (s i) * (-((atStart S z i)⁻¹ * R i)) * (inc (t i))ᴴ : Matrix (Σ v, m v) (Σ v, m v) ℂ) * P) ⟨s i, j⟩ y) = (-((atStart S z i)⁻¹ * R i)) *ᵥ fun k => P ⟨t i, k⟩ y := by
          funext j; rw [place_mul, dite_eq_left rfl]
        refine le_trans (le_of_eq (congrArg (fun f => ‖WithLp.toLp 2 f‖) e)) ?_
        exact step_le (hf.posV' i) (hw0 (i, true)) ((scalar_le hw hS i).1.trans (cavity_anti hz i).1) (hR i) _
    · have e : (fun j => (steps s t R (atEnd S z) (atStart S z) (S - load z) l * P) ⟨v, j⟩ y) = 0 := by
        funext j
        rw [Matrix.mul_apply]
        refine Finset.sum_eq_zero fun k _ => ?_
        have : steps s t R (atEnd S z) (atStart S z) (S - load z) l ⟨v, j⟩ k = 0 := by by_contra h6; exact hv (step_ne hf.pos hf.posV hf.posV' h6).1
        rw [this, zero_mul]
      rw [e]; simp

end Compare

/-! ### Consequences -/

open GraphExistence

open scoped MatrixOrder in
/-- **For small couplings belief propagation converges, and its covariances are the limit of the exact ones on finite covers.** No fixed point and no convergence is assumed. -/
theorem small_covers (ι : Type u) [Fintype ι] [DecidableEq ι] : ∃ (p : ℕ → Type u) (_ : ∀ N, Fintype (p N)) (_ : ∀ N, DecidableEq (p N)) (π : ∀ N, ι → Equiv.Perm (p N)),
    ∀ (I : Type) [Fintype I] [DecidableEq I] (m : I → Type) [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] (s t : ι → I) (S : ∀ v, Matrix (m v) (m v) ℂ) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ)
      (σ : I → ℝ) (r : ι → ℝ) (x : I → ℝ), Dominant s t σ r x → (∀ v, ((σ v : ℂ) • 1 : Matrix (m v) (m v) ℂ) ≤ S v) → (∀ i, (open scoped Matrix.Norms.L2Operator in ‖R i‖) ≤ r i) →
      ∃ z : Messages m s t, Tendsto (fun k => (next S R)^[k] 0) atTop (𝓝 z) ∧ ∀ v i j,
        Tendsto (fun N => average (joint S s t R fun i => (π N i).permMatrix ℂ)⁻¹ ⟨v, i⟩ ⟨v, j⟩) atTop (𝓝 ((S v - load z v)⁻¹ i j)) := by
  obtain ⟨p, h1, h2, π, h⟩ := graph_covers ι
  refine ⟨p, h1, h2, π, fun I _ _ m _ _ s t S R σ r x hD hS hR => ?_⟩
  obtain ⟨z, h3, h4, h5⟩ := small_couplings hD hS hR
  exact ⟨z, h3, fun v i j => h I m s t S R _ _ _ h4 h5 v i j⟩

/-- **The beliefs are unique** among the fixed points whose sum over words converges absolutely. -/
theorem beliefs_unique {ι : Type u} [Fintype ι] [DecidableEq ι] {I : Type} [Fintype I] [DecidableEq I] {m : I → Type} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {s t : ι → I}
    {S : ∀ v, Matrix (m v) (m v) ℂ} {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {V W : ∀ i, Matrix (m (t i)) (m (t i)) ℂ} {V' W' : ∀ i, Matrix (m (s i)) (m (s i)) ℂ} {B C : ∀ v, Matrix (m v) (m v) ℂ}
    (hB : GraphFixed S s t R V V' B) (hB' : Summing (steps s t R V V' B)) (hC : GraphFixed S s t R W W' C) (hC' : Summing (steps s t R W W' C)) : B = C := by
  obtain ⟨p, h1, h2, π, h⟩ := graph_covers ι
  funext v
  have e : (B v)⁻¹ = (C v)⁻¹ := by ext i j; exact tendsto_nhds_unique (h I m s t S R V V' B hB hB' v i j) (h I m s t S R W W' C hC hC' v i j)
  rw [← nonsing_inv_nonsing_inv (B v) (VectorLoop.det_unit (hB.pos v)), e, nonsing_inv_nonsing_inv (C v) (VectorLoop.det_unit (hC.pos v))]

/-- An example: on the complete graph with four variables and `1` on the diagonal, couplings below `1/3` are small. -/
theorem complete_dominant {c : ℝ} (h0 : 0 ≤ c) (h1 : c < 1 / 3) : Dominant fromV toV (fun _ => 1) (fun _ => c) fun _ => 1 := by
  refine ⟨fun _ => one_pos, fun _ => h0, fun v => ?_⟩
  have e : ∑ l : Fin 6 × Bool, (if start fromV toV l = v then c * 1 else 0) = 3 * c := by
    have h2 : (Finset.univ.filter fun l : Fin 6 × Bool => start fromV toV l = v).card = 3 := by revert v; decide
    rw [← Finset.sum_filter, Finset.sum_const, h2, nsmul_eq_mul, mul_one]; norm_num
  rw [e]; linarith

end Lenticulum.SmallCouplings
