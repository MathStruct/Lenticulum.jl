import Mathlib.Analysis.Complex.Polynomial.Basic
import Mathlib.LinearAlgebra.Matrix.Charpoly.Basic
import Mathlib.Tactic

/-!
# Modifiers of a fixed-point map

`vault/Gaussian Graphs/Composing Optimisers.md`, §2–§4: what relaxation, heavy ball and alternation keep of a map `T`, and when they converge.

* `relax_fixed_iff`, `heavyBall_fixed_iff`, `stack_fixed_iff`, `alternate_fixed_iff`: fixed points compose.
* `dist_comp_le`, `nilpotent_diverge`: convergence composes for contractions in one metric, and in general it does not.
* `heavyBall_stable_iff`: heavy ball is stable at the eigenvalue `λ` exactly if `λ` lies in the open ellipse with the centre `-β` and the half axes `1 + β`
  (real) and `1 - β` (imaginary). `heavyBall_stable_real`, `heavyBall_unstable`: the interval for real `λ`, and the momenta that no `λ` off the axis survives.
* `relax_stable_iff`: relaxation is stable at `λ` exactly if `α |λ - 1|² < 2 (1 - Re λ)`.
* `eigen_through`, `card_nonzero_eigenvalues`: a sweep that factors through `r` numbers has at most `r` nonzero eigenvalues.
-/

open Function
open scoped ComplexConjugate

namespace Lenticulum.Modifiers

/-! ### Fixed points -/

section Fixed

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- Relaxation, or damping. -/
def relax (α : ℝ) (T : E → E) (x : E) : E := x + α • (T x - x)

/-- Heavy ball, on the state `(x, v)`. -/
def heavyBall (α β : ℝ) (T : E → E) (p : E × E) : E × E := (p.1 + (β • p.2 + α • (T p.1 - p.1)), β • p.2 + α • (T p.1 - p.1))

theorem relax_fixed_iff {α : ℝ} (hα : α ≠ 0) (T : E → E) (x : E) : IsFixedPt (relax α T) x ↔ IsFixedPt T x := by
  rw [IsFixedPt, IsFixedPt, relax, add_eq_left, smul_eq_zero, sub_eq_zero]
  exact or_iff_right hα

/-- For every momentum `β`, also for one that makes the iteration diverge. -/
theorem heavyBall_fixed_iff {α : ℝ} (hα : α ≠ 0) (β : ℝ) (T : E → E) (p : E × E) : IsFixedPt (heavyBall α β T) p ↔ IsFixedPt T p.1 ∧ p.2 = 0 := by
  rw [IsFixedPt, heavyBall, Prod.ext_iff]
  constructor
  · rintro ⟨h1, h2⟩
    have h3 : p.2 = 0 := by
      rw [← h2]; exact add_eq_left.1 h1
    refine ⟨?_, h3⟩
    have h4 : α • (T p.1 - p.1) = 0 := by simpa [h3] using h2
    exact sub_eq_zero.1 ((smul_eq_zero.1 h4).resolve_left hα)
  · rintro ⟨h1, h2⟩
    have h1' : T p.1 = p.1 := h1
    simp [h1', h2]

end Fixed

/-- **A stack of modifiers** that keep the fixed points of every map keeps them, in every order. -/
theorem stack_fixed_iff {X : Type*} (Ms : List ((X → X) → X → X)) (h : ∀ M ∈ Ms, ∀ T x, IsFixedPt (M T) x ↔ IsFixedPt T x) (T : X → X) (x : X) :
    IsFixedPt (Ms.foldr (fun M T => M T) T) x ↔ IsFixedPt T x := by
  induction Ms with
  | nil => rfl
  | cons M Ms ih => exact (h M (by simp) _ x).trans (ih fun N hN => h N (by simp [hN]))

/-- **Alternation on two blocks** rests exactly at the joint fixed points. -/
theorem alternate_fixed_iff {B Θ : Type*} (S : B → Θ → B) (R : B → Θ → Θ) (b : B) (θ : Θ) :
    IsFixedPt (fun p : B × Θ => (S p.1 p.2, R (S p.1 p.2) p.2)) (b, θ) ↔ S b θ = b ∧ R b θ = θ := by
  simp only [IsFixedPt, Prod.mk.injEq]
  constructor
  · rintro ⟨h1, h2⟩; exact ⟨h1, by rwa [h1] at h2⟩
  · rintro ⟨h1, h2⟩; exact ⟨h1, by rwa [h1]⟩

/-! ### Convergence -/

/-- Contractions in the same metric with a common fixed point compose. -/
theorem dist_comp_le {X : Type*} [PseudoMetricSpace X] {T₁ T₂ : X → X} {c₁ c₂ : NNReal} (h₁ : LipschitzWith c₁ T₁) (h₂ : LipschitzWith c₂ T₂) {p : X}
    (hp₁ : T₁ p = p) (hp₂ : T₂ p = p) (n : ℕ) (x : X) : dist ((T₂ ∘ T₁)^[n] x) p ≤ (c₂ * c₁ : ℝ) ^ n * dist x p := by
  have h := ((h₂.comp h₁).iterate n).dist_le_mul x p
  have hp : (T₂ ∘ T₁)^[n] p = p := iterate_fixed (by simp [hp₁, hp₂]) n
  rw [hp] at h
  exact_mod_cast h

/-- **Two maps that reach their fixed point in two steps, and whose alternation diverges.** -/
theorem nilpotent_diverge (n : ℕ) : (!![0, 2; 0, 0] : Matrix (Fin 2) (Fin 2) ℝ) ^ 2 = 0 ∧ (!![0, 0; 2, 0] : Matrix (Fin 2) (Fin 2) ℝ) ^ 2 = 0 ∧
    ((!![0, 0; 2, 0] * !![0, 2; 0, 0] : Matrix (Fin 2) (Fin 2) ℝ) ^ n).mulVec ![0, 1] = ![0, 4 ^ n] := by
  refine ⟨by ext i j; fin_cases i <;> fin_cases j <;> simp [sq], by ext i j; fin_cases i <;> fin_cases j <;> simp [sq], ?_⟩
  induction n with
  | zero => simp
  | succ n ih =>
    rw [pow_succ', ← Matrix.mulVec_mulVec, ih]
    ext i; fin_cases i
    · simp [Matrix.mulVec, dotProduct]
    · simp [Matrix.mulVec, dotProduct, pow_succ']; ring

/-! ### The spectrum of heavy ball -/

/-- An identity of Schur and Cohn for two roots. -/
theorem schur_cohn_identity (a b : ℂ) : (1 - ‖a * b‖ ^ 2) ^ 2 - ‖a + b - a * b * conj (a + b)‖ ^ 2 = (1 - ‖a‖ ^ 2) * (1 - ‖b‖ ^ 2) * ‖1 - a * conj b‖ ^ 2 := by
  simp only [← Complex.normSq_eq_norm_sq, Complex.normSq_apply, Complex.add_re, Complex.add_im, Complex.sub_re, Complex.sub_im, Complex.mul_re, Complex.mul_im,
    Complex.conj_re, Complex.conj_im, Complex.one_re, Complex.one_im]
  ring

/-- **Both roots lie in the open unit disc** exactly if this holds for their sum and product. -/
theorem schur_cohn (a b : ℂ) (hab : ‖a * b‖ < 1) : (‖a‖ < 1 ∧ ‖b‖ < 1) ↔ ‖a + b - a * b * conj (a + b)‖ ^ 2 < (1 - ‖a * b‖ ^ 2) ^ 2 := by
  have hid := schur_cohn_identity a b
  have ha := norm_nonneg a
  have hb := norm_nonneg b
  constructor
  · rintro ⟨h1, h2⟩
    have h3 : 0 < ‖1 - a * conj b‖ := by
      rw [norm_pos_iff, sub_ne_zero]
      intro h
      have h4 : ‖a‖ * ‖b‖ = 1 := by simpa using (congrArg norm h).symm
      nlinarith
    have h5 : 0 < (1 - ‖a‖ ^ 2) * (1 - ‖b‖ ^ 2) * ‖1 - a * conj b‖ ^ 2 := mul_pos (mul_pos (by nlinarith) (by nlinarith)) (pow_pos h3 2)
    linarith
  · intro h
    have h5 : 0 < (1 - ‖a‖ ^ 2) * (1 - ‖b‖ ^ 2) := pos_of_mul_pos_left (by linarith : 0 < (1 - ‖a‖ ^ 2) * (1 - ‖b‖ ^ 2) * ‖1 - a * conj b‖ ^ 2) (sq_nonneg _)
    rw [norm_mul] at hab
    rcases pos_and_pos_or_neg_and_neg_of_mul_pos h5 with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · exact ⟨by nlinarith, by nlinarith⟩
    · have h3 : 1 < ‖a‖ := by nlinarith
      have h4 : 1 < ‖b‖ := by nlinarith
      nlinarith

/-- `μ` is an eigenvalue of heavy ball (`α = 1`, momentum `β`) at the eigenvalue `l` of the map. -/
def IsRoot (β : ℝ) (l μ : ℂ) : Prop := μ ^ 2 - (l + β) * μ + β = 0

/-- What the roots mean: along an eigenvector `e` of a linear map `J` the iteration `x (k+1) = J (x k) + β (x k - x (k-1))` has the solution `μ ^ k e`. -/
theorem heavyBall_mode {E : Type*} [AddCommGroup E] [Module ℂ E] {J : E →ₗ[ℂ] E} {β : ℝ} {l μ : ℂ} (h : IsRoot β l μ) {e : E} (he : J e = l • e) (k : ℕ) :
    μ ^ (k + 2) • e = J (μ ^ (k + 1) • e) + (β : ℂ) • (μ ^ (k + 1) • e - μ ^ k • e) := by
  rw [map_smul, he, smul_smul, ← sub_smul, smul_smul, ← add_smul]
  congr 1
  rw [IsRoot] at h
  linear_combination μ ^ k * h

/-- **The region of stability of heavy ball is an ellipse.** -/
theorem heavyBall_stable_iff {β : ℝ} (h0 : -1 < β) (h1 : β < 1) (l : ℂ) :
    (∀ μ, IsRoot β l μ → ‖μ‖ < 1) ↔ ((l.re + β) / (1 + β)) ^ 2 + (l.im / (1 - β)) ^ 2 < 1 := by
  obtain ⟨a, ha⟩ : ∃ a, IsRoot β l a := by
    obtain ⟨d, hd⟩ := IsAlgClosed.exists_pow_nat_eq ((l + β) ^ 2 - 4 * β) (n := 2) two_pos
    exact ⟨(l + β + d) / 2, by rw [IsRoot]; linear_combination hd / 4⟩
  set b : ℂ := l + β - a with hb
  have hs : a + b = l + β := by rw [hb]; ring
  have hp : a * b = β := by rw [IsRoot] at ha; rw [hb]; linear_combination -ha
  have hroots : (∀ μ, IsRoot β l μ → ‖μ‖ < 1) ↔ ‖a‖ < 1 ∧ ‖b‖ < 1 := by
    constructor
    · intro h
      refine ⟨h a ha, h b ?_⟩
      rw [IsRoot, ← hs, ← hp]; ring
    · rintro ⟨h2, h3⟩ μ hμ
      have h4 : (μ - a) * (μ - b) = 0 := by rw [IsRoot, ← hs, ← hp] at hμ; linear_combination hμ
      rcases mul_eq_zero.1 h4 with h | h
      · rwa [sub_eq_zero.1 h]
      · rwa [sub_eq_zero.1 h]
  have hn : ‖a * b‖ = |β| := by rw [hp, Complex.norm_real, Real.norm_eq_abs]
  rw [hroots, schur_cohn a b (by rw [hn]; exact abs_lt.2 ⟨h0, h1⟩), hn, sq_abs, hs, hp, ← Complex.normSq_eq_norm_sq, Complex.normSq_apply]
  have e1 : (l + β - β * conj (l + β)).re = (1 - β) * (l.re + β) := by simp; ring
  have e2 : (l + β - β * conj (l + β)).im = (1 + β) * l.im := by simp; ring
  have p1 : 0 < 1 + β := by linarith
  have p2 : 0 < 1 - β := by linarith
  rw [e1, e2, div_pow, div_pow, div_add_div _ _ (pow_pos p1 2).ne' (pow_pos p2 2).ne', div_lt_one (by positivity)]
  constructor <;> intro h <;> nlinarith

/-- **Real eigenvalues**: the interval of the note. So a momentum `0 ≤ β < 1` never destabilises a convergent real spectrum. -/
theorem heavyBall_stable_real {β : ℝ} (h0 : -1 < β) (h1 : β < 1) (l : ℝ) : (∀ μ, IsRoot β l μ → ‖μ‖ < 1) ↔ -1 - 2 * β < l ∧ l < 1 := by
  have p1 : 0 < 1 + β := by linarith
  rw [heavyBall_stable_iff h0 h1, Complex.ofReal_re, Complex.ofReal_im, zero_div, zero_pow two_ne_zero, add_zero, sq_lt_one_iff_abs_lt_one, abs_lt, lt_div_iff₀ p1,
    div_lt_one p1]
  constructor <;> rintro ⟨h2, h3⟩ <;> constructor <;> linarith

/-- **Complex eigenvalues**: a momentum of at least `1 - |Im l|` destabilises, however small `|l|` is. -/
theorem heavyBall_unstable {β : ℝ} (h0 : -1 < β) (h1 : β < 1) {l : ℂ} (h : 1 - |l.im| ≤ β) : ∃ μ, IsRoot β l μ ∧ 1 ≤ ‖μ‖ := by
  by_contra hc
  push Not at hc
  have h2 := (heavyBall_stable_iff h0 h1 l).1 hc
  have p2 : 0 < 1 - β := by linarith
  have h3 : 1 ≤ (l.im / (1 - β)) ^ 2 := by
    rw [one_le_sq_iff_one_le_abs, abs_div, abs_of_pos p2, one_le_div p2]; linarith
  linarith [sq_nonneg ((l.re + β) / (1 + β))]

/-- On the imaginary axis, where the slowest sweep of a ring has eigenvalues: a momentum of at least `1 - |l|` destabilises. -/
theorem heavyBall_unstable_imaginary {β ρ : ℝ} (h0 : -1 < β) (h1 : β < 1) (h : 1 - |ρ| ≤ β) : ∃ μ, IsRoot β (ρ * Complex.I) μ ∧ 1 ≤ ‖μ‖ :=
  heavyBall_unstable h0 h1 (by simpa using h)

/-- **Relaxation**: it can cure every eigenvalue with a real part below `1`, whatever its modulus, and no other. -/
theorem relax_stable_iff {α : ℝ} (hα : 0 < α) (l : ℂ) : ‖1 - α + α * l‖ < 1 ↔ α * ‖l - 1‖ ^ 2 < 2 * (1 - l.re) := by
  have h : ‖1 - α + α * l‖ ^ 2 = 1 + α * (α * ‖l - 1‖ ^ 2 - 2 * (1 - l.re)) := by
    simp only [← Complex.normSq_eq_norm_sq, Complex.normSq_apply]
    simp
    ring
  rw [← sq_lt_one_iff₀ (norm_nonneg _), h]
  constructor
  · intro h1
    by_contra h2
    nlinarith [mul_nonneg hα.le (sub_nonneg.2 (not_lt.1 h2))]
  · intro h1
    nlinarith [mul_pos hα (sub_pos.2 h1)]

/-! ### A sweep that factors through few messages -/

section Rank

variable {m r : Type*} [Fintype m] [Fintype r] {K : Type*} [Field K]

/-- **Every nonzero eigenvalue of `T O` is one of the small matrix `O T`**, with the eigenvector `O v`. -/
theorem eigen_through {T : Matrix m r K} {O : Matrix r m K} {v : m → K} {μ : K} (hμ : μ ≠ 0) (hv : v ≠ 0) (h : (T * O).mulVec v = μ • v) :
    O.mulVec v ≠ 0 ∧ (O * T).mulVec (O.mulVec v) = μ • O.mulVec v := by
  constructor
  · intro h0
    rw [← Matrix.mulVec_mulVec, h0, Matrix.mulVec_zero] at h
    exact (smul_ne_zero hμ hv) h.symm
  · rw [← Matrix.mulVec_mulVec, Matrix.mulVec_mulVec _ T O, h, Matrix.mulVec_smul]

open Polynomial in
/-- **At most `r` nonzero eigenvalues**, with their multiplicities. -/
theorem card_nonzero_eigenvalues [DecidableEq m] [DecidableEq r] [DecidableEq K] (T : Matrix m r K) (O : Matrix r m K) :
    ((T * O).charpoly.roots.filter (· ≠ 0)).card ≤ Fintype.card r := by
  have h := congrArg (fun p => p.roots.filter (· ≠ 0)) (Matrix.charpoly_mul_comm' T O)
  have h1 : ∀ (k : ℕ) (p : K[X]), p.Monic → (X ^ k * p).roots.filter (· ≠ 0) = p.roots.filter (· ≠ 0) := fun k p hp => by
    rw [roots_mul (mul_ne_zero (pow_ne_zero _ X_ne_zero) hp.ne_zero), Multiset.filter_add, roots_X_pow, Multiset.filter_eq_nil.2, zero_add]
    intro a ha
    rw [Multiset.mem_nsmul] at ha
    simpa using Multiset.mem_singleton.1 ha.2
  simp only [h1 _ _ (Matrix.charpoly_monic _)] at h
  rw [h]
  exact (Multiset.card_le_card (Multiset.filter_le _ _)).trans ((card_roots' _).trans_eq (Matrix.charpoly_natDegree_eq_dim _))

end Rank

end Lenticulum.Modifiers
