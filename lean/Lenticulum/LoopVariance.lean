import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic

/-!
# The variances of Gaussian belief propagation on a single loop

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`. A loop of scalar variables is cut at one variable with the diagonal entry `d`. What is left is a
chain between two copies `x`, `z` of this variable: a list of pairs (edge entry, diagonal entry) and a last edge `a₀`.

* `ports`: the elimination of the inner variables. `energies_isLeast`: the least energy is `-p x² - q z² + 2 r x z`, so the exact precision of the cut variable is `d - p - q + 2 r`.
* `leftward_eq`, `rightward_eq`: the messages around the loop in the two directions, in terms of `p`, `q`, `r`.
* `precision_sq`: **the precision of belief propagation is the geometric mean** of the exact precision of the loop and of the one with the sign of one edge flipped.
  `exists_fixed`: such a fixed point exists whenever both are positive. `compare`: when it is exact, and on which side it errs.
-/

namespace Lenticulum.LoopVariance

/-- What the inner variables leave: `(p, q, r)`. -/
noncomputable def ports : List (ℝ × ℝ) → ℝ → ℝ × ℝ × ℝ
  | [], a₀ => (0, 0, a₀)
  | (a, d) :: L, a₀ => (a ^ 2 / (d - (ports L a₀).1), (ports L a₀).2.1 + (ports L a₀).2.2 ^ 2 / (d - (ports L a₀).1), -(a * (ports L a₀).2.2 / (d - (ports L a₀).1)))

/-- All pivots of the elimination are positive: the energy of the inner variables is convex. -/
def Good : List (ℝ × ℝ) → ℝ → Prop
  | [], _ => True
  | (_, d) :: L, a₀ => (ports L a₀).1 < d ∧ Good L a₀

/-- The values of twice the energy of the chain over the inner variables, for ends `x` and `z`. -/
def energies : List (ℝ × ℝ) → ℝ → ℝ → ℝ → Set ℝ
  | [], a₀, x, z => {2 * a₀ * x * z}
  | (a, d) :: L, a₀, x, z => {v | ∃ y, ∃ e ∈ energies L a₀ y z, v = 2 * a * x * y + d * y ^ 2 + e}

/-- **Elimination**: the least energy for given ends. -/
theorem energies_isLeast : ∀ {L : List (ℝ × ℝ)} {a₀ : ℝ}, Good L a₀ → ∀ x z : ℝ,
    IsLeast (energies L a₀ x z) (-(ports L a₀).1 * x ^ 2 - (ports L a₀).2.1 * z ^ 2 + 2 * (ports L a₀).2.2 * x * z)
  | [], a₀, _, x, z => by simp [energies, ports]
  | (a, d) :: L, a₀, h, x, z => by
    obtain ⟨hd, hL⟩ := h
    have ih := energies_isLeast hL
    simp only [ports, energies]
    generalize (ports L a₀).1 = p at *
    generalize (ports L a₀).2.1 = q at *
    generalize (ports L a₀).2.2 = r at *
    have he : 0 < d - p := sub_pos.2 hd
    constructor
    · refine ⟨-(a * x + r * z) / (d - p), _, (ih _ z).1, ?_⟩
      field_simp; ring
    · rintro _ ⟨y, e, hy, rfl⟩
      have h1 := (ih y z).2 hy
      have h2 : 2 * a * x * y + d * y ^ 2 + (-p * y ^ 2 - q * z ^ 2 + 2 * r * y * z) -
          (-(a ^ 2 / (d - p)) * x ^ 2 - (q + r ^ 2 / (d - p)) * z ^ 2 + 2 * -(a * r / (d - p)) * x * z) = (d - p) * (y + (a * x + r * z) / (d - p)) ^ 2 := by
        field_simp; ring
      have h3 := mul_nonneg he.le (sq_nonneg (y + (a * x + r * z) / (d - p)))
      linarith

/-- The exact precision of the cut variable, whose own diagonal entry is `d`. -/
noncomputable def exact (L : List (ℝ × ℝ)) (a₀ d : ℝ) : ℝ := d - (ports L a₀).1 - (ports L a₀).2.1 + 2 * (ports L a₀).2.2

/-- **It is the exact one**: the least energy of the closed loop with the value `x` at the cut variable is `exact * x²`. -/
theorem exact_isLeast {L : List (ℝ × ℝ)} {a₀ : ℝ} (h : Good L a₀) (d x : ℝ) : IsLeast ((fun e => d * x ^ 2 + e) '' energies L a₀ x x) (exact L a₀ d * x ^ 2) := by
  have h1 := energies_isLeast h x x
  have h2 : exact L a₀ d * x ^ 2 = d * x ^ 2 + (-(ports L a₀).1 * x ^ 2 - (ports L a₀).2.1 * x ^ 2 + 2 * (ports L a₀).2.2 * x * x) := by rw [exact]; ring
  rw [h2]
  exact ⟨⟨_, h1.1, rfl⟩, by rintro _ ⟨e, he, rfl⟩; exact add_le_add_right (h1.2 he) _⟩

/-- Flipping the sign of the last edge changes the sign of `r` and nothing else. -/
theorem ports_neg : ∀ (L : List (ℝ × ℝ)) (a₀ : ℝ), ports L (-a₀) = ((ports L a₀).1, (ports L a₀).2.1, -(ports L a₀).2.2)
  | [], a₀ => by simp [ports]
  | (a, d) :: L, a₀ => by simp only [ports, ports_neg L a₀]; congr 2 <;> ring

theorem good_neg : ∀ {L : List (ℝ × ℝ)} {a₀ : ℝ}, Good L a₀ → Good L (-a₀)
  | [], _, _ => trivial
  | (_, _) :: L, a₀, h => ⟨by rw [ports_neg]; exact h.1, good_neg h.2⟩

/-! ### Messages -/

/-- The message that arrives at `x` after it went through the chain, if it left `z` with the cavity precision `X`. Each step is `a² / (cavity precision)`. -/
noncomputable def leftward : List (ℝ × ℝ) → ℝ → ℝ → ℝ
  | [], a₀, X => a₀ ^ 2 / X
  | (a, d) :: L, a₀, X => a ^ 2 / (d - leftward L a₀ X)

/-- The message that arrives at `z`, if it left `x` with the cavity precision `X`. -/
noncomputable def rightward : List (ℝ × ℝ) → ℝ → ℝ → ℝ
  | [], a₀, X => a₀ ^ 2 / X
  | (a, d) :: L, a₀, X => rightward L a₀ (d - a ^ 2 / X)

theorem ports_nonneg : ∀ {L : List (ℝ × ℝ)} {a₀ : ℝ}, Good L a₀ → 0 ≤ (ports L a₀).1 ∧ 0 ≤ (ports L a₀).2.1
  | [], _, _ => ⟨le_rfl, le_rfl⟩
  | (_, _) :: _, _, h => ⟨div_nonneg (sq_nonneg _) (sub_pos.2 h.1).le, add_nonneg (ports_nonneg h.2).2 (div_nonneg (sq_nonneg _) (sub_pos.2 h.1).le)⟩

theorem leftward_eq : ∀ {L : List (ℝ × ℝ)} {a₀ X : ℝ}, Good L a₀ → (ports L a₀).2.1 < X → leftward L a₀ X = (ports L a₀).1 + (ports L a₀).2.2 ^ 2 / (X - (ports L a₀).2.1)
  | [], a₀, X, _, _ => by simp [leftward, ports]
  | (a, d) :: L, a₀, X, h, hX => by
    obtain ⟨hd, hL⟩ := h
    have he : 0 < d - (ports L a₀).1 := sub_pos.2 hd
    simp only [ports] at hX ⊢
    have hX' : (ports L a₀).2.1 < X := by have := div_nonneg (sq_nonneg (ports L a₀).2.2) he.le; linarith
    rw [leftward, leftward_eq hL hX']
    generalize (ports L a₀).1 = p at *
    generalize (ports L a₀).2.1 = q at *
    generalize (ports L a₀).2.2 = r at *
    have h1 : 0 < X - q := sub_pos.2 hX'
    have h2 : r ^ 2 / (d - p) < X - q := by linarith
    have h3 : 0 < (d - p) * (X - q) - r ^ 2 := by rw [div_lt_iff₀ he] at h2; linarith
    have e1 : d - (p + r ^ 2 / (X - q)) = ((d - p) * (X - q) - r ^ 2) / (X - q) := by field_simp; ring
    have e2 : X - (q + r ^ 2 / (d - p)) = ((d - p) * (X - q) - r ^ 2) / (d - p) := by field_simp; ring
    rw [e1, e2]
    field_simp; ring

theorem rightward_eq : ∀ {L : List (ℝ × ℝ)} {a₀ X : ℝ}, Good L a₀ → (ports L a₀).1 < X → rightward L a₀ X = (ports L a₀).2.1 + (ports L a₀).2.2 ^ 2 / (X - (ports L a₀).1)
  | [], a₀, X, _, _ => by simp [rightward, ports]
  | (a, d) :: L, a₀, X, h, hX => by
    obtain ⟨hd, hL⟩ := h
    have he : 0 < d - (ports L a₀).1 := sub_pos.2 hd
    simp only [ports] at hX ⊢
    have h0 : 0 < X := (div_nonneg (sq_nonneg a) he.le).trans_lt hX
    have h3 : 0 < (d - (ports L a₀).1) * X - a ^ 2 := by rw [div_lt_iff₀ he] at hX; linarith
    have e1 : d - a ^ 2 / X - (ports L a₀).1 = ((d - (ports L a₀).1) * X - a ^ 2) / X := by field_simp; ring
    have hX' : (ports L a₀).1 < d - a ^ 2 / X := by rw [← sub_pos, e1]; positivity
    rw [rightward, rightward_eq hL hX', e1]
    generalize (ports L a₀).1 = p at *
    generalize (ports L a₀).2.1 = q at *
    generalize (ports L a₀).2.2 = r at *
    have e2 : X - a ^ 2 / (d - p) = ((d - p) * X - a ^ 2) / (d - p) := by field_simp
    rw [e2]
    field_simp; ring

/-! ### The fixed points -/

/-- A fixed point of the messages around the loop, with an own diagonal entry `d` at the cut variable: `m` and `m'` arrive in the two directions, and each continues with the cavity
precision without the other side. -/
structure Fixed (L : List (ℝ × ℝ)) (a₀ d m m' : ℝ) : Prop where
  left : leftward L a₀ (d - m) = m
  right : rightward L a₀ (d - m') = m'
  cavity : (ports L a₀).2.1 < d - m
  cavity' : (ports L a₀).1 < d - m'

/-- **The precision of belief propagation is a geometric mean**: of the exact precisions with the given signs and with the sign of one edge flipped. -/
theorem precision_sq {L : List (ℝ × ℝ)} {a₀ d m m' : ℝ} (h : Good L a₀) (hf : Fixed L a₀ d m m') (hb : 0 < d - m - m') :
    (d - m - m') ^ 2 = exact L a₀ d * exact L (-a₀) d := by
  have h1 := hf.left
  have h2 := hf.right
  rw [leftward_eq h hf.cavity] at h1
  rw [rightward_eq h hf.cavity'] at h2
  have c1 := hf.cavity
  have c2 := hf.cavity'
  simp only [exact, ports_neg]
  generalize (ports L a₀).1 = p at *
  generalize (ports L a₀).2.1 = q at *
  generalize (ports L a₀).2.2 = r at *
  have h3 : r ^ 2 = (m - p) * (d - m - q) := by rw [← div_eq_iff (by linarith : d - m - q ≠ 0)]; linarith
  have h4 : r ^ 2 = (m' - q) * (d - m' - p) := by rw [← div_eq_iff (by linarith : d - m' - p ≠ 0)]; linarith
  have h5 : (m - p - (m' - q)) * (d - m - m') = 0 := by linarith
  have h6 : m - p = m' - q := by linarith [(mul_eq_zero.1 h5).resolve_right hb.ne']
  have h7 : m' = m - p + q := by linarith
  subst h7
  linear_combination 4 * h3

/-- **Such a fixed point exists** whenever the loop is proper for both signs. -/
theorem exists_fixed {L : List (ℝ × ℝ)} {a₀ d : ℝ} (h : Good L a₀) (h1 : 0 < exact L a₀ d) (h2 : 0 < exact L (-a₀) d) :
    ∃ m m', Fixed L a₀ d m m' ∧ 0 < d - m - m' := by
  have l := @leftward_eq L a₀
  have r' := @rightward_eq L a₀
  simp only [exact, ports_neg] at h1 h2
  set p := (ports L a₀).1
  set q := (ports L a₀).2.1
  set r := (ports L a₀).2.2
  set D := d - p - q with hD
  have hp : 0 < D ^ 2 - 4 * r ^ 2 := by nlinarith [mul_pos h1 h2]
  have hD0 : 0 < D := by linarith
  set w := Real.sqrt (D ^ 2 - 4 * r ^ 2) with hw
  have hw0 : 0 < w := Real.sqrt_pos.2 hp
  have hw2 : w ^ 2 = D ^ 2 - 4 * r ^ 2 := Real.sq_sqrt hp.le
  have hu : r ^ 2 / ((D + w) / 2) = (D - w) / 2 := by rw [div_eq_iff (by positivity)]; linear_combination (1 / 4) * hw2
  have e1 : d - (p + (D - w) / 2) = q + (D + w) / 2 := by rw [hD]; ring
  have e2 : d - (q + (D - w) / 2) = p + (D + w) / 2 := by rw [hD]; ring
  refine ⟨p + (D - w) / 2, q + (D - w) / 2, ⟨?_, ?_, ?_, ?_⟩, ?_⟩
  · rw [l h (by rw [e1]; linarith), e1, add_sub_cancel_left, hu]
  · rw [r' h (by rw [e2]; linarith), e2, add_sub_cancel_left, hu]
  · rw [e1]; linarith
  · rw [e2]; linarith
  · have : d - (p + (D - w) / 2) - (q + (D - w) / 2) = w := by rw [hD]; ring
    rw [this]; exact hw0

/-- The product of all edges, each with the sign that makes an attractive coupling positive. -/
def holonomy (L : List (ℝ × ℝ)) (a₀ : ℝ) : ℝ := (L.map fun e => -e.1).prod * -a₀

/-- **The sign of `r` is that of the edges around the loop.** -/
theorem cross_sign : ∀ {L : List (ℝ × ℝ)} {a₀ : ℝ}, Good L a₀ → ∃ c > 0, (ports L a₀).2.2 = -(c * holonomy L a₀)
  | [], a₀, _ => ⟨1, one_pos, by simp [ports, holonomy]⟩
  | (a, d) :: L, a₀, h => by
    obtain ⟨c, hc, e⟩ := cross_sign h.2
    refine ⟨c / (d - (ports L a₀).1), div_pos hc (sub_pos.2 h.1), ?_⟩
    simp only [ports, e, holonomy, List.map_cons, List.prod_cons]; ring

/-- **Which way it errs**: with a positive holonomy, as for attractive couplings, belief propagation is too certain. With a negative one, a frustrated loop, it is not certain enough. With
an edge that is zero it is exact. -/
theorem compare {L : List (ℝ × ℝ)} {a₀ d m m' : ℝ} (h : Good L a₀) (hf : Fixed L a₀ d m m') (hb : 0 < d - m - m') (h1 : 0 < exact L a₀ d) :
    (exact L a₀ d < d - m - m' ↔ 0 < holonomy L a₀) ∧ (d - m - m' < exact L a₀ d ↔ holonomy L a₀ < 0) ∧ (d - m - m' = exact L a₀ d ↔ holonomy L a₀ = 0) := by
  have hs := precision_sq h hf hb
  obtain ⟨c, hc, e⟩ := cross_sign h
  have hd : exact L (-a₀) d - exact L a₀ d = 4 * c * holonomy L a₀ := by simp only [exact, ports_neg, e]; ring
  generalize exact L (-a₀) d = M at *
  generalize exact L a₀ d = P at *
  generalize d - m - m' = b at *
  have k1 : P < b ↔ 0 < holonomy L a₀ := by
    rw [← mul_pos_iff_of_pos_left (by positivity : 0 < 4 * c), ← hd, sub_pos, ← pow_lt_pow_iff_left₀ h1.le hb.le two_ne_zero, hs, sq, mul_lt_mul_iff_right₀ h1]
  have k2 : b < P ↔ holonomy L a₀ < 0 := by
    have hn : holonomy L a₀ < 0 ↔ 4 * c * holonomy L a₀ < 0 := ⟨fun hx => mul_neg_of_pos_of_neg (by positivity) hx, fun hx => by
      by_contra hy
      exact absurd hx (not_lt.2 (mul_nonneg (by positivity) (not_lt.1 hy)))⟩
    rw [hn, ← hd, sub_neg, ← pow_lt_pow_iff_left₀ hb.le h1.le two_ne_zero, hs, sq, mul_lt_mul_iff_right₀ h1]
  refine ⟨k1, k2, ?_⟩
  constructor
  · intro hx
    exact le_antisymm (not_lt.1 fun hc => (k1.2 hc).ne' hx) (not_lt.1 fun hc => (k2.2 hc).ne hx)
  · intro hx
    exact le_antisymm (not_lt.1 fun hc => (k1.1 hc).ne' hx) (not_lt.1 fun hc => (k2.1 hc).ne hx)

end Lenticulum.LoopVariance
