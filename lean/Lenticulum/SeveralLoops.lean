import Lenticulum.VectorLoopFixed
import Mathlib.LinearAlgebra.Matrix.Kronecker

/-!
# Gaussian belief propagation with several loops

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `VectorLoop.lean` and `VectorLoopFixed.lean`.

* `message_unitary`: a message does not see a unitary factor on its edge.
* `Bouquet`, `one_loop_at_a_time`: several loops through one variable. The covariance of belief propagation is the average over the phases of any one loop, if the other loops
  enter through their messages.
* `lt_average_phases`: the average over the phases of both loops at once is another number. For two scalar loops with couplings that are not zero and small against the diagonal it is strictly larger.
* `fixed_without_model`: on a graph with several loops there can be a fixed point with positive beliefs although the joint precision is not positive definite.
-/

open Matrix Metric
open scoped ComplexOrder Kronecker

namespace Lenticulum.SeveralLoops

open VectorLoop

/-! ### Unitary factors -/

/-- **A message does not see a unitary factor** on its edge. -/
theorem message_unitary {n p : Type*} [Fintype n] [DecidableEq n] [Fintype p] [DecidableEq p] (A : Matrix n n ℂ) {X : Matrix n n ℂ} (hX : IsUnit X.det) {U : Matrix p p ℂ}
    (hU : U * Uᴴ = 1) : (A ⊗ₖ U) * (X ⊗ₖ (1 : Matrix p p ℂ))⁻¹ * (A ⊗ₖ U)ᴴ = (A * X⁻¹ * Aᴴ) ⊗ₖ (1 : Matrix p p ℂ) := by
  have h : (X ⊗ₖ (1 : Matrix p p ℂ))⁻¹ = X⁻¹ ⊗ₖ 1 := inv_eq_right_inv (by rw [← mul_kronecker_mul, mul_nonsing_inv _ hX, Matrix.one_mul, one_kronecker_one])
  rw [h, conjTranspose_kronecker, ← mul_kronecker_mul, ← mul_kronecker_mul, Matrix.mul_one, hU]

/-! ### Loops through one variable -/

section Bouquet

variable {n ι : Type*} [Fintype n] [DecidableEq n] [Fintype ι] [DecidableEq ι]

/-- A fixed point for loops `i` through one variable with the diagonal block `S`: `R i` is what the elimination of the rest of the loop `i` leaves, `B` the precision of the belief, and `V i`,
`V' i` are the cavity precisions, without the message that comes back through the loop `i` in one of the directions. -/
structure Bouquet (S : Matrix n n ℂ) (R V V' : ι → Matrix n n ℂ) (B : Matrix n n ℂ) : Prop where
  belief : B = S - ∑ i, (R i * (V i)⁻¹ * (R i)ᴴ + (R i)ᴴ * (V' i)⁻¹ * R i)
  cavity : ∀ i, V i = B + (R i)ᴴ * (V' i)⁻¹ * R i
  cavity' : ∀ i, V' i = B + R i * (V i)⁻¹ * (R i)ᴴ
  pos : B.PosDef
  posV : ∀ i, (V i).PosDef
  posV' : ∀ i, (V' i).PosDef

/-- The diagonal block with the messages of all loops but `i`. -/
noncomputable def others (S : Matrix n n ℂ) (R V V' : ι → Matrix n n ℂ) (i : ι) : Matrix n n ℂ := S - ∑ j ∈ Finset.univ.erase i, (R j * (V j)⁻¹ * (R j)ᴴ + (R j)ᴴ * (V' j)⁻¹ * R j)

/-- **One loop at a time**: the covariance of the belief is the average over the phases of one loop, with the messages of the others. -/
theorem one_loop_at_a_time {S B : Matrix n n ℂ} {R V V' : ι → Matrix n n ℂ} (h : Bouquet S R V V' B) (i : ι) (k l : n) :
    B⁻¹ k l = Real.circleAverage (fun z => (others S R V V' i + z • R i + star z • (R i)ᴴ)⁻¹ k l) 0 1 := by
  have h1 : others S R V V' i = B + (R i * (V i)⁻¹ * (R i)ᴴ + (R i)ᴴ * (V' i)⁻¹ * R i) := by
    conv_rhs => rw [h.belief]
    rw [others, ← Finset.add_sum_erase _ _ (Finset.mem_univ i)]; abel
  have h2 : V i + R i * (V i)⁻¹ * (R i)ᴴ = others S R V V' i := by
    rw [h1]; nth_rw 1 [h.cavity i]; abel
  have h3 : V' i + (R i)ᴴ * (V' i)⁻¹ * R i = others S R V V' i := by
    rw [h1]; nth_rw 1 [h.cavity' i]; abel
  have h4 : V i + V' i - others S R V V' i = B := by
    have e : V i + V' i = B + (R i)ᴴ * (V' i)⁻¹ * R i + (B + R i * (V i)⁻¹ * (R i)ᴴ) := congrArg₂ (· + ·) (h.cavity i) (h.cavity' i)
    rw [h1, e]; abel
  have := average (h.posV i) (h.posV' i) h2 h3 (by rw [h4]; exact h.pos) k l
  rw [h4] at this
  exact this.symm

end Bouquet

/-! ### Two scalar loops -/

theorem continuous_affine (p q : ℝ) : Continuous fun z : ℂ => p + q * z.re := continuous_const.add (continuous_const.mul Complex.continuous_re)

/-- The average over the phases of one scalar loop. -/
theorem average_scalar {T r : ℝ} (h : 2 * |r| < T) : Real.circleAverage (fun z => 1 / (T + 2 * r * z.re)) 0 1 = 1 / √(T ^ 2 - 4 * r ^ 2) := by
  have h0 : 0 ≤ |r| := abs_nonneg r
  have hr : r ^ 2 = |r| ^ 2 := (sq_abs r).symm
  have hT : 0 < T ^ 2 - 4 * r ^ 2 := by rw [hr]; nlinarith
  set s := √(T ^ 2 - 4 * r ^ 2) with hs
  have hs0 : 0 < s := Real.sqrt_pos.2 hT
  have hs2 : s ^ 2 = T ^ 2 - 4 * r ^ 2 := Real.sq_sqrt hT.le
  set v := (T + s) / 2 with hv
  have hv0 : 0 < v := by rw [hv]; linarith
  have hvv : v + r * v⁻¹ * r = T := by field_simp; rw [hv]; nlinarith
  let M : ℝ → Matrix Unit Unit ℂ := fun x => (x : ℂ) • 1
  have hM : ∀ {x : ℝ}, 0 < x → (M x).PosDef := fun hx => posDef_smul_one hx
  have hMi : ∀ {x : ℝ}, x ≠ 0 → (M x)⁻¹ = M x⁻¹ := fun hx => by simp only [M]; rw [inv_smul_one (by exact_mod_cast hx), Complex.ofReal_inv]
  have hMc : ∀ x, (M x)ᴴ = M x := fun x => (isHermitian_smul_one x).eq
  have hMm : ∀ x y, M x * M y = M (x * y) := fun x y => by simp only [M, Matrix.smul_mul, Matrix.one_mul, smul_smul]; push_cast; rfl
  have hMa : ∀ x y, M x + M y = M (x + y) := fun x y => by simp only [M, ← add_smul]; push_cast; rfl
  have hMs : ∀ x y, M x - M y = M (x - y) := fun x y => by simp only [M, ← sub_smul]; push_cast; rfl
  have e1 : M v + M r * (M v)⁻¹ * (M r)ᴴ = M T := by rw [hMc, hMi hv0.ne', hMm, hMm, hMa, hvv]
  have e2 : M v + (M r)ᴴ * (M v)⁻¹ * M r = M T := by rw [hMc, hMi hv0.ne', hMm, hMm, hMa, hvv]
  have e3 : M v + M v - M T = M s := by rw [hMa, hMs]; congr 1; rw [hv]; ring
  have key := average (hM hv0) (hM hv0) e1 e2 (by rw [e3]; exact hM hs0) () ()
  have hpos : ∀ z : ℂ, ‖z‖ = 1 → 0 < T + 2 * r * z.re := fun z hz => by
    have h1 : |z.re| ≤ 1 := hz ▸ Complex.abs_re_le_norm z
    have h2 : |r * z.re| ≤ |r| := by rw [abs_mul]; exact mul_le_of_le_one_right h0 h1
    linarith [neg_abs_le (r * z.re)]
  have e4 : Set.EqOn (fun z : ℂ => (M T + z • M r + star z • (M r)ᴴ)⁻¹ () ()) (fun z : ℂ => ((1 / (T + 2 * r * z.re) : ℝ) : ℂ)) (sphere 0 |1|) := fun z hz => by
    have hz1 : ‖z‖ = 1 := by simpa using hz
    have e5 : M T + z • M r + star z • (M r)ᴴ = M (T + 2 * r * z.re) := by
      rw [hMc]; simp only [M, smul_smul, ← add_smul]; congr 1
      have := Complex.add_conj z
      push_cast at this
      rw [Complex.star_def]; push_cast; linear_combination (r : ℂ) * this
    simp only [e5, hMi (hpos z hz1).ne']
    simp [M]
  rw [Real.circleAverage_congr_sphere e4, e3, hMi hs0.ne'] at key
  have hc : ContinuousOn (fun z : ℂ => 1 / (T + 2 * r * z.re)) (sphere 0 |1|) :=
    continuousOn_const.div (continuous_affine T (2 * r)).continuousOn fun z hz => (hpos z (by simpa using hz)).ne'
  have h5 := Complex.ofRealCLM.circleAverage_comp_comm (f := fun z : ℂ => 1 / (T + 2 * r * z.re)) hc.circleIntegrable'
  have h6 := h5.symm.trans key
  have h7 : ((Real.circleAverage (fun z : ℂ => 1 / (T + 2 * r * z.re)) 0 1 : ℝ) : ℂ) = ((1 / s : ℝ) : ℂ) := by
    refine h6.trans ?_
    simp [M]
  exact_mod_cast h7

/-- **The average over the phases of both loops is not what belief propagation computes.** For two scalar loops with couplings `a`, `b` through a variable with the diagonal entry `S`, let the
messages be `m` and `m'` in both directions, and `B` the precision of the belief. Then the variance of the belief is strictly smaller. -/
theorem lt_average_phases {S a b B m m' : ℝ} (ha : a ≠ 0) (hb : b ≠ 0) (hS : 2 * |a| + 2 * |b| < S) (hB : 0 < B) (hm : 0 < m) (hm' : 0 < m')
    (e : m * (B + m) = a ^ 2) (e' : m' * (B + m') = b ^ 2) (hf : B = S - 2 * m - 2 * m') :
    1 / B < Real.circleAverage (fun z => Real.circleAverage (fun w => 1 / (S + 2 * a * z.re + 2 * b * w.re)) 0 1) 0 1 := by
  have ha0 : 0 < |a| := abs_pos.2 ha
  have hb0 : 0 < |b| := abs_pos.2 hb
  have hre : ∀ z ∈ sphere (0 : ℂ) |1|, |2 * a * z.re| ≤ 2 * |a| := fun z hz => by
    have hz1 : ‖z‖ = 1 := by simpa using hz
    rw [abs_mul, abs_mul, abs_two]
    exact mul_le_of_le_one_right (by positivity) (hz1 ▸ Complex.abs_re_le_norm z)
  obtain ⟨t, ht⟩ : ∃ t, t = B + 2 * m' := ⟨_, rfl⟩
  have ht0 : 0 < t := by rw [ht]; positivity
  have hBt : B ^ 2 = t ^ 2 - 4 * b ^ 2 := by rw [ht, ← e']; ring
  have htb : 2 * |b| < t := by
    have : (2 * |b|) ^ 2 < t ^ 2 := by rw [mul_pow, sq_abs]; nlinarith [sq_nonneg B, pow_pos hB 2]
    exact lt_of_pow_lt_pow_left₀ 2 ht0.le this
  obtain ⟨k, hk⟩ : ∃ k, k = t / B := ⟨_, rfl⟩
  have hk1 : 1 < k := by rw [hk, one_lt_div hB]; linarith
  have hkB : k * B = t := by rw [hk]; exact div_mul_cancel₀ _ hB.ne'
  -- the tangent
  have hlin : ∀ x, |x| ≤ 2 * |a| → 0 < B + k * (x + 2 * m) := fun x hx => by
    have h1 : 2 * |b| < t + (x + 2 * m) := by have := neg_le_of_abs_le hx; rw [ht]; linarith
    have h2 : B * (B + k * (x + 2 * m)) = t * (t + (x + 2 * m)) - 4 * b ^ 2 := by
      have : B * (B + k * (x + 2 * m)) = B ^ 2 + (k * B) * (x + 2 * m) := by ring
      rw [this, hkB, hBt]; ring
    have h3 : 0 < t * (t + (x + 2 * m)) - 4 * b ^ 2 := by
      have := mul_lt_mul'' htb h1 (by positivity) (by positivity)
      rw [← sq_abs b]; nlinarith
    rw [← h2] at h3
    exact (mul_pos_iff_of_pos_left hB).1 h3
  have hinner : ∀ x, |x| ≤ 2 * |a| → 2 * |b| < S + x := fun x hx => by have := neg_le_of_abs_le hx; linarith
  have htan : ∀ x, |x| ≤ 2 * |a| → 1 / (B + k * (x + 2 * m)) ≤ 1 / √((S + x) ^ 2 - 4 * b ^ 2) := fun x hx => by
    have h1 := hinner x hx
    have h2 : 0 < (S + x) ^ 2 - 4 * b ^ 2 := by rw [← sq_abs b]; nlinarith
    refine one_div_le_one_div_of_le (Real.sqrt_pos.2 h2) (Real.sqrt_le_iff.2 ⟨(hlin x hx).le, ?_⟩)
    have h3 : S + x = t + (x + 2 * m) := by rw [ht]; linarith
    have h4 : (B + k * (x + 2 * m)) ^ 2 - ((t + (x + 2 * m)) ^ 2 - 4 * b ^ 2) = (k ^ 2 - 1) * (x + 2 * m) ^ 2 := by
      have : (B + k * (x + 2 * m)) ^ 2 = B ^ 2 + 2 * (k * B) * (x + 2 * m) + k ^ 2 * (x + 2 * m) ^ 2 := by ring
      rw [this, hkB, hBt]; ring
    have h5 : 0 ≤ (k ^ 2 - 1) * (x + 2 * m) ^ 2 := mul_nonneg (by nlinarith) (sq_nonneg _)
    rw [h3]; linarith
  -- the averages
  have e1 : Set.EqOn (fun z : ℂ => Real.circleAverage (fun w => 1 / (S + 2 * a * z.re + 2 * b * w.re)) 0 1) (fun z => 1 / √((S + 2 * a * z.re) ^ 2 - 4 * b ^ 2)) (sphere 0 |1|) :=
    fun z hz => average_scalar (hinner _ (hre z hz))
  rw [Real.circleAverage_congr_sphere e1]
  have hl : 2 * |k * a| < B + 2 * m * k := by
    have := hlin (-(2 * |a|)) (by rw [abs_neg, abs_of_pos (by positivity)])
    rw [abs_mul, abs_of_pos (by linarith : 0 < k)]; linarith
  have h1 := average_scalar hl
  have c1 : ContinuousOn (fun z : ℂ => 1 / (B + 2 * m * k + 2 * (k * a) * z.re)) (sphere 0 |1|) :=
    continuousOn_const.div (continuous_affine _ _).continuousOn fun z hz => by
      have := hlin _ (hre z hz); exact (by linarith : 0 < B + 2 * m * k + 2 * (k * a) * z.re).ne'
  have c2 : ContinuousOn (fun z : ℂ => 1 / √((S + 2 * a * z.re) ^ 2 - 4 * b ^ 2)) (sphere 0 |1|) :=
    continuousOn_const.div (((continuous_affine S (2 * a)).pow 2).sub continuous_const).sqrt.continuousOn fun z hz => by
      have := hinner _ (hre z hz)
      refine (Real.sqrt_pos.2 ?_).ne'
      rw [← sq_abs b]; nlinarith
  have h2 := Real.circleAverage_mono c1.circleIntegrable' c2.circleIntegrable' fun z hz => by
    have := htan _ (hre z hz)
    rwa [show B + k * (2 * a * z.re + 2 * m) = B + 2 * m * k + 2 * (k * a) * z.re by ring] at this
  refine lt_of_lt_of_le ?_ h2
  rw [h1]
  have h3 : (B + 2 * m * k) ^ 2 - 4 * (k * a) ^ 2 = B ^ 2 - 4 * (m * B * k * (k - 1)) := by rw [mul_pow, ← e]; ring
  have h4 : 0 < m * B * k * (k - 1) := by have : 0 < k - 1 := by linarith
                                          positivity
  have h5 : 0 < (B + 2 * m * k) ^ 2 - 4 * (k * a) ^ 2 := by
    rw [← sq_abs (k * a)]; nlinarith [abs_nonneg (k * a)]
  refine one_div_lt_one_div_of_lt (Real.sqrt_pos.2 h5) ((Real.sqrt_lt' hB).2 ?_)
  rw [h3]; linarith

/-! ### A fixed point without a model -/

/-- The joint precision of four variables, each coupled to each other one. -/
def four : Matrix (Fin 4) (Fin 4) ℝ := fun i j => if i = j then 17 else -6

/-- **A fixed point without a model.** All messages `4` are a fixed point of belief propagation with cavity precisions `9` and beliefs of precision `5`, but the matrix is not positive definite. For
one loop this cannot happen (`exists_fixed_iff`). -/
theorem fixed_without_model : let m : Fin 4 → Fin 4 → ℝ := fun _ _ => 4
    (∀ i j, i ≠ j → m i j = four i j ^ 2 / (four i i - ∑ k ∈ (Finset.univ.erase i).erase j, m k i)) ∧ (∀ i j, i ≠ j → four i i - ∑ k ∈ (Finset.univ.erase i).erase j, m k i = 9) ∧
      (∀ i, four i i - ∑ k ∈ Finset.univ.erase i, m k i = 5) ∧ ¬four.PosDef := by
  intro m
  have h9 : ∀ i j, i ≠ j → four i i - ∑ k ∈ (Finset.univ.erase i).erase j, m k i = 9 := fun i j hij => by
    rw [Finset.sum_const, Finset.card_erase_of_mem (by simp [hij.symm]), Finset.card_erase_of_mem (Finset.mem_univ _)]
    norm_num [four]
  refine ⟨fun i j hij => ?_, h9, fun i => ?_, fun h => ?_⟩
  · rw [h9 i j hij]; norm_num [m, four, hij]
  · rw [Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ _)]; norm_num [four]
  · have := (posDef_iff_dotProduct_mulVec.1 h).2 (x := fun _ => 1) (fun e => by simpa using congrFun e 0)
    simp [dotProduct, mulVec, four, Fin.sum_univ_four] at this
    norm_num at this

end Lenticulum.SeveralLoops
