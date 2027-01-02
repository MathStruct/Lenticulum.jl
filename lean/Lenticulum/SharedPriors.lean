import Lenticulum.BeliefExchange
import Mathlib.Tactic

/-!
# Gluing two joint laws along a shared variable

`vault/Foundations/Gluing Models with a Shared Prior.md`. Finite types `X`, `Y`, `Z`; one model has the joint law `p x y`, the other `q y z`, and `Y` is shared. The prior of
`y` is `colPrior p` in the first model and `rowPrior q` in the second (`BeliefExchange.lean`).

* `glue p q x y z = p x y * q y z / colPrior p y`, which is 0 where the prior is 0 (Lean's `a / 0 = 0`). `eq_zero_of_margXY`: every other joint is 0 there too.
* **Equal priors**: `glue_law`, `margXY_glue`, `margYZ_glue`, `condIndep_glue`, `glue_unique`, `existsUnique_glue`. `exists_joint_iff`: a joint exists only if the priors are equal.
* **Unequal priors**: `margYZ_glue_iff`, `glue_law_iff`: the formula still gives a law, now with the prior of `q`, exactly if that prior vanishes wherever the one of `p` does.
  `glue_eq_fused`: a posterior enters divided by the prior of its own model. `likelihood_undetermined`: without absolute continuity the joint law does not determine the answer.
* **Several shared variables and cycles**: `overlap_example`, `chain_glue`, `cycle_example`, `cycle_formula`, `cycle_condIndep_iff`.
-/

open Finset Function

namespace Lenticulum.SharedPriors

open BeliefExchange

variable {X Y Z W : Type*} [Fintype X] [Fintype Y] [Fintype Z] [Fintype W]

/-! ### Definitions -/

/-- `p` is a probability law on the pairs. -/
def IsLaw₂ (p : X → Y → ℝ) : Prop := (∀ x y, 0 ≤ p x y) ∧ ∑ x, ∑ y, p x y = 1

/-- `w` is a probability law on the triples. -/
def IsLaw₃ (w : X → Y → Z → ℝ) : Prop := (∀ x y z, 0 ≤ w x y z) ∧ ∑ x, ∑ y, ∑ z, w x y z = 1

/-- The marginal on `(x, y)`. -/
def margXY (w : X → Y → Z → ℝ) (x : X) (y : Y) : ℝ := ∑ z, w x y z

/-- The marginal on `(y, z)`. -/
def margYZ (w : X → Y → Z → ℝ) (y : Y) (z : Z) : ℝ := ∑ x, w x y z

/-- The marginal on `(x, z)`. -/
def margXZ (w : X → Y → Z → ℝ) (x : X) (z : Z) : ℝ := ∑ y, w x y z

/-- The marginal on `y`. -/
def margY (w : X → Y → Z → ℝ) (y : Y) : ℝ := ∑ x, ∑ z, w x y z

/-- `x` and `z` are independent given `y`: `w (x, y, z) w (y) = w (x, y) w (y, z)`. Written without a division, it says nothing about a `y` of mass 0. -/
def CondIndep (w : X → Y → Z → ℝ) : Prop := ∀ x y z, w x y z * margY w y = margXY w x y * margYZ w y z

/-- `b` is absolutely continuous with respect to `a`: it has no mass where `a` has none. -/
def AbsCont (b a : Y → ℝ) : Prop := ∀ y, a y = 0 → b y = 0

/-- **The gluing** of `p` and `q` along `y`, with the prior of `p` in the denominator. It is 0 where that prior is 0. -/
noncomputable def glue (p : X → Y → ℝ) (q : Y → Z → ℝ) (x : X) (y : Y) (z : Z) : ℝ := p x y * q y z / colPrior p y

/-! ### Marginals -/

omit [Fintype Y] in
theorem colPrior_margXY (w : X → Y → Z → ℝ) : colPrior (margXY w) = margY w := rfl

omit [Fintype Y] in
theorem rowPrior_margYZ (w : X → Y → Z → ℝ) : rowPrior (margYZ w) = margY w := by
  funext y; simp only [rowPrior, margYZ, margY]; exact sum_comm

theorem sum_margYZ (w : X → Y → Z → ℝ) : ∑ y, ∑ z, margYZ w y z = ∑ x, ∑ y, ∑ z, w x y z := by
  rw [sum_comm (s := univ (α := X))]
  refine sum_congr rfl fun y _ => ?_
  simp only [margYZ]; exact sum_comm

omit [Fintype X] [Fintype Y] in
/-- **The value at mass 0 is not a choice**: where the prior is 0, every nonnegative joint with the marginal `p` is 0. -/
theorem eq_zero_of_margXY [Fintype X] {w : X → Y → Z → ℝ} (hw : ∀ x y z, 0 ≤ w x y z) {p : X → Y → ℝ} (h : margXY w = p) {y : Y} (hy : colPrior p y = 0) (x : X) (z : Z) :
    w x y z = 0 := by
  subst h
  have h1 : margXY w x y = 0 := eq_zero_of_colPrior (fun x y => sum_nonneg fun z _ => hw x y z) hy x
  exact (sum_eq_zero_iff_of_nonneg fun z _ => hw x y z).1 h1 z (mem_univ z)

/-! ### Equal priors -/

section Glue

variable {p : X → Y → ℝ} {q : Y → Z → ℝ}

omit [Fintype Y] [Fintype Z] in
theorem glue_nonneg (hp : ∀ x y, 0 ≤ p x y) (hq : ∀ y z, 0 ≤ q y z) (x : X) (y : Y) (z : Z) : 0 ≤ glue p q x y z :=
  div_nonneg (mul_nonneg (hp x y) (hq y z)) (sum_nonneg fun x _ => hp x y)

omit [Fintype Y] in
/-- In general the first marginal is `p` with its prior exchanged for the one of `q`. -/
theorem margXY_glue_eq (x : X) (y : Y) : margXY (glue p q) x y = p x y / colPrior p y * rowPrior q y := by
  simp only [margXY, glue, rowPrior, mul_sum]
  exact sum_congr rfl fun z _ => by ring

omit [Fintype Y] [Fintype Z] in
/-- In general the second marginal is `q`, without the states to which `p` gives no mass. -/
theorem margYZ_glue_eq (y : Y) (z : Z) : margYZ (glue p q) y z = if colPrior p y = 0 then 0 else q y z := by
  have h : margYZ (glue p q) y z = colPrior p y * q y z / colPrior p y := by
    simp only [margYZ, glue]; rw [← sum_div, ← sum_mul]; rfl
  rw [h]
  split_ifs with h0
  · simp [h0]
  · field_simp

omit [Fintype Y] in
/-- **The first marginal is `p`.** -/
theorem margXY_glue (hp : ∀ x y, 0 ≤ p x y) (h : colPrior p = rowPrior q) : margXY (glue p q) = p := by
  funext x y
  rw [margXY_glue_eq, ← h]
  rcases eq_or_ne (colPrior p y) 0 with h0 | h0
  · simp [h0, eq_zero_of_colPrior hp h0 x]
  · field_simp

omit [Fintype Y] in
/-- **The second marginal is `q` exactly if the prior of `q` is absolutely continuous with respect to the one of `p`.** -/
theorem margYZ_glue_iff (hq : ∀ y z, 0 ≤ q y z) : margYZ (glue p q) = q ↔ AbsCont (rowPrior q) (colPrior p) := by
  constructor
  · intro h y hy
    refine sum_eq_zero fun z _ => ?_
    rw [← h, margYZ_glue_eq, ite_eq_left hy]
  · intro h
    funext y z
    rw [margYZ_glue_eq]
    split_ifs with h0
    · exact (eq_zero_of_rowPrior hq (h y h0) z).symm
    · rfl

omit [Fintype Y] in
/-- **The second marginal is `q`.** -/
theorem margYZ_glue (hq : ∀ y z, 0 ≤ q y z) (h : colPrior p = rowPrior q) : margYZ (glue p q) = q :=
  (margYZ_glue_iff hq).2 fun y hy => by rw [← h, hy]

omit [Fintype Y] in
/-- **`x` and `z` are independent given `y`**, whatever the priors. -/
theorem condIndep_glue : CondIndep (glue p q) := by
  intro x y z
  have h : margY (glue p q) y = ∑ z, margYZ (glue p q) y z := (congrFun (rowPrior_margYZ (glue p q)) y).symm
  rw [h, margXY_glue_eq, margYZ_glue_eq]
  simp only [margYZ_glue_eq]
  split_ifs with h0
  · simp
  · rw [glue, rowPrior]; ring

/-- **The gluing of two laws with the same prior is a law.** -/
theorem glue_law (hp : IsLaw₂ p) (hq : IsLaw₂ q) (h : colPrior p = rowPrior q) : IsLaw₃ (glue p q) := by
  refine ⟨glue_nonneg hp.1 hq.1, ?_⟩
  rw [← sum_margYZ, margYZ_glue hq.1 h, hq.2]

omit [Fintype Y] in
/-- **Uniqueness**: a nonnegative table with the marginals `p` and `q` under which `x` and `z` are independent given `y` is the gluing. -/
theorem glue_unique {w : X → Y → Z → ℝ} (hw : ∀ x y z, 0 ≤ w x y z) (h1 : margXY w = p) (h2 : margYZ w = q) (hc : CondIndep w) : w = glue p q := by
  funext x y z
  have hY : margY w y = colPrior p y := by rw [← h1, colPrior_margXY]
  rcases eq_or_ne (colPrior p y) 0 with h0 | h0
  · rw [eq_zero_of_margXY hw h1 h0, glue, h0, div_zero]
  · rw [glue, eq_div_iff h0, ← hY, hc, h1, h2]

/-- **The rule**: two laws with the same prior have exactly one joint law under which `x` and `z` are independent given `y`. -/
theorem existsUnique_glue (hp : IsLaw₂ p) (hq : IsLaw₂ q) (h : colPrior p = rowPrior q) :
    ∃! w : X → Y → Z → ℝ, IsLaw₃ w ∧ margXY w = p ∧ margYZ w = q ∧ CondIndep w :=
  ⟨glue p q, ⟨glue_law hp hq h, margXY_glue hp.1 h, margYZ_glue hq.1 h, condIndep_glue⟩,
    fun _ hw => glue_unique hw.1.1 hw.2.1 hw.2.2.1 hw.2.2.2⟩

/-- **Two laws have a joint law if and only if their priors agree.** -/
theorem exists_joint_iff (hp : IsLaw₂ p) (hq : IsLaw₂ q) :
    (∃ w : X → Y → Z → ℝ, IsLaw₃ w ∧ margXY w = p ∧ margYZ w = q) ↔ colPrior p = rowPrior q := by
  constructor
  · rintro ⟨w, -, rfl, rfl⟩
    rw [colPrior_margXY, rowPrior_margYZ]
  · intro h
    obtain ⟨w, hw, -⟩ := existsUnique_glue hp hq h
    exact ⟨w, hw.1, hw.2.1, hw.2.2.1⟩

/-! ### Unequal priors -/

/-- **Exchanging the prior**: for two laws, the formula gives a law exactly if the prior of `q` is absolutely continuous with respect to the one of `p`. It then has the marginal
`q` (`margYZ_glue_iff`). -/
theorem glue_law_iff (hp : IsLaw₂ p) (hq : IsLaw₂ q) : IsLaw₃ (glue p q) ↔ AbsCont (rowPrior q) (colPrior p) := by
  constructor
  · intro h y hy
    have h1 : ∑ y, ∑ z, margYZ (glue p q) y z = ∑ y, ∑ z, q y z := by rw [sum_margYZ, h.2, hq.2]
    have h2 : ∀ y ∈ univ, ∑ z, margYZ (glue p q) y z ≤ ∑ z, q y z := fun y _ => sum_le_sum fun z _ => by
      rw [margYZ_glue_eq]; split_ifs
      · exact hq.1 y z
      · exact le_rfl
    have h3 := (sum_eq_sum_iff_of_le h2).1 h1 y (mem_univ y)
    simp only [margYZ_glue_eq, hy, ite_true, sum_const_zero] at h3
    exact h3.symm
  · intro h
    refine ⟨glue_nonneg hp.1 hq.1, ?_⟩
    rw [← sum_margYZ, (margYZ_glue_iff hq.1).2 h, hq.2]

omit [Fintype Z] in
/-- **When a posterior supplies a likelihood**: the posterior `p (y | x)` enters the gluing divided by `colPrior p`, the prior it was formed under, and the posterior `q (y | z)` as it
is. The factor in front does not depend on `y`. -/
theorem glue_eq_fused (x : X) (y : Y) (z : Z) (hx : rowPrior p x ≠ 0) (hz : colPrior q z ≠ 0) :
    glue p q x y z = rowPrior p x * colPrior q z * (p x y / rowPrior p x / colPrior p y * (q y z / colPrior q z)) := by
  rw [glue]; field_simp

omit [Fintype Y] [Fintype Z] in
/-- **Without the division the prior counts once too often.** -/
theorem mul_eq_prior_mul_glue (hp : ∀ x y, 0 ≤ p x y) (x : X) (y : Y) (z : Z) : p x y * q y z = colPrior p y * glue p q x y z := by
  rcases eq_or_ne (colPrior p y) 0 with h0 | h0
  · simp [h0, eq_zero_of_colPrior hp h0 x]
  · rw [glue]; field_simp

end Glue

/-! ### Examples for two laws -/

/-- The law of two equal fair bits. -/
noncomputable def same : Fin 2 → Fin 2 → ℝ := ![![1 / 2, 0], ![0, 1 / 2]]

/-- The law of two opposite fair bits. -/
noncomputable def opposite : Fin 2 → Fin 2 → ℝ := ![![0, 1 / 2], ![1 / 2, 0]]

/-- The law of two equal bits that are 0 with probability 9/10. -/
noncomputable def biased : Fin 2 → Fin 2 → ℝ := ![![9 / 10, 0], ![0, 1 / 10]]

theorem same_law : IsLaw₂ same := by
  refine ⟨fun x y => ?_, ?_⟩
  · fin_cases x <;> fin_cases y <;> norm_num [same]
  · norm_num [same, Fin.sum_univ_two]

theorem opposite_law : IsLaw₂ opposite := by
  refine ⟨fun x y => ?_, ?_⟩
  · fin_cases x <;> fin_cases y <;> norm_num [opposite]
  · norm_num [opposite, Fin.sum_univ_two]

theorem biased_law : IsLaw₂ biased := by
  refine ⟨fun x y => ?_, ?_⟩
  · fin_cases x <;> fin_cases y <;> norm_num [biased]
  · norm_num [biased, Fin.sum_univ_two]

/-- **Incompatible marginals**: a fair and a biased shared bit have no joint law. The priors are absolutely continuous in both directions, so the formula still gives a law: it
keeps `biased` and changes `same`. -/
theorem incompatible_example :
    (¬∃ w : Fin 2 → Fin 2 → Fin 2 → ℝ, IsLaw₃ w ∧ margXY w = same ∧ margYZ w = biased) ∧
      IsLaw₃ (glue same biased) ∧ margYZ (glue same biased) = biased ∧ margXY (glue same biased) = biased := by
  have hac : AbsCont (rowPrior biased) (colPrior same) := fun y hy => by
    fin_cases y <;> norm_num [colPrior, same, Fin.sum_univ_two] at hy
  refine ⟨?_, (glue_law_iff same_law biased_law).2 hac, (margYZ_glue_iff biased_law.1).2 hac, ?_⟩
  · rw [exists_joint_iff same_law biased_law]
    intro h
    have := congrFun h 0
    norm_num [colPrior, rowPrior, same, biased, Fin.sum_univ_two] at this
  · funext x y
    rw [margXY_glue_eq]
    fin_cases x <;> fin_cases y <;> norm_num [colPrior, rowPrior, same, biased, Fin.sum_univ_two]

/-- **Conditional independence is an assumption**: with a shared variable that has one value, `x = z` and `x ≠ z` have the same two marginals. -/
theorem not_unique_example : let w : Fin 2 → Unit → Fin 2 → ℝ := fun x _ z => same x z; let w' : Fin 2 → Unit → Fin 2 → ℝ := fun x _ z => opposite x z
    IsLaw₃ w ∧ IsLaw₃ w' ∧ margXY w = margXY w' ∧ margYZ w = margYZ w' ∧ w ≠ w' := by
  refine ⟨⟨fun x _ z => same_law.1 x z, ?_⟩, ⟨fun x _ z => opposite_law.1 x z, ?_⟩, ?_, ?_, ?_⟩
  · simpa using same_law.2
  · simpa using opposite_law.2
  · funext x _; fin_cases x <;> norm_num [margXY, same, opposite, Fin.sum_univ_two]
  · funext _ z; fin_cases z <;> norm_num [margYZ, same, opposite, Fin.sum_univ_two]
  · intro h
    have := congrFun (congrFun (congrFun h 0) ()) 0
    norm_num [same, opposite] at this

/-- **Without absolute continuity the likelihood is not determined.** Two channels `K` and `K'` from `y` to `x` give the same joint law under a prior that never shows `y = 1`,
and different laws of `x` under a fair prior. -/
theorem likelihood_undetermined : let K : Fin 2 → Fin 2 → ℝ := ![![1, 0], ![1, 0]]; let K' : Fin 2 → Fin 2 → ℝ := ![![1, 0], ![0, 1]]
    let a : Fin 2 → ℝ := ![1, 0]; let b : Fin 2 → ℝ := ![1 / 2, 1 / 2]
    (∀ y, ∑ x, K y x = 1) ∧ (∀ y, ∑ x, K' y x = 1) ∧ (∀ x y, a y * K y x = a y * K' y x) ∧ ∑ y, b y * K y 0 = 1 ∧ ∑ y, b y * K' y 0 = 1 / 2 := by
  refine ⟨fun y => ?_, fun y => ?_, fun x y => ?_, ?_, ?_⟩
  · fin_cases y <;> norm_num [Fin.sum_univ_two]
  · fin_cases y <;> norm_num [Fin.sum_univ_two]
  · fin_cases x <;> fin_cases y <;> norm_num
  · norm_num [Fin.sum_univ_two]
  · norm_num [Fin.sum_univ_two]

/-! ### Several shared variables, chains and cycles -/

/-- **Two shared bits need the same joint law, not the same marginals.** Both models know `(y₁, y₂)`: the first takes them equal, the second opposite. Each bit is fair in both, and
there is no joint law. -/
theorem overlap_example : let p : Unit → Fin 2 × Fin 2 → ℝ := fun _ y => same y.1 y.2; let q : Fin 2 × Fin 2 → Unit → ℝ := fun y _ => opposite y.1 y.2
    IsLaw₂ p ∧ IsLaw₂ q ∧ (∀ a, ∑ b, colPrior p (a, b) = ∑ b, rowPrior q (a, b)) ∧ (∀ b, ∑ a, colPrior p (a, b) = ∑ a, rowPrior q (a, b)) ∧
      ¬∃ w : Unit → Fin 2 × Fin 2 → Unit → ℝ, IsLaw₃ w ∧ margXY w = p ∧ margYZ w = q := by
  intro p q
  have hp : IsLaw₂ p := ⟨fun _ y => same_law.1 y.1 y.2, by simpa [p, Fintype.sum_prod_type] using same_law.2⟩
  have hq : IsLaw₂ q := ⟨fun y _ => opposite_law.1 y.1 y.2, by simpa [q, Fintype.sum_prod_type] using opposite_law.2⟩
  refine ⟨hp, hq, fun a => ?_, fun b => ?_, ?_⟩
  · fin_cases a <;> norm_num [p, q, colPrior, rowPrior, same, opposite, Fin.sum_univ_two]
  · fin_cases b <;> norm_num [p, q, colPrior, rowPrior, same, opposite, Fin.sum_univ_two]
  · rw [exists_joint_iff hp hq]
    intro h
    have := congrFun h (0, 0)
    norm_num [p, q, colPrior, rowPrior, same, opposite] at this

/-- **A chain needs nothing more**: three laws along `x — y — z — v` whose neighbours agree on the shared variable have a joint law. The gluing of the first two is glued to the
third. -/
theorem chain_glue {p : X → Y → ℝ} {q : Y → Z → ℝ} {r : Z → W → ℝ} (hp : IsLaw₂ p) (hq : IsLaw₂ q) (hr : IsLaw₂ r) (h1 : colPrior p = rowPrior q)
    (h2 : colPrior q = rowPrior r) : ∃ w : X × Y → Z → W → ℝ, IsLaw₃ w ∧ (∀ x y, ∑ z, ∑ v, w (x, y) z v = p x y) ∧ (∀ y z, ∑ x, ∑ v, w (x, y) z v = q y z) ∧
      ∀ z v, ∑ x, ∑ y, w (x, y) z v = r z v := by
  set g : X × Y → Z → ℝ := fun t z => glue p q t.1 t.2 z with hgdef
  have hq0 := hq.1
  have h3 := (glue_law hp hq h1)
  have hg : IsLaw₂ g := ⟨fun t z => h3.1 t.1 t.2 z, by rw [Fintype.sum_prod_type]; exact h3.2⟩
  have hc : colPrior g = rowPrior r := by
    rw [← h2]; funext z
    simp only [colPrior, hgdef, Fintype.sum_prod_type]
    rw [sum_comm]
    exact sum_congr rfl fun y _ => congrFun (congrFun (margYZ_glue hq0 h1) y) z
  obtain ⟨w, hw, hwg, hwr⟩ := (exists_joint_iff hg hr).2 hc
  have h4 : ∀ x y z, ∑ v, w (x, y) z v = glue p q x y z := fun x y z => congrFun (congrFun hwg (x, y)) z
  refine ⟨w, hw, fun x y => ?_, fun y z => ?_, fun z v => ?_⟩
  · simp only [h4]; exact congrFun (congrFun (margXY_glue hp.1 h1) x) y
  · simp only [h4]; exact congrFun (congrFun (margYZ_glue hq0 h1) y) z
  · rw [← Fintype.sum_prod_type']; exact congrFun (congrFun hwr z) v

/-- **Three pairwise consistent laws on a cycle without a joint law**: `x = y`, `y = z` and `x ≠ z`, all three bits fair. -/
theorem cycle_example : IsLaw₂ same ∧ IsLaw₂ opposite ∧ (∀ i, rowPrior same i = 1 / 2 ∧ colPrior same i = 1 / 2 ∧ rowPrior opposite i = 1 / 2 ∧ colPrior opposite i = 1 / 2) ∧
    ¬∃ w : Fin 2 → Fin 2 → Fin 2 → ℝ, IsLaw₃ w ∧ margXY w = same ∧ margYZ w = same ∧ margXZ w = opposite := by
  refine ⟨same_law, opposite_law, fun i => ?_, ?_⟩
  · fin_cases i <;> norm_num [rowPrior, colPrior, same, opposite, Fin.sum_univ_two]
  · rintro ⟨w, hw, h1, h2, h3⟩
    have h0 := hw.1
    have e1 := congrFun (congrFun h1 0) 1
    have e2 := congrFun (congrFun h2 0) 1
    have e3 := congrFun (congrFun h3 0) 1
    simp only [margXY, margYZ, margXZ, same, opposite, Fin.sum_univ_two] at e1 e2 e3
    norm_num at e1 e2 e3
    linarith [h0 0 1 0, h0 0 1 1, h0 0 0 1, h0 1 0 1]

/-- **Dividing by every shared marginal does not repair a cycle.** For `x = y`, `y = z` and `x = z` a joint law exists, three equal fair bits, but the product of the three laws over
the product of the three priors has the total mass 2. -/
theorem cycle_formula : (∃ w : Fin 2 → Fin 2 → Fin 2 → ℝ, IsLaw₃ w ∧ margXY w = same ∧ margYZ w = same ∧ margXZ w = same) ∧
    ∑ x, ∑ y, ∑ z, same x y * same y z * same x z / (rowPrior same x * colPrior same y * colPrior same z) = 2 := by
  have hc : colPrior same = rowPrior same := by funext i; fin_cases i <;> norm_num [rowPrior, colPrior, same, Fin.sum_univ_two]
  have h0 := same_law.1
  refine ⟨⟨glue same same, glue_law same_law same_law hc, margXY_glue h0 hc, margYZ_glue h0 hc, ?_⟩, ?_⟩
  · funext x z; fin_cases x <;> fin_cases z <;> norm_num [margXZ, glue, colPrior, same, Fin.sum_univ_two]
  · norm_num [rowPrior, colPrior, same, Fin.sum_univ_two]

/-- **What closes a cycle under conditional independence**: the third law has to be the one that the first two imply. -/
theorem cycle_condIndep_iff {p : X → Y → ℝ} {q : Y → Z → ℝ} {r : X → Z → ℝ} (hp : IsLaw₂ p) (hq : IsLaw₂ q) (h : colPrior p = rowPrior q) :
    (∃ w : X → Y → Z → ℝ, IsLaw₃ w ∧ margXY w = p ∧ margYZ w = q ∧ margXZ w = r ∧ CondIndep w) ↔ r = margXZ (glue p q) := by
  obtain ⟨w₀, hw₀, huniq⟩ := existsUnique_glue hp hq h
  constructor
  · rintro ⟨w, hw, h1, h2, rfl, hc⟩
    rw [glue_unique hw.1 h1 h2 hc]
  · rintro rfl
    exact ⟨glue p q, glue_law hp hq h, margXY_glue hp.1 h, margYZ_glue hq.1 h, rfl, condIndep_glue⟩

end Lenticulum.SharedPriors
