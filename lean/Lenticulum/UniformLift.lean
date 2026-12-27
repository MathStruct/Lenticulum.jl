import Mathlib.Algebra.BigOperators.Field
import Mathlib.Data.Fintype.Prod
import Mathlib.Basic.Real.Basic
import Mathlib.Data.ZMod.Basic
import Mathlib.Tactic

/-!
# Lifting finite relations to stochastic matrices

`vault/Research Questions/RQ-014 From Relations to Statistical Games.md`. A relation is total if every input has an answer. A lift gives every total relation a stochastic matrix that
is positive exactly on the relation.

* `no_functorial_lift`: no lift of all total relations respects composition. Sets with two elements suffice. `no_lift_maps_affine`: nor is there one for a class that contains all maps
  and all total affine relations.
* `uniform`: all answers of an input get the same mass. `uniform_comp_of_counts`: a sufficient condition for it to respect one composition. `uniform_map_comp`: if the first relation is a map.
  `uniform_tensor`: side by side always.
* `uniform_affine_comp`: on finite abelian groups with affine relations it is a functor. `uniform_not_comp`: constant numbers of answers do not suffice.
-/

open Finset

namespace Lenticulum.UniformLift

/-- Composition of relations. -/
def comp {X Y Z : Type*} (R : X → Y → Prop) (S : Y → Z → Prop) (x : X) (z : Z) : Prop := ∃ y, R x y ∧ S y z

/-- Every input has an answer. -/
def Total {X Y : Type*} (R : X → Y → Prop) : Prop := ∀ x, ∃ y, R x y

/-! ### No lift for all relations -/

/-- A functorial choice of stochastic matrices with the right support, for the total relations of a class `C`. -/
structure Lift (C : ∀ X Y : Type, (X → Y → Prop) → Prop) where
  /-- the matrix of a relation -/
  mat : ∀ {X Y : Type} [Fintype X] [Fintype Y], (X → Y → Prop) → X → Y → ℝ
  sum_one : ∀ {X Y : Type} [Fintype X] [Fintype Y] {R : X → Y → Prop}, C X Y R → Total R → ∀ x, ∑ y, mat R x y = 1
  pos : ∀ {X Y : Type} [Fintype X] [Fintype Y] {R : X → Y → Prop}, C X Y R → Total R → ∀ {x y}, R x y → 0 < mat R x y
  zero : ∀ {X Y : Type} [Fintype X] [Fintype Y] {R : X → Y → Prop}, C X Y R → Total R → ∀ {x y}, ¬R x y → mat R x y = 0
  map_comp : ∀ {X Y W : Type} [Fintype X] [Fintype Y] [Fintype W] {R : X → Y → Prop} {S : Y → W → Prop}, C X Y R → C Y W S → C X W (comp R S) →
    Total R → Total S → ∀ x w, mat (comp R S) x w = ∑ y, mat R x y * mat S y w

/-- The matrix of a map is forced. -/
theorem Lift.mat_map {C : ∀ X Y : Type, (X → Y → Prop) → Prop} (F : Lift C) {X Y : Type} [Fintype X] [Fintype Y] [DecidableEq Y] (f : X → Y) (h : C X Y fun x y => y = f x)
    (x : X) (y : Y) : F.mat (fun x y => y = f x) x y = if y = f x then 1 else 0 := by
  have ht : Total fun x y => y = f x := fun x => ⟨f x, rfl⟩
  split_ifs with hy
  · subst hy
    rw [← F.sum_one h ht x]
    exact (sum_eq_single _ (fun b _ hb => F.zero h ht hb) fun hc => absurd (mem_univ _) hc).symm
  · exact F.zero h ht hy

/-- **There is none for all total relations.** A point that reaches `true` and `false` must give both the mass `1/2`, because of the swap. Then let `false` reach only itself and
`true` reach both. -/
theorem no_functorial_lift : IsEmpty (Lift fun _ _ _ => True) := by
  refine ⟨fun F => ?_⟩
  let R : Unit → Bool → Prop := fun _ _ => True
  let T : Bool → Bool → Prop := fun a b => a = true ∨ b = false
  have hR : Total R := fun _ => ⟨true, trivial⟩
  have hT : Total T := fun _ => ⟨false, Or.inr rfl⟩
  have e1 : comp R (fun a b => b = !a) = R := by ext u b; simp only [comp, R, true_and, iff_true]; exact ⟨!b, by simp⟩
  have e2 : comp R T = R := by ext u b; simp only [comp, R, T, true_and, iff_true]; exact ⟨true, Or.inl rfl⟩
  have t1 : F.mat T false true = 0 := F.zero trivial hT (by simp [T])
  have t2 : F.mat T false false = 1 := by have := F.sum_one trivial hT false; rw [Fintype.sum_bool, t1, zero_add] at this; exact this
  have t3 : 0 < F.mat T true false := F.pos trivial hT (by simp [T])
  have c1 := F.map_comp trivial trivial trivial hR (fun a => ⟨!a, rfl⟩ : Total fun a b : Bool => b = !a) () true
  have c2 := F.map_comp trivial trivial trivial hR hT () false
  rw [e1, Fintype.sum_bool, F.mat_map _ trivial, F.mat_map _ trivial] at c1
  rw [e2, Fintype.sum_bool, t2] at c2
  have p := F.pos trivial hR (x := ()) (y := true) trivial
  simp at c1
  nlinarith [mul_pos p t3]

/-- **No class contains all maps and all total affine relations.** Already the two relations "a point reaches everything" on `ℤ/3` and `ℤ/2` are too many: the shift forces equal masses on
`ℤ/3`, the swap forces them on `ℤ/2`, and a map with fibres of one and two elements takes one to the other. -/
theorem no_lift_maps_affine {C : ∀ X Y : Type, (X → Y → Prop) → Prop} (hmap : ∀ (X Y : Type) (f : X → Y), C X Y fun x y => y = f x)
    (h3 : C Unit (ZMod 3) fun _ _ => True) (h2 : C Unit (ZMod 2) fun _ _ => True) : IsEmpty (Lift C) := by
  refine ⟨fun F => ?_⟩
  let A : Unit → ZMod 3 → Prop := fun _ _ => True
  let B : Unit → ZMod 2 → Prop := fun _ _ => True
  let g : ZMod 3 → ZMod 2 := fun a => if a = 0 then 0 else 1
  have hA : Total A := fun _ => ⟨0, trivial⟩
  have hB : Total B := fun _ => ⟨0, trivial⟩
  have e1 : comp A (fun a b => b = a + 1) = A := by ext u b; simp only [comp, A, true_and, iff_true]; exact ⟨b - 1, by simp⟩
  have e2 : comp B (fun a b => b = a + 1) = B := by ext u b; simp only [comp, B, true_and, iff_true]; exact ⟨b - 1, by simp⟩
  have e3 : comp A (fun a b => b = g a) = B := by ext u b; simp only [comp, A, B, true_and, iff_true]; revert b; decide
  have u3 : (univ : Finset (ZMod 3)) = {0, 1, 2} := by decide
  have u2 : (univ : Finset (ZMod 2)) = {0, 1} := by decide
  have c1 : ∀ w, F.mat A () w = ∑ a, F.mat A () a * F.mat (fun a b => b = a + 1) a w := fun w =>
    (congrArg (fun R => F.mat R () w) e1).symm.trans (F.map_comp h3 (hmap _ _ fun a : ZMod 3 => a + 1) (by rw [e1]; exact h3) hA (fun a => ⟨a + 1, rfl⟩) () w)
  have c2 : ∀ w, F.mat B () w = ∑ a, F.mat B () a * F.mat (fun a b => b = a + 1) a w := fun w =>
    (congrArg (fun R => F.mat R () w) e2).symm.trans (F.map_comp h2 (hmap _ _ fun a : ZMod 2 => a + 1) (by rw [e2]; exact h2) hB (fun a => ⟨a + 1, rfl⟩) () w)
  have c3 : ∀ w, F.mat B () w = ∑ a, F.mat A () a * F.mat (fun a b => b = g a) a w := fun w =>
    (congrArg (fun R => F.mat R () w) e3).symm.trans (F.map_comp h3 (hmap _ _ g) (by rw [e3]; exact h2) hA (fun a => ⟨g a, rfl⟩) () w)
  simp only [F.mat_map _ (hmap _ _ _), mul_ite, mul_one, mul_zero] at c1
  simp only [F.mat_map _ (hmap _ _ _), mul_ite, mul_one, mul_zero] at c2
  simp only [F.mat_map _ (hmap _ _ _), mul_ite, mul_one, mul_zero] at c3
  have s : ∀ {n : ℕ} [NeZero n] (φ : ZMod n → ℝ) (w : ZMod n), (∑ a, if w = a + 1 then φ a else 0) = φ (w - 1) := fun φ w => by
    rw [sum_eq_single (w - 1) (fun b _ hb => ite_eq_right fun h => absurd (by rw [h]; simp) hb) fun hc => absurd (mem_univ _) hc, ite_eq_left (by simp)]
  have a1 := (c1 1).trans (s _ 1)
  have a2 := (c1 2).trans (s _ 2)
  have b1 := (c2 1).trans (s _ 1)
  have g0 := c3 0
  have g1 := c3 1
  rw [u3, sum_insert (by decide), sum_insert (by decide), sum_singleton] at g0 g1
  rw [show (1 : ZMod 3) - 1 = 0 by decide] at a1
  rw [show (2 : ZMod 3) - 1 = 1 by decide] at a2
  rw [show (1 : ZMod 2) - 1 = 0 by decide] at b1
  rw [ite_eq_left (by decide), ite_eq_right (by decide), ite_eq_right (by decide)] at g0
  rw [ite_eq_right (by decide), ite_eq_left (by decide), ite_eq_left (by decide)] at g1
  have p := F.pos h3 hA (x := ()) (y := 0) trivial
  linarith

/-! ### The uniform choice -/

section Uniform

variable {X Y Z X' Y' : Type*} [Fintype Y] [Fintype Z] [Fintype Y'] [DecidableEq Y] [DecidableEq Z]

/-- The answers of an input. -/
def answers (R : X → Y → Prop) [∀ x y, Decidable (R x y)] (x : X) : Finset Y := univ.filter (R x)

/-- Every answer gets the same mass. -/
noncomputable def uniform (R : X → Y → Prop) [∀ x y, Decidable (R x y)] (x : X) (y : Y) : ℝ := if R x y then ((answers R x).card : ℝ)⁻¹ else 0

variable {R : X → Y → Prop} {S : Y → Z → Prop} [∀ x y, Decidable (R x y)] [∀ y z, Decidable (S y z)] [∀ x z, Decidable (comp R S x z)]

omit [DecidableEq Y] in
theorem uniform_sum (h : Total R) (x : X) : ∑ y, uniform R x y = 1 := by
  obtain ⟨y, hy⟩ := h x
  have hc : ((answers R x).card : ℝ) ≠ 0 := by exact_mod_cast (card_pos.2 ⟨y, by simp [answers, hy]⟩).ne'
  simp only [uniform]
  rw [← sum_filter, sum_const, nsmul_eq_mul]
  exact mul_inv_cancel₀ hc

omit [DecidableEq Y] [DecidableEq Z] in
/-- **A condition under which the uniform choice respects a composition** at the input `x`: every `y` that `x` reaches has the same number `c` of answers, and every `z` that `x` reaches is reached
through the same number `n` of them. -/
theorem uniform_comp_of_counts (hR : Total R) (hS : Total S) {x : X} {c n : ℕ} (hc : ∀ y, R x y → (answers S y).card = c)
    (hn : ∀ z, comp R S x z → (univ.filter fun y => R x y ∧ S y z).card = n) (z : Z) : uniform (comp R S) x z = ∑ y, uniform R x y * uniform S y z := by
  have h1 : ∀ z, ∑ y, uniform R x y * uniform S y z = ((univ.filter fun y => R x y ∧ S y z).card : ℝ) * (((answers R x).card : ℝ)⁻¹ * (c : ℝ)⁻¹) := fun z => by
    rw [← nsmul_eq_mul, ← sum_const, sum_filter]
    refine sum_congr rfl fun y _ => ?_
    by_cases hy : R x y <;> by_cases hz : S y z <;> simp [uniform, hy, hz, hc]
  have h2 : ∀ z, ∑ y, uniform R x y * uniform S y z = if comp R S x z then (n : ℝ) * (((answers R x).card : ℝ)⁻¹ * (c : ℝ)⁻¹) else 0 := fun z => by
    rw [h1]
    split_ifs with hz
    · rw [hn z hz]
    · rw [filter_eq_empty_iff.2 fun y _ hy => hz ⟨y, hy⟩]; simp
  have h3 : ∑ z, ∑ y, uniform R x y * uniform S y z = 1 := by
    rw [sum_comm]
    simp only [← mul_sum, uniform_sum hS, mul_one, uniform_sum hR]
  have h4 : ((answers (comp R S) x).card : ℝ) * ((n : ℝ) * (((answers R x).card : ℝ)⁻¹ * (c : ℝ)⁻¹)) = 1 := by
    rw [← h3]; simp only [h2]; rw [← sum_filter, sum_const, nsmul_eq_mul]; rfl
  rw [h2, uniform]
  split_ifs
  · exact inv_eq_of_mul_eq_one_right h4
  · rfl

omit [DecidableEq Z] in
/-- **After a map** it always does. -/
theorem uniform_map_comp (f : X → Y) [∀ x z, Decidable (comp (fun x y => y = f x) S x z)] (hS : Total S) (x : X) (z : Z) :
    uniform (comp (fun x y => y = f x) S) x z = ∑ y, uniform (fun x y => y = f x) x y * uniform S y z := by
  refine uniform_comp_of_counts (R := fun x y => y = f x) (c := (answers S (f x)).card) (n := 1) (fun x => ⟨f x, rfl⟩) hS (fun y hy => by rw [hy]) (fun z hz => ?_) z
  obtain ⟨y, rfl, hy⟩ := hz
  rw [card_eq_one]
  exact ⟨f x, by ext y; simp only [mem_filter, mem_univ, true_and, mem_singleton]; exact ⟨fun h => h.1, fun h => ⟨h, h ▸ hy⟩⟩⟩

omit [DecidableEq Y] in
/-- **Side by side** it always does. -/
theorem uniform_tensor {R' : X' → Y' → Prop} [∀ x y, Decidable (R' x y)] (x : X) (x' : X') (y : Y) (y' : Y') :
    uniform (fun (a : X × X') (b : Y × Y') => R a.1 b.1 ∧ R' a.2 b.2) (x, x') (y, y') = uniform R x y * uniform R' x' y' := by
  have h : answers (fun (a : X × X') (b : Y × Y') => R a.1 b.1 ∧ R' a.2 b.2) (x, x') = answers R x ×ˢ answers R' x' := by ext ⟨b, b'⟩; simp [answers]
  by_cases h1 : R x y <;> by_cases h2 : R' x' y' <;> simp [uniform, h, h1, h2, mul_comm]

end Uniform

/-! ### Affine relations -/

/-- Closed under `p - q + r`. A nonempty set with this property is a coset of a subgroup. -/
def Affine {X Y : Type*} [AddCommGroup X] [AddCommGroup Y] (R : X → Y → Prop) : Prop :=
  ∀ {x x' x'' y y' y''}, R x y → R x' y' → R x'' y'' → R (x - x' + x'') (y - y' + y'')

section AffineRel

variable {X Y Z : Type*} [AddCommGroup X] [AddCommGroup Y] [AddCommGroup Z]

/-- The relation of `no_lift_maps_affine` that reaches everything is affine. -/
theorem affine_true : Affine fun (_ : X) (_ : Y) => True := fun _ _ _ => trivial

theorem affine_eq : Affine fun x y : X => y = x := by rintro _ _ _ _ _ _ rfl rfl rfl; rfl

theorem Affine.comp {R : X → Y → Prop} {S : Y → Z → Prop} (hR : Affine R) (hS : Affine S) : Affine (comp R S) := by
  rintro _ _ _ _ _ _ ⟨a, h1, h2⟩ ⟨b, h3, h4⟩ ⟨c, h5, h6⟩
  exact ⟨_, hR h1 h3 h5, hS h2 h4 h6⟩

/-- **On finite abelian groups with total affine relations the uniform choice is a functor.** -/
theorem uniform_affine_comp [Fintype Y] [Fintype Z] {R : X → Y → Prop} {S : Y → Z → Prop} [∀ x y, Decidable (R x y)] [∀ y z, Decidable (S y z)]
    [∀ x z, Decidable (UniformLift.comp R S x z)] (hR : Affine R) (hS : Affine S) (tR : Total R) (tS : Total S) (x : X) (z : Z) :
    uniform (UniformLift.comp R S) x z = ∑ y, uniform R x y * uniform S y z := by
  obtain ⟨y₀, hy₀⟩ := tR x
  obtain ⟨z₀, hz₀⟩ := tS y₀
  -- a translation does not raise a count, hence both directions give equality
  have le1 : ∀ y y', (answers S y).card ≤ (answers S y').card := fun y y' => by
    obtain ⟨a, ha⟩ := tS y
    obtain ⟨a', ha'⟩ := tS y'
    refine card_le_card_of_injOn (fun z => z - a + a') (fun z hz => ?_) fun z _ z' _ h => by simpa using h
    have h := hS (by simpa [answers] using hz : S y z) ha ha'
    simpa [answers] using h
  have le2 : ∀ z z', UniformLift.comp R S x z → UniformLift.comp R S x z' → (univ.filter fun y => R x y ∧ S y z).card ≤ (univ.filter fun y => R x y ∧ S y z').card := by
    rintro z z' ⟨a, h1, h2⟩ ⟨a', h3, h4⟩
    refine card_le_card_of_injOn (fun y => y - a + a') (fun y hy => ?_) fun y _ y' _ h => by simpa using h
    have hy' : R x y ∧ S y z := by simpa using hy
    have g1 := hR hy'.1 h1 h3
    have g2 := hS hy'.2 h2 h4
    simpa using ⟨by simpa using g1, by simpa using g2⟩
  exact uniform_comp_of_counts tR tS (c := (answers S y₀).card) (n := (univ.filter fun y => R x y ∧ S y z₀).card) (fun y _ => le_antisymm (le1 _ _) (le1 _ _))
    (fun z hz => le_antisymm (le2 _ _ hz ⟨y₀, hy₀, hz₀⟩) (le2 _ _ ⟨y₀, hy₀, hz₀⟩ hz)) z

end AffineRel

/-! ### Constant numbers of answers do not suffice -/

/-- On three elements in a circle: stay or go one step on. -/
def stay (x y : ZMod 3) : Prop := y = x ∨ y = x + 1

instance : ∀ x y, Decidable (stay x y) := fun _ _ => inferInstanceAs (Decidable (_ ∨ _))

instance : ∀ x z, Decidable (comp stay stay x z) := fun x z => inferInstanceAs (Decidable (∃ y : ZMod 3, stay x y ∧ stay y z))

/-- Every input has two answers and every answer two inputs, but two steps reach `x + 1` in two ways and the others in one. -/
theorem uniform_not_comp : (∀ x, (answers stay x).card = 2) ∧ (∀ y, (univ.filter fun x => stay x y).card = 2) ∧
    uniform (comp stay stay) 0 1 ≠ ∑ y, uniform stay 0 y * uniform stay y 1 := by
  refine ⟨by decide, by decide, ?_⟩
  have h2 : ∀ x, (answers stay x).card = 2 := by decide
  have h3 : (answers (comp stay stay) 0).card = 3 := by decide
  have a : comp stay stay 0 1 := by decide
  have hs : (univ : Finset (ZMod 3)) = {0, 1, 2} := by decide
  have d1 : stay 0 0 := by decide
  have d2 : stay 0 1 := by decide
  have d3 : stay 1 1 := by decide
  have d4 : ¬stay 0 2 := by decide
  rw [hs, sum_insert (by decide), sum_insert (by decide), sum_singleton]
  simp only [uniform, h2, h3, a, d1, d2, d3, d4, ite_true, ite_false]
  norm_num

end Lenticulum.UniformLift
