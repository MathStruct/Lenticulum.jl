import Lenticulum.Flattening
import Mathlib.Combinatorics.SimpleGraph.Connectivity.Connected
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Probability.Distributions.Gaussian.Real

/-!
# Linear relations as a hypergraph category

`vault/Gaussian Graphs/Acausal Composition is a Hypergraph Category.md`, §2–§5. A morphism from `X` to `Y` is a linear relation, a `Submodule ℝ (X × Y)`, composed
by `Flattening.compose`.

* `compose_assoc`, `id_compose`, `compose_id`: they form a category. `copy_merge`, `frobenius_left`, `frobenius_right`, `merge_unit`, `copy_comm`: the copying
  structure is a special commutative Frobenius algebra. `snake`, `snake'`: so wires can be bent. `compose_tensor`, `tensor_wire`: the tensor is a functor.
* `spider`: a connected wiring of junctions relates its legs exactly as one junction does.
* `through_fuse`, `through_iff_annihilates`, `copy_add`: the adding structure of currents, its duality with the copying one, and how the two interact.
* `delete_natural_iff`, `copy_natural_iff`, `map_iff`: the relations for which deleting and copying are natural are exactly the linear maps.
* `merge_normalised_iff`: merging two finite distributions gives a distribution only if both are the same point mass. `integral_gaussian_sq_eq_one_iff`: for densities this is
  false. `potential_eq_indicator_iff`: a quadratic potential is not a relation.

The laws are stated as equations between submodules, and there is no instance of a category here. Not stated: the coherence of the tensor (associator, unitors, symmetry), that the
four operations of `X × Y` are those of `X` and `Y` side by side, those of the monoidal unit, and that wirings act as a functor.
-/

open Finset

namespace Lenticulum.Spider

open Flattening

variable {W X Y Z : Type*} [AddCommGroup W] [Module ℝ W] [AddCommGroup X] [Module ℝ X] [AddCommGroup Y] [Module ℝ Y] [AddCommGroup Z] [Module ℝ Z]

/-! ### The category -/

/-- The identity, a wire. -/
def wire (X : Type*) [AddCommGroup X] [Module ℝ X] : Submodule ℝ (X × X) := (LinearMap.id : X →ₗ[ℝ] X).graph

/-- A relation read backwards. -/
def converse (R : Submodule ℝ (X × Y)) : Submodule ℝ (Y × X) := R.comap (LinearEquiv.prodComm ℝ Y X).toLinearMap

/-- Two relations side by side. -/
def tensor (R : Submodule ℝ (W × X)) (S : Submodule ℝ (Y × Z)) : Submodule ℝ ((W × Y) × (X × Z)) :=
  R.comap ((LinearMap.fst ℝ W Y).prodMap (LinearMap.fst ℝ X Z)) ⊓ S.comap ((LinearMap.snd ℝ W Y).prodMap (LinearMap.snd ℝ X Z))

@[simp] theorem mem_wire {x y : X} : (x, y) ∈ wire X ↔ y = x := by rw [wire, LinearMap.mem_graph_iff]; rfl

@[simp] theorem mem_converse {R : Submodule ℝ (X × Y)} {x : X} {y : Y} : (y, x) ∈ converse R ↔ (x, y) ∈ R := Iff.rfl

@[simp] theorem mem_tensor {R : Submodule ℝ (W × X)} {S : Submodule ℝ (Y × Z)} {w : W} {x : X} {y : Y} {z : Z} :
    ((w, y), (x, z)) ∈ tensor R S ↔ (w, x) ∈ R ∧ (y, z) ∈ S := Iff.rfl

theorem compose_assoc (R : Submodule ℝ (W × X)) (S : Submodule ℝ (X × Y)) (T : Submodule ℝ (Y × Z)) : compose (compose R S) T = compose R (compose S T) := by
  ext ⟨w, z⟩
  simp only [mem_compose]
  constructor
  · rintro ⟨y, ⟨x, h1, h2⟩, h3⟩; exact ⟨x, h1, y, h2, h3⟩
  · rintro ⟨x, h1, y, h2, h3⟩; exact ⟨y, ⟨x, h1, h2⟩, h3⟩

theorem id_compose (R : Submodule ℝ (X × Y)) : compose (wire X) R = R := by ext ⟨x, y⟩; simp [mem_compose]

theorem compose_id (R : Submodule ℝ (X × Y)) : compose R (wire Y) = R := by ext ⟨x, y⟩; simp [mem_compose]

/-- **Side by side and one after the other** can be exchanged: the tensor is a functor. -/
theorem compose_tensor {W' Y' : Type*} [AddCommGroup W'] [Module ℝ W'] [AddCommGroup Y'] [Module ℝ Y'] (R : Submodule ℝ (W × X)) (S : Submodule ℝ (Y × Z))
    (R' : Submodule ℝ (X × W')) (S' : Submodule ℝ (Z × Y')) : compose (tensor R S) (tensor R' S') = tensor (compose R R') (compose S S') := by
  ext ⟨⟨w, y⟩, ⟨w', y'⟩⟩
  simp only [mem_compose, Prod.exists, mem_tensor]
  constructor
  · rintro ⟨x, z, ⟨h1, h2⟩, h3, h4⟩; exact ⟨⟨x, h1, h3⟩, z, h2, h4⟩
  · rintro ⟨⟨x, h1, h3⟩, z, h2, h4⟩; exact ⟨x, z, ⟨h1, h2⟩, h3, h4⟩

theorem tensor_wire : tensor (wire X) (wire Y) = wire (X × Y) := by ext ⟨⟨x, y⟩, ⟨x', y'⟩⟩; simp

/-- Reading backwards reverses the order. -/
theorem converse_compose (R : Submodule ℝ (X × Y)) (S : Submodule ℝ (Y × Z)) : converse (compose R S) = compose (converse S) (converse R) := by
  ext ⟨z, x⟩; simp only [mem_converse, mem_compose, and_comm]

/-! ### Copying and merging -/

/-- `δ`, a wire that splits. -/
def copy (X : Type*) [AddCommGroup X] [Module ℝ X] : Submodule ℝ (X × (X × X)) := (LinearMap.id.prod LinearMap.id : X →ₗ[ℝ] X × X).graph

/-- `μ`, two wires that merge: they are equal. -/
def merge (X : Type*) [AddCommGroup X] [Module ℝ X] : Submodule ℝ ((X × X) × X) := converse (copy X)

/-- `ε`, a wire that ends. It constrains nothing. -/
def delete (X : Type*) [AddCommGroup X] [Module ℝ X] : Submodule ℝ (X × PUnit) := ⊤

/-- `η`, a wire that begins: the relation that constrains nothing. -/
def unit (X : Type*) [AddCommGroup X] [Module ℝ X] : Submodule ℝ (PUnit × X) := ⊤

@[simp] theorem mem_copy {x y z : X} : (x, (y, z)) ∈ copy X ↔ y = x ∧ z = x := by rw [copy, LinearMap.mem_graph_iff]; simp

@[simp] theorem mem_merge {x y z : X} : ((y, z), x) ∈ merge X ↔ y = x ∧ z = x := mem_copy

@[simp] theorem mem_delete {x : X} {u : PUnit} : (x, u) ∈ delete X ↔ True := Iff.rfl

@[simp] theorem mem_unit {x : X} {u : PUnit} : (u, x) ∈ unit X ↔ True := Iff.rfl

/-- **Special**: `μ δ = 1`. -/
theorem copy_merge : compose (copy X) (merge X) = wire X := by
  ext ⟨x, y⟩
  simp only [mem_compose, Prod.exists, mem_copy, mem_merge, mem_wire]
  constructor
  · rintro ⟨a, b, ⟨h1, -⟩, h2, -⟩; exact h2.symm.trans h1
  · rintro rfl; exact ⟨y, y, ⟨rfl, rfl⟩, rfl, rfl⟩

/-- The right side of the **Frobenius law**, `δ μ`: all four legs are equal. -/
theorem mem_merge_copy {a b c d : X} : ((a, b), (c, d)) ∈ compose (merge X) (copy X) ↔ b = a ∧ c = a ∧ d = a := by
  simp only [mem_compose, mem_copy, mem_merge]
  constructor
  · rintro ⟨x, ⟨rfl, rfl⟩, rfl, rfl⟩; exact ⟨rfl, rfl, rfl⟩
  · rintro ⟨rfl, rfl, rfl⟩; exact ⟨_, ⟨rfl, rfl⟩, rfl, rfl⟩

/-- Re-bracketing three wires. -/
def assoc (X Y Z : Type*) [AddCommGroup X] [Module ℝ X] [AddCommGroup Y] [Module ℝ Y] [AddCommGroup Z] [Module ℝ Z] : Submodule ℝ ((X × (Y × Z)) × ((X × Y) × Z)) :=
  (LinearEquiv.prodAssoc ℝ X Y Z).symm.toLinearMap.graph

@[simp] theorem mem_assoc {x x' : X} {y y' : Y} {z z' : Z} : ((x, (y, z)), ((x', y'), z')) ∈ assoc X Y Z ↔ (x' = x ∧ y' = y) ∧ z' = z := by
  rw [assoc, LinearMap.mem_graph_iff]
  change ((x', y'), z') = ((x, y), z) ↔ _
  rw [Prod.mk.injEq, Prod.mk.injEq]

/-- `(μ ⊗ 1) (1 ⊗ δ) = δ μ`. -/
theorem frobenius_left : compose (compose (tensor (wire X) (copy X)) (assoc X X X)) (tensor (merge X) (wire X)) = compose (merge X) (copy X) := by
  ext ⟨⟨a, b⟩, ⟨c, d⟩⟩
  rw [mem_merge_copy]
  simp only [mem_compose, Prod.exists, mem_tensor, mem_wire, mem_copy, mem_merge, mem_assoc]
  constructor
  · rintro ⟨x, y, z, ⟨p, q, r, ⟨rfl, rfl, rfl⟩, ⟨rfl, rfl⟩, rfl⟩, ⟨rfl, rfl⟩, rfl⟩; exact ⟨rfl, rfl, rfl⟩
  · rintro ⟨rfl, rfl, rfl⟩; exact ⟨_, _, _, ⟨_, _, _, ⟨rfl, rfl, rfl⟩, ⟨rfl, rfl⟩, rfl⟩, ⟨rfl, rfl⟩, rfl⟩

/-- `(1 ⊗ μ) (δ ⊗ 1) = δ μ`. -/
theorem frobenius_right : compose (compose (tensor (copy X) (wire X)) (converse (assoc X X X))) (tensor (wire X) (merge X)) = compose (merge X) (copy X) := by
  ext ⟨⟨a, b⟩, ⟨c, d⟩⟩
  rw [mem_merge_copy]
  simp only [mem_compose, Prod.exists, mem_tensor, mem_wire, mem_copy, mem_merge, mem_assoc, mem_converse]
  constructor
  · rintro ⟨x, y, z, ⟨p, q, r, ⟨⟨rfl, rfl⟩, rfl⟩, ⟨rfl, rfl⟩, rfl⟩, rfl, rfl, rfl⟩; exact ⟨rfl, rfl, rfl⟩
  · rintro ⟨rfl, rfl, rfl⟩; exact ⟨_, _, _, ⟨_, _, _, ⟨⟨rfl, rfl⟩, rfl⟩, ⟨rfl, rfl⟩, rfl⟩, rfl, rfl, rfl⟩

/-- The unit: merging with a wire that constrains nothing changes nothing. -/
theorem merge_unit (x y : X) : (∃ z, (PUnit.unit, z) ∈ unit X ∧ ((x, z), y) ∈ merge X) ↔ (x, y) ∈ wire X := by simp [eq_comm]

/-- The unit on the other side. -/
theorem unit_merge (x y : X) : (∃ z, (PUnit.unit, z) ∈ unit X ∧ ((z, x), y) ∈ merge X) ↔ (x, y) ∈ wire X := by simp [eq_comm]

/-- The counit, on both sides: copying a wire and ending one copy changes nothing. -/
theorem copy_delete (x y : X) : ((∃ z, (x, (y, z)) ∈ copy X ∧ (z, PUnit.unit) ∈ delete X) ↔ (x, y) ∈ wire X) ∧
    ((∃ z, (x, (z, y)) ∈ copy X ∧ (z, PUnit.unit) ∈ delete X) ↔ (x, y) ∈ wire X) := by simp

/-- Merging is commutative and associative. -/
theorem merge_comm {x y z : X} : ((x, y), z) ∈ merge X ↔ ((y, x), z) ∈ merge X := by rw [mem_merge, mem_merge, and_comm]

theorem merge_assoc : compose (compose (assoc X X X) (tensor (merge X) (wire X))) (merge X) = compose (tensor (wire X) (merge X)) (merge X) := by
  ext ⟨⟨a, ⟨b, c⟩⟩, d⟩
  simp only [mem_compose, Prod.exists, mem_tensor, mem_wire, mem_merge, mem_assoc]
  constructor
  · rintro ⟨x, y, ⟨p, q, r, ⟨⟨rfl, rfl⟩, rfl⟩, ⟨rfl, rfl⟩, rfl⟩, rfl, rfl⟩; exact ⟨_, _, ⟨rfl, rfl, rfl⟩, rfl, rfl⟩
  · rintro ⟨x, y, ⟨rfl, rfl, rfl⟩, rfl, rfl⟩; exact ⟨_, _, ⟨_, _, _, ⟨⟨rfl, rfl⟩, rfl⟩, ⟨rfl, rfl⟩, rfl⟩, rfl, rfl⟩

/-- Copying is commutative and associative. -/
theorem copy_comm {x y z : X} : (x, (y, z)) ∈ copy X ↔ (x, (z, y)) ∈ copy X := by rw [mem_copy, mem_copy, and_comm]

theorem copy_assoc : compose (compose (copy X) (tensor (wire X) (copy X))) (assoc X X X) = compose (copy X) (tensor (copy X) (wire X)) := by
  ext ⟨a, ⟨⟨b, c⟩, d⟩⟩
  simp only [mem_compose, Prod.exists, mem_tensor, mem_wire, mem_copy, mem_assoc]
  constructor
  · rintro ⟨x, y, z, ⟨p, q, ⟨rfl, rfl⟩, rfl, rfl, rfl⟩, ⟨rfl, rfl⟩, rfl⟩; exact ⟨_, _, ⟨rfl, rfl⟩, ⟨rfl, rfl⟩, rfl⟩
  · rintro ⟨p, q, ⟨rfl, rfl⟩, ⟨rfl, rfl⟩, rfl⟩; exact ⟨_, _, _, ⟨_, _, ⟨rfl, rfl⟩, rfl, rfl, rfl⟩, ⟨rfl, rfl⟩, rfl⟩

/-- A bent wire, `δ η`. -/
def cup (X : Type*) [AddCommGroup X] [Module ℝ X] : Submodule ℝ (PUnit × (X × X)) := compose (unit X) (copy X)

@[simp] theorem mem_cup {u : PUnit} {x y : X} : (u, (x, y)) ∈ cup X ↔ y = x := by
  rw [cup, mem_compose]
  simp only [mem_unit, mem_copy, true_and]
  constructor
  · rintro ⟨z, rfl, rfl⟩; rfl
  · rintro rfl; exact ⟨_, rfl, rfl⟩

/-- **A wire bent twice is straight.** -/
theorem snake (x y : X) : (∃ a b c, (x = a ∧ (PUnit.unit, (b, c)) ∈ cup X) ∧ (PUnit.unit, (a, b)) ∈ cup X ∧ y = c) ↔ (x, y) ∈ wire X := by
  simp only [mem_cup, mem_wire]
  constructor
  · rintro ⟨a, b, c, ⟨rfl, rfl⟩, rfl, rfl⟩; rfl
  · rintro rfl; exact ⟨_, _, _, ⟨rfl, rfl⟩, rfl, rfl⟩

/-- The same with the bend on the other side. -/
theorem snake' (x y : X) : (∃ a b c, (x = c ∧ (PUnit.unit, (a, b)) ∈ cup X) ∧ (PUnit.unit, (b, c)) ∈ cup X ∧ y = a) ↔ (x, y) ∈ wire X := by
  simp only [mem_cup, mem_wire]
  constructor
  · rintro ⟨a, b, c, ⟨rfl, rfl⟩, rfl, rfl⟩; rfl
  · rintro rfl; exact ⟨_, _, _, ⟨rfl, rfl⟩, rfl, rfl⟩

/-! ### The spider theorem -/

/-- What a wiring of junctions `N` with the internal wires of `G` says about its legs `L`: all ends of a wire carry the same value. -/
def wiring {N L : Type*} (G : SimpleGraph N) (leg : L → N) : Set (L → X) := {f | ∃ g : N → X, (∀ a b, G.Adj a b → g a = g b) ∧ ∀ l, f l = g (leg l)}

omit [AddCommGroup X] [Module ℝ X] in
/-- **The spider theorem** for relations: a connected wiring is one junction, whatever is inside. -/
theorem spider {N L : Type*} {G : SimpleGraph N} (hG : G.Connected) (leg : L → N) : wiring G leg = {f : L → X | ∃ x, ∀ l, f l = x} := by
  ext f
  constructor
  · rintro ⟨g, hg, hf⟩
    obtain ⟨a⟩ := hG.nonempty
    refine ⟨g a, fun l => (hf l).trans ?_⟩
    obtain ⟨p⟩ := hG.preconnected (leg l) a
    generalize leg l = b at p
    induction p with
    | nil => rfl
    | cons h _ ih => exact (hg _ _ h).trans ih
  · rintro ⟨x, hx⟩; exact ⟨fun _ => x, fun _ _ _ => rfl, hx⟩

/-! ### Through variables -/

omit [Module ℝ X] in
/-- **Two nodes at which currents sum to zero, joined by a wire, are one such node.** The wire carries `c` out of one and into the other. -/
theorem through_fuse {L M : Type*} [Fintype L] [Fintype M] (i : L → X) (j : M → X) : (∃ c, ∑ l, i l + c = 0 ∧ ∑ m, j m - c = 0) ↔ ∑ l, i l + ∑ m, j m = 0 := by
  constructor
  · rintro ⟨c, h1, h2⟩; rw [sub_eq_zero.1 h2]; exact h1
  · intro h; exact ⟨∑ m, j m, h, sub_self _⟩

/-- **The adding node is the dual of the copying one**: the currents sum to zero exactly if they do no work against every common potential. -/
theorem through_iff_annihilates {L : Type*} [Fintype L] (i : L → ℝ) : ∑ l, i l = 0 ↔ ∀ v : L → ℝ, (∃ x, ∀ l, v l = x) → ∑ l, v l * i l = 0 := by
  constructor
  · rintro h v ⟨x, hx⟩; simp only [hx, ← mul_sum, h, mul_zero]
  · intro h; simpa using h (fun _ => 1) ⟨1, fun _ => rfl⟩

/-- Two wires that add. -/
def add (X : Type*) [AddCommGroup X] [Module ℝ X] : Submodule ℝ ((X × X) × X) := (LinearMap.fst ℝ X X + LinearMap.snd ℝ X X).graph

@[simp] theorem mem_add {x y z : X} : ((x, y), z) ∈ add X ↔ z = x + y := by rw [add, LinearMap.mem_graph_iff]; rfl

/-- **How the two structures interact**: adding and then copying is copying both and adding crosswise. -/
theorem copy_add {a b c d : X} : ((a, b), (c, d)) ∈ compose (add X) (copy X) ↔
    ∃ a₁ a₂ b₁ b₂, (a, (a₁, a₂)) ∈ copy X ∧ (b, (b₁, b₂)) ∈ copy X ∧ ((a₁, b₁), c) ∈ add X ∧ ((a₂, b₂), d) ∈ add X := by
  simp only [mem_compose, mem_copy, mem_add]
  constructor
  · rintro ⟨x, rfl, rfl, rfl⟩; exact ⟨a, a, b, b, ⟨rfl, rfl⟩, ⟨rfl, rfl⟩, rfl, rfl⟩
  · rintro ⟨a₁, a₂, b₁, b₂, ⟨rfl, rfl⟩, ⟨rfl, rfl⟩, rfl, rfl⟩; exact ⟨_, rfl, rfl, rfl⟩

/-! ### Directed and acausal -/

/-- **Deleting is natural** exactly for the total relations: every input has an output. -/
theorem delete_natural_iff (R : Submodule ℝ (X × Y)) : compose R (delete Y) = delete X ↔ ∀ x, ∃ y, (x, y) ∈ R := by
  constructor
  · intro h x
    have h1 : (x, PUnit.unit) ∈ compose R (delete Y) := by rw [h]; trivial
    obtain ⟨y, hy, -⟩ := (mem_compose _ _ _ _).1 h1
    exact ⟨y, hy⟩
  · intro h
    ext ⟨x, u⟩
    simp only [mem_compose, mem_delete, and_true, iff_true]
    exact h x

/-- **Copying is natural** exactly for the relations with at most one output. -/
theorem copy_natural_iff (R : Submodule ℝ (X × Y)) : compose R (copy Y) = compose (copy X) (tensor R R) ↔ ∀ x y y', (x, y) ∈ R → (x, y') ∈ R → y = y' := by
  constructor
  · intro h x y y' h1 h2
    have h3 : (x, (y, y')) ∈ compose (copy X) (tensor R R) := (mem_compose _ _ _ _).2 ⟨(x, x), by simp, by simp [h1, h2]⟩
    rw [← h, mem_compose] at h3
    obtain ⟨z, -, h4⟩ := h3
    rw [mem_copy] at h4
    exact h4.1.trans h4.2.symm
  · intro h
    ext ⟨x, ⟨y, y'⟩⟩
    simp only [mem_compose, Prod.exists, mem_copy, mem_tensor]
    constructor
    · rintro ⟨z, h1, rfl, rfl⟩; exact ⟨x, x, ⟨rfl, rfl⟩, h1, h1⟩
    · rintro ⟨a, b, ⟨rfl, rfl⟩, h1, h2⟩; exact ⟨y, h1, rfl, (h _ _ _ h1 h2).symm⟩

/-- **The directed part of the acausal category**: both are natural exactly for the graphs of linear maps. -/
theorem map_iff (R : Submodule ℝ (X × Y)) : (compose R (delete Y) = delete X ∧ compose R (copy Y) = compose (copy X) (tensor R R)) ↔ ∃ f : X →ₗ[ℝ] Y, R = f.graph := by
  rw [delete_natural_iff, copy_natural_iff]
  constructor
  · rintro ⟨h1, h2⟩
    choose f hf using h1
    refine ⟨{ toFun := f, map_add' := fun x y => h2 _ _ _ (hf _) (R.add_mem (hf x) (hf y)), map_smul' := fun c x => h2 _ _ _ (hf _) (R.smul_mem c (hf x)) }, ?_⟩
    ext ⟨x, y⟩
    rw [LinearMap.mem_graph_iff]
    exact ⟨fun h => h2 _ _ _ h (hf x), fun h => by have h' : y = f x := h; rw [h']; exact hf x⟩
  · rintro ⟨f, rfl⟩
    simp only [LinearMap.mem_graph_iff]
    exact ⟨fun x => ⟨f x, rfl⟩, fun x y y' h h' => h.trans h'.symm⟩

/-- **Merging leaves the normalised world**: the product of two finite distributions has the total mass `1` only if both are the same point mass. -/
theorem merge_normalised_iff {κ : Type*} [Fintype κ] [DecidableEq κ] {p q : κ → ℝ} (hp : ∀ k, 0 ≤ p k) (hq : ∀ k, 0 ≤ q k) (hp1 : ∑ k, p k = 1) (hq1 : ∑ k, q k = 1) :
    ∑ k, p k * q k = 1 ↔ ∃ j, p = Pi.single j 1 ∧ q = Pi.single j 1 := by
  have point : ∀ r : κ → ℝ, (∀ k, 0 ≤ r k) → ∑ k, r k = 1 → ∀ j, r j = 1 → r = Pi.single j 1 := fun r hr hr1 j hj => by
    have h1 : ∑ k ∈ univ.erase j, r k = 0 := by have := add_sum_erase univ r (mem_univ j); linarith
    rw [sum_eq_zero_iff_of_nonneg fun k _ => hr k] at h1
    funext k
    by_cases hk : k = j
    · subst hk; simp [hj]
    · rw [Pi.single_eq_of_ne hk]; exact h1 k (mem_erase.2 ⟨hk, mem_univ k⟩)
  constructor
  · intro h
    have hle : ∀ k, q k ≤ 1 := fun k => hq1 ▸ single_le_sum (fun j _ => hq j) (mem_univ k)
    have hle' : ∀ k, p k ≤ 1 := fun k => hp1 ▸ single_le_sum (fun j _ => hp j) (mem_univ k)
    have h1 : ∑ k, p k * (1 - q k) = 0 := by simp only [mul_sub, mul_one, sum_sub_distrib, hp1, h, sub_self]
    rw [sum_eq_zero_iff_of_nonneg fun k _ => mul_nonneg (hp k) (sub_nonneg.2 (hle k))] at h1
    obtain ⟨j, hj⟩ : ∃ j, p j ≠ 0 := by
      by_contra hc
      push Not at hc
      simp [hc] at hp1
    have hqj : q j = 1 := by have := (mul_eq_zero.1 (h1 j (mem_univ j))).resolve_left hj; linarith
    have hq' := point q hq hq1 j hqj
    refine ⟨j, point p hp hp1 j ?_, hq'⟩
    simpa [hq', Pi.single_apply] using h
  · rintro ⟨j, rfl, rfl⟩; simp [Pi.single_apply]

open MeasureTheory ProbabilityTheory in
/-- **For densities the product can be normalised by accident**: two equal centred Gaussians have a product with the integral `1 / √(4πv)`. -/
theorem integral_gaussian_sq {v : NNReal} (hv : v ≠ 0) : ∫ x, gaussianPDFReal 0 v x * gaussianPDFReal 0 v x = (Real.sqrt (4 * Real.pi * v))⁻¹ := by
  have hv' : (0 : ℝ) < v := by exact_mod_cast pos_iff_ne_zero.2 hv
  have h : ∀ x, gaussianPDFReal 0 v x * gaussianPDFReal 0 v x = (2 * Real.pi * v)⁻¹ * Real.exp (-(v : ℝ)⁻¹ * x ^ 2) := fun x => by
    rw [gaussianPDFReal, mul_mul_mul_comm, ← Real.exp_add, ← mul_inv, Real.mul_self_sqrt (by positivity)]
    congr 2; field_simp; ring
  simp only [h]
  rw [integral_const_mul, integral_gaussian, div_inv_eq_mul]
  have hp := Real.pi_pos
  have h1 : Real.sqrt (4 * Real.pi * v) = 2 * Real.sqrt (Real.pi * v) := by
    rw [show 4 * Real.pi * v = 2 ^ 2 * (Real.pi * v) by ring, Real.sqrt_mul (by positivity), Real.sqrt_sq (by norm_num)]
  have h2 : Real.sqrt (Real.pi * v) * Real.sqrt (Real.pi * v) = Real.pi * v := Real.mul_self_sqrt (by positivity)
  have h3 : 0 < Real.sqrt (Real.pi * v) := Real.sqrt_pos.2 (by positivity)
  rw [h1, eq_comm, inv_eq_iff_eq_inv, eq_comm]
  field_simp
  nlinarith

open MeasureTheory ProbabilityTheory in
/-- It is one exactly for `v = 1 / (4π)`. So `merge_normalised_iff` does not hold for densities. -/
theorem integral_gaussian_sq_eq_one_iff {v : NNReal} (hv : v ≠ 0) : ∫ x, gaussianPDFReal 0 v x * gaussianPDFReal 0 v x = 1 ↔ (v : ℝ) = 1 / (4 * Real.pi) := by
  have := Real.pi_pos
  rw [integral_gaussian_sq hv, inv_eq_one, Real.sqrt_eq_one, eq_div_iff (by positivity), mul_comm]

/-- **A finite quadratic potential is a relation only if it says nothing.** `exp (-q)` is the indicator of a set only for `q = 0` and the whole space. So a singular precision is
not a linear relation, and no quadratic gives the constraint `x₁ = x₂`. -/
theorem potential_eq_indicator_iff {E : Type*} (q : E → ℝ) (R : Set E) : (∀ x, Real.exp (-q x) = R.indicator 1 x) ↔ (∀ x, q x = 0) ∧ R = Set.univ := by
  constructor
  · intro h
    have hR : ∀ x, x ∈ R := fun x => by
      by_contra hx
      have := h x
      rw [Set.indicator_of_notMem hx] at this
      exact (Real.exp_pos _).ne' this
    refine ⟨fun x => ?_, Set.eq_univ_of_forall hR⟩
    have := h x
    rw [Set.indicator_of_mem (hR x), Pi.one_apply, Real.exp_eq_one_iff] at this
    linarith
  · rintro ⟨h, rfl⟩ x; simp [h x]

/-- **No proper belief is a unit** for the addition of precisions, and merging a belief with itself doubles the precision: `b ⊗ b` is not a copy of `b`. -/
theorem no_proper_unit {n : Type*} [Finite n] [Nonempty n] {P : Matrix n n ℝ} (hP : P.PosDef) (Q : Matrix n n ℝ) : P + Q ≠ Q ∧ P + P ≠ P := by
  have h : P ≠ 0 := by
    rintro rfl
    obtain ⟨i⟩ := ‹Nonempty n›
    simpa using hP.diag_pos (i := i)
  exact ⟨fun h1 => h (add_eq_right.1 h1), fun h1 => h (add_eq_left.1 h1)⟩

end Lenticulum.Spider
