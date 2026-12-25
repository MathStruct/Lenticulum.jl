import Mathlib.Algebra.MvPolynomial.CommRing
import Mathlib.Algebra.MvPolynomial.Funext
import Mathlib.Algebra.Polynomial.Roots
import Mathlib.Analysis.Real.Cardinality
import Mathlib.Analysis.Real.Sqrt
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas

/-!
# What flattening a chain of relations costs

`vault/Foundations/Depth in Implicit Learning.md` §3, §4 and `vault/Parked/Families/Algebraic/Composition is Elimination.md`. Flattening a chain eliminates its
intermediate variables.

* `compose`, `mem_compose`: the composite of linear relations is linear. `compose_top`: its dimension is not bounded by the one of the intermediate
  variable. `finrank_range_comp_le`: the rank of composed linear maps is.
* `powerChain_iff`: `L` factors `y = x ^ d` in a chain give `z = x ^ (d ^ L)`. `degree_of_graph`, `flat_degree`: every nonzero polynomial that vanishes on this composite has a
  total degree of at least `d ^ L`. `flat_degree_attained`: that degree is enough. `folded_squares`: other chains need less.
* `projection_hyperbola`, `projection_square`: composites of polynomial relations that no polynomial relation describes.
-/

open MvPolynomial Module

namespace Lenticulum.Flattening

/-! ### Linear relations -/

section Linear

variable {X Y Z : Type*} [AddCommGroup X] [Module ℝ X] [AddCommGroup Y] [Module ℝ Y] [AddCommGroup Z] [Module ℝ Z]

/-- The composite of two linear relations, with the intermediate variable eliminated. -/
def compose (R : Submodule ℝ (X × Y)) (S : Submodule ℝ (Y × Z)) : Submodule ℝ (X × Z) where
  carrier := {p | ∃ y, (p.1, y) ∈ R ∧ (y, p.2) ∈ S}
  zero_mem' := ⟨0, R.zero_mem, S.zero_mem⟩
  add_mem' := by
    rintro p q ⟨y, h1, h2⟩ ⟨y', h1', h2'⟩
    exact ⟨y + y', R.add_mem h1 h1', S.add_mem h2 h2'⟩
  smul_mem' := by
    rintro r p ⟨y, h1, h2⟩
    exact ⟨r • y, R.smul_mem r h1, S.smul_mem r h2⟩

/-- **Linear relations are closed under composition**, without a closure and without a cost. -/
theorem mem_compose (R : Submodule ℝ (X × Y)) (S : Submodule ℝ (Y × Z)) (x : X) (z : Z) : (x, z) ∈ compose R S ↔ ∃ y, (x, y) ∈ R ∧ (y, z) ∈ S := Iff.rfl

/-- Two relations without any constraint compose to the relation without constraint, however small the intermediate space is. -/
theorem compose_top : compose (⊤ : Submodule ℝ (X × Y)) (⊤ : Submodule ℝ (Y × Z)) = ⊤ :=
  eq_top_iff.2 fun _ _ => ⟨0, trivial, trivial⟩

/-- **A bottleneck restricts composed maps**: the rank of the composite is at most the dimension of the intermediate variable. -/
theorem finrank_range_comp_le [FiniteDimensional ℝ Y] (A : X →ₗ[ℝ] Y) (B : Y →ₗ[ℝ] Z) : finrank ℝ (LinearMap.range (B ∘ₗ A)) ≤ finrank ℝ Y :=
  (Submodule.finrank_mono (LinearMap.range_comp_le_range A B)).trans (LinearMap.finrank_range_le B)

end Linear

/-! ### The degree of a flattened chain -/

/-- A chain of `L` factors `s (i + 1) = s i ^ d`, with its intermediate variables eliminated. -/
def PowerChain (d L : ℕ) (x z : ℝ) : Prop := ∃ s : ℕ → ℝ, s 0 = x ∧ s L = z ∧ ∀ i < L, s (i + 1) = s i ^ d

theorem powerChain_iff (d L : ℕ) (x z : ℝ) : PowerChain d L x z ↔ z = x ^ d ^ L := by
  constructor
  · rintro ⟨s, h0, hL, h⟩
    have h1 : ∀ i ≤ L, s i = x ^ d ^ i := fun i => by
      induction i with
      | zero => intro _; simpa using h0
      | succ i ih => intro hi; rw [h i hi, ih (Nat.le_of_succ_le hi), ← pow_mul, pow_succ]
    rw [← hL, h1 L le_rfl]
  · rintro rfl
    exact ⟨fun i => x ^ d ^ i, by simp, rfl, fun i _ => by simp only [← pow_mul, pow_succ]⟩

/-- A polynomial that vanishes on the graph of `x ^ D` has a total degree of at least `D`. -/
theorem degree_of_graph {D : ℕ} {P : MvPolynomial (Fin 2) ℝ} (hP : P ≠ 0) (h : ∀ x : ℝ, eval ![x, x ^ D] P = 0) : D ≤ P.totalDegree := by
  by_contra hlt
  rw [not_le] at hlt
  let Q : Polynomial ℝ := aeval ![Polynomial.X, Polynomial.X ^ D] P
  have hQ : Q = 0 := by
    refine Polynomial.funext fun x => ?_
    have h1 : Polynomial.eval x Q = eval ![x, x ^ D] P := by
      have h2 := congrArg (fun φ : MvPolynomial (Fin 2) ℝ →ₐ[ℝ] ℝ => φ P)
        (MvPolynomial.algHom_ext (f := (Polynomial.aeval x).comp (aeval ![Polynomial.X, Polynomial.X ^ D])) (g := aeval ![x, x ^ D]) fun i => by
          fin_cases i <;> simp)
      simpa [Q, Polynomial.coe_aeval_eq_eval, MvPolynomial.coe_aeval_eq_eval] using h2
    rw [h1, h, Polynomial.eval_zero]
  obtain ⟨m, hm⟩ := MvPolynomial.support_nonempty.2 hP
  have hdeg : ∀ k ∈ P.support, k 0 < D := fun k hk => by
    have h1 := le_totalDegree hk
    rw [Finsupp.sum_fintype _ _ fun _ => rfl, Fin.sum_univ_two] at h1
    omega
  have hsum : Q = ∑ k ∈ P.support, Polynomial.monomial (k 0 + D * k 1) (P.coeff k) := by
    simp only [Q]
    rw [aeval_def, eval₂_eq']
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Fin.prod_univ_two, ← Polynomial.C_mul_X_pow_eq_monomial]
    simp [pow_add, pow_mul]
  have h1 : Q.coeff (m 0 + D * m 1) = P.coeff m := by
    rw [hsum, Polynomial.finsetSum_coeff]
    simp only [Polynomial.coeff_monomial]
    rw [Finset.sum_eq_single m]
    · simp
    · intro k hk hkm
      refine Finsupp.single_eq_of_ne' fun e => hkm ?_
      have hk0 := hdeg k hk
      have hm0 := hdeg m hm
      have e0 : k 0 = m 0 := by
        have := congrArg (· % D) e
        simpa [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hk0, Nat.mod_eq_of_lt hm0] using this
      have e1 : k 1 = m 1 := by
        rw [e0] at e
        exact Nat.eq_of_mul_eq_mul_left (by omega) (Nat.add_left_cancel e)
      ext i
      fin_cases i
      · exact e0
      · exact e1
    · intro h; exact absurd hm h
  rw [hQ, Polynomial.coeff_zero] at h1
  exact (MvPolynomial.mem_support_iff.1 hm) h1.symm

/-- **For this chain the flat relation needs a degree that is exponential in the depth.** It is no bound for all chains, see `folded_squares`. -/
theorem flat_degree {d L : ℕ} {P : MvPolynomial (Fin 2) ℝ} (hP : P ≠ 0) (h : ∀ x z, PowerChain d L x z → eval ![x, z] P = 0) : d ^ L ≤ P.totalDegree :=
  degree_of_graph hP fun x => h x _ ((powerChain_iff d L x _).2 rfl)

/-- That degree is enough: one polynomial of degree `d ^ L` describes the composite. -/
theorem flat_degree_attained {d : ℕ} (hd : 1 ≤ d) (L : ℕ) :
    ∃ P : MvPolynomial (Fin 2) ℝ, P.totalDegree = d ^ L ∧ ∀ x z, PowerChain d L x z ↔ eval ![x, z] P = 0 := by
  have h0 : ∀ x z, PowerChain d L x z ↔ eval ![x, z] (X 1 - X 0 ^ d ^ L : MvPolynomial (Fin 2) ℝ) = 0 := fun x z => by
    rw [powerChain_iff]; simp [sub_eq_zero]
  refine ⟨X 1 - X 0 ^ d ^ L, le_antisymm ?_ (flat_degree ?_ fun x z h => (h0 x z).1 h), h0⟩
  · refine (totalDegree_sub _ _).trans (max_le ?_ ?_)
    · rw [totalDegree_X]; exact Nat.one_le_pow _ _ hd
    · exact (totalDegree_pow _ _).trans (by rw [totalDegree_X, mul_one])
  · intro h
    have h1 := congrArg (eval ![(0 : ℝ), 1]) h
    have hne : d ^ L ≠ 0 := Nat.one_le_iff_ne_zero.1 (Nat.one_le_pow _ _ hd)
    have h2 : (1 : ℝ) - 0 ^ d ^ L = 0 := by simpa using h1
    rw [zero_pow hne, sub_zero] at h2
    exact one_ne_zero h2

/-- Two factors of degree 2 whose composite has degree 2 and not 4: `y = x ^ 2` and `y = z ^ 2` give `x ^ 2 = z ^ 2`. -/
theorem folded_squares : (∀ x z : ℝ, (∃ y, y = x ^ 2 ∧ y = z ^ 2) ↔ eval ![x, z] (X 0 ^ 2 - X 1 ^ 2 : MvPolynomial (Fin 2) ℝ) = 0) ∧
    (X 0 ^ 2 - X 1 ^ 2 : MvPolynomial (Fin 2) ℝ).totalDegree ≤ 2 := by
  refine ⟨fun x z => ?_, ?_⟩
  · simp [sub_eq_zero]
  · refine (totalDegree_sub _ _).trans (max_le ?_ ?_) <;> exact (totalDegree_pow _ _).trans (by rw [totalDegree_X])

/-! ### Composites that are not polynomial relations -/

/-- A set that contains a half line and is not the whole line is not the zero set of any family of polynomials. -/
theorem not_zeroSet {A : Set ℝ} (hA : Set.Ioi 0 ⊆ A) {a : ℝ} (ha : a ∉ A) (F : Set (Polynomial ℝ)) : A ≠ {x | ∀ p ∈ F, p.eval x = 0} := by
  rintro rfl
  refine ha fun p hp => ?_
  have h : p = 0 := Polynomial.eq_zero_of_infinite_isRoot p ((Set.infinite_of_not_bddAbove (not_bddAbove_Ioi (0 : ℝ))).mono fun x hx => hA hx p hp)
  rw [h, Polynomial.eval_zero]

/-- **The hyperbola**: eliminating `y` from `x y = 1` gives the line without `0`, which no polynomials describe. -/
theorem projection_hyperbola : {x : ℝ | ∃ y, x * y = 1} = {0}ᶜ ∧ ∀ F : Set (Polynomial ℝ), {x : ℝ | ∃ y, x * y = 1} ≠ {x | ∀ p ∈ F, p.eval x = 0} := by
  have h : {x : ℝ | ∃ y, x * y = 1} = {0}ᶜ := by
    ext x
    exact ⟨fun ⟨y, hy⟩ (h0 : x = 0) => by simp [h0] at hy, fun hx => ⟨x⁻¹, mul_inv_cancel₀ hx⟩⟩
  refine ⟨h, fun F => ?_⟩
  rw [h]
  exact not_zeroSet (fun x hx => ne_of_gt hx) (a := 0) (by simp) F

/-- **An inequality appears**: eliminating `y` from `x = y ^ 2` gives a half line. -/
theorem projection_square : {x : ℝ | ∃ y, x = y ^ 2} = Set.Ici 0 ∧ ∀ F : Set (Polynomial ℝ), {x : ℝ | ∃ y, x = y ^ 2} ≠ {x | ∀ p ∈ F, p.eval x = 0} := by
  have h : {x : ℝ | ∃ y, x = y ^ 2} = Set.Ici 0 := by
    ext x
    exact ⟨fun ⟨y, hy⟩ => by rw [hy]; exact sq_nonneg y, fun hx => ⟨√x, (Real.sq_sqrt hx).symm⟩⟩
  refine ⟨h, fun F => ?_⟩
  rw [h]
  exact not_zeroSet (fun x (hx : 0 < x) => hx.le) (a := -1) (by norm_num) F

end Lenticulum.Flattening
