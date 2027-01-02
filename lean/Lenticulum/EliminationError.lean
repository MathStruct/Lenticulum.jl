import Lenticulum.BetheTreeFixed
import Lenticulum.BeliefPropagation

/-!
# The error of approximations in elimination

Vault note: `Errors of Approximate Elimination`. Finite discrete factor graphs with potentials `> 0`, and for the merging of Gaussian components finite measures.
Two approximations are kept apart: a loop is cut, and a message is replaced by a simpler one.

* `tilt_sub_le`, `tilt_attained`: weights that agree up to factors in `[m, M]` have normalised laws that differ on every event by at most
  `(√M - √m) / (√M + √m)`, and this is the best constant.
* **Loops.** `cutScope`, `cutPotential`: some factors are replaced by the product of the messages that they send. `cut_error_le`: what this costs, for any positive
  messages. `fixedPoint_error_le`: if the other factors form a forest and the messages are a fixed point of belief propagation, the variable beliefs are the exact
  marginals of the cut graph (`varBeliefOf_eq_cut`), so their error has the same bound.
* `truncated_error_le`, `abs_prod_sub_truncated_le`: the loop corrections up to order `k`, that is the expansion over sets of at most `k` cut factors.
* **Merging.** `Approx.bounds`, `merged_marginal_error_le`: any order of elimination on any graph, each message changed by a factor in `[exp (-ε), exp ε]`.
  `merge_error_le`, `merge_chain_marginal`: messages that are measures and change by at most `δ` on every event; what counts is `δ` times the largest value of the rest
  of the graph, divided by the evidence.
* **Local consistency says nothing about accuracy.** `triangle_converges_to_wrong`: flooding converges from every start, the belief is `1 / 92`, the marginal more than
  `2 / 5`. `three_factors_wrong`: with three factors on two variables a fixed point can have a belief below `ε` where the marginal is above `1 - ε`.
  `consistent_without_joint`: locally consistent beliefs that no joint law has. `prune_amplified`: the same for a small local error of a merge.
-/

namespace Lenticulum.EliminationError

open Finset Function BeliefPropagation

/-! ### Two weights with a bounded ratio -/

section Tilt

theorem ratio_core {a b a' b' m M : ℝ} (hm : 0 < m) (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : 0 < a + b)
    (ha1 : m * a ≤ a') (ha2 : a' ≤ M * a) (hb1 : m * b ≤ b') (hM : m ≤ M) :
    a' / (a' + b') - a / (a + b) ≤ (√M - √m) / (√M + √m) := by
  have hM0 : 0 < M := hm.trans_le hM
  have ha0 : 0 ≤ a' := (mul_nonneg hm.le ha).trans ha1
  have hb0 : 0 ≤ b' := (mul_nonneg hm.le hb).trans hb1
  have hs : 0 < √m := Real.sqrt_pos.2 hm
  have hr : 0 < √M := Real.sqrt_pos.2 hM0
  have hs2 : √m ^ 2 = m := Real.sq_sqrt hm.le
  have hr2 : √M ^ 2 = M := Real.sq_sqrt hM0.le
  have h0 : 0 < m * (a + b) := mul_pos hm hab
  have hD' : 0 < a' + b' := by nlinarith
  have hD : 0 < M * a + m * b := by nlinarith [mul_le_mul_of_nonneg_right hM ha]
  have h1 : a' / (a' + b') ≤ M * a / (M * a + m * b) := by
    rw [div_le_div_iff₀ hD' hD]
    nlinarith [mul_le_mul ha2 hb1 (mul_nonneg hm.le hb) (mul_nonneg hM0.le ha)]
  have h2 : M * a / (M * a + m * b) - a / (a + b) ≤ (√M - √m) / (√M + √m) := by
    rw [div_sub_div _ _ hD.ne' hab.ne', div_le_div_iff₀ (mul_pos hD hab) (add_pos hr hs)]
    have h3 : √m ≤ √M := Real.sqrt_le_sqrt hM
    generalize √m = s at *
    generalize √M = r at *
    subst hs2 hr2
    nlinarith [mul_nonneg (sub_nonneg.2 h3) (sq_nonneg (r * a - s * b))]
  linarith

variable {Ω : Type*} [Fintype Ω]

/-- The mass of the event `A` under the normalised weight `w`. -/
noncomputable def prob (w : Ω → ℝ) (A : Finset Ω) : ℝ := (∑ x ∈ A, w x) / ∑ x, w x

/-- **Two weights with a ratio in `[m, M]`.** Their normalised laws differ on every event by at most `(√M - √m) / (√M + √m)`, which is `tanh (D / 4)` for
`D = log (M / m)`. -/
theorem tilt_sub_le [DecidableEq Ω] {w w' : Ω → ℝ} {m M : ℝ} (hm : 0 < m) (hw : ∀ x, 0 ≤ w x) (hZ : 0 < ∑ x, w x) (h1 : ∀ x, m * w x ≤ w' x)
    (h2 : ∀ x, w' x ≤ M * w x) (A : Finset Ω) : |prob w' A - prob w A| ≤ (√M - √m) / (√M + √m) := by
  have hM : m ≤ M := by
    have h3 := sum_le_sum fun x (_ : x ∈ univ) => (h1 x).trans (h2 x)
    rw [← mul_sum, ← mul_sum] at h3
    exact le_of_mul_le_mul_right h3 hZ
  have key : ∀ B : Finset Ω, prob w' B - prob w B ≤ (√M - √m) / (√M + √m) := fun B => by
    have e : ∀ u : Ω → ℝ, ∑ x, u x = ∑ x ∈ B, u x + ∑ x ∈ Bᶜ, u x := fun u => (sum_add_sum_compl B u).symm
    rw [prob, prob, e w, e w']
    refine ratio_core hm (sum_nonneg fun x _ => hw x) (sum_nonneg fun x _ => hw x) (e w ▸ hZ) ?_ ?_ ?_ hM
    · rw [mul_sum]; exact sum_le_sum fun x _ => h1 x
    · rw [mul_sum]; exact sum_le_sum fun x _ => h2 x
    · rw [mul_sum]; exact sum_le_sum fun x _ => h1 x
  have hZ' : 0 < ∑ x, w' x := (mul_pos hm hZ).trans_le (by rw [mul_sum]; exact sum_le_sum fun x _ => h1 x)
  have hc : ∀ u : Ω → ℝ, 0 < ∑ x, u x → prob u Aᶜ = 1 - prob u A := fun u hu => by
    rw [prob, prob, eq_sub_iff_add_eq, ← add_div, add_comm, sum_add_sum_compl, div_self hu.ne']
  have h4 := key Aᶜ
  rw [hc w hZ, hc w' hZ'] at h4
  exact abs_le.2 ⟨by linarith, key A⟩

/-- The bound is attained, by two points. -/
theorem tilt_attained {m M : ℝ} (hm : 0 < m) (hM : m ≤ M) :
    prob ![M * √m, m * √M] {0} - prob ![√m, √M] {0} = (√M - √m) / (√M + √m) := by
  have hs : 0 < √m := Real.sqrt_pos.2 hm
  have hr : 0 < √M := Real.sqrt_pos.2 (hm.trans_le hM)
  have hs2 : m = √m ^ 2 := (Real.sq_sqrt hm.le).symm
  have hr2 : M = √M ^ 2 := (Real.sq_sqrt (hm.trans_le hM).le).symm
  simp only [prob, sum_singleton, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
  generalize √m = s at *
  generalize √M = r at *
  subst hs2 hr2
  field_simp
  ring

/-- **A truncated correction.** The exact weight is `w R`, and the correction uses `T` in place of `R`, within `τ`. `T` may be negative at some points. -/
theorem truncated_error_le [DecidableEq Ω] {w R T : Ω → ℝ} {τ : ℝ} (hw : ∀ x, 0 ≤ w x) (hR : ∀ x, 0 ≤ R x) (hZ : 0 < ∑ x, w x * R x)
    (hD : 0 < ∑ x, w x * T x) (hτ : ∀ x, |R x - T x| ≤ τ) (A : Finset Ω) :
    |prob (fun x => w x * R x) A - prob (fun x => w x * T x) A| ≤ τ * (∑ x, w x) / ∑ x, w x * T x := by
  set Z := ∑ x, w x * R x
  set D := ∑ x, w x * T x
  have e : ∀ u : Ω → ℝ, ∑ x, u x = ∑ x ∈ A, u x + ∑ x ∈ Aᶜ, u x := fun u => (sum_add_sum_compl A u).symm
  set p := prob (fun x => w x * R x) A with hp
  have hN : ∑ x ∈ A, w x * R x = p * Z := by rw [hp, prob, div_mul_cancel₀ _ hZ.ne']
  have hp0 : 0 ≤ p := div_nonneg (sum_nonneg fun x _ => mul_nonneg (hw x) (hR x)) hZ.le
  have hp1 : p ≤ 1 := by
    refine div_le_one_of_le₀ ?_ hZ.le
    exact sum_le_sum_of_subset_of_nonneg (subset_univ _) fun x _ _ => mul_nonneg (hw x) (hR x)
  have hd : ∀ B : Finset Ω, |∑ x ∈ B, w x * R x - ∑ x ∈ B, w x * T x| ≤ τ * ∑ x ∈ B, w x := fun B => by
    rw [← sum_sub_distrib, mul_sum]
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun x _ => ?_)
    rw [← mul_sub, abs_mul, abs_of_nonneg (hw x), mul_comm]
    exact mul_le_mul_of_nonneg_right (hτ x) (hw x)
  have hA := abs_le.1 (hd A)
  have hAc := abs_le.1 (hd Aᶜ)
  have hZe : Z = ∑ x ∈ A, w x * R x + ∑ x ∈ Aᶜ, w x * R x := e _
  have hDe : D = ∑ x ∈ A, w x * T x + ∑ x ∈ Aᶜ, w x * T x := e _
  have hWe := e w
  have hwA : 0 ≤ τ * ∑ x ∈ A, w x := (abs_nonneg _).trans (hd A)
  have hwAc : 0 ≤ τ * ∑ x ∈ Aᶜ, w x := (abs_nonneg _).trans (hd Aᶜ)
  have hsplit : p - prob (fun x => w x * T x) A =
      ((1 - p) * (∑ x ∈ A, w x * R x - ∑ x ∈ A, w x * T x) - p * (∑ x ∈ Aᶜ, w x * R x - ∑ x ∈ Aᶜ, w x * T x)) / D := by
    rw [prob, eq_div_iff hD.ne', sub_mul, div_mul_cancel₀ _ hD.ne']
    linear_combination p * hDe - p * hZe - hN
  rw [hsplit, abs_div, abs_of_pos hD]
  refine div_le_div_of_nonneg_right ?_ hD.le
  rw [hWe, mul_add, abs_le]
  constructor <;> nlinarith [mul_nonneg hp0 hwA, mul_nonneg hp0 hwAc, mul_nonneg (sub_nonneg.2 hp1) hwA, mul_nonneg (sub_nonneg.2 hp1) hwAc]

/-- The expansion of `∏ (1 + r f)` over the sets of at most `k` factors: `k = 0` leaves the cut graph as it is. At a
fixed point, with the other factors a forest, its marginals of the variables are the beliefs (`varBeliefOf_eq_cut`). -/
noncomputable def truncated {F : Type*} (C : Finset F) (k : ℕ) (r : F → ℝ) : ℝ := ∑ S ∈ C.powerset with #S ≤ k, ∏ f ∈ S, r f

/-- What the truncation leaves out. -/
theorem abs_prod_sub_truncated_le {F : Type*} (C : Finset F) (k : ℕ) {r ρ : F → ℝ} (h : ∀ f ∈ C, |r f| ≤ ρ f) :
    |∏ f ∈ C, (1 + r f) - truncated C k r| ≤ ∑ S ∈ C.powerset with ¬#S ≤ k, ∏ f ∈ S, ρ f := by
  rw [prod_one_add, truncated, ← sum_filter_add_sum_filter_not C.powerset fun S => #S ≤ k, add_sub_cancel_left]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun S hS => ?_)
  rw [abs_prod]
  exact prod_le_prod₀ (fun f _ => abs_nonneg _) fun f hf => h f (mem_powerset.1 (mem_filter.1 hS).1 hf)

end Tilt

/-! ### Cutting loops -/

section Cut

variable {F V : Type*} [Fintype F] [Fintype V] [DecidableEq F] [DecidableEq V]
  {X : V → Type*} [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)]

/-- The factors of the cut graph: those outside `C`, and one factor on a single variable for each edge of a factor in `C`. -/
abbrev CutFactor (s : F → Finset V) (C : Finset F) : Type _ := {f // f ∉ C} ⊕ Σ f : {f // f ∈ C}, s f

omit [DecidableEq V] in
theorem prod_split (C : Finset F) (g : F → ℝ) : ∏ f, g f = (∏ f : {f // f ∈ C}, g f) * ∏ f : {f // f ∉ C}, g f := by
  convert (Fintype.prod_subtype_mul_prod_subtype (fun f => f ∈ C) g).symm

/-- The original factor. -/
def origin (s : F → Finset V) (C : Finset F) : CutFactor s C → F
  | .inl f => f
  | .inr e => e.1

/-- The scopes of the cut graph. -/
def cutScope (s : F → Finset V) (C : Finset F) : CutFactor s C → Finset V
  | .inl f => s f
  | .inr e => {e.2.1}

/-- The potentials of the cut graph: a factor `f ∈ C` is replaced by the messages `u f v`. -/
def cutPotential (s : F → Finset V) (C : Finset F) (ψ : ∀ f, (∀ v : s f, X v) → ℝ) (u : F → ∀ v, X v → ℝ) :
    ∀ f, (∀ v : cutScope s C f, X v) → ℝ
  | .inl f => ψ f
  | .inr e => fun a => u e.1 e.2 (a ⟨e.2, mem_singleton_self _⟩)

omit [Fintype V] [DecidableEq V] [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)] in
/-- The weight of the cut graph. -/
theorem weight_cut (s : F → Finset V) (C : Finset F) (ψ : ∀ f, (∀ v : s f, X v) → ℝ) (u : F → ∀ v, X v → ℝ) (x : ∀ v, X v) :
    weight (cutScope s C) (cutPotential s C ψ u) x =
      (∏ f : {f // f ∉ C}, ψ f ((s f).restrict x)) * ∏ f : {f // f ∈ C}, ∏ v : s f, u f v (x v) := by
  rw [weight, Fintype.prod_sum_type, Fintype.prod_sigma]
  rfl

omit [Fintype V] [DecidableEq V] [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)] in
theorem weight_split (s : F → Finset V) (C : Finset F) (ψ : ∀ f, (∀ v : s f, X v) → ℝ) (x : ∀ v, X v) :
    weight s ψ x = (∏ f : {f // f ∉ C}, ψ f ((s f).restrict x)) * ∏ f : {f // f ∈ C}, ψ f ((s f).restrict x) := by
  rw [weight, mul_comm, prod_split C]

variable {s : F → Finset V} {ψ : ∀ f, (∀ v : s f, X v) → ℝ} {C : Finset F} {u : F → ∀ v, X v → ℝ}

omit [Fintype F] [Fintype V] [DecidableEq F] [DecidableEq V] [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)] in
theorem cutPotential_pos (hψ : ∀ f a, 0 < ψ f a) (hu : ∀ f ∈ C, ∀ v ∈ s f, ∀ t, 0 < u f v t) :
    ∀ f a, 0 < cutPotential s C ψ u f a
  | .inl f, a => hψ f a
  | .inr e, _ => hu e.1 e.1.2 e.2 e.2.2 _

omit [∀ v, DecidableEq (X v)] in
/-- **The error of cutting loops**, for any positive messages `u`: a fixed point is not needed. If each potential in `C` agrees with the product of the messages that replace
it up to factors in `[m f, M f]`, every event has nearly the same probability in the cut graph. -/
theorem cut_error_le [∀ v, Nonempty (X v)] [DecidableEq (∀ v, X v)] (hψ : ∀ f a, 0 < ψ f a) (hu : ∀ f ∈ C, ∀ v ∈ s f, ∀ t, 0 < u f v t) {m M : F → ℝ}
    (hm : ∀ f ∈ C, 0 < m f) (h1 : ∀ f ∈ C, ∀ a : ∀ v : s f, X v, m f * ∏ v : s f, u f v (a v) ≤ ψ f a)
    (h2 : ∀ f ∈ C, ∀ a : ∀ v : s f, X v, ψ f a ≤ M f * ∏ v : s f, u f v (a v)) (A : Finset (∀ v, X v)) :
    |prob (weight s ψ) A - prob (weight (cutScope s C) (cutPotential s C ψ u)) A| ≤
      (√(∏ f ∈ C, M f) - √(∏ f ∈ C, m f)) / (√(∏ f ∈ C, M f) + √(∏ f ∈ C, m f)) := by
  have hw : ∀ x, 0 < weight (cutScope s C) (cutPotential s C ψ u) x := fun x => prod_pos fun f _ => cutPotential_pos hψ hu f _
  have hP : ∀ f : {f // f ∈ C}, ∀ x : ∀ v, X v, 0 < ∏ v : s f, u f v (x v) := fun f x => prod_pos fun v _ => hu f f.2 v v.2 _
  have hN : ∀ x : ∀ v, X v, 0 ≤ ∏ f : {f // f ∉ C}, ψ f ((s f).restrict x) := fun x => prod_nonneg fun f _ => (hψ _ _).le
  have hsub : ∀ g : F → ℝ, ∏ f ∈ C, g f = ∏ f : {f // f ∈ C}, g f := fun g => (prod_coe_sort C g).symm
  refine tilt_sub_le (prod_pos hm) (fun x => (hw x).le) (sum_pos (fun x _ => hw x) univ_nonempty) (fun x => ?_) (fun x => ?_) A
  · rw [weight_cut, weight_split s C, hsub, mul_left_comm, ← prod_mul_distrib]
    refine mul_le_mul_of_nonneg_left (prod_le_prod₀ (fun f _ => mul_nonneg (hm f f.2).le (hP f x).le) fun f _ => ?_) (hN x)
    exact h1 f f.2 _
  · rw [weight_cut, weight_split s C, hsub, mul_left_comm, ← prod_mul_distrib]
    refine mul_le_mul_of_nonneg_left (prod_le_prod₀ (fun f _ => (hψ _ _).le) fun f _ => ?_) (hN x)
    exact h2 f f.2 _

/-! ### At a fixed point the beliefs are the marginals of the cut graph -/

omit [Fintype F] [Fintype V] [DecidableEq F] [DecidableEq V] in
theorem unary_neighbour {e : Σ f : {f // f ∈ C}, s f} {w : CutFactor s C ⊕ V} (h : (factorGraph (cutScope s C)).Adj (.inl (.inr e)) w) :
    w = .inr e.2.1 := by
  rcases w with w | w
  · exact h.elim
  · exact congrArg _ (mem_singleton.1 h)

omit [Fintype F] [Fintype V] [DecidableEq F] in
/-- Factors on a single variable close no loop: if the factors outside `C` form a forest, so does the cut graph. -/
theorem isAcyclic_cut (h : (factorGraph fun f : {f // f ∉ C} => s f).IsAcyclic) : (factorGraph (cutScope s C)).IsAcyclic := by
  classical
  intro a c hc
  let S : Set (CutFactor s C ⊕ V) := {w | ∀ e, w ≠ .inl (.inr e)}
  have hS : ∀ w ∈ c.support, w ∈ S := by
    rintro w hw e rfl
    have hc' := hc.rotate hw
    refine hc'.snd_ne_penultimate ?_
    rw [unary_neighbour ((c.rotate _ hw).adj_snd hc'.not_nil), unary_neighbour ((c.rotate _ hw).adj_penultimate hc'.not_nil).symm]
  let φ : (factorGraph (cutScope s C)).induce S →g factorGraph fun f : {f // f ∉ C} => s f :=
    { toFun := fun w => match w with
        | ⟨.inl (.inl f), _⟩ => .inl f
        | ⟨.inl (.inr e), hw⟩ => (hw e rfl).elim
        | ⟨.inr v, _⟩ => .inr v
      map_rel' := by
        rintro ⟨(f | e) | v, hv⟩ ⟨(g | e') | w, hw⟩ hh
        · exact hh.elim
        · exact (hw e' rfl).elim
        · exact hh
        · exact (hv e rfl).elim
        · exact (hv e rfl).elim
        · exact (hv e rfl).elim
        · exact hh
        · exact (hw e' rfl).elim
        · exact hh.elim }
  have hφ : Injective φ := by
    rintro ⟨(f | e) | v, hv⟩ ⟨(g | e') | w, hw⟩ hh
    · exact Subtype.ext (congrArg (fun f => Sum.inl (Sum.inl f)) (Sum.inl_injective hh))
    · exact (hw e' rfl).elim
    · exact (Sum.inl_ne_inr hh).elim
    · exact (hv e rfl).elim
    · exact (hv e rfl).elim
    · exact (hv e rfl).elim
    · exact (Sum.inr_ne_inl hh).elim
    · exact (hw e' rfl).elim
    · exact Subtype.ext (congrArg Sum.inr (Sum.inr_injective hh))
  have hac := h.comap φ hφ
  refine hac (c.induce S hS) ?_
  have hm : ((c.induce S hS).map (SimpleGraph.Embedding.induce S).toHom).IsCycle := by rw [SimpleGraph.Walk.map_induce]; exact hc
  exact (SimpleGraph.Walk.isCycle_map_iff_of_injective (SimpleGraph.Embedding.induce (G := factorGraph (cutScope s C)) S).injective).1 hm

omit [Fintype V] in
/-- A product over the factors at `v` is the same in both graphs. -/
theorem prod_cut (h : F → ℝ) (P : F → Prop) [DecidablePred P] (v : V) :
    ∏ g with v ∈ cutScope s C g ∧ P (origin s C g), h (origin s C g) = ∏ g with v ∈ s g ∧ P g, h g := by
  rw [prod_filter, prod_filter, Fintype.prod_sum_type, Fintype.prod_sigma, mul_comm, prod_split C]
  congr 1
  refine prod_congr rfl fun f _ => ?_
  by_cases hv : v ∈ s f
  · rw [prod_eq_single (⟨v, hv⟩ : s f)]
    · simp [cutScope, origin, hv]
    · intro w _ hw
      rw [ite_eq_right]
      rintro ⟨h1, -⟩
      exact hw (Subtype.ext (mem_singleton.1 h1).symm)
    · intro h; exact (h (mem_univ _)).elim
  · rw [ite_eq_right fun h => hv h.1]
    refine prod_eq_one fun w _ => ite_eq_right ?_
    rintro ⟨h1, -⟩
    exact hv (mem_singleton.1 h1 ▸ w.2)

variable {toVar toFac : F → ∀ v, X v → ℝ}

omit [Fintype V] in
/-- The same messages are a fixed point on the cut graph. -/
theorem isFixedPoint_cut (h : IsFixedPoint s ψ toVar toFac) :
    IsFixedPoint (cutScope s C) (cutPotential s C ψ toVar) (fun g => toVar (origin s C g)) fun g => toFac (origin s C g) := by
  have hsub : ∀ g, ∀ v ∈ cutScope s C g, v ∈ s (origin s C g) := by
    rintro (f | e) v hv
    · exact hv
    · exact mem_singleton.1 hv ▸ e.2.2
  refine ⟨fun g v hv => h.toVar_pos _ v (hsub g v hv), fun g v hv => h.toFac_pos _ v (hsub g v hv), fun g v hv => ?_, ?_⟩
  · obtain ⟨c, hc⟩ := h.toFac_eq _ v (hsub g v hv)
    refine ⟨c, fun t => ?_⟩
    rw [hc t, ← prod_cut (C := C) (fun g => toVar g v t) (fun g' => g' ≠ origin s C g) v]
    congr 1
    refine prod_congr (filter_congr fun g' _ => and_congr_right fun hg' => ?_) fun _ _ => rfl
    refine not_congr ⟨fun e => ?_, fun e => e ▸ rfl⟩
    rcases g with f | ⟨f, w⟩ <;> rcases g' with f' | ⟨f', w'⟩
    · exact congrArg Sum.inl (Subtype.ext e)
    · exact (f.2 ((show f'.1 = f.1 from e) ▸ f'.2)).elim
    · exact (f'.2 ((show f'.1 = f.1 from e) ▸ f.2)).elim
    · obtain rfl : f' = f := Subtype.ext e
      have : w' = w := Subtype.ext ((mem_singleton.1 hg').symm.trans (mem_singleton.1 hv))
      rw [this]
  · rintro (f | e) v
    · exact h.toVar_eq f v
    · refine ⟨1, fun t => ?_⟩
      obtain ⟨v, hv⟩ := v
      obtain rfl : v = e.2.1 := mem_singleton.1 hv
      have hu : ∀ w : cutScope s C (.inr e), w = ⟨e.2.1, hv⟩ := fun w => Subtype.ext (mem_singleton.1 w.2)
      rw [one_mul, sum_eq_single (fun w => (hu w) ▸ t)]
      · rw [ite_eq_left rfl, filter_eq_empty_iff.2 fun w _ hw => hw (hu w), prod_empty, mul_one]
        rfl
      · intro a _ ha
        rw [ite_eq_right]
        rintro rfl
        refine ha (funext fun w => ?_)
        obtain rfl := hu w
        rfl
      · intro h; exact (h (mem_univ _)).elim

/-- **The beliefs of a fixed point are the exact marginals of the cut graph**, if the factors that are not cut form a forest. So a fixed point says which law the beliefs
belong to, and nothing about how far that law is from the right one. -/
theorem varBeliefOf_eq_cut [∀ v, Nonempty (X v)] (hC : (factorGraph fun f : {f // f ∉ C} => s f).IsAcyclic) (hψ : ∀ f a, 0 < ψ f a) (h : IsFixedPoint s ψ toVar toFac) (v : V) :
    varBeliefOf s toVar v = varBelief (gibbs (cutScope s C) (cutPotential s C ψ toVar)) v := by
  have key := beliefs_eq_marginals (isAcyclic_cut hC) (cutPotential_pos (C := C) hψ fun f _ => h.toVar_pos f) (isFixedPoint_cut h)
  rw [← key.2 v]
  unfold varBeliefOf
  congr 1
  funext t
  have := prod_cut (s := s) (C := C) (fun g => toVar g v t) (fun _ => True) v
  simpa using this.symm

theorem varBelief_gibbs_eq_prob {F' : Type*} [Fintype F'] (s : F' → Finset V) (ψ : ∀ f, (∀ v : s f, X v) → ℝ) (v : V) (t : X v) :
    varBelief (gibbs s ψ) v t = prob (weight s ψ) {x | x v = t} := by
  rw [varBelief, prob, sum_filter, sum_div]
  refine sum_congr rfl fun x _ => ?_
  split_ifs <;> simp [gibbs, partitionFunction]

/-- **The error of the beliefs of loopy belief propagation.** Potentials `> 0`, a fixed point with positive messages, and a set `C` of factors without which the graph is a forest. Every
belief of a variable is within `(√M - √m) / (√M + √m)` of the exact marginal, where `[m, M]` is the product of the ranges of `ψ f / ∏ v, toVar f v` over `f ∈ C`. -/
theorem fixedPoint_error_le [∀ v, Nonempty (X v)] (hC : (factorGraph fun f : {f // f ∉ C} => s f).IsAcyclic) (hψ : ∀ f a, 0 < ψ f a)
    (h : IsFixedPoint s ψ toVar toFac) {m M : F → ℝ} (hm : ∀ f ∈ C, 0 < m f)
    (h1 : ∀ f ∈ C, ∀ a : ∀ v : s f, X v, m f * ∏ v : s f, toVar f v (a v) ≤ ψ f a)
    (h2 : ∀ f ∈ C, ∀ a : ∀ v : s f, X v, ψ f a ≤ M f * ∏ v : s f, toVar f v (a v)) (v : V) (t : X v) :
    |varBelief (gibbs s ψ) v t - varBeliefOf s toVar v t| ≤
      (√(∏ f ∈ C, M f) - √(∏ f ∈ C, m f)) / (√(∏ f ∈ C, M f) + √(∏ f ∈ C, m f)) := by
  classical
  rw [varBeliefOf_eq_cut hC hψ h, varBelief_gibbs_eq_prob, varBelief_gibbs_eq_prob]
  exact cut_error_le hψ (fun f _ => h.toVar_pos f) hm h1 h2 _

end Cut

/-! ### Merging in an elimination: factors close to 1 -/

section Plan

variable {V : Type*} [Fintype V] [DecidableEq V] {X : V → Type*} [∀ v, Fintype (X v)] [∀ v, DecidableEq (X v)]

/-- `Approx f g E`: an elimination computes `f`, and the same elimination with merged messages computes `g`. Tables are multiplied, variables summed out in any order, and
a message may be replaced by one that agrees with it up to a factor in `[exp (-ε), exp ε]`. `E` adds up the `ε`. -/
inductive Approx : ((∀ v, X v) → ℝ) → ((∀ v, X v) → ℝ) → ℝ → Prop
  | table {f} (h : ∀ x, 0 ≤ f x) : Approx f f 0
  | mul {f g f' g' E E'} (h : Approx f g E) (h' : Approx f' g' E') : Approx (fun x => f x * f' x) (fun x => g x * g' x) (E + E')
  | elim {f g E} (v : V) (h : Approx f g E) : Approx (fun x => ∑ t, f (update x v t)) (fun x => ∑ t, g (update x v t)) E
  | merge {f g g' E ε} (h : Approx f g E) (h1 : ∀ x, Real.exp (-ε) * g x ≤ g' x) (h2 : ∀ x, g' x ≤ Real.exp ε * g x) : Approx f g' (E + ε)

omit [Fintype V] [∀ v, DecidableEq (X v)] in
/-- The errors add up, whatever the graph and the order. -/
theorem Approx.bounds {f g : (∀ v, X v) → ℝ} {E : ℝ} (h : Approx f g E) :
    ∀ x, 0 ≤ f x ∧ Real.exp (-E) * f x ≤ g x ∧ g x ≤ Real.exp E * f x := by
  induction h with
  | table h => intro x; simpa using h x
  | @mul f g f' g' E E' _ _ ih ih' =>
    intro x
    obtain ⟨a, b, c⟩ := ih x
    obtain ⟨a', b', c'⟩ := ih' x
    have hg : 0 ≤ g x := (mul_nonneg (Real.exp_pos _).le a).trans b
    have hg' : 0 ≤ g' x := (mul_nonneg (Real.exp_pos _).le a').trans b'
    refine ⟨mul_nonneg a a', ?_, ?_⟩
    · rw [neg_add, Real.exp_add, mul_mul_mul_comm]
      exact mul_le_mul b b' (mul_nonneg (Real.exp_pos _).le a') hg
    · rw [Real.exp_add, mul_mul_mul_comm]
      exact mul_le_mul c c' hg' (mul_nonneg (Real.exp_pos _).le a)
  | elim v _ ih =>
    intro x
    refine ⟨sum_nonneg fun t _ => (ih _).1, ?_, ?_⟩
    · rw [mul_sum]; exact sum_le_sum fun t _ => (ih _).2.1
    · rw [mul_sum]; exact sum_le_sum fun t _ => (ih _).2.2
  | @merge f g g' E ε _ h1 h2 ih =>
    intro x
    obtain ⟨a, b, c⟩ := ih x
    refine ⟨a, ?_, ?_⟩
    · rw [neg_add, add_comm, Real.exp_add, mul_assoc]
      exact (mul_le_mul_of_nonneg_left b (Real.exp_pos _).le).trans (h1 x)
    · rw [add_comm, Real.exp_add, mul_assoc]
      exact (h2 x).trans (mul_le_mul_of_nonneg_left c (Real.exp_pos _).le)

omit [Fintype V] in
/-- **The error of merging alone.** The marginal of `v`, read off at the end of an elimination with merged messages, is within `tanh (E / 2)` of what the same elimination gives without merging. -/
theorem merged_marginal_error_le {f g : (∀ v, X v) → ℝ} {E : ℝ} (h : Approx f g E) (x : ∀ v, X v) (v : V) (hZ : 0 < ∑ t, f (update x v t)) (A : Finset (X v)) :
    |prob (fun t => g (update x v t)) A - prob (fun t => f (update x v t)) A| ≤ Real.tanh (E / 2) := by
  refine (tilt_sub_le (Real.exp_pos (-E)) (fun t => (h.bounds _).1) hZ (fun t => (h.bounds _).2.1) (fun t => (h.bounds _).2.2) A).trans_eq ?_
  rw [← Real.exp_half, ← Real.exp_half, Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq, neg_div, div_div_div_cancel_right₀ two_ne_zero]

/-- **Both errors.** A set of factors is cut, the marginal of `v` in the cut graph is computed by an elimination, and its messages are merged. The two errors add up, and each is
bounded without the other. -/
theorem loop_and_merge_error_le {F : Type*} [Fintype F] [DecidableEq F] [∀ v, Nonempty (X v)] {s : F → Finset V} {ψ : ∀ f, (∀ v : s f, X v) → ℝ} {C : Finset F}
    {u : F → ∀ v, X v → ℝ} (hψ : ∀ f a, 0 < ψ f a) (hu : ∀ f ∈ C, ∀ v ∈ s f, ∀ t, 0 < u f v t) {m M : F → ℝ}
    (hm : ∀ f ∈ C, 0 < m f) (h1 : ∀ f ∈ C, ∀ a : ∀ v : s f, X v, m f * ∏ v : s f, u f v (a v) ≤ ψ f a)
    (h2 : ∀ f ∈ C, ∀ a : ∀ v : s f, X v, ψ f a ≤ M f * ∏ v : s f, u f v (a v)) {f g : (∀ v, X v) → ℝ} {E : ℝ} (h : Approx f g E) (x : ∀ v, X v) (v : V)
    (hf : ∀ t, f (update x v t) = ∑ y with y v = t, weight (cutScope s C) (cutPotential s C ψ u) y) (t : X v) :
    |varBelief (gibbs s ψ) v t - prob (fun t => g (update x v t)) {t}| ≤
      (√(∏ f ∈ C, M f) - √(∏ f ∈ C, m f)) / (√(∏ f ∈ C, M f) + √(∏ f ∈ C, m f)) + Real.tanh (E / 2) := by
  classical
  have hw : ∀ y, 0 < weight (cutScope s C) (cutPotential s C ψ u) y := fun y => prod_pos fun f _ => cutPotential_pos hψ hu f _
  have hZ : ∑ t, f (update x v t) = ∑ y, weight (cutScope s C) (cutPotential s C ψ u) y := by
    simp only [hf]; exact sum_fiberwise _ _ _
  have e1 := cut_error_le hψ hu hm h1 h2 {y | y v = t}
  have e2 := merged_marginal_error_le h x v (hZ ▸ sum_pos (fun y _ => hw y) univ_nonempty) {t}
  have e3 : prob (fun t => f (update x v t)) {t} = prob (weight (cutScope s C) (cutPotential s C ψ u)) {y | y v = t} := by
    rw [prob, prob, hZ, sum_singleton, hf]
  rw [e3, abs_sub_comm] at e2
  rw [varBelief_gibbs_eq_prob]
  exact (abs_sub_le _ _ _).trans (add_le_add e1 e2)

end Plan

/-! ### Merging in an elimination: messages that are measures -/

section Measures

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal

/-- Two measures with `μ A ≤ ν A + δ` on every event, and a function with values in `[0, B]`. -/
theorem lintegral_le_add_mul {E : Type*} [MeasurableSpace E] {μ ν : Measure E} {δ : ℝ≥0∞} (h : ∀ A, MeasurableSet A → μ A ≤ ν A + δ) {g : E → ℝ≥0∞}
    (hg : Measurable g) {B : ℝ≥0} (hB : ∀ x, g x ≤ B) : ∫⁻ x, g x ∂μ ≤ ∫⁻ x, g x ∂ν + B * δ := by
  have hfin : ∀ x, g x ≠ ∞ := fun x => ((hB x).trans_lt ENNReal.coe_lt_top).ne
  have e : ∀ ρ : Measure E, ∫⁻ x, g x ∂ρ = ∫⁻ t in Set.Ioi (0 : ℝ), ρ {x | t < (g x).toReal} := fun ρ => by
    rw [← lintegral_eq_lintegral_meas_lt ρ (.of_forall fun x => ENNReal.toReal_nonneg) hg.ennreal_toReal.aemeasurable]
    exact lintegral_congr fun x => (ENNReal.ofReal_toReal (hfin x)).symm
  have hm : Measurable fun t : ℝ => (Set.Iio (B : ℝ)).indicator (fun _ => δ) t := measurable_const.indicator measurableSet_Iio
  calc ∫⁻ x, g x ∂μ = ∫⁻ t in Set.Ioi (0 : ℝ), μ {x | t < (g x).toReal} := e μ
    _ ≤ ∫⁻ t in Set.Ioi (0 : ℝ), (ν {x | t < (g x).toReal} + (Set.Iio (B : ℝ)).indicator (fun _ => δ) t) := by
        refine lintegral_mono fun t => ?_
        by_cases ht : t < B
        · rw [Set.indicator_of_mem (Set.mem_Iio.2 ht)]
          exact h _ (measurableSet_lt measurable_const hg.ennreal_toReal)
        · have h0 : {x | t < (g x).toReal} = ∅ := by
            refine Set.eq_empty_of_forall_notMem fun x hx => ht (lt_of_lt_of_le hx ?_)
            exact ENNReal.toReal_le_coe_of_le_coe (hB x)
          simp [h0]
    _ = ∫⁻ x, g x ∂ν + B * δ := by
        rw [lintegral_add_right _ hm, ← e ν, lintegral_indicator measurableSet_Iio, Measure.restrict_restrict measurableSet_Iio, lintegral_const,
          Measure.restrict_apply_univ, Set.inter_comm, Set.Ioi_inter_Iio, Real.volume_Ioo, sub_zero, ENNReal.ofReal_coe_nnreal, mul_comm]

/-- From weights to probabilities: both weights are off by at most `Δ`. The denominator is the one that was computed. -/
theorem normalised_error_le {a b a' b' Δ : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hZ : 0 < a + b) (hZ' : 0 < a' + b') (h1 : |a - a'| ≤ Δ)
    (h2 : |b - b'| ≤ Δ) : |a / (a + b) - a' / (a' + b')| ≤ Δ / (a' + b') := by
  set p := a / (a + b) with hp
  have hp0 : 0 ≤ p := div_nonneg ha hZ.le
  have hp1 : p ≤ 1 := div_le_one_of_le₀ (by linarith) hZ.le
  have e : p * (a + b) = a := div_mul_cancel₀ _ hZ.ne'
  have h3 : p - a' / (a' + b') = ((1 - p) * (a - a') - p * (b - b')) / (a' + b') := by
    rw [eq_div_iff hZ'.ne', sub_mul, div_mul_cancel₀ _ hZ'.ne']
    linear_combination e
  rw [h3, abs_div, abs_of_pos hZ']
  refine div_le_div_of_nonneg_right ?_ hZ'.le
  have := abs_le.1 h1
  have := abs_le.1 h2
  rw [abs_le]
  constructor <;> nlinarith

/-- **One merge in any graph.** `μ` is a message, `ν` the merged one, and `g`, `h` are what the rest of the graph multiplies it by for an event and for its complement. -/
theorem merge_error_le {E : Type*} [MeasurableSpace E] {μ ν : Measure E} [IsFiniteMeasure μ] [IsFiniteMeasure ν] {δ : ℝ≥0} (h1 : ∀ A, MeasurableSet A → μ A ≤ ν A + δ)
    (h2 : ∀ A, MeasurableSet A → ν A ≤ μ A + δ) {g h : E → ℝ≥0∞} (hg : Measurable g) (hh : Measurable h) {B : ℝ≥0} (hgB : ∀ x, g x ≤ B) (hhB : ∀ x, h x ≤ B)
    (hZ : 0 < (∫⁻ x, g x ∂μ).toReal + (∫⁻ x, h x ∂μ).toReal) (hZ' : 0 < (∫⁻ x, g x ∂ν).toReal + (∫⁻ x, h x ∂ν).toReal) :
    |(∫⁻ x, g x ∂μ).toReal / ((∫⁻ x, g x ∂μ).toReal + (∫⁻ x, h x ∂μ).toReal) - (∫⁻ x, g x ∂ν).toReal / ((∫⁻ x, g x ∂ν).toReal + (∫⁻ x, h x ∂ν).toReal)| ≤
      B * δ / ((∫⁻ x, g x ∂ν).toReal + (∫⁻ x, h x ∂ν).toReal) := by
  have fin : ∀ (ρ : Measure E) [IsFiniteMeasure ρ] (k : E → ℝ≥0∞), (∀ x, k x ≤ B) → ∫⁻ x, k x ∂ρ ≠ ∞ := fun ρ _ k hk =>
    ((lintegral_mono hk).trans_lt (by rw [lintegral_const]; exact ENNReal.mul_lt_top ENNReal.coe_lt_top (measure_lt_top ρ _))).ne
  have key : ∀ k : E → ℝ≥0∞, Measurable k → (∀ x, k x ≤ B) → |(∫⁻ x, k x ∂μ).toReal - (∫⁻ x, k x ∂ν).toReal| ≤ B * δ := fun k hk hkB => by
    have r : ∀ {a b : ℝ≥0∞}, a ≠ ∞ → b ≠ ∞ → a ≤ b + B * δ → a.toReal ≤ b.toReal + B * δ := fun {a b} _ hb hab => by
      have h3 := ENNReal.toReal_mono (ENNReal.add_ne_top.2 ⟨hb, by finiteness⟩) hab
      rwa [ENNReal.toReal_add hb (by finiteness), ENNReal.toReal_mul, ENNReal.coe_toReal, ENNReal.coe_toReal] at h3
    have a1 := r (fin μ k hkB) (fin ν k hkB) (lintegral_le_add_mul h1 hk hkB)
    have a2 := r (fin ν k hkB) (fin μ k hkB) (lintegral_le_add_mul h2 hk hkB)
    exact abs_le.2 ⟨by linarith, by linarith⟩
  exact normalised_error_le ENNReal.toReal_nonneg ENNReal.toReal_nonneg hZ hZ' (key g hg hgB) (key h hh hhB)

/-- The exact messages of a chain: `κ n` carries the factors between the steps `n` and `n + 1`, with the evidence, so it need not have the mass 1. -/
noncomputable def message {E : ℕ → Type*} [∀ n, MeasurableSpace (E n)] (κ : ∀ n, Kernel (E n) (E (n + 1))) (μ : Measure (E 0)) : ∀ n, Measure (E n)
  | 0 => μ
  | n + 1 => (message κ μ n).bind (κ n)

/-- **Merging after every step of a chain.** `ν n` is the merged message, `δ n` the change by that merge alone, and `G n` what the rest of the chain multiplies a message by, for one query.
The errors add up, each with the largest value `B n` of `G n`. `h` is stated in one direction. With the roles of the measures exchanged the same proof gives the other one. -/
theorem merge_chain {E : ℕ → Type*} [∀ n, MeasurableSpace (E n)] (κ : ∀ n, Kernel (E n) (E (n + 1))) (μ : Measure (E 0)) (ν : ∀ n, Measure (E n)) {δ : ℕ → ℝ≥0∞} {B : ℕ → ℝ≥0}
    {G : ∀ n, E n → ℝ≥0∞} (hG : ∀ n, Measurable (G n)) (hB : ∀ n x, G n x ≤ B n) (hback : ∀ n x, G n x = ∫⁻ y, G (n + 1) y ∂κ n x)
    (h0 : ∀ A, MeasurableSet A → μ A ≤ ν 0 A + δ 0) (h : ∀ n A, MeasurableSet A → (ν n).bind (κ n) A ≤ ν (n + 1) A + δ (n + 1)) (n : ℕ) :
    ∫⁻ x, G n x ∂message κ μ n ≤ ∫⁻ x, G n x ∂ν n + ∑ i ∈ range (n + 1), B i * δ i := by
  have hb : ∀ n (ρ : Measure (E n)), ∫⁻ x, G (n + 1) x ∂ρ.bind (κ n) = ∫⁻ x, G n x ∂ρ := fun n ρ => by
    rw [Measure.lintegral_bind (κ n).aemeasurable (hG _).aemeasurable]
    exact lintegral_congr fun x => (hback n x).symm
  induction n with
  | zero => simpa [message] using lintegral_le_add_mul h0 (hG 0) (hB 0)
  | succ n ih =>
    rw [message, hb, sum_range_succ, ← add_assoc]
    refine ih.trans ?_
    rw [← hb n (ν n), add_right_comm]
    exact add_le_add_left (lintegral_le_add_mul (h n) (hG _) (hB _)) _

/-- The other direction of `merge_chain`. -/
theorem merge_chain' {E : ℕ → Type*} [∀ n, MeasurableSpace (E n)] (κ : ∀ n, Kernel (E n) (E (n + 1))) (μ : Measure (E 0)) (ν : ∀ n, Measure (E n)) {δ : ℕ → ℝ≥0∞} {B : ℕ → ℝ≥0}
    {G : ∀ n, E n → ℝ≥0∞} (hG : ∀ n, Measurable (G n)) (hB : ∀ n x, G n x ≤ B n) (hback : ∀ n x, G n x = ∫⁻ y, G (n + 1) y ∂κ n x)
    (h0 : ∀ A, MeasurableSet A → ν 0 A ≤ μ A + δ 0) (h : ∀ n A, MeasurableSet A → ν (n + 1) A ≤ (ν n).bind (κ n) A + δ (n + 1)) (n : ℕ) :
    ∫⁻ x, G n x ∂ν n ≤ ∫⁻ x, G n x ∂message κ μ n + ∑ i ∈ range (n + 1), B i * δ i := by
  have hb : ∀ n (ρ : Measure (E n)), ∫⁻ x, G (n + 1) x ∂ρ.bind (κ n) = ∫⁻ x, G n x ∂ρ := fun n ρ => by
    rw [Measure.lintegral_bind (κ n).aemeasurable (hG _).aemeasurable]
    exact lintegral_congr fun x => (hback n x).symm
  induction n with
  | zero => simpa [message] using lintegral_le_add_mul h0 (hG 0) (hB 0)
  | succ n ih =>
    rw [message, hb, sum_range_succ, ← add_assoc]
    refine (lintegral_le_add_mul (h n) (hG _) (hB _)).trans ?_
    rw [hb]
    exact add_le_add_left ih _

/-- **The error of merging along a chain.** `G` and `H` are the rest of the chain for an event and for its complement, `ν` the merged messages. The probability that is read off after step `n` is
within `(∑ B i δ i) / Ẑ` of the exact one, with `Ẑ` the evidence that was computed. -/
theorem merge_chain_marginal {E : ℕ → Type*} [∀ n, MeasurableSpace (E n)] (κ : ∀ n, Kernel (E n) (E (n + 1))) (μ : Measure (E 0)) (ν : ∀ n, Measure (E n)) [∀ n, IsFiniteMeasure (ν n)]
    {δ B : ℕ → ℝ≥0} {G H : ∀ n, E n → ℝ≥0∞} (hG : ∀ n, Measurable (G n)) (hH : ∀ n, Measurable (H n)) (hGB : ∀ n x, G n x ≤ B n) (hHB : ∀ n x, H n x ≤ B n)
    (hGb : ∀ n x, G n x = ∫⁻ y, G (n + 1) y ∂κ n x) (hHb : ∀ n x, H n x = ∫⁻ y, H (n + 1) y ∂κ n x)
    (h0 : ∀ A, MeasurableSet A → μ A ≤ ν 0 A + δ 0 ∧ ν 0 A ≤ μ A + δ 0)
    (h : ∀ n A, MeasurableSet A → (ν n).bind (κ n) A ≤ ν (n + 1) A + δ (n + 1) ∧ ν (n + 1) A ≤ (ν n).bind (κ n) A + δ (n + 1)) (n : ℕ)
    (hZ : 0 < (∫⁻ x, G n x ∂message κ μ n).toReal + (∫⁻ x, H n x ∂message κ μ n).toReal) (hZ' : 0 < (∫⁻ x, G n x ∂ν n).toReal + (∫⁻ x, H n x ∂ν n).toReal) :
    |(∫⁻ x, G n x ∂message κ μ n).toReal / ((∫⁻ x, G n x ∂message κ μ n).toReal + (∫⁻ x, H n x ∂message κ μ n).toReal) -
        (∫⁻ x, G n x ∂ν n).toReal / ((∫⁻ x, G n x ∂ν n).toReal + (∫⁻ x, H n x ∂ν n).toReal)| ≤
      (∑ i ∈ range (n + 1), (B i * δ i : ℝ)) / ((∫⁻ x, G n x ∂ν n).toReal + (∫⁻ x, H n x ∂ν n).toReal) := by
  have hS : ∑ i ∈ range (n + 1), (B i * δ i : ℝ≥0∞) = ((∑ i ∈ range (n + 1), B i * δ i : ℝ≥0) : ℝ≥0∞) := by push_cast; rfl
  have r : ∀ {a b : ℝ≥0∞}, b ≠ ∞ → a ≤ b + ∑ i ∈ range (n + 1), (B i * δ i : ℝ≥0∞) → a.toReal ≤ b.toReal + ∑ i ∈ range (n + 1), (B i * δ i : ℝ) := fun {a b} hb hab => by
    rw [hS] at hab
    have h3 := ENNReal.toReal_mono (ENNReal.add_ne_top.2 ⟨hb, ENNReal.coe_ne_top⟩) hab
    rw [ENNReal.toReal_add hb ENNReal.coe_ne_top, ENNReal.coe_toReal] at h3
    exact_mod_cast h3
  have key : ∀ K : ∀ n, E n → ℝ≥0∞, (∀ n, Measurable (K n)) → (∀ n x, K n x ≤ B n) → (∀ n x, K n x = ∫⁻ y, K (n + 1) y ∂κ n x) →
      |(∫⁻ x, K n x ∂message κ μ n).toReal - (∫⁻ x, K n x ∂ν n).toReal| ≤ ∑ i ∈ range (n + 1), (B i * δ i : ℝ) := fun K hK hKB hKb => by
    have fin : ∫⁻ x, K n x ∂ν n ≠ ∞ :=
      ((lintegral_mono (hKB n)).trans_lt (by rw [lintegral_const]; exact ENNReal.mul_lt_top ENNReal.coe_lt_top (measure_lt_top _ _))).ne
    have a1 := merge_chain (δ := fun i => (δ i : ℝ≥0∞)) κ μ ν hK hKB hKb (fun A hA => (h0 A hA).1) (fun n A hA => (h n A hA).1) n
    have a2 := merge_chain' (δ := fun i => (δ i : ℝ≥0∞)) κ μ ν hK hKB hKb (fun A hA => (h0 A hA).2) (fun n A hA => (h n A hA).2) n
    have fin' : ∫⁻ x, K n x ∂message κ μ n ≠ ∞ := (a1.trans_lt (ENNReal.add_lt_top.2 ⟨fin.lt_top, hS ▸ ENNReal.coe_lt_top⟩)).ne
    have := r fin a1
    have := r fin' a2
    exact abs_le.2 ⟨by linarith, by linarith⟩
  exact normalised_error_le ENNReal.toReal_nonneg ENNReal.toReal_nonneg hZ hZ' (key G hG hGB hGb) (key H hH hHB hHb)

end Measures

/-! ### Local consistency says nothing about accuracy -/

section Counterexamples

/-- The weight `exp (∑_{i<j} J i j sᵢ sⱼ + ∑ θ i sᵢ)` of three variables `±1`, as in `flood`; `true` is `+1`. -/
noncomputable def isingWeight (J : Fin 3 → Fin 3 → ℝ) (θ : Fin 3 → ℝ) (x : Fin 3 → Bool) : ℝ :=
  let σ := fun i => if x i then (1 : ℝ) else -1
  Real.exp (J 0 1 * (σ 0 * σ 1) + J 0 2 * (σ 0 * σ 2) + J 1 2 * (σ 1 * σ 2) + (θ 0 * σ 0 + θ 1 * σ 1 + θ 2 * σ 2))

/-- The belief of `+1` at `i`, from the half log-odds that it hears. -/
noncomputable def isingBelief (θ : Fin 3 → ℝ) (u : Fin 3 → Fin 3 → ℝ) (i : Fin 3) : ℝ :=
  let b := θ i + ∑ k ∈ univ.erase i, u k i
  Real.exp b / (Real.exp b + Real.exp (-b))

theorem exp_half_log {a : ℝ} (ha : 0 < a) : Real.exp (1 / 2 * Real.log a) = √a := by
  rw [Real.sqrt_eq_rpow, Real.rpow_def_of_pos ha, mul_comm]

theorem sum_three (φ : Bool → Bool → Bool → ℝ) : ∑ x : Fin 3 → Bool, φ (x 0) (x 1) (x 2) =
    φ true true true + φ true true false + (φ true false true + φ true false false) + (φ false true true + φ false true false + (φ false false true + φ false false false)) := by
  let e : (Fin 3 → Bool) ≃ Bool × Bool × Bool :=
    { toFun := fun x => (x 0, x 1, x 2)
      invFun := fun p => ![p.1, p.2.1, p.2.2]
      left_inv := fun x => by funext i; fin_cases i <;> rfl
      right_inv := fun p => rfl }
  refine (Fintype.sum_equiv e _ (fun p => φ p.1 p.2.1 p.2.2) fun _ => rfl).trans ?_
  simp only [Fintype.sum_prod_type, Fintype.sum_bool]

/-- **Convergence from every start, and a wrong answer.** Three variables in a triangle: flooding converges from every start to one fixed point. The belief of `+1` at the first variable is
`1 / 92`, its probability is more than `2 / 5`. The couplings are `½ log 100`, the fields `½ log (91 / 100)`. -/
theorem triangle_converges_to_wrong :
    let J : Fin 3 → Fin 3 → ℝ := fun a b => if a = b then 0 else 1 / 2 * Real.log 100
    let θ : Fin 3 → ℝ := fun _ => 1 / 2 * Real.log (91 / 100)
    ∃ (u : Fin 3 → Fin 3 → ℝ) (c : ℝ), 0 ≤ c ∧ c < 1 ∧ roundTrip J θ u = u ∧
    (∀ x n, ∑ i, ∑ j, |((flood J θ)^[2 * n] x).1 i j - u i j| ≤ c ^ n * ∑ i, ∑ j, |x.1 i j - u i j|) ∧
    isingBelief θ u 0 = 1 / 92 ∧ 2 / 5 < prob (isingWeight J θ) {x | x 0 = true} := by
  intro J₀ θ₀
  set j : ℝ := 1 / 2 * Real.log 100 with hj
  set h : ℝ := 1 / 2 * Real.log (91 / 100) with hh
  set w : ℝ := 1 / 2 * Real.log (10 / 91) with hw
  have ej : Real.exp j = 10 := by rw [hj, exp_half_log (by norm_num), show (100 : ℝ) = 10 ^ 2 by norm_num]; exact Real.sqrt_sq (by norm_num)
  have ej' : Real.exp (-j) = 1 / 10 := by rw [Real.exp_neg, ej]; norm_num
  have hjpos : j ≠ 0 := fun h0 => by rw [h0, Real.exp_zero] at ej; norm_num at ej
  have hwh : h + w = 1 / 2 * Real.log (1 / 10) := by
    rw [hh, hw, ← mul_add, ← Real.log_mul (by norm_num) (by norm_num)]; norm_num
  have hbel : 2 * (h + (w + w)) = Real.log (1 / 91) := by
    have : Real.log (1 / 91) = Real.log (91 / 100) + (Real.log (10 / 91) + Real.log (10 / 91)) := by
      rw [← Real.log_mul (by norm_num) (by norm_num), ← Real.log_mul (by norm_num) (by norm_num)]; norm_num
    rw [this, hh, hw]; ring
  let J : Fin 3 → Fin 3 → ℝ := fun a b => if a = b then 0 else j
  let u : Fin 3 → Fin 3 → ℝ := fun a b => if a = b then 0 else w
  have hu : roundTrip J (fun _ => h) u = u := by
    have hother : ∀ a b : Fin 3, a ≠ b → ∑ k ∈ others J a b, u k a = w := by
      intro a b hab
      have hset : others J a b = univ.filter fun k => k ≠ b ∧ k ≠ a := by
        ext k; simp only [others, mem_filter, mem_univ, true_and, J]
        exact and_congr_right fun _ => ⟨fun h0 hka => h0 (ite_eq_left hka), fun hka => by rw [ite_eq_right hka]; exact hjpos⟩
      rw [hset, sum_congr rfl fun k hk => show u k a = w from ite_eq_right (mem_filter.1 hk).2.2, sum_const]
      have : ∀ a b : Fin 3, a ≠ b → #(univ.filter fun k : Fin 3 => k ≠ b ∧ k ≠ a) = 1 := by decide
      rw [this a b hab, one_smul]
    funext a b
    by_cases hab : a = b
    · simp [roundTrip, J, u, hab, pairMessage_eq]
    · rw [roundTrip, hother a b hab]
      simp only [J, u, hab, ite_false]
      rw [hwh, pairMessage, Real.exp_add, Real.exp_sub, Real.exp_add, Real.exp_sub, ej, ej', hw]
      have e10 : Real.exp (1 / 2 * Real.log (1 / 10)) ^ 2 = 1 / 10 := by rw [exp_half_log (by norm_num)]; exact Real.sq_sqrt (by norm_num)
      have hpos := Real.exp_pos (1 / 2 * Real.log (1 / 10))
      generalize Real.exp (1 / 2 * Real.log (1 / 10)) = q at *
      congr 2
      field_simp
      nlinarith
  obtain ⟨c, hc0, hc1, u', ⟨-, hrate⟩, -⟩ := flood_converges_of_two_neighbours J (fun _ => h) (fun a b => by simp [J, eq_comm]) fun a => by
    refine (card_le_card (t := univ.erase a) fun b hb => ?_).trans (by simp)
    refine mem_erase.2 ⟨fun hab => (mem_filter.1 hb).2 (by simp [J, hab]), mem_univ _⟩
  have huu : u' = u := by
    have h1 := hrate (u, 0) 1
    rw [flood_iterate_fst, Function.iterate_one, hu, pow_one] at h1
    have h2 : 0 ≤ ∑ a, ∑ b, |u a b - u' a b| := sum_nonneg fun a _ => sum_nonneg fun b _ => abs_nonneg _
    have h3 : ∑ a, ∑ b, |u a b - u' a b| = 0 := by nlinarith
    funext a b
    have h4 := (sum_eq_zero_iff_of_nonneg fun a _ => sum_nonneg fun b _ => abs_nonneg _).1 h3 a (mem_univ a)
    have h5 := (sum_eq_zero_iff_of_nonneg fun b _ => abs_nonneg _).1 h4 b (mem_univ b)
    exact (sub_eq_zero.1 (abs_eq_zero.1 h5)).symm
  change ∃ (u : Fin 3 → Fin 3 → ℝ) (c : ℝ), 0 ≤ c ∧ c < 1 ∧ roundTrip J (fun _ => h) u = u ∧
    (∀ x n, ∑ i, ∑ j, |((flood J fun _ => h)^[2 * n] x).1 i j - u i j| ≤ c ^ n * ∑ i, ∑ j, |x.1 i j - u i j|) ∧
    isingBelief (fun _ => h) u 0 = 1 / 92 ∧ 2 / 5 < prob (isingWeight J fun _ => h) {x | x 0 = true}
  refine ⟨u, c, hc0, hc1, hu, huu ▸ hrate, ?_, ?_⟩
  · have hs : h + ∑ k ∈ univ.erase (0 : Fin 3), u k 0 = h + (w + w) := by
      rw [show (univ.erase (0 : Fin 3)) = {1, 2} by decide, sum_pair (by decide)]
      simp [u]
    simp only [isingBelief, hs]
    have e2 : Real.exp (h + (w + w)) = Real.exp (-(h + (w + w))) * (1 / 91) := by
      rw [← Real.exp_log (show (0 : ℝ) < 1 / 91 by norm_num), ← hbel, ← Real.exp_add]; ring_nf
    rw [e2]
    have := Real.exp_pos (-(h + (w + w)))
    field_simp
    norm_num
  · have e1 : ∀ x : Fin 3 → Bool, isingWeight J (fun _ => h) x = Real.exp (-(3 * h)) * (Real.exp (-j) * (if x 0 = x 1 then Real.exp j ^ 2 else 1)) *
        (Real.exp (-j) * (if x 0 = x 2 then Real.exp j ^ 2 else 1)) * (Real.exp (-j) * (if x 1 = x 2 then Real.exp j ^ 2 else 1)) *
        ((if x 0 then 91 / 100 else 1) * (if x 1 then 91 / 100 else 1) * (if x 2 then 91 / 100 else 1)) := by
      have e3 : (91 / 100 : ℝ) = Real.exp (2 * h) := by rw [hh, ← mul_assoc]; norm_num [Real.exp_log]
      intro x
      rw [e3, ← Real.exp_natCast_mul]
      cases h0 : x 0 <;> cases h1 : x 1 <;> cases h2 : x 2 <;> simp [isingWeight, J, h0, h1, h2, ← Real.exp_add] <;> ring_nf
    have hq := Real.exp_pos (-(3 * h))
    rw [prob, sum_filter]
    simp only [e1, ej, ej']
    generalize Real.exp (-(3 * h)) = q at *
    rw [lt_div_iff₀ (sum_pos (fun x _ => by split_ifs <;> positivity) univ_nonempty)]
    let W : Bool → Bool → Bool → ℝ := fun a b c => q * (1 / 10 * if a = b then 10 ^ 2 else 1) * (1 / 10 * if a = c then 10 ^ 2 else 1) *
      (1 / 10 * if b = c then 10 ^ 2 else 1) * ((if a = true then 91 / 100 else 1) * (if b = true then 91 / 100 else 1) * if c = true then 91 / 100 else 1)
    have h1 := sum_three W
    have h2 := sum_three fun a b c => if a = true then W a b c else 0
    simp only [W] at h1 h2
    rw [h1, h2]
    norm_num
    nlinarith

/-- Sums over the tables of a factor on both of two variables. -/
theorem sum_two (φ : Fin 2 → Fin 2 → ℝ) :
    ∑ a : ∀ _ : (univ : Finset (Fin 2)), Fin 2, φ (a ⟨0, mem_univ _⟩) (a ⟨1, mem_univ _⟩) = φ 0 0 + φ 0 1 + (φ 1 0 + φ 1 1) := by
  let e : (∀ _ : (univ : Finset (Fin 2)), Fin 2) ≃ Fin 2 × Fin 2 :=
    { toFun := fun a => (a ⟨0, mem_univ _⟩, a ⟨1, mem_univ _⟩)
      invFun := fun p v => if v.1 = 0 then p.1 else p.2
      left_inv := fun a => by
        funext ⟨v, hv⟩
        fin_cases v <;> rfl
      right_inv := fun p => rfl }
  refine (Fintype.sum_equiv e _ (fun p => φ p.1 p.2) fun _ => rfl).trans ?_
  rw [Fintype.sum_prod_type]
  simp [Fin.sum_univ_two]

/-- **Three factors on two binary variables.** For every `ε > 0` there are positive potentials and a fixed point of belief propagation that gives a value a probability of at most `ε`, although
its probability is at least `1 - ε`. -/
theorem three_factors_wrong {ε : ℝ} (hε : 0 < ε) : ∃ (ψ : ∀ _ : Fin 3, (∀ _ : (univ : Finset (Fin 2)), Fin 2) → ℝ) (toVar toFac : Fin 3 → Fin 2 → Fin 2 → ℝ),
    (∀ f a, 0 < ψ f a) ∧ IsFixedPoint (X := fun _ => Fin 2) (fun _ => univ) ψ toVar toFac ∧
      varBeliefOf (X := fun _ => Fin 2) (fun _ : Fin 3 => univ) toVar 0 1 ≤ ε ∧ 1 - ε ≤ varBelief (X := fun _ => Fin 2) (gibbs (fun _ => univ) ψ) 0 1 := by
  obtain ⟨p, hp0, hp1, hpε⟩ : ∃ p : ℝ, 0 < p ∧ p ≤ 1 / 2 ∧ 200 * p ≤ ε := ⟨min (1 / 2) (ε / 200), by positivity, min_le_left _ _, by linarith [min_le_right (1 / 2) (ε / 200)]⟩
  have hq : 0 < 1 - p := by linarith
  have two : ∀ t : Fin 2, t = 0 ∨ t = 1 := by decide
  -- a table with the marginals `π`, divided by their product: the correlation is `2 / 5`
  let π : Fin 2 → ℝ := ![1 - p, p]
  let R : Fin 2 → Fin 2 → ℝ := ![![1 + 2 / 5 * p / (1 - p), 3 / 5], ![3 / 5, 1 + 2 / 5 * (1 - p) / p]]
  have hπ : ∀ i, 0 < π i := by intro i; fin_cases i <;> simp [π, hp0, hp1.trans_lt (by norm_num : (1 / 2 : ℝ) < 1)]
  have hR : ∀ i j, 0 < R i j := by intro i j; fin_cases i <;> fin_cases j <;> simp [R] <;> positivity
  have hsym : ∀ i j, R i j = R j i := by intro i j; fin_cases i <;> fin_cases j <;> simp [R]
  have hone : ∀ i, R i 0 * π 0 + R i 1 * π 1 = 1 := by
    intro i; fin_cases i <;> simp [R, π] <;> field_simp <;> ring
  let c : Fin 3 → Fin 2 → ℝ := fun f i => if f = 0 then π i else 1
  let d : Fin 3 → Fin 2 → ℝ := fun f i => if f = 0 then 1 else π i
  have hcd : ∀ f i, c f i * d f i = π i := by intro f i; by_cases hf : f = 0 <;> simp [c, d, hf]
  have hc : ∀ f i, 0 < c f i := by intro f i; by_cases hf : f = 0 <;> simp [c, hf, hπ]
  have hd : ∀ f i, 0 < d f i := by intro f i; by_cases hf : f = 0 <;> simp [d, hf, hπ]
  let ψ : ∀ _ : Fin 3, (∀ _ : (univ : Finset (Fin 2)), Fin 2) → ℝ := fun f a =>
    R (a ⟨0, mem_univ _⟩) (a ⟨1, mem_univ _⟩) * (c f (a ⟨0, mem_univ _⟩) * c f (a ⟨1, mem_univ _⟩))
  have hψ : ∀ f a, 0 < ψ f a := fun f a => mul_pos (hR _ _) (mul_pos (hc _ _) (hc _ _))
  have hprod : ∀ i, ∏ f, c f i = π i := fun i => by simp [c]
  refine ⟨ψ, fun f _ => c f, fun f _ => d f, hψ, ⟨fun f _ _ => hc f, fun f _ _ => hd f, fun f v _ => ⟨1, fun t => ?_⟩, fun f v => ⟨1, fun t => ?_⟩⟩, ?_, ?_⟩
  · have h1 : ∏ g with v ∈ (univ : Finset (Fin 2)) ∧ g ≠ f, c g t = ∏ g ∈ univ.erase f, c g t := prod_congr (by ext; simp) fun _ _ => rfl
    have h2 := mul_prod_erase univ (fun g => c g t) (mem_univ f)
    rw [one_mul, h1]
    refine mul_left_cancel₀ (hc f t).ne' ?_
    rw [h2, hprod, hcd]
  · obtain ⟨v, hv⟩ := v
    have hv' : v = 0 ∨ v = 1 := by revert v; decide
    rcases hv' with rfl | rfl
    · have hs : (univ.filter fun w : (univ : Finset (Fin 2)) => w ≠ ⟨0, hv⟩) = {⟨1, mem_univ _⟩} := by decide +revert
      simp only [hs, prod_singleton, one_mul]
      refine Eq.trans ?_ (sum_two fun i j => if i = t then R i j * (c f i * c f j) * d f j else 0).symm
      have := hone t
      rw [← hcd f 0, ← hcd f 1] at this
      have ht := two t
      rcases ht with rfl | rfl <;> simp only [ite_true, one_ne_zero, zero_ne_one, ite_false] <;> linear_combination (-c f _) * this
    · have hs : (univ.filter fun w : (univ : Finset (Fin 2)) => w ≠ ⟨1, hv⟩) = {⟨0, mem_univ _⟩} := by decide +revert
      simp only [hs, prod_singleton, one_mul]
      refine Eq.trans ?_ (sum_two fun i j => if j = t then R i j * (c f i * c f j) * d f i else 0).symm
      have := hone t
      rw [← hcd f 0, ← hcd f 1, hsym t 0, hsym t 1] at this
      have ht := two t
      rcases ht with rfl | rfl <;> simp only [ite_true, one_ne_zero, zero_ne_one, ite_false] <;> linear_combination (-c f _) * this
  · have hv : varBeliefOf (X := fun _ => Fin 2) (fun _ : Fin 3 => (univ : Finset (Fin 2))) (fun f _ => c f) 0 1 = p := by
      simp only [varBeliefOf, normalised, mem_univ, filter_true, hprod, Fin.sum_univ_two]
      simp [π]
    rw [hv]; linarith
  · have hW : ∀ x : Fin 2 → Fin 2, weight (X := fun _ => Fin 2) (fun _ => univ) ψ x = R (x 0) (x 1) ^ 3 * (π (x 0) * π (x 1)) := fun x => by
      have : weight (X := fun _ => Fin 2) (fun _ => univ) ψ x = ∏ f, R (x 0) (x 1) * (c f (x 0) * c f (x 1)) := rfl
      rw [this, prod_mul_distrib, prod_mul_distrib, hprod, hprod, prod_const, card_univ, Fintype.card_fin]
    have hsum : ∀ φ : Fin 2 → Fin 2 → ℝ, ∑ x : Fin 2 → Fin 2, φ (x 0) (x 1) = φ 0 0 + φ 0 1 + (φ 1 0 + φ 1 1) := fun φ => by
      rw [← (finTwoArrowEquiv (Fin 2)).symm.sum_comp, Fintype.sum_prod_type]
      simp [Fin.sum_univ_two]
    rw [varBelief_gibbs_eq_prob, prob, sum_filter]
    simp only [hW]
    rw [hsum fun i j => if i = 1 then R i j ^ 3 * (π i * π j) else 0, hsum fun i j => R i j ^ 3 * (π i * π j)]
    simp only [ite_true, zero_ne_one, ite_false, add_zero, zero_add]
    have w11 : 2 / 125 / p ≤ R 1 1 ^ 3 * (π 1 * π 1) := by
      have : R 1 1 ^ 3 * (π 1 * π 1) = (p + 2 / 5 * (1 - p)) ^ 3 / p := by simp [R, π]; field_simp
      rw [this]
      refine div_le_div_of_nonneg_right ?_ hp0.le
      have : (2 / 5 : ℝ) ^ 3 ≤ (p + 2 / 5 * (1 - p)) ^ 3 := pow_le_pow_left₀ (by norm_num) (by linarith) 3
      norm_num at this ⊢; linarith
    have w00 : R 0 0 ^ 3 * (π 0 * π 0) ≤ 2 := by
      have h1 : R 0 0 ^ 3 * (π 0 * π 0) = (1 - p + 2 / 5 * p) ^ 3 / (1 - p) := by simp [R, π]; field_simp
      rw [h1, div_le_iff₀ hq]
      have : (1 - p + 2 / 5 * p) ^ 3 ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
      linarith
    have w01 : R 0 1 ^ 3 * (π 0 * π 1) ≤ 1 := by
      simp only [R, π, Matrix.cons_val_zero, Matrix.cons_val_one]
      nlinarith
    have hp4 := mul_pos hp0 hp0
    have g : ∀ i j, 0 < R i j ^ 3 * (π i * π j) := fun i j => mul_pos (pow_pos (hR _ _) 3) (mul_pos (hπ _) (hπ _))
    have a10 := g 1 0
    have a00 := g 0 0
    have a01 := g 0 1
    have a11 := g 1 1
    generalize R 1 1 ^ 3 * (π 1 * π 1) = A at *
    generalize R 0 0 ^ 3 * (π 0 * π 0) = B at *
    generalize R 0 1 ^ 3 * (π 0 * π 1) = D at *
    generalize R 1 0 ^ 3 * (π 1 * π 0) = G at *
    rw [le_div_iff₀ (by positivity)]
    rw [div_le_iff₀ hp0] at w11
    have : 3 ≤ ε * A := by nlinarith
    nlinarith [mul_pos hε a10, mul_pos hε a00, mul_pos hε a01]

/-- The beliefs of three pairs of binary variables: the two are always different. -/
def antiBelief (e : Fin 3) (a : ∀ _ : (univ.erase e : Finset (Fin 3)), Fin 2) : ℚ := if ∀ v w, a v = a w then 0 else 1 / 2

/-- **Locally consistent beliefs without a joint law**: three variables, each two of them always different. -/
theorem consistent_without_joint :
    LocallyConsistent (X := fun _ : Fin 3 => Fin 2) (fun e : Fin 3 => univ.erase e) (fun e a => (antiBelief e a : ℝ)) (fun _ _ => 1 / 2) ∧
      ¬∃ p : (∀ _ : Fin 3, Fin 2) → ℝ, (∀ x, 0 ≤ p x) ∧ ∑ x, p x = 1 ∧ ∀ e a, belief (univ.erase e) p a = (antiBelief e a : ℝ) := by
  constructor
  · refine ⟨fun e => ?_, fun v => by norm_num, fun e v t => ?_⟩
    · have : ∀ e, ∑ a, antiBelief e a = 1 := by decide +kernel
      exact_mod_cast this e
    · have : ∀ e v t, ∑ a, (if a v = t then antiBelief e a else 0) = 1 / 2 := by decide +kernel
      have h := congrArg (Rat.cast : ℚ → ℝ) (this e v t)
      push_cast at h
      simpa [tableMarginal, apply_ite (Rat.cast : ℚ → ℝ)] using h
  · rintro ⟨p, h0, h1, h⟩
    -- of three binary values two are equal
    have hx : ∀ x : Fin 3 → Fin 2, ∃ e, antiBelief e ((univ.erase e : Finset (Fin 3)).restrict x) = 0 := by decide +kernel
    have hz : ∀ x, p x = 0 := fun x => by
      obtain ⟨e, he⟩ := hx x
      have h2 := le_marg (univ.erase e) h0 x
      rw [← belief_restrict, h, he, Rat.cast_zero] at h2
      exact le_antisymm h2 (h0 x)
    simp [hz] at h1

/-- **A small merge can cost everything.** A message with two components loses the one of mass at most `ε`. No probability of the message changes by more than `ε`. After the evidence `g`
the lost component has at least the probability `1 - ε`. -/
theorem prune_amplified {ε : ℝ} (hε : 0 < ε) : ∃ w w' g : Fin 2 → ℝ, (∀ i, 0 ≤ w i ∧ 0 ≤ w' i ∧ 0 < g i ∧ g i ≤ 1) ∧ ∑ i, w i = 1 ∧ ∑ i, w' i = 1 ∧
    (∀ A : Finset (Fin 2), |∑ i ∈ A, w i - ∑ i ∈ A, w' i| ≤ ε) ∧ 1 - ε ≤ prob (fun i => w i * g i) {1} ∧ prob (fun i => w' i * g i) {1} = 0 := by
  obtain ⟨d, hd0, hd1, hd2⟩ : ∃ d : ℝ, 0 < d ∧ d ≤ 1 / 2 ∧ d ≤ ε := ⟨min (1 / 2) ε, by positivity, min_le_left _ _, min_le_right _ _⟩
  refine ⟨![1 - d, d], ![1, 0], ![d ^ 2, 1], ?_, by simp, by simp, ?_, ?_, ?_⟩
  · intro i
    fin_cases i
    · exact ⟨by simp; linarith, by simp, by simp; positivity, by simp [abs_of_pos hd0]; linarith⟩
    · exact ⟨by simp; linarith, by simp, by simp, by simp⟩
  · intro A
    have : A = ∅ ∨ A = {0} ∨ A = {1} ∨ A = {0, 1} := by revert A; decide
    rcases this with rfl | rfl | rfl | rfl <;> simp [abs_of_pos hd0, hd2, hε.le]
  · simp only [prob, sum_singleton, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, mul_one]
    have : 0 < (1 - d) * d ^ 2 + d := by nlinarith [mul_pos hd0 hd0]
    rw [le_div_iff₀ this]
    nlinarith [mul_pos hd0 hd0, mul_pos (mul_pos hd0 hd0) hd0, mul_nonneg (sub_nonneg.2 hd2) this.le]
  · simp [prob]

end Counterexamples

end Lenticulum.EliminationError
