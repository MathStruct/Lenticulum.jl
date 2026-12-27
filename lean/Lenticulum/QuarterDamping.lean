import Lenticulum.QuarterEdge
import Lenticulum.WideDamping

/-!
# The damping `1 / 160` for single updates, for couplings up to `1 / 4`

`FixedDamping.lean` has this damping for couplings up to `1 / 8`, and `WideDamping.lean` a far smaller one, `1 / 10 ^ 8`, for couplings up to `7 / 20`. The weight in the energy is explicit here: `weigh` multiplies the message at one end
of an
edge by `height c * ((1 - 4 * c) + 8 * c * P)`, where `P` is the cavity precision at that end.

* `ends_weight`: the inequality for one edge between two variables, from `QuarterEdge.edge_weight`.
* `lower`: the edges add up.
* `quarter_damping`: every damping up to `1 / 160` works.
-/

open Matrix Filter Topology
open scoped ComplexOrder MatrixOrder

namespace Lenticulum.QuarterDamping

open DampingEdge GraphExistence GraphMeans MeanConvergence DampingVector SingleUpdates SingleRate FixedDamping WideDamping QuarterEdge

/-! ### One edge -/

section Ends

variable {n k : Type*} [Fintype n] [Fintype k] [DecidableEq n] [DecidableEq k] {A : Matrix n n ℂ} {B : Matrix k k ℂ} {M : Matrix n k ℂ} {c : ℝ}

/-- **The inequality for one edge** between two variables. -/
theorem ends_weight (hc : 0 < c) (h : c ≤ 1 / 4) (hA : A.PosDef) (hB : B.PosDef) (a1 : ((1 / 2 : ℝ) : ℂ) • 1 ≤ A) (b1 : ((1 / 2 : ℝ) : ℂ) • 1 ≤ B) (a2 : A ≤ 1) (b2 : B ≤ 1) (hM : Mᴴ * M ≤ ((c ^ 2 : ℝ) : ℂ) • 1)
    {μ z w v u : n → ℂ} {μ' z' w' v' u' : k → ℂ} (w1 : A *ᵥ w = z + M *ᵥ w') (w2 : B *ᵥ w' = z' + Mᴴ *ᵥ w) (v1 : A *ᵥ v = M *ᵥ μ') (v2 : B *ᵥ v' = Mᴴ *ᵥ μ) (u1 : A *ᵥ u = A *ᵥ μ - M *ᵥ v' - z)
    (u2 : B *ᵥ u' = B *ᵥ μ' - Mᴴ *ᵥ v - z') :
    13 / 50 / c * (len2 z + len2 z') ≤ (star μ ⬝ᵥ (z + M *ᵥ w')).re + (star μ' ⬝ᵥ (z' + Mᴴ *ᵥ w)).re +
      height c / c * ((1 - 4 * c) * ((star z ⬝ᵥ (z + M *ᵥ u')).re + (star z' ⬝ᵥ (z' + Mᴴ *ᵥ u)).re) + 8 * c * ((star (A *ᵥ z) ⬝ᵥ (z + M *ᵥ u')).re + (star (B *ᵥ z') ⬝ᵥ (z' + Mᴴ *ᵥ u)).re)) +
      7 / 2 * (c * (1 / 2 + c) * (len2 μ + len2 μ') - 2 * ((1 / 2 - c) * (star μ ⬝ᵥ (M *ᵥ μ')).re) - ((star μ ⬝ᵥ (M *ᵥ v')).re + (star μ' ⬝ᵥ (Mᴴ *ᵥ v)).re) - ((star μ ⬝ᵥ z).re + (star μ' ⬝ᵥ z').re)) := by
  have split : ∀ x : n ⊕ k → ℂ, x = Sum.elim (x ∘ Sum.inl) (x ∘ Sum.inr) := fun x => (Sum.elim_comp_inl_inr x).symm
  have key := edge_weight (P := fromBlocks A 0 0 B) (K := fromBlocks 0 M Mᴴ 0) hc h (diag_pos hA hB).isHermitian (IsHermitian.fromBlocks (by simp) rfl (by simp)) (fun x => by linarith [form_ge (diag_ge a1 b1) x])
    (fun x => by rw [split x, rf, diag_elim, dot_elim, len2_elim]; exact add_le_add (form_le a2 _) (form_le b2 _))
    (fun x => by rw [← len_sq, ← len_sq, ← mul_pow]; exact pow_le_pow_left₀ (len_nonneg _) (swap_le hc hM x) 2) (μ := Sum.elim μ μ') (z := Sum.elim z z') (w := Sum.elim w w') (v := Sum.elim v v') (u := Sum.elim u u')
    (by rw [diag_elim, swap_elim, add_elim, w1, w2]) (by rw [diag_elim, swap_elim, v1, v2]) (by rw [diag_elim, diag_elim, swap_elim, sub_elim, sub_elim, u1, u2])
  rw [rf] at key
  simp only [swap_elim, diag_elim, add_elim, dot_elim, len2_elim, re_adjoint M μ μ'] at key
  refine key.trans_eq ?_
  ring

end Ends

/-- The weight is at most `81 / 20`. -/
theorem height_le {c : ℝ} (h0 : 0 < c) (h : c ≤ 1 / 4) : 0 ≤ height c ∧ height c * (1 + 4 * c) ≤ 81 / 20 := by
  have h1 : 0 < 1 - 2 * c := by linarith
  have h2 : 0 < (1 - 2 * c) ^ 2 * (1 + 2 * c) := by positivity
  refine ⟨div_nonneg (by linarith) h2.le, ?_⟩
  rw [height, div_mul_eq_mul_div, div_le_iff₀ h2]
  nlinarith [mul_nonneg h0.le (sq_nonneg (c - 47 / 200)), sq_nonneg (c - 47 / 200)]

/-- The sums over the edges of one variable, in numbers. -/
theorem quarter_sums {A S : ℝ} (h : 1 / 2 * A + S < 1) (h1 : S ≤ 5 / 16) : A ≤ 16 / 5 * max (1 / 2) (1 - 2 * S) ∧ A ≤ 11 / 3 * (1 - 2 * S) ∧ 0 < 1 - 2 * S := by
  refine ⟨?_, by linarith, by linarith⟩
  rcases le_total A (8 / 5) with h2 | h2
  · linarith [le_max_left (1 / 2) (1 - 2 * S)]
  · linarith [le_max_right (1 / 2) (1 - 2 * S)]

/-! ### The graph -/

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I}
variable {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {c : ι → ℝ} {x : Messages m s t}

/-- **The weight**, one matrix for each end of an edge. -/
noncomputable def weigh (c : ι → ℝ) (x : Messages m s t) : Module.End ℂ (Potentials m s t) where
  toFun Z := (fun i => ((height (c i) * (1 - 4 * c i) : ℝ) : ℂ) • Z.1 i + ((height (c i) * (8 * c i) : ℝ) : ℂ) • (atStart (ones m) x i *ᵥ Z.1 i),
    fun i => ((height (c i) * (1 - 4 * c i) : ℝ) : ℂ) • Z.2 i + ((height (c i) * (8 * c i) : ℝ) : ℂ) • (atEnd (ones m) x i *ᵥ Z.2 i))
  map_add' X Y := by
    refine Prod.ext (funext fun i => ?_) (funext fun i => ?_) <;> simp only [Prod.fst_add, Prod.snd_add, Pi.add_apply, mulVec_add, smul_add] <;> abel
  map_smul' z X := by
    refine Prod.ext (funext fun i => ?_) (funext fun i => ?_) <;> simp only [Prod.smul_fst, Prod.smul_snd, Pi.smul_apply, mulVec_smul, smul_add, RingHom.id_apply, smul_comm _ z]

/-- One end of the weight, in a product. -/
theorem weigh_dot {n : Type*} [Fintype n] {P : Matrix n n ℂ} (a b : ℝ) (y w : n → ℂ) : (star ((a : ℂ) • y + (b : ℂ) • (P *ᵥ y)) ⬝ᵥ w).re = a * (star y ⬝ᵥ w).re + b * (star (P *ᵥ y) ⬝ᵥ w).re := by
  simp only [star_add, add_dotProduct, Complex.add_re, star_smul, smul_dotProduct, Complex.star_def, Complex.conj_ofReal, smul_eq_mul, Complex.re_ofReal_mul]

/-- One end of the weight is symmetric. -/
theorem weigh_symm {n : Type*} [Fintype n] {P : Matrix n n ℂ} (hP : P.IsHermitian) (a b : ℝ) (y w : n → ℂ) : (star ((a : ℂ) • y + (b : ℂ) • (P *ᵥ y)) ⬝ᵥ w).re = (star ((a : ℂ) • w + (b : ℂ) • (P *ᵥ w)) ⬝ᵥ y).re := by
  rw [weigh_dot, weigh_dot, re_star y w, show (star (P *ᵥ y) ⬝ᵥ w).re = (star (P *ᵥ w) ⬝ᵥ y).re from (real_symm hP y w).trans (re_star _ _)]

/-- One end of the weight, in length. -/
theorem weigh_len {n : Type*} [Fintype n] [DecidableEq n] {P : Matrix n n ℂ} {c : ℝ} (h0 : 0 < c) (h : c ≤ 1 / 4) (hP : P.PosDef) (p1 : ((1 / 2 : ℝ) : ℂ) • 1 ≤ P) (p2 : P ≤ 1) (y : n → ℂ) :
    len2 (((height c * (1 - 4 * c) : ℝ) : ℂ) • y + ((height c * (8 * c) : ℝ) : ℂ) • (P *ᵥ y)) ≤ (81 / 20) ^ 2 * len2 y := by
  obtain ⟨a1, a2⟩ := height_le h0 h
  have h1 : len (P *ᵥ y) ≤ len y := by
    have b1 := between hP.isHermitian (fun x => by linarith [form_ge p1 x]) (form_le p2) y
    have b2 := form_le p2 y
    simp only [map_sub, map_smul, LinearMap.sub_apply, LinearMap.smul_apply, smul_eq_mul, pairing_apply, real_apply, len2_eq, re_star (P *ᵥ y) y] at b1
    rw [rf] at b2
    refine le_of_sq_le_sq ?_ (len_nonneg _)
    rw [len_sq, len_sq]; linarith
  have h2 : len (((height c * (1 - 4 * c) : ℝ) : ℂ) • y + ((height c * (8 * c) : ℝ) : ℂ) • (P *ᵥ y)) ≤ 81 / 20 * len y := by
    refine (len_add _ _).trans ?_
    rw [len_smul, len_smul, Complex.norm_real, Complex.norm_real, Real.norm_of_nonneg (mul_nonneg a1 (by linarith)), Real.norm_of_nonneg (mul_nonneg a1 (by linarith))]
    have b1 := mul_le_mul_of_nonneg_left h1 (mul_nonneg a1 (by linarith : 0 ≤ 8 * c))
    have b2 := mul_le_mul_of_nonneg_right a2 (len_nonneg y)
    linarith
  rw [← len_sq, ← len_sq, ← mul_pow]
  exact pow_le_pow_left₀ (len_nonneg _) h2 2

omit [DecidableEq ι] in
/-- **The energy is large enough on the diagonal**: the edges add up. -/
theorem lower (h : Settled R x) (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 1 / 4) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (hM : (mixed s t R c).PosSemidef) (a1 : ∀ i, ((1 / 2 : ℝ) : ℂ) • 1 ≤ atStart (ones m) x i)
    (b1 : ∀ i, ((1 / 2 : ℝ) : ℂ) • 1 ≤ atEnd (ones m) x i) (a2 : ∀ i, atStart (ones m) x i ≤ 1) (b2 : ∀ i, atEnd (ones m) x i ≤ 1) (Z : Potentials m s t) :
    13 / 50 * ‖scaled c Z‖ ^ 2 ≤ force R c x (scaled c ∘ₗ weigh c x) Z Z := by
  obtain ⟨μ, hμ⟩ : ∃ μ, μ = belief x Z := ⟨_, rfl⟩
  have key := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => ends_weight (hc0 i) (hc i) (h.start i) (h.finish i) (a1 i) (b1 i) (a2 i) (b2 i) (hR i) (h.solved Z i).1 (h.solved Z i).2
    (μ := μ (s i)) (μ' := μ (t i)) (v := (atStart (ones m) x i)⁻¹ *ᵥ (R i *ᵥ μ (t i))) (v' := (atEnd (ones m) x i)⁻¹ *ᵥ ((R i)ᴴ *ᵥ μ (s i)))
    (u := (atStart (ones m) x i)⁻¹ *ᵥ (loadPot Z (s i) - Z.1 i)) (u' := (atEnd (ones m) x i)⁻¹ *ᵥ (loadPot Z (t i) - Z.2 i))
    (by rw [mulVec_mulVec, mul_nonsing_inv _ (VectorLoop.det_unit (h.start i)), one_mulVec]) (by rw [mulVec_mulVec, mul_nonsing_inv _ (VectorLoop.det_unit (h.finish i)), one_mulVec])
    (by rw [mulVec_mulVec, mul_nonsing_inv _ (VectorLoop.det_unit (h.start i)), one_mulVec, (h.messages i μ).1, hμ, (h.cavity Z i).1]; abel)
    (by rw [mulVec_mulVec, mul_nonsing_inv _ (VectorLoop.det_unit (h.finish i)), one_mulVec, (h.messages i μ).2, hμ, (h.cavity Z i).2]; abel)
  simp only [(h.messages _ μ).1, (h.messages _ μ).2, ← (step_ends Z _).1, ← (step_ends Z _).2] at key
  have p1 := load_sum (answer R x Z) μ
  have p2 := h.balance (c := c) Z hμ
  have p5 : 0 ≤ rf (mixed s t R c) (fun z => μ z.1 z.2) (fun z => μ z.1 z.2) := hM.re_dotProduct_nonneg _
  have p6 : (inner ℂ (scaled c (spread c x Z)) (scaled c (reply R x Z)) : ℂ).re = ∑ v, (star (μ v) ⬝ᵥ loadPot (answer R x Z) v).re := by rw [hμ]; exact (seen_eq hc0 Z (answer R x Z)).symm
  have p7 : 13 / 50 * ‖scaled c Z‖ ^ 2 = ∑ i, 13 / 50 / c i * (len2 (Z.1 i) + len2 (Z.2 i)) := by
    rw [scaled_sq hc0, SingleRate.size, Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
  obtain ⟨V, hV⟩ : ∃ V, V = Z - homog (ones m) R x Z := ⟨_, rfl⟩
  have p8 : (inner ℂ ((scaled c ∘ₗ weigh c x) Z) (scaled c V) : ℂ).re = ∑ i, height (c i) / c i * ((1 - 4 * c i) * ((star (Z.1 i) ⬝ᵥ V.1 i).re + (star (Z.2 i) ⬝ᵥ V.2 i).re) +
      8 * c i * ((star (atStart (ones m) x i *ᵥ Z.1 i) ⬝ᵥ V.1 i).re + (star (atEnd (ones m) x i *ᵥ Z.2 i) ⬝ᵥ V.2 i).re)) := by
    rw [LinearMap.comp_apply, scaled_inner hc0]
    refine Finset.sum_congr rfl fun i _ => ?_
    have e1 : (star ((weigh c x Z).1 i) ⬝ᵥ V.1 i).re = _ := weigh_dot _ _ _ _
    have e2 : (star ((weigh c x Z).2 i) ⬝ᵥ V.2 i).re = _ := weigh_dot _ _ _ _
    rw [e1, e2]; ring
  rw [force, ← hV, p6, p1, p7, p8]
  rw [← hV] at key
  refine key.trans ?_
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, p2]
  simp only [answer]; linarith

omit [DecidableEq ι] in
/-- **The form with this weight is an energy.** -/
theorem quarter_energy (h : Settled R x) (h0 : 0 ≤ x) (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 1 / 4) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (hM : (mixed s t R c).PosDef) (a1 : ∀ i, ((1 / 2 : ℝ) : ℂ) • 1 ≤ atStart (ones m) x i)
    (b1 : ∀ i, ((1 / 2 : ℝ) : ℂ) • 1 ≤ atEnd (ones m) x i) (a2 : ∀ i, atStart (ones m) x i ≤ 1) (b2 : ∀ i, atEnd (ones m) x i ≤ 1)
    (hU : ∀ V, ‖scaled c (spread c x V)‖ ≤ 11 / 3 * ‖scaled c V‖) (hV : ∀ V, ‖scaled c (reply R x V)‖ ≤ 2 * ‖scaled c V‖) (hA : ∀ V, ‖scaled c (homog (ones m) R x V)‖ ≤ 16 / 5 * ‖scaled c V‖)
    (small : ∀ η : ℝ, 0 < η → η ≤ 1 / 15 → ∀ V, Tendsto (fun k => (((1 - (η : ℂ)) • 1 + (η : ℂ) • homog (ones m) R x : Module.End ℂ (Potentials m s t)) ^ k) V) atTop (𝓝 0)) :
    Energy (scaled c) (homog (ones m) R x) (force R c x (scaled c ∘ₗ weigh c x)) (13 / 50) (487 / 20) := by
  refine energy h h0 hc0 hR hM (by norm_num) (l := 81 / 20) (by norm_num) hU hV hA small (fun X Y => ?_) (fun Z => ?_) (lower h hc0 hc hR hM.posSemidef a1 b1 a2 b2) (by norm_num) (by norm_num) (θ := 1 / 500) (by norm_num) (by norm_num)
      (by norm_num)
  · rw [LinearMap.comp_apply, LinearMap.comp_apply, scaled_inner hc0, scaled_inner hc0]
    refine Finset.sum_congr rfl fun i _ => ?_
    have e1 : (star ((weigh c x X).1 i) ⬝ᵥ Y.1 i).re = (star ((weigh c x Y).1 i) ⬝ᵥ X.1 i).re := weigh_symm (h.start i).isHermitian _ _ _ _
    have e2 : (star ((weigh c x X).2 i) ⬝ᵥ Y.2 i).re = (star ((weigh c x Y).2 i) ⬝ᵥ X.2 i).re := weigh_symm (h.finish i).isHermitian _ _ _ _
    rw [e1, e2]
  · refine le_of_sq_le_sq ?_ (by positivity)
    rw [LinearMap.comp_apply, mul_pow, scaled_sq hc0, scaled_sq hc0, SingleRate.size, SingleRate.size, Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [← mul_div_assoc, mul_add]
    exact div_le_div_of_nonneg_right (add_le_add (weigh_len (hc0 i) (hc i) (h.start i) (a1 i) (a2 i) (Z.1 i)) (weigh_len (hc0 i) (hc i) (h.finish i) (b1 i) (b2 i) (Z.2 i))) (hc0 i).le

/-- **The damping `1 / 160` for single updates, for couplings up to `1 / 4`.** The matrix `R i` of the edge `i` has the bound `c i ≤ 1 / 4`, at each end of an edge the squares of the other bounds add up to at most `1 / 4`, and `mixed s t
R c` is
positive definite, however close it is to a matrix that is not. Then every damping `η` up to `1 / 160` is small enough for updates of one message at a time, in rounds of any order: the precisions from zero and the potentials from every
start
converge, and the means tend to the solution `μ` of `J μ = h`, where `J` is the joint precision. At the limit of the precisions there is an energy `W`, the same for all dampings and orders, that every round makes smaller by a factor `q < 1`
that does not depend on the order. -/
theorem quarter_damping [∀ v, Nonempty (m v)] (hst : ∀ i, s i ≠ t i) (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 1 / 4) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (h1 : ∀ i, around s t (fun j => c j ^ 2) (s i) - c i ^ 2 ≤ 1 / 4)
    (h2 : ∀ i, around s t (fun j => c j ^ 2) (t i) - c i ^ 2 ≤ 1 / 4) (hM : (mixed s t R c).PosDef) :
    (whole s t (ones m) R).PosDef ∧ ∃ x : Messages m s t, (∀ v, (ones m v - load x v).PosDef) ∧ ∃ W : Potentials m s t → ℝ, (∀ V, V ≠ 0 → 0 < W V) ∧ ∀ h : ∀ v, m v → ℂ, ∃ (ν : Potentials m s t) (μ : ∀ v, m v → ℂ),
      (whole s t (ones m) R *ᵥ fun z => μ z.1 z.2) = (fun z => h z.1 z.2) ∧ ∀ η : ℝ, 0 < η → η ≤ 1 / 160 →
        (∀ j : ℕ → ι ⊕ ι, Rounds j → ∀ κ, Tendsto (singles (ones m) R h η j (0, κ)) atTop (𝓝 (x, ν)) ∧
          ∀ v, Tendsto (fun τ => mean (ones m) h (singles (ones m) R h η j (0, κ) τ).1 (singles (ones m) R h η j (0, κ) τ).2 v) atTop (𝓝 (μ v))) ∧
        ∃ q : ℝ, 0 ≤ q ∧ q < 1 ∧ ∀ j : ℕ → ι ⊕ ι, Rounds j → ∀ κ k, W ((singles (ones m) R h η j (x, κ) (k * Fintype.card (ι ⊕ ι))).2 - ν) ≤ q ^ k * W (κ - ν) := by
  have hc' : ∀ i, c i ≤ 7 / 20 := fun i => (hc i).trans (by norm_num)
  have hJ := whole_pos hc0 hR hM
  obtain ⟨x, a1, a2, a3, a4, hb⟩ := precisions hc0 hc' hR h1 h2
  have full : ∀ η : ℝ, 0 < η → η ≤ 1 / 15 → ∀ V, Tendsto (fun k => (((1 - (η : ℂ)) • 1 + (η : ℂ) • homog (ones m) R x : Module.End ℂ (Potentials m s t)) ^ k) V) atTop (𝓝 0) := by
    obtain ⟨-, y, b1, -, -, -, b5⟩ := damping_vector hst hc0 hc' hR h1 h2 hM
    rw [tendsto_nhds_unique b1 a1] at b5
    obtain ⟨ν, ⟨b6, b7⟩, -⟩ := b5 0
    exact fun η η0 η1 => (damp_iff (nextPot_eq b6) η).1 (b7 η η0 η1)
  -- the numbers at each variable
  have hS : ∀ v, around s t (fun j => c j ^ 2) v ≤ 5 / 16 := fun v => by
    have h4 : ∀ i, c i ^ 2 ≤ 1 / 16 := fun i => by nlinarith [hc0 i, hc i]
    by_cases h : ∃ i, s i = v ∨ t i = v
    · obtain ⟨i, rfl | rfl⟩ := h
      · linarith [h1 i, h4 i]
      · linarith [h2 i, h4 i]
    · push Not at h
      rw [around, Finset.sum_eq_zero fun i _ => by rw [ite_eq_right (h i).1, ite_eq_right (h i).2, add_zero]]; norm_num
  have hd := fun v => quarter_sums (A := around s t c v) (by
    have e : around s t (fun i => c i * (1 / 2 + c i)) v = 1 / 2 * around s t c v + around s t (fun j => c j ^ 2) v := by
      simp only [around, Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by split_ifs <;> ring
    rw [← e]; exact mixed_diag hst hM v) (hS v)
  -- the precisions
  have k1 : ∀ i, ((1 / 2 : ℝ) : ℂ) • 1 ≤ atStart (ones m) x i := fun i => (smul_one_le (by linarith [h1 i])).trans (hb.start i)
  have k2 : ∀ i, ((1 / 2 : ℝ) : ℂ) • 1 ≤ atEnd (ones m) x i := fun i => (smul_one_le (by linarith [h2 i])).trans (hb.finish i)
  have hx : Settled R x := ⟨a2, a4, fun i => (cavity_pos a3 a4 i).1, fun i => (cavity_pos a3 a4 i).2⟩
  have hl : Lows s t x fun v => max (1 / 2) (1 - 2 * around s t (fun j => c j ^ 2) v) := by
    have mx : ∀ {n : Type _} [Fintype n] [DecidableEq n] {P : Matrix n n ℂ} {a b d : ℝ}, (a : ℂ) • 1 ≤ P → (b : ℂ) • 1 ≤ P → d ≤ b → ((max a d : ℝ) : ℂ) • 1 ≤ P := fun {_ _ _ _ a _ d} ha hb hd => by
      rcases max_choice a d with h | h <;> rw [h]
      · exact ha
      · exact (smul_one_le hd).trans hb
    exact ⟨fun i => ⟨hx.start i, mx (k1 i) (hb.start i) (by linarith [sq_nonneg (c i)])⟩, fun i => ⟨hx.finish i, mx (k2 i) (hb.finish i) (by linarith [sq_nonneg (c i)])⟩⟩
  have hB := belief_large hc0 hR a2 k1 k2
  -- the energy
  have hP := crude hc0 (fun v => lt_max_of_lt_left (by norm_num)) (fun v _ => (hd v).1) hR hl
  have hE := quarter_energy hx a3 hc0 hc hR hM k1 k2 hb.start_le hb.finish_le (hx.spread_le hc0 (by norm_num) (fun v => (hd v).2.2) hB fun v _ => (hd v).2.1)
    (hx.answer_le hc0 (by norm_num) (fun i => by linarith [hc i]) (fun i => by linarith [hc i]) hR k1 k2) hP.sweep full
  exact ⟨hJ, x, a4, from_energy hc0 hJ a1 a2 a3 a4 (by norm_num) hP hE (by norm_num) (by norm_num)⟩

end Lenticulum.QuarterDamping
