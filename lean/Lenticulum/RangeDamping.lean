import Lenticulum.RangeEdge
import Lenticulum.WideDamping

/-!
# The damping `1 / 2500` for single updates, for couplings up to `7 / 20`

`WideDamping.lean` has the far smaller damping `1 / 10 ^ 8` for these couplings, because its weight in the energy is only known to exist. `QuarterDamping.lean` has an explicit weight and `1 / 500`, for couplings up to `1 / 4`. The weight is
explicit here too: `weigh` multiplies the two messages of an edge by the matrix `RangeEdge.weight`, which mixes the two ends.

* `ends_weight`, `ends_len`: the inequality for one edge between two variables and the size of the weight, from `RangeEdge.lean`.
* `lower`: the edges add up.
* `range_damping`: every damping up to `1 / 2500` works.
-/

open Matrix Filter Topology
open scoped ComplexOrder MatrixOrder

namespace Lenticulum.RangeDamping

open DampingEdge GraphExistence GraphMeans MeanConvergence DampingVector SingleUpdates SingleRate FixedDamping WideDamping QuarterEdge RangeEdge

/-! ### One edge -/

section Ends

variable {n k : Type*} [Fintype n] [Fintype k] [DecidableEq n] [DecidableEq k] {A : Matrix n n ℂ} {B : Matrix k k ℂ} {M : Matrix n k ℂ} {c : ℝ}

/-- **The inequality for one edge** between two variables. -/
theorem ends_weight (hc : 0 < c) (h : c ≤ 7 / 20) (hA : A.PosDef) (hB : B.PosDef) (a1 : ((1 / 2 : ℝ) : ℂ) • 1 ≤ A) (b1 : ((1 / 2 : ℝ) : ℂ) • 1 ≤ B) (a2 : A ≤ 1) (b2 : B ≤ 1) (hM : Mᴴ * M ≤ ((c ^ 2 : ℝ) : ℂ) • 1)
    {μ z w v u : n → ℂ} {μ' z' w' v' u' : k → ℂ} (w1 : A *ᵥ w = z + M *ᵥ w') (w2 : B *ᵥ w' = z' + Mᴴ *ᵥ w) (v1 : A *ᵥ v = M *ᵥ μ') (v2 : B *ᵥ v' = Mᴴ *ᵥ μ) (u1 : A *ᵥ u = A *ᵥ μ - M *ᵥ v' - z)
    (u2 : B *ᵥ u' = B *ᵥ μ' - Mᴴ *ᵥ v - z') :
    1 / 5 / c * (len2 z + len2 z') ≤ (star μ ⬝ᵥ (z + M *ᵥ w')).re + (star μ' ⬝ᵥ (z' + Mᴴ *ᵥ w)).re +
      1 / c * (star (weight (fromBlocks A 0 0 B) (fromBlocks 0 M Mᴴ 0) c *ᵥ Sum.elim z z') ⬝ᵥ Sum.elim (z + M *ᵥ u') (z' + Mᴴ *ᵥ u)).re +
      7 * (c * (1 / 2 + c) * (len2 μ + len2 μ') - 2 * ((1 / 2 - c) * (star μ ⬝ᵥ (M *ᵥ μ')).re) - ((star μ ⬝ᵥ (M *ᵥ v')).re + (star μ' ⬝ᵥ (Mᴴ *ᵥ v)).re) - ((star μ ⬝ᵥ z).re + (star μ' ⬝ᵥ z').re)) := by
  have split : ∀ x : n ⊕ k → ℂ, x = Sum.elim (x ∘ Sum.inl) (x ∘ Sum.inr) := fun x => (Sum.elim_comp_inl_inr x).symm
  have key := edge_weight (P := fromBlocks A 0 0 B) (K := fromBlocks 0 M Mᴴ 0) hc h (diag_pos hA hB).isHermitian (IsHermitian.fromBlocks (by simp) rfl (by simp)) (fun x => by linarith [form_ge (diag_ge a1 b1) x])
    (fun x => by rw [split x, rf, diag_elim, dot_elim, len2_elim]; exact add_le_add (form_le a2 _) (form_le b2 _))
    (fun x => by rw [← len_sq, ← len_sq, ← mul_pow]; exact pow_le_pow_left₀ (len_nonneg _) (swap_le hc hM x) 2) (μ := Sum.elim μ μ') (z := Sum.elim z z') (w := Sum.elim w w') (v := Sum.elim v v') (u := Sum.elim u u')
    (by rw [diag_elim, swap_elim, add_elim, w1, w2]) (by rw [diag_elim, swap_elim, v1, v2]) (by rw [diag_elim, diag_elim, swap_elim, sub_elim, sub_elim, u1, u2])
  rw [rf] at key
  simp only [swap_elim, add_elim, dot_elim, len2_elim, re_adjoint M μ μ'] at key
  refine key.trans_eq ?_
  ring

/-- The size of the weight on one edge. -/
theorem ends_len (hc : 0 < c) (h : c ≤ 7 / 20) (hA : A.PosDef) (hB : B.PosDef) (a1 : ((1 / 2 : ℝ) : ℂ) • 1 ≤ A) (b1 : ((1 / 2 : ℝ) : ℂ) • 1 ≤ B) (a2 : A ≤ 1) (b2 : B ≤ 1) (hM : Mᴴ * M ≤ ((c ^ 2 : ℝ) : ℂ) • 1) (z : n → ℂ) (z' : k → ℂ) :
    len2 (weight (fromBlocks A 0 0 B) (fromBlocks 0 M Mᴴ 0) c *ᵥ Sum.elim z z') ≤ 18 ^ 2 * (len2 z + len2 z') := by
  have split : ∀ x : n ⊕ k → ℂ, x = Sum.elim (x ∘ Sum.inl) (x ∘ Sum.inr) := fun x => (Sum.elim_comp_inl_inr x).symm
  rw [← len2_elim]
  exact weight_len hc h (diag_pos hA hB).isHermitian (IsHermitian.fromBlocks (by simp) rfl (by simp)) (fun x => by linarith [form_ge (diag_ge a1 b1) x])
    (fun x => by rw [split x, rf, diag_elim, dot_elim, len2_elim]; exact add_le_add (form_le a2 _) (form_le b2 _))
    (fun x => by rw [← len_sq, ← len_sq, ← mul_pow]; exact pow_le_pow_left₀ (len_nonneg _) (swap_le hc hM x) 2) _

end Ends

/-! ### The graph -/

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I}
variable {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {c : ι → ℝ} {x : Messages m s t}

/-- The weight of the edge `i`, one matrix for both ends together. -/
noncomputable def edge (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (c : ι → ℝ) (x : Messages m s t) (i : ι) : Matrix (m (s i) ⊕ m (t i)) (m (s i) ⊕ m (t i)) ℂ :=
  weight (fromBlocks (atStart (ones m) x i) 0 0 (atEnd (ones m) x i)) (fromBlocks 0 (R i) (R i)ᴴ 0) (c i)

/-- **The weight** of all edges. -/
noncomputable def weigh (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (c : ι → ℝ) (x : Messages m s t) : Module.End ℂ (Potentials m s t) where
  toFun Z := (fun i => (edge R c x i *ᵥ Sum.elim (Z.1 i) (Z.2 i)) ∘ Sum.inl, fun i => (edge R c x i *ᵥ Sum.elim (Z.1 i) (Z.2 i)) ∘ Sum.inr)
  map_add' X Y := by
    refine Prod.ext (funext fun i => ?_) (funext fun i => ?_) <;> simp only [Prod.fst_add, Prod.snd_add, Pi.add_apply, ← add_elim, mulVec_add] <;> rfl
  map_smul' z X := by
    have e : ∀ i, Sum.elim (z • X.1 i) (z • X.2 i) = z • Sum.elim (X.1 i) (X.2 i) := fun i => by funext a; cases a <;> rfl
    refine Prod.ext (funext fun i => ?_) (funext fun i => ?_) <;> simp only [Prod.smul_fst, Prod.smul_snd, Pi.smul_apply, e, mulVec_smul, RingHom.id_apply] <;> rfl

omit [Fintype I] [DecidableEq ι] in
/-- The weight of one edge is symmetric. -/
theorem edge_symm (h : Settled R x) (i : ι) : (edge R c x i).IsHermitian := weight_symm (diag_pos (h.start i) (h.finish i)).isHermitian (IsHermitian.fromBlocks (by simp) rfl (by simp)) _

omit [Fintype I] [DecidableEq ι] in
/-- The weight of one edge, in a product. -/
theorem weigh_dot (Z V : Potentials m s t) (i : ι) : (star ((weigh R c x Z).1 i) ⬝ᵥ V.1 i).re + (star ((weigh R c x Z).2 i) ⬝ᵥ V.2 i).re = (star (edge R c x i *ᵥ Sum.elim (Z.1 i) (Z.2 i)) ⬝ᵥ Sum.elim (V.1 i) (V.2 i)).re := by
  rw [← dot_elim]
  exact congrArg (fun a => (star a ⬝ᵥ Sum.elim (V.1 i) (V.2 i)).re) (Sum.elim_comp_inl_inr (edge R c x i *ᵥ Sum.elim (Z.1 i) (Z.2 i)))

omit [Fintype I] [DecidableEq ι] in
/-- The weight of one edge, in length. -/
theorem weigh_sq (Z : Potentials m s t) (i : ι) : len2 ((weigh R c x Z).1 i) + len2 ((weigh R c x Z).2 i) = len2 (edge R c x i *ᵥ Sum.elim (Z.1 i) (Z.2 i)) := by
  rw [← len2_elim]; exact congrArg len2 (Sum.elim_comp_inl_inr (edge R c x i *ᵥ Sum.elim (Z.1 i) (Z.2 i)))

omit [DecidableEq ι] in
/-- **The energy is large enough on the diagonal**: the edges add up. -/
theorem lower (h : Settled R x) (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 7 / 20) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (hM : (mixed s t R c).PosSemidef) (a1 : ∀ i, ((1 / 2 : ℝ) : ℂ) • 1 ≤ atStart (ones m) x i)
    (b1 : ∀ i, ((1 / 2 : ℝ) : ℂ) • 1 ≤ atEnd (ones m) x i) (a2 : ∀ i, atStart (ones m) x i ≤ 1) (b2 : ∀ i, atEnd (ones m) x i ≤ 1) (Z : Potentials m s t) :
    1 / 5 * ‖scaled c Z‖ ^ 2 ≤ force R c x (scaled c ∘ₗ weigh R c x) Z Z := by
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
  have p7 : 1 / 5 * ‖scaled c Z‖ ^ 2 = ∑ i, 1 / 5 / c i * (len2 (Z.1 i) + len2 (Z.2 i)) := by
    rw [scaled_sq hc0, SingleRate.size, Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
  obtain ⟨V, hV⟩ : ∃ V, V = Z - homog (ones m) R x Z := ⟨_, rfl⟩
  have p8 : (inner ℂ ((scaled c ∘ₗ weigh R c x) Z) (scaled c V) : ℂ).re = ∑ i, 1 / c i * (star (edge R c x i *ᵥ Sum.elim (Z.1 i) (Z.2 i)) ⬝ᵥ Sum.elim (V.1 i) (V.2 i)).re := by
    rw [LinearMap.comp_apply, scaled_inner hc0]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [weigh_dot]; ring
  rw [force, ← hV, p6, p1, p7, p8]
  rw [← hV] at key
  refine key.trans ?_
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, p2]
  simp only [answer, edge]; linarith

omit [DecidableEq ι] in
/-- **The form with this weight is an energy.** -/
theorem range_energy (h : Settled R x) (h0 : 0 ≤ x) (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 7 / 20) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (hM : (mixed s t R c).PosDef) (a1 : ∀ i, ((1 / 2 : ℝ) : ℂ) • 1 ≤ atStart (ones m) x i)
    (b1 : ∀ i, ((1 / 2 : ℝ) : ℂ) • 1 ≤ atEnd (ones m) x i) (a2 : ∀ i, atStart (ones m) x i ≤ 1) (b2 : ∀ i, atEnd (ones m) x i ≤ 1)
    (hU : ∀ V, ‖scaled c (spread c x V)‖ ≤ 5 * ‖scaled c V‖) (hV : ∀ V, ‖scaled c (reply R x V)‖ ≤ 10 / 3 * ‖scaled c V‖) (hA : ∀ V, ‖scaled c (homog (ones m) R x V)‖ ≤ 16 / 5 * ‖scaled c V‖)
    (small : ∀ η : ℝ, 0 < η → η ≤ 1 / 15 → ∀ V, Tendsto (fun k => (((1 - (η : ℂ)) • 1 + (η : ℂ) • homog (ones m) R x : Module.End ℂ (Potentials m s t)) ^ k) V) atTop (𝓝 0)) :
    Energy (scaled c) (homog (ones m) R x) (force R c x (scaled c ∘ₗ weigh R c x)) (1 / 5) (1384 / 15) := by
  refine energy h h0 hc0 hR hM (by norm_num) (l := 18) (by norm_num) hU hV hA small (fun X Y => ?_) (fun Z => ?_) (lower h hc0 hc hR hM.posSemidef a1 b1 a2 b2) (by norm_num) (by norm_num) (θ := 1 / 2500) (by norm_num) (by norm_num)
      (by norm_num)
  · rw [LinearMap.comp_apply, LinearMap.comp_apply, scaled_inner hc0, scaled_inner hc0]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [weigh_dot, weigh_dot, re_star (edge R c x i *ᵥ Sum.elim (Y.1 i) (Y.2 i))]
    exact congrArg (· / c i) (real_symm (edge_symm h i) _ _)
  · refine le_of_sq_le_sq ?_ (by positivity)
    rw [LinearMap.comp_apply, mul_pow, scaled_sq hc0, scaled_sq hc0, SingleRate.size, SingleRate.size, Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    have key := ends_len (hc0 i) (hc i) (h.start i) (h.finish i) (a1 i) (b1 i) (a2 i) (b2 i) (hR i) (Z.1 i) (Z.2 i)
    rw [← mul_div_assoc]
    exact div_le_div_of_nonneg_right ((weigh_sq Z i).trans_le key) (hc0 i).le

/-- **The damping `1 / 2500` for single updates, for couplings up to `7 / 20`.** The hypotheses are those of `DampingVector.damping_vector`: the matrix `R i` of the edge `i` has the bound `c i ≤ 7 / 20`, at each end of an edge the squares of
the other bounds add up to at most `1 / 4`, and `mixed s t R c` is positive definite, however close it is to a matrix that is not. Then every damping `η` up to `1 / 2500` is small enough for updates of one message at a time, in rounds of
any order: the precisions from zero and the potentials from every start converge, and the means tend to the solution `μ` of `J μ = h`, where `J` is the joint precision. At the limit of the precisions there is an energy `W`, the same for all
dampings and orders, that every round makes smaller by a factor `q < 1` that does not depend on the order. -/
theorem range_damping [∀ v, Nonempty (m v)] (hst : ∀ i, s i ≠ t i) (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 7 / 20) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (h1 : ∀ i, around s t (fun j => c j ^ 2) (s i) - c i ^ 2 ≤ 1 / 4)
    (h2 : ∀ i, around s t (fun j => c j ^ 2) (t i) - c i ^ 2 ≤ 1 / 4) (hM : (mixed s t R c).PosDef) :
    (whole s t (ones m) R).PosDef ∧ ∃ x : Messages m s t, (∀ v, (ones m v - load x v).PosDef) ∧ ∃ W : Potentials m s t → ℝ, (∀ V, V ≠ 0 → 0 < W V) ∧ ∀ h : ∀ v, m v → ℂ, ∃ (ν : Potentials m s t) (μ : ∀ v, m v → ℂ),
      (whole s t (ones m) R *ᵥ fun z => μ z.1 z.2) = (fun z => h z.1 z.2) ∧ ∀ η : ℝ, 0 < η → η ≤ 1 / 2500 →
        (∀ j : ℕ → ι ⊕ ι, Rounds j → ∀ κ, Tendsto (singles (ones m) R h η j (0, κ)) atTop (𝓝 (x, ν)) ∧
          ∀ v, Tendsto (fun τ => mean (ones m) h (singles (ones m) R h η j (0, κ) τ).1 (singles (ones m) R h η j (0, κ) τ).2 v) atTop (𝓝 (μ v))) ∧
        ∃ q : ℝ, 0 ≤ q ∧ q < 1 ∧ ∀ j : ℕ → ι ⊕ ι, Rounds j → ∀ κ k, W ((singles (ones m) R h η j (x, κ) (k * Fintype.card (ι ⊕ ι))).2 - ν) ≤ q ^ k * W (κ - ν) := by
  have hJ := whole_pos hc0 hR hM
  obtain ⟨x, a1, a2, a3, a4, hb⟩ := precisions hc0 hc hR h1 h2
  have full : ∀ η : ℝ, 0 < η → η ≤ 1 / 15 → ∀ V, Tendsto (fun k => (((1 - (η : ℂ)) • 1 + (η : ℂ) • homog (ones m) R x : Module.End ℂ (Potentials m s t)) ^ k) V) atTop (𝓝 0) := by
    obtain ⟨-, y, b1, -, -, -, b5⟩ := damping_vector hst hc0 hc hR h1 h2 hM
    rw [tendsto_nhds_unique b1 a1] at b5
    obtain ⟨ν, ⟨b6, b7⟩, -⟩ := b5 0
    exact fun η η0 η1 => (damp_iff (nextPot_eq b6) η).1 (b7 η η0 η1)
  -- the numbers at each variable
  have hS : ∀ v, around s t (fun j => c j ^ 2) v ≤ 149 / 400 := fun v => by
    have h4 : ∀ i, c i ^ 2 ≤ 49 / 400 := fun i => by nlinarith [hc0 i, hc i]
    by_cases h : ∃ i, s i = v ∨ t i = v
    · obtain ⟨i, rfl | rfl⟩ := h
      · linarith [h1 i, h4 i]
      · linarith [h2 i, h4 i]
    · push Not at h
      rw [around, Finset.sum_eq_zero fun i _ => by rw [ite_eq_right (h i).1, ite_eq_right (h i).2, add_zero]]; norm_num
  have hd := fun v => sums (A := around s t c v) (by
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
  have hE := range_energy hx a3 hc0 hc hR hM k1 k2 hb.start_le hb.finish_le (hx.spread_le hc0 (by norm_num) (fun v => (hd v).2.2) hB fun v _ => (hd v).2.1)
    (hx.answer_le hc0 (by norm_num) (fun i => by linarith [hc i]) (fun i => by linarith [hc i]) hR k1 k2) hP.sweep full
  exact ⟨hJ, x, a4, from_energy hc0 hJ a1 a2 a3 a4 (by norm_num) hP hE (by norm_num) (by norm_num)⟩

end Lenticulum.RangeDamping
