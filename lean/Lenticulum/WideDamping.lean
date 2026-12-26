import Lenticulum.FixedDamping
import Lenticulum.WeightExists
import Lenticulum.WideEdge

/-!
# A damping of fixed size for single updates, for couplings up to `7 / 20`

`FixedDamping.lean` gives such a damping for couplings up to `1 / 8`, with an explicit weight in the energy. Here the couplings go up to `7 / 20`, the bound of `DampingVector.lean`, and the weight is not explicit.

* `frequency`: an inequality for the equation of an eigenvector with the eigenvalue `1 - i ω`, up to an error. It is the sum of the inequalities of `WideEdge.lean`.
* `weight`: by `WeightExists.lean` there is a weight `L` that makes the form `force` positive, with a bound for `L`.
* `gap`: the energy of such a form is positive, because damped full steps converge (`DampingVector.damping_vector`) and make it smaller.
* `wide_damping`: every damping up to `1 / 10 ^ 8` works. The number is far from the best one: the proof bounds the weight only roughly.
-/

open Matrix Filter Topology
open scoped ComplexOrder MatrixOrder

namespace Lenticulum.WideDamping

open DampingEdge GraphExistence GraphMeans MeanConvergence DampingVector SingleUpdates SingleRate FixedDamping

/-! ### One edge -/

section Ends

variable {n k : Type*} [Fintype n] [Fintype k] [DecidableEq n] [DecidableEq k] {A : Matrix n n ℂ} {B : Matrix k k ℂ} {M : Matrix n k ℂ} {c ω : ℝ}

/-- **The inequality for one edge** between two variables, at the frequency `ω`. -/
theorem ends_frequency (hc : 0 < c) (h : c ≤ 7 / 20) (hω : ω ≠ 0) (hA : A.PosDef) (hB : B.PosDef) (a1 : ((1 / 2 : ℝ) : ℂ) • 1 ≤ A) (b1 : ((1 / 2 : ℝ) : ℂ) • 1 ≤ B) (a2 : A ≤ 1) (b2 : B ≤ 1) (hM : Mᴴ * M ≤ ((c ^ 2 : ℝ) : ℂ) • 1)
    {μ z w v u e : n → ℂ} {μ' z' w' v' u' e' : k → ℂ} (w1 : A *ᵥ w = z + M *ᵥ w') (w2 : B *ᵥ w' = z' + Mᴴ *ᵥ w) (v1 : A *ᵥ v = M *ᵥ μ') (v2 : B *ᵥ v' = Mᴴ *ᵥ μ) (u1 : A *ᵥ u = A *ᵥ μ - M *ᵥ v' - z)
    (u2 : B *ᵥ u' = B *ᵥ μ' - Mᴴ *ᵥ v - z') (e1 : z + M *ᵥ u' + e = ((ω : ℂ) * Complex.I) • z) (e2 : z' + Mᴴ *ᵥ u + e' = ((ω : ℂ) * Complex.I) • z') :
    1 / 128 / c * (len2 z + len2 z') ≤ (star μ ⬝ᵥ (z + M *ᵥ w')).re + (star μ' ⬝ᵥ (z' + Mᴴ *ᵥ w)).re + 2049 / c * (len2 e + len2 e') +
      16 * (c * (1 / 2 + c) * (len2 μ + len2 μ') - 2 * ((1 / 2 - c) * (star μ ⬝ᵥ (M *ᵥ μ')).re) - ((star μ ⬝ᵥ (M *ᵥ v')).re + (star μ' ⬝ᵥ (Mᴴ *ᵥ v)).re) - ((star μ ⬝ᵥ z).re + (star μ' ⬝ᵥ z').re)) := by
  have split : ∀ x : n ⊕ k → ℂ, x = Sum.elim (x ∘ Sum.inl) (x ∘ Sum.inr) := fun x => (Sum.elim_comp_inl_inr x).symm
  have key := WideEdge.edge_frequency (P := fromBlocks A 0 0 B) (K := fromBlocks 0 M Mᴴ 0) hc h hω (diag_pos hA hB) (IsHermitian.fromBlocks (by simp) rfl (by simp)) (fun x => by linarith [form_ge (diag_ge a1 b1) x])
    (fun x => by rw [split x, rf, diag_elim, dot_elim, len2_elim]; exact add_le_add (form_le a2 _) (form_le b2 _))
    (fun x => (re_len _ _).trans ((mul_le_mul_of_nonneg_left (swap_le hc hM x) (len_nonneg x)).trans_eq (by rw [← len_sq]; ring))) (μ := Sum.elim μ μ') (z := Sum.elim z z') (w := Sum.elim w w') (v := Sum.elim v v')
    (u := Sum.elim u u') (e := Sum.elim e e') (by rw [diag_elim, swap_elim, add_elim, w1, w2]) (by rw [diag_elim, swap_elim, v1, v2]) (by rw [diag_elim, diag_elim, swap_elim, sub_elim, sub_elim, u1, u2])
    (by rw [swap_elim, add_elim, add_elim, e1, e2]; funext i; cases i <;> rfl)
  rw [rf] at key
  simp only [swap_elim, add_elim, dot_elim, len2_elim, re_adjoint M μ μ'] at key
  refine key.trans_eq ?_
  ring

end Ends

/-! ### The energy of a damped full step -/

section Gap

variable {E H : Type*} [AddCommGroup E] [Module ℂ E] [NormedAddCommGroup H] [InnerProductSpace ℂ H] {Φ : E →ₗ[ℂ] H} {f : Module.End ℂ E} {g : E → E → ℝ} {a G : ℝ}

/-- **The energy is positive.** A damped full step makes it smaller, and the damped full steps tend to zero. -/
theorem gap (addl : ∀ x y z, g (x + y) z = g x z + g y z) (addr : ∀ x y z, g x (y + z) = g x y + g x z) (smull : ∀ (r : ℝ) x z, g ((r : ℂ) • x) z = r * g x z) (smulr : ∀ (r : ℝ) x z, g x ((r : ℂ) • z) = r * g x z)
    (symm : ∀ x y, g x (y - f y) = g y (x - f x)) (lower : ∀ z, a * ‖Φ z‖ ^ 2 ≤ g z z) (G0 : 0 ≤ G) (upper : ∀ x z, |g x z| ≤ G * (‖Φ x‖ * ‖Φ z‖)) (sweep : ∀ v, ‖Φ (f v)‖ ≤ 16 / 5 * ‖Φ v‖) {η : ℝ} (h0 : 0 < η) (h1 : 21 / 5 * G * η < 2 * a)
    (small : ∀ v, Tendsto (fun k => ‖Φ (((1 - (η : ℂ)) • 1 + (η : ℂ) • f : Module.End ℂ E) ^ k • v)‖) atTop (𝓝 0)) (large : ∃ C : ℝ, 0 ≤ C ∧ ∀ v, ‖Φ v‖ ≤ C * ‖Φ (v - f v)‖) : ∃ C : ℝ, 0 < C ∧ ∀ x, ‖Φ x‖ ^ 2 ≤ C * g x (x - f x) := by
  obtain ⟨S, hS⟩ : ∃ S : Module.End ℂ E, S = (1 - (η : ℂ)) • 1 + (η : ℂ) • f := ⟨_, rfl⟩
  obtain ⟨δ, hδ⟩ : ∃ δ, δ = η * (2 * a - 21 / 5 * G * η) := ⟨_, rfl⟩
  have δ0 : 0 < δ := by rw [hδ]; exact mul_pos h0 (by linarith)
  have dif : ∀ v, ‖Φ (v - f v)‖ ≤ 21 / 5 * ‖Φ v‖ := fun v => by rw [map_sub]; linarith [norm_sub_le (Φ v) (Φ (f v)), sweep v]
  have one : ∀ v, g (S v) (S v - f (S v)) ≤ g v (v - f v) - δ * ‖Φ (v - f v)‖ ^ 2 := fun v => by
    obtain ⟨w, hw⟩ : ∃ w, w = v - f v := ⟨_, rfl⟩
    have e1 : S v = v + ((-η : ℝ) : ℂ) • w := by
      rw [hS, hw]; simp only [LinearMap.add_apply, LinearMap.smul_apply, one_apply_eq_self]; push_cast; module
    have e2 : S v - f (S v) = w + ((-η : ℝ) : ℂ) • (w - f w) := by rw [e1, map_add, map_smul, smul_sub]; nth_rewrite 3 [hw]; abel
    have e3 : g v (w - f w) = g w w := by rw [symm v w, ← hw]
    rw [e2, e1, addl, addr, addr, smull, smulr, smull, smulr, e3, ← hw]
    have a1 := (le_abs_self _).trans (upper w (w - f w))
    have a2 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (dif w) (norm_nonneg (Φ w))) G0
    have a3 := mul_le_mul_of_nonneg_left (a1.trans a2) (sq_nonneg η)
    have a4 := mul_le_mul_of_nonneg_left (lower w) h0.le
    rw [hδ]; linarith
  have pos : ∀ v, 0 ≤ g v (v - f v) := fun v => by
    have mono : ∀ k : ℕ, g ((S ^ k) v) ((S ^ k) v - f ((S ^ k) v)) ≤ g v (v - f v) := fun k => by
      induction k with
      | zero => exact le_rfl
      | succ k ih =>
        have := one ((S ^ k) v)
        rw [pow_succ', mul_apply_eq_comp]
        have : 0 ≤ δ * ‖Φ ((S ^ k) v - f ((S ^ k) v))‖ ^ 2 := by positivity
        linarith
    have lim : Tendsto (fun k => -(G * (21 / 5) * ‖Φ ((S ^ k) v)‖ ^ 2)) atTop (𝓝 0) := by
      have h2 := small v
      rw [← hS] at h2
      simpa using ((h2.pow 2).const_mul (G * (21 / 5))).neg
    refine le_of_tendsto lim (Eventually.of_forall fun k => ?_)
    have a1 := (abs_le.1 (upper ((S ^ k) v) ((S ^ k) v - f ((S ^ k) v)))).1
    have a2 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (dif ((S ^ k) v)) (norm_nonneg (Φ ((S ^ k) v)))) G0
    have := mono k
    linarith
  obtain ⟨C, C0, hC⟩ := large
  refine ⟨C ^ 2 / δ + 1, by positivity, fun v => ?_⟩
  have b1 := one v
  have b2 := pos (S v)
  have b3 := pos v
  have b4 := pow_le_pow_left₀ (norm_nonneg _) (hC v) 2
  rw [mul_pow] at b4
  have b5 := mul_le_mul_of_nonneg_left (by linarith : δ * ‖Φ (v - f v)‖ ^ 2 ≤ g v (v - f v)) (by positivity : 0 ≤ C ^ 2 / δ)
  have b6 : C ^ 2 / δ * (δ * ‖Φ (v - f v)‖ ^ 2) = C ^ 2 * ‖Φ (v - f v)‖ ^ 2 := by field_simp
  linarith

end Gap

/-! ### The graph -/

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I}
variable {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {c : ι → ℝ} {x : Messages m s t}

/-- The means, times the coupling, at both ends of all edges. -/
noncomputable def spread (c : ι → ℝ) (x : Messages m s t) : Module.End ℂ (Potentials m s t) where
  toFun X := (fun i => (c i : ℂ) • belief x X (s i), fun i => (c i : ℂ) • belief x X (t i))
  map_add' X Y := by
    refine Prod.ext (funext fun i => ?_) (funext fun i => ?_) <;> simp only [belief_add, smul_add] <;> rfl
  map_smul' z X := by
    refine Prod.ext (funext fun i => ?_) (funext fun i => ?_) <;> simp only [belief_smul, smul_comm _ z] <;> rfl

/-- `answer` as a linear map. -/
noncomputable def reply (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (x : Messages m s t) : Module.End ℂ (Potentials m s t) where
  toFun := answer R x
  map_add' := answer_add
  map_smul' := answer_smul

omit [DecidableEq ι] in
/-- **The inequality at the frequency `ω`**: the edges add up. -/
theorem frequency (h : Settled R x) (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 7 / 20) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (hM : (mixed s t R c).PosSemidef) (a1 : ∀ i, ((1 / 2 : ℝ) : ℂ) • 1 ≤ atStart (ones m) x i)
    (b1 : ∀ i, ((1 / 2 : ℝ) : ℂ) • 1 ≤ atEnd (ones m) x i) (a2 : ∀ i, atStart (ones m) x i ≤ 1) (b2 : ∀ i, atEnd (ones m) x i ≤ 1) {ω : ℝ} (hω : ω ≠ 0) {Z F : Potentials m s t}
    (hZ : Z - homog (ones m) R x Z + F = ((ω : ℂ) * Complex.I) • Z) : 1 / 128 * ‖scaled c Z‖ ^ 2 ≤ (inner ℂ (scaled c (spread c x Z)) (scaled c (reply R x Z)) : ℂ).re + 2049 * ‖scaled c F‖ ^ 2 := by
  obtain ⟨μ, hμ⟩ : ∃ μ, μ = belief x Z := ⟨_, rfl⟩
  have key := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => ends_frequency (hc0 i) (hc i) hω (h.start i) (h.finish i) (a1 i) (b1 i) (a2 i) (b2 i) (hR i) (h.solved Z i).1 (h.solved Z i).2
    (μ := μ (s i)) (μ' := μ (t i)) (v := (atStart (ones m) x i)⁻¹ *ᵥ (R i *ᵥ μ (t i))) (v' := (atEnd (ones m) x i)⁻¹ *ᵥ ((R i)ᴴ *ᵥ μ (s i)))
    (u := (atStart (ones m) x i)⁻¹ *ᵥ (loadPot Z (s i) - Z.1 i)) (u' := (atEnd (ones m) x i)⁻¹ *ᵥ (loadPot Z (t i) - Z.2 i)) (e := F.1 i) (e' := F.2 i)
    (by rw [mulVec_mulVec, mul_nonsing_inv _ (VectorLoop.det_unit (h.start i)), one_mulVec]) (by rw [mulVec_mulVec, mul_nonsing_inv _ (VectorLoop.det_unit (h.finish i)), one_mulVec])
    (by rw [mulVec_mulVec, mul_nonsing_inv _ (VectorLoop.det_unit (h.start i)), one_mulVec, (h.messages i μ).1, hμ, (h.cavity Z i).1]; abel)
    (by rw [mulVec_mulVec, mul_nonsing_inv _ (VectorLoop.det_unit (h.finish i)), one_mulVec, (h.messages i μ).2, hμ, (h.cavity Z i).2]; abel)
    (by rw [← (step_ends Z i).1]; exact congrFun (congrArg Prod.fst hZ) i) (by rw [← (step_ends Z i).2]; exact congrFun (congrArg Prod.snd hZ) i)
  simp only [(h.messages _ μ).1, (h.messages _ μ).2] at key
  have p1 := load_sum (answer R x Z) μ
  have p2 := h.balance (c := c) Z hμ
  have p5 : 0 ≤ rf (mixed s t R c) (fun z => μ z.1 z.2) (fun z => μ z.1 z.2) := hM.re_dotProduct_nonneg _
  have p6 : (inner ℂ (scaled c (spread c x Z)) (scaled c (reply R x Z)) : ℂ).re = ∑ v, (star (μ v) ⬝ᵥ loadPot (answer R x Z) v).re := by rw [hμ]; exact (seen_eq hc0 Z (answer R x Z)).symm
  have p7 : ∀ (r : ℝ) (V : Potentials m s t), r * ‖scaled c V‖ ^ 2 = ∑ i, r / c i * (len2 (V.1 i) + len2 (V.2 i)) := fun r V => by
    rw [scaled_sq hc0, size, Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [p6, p1, p7, p7]
  refine key.trans ?_
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, p2]
  simp only [answer]; linarith

omit [DecidableEq ι] in
/-- **The weight.** -/
theorem weight (h : Settled R x) (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 7 / 20) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (hM : (mixed s t R c).PosSemidef) (a1 : ∀ i, ((1 / 2 : ℝ) : ℂ) • 1 ≤ atStart (ones m) x i)
    (b1 : ∀ i, ((1 / 2 : ℝ) : ℂ) • 1 ≤ atEnd (ones m) x i) (a2 : ∀ i, atStart (ones m) x i ≤ 1) (b2 : ∀ i, atEnd (ones m) x i ≤ 1) :
    ∃ L : EuclideanSpace ℂ ((Σ i, m (s i)) ⊕ (Σ i, m (t i))) →ₗ[ℂ] EuclideanSpace ℂ ((Σ i, m (s i)) ⊕ (Σ i, m (t i))), L.IsSymmetric ∧ ∀ Z : Potentials m s t,
      ‖L (scaled c Z)‖ ^ 2 ≤ 4 * 2049 * ((inner ℂ (L (scaled c Z)) (scaled c (Z - homog (ones m) R x Z)) : ℂ).re + (inner ℂ (scaled c (spread c x Z)) (scaled c (reply R x Z)) : ℂ).re - 1 / 129 * ‖scaled c Z‖ ^ 2) := by
  have surj : Function.Surjective (scaled (m := m) (s := s) (t := t) c) := fun w => by
    refine ⟨(fun i a => ((√(c i) : ℝ) : ℂ) * w (.inl ⟨i, a⟩), fun i a => ((√(c i) : ℝ) : ℂ) * w (.inr ⟨i, a⟩)), ?_⟩
    have e : ∀ i (y : ℂ), ((1 / √(c i) : ℝ) : ℂ) * (((√(c i) : ℝ) : ℂ) * y) = y := fun i y => by
      rw [← mul_assoc, ← Complex.ofReal_mul, one_div_mul_cancel (Real.sqrt_pos.2 (hc0 i)).ne', Complex.ofReal_one, one_mul]
    ext z; rcases z with ⟨i, a⟩ | ⟨i, a⟩
    · exact e i _
    · exact e i _
  exact WeightExists.weight_image ⟨LinearMap.ker_eq_bot.1 (LinearMap.ker_eq_bot'.2 (scaled_inj hc0)), surj⟩ (homog (ones m) R x) (spread c x) (reply R x) (by norm_num)
      (by norm_num) fun ω z f hω hz => frequency h hc0 hc hR hM a1 b1 a2 b2 hω hz

/-- The form of the energy, where `N` is the weight times the scaled potentials. -/
noncomputable def force (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (c : ι → ℝ) (x : Messages m s t) (N : Potentials m s t →ₗ[ℂ] EuclideanSpace ℂ ((Σ i, m (s i)) ⊕ (Σ i, m (t i)))) (X Z : Potentials m s t) : ℝ :=
  (inner ℂ (scaled c (spread c x X)) (scaled c (reply R x Z)) : ℂ).re + (inner ℂ (N Z) (scaled c (X - homog (ones m) R x X)) : ℂ).re

omit [DecidableEq ι] in
/-- **The form with the weight is an energy**, when it is large enough on the diagonal. -/
theorem energy (h : Settled R x) (h0 : 0 ≤ x) (hc0 : ∀ i, 0 < c i) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (hM : (mixed s t R c).PosDef) {b d l a G θ : ℝ} (b0 : 0 ≤ b) (l0 : 0 ≤ l)
    (hU : ∀ V, ‖scaled c (spread c x V)‖ ≤ b * ‖scaled c V‖) (hV : ∀ V, ‖scaled c (reply R x V)‖ ≤ d * ‖scaled c V‖) (hA : ∀ V, ‖scaled c (homog (ones m) R x V)‖ ≤ 16 / 5 * ‖scaled c V‖)
    (small : ∀ η : ℝ, 0 < η → η ≤ 1 / 15 → ∀ V, Tendsto (fun k => (((1 - (η : ℂ)) • 1 + (η : ℂ) • homog (ones m) R x : Module.End ℂ (Potentials m s t)) ^ k) V) atTop (𝓝 0))
    {N : Potentials m s t →ₗ[ℂ] EuclideanSpace ℂ ((Σ i, m (s i)) ⊕ (Σ i, m (t i)))} (hN : ∀ X Y, (inner ℂ (N X) (scaled c Y) : ℂ).re = (inner ℂ (N Y) (scaled c X) : ℂ).re) (Nb : ∀ Z, ‖N Z‖ ≤ l * ‖scaled c Z‖)
    (lower : ∀ Z, a * ‖scaled c Z‖ ^ 2 ≤ force R c x N Z Z) (hG : l * (21 / 5) + b * d ≤ G) (G0 : 0 ≤ G) (θ0 : 0 < θ) (θ1 : θ ≤ 1 / 15) (hθ : 21 / 5 * G * θ < 2 * a) : Energy (scaled c) (homog (ones m) R x) (force R c x N) a G := by
  have hJ := whole_pos hc0 hR hM
  have cs : ∀ a b : EuclideanSpace ℂ ((Σ i, m (s i)) ⊕ (Σ i, m (t i))), |(inner ℂ a b : ℂ).re| ≤ ‖a‖ * ‖b‖ := fun a b => (Complex.abs_re_le_norm _).trans (norm_inner_le_norm a b)
  have dif : ∀ V, ‖scaled c (V - homog (ones m) R x V)‖ ≤ 21 / 5 * ‖scaled c V‖ := fun V => by rw [map_sub]; linarith [norm_sub_le (scaled c V) (scaled c (homog (ones m) R x V)), hA V]
  have addl : ∀ X Y Z, force R c x N (X + Y) Z = force R c x N X Z + force R c x N Y Z := fun X Y Z => by
    have e : (X + Y) - homog (ones m) R x (X + Y) = (X - homog (ones m) R x X) + (Y - homog (ones m) R x Y) := by rw [map_add]; abel
    rw [force, force, force, e, map_add, map_add, map_add, (FixedDamping.inner_sum _ _ _).1, (FixedDamping.inner_sum _ _ _).2]; ring
  have addr : ∀ X Y Z, force R c x N X (Y + Z) = force R c x N X Y + force R c x N X Z := fun X Y Z => by
    rw [force, force, force, map_add, map_add, map_add, (FixedDamping.inner_sum _ _ _).1, (FixedDamping.inner_sum _ _ _).2]; ring
  have smull : ∀ (r : ℝ) X Z, force R c x N ((r : ℂ) • X) Z = r * force R c x N X Z := fun r X Z => by
    have e : (r : ℂ) • X - homog (ones m) R x ((r : ℂ) • X) = (r : ℂ) • (X - homog (ones m) R x X) := by rw [map_smul, smul_sub]
    rw [force, force, e, map_smul, map_smul, map_smul, (FixedDamping.inner_real _ _ _).1, (FixedDamping.inner_real _ _ _).2]; ring
  have smulr : ∀ (r : ℝ) X Z, force R c x N X ((r : ℂ) • Z) = r * force R c x N X Z := fun r X Z => by
    rw [force, force, map_smul, map_smul, map_smul, (FixedDamping.inner_real _ _ _).1, (FixedDamping.inner_real _ _ _).2]; ring
  have symm : ∀ X Y, force R c x N X (Y - homog (ones m) R x Y) = force R c x N Y (X - homog (ones m) R x X) := fun X Y => by
    have e : ∀ X Y, (inner ℂ (scaled c (spread c x X)) (scaled c (reply R x (Y - homog (ones m) R x Y))) : ℂ).re = rf (whole s t (ones m) R) (fun z => belief x X z.1 z.2) (fun z => belief x Y z.1 z.2) := fun X Y =>
      (seen_eq hc0 X (answer R x (Y - homog (ones m) R x Y))).symm.trans (h.first X Y)
    rw [force, force, e, e, rf_symm hJ.isHermitian, hN]
  have upper : ∀ X Z, |force R c x N X Z| ≤ G * (‖scaled c X‖ * ‖scaled c Z‖) := fun X Z => by
    have a1 := (cs (N Z) (scaled c (X - homog (ones m) R x X))).trans (mul_le_mul (Nb Z) (dif X) (norm_nonneg _) (by positivity))
    have a2 := (cs (scaled c (spread c x X)) (scaled c (reply R x Z))).trans (mul_le_mul (hU X) (hV Z) (norm_nonneg _) (by positivity))
    have a3 := mul_le_mul_of_nonneg_right hG (mul_nonneg (norm_nonneg (scaled c X)) (norm_nonneg (scaled c Z)))
    rw [force]
    linarith [abs_add_le (inner ℂ (scaled c (spread c x X)) (scaled c (reply R x Z)) : ℂ).re (inner ℂ (N Z) (scaled c (X - homog (ones m) R x X)) : ℂ).re]
  exact ⟨addl, addr, smull, smulr, symm, lower, upper, gap addl addr smull smulr symm lower G0 upper hA (η := θ) θ0 hθ (fun V => by
    have h1 := ((scaled (m := m) (s := s) (t := t) c).continuous_of_finiteDimensional.norm.tendsto 0).comp (small θ θ0 θ1 V)
    rw [map_zero, norm_zero] at h1; exact h1) (h.step_large h0 hc0 hJ)⟩

/-- The size of the weight, in numbers. -/
theorem weight_size {X n : ℝ} (hn : 0 ≤ n) (h : X ^ 2 ≤ 4 * 2049 * (X * (21 / 5 * n) + 50 / 3 * n ^ 2)) : X ≤ 34428 * n := by
  by_contra h1
  have h1 := not_le.1 h1
  have h2 := mul_le_mul_of_nonneg_left h1.le hn
  have h3 := mul_lt_mul_of_pos_left h1 (lt_of_le_of_lt (by positivity) h1 : 0 < X)
  nlinarith [sq_nonneg n]

omit [DecidableEq ι] in
/-- The energy with the weight that `weight` gives. -/
theorem wide_energy (h : Settled R x) (h0 : 0 ≤ x) (hc0 : ∀ i, 0 < c i) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (hM : (mixed s t R c).PosDef)
    (hU : ∀ V, ‖scaled c (spread c x V)‖ ≤ 5 * ‖scaled c V‖) (hV : ∀ V, ‖scaled c (reply R x V)‖ ≤ 10 / 3 * ‖scaled c V‖) (hA : ∀ V, ‖scaled c (homog (ones m) R x V)‖ ≤ 16 / 5 * ‖scaled c V‖)
    (small : ∀ η : ℝ, 0 < η → η ≤ 1 / 15 → ∀ V, Tendsto (fun k => (((1 - (η : ℂ)) • 1 + (η : ℂ) • homog (ones m) R x : Module.End ℂ (Potentials m s t)) ^ k) V) atTop (𝓝 0))
    {L : EuclideanSpace ℂ ((Σ i, m (s i)) ⊕ (Σ i, m (t i))) →ₗ[ℂ] EuclideanSpace ℂ ((Σ i, m (s i)) ⊕ (Σ i, m (t i)))} (hL : L.IsSymmetric)
    (hw : ∀ Z : Potentials m s t, ‖L (scaled c Z)‖ ^ 2 ≤ 4 * 2049 * ((inner ℂ (L (scaled c Z)) (scaled c (Z - homog (ones m) R x Z)) : ℂ).re + (inner ℂ (scaled c (spread c x Z)) (scaled c (reply R x Z)) : ℂ).re -
        1 / 129 * ‖scaled c Z‖ ^ 2)) :
    Energy (scaled c) (homog (ones m) R x) (force R c x (L ∘ₗ scaled c)) (1 / 129) 144615 := by
  have cs : ∀ a b : EuclideanSpace ℂ ((Σ i, m (s i)) ⊕ (Σ i, m (t i))), |(inner ℂ a b : ℂ).re| ≤ ‖a‖ * ‖b‖ := fun a b => (Complex.abs_re_le_norm _).trans (norm_inner_le_norm a b)
  have dif : ∀ V, ‖scaled c (V - homog (ones m) R x V)‖ ≤ 21 / 5 * ‖scaled c V‖ := fun V => by rw [map_sub]; linarith [norm_sub_le (scaled c V) (scaled c (homog (ones m) R x V)), hA V]
  have first : ∀ X Z, |(inner ℂ (scaled c (spread c x X)) (scaled c (reply R x Z)) : ℂ).re| ≤ 50 / 3 * (‖scaled c X‖ * ‖scaled c Z‖) := fun X Z =>
    ((cs _ _).trans (mul_le_mul (hU X) (hV Z) (norm_nonneg _) (by positivity))).trans_eq (by ring)
  have Lb : ∀ Z, ‖L (scaled c Z)‖ ≤ 34428 * ‖scaled c Z‖ := fun Z => by
    refine weight_size (norm_nonneg _) ((hw Z).trans ?_)
    have a1 := (le_abs_self _).trans ((cs (L (scaled c Z)) (scaled c (Z - homog (ones m) R x Z))).trans (mul_le_mul_of_nonneg_left (dif Z) (norm_nonneg _)))
    have a2 := (le_abs_self _).trans (first Z Z)
    have a3 := sq_nonneg ‖scaled c Z‖
    linarith
  refine energy h h0 hc0 hR hM (by norm_num) (l := 34428) (by norm_num) hU hV hA small (fun X Y => ?_) Lb (fun Z => ?_) (by norm_num) (by norm_num) (θ := 1 / 10 ^ 8) (by norm_num) (by norm_num) (by norm_num)
  · rw [LinearMap.comp_apply, LinearMap.comp_apply, hL (scaled c X) (scaled c Y), ← inner_conj_symm, Complex.conj_re]
  · have := hw Z
    rw [force, LinearMap.comp_apply]; linarith [sq_nonneg ‖L (scaled c Z)‖]

/-- The sums over the edges of one variable, in numbers. -/
theorem sums {A S : ℝ} (h : 1 / 2 * A + S < 1) (h1 : S ≤ 149 / 400) : A ≤ 16 / 5 * max (1 / 2) (1 - 2 * S) ∧ A ≤ 5 * (1 - 2 * S) ∧ 0 < 1 - 2 * S := by
  refine ⟨?_, by linarith, by linarith⟩
  rcases le_total A (8 / 5) with h2 | h2
  · linarith [le_max_left (1 / 2) (1 - 2 * S)]
  · linarith [le_max_right (1 / 2) (1 - 2 * S)]

omit [Fintype I] [DecidableEq ι] in
/-- The precisions of the beliefs, when the cavity precisions are at least one half. -/
theorem belief_large (hc0 : ∀ i, 0 < c i) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (a2 : next (ones m) R x = x) (k1 : ∀ i, ((1 / 2 : ℝ) : ℂ) • 1 ≤ atStart (ones m) x i) (k2 : ∀ i, ((1 / 2 : ℝ) : ℂ) • 1 ≤ atEnd (ones m) x i)
    (v : I) : ((1 - 2 * around s t (fun j => c j ^ 2) v : ℝ) : ℂ) • 1 ≤ ones m v - load x v := by
  obtain ⟨y, hy⟩ : ∃ y : Messages m s t, y = (fun i => ((2 * c i ^ 2 : ℝ) : ℂ) • 1, fun i => ((2 * c i ^ 2 : ℝ) : ℂ) • 1) := ⟨_, rfl⟩
  have b1 : x ≤ y := by
    rw [hy]; refine ⟨fun i => ?_, fun i => ?_⟩
    · have h0 : R i * (atEnd (ones m) x i)⁻¹ * (R i)ᴴ = x.1 i := congrFun (congrArg Prod.fst a2) i
      rw [← h0]
      have h1 : ∀ y, len2 ((R i)ᴴ *ᵥ y) ≤ c i ^ 2 * len2 y := sq_adjoint (hc0 i) (hR i)
      have := step_le h1 (k2 i)
      exact this
    · have h0 : (R i)ᴴ * (atStart (ones m) x i)⁻¹ * R i = x.2 i := congrFun (congrArg Prod.snd a2) i
      rw [← h0]
      have h1 : ∀ y, len2 (((R i)ᴴ)ᴴ *ᵥ y) ≤ c i ^ 2 * len2 y := fun y => by rw [conjTranspose_conjTranspose]; exact DampingVector.sq_le (hR i) y
      have := step_le h1 (k1 i)
      rw [conjTranspose_conjTranspose] at this
      exact this
  have b2 : load x v ≤ load y v := sub_nonneg.1 (by have := load_nonneg (sub_nonneg.2 b1) v; rwa [load_sub] at this)
  have b3 : load y v = ((2 * around s t (fun j => c j ^ 2) v : ℝ) : ℂ) • 1 := by
    rw [hy, load_const (fun i => 2 * c i ^ 2)]; congr 2
    simp only [around, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by split_ifs <;> ring
  refine le_of_eq_of_le ?_ (sub_le_sub_left b2 _)
  rw [b3]; simp only [ones]; push_cast; module

/-- **A damping of fixed size for single updates, for couplings up to `7 / 20`.** The hypotheses are those of `DampingVector.damping_vector`: the matrix `R i` of the edge `i` has the bound `c i ≤ 7 / 20`, at each end of an edge the squares
of the other bounds add up to at most `1 / 4`, and `mixed s t R c` is positive definite, however close it is to a matrix that is not. Then every damping `η` up to `1 / 10 ^ 8` is small enough for updates of one message at a time,
in rounds of
any order: the precisions from zero and the potentials from every start converge, and the means tend to the solution `μ` of `J μ = h`, where `J` is the joint precision. At the limit of the precisions there is an energy `W`, the same for all
dampings and orders, that every round makes smaller by a factor `q < 1` that does not depend on the order. -/
theorem wide_damping [∀ v, Nonempty (m v)] (hst : ∀ i, s i ≠ t i) (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 7 / 20) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (h1 : ∀ i, around s t (fun j => c j ^ 2) (s i) - c i ^ 2 ≤ 1 / 4)
    (h2 : ∀ i, around s t (fun j => c j ^ 2) (t i) - c i ^ 2 ≤ 1 / 4) (hM : (mixed s t R c).PosDef) :
    (whole s t (ones m) R).PosDef ∧ ∃ x : Messages m s t, (∀ v, (ones m v - load x v).PosDef) ∧ ∃ W : Potentials m s t → ℝ, (∀ V, V ≠ 0 → 0 < W V) ∧ ∀ h : ∀ v, m v → ℂ, ∃ (ν : Potentials m s t) (μ : ∀ v, m v → ℂ),
      (whole s t (ones m) R *ᵥ fun z => μ z.1 z.2) = (fun z => h z.1 z.2) ∧ ∀ η : ℝ, 0 < η → η ≤ 1 / 10 ^ 8 →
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
  obtain ⟨L, hL, hw⟩ := weight hx hc0 hc hR hM.posSemidef k1 k2 hb.start_le hb.finish_le
  have hE := wide_energy hx a3 hc0 hR hM (hx.spread_le hc0 (by norm_num) (fun v => (hd v).2.2) hB fun v _ => (hd v).2.1)
    (hx.answer_le hc0 (by norm_num) (fun i => by linarith [hc i]) (fun i => by linarith [hc i]) hR k1 k2) hP.sweep full hL hw
  exact ⟨hJ, x, a4, from_energy hc0 hJ a1 a2 a3 a4 (by norm_num) hP hE (by norm_num) (by norm_num)⟩

end Lenticulum.WideDamping
