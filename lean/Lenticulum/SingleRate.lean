import Lenticulum.LevelBound
import Lenticulum.SingleUpdates

/-!
# A damping for updates of one message at a time

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `SingleUpdates.lean`. There the updates of one message at a time converge for every small damping, without a number. Here is a number, from a margin that
can be read off the couplings.

* `edge_two`: an inequality for one edge, for any potentials and not only for eigenvectors of the sweep.
* `margin`: the edges add up. In a Euclidean norm with the weights `1 / c i` the sweep `A` of the potentials has `⟪V, V - A V⟫ ≥ (1 - r / p) * ‖V‖ ^ 2`.
* `Splits.round`: a map with such a margin `κ` contracts in one round of single updates, in any order, if the damping is at most `κ / 50`.
* `damping_number`: the damping `(1 - r / p) / 50` is enough, with a rate for the potentials.
* `order_tamed`: in the example of `order_matters` the damping `1 / 200` is enough for every order.
-/

open Matrix Filter Topology
open scoped ComplexOrder MatrixOrder

namespace Lenticulum.SingleRate

open DampingEdge GraphExistence GraphMeans MeanConvergence DampingVector DampingTogether SingleUpdates SweepRate

/-- **The inequality for one edge, in numbers.** -/
theorem squares {p σ : ℝ} (p0 : 1 / 2 ≤ p) (p1 : p < 1) (s0 : 0 < σ) (s1 : σ ≤ 1) {bb NN nn bN bn Nn Kbb KNN Knn KbN Kbn KNn : ℝ}
    (hK : ∀ α β γ : ℝ, |α ^ 2 * Kbb + β ^ 2 * KNN + γ ^ 2 * Knn + 2 * α * β * KbN + 2 * α * γ * Kbn + 2 * β * γ * KNn| ≤ α ^ 2 * bb + β ^ 2 * NN + γ ^ 2 * nn + 2 * α * β * bN + 2 * α * γ * bn + 2 * β * γ * Nn)
    (hP : 0 ≤ (1 + p) * (Nn - bn) - (NN - 2 * bN + bb) - p * nn) : 0 ≤ bb / σ + p * Kbn - bN + 5 / 8 * (σ / (1 + σ)) * NN - 3 / 8 * (σ / (1 + σ)) * KNN := by
  have hp : 0 < 1 - p := by linarith
  have h1 := (abs_le.1 (hK (-(1 + σ) / σ + (1 + σ) / 2) (1 - (1 + σ) / 2) ((1 + σ) / 2 * p))).2
  have h2 := (abs_le.1 (hK (-1) 1 (-p))).2
  have h3 := (abs_le.1 (hK (1 + σ / 2) (-(σ / 2)) (σ / 2 * p))).1
  have h4 := (abs_le.1 (hK (2 * (1 + σ)) (1 - 2 * (1 + σ)) (2 * (1 + σ) * p))).1
  have h5 := (abs_le.1 (hK (-1) 1 (-p))).1
  have hT : 2 * σ ≤ σ / (1 - p) := by rw [le_div_iff₀ hp]; nlinarith
  have w2 : 0 ≤ σ / (1 - p) - σ * (1 + σ) / 4 := by nlinarith
  have w5 : 0 ≤ σ / (1 - p) - σ * (1 - σ) / 4 - σ * (1 + σ) := by nlinarith
  have w1 : 0 ≤ σ / (1 + σ) := by positivity
  have w3 : 0 ≤ (1 - σ) / σ := div_nonneg (by linarith) s0.le
  have w6 : 0 ≤ p * σ / (1 - p) := by positivity
  have t1 := mul_nonneg w1 (sub_nonneg.2 h1)
  have t2 := mul_nonneg w2 (sub_nonneg.2 h2)
  have t3 := mul_nonneg w3 (neg_le_iff_add_nonneg.1 h3)
  have t4 := mul_nonneg (by positivity : 0 ≤ σ / (1 + σ) / 4) (neg_le_iff_add_nonneg.1 h4)
  have t5 := mul_nonneg w5 (neg_le_iff_add_nonneg.1 h5)
  have t6 := mul_nonneg w6 hP
  have key := add_nonneg (mul_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 2) (add_nonneg (add_nonneg (add_nonneg (add_nonneg t1 t2) t3) t4) t5)) t6
  refine key.trans_eq ?_
  field_simp
  ring

section Edge

variable {n k : Type*} [Fintype n] [Fintype k]

theorem rf_symm {K : Matrix n n ℂ} (hK : K.IsHermitian) (x y : n → ℂ) : rf K x y = rf K y x := by
  have h := re_adjoint K x y
  rw [hK.eq] at h
  exact h.symm

/-- The form of a Hermitian matrix at a real combination of three vectors. -/
theorem rf_three {K : Matrix n n ℂ} (hK : K.IsHermitian) (α β γ : ℝ) (x y w : n → ℂ) : rf K ((α : ℂ) • x + (β : ℂ) • y + (γ : ℂ) • w) ((α : ℂ) • x + (β : ℂ) • y + (γ : ℂ) • w) =
    α ^ 2 * rf K x x + β ^ 2 * rf K y y + γ ^ 2 * rf K w w + 2 * α * β * rf K x y + 2 * α * γ * rf K x w + 2 * β * γ * rf K y w := by
  have h1 := rf_symm hK y x
  have h2 := rf_symm hK w x
  have h3 := rf_symm hK w y
  simp only [rf] at h1 h2 h3 ⊢
  simp only [mulVec_add, mulVec_smul, star_add, star_smul, add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul, Complex.star_def, Complex.conj_ofReal, Complex.add_re, Complex.re_ofReal_mul]
  rw [h1, h2, h3]; ring

variable [DecidableEq n] [DecidableEq k]

omit [DecidableEq n] in
theorem rf_two {K : Matrix n n ℂ} (hK : K.IsHermitian) (α β : ℝ) (x y : n → ℂ) : rf K ((α : ℂ) • x + (β : ℂ) • y) ((α : ℂ) • x + (β : ℂ) • y) = α ^ 2 * rf K x x + β ^ 2 * rf K y y + 2 * α * β * rf K x y := by
  have h := rf_three hK α β 0 x y 0
  rw [Complex.ofReal_zero, zero_smul, add_zero] at h
  rw [h]; ring

theorem rf_one (x : n → ℂ) : rf 1 x x = len2 x := by rw [rf, one_mulVec, len2_eq]

/-- If `P` is between `p` and one, then `(P - p) * (1 - P)` is not negative. -/
theorem between {P : Matrix n n ℂ} {p : ℝ} (p1 : p < 1) (hP : P.IsHermitian) (h1 : ∀ x, p * len2 x ≤ rf P x x) (h2 : ∀ x, rf P x x ≤ len2 x) {u w : n → ℂ} (hw : P *ᵥ u = w) :
    0 ≤ (1 + p) * rf 1 w u - len2 w - p * len2 u := by
  have a1 := h2 (((1 : ℝ) : ℂ) • w + ((-p : ℝ) : ℂ) • u)
  have a2 := h1 (((-1 : ℝ) : ℂ) • w + ((1 : ℝ) : ℂ) • u)
  have b1 : rf P w u = len2 w := by rw [rf, hw, len2_eq]
  have b2 : rf P u u = rf 1 w u := by rw [rf_symm isHermitian_one, rf, rf, hw, one_mulVec]
  rw [← rf_one, rf_two hP, rf_two isHermitian_one, rf_one, rf_one, b1, b2] at a1 a2
  refine nonneg_of_mul_nonneg_right (a := 1 - p) ?_ (by linarith)
  linarith

/-- **The inequality for one edge**, with one matrix `K` for the coupling. -/
theorem edge_one {P K : Matrix n n ℂ} {c p r : ℝ} (hc : 0 < c) (hr : c ≤ r) (p0 : 1 / 2 ≤ p) (p1 : p < 1) (hP : P.IsHermitian) (hK : K.IsHermitian) (h1 : ∀ x, p * len2 x ≤ rf P x x) (h2 : ∀ x, rf P x x ≤ len2 x)
    (hKc : ∀ x, |rf K x x| ≤ c * len2 x) {b N u : n → ℂ} (hu : P *ᵥ u = N - b) :
    0 ≤ r / c * len2 b + p / c * rf K b u - rf 1 b N + 5 / 8 * (c / (r + c)) * len2 N - 3 / 8 / (r + c) * rf K N N := by
  have r0 : 0 < r := hc.trans_le hr
  have key := squares (p := p) (σ := c / r) p0 p1 (by positivity) ((div_le_one r0).2 hr) (bb := len2 b) (NN := len2 N) (nn := len2 u) (bN := rf 1 b N) (bn := rf 1 b u) (Nn := rf 1 N u) (Kbb := rf K b b / c) (KNN := rf K N N / c)
      (Knn := rf K u u / c)
    (KbN := rf K b N / c) (Kbn := rf K b u / c) (KNn := rf K N u / c) (fun α β γ => by
      have h3 := hKc ((α : ℂ) • b + (β : ℂ) • N + (γ : ℂ) • u)
      rw [← rf_one, rf_three hK, rf_three isHermitian_one, rf_one, rf_one, rf_one] at h3
      have h4 := div_le_div_of_nonneg_right h3 hc.le
      rw [mul_div_cancel_left₀ _ hc.ne', show ∀ y : ℝ, |y| / c = |y / c| from fun y => by rw [abs_div, abs_of_pos hc]] at h4
      refine le_of_eq_of_le (congrArg _ ?_) h4
      ring) (by
      have h3 := between p1 hP h1 h2 hu
      have e1 : N - b = ((1 : ℝ) : ℂ) • N + ((-1 : ℝ) : ℂ) • b := by push_cast; module
      have e2 : len2 (N - b) = len2 N - 2 * rf 1 b N + len2 b := by rw [e1, ← rf_one, rf_two isHermitian_one, rf_one, rf_one, rf_symm isHermitian_one N b]; ring
      have e3 : rf 1 (N - b) u = rf 1 N u - rf 1 b u := by simp only [rf, star_sub, sub_dotProduct, Complex.sub_re]
      rw [e2, e3] at h3; linarith)
  refine key.trans_eq ?_
  field_simp

/-- **The inequality for one edge** between two variables. The potentials of its two messages are `a` and `b`, the loads of its ends `N` and `N'`, and `A` and `B` the cavity precisions. -/
theorem edge_two {A : Matrix n n ℂ} {B : Matrix k k ℂ} {M : Matrix n k ℂ} {c p r : ℝ} (hc : 0 < c) (hr : c ≤ r) (p0 : 1 / 2 ≤ p) (p1 : p < 1) (hA : A.IsHermitian) (hB : B.IsHermitian) (hM : Mᴴ * M ≤ ((c ^ 2 : ℝ) : ℂ) • 1)
    (a1 : ∀ x, p * len2 x ≤ rf A x x) (a2 : ∀ x, rf A x x ≤ len2 x) (b1 : ∀ x, p * len2 x ≤ rf B x x) (b2 : ∀ x, rf B x x ≤ len2 x) {a N u : n → ℂ} {b N' u' : k → ℂ} (hu : A *ᵥ u = N - a) (hu' : B *ᵥ u' = N' - b) :
    0 ≤ r / c * (len2 a + len2 b) + p / c * ((star a ⬝ᵥ (M *ᵥ u')).re + (star b ⬝ᵥ (Mᴴ *ᵥ u)).re) - ((star a ⬝ᵥ N).re + (star b ⬝ᵥ N').re) + 5 / 8 * (c / (r + c)) * (len2 N + len2 N') -
      3 / 8 / (r + c) * (2 * (star N ⬝ᵥ (M *ᵥ N')).re) := by
  have sqs : ∀ (x : n → ℂ) (y : k → ℂ), len2 (Sum.elim x y) = len2 x + len2 y := fun x y => by simp [len2, Fintype.sum_sum_type]
  have dots : ∀ (x x' : n → ℂ) (y y' : k → ℂ), (star (Sum.elim x y) ⬝ᵥ Sum.elim x' y').re = (star x ⬝ᵥ x').re + (star y ⬝ᵥ y').re := fun x x' y y' => by simp [dotProduct, Fintype.sum_sum_type]
  have formP : ∀ x y, rf (fromBlocks A 0 0 B) (Sum.elim x y) (Sum.elim x y) = rf A x x + rf B y y := fun x y => by
    rw [rf, fromBlocks_mulVec]; simp only [Sum.elim_comp_inl, Sum.elim_comp_inr, zero_mulVec, add_zero, zero_add]; rw [dots, rf, rf]
  have formK : ∀ x y x' y', rf (fromBlocks 0 M Mᴴ 0) (Sum.elim x y) (Sum.elim x' y') = (star x ⬝ᵥ (M *ᵥ y')).re + (star y ⬝ᵥ (Mᴴ *ᵥ x')).re := fun x y x' y' => by
    rw [rf, fromBlocks_mulVec]; simp only [Sum.elim_comp_inl, Sum.elim_comp_inr, zero_mulVec, add_zero, zero_add]; rw [dots]
  have split : ∀ x : n ⊕ k → ℂ, x = Sum.elim (x ∘ Sum.inl) (x ∘ Sum.inr) := fun x => (Sum.elim_comp_inl_inr x).symm
  have key := edge_one (P := fromBlocks A 0 0 B) (K := fromBlocks 0 M Mᴴ 0) hc hr p0 p1 (IsHermitian.fromBlocks hA (by simp) hB) (IsHermitian.fromBlocks (by simp) rfl (by simp))
    (fun x => by rw [split x, formP, sqs]; linarith [a1 (x ∘ Sum.inl), b1 (x ∘ Sum.inr)]) (fun x => by rw [split x, formP, sqs]; linarith [a2 (x ∘ Sum.inl), b2 (x ∘ Sum.inr)])
    (fun x => by rw [split x, formK, sqs, re_adjoint, ← two_mul]; exact re_edge hc hM _ _) (b := Sum.elim a b) (N := Sum.elim N N') (u := Sum.elim u u') (by
      rw [fromBlocks_mulVec]; simp only [Sum.elim_comp_inl, Sum.elim_comp_inr, zero_mulVec, add_zero, zero_add, hu, hu']
      funext i; cases i <;> rfl)
  rw [formK, formK, sqs, sqs, rf, one_mulVec, dots, re_adjoint M N N'] at key
  refine key.trans_eq ?_
  ring

end Edge

/-! ### One round in a Euclidean norm -/

section Round

variable {E H J : Type*} [AddCommGroup E] [Module ℂ E] [NormedAddCommGroup H] [InnerProductSpace ℂ H] [Fintype J] [DecidableEq J]

/-- What one round needs. The norm of `E` is that of its image under `Φ`, the maps `P a` split a vector into orthogonal components, `f` is a sweep with `κ * ‖v‖ ^ 2 ≤ ⟪v, v - f v⟫`, and `f` stays bounded by `16 / 5` if each of its
components sees a vector `u a` of its own, as long as no component of `u a` is longer than that of the vector: some of the components, for example, or all of them with other signs. -/
structure Splits (Φ : E →ₗ[ℂ] H) (P : J → Module.End ℂ E) (f : Module.End ℂ E) (κ : ℝ) : Prop where
  sum : ∀ v, ∑ a, P a v = v
  same : ∀ a v, P a (P a v) = P a v
  other : ∀ a b v, a ≠ b → P a (P b v) = 0
  sq : ∀ v, ‖Φ v‖ ^ 2 = ∑ a, ‖Φ (P a v)‖ ^ 2
  margin : ∀ v, κ * ‖Φ v‖ ^ 2 ≤ RCLike.re (inner ℂ (Φ v) (Φ (v - f v)))
  bound : ∀ v (u : J → E), (∀ a b, ‖Φ (P b (u a))‖ ≤ ‖Φ (P b v)‖) → ∑ a, ‖Φ (P a (f (u a)))‖ ^ 2 ≤ (16 / 5) ^ 2 * ‖Φ v‖ ^ 2

variable {Φ : E →ₗ[ℂ] H} {P : J → Module.End ℂ E} {f : Module.End ℂ E} {κ : ℝ}

omit [DecidableEq J] in
theorem Splits.sweep (hS : Splits Φ P f κ) (v : E) : ‖Φ (f v)‖ ≤ 16 / 5 * ‖Φ v‖ := by
  have h := hS.bound v (fun _ => v) fun _ _ => le_rfl
  rw [← hS.sq, ← mul_pow] at h
  exact le_of_sq_le_sq h (by positivity)

omit [DecidableEq J] in
theorem Splits.part (hS : Splits Φ P f κ) (a : J) (v : E) : ‖Φ (P a v)‖ ≤ ‖Φ v‖ := by
  refine le_of_sq_le_sq ?_ (norm_nonneg _)
  rw [hS.sq v]
  exact Finset.single_le_sum (f := fun a => ‖Φ (P a v)‖ ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ a)

/-- Some components of a vector. -/
theorem Splits.some (hS : Splits Φ P f κ) (v : E) (F : Finset J) (b : J) : P b (∑ l ∈ F, P l v) = if b ∈ F then P b v else 0 := by
  rw [map_sum]
  split_ifs with h
  · rw [Finset.sum_eq_single b (fun l _ hl => hS.other _ _ _ (Ne.symm hl)) (fun h' => absurd h h'), hS.same]
  · exact Finset.sum_eq_zero fun l hl => hS.other _ _ _ fun h' => h (h' ▸ hl)

/-- What one round of single updates changes, in any order: a damped full step, and a part `g` that comes from the earlier updates of the round. The part `f d - g`, where `d` is the whole change, would come from the later updates. The
two parts have the same bound as their sum, and so does their difference, because it only changes signs. -/
theorem Splits.change (hS : Splits Φ P f κ) {η : ℝ} {j : ℕ → J} (hj : Function.Bijective fun i : Fin (Fintype.card J) => j i) {e : ℕ → E}
    (he : ∀ i < Fintype.card J, e (i + 1) = e i + (η : ℂ) • P (j i) (f (e i) - e i)) :
    ∃ g, e (Fintype.card J) - e 0 = (η : ℂ) • (f (e 0) - e 0) + (η : ℂ) • g ∧ ‖Φ g‖ ≤ 16 / 5 * ‖Φ (e (Fintype.card J) - e 0)‖ ∧
      ‖Φ ((2 : ℂ) • g - f (e (Fintype.card J) - e 0))‖ ≤ 16 / 5 * ‖Φ (e (Fintype.card J) - e 0)‖ := by
  obtain ⟨n, hn⟩ : ∃ n, n = Fintype.card J := ⟨_, rfl⟩
  rw [← hn] at he ⊢
  have jn : ∀ i < n, ∀ l < n, j i = j l → i = l := fun i hi l hl h => by
    have := hj.1 (a₁ := ⟨i, hn ▸ hi⟩) (a₂ := ⟨l, hn ▸ hl⟩) h
    simpa using this
  -- after `i` updates only the first `i` components have changed
  have h2 : ∀ i ≤ n, e i = e 0 + ∑ l ∈ Finset.range i, (η : ℂ) • P (j l) (f (e l) - e l) := fun i => by
    induction i with
    | zero => simp
    | succ i ih => intro hi; rw [Finset.sum_range_succ, ← add_assoc, ← ih (by omega), he i (by omega)]
  obtain ⟨d, hd⟩ : ∃ d, d = e n - e 0 := ⟨_, rfl⟩
  have hd' : d = ∑ l ∈ Finset.range n, (η : ℂ) • P (j l) (f (e l) - e l) := by rw [hd, h2 n le_rfl]; abel
  have pd : ∀ i < n, P (j i) d = (η : ℂ) • P (j i) (f (e i) - e i) := fun i hi => by
    rw [hd', map_sum, Finset.sum_eq_single i (fun l hl hli => by rw [map_smul, hS.other _ _ _ fun h => hli (jn i hi l (Finset.mem_range.1 hl) h).symm, smul_zero]) (fun h => absurd (Finset.mem_range.2 hi) h), map_smul, hS.same]
  obtain ⟨F, hF⟩ : ∃ F : ℕ → Finset J, F = fun i => (Finset.range i).image j := ⟨_, rfl⟩
  have h3 : ∀ i ≤ n, e i = e 0 + ∑ b ∈ F i, P b d := fun i hi => by
    rw [hF, Finset.sum_image fun a ha b hb h => jn a (by have := Finset.mem_range.1 (Finset.mem_coe.1 ha); omega) b (by have := Finset.mem_range.1 (Finset.mem_coe.1 hb); omega) h, h2 i hi]
    exact congrArg _ (Finset.sum_congr rfl fun l hl => (pd l (by have := Finset.mem_range.1 hl; omega)).symm)
  have h4 : ∀ i < n, P (j i) (e i) = P (j i) (e 0) := fun i hi => by
    rw [h2 i hi.le, map_add, map_sum, Finset.sum_eq_zero fun l hl => ?_, add_zero]
    have := Finset.mem_range.1 hl
    rw [map_smul, hS.other _ _ _ fun h => ?_, smul_zero]
    have := jn i hi l (by omega) h; omega
  choose q hq using fun a => hj.2 a
  obtain ⟨g, hg⟩ : ∃ g, g = ∑ a, P a (f (∑ b ∈ F (q a), P b d)) := ⟨_, rfl⟩
  have pg : ∀ a, P a g = P a (f (∑ b ∈ F (q a), P b d)) := fun a => by
    rw [hg, map_sum, Finset.sum_eq_single a (fun b _ hb => hS.other _ _ _ (Ne.symm hb)) (by simp), hS.same]
  have h5 : d = (η : ℂ) • (f (e 0) - e 0) + (η : ℂ) • g := by
    rw [← hS.sum d, ← hS.sum ((η : ℂ) • (f (e 0) - e 0) + (η : ℂ) • g)]
    refine Finset.sum_congr rfl fun a _ => ?_
    have hqa : (q a : ℕ) < n := hn ▸ (q a).2
    have h6 := pd (q a) hqa
    have h7 := h4 (q a) hqa
    have h8 : j (q a) = a := hq a
    rw [h8] at h6 h7
    rw [h6, map_add, map_smul, map_smul, pg, map_sub, map_sub, h7, ← smul_add]
    conv_lhs => rw [h3 (q a) hqa.le]
    rw [map_add, map_add]; congr 1; abel
  have g1 : ‖Φ g‖ ≤ 16 / 5 * ‖Φ d‖ := by
    refine le_of_sq_le_sq ?_ (by positivity)
    rw [hS.sq g, mul_pow]; simp only [pg]
    refine hS.bound d _ fun a b => ?_
    rw [hS.some]
    split_ifs
    · exact le_rfl
    · rw [map_zero, norm_zero]; exact norm_nonneg _
  have g2 : ‖Φ ((2 : ℂ) • g - f d)‖ ≤ 16 / 5 * ‖Φ d‖ := by
    refine le_of_sq_le_sq ?_ (by positivity)
    rw [hS.sq, mul_pow]
    have h9 : ∀ a, P a ((2 : ℂ) • g - f d) = P a (f ((2 : ℂ) • ∑ b ∈ F (q a), P b d - d)) := fun a => by rw [map_sub, map_smul, pg]; simp only [map_sub, map_smul]
    simp only [h9]
    refine hS.bound d _ fun a b => ?_
    rw [map_sub, map_smul, hS.some]
    split_ifs
    · exact le_of_eq (by congr 2; module)
    · rw [smul_zero, zero_sub, map_neg, norm_neg]
  exact ⟨g, hd ▸ h5, hd ▸ g1, hd ▸ g2⟩

/-- **One round of single updates**, in any order, with a damping of at most `κ / 50`. -/
theorem Splits.round (hS : Splits Φ P f κ) (k1 : κ ≤ 1) {η : ℝ} (h0 : 0 ≤ η) (h1 : η ≤ κ / 50) {j : ℕ → J} (hj : Function.Bijective fun i : Fin (Fintype.card J) => j i) {e : ℕ → E}
    (he : ∀ i < Fintype.card J, e (i + 1) = e i + (η : ℂ) • P (j i) (f (e i) - e i)) : ‖Φ (e (Fintype.card J))‖ ^ 2 ≤ (1 - η * κ) * ‖Φ (e 0)‖ ^ 2 := by
  obtain ⟨g, h5, g1, -⟩ := hS.change hj he
  obtain ⟨n, hn⟩ : ∃ n, n = Fintype.card J := ⟨_, rfl⟩
  rw [← hn] at h5 g1 ⊢
  obtain ⟨d, hd⟩ : ∃ d, d = e n - e 0 := ⟨_, rfl⟩
  rw [← hd] at h5 g1
  -- the numbers
  obtain ⟨v, hv⟩ : ∃ v, v = ‖Φ (e 0)‖ := ⟨_, rfl⟩
  obtain ⟨D, hD⟩ : ∃ D, D = ‖Φ d‖ := ⟨_, rfl⟩
  have v0 : 0 ≤ v := hv ▸ norm_nonneg _
  have D0 : 0 ≤ D := hD ▸ norm_nonneg _
  have d1 : D ≤ η * (21 / 5 * v + 16 / 5 * D) := by
    have h6 := norm_add_le ((η : ℂ) • Φ (f (e 0) - e 0)) ((η : ℂ) • Φ g)
    rw [← map_smul, ← map_smul, ← map_add, ← h5, map_smul, map_smul, norm_smul, norm_smul, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg h0, ← hD, map_sub, ← mul_add] at h6
    refine h6.trans (mul_le_mul_of_nonneg_left ?_ h0)
    have h7 := norm_sub_le (Φ (f (e 0))) (Φ (e 0))
    have h8 := hS.sweep (e 0)
    rw [← hv] at h7 h8; rw [← hD] at g1; linarith
  have d2 : D ≤ 9 / 2 * (η * v) := by
    have := mul_le_mul_of_nonneg_right (h1.trans (by linarith : κ / 50 ≤ 1 / 50)) D0
    have := mul_nonneg h0 v0
    linarith
  have d3 : RCLike.re (inner ℂ (Φ (e 0)) (Φ d)) ≤ -(η * (κ * v ^ 2)) + η * (v * (16 / 5 * D)) := by
    have h6 : Φ d = -((η : ℂ) • Φ (e 0 - f (e 0))) + (η : ℂ) • Φ g := by rw [h5, map_add, map_smul, map_smul, ← neg_sub (e 0) (f (e 0)), map_neg, smul_neg]
    have h7 := (RCLike.re_le_norm _).trans ((norm_inner_le_norm (𝕜 := ℂ) (Φ (e 0)) (Φ g)).trans (mul_le_mul_of_nonneg_left g1 (norm_nonneg _)))
    have h8 := hS.margin (e 0)
    rw [← hv] at h7 h8; rw [← hD] at h7
    rw [h6, inner_add_right, inner_neg_right, inner_smul_right, inner_smul_right, map_add, map_neg]
    simp only [RCLike.re_to_complex, Complex.re_ofReal_mul] at h7 h8 ⊢
    linarith [mul_le_mul_of_nonneg_left h7 h0, mul_le_mul_of_nonneg_left h8 h0]
  have h6 : Φ (e n) = Φ (e 0) + Φ d := by rw [← map_add, hd, add_sub_cancel]
  rw [h6, norm_add_sq (𝕜 := ℂ), ← hv, ← hD]
  have t1 : η * v * D ≤ η * v * (9 / 2 * (η * v)) := mul_le_mul_of_nonneg_left d2 (mul_nonneg h0 v0)
  have t2 : D ^ 2 ≤ (9 / 2 * (η * v)) ^ 2 := pow_le_pow_left₀ D0 d2 2
  have t3 := mul_le_mul_of_nonneg_right h1 (by positivity : 0 ≤ η * v ^ 2)
  have t4 : 0 ≤ η * (η * v ^ 2) := by positivity
  linarith

omit [DecidableEq J] in
/-- One update moves a vector by a bounded factor. -/
theorem Splits.update (hS : Splits Φ P f κ) {η : ℝ} (h0 : 0 ≤ η) (h1 : η ≤ 1 / 50) (a : J) (v : E) : ‖Φ (v + (η : ℂ) • P a (f v - v))‖ ≤ 2 * ‖Φ v‖ := by
  rw [map_add, map_smul]
  refine (norm_add_le _ _).trans ?_
  rw [norm_smul, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg h0]
  have h2 := hS.part a (f v - v)
  have h3 := norm_sub_le (Φ (f v)) (Φ v)
  rw [← map_sub] at h3
  have h4 := hS.sweep v
  have h5 := norm_nonneg (Φ v)
  have h6 := mul_le_mul h1 (h2.trans (h3.trans (add_le_add h4 le_rfl))) (norm_nonneg _) (by norm_num)
  linarith

/-- `i` updates without errors, in the order `j`. -/
def run (P : J → Module.End ℂ E) (f : Module.End ℂ E) (η : ℝ) (j : ℕ → J) (v : E) : ℕ → E
  | 0 => v
  | i + 1 => run P f η j v i + (η : ℂ) • P (j i) (f (run P f η j v i) - run P f η j v i)

omit [DecidableEq J] in
theorem Splits.run_le (hS : Splits Φ P f κ) {η : ℝ} (h0 : 0 ≤ η) (h1 : η ≤ 1 / 50) (j : ℕ → J) (v : E) (i : ℕ) : ‖Φ (run P f η j v i)‖ ≤ 2 ^ i * ‖Φ v‖ := by
  induction i with
  | zero => rw [run, pow_zero, one_mul]
  | succ i ih => rw [run, pow_succ]; linarith [hS.update h0 h1 (j i) (run P f η j v i)]

omit [DecidableEq J] in
/-- Updates with errors stay close to the updates without. -/
theorem Splits.near (hS : Splits Φ P f κ) {η : ℝ} (h0 : 0 ≤ η) (h1 : η ≤ 1 / 50) {j : ℕ → J} {e d : ℕ → E} {ε : ℝ} (ε0 : 0 ≤ ε) (ε1 : ε ≤ 1) {n : ℕ} (hd : ∀ i < n, ‖Φ (d i)‖ ≤ ε * (1 + ‖Φ (e i)‖))
    (he : ∀ i, e (i + 1) = e i + (η : ℂ) • P (j i) (f (e i) - e i) + d i) : ∀ i ≤ n, ‖Φ (e i) - Φ (run P f η j (e 0) i)‖ ≤ 4 ^ i * (ε * (1 + ‖Φ (e 0)‖)) := fun i => by
  induction i with
  | zero => intro _; rw [run, sub_self, norm_zero]; positivity
  | succ i ih =>
    intro hi
    have ih := ih (by omega)
    obtain ⟨y, hy⟩ : ∃ y, y = run P f η j (e 0) i := ⟨_, rfl⟩
    have a5 := hS.run_le h0 h1 j (e 0) i
    rw [run]
    rw [← hy] at ih a5 ⊢
    have a1 : e (i + 1) - (y + (η : ℂ) • P (j i) (f y - y)) = ((e i - y) + (η : ℂ) • P (j i) (f (e i - y) - (e i - y))) + d i := by
      rw [he]; simp only [map_sub, smul_sub]; abel
    have a2 := hS.update h0 h1 (j i) (e i - y)
    have a3 := hd i (by omega)
    have a4 := norm_add_le (Φ y) (Φ (e i) - Φ y)
    rw [add_sub_cancel] at a4
    rw [← map_sub, a1, map_add]
    refine (norm_add_le _ _).trans ?_
    rw [map_sub Φ (e i) y] at a2
    obtain ⟨w, hw⟩ : ∃ w, w = ‖Φ (e 0)‖ := ⟨_, rfl⟩
    have w0 : 0 ≤ w := hw ▸ norm_nonneg _
    rw [← hw] at ih a5 ⊢
    obtain ⟨z, hz⟩ : ∃ z, z = ‖Φ (e i) - Φ y‖ := ⟨_, rfl⟩
    have z0 : 0 ≤ z := hz ▸ norm_nonneg _
    rw [← hz] at a2 a4 ih
    have p2 : (1 : ℝ) ≤ 2 ^ i := one_le_pow₀ (by norm_num)
    have p4 : (2 : ℝ) ^ i ≤ 4 ^ i := pow_le_pow_left₀ (by norm_num) (by norm_num) i
    have b1 : ε * (1 + ‖Φ (e i)‖) ≤ ε * (4 ^ i * (1 + w)) + z := by
      have b2 : 1 + ‖Φ (e i)‖ ≤ 4 ^ i * (1 + w) + z := by nlinarith [mul_le_mul_of_nonneg_right p4 w0]
      have b3 := mul_le_mul_of_nonneg_left b2 ε0
      have b4 := mul_le_of_le_one_left z0 ε1
      linarith
    rw [pow_succ]
    linarith

/-- The errors of the rounds, each of `n` updates. -/
theorem round_errors {δ : ℕ → ℝ} (hδ : Tendsto δ atTop (𝓝 0)) {n : ℕ} (n0 : 0 < n) : ∃ ε : ℕ → ℝ, (∀ k, 0 ≤ ε k) ∧ Tendsto ε atTop (𝓝 0) ∧ ∀ k, ∀ i < n, δ (k * n + i) ≤ ε k := by
  refine ⟨fun k => ∑ i ∈ Finset.range n, |δ (k * n + i)|, fun k => Finset.sum_nonneg fun _ _ => abs_nonneg _, ?_, fun k i hi => (le_abs_self _).trans (Finset.single_le_sum (f := fun i => |δ (k * n +
      i)|) (fun _ _ => abs_nonneg _) (Finset.mem_range.2 hi))⟩
  have : Tendsto (fun k => ∑ i ∈ Finset.range n, |δ (k * n + i)|) atTop (𝓝 (∑ i ∈ Finset.range n, (0 : ℝ))) := by
    refine tendsto_finsetSum _ fun i _ => ?_
    have h6 : Tendsto (fun k => k * n + i) atTop atTop := tendsto_atTop_mono (fun k => (Nat.le_mul_of_pos_right k n0).trans (Nat.le_add_right _ i)) tendsto_id
    simpa using (hδ.comp h6).abs
  simpa using this

omit [DecidableEq J] in
/-- **Many rounds, with errors** `d τ` that are small compared with one plus the size of the vector: it is enough to look at the vectors after whole rounds. -/
theorem Splits.whole_rounds (hS : Splits Φ P f κ) {η : ℝ} (h0 : 0 ≤ η) (h1 : η ≤ 1 / 50) {j : ℕ → J} {e d : ℕ → E} {δ : ℕ → ℝ} (hδ : Tendsto δ atTop (𝓝 0)) (hd : ∀ τ, ‖Φ (d τ)‖ ≤ δ τ * (1 + ‖Φ (e τ)‖))
    (he : ∀ τ, e (τ + 1) = e τ + (η : ℂ) • P (j τ) (f (e τ) - e τ) + d τ)
    (H : ∀ ε : ℕ → ℝ, (∀ k, 0 ≤ ε k) → Tendsto ε atTop (𝓝 0) → (∀ k, ε k ≤ 1 → ‖Φ (e ((k + 1) * Fintype.card J)) - Φ (run P f η (fun i => j (k * Fintype.card J + i)) (e (k * Fintype.card J)) (Fintype.card J))‖ ≤
      4 ^ Fintype.card J * (ε k * (1 + ‖Φ (e (k * Fintype.card J))‖))) → Tendsto (fun k => ‖Φ (e (k * Fintype.card J))‖) atTop (𝓝 0)) : Tendsto (fun τ => ‖Φ (e τ)‖) atTop (𝓝 0) := by
  obtain ⟨n, hn⟩ : ∃ n, n = Fintype.card J := ⟨_, rfl⟩
  have n0 : 0 < n := hn ▸ Fintype.card_pos_iff.2 ⟨j 0⟩
  rw [← hn] at H
  obtain ⟨ε, ε0, εt, hε⟩ := round_errors hδ n0
  have near : ∀ k, ε k ≤ 1 → ∀ i ≤ n, ‖Φ (e (k * n + i)) - Φ (run P f η (fun i => j (k * n + i)) (e (k * n)) i)‖ ≤ 4 ^ i * (ε k * (1 + ‖Φ (e (k * n))‖)) := fun k hk =>
    hS.near h0 h1 (j := fun i => j (k * n + i)) (e := fun i => e (k * n + i)) (d := fun i => d (k * n + i)) (ε0 k) hk (fun i hi => (hd _).trans (mul_le_mul_of_nonneg_right (hε k i hi) (by positivity))) fun i => he (k * n + i)
  have hW := H ε ε0 εt fun k hk => by have := near k hk n le_rfl; rwa [show k * n + n = (k + 1) * n by ring] at this
  have hdiv : Tendsto (fun τ => τ / n) atTop atTop := Nat.tendsto_div_const_atTop n0.ne'
  have hB : Tendsto (fun k => 2 ^ n * ‖Φ (e (k * n))‖ + 4 ^ n * (ε k * (1 + ‖Φ (e (k * n))‖))) atTop (𝓝 0) := by
    have := (hW.const_mul (2 ^ n)).add ((εt.mul (hW.const_add 1)).const_mul (4 ^ n))
    simpa using this
  refine squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) ?_ (hB.comp hdiv)
  filter_upwards [hdiv.eventually (εt.eventually (gt_mem_nhds one_pos))] with τ hτ
  have hr := Nat.mod_lt τ n0
  have c1 := near (τ / n) hτ.le (τ % n) hr.le
  have c2 := hS.run_le h0 h1 (fun i => j (τ / n * n + i)) (e (τ / n * n)) (τ % n)
  have c3 := norm_add_le (Φ (run P f η (fun i => j (τ / n * n + i)) (e (τ / n * n)) (τ % n))) (Φ (e (τ / n * n + τ % n)) - Φ (run P f η (fun i => j (τ / n * n + i)) (e (τ / n * n)) (τ % n)))
  rw [add_sub_cancel] at c3
  rw [Nat.div_add_mod'] at c1 c3
  have w0 := norm_nonneg (Φ (e (τ / n * n)))
  have c4 := mul_le_mul_of_nonneg_right (pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 2) hr.le) w0
  have c5 := mul_le_mul_of_nonneg_right (pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 4) hr.le) (mul_nonneg (ε0 (τ / n)) (by linarith : 0 ≤ 1 + ‖Φ (e (τ / n * n))‖))
  exact c3.trans (add_le_add (c2.trans c4) (c1.trans c5))

/-- The errors get small if the damping is at most `κ / 50`. -/
theorem Splits.converge (hS : Splits Φ P f κ) (k0 : 0 < κ) (k1 : κ ≤ 1) {η : ℝ} (h0 : 0 < η) (h1 : η ≤ κ / 50) {j : ℕ → J} (hj : ∀ k, Function.Bijective fun i : Fin (Fintype.card J) => j (k * Fintype.card J + i)) {e d : ℕ → E} {δ : ℕ → ℝ}
    (hδ : Tendsto δ atTop (𝓝 0)) (hd : ∀ τ, ‖Φ (d τ)‖ ≤ δ τ * (1 + ‖Φ (e τ)‖)) (he : ∀ τ, e (τ + 1) = e τ + (η : ℂ) • P (j τ) (f (e τ) - e τ) + d τ) : Tendsto (fun τ => ‖Φ (e τ)‖) atTop (𝓝 0) := by
  refine hS.whole_rounds h0.le (h1.trans (by linarith)) hδ hd he fun ε ε0 εt near => ?_
  obtain ⟨n, hn⟩ : ∃ n, n = Fintype.card J := ⟨_, rfl⟩
  rw [← hn] at near ⊢
  have hround : ∀ᶠ k in atTop, ‖Φ (e ((k + 1) * n))‖ ≤ (1 - η * κ / 4) * ‖Φ (e (k * n))‖ + 4 ^ n * ε k := by
    have h6 : ∀ᶠ k in atTop, 4 ^ n * ε k < η * κ / 4 := by
      have := εt.const_mul (4 ^ n)
      rw [mul_zero] at this
      exact this.eventually (gt_mem_nhds (by positivity))
    filter_upwards [h6, εt.eventually (gt_mem_nhds one_pos)] with k c1 c2
    have c3 := near k c2.le
    have c4 := hS.round k1 h0.le h1 (j := fun i => j (k * n + i)) (e := run P f η (fun i => j (k * n + i)) (e (k * n))) (hn ▸ hj k) fun i _ => rfl
    rw [← hn] at c4
    change _ ≤ (1 - η * κ) * ‖Φ (e (k * n))‖ ^ 2 at c4
    have w0 := norm_nonneg (Φ (e (k * n)))
    have hηκ : η * κ ≤ 1 := by nlinarith
    obtain ⟨y, hy⟩ : ∃ y, y = run P f η (fun i => j (k * n + i)) (e (k * n)) n := ⟨_, rfl⟩
    rw [← hy] at c3 c4
    have c5 : ‖Φ y‖ ≤ (1 - η * κ / 2) * ‖Φ (e (k * n))‖ := by
      refine le_of_sq_le_sq (c4.trans ?_) (mul_nonneg (by linarith) w0)
      rw [mul_pow]; exact mul_le_mul_of_nonneg_right (by nlinarith [sq_nonneg (η * κ)]) (sq_nonneg _)
    have c6 := norm_add_le (Φ y) (Φ (e ((k + 1) * n)) - Φ y)
    rw [add_sub_cancel] at c6
    have c7 := mul_le_mul_of_nonneg_right c1.le w0
    linarith
  exact shrink (a := fun k => ‖Φ (e (k * n))‖) (q := 1 - η * κ / 4) (by nlinarith) (by linarith [mul_pos h0 k0]) (fun k => norm_nonneg _) (by simpa using εt.const_mul (4 ^ n)) hround

omit [Fintype J] [DecidableEq J] in
/-- From the norm of `H` to one of `E` itself. -/
theorem from_image {E : Type*} [NormedAddCommGroup E] [NormedSpace ℂ E] [FiniteDimensional ℂ E] {Φ : E →ₗ[ℂ] H} {P : J → Module.End ℂ E} {f : Module.End ℂ E} (inj : ∀ v, Φ v = 0 → v = 0) {η : ℝ} {j : ℕ → J}
    (K : ∀ (e d : ℕ → E) (δ : ℕ → ℝ), Tendsto δ atTop (𝓝 0) → (∀ τ, ‖Φ (d τ)‖ ≤ δ τ * (1 + ‖Φ (e τ)‖)) → (∀ τ, e (τ + 1) = e τ + (η : ℂ) • P (j τ) (f (e τ) - e τ) + d τ) → Tendsto (fun τ => ‖Φ (e τ)‖) atTop (𝓝 0))
    {e d : ℕ → E} {δ : ℕ → ℝ} (hδ : Tendsto δ atTop (𝓝 0)) (hd : ∀ τ, ‖d τ‖ ≤ δ τ * (1 + ‖e τ‖)) (he : ∀ τ, e (τ + 1) = e τ + (η : ℂ) • P (j τ) (f (e τ) - e τ) + d τ) : Tendsto e atTop (𝓝 0) := by
  obtain ⟨C, C0, hC⟩ : ∃ C : ℝ, 0 ≤ C ∧ ∀ v, ‖Φ v‖ ≤ C * ‖v‖ := ⟨_, norm_nonneg (LinearMap.toContinuousLinearMap Φ), (LinearMap.toContinuousLinearMap Φ).le_opNorm⟩
  obtain ⟨L, -, hK⟩ := Φ.exists_antilipschitzWith (LinearMap.ker_eq_bot'.2 inj)
  have hK' : ∀ v, ‖v‖ ≤ L * ‖Φ v‖ := fun v => by have := hK.le_mul_dist v 0; rwa [map_zero, dist_zero_right, dist_zero_right] at this
  have L0 : (0 : ℝ) ≤ L := L.2
  have h6 := K e d (fun τ => C * (1 + L) * |δ τ|) (by simpa using hδ.abs.const_mul (C * (1 + L))) (fun τ => by
    refine (hC _).trans ?_
    have b1 := (hd τ).trans (mul_le_mul (le_abs_self _) (add_le_add le_rfl (hK' (e τ))) (by positivity) (abs_nonneg _))
    have b2 : 1 + L * ‖Φ (e τ)‖ ≤ (1 + L) * (1 + ‖Φ (e τ)‖) := by have := norm_nonneg (Φ (e τ)); nlinarith
    have b3 := mul_le_mul_of_nonneg_left (b1.trans (mul_le_mul_of_nonneg_left b2 (abs_nonneg _))) C0
    linarith) he
  rw [tendsto_zero_iff_norm_tendsto_zero]
  exact squeeze_zero (fun _ => norm_nonneg _) (fun τ => hK' (e τ)) (by simpa using h6.const_mul (L : ℝ))

end Round

/-! ### The graph -/

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I}
variable {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {c : ι → ℝ} {x : Messages m s t}

/-- The matrix of the condition, with a number `r`. -/
noncomputable def blend (s t : ι → I) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (c : ι → ℝ) (r : ℝ) : Matrix (Σ v, m v) (Σ v, m v) ℂ :=
  whole s t (fun v => ((1 - around s t (fun i => 5 / 8 * (c i / (r + c i))) v : ℝ) : ℂ) • 1) fun i => ((3 / 8 / (r + c i) : ℝ) : ℂ) • R i

omit [DecidableEq ι] in
theorem blend_form (r : ℝ) (μ : ∀ v, m v → ℂ) : rf (blend s t R c r) (fun z => μ z.1 z.2) (fun z => μ z.1 z.2) =
    ∑ v, len2 (μ v) - ∑ i, 5 / 8 * (c i / (r + c i)) * (len2 (μ (s i)) + len2 (μ (t i))) + ∑ i, 3 / 8 / (r + c i) * (2 * (star (μ (s i)) ⬝ᵥ (R i *ᵥ μ (t i))).re) := by
  rw [blend, whole_form, ← around_sum (fun i => 5 / 8 * (c i / (r + c i))) fun v => len2 (μ v), ← Finset.sum_sub_distrib]
  congr 1
  · refine Finset.sum_congr rfl fun v _ => ?_
    rw [rf, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul, Complex.re_ofReal_mul, len2_eq]; ring
  · refine Finset.sum_congr rfl fun i _ => ?_
    rw [smul_mulVec, dotProduct_smul, smul_eq_mul, Complex.re_ofReal_mul]; ring

omit [DecidableEq ι] in
/-- The couplings at a variable add up to at most `16 / 5 * r`. -/
theorem blend_diag (hst : ∀ i, s i ≠ t i) (hc0 : ∀ i, 0 < c i) {r : ℝ} (hr : ∀ i, c i ≤ r) (hM : (blend s t R c r).PosSemidef) (v : I) [Nonempty (m v)] (r0 : 0 < r) : around s t c v ≤ 16 / 5 * r := by
  obtain ⟨a⟩ := ‹Nonempty (m v)›
  obtain ⟨μ, hμ⟩ : ∃ μ : ∀ v, m v → ℂ, μ = Pi.single v (Pi.single a 1) := ⟨_, rfl⟩
  have e1 : ∀ u, len2 (μ u) = if u = v then 1 else 0 := fun u => by
    by_cases hu : u = v
    · subst hu
      rw [hμ, Pi.single_eq_same, ite_eq_left rfl, len2, Finset.sum_eq_single a (fun j _ hj => by rw [Pi.single_eq_of_ne hj, map_zero]) (by simp), Pi.single_eq_same, map_one]
    · rw [hμ, Pi.single_eq_of_ne hu, ite_eq_right hu]; simp [len2]
  have h1 : 0 ≤ rf (blend s t R c r) (fun z => μ z.1 z.2) (fun z => μ z.1 z.2) := hM.re_dotProduct_nonneg _
  rw [blend_form, ← around_sum (fun i => 5 / 8 * (c i / (r + c i))) fun v => len2 (μ v), Finset.sum_eq_zero (s := Finset.univ) (f := fun i => 3 / 8 / (r + c i) * (2 * (star (μ (s i)) ⬝ᵥ (R i *ᵥ μ (t i))).re)) fun i _ => ?_] at h1
  · simp only [e1, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true] at h1
    have h2 : 5 / 16 / r * around s t c v ≤ around s t (fun i => 5 / 8 * (c i / (r + c i))) v := by
      rw [around, around, Finset.mul_sum]
      refine Finset.sum_le_sum fun i _ => ?_
      have h3 : 5 / 16 / r * c i ≤ 5 / 8 * (c i / (r + c i)) := by
        have h4 : c i / (2 * r) ≤ c i / (r + c i) := div_le_div_of_nonneg_left (hc0 i).le (by have := hc0 i; linarith) (by linarith [hr i])
        have h5 : 5 / 16 / r * c i = 5 / 8 * (c i / (2 * r)) := by field_simp; ring
        rw [h5]; linarith
      split_ifs <;> linarith
    rw [add_zero] at h1
    have h3 := h2.trans (sub_nonneg.1 h1)
    have h4 := mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ 16 / 5 * r)
    have h5 : 16 / 5 * r * (5 / 16 / r * around s t c v) = around s t c v := by field_simp
    linarith
  · by_cases h2 : s i = v
    · have h3 : μ (t i) = 0 := by rw [hμ, Pi.single_eq_of_ne fun h4 => hst i (h2.trans h4.symm)]
      rw [h3, mulVec_zero, dotProduct_zero, Complex.zero_re, mul_zero, mul_zero]
    · have h3 : μ (s i) = 0 := by rw [hμ, Pi.single_eq_of_ne h2]
      rw [h3, star_zero, zero_dotProduct, Complex.zero_re, mul_zero, mul_zero]

/-- The potentials as one vector, each divided by the root of the coupling of its edge. -/
noncomputable def scaled (c : ι → ℝ) : Potentials m s t →ₗ[ℂ] EuclideanSpace ℂ ((Σ i, m (s i)) ⊕ (Σ i, m (t i))) where
  toFun V := WithLp.toLp 2 (Sum.elim (fun z => ((1 / √(c z.1) : ℝ) : ℂ) * V.1 z.1 z.2) fun z => ((1 / √(c z.1) : ℝ) : ℂ) * V.2 z.1 z.2)
  map_add' V W := by
    ext z; rcases z with z | z <;> simp [mul_add]
  map_smul' a V := by
    ext z; rcases z with z | z <;> simp [mul_left_comm]

/-- The square of the size of the potentials: each length squared is divided by the coupling of its edge. -/
noncomputable def size (c : ι → ℝ) (V : Potentials m s t) : ℝ := ∑ i, (len2 (V.1 i) + len2 (V.2 i)) / c i

omit [Fintype I] [DecidableEq I] [∀ v, DecidableEq (m v)] [DecidableEq ι] in
theorem scaled_inner (hc0 : ∀ i, 0 < c i) (V W : Potentials m s t) : (inner ℂ (scaled c V) (scaled c W) : ℂ).re = ∑ i, ((star (V.1 i) ⬝ᵥ W.1 i).re + (star (V.2 i) ⬝ᵥ W.2 i).re) / c i := by
  have h : ∀ i (a b : ℂ), (((1 / √(c i) : ℝ) : ℂ) * b * star (((1 / √(c i) : ℝ) : ℂ) * a)).re = (star a * b).re / c i := fun i a b => by
    have h1 : (1 / √(c i)) * (1 / √(c i)) = 1 / c i := by rw [div_mul_div_comm, one_mul, Real.mul_self_sqrt (hc0 i).le]
    have h2 : ((1 / √(c i) : ℝ) : ℂ) * b * star (((1 / √(c i) : ℝ) : ℂ) * a) = ((1 / c i : ℝ) : ℂ) * (star a * b) := by
      rw [← h1, star_mul', Complex.star_def, Complex.conj_ofReal]; push_cast; ring
    rw [h2, Complex.re_ofReal_mul]; ring
  rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct, Fintype.sum_sum_type, Fintype.sum_sigma, Fintype.sum_sigma, Complex.add_re, Complex.re_sum, Complex.re_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Complex.re_sum, Complex.re_sum, add_div, dotProduct, dotProduct, Complex.re_sum, Complex.re_sum, Finset.sum_div, Finset.sum_div]
  exact congrArg₂ (· + ·) (Finset.sum_congr rfl fun a _ => h i _ _) (Finset.sum_congr rfl fun a _ => h i _ _)

omit [Fintype I] [DecidableEq I] [∀ v, DecidableEq (m v)] [DecidableEq ι] in
theorem scaled_sq (hc0 : ∀ i, 0 < c i) (V : Potentials m s t) : ‖scaled c V‖ ^ 2 = size c V := by
  rw [← inner_self_eq_norm_sq (𝕜 := ℂ), RCLike.re_to_complex, scaled_inner hc0]
  simp only [len2_eq, size]

omit [Fintype I] [DecidableEq I] [∀ v, DecidableEq (m v)] in
theorem size_pick (V : Potentials m s t) : ∀ a, size c (pick a V) = Sum.elim (fun i => len2 (V.1 i) / c i) (fun i => len2 (V.2 i) / c i) a := by
  have z : ∀ (n : Type _) [Fintype n], len2 (0 : n → ℂ) = 0 := fun n _ => by simp [len2]
  rintro (i | i)
  · rw [size, Finset.sum_eq_single i (fun k _ hk => ?_) (by simp)]
    · change (len2 (Function.update (0 : ∀ i, m (s i) → ℂ) i (V.1 i) i) + len2 (0 : m (t i) → ℂ)) / c i = _
      rw [Function.update_self, z, add_zero]; rfl
    · change (len2 (Function.update (0 : ∀ i, m (s i) → ℂ) i (V.1 i) k) + len2 (0 : m (t k) → ℂ)) / c k = _
      rw [Function.update_of_ne hk, Pi.zero_apply, z, z, add_zero, zero_div]
  · rw [size, Finset.sum_eq_single i (fun k _ hk => ?_) (by simp)]
    · change (len2 (0 : m (s i) → ℂ) + len2 (Function.update (0 : ∀ i, m (t i) → ℂ) i (V.2 i) i)) / c i = _
      rw [Function.update_self, z, zero_add]; rfl
    · change (len2 (0 : m (s k) → ℂ) + len2 (Function.update (0 : ∀ i, m (t i) → ℂ) i (V.2 i) k)) / c k = _
      rw [Function.update_of_ne hk, Pi.zero_apply, z, z, add_zero, zero_div]

omit [DecidableEq ι] in
/-- **The margin of a sweep**: the edges add up. -/
theorem margin (hc0 : ∀ i, 0 < c i) {p r : ℝ} (hr : ∀ i, c i ≤ r) (p0 : 1 / 2 ≤ p) (p1 : p < 1) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (hM : (blend s t R c r).PosSemidef)
    (hs : ∀ i, (atStart (ones m) x i).PosDef ∧ (p : ℂ) • 1 ≤ atStart (ones m) x i ∧ atStart (ones m) x i ≤ 1) (ht : ∀ i, (atEnd (ones m) x i).PosDef ∧ (p : ℂ) • 1 ≤ atEnd (ones m) x i ∧ atEnd (ones m) x i ≤ 1) (V : Potentials m s t) :
    (1 - r / p) * size c V ≤ ∑ i, ((star (V.1 i) ⬝ᵥ (V - homog (ones m) R x V).1 i).re + (star (V.2 i) ⬝ᵥ (V - homog (ones m) R x V).2 i).re) / c i := by
  obtain ⟨u, hu⟩ : ∃ u : ∀ i, m (s i) → ℂ, u = fun i => (atStart (ones m) x i)⁻¹ *ᵥ (loadPot V (s i) - V.1 i) := ⟨_, rfl⟩
  obtain ⟨w, hw⟩ : ∃ w : ∀ i, m (t i) → ℂ, w = fun i => (atEnd (ones m) x i)⁻¹ *ᵥ (loadPot V (t i) - V.2 i) := ⟨_, rfl⟩
  have key := Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => edge_two (hc0 i) (hr i) p0 p1 (hs i).1.isHermitian (ht i).1.isHermitian (hR i) (form_ge (hs i).2.1) (form_le (hs i).2.2) (form_ge (ht i).2.1) (form_le (ht i).2.2)
    (a := V.1 i) (b := V.2 i) (N := loadPot V (s i)) (N' := loadPot V (t i)) (u := u i) (u' := w i) (by rw [hu, mulVec_mulVec, mul_nonsing_inv _ (VectorLoop.det_unit (hs i).1), one_mulVec])
      (by rw [hw, mulVec_mulVec, mul_nonsing_inv _ (VectorLoop.det_unit (ht i).1), one_mulVec])
  have h1 : 0 ≤ rf (blend s t R c r) (fun z => loadPot V z.1 z.2) (fun z => loadPot V z.1 z.2) := hM.re_dotProduct_nonneg _
  rw [blend_form] at h1
  have h2 := load_sum V (loadPot V)
  simp only [len2_eq] at h2
  have e1 : ∀ i, (star (V.1 i) ⬝ᵥ (V - homog (ones m) R x V).1 i).re = len2 (V.1 i) + (star (V.1 i) ⬝ᵥ (R i *ᵥ w i)).re := fun i => by
    have : (V - homog (ones m) R x V).1 i = V.1 i + R i *ᵥ w i := by
      change V.1 i - -((R i * (atEnd (ones m) x i)⁻¹) *ᵥ (0 + (loadPot V (t i) - V.2 i))) = _
      rw [zero_add, sub_neg_eq_add, hw, mulVec_mulVec]
    rw [this, dotProduct_add, Complex.add_re, len2_eq]
  have e2 : ∀ i, (star (V.2 i) ⬝ᵥ (V - homog (ones m) R x V).2 i).re = len2 (V.2 i) + (star (V.2 i) ⬝ᵥ ((R i)ᴴ *ᵥ u i)).re := fun i => by
    have : (V - homog (ones m) R x V).2 i = V.2 i + (R i)ᴴ *ᵥ u i := by
      change V.2 i - -(((R i)ᴴ * (atStart (ones m) x i)⁻¹) *ᵥ (0 + (loadPot V (s i) - V.1 i))) = _
      rw [zero_add, sub_neg_eq_add, hu, mulVec_mulVec]
    rw [this, dotProduct_add, Complex.add_re, len2_eq]
  have pp : 0 < p := by linarith
  have h3 : ∑ i, ((star (V.1 i) ⬝ᵥ loadPot V (s i)).re + (star (V.2 i) ⬝ᵥ loadPot V (t i)).re) = ∑ v, len2 (loadPot V v) := by
    rw [h2]; exact Finset.sum_congr rfl fun i _ => by rw [re_star (V.1 i), re_star (V.2 i)]
  obtain ⟨T, hT⟩ : ∃ T, T = ∑ i, ((star (V.1 i) ⬝ᵥ (R i *ᵥ w i)).re + (star (V.2 i) ⬝ᵥ ((R i)ᴴ *ᵥ u i)).re) / c i := ⟨_, rfl⟩
  have h4 : 0 ≤ r * size c V + p * T := by
    simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib] at key h3
    have k1 : ∑ i, r / c i * (len2 (V.1 i) + len2 (V.2 i)) = r * size c V := by rw [size, Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
    have k2 : ∑ i, p / c i * ((star (V.1 i) ⬝ᵥ (R i *ᵥ w i)).re + (star (V.2 i) ⬝ᵥ ((R i)ᴴ *ᵥ u i)).re) = p * T := by rw [hT, Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
    rw [k1, k2] at key
    linarith
  have h5 : ∑ i, ((star (V.1 i) ⬝ᵥ (V - homog (ones m) R x V).1 i).re + (star (V.2 i) ⬝ᵥ (V - homog (ones m) R x V).2 i).re) / c i = size c V + T := by
    rw [size, hT, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by rw [e1, e2]; ring
  rw [h5]
  have h6 : p * (r / p * size c V) = r * size c V := by field_simp
  have h7 : 0 ≤ p * (r / p * size c V + T) := by rw [mul_add, h6]; exact h4
  have h8 := nonneg_of_mul_nonneg_right h7 pp
  linarith

/-- The lengths of all messages into a variable. -/
noncomputable def into (V : Potentials m s t) (v : I) : ℝ := ∑ i, ((if s i = v then len (V.1 i) else 0) + if t i = v then len (V.2 i) else 0)

omit [Fintype I] [∀ v, DecidableEq (m v)] in
theorem others_into {U V : Potentials m s t} (h1 : ∀ i, len (U.1 i) ≤ len (V.1 i)) (h2 : ∀ i, len (U.2 i) ≤ len (V.2 i)) (i : ι) : len (loadPot U (s i) - U.1 i) ≤ into V (s i) ∧ len (loadPot U (t i) - U.2 i) ≤ into V (t i) := by
  have hs : ∀ (u v : I) (w : m u → ℂ) (a : ℝ), len w ≤ a → len ((Pi.single u w : ∀ v, m v → ℂ) v) ≤ if u = v then a else 0 := fun u v w a h => by
    by_cases h3 : u = v
    · subst h3; rwa [Pi.single_eq_same, ite_eq_left rfl]
    · rw [Pi.single_eq_of_ne (Ne.symm h3), ite_eq_right h3, len_zero]
  have pos : ∀ (u v : I) (w : m u → ℂ), 0 ≤ if u = v then len w else 0 := fun u v w => by split_ifs; exacts [len_nonneg _, le_rfl]
  constructor
  · have e1 : loadPot U (s i) - U.1 i = ∑ j ∈ Finset.univ.erase i, (Pi.single (s j) (U.1 j) : ∀ v, m v → ℂ) (s i) + ∑ j, (Pi.single (t j) (U.2 j) : ∀ v, m v → ℂ) (s i) := by
      rw [loadPot, Finset.sum_add_distrib, ← Finset.add_sum_erase _ (fun j => (Pi.single (s j) (U.1 j) : ∀ v, m v → ℂ) (s i)) (Finset.mem_univ i), Pi.single_eq_same]; abel
    rw [e1, into, Finset.sum_add_distrib]
    refine (len_add _ _).trans (add_le_add ?_ ?_)
    · exact ((len_sum _ _).trans (Finset.sum_le_sum fun j _ => hs _ _ _ _ (h1 j))).trans (Finset.sum_le_sum_of_subset_of_nonneg (Finset.erase_subset _ _) fun j _ _ => pos _ _ _)
    · exact (len_sum _ _).trans (Finset.sum_le_sum fun j _ => hs _ _ _ _ (h2 j))
  · have e1 : loadPot U (t i) - U.2 i = ∑ j, (Pi.single (s j) (U.1 j) : ∀ v, m v → ℂ) (t i) + ∑ j ∈ Finset.univ.erase i, (Pi.single (t j) (U.2 j) : ∀ v, m v → ℂ) (t i) := by
      rw [loadPot, Finset.sum_add_distrib, ← Finset.add_sum_erase _ (fun j => (Pi.single (t j) (U.2 j) : ∀ v, m v → ℂ) (t i)) (Finset.mem_univ i), Pi.single_eq_same]; abel
    rw [e1, into, Finset.sum_add_distrib]
    refine (len_add _ _).trans (add_le_add ?_ ?_)
    · exact (len_sum _ _).trans (Finset.sum_le_sum fun j _ => hs _ _ _ _ (h1 j))
    · exact ((len_sum _ _).trans (Finset.sum_le_sum fun j _ => hs _ _ _ _ (h2 j))).trans (Finset.sum_le_sum_of_subset_of_nonneg (Finset.erase_subset _ _) fun j _ _ => pos _ _ _)

omit [Fintype I] [∀ v, DecidableEq (m v)] [DecidableEq ι] in
/-- The inequality of Cauchy and Schwarz at one variable. -/
theorem into_sq (hc0 : ∀ i, 0 < c i) (V : Potentials m s t) (v : I) :
    into V v ^ 2 ≤ around s t c v * ∑ i, ((if s i = v then len2 (V.1 i) / c i else 0) + if t i = v then len2 (V.2 i) / c i else 0) := by
  refine Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul _ (fun i _ => ?_) (fun i _ => ?_) fun i _ => ?_
  · have := (hc0 i).le; split_ifs <;> positivity
  · have h1 := div_nonneg (len2_nonneg (V.1 i)) (hc0 i).le
    have h2 := div_nonneg (len2_nonneg (V.2 i)) (hc0 i).le
    split_ifs <;> positivity
  · have h1 : c i * (len2 (V.1 i) / c i) = len (V.1 i) ^ 2 := by rw [len_sq, mul_div_cancel₀ _ (hc0 i).ne']
    have h2 : c i * (len2 (V.2 i) / c i) = len (V.2 i) ^ 2 := by rw [len_sq, mul_div_cancel₀ _ (hc0 i).ne']
    split_ifs
    · linarith [sq_nonneg (len (V.1 i) - len (V.2 i))]
    · simp [h1]
    · simp [h2]
    · simp

/-- What the matrices `x` satisfy at both ends of all edges. -/
structure Cavities (s t : ι → I) (x : Messages m s t) (p : ℝ) : Prop where
  start : ∀ i, (atStart (ones m) x i).PosDef ∧ (p : ℂ) • 1 ≤ atStart (ones m) x i ∧ atStart (ones m) x i ≤ 1
  finish : ∀ i, (atEnd (ones m) x i).PosDef ∧ (p : ℂ) • 1 ≤ atEnd (ones m) x i ∧ atEnd (ones m) x i ≤ 1

/-- Positive cavity precisions, with a lower bound `p v` for each variable. -/
structure Lows (s t : ι → I) (x : Messages m s t) (p : I → ℝ) : Prop where
  start : ∀ i, (atStart (ones m) x i).PosDef ∧ (p (s i) : ℂ) • 1 ≤ atStart (ones m) x i
  finish : ∀ i, (atEnd (ones m) x i).PosDef ∧ (p (t i) : ℂ) • 1 ≤ atEnd (ones m) x i

omit [Fintype I] [∀ v, Fintype (m v)] [DecidableEq ι] in
theorem Cavities.lows {p : ℝ} (h : Cavities s t x p) : Lows s t x fun _ => p := ⟨fun i => ⟨(h.start i).1, (h.start i).2.1⟩, fun i => ⟨(h.finish i).1, (h.finish i).2.1⟩⟩

omit [Fintype I] [DecidableEq I] [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] [Fintype ι] in
theorem pick_same (a : ι ⊕ ι) (V : Potentials m s t) : pick a (pick a V) = pick a V := by
  rcases a with i | i
  · refine Prod.ext ?_ rfl
    change Function.update (0 : ∀ i, m (s i) → ℂ) i (Function.update (0 : ∀ i, m (s i) → ℂ) i (V.1 i) i) = Function.update (0 : ∀ i, m (s i) → ℂ) i (V.1 i)
    rw [Function.update_self]
  · refine Prod.ext rfl ?_
    change Function.update (0 : ∀ i, m (t i) → ℂ) i (Function.update (0 : ∀ i, m (t i) → ℂ) i (V.2 i) i) = Function.update (0 : ∀ i, m (t i) → ℂ) i (V.2 i)
    rw [Function.update_self]

omit [Fintype I] [DecidableEq I] [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] [Fintype ι] in
theorem pick_other (a b : ι ⊕ ι) (V : Potentials m s t) (h : a ≠ b) : pick a (pick b V) = 0 := by
  rcases a with i | i <;> rcases b with k | k
  · refine Prod.ext ?_ rfl
    change Function.update (0 : ∀ i, m (s i) → ℂ) i (Function.update (0 : ∀ i, m (s i) → ℂ) k (V.1 k) i) = 0
    rw [Function.update_of_ne fun h' => h (congrArg _ h')]; exact Function.update_eq_self i _
  · refine Prod.ext ?_ rfl
    exact Function.update_eq_self i (0 : ∀ i, m (s i) → ℂ)
  · refine Prod.ext rfl ?_
    exact Function.update_eq_self i (0 : ∀ i, m (t i) → ℂ)
  · refine Prod.ext rfl ?_
    change Function.update (0 : ∀ i, m (t i) → ℂ) i (Function.update (0 : ∀ i, m (t i) → ℂ) k (V.2 k) i) = 0
    rw [Function.update_of_ne fun h' => h (congrArg _ h')]; exact Function.update_eq_self i _

/-- One message, from a vector `w` that is not longer than `T`. -/
theorem message_one {n k : Type*} [Fintype n] [DecidableEq n] [Fintype k] {M : Matrix k n ℂ} {P : Matrix n n ℂ} {c p T : ℝ} (hc : 0 < c) (pp : 0 < p) (hM : ∀ y, len2 (M *ᵥ y) ≤ c ^ 2 * len2 y) (hP : P.PosDef) (h : (p : ℂ) • 1 ≤ P)
    {w : n → ℂ} (hw : len w ≤ T) :
    len2 (-((M * P⁻¹) *ᵥ (0 + w))) / c ≤ c * (T ^ 2 / p ^ 2) := by
  have h2 := len_inv hP pp (form_ge h) w
  have h3 := pow_le_pow_left₀ (len_nonneg _) (h2.trans (div_le_div_of_nonneg_right hw pp.le)) 2
  rw [zero_add, ← mulVec_mulVec, ← len_sq, len_neg, len_sq, div_le_iff₀ hc]
  refine (hM _).trans ?_
  rw [← len_sq]
  rw [div_pow] at h3
  have := mul_le_mul_of_nonneg_left h3 (sq_nonneg c)
  linarith

omit [Fintype I] [DecidableEq ι] in
theorem homog_start (U : Potentials m s t) (i : ι) : (homog (ones m) R x U).1 i = -((R i * (atEnd (ones m) x i)⁻¹) *ᵥ (0 + (loadPot U (t i) - U.2 i))) := rfl

omit [Fintype I] [DecidableEq ι] in
theorem homog_end (U : Potentials m s t) (i : ι) : (homog (ones m) R x U).2 i = -(((R i)ᴴ * (atStart (ones m) x i)⁻¹) *ᵥ (0 + (loadPot U (s i) - U.1 i))) := rfl

omit [Fintype I] in
/-- One message, from messages that are at most as long as those of `V`. -/
theorem message (hc0 : ∀ i, 0 < c i) {p : I → ℝ} (pp : ∀ v, 0 < p v) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (hb : Lows s t x p) {U V : Potentials m s t} (u1 : ∀ i, len (U.1 i) ≤ len (V.1 i))
    (u2 : ∀ i, len (U.2 i) ≤ len (V.2 i)) (i : ι) :
    len2 ((homog (ones m) R x U).1 i) / c i ≤ c i * (into V (t i) ^ 2 / p (t i) ^ 2) ∧ len2 ((homog (ones m) R x U).2 i) / c i ≤ c i * (into V (s i) ^ 2 / p (s i) ^ 2) := by
  obtain ⟨o1, o2⟩ := others_into u1 u2 i
  obtain ⟨f1, f2⟩ := hb.finish i
  obtain ⟨s1, s2⟩ := hb.start i
  have g1 : ∀ y, len2 (R i *ᵥ y) ≤ c i ^ 2 * len2 y := DampingVector.sq_le (hR i)
  have g2 : ∀ y, len2 ((R i)ᴴ *ᵥ y) ≤ c i ^ 2 * len2 y := sq_adjoint (hc0 i) (hR i)
  rw [homog_start, homog_end]
  generalize atEnd (ones m) x i = B at f1 f2 ⊢
  generalize atStart (ones m) x i = A at s1 s2 ⊢
  generalize loadPot U (s i) - U.1 i = a at o1 ⊢
  generalize loadPot U (t i) - U.2 i = b at o2 ⊢
  exact ⟨message_one (hc0 i) (pp _) g1 f1 f2 o2, message_one (hc0 i) (pp _) g2 s1 s2 o1⟩

omit [Fintype I] [∀ v, DecidableEq (m v)] [DecidableEq ι] in
/-- The sum over the messages out of one variable. -/
theorem outgoing (hc0 : ∀ i, 0 < c i) {b : ℝ} {p : I → ℝ} (pp : ∀ v, 0 < p v) (hC : ∀ v, Nonempty (m v) → around s t c v ≤ b * p v) (V : Potentials m s t) (v : I) :
    around s t c v * (into V v ^ 2 / p v ^ 2) ≤ b ^ 2 * ∑ i, ((if s i = v then len2 (V.1 i) / c i else 0) + if t i = v then len2 (V.2 i) / c i else 0) := by
  have h1 := into_sq hc0 V v
  obtain ⟨E, hE⟩ : ∃ E, E = ∑ i, ((if s i = v then len2 (V.1 i) / c i else 0) + if t i = v then len2 (V.2 i) / c i else 0) := ⟨_, rfl⟩
  have E0 : 0 ≤ E := by
    rw [hE]; refine Finset.sum_nonneg fun i _ => ?_
    have h1 := div_nonneg (len2_nonneg (V.1 i)) (hc0 i).le
    have h2 := div_nonneg (len2_nonneg (V.2 i)) (hc0 i).le
    split_ifs <;> positivity
  rw [← hE] at h1 ⊢
  have C0 : 0 ≤ around s t c v := Finset.sum_nonneg fun i _ => by have := (hc0 i).le; split_ifs <;> positivity
  rcases isEmpty_or_nonempty (m v) with hv | hv
  · have h2 : into V v = 0 := by
      have z : ∀ u (w : m u → ℂ), u = v → len w = 0 := fun u w h => by
        subst h; rw [show w = 0 from funext fun a => (hv.false a).elim, len_zero]
      refine Finset.sum_eq_zero fun i _ => ?_
      split_ifs with h3 h4 h4
      · rw [z _ _ h3, z _ _ h4, add_zero]
      · rw [z _ _ h3, add_zero]
      · rw [z _ _ h4, add_zero]
      · rw [add_zero]
    rw [h2]; simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_div, mul_zero]; positivity
  · have h2 : around s t c v / p v ≤ b := by rw [div_le_iff₀ (pp v)]; exact hC v hv
    calc around s t c v * (into V v ^ 2 / p v ^ 2) ≤ around s t c v * (around s t c v * E / p v ^ 2) := mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right h1 (sq_nonneg _)) C0
      _ = (around s t c v / p v) ^ 2 * E := by have := (pp v).ne'; field_simp
      _ ≤ b ^ 2 * E := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (div_nonneg C0 (pp v).le) h2 2) E0

/-- A sweep in which the message `a` sees messages `U a` of its own is bounded by `16 / 5`, as long as they are not longer than those of `V`. -/
theorem bounded (hc0 : ∀ i, 0 < c i) {p : I → ℝ} (pp : ∀ v, 0 < p v) (hC : ∀ v, Nonempty (m v) → around s t c v ≤ 16 / 5 * p v) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (hb : Lows s t x p)
    (V : Potentials m s t) (U : ι ⊕ ι → Potentials m s t) (hU : ∀ a b, size c (pick b (U a)) ≤ size c (pick b V)) : ∑ a, size c (pick a (homog (ones m) R x (U a))) ≤ (16 / 5) ^ 2 * size c V := by
  have shorter : ∀ {n : Type _} [Fintype n] {y w : n → ℂ} {b : ℝ}, 0 < b → len2 y / b ≤ len2 w / b → len y ≤ len w := fun {_ _ _ _ _} b0 h =>
    le_of_sq_le_sq (by rw [len_sq, len_sq]; exact (div_le_div_iff_of_pos_right b0).1 h) (len_nonneg _)
  have u1 : ∀ a k, len ((U a).1 k) ≤ len (V.1 k) := fun a k => shorter (hc0 k) (by simpa only [size_pick, Sum.elim_inl] using hU a (.inl k))
  have u2 : ∀ a k, len ((U a).2 k) ≤ len (V.2 k) := fun a k => shorter (hc0 k) (by simpa only [size_pick, Sum.elim_inr] using hU a (.inr k))
  simp only [size_pick, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr]
  have a1 := fun i => (message hc0 pp hR hb (u1 (.inl i)) (u2 (.inl i)) i).1
  have a2 := fun i => (message hc0 pp hR hb (u1 (.inr i)) (u2 (.inr i)) i).2
  rw [← Finset.sum_add_distrib]
  refine (Finset.sum_le_sum fun i _ => add_le_add (a1 i) (a2 i)).trans ?_
  have e1 : ∑ i, (c i * (into V (t i) ^ 2 / p (t i) ^ 2) + c i * (into V (s i) ^ 2 / p (s i) ^ 2)) = ∑ v, around s t c v * (into V v ^ 2 / p v ^ 2) := by
    rw [around_sum c fun v => into V v ^ 2 / p v ^ 2]; exact Finset.sum_congr rfl fun i _ => by ring
  have e2 : size c V = ∑ v, ∑ i, ((if s i = v then len2 (V.1 i) / c i else 0) + if t i = v then len2 (V.2 i) / c i else 0) := by
    rw [Finset.sum_comm, size]
    exact Finset.sum_congr rfl fun i _ => by simp only [Finset.sum_add_distrib, Finset.sum_ite_eq, Finset.mem_univ, ite_true]; ring
  rw [e1, e2, Finset.mul_sum]
  exact Finset.sum_le_sum fun v _ => outgoing hc0 pp hC V v

/-- The sweep of the potentials has what one round needs. -/
theorem splits (hst : ∀ i, s i ≠ t i) (hc0 : ∀ i, 0 < c i) {p r : ℝ} (r0 : 0 < r) (hr : ∀ i, c i ≤ r) (hrp : r < p) (p0 : 1 / 2 ≤ p) (p1 : p < 1) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (hM : (blend s t R c r).PosSemidef)
    (hb : Cavities s t x p) : Splits (scaled c) (pick (m := m) (s := s) (t := t)) (homog (ones m) R x) (1 - r / p) where
  sum := pick_sum
  same := pick_same
  other := pick_other
  sq v := by
    simp only [scaled_sq hc0, size_pick, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr]
    rw [size, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => add_div _ _ _
  margin v := by
    rw [scaled_sq hc0, RCLike.re_to_complex, scaled_inner hc0]
    exact margin hc0 hr p0 p1 hR hM hb.start hb.finish v
  bound V U hU := by
    simp only [scaled_sq hc0]
    exact bounded hc0 (p := fun _ => p) (fun _ => r0.trans hrp) (fun v _ => (blend_diag hst hc0 hr hM v r0).trans (by linarith)) hR hb.lows V U fun a b => by rw [← scaled_sq hc0, ← scaled_sq hc0]; exact pow_le_pow_left₀ (norm_nonneg _) (hU a b) 2

omit [Fintype I] [DecidableEq ι] in
/-- **The precisions**, when the squares of the other bounds add up to at most `p * (1 - p)` at each end of an edge. -/
theorem cavities (hc0 : ∀ i, 0 < c i) {p r : ℝ} (r0 : 0 < r) (hr : ∀ i, c i ≤ r) (hrp : r < p) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (h1 : ∀ i, around s t (fun j => c j ^ 2) (s i) - c i ^ 2 ≤ p * (1 - p))
    (h2 : ∀ i, around s t (fun j => c j ^ 2) (t i) - c i ^ 2 ≤ p * (1 - p)) :
    ∃ x, Tendsto (fun k => (next (ones m) R)^[k] 0) atTop (𝓝 x) ∧ next (ones m) R x = x ∧ 0 ≤ x ∧ (∀ v, (ones m v - load x v).PosDef) ∧ Cavities s t x p ∧ x ≤ level m s t c (1 / p) := by
  have pp : 0 < p := r0.trans hrp
  have e0 : 1 - (1 - p) = p := by ring
  obtain ⟨u1, u2, u3⟩ := upper_level (m := m) (q := 1 - p) hc0 hR (by linarith) (fun i => by rw [e0]; linarith [h1 i]) (fun i => by rw [e0]; linarith [h2 i])
  rw [e0] at u1 u2 u3
  have hsmall : ∀ v, around s t (fun j => c j ^ 2) v < p := fun v => by
    have h4 : ∀ i, c i ^ 2 < p ^ 2 := fun i => pow_lt_pow_left₀ ((hr i).trans_lt hrp) (hc0 i).le (by norm_num)
    by_cases h : ∃ i, s i = v ∨ t i = v
    · obtain ⟨i, rfl | rfl⟩ := h
      · linarith [h1 i, h4 i]
      · linarith [h2 i, h4 i]
    · push Not at h
      rw [around, Finset.sum_eq_zero fun i _ => by rw [ite_eq_right (h i).1, ite_eq_right (h i).2, add_zero]]; exact pp
  have l0 : 0 ≤ level m s t c (1 / p) := by
    have : ∀ (i : ι) (n : Type _) [Fintype n] [DecidableEq n], (0 : Matrix n n ℂ) ≤ ((1 / p * c i ^ 2 : ℝ) : ℂ) • 1 := fun i n _ _ => Matrix.nonneg_iff_posSemidef.2 (smul_one_pos (by have := hc0 i; positivity)).posSemidef
    exact ⟨fun i => this i _, fun i => this i _⟩
  have hU : Upper (ones m) R (level m s t c (1 / p)) := by
    refine ⟨l0, fun v => ?_, u3⟩
    have e : ones m v - load (level m s t c (1 / p)) v = ((1 - 1 / p * around s t (fun j => c j ^ 2) v : ℝ) : ℂ) • 1 := by rw [load_level]; simp only [ones]; push_cast; module
    rw [e]
    refine smul_one_pos ?_
    rw [one_div_mul_eq_div, sub_pos, div_lt_one pp]; exact hsmall v
  obtain ⟨x, a1, a2, a3, a4, a5⟩ := messages_converge hU
  have a6 := a5 _ hU
  have z : ∀ i, atStart (ones m) (0 : Messages m s t) i = 1 ∧ atEnd (ones m) (0 : Messages m s t) i = 1 := fun i => by
    have h0 : ∀ v, load (0 : Messages m s t) v = 0 := fun v => by simp [load]
    rw [atStart, atEnd, h0, h0]; simp [ones]
  exact ⟨x, a1, a2, a3, a4, ⟨fun i => ⟨(cavity_pos a3 a4 i).1, (u1 i).trans (cavity_anti a6 i).1, (z i).1 ▸ (cavity_anti a3 i).1⟩, fun i => ⟨(cavity_pos a3 a4 i).2, (u2 i).trans (cavity_anti a6 i).2, (z i).2 ▸ (cavity_anti a3 i).2⟩⟩, a6⟩

omit [Fintype I] in
/-- When the precisions are at their limit they stay there. -/
theorem singles_fixed (hx : next (ones m) R x = x) (h : ∀ v, m v → ℂ) (η : ℝ) (j : ℕ → ι ⊕ ι) (κ : Potentials m s t) (τ : ℕ) : (singles (ones m) R h η j (x, κ) τ).1 = x := by
  induction τ with
  | zero => rfl
  | succ τ ih =>
    change put (j τ) (singles (ones m) R h η j (x, κ) τ).1 (next (ones m) R (singles (ones m) R h η j (x, κ) τ).1) = x
    rw [ih, hx]
    rcases j τ with i | i
    · exact Prod.ext (Function.update_eq_self i x.1) rfl
    · exact Prod.ext rfl (Function.update_eq_self i x.2)

omit [Fintype I] [DecidableEq I] [∀ v, DecidableEq (m v)] [DecidableEq ι] in
theorem scaled_inj (hc0 : ∀ i, 0 < c i) (V : Potentials m s t) (hV : scaled c V = 0) : V = 0 := by
  have h3 : size c V = 0 := by rw [← scaled_sq hc0, hV, norm_zero]; norm_num
  have h4 := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => div_nonneg (add_nonneg (len2_nonneg (V.1 i)) (len2_nonneg (V.2 i))) (hc0 i).le).1 h3
  have h5 : ∀ i, len2 (V.1 i) + len2 (V.2 i) = 0 := fun i => (div_eq_zero_iff.1 (h4 i (Finset.mem_univ i))).resolve_right (hc0 i).ne'
  exact Prod.ext (funext fun i => len2_zero (by linarith [h5 i, len2_nonneg (V.2 i)])) (funext fun i => len2_zero (by linarith [h5 i, len2_nonneg (V.1 i)]))

omit [Fintype I] in
/-- One update when the precisions are at their limit. -/
theorem singles_step (hx : next (ones m) R x = x) {h : ∀ v, m v → ℂ} {ν : Potentials m s t} (hν : nextPot (ones m) R h x ν = ν) (η : ℝ) (j : ℕ → ι ⊕ ι) (κ : Potentials m s t) (τ : ℕ) :
    (singles (ones m) R h η j (x, κ) (τ + 1)).2 - ν = (singles (ones m) R h η j (x, κ) τ).2 - ν + (η : ℂ) • pick (j τ) (homog (ones m) R x ((singles (ones m) R h η j (x, κ) τ).2 - ν) - ((singles (ones m) R h η j (x, κ) τ).2 - ν)) := by
  have h1 := singles_fixed hx h η j κ τ
  obtain ⟨N, hN⟩ : ∃ N, N = (singles (ones m) R h η j (x, κ) τ).2 := ⟨_, rfl⟩
  have e1 : (singles (ones m) R h η j (x, κ) (τ + 1)).2 = put (j τ) N (damp η (nextPot (ones m) R h x) N) := by
    change put (j τ) _ (damp η (nextPot (ones m) R h (singles (ones m) R h η j (x, κ) τ).1) _) = _
    rw [h1, hN]
  have e2 : damp η (nextPot (ones m) R h x) N - N = (η : ℂ) • (nextPot (ones m) R h x N - N) := by rw [damp]; module
  have e3 : homog (ones m) R x (N - ν) - (N - ν) = nextPot (ones m) R h x N - N := by rw [nextPot_eq hν N]; abel
  rw [e1, ← hN, e3, put_eq, e2, map_smul]; abel

/-- **A damping for single updates.** The matrix `R i` of the edge `i` has the bound `c i ≤ r`, with `r < p` and `1 / 2 ≤ p < 1`. At each end of an edge the squares of the other bounds add up to at most `p * (1 - p)`, and the matrix `blend`
with the number `r` is not negative. Then every damping `η` up to `(1 - r / p) / 50` is small enough for updates of one message at a time, in rounds of any order: the precisions from zero and the potentials from every start converge,
and the means tend to the solution `μ` of `J μ = h`, where `J` is the joint precision. At the limit of the precisions every round makes the squared size of the error of the potentials smaller by the factor `1 - η * (1 - r / p)`. -/
theorem damping_number (hst : ∀ i, s i ≠ t i) (hc0 : ∀ i, 0 < c i) {p r : ℝ} (r0 : 0 < r) (hr : ∀ i, c i ≤ r) (hrp : r < p) (p0 : 1 / 2 ≤ p) (p1 : p < 1) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1)
    (h1 : ∀ i, around s t (fun j => c j ^ 2) (s i) - c i ^ 2 ≤ p * (1 - p)) (h2 : ∀ i, around s t (fun j => c j ^ 2) (t i) - c i ^ 2 ≤ p * (1 - p)) (hM : (blend s t R c r).PosSemidef) :
    ∃ x : Messages m s t, (∀ v, (ones m v - load x v).PosDef) ∧ ∀ h : ∀ v, m v → ℂ, ∃ (ν : Potentials m s t) (μ : ∀ v, m v → ℂ), (whole s t (ones m) R *ᵥ fun z => μ z.1 z.2) = (fun z => h z.1 z.2) ∧
      ∀ η : ℝ, 0 < η → η ≤ (1 - r / p) / 50 → ∀ j : ℕ → ι ⊕ ι, Rounds j → ∀ κ, Tendsto (singles (ones m) R h η j (0, κ)) atTop (𝓝 (x, ν)) ∧
        (∀ v, Tendsto (fun τ => mean (ones m) h (singles (ones m) R h η j (0, κ) τ).1 (singles (ones m) R h η j (0, κ) τ).2 v) atTop (𝓝 (μ v))) ∧
        ∀ k, size c ((singles (ones m) R h η j (x, κ) (k * Fintype.card (ι ⊕ ι))).2 - ν) ≤ (1 - η * (1 - r / p)) ^ k * size c (κ - ν) := by
  have pp : 0 < p := r0.trans hrp
  obtain ⟨x, a1, a2, a3, a4, hb, -⟩ := cavities (m := m) hc0 r0 hr hrp hR h1 h2
  have hS := splits hst hc0 r0 hr hrp p0 p1 hR hM hb
  have k0 : 0 < 1 - r / p := by rw [sub_pos, div_lt_one pp]; exact hrp
  have k1 : 1 - r / p ≤ 1 := by linarith [div_pos r0 pp]
  have inj := scaled_inj (m := m) (s := s) (t := t) hc0
  refine ⟨x, a4, fun h => ?_⟩
  -- the limit of the potentials
  obtain ⟨ν, hν⟩ : ∃ ν, nextPot (ones m) R h x ν = ν := by
    have h3 : Function.Injective (1 - homog (ones m) R x : Module.End ℂ (Potentials m s t)) := by
      rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
      intro V hV
      have h4 := hS.margin V
      rw [show V - homog (ones m) R x V = 0 from hV, map_zero, inner_zero_right, map_zero] at h4
      have h5 : ‖scaled c V‖ ^ 2 ≤ 0 := nonpos_of_mul_nonpos_right h4 k0
      exact inj V (norm_eq_zero.1 (pow_eq_zero_iff (two_ne_zero)|>.1 (le_antisymm h5 (sq_nonneg _))))
    obtain ⟨ν, h4⟩ := (LinearMap.injective_iff_surjective.1 h3) (nextPot (ones m) R h x 0)
    refine ⟨ν, ?_⟩
    rw [nextPot_affine x 0 ν, sub_zero, ← h4]
    change ν - homog (ones m) R x ν + homog (ones m) R x ν = ν
    abel
  refine ⟨ν, mean (ones m) h x ν, exact_means a2 a3 a4 hν, fun η h3 h4 j hj κ => ?_⟩
  have h5 : Tendsto (singles (ones m) R h η j (0, κ)) atTop (𝓝 (x, ν)) := from_rounds a2 a3 a4 a1 h3 hj.again (fun _ _ _ hδ hd he => from_image inj (fun _ _ _ => hS.converge k0 k1 h3 h4 hj) hδ hd he) hν κ
  refine ⟨h5, fun v => mean_tendsto a4 ((continuous_fst.tendsto _).comp h5) ((continuous_snd.tendsto _).comp h5) v, fun k => ?_⟩
  -- the rate
  obtain ⟨N, hN⟩ : ∃ N : ℕ → Potentials m s t, N = fun τ => (singles (ones m) R h η j (x, κ) τ).2 := ⟨_, rfl⟩
  have N1 : ∀ τ, N (τ + 1) - ν = N τ - ν + (η : ℂ) • pick (j τ) (homog (ones m) R x (N τ - ν) - (N τ - ν)) := fun τ => by rw [hN]; exact singles_step a2 hν η j κ τ
  have hN' : ∀ τ, (singles (ones m) R h η j (x, κ) τ).2 = N τ := fun τ => by rw [hN]
  rw [hN']
  have q0 : 0 ≤ 1 - η * (1 - r / p) := by nlinarith
  induction k with
  | zero => rw [zero_mul, pow_zero, one_mul, hN]; exact le_rfl
  | succ k ih =>
    have h6 := hS.round k1 h3.le h4 (j := fun i => j (k * Fintype.card (ι ⊕ ι) + i)) (e := fun i => N (k * Fintype.card (ι ⊕ ι) + i) - ν) (hj k) fun i _ => N1 _
    rw [scaled_sq hc0, scaled_sq hc0, add_zero] at h6
    rw [Nat.succ_mul, pow_succ']
    exact h6.trans ((mul_le_mul_of_nonneg_left ih q0).trans_eq (mul_assoc _ _ _).symm)

/-! ### The example -/

/-- Four variables, each two with the same coupling. -/
theorem four_nonneg {d b : ℝ} (hb : 0 ≤ b) (hd : b ≤ d) : (whole (m := fun _ : Fin 4 => Unit) (src : Edge (Fin 4) → Fin 4) dst (fun _ => (d : ℂ) • 1) fun _ => (b : ℂ) • 1).PosSemidef := by
  obtain ⟨J, hJ⟩ : ∃ J : Matrix (Fin 4) (Fin 4) ℝ, J = .of fun u v => if u = v then d else b := ⟨_, rfl⟩
  have e1 : whole (m := fun _ : Fin 4 => Unit) (src : Edge (Fin 4) → Fin 4) dst (fun _ => (d : ℂ) • 1) (fun _ => (b : ℂ) • 1) = whole src dst (own J) (coupling J) := by
    congr 1
    · funext v; rw [own, hJ, of_apply, ite_eq_left rfl]; ext i j; simp [MeanConvergence.one]
    · funext i; rw [coupling, hJ, of_apply, ite_eq_right i.2.ne]; ext u v; simp [MeanConvergence.one]
  have hJs : Jᵀ = J := by rw [hJ]; ext u v; simp [eq_comm]
  have e2 : whole src dst (own J) (coupling J) = ((d - b : ℝ) : ℂ) • (1 : Matrix (Σ _ : Fin 4, Unit) (Σ _ : Fin 4, Unit) ℂ) + (b : ℂ) • vecMulVec (fun _ => 1) (star fun _ => 1) := by
    rw [whole_pair hJs, hJ]
    ext ⟨u, i⟩ ⟨v, j⟩
    by_cases h : u = v
    · subst h; simp [vecMulVec_apply]
    · have : (⟨u, i⟩ : Σ _ : Fin 4, Unit) ≠ ⟨v, j⟩ := fun h1 => h (congrArg Sigma.fst h1)
      simp [vecMulVec_apply, h, this]
  rw [e1, e2]
  exact (PosSemidef.one.smul (by exact_mod_cast sub_nonneg.2 hd)).add ((posSemidef_vecMulVec_self_star _).smul (by exact_mod_cast hb))

/-- **The example of `order_matters` with damping.** Without damping there is an order in which the potentials do not converge. With the damping `1 / 200` the precisions from zero and the potentials from every start converge in rounds of
any order, for all data, and the means tend to the solution `μ` of `J μ = h`. -/
theorem order_tamed (h : Fin 4 → Unit → ℂ) : ∃ (x : Messages (fun _ : Fin 4 => Unit) src dst) (ν : Potentials (fun _ : Fin 4 => Unit) src dst) (μ : Fin 4 → Unit → ℂ),
    (whole src dst (ones fun _ => Unit) (coupling K₄) *ᵥ fun z => μ z.1 z.2) = (fun z => h z.1 z.2) ∧ ∀ j : ℕ → Edge (Fin 4) ⊕ Edge (Fin 4), Rounds j → ∀ κ, Tendsto (singles (ones fun _ => Unit)
        (coupling K₄) h (1 / 200) j (0, κ)) atTop (𝓝 (x, ν)) ∧
      ∀ v, Tendsto (fun τ => mean (ones fun _ => Unit) h (singles (ones fun _ => Unit) (coupling K₄) h (1 / 200) j (0, κ) τ).1 (singles (ones fun _ => Unit) (coupling K₄) h (1 / 200) j (0, κ) τ).2 v) atTop (𝓝 (μ v)) := by
  have hR : ∀ i, coupling K₄ i = (a₄ : ℂ) • 1 := fun i => by
    ext a b; simp [coupling, MeanConvergence.one, K₄, (ne_of_lt i.2 : src i ≠ dst i)]
  have hs : ∀ v, around src dst (fun _ : Edge (Fin 4) => a₄ ^ 2) v - a₄ ^ 2 ≤ 3 / 5 * (1 - 3 / 5) := fun v => by rw [around_four, sq, SingleUpdates.a_sq]; norm_num
  have hM : (blend (m := fun _ : Fin 4 => Unit) src dst (coupling K₄) (fun _ => a₄) (9 / 20)).PosSemidef := by
    have h0 : 0 < 9 / 20 + a₄ := by linarith [SingleUpdates.a_pos]
    have e1 : blend (m := fun _ : Fin 4 => Unit) src dst (coupling K₄) (fun _ => a₄) (9 / 20) =
        whole (m := fun _ : Fin 4 => Unit) (src : Edge (Fin 4) → Fin 4) dst (fun _ => ((1 - 3 * (5 / 8 * (a₄ / (9 / 20 + a₄))) : ℝ) : ℂ) • 1) fun _ => ((3 / 8 / (9 / 20 + a₄) * a₄ : ℝ) : ℂ) • 1 := by
      rw [blend]; congr 1
      · funext v; rw [around_four]
      · funext i; rw [hR, smul_smul, ← Complex.ofReal_mul]
    rw [e1]
    refine four_nonneg (by have := SingleUpdates.a_pos; positivity) ?_
    have h1 : a₄ / (9 / 20 + a₄) ≤ 4 / 9 := by rw [div_le_iff₀ h0]; linarith [SingleUpdates.a_lt]
    have h2 : 3 / 8 / (9 / 20 + a₄) * a₄ = 3 / 8 * (a₄ / (9 / 20 + a₄)) := by ring
    rw [h2]; linarith
  obtain ⟨x, -, H⟩ := damping_number (m := fun _ : Fin 4 => Unit) (s := src) (t := dst) (R := coupling K₄) (c := fun _ => a₄) (p := 3 / 5)
      (r := 9 / 20) (fun i => ne_of_lt i.2) (fun _ => SingleUpdates.a_pos) (by norm_num) (fun _ => by linarith [SingleUpdates.a_lt])
    (by norm_num) (by norm_num) (by norm_num) (fun i => le_of_eq (by
      rw [hR, conjTranspose_smul, conjTranspose_one, Complex.star_def, Complex.conj_ofReal, smul_mul_smul_comm, Matrix.mul_one]; push_cast; rw [sq])) (fun i => hs _) (fun i => hs _) hM
  obtain ⟨ν, μ, h1, h2⟩ := H h
  exact ⟨x, ν, μ, h1, fun j hj κ => ⟨(h2 (1 / 200) (by norm_num) (by norm_num) j hj κ).1, (h2 (1 / 200) (by norm_num) (by norm_num) j hj κ).2.1⟩⟩

end Lenticulum.SingleRate
