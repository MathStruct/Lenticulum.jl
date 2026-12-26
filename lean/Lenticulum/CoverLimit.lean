import Lenticulum.RegularGraphs
import Mathlib.Algebra.Order.Chebyshev

/-!
# The limit of covers without absolute convergence

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `LoopWords.lean` and `GraphWords.lean`. There the sum over the reduced words converges absolutely (`Summing`). Here only the sum of its *squares*
converges (`Squares`), and the exact covariances of the covers are bounded in the mean over the copies.

* `mul_partial`: the words up to a length invert the joint precision, up to an error that has only words of this length and of the next one.
* `tendsto_squares`: if the traces of the words vanish, the mean square of a finite sum of words tends to the sum of the squares.
* `cover_limit`, `graph_limit`: the exact covariances of the covers, averaged over the copies, tend to the covariance of belief propagation.
* `squares_of_weights`, `regular_limit`: the squares can be summed if the squares of the transports contract, on regular graphs whenever `4 q r ^ 2 < σ ^ 2`.
-/

open Matrix Filter Topology
open scoped ComplexOrder Kronecker

namespace Lenticulum.CoverLimit

open SeveralLoops LoopWords GraphWords

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-! ### Words of one length -/

/-- The words with `k` letters. -/
def words (L : Type*) [Fintype L] : ℕ → Finset (List L)
  | 0 => {[]}
  | k + 1 => ((Finset.univ : Finset L) ×ˢ words L k).map ⟨fun q => q.1 :: q.2, fun _ _ h => Prod.ext (List.cons.inj h).1 (List.cons.inj h).2⟩

theorem sum_words {L E : Type*} [Fintype L] [AddCommMonoid E] (k : ℕ) (g : List L → E) : ∑ w ∈ words L (k + 1), g w = ∑ l, ∑ w ∈ words L k, g (l :: w) := by
  rw [words, Finset.sum_map, Finset.sum_product]; rfl

theorem length_words {L : Type*} [Fintype L] : ∀ {k : ℕ} {w : List L}, w ∈ words L k → w.length = k
  | 0, w, h => by rw [words, Finset.mem_singleton] at h; rw [h]; rfl
  | k + 1, w, h => by
    rw [words, Finset.mem_map] at h
    obtain ⟨q, hq, rfl⟩ := h
    exact congrArg (· + 1) (length_words (Finset.mem_product.1 hq).2)

/-- What can be summed over all words is small on the long words. -/
theorem tendsto_words {L : Type*} [Fintype L] {g : List L → ℝ} (hg : Summable g) : Tendsto (fun k => ∑ w ∈ words L k, g w) atTop (𝓝 0) := by
  classical
  rw [Metric.tendsto_atTop]
  intro ε hε
  obtain ⟨s, hs⟩ := summable_iff_vanishing_norm.1 hg ε hε
  refine ⟨s.sup List.length + 1, fun k hk => ?_⟩
  rw [dist_zero_right]
  refine hs _ (Finset.disjoint_left.2 fun w hw hws => ?_)
  have h1 := Finset.le_sup (f := List.length) hws
  rw [length_words hw] at h1; omega

section Ring

variable {𝔸 : Type*} [Ring 𝔸]

/-- The sum over the reduced words with `k` letters. -/
noncomputable def sphere (t : ι × Bool → 𝔸) (k : ℕ) : 𝔸 := ∑ w ∈ words (ι × Bool) k, along t w

/-- The sum over the reduced words with `k` letters that begin with `l`. -/
noncomputable def sector (t : ι × Bool → 𝔸) (k : ℕ) (l : ι × Bool) : 𝔸 := ∑ w ∈ words (ι × Bool) k, if w.head? = some l then along t w else 0

theorem sphere_succ (t : ι × Bool → 𝔸) (k : ℕ) : sphere t (k + 1) = ∑ l, sector t (k + 1) l := by
  simp only [sphere, sector]
  rw [Finset.sum_comm, sum_words, sum_words]
  refine Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun w _ => ?_
  simp

theorem sector_succ (t : ι × Bool → 𝔸) (k : ℕ) (l : ι × Bool) : sector t (k + 1) l = t l * (sphere t k - sector t k (bar l)) := by
  simp only [sphere, sector]
  rw [sum_words, Finset.sum_eq_single l (fun a _ ha => Finset.sum_eq_zero fun w _ => by simp [ha]) (by simp), ← Finset.sum_sub_distrib, Finset.mul_sum]
  refine Finset.sum_congr rfl fun w _ => ?_
  rw [List.head?_cons, ite_eq_left rfl, along_cons]

omit [DecidableEq ι] in
theorem sphere_zero (t : ι × Bool → 𝔸) : sphere t 0 = 1 := by simp [sphere, words, along]

theorem sector_zero (t : ι × Bool → 𝔸) (l : ι × Bool) : sector t 0 l = 0 := by simp [sector, words]

/-- **The words up to the length `k`, applied to the joint precision.** What is left over has only words with `k` and `k + 1` letters. -/
theorem mul_partial {S B : 𝔸} {a t V : ι × Bool → 𝔸} (hV : ∀ l, V l = B - a l * t (bar l)) (ht : ∀ l, V l * t l = -a l) (hB : B = S + ∑ l, a l * t (bar l)) : ∀ k : ℕ,
    (S + ∑ l, a l) * ∑ j ∈ Finset.range (k + 1), sphere t j =
      B + ∑ l, a l * t (bar l) * (sector t (k + 1) l + sector t k l) - B * sphere t (k + 1) - (∑ l, a l * t (bar l)) * sphere t k
  | 0 => by
    have h1 : ∀ l, a l = a l * t (bar l) * sector t 1 l - B * sector t 1 l := fun l => by
      have h2 := ht l
      rw [hV l] at h2
      have h3 : sector t 1 l = t l := by rw [sector_succ, sphere_zero, sector_zero, sub_zero, mul_one]
      rw [h3, ← sub_mul, ← neg_sub B, neg_mul, h2, neg_neg]
    have h2 : ∑ l, a l = ∑ l, a l * t (bar l) * sector t 1 l - B * sphere t 1 := by rw [sphere_succ, Finset.mul_sum, ← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun l _ => h1 l
    simp only [zero_add, Finset.sum_range_one, sphere_zero, mul_one, sector_zero, add_zero]
    have h3 : S = B - ∑ l, a l * t (bar l) := eq_sub_of_add_eq hB.symm
    rw [h2, h3]; abel
  | k + 1 => by
    have h1 : ∀ l, a l * sphere t (k + 1) = a l * t (bar l) * sector t (k + 2) l - B * sector t (k + 2) l + a l * t (bar l) * sphere t k - a l * t (bar l) * sector t k l := fun l => by
      have h2 : V l * sector t (k + 2) l = -(a l * (sphere t (k + 1) - sector t (k + 1) (bar l))) := by rw [sector_succ, ← mul_assoc, ht, neg_mul]
      have h3 : a l * sector t (k + 1) (bar l) = a l * t (bar l) * (sphere t k - sector t k l) := by rw [sector_succ, bar_bar, mul_assoc]
      rw [hV l, mul_sub (a l), h3] at h2
      have h4 : a l * sphere t (k + 1) = a l * t (bar l) * (sphere t k - sector t k l) - (B - a l * t (bar l)) * sector t (k + 2) l := by rw [h2]; abel
      rw [h4]; noncomm_ring
    have h2 : (∑ l, a l) * sphere t (k + 1) = ∑ l, a l * t (bar l) * sector t (k + 2) l - B * sphere t (k + 2) + (∑ l, a l * t (bar l)) * sphere t k - ∑ l, a l * t (bar l) * sector t k l := by
      rw [sphere_succ t (k + 1), Finset.mul_sum, Finset.sum_mul, Finset.sum_mul, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun l _ => h1 l
    have h3 : S = B - ∑ l, a l * t (bar l) := eq_sub_of_add_eq hB.symm
    rw [Finset.sum_range_succ, mul_add, mul_partial hV ht hB k, add_mul, h2]
    simp only [mul_add, Finset.sum_add_distrib]
    rw [h3, sub_mul]; abel

/-- The same, with an error that is sorted by the first letter. -/
theorem mul_partial' {S B : 𝔸} {a t V : ι × Bool → 𝔸} (hV : ∀ l, V l = B - a l * t (bar l)) (ht : ∀ l, V l * t l = -a l) (hB : B = S + ∑ l, a l * t (bar l)) (k : ℕ) :
    (S + ∑ l, a l) * ∑ j ∈ Finset.range (k + 2), sphere t j =
      B + ∑ l, ((a l * t (bar l) - B) * sector t (k + 2) l + (a l * t (bar l) - ∑ l, a l * t (bar l)) * sector t (k + 1) l) := by
  rw [mul_partial hV ht hB (k + 1), sphere_succ, sphere_succ, Finset.mul_sum, Finset.mul_sum, add_sub_assoc, add_sub_assoc, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  refine congrArg _ (Finset.sum_congr rfl fun l _ => ?_)
  noncomm_ring

end Ring

/-! ### Mean squares -/

section Squares

variable {n k p : Type*} [Fintype n] [Fintype k] [Fintype p]

/-- The sum of the squares of the entries. -/
noncomputable def sq (M : Matrix n k ℂ) : ℝ := ∑ x, ∑ y, ‖M x y‖ ^ 2

theorem sq_nonneg' (M : Matrix n k ℂ) : 0 ≤ sq M := Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => by positivity

theorem sq_add_le (M N : Matrix n k ℂ) : sq (M + N) ≤ 2 * (sq M + sq N) := by
  simp only [sq, ← Finset.sum_add_distrib, Finset.mul_sum]
  refine Finset.sum_le_sum fun x _ => Finset.sum_le_sum fun y _ => ?_
  have h1 := norm_add_le (M x y) (N x y)
  rw [Matrix.add_apply]
  nlinarith [norm_nonneg (M x y + N x y), sq_nonneg (‖M x y‖ - ‖N x y‖)]

theorem sq_sum_le {L : Type*} (s : Finset L) (M : L → Matrix n k ℂ) : sq (∑ l ∈ s, M l) ≤ s.card * ∑ l ∈ s, sq (M l) := by
  have h1 : ∀ x y, ‖(∑ l ∈ s, M l) x y‖ ^ 2 ≤ s.card * ∑ l ∈ s, ‖M l x y‖ ^ 2 := fun x y => by
    rw [Matrix.sum_apply]
    exact (pow_le_pow_left₀ (norm_nonneg _) (norm_sum_le _ _) 2).trans sq_sum_le_card_mul_sum_sq
  refine (Finset.sum_le_sum fun x _ => Finset.sum_le_sum fun y _ => h1 x y).trans (le_of_eq ?_)
  simp only [sq, ← Finset.mul_sum]
  congr 1
  exact (Finset.sum_congr rfl fun x _ => Finset.sum_comm).trans Finset.sum_comm

theorem sq_mul_le (M : Matrix n k ℂ) (N : Matrix k p ℂ) : sq (M * N) ≤ sq M * sq N := by
  have h1 : ∀ x y, ‖(M * N) x y‖ ^ 2 ≤ (∑ z, ‖M x z‖ ^ 2) * ∑ z, ‖N z y‖ ^ 2 := fun x y => by
    rw [Matrix.mul_apply]
    refine (pow_le_pow_left₀ (norm_nonneg _) ((norm_sum_le _ _).trans (Finset.sum_le_sum fun z _ => norm_mul_le _ _)) 2).trans ?_
    exact Finset.sum_mul_sq_le_sq_mul_sq _ _ _
  refine (Finset.sum_le_sum fun x _ => Finset.sum_le_sum fun y _ => h1 x y).trans (le_of_eq ?_)
  simp only [sq, ← Finset.mul_sum, ← Finset.sum_mul]
  rw [Finset.sum_comm (f := fun z y => ‖N z y‖ ^ 2)]

/-- The part of a matrix that belongs to one copy. -/
def slice (M : Matrix (n × p) k ℂ) (a : p) : Matrix n k ℂ := fun z y => M (z, a) y

/-- A matrix on the variable alone. -/
theorem sq_kron_mul_le [DecidableEq p] (c : Matrix n n ℂ) (M : Matrix (n × p) k ℂ) : sq ((c ⊗ₖ (1 : Matrix p p ℂ)) * M) ≤ sq c * sq M := by
  have e : ∀ x a y, ((c ⊗ₖ (1 : Matrix p p ℂ)) * M) (x, a) y = (c * slice M a) x y := fun x a y => by
    rw [Matrix.mul_apply, Matrix.mul_apply, Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun z _ => ?_
    rw [Finset.sum_eq_single a (fun b _ hb => by simp [kroneckerMap_apply, hb.symm]) (by simp)]
    simp [kroneckerMap_apply, slice]
  have h1 : sq ((c ⊗ₖ (1 : Matrix p p ℂ)) * M) = ∑ a, sq (c * slice M a) := by
    simp only [sq]; rw [Fintype.sum_prod_type, Finset.sum_comm]; simp only [e]
  have h2 : sq M = ∑ a, sq (slice M a) := by simp only [sq]; rw [Fintype.sum_prod_type, Finset.sum_comm]; rfl
  rw [h1, h2, Finset.mul_sum]
  exact Finset.sum_le_sum fun a _ => sq_mul_le _ _

omit [Fintype n] in
theorem average_sum {L : Type*} (s : Finset L) (M : L → Matrix (n × p) (n × p) ℂ) (i j : n) : average (∑ l ∈ s, M l) i j = ∑ l ∈ s, average (M l) i j := by
  simp only [average, Matrix.sum_apply]; rw [Finset.sum_comm, Finset.mul_sum]

theorem average_mul_le (M N : Matrix (n × p) (n × p) ℂ) (i j : n) : ‖average (M * N) i j‖ ^ 2 ≤ ((Fintype.card p : ℝ)⁻¹ * sq M) * ((Fintype.card p : ℝ)⁻¹ * sq N) := by
  have h1 : ‖∑ a, (M * N) (i, a) (j, a)‖ ^ 2 ≤ sq M * sq N := by
    have h2 : ‖∑ a, (M * N) (i, a) (j, a)‖ ≤ ∑ q : p × (n × p), ‖M (i, q.1) q.2‖ * ‖N q.2 (j, q.1)‖ := by
      rw [Fintype.sum_prod_type]
      refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun a _ => ?_)
      rw [Matrix.mul_apply]
      exact (norm_sum_le _ _).trans (Finset.sum_le_sum fun z _ => norm_mul_le _ _)
    refine (pow_le_pow_left₀ (norm_nonneg _) h2 2).trans ((Finset.sum_mul_sq_le_sq_mul_sq _ _ _).trans ?_)
    refine mul_le_mul ?_ ?_ (Finset.sum_nonneg fun _ _ => by positivity) (sq_nonneg' _)
    · rw [Fintype.sum_prod_type, sq, Fintype.sum_prod_type]
      exact Finset.single_le_sum (f := fun x => ∑ a, ∑ y, ‖M (x, a) y‖ ^ 2) (fun _ _ => Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => by positivity) (Finset.mem_univ i)
    · rw [Fintype.sum_prod_type, Finset.sum_comm, sq]
      refine Finset.sum_le_sum fun z _ => ?_
      rw [Fintype.sum_prod_type]
      exact Finset.single_le_sum (f := fun x => ∑ a, ‖N z (x, a)‖ ^ 2) (fun _ _ => Finset.sum_nonneg fun _ _ => by positivity) (Finset.mem_univ j)
  rw [average, norm_mul, norm_inv, Complex.norm_natCast, mul_pow]
  calc _ ≤ (Fintype.card p : ℝ)⁻¹ ^ 2 * (sq M * sq N) := mul_le_mul_of_nonneg_left h1 (by positivity)
    _ = _ := by ring

theorem sq_eq_trace (M : Matrix n k ℂ) : ((sq M : ℝ) : ℂ) = (Mᴴ * M).trace := by
  simp only [sq, trace, diag_apply, Matrix.mul_apply, conjTranspose_apply]
  rw [Finset.sum_comm]
  push_cast
  refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => ?_
  rw [Complex.star_def, mul_comm, Complex.mul_conj, Complex.normSq_eq_norm_sq]; push_cast; rfl

end Squares

/-! ### Traces of words -/

omit [Fintype ι] in
/-- Two different reduced words differ by a nonempty reduced word. -/
theorem exists_quotient {v w : List (ι × Bool)} (hv : FreeGroup.IsReduced v) (hw : FreeGroup.IsReduced w) (h : v ≠ w) : ∃ u : List (ι × Bool), FreeGroup.IsReduced u ∧ u ≠ [] ∧
    ∀ {p : Type*} [Fintype p] [DecidableEq p] {U : ι → Matrix p p ℂ}, (∀ i, U i ∈ unitaryGroup p ℂ) → ((v.map (unit U)).prod)ᴴ * (w.map (unit U)).prod = (u.map (unit U)).prod := by
  refine ⟨((FreeGroup.mk v)⁻¹ * FreeGroup.mk w).toWord, FreeGroup.isReduced_toWord, fun h1 => h ?_, fun {p} _ _ {U} hU => ?_⟩
  · have h2 := inv_mul_eq_one.1 (FreeGroup.toWord_eq_nil_iff.1 h1)
    have h3 := congrArg FreeGroup.toWord h2
    rwa [FreeGroup.toWord_mk, FreeGroup.toWord_mk, hv.reduce_eq, hw.reduce_eq] at h3
  · obtain ⟨ψ, hψ⟩ : ∃ ψ : FreeGroup ι →* unitaryGroup p ℂ, ψ = FreeGroup.lift fun i => ⟨U i, hU i⟩ := ⟨_, rfl⟩
    have key : ∀ x : List (ι × Bool), ((ψ (FreeGroup.mk x) : unitaryGroup p ℂ) : Matrix p p ℂ) = (x.map (unit U)).prod := fun x => by
      rw [hψ, FreeGroup.lift_mk]
      induction x with
      | nil => simp
      | cons l x ih =>
        rw [List.map_cons, List.prod_cons, Submonoid.coe_mul, ih, List.map_cons, List.prod_cons]
        obtain ⟨i, _ | _⟩ := l <;> rfl
    rw [← key, ← key, ← key, FreeGroup.mk_toWord, map_mul, map_inv]; rfl

section Limit

variable {n : Type*} [Fintype n] [DecidableEq n] {p : ℕ → Type*} [∀ N, Fintype (p N)] [∀ N, DecidableEq (p N)] [∀ N, Nonempty (p N)] {U : ∀ N, ι → Matrix (p N) (p N) ℂ}

/-- The normalised traces of all nonempty reduced words vanish in the limit. -/
def Vanishing (U : ∀ N, ι → Matrix (p N) (p N) ℂ) : Prop :=
  ∀ w : List (ι × Bool), FreeGroup.IsReduced w → w ≠ [] → Tendsto (fun N => (Fintype.card (p N) : ℂ)⁻¹ * (w.map (unit (U N))).prod.trace) atTop (𝓝 0)

omit [Fintype ι] [DecidableEq n] in
/-- **Different words are orthogonal in the limit**: the mean square of a finite sum of reduced words tends to the sum of the squares. -/
theorem tendsto_squares (hU : ∀ N i, U N i ∈ unitaryGroup (p N) ℂ) (ht : Vanishing U) (F : Finset (List (ι × Bool))) (M : List (ι × Bool) → Matrix n n ℂ) (hM : ∀ w, ¬ FreeGroup.IsReduced w → M w = 0) :
    Tendsto (fun N => (Fintype.card (p N) : ℝ)⁻¹ * sq (∑ w ∈ F, M w ⊗ₖ (w.map (unit (U N))).prod)) atTop (𝓝 (∑ w ∈ F, sq (M w))) := by
  have h1 : ∀ N, (((Fintype.card (p N) : ℝ)⁻¹ * sq (∑ w ∈ F, M w ⊗ₖ (w.map (unit (U N))).prod) : ℝ) : ℂ) =
      ∑ v ∈ F, ∑ w ∈ F, ((M v)ᴴ * M w).trace * ((Fintype.card (p N) : ℂ)⁻¹ * (((v.map (unit (U N))).prod)ᴴ * (w.map (unit (U N))).prod).trace) := fun N => by
    rw [Complex.ofReal_mul, sq_eq_trace, conjTranspose_sum, Finset.sum_mul_sum, trace_sum, Finset.mul_sum]
    push_cast
    refine Finset.sum_congr rfl fun v _ => ?_
    rw [trace_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun w _ => ?_
    rw [conjTranspose_kronecker, ← mul_kronecker_mul, trace_kronecker]; ring
  have h2 : Tendsto (fun N => (((Fintype.card (p N) : ℝ)⁻¹ * sq (∑ w ∈ F, M w ⊗ₖ (w.map (unit (U N))).prod) : ℝ) : ℂ)) atTop (𝓝 (∑ v ∈ F, ∑ w ∈ F, if v = w then ((M v)ᴴ * M w).trace else 0)) := by
    simp only [h1]
    refine tendsto_finsetSum _ fun v _ => tendsto_finsetSum _ fun w _ => ?_
    split_ifs with h3
    · subst h3
      refine tendsto_const_nhds.congr fun N => ?_
      have h4 : (Fintype.card (p N) : ℂ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
      have h5 : ((v.map (unit (U N))).prod)ᴴ * (v.map (unit (U N))).prod = 1 := mem_unitaryGroup_iff'.1 (prod_mem (hU N) v)
      rw [h5, trace_one, inv_mul_cancel₀ h4, mul_one]
    · by_cases hv : FreeGroup.IsReduced v
      · by_cases hw : FreeGroup.IsReduced w
        · obtain ⟨u, hu, hu0, hu'⟩ := exists_quotient hv hw h3
          have h4 := (ht u hu hu0).const_mul ((M v)ᴴ * M w).trace
          rw [mul_zero] at h4
          exact h4.congr fun N => by rw [hu' (hU N)]
        · simp [hM w hw]
      · simp [hM v hv]
  have h3 := (Complex.continuous_re.tendsto _).comp h2
  have h4 : (∑ v ∈ F, ∑ w ∈ F, if v = w then ((M v)ᴴ * M w).trace else 0) = ((∑ w ∈ F, sq (M w) : ℝ) : ℂ) := by
    push_cast
    refine Finset.sum_congr rfl fun v hv => ?_
    rw [Finset.sum_ite_eq F v, ite_eq_left hv, sq_eq_trace]
  rw [h4] at h3
  exact h3

/-- The squares of the entries can be summed over the reduced words. -/
def Squares (T : ι × Bool → Matrix n n ℂ) : Prop := ∀ i j, Summable fun w => ‖along T w i j‖ ^ 2

omit [Fintype ι] [DecidableEq ι] in
/-- Absolute convergence is more. -/
theorem squares_of_summing {T : ι × Bool → Matrix n n ℂ} (h : Summing T) : Squares T := fun i j => by
  have h1 := (h i j).tendsto_cofinite_zero.eventually (gt_mem_nhds one_pos)
  refine Summable.of_norm_bounded_eventually (h i j) (h1.mono fun w hw => ?_)
  rw [Real.norm_of_nonneg (by positivity)]
  nlinarith [norm_nonneg (along T w i j)]

variable {S B : Matrix n n ℂ} {R V V' : ι → Matrix n n ℂ}

/-- What the truncated sum over words misses, for one set of unitary matrices. -/
theorem exists_remainder (h : Bouquet S R V V' B) : ∃ c c' : ι × Bool → Matrix n n ℂ, ∀ {q : Type*} [Fintype q] [DecidableEq q] {W : ι → Matrix q q ℂ}, (∀ i, W i ∈ unitaryGroup q ℂ) → ∀ k : ℕ,
    twisted S R W * ((∑ j ∈ Finset.range (k + 2), sphere (fun l => turn R V V' l ⊗ₖ unit W l) j) * (B⁻¹ ⊗ₖ 1)) =
      1 + ∑ l, ((c l ⊗ₖ 1) * (sector (fun l => turn R V V' l ⊗ₖ unit W l) (k + 2) l * (B⁻¹ ⊗ₖ 1)) + (c' l ⊗ₖ 1) * (sector (fun l => turn R V V' l ⊗ₖ unit W l) (k + 1) l * (B⁻¹ ⊗ₖ 1))) := by
  obtain ⟨C, hC⟩ : ∃ C : ι × Bool → Matrix n n ℂ, C = fun l => bif l.2 then V' l.1 else V l.1 := ⟨_, rfl⟩
  refine ⟨fun l => (B - C l) - B, fun l => (B - C l) - ∑ l, (B - C l), fun {q} _ _ {W} hW k => ?_⟩
  have hCu : ∀ l, IsUnit (C l).det := fun l => by
    rw [hC]
    obtain ⟨i, _ | _⟩ := l
    · exact VectorLoop.det_unit (h.posV i)
    · exact VectorLoop.det_unit (h.posV' i)
  have hm : ∀ l, coupling R l * turn R V V' (bar l) = B - C l := fun l => by
    rw [hC]
    obtain ⟨i, _ | _⟩ := l
    · simp only [coupling, turn, bar, Bool.cond_false, Bool.cond_true, Bool.not_false, Matrix.mul_neg]; rw [h.cavity i]; noncomm_ring
    · simp only [coupling, turn, bar, Bool.cond_false, Bool.cond_true, Bool.not_true, Matrix.mul_neg]; rw [h.cavity' i]; noncomm_ring
  have hk : ∀ l, (coupling R l ⊗ₖ unit W l) * (turn R V V' (bar l) ⊗ₖ unit W (bar l)) = (B - C l) ⊗ₖ 1 := fun l => by rw [← mul_kronecker_mul, hm, unit_mul_bar hW]
  have hs : ∑ l, (B - C l) = B - S := by
    rw [Fintype.sum_prod_type]
    simp only [Fintype.sum_bool, hC, Bool.cond_true, Bool.cond_false]
    have e1 : ∀ i, B - V' i + (B - V i) = -(R i * (V i)⁻¹ * (R i)ᴴ + (R i)ᴴ * (V' i)⁻¹ * R i) := fun i => by
      have a : B - V' i = -(R i * (V i)⁻¹ * (R i)ᴴ) := by rw [sub_eq_iff_eq_add]; conv_rhs => rw [h.cavity' i]
                                                          abel
      have b : B - V i = -((R i)ᴴ * (V' i)⁻¹ * R i) := by rw [sub_eq_iff_eq_add]; conv_rhs => rw [h.cavity i]
                                                          abel
      rw [a, b]; abel
    have e2 : B - S = -∑ i, (R i * (V i)⁻¹ * (R i)ᴴ + (R i)ᴴ * (V' i)⁻¹ * R i) := by rw [sub_eq_iff_eq_add]; exact h.belief.trans (by abel)
    rw [e2, ← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun i _ => e1 i
  have e : twisted S R W = S ⊗ₖ 1 + ∑ l, coupling R l ⊗ₖ unit W l := by
    rw [twisted, Fintype.sum_prod_type]; simp only [Fintype.sum_bool, coupling, unit, Bool.cond_true, Bool.cond_false]
  have h1 := mul_partial' (S := S ⊗ₖ (1 : Matrix q q ℂ)) (B := B ⊗ₖ 1) (a := fun l => coupling R l ⊗ₖ unit W l) (t := fun l => turn R V V' l ⊗ₖ unit W l) (V := fun l => C l ⊗ₖ 1)
    (fun l => by simp only [hk]; rw [← sub_kron, sub_sub_cancel])
    (fun l => by rw [← mul_kronecker_mul, Matrix.one_mul, turn, Matrix.mul_neg, ← Matrix.mul_assoc, ← congrFun hC l, mul_nonsing_inv _ (hCu l), Matrix.one_mul, neg_kron])
    (by simp only [hk]; rw [← sum_kron, hs, ← add_kronecker, add_sub_cancel]) k
  rw [← e] at h1
  rw [← Matrix.mul_assoc, h1, Matrix.add_mul, ← mul_kronecker_mul, mul_nonsing_inv _ (VectorLoop.det_unit h.pos), Matrix.one_mul, one_kronecker_one, Finset.sum_mul]
  refine congrArg _ (Finset.sum_congr rfl fun l _ => ?_)
  simp only [hk]
  rw [← sum_kron, ← sub_kron, ← sub_kron, Matrix.add_mul, Matrix.mul_assoc, Matrix.mul_assoc]

/-- **An approximate inverse from finitely many words.** If the squares of the words can be summed and the traces vanish, then for every `ε` the words up to some length invert the joint precisions of large covers up to a mean square
error `ε`. Their own mean squares have a bound that does not depend on `ε`, and their averages over the copies tend to the covariance of propagation. -/
theorem exists_approx (h : Bouquet S R V V' B) (hq : Squares (turn R V V')) (hU : ∀ N i, U N i ∈ unitaryGroup (p N) ℂ) (ht : Vanishing U) : ∃ M : ℝ, 0 ≤ M ∧ ∀ ε : ℝ, 0 < ε →
    ∃ X : ∀ N, Matrix (n × p N) (n × p N) ℂ, (∀ᶠ N in atTop, (Fintype.card (p N) : ℝ)⁻¹ * sq (X N) ≤ M ∧ (Fintype.card (p N) : ℝ)⁻¹ * sq (twisted S R (U N) * X N - 1) ≤ ε) ∧
      ∀ i j, Tendsto (fun N => average (X N) i j) atTop (𝓝 (B⁻¹ i j)) := by
  obtain ⟨c, c', hc⟩ := exists_remainder h
  obtain ⟨T, hT⟩ : ∃ T, T = turn R V V' := ⟨_, rfl⟩
  rw [← hT] at hc hq
  have hp : ∀ N, (0 : ℝ) < Fintype.card (p N) := fun N => by exact_mod_cast Fintype.card_pos
  -- the truncated sums
  have hZ : ∀ k i j, Tendsto (fun N => average ((∑ j ∈ Finset.range (k + 2), sphere (fun l => T l ⊗ₖ unit (U N) l) j) * (B⁻¹ ⊗ₖ 1)) i j) atTop (𝓝 (B⁻¹ i j)) := fun k i j => by
    have e1 : ∀ N, average ((∑ j ∈ Finset.range (k + 2), sphere (fun l => T l ⊗ₖ unit (U N) l) j) * (B⁻¹ ⊗ₖ 1)) i j =
        ∑ a ∈ Finset.range (k + 2), ∑ w ∈ words (ι × Bool) a, (along T w * B⁻¹) i j * ((Fintype.card (p N) : ℂ)⁻¹ * (w.map (unit (U N))).prod.trace) := fun N => by
      rw [Finset.sum_mul, average_sum]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [sphere, Finset.sum_mul, average_sum]
      refine Finset.sum_congr rfl fun w _ => ?_
      rw [along_kronecker, ← mul_kronecker_mul, Matrix.mul_one, average_kronecker]
    simp only [e1]
    have e3 : B⁻¹ i j = ∑ a ∈ Finset.range (k + 2), if a = 0 then B⁻¹ i j else 0 := by simp
    conv in 𝓝 _ => rw [e3]
    refine tendsto_finsetSum _ fun a _ => ?_
    split_ifs with ha
    · subst ha
      refine tendsto_const_nhds.congr fun N => ?_
      have : (Fintype.card (p N) : ℂ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
      simp [words, along, trace_one, this]
    · rw [← Finset.sum_const_zero (s := words (ι × Bool) a)]
      refine tendsto_finsetSum _ fun w hw => ?_
      by_cases hr : FreeGroup.IsReduced w
      · have h0 : w ≠ [] := fun h0 => ha (by rw [← length_words hw, h0]; rfl)
        simpa using (ht w hr h0).const_mul ((along T w * B⁻¹) i j)
      · simp [along, hr]
  -- the squares of the words of one length
  obtain ⟨g, hg⟩ : ∃ g : ℕ → ℝ, g = fun k => ∑ w ∈ words (ι × Bool) k, sq (along T w) * sq B⁻¹ := ⟨_, rfl⟩
  have hg0 : Tendsto g atTop (𝓝 0) := by
    rw [hg]; refine tendsto_words (Summable.mul_right _ ?_)
    exact summable_sum fun x _ => summable_sum fun y _ => hq x y
  have hQ : ∀ k l, ∃ s : ℝ, s ≤ g k ∧ Tendsto (fun N => (Fintype.card (p N) : ℝ)⁻¹ * sq (sector (fun l => T l ⊗ₖ unit (U N) l) k l * (B⁻¹ ⊗ₖ 1))) atTop (𝓝 s) := fun k l => by
    have h1 := tendsto_squares hU ht (words (ι × Bool) k) (fun w => if w.head? = some l then along T w * B⁻¹ else 0) fun w hw => by simp [along, hw]
    refine ⟨_, ?_, h1.congr fun N => ?_⟩
    · rw [hg]
      refine Finset.sum_le_sum fun w _ => ?_
      split_ifs
      · exact sq_mul_le _ _
      · rw [show sq (0 : Matrix n n ℂ) = 0 by simp [sq]]; exact mul_nonneg (sq_nonneg' _) (sq_nonneg' _)
    · congr 2
      rw [sector, Finset.sum_mul]
      refine Finset.sum_congr rfl fun w _ => ?_
      split_ifs
      · rw [along_kronecker, ← mul_kronecker_mul, Matrix.mul_one]
      · rw [zero_kronecker, Matrix.zero_mul]
  choose s hs hsT using hQ
  -- the bound for the error
  obtain ⟨b, hb⟩ : ∃ b : ℕ → ℕ → ℝ, b = fun k N => (Finset.univ : Finset (ι × Bool)).card * ∑ l, 2 * (sq (c l) * ((Fintype.card (p N) : ℝ)⁻¹ * sq (sector (fun l => T l ⊗ₖ unit (U N) l) (k + 2) l * (B⁻¹ ⊗ₖ 1))) +
    sq (c' l) * ((Fintype.card (p N) : ℝ)⁻¹ * sq (sector (fun l => T l ⊗ₖ unit (U N) l) (k + 1) l * (B⁻¹ ⊗ₖ 1)))) := ⟨_, rfl⟩
  have hbT : ∀ k, Tendsto (b k) atTop (𝓝 ((Finset.univ : Finset (ι × Bool)).card * ∑ l, 2 * (sq (c l) * s (k + 2) l + sq (c' l) * s (k + 1) l))) := fun k => by
    rw [hb]
    exact (tendsto_finsetSum _ fun l _ => (((hsT (k + 2) l).const_mul _).add ((hsT (k + 1) l).const_mul _)).const_mul 2).const_mul _
  have hG : Tendsto (fun k => (Finset.univ : Finset (ι × Bool)).card * ∑ l, 2 * (sq (c l) * g (k + 2) + sq (c' l) * g (k + 1))) atTop (𝓝 0) := by
    have h1 := (tendsto_finsetSum Finset.univ fun l _ => (((hg0.comp (tendsto_add_atTop_nat 2)).const_mul (sq (c l))).add ((hg0.comp (tendsto_add_atTop_nat 1)).const_mul (sq (c' l)))).const_mul 2).const_mul
      ((Finset.univ : Finset (ι × Bool)).card : ℝ)
    simpa using h1
  have hs2 : Summable fun w => sq (along T w) := summable_sum fun x _ => summable_sum fun y _ => hq x y
  have hM0 : 0 ≤ (∑' w, sq (along T w)) * sq B⁻¹ := mul_nonneg (tsum_nonneg fun _ => sq_nonneg' _) (sq_nonneg' _)
  refine ⟨(∑' w, sq (along T w)) * sq B⁻¹ + 1, by linarith, fun ε hε => ?_⟩
  obtain ⟨k, hk⟩ := (hG.eventually (gt_mem_nhds hε)).exists
  have h1 : (Finset.univ : Finset (ι × Bool)).card * ∑ l, 2 * (sq (c l) * s (k + 2) l + sq (c' l) * s (k + 1) l) < ε := by
    refine lt_of_le_of_lt (mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun l _ => mul_le_mul_of_nonneg_left ?_ two_pos.le) (Nat.cast_nonneg _)) hk
    exact add_le_add (mul_le_mul_of_nonneg_left (hs _ _) (sq_nonneg' _)) (mul_le_mul_of_nonneg_left (hs _ _) (sq_nonneg' _))
  refine ⟨fun N => (∑ j ∈ Finset.range (k + 2), sphere (fun l => T l ⊗ₖ unit (U N) l) j) * (B⁻¹ ⊗ₖ 1), ?_, hZ k⟩
  -- the mean square of the truncated sum
  have h2 : ∃ F : Finset (List (ι × Bool)), ∀ N, (∑ j ∈ Finset.range (k + 2), sphere (fun l => T l ⊗ₖ unit (U N) l) j) * (B⁻¹ ⊗ₖ 1) = ∑ w ∈ F, (along T w * B⁻¹) ⊗ₖ (w.map (unit (U N))).prod := by
    classical
    refine ⟨(Finset.range (k + 2)).biUnion (words (ι × Bool)), fun N => ?_⟩
    rw [Finset.sum_biUnion fun a _ b _ hab => Finset.disjoint_left.2 fun w hw hw' => hab ((length_words hw).symm.trans (length_words hw')), Finset.sum_mul]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [sphere, Finset.sum_mul]
    refine Finset.sum_congr rfl fun w _ => ?_
    rw [along_kronecker, ← mul_kronecker_mul, Matrix.mul_one]
  obtain ⟨F, hF⟩ := h2
  have h3 := tendsto_squares hU ht F (fun w => along T w * B⁻¹) fun w hw => by simp [along, hw]
  have h4 : ∑ w ∈ F, sq (along T w * B⁻¹) < (∑' w, sq (along T w)) * sq B⁻¹ + 1 := by
    have h5 : ∑ w ∈ F, sq (along T w * B⁻¹) ≤ (∑ w ∈ F, sq (along T w)) * sq B⁻¹ := by rw [Finset.sum_mul]; exact Finset.sum_le_sum fun w _ => sq_mul_le _ _
    have h6 := mul_le_mul_of_nonneg_right (hs2.sum_le_tsum F fun _ _ => sq_nonneg' _) (sq_nonneg' B⁻¹)
    linarith
  filter_upwards [h3.eventually (gt_mem_nhds h4), (hbT k).eventually (gt_mem_nhds h1)] with N hN hN'
  refine ⟨by rw [hF]; exact hN.le, le_trans ?_ hN'.le⟩
  rw [hc (hU N) k, add_sub_cancel_left, hb]
  refine (mul_le_mul_of_nonneg_left (sq_sum_le _ _) (inv_nonneg.2 (hp N).le)).trans ?_
  rw [mul_left_comm, Finset.mul_sum]
  refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun l _ => ?_) (Nat.cast_nonneg _)
  refine (mul_le_mul_of_nonneg_left ((sq_add_le _ _).trans (mul_le_mul_of_nonneg_left (add_le_add (sq_kron_mul_le _ _) (sq_kron_mul_le _ _)) two_pos.le)) (inv_nonneg.2 (hp N).le)).trans (le_of_eq ?_)
  ring

/-- **The limit of the covers.** Let the squares of the words be summable. If the normalised traces of the nonempty reduced words vanish, and the exact covariances exist and have bounded mean squares, then their averages over
the copies tend to the covariance of belief propagation. -/
theorem cover_limit (h : Bouquet S R V V' B) (hq : Squares (turn R V V')) (hU : ∀ N i, U N i ∈ unitaryGroup (p N) ℂ) (ht : Vanishing U) {C : ℝ}
    (hC : ∀ᶠ N in atTop, IsUnit (twisted S R (U N)).det ∧ ∑ x, ∑ y, ‖(twisted S R (U N))⁻¹ x y‖ ^ 2 ≤ C * Fintype.card (p N)) (i j : n) :
    Tendsto (fun N => average (twisted S R (U N))⁻¹ i j) atTop (𝓝 (B⁻¹ i j)) := by
  have hp : ∀ N, (0 : ℝ) < Fintype.card (p N) := fun N => by exact_mod_cast Fintype.card_pos
  obtain ⟨M, -, hX⟩ := exists_approx h hq hU ht
  rw [Metric.tendsto_atTop]
  intro ε hε
  have hδ : 0 < (ε / 2) ^ 2 / (|C| + 1) := by positivity
  obtain ⟨X, hX1, hX2⟩ := hX _ hδ
  obtain ⟨N₀, hN⟩ := eventually_atTop.1 (hC.and (hX1.and ((hX2 i j).eventually (Metric.ball_mem_nhds _ (half_pos hε)))))
  refine ⟨N₀, fun N hN' => ?_⟩
  obtain ⟨h1, ⟨-, h3⟩, h4⟩ := hN N hN'
  have h2 : average (twisted S R (U N))⁻¹ i j - average (X N) i j = -average ((twisted S R (U N))⁻¹ * (twisted S R (U N) * X N - 1)) i j := by
    rw [Matrix.mul_sub, ← Matrix.mul_assoc, nonsing_inv_mul _ h1.1, Matrix.one_mul, Matrix.mul_one]
    simp only [average, Matrix.sub_apply, Finset.sum_sub_distrib]; ring
  have h5 : ‖average (twisted S R (U N))⁻¹ i j - average (X N) i j‖ < ε / 2 := by
    refine lt_of_pow_lt_pow_left₀ 2 (by positivity) ?_
    rw [h2, norm_neg]
    calc _ ≤ |C| * ((ε / 2) ^ 2 / (|C| + 1)) := by
          refine (average_mul_le _ _ i j).trans (mul_le_mul ?_ h3 (mul_nonneg (by positivity) (sq_nonneg' _)) (abs_nonneg _))
          rw [inv_mul_le_iff₀ (hp N), mul_comm]
          exact h1.2.trans (mul_le_mul_of_nonneg_right (le_abs_self C) (hp N).le)
      _ < (|C| + 1) * ((ε / 2) ^ 2 / (|C| + 1)) := mul_lt_mul_of_pos_right (lt_add_one _) hδ
      _ = (ε / 2) ^ 2 := by have : |C| + 1 ≠ 0 := by positivity
                            field_simp
  rw [dist_eq_norm]
  change dist _ _ < _ at h4
  rw [dist_eq_norm] at h4
  calc _ ≤ _ := norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ < ε / 2 + ε / 2 := add_lt_add h5 h4
    _ = ε := add_halves ε

end Limit

/-- With a lower bound for the joint precision, the covariances have bounded mean squares. -/
theorem bounded_of_le {k : Type*} [Fintype k] [DecidableEq k] {X : Matrix k k ℂ} {δ : ℝ} (hδ : 0 < δ) (h : (X - (δ : ℂ) • 1).PosSemidef) : IsUnit X.det ∧ ∑ x, ∑ y, ‖X⁻¹ x y‖ ^ 2 ≤ Fintype.card k / δ ^ 2 := by
  have hX : X.PosDef := by have := (VectorLoop.posDef_smul_one (n := k) hδ).add_posSemidef h; rwa [add_sub_cancel] at this
  refine ⟨VectorLoop.det_unit hX, ?_⟩
  have h1 : ∀ y, ∑ x, ‖X⁻¹ x y‖ ^ 2 ≤ 1 / δ ^ 2 := fun y => by
    have h2 := pow_le_pow_left₀ (norm_nonneg _) (SmallCouplings.inv_mulVec_le hX hδ h (Pi.single y 1)) 2
    rw [EuclideanSpace.norm_sq_eq, div_pow, EuclideanSpace.norm_sq_eq] at h2
    have h3 : ∑ x, ‖(Pi.single y 1 : k → ℂ) x‖ ^ 2 = 1 := by
      rw [Finset.sum_eq_single y (fun x _ hx => by simp [hx]) (by simp)]; simp
    simpa [h3] using h2
  rw [Finset.sum_comm]
  refine (Finset.sum_le_sum fun y _ => h1 y).trans (le_of_eq ?_)
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one_div]

/-! ### Graphs -/

section Graph

open GraphExistence SmallCouplings SmallBounds RegularGraphs
open scoped MatrixOrder Matrix.Norms.L2Operator

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {s t : ι → I} {S : ∀ v, Matrix (m v) (m v) ℂ} {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ}
  {V : ∀ i, Matrix (m (t i)) (m (t i)) ℂ} {V' : ∀ i, Matrix (m (s i)) (m (s i)) ℂ} {B : ∀ v, Matrix (m v) (m v) ℂ} {r : ι → ℝ} {w : ι × Bool → ℝ}
  {p : ℕ → Type*} [∀ N, Fintype (p N)] [∀ N, DecidableEq (p N)] [∀ N, Nonempty (p N)] {U : ∀ N, ι → Matrix (p N) (p N) ℂ}

/-- **The limit on a graph, without absolute convergence**: with summable squares of the words, vanishing traces and bounded mean squares of the exact covariances, their averages over the copies tend to the covariance of
propagation at each variable. -/
theorem graph_limit (h : GraphFixed S s t R V V' B) (hq : Squares (steps s t R V V' B)) (hU : ∀ N i, U N i ∈ unitaryGroup (p N) ℂ) (ht : Vanishing U) {C : ℝ}
    (hC : ∀ᶠ N in atTop, IsUnit (joint S s t R (U N)).det ∧ ∑ x, ∑ y, ‖(joint S s t R (U N))⁻¹ x y‖ ^ 2 ≤ C * Fintype.card (p N)) (v : I) (i j : m v) :
    Tendsto (fun N => average (joint S s t R (U N))⁻¹ ⟨v, i⟩ ⟨v, j⟩) atTop (𝓝 ((B v)⁻¹ i j)) := by
  have h1 := cover_limit h.bouquet hq hU ht hC ⟨v, i⟩ ⟨v, j⟩
  rw [block_inv h.pos, blockDiagonal'_apply_eq] at h1
  exact h1

/-- The same if the joint precisions of the covers have a common lower bound. -/
theorem graph_limit_of_le (h : GraphFixed S s t R V V' B) (hq : Squares (steps s t R V V' B)) (hU : ∀ N i, U N i ∈ unitaryGroup (p N) ℂ) (ht : Vanishing U) {δ : ℝ} (hδ : 0 < δ)
    (hC : ∀ᶠ N in atTop, (joint S s t R (U N) - (δ : ℂ) • 1).PosSemidef) (v : I) (i j : m v) :
    Tendsto (fun N => average (joint S s t R (U N))⁻¹ ⟨v, i⟩ ⟨v, j⟩) atTop (𝓝 ((B v)⁻¹ i j)) := by
  refine graph_limit h hq hU ht (C := Fintype.card (Σ v, m v) / δ ^ 2) (hC.mono fun N hN => ?_) v i j
  obtain ⟨h1, h2⟩ := bounded_of_le hδ hN
  refine ⟨h1, h2.trans (le_of_eq ?_)⟩
  rw [Fintype.card_prod]; push_cast; ring

/-- An entry is at most the operator norm. -/
theorem norm_entry_le {n k : Type*} [Fintype n] [Fintype k] [DecidableEq k] (A : Matrix n k ℂ) (i : n) (j : k) : ‖A i j‖ ≤ ‖A‖ := by
  have h1 := l2_opNorm_mulVec A (EuclideanSpace.single j 1)
  have h2 : ‖(EuclideanSpace.single j 1 : EuclideanSpace ℂ k)‖ = 1 := by simp
  change _ ≤ ‖A‖ * ‖(EuclideanSpace.single j 1 : EuclideanSpace ℂ k)‖ at h1
  rw [h2, mul_one] at h1
  refine le_trans (le_of_eq ?_) ((PiLp.norm_apply_le _ i).trans h1)
  simp

omit [Fintype ι] [DecidableEq ι] in
/-- The squares of the entries of a word of the scalar model are the entries of the same word with the squares. -/
theorem scalar_word_sq (hr : ∀ i, 0 ≤ r i) (hw : ∀ l, 0 < w l) : ∀ (W : List (ι × Bool)) (a u : I),
    ‖(W.map (scalarStep s t r w)).prod a u‖ ^ 2 = ‖(W.map (scalarStep s t (fun i => r i ^ 2) fun l => w l ^ 2)).prod a u‖
  | [], a, u => by simp only [List.map_nil, List.prod_nil, Matrix.one_apply]; split_ifs <;> simp
  | l :: W, a, u => by
    rw [List.map_cons, List.prod_cons, List.map_cons, List.prod_cons, step_entry (fun l => div_nonneg (hr _) (hw l).le), step_entry (fun l => div_nonneg (sq_nonneg _) (sq_nonneg _))]
    split_ifs
    · rw [mul_pow, scalar_word_sq hr hw W, div_pow]
    · simp

/-- **When the squares can be summed.** Let `r` bound the couplings and `w` the cavity precisions from below. It is enough that the steps of the scalar model with the squares `r ^ 2` and `w ^ 2` contract. -/
theorem squares_of_weights (h : GraphFixed S s t R V V' B) (hR : ∀ i, ‖R i‖ ≤ r i) (hw : ∀ l, 0 < w l) (hV : ∀ i, (w (i, false) : ℂ) • 1 ≤ V i) (hV' : ∀ i, (w (i, true) : ℂ) • 1 ≤ V' i)
    (hc : Contracting (scalarStep s t (fun i => r i ^ 2) fun l => w l ^ 2)) : Squares (steps s t R V V' B) := fun x y => by
  have hr : ∀ i, 0 ≤ r i := fun i => (norm_nonneg _).trans (hR i)
  refine Summable.of_nonneg_of_le (fun _ => by positivity) (fun W => ?_) (hc.summing x.1 y.1)
  by_cases hW : FreeGroup.IsReduced W
  · rw [along, along, ite_eq_left hW, ite_eq_left hW, ← scalar_word_sq hr hw]
    refine pow_le_pow_left₀ (norm_nonneg _) (le_trans ?_ (word_norm (steps s t R V V' B) (fun l => div_nonneg (hr _) (hw l).le) (step_block h hR hw hV hV') W x.1 y.1)) 2
    exact norm_entry_le (block (W.map (steps s t R V V' B)).prod x.1 y.1) x.2 y.2
  · rw [along, along, ite_eq_right hW, ite_eq_right hW]; simp

/-- **Covers of regular graphs.** Scalar variables with `q + 1 ≥ 3` ends of edges each (an edge from a variable to itself counts twice), the diagonal `σ` and couplings of absolute value `r`. Strictly above the threshold for a fixed point, `4 q r ^ 2 < σ ^ 2`, the exact variances of
covers with vanishing traces and bounded mean squares tend to the variance of propagation at the fixed point with the largest precisions, that of the cavity precision `w`. The joint precisions need not be positive definite. -/
theorem regular_limit {s t : ι → I} {q : ℕ} {σ r : ℝ} {c : ι → ℂ} (hq : 2 ≤ q) (hσ : 0 < σ) (hr : 0 < r) (hd : ∀ v, (Finset.univ.filter fun l : ι × Bool => start s t l = v).card = q + 1)
    (hc : ∀ i, ‖c i‖ = r) (h : 4 * q * r ^ 2 < σ ^ 2) (hU : ∀ N i, U N i ∈ unitaryGroup (p N) ℂ) (ht : Vanishing U) {C : ℝ}
    (hC : ∀ᶠ N in atTop, IsUnit (joint (m := fun _ : I => Fin 1) (fun _ => num σ) s t (fun i => num (c i)) (U N)).det ∧
      ∑ x, ∑ y, ‖(joint (m := fun _ : I => Fin 1) (fun _ => num σ) s t (fun i => num (c i)) (U N))⁻¹ x y‖ ^ 2 ≤ C * Fintype.card (p N)) (v : I) :
    ∃ w : ℝ, w = (σ + √(σ ^ 2 - 4 * q * r ^ 2)) / 2 ∧ r < w ∧
      Tendsto (fun N => average (joint (m := fun _ : I => Fin 1) (fun _ => num σ) s t (fun i => num (c i)) (U N))⁻¹ ⟨v, 0⟩ ⟨v, 0⟩) atTop (𝓝 ((w - r ^ 2 / w : ℝ) : ℂ)⁻¹) := by
  have hq' : (2 : ℝ) ≤ q := by exact_mod_cast hq
  obtain ⟨w, hw⟩ : ∃ w : ℝ, w = (σ + √(σ ^ 2 - 4 * q * r ^ 2)) / 2 := ⟨_, rfl⟩
  have h1 := Real.sq_sqrt (sub_nonneg.2 h.le)
  have h2 := Real.sqrt_pos.2 (sub_pos.2 h)
  have h3 : w ^ 2 + q * r ^ 2 = σ * w := by rw [hw]; nlinarith
  have h4 : σ / 2 < w := by rw [hw]; linarith
  have hw0 : 0 < w := by linarith
  have h5 : r < w := by
    have : r < σ / 2 := by
      refine lt_of_pow_lt_pow_left₀ 2 (by linarith) ?_
      nlinarith [mul_pos hr hr]
    linarith
  have h6 : q * (r ^ 2 / w ^ 2) < 1 := by
    rw [← mul_div_assoc, div_lt_one (by positivity)]
    nlinarith
  have hf := regular_fixed hd hc hr hw0 h5 h3
  refine ⟨w, hw, h5, ?_⟩
  have hB : (w - r ^ 2 / w : ℝ) ≠ 0 := (sub_pos.2 (by rw [div_lt_iff₀ hw0]; nlinarith)).ne'
  have hS : Squares (steps (m := fun _ : I => Fin 1) s t (fun i => num (c i)) (fun _ => num (w : ℂ)) (fun _ => num (w : ℂ)) fun _ => num ((w - r ^ 2 / w : ℝ) : ℂ)) := by
    refine squares_of_weights (r := fun _ => r) (w := fun _ => w) hf (fun i => ?_) (fun _ => hw0) (fun _ => le_rfl) (fun _ => le_rfl) ?_
    · rw [num, norm_smul, hc]; exact mul_le_of_le_one_right hr.le one_norm_le
    · refine ⟨fun _ _ => 1, q * (r ^ 2 / w ^ 2), fun _ _ => one_pos, by positivity, h6, fun l u hu => ?_⟩
      have hu1 : start s t (bar l) = u := by
        obtain ⟨k, hk⟩ := hu
        by_contra h7
        exact hk (ite_eq_right fun h8 => h7 h8.2.symm)
      have e1 : ∀ l', (if l' = bar l then 0 else ∑ j, ‖scalarStep s t (fun _ => r ^ 2) (fun _ => w ^ 2) l' u j‖ * 1) = if l' ≠ bar l ∧ start s t l' = u then r ^ 2 / w ^ 2 else 0 := fun l' => by
        by_cases h7 : l' = bar l
        · simp [h7]
        rw [ite_eq_right h7, Finset.sum_eq_single (start s t (bar l')) (fun j _ hj => by simp [scalarStep, hj]) (by simp), mul_one]
        by_cases h8 : start s t l' = u
        · have e : scalarStep s t (fun _ => r ^ 2) (fun _ => w ^ 2) l' u (start s t (bar l')) = ((r ^ 2 / w ^ 2 : ℝ) : ℂ) := ite_eq_left ⟨h8.symm, rfl⟩
          rw [ite_eq_left ⟨h7, h8⟩, e, Complex.norm_real, Real.norm_of_nonneg (by positivity)]
        · have e : scalarStep s t (fun _ => r ^ 2) (fun _ => w ^ 2) l' u (start s t (bar l')) = 0 := ite_eq_right fun h9 => h8 h9.1.symm
          rw [ite_eq_right fun h9 => h8 h9.2, e, norm_zero]
      rw [Finset.sum_congr rfl fun l' _ => e1 l', ← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, mul_one]
      have e2 : (Finset.univ.filter fun l' : ι × Bool => l' ≠ bar l ∧ start s t l' = u) = (Finset.univ.filter fun l' : ι × Bool => start s t l' = u).erase (bar l) := by ext l'; simp
      rw [e2, Finset.card_erase_of_mem (by simp [hu1]), hd, Nat.add_sub_cancel]
  have h7 := graph_limit hf hS hU ht hC v 0 0
  rwa [num_inv (by exact_mod_cast hB), num_apply] at h7

end Graph

end Lenticulum.CoverLimit
