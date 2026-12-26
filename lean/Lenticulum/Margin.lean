import Lenticulum.CoverLimit

/-!
# A margin is the same as summable squares

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `CoverLimit.lean`. A model has a *margin* if its diagonal can be made smaller by some `δ > 0` and Gaussian belief propagation still has a fixed
point with positive precisions.

* `squares_of_lower`: with a fixed point of a smaller diagonal, the squares of the words can be summed.
* `largest_of_squares`: if the squares can be summed at a fixed point, its precisions are the largest of all fixed points. So there is at most one such fixed point (`squares_unique`).
* `squares_iff_margin`: a model has a fixed point whose squares can be summed if and only if it has a margin.
* `margin_limit`: with a margin, the exact covariances of covers tend to those of propagation, if they are bounded in the mean over the copies.
-/

open Matrix Filter Topology
open scoped ComplexOrder MatrixOrder

namespace Lenticulum.Margin

open SeveralLoops LoopWords GraphWords GraphExistence CoverLimit

/-! ### Differences of inverses -/

section Inverse

variable {n k : Type*} [Fintype n] [DecidableEq n]

omit [DecidableEq n] in
theorem conj_mono [Fintype k] {X Y : Matrix n n ℂ} (h : X ≤ Y) (A : Matrix n k ℂ) : Aᴴ * X * A ≤ Aᴴ * Y * A := by
  have h1 := (le_iff.1 h).conjTranspose_mul_mul_same A
  rwa [Matrix.mul_sub, Matrix.sub_mul, ← le_iff] at h1

theorem tangent_eq {X Y : Matrix n n ℂ} (hX : X.PosDef) (hY : Y.PosDef) : Y⁻¹ - X⁻¹ = X⁻¹ * (X - Y) * X⁻¹ + X⁻¹ * ((X - Y) * Y⁻¹ * (X - Y)) * X⁻¹ := by
  have h1 : X⁻¹ * (X - Y) * Y⁻¹ = Y⁻¹ - X⁻¹ := by
    rw [Matrix.mul_sub, Matrix.sub_mul, nonsing_inv_mul _ (VectorLoop.det_unit hX), Matrix.one_mul, Matrix.mul_assoc, mul_nonsing_inv _ (VectorLoop.det_unit hY), Matrix.mul_one]
  have h2 : Y⁻¹ * (X - Y) * X⁻¹ = Y⁻¹ - X⁻¹ := by
    rw [Matrix.mul_sub, Matrix.sub_mul, nonsing_inv_mul _ (VectorLoop.det_unit hY), Matrix.one_mul, Matrix.mul_assoc, mul_nonsing_inv _ (VectorLoop.det_unit hX), Matrix.mul_one]
  rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, h1, Matrix.sub_mul (Y⁻¹) (X⁻¹) (X - Y), Matrix.sub_mul, h2]; abel

/-- The inverse lies above its tangent. -/
theorem tangent_le {X Y : Matrix n n ℂ} (hX : X.PosDef) (hY : Y.PosDef) : X⁻¹ * (X - Y) * X⁻¹ ≤ Y⁻¹ - X⁻¹ := by
  rw [tangent_eq hX hY]
  have h1 := (hY.inv.posSemidef.mul_mul_conjTranspose_same (X - Y)).mul_mul_conjTranspose_same X⁻¹
  rw [(hX.1.sub hY.1).eq, hX.inv.1.eq] at h1
  exact le_add_of_nonneg_right (nonneg_iff_posSemidef.2 h1)

/-- For small changes the inverse lies only a little above its tangent. -/
theorem tangent_ge {X w : Matrix n n ℂ} (hX : X.PosDef) (hw : w.PosDef) {ε η : ℝ} (hε : 0 < ε) (hη : 0 < η) (h : ((ε / η : ℝ) : ℂ) • w ≤ X - (ε : ℂ) • w) :
    (X - (ε : ℂ) • w)⁻¹ - X⁻¹ ≤ ((ε * (1 + η) : ℝ) : ℂ) • (X⁻¹ * w * X⁻¹) := by
  have hs : (((ε / η : ℝ) : ℂ) • w).PosDef := hw.smul (by exact_mod_cast div_pos hε hη)
  have hZ := posDef_of_le hs h
  have h1 : ((ε : ℂ) • w) * (X - (ε : ℂ) • w)⁻¹ * ((ε : ℂ) • w) ≤ ((ε * η : ℝ) : ℂ) • w := by
    have h2 := conj_inv_le hs h ((ε : ℂ) • w)
    have hc : ((ε / η : ℝ) : ℂ) ≠ 0 := by exact_mod_cast (div_pos hε hη).ne'
    have h3 : (((ε / η : ℝ) : ℂ) • w)⁻¹ = (((ε / η : ℝ) : ℂ))⁻¹ • w⁻¹ := by
      refine inv_eq_right_inv ?_
      rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, mul_inv_cancel₀ hc, one_smul, mul_nonsing_inv _ (VectorLoop.det_unit hw)]
    have h4 : ((ε : ℂ) • w)ᴴ = (ε : ℂ) • w := by rw [conjTranspose_smul, hw.1.eq, Complex.star_def, Complex.conj_ofReal]
    rw [h4, h3] at h2
    refine h2.trans (le_of_eq ?_)
    simp only [Matrix.smul_mul, Matrix.mul_smul, mul_nonsing_inv _ (VectorLoop.det_unit hw), Matrix.one_mul, smul_smul]
    congr 1
    have h5 : (ε : ℂ) ≠ 0 := by exact_mod_cast hε.ne'
    have h6 : (η : ℂ) ≠ 0 := by exact_mod_cast hη.ne'
    push_cast; field_simp
  rw [tangent_eq hX hZ, sub_sub_cancel]
  have h2 := conj_mono h1 X⁻¹
  rw [hX.inv.1.eq] at h2
  refine (add_le_add_right h2 _).trans (le_of_eq ?_)
  rw [Matrix.mul_smul, Matrix.mul_smul, Matrix.smul_mul, Matrix.smul_mul, ← add_smul]
  congr 1; push_cast; ring

/-- A square is at most the sum of the squares of its entries. -/
theorem gram_le_sq [Fintype k] (A : Matrix k n ℂ) : Aᴴ * A ≤ ((CoverLimit.sq A : ℝ) : ℂ) • 1 := by
  refine le_iff.2 (VectorLoop.psd_of_re ?_ fun x => ?_)
  · refine IsHermitian.sub ?_ (isHermitian_conjTranspose_mul_self A)
    rw [IsHermitian, conjTranspose_smul, conjTranspose_one, Complex.star_def, Complex.conj_ofReal]
  · have h1 : (VectorLoop.form (Aᴴ * A) x x).re = ∑ i, ‖(A *ᵥ x) i‖ ^ 2 := by
      rw [← EuclideanSpace.norm_sq_eq (WithLp.toLp 2 (A *ᵥ x)), ← SmallCouplings.norm_sq_form, VectorLoop.form, ← mulVec_mulVec, dotProduct_mulVec, star_mulVec]
    have h2 : (VectorLoop.form (((CoverLimit.sq A : ℝ) : ℂ) • (1 : Matrix n n ℂ)) x x).re = CoverLimit.sq A * ∑ i, ‖x i‖ ^ 2 := by
      rw [← EuclideanSpace.norm_sq_eq (WithLp.toLp 2 x), ← SmallCouplings.norm_sq_form, VectorLoop.form, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul, Complex.re_ofReal_mul]
    rw [VectorLoop.form_sub, Complex.sub_re, h1, h2, sub_nonneg, CoverLimit.sq, Finset.sum_mul]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [mulVec, dotProduct]
    refine (pow_le_pow_left₀ (norm_nonneg _) ((norm_sum_le _ _).trans (Finset.sum_le_sum fun z _ => norm_mul_le _ _)) 2).trans ?_
    exact Finset.sum_mul_sq_le_sq_mul_sq _ _ _

end Inverse

/-! ### The steps on squares -/

section Loops

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {n : Type*} [Fintype n] [DecidableEq n]

/-- One step for matrices at the steps: the matrices of all steps `a` that can come before `l` in a word, seen through these steps. -/
def shrink (T : ι × Bool → Matrix n n ℂ) (W : ι × Bool → Matrix n n ℂ) (l : ι × Bool) : Matrix n n ℂ := ∑ a, if a = bar l then 0 else (T a)ᴴ * W a * T a

omit [DecidableEq n] in
theorem shrink_mono [DecidableEq n] (T : ι × Bool → Matrix n n ℂ) {W W' : ι × Bool → Matrix n n ℂ} (h : ∀ l, W l ≤ W' l) (l : ι × Bool) : shrink T W l ≤ shrink T W' l :=
  Finset.sum_le_sum fun a _ => by
    split_ifs
    · exact le_rfl
    · exact conj_mono (h a) (T a)

omit [DecidableEq n] in
theorem shrink_add (T W W' : ι × Bool → Matrix n n ℂ) : shrink T (W + W') = shrink T W + shrink T W' := by
  funext l
  rw [Pi.add_apply, shrink, shrink, shrink, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun a _ => ?_
  split_ifs
  · rw [add_zero]
  · rw [Pi.add_apply, Matrix.mul_add, Matrix.add_mul]

omit [DecidableEq n] in
theorem shrink_smul (T W : ι × Bool → Matrix n n ℂ) (c : ℂ) : shrink T (c • W) = c • shrink T W := by
  funext l
  rw [Pi.smul_apply, shrink, shrink, Finset.smul_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  split_ifs
  · rw [smul_zero]
  · rw [Pi.smul_apply, Matrix.mul_smul, Matrix.smul_mul]

/-- What `k` steps make of the identity. -/
noncomputable def powers (T : ι × Bool → Matrix n n ℂ) (k : ℕ) : ι × Bool → Matrix n n ℂ := (shrink T)^[k] fun _ => 1

theorem powers_succ (T : ι × Bool → Matrix n n ℂ) (k : ℕ) : powers T (k + 1) = shrink T (powers T k) := Function.iterate_succ_apply' _ _ _

omit [Fintype ι] [DecidableEq ι] in
theorem mem_words [Fintype ι] {k : ℕ} {w : List (ι × Bool)} : w ∈ words (ι × Bool) k ↔ w.length = k := by
  refine ⟨length_words, ?_⟩
  induction k generalizing w with
  | zero => intro h; rw [List.length_eq_zero_iff.1 h]; simp [words]
  | succ k ih =>
    intro h
    obtain ⟨a, w', rfl⟩ := List.exists_cons_of_length_eq_add_one h
    rw [words, Finset.mem_map]
    exact ⟨(a, w'), Finset.mem_product.2 ⟨Finset.mem_univ _, ih (by simpa using h)⟩, rfl⟩

omit [Fintype ι] [DecidableEq ι] in
theorem reduced_reverse {w : List (ι × Bool)} (h : FreeGroup.IsReduced w) : FreeGroup.IsReduced w.reverse := by
  rw [FreeGroup.IsReduced, List.isChain_reverse]
  exact h.imp fun a b hab => fun h1 => (hab h1.symm).symm

open Classical in
/-- The words behind the steps on squares. They are read backwards, since the last step of a word acts first. -/
theorem powers_eq (T : ι × Bool → Matrix n n ℂ) : ∀ (k : ℕ) (l : ι × Bool),
    powers T k l = ∑ u ∈ words (ι × Bool) k, if FreeGroup.IsReduced (l :: u) then ((u.reverse.map T).prod)ᴴ * (u.reverse.map T).prod else 0
  | 0, l => by simp [powers, words]
  | k + 1, l => by
    rw [powers_succ, shrink, sum_words]
    refine Finset.sum_congr rfl fun a _ => ?_
    have h1 : ∀ u, FreeGroup.IsReduced (l :: a :: u) ↔ FreeGroup.IsReduced (a :: u) ∧ a ≠ bar l := fun u => by rw [reduced_cons]; simp
    split_ifs with ha
    · exact (Finset.sum_eq_zero fun u _ => ite_eq_right fun h => ((h1 u).1 h).2 ha).symm
    · rw [powers_eq T k a, Finset.mul_sum, Finset.sum_mul]
      refine Finset.sum_congr rfl fun u _ => ?_
      by_cases h2 : FreeGroup.IsReduced (a :: u)
      · rw [ite_eq_left h2, ite_eq_left ((h1 u).2 ⟨h2, ha⟩), List.reverse_cons, List.map_append, List.prod_append, List.map_singleton, List.prod_singleton, conjTranspose_mul]
        simp only [Matrix.mul_assoc]
      · rw [ite_eq_right h2, ite_eq_right fun h => h2 ((h1 u).1 h).1, Matrix.mul_zero, Matrix.zero_mul]

omit [DecidableEq ι] in
theorem sum_reverse (k : ℕ) (g : List (ι × Bool) → ℝ) : ∑ w ∈ words (ι × Bool) k, g w.reverse = ∑ w ∈ words (ι × Bool) k, g w :=
  Finset.sum_nbij' List.reverse List.reverse (fun w hw => mem_words.2 (by rw [List.length_reverse]; exact mem_words.1 hw)) (fun w hw => mem_words.2 (by rw [List.length_reverse]; exact mem_words.1 hw))
    (fun w _ => List.reverse_reverse w) (fun w _ => List.reverse_reverse w) fun _ _ => rfl

theorem powers_nonneg (T : ι × Bool → Matrix n n ℂ) (k : ℕ) (l : ι × Bool) : 0 ≤ powers T k l := by
  classical
  rw [powers_eq]
  refine Finset.sum_nonneg fun u _ => ?_
  split_ifs
  · exact nonneg_iff_posSemidef.2 (posSemidef_conjTranspose_mul_self _)
  · exact le_rfl

/-- The squares of the words with `k` letters bound the steps. -/
theorem powers_le (T : ι × Bool → Matrix n n ℂ) (k : ℕ) (l : ι × Bool) : powers T k l ≤ ((∑ w ∈ words (ι × Bool) k, CoverLimit.sq (along T w) : ℝ) : ℂ) • 1 := by
  classical
  rw [powers_eq, ← sum_reverse, Complex.ofReal_sum, Finset.sum_smul]
  refine Finset.sum_le_sum fun u _ => ?_
  split_ifs with h
  · rw [along, ite_eq_left (reduced_reverse ((reduced_cons l u).1 h).1)]
    exact gram_le_sq _
  · have := SmallCouplings.smul_mono (n := n) (sq_nonneg' (along T u.reverse))
    rwa [Complex.ofReal_zero, zero_smul] at this

/-- The steps bound the squares of the words with `k` letters. -/
theorem squares_le [Nonempty ι] (T : ι × Bool → Matrix n n ℂ) (k : ℕ) : ∑ w ∈ words (ι × Bool) k, CoverLimit.sq (along T w) ≤ ∑ l, (powers T k l).trace.re := by
  classical
  have h1 : ∀ l, (powers T k l).trace.re = ∑ u ∈ words (ι × Bool) k, if FreeGroup.IsReduced (l :: u) then CoverLimit.sq (u.reverse.map T).prod else 0 := fun l => by
    rw [powers_eq, trace_sum, Complex.re_sum]
    refine Finset.sum_congr rfl fun u _ => ?_
    split_ifs
    · rw [← sq_eq_trace, Complex.ofReal_re]
    · simp
  simp only [h1]
  rw [Finset.sum_comm, ← sum_reverse]
  refine Finset.sum_le_sum fun u _ => ?_
  have h0 : ∀ l ∈ Finset.univ, 0 ≤ if FreeGroup.IsReduced (l :: u) then CoverLimit.sq (u.reverse.map T).prod else 0 := fun l _ => by split_ifs; exacts [sq_nonneg' _, le_rfl]
  by_cases h : FreeGroup.IsReduced u.reverse
  · have hu : FreeGroup.IsReduced u := by simpa using reduced_reverse h
    obtain ⟨l, hl⟩ : ∃ l, FreeGroup.IsReduced (l :: u) := by
      cases u with
      | nil => exact ⟨(Classical.arbitrary ι, true), by simp⟩
      | cons a u => exact ⟨a, (reduced_cons _ _).2 ⟨hu, by simp [bar, Prod.ext_iff]⟩⟩
    refine le_trans (le_of_eq ?_) (Finset.single_le_sum h0 (Finset.mem_univ l))
    rw [ite_eq_left hl, along, ite_eq_left h]
  · rw [along, ite_eq_right h, show CoverLimit.sq (0 : Matrix n n ℂ) = 0 by simp [CoverLimit.sq]]
    exact Finset.sum_nonneg h0

omit [DecidableEq ι] in
theorem tendsto_powers {T : ι × Bool → Matrix n n ℂ} (h : Squares T) : Tendsto (fun k => ∑ w ∈ words (ι × Bool) k, CoverLimit.sq (along T w)) atTop (𝓝 0) :=
  tendsto_words (summable_sum fun x _ => summable_sum fun y _ => h x y)

/-! ### Two fixed points -/

variable {S B S₂ B₂ : Matrix n n ℂ} {R V V' V₂ V₂' : ι → Matrix n n ℂ}

/-- The cavity precision where a step starts. -/
def cavs (V V' : ι → Matrix n n ℂ) (l : ι × Bool) : Matrix n n ℂ := bif l.2 then V' l.1 else V l.1

omit [Fintype ι] [DecidableEq ι] [Fintype n] [DecidableEq n] in
theorem cavs_pos (h : ∀ i, (V i).PosDef) (h' : ∀ i, (V' i).PosDef) (l : ι × Bool) : (cavs V V' l).PosDef := by obtain ⟨i, _ | _⟩ := l; exacts [h i, h' i]

/-- The cavity precision of a step from those of the steps that can come before it in a word. -/
theorem cavs_eq (h : Bouquet S R V V' B) (l : ι × Bool) : cavs V V' l = S - ∑ a, if a = bar l then 0 else (coupling R a)ᴴ * (cavs V V' a)⁻¹ * coupling R a := by
  have h1 : B = S - ∑ a, (coupling R a)ᴴ * (cavs V V' a)⁻¹ * coupling R a := by
    rw [Fintype.sum_prod_type]
    simp only [Fintype.sum_bool, coupling, cavs, Bool.cond_true, Bool.cond_false, conjTranspose_conjTranspose]
    rw [h.belief]; exact congrArg _ (Finset.sum_congr rfl fun i _ => add_comm _ _)
  have h2 : cavs V V' l = B + (coupling R (bar l))ᴴ * (cavs V V' (bar l))⁻¹ * coupling R (bar l) := by
    obtain ⟨i, _ | _⟩ := l
    · exact h.cavity i
    · have := h.cavity' i
      simpa only [coupling, cavs, bar, Bool.not_true, Bool.cond_true, Bool.cond_false, conjTranspose_conjTranspose] using this
  have h3 : ∑ a, (if a = bar l then 0 else (coupling R a)ᴴ * (cavs V V' a)⁻¹ * coupling R a) = ∑ a ∈ Finset.univ.erase (bar l), (coupling R a)ᴴ * (cavs V V' a)⁻¹ * coupling R a := by
    rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ (bar l)), ite_eq_left rfl, zero_add]
    exact Finset.sum_congr rfl fun a ha => ite_eq_right (Finset.ne_of_mem_erase ha)
  rw [h2, h1, h3, ← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ (bar l))]; abel

/-- **The difference of two fixed points** with the same couplings is at least the difference of the diagonals and what one step makes of it. The transports are those of the first one. -/
theorem difference_ge (h : Bouquet S R V V' B) (h₂ : Bouquet S₂ R V₂ V₂' B₂) (l : ι × Bool) :
    (S - S₂) + shrink (turn R V V') (fun a => cavs V V' a - cavs V₂ V₂' a) l ≤ cavs V V' l - cavs V₂ V₂' l := by
  have e : cavs V V' l - cavs V₂ V₂' l = (S - S₂) + ∑ a, if a = bar l then 0 else (coupling R a)ᴴ * ((cavs V₂ V₂' a)⁻¹ - (cavs V V' a)⁻¹) * coupling R a := by
    conv_lhs => rw [cavs_eq h l, cavs_eq h₂ l]
    have h1 : ∑ a, (if a = bar l then 0 else (coupling R a)ᴴ * ((cavs V₂ V₂' a)⁻¹ - (cavs V V' a)⁻¹) * coupling R a) =
        ∑ a, (if a = bar l then 0 else (coupling R a)ᴴ * (cavs V₂ V₂' a)⁻¹ * coupling R a) - ∑ a, (if a = bar l then 0 else (coupling R a)ᴴ * (cavs V V' a)⁻¹ * coupling R a) := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun a _ => ?_
      split_ifs
      · rw [sub_zero]
      · rw [Matrix.mul_sub, Matrix.sub_mul]
    rw [h1]; abel
  rw [e]
  refine add_le_add_right (Finset.sum_le_sum fun a _ => ?_) _
  split_ifs
  · exact le_rfl
  have hp := cavs_pos h.posV h.posV' a
  have h2 := conj_mono (tangent_le hp (cavs_pos h₂.posV h₂.posV' a)) (coupling R a)
  refine le_trans (le_of_eq ?_) h2
  change (-((cavs V V' a)⁻¹ * coupling R a))ᴴ * _ * -((cavs V V' a)⁻¹ * coupling R a) = _
  rw [conjTranspose_neg, conjTranspose_mul, hp.inv.1.eq, Matrix.neg_mul, Matrix.neg_mul, Matrix.mul_neg, neg_neg]
  simp only [Matrix.mul_assoc]

/-- **With a margin, the squares can be summed.** It is enough that a model with the diagonal `S₂ ≤ S - δ` has a fixed point with smaller precisions. -/
theorem squares_of_lower (h : Bouquet S R V V' B) (h₂ : Bouquet S₂ R V₂ V₂' B₂) {δ : ℝ} (hδ : 0 < δ) (hS : (δ : ℂ) • 1 ≤ S - S₂) (hV : ∀ l, cavs V₂ V₂' l ≤ cavs V V' l) : Squares (turn R V V') := by
  obtain ⟨W, hW⟩ : ∃ W : ι × Bool → Matrix n n ℂ, W = fun a => cavs V V' a - cavs V₂ V₂' a := ⟨_, rfl⟩
  obtain ⟨T, hT⟩ : ∃ T, T = turn R V V' := ⟨_, rfl⟩
  have h1 : ∀ l, (δ : ℂ) • 1 + shrink T W l ≤ W l := fun l => by rw [hW, hT]; exact (add_le_add_left hS _).trans (difference_ge h h₂ l)
  have h2 : ∀ K l, ((δ : ℂ) • ∑ k ∈ Finset.range K, powers T k) l ≤ W l := fun K => by
    induction K with
    | zero => intro l; rw [hW]; simpa using hV l
    | succ K ih =>
      intro l
      refine le_trans (le_of_eq ?_) ((add_le_add_right (shrink_mono T ih l) _).trans (h1 l))
      have h3 : shrink T (∑ k ∈ Finset.range K, powers T k) = ∑ k ∈ Finset.range K, powers T (k + 1) := by
        clear ih
        induction K with
        | zero => funext l; simp [shrink]
        | succ K ih' => rw [Finset.sum_range_succ, shrink_add, ih', Finset.sum_range_succ, powers_succ T K]
      rw [shrink_smul, h3, Finset.sum_range_succ', smul_add, Pi.add_apply, add_comm]; rfl
  rw [← hT]
  rcases isEmpty_or_nonempty ι with hι | hι
  · intro i j
    have : Finite (List (ι × Bool)) := inferInstance
    exact Summable.of_finite
  have h3 : ∀ K, ∑ k ∈ Finset.range K, ∑ w ∈ words (ι × Bool) k, CoverLimit.sq (along T w) ≤ ∑ l, (W l).trace.re / δ := fun K => by
    refine (Finset.sum_le_sum fun k _ => squares_le T k).trans ?_
    rw [Finset.sum_comm]
    refine Finset.sum_le_sum fun l _ => ?_
    rw [le_div_iff₀ hδ]
    have h4 := (Complex.le_def.1 (sub_nonneg.1 ((trace_sub (W l) _).symm ▸ (le_iff.1 (h2 K l)).trace_nonneg))).1
    refine le_trans (le_of_eq ?_) h4
    rw [Pi.smul_apply, Finset.sum_apply, trace_smul, trace_sum, smul_eq_mul, Complex.re_ofReal_mul, Complex.re_sum, mul_comm]
  have h4 : Summable fun w => CoverLimit.sq (along T w) := by
    refine summable_of_sum_le (c := ∑ l, (W l).trace.re / δ) (fun _ => sq_nonneg' _) fun F => ?_
    refine le_trans ?_ (h3 (F.sup List.length + 1))
    classical
    rw [← Finset.sum_biUnion fun a _ b _ hab => Finset.disjoint_left.2 fun w hw hw' => hab ((length_words hw).symm.trans (length_words hw'))]
    refine Finset.sum_le_sum_of_subset_of_nonneg (fun w hw => ?_) fun _ _ _ => sq_nonneg' _
    exact Finset.mem_biUnion.2 ⟨w.length, Finset.mem_range.2 (Nat.lt_succ_of_le (Finset.le_sup (f := List.length) hw)), mem_words.2 rfl⟩
  intro i j
  refine Summable.of_nonneg_of_le (fun _ => by positivity) (fun w => ?_) h4
  exact (Finset.single_le_sum (f := fun j => ‖along T w i j‖ ^ 2) (fun _ _ => by positivity) (Finset.mem_univ j)).trans
    (Finset.single_le_sum (f := fun i => ∑ j, ‖along T w i j‖ ^ 2) (fun _ _ => Finset.sum_nonneg fun _ _ => by positivity) (Finset.mem_univ i))

omit [DecidableEq ι] in
open scoped Matrix.Norms.L2Operator in
theorem exists_le_smul (X : ι × Bool → Matrix n n ℂ) (hX : ∀ l, (X l).IsHermitian) : ∃ c : ℝ, 0 < c ∧ ∀ l, X l ≤ (c : ℂ) • 1 := by
  refine ⟨1 + ∑ l, ‖X l‖, by positivity, fun l => ?_⟩
  refine (IsSelfAdjoint.le_algebraMap_norm_self (X l) (hX l)).trans ((le_of_eq ?_).trans (SmallCouplings.smul_mono (a := ‖X l‖) ?_))
  · rw [Algebra.algebraMap_eq_smul_one]; ext i j; simp
  · have := Finset.single_le_sum (f := fun l => ‖X l‖) (fun _ _ => norm_nonneg _) (Finset.mem_univ l)
    linarith

/-- **A fixed point with summable squares has the largest cavity precisions** of all fixed points of the model. -/
theorem largest_of_squares (h : Bouquet S R V V' B) (h₂ : Bouquet S R V₂ V₂' B₂) (hq : Squares (turn R V V')) (l : ι × Bool) : cavs V₂ V₂' l ≤ cavs V V' l := by
  obtain ⟨T, hT⟩ : ∃ T, T = turn R V V' := ⟨_, rfl⟩
  obtain ⟨W, hW⟩ : ∃ W : ι × Bool → Matrix n n ℂ, W = fun a => cavs V₂ V₂' a - cavs V V' a := ⟨_, rfl⟩
  have h1 : ∀ l, W l ≤ shrink T W l := fun l => by
    have h2 := difference_ge h h₂ l
    rw [sub_self, zero_add, ← hT] at h2
    have e : (fun a => cavs V V' a - cavs V₂ V₂' a) = (-1 : ℂ) • W := by funext a; rw [hW]; simp
    rw [e, shrink_smul, Pi.smul_apply, neg_one_smul, neg_le] at h2
    refine le_trans (le_of_eq ?_) h2
    rw [hW]; simp
  obtain ⟨c, hc, hcW⟩ := exists_le_smul W fun l => by rw [hW]; exact (cavs_pos h₂.posV h₂.posV' l).1.sub (cavs_pos h.posV h.posV' l).1
  have h2 : ∀ k l, W l ≤ (c : ℂ) • powers T k l := fun k => by
    induction k with
    | zero => exact hcW
    | succ k ih =>
      intro l
      refine (h1 l).trans ((shrink_mono T (W' := (c : ℂ) • powers T k) ih l).trans (le_of_eq ?_))
      rw [shrink_smul, powers_succ]; rfl
  have h3 : ∀ k, W l ≤ ((c * ∑ w ∈ words (ι × Bool) k, CoverLimit.sq (along T w) : ℝ) : ℂ) • 1 := fun k => by
    refine (h2 k l).trans ?_
    have h4 := (le_iff.1 (powers_le T k l)).smul (show (0 : ℂ) ≤ (c : ℂ) by exact_mod_cast hc.le)
    rw [smul_sub, ← le_iff, smul_smul, ← Complex.ofReal_mul] at h4
    exact h4
  have h5 : Tendsto (fun k => ((c * ∑ w ∈ words (ι × Bool) k, CoverLimit.sq (along T w) : ℝ) : ℂ) • (1 : Matrix n n ℂ)) atTop (𝓝 0) := by
    have h6 := ((Complex.continuous_ofReal.tendsto _).comp ((tendsto_powers (hT ▸ hq)).const_mul c)).smul_const (1 : Matrix n n ℂ)
    simpa using h6
  have h6 := ge_of_tendsto' h5 h3
  rw [hW] at h6
  exact sub_nonpos.1 h6

end Loops

/-! ### Graphs -/

section Graph

open SmallBounds GraphTrees

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I}
  {S : ∀ v, Matrix (m v) (m v) ℂ} {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {V V₂ : ∀ i, Matrix (m (t i)) (m (t i)) ℂ} {V' V₂' : ∀ i, Matrix (m (s i)) (m (s i)) ℂ} {B B₂ : ∀ v, Matrix (m v) (m v) ℂ}

theorem block_mono {D D' : ∀ v, Matrix (m v) (m v) ℂ} (h : ∀ v, D v ≤ D' v) : blockDiagonal' D ≤ blockDiagonal' D' := by
  have e : blockDiagonal' D' - blockDiagonal' D = ∑ v, inc v * (D' v - D v) * (inc v)ᴴ := by
    rw [← blockDiagonal'_sub, ← Finset.univ_sum_single (D' - D), ← block_sum]
    exact Finset.sum_congr rfl fun v _ => block_single v _
  rw [← sub_nonneg, e]
  exact Finset.sum_nonneg fun v _ => nonneg_iff_posSemidef.2 ((le_iff.1 (h v)).mul_mul_conjTranspose_same _)

theorem with_mono (hB : ∀ v, B₂ v ≤ B v) {v : I} {M M₂ : Matrix (m v) (m v) ℂ} (hM : M₂ ≤ M) : with' B₂ v M₂ ≤ with' B v M := by
  refine block_mono fun u => ?_
  by_cases hu : u = v
  · subst hu; rwa [Function.update_self, Function.update_self]
  · rw [Function.update_of_ne hu, Function.update_of_ne hu]; exact hB u

omit [Fintype I] [DecidableEq ι] in
/-- The messages of a fixed point. -/
theorem messages_of_fixed (h : GraphFixed S s t R V V' B) : ∃ x : Messages m s t, next S R x = x ∧ 0 ≤ x ∧ B = S - load x ∧ V = atEnd S x ∧ V' = atStart S x ∧
    x = (fun i => R i * (V i)⁻¹ * (R i)ᴴ, fun i => (R i)ᴴ * (V' i)⁻¹ * R i) := by
  obtain ⟨y, hy⟩ : ∃ y : Messages m s t, y = (fun i => R i * (V i)⁻¹ * (R i)ᴴ, fun i => (R i)ᴴ * (V' i)⁻¹ * R i) := ⟨_, rfl⟩
  have hB : B = S - load y := by rw [hy]; exact h.belief
  have h1 : ∀ i, atEnd S y i = V i := fun i => by rw [h.cavity i, hB, hy]; rfl
  have h2 : ∀ i, atStart S y i = V' i := fun i => by rw [h.cavity' i, hB, hy]; rfl
  refine ⟨y, ?_, ?_, hB, (funext h1).symm, (funext h2).symm, hy⟩
  · simp only [next, h1, h2]; exact hy.symm
  · rw [hy]
    refine ⟨fun i => conj_inv_nonneg (h.posV i) _, fun i => ?_⟩
    have := conj_inv_nonneg (h.posV' i) (R i)ᴴ
    rwa [conjTranspose_conjTranspose] at this

/-- With a margin, the least messages give a fixed point whose squares can be summed. -/
theorem least_of_margin {δ : ℝ} (hδ : 0 < δ) (h : ∃ V V' B, GraphFixed (fun v => S v - (δ : ℂ) • 1) s t R V V' B) :
    ∃ x : Messages m s t, next S R x = x ∧ 0 ≤ x ∧ (∀ v, (S v - load x v).PosDef) ∧ (∀ z, Upper S R z → x ≤ z) ∧ Squares (steps s t R (atEnd S x) (atStart S x) (S - load x)) := by
  obtain ⟨V₂, V₂', B₂, h₂⟩ := h
  obtain ⟨x₂, h1, h2, h3, h4, h5, _⟩ := messages_of_fixed h₂
  have hd : ∀ {k : Type _} [Fintype k] [DecidableEq k], (0 : Matrix k k ℂ) ≤ (δ : ℂ) • 1 := nonneg_iff_posSemidef.2 (VectorLoop.posDef_smul_one hδ).posSemidef
  have hS : ∀ v, S v - (δ : ℂ) • 1 ≤ S v := fun v => sub_le_self _ hd
  have hp : ∀ v, (S v - (δ : ℂ) • 1 - load x₂ v).PosDef := fun v => by have := h₂.pos v; rw [h3] at this; exact this
  have hs : ∀ i, atStart (fun v => S v - (δ : ℂ) • 1) x₂ i ≤ atStart S x₂ i ∧ atEnd (fun v => S v - (δ : ℂ) • 1) x₂ i ≤ atEnd S x₂ i := fun i =>
    ⟨add_le_add_left (sub_le_sub_right (hS _) _) _, add_le_add_left (sub_le_sub_right (hS _) _) _⟩
  have hc := cavity_pos h2 hp
  have hU : Upper S R x₂ := by
    refine ⟨h2, fun v => posDef_of_le (hp v) (sub_le_sub_right (hS v) _), ?_⟩
    conv_rhs => rw [← h1]
    refine ⟨fun i => conj_inv_le (hc i).2 (hs i).2 _, fun i => ?_⟩
    have := conj_inv_le (hc i).1 (hs i).1 (R i)ᴴ
    rwa [conjTranspose_conjTranspose] at this
  obtain ⟨x, _, g1, g2, g3, g4⟩ := messages_converge hU
  have hx := g4 _ hU
  have hf := fixed_of_messages g1 g2 g3
  refine ⟨x, g1, g2, g3, g4, squares_of_lower hf.bouquet h₂.bouquet hδ (le_of_eq ?_) fun l => ?_⟩
  · rw [← blockDiagonal'_sub]
    have e : (S - fun v => S v - (δ : ℂ) • 1) = (δ : ℂ) • (1 : ∀ v, Matrix (m v) (m v) ℂ) := by funext v; exact sub_sub_cancel _ _
    rw [e, blockDiagonal'_smul, blockDiagonal'_one]
  · have hB : ∀ v, B₂ v ≤ (S - load x) v := fun v => by
      rw [h3]
      have h6 := load_nonneg (sub_nonneg.2 hx) v
      rw [load_sub] at h6
      exact sub_le_sub (hS v) (sub_nonneg.1 h6)
    obtain ⟨i, _ | _⟩ := l
    · refine with_mono hB ?_
      rw [h4]; exact (hs i).2.trans (cavity_anti hx i).2
    · refine with_mono hB ?_
      rw [h5]; exact (hs i).1.trans (cavity_anti hx i).1

/-- **With a margin there is a fixed point whose squares can be summed.** -/
theorem squares_of_margin {δ : ℝ} (hδ : 0 < δ) (h : ∃ V V' B, GraphFixed (fun v => S v - (δ : ℂ) • 1) s t R V V' B) : ∃ V V' B, GraphFixed S s t R V V' B ∧ Squares (steps s t R V V' B) := by
  obtain ⟨x, h1, h2, h3, _, h4⟩ := least_of_margin hδ h
  exact ⟨_, _, _, fixed_of_messages h1 h2 h3, h4⟩

/-- **A fixed point with summable squares has the largest precisions** of all fixed points of the model. -/
theorem graph_largest (h : GraphFixed S s t R V V' B) (hq : Squares (steps s t R V V' B)) (h₂ : GraphFixed S s t R V₂ V₂' B₂) : (∀ i, V₂ i ≤ V i) ∧ (∀ i, V₂' i ≤ V' i) ∧ ∀ v, B₂ v ≤ B v := by
  have h1 := largest_of_squares h.bouquet h₂.bouquet hq
  have e : ∀ (B : ∀ v, Matrix (m v) (m v) ℂ) (v : I) (M : Matrix (m v) (m v) ℂ), (inc v)ᴴ * with' B v M * inc v = M := fun B v M => by rw [with', inc_block, Function.update_self]
  have hV : ∀ i, V₂ i ≤ V i := fun i => by
    have h2 := conj_mono (h1 (i, false)) (inc (t i))
    change (inc (t i))ᴴ * with' B₂ (t i) (V₂ i) * inc (t i) ≤ (inc (t i))ᴴ * with' B (t i) (V i) * inc (t i) at h2
    rwa [e, e] at h2
  have hV' : ∀ i, V₂' i ≤ V' i := fun i => by
    have h2 := conj_mono (h1 (i, true)) (inc (s i))
    change (inc (s i))ᴴ * with' B₂ (s i) (V₂' i) * inc (s i) ≤ (inc (s i))ᴴ * with' B (s i) (V' i) * inc (s i) at h2
    rwa [e, e] at h2
  refine ⟨hV, hV', fun v => ?_⟩
  obtain ⟨x, _, _, h3, _, _, h4⟩ := messages_of_fixed h
  obtain ⟨x₂, _, _, h5, _, _, h6⟩ := messages_of_fixed h₂
  have hx : x ≤ x₂ := by
    rw [h4, h6]
    refine ⟨fun i => conj_inv_le (h₂.posV i) (hV i) _, fun i => ?_⟩
    have := conj_inv_le (h₂.posV' i) (hV' i) (R i)ᴴ
    rwa [conjTranspose_conjTranspose] at this
  have h7 := load_nonneg (sub_nonneg.2 hx) v
  rw [load_sub] at h7
  rw [h3, h5]
  exact sub_le_sub_left (sub_nonneg.1 h7) _

/-- **There is at most one fixed point with summable squares.** -/
theorem squares_unique (h : GraphFixed S s t R V V' B) (hq : Squares (steps s t R V V' B)) (h₂ : GraphFixed S s t R V₂ V₂' B₂) (hq₂ : Squares (steps s t R V₂ V₂' B₂)) : V = V₂ ∧ V' = V₂' ∧ B = B₂ := by
  obtain ⟨a1, a2, a3⟩ := graph_largest h hq h₂
  obtain ⟨b1, b2, b3⟩ := graph_largest h₂ hq₂ h
  exact ⟨funext fun i => le_antisymm (b1 i) (a1 i), funext fun i => le_antisymm (b2 i) (a2 i), funext fun v => le_antisymm (b3 v) (a3 v)⟩

/-! ### Summable squares give a margin -/

omit [Fintype I] [DecidableEq I] [Fintype ι] [DecidableEq ι] in
/-- Finitely many positive definite matrices have a common lower bound. -/
theorem exists_lower {L : Type*} [Finite L] {k : L → Type*} [∀ l, Fintype (k l)] [∀ l, DecidableEq (k l)] {X : ∀ l, Matrix (k l) (k l) ℂ} (hX : ∀ l, (X l).PosDef) : ∃ b : ℝ, 0 < b ∧ ∀ l, (b : ℂ) • 1 ≤ X l := by
  open scoped Matrix.Norms.L2Operator in
  have := Fintype.ofFinite L
  have hc : 0 < 1 + ∑ l, ‖(X l)⁻¹‖ := by positivity
  refine ⟨(1 + ∑ l, ‖(X l)⁻¹‖)⁻¹, inv_pos.2 hc, fun l => le_of_inv_norm (hX l) hc ?_⟩
  have := Finset.single_le_sum (f := fun l => ‖(X l)⁻¹‖) (fun _ _ => norm_nonneg _) (Finset.mem_univ l)
  linarith

/-- Finitely many Hermitian matrices have a common upper bound. -/
theorem exists_upper {L : Type*} [Finite L] {k : L → Type*} [∀ l, Fintype (k l)] [∀ l, DecidableEq (k l)] {X : ∀ l, Matrix (k l) (k l) ℂ} (hX : ∀ l, (X l).IsHermitian) : ∃ c : ℝ, 0 < c ∧ ∀ l, X l ≤ (c : ℂ) • 1 := by
  open scoped Matrix.Norms.L2Operator in
  have := Fintype.ofFinite L
  refine ⟨1 + ∑ l, ‖X l‖, by positivity, fun l => ?_⟩
  refine (IsSelfAdjoint.le_algebraMap_norm_self (X l) (hX l)).trans ((le_of_eq ?_).trans (SmallCouplings.smul_mono (a := ‖X l‖) ?_))
  · rw [Algebra.algebraMap_eq_smul_one]; ext i j; simp
  · have := Finset.single_le_sum (f := fun l => ‖X l‖) (fun _ _ => norm_nonneg _) (Finset.mem_univ l)
    linarith

/-- Matrices at the steps, at the ends of the edges. -/
def ends (Z : ∀ l : ι × Bool, Matrix (m (start s t l)) (m (start s t l)) ℂ) (i : ι) : Matrix (m (t i)) (m (t i)) ℂ := Z (i, false)

/-- Matrices at the steps, at the starts of the edges. -/
def starts (Z : ∀ l : ι × Bool, Matrix (m (start s t l)) (m (start s t l)) ℂ) (i : ι) : Matrix (m (s i)) (m (s i)) ℂ := Z (i, true)

/-- What one step makes of a matrix at the variable where it starts, as a message for the step in the other direction. -/
noncomputable def pushed (S : ∀ v, Matrix (m v) (m v) ℂ) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (x : Messages m s t) (w : ∀ l : ι × Bool, Matrix (m (start s t l)) (m (start s t l)) ℂ) (l : ι × Bool) :
    Matrix (m (start s t l)) (m (start s t l)) ℂ := coup R l * ((cav S x (bar l))⁻¹ * w (bar l) * (cav S x (bar l))⁻¹) * (coup R l)ᴴ

theorem compress_single {u : I} (M : Matrix (m u) (m u) ℂ) (v : I) : (inc v)ᴴ * (inc u * M * (inc u)ᴴ) * inc v = (Pi.single u M : ∀ v, Matrix (m v) (m v) ℂ) v := by rw [← block_single, inc_block]

theorem step_square {a b : I} {C : Matrix (m a) (m a) ℂ} (hC : Cᴴ = C) {A : Matrix (m a) (m b) ℂ} {A' : Matrix (m b) (m a) ℂ} (hA : A'ᴴ = A) (W : Matrix (Σ v, m v) (Σ v, m v) ℂ) :
    (inc a * (-(C * A)) * (inc b)ᴴ : Matrix (Σ v, m v) (Σ v, m v) ℂ)ᴴ * W * (inc a * (-(C * A)) * (inc b)ᴴ) = inc b * (A' * (C * ((inc a)ᴴ * W * inc a) * C) * A'ᴴ) * (inc b)ᴴ := by
  have h2 : Aᴴ = A' := by rw [← hA, conjTranspose_conjTranspose]
  rw [hA]
  simp only [conjTranspose_mul, conjTranspose_neg, conjTranspose_conjTranspose, hC, h2, Matrix.mul_assoc, Matrix.neg_mul, Matrix.mul_neg, neg_neg]

omit [DecidableEq ι] in
theorem compress_step {x : Messages m s t} (h0 : 0 ≤ x) (hp : ∀ v, (S v - load x v).PosDef) (W : Matrix (Σ v, m v) (Σ v, m v) ℂ) (l : ι × Bool) (v : I) :
    (inc v)ᴴ * ((steps s t R (atEnd S x) (atStart S x) (S - load x) (bar l))ᴴ * W * steps s t R (atEnd S x) (atStart S x) (S - load x) (bar l)) * inc v =
      (Pi.single (start s t l) (coup R l * ((cav S x (bar l))⁻¹ * ((inc (start s t (bar l)))ᴴ * W * inc (start s t (bar l))) * (cav S x (bar l))⁻¹) * (coup R l)ᴴ) : ∀ v, Matrix (m v) (m v) ℂ) v := by
  have hc := cavity_pos h0 hp
  rw [← compress_single]
  refine congrArg (fun M => (inc v)ᴴ * M * inc v) ?_
  obtain ⟨i, _ | _⟩ := l
  · have h1 := step_square (hc i).1.inv.1.eq (conjTranspose_conjTranspose (R i)) W
    rw [← step_along (B := S - load x) (V := atEnd S x) hp (fun i => (hc i).1)] at h1
    exact h1
  · have h1 := step_square (hc i).2.inv.1.eq (A' := R i) rfl W
    rw [← step_against (B := S - load x) (V' := atStart S x) hp (fun i => (hc i).2)] at h1
    exact h1

/-- Weights at the steps that shrink by a fixed amount. -/
theorem exists_square_weights {x : Messages m s t} (h0 : 0 ≤ x) (hp : ∀ v, (S v - load x v).PosDef) (hq : Squares (steps s t R (atEnd S x) (atStart S x) (S - load x))) :
    ∃ w : ∀ l : ι × Bool, Matrix (m (start s t l)) (m (start s t l)) ℂ, (∀ l, 1 ≤ w l) ∧
      ∀ l, (∑ l', if some l = some l' then 0 else (Pi.single (start s t l') (pushed S R x w l') : ∀ v, Matrix (m v) (m v) ℂ) (start s t l)) + ((1 / 2 : ℝ) : ℂ) • 1 ≤ w l := by
  obtain ⟨T, hT⟩ : ∃ T, T = steps s t R (atEnd S x) (atStart S x) (S - load x) := ⟨_, rfl⟩
  rw [← hT] at hq
  obtain ⟨K, hK⟩ := (((tendsto_powers hq).comp (tendsto_add_atTop_nat 1)).eventually (gt_mem_nhds (one_half_pos (α := ℝ)))).exists
  obtain ⟨W, hW⟩ : ∃ W, W = ∑ k ∈ Finset.range (K + 1), powers T k := ⟨_, rfl⟩
  have h1 : ∀ l, 1 ≤ W l := fun l => by
    rw [hW, Finset.sum_apply, Finset.sum_range_succ']
    exact le_add_of_nonneg_left (Finset.sum_nonneg fun k _ => powers_nonneg T _ l)
  have h2 : ∀ K, shrink T (∑ k ∈ Finset.range K, powers T k) = ∑ k ∈ Finset.range K, powers T (k + 1) := fun K => by
    induction K with
    | zero => funext l; simp [shrink]
    | succ K ih' => rw [Finset.sum_range_succ, shrink_add, ih', Finset.sum_range_succ, powers_succ T K]
  have h3 : ∀ l, shrink T W l + ((1 / 2 : ℝ) : ℂ) • 1 ≤ W l := fun l => by
    have h4 : powers T (K + 1) l ≤ ((1 / 2 : ℝ) : ℂ) • 1 := (powers_le T (K + 1) l).trans (SmallCouplings.smul_mono hK.le)
    have h5 : shrink T W l = W l - 1 + powers T (K + 1) l := by
      have h6 := Finset.sum_range_succ (fun k => powers T k) (K + 1)
      rw [Finset.sum_range_succ', ← h2, ← hW] at h6
      have h7 := congrFun h6 l
      simp only [Pi.add_apply] at h7
      have h8 : powers T 0 l = 1 := rfl
      rw [h8] at h7
      rw [eq_sub_of_add_eq h7]; abel
    have h6 : (1 : Matrix (Σ v, m v) (Σ v, m v) ℂ) = ((1 / 2 : ℝ) : ℂ) • 1 + ((1 / 2 : ℝ) : ℂ) • 1 := by rw [← add_smul, ← Complex.ofReal_add]; norm_num
    rw [h5]
    calc _ ≤ W l - 1 + ((1 / 2 : ℝ) : ℂ) • 1 + ((1 / 2 : ℝ) : ℂ) • 1 := add_le_add_left (add_le_add_right h4 _) _
      _ = _ := by rw [add_assoc, ← h6, sub_add_cancel]
  have hone : ∀ v : I, (inc v)ᴴ * (1 : Matrix (Σ v, m v) (Σ v, m v) ℂ) * inc v = (1 : Matrix (m v) (m v) ℂ) := fun v => by
    have := inc_block (fun v => (1 : Matrix (m v) (m v) ℂ)) v
    rwa [show blockDiagonal' (fun v => (1 : Matrix (m v) (m v) ℂ)) = 1 from blockDiagonal'_one] at this
  refine ⟨fun l => (inc (start s t l))ᴴ * W l * inc (start s t l), fun l => ?_, fun l => ?_⟩
  · have := conj_mono (h1 l) (inc (start s t l))
    rwa [hone] at this
  · have h4 := conj_mono (h3 l) (inc (start s t l))
    rw [Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul, hone] at h4
    refine le_trans (le_of_eq (congrArg (· + _) ?_)) h4
    rw [shrink, Matrix.mul_sum, Matrix.sum_mul]
    refine Eq.trans (Finset.sum_congr rfl fun l' _ => ?_) (Equiv.sum_comp (Function.Involutive.toPerm bar bar_bar) _)
    change _ = (inc (start s t l))ᴴ * (if bar l' = bar l then 0 else (T (bar l'))ᴴ * W (bar l') * T (bar l')) * inc (start s t l)
    by_cases h5 : l = l'
    · rw [ite_eq_left (congrArg some h5), ite_eq_left (congrArg bar h5.symm), Matrix.mul_zero, Matrix.zero_mul]
    · rw [ite_eq_right fun h => h5 (Option.some.inj h), ite_eq_right fun h => h5 (by rw [← bar_bar l, ← bar_bar l', h]), hT, compress_step h0 hp]; rfl

/-- **Summable squares give a margin.** -/
theorem margin_of_squares (h : GraphFixed S s t R V V' B) (hq : Squares (steps s t R V V' B)) : ∃ δ : ℝ, 0 < δ ∧ ∃ V V' B, GraphFixed (fun v => S v - (δ : ℂ) • 1) s t R V V' B := by
  obtain ⟨x, h1, h0, rfl, rfl, rfl, _⟩ := messages_of_fixed h
  have hp := h.pos
  have hcp : ∀ l, (cav S x l).PosDef := fun l => by obtain ⟨i, _ | _⟩ := l; exacts [h.posV i, h.posV' i]
  obtain ⟨w, hw1, hw⟩ := exists_square_weights h0 hp hq
  have hwp : ∀ l, (w l).PosDef := fun l => posDef_of_le PosDef.one (hw1 l)
  obtain ⟨b₁, hb₁, hb₁'⟩ := exists_lower hcp
  obtain ⟨b₂, hb₂, hb₂'⟩ := exists_lower hp
  obtain ⟨c, hc, hc'⟩ := exists_upper fun l => (hwp l).1
  have hqs : ∀ l, (pushed S R x w l).PosSemidef := fun l => by
    have h2 := ((hwp (bar l)).posSemidef.mul_mul_conjTranspose_same (cav S x (bar l))⁻¹).mul_mul_conjTranspose_same (coup R l)
    rwa [(hcp (bar l)).inv.1.eq] at h2
  obtain ⟨Q, hQ⟩ : ∃ Q : ∀ v, Matrix (m v) (m v) ℂ, Q = fun v => ∑ l, (Pi.single (start s t l) (pushed S R x w l) : ∀ v, Matrix (m v) (m v) ℂ) v := ⟨_, rfl⟩
  have hQ0 : ∀ v, 0 ≤ Q v := fun v => by rw [hQ]; exact Finset.sum_nonneg fun l _ => single_nonneg (nonneg_iff_posSemidef.2 (hqs l)) v
  obtain ⟨d, hd, hd'⟩ := exists_upper fun v => (nonneg_iff_posSemidef.1 (hQ0 v)).1
  -- the constants
  obtain ⟨b, hb⟩ : ∃ b, b = min b₁ b₂ := ⟨_, rfl⟩
  have hb0 : 0 < b := by rw [hb]; exact lt_min hb₁ hb₂
  obtain ⟨A, hA⟩ : ∃ A, A = 1 + (1 + 4 * c) * c + (1 + 1 / (4 * c)) * d := ⟨_, rfl⟩
  have hA0 : 0 < A := by rw [hA]; positivity
  obtain ⟨ε, hε⟩ : ∃ ε, ε = b / (2 * A) := ⟨_, rfl⟩
  have hε0 : 0 < ε := by rw [hε]; positivity
  have hεA : ε * A = b / 2 := by rw [hε]; field_simp
  obtain ⟨η, hη⟩ : ∃ η, η = 1 / (4 * c) := ⟨_, rfl⟩
  have hη0 : 0 < η := by rw [hη]; positivity
  have hηc : η * c = 1 / 4 := by rw [hη]; field_simp
  have hsm : ∀ {k : Type _} [Fintype k] [DecidableEq k] {X : Matrix k k ℂ} {a c : ℝ}, 0 ≤ a → X ≤ (c : ℂ) • 1 → (a : ℂ) • X ≤ ((a * c : ℝ) : ℂ) • 1 := fun {k _ _ X a c} ha h => by
    have h2 := (le_iff.1 h).smul (show (0 : ℂ) ≤ (a : ℂ) by exact_mod_cast ha)
    rwa [smul_sub, ← le_iff, smul_smul, ← Complex.ofReal_mul] at h2
  -- the smaller cavity precisions
  have hZ : ∀ l, ((ε / η : ℝ) : ℂ) • w l ≤ cav S x l - (ε : ℂ) • w l := fun l => by
    rw [le_sub_iff_add_le, ← add_smul, ← Complex.ofReal_add]
    refine (hsm (by positivity) (hc' l)).trans ((SmallCouplings.smul_mono ?_).trans (hb₁' l))
    have h2 : (ε / η + ε) * c = ε * ((1 + 4 * c) * c) := by rw [hη]; field_simp; ring
    have h3 : ε * ((1 + 4 * c) * c) ≤ ε * A := mul_le_mul_of_nonneg_left (by rw [hA]; linarith [(by positivity : 0 < (1 + 1 / (4 * c)) * d)]) hε0.le
    have h4 : b ≤ b₁ := by rw [hb]; exact min_le_left _ _
    linarith
  have hZp : ∀ l, (cav S x l - (ε : ℂ) • w l).PosDef := fun l => posDef_of_le ((hwp l).smul (by exact_mod_cast div_pos hε0 hη0)) (hZ l)
  obtain ⟨y, hy⟩ : ∃ y : Messages m s t, y = (fun i => R i * (ends (fun l => cav S x l - (ε : ℂ) • w l) i)⁻¹ * (R i)ᴴ, fun i => (R i)ᴴ * (starts (fun l => cav S x l - (ε : ℂ) • w l) i)⁻¹ * R i) := ⟨_, rfl⟩
  have hyM : ∀ l, messageM y l = coup R l * (cav S x (bar l) - (ε : ℂ) • w (bar l))⁻¹ * (coup R l)ᴴ := fun l => by
    rw [hy]
    obtain ⟨i, _ | _⟩ := l
    · exact congrArg (fun M => (R i)ᴴ * (starts (fun l => cav S x l - (ε : ℂ) • w l) i)⁻¹ * M) (conjTranspose_conjTranspose (R i)).symm
    · rfl
  have hxM : ∀ l, messageM x l = coup R l * (cav S x (bar l))⁻¹ * (coup R l)ᴴ := fun l => by
    have := message_next (S := S) (R := R) (x := x) l
    rwa [h1] at this
  have hM : ∀ l, messageM y l ≤ messageM x l + ((ε * (1 + η) : ℝ) : ℂ) • pushed S R x w l := fun l => by
    have h2 := conj_mono (tangent_ge (hcp (bar l)) (hwp (bar l)) hε0 hη0 (hZ (bar l))) (coup R l)ᴴ
    rw [conjTranspose_conjTranspose, Matrix.mul_sub, Matrix.sub_mul, ← hyM, ← hxM, Matrix.mul_smul, Matrix.smul_mul, sub_le_iff_le_add'] at h2
    exact h2
  have hleft : ∀ v a, left S x v a - ((ε * (1 + η) : ℝ) : ℂ) • ∑ l, (if a = some l then 0 else (Pi.single (start s t l) (pushed S R x w l) : ∀ v, Matrix (m v) (m v) ℂ) v) ≤ left S y v a := fun v a => by
    rw [left, left, sub_sub, Finset.smul_sum, ← Finset.sum_add_distrib]
    refine sub_le_sub_left (Finset.sum_le_sum fun l _ => ?_) _
    split_ifs
    · simp
    · by_cases hv : start s t l = v
      · subst hv; rw [Pi.single_eq_same, Pi.single_eq_same, Pi.single_eq_same]; exact hM l
      · rw [Pi.single_eq_of_ne (Ne.symm hv), Pi.single_eq_of_ne (Ne.symm hv), Pi.single_eq_of_ne (Ne.symm hv)]; simp
  have hδ : ∀ v a, left (fun v => S v - ((ε / 4 : ℝ) : ℂ) • 1) y v a = left S y v a - ((ε / 4 : ℝ) : ℂ) • 1 := fun v a => by rw [left, left]; abel
  have hcav : ∀ l, cav S x l - (ε : ℂ) • w l ≤ cav (fun v => S v - ((ε / 4 : ℝ) : ℂ) • 1) y l := fun l => by
    have h2 := hleft (start s t l) (some l)
    rw [← left_some, ← left_some, hδ]
    refine le_trans ?_ (sub_le_sub_right h2 _)
    rw [sub_sub]
    refine sub_le_sub_left ?_ _
    have h3 := le_sub_iff_add_le.2 (hw l)
    have h4 := (le_iff.1 h3).smul (show (0 : ℂ) ≤ ((ε * (1 + η) : ℝ) : ℂ) by exact_mod_cast (by positivity : (0 : ℝ) ≤ ε * (1 + η)))
    rw [smul_sub, ← le_iff] at h4
    refine (add_le_add_left h4 _).trans ?_
    have h5 := hsm (by positivity : (0 : ℝ) ≤ ε * η) (hc' l)
    have h6 : ((ε * (1 + η) : ℝ) : ℂ) • (w l - ((1 / 2 : ℝ) : ℂ) • 1) + ((ε / 4 : ℝ) : ℂ) • 1 = (ε : ℂ) • w l + ((ε * η : ℝ) : ℂ) • w l - ((ε * (1 + η) / 2 - ε / 4 : ℝ) : ℂ) • 1 := by
      rw [smul_sub, smul_smul, ← Complex.ofReal_mul, ← add_smul, sub_add, ← sub_smul, ← Complex.ofReal_add, ← Complex.ofReal_sub]
      congr 2
      · congr 2; ring
      · congr 2; ring
    rw [h6, sub_le_iff_le_add]
    refine add_le_add_right (h5.trans (SmallCouplings.smul_mono ?_)) _
    have h7 : ε * η * c = ε / 4 := by rw [mul_assoc, hηc]; ring
    rw [h7]; nlinarith [mul_pos hε0 hη0]
  have hZs : ∀ i, (starts (fun l => cav S x l - (ε : ℂ) • w l) i).PosDef := fun i => hZp (i, true)
  have hcs : ∀ i, starts (fun l => cav S x l - (ε : ℂ) • w l) i ≤ atStart (fun v => S v - ((ε / 4 : ℝ) : ℂ) • 1) y i := fun i => hcav (i, true)
  refine ⟨ε / 4, by positivity, exists_fixed_iff.2 ⟨y, ⟨?_, fun v => ?_, ?_⟩⟩⟩
  · rw [hy]
    refine ⟨fun i => conj_inv_nonneg (hZp (i, false)) _, fun i => ?_⟩
    have := conj_inv_nonneg (hZs i) (R i)ᴴ
    rwa [conjTranspose_conjTranspose] at this
  · have h2 := hleft v none
    have h3 := hδ v none
    rw [left_none, left_none] at h3
    change (S v - ((ε / 4 : ℝ) : ℂ) • 1 - load y v).PosDef
    rw [h3]
    rw [left_none, left_none] at h2
    have h4 : (∑ l, if (none : Option (ι × Bool)) = some l then 0 else (Pi.single (start s t l) (pushed S R x w l) : ∀ v, Matrix (m v) (m v) ℂ) v) = Q v := by rw [hQ]; simp
    rw [h4] at h2
    refine posDef_of_le (VectorLoop.posDef_smul_one (half_pos hb0)) (le_trans ?_ (sub_le_sub_right h2 _))
    refine le_trans ?_ (sub_le_sub_right (sub_le_sub (hb₂' v) (hsm (by positivity) (hd' v))) _)
    rw [← sub_smul, ← sub_smul, ← Complex.ofReal_sub, ← Complex.ofReal_sub]
    refine SmallCouplings.smul_mono ?_
    have h5 : b ≤ b₂ := by rw [hb]; exact min_le_right _ _
    have h6 : ε * (1 + η) * d + ε / 4 ≤ ε * A := by
      rw [hA, ← hη]
      have : 0 < ε * ((1 + 4 * c) * c) := by positivity
      nlinarith
    linarith
  · conv_rhs => rw [hy]
    refine ⟨fun i => conj_inv_le (hZp (i, false)) (hcav (i, false)) _, fun i => ?_⟩
    have := conj_inv_le (hZs i) (hcs i) (R i)ᴴ
    rwa [conjTranspose_conjTranspose] at this

/-- **A margin is the same as summable squares.** A model has a fixed point whose squares of the words can be summed if and only if its diagonal can be made a little smaller and there is still a fixed point. -/
theorem squares_iff_margin : (∃ V V' B, GraphFixed S s t R V V' B ∧ Squares (steps s t R V V' B)) ↔ ∃ δ : ℝ, 0 < δ ∧ ∃ V V' B, GraphFixed (fun v => S v - (δ : ℂ) • 1) s t R V V' B :=
  ⟨fun ⟨_, _, _, h, hq⟩ => margin_of_squares h hq, fun ⟨_, hδ, h⟩ => squares_of_margin hδ h⟩

/-- **The limit of covers for every model with a margin.** There is one fixed point such that the exact covariances of all covers with vanishing traces and bounded mean squares tend to its covariances. -/
theorem margin_limit {δ : ℝ} (hδ : 0 < δ) (h : ∃ V V' B, GraphFixed (fun v => S v - (δ : ℂ) • 1) s t R V V' B) : ∃ V V' B, GraphFixed S s t R V V' B ∧
    ∀ {p : ℕ → Type*} [∀ N, Fintype (p N)] [∀ N, DecidableEq (p N)] [∀ N, Nonempty (p N)] {U : ∀ N, ι → Matrix (p N) (p N) ℂ}, (∀ N i, U N i ∈ unitaryGroup (p N) ℂ) → Vanishing U → ∀ {C : ℝ},
      (∀ᶠ N in atTop, IsUnit (joint S s t R (U N)).det ∧ ∑ x, ∑ y, ‖(joint S s t R (U N))⁻¹ x y‖ ^ 2 ≤ C * Fintype.card (p N)) → ∀ (v : I) (i j : m v),
        Tendsto (fun N => average (joint S s t R (U N))⁻¹ ⟨v, i⟩ ⟨v, j⟩) atTop (𝓝 ((B v)⁻¹ i j)) := by
  obtain ⟨V, V', B, hf, hq⟩ := squares_of_margin hδ h
  exact ⟨V, V', B, hf, by intro p _ _ _ U hU ht C hC v i j; exact graph_limit hf hq hU ht hC v i j⟩

end Graph

end Lenticulum.Margin
