import Lenticulum.GraphTrees

/-!
# Regular graphs: the exact threshold for a fixed point

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `GraphTrees.lean`. Scalar variables with the same precision `σ`, couplings of the same size `r`, and `q + 1` ends of edges at each variable; an edge from a variable to itself counts twice.

* `regular_fixed_iff`: for `q ≥ 2` Gaussian belief propagation has a fixed point with positive precisions if and only if `4 q r ^ 2 ≤ σ ^ 2`. Diagonal dominance would need `(q + 1) r < σ`.
* `fixed_not_posDef`: a model with a fixed point whose joint precision is not positive definite.
* `posDef_not_fixed`: a model with a positive definite joint precision and no fixed point.
-/

open Matrix Filter Topology
open scoped ComplexOrder MatrixOrder

namespace Lenticulum.RegularGraphs

open SeveralLoops LoopWords GraphWords GraphExistence GraphMeans SmallCouplings SmallBounds GraphTrees

theorem num_mul (a b : ℂ) : num a * num b = num (a * b) := by simp [num, smul_smul, mul_comm]

theorem num_star (a : ℂ) : (num a)ᴴ = num (star a) := by rw [num, conjTranspose_smul, conjTranspose_one]; rfl

theorem num_apply (a : ℂ) : num a 0 0 = a := by simp [num]

theorem num_conj {c : ℂ} {r w : ℝ} (hc : ‖c‖ = r) (hw : 0 < w) : num c * (num (w : ℂ))⁻¹ * (num c)ᴴ = num ((r ^ 2 / w : ℝ) : ℂ) ∧ (num c)ᴴ * (num (w : ℂ))⁻¹ * num c = num ((r ^ 2 / w : ℝ) : ℂ) := by
  have h1 : c * star c = ((r ^ 2 : ℝ) : ℂ) := by rw [Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq, hc]
  have h2 : (w : ℂ) ≠ 0 := by exact_mod_cast hw.ne'
  rw [num_inv h2, num_star, num_mul, num_mul, num_mul, num_mul]
  constructor
  · congr 1; rw [mul_right_comm, h1]; push_cast; ring
  · congr 1; rw [mul_right_comm, mul_comm (star c), h1]; push_cast; ring

/-- A positive definite matrix of size one is a positive number. -/
theorem eq_num {X : Matrix (Fin 1) (Fin 1) ℂ} (h : X.PosDef) : 0 < (X 0 0).re ∧ X = num ((X 0 0).re : ℂ) := by
  have h1 : 0 < X 0 0 := h.diag_pos
  have h2 := Complex.pos_iff.1 h1
  refine ⟨h2.1, ?_⟩
  ext i j
  rw [Subsingleton.elim i 0, Subsingleton.elim j 0, num_apply]
  exact Complex.ext (by simp) (by simpa using h2.2.symm)

variable {I : Type*} [DecidableEq I] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I} {q : ℕ} {σ r : ℝ} {c : ι → ℂ}

/-- With a fixed point, the largest cavity precision solves a quadratic inequality. -/
theorem quadratic_of_fixed [Nonempty I] (hd : ∀ v, (Finset.univ.filter fun l : ι × Bool => start s t l = v).card = q + 1) (hc : ∀ i, ‖c i‖ = r)
    (h : ∃ V V' B, GraphFixed (m := fun _ : I => Fin 1) (fun _ => num σ) s t (fun i => num (c i)) V V' B) : ∃ w : ℝ, 0 < w ∧ w ^ 2 + q * r ^ 2 ≤ σ * w := by
  obtain ⟨y, hy⟩ := (exists_fixed_iff (m := fun _ : I => Fin 1) (s := s) (t := t) (S := fun _ => num σ) (R := fun i => num (c i))).1 h
  obtain ⟨x, _, h1, h2, h3, _⟩ := messages_converge hy
  have hcav : ∀ l, (cav (m := fun _ : I => Fin 1) (fun _ => num σ) x l).PosDef := fun l => by
    have := cavity_pos h2 h3
    obtain ⟨i, _ | _⟩ := l
    · exact (this i).2
    · exact (this i).1
  obtain ⟨W, hW⟩ : ∃ W : ι × Bool → ℝ, W = fun l => (cav (m := fun _ : I => Fin 1) (fun _ => num σ) x l 0 0).re := ⟨_, rfl⟩
  have hW0 : ∀ l, 0 < W l := fun l => by rw [hW]; exact (eq_num (hcav l)).1
  have hWc : ∀ l, cav (m := fun _ : I => Fin 1) (fun _ => num σ) x l = num (W l : ℂ) := fun l => by rw [hW]; exact (eq_num (hcav l)).2
  have hM : ∀ l, messageM x l = num ((r ^ 2 / W (bar l) : ℝ) : ℂ) := fun l => by
    have h4 := message_next (S := fun _ => num σ) (R := fun i => num (c i)) (x := x) l
    rw [h1, hWc] at h4
    rw [h4]
    obtain ⟨i, _ | _⟩ := l
    · have := (num_conj (hc i) (hW0 (bar (i, false)))).2
      change (num (c i))ᴴ * _ * (num (c i))ᴴᴴ = _
      rw [conjTranspose_conjTranspose]; exact this
    · exact (num_conj (hc i) (hW0 (bar (i, true)))).1
  have hE : ∀ l, W l = σ - ∑ l' ∈ (Finset.univ.filter fun l' : ι × Bool => start s t l' = start s t l).erase l, r ^ 2 / W (bar l') := fun l => by
    have h4 := congrFun (congrFun (left_some (m := fun _ : I => Fin 1) (S := fun _ => num σ) (x := x) l) 0) 0
    rw [hWc, num_apply, left, Matrix.sub_apply, num_apply, Matrix.sum_apply] at h4
    have h5 : ∀ l', (if some l = some l' then (0 : Matrix (Fin 1) (Fin 1) ℂ) else (Pi.single (start s t l') (messageM x l') : ∀ _ : I, Matrix (Fin 1) (Fin 1) ℂ) (start s t l)) 0 0 =
        ((if l' ≠ l ∧ start s t l' = start s t l then r ^ 2 / W (bar l') else 0 : ℝ) : ℂ) := fun l' => by
      by_cases h6 : l' = l
      · rw [ite_eq_left (congrArg some h6.symm), ite_eq_right fun h => h.1 h6]; simp
      · rw [ite_eq_right fun h => h6 (Option.some.inj h).symm]
        by_cases h7 : start s t l' = start s t l
        · rw [ite_eq_left ⟨h6, h7⟩, hM, ← h7]
          exact (congrFun (congrFun (Pi.single_eq_same (M := fun _ : I => Matrix (Fin 1) (Fin 1) ℂ) (start s t l') _) 0) 0).trans (num_apply _)
        · rw [ite_eq_right fun h => h7 h.2, Pi.single_eq_of_ne (Ne.symm h7)]; simp
    rw [Finset.sum_congr rfl fun l' _ => h5 l', ← Complex.ofReal_sum, ← Complex.ofReal_sub] at h4
    have h8 := (Complex.ofReal_injective h4).symm
    rw [h8, ← Finset.sum_filter]
    congr 2
    ext l'; simp
  have : Nonempty (ι × Bool) := by
    obtain ⟨v⟩ := ‹Nonempty I›
    have h4 : 0 < (Finset.univ.filter fun l : ι × Bool => start s t l = v).card := by rw [hd]; exact Nat.succ_pos q
    exact ⟨(Finset.card_pos.1 h4).choose⟩
  obtain ⟨l, hl⟩ := Finite.exists_max W
  refine ⟨W l, hW0 l, ?_⟩
  have h4 : (q : ℝ) * (r ^ 2 / W l) ≤ ∑ l' ∈ (Finset.univ.filter fun l' : ι × Bool => start s t l' = start s t l).erase l, r ^ 2 / W (bar l') := by
    have h5 := Finset.card_nsmul_le_sum ((Finset.univ.filter fun l' : ι × Bool => start s t l' = start s t l).erase l) (fun l' => r ^ 2 / W (bar l')) (r ^ 2 / W l)
      fun l' _ => div_le_div_of_nonneg_left (sq_nonneg r) (hW0 _) (hl _)
    rwa [Finset.card_erase_of_mem (by simp), hd, Nat.add_sub_cancel, nsmul_eq_mul] at h5
  have h6 : W l ≤ σ - q * (r ^ 2 / W l) := by linarith [hE l]
  have h7 := mul_le_mul_of_nonneg_right h6 (hW0 l).le
  have h8 : (σ - q * (r ^ 2 / W l)) * W l = σ * W l - q * r ^ 2 := by have := (hW0 l).ne'; field_simp
  rw [h8] at h7; nlinarith

omit [DecidableEq ι] in
/-- **The fixed point of a regular graph**, with the larger solution `w` of the quadratic equation as the cavity precision of every step. -/
theorem regular_fixed (hd : ∀ v, (Finset.univ.filter fun l : ι × Bool => start s t l = v).card = q + 1) (hc : ∀ i, ‖c i‖ = r) (hr : 0 < r) {w : ℝ} (hw0 : 0 < w) (h5 : r < w) (h3 : w ^ 2 + q * r ^ 2 = σ * w) :
    GraphFixed (m := fun _ : I => Fin 1) (fun _ => num σ) s t (fun i => num (c i)) (fun _ => num (w : ℂ)) (fun _ => num (w : ℂ)) fun _ => num ((w - r ^ 2 / w : ℝ) : ℂ) := by
  have hs : ∀ v, (∑ l : ι × Bool, if start s t l = v then r ^ 2 / w else 0) = (q + 1) * (r ^ 2 / w) := fun v => by
    rw [← Finset.sum_filter, Finset.sum_const, hd, nsmul_eq_mul]; push_cast; ring
  have hb : σ - (q + 1) * (r ^ 2 / w) = w - r ^ 2 / w := by have := hw0.ne'; field_simp; linarith
  have hl : ∀ v, num (σ : ℂ) - load (scalarMessages (fun _ : I => Fin 1) s t (fun _ => r) fun _ => w) v = num ((w - r ^ 2 / w : ℝ) : ℂ) := fun v => by
    rw [load_scalar, hs, ← hb, num, num, ← sub_smul, ← Complex.ofReal_sub]
  have e : num ((w - r ^ 2 / w : ℝ) : ℂ) + ((r ^ 2 / w : ℝ) : ℂ) • 1 = num (w : ℂ) := by rw [num, num, ← add_smul, ← Complex.ofReal_add, sub_add_cancel]
  have h1 : atStart (m := fun _ : I => Fin 1) (fun _ => num σ) (scalarMessages (fun _ : I => Fin 1) s t (fun _ => r) fun _ => w) = fun _ => num (w : ℂ) := by funext i; rw [atStart, hl]; exact e
  have h2 : atEnd (m := fun _ : I => Fin 1) (fun _ => num σ) (scalarMessages (fun _ : I => Fin 1) s t (fun _ => r) fun _ => w) = fun _ => num (w : ℂ) := by funext i; rw [atEnd, hl]; exact e
  have h4 : ((fun _ => num σ : ∀ _ : I, Matrix (Fin 1) (Fin 1) ℂ) - load (scalarMessages (fun _ : I => Fin 1) s t (fun _ => r) fun _ => w)) = fun _ => num ((w - r ^ 2 / w : ℝ) : ℂ) := funext hl
  have h6 : (0 : Matrix (Fin 1) (Fin 1) ℂ) ≤ ((r ^ 2 / w : ℝ) : ℂ) • 1 := nonneg_iff_posSemidef.2 (VectorLoop.posDef_smul_one (by positivity)).posSemidef
  have h7 := fixed_of_messages (m := fun _ : I => Fin 1) (s := s) (t := t) (S := fun _ => num σ) (R := fun i => num (c i)) (x := scalarMessages (fun _ : I => Fin 1) s t (fun _ => r) fun _ => w) ?_
    ⟨fun _ => h6, fun _ => h6⟩ fun v => ?_
  · rwa [h1, h2, h4] at h7
  · refine Prod.ext (funext fun i => ?_) (funext fun i => ?_)
    · have h7 := (num_conj (hc i) hw0).1
      rw [← congrFun h2 i] at h7; exact h7
    · have h7 := (num_conj (hc i) hw0).2
      rw [← congrFun h1 i] at h7; exact h7
  · rw [hl]
    refine VectorLoop.posDef_smul_one (sub_pos.2 ?_)
    rw [div_lt_iff₀ hw0]; nlinarith

/-- **Regular graphs.** With `q + 1 ≥ 3` ends of edges at each variable, the diagonal `σ` and couplings of absolute value `r`, there is a fixed point with positive precisions if and only if `4 q r ^ 2 ≤ σ ^ 2`. The number of
variables, the phases of the couplings and the way the edges are placed do not matter. -/
theorem regular_fixed_iff [Nonempty I] (hq : 2 ≤ q) (hσ : 0 < σ) (hr : 0 < r) (hd : ∀ v, (Finset.univ.filter fun l : ι × Bool => start s t l = v).card = q + 1) (hc : ∀ i, ‖c i‖ = r) :
    (∃ V V' B, GraphFixed (m := fun _ : I => Fin 1) (fun _ => num σ) s t (fun i => num (c i)) V V' B) ↔ 4 * q * r ^ 2 ≤ σ ^ 2 := by
  constructor
  · intro h
    obtain ⟨w, _, h1⟩ := quadratic_of_fixed hd hc h
    nlinarith [sq_nonneg (2 * w - σ)]
  · intro h
    have hq' : (2 : ℝ) ≤ q := by exact_mod_cast hq
    obtain ⟨w, hw⟩ : ∃ w : ℝ, w = (σ + √(σ ^ 2 - 4 * q * r ^ 2)) / 2 := ⟨_, rfl⟩
    have h1 := Real.sq_sqrt (sub_nonneg.2 h)
    have h2 := Real.sqrt_nonneg (σ ^ 2 - 4 * q * r ^ 2)
    have h3 : w ^ 2 + q * r ^ 2 = σ * w := by rw [hw]; nlinarith
    have h4 : σ / 2 ≤ w := by rw [hw]; linarith
    have hw0 : 0 < w := by linarith
    have h5 : r < w := by
      have : r < σ / 2 := by
        refine lt_of_pow_lt_pow_left₀ 2 (by linarith) ?_
        nlinarith [mul_pos hr hr]
      linarith
    exact ⟨_, _, _, regular_fixed hd hc hr hw0 h5 h3⟩

/-! ### Positivity of the joint precision does not decide -/

theorem complete_degree (v : Fin 4) : (Finset.univ.filter fun l : Fin 6 × Bool => start fromV toV l = v).card = 2 + 1 := by revert v; decide

/-- The joint precision of the complete graph with four scalar variables, as a multiple of the identity and a matrix with equal entries. -/
theorem complete_whole (a b : ℝ) : whole (m := fun _ : Fin 4 => Fin 1) fromV toV (fun _ => num (a : ℂ)) (fun _ => num (b : ℂ)) = ((a - b : ℝ) : ℂ) • 1 + (b : ℂ) • vecMulVec (fun _ => 1) (fun _ => 1) := by
  ext ⟨u, i⟩ ⟨v, j⟩
  rw [Subsingleton.elim i 0, Subsingleton.elim j 0]
  fin_cases u <;> fin_cases v <;> simp [whole, GraphWords.join, inc, blockDiagonal'_apply, Matrix.mul_apply, Fin.sum_univ_succ, fromV, toV, num, vecMulVec_apply]

/-- **A fixed point although the joint precision is not positive definite**: four variables, `17` on the diagonal and all couplings `-6`. -/
theorem fixed_not_posDef : (∃ V V' B, GraphFixed (m := fun _ : Fin 4 => Fin 1) (fun _ => num ((17 : ℝ) : ℂ)) fromV toV (fun _ => num ((-6 : ℝ) : ℂ)) V V' B) ∧
    ¬ (whole (m := fun _ : Fin 4 => Fin 1) fromV toV (fun _ => num ((17 : ℝ) : ℂ)) (fun _ => num ((-6 : ℝ) : ℂ))).PosDef := by
  refine ⟨(regular_fixed_iff (q := 2) (r := 6) le_rfl (by norm_num) (by norm_num) complete_degree fun _ => by rw [Complex.norm_real]; norm_num).2 (by norm_num), fun h => ?_⟩
  rw [complete_whole] at h
  have h1 := h.dotProduct_mulVec_pos (x := fun _ => 1) (fun h => by simpa using congrFun h ⟨0, 0⟩)
  have h2 : star (fun _ => 1) ⬝ᵥ ((((17 - -6 : ℝ) : ℂ) • (1 : Matrix (Σ _ : Fin 4, Fin 1) (Σ _ : Fin 4, Fin 1) ℂ) + ((-6 : ℝ) : ℂ) • vecMulVec (fun _ => 1) (fun _ => 1)) *ᵥ fun _ => 1) = ((-4 : ℝ) : ℂ) := by
    simp [dotProduct, mulVec, Matrix.one_apply, vecMulVec_apply, Finset.sum_add_distrib]; norm_num
  rw [h2] at h1
  have := (Complex.pos_iff.1 h1).1
  norm_num at this

/-- **No fixed point although the joint precision is positive definite**: four variables, `16` on the diagonal and all couplings `6`. -/
theorem posDef_not_fixed : (whole (m := fun _ : Fin 4 => Fin 1) fromV toV (fun _ => num ((16 : ℝ) : ℂ)) (fun _ => num ((6 : ℝ) : ℂ))).PosDef ∧
    ¬ ∃ V V' B, GraphFixed (m := fun _ : Fin 4 => Fin 1) (fun _ => num ((16 : ℝ) : ℂ)) fromV toV (fun _ => num ((6 : ℝ) : ℂ)) V V' B := by
  constructor
  · rw [complete_whole]
    refine (VectorLoop.posDef_smul_one (by norm_num)).add_posSemidef (PosSemidef.smul ?_ (by exact_mod_cast (by norm_num : (0 : ℝ) ≤ 6)))
    have h1 := posSemidef_vecMulVec_self_star (fun _ : Σ _ : Fin 4, Fin 1 => (1 : ℂ))
    have h2 : star (fun _ : Σ _ : Fin 4, Fin 1 => (1 : ℂ)) = fun _ => 1 := by funext i; simp
    rwa [h2] at h1
  · rw [regular_fixed_iff (q := 2) (r := 6) le_rfl (by norm_num) (by norm_num) complete_degree fun _ => by rw [Complex.norm_real]; norm_num]
    norm_num

end Lenticulum.RegularGraphs
