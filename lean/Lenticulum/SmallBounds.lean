import Lenticulum.SmallMeans

/-!
# How fast Gaussian belief propagation converges, and how wrong its covariances are

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `SmallMeans.lean`. All bounds are in one number `θ < 1`: at each variable the norms of the couplings use at most the
fraction `θ` of the diagonal (`Ratio`).

* `covariance_error`: the covariance of propagation differs from the exact one by at most `θ ^ g / ((1 - θ) σ)`, if no nonempty reduced closed walk is shorter than `g`.
* `precision_speed`: after `k` steps the precision of the belief is off by at most `θ ^ (2 k + 2) / (1 - θ) σ`.
* `mean_speed`: after `k` steps the mean is off by at most a constant times `θ ^ (k + 1)`.
* `small_bounds`: all three together.
-/

open Matrix Filter Topology
open scoped ComplexOrder MatrixOrder Matrix.Norms.L2Operator

namespace Lenticulum.SmallBounds

open SeveralLoops LoopWords GraphWords GraphExistence GraphMeans SmallCouplings SmallMeans

/-! ### The scalar model -/

section Scalar

variable {I : Type*} [Fintype I] [DecidableEq I] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I} {σ : I → ℝ} {r : ι → ℝ} {x : I → ℝ} {θ : ℝ} {w : ι × Bool → ℝ}

/-- **The couplings use at most the fraction `θ < 1` of the diagonal**, for some positive weights. -/
structure Ratio (s t : ι → I) (σ : I → ℝ) (r : ι → ℝ) (x : I → ℝ) (θ : ℝ) : Prop where
  weight : ∀ v, 0 < x v
  size : ∀ i, 0 ≤ r i
  diag : ∀ v, 0 < σ v
  nonneg : 0 ≤ θ
  lt_one : θ < 1
  bound : ∀ v, ∑ l : ι × Bool, (if start s t l = v then r l.1 * x (start s t (bar l)) else 0) ≤ θ * (σ v * x v)

omit [Fintype I] [DecidableEq ι] in
theorem Ratio.dominant (h : Ratio s t σ r x θ) : Dominant s t σ r x :=
  ⟨h.weight, h.size, fun v => (h.bound v).trans_lt (mul_lt_of_lt_one_left (mul_pos (h.diag v) (h.weight v)) h.lt_one)⟩

/-- What a message leaves of its coupling. -/
noncomputable def rest (s t : ι → I) (r : ι → ℝ) (x : I → ℝ) (w : ι × Bool → ℝ) (l : ι × Bool) : ℝ := r l.1 * x (start s t (bar l)) - r l.1 ^ 2 / w (bar l) * x (start s t l)

omit [Fintype I] [DecidableEq ι] in
theorem large_back (hw : Cavity s t σ r x w) (l : ι × Bool) : r l.1 * x (start s t l) < w (bar l) * x (start s t (bar l)) := by
  have := hw.large (bar l); rw [bar_bar] at this; exact this

omit [Fintype I] in
theorem cavity_ge (h : Ratio s t σ r x θ) (hw : Cavity s t σ r x w) (l : ι × Bool) :
    r l.1 * x (start s t (bar l)) + (1 - θ) * (σ (start s t l) * x (start s t l)) ≤ w l * x (start s t l) := by
  have hw0 := hw.pos h.dominant
  have h1 := Finset.add_sum_erase Finset.univ (fun l' => if start s t l' = start s t l then r l'.1 ^ 2 / w (bar l') else 0) (Finset.mem_univ l)
  have h2 := Finset.add_sum_erase Finset.univ (fun l' : ι × Bool => if start s t l' = start s t l then r l'.1 * x (start s t (bar l')) else 0) (Finset.mem_univ l)
  simp only [ite_true] at h1 h2
  have h3 : (∑ l' ∈ Finset.univ.erase l, (if start s t l' = start s t l then r l'.1 ^ 2 / w (bar l') else 0)) * x (start s t l) ≤
      ∑ l' ∈ Finset.univ.erase l, (if start s t l' = start s t l then r l'.1 * x (start s t (bar l')) else 0) := by
    rw [Finset.sum_mul]
    refine Finset.sum_le_sum fun l' _ => ?_
    split_ifs with h4
    · rw [← h4]
      calc _ = r l'.1 / w (bar l') * (r l'.1 * x (start s t l')) := by ring
        _ ≤ r l'.1 / w (bar l') * (w (bar l') * x (start s t (bar l'))) := mul_le_mul_of_nonneg_left (large_back hw l').le (div_nonneg (h.size _) (hw0 _).le)
        _ = _ := by rw [← mul_assoc, div_mul_cancel₀ _ (hw0 _).ne']
    · rw [zero_mul]
  have h5 := h.bound (start s t l)
  have h6 : w l = σ (start s t l) - ∑ l' ∈ Finset.univ.erase l, (if start s t l' = start s t l then r l'.1 ^ 2 / w (bar l') else 0) := by
    have := hw.eq l; rw [← h1] at this; linarith
  rw [← h2] at h5
  rw [h6, sub_mul]; linarith

omit [Fintype I] [DecidableEq ι] in
theorem cavity_le (h : Ratio s t σ r x θ) (hw : Cavity s t σ r x w) (l : ι × Bool) : w l ≤ σ (start s t l) := by
  have hw0 := hw.pos h.dominant
  have h1 := Finset.single_le_sum (f := fun l' => if start s t l' = start s t l then r l'.1 ^ 2 / w (bar l') else 0)
    (fun l' _ => by split_ifs; exacts [div_nonneg (sq_nonneg _) (hw0 _).le, le_rfl]) (Finset.mem_univ l)
  simp only [ite_true] at h1
  linarith [hw.eq l]

omit [Fintype I] in
/-- The transport, relative to the weights, is at most `θ`. -/
theorem transport_le (h : Ratio s t σ r x θ) (hw : Cavity s t σ r x w) (l : ι × Bool) : r l.1 / w (bar l) * x (start s t l) ≤ θ * x (start s t (bar l)) := by
  have hw0 := hw.pos h.dominant
  have h1 := cavity_ge h hw (bar l)
  rw [bar_bar] at h1
  change r l.1 * x (start s t l) + _ ≤ _ at h1
  have h2 : r l.1 * x (start s t l) ≤ θ * (σ (start s t (bar l)) * x (start s t (bar l))) := by
    refine le_trans ?_ (h.bound (start s t (bar l)))
    have := Finset.single_le_sum (f := fun l' : ι × Bool => if start s t l' = start s t (bar l) then r l'.1 * x (start s t (bar l')) else 0)
      (fun l' _ => by split_ifs; exacts [mul_nonneg (h.size _) (h.weight _).le, le_rfl]) (Finset.mem_univ (bar l))
    simp only [ite_true, bar_bar] at this
    exact this
  rw [div_mul_eq_mul_div, div_le_iff₀ (hw0 _)]
  nlinarith [h.nonneg, h.lt_one]

omit [Fintype I] in
theorem message_le (h : Ratio s t σ r x θ) (hw : Cavity s t σ r x w) (l : ι × Bool) : r l.1 ^ 2 / w (bar l) * x (start s t l) ≤ θ * (r l.1 * x (start s t (bar l))) := by
  have := mul_le_mul_of_nonneg_left (transport_le h hw l) (h.size l.1)
  calc _ = r l.1 * (r l.1 / w (bar l) * x (start s t l)) := by ring
    _ ≤ _ := this
    _ = _ := by ring

omit [Fintype I] in
theorem rest_ge (h : Ratio s t σ r x θ) (hw : Cavity s t σ r x w) (l : ι × Bool) : (1 - θ) * (r l.1 * x (start s t (bar l))) ≤ rest s t r x w l := by
  rw [rest]; linarith [message_le h hw l]

omit [Fintype I] in
theorem rest_nonneg (h : Ratio s t σ r x θ) (hw : Cavity s t σ r x w) (l : ι × Bool) : 0 ≤ rest s t r x w l :=
  (mul_nonneg (sub_nonneg.2 h.lt_one.le) (mul_nonneg (h.size _) (h.weight _).le)).trans (rest_ge h hw l)

omit [Fintype I] [DecidableEq ι] in
theorem rest_sum (h : Ratio s t σ r x θ) (hw : Cavity s t σ r x w) (v : I) : ∑ l, (if start s t l = v then rest s t r x w l else 0) ≤ θ * (σ v * x v) := by
  have hw0 := hw.pos h.dominant
  refine (Finset.sum_le_sum fun l _ => ?_).trans (h.bound v)
  split_ifs
  · exact sub_le_self _ (mul_nonneg (div_nonneg (sq_nonneg _) (hw0 _).le) (h.weight _).le)
  · exact le_rfl

omit [Fintype I] in
/-- **One step of the scalar model shrinks by the factor `θ`.** -/
theorem rest_step (h : Ratio s t σ r x θ) (hw : Cavity s t σ r x w) (l : ι × Bool) :
    r l.1 / w (bar l) * ∑ l' ∈ Finset.univ.erase (bar l), (if start s t l' = start s t (bar l) then rest s t r x w l' else 0) ≤ θ * rest s t r x w l := by
  have hw0 := hw.pos h.dominant
  have h1 := Finset.add_sum_erase Finset.univ (fun l' => if start s t l' = start s t (bar l) then r l'.1 ^ 2 / w (bar l') else 0) (Finset.mem_univ (bar l))
  have h2 := Finset.add_sum_erase Finset.univ (fun l' : ι × Bool => if start s t l' = start s t (bar l) then r l'.1 * x (start s t (bar l')) else 0) (Finset.mem_univ (bar l))
  simp only [ite_true] at h1 h2
  have h3 : ∑ l' ∈ Finset.univ.erase (bar l), (if start s t l' = start s t (bar l) then rest s t r x w l' else 0) =
      ∑ l' ∈ Finset.univ.erase (bar l), (if start s t l' = start s t (bar l) then r l'.1 * x (start s t (bar l')) else 0) -
        (∑ l' ∈ Finset.univ.erase (bar l), (if start s t l' = start s t (bar l) then r l'.1 ^ 2 / w (bar l') else 0)) * x (start s t (bar l)) := by
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun l' _ => ?_
    split_ifs with h4
    · rw [rest, h4]
    · ring
  have h4 : w (bar l) = σ (start s t (bar l)) - ∑ l' ∈ Finset.univ.erase (bar l), (if start s t l' = start s t (bar l) then r l'.1 ^ 2 / w (bar l') else 0) := by
    have := hw.eq (bar l); rw [← h1] at this; linarith
  have h5 := h.bound (start s t (bar l))
  rw [← h2, bar_bar] at h5
  change r l.1 * x (start s t l) + _ ≤ _ at h5
  have h6 : ∑ l' ∈ Finset.univ.erase (bar l), (if start s t l' = start s t (bar l) then rest s t r x w l' else 0) ≤ θ * (w (bar l) * x (start s t (bar l))) - r l.1 * x (start s t l) := by
    have h7 := mul_le_mul_of_nonneg_right (cavity_le h hw (bar l)) (h.weight (start s t (bar l))).le
    have h8 : w (bar l) * x (start s t (bar l)) = σ (start s t (bar l)) * x (start s t (bar l)) -
        (∑ l' ∈ Finset.univ.erase (bar l), (if start s t l' = start s t (bar l) then r l'.1 ^ 2 / w (bar l') else 0)) * x (start s t (bar l)) := by
      conv_lhs => rw [h4]
      ring
    rw [h3]; nlinarith [h.lt_one]
  refine (mul_le_mul_of_nonneg_left h6 (div_nonneg (h.size _) (hw0 (bar l)).le)).trans ?_
  have h9 : r l.1 / w (bar l) * (θ * (w (bar l) * x (start s t (bar l))) - r l.1 * x (start s t l)) = θ * (r l.1 * x (start s t (bar l))) - r l.1 ^ 2 / w (bar l) * x (start s t l) := by
    have := (hw0 (bar l)).ne'; field_simp
  have h10 : 0 ≤ r l.1 ^ 2 / w (bar l) * x (start s t l) := mul_nonneg (div_nonneg (sq_nonneg _) (hw0 _).le) (h.weight _).le
  rw [h9, rest]; nlinarith [h.lt_one]

omit [Fintype I] in
/-- The beliefs keep at least the fraction `1 - θ ^ 2` of the diagonal. -/
theorem belief_ge (h : Ratio s t σ r x θ) (hw : Cavity s t σ r x w) (v : I) : (1 - θ ^ 2) * σ v ≤ scalarBelief s t σ r w v := by
  refine le_of_mul_le_mul_right ?_ (h.weight v)
  have h1 : (∑ l, (if start s t l = v then r l.1 ^ 2 / w (bar l) else 0)) * x v ≤ θ * ∑ l : ι × Bool, (if start s t l = v then r l.1 * x (start s t (bar l)) else 0) := by
    rw [Finset.sum_mul, Finset.mul_sum]
    refine Finset.sum_le_sum fun l _ => ?_
    split_ifs with h2
    · rw [← h2]; exact message_le h hw l
    · simp
  have h2 := mul_le_mul_of_nonneg_left (h.bound v) h.nonneg
  rw [scalarBelief, sub_mul]; nlinarith

omit [Fintype I] [DecidableEq ι] in
theorem belief_le (h : Ratio s t σ r x θ) (hw : Cavity s t σ r x w) (v : I) : scalarBelief s t σ r w v ≤ σ v := by
  have hw0 := hw.pos h.dominant
  exact sub_le_self _ (Finset.sum_nonneg fun l _ => by split_ifs; exacts [div_nonneg (sq_nonneg _) (hw0 _).le, le_rfl])

/-! ### Counting words by their length -/

/-- The sum over the ways to go on for `k` steps after `l`, with the value `f` of the last step. -/
def level (s t : ι → I) (τ f : ι × Bool → ℝ) : ℕ → ι × Bool → ℝ
  | 0, l => f l
  | k + 1, l => ∑ l', if l' = bar l then 0 else if start s t l' = start s t (bar l) then τ l' * level s t τ f k l' else 0

omit [Fintype I] in
theorem level_nonneg {τ f : ι × Bool → ℝ} (hτ : ∀ l, 0 ≤ τ l) (hf : ∀ l, 0 ≤ f l) : ∀ k l, 0 ≤ level s t τ f k l
  | 0, l => hf l
  | k + 1, l => Finset.sum_nonneg fun l' _ => by
    split_ifs
    · exact le_rfl
    · exact mul_nonneg (hτ _) (level_nonneg hτ hf k l')
    · exact le_rfl

omit [Fintype I] in
theorem level_sum (τ f : ι × Bool → ℝ) (φ : ℕ → ℕ) (K : ℕ) (l : ι × Bool) :
    ∑ j ∈ Finset.range K, level s t τ f (φ j + 1) l = ∑ l', if l' = bar l then 0 else if start s t l' = start s t (bar l) then τ l' * ∑ j ∈ Finset.range K, level s t τ f (φ j) l' else 0 := by
  simp only [level]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun l' _ => ?_
  split_ifs
  · simp
  · rw [Finset.mul_sum]
  · simp

omit [Fintype I] in
/-- **All long words together** are bounded by the weights `ρ`, if `ρ` is `f` plus what the next steps add. -/
theorem level_tail {τ f ρ : ι × Bool → ℝ} {θ : ℝ} (hτ : ∀ l, 0 ≤ τ l) (hθ : 0 ≤ θ) (hρ : ∀ l, 0 ≤ ρ l)
    (h1 : ∀ l, f l + ∑ l', (if l' = bar l then 0 else if start s t l' = start s t (bar l) then τ l' * ρ l' else 0) = ρ l)
    (h2 : ∀ l, ∑ l', (if l' = bar l then 0 else if start s t l' = start s t (bar l) then τ l' * ρ l' else 0) ≤ θ * ρ l) (K : ℕ) :
    ∀ G l, ∑ j ∈ Finset.range K, level s t τ f (G + j) l ≤ θ ^ G * ρ l
  | 0, l => by
    simp only [zero_add, pow_zero, one_mul]
    induction K generalizing l with
    | zero => simpa using hρ l
    | succ K ih =>
      rw [Finset.sum_range_succ', level_sum τ f (fun j => j) K l, add_comm, ← h1 l]
      refine add_le_add le_rfl (Finset.sum_le_sum fun l' _ => ?_)
      split_ifs
      · exact le_rfl
      · exact mul_le_mul_of_nonneg_left (ih l') (hτ _)
      · exact le_rfl
  | G + 1, l => by
    have e : ∀ j, G + 1 + j = (G + j) + 1 := fun j => by omega
    simp only [e]
    rw [level_sum τ f (fun j => G + j) K l]
    calc _ ≤ ∑ l', θ ^ G * (if l' = bar l then 0 else if start s t l' = start s t (bar l) then τ l' * ρ l' else 0) := Finset.sum_le_sum fun l' _ => by
          split_ifs
          · simp
          · calc _ ≤ τ l' * (θ ^ G * ρ l') := mul_le_mul_of_nonneg_left (level_tail hτ hθ hρ h1 h2 K G l') (hτ _)
              _ = _ := by ring
          · simp
      _ ≤ θ ^ G * (θ * ρ l) := by rw [← Finset.mul_sum]; exact mul_le_mul_of_nonneg_left (h2 l) (pow_nonneg hθ G)
      _ = _ := by ring

omit [DecidableEq ι] [Fintype ι] in
theorem step_entry (hτ : ∀ l : ι × Bool, 0 ≤ r l.1 / w l) (l : ι × Bool) (P : Matrix I I ℂ) (a u : I) :
    ‖(scalarStep s t r w l * P) a u‖ = if start s t l = a then r l.1 / w l * ‖P (start s t (bar l)) u‖ else 0 := by
  rw [Matrix.mul_apply, Finset.sum_eq_single (start s t (bar l)) (fun j _ hj => by simp [scalarStep, hj]) (by simp), norm_mul]
  split_ifs with h
  · have e : scalarStep s t r w l a (start s t (bar l)) = ((r l.1 / w l : ℝ) : ℂ) := ite_eq_left ⟨h.symm, rfl⟩
    rw [e, Complex.norm_real, Real.norm_of_nonneg (hτ l)]
  · have e : scalarStep s t r w l a (start s t (bar l)) = 0 := ite_eq_right fun h1 => h h1.1.symm
    rw [e, norm_zero, zero_mul]

open Classical in
/-- The words of length `k` after `l` that end at `u`. -/
theorem words_le_level (hτ : ∀ l : ι × Bool, 0 ≤ r l.1 / w l) {c : I → ℝ} (hc : ∀ v, 0 ≤ c v) (u : I) : ∀ (k : ℕ) (l : ι × Bool),
    ∑ f : Fin k → ι × Bool, (if FreeGroup.IsReduced (l :: List.ofFn f) then ‖((List.ofFn f).map (scalarStep s t r w)).prod (start s t (bar l)) u‖ else 0) * c u ≤
      level s t (fun l => r l.1 / w l) (fun l => c (start s t (bar l))) k l
  | 0, l => by
    rw [level, Fintype.sum_unique]
    simp only [List.ofFn_zero, FreeGroup.IsReduced.singleton, ite_true, List.map_nil, List.prod_nil, Matrix.one_apply]
    split_ifs with h
    · rw [h]; simp
    · simpa using hc _
  | k + 1, l => by
    rw [← (Fin.consEquiv fun _ : Fin (k + 1) => ι × Bool).sum_comp, Fintype.sum_prod_type, level]
    refine Finset.sum_le_sum fun l' _ => ?_
    have e1 : ∀ f : Fin k → ι × Bool, List.ofFn ((Fin.consEquiv fun _ : Fin (k + 1) => ι × Bool) (l', f)) = l' :: List.ofFn f := fun f => by
      rw [List.ofFn_succ]; simp [Fin.consEquiv]
    simp only [e1, List.map_cons, List.prod_cons, step_entry hτ]
    have e2 : ∀ f : Fin k → ι × Bool, FreeGroup.IsReduced (l :: l' :: List.ofFn f) ↔ FreeGroup.IsReduced (l' :: List.ofFn f) ∧ l' ≠ bar l := fun f => by rw [reduced_cons]; simp
    by_cases h1 : l' = bar l
    · rw [ite_eq_left h1]
      refine le_of_eq (Finset.sum_eq_zero fun f _ => ?_)
      rw [ite_eq_right fun h => ((e2 f).1 h).2 h1, zero_mul]
    rw [ite_eq_right h1]
    split_ifs with h2
    · refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left (words_le_level hτ hc u k l') (hτ l'))
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun f _ => ?_
      by_cases h3 : FreeGroup.IsReduced (l' :: List.ofFn f)
      · rw [ite_eq_left ((e2 f).2 ⟨h3, h1⟩), ite_eq_left h3]; ring
      · rw [ite_eq_right fun h => h3 ((e2 f).1 h).1, ite_eq_right h3]; ring
    · refine le_of_eq (Finset.sum_eq_zero fun f _ => ?_)
      simp

/-- The words of at least `g` letters from `v` to `v`. -/
noncomputable def long (s t : ι → I) (r : ι → ℝ) (w : ι × Bool → ℝ) (g : ℕ) (v : I) (W : List (ι × Bool)) : ℝ := if W.length < g then 0 else ‖along (scalarStep s t r w) W v v‖

/-- **The long closed words of the scalar model.** -/
theorem long_sum (h : Ratio s t σ r x θ) (hw : Cavity s t σ r x w) (G : ℕ) (v : I) :
    Summable (long s t r w (G + 1) v) ∧ (∑' W, long s t r w (G + 1) v W) / scalarBelief s t σ r w v ≤ θ ^ (G + 1) / ((1 - θ) * σ v) := by
  classical
  have hD := h.dominant
  have hw0 := hw.pos hD
  have hb0 : ∀ v, 0 < scalarBelief s t σ r w v := hw.belief
  have hτ : ∀ l : ι × Bool, 0 ≤ r l.1 / w l := fun l => div_nonneg (h.size _) (hw0 l).le
  have hF0 : ∀ W, 0 ≤ long s t r w (G + 1) v W := fun W => by unfold long; split_ifs; exacts [le_rfl, norm_nonneg _]
  have hs : Summable (long s t r w (G + 1) v) := Summable.of_nonneg_of_le hF0 (fun W => by unfold long; split_ifs; exacts [norm_nonneg _, le_rfl]) ((contracting_scalar hD hw).summing v v)
  refine ⟨hs, ?_⟩
  obtain ⟨ρ, hρ0, hback, hall⟩ := exists_end_weights hD hw
  obtain ⟨c, hc⟩ : ∃ c : I → ℝ, c = fun v => x v - ∑ l, (if start s t l = v then r l.1 / w l * ρ l else 0) := ⟨_, rfl⟩
  have hcb : ∀ v, scalarBelief s t σ r w v * c v = σ v * x v - ∑ l : ι × Bool, (if start s t l = v then r l.1 * x (start s t (bar l)) else 0) := fun v => by
    rw [hc]; simp only []; rw [mul_sub, hall]; ring
  have hcb' : ∀ v, (1 - θ) * (σ v * x v) ≤ scalarBelief s t σ r w v * c v := fun v => by rw [hcb]; linarith [h.bound v]
  have hcx : ∀ v, (1 - θ) * x v ≤ c v := fun v => by
    refine le_of_mul_le_mul_left ?_ (hb0 v)
    refine le_trans ?_ (hcb' v)
    have := mul_le_mul_of_nonneg_right (belief_le h hw v) (mul_nonneg (sub_nonneg.2 h.lt_one.le) (h.weight v).le)
    linarith
  have hc0 : ∀ v, 0 < c v := fun v => (mul_pos (sub_pos.2 h.lt_one) (h.weight v)).trans_le (hcx v)
  have hnext : ∀ l, c (start s t (bar l)) + ∑ l', (if l' = bar l then 0 else if start s t l' = start s t (bar l) then r l'.1 / w l' * ρ l' else 0) = ρ l := fun l => by
    have h3 := Finset.add_sum_erase Finset.univ (fun l' => if start s t l' = start s t (bar l) then r l'.1 / w l' * ρ l' else 0) (Finset.mem_univ (bar l))
    simp only [ite_true] at h3
    have h4 : ∑ l', (if l' = bar l then 0 else if start s t l' = start s t (bar l) then r l'.1 / w l' * ρ l' else 0) =
        ∑ l' ∈ Finset.univ.erase (bar l), if start s t l' = start s t (bar l) then r l'.1 / w l' * ρ l' else 0 := by
      rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ (bar l))]
      simp only [ite_true, zero_add]
      exact Finset.sum_congr rfl fun l' hl' => ite_eq_right (Finset.ne_of_mem_erase hl')
    have h5 := hback l
    change ρ l + r (bar l).1 / w (bar l) * ρ (bar l) = _ at h5
    rw [h4, hc]; simp only []; rw [← h3]; linarith
  have hρx : ∀ l, ρ l ≤ x (start s t (bar l)) := fun l => by
    rw [← hback l]; exact le_add_of_nonneg_right (mul_nonneg (hτ (bar l)) (hρ0 _).le)
  have htail := fun K => level_tail (s := s) (t := t) (f := fun l => c (start s t (bar l))) hτ h.nonneg (fun l => (hρ0 l).le) hnext (fun l => by
    have h3 := hnext l
    have h4 := hcx (start s t (bar l))
    have h5 := mul_le_mul_of_nonneg_left (hρx l) (sub_nonneg.2 h.lt_one.le)
    linarith) K
  have hfirst : ∑ l, (if start s t l = v then r l.1 / w l * ρ l else 0) ≤ θ * x v := by
    have := hcx v; rw [hc] at this; simp only [] at this; linarith
  -- the words of one length
  obtain ⟨a, ha⟩ : ∃ a : ℕ → ℝ, a = fun k => ∑ f : Fin k → ι × Bool, long s t r w (G + 1) v (List.ofFn f) := ⟨_, rfl⟩
  have ha0 : ∀ k, 0 ≤ a k := fun k => by rw [ha]; exact Finset.sum_nonneg fun f _ => hF0 _
  have hsum : ∑' W, long s t r w (G + 1) v W = ∑' k, a k := by
    have e : ∑' W, long s t r w (G + 1) v W = ∑' y : Σ k, Fin k → ι × Bool, long s t r w (G + 1) v (List.ofFn y.2) := by
      rw [← List.equivSigmaTuple.symm.tsum_eq]; simp [List.equivSigmaTuple]
    have hs' : Summable fun y : Σ k, Fin k → ι × Bool => long s t r w (G + 1) v (List.ofFn y.2) := by
      have := List.equivSigmaTuple.symm.summable_iff.2 hs
      exact this.congr fun y => by simp [List.equivSigmaTuple]
    rw [e, hs'.tsum_sigma, ha]; simp only [tsum_fintype]
  have hlow : ∀ k ∈ Finset.range (G + 1), a k = 0 := fun k hk => by
    rw [ha]; refine Finset.sum_eq_zero fun f _ => ?_
    rw [long, ite_eq_left (by simpa using hk)]
  have hhigh : ∀ k, a (k + 1) * c v ≤ ∑ l, (if start s t l = v then r l.1 / w l * level s t (fun l => r l.1 / w l) (fun l => c (start s t (bar l))) k l else 0) := fun k => by
    rw [ha]; simp only []
    rw [← (Fin.consEquiv fun _ : Fin (k + 1) => ι × Bool).sum_comp, Fintype.sum_prod_type, Finset.sum_mul]
    refine Finset.sum_le_sum fun l _ => ?_
    have e1 : ∀ f : Fin k → ι × Bool, List.ofFn ((Fin.consEquiv fun _ : Fin (k + 1) => ι × Bool) (l, f)) = l :: List.ofFn f := fun f => by
      rw [List.ofFn_succ]; simp [Fin.consEquiv]
    simp only [e1]
    have e2 : ∀ f : Fin k → ι × Bool, long s t r w (G + 1) v (l :: List.ofFn f) ≤
        if start s t l = v then r l.1 / w l * (if FreeGroup.IsReduced (l :: List.ofFn f) then ‖((List.ofFn f).map (scalarStep s t r w)).prod (start s t (bar l)) v‖ else 0) else 0 := fun f => by
      have e3 : ‖along (scalarStep s t r w) (l :: List.ofFn f) v v‖ =
          if start s t l = v then r l.1 / w l * (if FreeGroup.IsReduced (l :: List.ofFn f) then ‖((List.ofFn f).map (scalarStep s t r w)).prod (start s t (bar l)) v‖ else 0) else 0 := by
        by_cases h3 : FreeGroup.IsReduced (l :: List.ofFn f)
        · rw [along, ite_eq_left h3, ite_eq_left h3, List.map_cons, List.prod_cons, step_entry hτ]
        · rw [along, ite_eq_right h3, ite_eq_right h3]; simp
      rw [← e3]; unfold long; split_ifs; exacts [norm_nonneg _, le_rfl]
    refine (mul_le_mul_of_nonneg_right (Finset.sum_le_sum fun f _ => e2 f) (hc0 v).le).trans ?_
    split_ifs with h3
    · rw [← Finset.mul_sum, mul_assoc, Finset.sum_mul]
      exact mul_le_mul_of_nonneg_left (words_le_level hτ (fun v => (hc0 v).le) v k l) (hτ l)
    · simp
  have hpart : ∀ n, ∑ k ∈ Finset.range n, a k ≤ θ ^ (G + 1) * x v / c v := fun n => by
    rw [le_div_iff₀ (hc0 v)]
    have h3 : ∑ k ∈ Finset.range n, a k ≤ ∑ j ∈ Finset.range n, a (G + 1 + j) := by
      refine (Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono (Nat.le_add_left n (G + 1))) fun k _ _ => ha0 k).trans (le_of_eq ?_)
      rw [Finset.sum_range_add, Finset.sum_eq_zero hlow, zero_add]
    refine (mul_le_mul_of_nonneg_right h3 (hc0 v).le).trans ?_
    have e : ∀ j, G + 1 + j = (G + j) + 1 := fun j => by omega
    simp only [e]
    rw [Finset.sum_mul]
    refine (Finset.sum_le_sum fun j _ => hhigh (G + j)).trans ?_
    rw [Finset.sum_comm]
    calc _ ≤ ∑ l, θ ^ G * (if start s t l = v then r l.1 / w l * ρ l else 0) := Finset.sum_le_sum fun l _ => by
          split_ifs
          · rw [← Finset.mul_sum]
            calc _ ≤ r l.1 / w l * (θ ^ G * ρ l) := mul_le_mul_of_nonneg_left (htail n G l) (hτ l)
              _ = _ := by ring
          · simp
      _ ≤ θ ^ G * (θ * x v) := by rw [← Finset.mul_sum]; exact mul_le_mul_of_nonneg_left hfirst (pow_nonneg h.nonneg G)
      _ = _ := by ring
  have hT : ∑' W, long s t r w (G + 1) v W ≤ θ ^ (G + 1) * x v / c v := by rw [hsum]; exact Real.tsum_le_of_sum_range_le ha0 hpart
  refine (div_le_div_of_nonneg_right hT (hb0 v).le).trans ?_
  rw [div_div, div_le_div_iff₀ (mul_pos (hc0 v) (hb0 v)) (mul_pos (sub_pos.2 h.lt_one) (h.diag v))]
  have h3 := mul_le_mul_of_nonneg_left (hcb' v) (pow_nonneg h.nonneg (G + 1))
  linarith

end Scalar

/-! ### Norms of matrices -/

section Norms

variable {n k : Type*} [Fintype n] [DecidableEq n] [Fintype k] [DecidableEq k]

omit [DecidableEq k] in
theorem opNorm_le {A : Matrix k n ℂ} {c : ℝ} (hc : 0 ≤ c) (h : ∀ z : n → ℂ, ‖WithLp.toLp 2 (A *ᵥ z)‖ ≤ c * ‖WithLp.toLp 2 z‖) : ‖A‖ ≤ c := by
  rw [l2_opNorm_def]
  exact ContinuousLinearMap.opNorm_le_bound _ hc fun z => h z.ofLp

theorem inv_norm_le {X : Matrix n n ℂ} (hX : X.PosDef) {c : ℝ} (hc : 0 < c) (h : (c : ℂ) • 1 ≤ X) : ‖X⁻¹‖ ≤ 1 / c :=
  opNorm_le (by positivity) fun z => (inv_mulVec_le hX hc (le_iff.1 h) z).trans (le_of_eq (by ring))

theorem one_norm_le : ‖(1 : Matrix n n ℂ)‖ ≤ 1 := opNorm_le zero_le_one fun z => by rw [one_mulVec, one_mul]

/-- How much a message changes with the precision it is computed from. -/
theorem conj_diff {X Y : Matrix n n ℂ} (hX : X.PosDef) (hY : Y.PosDef) {A : Matrix k n ℂ} {a c : ℝ} (hc : 0 < c) (hXc : (c : ℂ) • 1 ≤ X) (hYc : (c : ℂ) • 1 ≤ Y) (hA : ‖A‖ ≤ a) :
    ‖A * X⁻¹ * Aᴴ - A * Y⁻¹ * Aᴴ‖ ≤ (a / c) ^ 2 * ‖Y - X‖ := by
  have ha : 0 ≤ a := (norm_nonneg A).trans hA
  have e : A * X⁻¹ * Aᴴ - A * Y⁻¹ * Aᴴ = A * Y⁻¹ * (Y - X) * (X⁻¹ * Aᴴ) := by
    rw [← Matrix.sub_mul, ← Matrix.mul_sub, VectorLoop.inv_sub_inv hX hY]; simp only [Matrix.mul_assoc]
  have h1 : ‖A * Y⁻¹‖ ≤ a / c := (l2_opNorm_mul _ _).trans ((mul_le_mul hA (inv_norm_le hY hc hYc) (norm_nonneg _) ha).trans (le_of_eq (by ring)))
  have h2 : ‖X⁻¹ * Aᴴ‖ ≤ a / c := (l2_opNorm_mul _ _).trans
    ((mul_le_mul (inv_norm_le hX hc hXc) ((l2_opNorm_conjTranspose A).le.trans hA) (norm_nonneg _) (by positivity)).trans (le_of_eq (by ring)))
  rw [e]
  calc _ ≤ ‖A * Y⁻¹‖ * ‖Y - X‖ * ‖X⁻¹ * Aᴴ‖ := (l2_opNorm_mul _ _).trans (mul_le_mul_of_nonneg_right (l2_opNorm_mul _ _) (norm_nonneg _))
    _ ≤ a / c * ‖Y - X‖ * (a / c) := mul_le_mul (mul_le_mul_of_nonneg_right h1 (norm_nonneg _)) h2 (norm_nonneg _) (by positivity)
    _ = _ := by ring

theorem inv_diff {X Y : Matrix n n ℂ} (hX : X.PosDef) (hY : Y.PosDef) {c : ℝ} (hc : 0 < c) (hXc : (c : ℂ) • 1 ≤ X) (hYc : (c : ℂ) • 1 ≤ Y) : ‖X⁻¹ - Y⁻¹‖ ≤ ‖Y - X‖ / c ^ 2 := by
  have h1 := conj_diff hX hY hc hXc hYc (one_norm_le (n := n))
  simp only [conjTranspose_one, Matrix.one_mul, Matrix.mul_one] at h1
  exact h1.trans (le_of_eq (by ring))

end Norms

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I}
  {S : ∀ v, Matrix (m v) (m v) ℂ} {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {σ : I → ℝ} {r : ι → ℝ} {x : I → ℝ} {θ : ℝ} {w : ι × Bool → ℝ}

omit [Fintype I] [DecidableEq ι] in
/-- All messages below those of the scalar model leave at least its belief. -/
theorem scalar_belief_le (hS : ∀ v, ((σ v : ℂ) • 1 : Matrix (m v) (m v) ℂ) ≤ S v) {y : Messages m s t} (hy : y ≤ scalarMessages m s t r w) (v : I) :
    ((scalarBelief s t σ r w v : ℂ) • 1 : Matrix (m v) (m v) ℂ) ≤ S v - load y v := by
  have h1 := load_nonneg (sub_nonneg.2 hy) v
  rw [load_sub, Pi.sub_apply, load_scalar] at h1
  rw [scalarBelief, Complex.ofReal_sub, sub_smul]
  exact sub_le_sub (hS v) (sub_nonneg.1 h1)

/-! ### The error of the covariances -/

/-- One block of a matrix on all variables. -/
def block (P : Matrix (Σ v, m v) (Σ v, m v) ℂ) (v u : I) : Matrix (m v) (m u) ℂ := fun i j => P ⟨v, i⟩ ⟨u, j⟩

theorem block_place {a b : I} (T : Matrix (m a) (m b) ℂ) (P : Matrix (Σ v, m v) (Σ v, m v) ℂ) (u : I) : block ((inc a * T * (inc b)ᴴ : Matrix (Σ v, m v) (Σ v, m v) ℂ) * P) a u = T * block P b u := by
  ext i j; rw [block, place_mul, dite_eq_left rfl]; rfl

omit [∀ v, DecidableEq (m v)] in
theorem block_diag (P : Matrix (Σ v, m v) (Σ v, m v) ℂ) (D : ∀ v, Matrix (m v) (m v) ℂ) (v u : I) : block (P * blockDiagonal' D) v u = block P v u * D u := by
  ext i j
  rw [block, Matrix.mul_apply, Fintype.sum_sigma, Finset.sum_eq_single u (fun a _ ha => Finset.sum_eq_zero fun k _ => by rw [blockDiagonal'_apply_ne _ _ _ ha, mul_zero]) (by simp)]
  simp only [blockDiagonal'_apply_eq]; rfl

omit [Fintype ι] [DecidableEq ι] in
/-- The norm of a block of a word is bounded by the same word of the scalar model. -/
theorem word_norm (T : ι × Bool → Matrix (Σ v, m v) (Σ v, m v) ℂ) (hτ : ∀ l : ι × Bool, 0 ≤ r l.1 / w l)
    (h : ∀ (l : ι × Bool) (P : Matrix (Σ v, m v) (Σ v, m v) ℂ) (v u : I), ‖block (T l * P) v u‖ ≤ if start s t l = v then r l.1 / w l * ‖block P (start s t (bar l)) u‖ else 0) :
    ∀ (W : List (ι × Bool)) (v u : I), ‖block (W.map T).prod v u‖ ≤ ‖(W.map (scalarStep s t r w)).prod v u‖
  | [], v, u => by
    simp only [List.map_nil, List.prod_nil]
    by_cases hv : v = u
    · subst hv
      have e : block (1 : Matrix (Σ v, m v) (Σ v, m v) ℂ) v v = 1 := by ext i j; simp [block, Matrix.one_apply]
      rw [e, Matrix.one_apply_eq, (norm_one : ‖(1 : ℂ)‖ = 1)]; exact one_norm_le
    · have e : block (1 : Matrix (Σ v, m v) (Σ v, m v) ℂ) v u = 0 := by ext i j; exact Matrix.one_apply_ne fun h => hv (congrArg Sigma.fst h)
      rw [e, norm_zero]; exact norm_nonneg _
  | l :: W, v, u => by
    rw [List.map_cons, List.prod_cons, List.map_cons, List.prod_cons, step_entry hτ]
    refine (h l _ v u).trans ?_
    split_ifs
    · exact mul_le_mul_of_nonneg_left (word_norm T hτ h W _ u) (hτ l)
    · exact le_rfl

omit [DecidableEq ι] in
/-- The norm of a step is at most the norm of the coupling divided by a lower bound of the cavity precision where the step starts. -/
theorem step_block {V : ∀ i, Matrix (m (t i)) (m (t i)) ℂ} {V' : ∀ i, Matrix (m (s i)) (m (s i)) ℂ} {B : ∀ v, Matrix (m v) (m v) ℂ} (hf : GraphFixed S s t R V V' B) (hR : ∀ i, ‖R i‖ ≤ r i) (hw0 : ∀ l, 0 < w l)
    (hV : ∀ i, (w (i, false) : ℂ) • 1 ≤ V i) (hV' : ∀ i, (w (i, true) : ℂ) • 1 ≤ V' i) (l : ι × Bool) (P : Matrix (Σ v, m v) (Σ v, m v) ℂ) (a u : I) :
    ‖block (steps s t R V V' B l * P) a u‖ ≤ if start s t l = a then r l.1 / w l * ‖block P (start s t (bar l)) u‖ else 0 := by
  have key : ∀ {a b : I} {X : Matrix (m a) (m a) ℂ} {A : Matrix (m a) (m b) ℂ} {c q : ℝ} (P : Matrix (Σ v, m v) (Σ v, m v) ℂ) (u : I), X.PosDef → 0 < c → (c : ℂ) • 1 ≤ X → ‖A‖ ≤ q →
      ‖block ((inc a * (-(X⁻¹ * A)) * (inc b)ᴴ : Matrix (Σ v, m v) (Σ v, m v) ℂ) * P) a u‖ ≤ q / c * ‖block P b u‖ := fun {a b X A c q} P u hX hc hXc hA => by
    rw [block_place]
    refine (l2_opNorm_mul _ _).trans (mul_le_mul_of_nonneg_right ?_ (norm_nonneg _))
    rw [norm_neg]
    exact (l2_opNorm_mul _ _).trans ((mul_le_mul (inv_norm_le hX hc hXc) hA (norm_nonneg _) (by positivity)).trans (le_of_eq (by ring)))
  split_ifs with ha
  · subst ha
    obtain ⟨i, b⟩ := l
    cases b
    · rw [step_against hf.pos hf.posV]
      exact key P u (hf.posV i) (hw0 (i, false)) (hV i) ((l2_opNorm_conjTranspose (R i)).le.trans (hR i))
    · rw [step_along hf.pos hf.posV']
      exact key P u (hf.posV' i) (hw0 (i, true)) (hV' i) (hR i)
  · have e : block (steps s t R V V' B l * P) a u = 0 := by
      ext i j
      rw [block, Matrix.mul_apply]
      refine Finset.sum_eq_zero fun k _ => ?_
      have : steps s t R V V' B l ⟨a, i⟩ k = 0 := by by_contra h6; exact ha (step_ne hf.pos hf.posV hf.posV' h6).1.symm
      rw [this, zero_mul]
    rw [e, norm_zero]

/-- **How wrong the covariances are.** At a fixed point below the scalar model, if no nonempty reduced walk from `v` to `v` has less than `G + 1` steps. -/
theorem covariance_error (h : Ratio s t σ r x θ) (hw : Cavity s t σ r x w) (hS : ∀ v, ((σ v : ℂ) • 1 : Matrix (m v) (m v) ℂ) ≤ S v) (hR : ∀ i, ‖R i‖ ≤ r i) {z : Messages m s t}
    (hz : z ≤ scalarMessages m s t r w) (hf : GraphFixed S s t R (atEnd S z) (atStart S z) (S - load z)) (hsum : Summing (steps s t R (atEnd S z) (atStart S z) (S - load z))) (v : I) (G : ℕ)
    (hG : ∀ W, FreeGroup.IsReduced W → Walk s t v W v → W ≠ [] → G + 1 ≤ W.length) :
    ‖block (whole s t S R)⁻¹ v v - (S v - load z v)⁻¹‖ ≤ θ ^ (G + 1) / ((1 - θ) * σ v) := by
  have hw0 := hw.pos h.dominant
  have hb0 : 0 < scalarBelief s t σ r w v := hw.belief v
  have hτ : ∀ l : ι × Bool, 0 ≤ r l.1 / w l := fun l => div_nonneg (h.size _) (hw0 l).le
  obtain ⟨T, hT⟩ : ∃ T, T = steps s t R (atEnd S z) (atStart S z) (S - load z) := ⟨_, rfl⟩
  have hstep : ∀ (l : ι × Bool) (P : Matrix (Σ v, m v) (Σ v, m v) ℂ) (a u : I), ‖block (T l * P) a u‖ ≤ if start s t l = a then r l.1 / w l * ‖block P (start s t (bar l)) u‖ else 0 := by
    rw [hT]
    exact step_block hf hR hw0 (fun i => (scalar_le hw hS i).2.trans (cavity_anti hz i).2) fun i => (scalar_le hw hS i).1.trans (cavity_anti hz i).1
  -- the error, word by word
  obtain ⟨E, hE⟩ : ∃ E : List (ι × Bool) → Matrix (m v) (m v) ℂ, E = fun W => if W = [] then 0 else block (along T W * blockDiagonal' fun v => (S v - load z v)⁻¹) v v := ⟨_, rfl⟩
  have hEn : ∀ W, ‖E W‖ ≤ long s t r w (G + 1) v W * (1 / scalarBelief s t σ r w v) := fun W => by
    have h0 : 0 ≤ long s t r w (G + 1) v W * (1 / scalarBelief s t σ r w v) := mul_nonneg (by unfold long; split_ifs; exacts [le_rfl, norm_nonneg _]) (by positivity)
    rw [hE]; simp only []
    split_ifs with h1
    · rw [norm_zero]; exact h0
    by_cases h2 : FreeGroup.IsReduced W
    swap
    · have e : block (along T W * blockDiagonal' fun v => (S v - load z v)⁻¹) v v = 0 := by rw [along, ite_eq_right h2, Matrix.zero_mul]; rfl
      rw [e, norm_zero]; exact h0
    rw [block_diag]
    by_cases h3 : W.length < G + 1
    · have e : block (along T W) v v = 0 := by
        ext i j
        by_contra h4
        rw [along, ite_eq_left h2, hT] at h4
        exact absurd (hG W h2 (walk_of_ne_zero hf W _ _ h4) h1) (not_le.2 h3)
      rw [e, Matrix.zero_mul, norm_zero]; exact h0
    · rw [long, ite_eq_right h3, along, along, ite_eq_left h2, ite_eq_left h2]
      exact (l2_opNorm_mul _ _).trans (mul_le_mul (word_norm T hτ hstep W v v) (inv_norm_le (hf.pos v) hb0 (scalar_belief_le hS hz v)) (norm_nonneg _) (norm_nonneg _))
  obtain ⟨hls, hlb⟩ := long_sum h hw G v
  have hEs : Summable E := Summable.of_norm_bounded (hls.mul_right _) hEn
  have e : block (whole s t S R)⁻¹ v v - (S v - load z v)⁻¹ = ∑' W, E W := by
    ext i j
    have h1 : HasSum (fun W => E W i j) ((∑' W, E W) i j) := Pi.hasSum.1 (Pi.hasSum.1 hEs.hasSum i) j
    rw [← h1.tsum_eq]
    refine (graph_error hf hsum v i j).trans (tsum_congr fun W => ?_)
    rw [hE, hT]; simp only []
    split_ifs
    · rfl
    · rfl
  rw [e]
  refine (tsum_of_norm_bounded (hls.mul_right _).hasSum hEn).trans ?_
  rw [tsum_mul_right, mul_one_div]; exact hlb

/-! ### The speed of the precisions -/

/-- The message for the precision that arrives where the step `l` starts. -/
def messageM (δ : Messages m s t) : ∀ l : ι × Bool, Matrix (m (start s t l)) (m (start s t l)) ℂ
  | (i, true) => δ.1 i
  | (i, false) => δ.2 i

omit [Fintype I] [∀ v, DecidableEq (m v)] [DecidableEq ι] [∀ v, Fintype (m v)] in
theorem load_steps (δ : Messages m s t) (v : I) : load δ v = ∑ l : ι × Bool, (Pi.single (start s t l) (messageM δ l) : ∀ v, Matrix (m v) (m v) ℂ) v := by
  rw [load_eq, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Fintype.sum_bool]; rfl

omit [Fintype I] [Fintype ι] [DecidableEq ι] in
theorem single_norm (δ : Messages m s t) (l : ι × Bool) (v : I) : ‖(Pi.single (start s t l) (messageM δ l) : ∀ v, Matrix (m v) (m v) ℂ) v‖ ≤ if start s t l = v then ‖messageM δ l‖ else 0 := by
  split_ifs with h
  · subst h; rw [Pi.single_eq_same]
  · rw [Pi.single_eq_of_ne (Ne.symm h), norm_zero]

omit [Fintype I] [DecidableEq ι] in
theorem load_norm (δ : Messages m s t) (v : I) : ‖load δ v‖ ≤ ∑ l, if start s t l = v then ‖messageM δ l‖ else 0 := by
  rw [load_steps]; exact (norm_sum_le _ _).trans (Finset.sum_le_sum fun l _ => single_norm δ l v)

omit [Fintype I] in
theorem others_norm (δ : Messages m s t) (l : ι × Bool) : ‖load δ (start s t l) - messageM δ l‖ ≤ ∑ l' ∈ Finset.univ.erase l, if start s t l' = start s t l then ‖messageM δ l'‖ else 0 := by
  have e : load δ (start s t l) - messageM δ l = ∑ l' ∈ Finset.univ.erase l, (Pi.single (start s t l') (messageM δ l') : ∀ v, Matrix (m v) (m v) ℂ) (start s t l) := by
    rw [load_steps, ← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ l), Pi.single_eq_same, add_sub_cancel_left]
  rw [e]; exact (norm_sum_le _ _).trans (Finset.sum_le_sum fun l' _ => single_norm δ l' _)

omit [Fintype I] [DecidableEq ι] in
/-- One step for the difference of two sets of messages. -/
theorem precision_step (h : Ratio s t σ r x θ) (hw : Cavity s t σ r x w) (hS : ∀ v, ((σ v : ℂ) • 1 : Matrix (m v) (m v) ℂ) ≤ S v) (hR : ∀ i, ‖R i‖ ≤ r i) {y z : Messages m s t}
    (hy0 : 0 ≤ y) (hz0 : 0 ≤ z) (hy : y ≤ scalarMessages m s t r w) (hz : z ≤ scalarMessages m s t r w) (l : ι × Bool) :
    ‖messageM (next S R z - next S R y) l‖ ≤ (r l.1 / w (bar l)) ^ 2 * ‖load (z - y) (start s t (bar l)) - messageM (z - y) (bar l)‖ := by
  have hw0 := hw.pos h.dominant
  have hU := upper_scalar h.dominant hw hS hR
  have hcy := cavity_pos hy0 (belief_pos hU.pos hy)
  have hcz := cavity_pos hz0 (belief_pos hU.pos hz)
  obtain ⟨i, b⟩ := l
  cases b
  · have h1 := conj_diff (hcz i).1 (hcy i).1 (hw0 (i, true)) ((scalar_le hw hS i).1.trans (cavity_anti hz i).1) ((scalar_le hw hS i).1.trans (cavity_anti hy i).1)
      ((l2_opNorm_conjTranspose (R i)).le.trans (hR i))
    rw [conjTranspose_conjTranspose] at h1
    have e : atStart S y i - atStart S z i = load (z - y) (s i) - (z - y).1 i := by rw [load_sub]; simp only [atStart, Pi.sub_apply, Prod.fst_sub]; abel
    rw [e] at h1; exact h1
  · have h1 := conj_diff (hcz i).2 (hcy i).2 (hw0 (i, false)) ((scalar_le hw hS i).2.trans (cavity_anti hz i).2) ((scalar_le hw hS i).2.trans (cavity_anti hy i).2) (hR i)
    have e : atEnd S y i - atEnd S z i = load (z - y) (t i) - (z - y).2 i := by rw [load_sub]; simp only [atEnd, Pi.sub_apply, Prod.snd_sub]; abel
    rw [e] at h1; exact h1

omit [Fintype I] in
/-- **The precisions converge with the factor `θ ^ 2` in each step.** -/
theorem precision_speed (h : Ratio s t σ r x θ) (hw : Cavity s t σ r x w) (hS : ∀ v, ((σ v : ℂ) • 1 : Matrix (m v) (m v) ℂ) ≤ S v) (hR : ∀ i, ‖R i‖ ≤ r i) {z : Messages m s t}
    (hz0 : 0 ≤ z) (hz : z ≤ scalarMessages m s t r w) (hfix : next S R z = z) (k : ℕ) (v : I) : ‖load z v - load ((next S R)^[k] 0) v‖ ≤ θ ^ (2 * k + 2) / (1 - θ) * σ v := by
  have hw0 := hw.pos h.dominant
  have hU := upper_scalar h.dominant hw hS hR
  have h1θ : 0 < 1 - θ := sub_pos.2 h.lt_one
  have hb := iterate_bounds hU
  have hmain : ∀ k l, ‖messageM (z - (next S R)^[k] 0) l‖ * x (start s t l) ≤ θ ^ (2 * k) * (θ / (1 - θ)) * rest s t r x w l := fun k => by
    induction k with
    | zero =>
      intro l
      have h1 : ‖messageM z l‖ ≤ r l.1 ^ 2 / w (bar l) := by
        have hcz := cavity_pos hz0 (belief_pos hU.pos hz)
        have key : ∀ {a b : I} {X : Matrix (m b) (m b) ℂ} {A : Matrix (m a) (m b) ℂ} {c : ℝ}, X.PosDef → 0 < c → (c : ℂ) • 1 ≤ X → ‖A‖ ≤ r l.1 → ‖A * X⁻¹ * Aᴴ‖ ≤ r l.1 ^ 2 / c :=
          fun {a b X A c} hX hc hXc hA => by
            calc _ ≤ ‖A‖ * ‖X⁻¹‖ * ‖Aᴴ‖ := (l2_opNorm_mul _ _).trans (mul_le_mul_of_nonneg_right (l2_opNorm_mul _ _) (norm_nonneg _))
              _ ≤ r l.1 * (1 / c) * r l.1 := mul_le_mul (mul_le_mul hA (inv_norm_le hX hc hXc) (norm_nonneg _) (h.size _)) ((l2_opNorm_conjTranspose A).le.trans hA) (norm_nonneg _)
                  (mul_nonneg (h.size _) (by positivity))
              _ = _ := by ring
        obtain ⟨i, b⟩ := l
        cases b
        · have h2 : (R i)ᴴ * (atStart S z i)⁻¹ * R i = z.2 i := congrFun (congrArg Prod.snd hfix) i
          have h3 := key (hcz i).1 (hw0 (i, true)) ((scalar_le hw hS i).1.trans (cavity_anti hz i).1) ((l2_opNorm_conjTranspose (R i)).le.trans (hR i))
          rw [conjTranspose_conjTranspose, h2] at h3
          exact h3
        · have h2 : R i * (atEnd S z i)⁻¹ * (R i)ᴴ = z.1 i := congrFun (congrArg Prod.fst hfix) i
          have h3 := key (hcz i).2 (hw0 (i, false)) ((scalar_le hw hS i).2.trans (cavity_anti hz i).2) (hR i)
          rw [h2] at h3
          exact h3
      have h2 := (mul_le_mul_of_nonneg_right h1 (h.weight (start s t l)).le).trans (message_le h hw l)
      rw [Function.iterate_zero_apply, sub_zero, mul_zero, pow_zero, one_mul]
      refine h2.trans ?_
      rw [div_mul_eq_mul_div, le_div_iff₀ h1θ]
      have := mul_le_mul_of_nonneg_left (rest_ge h hw l) h.nonneg
      linarith
    | succ k ih =>
      intro l
      have h1 := precision_step h hw hS hR (hb k).1 hz0 (hb k).2.2 hz l
      rw [hfix] at h1
      rw [Function.iterate_succ_apply']
      have hτ0 : 0 ≤ r l.1 / w (bar l) := div_nonneg (h.size _) (hw0 _).le
      have h2 : ‖load (z - (next S R)^[k] 0) (start s t (bar l)) - messageM (z - (next S R)^[k] 0) (bar l)‖ * x (start s t (bar l)) ≤
          θ ^ (2 * k) * (θ / (1 - θ)) * ∑ l' ∈ Finset.univ.erase (bar l), (if start s t l' = start s t (bar l) then rest s t r x w l' else 0) := by
        refine (mul_le_mul_of_nonneg_right (others_norm _ (bar l)) (h.weight _).le).trans ?_
        rw [Finset.sum_mul, Finset.mul_sum]
        refine Finset.sum_le_sum fun l' _ => ?_
        split_ifs with h3
        · rw [← h3]; exact ih l'
        · simp
      have hC : 0 ≤ θ ^ (2 * k) * (θ / (1 - θ)) := mul_nonneg (pow_nonneg h.nonneg _) (div_nonneg h.nonneg h1θ.le)
      have h3 : r l.1 / w (bar l) * (‖load (z - (next S R)^[k] 0) (start s t (bar l)) - messageM (z - (next S R)^[k] 0) (bar l)‖ * x (start s t (bar l))) ≤
          θ ^ (2 * k) * (θ / (1 - θ)) * (θ * rest s t r x w l) := by
        refine (mul_le_mul_of_nonneg_left h2 hτ0).trans ?_
        have := mul_le_mul_of_nonneg_left (rest_step h hw l) hC
        linarith
      have hN := norm_nonneg (load (z - (next S R)^[k] 0) (start s t (bar l)) - messageM (z - (next S R)^[k] 0) (bar l))
      calc _ ≤ (r l.1 / w (bar l)) ^ 2 * ‖load (z - (next S R)^[k] 0) (start s t (bar l)) - messageM (z - (next S R)^[k] 0) (bar l)‖ * x (start s t l) := mul_le_mul_of_nonneg_right h1 (h.weight _).le
        _ = r l.1 / w (bar l) * ‖load (z - (next S R)^[k] 0) (start s t (bar l)) - messageM (z - (next S R)^[k] 0) (bar l)‖ * (r l.1 / w (bar l) * x (start s t l)) := by ring
        _ ≤ r l.1 / w (bar l) * ‖load (z - (next S R)^[k] 0) (start s t (bar l)) - messageM (z - (next S R)^[k] 0) (bar l)‖ * (θ * x (start s t (bar l))) :=
            mul_le_mul_of_nonneg_left (transport_le h hw l) (mul_nonneg hτ0 hN)
        _ = θ * (r l.1 / w (bar l) * (‖load (z - (next S R)^[k] 0) (start s t (bar l)) - messageM (z - (next S R)^[k] 0) (bar l)‖ * x (start s t (bar l)))) := by ring
        _ ≤ θ * (θ ^ (2 * k) * (θ / (1 - θ)) * (θ * rest s t r x w l)) := mul_le_mul_of_nonneg_left h3 h.nonneg
        _ = _ := by rw [show 2 * (k + 1) = 2 * k + 2 by ring, pow_add]; ring
  have h1 : load z v - load ((next S R)^[k] 0) v = load (z - (next S R)^[k] 0) v := by rw [load_sub]; rfl
  rw [h1]
  refine le_of_mul_le_mul_right ?_ (h.weight v)
  refine (mul_le_mul_of_nonneg_right (load_norm _ v) (h.weight v).le).trans ?_
  have hC : 0 ≤ θ ^ (2 * k) * (θ / (1 - θ)) := mul_nonneg (pow_nonneg h.nonneg _) (div_nonneg h.nonneg h1θ.le)
  calc _ ≤ θ ^ (2 * k) * (θ / (1 - θ)) * ∑ l, (if start s t l = v then rest s t r x w l else 0) := by
        rw [Finset.sum_mul, Finset.mul_sum]
        refine Finset.sum_le_sum fun l _ => ?_
        split_ifs with h3
        · rw [← h3]; exact hmain k l
        · simp
    _ ≤ θ ^ (2 * k) * (θ / (1 - θ)) * (θ * (σ v * x v)) := mul_le_mul_of_nonneg_left (rest_sum h hw v) hC
    _ = _ := by rw [pow_add]; ring

/-! ### The speed of the means -/

/-- What the messages miss, compared with the means `μ`. -/
def defect (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (μ : ∀ v, m v → ℂ) (y : Messages m s t) (ν : Potentials m s t) : Potentials m s t :=
  (fun i => y.1 i *ᵥ μ (s i) + R i *ᵥ μ (t i) + ν.1 i, fun i => y.2 i *ᵥ μ (t i) + (R i)ᴴ *ᵥ μ (s i) + ν.2 i)

omit [DecidableEq ι] in
theorem load_defect {h : ∀ v, m v → ℂ} {μ : ∀ v, m v → ℂ} (hμ : (whole s t S R *ᵥ fun a => μ a.1 a.2) = fun a => h a.1 a.2) (y : Messages m s t) (ν : Potentials m s t) (v : I) :
    loadPot (defect R μ y ν) v = h v - S v *ᵥ μ v + load y v *ᵥ μ v + loadPot ν v := by
  funext i
  have h1 := congrFun hμ ⟨v, i⟩
  rw [whole_mulVec] at h1
  simp only [Pi.add_apply, Pi.sub_apply]
  rw [load_mulVec, ← h1, loadPot, loadPot, Finset.sum_apply, Finset.sum_apply, add_sub_cancel_left, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun e _ => ?_
  simp only [defect, Pi.single_add, Pi.add_apply]; ring

omit [DecidableEq ι] in
/-- **The defect is carried by the linear part of the step**, for all messages with invertible cavity precisions. -/
theorem defect_next {h : ∀ v, m v → ℂ} {μ : ∀ v, m v → ℂ} (hμ : (whole s t S R *ᵥ fun a => μ a.1 a.2) = fun a => h a.1 a.2) {y : Messages m s t}
    (hc : ∀ i, (atStart S y i).PosDef ∧ (atEnd S y i).PosDef) (ν : Potentials m s t) : defect R μ (next S R y) (nextPot S R h y ν) = nextPot S R 0 y (defect R μ y ν) := by
  refine Prod.ext (funext fun i => ?_) (funext fun i => ?_)
  · have h1 : loadPot (defect R μ y ν) (t i) - (defect R μ y ν).2 i = h (t i) + (loadPot ν (t i) - ν.2 i) - atEnd S y i *ᵥ μ (t i) - (R i)ᴴ *ᵥ μ (s i) := by
      rw [load_defect hμ, atEnd, add_mulVec, sub_mulVec]; simp only [defect]; abel
    have h2 : (R i * (atEnd S y i)⁻¹) *ᵥ (atEnd S y i *ᵥ μ (t i)) = R i *ᵥ μ (t i) := by
      rw [mulVec_mulVec, Matrix.mul_assoc, nonsing_inv_mul _ (VectorLoop.det_unit (hc i).2), Matrix.mul_one]
    change (R i * (atEnd S y i)⁻¹ * (R i)ᴴ) *ᵥ μ (s i) + R i *ᵥ μ (t i) + -((R i * (atEnd S y i)⁻¹) *ᵥ (h (t i) + (loadPot ν (t i) - ν.2 i))) =
      -((R i * (atEnd S y i)⁻¹) *ᵥ ((0 : ∀ v, m v → ℂ) (t i) + (loadPot (defect R μ y ν) (t i) - (defect R μ y ν).2 i)))
    rw [h1, Pi.zero_apply, zero_add, mulVec_sub, mulVec_sub, h2, mulVec_mulVec]; abel
  · have h1 : loadPot (defect R μ y ν) (s i) - (defect R μ y ν).1 i = h (s i) + (loadPot ν (s i) - ν.1 i) - atStart S y i *ᵥ μ (s i) - R i *ᵥ μ (t i) := by
      rw [load_defect hμ, atStart, add_mulVec, sub_mulVec]; simp only [defect]; abel
    have h2 : ((R i)ᴴ * (atStart S y i)⁻¹) *ᵥ (atStart S y i *ᵥ μ (s i)) = (R i)ᴴ *ᵥ μ (s i) := by
      rw [mulVec_mulVec, Matrix.mul_assoc, nonsing_inv_mul _ (VectorLoop.det_unit (hc i).1), Matrix.mul_one]
    change ((R i)ᴴ * (atStart S y i)⁻¹ * R i) *ᵥ μ (t i) + (R i)ᴴ *ᵥ μ (s i) + -(((R i)ᴴ * (atStart S y i)⁻¹) *ᵥ (h (s i) + (loadPot ν (s i) - ν.1 i))) =
      -(((R i)ᴴ * (atStart S y i)⁻¹) *ᵥ ((0 : ∀ v, m v → ℂ) (s i) + (loadPot (defect R μ y ν) (s i) - (defect R μ y ν).1 i)))
    rw [h1, Pi.zero_apply, zero_add, mulVec_sub, mulVec_sub, h2, mulVec_mulVec]; abel

omit [Fintype I] [∀ v, DecidableEq (m v)] [DecidableEq ι] in
theorem loadPot_norm (ν : Potentials m s t) (v : I) : ‖WithLp.toLp 2 (loadPot ν v)‖ ≤ ∑ l, if start s t l = v then mag ν l else 0 := by
  have h1 : loadPot ν v = ∑ l' : ι × Bool, (Pi.single (start s t l') (message ν l') : ∀ v, m v → ℂ) v := by
    rw [loadPot, Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Fintype.sum_bool]; rfl
  rw [h1, WithLp.toLp_sum]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun l _ => ?_)
  split_ifs with h3
  · subst h3; rw [Pi.single_eq_same]; exact le_rfl
  · rw [Pi.single_eq_of_ne (Ne.symm h3)]; simp

/-- **The means converge with the factor `θ` in each step.** The exact means `μ` are at most `H` times the weights, and all messages start at zero. -/
theorem mean_speed (h : Ratio s t σ r x θ) (hw : Cavity s t σ r x w) (hS : ∀ v, ((σ v : ℂ) • 1 : Matrix (m v) (m v) ℂ) ≤ S v) (hR : ∀ i, ‖R i‖ ≤ r i) {f μ : ∀ v, m v → ℂ}
    (hμ : (whole s t S R *ᵥ fun a => μ a.1 a.2) = fun a => f a.1 a.2) {H : ℝ} (hH : ∀ v, ‖WithLp.toLp 2 (μ v)‖ ≤ H * x v) (k : ℕ) (v : I) :
    ‖WithLp.toLp 2 (mean S f ((both S R f)^[k] (0, 0)).1 ((both S R f)^[k] (0, 0)).2 v - μ v)‖ ≤ θ ^ (k + 1) / ((1 - θ) * (1 - θ ^ 2)) * (H * x v) := by
  have hw0 := hw.pos h.dominant
  have hU := upper_scalar h.dominant hw hS hR
  have h1θ : 0 < 1 - θ := sub_pos.2 h.lt_one
  have h2θ : 0 < 1 - θ ^ 2 := by nlinarith [h.nonneg]
  have hH0 : 0 ≤ H := le_of_mul_le_mul_right (by rw [zero_mul]; exact (norm_nonneg _).trans (hH v)) (h.weight v)
  have hz : ∀ k, ((both S R f)^[k] (0, 0)).1 = (next S R)^[k] 0 := fun k => by
    induction k with
    | zero => rfl
    | succ k ih => rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ← ih]; rfl
  obtain ⟨n, hn⟩ : ∃ n : ℕ → Potentials m s t, n = fun k => ((both S R f)^[k] (0, 0)).2 := ⟨_, rfl⟩
  have hn0 : n 0 = 0 := by rw [hn]; rfl
  have hns : ∀ k, n (k + 1) = nextPot S R f ((next S R)^[k] 0) (n k) := fun k => by rw [hn, ← hz]; simp only []; rw [Function.iterate_succ_apply']; rfl
  have hb := iterate_bounds hU
  have hC : 0 ≤ H / (1 - θ) := div_nonneg hH0 h1θ.le
  have hmain : ∀ k l, mag (defect R μ ((next S R)^[k] 0) (n k)) l ≤ θ ^ k * (H / (1 - θ)) * rest s t r x w l := fun k => by
    induction k with
    | zero =>
      intro l
      have h1 : mag (defect R μ ((next S R)^[0] 0) (n 0)) l ≤ r l.1 * (H * x (start s t (bar l))) := by
        rw [hn0, Function.iterate_zero_apply]
        obtain ⟨i, b⟩ := l
        cases b
        · change ‖WithLp.toLp 2 ((0 : Matrix (m (t i)) (m (t i)) ℂ) *ᵥ μ (t i) + (R i)ᴴ *ᵥ μ (s i) + 0)‖ ≤ r i * (H * x (s i))
          rw [zero_mulVec, zero_add, add_zero]
          exact (l2_opNorm_mulVec _ _).trans (mul_le_mul ((l2_opNorm_conjTranspose (R i)).le.trans (hR i)) (hH _) (norm_nonneg _) (h.size i))
        · change ‖WithLp.toLp 2 ((0 : Matrix (m (s i)) (m (s i)) ℂ) *ᵥ μ (s i) + R i *ᵥ μ (t i) + 0)‖ ≤ r i * (H * x (t i))
          rw [zero_mulVec, zero_add, add_zero]
          exact (l2_opNorm_mulVec _ _).trans (mul_le_mul (hR i) (hH _) (norm_nonneg _) (h.size i))
      refine h1.trans ?_
      rw [pow_zero, one_mul, div_mul_eq_mul_div, le_div_iff₀ h1θ]
      have := mul_le_mul_of_nonneg_left (rest_ge h hw l) hH0
      linarith
    | succ k ih =>
      intro l
      have hτ0 : 0 ≤ r l.1 / w (bar l) := div_nonneg (h.size _) (hw0 _).le
      rw [Function.iterate_succ_apply', hns, defect_next hμ (cavity_pos (hb k).1 (belief_pos hU.pos (hb k).2.2))]
      refine (step_mag h.dominant hw hS hR (hb k).1 (hb k).2.2 _ l).trans ?_
      have h2 : ‖WithLp.toLp 2 (loadPot (defect R μ ((next S R)^[k] 0) (n k)) (start s t (bar l)) - message (defect R μ ((next S R)^[k] 0) (n k)) (bar l))‖ ≤
          θ ^ k * (H / (1 - θ)) * ∑ l' ∈ Finset.univ.erase (bar l), (if start s t l' = start s t (bar l) then rest s t r x w l' else 0) := by
        refine (others_le _ (bar l)).trans ?_
        rw [Finset.mul_sum]
        refine Finset.sum_le_sum fun l' _ => ?_
        split_ifs
        · exact ih l'
        · simp
      have h3 := mul_le_mul_of_nonneg_left (rest_step h hw l) (mul_nonneg (pow_nonneg h.nonneg k) hC)
      refine (mul_le_mul_of_nonneg_left h2 hτ0).trans ?_
      rw [pow_succ]; linarith
  have hBk := scalar_belief_le hS (hb k).2.2 v
  have hBp := belief_pos hU.pos (hb k).2.2 v
  have hb0 : 0 < scalarBelief s t σ r w v := hw.belief v
  have e : mean S f ((both S R f)^[k] (0, 0)).1 ((both S R f)^[k] (0, 0)).2 v - μ v = (S v - load ((next S R)^[k] 0) v)⁻¹ *ᵥ loadPot (defect R μ ((next S R)^[k] 0) (n k)) v := by
    have h1 : μ v = (S v - load ((next S R)^[k] 0) v)⁻¹ *ᵥ ((S v - load ((next S R)^[k] 0) v) *ᵥ μ v) := by rw [mulVec_mulVec, nonsing_inv_mul _ (VectorLoop.det_unit hBp), one_mulVec]
    conv_lhs => rw [h1]
    rw [mean, hz, load_defect hμ, hn, ← mulVec_sub, sub_mulVec]
    congr 1; abel
  rw [e]
  refine (inv_mulVec_le hBp hb0 (le_iff.1 hBk) _).trans ?_
  have h4 : ‖WithLp.toLp 2 (loadPot (defect R μ ((next S R)^[k] 0) (n k)) v)‖ ≤ θ ^ k * (H / (1 - θ)) * (θ * (σ v * x v)) := by
    refine (loadPot_norm _ v).trans (le_trans ?_ (mul_le_mul_of_nonneg_left (rest_sum h hw v) (mul_nonneg (pow_nonneg h.nonneg k) hC)))
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun l _ => ?_
    split_ifs
    · exact hmain k l
    · simp
  have h5 : 0 < (1 - θ ^ 2) * σ v := mul_pos h2θ (h.diag v)
  refine (div_le_div₀ ((norm_nonneg _).trans h4) h4 h5 (belief_ge h hw v)).trans (le_of_eq ?_)
  have := (h.diag v).ne'
  have := h1θ.ne'
  have := h2θ.ne'
  field_simp
  ring

/-! ### All bounds together -/

/-- **Bounds for small couplings.** If the couplings use at most the fraction `θ < 1` of the diagonal, propagation from zero messages converges to a fixed point `z` with these bounds: for its covariances
against the exact ones, with the length `G + 1` of the shortest closed walk, and for the precisions, the covariances and the means after `k` steps. -/
theorem small_bounds (h : Ratio s t σ r x θ) (hS : ∀ v, ((σ v : ℂ) • 1 : Matrix (m v) (m v) ℂ) ≤ S v) (hR : ∀ i, ‖R i‖ ≤ r i) :
    ∃ z : Messages m s t, Tendsto (fun k => (next S R)^[k] 0) atTop (𝓝 z) ∧ GraphFixed S s t R (atEnd S z) (atStart S z) (S - load z) ∧
      (∀ (v : I) (G : ℕ), (∀ W, FreeGroup.IsReduced W → Walk s t v W v → W ≠ [] → G + 1 ≤ W.length) →
        ‖block (whole s t S R)⁻¹ v v - (S v - load z v)⁻¹‖ ≤ θ ^ (G + 1) / ((1 - θ) * σ v)) ∧
      (∀ (k : ℕ) (v : I), ‖load z v - load ((next S R)^[k] 0) v‖ ≤ θ ^ (2 * k + 2) / (1 - θ) * σ v) ∧
      (∀ (k : ℕ) (v : I), ‖(S v - load z v)⁻¹ - (S v - load ((next S R)^[k] 0) v)⁻¹‖ ≤ θ ^ (2 * k + 2) / ((1 - θ) * (1 - θ ^ 2) ^ 2 * σ v)) ∧
      ∀ (f μ : ∀ v, m v → ℂ) (H : ℝ), (whole s t S R *ᵥ fun a => μ a.1 a.2) = (fun a => f a.1 a.2) → (∀ v, ‖WithLp.toLp 2 (μ v)‖ ≤ H * x v) → ∀ (k : ℕ) (v : I),
        ‖WithLp.toLp 2 (mean S f ((both S R f)^[k] (0, 0)).1 ((both S R f)^[k] (0, 0)).2 v - μ v)‖ ≤ θ ^ (k + 1) / ((1 - θ) * (1 - θ ^ 2)) * (H * x v) := by
  obtain ⟨w, hw⟩ := exists_cavity h.dominant
  have hU := upper_scalar h.dominant hw hS hR
  obtain ⟨z, h1, h2, h3, h4, h5⟩ := messages_converge hU
  obtain ⟨z', h1', hf', hs'⟩ := small_couplings h.dominant hS hR
  obtain rfl := tendsto_nhds_unique h1 h1'
  have hz := h5 _ hU
  have hsp := precision_speed h hw hS hR h3 hz h2
  refine ⟨z, h1, hf', fun v G hG => covariance_error h hw hS hR hz hf' hs' v G hG, hsp, fun k v => ?_, fun f μ H hμ hH k v => mean_speed h hw hS hR hμ hH k v⟩
  have hb := iterate_bounds hU k
  have h1θ : 0 < 1 - θ := sub_pos.2 h.lt_one
  have h2θ : 0 < 1 - θ ^ 2 := by nlinarith [h.nonneg]
  have hc : 0 < (1 - θ ^ 2) * σ v := mul_pos h2θ (h.diag v)
  have h6 := smul_mono (n := m v) (belief_ge h hw v)
  have h7 := inv_diff (h4 v) (belief_pos hU.pos hb.2.2 v) hc (h6.trans (scalar_belief_le hS hz v)) (h6.trans (scalar_belief_le hS hb.2.2 v))
  rw [sub_sub_sub_cancel_left] at h7
  refine h7.trans ((div_le_div_of_nonneg_right (hsp k v) (sq_nonneg _)).trans (le_of_eq ?_))
  have := (h.diag v).ne'
  have := h1θ.ne'
  have := h2θ.ne'
  field_simp

end Lenticulum.SmallBounds
