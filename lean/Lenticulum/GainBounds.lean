import Lenticulum.BeliefPropagation

/-!
# Convergence of a wired solver from gains of its blocks

`vault/Design/Compositional Inference and Optimisation.md` §6, `RQ-010 Composing Solver Guarantees`. A state has
finitely many blocks `x i`, each in its own metric space. A *gain matrix* `K` bounds how far one step moves the blocks of
two states apart: `d(T x i, T y i) ≤ ∑ j, K i j * d(x j, y j)`.

* `IsGain.comp`, `isGain_update`, `isGain_sweep`: gains of steps after each other multiply, a step that renews one block has the
  identity in the other rows, and a sequential sweep has the product of its matrices.
* `IsWitness K w q`: positive weights with `K w ≤ q w`. `IsGain.weightedDist_le`: then `T` contracts the largest `d(x i, y i) / w i`
  by `q`. `IsWitness.of_rows`: after an edit only the changed rows have to be tested again.
* `exists_fixedPoint`: if `0 ≤ q < 1` and `T` maps a nonempty complete set into itself, it has exactly one fixed point there, every run
  from the set converges to it at the rate `q`, and the residual bounds the distance to it.
* `exists_witness_iff`: for `K ≥ 0` a witness with `q < 1` exists if and only if all eigenvalues of `K` are inside the unit circle.
* `nilpotent_pair`, `cancellation`: two maps that each have a witness and square to zero, with a composite that has the eigenvalue 4;
  and a map that squares to zero although the matrix of its absolute values has no witness.
-/

open Finset Filter Topology Function Lenticulum.BeliefPropagation

namespace Lenticulum.GainBounds

variable {I : Type*} [Fintype I]

/-! ### An abstract contraction argument -/

/-- Banach's theorem on a complete set, for a gauge `ρ` that is comparable with the metric and obeys the triangle inequality. -/
theorem exists_fixedPoint_of_gauge {X : Type*} [MetricSpace X] {s : Set X} (hs : IsComplete s) (hne : s.Nonempty) {T : X → X}
    (hT : Set.MapsTo T s s) (ρ : X → X → ℝ) {q C C' : ℝ} (hq0 : 0 ≤ q) (hq : q < 1) (hC : 0 ≤ C)
    (hnn : ∀ x y, 0 ≤ ρ x y) (h1 : ∀ x y, dist x y ≤ C * ρ x y) (h2 : ∀ x y, ρ x y ≤ C' * dist x y)
    (htri : ∀ x y z, ρ x z ≤ ρ x y + ρ y z) (hcon : ∀ x ∈ s, ∀ y ∈ s, ρ (T x) (T y) ≤ q * ρ x y) :
    ∃ z ∈ s, T z = z ∧ (∀ y ∈ s, T y = y → y = z) ∧
      ∀ x ∈ s, ρ x z ≤ ρ x (T x) / (1 - q) ∧ (∀ n, ρ (T^[n] x) z ≤ q ^ n * ρ x z) ∧
        Tendsto (fun n => T^[n] x) atTop (𝓝 z) := by
  have hq1 : 0 < 1 - q := by linarith
  have hit : ∀ x ∈ s, ∀ n, T^[n] x ∈ s := fun x hx n => hT.iterate n hx
  have hstep : ∀ x ∈ s, ∀ y ∈ s, ∀ n, ρ (T^[n] x) (T^[n] y) ≤ q ^ n * ρ x y := fun x hx y hy n => by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [iterate_succ_apply', iterate_succ_apply', pow_succ']
      nlinarith [hcon _ (hit x hx n) _ (hit y hy n), mul_le_mul_of_nonneg_left ih hq0]
  -- a gauge that shrinks to 0 means convergence
  have hlim : ∀ (u : ℕ → X) (z : X) (c : ℝ), (∀ n, ρ (u n) z ≤ q ^ n * c) → Tendsto u atTop (𝓝 z) := fun u z c h => by
    rw [tendsto_iff_dist_tendsto_zero]
    have h3 : Tendsto (fun n => C * (q ^ n * c)) atTop (𝓝 0) := by
      simpa using ((tendsto_pow_atTop_nhds_zero_of_lt_one hq0 hq).mul_const c).const_mul C
    exact squeeze_zero (fun _ => dist_nonneg) (fun n => (h1 _ _).trans (mul_le_mul_of_nonneg_left (h n) hC)) h3
  obtain ⟨x₀, hx₀⟩ := hne
  have hcau : CauchySeq fun n => T^[n] x₀ := by
    refine cauchySeq_of_le_geometric q (C * ρ x₀ (T x₀)) hq fun n => ?_
    have h3 := hstep x₀ hx₀ (T x₀) (hT hx₀) n
    rw [← iterate_succ_apply] at h3
    calc _ ≤ C * ρ (T^[n] x₀) (T^[n + 1] x₀) := h1 _ _
      _ ≤ C * (q ^ n * ρ x₀ (T x₀)) := mul_le_mul_of_nonneg_left h3 hC
      _ = _ := by ring
  obtain ⟨z, hz, hzl⟩ := cauchySeq_tendsto_of_isComplete hs (hit x₀ hx₀) hcau
  have hfix : T z = z := by
    have h3 : Tendsto (fun n => T^[n + 1] x₀) atTop (𝓝 (T z)) := by
      rw [tendsto_iff_dist_tendsto_zero]
      have h4 : Tendsto (fun n => C * (q * (C' * dist (T^[n] x₀) z))) atTop (𝓝 0) := by
        simpa using (((tendsto_iff_dist_tendsto_zero.mp hzl).const_mul C').const_mul q).const_mul C
      refine squeeze_zero (fun _ => dist_nonneg) (fun n => (h1 _ _).trans (mul_le_mul_of_nonneg_left ?_ hC)) h4
      rw [iterate_succ_apply']
      exact (hcon _ (hit x₀ hx₀ n) z hz).trans (mul_le_mul_of_nonneg_left (h2 _ _) hq0)
    exact tendsto_nhds_unique h3 ((tendsto_add_atTop_iff_nat 1).mpr hzl)
  have hbound : ∀ x ∈ s, ρ x z ≤ ρ x (T x) / (1 - q) := fun x hx => by
    rw [le_div_iff₀ hq1]
    have h3 := htri x (T x) z
    have h4 := hcon x hx z hz
    rw [hfix] at h4
    linarith
  have hrate : ∀ x ∈ s, ∀ n, ρ (T^[n] x) z ≤ q ^ n * ρ x z := fun x hx n => by
    have h3 := hstep x hx z hz n
    rwa [iterate_fixed hfix] at h3
  refine ⟨z, hz, hfix, fun y hy hfy => ?_, fun x hx => ⟨hbound x hx, hrate x hx, hlim _ _ _ (hrate x hx)⟩⟩
  have h3 := hcon y hy z hz
  rw [hfy, hfix] at h3
  have h4 : ρ y z = 0 := le_antisymm (by nlinarith [hnn y z]) (hnn y z)
  have h5 := h1 y z
  rw [h4, mul_zero] at h5
  exact dist_le_zero.mp h5

/-! ### Gain matrices -/

section Gain

variable {X : I → Type*} [∀ i, MetricSpace (X i)] {s t : Set (∀ i, X i)} {T T₁ T₂ : (∀ i, X i) → ∀ i, X i}
  {K K₁ K₂ : Matrix I I ℝ} {w : I → ℝ} {q : ℝ}

/-- `K` bounds how a step `T` changes distances of blocks, on the set `s`. -/
structure IsGain (s : Set (∀ i, X i)) (K : Matrix I I ℝ) (T : (∀ i, X i) → ∀ i, X i) : Prop where
  nonneg : ∀ i j, 0 ≤ K i j
  dist_le : ∀ x ∈ s, ∀ y ∈ s, ∀ i, dist (T x i) (T y i) ≤ ∑ j, K i j * dist (x j) (y j)

/-- **Steps after each other**: the gain matrices multiply. -/
theorem IsGain.comp (h₂ : IsGain t K₂ T₂) (h₁ : IsGain s K₁ T₁) (hst : Set.MapsTo T₁ s t) :
    IsGain s (K₂ * K₁) (T₂ ∘ T₁) where
  nonneg i j := sum_nonneg fun k _ => mul_nonneg (h₂.nonneg i k) (h₁.nonneg k j)
  dist_le x hx y hy i := by
    refine (h₂.dist_le _ (hst hx) _ (hst hy) i).trans ?_
    calc _ ≤ ∑ k, K₂ i k * ∑ j, K₁ k j * dist (x j) (y j) :=
          sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (h₁.dist_le x hx y hy k) (h₂.nonneg i k)
      _ = _ := by
          simp only [mul_sum, Matrix.mul_apply, sum_mul]
          rw [sum_comm]
          exact sum_congr rfl fun j _ => sum_congr rfl fun k _ => by ring

/-- **A step that renews one block**: the identity in all other rows. -/
theorem isGain_update [DecidableEq I] {i : I} {f : (∀ i, X i) → X i} {k : I → ℝ} (hk : ∀ j, 0 ≤ k j)
    (hf : ∀ x ∈ s, ∀ y ∈ s, dist (f x) (f y) ≤ ∑ j, k j * dist (x j) (y j)) :
    IsGain s ((1 : Matrix I I ℝ).updateRow i k) fun x => update x i (f x) where
  nonneg a j := by
    rcases eq_or_ne a i with rfl | h
    · simpa using hk j
    · rw [Matrix.updateRow_ne h, Matrix.one_apply]; split_ifs <;> simp
  dist_le x hx y hy a := by
    rcases eq_or_ne a i with rfl | h
    · simpa using hf x hx y hy
    · simp [h, Matrix.one_apply]

/-- **A sequential sweep**: the product of the matrices, the last step on the left. -/
theorem isGain_sweep [DecidableEq I] (l : List (Matrix I I ℝ × ((∀ i, X i) → ∀ i, X i)))
    (h : ∀ p ∈ l, IsGain s p.1 p.2 ∧ Set.MapsTo p.2 s s) :
    IsGain s (l.foldl (fun M p => p.1 * M) 1) (fun x => l.foldl (fun y p => p.2 y) x) := by
  induction l using List.reverseRecOn with
  | nil =>
    exact ⟨fun i j => by simp only [List.foldl_nil, Matrix.one_apply]; split_ifs <;> simp, fun x _ y _ i => by simp [Matrix.one_apply]⟩
  | append_singleton l p ih =>
    have h1 := ih fun p hp => h p (by simp [hp])
    have h2 := h p (by simp)
    have h3 : ∀ l : List (Matrix I I ℝ × ((∀ i, X i) → ∀ i, X i)), (∀ p ∈ l, Set.MapsTo p.2 s s) →
        ∀ x ∈ s, l.foldl (fun y p => p.2 y) x ∈ s := by
      intro l
      induction l with
      | nil => exact fun _ x hx => hx
      | cons a l ih => exact fun h x hx => ih (fun p hp => h p (by simp [hp])) _ (h a (by simp) hx)
    simp only [List.foldl_append, List.foldl_cons, List.foldl_nil]
    exact h2.1.comp h1 fun x hx => h3 l (fun p hp => (h p (by simp [hp])).2) x hx

/-- Positive weights with `K w ≤ q w`. -/
structure IsWitness (K : Matrix I I ℝ) (w : I → ℝ) (q : ℝ) : Prop where
  pos : ∀ i, 0 < w i
  sum_le : ∀ i, ∑ j, K i j * w j ≤ q * w i

/-- **After an edit** that changes only the rows in `c`, only these have to be tested again. -/
theorem IsWitness.of_rows {K' : Matrix I I ℝ} (h : IsWitness K w q) (c : Set I) (h1 : ∀ i ∉ c, K' i = K i)
    (h2 : ∀ i ∈ c, ∑ j, K' i j * w j ≤ q * w i) : IsWitness K' w q where
  pos := h.pos
  sum_le i := by
    by_cases hi : i ∈ c
    · exact h2 i hi
    · simpa [h1 i hi] using h.sum_le i

/-- The largest distance of two blocks, in units of the weights. -/
noncomputable def weightedDist (w : I → ℝ) (x y : ∀ i, X i) : ℝ := ‖fun i => dist (x i) (y i) / w i‖

theorem weightedDist_nonneg (w : I → ℝ) (x y : ∀ i, X i) : 0 ≤ weightedDist w x y := norm_nonneg _

theorem weightedDist_le_iff (hw : ∀ i, 0 < w i) {x y : ∀ i, X i} {r : ℝ} (hr : 0 ≤ r) :
    weightedDist w x y ≤ r ↔ ∀ i, dist (x i) (y i) ≤ r * w i := by
  rw [weightedDist, pi_norm_le_iff_of_nonneg hr]
  refine forall_congr' fun i => ?_
  rw [Real.norm_of_nonneg (div_nonneg dist_nonneg (hw i).le), div_le_iff₀ (hw i)]

theorem dist_le_weightedDist (hw : ∀ i, 0 < w i) (x y : ∀ i, X i) (i : I) : dist (x i) (y i) ≤ weightedDist w x y * w i :=
  (weightedDist_le_iff hw (weightedDist_nonneg w x y)).mp le_rfl i

theorem weightedDist_triangle (hw : ∀ i, 0 < w i) (x y z : ∀ i, X i) :
    weightedDist w x z ≤ weightedDist w x y + weightedDist w y z := by
  refine (weightedDist_le_iff hw (add_nonneg (weightedDist_nonneg _ _ _) (weightedDist_nonneg _ _ _))).mpr fun i => ?_
  have := dist_triangle (x i) (y i) (z i)
  linarith [dist_le_weightedDist hw x y i, dist_le_weightedDist hw y z i]

/-- **A witness gives a contraction** of the weighted maximum of the block distances. -/
theorem IsGain.weightedDist_le (h : IsGain s K T) (hw : IsWitness K w q) (hq : 0 ≤ q) {x y : ∀ i, X i} (hx : x ∈ s) (hy : y ∈ s) :
    weightedDist w (T x) (T y) ≤ q * weightedDist w x y := by
  refine (weightedDist_le_iff hw.pos (mul_nonneg hq (weightedDist_nonneg _ _ _))).mpr fun i => ?_
  calc _ ≤ ∑ j, K i j * dist (x j) (y j) := h.dist_le x hx y hy i
    _ ≤ ∑ j, K i j * (weightedDist w x y * w j) :=
        sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (dist_le_weightedDist hw.pos x y j) (h.nonneg i j)
    _ = weightedDist w x y * ∑ j, K i j * w j := by rw [mul_sum]; exact sum_congr rfl fun j _ => by ring
    _ ≤ weightedDist w x y * (q * w i) := mul_le_mul_of_nonneg_left (hw.sum_le i) (weightedDist_nonneg _ _ _)
    _ = _ := by ring

/-- **The guarantee.** A step with a witness `0 ≤ q < 1` that maps a nonempty complete set into itself has exactly one fixed point there. Every run
from the set converges to it at the rate `q`, and the residual over `1 - q` bounds the distance to it. -/
theorem exists_fixedPoint (h : IsGain s K T) (hw : IsWitness K w q) (hq0 : 0 ≤ q) (hq : q < 1) (hs : IsComplete s) (hne : s.Nonempty)
    (hT : Set.MapsTo T s s) :
    ∃ z ∈ s, T z = z ∧ (∀ y ∈ s, T y = y → y = z) ∧
      ∀ x ∈ s, weightedDist w x z ≤ weightedDist w x (T x) / (1 - q) ∧
        (∀ n, weightedDist w (T^[n] x) z ≤ q ^ n * weightedDist w x z) ∧ Tendsto (fun n => T^[n] x) atTop (𝓝 z) := by
  refine exists_fixedPoint_of_gauge hs hne hT (weightedDist w) (C := ∑ i, w i) (C' := ∑ i, (w i)⁻¹) hq0 hq
    (sum_nonneg fun i _ => (hw.pos i).le) (weightedDist_nonneg w) (fun x y => ?_) (fun x y => ?_) (weightedDist_triangle hw.pos)
    fun x hx y hy => h.weightedDist_le hw hq0 hx hy
  · refine (dist_pi_le_iff (mul_nonneg (sum_nonneg fun i _ => (hw.pos i).le) (weightedDist_nonneg _ _ _))).mpr fun i => ?_
    rw [mul_comm]
    exact (dist_le_weightedDist hw.pos x y i).trans
      (mul_le_mul_of_nonneg_left (single_le_sum (fun i _ => (hw.pos i).le) (mem_univ i)) (weightedDist_nonneg _ _ _))
  · refine (weightedDist_le_iff hw.pos (mul_nonneg (sum_nonneg fun i _ => (inv_pos.mpr (hw.pos i)).le) dist_nonneg)).mpr fun i => ?_
    have h1 : (w i)⁻¹ ≤ ∑ i, (w i)⁻¹ := single_le_sum (f := fun i => (w i)⁻¹) (fun i _ => (inv_pos.mpr (hw.pos i)).le) (mem_univ i)
    have h2 := mul_le_mul_of_nonneg_right h1 (hw.pos i).le
    rw [inv_mul_cancel₀ (hw.pos i).ne'] at h2
    nlinarith [dist_le_pi_dist x y i, dist_nonneg (x := x) (y := y)]

end Gain

/-! ### When a witness exists -/

section Witness

variable {K : Matrix I I ℝ} {w : I → ℝ} {q : ℝ}

/-- The witness `w = (1 - K)⁻¹ 1`, with the rate `1 - 1 / W` for an upper bound `W` of `w`. -/
theorem isWitness_of_sub_eq_one (hK : ∀ i j, 0 ≤ K i j) (hw0 : ∀ i, 0 ≤ w i) (hw : ∀ i, w i - ∑ j, K i j * w j = 1) {W : ℝ}
    (hW : ∀ i, w i ≤ W) : IsWitness K w (1 - 1 / W) := by
  have h1 : ∀ i, 1 ≤ w i := fun i => by
    linarith [hw i, sum_nonneg fun j (_ : j ∈ univ) => mul_nonneg (hK i j) (hw0 j)]
  refine ⟨fun i => by linarith [h1 i], fun i => ?_⟩
  have h2 : 0 < W := by linarith [h1 i, hW i]
  have h3 : 1 / W * w i ≤ 1 := by rw [one_div, inv_mul_le_iff₀ h2]; linarith [hW i]
  linarith [hw i]

variable [DecidableEq I]

/-- **A witness bounds the eigenvalues.** -/
theorem IsWitness.norm_eigenvalue_le (h : IsWitness K w q) (hK : ∀ i j, 0 ≤ K i j) {μ : ℂ} (hμ : μ ∈ eigenvalues K) : ‖μ‖ ≤ q := by
  obtain ⟨v, hv0, hv⟩ : ∃ v : I → ℂ, v ≠ 0 ∧ ∀ i, ∑ j, (K i j : ℂ) * v j = μ * v i := by
    obtain ⟨v, h0, h1⟩ := mem_spectrum_iff.mp hμ
    exact ⟨v, h0, fun i => congrFun h1 i⟩
  obtain ⟨i₀, hi₀⟩ := Function.ne_iff.mp hv0
  obtain ⟨i, -, hi⟩ := exists_max_image univ (fun i => ‖v i‖ / w i) ⟨i₀, mem_univ _⟩
  have h1 : 0 < ‖v i‖ / w i := (div_pos (norm_pos_iff.mpr hi₀) (h.pos i₀)).trans_le (hi i₀ (mem_univ _))
  have h2 : ∀ j, ‖v j‖ ≤ ‖v i‖ / w i * w j := fun j => (div_le_iff₀ (h.pos j)).mp (hi j (mem_univ _))
  have h3 : ‖μ‖ * ‖v i‖ ≤ ‖v i‖ / w i * (q * w i) := by
    rw [← norm_mul, ← hv]
    calc _ ≤ ∑ j, K i j * ‖v j‖ := (norm_sum_le _ _).trans (sum_le_sum fun j _ => by
          rw [norm_mul, Complex.norm_real, Real.norm_of_nonneg (hK i j)])
      _ ≤ ∑ j, K i j * (‖v i‖ / w i * w j) := sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (h2 j) (hK i j)
      _ = ‖v i‖ / w i * ∑ j, K i j * w j := by rw [mul_sum]; exact sum_congr rfl fun j _ => by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (h.sum_le i) h1.le
  have h4 : ‖v i‖ / w i * (q * w i) = q * ‖v i‖ := by field_simp [(h.pos i).ne']
  rw [h4] at h3
  exact le_of_mul_le_mul_right h3 (by simpa [div_pos_iff_of_pos_right (h.pos i)] using h1)

/-- **Any rate above the largest eigenvalue has a witness.** -/
theorem exists_witness (hK : ∀ i j, 0 ≤ K i j) (hq : 0 < q) (h : EigenvaluesBelow K q) : ∃ w, IsWitness K w q := by
  obtain ⟨N, hN, hlt⟩ := exists_norm_pow_lt hq h
  let u : ℕ → I → ℝ := fun n => (K ^ n).mulVec 1
  have hu0 : ∀ n i, 0 ≤ u n i := fun n => by
    induction n with
    | zero => intro i; simp [u]
    | succ n ih =>
      intro i
      have : u (n + 1) = K.mulVec (u n) := by simp only [u, pow_succ', Matrix.mulVec_mulVec]
      rw [this]
      exact sum_nonneg fun j _ => mul_nonneg (hK i j) (ih j)
  have huN : ∀ i, u N i ≤ q ^ N := fun i => by
    have h1 : toCLM K ^ N = toCLM (K ^ N) := toCLM_pow K N
    have h2 := (toCLM K ^ N).le_opNorm 1
    have h3 : (toCLM K ^ N) 1 = u N := by rw [h1]; rfl
    have h4 : ‖(1 : I → ℝ)‖ ≤ 1 := (pi_norm_le_iff_of_nonneg zero_le_one).mpr fun _ => by simp
    rw [h3] at h2
    calc _ ≤ ‖u N i‖ := le_abs_self _
      _ ≤ ‖u N‖ := norm_le_pi_norm _ i
      _ ≤ ‖toCLM K ^ N‖ * 1 := h2.trans (mul_le_mul_of_nonneg_left h4 (norm_nonneg _))
      _ ≤ _ := by linarith
  refine ⟨fun i => ∑ n ∈ range N, q ^ (N - 1 - n) * u n i, fun i => ?_, fun i => ?_⟩
  · refine sum_pos' (fun n _ => mul_nonneg (by positivity) (hu0 n i)) ⟨0, mem_range.mpr hN, ?_⟩
    simp only [u, pow_zero, Matrix.one_mulVec, Pi.one_apply]; positivity
  · have h1 : ∑ j, K i j * ∑ n ∈ range N, q ^ (N - 1 - n) * u n j = ∑ n ∈ range N, q ^ (N - 1 - n) * u (n + 1) i := by
      simp only [mul_sum]
      rw [sum_comm]
      refine sum_congr rfl fun n _ => ?_
      have : u (n + 1) = K.mulVec (u n) := by simp only [u, pow_succ', Matrix.mulVec_mulVec]
      rw [this, Matrix.mulVec, dotProduct, mul_sum]
      exact sum_congr rfl fun j _ => by ring
    have h2 : ∑ n ∈ range N, q ^ (N - 1 - n) * u (n + 1) i = ∑ n ∈ range N, q ^ (N - (n + 1)) * u (n + 1) i :=
      sum_congr rfl fun n _ => by rw [show N - 1 - n = N - (n + 1) by omega]
    have h3 : q * ∑ n ∈ range N, q ^ (N - 1 - n) * u n i = ∑ n ∈ range N, q ^ (N - n) * u n i := by
      rw [mul_sum]
      refine sum_congr rfl fun n hn => ?_
      rw [← mul_assoc, ← pow_succ', show N - 1 - n + 1 = N - n by have := mem_range.mp hn; omega]
    have h4 := sum_range_succ (fun n => q ^ (N - n) * u n i) N
    have h5 := sum_range_succ' (fun n => q ^ (N - n) * u n i) N
    simp only [Nat.sub_self, pow_zero, one_mul, Nat.sub_zero] at h4 h5
    have h6 : u 0 i = 1 := by simp [u]
    rw [h6, mul_one] at h5
    rw [h1, h2, h3]
    linarith [huN i]

/-- **The test is sharp for a matrix of gains `K ≥ 0`**: a witness with a rate below 1 exists if and only if all eigenvalues of `K` are
inside the unit circle. -/
theorem exists_witness_iff (hK : ∀ i j, 0 ≤ K i j) : (∃ w q, 0 ≤ q ∧ q < 1 ∧ IsWitness K w q) ↔ EigenvaluesBelow K 1 := by
  constructor
  · rintro ⟨w, q, -, hq, h⟩ μ hμ
    exact (h.norm_eigenvalue_le hK hμ).trans_lt hq
  · intro h
    obtain ⟨q, hq0, hq1, hq⟩ := h.exists_lt
    obtain ⟨w, hw⟩ := exists_witness hK hq0 hq
    exact ⟨w, q, hq0.le, hq1, hw⟩

end Witness

/-! ### Two examples -/

/-- The map `(x, y) ↦ (2 y, 0)`. -/
def pairF : Matrix (Fin 2) (Fin 2) ℝ := !![0, 2; 0, 0]

/-- The map `(x, y) ↦ (0, 2 x)`. -/
def pairG : Matrix (Fin 2) (Fin 2) ℝ := !![0, 0; 2, 0]

/-- **Separate witnesses are not enough.** Each map squares to zero and has a witness with the rate `1/2`, but the composite has the
eigenvalue 4, and no weights are a witness below 1 for both. -/
theorem nilpotent_pair : pairF * pairF = 0 ∧ pairG * pairG = 0 ∧ IsWitness pairF ![4, 1] (1 / 2) ∧ IsWitness pairG ![1, 4] (1 / 2) ∧
    (pairF * pairG).mulVec ![1, 0] = (4 : ℝ) • ![1, 0] ∧
    ∀ w q, q < 1 → ¬ (IsWitness pairF w q ∧ IsWitness pairG w q) := by
  refine ⟨?_, ?_, ⟨?_, ?_⟩, ⟨?_, ?_⟩, ?_, ?_⟩
  · ext i j; fin_cases i <;> fin_cases j <;> simp [pairF, Matrix.mul_apply, Fin.sum_univ_two]
  · ext i j; fin_cases i <;> fin_cases j <;> simp [pairG, Matrix.mul_apply, Fin.sum_univ_two]
  · intro i; fin_cases i <;> simp
  · intro i; fin_cases i <;> simp [pairF, Fin.sum_univ_two]; norm_num
  · intro i; fin_cases i <;> simp
  · intro i; fin_cases i <;> simp [pairG, Fin.sum_univ_two]; norm_num
  · ext i; fin_cases i <;> simp [pairF, pairG, Matrix.mulVec, dotProduct, Matrix.mul_apply, Fin.sum_univ_two]; norm_num
  · rintro w q hq ⟨h1, h2⟩
    have a := h1.sum_le 0
    have b := h2.sum_le 1
    simp [pairF, pairG, Fin.sum_univ_two] at a b
    nlinarith [h1.pos 0, h1.pos 1]

/-- The matrix with both rows `(0.6, -0.6)`. -/
noncomputable def cancel : Matrix (Fin 2) (Fin 2) ℝ := !![3 / 5, -(3 / 5); 3 / 5, -(3 / 5)]

/-- **The test with absolute values is conservative.** The matrix squares to zero, but the matrix of its absolute values has
witnesses for the rate `6/5` and no smaller one. -/
theorem cancellation : cancel * cancel = 0 ∧ IsWitness (cancel.map abs) ![1, 1] (6 / 5) ∧
    ∀ w q, IsWitness (cancel.map abs) w q → 6 / 5 ≤ q := by
  refine ⟨?_, ⟨?_, ?_⟩, ?_⟩
  · ext i j; fin_cases i <;> fin_cases j <;> simp [cancel, Matrix.mul_apply, Fin.sum_univ_two]
  · intro i; fin_cases i <;> simp
  · intro i; fin_cases i <;> simp [cancel, Fin.sum_univ_two, abs_of_pos] <;> norm_num
  · intro w q h
    have a := h.sum_le 0
    have b := h.sum_le 1
    simp [cancel, Fin.sum_univ_two] at a b
    rw [abs_of_pos (by norm_num : (0 : ℝ) < 3 / 5)] at a b
    by_contra hc
    nlinarith [h.pos 0, h.pos 1]

end Lenticulum.GainBounds
