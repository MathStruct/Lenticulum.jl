import Lenticulum.FisherGaussian
import Mathlib.Combinatorics.SimpleGraph.Acyclic

/-!
# A chain rule for the Fisher metric on trees of Gaussian variables, with hidden variables

`vault/Research Questions/RQ-005 A Chain Rule for the Fisher Metric on Factor Graphs.md`, after `FisherGaussian.lean`. Some components are observed, the others are hidden (`hid`).

* `left_clamp`: the covariance that the observation leaves is the inverse of the hidden block of the precision, so it is what propagation gives with the data clamped. `seen_eq`: the metric is `Bᵀ (Λ⁻¹ - C) B`.
* `separator`: if `K` separates `L` from `w` in the precision, the covariance between them passes through `K`. `tree_cov`: so on a tree the covariance of two variables is a product along the path, of covariances of single variables and of neighbours.
* `tree_entry`: hence each entry of `Λ⁻¹ - C` comes from the beliefs along the path, once without and once with the data.
* `metric_mulVec`: on every graph, the metric times a vector is the difference of two means, without and with the data clamped to zero.
-/

open Matrix

namespace Lenticulum.FisherTree

open FisherGaussian

variable {V R K I F : Type*} [Fintype V] [DecidableEq V] [Fintype R] [DecidableEq R]

/-! ### Clamping -/

section Clamp

variable (hid : V → Prop) [DecidablePred hid]

/-- The observation of all components that are not hidden. -/
def look : Matrix {v // ¬ hid v} V ℝ := (1 : Matrix V V ℝ).submatrix Subtype.val id

/-- The hidden block of a matrix. -/
def inner (M : Matrix V V ℝ) : Matrix {v // hid v} {v // hid v} ℝ := M.submatrix Subtype.val Subtype.val

/-- A matrix on the hidden components, with zeros for the observed ones. -/
def pad (C : Matrix {v // hid v} {v // hid v} ℝ) : Matrix V V ℝ := fun v w => if h : hid v ∧ hid w then C ⟨v, h.1⟩ ⟨w, h.2⟩ else 0

omit [Fintype V] [DecidablePred hid] in
theorem look_transpose_apply (v : V) (o : {v // ¬ hid v}) : (look hid)ᵀ v o = if v = o then 1 else 0 := by
  simp [look, Matrix.one_apply, eq_comm]

theorem look_injective : Function.Injective (look hid)ᵀ.mulVec := by
  intro x y h
  funext o
  have h1 := congrFun h o.1
  simp only [mulVec, dotProduct, look_transpose_apply, ite_mul, one_mul, zero_mul, Subtype.val_inj] at h1
  simpa using h1

variable {hid} {Λ : Matrix V V ℝ}

omit [DecidableEq V] [Fintype V] [DecidablePred hid] in
theorem inner_posDef (h : Λ.PosDef) : (inner hid Λ).PosDef := h.submatrix Subtype.val_injective

/-- **What clamping leaves**: the covariance given the observation is the inverse of the hidden block of the precision. -/
theorem left_clamp (h : Λ.PosDef) : rest Λ⁻¹ (look hid)ᵀ = pad hid (inner hid Λ)⁻¹ := by
  obtain ⟨X, hX⟩ : ∃ X, X = rest Λ⁻¹ (look hid)ᵀ := ⟨_, rfl⟩
  have h1 : X * (look hid)ᵀ = 0 := by rw [hX]; exact rest_mul h.inv (look_injective hid)
  have hs : Xᵀ = X := by rw [hX]; exact rest_symm h.inv (look_injective hid)
  have hc : ∀ v w, ¬ hid w → X v w = 0 := fun v w hw => by
    have := congrFun (congrFun h1 v) ⟨w, hw⟩
    rw [Matrix.mul_apply] at this
    simpa only [look_transpose_apply, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.sum_ite_eq, Finset.mem_univ, ite_true, Matrix.zero_apply] using this
  have hr : ∀ v w, ¬ hid v → X v w = 0 := fun v w hv => by rw [← hs]; exact hc w v hv
  have h2 : ∀ u w, hid u → (Λ * X) u w = (1 : Matrix V V ℝ) u w := fun u w hu => by
    have e : Λ * X = 1 - (look hid)ᵀ * ((prec Λ⁻¹ (look hid)ᵀ)⁻¹ * (look hid)ᵀᵀ * Λ⁻¹) := by
      rw [hX, rest, Matrix.mul_sub, mul_nonsing_inv _ (unit_of h)]
      simp only [← Matrix.mul_assoc, mul_nonsing_inv _ (unit_of h), Matrix.one_mul]
    rw [e, Matrix.sub_apply, Matrix.mul_apply (M := (look hid)ᵀ), Finset.sum_eq_zero fun o _ => ?_, sub_zero]
    rw [look_transpose_apply, ite_eq_right (fun h : u = o.1 => o.2 (by rw [← h]; exact hu)), zero_mul]
  have h3 : inner hid Λ * inner hid X = 1 := by
    ext u w
    rw [Matrix.mul_apply]
    have h4 := h2 u.1 w.1 u.2
    rw [Matrix.mul_apply, ← Finset.sum_filter_add_sum_filter_not Finset.univ hid, Finset.sum_eq_zero (s := Finset.univ.filter fun v => ¬ hid v) fun v hv => by
      rw [hr v w.1 (Finset.mem_filter.1 hv).2, mul_zero], add_zero, ← Finset.sum_subtype_eq_sum_filter, Finset.subtype_univ] at h4
    simp only [inner, submatrix_apply]
    rw [h4, Matrix.one_apply, Matrix.one_apply]
    simp [Subtype.ext_iff]
  rw [← hX, inv_eq_right_inv h3]
  ext v w
  rw [pad]
  split_ifs with h4
  · rfl
  · rw [not_and_or] at h4
    exact h4.elim (hr v w) (hc v w)

omit [DecidableEq R] in
/-- **The metric of the evidence**, by the covariances without and with the data. -/
theorem seen_eq {W : Matrix R R ℝ} {A : Matrix R V ℝ} (hW : W.PosDef) (hA : Function.Injective A.mulVec) (J : Matrix R K ℝ) :
    seenMetric W A (look hid) J = (Aᵀ * W * J)ᵀ * ((prec W A)⁻¹ - pad hid (inner hid (prec W A))⁻¹) * (Aᵀ * W * J) := by
  have h := full_sub_seen (H := look hid) J hW hA
  rw [left_clamp (prec_posDef hW hA), full_eq J hW hA] at h
  rw [Matrix.mul_sub, Matrix.sub_mul, ← h, sub_sub_cancel]

omit [DecidableEq R] in
/-- **The metric times a vector is a difference of two means**, on every graph: `μ` is the mean for the potential `Aᵀ W J c` without data, and `ν` the mean with the observed components clamped to zero. -/
theorem metric_mulVec [Fintype K] {W : Matrix R R ℝ} {A : Matrix R V ℝ} (hW : W.PosDef) (hA : Function.Injective A.mulVec) (J : Matrix R K ℝ) (c : K → ℝ) {μ ν : V → ℝ}
    (h1 : prec W A *ᵥ μ = (Aᵀ * W * J) *ᵥ c) (h2 : ∀ v, hid v → (prec W A *ᵥ ν) v = ((Aᵀ * W * J) *ᵥ c) v) (h3 : ∀ v, ¬ hid v → ν v = 0) :
    seenMetric W A (look hid) J *ᵥ c = (Aᵀ * W * J)ᵀ *ᵥ (μ - ν) := by
  have hp := prec_posDef hW hA
  have e1 : (prec W A)⁻¹ *ᵥ ((Aᵀ * W * J) *ᵥ c) = μ := by rw [← h1, mulVec_mulVec, nonsing_inv_mul _ (unit_of hp), one_mulVec]
  have e2 : (inner hid (prec W A))⁻¹ *ᵥ (fun v => ((Aᵀ * W * J) *ᵥ c) v.1) = fun v => ν v.1 := by
    have : (fun v : {v // hid v} => ((Aᵀ * W * J) *ᵥ c) v.1) = inner hid (prec W A) *ᵥ fun v => ν v.1 := by
      funext v
      rw [← h2 v.1 v.2, mulVec, dotProduct, ← Finset.sum_filter_add_sum_filter_not Finset.univ hid, Finset.sum_eq_zero (s := Finset.univ.filter fun v => ¬ hid v) fun v hv => by
        rw [h3 v (Finset.mem_filter.1 hv).2, mul_zero], add_zero, ← Finset.sum_subtype_eq_sum_filter, Finset.subtype_univ]
      rfl
    rw [this, mulVec_mulVec, nonsing_inv_mul _ (unit_of (inner_posDef hp)), one_mulVec]
  have e3 : pad hid (inner hid (prec W A))⁻¹ *ᵥ ((Aᵀ * W * J) *ᵥ c) = ν := by
    funext v
    by_cases hv : hid v
    · have h4 := congrFun e2 ⟨v, hv⟩
      rw [← h4]
      simp only [mulVec, dotProduct]
      rw [← Finset.sum_filter_add_sum_filter_not Finset.univ hid, Finset.sum_eq_zero (s := Finset.univ.filter fun v => ¬ hid v) fun w hw => by
        rw [pad, dite_eq_right fun h => (Finset.mem_filter.1 hw).2 h.2, zero_mul], add_zero, ← Finset.sum_subtype_eq_sum_filter, Finset.subtype_univ]
      exact Finset.sum_congr rfl fun w _ => by rw [pad, dite_eq_left ⟨hv, w.2⟩]
    · rw [h3 v hv]
      refine Finset.sum_eq_zero fun w _ => ?_
      have : pad hid (inner hid (prec W A))⁻¹ v w = 0 := dite_eq_right fun h => hv h.1
      simp only [this, zero_mul]
  rw [seen_eq hW hA, ← mulVec_mulVec, ← mulVec_mulVec, sub_mulVec, e1, e3]

end Clamp

/-! ### Separators -/

/-- **A separator**: if the precision has no entry between `L` and what lies outside `L` and `K`, the covariance between `L` and the rest passes through `K`. -/
theorem separator {Λ : Matrix V V ℝ} (h : Λ.PosDef) (L K : V → Prop) [DecidablePred K] (hLK : ∀ v, L v → ¬ K v) (h0 : ∀ v w, L v → ¬ L w → ¬ K w → Λ v w = 0) {v w : V} (hv : L v) (hw : ¬ L w) :
    Λ⁻¹ v w = (fun k : {k // K k} => Λ⁻¹ v k) ⬝ᵥ (Λ⁻¹.submatrix Subtype.val Subtype.val : Matrix {k // K k} {k // K k} ℝ)⁻¹ *ᵥ fun k => Λ⁻¹ k w := by
  classical
  have hS : (Λ⁻¹.submatrix Subtype.val Subtype.val : Matrix {k // K k} {k // K k} ℝ).PosDef := h.inv.submatrix Subtype.val_injective
  obtain ⟨c, hc⟩ : ∃ c, c = (Λ⁻¹.submatrix Subtype.val Subtype.val : Matrix {k // K k} {k // K k} ℝ)⁻¹ *ᵥ fun k => Λ⁻¹ k w := ⟨_, rfl⟩
  have hc1 : (Λ⁻¹.submatrix Subtype.val Subtype.val : Matrix {k // K k} {k // K k} ℝ) *ᵥ c = fun k : {k // K k} => Λ⁻¹ k w := by rw [hc, mulVec_mulVec, mul_nonsing_inv _ (unit_of hS), one_mulVec]
  obtain ⟨e, he⟩ : ∃ e : V → ℝ, e = fun v => (if v = w then 1 else 0) - if h : K v then c ⟨v, h⟩ else 0 := ⟨_, rfl⟩
  have hd : ∀ v, (Λ⁻¹ *ᵥ e) v = Λ⁻¹ v w - (fun k : {k // K k} => Λ⁻¹ v k) ⬝ᵥ c := fun v => by
    simp only [he, mulVec, dotProduct, mul_sub, Finset.sum_sub_distrib, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    congr 1
    rw [← Finset.sum_filter_add_sum_filter_not Finset.univ K, Finset.sum_eq_zero (s := Finset.univ.filter fun v => ¬ K v) fun u hu => by rw [dite_eq_right (Finset.mem_filter.1 hu).2, mul_zero], add_zero,
      ← Finset.sum_subtype_eq_sum_filter, Finset.subtype_univ]
    exact Finset.sum_congr rfl fun k _ => by rw [dite_eq_left k.2]
  obtain ⟨d, hd'⟩ : ∃ d, d = Λ⁻¹ *ᵥ e := ⟨_, rfl⟩
  have h1 : ∀ v, K v → d v = 0 := fun v hv => by rw [hd', hd, sub_eq_zero]; exact (congrFun hc1 ⟨v, hv⟩).symm
  have h2 : Λ *ᵥ d = e := by rw [hd', mulVec_mulVec, mul_nonsing_inv _ (unit_of h), one_mulVec]
  have h3 : ∀ v, L v → e v = 0 := fun v hv => by simp only [he]; rw [ite_eq_right (fun h : v = w => hw (by rw [← h]; exact hv)), dite_eq_right (hLK v hv), sub_zero]
  obtain ⟨p, hp⟩ : ∃ p : V → ℝ, p = fun v => if L v then d v else 0 := ⟨_, rfl⟩
  have h4 : ∀ v, L v → (Λ *ᵥ p) v = 0 := fun v hv => by
    rw [← h3 v hv, ← h2]
    refine Finset.sum_congr rfl fun u _ => ?_
    simp only [hp]
    split_ifs with hu
    · rfl
    · by_cases hk : K u
      · rw [h1 u hk]
      · rw [h0 v u hv hu hk, zero_mul, zero_mul]
  have h5 : p ⬝ᵥ Λ *ᵥ p = 0 := Finset.sum_eq_zero fun u _ => by
    by_cases hu : L u
    · rw [h4 u hu, mul_zero]
    · simp only [hp]; rw [ite_eq_right hu, zero_mul]
  have h6 : p = 0 := by
    by_contra hne
    have := h.dotProduct_mulVec_pos hne
    rw [star_trivial, h5] at this
    exact lt_irrefl _ this
  have h7 : d v = 0 := by have := congrFun h6 v; simp only [hp] at this; rwa [ite_eq_left hv] at this
  rw [hd', hd, hc, sub_eq_zero] at h7
  exact h7

/-! ### Trees -/

section Tree

variable {G : SimpleGraph I} [DecidableEq I]

/-- The precision follows the graph `G`: `π v` is the variable that the component `v` belongs to. -/
def Follows (G : SimpleGraph I) (π : V → I) (Λ : Matrix V V ℝ) : Prop := ∀ v w, π v ≠ π w → ¬ G.Adj (π v) (π w) → Λ v w = 0

/-- The block of two variables. -/
def block (π : V → I) (M : Matrix V V ℝ) (i j : I) : Matrix {v // π v = i} {v // π v = j} ℝ := M.submatrix Subtype.val Subtype.val

/-- The product along a walk: the covariance with the next variable, times the inverse covariance of that variable, and so on. -/
noncomputable def along (π : V → I) (M : Matrix V V ℝ) : ∀ {i j : I}, G.Walk i j → Matrix {v // π v = i} {v // π v = j} ℝ
  | i, _, .nil => block π M i i
  | i, _, .cons (v := k) _ p => block π M i k * (block π M k k)⁻¹ * along π M p

omit [Fintype V] [DecidableEq V] [Fintype R] [DecidableEq R] [DecidableEq I] in
/-- The part of the graph that is reached from `i` without passing `k` has no entry to anything else than `k`. -/
theorem reach_zero {π : V → I} {Λ : Matrix V V ℝ} (hF : Follows G π Λ) (i k : I) (v w : V) (hv : ∃ q : G.Walk i (π v), k ∉ q.support) (hw : ¬ ∃ q : G.Walk i (π w), k ∉ q.support) (hk : π w ≠ k) : Λ v w = 0 := by
  obtain ⟨q, hq⟩ := hv
  refine hF v w (fun h => hw ?_) fun h => hw ⟨q.concat h, ?_⟩
  · rw [← h]; exact ⟨q, hq⟩
  · rw [SimpleGraph.Walk.support_concat, List.mem_append, List.mem_singleton]
    exact fun h => h.elim hq hk.symm

omit [Fintype R] [DecidableEq R] in
/-- **On a tree the covariance of two variables is a product along the path.** -/
theorem tree_cov (hG : G.IsAcyclic) {π : V → I} {Λ : Matrix V V ℝ} (h : Λ.PosDef) (hF : Follows G π Λ) {i j : I} (p : G.Walk i j) (hp : p.IsPath) : block π Λ⁻¹ i j = along π Λ⁻¹ p := by
  induction p with
  | nil => rfl
  | @cons i k j hik p ih =>
    have hp' := hp
    rw [SimpleGraph.Walk.cons_isPath_iff] at hp
    rw [along, ← ih hp.1]
    ext v w
    have hv : ∃ q : G.Walk i (π v.1), k ∉ q.support := by rw [v.2]; exact ⟨.nil, by simpa using hik.ne'⟩
    have hw : ¬ ∃ q : G.Walk i (π w.1), k ∉ q.support := by
      rw [w.2]
      rintro ⟨q, hq⟩
      have h1 := (hG.subsingleton_path i j).elim q.toPath ⟨.cons hik p, hp'⟩
      have h2 : k ∈ (q.toPath : G.Walk i j).support := by rw [h1]; simp
      exact hq (q.support_bypass_subset_support h2)
    have h3 := separator h (fun v => ∃ q : G.Walk i (π v), k ∉ q.support) (fun v => π v = k) (fun v ⟨q, hq⟩ hk => hq (by rw [← hk]; exact q.end_mem_support))
      (fun v w hv hw hk => reach_zero hF i k v w hv hw hk) hv hw
    rw [Matrix.mul_assoc, Matrix.mul_apply']
    exact h3

omit [Fintype R] [DecidableEq R] [DecidableEq I] in
/-- Two variables that are not connected have no covariance. -/
theorem cov_zero {π : V → I} {Λ : Matrix V V ℝ} (h : Λ.PosDef) (hF : Follows G π Λ) {v w : V} (hvw : ¬ G.Reachable (π v) (π w)) : Λ⁻¹ v w = 0 := by
  have h1 := separator h (fun u => G.Reachable (π v) (π u)) (fun _ => False) (fun _ _ => id) (fun u x hu hx _ => ?_) (SimpleGraph.Reachable.refl _) hvw
  · rw [h1]; exact Finset.sum_eq_zero fun k _ => k.2.elim
  · exact hF u x (fun e => hx (e ▸ hu)) fun e => hx (hu.trans e.reachable)

/-- **The chain rule on a tree**: an entry of `Λ⁻¹ - C`, for a path from the one variable to the other, is the product along the path without the data minus that with the data. If the path meets a variable that is fully observed, the
second product is zero. -/
theorem tree_entry (hG : G.IsAcyclic) {π : V → I} {hid : V → Prop} [DecidablePred hid] {Λ : Matrix V V ℝ} (h : Λ.PosDef) (hF : Follows G π Λ) {v w : V} (p : G.Walk (π v) (π w)) (hp : p.IsPath) :
    (Λ⁻¹ - pad hid (inner hid Λ)⁻¹) v w = along π Λ⁻¹ p ⟨v, rfl⟩ ⟨w, rfl⟩ -
      if h : hid v ∧ hid w then along (fun u : {u // hid u} => π u) (inner hid Λ)⁻¹ p ⟨⟨v, h.1⟩, rfl⟩ ⟨⟨w, h.2⟩, rfl⟩ else 0 := by
  rw [Matrix.sub_apply, ← tree_cov hG h hF p hp, pad]
  congr 1
  split_ifs with h1
  · rw [← tree_cov hG (inner_posDef h) (fun u x => hF u.1 x.1) p hp]; rfl
  · rfl

omit [DecidableEq I] [Fintype V] [DecidableEq V] [DecidableEq R] in
/-- The precision of a factor graph follows `G`, if the residuals of different factors are independent and any two variables of a factor are neighbours. -/
theorem prec_follows {π : V → I} {ρ : R → F} {W : Matrix R R ℝ} {A : Matrix R V ℝ} (h1 : ∀ r s, ρ r ≠ ρ s → W r s = 0)
    (h2 : ∀ r s v w, ρ r = ρ s → A r v ≠ 0 → A s w ≠ 0 → π v = π w ∨ G.Adj (π v) (π w)) : Follows G π (prec W A) := fun v w hne ha => by
  rw [prec, Matrix.mul_apply]
  refine Finset.sum_eq_zero fun s _ => ?_
  rw [Matrix.mul_apply, Finset.sum_mul]
  refine Finset.sum_eq_zero fun r _ => ?_
  rw [transpose_apply]
  by_cases hr : ρ r = ρ s
  · by_cases h3 : A r v = 0
    · rw [h3, zero_mul, zero_mul]
    · by_cases h4 : A s w = 0
      · rw [h4, mul_zero]
      · exact ((h2 r s v w hr h3 h4).elim hne ha).elim
  · rw [h1 r s hr, mul_zero, zero_mul]

end Tree

end Lenticulum.FisherTree
