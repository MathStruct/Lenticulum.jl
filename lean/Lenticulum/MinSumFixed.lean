import Lenticulum.MinSum

/-!
# At a fixed point of min-sum, stationary beliefs give a stationary point of the joint

`vault/Gaussian Graphs/Loopy Message Passing.md`, "Vector variables and wide factors". `MinSum.exact_of_fixed` is stated
with gradients. Here its hypotheses are derived from a fixed point of `MinSum.step` itself.

The conclusion is about **stationary points** of costs, not about expectations. The two agree for Gaussians: `isMean_of_fixed` in `GaussianFixed`. In general
they do not, even on a tree with convex costs: with the priors `x² / 2` and `y² / 2` and the factor `max (x - y) 0 ^ 2 / 2` the stationary point is `(0, 0)` for both, but the
expectation of `x` is about `-0.146` for `exp (-belief)` and `-0.238` for the joint.

* `exact_of_step_fixed_up_to_const`: if the messages are a fixed point of `step` **up to a constant for each message**, are
  differentiable, and every infimum is attained, a point that is stationary for every belief is stationary for the joint. A fixed point of
  Gaussian precisions and linear terms is of this kind, and sometimes no choice of the constants makes the messages equal as functions.
* `exact_of_step_fixed`: the special case of equal functions. `GaussianFixed` has the Gaussian case.
* `exists_isMinOn_cost`: the infimum is attained in finite dimension, for continuous factors that are bounded below and
  continuous cavities that tend to infinity.
-/

open Filter Topology Function

namespace Lenticulum.MinSum

variable {V F : Type*} [DecidableEq V] [Fintype F] [DecidableEq F] {E : V → Type*} {G : Graph F E}
  {M : F → ∀ v, E v → ℝ}

/-- `v` is held, so its entry of `y` does not matter. -/
theorem cost_update_self (f : F) (v : V) (x x' : E v) (y : ∀ v, E v) :
    cost G M f v x (update y v x') = cost G M f v x y := by
  unfold cost
  rw [update_idem]
  congr 1
  exact Finset.sum_congr rfl fun w hw => by rw [update_of_ne (Finset.mem_erase.1 hw).1]

/-- The cost as a function of one other variable. -/
theorem cost_update_of_ne {f : F} {v w : V} (hw : w ∈ G.scope f) (hwv : w ≠ v) (x : E v) (y : ∀ v, E v) (t : E w) :
    cost G M f v x (update y w t) = G.factor f (update (update y v x) w t) + cavity G M f w t +
      ∑ u ∈ ((G.scope f).erase v).erase w, cavity G M f u (y u) := by
  unfold cost
  rw [← Finset.add_sum_erase _ _ (Finset.mem_erase.2 ⟨hwv, hw⟩), update_self, update_comm hwv.symm, ← add_assoc]
  congr 1
  exact Finset.sum_congr rfl fun u hu => by rw [update_of_ne (Finset.mem_erase.1 hu).1]

section Gradients

variable [∀ v, NormedAddCommGroup (E v)] [∀ v, InnerProductSpace ℝ (E v)] [∀ v, CompleteSpace (E v)]
  {p : ∀ v, E v → E v} {g : F → (∀ v, E v) → ∀ v, E v} {m : F → ∀ v, E v → E v}

theorem hasGradientAt_cavity (hp : ∀ v x, HasGradientAt (G.prior v) (p v x) x)
    (hm : ∀ f, ∀ v ∈ G.scope f, ∀ x, HasGradientAt (M f v) (m f v x) x) (f : F) (w : V) (x : E w) :
    HasGradientAt (cavity G M f w) (p w x + ∑ k with k ≠ f ∧ w ∈ G.scope k, m k w x) x := by
  rw [hasGradientAt_iff_hasFDerivAt, map_add, map_sum]
  exact (hp w x).hasFDerivAt.add (HasFDerivAt.fun_sum fun k hk => (hm k w (Finset.mem_filter.1 hk).2.2 x).hasFDerivAt)

/-- **At a fixed point of `step`, up to constants, stationary beliefs give a stationary point of the joint.** `p`, `g` and `m` are the gradients of the priors, the factors
and the messages. `hatt` says that the infima are attained, `hmono` holds for convex factors, and `hcav` for strictly convex cavities. If
`μ v` is a stationary point of each belief, `μ` is one of the joint. -/
theorem exact_of_step_fixed_up_to_const (hfix : ∀ f, ∀ v ∈ G.scope f, ∃ c : ℝ, ∀ x, step G M f v x = M f v x + c)
    (hatt : ∀ f, ∀ v ∈ G.scope f, ∀ x, ∃ y, ∀ y', cost G M f v x y ≤ cost G M f v x y')
    (hp : ∀ v x, HasGradientAt (G.prior v) (p v x) x)
    (hg : ∀ f y, ∀ v ∈ G.scope f, HasGradientAt (fun x => G.factor f (update y v x)) (g f y v) (y v))
    (hm : ∀ f, ∀ v ∈ G.scope f, ∀ x, HasGradientAt (M f v) (m f v x) x)
    (hmono : ∀ f y z, 0 ≤ ∑ v ∈ G.scope f, inner ℝ (g f y v - g f z v) (y v - z v))
    (hcav : ∀ f, ∀ v ∈ G.scope f, ∀ x x', x ≠ x' →
      0 < inner ℝ ((p v x + ∑ k with k ≠ f ∧ v ∈ G.scope k, m k v x) -
        (p v x' + ∑ k with k ≠ f ∧ v ∈ G.scope k, m k v x')) (x - x'))
    {μ : ∀ v, E v} (hμ : ∀ v, p v (μ v) + ∑ f with v ∈ G.scope f, m f v (μ v) = 0) (v : V) :
    p v (μ v) + ∑ f with v ∈ G.scope f, g f μ v = 0 := by
  refine exact_of_fixed (scope := G.scope) (fun f y z hyz v hv => ?_) hmono hcav (fun f v hv x => ?_) hμ v
  · have h1 : (fun x => G.factor f (update y v x)) = fun x => G.factor f (update z v x) := funext fun x =>
      G.factor_congr f _ _ fun w hw => by
        by_cases h : w = v
        · subst h; simp
        · rw [update_of_ne h, update_of_ne h, hyz w hw]
    have h2 := hg f y v hv
    rw [h1, hyz v hv] at h2
    exact h2.unique (hg f z v hv)
  obtain ⟨y, hy⟩ := hatt f v hv x
  obtain ⟨c, hc⟩ := hfix f v hv
  have hbdd : ∀ x', BddBelow (Set.range (cost G M f v x')) := fun x' => by
    obtain ⟨y', hy'⟩ := hatt f v hv x'
    exact ⟨_, by rintro _ ⟨u, rfl⟩; exact hy' u⟩
  have hMx : M f v x = cost G M f v x y - c := by
    rw [eq_sub_iff_add_eq, ← hc x]; exact le_antisymm (ciInf_le (hbdd x) y) (le_ciInf hy)
  set z := update y v x with hz
  have hzv : z v = x := by simp [hz]
  refine ⟨z, hzv, ?_, fun w hw hwv => ?_⟩
  · -- the envelope theorem: the cost at `y` lies above the message and touches it at `x`
    have h1 : HasGradientAt (fun x' => G.factor f (update z v x')) (g f z v) x := by
      have := hg f z v hv; rwa [hzv] at this
    have h2 : IsLocalMin (fun x' => G.factor f (update z v x') - M f v x') x := .of_forall fun x' => by
      have h3 : M f v x' + c ≤ cost G M f v x' y := by rw [← hc x']; exact ciInf_le (hbdd x') y
      simp only [hz, update_idem]
      rw [hMx]
      unfold cost at h3 ⊢
      linarith
    have h3 := h2.hasFDerivAt_eq_zero (h1.hasFDerivAt.sub (hm f v hv x).hasFDerivAt)
    rw [← map_sub] at h3
    exact (sub_eq_zero.1 ((InnerProductSpace.toDual ℝ (E v)).map_eq_zero_iff.1 h3)).symm
  · have h1 : IsLocalMin (fun t => G.factor f (update z w t) + cavity G M f w t) (y w) := .of_forall fun t => by
      have h2 := hy (update y w t)
      have h3 := cost_update_of_ne (M := M) hw hwv x y (y w)
      rw [update_eq_self] at h3
      rw [h3, cost_update_of_ne hw hwv x y t] at h2
      simp only
      linarith
    have hzw : z w = y w := by rw [hz, update_of_ne hwv]
    have h2 := hg f z w hw
    rw [hzw] at h2
    have h3 := h1.hasFDerivAt_eq_zero (h2.hasFDerivAt.add (hasGradientAt_cavity hp hm f w (y w)).hasFDerivAt)
    rw [← map_add] at h3
    rw [hzw]
    exact (InnerProductSpace.toDual ℝ (E w)).map_eq_zero_iff.1 h3

/-- The special case of messages that `step` reproduces as functions, constants included. -/
theorem exact_of_step_fixed (hfix : ∀ f, ∀ v ∈ G.scope f, ∀ x, step G M f v x = M f v x)
    (hatt : ∀ f, ∀ v ∈ G.scope f, ∀ x, ∃ y, ∀ y', cost G M f v x y ≤ cost G M f v x y')
    (hp : ∀ v x, HasGradientAt (G.prior v) (p v x) x)
    (hg : ∀ f y, ∀ v ∈ G.scope f, HasGradientAt (fun x => G.factor f (update y v x)) (g f y v) (y v))
    (hm : ∀ f, ∀ v ∈ G.scope f, ∀ x, HasGradientAt (M f v) (m f v x) x)
    (hmono : ∀ f y z, 0 ≤ ∑ v ∈ G.scope f, inner ℝ (g f y v - g f z v) (y v - z v))
    (hcav : ∀ f, ∀ v ∈ G.scope f, ∀ x x', x ≠ x' →
      0 < inner ℝ ((p v x + ∑ k with k ≠ f ∧ v ∈ G.scope k, m k v x) -
        (p v x' + ∑ k with k ≠ f ∧ v ∈ G.scope k, m k v x')) (x - x'))
    {μ : ∀ v, E v} (hμ : ∀ v, p v (μ v) + ∑ f with v ∈ G.scope f, m f v (μ v) = 0) (v : V) :
    p v (μ v) + ∑ f with v ∈ G.scope f, g f μ v = 0 :=
  exact_of_step_fixed_up_to_const (fun f v hv => ⟨0, fun x => by rw [hfix f v hv x, add_zero]⟩) hatt hp hg hm hmono hcav hμ v

end Gradients

/-- **The infimum is attained** in finite dimension: a continuous factor, bounded below by `L`, and continuous cavities that
tend to infinity. -/
theorem exists_isMinOn_cost [∀ v, NormedAddCommGroup (E v)] [∀ v, ProperSpace (E v)] {f : F} {v : V} {L : ℝ}
    (hf : Continuous (G.factor f)) (hL : ∀ y, L ≤ G.factor f y)
    (hc : ∀ w ∈ (G.scope f).erase v, Continuous (cavity G M f w) ∧ Tendsto (cavity G M f w) (cocompact (E w)) atTop)
    (x : E v) : ∃ y, ∀ y', cost G M f v x y ≤ cost G M f v x y' := by
  set S := (G.scope f).erase v with hS
  have hmin : ∀ w, ∃ b, w ∈ S → ∀ t, b ≤ cavity G M f w t := fun w => by
    by_cases hw : w ∈ S
    · obtain ⟨t, ht⟩ := (hc w hw).1.exists_forall_le (hc w hw).2
      exact ⟨_, fun _ => ht⟩
    · exact ⟨0, fun h => absurd h hw⟩
  choose b hb using hmin
  set K : ℝ := cost G M f v x 0 - L - ∑ w ∈ S, b w with hK
  -- outside the scope the entries are set to zero
  set B : Set (∀ w, E w) := Set.univ.pi fun w => if w ∈ S then {t | cavity G M f w t ≤ K + b w} else {0} with hB
  have hBc : IsCompact B := isCompact_univ_pi fun w => by
    split_ifs with hw
    · obtain ⟨C, hC, hsub⟩ := mem_cocompact.1 ((hc w hw).2.eventually (eventually_gt_atTop (K + b w)))
      refine hC.of_isClosed_subset (isClosed_le (hc w hw).1 continuous_const) fun t ht => ?_
      by_contra h
      have h1 : K + b w < cavity G M f w t := hsub h
      exact absurd ht (not_le.2 h1)
    · exact isCompact_singleton
  have hin : ∀ y, cost G M f v x y ≤ cost G M f v x 0 → (fun w => if w ∈ S then y w else 0) ∈ B := fun y hy w _ => by
    by_cases hw : w ∈ S
    · simp only [hw, ↓reduceIte, Set.mem_ofPred_eq]
      have h1 : ∑ u ∈ S.erase w, b u ≤ ∑ u ∈ S.erase w, cavity G M f u (y u) :=
        Finset.sum_le_sum fun u hu => hb u (Finset.mem_of_mem_erase hu) _
      have h2 := Finset.add_sum_erase S b hw
      have h3 := Finset.add_sum_erase S (fun u => cavity G M f u (y u)) hw
      have h4 := hL (update y v x)
      have h5 : cost G M f v x y = G.factor f (update y v x) + ∑ u ∈ S, cavity G M f u (y u) := rfl
      linarith
    · simp [hw]
  have hsame : ∀ y, cost G M f v x (fun w => if w ∈ S then y w else 0) = cost G M f v x y := fun y => by
    unfold cost
    congr 1
    · refine G.factor_congr f _ _ fun w hw => ?_
      by_cases h : w = v
      · subst h; simp
      · rw [update_of_ne h, update_of_ne h]
        exact ite_eq_left (Finset.mem_erase.2 ⟨h, hw⟩)
    · exact Finset.sum_congr rfl fun w hw => congrArg _ (ite_eq_left hw)
  have hcont : ContinuousOn (cost G M f v x) B := by
    refine (Continuous.add (hf.comp (continuous_id.update v continuous_const)) ?_).continuousOn
    exact continuous_finsetSum _ fun w hw => (hc w hw).1.comp (continuous_apply w)
  obtain ⟨y, -, hy⟩ := hBc.exists_isMinOn ⟨_, hin 0 le_rfl⟩ hcont
  refine ⟨y, fun y' => ?_⟩
  rcases le_total (cost G M f v x y') (cost G M f v x 0) with h | h
  · exact (hy (hin y' h)).trans_eq (hsame y')
  · exact ((hy (hin 0 le_rfl)).trans_eq (hsame 0)).trans h

end Lenticulum.MinSum
