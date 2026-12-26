import Lenticulum.DampingTogether

/-!
# Sweeps that update one message at a time

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `DampingTogether.lean`. The theorems before this file update all messages at once, from the messages of the sweep before. Here one message is
updated at a time, and the next update already uses it.

* `rounds`: an abstract form. If all eigenvalues of a linear map have a real part below one, single damped updates of its components tend to zero for every small damping, in every order, also when the order changes from round to round.
* `precisions_single`: the precisions converge from zero to the same limit as with full sweeps, if every message is updated again and again. No order, no damping and no condition on the couplings is needed.
* `single_converge`: on every graph, if full damped sweeps of the potentials converge at the limit of the precisions, then single updates of precisions and potentials together converge for every small damping.
* `one_at_a_time`: this under the condition of `damping_vector`, with the means.
* `order_matters`: an example that meets the condition, with an order in which the updates do not converge without damping.
-/

open Matrix Filter Topology
open scoped ComplexOrder MatrixOrder

namespace Lenticulum.SingleUpdates

open GraphExistence GraphMeans MeanConvergence DampingVector DampingTogether

/-! ### Rounds of single updates -/

section Rounds

variable {E : Type*} [NormedAddCommGroup E]

/-- **The first two orders of a run of `r` single updates**, with constants `D` and `K` that depend only on `r` and on the bound `b` for the steps `Q i`: the run differs from its start by the order `η`, and from the start minus `η`
times the sum of the steps by the order `η ^ 2`. The errors `d i` are at most `ε` times one plus the size of the vector. -/
theorem run {b : ℝ} (hb : 0 ≤ b) (r : ℕ) : ∃ D K : ℝ, 0 ≤ D ∧ 0 ≤ K ∧ ∀ (η ε : ℝ) (Q : ℕ → E → E) (e d : ℕ → E) (a : ℝ → E → E), 0 ≤ η → η ≤ 1 → 0 ≤ ε → ε ≤ 1 → (∀ i v w, Q i (v - w) = Q i v - Q i w) → (∀ i v, ‖Q i v‖ ≤ b * ‖v‖) →
    (∀ v w, a η (v + w) = a η v + a η w) → (∀ v w, a η (v - w) = a η v - a η w) → (∀ v, ‖a η v‖ = η * ‖v‖) → (∀ i < r, e (i + 1) = e i - a η (Q i (e i)) + d i) → (∀ i < r, ‖d i‖ ≤ ε * (1 + ‖e i‖)) →
    ‖e r - e 0‖ ≤ D * (η * ‖e 0‖ + ε * (1 + ‖e 0‖)) ∧ ‖e r - (e 0 - a η (∑ i ∈ Finset.range r, Q i (e 0)))‖ ≤ K * (η ^ 2 * ‖e 0‖ + ε * (1 + ‖e 0‖)) := by
  induction r with
  | zero =>
    refine ⟨0, 0, le_rfl, le_rfl, fun η ε Q e d a _ _ _ _ _ _ _ a2 _ _ _ => ?_⟩
    have h : a η 0 = 0 := by have := a2 0 0; rwa [sub_zero, sub_self] at this
    simp [h]
  | succ r ih =>
    obtain ⟨D, K, hD, hK, H⟩ := ih
    refine ⟨(2 + b) * D + b + 1, K + b * D + 1 + 2 * D, by positivity, by positivity, fun η ε Q e d a h0 h1 e0 e1 q1 q2 a1 a2 a3 hs hd => ?_⟩
    obtain ⟨b1, b2⟩ := H η ε Q e d a h0 h1 e0 e1 q1 q2 a1 a2 a3 (fun i hi => hs i (by omega)) fun i hi => hd i (by omega)
    have hs := hs r (by omega)
    have hd := hd r (by omega)
    obtain ⟨u, hu⟩ : ∃ u, u = ‖e 0‖ := ⟨_, rfl⟩
    have u0 : 0 ≤ u := by rw [hu]; exact norm_nonneg _
    rw [← hu] at b1 b2 ⊢
    have b3 : ‖e r‖ ≤ u + ‖e r - e 0‖ := by rw [hu]; have := norm_add_le (e 0) (e r - e 0); rwa [add_sub_cancel] at this
    obtain ⟨p, hp⟩ : ∃ p, p = ‖e r - e 0‖ := ⟨_, rfl⟩
    have p0 : 0 ≤ p := by rw [hp]; exact norm_nonneg _
    rw [← hp] at b1 b3
    have hd' : ‖d r‖ ≤ ε * (1 + u) + ε * p := hd.trans (by nlinarith)
    have ep : ε * p ≤ p := mul_le_of_le_one_left p0 e1
    constructor
    · have c1 : e (r + 1) - e 0 = (e r - e 0) - a η (Q r (e r)) + d r := by rw [hs]; abel
      have c2 : ‖a η (Q r (e r))‖ ≤ η * (b * u) + b * p := by
        rw [a3]
        have := mul_le_mul_of_nonneg_left ((q2 r (e r)).trans (mul_le_mul_of_nonneg_left b3 hb)) h0
        have h3 : η * (b * p) ≤ b * p := mul_le_of_le_one_left (by positivity) h1
        linarith
      have c3 := (norm_add_le ((e r - e 0) - a η (Q r (e r))) (d r)).trans (add_le_add (norm_sub_le _ _) hd')
      rw [← c1, ← hp] at c3
      have c4 := mul_le_mul_of_nonneg_left b1 (by linarith : 0 ≤ 2 + b)
      have c5 : 0 ≤ b * (ε * (1 + u)) := by positivity
      have c6 : 0 ≤ η * u := by positivity
      linarith
    · have c1 : e (r + 1) - (e 0 - a η (∑ i ∈ Finset.range (r + 1), Q i (e 0))) = (e r - (e 0 - a η (∑ i ∈ Finset.range r, Q i (e 0)))) - a η (Q r (e r - e 0)) + d r := by
        rw [hs, Finset.sum_range_succ, a1, q1, a2]; abel
      have c2 : ‖a η (Q r (e r - e 0))‖ ≤ b * (D * (η ^ 2 * u + ε * (1 + u))) := by
        rw [a3]
        have h2 := q2 r (e r - e 0)
        rw [← hp] at h2
        have h3 := mul_le_mul_of_nonneg_left (h2.trans (mul_le_mul_of_nonneg_left b1 hb)) h0
        have h4 : 0 ≤ (1 - η) * (b * (D * (ε * (1 + u)))) := mul_nonneg (by linarith) (by positivity)
        linarith
      have c3 := (norm_add_le ((e r - (e 0 - a η (∑ i ∈ Finset.range r, Q i (e 0)))) - a η (Q r (e r - e 0))) (d r)).trans (add_le_add (norm_sub_le _ _) hd')
      rw [← c1] at c3
      have c4 : ε * p ≤ 2 * D * (ε * (1 + u)) := by
        have h2 := mul_le_mul_of_nonneg_left b1 e0
        have h3 : ε * (η * u) ≤ ε * (1 + u) := mul_le_mul_of_nonneg_left (by nlinarith) e0
        have h4 : ε * (ε * (1 + u)) ≤ ε * (1 + u) := mul_le_of_le_one_left (by positivity) e1
        have h5 := mul_le_mul_of_nonneg_left (add_le_add h3 h4) hD
        linarith
      have c5 : 0 ≤ (1 + 2 * D) * (η ^ 2 * u) := by positivity
      linarith

variable [NormedSpace ℂ E] [FiniteDimensional ℂ E] {J : Type*} [Fintype J]

/-- **Single updates in rounds.** The maps `P a` split a vector into components, and one update moves one component of `e` towards `f e`, with the damping `η`. In each round of `card J` updates every component has its turn once, in any
order. If all eigenvalues of `f` have a real part below one, the updates tend to zero for every small damping, also with errors `d` that are small compared with one plus the size of the vector. The bound `η₀` for the damping does not
depend on the orders. -/
theorem rounds {P : J → Module.End ℂ E} (hP : ∀ v, ∑ a, P a v = v) {f : Module.End ℂ E} (hf : ∀ z, f.HasEigenvalue z → z.re < 1) : ∃ η₀ > 0, ∀ η : ℝ, 0 < η → η < η₀ →
    ∀ j : ℕ → J, (∀ k, Function.Bijective fun i : Fin (Fintype.card J) => j (k * Fintype.card J + i)) → ∀ (e d : ℕ → E) (δ : ℕ → ℝ), Tendsto δ atTop (𝓝 0) → (∀ τ, ‖d τ‖ ≤ δ τ * (1 + ‖e τ‖)) →
      (∀ τ, e (τ + 1) = e τ + (η : ℂ) • P (j τ) (f (e τ) - e τ) + d τ) → Tendsto e atTop (𝓝 0) := by
  rcases isEmpty_or_nonempty J with hJ | hJ
  · have h0 : ∀ v : E, v = 0 := fun v => by rw [← hP v]; simp
    exact ⟨1, one_pos, fun η _ _ j _ e d δ _ _ _ => (hJ.false (j 0)).elim⟩
  obtain ⟨n, hn⟩ : ∃ n, n = Fintype.card J := ⟨_, rfl⟩
  have n0 : 0 < n := hn ▸ Fintype.card_pos
  -- the contraction of a small full step
  obtain ⟨η₂, h2, H⟩ := damp_converge (E := E) (g := f) (f := f) (p := 0) (fun v => by simp) hf
  obtain ⟨η₁, hη₁⟩ : ∃ η₁, η₁ = η₂ / 2 := ⟨_, rfl⟩
  have p1 : 0 < η₁ := by linarith
  obtain ⟨g, hg⟩ : ∃ g : Module.End ℂ E, g = (1 - (η₁ : ℂ)) • 1 + (η₁ : ℂ) • f := ⟨_, rfl⟩
  have hg0 : ∀ v, Tendsto (fun k => (g ^ k) v) atTop (𝓝 0) := hg ▸ (damp_iff (E := E) (g := f) (f := f) (p := 0) (fun v => by simp) η₁).1 (H η₁ p1 (by linarith))
  obtain ⟨W, C, hC1, w1, hC, w2, wa, w3⟩ := adapted hg0
  have C0 : 0 < C := by linarith
  have w0 : ∀ v, 0 ≤ W v := fun v => (norm_nonneg v).trans (w1 v)
  -- the steps
  obtain ⟨Q, hQ⟩ : ∃ Q : J → Module.End ℂ E, Q = fun a => P a ∘ₗ (1 - f) := ⟨_, rfl⟩
  have hQ' : ∀ a v, Q a v = P a (v - f v) := fun a v => by rw [hQ]; rfl
  obtain ⟨b, hb⟩ : ∃ b : ℝ, b = ∑ a, ‖LinearMap.toContinuousLinearMap (Q a)‖ := ⟨_, rfl⟩
  have b0 : 0 ≤ b := by rw [hb]; exact Finset.sum_nonneg fun _ _ => norm_nonneg _
  have hQb : ∀ a v, ‖Q a v‖ ≤ b * ‖v‖ := fun a v => ((LinearMap.toContinuousLinearMap (Q a)).le_opNorm v).trans
    (mul_le_mul_of_nonneg_right (hb ▸ Finset.single_le_sum (f := fun a => ‖LinearMap.toContinuousLinearMap (Q a)‖) (fun _ _ => norm_nonneg _) (Finset.mem_univ a)) (norm_nonneg v))
  choose D K hD hK R using fun r => run (E := E) b0 r
  obtain ⟨α, hα⟩ : ∃ α, α = 1 / (2 * C * η₁) := ⟨_, rfl⟩
  have α0 : 0 < α := by rw [hα]; positivity
  obtain ⟨L, hL⟩ : ∃ L, L = C * K n + 1 := ⟨_, rfl⟩
  have L0 : 0 < L := by rw [hL]; have := mul_nonneg C0.le (hK n); linarith
  refine ⟨min (min 1 η₁) (min (α / (4 * L)) (1 / α)), by positivity, fun η h0 h1 j hj e d δ hδ hd he => ?_⟩
  rw [lt_min_iff, lt_min_iff, lt_min_iff] at h1
  obtain ⟨⟨h1, h3⟩, h4, h5⟩ := h1
  have h4 : η * L ≤ α / 4 := by rw [lt_div_iff₀ (by positivity)] at h4; linarith
  have h5 : η * α ≤ 1 := by rw [lt_div_iff₀ α0] at h5; exact h5.le
  -- the errors of one round
  obtain ⟨ε, hε⟩ : ∃ ε : ℕ → ℝ, ε = fun k => ∑ i ∈ Finset.range n, |δ (k * n + i)| := ⟨_, rfl⟩
  have ε0 : ∀ k, 0 ≤ ε k := fun k => by rw [hε]; exact Finset.sum_nonneg fun _ _ => abs_nonneg _
  have εt : Tendsto ε atTop (𝓝 0) := by
    have : Tendsto ε atTop (𝓝 (∑ i ∈ Finset.range n, (0 : ℝ))) := by
      rw [hε]
      refine tendsto_finsetSum _ fun i _ => ?_
      have h6 : Tendsto (fun k => k * n + i) atTop atTop := tendsto_atTop_mono (fun k => (Nat.le_mul_of_pos_right k n0).trans (Nat.le_add_right _ i)) tendsto_id
      simpa using (hδ.comp h6).abs
    simpa using this
  have hεd : ∀ k, ∀ i < n, ‖d (k * n + i)‖ ≤ ε k * (1 + ‖e (k * n + i)‖) := fun k i hi => (hd _).trans (mul_le_mul_of_nonneg_right ((le_abs_self _).trans
    (by rw [hε]; exact Finset.single_le_sum (f := fun i => |δ (k * n + i)|) (fun _ _ => abs_nonneg _) (Finset.mem_range.2 hi))) (by positivity))
  have hrun : ∀ k r, r ≤ n → ε k ≤ 1 → ‖e (k * n + r) - e (k * n)‖ ≤ D r * (η * ‖e (k * n)‖ + ε k * (1 + ‖e (k * n)‖)) ∧
      ‖e (k * n + r) - (e (k * n) - (η : ℂ) • (∑ i ∈ Finset.range r, Q (j (k * n + i)) (e (k * n))))‖ ≤ K r * (η ^ 2 * ‖e (k * n)‖ + ε k * (1 + ‖e (k * n)‖)) := fun k r hr h6 =>
    R r η (ε k) (fun i => Q (j (k * n + i))) (fun i => e (k * n + i)) (fun i => d (k * n +
        i)) (fun x v => (x : ℂ) • v) h0.le h1.le (ε0 k) h6 (fun i v w => map_sub _ _ _) (fun i v => hQb _ v) (fun v w => smul_add _ _ _) (fun v w => smul_sub _ _ _)
      (fun v => by rw [norm_smul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos h0]) (fun i _ => by
        rw [← add_assoc, he, hQ', ← neg_sub (f (e (k * n + i))) (e (k * n + i)), map_neg, smul_neg, sub_neg_eq_add]) fun i hi => hεd k i (by omega)
  have hsum : ∀ k v, ∑ i ∈ Finset.range n, Q (j (k * n + i)) v = v - f v := fun k v => by
    rw [Finset.sum_range]
    subst hn
    rw [Function.Bijective.sum_comp (hj k) fun a => Q a v]
    simp only [hQ', hP]
  -- one round
  have hstep : ∀ v, W (v - (η : ℂ) • (v - f v)) ≤ (1 - η * α) * W v := fun v => by
    have e1 : v - (η : ℂ) • (v - f v) = ((1 - η / η₁ : ℝ) : ℂ) • v + ((η / η₁ : ℝ) : ℂ) • g v := by
      have hc : (η₁ : ℂ) ≠ 0 := by exact_mod_cast p1.ne'
      rw [hg]; simp only [LinearMap.add_apply, LinearMap.smul_apply, one_apply_eq_self, smul_add, smul_smul]; push_cast
      rw [div_mul_cancel₀ _ hc, ← add_assoc, ← add_smul, show (1 - (η : ℂ) / η₁ + η / η₁ * (1 - η₁)) = 1 - η by field_simp; ring]; module
    have q0 : 0 ≤ η / η₁ := by positivity
    have q1 : η / η₁ ≤ 1 := by rw [div_le_one p1]; exact h3.le
    rw [e1]
    refine (w2 _ _).trans ?_
    rw [wa, wa, Complex.norm_real, Complex.norm_real, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg q0, abs_of_nonneg (by linarith : 0 ≤ 1 - η / η₁)]
    have h6 := mul_le_mul_of_nonneg_left (w3 v) q0
    have h7 : η * α = η / η₁ * (1 / (2 * C)) := by rw [hα]; field_simp
    rw [h7]; linarith
  have hround : ∀ᶠ k in atTop, W (e ((k + 1) * n)) ≤ (1 - η * α / 2) * W (e (k * n)) + L * ε k := by
    have h6 : ∀ᶠ k in atTop, L * ε k < η * α / 4 := by
      have := εt.const_mul L
      rw [mul_zero] at this
      exact this.eventually (gt_mem_nhds (by positivity))
    filter_upwards [h6, εt.eventually (gt_mem_nhds one_pos)] with k k1 k2
    obtain ⟨-, k3⟩ := hrun k n le_rfl k2.le
    rw [hsum] at k3
    obtain ⟨u, hu⟩ : ∃ u, u = e (k * n) := ⟨_, rfl⟩
    rw [← hu] at k3 ⊢
    have k4 := w2 (u - (η : ℂ) • (u - f u)) (e (k * n + n) - (u - (η : ℂ) • (u - f u)))
    rw [add_sub_cancel] at k4
    have k5 : W (e (k * n + n) - (u - (η : ℂ) • (u - f u))) ≤ L * (η ^ 2 * W u + ε k * (1 + W u)) := by
      refine (hC _).trans ((mul_le_mul_of_nonneg_left k3 C0.le).trans ?_)
      rw [← mul_assoc]
      have h7 := w1 u
      have h8 := ε0 k
      refine mul_le_mul (by linarith) (add_le_add (mul_le_mul_of_nonneg_left h7 (sq_nonneg η)) (mul_le_mul_of_nonneg_left (by linarith) h8)) (by positivity) L0.le
    have k6 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h4 h0.le) (w0 u)
    have k7 := mul_le_mul_of_nonneg_right k1.le (w0 u)
    rw [show (k + 1) * n = k * n + n by ring]
    linarith [hstep u]
  have hW : Tendsto (fun k => W (e (k * n))) atTop (𝓝 0) := shrink (a := fun k => W (e (k * n))) (q := 1 - η * α / 2) (by linarith) (by linarith [mul_pos h0 α0]) (fun k => w0 _) (by simpa using εt.const_mul L) hround
  have hE : Tendsto (fun k => ‖e (k * n)‖) atTop (𝓝 0) := squeeze_zero (fun k => norm_nonneg _) (fun k => w1 _) hW
  -- inside the rounds
  obtain ⟨M, hM⟩ : ∃ M, M = ∑ r ∈ Finset.range n, D r := ⟨_, rfl⟩
  have hin : ∀ᶠ k in atTop, ∀ r < n, ‖e (k * n + r)‖ ≤ ‖e (k * n)‖ + M * (η * ‖e (k * n)‖ + ε k * (1 + ‖e (k * n)‖)) := by
    filter_upwards [εt.eventually (gt_mem_nhds one_pos)] with k k2 r hr
    have h6 := (hrun k r hr.le k2.le).1
    have h7 : D r ≤ M := by rw [hM]; exact Finset.single_le_sum (fun r _ => hD r) (Finset.mem_range.2 hr)
    have h8 : 0 ≤ η * ‖e (k * n)‖ + ε k * (1 + ‖e (k * n)‖) := add_nonneg (by positivity) (mul_nonneg (ε0 k) (by positivity))
    have h9 := norm_add_le (e (k * n)) (e (k * n + r) - e (k * n))
    rw [add_sub_cancel] at h9
    linarith [mul_le_mul_of_nonneg_right h7 h8]
  have hdiv : Tendsto (fun τ => τ / n) atTop atTop := Nat.tendsto_div_const_atTop n0.ne'
  have hB : Tendsto (fun k => ‖e (k * n)‖ + M * (η * ‖e (k * n)‖ + ε k * (1 + ‖e (k * n)‖))) atTop (𝓝 0) := by
    have := hE.add (((hE.const_mul η).add (εt.mul (hE.const_add 1))).const_mul M)
    simpa using this
  rw [tendsto_zero_iff_norm_tendsto_zero]
  refine squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) ?_ (hB.comp hdiv)
  filter_upwards [hdiv.eventually hin] with τ hτ
  have h6 := hτ (τ % n) (Nat.mod_lt _ n0)
  rwa [Nat.div_add_mod'] at h6

end Rounds

/-! ### One message -/

section Put

variable {ι : Type*} [DecidableEq ι] {A B : ι → Type*}

/-- `X` with the message `a` taken from `Y`. The messages `inl i` and `inr i` are the two messages of the edge `i`. -/
def put (a : ι ⊕ ι) (X Y : (∀ i, A i) × (∀ i, B i)) : (∀ i, A i) × (∀ i, B i) :=
  match a with
  | .inl i => (Function.update X.1 i (Y.1 i), X.2)
  | .inr i => (X.1, Function.update X.2 i (Y.2 i))

theorem le_put [∀ i, PartialOrder (A i)] [∀ i, PartialOrder (B i)] (a : ι ⊕ ι) {X Y : (∀ i, A i) × (∀ i, B i)} (h : X ≤ Y) : X ≤ put a X Y ∧ put a X Y ≤ Y := by
  rcases a with i | i
  · exact ⟨⟨le_update_iff.2 ⟨h.1 i, fun _ _ => le_rfl⟩, le_rfl⟩, ⟨update_le_iff.2 ⟨le_rfl, fun k _ => h.1 k⟩, h.2⟩⟩
  · exact ⟨⟨le_rfl, le_update_iff.2 ⟨h.2 i, fun _ _ => le_rfl⟩⟩, ⟨h.1, update_le_iff.2 ⟨le_rfl, fun k _ => h.2 k⟩⟩⟩

end Put

/-! ### The graph -/

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I}
variable {S : ∀ v, Matrix (m v) (m v) ℂ} {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {x : Messages m s t}

omit [Fintype I] in
/-- **The precisions converge from zero when one message is updated at a time**, to the limit `x` of the full sweeps, if every message is updated again and again. The order is arbitrary. -/
theorem precisions_single (hx : next S R x = x) (h0 : 0 ≤ x) (hp : ∀ v, (S v - load x v).PosDef) (hl : Tendsto (fun k => (next S R)^[k] 0) atTop (𝓝 x)) {j : ℕ → ι ⊕ ι} (hj : ∀ a T, ∃ τ, T ≤ τ ∧ j τ = a) {X : ℕ → Messages m s t}
    (X0 : X 0 = 0) (hX : ∀ τ, X (τ + 1) = put (j τ) (X τ) (next S R (X τ))) : Tendsto X atTop (𝓝 x) := by
  have hb : ∀ τ, 0 ≤ X τ ∧ X τ ≤ next S R (X τ) ∧ X τ ≤ x := fun τ => by
    induction τ with
    | zero => rw [X0]; exact ⟨le_rfl, next_nonneg le_rfl (belief_pos hp h0), h0⟩
    | succ τ ih =>
      obtain ⟨a1, a2, a3⟩ := ih
      obtain ⟨b1, b2⟩ := le_put (j τ) a2
      rw [← hX] at b1 b2
      have b3 : X (τ + 1) ≤ x := b2.trans ((next_mono h0 hp a3).trans_eq hx)
      exact ⟨a1.trans b1, b2.trans (next_mono (a1.trans b1) (belief_pos hp b3) b1), b3⟩
  have hm : Monotone X := monotone_nat_of_le_succ fun τ => by rw [hX]; exact (le_put (j τ) (hb τ).2.1).1
  -- after some time the messages are above those of `k` full sweeps
  have hk : ∀ k, ∃ T, ∀ τ, T ≤ τ → (next S R)^[k] 0 ≤ X τ := fun k => by
    induction k with
    | zero => exact ⟨0, fun τ _ => (hb τ).1⟩
    | succ k ih =>
      obtain ⟨T, hT⟩ := ih
      choose τ h1 h2 using fun a => hj a T
      have h3 : ∀ a, (next S R)^[k + 1] 0 ≤ next S R (X (τ a)) := fun a => by
        rw [Function.iterate_succ_apply']; exact next_mono (hb _).1 (belief_pos hp (hb _).2.2) (hT _ (h1 a))
      refine ⟨∑ a, (τ a + 1), fun σ hσ => ?_⟩
      have h4 : ∀ a, X (τ a + 1) ≤ X σ := fun a => hm ((Finset.single_le_sum (f := fun a => τ a + 1) (fun _ _ => Nat.zero_le _) (Finset.mem_univ a)).trans hσ)
      refine ⟨fun i => ?_, fun i => ?_⟩
      · refine ((h3 (.inl i)).1 i).trans (le_trans (le_of_eq ?_) ((h4 (.inl i)).1 i))
        rw [hX, h2]; simp [put]
      · refine ((h3 (.inr i)).2 i).trans (le_trans (le_of_eq ?_) ((h4 (.inr i)).2 i))
        rw [hX, h2]; simp [put]
  have h1 : ∀ i, ∃ K, Tendsto (fun τ => (X τ).1 i) atTop (𝓝 K) := fun i => exists_limit (fun τ => (hb τ).1.1 i) (fun τ => (hm (Nat.le_succ τ)).1 i) fun τ => (hb τ).2.2.1 i
  have h2 : ∀ i, ∃ K, Tendsto (fun τ => (X τ).2 i) atTop (𝓝 K) := fun i => exists_limit (fun τ => (hb τ).1.2 i) (fun τ => (hm (Nat.le_succ τ)).2 i) fun τ => (hb τ).2.2.2 i
  choose a ha using h1
  choose b hb' using h2
  have yx : ((a, b) : Messages m s t) ≤ x := ⟨fun i => le_of_tendsto' (ha i) fun τ => (hb τ).2.2.1 i, fun i => le_of_tendsto' (hb' i) fun τ => (hb τ).2.2.2 i⟩
  have xy : x ≤ ((a, b) : Messages m s t) := by
    have h3 : ∀ k, (next S R)^[k] 0 ≤ ((a, b) : Messages m s t) := fun k => by
      obtain ⟨T, hT⟩ := hk k
      exact ⟨fun i => ge_of_tendsto (ha i) (eventually_atTop.2 ⟨T, fun τ h => (hT τ h).1 i⟩), fun i => ge_of_tendsto (hb' i) (eventually_atTop.2 ⟨T, fun τ h => (hT τ h).2 i⟩)⟩
    exact ⟨fun i => le_of_tendsto' ((tendsto_pi_nhds.1 ((continuous_fst.tendsto x).comp hl)) i) fun k => (h3 k).1 i, fun i => le_of_tendsto' ((tendsto_pi_nhds.1 ((continuous_snd.tendsto x).comp hl)) i) fun k => (h3 k).2 i⟩
  rw [← le_antisymm yx xy]
  exact (tendsto_pi_nhds.2 ha).prodMk_nhds (tendsto_pi_nhds.2 hb')

/-- One component of the potentials. -/
def pick (a : ι ⊕ ι) : Module.End ℂ (Potentials m s t) where
  toFun := put a 0
  map_add' v w := by
    rcases a with i | i
    · exact Prod.ext (by simpa [put] using Function.update_add (0 : ∀ i, m (s i) → ℂ) 0 i (v.1 i) (w.1 i)) (by simp [put])
    · exact Prod.ext (by simp [put]) (by simpa [put] using Function.update_add (0 : ∀ i, m (t i) → ℂ) 0 i (v.2 i) (w.2 i))
  map_smul' c v := by
    rcases a with i | i
    · exact Prod.ext (by simpa [put] using Function.update_smul c (0 : ∀ i, m (s i) → ℂ) i (v.1 i)) (by simp [put])
    · exact Prod.ext (by simp [put]) (by simpa [put] using Function.update_smul c (0 : ∀ i, m (t i) → ℂ) i (v.2 i))

omit [Fintype I] [DecidableEq I] [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] in
theorem pick_sum (v : Potentials m s t) : ∑ a, pick a v = v := by
  rw [Fintype.sum_sum_type]
  refine Prod.ext (funext fun k => ?_) (funext fun k => ?_)
  · simp only [Prod.fst_add, Prod.fst_sum, Pi.add_apply, Finset.sum_apply]
    rw [Finset.sum_eq_single k (fun i _ hi => Function.update_of_ne (Ne.symm hi) _ _) (by simp)]
    exact (congrArg₂ (· + ·) (Function.update_self ..) (Finset.sum_eq_zero fun i _ => rfl)).trans (add_zero _)
  · simp only [Prod.snd_add, Prod.snd_sum, Pi.add_apply, Finset.sum_apply]
    refine (congrArg₂ (· + ·) (Finset.sum_eq_zero fun i _ => rfl) (Finset.sum_eq_single k (fun i _ hi => Function.update_of_ne (Ne.symm hi) _ _) (by simp))).trans ((zero_add _).trans ?_)
    exact Function.update_self ..

omit [Fintype I] [DecidableEq I] [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] [Fintype ι] in
theorem put_eq (a : ι ⊕ ι) (v w : Potentials m s t) : put a v w = v + pick a (w - v) := by
  rcases a with i | i
  · refine Prod.ext (funext fun k => ?_) (add_zero _).symm
    change Function.update v.1 i (w.1 i) k = v.1 k + Function.update (0 : ∀ i, m (s i) → ℂ) i (w.1 i - v.1 i) k
    by_cases h : k = i
    · subst h; rw [Function.update_self, Function.update_self, add_sub_cancel]
    · rw [Function.update_of_ne h, Function.update_of_ne h, Pi.zero_apply, add_zero]
  · refine Prod.ext (add_zero _).symm (funext fun k => ?_)
    change Function.update v.2 i (w.2 i) k = v.2 k + Function.update (0 : ∀ i, m (t i) → ℂ) i (w.2 i - v.2 i) k
    by_cases h : k = i
    · subst h; rw [Function.update_self, Function.update_self, add_sub_cancel]
    · rw [Function.update_of_ne h, Function.update_of_ne h, Pi.zero_apply, add_zero]

/-- **The update of one message** `a`: its precision without damping, and its potential with the damping `η`, both from the messages as they are now. -/
noncomputable def single (S : ∀ v, Matrix (m v) (m v) ℂ) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (h : ∀ v, m v → ℂ) (η : ℝ) (a : ι ⊕ ι) (p : Messages m s t × Potentials m s t) : Messages m s t × Potentials m s t :=
  (put a p.1 (next S R p.1), put a p.2 (damp η (nextPot S R h p.1) p.2))

/-- The messages after `τ` updates, where `j` lists the messages in the order of their updates. -/
noncomputable def singles (S : ∀ v, Matrix (m v) (m v) ℂ) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (h : ∀ v, m v → ℂ) (η : ℝ) (j : ℕ → ι ⊕ ι) (p : Messages m s t × Potentials m s t) : ℕ → Messages m s t × Potentials m s t
  | 0 => p
  | τ + 1 => single S R h η (j τ) (singles S R h η j p τ)

/-- **In rounds**: each block of as many updates as there are messages updates every message once. The order can change from round to round. -/
def Rounds (j : ℕ → ι ⊕ ι) : Prop := ∀ k, Function.Bijective fun i : Fin (Fintype.card (ι ⊕ ι)) => j (k * Fintype.card (ι ⊕ ι) + i)

omit [DecidableEq ι] in
theorem Rounds.again {j : ℕ → ι ⊕ ι} (hj : Rounds j) (a : ι ⊕ ι) (T : ℕ) : ∃ τ, T ≤ τ ∧ j τ = a := by
  obtain ⟨i, hi⟩ := (hj T).2 a
  have : 0 < Fintype.card (ι ⊕ ι) := Fintype.card_pos_iff.2 ⟨a⟩
  exact ⟨_, (Nat.le_mul_of_pos_right T this).trans (Nat.le_add_right _ _), hi⟩

omit [Fintype I] in
/-- If single updates of the potentials with the damping `η` in the order `j` converge at the limit `x` of the precisions, also with errors that are small compared with one plus the size of the vector, then so do single updates of
precisions and potentials together. -/
theorem from_rounds (hx : next S R x = x) (h0 : 0 ≤ x) (hp : ∀ v, (S v - load x v).PosDef) (hl : Tendsto (fun k => (next S R)^[k] 0) atTop (𝓝 x)) {η : ℝ} (h1 : 0 < η) {j : ℕ → ι ⊕ ι} (hj : ∀ a T, ∃ τ, T ≤ τ ∧ j τ = a)
    (H : ∀ (e d : ℕ → Potentials m s t) (δ : ℕ → ℝ), Tendsto δ atTop (𝓝 0) → (∀ τ, ‖d τ‖ ≤ δ τ * (1 + ‖e τ‖)) → (∀ τ, e (τ + 1) = e τ + (η : ℂ) • pick (j τ) (homog S R x (e τ) - e τ) + d τ) → Tendsto e atTop (𝓝 0))
    {h : ∀ v, m v → ℂ} {ν : Potentials m s t} (hν : nextPot S R h x ν = ν) (κ : Potentials m s t) : Tendsto (singles S R h η j (0, κ)) atTop (𝓝 (x, ν)) := by
  obtain ⟨X, hX⟩ : ∃ X : ℕ → Messages m s t, X = fun τ => (singles S R h η j (0, κ) τ).1 := ⟨_, rfl⟩
  obtain ⟨N, hN⟩ : ∃ N : ℕ → Potentials m s t, N = fun τ => (singles S R h η j (0, κ) τ).2 := ⟨_, rfl⟩
  have X1 : ∀ τ, X (τ + 1) = put (j τ) (X τ) (next S R (X τ)) := fun τ => by rw [hX]; rfl
  have N1 : ∀ τ, N (τ + 1) = put (j τ) (N τ) (damp η (nextPot S R h (X τ)) (N τ)) := fun τ => by rw [hX, hN]; rfl
  have hXl : Tendsto X atTop (𝓝 x) := precisions_single hx h0 hp hl hj (by rw [hX]; rfl) X1
  have c1 : ∀ (h : ∀ v, m v → ℂ) κ, Tendsto (fun τ => nextPot S R h (X τ) κ) atTop (𝓝 (nextPot S R h x κ)) := fun h κ => (continuousAt_nextPot h0 hp κ).tendsto.comp hXl
  -- the error from the precisions that are not yet at their limit
  obtain ⟨b, hb⟩ : ∃ b : ℝ, b = ∑ a : ι ⊕ ι, ‖LinearMap.toContinuousLinearMap (pick (m := m) (s := s) (t := t) a)‖ := ⟨_, rfl⟩
  have b0 : 0 ≤ b := by rw [hb]; exact Finset.sum_nonneg fun _ _ => norm_nonneg _
  have hpick : ∀ a (v : Potentials m s t), ‖pick a v‖ ≤ b * ‖v‖ := fun a v => ((LinearMap.toContinuousLinearMap (pick a)).le_opNorm v).trans
    (mul_le_mul_of_nonneg_right (hb ▸ Finset.single_le_sum (f := fun a => ‖LinearMap.toContinuousLinearMap (pick (m := m) (s := s) (t := t) a)‖) (fun _ _ => norm_nonneg _) (Finset.mem_univ a)) (norm_nonneg v))
  obtain ⟨δ, hδ⟩ : ∃ δ : ℕ → ℝ, δ = fun τ => η * (b * (‖nextPot S R h (X τ) ν - ν‖ + ‖LinearMap.toContinuousLinearMap (homog S R (X τ) - homog S R x)‖)) := ⟨_, rfl⟩
  have δt : Tendsto δ atTop (𝓝 0) := by
    have h3 := ((c1 h ν).sub_const ν).norm
    rw [hν, sub_self, norm_zero] at h3
    have h4 := clm (F := fun τ => homog S R (X τ)) (G := homog S R x) (c1 0)
    simpa [hδ] using ((h3.add h4).const_mul b).const_mul η
  have hlim := H (fun τ => N τ - ν) (fun τ => (η : ℂ) • pick (j τ) (nextPot S R h (X τ) (N τ) - nextPot S R h x (N τ))) δ δt (fun τ => by
      have e1 : nextPot S R h (X τ) (N τ) - nextPot S R h x (N τ) = (nextPot S R h (X τ) ν - ν) + (homog S R (X τ) - homog S R x) (N τ - ν) := by
        rw [nextPot_affine (X τ) ν (N τ), nextPot_eq hν (N τ), LinearMap.sub_apply]; abel
      have h3 := (LinearMap.toContinuousLinearMap (homog S R (X τ) - homog S R x)).le_opNorm (N τ - ν)
      have h4 := (hpick (j τ) (nextPot S R h (X τ) (N τ) - nextPot S R h x (N τ))).trans (mul_le_mul_of_nonneg_left ((e1 ▸ norm_add_le _ _ : _ ≤ _).trans (add_le_add le_rfl h3)) b0)
      rw [norm_smul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos h1, hδ, mul_assoc, mul_assoc]
      refine mul_le_mul_of_nonneg_left (h4.trans (mul_le_mul_of_nonneg_left ?_ b0)) h1.le
      have u1 := norm_nonneg (nextPot S R h (X τ) ν - ν)
      have u2 := norm_nonneg (LinearMap.toContinuousLinearMap (homog S R (X τ) - homog S R x))
      have u3 := norm_nonneg (N τ - ν)
      nlinarith [mul_nonneg u1 u3]) fun τ => by
      have e2 : damp η (nextPot S R h (X τ)) (N τ) - N τ = (η : ℂ) • (nextPot S R h (X τ) (N τ) - N τ) := by rw [damp]; module
      have e3 : homog S R x (N τ - ν) - (N τ - ν) = nextPot S R h x (N τ) - N τ := by rw [nextPot_eq hν (N τ)]; abel
      change N (τ + 1) - ν = _
      rw [e3, N1, put_eq, e2]
      simp only [map_smul, map_sub, smul_sub]
      abel
  have h5 : Tendsto N atTop (𝓝 ν) := by simpa using hlim.add_const ν
  have e4 : singles S R h η j (0, κ) = fun τ => (X τ, N τ) := by rw [hX, hN]
  rw [e4]
  exact hXl.prodMk_nhds h5

omit [Fintype I] in
/-- **Single updates converge on every graph** on which the damped full sweeps do. Let `x` be the limit of the precisions from zero, with positive beliefs, and let every eigenvalue of the sweep of the potentials at `x` have a real part
below one. By `damped_iff` this holds exactly if the full sweeps converge for some damping. Then there is a bound `η₀` such that for every smaller damping the updates of one message at a time converge, for all data `h`, in
rounds of any order, from every start of the potentials. -/
theorem single_converge (hx : next S R x = x) (h0 : 0 ≤ x) (hp : ∀ v, (S v - load x v).PosDef) (hl : Tendsto (fun k => (next S R)^[k] 0) atTop (𝓝 x)) (hf : ∀ z, (homog S R x).HasEigenvalue z → z.re < 1) :
    ∃ η₀ > 0, ∀ (h : ∀ v, m v → ℂ) (ν : Potentials m s t), nextPot S R h x ν = ν → ∀ η : ℝ, 0 < η → η < η₀ → ∀ j : ℕ → ι ⊕ ι, Rounds j → ∀ κ, Tendsto (singles S R h η j (0, κ)) atTop (𝓝 (x, ν)) := by
  obtain ⟨η₀, e0, H⟩ := rounds (E := Potentials m s t) pick_sum hf
  refine ⟨η₀, e0, fun h ν hν η h1 h2 j hj κ => ?_⟩
  exact from_rounds hx h0 hp hl h1 hj.again (H η h1 h2 j hj) hν κ

variable {c : ι → ℝ}

/-- **One message at a time.** The condition is the one of `damping_vector`. There are a limit `x` of the precisions with positive beliefs and a bound `η₀` for the damping. For all data `h` and every damping `η` below `η₀`, the updates
of one message at a time converge in rounds of any order, with the precisions from zero and the potentials from every start. The limit depends neither on the order nor on `η`, and the means tend to the solution `μ` of `J μ = h`,
where `J` is
the joint precision. -/
theorem one_at_a_time (hst : ∀ i, s i ≠ t i) (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 7 / 20) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (h1 : ∀ i, around s t (fun j => c j ^ 2) (s i) - c i ^ 2 ≤ 1 / 4)
    (h2 : ∀ i, around s t (fun j => c j ^ 2) (t i) - c i ^ 2 ≤ 1 / 4) (hM : (mixed s t R c).PosDef) :
    ∃ x : Messages m s t, (∀ v, (ones m v - load x v).PosDef) ∧ ∃ η₀ > 0, ∀ h : ∀ v, m v → ℂ, ∃ (ν : Potentials m s t) (μ : ∀ v, m v → ℂ), (whole s t (ones m) R *ᵥ fun z => μ z.1 z.2) = (fun z => h z.1 z.2) ∧
      ∀ η : ℝ, 0 < η → η < η₀ → ∀ j : ℕ → ι ⊕ ι, Rounds j → ∀ κ, Tendsto (singles (ones m) R h η j (0, κ)) atTop (𝓝 (x, ν)) ∧
        ∀ v, Tendsto (fun τ => mean (ones m) h (singles (ones m) R h η j (0, κ) τ).1 (singles (ones m) R h η j (0, κ) τ).2 v) atTop (𝓝 (μ v)) := by
  obtain ⟨-, x, a1, a2, a3, a4, a5⟩ := damping_vector hst hc0 hc hR h1 h2 hM
  have hf : ∀ z, (homog (ones m) R x).HasEigenvalue z → z.re < 1 := fun z hz => by
    obtain ⟨ν, ⟨hν, b⟩, -⟩ := a5 0
    obtain ⟨v, hv⟩ := hz.exists_hasEigenvector
    exact damp_re (nextPot_eq hν) (by norm_num) (b (1 / 15) (by norm_num) le_rfl) hv.apply_eq_smul hv.2
  obtain ⟨η₀, e0, H⟩ := single_converge a2 a3 a4 a1 hf
  refine ⟨x, a4, η₀, e0, fun h => ?_⟩
  obtain ⟨ν, ⟨hν, -⟩, -⟩ := a5 h
  refine ⟨ν, mean (ones m) h x ν, exact_means a2 a3 a4 hν, fun η h3 h4 j hj κ => ?_⟩
  have h5 := H h ν hν η h3 h4 j hj κ
  exact ⟨h5, mean_tendsto a4 ((continuous_fst.tendsto _).comp h5) ((continuous_snd.tendsto _).comp h5)⟩

/-! ### Without damping the order matters -/

/-- The coupling of the example. -/
noncomputable def a₄ : ℝ := √3 / 5

/-- Four variables of dimension one with precision one, each two with the coupling `a₄`. -/
noncomputable def K₄ : Matrix (Fin 4) (Fin 4) ℝ := .of fun u v => if u = v then 1 else a₄

theorem root_sq : √3 * √3 = 3 := Real.mul_self_sqrt (by norm_num)

theorem a_sq : a₄ * a₄ = 3 / 25 := by rw [a₄]; linarith [root_sq]

theorem a_pos : 0 < a₄ := by rw [a₄]; positivity

theorem a_lt : a₄ < 7 / 20 := by nlinarith [a_sq, a_pos]

theorem K_symm : K₄ᵀ = K₄ := by ext u v; simp [K₄, eq_comm]

/-- The place of the message from `u` to `v` in the order of the example. -/
def place : Fin 4 → Fin 4 → ℕ := ![![0, 8, 6, 5], ![11, 0, 3, 0], ![7, 4, 0, 10], ![2, 1, 9, 0]]

/-- The start of the example is `p + q √3`, with these integers `p`. -/
def startP : Fin 4 → Fin 4 → ℤ := ![![0, 2, 1, -1], ![1, 0, 2, 1], ![-1, 1, 0, -2], ![-2, -1, -1, 0]]

/-- The integers `q` of the start. -/
def startQ : Fin 4 → Fin 4 → ℤ := ![![0, 1, 1, 0], ![0, 0, 1, 1], ![-1, 0, 0, -1], ![-1, -1, 0, 0]]

/-- The messages `(1, 3), (3, 1), (3, 0), (1, 2), (2, 1), (0, 3), (0, 2), (2, 0), (0, 1), (3, 2), (2, 3), (1, 0)`, again and again. -/
def order (τ : ℕ) : Edge (Fin 4) ⊕ Edge (Fin 4) :=
  (![.inr ⟨(1, 3), by decide⟩, .inl ⟨(1, 3), by decide⟩, .inl ⟨(0, 3), by decide⟩, .inr ⟨(1, 2), by decide⟩, .inl ⟨(1, 2), by decide⟩, .inr ⟨(0, 3), by decide⟩, .inr ⟨(0, 2), by decide⟩, .inl ⟨(0, 2), by decide⟩, .inr ⟨(0, 1), by decide⟩,
    .inl ⟨(2, 3), by decide⟩, .inr ⟨(2, 3), by decide⟩, .inl ⟨(0, 1), by decide⟩] : Fin 12 → Edge (Fin 4) ⊕ Edge (Fin 4)) ⟨τ % 12, Nat.mod_lt _ (by norm_num)⟩

/-- The variable that sends a message, and the one that receives it. -/
def ends : Edge (Fin 4) ⊕ Edge (Fin 4) → Fin 4 × Fin 4
  | .inl i => (dst i, src i)
  | .inr i => (src i, dst i)

theorem order_rounds : Rounds order := by
  have hc : Fintype.card (Edge (Fin 4) ⊕ Edge (Fin 4)) = 12 := by decide
  intro k
  rw [hc]
  have e : (fun i : Fin 12 => order (k * 12 + i)) = fun i : Fin 12 => order i := funext fun i => by
    simp only [order]; congr 2; omega
  rw [e]
  decide

theorem order_place (τ : ℕ) : place (ends (order τ)).1 (ends (order τ)).2 = τ % 12 ∧ ∀ u v, u ≠ v → place u v = τ % 12 → (u, v) = ends (order τ) := by
  have h : ∀ r : Fin 12, place (ends (order r)).1 (ends (order r)).2 = r ∧ ∀ u v, u ≠ v → place u v = r → (u, v) = ends (order r) := by decide
  have e : order τ = order (τ % 12) := by simp only [order, Nat.mod_mod]
  rw [e]
  exact h ⟨τ % 12, Nat.mod_lt _ (by norm_num)⟩

/-- The sign of a message that has just been updated, compared with the message `(w, u)`. -/
def sgn (u v w : Fin 4) : ℤ := if place w u < place u v then -1 else 1

/-- One round changes the sign of the start: the equations for `p` and `q`. -/
theorem integers : ∀ u v : Fin 4, u ≠ v → startP u v = ∑ w ∈ others u v, sgn u v w * startQ w u ∧ 3 * startQ u v = ∑ w ∈ others u v, sgn u v w * startP w u := by decide

noncomputable def start (u v : Fin 4) : ℝ := startP u v + startQ u v * √3

theorem start_eq (u v : Fin 4) (h : u ≠ v) : start u v = √3 / 3 * ∑ w ∈ others u v, (sgn u v w : ℝ) * start w u := by
  obtain ⟨h1, h2⟩ := integers u v h
  have h1 : (startP u v : ℝ) = ∑ w ∈ others u v, (sgn u v w : ℝ) * startQ w u := by exact_mod_cast h1
  have h2 : 3 * (startQ u v : ℝ) = ∑ w ∈ others u v, (sgn u v w : ℝ) * startP w u := by exact_mod_cast h2
  have e : ∑ w ∈ others u v, (sgn u v w : ℝ) * start w u = ∑ w ∈ others u v, (sgn u v w : ℝ) * startP w u + (∑ w ∈ others u v, (sgn u v w : ℝ) * startQ w u) * √3 := by
    rw [Finset.sum_mul, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun w _ => by rw [start]; ring
  rw [e, ← h1, ← h2, start]
  linear_combination -(startP u v : ℝ) / 3 * root_sq

/-- The messages after `τ` updates: each update changes the sign. -/
noncomputable def flips (τ : ℕ) (u v : Fin 4) : ℂ := (((-1) ^ ((τ + 11 - place u v) / 12) * start u v : ℝ) : ℂ)

theorem cavity_K (u v : Fin 4) (h : u ≠ v) : cavity K₄ (fun _ _ => 1 / 5) u v = 3 / 5 ∧ stepX K₄ (fun _ _ => 1 / 5) u v = 1 / 5 := by
  have h1 : cavity K₄ (fun _ _ => 1 / 5) u v = 3 / 5 := by rw [cavity, others_four _ h]; simp [K₄]; norm_num
  exact ⟨h1, by rw [stepX, h1]; simp only [K₄, of_apply, h, ite_false]; rw [sq, a_sq]; norm_num⟩

theorem flips_step (τ : ℕ) : put (order τ) (pmsg (flips τ)) (pmsg (stepV K₄ (fun _ _ => 1 / 5) (flips τ))) = pmsg (flips (τ + 1)) := by
  obtain ⟨p1, p2⟩ := order_place τ
  have hlt : ∀ u v : Fin 4, place u v < 12 := by decide
  -- a message that is not updated
  have old : ∀ u v, u ≠ v → (u, v) ≠ ends (order τ) → flips τ u v = flips (τ + 1) u v := fun u v huv h => by
    have h1 : place u v ≠ τ % 12 := fun h2 => h (p2 u v huv h2)
    have h2 := hlt u v
    rw [flips, flips, show (τ + 1 + 11 - place u v) / 12 = (τ + 11 - place u v) / 12 by omega]
  -- the message that is updated
  have new : ∀ u v, u ≠ v → (u, v) = ends (order τ) → stepV K₄ (fun _ _ => 1 / 5) (flips τ) u v = flips (τ + 1) u v := fun u v huv h => by
    rw [← h] at p1
    simp only at p1
    have e1 : ∀ w, ((-1 : ℝ)) ^ ((τ + 11 - place w u) / 12) = (-1) ^ (τ / 12) * sgn u v w := fun w => by
      have h2 := hlt w u
      by_cases h3 : place w u < place u v
      · rw [sgn, ite_eq_left h3, show (τ + 11 - place w u) / 12 = τ / 12 + 1 by omega, pow_succ]; push_cast; ring
      · rw [sgn, ite_eq_right h3, show (τ + 11 - place w u) / 12 = τ / 12 by omega]; push_cast; ring
    have e2 : (τ + 1 + 11 - place u v) / 12 = τ / 12 + 1 := by omega
    rw [stepV, (cavity_K u v huv).1, flips, e2]
    simp only [flips, e1]
    rw [← Complex.ofReal_sum, ← Complex.ofReal_neg, ← Complex.ofReal_mul]
    congr 1
    rw [start_eq u v huv, pow_succ]
    simp only [K₄, of_apply, huv, ite_false, a₄, mul_assoc, ← Finset.mul_sum]
    ring
  have ne : ∀ i : Edge (Fin 4), src i ≠ dst i := fun i => ne_of_lt i.2
  rcases ho : order τ with i | i
  · rw [ho] at old new
    refine Prod.ext (funext fun k => funext fun _ => ?_) (funext fun k => funext fun _ => ?_)
    · change Function.update (pmsg (flips τ)).1 i ((pmsg (stepV K₄ (fun _ _ => 1 / 5) (flips τ))).1 i) k _ = flips (τ + 1) (dst k) (src k)
      by_cases h : k = i
      · subst h; rw [Function.update_self]; exact new _ _ (ne k).symm rfl
      · rw [Function.update_of_ne h]
        exact old _ _ (ne k).symm fun h1 => h (Subtype.ext (Prod.ext (congrArg Prod.snd h1) (congrArg Prod.fst h1)))
    · exact old _ _ (ne k) fun h1 => by
        have h2 : src k = dst i := congrArg Prod.fst h1
        have h3 : dst k = src i := congrArg Prod.snd h1
        have h4 := k.2; have h5 := i.2
        change src k < dst k at h4; change src i < dst i at h5
        rw [h2, h3] at h4; exact lt_asymm h4 h5
  · rw [ho] at old new
    refine Prod.ext (funext fun k => funext fun _ => ?_) (funext fun k => funext fun _ => ?_)
    · exact old _ _ (ne k).symm fun h1 => by
        have h2 : dst k = src i := congrArg Prod.fst h1
        have h3 : src k = dst i := congrArg Prod.snd h1
        have h4 := k.2; have h5 := i.2
        change src k < dst k at h4; change src i < dst i at h5
        rw [h2, h3] at h4; exact lt_asymm h4 h5
    · change Function.update (pmsg (flips τ)).2 i ((pmsg (stepV K₄ (fun _ _ => 1 / 5) (flips τ))).2 i) k _ = flips (τ + 1) (src k) (dst k)
      by_cases h : k = i
      · subst h; rw [Function.update_self]; exact new _ _ (ne k) rfl
      · rw [Function.update_of_ne h]
        exact old _ _ (ne k) fun h1 => h (Subtype.ext (Prod.ext (congrArg Prod.fst h1) (congrArg Prod.snd h1)))

theorem around_four (b : ℝ) (v : Fin 4) : around src dst (fun _ : Edge (Fin 4) => b) v = 3 * b := by
  have h1 := pair_sum (I := Fin 4) (fun _ => b) v
  have h2 : (Finset.univ.filter fun u : Fin 4 => u ≠ v).card = 3 := (by decide : ∀ v : Fin 4, (Finset.univ.filter fun u : Fin 4 => u ≠ v).card = 3) v
  rw [Finset.sum_const, h2] at h1
  rw [around, h1]; simp

theorem own_K : own K₄ = ones fun _ : Fin 4 => Unit := funext fun v => by ext a b; simp [own, MeanConvergence.one, K₄, ones]

/-- **Without damping the order matters, also under the condition.** Four variables with precision one, each two with the coupling `√3 / 5`, meet the condition of `damping_vector`. The precisions converge from zero to the messages `1 / 5`.
With the precisions at this limit and without data, the limit of the potentials is zero. But without damping, in the order `order`, each round changes the sign of all potentials that start at `start`, so they do not converge. By
`one_at_a_time` they converge in this order, as in every other, with a small damping. -/
theorem order_matters : (0 < a₄ ∧ a₄ ≤ 7 / 20) ∧ (∀ i, (coupling K₄ i)ᴴ * coupling K₄ i ≤ ((a₄ ^ 2 : ℝ) : ℂ) • 1) ∧ (∀ v, around src dst (fun _ : Edge (Fin 4) => a₄ ^ 2) v - a₄ ^ 2 ≤ 1 / 4) ∧
    (mixed (m := fun _ : Fin 4 => Unit) src dst (coupling K₄) fun _ => a₄).PosDef ∧ Rounds order ∧ ∃ x : Messages (fun _ : Fin 4 => Unit) src dst, Tendsto (fun k => (next (ones fun _ => Unit) (coupling K₄))^[k] 0) atTop (𝓝 x) ∧
      next (ones fun _ => Unit) (coupling K₄) x = x ∧ ∀ ν, ¬ Tendsto (singles (ones fun _ => Unit) (coupling K₄) 0 1 order (x, pmsg fun u v => (start u v : ℂ))) atTop (𝓝 (x, ν)) := by
  have hR : ∀ i, coupling K₄ i = (a₄ : ℂ) • 1 := fun i => by
    ext a b; simp [coupling, MeanConvergence.one, K₄, (ne_of_lt i.2 : src i ≠ dst i)]
  have hfix : next (ones fun _ => Unit) (coupling K₄) (msg fun _ _ => 1 / 5) = msg fun _ _ => 1 / 5 := by
    rw [← own_K, next_msg K_symm]
    exact Prod.ext (funext fun i => congrArg (fun a : ℝ => MeanConvergence.one a) (cavity_K _ _ (ne_of_gt i.2)).2) (funext fun i => congrArg (fun a : ℝ => MeanConvergence.one a) (cavity_K _ _ (ne_of_lt i.2)).2)
  refine ⟨⟨a_pos, a_lt.le⟩, fun i => le_of_eq ?_, fun v => ?_, ?_, order_rounds, msg fun _ _ => 1 / 5, ?_, hfix, fun ν hν => ?_⟩
  · rw [hR, conjTranspose_smul, conjTranspose_one, Complex.star_def, Complex.conj_ofReal, smul_mul_smul_comm, Matrix.mul_one]; push_cast; rw [sq]
  · rw [around_four, sq, a_sq]; norm_num
  · obtain ⟨J, hJ⟩ : ∃ J : Matrix (Fin 4) (Fin 4) ℝ, J = .of fun u v => if u = v then 16 / 25 - 3 / 2 * a₄ else a₄ / 2 - 3 / 25 := ⟨_, rfl⟩
    have e1 : mixed (m := fun _ : Fin 4 => Unit) src dst (coupling K₄) (fun _ => a₄) = whole src dst (own J) (coupling J) := by
      rw [mixed]
      congr 1
      · funext v
        have e3 : 1 - 3 * (a₄ * (1 / 2 + a₄)) = 16 / 25 - 3 / 2 * a₄ := by linear_combination (-3 : ℝ) * a_sq
        rw [around_four, own, hJ, of_apply, ite_eq_left rfl, e3]
        ext i j
        simp [MeanConvergence.one]
      · funext i
        have e3 : (1 / 2 - a₄) * a₄ = a₄ / 2 - 3 / 25 := by linear_combination (-1 : ℝ) * a_sq
        rw [hR, coupling, hJ, of_apply, ite_eq_right i.2.ne, smul_smul, ← Complex.ofReal_mul, e3]
        ext u v
        simp [MeanConvergence.one]
    have hJs : Jᵀ = J := by rw [hJ]; ext u v; simp [eq_comm]
    have e2 : whole src dst (own J) (coupling J) = ((19 / 25 - 2 * a₄ : ℝ) : ℂ) • (1 : Matrix (Σ _ : Fin 4, Unit) (Σ _ : Fin 4, Unit) ℂ) + ((a₄ / 2 - 3 / 25 : ℝ) : ℂ) • vecMulVec (fun _ => 1) (star fun _ => 1) := by
      rw [whole_pair hJs, hJ]
      ext ⟨u, i⟩ ⟨v, j⟩
      by_cases h : u = v
      · subst h; simp [vecMulVec_apply]; ring
      · have : (⟨u, i⟩ : Σ _ : Fin 4, Unit) ≠ ⟨v, j⟩ := fun h1 => h (congrArg Sigma.fst h1)
        simp [vecMulVec_apply, h, this]
    rw [e1, e2]
    have h6 : 6 / 25 < a₄ := by nlinarith [a_sq, a_pos]
    exact (smul_one_pos (by linarith [a_lt])).add_posSemidef ((posSemidef_vecMulVec_self_star _).smul (by exact_mod_cast (by linarith : (0 : ℝ) ≤ a₄ / 2 - 3 / 25)))
  · rw [← own_K]
    refine precisions_converge K_symm (z := fun _ _ => 1 / 5) (θ := 2 / 3) (fun u v h => (cavity_K u v h).2) (fun _ _ => by norm_num) (fun u v h => by rw [(cavity_K u v h).1]; norm_num) (fun _ _ => le_rfl) (by norm_num)
        (by norm_num) fun u v h => ?_
    rw [(cavity_K u v h).1, others_four _ h]; simp only [K₄, of_apply, h, ite_false]
    rw [div_pow, sq a₄, a_sq]; norm_num
  · have h0 : ∀ τ, singles (ones fun _ => Unit) (coupling K₄) 0 1 order (msg fun _ _ => 1 / 5, pmsg fun u v => (start u v : ℂ)) τ = (msg fun _ _ => 1 / 5, pmsg (flips τ)) := fun τ => by
      induction τ with
      | zero =>
        refine Prod.ext rfl ?_
        change pmsg (fun u v => (start u v : ℂ)) = pmsg (flips 0)
        refine pmsg_congr fun u v _ => ?_
        have : place u v < 12 := (by decide : ∀ u v : Fin 4, place u v < 12) u v
        rw [flips, show (0 + 11 - place u v) / 12 = 0 by omega, pow_zero, one_mul]
      | succ τ ih =>
        rw [singles, ih, single]
        refine Prod.ext ?_ ?_
        · change put (order τ) _ (next _ _ (msg fun _ _ => 1 / 5)) = _
          rw [hfix]; rcases order τ with i | i <;> simp [put]
        · change put (order τ) (pmsg (flips τ)) (damp 1 (nextPot _ _ 0 (msg fun _ _ => 1 / 5)) (pmsg (flips τ))) = _
          rw [← flips_step, ← homog_msg K_symm, own_K]
          congr 1
          rw [damp]; simp; rfl
    have h1 : Tendsto (fun τ => flips τ 0 1) atTop (𝓝 (ν.2 ⟨(0, 1), by decide⟩ ())) := by
      have h2 := (continuous_apply ()).tendsto _ |>.comp (((continuous_apply (⟨(0, 1), by decide⟩ : Edge (Fin 4))).tendsto _).comp ((continuous_snd.tendsto _).comp ((continuous_snd.tendsto _).comp hν)))
      refine h2.congr fun τ => ?_
      simp only [Function.comp, h0]; rfl
    have hs : start 0 1 = 2 + √3 := by simp [start, startP, startQ]
    have t : ∀ r, Tendsto (fun k : ℕ => 24 * k + r) atTop atTop := fun r => tendsto_atTop_mono (fun k => by omega : ∀ k, k ≤ 24 * k + r) tendsto_id
    have h3 : ν.2 ⟨(0, 1), by decide⟩ () = ((2 + √3 : ℝ) : ℂ) := tendsto_nhds_unique (h1.comp (t 0)) (tendsto_const_nhds.congr fun k => by
      rw [Function.comp, flips, hs, show (24 * k + 0 + 11 - place 0 1) / 12 = 2 * k by change (24 * k + 0 + 11 - 8) / 12 = _; omega, pow_mul]; norm_num)
    have h4 : ν.2 ⟨(0, 1), by decide⟩ () = ((-(2 + √3) : ℝ) : ℂ) := tendsto_nhds_unique (h1.comp (t 12)) (tendsto_const_nhds.congr fun k => by
      rw [Function.comp, flips, hs, show (24 * k + 12 + 11 - place 0 1) / 12 = 2 * k + 1 by change (24 * k + 12 + 11 - 8) / 12 = _; omega, pow_succ, pow_mul]; norm_num)
    have h5 := Complex.ofReal_injective (h3.symm.trans h4)
    linarith [Real.sqrt_nonneg 3]

end Lenticulum.SingleUpdates
