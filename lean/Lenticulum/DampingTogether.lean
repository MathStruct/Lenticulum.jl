import Lenticulum.DampingVector

/-!
# Damping while the precisions still change

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `DampingVector.lean`. The theorems before this file update the potentials with the precisions at their fixed point. Here both are updated in the
same sweep.

* `perturbed`: an affine iteration whose linear parts tend to a map with powers that tend to zero, and whose constant parts tend to zero, tends to zero.
* `follow`: if the damped sweeps converge at the fixed point of the precisions, they converge along all precisions that tend to this fixed point.
* `precisions_damped`: the precisions converge from zero with every damping, to the same fixed point as without damping.
* `together`: the theorem of `damping_vector`, with both updated in the same sweep. The means tend to the exact means.
-/

open Matrix Filter Topology
open scoped ComplexOrder MatrixOrder

namespace Lenticulum.DampingTogether

open GraphExistence GraphMeans MeanConvergence DampingVector

/-! ### Iterations that change from step to step -/

/-- A sequence of real numbers that each step multiplies by at most `q`, below one, up to an error that tends to zero. -/
theorem shrink {a δ : ℕ → ℝ} {q : ℝ} (hq0 : 0 ≤ q) (hq : q < 1) (ha : ∀ k, 0 ≤ a k) (hδ : Tendsto δ atTop (𝓝 0)) (h : ∀ᶠ k in atTop, a (k + 1) ≤ q * a k + δ k) : Tendsto a atTop (𝓝 0) := by
  rw [Metric.tendsto_atTop]
  intro ε hε
  have h1 : 0 < ε / 2 * (1 - q) := mul_pos (by linarith) (by linarith)
  obtain ⟨K, hK⟩ := eventually_atTop.1 (h.and (hδ.eventually (gt_mem_nhds h1)))
  have h2 : ∀ n, a (K + n) ≤ ε / 2 + q ^ n * a K := fun n => by
    induction n with
    | zero => simp; linarith
    | succ n ih =>
      have h3 := hK (K + n) (by omega)
      have h4 := mul_le_mul_of_nonneg_left ih hq0
      rw [pow_succ, ← add_assoc]
      nlinarith [h3.1, h3.2]
  have h3 : Tendsto (fun n => q ^ n * a K) atTop (𝓝 0) := by simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hq0 hq).mul_const (a K)
  obtain ⟨N, hN⟩ := eventually_atTop.1 (h3.eventually (gt_mem_nhds (half_pos hε)))
  refine ⟨K + N, fun k hk => ?_⟩
  obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le (show K ≤ k by omega)
  rw [Real.dist_0_eq_abs, abs_of_nonneg (ha _)]
  linarith [h2 n, hN n (by omega)]

section Perturbed

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℂ E] [FiniteDimensional ℂ E]

/-- Linear maps that converge at every vector converge in the norm. -/
theorem clm {F : ℕ → Module.End ℂ E} {G : Module.End ℂ E} (h : ∀ v, Tendsto (fun k => F k v) atTop (𝓝 (G v))) : Tendsto (fun k => ‖LinearMap.toContinuousLinearMap (F k - G)‖) atTop (𝓝 0) := by
  obtain ⟨C, -, hC⟩ := (Module.finBasis ℂ E).exists_opNorm_le (F := E)
  have h1 : Tendsto (fun k => C * ∑ i, ‖(F k - G) (Module.finBasis ℂ E i)‖) atTop (𝓝 0) := by
    have h2 : Tendsto (fun k => ∑ i, ‖(F k - G) (Module.finBasis ℂ E i)‖) atTop (𝓝 (∑ i : Fin (Module.finrank ℂ E), (0 : ℝ))) := tendsto_finsetSum _ fun i _ => by
      have h3 := ((h (Module.finBasis ℂ E i)).sub_const (G (Module.finBasis ℂ E i))).norm
      rw [sub_self, norm_zero] at h3
      exact h3
    rw [Finset.sum_const_zero] at h2
    simpa using h2.const_mul C
  exact squeeze_zero (fun k => norm_nonneg _) (fun k => hC (u := LinearMap.toContinuousLinearMap (F k - G)) (Finset.sum_nonneg fun _ _ => norm_nonneg _) fun i =>
    Finset.single_le_sum (f := fun i => ‖(F k - G) (Module.finBasis ℂ E i)‖) (fun _ _ => norm_nonneg _) (Finset.mem_univ i)) h1

/-- **A norm in which `g` contracts**, for a linear map `g` whose powers tend to zero. -/
theorem adapted {g : Module.End ℂ E} (hg : ∀ v, Tendsto (fun k => (g ^ k) v) atTop (𝓝 0)) : ∃ (W : E → ℝ) (C : ℝ), 1 ≤ C ∧ (∀ v, ‖v‖ ≤ W v) ∧ (∀ v, W v ≤ C * ‖v‖) ∧ (∀ v w, W (v + w) ≤ W v + W w) ∧
    (∀ (a : ℂ) v, W (a • v) = ‖a‖ * W v) ∧ ∀ v, W (g v) ≤ (1 - 1 / (2 * C)) * W v := by
  obtain ⟨N, hN⟩ : ∃ N, ∀ v, ‖(g ^ N) v‖ ≤ 1 / 2 * ‖v‖ := by
    have h1 := clm (F := fun k => g ^ k) (G := 0) (by simpa using hg)
    obtain ⟨N, hN⟩ := (h1.eventually (gt_mem_nhds (by norm_num : (0 : ℝ) < 1 / 2))).exists
    refine ⟨N, fun v => ?_⟩
    have h2 := (LinearMap.toContinuousLinearMap (g ^ N - 0)).le_of_opNorm_le hN.le v
    simpa using h2
  -- a norm in which `g` contracts
  obtain ⟨W, hW⟩ : ∃ W : E → ℝ, W = fun v => ∑ j ∈ Finset.range N, ‖(g ^ j) v‖ := ⟨_, rfl⟩
  have w1 : ∀ v, ‖v‖ ≤ W v := fun v => by
    rcases Nat.eq_zero_or_pos N with h0 | h0
    · have h1 := hN v
      rw [h0, pow_zero, one_apply_eq_self] at h1
      have h2 : W v = 0 := by simp [hW, h0]
      rw [h2]; linarith [norm_nonneg v]
    · have h1 := Finset.single_le_sum (f := fun j => ‖(g ^ j) v‖) (fun j _ => norm_nonneg _) (Finset.mem_range.2 h0)
      simpa [hW] using h1
  have w2 : ∀ v w, W (v + w) ≤ W v + W w := fun v w => by
    simp only [hW]
    rw [← Finset.sum_add_distrib]; exact Finset.sum_le_sum fun j _ => by rw [map_add]; exact norm_add_le _ _
  obtain ⟨C, hC1, hC⟩ : ∃ C : ℝ, 1 ≤ C ∧ ∀ v, W v ≤ C * ‖v‖ := by
    refine ⟨1 + ∑ j ∈ Finset.range N, ‖LinearMap.toContinuousLinearMap (g ^ j)‖, le_add_of_nonneg_right (Finset.sum_nonneg fun _ _ => norm_nonneg _), fun v => ?_⟩
    simp only [hW]
    rw [add_mul, one_mul, Finset.sum_mul]
    exact le_add_of_nonneg_of_le (norm_nonneg v) (Finset.sum_le_sum fun j _ => (LinearMap.toContinuousLinearMap (g ^ j)).le_opNorm v)
  have hC0 : 0 < C := by linarith
  have w3 : ∀ v, W (g v) ≤ (1 - 1 / (2 * C)) * W v := fun v => by
    have h1 : W (g v) + ‖v‖ = W v + ‖(g ^ N) v‖ := by
      have h2 : ∀ j, (g ^ j) (g v) = (g ^ (j + 1)) v := fun j => by rw [pow_succ]; rfl
      simp only [hW, h2]
      have h3 := Finset.sum_range_succ (fun j => ‖(g ^ j) v‖) N
      rw [Finset.sum_range_succ', pow_zero, one_apply_eq_self] at h3
      exact h3
    have h4 : 1 / (2 * C) * W v ≤ 1 / 2 * ‖v‖ := (mul_le_mul_of_nonneg_left (hC v) (by positivity)).trans_eq (by field_simp)
    linarith [hN v]
  exact ⟨W, C, hC1, w1, hC, w2, fun a v => by simp only [hW, map_smul, norm_smul, Finset.mul_sum], w3⟩

/-- **An iteration that changes from step to step.** The linear parts `f k` tend to `g`, the powers of `g` tend to zero, and the constant parts `d k` tend to zero. Then the iteration tends to zero from every start. -/
theorem perturbed {f : ℕ → Module.End ℂ E} {g : Module.End ℂ E} (hf : ∀ v, Tendsto (fun k => f k v) atTop (𝓝 (g v))) (hg : ∀ v, Tendsto (fun k => (g ^ k) v) atTop (𝓝 0)) {d e : ℕ → E} (hd : Tendsto d atTop (𝓝 0))
    (he : ∀ k, e (k + 1) = f k (e k) + d k) : Tendsto e atTop (𝓝 0) := by
  have : CompleteSpace E := FiniteDimensional.completeSpace ℂ E
  -- operator norms
  obtain ⟨W, C, hC1, w1, hC, w2, -, w3⟩ := adapted hg
  have hC0 : 0 < C := by linarith
  have w0 : ∀ v, 0 ≤ W v := fun v => (norm_nonneg v).trans (w1 v)
  have h1 := clm hf
  have h2 : ∀ᶠ k in atTop, C * ‖LinearMap.toContinuousLinearMap (f k - g)‖ < 1 / (4 * C) := by
    have h3 := h1.const_mul C
    rw [mul_zero] at h3
    exact h3.eventually (gt_mem_nhds (by positivity))
  have h3 : Tendsto (fun k => C * ‖d k‖) atTop (𝓝 0) := by simpa using hd.norm.const_mul C
  have hC4 : 1 / (4 * C) ≤ 1 / 4 := by rw [div_le_div_iff₀ (by positivity) (by norm_num)]; linarith
  have h4 : Tendsto (fun k => W (e k)) atTop (𝓝 0) := by
    refine shrink (q := 1 - 1 / (4 * C)) (by linarith) (by linarith [show 0 < 1 / (4 * C) by positivity]) (fun k => w0 _) h3 ?_
    filter_upwards [h2] with k hk
    have e1 : e (k + 1) = g (e k) + (f k - g) (e k) + d k := by rw [he, LinearMap.sub_apply]; abel
    have e2 : W ((f k - g) (e k)) ≤ 1 / (4 * C) * W (e k) := by
      have h5 : ‖(f k - g) (e k)‖ ≤ ‖LinearMap.toContinuousLinearMap (f k - g)‖ * ‖e k‖ := (LinearMap.toContinuousLinearMap (f k - g)).le_opNorm (e k)
      calc W ((f k - g) (e k)) ≤ C * ‖(f k - g) (e k)‖ := hC _
        _ ≤ C * (‖LinearMap.toContinuousLinearMap (f k - g)‖ * ‖e k‖) := mul_le_mul_of_nonneg_left h5 hC0.le
        _ = C * ‖LinearMap.toContinuousLinearMap (f k - g)‖ * ‖e k‖ := by ring
        _ ≤ 1 / (4 * C) * W (e k) := mul_le_mul hk.le (w1 _) (norm_nonneg _) (by positivity)
    have e3 : 1 / (2 * C) = 1 / (4 * C) + 1 / (4 * C) := by field_simp; norm_num
    have e4 := w3 (e k)
    rw [e3] at e4
    rw [e1]
    linarith [w2 (g (e k) + (f k - g) (e k)) (d k), w2 (g (e k)) ((f k - g) (e k)), hC (d k)]
  exact squeeze_zero_norm (fun k => w1 (e k)) h4

end Perturbed

/-! ### The graph -/

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I}
variable {S : ∀ v, Matrix (m v) (m v) ℂ} {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {x y : Messages m s t} {h : ∀ v, m v → ℂ}

omit [Fintype I] [DecidableEq ι] in
theorem nextPot_affine (X : Messages m s t) (ν κ : Potentials m s t) : nextPot S R h X κ = nextPot S R h X ν + homog S R X (κ - ν) := by
  have h1 : ∀ κ, nextPot S R h X κ = nextPot S R h X 0 + homog S R X κ := fun κ => by
    have h0 : ∀ v, loadPot (0 : Potentials m s t) v = 0 := fun v => by simp [loadPot]
    refine Prod.ext (funext fun i => ?_) (funext fun i => ?_)
    · change _ = _ + (nextPot S R 0 X κ).1 i
      simp only [nextPot, h0, Prod.snd_zero, Pi.zero_apply, sub_zero, add_zero, zero_add, mulVec_add, neg_add]
    · change _ = _ + (nextPot S R 0 X κ).2 i
      simp only [nextPot, h0, Prod.fst_zero, Pi.zero_apply, sub_zero, add_zero, zero_add, mulVec_add, neg_add]
  rw [h1 κ, h1 ν, map_sub]; abel

omit [Fintype I] [DecidableEq ι] in
/-- One step for the potentials depends continuously on the precisions. -/
theorem continuousAt_nextPot (h0 : 0 ≤ x) (hp : ∀ v, (S v - load x v).PosDef) (ν : Potentials m s t) : ContinuousAt (fun X => nextPot S R h X ν) x := by
  have hs : ∀ i, Continuous fun x : Messages m s t => atStart S x i := fun i => by
    unfold atStart; exact (continuous_const.sub (continuous_load (s i))).add (by fun_prop)
  have ht : ∀ i, Continuous fun x : Messages m s t => atEnd S x i := fun i => by
    unfold atEnd; exact (continuous_const.sub (continuous_load (t i))).add (by fun_prop)
  refine ContinuousAt.prodMk (continuousAt_pi.2 fun i => ?_) (continuousAt_pi.2 fun i => ?_)
  · have h1 : Tendsto (fun x : Messages m s t => (atEnd S x i)⁻¹) (𝓝 x) (𝓝 (atEnd S x i)⁻¹) := (inv_continuousAt (cavity_pos h0 hp i).2).tendsto.comp ((ht i).tendsto x)
    exact (((continuous_const.matrix_mul continuous_id).matrix_mulVec continuous_const).neg.tendsto _).comp h1
  · have h1 : Tendsto (fun x : Messages m s t => (atStart S x i)⁻¹) (𝓝 x) (𝓝 (atStart S x i)⁻¹) := (inv_continuousAt (cavity_pos h0 hp i).1).tendsto.comp ((hs i).tendsto x)
    exact (((continuous_const.matrix_mul continuous_id).matrix_mulVec continuous_const).neg.tendsto _).comp h1

omit [Fintype I] [DecidableEq ι] in
/-- **The potentials follow the precisions.** If the sweeps of the potentials with the damping `η` converge from every start with the precisions at `x`, then they converge to the same limit with any precisions `X k` that tend to `x`. -/
theorem follow (h0 : 0 ≤ x) (hp : ∀ v, (S v - load x v).PosDef) {ν : Potentials m s t} (hν : nextPot S R h x ν = ν) {η : ℝ} (hc : ∀ κ, Tendsto (fun k => (damp η (nextPot S R h x))^[k] κ) atTop (𝓝 ν)) {X : ℕ → Messages m s t}
    (hX : Tendsto X atTop (𝓝 x))
    {N : ℕ → Potentials m s t} (hN : ∀ k, N (k + 1) = damp η (nextPot S R h (X k)) (N k)) : Tendsto N atTop (𝓝 ν) := by
  have h1 := (damp_iff (nextPot_eq hν) η).1 hc
  have c1 : ∀ (h : ∀ v, m v → ℂ) κ, Tendsto (fun k => nextPot S R h (X k) κ) atTop (𝓝 (nextPot S R h x κ)) := fun h κ => (continuousAt_nextPot h0 hp κ).tendsto.comp hX
  have h2 := perturbed (f := fun k => (1 - (η : ℂ)) • 1 + (η : ℂ) • homog S R (X k)) (e := fun k => N k - ν) (d := fun k => (η : ℂ) • (nextPot S R h (X k) ν - ν)) (fun κ => by
      simp only [LinearMap.add_apply, LinearMap.smul_apply, one_apply_eq_self]
      exact tendsto_const_nhds.add ((c1 0 κ).const_smul _)) h1 (by
      have := ((c1 h ν).sub_const ν).const_smul (η : ℂ)
      rwa [hν, sub_self, smul_zero] at this) fun k => by
      rw [hN, damp, nextPot_affine (X k) ν (N k)]
      simp only [LinearMap.add_apply, LinearMap.smul_apply, one_apply_eq_self, smul_add, smul_sub, sub_smul, one_smul]
      abel
  simpa using h2.add_const ν

/-! ### The precisions with damping -/

/-- One damped step for the precisions. -/
noncomputable def dampNext (S : ∀ v, Matrix (m v) (m v) ℂ) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (θ : ℝ) (X : Messages m s t) : Messages m s t := (1 - (θ : ℂ)) • X + (θ : ℂ) • next S R X

theorem smul_matrix {n : Type*} [Fintype n] {a : ℝ} (ha : 0 ≤ a) {M : Matrix n n ℂ} (h : 0 ≤ M) : 0 ≤ (a : ℂ) • M :=
  Matrix.nonneg_iff_posSemidef.2 ((Matrix.nonneg_iff_posSemidef.1 h).smul (by exact_mod_cast ha))

omit [Fintype I] [∀ v, DecidableEq (m v)] [DecidableEq I] [Fintype ι] [DecidableEq ι] in
theorem smul_messages {a : ℝ} (ha : 0 ≤ a) {Z : Messages m s t} (h : 0 ≤ Z) : 0 ≤ (a : ℂ) • Z := ⟨fun i => smul_matrix ha (h.1 i), fun i => smul_matrix ha (h.2 i)⟩

omit [Fintype I] [DecidableEq ι] in
/-- With damping the messages for the precisions still increase from zero, stay below a fixed point, and one step does not make them smaller. -/
theorem damped_bounds (hx : next S R x = x) (h0 : 0 ≤ x) (hp : ∀ v, (S v - load x v).PosDef) {θ : ℝ} (t0 : 0 ≤ θ) (t1 : θ ≤ 1) (k : ℕ) :
    0 ≤ (dampNext S R θ)^[k] 0 ∧ (dampNext S R θ)^[k] 0 ≤ next S R ((dampNext S R θ)^[k] 0) ∧ (dampNext S R θ)^[k] 0 ≤ (dampNext S R θ)^[k + 1] 0 ∧ (dampNext S R θ)^[k] 0 ≤ x := by
  have e : ∀ X Y : Messages m s t, (1 - (θ : ℂ)) • X + (θ : ℂ) • Y = X + (θ : ℂ) • (Y - X) := fun X Y => by module
  have e' : ∀ X Y : Messages m s t, (1 - (θ : ℂ)) • X + (θ : ℂ) • Y = Y - ((1 - θ : ℝ) : ℂ) • (Y - X) := fun X Y => by push_cast; module
  have up : ∀ X : Messages m s t, X ≤ next S R X → X ≤ dampNext S R θ X := fun X h => by
    rw [dampNext, e]
    exact le_add_of_nonneg_right (smul_messages t0 (sub_nonneg.2 h))
  have down : ∀ X Y : Messages m s t, X ≤ Y → (1 - (θ : ℂ)) • X + (θ : ℂ) • Y ≤ Y := fun X Y h => by
    rw [e']
    exact sub_le_self _ (smul_messages (by linarith) (sub_nonneg.2 h))
  induction k with
  | zero =>
    have h1 : (0 : Messages m s t) ≤ next S R 0 := next_nonneg le_rfl (belief_pos hp h0)
    exact ⟨le_rfl, h1, up _ h1, h0⟩
  | succ k ih =>
    obtain ⟨a1, a2, a3, a4⟩ := ih
    rw [Function.iterate_succ_apply' _ (k + 1)]
    rw [Function.iterate_succ_apply'] at a3 ⊢
    obtain ⟨X, hX⟩ : ∃ X, X = (dampNext S R θ)^[k] 0 := ⟨_, rfl⟩
    rw [← hX] at a1 a2 a3 a4 ⊢
    have b1 : next S R X ≤ x := (next_mono h0 hp a4).trans_eq hx
    have b2 : dampNext S R θ X ≤ next S R X := down _ _ a2
    have b3 : dampNext S R θ X ≤ x := b2.trans b1
    have b4 : dampNext S R θ X ≤ next S R (dampNext S R θ X) := b2.trans (next_mono (a1.trans a3) (belief_pos hp b3) a3)
    exact ⟨a1.trans a3, b4, up _ b4, b3⟩

omit [Fintype I] [DecidableEq ι] in
/-- **The precisions converge from zero with every damping**, to the limit `x` that they have without damping. -/
theorem precisions_damped (hx : next S R x = x) (h0 : 0 ≤ x) (hp : ∀ v, (S v - load x v).PosDef) (hl : Tendsto (fun k => (next S R)^[k] 0) atTop (𝓝 x)) {θ : ℝ} (t0 : 0 < θ)
    (t1 : θ ≤ 1) : Tendsto (fun k => (dampNext S R θ)^[k] 0) atTop (𝓝 x) := by
  have hb := damped_bounds hx h0 hp t0.le t1
  have h1 : ∀ i, ∃ K, Tendsto (fun k => ((dampNext S R θ)^[k] 0).1 i) atTop (𝓝 K) := fun i => exists_limit (fun k => (hb k).1.1 i) (fun k => (hb k).2.2.1.1 i) fun k => (hb k).2.2.2.1 i
  have h2 : ∀ i, ∃ K, Tendsto (fun k => ((dampNext S R θ)^[k] 0).2 i) atTop (𝓝 K) := fun i => exists_limit (fun k => (hb k).1.2 i) (fun k => (hb k).2.2.1.2 i) fun k => (hb k).2.2.2.2 i
  choose a ha using h1
  choose b hb' using h2
  obtain ⟨y, hy⟩ : ∃ y : Messages m s t, y = (a, b) := ⟨_, rfl⟩
  have hly : Tendsto (fun k => (dampNext S R θ)^[k] 0) atTop (𝓝 y) := by rw [hy]; exact (tendsto_pi_nhds.2 ha).prodMk_nhds (tendsto_pi_nhds.2 hb')
  have y0 : 0 ≤ y := by rw [hy]; exact ⟨fun i => ge_of_tendsto' (ha i) fun k => (hb k).1.1 i, fun i => ge_of_tendsto' (hb' i) fun k => (hb k).1.2 i⟩
  have yx : y ≤ x := by rw [hy]; exact ⟨fun i => le_of_tendsto' (ha i) fun k => (hb k).2.2.2.1 i, fun i => le_of_tendsto' (hb' i) fun k => (hb k).2.2.2.2 i⟩
  have yp := belief_pos hp yx
  have h3 : dampNext S R θ y = y := by
    have h4 : Tendsto (fun k => dampNext S R θ ((dampNext S R θ)^[k] 0)) atTop (𝓝 (dampNext S R θ y)) :=
      (hly.const_smul (1 - (θ : ℂ))).add (((continuousAt_next (R := R) y0 yp).tendsto.comp hly).const_smul (θ : ℂ))
    refine tendsto_nhds_unique h4 ((hly.comp (tendsto_add_atTop_nat 1)).congr fun k => ?_)
    exact Function.iterate_succ_apply' _ k 0
  have h5 : next S R y = y := by
    have hθ : (θ : ℂ) ≠ 0 := by exact_mod_cast t0.ne'
    have h6 : (θ : ℂ) • (next S R y - y) = 0 := by
      have : (θ : ℂ) • (next S R y - y) = dampNext S R θ y - y := by rw [dampNext]; module
      rw [this, h3, sub_self]
    exact sub_eq_zero.1 ((smul_eq_zero.1 h6).resolve_left hθ)
  have xy : x ≤ y := by
    have h7 := fun k => (iterate_bounds (⟨y0, yp, h5.le⟩ : Upper S R y) k).2.2
    exact ⟨fun i => le_of_tendsto' ((tendsto_pi_nhds.1 ((continuous_fst.tendsto x).comp hl)) i) fun k => (h7 k).1 i, fun i => le_of_tendsto' ((tendsto_pi_nhds.1 ((continuous_snd.tendsto x).comp hl)) i) fun k => (h7 k).2 i⟩
  rwa [le_antisymm yx xy] at hly

/-! ### Both in the same sweep -/

/-- **One sweep for both**: the precisions with the damping `θ`, and the potentials with the damping `η` and the precisions from before the sweep. -/
noncomputable def sweep (S : ∀ v, Matrix (m v) (m v) ℂ) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (h : ∀ v, m v → ℂ) (θ η : ℝ) (p : Messages m s t × Potentials m s t) : Messages m s t × Potentials m s t :=
  (dampNext S R θ p.1, damp η (nextPot S R h p.1) p.2)

omit [Fintype I] [DecidableEq ι] in
/-- **Sweeps for both converge** if the precisions converge from zero and the potentials converge with the precisions at the limit. The damping `θ` of the precisions can be any number in `(0, 1]`. -/
theorem sweep_converge (hx : next S R x = x) (h0 : 0 ≤ x) (hp : ∀ v, (S v - load x v).PosDef) (hl : Tendsto (fun k => (next S R)^[k] 0) atTop (𝓝 x)) {ν : Potentials m s t} (hν : nextPot S R h x ν = ν) {η : ℝ}
    (hc : ∀ κ, Tendsto (fun k => (damp η (nextPot S R h x))^[k] κ) atTop (𝓝 ν)) {θ : ℝ} (t0 : 0 < θ) (t1 : θ ≤ 1) (κ : Potentials m s t) : Tendsto (fun k => (sweep S R h θ η)^[k] (0, κ)) atTop (𝓝 (x, ν)) := by
  have h1 : ∀ k, ((sweep S R h θ η)^[k] (0, κ)).1 = (dampNext S R θ)^[k] 0 := fun k => by
    induction k with
    | zero => rfl
    | succ k ih => rw [Function.iterate_succ_apply', Function.iterate_succ_apply', sweep, ih]
  have h2 := precisions_damped hx h0 hp hl t0 t1
  have h3 : Tendsto (fun k => ((sweep S R h θ η)^[k] (0, κ)).2) atTop (𝓝 ν) := follow h0 hp hν hc h2 fun k => by rw [Function.iterate_succ_apply', sweep, h1]
  exact (h2.congr fun k => (h1 k).symm).prodMk_nhds h3

omit [Fintype I] [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] [DecidableEq ι] in
theorem continuous_loadPot (v : I) : Continuous fun ν : Potentials m s t => loadPot ν v := by
  unfold loadPot
  refine continuous_finsetSum _ fun i _ => ?_
  have h : ∀ u, Continuous fun w : m u → ℂ => (Pi.single u w : ∀ v, m v → ℂ) v := fun u => by
    by_cases hu : u = v
    · subst hu; simp only [Pi.single_eq_same]; exact continuous_id
    · simp only [Pi.single_eq_of_ne (Ne.symm hu)]; exact continuous_const
  exact ((h (s i)).comp ((continuous_apply i).comp continuous_fst)).add ((h (t i)).comp ((continuous_apply i).comp continuous_snd))

theorem mulVec_tendsto {n : Type*} [Fintype n] {A : ℕ → Matrix n n ℂ} {B : Matrix n n ℂ} {a : ℕ → n → ℂ} {b : n → ℂ} (h1 : Tendsto A atTop (𝓝 B)) (h2 : Tendsto a atTop (𝓝 b)) : Tendsto (fun k => A k *ᵥ a k) atTop (𝓝 (B *ᵥ b)) := by
  refine tendsto_pi_nhds.2 fun i => ?_
  simp only [mulVec, dotProduct]
  exact tendsto_finsetSum _ fun j _ => (tendsto_pi_nhds.1 (tendsto_pi_nhds.1 h1 i) j).mul (tendsto_pi_nhds.1 h2 j)

theorem inv_tendsto {n : Type*} [Fintype n] [DecidableEq n] {A : ℕ → Matrix n n ℂ} {B : Matrix n n ℂ} (hB : B.PosDef) (h1 : Tendsto A atTop (𝓝 B)) : Tendsto (fun k => (A k)⁻¹) atTop (𝓝 B⁻¹) := (inv_continuousAt hB).tendsto.comp h1

omit [Fintype I] [DecidableEq ι] in
/-- The means depend continuously on the messages. -/
theorem mean_tendsto (hp : ∀ v, (S v - load x v).PosDef) {ν : Potentials m s t} {X : ℕ → Messages m s t} {N : ℕ → Potentials m s t} (h1 : Tendsto X atTop (𝓝 x)) (h2 : Tendsto N atTop (𝓝 ν)) (v : I) :
    Tendsto (fun k => mean S h (X k) (N k) v) atTop (𝓝 (mean S h x ν v)) := by
  have a1 : Tendsto (fun k => load (X k) v) atTop (𝓝 (load x v)) := ((continuous_load v).tendsto x).comp h1
  have a2 : Tendsto (fun k => loadPot (N k) v) atTop (𝓝 (loadPot ν v)) := ((continuous_loadPot v).tendsto ν).comp h2
  simp only [mean]
  exact mulVec_tendsto (inv_tendsto (hp v) (a1.const_sub (S v))) (a2.const_add (h v))

variable {c : ι → ℝ}

/-- **Damping while the precisions still change.** The condition is the one of `damping_vector`. Each sweep updates the precisions with a damping `θ` in `(0, 1]` and the potentials with a damping `η` in `(0, 1 / 15]`, from the
messages of the sweep before. The precisions start
at zero, and the potentials anywhere. Then both converge, to a limit `(x, ν)` that does not depend on `θ`, on `η` or on the start of the potentials, the beliefs at the limit are positive, and the means tend to the solution `μ` of
`J μ = h`, where `J` is the joint precision. -/
theorem together (hst : ∀ i, s i ≠ t i) (hc0 : ∀ i, 0 < c i) (hc : ∀ i, c i ≤ 7 / 20) (hR : ∀ i, (R i)ᴴ * R i ≤ ((c i ^ 2 : ℝ) : ℂ) • 1) (h1 : ∀ i, around s t (fun j => c j ^ 2) (s i) - c i ^ 2 ≤ 1 / 4)
    (h2 : ∀ i, around s t (fun j => c j ^ 2) (t i) - c i ^ 2 ≤ 1 / 4) (hM : (mixed s t R c).PosDef) (h : ∀ v, m v → ℂ) :
    ∃ (x : Messages m s t) (ν : Potentials m s t) (μ : ∀ v, m v → ℂ), (∀ v, (ones m v - load x v).PosDef) ∧ (whole s t (ones m) R *ᵥ fun z => μ z.1 z.2) = (fun z => h z.1 z.2) ∧
      ∀ θ η : ℝ, 0 < θ → θ ≤ 1 → 0 < η → η ≤ 1 / 15 → ∀ κ, Tendsto (fun k => (sweep (ones m) R h θ η)^[k] (0, κ)) atTop (𝓝 (x, ν)) ∧
        ∀ v, Tendsto (fun k => mean (ones m) h ((sweep (ones m) R h θ η)^[k] (0, κ)).1 ((sweep (ones m) R h θ η)^[k] (0, κ)).2 v) atTop (𝓝 (μ v)) := by
  obtain ⟨-, x, a1, a2, a3, a4, a5⟩ := damping_vector hst hc0 hc hR h1 h2 hM
  obtain ⟨ν, ⟨hν, b⟩, -⟩ := a5 h
  refine ⟨x, ν, mean (ones m) h x ν, a4, exact_means a2 a3 a4 hν, fun θ η t0 t1 e0 e1 κ => ?_⟩
  have h3 := sweep_converge a2 a3 a4 a1 hν (b η e0 e1) t0 t1 κ
  exact ⟨h3, mean_tendsto a4 ((continuous_fst.tendsto _).comp h3) ((continuous_snd.tendsto _).comp h3)⟩

end Lenticulum.DampingTogether
