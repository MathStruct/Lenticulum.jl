import Mathlib

/-!
# Belief propagation with vector variables and wide factors

`vault/Gaussian Graphs/Loopy Message Passing.md`, "Vector variables and wide factors". Messages are functions, the
negative logarithms of the usual ones, and a message is an infimum over the other variables of the factor. For
Gaussian factors the infimum and the integral differ by a constant, so this is Gaussian belief propagation, with
variables in any space and factors on any number of them. `prior v x = ½ xᵀ Λ x` gives the precisions alone.

* `precisions_converge`: with proper priors the precisions converge from every start, at an explicit linear rate.
* `exact_of_fixed`: messages that are consistent at the cavity minimisers, as at a fixed point, have stationary beliefs
  only at a stationary point of the joint. It is stated with gradients; `MinSumFixed` derives them from a fixed point of `step`.
* `means_diverge`: the means need not converge: four variables with proper priors, four factors on three of them.
-/

open Filter Topology Function

namespace Lenticulum.MinSum

variable {V F : Type*} [DecidableEq V] [Fintype F] [DecidableEq F] {E : V → Type*}

/-- A factor graph: each factor is a function of the variables in its scope. -/
structure Graph (F : Type*) (E : V → Type*) where
  scope : F → Finset V
  prior : ∀ v, E v → ℝ
  factor : F → (∀ v, E v) → ℝ
  factor_congr : ∀ f y z, (∀ v ∈ scope f, y v = z v) → factor f y = factor f z

variable (G : Graph F E)

/-- What `w` tells the factor `f`: its prior and the messages of its other factors. -/
def cavity (M : F → ∀ v, E v → ℝ) (f : F) (w : V) (x : E w) : ℝ :=
  G.prior w x + ∑ g with g ≠ f ∧ w ∈ G.scope g, M g w x

/-- What the factor `f` minimises for its message to `v`. -/
def cost (M : F → ∀ v, E v → ℝ) (f : F) (v : V) (x : E v) (y : ∀ v, E v) : ℝ :=
  G.factor f (update y v x) + ∑ w ∈ (G.scope f).erase v, cavity G M f w (y w)

/-- One round trip of flooding: the new messages from factors to variables. -/
noncomputable def step (M : F → ∀ v, E v → ℝ) (f : F) (v : V) (x : E v) : ℝ := ⨅ y, cost G M f v x y

/-- The belief of `v`: its prior and all its messages. -/
def belief (M : F → ∀ v, E v → ℝ) (v : V) (x : E v) : ℝ := G.prior v x + ∑ g with v ∈ G.scope g, M g v x

/-! ### Precisions -/

/-- Nonnegative functions, with every factor bounded by the prior of a variable when the others are zero. Nonnegative
quadratic forms in finite dimension with positive definite priors have such a `C`. The factors vanish at zero, so a
graph with shifted factors such as `triples` is not `Proper`: only the graph of its homogeneous quadratic parts is,
and that one has the same precisions. -/
structure Proper [∀ v, Zero (E v)] (C : ℝ) : Prop where
  prior_nonneg : ∀ v x, 0 ≤ G.prior v x
  prior_zero : ∀ v, G.prior v 0 = 0
  factor_nonneg : ∀ f y, 0 ≤ G.factor f y
  factor_le : ∀ f v x, G.factor f (update 0 v x) ≤ C * G.prior v x

/-- Messages between zero and `C` times the prior. -/
def Bounded (C : ℝ) (M : F → ∀ v, E v → ℝ) : Prop := ∀ f v x, 0 ≤ M f v x ∧ M f v x ≤ C * G.prior v x

section Precisions

variable {G} [∀ v, Zero (E v)] {C : ℝ} {M M' : F → ∀ v, E v → ℝ}

omit [∀ v, Zero (E v)] in
theorem prior_le_cavity (hM : Bounded G C M) (f : F) (w : V) (x : E w) : G.prior w x ≤ cavity G M f w x :=
  le_add_of_nonneg_right (Finset.sum_nonneg fun g _ => (hM g w x).1)

theorem cost_nonneg (hG : Proper G C) (hM : Bounded G C M) (f : F) (v : V) (x : E v) (y : ∀ v, E v) :
    0 ≤ cost G M f v x y :=
  add_nonneg (hG.factor_nonneg _ _)
    (Finset.sum_nonneg fun w _ => (hG.prior_nonneg w _).trans (prior_le_cavity hM f w _))

theorem step_le_cost (hG : Proper G C) (hM : Bounded G C M) (f : F) (v : V) (x : E v) (y : ∀ v, E v) :
    step G M f v x ≤ cost G M f v x y :=
  ciInf_le ⟨0, by rintro _ ⟨y, rfl⟩; exact cost_nonneg hG hM f v x y⟩ y

/-- The step is increasing, and at most homogeneous of degree one. -/
theorem step_le_mul (hG : Proper G C) (hM : Bounded G C M) {k : ℝ} (hk : 1 ≤ k)
    (h : ∀ f w x, cavity G M f w x ≤ k * cavity G M' f w x) (f : F) (v : V) (x : E v) :
    step G M f v x ≤ k * step G M' f v x := by
  rw [step, step, Real.mul_iInf_of_nonneg (by linarith)]
  refine le_ciInf fun y => (step_le_cost hG hM f v x y).trans ?_
  rw [cost, cost, mul_add, Finset.mul_sum]
  exact add_le_add (le_mul_of_one_le_left (hG.factor_nonneg _ _) hk) (Finset.sum_le_sum fun w _ => h f w _)

theorem step_mono (hG : Proper G C) (hM : Bounded G C M) (h : ∀ f v x, M f v x ≤ M' f v x) (f : F) (v : V)
    (x : E v) : step G M f v x ≤ step G M' f v x := by
  have h1 := step_le_mul (M' := M') hG hM le_rfl (fun f w x => by
    rw [one_mul]; exact add_le_add_right (Finset.sum_le_sum fun g _ => h g w x) _) f v x
  rwa [one_mul] at h1

theorem bounded_step (hG : Proper G C) (hM : Bounded G C M) : Bounded G C (step G M) := fun f v x => by
  refine ⟨Real.iInf_nonneg fun y => cost_nonneg hG hM f v x y, (step_le_cost hG hM f v x 0).trans ?_⟩
  have h1 : ∀ w, cavity G M f w 0 = 0 := fun w => by
    have h2 : ∀ g, M g w 0 = 0 := fun g => by
      have h3 := hM g w 0
      rw [hG.prior_zero, mul_zero] at h3
      exact le_antisymm h3.2 h3.1
    simp [cavity, hG.prior_zero, h2]
  simpa [cost, h1] using hG.factor_le f v x

theorem bounded_iterate (hG : Proper G C) (hM : Bounded G C M) (n : ℕ) : Bounded G C ((step G)^[n] M) := by
  induction n with
  | zero => exact hM
  | succ n ih => rw [iterate_succ_apply']; exact bounded_step hG ih

theorem sum_le (hC : 0 ≤ C) (hG : Proper G C) (hM : Bounded G C M) (f : F) (w : V) (x : E w) :
    ∑ g with g ≠ f ∧ w ∈ G.scope g, M g w x ≤ Fintype.card F * C * G.prior w x := by
  refine (Finset.sum_le_card_nsmul _ _ _ fun g _ => (hM g w x).2).trans ?_
  rw [nsmul_eq_mul, mul_assoc]
  exact mul_le_mul_of_nonneg_right (by exact_mod_cast Finset.card_le_univ _) (mul_nonneg hC (hG.prior_nonneg w x))

/-- The rate: `N / (1 + N)`, for `N = C` times the number of factors. -/
noncomputable def rate (F : Type*) [Fintype F] (C : ℝ) : ℝ := Fintype.card F * C / (1 + Fintype.card F * C)

omit [DecidableEq F] in
theorem rate_nonneg (hC : 0 ≤ C) : 0 ≤ rate F C := by unfold rate; positivity

omit [DecidableEq F] in
theorem rate_lt_one (hC : 0 ≤ C) : rate F C < 1 := by
  have : 0 ≤ Fintype.card F * C := by positivity
  rw [rate, div_lt_one (by linarith)]; linarith

/-- **Two runs approach each other**, whatever their starts: the ratio of their messages tends to one. -/
theorem iterate_le_mul (hC : 0 ≤ C) (hG : Proper G C) (hM : Bounded G C M) (hM' : Bounded G C M') (n : ℕ) :
    ∀ f v x, (step G)^[n + 1] M f v x ≤
      (1 + Fintype.card F * C * rate F C ^ n) * (step G)^[n + 1] M' f v x := by
  have hN : 0 ≤ Fintype.card F * C := by positivity
  induction n with
  | zero =>
    refine step_le_mul hG hM (by simpa using hN) fun f w x => ?_
    have h1 := sum_le hC hG hM f w x
    have h2 := mul_le_mul_of_nonneg_left (prior_le_cavity hM' f w x) (by linarith : 0 ≤ 1 + Fintype.card F * C)
    rw [pow_zero, mul_one]
    refine le_trans ?_ h2
    rw [cavity]; linarith
  | succ n ih =>
    intro f v x
    set t := Fintype.card F * C * rate F C ^ n
    have ht : 0 ≤ t := mul_nonneg hN (pow_nonneg (rate_nonneg hC) n)
    have hs : Fintype.card F * C * rate F C ^ (n + 1) = rate F C * t := by simp only [t]; ring
    have hB := bounded_iterate hG hM' (n + 1)
    rw [iterate_succ_apply' _ (n + 1), iterate_succ_apply' _ (n + 1), hs]
    refine step_le_mul hG (bounded_iterate hG hM (n + 1))
      (by linarith [mul_nonneg (rate_nonneg (F := F) hC) ht]) (fun f w x => ?_) f v x
    set A := ∑ g with g ≠ f ∧ w ∈ G.scope g, (step G)^[n + 1] M' g w x with hA
    have h1 : ∑ g with g ≠ f ∧ w ∈ G.scope g, (step G)^[n + 1] M g w x ≤ (1 + t) * A := by
      rw [hA, Finset.mul_sum]; exact Finset.sum_le_sum fun g _ => ih g w x
    have h2 : A ≤ Fintype.card F * C * G.prior w x := sum_le hC hG hB f w x
    have h3 : A ≤ rate F C * (G.prior w x + A) := by
      rw [rate, div_mul_eq_mul_div, le_div_iff₀ (by linarith)]; linarith
    have h4 := mul_le_mul_of_nonneg_left h3 ht
    rw [cavity, cavity, ← hA]
    linarith

theorem iterate_mono (hG : Proper G C) (hM : Bounded G C M) (h : ∀ f v x, M f v x ≤ M' f v x) (hM' : Bounded G C M') (n : ℕ) :
    ∀ f v x, (step G)^[n] M f v x ≤ (step G)^[n] M' f v x := by
  induction n with
  | zero => exact h
  | succ n ih =>
    intro f v x
    rw [iterate_succ_apply', iterate_succ_apply']
    exact step_mono hG (bounded_iterate hG hM n) ih f v x

/-- A mixture of two states. -/
def mixture (t : ℝ) (M M' : F → ∀ v, E v → ℝ) : F → ∀ v, E v → ℝ := fun f v x => t * M f v x + (1 - t) * M' f v x

omit [∀ v, Zero (E v)] [DecidableEq F] in
theorem bounded_mixture (hM : Bounded G C M) (hM' : Bounded G C M') {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 1) :
    Bounded G C (mixture t M M') := fun f v x => by
  have h2 : 0 ≤ 1 - t := by linarith
  refine ⟨add_nonneg (mul_nonneg h0 (hM f v x).1) (mul_nonneg h2 (hM' f v x).1), ?_⟩
  have h3 := mul_le_mul_of_nonneg_left (hM f v x).2 h0
  have h4 := mul_le_mul_of_nonneg_left (hM' f v x).2 h2
  unfold mixture
  linarith

/-- **The step is concave**: it is an infimum of functions that are affine in the messages. -/
theorem step_concave (hG : Proper G C) (hM : Bounded G C M) (hM' : Bounded G C M') {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 1) (f : F)
    (v : V) (x : E v) : mixture t (step G M) (step G M') f v x ≤ step G (mixture t M M') f v x := by
  refine le_ciInf fun y => ?_
  have h2 := mul_le_mul_of_nonneg_left (step_le_cost hG hM f v x y) h0
  have h3 := mul_le_mul_of_nonneg_left (step_le_cost hG hM' f v x y) (by linarith : 0 ≤ 1 - t)
  have h4 : cost G (mixture t M M') f v x y = t * cost G M f v x y + (1 - t) * cost G M' f v x y := by
    simp only [cost, cavity, mixture, Finset.sum_add_distrib, ← Finset.mul_sum]
    ring
  rw [h4]
  exact add_le_add h2 h3

theorem iterate_concave (hG : Proper G C) (hM : Bounded G C M) (hM' : Bounded G C M') {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 1)
    (n : ℕ) : ∀ f v x, mixture t ((step G)^[n] M) ((step G)^[n] M') f v x ≤ (step G)^[n] (mixture t M M') f v x := by
  induction n with
  | zero => exact fun f v x => le_rfl
  | succ n ih =>
    intro f v x
    have hb := bounded_iterate hG hM n
    have hb' := bounded_iterate hG hM' n
    simp only [iterate_succ_apply']
    exact (step_concave hG hb hb' h0 h1 f v x).trans (step_mono hG (bounded_mixture hb hb' h0 h1) ih f v x)

/-- **The gap shrinks by `1 - θ` in every `k` sweeps**, if `k` sweeps from zero reach the part `θ` of `k` sweeps from a state `M` that the
step lowers. `θ` can be computed from these `k` sweeps, and does not compare a factor with the prior. -/
theorem iterate_gain (hC : 0 ≤ C) (hG : Proper G C) (hM : Bounded G C M) (hM1 : ∀ f v x, step G M f v x ≤ M f v x) {θ : ℝ}
    (h0 : 0 ≤ θ) (h1 : θ ≤ 1) {k : ℕ}
    (hθ : ∀ f v x, θ * (step G)^[k] M f v x ≤ (step G)^[k] (fun _ _ _ => 0) f v x) (m : ℕ) :
    ∀ f v x, (1 - (1 - θ) ^ m) * (step G)^[k * m] M f v x ≤ (step G)^[k * m] (fun _ _ _ => 0) f v x := by
  have hz : Bounded G C fun _ _ _ => 0 := fun f v x => ⟨le_rfl, mul_nonneg hC (hG.prior_nonneg v x)⟩
  have hdec : ∀ n f v x, (step G)^[n] M f v x ≤ M f v x := fun n => by
    induction n with
    | zero => exact fun f v x => le_rfl
    | succ n ih =>
      intro f v x
      rw [iterate_succ_apply']
      exact (step_mono hG (bounded_iterate hG hM n) ih f v x).trans (hM1 f v x)
  have hs0 : 0 ≤ 1 - θ := by linarith
  have hs1 : 1 - θ ≤ 1 := by linarith
  induction m with
  | zero => intro f v x; simp
  | succ m ih =>
    intro f v x
    have hp0 := pow_nonneg hs0 m
    have hp1 := pow_le_one₀ hs0 hs1 (n := m)
    have ht0 : 0 ≤ 1 - (1 - θ) ^ m := by linarith
    have ht1 : 1 - (1 - θ) ^ m ≤ 1 := by linarith
    have hb := bounded_iterate hG hM (k * m)
    have h2 := iterate_concave hG hb hz ht0 ht1 k f v x
    have h3 := iterate_mono (M' := (step G)^[k * m] fun _ _ _ => 0) hG (bounded_mixture hb hz ht0 ht1)
      (fun f v x => by simpa [mixture] using ih f v x) (bounded_iterate hG hz _) k f v x
    have h4 := iterate_mono hG hb (hdec (k * m)) hM k f v x
    have h5 := mul_le_mul_of_nonneg_left ((mul_le_mul_of_nonneg_left h4 h0).trans (hθ f v x)) hp0
    rw [← iterate_add_apply, show k + k * m = k * (m + 1) by ring] at h3
    simp only [mixture, ← iterate_add_apply, show k + k * m = k * (m + 1) by ring] at h2 h4 h5
    rw [pow_succ]
    linarith

/-- With one sweep, `1 - rate` is always such a part: the gain is never worse than the rate of `iterate_le_mul`. -/
theorem one_sub_rate_le (hC : 0 ≤ C) (hG : Proper G C) (hM : Bounded G C M) (hM' : Bounded G C M') (f : F) (v : V) (x : E v) :
    (1 - rate F C) * (step G)^[1] M f v x ≤ (step G)^[1] M' f v x := by
  have hN : 0 ≤ Fintype.card F * C := by positivity
  have h1 := iterate_le_mul hC hG hM hM' 0 f v x
  have h2 : 1 - rate F C = 1 / (1 + Fintype.card F * C) := by rw [rate]; field_simp; ring
  rw [h2, div_mul_eq_mul_div, one_mul, div_le_iff₀ (by linarith)]
  simpa [mul_comm] using h1

/-- **The precisions converge**, for the homogeneous quadratic parts of the factors: there is one fixed point `S`, and from every start between zero and a multiple of the
prior the messages converge to it, relative to the prior and at a linear rate. -/
theorem precisions_converge (hC : 0 ≤ C) (hG : Proper G C) :
    ∃ S : F → ∀ v, E v → ℝ, Bounded G C S ∧ step G S = S ∧ ∀ B M, C ≤ B → Bounded G B M → ∀ n f v x,
      |(step G)^[n + 1] M f v x - S f v x| ≤ Fintype.card F * B * rate F B ^ n * (B * G.prior v x) := by
  set z : F → ∀ v, E v → ℝ := fun _ _ _ => 0
  have hz : Bounded G C z := fun f v x => ⟨le_rfl, mul_nonneg hC (hG.prior_nonneg v x)⟩
  have hb := bounded_iterate hG hz
  have hmono : ∀ f v x, Monotone fun n => (step G)^[n] z f v x := fun f v x =>
    monotone_nat_of_le_succ fun n => by
      induction n generalizing f v x with
      | zero => exact (hb 1 f v x).1
      | succ n ih =>
        rw [iterate_succ_apply', iterate_succ_apply' _ (n + 1)]
        exact step_mono hG (hb n) ih f v x
  have hbdd : ∀ f v x, BddAbove (Set.range fun n => (step G)^[n] z f v x) := fun f v x =>
    ⟨C * G.prior v x, by rintro _ ⟨n, rfl⟩; exact (hb n f v x).2⟩
  set S : F → ∀ v, E v → ℝ := fun f v x => ⨆ n, (step G)^[n] z f v x with hSdef
  have hle : ∀ n f v x, (step G)^[n] z f v x ≤ S f v x := fun n f v x => le_ciSup (hbdd f v x) n
  have hS : Bounded G C S := fun f v x => ⟨hle 0 f v x, ciSup_le fun n => (hb n f v x).2⟩
  have hr := rate_nonneg (F := F) hC
  have hN : 0 ≤ Fintype.card F * C := by positivity
  have hSle : ∀ n f v x, S f v x ≤ (1 + Fintype.card F * C * rate F C ^ n) * (step G)^[n + 1] z f v x :=
    fun n f v x => ciSup_le fun m => by
      refine (hmono f v x (Nat.le_add_left m (n + 1))).trans ?_
      simp only [iterate_add_apply]
      exact iterate_le_mul hC hG (hb m) hz n f v x
  have hfix : step G S = S := by
    ext f v x
    refine le_antisymm ?_ (ciSup_le fun n => (hmono f v x n.le_succ).trans ?_)
    · have h1 : ∀ n : ℕ, step G S f v x ≤ (1 + Fintype.card F * C * rate F C ^ n) * S f v x := fun n => by
        have h2 : 0 ≤ Fintype.card F * C * rate F C ^ n := mul_nonneg hN (pow_nonneg hr n)
        refine (step_le_mul (M' := (step G)^[n + 1] z) hG hS (le_add_of_nonneg_right h2) (fun f w x => ?_) f v x).trans ?_
        · rw [cavity, cavity, mul_add, Finset.mul_sum]
          exact add_le_add (le_mul_of_one_le_left (hG.prior_nonneg w x) (by linarith))
            (Finset.sum_le_sum fun g _ => hSle n g w x)
        · rw [← iterate_succ_apply' (step G) (n + 1)]
          exact mul_le_mul_of_nonneg_left (hle _ f v x) (by linarith)
      have h3 : Tendsto (fun n : ℕ => (1 + Fintype.card F * C * rate F C ^ n) * S f v x) atTop (𝓝 (S f v x)) := by
        simpa using (((tendsto_pow_atTop_nhds_zero_of_lt_one hr (rate_lt_one hC)).const_mul
          (Fintype.card F * C)).const_add 1).mul_const (S f v x)
      exact ge_of_tendsto' h3 h1
    · simp only [iterate_succ_apply']
      exact step_mono hG (hb n) (hle n) f v x
  refine ⟨S, hS, hfix, fun B M hCB hM n f v x => ?_⟩
  have hB := hC.trans hCB
  have hGB : Proper G B := ⟨hG.prior_nonneg, hG.prior_zero, hG.factor_nonneg, fun f v x =>
    (hG.factor_le f v x).trans (mul_le_mul_of_nonneg_right hCB (hG.prior_nonneg v x))⟩
  have hSB : Bounded G B S := fun f v x =>
    ⟨(hS f v x).1, (hS f v x).2.trans (mul_le_mul_of_nonneg_right hCB (hG.prior_nonneg v x))⟩
  have hit : (step G)^[n + 1] S = S := iterate_fixed hfix _
  have h1 := iterate_le_mul hB hGB hM hSB n f v x
  have h2 := iterate_le_mul hB hGB hSB hM n f v x
  rw [hit] at h1 h2
  have h3 : 0 ≤ Fintype.card F * B * rate F B ^ n := mul_nonneg (by positivity) (pow_nonneg (rate_nonneg hB) n)
  have h4 := mul_le_mul_of_nonneg_left (hSB f v x).2 h3
  have h5 := mul_le_mul_of_nonneg_left (bounded_iterate hGB hM (n + 1) f v x).2 h3
  rw [abs_le]
  constructor <;> linarith

end Precisions

/-! ### Fixed points -/

/-- **At a fixed point, stationary beliefs give a stationary point of the joint**; for Gaussians these are the means. Everything is given by gradients: `p` of the priors, `g` of the
factors, `m` of the messages. `hfix` says that `m f v x` is the gradient at `v` of the factor `f`, where the other
variables `z` minimise what `f` minimises. If `μ v` is a stationary point of each belief, `μ` is one of the whole. -/
theorem exact_of_fixed [∀ v, NormedAddCommGroup (E v)] [∀ v, InnerProductSpace ℝ (E v)]
    {scope : F → Finset V} {p : ∀ v, E v → E v} {g : F → (∀ v, E v) → ∀ v, E v} {m : F → ∀ v, E v → E v}
    (hloc : ∀ f y z, (∀ v ∈ scope f, y v = z v) → ∀ v ∈ scope f, g f y v = g f z v)
    (hmono : ∀ f y z, 0 ≤ ∑ v ∈ scope f, inner ℝ (g f y v - g f z v) (y v - z v))
    (hcav : ∀ f, ∀ v ∈ scope f, ∀ x x', x ≠ x' →
      0 < inner ℝ ((p v x + ∑ k with k ≠ f ∧ v ∈ scope k, m k v x) -
        (p v x' + ∑ k with k ≠ f ∧ v ∈ scope k, m k v x')) (x - x'))
    (hfix : ∀ f, ∀ v ∈ scope f, ∀ x, ∃ z : ∀ v, E v, z v = x ∧ m f v x = g f z v ∧
      ∀ w ∈ scope f, w ≠ v → g f z w + (p w (z w) + ∑ k with k ≠ f ∧ w ∈ scope k, m k w (z w)) = 0)
    {μ : ∀ v, E v} (hμ : ∀ v, p v (μ v) + ∑ f with v ∈ scope f, m f v (μ v) = 0) (v : V) :
    p v (μ v) + ∑ f with v ∈ scope f, g f μ v = 0 := by
  set c : F → ∀ v, E v → E v := fun f v x => p v x + ∑ k with k ≠ f ∧ v ∈ scope k, m k v x with hc
  have hsplit : ∀ f, ∀ v ∈ scope f, m f v (μ v) + c f v (μ v) = 0 := fun f v hv => by
    rw [← hμ v, ← Finset.add_sum_erase _ _ (Finset.mem_filter.2 ⟨Finset.mem_univ f, hv⟩)]
    have h1 : (Finset.univ.filter fun k => v ∈ scope k).erase f =
        Finset.univ.filter fun k => k ≠ f ∧ v ∈ scope k := by ext k; simp
    rw [h1]
    simp only [hc]
    abel
  -- the minimiser of the factor's belief
  have hz : ∀ f, ∀ v ∈ scope f, ∃ z : ∀ v, E v, z v = μ v ∧ m f v (μ v) = g f z v ∧
      ∀ w ∈ scope f, g f z w + c f w (z w) = 0 := fun f v hv => by
    obtain ⟨z, h1, h2, h3⟩ := hfix f v hv (μ v)
    refine ⟨z, h1, h2, fun w hw => ?_⟩
    by_cases hwv : w = v
    · subst hwv; rw [← h2, h1]; exact hsplit f w hw
    · exact h3 w hw hwv
  have huniq : ∀ f (y z : ∀ v, E v), (∀ w ∈ scope f, g f y w + c f w (y w) = 0) →
      (∀ w ∈ scope f, g f z w + c f w (z w) = 0) → ∀ w ∈ scope f, y w = z w := fun f y z hy hz => by
    by_contra hne
    push Not at hne
    obtain ⟨w, hw, hne⟩ := hne
    have h1 : 0 < ∑ v ∈ scope f, inner ℝ (c f v (y v) - c f v (z v)) (y v - z v) :=
      Finset.sum_pos' (fun v hv => by
        by_cases h : y v = z v
        · simp [h]
        · exact (hcav f v hv _ _ h).le) ⟨w, hw, hcav f w hw _ _ hne⟩
    have h2 : ∑ v ∈ scope f, inner ℝ (g f y v - g f z v) (y v - z v) =
        -∑ v ∈ scope f, inner ℝ (c f v (y v) - c f v (z v)) (y v - z v) := by
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun v hv => ?_
      rw [← inner_neg_left, eq_neg_of_add_eq_zero_left (hy v hv), eq_neg_of_add_eq_zero_left (hz v hv)]
      congr 1; abel
    linarith [hmono f y z]
  rw [← hμ v]
  congr 1
  refine Finset.sum_congr rfl fun f hf => ?_
  have hv := (Finset.mem_filter.1 hf).2
  obtain ⟨z, -, h2, h3⟩ := hz f v hv
  rw [h2]
  refine hloc f μ z (fun w hw => ?_) v hv
  obtain ⟨z', h1', -, h3'⟩ := hz f w hw
  rw [← h1']
  exact huniq f z' z h3' h3 w hw

/-! ### Means that diverge -/

/-- Four variables with prior `N(0, 3)`, and for each three of them an observation `1 = x + y + z` with variance
one. Factor `f` leaves out variable `f`. -/
noncomputable def triples : Graph (V := Fin 4) (Fin 4) fun _ => ℝ where
  scope f := Finset.univ.erase f
  prior _ x := x ^ 2 / 6
  factor f y := (∑ i ∈ Finset.univ.erase f, y i - 1) ^ 2 / 2
  factor_congr f y z h := by rw [Finset.sum_congr rfl h]

/-- All messages are `a x² / 2 - b x`, up to one constant. -/
def Has (M : Fin 4 → Fin 4 → ℝ → ℝ) (a b : ℝ) : Prop := ∃ c, ∀ f v, v ≠ f → ∀ x, M f v x = a * x ^ 2 / 2 - b * x + c

theorem has_step {M : Fin 4 → Fin 4 → ℝ → ℝ} {a b : ℝ} (ha : 0 ≤ a) (hM : Has M a b) :
    Has (step triples M) ((1 / 3 + 2 * a) / (7 / 3 + 2 * a)) ((1 / 3 + 2 * a - 4 * b) / (7 / 3 + 2 * a)) := by
  obtain ⟨c, hM⟩ := hM
  have hcav : ∀ f w, w ≠ f → ∀ x, cavity triples M f w x = (1 / 3 + 2 * a) * x ^ 2 / 2 - 2 * b * x + 2 * c := by
    intro f w hw x
    have hcard : (Finset.univ.filter fun g : Fin 4 => g ≠ f ∧ w ∈ Finset.univ.erase g).card = 2 := by
      revert f w; decide
    have h1 : ∑ g with g ≠ f ∧ w ∈ triples.scope g, M g w x = 2 * (a * x ^ 2 / 2 - b * x + c) := by
      rw [Finset.sum_congr rfl fun g hg => hM g w (Finset.mem_erase.1 (Finset.mem_filter.1 hg).2.2).1 x,
        Finset.sum_const]
      change (Finset.univ.filter fun g : Fin 4 => g ≠ f ∧ w ∈ Finset.univ.erase g).card • _ = _
      rw [hcard, two_nsmul]; ring
    rw [cavity, h1]
    simp only [triples]
    ring
  set P := 1 / 3 + 2 * a with hP
  have hP0 : 0 < P := by positivity
  have hP2 : 7 / 3 + 2 * a = P + 2 := by rw [hP]; ring
  rw [hP2]
  refine ⟨P / (P + 2) * (4 * b / P - 1) ^ 2 / 2 - 4 * b ^ 2 / P + 4 * c, fun f v hv x => ?_⟩
  obtain ⟨u, w, huw, hs⟩ : ∃ u w, u ≠ w ∧ ((Finset.univ : Finset (Fin 4)).erase f).erase v = {u, w} :=
    Finset.card_eq_two.1 (by revert f v; decide)
  have hu : u ∈ ((Finset.univ : Finset (Fin 4)).erase f).erase v := by simp [hs]
  have hw : w ∈ ((Finset.univ : Finset (Fin 4)).erase f).erase v := by simp [hs]
  simp only [Finset.mem_erase, Finset.mem_univ, and_true] at hu hw
  have hcost : ∀ y : Fin 4 → ℝ, cost triples M f v x y = (x + (y u + y w) - 1) ^ 2 / 2 +
      ((P * y u ^ 2 / 2 - 2 * b * y u + 2 * c) + (P * y w ^ 2 / 2 - 2 * b * y w + 2 * c)) := fun y => by
    have h1 : ∑ i ∈ (Finset.univ : Finset (Fin 4)).erase f, update y v x i = x + (y u + y w) := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_erase.2 ⟨hv, Finset.mem_univ v⟩), hs, Finset.sum_pair huw]
      simp [hu.1, hw.1]
    rw [cost]
    change (∑ i ∈ (Finset.univ : Finset (Fin 4)).erase f, update y v x i - 1) ^ 2 / 2 +
      ∑ w ∈ ((Finset.univ : Finset (Fin 4)).erase f).erase v, cavity triples M f w (y w) = _
    rw [h1, hs, Finset.sum_pair huw, hcav f u hu.2, hcav f w hw.2]
  set r := (P * (x - 1) + 4 * b) / (P + 2) with hr
  set s := (2 * b - r) / P with hsdef
  have hkey : ∀ y : Fin 4 → ℝ, cost triples M f v x y =
      (P / (P + 2) * x ^ 2 / 2 - (P - 4 * b) / (P + 2) * x +
        (P / (P + 2) * (4 * b / P - 1) ^ 2 / 2 - 4 * b ^ 2 / P + 4 * c)) +
      (((y u - s) + (y w - s)) ^ 2 / 2 + P / 2 * ((y u - s) ^ 2 + (y w - s) ^ 2)) := fun y => by
    rw [hcost, hsdef, hr]
    field_simp
    ring
  refine le_antisymm ?_ (le_ciInf fun y => ?_)
  · have hbdd : BddBelow (Set.range fun y => cost triples M f v x y) :=
      ⟨P / (P + 2) * x ^ 2 / 2 - (P - 4 * b) / (P + 2) * x +
        (P / (P + 2) * (4 * b / P - 1) ^ 2 / 2 - 4 * b ^ 2 / P + 4 * c), by
        rintro _ ⟨y, rfl⟩
        simp only [hkey]
        exact le_add_of_nonneg_right (by positivity)⟩
    exact (ciInf_le hbdd fun _ => s).trans (by rw [hkey]; simp)
  · rw [hkey]
    exact le_add_of_nonneg_right (by positivity)

/-- The messages of flooding from uninformative ones: the precision stays below `1 / 3`, and the linear term
leaves its fixed point by a factor `4 / 3` at least in each round trip. -/
theorem triples_iterate (n : ℕ) : ∃ a b : ℝ, Has ((step triples)^[n] fun _ _ _ => 0) a b ∧ 0 ≤ a ∧ a ≤ 1 / 3 ∧
    (4 / 3 : ℝ) ^ n / 28 ≤ |b - 1 / 28 - 9 / 28 * a| := by
  induction n with
  | zero => exact ⟨0, 0, ⟨0, fun _ _ _ _ => by simp⟩, le_rfl, by norm_num, by norm_num [abs_of_neg]⟩
  | succ n ih =>
    obtain ⟨a, b, h, h0, h1, h2⟩ := ih
    have hp : 0 < 7 / 3 + 2 * a := by positivity
    refine ⟨_, _, by rw [iterate_succ_apply']; exact has_step h0 h, by positivity, ?_, ?_⟩
    · rw [div_le_iff₀ hp]; linarith
    · have h3 : (1 / 3 + 2 * a - 4 * b) / (7 / 3 + 2 * a) - 1 / 28 -
          9 / 28 * ((1 / 3 + 2 * a) / (7 / 3 + 2 * a)) = -(4 / (7 / 3 + 2 * a) * (b - 1 / 28 - 9 / 28 * a)) := by
        field_simp
        ring
      have h4 : 4 / 3 ≤ 4 / (7 / 3 + 2 * a) := by
        rw [div_le_div_iff₀ (by norm_num) hp]; linarith
      rw [h3, abs_neg, abs_mul, abs_of_pos (by positivity : 0 < 4 / (7 / 3 + 2 * a)), pow_succ]
      calc _ = 4 / 3 * ((4 / 3 : ℝ) ^ n / 28) := by ring
        _ ≤ _ := by gcongr

/-- The priors of `triples` are proper. -/
theorem triples_prior_pos {x : ℝ} (hx : x ≠ 0) (v : Fin 4) : 0 < triples.prior v x := by
  simp only [triples]; positivity

/-- **The means need not converge.** In `triples`, flooding from uninformative messages gives after `n` round trips
beliefs with a unique minimum `μ n`, their mean, and `|μ n|` tends to infinity. -/
theorem means_diverge : ∃ μ : ℕ → ℝ,
    (∀ n v x, x ≠ μ n → belief triples ((step triples)^[n] fun _ _ _ => 0) v (μ n) <
      belief triples ((step triples)^[n] fun _ _ _ => 0) v x) ∧ Tendsto (fun n => |μ n|) atTop atTop := by
  choose a b h h0 h1 h2 using triples_iterate
  refine ⟨fun n => 3 * b n / (1 / 3 + 3 * a n), fun n v x hx => ?_, ?_⟩
  · obtain ⟨c, hc⟩ := h n
    have hb : ∀ x, belief triples ((step triples)^[n] fun _ _ _ => 0) v x =
        (1 / 3 + 3 * a n) * x ^ 2 / 2 - 3 * b n * x + 3 * c := fun x => by
      have hcard : (Finset.univ.filter fun g : Fin 4 => v ∈ Finset.univ.erase g).card = 3 := by revert v; decide
      have h3 : ∑ g with v ∈ triples.scope g, (step triples)^[n] (fun _ _ _ => 0) g v x =
          3 * (a n * x ^ 2 / 2 - b n * x + c) := by
        refine (Finset.sum_congr rfl fun g hg =>
          hc g v (Finset.mem_erase.1 (Finset.mem_filter.1 hg).2).1 x).trans ?_
        rw [Finset.sum_const]
        change (Finset.univ.filter fun g : Fin 4 => v ∈ Finset.univ.erase g).card • _ = _
        rw [hcard, succ_nsmul, two_nsmul]; ring
      rw [belief, h3]
      simp only [triples]
      ring
    have hp : 0 < 1 / 3 + 3 * a n := by linarith [h0 n]
    rw [hb, hb, ← sub_pos]
    have h4 : ∀ D B K y : ℝ, D ≠ 0 →
        D * y ^ 2 / 2 - B * y + K - (D * (B / D) ^ 2 / 2 - B * (B / D) + K) = D / 2 * (y - B / D) ^ 2 :=
      fun D B K y hD => by field_simp; ring
    rw [h4 _ _ _ _ hp.ne']
    exact mul_pos (half_pos hp) (sq_pos_of_ne_zero (sub_ne_zero.2 hx))
  · have hlow : ∀ n, 9 / 4 * ((4 / 3 : ℝ) ^ n / 28 - 1 / 7) ≤ |3 * b n / (1 / 3 + 3 * a n)| := fun n => by
      have hp : 0 < 1 / 3 + 3 * a n := by linarith [h0 n]
      have h3 : |b n - 1 / 28 - 9 / 28 * a n| ≤ |b n| + 1 / 7 := by
        rw [abs_le]
        constructor <;> linarith [neg_abs_le (b n), le_abs_self (b n), h0 n, h1 n]
      have h4 := h2 n
      rw [abs_div, abs_mul, abs_of_pos hp, le_div_iff₀ hp, abs_of_pos (by norm_num : (0 : ℝ) < 3)]
      have h5 : 9 / 4 * ((4 / 3 : ℝ) ^ n / 28 - 1 / 7) ≤ 9 / 4 * |b n| := by linarith
      nlinarith [mul_nonneg (abs_nonneg (b n)) (sub_nonneg.2 (h1 n)), mul_le_mul_of_nonneg_right h5 hp.le]
    refine tendsto_atTop_mono hlow ?_
    have h3 := tendsto_pow_atTop_atTop_of_one_lt (by norm_num : (1 : ℝ) < 4 / 3)
    exact (tendsto_atTop_add_const_right _ _ (h3.atTop_div_const (by norm_num))).const_mul_atTop (by norm_num)

end Lenticulum.MinSum
