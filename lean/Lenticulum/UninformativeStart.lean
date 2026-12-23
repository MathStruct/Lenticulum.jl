import Lenticulum.MinSum
import Lenticulum.ScheduledPropagation

/-!
# Gaussian belief propagation from uninformative messages

`vault/Gaussian Graphs/Loopy Message Passing.md`, "When the means converge". `ScheduledPropagation` starts from messages
that have at least the factor's own share of the precision. Here every variable has a proper prior `p`, and the start is
**any** set of messages whose physical precisions `m.1 + q` are nonnegative: `m.1 = -q` is physical precision
zero, with any linear term. The constant message is the pair `(-q, -r)`, for the linear terms `r` of the factors.

* `step_quad`: for quadratic factors the infimum `MinSum.step` is the elimination `ScheduledPropagation.message`, so the
  theorem on precisions in `MinSum` is one about these messages.
* `means_converge_of_priors`: under the dominance condition the means converge from every such start, with any linear
  terms and in every order with bounded gaps.
* `means_converge_of_staysNonneg`: proper priors and factors whose comparison matrices are positive semidefinite are
  enough, so any number of nonnegative factors on two variables.
-/

open Finset Matrix Filter Topology

namespace Lenticulum.ScheduledPropagation

variable {V F : Type*} [Fintype V] [DecidableEq V] [Fintype F] [DecidableEq F]

/-- The quadratic form of a factor with the diagonal `q` and the couplings `A`. -/
def form (q : V → ℝ) (A : Matrix V V ℝ) (y : V → ℝ) : ℝ :=
  ∑ w, (q w * y w ^ 2 + ∑ u ∈ univ.erase w, A w u * (y w * y u))

/-- Proper priors `p`, and factors that are nonnegative quadratic forms with the diagonals `q f`. -/
structure HasPriors (Λ p : V → ℝ) (q : F → V → ℝ) (A : F → Matrix V V ℝ) : Prop where
  symm : ∀ f, (A f).IsSymm
  pos : ∀ v, 0 < p v
  diag : ∀ v, Λ v = p v + ∑ f, q f v
  nonneg : ∀ f y, 0 ≤ form (q f) (A f) y

/-! ### One factor -/

section Factor

variable {A : Matrix V V ℝ} {q C : V → ℝ} {v : V}

/-- The precision of a factor with the cavities `C` added on all variables but `v`. -/
def full (A : Matrix V V ℝ) (q C : V → ℝ) (v : V) : Matrix V V ℝ :=
  .of fun w u => if u = w then (if w = v then q w else q w + C w) else A w u

theorem full_mulVec (A : Matrix V V ℝ) (q C : V → ℝ) (v : V) (z : V → ℝ) (w : V) :
    (full A q C v *ᵥ z) w = (if w = v then q w else q w + C w) * z w + ∑ u ∈ univ.erase w, A w u * z u := by
  rw [mulVec, dotProduct, ← add_sum_erase _ _ (mem_univ w)]
  congr 1
  · simp [full]
  · exact sum_congr rfl fun u hu => by simp [full, (mem_erase.1 hu).1]

theorem dot_full (A : Matrix V V ℝ) (q C : V → ℝ) (v : V) (z : V → ℝ) :
    z ⬝ᵥ full A q C v *ᵥ z = form q A z + ∑ w ∈ univ.erase v, C w * z w ^ 2 := by
  have h1 : ∑ w ∈ univ.erase v, C w * z w ^ 2 = ∑ w, if w = v then 0 else C w * z w ^ 2 := by
    rw [← add_sum_erase _ _ (mem_univ v)]
    simp only [↓reduceIte, zero_add]
    exact sum_congr rfl fun w hw => by simp [(mem_erase.1 hw).1]
  rw [h1, form, ← sum_add_distrib, dotProduct]
  refine sum_congr rfl fun w _ => ?_
  rw [full_mulVec, mul_add, mul_sum]
  have h2 : ∑ u ∈ univ.erase w, z w * (A w u * z u) = ∑ u ∈ univ.erase w, A w u * (z w * z u) :=
    sum_congr rfl fun u _ => by ring
  rw [h2]
  split_ifs <;> ring

theorem full_solves_unique (hf : ∀ y, 0 ≤ form q A y) (hC : ∀ w, 0 < C w) {y : V → ℝ}
    (hy : Solves A (fun w => q w + C w) v 0 y) : y = 0 := by
  have h1 : y ⬝ᵥ full A q C v *ᵥ y = 0 := sum_eq_zero fun w _ => by
    by_cases hw : w = v
    · rw [hw, hy.1, zero_mul]
    · rw [full_mulVec, ite_eq_right hw, hy.2 w hw, Pi.zero_apply, mul_zero]
  rw [dot_full] at h1
  have h2 : ∀ w ∈ univ.erase v, 0 ≤ C w * y w ^ 2 := fun w _ => mul_nonneg (hC w).le (sq_nonneg _)
  have h3 := (sum_eq_zero_iff_of_nonneg h2).1 (by linarith [hf y, sum_nonneg h2])
  ext w
  by_cases hw : w = v
  · rw [hw, hy.1]; rfl
  · exact pow_eq_zero_iff two_ne_zero |>.1 ((mul_eq_zero.1 (h3 w (mem_erase.2 ⟨hw, mem_univ w⟩))).resolve_left (hC w).ne')

/-- **The Schur complement as a minimum.** -/
theorem iInf_factor (hA : A.IsSymm) (hf : ∀ y, 0 ≤ form q A y) (hC : ∀ w, 0 < C w) (x : ℝ) :
    ⨅ y : V → ℝ, (form q A (Function.update y v x) + ∑ w ∈ univ.erase v, C w * y w ^ 2) =
      (q v - ∑ w ∈ univ.erase v, A v w * solve A (fun w => q w + C w) v (fun w => A w v) w) * x ^ 2 := by
  have hy := solve_solves_of_unique (fun y => full_solves_unique (v := v) hf hC) fun w => A w v
  set y := solve A (fun w => q w + C w) v fun w => A w v
  set K := full A q C v with hK
  set z : V → ℝ := fun u => (if u = v then x else 0) - x * y u with hz
  have hzv : z v = x := by simp [hz, hy.1]
  have hsum : ∀ w, ∑ u ∈ univ.erase w, A w u * z u =
      (if w = v then 0 else A w v * x) - x * ∑ u ∈ univ.erase w, A w u * y u := fun w => by
    have h1 : ∑ u ∈ univ.erase w, A w u * (if u = v then x else 0) = if w = v then 0 else A w v * x := by
      simp only [mul_ite, mul_zero, sum_ite_eq', mem_erase, mem_univ, and_true]
      by_cases h : w = v
      · simp [h]
      · simp [h, Ne.symm h]
    rw [← h1, mul_sum, ← sum_sub_distrib]
    exact sum_congr rfl fun u _ => by simp only [hz]; ring
  have hKz : ∀ w, w ≠ v → (K *ᵥ z) w = 0 := fun w hw => by
    rw [hK, full_mulVec, hsum, ite_eq_right hw, ite_eq_right hw]
    have h1 := hy.2 w hw
    simp only at h1
    have h2 : z w = -(x * y w) := by simp [hz, hw]
    rw [h2]
    linear_combination -x * h1
  have hKv : (K *ᵥ z) v = (q v - ∑ w ∈ univ.erase v, A v w * y w) * x := by
    rw [hK, full_mulVec, hsum, hzv]; simp only [↓reduceIte]; ring
  have hdot : ∀ h : V → ℝ, h ⬝ᵥ K *ᵥ z = h v * ((q v - ∑ w ∈ univ.erase v, A v w * y w) * x) := fun h => by
    rw [dotProduct, ← hKv]
    exact sum_eq_single_of_mem v (mem_univ v) fun w _ hw => by rw [hKz w hw, mul_zero]
  have hKs : Kᵀ = K := by
    ext i j
    by_cases hij : i = j
    · simp [hij]
    · simp [hK, full, hij, Ne.symm hij, hA.apply i j]
  have hcost : ∀ u : V → ℝ, form q A (Function.update u v x) + ∑ w ∈ univ.erase v, C w * u w ^ 2 =
      Function.update u v x ⬝ᵥ K *ᵥ Function.update u v x := fun u => by
    rw [hK, dot_full]
    congr 1
    exact sum_congr rfl fun w hw => by rw [Function.update_of_ne (mem_erase.1 hw).1]
  have hzz : z ⬝ᵥ K *ᵥ z = (q v - ∑ w ∈ univ.erase v, A v w * y w) * x ^ 2 := by rw [hdot, hzv]; ring
  have hlow : ∀ u : V → ℝ, (q v - ∑ w ∈ univ.erase v, A v w * y w) * x ^ 2 ≤
      form q A (Function.update u v x) + ∑ w ∈ univ.erase v, C w * u w ^ 2 := fun u => by
    rw [hcost]
    set u' := Function.update u v x with hu'
    have h1 : u' = z + (u' - z) := by abel
    have h2 : (u' - z) v = 0 := by simp [hu', hzv]
    have h3 : z ⬝ᵥ K *ᵥ (u' - z) = (u' - z) ⬝ᵥ K *ᵥ z := by
      rw [dotProduct_mulVec, ← mulVec_transpose, hKs, dotProduct_comm]
    have h4 : 0 ≤ (u' - z) ⬝ᵥ K *ᵥ (u' - z) := by
      rw [hK, dot_full]
      exact add_nonneg (hf _) (sum_nonneg fun w _ => mul_nonneg (hC w).le (sq_nonneg _))
    have h5 : u' ⬝ᵥ K *ᵥ u' = z ⬝ᵥ K *ᵥ z + 2 * ((u' - z) ⬝ᵥ K *ᵥ z) + (u' - z) ⬝ᵥ K *ᵥ (u' - z) := by
      conv_lhs => rw [h1]
      rw [mulVec_add, add_dotProduct, dotProduct_add, dotProduct_add, h3]
      ring
    rw [h5, hzz, hdot, h2]
    linarith
  refine le_antisymm ?_ (le_ciInf hlow)
  refine (ciInf_le ⟨_, by rintro _ ⟨u, rfl⟩; exact hlow u⟩ z).trans ?_
  have h1 : Function.update z v x = z := by rw [← hzv, Function.update_eq_self]
  rw [hcost, h1, hzz]

theorem form_update_zero (q : V → ℝ) (A : Matrix V V ℝ) (v : V) (x : ℝ) :
    form q A (Function.update 0 v x) = q v * x ^ 2 := by
  rw [form, ← add_sum_erase _ _ (mem_univ v)]
  have h1 : ∀ w ≠ v, Function.update (0 : V → ℝ) v x w = 0 := fun w hw => by simp [hw]
  rw [sum_eq_zero (s := univ.erase v) fun w hw => by simp [h1 w (mem_erase.1 hw).1],
    sum_eq_zero fun u hu => by simp [h1 u (mem_erase.1 hu).1]]
  simp

end Factor

/-! ### The link to the infimum -/

variable {Λ p h : V → ℝ} {q : F → V → ℝ} {A : F → Matrix V V ℝ} {d x : V → ℝ} {m : Messages V F}

/-- The graph of the quadratic parts. -/
def quadGraph (p : V → ℝ) (q : F → V → ℝ) (A : F → Matrix V V ℝ) : MinSum.Graph F fun _ : V => ℝ where
  scope _ := univ
  prior v x := p v * x ^ 2
  factor f := form (q f) (A f)
  factor_congr f y z h := by rw [funext fun v => h v (mem_univ v)]

/-- The physical precisions of a state, as quadratic functions. -/
def quad (q : F → V → ℝ) (m : Messages V F) (f : F) (_v : V) (x : ℝ) : ℝ := (m.1 f _v + q f _v) * x ^ 2

/-- No physical precision is negative. -/
def Physical (q : F → V → ℝ) (m : Messages V F) : Prop := ∀ f v, 0 ≤ m.1 f v + q f v

/-- **The infimum over the other variables is the elimination of these variables.** -/
theorem step_quad (hG : HasPriors Λ p q A) (h : V → ℝ) (hm : Physical q m) (f : F) (v : V) (x : ℝ) :
    MinSum.step (quadGraph p q A) (quad q m) f v x = ((message Λ h A m f v).1 + q f v) * x ^ 2 := by
  set C : V → ℝ := fun w => p w + ∑ g ∈ univ.erase f, (m.1 g w + q g w) with hC
  have hC0 : ∀ w, 0 < C w := fun w => add_pos_of_pos_of_nonneg (hG.pos w) (sum_nonneg fun g _ => hm g w)
  have h1 : ∀ w y, MinSum.cavity (quadGraph p q A) (quad q m) f w y = C w * y ^ 2 := fun w y => by
    have h2 : (univ.filter fun g : F => g ≠ f ∧ w ∈ (quadGraph p q A).scope g) = univ.erase f := by
      ext g; simp [quadGraph]
    rw [MinSum.cavity, h2]
    simp only [quadGraph, quad, hC, add_mul, sum_mul]
  have h2 : cavity Λ m.1 f = fun w => q f w + C w := funext fun w => by
    rw [cavity, hG.diag, ← add_sum_erase _ _ (mem_univ f)]
    simp only [hC, sum_add_distrib]
    ring
  have h3 := iInf_factor (v := v) (hG.symm f) (hG.nonneg f) hC0 x
  simp only [message]
  rw [h2, neg_add_eq_sub, ← h3]
  unfold MinSum.step MinSum.cost
  simp only [h1]
  rfl

theorem Physical.message (hG : HasPriors Λ p q A) (h : V → ℝ) (hm : Physical q m) (f : F) (v : V) :
    0 ≤ (message Λ h A m f v).1 + q f v := by
  have h1 := step_quad hG h hm f v 1
  rw [one_pow, mul_one] at h1
  rw [← h1]
  refine Real.iInf_nonneg fun y => add_nonneg (hG.nonneg f _) (sum_nonneg fun w _ => ?_)
  exact add_nonneg (mul_nonneg (hG.pos w).le (sq_nonneg _))
    (sum_nonneg fun g _ => mul_nonneg (hm g w) (sq_nonneg _))

theorem Physical.run (hG : HasPriors Λ p q A) (h : V → ℝ) (hm : Physical q m) (U : ℕ → Finset (F × V)) (n : ℕ) :
    Physical q (run Λ h A U m n) := by
  induction n with
  | zero => exact hm
  | succ n ih =>
    intro f v
    simp only [ScheduledPropagation.run, update]
    split_ifs
    · exact Physical.message hG h ih f v
    · exact ih f v

/-- Flooding iterates `MinSum.step`. -/
theorem quad_flooding (hG : HasPriors Λ p q A) (h : V → ℝ) (hm : Physical q m) (n : ℕ) :
    quad q (run Λ h A (fun _ => univ) m n) = (MinSum.step (quadGraph p q A))^[n] (quad q m) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [Function.iterate_succ_apply', ← ih]
    ext f v x
    rw [step_quad hG h (hm.run hG h _ n)]
    simp [quad, run, update]

omit [DecidableEq F] in
theorem HasPriors.share_nonneg (hG : HasPriors Λ p q A) (f : F) (v : V) : 0 ≤ q f v := by
  have := hG.nonneg f (Function.update 0 v 1)
  rwa [form_update_zero, one_pow, mul_one] at this

omit [DecidableEq F] in
/-- The graph of the quadratic parts satisfies the hypotheses of `MinSum.precisions_converge`. -/
theorem HasPriors.exists_proper (hG : HasPriors Λ p q A) :
    ∃ C : ℝ, 0 ≤ C ∧ MinSum.Proper (quadGraph p q A) C ∧ ∀ f v, q f v ≤ C * p v := by
  obtain ⟨C, hC, h1⟩ := exists_ratio_bound (r := fun e : F × V => q e.1 e.2) (q := fun e => p e.2)
    (fun e => (hG.pos _).le) fun e h => absurd h (hG.pos _).ne'
  have h2 : ∀ f v, q f v ≤ C * p v := fun f v => (le_abs_self _).trans (h1 (f, v))
  refine ⟨C, hC, ⟨fun v x => mul_nonneg (hG.pos v).le (sq_nonneg _), fun v => ?_, hG.nonneg, fun f v x => ?_⟩, h2⟩
  · simp [quadGraph]
  · simp only [quadGraph]
    rw [form_update_zero, ← mul_assoc]
    exact mul_le_mul_of_nonneg_right (h2 f v) (sq_nonneg _)

/-! ### The run from flat messages enters the range -/

/-- The comparison state: physical precision zero, stored linear term zero. If the factors have linear terms `r`, its physical linear term is `r`, not zero;
the constant physical message is stored as `(-q, -r)`. Only precisions are compared here, and they do not depend on linear terms. -/
def flat (q : F → V → ℝ) : Messages V F := (fun f v => -q f v, fun _ _ => 0)

omit [Fintype V] [DecidableEq V] [Fintype F] [DecidableEq F] in
theorem physical_flat (q : F → V → ℝ) : Physical q (flat q) := fun f v => by simp [flat]

/-- A new message is strictly above the lower end of the range. -/
theorem message_strict (hd : Dominant Λ A d) {H : ℝ} (hm : InRange A d H m) {f : F} {v : V}
    (hl : load (A f) d v ≠ 0) : 0 < (message Λ h A m f v).1 * d v + load (A f) d v := by
  set D := cavity Λ m.1 f with hDdef
  have hD : ∀ w, load (A f) d w < D w * d w := fun w => by
    linarith [cavity_dominant (Λ := Λ) hm f w, sub_pos.2 (hd.2 w)]
  have hy := solve_solves hd.1 (fun w (_ : w ≠ v) => hD w) fun w => A f w v
  obtain ⟨T, hT, h1⟩ := exists_ratio_bound (r := fun w => |A f w v| * d v) (q := fun w => D w * d w - load (A f) d w)
    (fun w => (sub_pos.2 (hD w)).le) fun w h => absurd h (sub_pos.2 (hD w)).ne'
  have hT1 : 0 < 1 + T := by linarith
  set s := T / (1 + T) with hs
  have hs0 : 0 ≤ s := div_nonneg hT hT1.le
  have hs1 : s < 1 := by rw [hs, div_lt_one hT1]; linarith
  have h2 : Solves (A f) D v (fun w => d v * A f w v) (fun w => d v * solve (A f) D v (fun w => A f w v) w) := by
    refine ⟨by beta_reduce; rw [hy.1, mul_zero], fun w hw => ?_⟩
    have h3 : ∑ u ∈ univ.erase w, A f w u * (d v * solve (A f) D v (fun w => A f w v) u) =
        d v * ∑ u ∈ univ.erase w, A f w u * solve (A f) D v (fun w => A f w v) u := by
      rw [mul_sum]; exact sum_congr rfl fun u _ => by ring
    have h4 := hy.2 w hw
    beta_reduce at h4 ⊢
    rw [h3]
    linear_combination d v * h4
  have h3 := h2.bound hd.1 (fun w _ => hD w) hs0 fun w _ => by
    have h4 := (le_abs_self _).trans (h1 w)
    beta_reduce at h4 ⊢
    rw [abs_mul, abs_of_pos (hd.1 v), ← mul_add, hs, div_mul_eq_mul_div, le_div_iff₀ hT1]
    linarith
  have h5 : |(message Λ h A m f v).1 * d v| ≤ s * load (A f) d v := by
    simp only [message]
    rw [← hDdef, neg_mul, abs_neg, sum_mul, load, mul_sum]
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun w _ => ?_)
    rw [mul_assoc, abs_mul, mul_comm (solve _ _ _ _ _) (d v), mul_left_comm]
    exact mul_le_mul_of_nonneg_left (h3 w) (abs_nonneg _)
  have h6 : 0 < load (A f) d v := (load_nonneg hd.1 v).lt_of_ne hl.symm
  have h7 := mul_lt_mul_of_pos_right hs1 h6
  linarith [neg_abs_le ((message Λ h A m f v).1 * d v)]

/-- After enough sweeps of flooding from flat messages, all coupled messages are strictly inside the range. -/
theorem exists_sweep (hG : HasPriors Λ p q A) (hd : Dominant Λ A d) :
    ∃ j, 1 ≤ j ∧ ∀ f v, load (A f) d v ≠ 0 →
      0 < (run Λ 0 A (fun _ => univ) (flat q) j).1 f v * d v + load (A f) d v := by
  obtain ⟨C, hC, hP, hqC⟩ := hG.exists_proper
  obtain ⟨S, hSB, hS, hlim⟩ := MinSum.precisions_converge hC hP
  have hconv : ∀ m : Messages V F, Physical q m → (∀ f v, m.1 f v + q f v ≤ C * p v) → ∀ f v x,
      Tendsto (fun n => quad q (run Λ 0 A (fun _ => univ) m n) f v x) atTop (𝓝 (S f v x)) := fun m hm hmC f v x => by
    have hB : MinSum.Bounded (quadGraph p q A) C (quad q m) := fun f v x =>
      ⟨mul_nonneg (hm f v) (sq_nonneg _), by
        simp only [quad, quadGraph]
        rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right (hmC f v) (sq_nonneg _)⟩
    rw [← tendsto_add_atTop_iff_nat 1, tendsto_iff_norm_sub_tendsto_zero]
    refine squeeze_zero (fun _ => norm_nonneg _) (fun n => ?_) (g := fun n =>
      Fintype.card F * C * MinSum.rate F C ^ n * (C * (quadGraph p q A).prior v x)) ?_
    · rw [quad_flooding hG 0 hm]; exact hlim C _ le_rfl hB n f v x
    · simpa using ((tendsto_pow_atTop_nhds_zero_of_lt_one (MinSum.rate_nonneg (F := F) hC)
        (MinSum.rate_lt_one hC)).const_mul (Fintype.card F * C)).mul_const (C * (quadGraph p q A).prior v x)
  have hflat := hconv (flat q) (physical_flat q) fun f v => by
    simpa [flat] using mul_nonneg hC (hG.pos v).le
  -- the limit, as a state
  set s : Messages V F := (fun f v => S f v 1 - q f v, fun _ _ => 0) with hs
  have hSq : S = quad q s := by
    ext f v x
    have h1 := (hflat f v 1).mul_const (x ^ 2)
    refine tendsto_nhds_unique (hflat f v x) (h1.congr fun n => ?_) |>.trans ?_
    · simp [quad]
    · simp [quad, hs]
  have hsP : Physical q s := fun f v => by simpa [hs] using (hSB f v 1).1
  -- it is in the range, as the limit of the run from the factors' own shares
  have hzero : Start A ((fun _ _ => 0, fun _ _ => 0) : Messages V F) := fun f v => ⟨le_rfl, fun _ => rfl⟩
  have hx0 : joint Λ A *ᵥ (0 : V → ℝ) = 0 := mulVec_zero _
  obtain ⟨H, c, T, hH0, hH, hm₀, hc0, hc1, hc, hT, he₀⟩ := exists_bounds hd 0 (hzero.ready hd.1)
  have hrange := (run_spec (U := fun _ => univ) (N := 1) hd hx0 hH hH0 hc0 hc1 hc hT hm₀ he₀
    fun n f v => ⟨0, one_pos, mem_univ _⟩).1
  have hown := hconv ((fun _ _ => 0, fun _ _ => 0) : Messages V F) (fun f v => by simpa using hG.share_nonneg f v)
    fun f v => by simpa using hqC f v
  have hsR : InRange A d H s := fun f v => by
    have h1 : Tendsto (fun n => (run Λ 0 A (fun _ => univ) ((fun _ _ => 0, fun _ _ => 0) : Messages V F) n).1 f v * d v)
        atTop (𝓝 (s.1 f v * d v)) := by
      have h2 := ((hown f v 1).sub_const (q f v)).mul_const (d v)
      refine h2.congr fun n => ?_
      simp [quad]
    exact ⟨ge_of_tendsto' h1 fun n => (hrange n f v).1, le_of_tendsto' h1 fun n => (hrange n f v).2⟩
  have hsfix : ∀ f v, (message Λ 0 A s f v).1 = s.1 f v := fun f v => by
    have h1 := step_quad hG 0 hsP f v 1
    rw [← hSq, hS, one_pow, mul_one] at h1
    simp only [hs] at h1 ⊢
    linarith
  -- so flooding from flat messages gets there
  have hev : ∀ᶠ n in atTop, ∀ e : F × V, load (A e.1) d e.2 ≠ 0 →
      0 < (run Λ 0 A (fun _ => univ) (flat q) n).1 e.1 e.2 * d e.2 + load (A e.1) d e.2 := by
    refine eventually_all.2 fun ⟨f, v⟩ => ?_
    by_cases hl : load (A f) d v = 0
    · exact .of_forall fun n h => absurd hl h
    have h1 := message_strict (h := 0) hd hsR hl
    rw [hsfix] at h1
    have h2 : Tendsto (fun n => (run Λ 0 A (fun _ => univ) (flat q) n).1 f v * d v + load (A f) d v) atTop
        (𝓝 (s.1 f v * d v + load (A f) d v)) := by
      refine ((((hflat f v 1).sub_const (q f v)).mul_const (d v)).add_const (load (A f) d v)).congr fun n => ?_
      simp [quad]
    filter_upwards [h2.eventually (lt_mem_nhds h1)] with n hn _ using hn
  obtain ⟨j, h1, h2⟩ := (hev.and (eventually_ge_atTop 1)).exists
  exact ⟨j, h2, fun f v => h1 (f, v)⟩

/-- **Every schedule is ahead of flooding from flat messages**: after `j` rounds of `N` steps the precisions are at least
those of `j` sweeps. -/
theorem flooding_le_run (hG : HasPriors Λ p q A) (hm : Physical q m) {U : ℕ → Finset (F × V)} {N : ℕ}
    (hU : ∀ n f v, ∃ k < N, (f, v) ∈ U (n + k)) (j : ℕ) : ∀ n, j * N ≤ n → ∀ f v,
      (run Λ 0 A (fun _ => univ) (flat q) j).1 f v ≤ (run Λ h A U m n).1 f v := by
  obtain ⟨C, hC, hP, -⟩ := hG.exists_proper
  set z := fun j => run Λ 0 A (fun _ => univ) (flat q) j with hz
  have hzP : ∀ j, Physical q (z j) := fun j => (physical_flat q).run hG 0 _ j
  have hzB : ∀ j, MinSum.Bounded (quadGraph p q A) C (quad q (z j)) := fun j => by
    simp only [hz]
    rw [quad_flooding hG 0 (physical_flat q)]
    refine MinSum.bounded_iterate hP (fun f v x => ?_) j
    have h1 : quad q (flat q) f v x = 0 := by simp [quad, flat]
    rw [h1]
    exact ⟨le_rfl, mul_nonneg hC (mul_nonneg (hG.pos v).le (sq_nonneg _))⟩
  -- one new message
  have hnew : ∀ j (m' : Messages V F), Physical q m' → (∀ f v, (z j).1 f v ≤ m'.1 f v) → ∀ f v,
      (z (j + 1)).1 f v ≤ (message Λ h A m' f v).1 := fun j m' hm' hle f v => by
    have h1 := MinSum.step_mono (M' := quad q m') hP (hzB j) (fun f v x =>
      mul_le_mul_of_nonneg_right (add_le_add_left (hle f v) _) (sq_nonneg _)) f v 1
    rw [step_quad hG 0 (hzP j), step_quad hG h hm', one_pow, mul_one, mul_one] at h1
    have h2 : (z (j + 1)).1 f v = (message Λ 0 A (z j) f v).1 := by simp [hz, run, update]
    rw [h2]; linarith
  have hmono : ∀ j f v, (z j).1 f v ≤ (z (j + 1)).1 f v := fun j => by
    induction j with
    | zero =>
        intro f v
        have := hzP 1 f v
        simp only [hz, run, flat] at this ⊢
        linarith
    | succ j ih =>
        intro f v
        have h1 := hnew j (z (j + 1)) (hzP _) ih f v
        have h2 : (message Λ h A (z (j + 1)) f v).1 = (z (j + 2)).1 f v := by simp [hz, run, update, message]
        rwa [h2] at h1
  have hrun := fun n => hm.run hG h U n
  induction j with
  | zero =>
      intro n _ f v
      have := hrun n f v
      simp only [run, flat]; linarith
  | succ j ih =>
    have hwin : ∀ n, j * N ≤ n → ∀ k f v, (∃ i < k, (f, v) ∈ U (n + i)) →
        (z (j + 1)).1 f v ≤ (run Λ h A U m (n + k)).1 f v := fun n hn k => by
      induction k with
      | zero => exact fun f v ⟨i, hi, _⟩ => absurd hi (Nat.not_lt_zero i)
      | succ k ihk =>
        intro f v ⟨i, hi, hiU⟩
        change _ ≤ (update Λ h A (U (n + k)) (run Λ h A U m (n + k))).1 f v
        simp only [update]
        split_ifs with hfv
        · exact hnew j _ (hrun _) (ih (n + k) (by omega)) f v
        · refine ihk f v ⟨i, ?_, hiU⟩
          rcases Nat.lt_succ_iff_lt_or_eq.1 hi with h4 | rfl
          · exact h4
          · exact absurd hiU hfv
    intro n hn f v
    rw [Nat.succ_mul] at hn
    obtain ⟨l, rfl⟩ := Nat.exists_eq_add_of_le hn
    have h1 := hwin (j * N + l) (Nat.le_add_right _ _) N f v (hU _ f v)
    rwa [show j * N + l + N = j * N + N + l by ring] at h1

theorem run_add (Λ h : V → ℝ) (A : F → Matrix V V ℝ) (U : ℕ → Finset (F × V)) (m : Messages V F) (n k : ℕ) :
    run Λ h A U m (n + k) = run Λ h A (fun i => U (n + i)) (run Λ h A U m n) k := by
  induction k with
  | zero => rfl
  | succ k ih => rw [← add_assoc]; simp only [run]; rw [ih]

/-- A message without couplings is zero once it has been renewed. -/
theorem run_eq_zero {f : F} {v : V} (h0 : ∀ w ≠ v, A f v w = 0) (U : ℕ → Finset (F × V)) (m : Messages V F) (n : ℕ)
    (hn : ∃ i < n, (f, v) ∈ U i) : (run Λ h A U m n).1 f v = 0 ∧ (run Λ h A U m n).2 f v = 0 := by
  induction n with
  | zero => obtain ⟨i, hi, _⟩ := hn; exact absurd hi (Nat.not_lt_zero i)
  | succ n ih =>
    have h1 : ∀ (m' : Messages V F), message Λ h A m' f v = (0, 0) := fun m' => by
      simp only [message, Prod.mk.injEq, neg_eq_zero]
      constructor <;> exact sum_eq_zero fun w hw => by rw [h0 w (mem_erase.1 hw).1, zero_mul]
    simp only [run, update]
    split_ifs with hfv
    · rw [h1]; exact ⟨rfl, rfl⟩
    · obtain ⟨i, hi, hiU⟩ := hn
      refine ih ⟨i, ?_, hiU⟩
      rcases Nat.lt_succ_iff_lt_or_eq.1 hi with h4 | rfl
      · exact h4
      · exact absurd hiU hfv

/-! ### The means -/

/-- **With proper priors the start does not matter.** Under the dominance condition the means converge to the exact
ones from all messages with nonnegative physical precisions, flat ones among them, whatever their linear terms, and
in every order with bounded gaps. All beliefs are proper all the time. As `n₀`, `c` and `K` are only said to
exist, this is a geometric estimate and does not say when the messages enter the range: for that see `exists_sweep` with `flooding_le_run`, and
`VectorPropagation.run_margin`. -/
theorem means_converge_of_priors (hG : HasPriors Λ p q A) (hd : Dominant Λ A d) (hx : joint Λ A *ᵥ x = h)
    (hm : Physical q m) {U : ℕ → Finset (F × V)} {N : ℕ} (hU : ∀ n f v, ∃ k < N, (f, v) ∈ U (n + k)) :
    (∀ n v, 0 < Λ v + ∑ f, (run Λ h A U m n).1 f v) ∧ ∃ (n₀ : ℕ) (c K : ℝ), 0 ≤ c ∧ c < 1 ∧ ∀ n v,
      |mean Λ h (run Λ h A U m (n₀ + n)) v - x v| ≤ K * c ^ (n / N) := by
  constructor
  · intro n v
    have h1 := sum_nonneg fun f (_ : f ∈ univ) => hm.run hG h U n f v
    rw [sum_add_distrib] at h1
    rw [hG.diag]
    linarith [hG.pos v]
  obtain ⟨j, hj, hsweep⟩ := exists_sweep hG hd
  have hready : Ready A d (run Λ h A U m (j * N)) := fun f v => by
    by_cases hl : load (A f) d v = 0
    · have h0 := row_eq_zero hd.1 hl
      obtain ⟨k, hk, hkU⟩ := hU 0 f v
      rw [zero_add] at hkU
      obtain ⟨h1, h2⟩ := run_eq_zero (Λ := Λ) (h := h) h0 U m (j * N) ⟨k, hk.trans_le (Nat.le_mul_of_pos_left N hj), hkU⟩
      exact .inr ⟨h1, h2, h0⟩
    · refine .inl ((hsweep f v hl).trans_le ?_)
      have h1 := flooding_le_run (h := h) hG hm hU j (j * N) le_rfl f v
      linarith [mul_le_mul_of_nonneg_right h1 (hd.1 v).le]
  obtain ⟨c, K, hc0, hc1, h1⟩ := means_converge_of_ready (U := fun i => U (j * N + i)) hd hx hready
    fun n f v => by simpa only [add_assoc] using hU (j * N + n) f v
  exact ⟨j * N, c, K, hc0, hc1, fun n v => by rw [run_add]; exact (h1 n v).2⟩

omit [Fintype F] [DecidableEq F] in
/-- A positive semidefinite comparison matrix makes the form itself nonnegative. -/
theorem StaysNonneg.form_nonneg {q : V → ℝ} {A : Matrix V V ℝ} (hq : StaysNonneg q A) (y : V → ℝ) : 0 ≤ form q A y := by
  have h1 := hq fun w => |y w|
  rw [form, sum_add_distrib]
  have h2 : -∑ w, ∑ u ∈ univ.erase w, |A w u| * (|y w| * |y u|) ≤ ∑ w, ∑ u ∈ univ.erase w, A w u * (y w * y u) := by
    rw [← sum_neg_distrib]
    refine sum_le_sum fun w _ => ?_
    rw [← sum_neg_distrib]
    refine sum_le_sum fun u _ => ?_
    rw [← abs_mul, ← abs_mul]
    exact neg_abs_le _
  simp only [sq_abs] at h1
  linarith

/-- **Proper priors and factors with positive semidefinite comparison matrices are enough**, from every start with
nonnegative physical precisions and in every order with bounded gaps. By `pair_factor`, nonnegative factors on two
variables are of this kind, any number of them for each pair. -/
theorem means_converge_of_staysNonneg (hA : ∀ f, (A f).IsSymm) (hp : ∀ w, 0 < p w) (hΛ : ∀ w, Λ w = p w + ∑ f, q f w)
    (hq : ∀ f, StaysNonneg (q f) (A f)) (hx : joint Λ A *ᵥ x = h) (hm : Physical q m) {U : ℕ → Finset (F × V)} {N : ℕ}
    (hU : ∀ n f v, ∃ k < N, (f, v) ∈ U (n + k)) :
    (∀ n v, 0 < Λ v + ∑ f, (run Λ h A U m n).1 f v) ∧ ∃ (n₀ : ℕ) (c K : ℝ), 0 ≤ c ∧ c < 1 ∧ ∀ n v,
      |mean Λ h (run Λ h A U m (n₀ + n)) v - x v| ≤ K * c ^ (n / N) := by
  obtain ⟨d, hd⟩ := exists_dominant hA (posDef_of_factors hA hp hΛ hq)
  exact means_converge_of_priors ⟨hA, hp, hΛ, fun f => (hq f).form_nonneg⟩ hd hx hm hU

end Lenticulum.ScheduledPropagation
