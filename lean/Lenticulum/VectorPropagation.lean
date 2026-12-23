import Lenticulum.ScheduledPropagation

/-!
# When the means converge: vector variables

`vault/Gaussian Graphs/Loopy Message Passing.md`, "When the means converge". The theorem of `ScheduledPropagation`
for variables in Euclidean spaces `E v` of any finite dimension. The conventions are the same: `Λ` and `h` contain the
own share of every factor, `A f w u` is the block of the factor `f` between `w` and `u` (blocks with `w = u` are not used),
and a stored message is the physical one minus the factor's own share.

The size of a block is its operator norm, and `l w` is a lower bound of the precision `Λ w`: `l w ‖p‖² ≤ ⟪p, Λ w p⟫`.

* `means_converge`: with weights `d` such that `∑ f, ∑ u ≠ w, ‖A f w u‖ d u < l w d w` the means converge linearly to the exact
  ones, in every order that renews each message once at least in every `N` steps.
* `existsUnique_isMean`: under this condition there is exactly one mean.
* `means_converge_of_posDef`: such weights exist if the matrix with the diagonal `l` and `-∑ f, ‖A f w u‖` off it is positive
  definite. This is a matrix of numbers, one row for each variable.

The error of a message is bounded in each direction `p` by the message's own precision in that direction (`ErrLE`).
-/

open Finset

namespace Lenticulum.VectorPropagation

variable {V F : Type*} [Fintype V] [DecidableEq V] [Fintype F] [DecidableEq F] {E : V → Type*}
  [∀ v, NormedAddCommGroup (E v)] [∀ v, InnerProductSpace ℝ (E v)]

/-! ### One factor -/

/-- The weighted size of the couplings of `w`. -/
noncomputable def load (A : ∀ w u, E u →L[ℝ] E w) (d : V → ℝ) (w : V) : ℝ := ∑ u ∈ univ.erase w, ‖A w u‖ * d u

/-- The equations for the other variables of a factor when `v` is held: `D` on the diagonal, the couplings off it. The
row of `v` only says that its entry is zero. -/
noncomputable def reduced (A : ∀ w u, E u →L[ℝ] E w) (D : ∀ w, E w →ₗ[ℝ] E w) (v : V) : Module.End ℝ (∀ w, E w) :=
  LinearMap.pi fun w => if w = v then LinearMap.proj w else
    D w ∘ₗ LinearMap.proj w + ∑ u ∈ univ.erase w, (A w u).toLinearMap ∘ₗ LinearMap.proj u

/-- Their solution for the right-hand side `r`. -/
noncomputable def solve (A : ∀ w u, E u →L[ℝ] E w) (D : ∀ w, E w →ₗ[ℝ] E w) (v : V) (r : ∀ w, E w) : ∀ w, E w :=
  Ring.inverse (reduced A D v) (Function.update r v 0)

/-- The solution for the couplings to `v`, as a linear map of the value of `v`. -/
noncomputable def respond (A : ∀ w u, E u →L[ℝ] E w) (D : ∀ w, E w →ₗ[ℝ] E w) (v : V) : E v →ₗ[ℝ] ∀ w, E w :=
  Ring.inverse (reduced A D v) ∘ₗ LinearMap.pi fun w => if w = v then 0 else (A w v).toLinearMap

/-- `y` solves the equations. -/
structure Solves (A : ∀ w u, E u →L[ℝ] E w) (D : ∀ w, E w →ₗ[ℝ] E w) (v : V) (r y : ∀ w, E w) : Prop where
  held : y v = 0
  eq : ∀ w ≠ v, D w (y w) + ∑ u ∈ univ.erase w, A w u (y u) = r w

section Factor

variable {A : ∀ w u, E u →L[ℝ] E w} {D : ∀ w, E w →ₗ[ℝ] E w} {v : V} {d : V → ℝ} {r y z e : ∀ w, E w} {s : ℝ}

theorem load_nonneg (hd : ∀ w, 0 < d w) (w : V) : 0 ≤ load A d w :=
  sum_nonneg fun u _ => mul_nonneg (norm_nonneg _) (hd u).le

omit [Fintype V] [DecidableEq V] in
theorem inner_le_norm_mul {w u : V} {p : E w} (hp : ‖p‖ = 1) (B : E u →L[ℝ] E w) (y : E u) :
    |inner ℝ p (B y)| ≤ ‖B‖ * ‖y‖ :=
  (abs_real_inner_le_norm _ _).trans (by rw [hp, one_mul]; exact B.le_opNorm y)

/-- **Maximum principle**, direction by direction. -/
theorem Solves.bound (hy : Solves A D v r y) (hd : ∀ w, 0 < d w) (hs : 0 ≤ s)
    (hD : ∀ w ≠ v, ∀ p, ‖p‖ = 1 → load A d w < d w * inner ℝ p (D w p))
    (hr : ∀ w ≠ v, ∀ p, ‖p‖ = 1 → inner ℝ p (r w) ≤
      s * (d w * inner ℝ p (D w p) - load A d w) + s * (‖A w v‖ * d v)) (w : V) : ‖y w‖ ≤ s * d w := by
  have : Nonempty V := ⟨w⟩
  obtain ⟨o, ho⟩ := Finite.exists_max fun w => ‖y w‖ / d w
  set t := ‖y o‖ / d o with ht
  have hyt : ∀ w, ‖y w‖ ≤ t * d w := fun w => (div_le_iff₀ (hd w)).1 (ho w)
  have hyo : ‖y o‖ = t * d o := by rw [ht, div_mul_cancel₀ _ (hd o).ne']
  suffices t ≤ s from (hyt w).trans (mul_le_mul_of_nonneg_right this (hd w).le)
  by_contra hlt
  push Not at hlt
  have hov : o ≠ v := fun h => by
    rw [ht, h, hy.held, norm_zero, zero_div] at hlt
    exact hlt.not_ge hs
  have hn : 0 < ‖y o‖ := by rw [hyo]; exact mul_pos (hs.trans_lt hlt) (hd o)
  set p := ‖y o‖⁻¹ • y o with hp
  have hp1 : ‖p‖ = 1 := by rw [hp, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hn.ne']
  have hyp : y o = ‖y o‖ • p := by rw [hp, smul_smul, mul_inv_cancel₀ hn.ne', one_smul]
  have hvo : v ∈ univ.erase o := mem_erase.2 ⟨hov.symm, mem_univ v⟩
  have h1 : load A d o = ‖A o v‖ * d v + ∑ u ∈ (univ.erase o).erase v, ‖A o u‖ * d u :=
    (add_sum_erase _ (fun u => ‖A o u‖ * d u) hvo).symm
  have h2 : ∑ u ∈ univ.erase o, A o u (y u) = ∑ u ∈ (univ.erase o).erase v, A o u (y u) := by
    rw [← add_sum_erase _ _ hvo, hy.held, map_zero, zero_add]
  set R := ∑ u ∈ (univ.erase o).erase v, ‖A o u‖ * d u with hR
  have h3 : -(t * R) ≤ inner ℝ p (∑ u ∈ (univ.erase o).erase v, A o u (y u)) := by
    rw [inner_sum, hR, mul_sum, ← sum_neg_distrib]
    refine sum_le_sum fun u _ => ?_
    have h4 := (inner_le_norm_mul hp1 (A o u) (y u)).trans (mul_le_mul_of_nonneg_left (hyt u) (norm_nonneg _))
    linarith [(abs_le.1 h4).1]
  have h4 : ‖y o‖ * inner ℝ p (D o p) + inner ℝ p (∑ u ∈ (univ.erase o).erase v, A o u (y u)) = inner ℝ p (r o) := by
    rw [← hy.eq o hov, h2, inner_add_right]
    congr 1
    conv_rhs => rw [hyp, map_smul, inner_smul_right]
  have h5 := hr o hov p hp1
  have h6 := hD o hov p hp1
  have h8 : 0 ≤ ‖A o v‖ * d v := mul_nonneg (norm_nonneg _) (hd v).le
  rw [h1] at h5 h6
  rw [hyo] at h4
  nlinarith [mul_pos (sub_pos.2 hlt) (by linarith : 0 < d o * inner ℝ p (D o p) - R)]

theorem reduced_apply (y : ∀ w, E w) (w : V) :
    reduced A D v y w = if w = v then y w else D w (y w) + ∑ u ∈ univ.erase w, A w u (y u) := by
  rw [reduced, LinearMap.pi_apply]
  split_ifs <;> simp

theorem solves_iff : Solves A D v r y ↔ reduced A D v y = Function.update r v 0 := by
  constructor
  · intro h
    ext w
    rw [reduced_apply]
    split_ifs with hw
    · subst hw; rw [h.held, Function.update_self]
    · rw [h.eq w hw, Function.update_of_ne hw]
  · intro h
    have h1 := fun w => (reduced_apply (A := A) (D := D) (v := v) y w).symm.trans (congrFun h w)
    constructor
    · have := h1 v; rwa [ite_eq_left rfl, Function.update_self] at this
    · intro w hw
      have := h1 w
      rwa [ite_eq_right hw, Function.update_of_ne hw] at this

variable [∀ v, FiniteDimensional ℝ (E v)]

theorem isUnit_reduced (hd : ∀ w, 0 < d w) (hD : ∀ w ≠ v, ∀ p, ‖p‖ = 1 → load A d w < d w * inner ℝ p (D w p)) :
    IsUnit (reduced A D v) := by
  rw [LinearMap.isUnit_iff_ker_eq_bot, LinearMap.ker_eq_bot']
  intro y hy
  have h1 : Solves A D v 0 y := solves_iff.2 (by rw [hy]; ext w; by_cases h : w = v <;> simp [h])
  ext w
  have h2 := h1.bound hd le_rfl hD (by simp) w
  rw [zero_mul] at h2
  simpa using h2

theorem solve_solves (hd : ∀ w, 0 < d w) (hD : ∀ w ≠ v, ∀ p, ‖p‖ = 1 → load A d w < d w * inner ℝ p (D w p))
    (r : ∀ w, E w) : Solves A D v r (solve A D v r) := by
  refine solves_iff.2 ?_
  rw [solve, ← mul_apply_eq_comp, Ring.mul_inverse_cancel _ (isUnit_reduced hd hD), one_apply_eq_self]

omit [∀ v, FiniteDimensional ℝ (E v)] in
theorem respond_apply (k : E v) : respond A D v k = solve A D v fun w => A w v k := by
  rw [respond, solve, LinearMap.comp_apply]
  congr 1
  ext w
  rw [LinearMap.pi_apply]
  by_cases h : w = v
  · subst h; simp
  · simp [h]

/-- The solutions for incoming errors and for the couplings to `v` are bounded together. -/
theorem solves_bound_pair (hd : ∀ w, 0 < d w) (hD : ∀ w ≠ v, ∀ p, ‖p‖ = 1 → load A d w < d w * inner ℝ p (D w p))
    (hz : Solves A D v e z) (hs : 0 ≤ s)
    (he : ∀ w ≠ v, ∀ p, ‖p‖ = 1 → inner ℝ p (e w) ≤ s * (d w * inner ℝ p (D w p) - load A d w))
    {k : E v} (hk : ‖k‖ ≤ s * d v) (w : V) : ‖z w + respond A D v k w‖ ≤ s * d w := by
  have hy := solve_solves hd hD fun w => A w v k
  rw [← respond_apply] at hy
  refine Solves.bound (r := fun w => e w + A w v k) (y := fun w => z w + respond A D v k w) ⟨?_, fun w hw => ?_⟩
    hd hs hD (fun w hw p hp => ?_) w
  · simp only [hz.held, hy.held, add_zero]
  · simp only [map_add, sum_add_distrib]
    rw [← hz.eq w hw, ← hy.eq w hw]
    abel
  · rw [inner_add_right]
    refine add_le_add (he w hw p hp) ((le_abs_self _).trans ((inner_le_norm_mul hp _ _).trans ?_))
    rw [mul_left_comm]
    exact mul_le_mul_of_nonneg_left hk (norm_nonneg _)

end Factor

/-! ### The graph -/

/-- The precisions and the linear terms of all messages from factors to variables. -/
abbrev Messages (F : Type*) (E : V → Type*) [∀ v, NormedAddCommGroup (E v)] [∀ v, InnerProductSpace ℝ (E v)] :=
  (F → ∀ v, E v →ₗ[ℝ] E v) × (F → ∀ v, E v)

variable (Λ : ∀ w, E w →ₗ[ℝ] E w) (h : ∀ w, E w) (A : F → ∀ w u, E u →L[ℝ] E w)

/-- The precision that `w` tells the factor `f`: its own and those of the other factors' messages. -/
def cavityPrecision (m : Messages F E) (f : F) (w : V) : E w →ₗ[ℝ] E w := Λ w + ∑ g ∈ univ.erase f, m.1 g w

/-- The linear term that `w` tells the factor `f`. -/
def cavityLinear (m : Messages F E) (f : F) (w : V) : E w := h w + ∑ g ∈ univ.erase f, m.2 g w

/-- The new message from `f` to `v`: the other variables are eliminated. -/
noncomputable def message (m : Messages F E) (f : F) (v : V) : (E v →ₗ[ℝ] E v) × E v :=
  (-∑ w ∈ univ.erase v, (A f v w).toLinearMap ∘ₗ LinearMap.proj w ∘ₗ respond (A f) (cavityPrecision Λ m f) v,
   -∑ w ∈ univ.erase v, A f v w (solve (A f) (cavityPrecision Λ m f) v (cavityLinear h m f) w))

/-- One step of a schedule: the messages in `U` are renewed, all from the state before the step. -/
noncomputable def update (U : Finset (F × V)) (m : Messages F E) : Messages F E :=
  (fun f v => if (f, v) ∈ U then (message Λ h A m f v).1 else m.1 f v,
   fun f v => if (f, v) ∈ U then (message Λ h A m f v).2 else m.2 f v)

/-- The run of a schedule. -/
noncomputable def run (U : ℕ → Finset (F × V)) (m : Messages F E) : ℕ → Messages F E
  | 0 => m
  | n + 1 => update Λ h A (U n) (run U m n)

/-- The precision of the belief at `v`. -/
def beliefPrecision (m : Messages F E) (v : V) : E v →ₗ[ℝ] E v := Λ v + ∑ f, m.1 f v

/-- The mean of the belief at `v`. -/
noncomputable def mean (m : Messages F E) (v : V) : E v :=
  Ring.inverse (M₀ := Module.End ℝ (E v)) (beliefPrecision Λ m v) (h v + ∑ f, m.2 f v)

/-- `x` solves the linear system of the joint. If the maps `Λ w` are self-adjoint, `A f w u` is the adjoint of `A f u w`, and the joint is
positive definite, these are the exact means of the Gaussian. The convergence theorems do not need the symmetry, but without it `x` is only the
solution of the system: the energy sees the symmetric part alone. `HasPriors` in `VectorStart` contains the symmetry. -/
def IsMean (x : ∀ w, E w) : Prop := ∀ w, Λ w (x w) + ∑ f, ∑ u ∈ univ.erase w, A f w u (x u) = h w

/-- `l` bounds the precisions `Λ` from below, and the weights `d` make it dominate the sizes of the couplings of all factors,
taken one by one. -/
structure Dominant (l d : V → ℝ) : Prop where
  pos : ∀ w, 0 < d w
  lower : ∀ w (p : E w), l w * ‖p‖ ^ 2 ≤ inner ℝ p (Λ w p)
  load_lt : ∀ w, ∑ f, load (A f) d w < l w * d w

/-- How far a linear term is from the one that fits the exact mean `x`. -/
def err (x : ∀ w, E w) (m : Messages F E) (f : F) (v : V) : E v :=
  m.2 f v - m.1 f v (x v) + ∑ w ∈ univ.erase v, A f v w (x w)

/-- The messages have at least the factor's own share of the precision, and are exactly this share where the factor has no
coupling. -/
def Start (m : Messages F E) : Prop := ∀ f v, (∀ p, 0 ≤ inner ℝ p (m.1 f v p)) ∧
  ((∀ w ≠ v, A f v w = 0) → m.1 f v = 0 ∧ m.2 f v = 0)

/-- In every direction the messages stay above minus their load, and below a bound. -/
def InRange (d : V → ℝ) (H : ℝ) (m : Messages F E) : Prop := ∀ f v p, ‖p‖ = 1 →
  -load (A f) d v ≤ d v * inner ℝ p (m.1 f v p) ∧ d v * inner ℝ p (m.1 f v p) ≤ H

/-- In every direction the error of a message is bounded by its distance from the lower end of the range. -/
def ErrLE (d : V → ℝ) (x : ∀ w, E w) (T : ℝ) (m : Messages F E) (f : F) (v : V) : Prop :=
  ∀ p, ‖p‖ = 1 → inner ℝ p (err A x m f v) ≤ T * (d v * inner ℝ p (m.1 f v p) + load (A f) d v)

variable {Λ h A} {l d : V → ℝ} {x : ∀ w, E w} {m : Messages F E} {H T c : ℝ}

omit [Fintype F] [DecidableEq F] in
theorem ErrLE.mono {f : F} {v : V} {S : ℝ} (he : ErrLE A d x S m f v) (hm : InRange A d H m) (hST : S ≤ T) :
    ErrLE A d x T m f v := fun p hp =>
  (he p hp).trans (mul_le_mul_of_nonneg_right hST (by linarith [(hm f v p hp).1]))

omit [DecidableEq F] in
theorem Dominant.lt (hd : Dominant Λ A l d) (w : V) {p : E w} (hp : ‖p‖ = 1) :
    l w * d w ≤ d w * inner ℝ p (Λ w p) := by
  have h1 := hd.lower w p
  rw [hp, one_pow, mul_one] at h1
  rw [mul_comm]
  exact mul_le_mul_of_nonneg_left h1 (hd.pos w).le

omit [Fintype V] [DecidableEq V] in
theorem inner_cavity (m : Messages F E) (f : F) (w : V) (p : E w) : d w * inner ℝ p (cavityPrecision Λ m f w p) =
    d w * inner ℝ p (Λ w p) + ∑ g ∈ univ.erase f, d w * inner ℝ p (m.1 g w p) := by
  rw [cavityPrecision, LinearMap.add_apply, inner_add_right, LinearMap.sum_apply, inner_sum, mul_add, mul_sum]

theorem cavity_dominant (hm : InRange A d H m) (f : F) (w : V) {p : E w} (hp : ‖p‖ = 1) :
    (d w * inner ℝ p (Λ w p) - ∑ g, load (A g) d w) + load (A f) d w ≤
      d w * inner ℝ p (cavityPrecision Λ m f w p) := by
  have h1 := add_sum_erase univ (fun g => load (A g) d w) (mem_univ f)
  have h2 : -∑ g ∈ univ.erase f, load (A g) d w ≤ ∑ g ∈ univ.erase f, d w * inner ℝ p (m.1 g w p) := by
    rw [← sum_neg_distrib]; exact sum_le_sum fun g _ => (hm g w p hp).1
  rw [inner_cavity]
  linarith

variable [∀ v, FiniteDimensional ℝ (E v)]

theorem message_spec (hd : Dominant Λ A l d) (hx : IsMean Λ h A x) (hH : 0 ≤ H) (hm : InRange A d H m)
    (hc0 : 0 ≤ c) (hc : ∀ w, (1 - c) * (l w * d w + Fintype.card F * H) ≤ l w * d w - ∑ g, load (A g) d w)
    (hc1 : c ≤ 1) (hT : 0 ≤ T) (he : ∀ f v, ErrLE A d x T m f v) (f : F) (v : V) (p : E v) (hp : ‖p‖ = 1) :
    |d v * inner ℝ p ((message Λ h A m f v).1 p)| ≤ load (A f) d v ∧
    inner ℝ p ((message Λ h A m f v).2 - (message Λ h A m f v).1 (x v) + ∑ w ∈ univ.erase v, A f v w (x w)) ≤
      c * T * (d v * inner ℝ p ((message Λ h A m f v).1 p) + load (A f) d v) := by
  set D := cavityPrecision Λ m f with hDdef
  have hD : ∀ w ≠ v, ∀ p, ‖p‖ = 1 → load (A f) d w < d w * inner ℝ p (D w p) := fun w _ p hp => by
    linarith [cavity_dominant (Λ := Λ) hm f w hp, hd.lt w hp, hd.load_lt w]
  have hz := solve_solves hd.pos hD (cavityLinear h m f)
  set Y := respond (A f) D v with hY
  set z := solve (A f) D v (cavityLinear h m f) with hzdef
  have hm1 : ∀ k, (message Λ h A m f v).1 k = -∑ w ∈ univ.erase v, A f v w (Y k w) := fun k => by
    simp [message, ← hDdef, ← hY, LinearMap.sum_apply]
  have hm2 : (message Λ h A m f v).2 = -∑ w ∈ univ.erase v, A f v w (z w) := rfl
  have hy := solve_solves hd.pos hD fun w => A f w v (x v)
  rw [← respond_apply, ← hY] at hy
  -- the error of the other variables, `v` held at its exact mean
  set e : ∀ w, E w := fun w => ∑ g ∈ univ.erase f, err A x m g w with hedef
  set ζ : ∀ w, E w := fun w => z w - Y (x v) w - Function.update x v 0 w with hζdef
  have hζw : ∀ w ≠ v, ζ w = z w - Y (x v) w - x w := fun w hw => by simp only [hζdef, Function.update_of_ne hw]
  have hζ : Solves (A f) D v e ζ := by
    refine ⟨by simp [hζdef, hz.held, hy.held], fun w hw => ?_⟩
    have hvw : v ∈ univ.erase w := mem_erase.2 ⟨hw.symm, mem_univ v⟩
    have h1 : ∑ u ∈ univ.erase w, A f w u (Function.update x v 0 u) + A f w v (x v) =
        ∑ u ∈ univ.erase w, A f w u (x u) := by
      rw [← add_sum_erase _ _ hvw, ← add_sum_erase _ (fun u => A f w u (x u)) hvw, Function.update_self, map_zero, zero_add,
        add_comm]
      congr 1
      exact sum_congr rfl fun u hu => by rw [Function.update_of_ne (mem_erase.1 hu).1]
    have h2 : ∑ u ∈ univ.erase w, A f w u (ζ u) = ∑ u ∈ univ.erase w, A f w u (z u) -
        ∑ u ∈ univ.erase w, A f w u (Y (x v) u) - ∑ u ∈ univ.erase w, A f w u (Function.update x v 0 u) := by
      simp only [hζdef, map_sub, sum_sub_distrib]
    have h6 := hz.eq w hw
    have h7 := hy.eq w hw
    have h8 := hx w
    rw [← add_sum_erase _ _ (mem_univ f)] at h8
    have h9 : e w = ∑ g ∈ univ.erase f, m.2 g w - (∑ g ∈ univ.erase f, m.1 g w) (x w) +
        ∑ g ∈ univ.erase f, ∑ u ∈ univ.erase w, A g w u (x u) := by
      simp only [hedef, err, sum_add_distrib, sum_sub_distrib, LinearMap.sum_apply]
    have h10 : D w (x w) = Λ w (x w) + (∑ g ∈ univ.erase f, m.1 g w) (x w) := rfl
    have h11 : cavityLinear h m f w = h w + ∑ g ∈ univ.erase f, m.2 g w := rfl
    rw [h11, ← h8] at h6
    rw [hζw w hw, h2, h9, map_sub, map_sub, h10]
    have h12 := eq_sub_of_add_eq h6
    have h13 := eq_sub_of_add_eq h7
    have h14 := eq_sub_of_add_eq h1
    rw [h12, h13, h14]
    abel
  have hebound : ∀ w ≠ v, ∀ p, ‖p‖ = 1 → inner ℝ p (e w) ≤ c * T * (d w * inner ℝ p (D w p) - load (A f) d w) :=
    fun w _ p hp => by
    have h1 := add_sum_erase univ (fun g => load (A g) d w) (mem_univ f)
    have h2 : inner ℝ p (e w) ≤
        T * (∑ g ∈ univ.erase f, d w * inner ℝ p (m.1 g w p) + ∑ g ∈ univ.erase f, load (A g) d w) := by
      rw [← sum_add_distrib, mul_sum, hedef, inner_sum]
      exact sum_le_sum fun g _ => he g w p hp
    have h3 : ∑ g ∈ univ.erase f, d w * inner ℝ p (m.1 g w p) ≤ Fintype.card F * H := by
      refine (sum_le_card_nsmul _ _ H fun g _ => (hm g w p hp).2).trans ?_
      rw [nsmul_eq_mul]
      exact mul_le_mul_of_nonneg_right (by exact_mod_cast card_le_univ _) hH
    have h4 := inner_cavity (d := d) (Λ := Λ) m f w p
    rw [← hDdef] at h4
    have h5 : (1 - c) * (d w * inner ℝ p (D w p) - load (A f) d w) ≤
        d w * inner ℝ p (Λ w p) - ∑ g, load (A g) d w := by
      have h6 : (1 - c) * (d w * inner ℝ p (D w p) - load (A f) d w) ≤
          (1 - c) * ((l w * d w + Fintype.card F * H) + (d w * inner ℝ p (Λ w p) - l w * d w)) :=
        mul_le_mul_of_nonneg_left (by linarith [load_nonneg (A := A f) hd.pos w]) (sub_nonneg.2 hc1)
      have h7 := mul_nonneg hc0 (sub_nonneg.2 (hd.lt w hp))
      linarith [hc w]
    refine h2.trans ?_
    rw [mul_comm c T, mul_assoc]
    exact mul_le_mul_of_nonneg_left (by linarith) hT
  have hsum : ∀ (s : ℝ) (y : ∀ w, E w), 0 ≤ s → (∀ w, ‖y w‖ ≤ s * d w) →
      |inner ℝ p (∑ w ∈ univ.erase v, A f v w (y w))| ≤ s * load (A f) d v := fun s y _ hy => by
    rw [inner_sum, load, mul_sum]
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun w _ => ?_)
    refine (inner_le_norm_mul hp _ _).trans ?_
    rw [mul_left_comm]
    exact mul_le_mul_of_nonneg_left (hy w) (norm_nonneg _)
  constructor
  · have h1 := solves_bound_pair (z := 0) (e := 0) (k := d v • p) hd.pos hD ⟨rfl, fun w _ => by simp⟩ zero_le_one
      (fun w hw p hp => by simpa using (hD w hw p hp).le) (by rw [norm_smul, hp, Real.norm_of_nonneg (hd.pos v).le, one_mul, mul_one])
    have h2 := hsum 1 (Y (d v • p)) zero_le_one fun w => by simpa using h1 w
    rw [one_mul] at h2
    refine le_trans (le_of_eq ?_) h2
    rw [← inner_smul_right, ← map_smul, hm1, inner_neg_right, abs_neg]
  · have hcT := mul_nonneg hc0 hT
    set k : E v := -(c * T * d v) • p with hk
    have h1 := solves_bound_pair (k := k) hd.pos hD hζ hcT hebound (by
      rw [hk, norm_smul, hp, mul_one, norm_neg, Real.norm_of_nonneg (mul_nonneg hcT (hd.pos v).le)])
    have h2 := hsum (c * T) (fun w => ζ w + Y k w) hcT h1
    have h3 : (message Λ h A m f v).2 - (message Λ h A m f v).1 (x v) + ∑ w ∈ univ.erase v, A f v w (x w) =
        -∑ w ∈ univ.erase v, A f v w (ζ w) := by
      rw [hm1, hm2, ← sum_neg_distrib, ← sum_neg_distrib, ← sum_neg_distrib, ← sum_sub_distrib, ← sum_add_distrib]
      refine sum_congr rfl fun w hw => ?_
      rw [hζw w (mem_erase.1 hw).1, map_sub, map_sub]
      abel
    have h4 : c * T * (d v * inner ℝ p ((message Λ h A m f v).1 p)) =
        inner ℝ p (∑ w ∈ univ.erase v, A f v w (Y k w)) := by
      have h5 : ∑ w ∈ univ.erase v, A f v w (Y k w) = -(message Λ h A m f v).1 k := by rw [hm1, neg_neg]
      rw [h5, hk, map_smul, inner_neg_right, inner_smul_right]
      ring
    rw [h3, mul_add, h4, inner_neg_right]
    simp only [map_add, sum_add_distrib, inner_add_right] at h2
    linarith [(abs_le.1 h2).1]

/-- One step: the messages in `U` improve by the factor `c`, and the others do not change. -/
theorem update_spec (hd : Dominant Λ A l d) (hx : IsMean Λ h A x) (hH : ∀ f v, load (A f) d v ≤ H) (hH0 : 0 ≤ H)
    (hm : InRange A d H m) (hc0 : 0 ≤ c)
    (hc : ∀ w, (1 - c) * (l w * d w + Fintype.card F * H) ≤ l w * d w - ∑ g, load (A g) d w) (hc1 : c ≤ 1)
    (hT : 0 ≤ T) (he : ∀ f v, ErrLE A d x T m f v) (U : Finset (F × V)) :
    InRange A d H (update Λ h A U m) ∧
      ∀ f v, ((f, v) ∈ U → ErrLE A d x (c * T) (update Λ h A U m) f v) ∧
        ((f, v) ∉ U → ∀ S, ErrLE A d x S m f v → ErrLE A d x S (update Λ h A U m) f v) := by
  have hs := message_spec hd hx hH0 hm hc0 hc hc1 hT he
  refine ⟨fun f v p hp => ?_, fun f v => ⟨fun hU p hp => ?_, fun hU S hS => ?_⟩⟩
  · by_cases hU : (f, v) ∈ U
    · simp only [update, hU, ↓reduceIte]
      obtain ⟨h3, h4⟩ := abs_le.1 (hs f v p hp).1
      exact ⟨h3, h4.trans (hH f v)⟩
    · simpa only [update, hU, ↓reduceIte] using hm f v p hp
  · simpa only [err, update, hU, ↓reduceIte] using (hs f v p hp).2
  · simpa only [ErrLE, err, update, hU, ↓reduceIte] using hS

/-- A run stays in the range, and its errors shrink by `c` in every `N` steps. -/
theorem run_spec (hd : Dominant Λ A l d) (hx : IsMean Λ h A x) (hH : ∀ f v, load (A f) d v ≤ H) (hH0 : 0 ≤ H)
    (hc0 : 0 ≤ c) (hc1 : c < 1)
    (hc : ∀ w, (1 - c) * (l w * d w + Fintype.card F * H) ≤ l w * d w - ∑ g, load (A g) d w) (hT : 0 ≤ T)
    {m₀ : Messages F E} (hm₀ : InRange A d H m₀) (he₀ : ∀ f v, ErrLE A d x T m₀ f v)
    {U : ℕ → Finset (F × V)} {N : ℕ} (hU : ∀ n f v, ∃ k < N, (f, v) ∈ U (n + k)) :
    (∀ n, InRange A d H (run Λ h A U m₀ n)) ∧
      ∀ j n, j * N ≤ n → ∀ f v, ErrLE A d x (c ^ j * T) (run Λ h A U m₀ n) f v := by
  have hall : ∀ n, InRange A d H (run Λ h A U m₀ n) ∧ ∀ f v, ErrLE A d x T (run Λ h A U m₀ n) f v := fun n => by
    induction n with
    | zero => exact ⟨hm₀, he₀⟩
    | succ n ih =>
      obtain ⟨h1, h2⟩ := update_spec hd hx hH hH0 ih.1 hc0 hc hc1.le hT ih.2 (U n)
      refine ⟨h1, fun f v => ?_⟩
      by_cases hfv : (f, v) ∈ U n
      · exact ((h2 f v).1 hfv).mono h1 (mul_le_of_le_one_left hT hc1.le)
      · exact (h2 f v).2 hfv T (ih.2 f v)
  have hwin : ∀ S, 0 ≤ S → ∀ n, (∀ f v, ErrLE A d x S (run Λ h A U m₀ n) f v) → ∀ k f v,
      ErrLE A d x S (run Λ h A U m₀ (n + k)) f v ∧
        ((∃ i < k, (f, v) ∈ U (n + i)) → ErrLE A d x (c * S) (run Λ h A U m₀ (n + k)) f v) := by
    intro S hS n hn k
    induction k with
    | zero => exact fun f v => ⟨hn f v, fun ⟨i, hi, _⟩ => absurd hi (Nat.not_lt_zero i)⟩
    | succ k ih =>
      obtain ⟨h1, h2⟩ := update_spec hd hx hH hH0 (hall (n + k)).1 hc0 hc hc1.le hS (fun f v => (ih f v).1) (U (n + k))
      intro f v
      change ErrLE A d x S (update Λ h A (U (n + k)) (run Λ h A U m₀ (n + k))) f v ∧
        (_ → ErrLE A d x (c * S) (update Λ h A (U (n + k)) (run Λ h A U m₀ (n + k))) f v)
      by_cases hfv : (f, v) ∈ U (n + k)
      · have h3 := (h2 f v).1 hfv
        exact ⟨h3.mono h1 (mul_le_of_le_one_left hS hc1.le), fun _ => h3⟩
      · refine ⟨(h2 f v).2 hfv S (ih f v).1, fun ⟨i, hi, hiU⟩ => (h2 f v).2 hfv _ ((ih f v).2 ⟨i, ?_, hiU⟩)⟩
        rcases Nat.lt_succ_iff_lt_or_eq.1 hi with h4 | rfl
        · exact h4
        · exact absurd hiU hfv
  refine ⟨fun n => (hall n).1, fun j => ?_⟩
  induction j with
  | zero => exact fun n _ f v => by rw [pow_zero, one_mul]; exact (hall n).2 f v
  | succ j ih =>
    intro n hn f v
    rw [Nat.succ_mul] at hn
    obtain ⟨i, rfl⟩ := Nat.exists_eq_add_of_le hn
    have h1 := (hwin _ (mul_nonneg (pow_nonneg hc0 j) hT) (j * N + i) (ih _ (Nat.le_add_right _ _)) N f v).2
      (hU _ f v)
    rw [pow_succ', mul_assoc, show j * N + N + i = j * N + i + N by ring]
    exact h1

/-- A quadratic form is bounded on the unit sphere. -/
theorem exists_form_le {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] (a : E →ₗ[ℝ] E) :
    ∃ C, 0 ≤ C ∧ ∀ p, ‖p‖ = 1 → inner ℝ p (a p) ≤ C := by
  refine ⟨‖a.toContinuousLinearMap‖, norm_nonneg _, fun p hp => ?_⟩
  have h1 := a.toContinuousLinearMap.le_opNorm p
  have h2 := real_inner_le_norm p (a p)
  rw [hp, one_mul] at h2
  rw [hp, mul_one] at h1
  exact h2.trans h1

theorem exists_upper {ι : Type*} [Finite ι] (b : ι → ℝ) : ∃ H, 0 ≤ H ∧ ∀ i, b i ≤ H := by
  obtain ⟨H, hH⟩ := (Set.finite_range b).bddAbove
  exact ⟨max H 0, le_max_right _ _, fun i => (hH ⟨i, rfl⟩).trans (le_max_left _ _)⟩

omit [DecidableEq F] in
/-- A start is in some range. -/
theorem Start.exists_range (hd : ∀ w, 0 < d w) {m₀ : Messages F E} (h₀ : Start A m₀) :
    ∃ H, 0 ≤ H ∧ (∀ f v, load (A f) d v ≤ H) ∧ InRange A d H m₀ := by
  choose C hC hCp using fun f v => exists_form_le (m₀.1 f v)
  obtain ⟨H, hH0, hH⟩ := exists_upper fun e : F × V => load (A e.1) d e.2 + d e.2 * C e.1 e.2
  have hl : ∀ f v, 0 ≤ load (A f) d v := fun f v => load_nonneg hd v
  have hB : ∀ f v, 0 ≤ d v * C f v := fun f v => mul_nonneg (hd v).le (hC f v)
  have hHe : ∀ f v, load (A f) d v + d v * C f v ≤ H := fun f v => hH (f, v)
  refine ⟨H, hH0, fun f v => by linarith [hHe f v, hB f v], fun f v p hp => ?_⟩
  have h1 := mul_nonneg (hd v).le ((h₀ f v).1 p)
  have h3 := mul_le_mul_of_nonneg_left (hCp f v p hp) (hd v).le
  exact ⟨by linarith [hl f v], by linarith [hHe f v, hl f v]⟩

omit [DecidableEq F] [∀ v, FiniteDimensional ℝ (E v)] in
/-- The rate that a range gives. -/
theorem Dominant.exists_rate (hd : Dominant Λ A l d) (H : ℝ) : ∃ c, 0 ≤ c ∧ c < 1 ∧
    ∀ w, (1 - c) * (l w * d w + Fintype.card F * H) ≤ l w * d w - ∑ g, load (A g) d w := by
  have hgap : ∀ w, 0 < l w * d w - ∑ g, load (A g) d w := fun w => sub_pos.2 (hd.load_lt w)
  obtain ⟨C, hC, hCe⟩ := ScheduledPropagation.exists_ratio_bound (r := fun w => l w * d w + Fintype.card F * H)
    (q := fun w => l w * d w - ∑ g, load (A g) d w) (fun w => (hgap w).le) fun w h => absurd h (hgap w).ne'
  have hC1 : 0 < 1 + C := by linarith
  refine ⟨C / (1 + C), div_nonneg hC hC1.le, (div_lt_one hC1).2 (by linarith), fun w => ?_⟩
  have h1 := (le_abs_self _).trans (hCe w)
  have h2 : 1 - C / (1 + C) = 1 / (1 + C) := by field_simp; ring
  rw [h2, one_div_mul_eq_div, div_le_iff₀ hC1]
  linarith [hgap w]

omit [∀ v, FiniteDimensional ℝ (E v)] [DecidableEq F] in
/-- The first error of a start. -/
theorem Start.exists_err (hd : ∀ w, 0 < d w) (x : ∀ w, E w) {m₀ : Messages F E} (h₀ : Start A m₀) :
    ∃ T, 0 ≤ T ∧ ∀ f v, ErrLE A d x T m₀ f v := by
  obtain ⟨T, hT, hTe⟩ := ScheduledPropagation.exists_ratio_bound (r := fun e : F × V => ‖err A x m₀ e.1 e.2‖)
    (q := fun e : F × V => load (A e.1) d e.2) (fun e => load_nonneg hd e.2) (by
      rintro ⟨f, v⟩ h2
      simp only at h2 ⊢
      have h4 : ∀ w ≠ v, A f v w = 0 := fun w hw => by
        have h7 := (sum_eq_zero_iff_of_nonneg fun u _ => mul_nonneg (norm_nonneg _) (hd u).le).1 h2 w
          (mem_erase.2 ⟨hw, mem_univ w⟩)
        exact norm_eq_zero.1 ((mul_eq_zero.1 h7).resolve_right (hd w).ne')
      obtain ⟨h5, h6⟩ := (h₀ f v).2 h4
      have h7 : ∑ w ∈ univ.erase v, A f v w (x w) = 0 :=
        sum_eq_zero fun w hw => by rw [h4 w (mem_erase.1 hw).1]; rfl
      rw [err, h5, h6, h7]
      simp)
  refine ⟨T, hT, fun f v p hp => ?_⟩
  have h1 : inner ℝ p (err A x m₀ f v) ≤ ‖err A x m₀ f v‖ := by
    have := real_inner_le_norm p (err A x m₀ f v)
    rwa [hp, one_mul] at this
  have h2 := (le_abs_self _).trans (hTe (f, v))
  have h3 := mul_nonneg hT (mul_nonneg (hd v).le ((h₀ f v).1 p))
  rw [mul_add]
  exact (h1.trans h2).trans (le_add_of_nonneg_left h3)

/-- **The error with its constants.** From a state in the range `H` whose messages have the error `T`, the mean of `v` is off by at most
`T * c ^ (n / N) * d v` after `n` steps. `c` is any rate that satisfies `hc`; it depends on `H`, `Λ` and `A` only. -/
theorem mean_error_le (hd : Dominant Λ A l d) (hx : IsMean Λ h A x) (hH : ∀ f v, load (A f) d v ≤ H) (hH0 : 0 ≤ H)
    (hc0 : 0 ≤ c) (hc1 : c < 1)
    (hc : ∀ w, (1 - c) * (l w * d w + Fintype.card F * H) ≤ l w * d w - ∑ g, load (A g) d w)
    {m₀ : Messages F E} (hm₀ : InRange A d H m₀) (hT : 0 ≤ T) (he₀ : ∀ f v, ErrLE A d x T m₀ f v)
    {U : ℕ → Finset (F × V)} {N : ℕ} (hU : ∀ n f v, ∃ k < N, (f, v) ∈ U (n + k)) (n : ℕ) (v : V) :
    (∀ p ≠ 0, 0 < inner ℝ p (beliefPrecision Λ (run Λ h A U m₀ n) v p)) ∧
      ‖mean Λ h (run Λ h A U m₀ n) v - x v‖ ≤ T * c ^ (n / N) * d v := by
  obtain ⟨hrange, hrun⟩ := run_spec hd hx hH hH0 hc0 hc1 hc hT hm₀ he₀ hU
  have hrn := hrun (n / N) n (Nat.div_mul_le_self n N)
  have hr := hrange n
  generalize run Λ h A U m₀ n = m at hrn hr ⊢
  have hS : 0 ≤ c ^ (n / N) * T := mul_nonneg (pow_nonneg hc0 _) hT
  set P := beliefPrecision Λ m v with hP
  have hPi : ∀ p : E v, d v * inner ℝ p (P p) = d v * inner ℝ p (Λ v p) + ∑ f, d v * inner ℝ p (m.1 f v p) := fun p => by
    rw [hP, beliefPrecision, LinearMap.add_apply, inner_add_right, LinearMap.sum_apply, inner_sum, mul_add, mul_sum]
  have hunit : ∀ p : E v, ‖p‖ = 1 → ∑ f, d v * inner ℝ p (m.1 f v p) + ∑ f, load (A f) d v < d v * inner ℝ p (P p) ∧
      0 < inner ℝ p (P p) := fun p hp => by
    have h1 : -∑ f, load (A f) d v ≤ ∑ f, d v * inner ℝ p (m.1 f v p) := by
      rw [← sum_neg_distrib]; exact sum_le_sum fun f _ => (hr f v p hp).1
    have h2 := hd.lt v hp
    have h3 := hd.load_lt v
    exact ⟨by rw [hPi]; linarith, pos_of_mul_pos_right (by rw [hPi]; linarith) (hd.pos v).le⟩
  have hpos : ∀ p : E v, p ≠ 0 → 0 < inner ℝ p (P p) := fun p hp => by
    have hn := norm_pos_iff.2 hp
    have h1 := (hunit (‖p‖⁻¹ • p) (by rw [norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hn.ne'])).2
    rw [map_smul, inner_smul_left, inner_smul_right, ← mul_assoc] at h1
    exact pos_of_mul_pos_right h1 (mul_self_nonneg _)
  refine ⟨hpos, ?_⟩
  have hPu : IsUnit (show Module.End ℝ (E v) from P) := by
    rw [LinearMap.isUnit_iff_ker_eq_bot, LinearMap.ker_eq_bot']
    intro p hp
    by_contra h0
    have h1 := hpos p h0
    rw [hp, inner_zero_right] at h1
    exact lt_irrefl _ h1
  have h3 : P (mean Λ h m v - x v) = ∑ f, err A x m f v := by
    have h4 : P (mean Λ h m v) = h v + ∑ f, m.2 f v := by
      rw [mean, ← hP]
      exact congrArg (fun L : Module.End ℝ (E v) => L (h v + ∑ f, m.2 f v)) (Ring.mul_inverse_cancel _ hPu)
    rw [map_sub, h4, ← hx v, hP, beliefPrecision, LinearMap.add_apply, LinearMap.sum_apply]
    simp only [err, sum_add_distrib, sum_sub_distrib]
    abel
  suffices ‖mean Λ h m v - x v‖ ≤ c ^ (n / N) * T * d v from
    this.trans_eq (by ring)
  set δ := mean Λ h m v - x v
  rcases eq_or_ne δ 0 with h0 | h0
  · rw [h0, norm_zero]; exact mul_nonneg hS (hd.pos v).le
  have hn := norm_pos_iff.2 h0
  set p := ‖δ‖⁻¹ • δ with hp
  have hp1 : ‖p‖ = 1 := by rw [hp, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hn.ne']
  have hδ : δ = ‖δ‖ • p := by rw [hp, smul_smul, mul_inv_cancel₀ hn.ne', one_smul]
  obtain ⟨h6, h7⟩ := hunit p hp1
  have h8 : ‖δ‖ * inner ℝ p (P p) ≤ c ^ (n / N) * T * d v * inner ℝ p (P p) := by
    calc ‖δ‖ * inner ℝ p (P p) = inner ℝ p (P δ) := by conv_rhs => rw [hδ, map_smul, inner_smul_right]
      _ ≤ c ^ (n / N) * T * (∑ f, d v * inner ℝ p (m.1 f v p) + ∑ f, load (A f) d v) := by
        rw [h3, inner_sum, ← sum_add_distrib, mul_sum]
        exact sum_le_sum fun f _ => hrn f v p hp1
      _ ≤ c ^ (n / N) * T * (d v * inner ℝ p (P p)) := mul_le_mul_of_nonneg_left h6.le hS
      _ = _ := by ring
  exact le_of_mul_le_mul_right h8 h7

/-- The convergence theorem from any state in a range with a first error bound. -/
theorem means_converge_of_errLE (hd : Dominant Λ A l d) (hx : IsMean Λ h A x) {m₀ : Messages F E} (hH0 : 0 ≤ H)
    (hH : ∀ f v, load (A f) d v ≤ H) (hm₀ : InRange A d H m₀) (hT : 0 ≤ T) (he₀ : ∀ f v, ErrLE A d x T m₀ f v)
    {U : ℕ → Finset (F × V)} {N : ℕ} (hU : ∀ n f v, ∃ k < N, (f, v) ∈ U (n + k)) :
    ∃ c K : ℝ, 0 ≤ c ∧ c < 1 ∧ ∀ n v,
      (∀ p ≠ 0, 0 < inner ℝ p (beliefPrecision Λ (run Λ h A U m₀ n) v p)) ∧
      ‖mean Λ h (run Λ h A U m₀ n) v - x v‖ ≤ K * c ^ (n / N) := by
  obtain ⟨c, hc0, hc1, hc⟩ := hd.exists_rate H
  refine ⟨c, T * ∑ v, d v, hc0, hc1, fun n v => ?_⟩
  obtain ⟨h1, h2⟩ := mean_error_le hd hx hH hH0 hc0 hc1 hc hm₀ hT he₀ hU n v
  have h5 : d v ≤ ∑ v, d v := single_le_sum (fun w _ => (hd.pos w).le) (mem_univ v)
  exact ⟨h1, h2.trans ((mul_le_mul_of_nonneg_left h5 (mul_nonneg hT (pow_nonneg hc0 _))).trans_eq (by ring))⟩

/-- **The means converge to the exact ones**, for vector variables and factors of any width, at a linear rate and in every
order that renews each message once at least in every `N` steps. All beliefs are proper all the time. -/
theorem means_converge (hd : Dominant Λ A l d) (hx : IsMean Λ h A x) {m₀ : Messages F E} (h₀ : Start A m₀)
    {U : ℕ → Finset (F × V)} {N : ℕ} (hU : ∀ n f v, ∃ k < N, (f, v) ∈ U (n + k)) :
    ∃ c K : ℝ, 0 ≤ c ∧ c < 1 ∧ ∀ n v,
      (∀ p ≠ 0, 0 < inner ℝ p (beliefPrecision Λ (run Λ h A U m₀ n) v p)) ∧
      ‖mean Λ h (run Λ h A U m₀ n) v - x v‖ ≤ K * c ^ (n / N) := by
  obtain ⟨H, hH0, hH, hm₀⟩ := h₀.exists_range hd.pos
  obtain ⟨T, hT, he₀⟩ := h₀.exists_err hd.pos x
  exact means_converge_of_errLE hd hx hH0 hH hm₀ hT he₀ hU

/-- The joint precision, as a linear map. -/
noncomputable def jointMap (Λ : ∀ w, E w →ₗ[ℝ] E w) (A : F → ∀ w u, E u →L[ℝ] E w) : Module.End ℝ (∀ w, E w) :=
  LinearMap.pi fun w => Λ w ∘ₗ LinearMap.proj w +
    ∑ f, ∑ u ∈ univ.erase w, (A f w u).toLinearMap ∘ₗ LinearMap.proj u

omit [DecidableEq F] in
/-- **There is exactly one mean** under the condition of the theorem. -/
theorem existsUnique_isMean (hd : Dominant Λ A l d) (h : ∀ w, E w) : ∃! x, IsMean Λ h A x := by
  have h1 : ∀ x w, jointMap Λ A x w = Λ w (x w) + ∑ f, ∑ u ∈ univ.erase w, A f w u (x u) := fun x w => by
    simp [jointMap, LinearMap.sum_apply]
  have h2 : ∀ h x, IsMean Λ h A x ↔ jointMap Λ A x = h := fun h x =>
    ⟨fun hx => funext fun w => (h1 x w).trans (hx w), fun hx w => (h1 x w).symm.trans (congrFun hx w)⟩
  have hinj : Function.Injective (jointMap Λ A) := by
    rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
    intro y hy
    have hy' := (h2 0 y).2 hy
    by_contra hne
    obtain ⟨i, hi⟩ := Function.ne_iff.1 hne
    have : Nonempty V := ⟨i⟩
    obtain ⟨o, ho⟩ := Finite.exists_max fun w => ‖y w‖ / d w
    set t := ‖y o‖ / d o with ht
    have hyt : ∀ w, ‖y w‖ ≤ t * d w := fun w => (div_le_iff₀ (hd.pos w)).1 (ho w)
    have ht0 : 0 < t := (div_pos (norm_pos_iff.2 hi) (hd.pos i)).trans_le (ho i)
    have hyo : ‖y o‖ = t * d o := by rw [ht, div_mul_cancel₀ _ (hd.pos o).ne']
    have h3 : ‖∑ f, ∑ u ∈ univ.erase o, A f o u (y u)‖ ≤ t * ∑ f, load (A f) d o := by
      rw [mul_sum]
      refine (norm_sum_le _ _).trans (sum_le_sum fun f _ => ?_)
      rw [load, mul_sum]
      refine (norm_sum_le _ _).trans (sum_le_sum fun u _ => ?_)
      rw [mul_left_comm]
      exact ((A f o u).le_opNorm _).trans (mul_le_mul_of_nonneg_left (hyt u) (norm_nonneg _))
    have h4 := hd.lower o (y o)
    have h5 : Λ o (y o) = -∑ f, ∑ u ∈ univ.erase o, A f o u (y u) := eq_neg_of_add_eq_zero_left (hy' o)
    have h6 := real_inner_le_norm (y o) (Λ o (y o))
    rw [h5, norm_neg] at h6
    rw [h5] at h4
    have hn : 0 < ‖y o‖ := by rw [hyo]; exact mul_pos ht0 (hd.pos o)
    have h7 : l o * ‖y o‖ ≤ t * ∑ f, load (A f) d o :=
      le_of_mul_le_mul_left (by nlinarith [mul_le_mul_of_nonneg_left h3 hn.le]) hn
    rw [hyo] at h7
    nlinarith [mul_lt_mul_of_pos_left (hd.load_lt o) ht0]
  obtain ⟨x, hx⟩ := LinearMap.injective_iff_surjective.1 hinj h
  exact ⟨x, (h2 h x).2 hx, fun y hy => hinj (((h2 h y).1 hy).trans hx.symm)⟩

omit [Fintype V] [DecidableEq F] [∀ v, FiniteDimensional ℝ (E v)] in
/-- The sizes of the blocks of a factor, as a matrix of numbers. -/
noncomputable def sizes (A : F → ∀ w u, E u →L[ℝ] E w) (f : F) : Matrix V V ℝ := .of fun w u => ‖A f w u‖

/-- **The condition on one matrix of numbers**: `l` on the diagonal and minus the summed sizes of the blocks off it. Here the
sizes have to be symmetric, as they are if the blocks `A f w u` and `A f u w` are adjoint. -/
theorem means_converge_of_posDef (hA : ∀ f w u, ‖A f w u‖ = ‖A f u w‖)
    (hl : ∀ w (p : E w), l w * ‖p‖ ^ 2 ≤ inner ℝ p (Λ w p))
    (hp : (ScheduledPropagation.bound l (sizes A)).PosDef) (hx : IsMean Λ h A x) {m₀ : Messages F E} (h₀ : Start A m₀)
    {U : ℕ → Finset (F × V)} {N : ℕ} (hU : ∀ n f v, ∃ k < N, (f, v) ∈ U (n + k)) :
    ∃ c K : ℝ, 0 ≤ c ∧ c < 1 ∧ ∀ n v,
      (∀ p ≠ 0, 0 < inner ℝ p (beliefPrecision Λ (run Λ h A U m₀ n) v p)) ∧
      ‖mean Λ h (run Λ h A U m₀ n) v - x v‖ ≤ K * c ^ (n / N) := by
  obtain ⟨d, hd0, hd⟩ := ScheduledPropagation.exists_dominant (Λ := l) (A := sizes A)
    (fun f => by ext w u; exact hA f u w) hp
  refine means_converge (l := l) (d := d) ⟨hd0, hl, fun w => ?_⟩ hx h₀ hU
  simpa [ScheduledPropagation.load, load, sizes] using hd w

end Lenticulum.VectorPropagation
