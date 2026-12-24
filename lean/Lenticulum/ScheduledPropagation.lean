import Lenticulum.GaussianPropagation

/-!
# When the means converge: any factors, any fair schedule

`vault/Gaussian Graphs/Loopy Message Passing.md`, "When the means converge". Scalar variables with the joint
`exp(-½ xᵀ J x + hᵀ x)`, and factors on any number of them. `A f` holds the couplings of the factor `f` (its
diagonal is not used, and a variable outside the factor has a zero row and column), `Λ` the whole diagonal of `J`. If a
physical message has the precision `P` and the linear term `r`, and the factor alone has `q` and `l` at that variable,
the pair stored here is `(P - q, r - l)`, because `Λ` and `h` contain `q` and `l` already. A stored zero is the
factor's own diagonal and linear term. The state has a slot for every pair, also where `v` is not in the scope of `f`. A schedule may leave such
a slot out only if zero is stored there, or if the sums leave it out too: a renewal stores zero, and any other value would stay in the mean.
A flat physical message is `(-q, -l)`, which is not a `Start`; for that one see `UninformativeStart`.

* `means_converge`: with weights `d` that make `Λ` dominate the couplings of all factors, taken one by one, the means
  converge linearly to the exact ones, for every schedule that renews
  each message once at least in every `N` steps.
* `means_converge_of_posDef`: such weights exist if the matrix with the diagonal `Λ` and `-∑ f, |A f|` off it is
  positive definite. No variable needs a prior of its own.
* `posDef_of_factors`, `pair_factor`: this holds for proper priors and any number of nonnegative factors on two variables.
-/

open Finset Matrix

namespace Lenticulum.ScheduledPropagation

variable {V F : Type*} [Fintype V] [DecidableEq V] [Fintype F] [DecidableEq F]

/-! ### One factor -/

/-- The equations for the other variables of a factor when `v` is held: `D` on the diagonal, the couplings off it. The
row of `v` only says that its entry is zero. -/
def reduced (A : Matrix V V ℝ) (D : V → ℝ) (v : V) : Matrix V V ℝ :=
  .of fun w u => if w = v then (if u = v then 1 else 0) else if u = w then D w else A w u

/-- Their solution for the right-hand side `r`. -/
noncomputable def solve (A : Matrix V V ℝ) (D : V → ℝ) (v : V) (r : V → ℝ) : V → ℝ :=
  (reduced A D v)⁻¹ *ᵥ Function.update r v 0

/-- The weighted size of the couplings of `w`. -/
def load (A : Matrix V V ℝ) (d : V → ℝ) (w : V) : ℝ := ∑ u ∈ univ.erase w, |A w u| * d u

variable {A : Matrix V V ℝ} {D d : V → ℝ} {v : V}

theorem load_nonneg (hd : ∀ w, 0 < d w) (w : V) : 0 ≤ load A d w :=
  sum_nonneg fun u _ => mul_nonneg (abs_nonneg _) (hd u).le

/-- `y` solves the equations. -/
def Solves (A : Matrix V V ℝ) (D : V → ℝ) (v : V) (r y : V → ℝ) : Prop :=
  y v = 0 ∧ ∀ w ≠ v, D w * y w + ∑ u ∈ univ.erase w, A w u * y u = r w

/-- **Maximum principle**: a solution is bounded by the weights. -/
theorem Solves.bound (hd : ∀ w, 0 < d w) (hD : ∀ w ≠ v, load A d w < D w * d w) {r y : V → ℝ}
    (hy : Solves A D v r y) {s : ℝ} (hs : 0 ≤ s)
    (hr : ∀ w ≠ v, |r w| ≤ s * (D w * d w - load A d w) + s * (|A w v| * d v)) (w : V) : |y w| ≤ s * d w := by
  have : Nonempty V := ⟨v⟩
  obtain ⟨o, ho⟩ := Finite.exists_max fun w => |y w| / d w
  set t := |y o| / d o with ht
  have hyt : ∀ w, |y w| ≤ t * d w := fun w => (div_le_iff₀ (hd w)).1 (ho w)
  have hyo : |y o| = t * d o := by rw [ht, div_mul_cancel₀ _ (hd o).ne']
  suffices t ≤ s from (hyt w).trans (mul_le_mul_of_nonneg_right this (hd w).le)
  by_contra hlt
  push Not at hlt
  have hov : o ≠ v := fun h => by
    rw [ht, h, hy.1, abs_zero, zero_div] at hlt
    exact hlt.not_ge hs
  have hDo : 0 < D o := pos_of_mul_pos_left ((load_nonneg hd o).trans_lt (hD o hov)) (hd o).le
  have hvo : v ∈ univ.erase o := mem_erase.2 ⟨hov.symm, mem_univ v⟩
  have h1 : load A d o = |A o v| * d v + ∑ u ∈ (univ.erase o).erase v, |A o u| * d u :=
    (add_sum_erase _ (fun u => |A o u| * d u) hvo).symm
  have h2 : ∑ u ∈ univ.erase o, A o u * y u = ∑ u ∈ (univ.erase o).erase v, A o u * y u := by
    rw [← add_sum_erase _ _ hvo, hy.1, mul_zero, zero_add]
  set R := ∑ u ∈ (univ.erase o).erase v, |A o u| * d u with hR
  have h3 : |∑ u ∈ (univ.erase o).erase v, A o u * y u| ≤ t * R := by
    rw [hR, mul_sum]
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun u _ => ?_)
    rw [abs_mul, mul_left_comm]
    exact mul_le_mul_of_nonneg_left (hyt u) (abs_nonneg _)
  have h4 : D o * |y o| ≤ |r o| + t * R := by
    have h5 : D o * y o = r o - ∑ u ∈ (univ.erase o).erase v, A o u * y u := by rw [← hy.2 o hov, h2]; ring
    rw [← abs_of_pos hDo, ← abs_mul, h5]
    exact (abs_sub _ _).trans (add_le_add_right h3 _)
  have h6 := hr o hov
  have h7 := hD o hov
  have h8 : 0 ≤ |A o v| * d v := mul_nonneg (abs_nonneg _) (hd v).le
  rw [h1] at h6 h7
  rw [hyo] at h4
  nlinarith [mul_pos (sub_pos.2 hlt) (by linarith : 0 < D o * d o - R)]

theorem reduced_mulVec (A : Matrix V V ℝ) (D : V → ℝ) (v : V) (y : V → ℝ) (w : V) :
    (reduced A D v *ᵥ y) w = if w = v then y v else D w * y w + ∑ u ∈ univ.erase w, A w u * y u := by
  rw [mulVec, dotProduct]
  split_ifs with h
  · simp [reduced, h]
  · rw [← add_sum_erase _ _ (mem_univ w)]
    congr 1
    · simp [reduced, h]
    · exact sum_congr rfl fun u hu => by simp [reduced, h, (mem_erase.1 hu).1]

/-- If the equations have at most one solution, they have one, and `solve` is it. -/
theorem solve_solves_of_unique (hu : ∀ y, Solves A D v 0 y → y = 0) (r : V → ℝ) : Solves A D v r (solve A D v r) := by
  have hdet : (reduced A D v).det ≠ 0 := fun h0 => by
    obtain ⟨y, hy, h1⟩ := exists_mulVec_eq_zero_iff.2 h0
    refine hy (hu y ⟨?_, fun w hw => ?_⟩)
    · have := congrFun h1 v
      rwa [reduced_mulVec, ite_eq_left rfl] at this
    · have := congrFun h1 w
      rwa [reduced_mulVec, ite_eq_right hw] at this
  have h1 : reduced A D v *ᵥ solve A D v r = Function.update r v 0 := by
    rw [solve, mulVec_mulVec, mul_nonsing_inv _ (isUnit_iff_ne_zero.2 hdet), one_mulVec]
  constructor
  · have := congrFun h1 v
    rwa [reduced_mulVec, ite_eq_left rfl, Function.update_self] at this
  · intro w hw
    have := congrFun h1 w
    rwa [reduced_mulVec, ite_eq_right hw, Function.update_of_ne hw] at this

/-- Under dominance they do. -/
theorem solve_solves (hd : ∀ w, 0 < d w) (hD : ∀ w ≠ v, load A d w < D w * d w) (r : V → ℝ) :
    Solves A D v r (solve A D v r) :=
  solve_solves_of_unique (fun y hy => funext fun w => by simpa using hy.bound hd hD le_rfl (by simp) w) r

/-- The two solutions behind a message, for the coupling to `v` and for incoming errors, are bounded together. -/
theorem solves_bound_pair (hd : ∀ w, 0 < d w) (hD : ∀ w ≠ v, load A d w < D w * d w) {e y z : V → ℝ}
    (hy : Solves A D v (fun w => A w v) y) (hz : Solves A D v e z) {s : ℝ} (hs : 0 ≤ s)
    (he : ∀ w ≠ v, |e w| ≤ s * (D w * d w - load A d w)) (w : V) : |z w| + s * d v * |y w| ≤ s * d w := by
  have h1 : ∀ k : ℝ, |k| = s * d v → |z w + k * y w| ≤ s * d w := fun k hk => by
    refine Solves.bound (r := fun w => e w + k * A w v) (y := fun w => z w + k * y w) hd hD
      ⟨by simp only [hz.1, hy.1]; ring, fun u hu => ?_⟩ hs (fun u hu => ?_) w
    · have h2 := hz.2 u hu
      have h3 := hy.2 u hu
      have h4 : ∑ t ∈ univ.erase u, A u t * (z t + k * y t) =
          ∑ t ∈ univ.erase u, A u t * z t + k * ∑ t ∈ univ.erase u, A u t * y t := by
        rw [mul_sum, ← sum_add_distrib]; exact sum_congr rfl fun _ _ => by ring
      simp only [h4]
      linear_combination h2 + k * h3
    · refine (abs_add_le _ _).trans (add_le_add (he u hu) ?_)
      rw [abs_mul, hk]
      exact le_of_eq (by ring)
  have h0 : 0 ≤ s * d v := mul_nonneg hs (hd v).le
  have h2 := h1 (s * d v) (abs_of_nonneg h0)
  have h3 := h1 (-(s * d v)) (by rw [abs_neg, abs_of_nonneg h0])
  have h6 : s * d v * |y w| = |s * d v * y w| := by rw [abs_mul, abs_of_nonneg h0]
  rw [h6]
  rw [abs_le] at h2 h3
  rcases abs_cases (z w) with ⟨h4, -⟩ | ⟨h4, -⟩ <;> rcases abs_cases (s * d v * y w) with ⟨h5, -⟩ | ⟨h5, -⟩ <;>
    rw [h4, h5] <;> linarith [h2.1, h2.2, h3.1, h3.2]

/-! ### The graph -/

/-- The precisions and the linear terms of all messages from factors to variables. -/
abbrev Messages (V F : Type*) := (F → V → ℝ) × (F → V → ℝ)

/-- What `w` tells the factor `f`: its own term and the messages of the other factors. -/
def cavity (c : V → ℝ) (a : F → V → ℝ) (f : F) (w : V) : ℝ := c w + ∑ g ∈ univ.erase f, a g w

variable (Λ h : V → ℝ) (A : F → Matrix V V ℝ)

/-- The new message from `f` to `v`: the other variables are eliminated. -/
noncomputable def message (m : Messages V F) (f : F) (v : V) : ℝ × ℝ :=
  (-∑ w ∈ univ.erase v, A f v w * solve (A f) (cavity Λ m.1 f) v (fun w => A f w v) w,
   -∑ w ∈ univ.erase v, A f v w * solve (A f) (cavity Λ m.1 f) v (cavity h m.2 f) w)

/-- One step of a schedule: the messages in `U` are renewed, all from the state before the step. -/
noncomputable def update (U : Finset (F × V)) (m : Messages V F) : Messages V F :=
  (fun f v => if (f, v) ∈ U then (message Λ h A m f v).1 else m.1 f v,
   fun f v => if (f, v) ∈ U then (message Λ h A m f v).2 else m.2 f v)

/-- The run of a schedule. Flooding has `U n = univ`; a sequential schedule has one message in each `U n`. -/
noncomputable def run (U : ℕ → Finset (F × V)) (m : Messages V F) : ℕ → Messages V F
  | 0 => m
  | n + 1 => update Λ h A (U n) (run U m n)

/-- The mean of the belief at `v`. -/
noncomputable def mean (m : Messages V F) (v : V) : ℝ := (h v + ∑ f, m.2 f v) / (Λ v + ∑ f, m.1 f v)

/-- The precision matrix of the joint. -/
def joint : Matrix V V ℝ := .of fun w u => if w = u then Λ w else ∑ f, A f w u

/-- The weights `d` make `Λ` dominate the couplings of all factors, taken one by one. -/
def Dominant (d : V → ℝ) : Prop := (∀ w, 0 < d w) ∧ ∀ w, ∑ f, load (A f) d w < Λ w * d w

/-- How far a linear term is from the one that fits the exact mean `x`. -/
def err (x : V → ℝ) (m : Messages V F) (f : F) (v : V) : ℝ :=
  m.2 f v - m.1 f v * x v + ∑ w ∈ univ.erase v, A f v w * x w

variable {Λ h A} {x : V → ℝ} {m : Messages V F} {H T c : ℝ}

omit [DecidableEq F] in
theorem joint_eq (hx : joint Λ A *ᵥ x = h) (w : V) :
    h w = Λ w * x w + ∑ f, ∑ u ∈ univ.erase w, A f w u * x u := by
  rw [← hx, mulVec, dotProduct, ← add_sum_erase _ _ (mem_univ w), sum_comm]
  congr 1
  · simp [joint]
  · refine sum_congr rfl fun u hu => ?_
    simp [joint, (mem_erase.1 hu).1.symm, sum_mul]

/-- The messages stay above minus their load, and below a bound. -/
def InRange (A : F → Matrix V V ℝ) (d : V → ℝ) (H : ℝ) (m : Messages V F) : Prop :=
  ∀ f v, -load (A f) d v ≤ m.1 f v * d v ∧ m.1 f v * d v ≤ H

/-- The error of a message, relative to its own distance from the lower end of the range. -/
def ErrLE (A : F → Matrix V V ℝ) (d x : V → ℝ) (T : ℝ) (m : Messages V F) (f : F) (v : V) : Prop :=
  |err A x m f v| ≤ T * (m.1 f v * d v + load (A f) d v)

theorem cavity_dominant (hm : InRange A d H m) (f : F) (w : V) :
    (Λ w * d w - ∑ g, load (A g) d w) + load (A f) d w ≤ cavity Λ m.1 f w * d w := by
  have h1 := add_sum_erase univ (fun g => load (A g) d w) (mem_univ f)
  have h2 : -∑ g ∈ univ.erase f, load (A g) d w ≤ ∑ g ∈ univ.erase f, m.1 g w * d w := by
    rw [← sum_neg_distrib]; exact sum_le_sum fun g _ => (hm g w).1
  rw [cavity, add_mul, sum_mul]
  linarith

theorem message_spec (hd : Dominant Λ A d) (hx : joint Λ A *ᵥ x = h) (hH : 0 ≤ H) (hm : InRange A d H m)
    (hc0 : 0 ≤ c) (hc : ∀ w, (1 - c) * (Λ w * d w + Fintype.card F * H) ≤ Λ w * d w - ∑ g, load (A g) d w)
    (hc1 : c ≤ 1) (hT : 0 ≤ T) (he : ∀ f v, ErrLE A d x T m f v) (f : F) (v : V) :
    |(message Λ h A m f v).1 * d v| ≤ load (A f) d v ∧
    |(message Λ h A m f v).2 - (message Λ h A m f v).1 * x v + ∑ w ∈ univ.erase v, A f v w * x w| ≤
      c * T * ((message Λ h A m f v).1 * d v + load (A f) d v) := by
  set D := cavity Λ m.1 f with hDdef
  have hgap : ∀ w, 0 < Λ w * d w - ∑ g, load (A g) d w := fun w => sub_pos.2 (hd.2 w)
  have hDge := cavity_dominant (Λ := Λ) hm f
  have hD : ∀ w ≠ v, load (A f) d w < D w * d w := fun w _ => by linarith [hDge w, hgap w]
  have hy := solve_solves hd.1 hD fun w => A f w v
  have hz := solve_solves hd.1 hD (cavity h m.2 f)
  simp only [message]
  rw [← hDdef]
  set y := solve (A f) D v fun w => A f w v
  set z := solve (A f) D v (cavity h m.2 f)
  -- the error of the other variables, `v` held at its exact mean
  set e : V → ℝ := fun w => ∑ g ∈ univ.erase f, err A x m g w with hedef
  set ζ : V → ℝ := fun w => if w = v then 0 else z w - x v * y w - x w with hζdef
  have hζ : Solves (A f) D v e ζ := by
    refine ⟨by simp [hζdef], fun w hw => ?_⟩
    have hvw : v ∈ univ.erase w := mem_erase.2 ⟨hw.symm, mem_univ v⟩
    have h1 : ∑ u ∈ univ.erase w, A f w u * ζ u = ∑ u ∈ univ.erase w, A f w u * z u -
        x v * ∑ u ∈ univ.erase w, A f w u * y u - (∑ u ∈ univ.erase w, A f w u * x u - A f w v * x v) := by
      have h2 := add_sum_erase _ (fun u => A f w u * x u) hvw
      have h3 : ∑ u ∈ univ.erase w, A f w u * ζ u = ∑ u ∈ (univ.erase w).erase v, A f w u * ζ u := by
        rw [← add_sum_erase _ _ hvw]; simp [hζdef]
      have h4 : ∑ u ∈ univ.erase w, A f w u * z u = ∑ u ∈ (univ.erase w).erase v, A f w u * z u := by
        rw [← add_sum_erase _ _ hvw, hz.1]; simp
      have h5 : ∑ u ∈ univ.erase w, A f w u * y u = ∑ u ∈ (univ.erase w).erase v, A f w u * y u := by
        rw [← add_sum_erase _ _ hvw, hy.1]; simp
      rw [h3, h4, h5, ← h2, add_sub_cancel_left, mul_sum, ← sum_sub_distrib, ← sum_sub_distrib]
      refine sum_congr rfl fun u hu => ?_
      simp only [hζdef, ite_eq_right (mem_erase.1 hu).1]
      ring
    have h6 := hz.2 w hw
    have h7 := hy.2 w hw
    have h8 := joint_eq hx w
    rw [← add_sum_erase _ _ (mem_univ f)] at h8
    have h9 : e w = ∑ g ∈ univ.erase f, m.2 g w - (∑ g ∈ univ.erase f, m.1 g w) * x w +
        ∑ g ∈ univ.erase f, ∑ u ∈ univ.erase w, A g w u * x u := by
      simp only [hedef, err, sum_add_distrib, sum_sub_distrib, sum_mul]
    have h10 : D w = Λ w + ∑ g ∈ univ.erase f, m.1 g w := rfl
    have h11 : cavity h m.2 f w = h w + ∑ g ∈ univ.erase f, m.2 g w := rfl
    rw [h1, h9]
    simp only [hζdef, ite_eq_right hw]
    rw [h11, h8] at h6
    have h12 : D w * x w = Λ w * x w + (∑ g ∈ univ.erase f, m.1 g w) * x w := by rw [h10]; ring
    linear_combination h6 - x v * h7 - h12
  have hebound : ∀ w ≠ v, |e w| ≤ c * T * (D w * d w - load (A f) d w) := fun w _ => by
    have h1 := add_sum_erase univ (fun g => load (A g) d w) (mem_univ f)
    have h2 : |e w| ≤ T * (∑ g ∈ univ.erase f, m.1 g w * d w + ∑ g ∈ univ.erase f, load (A g) d w) := by
      rw [← sum_add_distrib, mul_sum]
      exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun g _ => he g w)
    have h3 : ∑ g ∈ univ.erase f, m.1 g w * d w ≤ Fintype.card F * H := by
      refine (sum_le_card_nsmul _ _ H fun g _ => (hm g w).2).trans ?_
      rw [nsmul_eq_mul]
      exact mul_le_mul_of_nonneg_right (by exact_mod_cast card_le_univ _) hH
    have h4 : D w * d w = Λ w * d w + ∑ g ∈ univ.erase f, m.1 g w * d w := by
      rw [hDdef, cavity, add_mul, sum_mul]
    have h5 : (1 - c) * (D w * d w - load (A f) d w) ≤ Λ w * d w - ∑ g, load (A g) d w :=
      (mul_le_mul_of_nonneg_left (by linarith [load_nonneg (A := A f) hd.1 w]) (sub_nonneg.2 hc1)).trans (hc w)
    refine h2.trans ?_
    rw [mul_comm c T, mul_assoc]
    exact mul_le_mul_of_nonneg_left (by linarith) hT
  constructor
  · have h1 := solves_bound_pair hd.1 hD hy (z := 0) (e := 0) ⟨rfl, fun w _ => by simp⟩ zero_le_one
      fun w hw => by simpa using (hD w hw).le
    rw [neg_mul, abs_neg, sum_mul, load]
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun w _ => ?_)
    have h2 := h1 w
    simp only [Pi.zero_apply, abs_zero, zero_add, one_mul] at h2
    rw [abs_mul, abs_mul, abs_of_pos (hd.1 v), mul_assoc, mul_comm |y w|]
    exact mul_le_mul_of_nonneg_left h2 (abs_nonneg _)
  · have h1 := solves_bound_pair hd.1 hD hy hζ (mul_nonneg hc0 hT) hebound
    have h2 : -∑ w ∈ univ.erase v, A f v w * z w - -(∑ w ∈ univ.erase v, A f v w * y w) * x v +
        ∑ w ∈ univ.erase v, A f v w * x w = -∑ w ∈ univ.erase v, A f v w * ζ w := by
      have h3 : ∑ w ∈ univ.erase v, A f v w * ζ w = ∑ w ∈ univ.erase v, A f v w * z w -
          (∑ w ∈ univ.erase v, A f v w * y w) * x v - ∑ w ∈ univ.erase v, A f v w * x w := by
        rw [sum_mul, ← sum_sub_distrib, ← sum_sub_distrib]
        refine sum_congr rfl fun u hu => ?_
        simp only [hζdef, ite_eq_right (mem_erase.1 hu).1]
        ring
      rw [h3]; ring
    rw [h2, abs_neg]
    have h4 : |∑ w ∈ univ.erase v, A f v w * ζ w| ≤
        ∑ w ∈ univ.erase v, (c * T * (|A f v w| * d w) - c * T * (|A f v w| * |y w| * d v)) := by
      refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun w _ => ?_)
      rw [abs_mul]
      have h5 := mul_le_mul_of_nonneg_left (h1 w) (abs_nonneg (A f v w))
      linarith
    refine h4.trans ?_
    rw [sum_sub_distrib, ← mul_sum, ← mul_sum, ← mul_sub]
    refine mul_le_mul_of_nonneg_left ?_ (mul_nonneg hc0 hT)
    have h6 : (∑ w ∈ univ.erase v, A f v w * y w) * d v ≤ ∑ w ∈ univ.erase v, |A f v w| * |y w| * d v := by
      rw [sum_mul]
      refine sum_le_sum fun w _ => mul_le_mul_of_nonneg_right ?_ (hd.1 v).le
      rw [← abs_mul]; exact le_abs_self _
    rw [load]
    linarith

/-- One step: the messages in `U` improve by the factor `c`, and the others do not change. -/
theorem update_spec (hd : Dominant Λ A d) (hx : joint Λ A *ᵥ x = h) (hH : ∀ f v, load (A f) d v ≤ H) (hH0 : 0 ≤ H)
    (hm : InRange A d H m) (hc0 : 0 ≤ c)
    (hc : ∀ w, (1 - c) * (Λ w * d w + Fintype.card F * H) ≤ Λ w * d w - ∑ g, load (A g) d w) (hc1 : c ≤ 1)
    (hT : 0 ≤ T) (he : ∀ f v, ErrLE A d x T m f v) (U : Finset (F × V)) :
    InRange A d H (update Λ h A U m) ∧
      ∀ f v, ((f, v) ∈ U → ErrLE A d x (c * T) (update Λ h A U m) f v) ∧
        ((f, v) ∉ U → ∀ S, ErrLE A d x S m f v → ErrLE A d x S (update Λ h A U m) f v) := by
  have hs := message_spec hd hx hH0 hm hc0 hc hc1 hT he
  refine ⟨fun f v => ?_, fun f v => ⟨fun hU => ?_, fun hU S hS => ?_⟩⟩
  · by_cases hU : (f, v) ∈ U
    · simp only [update, hU, ↓reduceIte]
      obtain ⟨h3, h4⟩ := abs_le.1 (hs f v).1
      exact ⟨h3, h4.trans (hH f v)⟩
    · simpa only [update, hU, ↓reduceIte] using hm f v
  · simpa only [ErrLE, err, update, hU, ↓reduceIte] using (hs f v).2
  · simpa only [ErrLE, err, update, hU, ↓reduceIte] using hS

omit [Fintype F] [DecidableEq F] in
theorem ErrLE.mono (hm : InRange A d H m) {S : ℝ} {f : F} {v : V} (h : ErrLE A d x S m f v) (hST : S ≤ T) :
    ErrLE A d x T m f v :=
  h.trans (mul_le_mul_of_nonneg_right hST (by linarith [(hm f v).1]))

/-- Nonnegative stored precisions, and no stored linear term where the factor has no coupling: for a variable outside
it, and for one inside it whose row of `A f` is zero. -/
def Start (A : F → Matrix V V ℝ) (m : Messages V F) : Prop :=
  ∀ f v, 0 ≤ m.1 f v ∧ ((∀ w ≠ v, A f v w = 0) → m.2 f v = 0)

/-- One bound for finitely many ratios. -/
theorem exists_ratio_bound {ι : Type*} [Fintype ι] {r q : ι → ℝ} (hq : ∀ e, 0 ≤ q e) (h0 : ∀ e, q e = 0 → r e = 0) :
    ∃ T : ℝ, 0 ≤ T ∧ ∀ e, |r e| ≤ T * q e := by
  refine ⟨∑ e, |r e| / q e, sum_nonneg fun e _ => div_nonneg (abs_nonneg _) (hq e), fun e => ?_⟩
  rcases (hq e).eq_or_lt with h | h
  · rw [h0 e h.symm, ← h]; simp
  · rw [← div_le_iff₀ h]
    exact single_le_sum (f := fun e => |r e| / q e) (fun e _ => div_nonneg (abs_nonneg _) (hq e)) (mem_univ e)

/-- What the proof needs of a state: each message is strictly above the lower end of the range, or it is zero and its
factor has no coupling there. -/
def Ready (A : F → Matrix V V ℝ) (d : V → ℝ) (m : Messages V F) : Prop :=
  ∀ f v, 0 < m.1 f v * d v + load (A f) d v ∨ m.1 f v = 0 ∧ m.2 f v = 0 ∧ ∀ w ≠ v, A f v w = 0

omit [Fintype F] [DecidableEq F] in
theorem row_eq_zero (hd : ∀ w, 0 < d w) {f : F} {v : V} (h : load (A f) d v = 0) : ∀ w ≠ v, A f v w = 0 :=
  fun w hw => by
    have h7 := (sum_eq_zero_iff_of_nonneg fun u _ => mul_nonneg (abs_nonneg _) (hd u).le).1 h w
      (mem_erase.2 ⟨hw, mem_univ w⟩)
    exact abs_eq_zero.1 ((mul_eq_zero.1 h7).resolve_right (hd w).ne')

omit [Fintype F] [DecidableEq F] in
theorem Start.ready (hd : ∀ w, 0 < d w) (h₀ : Start A m) : Ready A d m := fun f v => by
  have hl := load_nonneg (A := A f) hd v
  have h3 := mul_nonneg (h₀ f v).1 (hd v).le
  rcases (add_nonneg h3 hl).eq_or_lt with h2 | h2
  · have h4 : load (A f) d v = 0 := by linarith
    have h5 : m.1 f v = 0 := (mul_eq_zero.1 (by linarith : m.1 f v * d v = 0)).resolve_right (hd v).ne'
    exact .inr ⟨h5, (h₀ f v).2 (row_eq_zero hd h4), row_eq_zero hd h4⟩
  · exact .inl h2

omit [DecidableEq F] in
/-- The bounds that a start gives: the range `H`, the factor `c`, and the first error `T`. -/
theorem exists_bounds (hd : Dominant Λ A d) (x : V → ℝ) {m₀ : Messages V F} (h₀ : Ready A d m₀) :
    ∃ H c T : ℝ, 0 ≤ H ∧ (∀ f v, load (A f) d v ≤ H) ∧ InRange A d H m₀ ∧ 0 ≤ c ∧ c < 1 ∧
      (∀ w, (1 - c) * (Λ w * d w + Fintype.card F * H) ≤ Λ w * d w - ∑ g, load (A g) d w) ∧ 0 ≤ T ∧
      ∀ f v, ErrLE A d x T m₀ f v := by
  have hl : ∀ f v, 0 ≤ load (A f) d v := fun f v => load_nonneg hd.1 v
  have hgap : ∀ w, 0 < Λ w * d w - ∑ g, load (A g) d w := fun w => sub_pos.2 (hd.2 w)
  -- the range
  have hr0 : ∀ f v, -load (A f) d v ≤ m₀.1 f v * d v := fun f v => by
    rcases h₀ f v with h1 | ⟨h1, -, -⟩
    · linarith
    · rw [h1]; linarith [hl f v]
  set H := ∑ e : F × V, (load (A e.1) d e.2 + |m₀.1 e.1 e.2 * d e.2|)
  have hHe : ∀ f v, load (A f) d v + |m₀.1 f v * d v| ≤ H := fun f v =>
    single_le_sum (f := fun e : F × V => load (A e.1) d e.2 + |m₀.1 e.1 e.2 * d e.2|)
      (fun e _ => add_nonneg (hl _ _) (abs_nonneg _)) (mem_univ (f, v))
  have hH0 : 0 ≤ H := sum_nonneg fun e _ => add_nonneg (hl _ _) (abs_nonneg _)
  have hH : ∀ f v, load (A f) d v ≤ H := fun f v => by linarith [hHe f v, abs_nonneg (m₀.1 f v * d v)]
  have hm₀ : InRange A d H m₀ := fun f v =>
    ⟨hr0 f v, by linarith [hHe f v, hl f v, le_abs_self (m₀.1 f v * d v)]⟩
  -- the factor
  have hX : ∀ w, 0 ≤ Λ w * d w + Fintype.card F * H := fun w => by
    have h1 : 0 ≤ ∑ g, load (A g) d w := sum_nonneg fun g _ => hl g w
    have h2 : 0 ≤ Fintype.card F * H := by positivity
    linarith [hgap w]
  set B := ∑ w, (Λ w * d w + Fintype.card F * H) / (Λ w * d w - ∑ g, load (A g) d w)
  have hB : 0 ≤ B := sum_nonneg fun w _ => div_nonneg (hX w) (hgap w).le
  set c := 1 - 1 / (1 + B) with hcdef
  have hB1 : 0 < 1 + B := by linarith
  have hc1 : c < 1 := by have : 0 < 1 / (1 + B) := by positivity
                         linarith
  have hc0 : 0 ≤ c := by
    have : 1 / (1 + B) ≤ 1 := by rw [div_le_one hB1]; linarith
    linarith
  have hc : ∀ w, (1 - c) * (Λ w * d w + Fintype.card F * H) ≤ Λ w * d w - ∑ g, load (A g) d w := fun w => by
    have h1 : (Λ w * d w + Fintype.card F * H) / (Λ w * d w - ∑ g, load (A g) d w) ≤ B :=
      single_le_sum (f := fun w => (Λ w * d w + Fintype.card F * H) / (Λ w * d w - ∑ g, load (A g) d w))
        (fun w _ => div_nonneg (hX w) (hgap w).le) (mem_univ w)
    rw [div_le_iff₀ (hgap w)] at h1
    rw [hcdef, sub_sub_cancel, one_div_mul_eq_div, div_le_iff₀ hB1]
    linarith [hgap w]
  -- the first error
  obtain ⟨T, hT, hTe⟩ := exists_ratio_bound (r := fun e : F × V => err A x m₀ e.1 e.2)
    (q := fun e : F × V => m₀.1 e.1 e.2 * d e.2 + load (A e.1) d e.2) (fun e => by linarith [hr0 e.1 e.2]) (by
      rintro ⟨f, v⟩ h2
      simp only at h2 ⊢
      rcases h₀ f v with h1 | ⟨h1, h3, h4⟩
      · linarith
      have h7 : ∑ w ∈ univ.erase v, A f v w * x w = 0 :=
        sum_eq_zero fun w hw => by rw [h4 w (mem_erase.1 hw).1, zero_mul]
      rw [err, h1, h3, h7]
      simp)
  exact ⟨H, c, T, hH0, hH, hm₀, hc0, hc1, hc, hT, fun f v => hTe (f, v)⟩

/-- A run stays in the range, and its errors shrink by `c` in every `N` steps. -/
theorem run_spec (hd : Dominant Λ A d) (hx : joint Λ A *ᵥ x = h) (hH : ∀ f v, load (A f) d v ≤ H) (hH0 : 0 ≤ H)
    (hc0 : 0 ≤ c) (hc1 : c < 1)
    (hc : ∀ w, (1 - c) * (Λ w * d w + Fintype.card F * H) ≤ Λ w * d w - ∑ g, load (A g) d w) (hT : 0 ≤ T)
    {m₀ : Messages V F} (hm₀ : InRange A d H m₀) (he₀ : ∀ f v, ErrLE A d x T m₀ f v)
    {U : ℕ → Finset (F × V)} {N : ℕ} (hU : ∀ n f v, ∃ k < N, (f, v) ∈ U (n + k)) :
    (∀ n, InRange A d H (run Λ h A U m₀ n)) ∧
      ∀ j n, j * N ≤ n → ∀ f v, ErrLE A d x (c ^ j * T) (run Λ h A U m₀ n) f v := by
  -- the runs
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
  · induction j with
    | zero => exact fun n _ f v => by rw [pow_zero, one_mul]; exact (hall n).2 f v
    | succ j ih =>
      intro n hn f v
      rw [Nat.succ_mul] at hn
      obtain ⟨l, rfl⟩ := Nat.exists_eq_add_of_le hn
      have h1 := (hwin _ (mul_nonneg (pow_nonneg hc0 j) hT) (j * N + l) (ih _ (Nat.le_add_right _ _)) N f v).2
        (hU _ f v)
      rw [pow_succ', mul_assoc, show j * N + N + l = j * N + l + N by ring]
      exact h1

/-- The convergence theorem from any state that is `Ready`. -/
theorem means_converge_of_ready (hd : Dominant Λ A d) (hx : joint Λ A *ᵥ x = h) {m₀ : Messages V F} (h₀ : Ready A d m₀)
    {U : ℕ → Finset (F × V)} {N : ℕ} (hU : ∀ n f v, ∃ k < N, (f, v) ∈ U (n + k)) :
    ∃ c K : ℝ, 0 ≤ c ∧ c < 1 ∧ ∀ n v, 0 < Λ v + ∑ f, (run Λ h A U m₀ n).1 f v ∧
      |mean Λ h (run Λ h A U m₀ n) v - x v| ≤ K * c ^ (n / N) := by
  have hgap : ∀ w, 0 < Λ w * d w - ∑ g, load (A g) d w := fun w => sub_pos.2 (hd.2 w)
  obtain ⟨H, c, T, hH0, hH, hm₀, hc0, hc1, hc, hT, he₀⟩ := exists_bounds hd x h₀
  obtain ⟨hrange, hrun⟩ := run_spec hd hx hH hH0 hc0 hc1 hc hT hm₀ he₀ hU
  refine ⟨c, T * ∑ v, d v, hc0, hc1, fun n v => ?_⟩
  have hrn := hrun (n / N) n (Nat.div_mul_le_self n N)
  have hr := hrange n
  generalize run Λ h A U m₀ n = m at hrn hr ⊢
  have hS : 0 ≤ c ^ (n / N) * T := mul_nonneg (pow_nonneg hc0 _) hT
  have hm : InRange A d H m := hr
  have h1 : -∑ f, load (A f) d v ≤ ∑ f, m.1 f v * d v := by
    rw [← sum_neg_distrib]; exact sum_le_sum fun f _ => (hm f v).1
  have h2 : (Λ v + ∑ f, m.1 f v) * d v = Λ v * d v + ∑ f, m.1 f v * d v := by rw [add_mul, sum_mul]
  have hP : 0 < Λ v + ∑ f, m.1 f v := pos_of_mul_pos_left (by rw [h2]; linarith [hgap v]) (hd.1 v).le
  refine ⟨hP, ?_⟩
  have h3 : mean Λ h m v - x v = (∑ f, err A x m f v) / (Λ v + ∑ f, m.1 f v) := by
    rw [mean, div_sub' hP.ne', joint_eq hx v]
    congr 1
    simp only [err, sum_add_distrib, sum_sub_distrib, sum_mul, add_mul]
    ring
  have h4 : |∑ f, err A x m f v| ≤ c ^ (n / N) * T * ((Λ v + ∑ f, m.1 f v) * d v) := by
    have h5 : |∑ f, err A x m f v| ≤ c ^ (n / N) * T * (∑ f, m.1 f v * d v + ∑ f, load (A f) d v) := by
      rw [← sum_add_distrib, mul_sum]
      exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun f _ => hrn f v)
    exact h5.trans (mul_le_mul_of_nonneg_left (by rw [h2]; linarith [hgap v]) hS)
  rw [h3, abs_div, abs_of_pos hP, div_le_iff₀ hP]
  have h5 : d v ≤ ∑ v, d v := single_le_sum (fun w _ => (hd.1 w).le) (mem_univ v)
  calc _ ≤ _ := h4
    _ = c ^ (n / N) * T * (Λ v + ∑ f, m.1 f v) * d v := by ring
    _ ≤ c ^ (n / N) * T * (Λ v + ∑ f, m.1 f v) * ∑ v, d v := mul_le_mul_of_nonneg_left h5 (mul_nonneg hS hP.le)
    _ = _ := by ring

/-- **The means converge to the exact ones**, at a linear rate, whatever the loops, the width of the factors and the
order of the messages, as long as each is renewed once at least in every `N` steps. `hU`
asks this for all pairs `(f, v)`, also those where `f` does not touch `v`. If these start at zero they stay zero, so
a schedule that skips them has the same run as one that renews them. -/
theorem means_converge (hd : Dominant Λ A d) (hx : joint Λ A *ᵥ x = h) {m₀ : Messages V F} (h₀ : Start A m₀)
    {U : ℕ → Finset (F × V)} {N : ℕ} (hU : ∀ n f v, ∃ k < N, (f, v) ∈ U (n + k)) :
    ∃ c K : ℝ, 0 ≤ c ∧ c < 1 ∧ ∀ n v, 0 < Λ v + ∑ f, (run Λ h A U m₀ n).1 f v ∧
      |mean Λ h (run Λ h A U m₀ n) v - x v| ≤ K * c ^ (n / N) :=
  means_converge_of_ready hd hx (h₀.ready hd.1) hU

omit [DecidableEq F] in
/-- **There is exactly one mean** under the condition of the theorem. -/
theorem existsUnique_mean (hd : Dominant Λ A d) (h : V → ℝ) : ∃! x, joint Λ A *ᵥ x = h := by
  have hdet : IsUnit (joint Λ A).det := by
    rw [isUnit_iff_ne_zero]
    intro h0
    obtain ⟨y, hne, hy⟩ := exists_mulVec_eq_zero_iff.2 h0
    obtain ⟨i, hi⟩ := Function.ne_iff.1 hne
    have : Nonempty V := ⟨i⟩
    obtain ⟨o, ho⟩ := Finite.exists_max fun w => |y w| / d w
    set t := |y o| / d o with ht
    have hyt : ∀ w, |y w| ≤ t * d w := fun w => (div_le_iff₀ (hd.1 w)).1 (ho w)
    have ht0 : 0 < t := (div_pos (abs_pos.2 hi) (hd.1 i)).trans_le (ho i)
    have hyo : |y o| = t * d o := by rw [ht, div_mul_cancel₀ _ (hd.1 o).ne']
    have h3 : |∑ f, ∑ u ∈ univ.erase o, A f o u * y u| ≤ t * ∑ f, load (A f) d o := by
      rw [mul_sum]
      refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun f _ => ?_)
      rw [load, mul_sum]
      refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun u _ => ?_)
      rw [mul_left_comm, abs_mul]
      exact mul_le_mul_of_nonneg_left (hyt u) (abs_nonneg _)
    have h4 := joint_eq (h := 0) hy o
    have h5 : |Λ o * y o| ≤ t * ∑ f, load (A f) d o := by
      have h6 : Λ o * y o = -∑ f, ∑ u ∈ univ.erase o, A f o u * y u := by
        rw [Pi.zero_apply] at h4; linarith
      rwa [h6, abs_neg]
    have h7 := mul_le_mul_of_nonneg_right (le_abs_self (Λ o)) (abs_nonneg (y o))
    rw [← abs_mul, hyo] at h7
    nlinarith [mul_lt_mul_of_pos_left (hd.2 o) ht0]
  refine ⟨(joint Λ A)⁻¹ *ᵥ h, ?_, fun y hy => ?_⟩
  · simp only [mulVec_mulVec, mul_nonsing_inv _ hdet, one_mulVec]
  · rw [← hy, mulVec_mulVec, nonsing_inv_mul _ hdet, one_mulVec]

/-! ### Conditions -/

/-- `Λ` on the diagonal, and minus the total size of the couplings of all factors off it. -/
def bound (Λ : V → ℝ) (A : F → Matrix V V ℝ) : Matrix V V ℝ :=
  .of fun w u => if w = u then Λ w else -∑ f, |A f w u|

omit [DecidableEq F] in
/-- Weights exist if `bound Λ A` is positive definite. -/
theorem exists_dominant (hA : ∀ f, (A f).IsSymm) (hp : (bound Λ A).PosDef) : ∃ d, Dominant Λ A d := by
  have hsymm : (bound Λ A).IsSymm := by
    ext i j
    by_cases hij : i = j
    · simp [hij]
    · simp only [transpose_apply, bound, of_apply, hij, Ne.symm hij, ↓reduceIte]
      exact congrArg _ (sum_congr rfl fun f _ => by rw [(hA f).apply i j])
  have hcomp : GaussianPropagation.comparison (bound Λ A) = bound Λ A := by
    ext i j
    by_cases hij : i = j
    · simp [GaussianPropagation.comparison, bound, hij]
    · simp only [GaussianPropagation.comparison, bound, of_apply, hij, ↓reduceIte, abs_neg]
      rw [abs_of_nonneg (sum_nonneg fun f _ => abs_nonneg _)]
  obtain ⟨d, hd0, hd⟩ := GaussianPropagation.WalkSummable.exists_dominant hsymm
    (by rw [GaussianPropagation.WalkSummable, hcomp]; exact hp)
  refine ⟨d, hd0, fun w => ?_⟩
  have h1 := hd w
  have h2 : ∑ k ∈ GaussianPropagation.nbrs (bound Λ A) w, |bound Λ A k w| * d k = ∑ f, load (A f) d w := by
    have h3 : ∑ k ∈ GaussianPropagation.nbrs (bound Λ A) w, |bound Λ A k w| * d k =
        ∑ k ∈ univ.erase w, |bound Λ A k w| * d k :=
      sum_subset (fun k hk => mem_erase.2 ⟨(GaussianPropagation.mem_nbrs.1 hk).1, mem_univ k⟩) fun k hk hk' => by
        have h0 : bound Λ A k w = 0 := by
          by_contra h0
          exact hk' (GaussianPropagation.mem_nbrs.2 ⟨(mem_erase.1 hk).1, h0⟩)
        rw [h0, abs_zero, zero_mul]
    rw [h3]
    simp only [load]
    rw [sum_comm]
    refine sum_congr rfl fun k hk => ?_
    rw [← sum_mul]
    simp only [bound, of_apply, (mem_erase.1 hk).1, ↓reduceIte, abs_neg]
    rw [abs_of_nonneg (sum_nonneg fun f _ => abs_nonneg _)]
    congr 1
    exact sum_congr rfl fun f _ => by rw [(hA f).apply w k]
  rw [h2] at h1
  simpa [bound] using h1

/-- **The condition on the matrix alone.** No variable needs a prior of its own. -/
theorem means_converge_of_posDef (hA : ∀ f, (A f).IsSymm) (hp : (bound Λ A).PosDef) (hx : joint Λ A *ᵥ x = h)
    {m₀ : Messages V F} (h₀ : Start A m₀) {U : ℕ → Finset (F × V)} {N : ℕ}
    (hU : ∀ n f v, ∃ k < N, (f, v) ∈ U (n + k)) :
    ∃ c K : ℝ, 0 ≤ c ∧ c < 1 ∧ ∀ n v, 0 < Λ v + ∑ f, (run Λ h A U m₀ n).1 f v ∧
      |mean Λ h (run Λ h A U m₀ n) v - x v| ≤ K * c ^ (n / N) := by
  obtain ⟨d, hd⟩ := exists_dominant hA hp
  exact means_converge hd hx h₀ hU

/-- The comparison matrix of the factor's precision, `q` on the diagonal and `-|A|` off it, is positive semidefinite.
Linear and constant terms of the factor play no part. -/
def StaysNonneg (q : V → ℝ) (A : Matrix V V ℝ) : Prop :=
  ∀ y : V → ℝ, 0 ≤ ∑ w, q w * y w ^ 2 - ∑ w, ∑ u ∈ univ.erase w, |A w u| * (y w * y u)

omit [DecidableEq F] in
/-- Proper priors `p` and factors that stay nonnegative are enough. -/
theorem posDef_of_factors (hA : ∀ f, (A f).IsSymm) {p : V → ℝ} {q : F → V → ℝ} (hp : ∀ w, 0 < p w)
    (hΛ : ∀ w, Λ w = p w + ∑ f, q f w) (hq : ∀ f, StaysNonneg (q f) (A f)) : (bound Λ A).PosDef := by
  refine Matrix.PosDef.of_dotProduct_mulVec_pos ?_ fun y hy => ?_
  · ext i j
    by_cases hij : i = j
    · simp [bound, hij]
    · simp only [conjTranspose_apply, star_trivial, bound, of_apply, hij, Ne.symm hij, ↓reduceIte]
      exact congrArg _ (sum_congr rfl fun f _ => by rw [(hA f).apply i j])
  simp only [star_trivial]
  have h1 : y ⬝ᵥ bound Λ A *ᵥ y = ∑ w, p w * y w ^ 2 +
      ∑ f, (∑ w, q f w * y w ^ 2 - ∑ w, ∑ u ∈ univ.erase w, |A f w u| * (y w * y u)) := by
    have h2 : ∀ w, y w * (bound Λ A *ᵥ y) w = p w * y w ^ 2 +
        ∑ f, (q f w * y w ^ 2 - ∑ u ∈ univ.erase w, |A f w u| * (y w * y u)) := fun w => by
      have h3 : ∑ u ∈ univ.erase w, bound Λ A w u * y u = -∑ f, ∑ u ∈ univ.erase w, |A f w u| * y u := by
        rw [sum_comm, ← sum_neg_distrib]
        refine sum_congr rfl fun u hu => ?_
        simp only [bound, of_apply, (mem_erase.1 hu).1.symm, ↓reduceIte, neg_mul, sum_mul]
      have h4 : bound Λ A w w = Λ w := by simp [bound]
      rw [mulVec, dotProduct, ← add_sum_erase _ _ (mem_univ w), h3, h4, hΛ, sum_sub_distrib, ← sum_mul, mul_add,
        mul_neg, mul_sum]
      have h5 : ∀ f, y w * ∑ u ∈ univ.erase w, |A f w u| * y u =
          ∑ u ∈ univ.erase w, |A f w u| * (y w * y u) := fun f => by
        rw [mul_sum]; exact sum_congr rfl fun u _ => by ring
      simp only [h5]
      ring
    rw [dotProduct, sum_congr rfl fun w _ => h2 w, sum_add_distrib, sum_comm]
    congr 1
    exact sum_congr rfl fun f _ => sum_sub_distrib ..
  obtain ⟨i, hi⟩ := Function.ne_iff.1 hy
  have h2 : 0 < ∑ w, p w * y w ^ 2 := sum_pos' (fun w _ => mul_nonneg (hp w).le (sq_nonneg _))
    ⟨i, mem_univ i, mul_pos (hp i) (sq_pos_of_ne_zero hi)⟩
  rw [h1]
  linarith [sum_nonneg fun f (_ : f ∈ univ) => hq f y]

/-- A nonnegative factor on two variables always stays nonnegative. -/
theorem pair_factor {q : V → ℝ} {A : Matrix V V ℝ} {i j : V} (hij : i ≠ j) (hA : A.IsSymm) (hq : ∀ w, 0 ≤ q w)
    (hcs : A i j ^ 2 ≤ q i * q j) (h0 : ∀ w u, w ≠ u → ¬(w = i ∧ u = j) → ¬(w = j ∧ u = i) → A w u = 0) :
    StaysNonneg q A := fun y => by
  set g : V → ℝ := fun w => ∑ u ∈ univ.erase w, |A w u| * (y w * y u) with hg
  have hgi : g i = |A i j| * (y i * y j) :=
    sum_eq_single_of_mem j (mem_erase.2 ⟨hij.symm, mem_univ j⟩) fun u hu huj => by
      rw [h0 i u (mem_erase.1 hu).1.symm (fun h => huj h.2) (fun h => hij h.1), abs_zero, zero_mul]
  have hgj : g j = |A i j| * (y j * y i) := by
    rw [← hA.apply i j]
    exact sum_eq_single_of_mem i (mem_erase.2 ⟨hij, mem_univ i⟩) fun u hu hui => by
      rw [h0 j u (mem_erase.1 hu).1.symm (fun h => hij h.1.symm) (fun h => hui h.2), abs_zero, zero_mul]
  have hsum : ∑ w, g w = g i + g j := by
    rw [← sum_pair hij]
    refine (sum_subset (subset_univ _) fun w _ hw => sum_eq_zero fun u hu => ?_).symm
    simp only [mem_insert, mem_singleton, not_or] at hw
    rw [h0 w u (mem_erase.1 hu).1.symm (fun h => hw.1 h.1) (fun h => hw.2 h.1), abs_zero, zero_mul]
  have hq2 : q i * y i ^ 2 + q j * y j ^ 2 ≤ ∑ w, q w * y w ^ 2 := by
    rw [← sum_pair (f := fun w => q w * y w ^ 2) hij]
    exact sum_le_sum_of_subset_of_nonneg (subset_univ _) fun w _ _ => mul_nonneg (hq w) (sq_nonneg _)
  have h1 := GaussianPropagation.factor_nonneg (x := y i) (y := y j) (hq i) (hq j) hcs
  change 0 ≤ _ - ∑ w, g w
  rw [hsum, hgi, hgj]
  linarith [congrArg (fun z => |A i j| * z) (mul_comm (y i) (y j))]

end Lenticulum.ScheduledPropagation
