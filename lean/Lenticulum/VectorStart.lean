import Lenticulum.MinSum
import Lenticulum.VectorPropagation

/-!
# Uninformative messages with vector variables, and how many sweeps they need

`vault/Gaussian Graphs/Loopy Message Passing.md`, "When the means converge". The setting of `VectorPropagation`, with a proper prior on every variable
and factors that are nonnegative quadratic forms. Scalars are the case `E v = ℝ`. The energy of a state `x` is written without the
usual `1/2`: `⟪x, P x⟫ - 2 ⟪r, x⟫`.

* `step_quad`: **the message of `VectorPropagation` is the infimum of `MinSum`**, precision, linear term and constant. So the linear
  terms do not change the precisions.
* `sweep_margin`: after `n + 1` sweeps from flat messages all coupled messages are strictly inside the range of the convergence theorem, if
  `(1 + T) |F| C² rate ^ n P v d v < load f v`. All the numbers are explicit.
* `means_converge_from`: so every run is inside the range after `n + 1` rounds of any fair schedule, from every start with nonnegative physical
  precisions, and its means converge.
* `run_margin`: the entry into the range for the actual run, as an inequality.
* `mean_error_le_of_margin`: the error from the entry on, `S * c ^ (k / N) * d v`, with an explicit rate and the errors of the messages at the entry in `S`.
* `means_converge_of_priors`: such an `n` always exists.
* `means_converge_of_margin`: it is enough to run flooding from flat messages until it is inside the range; then every start and every
  fair schedule is inside it after as many rounds.
* `means_converge_of_gain`: a bound that does not compare the factors with the priors. If `k` sweeps from flat messages reach the part `θ` of `k`
  sweeps from the own shares, the gap shrinks by `1 - θ` in every `k` sweeps, since a sweep is concave in the messages (`MinSum.iterate_gain`).
-/

open Finset

namespace Lenticulum.VectorPropagation

variable {V F : Type*} [Fintype V] [DecidableEq V] [Fintype F] [DecidableEq F] {E : V → Type*}
  [∀ v, NormedAddCommGroup (E v)] [∀ v, InnerProductSpace ℝ (E v)]

/-- The quadratic form of a factor with the diagonal blocks `q` and the couplings `A`. -/
noncomputable def form (q : ∀ w, E w →ₗ[ℝ] E w) (A : ∀ w u, E u →L[ℝ] E w) (y : ∀ w, E w) : ℝ :=
  ∑ w, (inner ℝ (y w) (q w (y w)) + ∑ u ∈ univ.erase w, inner ℝ (y w) (A w u (y u)))

/-- Proper priors `p`, and factors that are nonnegative quadratic forms with the diagonal blocks `q f`. -/
structure HasPriors (Λ p : ∀ w, E w →ₗ[ℝ] E w) (q : F → ∀ w, E w →ₗ[ℝ] E w) (A : F → ∀ w u, E u →L[ℝ] E w) : Prop where
  adjoint : ∀ f w u, w ≠ u → ∀ x y, inner ℝ x (A f w u y) = inner ℝ (A f u w x) y
  symm_prior : ∀ w x y, inner ℝ x (p w y) = inner ℝ (p w x) y
  symm_share : ∀ f w x y, inner ℝ x (q f w y) = inner ℝ (q f w x) y
  pos : ∀ w x, x ≠ 0 → 0 < inner ℝ x (p w x)
  diag : ∀ w, Λ w = p w + ∑ f, q f w
  nonneg : ∀ f y, 0 ≤ form (q f) (A f) y

/-! ### One factor -/

section Factor

variable {A : ∀ w u, E u →L[ℝ] E w} {q C : ∀ w, E w →ₗ[ℝ] E w} {v : V}

/-- The precision of a factor with the cavities `C` added on all variables but `v`. -/
noncomputable def full (A : ∀ w u, E u →L[ℝ] E w) (q C : ∀ w, E w →ₗ[ℝ] E w) (v : V) (y : ∀ w, E w) (w : V) : E w :=
  (if w = v then q w (y w) else q w (y w) + C w (y w)) + ∑ u ∈ univ.erase w, A w u (y u)

theorem full_of_ne {w : V} (hw : w ≠ v) (y : ∀ w, E w) :
    full A q C v y w = (q w + C w) (y w) + ∑ u ∈ univ.erase w, A w u (y u) := by
  rw [full, ite_eq_right hw, LinearMap.add_apply]

theorem full_add (y z : ∀ w, E w) (w : V) : full A q C v (y + z) w = full A q C v y w + full A q C v z w := by
  simp only [full, Pi.add_apply, map_add, sum_add_distrib]
  split_ifs <;> abel

theorem sum_full_self (y : ∀ w, E w) : ∑ w, inner ℝ (y w) (full A q C v y w) =
    form q A y + ∑ w ∈ univ.erase v, inner ℝ (y w) (C w (y w)) := by
  have h1 : ∑ w ∈ univ.erase v, inner ℝ (y w) (C w (y w)) = ∑ w, if w = v then 0 else inner ℝ (y w) (C w (y w)) := by
    rw [← add_sum_erase _ _ (mem_univ v)]
    simp only [↓reduceIte, zero_add]
    exact sum_congr rfl fun w hw => by simp [(mem_erase.1 hw).1]
  rw [h1, form, ← sum_add_distrib]
  refine sum_congr rfl fun w _ => ?_
  rw [full, inner_add_right, inner_sum]
  split_ifs
  · ring
  · rw [inner_add_right]; ring

theorem sum_full_comm (hA : ∀ w u, w ≠ u → ∀ x y, inner ℝ x (A w u y) = inner ℝ (A u w x) y)
    (hq : ∀ w x y, inner ℝ x (q w y) = inner ℝ (q w x) y) (hC : ∀ w x y, inner ℝ x (C w y) = inner ℝ (C w x) y)
    (y z : ∀ w, E w) : ∑ w, inner ℝ (z w) (full A q C v y w) = ∑ w, inner ℝ (y w) (full A q C v z w) := by
  simp only [full, inner_add_right, inner_sum, sum_add_distrib]
  congr 1
  · refine sum_congr rfl fun w _ => ?_
    split_ifs
    · rw [hq, real_inner_comm]
    · rw [inner_add_right, inner_add_right, hq, hC, real_inner_comm, real_inner_comm (C w (z w))]
  · rw [sum_comm' (s' := fun u => univ.erase u) (t' := univ) (by simp [ne_comm])]
    refine sum_congr rfl fun u _ => sum_congr rfl fun w hw => ?_
    rw [hA w u (mem_erase.1 hw).1, real_inner_comm]

theorem solves_unique (hf : ∀ y, 0 ≤ form q A y) (hC : ∀ w x, x ≠ 0 → 0 < inner ℝ x (C w x)) {y : ∀ w, E w}
    (hy : Solves A (fun w => q w + C w) v 0 y) : y = 0 := by
  have h1 : ∑ w, inner ℝ (y w) (full A q C v y w) = 0 := sum_eq_zero fun w _ => by
    by_cases hw : w = v
    · subst hw; rw [hy.held, inner_zero_left]
    · rw [full_of_ne hw, hy.eq w hw, Pi.zero_apply, inner_zero_right]
  have h0 : ∀ w x, 0 ≤ inner ℝ x (C w x) := fun w x => by
    by_cases h : x = 0
    · simp [h]
    · exact (hC w x h).le
  rw [sum_full_self] at h1
  have h2 : ∀ w ∈ univ.erase v, 0 ≤ inner ℝ (y w) (C w (y w)) := fun w _ => h0 w _
  have h3 := (sum_eq_zero_iff_of_nonneg h2).1 (by linarith [hf y, sum_nonneg h2])
  ext w
  by_cases hw : w = v
  · subst hw; exact hy.held
  · by_contra h
    exact (hC w _ h).ne' (h3 w (mem_erase.2 ⟨hw, mem_univ w⟩))

/-- **Completing the square.** If `z` satisfies the equations of the other variables, it minimises. -/
theorem le_of_full_eq (hA : ∀ w u, w ≠ u → ∀ x y, inner ℝ x (A w u y) = inner ℝ (A u w x) y)
    (hq : ∀ w x y, inner ℝ x (q w y) = inner ℝ (q w x) y) (hC : ∀ w x y, inner ℝ x (C w y) = inner ℝ (C w x) y)
    (hf : ∀ y, 0 ≤ form q A y) (hC0 : ∀ w x, 0 ≤ inner ℝ x (C w x)) {g z : ∀ w, E w}
    (hz : ∀ w ≠ v, full A q C v z w = g w) (y : ∀ w, E w) (hy : y v = z v) :
    ∑ w, inner ℝ (z w) (full A q C v z w) - 2 * ∑ w ∈ univ.erase v, inner ℝ (g w) (z w) ≤
      ∑ w, inner ℝ (y w) (full A q C v y w) - 2 * ∑ w ∈ univ.erase v, inner ℝ (g w) (y w) := by
  obtain ⟨δ, rfl⟩ : ∃ δ, y = z + δ := ⟨y - z, by abel⟩
  have hδ : δ v = 0 := by simpa using hy
  have h1 : ∑ w, inner ℝ (δ w) (full A q C v z w) = ∑ w ∈ univ.erase v, inner ℝ (g w) (δ w) := by
    rw [← add_sum_erase _ _ (mem_univ v), hδ, inner_zero_left, zero_add]
    exact sum_congr rfl fun w hw => by rw [hz w (mem_erase.1 hw).1, real_inner_comm]
  have h2 := sum_full_comm (v := v) hA hq hC δ z
  have h3 : 0 ≤ ∑ w, inner ℝ (δ w) (full A q C v δ w) := by
    rw [sum_full_self]; exact add_nonneg (hf δ) (sum_nonneg fun w _ => hC0 w _)
  simp only [full_add, Pi.add_apply, inner_add_left, inner_add_right, sum_add_distrib]
  rw [h2, h1]
  linarith

variable [∀ v, FiniteDimensional ℝ (E v)]

theorem solve_solves_of_unique {D : ∀ w, E w →ₗ[ℝ] E w} (hu : ∀ y, Solves A D v 0 y → y = 0) (r : ∀ w, E w) :
    Solves A D v r (solve A D v r) := by
  have h1 : IsUnit (reduced A D v) := by
    rw [LinearMap.isUnit_iff_ker_eq_bot, LinearMap.ker_eq_bot']
    intro y hy
    exact hu y (solves_iff.2 (by rw [hy]; ext w; by_cases h : w = v <;> simp [h]))
  refine solves_iff.2 ?_
  rw [solve, ← mul_apply_eq_comp, Ring.mul_inverse_cancel _ h1, one_apply_eq_self]

/-- The conditions on the diagonal blocks under which a factor can be eliminated. -/
structure Good (A : ∀ w u, E u →L[ℝ] E w) (q C : ∀ w, E w →ₗ[ℝ] E w) : Prop where
  adjoint : ∀ w u, w ≠ u → ∀ x y, inner ℝ x (A w u y) = inner ℝ (A u w x) y
  symm_share : ∀ w x y, inner ℝ x (q w y) = inner ℝ (q w x) y
  symm_cavity : ∀ w x y, inner ℝ x (C w y) = inner ℝ (C w x) y
  nonneg : ∀ y, 0 ≤ form q A y
  pos : ∀ w x, x ≠ 0 → 0 < inner ℝ x (C w x)

omit [∀ v, FiniteDimensional ℝ (E v)] in
theorem Good.cavity_nonneg (hG : Good A q C) (w : V) (x : E w) : 0 ≤ inner ℝ x (C w x) := by
  by_cases h : x = 0
  · simp [h]
  · exact (hG.pos w x h).le

theorem Good.solves (hG : Good A q C) (v : V) (r : ∀ w, E w) :
    Solves A (fun w => q w + C w) v r (solve A (fun w => q w + C w) v r) :=
  solve_solves_of_unique (fun _ => solves_unique hG.nonneg hG.pos) r

theorem Good.sum_respond (hG : Good A q C) (r s : ∀ w, E w) (hs : Solves A (fun w => q w + C w) v r s) (x : E v) :
    ∑ w ∈ univ.erase v, inner ℝ (r w) (respond A (fun w => q w + C w) v x w) =
      inner ℝ x (∑ w ∈ univ.erase v, A v w (s w)) := by
  have hy := hG.solves v fun w => A w v x
  rw [← respond_apply] at hy
  set y := respond A (fun w => q w + C w) v x
  have h1 := sum_full_comm (v := v) hG.adjoint hG.symm_share hG.symm_cavity s y
  rw [← add_sum_erase _ _ (mem_univ v), ← add_sum_erase _ (fun w => inner ℝ (s w) _) (mem_univ v), hy.held, hs.held,
    inner_zero_left, inner_zero_left, zero_add, zero_add] at h1
  rw [inner_sum]
  refine Eq.trans (sum_congr rfl fun w hw => ?_) (h1.trans (sum_congr rfl fun w hw => ?_))
  · rw [full_of_ne (mem_erase.1 hw).1, hs.eq w (mem_erase.1 hw).1, real_inner_comm]
  · rw [full_of_ne (mem_erase.1 hw).1, hy.eq w (mem_erase.1 hw).1, hG.adjoint v w (mem_erase.1 hw).1.symm, real_inner_comm]

/-- The minimum over the other variables, with linear terms `g` on them, and that it is one. -/
theorem Good.isLeast (hG : Good A q C) (g : ∀ w, E w) (x : E v) :
    IsLeast (Set.range fun y : ∀ w, E w => form q A (Function.update y v x) + ∑ w ∈ univ.erase v, inner ℝ (y w) (C w (y w)) -
        2 * ∑ w ∈ univ.erase v, inner ℝ (g w) (y w))
      (inner ℝ x (q v x - ∑ w ∈ univ.erase v, A v w (respond A (fun w => q w + C w) v x w)) +
        2 * inner ℝ x (∑ w ∈ univ.erase v, A v w (solve A (fun w => q w + C w) v g w)) -
        ∑ w ∈ univ.erase v, inner ℝ (g w) (solve A (fun w => q w + C w) v g w)) := by
  have hs := hG.solves v g
  have hy := hG.solves v fun w => A w v x
  rw [← respond_apply] at hy
  have h0 := hG.sum_respond g _ hs x
  set s := solve A (fun w => q w + C w) v g
  set y := respond A (fun w => q w + C w) v x
  set z : ∀ w, E w := Function.update (s - y) v x with hzdef
  have hzv : z v = x := by simp [hzdef]
  have hzw : ∀ w ≠ v, z w = s w - y w := fun w hw => by simp [hzdef, hw]
  have hz : ∀ w ≠ v, full A q C v z w = g w := fun w hw => by
    have hvw : v ∈ univ.erase w := mem_erase.2 ⟨hw.symm, mem_univ v⟩
    have h1 : ∑ u ∈ univ.erase w, A w u (z u) =
        A w v x + (∑ u ∈ univ.erase w, A w u (s u) - ∑ u ∈ univ.erase w, A w u (y u)) := by
      rw [← sum_sub_distrib, ← add_sum_erase _ _ hvw, ← add_sum_erase _ (fun u => A w u (s u) - A w u (y u)) hvw, hzv, hs.held,
        hy.held, sub_self, zero_add]
      congr 1
      exact sum_congr rfl fun u hu => by rw [hzw u (mem_erase.1 hu).1, map_sub]
    have h2 := hs.eq w hw
    have h3 := hy.eq w hw
    rw [full_of_ne hw, h1, hzw w hw, map_sub, ← h2, ← h3]
    abel
  have hvv : full A q C v z v = q v x + (∑ w ∈ univ.erase v, A v w (s w) - ∑ w ∈ univ.erase v, A v w (y w)) := by
    rw [full, ite_eq_left rfl, hzv, ← sum_sub_distrib]
    congr 1
    exact sum_congr rfl fun u hu => by rw [hzw u (mem_erase.1 hu).1, map_sub]
  have hcost : ∀ u : ∀ w, E w, form q A (Function.update u v x) + ∑ w ∈ univ.erase v, inner ℝ (u w) (C w (u w)) -
      2 * ∑ w ∈ univ.erase v, inner ℝ (g w) (u w) =
      ∑ w, inner ℝ (Function.update u v x w) (full A q C v (Function.update u v x) w) -
        2 * ∑ w ∈ univ.erase v, inner ℝ (g w) (Function.update u v x w) := fun u => by
    rw [sum_full_self]
    congr 2
    · exact sum_congr rfl fun w hw => by rw [Function.update_of_ne (mem_erase.1 hw).1]
    · exact sum_congr rfl fun w hw => by rw [Function.update_of_ne (mem_erase.1 hw).1]
  have hval : ∑ w, inner ℝ (z w) (full A q C v z w) - 2 * ∑ w ∈ univ.erase v, inner ℝ (g w) (z w) =
      inner ℝ x (q v x - ∑ w ∈ univ.erase v, A v w (y w)) + 2 * inner ℝ x (∑ w ∈ univ.erase v, A v w (s w)) -
        ∑ w ∈ univ.erase v, inner ℝ (g w) (s w) := by
    have h1 : ∑ w ∈ univ.erase v, inner ℝ (z w) (full A q C v z w) = ∑ w ∈ univ.erase v, inner ℝ (g w) (z w) :=
      sum_congr rfl fun w hw => by rw [hz w (mem_erase.1 hw).1, real_inner_comm]
    have h2 : ∑ w ∈ univ.erase v, inner ℝ (g w) (z w) =
        ∑ w ∈ univ.erase v, inner ℝ (g w) (s w) - ∑ w ∈ univ.erase v, inner ℝ (g w) (y w) := by
      rw [← sum_sub_distrib]
      exact sum_congr rfl fun w hw => by rw [hzw w (mem_erase.1 hw).1, inner_sub_right]
    rw [← add_sum_erase _ _ (mem_univ v), h1, hzv, hvv, h2, h0]
    simp only [inner_add_right, inner_sub_right]
    ring
  have hlow : ∀ u : ∀ w, E w, inner ℝ x (q v x - ∑ w ∈ univ.erase v, A v w (y w)) +
      2 * inner ℝ x (∑ w ∈ univ.erase v, A v w (s w)) - ∑ w ∈ univ.erase v, inner ℝ (g w) (s w) ≤
      form q A (Function.update u v x) + ∑ w ∈ univ.erase v, inner ℝ (u w) (C w (u w)) -
        2 * ∑ w ∈ univ.erase v, inner ℝ (g w) (u w) := fun u => by
    rw [hcost, ← hval]
    exact le_of_full_eq hG.adjoint hG.symm_share hG.symm_cavity hG.nonneg hG.cavity_nonneg hz _ (by simp [hzv])
  refine ⟨⟨z, ?_⟩, by rintro _ ⟨u, rfl⟩; exact hlow u⟩
  have h1 : Function.update z v x = z := by rw [← hzv, Function.update_eq_self]
  simp only
  rw [hcost, h1, hval]

end Factor

/-! ### The link to the infimum -/

variable {Λ p : ∀ w, E w →ₗ[ℝ] E w} {q : F → ∀ w, E w →ₗ[ℝ] E w} {A : F → ∀ w u, E u →L[ℝ] E w}
  {h : ∀ w, E w} {l d : V → ℝ} {x : ∀ w, E w} {m : Messages F E}

/-- The graph of Gaussian energies: `h₀` and `r f` are the linear terms of the priors and the factors. -/
noncomputable def quadGraph (p : ∀ w, E w →ₗ[ℝ] E w) (q : F → ∀ w, E w →ₗ[ℝ] E w) (A : F → ∀ w u, E u →L[ℝ] E w)
    (h₀ : ∀ w, E w) (r : F → ∀ w, E w) : MinSum.Graph F E where
  scope _ := univ
  prior v x := inner ℝ x (p v x) - 2 * inner ℝ (h₀ v) x
  factor f y := form (q f) (A f) y - 2 * ∑ w, inner ℝ (r f w) (y w)
  factor_congr f y z h := by rw [funext fun v => h v (mem_univ v)]

/-- The physical messages of a state, as functions: the factor's own share is added. `e` are constants. -/
noncomputable def quad (q : F → ∀ w, E w →ₗ[ℝ] E w) (r : F → ∀ w, E w) (e : F → V → ℝ) (m : Messages F E) (f : F) (v : V)
    (x : E v) : ℝ := inner ℝ x ((m.1 f v + q f v) x) - 2 * inner ℝ (m.2 f v + r f v) x + e f v

/-- The physical precisions are symmetric and nonnegative. -/
def Physical (q : F → ∀ w, E w →ₗ[ℝ] E w) (m : Messages F E) : Prop :=
  ∀ f v, (∀ x y, inner ℝ x ((m.1 f v + q f v) y) = inner ℝ ((m.1 f v + q f v) x) y) ∧ ∀ x, 0 ≤ inner ℝ x ((m.1 f v + q f v) x)

/-- What the priors and the physical messages of the other factors add on `w`. -/
def others (p : ∀ w, E w →ₗ[ℝ] E w) (q : F → ∀ w, E w →ₗ[ℝ] E w) (m : Messages F E) (f : F) (w : V) : E w →ₗ[ℝ] E w :=
  p w + ∑ g ∈ univ.erase f, (m.1 g w + q g w)

omit [Fintype V] [DecidableEq V] in
theorem inner_others (m : Messages F E) (f : F) (w : V) (x y : E w) : inner ℝ x (others p q m f w y) =
    inner ℝ x (p w y) + ∑ g ∈ univ.erase f, inner ℝ x ((m.1 g w + q g w) y) := by
  rw [others, LinearMap.add_apply, inner_add_right, LinearMap.sum_apply, inner_sum]

theorem HasPriors.good (hG : HasPriors Λ p q A) (hm : Physical q m) (f : F) : Good (A f) (q f) (others p q m f) where
  adjoint := hG.adjoint f
  symm_share := hG.symm_share f
  symm_cavity w x y := by
    rw [real_inner_comm y (others p q m f w x), inner_others, inner_others, hG.symm_prior, real_inner_comm y (p w x)]
    congr 1
    refine sum_congr rfl fun g _ => ?_
    rw [(hm g w).1, real_inner_comm]
  nonneg := hG.nonneg f
  pos w x hx := by
    rw [inner_others]
    exact add_pos_of_pos_of_nonneg (hG.pos w x hx) (sum_nonneg fun g _ => (hm g w).2 x)

theorem HasPriors.cavity_eq (hG : HasPriors Λ p q A) (m : Messages F E) (f : F) :
    cavityPrecision Λ m f = fun w => q f w + others p q m f w := funext fun w => by
  rw [cavityPrecision, others, hG.diag, ← add_sum_erase _ _ (mem_univ f), sum_add_distrib]
  abel

variable [∀ v, FiniteDimensional ℝ (E v)]

omit [∀ v, FiniteDimensional ℝ (E v)] in
theorem message_fst_apply (m : Messages F E) (f : F) (v : V) (x : E v) : (message Λ h A m f v).1 x =
    -∑ w ∈ univ.erase v, A f v w (respond (A f) (cavityPrecision Λ m f) v x w) := by
  simp [message, LinearMap.sum_apply]

omit [∀ v, FiniteDimensional ℝ (E v)] in
/-- The cost whose infimum is the message, as a quadratic function of the other variables. -/
theorem cost_quad {h₀ : ∀ w, E w} {r : F → ∀ w, E w} (hh : ∀ w, h w = h₀ w + ∑ f, r f w) (e : F → V → ℝ) (m : Messages F E)
    (f : F) (v : V) (x : E v) (y : ∀ w, E w) : MinSum.cost (quadGraph p q A h₀ r) (quad q r e m) f v x y =
      (form (q f) (A f) (Function.update y v x) + ∑ w ∈ univ.erase v, inner ℝ (y w) (others p q m f w (y w)) -
        2 * ∑ w ∈ univ.erase v, inner ℝ (cavityLinear h m f w) (y w)) +
      (∑ w ∈ univ.erase v, ∑ g ∈ univ.erase f, e g w - 2 * inner ℝ (r f v) x) := by
  have h1 : ∀ w y, MinSum.cavity (quadGraph p q A h₀ r) (quad q r e m) f w y =
      inner ℝ y (others p q m f w y) - 2 * inner ℝ (cavityLinear h m f w - r f w) y + ∑ g ∈ univ.erase f, e g w := fun w y => by
    have h2 : (univ.filter fun g : F => g ≠ f ∧ w ∈ (quadGraph p q A h₀ r).scope g) = univ.erase f := by
      ext g; simp [quadGraph]
    have h3 : cavityLinear h m f w - r f w = h₀ w + ∑ g ∈ univ.erase f, (m.2 g w + r g w) := by
      rw [cavityLinear, hh, ← add_sum_erase _ _ (mem_univ f), sum_add_distrib]; abel
    rw [MinSum.cavity, h2, h3, inner_others, inner_add_left, sum_inner]
    simp only [quadGraph, quad, sum_add_distrib, sum_sub_distrib, ← mul_sum]
    ring
  unfold MinSum.cost
  simp only [h1]
  have h4 : (quadGraph p q A h₀ r).scope f = univ := rfl
  have h5 : ∑ w, inner ℝ (r f w) (Function.update y v x w) =
      inner ℝ (r f v) x + ∑ w ∈ univ.erase v, inner ℝ (r f w) (y w) := by
    rw [← add_sum_erase _ _ (mem_univ v), Function.update_self]
    congr 1
    exact sum_congr rfl fun w hw => by rw [Function.update_of_ne (mem_erase.1 hw).1]
  rw [h4]
  change form (q f) (A f) _ - 2 * ∑ w, inner ℝ (r f w) (Function.update y v x w) + _ = _
  rw [h5]
  simp only [inner_sub_left, sum_add_distrib, sum_sub_distrib, ← mul_sum]
  ring

/-- **The message is the infimum over the other variables**, with its linear term and its constant. In particular its precision does
not depend on any linear term. -/
theorem step_quad (hG : HasPriors Λ p q A) {h₀ : ∀ w, E w} {r : F → ∀ w, E w} (hh : ∀ w, h w = h₀ w + ∑ f, r f w)
    (e : F → V → ℝ) (hm : Physical q m) (f : F) (v : V) (x : E v) :
    MinSum.step (quadGraph p q A h₀ r) (quad q r e m) f v x =
      inner ℝ x (((message Λ h A m f v).1 + q f v) x) - 2 * inner ℝ ((message Λ h A m f v).2 + r f v) x +
        (∑ w ∈ univ.erase v, ∑ g ∈ univ.erase f, e g w - ∑ w ∈ univ.erase v,
          inner ℝ (cavityLinear h m f w) (solve (A f) (cavityPrecision Λ m f) v (cavityLinear h m f) w)) := by
  have hg := hG.good hm f
  have h2 := cost_quad (A := A) (p := p) (q := q) hh e m f v x
  have h3 := (hg.isLeast (cavityLinear h m f) x).csInf_eq
  have hbdd : BddBelow (Set.range fun y : ∀ w, E w => form (q f) (A f) (Function.update y v x) +
      ∑ w ∈ univ.erase v, inner ℝ (y w) (others p q m f w (y w)) -
        2 * ∑ w ∈ univ.erase v, inner ℝ (cavityLinear h m f w) (y w)) := (hg.isLeast (cavityLinear h m f) x).bddBelow
  unfold MinSum.step
  simp only [h2]
  rw [← ciInf_add hbdd]
  unfold iInf
  rw [h3, ← hG.cavity_eq, LinearMap.add_apply, message_fst_apply]
  have h6 : (message Λ h A m f v).2 =
      -∑ w ∈ univ.erase v, A f v w (solve (A f) (cavityPrecision Λ m f) v (cavityLinear h m f) w) := rfl
  rw [h6, inner_add_left, inner_neg_left, real_inner_comm x (∑ w ∈ univ.erase v, _), inner_add_right, inner_neg_right,
    inner_sub_right]
  ring

/-- The precisions alone, as functions. -/
noncomputable def quad₀ (q : F → ∀ w, E w →ₗ[ℝ] E w) (m : Messages F E) (f : F) (v : V) (x : E v) : ℝ :=
  inner ℝ x ((m.1 f v + q f v) x)

theorem step_quad₀ (hG : HasPriors Λ p q A) (h : ∀ w, E w) (hm : Physical q m) (f : F) (v : V) (x : E v) :
    MinSum.step (quadGraph p q A 0 0) (quad₀ q m) f v x = inner ℝ x (((message Λ h A m f v).1 + q f v) x) := by
  have h1 := step_quad (h := 0) (m := (m.1, 0)) (h₀ := 0) (r := 0) hG (fun w => by simp) (fun _ _ => 0) hm f v x
  have h2 : quad q 0 (fun _ _ => 0) (m.1, 0) = quad₀ q m := by ext f v x; simp [quad, quad₀]
  have h3 : cavityLinear (0 : ∀ w, E w) ((m.1, 0) : Messages F E) f = 0 := by ext w; simp [cavityLinear]
  have h4 : (message Λ 0 A ((m.1, 0) : Messages F E) f v).2 = 0 := by
    have h5 : solve (A f) (cavityPrecision Λ ((m.1, 0) : Messages F E) f) v (0 : ∀ w, E w) = 0 := by simp [solve]
    simp only [message, h3, h5, Pi.zero_apply, map_zero, sum_const_zero, neg_zero]
  have h5 : (message Λ 0 A ((m.1, 0) : Messages F E) f v).1 = (message Λ h A m f v).1 := rfl
  rw [h2, h3, h4, h5] at h1
  simpa using h1

theorem Physical.message (hG : HasPriors Λ p q A) (h : ∀ w, E w) (hm : Physical q m) (f : F) (v : V) :
    (∀ x y, inner ℝ x (((message Λ h A m f v).1 + q f v) y) = inner ℝ (((message Λ h A m f v).1 + q f v) x) y) ∧
      ∀ x, 0 ≤ inner ℝ x (((message Λ h A m f v).1 + q f v) x) := by
  have hg := hG.good hm f
  constructor
  · intro x y
    have hs : ∀ z : E v, Solves (A f) (fun w => q f w + others p q m f w) v (fun w => A f w v z)
        (respond (A f) (fun w => q f w + others p q m f w) v z) := fun z => by rw [respond_apply]; exact hg.solves v _
    have h1 := hg.sum_respond _ _ (hs y) x
    have h2 := hg.sum_respond _ _ (hs x) y
    have h3 : ∑ w ∈ univ.erase v, inner ℝ (A f w v y) (respond (A f) (fun w => q f w + others p q m f w) v x w) =
        inner ℝ y (∑ w ∈ univ.erase v, A f v w (respond (A f) (fun w => q f w + others p q m f w) v x w)) := by
      rw [inner_sum]
      exact sum_congr rfl fun w hw => (hG.adjoint f v w (mem_erase.1 hw).1.symm _ _).symm
    rw [LinearMap.add_apply, LinearMap.add_apply, message_fst_apply, message_fst_apply, hG.cavity_eq, inner_add_right,
      inner_add_left, inner_neg_right, inner_neg_left, ← h1, h3, real_inner_comm y, hG.symm_share]
  · intro x
    rw [← step_quad₀ hG h hm f v x]
    refine Real.iInf_nonneg fun y => add_nonneg ?_ (sum_nonneg fun w _ => add_nonneg ?_ (sum_nonneg fun g _ => (hm g w).2 _))
    · simpa [quadGraph] using hG.nonneg f _
    · by_cases h0 : y w = 0
      · simp [quadGraph, h0]
      · simpa [quadGraph] using (hG.pos w _ h0).le

theorem Physical.run (hG : HasPriors Λ p q A) (h : ∀ w, E w) (hm : Physical q m) (U : ℕ → Finset (F × V)) (n : ℕ) :
    Physical q (run Λ h A U m n) := by
  induction n with
  | zero => exact hm
  | succ n ih =>
    intro f v
    simp only [VectorPropagation.run, update]
    split_ifs
    · exact Physical.message hG h ih f v
    · exact ih f v

/-- Flooding iterates `MinSum.step`. -/
theorem quad₀_flooding (hG : HasPriors Λ p q A) (h : ∀ w, E w) (hm : Physical q m) (n : ℕ) :
    quad₀ q (run Λ h A (fun _ => univ) m n) = (MinSum.step (quadGraph p q A 0 0))^[n] (quad₀ q m) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [Function.iterate_succ_apply', ← ih]
    ext f v x
    rw [step_quad₀ hG h (hm.run hG h _ n)]
    simp [quad₀, run, update]

/-! ### Every schedule is ahead of flooding from flat messages -/

/-- The comparison state: physical precision zero, stored linear term zero. With linear terms `r` in the factors its physical messages are
`-2 ⟪r f v, x⟫ + e f v`, so it is uninformative only where `r = 0`; the constant physical message is stored as `(-q, -r)`. Both have the same precisions, and only
these are compared. The convergence theorems allow any linear terms in the start, so they cover the constant messages too. -/
def flat (q : F → ∀ w, E w →ₗ[ℝ] E w) : Messages F E := (fun f v => -q f v, fun _ _ => 0)

omit [Fintype V] [DecidableEq V] [Fintype F] [DecidableEq F] [∀ v, FiniteDimensional ℝ (E v)] in
theorem physical_flat (q : F → ∀ w, E w →ₗ[ℝ] E w) : Physical q (flat q) := fun f v => by simp [flat]

omit [∀ v, FiniteDimensional ℝ (E v)] in
theorem form_update_zero (q : ∀ w, E w →ₗ[ℝ] E w) (A : ∀ w u, E u →L[ℝ] E w) (v : V) (x : E v) :
    form q A (Function.update 0 v x) = inner ℝ x (q v x) := by
  rw [form, ← add_sum_erase _ _ (mem_univ v)]
  have h1 : ∀ w ≠ v, Function.update (0 : ∀ w, E w) v x w = 0 := fun w hw => by simp [hw]
  rw [sum_eq_zero (s := univ.erase v) fun w hw => by simp [h1 w (mem_erase.1 hw).1],
    sum_eq_zero fun u hu => by simp [h1 u (mem_erase.1 hu).1]]
  simp

omit [DecidableEq F] [∀ v, FiniteDimensional ℝ (E v)] in
theorem HasPriors.proper (hG : HasPriors Λ p q A) {C : ℝ} (hC : ∀ f v x, inner ℝ x (q f v x) ≤ C * inner ℝ x (p v x)) :
    MinSum.Proper (quadGraph p q A 0 0) C where
  prior_nonneg v x := by
    by_cases h0 : x = 0
    · simp [quadGraph, h0]
    · simpa [quadGraph] using (hG.pos v x h0).le
  prior_zero v := by simp [quadGraph]
  factor_nonneg f y := by simpa [quadGraph] using hG.nonneg f y
  factor_le f v x := by simpa [quadGraph, form_update_zero] using hC f v x

omit [DecidableEq F] [∀ v, FiniteDimensional ℝ (E v)] in
theorem HasPriors.bounded_flat (hG : HasPriors Λ p q A) {C : ℝ} (hC0 : 0 ≤ C) :
    MinSum.Bounded (quadGraph p q A 0 0) C (quad₀ q (flat q)) := fun f v x => by
  have h1 : quad₀ q (flat q) f v x = 0 := by simp [quad₀, flat]
  rw [h1]
  refine ⟨le_rfl, mul_nonneg hC0 ?_⟩
  by_cases h0 : x = 0
  · simp [quadGraph, h0]
  · simpa [quadGraph] using (hG.pos v x h0).le

/-- After `j` rounds of `N` steps the precisions of any run are at least those of `j` sweeps from flat messages. -/
theorem flooding_le_run (hG : HasPriors Λ p q A) {C : ℝ} (hC0 : 0 ≤ C)
    (hC : ∀ f v x, inner ℝ x (q f v x) ≤ C * inner ℝ x (p v x)) (hm : Physical q m) {U : ℕ → Finset (F × V)} {N : ℕ}
    (hU : ∀ n f v, ∃ k < N, (f, v) ∈ U (n + k)) (j : ℕ) : ∀ n, j * N ≤ n → ∀ f v x,
      quad₀ q (run Λ 0 A (fun _ => univ) (flat q) j) f v x ≤ quad₀ q (run Λ h A U m n) f v x := by
  have hP := hG.proper hC
  set z := fun j => run Λ 0 A (fun _ => univ) (flat q) j with hz
  have hzP : ∀ j, Physical q (z j) := fun j => (physical_flat q).run hG 0 _ j
  have hzB : ∀ j, MinSum.Bounded (quadGraph p q A 0 0) C (quad₀ q (z j)) := fun j => by
    simp only [hz]
    rw [quad₀_flooding hG 0 (physical_flat q)]
    exact MinSum.bounded_iterate hP (hG.bounded_flat hC0) j
  have hz1 : ∀ j f v, (z (j + 1)).1 f v = (message Λ 0 A (z j) f v).1 := fun j f v => by simp [hz, run, update]
  have hnew : ∀ j (m' : Messages F E), Physical q m' → (∀ f v x, quad₀ q (z j) f v x ≤ quad₀ q m' f v x) → ∀ f v x,
      quad₀ q (z (j + 1)) f v x ≤ inner ℝ x (((message Λ h A m' f v).1 + q f v) x) := fun j m' hm' hle f v x => by
    have h1 := MinSum.step_mono hP (hzB j) hle f v x
    rw [step_quad₀ hG 0 (hzP j), step_quad₀ hG h hm'] at h1
    simpa only [quad₀, hz1] using h1
  have hmono : ∀ j f v x, quad₀ q (z j) f v x ≤ quad₀ q (z (j + 1)) f v x := fun j => by
    induction j with
    | zero =>
      intro f v x
      have h1 : quad₀ q (z 0) f v x = 0 := by simp [quad₀, hz, run, flat]
      rw [h1]; exact (hzP 1 f v).2 x
    | succ j ih =>
      intro f v x
      have h1 := hnew j (z (j + 1)) (hzP _) ih f v x
      have h2 : (message Λ h A (z (j + 1)) f v).1 = (z (j + 2)).1 f v := by rw [hz1]; rfl
      rwa [h2] at h1
  have hrun := fun n => hm.run hG h U n
  induction j with
  | zero =>
    intro n _ f v x
    have h1 : quad₀ q (run Λ 0 A (fun _ => univ) (flat q) 0) f v x = 0 := by simp [quad₀, run, flat]
    rw [h1]; exact (hrun n f v).2 x
  | succ j ih =>
    have hwin : ∀ n, j * N ≤ n → ∀ k f v x, (∃ i < k, (f, v) ∈ U (n + i)) →
        quad₀ q (z (j + 1)) f v x ≤ quad₀ q (run Λ h A U m (n + k)) f v x := fun n hn k => by
      induction k with
      | zero => exact fun f v x ⟨i, hi, _⟩ => absurd hi (Nat.not_lt_zero i)
      | succ k ihk =>
        intro f v x ⟨i, hi, hiU⟩
        change _ ≤ quad₀ q (update Λ h A (U (n + k)) (run Λ h A U m (n + k))) f v x
        by_cases hfv : (f, v) ∈ U (n + k)
        · have h1 := hnew j _ (hrun _) (ih (n + k) (by omega)) f v x
          simpa only [quad₀, update, hfv, ↓reduceIte] using h1
        · have h1 := ihk f v x ⟨i, by
            rcases Nat.lt_succ_iff_lt_or_eq.1 hi with h4 | rfl
            · exact h4
            · exact absurd hiU hfv, hiU⟩
          simpa only [quad₀, update, hfv, ↓reduceIte] using h1
    intro n hn f v x
    rw [Nat.succ_mul] at hn
    obtain ⟨i, rfl⟩ := Nat.exists_eq_add_of_le hn
    have h1 := hwin (j * N + i) (Nat.le_add_right _ _) N f v x (hU _ f v)
    rwa [show j * N + i + N = j * N + N + i by ring] at h1

/-! ### How many sweeps are enough -/

/-- A new message is inside the range by a fixed factor: `T` compares the couplings with the gap of the dominance condition. -/
theorem message_inside (hd : Dominant Λ A l d) {T : ℝ} (hT0 : 0 ≤ T)
    (hT : ∀ f w v, w ≠ v → ‖A f w v‖ * d v ≤ T * (l w * d w - ∑ g, load (A g) d w))
    (hm : ∀ f v p, ‖p‖ = 1 → -load (A f) d v ≤ d v * inner ℝ p (m.1 f v p)) (f : F) (v : V) (p : E v) (hp : ‖p‖ = 1) :
    |d v * inner ℝ p ((message Λ h A m f v).1 p)| ≤ T / (1 + T) * load (A f) d v := by
  have hT1 : 0 < 1 + T := by linarith
  have hs0 : 0 ≤ T / (1 + T) := div_nonneg hT0 hT1.le
  have hge : ∀ w p, ‖p‖ = 1 → (l w * d w - ∑ g, load (A g) d w) + load (A f) d w ≤
      d w * inner ℝ p (cavityPrecision Λ m f w p) := fun w p hp => by
    have h1 := add_sum_erase univ (fun g => load (A g) d w) (mem_univ f)
    have h2 : -∑ g ∈ univ.erase f, load (A g) d w ≤ ∑ g ∈ univ.erase f, d w * inner ℝ p (m.1 g w p) := by
      rw [← sum_neg_distrib]; exact sum_le_sum fun g _ => hm g w p hp
    rw [inner_cavity]
    linarith [hd.lt w hp]
  have hD : ∀ w ≠ v, ∀ p, ‖p‖ = 1 → load (A f) d w < d w * inner ℝ p (cavityPrecision Λ m f w p) := fun w _ p hp => by
    linarith [hge w p hp, hd.load_lt w]
  have hy := solve_solves hd.pos hD fun w => A f w v (d v • p)
  rw [← respond_apply] at hy
  have h1 := hy.bound hd.pos hs0 hD fun w hw p' hp' => by
    have h2 := (le_abs_self _).trans (inner_le_norm_mul hp' (A f w v) (d v • p))
    rw [norm_smul, hp, mul_one, Real.norm_of_nonneg (hd.pos v).le] at h2
    have h3 : T / (1 + T) * (l w * d w - ∑ g, load (A g) d w) ≤
        T / (1 + T) * (d w * inner ℝ p' (cavityPrecision Λ m f w p') - load (A f) d w) :=
      mul_le_mul_of_nonneg_left (by linarith [hge w p' hp']) hs0
    have h4 : ‖A f w v‖ * d v ≤ T / (1 + T) * (l w * d w - ∑ g, load (A g) d w) + T / (1 + T) * (‖A f w v‖ * d v) := by
      have h5 : T / (1 + T) * (l w * d w - ∑ g, load (A g) d w) + T / (1 + T) * (‖A f w v‖ * d v) =
          (T * (l w * d w - ∑ g, load (A g) d w) + T * (‖A f w v‖ * d v)) / (1 + T) := by ring
      rw [h5, le_div_iff₀ hT1]
      linarith [hT f w v hw]
    linarith
  have h2 : d v * inner ℝ p ((message Λ h A m f v).1 p) =
      -inner ℝ p (∑ w ∈ univ.erase v, A f v w (respond (A f) (cavityPrecision Λ m f) v (d v • p) w)) := by
    rw [← inner_smul_right, ← map_smul, message_fst_apply, inner_neg_right]
  rw [h2, abs_neg, inner_sum, load, mul_sum]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun w _ => ?_)
  refine (inner_le_norm_mul hp _ _).trans ?_
  rw [mul_left_comm]
  exact mul_le_mul_of_nonneg_left (h1 w) (norm_nonneg _)

/-- A positive definite form dominates every other one, in finite dimension. -/
theorem exists_dominates {W : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W] [FiniteDimensional ℝ W] {p : W →ₗ[ℝ] W}
    (hp : ∀ x, x ≠ 0 → 0 < inner ℝ x (p x)) (a : W →ₗ[ℝ] W) : ∃ C, 0 ≤ C ∧ ∀ x, inner ℝ x (a x) ≤ C * inner ℝ x (p x) := by
  obtain ⟨B, hB, hBa⟩ := exists_form_le a
  have hscale : ∀ (b : W →ₗ[ℝ] W) (x : W), x ≠ 0 → inner ℝ x (b x) = ‖x‖ ^ 2 * inner ℝ (‖x‖⁻¹ • x) (b (‖x‖⁻¹ • x)) :=
    fun b x hx => by
      have := norm_ne_zero_iff.2 hx
      rw [map_smul, real_inner_smul_left, real_inner_smul_right]; field_simp
  have hunit : ∀ x : W, x ≠ 0 → ‖‖x‖⁻¹ • x‖ = 1 := fun x hx => by
    rw [norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ (norm_ne_zero_iff.2 hx)]
  by_cases hne : ∃ x : W, x ≠ 0
  · obtain ⟨x₀, hx₀⟩ := hne
    have hc : Continuous fun x : W => inner ℝ x (p x) := continuous_id.inner p.continuous_of_finiteDimensional
    obtain ⟨u, hu, hmin⟩ := (isCompact_sphere (0 : W) 1).exists_isMinOn ⟨‖x₀‖⁻¹ • x₀, by simp [hunit x₀ hx₀]⟩ hc.continuousOn
    have hu1 : ‖u‖ = 1 := by simpa using hu
    have hc0 : 0 < inner ℝ u (p u) := hp u fun h => by simp [h] at hu1
    refine ⟨B / inner ℝ u (p u), div_nonneg hB hc0.le, fun x => ?_⟩
    by_cases hx : x = 0
    · simp [hx]
    have h1 : inner ℝ u (p u) ≤ inner ℝ (‖x‖⁻¹ • x) (p (‖x‖⁻¹ • x)) := hmin (by simp [hunit x hx])
    rw [hscale a x hx, hscale p x hx, mul_left_comm]
    refine mul_le_mul_of_nonneg_left ((hBa _ (hunit x hx)).trans ?_) (sq_nonneg _)
    rw [div_mul_eq_mul_div, le_div_iff₀ hc0]
    exact mul_le_mul_of_nonneg_left h1 hB
  · push Not at hne
    exact ⟨0, le_rfl, fun x => by simp [hne x]⟩

omit [DecidableEq F] in
theorem HasPriors.exists_share_bound (hG : HasPriors Λ p q A) :
    ∃ C, 0 ≤ C ∧ ∀ f v x, inner ℝ x (q f v x) ≤ C * inner ℝ x (p v x) := by
  choose C₁ hC₁ hC₁q using fun e : F × V => exists_dominates (hG.pos e.2) (q e.1 e.2)
  obtain ⟨C, hC0, hC₂⟩ := exists_upper C₁
  refine ⟨C, hC0, fun f v x => (hC₁q (f, v) x).trans (mul_le_mul_of_nonneg_right (hC₂ (f, v)) ?_)⟩
  by_cases h0 : x = 0
  · simp [h0]
  · exact (hG.pos v x h0).le

/-- The state in which every message is the factor's own share. -/
def own : Messages F E := (fun _ _ => 0, fun _ _ => 0)

omit [DecidableEq F] [∀ v, FiniteDimensional ℝ (E v)] in
theorem HasPriors.share_nonneg (hG : HasPriors Λ p q A) (f : F) (v : V) (x : E v) : 0 ≤ inner ℝ x (q f v x) := by
  have h1 := hG.nonneg f (Function.update 0 v x)
  rwa [form_update_zero] at h1

omit [DecidableEq F] [∀ v, FiniteDimensional ℝ (E v)] in
theorem HasPriors.physical_own (hG : HasPriors Λ p q A) : Physical q (own : Messages F E) := fun f v =>
  ⟨fun x y => by simpa [own] using hG.symm_share f v x y, fun x => by simpa [own] using hG.share_nonneg f v x⟩

omit [Fintype V] [DecidableEq V] [Fintype F] [DecidableEq F] [∀ v, FiniteDimensional ℝ (E v)] in
theorem quad₀_own (q : F → ∀ w, E w →ₗ[ℝ] E w) (f : F) (v : V) (x : E v) : quad₀ q own f v x = inner ℝ x (q f v x) := by
  simp [quad₀, own]

omit [DecidableEq F] [∀ v, FiniteDimensional ℝ (E v)] in
theorem HasPriors.bounded_own (hG : HasPriors Λ p q A) {C : ℝ} (hC : ∀ f v x, inner ℝ x (q f v x) ≤ C * inner ℝ x (p v x)) :
    MinSum.Bounded (quadGraph p q A 0 0) C (quad₀ q own) := fun f v x => by
  rw [quad₀_own]
  exact ⟨hG.share_nonneg f v x, by simpa [quadGraph] using hC f v x⟩

/-- Flooding from the own shares is inside the range by `load / (1 + T)` after every sweep. -/
theorem own_margin (hd : Dominant Λ A l d) {T : ℝ} (hT0 : 0 ≤ T)
    (hT : ∀ f w v, w ≠ v → ‖A f w v‖ * d v ≤ T * (l w * d w - ∑ g, load (A g) d w)) (n : ℕ) (f : F) (v : V) (u : E v)
    (hu : ‖u‖ = 1) :
    load (A f) d v / (1 + T) ≤ d v * inner ℝ u ((run Λ 0 A (fun _ => univ) own (n + 1)).1 f v u) + load (A f) d v := by
  have hT1 : 0 < 1 + T := by linarith
  have hl : ∀ f v, 0 ≤ load (A f) d v := fun f v => load_nonneg hd.pos v
  have hin : ∀ n f v p, ‖p‖ = 1 → -load (A f) d v ≤ d v * inner ℝ p ((run Λ 0 A (fun _ => univ) own n).1 f v p) := fun n => by
    induction n with
    | zero => exact fun f v p _ => by simp [run, own, hl f v]
    | succ n ih =>
      intro f v p hp
      have h1 := message_inside (h := 0) hd hT0 hT ih f v p hp
      have h2 : T / (1 + T) * load (A f) d v ≤ load (A f) d v :=
        mul_le_of_le_one_left (hl f v) ((div_le_one hT1).2 (by linarith))
      simp only [run, update, mem_univ, ↓reduceIte]
      linarith [(abs_le.1 h1).1]
  have h1 := message_inside (h := 0) hd hT0 hT (hin n) f v u hu
  have h2 : (run Λ 0 A (fun _ => univ) own (n + 1)).1 f v = (message Λ 0 A (run Λ 0 A (fun _ => univ) own n) f v).1 := by
    simp [run, update]
  rw [← h2] at h1
  have h9 : load (A f) d v / (1 + T) = load (A f) d v - T / (1 + T) * load (A f) d v := by field_simp; ring
  rw [h9]
  linarith [(abs_le.1 h1).1]

/-- **After `n + 1` sweeps from flat messages** every message is above the lower end of the range by a known amount. The amount is positive as
soon as `(1 + T) |F| C² rate ^ n P v d v < load`. -/
theorem sweep_margin (hG : HasPriors Λ p q A) (hd : Dominant Λ A l d) {C T : ℝ} {P : V → ℝ} (hC0 : 0 ≤ C)
    (hC : ∀ f v x, inner ℝ x (q f v x) ≤ C * inner ℝ x (p v x)) (hT0 : 0 ≤ T)
    (hT : ∀ f w v, w ≠ v → ‖A f w v‖ * d v ≤ T * (l w * d w - ∑ g, load (A g) d w))
    (hPv : ∀ v u, ‖u‖ = 1 → inner ℝ u (p v u) ≤ P v) (n : ℕ) (f : F) (v : V) (u : E v) (hu : ‖u‖ = 1) :
    load (A f) d v / (1 + T) - Fintype.card F * C * MinSum.rate F C ^ n * (C * P v) * d v ≤
      d v * inner ℝ u ((run Λ 0 A (fun _ => univ) (flat q) (n + 1)).1 f v u) + load (A f) d v := by
  have hP := hG.proper hC
  have h1 := own_margin hd hT0 hT n f v u hu
  have h3 := MinSum.iterate_le_mul hC0 hP (hG.bounded_own hC) (hG.bounded_flat hC0) n f v u
  have h4 := (MinSum.bounded_iterate hP (hG.bounded_flat hC0) (n + 1) f v u).2
  rw [← quad₀_flooding hG 0 hG.physical_own, ← quad₀_flooding hG 0 (physical_flat q)] at h3
  rw [← quad₀_flooding hG 0 (physical_flat q)] at h4
  have h5 : quad₀ q (run Λ 0 A (fun _ => univ) (flat q) (n + 1)) f v u ≤ C * P v := by
    refine h4.trans (mul_le_mul_of_nonneg_left ?_ hC0)
    simpa [quadGraph] using hPv v u hu
  set ε := Fintype.card F * C * MinSum.rate F C ^ n
  have hε : 0 ≤ ε := mul_nonneg (by positivity) (pow_nonneg (MinSum.rate_nonneg hC0) n)
  have h6 := mul_le_mul_of_nonneg_left h5 hε
  have h7 : quad₀ q (run Λ 0 A (fun _ => univ) own (n + 1)) f v u - ε * (C * P v) ≤
      quad₀ q (run Λ 0 A (fun _ => univ) (flat q) (n + 1)) f v u := by linarith
  simp only [quad₀, LinearMap.add_apply, inner_add_right] at h7
  have h8 := mul_le_mul_of_nonneg_left h7 (hd.pos v).le
  linarith

/-- **The bound without the prior.** If `k` sweeps from flat messages reach the part `θ` of `k` sweeps from the own shares, `k * m` sweeps from flat
messages are inside the range by a known amount. `Q` bounds the own shares. The amount is positive if
`(1 - θ) ^ m * ((1 + T) * Q f v * d v - T * load) < load`. -/
theorem sweep_margin_of_gain (hG : HasPriors Λ p q A) (hd : Dominant Λ A l d) {T θ : ℝ} {Q : F → V → ℝ} (hT0 : 0 ≤ T)
    (hT : ∀ f w v, w ≠ v → ‖A f w v‖ * d v ≤ T * (l w * d w - ∑ g, load (A g) d w))
    (hQ : ∀ f v u, ‖u‖ = 1 → inner ℝ u (q f v u) ≤ Q f v) (h0 : 0 ≤ θ) (h1 : θ ≤ 1) {k m : ℕ} (hk : 0 < k) (hm : 0 < m)
    (hθ : ∀ f v x, θ * quad₀ q (run Λ 0 A (fun _ => univ) own k) f v x ≤
      quad₀ q (run Λ 0 A (fun _ => univ) (flat q) k) f v x) (f : F) (v : V) (u : E v) (hu : ‖u‖ = 1) :
    (load (A f) d v - (1 - θ) ^ m * ((1 + T) * Q f v * d v - T * load (A f) d v)) / (1 + T) ≤
      d v * inner ℝ u ((run Λ 0 A (fun _ => univ) (flat q) (k * m)).1 f v u) + load (A f) d v := by
  obtain ⟨C, hC0, hC⟩ := hG.exists_share_bound
  have hP := hG.proper hC
  have hT1 : 0 < 1 + T := by linarith
  have hflat : quad₀ q (flat q) = fun _ _ _ => 0 := by ext f v x; simp [quad₀, flat]
  have hdec : ∀ f v x, MinSum.step (quadGraph p q A 0 0) (quad₀ q own) f v x ≤ quad₀ q own f v x := fun f v x => by
    refine (MinSum.step_le_cost hP (hG.bounded_own hC) f v x 0).trans_eq ?_
    simp [MinSum.cost, MinSum.cavity, quadGraph, form_update_zero, quad₀_own]
  simp only [quad₀_flooding hG 0 hG.physical_own, quad₀_flooding hG 0 (physical_flat q), hflat] at hθ
  have h2 := MinSum.iterate_gain hC0 hP (hG.bounded_own hC) hdec h0 h1 hθ m f v u
  rw [← hflat, ← quad₀_flooding hG 0 hG.physical_own, ← quad₀_flooding hG 0 (physical_flat q)] at h2
  obtain ⟨n, hn⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.mul_pos hk hm).ne'
  have h3 := own_margin hd hT0 hT n f v u hu
  rw [← Nat.succ_eq_add_one, ← hn] at h3
  simp only [quad₀, LinearMap.add_apply, inner_add_right] at h2
  set r := (1 - θ) ^ m
  have hr0 : 0 ≤ r := pow_nonneg (by linarith) m
  have hr1 : r ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
  set a := inner ℝ u ((run Λ 0 A (fun _ => univ) own (k * m)).1 f v u)
  set z := inner ℝ u ((run Λ 0 A (fun _ => univ) (flat q) (k * m)).1 f v u)
  set s := inner ℝ u (q f v u)
  set ρ := load (A f) d v
  have h4 := mul_le_mul_of_nonneg_left h2 (hd.pos v).le
  have h5 := mul_le_mul_of_nonneg_left h3 (by linarith : 0 ≤ 1 - r)
  have h6 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (hQ f v u hu) (hd.pos v).le) hr0
  have h7 : (ρ - r * ((1 + T) * Q f v * d v - T * ρ)) / (1 + T) = (1 - r) * (ρ / (1 + T)) + r * ρ - r * (Q f v * d v) := by
    field_simp; ring
  rw [h7]
  linarith

omit [∀ v, FiniteDimensional ℝ (E v)] in
theorem run_add (Λ : ∀ w, E w →ₗ[ℝ] E w) (h : ∀ w, E w) (A : F → ∀ w u, E u →L[ℝ] E w) (U : ℕ → Finset (F × V))
    (m : Messages F E) (n k : ℕ) : run Λ h A U m (n + k) = run Λ h A (fun i => U (n + i)) (run Λ h A U m n) k := by
  induction k with
  | zero => rfl
  | succ k ih => rw [← add_assoc]; simp only [run]; rw [ih]

omit [∀ v, FiniteDimensional ℝ (E v)] in
/-- A message without couplings is zero once it has been renewed. -/
theorem run_eq_zero {f : F} {v : V} (h0 : ∀ w ≠ v, A f v w = 0) (U : ℕ → Finset (F × V)) (m : Messages F E) (n : ℕ)
    (hn : ∃ i < n, (f, v) ∈ U i) : (run Λ h A U m n).1 f v = 0 ∧ (run Λ h A U m n).2 f v = 0 := by
  induction n with
  | zero => obtain ⟨i, hi, _⟩ := hn; exact absurd hi (Nat.not_lt_zero i)
  | succ n ih =>
    have h1 : ∀ (m' : Messages F E), message Λ h A m' f v = (0, 0) := fun m' => by
      simp only [message, Prod.mk.injEq, neg_eq_zero]
      constructor <;> exact sum_eq_zero fun w hw => by rw [h0 w (mem_erase.1 hw).1]; simp
    simp only [run, update]
    split_ifs with hfv
    · rw [h1]; exact ⟨rfl, rfl⟩
    · obtain ⟨i, hi, hiU⟩ := hn
      refine ih ⟨i, ?_, hiU⟩
      rcases Nat.lt_succ_iff_lt_or_eq.1 hi with h4 | rfl
      · exact h4
      · exact absurd hiU hfv

/-- **The entry into the range, for the actual run.** A lower bound `ν` for the coupled messages after `j` sweeps of flooding from flat messages holds from
round `j` on for every start with nonnegative physical precisions, any linear terms and every fair schedule. `sweep_margin` and `sweep_margin_of_gain`
give such bounds. -/
theorem run_margin (hG : HasPriors Λ p q A) (hd : ∀ v, 0 < d v) {f : F} {v : V} {ν : ℝ} {j : ℕ}
    (hν : ∀ u, ‖u‖ = 1 → ν ≤ d v * inner ℝ u ((run Λ 0 A (fun _ => univ) (flat q) j).1 f v u) + load (A f) d v)
    (hm : Physical q m) {U : ℕ → Finset (F × V)} {N : ℕ} (hU : ∀ n f v, ∃ k < N, (f, v) ∈ U (n + k)) {n : ℕ} (hn : j * N ≤ n)
    (u : E v) (hu : ‖u‖ = 1) : ν ≤ d v * inner ℝ u ((run Λ h A U m n).1 f v u) + load (A f) d v := by
  obtain ⟨C, hC0, hC⟩ := hG.exists_share_bound
  have h2 := flooding_le_run (h := h) hG hC0 hC hm hU j n hn f v u
  simp only [quad₀, LinearMap.add_apply, inner_add_right] at h2
  have h3 := mul_le_mul_of_nonneg_left (le_of_add_le_add_right h2) (hd v).le
  linarith [hν u hu]

omit [∀ v, FiniteDimensional ℝ (E v)] in
/-- A renewed message has at most the factor's own share of the precision, so what is stored is not positive. -/
theorem step_quad₀_le (hG : HasPriors Λ p q A) (hm : Physical q m) (f : F) (v : V) (x : E v) :
    MinSum.step (quadGraph p q A 0 0) (quad₀ q m) f v x ≤ inner ℝ x (q f v x) := by
  refine (ciInf_le ⟨0, ?_⟩ 0).trans_eq ?_
  · rintro _ ⟨y, rfl⟩
    refine add_nonneg ?_ (sum_nonneg fun w _ => add_nonneg ?_ (sum_nonneg fun g _ => (hm g w).2 _))
    · simpa [quadGraph] using hG.nonneg f _
    · by_cases h0 : y w = 0
      · simp [quadGraph, h0]
      · simpa [quadGraph] using (hG.pos w _ h0).le
  · simp [MinSum.cost, MinSum.cavity, quadGraph, form_update_zero, quad₀]

theorem run_nonpos (hG : HasPriors Λ p q A) (h : ∀ w, E w) (hm : Physical q m) (U : ℕ → Finset (F × V)) (f : F) (v : V) (u : E v)
    (n : ℕ) (hn : ∃ i < n, (f, v) ∈ U i) : inner ℝ u ((run Λ h A U m n).1 f v u) ≤ 0 := by
  induction n with
  | zero => obtain ⟨i, hi, _⟩ := hn; exact absurd hi (Nat.not_lt_zero i)
  | succ n ih =>
    simp only [run, update]
    split_ifs with hfv
    · have h1 := step_quad₀_le hG (hm.run hG h U n) f v u
      rw [step_quad₀ hG h (hm.run hG h U n), LinearMap.add_apply, inner_add_right] at h1
      linarith
    · obtain ⟨i, hi, hiU⟩ := hn
      refine ih ⟨i, ?_, hiU⟩
      rcases Nat.lt_succ_iff_lt_or_eq.1 hi with h4 | rfl
      · exact h4
      · exact absurd hiU hfv

/-- **The error after the entry into the range, with its constants.** Suppose `j` sweeps of flooding from flat messages are inside the range, by
`ν f v`. Take any start with nonnegative physical precisions and any fair schedule. If the messages after round `j` have errors of at most
`S * ν f v`, the mean of `v` is off by at most `S * c ^ (k / N) * d v` after `k` more steps. The rate `c` is any number that satisfies `hc`. It depends on
the couplings and `Λ` only: not on the start, the schedule or the linear terms, nor on `j`.

`err` is taken at the exact solution `x`, so `S` needs `x` or an independent bound of it: the test of the precisions alone gives no tolerance for stopping.
`hj` is needed: before its first renewal a message without a coupling can hold any linear term, which `hν` and `hSe` do not see. -/
theorem mean_error_le_of_margin (hG : HasPriors Λ p q A) (hd : Dominant Λ A l d) (hx : IsMean Λ h A x) {ν : F → V → ℝ} {j : ℕ}
    (hj : 0 < j) (hν : ∀ f v, load (A f) d v ≠ 0 → 0 < ν f v ∧ ∀ u, ‖u‖ = 1 →
      ν f v ≤ d v * inner ℝ u ((run Λ 0 A (fun _ => univ) (flat q) j).1 f v u) + load (A f) d v)
    {H c S : ℝ} (hH0 : 0 ≤ H) (hH : ∀ f v, load (A f) d v ≤ H) (hc0 : 0 ≤ c) (hc1 : c < 1)
    (hc : ∀ w, (1 - c) * (l w * d w + Fintype.card F * H) ≤ l w * d w - ∑ g, load (A g) d w)
    (hm : Physical q m) {U : ℕ → Finset (F × V)} {N : ℕ} (hU : ∀ n f v, ∃ k < N, (f, v) ∈ U (n + k)) (hS : 0 ≤ S)
    (hSe : ∀ f v, load (A f) d v ≠ 0 → ‖err A x (run Λ h A U m (j * N)) f v‖ ≤ S * ν f v) (k : ℕ) (v : V) :
    ‖mean Λ h (run Λ h A U m (j * N + k)) v - x v‖ ≤ S * c ^ (k / N) * d v := by
  set M := run Λ h A U m (j * N) with hM
  have hren : ∀ f v, ∃ i < j * N, (f, v) ∈ U i := fun f v => by
    obtain ⟨k, hk, hkU⟩ := hU 0 f v
    rw [zero_add] at hkU
    exact ⟨k, hk.trans_le (Nat.le_mul_of_pos_left N hj), hkU⟩
  have hzero : ∀ f v, load (A f) d v = 0 → M.1 f v = 0 ∧ err A x M f v = 0 := fun f v hl => by
    have h4 : ∀ w ≠ v, A f v w = 0 := fun w hw => by
      have h7 := (sum_eq_zero_iff_of_nonneg fun u _ => mul_nonneg (norm_nonneg _) (hd.pos u).le).1 hl w
        (mem_erase.2 ⟨hw, mem_univ w⟩)
      exact norm_eq_zero.1 ((mul_eq_zero.1 h7).resolve_right (hd.pos w).ne')
    obtain ⟨h1, h2⟩ := run_eq_zero (Λ := Λ) (h := h) h4 U m (j * N) (hren f v)
    have h7 : ∑ w ∈ univ.erase v, A f v w (x w) = 0 :=
      sum_eq_zero fun w hw => by rw [h4 w (mem_erase.1 hw).1]; rfl
    exact ⟨h1, by rw [err, h1, h2, h7]; simp⟩
  have hmargin : ∀ f v, load (A f) d v ≠ 0 → ∀ u, ‖u‖ = 1 → ν f v ≤ d v * inner ℝ u (M.1 f v u) + load (A f) d v :=
    fun f v hl u hu => run_margin hG hd.pos (hν f v hl).2 hm hU le_rfl u hu
  have hr : InRange A d H M := fun f v u hu => by
    refine ⟨?_, (mul_nonpos_of_nonneg_of_nonpos (hd.pos v).le (run_nonpos hG h hm U f v u _ (hren f v))).trans hH0⟩
    by_cases hl : load (A f) d v = 0
    · simp [hl, (hzero f v hl).1]
    · linarith [hmargin f v hl u hu, (hν f v hl).1]
  have he : ∀ f v, ErrLE A d x S M f v := fun f v u hu => by
    by_cases hl : load (A f) d v = 0
    · simp [hl, hzero f v hl]
    have h1 := real_inner_le_norm u (err A x M f v)
    rw [hu, one_mul] at h1
    exact (h1.trans (hSe f v hl)).trans (mul_le_mul_of_nonneg_left (hmargin f v hl u hu) hS)
  rw [run_add]
  exact (mean_error_le (U := fun i => U (j * N + i)) hd hx hH hH0 hc0 hc1 hc hr hS he
    (fun k f v => by simpa only [add_assoc] using hU (j * N + k) f v) k v).2

/-- **A criterion that can be computed.** If `j ≥ 1` sweeps of flooding from flat messages are inside the range, by `ν f v`, then the means converge at a linear
rate from every start with nonnegative physical precisions, for any linear terms and every fair schedule. `c` and `K` are only said to exist, so this statement does not
say what holds at round `j`: `run_margin` does for the precisions and `mean_error_le_of_margin` for the error. -/
theorem means_converge_of_margin (hG : HasPriors Λ p q A) (hd : Dominant Λ A l d) (hx : IsMean Λ h A x) {ν : F → V → ℝ} {j : ℕ}
    (hj : 0 < j) (hν : ∀ f v, load (A f) d v ≠ 0 → 0 < ν f v ∧ ∀ u, ‖u‖ = 1 →
      ν f v ≤ d v * inner ℝ u ((run Λ 0 A (fun _ => univ) (flat q) j).1 f v u) + load (A f) d v)
    (hm : Physical q m) {U : ℕ → Finset (F × V)} {N : ℕ} (hU : ∀ n f v, ∃ k < N, (f, v) ∈ U (n + k)) :
    ∃ c K : ℝ, 0 ≤ c ∧ c < 1 ∧ ∀ k v, ‖mean Λ h (run Λ h A U m (j * N + k)) v - x v‖ ≤ K * c ^ (k / N) := by
  obtain ⟨H, hH0, hH⟩ := exists_upper fun e : F × V => load (A e.1) d e.2
  obtain ⟨c, hc0, hc1, hc⟩ := hd.exists_rate H
  obtain ⟨S, hS, hSe⟩ := exists_upper fun e : F × V => ‖err A x (run Λ h A U m (j * N)) e.1 e.2‖ / ν e.1 e.2
  refine ⟨c, S * ∑ v, d v, hc0, hc1, fun k v => ?_⟩
  refine (mean_error_le_of_margin hG hd hx hj hν hH0 (fun f v => hH (f, v)) hc0 hc1 hc hm hU hS
    (fun f v hl => (div_le_iff₀ (hν f v hl).1).1 (hSe (f, v))) k v).trans ?_
  have h5 : d v ≤ ∑ v, d v := single_le_sum (fun w _ => (hd.pos w).le) (mem_univ v)
  exact (mul_le_mul_of_nonneg_left h5 (mul_nonneg hS (pow_nonneg hc0 _))).trans_eq (by ring)

/-- The means converge at a linear rate, for every start with nonnegative physical precisions and any linear terms, if `n` satisfies the explicit condition
`hn`. That every run is inside the range after `n + 1` rounds is `sweep_margin` with `run_margin`; for the error from there on see `mean_error_le_of_margin`. -/
theorem means_converge_from (hG : HasPriors Λ p q A) (hd : Dominant Λ A l d) (hx : IsMean Λ h A x) {C T : ℝ} {P : V → ℝ}
    (hC0 : 0 ≤ C) (hC : ∀ f v x, inner ℝ x (q f v x) ≤ C * inner ℝ x (p v x)) (hT0 : 0 ≤ T)
    (hT : ∀ f w v, w ≠ v → ‖A f w v‖ * d v ≤ T * (l w * d w - ∑ g, load (A g) d w))
    (hPv : ∀ v u, ‖u‖ = 1 → inner ℝ u (p v u) ≤ P v) {n : ℕ}
    (hn : ∀ f v, load (A f) d v ≠ 0 →
      Fintype.card F * C * MinSum.rate F C ^ n * (C * P v) * d v < load (A f) d v / (1 + T))
    (hm : Physical q m) {U : ℕ → Finset (F × V)} {N : ℕ} (hU : ∀ n f v, ∃ k < N, (f, v) ∈ U (n + k)) :
    ∃ c K : ℝ, 0 ≤ c ∧ c < 1 ∧ ∀ k v, ‖mean Λ h (run Λ h A U m ((n + 1) * N + k)) v - x v‖ ≤ K * c ^ (k / N) := by
  exact means_converge_of_margin hG hd hx n.succ_pos
    (fun f v hl => ⟨sub_pos.2 (hn f v hl), fun u hu => sweep_margin hG hd hC0 hC hT0 hT hPv n f v u hu⟩) hm hU

/-- The means converge under the condition of `sweep_margin_of_gain`, which with `run_margin` puts every run inside the range after round `k * m'`. Here `θ` is the part that `k` sweeps from flat messages reach of `k` sweeps from the own shares,
and `m'` satisfies the explicit condition `hr`. -/
theorem means_converge_of_gain (hG : HasPriors Λ p q A) (hd : Dominant Λ A l d) (hx : IsMean Λ h A x) {T θ : ℝ} {Q : F → V → ℝ}
    (hT0 : 0 ≤ T) (hT : ∀ f w v, w ≠ v → ‖A f w v‖ * d v ≤ T * (l w * d w - ∑ g, load (A g) d w))
    (hQ : ∀ f v u, ‖u‖ = 1 → inner ℝ u (q f v u) ≤ Q f v) (h0 : 0 ≤ θ) (h1 : θ ≤ 1) {k m' : ℕ} (hk : 0 < k) (hm' : 0 < m')
    (hθ : ∀ f v x, θ * quad₀ q (run Λ 0 A (fun _ => univ) own k) f v x ≤
      quad₀ q (run Λ 0 A (fun _ => univ) (flat q) k) f v x)
    (hr : ∀ f v, load (A f) d v ≠ 0 → (1 - θ) ^ m' * ((1 + T) * Q f v * d v - T * load (A f) d v) < load (A f) d v)
    (hm : Physical q m) {U : ℕ → Finset (F × V)} {N : ℕ} (hU : ∀ n f v, ∃ k < N, (f, v) ∈ U (n + k)) :
    ∃ c K : ℝ, 0 ≤ c ∧ c < 1 ∧ ∀ i v, ‖mean Λ h (run Λ h A U m (k * m' * N + i)) v - x v‖ ≤ K * c ^ (i / N) :=
  means_converge_of_margin hG hd hx (Nat.mul_pos hk hm') (fun f v hl => ⟨div_pos (sub_pos.2 (hr f v hl)) (by linarith),
    fun u hu => sweep_margin_of_gain hG hd hT0 hT hQ h0 h1 hk hm' hθ f v u hu⟩) hm hU

/-- One sweep always gives a part `θ > 0`, at least `1 - rate F C`. So the condition above can always be met. -/
theorem gain_one_sweep (hG : HasPriors Λ p q A) {C : ℝ} (hC0 : 0 ≤ C)
    (hC : ∀ f v x, inner ℝ x (q f v x) ≤ C * inner ℝ x (p v x)) (f : F) (v : V) (x : E v) :
    (1 - MinSum.rate F C) * quad₀ q (run Λ 0 A (fun _ => univ) own 1) f v x ≤
      quad₀ q (run Λ 0 A (fun _ => univ) (flat q) 1) f v x := by
  rw [quad₀_flooding hG 0 hG.physical_own, quad₀_flooding hG 0 (physical_flat q)]
  exact MinSum.one_sub_rate_le hC0 (hG.proper hC) (hG.bounded_own hC) (hG.bounded_flat hC0) f v x

/-- **With proper priors the start does not matter, for vector variables too.** Under the dominance condition the means converge to the exact ones from
all messages with symmetric nonnegative physical precisions, flat ones among them, and in every order with bounded gaps. -/
theorem means_converge_of_priors (hG : HasPriors Λ p q A) (hd : Dominant Λ A l d) (hx : IsMean Λ h A x)
    (hm : Physical q m) {U : ℕ → Finset (F × V)} {N : ℕ} (hU : ∀ n f v, ∃ k < N, (f, v) ∈ U (n + k)) :
    ∃ (n₀ : ℕ) (c K : ℝ), 0 ≤ c ∧ c < 1 ∧ ∀ k v, ‖mean Λ h (run Λ h A U m (n₀ + k)) v - x v‖ ≤ K * c ^ (k / N) := by
  obtain ⟨C, hC0, hC⟩ := hG.exists_share_bound
  have hgap : ∀ w, 0 < l w * d w - ∑ g, load (A g) d w := fun w => sub_pos.2 (hd.load_lt w)
  obtain ⟨T, hT0, hT₁⟩ := exists_upper fun e : F × V × V =>
    ‖A e.1 e.2.1 e.2.2‖ * d e.2.2 / (l e.2.1 * d e.2.1 - ∑ g, load (A g) d e.2.1)
  have hT : ∀ f w v, w ≠ v → ‖A f w v‖ * d v ≤ T * (l w * d w - ∑ g, load (A g) d w) := fun f w v _ =>
    (div_le_iff₀ (hgap w)).1 (hT₁ (f, w, v))
  choose P _ hPv using fun v => exists_form_le (p v)
  have hT1 : 0 < 1 + T := by linarith
  have hev : ∀ᶠ n : ℕ in Filter.atTop, ∀ e : F × V, load (A e.1) d e.2 ≠ 0 →
      Fintype.card F * C * MinSum.rate F C ^ n * (C * P e.2) * d e.2 < load (A e.1) d e.2 / (1 + T) := by
    refine Filter.eventually_all.2 fun e => ?_
    by_cases hl : load (A e.1) d e.2 = 0
    · exact .of_forall fun n h => absurd hl h
    have h1 : 0 < load (A e.1) d e.2 / (1 + T) := div_pos ((load_nonneg hd.pos _).lt_of_ne (Ne.symm hl)) hT1
    have h2 : Filter.Tendsto (fun n : ℕ => Fintype.card F * C * MinSum.rate F C ^ n * (C * P e.2) * d e.2) Filter.atTop
        (nhds 0) := by
      simpa using ((((tendsto_pow_atTop_nhds_zero_of_lt_one (MinSum.rate_nonneg (F := F) hC0)
        (MinSum.rate_lt_one hC0)).const_mul (Fintype.card F * C)).mul_const (C * P e.2)).mul_const (d e.2))
    filter_upwards [h2.eventually (gt_mem_nhds h1)] with n hn _ using hn
  obtain ⟨n, hn⟩ := hev.exists
  obtain ⟨c, K, h1, h2, h3⟩ := means_converge_from hG hd hx hC0 hC hT0 hT hPv (fun f v => hn (f, v)) hm hU
  exact ⟨(n + 1) * N, c, K, h1, h2, h3⟩

end Lenticulum.VectorPropagation
