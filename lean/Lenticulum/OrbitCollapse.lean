import Mathlib.Analysis.Calculus.Deriv.Slope
import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Algebra.Order.Star.Real
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Topology.MetricSpace.Contracting
import Mathlib.Tactic

/-!
# What a small edit does to a circle of minima

Examples and small facts from `vault/Research Questions`: RQ-012 (certificates after an edit), RQ-022 (kernels of Hessians), RQ-023 (approximate energies) and
RQ-024 (gradients when the orbit collapses). The energy is `(|h|² - b)² / 4`, the circle or sphere of the radius `√b` for `b > 0`.

* `isMin_iff`, `readout_eq`: its minimisers, and the squared radius `max b 0` as a readout. `readout_right`, `readout_left`, `readout_not_differentiable`: the
  slopes `1` and `0` at the collapse.
* `tilted_direction`, `tilted_unique`: every linear tilt, however small, leaves at most one minimiser.
* `sum_kernel`: the kernel of a sum of positive semidefinite Hessians is the intersection. `tangent_sensor`: an isolated solution with a flat direction.
* `dist_fixed_le`, `stale_kernel`: a residual of the *new* map certifies an old answer; contraction alone does not.
-/

open Set Filter Topology

namespace Lenticulum.OrbitCollapse

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The energy with the sphere of the radius `√b` as its minima. -/
noncomputable def energy (b : ℝ) (h : E) : ℝ := (‖h‖ ^ 2 - b) ^ 2 / 4

/-- `h` is a global minimiser of `f`. -/
def IsMin (f : E → ℝ) (h : E) : Prop := ∀ y, f h ≤ f y

theorem exists_norm_sq [Nontrivial E] {b : ℝ} (hb : 0 ≤ b) : ∃ h : E, ‖h‖ ^ 2 = b := by
  obtain ⟨h, hh⟩ := exists_norm_eq E (Real.sqrt_nonneg b)
  exact ⟨h, by rw [hh, Real.sq_sqrt hb]⟩

/-- **The minimisers**: the sphere `|h|² = b` for `b ≥ 0`, and the centre for `b ≤ 0`. -/
theorem isMin_iff [Nontrivial E] (b : ℝ) (h : E) : IsMin (energy b) h ↔ ‖h‖ ^ 2 = max b 0 := by
  obtain ⟨y, hy⟩ := exists_norm_sq (E := E) (le_max_right b 0)
  have h0 := sq_nonneg ‖h‖
  constructor
  · intro hm
    have h1 := hm y
    simp only [energy, hy] at h1
    rcases le_total b 0 with hb | hb
    · rw [max_eq_right hb] at h1 ⊢; nlinarith
    · rw [max_eq_left hb] at h1 ⊢; nlinarith [sq_nonneg (‖h‖ ^ 2 - b)]
  · intro hh z
    have hz := sq_nonneg ‖z‖
    simp only [energy, hh]
    rcases le_total b 0 with hb | hb
    · rw [max_eq_right hb]; nlinarith
    · rw [max_eq_left hb]; nlinarith [sq_nonneg (‖z‖ ^ 2 - b)]

/-- **The readout** `|h|²` has the same value at every minimiser, `max b 0`. -/
theorem readout_eq [Nontrivial E] {b : ℝ} {h h' : E} (hm : IsMin (energy b) h) (hm' : IsMin (energy b) h') : ‖h‖ ^ 2 = ‖h'‖ ^ 2 :=
  ((isMin_iff b h).1 hm).trans ((isMin_iff b h').1 hm').symm

theorem readout_right : HasDerivWithinAt (fun b : ℝ => max b 0) 1 (Ici 0) 0 :=
  (hasDerivWithinAt_id 0 _).congr (fun _ hb => max_eq_left hb) (max_self 0)

theorem readout_left : HasDerivWithinAt (fun b : ℝ => max b 0) 0 (Iic 0) 0 :=
  (hasDerivWithinAt_const 0 _ (0 : ℝ)).congr (fun _ hb => max_eq_right hb) (max_self 0)

/-- **No gradient at the collapse.** A pseudoinverse of the Hessian, which is zero there, returns `0`, the slope from the side without an orbit. -/
theorem readout_not_differentiable : ¬DifferentiableAt ℝ (fun b : ℝ => max b 0) 0 := by
  intro h
  have h1 := (uniqueDiffWithinAt_Ici (0 : ℝ)).eq_deriv _ h.hasDerivAt.hasDerivWithinAt readout_right
  have h2 := (uniqueDiffWithinAt_Iic (0 : ℝ)).eq_deriv _ h.hasDerivAt.hasDerivWithinAt readout_left
  linarith

/-! ### A tilt -/

/-- **Every minimiser of an invariant energy with a tilt points against it.** `φ` is any function of the norm. -/
theorem tilted_direction {φ : ℝ → ℝ} {u : E} (hu : ‖u‖ = 1) {ε : ℝ} (hε : 0 < ε) {h : E} (hm : IsMin (fun h => φ ‖h‖ + ε * inner ℝ u h) h) : h = -(‖h‖ • u) := by
  have h1 := hm (-(‖h‖ • u))
  have h2 : ‖-(‖h‖ • u)‖ = ‖h‖ := by rw [norm_neg, norm_smul, hu, mul_one, norm_norm]
  simp only [h2, inner_neg_right, inner_smul_right, real_inner_self_eq_norm_sq, hu] at h1
  have h3 : inner ℝ u h ≤ -‖h‖ := by nlinarith
  have h4 : ‖h + ‖h‖ • u‖ ^ 2 = 2 * ‖h‖ ^ 2 + 2 * ‖h‖ * inner ℝ u h := by
    rw [norm_add_sq_real, inner_smul_right, norm_smul, hu, real_inner_comm, norm_norm]; ring
  have h5 : ‖h + ‖h‖ • u‖ ^ 2 ≤ 0 := by rw [h4]; nlinarith [norm_nonneg h]
  have h6 : h + ‖h‖ • u = 0 := norm_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 (le_antisymm h5 (sq_nonneg _)))
  exact eq_neg_of_add_eq_zero_left h6

/-- **At most one minimiser is left**, for every `ε > 0`. -/
theorem tilted_unique {u : E} (hu : ‖u‖ = 1) {b ε : ℝ} (hε : 0 < ε) {h h' : E} (hm : IsMin (fun h => energy b h + ε * inner ℝ u h) h)
    (hm' : IsMin (fun h => energy b h + ε * inner ℝ u h) h') : h = h' := by
  have key : ∀ h : E, IsMin (fun h => energy b h + ε * inner ℝ u h) h → h = -(‖h‖ • u) ∧ ‖h‖ * (‖h‖ ^ 2 - b) = ε := by
    intro h hm
    have hd := tilted_direction (φ := fun r => (r ^ 2 - b) ^ 2 / 4) hu hε hm
    refine ⟨hd, ?_⟩
    have hval : ∀ r : ℝ, energy b (-(r • u)) + ε * inner ℝ u (-(r • u)) = (r ^ 2 - b) ^ 2 / 4 - ε * r := fun r => by
      rw [energy, norm_neg, norm_smul, hu, mul_one, Real.norm_eq_abs, sq_abs, inner_neg_right, inner_smul_right, real_inner_self_eq_norm_sq, hu]; ring
    have hloc : IsLocalMin (fun r : ℝ => (r ^ 2 - b) ^ 2 / 4 - ε * r) ‖h‖ := Eventually.of_forall fun r => by
      have h1 := hm (-(r • u))
      simp only [hval] at h1
      rw [hd, hval] at h1
      exact h1
    have hder : HasDerivAt (fun r : ℝ => (r ^ 2 - b) ^ 2 / 4 - ε * r) (‖h‖ * (‖h‖ ^ 2 - b) - ε) ‖h‖ := by
      have h1 := ((((hasDerivAt_pow 2 ‖h‖).sub_const b).pow 2).div_const 4).sub ((hasDerivAt_id ‖h‖).const_mul ε)
      refine h1.congr_deriv ?_
      simp; ring
    have := hloc.hasDerivAt_eq_zero hder
    linarith
  obtain ⟨h1, h2⟩ := key h hm
  obtain ⟨h3, h4⟩ := key h' hm'
  have e : ‖h‖ = ‖h'‖ := by
    have p := norm_nonneg h
    have p' := norm_nonneg h'
    have q : 0 < ‖h‖ ^ 2 - b := by by_contra hc; nlinarith
    have q' : 0 < ‖h'‖ ^ 2 - b := by by_contra hc; nlinarith
    rcases lt_trichotomy ‖h‖ ‖h'‖ with hl | hl | hl
    · nlinarith [mul_lt_mul'' hl (by nlinarith : ‖h‖ ^ 2 - b < ‖h'‖ ^ 2 - b) p q.le]
    · exact hl
    · nlinarith [mul_lt_mul'' hl (by nlinarith : ‖h'‖ ^ 2 - b < ‖h‖ ^ 2 - b) p' q'.le]
  rw [h1, h3, e]

/-! ### Kernels of Hessians -/

/-- **The kernel of a sum of positive semidefinite matrices** is the intersection of their kernels. -/
theorem sum_kernel {n ι : Type*} [Fintype n] (s : Finset ι) {H : ι → Matrix n n ℝ} (hH : ∀ i ∈ s, (H i).PosSemidef) (x : n → ℝ) :
    (∑ i ∈ s, H i).mulVec x = 0 ↔ ∀ i ∈ s, (H i).mulVec x = 0 := by
  classical
  constructor
  · intro h i hi
    have h1 : ∑ i ∈ s, dotProduct (star x) ((H i).mulVec x) = 0 := by
      rw [← dotProduct_sum, ← Matrix.sum_mulVec, h, dotProduct_zero]
    have h2 := (Finset.sum_eq_zero_iff_of_nonneg fun i hi => (hH i hi).dotProduct_mulVec_nonneg x).1 h1 i hi
    exact ((hH i hi).dotProduct_mulVec_zero_iff).1 h2
  · intro h
    rw [Matrix.sum_mulVec]
    exact Finset.sum_eq_zero h

/-- **A flat direction at an isolated solution.** The unit circle with a sensor on its tangent line `y = 1`: `(0, 1)` is the only solution, but along the tangent the
energy is `t⁴ / 4`, so its second derivative vanishes. -/
theorem tangent_sensor : (∀ x y : ℝ, (x ^ 2 + y ^ 2 - 1) ^ 2 / 4 + (y - 1) ^ 2 / 2 = 0 ↔ x = 0 ∧ y = 1) ∧
    ∀ t : ℝ, (t ^ 2 + 1 ^ 2 - 1) ^ 2 / 4 + (1 - 1) ^ 2 / 2 = t ^ 4 / 4 := by
  refine ⟨fun x y => ⟨fun h => ?_, ?_⟩, fun t => by ring⟩
  · have hy : (y - 1) ^ 2 = 0 := by nlinarith [sq_nonneg (x ^ 2 + y ^ 2 - 1), sq_nonneg (y - 1)]
    have hy' : y = 1 := by have := pow_eq_zero_iff two_ne_zero |>.1 hy; linarith
    subst hy'
    have hx : (x ^ 2) ^ 2 = 0 := by nlinarith
    exact ⟨pow_eq_zero_iff two_ne_zero |>.1 (pow_eq_zero_iff two_ne_zero |>.1 hx), rfl⟩
  · rintro ⟨rfl, rfl⟩; norm_num

/-! ### Certificates after an edit -/

/-- **An old answer `x` is certified by the residual of the new map**, whatever map it came from. -/
theorem dist_fixed_le {X : Type*} [PseudoMetricSpace X] {T : X → X} {q : NNReal} (hq : q < 1) (hT : LipschitzWith q T) {p : X} (hp : T p = p) (x : X) :
    dist x p ≤ dist x (T x) / (1 - q) := by
  have h1 : dist (T x) p ≤ q * dist x p := by simpa [hp] using hT.dist_le_mul x p
  have h2 := dist_triangle x (T x) p
  have h3 : (q : ℝ) < 1 := by exact_mod_cast hq
  rw [le_div_iff₀ (by linarith)]
  linarith

/-- **Contraction does not certify the target.** The kernel whose rows are all the old law `(0.9, 0.1)` forgets every start in one step, but the new law `(0.1, 0.9)` is not
invariant: it is off by `0.8` in total variation. The identity keeps every law and never mixes. -/
theorem stale_kernel : (∀ r : Fin 2 → ℝ, r 0 + r 1 = 1 → Matrix.vecMul r !![0.9, 0.1; 0.9, 0.1] = ![0.9, 0.1]) ∧
    (∑ i, |(![0.1, 0.9] : Fin 2 → ℝ) i - (![0.9, 0.1] : Fin 2 → ℝ) i|) / 2 = 0.8 ∧ ∀ r : Fin 2 → ℝ, Matrix.vecMul r 1 = r := by
  refine ⟨fun r hr => ?_, ?_, fun r => Matrix.vecMul_one r⟩
  · ext i
    fin_cases i <;> simp [Matrix.vecMul, dotProduct, Fin.sum_univ_two, ← add_mul, hr]
  · rw [Fin.sum_univ_two]
    norm_num [abs_of_pos, abs_of_neg]

end Lenticulum.OrbitCollapse
