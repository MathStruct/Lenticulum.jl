import Lenticulum.MinSumFixed
import Lenticulum.VectorStart

/-!
# A fixed point of the Gaussian parameters has exact means

`vault/Gaussian Graphs/Loopy Message Passing.md`, "Vector variables and wide factors", part 2. The setting of `VectorStart`: proper priors and nonnegative
quadratic factors, with any linear terms. No dominance condition is needed.

* `step_quad_of_fixed`: if a sweep reproduces the precisions and the linear terms, `MinSum.step` reproduces the messages **up to a constant for each message**.
* `isMean_of_fixed`: then the means of the beliefs are the exact ones, by `MinSum.exact_of_step_fixed_up_to_const`.
-/

open Finset

namespace Lenticulum.VectorPropagation

variable {V F : Type*} [Fintype V] [DecidableEq V] [Fintype F] [DecidableEq F] {E : V → Type*}
  [∀ v, NormedAddCommGroup (E v)] [∀ v, InnerProductSpace ℝ (E v)]
  {Λ p : ∀ w, E w →ₗ[ℝ] E w} {q : F → ∀ w, E w →ₗ[ℝ] E w} {A : F → ∀ w u, E u →L[ℝ] E w} {h : ∀ w, E w} {m : Messages F E}

theorem hasGradientAt_quadratic {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [CompleteSpace E]
    (B : E →ₗ[ℝ] E) (hB : ∀ x y, inner ℝ x (B y) = inner ℝ (B x) y) (b : E) (c : ℝ) (x : E) :
    HasGradientAt (fun x => inner ℝ x (B x) - 2 * inner ℝ b x + c) ((2 : ℝ) • (B x - b)) x := by
  rw [hasGradientAt_iff_hasFDerivAt]
  have h1 := (hasFDerivAt_id (𝕜 := ℝ) x).inner ℝ (B.toContinuousLinearMap.hasFDerivAt (x := x))
  have h2 := ((innerSL ℝ b).hasFDerivAt (x := x)).const_mul 2
  refine ((h1.sub h2).add_const c).congr_fderiv ?_
  ext y
  have h3 : inner ℝ y (B x) = inner ℝ (B x) y := real_inner_comm _ _
  have h4 : inner ℝ x (B y) = inner ℝ (B x) y := hB x y
  simp only [InnerProductSpace.toDual_apply_apply, inner_smul_left, inner_sub_left]
  change inner ℝ x (B y) + inner ℝ y (B x) - 2 * inner ℝ b y = 2 * (inner ℝ (B x) y - inner ℝ b y)
  rw [h3, h4]
  ring

/-- The gradient of a factor's form, without the factor `2`. -/
def formGrad (q : ∀ w, E w →ₗ[ℝ] E w) (A : ∀ w u, E u →L[ℝ] E w) (y : ∀ w, E w) (w : V) : E w :=
  q w (y w) + ∑ u ∈ univ.erase w, A w u (y u)

theorem formGrad_sub (q : ∀ w, E w →ₗ[ℝ] E w) (A : ∀ w u, E u →L[ℝ] E w) (y z : ∀ w, E w) (w : V) :
    formGrad q A y w - formGrad q A z w = formGrad q A (y - z) w := by
  simp only [formGrad, Pi.sub_apply, map_sub, sum_sub_distrib]; abel

theorem form_eq (q : ∀ w, E w →ₗ[ℝ] E w) (A : ∀ w u, E u →L[ℝ] E w) (y : ∀ w, E w) :
    form q A y = ∑ w, inner ℝ (y w) (formGrad q A y w) := by
  simp only [form, formGrad, inner_add_right, inner_sum]

omit [DecidableEq F] in
/-- A factor's form as a quadratic function of one variable. -/
theorem form_update (hG : HasPriors Λ p q A) (f : F) (y : ∀ w, E w) (v : V) (x : E v) :
    form (q f) (A f) (Function.update y v x) = inner ℝ x (q f v x) - 2 * inner ℝ (-∑ u ∈ univ.erase v, A f v u (y u)) x +
      form (q f) (A f) (Function.update y v 0) := by
  have hrow : ∀ t : E v, ∑ u ∈ univ.erase v, A f v u (Function.update y v t u) = ∑ u ∈ univ.erase v, A f v u (y u) := fun t =>
    sum_congr rfl fun u hu => by rw [Function.update_of_ne (mem_erase.1 hu).1]
  have hother : ∀ t : E v, ∀ w ∈ univ.erase v, inner ℝ (Function.update y v t w) (formGrad (q f) (A f) (Function.update y v t) w) =
      inner ℝ (y w) (q f w (y w) + ∑ u ∈ (univ.erase w).erase v, A f w u (y u)) + inner ℝ (A f v w (y w)) t := fun t w hw => by
    have hwv := (mem_erase.1 hw).1
    have hs : ∑ u ∈ (univ.erase w).erase v, A f w u (Function.update y v t u) = ∑ u ∈ (univ.erase w).erase v, A f w u (y u) :=
      sum_congr rfl fun u hu => by rw [Function.update_of_ne (mem_erase.1 hu).1]
    rw [formGrad, Function.update_of_ne hwv, ← add_sum_erase _ _ (mem_erase.2 ⟨hwv.symm, mem_univ v⟩), Function.update_self, hs,
      ← hG.adjoint f w v hwv]
    simp only [inner_add_right]
    ring
  rw [form_eq, form_eq, ← add_sum_erase _ _ (mem_univ v), ← add_sum_erase _ _ (mem_univ v), sum_congr rfl (hother x), sum_congr rfl (hother 0),
    formGrad, formGrad, hrow, hrow, Function.update_self, Function.update_self]
  simp only [sum_add_distrib, inner_add_right, inner_neg_left, inner_zero_left, inner_zero_right, sum_const_zero, ← sum_inner,
    real_inner_comm (∑ u ∈ univ.erase v, A f v u (y u)) x]
  ring

variable [∀ v, FiniteDimensional ℝ (E v)]

/-- **A fixed point of the parameters is one of `step` up to a constant for each message.** -/
theorem step_quad_of_fixed (hG : HasPriors Λ p q A) {h₀ : ∀ w, E w} {r : F → ∀ w, E w} (hh : ∀ w, h w = h₀ w + ∑ f, r f w)
    (e : F → V → ℝ) (hm : Physical q m) (hfix : ∀ f v, message Λ h A m f v = (m.1 f v, m.2 f v)) (f : F) (v : V) :
    ∃ c : ℝ, ∀ x, MinSum.step (quadGraph p q A h₀ r) (quad q r e m) f v x = quad q r e m f v x + c := by
  refine ⟨∑ w ∈ univ.erase v, ∑ g ∈ univ.erase f, e g w - ∑ w ∈ univ.erase v,
    inner ℝ (cavityLinear h m f w) (solve (A f) (cavityPrecision Λ m f) v (cavityLinear h m f) w) - e f v, fun x => ?_⟩
  rw [step_quad hG hh e hm f v x, hfix f v, quad]
  ring

/-- **At a fixed point of the precisions and linear terms the means are exact**, for proper priors and nonnegative factors of any width, if the
physical precisions are symmetric and nonnegative. -/
theorem isMean_of_fixed (hG : HasPriors Λ p q A) (hm : Physical q m) (hfix : ∀ f v, message Λ h A m f v = (m.1 f v, m.2 f v)) :
    IsMean Λ h A (mean Λ h m) := by
  have hcomplete : ∀ v, CompleteSpace (E v) := fun v => FiniteDimensional.completeSpace ℝ (E v)
  have hh : ∀ w, h w = h w + ∑ f : F, (0 : F → ∀ w, E w) f w := fun w => by simp
  set G := quadGraph p q A h 0 with hGdef
  set M := quad q 0 (fun _ _ => 0) m with hMdef
  set μ := mean Λ h m with hμdef
  have hscope : ∀ f, G.scope f = univ := fun _ => rfl
  have hfilter : ∀ f v, (univ.filter fun k : F => k ≠ f ∧ v ∈ G.scope k) = univ.erase f := fun f v => by ext k; simp [hscope]
  have hbelief : ∀ v x, p v x + ∑ f, (m.1 f v + q f v) x = beliefPrecision Λ m v x := fun v x => by
    simp only [beliefPrecision, hG.diag, LinearMap.add_apply, LinearMap.sum_apply, sum_add_distrib]; abel
  have hμ : ∀ v, beliefPrecision Λ m v (μ v) = h v + ∑ f, m.2 f v := fun v => by
    have h1 : IsUnit (show Module.End ℝ (E v) from beliefPrecision Λ m v) := by
      rw [LinearMap.isUnit_iff_ker_eq_bot, LinearMap.ker_eq_bot']
      intro y hy
      by_contra h0
      have h2 := hG.pos v y h0
      have h3 := sum_nonneg fun f (_ : f ∈ univ) => (hm f v).2 y
      have h4 : inner ℝ y (p v y + ∑ f, (m.1 f v + q f v) y) = 0 := by rw [hbelief, hy, inner_zero_right]
      rw [inner_add_right, inner_sum] at h4
      linarith
    exact congrArg (fun L : Module.End ℝ (E v) => L (h v + ∑ f, m.2 f v)) (Ring.mul_inverse_cancel _ h1)
  have key := MinSum.exact_of_step_fixed_up_to_const (G := G) (M := M) (p := fun v x => (2 : ℝ) • (p v x - h v))
    (g := fun f y v => (2 : ℝ) • formGrad (q f) (A f) y v) (m := fun f v x => (2 : ℝ) • ((m.1 f v + q f v) x - m.2 f v))
    (fun f v _ => step_quad_of_fixed hG hh _ hm hfix f v) ?_ ?_ ?_ ?_ ?_ ?_ (μ := μ) ?_
  · intro v
    have h1 := key v
    simp only [hscope, mem_univ, filter_true, ← smul_sum, ← smul_add] at h1
    have h2 := (smul_eq_zero.1 h1).resolve_left two_ne_zero
    simp only [formGrad, sum_add_distrib] at h2
    rw [hG.diag, LinearMap.add_apply, LinearMap.sum_apply]
    rw [← sub_eq_zero, ← h2]
    abel
  · intro f v _ x
    have hg := hG.good hm f
    obtain ⟨⟨y, hy⟩, hle⟩ := hg.isLeast (v := v) (cavityLinear h m f) x
    refine ⟨y, fun y' => ?_⟩
    rw [hGdef, hMdef, cost_quad hh, cost_quad hh]
    exact add_le_add_left (hy.trans_le (hle ⟨y', rfl⟩)) _
  · intro v x
    simpa [hGdef, quadGraph] using hasGradientAt_quadratic (p v) (hG.symm_prior v) (h v) 0 x
  · intro f y v _
    have h1 : (fun x => G.factor f (Function.update y v x)) = fun x => inner ℝ x (q f v x) -
        2 * inner ℝ (-∑ u ∈ univ.erase v, A f v u (y u)) x + form (q f) (A f) (Function.update y v 0) := funext fun x => by
      rw [← form_update hG]; simp [hGdef, quadGraph]
    rw [h1]
    have h2 := hasGradientAt_quadratic (q f v) (hG.symm_share f v) (-∑ u ∈ univ.erase v, A f v u (y u))
      (form (q f) (A f) (Function.update y v 0)) (y v)
    rwa [sub_neg_eq_add] at h2
  · intro f v _ x
    have h1 : M f v = fun x => inner ℝ x ((m.1 f v + q f v) x) - 2 * inner ℝ (m.2 f v) x + 0 := funext fun x => by
      simp [hMdef, quad]
    rw [h1]
    exact hasGradientAt_quadratic (m.1 f v + q f v) (hm f v).1 (m.2 f v) 0 x
  · intro f y z
    simp only [hscope, ← smul_sub, formGrad_sub, inner_smul_left, ← mul_sum]
    have h1 := hG.nonneg f (y - z)
    rw [form_eq] at h1
    refine mul_nonneg (by norm_num) (h1.trans_eq (sum_congr rfl fun w _ => real_inner_comm _ _))
  · intro f v _ x x' hne
    have h1 := (hG.good hm f).pos v (x - x') (sub_ne_zero.2 hne)
    simp only [hfilter, ← smul_sum, ← smul_add, ← smul_sub, inner_smul_left]
    refine mul_pos (by norm_num) (h1.trans_eq ?_)
    rw [real_inner_comm, others]
    congr 1
    simp only [LinearMap.add_apply, LinearMap.sum_apply, map_sub, sum_sub_distrib, sum_add_distrib]
    abel
  · intro v
    simp only [hscope, mem_univ, filter_true, ← smul_sum, ← smul_add]
    rw [smul_eq_zero]
    refine .inr ?_
    have h1 := hμ v
    rw [← hbelief] at h1
    rw [sum_sub_distrib, ← sub_eq_zero.2 h1]
    abel

end Lenticulum.VectorPropagation
