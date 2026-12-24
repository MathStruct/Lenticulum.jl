import Lenticulum.UniversalApproximation

/-!
# Regular targets

Vault note: `Universal Approximation for Implicit Diffusion Learners`, §5, items 1 to 3. The target energies
of a function, of finitely many scalar branches and of the circle satisfy `Query.Regular`, so Theorem 4
applies to them. For a function this is universal approximation in the usual sense.

For the branches the note counts critical points with Rolle's theorem and orders the branches. Here the
second derivative at a critical point off the branches is computed from `P'/P = ∑ 1/(y - f_i)`, and the
branches only have to be distinct. Item 4 of §5 (chains and products) is in `ChainTargets.lean`.
-/

open Metric Set Filter Topology
open scoped InnerProductSpace ContDiff

namespace Lenticulum

universe u

namespace Query

variable {V : Type u} [NormedAddCommGroup V] [InnerProductSpace ℝ V] [FiniteDimensional ℝ V] (q : Query V)

/-- For a target energy the residual is the gradient of the energy on the fibre, plus the anchor. -/
theorem residual_gradient {Ψ : V → ℝ} (hΨ : Differentiable ℝ Ψ) (p : q.P) (y : q.W) :
    q.residual (gradient Ψ) p y = gradient (fun y => Ψ (q.point p y)) y + q.D (y - q.b p) := by
  have h1 : HasFDerivAt (fun y => q.point p y) q.incl y := q.incl.hasFDerivAt.const_add (q.a p)
  have h2 := (hΨ (q.point p y)).hasGradientAt.hasFDerivAt.comp y h1
  have h3 : HasGradientAt (fun y => Ψ (q.point p y)) (q.proj (gradient Ψ (q.point p y))) y := by
    rw [hasGradientAt_iff_hasFDerivAt]
    refine h2.congr_fderiv ?_
    ext w
    simp [proj, ContinuousLinearMap.adjoint_inner_left]
  rw [residual, h3.gradient]

/-- The derivative of the residual can be read off any formula for it. -/
theorem residual'_eq {g : V → V} (hg : ContDiff ℝ 1 g) {p : q.P} {y : q.W} {A : q.W →L[ℝ] q.W}
    (h : HasFDerivAt (q.residual g p) A y) : q.residual' g p y = A :=
  (q.hasFDerivAt_residual hg p y).unique h

end Query

theorem contDiff_gradient {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    [FiniteDimensional ℝ V] {Ψ : V → ℝ} (hΨ : ContDiff ℝ 2 Ψ) : ContDiff ℝ 1 (gradient Ψ) :=
  (InnerProductSpace.toDual ℝ V).symm.contDiff.comp (hΨ.fderiv_right (by norm_num))

/-! ### Queries of a relation between two spaces -/

section Fibre

variable {X W : Type u} [NormedAddCommGroup X] [InnerProductSpace ℝ X] [FiniteDimensional ℝ X]
  [NormedAddCommGroup W] [InnerProductSpace ℝ W] [FiniteDimensional ℝ W]

/-- The query `x → y` of a relation on `X × W`: `x ∈ D` is clamped, `y` is free without anchor. -/
noncomputable abbrev queryRight {D : Set X} (hD : IsCompact D) {Y : Set W} (hY : IsCompact Y) :
    Query (WithLp 2 (X × W)) :=
  haveI := isCompact_iff_compactSpace.1 hD
  { P := D
    W := W
    L :=
      { toFun := fun y => WithLp.toLp 2 (0, y)
        map_add' := fun _ _ => by rw [← WithLp.toLp_add]; simp
        map_smul' := fun _ _ => by rw [← WithLp.toLp_smul]; simp
        norm_map' := fun y => by
          change ‖WithLp.toLp 2 ((0 : X), y)‖ = ‖y‖
          simp }
    D := 0
    a := fun x => WithLp.toLp 2 (x.1, 0)
    b := fun _ => 0
    ha := (WithLp.prod_continuous_toLp 2 X W).comp (by fun_prop)
    hb := continuous_const
    Y := Y
    hY := hY }

/-- The query `y → x`. -/
noncomputable abbrev queryLeft {D : Set W} (hD : IsCompact D) {Y : Set X} (hY : IsCompact Y) :
    Query (WithLp 2 (X × W)) :=
  haveI := isCompact_iff_compactSpace.1 hD
  { P := D
    W := X
    L :=
      { toFun := fun x => WithLp.toLp 2 (x, 0)
        map_add' := fun _ _ => by rw [← WithLp.toLp_add]; simp
        map_smul' := fun _ _ => by rw [← WithLp.toLp_smul]; simp
        norm_map' := fun x => by
          change ‖WithLp.toLp 2 (x, (0 : W))‖ = ‖x‖
          simp }
    D := 0
    a := fun y => WithLp.toLp 2 (0, y.1)
    b := fun _ => 0
    ha := (WithLp.prod_continuous_toLp 2 X W).comp (by fun_prop)
    hb := continuous_const
    Y := Y
    hY := hY }

theorem residual_queryRight {D : Set X} (hD : IsCompact D) {Y : Set W} (hY : IsCompact Y)
    {Ψ : WithLp 2 (X × W) → ℝ} (hΨ : Differentiable ℝ Ψ) (x : D) (y : W) :
    (queryRight hD hY).residual (gradient Ψ) x y =
      gradient (fun y : W => Ψ (WithLp.toLp 2 (x.1, y))) y := by
  refine ((queryRight hD hY).residual_gradient hΨ x y).trans ?_
  have h : (fun y : W => Ψ ((queryRight hD hY).point x y)) = fun y => Ψ (WithLp.toLp 2 (x.1, y)) := by
    funext y
    congr 1
    change WithLp.toLp 2 (x.1, (0 : W)) + WithLp.toLp 2 ((0 : X), y) = _
    rw [← WithLp.toLp_add]; simp
  change gradient (fun y : W => Ψ ((queryRight hD hY).point x y)) y + (0 : W) = _
  rw [h, add_zero]

theorem residual_queryLeft {D : Set W} (hD : IsCompact D) {Y : Set X} (hY : IsCompact Y)
    {Ψ : WithLp 2 (X × W) → ℝ} (hΨ : Differentiable ℝ Ψ) (y : D) (x : X) :
    (queryLeft hD hY).residual (gradient Ψ) y x =
      gradient (fun x : X => Ψ (WithLp.toLp 2 (x, y.1))) x := by
  refine ((queryLeft hD hY).residual_gradient hΨ y x).trans ?_
  have h : (fun x : X => Ψ ((queryLeft hD hY).point y x)) = fun x => Ψ (WithLp.toLp 2 (x, y.1)) := by
    funext x
    congr 1
    change WithLp.toLp 2 ((0 : X), y.1) + WithLp.toLp 2 (x, (0 : W)) = _
    rw [← WithLp.toLp_add]; simp
  change gradient (fun x : X => Ψ ((queryLeft hD hY).point y x)) x + (0 : X) = _
  rw [h, add_zero]

/-! ### Item 1: functions -/

/-- `Ψ(x, y) = ½ ‖y - f x‖²`. -/
noncomputable def functionEnergy (f : X → W) (z : WithLp 2 (X × W)) : ℝ := 1 / 2 * ‖z.snd - f z.fst‖ ^ 2

variable {f : X → W} (hf : ContDiff ℝ 2 f) {D : Set X} (hD : IsCompact D) {R : ℝ}

include hf

omit [FiniteDimensional ℝ X] [FiniteDimensional ℝ W] in
theorem contDiff_functionEnergy : ContDiff ℝ 2 (functionEnergy f) := by
  have h1 : ContDiff ℝ 2 fun z : WithLp 2 (X × W) => z.fst :=
    (WithLp.fstL 2 ℝ X W).contDiff
  have h2 : ContDiff ℝ 2 fun z : WithLp 2 (X × W) => z.snd :=
    (WithLp.sndL 2 ℝ X W).contDiff
  exact contDiff_const.mul ((h2.sub (hf.comp h1)).norm_sq ℝ)

theorem residual_functionEnergy (x : D) (y : W) :
    (queryRight hD (isCompact_closedBall (0 : W) R)).residual (gradient (functionEnergy f)) x y =
      y - f x.1 := by
  rw [residual_queryRight hD _ ((contDiff_functionEnergy hf).differentiable two_ne_zero)]
  refine HasGradientAt.gradient ?_
  rw [hasGradientAt_iff_hasFDerivAt]
  have h := (((hasFDerivAt_id y).sub_const (f x.1)).norm_sq).const_mul (1 / 2 : ℝ)
  refine h.congr_fderiv ?_
  ext w
  simp

theorem residual'_functionEnergy (x : D) (y : W) :
    (queryRight hD (isCompact_closedBall (0 : W) R)).residual' (gradient (functionEnergy f)) x y =
      ContinuousLinearMap.id ℝ W := by
  refine Query.residual'_eq _ (contDiff_gradient (contDiff_functionEnergy hf)) ?_
  have : (queryRight hD (isCompact_closedBall (0 : W) R)).residual (gradient (functionEnergy f)) x =
      fun y : W => y - f x.1 := funext fun y => residual_functionEnergy hf hD x y
  rw [this]
  exact (hasFDerivAt_id (𝕜 := ℝ) (E := W) y).sub_const (f x.1)

theorem regular_functionEnergy (hR : ∀ x ∈ D, ‖f x‖ < R) :
    (queryRight hD (isCompact_closedBall (0 : W) R)).Regular (gradient (functionEnergy f)) := by
  intro x y _ h0
  have h1 : y = f x.1 := sub_eq_zero.1 ((residual_functionEnergy hf hD x y).symm.trans h0)
  refine ⟨?_, ⟨ContinuousLinearEquiv.refl ℝ W, (residual'_functionEnergy hf hD x y).symm⟩, Or.inl ?_⟩
  · refine ball_subset_interior_closedBall ?_
    rw [h1, mem_ball_zero_iff]; exact hR x.1 x.2
  · rw [residual'_functionEnergy hf hD x y]
    exact ⟨1, one_pos, fun w => by simp⟩

/-- Matching the answers of `Ψ` is approximating `f` uniformly: one answer per `x`, within `η` of `f x`. -/
theorem existsUnique_answer_of_match (hR : ∀ x ∈ D, ‖f x‖ < R) {g₁ : WithLp 2 (X × W) → WithLp 2 (X × W)}
    {η : ℝ} (h : (queryRight hD (isCompact_closedBall (0 : W) R)).AnswersMatch
      (gradient (functionEnergy f)) g₁ η) (x : D) :
    ∃ y : W, (‖y‖ ≤ R ∧ (queryRight hD (isCompact_closedBall (0 : W) R)).residual g₁ x y = 0) ∧
      ‖y - f x.1‖ ≤ η ∧ IsStable ((queryRight hD (isCompact_closedBall (0 : W) R)).residual' g₁ x y) ∧
      ∀ y' : W, ‖y'‖ ≤ R → (queryRight hD (isCompact_closedBall (0 : W) R)).residual g₁ x y' = 0 →
        y' = y := by
  obtain ⟨e, he⟩ := h x
  let y₀ : (queryRight hD (isCompact_closedBall (0 : W) R)).Answer (gradient (functionEnergy f)) x :=
    ⟨f x.1, mem_closedBall_zero_iff.2 (hR x.1 x.2).le,
      (residual_functionEnergy hf hD x (f x.1)).trans (sub_self _)⟩
  have huniq : ∀ y, y = y₀ := fun y => Subtype.ext
    (sub_eq_zero.1 ((residual_functionEnergy hf hD x y.1).symm.trans y.2.2))
  refine ⟨(e y₀).1, ⟨mem_closedBall_zero_iff.1 (e y₀).2.1, (e y₀).2.2⟩, ?_, ?_, fun y' hy' h0 => ?_⟩
  · have := (he y₀).1
    rwa [dist_eq_norm] at this
  · refine ((he y₀).2).1 ?_
    exact (regular_functionEnergy hf hD hR x y₀.1 y₀.2.1 y₀.2.2).2.2.resolve_right (by
      rintro ⟨w, hw⟩
      rw [residual'_functionEnergy hf hD x] at hw
      exact absurd hw (not_lt.2 (real_inner_self_nonneg (x := (w : W)))))
  · have := huniq (e.symm ⟨y', mem_closedBall_zero_iff.2 hy', h0⟩)
    exact congrArg Subtype.val ((Equiv.symm_apply_eq e).1 this)

end Fibre

/-! ### One unknown -/

section Scalar

variable {X : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X] [FiniteDimensional ℝ X]

/-- With one real unknown, (R1) says that the derivative of the residual is not zero; the answer is
stable when it is positive. -/
theorem scalar_conditions {c : ℝ} (hc : c ≠ 0) :
    (∃ J : ℝ ≃L[ℝ] ℝ, (J : ℝ →L[ℝ] ℝ) = c • ContinuousLinearMap.id ℝ ℝ) ∧
      (IsStable (c • ContinuousLinearMap.id ℝ ℝ) ∨
        ∃ x : ℝ, ⟪x, (c • ContinuousLinearMap.id ℝ ℝ) x⟫_ℝ < 0) := by
  refine ⟨⟨ContinuousLinearEquiv.smulLeft (Units.mk0 c hc), by ext; simp [Units.smul_def]⟩, ?_⟩
  rcases lt_or_gt_of_ne hc with h | h
  · exact Or.inr ⟨1, by simpa using h⟩
  · exact Or.inl ⟨c, h, fun x => by simp [Real.norm_eq_abs, sq_abs]; nlinarith⟩

theorem isStable_scalar_iff {c : ℝ} : IsStable (c • ContinuousLinearMap.id ℝ ℝ) ↔ 0 < c := by
  constructor
  · rintro ⟨m, hm, h⟩; have := h 1; simp at this; linarith
  · exact fun h => ⟨c, h, fun x => by simp [Real.norm_eq_abs, sq_abs]; nlinarith⟩

end Scalar

section ScalarQueries

variable {X : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X] [FiniteDimensional ℝ X]
  {D : Set X} (hD : IsCompact D) {R : ℝ} {Ψ : WithLp 2 (X × ℝ) → ℝ} (hΨ : ContDiff ℝ 2 Ψ) {h h' : X → ℝ → ℝ}
  (h1 : ∀ x y, HasDerivAt (fun y => Ψ (WithLp.toLp 2 (x, y))) (h x y) y)
  (h2 : ∀ x y, HasDerivAt (h x) (h' x y) y)

include hΨ h1

theorem residual_right_scalar (x : D) (y : ℝ) :
    (queryRight hD (isCompact_closedBall (0 : ℝ) R)).residual (gradient Ψ) x y = h x.1 y := by
  rw [residual_queryRight hD _ (hΨ.differentiable two_ne_zero)]
  exact (h1 x.1 y).hasGradientAt'.gradient

include h2

theorem residual'_right_scalar (x : D) (y : ℝ) :
    (queryRight hD (isCompact_closedBall (0 : ℝ) R)).residual' (gradient Ψ) x y =
      h' x.1 y • ContinuousLinearMap.id ℝ ℝ := by
  refine Query.residual'_eq _ (contDiff_gradient hΨ) ?_
  rw [show (queryRight hD (isCompact_closedBall (0 : ℝ) R)).residual (gradient Ψ) x = h x.1 from
    funext fun y => residual_right_scalar hD hΨ h1 x y]
  refine (h2 x.1 y).hasFDerivAt.congr_fderiv ?_
  ext; simp

/-- With one real unknown a target is regular if at every critical point of the fibre in the window the second
derivative is not zero, and the critical point is interior. -/
theorem regular_right_scalar (hc : ∀ x ∈ D, ∀ y, |y| ≤ R → h x y = 0 → |y| < R ∧ h' x y ≠ 0) :
    (queryRight hD (isCompact_closedBall (0 : ℝ) R)).Regular (gradient Ψ) := by
  intro x y hy h0
  rw [residual_right_scalar hD hΨ h1] at h0
  obtain ⟨hyR, hne⟩ := hc x.1 x.2 y (by simpa using hy) h0
  rw [residual'_right_scalar hD hΨ h1 h2]
  exact ⟨ball_subset_interior_closedBall (by simpa using hyR), scalar_conditions hne⟩

end ScalarQueries

/-! ### Item 2: finitely many branches -/

section Branches

variable {I : Type*} [Fintype I]

/-- `P(y) = ∏ (y - a_i)` satisfies `P' = P S` with `S = ∑ 1/(y - a_i)` off its roots. -/
theorem hasDerivAt_branchProd (a : I → ℝ) {y : ℝ} (hy : ∀ i, y ≠ a i) :
    HasDerivAt (fun y => ∏ i, (y - a i)) ((∏ i, (y - a i)) * ∑ i, (y - a i)⁻¹) y := by
  classical
  have h := HasDerivAt.fun_finsetProd (u := Finset.univ) (f := fun i y => y - a i) (f' := fun _ => 1)
    (x := y) fun i _ => (hasDerivAt_id y).sub_const (a i)
  refine h.congr_deriv ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ i)]
  have := sub_ne_zero.2 (hy i)
  field_simp
  simp

/-- At a critical point `P P' = 0` of `½ P²`: on a branch the second derivative `P'² + P P''` is positive;
off the branches it is negative, and the point lies between two of them. -/
theorem branch_critical [Nonempty I] {a : I → ℝ} (ha : Function.Injective a) {p : Polynomial ℝ}
    (hp : p = ∏ i, (Polynomial.X - Polynomial.C (a i))) {y : ℝ}
    (h0 : p.eval y * p.derivative.eval y = 0) :
    ((∃ i, y = a i) ∧ 0 < p.derivative.eval y ^ 2 + p.eval y * p.derivative.derivative.eval y) ∨
      ((∀ i, y ≠ a i) ∧ p.derivative.eval y ^ 2 + p.eval y * p.derivative.derivative.eval y < 0 ∧
        (∃ i, a i < y) ∧ ∃ i, y < a i) := by
  have hev : ∀ y, p.eval y = ∏ i, (y - a i) := fun y => by simp [hp, Polynomial.eval_prod]
  by_cases hr : ∃ i, y = a i
  · refine Or.inl ⟨hr, ?_⟩
    obtain ⟨i, rfl⟩ := hr
    have hz : p.eval (a i) = 0 := by rw [hev]; exact Finset.prod_eq_zero (Finset.mem_univ i) (sub_self _)
    have hsep : p.Separable := by rw [hp]; exact Polynomial.separable_prod_X_sub_C_iff.2 ha
    have hd : p.derivative.eval (a i) ≠ 0 := by
      have := hsep.aeval_derivative_ne_zero (x := a i) (by simpa using hz)
      simpa using this
    rw [hz, zero_mul, add_zero]; positivity
  · push Not at hr
    have hpne : p.eval y ≠ 0 := by
      rw [hev]; exact Finset.prod_ne_zero_iff.2 fun i _ => sub_ne_zero.2 (hr i)
    have hd0 : p.derivative.eval y = 0 := (mul_eq_zero.1 h0).resolve_left hpne
    have hS : ∀ z, (∀ i, z ≠ a i) → p.derivative.eval z = p.eval z * ∑ i, (z - a i)⁻¹ := fun z hz => by
      have e : (fun z => p.eval z) = fun z => ∏ i, (z - a i) := funext hev
      have := hasDerivAt_branchProd a hz
      rw [← e, ← hev] at this
      exact (p.hasDerivAt z).unique this
    have hS0 : ∑ i, (y - a i)⁻¹ = 0 := by
      have := hS y hr; rw [hd0] at this
      exact (mul_eq_zero.1 this.symm).resolve_left hpne
    have hS' : HasDerivAt (fun z => ∑ i, (z - a i)⁻¹) (∑ i, -1 / (y - a i) ^ 2) y :=
      HasDerivAt.fun_sum fun i _ => ((hasDerivAt_id y).sub_const (a i)).fun_inv (sub_ne_zero.2 (hr i))
    have hnear : ∀ᶠ z in 𝓝 y, ∀ i, z ≠ a i :=
      Filter.eventually_all.2 fun i => isOpen_ne.mem_nhds (hr i)
    have hdd : p.derivative.derivative.eval y = p.eval y * ∑ i, -1 / (y - a i) ^ 2 := by
      have h1 : HasDerivAt (fun z => p.eval z * ∑ i, (z - a i)⁻¹) _ y := (p.hasDerivAt y).mul hS'
      have h2 := (p.derivative.hasDerivAt y).congr_of_eventuallyEq
        (hnear.mono fun z hz => (hS z hz).symm)
      rw [h2.unique h1, hd0]; simp
    have hneg : ∑ i, -1 / (y - a i) ^ 2 < 0 :=
      Finset.sum_neg (fun i _ => div_neg_of_neg_of_pos (by norm_num)
        (by have := sub_ne_zero.2 (hr i); positivity)) Finset.univ_nonempty
    refine Or.inr ⟨hr, ?_, ?_, ?_⟩
    · rw [hd0, hdd]
      have : 0 < p.eval y ^ 2 := by positivity
      nlinarith
    · by_contra hcon
      push Not at hcon
      have : ∑ i, (y - a i)⁻¹ < 0 := Finset.sum_neg (fun i _ => inv_lt_zero.2
        (sub_neg.2 (lt_of_le_of_ne (hcon i) (hr i)))) Finset.univ_nonempty
      linarith
    · by_contra hcon
      push Not at hcon
      have : 0 < ∑ i, (y - a i)⁻¹ := Finset.sum_pos (fun i _ => inv_pos.2
        (sub_pos.2 (lt_of_le_of_ne (hcon i) (hr i).symm))) Finset.univ_nonempty
      linarith

variable {X : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X] [FiniteDimensional ℝ X]

/-- `Ψ(x, y) = ½ ∏ (y - f_i x)²`. -/
noncomputable def branchEnergy (f : I → X → ℝ) (z : WithLp 2 (X × ℝ)) : ℝ :=
  1 / 2 * (∏ i, (z.snd - f i z.fst)) ^ 2

/-- The polynomial `∏ (Y - f_i x)`. -/
noncomputable def branchPoly (f : I → X → ℝ) (x : X) : Polynomial ℝ :=
  ∏ i, (Polynomial.X - Polynomial.C (f i x))

variable {f : I → X → ℝ} (hf : ∀ i, ContDiff ℝ 2 (f i)) {D : Set X} (hD : IsCompact D) {R : ℝ}

include hf in
omit [FiniteDimensional ℝ X] in
theorem contDiff_branchEnergy : ContDiff ℝ 2 (branchEnergy f) := by
  have h1 : ContDiff ℝ 2 fun z : WithLp 2 (X × ℝ) => z.fst := (WithLp.fstL 2 ℝ X ℝ).contDiff
  have h2 : ContDiff ℝ 2 fun z : WithLp 2 (X × ℝ) => z.snd := (WithLp.sndL 2 ℝ X ℝ).contDiff
  exact contDiff_const.mul ((contDiff_prod fun i _ => h2.sub ((hf i).comp h1)).pow 2)

omit [NormedAddCommGroup X] [InnerProductSpace ℝ X] [FiniteDimensional ℝ X] in
theorem hasDerivAt_branchEnergy (x : X) (y : ℝ) :
    HasDerivAt (fun y => branchEnergy f (WithLp.toLp 2 (x, y)))
      ((branchPoly f x).eval y * (branchPoly f x).derivative.eval y) y := by
  have e : (fun y => branchEnergy f (WithLp.toLp 2 (x, y))) =
      fun y => 1 / 2 * (branchPoly f x).eval y ^ 2 := by
    funext y; simp [branchEnergy, branchPoly, Polynomial.eval_prod]
  rw [e]
  refine ((((branchPoly f x).hasDerivAt y).fun_pow 2).const_mul (1 / 2 : ℝ)).congr_deriv ?_
  simp; ring

omit [NormedAddCommGroup X] [InnerProductSpace ℝ X] [FiniteDimensional ℝ X] in
theorem hasDerivAt_branchResidual (x : X) (y : ℝ) :
    HasDerivAt (fun y => (branchPoly f x).eval y * (branchPoly f x).derivative.eval y)
      ((branchPoly f x).derivative.eval y ^ 2 +
        (branchPoly f x).eval y * (branchPoly f x).derivative.derivative.eval y) y := by
  refine (((branchPoly f x).hasDerivAt y).fun_mul ((branchPoly f x).derivative.hasDerivAt y)).congr_deriv ?_
  ring

variable [Nonempty I] (hinj : ∀ x ∈ D, Function.Injective fun i => f i x) (hR : ∀ x ∈ D, ∀ i, |f i x| < R)

include hf hinj hR

/-- **Finitely many distinct scalar branches are a regular target.** -/
theorem regular_branchEnergy :
    (queryRight hD (isCompact_closedBall (0 : ℝ) R)).Regular (gradient (branchEnergy f)) := by
  refine regular_right_scalar hD (contDiff_branchEnergy hf) hasDerivAt_branchEnergy
    hasDerivAt_branchResidual fun x hx y _ h0 => ?_
  rcases branch_critical (hinj x hx) rfl h0 with ⟨⟨i, hi⟩, hpos⟩ | ⟨-, hneg, ⟨i, hi⟩, ⟨j, hj⟩⟩
  · exact ⟨by rw [hi]; exact hR x hx i, hpos.ne'⟩
  · have h1 := abs_lt.1 (hR x hx i)
    have h2 := abs_lt.1 (hR x hx j)
    exact ⟨abs_lt.2 ⟨by linarith, by linarith⟩, hneg.ne⟩

/-- Matching the answers of `Ψ` is approximating all branches: the stable answers are near the branches, and
every branch has one. -/
theorem stable_answers_of_match {g₁ : WithLp 2 (X × ℝ) → WithLp 2 (X × ℝ)} {η : ℝ}
    (h : (queryRight hD (isCompact_closedBall (0 : ℝ) R)).AnswersMatch (gradient (branchEnergy f)) g₁ η)
    (x : D) :
    (∀ i, ∃ y : ℝ, |y| ≤ R ∧ (queryRight hD (isCompact_closedBall (0 : ℝ) R)).residual g₁ x y = 0 ∧
      IsStable ((queryRight hD (isCompact_closedBall (0 : ℝ) R)).residual' g₁ x y) ∧ |y - f i x.1| ≤ η) ∧
    ∀ y : ℝ, |y| ≤ R → (queryRight hD (isCompact_closedBall (0 : ℝ) R)).residual g₁ x y = 0 →
      IsStable ((queryRight hD (isCompact_closedBall (0 : ℝ) R)).residual' g₁ x y) →
      ∃ i, |y - f i x.1| ≤ η := by
  have hres := residual_right_scalar (R := R) hD (contDiff_branchEnergy hf) hasDerivAt_branchEnergy x
  have hres' := residual'_right_scalar (R := R) hD (contDiff_branchEnergy hf) hasDerivAt_branchEnergy
    hasDerivAt_branchResidual x
  have hst : ∀ y : ℝ, (branchPoly f x.1).eval y * (branchPoly f x.1).derivative.eval y = 0 →
      (IsStable ((queryRight hD (isCompact_closedBall (0 : ℝ) R)).residual' (gradient (branchEnergy f)) x y)
        ↔ ∃ i, y = f i x.1) := fun y h0 => by
    rw [hres' y, isStable_scalar_iff]
    rcases branch_critical (hinj x.1 x.2) rfl h0 with ⟨hi, hpos⟩ | ⟨hn, hneg, -⟩
    · exact ⟨fun _ => hi, fun _ => hpos⟩
    · exact ⟨fun hp => absurd hp hneg.not_gt, fun ⟨i, hi⟩ => absurd hi (hn i)⟩
  obtain ⟨e, he⟩ := h x
  constructor
  · intro i
    have h0 : (branchPoly f x.1).eval (f i x.1) * (branchPoly f x.1).derivative.eval (f i x.1) = 0 := by
      have : (branchPoly f x.1).eval (f i x.1) = 0 := by
        simp only [branchPoly, Polynomial.eval_prod]
        exact Finset.prod_eq_zero (Finset.mem_univ i) (by simp)
      rw [this, zero_mul]
    let y₀ : (queryRight hD (isCompact_closedBall (0 : ℝ) R)).Answer (gradient (branchEnergy f)) x :=
      ⟨f i x.1, by simpa using (hR x.1 x.2 i).le, (hres _).trans h0⟩
    refine ⟨(e y₀).1, by simpa using (e y₀).2.1, (e y₀).2.2, (he y₀).2.1 ((hst _ h0).2 ⟨i, rfl⟩), ?_⟩
    have := (he y₀).1
    rwa [Real.dist_eq] at this
  · intro y hy h0 hs
    let y₁ : (queryRight hD (isCompact_closedBall (0 : ℝ) R)).Answer g₁ x := ⟨y, by simpa using hy, h0⟩
    obtain ⟨y₀, hy₀⟩ := e.surjective y₁
    have hd := he y₀
    rw [hy₀] at hd
    obtain ⟨i, hi⟩ := (hst y₀.1 ((hres _).symm.trans y₀.2.2)).1 (hd.2.2 hs)
    refine ⟨i, ?_⟩
    have := hd.1
    rw [Real.dist_eq, hi] at this
    exact this

end Branches

/-! ### Item 3: the circle, in both directions -/

section Circle

/-- `Ψ(x, y) = ¼ (x² + y² - 1)²`. -/
noncomputable def circleEnergy (z : WithLp 2 (ℝ × ℝ)) : ℝ := 1 / 4 * (z.fst ^ 2 + z.snd ^ 2 - 1) ^ 2

theorem contDiff_circleEnergy : ContDiff ℝ 2 circleEnergy := by
  have h1 : ContDiff ℝ 2 fun z : WithLp 2 (ℝ × ℝ) => z.fst := (WithLp.fstL 2 ℝ ℝ ℝ).contDiff
  have h2 : ContDiff ℝ 2 fun z : WithLp 2 (ℝ × ℝ) => z.snd := (WithLp.sndL 2 ℝ ℝ ℝ).contDiff
  exact contDiff_const.mul ((((h1.pow 2).add (h2.pow 2)).sub contDiff_const).pow 2)

private theorem hasDerivAt_circle (x y : ℝ) :
    HasDerivAt (fun y => 1 / 4 * (x ^ 2 + y ^ 2 - 1) ^ 2) ((x ^ 2 + y ^ 2 - 1) * y) y := by
  refine ((((((hasDerivAt_id y).fun_pow 2).const_add (x ^ 2)).sub_const 1).fun_pow 2).const_mul
    (1 / 4 : ℝ)).congr_deriv ?_
  simp; ring

private theorem hasDerivAt_circle' (x y : ℝ) :
    HasDerivAt (fun y => (x ^ 2 + y ^ 2 - 1) * y) (x ^ 2 + 3 * y ^ 2 - 1) y := by
  refine ((((((hasDerivAt_id y).fun_pow 2).const_add (x ^ 2)).sub_const 1)).fun_mul
    (hasDerivAt_id y)).congr_deriv ?_
  simp; ring

private theorem circle_critical {R x y : ℝ} (hR : 1 < R) (hx : |x| < 1) (h0 : (x ^ 2 + y ^ 2 - 1) * y = 0) :
    |y| < R ∧ x ^ 2 + 3 * y ^ 2 - 1 ≠ 0 := by
  have hx2 : x ^ 2 < 1 := (sq_lt_one_iff_abs_lt_one x).2 hx
  rcases mul_eq_zero.1 h0 with h | h
  · have hy : |y| ≤ 1 := (sq_le_one_iff_abs_le_one y).1 (by nlinarith [sq_nonneg x])
    exact ⟨hy.trans_lt hR, by nlinarith⟩
  · subst h
    exact ⟨by simpa using one_pos.trans hR, by nlinarith⟩

variable {D : Set ℝ} (hD : IsCompact D) (hD1 : ∀ x ∈ D, |x| < 1) {R : ℝ} (hR : 1 < R)

include hD1 hR

/-- **The circle away from its branch points `x = ±1` is a regular target**, for the query `x → y`. -/
theorem regular_circle_right :
    (queryRight hD (isCompact_closedBall (0 : ℝ) R)).Regular (gradient circleEnergy) :=
  regular_right_scalar hD contDiff_circleEnergy (h := fun x y => (x ^ 2 + y ^ 2 - 1) * y)
    (h' := fun x y => x ^ 2 + 3 * y ^ 2 - 1) hasDerivAt_circle hasDerivAt_circle'
    fun x hx _ _ h0 => circle_critical hR (hD1 x hx) h0

/-- The same for the query `y → x`. -/
theorem regular_circle_left :
    (queryLeft hD (isCompact_closedBall (0 : ℝ) R)).Regular (gradient circleEnergy) := by
  have hres : ∀ (y : D) (x : ℝ), (queryLeft hD (isCompact_closedBall (0 : ℝ) R)).residual
      (gradient circleEnergy) y x = (y.1 ^ 2 + x ^ 2 - 1) * x := fun y x => by
    rw [residual_queryLeft hD _ (contDiff_circleEnergy.differentiable two_ne_zero)]
    have e : (fun x : ℝ => circleEnergy (WithLp.toLp 2 (x, y.1))) =
        fun x => 1 / 4 * (y.1 ^ 2 + x ^ 2 - 1) ^ 2 := by
      funext x; change 1 / 4 * (x ^ 2 + y.1 ^ 2 - 1) ^ 2 = _; ring
    rw [e]
    exact (hasDerivAt_circle y.1 x).hasGradientAt'.gradient
  intro y x hx h0
  rw [hres] at h0
  obtain ⟨hxR, hne⟩ := circle_critical hR (hD1 y.1 y.2) h0
  have hd : (queryLeft hD (isCompact_closedBall (0 : ℝ) R)).residual' (gradient circleEnergy) y x =
      (y.1 ^ 2 + 3 * x ^ 2 - 1) • ContinuousLinearMap.id ℝ ℝ := by
    refine Query.residual'_eq _ (contDiff_gradient contDiff_circleEnergy) ?_
    rw [show (queryLeft hD (isCompact_closedBall (0 : ℝ) R)).residual (gradient circleEnergy) y =
      fun x => (y.1 ^ 2 + x ^ 2 - 1) * x from funext (hres y)]
    refine (hasDerivAt_circle' y.1 x).hasFDerivAt.congr_fderiv ?_
    ext; simp
  rw [hd]
  exact ⟨ball_subset_interior_closedBall (by simpa using hxR), scalar_conditions hne⟩

end Circle

/-! ### What Theorem 4 gives for them -/

section Corollaries

variable {K : Type*} [Fintype K] {T : Type*} [NormedAddCommGroup T] [NormedSpace ℝ T] [HasContDiffBump T]
  (c α σ : K → ℝ) (hc : ∀ k, 0 < c k) (τ : K → T) (k₀ : K) (hα : α k₀ ≠ 0)
  (hlevel : ∀ k, τ k = τ k₀ → α k = α k₀ ∧ σ k = σ k₀) {η : ℝ} (hη : 0 < η)
  {s : ℝ → ℝ} (hs : ContDiff ℝ 2 s) (hs' : ¬ ∃ p : Polynomial ℝ, ∀ x, s x = p.eval x) {R : ℝ}

include hc hα hlevel hη hs hs'

/-- **Universal approximation of functions**: for some network, the learner's query `x → y` has exactly one
answer in the window for every `x ∈ D`; it is stable and within `η` of `f x`. -/
theorem universal_approximation_function {X W : Type u}
    [NormedAddCommGroup X] [InnerProductSpace ℝ X] [FiniteDimensional ℝ X]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] [FiniteDimensional ℝ W]
    (hP : PinkusDensity 2 (WithLp 2 (X × W) × T)) (e : K → WithLp 2 (X × W)) (l : WithLp 2 (X × W))
    {f : X → W} (hf : ContDiff ℝ 2 f) {D : Set X} (hD : IsCompact D) (hR : ∀ x ∈ D, ‖f x‖ < R) :
    ∃ N ∈ shallowNets (WithLp 2 (X × W) × T) s, ∀ x : D,
      ∃ y : W, (‖y‖ ≤ R ∧ (queryRight hD (isCompact_closedBall (0 : W) R)).residual
          (gradient (nodeEnergy c α σ e τ l N)) x y = 0) ∧
        ‖y - f x.1‖ ≤ η ∧ IsStable ((queryRight hD (isCompact_closedBall (0 : W) R)).residual'
          (gradient (nodeEnergy c α σ e τ l N)) x y) ∧
        ∀ y' : W, ‖y'‖ ≤ R → (queryRight hD (isCompact_closedBall (0 : W) R)).residual
          (gradient (nodeEnergy c α σ e τ l N)) x y' = 0 → y' = y := by
  obtain ⟨N, hN, h⟩ := exists_energy_network_of_pinkus c α σ hc e τ k₀ hα hlevel
    (fun _ : Unit => queryRight hD (isCompact_closedBall (0 : W) R)) hη hP hs hs' l
    (contDiff_functionEnergy hf) fun _ => regular_functionEnergy hf hD hR
  exact ⟨N, hN, existsUnique_answer_of_match hf hD hR (h ())⟩

/-- **Universal approximation of finitely many branches**: for some network, for every `x ∈ D`, every branch
has a stable answer within `η`, and every stable answer in the window is within `η` of a branch. -/
theorem universal_approximation_branches {X : Type}
    [NormedAddCommGroup X] [InnerProductSpace ℝ X] [FiniteDimensional ℝ X]
    (hP : PinkusDensity 2 (WithLp 2 (X × ℝ) × T)) (e : K → WithLp 2 (X × ℝ)) (l : WithLp 2 (X × ℝ))
    {I : Type*} [Fintype I] [Nonempty I] {f : I → X → ℝ} (hf : ∀ i, ContDiff ℝ 2 (f i)) {D : Set X}
    (hD : IsCompact D) (hinj : ∀ x ∈ D, Function.Injective fun i => f i x)
    (hR : ∀ x ∈ D, ∀ i, |f i x| < R) :
    ∃ N ∈ shallowNets (WithLp 2 (X × ℝ) × T) s, ∀ x : D,
      (∀ i, ∃ y : ℝ, |y| ≤ R ∧ (queryRight hD (isCompact_closedBall (0 : ℝ) R)).residual
          (gradient (nodeEnergy c α σ e τ l N)) x y = 0 ∧
        IsStable ((queryRight hD (isCompact_closedBall (0 : ℝ) R)).residual'
          (gradient (nodeEnergy c α σ e τ l N)) x y) ∧ |y - f i x.1| ≤ η) ∧
      ∀ y : ℝ, |y| ≤ R → (queryRight hD (isCompact_closedBall (0 : ℝ) R)).residual
          (gradient (nodeEnergy c α σ e τ l N)) x y = 0 →
        IsStable ((queryRight hD (isCompact_closedBall (0 : ℝ) R)).residual'
          (gradient (nodeEnergy c α σ e τ l N)) x y) → ∃ i, |y - f i x.1| ≤ η := by
  obtain ⟨N, hN, h⟩ := exists_energy_network_of_pinkus c α σ hc e τ k₀ hα hlevel
    (fun _ : Unit => queryRight hD (isCompact_closedBall (0 : ℝ) R)) hη hP hs hs' l
    (contDiff_branchEnergy hf) fun _ => regular_branchEnergy hf hD hinj hR
  exact ⟨N, hN, stable_answers_of_match hf hD hinj hR (h ())⟩

/-- **One network for both directions of the circle.** -/
theorem universal_approximation_circle (hP : PinkusDensity 2 (WithLp 2 (ℝ × ℝ) × T))
    (e : K → WithLp 2 (ℝ × ℝ)) (l : WithLp 2 (ℝ × ℝ)) {D : Set ℝ} (hD : IsCompact D)
    (hD1 : ∀ x ∈ D, |x| < 1) (hR : 1 < R) :
    ∃ N ∈ shallowNets (WithLp 2 (ℝ × ℝ) × T) s,
      (queryRight hD (isCompact_closedBall (0 : ℝ) R)).AnswersMatch (gradient circleEnergy)
        (gradient (nodeEnergy c α σ e τ l N)) η ∧
      (queryLeft hD (isCompact_closedBall (0 : ℝ) R)).AnswersMatch (gradient circleEnergy)
        (gradient (nodeEnergy c α σ e τ l N)) η := by
  obtain ⟨N, hN, h⟩ := exists_energy_network_of_pinkus c α σ hc e τ k₀ hα hlevel
    (fun b : Bool => if b then queryRight hD (isCompact_closedBall (0 : ℝ) R)
      else queryLeft hD (isCompact_closedBall (0 : ℝ) R)) hη hP hs hs' l contDiff_circleEnergy
    (fun b => by
      cases b
      · exact regular_circle_left hD hD1 hR
      · exact regular_circle_right hD hD1 hR)
  exact ⟨N, hN, h true, h false⟩

end Corollaries

end Lenticulum
