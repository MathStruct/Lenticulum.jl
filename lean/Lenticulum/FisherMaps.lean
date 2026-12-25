import Lenticulum.FisherPrecision

/-!
# The Fisher metric for parameters in the linear maps

`vault/Research Questions/RQ-005 A Chain Rule for the Fisher Metric on Factor Graphs.md`, after `FisherPrecision.lean`. The linear maps `A`, the precision `W` and the offsets `f` of the residuals `A x - f` all depend on the parameters.

* `canonical_fisher`: the metric of the evidence `H x` when the joint precision and the potential depend on the parameters in any way. `model_fisher`: the case of a factor graph.
* `metric_local`: only the entries of `seenCov` between the variables of two factors count. `loopy_seen`, `loopy_columns`: two runs of propagation give `seenCov` times a vector exactly, with any number of loops.
* `gauss`: the Gauss–Newton metric, the mean square of the derivative of the residuals. `le_twice`: the metric is at most twice as large if the mean residuals are zero. `sharp`, `gauge`, `unfitted`: the factor two is needed,
  no bound from below
  holds, and without the condition no bound from above.
-/

open Matrix MeasureTheory ProbabilityTheory

namespace Lenticulum.FisherMaps

open FisherGaussian FisherTree GaussianMoments
open FisherPrecision (Der fisher form_conj spread spread_eq trace_mul_nonneg local_inv)

variable {V R O K : Type*} [Fintype V] [DecidableEq V] [Fintype R] [DecidableEq R] [Fintype O] [DecidableEq O] [DecidableEq K]

/-- The covariance of the variables that the observation `H x` can see, for the joint precision `L`: the covariance without the data minus the one with the data. -/
noncomputable def seenCov (L : Matrix V V ℝ) (H : Matrix O V ℝ) : Matrix V V ℝ := L⁻¹ * Hᵀ * (H * L⁻¹ * Hᵀ)⁻¹ * H * L⁻¹

/-- The entry of the metric for two parameters that move the joint precision by `M` and `M'` and the potential, at the mean, by `b` and `b'`. `D` is `seenCov`. -/
noncomputable def entry (D M M' : Matrix V V ℝ) (b b' : V → ℝ) : ℝ := 1 / 2 * (M * D * M' * D).trace + b ⬝ᵥ D *ᵥ b'

/-! ### The metric from the definition -/

/-- **The metric of the evidence** when the joint precision `L` and the potential `h` depend on the parameters, from the definition as the mean of a product of two scores. -/
theorem canonical_fisher {L : (K → ℝ) → Matrix V V ℝ} {h : (K → ℝ) → V → ℝ} {θ : K → ℝ} {H : Matrix O V ℝ} (hL : (L θ).PosDef) (hH : Function.Injective Hᵀ.mulVec) {L' : K → Matrix V V ℝ} {h' : K → V → ℝ}
    (h1 : ∀ a, Der (fun t => L (Function.update θ a t)) (L' a) (θ a)) (hs : ∀ a, (L' a)ᵀ = L' a) (h2 : ∀ a i, HasDerivAt (fun t => h (Function.update θ a t) i) (h' a i) (θ a)) (a b : K) :
    fisher (fun θ => (H * (L θ)⁻¹ * Hᵀ)⁻¹) (fun θ => (H * (L θ)⁻¹) *ᵥ h θ) θ a b = entry (seenCov (L θ) H) (L' a) (L' b) (h' a - L' a *ᵥ ((L θ)⁻¹ *ᵥ h θ)) (h' b - L' b *ᵥ ((L θ)⁻¹ *ᵥ h θ)) := by
  have hc : (H * (L θ)⁻¹ * Hᵀ).PosDef := by
    have := prec_posDef hL.inv hH
    rwa [prec, transpose_transpose] at this
  have s1 := symm_of hL.inv
  have s2 := symm_of hc.inv
  obtain ⟨G, hG⟩ : ∃ G, G = (L θ)⁻¹ := ⟨_, rfl⟩
  obtain ⟨E, hE⟩ : ∃ E, E = (H * G * Hᵀ)⁻¹ := ⟨_, rfl⟩
  have d1 : ∀ a, Der (fun t => (L (Function.update θ a t))⁻¹) (-(G * L' a * G)) (θ a) := fun a => by
    have h4 := (h1 a).inv (by rw [Function.update_eq_self]; exact unit_of hL)
    rwa [Function.update_eq_self, ← hG] at h4
  have d2 : ∀ a, Der (fun t => (H * (L (Function.update θ a t))⁻¹ * Hᵀ)⁻¹) (E * H * G * L' a * (G * Hᵀ * E)) (θ a) := fun a => by
    have h3 := ((Der.const H).mul (d1 a)).mul (Der.const (t := θ a) Hᵀ)
    simp only [Matrix.zero_mul, zero_add, Matrix.mul_zero, add_zero] at h3
    have h4 := h3.inv (by rw [Function.update_eq_self]; exact unit_of hc)
    rw [Function.update_eq_self, ← hG, ← hE] at h4
    simpa only [Matrix.mul_neg, Matrix.neg_mul, neg_neg, Matrix.mul_assoc] using h4
  have d3 : ∀ a i, HasDerivAt (fun t => ((H * (L (Function.update θ a t))⁻¹) *ᵥ h (Function.update θ a t)) i) (((H * G) *ᵥ (h' a - L' a *ᵥ (G *ᵥ h θ))) i) (θ a) := fun a i => by
    have h3 := ((Der.const H).mul (d1 a)).mulVec (h2 a) i
    simp only [Function.update_eq_self, Matrix.zero_mul, zero_add, ← hG] at h3
    refine h3.congr_deriv (congrFun ?_ i)
    simp only [mulVec_sub, mulVec_mulVec, Matrix.mul_neg, neg_mulVec, Matrix.mul_assoc]
    abel
  rw [← hG] at s1 s2
  rw [← hE] at s2
  have hsE : ∀ a, (E * H * G * L' a * (G * Hᵀ * E))ᵀ = E * H * G * L' a * (G * Hᵀ * E) := fun a => by
    simp only [transpose_mul, transpose_transpose, s1, s2, hs, Matrix.mul_assoc]
  have hu : E * (H * G * Hᵀ) = 1 := by rw [hE, hG]; exact nonsing_inv_mul _ (unit_of hc)
  have hE' : ((H * G * Hᵀ)⁻¹)⁻¹ = H * G * Hᵀ := by rw [hG]; exact nonsing_inv_nonsing_inv _ (unit_of hc)
  rw [FisherPrecision.gaussian_fisher (P := fun θ => (H * (L θ)⁻¹ * Hᵀ)⁻¹) hc.inv d2 hsE d3, ← hG, hE', ← hE, entry, seenCov, ← hG, ← hE]
  congr 1
  · congr 1
    have e1 : ∀ X : Matrix V V ℝ, E * H * G * X * (G * Hᵀ * E) * (H * G * Hᵀ) = E * (H * G * X * (G * Hᵀ)) := fun X => by
      rw [show E * H * G * X * (G * Hᵀ * E) * (H * G * Hᵀ) = E * H * G * X * (G * Hᵀ) * (E * (H * G * Hᵀ)) by simp only [Matrix.mul_assoc], hu, Matrix.mul_one]
      simp only [Matrix.mul_assoc]
    rw [Matrix.mul_assoc _ _ (H * G * Hᵀ), e1, e1]
    rw [show E * (H * G * L' a * (G * Hᵀ)) * (E * (H * G * L' b * (G * Hᵀ))) = (E * H * G) * (L' a * (G * Hᵀ * E * H * G) * L' b * (G * Hᵀ)) by simp only [Matrix.mul_assoc], trace_mul_comm]
    simp only [Matrix.mul_assoc]
  · generalize h' a - _ = u
    generalize h' b - _ = v
    rw [show G * Hᵀ * E * H * G = (H * G)ᵀ * E * (H * G) by simp only [transpose_mul, s1, Matrix.mul_assoc]]
    exact form_conj _ _ _ _

/-- What a parameter does to the joint precision, if it moves the maps by `A'` and the precision of the residuals by `W'`. -/
def moved (W : Matrix R R ℝ) (A A' : Matrix R V ℝ) (W' : Matrix R R ℝ) : Matrix V V ℝ := A'ᵀ * W * A + Aᵀ * W' * A + Aᵀ * W * A'

/-- What it does to the potential, at the mean `μ`. The first factor of each term is local: `f - A μ` is the mean residual. -/
def pushed (W : Matrix R R ℝ) (A A' : Matrix R V ℝ) (W' : Matrix R R ℝ) (f f' : R → ℝ) (μ : V → ℝ) : V → ℝ := A'ᵀ *ᵥ (W *ᵥ (f - A *ᵥ μ)) + Aᵀ *ᵥ (W' *ᵥ (f - A *ᵥ μ) + W *ᵥ (f' - A' *ᵥ μ))

omit [DecidableEq R] in
/-- **The metric of a linear Gaussian factor graph** with parameters in the maps, the precisions and the offsets, with the mean `mid W A *ᵥ f` of the variables without the data. -/
theorem model_fisher {A : (K → ℝ) → Matrix R V ℝ} {W : (K → ℝ) → Matrix R R ℝ} {f : (K → ℝ) → R → ℝ} {θ : K → ℝ} {H : Matrix O V ℝ} (hW : (W θ).PosDef) (hA : Function.Injective (A θ).mulVec) (hH : Function.Injective Hᵀ.mulVec)
    {A' : K → Matrix R V ℝ} {W' : K → Matrix R R ℝ} {f' : K → R → ℝ} (h0 : ∀ a, Der (fun t => A (Function.update θ a t)) (A' a) (θ a)) (h1 : ∀ a, Der (fun t => W (Function.update θ a t)) (W' a) (θ a)) (hs : ∀ a, (W' a)ᵀ = W' a)
    (h2 : ∀ a i, HasDerivAt (fun t => f (Function.update θ a t) i) (f' a i) (θ a)) (a b : K) :
    fisher (fun θ => (H * (prec (W θ) (A θ))⁻¹ * Hᵀ)⁻¹) (fun θ => (H * mid (W θ) (A θ)) *ᵥ f θ) θ a b =
      entry (seenCov (prec (W θ) (A θ)) H) (moved (W θ) (A θ) (A' a) (W' a)) (moved (W θ) (A θ) (A' b) (W' b)) (pushed (W θ) (A θ) (A' a) (W' a) (f θ) (f' a) (mid (W θ) (A θ) *ᵥ f θ))
        (pushed (W θ) (A θ) (A' b) (W' b) (f θ) (f' b) (mid (W θ) (A θ) *ᵥ f θ)) := by
  have s := symm_of hW
  have t0 : ∀ a, Der (fun t => (A (Function.update θ a t))ᵀ) (A' a)ᵀ (θ a) := fun a i j => h0 a j i
  have d1 : ∀ a, Der (fun t => prec (W (Function.update θ a t)) (A (Function.update θ a t))) (moved (W θ) (A θ) (A' a) (W' a)) (θ a) := fun a => by
    have h3 := ((t0 a).mul (h1 a)).mul (h0 a)
    simp only [Function.update_eq_self, Matrix.add_mul] at h3
    exact h3
  have d2 : ∀ a i, HasDerivAt (fun t => (((A (Function.update θ a t))ᵀ * W (Function.update θ a t)) *ᵥ f (Function.update θ a t)) i) ((((A' a)ᵀ * W θ + (A θ)ᵀ * W' a) *ᵥ f θ + ((A θ)ᵀ * W θ) *ᵥ f' a) i) (θ a) := fun a i => by
    have h3 := ((t0 a).mul (h1 a)).mulVec (h2 a) i
    simp only [Function.update_eq_self] at h3
    exact h3
  have hm : ∀ θ, (H * mid (W θ) (A θ)) *ᵥ f θ = (H * (prec (W θ) (A θ))⁻¹) *ᵥ (((A θ)ᵀ * W θ) *ᵥ f θ) := fun θ => by rw [mid, mulVec_mulVec]; simp only [Matrix.mul_assoc]
  have hn : (prec (W θ) (A θ))⁻¹ *ᵥ (((A θ)ᵀ * W θ) *ᵥ f θ) = mid (W θ) (A θ) *ᵥ f θ := by rw [mid, mulVec_mulVec]; simp only [Matrix.mul_assoc]
  have hp : ∀ a, ((A' a)ᵀ * W θ + (A θ)ᵀ * W' a) *ᵥ f θ + ((A θ)ᵀ * W θ) *ᵥ f' a - moved (W θ) (A θ) (A' a) (W' a) *ᵥ (mid (W θ) (A θ) *ᵥ f θ) = pushed (W θ) (A θ) (A' a) (W' a) (f θ) (f' a) (mid (W θ) (A θ) *ᵥ f θ) := fun a => by
    generalize mid (W θ) (A θ) *ᵥ f θ = μ
    simp only [moved, pushed, add_mulVec, mulVec_add, mulVec_sub, mulVec_mulVec, Matrix.mul_assoc]
    abel
  simp only [hm]
  rw [canonical_fisher (L := fun θ => prec (W θ) (A θ)) (h := fun θ => ((A θ)ᵀ * W θ) *ᵥ f θ) (prec_posDef hW hA) hH d1 (fun a => ?_) d2, hn, hp, hp]
  simp only [moved, transpose_add, transpose_mul, transpose_transpose, s, hs, Matrix.mul_assoc]
  abel

/-! ### What each factor needs -/

omit [DecidableEq V] in
/-- **Only the entries between the variables of two factors count**: if the first parameter touches the variables in `s` and the second those in `u`, any symmetric `D'` that agrees with `D` between `s` and `u` gives the same entry. -/
theorem metric_local {D D' M M' : Matrix V V ℝ} {b b' : V → ℝ} {s u : Set V} (hD : Dᵀ = D) (hD' : D'ᵀ = D') (h : ∀ v ∈ s, ∀ w ∈ u, D v w = D' v w) (hM : ∀ v w, M v w ≠ 0 → v ∈ s ∧ w ∈ s) (hM' : ∀ v w, M' v w ≠ 0 → v ∈ u ∧ w ∈ u)
    (hb : ∀ v, b v ≠ 0 → v ∈ s) (hb' : ∀ v, b' v ≠ 0 → v ∈ u) : entry D M M' b b' = entry D' M M' b b' := by
  have e1 : M * D * M' = M * D' * M' := by
    ext v y
    simp only [Matrix.mul_apply, Finset.sum_mul]
    refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun w _ => ?_
    by_cases h1 : M v w = 0
    · simp [h1]
    by_cases h2 : M' x y = 0
    · simp [h2]
    rw [h w (hM v w h1).2 x (hM' x y h2).1]
  have e2 : ∀ v y, (M * D' * M') v y ≠ 0 → v ∈ s ∧ y ∈ u := fun v y hn => by
    rw [Matrix.mul_apply] at hn
    obtain ⟨x, _, hx⟩ := Finset.exists_ne_zero_of_sum_ne_zero hn
    have h3 := left_ne_zero_of_mul hx
    rw [Matrix.mul_apply] at h3
    obtain ⟨w, _, hw⟩ := Finset.exists_ne_zero_of_sum_ne_zero h3
    exact ⟨(hM v w (left_ne_zero_of_mul hw)).1, (hM' x y (right_ne_zero_of_mul hx)).2⟩
  rw [entry, entry, e1]
  congr 1
  · congr 1
    simp only [trace, diag]
    refine Finset.sum_congr rfl fun v _ => ?_
    rw [Matrix.mul_apply, Matrix.mul_apply]
    refine Finset.sum_congr rfl fun y _ => ?_
    by_cases h1 : (M * D' * M') v y = 0
    · simp [h1]
    have h2 := e2 v y h1
    rw [show D y v = D v y from congrFun (congrFun hD v) y, show D' y v = D' v y from congrFun (congrFun hD' v) y, h v h2.1 y h2.2]
  · simp only [dotProduct, mulVec, Finset.mul_sum]
    refine Finset.sum_congr rfl fun v _ => Finset.sum_congr rfl fun w _ => ?_
    by_cases h1 : b v = 0
    · simp [h1]
    by_cases h2 : b' w = 0
    · simp [h2]
    rw [h v (hb v h1) w (hb' w h2)]

/-! ### Messages -/

omit [DecidableEq R] in
theorem seenCov_eq {W : Matrix R R ℝ} {A : Matrix R V ℝ} {H : Matrix O V ℝ} (hW : W.PosDef) (hA : Function.Injective A.mulVec) : seenCov (prec W A) H = seenMetric W A H (A * (prec W A)⁻¹) := by
  have hp := prec_posDef hW hA
  have e : H * mid W A * (A * (prec W A)⁻¹) = H * (prec W A)⁻¹ := by
    have h1 : (prec W A)⁻¹ * (Aᵀ * W * A) = 1 := nonsing_inv_mul _ (unit_of hp)
    rw [mid]
    generalize (prec W A)⁻¹ = G at *
    rw [show H * (G * Aᵀ * W) * (A * G) = H * (G * (Aᵀ * W * A)) * G by simp only [Matrix.mul_assoc], h1, Matrix.mul_one]
  rw [seenMetric, e, seenCov, transpose_mul, symm_of hp.inv]
  simp only [Matrix.mul_assoc]

section Loopy

open SeveralLoops LoopWords GraphWords GraphExistence GraphMeans FisherLoopy
open scoped ComplexOrder MatrixOrder

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type*} [Fintype ι] {s t : ι → I} {hid : (Σ v, m v) → Prop} [DecidablePred hid]
  {W : Matrix R R ℝ} {A : Matrix R (Σ v, m v) ℝ} {S : ∀ v, Matrix (m v) (m v) ℂ} {C : ∀ i, Matrix (m (s i)) (m (t i)) ℂ}

/-- A real vector as a potential. -/
def source (c : (Σ v, m v) → ℝ) (v : I) (k : m v) : ℂ := (c ⟨v, k⟩ : ℝ)

/-- The means without the data minus those with the observed components clamped to zero. -/
noncomputable def difference (hid : (Σ v, m v) → Prop) [DecidablePred hid] (p : ∀ v, m v → ℂ) (p' : ∀ v, Hidden hid v → ℂ) (w : Σ v, m v) : ℝ := (p w.1 w.2).re - if h : hid w then (p' w.1 ⟨w.2, h⟩).re else 0

omit [DecidableEq R] in
/-- **The visible covariance times a vector from loopy propagation**, exactly, at any fixed points of the two runs with positive beliefs, for any number of loops. -/
theorem loopy_seen (hW : W.PosDef) (hA : Function.Injective A.mulVec) (hΛ : (prec W A).map (fun a : ℝ => (a : ℂ)) = whole s t S C) {c : (Σ v, m v) → ℝ}
    {x : Messages m s t} {ν : Potentials m s t} (hx : next S C x = x) (h0 : 0 ≤ x) (hp : ∀ v, (S v - load x v).PosDef) (hν : nextPot S C (source c) x ν = ν)
    {x' : Messages (Hidden hid) s t} {ν' : Potentials (Hidden hid) s t} (hx' : next (cutS hid S) (cutR hid C) x' = x') (h0' : 0 ≤ x') (hp' : ∀ v, (cutS hid S v - load x' v).PosDef)
    (hν' : nextPot (cutS hid S) (cutR hid C) (cutPot hid (source c)) x' ν' = ν') :
    difference hid (mean S (source c) x ν) (mean (cutS hid S) (cutPot hid (source c)) x' ν') = seenCov (prec W A) (look hid) *ᵥ c := by
  have e : Aᵀ * W * (A * (prec W A)⁻¹) = 1 := by rw [← Matrix.mul_assoc]; exact mul_nonsing_inv _ (unit_of (prec_posDef hW hA))
  have e2 : pot W A (A * (prec W A)⁻¹) c = source c := by funext v k; rw [pot, e, one_mulVec]; rfl
  have h := loopy_metric (J := A * (prec W A)⁻¹) (c := c) hW hA hΛ hx h0 hp (by rw [e2]; exact hν) hx' h0' hp' (by rw [e2]; exact hν')
  rw [seenCov_eq hW hA, ← h, estimate, e, e2, transpose_one, one_mulVec]
  rfl

omit [DecidableEq R] in
/-- The whole visible covariance, column by column. -/
theorem loopy_columns (hW : W.PosDef) (hA : Function.Injective A.mulVec) (hΛ : (prec W A).map (fun a : ℝ => (a : ℂ)) = whole s t S C)
    {x : Messages m s t} {ν : (Σ v, m v) → Potentials m s t} (hx : next S C x = x) (h0 : 0 ≤ x) (hp : ∀ v, (S v - load x v).PosDef) (hν : ∀ w, nextPot S C (source (Pi.single w 1)) x (ν w) = ν w)
    {x' : Messages (Hidden hid) s t} {ν' : (Σ v, m v) → Potentials (Hidden hid) s t} (hx' : next (cutS hid S) (cutR hid C) x' = x') (h0' : 0 ≤ x') (hp' : ∀ v, (cutS hid S v - load x' v).PosDef)
    (hν' : ∀ w, nextPot (cutS hid S) (cutR hid C) (cutPot hid (source (Pi.single w 1))) x' (ν' w) = ν' w) :
    (Matrix.of fun v w => difference hid (mean S (source (Pi.single w 1)) x (ν w)) (mean (cutS hid S) (cutPot hid (source (Pi.single w 1))) x' (ν' w)) v) = seenCov (prec W A) (look hid) := by
  ext v w
  rw [of_apply, loopy_seen hW hA hΛ hx h0 hp (hν w) hx' h0' hp' (hν' w), mulVec_single_one]; rfl

end Loopy

/-! ### The Gauss–Newton metric -/

/-- The Gauss–Newton metric in the direction that moves the maps by `A'` and the offsets by `f'`: the mean of the square of the derivative `A' x - f'` of the residuals, weighted by their precision, without the data. -/
noncomputable def gauss (W : Matrix R R ℝ) (A A' : Matrix R V ℝ) (f f' : R → ℝ) : ℝ :=
  ∫ x, (A' *ᵥ x.ofLp - f') ⬝ᵥ W *ᵥ (A' *ᵥ x.ofLp - f') ∂multivariateGaussian (WithLp.toLp 2 (mid W A *ᵥ f)) (prec W A)⁻¹

theorem conj_psd {k l : Type*} [Fintype k] [Fintype l] {M : Matrix k k ℝ} (B : Matrix k l ℝ) (h : M.PosSemidef) : (Bᵀ * M * B).PosSemidef := by
  have := h.conjTranspose_mul_mul_same B
  rwa [conjTranspose_eq_transpose_of_trivial] at this

section Bounds

variable {W : Matrix R R ℝ} {A A' : Matrix R V ℝ} {H : Matrix O V ℝ} {f f' : R → ℝ}

omit [DecidableEq R] in
theorem gauss_eq (hW : W.PosDef) (hA : Function.Injective A.mulVec) :
    gauss W A A' f f' = (A'ᵀ * W * A' * (prec W A)⁻¹).trace + (A' *ᵥ (mid W A *ᵥ f) - f') ⬝ᵥ W *ᵥ (A' *ᵥ (mid W A *ᵥ f) - f') := by
  have hS := (prec_posDef hW hA).inv.posSemidef
  have s := symm_of hW
  obtain ⟨μ, hμ⟩ : ∃ μ, μ = mid W A *ᵥ f := ⟨_, rfl⟩
  obtain ⟨z, hz⟩ : ∃ z, z = A' *ᵥ μ - f' := ⟨_, rfl⟩
  have q := quad_mean (μ := μ) hS (A'ᵀ * W * A')
  have l := lin_pow (μ := μ) hS (A'ᵀ *ᵥ (W *ᵥ z)) 1
  simp only [pow_one, integral_id_gaussianReal] at l
  have c1 : Integrable (fun _ : EuclideanSpace ℝ V => (1 : ℝ)) (multivariateGaussian (WithLp.toLp 2 μ) (prec W A)⁻¹) ∧ ∫ _, (1 : ℝ) ∂multivariateGaussian (WithLp.toLp 2 μ) (prec W A)⁻¹ = 1 := ⟨integrable_const _, by simp⟩
  have key := int_sub (int_sub q (int_mul (-2) l)) (int_mul (-(z ⬝ᵥ W *ᵥ z)) c1)
  rw [gauss, ← hμ, ← hz]
  refine Eq.trans (integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)) (key.2.trans (by ring))
  obtain ⟨y, hy⟩ : ∃ y, y = x.ofLp - μ := ⟨_, rfl⟩
  have e : A' *ᵥ x.ofLp - f' = A' *ᵥ y + z := by rw [hy, hz, mulVec_sub]; abel
  have e1 : (A' *ᵥ y) ⬝ᵥ W *ᵥ (A' *ᵥ y) = y ⬝ᵥ (A'ᵀ * W * A') *ᵥ y := form_conj _ _ _ _
  have e2 : (A' *ᵥ y) ⬝ᵥ W *ᵥ z = (A'ᵀ *ᵥ (W *ᵥ z)) ⬝ᵥ y := by rw [dotProduct_comm, dotProduct_mulVec, ← mulVec_transpose]
  have e3 : z ⬝ᵥ W *ᵥ (A' *ᵥ y) = (A' *ᵥ y) ⬝ᵥ W *ᵥ z := by rw [dotProduct_mulVec, ← mulVec_transpose, s, dotProduct_comm]
  simp only [e, quad, lin, ← hy]
  rw [mulVec_add, add_dotProduct, dotProduct_add, dotProduct_add, e1, e3, e2]; ring

/-- **At most twice the Gauss–Newton metric**, in every direction of the maps and the offsets, if the mean residuals are zero, with and without hidden variables. -/
theorem le_twice (hW : W.PosDef) (hA : Function.Injective A.mulVec) (hH : Function.Injective Hᵀ.mulVec) (h0 : A *ᵥ (mid W A *ᵥ f) = f) :
    entry (seenCov (prec W A) H) (moved W A A' 0) (moved W A A' 0) (pushed W A A' 0 f f' (mid W A *ᵥ f)) (pushed W A A' 0 f f' (mid W A *ᵥ f)) ≤ 2 * gauss W A A' f f' := by
  have s := symm_of hW
  have hp := prec_posDef hW hA
  have hD : ((prec W A)⁻¹ - seenCov (prec W A) H).PosSemidef := by
    have h1 := rest_posSemidef hp.inv hH
    rw [rest, show prec (prec W A)⁻¹ Hᵀ = H * (prec W A)⁻¹ * Hᵀ by rw [prec, transpose_transpose], transpose_transpose] at h1
    exact h1
  have hQ : (W⁻¹ - A * seenCov (prec W A) H * Aᵀ).PosSemidef := by
    have h1 := local_sub_seen W⁻¹ hW hA hH
    rw [local_inv hW, ← spread_eq hW hA] at h1
    convert h1 using 2
    simp only [spread, seenCov, Matrix.mul_assoc]
  have hP : (seenCov (prec W A) H).PosSemidef := by
    have h1 := (cov_posDef hW hA hH).inv.posSemidef.conjTranspose_mul_mul_same (H * (prec W A)⁻¹)
    rw [conjTranspose_eq_transpose_of_trivial, transpose_mul, symm_of hp.inv] at h1
    convert h1 using 1
    simp only [seenCov, Matrix.mul_assoc]
  rw [gauss_eq hW hA, entry]
  have hb : pushed W A A' 0 f f' (mid W A *ᵥ f) = (-(W * A))ᵀ *ᵥ (A' *ᵥ (mid W A *ᵥ f) - f') := by
    rw [pushed, h0, sub_self, mulVec_zero, mulVec_zero, mulVec_zero, zero_add, zero_add, transpose_neg, transpose_mul, s, mulVec_mulVec, neg_mulVec, ← mulVec_neg, neg_sub]
  rw [hb]
  generalize A' *ᵥ (mid W A *ᵥ f) - f' = z
  generalize seenCov (prec W A) H = D at *
  generalize (prec W A)⁻¹ = G at *
  have sD : Dᵀ = D := by have := hP.isHermitian; rwa [IsHermitian, conjTranspose_eq_transpose_of_trivial] at this
  -- the part of the means
  have m1 : ((-(W * A))ᵀ *ᵥ z) ⬝ᵥ D *ᵥ ((-(W * A))ᵀ *ᵥ z) ≤ z ⬝ᵥ W *ᵥ z := by
    have h1 := (hQ.dotProduct_mulVec_nonneg (W *ᵥ z))
    rw [star_trivial, sub_mulVec, dotProduct_sub, sub_nonneg] at h1
    rw [form_conj, transpose_transpose]
    have e1 : z ⬝ᵥ (-(W * A) * D * (-(W * A))ᵀ) *ᵥ z = (W *ᵥ z) ⬝ᵥ (A * D * Aᵀ) *ᵥ (W *ᵥ z) := by
      rw [form_conj, s]; simp only [transpose_neg, transpose_mul, s, Matrix.neg_mul, Matrix.mul_neg, neg_neg, Matrix.mul_assoc]
    have e2 : (W *ᵥ z) ⬝ᵥ W⁻¹ *ᵥ (W *ᵥ z) = z ⬝ᵥ W *ᵥ z := by
      rw [mulVec_mulVec, nonsing_inv_mul _ (unit_of hW), one_mulVec, dotProduct_comm]
    rw [e1, ← e2]; exact h1
  -- the part of the spread
  obtain ⟨N, hN⟩ : ∃ N, N = A'ᵀ * W * A := ⟨_, rfl⟩
  have hM : moved W A A' 0 = N + Nᵀ := by rw [moved, hN]; simp only [transpose_mul, transpose_transpose, s, Matrix.mul_zero, Matrix.zero_mul, add_zero, Matrix.mul_assoc]
  have m2 : (N * D * N * D).trace ≤ (N * D * Nᵀ * D).trace := by
    have h1 := trace_mul_nonneg (conj_psd (N - Nᵀ)ᵀ hP) hP
    rw [transpose_transpose, transpose_sub, transpose_transpose] at h1
    have e1 : (Nᵀ * D * N * D).trace = (N * D * Nᵀ * D).trace := by
      rw [Matrix.mul_assoc, trace_mul_comm, ← Matrix.mul_assoc]
    have e2 : (Nᵀ * D * Nᵀ * D).trace = (N * D * N * D).trace := by
      rw [← trace_transpose]; simp only [transpose_mul, transpose_transpose, sD]
      rw [trace_mul_comm]; simp only [Matrix.mul_assoc]
    simp only [Matrix.sub_mul, Matrix.mul_sub, trace_sub, e1, e2] at h1
    linarith
  have m3 : (N * D * Nᵀ * D).trace ≤ (A'ᵀ * W * A' * D).trace := by
    have h1 := trace_mul_nonneg (conj_psd (W * A') hQ) hP
    have e1 : (W * A')ᵀ * (W⁻¹ - A * D * Aᵀ) * (W * A') = A'ᵀ * W * A' - N * D * Nᵀ := by
      rw [Matrix.mul_sub, Matrix.sub_mul, hN]
      congr 1
      · rw [transpose_mul, s, show A'ᵀ * W * W⁻¹ * (W * A') = A'ᵀ * (W * W⁻¹) * W * A' by simp only [Matrix.mul_assoc], mul_nonsing_inv _ (unit_of hW), Matrix.mul_one]
      · simp only [transpose_mul, transpose_transpose, s, Matrix.mul_assoc]
    rw [e1, Matrix.sub_mul, trace_sub, sub_nonneg] at h1
    exact h1
  have m4 : (A'ᵀ * W * A' * D).trace ≤ (A'ᵀ * W * A' * G).trace := by
    have h1 := trace_mul_nonneg (conj_psd A' hW.posSemidef) hD
    rwa [Matrix.mul_sub, trace_sub, sub_nonneg] at h1
  have m5 : ((N + Nᵀ) * D * (N + Nᵀ) * D).trace = 2 * (N * D * N * D).trace + 2 * (N * D * Nᵀ * D).trace := by
    have e1 : (Nᵀ * D * N * D).trace = (N * D * Nᵀ * D).trace := by
      rw [Matrix.mul_assoc, trace_mul_comm, ← Matrix.mul_assoc]
    have e2 : (Nᵀ * D * Nᵀ * D).trace = (N * D * N * D).trace := by
      rw [← trace_transpose]; simp only [transpose_mul, transpose_transpose, sD]
      rw [trace_mul_comm]; simp only [Matrix.mul_assoc]
    simp only [Matrix.add_mul, Matrix.mul_add, trace_add, e1, e2]; ring
  have m6 : 0 ≤ z ⬝ᵥ W *ᵥ z := by simpa using hW.posSemidef.dotProduct_mulVec_nonneg z
  rw [hM, m5]
  linarith

end Bounds

/-! ### Three small graphs -/

theorem one_injective {n : Type*} [Fintype n] [DecidableEq n] : Function.Injective (1 : Matrix n n ℝ).mulVec := fun x y h => by simpa using h

/-- **The factor two is needed**: one variable, one residual `a x` at `a = 1`, observed. -/
theorem sharp : entry (seenCov (prec (1 : Matrix (Fin 1) (Fin 1) ℝ) 1) (1 : Matrix (Fin 1) (Fin 1) ℝ)) (moved (V := Fin 1) (R := Fin 1) 1 1 1 0) (moved (V := Fin 1) (R := Fin 1) 1 1 1 0)
    (pushed (V := Fin 1) (R := Fin 1) 1 1 1 0 0 0 0) (pushed (V := Fin 1) (R := Fin 1) 1 1 1 0 0 0 0) = 2 ∧
    gauss (V := Fin 1) (R := Fin 1) 1 1 1 0 0 = 1 := by
  constructor
  · simp [entry, seenCov, prec, moved, pushed, trace, Matrix.mul_apply]; norm_num
  · rw [gauss_eq (PosDef.one (n := Fin 1) (R := ℝ)) one_injective]; simp [prec]

/-- **No bound from below**: a rotation of the residuals does not change the model, so the metric is zero in this direction, and the Gauss–Newton metric is not. -/
theorem gauge : entry (seenCov (prec (1 : Matrix (Fin 2) (Fin 2) ℝ) 1) (1 : Matrix (Fin 2) (Fin 2) ℝ)) (moved 1 1 !![0, 1; -1, 0] 0) (moved 1 1 !![0, 1; -1, 0] 0) (pushed 1 1 !![0, 1; -1, 0] 0 0 0 0) (pushed 1 1 !![0, 1; -1,
    0] 0 0 0 0) = 0 ∧
    gauss (1 : Matrix (Fin 2) (Fin 2) ℝ) 1 !![0, 1; -1, 0] 0 0 = 2 := by
  have h : moved (1 : Matrix (Fin 2) (Fin 2) ℝ) 1 !![0, 1; -1, 0] 0 = 0 := by
    ext i j; fin_cases i <;> fin_cases j <;> simp [moved]
  constructor
  · rw [h]; simp [entry, pushed]
  · rw [gauss_eq (PosDef.one (n := Fin 2) (R := ℝ)) one_injective]; simp [prec, trace, Fin.sum_univ_two, Matrix.mul_apply]; norm_num

/-- **No bound from above without the condition**: two residuals `a x - r` and `x + r` of one observed variable, at `a = 1`. The mean residuals are `-r` and `r`; the metric grows with `r`, and the Gauss–Newton metric does not. -/
theorem unfitted (r : ℝ) : mid (1 : Matrix (Fin 2) (Fin 2) ℝ) !![1; 1] *ᵥ ![r, -r] = 0 ∧
    entry (seenCov (prec (1 : Matrix (Fin 2) (Fin 2) ℝ) !![1; 1]) (1 : Matrix (Fin 1) (Fin 1) ℝ)) (moved 1 !![1; 1] !![1; 0] 0) (moved 1 !![1; 1] !![1; 0] 0) (pushed 1 !![1; 1] !![1; 0] 0 ![r, -r] 0 0) (pushed 1 !![1; 1]
    !![1; 0] 0 ![r, -r] 0 0) =
      1 / 2 + r ^ 2 / 2 ∧ gauss (1 : Matrix (Fin 2) (Fin 2) ℝ) !![1; 1] !![1; 0] ![r, -r] 0 = 1 / 2 := by
  have hi : (prec (1 : Matrix (Fin 2) (Fin 2) ℝ) !![1; 1])⁻¹ = !![1 / 2] := inv_eq_right_inv (by ext i j; fin_cases i; fin_cases j; simp [prec, Matrix.mul_apply, Fin.sum_univ_two]; norm_num)
  have h2 : (!![1 / 2] : Matrix (Fin 1) (Fin 1) ℝ)⁻¹ = !![2] := inv_eq_right_inv (by ext i j; fin_cases i; fin_cases j; simp)
  have hm : mid (1 : Matrix (Fin 2) (Fin 2) ℝ) !![1; 1] *ᵥ ![r, -r] = 0 := by
    rw [mid, hi]; ext i; fin_cases i; simp [mulVec, dotProduct, Matrix.mul_apply, Fin.sum_univ_two, vecHead, Function.swap]
  have hs : seenCov (prec (1 : Matrix (Fin 2) (Fin 2) ℝ) !![1; 1]) (1 : Matrix (Fin 1) (Fin 1) ℝ) = !![1 / 2] := by
    rw [seenCov, hi, transpose_one, Matrix.one_mul, Matrix.mul_one, Matrix.mul_one, h2]; ext i j; fin_cases i; fin_cases j; simp
  have hA : Function.Injective (!![1; 1] : Matrix (Fin 2) (Fin 1) ℝ).mulVec := fun x y h => by
    have := congrFun h 0
    ext i; fin_cases i; simpa [mulVec, dotProduct] using this
  refine ⟨hm, ?_, ?_⟩
  · rw [hs]; simp [entry, moved, pushed, trace, Matrix.mul_apply, mulVec, dotProduct, Fin.sum_univ_two]; ring
  · rw [gauss_eq (PosDef.one (n := Fin 2) (R := ℝ)) hA, hm, hi]; simp [trace, Matrix.mul_apply, Fin.sum_univ_two]

end Lenticulum.FisherMaps
