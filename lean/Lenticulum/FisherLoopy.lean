import Lenticulum.FisherTree
import Lenticulum.SmallMeans

/-!
# The exact Fisher metric from loopy belief propagation

`vault/Research Questions/RQ-005 A Chain Rule for the Fisher Metric on Factor Graphs.md`, after `FisherTree.lean` and `GraphMeans.lean`. A linear Gaussian factor graph whose precision is that of a graph with any loops. Some components are
observed exactly, the others are hidden (`hid`). Clamping the observed ones to zero gives a model on the same graph (`cutS`, `cutR`).

* `estimate`: what two runs of propagation give for the metric times a vector `c`, one without the data and one with the observed components clamped to zero.
* `loopy_metric`: **at any fixed points of the two runs it is exact**, with any number of loops.
* `upper_clamp`: if the messages for the precisions have a fixed point without the data, they have one with the data too. `potential_exists`: the messages for the potentials then have exactly one.
  `loopy_exists`: so one fixed point without the data is enough.
* `loopy_small`: for small couplings the estimate converges to the exact metric times the vector.
-/

open Matrix Filter Topology
open scoped ComplexOrder MatrixOrder

namespace Lenticulum.FisherLoopy

open SeveralLoops LoopWords GraphWords GraphExistence GraphMeans SmallMeans SmallCouplings FisherGaussian FisherTree

/-! ### Submatrices -/

section Sub

variable {n k q : Type*} [Fintype n] [DecidableEq n] [Fintype k] [DecidableEq k] [Fintype q] [DecidableEq q]

theorem conj_compress {C : Matrix k k ℂ} (hC : C.PosDef) (E : Matrix k q ℂ) (hE : (Eᴴ * C * E).PosDef) : E * (Eᴴ * C * E)⁻¹ * Eᴴ ≤ C⁻¹ := by
  obtain ⟨D, hD⟩ : ∃ D, D = Eᴴ * C * E := ⟨_, rfl⟩
  rw [← hD] at hE ⊢
  have h1 : (C⁻¹ - E * D⁻¹ * Eᴴ)ᴴ = C⁻¹ - E * D⁻¹ * Eᴴ := by
    rw [conjTranspose_sub, conjTranspose_mul, conjTranspose_mul, conjTranspose_conjTranspose, hC.inv.isHermitian.eq, hE.inv.isHermitian.eq, Matrix.mul_assoc]
  have h2 := hC.posSemidef.conjTranspose_mul_mul_same (C⁻¹ - E * D⁻¹ * Eᴴ)
  have h3 : (C⁻¹ - E * D⁻¹ * Eᴴ)ᴴ * C * (C⁻¹ - E * D⁻¹ * Eᴴ) = C⁻¹ - E * D⁻¹ * Eᴴ := by
    have e1 : (C⁻¹ - E * D⁻¹ * Eᴴ) * C = 1 - E * D⁻¹ * Eᴴ * C := by rw [Matrix.sub_mul, nonsing_inv_mul _ (VectorLoop.det_unit hC)]
    have e2 : E * D⁻¹ * Eᴴ * C * C⁻¹ = E * D⁻¹ * Eᴴ := by rw [Matrix.mul_assoc _ C, mul_nonsing_inv _ (VectorLoop.det_unit hC), Matrix.mul_one]
    have e3 : E * D⁻¹ * Eᴴ * C * (E * D⁻¹ * Eᴴ) = E * D⁻¹ * Eᴴ := by
      rw [show E * D⁻¹ * Eᴴ * C * (E * D⁻¹ * Eᴴ) = E * D⁻¹ * (Eᴴ * C * E) * D⁻¹ * Eᴴ by simp only [Matrix.mul_assoc], ← hD, Matrix.mul_assoc E, nonsing_inv_mul _ (VectorLoop.det_unit hE), Matrix.mul_one]
    rw [h1, e1, Matrix.sub_mul, Matrix.one_mul, Matrix.mul_sub, e2, e3, sub_self, sub_zero]
  rw [h3] at h2
  exact le_iff.2 h2

omit [Fintype q] [Fintype n] [DecidableEq n] [DecidableEq q] in
theorem sub_eq (M : Matrix n k ℂ) (e : q → k) : M.submatrix id e = M * (1 : Matrix k k ℂ).submatrix id e := by
  ext i j; simp [Matrix.mul_apply, Matrix.one_apply]

omit [Fintype n] [DecidableEq n] in
/-- **A step with fewer components** gives at most the part of the step with all of them. -/
theorem step_compress {C : Matrix k k ℂ} (hC : C.PosDef) (M : Matrix n k ℂ) {e : q → k} (he : Function.Injective e) {p : Type*} (f : p → n) :
    M.submatrix f e * (C.submatrix e e)⁻¹ * (M.submatrix f e)ᴴ ≤ (M * C⁻¹ * Mᴴ).submatrix f f := by
  obtain ⟨E, hE⟩ : ∃ E, E = (1 : Matrix k k ℂ).submatrix id e := ⟨_, rfl⟩
  have h1 : Eᴴ * C * E = C.submatrix e e := by
    rw [hE]; ext i j; simp [Matrix.mul_apply, Matrix.one_apply]
  have h2 := conj_compress hC E (by rw [h1]; exact hC.submatrix he)
  rw [h1] at h2
  have h3 := (le_iff.1 h2).mul_mul_conjTranspose_same (M.submatrix f id)
  have h4 : M.submatrix f e = M.submatrix f id * E := by rw [hE, ← sub_eq]; rfl
  have h5 : (M * C⁻¹ * Mᴴ).submatrix f f = M.submatrix f id * C⁻¹ * (M.submatrix f id)ᴴ := rfl
  rw [Matrix.mul_sub, Matrix.sub_mul] at h3
  refine le_iff.2 ?_
  rw [h5, h4, conjTranspose_mul]
  simpa only [Matrix.mul_assoc] using h3

open scoped Matrix.Norms.L2Operator in
theorem norm_col_le {g : q → k} (hg : Function.Injective g) : ‖(1 : Matrix k k ℂ).submatrix id g‖ ≤ 1 := by
  have h2 := l2_opNorm_conjTranspose_mul_self ((1 : Matrix k k ℂ).submatrix id g)
  have h3 : ((1 : Matrix k k ℂ).submatrix id g)ᴴ * (1 : Matrix k k ℂ).submatrix id g = 1 := by
    ext i j
    by_cases h : i = j
    · subst h; simp [Matrix.mul_apply, Matrix.one_apply]
    · simp [Matrix.mul_apply, Matrix.one_apply, h, hg.ne h]
  have h4 : ‖(1 : Matrix q q ℂ)‖ ≤ 1 := by
    rcases isEmpty_or_nonempty q with hb | hb
    · rw [Subsingleton.elim (1 : Matrix q q ℂ) 0, norm_zero]; exact zero_le_one
    · exact (CStarRing.norm_one).le
  rw [h3] at h2
  nlinarith [norm_nonneg ((1 : Matrix k k ℂ).submatrix id g)]

open scoped Matrix.Norms.L2Operator in
theorem norm_sub_le (M : Matrix n k ℂ) {p : Type*} [Fintype p] [DecidableEq p] {f : p → n} {e : q → k} (hf : Function.Injective f) (he : Function.Injective e) : ‖M.submatrix f e‖ ≤ ‖M‖ := by
  have h5 : M.submatrix f e = ((1 : Matrix n n ℂ).submatrix id f)ᴴ * M * (1 : Matrix k k ℂ).submatrix id e := by
    ext i j; simp [Matrix.mul_apply, Matrix.one_apply]
  rw [h5]
  refine (l2_opNorm_mul _ _).trans ((mul_le_mul (l2_opNorm_mul _ _) (norm_col_le he) (norm_nonneg _) (by positivity)).trans ?_)
  rw [l2_opNorm_conjTranspose, mul_one]
  exact mul_le_of_le_one_left (norm_nonneg _) (norm_col_le hf)

end Sub

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I}

/-! ### Potentials -/

omit [DecidableEq ι] in
/-- **The messages for the potentials** have exactly one fixed point, at every fixed point of the precisions with positive beliefs, if the joint precision is invertible. -/
theorem potential_exists {S : ∀ v, Matrix (m v) (m v) ℂ} {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {x : Messages m s t} (hx : next S R x = x) (h0 : 0 ≤ x) (hp : ∀ v, (S v - load x v).PosDef)
    (hU : IsUnit (whole s t S R).det) (h : ∀ v, m v → ℂ) : ∃! ν, nextPot S R h x ν = ν := by
  have hload : ∀ (a : ℂ) (ν κ : Potentials m s t) v, loadPot (a • ν + κ) v = a • loadPot ν v + loadPot κ v := fun a ν κ v => by
    simp only [loadPot, Finset.smul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    change (Pi.single (s i) (a • ν.1 i + κ.1 i) : ∀ v, m v → ℂ) v + (Pi.single (t i) (a • ν.2 i + κ.2 i) : ∀ v, m v → ℂ) v = _
    rw [Pi.single_add, Pi.single_add, Pi.single_smul, Pi.single_smul]
    simp only [Pi.add_apply, Pi.smul_apply, smul_add]; abel
  have hT : ∀ (a : ℂ) (ν κ : Potentials m s t), nextPot S R 0 x (a • ν + κ) = a • nextPot S R 0 x ν + nextPot S R 0 x κ := fun a ν κ => by
    refine Prod.ext (funext fun i => ?_) (funext fun i => ?_)
    · change -((R i * (atEnd S x i)⁻¹) *ᵥ (0 + (loadPot (a • ν + κ) (t i) - (a • ν.2 i + κ.2 i)))) = a • -((R i * (atEnd S x i)⁻¹) *ᵥ (0 + (loadPot ν (t i) - ν.2 i))) + -((R i * (atEnd S x i)⁻¹) *ᵥ (0 + (loadPot κ (t i) - κ.2 i)))
      rw [hload, smul_neg, ← mulVec_smul, ← neg_add, ← mulVec_add]
      congr 2; simp only [zero_add, smul_sub]; abel
    · change -(((R i)ᴴ * (atStart S x i)⁻¹) *ᵥ (0 + (loadPot (a • ν + κ) (s i) - (a • ν.1 i + κ.1 i)))) =
        a • -(((R i)ᴴ * (atStart S x i)⁻¹) *ᵥ (0 + (loadPot ν (s i) - ν.1 i))) + -(((R i)ᴴ * (atStart S x i)⁻¹) *ᵥ (0 + (loadPot κ (s i) - κ.1 i)))
      rw [hload, smul_neg, ← mulVec_smul, ← neg_add, ← mulVec_add]
      congr 2; simp only [zero_add, smul_sub]; abel
  have hz : nextPot S R 0 x 0 = 0 := by have := hT (-1) 0 0; simpa using this
  let T : Potentials m s t →ₗ[ℂ] Potentials m s t :=
    { toFun := fun ν => ν - nextPot S R 0 x ν
      map_add' := fun ν κ => by have := hT 1 ν κ; rw [one_smul, one_smul] at this; rw [this]; abel
      map_smul' := fun a ν => by have := hT a ν 0; rw [add_zero, hz, add_zero] at this; rw [this, smul_sub]; rfl }
  have hS : ∀ ν, nextPot S R h x ν = nextPot S R h x 0 + nextPot S R 0 x ν := fun ν => by
    have hl0 : ∀ v, loadPot (0 : Potentials m s t) v = 0 := fun v => by have := hload (-1) 0 0 v; simpa using this
    refine Prod.ext (funext fun i => ?_) (funext fun i => ?_)
    · change -((R i * (atEnd S x i)⁻¹) *ᵥ (h (t i) + (loadPot ν (t i) - ν.2 i))) = -((R i * (atEnd S x i)⁻¹) *ᵥ (h (t i) + (loadPot 0 (t i) - 0))) + -((R i * (atEnd S x i)⁻¹) *ᵥ (0 + (loadPot ν (t i) - ν.2 i)))
      rw [hl0, ← neg_add, ← mulVec_add]; congr 2; simp
    · change -(((R i)ᴴ * (atStart S x i)⁻¹) *ᵥ (h (s i) + (loadPot ν (s i) - ν.1 i))) = -(((R i)ᴴ * (atStart S x i)⁻¹) *ᵥ (h (s i) + (loadPot 0 (s i) - 0))) + -(((R i)ᴴ * (atStart S x i)⁻¹) *ᵥ (0 + (loadPot ν (s i) - ν.1 i)))
      rw [hl0, ← neg_add, ← mulVec_add]; congr 2; simp
  have hi : Function.Injective T := by
    rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
    intro ν hν
    have h1 : nextPot S R 0 x ν = ν := (sub_eq_zero.1 hν).symm
    have h2 := exact_means hx h0 hp h1
    have h3 : (fun z : Σ v, m v => mean S 0 x ν z.1 z.2) = 0 := by
      have := congrArg ((whole s t S R)⁻¹ *ᵥ ·) h2
      simp only [mulVec_mulVec, nonsing_inv_mul _ hU, one_mulVec] at this
      rw [this]; exact mulVec_zero _
    have h4 : ∀ v, loadPot ν v = 0 := fun v => by
      have h5 : mean S 0 x ν v = 0 := funext fun k => congrFun h3 ⟨v, k⟩
      have := congrArg ((S v - load x v) *ᵥ ·) h5
      simp only [mean, mulVec_mulVec, mul_nonsing_inv _ (VectorLoop.det_unit (hp v)), one_mulVec, mulVec_zero, Pi.zero_apply, zero_add] at this
      exact this
    have h5 : ∀ e, ν.1 e = (R e * (atEnd S x e)⁻¹) *ᵥ ν.2 e := fun e => by
      have := (congrFun (congrArg Prod.fst h1) e).symm
      simp only [nextPot, h4, Pi.zero_apply, zero_add, zero_sub, mulVec_neg, neg_neg] at this; exact this
    have h6 : ∀ e, ν.2 e = ((R e)ᴴ * (atStart S x e)⁻¹) *ᵥ ν.1 e := fun e => by
      have := (congrFun (congrArg Prod.snd h1) e).symm
      simp only [nextPot, h4, Pi.zero_apply, zero_add, zero_sub, mulVec_neg, neg_neg] at this; exact this
    have h7 : ∀ e, ν.1 e = 0 := fun e => by
      have ha := VectorLoop.det_unit (cavity_pos h0 hp e).1
      have e1 : R e * (atEnd S x e)⁻¹ * (R e)ᴴ = x.1 e := congrFun (congrArg Prod.fst hx) e
      have e2 : atStart S x e - x.1 e = S (s e) - load x (s e) := by rw [atStart]; abel
      have e3 : (S (s e) - load x (s e)) *ᵥ ((atStart S x e)⁻¹ *ᵥ ν.1 e) = 0 := by
        rw [← e2, sub_mulVec, mulVec_mulVec, mul_nonsing_inv _ ha, one_mulVec, ← e1, sub_eq_zero]
        conv_lhs => rw [h5 e, h6 e]
        simp only [mulVec_mulVec, Matrix.mul_assoc]
      have e4 : (atStart S x e)⁻¹ *ᵥ ν.1 e = 0 := by
        have := congrArg ((S (s e) - load x (s e))⁻¹ *ᵥ ·) e3
        simpa only [mulVec_mulVec, nonsing_inv_mul_cancel_left _ _ (VectorLoop.det_unit (hp (s e))), mulVec_zero, ← Matrix.mul_assoc, nonsing_inv_mul _ (VectorLoop.det_unit (hp (s e))), Matrix.one_mul] using this
      have := congrArg (atStart S x e *ᵥ ·) e4
      simpa only [mulVec_mulVec, mul_nonsing_inv _ ha, one_mulVec, mulVec_zero] using this
    exact Prod.ext (funext h7) (funext fun e => by rw [h6, h7, mulVec_zero]; rfl)
  obtain ⟨ν, hν⟩ := LinearMap.injective_iff_surjective.1 hi (nextPot S R h x 0)
  have hν : ν - nextPot S R 0 x ν = nextPot S R h x 0 := hν
  refine ⟨ν, ?_, fun κ hκ => hi ?_⟩
  · change nextPot S R h x ν = ν
    rw [hS, ← hν]; abel
  · have hκ : nextPot S R h x κ = κ := hκ
    change κ - nextPot S R 0 x κ = ν - nextPot S R 0 x ν
    rw [hν, sub_eq_iff_eq_add, ← hS, hκ]

/-! ### The clamped model -/

omit [Fintype I] in
theorem place_ne {u v : I} (M : Matrix (m u) (m v) ℂ) {x y : Σ v, m v} (h : ¬ x.1 = u ∨ ¬ y.1 = v) : (inc u * M * (inc v)ᴴ : Matrix (Σ v, m v) (Σ v, m v) ℂ) x y = 0 := by
  rw [Matrix.mul_apply]
  refine Finset.sum_eq_zero fun k _ => ?_
  rcases h with h | h
  · rw [Matrix.mul_apply, Finset.sum_eq_zero fun j _ => by rw [inc, ite_eq_right fun e => h (by rw [e]), zero_mul], zero_mul]
  · rw [conjTranspose_apply, inc, ite_eq_right fun e => h (by rw [e]), star_zero, mul_zero]

section Clamp

variable (hid : (Σ v, m v) → Prop) [DecidablePred hid]

/-- The hidden components of each variable. -/
abbrev Hidden (v : I) : Type _ := {k : m v // hid ⟨v, k⟩}

/-- The diagonal blocks of the clamped model. -/
def cutS (S : ∀ v, Matrix (m v) (m v) ℂ) (v : I) : Matrix (Hidden hid v) (Hidden hid v) ℂ := (S v).submatrix Subtype.val Subtype.val

/-- The couplings of the clamped model. -/
def cutR (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (i : ι) : Matrix (Hidden hid (s i)) (Hidden hid (t i)) ℂ := (R i).submatrix Subtype.val Subtype.val

/-- The hidden part of the messages. -/
def cutM (x : Messages m s t) : Messages (Hidden hid) s t := (fun i => (x.1 i).submatrix Subtype.val Subtype.val, fun i => (x.2 i).submatrix Subtype.val Subtype.val)

/-- A hidden component as a component of the full model. -/
def back (z : Σ v, Hidden hid v) : Σ v, m v := ⟨z.1, z.2.1⟩

variable {hid} {S : ∀ v, Matrix (m v) (m v) ℂ} {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ}

omit [Fintype I] [DecidableEq I] [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] [DecidablePred hid] in
theorem back_injective : Function.Injective (back hid) := by
  rintro ⟨u, a, ha⟩ ⟨v, b, hb⟩ h
  obtain ⟨rfl, h⟩ := Sigma.mk.inj h
  obtain rfl := eq_of_heq h
  rfl

omit [Fintype I] [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] [DecidablePred hid] [DecidableEq ι] in
theorem load_cut (x : Messages m s t) (v : I) : load (cutM hid x) v = (load x v).submatrix Subtype.val Subtype.val := by
  have h1 : ∀ (u : I) (M : Matrix (m u) (m u) ℂ), (Pi.single u (M.submatrix Subtype.val Subtype.val) : ∀ v, Matrix (Hidden hid v) (Hidden hid v) ℂ) v =
      ((Pi.single u M : ∀ v, Matrix (m v) (m v) ℂ) v).submatrix Subtype.val Subtype.val := fun u M => by
    by_cases h : v = u
    · subst h; rw [Pi.single_eq_same, Pi.single_eq_same]
    · rw [Pi.single_eq_of_ne h, Pi.single_eq_of_ne h]; rfl
  ext a b
  simp only [load, Finset.sum_apply, Pi.add_apply, Matrix.sum_apply, Matrix.add_apply, submatrix_apply]
  refine Finset.sum_congr rfl fun i _ => ?_
  exact congrArg₂ (· + ·) (congrFun (congrFun (h1 _ _) a) b) (congrFun (congrFun (h1 _ _) a) b)

omit [Fintype I] [DecidableEq ι] in
/-- **Clamping keeps a certificate**: so propagation with the data has a fixed point if propagation without them has one. -/
theorem upper_clamp {y : Messages m s t} (h : Upper S R y) : Upper (cutS hid S) (cutR hid R) (cutM hid y) := by
  have hc := cavity_pos h.nonneg h.pos
  have hs : ∀ i, atStart (cutS hid S) (cutM hid y) i = (atStart S y i).submatrix Subtype.val Subtype.val := fun i => by rw [atStart, load_cut]; rfl
  have ht : ∀ i, atEnd (cutS hid S) (cutM hid y) i = (atEnd S y i).submatrix Subtype.val Subtype.val := fun i => by rw [atEnd, load_cut]; rfl
  have hsub : ∀ {n p : Type _} [Fintype n] [Fintype p] {X Y : Matrix n n ℂ} (f : p → n), X ≤ Y → X.submatrix f f ≤ Y.submatrix f f := by
    intro n p _ _ X Y f hXY
    exact le_iff.2 ((le_iff.1 hXY).submatrix f)
  refine ⟨⟨fun i => ?_, fun i => ?_⟩, fun v => ?_, ⟨fun i => ?_, fun i => ?_⟩⟩
  · exact ((nonneg_iff_posSemidef.1 (h.nonneg.1 i)).submatrix _).nonneg
  · exact ((nonneg_iff_posSemidef.1 (h.nonneg.2 i)).submatrix _).nonneg
  · rw [load_cut]; exact (h.pos v).submatrix Subtype.val_injective
  · change cutR hid R i * (atEnd (cutS hid S) (cutM hid y) i)⁻¹ * (cutR hid R i)ᴴ ≤ _
    rw [ht]
    exact (step_compress (hc i).2 (R i) Subtype.val_injective Subtype.val).trans (hsub _ (h.next_le.1 i))
  · change (cutR hid R i)ᴴ * (atStart (cutS hid S) (cutM hid y) i)⁻¹ * cutR hid R i ≤ _
    rw [hs]
    have h1 := step_compress (hc i).1 (R i)ᴴ (Subtype.val_injective (p := fun k => hid ⟨s i, k⟩)) (Subtype.val : Hidden hid (t i) → m (t i))
    have h2 : ((R i)ᴴ.submatrix (Subtype.val : Hidden hid (t i) → m (t i)) (Subtype.val : Hidden hid (s i) → m (s i))) = (cutR hid R i)ᴴ := rfl
    rw [h2, conjTranspose_conjTranspose, conjTranspose_conjTranspose] at h1
    exact h1.trans (hsub _ (h.next_le.2 i))

omit [Fintype I] in
theorem place_cut {u v : I} (M : Matrix (m u) (m v) ℂ) :
    (inc (m := Hidden hid) u * M.submatrix Subtype.val Subtype.val * (inc (m := Hidden hid) v)ᴴ : Matrix (Σ v, Hidden hid v) (Σ v, Hidden hid v) ℂ) = (inc u * M * (inc v)ᴴ).submatrix (back hid) (back hid) := by
  ext ⟨a, i⟩ ⟨b, j⟩
  by_cases h : a = u ∧ b = v
  · obtain ⟨rfl, rfl⟩ := h
    rw [place_apply, submatrix_apply]
    exact (place_apply M i.1 j.1).symm
  · rw [not_and_or] at h
    rw [place_ne _ h, submatrix_apply, place_ne _ h]

omit [Fintype I] [DecidableEq ι] in
/-- The joint precision of the clamped model is the hidden block of the joint precision. -/
theorem whole_cut : whole s t (cutS hid S) (cutR hid R) = (whole s t S R).submatrix (back hid) (back hid) := by
  have h1 : ∀ i, join s t (cutR hid R) i = (join s t R i).submatrix (back hid) (back hid) := fun i => place_cut (R i)
  have h2 : blockDiagonal' (cutS hid S) = (blockDiagonal' S).submatrix (back hid) (back hid) := by
    ext ⟨a, i⟩ ⟨b, j⟩
    by_cases h : a = b
    · subst h; rw [blockDiagonal'_apply_eq, submatrix_apply]; exact (blockDiagonal'_apply_eq S a i.1 j.1).symm
    · rw [blockDiagonal'_apply_ne _ _ _ h, submatrix_apply]; exact (blockDiagonal'_apply_ne S _ _ h).symm
  ext x y
  simp only [whole, h1, h2, Matrix.add_apply, Matrix.sum_apply, submatrix_apply, conjTranspose_apply]

end Clamp

/-! ### The metric -/

section Metric

variable {Q K : Type*} [Fintype Q] [DecidableEq Q] [Fintype K] [DecidableEq K] {hid : (Σ v, m v) → Prop} [DecidablePred hid] {W : Matrix Q Q ℝ} {A : Matrix Q (Σ v, m v) ℝ} {J : Matrix Q K ℝ} {c : K → ℝ}
  {S : ∀ v, Matrix (m v) (m v) ℂ} {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ}

/-- The potential for the vector `c`: each factor computes its part from its own parameters. -/
def pot (W : Matrix Q Q ℝ) (A : Matrix Q (Σ v, m v) ℝ) (J : Matrix Q K ℝ) (c : K → ℝ) (v : I) (k : m v) : ℂ := (((Aᵀ * W * J) *ᵥ c) ⟨v, k⟩ : ℝ)

/-- The same potential on the hidden components. -/
def cutPot (hid : (Σ v, m v) → Prop) (h : ∀ v, m v → ℂ) (v : I) (k : Hidden hid v) : ℂ := h v k.1

/-- What the means `p` without the data and `p'` with the observed components clamped to zero give for the metric times a vector. -/
noncomputable def estimate (hid : (Σ v, m v) → Prop) [DecidablePred hid] (W : Matrix Q Q ℝ) (A : Matrix Q (Σ v, m v) ℝ) (J : Matrix Q K ℝ) (p : ∀ v, m v → ℂ) (p' : ∀ v, Hidden hid v → ℂ) : K → ℝ :=
  (Aᵀ * W * J)ᵀ *ᵥ ((fun w => (p w.1 w.2).re) - fun w => if h : hid w then (p' w.1 ⟨w.2, h⟩).re else 0)

omit [DecidableEq Q] [DecidableEq K] [DecidableEq ι] in
/-- Exact means give the exact metric. -/
theorem estimate_exact (hW : W.PosDef) (hA : Function.Injective A.mulVec) (hΛ : (prec W A).map (fun a : ℝ => (a : ℂ)) = whole s t S R) {p : ∀ v, m v → ℂ} {p' : ∀ v, Hidden hid v → ℂ}
    (h1 : (whole s t S R *ᵥ fun z => p z.1 z.2) = fun z => pot W A J c z.1 z.2)
    (h2 : (whole s t (cutS hid S) (cutR hid R) *ᵥ fun z => p' z.1 z.2) = fun z => cutPot hid (pot W A J c) z.1 z.2) : estimate hid W A J p p' = seenMetric W A (look hid) J *ᵥ c := by
  refine (metric_mulVec hW hA J c (funext fun w => ?_) (fun w hw => ?_) fun w hw => dite_eq_right hw).symm
  · have h3 := congrArg Complex.re (congrFun h1 w)
    rw [← hΛ] at h3
    simp only [mulVec, dotProduct, map_apply, Complex.re_sum, Complex.re_ofReal_mul] at h3
    exact h3
  · have h3 := congrArg Complex.re (congrFun h2 ⟨w.1, w.2, hw⟩)
    rw [whole_cut, ← hΛ] at h3
    simp only [mulVec, dotProduct, map_apply, submatrix_apply, Complex.re_sum, Complex.re_ofReal_mul] at h3
    refine Eq.trans ?_ h3
    simp only [mulVec, dotProduct, Fintype.sum_sigma]
    refine Finset.sum_congr rfl fun v _ => ?_
    rw [← Finset.sum_filter_add_sum_filter_not Finset.univ fun k : m v => hid ⟨v, k⟩, Finset.sum_eq_zero (s := Finset.univ.filter fun k : m v => ¬ hid ⟨v, k⟩) fun k hk => by
      rw [dite_eq_right (Finset.mem_filter.1 hk).2, mul_zero], add_zero, ← Finset.sum_subtype_eq_sum_filter, Finset.subtype_univ]
    exact Finset.sum_congr rfl fun k _ => by rw [dite_eq_left k.2]; rfl

omit [DecidableEq Q] [DecidableEq K] [DecidableEq ι] in
/-- **Loopy belief propagation gives the exact metric times a vector**, at any fixed points of the two runs with positive beliefs, for any number of loops. -/
theorem loopy_metric (hW : W.PosDef) (hA : Function.Injective A.mulVec) (hΛ : (prec W A).map (fun a : ℝ => (a : ℂ)) = whole s t S R)
    {x : Messages m s t} {ν : Potentials m s t} (hx : next S R x = x) (h0 : 0 ≤ x) (hp : ∀ v, (S v - load x v).PosDef) (hν : nextPot S R (pot W A J c) x ν = ν)
    {x' : Messages (Hidden hid) s t} {ν' : Potentials (Hidden hid) s t} (hx' : next (cutS hid S) (cutR hid R) x' = x') (h0' : 0 ≤ x') (hp' : ∀ v, (cutS hid S v - load x' v).PosDef)
    (hν' : nextPot (cutS hid S) (cutR hid R) (cutPot hid (pot W A J c)) x' ν' = ν') :
    estimate hid W A J (mean S (pot W A J c) x ν) (mean (cutS hid S) (cutPot hid (pot W A J c)) x' ν') = seenMetric W A (look hid) J *ᵥ c :=
  estimate_exact hW hA hΛ (exact_means hx h0 hp hν) (exact_means hx' h0' hp' hν')

omit [DecidableEq Q] [DecidableEq ι] in
theorem whole_unit (hW : W.PosDef) (hA : Function.Injective A.mulVec) (hΛ : (prec W A).map (fun a : ℝ => (a : ℂ)) = whole s t S R) :
    IsUnit (whole s t S R).det ∧ IsUnit (whole s t (cutS hid S) (cutR hid R)).det := by
  have h1 : ∀ {n : Type _} [Fintype n] [DecidableEq n] {M : Matrix n n ℝ}, M.PosDef → IsUnit (M.map (fun a : ℝ => (a : ℂ))).det := by
    intro n _ _ M hM
    have : (M.map (fun a : ℝ => (a : ℂ))).det = ((M.det : ℝ) : ℂ) := (RingHom.map_det Complex.ofRealHom M).symm
    rw [this]
    exact isUnit_iff_ne_zero.2 (Complex.ofReal_ne_zero.2 (unit_of hM).ne_zero)
  have hp := prec_posDef hW hA
  refine ⟨hΛ ▸ h1 hp, ?_⟩
  rw [whole_cut, ← hΛ]
  exact h1 (hp.submatrix back_injective)

omit [DecidableEq Q] [DecidableEq K] [DecidableEq ι] in
/-- **One fixed point without the data is enough**: then the messages for the precisions converge in both runs, from zero, to fixed points with positive beliefs, and at these the messages for the
potentials have exactly one fixed point. With these
messages the metric times every vector is exact. -/
theorem loopy_exists (hW : W.PosDef) (hA : Function.Injective A.mulVec) (hΛ : (prec W A).map (fun a : ℝ => (a : ℂ)) = whole s t S R) (h : ∃ V V' B, GraphFixed S s t R V V' B) :
    ∃ (x : Messages m s t) (x' : Messages (Hidden hid) s t), Tendsto (fun k => (next S R)^[k] 0) atTop (𝓝 x) ∧ Tendsto (fun k => (next (cutS hid S) (cutR hid R))^[k] 0) atTop (𝓝 x') ∧
      ∀ (J : Matrix Q K ℝ) (c : K → ℝ), (∃! ν, nextPot S R (pot W A J c) x ν = ν) ∧ (∃! ν', nextPot (cutS hid S) (cutR hid R) (cutPot hid (pot W A J c)) x' ν' = ν') ∧
        ∀ ν ν', nextPot S R (pot W A J c) x ν = ν → nextPot (cutS hid S) (cutR hid R) (cutPot hid (pot W A J c)) x' ν' = ν' →
          estimate hid W A J (mean S (pot W A J c) x ν) (mean (cutS hid S) (cutPot hid (pot W A J c)) x' ν') = seenMetric W A (look hid) J *ᵥ c := by
  obtain ⟨y, hy⟩ := exists_fixed_iff.1 h
  obtain ⟨x, h1, h2, h3, h4, -⟩ := messages_converge hy
  obtain ⟨x', h1', h2', h3', h4', -⟩ := messages_converge (upper_clamp (hid := hid) hy)
  obtain ⟨u1, u2⟩ := whole_unit (hid := hid) hW hA hΛ
  exact ⟨x, x', h1, h1', fun J c => ⟨potential_exists h2 h3 h4 u1 _, potential_exists h2' h3' h4' u2 _, fun ν ν' hν hν' => loopy_metric hW hA hΛ h2 h3 h4 hν h2' h3' h4' hν'⟩⟩

theorem tendsto_part {P : Prop} [Decidable P] {f : ℕ → P → ℝ} {a : P → ℝ} (h : ∀ hP, Tendsto (fun k => f k hP) atTop (𝓝 (a hP))) :
    Tendsto (fun k => if hP : P then f k hP else 0) atTop (𝓝 (if hP : P then a hP else 0)) := by
  by_cases hP : P
  · simpa [hP] using h hP
  · simp [hP]

omit [DecidableEq Q] [DecidableEq K] in
open scoped Matrix.Norms.L2Operator in
/-- **For small couplings it converges**: the estimate from `k` steps of the two runs tends to the exact metric times the vector, for every start of the messages for the potentials. -/
theorem loopy_small {σ : I → ℝ} {r : ι → ℝ} {w : I → ℝ} (hD : Dominant s t σ r w) (hS : ∀ v, ((σ v : ℂ) • 1 : Matrix (m v) (m v) ℂ) ≤ S v) (hR : ∀ i, ‖R i‖ ≤ r i)
    (hW : W.PosDef) (hA : Function.Injective A.mulVec) (hΛ : (prec W A).map (fun a : ℝ => (a : ℂ)) = whole s t S R) (ν₀ : Potentials m s t) (ν₀' : Potentials (Hidden hid) s t) :
    Tendsto (fun k => estimate hid W A J (mean S (pot W A J c) ((both S R (pot W A J c))^[k] (0, ν₀)).1 ((both S R (pot W A J c))^[k] (0, ν₀)).2)
      (mean (cutS hid S) (cutPot hid (pot W A J c)) ((both (cutS hid S) (cutR hid R) (cutPot hid (pot W A J c)))^[k] (0, ν₀')).1
        ((both (cutS hid S) (cutR hid R) (cutPot hid (pot W A J c)))^[k] (0, ν₀')).2)) atTop (𝓝 (seenMetric W A (look hid) J *ᵥ c)) := by
  obtain ⟨u1, h1⟩ := small_means hD hS hR
  have hS' : ∀ v, ((σ v : ℂ) • 1 : Matrix (Hidden hid v) (Hidden hid v) ℂ) ≤ cutS hid S v := fun v => by
    have := (le_iff.1 (hS v)).submatrix (Subtype.val : Hidden hid v → m v)
    refine le_iff.2 ?_
    convert this using 1
    ext a b
    simp [cutS, Matrix.one_apply, Subtype.ext_iff]
  obtain ⟨u2, h2⟩ := small_means (S := cutS hid S) (R := cutR hid R) hD hS' fun i => (norm_sub_le (R i) Subtype.val_injective Subtype.val_injective).trans (hR i)
  have h3 : ∀ {n : Type _} [Fintype n] [DecidableEq n] {M : Matrix n n ℂ} (u : n → ℂ), IsUnit M.det → M *ᵥ (M⁻¹ *ᵥ u) = u := by
    intro n _ _ M u hM
    rw [mulVec_mulVec, mul_nonsing_inv _ hM, one_mulVec]
  rw [← estimate_exact (J := J) (c := c) (p := fun v i => ((whole s t S R)⁻¹ *ᵥ fun z => pot W A J c z.1 z.2) ⟨v, i⟩)
    (p' := fun v i => ((whole s t (cutS hid S) (cutR hid R))⁻¹ *ᵥ fun z => cutPot hid (pot W A J c) z.1 z.2) ⟨v, i⟩) hW hA hΛ (h3 _ u1) (h3 _ u2)]
  have h4 : Continuous fun u : (Σ v, m v) → ℝ => (Aᵀ * W * J)ᵀ *ᵥ u := Continuous.matrix_mulVec continuous_const continuous_id
  refine (h4.tendsto _).comp (tendsto_pi_nhds.2 fun z => Tendsto.sub ?_ ?_)
  · exact (Complex.continuous_re.tendsto _).comp (tendsto_pi_nhds.1 (h1 _ ν₀ z.1) z.2)
  · exact tendsto_part fun hz => (Complex.continuous_re.tendsto _).comp (tendsto_pi_nhds.1 (h2 (cutPot hid (pot W A J c)) ν₀' z.1) ⟨z.2, hz⟩)

end Metric

end Lenticulum.FisherLoopy
