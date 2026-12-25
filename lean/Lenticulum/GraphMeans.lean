import Lenticulum.GraphExistence

/-!
# The means of Gaussian belief propagation on a graph

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `GraphExistence.lean`. The model has the joint precision `whole S R` and the potential `h`, so its mean solves
`whole S R *ᵥ μ = h`.

* `Potentials`, `nextPot`: the messages for the potentials, and one step of propagation for them, with the cavity precisions of the messages `x`.
* `exact_means`: **at every fixed point the means are exact**, on every graph and without small couplings. Only the covariances are wrong.
-/

open Matrix
open scoped ComplexOrder MatrixOrder

namespace Lenticulum.GraphMeans

open SeveralLoops LoopWords GraphWords GraphExistence

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I}

/-- The messages for the potentials of all edges: into the start `s i`, and into the end `t i`. -/
abbrev Potentials (m : I → Type*) (s t : ι → I) := (∀ i, m (s i) → ℂ) × (∀ i, m (t i) → ℂ)

/-- The sum of all messages for the potential of each variable. -/
def loadPot (ν : Potentials m s t) (v : I) : m v → ℂ := ∑ i, ((Pi.single (s i) (ν.1 i) : ∀ v, m v → ℂ) v + (Pi.single (t i) (ν.2 i) : ∀ v, m v → ℂ) v)

/-- One step of belief propagation for the potentials `h`, with the cavity precisions of the messages `x`. -/
noncomputable def nextPot (S : ∀ v, Matrix (m v) (m v) ℂ) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (h : ∀ v, m v → ℂ) (x : Messages m s t) (ν : Potentials m s t) : Potentials m s t :=
  (fun i => -((R i * (atEnd S x i)⁻¹) *ᵥ (h (t i) + (loadPot ν (t i) - ν.2 i))), fun i => -(((R i)ᴴ * (atStart S x i)⁻¹) *ᵥ (h (s i) + (loadPot ν (s i) - ν.1 i))))

/-- The mean of the belief. -/
noncomputable def mean (S : ∀ v, Matrix (m v) (m v) ℂ) (h : ∀ v, m v → ℂ) (x : Messages m s t) (ν : Potentials m s t) (v : I) : m v → ℂ := (S v - load x v)⁻¹ *ᵥ (h v + loadPot ν v)

/-- The joint precision of all variables. -/
def whole (s t : ι → I) (S : ∀ v, Matrix (m v) (m v) ℂ) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) : Matrix (Σ v, m v) (Σ v, m v) ℂ := blockDiagonal' S + ∑ i, (join s t R i + (join s t R i)ᴴ)

/-- One edge: what the messages miss is multiplied by a matrix without the eigenvalue one, so it is zero. -/
theorem edge_exact {n k : Type*} [Fintype n] [DecidableEq n] [Fintype k] [DecidableEq k] {a : Matrix n n ℂ} {b : Matrix k k ℂ} {R : Matrix n k ℂ} {α η ν : n → ℂ} {β θ κ : k → ℂ}
    (ha : IsUnit a.det) (hb : IsUnit b.det) (hB : IsUnit (a - R * b⁻¹ * Rᴴ).det) (h1 : (a - R * b⁻¹ * Rᴴ) *ᵥ α = η + ν) (h2 : (b - Rᴴ * a⁻¹ * R) *ᵥ β = θ + κ)
    (h3 : ν = -((R * b⁻¹) *ᵥ θ)) (h4 : κ = -((Rᴴ * a⁻¹) *ᵥ η)) : (R * b⁻¹ * Rᴴ) *ᵥ α + R *ᵥ β + ν = 0 ∧ (Rᴴ * a⁻¹ * R) *ᵥ β + Rᴴ *ᵥ α + κ = 0 := by
  obtain ⟨D, hD⟩ : ∃ D, D = (R * b⁻¹ * Rᴴ) *ᵥ α + R *ᵥ β + ν := ⟨_, rfl⟩
  obtain ⟨E, hE⟩ : ∃ E, E = (Rᴴ * a⁻¹ * R) *ᵥ β + Rᴴ *ᵥ α + κ := ⟨_, rfl⟩
  have e1 : D = (R * b⁻¹) *ᵥ E := by
    have h5 : R *ᵥ β = (R * b⁻¹) *ᵥ (b *ᵥ β) := by rw [mulVec_mulVec, Matrix.mul_assoc, nonsing_inv_mul _ hb, Matrix.mul_one]
    have h6 : b *ᵥ β = θ + κ + (Rᴴ * a⁻¹ * R) *ᵥ β := by rw [← h2, sub_mulVec]; abel
    rw [hD, hE, h5, h6, h3]
    simp only [mulVec_add, mulVec_mulVec, Matrix.mul_assoc]
    abel
  have e2 : E = (Rᴴ * a⁻¹) *ᵥ D := by
    have h5 : Rᴴ *ᵥ α = (Rᴴ * a⁻¹) *ᵥ (a *ᵥ α) := by rw [mulVec_mulVec, Matrix.mul_assoc, nonsing_inv_mul _ ha, Matrix.mul_one]
    have h6 : a *ᵥ α = η + ν + (R * b⁻¹ * Rᴴ) *ᵥ α := by rw [← h1, sub_mulVec]; abel
    rw [hD, hE, h5, h6, h4]
    simp only [mulVec_add, mulVec_mulVec, Matrix.mul_assoc]
    abel
  have e3 : (a - R * b⁻¹ * Rᴴ) *ᵥ (a⁻¹ *ᵥ D) = 0 := by
    rw [sub_mulVec, mulVec_mulVec, mul_nonsing_inv _ ha, one_mulVec, sub_eq_zero]
    conv_lhs => rw [e1, e2]
    simp only [mulVec_mulVec, Matrix.mul_assoc]
  have e4 : a⁻¹ *ᵥ D = 0 := by
    have := congrArg (fun y => (a - R * b⁻¹ * Rᴴ)⁻¹ *ᵥ y) e3
    simp only [mulVec_mulVec, mulVec_zero] at this
    rwa [← Matrix.mul_assoc, nonsing_inv_mul _ hB, Matrix.one_mul] at this
  have e5 : D = 0 := by
    have := congrArg (fun y => a *ᵥ y) e4
    simpa only [mulVec_mulVec, mul_nonsing_inv _ ha, one_mulVec, mulVec_zero] using this
  exact ⟨hD ▸ e5, hE ▸ (by rw [e2, e5, mulVec_zero])⟩

theorem place_mulVec {u v : I} (T : Matrix (m u) (m v) ℂ) (y : (Σ v, m v) → ℂ) (a : I) (i : m a) :
    ((inc u * T * (inc v)ᴴ : Matrix (Σ v, m v) (Σ v, m v) ℂ) *ᵥ y) ⟨a, i⟩ = (Pi.single u (T *ᵥ fun k => y ⟨v, k⟩) : ∀ v, m v → ℂ) a i := by
  rw [mulVec, dotProduct]
  by_cases h : a = u
  · subst h
    rw [Pi.single_eq_same, Fintype.sum_sigma, Finset.sum_eq_single v (fun b _ hb => Finset.sum_eq_zero fun k _ => ?_) (by simp)]
    · simp only [place_apply]; rfl
    · have : (inc a * T * (inc v)ᴴ : Matrix (Σ v, m v) (Σ v, m v) ℂ) ⟨a, i⟩ ⟨b, k⟩ = 0 := by by_contra h1; exact hb (place_ne T h1).2
      rw [this, zero_mul]
  · rw [Pi.single_eq_of_ne h, Pi.zero_apply]
    refine Finset.sum_eq_zero fun z _ => ?_
    have : (inc u * T * (inc v)ᴴ : Matrix (Σ v, m v) (Σ v, m v) ℂ) ⟨a, i⟩ z = 0 := by by_contra h1; exact h (place_ne T h1).1
    rw [this, zero_mul]

omit [∀ v, DecidableEq (m v)] in
theorem block_mulVec (S : ∀ v, Matrix (m v) (m v) ℂ) (y : (Σ v, m v) → ℂ) (v : I) (i : m v) : (blockDiagonal' S *ᵥ y) ⟨v, i⟩ = (S v *ᵥ fun k => y ⟨v, k⟩) i := by
  rw [mulVec, dotProduct, Fintype.sum_sigma, Finset.sum_eq_single v (fun u _ hu => Finset.sum_eq_zero fun k _ => by rw [blockDiagonal'_apply_ne _ _ _ hu.symm, zero_mul]) (by simp)]
  simp only [blockDiagonal'_apply_eq]; rfl

omit [DecidableEq ι] in
/-- The joint precision, one variable at a time. -/
theorem whole_mulVec (S : ∀ v, Matrix (m v) (m v) ℂ) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (μ : ∀ v, m v → ℂ) (v : I) (i : m v) :
    (whole s t S R *ᵥ fun z => μ z.1 z.2) ⟨v, i⟩ =
      (S v *ᵥ μ v) i + ∑ e, ((Pi.single (s e) (R e *ᵥ μ (t e)) : ∀ v, m v → ℂ) v i + (Pi.single (t e) ((R e)ᴴ *ᵥ μ (s e)) : ∀ v, m v → ℂ) v i) := by
  rw [whole, add_mulVec, Pi.add_apply, block_mulVec, sum_mulVec, Finset.sum_apply]
  congr 1
  refine Finset.sum_congr rfl fun e _ => ?_
  have h1 : (join s t R e)ᴴ = inc (t e) * (R e)ᴴ * (inc (s e))ᴴ := by simp only [join, conjTranspose_mul, conjTranspose_conjTranspose, Matrix.mul_assoc]
  rw [add_mulVec, Pi.add_apply, h1, join, place_mulVec, place_mulVec]

omit [Fintype I] [DecidableEq ι] [∀ v, DecidableEq (m v)] in
theorem load_mulVec (x : Messages m s t) (μ : ∀ v, m v → ℂ) (v : I) (i : m v) :
    (load x v *ᵥ μ v) i = ∑ e, ((Pi.single (s e) (x.1 e *ᵥ μ (s e)) : ∀ v, m v → ℂ) v i + (Pi.single (t e) (x.2 e *ᵥ μ (t e)) : ∀ v, m v → ℂ) v i) := by
  have h1 : ∀ (u : I) (M : Matrix (m u) (m u) ℂ), (Pi.single u M : ∀ v, Matrix (m v) (m v) ℂ) v *ᵥ μ v = (Pi.single u (M *ᵥ μ u) : ∀ v, m v → ℂ) v := fun u M => by
    by_cases h : v = u
    · subst h; rw [Pi.single_eq_same, Pi.single_eq_same]
    · rw [Pi.single_eq_of_ne h, Pi.single_eq_of_ne h, zero_mulVec]
  rw [load_eq, sum_mulVec, Finset.sum_apply]
  refine Finset.sum_congr rfl fun e _ => ?_
  rw [part, add_mulVec, h1, h1, Pi.add_apply]

omit [DecidableEq ι] in
/-- **The means are exact at every fixed point** with positive beliefs, on every graph. -/
theorem exact_means {S : ∀ v, Matrix (m v) (m v) ℂ} {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {h : ∀ v, m v → ℂ} {x : Messages m s t} {ν : Potentials m s t}
    (hx : next S R x = x) (h0 : 0 ≤ x) (hp : ∀ v, (S v - load x v).PosDef) (hν : nextPot S R h x ν = ν) :
    (whole s t S R *ᵥ fun z => mean S h x ν z.1 z.2) = fun z => h z.1 z.2 := by
  obtain ⟨μ, hμ⟩ : ∃ μ : ∀ v, m v → ℂ, μ = mean S h x ν := ⟨_, rfl⟩
  have hB : ∀ v, (S v - load x v) *ᵥ μ v = h v + loadPot ν v := fun v => by rw [hμ, mean, mulVec_mulVec, mul_nonsing_inv _ (VectorLoop.det_unit (hp v)), one_mulVec]
  have h1 : ∀ e, R e * (atEnd S x e)⁻¹ * (R e)ᴴ = x.1 e := fun e => congrFun (congrArg Prod.fst hx) e
  have h2 : ∀ e, (R e)ᴴ * (atStart S x e)⁻¹ * R e = x.2 e := fun e => congrFun (congrArg Prod.snd hx) e
  have h3 : ∀ e, ν.1 e = _ := fun e => (congrFun (congrArg Prod.fst hν) e).symm
  have h4 : ∀ e, ν.2 e = _ := fun e => (congrFun (congrArg Prod.snd hν) e).symm
  have hs : ∀ e, atStart S x e - x.1 e = S (s e) - load x (s e) := fun e => by rw [atStart]; abel
  have ht : ∀ e, atEnd S x e - x.2 e = S (t e) - load x (t e) := fun e => by rw [atEnd]; abel
  have key : ∀ e, x.1 e *ᵥ μ (s e) + R e *ᵥ μ (t e) + ν.1 e = 0 ∧ x.2 e *ᵥ μ (t e) + (R e)ᴴ *ᵥ μ (s e) + ν.2 e = 0 := fun e => by
    have := edge_exact (α := μ (s e)) (β := μ (t e)) (η := h (s e) + (loadPot ν (s e) - ν.1 e)) (θ := h (t e) + (loadPot ν (t e) - ν.2 e)) (VectorLoop.det_unit (cavity_pos h0 hp e).1)
      (VectorLoop.det_unit (cavity_pos h0 hp e).2) (by rw [h1, hs]; exact VectorLoop.det_unit (hp _)) (by rw [h1, hs, hB]; abel) (by rw [h2, ht, hB]; abel) (h3 e) (h4 e)
    rwa [h1, h2] at this
  rw [← hμ]
  funext ⟨v, i⟩
  rw [whole_mulVec]
  have h5 : S v *ᵥ μ v = h v + loadPot ν v + load x v *ᵥ μ v := by rw [← hB, sub_mulVec]; abel
  rw [h5, Pi.add_apply, Pi.add_apply, load_mulVec, loadPot, Finset.sum_apply, add_assoc, add_assoc, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  refine add_eq_left.2 (Finset.sum_eq_zero fun e _ => ?_)
  have h6 : ∀ (u : I) (a b c : m u → ℂ), a + b + c = 0 → (Pi.single u c : ∀ v, m v → ℂ) v i + ((Pi.single u a : ∀ v, m v → ℂ) v i + (Pi.single u b : ∀ v, m v → ℂ) v i) = 0 := fun u a b c hz => by
    by_cases hv : v = u
    · subst hv
      rw [Pi.single_eq_same, Pi.single_eq_same, Pi.single_eq_same]
      have := congrFun hz i
      simp only [Pi.add_apply, Pi.zero_apply] at this
      linear_combination this
    · simp [Pi.single_eq_of_ne hv]
  have h7 := h6 _ _ _ _ (key e).1
  have h8 := h6 _ _ _ _ (key e).2
  rw [Pi.add_apply]
  linear_combination h7 + h8

end Lenticulum.GraphMeans
