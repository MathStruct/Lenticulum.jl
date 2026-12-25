import Lenticulum.SwitchDensity
import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.MeasureTheory.Group.Integral
import Mathlib.MeasureTheory.Measure.Haar.InnerProductSpace

/-!
# A switching Gaussian chain

`vault/Design/Square-Root Factors and Gaussian Branches.md` §6. The latents `h` have the energy `‖h - b k‖² / 2 + ‖C h‖² / 2`: the switches `k` only choose the
offsets `b k`, and the rows `C` couple the latents.

* `switch_law`: with the latents integrated out, the switches have the weight `exp (-‖b k‖² / 2 + ⟪b k, J⁻¹ (b k)⟫ / 2)`, up to a factor that is the same for
  all `k`. `J = I + Cᵀ C` is the precision.
* `switch_law_pairs`: if the offsets are a sum over positions, the exponent has single and pairwise terms only, between all pairs of positions.
* `categorical_chain`: every chain with positive tables on neighbours is the law of the switches of such a model, with two blocks per position and offsets
  that see one switch each.
-/

open MeasureTheory Finset
open scoped InnerProductSpace

namespace Lenticulum.SwitchingChain

section General

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- The energy of the latents `h` for the offset `b`. -/
noncomputable def latentEnergy (C : E →ₗ[ℝ] F) (b h : E) : ℝ := ‖h - b‖ ^ 2 / 2 + ‖C h‖ ^ 2 / 2

/-- `m = J⁻¹ b` for the precision `J = I + Cᵀ C`. -/
def IsMean (C : E →ₗ[ℝ] F) (b m : E) : Prop := ∀ h, ⟪m, h⟫_ℝ + ⟪C m, C h⟫_ℝ = ⟪b, h⟫_ℝ

omit [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] in
theorem latentEnergy_eq {C : E →ₗ[ℝ] F} {b m : E} (hm : IsMean C b m) (h : E) :
    latentEnergy C b h = latentEnergy C 0 (h - m) + (‖b‖ ^ 2 / 2 - ⟪b, m⟫_ℝ / 2) := by
  have h1 := hm h
  have h2 := hm m
  rw [real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq] at h2
  simp only [latentEnergy, sub_zero, map_sub, norm_sub_sq_real]
  rw [real_inner_comm b h, real_inner_comm m h, real_inner_comm (C m) (C h)]
  linarith

omit [MeasurableSpace E] [BorelSpace E] in
/-- `J⁻¹` exists, whatever the coupling. -/
theorem exists_isMean [FiniteDimensional ℝ F] (C : E →ₗ[ℝ] F) : ∃ M : E →ₗ[ℝ] E, ∀ b, IsMean C b (M b) := by
  let J : E →ₗ[ℝ] E := LinearMap.id + LinearMap.adjoint C ∘ₗ C
  have hJ : ∀ m h, ⟪J m, h⟫_ℝ = ⟪m, h⟫_ℝ + ⟪C m, C h⟫_ℝ := fun m h => by
    simp only [J, LinearMap.add_apply, LinearMap.id_apply, LinearMap.comp_apply, inner_add_left, LinearMap.adjoint_inner_left]
  have hinj : Function.Injective J := by
    rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
    intro m hm
    have h1 := hJ m m
    rw [hm, inner_zero_left, real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq] at h1
    exact norm_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 (by nlinarith [sq_nonneg ‖m‖, sq_nonneg ‖C m‖]))
  let e := LinearEquiv.ofInjectiveEndo J hinj
  exact ⟨e.symm, fun b h => by rw [← hJ]; exact congrArg (fun x => ⟪x, h⟫_ℝ) (e.apply_symm_apply b)⟩

/-- The factor in front is positive and finite. -/
theorem integral_latent_pos (C : E →ₗ[ℝ] F) : 0 < ∫ h, Real.exp (-latentEnergy C 0 h) := by
  have hC : Continuous C := C.continuous_of_finiteDimensional
  refine integral_exp_pos ((SwitchDensity.integrable_bump (E := E) one_half_pos).mono' ?_ (.of_forall fun h => ?_))
  · exact (by unfold latentEnergy; fun_prop : Continuous fun h => Real.exp (-latentEnergy C 0 h)).aestronglyMeasurable
  · rw [Real.norm_of_nonneg (Real.exp_pos _).le, SwitchDensity.bump, Real.exp_le_exp, latentEnergy, sub_zero]
    nlinarith [sq_nonneg ‖C h‖]

/-- **The law of the switches.** The factor in front does not depend on the offset, so not on the switches. -/
theorem switch_law {C : E →ₗ[ℝ] F} {b m : E} (hm : IsMean C b m) :
    ∫ h, Real.exp (-latentEnergy C b h) = (∫ h, Real.exp (-latentEnergy C 0 h)) * Real.exp (-‖b‖ ^ 2 / 2 + ⟪b, m⟫_ℝ / 2) := by
  have h1 : ∀ h, Real.exp (-latentEnergy C b h) = Real.exp (-latentEnergy C 0 (h - m)) * Real.exp (-‖b‖ ^ 2 / 2 + ⟪b, m⟫_ℝ / 2) := fun h => by
    rw [latentEnergy_eq hm, ← Real.exp_add]; congr 1; ring
  simp only [h1]
  rw [integral_mul_const, integral_sub_right_eq_self fun h => Real.exp (-latentEnergy C 0 h)]

/-- **Single and pairwise terms only,** between all pairs of positions. `M` is `J⁻¹`, and `o t j` the offset that the outcome `j` of position `t` adds. -/
theorem switch_law_pairs {ι : Type*} [Fintype ι] {S : ι → Type*} {C : E →ₗ[ℝ] F} {M : E →ₗ[ℝ] E} (hM : ∀ b, IsMean C b (M b)) (o : ∀ t, S t → E) (k : ∀ t, S t) :
    ∫ h, Real.exp (-latentEnergy C (∑ t, o t (k t)) h) =
      (∫ h, Real.exp (-latentEnergy C 0 h)) * Real.exp (∑ s, ∑ t, (⟪o s (k s), M (o t (k t))⟫_ℝ - ⟪o s (k s), o t (k t)⟫_ℝ) / 2) := by
  rw [switch_law (hM _)]
  congr 2
  rw [← real_inner_self_eq_norm_sq, map_sum]
  simp only [sum_inner, inner_sum, ← sum_div, sum_sub_distrib]
  rw [sum_comm (f := fun x i => ⟪o i (k i), o x (k x)⟫_ℝ), sum_comm (f := fun x i => ⟪o i (k i), M (o x (k x))⟫_ℝ)]
  ring

end General

/-! ### The categorical chain -/

variable {n : ℕ} {K : Type*} [Fintype K] [DecidableEq K]

/-- The latents: two blocks per position, `false` for the tables and `true` for the switch. -/
abbrev Latent (n : ℕ) (K : Type*) := EuclideanSpace ℝ (Fin (n + 1) × Bool × K)

/-- The coupling: the switch block of a position against the table block of the next. -/
noncomputable def coupling (n : ℕ) (K : Type*) [Fintype K] : Latent n K →ₗ[ℝ] EuclideanSpace ℝ (Fin n × K) where
  toFun h := WithLp.toLp 2 fun p => h (p.1.succ, false, p.2) - h (p.1.castSucc, true, p.2)
  map_add' h h' := by ext p; simp; ring
  map_smul' r h := by ext p; simp; ring

/-- The offset of position `t` for its switch `j`: three times the column `j` of the table before it, and the unit vector of `j`. -/
noncomputable def offset (w : Fin n → K → K → ℝ) (t : Fin (n + 1)) (j : K) : Bool → K → ℝ
  | false => fun i => Fin.cases (motive := fun _ => ℝ) 0 (fun s => 3 * w s i j) t
  | true => fun i => if i = j then 1 else 0

/-- All offsets. Those of position `t` depend on `k t` only. -/
noncomputable def offsets (w : Fin n → K → K → ℝ) (k : Fin (n + 1) → K) : Latent n K := WithLp.toLp 2 fun p => offset w p.1 (k p.1) p.2.1 p.2.2

/-- The mean of the latents given the switches. -/
noncomputable def mean (w : Fin n → K → K → ℝ) (k : Fin (n + 1) → K) : Latent n K := WithLp.toLp 2 fun p => match p.2.1 with
  | false => Fin.cases (motive := fun _ => ℝ) 0 (fun s => (offset w s.castSucc (k s.castSucc) true p.2.2 + 2 * offset w s.succ (k s.succ) false p.2.2) / 3) p.1
  | true => Fin.lastCases (motive := fun _ => ℝ) (offset w (Fin.last n) (k (Fin.last n)) true p.2.2)
      (fun s => (2 * offset w s.castSucc (k s.castSucc) true p.2.2 + offset w s.succ (k s.succ) false p.2.2) / 3) p.1

omit [DecidableEq K] in
theorem inner_latent (a b : Latent n K) :
    ⟪a, b⟫_ℝ = (∑ i, a (0, false, i) * b (0, false, i) + ∑ s : Fin n, ∑ i, a (s.succ, false, i) * b (s.succ, false, i)) +
      (∑ s : Fin n, ∑ i, a (s.castSucc, true, i) * b (s.castSucc, true, i) + ∑ i, a (Fin.last n, true, i) * b (Fin.last n, true, i)) := by
  have h : ⟪a, b⟫_ℝ = ∑ t, (∑ i, a (t, false, i) * b (t, false, i) + ∑ i, a (t, true, i) * b (t, true, i)) := by
    rw [PiLp.inner_apply, Fintype.sum_prod_type]
    refine sum_congr rfl fun t _ => ?_
    rw [Fintype.sum_prod_type, Fintype.sum_bool, add_comm]
    simp [mul_comm]
  rw [h, sum_add_distrib, Fin.sum_univ_succ, Fin.sum_univ_castSucc (f := fun t => ∑ i, a (t, true, i) * b (t, true, i))]

theorem isMean_mean (w : Fin n → K → K → ℝ) (k : Fin (n + 1) → K) : IsMean (coupling n K) (offsets w k) (mean w k) := by
  intro h
  have h1 : ⟪coupling n K (mean w k), coupling n K h⟫_ℝ = ∑ s : Fin n, ∑ i, (mean w k (s.succ, false, i) - mean w k (s.castSucc, true, i)) *
      (h (s.succ, false, i) - h (s.castSucc, true, i)) := by
    rw [PiLp.inner_apply, Fintype.sum_prod_type]
    simp [coupling, mul_comm]
  rw [h1, inner_latent, inner_latent]
  have h2 : ∀ i, mean w k (0, false, i) = offsets w k (0, false, i) := fun i => by simp [mean, offsets, offset]
  have h3 : ∀ i, mean w k (Fin.last n, true, i) = offsets w k (Fin.last n, true, i) := fun i => by simp [mean, offsets]
  have h4 : ∑ s : Fin n, ∑ i, mean w k (s.succ, false, i) * h (s.succ, false, i) + ∑ s : Fin n, ∑ i, mean w k (s.castSucc, true, i) * h (s.castSucc, true, i) +
      ∑ s : Fin n, ∑ i, (mean w k (s.succ, false, i) - mean w k (s.castSucc, true, i)) * (h (s.succ, false, i) - h (s.castSucc, true, i)) =
      ∑ s : Fin n, ∑ i, offsets w k (s.succ, false, i) * h (s.succ, false, i) + ∑ s : Fin n, ∑ i, offsets w k (s.castSucc, true, i) * h (s.castSucc, true, i) := by
    simp only [← sum_add_distrib]
    refine sum_congr rfl fun s _ => sum_congr rfl fun i _ => ?_
    simp only [mean, offsets, Fin.cases_succ, Fin.lastCases_castSucc]
    ring
  simp only [h2, h3]
  linarith

/-- The self terms: what position `t` adds to the exponent on its own. -/
noncomputable def selfTerm (w : Fin n → K → K → ℝ) (t : Fin (n + 1)) (j : K) : ℝ :=
  -(∑ i, offset w t j false i ^ 2) / 6 + Fin.lastCases (motive := fun _ => ℝ) 0 (fun _ => -(1 / 6)) t

theorem exponent_eq (w : Fin n → K → K → ℝ) (k : Fin (n + 1) → K) :
    -‖offsets w k‖ ^ 2 / 2 + ⟪offsets w k, mean w k⟫_ℝ / 2 = ∑ t, selfTerm w t (k t) + ∑ s : Fin n, w s (k s.castSucc) (k s.succ) := by
  have hone : ∀ j : K, ∑ i, (if i = j then (1 : ℝ) else 0) ^ 2 = 1 := fun j => by simp
  have h1 : ∑ t, selfTerm w t (k t) = ∑ s : Fin n, (-(∑ i, (3 * w s i (k s.succ)) ^ 2) / 6) + ∑ _s : Fin n, (-(1 / 6) : ℝ) := by
    simp only [selfTerm, sum_add_distrib]
    rw [Fin.sum_univ_succ, Fin.sum_univ_castSucc (f := fun t => Fin.lastCases (motive := fun _ => ℝ) 0 (fun _ => -(1 / 6)) t)]
    simp [offset]
  have h2 : ∀ s : Fin n, w s (k s.castSucc) (k s.succ) = ∑ i, (if i = k s.castSucc then (1 : ℝ) else 0) * w s i (k s.succ) := fun s => by simp
  rw [← real_inner_self_eq_norm_sq, inner_latent, inner_latent, h1]
  simp only [h2, ← sum_add_distrib]
  have h3 : ∀ s : Fin n, -(∑ i, (3 * w s i (k s.succ)) ^ 2) / 6 + -(1 / 6) = ∑ i, (-(3 * w s i (k s.succ)) ^ 2 / 6 - (if i = k s.castSucc then (1 : ℝ) else 0) ^ 2 / 6) := fun s => by
    rw [sum_sub_distrib, ← sum_div, ← sum_div, hone, sum_neg_distrib]; ring
  simp only [h3, ← sum_add_distrib]
  simp only [mean, offsets, offset, Fin.cases_zero, Fin.cases_succ, Fin.lastCases_castSucc, Fin.lastCases_last]
  have h4 : ∀ (A B C D L P Q : ℝ), A = 0 → B = 0 → -(A + P + (Q + L)) / 2 + (B + C + (D + L)) / 2 = -(P + Q) / 2 + (C + D) / 2 := by
    intro A B C D L P Q hA hB; rw [hA, hB]; ring
  rw [h4 _ _ _ _ _ _ _ (by simp) (by simp), ← sum_add_distrib, ← sum_add_distrib, ← sum_neg_distrib, sum_div, sum_div, ← sum_add_distrib]
  refine sum_congr rfl fun s _ => ?_
  rw [← sum_add_distrib, ← sum_add_distrib, ← sum_neg_distrib, sum_div, sum_div, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

/-- **A categorical chain is a special case.** For all log-tables `v` on positions and `w` on neighbours there are unary terms `u`, such that the switching model
gives every assignment `k` of the switches the weight `exp (∑ v + ∑ w)`, up to one positive factor. -/
theorem categorical_chain (v : Fin (n + 1) → K → ℝ) (w : Fin n → K → K → ℝ) :
    ∃ (u : Fin (n + 1) → K → ℝ) (Z : ℝ), 0 < Z ∧ ∀ k : Fin (n + 1) → K,
      ∫ h, Real.exp (-(∑ t, u t (k t) + latentEnergy (coupling n K) (offsets w k) h)) =
        Z * Real.exp (∑ t, v t (k t) + ∑ s : Fin n, w s (k s.castSucc) (k s.succ)) := by
  refine ⟨fun t j => selfTerm w t j - v t j, ∫ h, Real.exp (-latentEnergy (coupling n K) 0 h), ?_, fun k => ?_⟩
  · exact integral_latent_pos _
  · have h1 : ∀ h, Real.exp (-(∑ t, (selfTerm w t (k t) - v t (k t)) + latentEnergy (coupling n K) (offsets w k) h)) =
        Real.exp (-∑ t, (selfTerm w t (k t) - v t (k t))) * Real.exp (-latentEnergy (coupling n K) (offsets w k) h) := fun h => by
      rw [← Real.exp_add]; congr 1; ring
    simp only [h1]
    rw [integral_const_mul, switch_law (isMean_mean w k), exponent_eq, mul_left_comm, ← Real.exp_add, sum_sub_distrib]
    congr 2
    ring

end Lenticulum.SwitchingChain
