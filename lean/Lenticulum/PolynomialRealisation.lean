import Lenticulum.Pinkus

/-!
# Theorem 4 without separating time features

Vault note: `Universal Approximation for Implicit Diffusion Learners`, §4, the remark on time features. The proof of Theorem 4 realises the target exactly at a
node level that the time features separate from the others. For approximate answers no such level is needed: if `∑ c_k α_k^j ≠ 0` for every `j` (true for
`c_k, α_k > 0` and at least one node), the operator `E ↦ ∑ c_k E(α_k z + s_k)` maps the polynomials onto themselves (`exists_shiftSum_eq`), and polynomials are dense in `Cᵐ`.

* `linProds d`: the span of the products of fewer than `d` linear functionals, i.e. the polynomials of degree less than `d`.
* `exists_energy_network_blind`, `exists_field_network_blind`: Theorem 4 for any dense class of networks and any time features, also constant ones.
* `exists_energy_network_pos`, `exists_field_network_pos`: for one hidden layer, positive weights and `α_k > 0`.
-/

open Metric Set Filter Topology
open scoped InnerProductSpace ContDiff

namespace Lenticulum

section Operator

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The product of linear functionals. -/
def linProd (s : List (E →L[ℝ] ℝ)) (x : E) : ℝ := (s.map fun M => M x).prod

variable (E) in
/-- The polynomials of degree less than `d`: the span of the products of fewer than `d` linear functionals. -/
def linProds (d : ℕ) : Submodule ℝ (E → ℝ) := Submodule.span ℝ {u | ∃ s : List (E →L[ℝ] ℝ), s.length < d ∧ u = linProd s}

theorem linProds_mono {d d' : ℕ} (h : d ≤ d') : linProds E d ≤ linProds E d' :=
  Submodule.span_mono fun _ ⟨s, hs, hu⟩ => ⟨s, hs.trans_le h, hu⟩

theorem linProd_mem {s : List (E →L[ℝ] ℝ)} {d : ℕ} (h : s.length < d) : linProd s ∈ linProds E d := Submodule.subset_span ⟨s, h, rfl⟩

/-- Multiplication by a functional raises the degree by one. -/
theorem mul_mem_linProds (M : E →L[ℝ] ℝ) {d : ℕ} {u : E → ℝ} (hu : u ∈ linProds E d) : (fun x => M x * u x) ∈ linProds E (d + 1) := by
  induction hu using Submodule.span_induction with
  | mem u hu =>
    obtain ⟨s, hs, rfl⟩ := hu
    have : (fun x => M x * linProd s x) = linProd (M :: s) := by funext x; simp [linProd]
    rw [this]
    exact linProd_mem (by simpa using hs)
  | zero => convert (linProds E (d + 1)).zero_mem using 1; funext x; simp
  | add u v _ _ hu hv => convert Submodule.add_mem _ hu hv using 1; funext x; simp [mul_add]
  | smul c u _ hu =>
    have : (fun x => M x * (c • u) x) = c • fun x => M x * u x := by funext x; simp only [Pi.smul_apply, smul_eq_mul]; ring
    rw [this]; exact Submodule.smul_mem _ c hu

theorem contDiff_linProds {d : ℕ} {u : E → ℝ} (hu : u ∈ linProds E d) {m : WithTop ℕ∞} : ContDiff ℝ m u := by
  induction hu using Submodule.span_induction with
  | mem u hu =>
    obtain ⟨s, -, rfl⟩ := hu
    induction s with
    | nil => exact contDiff_const
    | cons M s ih =>
      have : linProd (M :: s) = fun x => M x * linProd s x := by funext x; simp [linProd]
      rw [this]; exact M.contDiff.mul ih
  | zero => exact contDiff_const
  | add u v _ _ hu hv => exact hu.add hv
  | smul c u _ hu => exact contDiff_const.smul hu

/-- Every polynomial function has a degree. -/
theorem exists_mem_linProds {u : E → ℝ} (hu : u ∈ polyFun E) : ∃ d, u ∈ linProds E d := by
  obtain ⟨n, L, P, rfl⟩ := hu
  induction P using MvPolynomial.induction_on with
  | C a =>
    refine ⟨1, ?_⟩
    have : (fun x => MvPolynomial.eval (fun i => L i x) (MvPolynomial.C a)) = a • linProd [] := by funext x; simp [linProd]
    rw [this]; exact Submodule.smul_mem _ a (linProd_mem (by simp))
  | add p q hp hq =>
    obtain ⟨d, hd⟩ := hp
    obtain ⟨d', hd'⟩ := hq
    refine ⟨max d d', ?_⟩
    simp only [map_add]
    exact Submodule.add_mem _ (linProds_mono (le_max_left _ _) hd) (linProds_mono (le_max_right _ _) hd')
  | mul_X p i hp =>
    obtain ⟨d, hd⟩ := hp
    refine ⟨d + 1, ?_⟩
    simpa only [map_mul, MvPolynomial.eval_X, mul_comm] using mul_mem_linProds (L i) hd

/-- A product of functionals of `a x + b` is `a^j` times the product, up to lower degree. -/
theorem linProd_affine (a : ℝ) (b : E) (s : List (E →L[ℝ] ℝ)) : (fun x => linProd s (a • x + b) - a ^ s.length * linProd s x) ∈ linProds E s.length := by
  induction s with
  | nil => convert (linProds E 0).zero_mem using 1; funext x; simp [linProd]
  | cons M s ih =>
    have h1 := Submodule.smul_mem _ a (mul_mem_linProds M ih)
    have h2 := linProds_mono (Nat.le_succ _) (Submodule.smul_mem _ (M b) ih)
    have h3 := Submodule.smul_mem _ (M b * a ^ s.length) (linProd_mem (Nat.lt_succ_self s.length))
    convert Submodule.add_mem _ (Submodule.add_mem _ h1 h2) h3 using 1
    funext x
    simp only [linProd, List.map_cons, List.prod_cons, List.length_cons, map_add, map_smul, smul_eq_mul, Pi.add_apply, Pi.smul_apply, pow_succ]
    ring

variable {K : Type*} [Fintype K]

/-- The node sum `∑ c_k E(α_k z + s_k)`, as a linear map. -/
def shiftSum (c α : K → ℝ) (s : K → E) : (E → ℝ) →ₗ[ℝ] (E → ℝ) where
  toFun u z := ∑ k, c k * u (α k • z + s k)
  map_add' u v := by funext z; simp [mul_add, Finset.sum_add_distrib]
  map_smul' a u := by funext z; simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum]; exact Finset.sum_congr rfl fun k _ => by ring

/-- **The node sum maps the polynomials of degree less than `d` onto themselves**, if no `∑ c_k α_k^j` vanishes. -/
theorem exists_shiftSum_eq {c α : K → ℝ} (s : K → E) (hA : ∀ j : ℕ, ∑ k, c k * α k ^ j ≠ 0) (d : ℕ) :
    ∀ p ∈ linProds E d, ∃ q ∈ linProds E d, shiftSum c α s q = p := by
  induction d with
  | zero =>
    intro p hp
    have : linProds E 0 = ⊥ := by simp [linProds]
    rw [this, Submodule.mem_bot] at hp
    exact ⟨0, Submodule.zero_mem _, by rw [hp, map_zero]⟩
  | succ d ih =>
    have hle : linProds E (d + 1) ≤ (linProds E (d + 1)).map (shiftSum c α s) := by
      refine Submodule.span_le.mpr ?_
      rintro _ ⟨l, hl, rfl⟩
      have hr : shiftSum c α s (linProd l) - (∑ k, c k * α k ^ l.length) • linProd l ∈ linProds E l.length := by
        convert Submodule.sum_mem _ fun k (_ : k ∈ Finset.univ) => Submodule.smul_mem _ (c k) (linProd_affine (α k) (s k) l) using 1
        funext x
        simp only [shiftSum, LinearMap.coe_mk, AddHom.coe_mk, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_apply, mul_sub, Finset.sum_sub_distrib,
          Finset.sum_mul, mul_assoc]
      obtain ⟨q, hq, h⟩ := ih _ (linProds_mono (Nat.lt_succ_iff.mp hl) hr)
      refine ⟨(∑ k, c k * α k ^ l.length)⁻¹ • (linProd l - q),
        Submodule.smul_mem _ _ (Submodule.sub_mem _ (linProd_mem hl) (linProds_mono (Nat.le_succ d) hq)), ?_⟩
      rw [map_smul, map_sub, h, sub_sub_cancel, inv_smul_smul₀ (hA _)]
    exact fun p hp => hle hp

/-- Every polynomial is the node sum of a smooth function. -/
theorem exists_smooth_shiftSum_eq {c α : K → ℝ} (s : K → E) (hA : ∀ j : ℕ, ∑ k, c k * α k ^ j ≠ 0) {p : E → ℝ} (hp : p ∈ polyFun E) :
    ∃ q : E → ℝ, ContDiff ℝ ∞ q ∧ ∀ z, ∑ k, c k * q (α k • z + s k) = p z := by
  obtain ⟨d, hd⟩ := exists_mem_linProds hp
  obtain ⟨q, hq, h⟩ := exists_shiftSum_eq s hA d p hd
  exact ⟨q, contDiff_linProds hq, congrFun h⟩

theorem sum_mul_pow_ne_zero [Nonempty K] {c α : K → ℝ} (hc : ∀ k, 0 < c k) (hα : ∀ k, 0 < α k) (j : ℕ) : ∑ k, c k * α k ^ j ≠ 0 :=
  (Finset.sum_pos (fun k _ => mul_pos (hc k) (pow_pos (hα k) j)) Finset.univ_nonempty).ne'

end Operator

section Energy

variable {V : Type} [NormedAddCommGroup V] [InnerProductSpace ℝ V] [FiniteDimensional ℝ V] {K : Type*} [Fintype K]
  {T : Type*} [NormedAddCommGroup T] [NormedSpace ℝ T] (c α σ : K → ℝ) (e : K → V) (τ : K → T)

/-- `C²`-close functions have `C¹`-close gradients. -/
theorem gradient_close {f g : V → ℝ} (hf : ContDiff ℝ 2 f) (hg : ContDiff ℝ 2 g) {β : ℝ} {z : V} (h : ∀ k ≤ 2, ‖iteratedFDeriv ℝ k (f - g) z‖ ≤ β) :
    ‖gradient f z - gradient g z‖ ≤ β ∧ ‖fderiv ℝ (gradient f) z - fderiv ℝ (gradient g) z‖ ≤ β := by
  have hr : ∀ A : V →L[ℝ] ℝ, ‖riesz V A‖ ≤ ‖A‖ := fun A => ((InnerProductSpace.toDual ℝ V).symm.norm_map A).le
  have hgr : ∀ f : V → ℝ, gradient f = fun z => riesz V (fderiv ℝ f z) := fun f => rfl
  have h1 : ∀ {f : V → ℝ}, ContDiff ℝ 2 f → ContDiff ℝ 1 (fderiv ℝ f) := fun hf => hf.fderiv_right (by norm_num)
  have hs : fderiv ℝ (f - g) = fderiv ℝ f - fderiv ℝ g := by
    funext y; exact fderiv_sub (hf.differentiable two_ne_zero y) (hg.differentiable two_ne_zero y)
  constructor
  · rw [hgr, hgr, ← map_sub]
    refine (hr _).trans ?_
    have h2 := h 1 one_le_two
    rwa [← norm_iteratedFDeriv_fderiv, norm_iteratedFDeriv_zero, hs] at h2
  · have h3 : ∀ {f : V → ℝ}, ContDiff ℝ 2 f → fderiv ℝ (gradient f) z = riesz V ∘L fderiv ℝ (fderiv ℝ f) z := fun hf => by
      rw [hgr]; exact ((riesz V).hasFDerivAt.comp z ((h1 hf).differentiable one_ne_zero z).hasFDerivAt).fderiv
    have h2 := h 2 le_rfl
    rw [← norm_iteratedFDeriv_fderiv, ← norm_iteratedFDeriv_fderiv, norm_iteratedFDeriv_zero, hs,
      fderiv_sub ((h1 hf).differentiable one_ne_zero z) ((h1 hg).differentiable one_ne_zero z)] at h2
    rw [h3 hf, h3 hg, ← ContinuousLinearMap.comp_sub]
    refine (ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg _) fun x => ?_).trans h2
    rw [ContinuousLinearMap.comp_apply]
    exact (hr _).trans (ContinuousLinearMap.le_opNorm _ _)

/-- **Theorem 4 for energy networks, without separating a level**: the time features `τ` are arbitrary, also constant. The schedule only has to
satisfy `∑ c_k α_k^j ≠ 0` for every `j`. -/
theorem exists_energy_network_blind (hA : ∀ j : ℕ, ∑ k, c k * α k ^ j ≠ 0) {J : Type*} [Finite J] (q : J → Query V) {η : ℝ} (hη : 0 < η)
    {𝒩 : Set (V × T → ℝ)} (h𝒩 : DenseC 2 𝒩) (l : V) {Ψ : V → ℝ} (hΨ : ContDiff ℝ 2 Ψ) (hr : ∀ j, (q j).Regular (gradient Ψ)) :
    ∃ N ∈ 𝒩, ∀ j, (q j).AnswersMatch (gradient Ψ) (gradient (nodeEnergy c α σ e τ l N)) η := by
  have hgrad : ContDiff ℝ 1 (gradient Ψ) := (InnerProductSpace.toDual ℝ V).symm.contDiff.comp (hΨ.fderiv_right (by norm_num))
  obtain ⟨β, hβ, hclose⟩ := exists_close_queries q hgrad hr hη
  have hC : IsCompact (⋃ j, (q j).window) := isCompact_iUnion fun j => (q j).isCompact_window
  obtain ⟨p, hp, -, hpc⟩ := denseC_polyFun (E := V) 2 (fun z => Ψ z + ⟪l, z⟫_ℝ) (hΨ.add (innerSL ℝ l).contDiff) _ hC (β / 2) (half_pos hβ)
  obtain ⟨E, hE, hEp⟩ := exists_smooth_shiftSum_eq (fun k => σ k • e k) hA hp
  have hE' : ContDiff ℝ 2 fun x : V × T => E x.1 := (contDiff_infty.mp hE 2).comp contDiff_fst
  set U : V → ℝ := fun z => p z - ⟪l, z⟫_ℝ with hU
  have hUs : ContDiff ℝ 2 U := (contDiff_polyFun hp).sub (innerSL ℝ l).contDiff
  have hreal : ∀ z, nodeEnergy c α σ e τ l (fun x : V × T => E x.1) z = U z := fun z => by
    change _ = p z - ⟪l, z⟫_ℝ
    rw [← hEp z]; rfl
  obtain ⟨N, hN, -, hN1, h⟩ := exists_energy_close_of_realisation c α σ e τ h𝒩 l hUs hC hE' (.of_forall hreal) (half_pos hβ)
  refine ⟨N, hN, hclose _ hN1 fun z hz => ?_⟩
  have h1 : U - Ψ = p - fun z => Ψ z + ⟪l, z⟫_ℝ := by funext z; simp only [hU, Pi.sub_apply]; ring
  have h2 := gradient_close hUs hΨ (z := z) fun k hk => by rw [h1]; exact hpc k hk z hz
  exact ⟨(norm_sub_le_norm_sub_add_norm_sub _ _ _).trans (by linarith [(h z hz).1, h2.1]),
    (norm_sub_le_norm_sub_add_norm_sub _ _ _).trans (by linarith [(h z hz).2, h2.2])⟩

/-- **For one hidden layer, positive weights and `α_k > 0`.** -/
theorem exists_energy_network_pos {T : Type} [NormedAddCommGroup T] [NormedSpace ℝ T] [FiniteDimensional ℝ T] (τ : K → T) [Nonempty K]
    (hc : ∀ k, 0 < c k) (hα : ∀ k, 0 < α k) {J : Type*} [Finite J] (q : J → Query V) {η : ℝ} (hη : 0 < η) {s : ℝ → ℝ} (hs : ContDiff ℝ 2 s)
    (hs' : ¬ ∃ p : Polynomial ℝ, ∀ x, s x = p.eval x) (l : V) {Ψ : V → ℝ} (hΨ : ContDiff ℝ 2 Ψ) (hr : ∀ j, (q j).Regular (gradient Ψ)) :
    ∃ N ∈ shallowNets (V × T) s, ∀ j, (q j).AnswersMatch (gradient Ψ) (gradient (nodeEnergy c α σ e τ l N)) η :=
  exists_energy_network_blind c α σ e τ (sum_mul_pow_ne_zero hc hα) q hη (pinkusDensity 2 _ s hs hs') l hΨ hr

end Energy

section Field

variable {ι : Type} [Fintype ι] {K : Type*} [Fintype K] {T : Type*} [NormedAddCommGroup T] [NormedSpace ℝ T]
  (w α σ : K → ℝ) (e : K → EuclideanSpace ℝ ι) (τ : K → T)

/-- **Theorem 4 for noise predictors, without separating a level.** -/
theorem exists_field_network_blind (hA : ∀ j : ℕ, ∑ k, w k * α k ^ j ≠ 0) {J : Type*} [Finite J] (q : J → Query (EuclideanSpace ℝ ι)) {η : ℝ}
    (hη : 0 < η) {𝒩 : Set (EuclideanSpace ℝ ι × T → ℝ)} (h𝒩 : DenseC 1 𝒩) {g : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι} (hg : ContDiff ℝ 1 g)
    (hr : ∀ j, (q j).Regular g) :
    ∃ N ∈ vectorNets 𝒩 ι, ∀ j, (q j).AnswersMatch g (nodeField w α σ e fun k u => N (u, τ k)) η := by
  obtain ⟨β, hβ, hclose⟩ := exists_close_queries q hg hr hη
  have hC : IsCompact (⋃ j, (q j).window) := isCompact_iUnion fun j => (q j).isCompact_window
  set b := ∑ k, w k • e k with hb
  have hgb : ContDiff ℝ 1 fun z => g z + b := hg.add contDiff_const
  obtain ⟨p, hp, hpc, hpd⟩ := exists_vector_net (denseC_polyFun (E := EuclideanSpace ℝ ι) 1) hgb hC (half_pos hβ)
  choose E hE hEp using fun i => exists_smooth_shiftSum_eq (fun k => σ k • e k) hA (hp i)
  have hE' : ContDiff ℝ 1 fun x : EuclideanSpace ℝ ι × T => (WithLp.toLp 2 fun i => E i x.1 : EuclideanSpace ℝ ι) :=
    contDiff_euclidean.2 fun i => (contDiff_infty.mp (hE i) 1).comp contDiff_fst
  have hU : ContDiff ℝ 1 fun z => p z - b := hpc.sub contDiff_const
  have hreal : ∀ z, nodeField w α σ e (fun k u => (WithLp.toLp 2 fun i => E i u : EuclideanSpace ℝ ι)) z = p z - b := fun z => by
    simp only [nodeField, smul_sub, Finset.sum_sub_distrib, ← hb]
    congr 1
    ext i
    rw [← hEp i z]
    simp
  obtain ⟨N, hN, hN1, h⟩ := exists_field_close_of_realisation w α σ e τ h𝒩 hU hC hE' (.of_forall hreal) (half_pos hβ)
  refine ⟨N, hN, hclose _ hN1 fun z hz => ?_⟩
  have h1 : (fun z => p z - b) - g = p - fun z => g z + b := by funext z; simp only [Pi.sub_apply]; abel
  have h2 := hpd z hz
  rw [← h1, fderiv_sub (hU.differentiable one_ne_zero z) (hg.differentiable one_ne_zero z)] at h2
  have h3 : ‖(p z - b) - g z‖ ≤ β / 2 := h2.1
  have h4 : ‖fderiv ℝ (fun z => p z - b) z - fderiv ℝ g z‖ ≤ β / 2 := h2.2
  exact ⟨(norm_sub_le_norm_sub_add_norm_sub _ _ _).trans (by linarith [(h z hz).1, h3]),
    (norm_sub_le_norm_sub_add_norm_sub _ _ _).trans (by linarith [(h z hz).2, h4])⟩

/-- **For one hidden layer, positive weights and `α_k > 0`.** -/
theorem exists_field_network_pos {T : Type} [NormedAddCommGroup T] [NormedSpace ℝ T] [FiniteDimensional ℝ T] (τ : K → T) [Nonempty K]
    (hw : ∀ k, 0 < w k) (hα : ∀ k, 0 < α k) {J : Type*} [Finite J] (q : J → Query (EuclideanSpace ℝ ι)) {η : ℝ} (hη : 0 < η) {s : ℝ → ℝ}
    (hs : ContDiff ℝ 1 s) (hs' : ¬ ∃ p : Polynomial ℝ, ∀ x, s x = p.eval x) {g : EuclideanSpace ℝ ι → EuclideanSpace ℝ ι} (hg : ContDiff ℝ 1 g)
    (hr : ∀ j, (q j).Regular g) :
    ∃ N ∈ vectorNets (shallowNets (EuclideanSpace ℝ ι × T) s) ι, ∀ j, (q j).AnswersMatch g (nodeField w α σ e fun k u => N (u, τ k)) η :=
  exists_field_network_blind w α σ e τ (sum_mul_pow_ne_zero hw hα) q hη (pinkusDensity 1 _ s hs hs') hg hr

end Field

end Lenticulum
