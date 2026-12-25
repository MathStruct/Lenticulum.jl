import Lenticulum.GraphMeans
import Lenticulum.SmallCouplings

/-!
# The means converge for small couplings

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `GraphMeans.lean` and `SmallCouplings.lean`.

* `exists_weights`: weights on the messages for which one step of the scalar model shrinks by a factor below one.
* `step_size`: so does the linear part of one step for the potentials, for all cavity precisions above those of the scalar model.
* `small_means`: for small couplings and all starting potentials, propagation of precisions and potentials together converges to the exact mean.
-/

open Matrix Filter Topology
open scoped ComplexOrder MatrixOrder Matrix.Norms.L2Operator

namespace Lenticulum.SmallMeans

open SeveralLoops LoopWords GraphWords GraphExistence GraphMeans SmallCouplings

/-! ### The scalar model -/

section Scalar

variable {I : Type*} [Fintype I] [DecidableEq I] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I} {σ : I → ℝ} {r : ι → ℝ} {x : I → ℝ}

omit [DecidableEq ι] in
/-- Couplings of size zero can be replaced by positive ones. -/
theorem Dominant.exists_pos (h : Dominant s t σ r x) : ∃ r' : ι → ℝ, (∀ i, 0 < r' i) ∧ (∀ i, r i ≤ r' i) ∧ Dominant s t σ r' x := by
  have h1 : ∀ v, ∀ᶠ e : ℝ in 𝓝[>] 0, ∑ l : ι × Bool, (if start s t l = v then (r l.1 + e) * x (start s t (bar l)) else 0) < σ v * x v := fun v => by
    have hc : Continuous fun e : ℝ => ∑ l : ι × Bool, (if start s t l = v then (r l.1 + e) * x (start s t (bar l)) else 0) := by
      refine continuous_finsetSum _ fun l _ => ?_
      split_ifs <;> fun_prop
    have h2 := (hc.tendsto 0).eventually_lt_const (by simpa using h.dominant v)
    exact h2.filter_mono nhdsWithin_le_nhds
  obtain ⟨e, he, he0⟩ := ((eventually_all.2 h1).and self_mem_nhdsWithin).exists
  have he0 : 0 < e := he0
  exact ⟨fun i => r i + e, fun i => add_pos_of_nonneg_of_pos (h.size i) he0, fun i => le_add_of_nonneg_right he0.le, h.weight, fun i => (add_pos_of_nonneg_of_pos (h.size i) he0).le, he⟩

omit [Fintype I] in
/-- **Weights on the messages** that one step of the scalar model shrinks. -/
theorem exists_weights (h : Dominant s t σ r x) (hr : ∀ i, 0 < r i) {w : ι × Bool → ℝ} (hw : Cavity s t σ r x w) :
    ∃ (g : ι × Bool → ℝ) (q : ℝ), (∀ l, 0 < g l) ∧ 0 ≤ q ∧ q < 1 ∧
      ∀ l, r l.1 / w (bar l) * ∑ l' ∈ Finset.univ.erase (bar l), (if start s t l' = start s t (bar l) then g l' else 0) ≤ q * g l := by
  have hw0 := hw.pos h
  obtain ⟨g, hg⟩ : ∃ g : ι × Bool → ℝ, g = fun l => r l.1 * x (start s t (bar l)) - r l.1 ^ 2 / w (bar l) * x (start s t l) := ⟨_, rfl⟩
  have hg0 : ∀ l, 0 < g l := fun l => by
    have h1 := hw.large (bar l)
    rw [bar_bar] at h1
    change r l.1 * _ < _ at h1
    have e : g l = r l.1 / w (bar l) * (w (bar l) * x (start s t (bar l)) - r l.1 * x (start s t l)) := by
      have := (hw0 (bar l)).ne'
      rw [hg]; field_simp
    rw [e]; exact mul_pos (div_pos (hr _) (hw0 _)) (sub_pos.2 h1)
  have hlt : ∀ l, r l.1 / w (bar l) * ∑ l' ∈ Finset.univ.erase (bar l), (if start s t l' = start s t (bar l) then g l' else 0) < g l := fun l => by
    have h1 := Finset.add_sum_erase Finset.univ (fun l' => if start s t l' = start s t (bar l) then g l' else 0) (Finset.mem_univ (bar l))
    simp only [ite_true] at h1
    have h2 : ∑ l', (if start s t l' = start s t (bar l) then g l' else 0) =
        ∑ l' : ι × Bool, (if start s t l' = start s t (bar l) then r l'.1 * x (start s t (bar l')) else 0) -
          (∑ l' : ι × Bool, (if start s t l' = start s t (bar l) then r l'.1 ^ 2 / w (bar l') else 0)) * x (start s t (bar l)) := by
      rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun l' _ => ?_
      split_ifs with h3
      · rw [hg]; simp only []; rw [h3]
      · ring
    have h3 := h.dominant (start s t (bar l))
    have h4 := hw.eq (bar l)
    have h5 : g (bar l) = r l.1 * x (start s t l) - r l.1 ^ 2 / w l * x (start s t (bar l)) := by rw [hg]; simp only [bar_bar]; rfl
    rw [bar_bar] at h4
    change _ = _ + r l.1 ^ 2 / w l at h4
    have h6 : ∑ l' ∈ Finset.univ.erase (bar l), (if start s t l' = start s t (bar l) then g l' else 0) < w (bar l) * x (start s t (bar l)) - r l.1 * x (start s t l) := by
      have h7 : w (bar l) * x (start s t (bar l)) = σ (start s t (bar l)) * x (start s t (bar l)) -
          (∑ l' : ι × Bool, (if start s t l' = start s t (bar l) then r l'.1 ^ 2 / w (bar l') else 0)) * x (start s t (bar l)) + r l.1 ^ 2 / w l * x (start s t (bar l)) := by
        conv_lhs => rw [h4]
        ring
      rw [h7]; linarith
    have e : g l = r l.1 / w (bar l) * (w (bar l) * x (start s t (bar l)) - r l.1 * x (start s t l)) := by
      have := (hw0 (bar l)).ne'
      rw [hg]; field_simp
    rw [e]; exact mul_lt_mul_of_pos_left h6 (div_pos (hr _) (hw0 _))
  have hnn : ∀ l, 0 ≤ r l.1 / w (bar l) * ∑ l' ∈ Finset.univ.erase (bar l), (if start s t l' = start s t (bar l) then g l' else 0) := fun l =>
    mul_nonneg (div_pos (hr _) (hw0 _)).le (Finset.sum_nonneg fun l' _ => by split_ifs; exacts [(hg0 _).le, le_rfl])
  rcases isEmpty_or_nonempty (ι × Bool) with he | he
  · exact ⟨g, 0, hg0, le_rfl, one_pos, fun l => (he.false l).elim⟩
  · obtain ⟨k, hk⟩ := Finite.exists_max fun l => (r l.1 / w (bar l) * ∑ l' ∈ Finset.univ.erase (bar l), (if start s t l' = start s t (bar l) then g l' else 0)) / g l
    exact ⟨g, _, hg0, div_nonneg (hnn k) (hg0 k).le, (div_lt_one (hg0 k)).2 (hlt k), fun l => (div_le_iff₀ (hg0 l)).1 (hk l)⟩

/-- A sequence that shrinks up to a vanishing error vanishes. -/
theorem tendsto_of_shrink {u e : ℕ → ℝ} {q : ℝ} (h0 : ∀ k, 0 ≤ u k) (hq : 0 ≤ q) (h1 : q < 1) (h : ∀ k, u (k + 1) ≤ q * u k + e k) (he : Tendsto e atTop (𝓝 0)) : Tendsto u atTop (𝓝 0) := by
  refine Metric.tendsto_atTop.2 fun ε hε => ?_
  have h2 : 0 < ε / 2 * (1 - q) := mul_pos (half_pos hε) (sub_pos.2 h1)
  obtain ⟨K, hK⟩ := eventually_atTop.1 (he.eventually_lt_const h2)
  have h3 : ∀ j, u (K + j) ≤ q ^ j * u K + ε / 2 := fun j => by
    induction j with
    | zero => simp only [add_zero, pow_zero, one_mul]; linarith
    | succ j ih =>
      have h4 := h (K + j)
      have h5 := hK (K + j) (Nat.le_add_right _ _)
      have h6 := mul_le_mul_of_nonneg_left ih hq
      rw [← add_assoc, pow_succ']
      nlinarith
  have h7 : Tendsto (fun j => q ^ j * u K) atTop (𝓝 0) := by simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hq h1).mul_const (u K)
  obtain ⟨J, hJ⟩ := eventually_atTop.1 (h7.eventually_lt_const (half_pos hε))
  refine ⟨K + J, fun k hk => ?_⟩
  obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le ((Nat.le_add_right K J).trans hk)
  rw [Real.dist_eq, sub_zero, abs_of_nonneg (h0 _)]
  linarith [h3 j, hJ j (by omega)]

end Scalar

/-! ### The size of the messages -/

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I}

/-- The message that arrives where the step `l` starts. -/
def message (ν : Potentials m s t) : ∀ l : ι × Bool, m (start s t l) → ℂ
  | (i, true) => ν.1 i
  | (i, false) => ν.2 i

/-- Its euclidean norm. -/
noncomputable def mag (ν : Potentials m s t) (l : ι × Bool) : ℝ := ‖WithLp.toLp 2 (message ν l)‖

/-- The largest message, relative to the weights `g`. -/
noncomputable def size (g : ι × Bool → ℝ) (ν : Potentials m s t) : ℝ := ‖fun l => mag ν l / g l‖

omit [Fintype I] [DecidableEq I] [∀ v, DecidableEq (m v)] [Fintype ι] [DecidableEq ι] in
theorem mag_nonneg (ν : Potentials m s t) (l : ι × Bool) : 0 ≤ mag ν l := norm_nonneg _

omit [Fintype I] [DecidableEq I] [∀ v, DecidableEq (m v)] [DecidableEq ι] in
theorem mag_le {g : ι × Bool → ℝ} (hg : ∀ l, 0 < g l) (ν : Potentials m s t) (l : ι × Bool) : mag ν l ≤ size g ν * g l := by
  have h1 := norm_le_pi_norm (fun l => mag ν l / g l) l
  rw [Real.norm_of_nonneg (div_nonneg (mag_nonneg ν l) (hg l).le)] at h1
  exact (div_le_iff₀ (hg l)).1 h1

omit [Fintype I] [DecidableEq I] [∀ v, DecidableEq (m v)] [DecidableEq ι] in
theorem size_le {g : ι × Bool → ℝ} (hg : ∀ l, 0 < g l) {ν : Potentials m s t} {c : ℝ} (hc : 0 ≤ c) (h : ∀ l, mag ν l ≤ c * g l) : size g ν ≤ c := by
  refine (pi_norm_le_iff_of_nonneg hc).2 fun l => ?_
  rw [Real.norm_of_nonneg (div_nonneg (mag_nonneg ν l) (hg l).le)]
  exact (div_le_iff₀ (hg l)).2 (h l)

omit [Fintype I] [DecidableEq I] [∀ v, DecidableEq (m v)] [Fintype ι] [DecidableEq ι] in
theorem mag_add_le (ν κ : Potentials m s t) (l : ι × Bool) : mag (ν + κ) l ≤ mag ν l + mag κ l := by
  obtain ⟨i, b⟩ := l
  cases b <;> exact norm_add_le (WithLp.toLp 2 _) (WithLp.toLp 2 _)

omit [Fintype I] [∀ v, DecidableEq (m v)] in
theorem others_le (ν : Potentials m s t) (l : ι × Bool) :
    ‖WithLp.toLp 2 (loadPot ν (start s t l) - message ν l)‖ ≤ ∑ l' ∈ Finset.univ.erase l, (if start s t l' = start s t l then mag ν l' else 0) := by
  have h1 : ∀ v, loadPot ν v = ∑ l' : ι × Bool, (Pi.single (start s t l') (message ν l') : ∀ v, m v → ℂ) v := fun v => by
    rw [loadPot, Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Fintype.sum_bool]; rfl
  have h2 : loadPot ν (start s t l) - message ν l = ∑ l' ∈ Finset.univ.erase l, (Pi.single (start s t l') (message ν l') : ∀ v, m v → ℂ) (start s t l) := by
    rw [h1, ← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ l), Pi.single_eq_same, add_sub_cancel_left]
  rw [h2, WithLp.toLp_sum]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun l' _ => ?_)
  split_ifs with h3
  · have key : ∀ (u v : I) (huv : u = v) (y : m u → ℂ), ‖WithLp.toLp 2 ((Pi.single u y : ∀ v, m v → ℂ) v)‖ ≤ ‖WithLp.toLp 2 y‖ := fun u v huv y => by subst huv; rw [Pi.single_eq_same]
    exact key _ _ h3 _
  · rw [Pi.single_eq_of_ne (Ne.symm h3)]; simp

variable {S : ∀ v, Matrix (m v) (m v) ℂ} {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {σ : I → ℝ} {r : ι → ℝ} {x : I → ℝ} {w : ι × Bool → ℝ}

omit [Fintype I] [DecidableEq ι] in
/-- One step for one message: the transport of the scalar model times all the others that arrive where it comes from. -/
theorem step_mag (h : Dominant s t σ r x) (hw : Cavity s t σ r x w) (hS : ∀ v, ((σ v : ℂ) • 1 : Matrix (m v) (m v) ℂ) ≤ S v) (hR : ∀ i, ‖R i‖ ≤ r i)
    {y : Messages m s t} (h0 : 0 ≤ y) (hy : y ≤ scalarMessages m s t r w) (δ : Potentials m s t) (l : ι × Bool) :
    mag (nextPot S R 0 y δ) l ≤ r l.1 / w (bar l) * ‖WithLp.toLp 2 (loadPot δ (start s t (bar l)) - message δ (bar l))‖ := by
  have hw0 := hw.pos h
  have hc := cavity_pos h0 (belief_pos (upper_scalar h hw hS hR).pos hy)
  obtain ⟨i, b⟩ := l
  have key : ∀ {u v : I} {X : Matrix (m v) (m v) ℂ} {A : Matrix (m u) (m v) ℂ} {c : ℝ}, X.PosDef → 0 < c → (c : ℂ) • 1 ≤ X → ‖A‖ ≤ r i → ∀ z : m v → ℂ,
      ‖WithLp.toLp 2 (-((A * X⁻¹) *ᵥ ((0 : ∀ v, m v → ℂ) v + z)))‖ ≤ r i / c * ‖WithLp.toLp 2 z‖ := fun {u v X A c} hX hc hXc hA z => by
    rw [Pi.zero_apply, zero_add, WithLp.toLp_neg, norm_neg, ← mulVec_mulVec]
    refine (l2_opNorm_mulVec _ _).trans ?_
    refine (mul_le_mul hA (inv_mulVec_le hX hc (le_iff.1 hXc) z) (norm_nonneg _) (h.size i)).trans (le_of_eq ?_)
    ring
  cases b
  · exact key (hc i).1 (hw0 (i, true)) ((scalar_le hw hS i).1.trans (cavity_anti hy i).1) ((l2_opNorm_conjTranspose (R i)).le.trans (hR i)) _
  · exact key (hc i).2 (hw0 (i, false)) ((scalar_le hw hS i).2.trans (cavity_anti hy i).2) (hR i) _

omit [Fintype I] in
/-- **One step shrinks the potentials**, for all messages below those of the scalar model. -/
theorem step_size (h : Dominant s t σ r x) (hw : Cavity s t σ r x w) (hS : ∀ v, ((σ v : ℂ) • 1 : Matrix (m v) (m v) ℂ) ≤ S v) (hR : ∀ i, ‖R i‖ ≤ r i) {g : ι × Bool → ℝ} {q : ℝ} (hg : ∀ l, 0 < g l)
    (hq : 0 ≤ q) (hgq : ∀ l, r l.1 / w (bar l) * ∑ l' ∈ Finset.univ.erase (bar l), (if start s t l' = start s t (bar l) then g l' else 0) ≤ q * g l)
    {y : Messages m s t} (h0 : 0 ≤ y) (hy : y ≤ scalarMessages m s t r w) (δ : Potentials m s t) : size g (nextPot S R 0 y δ) ≤ q * size g δ := by
  have hw0 := hw.pos h
  have hsz : 0 ≤ size g δ := norm_nonneg _
  have h1 : ∀ l, ‖WithLp.toLp 2 (loadPot δ (start s t l) - message δ l)‖ ≤ size g δ * ∑ l' ∈ Finset.univ.erase l, (if start s t l' = start s t l then g l' else 0) := fun l => by
    refine (others_le δ l).trans ?_
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun l' _ => ?_
    split_ifs
    · exact mag_le hg δ l'
    · rw [mul_zero]
  have h2 := step_mag h hw hS hR h0 hy δ
  refine size_le hg (mul_nonneg hq hsz) fun l => (h2 l).trans ?_
  calc _ ≤ r l.1 / w (bar l) * (size g δ * ∑ l' ∈ Finset.univ.erase (bar l), (if start s t l' = start s t (bar l) then g l' else 0)) :=
        mul_le_mul_of_nonneg_left (h1 _) (div_nonneg (h.size _) (hw0 _).le)
    _ = size g δ * (r l.1 / w (bar l) * ∑ l' ∈ Finset.univ.erase (bar l), (if start s t l' = start s t (bar l) then g l' else 0)) := by ring
    _ ≤ size g δ * (q * g l) := mul_le_mul_of_nonneg_left (hgq l) hsz
    _ = _ := by ring

omit [Fintype I] [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] [DecidableEq ι] in
theorem loadPot_add (ν κ : Potentials m s t) (v : I) : loadPot (ν + κ) v = loadPot ν v + loadPot κ v := by
  simp only [loadPot, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Prod.fst_add, Prod.snd_add, Pi.add_apply, Pi.add_apply, Pi.single_add, Pi.single_add, Pi.add_apply, Pi.add_apply]; abel

omit [Fintype I] [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] [DecidableEq ι] in
theorem loadPot_smul (c : ℂ) (ν : Potentials m s t) (v : I) : loadPot (c • ν) v = c • loadPot ν v := by
  simp only [loadPot, Finset.smul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Prod.smul_fst, Prod.smul_snd, Pi.smul_apply, Pi.smul_apply, Pi.single_smul, Pi.single_smul, Pi.smul_apply, Pi.smul_apply, smul_add]

omit [Fintype I] [DecidableEq ι] in
/-- One step is affine in the messages for the potentials. -/
theorem nextPot_add (h : ∀ v, m v → ℂ) (y : Messages m s t) (ν κ : Potentials m s t) : nextPot S R h y (ν + κ) = nextPot S R h y ν + nextPot S R 0 y κ := by
  refine Prod.ext (funext fun i => ?_) (funext fun i => ?_)
  · simp only [nextPot, loadPot_add, Prod.fst_add, Prod.snd_add, Pi.add_apply, Pi.zero_apply, zero_add, ← neg_add, ← mulVec_add]
    congr 2; abel
  · simp only [nextPot, loadPot_add, Prod.fst_add, Prod.snd_add, Pi.add_apply, Pi.zero_apply, zero_add, ← neg_add, ← mulVec_add]
    congr 2; abel

/-- The linear part of a step. -/
noncomputable def linearStep (S : ∀ v, Matrix (m v) (m v) ℂ) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (y : Messages m s t) : Potentials m s t →ₗ[ℂ] Potentials m s t where
  toFun := nextPot S R 0 y
  map_add' := nextPot_add 0 y
  map_smul' c ν := by
    refine Prod.ext (funext fun i => ?_) (funext fun i => ?_)
    · simp only [nextPot, loadPot_smul, Prod.smul_fst, Prod.smul_snd, Pi.smul_apply, Pi.zero_apply, zero_add, ← smul_sub, mulVec_smul, ← smul_neg, RingHom.id_apply]
    · simp only [nextPot, loadPot_smul, Prod.smul_fst, Prod.smul_snd, Pi.smul_apply, Pi.zero_apply, zero_add, ← smul_sub, mulVec_smul, ← smul_neg, RingHom.id_apply]

omit [Fintype I] [DecidableEq I] [∀ v, DecidableEq (m v)] [DecidableEq ι] in
theorem eq_zero_of_size {g : ι × Bool → ℝ} (hg : ∀ l, 0 < g l) {ν : Potentials m s t} (h : size g ν ≤ 0) : ν = 0 := by
  have h1 : ∀ l, message ν l = 0 := fun l => by
    have h2 : mag ν l ≤ 0 := (mag_le hg ν l).trans (mul_nonpos_of_nonpos_of_nonneg h (hg l).le)
    have h3 := norm_le_zero_iff.1 h2
    exact (WithLp.toLp_eq_zero 2).1 h3
  exact Prod.ext (funext fun i => h1 (i, true)) (funext fun i => h1 (i, false))

omit [Fintype I] [DecidableEq ι] in
/-- The potentials have a fixed point, for every `h`. -/
theorem exists_pot {g : ι × Bool → ℝ} {q : ℝ} (hg : ∀ l, 0 < g l) (hq1 : q < 1) {y : Messages m s t} (hstep : ∀ δ, size g (nextPot S R 0 y δ) ≤ q * size g δ) (h : ∀ v, m v → ℂ) :
    ∃ ν, nextPot S R h y ν = ν := by
  have hinj : Function.Injective (LinearMap.id - linearStep S R y : Potentials m s t →ₗ[ℂ] Potentials m s t) := by
    refine (injective_iff_map_eq_zero _).2 fun δ hδ => ?_
    have h1 : nextPot S R 0 y δ = δ := (sub_eq_zero.1 hδ).symm
    have h2 := hstep δ
    rw [h1] at h2
    have h3 : 0 ≤ size g δ := norm_nonneg _
    exact eq_zero_of_size hg (by nlinarith)
  obtain ⟨ν, hν⟩ := LinearMap.injective_iff_surjective.1 hinj (nextPot S R h y 0)
  refine ⟨ν, ?_⟩
  have h1 := nextPot_add (S := S) (R := R) h y 0 ν
  rw [zero_add] at h1
  rw [h1, ← hν]
  exact sub_add_cancel ν _

/-! ### Convergence -/

omit [Fintype I] [∀ v, DecidableEq (m v)] [DecidableEq ι] [∀ v, Fintype (m v)] in
theorem continuous_loadPot (v : I) : Continuous fun ν : Potentials m s t => loadPot ν v := by
  refine continuous_finsetSum _ fun i _ => Continuous.add ?_ ?_
  · by_cases h : v = s i
    · subst h; simp only [Pi.single_eq_same]; fun_prop
    · simp only [Pi.single_eq_of_ne h]; fun_prop
  · by_cases h : v = t i
    · subst h; simp only [Pi.single_eq_same]; fun_prop
    · simp only [Pi.single_eq_of_ne h]; fun_prop

omit [Fintype I] [∀ v, DecidableEq (m v)] [DecidableEq ι] [∀ v, Fintype (m v)] in
theorem continuous_atStart (i : ι) : Continuous fun y : Messages m s t => atStart S y i := by
  unfold atStart; exact (continuous_const.sub (continuous_load (s i))).add (by fun_prop)

omit [Fintype I] [∀ v, DecidableEq (m v)] [DecidableEq ι] [∀ v, Fintype (m v)] in
theorem continuous_atEnd (i : ι) : Continuous fun y : Messages m s t => atEnd S y i := by
  unfold atEnd; exact (continuous_const.sub (continuous_load (t i))).add (by fun_prop)

omit [Fintype I] [∀ v, DecidableEq (m v)] [DecidableEq ι] [DecidableEq I] in
theorem tendsto_size {g : ι × Bool → ℝ} {f : ℕ → Potentials m s t} (hf : Tendsto f atTop (𝓝 0)) : Tendsto (fun k => size g (f k)) atTop (𝓝 0) := by
  have h1 : ∀ l, Tendsto (fun k => mag (f k) l / g l) atTop (𝓝 0) := fun l => by
    have h2 : Tendsto (fun k => message (f k) l) atTop (𝓝 0) := by
      obtain ⟨i, b⟩ := l
      cases b
      · exact (((continuous_apply i).comp continuous_snd).tendsto 0).comp hf
      · exact (((continuous_apply i).comp continuous_fst).tendsto 0).comp hf
    have h3 : Tendsto (fun k => mag (f k) l) atTop (𝓝 0) := by
      have h4 := (((PiLp.continuous_toLp 2 _).norm).tendsto (0 : m (start s t l) → ℂ)).comp h2
      have h5 : ‖WithLp.toLp 2 (0 : m (start s t l) → ℂ)‖ = 0 := by simp
      rw [h5] at h4
      exact h4
    simpa using h3.div_const (g l)
  have h5 := (tendsto_pi_nhds.2 h1).norm
  rw [show (fun _ : ι × Bool => (0 : ℝ)) = 0 from rfl, norm_zero] at h5
  exact h5

omit [Fintype I] [∀ v, DecidableEq (m v)] [DecidableEq ι] [DecidableEq I] in
theorem tendsto_of_size {g : ι × Bool → ℝ} (hg : ∀ l, 0 < g l) {f : ℕ → Potentials m s t} (hf : Tendsto (fun k => size g (f k)) atTop (𝓝 0)) : Tendsto f atTop (𝓝 0) := by
  have h1 : ∀ l, Tendsto (fun k => message (f k) l) atTop (𝓝 0) := fun l => by
    refine tendsto_pi_nhds.2 fun a => squeeze_zero_norm (fun k => (PiLp.norm_apply_le (WithLp.toLp 2 (message (f k) l)) a).trans (mag_le hg (f k) l)) ?_
    simpa using hf.mul_const (g l)
  exact (tendsto_pi_nhds.2 fun i => h1 (i, true)).prodMk_nhds (tendsto_pi_nhds.2 fun i => h1 (i, false))

/-- Belief propagation for the precisions and the potentials together. -/
noncomputable def both (S : ∀ v, Matrix (m v) (m v) ℂ) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (h : ∀ v, m v → ℂ) (z : Messages m s t × Potentials m s t) : Messages m s t × Potentials m s t :=
  (next S R z.1, nextPot S R h z.1 z.2)

/-- **For small couplings the means converge to the exact means**, for every potential `h` and every start `ν₀` of its messages, while the messages for the precisions start at zero. -/
theorem small_means (hD : Dominant s t σ r x) (hS : ∀ v, ((σ v : ℂ) • 1 : Matrix (m v) (m v) ℂ) ≤ S v) (hR : ∀ i, ‖R i‖ ≤ r i) :
    IsUnit (whole s t S R).det ∧ ∀ (h : ∀ v, m v → ℂ) (ν₀ : Potentials m s t) (v : I),
      Tendsto (fun k => mean S h ((both S R h)^[k] (0, ν₀)).1 ((both S R h)^[k] (0, ν₀)).2 v) atTop (𝓝 fun i => ((whole s t S R)⁻¹ *ᵥ fun z => h z.1 z.2) ⟨v, i⟩) := by
  obtain ⟨r', hr', hrr, hD⟩ := Dominant.exists_pos hD
  have hR : ∀ i, ‖R i‖ ≤ r' i := fun i => (hR i).trans (hrr i)
  obtain ⟨w, hw⟩ := exists_cavity hD
  obtain ⟨g, q, hg, hq0, hq1, hgq⟩ := exists_weights hD hr' hw
  have hU := upper_scalar hD hw hS hR
  obtain ⟨z, h1, h2, h3, h4, h5⟩ := messages_converge hU
  have hstep : ∀ {y : Messages m s t}, 0 ≤ y → y ≤ scalarMessages m s t r' w → ∀ δ, size g (nextPot S R 0 y δ) ≤ q * size g δ := fun h0 hy δ => step_size hD hw hS hR hg hq0 hgq h0 hy δ
  have hfix := exists_pot hg hq1 (hstep h3 (h5 _ hU))
  have hexact : ∀ h ν, nextPot S R h z ν = ν → (whole s t S R *ᵥ fun a => mean S h z ν a.1 a.2) = fun a => h a.1 a.2 := fun h ν hν => exact_means h2 h3 h4 hν
  have hunit : IsUnit (whole s t S R).det := by
    have hsurj : Function.Surjective (whole s t S R).mulVec := fun b => by
      obtain ⟨ν, hν⟩ := hfix fun v i => b ⟨v, i⟩
      exact ⟨_, hexact (fun v i => b ⟨v, i⟩) ν hν⟩
    obtain ⟨X, hX⟩ := mulVec_surjective_iff_exists_right_inverse.1 hsurj
    exact isUnit_det_of_right_inverse hX
  refine ⟨hunit, fun h ν₀ v => ?_⟩
  obtain ⟨ν, hν⟩ := hfix h
  have hz : ∀ k, ((both S R h)^[k] (0, ν₀)).1 = (next S R)^[k] 0 := fun k => by
    induction k with
    | zero => rfl
    | succ k ih => rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ← ih]; rfl
  obtain ⟨n, hn⟩ : ∃ n : ℕ → Potentials m s t, n = fun k => ((both S R h)^[k] (0, ν₀)).2 := ⟨_, rfl⟩
  have hns : ∀ k, n (k + 1) = nextPot S R h ((next S R)^[k] 0) (n k) := fun k => by rw [hn, ← hz]; simp only []; rw [Function.iterate_succ_apply']; rfl
  -- the error of the moving precisions
  have herr : Tendsto (fun k => nextPot S R h ((next S R)^[k] 0) ν - ν) atTop (𝓝 0) := by
    have hc : Tendsto (fun k => nextPot S R h ((next S R)^[k] 0) ν) atTop (𝓝 (nextPot S R h z ν)) := by
      refine Tendsto.prodMk_nhds (tendsto_pi_nhds.2 fun i => ?_) (tendsto_pi_nhds.2 fun i => ?_)
      · have h6 := ((inv_continuousAt (cavity_pos h3 h4 i).2).tendsto.comp ((continuous_atEnd (S := S) i).tendsto z)).comp h1
        have h7 : Continuous fun X : Matrix (m (t i)) (m (t i)) ℂ => -((R i * X) *ᵥ (h (t i) + (loadPot ν (t i) - ν.2 i))) := by fun_prop
        exact (h7.tendsto _).comp h6
      · have h6 := ((inv_continuousAt (cavity_pos h3 h4 i).1).tendsto.comp ((continuous_atStart (S := S) i).tendsto z)).comp h1
        have h7 : Continuous fun X : Matrix (m (s i)) (m (s i)) ℂ => -(((R i)ᴴ * X) *ᵥ (h (s i) + (loadPot ν (s i) - ν.1 i))) := by fun_prop
        exact (h7.tendsto _).comp h6
    rw [hν] at hc
    simpa using hc.sub_const ν
  have hsize : Tendsto (fun k => size g (n k - ν)) atTop (𝓝 0) := by
    refine tendsto_of_shrink (fun k => norm_nonneg _) hq0 hq1 (fun k => ?_) (tendsto_size (g := g) herr)
    have e : n (k + 1) - ν = nextPot S R 0 ((next S R)^[k] 0) (n k - ν) + (nextPot S R h ((next S R)^[k] 0) ν - ν) := by
      have h6 := nextPot_add (S := S) (R := R) h ((next S R)^[k] 0) ν (n k - ν)
      rw [add_sub_cancel] at h6
      rw [hns, h6]; abel
    have hb := iterate_bounds hU k
    refine size_le hg (add_nonneg (mul_nonneg hq0 (norm_nonneg _)) (norm_nonneg _)) fun l => ?_
    rw [e, add_mul]
    refine (mag_add_le _ _ l).trans (add_le_add ((mag_le hg _ l).trans ?_) (mag_le hg _ l))
    exact mul_le_mul_of_nonneg_right (hstep hb.1 hb.2.2 _) (hg l).le
  have hnν : Tendsto n atTop (𝓝 ν) := by simpa using (tendsto_of_size hg hsize).add_const ν
  have hμ : (fun a : Σ v, m v => mean S h z ν a.1 a.2) = (whole s t S R)⁻¹ *ᵥ fun a => h a.1 a.2 := by
    rw [← hexact h ν hν, mulVec_mulVec, nonsing_inv_mul _ hunit, one_mulVec]
  have hlim : (fun i => ((whole s t S R)⁻¹ *ᵥ fun a => h a.1 a.2) ⟨v, i⟩) = mean S h z ν v := by rw [← hμ]
  rw [hlim]
  have h6 : Tendsto (fun k => (S v - load ((next S R)^[k] 0) v)⁻¹) atTop (𝓝 (S v - load z v)⁻¹) :=
    ((inv_continuousAt (h4 v)).tendsto.comp ((continuous_const.sub (continuous_load v)).tendsto z)).comp h1
  have h7 : Tendsto (fun k => h v + loadPot (n k) v) atTop (𝓝 (h v + loadPot ν v)) := (((continuous_loadPot v).tendsto ν).comp hnν).const_add _
  have h8 : Continuous fun a : Matrix (m v) (m v) ℂ × (m v → ℂ) => a.1 *ᵥ a.2 := by fun_prop
  refine ((h8.tendsto _).comp (h6.prodMk_nhds h7)).congr fun k => ?_
  rw [hz, hn]; rfl

end Lenticulum.SmallMeans
