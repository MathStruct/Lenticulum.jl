import Lenticulum.RandomWalks
import Lenticulum.NoMargin

/-!
# Gaussian belief propagation as the limit of random covers

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `RandomWalks.lean`. For each edge of the graph an independent uniform permutation of `N + 1` copies. `share P` is the share of the choices with
the property `P`, that is, its probability.

* `random_few_low`, `random_cut_margin`: for a model with a margin.
* `random_few_small`, `random_cut`: for every model with a fixed point.
* `random_bounded`: the full covariances of random covers are close to those of the largest fixed point, except for those covers whose covariances are not bounded in the mean, and a share that tends to zero.
-/

open Matrix Filter Topology
open scoped ComplexOrder Kronecker

namespace Lenticulum.RandomCovers

open SeveralLoops LoopWords GraphWords CoverLimit CoverSpectrum NoMargin RandomWalks

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I}
  {S : ∀ v, Matrix (m v) (m v) ℂ} {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {V : ∀ i, Matrix (m (t i)) (m (t i)) ℂ} {V' : ∀ i, Matrix (m (s i)) (m (s i)) ℂ} {B : ∀ v, Matrix (m v) (m v) ℂ} {δ : ℝ}

/-- **With a margin `δ`, random covers have few eigenvalues below `c < δ`**: the share of the covers that have more than `η` per copy tends to zero. -/
theorem random_few_low (hS : ∀ v, (S v).IsHermitian) (h : ∃ V V' B, GraphFixed (fun v => S v - (δ : ℂ) • 1) s t R V V' B) {c : ℝ} (hc : c < δ) {η : ℝ} (hη : 0 < η) :
    Tendsto (fun N => share fun σ : ι → Equiv.Perm (Fin (N + 1)) => ¬ (Fintype.card (Fin (N + 1)) : ℝ)⁻¹ * low (joint_hermitian (s := s) (t := t) (R := R) hS (mats σ)) c ≤ η) atTop (𝓝 0) :=
  typical (P := fun N σ => (Fintype.card (Fin (N + 1)) : ℝ)⁻¹ * low (joint_hermitian (s := s) (t := t) (R := R) hS (mats σ)) c ≤ η) fun k σ hv =>
    ((graph_few_low (p := fun a => Fin (k a + 1)) (U := fun a => mats (σ a)) hS h (fun a => mats_unitary (σ a)) hv hc).eventually (gt_mem_nhds hη)).mono fun _ h => h.le

/-- **With a margin `δ`, the covariances of random covers without the eigenvalues below `c`**, where `0 < c < δ`, are close to those of the fixed point with summable squares, the largest one: the share of the covers where they are further away than `η` tends to zero. -/
theorem random_cut_margin (hS : ∀ v, (S v).IsHermitian) (h : ∃ V V' B, GraphFixed (fun v => S v - (δ : ℂ) • 1) s t R V V' B) {c : ℝ} (hc0 : 0 < c) (hc : c < δ) (hf : GraphFixed S s t R V V' B)
    (hq : Squares (steps s t R V V' B)) {η : ℝ} (hη : 0 < η) (v : I) (i j : m v) :
    Tendsto (fun N => share fun σ : ι → Equiv.Perm (Fin (N + 1)) => ¬ ‖average (cut (joint_hermitian (s := s) (t := t) (R := R) hS (mats σ)) c) ⟨v, i⟩ ⟨v, j⟩ - (B v)⁻¹ i j‖ ≤ η) atTop (𝓝 0) :=
  typical (P := fun N σ => ‖average (cut (joint_hermitian (s := s) (t := t) (R := R) hS (mats σ)) c) ⟨v, i⟩ ⟨v, j⟩ - (B v)⁻¹ i j‖ ≤ η) fun k σ hv => by
    filter_upwards [(graph_cut_limit (p := fun a => Fin (k a + 1)) (U := fun a => mats (σ a)) hS h (fun a => mats_unitary (σ a)) hv hc0 hc hf hq v i j).eventually (Metric.ball_mem_nhds _ hη)] with a ha
    change dist _ _ < _ at ha
    rw [dist_eq_norm] at ha
    exact ha.le

/-- **Random covers have few small eigenvalues**, for every model with a fixed point. -/
theorem random_few_small (hf : GraphFixed S s t R V V' B) {η : ℝ} (hη : 0 < η) : ∃ c : ℝ, 0 < c ∧
    Tendsto (fun N => share fun σ : ι → Equiv.Perm (Fin (N + 1)) => ¬ (Fintype.card (Fin (N + 1)) : ℝ)⁻¹ * low (joint_hermitian (s := s) (t := t) (R := R) (diagonal_hermitian hf) (mats σ)) c ≤ η) atTop (𝓝 0) := by
  obtain ⟨c, hc, h⟩ := graph_few_small hf hη
  exact ⟨c, hc, typical (P := fun N σ => (Fintype.card (Fin (N + 1)) : ℝ)⁻¹ * low (joint_hermitian (s := s) (t := t) (R := R) (diagonal_hermitian hf) (mats σ)) c ≤ η) fun k σ hv =>
    h (p := fun a => Fin (k a + 1)) (U := fun a => mats (σ a)) (fun a => mats_unitary (σ a)) hv⟩

/-- **Random covers without their small eigenvalues**, for every model with a fixed point: for small `c`, the share of the covers where the covariances without the eigenvalues below `c` are further than `η` from those of the largest
fixed point tends to zero. -/
theorem random_cut (hf : GraphFixed S s t R V V' B) (hl : Largest S s t R B) {η : ℝ} (hη : 0 < η) : ∃ c₀ : ℝ, 0 < c₀ ∧ ∀ c, 0 < c → c ≤ c₀ → ∀ (v : I) (i j : m v),
    Tendsto (fun N => share fun σ : ι → Equiv.Perm (Fin (N + 1)) => ¬ ‖average (cut (joint_hermitian (s := s) (t := t) (R := R) (diagonal_hermitian hf) (mats σ)) c) ⟨v, i⟩ ⟨v, j⟩ - (B v)⁻¹ i j‖ ≤ η) atTop (𝓝 0) := by
  obtain ⟨c₀, hc₀, h⟩ := graph_cut_tendsto hf hl hη
  exact ⟨c₀, hc₀, fun c hc hcc v i j =>
    typical (P := fun N σ => ‖average (cut (joint_hermitian (s := s) (t := t) (R := R) (diagonal_hermitian hf) (mats σ)) c) ⟨v, i⟩ ⟨v, j⟩ - (B v)⁻¹ i j‖ ≤ η) fun k σ hv =>
      h c hc hcc (p := fun a => Fin (k a + 1)) (U := fun a => mats (σ a)) (fun a => mats_unitary (σ a)) hv v i j⟩

/-- The exact covariances exist, and their squares sum to at most `C` per copy. -/
def Bounded (S : ∀ v, Matrix (m v) (m v) ℂ) (s t : ι → I) (R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ) (C : ℝ) {N : ℕ} (σ : ι → Equiv.Perm (Fin (N + 1))) : Prop :=
  IsUnit (joint S s t R (mats σ)).det ∧ ∑ x, ∑ y, ‖(joint S s t R (mats σ))⁻¹ x y‖ ^ 2 ≤ C * Fintype.card (Fin (N + 1))

/-- **The full covariances of random covers**, for every model with a fixed point: the share of the covers whose covariances are bounded by `C` in the mean, but further than `η` from those of the largest fixed point, tends to zero. -/
theorem random_bounded (hf : GraphFixed S s t R V V' B) (hl : Largest S s t R B) (C : ℝ) {η : ℝ} (hη : 0 < η) (v : I) (i j : m v) :
    Tendsto (fun N => share fun σ : ι → Equiv.Perm (Fin (N + 1)) => Bounded S s t R C σ ∧ η < ‖average (joint S s t R (mats σ))⁻¹ ⟨v, i⟩ ⟨v, j⟩ - (B v)⁻¹ i j‖) atTop (𝓝 0) := by
  have key := typical (P := fun N σ => Bounded S s t R C σ → ‖average (joint S s t R (mats σ))⁻¹ ⟨v, i⟩ ⟨v, j⟩ - (B v)⁻¹ i j‖ ≤ η) fun k σ hv => by
    by_contra hc
    obtain ⟨f, hf1, hf2⟩ := extraction_of_frequently_atTop (not_eventually.1 hc)
    have h1 : ∀ a, Bounded S s t R C (σ (f a)) := fun a => by by_contra h; exact hf2 a fun h' => absurd h' h
    have h2 := graph_limit_largest (p := fun a => Fin (k (f a) + 1)) (U := fun a => mats (σ (f a))) hf hl (fun a => mats_unitary (σ (f a))) (fun w hw h0 => (hv w hw h0).comp hf1.tendsto_atTop)
      (Eventually.of_forall h1) v i j
    obtain ⟨a, ha⟩ := (h2.eventually (Metric.ball_mem_nhds _ hη)).exists
    change dist _ _ < _ at ha
    rw [dist_eq_norm] at ha
    exact hf2 a fun _ => ha.le
  refine key.congr fun N => congrArg share (funext fun σ => propext ?_)
  rw [Classical.not_imp, not_le]

end Lenticulum.RandomCovers
