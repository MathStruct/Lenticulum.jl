import Lenticulum.Margin
import Mathlib.Analysis.Matrix.Spectrum

/-!
# Few small eigenvalues on covers

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `CoverLimit.lean` and `Margin.lean`. A model with a margin `δ`, and covers whose word traces vanish. Nothing else is assumed of the covers.

* `few_low`, `graph_few_low`: for `t < δ`, the number of eigenvalues of the joint precision below `t`, divided by the number of copies, tends to zero.
* `cut_limit`, `graph_cut_limit`: the covariances without the eigenvalues below `t`, for `0 < t < δ`, tend to the covariances of belief propagation.
* `low_limit`, `graph_low_limit`: the full covariances have this limit if the sum of `1 / |λ|` over the eigenvalues below `t`, divided by the number of copies, tends to zero.
* `graph_gap_limit`: that is so if these eigenvalues stay further from zero than their share.
-/

open Matrix Filter Topology
open scoped ComplexOrder Kronecker

namespace Lenticulum.CoverSpectrum

open SeveralLoops LoopWords GraphWords CoverLimit

/-! ### One Hermitian matrix -/

section One

variable {q : Type*} [Fintype q] [DecidableEq q] {A : Matrix q q ℂ}

/-- The eigenvectors as the columns of a matrix. -/
noncomputable def vecs (hA : A.IsHermitian) : Matrix q q ℂ := (hA.eigenvectorUnitary : Matrix q q ℂ)

theorem vecs_left (hA : A.IsHermitian) : (vecs hA)ᴴ * vecs hA = 1 := mem_unitaryGroup_iff'.1 hA.eigenvectorUnitary.2

theorem vecs_right (hA : A.IsHermitian) : vecs hA * (vecs hA)ᴴ = 1 := mem_unitaryGroup_iff.1 hA.eigenvectorUnitary.2

/-- A function of a Hermitian matrix, through its eigenvalues. -/
noncomputable def apply (hA : A.IsHermitian) (f : ℝ → ℝ) : Matrix q q ℂ := vecs hA * diagonal (fun i => ((f (hA.eigenvalues i) : ℝ) : ℂ)) * (vecs hA)ᴴ

theorem apply_id (hA : A.IsHermitian) : apply hA (fun x => x) = A := by
  conv_rhs => rw [hA.spectral_theorem, Unitary.conjStarAlgAut_apply]
  rfl

theorem apply_one (hA : A.IsHermitian) : apply hA (fun _ => 1) = 1 := by simp [apply, vecs_right]

theorem apply_mul (hA : A.IsHermitian) (f g : ℝ → ℝ) : apply hA f * apply hA g = apply hA fun x => f x * g x := by
  have e : vecs hA * diagonal (fun i => ((f (hA.eigenvalues i) : ℝ) : ℂ)) * (vecs hA)ᴴ * (vecs hA * diagonal (fun i => ((g (hA.eigenvalues i) : ℝ) : ℂ)) * (vecs hA)ᴴ) =
      vecs hA * (diagonal (fun i => ((f (hA.eigenvalues i) : ℝ) : ℂ)) * ((vecs hA)ᴴ * vecs hA) * diagonal (fun i => ((g (hA.eigenvalues i) : ℝ) : ℂ))) * (vecs hA)ᴴ := by simp only [Matrix.mul_assoc]
  rw [apply, apply, e, vecs_left, Matrix.mul_one, diagonal_mul_diagonal, apply]
  simp only [Complex.ofReal_mul]

theorem apply_add (hA : A.IsHermitian) (f g : ℝ → ℝ) : apply hA f + apply hA g = apply hA fun x => f x + g x := by
  rw [apply, apply, apply, ← Matrix.add_mul, ← Matrix.mul_add, diagonal_add]
  simp only [Complex.ofReal_add]

theorem apply_congr (hA : A.IsHermitian) {f g : ℝ → ℝ} (h : ∀ i, f (hA.eigenvalues i) = g (hA.eigenvalues i)) : apply hA f = apply hA g := by rw [apply, apply]; simp only [h]

theorem sq_unitary {k : Type*} [Fintype k] {W : Matrix q q ℂ} (hW : Wᴴ * W = 1) (M : Matrix q k ℂ) : CoverLimit.sq (W * M) = CoverLimit.sq M := by
  have h1 : ((CoverLimit.sq (W * M) : ℝ) : ℂ) = ((CoverLimit.sq M : ℝ) : ℂ) := by
    rw [sq_eq_trace, sq_eq_trace, conjTranspose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc Wᴴ, hW, Matrix.one_mul]
  exact_mod_cast h1

theorem sq_apply (hA : A.IsHermitian) (f : ℝ → ℝ) : CoverLimit.sq (apply hA f) = ∑ i, f (hA.eigenvalues i) ^ 2 := by
  have h1 : ((CoverLimit.sq (apply hA f) : ℝ) : ℂ) = ((∑ i, f (hA.eigenvalues i) ^ 2 : ℝ) : ℂ) := by
    have h2 : (apply hA f)ᴴ = apply hA f := by
      rw [apply, conjTranspose_mul, conjTranspose_mul, conjTranspose_conjTranspose, diagonal_conjTranspose, Matrix.mul_assoc]
      congr 3
    rw [sq_eq_trace, h2, apply_mul, apply, trace_mul_comm, ← Matrix.mul_assoc, vecs_left, Matrix.one_mul, trace_diagonal]
    push_cast
    exact Finset.sum_congr rfl fun i _ => by ring
  exact_mod_cast h1

/-- The number of eigenvalues below `t`. -/
noncomputable def low (hA : A.IsHermitian) (t : ℝ) : ℝ := ∑ i, if hA.eigenvalues i < t then 1 else 0

theorem low_nonneg (hA : A.IsHermitian) (t : ℝ) : 0 ≤ low hA t := Finset.sum_nonneg fun _ _ => by split_ifs <;> norm_num

theorem low_mono (hA : A.IsHermitian) {t u : ℝ} (h : t ≤ u) : low hA t ≤ low hA u := by
  refine Finset.sum_le_sum fun i _ => ?_
  by_cases h1 : hA.eigenvalues i < t
  · rw [ite_eq_left h1, ite_eq_left (h1.trans_le h)]
  · rw [ite_eq_right h1]; split_ifs <;> norm_num

theorem low_le_card (hA : A.IsHermitian) (t : ℝ) : low hA t ≤ Fintype.card q := by
  refine (Finset.sum_le_sum (g := fun _ => (1 : ℝ)) fun i _ => ?_).trans (le_of_eq (by simp))
  split_ifs <;> norm_num

/-- Few eigenvalues are far below zero. -/
theorem low_le_sq (hA : A.IsHermitian) {a : ℝ} (ha : 0 < a) : low hA (-a) ≤ CoverLimit.sq A / a ^ 2 := by
  rw [le_div_iff₀ (by positivity), low, Finset.sum_mul]
  conv_rhs => rw [← apply_id hA, sq_apply]
  refine Finset.sum_le_sum fun i _ => ?_
  split_ifs with h
  · nlinarith
  · rw [zero_mul]; positivity

/-- **An approximate inverse of `A - t` leaves few eigenvalues near `t`.** -/
theorem low_step (hA : A.IsHermitian) {t u v h : ℝ} (hu : t - h ≤ u) (hv : v ≤ t + h) (X : Matrix q q ℂ) : low hA v - low hA u ≤ 2 * (h ^ 2 * CoverLimit.sq X + CoverLimit.sq ((A - (t : ℂ) • 1) * X - 1)) := by
  obtain ⟨Y, hY⟩ : ∃ Y, Y = (vecs hA)ᴴ * X := ⟨_, rfl⟩
  obtain ⟨F, hF⟩ : ∃ F, F = (vecs hA)ᴴ * ((A - (t : ℂ) • 1) * X - 1) := ⟨_, rfl⟩
  have hW : (vecs hA)ᴴᴴ * (vecs hA)ᴴ = 1 := by rw [conjTranspose_conjTranspose, vecs_right]
  have h1 : (vecs hA)ᴴ * (A - (t : ℂ) • 1) = diagonal (fun i => ((hA.eigenvalues i - t : ℝ) : ℂ)) * (vecs hA)ᴴ := by
    have h2 : (vecs hA)ᴴ * A = diagonal (fun i => ((hA.eigenvalues i : ℝ) : ℂ)) * (vecs hA)ᴴ := by
      have h3 : (vecs hA)ᴴ * apply hA (fun x => x) = diagonal (fun i => ((hA.eigenvalues i : ℝ) : ℂ)) * (vecs hA)ᴴ := by rw [apply, ← Matrix.mul_assoc, ← Matrix.mul_assoc, vecs_left, Matrix.one_mul]
      rwa [apply_id] at h3
    rw [Matrix.mul_sub, h2, Matrix.mul_smul, Matrix.mul_one]
    ext i j
    simp only [Matrix.sub_apply, Matrix.smul_apply, diagonal_mul, smul_eq_mul]
    push_cast; ring
  have h2 : ∀ i j, (vecs hA)ᴴ i j = ((hA.eigenvalues i - t : ℝ) : ℂ) * Y i j - F i j := fun i j => by
    have h3 : (vecs hA)ᴴ = diagonal (fun i => ((hA.eigenvalues i - t : ℝ) : ℂ)) * Y - F := by
      rw [hF, hY, Matrix.mul_sub, ← Matrix.mul_assoc, ← Matrix.mul_assoc, h1, Matrix.mul_one, sub_sub_cancel]
    conv_lhs => rw [h3]
    rw [Matrix.sub_apply, diagonal_mul]
  have h3 : ∀ i, ∑ j, ‖(vecs hA)ᴴ i j‖ ^ 2 = 1 := fun i => by
    have h4 := congrFun (congrFun (vecs_left hA) i) i
    rw [Matrix.mul_apply, one_apply_eq] at h4
    have h5 : ((∑ j, ‖(vecs hA)ᴴ i j‖ ^ 2 : ℝ) : ℂ) = 1 := by
      rw [← h4]; push_cast
      refine Finset.sum_congr rfl fun j _ => ?_
      have h6 : vecs hA j i = star ((vecs hA)ᴴ i j) := by rw [conjTranspose_apply, star_star]
      rw [h6, Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq]; push_cast; rfl
    exact_mod_cast h5
  rw [low, low, ← Finset.sum_sub_distrib, ← sq_unitary hW X, ← sq_unitary hW ((A - (t : ℂ) • 1) * X - 1), ← hY, ← hF, CoverLimit.sq, CoverLimit.sq, Finset.mul_sum, ← Finset.sum_add_distrib, Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  have h0 : 0 ≤ 2 * (h ^ 2 * ∑ j, ‖Y i j‖ ^ 2 + ∑ j, ‖F i j‖ ^ 2) := by positivity
  by_cases hiv : hA.eigenvalues i < v
  · by_cases hiu : hA.eigenvalues i < u
    · rw [ite_eq_left hiv, ite_eq_left hiu, sub_self]; exact h0
    · rw [ite_eq_left hiv, ite_eq_right hiu, sub_zero, ← h3 i, Finset.mul_sum, ← Finset.sum_add_distrib, Finset.mul_sum]
      refine Finset.sum_le_sum fun j _ => ?_
      have h4 : (hA.eigenvalues i - t) ^ 2 ≤ h ^ 2 := by
        push Not at hiu
        exact sq_le_sq' (by linarith) (by linarith)
      have h5 : ‖(vecs hA)ᴴ i j‖ ≤ |hA.eigenvalues i - t| * ‖Y i j‖ + ‖F i j‖ := by
        rw [h2 i j]
        refine (norm_sub_le _ _).trans (le_of_eq ?_)
        rw [norm_mul, Complex.norm_real, Real.norm_eq_abs]
      have h6 := pow_le_pow_left₀ (norm_nonneg _) h5 2
      have h7 : |hA.eigenvalues i - t| ^ 2 * ‖Y i j‖ ^ 2 ≤ h ^ 2 * ‖Y i j‖ ^ 2 := by rw [sq_abs]; exact mul_le_mul_of_nonneg_right h4 (by positivity)
      nlinarith [sq_nonneg (|hA.eigenvalues i - t| * ‖Y i j‖ - ‖F i j‖)]
  · have : (if hA.eigenvalues i < u then (1 : ℝ) else 0) ≥ 0 := by split_ifs <;> norm_num
    rw [ite_eq_right hiv]; linarith

/-- The inverse without the eigenvalues below `t`. -/
noncomputable def cut (hA : A.IsHermitian) (t : ℝ) : Matrix q q ℂ := apply hA fun x => if x < t then 0 else x⁻¹

theorem sq_cut_le (hA : A.IsHermitian) {t : ℝ} (ht : 0 < t) : CoverLimit.sq (cut hA t) ≤ Fintype.card q / t ^ 2 := by
  rw [cut, sq_apply]
  refine (Finset.sum_le_sum (g := fun _ => 1 / t ^ 2) fun i _ => ?_).trans (le_of_eq (by simp [div_eq_mul_inv]))
  split_ifs with h
  · rw [zero_pow two_ne_zero]; positivity
  · push Not at h
    rw [one_div, ← inv_pow]
    exact pow_le_pow_left₀ (inv_nonneg.2 (ht.le.trans h)) (inv_anti₀ ht h) 2

/-- What an approximate inverse and the cut inverse differ by. -/
theorem sub_cut (hA : A.IsHermitian) {t : ℝ} (ht : 0 < t) (X : Matrix q q ℂ) : X - cut hA t = apply hA (fun x => if x < t then 1 else 0) * X + cut hA t * (A * X - 1) := by
  have h1 : cut hA t * A = apply hA fun x => if x < t then 0 else 1 := by
    have h2 : cut hA t * apply hA (fun x => x) = apply hA fun x => if x < t then 0 else 1 := by
      rw [cut, apply_mul]
      refine apply_congr hA fun i => ?_
      split_ifs with h
      · rw [zero_mul]
      · exact inv_mul_cancel₀ (ht.trans_le (not_lt.1 h)).ne'
    rwa [apply_id] at h2
  have h3 : apply hA (fun x => if x < t then 1 else 0) + apply hA (fun x => if x < t then 0 else 1) = 1 := by
    rw [apply_add, ← apply_one hA]
    exact apply_congr hA fun i => by split_ifs <;> norm_num
  rw [Matrix.mul_sub, ← Matrix.mul_assoc, h1, Matrix.mul_one, ← add_sub_assoc, ← Matrix.add_mul, h3, Matrix.one_mul]

/-- The inverse is the cut inverse and the part of the eigenvalues below `t`. -/
theorem inv_eq_cut (hA : A.IsHermitian) (hu : IsUnit A.det) (t : ℝ) : A⁻¹ = cut hA t + apply hA fun x => if x < t then x⁻¹ else 0 := by
  have h0 : ∀ i, hA.eigenvalues i ≠ 0 := fun i h => by
    rw [hA.det_eq_prod_eigenvalues, Finset.prod_eq_zero (Finset.mem_univ i) (by rw [h]; simp)] at hu
    exact not_isUnit_zero hu
  have h1 : cut hA t + apply hA (fun x => if x < t then x⁻¹ else 0) = apply hA fun x => x⁻¹ := by
    rw [cut, apply_add]
    exact apply_congr hA fun i => by split_ifs <;> simp
  rw [h1]
  refine inv_eq_right_inv ?_
  have h2 : apply hA (fun x => x) * apply hA (fun x => x⁻¹) = 1 := by
    rw [apply_mul, ← apply_one hA]
    exact apply_congr hA fun i => mul_inv_cancel₀ (h0 i)
  rwa [apply_id] at h2

end One

/-! ### Covers -/

section Covers

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {n : Type*} [Fintype n] [DecidableEq n] {S : Matrix n n ℂ} {R : ι → Matrix n n ℂ}

omit [DecidableEq ι] [Fintype n] [DecidableEq n] in
theorem twisted_hermitian (hS : S.IsHermitian) {q : Type*} [DecidableEq q] (W : ι → Matrix q q ℂ) : (twisted S R W).IsHermitian := by
  rw [IsHermitian, twisted, conjTranspose_add, conjTranspose_kronecker, conjTranspose_one, hS.eq, conjTranspose_sum]
  refine congrArg _ (Finset.sum_congr rfl fun i _ => ?_)
  rw [conjTranspose_add, conjTranspose_kronecker, conjTranspose_kronecker, conjTranspose_conjTranspose, conjTranspose_conjTranspose, add_comm]

omit [DecidableEq ι] [Fintype n] in
theorem twisted_shift {q : Type*} [DecidableEq q] (W : ι → Matrix q q ℂ) (t : ℝ) : twisted (S - (t : ℂ) • 1) R W = twisted S R W - (t : ℂ) • 1 := by
  rw [twisted, twisted, sub_kron, smul_kronecker, one_kronecker_one]; abel

omit [DecidableEq n] in
theorem sq_kron {q : Type*} [Fintype q] [DecidableEq q] (M : Matrix n n ℂ) {W : Matrix q q ℂ} (hW : Wᴴ * W = 1) : CoverLimit.sq (M ⊗ₖ W) = CoverLimit.sq M * Fintype.card q := by
  have h1 : ((CoverLimit.sq (M ⊗ₖ W) : ℝ) : ℂ) = ((CoverLimit.sq M * Fintype.card q : ℝ) : ℂ) := by
    rw [sq_eq_trace, conjTranspose_kronecker, ← mul_kronecker_mul, hW, trace_kronecker, trace_one, ← sq_eq_trace]; push_cast; rfl
  exact_mod_cast h1

omit [DecidableEq ι] [DecidableEq n] in
/-- The mean squares of the joint precisions are bounded. -/
theorem exists_square_bound (S : Matrix n n ℂ) (R : ι → Matrix n n ℂ) : ∃ K : ℝ, 0 ≤ K ∧
    ∀ {q : Type*} [Fintype q] [DecidableEq q] {W : ι → Matrix q q ℂ}, (∀ i, W i ∈ unitaryGroup q ℂ) → CoverLimit.sq (twisted S R W) ≤ K * Fintype.card q := by
  refine ⟨2 * (CoverLimit.sq S + (Finset.univ : Finset ι).card * ∑ i, 2 * (CoverLimit.sq (R i) + CoverLimit.sq (R i)ᴴ)), ?_, fun {q} _ _ {W} hW => ?_⟩
  · have : 0 ≤ ∑ i, 2 * (CoverLimit.sq (R i) + CoverLimit.sq (R i)ᴴ) := Finset.sum_nonneg fun i _ => by linarith [sq_nonneg' (R i), sq_nonneg' (R i)ᴴ]
    have := sq_nonneg' S
    positivity
  · refine (sq_add_le _ _).trans ?_
    have h1 : ∑ i, CoverLimit.sq (R i ⊗ₖ W i + (R i)ᴴ ⊗ₖ (W i)ᴴ) ≤ (∑ i, 2 * (CoverLimit.sq (R i) + CoverLimit.sq (R i)ᴴ)) * Fintype.card q := by
      rw [Finset.sum_mul]
      refine Finset.sum_le_sum fun i _ => (sq_add_le _ _).trans (le_of_eq ?_)
      rw [sq_kron _ (mem_unitaryGroup_iff'.1 (hW i)), sq_kron _ (by rw [conjTranspose_conjTranspose]; exact mem_unitaryGroup_iff.1 (hW i))]; ring
    have h2 := (sq_sum_le Finset.univ fun i => R i ⊗ₖ W i + (R i)ᴴ ⊗ₖ (W i)ᴴ).trans (mul_le_mul_of_nonneg_left h1 (Nat.cast_nonneg _))
    rw [sq_kron S (by rw [conjTranspose_one, Matrix.one_mul])]
    linarith

variable {p : ℕ → Type*} [∀ N, Fintype (p N)] [∀ N, DecidableEq (p N)] [∀ N, Nonempty (p N)] {U : ∀ N, ι → Matrix (p N) (p N) ℂ} {δ : ℝ}

/-- For every diagonal `S - t` with `t < δ` there is a fixed point whose squares can be summed. -/
def Regular (S : Matrix n n ℂ) (R : ι → Matrix n n ℂ) (δ : ℝ) : Prop := ∀ t < δ, ∃ V V' B, Bouquet (S - (t : ℂ) • 1) R V V' B ∧ Squares (turn R V V')

/-- **Few eigenvalues lie below the margin**: their number, divided by the number of copies, tends to zero. -/
theorem few_low (hS : S.IsHermitian) (hR : Regular S R δ) (hU : ∀ N i, U N i ∈ unitaryGroup (p N) ℂ) (ht : Vanishing U) {t : ℝ} (htδ : t < δ) :
    Tendsto (fun N => (Fintype.card (p N) : ℝ)⁻¹ * low (twisted_hermitian (R := R) hS (U N)) t) atTop (𝓝 0) := by
  have hp : ∀ N, (0 : ℝ) < Fintype.card (p N) := fun N => by exact_mod_cast Fintype.card_pos
  obtain ⟨u, hu⟩ : ∃ u : ℝ → ℕ → ℝ, u = fun t N => (Fintype.card (p N) : ℝ)⁻¹ * low (twisted_hermitian (R := R) hS (U N)) t := ⟨_, rfl⟩
  have hu0 : ∀ t N, 0 ≤ u t N := fun t N => by rw [hu]; exact mul_nonneg (inv_nonneg.2 (hp N).le) (low_nonneg _ _)
  have hu1 : ∀ t N, u t N ≤ Fintype.card n := fun t N => by
    rw [hu]
    change _ * _ ≤ _
    rw [inv_mul_le_iff₀ (hp N)]
    refine (low_le_card _ _).trans (le_of_eq ?_)
    rw [Fintype.card_prod]; push_cast; ring
  have hum : ∀ {a b : ℝ}, a ≤ b → ∀ N, u a N ≤ u b N := fun h N => by rw [hu]; exact mul_le_mul_of_nonneg_left (low_mono _ h) (inv_nonneg.2 (hp N).le)
  have hbd : ∀ t, IsBoundedUnder (· ≤ ·) atTop (u t) := fun t => isBoundedUnder_of ⟨_, hu1 t⟩
  have hbd' : ∀ t, IsBoundedUnder (· ≥ ·) atTop (u t) := fun t => isBoundedUnder_of ⟨_, hu0 t⟩
  obtain ⟨F, hF⟩ : ∃ F : ℝ → ℝ, F = fun t => limsup (u t) atTop := ⟨_, rfl⟩
  have hF0 : ∀ t, 0 ≤ F t := fun t => by
    rw [hF]; exact le_limsup_of_frequently_le (Frequently.of_forall (hu0 t)) (hbd t)
  have hle : ∀ {a b c : ℝ}, (∀ᶠ N in atTop, u b N ≤ u a N + c) → F b ≤ F a + c := fun {a b c} h => by
    rw [hF]
    refine le_of_forall_pos_le_add fun e he => ?_
    have h1 : ∀ᶠ N in atTop, u a N < limsup (u a) atTop + e := eventually_lt_of_limsup_lt (lt_add_of_pos_right _ he) (hbd a)
    refine limsup_le_of_le (hbd' b).isCoboundedUnder_flip ?_
    filter_upwards [h, h1] with N h2 h3
    linarith
  have hFm : ∀ {a b : ℝ}, a ≤ b → F a ≤ F b := fun {a b} h => by simpa using hle (a := b) (b := a) (c := 0) (Eventually.of_forall fun N => by simpa using hum h N)
  -- the number of eigenvalues near `t` is quadratic in the distance
  have hq : ∀ t < δ, ∃ M : ℝ, ∀ y, |F y - F t| ≤ M * (y - t) ^ 2 := fun t htδ => by
    obtain ⟨V, V', B, hb, hsq⟩ := hR t htδ
    obtain ⟨M, hM0, hM⟩ := exists_approx hb hsq hU ht
    refine ⟨2 * M, fun y => ?_⟩
    have h1 : ∀ {a b h : ℝ}, t - h ≤ a → b ≤ t + h → F b ≤ F a + 2 * M * h ^ 2 := fun {a b h} ha hb => by
      refine le_of_forall_pos_le_add fun e he => ?_
      obtain ⟨X, hX, -⟩ := hM (e / 2) (by positivity)
      rw [add_assoc]
      refine hle ?_
      filter_upwards [hX] with N hN
      have h2 := mul_le_mul_of_nonneg_left (low_step (twisted_hermitian (R := R) hS (U N)) ha hb (X N)) (inv_nonneg.2 (hp N).le)
      rw [← twisted_shift] at h2
      have h3 := mul_le_mul_of_nonneg_left hN.1 (sq_nonneg h)
      rw [hu]
      change _ * _ ≤ _ * _ + _
      nlinarith [hN.2]
    rcases le_total t y with h | h
    · rw [abs_of_nonneg (sub_nonneg.2 (hFm h))]
      have := h1 (a := t) (b := y) (h := y - t) (by linarith) (by linarith)
      linarith
    · rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.2 (hFm h))]
      have := h1 (a := y) (b := t) (h := t - y) (by linarith) (by linarith)
      nlinarith
  have hd : ∀ t < δ, HasDerivAt F 0 t := fun t htδ => by
    obtain ⟨M, hM⟩ := hq t htδ
    rw [hasDerivAt_iff_isLittleO]
    have h1 : (fun y => F y - F t - (y - t) • (0 : ℝ)) =O[𝓝 t] fun y => (y - t) ^ 2 := Asymptotics.IsBigO.of_bound M (Eventually.of_forall fun y => by
      rw [smul_zero, sub_zero, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (sq_nonneg (y - t))]; exact hM y)
    refine h1.trans_isLittleO ?_
    have h2 : Tendsto (fun y => y - t) (𝓝 t) (𝓝 0) := by simpa using (continuous_sub_right t).tendsto t
    exact (Asymptotics.isLittleO_pow_id one_lt_two).comp_tendsto h2
  have hc : ∀ a ≤ t, F t = F a := fun a ha =>
    constant_of_has_deriv_right_zero (fun x hx => (hd x (hx.2.trans_lt htδ)).continuousAt.continuousWithinAt) (fun x hx => (hd x (hx.2.trans htδ)).hasDerivWithinAt) t ⟨ha, le_rfl⟩
  obtain ⟨K, hK0, hK⟩ := exists_square_bound S R
  have hsmall : ∀ a : ℝ, 0 < a → F (-a) ≤ K / a ^ 2 := fun a ha => by
    rw [hF]
    refine limsup_le_of_le (hbd' _).isCoboundedUnder_flip (Eventually.of_forall fun N => ?_)
    rw [hu]
    change _ * _ ≤ _
    rw [inv_mul_le_iff₀ (hp N)]
    refine (low_le_sq _ ha).trans ?_
    rw [← mul_div_assoc, mul_comm _ K]
    exact div_le_div_of_nonneg_right (hK (hU N)) (by positivity)
  have hFt : F t ≤ 0 := by
    have h1 : Tendsto (fun a : ℝ => K / a ^ 2) atTop (𝓝 0) := tendsto_const_nhds.div_atTop (tendsto_pow_atTop two_ne_zero)
    refine ge_of_tendsto h1 ?_
    filter_upwards [eventually_gt_atTop 0, eventually_ge_atTop (-t)] with a ha hat
    rw [hc (-a) (by linarith)]; exact hsmall a ha
  have h1 : Tendsto (u t) atTop (𝓝 0) := by
    refine tendsto_of_le_liminf_of_limsup_le ?_ ?_ (hbd t) (hbd' t)
    · exact le_liminf_of_le (hbd t).isCoboundedUnder_flip (Eventually.of_forall (hu0 t))
    · rw [hF] at hFt; exact hFt
  rw [hu] at h1; exact h1

omit [DecidableEq ι] [Fintype ι] in
theorem average_cut {q : Type*} [Fintype q] [DecidableEq q] {A : Matrix (n × q) (n × q) ℂ} (hA : A.IsHermitian) {t : ℝ} (ht : 0 < t) (X : Matrix (n × q) (n × q) ℂ) {i j : n} {z : ℂ} :
    average (cut hA t) i j - z = average X i j - z - average (apply hA (fun x => if x < t then 1 else 0) * X) i j - average (cut hA t * (A * X - 1)) i j := by
  obtain ⟨P, hP⟩ : ∃ P, P = apply hA (fun x => if x < t then 1 else 0) * X := ⟨_, rfl⟩
  obtain ⟨Q, hQ⟩ : ∃ Q, Q = cut hA t * (A * X - 1) := ⟨_, rfl⟩
  have h1 : cut hA t = X - P - Q := by rw [sub_sub, hP, hQ, ← sub_cut hA ht, sub_sub_cancel]
  rw [← hP, ← hQ, h1]
  simp only [average, Matrix.sub_apply, Finset.sum_sub_distrib]; ring

/-- **The limit without the small eigenvalues.** For all covers with vanishing traces, the covariances without the eigenvalues below `t` tend to those of propagation. -/
theorem cut_limit (hS : S.IsHermitian) (hR : Regular S R δ) (hU : ∀ N i, U N i ∈ unitaryGroup (p N) ℂ) (ht : Vanishing U) {t : ℝ} (ht0 : 0 < t) (htδ : t < δ) {V V' : ι → Matrix n n ℂ} {B : Matrix n n ℂ}
    (h : Bouquet S R V V' B) (hq : Squares (turn R V V')) (i j : n) : Tendsto (fun N => average (cut (twisted_hermitian (R := R) hS (U N)) t) i j) atTop (𝓝 (B⁻¹ i j)) := by
  have hp : ∀ N, (0 : ℝ) < Fintype.card (p N) := fun N => by exact_mod_cast Fintype.card_pos
  obtain ⟨M, hM0, hM⟩ := exists_approx h hq hU ht
  obtain ⟨D, hD⟩ : ∃ D : ℝ, D = Fintype.card n / t ^ 2 := ⟨_, rfl⟩
  have hD0 : 0 ≤ D := by rw [hD]; positivity
  rw [Metric.tendsto_atTop]
  intro ε hε
  have h1 : 0 < (ε / 3) ^ 2 / (D + 1) := by positivity
  have h2 : 0 < (ε / 3) ^ 2 / (M + 1) := by positivity
  obtain ⟨X, hX1, hX2⟩ := hM _ h1
  obtain ⟨N₀, hN⟩ := eventually_atTop.1 (((few_low hS hR hU ht htδ).eventually (gt_mem_nhds h2)).and (hX1.and ((hX2 i j).eventually (Metric.ball_mem_nhds _ (by positivity : 0 < ε / 3)))))
  refine ⟨N₀, fun N hN' => ?_⟩
  obtain ⟨h3, ⟨h4, h5⟩, h6⟩ := hN N hN'
  obtain ⟨hJ, hJ'⟩ : ∃ hJ : (twisted S R (U N)).IsHermitian, hJ = twisted_hermitian (R := R) hS (U N) := ⟨_, rfl⟩
  rw [← hJ'] at h3 ⊢
  have hroot : ∀ {x b c : ℝ}, 0 ≤ b → 0 ≤ c → x ^ 2 ≤ b * ((ε / 3) ^ 2 / (c + 1)) → b ≤ c → x < ε / 3 := fun {x b c} hb hc hx hbc => by
    refine lt_of_pow_lt_pow_left₀ 2 (by positivity) (hx.trans_lt ?_)
    calc _ ≤ c * ((ε / 3) ^ 2 / (c + 1)) := mul_le_mul_of_nonneg_right hbc (by positivity)
      _ < (c + 1) * ((ε / 3) ^ 2 / (c + 1)) := mul_lt_mul_of_pos_right (lt_add_one _) (by positivity)
      _ = (ε / 3) ^ 2 := by have : c + 1 ≠ 0 := by positivity
                            field_simp
  have h7 : ‖average (apply hJ (fun x => if x < t then 1 else 0) * X N) i j‖ < ε / 3 := by
    refine hroot hM0 hM0 ((average_mul_le _ _ i j).trans ?_) le_rfl
    rw [mul_comm]
    refine mul_le_mul h4 (le_trans (le_of_eq ?_) h3.le) (mul_nonneg (by positivity) (sq_nonneg' _)) hM0
    rw [sq_apply, low]
    exact congrArg _ (Finset.sum_congr rfl fun i _ => by split_ifs <;> norm_num)
  have h8 : ‖average (cut hJ t * (twisted S R (U N) * X N - 1)) i j‖ < ε / 3 := by
    refine hroot hD0 hD0 ((average_mul_le _ _ i j).trans (mul_le_mul ?_ h5 (mul_nonneg (by positivity) (sq_nonneg' _)) hD0)) le_rfl
    rw [inv_mul_le_iff₀ (hp N), hD]
    refine (sq_cut_le hJ ht0).trans (le_of_eq ?_)
    rw [Fintype.card_prod]; push_cast; ring
  change dist _ _ < _ at h6
  rw [dist_eq_norm] at h6 ⊢
  rw [average_cut hJ ht0 (X N)]
  refine ((norm_sub_le _ _).trans (add_le_add_left (norm_sub_le _ _) _)).trans_lt ?_
  linarith

omit [DecidableEq ι] in
theorem average_apply_le {q : Type*} [Fintype q] [DecidableEq q] {A : Matrix (n × q) (n × q) ℂ} (hA : A.IsHermitian) (f : ℝ → ℝ) (i j : n) : ‖average (apply hA f) i j‖ ≤ (Fintype.card q : ℝ)⁻¹ * ∑ x, |f (hA.eigenvalues x)| := by
  have h1 : ∀ x, ∑ y, ‖vecs hA y x‖ ^ 2 = 1 := fun x => by
    have h4 := congrFun (congrFun (vecs_left hA) x) x
    rw [Matrix.mul_apply, one_apply_eq] at h4
    have h5 : ((∑ y, ‖vecs hA y x‖ ^ 2 : ℝ) : ℂ) = 1 := by
      rw [← h4]; push_cast
      refine Finset.sum_congr rfl fun y _ => ?_
      rw [conjTranspose_apply, Complex.star_def, mul_comm, Complex.mul_conj, Complex.normSq_eq_norm_sq]; push_cast; rfl
    exact_mod_cast h5
  have h2 : ∀ (i : n) x, ∑ a, ‖vecs hA (i, a) x‖ ^ 2 ≤ 1 := fun i x => by
    rw [← h1 x, Fintype.sum_prod_type]
    exact Finset.single_le_sum (f := fun i => ∑ a, ‖vecs hA (i, a) x‖ ^ 2) (fun _ _ => by positivity) (Finset.mem_univ i)
  rw [average, norm_mul, norm_inv, Complex.norm_natCast]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  have h3 : ∀ a, ‖apply hA f (i, a) (j, a)‖ ≤ ∑ x, |f (hA.eigenvalues x)| * ((‖vecs hA (i, a) x‖ ^ 2 + ‖vecs hA (j, a) x‖ ^ 2) / 2) := fun a => by
    rw [apply, Matrix.mul_apply]
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun x _ => ?_)
    rw [mul_diagonal, conjTranspose_apply, norm_mul, norm_mul, norm_star, Complex.norm_real, Real.norm_eq_abs]
    have := mul_le_mul_of_nonneg_left (two_mul_le_add_sq ‖vecs hA (i, a) x‖ ‖vecs hA (j, a) x‖) (abs_nonneg (f (hA.eigenvalues x)))
    linarith
  refine (norm_sum_le _ _).trans ((Finset.sum_le_sum fun a _ => h3 a).trans ?_)
  rw [Finset.sum_comm]
  refine Finset.sum_le_sum fun x _ => ?_
  rw [← Finset.mul_sum, ← Finset.sum_div, Finset.sum_add_distrib]
  exact mul_le_of_le_one_right (abs_nonneg _) (by linarith [h2 i x, h2 j x])

/-- What the eigenvalues below `t` can contribute: the sum of `1 / |λ|`. -/
noncomputable def lowSum {q : Type*} [Fintype q] [DecidableEq q] {A : Matrix q q ℂ} (hA : A.IsHermitian) (t : ℝ) : ℝ := ∑ i, if hA.eigenvalues i < t then |hA.eigenvalues i|⁻¹ else 0

/-- **The condition on the covers**: the full covariances have the limit if the eigenvalues below `t` contribute nothing in the mean over the copies. -/
theorem low_limit (hS : S.IsHermitian) (hR : Regular S R δ) (hU : ∀ N i, U N i ∈ unitaryGroup (p N) ℂ) (ht : Vanishing U) {t : ℝ} (ht0 : 0 < t) (htδ : t < δ) {V V' : ι → Matrix n n ℂ} {B : Matrix n n ℂ}
    (h : Bouquet S R V V' B) (hq : Squares (turn R V V')) (hu : ∀ᶠ N in atTop, IsUnit (twisted S R (U N)).det)
    (hl : Tendsto (fun N => (Fintype.card (p N) : ℝ)⁻¹ * lowSum (twisted_hermitian (R := R) hS (U N)) t) atTop (𝓝 0)) (i j : n) :
    Tendsto (fun N => average (twisted S R (U N))⁻¹ i j) atTop (𝓝 (B⁻¹ i j)) := by
  have h1 : Tendsto (fun N => average (apply (twisted_hermitian (R := R) hS (U N)) fun x => if x < t then x⁻¹ else 0) i j) atTop (𝓝 0) := by
    refine squeeze_zero_norm (fun N => (average_apply_le _ _ i j).trans (le_of_eq ?_)) hl
    rw [lowSum]
    refine congrArg _ (Finset.sum_congr rfl fun x _ => ?_)
    split_ifs
    · exact abs_inv _
    · exact abs_zero
  have h2 := (cut_limit hS hR hU ht ht0 htδ h hq i j).add h1
  rw [add_zero] at h2
  refine h2.congr' ?_
  filter_upwards [hu] with N hN
  rw [inv_eq_cut (twisted_hermitian (R := R) hS (U N)) hN t]
  simp only [average, Matrix.add_apply, Finset.sum_add_distrib]; ring

end Covers

/-! ### Graphs with a margin -/

section Graph

open Margin

variable {I : Type*} [Fintype I] [DecidableEq I] {m : I → Type*} [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] {ι : Type*} [Fintype ι] [DecidableEq ι] {s t : ι → I}
  {S : ∀ v, Matrix (m v) (m v) ℂ} {R : ∀ i, Matrix (m (s i)) (m (t i)) ℂ} {δ : ℝ}
  {p : ℕ → Type*} [∀ N, Fintype (p N)] [∀ N, DecidableEq (p N)] [∀ N, Nonempty (p N)] {U : ∀ N, ι → Matrix (p N) (p N) ℂ}

omit [Fintype I] [∀ v, Fintype (m v)] in
theorem block_shift (S : ∀ v, Matrix (m v) (m v) ℂ) (c : ℂ) : blockDiagonal' (fun v => S v - c • 1) = blockDiagonal' S - c • 1 := by
  have e : (fun v => S v - c • 1) = S - c • (1 : ∀ v, Matrix (m v) (m v) ℂ) := rfl
  rw [e, blockDiagonal'_sub, blockDiagonal'_smul, blockDiagonal'_one]

theorem regular_of_margin (h : ∃ V V' B, GraphFixed (fun v => S v - (δ : ℂ) • 1) s t R V V' B) : Regular (blockDiagonal' S) (join s t R) δ := fun c hc => by
  have e : (fun v => (S v - (c : ℂ) • 1) - ((δ - c : ℝ) : ℂ) • (1 : Matrix (m v) (m v) ℂ)) = fun v => S v - (δ : ℂ) • 1 := by
    funext v; rw [sub_sub, ← add_smul, ← Complex.ofReal_add, add_sub_cancel]
  obtain ⟨V, V', B, hf, hq⟩ := squares_of_margin (S := fun v => S v - (c : ℂ) • 1) (sub_pos.2 hc) (by rw [e]; exact h)
  have h1 := hf.bouquet
  rw [block_shift] at h1
  exact ⟨_, _, _, h1, hq⟩

omit [Fintype I] [∀ v, Fintype (m v)] [∀ v, DecidableEq (m v)] in
theorem block_hermitian (hS : ∀ v, (S v).IsHermitian) : (blockDiagonal' S).IsHermitian := by
  rw [IsHermitian, blockDiagonal'_conjTranspose]; exact congrArg _ (funext fun v => hS v)

omit [Fintype I] [DecidableEq ι] in
/-- The joint precision is Hermitian if the diagonal blocks are. -/
theorem joint_hermitian (hS : ∀ v, (S v).IsHermitian) {q : Type*} [DecidableEq q] (W : ι → Matrix q q ℂ) : (joint S s t R W).IsHermitian :=
  twisted_hermitian (block_hermitian hS) W

/-- **Few eigenvalues below the margin.** Let the model have a margin `δ`. On all covers with vanishing traces, the number of eigenvalues of the joint precision below `c < δ`, divided by the number of copies, tends to zero. -/
theorem graph_few_low (hS : ∀ v, (S v).IsHermitian) (h : ∃ V V' B, GraphFixed (fun v => S v - (δ : ℂ) • 1) s t R V V' B) (hU : ∀ N i, U N i ∈ unitaryGroup (p N) ℂ) (ht : Vanishing U) {c : ℝ} (hc : c < δ) :
    Tendsto (fun N => (Fintype.card (p N) : ℝ)⁻¹ * low (joint_hermitian (s := s) (t := t) (R := R) hS (U N)) c) atTop (𝓝 0) := few_low (block_hermitian hS) (regular_of_margin h) hU ht hc

/-- **The limit for all covers with vanishing traces**, without the eigenvalues below `c`, where `0 < c < δ` and `δ` is a margin. -/
theorem graph_cut_limit (hS : ∀ v, (S v).IsHermitian) (h : ∃ V V' B, GraphFixed (fun v => S v - (δ : ℂ) • 1) s t R V V' B) (hU : ∀ N i, U N i ∈ unitaryGroup (p N) ℂ) (ht : Vanishing U) {c : ℝ} (hc0 : 0 < c)
    (hc : c < δ) {V : ∀ i, Matrix (m (t i)) (m (t i)) ℂ} {V' : ∀ i, Matrix (m (s i)) (m (s i)) ℂ} {B : ∀ v, Matrix (m v) (m v) ℂ} (hf : GraphFixed S s t R V V' B) (hq : Squares (steps s t R V V' B)) (v : I) (i j : m v) :
    Tendsto (fun N => average (cut (joint_hermitian (s := s) (t := t) (R := R) hS (U N)) c) ⟨v, i⟩ ⟨v, j⟩) atTop (𝓝 ((B v)⁻¹ i j)) := by
  have h1 := cut_limit (block_hermitian hS) (regular_of_margin h) hU ht hc0 hc hf.bouquet hq ⟨v, i⟩ ⟨v, j⟩
  rw [block_inv hf.pos, blockDiagonal'_apply_eq] at h1
  exact h1

/-- **The limit of the full covariances**, if the eigenvalues below `c` contribute nothing in the mean over the copies. -/
theorem graph_low_limit (hS : ∀ v, (S v).IsHermitian) (h : ∃ V V' B, GraphFixed (fun v => S v - (δ : ℂ) • 1) s t R V V' B) (hU : ∀ N i, U N i ∈ unitaryGroup (p N) ℂ) (ht : Vanishing U) {c : ℝ} (hc0 : 0 < c)
    (hc : c < δ) {V : ∀ i, Matrix (m (t i)) (m (t i)) ℂ} {V' : ∀ i, Matrix (m (s i)) (m (s i)) ℂ} {B : ∀ v, Matrix (m v) (m v) ℂ} (hf : GraphFixed S s t R V V' B) (hq : Squares (steps s t R V V' B))
    (hu : ∀ᶠ N in atTop, IsUnit (joint S s t R (U N)).det) (hl : Tendsto (fun N => (Fintype.card (p N) : ℝ)⁻¹ * lowSum (joint_hermitian (s := s) (t := t) (R := R) hS (U N)) c) atTop (𝓝 0)) (v : I) (i j : m v) :
    Tendsto (fun N => average (joint S s t R (U N))⁻¹ ⟨v, i⟩ ⟨v, j⟩) atTop (𝓝 ((B v)⁻¹ i j)) := by
  have h1 := low_limit (block_hermitian hS) (regular_of_margin h) hU ht hc0 hc hf.bouquet hq hu hl ⟨v, i⟩ ⟨v, j⟩
  rw [block_inv hf.pos, blockDiagonal'_apply_eq] at h1
  exact h1

/-- **A gap around zero that is larger than the share of the small eigenvalues is enough.** -/
theorem graph_gap_limit (hS : ∀ v, (S v).IsHermitian) (h : ∃ V V' B, GraphFixed (fun v => S v - (δ : ℂ) • 1) s t R V V' B) (hU : ∀ N i, U N i ∈ unitaryGroup (p N) ℂ) (ht : Vanishing U) {c : ℝ} (hc0 : 0 < c)
    (hc : c < δ) {V : ∀ i, Matrix (m (t i)) (m (t i)) ℂ} {V' : ∀ i, Matrix (m (s i)) (m (s i)) ℂ} {B : ∀ v, Matrix (m v) (m v) ℂ} (hf : GraphFixed S s t R V V' B) (hq : Squares (steps s t R V V' B))
    {g : ℕ → ℝ} (hg : ∀ᶠ N in atTop, 0 < g N ∧ ∀ x, g N ≤ |(joint_hermitian (s := s) (t := t) (R := R) hS (U N)).eigenvalues x|)
    (hl : Tendsto (fun N => (Fintype.card (p N) : ℝ)⁻¹ * low (joint_hermitian (s := s) (t := t) (R := R) hS (U N)) c / g N) atTop (𝓝 0)) (v : I) (i j : m v) :
    Tendsto (fun N => average (joint S s t R (U N))⁻¹ ⟨v, i⟩ ⟨v, j⟩) atTop (𝓝 ((B v)⁻¹ i j)) := by
  refine graph_low_limit hS h hU ht hc0 hc hf hq ?_ ?_ v i j
  · filter_upwards [hg] with N hN
    rw [(joint_hermitian (s := s) (t := t) (R := R) hS (U N)).det_eq_prod_eigenvalues, isUnit_iff_ne_zero, Finset.prod_ne_zero_iff]
    intro x _ h0
    have h1 : (joint_hermitian (s := s) (t := t) (R := R) hS (U N)).eigenvalues x = 0 := RCLike.ofReal_eq_zero.1 h0
    have := hN.2 x
    rw [h1, abs_zero] at this
    exact absurd hN.1 (not_lt.2 this)
  · refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hl (Eventually.of_forall fun N => ?_) ?_
    · exact mul_nonneg (by positivity) (Finset.sum_nonneg fun x _ => by split_ifs <;> positivity)
    · filter_upwards [hg] with N hN
      rw [mul_div_assoc]
      refine mul_le_mul_of_nonneg_left ?_ (by positivity)
      rw [low, lowSum, Finset.sum_div]
      refine Finset.sum_le_sum fun x _ => ?_
      split_ifs
      · rw [one_div]; exact inv_anti₀ hN.1 (hN.2 x)
      · rw [zero_div]

end Graph

end Lenticulum.CoverSpectrum
