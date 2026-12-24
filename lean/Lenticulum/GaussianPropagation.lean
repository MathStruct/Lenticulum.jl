import Mathlib

/-!
# Belief propagation on Gaussian graphs

`vault/Gaussian Graphs/Loopy Message Passing.md`, "Gaussian graphs". Scalar variables with the joint
`exp(-½ xᵀ J x + hᵀ x)` and factors on one or two variables, at most one for
each pair. Messages are in natural parameters: `a i j` is the
precision and `b i j` the linear term that the factor between `i` and `j` sends to `j`, each without that factor's
own share of `J j j` and `h j`, so that the split of `J j j` over the factors drops out. One step here is two
flooding sweeps: variables to factors, and factors to variables.

* `exists_precision_limit`: the precisions converge linearly from every start above a strict subsolution.
* `converges_of_walkSummable`: if `J` is walk-summable, the means converge linearly too, to the **exact** means.
* `converges_of_pairwise`: a graph of nonnegative pairwise factors with a proper prior on every variable is
  walk-summable, and flooding converges from uninformative messages.
-/

open Filter Topology Matrix

namespace Lenticulum.GaussianPropagation

variable {V : Type*} [Fintype V] [DecidableEq V]

/-- `i` and `j` share a factor. -/
def Edge (J : Matrix V V ℝ) (i j : V) : Prop := i ≠ j ∧ J i j ≠ 0

/-- The neighbours of `i`. -/
noncomputable def nbrs (J : Matrix V V ℝ) (i : V) : Finset V := {k | k ≠ i ∧ J k i ≠ 0}

/-- The precision of `i` without the factor to `j`, plus that factor's own share. -/
noncomputable def cavity (J : Matrix V V ℝ) (a : V → V → ℝ) (i j : V) : ℝ := J i i + ∑ k ∈ (nbrs J i).erase j, a k i

/-- The new precisions of the messages. -/
noncomputable def precStep (J : Matrix V V ℝ) (a : V → V → ℝ) (i j : V) : ℝ := -(J i j) ^ 2 / cavity J a i j

/-- The new linear terms of the messages. -/
noncomputable def meanStep (J : Matrix V V ℝ) (h : V → ℝ) (a b : V → V → ℝ) (i j : V) : ℝ :=
  -J i j * (h i + ∑ k ∈ (nbrs J i).erase j, b k i) / cavity J a i j

/-- Both together. -/
noncomputable def step (J : Matrix V V ℝ) (h : V → ℝ) (x : (V → V → ℝ) × (V → V → ℝ)) :
    (V → V → ℝ) × (V → V → ℝ) := (precStep J x.1, meanStep J h x.1 x.2)

/-- The mean of the belief at `i`: all it hears, linear term over precision. -/
noncomputable def beliefMean (J : Matrix V V ℝ) (h : V → ℝ) (x : (V → V → ℝ) × (V → V → ℝ)) (i : V) : ℝ :=
  (h i + ∑ k ∈ nbrs J i, x.2 k i) / (J i i + ∑ k ∈ nbrs J i, x.1 k i)

/-- A strict subsolution of the precision equations, with positive cavities. -/
structure IsSub (J : Matrix V V ℝ) (L : V → V → ℝ) : Prop where
  pos : ∀ i j, Edge J i j → 0 < cavity J L i j
  lt : ∀ i j, Edge J i j → L i j < precStep J L i j

variable {J : Matrix V V ℝ} {L a a' : V → V → ℝ}

theorem mem_nbrs {i k : V} : k ∈ nbrs J i ↔ Edge J k i := by simp [nbrs, Edge]

theorem edge_of_mem {i j k : V} (h : k ∈ (nbrs J i).erase j) : Edge J k i := mem_nbrs.1 (Finset.mem_of_mem_erase h)

theorem cavity_mono (h : ∀ i j, Edge J i j → a i j ≤ a' i j) (i j : V) : cavity J a i j ≤ cavity J a' i j :=
  add_le_add_right (Finset.sum_le_sum fun _ hk => h _ _ (edge_of_mem hk)) _

theorem precStep_mono (h : ∀ i j, Edge J i j → a i j ≤ a' i j) {i j : V} (hpos : 0 < cavity J a i j) :
    precStep J a i j ≤ precStep J a' i j := by
  rw [precStep, precStep, neg_div, neg_div, neg_le_neg_iff]
  exact div_le_div_of_nonneg_left (sq_nonneg _) hpos (cavity_mono h i j)

theorem IsSub.le_iterate (hL : IsSub J L) (h : ∀ i j, Edge J i j → L i j ≤ a i j) (n : ℕ) :
    ∀ i j, Edge J i j → L i j ≤ (precStep J)^[n] a i j := by
  induction n with
  | zero => exact h
  | succ n ih =>
    intro i j hij
    rw [Function.iterate_succ_apply']
    exact (hL.lt i j hij).le.trans (precStep_mono ih (hL.pos i j hij))

omit [DecidableEq V] in
/-- A factor below one that works for all edges at once. -/
theorem exists_ratio {p q : V → V → ℝ} (h : ∀ i j, Edge J i j → p i j < q i j) :
    ∃ c : ℝ, 0 < c ∧ c < 1 ∧ ∀ i j, Edge J i j → p i j ≤ c * q i j := by
  have h1 : ∀ᶠ c in 𝓝[<] (1 : ℝ), ∀ e : V × V, Edge J e.1 e.2 → p e.1 e.2 < c * q e.1 e.2 := by
    refine eventually_all.2 fun e => ?_
    by_cases he : Edge J e.1 e.2
    · have hc : Tendsto (fun c : ℝ => c * q e.1 e.2) (𝓝 1) (𝓝 (q e.1 e.2)) := by
        have hc' : Continuous fun c : ℝ => c * q e.1 e.2 := by fun_prop
        simpa using hc'.tendsto 1
      filter_upwards [nhdsWithin_le_nhds (hc.eventually (lt_mem_nhds (h _ _ he)))] with c h2 _ using h2
    · exact .of_forall fun c h2 => absurd h2 he
  obtain ⟨c, h2, h3, h4⟩ := (h1.and (Ioo_mem_nhdsLT (zero_lt_one' ℝ))).exists
  exact ⟨c, h3, h4, fun i j hij => (h2 (i, j) hij).le⟩

omit [DecidableEq V] in
/-- A bound that works for all edges at once. -/
theorem exists_scale (p : V → V → ℝ) {q : V → V → ℝ} (h : ∀ i j, Edge J i j → 0 < q i j) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ i j, Edge J i j → |p i j| ≤ K * q i j := by
  refine ⟨∑ e : V × V, |p e.1 e.2| / |q e.1 e.2|, Finset.sum_nonneg fun _ _ => by positivity, fun i j hij => ?_⟩
  have h1 : |p i j| / |q i j| ≤ ∑ e : V × V, |p e.1 e.2| / |q e.1 e.2| :=
    Finset.single_le_sum (f := fun e : V × V => |p e.1 e.2| / |q e.1 e.2|) (fun _ _ => by positivity)
      (Finset.mem_univ (i, j))
  have hq := h i j hij
  rw [abs_of_pos hq, div_le_iff₀ hq] at h1
  exact h1

/-- **The precisions contract towards a fixed point**, in the norm weighted by its distance to the subsolution. -/
theorem precStep_contracts (hL : IsSub J L) {s : V → V → ℝ} (hs : ∀ i j, Edge J i j → precStep J s i j = s i j)
    (hLs : ∀ i j, Edge J i j → L i j ≤ s i j) (hLa : ∀ i j, Edge J i j → L i j ≤ a i j) {t : ℝ}
    (ha : ∀ i j, Edge J i j → |a i j - s i j| ≤ t * (s i j - L i j)) {i j : V} (hij : Edge J i j) :
    |precStep J a i j - s i j| ≤ t * (s i j - precStep J L i j) := by
  have hDL := hL.pos i j hij
  have hD := hDL.trans_le (cavity_mono hLa i j)
  have hDs := hDL.trans_le (cavity_mono hLs i j)
  have hdiff : |cavity J a i j - cavity J s i j| ≤ t * (cavity J s i j - cavity J L i j) := by
    simp only [cavity, add_sub_add_left_eq_sub, ← Finset.sum_sub_distrib, Finset.mul_sum]
    exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k hk => ha _ _ (edge_of_mem hk))
  have h1 : precStep J a i j - s i j =
      (J i j) ^ 2 * (cavity J a i j - cavity J s i j) / (cavity J a i j * cavity J s i j) := by
    rw [← hs i j hij, precStep, precStep]; field_simp; ring
  have h2 : s i j - precStep J L i j =
      (J i j) ^ 2 * (cavity J s i j - cavity J L i j) / (cavity J L i j * cavity J s i j) := by
    rw [← hs i j hij, precStep, precStep]; field_simp; ring
  have h3 : 0 ≤ t * (cavity J s i j - cavity J L i j) := (abs_nonneg _).trans hdiff
  rw [h1, h2, abs_div, abs_mul, abs_of_nonneg (sq_nonneg (J i j)), abs_of_pos (mul_pos hD hDs), ← mul_div_assoc,
    mul_left_comm]
  calc _ ≤ (J i j) ^ 2 * (t * (cavity J s i j - cavity J L i j)) / (cavity J a i j * cavity J s i j) := by gcongr
    _ ≤ _ := div_le_div_of_nonneg_left (mul_nonneg (sq_nonneg _) h3) (mul_pos hDL hDs)
        (mul_le_mul_of_nonneg_right (cavity_mono hLa i j) hDs.le)

theorem exists_rate (hL : IsSub J L) {s : V → V → ℝ} (hs : ∀ i j, Edge J i j → precStep J s i j = s i j)
    (hLs : ∀ i j, Edge J i j → L i j < s i j) :
    ∃ c : ℝ, 0 < c ∧ c < 1 ∧ ∀ a, (∀ i j, Edge J i j → L i j ≤ a i j) → ∃ K, 0 ≤ K ∧ ∀ n i j, Edge J i j →
      |(precStep J)^[n] a i j - s i j| ≤ K * c ^ n := by
  obtain ⟨c, hc0, hc1, hc⟩ := exists_ratio (J := J) (p := fun i j => s i j - precStep J L i j)
    (q := fun i j => s i j - L i j) fun i j hij => by linarith [hL.lt i j hij]
  refine ⟨c, hc0, hc1, fun a ha => ?_⟩
  obtain ⟨t, ht, hta⟩ := exists_scale (J := J) (fun i j => a i j - s i j) (q := fun i j => s i j - L i j)
    fun i j hij => sub_pos.2 (hLs i j hij)
  have hind : ∀ n i j, Edge J i j → |(precStep J)^[n] a i j - s i j| ≤ t * c ^ n * (s i j - L i j) := by
    intro n
    induction n with
    | zero => simpa using hta
    | succ n ih =>
      intro i j hij
      rw [Function.iterate_succ_apply']
      refine (precStep_contracts hL hs (fun i j h => (hLs i j h).le) (hL.le_iterate ha n) ih hij).trans ?_
      calc _ ≤ t * c ^ n * (c * (s i j - L i j)) := by gcongr; exact hc i j hij
        _ = _ := by ring
  obtain ⟨M, hM, hMs⟩ := exists_scale (J := J) (fun i j => s i j - L i j) (q := fun _ _ => 1) fun _ _ _ => one_pos
  refine ⟨t * M, mul_nonneg ht hM, fun n i j hij => (hind n i j hij).trans ?_⟩
  have h1 := (le_abs_self _).trans (hMs i j hij)
  calc _ ≤ t * c ^ n * (M * 1) := by gcongr
    _ = _ := by ring

theorem IsSub.neg (hL : IsSub J L) {i j : V} (hij : Edge J i j) : L i j ≤ 0 :=
  (hL.lt i j hij).le.trans (by
    rw [precStep, neg_div]; exact neg_nonpos.2 (div_nonneg (sq_nonneg _) (hL.pos i j hij).le))

/-- The iteration from the subsolution increases to a fixed point. -/
theorem IsSub.exists_fixed (hL : IsSub J L) :
    ∃ s, (∀ i j, Edge J i j → precStep J s i j = s i j) ∧ ∀ i j, Edge J i j → L i j < s i j := by
  set x := fun n => (precStep J)^[n] L with hx
  have hge : ∀ n i j, Edge J i j → L i j ≤ x n i j := hL.le_iterate fun _ _ _ => le_rfl
  have hstep : ∀ n i j, Edge J i j → x n i j ≤ x (n + 1) i j := by
    intro n
    induction n with
    | zero => exact fun i j hij => (hL.lt i j hij).le
    | succ n ih =>
      intro i j hij
      have h := precStep_mono ih ((hL.pos i j hij).trans_le (cavity_mono (hge n) i j))
      simpa only [hx, Function.iterate_succ_apply'] using h
  have hle : ∀ n i j, Edge J i j → x n i j ≤ 0 := by
    intro n i j hij
    cases n with
    | zero => exact hL.neg hij
    | succ n =>
      simp only [hx, Function.iterate_succ_apply', precStep, neg_div]
      exact neg_nonpos.2 (div_nonneg (sq_nonneg _) ((hL.pos i j hij).trans_le (cavity_mono (hge n) i j)).le)
  have hlim : ∀ i j, Edge J i j → Tendsto (fun n => x n i j) atTop (𝓝 (⨆ n, x n i j)) := fun i j hij =>
    tendsto_atTop_ciSup (monotone_nat_of_le_succ fun n => hstep n i j hij)
      ⟨0, by rintro _ ⟨n, rfl⟩; exact hle n i j hij⟩
  refine ⟨fun i j => ⨆ n, x n i j, fun i j hij => ?_, fun i j hij => ?_⟩
  · have hcav : Tendsto (fun n => cavity J (x n) i j) atTop (𝓝 (cavity J (fun i j => ⨆ n, x n i j) i j)) :=
      (tendsto_finsetSum _ fun k hk => hlim _ _ (edge_of_mem hk)).const_add _
    have hne : cavity J (fun i j => ⨆ n, x n i j) i j ≠ 0 :=
      ((hL.pos i j hij).trans_le (ge_of_tendsto' hcav fun n => cavity_mono (hge n) i j)).ne'
    have h1 : Tendsto (fun n => x (n + 1) i j) atTop (𝓝 (precStep J (fun i j => ⨆ n, x n i j) i j)) := by
      simp only [hx, Function.iterate_succ_apply']
      exact tendsto_const_nhds.div hcav hne
    exact tendsto_nhds_unique h1 ((hlim i j hij).comp (tendsto_add_atTop_nat 1))
  · exact (hL.lt i j hij).trans_le (ge_of_tendsto (hlim i j hij) (eventually_atTop.2 ⟨1, fun n hn => by
      obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le hn
      induction m with
      | zero => exact le_rfl
      | succ m ih => exact (ih (by omega)).trans (hstep _ i j hij)⟩))

/-- **The precisions converge.** If there is a strict subsolution, there is one fixed point `s` such that from every
start above any strict subsolution the precisions converge to `s` at a linear rate. -/
theorem exists_precision_limit (hL : IsSub J L) :
    ∃ s, (∀ i j, Edge J i j → precStep J s i j = s i j) ∧ ∀ L', IsSub J L' →
      (∀ i j, Edge J i j → L' i j < s i j) ∧ ∃ c : ℝ, 0 < c ∧ c < 1 ∧
        ∀ a, (∀ i j, Edge J i j → L' i j ≤ a i j) → ∃ K, 0 ≤ K ∧ ∀ n i j, Edge J i j →
          |(precStep J)^[n] a i j - s i j| ≤ K * c ^ n := by
  obtain ⟨s, hs, hLs⟩ := hL.exists_fixed
  have hto : ∀ {M u : V → V → ℝ}, IsSub J M → (∀ i j, Edge J i j → precStep J u i j = u i j) →
      (∀ i j, Edge J i j → M i j < u i j) → ∀ i j, Edge J i j →
      Tendsto (fun n => (precStep J)^[n] (fun _ _ => 0) i j) atTop (𝓝 (u i j)) := fun hM hu hMu i j hij => by
    obtain ⟨c, hc0, hc1, h⟩ := exists_rate hM hu hMu
    obtain ⟨K, -, hK⟩ := h (fun _ _ => 0) fun _ _ h => hM.neg h
    rw [tendsto_iff_norm_sub_tendsto_zero]
    refine squeeze_zero (fun _ => norm_nonneg _) (fun n => hK n i j hij) ?_
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hc0.le hc1).const_mul K
  refine ⟨s, hs, fun L' hL' => ?_⟩
  obtain ⟨s', hs', hLs'⟩ := hL'.exists_fixed
  have heq : ∀ i j, Edge J i j → s' i j = s i j := fun i j hij =>
    tendsto_nhds_unique (hto hL' hs' hLs' i j hij) (hto hL hs hLs i j hij)
  have h1 : ∀ i j, Edge J i j → L' i j < s i j := fun i j hij => heq i j hij ▸ hLs' i j hij
  exact ⟨h1, exists_rate hL' hs h1⟩

/-! ### Means -/

/-- Weights `d` for which `J` is strictly diagonally dominant. -/
def Dominant (J : Matrix V V ℝ) (d : V → ℝ) : Prop :=
  (∀ i, 0 < d i) ∧ ∀ i, ∑ k ∈ nbrs J i, |J k i| * d k < J i i * d i

/-- The subsolution of a dominant matrix. -/
noncomputable def domSub (J : Matrix V V ℝ) (d : V → ℝ) (i j : V) : ℝ := -(|J i j| * d i / d j)

omit [Fintype V] [DecidableEq V] in
theorem edge_symm (hJ : J.IsSymm) {i j : V} (h : Edge J i j) : Edge J j i := ⟨h.1.symm, by rw [hJ.apply]; exact h.2⟩

theorem cavity_domSub {d : V → ℝ} (hJ : J.IsSymm) (hd : Dominant J d) {i j : V} (hij : Edge J i j) :
    |J i j| * d j < cavity J (domSub J d) i j * d i := by
  have hdi := (hd.1 i).ne'
  have h1 : cavity J (domSub J d) i j * d i = J i i * d i - ∑ k ∈ (nbrs J i).erase j, |J k i| * d k := by
    rw [cavity, add_mul, Finset.sum_mul, sub_eq_add_neg, ← Finset.sum_neg_distrib]
    congr 1
    exact Finset.sum_congr rfl fun k _ => by rw [domSub]; field_simp
  have h2 := Finset.add_sum_erase (nbrs J i) (fun k => |J k i| * d k) (mem_nbrs.2 (edge_symm hJ hij))
  have h3 := hd.2 i
  rw [← h2, hJ.apply i j] at h3
  linarith

theorem isSub_domSub {d : V → ℝ} (hJ : J.IsSymm) (hd : Dominant J d) : IsSub J (domSub J d) := by
  have hpos : ∀ i j, Edge J i j → 0 < cavity J (domSub J d) i j := fun i j hij => by
    have h1 := cavity_domSub hJ hd hij
    have h2 : 0 < |J i j| * d j := mul_pos (abs_pos.2 hij.2) (hd.1 j)
    exact pos_of_mul_pos_left (h2.trans h1) (hd.1 i).le
  refine ⟨hpos, fun i j hij => ?_⟩
  have h1 := cavity_domSub hJ hd hij
  have h2 := hpos i j hij
  have h3 := abs_pos.2 hij.2
  rw [domSub, precStep, neg_div, neg_lt_neg_iff, div_lt_div_iff₀ h2 (hd.1 j), ← sq_abs]
  nlinarith

omit [DecidableEq V] in
/-- A perturbed contraction still converges linearly. -/
theorem exists_perturbed_rate {e : ℕ → V → V → ℝ} {w : V → V → ℝ} (hw : ∀ i j, Edge J i j → 0 < w i j) {c K : ℝ}
    (hc0 : 0 < c) (hc1 : c < 1) (hK : 0 ≤ K) {N : ℕ}
    (h : ∀ n ≥ N, ∀ t, (∀ i j, Edge J i j → |e n i j| ≤ t * w i j) → ∀ i j, Edge J i j →
      |e (n + 1) i j| ≤ (c * t + K * c ^ n) * w i j) :
    ∃ r C : ℝ, 0 < r ∧ r < 1 ∧ 0 ≤ C ∧ ∀ n i j, Edge J i j → |e n i j| ≤ C * r ^ n := by
  obtain ⟨r, hcr, hr1⟩ := exists_between hc1
  have hr0 := hc0.trans hcr
  choose t ht0 ht using fun n => exists_scale (J := J) (e n) hw
  obtain ⟨M, hM, hMw⟩ := exists_scale (J := J) w (q := fun _ _ => 1) fun _ _ _ => one_pos
  set C := K / (r - c) + ∑ n ∈ Finset.range (N + 1), t n / r ^ n with hC
  have hrc := sub_pos.2 hcr
  have hsum : 0 ≤ ∑ n ∈ Finset.range (N + 1), t n / r ^ n :=
    Finset.sum_nonneg fun n _ => div_nonneg (ht0 n) (pow_pos hr0 n).le
  have hC0 : 0 ≤ C := add_nonneg (div_nonneg hK hrc.le) hsum
  have hKC : K ≤ (r - c) * C := by
    have : K = (r - c) * (K / (r - c)) := by field_simp
    calc K = (r - c) * (K / (r - c)) := this
      _ ≤ (r - c) * C := by gcongr; linarith
  have hsmall : ∀ n ≤ N, ∀ i j, Edge J i j → |e n i j| ≤ C * r ^ n * w i j := fun n hn i j hij => by
    have h1 : t n / r ^ n ≤ ∑ n ∈ Finset.range (N + 1), t n / r ^ n :=
      Finset.single_le_sum (f := fun n => t n / r ^ n) (fun n _ => div_nonneg (ht0 n) (pow_pos hr0 n).le)
        (Finset.mem_range.2 (by omega))
    have h2 : t n / r ^ n ≤ C := h1.trans (by rw [hC]; linarith [div_nonneg hK hrc.le])
    rw [div_le_iff₀ (pow_pos hr0 n)] at h2
    exact (ht n i j hij).trans (mul_le_mul_of_nonneg_right h2 (hw i j hij).le)
  have hall : ∀ n i j, Edge J i j → |e n i j| ≤ C * r ^ n * w i j := by
    intro n
    induction n with
    | zero => exact hsmall 0 (Nat.zero_le _)
    | succ n ih =>
      rcases Nat.lt_or_ge n N with hn | hn
      · exact hsmall (n + 1) hn
      intro i j hij
      refine (h n hn _ ih i j hij).trans (mul_le_mul_of_nonneg_right ?_ (hw i j hij).le)
      have h1 : c ^ n ≤ r ^ n := pow_le_pow_left₀ hc0.le hcr.le n
      have h2 := mul_le_mul_of_nonneg_left h1 hK
      have h3 := mul_le_mul_of_nonneg_right hKC (pow_pos hr0 n).le
      rw [pow_succ]
      nlinarith
  refine ⟨r, C * M, hr0, hr1, mul_nonneg hC0 hM, fun n i j hij => (hall n i j hij).trans ?_⟩
  have h1 := (le_abs_self _).trans (hMw i j hij)
  have h2 : 0 ≤ C * r ^ n := mul_nonneg hC0 (pow_pos hr0 n).le
  calc _ ≤ C * r ^ n * (M * 1) := by gcongr
    _ = _ := by ring

theorem step_iterate_fst (J : Matrix V V ℝ) (h : V → ℝ) (n : ℕ) (x : (V → V → ℝ) × (V → V → ℝ)) :
    ((step J h)^[n] x).1 = (precStep J)^[n] x.1 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ← ih]; rfl

/-- **Convergence to the exact means**, in terms of the weights `d`. `x` solves `J x = h`: it is the exact mean. -/
theorem converges_of_dominant (hJ : J.IsSymm) {d : V → ℝ} (hd : Dominant J d) {h x : V → ℝ} (hx : J *ᵥ x = h)
    (hL : IsSub J L) (m₀ : (V → V → ℝ) × (V → V → ℝ)) (h₀ : ∀ i j, Edge J i j → L i j ≤ m₀.1 i j) :
    ∃ s : (V → V → ℝ) × (V → V → ℝ), (∀ i, beliefMean J h s i = x i) ∧
      (∀ i, 0 < J i i + ∑ k ∈ nbrs J i, s.1 k i) ∧ ∃ r K : ℝ, 0 < r ∧ r < 1 ∧ ∀ n i j, Edge J i j →
        |((step J h)^[n] m₀).1 i j - s.1 i j| ≤ K * r ^ n ∧ |((step J h)^[n] m₀).2 i j - s.2 i j| ≤ K * r ^ n := by
  obtain ⟨s, hs, hlim⟩ := exists_precision_limit hL
  have hD := isSub_domSub hJ hd
  obtain ⟨hds, -⟩ := hlim _ hD
  obtain ⟨hLs, c, hc0, hc1, hrate⟩ := hlim _ hL
  obtain ⟨K, hK0, hK⟩ := hrate m₀.1 h₀
  have hpos : ∀ i j, Edge J i j → 0 < cavity J s i j := fun i j hij =>
    (hD.pos i j hij).trans_le (cavity_mono (fun i j h => (hds i j h).le) i j)
  -- the linear terms at the fixed point, from the exact mean
  set β : V → V → ℝ := fun i j => s i j * x j - J i j * x i with hβ
  have hh : ∀ i, h i = J i i * x i + ∑ k ∈ nbrs J i, J k i * x k := fun i => by
    have h1 : ∑ k ∈ nbrs J i, J k i * x k = ∑ k ∈ Finset.univ.erase i, J k i * x k :=
      Finset.sum_subset (fun k hk => Finset.mem_erase.2 ⟨(mem_nbrs.1 hk).1, Finset.mem_univ k⟩) fun k hk hk' => by
        have h0 : J k i = 0 := by
          by_contra h0
          exact hk' (mem_nbrs.2 ⟨(Finset.mem_erase.1 hk).1, h0⟩)
        rw [h0, zero_mul]
    rw [h1, ← hx, mulVec, dotProduct, ← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
    congr 1
    exact Finset.sum_congr rfl fun k _ => by rw [hJ.apply k i]
  have hnum : ∀ i j, Edge J i j → h i + ∑ k ∈ (nbrs J i).erase j, β k i = cavity J s i j * x i + J i j * x j :=
    fun i j hij => by
      have h1 := Finset.add_sum_erase (nbrs J i) (fun k => J k i * x k) (mem_nbrs.2 (edge_symm hJ hij))
      rw [hh, ← h1, hJ.apply i j, cavity, add_mul, Finset.sum_mul]
      simp only [hβ, Finset.sum_sub_distrib]
      ring
  have hβfix : ∀ i j, Edge J i j → meanStep J h s β i j = β i j := fun i j hij => by
    have h1 := (hpos i j hij).ne'
    have h2 := hs i j hij
    rw [precStep] at h2
    rw [meanStep, hnum i j hij]
    simp only [hβ]
    rw [← h2]
    field_simp
    ring
  have hP : ∀ i, 0 < J i i + ∑ k ∈ nbrs J i, s k i := fun i => by
    have h1 : 0 < (J i i + ∑ k ∈ nbrs J i, s k i) * d i := by
      have h2 : ∑ k ∈ nbrs J i, -(|J k i| * d k) ≤ (∑ k ∈ nbrs J i, s k i) * d i := by
        rw [Finset.sum_mul]
        refine Finset.sum_le_sum fun k hk => ?_
        have h3 := (hds k i (mem_nbrs.1 hk)).le
        rw [domSub] at h3
        have h4 := mul_le_mul_of_nonneg_right h3 (hd.1 i).le
        have h5 : -(|J k i| * d k / d i) * d i = -(|J k i| * d k) := by have := (hd.1 i).ne'; field_simp
        linarith
      rw [Finset.sum_neg_distrib] at h2
      have := hd.2 i
      linarith
    exact pos_of_mul_pos_left h1 (hd.1 i).le
  refine ⟨(s, β), fun i => ?_, hP, ?_⟩
  · rw [beliefMean, div_eq_iff (hP i).ne', hh]
    simp only [hβ, Finset.sum_sub_distrib, ← Finset.sum_mul]
    ring
  -- the weights for the linear terms
  set w : V → V → ℝ := fun i j => d j * (s i j - domSub J d i j) with hw
  have hw0 : ∀ i j, Edge J i j → 0 < w i j := fun i j hij => mul_pos (hd.1 j) (sub_pos.2 (hds i j hij))
  have hwstep : ∀ i j, Edge J i j → |J i j| * (∑ k ∈ (nbrs J i).erase j, w k i) / cavity J s i j < w i j :=
    fun i j hij => by
      have hDp := hpos i j hij
      have hdi := hd.1 i
      have hdj := hd.1 j
      have h1 : ∑ k ∈ (nbrs J i).erase j, w k i = d i * (cavity J s i j - cavity J (domSub J d) i j) := by
        simp only [hw, cavity, add_sub_add_left_eq_sub, ← Finset.sum_sub_distrib, Finset.mul_sum]
      have h2 := cavity_domSub hJ hd hij
      have h3 := abs_pos.2 hij.2
      have h4 : w i j * cavity J s i j = |J i j| * (d i * cavity J s i j) - |J i j| * (|J i j| * d j) := by
        have h5 := hs i j hij
        rw [precStep, ← sq_abs] at h5
        simp only [hw, domSub]
        rw [← h5]
        field_simp
        ring
      rw [div_lt_iff₀ hDp, h4, h1]
      nlinarith
  obtain ⟨c₁, hc₁0, hc₁1, hc₁⟩ := exists_ratio hwstep
  -- the cavities converge
  obtain ⟨N₁, hN₁, hcav⟩ : ∃ M : ℝ, 0 ≤ M ∧ ∀ n i j,
      |cavity J ((precStep J)^[n] m₀.1) i j - cavity J s i j| ≤ M * c ^ n := by
    refine ⟨Fintype.card V * K, by positivity, fun n i j => ?_⟩
    simp only [cavity, add_sub_add_left_eq_sub, ← Finset.sum_sub_distrib]
    refine (Finset.abs_sum_le_sum_abs _ _).trans
      ((Finset.sum_le_card_nsmul _ _ (K * c ^ n) fun k hk => hK n _ _ (edge_of_mem hk)).trans ?_)
    rw [nsmul_eq_mul, mul_assoc]
    gcongr
    exact Finset.card_le_univ _
  have hcavT : ∀ i j, Tendsto (fun n => cavity J ((precStep J)^[n] m₀.1) i j) atTop (𝓝 (cavity J s i j)) :=
    fun i j => by
      rw [tendsto_iff_norm_sub_tendsto_zero]
      refine squeeze_zero (fun _ => norm_nonneg _) (fun n => hcav n i j) ?_
      simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hc0.le hc1).const_mul N₁
  -- from some sweep on they contract the linear terms by `c₂`
  obtain ⟨c₂, hc₂, hc₂1⟩ := exists_between (max_lt hc₁1 hc1)
  have hcc₂ : c < c₂ := (le_max_right _ _).trans_lt hc₂
  have hc₂0 := hc0.trans hcc₂
  have hev : ∀ᶠ n in atTop, ∀ e : V × V, Edge J e.1 e.2 →
      cavity J s e.1 e.2 / 2 < cavity J ((precStep J)^[n] m₀.1) e.1 e.2 ∧
      |J e.1 e.2| * (∑ k ∈ (nbrs J e.1).erase e.2, w k e.1) / cavity J ((precStep J)^[n] m₀.1) e.1 e.2 <
        c₂ * w e.1 e.2 := by
    refine eventually_all.2 fun e => ?_
    by_cases he : Edge J e.1 e.2
    · have hp := hpos _ _ he
      have h1 := (hcavT e.1 e.2).eventually (lt_mem_nhds (half_lt_self hp))
      have h2 : |J e.1 e.2| * (∑ k ∈ (nbrs J e.1).erase e.2, w k e.1) / cavity J s e.1 e.2 < c₂ * w e.1 e.2 :=
        (hc₁ _ _ he).trans_lt (mul_lt_mul_of_pos_right ((le_max_left _ _).trans_lt hc₂) (hw0 _ _ he))
      have h3 := (tendsto_const_nhds.div (hcavT e.1 e.2) hp.ne').eventually (gt_mem_nhds h2)
      filter_upwards [h1, h3] with n h4 h5 _ using ⟨h4, h5⟩
    · exact .of_forall fun n h2 => absurd h2 he
  obtain ⟨N, hN⟩ := eventually_atTop.1 hev
  -- the error made by the wrong cavities
  obtain ⟨M, hM0, hM⟩ := exists_scale (J := J)
    (fun i j => J i j * (h i + ∑ k ∈ (nbrs J i).erase j, β k i) * N₁ * 2 / cavity J s i j ^ 2) hw0
  have hrec : ∀ n ≥ N, ∀ t, (∀ i j, Edge J i j → |((step J h)^[n] m₀).2 i j - β i j| ≤ t * w i j) →
      ∀ i j, Edge J i j → |((step J h)^[n + 1] m₀).2 i j - β i j| ≤ (c₂ * t + M * c₂ ^ n) * w i j := by
    intro n hn t ht i j hij
    obtain ⟨h1, h2⟩ := hN n hn (i, j) hij
    simp only at h1 h2
    have hp := hpos i j hij
    have hq : 0 < cavity J ((precStep J)^[n] m₀.1) i j := (half_pos hp).trans h1
    have ht0 : 0 ≤ t := nonneg_of_mul_nonneg_left ((abs_nonneg _).trans (ht i j hij)) (hw0 i j hij)
    rw [Function.iterate_succ_apply']
    change |meanStep J h ((step J h)^[n] m₀).1 ((step J h)^[n] m₀).2 i j - β i j| ≤ _
    rw [step_iterate_fst]
    set D := cavity J ((precStep J)^[n] m₀.1) i j
    set D₀ := cavity J s i j
    set b := ((step J h)^[n] m₀).2
    set A := h i + ∑ k ∈ (nbrs J i).erase j, β k i
    have hsplit : meanStep J h ((precStep J)^[n] m₀.1) b i j - β i j =
        -(J i j * (∑ k ∈ (nbrs J i).erase j, (b k i - β k i)) / D) + J i j * A * (D - D₀) / (D * D₀) := by
      have h3 : ∑ k ∈ (nbrs J i).erase j, (b k i - β k i) = (h i + ∑ k ∈ (nbrs J i).erase j, b k i) - A := by
        rw [Finset.sum_sub_distrib (f := fun k => b k i) (g := fun k => β k i)]
        simp only [A]
        ring
      rw [h3, ← hβfix i j hij]
      change -J i j * (h i + ∑ k ∈ (nbrs J i).erase j, b k i) / D - -J i j * A / D₀ = _
      field_simp
      ring
    have hfirst : |J i j * (∑ k ∈ (nbrs J i).erase j, (b k i - β k i)) / D| ≤ t * (c₂ * w i j) := by
      rw [abs_div, abs_mul, abs_of_pos hq]
      have h3 : |∑ k ∈ (nbrs J i).erase j, (b k i - β k i)| ≤ t * ∑ k ∈ (nbrs J i).erase j, w k i := by
        rw [Finset.mul_sum]
        exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k hk => ht _ _ (edge_of_mem hk))
      calc _ ≤ |J i j| * (t * ∑ k ∈ (nbrs J i).erase j, w k i) / D := by gcongr
        _ = t * (|J i j| * (∑ k ∈ (nbrs J i).erase j, w k i) / D) := by ring
        _ ≤ _ := by gcongr
    have hsecond : |J i j * A * (D - D₀) / (D * D₀)| ≤ M * w i j * c ^ n := by
      have h3 := hM i j hij
      rw [abs_div, abs_mul, abs_of_pos (mul_pos hq hp)]
      rw [abs_div, abs_mul, abs_mul, abs_of_nonneg hN₁, abs_two, abs_of_pos (pow_pos hp 2)] at h3
      calc _ ≤ |J i j * A| * (N₁ * c ^ n) / (D₀ / 2 * D₀) := by
            gcongr
            exact hcav n i j
        _ = |J i j * A| * N₁ * 2 / D₀ ^ 2 * c ^ n := by field_simp
        _ ≤ _ := by gcongr
    have h4 : c ^ n ≤ c₂ ^ n := pow_le_pow_left₀ hc0.le hcc₂.le n
    rw [hsplit]
    refine (abs_add_le _ _).trans ?_
    rw [abs_neg]
    have h5 : M * w i j * c ^ n ≤ M * w i j * c₂ ^ n :=
      mul_le_mul_of_nonneg_left h4 (mul_nonneg hM0 (hw0 i j hij).le)
    calc _ ≤ t * (c₂ * w i j) + M * w i j * c₂ ^ n := add_le_add hfirst (hsecond.trans h5)
      _ = _ := by ring
  obtain ⟨r, C, hr0, hr1, hC0, hr⟩ := exists_perturbed_rate
    (e := fun n i j => ((step J h)^[n] m₀).2 i j - β i j) hw0 hc₂0 hc₂1 hM0 hrec
  refine ⟨max r c, max C K, lt_max_of_lt_left hr0, max_lt hr1 hc1, fun n i j hij => ⟨?_, ?_⟩⟩
  · rw [step_iterate_fst]
    refine (hK n i j hij).trans ?_
    gcongr
    · exact le_max_right _ _
    · exact le_max_right _ _
  · refine (hr n i j hij).trans ?_
    gcongr
    · exact le_max_left _ _
    · exact le_max_left _ _

/-! ### Conditions on the matrix and on the factors -/

/-- The comparison matrix: the diagonal of `J`, and `-|J i j|` off it. -/
def comparison (J : Matrix V V ℝ) : Matrix V V ℝ := .of fun i j => if i = j then J i i else -|J i j|

/-- `J` is walk-summable: its comparison matrix is positive definite. For `J` with unit diagonal, `J = 1 - R`, this
says that `1 - |R|` is positive definite, equivalently that the spectral radius of `|R|` is below one. -/
def WalkSummable (J : Matrix V V ℝ) : Prop := (comparison J).PosDef

theorem comparison_mulVec (hJ : J.IsSymm) (d : V → ℝ) (i : V) :
    (comparison J *ᵥ d) i = J i i * d i - ∑ k ∈ nbrs J i, |J k i| * d k := by
  have h1 : ∑ k ∈ nbrs J i, |J k i| * d k = ∑ k ∈ Finset.univ.erase i, |J k i| * d k :=
    Finset.sum_subset (fun k hk => Finset.mem_erase.2 ⟨(mem_nbrs.1 hk).1, Finset.mem_univ k⟩) fun k hk hk' => by
      have h0 : J k i = 0 := by
        by_contra h0
        exact hk' (mem_nbrs.2 ⟨(Finset.mem_erase.1 hk).1, h0⟩)
      rw [h0, abs_zero, zero_mul]
  rw [h1, mulVec, dotProduct, ← Finset.add_sum_erase _ _ (Finset.mem_univ i), sub_eq_add_neg,
    ← Finset.sum_neg_distrib]
  congr 1
  · simp [comparison]
  · refine Finset.sum_congr rfl fun k hk => ?_
    have h2 : i ≠ k := (Finset.mem_erase.1 hk).1.symm
    simp [comparison, h2, hJ.apply k i]

/-- A walk-summable matrix is diagonally dominant for suitable weights. -/
theorem WalkSummable.exists_dominant (hJ : J.IsSymm) (hW : WalkSummable J) : ∃ d, Dominant J d := by
  set M := comparison J with hM
  have hu : IsUnit M.det := isUnit_iff_ne_zero.2 hW.det_pos.ne'
  set d : V → ℝ := M⁻¹ *ᵥ fun _ => 1 with hd
  have hMd : M *ᵥ d = fun _ => 1 := by rw [hd, mulVec_mulVec, mul_nonsing_inv _ hu, one_mulVec]
  -- the negative part of `d` vanishes
  set dn : V → ℝ := fun i => max (-d i) 0 with hdn
  set dp : V → ℝ := fun i => max (d i) 0 with hdp
  have hsplit : dp - dn = d := by
    ext i
    simp only [hdn, hdp, Pi.sub_apply]
    rcases le_total 0 (d i) with h | h
    · rw [max_eq_left h, max_eq_right (by linarith)]; ring
    · rw [max_eq_right h, max_eq_left (by linarith)]; ring
  have h1 : 0 ≤ dn ⬝ᵥ M *ᵥ d := by
    rw [hMd]; exact Finset.sum_nonneg fun i _ => by simp [hdn]
  have h2 : dn ⬝ᵥ M *ᵥ dp ≤ 0 := by
    simp only [dotProduct, mulVec, Finset.mul_sum]
    refine Finset.sum_nonpos fun i _ => Finset.sum_nonpos fun j _ => ?_
    by_cases hij : i = j
    · subst hij
      have : dn i * dp i = 0 := by
        simp only [hdn, hdp]
        rcases le_total 0 (d i) with h | h
        · rw [max_eq_right (by linarith : -d i ≤ 0), zero_mul]
        · rw [max_eq_right h, mul_zero]
      rw [mul_left_comm, this, mul_zero]
    · have h3 : M i j = -|J i j| := by simp [hM, comparison, hij]
      rw [h3]
      have h4 : 0 ≤ dn i * (|J i j| * dp j) :=
        mul_nonneg (le_max_right _ _) (mul_nonneg (abs_nonneg _) (le_max_right _ _))
      linarith
  have h3 : dn = 0 := by
    by_contra h0
    have h4 := hW.dotProduct_mulVec_pos h0
    simp only [star_trivial] at h4
    rw [← hsplit, mulVec_sub, dotProduct_sub] at h1
    linarith
  have hd0 : ∀ i, 0 ≤ d i := fun i => by
    have := congrFun h3 i
    simp only [hdn, Pi.zero_apply] at this
    linarith [le_max_left (-d i) 0]
  have hrow : ∀ i, J i i * d i - ∑ k ∈ nbrs J i, |J k i| * d k = 1 := fun i => by
    rw [← comparison_mulVec hJ, ← hM, hMd]
  refine ⟨d, fun i => ?_, fun i => by linarith [hrow i]⟩
  have h4 : 0 ≤ ∑ k ∈ nbrs J i, |J k i| * d k := Finset.sum_nonneg fun k _ => mul_nonneg (abs_nonneg _) (hd0 k)
  refine (hd0 i).lt_of_ne fun h0 => ?_
  have h5 := hrow i
  rw [← h0, mul_zero] at h5
  linarith

/-- **Walk-summable graphs converge to the exact means**, from every start with nonnegative precisions `a`, whatever
the linear terms. -/
theorem converges_of_walkSummable (hJ : J.IsSymm) (hW : WalkSummable J) {h x : V → ℝ} (hx : J *ᵥ x = h)
    (m₀ : (V → V → ℝ) × (V → V → ℝ)) (h₀ : ∀ i j, Edge J i j → 0 ≤ m₀.1 i j) :
    ∃ s : (V → V → ℝ) × (V → V → ℝ), (∀ i, beliefMean J h s i = x i) ∧
      (∀ i, 0 < J i i + ∑ k ∈ nbrs J i, s.1 k i) ∧ ∃ r K : ℝ, 0 < r ∧ r < 1 ∧ ∀ n i j, Edge J i j →
        |((step J h)^[n] m₀).1 i j - s.1 i j| ≤ K * r ^ n ∧ |((step J h)^[n] m₀).2 i j - s.2 i j| ≤ K * r ^ n := by
  obtain ⟨d, hd⟩ := hW.exists_dominant hJ
  have hL := isSub_domSub hJ hd
  exact converges_of_dominant hJ hd hx hL m₀ fun i j hij => (hL.neg hij).trans (h₀ i j hij)

/-- `J` is the sum of a prior precision `u i` for each variable and of factors on two variables: `q i j` is the share
of the factor between `i` and `j` in `J j j`. Each factor is nonnegative (`J i j ^ 2 ≤ q i j * q j i`): a linear
constraint `N(A x_i + B x_j; c, Q)` with `Q > 0` is one, and may be flat. Each prior is proper. -/
structure IsPairwise (J : Matrix V V ℝ) (u : V → ℝ) (q : V → V → ℝ) : Prop where
  diag : ∀ i, J i i = u i + ∑ k ∈ nbrs J i, q k i
  prior : ∀ i, 0 < u i
  nonneg : ∀ i j, Edge J i j → 0 ≤ q i j
  factor : ∀ i j, Edge J i j → J i j ^ 2 ≤ q i j * q j i

variable {u : V → ℝ} {q : V → V → ℝ}

theorem IsPairwise.isSub (hJ : J.IsSymm) (hq : IsPairwise J u q) : IsSub J fun i j => -q i j := by
  have hc : ∀ i j, Edge J i j → cavity J (fun i j => -q i j) i j = u i + q j i := fun i j hij => by
    have h1 := Finset.add_sum_erase (nbrs J i) (fun k => q k i) (mem_nbrs.2 (edge_symm hJ hij))
    rw [cavity, hq.diag, ← h1, Finset.sum_neg_distrib]
    ring
  have hpos : ∀ i j, Edge J i j → 0 < cavity J (fun i j => -q i j) i j := fun i j hij => by
    rw [hc i j hij]; linarith [hq.prior i, hq.nonneg _ _ (edge_symm hJ hij)]
  refine ⟨hpos, fun i j hij => ?_⟩
  have h1 := hpos i j hij
  have h2 := hq.factor i j hij
  have h3 : 0 < J i j ^ 2 := sq_pos_of_ne_zero hij.2
  have h4 : 0 < q i j := by
    refine (hq.nonneg i j hij).lt_of_ne fun h0 => ?_
    rw [← h0, zero_mul] at h2
    linarith
  rw [precStep, neg_div, neg_lt_neg_iff, div_lt_iff₀ h1, hc i j hij]
  nlinarith [mul_pos h4 (hq.prior i)]

theorem factor_nonneg {A B c x y : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) (hc : c ^ 2 ≤ A * B) :
    0 ≤ A * x ^ 2 + B * y ^ 2 - 2 * (|c| * (x * y)) := by
  have h1 : |c| ≤ √A * √B := by
    rw [← Real.sqrt_mul hA, ← Real.sqrt_sq_eq_abs]; exact Real.sqrt_le_sqrt hc
  have h2 : |c| * (x * y) ≤ √A * √B * (|x| * |y|) := by
    rw [← abs_mul]
    exact (mul_le_mul_of_nonneg_left (le_abs_self _) (abs_nonneg _)).trans
      (mul_le_mul_of_nonneg_right h1 (abs_nonneg _))
  have h3 := Real.sq_sqrt hA
  have h4 := Real.sq_sqrt hB
  nlinarith [sq_nonneg (√A * |x| - √B * |y|), sq_abs x, sq_abs y]

theorem IsPairwise.walkSummable (hJ : J.IsSymm) (hq : IsPairwise J u q) : WalkSummable J := by
  refine Matrix.PosDef.of_dotProduct_mulVec_pos ?_ fun x hx => ?_
  · ext i j
    by_cases hij : i = j
    · simp [comparison, hij]
    · simp [comparison, hij, Ne.symm hij, hJ.apply i j]
  simp only [star_trivial]
  set g : V → V → ℝ := fun i k => q k i * x i ^ 2 - |J k i| * (x i * x k) with hg
  have h1 : x ⬝ᵥ comparison J *ᵥ x = ∑ i, u i * x i ^ 2 + ∑ i, ∑ k ∈ nbrs J i, g i k := by
    rw [dotProduct, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [comparison_mulVec hJ, hq.diag, hg, Finset.sum_sub_distrib, ← Finset.sum_mul, mul_sub, Finset.mul_sum]
    have h2 : ∑ k ∈ nbrs J i, x i * (|J k i| * x k) = ∑ k ∈ nbrs J i, |J k i| * (x i * x k) :=
      Finset.sum_congr rfl fun k _ => by ring
    rw [h2]
    ring
  have hswap : ∑ i, ∑ k ∈ nbrs J i, g i k = ∑ i, ∑ k ∈ nbrs J i, g k i :=
    Finset.sum_comm' fun i k => by
      simp only [Finset.mem_univ, true_and, and_true, mem_nbrs]
      exact ⟨edge_symm hJ, edge_symm hJ⟩
  have h2 : 0 ≤ ∑ i, ∑ k ∈ nbrs J i, g i k := by
    have h3 : 0 ≤ ∑ i, ∑ k ∈ nbrs J i, (g i k + g k i) :=
      Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun k hk => by
        have he := mem_nbrs.1 hk
        have h4 := factor_nonneg (x := x i) (y := x k) (hq.nonneg k i he) (hq.nonneg i k (edge_symm hJ he))
          (hq.factor k i he)
        simp only [hg]
        rw [hJ.apply k i, mul_comm (x k) (x i)]
        linarith
    simp only [Finset.sum_add_distrib] at h3
    linarith
  obtain ⟨i, hi⟩ := Function.ne_iff.1 hx
  have h3 : 0 < ∑ i, u i * x i ^ 2 := Finset.sum_pos' (fun i _ => mul_nonneg (hq.prior i).le (sq_nonneg _))
    ⟨i, Finset.mem_univ i, mul_pos (hq.prior i) (sq_pos_of_ne_zero hi)⟩
  rw [h1]
  linarith

/-- **Graphs of pairwise factors with proper priors always converge**, loops or not, at a linear rate and to the exact
means. The start is any set of messages whose full precisions `a i j + q i j` are nonnegative; `a = -q` is the
uninformative start. -/
theorem converges_of_pairwise (hJ : J.IsSymm) (hq : IsPairwise J u q) {h x : V → ℝ} (hx : J *ᵥ x = h)
    (m₀ : (V → V → ℝ) × (V → V → ℝ)) (h₀ : ∀ i j, Edge J i j → 0 ≤ m₀.1 i j + q i j) :
    ∃ s : (V → V → ℝ) × (V → V → ℝ), (∀ i, beliefMean J h s i = x i) ∧
      (∀ i, 0 < J i i + ∑ k ∈ nbrs J i, s.1 k i) ∧ ∃ r K : ℝ, 0 < r ∧ r < 1 ∧ ∀ n i j, Edge J i j →
        |((step J h)^[n] m₀).1 i j - s.1 i j| ≤ K * r ^ n ∧ |((step J h)^[n] m₀).2 i j - s.2 i j| ≤ K * r ^ n := by
  obtain ⟨d, hd⟩ := (hq.walkSummable hJ).exists_dominant hJ
  exact converges_of_dominant hJ hd hx (hq.isSub hJ) m₀ fun i j hij => by linarith [h₀ i j hij]

end Lenticulum.GaussianPropagation
