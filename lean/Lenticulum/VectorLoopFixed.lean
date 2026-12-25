import Lenticulum.VectorLoop

/-!
# When Gaussian belief propagation on a loop of vector variables has a fixed point

`vault/Research Questions/RQ-006 Gaussian Factor Graphs as Cellular Sheaves.md`, after `VectorLoop.lean`. One turn around the loop takes the cavity precision `X` to
`step T R X = T - R X⁻¹ Rᴴ`.

* `iterate_tendsto`: from every start above a fixed point with a positive definite belief the iteration converges to it. `fixed_unique`: so there is only one.
* `chain`, `average_chain`: the energy of a finite piece of the unwrapped loop is an average over all phases. `chain_ge`: a bound for all phases bounds it.
* `exists_fixed_iff`: **a fixed point with a positive definite belief exists exactly if the exact precision is positive definite for every phase**.
* `leftward_tendsto`, `rightward_tendsto`: the messages converge to it from zero.
-/

open Matrix Metric Filter Topology
open scoped ComplexOrder

namespace Lenticulum.VectorLoop

variable {n : Type*} [Fintype n] [DecidableEq n]

local notation "Mat" => Matrix n n ℂ

/-! ### Order and convergence of matrices -/

omit [DecidableEq n] in
theorem form_sub (M N : Mat) (x y : n → ℂ) : form (M - N) x y = form M x y - form N x y := by simp only [form, sub_mulVec, dotProduct_sub]

omit [DecidableEq n] in
theorem form_add (M N : Mat) (x y : n → ℂ) : form (M + N) x y = form M x y + form N x y := by simp only [form, add_mulVec, dotProduct_add]

theorem inv_sub_inv {X Y : Mat} (hX : X.PosDef) (hY : Y.PosDef) : X⁻¹ - Y⁻¹ = Y⁻¹ * (Y - X) * X⁻¹ := by
  have h1 := nonsing_inv_mul _ (det_unit hY)
  have h2 := mul_nonsing_inv _ (det_unit hX)
  rw [Matrix.mul_sub, h1, Matrix.sub_mul, Matrix.one_mul, Matrix.mul_assoc, h2, Matrix.mul_one]

theorem inv_sub_inv' {X Y : Mat} (hX : X.PosDef) (hY : Y.PosDef) : X⁻¹ - Y⁻¹ = X⁻¹ * (Y - X) * Y⁻¹ := by
  have h1 := nonsing_inv_mul _ (det_unit hX)
  have h2 := mul_nonsing_inv _ (det_unit hY)
  rw [Matrix.mul_sub, h1, Matrix.sub_mul, Matrix.one_mul, Matrix.mul_assoc, h2, Matrix.mul_one]

/-- The inverse reverses the order. -/
theorem inv_antitone {X Y : Mat} (hX : X.PosDef) (hY : Y.PosDef) (h : (Y - X).PosSemidef) : (X⁻¹ - Y⁻¹).PosSemidef := by
  have e : X⁻¹ - Y⁻¹ = Y⁻¹ * (Y - X) * Y⁻¹ + Y⁻¹ * (Y - X) * X⁻¹ * (Y - X) * Y⁻¹ := by
    have e1 : Y⁻¹ * (Y - X) * X⁻¹ * (Y - X) * Y⁻¹ = Y⁻¹ * (Y - X) * (X⁻¹ * (Y - X) * Y⁻¹) := by noncomm_ring
    rw [e1, ← inv_sub_inv' hX hY]
    conv_lhs => rw [inv_sub_inv hX hY]
    noncomm_ring
  have h1 := h.mul_mul_conjTranspose_same Y⁻¹
  have h2 := hX.inv.posSemidef.mul_mul_conjTranspose_same (Y⁻¹ * (Y - X))
  rw [hY.inv.isHermitian.eq] at h1
  rw [conjTranspose_mul, hY.inv.isHermitian.eq, h.isHermitian.eq] at h2
  rw [e]
  refine h1.add ?_
  simpa only [Matrix.mul_assoc] using h2

/-- Its tangent lies on one side. -/
theorem inv_tangent {X Y : Mat} (hX : X.PosDef) (hY : Y.PosDef) : (X⁻¹ * (Y - X) * X⁻¹ - (X⁻¹ - Y⁻¹)).PosSemidef := by
  have hd : (Y - X)ᴴ = Y - X := by rw [conjTranspose_sub, hY.isHermitian.eq, hX.isHermitian.eq]
  have e : X⁻¹ * (Y - X) * X⁻¹ - (X⁻¹ - Y⁻¹) = X⁻¹ * (Y - X) * Y⁻¹ * (X⁻¹ * (Y - X))ᴴ := by
    rw [conjTranspose_mul, hd, hX.inv.isHermitian.eq]
    have e1 : X⁻¹ * (Y - X) * Y⁻¹ * ((Y - X) * X⁻¹) = X⁻¹ * (Y - X) * (Y⁻¹ * (Y - X) * X⁻¹) := by noncomm_ring
    rw [e1, ← inv_sub_inv hX hY]
    conv_lhs => rw [inv_sub_inv' hX hY]
    noncomm_ring
  rw [e]
  exact hY.inv.posSemidef.mul_mul_conjTranspose_same _

omit [DecidableEq n] in
/-- The real part of a mixed value from values on the diagonal. -/
theorem re_form_polar {M : Mat} (hM : M.IsHermitian) (x y : n → ℂ) : (form M x y).re = ((form M (x + y) (x + y)).re - (form M x x).re - (form M y y).re) / 2 := by
  have h := form_conj M x y
  rw [hM.eq] at h
  simp only [form_add_left, form_add_right, Complex.add_re, h]; ring

omit [DecidableEq n] in
theorem re_form_neg_I (M : Mat) (x y : n → ℂ) : (form M x (-Complex.I • y)).re = (form M x y).im := by
  simp only [form, mulVec_smul, dotProduct_smul, smul_eq_mul, Complex.mul_re, Complex.neg_re, Complex.neg_im, Complex.I_re, Complex.I_im]; ring

/-- Entries from values of the form. -/
theorem entry_eq (M : Mat) (i j : n) : M i j = form M (Pi.single i 1) (Pi.single j 1) := by
  simp [form]

/-- **Hermitian matrices converge if their quadratic forms do.** -/
theorem tendsto_of_forms {M : ℕ → Mat} (hM : ∀ k, (M k).IsHermitian) (h : ∀ x, ∃ l, Tendsto (fun k => (form (M k) x x).re) atTop (𝓝 l)) : ∃ N, Tendsto M atTop (𝓝 N) := by
  have h1 : ∀ x y, ∃ l, Tendsto (fun k => (form (M k) x y).re) atTop (𝓝 l) := fun x y => by
    obtain ⟨a, ha⟩ := h (x + y); obtain ⟨b, hb⟩ := h x; obtain ⟨c, hc⟩ := h y
    exact ⟨(a - b - c) / 2, by simpa only [re_form_polar (hM _) x y] using ((ha.sub hb).sub hc).div_const 2⟩
  have h2 : ∀ i j, ∃ l, Tendsto (fun k => M k i j) atTop (𝓝 l) := fun i j => by
    obtain ⟨a, ha⟩ := h1 (Pi.single i 1) (Pi.single j 1)
    obtain ⟨b, hb⟩ := h1 (Pi.single i 1) (-Complex.I • Pi.single j 1)
    refine ⟨(a : ℂ) + b * Complex.I, ?_⟩
    have e : ∀ k, M k i j = ((form (M k) (Pi.single i 1) (Pi.single j 1)).re : ℂ) + ((form (M k) (Pi.single i 1) (-Complex.I • Pi.single j 1)).re : ℂ) * Complex.I := fun k => by
      rw [re_form_neg_I, Complex.re_add_im, ← entry_eq]
    simp only [e]
    exact ((Complex.continuous_ofReal.tendsto a).comp ha).add (((Complex.continuous_ofReal.tendsto b).comp hb).mul_const _)
  choose N hN using h2
  exact ⟨N, tendsto_pi_nhds.2 fun i => tendsto_pi_nhds.2 fun j => hN i j⟩

/-- What lies between zero and a sequence that vanishes, vanishes. -/
theorem tendsto_zero_of_le {M K : ℕ → Mat} (hM : ∀ k, (M k).PosSemidef) (h : ∀ k, (K k - M k).PosSemidef) (hK : Tendsto K atTop (𝓝 0)) : Tendsto M atTop (𝓝 0) := by
  have hc : ∀ x y, Continuous fun N : Mat => (form N x y).re := fun x y => by unfold form; fun_prop
  have h1 : ∀ x, Tendsto (fun k => (form (M k) x x).re) atTop (𝓝 0) := fun x => by
    have h2 := ((hc x x).tendsto 0).comp hK
    rw [show (form (0 : Mat) x x).re = 0 by simp [form]] at h2
    refine squeeze_zero (fun k => (hM k).re_dotProduct_nonneg x) (fun k => ?_) h2
    have := (h k).re_dotProduct_nonneg x
    change 0 ≤ (form (K k - M k) x x).re at this
    rw [form_sub, Complex.sub_re] at this
    simpa using this
  obtain ⟨N, hN⟩ := tendsto_of_forms (fun k => (hM k).isHermitian) fun x => ⟨0, h1 x⟩
  have h3 : ∀ x, (form N x x).re = 0 := fun x => tendsto_nhds_unique (((hc x x).tendsto N).comp hN) (h1 x)
  have hNh : N.IsHermitian := by
    have := (continuous_id.matrix_conjTranspose.tendsto N).comp hN
    refine tendsto_nhds_unique this (hN.congr fun k => ?_)
    exact (hM k).isHermitian.eq.symm
  have h4 : ∀ x y, (form N x y).re = 0 := fun x y => by rw [re_form_polar hNh, h3, h3, h3]; norm_num
  have h5 : N = 0 := by
    ext i j
    refine (entry_eq N i j).trans (Complex.ext (h4 _ _) ?_)
    exact (re_form_neg_I N _ _).symm.trans (h4 _ _)
  exact h5 ▸ hN

omit [DecidableEq n] in
/-- Positive semidefinite from the real parts. -/
theorem psd_of_re {M : Mat} (hM : M.IsHermitian) (h : ∀ x, 0 ≤ (form M x x).re) : M.PosSemidef := by
  refine PosSemidef.of_dotProduct_mulVec_nonneg hM fun x => ?_
  have h1 : star (form M x x) = form M x x := by
    have e : form Mᴴ x x = star (form M x x) := by rw [form, form, dotProduct_mulVec, ← star_mulVec, star_dotProduct]
    rw [← e, hM.eq]
  exact Complex.nonneg_iff.2 ⟨h x, (Complex.conj_eq_iff_im.1 h1).symm⟩

theorem form_one_re (x : n → ℂ) : (form (1 : Mat) x x).re = ∑ i, ‖x i‖ ^ 2 := by
  simp only [form, one_mulVec, dotProduct, Pi.star_apply, Complex.re_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Complex.star_def, ← Complex.normSq_eq_conj_mul_self, Complex.ofReal_re, Complex.normSq_eq_norm_sq]

theorem form_smul_one_re (c : ℝ) (x : n → ℂ) : (form ((c : ℂ) • (1 : Mat)) x x).re = c * ∑ i, ‖x i‖ ^ 2 := by
  rw [← form_one_re, ← Complex.re_ofReal_mul]; simp [form, smul_mulVec, dotProduct_smul]

theorem exists_pos_le {ι : Type*} [TopologicalSpace ι] {K : Set ι} (hK : IsCompact K) {f : ι → ℝ} (hf : ContinuousOn f K) (h : ∀ q ∈ K, 0 < f q) :
    ∃ m : ℝ, 0 < m ∧ ∀ q ∈ K, m ≤ f q := by
  rcases K.eq_empty_or_nonempty with e | e
  · exact ⟨1, one_pos, fun q hq => absurd hq (e ▸ Set.notMem_empty _)⟩
  · obtain ⟨q, hq, hm⟩ := hK.exists_isMinOn e hf
    exact ⟨f q, h q hq, fun y hy => isMinOn_iff.1 hm y hy⟩

/-- **A uniform bound** for a continuous family over a compact set. -/
theorem exists_bound {ι : Type*} [TopologicalSpace ι] {s : Set ι} (hs : IsCompact s) {H : ι → Mat} (hc : ContinuousOn H s) (hp : ∀ z ∈ s, (H z).PosDef) :
    ∃ ε : ℝ, 0 < ε ∧ ∀ z ∈ s, (H z - (ε : ℂ) • (1 : Mat)).PosSemidef := by
  have key : ∃ m : ℝ, 0 < m ∧ ∀ z ∈ s, ∀ y ∈ sphere (0 : n → ℂ) 1, m ≤ (form (H z) y y).re := by
    have h1 : ∀ i j, ContinuousOn (fun q : ι × (n → ℂ) => H q.1 i j) (s ×ˢ sphere (0 : n → ℂ) 1) := fun i j =>
      ((continuous_apply_apply i j).comp_continuousOn hc).comp continuousOn_fst fun q hq => (Set.mem_prod.1 hq).1
    have h2 : ∀ i, ContinuousOn (fun q : ι × (n → ℂ) => q.2 i) (s ×ˢ sphere (0 : n → ℂ) 1) := fun i => ((continuous_apply i).comp continuous_snd).continuousOn
    have hf : ContinuousOn (fun q : ι × (n → ℂ) => (form (H q.1) q.2 q.2).re) (s ×ˢ sphere (0 : n → ℂ) 1) := by
      refine Complex.continuous_re.comp_continuousOn ?_
      simp only [form, dotProduct, mulVec, Pi.star_apply]
      exact continuousOn_finsetSum _ fun i _ => (continuous_star.comp_continuousOn (h2 i)).mul (continuousOn_finsetSum _ fun j _ => (h1 i j).mul (h2 j))
    obtain ⟨m, hm, h⟩ := exists_pos_le (hs.prod (isCompact_sphere (0 : n → ℂ) 1)) hf fun q hq => by
      have hq0 : q.2 ≠ 0 := by
        intro e
        have := (Set.mem_prod.1 hq).2
        simp [e] at this
      exact (hp q.1 (Set.mem_prod.1 hq).1).re_dotProduct_pos hq0
    exact ⟨m, hm, fun z hz y hy => h (z, y) (Set.mk_mem_prod hz hy)⟩
  obtain ⟨m, hm, h⟩ := key
  refine ⟨m / (Fintype.card n + 1), by positivity, fun z hz => ?_⟩
  refine psd_of_re ((hp z hz).isHermitian.sub ?_) fun x => ?_
  · rw [IsHermitian, conjTranspose_smul, conjTranspose_one, Complex.star_def, Complex.conj_ofReal]
  rw [form_sub, Complex.sub_re, form_smul_one_re, sub_nonneg]
  by_cases hx : x = 0
  · simp [hx, form]
  have hn : 0 < ‖x‖ := norm_pos_iff.2 hx
  have h1 := h z hz (((‖x‖⁻¹ : ℝ) : ℂ) • x) (by simp [norm_smul, hn.ne'])
  have h2 : (form (H z) (((‖x‖⁻¹ : ℝ) : ℂ) • x) (((‖x‖⁻¹ : ℝ) : ℂ) • x)).re = (‖x‖ ^ 2)⁻¹ * (form (H z) x x).re := by
    rw [← Complex.re_ofReal_mul]; congr 1
    simp only [form, star_smul, mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, Complex.star_def, Complex.conj_ofReal]
    push_cast; ring
  rw [h2, inv_mul_eq_div, le_div_iff₀ (by positivity)] at h1
  have h3 : ∑ i, ‖x i‖ ^ 2 ≤ Fintype.card n * ‖x‖ ^ 2 := by
    refine (Finset.sum_le_sum fun i _ => pow_le_pow_left₀ (norm_nonneg _) (norm_le_pi_norm x i) 2).trans ?_
    simp
  refine le_trans ?_ h1
  rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity), mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ hm.le
  nlinarith [sq_nonneg ‖x‖]

/-! ### One turn around the loop -/

/-- The cavity precision after one more turn. -/
noncomputable def step (T R X : Mat) : Mat := T - R * X⁻¹ * Rᴴ

section Step

variable {T V V' R X Y : Matrix n n ℂ}

theorem step_mono (hX : X.PosDef) (hY : Y.PosDef) (h : (Y - X).PosSemidef) : (step T R Y - step T R X).PosSemidef := by
  have e : step T R Y - step T R X = R * (X⁻¹ - Y⁻¹) * Rᴴ := by simp only [step]; noncomm_ring
  rw [e]; exact (inv_antitone hX hY h).mul_mul_conjTranspose_same R

/-- The excess over a fixed point shrinks by the transport. -/
theorem step_excess (hV : V.PosDef) (hf : step T R V = V) (hY : Y.PosDef) :
    ((transport V R)ᴴ * (Y - V) * transport V R - (step T R Y - V)).PosSemidef := by
  have e : (transport V R)ᴴ * (Y - V) * transport V R - (step T R Y - V) = R * (V⁻¹ * (Y - V) * V⁻¹ - (V⁻¹ - Y⁻¹)) * Rᴴ := by
    conv_lhs => rw [← show step T R V = V from hf]
    simp only [hf]
    have h1 : step T R Y - step T R V = R * (V⁻¹ - Y⁻¹) * Rᴴ := by simp only [step]; noncomm_ring
    rw [show step T R Y - V = step T R Y - step T R V by rw [hf], h1, transport, conjTranspose_neg, conjTranspose_mul, conjTranspose_conjTranspose, hV.inv.isHermitian.eq]
    noncomm_ring
  rw [e]; exact (inv_tangent hV hY).mul_mul_conjTranspose_same R

/-- The powers of the transport vanish. -/
theorem transport_pow {A W K : Matrix n n ℂ} (hW : W.PosDef) (hK : K.PosDef) (h : K = W - A * W * Aᴴ) : Tendsto (fun k => A ^ k) atTop (𝓝 0) := by
  have hc : ∀ x, Continuous fun N : Matrix n n ℂ => (form N x x).re := fun x => by unfold form; fun_prop
  have hS : ∀ k, (A ^ k * W * (A ^ k)ᴴ).PosSemidef := fun k => hW.posSemidef.mul_mul_conjTranspose_same _
  have hD : ∀ k, (A ^ k * K * (A ^ k)ᴴ).PosSemidef := fun k => hK.posSemidef.mul_mul_conjTranspose_same _
  have e : ∀ k, A ^ k * K * (A ^ k)ᴴ = A ^ k * W * (A ^ k)ᴴ - A ^ (k + 1) * W * (A ^ (k + 1))ᴴ := fun k => by
    rw [h, pow_succ, conjTranspose_mul]; noncomm_ring
  have h1 : ∀ x, Tendsto (fun k => (form (A ^ k * K * (A ^ k)ᴴ) x x).re) atTop (𝓝 0) := fun x => by
    have ha : Antitone fun k => (form (A ^ k * W * (A ^ k)ᴴ) x x).re := antitone_nat_of_succ_le fun k => by
      have := (hD k).re_dotProduct_nonneg x
      change 0 ≤ (form _ x x).re at this
      rw [e, form_sub, Complex.sub_re] at this
      linarith
    have hb : BddBelow (Set.range fun k => (form (A ^ k * W * (A ^ k)ᴴ) x x).re) := ⟨0, by rintro _ ⟨k, rfl⟩; exact (hS k).re_dotProduct_nonneg x⟩
    have ht := tendsto_atTop_ciInf ha hb
    have := ht.sub (ht.comp (tendsto_add_atTop_nat 1))
    rw [sub_self] at this
    refine this.congr fun k => ?_
    rw [e, form_sub, Complex.sub_re]; rfl
  obtain ⟨ε, hε, hb⟩ := exists_bound (isCompact_singleton (x := ())) (H := fun _ => K) continuousOn_const fun _ _ => hK
  have h2 : ∀ k i, ε * ∑ j, ‖(A ^ k) i j‖ ^ 2 ≤ (form (A ^ k * K * (A ^ k)ᴴ) (Pi.single i 1) (Pi.single i 1)).re := fun k i => by
    have h3 := ((hb () rfl).mul_mul_conjTranspose_same (A ^ k)).re_dotProduct_nonneg (Pi.single i 1)
    change 0 ≤ (form _ (Pi.single i 1) (Pi.single i 1)).re at h3
    rw [show A ^ k * (K - (ε : ℂ) • 1) * (A ^ k)ᴴ = A ^ k * K * (A ^ k)ᴴ - (ε : ℂ) • (A ^ k * (A ^ k)ᴴ) by
      rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul], form_sub, Complex.sub_re, sub_nonneg] at h3
    refine le_trans (le_of_eq ?_) h3
    rw [← entry_eq, Matrix.smul_apply, smul_eq_mul, Complex.re_ofReal_mul, Matrix.mul_apply, Complex.re_sum]
    refine congrArg _ (Finset.sum_congr rfl fun j _ => ?_)
    rw [conjTranspose_apply, Complex.star_def, Complex.mul_conj, Complex.ofReal_re, Complex.normSq_eq_norm_sq]
  refine tendsto_pi_nhds.2 fun i => tendsto_pi_nhds.2 fun j => ?_
  refine tendsto_zero_iff_norm_tendsto_zero.2 ?_
  have h4 : Tendsto (fun k => ‖(A ^ k) i j‖ ^ 2) atTop (𝓝 0) := by
    have h5 := (h1 (Pi.single i 1)).const_mul ε⁻¹
    rw [mul_zero] at h5
    refine squeeze_zero (fun k => sq_nonneg _) (fun k => ?_) h5
    rw [inv_mul_eq_div, le_div_iff₀ hε, mul_comm]
    exact (mul_le_mul_of_nonneg_left (Finset.single_le_sum (f := fun j => ‖(A ^ k) i j‖ ^ 2) (fun j _ => sq_nonneg _) (Finset.mem_univ j)) hε.le).trans (h2 k i)
  have h6 := h4.sqrt
  simpa using h6

theorem fixed_iff : V + R * V⁻¹ * Rᴴ = T ↔ step T R V = V := by rw [step, sub_eq_iff_eq_add, eq_comm]

/-- **Convergence** from every start above the fixed point. -/
theorem iterate_tendsto (hV : V.PosDef) (hV' : V'.PosDef) (h : step T R V = V) (h' : step T Rᴴ V' = V') (hB : (V + V' - T).PosDef) (hY : (Y - V).PosSemidef) :
    (∀ k, ((step T R)^[k] Y - V).PosSemidef) ∧ Tendsto (fun k => (step T R)^[k] Y) atTop (𝓝 V) := by
  have hpos : ∀ {Z : Mat}, (Z - V).PosSemidef → Z.PosDef := fun {Z} hZ => by have := hV.add_posSemidef hZ; rwa [add_sub_cancel] at this
  have h1 : ∀ k, ((step T R)^[k] Y - V).PosSemidef := fun k => by
    induction k with
    | zero => exact hY
    | succ k ih => rw [Function.iterate_succ_apply']; have := step_mono (T := T) (R := R) hV (hpos ih) ih; rwa [h] at this
  refine ⟨h1, ?_⟩
  have h2 : ∀ k, (((transport V R) ^ k)ᴴ * (Y - V) * (transport V R) ^ k - ((step T R)^[k] Y - V)).PosSemidef := fun k => by
    induction k with
    | zero => simpa using PosSemidef.zero
    | succ k ih =>
      rw [Function.iterate_succ_apply']
      have a := ih.conjTranspose_mul_mul_same (transport V R)
      have b := step_excess hV h (hpos (h1 k))
      have := a.add b
      convert this using 1
      rw [pow_succ, conjTranspose_mul]; noncomm_ring
  have hp := transport_pow hB.inv hV.inv (stein hV hV' (fixed_iff.2 h) (by have := fixed_iff.2 h'; rwa [conjTranspose_conjTranspose] at this) hB)
  have h3 : Tendsto (fun k => ((transport V R) ^ k)ᴴ * (Y - V) * (transport V R) ^ k) atTop (𝓝 0) := by
    have := (((continuous_id.matrix_conjTranspose.tendsto (0 : Mat)).comp hp).mul_const (Y - V)).mul hp
    simpa using this
  have := (tendsto_zero_of_le h1 h2 h3).add_const V
  simpa using this

/-- **There is only one** such fixed point. -/
theorem fixed_unique {U U' : Matrix n n ℂ} (hV : V.PosDef) (hV' : V'.PosDef) (h : step T R V = V) (h' : step T Rᴴ V' = V') (hB : (V + V' - T).PosDef)
    (hU : U.PosDef) (hU' : U'.PosDef) (g : step T R U = U) (g' : step T Rᴴ U' = U') (hC : (U + U' - T).PosDef) : U = V := by
  have hle : ∀ {Z : Mat}, Z.PosDef → step T R Z = Z → (T - Z).PosSemidef := fun {Z} hZ e => by
    have := hZ.inv.posSemidef.mul_mul_conjTranspose_same R
    rwa [eq_sub_of_add_eq' (fixed_iff.2 e)] at this
  exact tendsto_nhds_unique (iterate_tendsto hU hU' g g' hC (hle hU g)).2 (iterate_tendsto hV hV' h h' hB (hle hV h)).2

end Step

/-! ### The unwrapped loop -/

/-- Twice the energy of a finite piece of the unwrapped loop, for its variables in order. -/
def chain (T R : Matrix n n ℂ) : List (n → ℂ) → ℝ
  | [] => 0
  | x :: r => (form T x x).re + 2 * (form R x (r.headD 0)).re + chain T R r

/-- The variables as the coefficients of a polynomial. -/
def poly : List (n → ℂ) → ℂ → n → ℂ
  | [], _ => 0
  | x :: r, z => x + z • poly r z

omit [Fintype n] [DecidableEq n] in
theorem poly_zero (r : List (n → ℂ)) : poly r 0 = r.headD 0 := by cases r <;> simp [poly]

omit [DecidableEq n] in
theorem differentiable_poly : ∀ r : List (n → ℂ), Differentiable ℂ (poly r)
  | [] => differentiable_const _
  | x :: r => (differentiable_const x).add (differentiable_id.smul (differentiable_poly r))

omit [DecidableEq n] in
theorem differentiable_form (M : Matrix n n ℂ) (x : n → ℂ) (r : List (n → ℂ)) : Differentiable ℂ fun z => form M x (poly r z) := by
  have h := differentiable_pi.1 (differentiable_poly r)
  simp only [form, dotProduct, mulVec]
  fun_prop

/-- The exact precision for the phase `star z`, in terms of `T` and `R`. -/
def twist (T R : Matrix n n ℂ) (z : ℂ) : Matrix n n ℂ := T + star z • R + z • Rᴴ

omit [DecidableEq n] in
/-- **The energy of the piece is an average over all phases.** -/
theorem average_chain {T R : Matrix n n ℂ} (hT : T.IsHermitian) : ∀ r : List (n → ℂ),
    Real.circleAverage (fun z => (form (twist T R z) (poly r z) (poly r z)).re) 0 1 = chain T R r
  | [] => by simp [poly, form, chain, Real.circleAverage_const]
  | x :: r => by
    set φ : ℂ → ℂ := fun z => z * form Rᴴ x x + z * form T x (poly r z) + form R x (poly r z) + z ^ 2 * form Rᴴ x (poly r z) with hφ
    have hd : Differentiable ℂ φ := by
      have h1 := differentiable_form T x r
      have h2 := differentiable_form R x r
      have h3 := differentiable_form Rᴴ x r
      fun_prop
    have h0 : Real.circleAverage (fun z => (φ z).re) 0 1 = (form R x (r.headD 0)).re := by
      have h1 := Complex.reCLM.circleAverage_comp_comm (f := φ) (c := 0) (R := 1) hd.continuous.continuousOn.circleIntegrable'
      rw [hd.diffContOnCl.circleAverage] at h1
      refine h1.trans ?_
      simp [hφ, poly_zero]
    have hq : Continuous fun z => (form (twist T R z) (poly r z) (poly r z)).re := by
      have := (differentiable_poly r).continuous
      unfold twist form
      fun_prop
    have hc : Continuous fun z => (φ z).re := Complex.continuous_re.comp hd.continuous
    have e : Set.EqOn (fun z => (form (twist T R z) (poly (x :: r) z) (poly (x :: r) z)).re)
        ((fun _ => (form T x x).re) + (fun z => (φ z).re) + (fun z => (φ z).re) + fun z => (form (twist T R z) (poly r z) (poly r z)).re) (sphere 0 |1|) := fun z hz => by
      have hz1 : ‖z‖ = 1 := by simpa using hz
      have hzz : star z * z = 1 := by rw [Complex.star_def, mul_comm, Complex.mul_conj, Complex.normSq_eq_norm_sq, hz1]; norm_num
      have hh : (twist T R z)ᴴ = twist T R z := by
        simp only [twist, conjTranspose_add, conjTranspose_smul, conjTranspose_conjTranspose, star_star, hT.eq]; abel
      simp only [Pi.add_apply, poly, hφ]
      generalize poly r z = q at *
      have a1 : (form (twist T R z) (z • q) x).re = (form (twist T R z) x (z • q)).re := by have := form_conj (twist T R z) x (z • q); rwa [hh] at this
      have a2 : form (twist T R z) (z • q) (z • q) = form (twist T R z) q q := by
        simp only [form, star_smul, mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul]
        rw [← mul_assoc, mul_comm z, hzz, one_mul]
      have a3 : form (twist T R z) x (z • q) = z * form T x q + form R x q + z ^ 2 * form Rᴴ x q := by
        simp only [form, twist, add_mulVec, smul_mulVec, mulVec_smul, dotProduct_add, dotProduct_smul, smul_eq_mul]
        linear_combination (star x ⬝ᵥ R *ᵥ q) * hzz
      have a4 : (form (twist T R z) x x).re = (form T x x).re + 2 * (z * form Rᴴ x x).re := by
        have b1 : form (star z • R) x x = star (form (z • Rᴴ) x x) := by
          have := conjTranspose_smul z Rᴴ
          rw [conjTranspose_conjTranspose] at this
          rw [← this, form, form, dotProduct_mulVec, ← star_mulVec, star_dotProduct]
        have b2 : form (z • Rᴴ) x x = z * form Rᴴ x x := by simp only [form, smul_mulVec, dotProduct_smul, smul_eq_mul]
        rw [twist, form_add, form_add, b1, b2, Complex.add_re, Complex.add_re, Complex.star_def, Complex.conj_re]; ring
      simp only [form_add_left, form_add_right, Complex.add_re, a1, a2, a3, a4]
      ring
    have ic : ∀ {f : ℂ → ℝ}, Continuous f → CircleIntegrable f 0 1 := fun hf => hf.continuousOn.circleIntegrable'
    have i0 : CircleIntegrable (fun _ : ℂ => (form T x x).re) 0 1 := circleIntegrable_const _ _ _
    rw [Real.circleAverage_congr_sphere e, Real.circleAverage_add ((i0.add (ic hc)).add (ic hc)) (ic hq), Real.circleAverage_add (i0.add (ic hc)) (ic hc),
      Real.circleAverage_add i0 (ic hc), h0, average_chain hT r, Real.circleAverage_const, chain]
    ring

theorem chain_sub (T R : Matrix n n ℂ) (ε : ℝ) : ∀ r, chain (T - (ε : ℂ) • 1) R r = chain T R r - ε * chain 1 0 r
  | [] => by simp [chain]
  | x :: r => by
    rw [chain, chain, chain, chain_sub T R ε r, form_sub, Complex.sub_re, form_smul_one_re, form_one_re, show form (0 : Matrix n n ℂ) x (r.headD 0) = 0 by simp [form], Complex.zero_re]
    ring

theorem chain_one_nonneg : ∀ r : List (n → ℂ), 0 ≤ chain (1 : Matrix n n ℂ) 0 r
  | [] => le_rfl
  | x :: r => by
    rw [chain, form_one_re, show form (0 : Matrix n n ℂ) x (r.headD 0) = 0 by simp [form], Complex.zero_re]
    have := chain_one_nonneg r
    positivity

theorem le_chain_one (x : n → ℂ) (b : List (n → ℂ)) : ∀ a : List (n → ℂ), ∑ i, ‖x i‖ ^ 2 ≤ chain (1 : Matrix n n ℂ) 0 (a ++ x :: b)
  | [] => by
    rw [List.nil_append, chain, form_one_re, show form (0 : Matrix n n ℂ) x (b.headD 0) = 0 by simp [form], Complex.zero_re]
    linarith [chain_one_nonneg b]
  | y :: a => by
    have h := le_chain_one x b a
    rw [List.cons_append, chain, form_one_re, show form (0 : Matrix n n ℂ) y ((a ++ x :: b).headD 0) = 0 by simp [form], Complex.zero_re]
    have : 0 ≤ ∑ i, ‖y i‖ ^ 2 := by positivity
    linarith

/-- **A bound for all phases bounds every piece**, at each of its variables. -/
theorem chain_ge {T R : Matrix n n ℂ} (hT : T.IsHermitian) {ε : ℝ} (hε : 0 ≤ ε) (h : ∀ z ∈ sphere (0 : ℂ) 1, (twist T R z - (ε : ℂ) • 1).PosSemidef) (a b : List (n → ℂ)) (x : n → ℂ) :
    ε * ∑ i, ‖x i‖ ^ 2 ≤ chain T R (a ++ x :: b) := by
  have hT' : (T - (ε : ℂ) • (1 : Matrix n n ℂ)).IsHermitian := hT.sub (by rw [IsHermitian, conjTranspose_smul, conjTranspose_one, Complex.star_def, Complex.conj_ofReal])
  have h1 : 0 ≤ chain (T - (ε : ℂ) • 1) R (a ++ x :: b) := by
    rw [← average_chain hT']
    refine Real.circleAverage_nonneg_of_nonneg fun z hz => ?_
    have h2 := (h z (by simpa using hz)).re_dotProduct_nonneg (poly (a ++ x :: b) z)
    rwa [show twist T R z - (ε : ℂ) • 1 = twist (T - (ε : ℂ) • 1) R z by simp only [twist]; abel] at h2
  rw [chain_sub] at h1
  linarith [mul_le_mul_of_nonneg_left (le_chain_one x b a) hε]

omit [DecidableEq n] in
/-- Two pieces that share a variable. -/
theorem chain_glue (T R : Matrix n n ℂ) : ∀ (ys : List (n → ℂ)) (x : n → ℂ) (xs : List (n → ℂ)),
    chain T R (ys.reverse ++ x :: xs) = chain T R (x :: xs) + chain T Rᴴ (x :: ys) - (form T x x).re
  | [], x, xs => by simp [chain, form]
  | y :: ys, x, xs => by
    have h := chain_glue T R ys y (x :: xs)
    have h1 := form_conj R y x
    rw [List.reverse_cons, List.append_assoc, List.singleton_append, h]
    simp only [chain, List.headD_cons]
    linarith

/-! ### Existence -/

/-- The variables that minimise the energy of a piece with the end `x`, without `x` itself. -/
noncomputable def best (T R : Matrix n n ℂ) : ℕ → (n → ℂ) → List (n → ℂ)
  | 0, _ => []
  | k + 1, x => -((((step T R)^[k] T)⁻¹ * Rᴴ) *ᵥ x) :: best T R k (-((((step T R)^[k] T)⁻¹ * Rᴴ) *ᵥ x))

/-- The cavity precisions are the least energies of the pieces. -/
theorem chain_best {T R : Matrix n n ℂ} : ∀ k, (∀ j < k, ((step T R)^[j] T).PosDef) → ∀ x, chain T R (x :: best T R k x) = (form ((step T R)^[k] T) x x).re
  | 0, _, x => by simp [best, chain, form]
  | k + 1, h, x => by
    have ih := chain_best k (fun j hj => h j (hj.trans k.lt_succ_self)) (-((((step T R)^[k] T)⁻¹ * Rᴴ) *ᵥ x))
    have hX := h k k.lt_succ_self
    rw [best, chain, ih, List.headD_cons, Function.iterate_succ_apply', step]
    generalize (step T R)^[k] T = X at *
    have h1 : form R x (-((X⁻¹ * Rᴴ) *ᵥ x)) = -form (R * X⁻¹ * Rᴴ) x x := by
      simp only [form, mulVec_neg, dotProduct_neg, mulVec_mulVec, Matrix.mul_assoc]
    have h2 : form X (-((X⁻¹ * Rᴴ) *ᵥ x)) (-((X⁻¹ * Rᴴ) *ᵥ x)) = form (R * X⁻¹ * Rᴴ) x x := by
      have e : form X (-((X⁻¹ * Rᴴ) *ᵥ x)) (-((X⁻¹ * Rᴴ) *ᵥ x)) = form X ((X⁻¹ * Rᴴ) *ᵥ x) ((X⁻¹ * Rᴴ) *ᵥ x) := by simp only [form, mulVec_neg, star_neg, neg_dotProduct_neg]
      rw [e, form_mul_right, form_mul_left, conjTranspose_mul, conjTranspose_conjTranspose, hX.inv.isHermitian.eq, ← Matrix.mul_assoc X, mul_nonsing_inv _ (det_unit hX), Matrix.one_mul]
    rw [h1, h2, form_sub, Complex.sub_re, Complex.neg_re]; ring

theorem iterate_isHermitian {T R : Matrix n n ℂ} (hT : T.IsHermitian) (k : ℕ) : ((step T R)^[k] T).IsHermitian := by
  induction k with
  | zero => exact hT
  | succ k ih => rw [Function.iterate_succ_apply', step]; exact hT.sub (isHermitian_mul_mul_conjTranspose R ih.inv)

omit [Fintype n] in
theorem isHermitian_smul_one (ε : ℝ) : ((ε : ℂ) • (1 : Matrix n n ℂ)).IsHermitian := by rw [IsHermitian, conjTranspose_smul, conjTranspose_one, Complex.star_def, Complex.conj_ofReal]

omit [Fintype n] in
theorem posDef_of_bound {M : Matrix n n ℂ} {ε : ℝ} (hε : 0 < ε) (h : (M - (ε : ℂ) • 1).PosSemidef) : M.PosDef := by
  have := (posDef_smul_one (n := n) hε).add_posSemidef h; rwa [add_sub_cancel] at this

theorem iterate_ge {T R : Matrix n n ℂ} (hT : T.IsHermitian) {ε : ℝ} (hε : 0 < ε) (h : ∀ z ∈ sphere (0 : ℂ) 1, (twist T R z - (ε : ℂ) • 1).PosSemidef) (k : ℕ) :
    ((step T R)^[k] T - (ε : ℂ) • 1).PosSemidef := by
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    refine psd_of_re ((iterate_isHermitian hT k).sub (isHermitian_smul_one ε)) fun x => ?_
    have h1 := chain_ge hT hε.le h [] (best T R k x) x
    rw [List.nil_append, chain_best k (fun j hj => posDef_of_bound hε (ih j hj))] at h1
    rw [form_sub, Complex.sub_re, form_smul_one_re]; linarith

theorem continuousAt_inv {V : Matrix n n ℂ} (hV : V.PosDef) : ContinuousAt (fun X : Matrix n n ℂ => X⁻¹) V := by
  refine _root_.continuousAt_matrix_inv V ?_
  rw [Ring.inverse_eq_inv']
  exact continuousAt_inv₀ (det_unit hV).ne_zero

/-- The iteration from `T` converges to a fixed point. -/
theorem exists_limit {T R : Matrix n n ℂ} (hT : T.IsHermitian) {ε : ℝ} (hε : 0 < ε) (h : ∀ z ∈ sphere (0 : ℂ) 1, (twist T R z - (ε : ℂ) • 1).PosSemidef) :
    ∃ V, Tendsto (fun k => (step T R)^[k] T) atTop (𝓝 V) ∧ V.PosDef ∧ step T R V = V := by
  have hge := iterate_ge hT hε h
  have hpos := fun k => posDef_of_bound hε (hge k)
  have hdec : ∀ k, ((step T R)^[k] T - (step T R)^[k + 1] T).PosSemidef := fun k => by
    induction k with
    | zero =>
      have := (hpos 0).inv.posSemidef.mul_mul_conjTranspose_same R
      simpa [step] using this
    | succ k ih =>
      have := step_mono (T := T) (R := R) (hpos (k + 1)) (hpos k) ih
      rwa [← Function.iterate_succ_apply' (step T R) k T, ← Function.iterate_succ_apply' (step T R) (k + 1) T] at this
  have hc : ∀ x, Continuous fun N : Matrix n n ℂ => (form N x x).re := fun x => by unfold form; fun_prop
  obtain ⟨V, hV⟩ := tendsto_of_forms (iterate_isHermitian (R := R) hT) fun x => ⟨_, tendsto_atTop_ciInf
    (antitone_nat_of_succ_le fun k => by
      have := (hdec k).re_dotProduct_nonneg x
      change 0 ≤ (form _ x x).re at this
      rw [form_sub, Complex.sub_re] at this
      exact sub_nonneg.1 this)
    ⟨0, by rintro _ ⟨k, rfl⟩; exact (hpos k).posSemidef.re_dotProduct_nonneg x⟩⟩
  have hVh : V.IsHermitian := by
    have := (continuous_id.matrix_conjTranspose.tendsto V).comp hV
    exact tendsto_nhds_unique this (hV.congr fun k => (iterate_isHermitian hT k).eq.symm)
  have hVp : V.PosDef := by
    refine posDef_of_bound hε (psd_of_re (hVh.sub (isHermitian_smul_one ε)) fun x => ?_)
    refine ge_of_tendsto (((hc x).tendsto _).comp (hV.sub_const ((ε : ℂ) • 1))) (Eventually.of_forall fun k => (hge k).re_dotProduct_nonneg x)
  refine ⟨V, hV, hVp, ?_⟩
  have h1 : Tendsto (fun k => step T R ((step T R)^[k] T)) atTop (𝓝 (step T R V)) := by
    unfold step
    exact ((((continuousAt_inv hVp).tendsto.comp hV).const_mul R).mul_const Rᴴ).const_sub T
  refine tendsto_nhds_unique h1 ((hV.comp (tendsto_add_atTop_nat 1)).congr fun k => ?_)
  rw [Function.comp_apply, Function.iterate_succ_apply']

/-- **Existence.** If the exact precision is positive definite for every phase, there are fixed points in both directions, and the belief is positive definite. -/
theorem exists_fixed_points {T R : Matrix n n ℂ} (h : ∀ z : ℂ, ‖z‖ = 1 → (T + z • R + star z • Rᴴ).PosDef) :
    ∃ V V' : Matrix n n ℂ, V.PosDef ∧ V'.PosDef ∧ step T R V = V ∧ step T Rᴴ V' = V' ∧ (V + V' - T).PosDef := by
  have hT : T.IsHermitian := by
    have h1 := (h 1 norm_one).isHermitian.add (h (-1) (by simp)).isHermitian
    have h2 := h1.eq
    simp only [star_one, star_neg, neg_smul, one_smul] at h2
    have h3 : T + R + Rᴴ + (T + -R + -Rᴴ) = (2 : ℂ) • T := by rw [two_smul]; abel
    rw [h3, conjTranspose_smul, Complex.star_def, map_ofNat] at h2
    exact smul_right_injective _ (two_ne_zero' ℂ) h2
  have hs : ∀ z ∈ sphere (0 : ℂ) 1, (twist T R z).PosDef := fun z hz => by
    have := h (star z) (by simpa using hz); rwa [star_star] at this
  have hc : Continuous (twist T R) := by unfold twist; fun_prop
  obtain ⟨ε, hε, hb⟩ := exists_bound (isCompact_sphere (0 : ℂ) 1) hc.continuousOn hs
  have hb' : ∀ z ∈ sphere (0 : ℂ) 1, (twist T Rᴴ z - (ε : ℂ) • 1).PosSemidef := fun z hz => by
    have := hb (star z) (by simpa using hz)
    rwa [show twist T R (star z) = twist T Rᴴ z by simp only [twist, star_star, conjTranspose_conjTranspose]; abel] at this
  obtain ⟨V, l, p, f⟩ := exists_limit hT hε hb
  obtain ⟨V', l', p', f'⟩ := exists_limit hT hε hb'
  refine ⟨V, V', p, p', f, f', posDef_of_bound hε (psd_of_re (((p.isHermitian.add p'.isHermitian).sub hT).sub (isHermitian_smul_one ε)) fun x => ?_)⟩
  have hcf : Continuous fun N : Matrix n n ℂ => (form N x x).re := by unfold form; fun_prop
  refine ge_of_tendsto ((hcf.tendsto _).comp (((l.add l').sub_const T).sub_const ((ε : ℂ) • 1))) (Eventually.of_forall fun k => ?_)
  have h1 := chain_ge hT hε.le hb (best T Rᴴ k x).reverse (best T R k x) x
  rw [chain_glue, chain_best k fun j _ => posDef_of_bound hε (iterate_ge hT hε hb j), chain_best k fun j _ => posDef_of_bound hε (iterate_ge hT hε hb' j)] at h1
  simp only [Function.comp_apply]
  rw [form_sub, form_sub, form_add, Complex.sub_re, Complex.sub_re, Complex.add_re, form_smul_one_re]
  linarith

/-- **The condition is necessary.** -/
theorem posDef_of_fixed {T R V V' : Matrix n n ℂ} (hV : V.PosDef) (hV' : V'.PosDef) (h : V + R * V⁻¹ * Rᴴ = T) (h' : V' + Rᴴ * V'⁻¹ * R = T) (hB : (V + V' - T).PosDef)
    {z : ℂ} (hz : ‖z‖ = 1) : (T + z • R + star z • Rᴴ).PosDef := by
  have hzz : z * star z = 1 := by rw [Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq, hz]; norm_num
  have hd := det_ne_zero (w := star z) hB.inv hV.inv (stein hV hV' h h' hB) (by rw [norm_star, hz])
  have hVA : V * transport V R = -Rᴴ := by rw [transport, Matrix.mul_neg, ← Matrix.mul_assoc, mul_nonsing_inv _ (det_unit hV), Matrix.one_mul]
  have hAV : (transport V R)ᴴ * V = -R := by have := congrArg conjTranspose hVA; rwa [conjTranspose_mul, hV.isHermitian.eq, conjTranspose_neg, conjTranspose_conjTranspose] at this
  have hAVA : (transport V R)ᴴ * V * transport V R = R * V⁻¹ * Rᴴ := by rw [hAV, transport]; noncomm_ring
  have hf : T + z • R + star z • Rᴴ = (1 - star z • transport V R)ᴴ * V * (1 - star z • transport V R) := by
    generalize transport V R = A at *
    rw [conjTranspose_sub, conjTranspose_one, conjTranspose_smul, star_star]
    have e : (1 - z • Aᴴ) * V * (1 - star z • A) = V - z • (Aᴴ * V) - star z • (V * A) + (z * star z) • (Aᴴ * V * A) := by
      simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one, Matrix.smul_mul, Matrix.mul_smul, smul_sub, smul_smul]
      rw [mul_comm z (star z)]; abel
    rw [e, hzz, hAVA, hAV, hVA, ← h, one_smul, smul_neg, smul_neg]; abel
  rw [hf]
  exact hV.conjTranspose_mul_mul_same (mulVec_injective_of_isUnit ((isUnit_iff_isUnit_det _).2 (isUnit_iff_ne_zero.2 hd)))

/-! ### Back to the messages -/

theorem ports_posSemidef : ∀ {L : List (Matrix n n ℂ × Matrix n n ℂ)} {A₀ : Matrix n n ℂ}, Good L A₀ → (ports L A₀).1.PosSemidef ∧ (ports L A₀).2.1.PosSemidef
  | [], _, _ => ⟨PosSemidef.zero, PosSemidef.zero⟩
  | (A, _) :: _, _, h => ⟨h.1.inv.posSemidef.mul_mul_conjTranspose_same A, (ports_posSemidef h.2).2.add (h.1.inv.posSemidef.conjTranspose_mul_mul_same _)⟩

section Messages

variable {L : List (Matrix n n ℂ × Matrix n n ℂ)} {A₀ D m m' : Matrix n n ℂ}

/-- What the messages do to the cavity precision. -/
theorem leftward_step (h : Good L A₀) (hm : (D - m - (ports L A₀).2.1).PosDef) :
    D - leftward L A₀ (D - m) - (ports L A₀).2.1 = step (D - (ports L A₀).1 - (ports L A₀).2.1) (ports L A₀).2.2 (D - m - (ports L A₀).2.1) := by
  rw [leftward_eq h hm, step]; abel

theorem rightward_step (h : Good L A₀) (hm : (D - m' - (ports L A₀).1).PosDef) :
    D - rightward L A₀ (D - m') - (ports L A₀).1 = step (D - (ports L A₀).1 - (ports L A₀).2.1) (ports L A₀).2.2ᴴ (D - m' - (ports L A₀).1) := by
  have h0 : (D - m').PosDef := by have := hm.add_posSemidef (ports_posSemidef h).1; rwa [sub_add_cancel] at this
  rw [rightward_eq h h0 hm, step, conjTranspose_conjTranspose]; abel

/-- **When there is a fixed point with a positive definite belief**: exactly if the exact precision is positive definite for every phase on one edge. -/
theorem exists_fixed_iff (h : Good L A₀) : (∃ m m', Fixed L A₀ D m m' ∧ (D - m - m').PosDef) ↔ ∀ z : ℂ, ‖z‖ = 1 → (exact L (z • A₀) D).PosDef := by
  constructor
  · rintro ⟨m, m', hf, hB⟩ z hz
    obtain ⟨h1, h2⟩ := hf.equations h
    rw [← sum_eq (ports L A₀).1 (ports L A₀).2.1] at hB
    rw [exact_phase D hz]
    exact posDef_of_fixed hf.cavity hf.cavity' h1 h2 hB hz
  · intro hp
    obtain ⟨V, V', p, p', f, f', hB⟩ := exists_fixed_points (T := D - (ports L A₀).1 - (ports L A₀).2.1) (R := (ports L A₀).2.2) fun z hz => by
      have := hp z hz; rwa [exact_phase D hz] at this
    have e : D - (D - V - (ports L A₀).2.1) - (ports L A₀).2.1 = V := by abel
    have e' : D - (D - V' - (ports L A₀).1) - (ports L A₀).1 = V' := by abel
    have s1 := leftward_step (D := D) (m := D - V - (ports L A₀).2.1) h (by rw [e]; exact p)
    have s2 := rightward_step (D := D) (m' := D - V' - (ports L A₀).1) h (by rw [e']; exact p')
    rw [e, f] at s1
    rw [e', f'] at s2
    refine ⟨D - V - (ports L A₀).2.1, D - V' - (ports L A₀).1, ⟨?_, ?_, ?_, by rw [e]; exact p, by rw [e']; exact p'⟩, ?_⟩
    · nth_rw 2 [← s1]; abel
    · nth_rw 2 [← s2]; abel
    · have := p'.add_posSemidef (ports_posSemidef h).1
      rwa [show V' + (ports L A₀).1 = D - (D - V' - (ports L A₀).1) by abel] at this
    · rwa [← sum_eq (ports L A₀).1 (ports L A₀).2.1, e, e']

/-- **Convergence**: the message that goes around the loop in one direction, from zero. -/
theorem leftward_tendsto (h : Good L A₀) (hf : Fixed L A₀ D m m') (hB : (D - m - m').PosDef) :
    Tendsto (fun k => (fun μ => leftward L A₀ (D - μ))^[k] 0) atTop (𝓝 m) := by
  obtain ⟨h1, h2⟩ := hf.equations h
  rw [← sum_eq (ports L A₀).1 (ports L A₀).2.1] at hB
  have hm : m.PosSemidef := by
    rw [← hf.left, leftward_eq h hf.cavity]
    exact (ports_posSemidef h).1.add (hf.cavity.inv.posSemidef.mul_mul_conjTranspose_same _)
  have h2' := h2
  rw [← conjTranspose_conjTranspose (ports L A₀).2.2, conjTranspose_conjTranspose] at h2'
  obtain ⟨a, b⟩ := iterate_tendsto (Y := D - (ports L A₀).2.1) hf.cavity hf.cavity' (fixed_iff.1 h1) (fixed_iff.1 (by rw [conjTranspose_conjTranspose]; exact h2)) hB
    (by rwa [show D - (ports L A₀).2.1 - (D - m - (ports L A₀).2.1) = m by abel])
  have e : ∀ k, D - (fun μ => leftward L A₀ (D - μ))^[k] 0 - (ports L A₀).2.1 = (step (D - (ports L A₀).1 - (ports L A₀).2.1) (ports L A₀).2.2)^[k] (D - (ports L A₀).2.1) := fun k => by
    induction k with
    | zero => simp
    | succ k ih =>
      rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ← ih]
      refine leftward_step h ?_
      rw [ih]
      have := hf.cavity.add_posSemidef (a k); rwa [add_sub_cancel] at this
  have := (b.const_sub (D - (ports L A₀).2.1))
  rw [show D - (ports L A₀).2.1 - (D - m - (ports L A₀).2.1) = m by abel] at this
  refine this.congr fun k => ?_
  rw [← e]; abel

/-- The same in the other direction. -/
theorem rightward_tendsto (h : Good L A₀) (hf : Fixed L A₀ D m m') (hB : (D - m - m').PosDef) :
    Tendsto (fun k => (fun μ => rightward L A₀ (D - μ))^[k] 0) atTop (𝓝 m') := by
  obtain ⟨h1, h2⟩ := hf.equations h
  rw [← sum_eq (ports L A₀).1 (ports L A₀).2.1, add_comm (D - m - _)] at hB
  have hm : m'.PosSemidef := by
    rw [← hf.right, rightward_eq h hf.pos hf.cavity']
    exact (ports_posSemidef h).2.add (hf.cavity'.inv.posSemidef.conjTranspose_mul_mul_same _)
  obtain ⟨a, b⟩ := iterate_tendsto (R := (ports L A₀).2.2ᴴ) (Y := D - (ports L A₀).1) hf.cavity' hf.cavity (fixed_iff.1 (by rw [conjTranspose_conjTranspose]; exact h2))
    (by rw [conjTranspose_conjTranspose]; exact fixed_iff.1 h1) hB (by rwa [show D - (ports L A₀).1 - (D - m' - (ports L A₀).1) = m' by abel])
  have e : ∀ k, D - (fun μ => rightward L A₀ (D - μ))^[k] 0 - (ports L A₀).1 = (step (D - (ports L A₀).1 - (ports L A₀).2.1) (ports L A₀).2.2ᴴ)^[k] (D - (ports L A₀).1) := fun k => by
    induction k with
    | zero => simp
    | succ k ih =>
      rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ← ih]
      refine rightward_step h ?_
      rw [ih]
      have := hf.cavity'.add_posSemidef (a k); rwa [add_sub_cancel] at this
  have := (b.const_sub (D - (ports L A₀).1))
  rw [show D - (ports L A₀).1 - (D - m' - (ports L A₀).1) = m' by abel] at this
  refine this.congr fun k => ?_
  rw [← e]; abel

end Messages

end Lenticulum.VectorLoop
