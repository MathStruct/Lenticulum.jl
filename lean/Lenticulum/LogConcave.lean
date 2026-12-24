import Mathlib

/-!
# Log-concave measures and the Prékopa–Leindler inequality

Mathlib has neither. A measure is log-concave (Borell) if `μ(A)ᵃ μ(B)ᵇ ≤ μ(a A + b B)` for `a + b = 1`.
The definition needs no density, so it also covers laws on a subspace, a point mass among them.

* `IsLogConcave.prekopaLeindler`: the integral form, for every log-concave measure.
* `isLogConcave_volume`: Lebesgue measure is log-concave (the Brunn–Minkowski inequality).
* `isLogConcave_withDensity`, `isLogConcave_exp_neg`: so is a measure with a log-concave density, such as
  `exp(-V)` on a convex set for a convex `V`.
* `IsLogConcave.map`, `IsLogConcave.prod`: so are affine images and products.

The proof in one dimension is the usual one: `|A| + |B| ≤ |A + B|`, then the layer-cake formula. The step to
a general log-concave measure is one-dimensional again: the layers `u ↦ μ{f > eᵘ} eᵘ` satisfy the
hypothesis of the inequality on the line.
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal Pointwise NNReal

namespace Lenticulum

/-- A log-concave measure, in Borell's sense. Where `a A + b B` is not measurable, `μ` is its outer
measure. -/
def IsLogConcave {E : Type*} [AddCommMonoid E] [Module ℝ E] [MeasurableSpace E] (μ : Measure E) : Prop :=
  ∀ a b : ℝ, 0 < a → 0 < b → a + b = 1 → ∀ A B : Set E, MeasurableSet A → MeasurableSet B →
    μ A ^ a * μ B ^ b ≤ μ (a • A + b • B)

/-! ### One dimension -/

section Real

theorem volume_add_le_of_isCompact {K L : Set ℝ} (hK : IsCompact K) (hL : IsCompact L) (hK' : K.Nonempty)
    (hL' : L.Nonempty) : volume K + volume L ≤ volume (K + L) := by
  have hp := hK.sSup_mem hK'
  have hq := hL.sInf_mem hL'
  set p := sSup K
  set q := sInf L
  have h1 : volume ((fun x => x + q) '' K) = volume K := by
    rw [image_add_right, measure_preimage_add_right]
  have h2 : volume ((fun x => p + x) '' L) = volume L := by
    rw [image_add_left, measure_preimage_add]
  have h3 : volume ((fun x => x + q) '' K ∩ (fun x => p + x) '' L) = 0 := by
    refine measure_mono_null (t := {p + q}) ?_ (by simp)
    rintro x ⟨⟨k, hk, rfl⟩, ⟨l, hl, hx⟩⟩
    have hk' : k ≤ p := le_csSup hK.bddAbove hk
    have hl' : q ≤ l := csInf_le hL.bddBelow hl
    simp only [mem_singleton_iff] at hx ⊢
    linarith
  have hm : MeasurableSet ((fun x => p + x) '' L) := (hL.image (by fun_prop)).measurableSet
  rw [← h1, ← h2, ← measure_union_add_inter _ hm, h3, add_zero]
  refine measure_mono (union_subset ?_ ?_)
  · rintro _ ⟨k, hk, rfl⟩; exact add_mem_add hk hq
  · rintro _ ⟨l, hl, rfl⟩; exact add_mem_add hp hl

/-- The Brunn–Minkowski inequality on the line. -/
theorem volume_add_le {A B : Set ℝ} (hA : MeasurableSet A) (hB : MeasurableSet B) (hA' : A.Nonempty)
    (hB' : B.Nonempty) : volume A + volume B ≤ volume (A + B) := by
  obtain ⟨x, hx⟩ := hA'
  obtain ⟨y, hy⟩ := hB'
  rw [hA.measure_eq_iSup_isCompact, hB.measure_eq_iSup_isCompact]
  simp only [iSup_and']
  refine ENNReal.biSup_add_biSup_le' (p := fun K : Set ℝ => K ⊆ A ∧ IsCompact K)
    (q := fun K : Set ℝ => K ⊆ B ∧ IsCompact K) ⟨∅, empty_subset _, isCompact_empty⟩
    ⟨∅, empty_subset _, isCompact_empty⟩ fun K hK L hL => ?_
  calc volume K + volume L ≤ volume (insert x K) + volume (insert y L) := by
        gcongr <;> exact subset_insert _ _
    _ ≤ volume (insert x K + insert y L) :=
        volume_add_le_of_isCompact (hK.2.insert x) (hL.2.insert y) (insert_nonempty _ _) (insert_nonempty _ _)
    _ ≤ volume (A + B) := measure_mono (add_subset_add (insert_subset hx hK.1) (insert_subset hy hL.1))

/-- The layer-cake formula for functions with values in `[0, ∞]`. -/
theorem lintegral_eq_layers {α : Type*} [MeasurableSpace α] (μ : Measure α) [SFinite μ] {f : α → ℝ≥0∞}
    (hf : Measurable f) : ∫⁻ x, f x ∂μ = ∫⁻ t in Ioi (0 : ℝ), μ {x | ENNReal.ofReal t < f x} := by
  have hc : ∀ c : ℝ≥0∞, c = ∫⁻ t in Ioi (0 : ℝ), {t : ℝ | ENNReal.ofReal t < c}.indicator 1 t := fun c => by
    rw [lintegral_indicator_one (measurableSet_lt (by fun_prop) (by fun_prop)),
      Measure.restrict_apply (measurableSet_lt (by fun_prop) (by fun_prop))]
    rcases eq_or_ne c ∞ with rfl | hc
    · simp
    · have : {t : ℝ | ENNReal.ofReal t < c} ∩ Ioi 0 = Ioo 0 c.toReal := by
        ext t
        simp only [mem_inter_iff, mem_ofPred_eq, mem_Ioi, mem_Ioo]
        constructor
        · rintro ⟨h1, h2⟩; exact ⟨h2, (ENNReal.ofReal_lt_iff_lt_toReal h2.le hc).1 h1⟩
        · rintro ⟨h1, h2⟩; exact ⟨(ENNReal.ofReal_lt_iff_lt_toReal h1.le hc).2 h2, h1⟩
      rw [this, Real.volume_Ioo, sub_zero, ENNReal.ofReal_toReal hc]
  have hms : MeasurableSet {p : α × ℝ | ENNReal.ofReal p.2 < f p.1} := measurableSet_lt (by fun_prop) (by fun_prop)
  calc ∫⁻ x, f x ∂μ
      = ∫⁻ x : α, (∫⁻ t : ℝ in Ioi (0 : ℝ), {p : α × ℝ | ENNReal.ofReal p.2 < f p.1}.indicator 1 (x, t)) ∂μ :=
        lintegral_congr fun x => hc (f x)
    _ = ∫⁻ t : ℝ in Ioi (0 : ℝ), ∫⁻ x : α, {p : α × ℝ | ENNReal.ofReal p.2 < f p.1}.indicator 1 (x, t) ∂μ :=
        lintegral_lintegral_swap (f := fun x t => {p : α × ℝ | ENNReal.ofReal p.2 < f p.1}.indicator 1 (x, t))
          (measurable_one.indicator hms).aemeasurable
    _ = _ := lintegral_congr fun t => by
        rw [← lintegral_indicator_one (measurableSet_lt (by fun_prop) hf)]; rfl

theorem antitone_layers {α : Type*} [MeasurableSpace α] (μ : Measure α) (f : α → ℝ≥0∞) :
    Antitone fun t : ℝ => μ {x | ENNReal.ofReal t < f x} := fun _ _ hst =>
  measure_mono fun _ hx => (ENNReal.ofReal_le_ofReal hst).trans_lt hx

theorem rpow_mul_rpow_self {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) (c : ℝ≥0∞) :
    c ^ a * c ^ b = c := by
  rw [← ENNReal.rpow_add_of_nonneg _ _ ha.le hb.le, hab, ENNReal.rpow_one]

theorem rpow_mul_rpow_le {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) (x y : ℝ≥0∞) :
    x ^ a * y ^ b ≤ ENNReal.ofReal a * x + ENNReal.ofReal b * y := by
  have h := ENNReal.geom_mean_le_arith_mean2_weighted a.toNNReal b.toNNReal x y
    (by rw [← Real.toNNReal_add ha.le hb.le, hab, Real.toNNReal_one])
  rwa [Real.coe_toNNReal _ ha.le, Real.coe_toNNReal _ hb.le] at h

/-- The inequality on the line for functions with supremum 1. -/
theorem prekopaLeindler_real_normalised {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1)
    {f g h : ℝ → ℝ≥0∞} (hf : Measurable f) (hg : Measurable g) (hh : Measurable h) (hf1 : ∀ x, f x ≤ 1)
    (hg1 : ∀ x, g x ≤ 1) (hf2 : ∀ c < 1, ∃ x, c < f x) (hg2 : ∀ c < 1, ∃ x, c < g x)
    (hfg : ∀ x y, f x ^ a * g y ^ b ≤ h (a * x + b * y)) :
    ENNReal.ofReal a * (∫⁻ x, f x) + ENNReal.ofReal b * (∫⁻ x, g x) ≤ ∫⁻ x, h x := by
  rw [lintegral_eq_layers volume hf, lintegral_eq_layers volume hg, lintegral_eq_layers volume hh,
    ← lintegral_const_mul _ (antitone_layers _ _).measurable,
    ← lintegral_const_mul _ (antitone_layers _ _).measurable,
    ← lintegral_add_left ((antitone_layers _ _).measurable.const_mul _)]
  refine lintegral_mono fun t => ?_
  dsimp only
  rcases le_or_gt 1 (ENNReal.ofReal t) with ht | ht
  · have h1 : {x | ENNReal.ofReal t < f x} = ∅ :=
      eq_empty_of_forall_notMem fun x hx => (not_lt.2 ((hf1 x).trans ht)) hx
    have h2 : {x | ENNReal.ofReal t < g x} = ∅ :=
      eq_empty_of_forall_notMem fun x hx => (not_lt.2 ((hg1 x).trans ht)) hx
    simp [h1, h2]
  · have hv : ∀ {c : ℝ} (_ : 0 < c) (S : Set ℝ), ENNReal.ofReal c * volume S = volume (c • S) := fun hc S => by
      rw [Measure.addHaar_smul_of_nonneg _ hc.le]; simp
    rw [hv ha, hv hb]
    refine (volume_add_le ((measurableSet_lt measurable_const hf).const_smul₀ a)
      ((measurableSet_lt measurable_const hg).const_smul₀ b) (Set.Nonempty.smul_set (s := {x | ENNReal.ofReal t < f x}) (hf2 _ ht))
      (Set.Nonempty.smul_set (s := {x | ENNReal.ofReal t < g x}) (hg2 _ ht))).trans (measure_mono ?_)
    rintro _ ⟨_, ⟨x, hx, rfl⟩, _, ⟨y, hy, rfl⟩, rfl⟩
    refine lt_of_lt_of_le ?_ (hfg x y)
    rw [← rpow_mul_rpow_self ha hb hab (ENNReal.ofReal t)]
    exact ENNReal.mul_lt_mul (ENNReal.rpow_lt_rpow hx ha) (ENNReal.rpow_lt_rpow hy hb)

theorem prekopaLeindler_real_bounded {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1)
    {f g h : ℝ → ℝ≥0∞} (hf : Measurable f) (hg : Measurable g) (hh : Measurable h) {M : ℝ≥0∞} (hM : M ≠ ∞)
    (hf1 : ∀ x, f x ≤ M) (hg1 : ∀ x, g x ≤ M) (hfg : ∀ x y, f x ^ a * g y ^ b ≤ h (a * x + b * y)) :
    (∫⁻ x, f x) ^ a * (∫⁻ x, g x) ^ b ≤ ∫⁻ x, h x := by
  rcases eq_or_ne (⨆ x, f x) 0 with hF | hF
  · have : ∀ x, f x = 0 := fun x => nonpos_iff_eq_zero.1 (hF ▸ le_iSup f x)
    simp [this, ENNReal.zero_rpow_of_pos ha]
  rcases eq_or_ne (⨆ x, g x) 0 with hG | hG
  · have : ∀ x, g x = 0 := fun x => nonpos_iff_eq_zero.1 (hG ▸ le_iSup g x)
    simp [this, ENNReal.zero_rpow_of_pos hb]
  have hF' : (⨆ x, f x) ≠ ∞ := ne_top_of_le_ne_top hM (iSup_le hf1)
  have hG' : (⨆ x, g x) ≠ ∞ := ne_top_of_le_ne_top hM (iSup_le hg1)
  set F := ⨆ x, f x with hFd
  set G := ⨆ x, g x with hGd
  have hsup : ∀ {φ : ℝ → ℝ≥0∞} {S : ℝ≥0∞}, S = ⨆ x, φ x → S ≠ 0 → S ≠ ∞ → ∀ c < 1, ∃ x, c < S⁻¹ * φ x := by
    intro φ S hS h0 ht c hc
    have h1 : S * c < ⨆ x, φ x := by
      rw [← hS]; simpa using ENNReal.mul_lt_mul_right h0 ht hc
    obtain ⟨x, hx⟩ := lt_iSup_iff.1 h1
    refine ⟨x, ?_⟩
    rw [mul_comm, ← div_eq_mul_inv, ENNReal.lt_div_iff_mul_lt (.inl h0) (.inl ht), mul_comm]
    exact hx
  have key := prekopaLeindler_real_normalised ha hb hab (f := fun x => F⁻¹ * f x) (g := fun x => G⁻¹ * g x)
    (h := fun x => (F⁻¹ ^ a * G⁻¹ ^ b) * h x) (hf.const_mul _) (hg.const_mul _) (hh.const_mul _)
    (fun x => by rw [← ENNReal.inv_mul_cancel hF hF']; gcongr; exact le_iSup f x)
    (fun x => by rw [← ENNReal.inv_mul_cancel hG hG']; gcongr; exact le_iSup g x)
    (hsup hFd hF hF') (hsup hGd hG hG') (fun x y => by
      rw [ENNReal.mul_rpow_of_nonneg _ _ ha.le, ENNReal.mul_rpow_of_nonneg _ _ hb.le, mul_mul_mul_comm]
      gcongr; exact hfg x y)
  replace key := (rpow_mul_rpow_le ha hb hab (∫⁻ x, F⁻¹ * f x) (∫⁻ x, G⁻¹ * g x)).trans key
  rw [lintegral_const_mul _ hf, lintegral_const_mul _ hg, lintegral_const_mul _ hh,
    ENNReal.mul_rpow_of_nonneg _ _ ha.le, ENNReal.mul_rpow_of_nonneg _ _ hb.le, mul_mul_mul_comm] at key
  refine (ENNReal.mul_le_mul_iff_right ?_ ?_).1 key
  · exact mul_ne_zero (ENNReal.rpow_pos (ENNReal.inv_pos.2 hF') (ENNReal.inv_ne_top.2 hF)).ne'
      (ENNReal.rpow_pos (ENNReal.inv_pos.2 hG') (ENNReal.inv_ne_top.2 hG)).ne'
  · exact ENNReal.mul_ne_top (ENNReal.rpow_ne_top_of_nonneg ha.le (ENNReal.inv_ne_top.2 hF))
      (ENNReal.rpow_ne_top_of_nonneg hb.le (ENNReal.inv_ne_top.2 hG))

/-- **The Prékopa–Leindler inequality** on the line. -/
theorem prekopaLeindler_real {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1)
    {f g h : ℝ → ℝ≥0∞} (hf : Measurable f) (hg : Measurable g) (hh : Measurable h)
    (hfg : ∀ x y, f x ^ a * g y ^ b ≤ h (a * x + b * y)) :
    (∫⁻ x, f x) ^ a * (∫⁻ x, g x) ^ b ≤ ∫⁻ x, h x := by
  rcases eq_or_ne (∫⁻ x, f x) 0 with hF | hF
  · simp [hF, ENNReal.zero_rpow_of_pos ha]
  rcases eq_or_ne (∫⁻ x, g x) 0 with hG | hG
  · simp [hG, ENNReal.zero_rpow_of_pos hb]
  have hlim : ∀ {φ : ℝ → ℝ≥0∞}, Measurable φ →
      Tendsto (fun n : ℕ => ∫⁻ x, min (φ x) n) atTop (𝓝 (∫⁻ x, φ x)) := fun {φ} hφ => by
    refine lintegral_tendsto_of_tendsto_of_monotone (fun n => (hφ.min measurable_const).aemeasurable)
      (.of_forall fun x m n hmn => min_le_min_left _ (by exact_mod_cast hmn)) (.of_forall fun x => ?_)
    simpa using (tendsto_const_nhds (x := φ x)).min ENNReal.tendsto_nat_nhds_top
  refine le_of_tendsto (ENNReal.Tendsto.mul ((hlim hf).ennrpow_const a) (.inl ?_) ((hlim hg).ennrpow_const b)
    (.inl ?_)) (.of_forall fun n => prekopaLeindler_real_bounded ha hb hab (hf.min measurable_const)
      (hg.min measurable_const) hh (ENNReal.natCast_ne_top n) (fun _ => min_le_right _ _)
      (fun _ => min_le_right _ _) fun x y => le_trans ?_ (hfg x y))
  · simpa [ENNReal.rpow_eq_zero_iff, ha, ha.le, not_lt.2 ha.le] using hF
  · simpa [ENNReal.rpow_eq_zero_iff, hb, hb.le, not_lt.2 hb.le] using hG
  · gcongr <;> exact min_le_left _ _

end Real

/-! ### Log-concave measures -/

section General

variable {E : Type*} [AddCommGroup E] [Module ℝ E] [MeasurableSpace E] {μ : Measure E}

omit [AddCommGroup E] [Module ℝ E] in
/-- The layer-cake formula in exponential coordinates. -/
theorem lintegral_eq_exp_layers (μ : Measure E) [SFinite μ] {f : E → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ x, f x ∂μ =
      ∫⁻ u : ℝ, ENNReal.ofReal (Real.exp u) * μ {x | ENNReal.ofReal (Real.exp u) < f x} := by
  rw [lintegral_eq_layers μ hf, ← Real.range_exp, ← image_univ,
    lintegral_image_eq_lintegral_abs_deriv_mul MeasurableSet.univ
      (fun x _ => (Real.hasDerivAt_exp x).hasDerivWithinAt) Real.exp_injective.injOn, Measure.restrict_univ]
  simp only [Real.abs_exp]

/-- **The Prékopa–Leindler inequality** for a log-concave measure. -/
theorem IsLogConcave.prekopaLeindler [SFinite μ] (hμ : IsLogConcave μ) {a b : ℝ} (ha : 0 < a) (hb : 0 < b)
    (hab : a + b = 1) {f g h : E → ℝ≥0∞} (hf : Measurable f) (hg : Measurable g) (hh : Measurable h)
    (hfg : ∀ x y, f x ^ a * g y ^ b ≤ h (a • x + b • y)) :
    (∫⁻ x, f x ∂μ) ^ a * (∫⁻ x, g x ∂μ) ^ b ≤ ∫⁻ x, h x ∂μ := by
  have hm : ∀ φ : E → ℝ≥0∞, Measurable fun u : ℝ =>
      ENNReal.ofReal (Real.exp u) * μ {x | ENNReal.ofReal (Real.exp u) < φ x} := fun φ =>
    (by fun_prop : Measurable fun u : ℝ => ENNReal.ofReal (Real.exp u)).mul
      ((antitone_layers μ φ).comp_monotone Real.exp_monotone).measurable
  rw [lintegral_eq_exp_layers μ hf, lintegral_eq_exp_layers μ hg, lintegral_eq_exp_layers μ hh]
  refine prekopaLeindler_real ha hb hab (hm f) (hm g) (hm h) fun u v => ?_
  have he : ENNReal.ofReal (Real.exp u) ^ a * ENNReal.ofReal (Real.exp v) ^ b =
      ENNReal.ofReal (Real.exp (a * u + b * v)) := by
    rw [ENNReal.ofReal_rpow_of_pos (Real.exp_pos u), ENNReal.ofReal_rpow_of_pos (Real.exp_pos v),
      ← ENNReal.ofReal_mul (by positivity), ← Real.exp_mul, ← Real.exp_mul, ← Real.exp_add]
    ring_nf
  rw [ENNReal.mul_rpow_of_nonneg _ _ ha.le, ENNReal.mul_rpow_of_nonneg _ _ hb.le, mul_mul_mul_comm, he]
  gcongr
  refine (hμ a b ha hb hab _ _ (measurableSet_lt measurable_const hf)
    (measurableSet_lt measurable_const hg)).trans (measure_mono ?_)
  rintro _ ⟨_, ⟨x, hx, rfl⟩, _, ⟨y, hy, rfl⟩, rfl⟩
  refine lt_of_lt_of_le ?_ (hfg x y)
  rw [← he]
  exact ENNReal.mul_lt_mul (ENNReal.rpow_lt_rpow hx ha) (ENNReal.rpow_lt_rpow hy hb)

/-- The integral form implies the definition. -/
theorem isLogConcave_of_prekopaLeindler
    (H : ∀ a b : ℝ, 0 < a → 0 < b → a + b = 1 → ∀ f g h : E → ℝ≥0∞, Measurable f → Measurable g →
      Measurable h → (∀ x y, f x ^ a * g y ^ b ≤ h (a • x + b • y)) →
      (∫⁻ x, f x ∂μ) ^ a * (∫⁻ x, g x ∂μ) ^ b ≤ ∫⁻ x, h x ∂μ) : IsLogConcave μ := by
  intro a b ha hb hab A B hA hB
  have hC := measurableSet_toMeasurable μ (a • A + b • B)
  have h := H a b ha hb hab (A.indicator 1) (B.indicator 1) ((toMeasurable μ (a • A + b • B)).indicator 1)
    (measurable_one.indicator hA) (measurable_one.indicator hB) (measurable_one.indicator hC) fun x y => by
      by_cases hx : x ∈ A
      · by_cases hy : y ∈ B
        · have : a • x + b • y ∈ toMeasurable μ (a • A + b • B) :=
            subset_toMeasurable _ _ (add_mem_add (smul_mem_smul_set hx) (smul_mem_smul_set hy))
          simp [hx, hy, this]
        · simp [hy, ENNReal.zero_rpow_of_pos hb]
      · simp [hx, ENNReal.zero_rpow_of_pos ha]
  rwa [lintegral_indicator_one hA, lintegral_indicator_one hB, lintegral_indicator_one hC,
    measure_toMeasurable] at h

/-- A log-concave density `p` with respect to a log-concave measure gives a log-concave measure. -/
theorem isLogConcave_withDensity [SFinite μ] (hμ : IsLogConcave μ) {p : E → ℝ≥0∞} (hp : Measurable p)
    (hpc : ∀ a b : ℝ, 0 < a → 0 < b → a + b = 1 → ∀ x y, p x ^ a * p y ^ b ≤ p (a • x + b • y)) :
    IsLogConcave (μ.withDensity p) := by
  refine isLogConcave_of_prekopaLeindler fun a b ha hb hab f g h hf hg hh hfg => ?_
  rw [lintegral_withDensity_eq_lintegral_mul _ hp hf, lintegral_withDensity_eq_lintegral_mul _ hp hg,
    lintegral_withDensity_eq_lintegral_mul _ hp hh]
  refine hμ.prekopaLeindler ha hb hab (hp.mul hf) (hp.mul hg) (hp.mul hh) fun x y => ?_
  simp only [Pi.mul_apply]
  rw [ENNReal.mul_rpow_of_nonneg _ _ ha.le, ENNReal.mul_rpow_of_nonneg _ _ hb.le, mul_mul_mul_comm]
  exact mul_le_mul' (hpc a b ha hb hab x y) (hfg x y)

variable {E' : Type*} [AddCommGroup E'] [Module ℝ E'] [MeasurableSpace E']

/-- The image under an affine map, onto a subspace for instance. -/
theorem IsLogConcave.map (hμ : IsLogConcave μ) (L : E →ᵃ[ℝ] E') (hL : Measurable L) :
    IsLogConcave (μ.map L) := by
  intro a b ha hb hab A B hA hB
  rw [Measure.map_apply hL hA, Measure.map_apply hL hB]
  refine (hμ a b ha hb hab _ _ (hL hA) (hL hB)).trans
    ((measure_mono ?_).trans (Measure.le_map_apply hL.aemeasurable _))
  rintro _ ⟨_, ⟨x, hx, rfl⟩, _, ⟨y, hy, rfl⟩, rfl⟩
  exact ⟨_, ⟨L x, hx, rfl⟩, _, ⟨L y, hy, rfl⟩, (Convex.combo_affine_apply hab).symm⟩

theorem IsLogConcave.prod {ν : Measure E'} [SFinite μ] [SFinite ν] (hμ : IsLogConcave μ)
    (hν : IsLogConcave ν) : IsLogConcave (μ.prod ν) := by
  refine isLogConcave_of_prekopaLeindler fun a b ha hb hab f g h hf hg hh hfg => ?_
  rw [lintegral_prod _ hf.aemeasurable, lintegral_prod _ hg.aemeasurable, lintegral_prod _ hh.aemeasurable]
  exact hμ.prekopaLeindler ha hb hab hf.lintegral_prod_right' hg.lintegral_prod_right'
    hh.lintegral_prod_right' fun x y => hν.prekopaLeindler ha hb hab (by fun_prop) (by fun_prop) (by fun_prop)
      fun x' y' => hfg (x, x') (y, y')

end General

/-- A point mass is log-concave. -/
theorem isLogConcave_dirac {E : Type*} [AddCommGroup E] [Module ℝ E] [MeasurableSpace E] (x : E) :
    IsLogConcave (Measure.dirac x) := by
  intro a b ha hb hab A B hA hB
  rw [Measure.dirac_apply' _ hA, Measure.dirac_apply' _ hB]
  by_cases hxA : x ∈ A
  · by_cases hxB : x ∈ B
    · have : x ∈ a • A + b • B :=
        ⟨_, ⟨x, hxA, rfl⟩, _, ⟨x, hxB, rfl⟩, by simp [← add_smul, hab]⟩
      rw [Measure.dirac_apply_of_mem this]; simp [hxA, hxB]
    · simp [hxB, ENNReal.zero_rpow_of_pos hb]
  · simp [hxA, ENNReal.zero_rpow_of_pos ha]

theorem isLogConcave_volume_real : IsLogConcave (volume : Measure ℝ) :=
  isLogConcave_of_prekopaLeindler fun _ _ ha hb hab _ _ _ hf hg hh hfg =>
    prekopaLeindler_real ha hb hab hf hg hh hfg

theorem isLogConcave_volume_fin : ∀ n : ℕ, IsLogConcave (volume : Measure (Fin n → ℝ))
  | 0 => by
    rw [Measure.volume_pi_eq_dirac 0]; exact isLogConcave_dirac 0
  | n + 1 => by
    have h := (volume_preserving_piFinSuccAbove (fun _ : Fin (n + 1) => ℝ) 0).symm
    rw [← h.map_eq]
    let L : ℝ × (Fin n → ℝ) →ₗ[ℝ] (Fin (n + 1) → ℝ) :=
      { toFun := fun p => Fin.cons p.1 p.2
        map_add' := fun p q => by ext i; refine Fin.cases ?_ (fun j => ?_) i <;> simp
        map_smul' := fun c p => by ext i; refine Fin.cases ?_ (fun j => ?_) i <;> simp }
    have hL : ⇑(MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n + 1) => ℝ) 0).symm = L.toAffineMap := by
      ext p i; refine Fin.cases ?_ (fun j => ?_) i <;> simp [L, MeasurableEquiv.piFinSuccAbove]
    have hm := h.measurable
    rw [hL] at hm ⊢
    exact (isLogConcave_volume_real.prod (isLogConcave_volume_fin n)).map _ hm

section Volume

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E]

/-- **Lebesgue measure is log-concave**: the Brunn–Minkowski inequality in its multiplicative form. -/
theorem isLogConcave_volume : IsLogConcave (volume : Measure E) := by
  have h1 := (EuclideanSpace.volume_preserving_symm_measurableEquiv_toLp (Fin (Module.finrank ℝ E))).symm
  have h2 := (stdOrthonormalBasis ℝ E).measurePreserving_repr_symm
  have h := h2.comp h1
  rw [← h.map_eq]
  exact (isLogConcave_volume_fin _).map
    (((stdOrthonormalBasis ℝ E).repr.symm.toLinearEquiv.toLinearMap.comp
      (WithLp.linearEquiv 2 ℝ (Fin (Module.finrank ℝ E) → ℝ)).symm.toLinearMap).toAffineMap) h.measurable

/-- **A density `exp(-V)` on a convex set, with `V` convex, is log-concave.** With `V = 0` this is the
uniform law, with a quadratic `V` a Gaussian. The factor `c` normalises it. -/
theorem isLogConcave_exp_neg {K : Set E} (hK : Convex ℝ K) (hKm : MeasurableSet K) {V : E → ℝ}
    (hV : ConvexOn ℝ K V) (hVm : Measurable V) (c : ℝ≥0∞) :
    IsLogConcave (c • volume.withDensity (K.indicator fun x => ENNReal.ofReal (Real.exp (-V x))) : Measure E) := by
  have h : IsLogConcave (volume.withDensity (K.indicator fun x => ENNReal.ofReal (Real.exp (-V x))) :
      Measure E) := by
    refine isLogConcave_withDensity isLogConcave_volume ((by fun_prop : Measurable _).indicator hKm)
      fun a b ha hb hab x y => ?_
    by_cases hx : x ∈ K
    · by_cases hy : y ∈ K
      · rw [indicator_of_mem hx, indicator_of_mem hy, indicator_of_mem (hK hx hy ha.le hb.le hab),
          ENNReal.ofReal_rpow_of_pos (Real.exp_pos _), ENNReal.ofReal_rpow_of_pos (Real.exp_pos _),
          ← ENNReal.ofReal_mul (by positivity), ← Real.exp_mul, ← Real.exp_mul, ← Real.exp_add]
        refine ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 ?_)
        have := hV.2 hx hy ha.le hb.le hab
        simp only [smul_eq_mul] at this
        linarith
      · simp [hy, ENNReal.zero_rpow_of_pos hb]
    · simp [hx, ENNReal.zero_rpow_of_pos ha]
  intro a b ha hb hab A B hA hB
  simp only [smul_apply, smul_eq_mul]
  rw [ENNReal.mul_rpow_of_nonneg _ _ ha.le, ENNReal.mul_rpow_of_nonneg _ _ hb.le, mul_mul_mul_comm,
    rpow_mul_rpow_self ha hb hab]
  gcongr
  exact h a b ha hb hab A B hA hB

end Volume

end Lenticulum
