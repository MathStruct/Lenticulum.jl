import Lenticulum.Persistence

/-!
# Persistence of all answers, uniformly over the queries

Vault note: `Universal Approximation for Implicit Diffusion Learners`, §1 (regularity) and Lemma 1.

The compact set `Q` of query data is the compact space `P`; `Y` is the answer window. The note asks for
the residuals to be close on a neighbourhood `W` of `Q × Y`; closeness on `Q × Y` is enough, because
the answers stay a fixed distance inside `Y`. `Conditioned μ J` says that `σ_min(J)` and
`|λ_min(sym J)|` are at least `μ`, without naming singular values or eigenvalues.
-/

open Metric Set Filter Topology
open scoped InnerProductSpace

namespace Lenticulum

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- `λ_min(sym J) > 0`: the flag `stable` of `implicit_infer`. -/
def IsStable (J : V →L[ℝ] V) : Prop := ∃ m > 0, ∀ x, m * ‖x‖ ^ 2 ≤ ⟪x, J x⟫_ℝ

/-- `σ_min(J) ≥ μ`, and `λ_min(sym J) ≥ μ` or `λ_min(sym J) ≤ -μ`. -/
def Conditioned (μ : ℝ) (J : V →L[ℝ] V) : Prop :=
  (∀ x, μ * ‖x‖ ≤ ‖J x‖) ∧
    ((∀ x, μ * ‖x‖ ^ 2 ≤ ⟪x, J x⟫_ℝ) ∨ ∃ x ≠ 0, ⟪x, J x⟫_ℝ ≤ -μ * ‖x‖ ^ 2)

theorem Conditioned.mono {μ ν : ℝ} {J : V →L[ℝ] V} (h : Conditioned μ J) (hν : ν ≤ μ) :
    Conditioned ν J := by
  refine ⟨fun x => (by gcongr : ν * ‖x‖ ≤ μ * ‖x‖).trans (h.1 x), h.2.imp (fun h x => ?_) ?_⟩
  · exact (by gcongr : ν * ‖x‖ ^ 2 ≤ μ * ‖x‖ ^ 2).trans (h x)
  · rintro ⟨x, hx, h⟩
    exact ⟨x, hx, h.trans (by gcongr)⟩

/-- Half of the conditioning survives a perturbation of size `μ/2`. -/
theorem Conditioned.of_near {μ : ℝ} {J J' : V →L[ℝ] V} (h : Conditioned μ J) (hJ : ‖J' - J‖ ≤ μ / 2) :
    Conditioned (μ / 2) J' := by
  refine ⟨fun x => ?_, h.2.imp (fun hs => stable_of_near hJ hs) ?_⟩
  · have h1 : ‖J x‖ ≤ ‖J' x‖ + ‖(J' - J) x‖ := by
      have : J x = J' x - (J' - J) x := by simp
      rw [this]; exact norm_sub_le _ _
    linarith [h.1 x, (J' - J).le_of_opNorm_le hJ x]
  · rintro ⟨x, hx, h⟩
    exact ⟨x, hx, unstable_of_near hJ h⟩

/-- Near a conditioned derivative stability does not change. -/
theorem Conditioned.isStable_iff {μ : ℝ} (hμ : 0 < μ) {J J' : V →L[ℝ] V} (h : Conditioned μ J)
    (hJ : ‖J' - J‖ ≤ μ / 2) : IsStable J ↔ IsStable J' := by
  rcases h.2 with hs | ⟨x, hx, hu⟩
  · exact ⟨fun _ => ⟨μ / 2, by positivity, stable_of_near hJ hs⟩, fun _ => ⟨μ, hμ, hs⟩⟩
  · have hx' : 0 < ‖x‖ ^ 2 := by positivity
    have hu' := unstable_of_near hJ hu
    constructor
    · rintro ⟨m, hm, hs⟩; nlinarith [hs x, mul_pos hm hx', mul_pos hμ hx']
    · rintro ⟨m, hm, hs⟩; nlinarith [hs x, mul_pos hm hx', mul_pos hμ hx']

/-- (R1) at one answer: an invertible derivative with `λ_min(sym J) ≠ 0` is conditioned. -/
theorem exists_conditioned (J : V ≃L[ℝ] V)
    (h : IsStable (J : V →L[ℝ] V) ∨ ∃ x, ⟪x, J x⟫_ℝ < 0) : ∃ μ > 0, Conditioned μ (J : V →L[ℝ] V) := by
  obtain ⟨a, ha, hJ⟩ : ∃ a > 0, ∀ x, a * ‖x‖ ≤ ‖J x‖ := by
    set b := ‖(J.symm : V →L[ℝ] V)‖ + 1
    have hb : 0 < b := by positivity
    refine ⟨b⁻¹, by positivity, fun x => ?_⟩
    rw [inv_mul_le_iff₀ hb]
    calc ‖x‖ = ‖(J.symm : V →L[ℝ] V) (J x)‖ := by simp
      _ ≤ ‖(J.symm : V →L[ℝ] V)‖ * ‖J x‖ := ContinuousLinearMap.le_opNorm _ _
      _ ≤ b * ‖J x‖ := by gcongr; simp [b]
  rcases h with ⟨m, hm, hs⟩ | ⟨x, hx⟩
  · refine ⟨min a m, lt_min ha hm, fun x => ?_, Or.inl fun x => ?_⟩
    · exact (by gcongr; exact min_le_left _ _ : min a m * ‖x‖ ≤ a * ‖x‖).trans (hJ x)
    · exact (by gcongr; exact min_le_right _ _ : min a m * ‖x‖ ^ 2 ≤ m * ‖x‖ ^ 2).trans (hs x)
  · have hx0 : x ≠ 0 := by rintro rfl; simp at hx
    have hx' : 0 < ‖x‖ ^ 2 := by positivity
    set m := -⟪x, J x⟫_ℝ / ‖x‖ ^ 2 with hm
    have hm0 : 0 < m := div_pos (by linarith) hx'
    have hme : m * ‖x‖ ^ 2 = -⟪x, J x⟫_ℝ := by rw [hm]; field_simp
    refine ⟨min a m, lt_min ha hm0, fun x => ?_, Or.inr ⟨x, hx0, ?_⟩⟩
    · exact (by gcongr; exact min_le_left _ _ : min a m * ‖x‖ ≤ a * ‖x‖).trans (hJ x)
    · have : min a m * ‖x‖ ^ 2 ≤ m * ‖x‖ ^ 2 := by gcongr; exact min_le_right _ _
      change ⟪x, J x⟫_ℝ ≤ _
      linarith

/-- A conditioned derivative in finite dimension is invertible, with inverse at most `μ⁻¹`. -/
theorem Conditioned.exists_equiv [FiniteDimensional ℝ V] {μ : ℝ} (hμ : 0 < μ) {J : V →L[ℝ] V}
    (h : Conditioned μ J) :
    ∃ J₀ : V ≃L[ℝ] V, (J₀ : V →L[ℝ] V) = J ∧ ‖(J₀.symm : V →L[ℝ] V)‖ ≤ μ⁻¹ := by
  have hinj : Function.Injective (J : V →ₗ[ℝ] V) := by
    rw [injective_iff_map_eq_zero]
    intro x hx
    have h1 := h.1 x
    have hx' : J x = 0 := hx
    rw [hx', norm_zero] at h1
    exact norm_eq_zero.1 (le_antisymm (by nlinarith [norm_nonneg x]) (norm_nonneg x))
  let J₀ := (LinearEquiv.ofInjectiveEndo (J : V →ₗ[ℝ] V) hinj).toContinuousLinearEquiv
  have hJ : (J₀ : V →L[ℝ] V) = J := by ext x; rfl
  refine ⟨J₀, hJ, ContinuousLinearMap.opNorm_le_bound _ (by positivity) fun x => ?_⟩
  have h1 := h.1 (J₀.symm x)
  have h2 : J (J₀.symm x) = x := by rw [← hJ]; simp
  rw [h2] at h1
  rw [inv_mul_eq_div, le_div_iff₀ hμ, mul_comm]
  exact h1

variable {P : Type*} [TopologicalSpace P] {r r₁ : P → V → V} {r' r₁' : P → V → V →L[ℝ] V} {Y : Set V}

/-- (R1), uniformly: the answers of a compact family have a common conditioning `μ`. -/
theorem exists_uniform_conditioned [CompactSpace P] (hY : IsCompact Y)
    (hr : ContinuousOn (fun q : P × V => r q.1 q.2) (univ ×ˢ Y))
    (hr' : ContinuousOn (fun q : P × V => r' q.1 q.2) (univ ×ˢ Y))
    (h1 : ∀ p, ∀ y ∈ Y, r p y = 0 → ∃ μ > 0, Conditioned μ (r' p y)) :
    ∃ μ > 0, ∀ p, ∀ y ∈ Y, r p y = 0 → Conditioned μ (r' p y) := by
  have hK : IsCompact ((univ : Set P) ×ˢ Y) := isCompact_univ.prod hY
  have hZ : IsCompact (((univ : Set P) ×ˢ Y) ∩ {q | r q.1 q.2 = 0}) := by
    obtain ⟨T, hT, hTe⟩ := continuousOn_iff_isClosed.1 hr {0} isClosed_singleton
    have : ((univ : Set P) ×ˢ Y) ∩ {q | r q.1 q.2 = 0} = T ∩ (univ ×ˢ Y) := by
      rw [← hTe, inter_comm]; rfl
    rw [this]; exact hK.inter_left hT
  have key : ∃ μ > 0, ∀ q ∈ ((univ : Set P) ×ˢ Y) ∩ {q | r q.1 q.2 = 0},
      Conditioned μ (r' q.1 q.2) := by
    refine hZ.induction_on (p := fun S => ∃ μ > 0, ∀ q ∈ S, Conditioned μ (r' q.1 q.2))
      ⟨1, one_pos, by simp⟩ ?_ ?_ ?_
    · rintro S T hST ⟨μ, hμ, h⟩; exact ⟨μ, hμ, fun q hq => h q (hST hq)⟩
    · rintro S T ⟨μ, hμ, h⟩ ⟨ν, hν, h'⟩
      refine ⟨min μ ν, lt_min hμ hν, fun q hq => ?_⟩
      rcases hq with hq | hq
      · exact (h q hq).mono (min_le_left _ _)
      · exact (h' q hq).mono (min_le_right _ _)
    · rintro q ⟨hq, hq0⟩
      obtain ⟨μ, hμ, h⟩ := h1 q.1 q.2 hq.2 hq0
      have hn : ∀ᶠ q' in 𝓝[univ ×ˢ Y] q, ‖r' q'.1 q'.2 - r' q.1 q.2‖ < μ / 2 := by
        have := (hr' q hq).eventually (ball_mem_nhds _ (half_pos hμ))
        simpa [dist_eq_norm] using this
      exact ⟨_, nhdsWithin_mono q inter_subset_left hn, μ / 2, half_pos hμ,
        fun q' hq' => h.of_near (le_of_lt hq')⟩
  obtain ⟨μ, hμ, h⟩ := key
  exact ⟨μ, hμ, fun p y hy h0 => h (p, y) ⟨⟨mem_univ _, hy⟩, h0⟩⟩

section Radius

variable {μ : ℝ}

/-- Around each answer there is a neighbourhood of queries and a radius on which `∂r` moves little. -/
private theorem local_radius (hμ : 0 < μ)
    (hr' : ContinuousOn (fun q : P × V => r' q.1 q.2) (univ ×ˢ Y)) {p : P} {y : V}
    (hy : y ∈ interior Y) :
    ∃ U ∈ 𝓝 p, ∃ s > 0, closedBall y (2 * s) ⊆ interior Y ∧
      ∀ p' ∈ U, ∀ y' ∈ closedBall y (2 * s), ‖r' p' y' - r' p y‖ ≤ μ / 8 := by
  have hn : (univ : Set P) ×ˢ Y ∈ 𝓝 (p, y) :=
    prod_mem_nhds univ_mem (mem_interior_iff_mem_nhds.1 hy)
  have hc := (hr'.continuousAt hn).eventually (ball_mem_nhds _ (by positivity : 0 < μ / 8))
  obtain ⟨U, hU, T, hT, hUT⟩ := mem_nhds_prod_iff.1 hc
  obtain ⟨e, he, heT⟩ := nhds_basis_closedBall.mem_iff.1
    (inter_mem hT (isOpen_interior.mem_nhds hy))
  refine ⟨U, hU, e / 2, half_pos he, ?_, fun p' hp' y' hy' => ?_⟩
  · rw [mul_div_cancel₀ e two_ne_zero]; exact heT.trans inter_subset_right
  · rw [mul_div_cancel₀ e two_ne_zero] at hy'
    have : (p', y') ∈ U ×ˢ T := ⟨hp', (heT hy').1⟩
    have := hUT this
    rw [← dist_eq_norm]
    exact le_of_lt this

/-- The radius `r₀` of the note: balls around the answers stay inside `Y`, and `∂r` varies by at most
`μ/4` on them. -/
private theorem exists_radius [CompactSpace P] (hμ : 0 < μ) (hY : IsCompact Y)
    (hr : ContinuousOn (fun q : P × V => r q.1 q.2) (univ ×ˢ Y))
    (hr' : ContinuousOn (fun q : P × V => r' q.1 q.2) (univ ×ˢ Y))
    (h2 : ∀ p, ∀ y ∈ Y, r p y = 0 → y ∈ interior Y) :
    ∃ r₀ > 0, ∀ p, ∀ y ∈ Y, r p y = 0 → closedBall y r₀ ⊆ interior Y ∧
      ∀ y' ∈ closedBall y r₀, ‖r' p y' - r' p y‖ ≤ μ / 4 := by
  have hK : IsCompact ((univ : Set P) ×ˢ Y) := isCompact_univ.prod hY
  have key : ∃ r₀ > 0, ∀ q ∈ (univ : Set P) ×ˢ Y, r q.1 q.2 = 0 → closedBall q.2 r₀ ⊆ interior Y ∧
      ∀ y' ∈ closedBall q.2 r₀, ‖r' q.1 y' - r' q.1 q.2‖ ≤ μ / 4 := by
    refine hK.induction_on (p := fun S => ∃ r₀ > 0, ∀ q ∈ S, r q.1 q.2 = 0 →
      closedBall q.2 r₀ ⊆ interior Y ∧ ∀ y' ∈ closedBall q.2 r₀, ‖r' q.1 y' - r' q.1 q.2‖ ≤ μ / 4)
      ⟨1, one_pos, by simp⟩ ?_ ?_ ?_
    · rintro S T hST ⟨a, ha, h⟩; exact ⟨a, ha, fun q hq => h q (hST hq)⟩
    · rintro S T ⟨a, ha, h⟩ ⟨b, hb, h'⟩
      refine ⟨min a b, lt_min ha hb, fun q hq h0 => ?_⟩
      rcases hq with hq | hq
      · have hs := closedBall_subset_closedBall (x := q.2) (min_le_left a b)
        exact ⟨hs.trans (h q hq h0).1, fun y hy => (h q hq h0).2 y (hs hy)⟩
      · have hs := closedBall_subset_closedBall (x := q.2) (min_le_right a b)
        exact ⟨hs.trans (h' q hq h0).1, fun y hy => (h' q hq h0).2 y (hs hy)⟩
    · rintro ⟨p, y⟩ hq
      by_cases h0 : r p y = 0
      · obtain ⟨U, hU, s, hs, hsub, hn⟩ := local_radius hμ hr' (h2 p y hq.2 h0)
        refine ⟨U ×ˢ closedBall y s, mem_nhdsWithin_of_mem_nhds
          (prod_mem_nhds hU (closedBall_mem_nhds y hs)), s, hs, fun q' hq' _ => ?_⟩
        have hb : closedBall q'.2 s ⊆ closedBall y (2 * s) :=
          closedBall_subset_closedBall' (by linarith [mem_closedBall.1 hq'.2])
        refine ⟨hb.trans hsub, fun y' hy' => ?_⟩
        have a1 := hn q'.1 hq'.1 y' (hb hy')
        have a2 := hn q'.1 hq'.1 q'.2 (hb (mem_closedBall_self hs.le))
        calc _ = ‖(r' q'.1 y' - r' p y) - (r' q'.1 q'.2 - r' p y)‖ := by congr 1; abel
          _ ≤ _ := norm_sub_le _ _
          _ ≤ μ / 4 := by linarith
      · have : ∀ᶠ q' in 𝓝[univ ×ˢ Y] (p, y), r q'.1 q'.2 ≠ 0 := (hr (p, y) hq).eventually_ne h0
        exact ⟨_, this, 1, one_pos, fun q' hq' h => absurd h hq'⟩
  obtain ⟨r₀, h0, h⟩ := key
  exact ⟨r₀, h0, fun p y hy hz => h (p, y) ⟨mem_univ _, hy⟩ hz⟩

/-- Step 4 of the note: away from the answers the residual is bounded below. -/
private theorem exists_lower_bound [CompactSpace P] [FiniteDimensional ℝ V] (hμ : 0 < μ)
    (hY : IsCompact Y)
    (hr : ContinuousOn (fun q : P × V => r q.1 q.2) (univ ×ˢ Y))
    (hr' : ContinuousOn (fun q : P × V => r' q.1 q.2) (univ ×ˢ Y))
    (hd : ∀ p, ∀ y ∈ interior Y, HasFDerivAt (r p) (r' p y) y)
    (h1 : ∀ p, ∀ y ∈ Y, r p y = 0 → Conditioned μ (r' p y))
    (h2 : ∀ p, ∀ y ∈ Y, r p y = 0 → y ∈ interior Y) {r₀ : ℝ} (hr₀ : 0 < r₀) :
    ∃ c > 0, ∀ p, ∀ y ∈ Y, ‖r p y‖ < c → ∃ y₀ ∈ Y, r p y₀ = 0 ∧ dist y y₀ < r₀ := by
  have hK : IsCompact ((univ : Set P) ×ˢ Y) := isCompact_univ.prod hY
  have key : ∃ c > 0, ∀ q ∈ (univ : Set P) ×ˢ Y, ‖r q.1 q.2‖ < c →
      ∃ y₀ ∈ Y, r q.1 y₀ = 0 ∧ dist q.2 y₀ < r₀ := by
    refine hK.induction_on (p := fun S => ∃ c > 0, ∀ q ∈ S, ‖r q.1 q.2‖ < c →
      ∃ y₀ ∈ Y, r q.1 y₀ = 0 ∧ dist q.2 y₀ < r₀) ⟨1, one_pos, by simp⟩ ?_ ?_ ?_
    · rintro S T hST ⟨a, ha, h⟩; exact ⟨a, ha, fun q hq => h q (hST hq)⟩
    · rintro S T ⟨a, ha, h⟩ ⟨b, hb, h'⟩
      refine ⟨min a b, lt_min ha hb, fun q hq hc => ?_⟩
      rcases hq with hq | hq
      · exact h q hq (hc.trans_le (min_le_left _ _))
      · exact h' q hq (hc.trans_le (min_le_right _ _))
    · rintro ⟨p, y⟩ hq
      by_cases h0 : r p y = 0
      · have hyi := h2 p y hq.2 h0
        obtain ⟨J₀, hJ₀, hJn⟩ := (h1 p y hq.2 h0).exists_equiv hμ
        obtain ⟨U, hU, s, hs, hsub, hn⟩ := local_radius hμ hr' hyi
        set R := min (2 * s) (r₀ / 2) with hR
        have hR0 : 0 < R := lt_min (by positivity) (by positivity)
        have hcont : ContinuousAt (fun p' => r p' y) p := by
          have := hr.continuousAt (prod_mem_nhds univ_mem (mem_interior_iff_mem_nhds.1 hyi) :
            (univ : Set P) ×ˢ Y ∈ 𝓝 (p, y))
          exact this.comp (f := fun p' : P => (p', y)) (by fun_prop)
        have hsm : ∀ᶠ p' in 𝓝 p, ‖r p' y‖ < μ * R / 2 := by
          have := hcont.eventually (ball_mem_nhds _ (by positivity : 0 < μ * R / 2))
          simpa [h0] using this
        refine ⟨(U ∩ {p' | ‖r p' y‖ < μ * R / 2}) ×ˢ ball y (r₀ / 2), mem_nhdsWithin_of_mem_nhds
          (prod_mem_nhds (inter_mem hU hsm) (ball_mem_nhds y (by positivity))), 1, one_pos, ?_⟩
        rintro ⟨p', y'⟩ ⟨⟨hpU, hps⟩, hy'⟩ -
        have hsubR : closedBall y R ⊆ closedBall y (2 * s) :=
          closedBall_subset_closedBall (min_le_left _ _)
        obtain ⟨y₀, hy₀, hz, -⟩ := existsUnique_zero_near (r := r p') (r' := r' p') (y₀ := y)
          (δ := μ * R / 2) (r₀ := R) hμ hJn (fun z hz => hd p' z (hsub (hsubR hz)))
          (fun z hz => by rw [hJ₀]; linarith [hn p' hpU z (hsubR hz)]) (le_of_lt hps)
          (le_of_eq (by field_simp))
        have hRe : 2 * (μ * R / 2) / μ = R := by field_simp
        rw [hRe] at hy₀
        refine ⟨y₀, interior_subset (hsub (hsubR hy₀)), hz, ?_⟩
        have e1 : dist y' y < r₀ / 2 := hy'
        have e2 : dist y₀ y ≤ r₀ / 2 := (mem_closedBall.1 hy₀).trans (min_le_right _ _)
        calc dist y' y₀ ≤ dist y' y + dist y y₀ := dist_triangle _ _ _
          _ < r₀ := by rw [dist_comm y y₀]; linarith
      · have hpos : 0 < ‖r p y‖ := norm_pos_iff.2 h0
        have : ∀ᶠ q' in 𝓝[univ ×ˢ Y] (p, y), ‖r p y‖ / 2 < ‖r q'.1 q'.2‖ :=
          (hr (p, y) hq).norm.eventually_const_lt (half_lt_self hpos)
        exact ⟨_, this, ‖r p y‖ / 2, half_pos hpos, fun q' hq' h => absurd h (not_lt.2 (le_of_lt hq'))⟩
  obtain ⟨c, hc, h⟩ := key
  exact ⟨c, hc, fun p y hy hz => h (p, y) ⟨mem_univ _, hy⟩ hz⟩

end Radius

/-- **Lemma 1, persistence of answers.** Let every answer of `r` in `Y` be conditioned by `μ` (R1) and
interior (R2), for every query of a compact family. There is `δ₀ > 0` such that for every residual `r₁`
within `δ ≤ δ₀` of `r` in `C¹` on `Y` and every query, the answers of the two are in a bijection that
moves none by more than `2δ/μ` and preserves stability; and `r₁` satisfies (R1), with `μ/2`, and (R2).
The regularity of `r₁` needed is only that it is differentiable in `y`. -/
theorem persistence_of_answers [CompactSpace P] [FiniteDimensional ℝ V] {μ : ℝ} (hμ : 0 < μ)
    (hY : IsCompact Y)
    (hr : ContinuousOn (fun q : P × V => r q.1 q.2) (univ ×ˢ Y))
    (hr' : ContinuousOn (fun q : P × V => r' q.1 q.2) (univ ×ˢ Y))
    (hd : ∀ p, ∀ y ∈ interior Y, HasFDerivAt (r p) (r' p y) y)
    (h1 : ∀ p, ∀ y ∈ Y, r p y = 0 → Conditioned μ (r' p y))
    (h2 : ∀ p, ∀ y ∈ Y, r p y = 0 → y ∈ interior Y) :
    ∃ δ₀ > 0, ∀ δ ≤ δ₀, ∀ (r₁ : P → V → V) (r₁' : P → V → V →L[ℝ] V),
      (∀ p, ∀ y ∈ interior Y, HasFDerivAt (r₁ p) (r₁' p y) y) →
      (∀ p, ∀ y ∈ Y, ‖r₁ p y - r p y‖ + ‖r₁' p y - r' p y‖ ≤ δ) →
      ∀ p, (∃ e : {y // y ∈ Y ∧ r p y = 0} ≃ {y // y ∈ Y ∧ r₁ p y = 0},
          ∀ y, dist (e y : V) y ≤ 2 * δ / μ ∧ (IsStable (r' p y) ↔ IsStable (r₁' p (e y)))) ∧
        ∀ y ∈ Y, r₁ p y = 0 → y ∈ interior Y ∧ Conditioned (μ / 2) (r₁' p y) := by
  obtain ⟨r₀, hr₀, hrad⟩ := exists_radius hμ hY hr hr' h2
  obtain ⟨c, hc, hlow⟩ := exists_lower_bound hμ hY hr hr' hd h1 h2 hr₀
  refine ⟨min (μ / 4) (min (c / 2) (μ * r₀ / 4)), by positivity, ?_⟩
  intro δ hδ r₁ r₁' hd₁ hclose p
  have hδ1 : δ ≤ μ / 4 := hδ.trans (min_le_left _ _)
  have hδ2 : δ ≤ c / 2 := hδ.trans ((min_le_right _ _).trans (min_le_left _ _))
  have hδ3 : δ ≤ μ * r₀ / 4 := hδ.trans ((min_le_right _ _).trans (min_le_right _ _))
  have hδr' : 2 * δ / μ ≤ r₀ / 2 := by rw [div_le_iff₀ hμ]; linarith
  have hδr : 2 * δ / μ ≤ r₀ := by linarith
  have c0 : ∀ y ∈ Y, ‖r₁ p y - r p y‖ ≤ δ := fun y hy => by
    linarith [hclose p y hy, norm_nonneg (r₁' p y - r' p y)]
  have c1 : ∀ y ∈ Y, ‖r₁' p y - r' p y‖ ≤ δ := fun y hy => by
    linarith [hclose p y hy, norm_nonneg (r₁ p y - r p y)]
  -- on the ball around an answer the new derivative is within `μ/2` of the old one at the answer
  have near : ∀ y ∈ Y, r p y = 0 → ∀ z ∈ closedBall y r₀, ‖r₁' p z - r' p y‖ ≤ μ / 2 :=
    fun y hy h0 z hz => by
      have a := (hrad p y hy h0).2 z hz
      have b := c1 z (interior_subset ((hrad p y hy h0).1 hz))
      calc _ = ‖(r₁' p z - r' p z) + (r' p z - r' p y)‖ := by congr 1; abel
        _ ≤ _ := norm_add_le _ _
        _ ≤ μ / 2 := by linarith
  -- one new answer per ball, one old answer per ball
  have new : ∀ y : {y // y ∈ Y ∧ r p y = 0}, ∃ z ∈ closedBall (y : V) (2 * δ / μ), r₁ p z = 0 ∧
      ∀ w ∈ closedBall (y : V) r₀, r₁ p w = 0 → w = z := by
    rintro ⟨y, hy, h0⟩
    obtain ⟨J₀, hJ₀, hJn⟩ := (h1 p y hy h0).exists_equiv hμ
    refine existsUnique_zero_near hμ hJn (fun z hz => hd₁ p z ((hrad p y hy h0).1 hz))
      (fun z hz => by rw [hJ₀]; exact near y hy h0 z hz) ?_ hδr
    simpa [h0] using c0 y hy
  have old : ∀ y ∈ Y, r p y = 0 → ∀ z ∈ closedBall y r₀, r p z = 0 → z = y := by
    intro y hy h0 z hz hz0
    obtain ⟨J₀, hJ₀, hJn⟩ := (h1 p y hy h0).exists_equiv hμ
    obtain ⟨w, -, -, hw⟩ := existsUnique_zero_near (r := r p) (r' := r' p) (δ := 0) hμ hJn
      (fun z hz => hd p z ((hrad p y hy h0).1 hz))
      (fun z hz => by rw [hJ₀]; linarith [(hrad p y hy h0).2 z hz]) (by simp [h0])
      (by simpa using hr₀.le)
    rw [hw z hz hz0, hw y (mem_closedBall_self hr₀.le) h0]
  choose f hf hf0 hfu using new
  have hsub : ∀ y : {y // y ∈ Y ∧ r p y = 0}, f y ∈ closedBall (y : V) r₀ := fun y =>
    closedBall_subset_closedBall hδr (hf y)
  have hint : ∀ y : {y // y ∈ Y ∧ r p y = 0}, f y ∈ interior Y := fun y =>
    (hrad p y y.2.1 y.2.2).1 (hsub y)
  have hsurj : ∀ z ∈ Y, r₁ p z = 0 → ∃ y, f y = z := by
    intro z hz hz0
    have hlt : ‖r p z‖ < c := by
      have := c0 z hz
      rw [hz0, zero_sub, norm_neg] at this
      linarith
    obtain ⟨y, hy, h0, hdist⟩ := hlow p z hz hlt
    exact ⟨⟨y, hy, h0⟩, (hfu ⟨y, hy, h0⟩ z hdist.le hz0).symm⟩
  refine ⟨⟨Equiv.ofBijective (fun y => ⟨f y, interior_subset (hint y), hf0 y⟩) ⟨?_, ?_⟩, ?_⟩, ?_⟩
  · intro y z hyz
    have e : f y = f z := congrArg Subtype.val hyz
    have a : dist (f y) y ≤ r₀ / 2 := (mem_closedBall.1 (hf y)).trans hδr'
    have b : dist (f y) z ≤ r₀ / 2 := e ▸ (mem_closedBall.1 (hf z)).trans hδr'
    refine (Subtype.ext (old y y.2.1 y.2.2 z ?_ z.2.2)).symm
    rw [mem_closedBall]
    calc dist (z : V) y ≤ dist (z : V) (f y) + dist (f y) y := dist_triangle _ _ _
      _ ≤ r₀ := by rw [dist_comm (z : V)]; linarith
  · rintro ⟨z, hz, hz0⟩
    obtain ⟨y, hy⟩ := hsurj z hz hz0
    exact ⟨y, Subtype.ext hy⟩
  · exact fun y => ⟨hf y, (h1 p y y.2.1 y.2.2).isStable_iff hμ (near y y.2.1 y.2.2 _ (hsub y))⟩
  · intro z hz hz0
    obtain ⟨y, rfl⟩ := hsurj z hz hz0
    exact ⟨hint y, (h1 p y y.2.1 y.2.2).of_near (near y y.2.1 y.2.2 _ (hsub y))⟩

end Lenticulum
