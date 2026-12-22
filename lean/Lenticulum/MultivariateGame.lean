import Mathlib

/-!
# The multivariate chain rule and the Jensen gap

Vault note: `Scalar and Multivariate Energy`, §4 (Theorem, multivariate chain rule) and §5
(Proposition). Julia: `compose_free_energy` and `chain_rule_defect` (`lib/LenticulumCore.jl/src`).

For a composite `d ⋄ c` at a fixed prior `π` and observation `z`:

* `ν` is the downstream inversion `d'_{c_*π}(z)`, a law on pairs `(y, b)`;
* `κ` is the upstream inversion `y ↦ c'_π(y)`, a kernel to pairs `(x, a)`;
* `ν ⊗ₘ κ.prodMkRight B` is the composite inversion, a law on `((y, b), (x, a))`.

The energies take values in arbitrary Banach spaces, so the cones `K_c` of the note play no part, and
every integral that is split is assumed to converge.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal

namespace Lenticulum

variable {XA Y B Ec Ed : Type*} [MeasurableSpace XA] [MeasurableSpace Y] [MeasurableSpace B]
  [NormedAddCommGroup Ec] [NormedSpace ℝ Ec] [NormedAddCommGroup Ed] [NormedSpace ℝ Ed]

/-- The vector loss `𝐅(π, y) = 𝔼_{c'_π(y)}[𝐥(·, y)] - 𝐇(π, y)` of a game at a fixed prior. -/
noncomputable def vectorLoss (κ : Kernel Y XA) (l : XA → Y → Ec) (H : Y → Ec) (y : Y) : Ec :=
  ∫ xa, l xa y ∂κ y - H y

variable [CompleteSpace Ec] [CompleteSpace Ed]

/-- **Multivariate chain rule.** The loss of the composite, whose energy is the pair of the energies and
whose entropy is the pair of the averaged upstream entropy and the downstream entropy, is the pair of
the averaged upstream loss and the downstream loss. -/
theorem multivariate_chain_rule (ν : Measure (Y × B)) [IsProbabilityMeasure ν]
    (κ : Kernel Y XA) [IsMarkovKernel κ]
    (lc : XA → Y → Ec) (Hc : Y → Ec) (ld : Y × B → Ed) (Hd : Ed)
    (hlc : Integrable (fun p : (Y × B) × XA => lc p.2 p.1.1) (ν ⊗ₘ κ.prodMkRight B))
    (hld : Integrable ld ν) (hHc : Integrable (fun yb : Y × B => Hc yb.1) ν) :
    ∫ p, (lc p.2 p.1.1, ld p.1) ∂(ν ⊗ₘ κ.prodMkRight B) - (∫ yb, Hc yb.1 ∂ν, Hd) =
      (∫ yb, vectorLoss κ lc Hc yb.1 ∂ν, ∫ yb, ld yb ∂ν - Hd) := by
  have hld' : Integrable (fun p : (Y × B) × XA => ld p.1) (ν ⊗ₘ κ.prodMkRight B) := by
    have : Integrable ld ((ν ⊗ₘ κ.prodMkRight B).map Prod.fst) := by
      rw [← Measure.fst, Measure.fst_compProd]; exact hld
    exact this.comp_measurable measurable_fst
  have h2 : ∫ p, ld p.1 ∂(ν ⊗ₘ κ.prodMkRight B) = ∫ yb, ld yb ∂ν := by
    rw [Measure.integral_compProd hld']; simp
  have h1 : ∫ p, lc p.2 p.1.1 ∂(ν ⊗ₘ κ.prodMkRight B) = ∫ yb, ∫ xa, lc xa yb.1 ∂κ yb.1 ∂ν := by
    rw [Measure.integral_compProd hlc]; simp [Kernel.prodMkRight_apply]
  have hi : Integrable (fun yb : Y × B => ∫ xa, lc xa yb.1 ∂κ yb.1) ν := by
    have := Integrable.integral_compProd (f := fun p : (Y × B) × XA => lc p.2 p.1.1) hlc
    simpa [Kernel.prodMkRight_apply] using this
  rw [integral_pair hlc hld', h1, h2, Prod.mk_sub_mk]
  simp only [vectorLoss]
  rw [integral_sub hi hHc]

variable {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω)

omit [CompleteSpace Ed] [NormedAddCommGroup Ed] [NormedSpace ℝ Ed] in
/-- A linear scalarisation commutes with the average over the downstream inversion: the scalar chain
rule holds exactly. -/
theorem scalarise_average_of_linear (σ : Ec →L[ℝ] ℝ) (Fc : Ω → Ec) (hF : Integrable Fc ν) (sd : ℝ) :
    σ (∫ ω, Fc ω ∂ν) + sd = ∫ ω, σ (Fc ω) ∂ν + sd := by
  rw [σ.integral_comp_comm hF]

/-- A convex scalarisation does not: the scalar loss is the larger one, by the Jensen gap. -/
theorem scalarise_average_le_of_convex [IsProbabilityMeasure ν] (σ : Ec → ℝ)
    (hσ : ConvexOn ℝ Set.univ σ) (hc : Continuous σ) (Fc : Ω → Ec) (hF : Integrable Fc ν)
    (hσF : Integrable (σ ∘ Fc) ν) (sd : ℝ) :
    σ (∫ ω, Fc ω ∂ν) + sd ≤ ∫ ω, σ (Fc ω) ∂ν + sd := by
  have := hσ.map_integral_le hc.continuousOn isClosed_univ (by simp) hF hσF
  linarith

/-- For `σ = ½‖·‖²` the gap is half the total variance of the upstream loss, which is
`½ tr Cov` in coordinates. -/
theorem jensenGap_sq_norm {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]
    [IsProbabilityMeasure ν] (Fc : Ω → H) (hF : MemLp Fc 2 ν) :
    ∫ ω, (1 / 2 : ℝ) * ‖Fc ω‖ ^ 2 ∂ν - 1 / 2 * ‖∫ ω, Fc ω ∂ν‖ ^ 2 =
      1 / 2 * ∫ ω, ‖Fc ω - ∫ ω', Fc ω' ∂ν‖ ^ 2 ∂ν := by
  set m := ∫ ω, Fc ω ∂ν with hm
  have h1 : Integrable Fc ν := hF.integrable (by norm_num)
  have h2 : Integrable (fun ω => ‖Fc ω‖ ^ 2) ν := hF.integrable_norm_pow (by norm_num)
  have h3 : Integrable (fun ω => 2 * inner ℝ m (Fc ω)) ν := (h1.const_inner m).const_mul 2
  have e : ∀ ω, ‖Fc ω - m‖ ^ 2 = ‖Fc ω‖ ^ 2 - 2 * inner ℝ m (Fc ω) + ‖m‖ ^ 2 := fun ω => by
    rw [norm_sub_sq_real, real_inner_comm]
  simp_rw [e]
  have e1 : ∫ ω, (‖Fc ω‖ ^ 2 - 2 * inner ℝ m (Fc ω) + ‖m‖ ^ 2) ∂ν =
      ∫ ω, (‖Fc ω‖ ^ 2 - 2 * inner ℝ m (Fc ω)) ∂ν + ∫ _, ‖m‖ ^ 2 ∂ν :=
    integral_add (h2.sub h3) (integrable_const _)
  rw [e1, integral_sub h2 h3, integral_const_mul, integral_const_mul, integral_inner h1, ← hm,
    real_inner_self_eq_norm_sq]
  simp
  ring

end Lenticulum
