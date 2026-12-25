import Mathlib.InformationTheory.KullbackLeibler.ChainRule
import Mathlib.InformationTheory.KullbackLeibler.DataProcessing
import Mathlib.Probability.Kernel.CompProdEqIff
import Mathlib.Probability.Kernel.CondDistrib
import Mathlib.Tactic

/-!
# The evidence bound of a chain splits into its steps

`vault/Design/Composing Stochastic Factors.md` §2, "The diffusion reading". Two Markov chains run from the noise `z_T` to the data `z_0`: `q`, the forward process read
backwards, and `p`, the model. The state space is a standard Borel space.

* `klDiv_comap`: a divergence between kernels that read the history only through a function `f` is one between the kernels on the law of `f`.
* `klDiv_step`: one more step adds the divergence of its kernels on the marginal of `q`.
* `klDiv_path`: **the decoupling**. The divergence of the paths is the one at `z_T` plus one term per step, and the term of a step depends on the model only through the
  kernel of this step. `klDiv_path_le_of_steps`: so each step can be fitted on its own.
* `klDiv_end_le`: the divergence of the ends is at most the one of the paths. `klDiv_path_eq_zero_iff`: it vanishes exactly if every kernel agrees almost everywhere.
-/

open MeasureTheory ProbabilityTheory InformationTheory Finset

namespace Lenticulum.ChainBound

variable {X Y Z : Type*} [MeasurableSpace X] [MeasurableSpace Y] [MeasurableSpace Z]

/-- Sampling the history `x` anew from the state `f x` gives the same joint law. -/
theorem compProd_comap_eq [StandardBorelSpace X] [Nonempty X] (μ : Measure X) [IsFiniteMeasure μ] {f : X → Y} (hf : Measurable f) (κ : Kernel Y Z) [IsMarkovKernel κ] :
    μ ⊗ₘ κ.comap f hf = (((μ.map f) ⊗ₘ κ) ⊗ₘ (condDistrib id f μ).comap Prod.fst measurable_fst).map fun p => (p.2, p.1.2) := by
  have hm : Measurable fun p : (Y × Z) × X => (p.2, p.1.2) := by fun_prop
  refine Measure.ext_of_lintegral _ fun g hg => ?_
  rw [Measure.lintegral_compProd hg, lintegral_map hg hm, Measure.lintegral_compProd (f := fun p : (Y × Z) × X => g (p.2, p.1.2)) (by fun_prop), Measure.lintegral_compProd]
  swap
  · exact Measurable.lintegral_kernel_prod_right' (κ := (condDistrib id f μ).comap Prod.fst measurable_fst) (f := fun q : (Y × Z) × X => g (q.2, q.1.2)) (by fun_prop)
  have h1 : ∀ a, ∫⁻ z, ∫⁻ x, g (x, z) ∂(condDistrib id f μ a) ∂(κ a) = ∫⁻ x, ∫⁻ z, g (x, z) ∂(κ a) ∂(condDistrib id f μ a) := fun a =>
    lintegral_lintegral_swap (by fun_prop)
  simp only [Kernel.comap_apply, h1]
  have h2 : μ.map f ⊗ₘ condDistrib id f μ = μ.map fun x => (f x, x) := compProd_map_condDistrib hf.aemeasurable aemeasurable_id
  have hG : Measurable fun p : Y × X => ∫⁻ z, g (p.2, z) ∂(κ p.1) := by
    exact Measurable.lintegral_kernel_prod_right' (κ := κ.comap Prod.fst measurable_fst) (f := fun q : (Y × X) × Z => g (q.1.2, q.2)) (by fun_prop)
  rw [← Measure.lintegral_compProd (f := fun p : Y × X => ∫⁻ z, g (p.2, z) ∂(κ p.1)) hG, h2, lintegral_map hG (by fun_prop)]

/-- **Only the state counts**, not the history. -/
theorem klDiv_comap [StandardBorelSpace X] [Nonempty X] (μ : Measure X) [IsFiniteMeasure μ] {f : X → Y} (hf : Measurable f) (κ η : Kernel Y Z) [IsMarkovKernel κ]
    [IsMarkovKernel η] : klDiv (μ ⊗ₘ κ.comap f hf) (μ ⊗ₘ η.comap f hf) = klDiv (μ.map f ⊗ₘ κ) (μ.map f ⊗ₘ η) := by
  refine le_antisymm ?_ ?_
  · rw [compProd_comap_eq μ hf κ, compProd_comap_eq μ hf η]
    exact (klDiv_map_le _ _ (by fun_prop)).trans_eq (klDiv_compProd_left _ _ _)
  · have h : ∀ (κ : Kernel Y Z) [IsMarkovKernel κ], μ.map f ⊗ₘ κ = (μ ⊗ₘ κ.comap f hf).map fun p => (f p.1, p.2) := fun κ _ => by
      have hm : Measurable fun p : X × Z => (f p.1, p.2) := by fun_prop
      refine Measure.ext_of_lintegral _ fun g hg => ?_
      rw [Measure.lintegral_compProd hg, lintegral_map hg hm, Measure.lintegral_compProd (f := fun p : X × Z => g (f p.1, p.2)) (by fun_prop),
        lintegral_map (Measurable.lintegral_kernel_prod_right' hg) hf]
      rfl
    rw [h κ, h η]
    exact klDiv_map_le _ _ (by fun_prop)

/-- **One more step** adds the divergence of its kernels on the marginal of `q` before the step. -/
theorem klDiv_step [StandardBorelSpace X] [Nonempty X] (Q P : Measure X) [IsFiniteMeasure Q] [IsFiniteMeasure P] {f : X → Y} (hf : Measurable f) (κ η : Kernel Y Z)
    [IsMarkovKernel κ] [IsMarkovKernel η] : klDiv (Q ⊗ₘ κ.comap f hf) (P ⊗ₘ η.comap f hf) = klDiv Q P + klDiv (Q.map f ⊗ₘ κ) (Q.map f ⊗ₘ η) := by
  rw [klDiv_compProd_eq_add, klDiv_comap]

/-! ### Paths -/

/-- A path of `n` steps with its start. -/
def Path (Z : Type*) : ℕ → Type _
  | 0 => Z
  | n + 1 => Path Z n × Z

instance instMeasurableSpacePath : ∀ n, MeasurableSpace (Path Z n)
  | 0 => inferInstanceAs (MeasurableSpace Z)
  | n + 1 => @Prod.instMeasurableSpace _ _ (instMeasurableSpacePath n) _

instance instStandardBorelSpacePath [StandardBorelSpace Z] : ∀ n, StandardBorelSpace (Path Z n)
  | 0 => inferInstanceAs (StandardBorelSpace Z)
  | n + 1 => by
    have : StandardBorelSpace (Path Z n) := instStandardBorelSpacePath n
    exact inferInstanceAs (StandardBorelSpace (Path Z n × Z))

instance instNonemptyPath [Nonempty Z] : ∀ n, Nonempty (Path Z n)
  | 0 => inferInstanceAs (Nonempty Z)
  | n + 1 => @instNonemptyProd _ _ (instNonemptyPath n) _

/-- The last state of a path. -/
def last : ∀ n, Path Z n → Z
  | 0 => id
  | _ + 1 => Prod.snd

theorem measurable_last : ∀ n, Measurable (last (Z := Z) n)
  | 0 => measurable_id
  | _ + 1 => measurable_snd

/-- The law of the path of the chain with the start `μ` and the kernels `κ 0, κ 1, …`. For a reverse chain `κ 0` is the first step from the noise. -/
noncomputable def pathLaw (μ : Measure Z) (κ : ℕ → Kernel Z Z) : ∀ n, Measure (Path Z n)
  | 0 => μ
  | n + 1 => pathLaw μ κ n ⊗ₘ (κ n).comap (last n) (measurable_last n)

/-- The law of the state after `n` steps. -/
noncomputable def stateLaw (μ : Measure Z) (κ : ℕ → Kernel Z Z) (n : ℕ) : Measure Z := (pathLaw μ κ n).map (last n)

instance instIsProbabilityMeasurePathLaw (μ : Measure Z) [IsProbabilityMeasure μ] (κ : ℕ → Kernel Z Z) [∀ k, IsMarkovKernel (κ k)] :
    ∀ n, IsProbabilityMeasure (pathLaw μ κ n)
  | 0 => inferInstanceAs (IsProbabilityMeasure μ)
  | n + 1 => by
    have := instIsProbabilityMeasurePathLaw μ κ n
    exact inferInstanceAs (IsProbabilityMeasure (pathLaw μ κ n ⊗ₘ (κ n).comap (last n) (measurable_last n)))

/-- The state law is the start pushed through the kernels. -/
theorem stateLaw_succ (μ : Measure Z) [IsProbabilityMeasure μ] (κ : ℕ → Kernel Z Z) [∀ k, IsMarkovKernel (κ k)] (n : ℕ) :
    stateLaw μ κ (n + 1) = κ n ∘ₘ stateLaw μ κ n := by
  refine Measure.ext_of_lintegral _ fun g hg => ?_
  change ∫⁻ a, g a ∂((pathLaw μ κ n ⊗ₘ (κ n).comap (last n) (measurable_last n)).map Prod.snd) = _
  rw [lintegral_map hg measurable_snd, Measure.lintegral_compProd (f := fun p : Path Z n × Z => g p.2) (by fun_prop), Measure.lintegral_bind (κ n).measurable.aemeasurable hg.aemeasurable,
    stateLaw, lintegral_map (Measurable.lintegral_kernel hg) (measurable_last n)]
  rfl

variable [StandardBorelSpace Z] [Nonempty Z]

/-- **The bound decouples**: one term for the start and one for every step, on the marginals of `q`. The term of the step `k` contains the model through `p k` only. -/
theorem klDiv_path (μ ν : Measure Z) [IsProbabilityMeasure μ] [IsProbabilityMeasure ν] (q p : ℕ → Kernel Z Z) [∀ k, IsMarkovKernel (q k)] [∀ k, IsMarkovKernel (p k)]
    (n : ℕ) : klDiv (pathLaw μ q n) (pathLaw ν p n) = klDiv μ ν + ∑ k ∈ range n, klDiv (stateLaw μ q k ⊗ₘ q k) (stateLaw μ q k ⊗ₘ p k) := by
  induction n with
  | zero => rw [range_zero, sum_empty, add_zero]; rfl
  | succ n ih =>
    rw [sum_range_succ, ← add_assoc, ← ih]
    exact klDiv_step (pathLaw μ q n) (pathLaw ν p n) (measurable_last n) (q n) (p n)

/-- **What the bound bounds**: the divergence of the laws at the end is at most the one of the paths. -/
theorem klDiv_end_le (μ ν : Measure Z) [IsProbabilityMeasure μ] [IsProbabilityMeasure ν] (q p : ℕ → Kernel Z Z) [∀ k, IsMarkovKernel (q k)] [∀ k, IsMarkovKernel (p k)]
    (n : ℕ) : klDiv (stateLaw μ q n) (stateLaw ν p n) ≤ klDiv μ ν + ∑ k ∈ range n, klDiv (stateLaw μ q k ⊗ₘ q k) (stateLaw μ q k ⊗ₘ p k) :=
  (klDiv_map_le _ _ (measurable_last n)).trans_eq (klDiv_path μ ν q p n)

/-- **Fitting each step on its own fits the paths**: a model that is best at the start and at every step is best for the whole bound. -/
theorem klDiv_path_le_of_steps (μ ν ν' : Measure Z) [IsProbabilityMeasure μ] [IsProbabilityMeasure ν] [IsProbabilityMeasure ν'] (q p p' : ℕ → Kernel Z Z)
    [∀ k, IsMarkovKernel (q k)] [∀ k, IsMarkovKernel (p k)] [∀ k, IsMarkovKernel (p' k)] (n : ℕ) (h0 : klDiv μ ν ≤ klDiv μ ν')
    (h : ∀ k < n, klDiv (stateLaw μ q k ⊗ₘ q k) (stateLaw μ q k ⊗ₘ p k) ≤ klDiv (stateLaw μ q k ⊗ₘ q k) (stateLaw μ q k ⊗ₘ p' k)) :
    klDiv (pathLaw μ q n) (pathLaw ν p n) ≤ klDiv (pathLaw μ q n) (pathLaw ν' p' n) := by
  rw [klDiv_path, klDiv_path]
  exact add_le_add h0 (sum_le_sum fun k hk => h k (mem_range.1 hk))

/-- **The divergence of the paths vanishes only for the reverse kernels of `q` itself.** (The bound `klDiv_end_le` can be an equality for others too, with a positive value on both sides.) Another chain with the right law at the end has a positive term. -/
theorem klDiv_path_eq_zero_iff (μ ν : Measure Z) [IsProbabilityMeasure μ] [IsProbabilityMeasure ν] (q p : ℕ → Kernel Z Z) [∀ k, IsMarkovKernel (q k)]
    [∀ k, IsMarkovKernel (p k)] (n : ℕ) : klDiv (pathLaw μ q n) (pathLaw ν p n) = 0 ↔ μ = ν ∧ ∀ k < n, q k =ᵐ[stateLaw μ q k] p k := by
  have : ∀ k, IsProbabilityMeasure (stateLaw μ q k) := fun k => (Measure.isProbabilityMeasure_map_iff (measurable_last k).aemeasurable).2 inferInstance
  rw [klDiv_path, add_eq_zero, klDiv_eq_zero_iff, sum_eq_zero_iff]
  simp only [mem_range, klDiv_eq_zero_iff, ProbabilityTheory.Kernel.compProd_eq_iff]

end Lenticulum.ChainBound
