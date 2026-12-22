import Mathlib

/-!
# Counting numbers

Vault note: `Bethe Free Energy`, "Why it is exact on a tree". Julia: `total_counting_number`
(`lib/Mycelium.jl/src/free_energy.jl`) and `euler_characteristic` (`lib/Mycelium.jl/src/graph.jl`).

A factor graph enters only through its edges: `var e` is the variable of the edge `e`. Two edges may
join the same factor and variable. Every node is a belief-propagation node, as in the test suite's
assertion.
-/

namespace Lenticulum

variable {F V E : Type*} [Fintype F] [Fintype V] [Fintype E] [DecidableEq V]

/-- The number of edges at the variable `v`. -/
def degree (var : E → V) (v : V) : ℕ := (Finset.univ.filter fun e => var e = v).card

/-- `Σ_f 1 + Σ_v (1 - d_v) = |F| + |V| - |E|`: the counting numbers of the Bethe free energy add up to
the Euler characteristic of the factor graph. -/
theorem sum_countingNumber_eq_eulerCharacteristic (var : E → V) :
    (∑ _f : F, (1 : ℤ)) + ∑ v, (1 - (degree var v : ℤ)) =
      Fintype.card F + Fintype.card V - Fintype.card E := by
  have h : ∑ v, degree var v = Fintype.card E :=
    (Finset.card_eq_sum_card_fiberwise (fun e _ => Finset.mem_univ (var e))).symm
  have h' : ∑ v, (degree var v : ℤ) = Fintype.card E := by exact_mod_cast h
  simp only [Finset.sum_sub_distrib, h', Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one]
  ring

end Lenticulum
