#design #theorem

> The vault's own theorems, stated and proved in Lean 4 with Mathlib in `lean/`. Lean checks the
> mathematics over $\mathbb R$; it says nothing about the Julia code, whose link to a theorem is a
> reading, recorded here, and the numerical test that goes with it. This note says which statement of
> the vault each Lean theorem is, and where the two differ. What is still to be proved is in
> [[Backlog V Formal Verification]].

> Sources: original to this repository; code: `lean/Lenticulum/CountingNumbers.lean`, `lean/Lenticulum/MultivariateGame.lean`, `lean/Lenticulum/ImplicitDiffusion.lean`, `lean/Lenticulum/Persistence.lean`; tests: `lean/AxiomCheck.lean`, `.github/workflows/Lean.yml`
>
> Theory (CT-ML wiki): [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## What is proved

| vault statement | Lean | what differs from the vault | Julia, and its numerical test |
|---|---|---|---|
| [[Bethe Free Energy]]: the counting numbers add up to $\lvert F\rvert + \lvert V\rvert - \lvert E\rvert$ | `sum_countingNumber_eq_eulerCharacteristic` | belief-propagation nodes only | `total_counting_number`, `euler_characteristic`; asserted in Mycelium's suite |
| [[Scalar and Multivariate Energy]] §4, multivariate chain rule | `multivariate_chain_rule` | the prior and the observation are fixed, and the inversions are given as a law on $(y, b)$ and a kernel $y \mapsto (x, a)$, not built from a game; energies in Banach spaces, without the cones $K_c$; convergence of the integrals is a hypothesis, which the note does not state | `compose_free_energy` |
| the same, §5: linear and convex scalarisations | `scalarise_average_of_linear`, `scalarise_average_le_of_convex` | $\sigma_c$ continuous; integrability a hypothesis | `chain_rule_defect` |
| the same, §5: the gap of $\tfrac12\lVert\cdot\rVert^2$ is a variance | `jensenGap_sq_norm` | the variance is written $\mathbb E\lVert \mathbf F - \mathbb E\mathbf F\rVert^2$, not as the trace of a covariance; $\mathbf F$ square integrable, in any Hilbert space | `chain_rule_defect` |
| [[Implicit Diffusion Learners]] §3: the stop-gradient field is conservative | `hasGradientAt_nodePotential` | fixed finite nodes, the form the code evaluates, with the linear term inside the potential; **Tweedie's formula is a hypothesis**; the form with $\mathbb E_{t,\varepsilon}$ is not proved | `field_nodes`; VariationalDiffusion's suite, "the deterministic field is the gradient of a smoothed log-density" |
| the same, §4: a minimiser over the clamped set is an answer | `isAnswer_of_isMinOn` | finite precisions; a hard input is a clamped coordinate | `implicit_infer` |
| the same, §4: inference is a proximal point | `isMinOn_of_isAnswer`, `isAnswer_unique` | **for convex $\Phi$ only**; there an answer is a global minimiser, and the only one if every free coordinate has $\rho_i \ne 0$ | `implicit_infer` |
| [[Universal Approximation for Implicit Diffusion Learners]], Lemma 1, steps 1 and 2 | `newtonMap_contracts`, `existsUnique_zero_near` | one query and one answer; the constants $\mu$, $r_0$, $\delta$ are given | none |
| the same, step 3 | `stable_of_near`, `unstable_of_near` | the note's appeal to Weyl's inequality is replaced by a bound on $\langle x, Jx\rangle$ | the flag `stable` |

`isMinOn_of_isAnswer` is the precise form of "a statistical game whose inversion is a proximal operator"
([[The Diffusion Family]]), and its limit. The potential of a circle is not convex: a query can have two
stable answers there ([[Implicit Diffusion Learners]] §6), and only `isAnswer_of_isMinOn` applies. Neither
the *statistical game* half of the sentence nor the convexity of $\Phi$ for log-concave data is proved yet
(V9, V4).

## What a proof here does and does not give

- **Lean's kernel checks the proof, not the reading.** Whether the Lean statement says what the note
  says is judged by a person; the third column is that judgement written down.
- **No Julia code is verified.** The theorems are over $\mathbb R$; the code runs in floating point,
  stops at tolerances, and calls LAPACK and AD. There is no route from Julia source to a Lean proof
  that we know of. What connects them is the last column: a test that checks, on instances, the
  identity the theorem states. A verified reference implementation of a discrete case to test
  against is proposed as V15.
- **Hypotheses are named.** A theorem that needs an unproved result takes it as a hypothesis in its
  statement; it is never an `axiom` or a `sorry`. `lean/AxiomCheck.lean` fails if a theorem of the
  library uses anything beyond Lean's three standard axioms.

## Conventions

- One file per vault note or section. Its header names the note, the statement and the Julia code.
- A theorem enters the table above in the commit that proves it. A statement of the vault that turns
  out wrong, or short of a hypothesis, while being formalised is corrected in its note.
- An open question ([[Research Questions]]) is formalised once it has an answer; until then its
  statement alone can be a definition of type `Prop`, not a theorem with `sorry`.
- Lean's version is `lean/lean-toolchain` and Mathlib's the matching tag in `lean/lakefile.toml`; they
  are raised together.

## Running it

With [elan](https://github.com/leanprover/elan), or in the repository's Nix shell (`nix develop`), which
has it:

```sh
cd lean
lake exe cache get               # Mathlib, prebuilt; about 8 GB on disk
lake build
lake env lean AxiomCheck.lean
```

## Related work

[FormalizeSampling](https://github.com/hendrydong/FormalizeSampling) proves discrete-time convergence
bounds of DDPM-type samplers in Lean, and Tweedie's formula among their lemmas. It is about the
accuracy of samplers, and this library about inference in a learned relation. Known from its README
only: whether its Mathlib version and licence allow reuse is part of V2.

Related: [[Backlog V Formal Verification]], [[L-ADR-0011 Lean for the vault's theorems]],
[[Research Questions]], [[Engineering Standard]]
