#problem

> **Status: corrected (2027-01-02); the corrections are not reviewed.** A review of the last corrections of December ([[LP-124 Findings of the reviews of December 2026]]), on orbits and evidence, edge gates and the hypergradient, and the twisted sampler. Of 13 findings 12 were
> right and 1 was right only for the check called by hand. Ten are corrected, 5 and 9 among them by a clear refusal; 8 is corrected in part and for the rest a limit; 10 is now documented; 12 is refused as a precaution.
> Related: [[orbits]], [[twisted]], [[edge_gates]], [[hypergradient]].

> Sources: the reply `replies/L-001.md` on the branch `mail/local`, by vibe (mistral-5-0-flash) on `ea9d09a1ae`, checked there by Claude Opus 5.6; code: `lib/VariationalDiffusion.jl/src/implicit_factor.jl`, `lib/VariationalDiffusion.jl/src/orbits.jl`, `lib/VariationalDiffusion.jl/src/twisted.jl`, `lib/MyceliumLearning.jl/src/edge_gates.jl`, `lib/MyceliumLearning.jl/src/hypergradient.jl`;
> tests: `lib/VariationalDiffusion.jl/test/lp134_review.jl`, `lib/VariationalDiffusion.jl/test/f56_twisted_products.jl`, `lib/Lenticulum.jl/test/edge_gates.jl`, `lib/Lenticulum.jl/test/hypergradient.jl`

Each finding was reproduced on `bb19f9fd` before anything was changed.

## Orbits and evidence

| # | finding | right? | what was done |
|---|---|---|---|
| 1 | Strong evidence cancels the variance: for a prior $\mathcal N(0,1)$ the variance times $1+\rho^2$ is 0.954 at $\rho=1000$ in `Float32`, and the call is refused at $10^4$ | yes, the same numbers | The posterior covariance is the inverse of $\Lambda+D$. The review proposed $C(I+C_s^\top\rho^2C_s)^{-1}C^\top$ with $\Sigma=CC^\top$; measured, that fails for correlated coordinates, where $C_s^\top\rho^2C_s$ is a large matrix of low rank and the $I$ is lost: for two with the correlation 0.5 and evidence of $\rho=10^4$ on the second, a variance is half of the right one in `Float32`. Test: the joint precision in `BigFloat`, 60 random Gaussians in each type with $\rho$ up to $10^6$ in `Float32` and $10^8$ in `Float64` |
| 2 | A `MethodError` if the state is `Float32` and $\rho$ `Float64` | yes, with `coords` 1:1 and 1:2 | The orbit is computed in the common type. Test against the same ring in `Float64` |
| 3 | The average over the kept rotations depends on the basis of the generators | yes: off by $8\cdot10^{-6}$, 0.42 and 1.09 for $e=0.1$, 0.03 and 0.01 | The generators are made orthonormal first, and an average that has not converged throws. Test: random nearly parallel bases of the rotations in 3, 4 and 5 dimensions against the exact $\operatorname{tr}(S)/n$, and of the rotations of two points together against the standard basis. That it throws is shown with one round only: no set of generators was found that needs more than 200 |
| 4 | Integer evidence calls `eps(Int64)` | yes | Made floating point |
| 5 | `BigFloat` generators end in a `MethodError` | yes, if the state or the evidence is `BigFloat`; an `ImplicitProx` converts its generators | An `ArgumentError` that names GenericLinearAlgebra.jl. Orbits with that package loaded were not tried |

## Edge gates and the hypergradient

| # | finding | right? | what was done |
|---|---|---|---|
| 6 | `edge_gates` with `BigFloat` inputs skips the choice of bits | yes: 0.00025 and 0 instead of 3/7 | The bits are chosen for them too, and the result is rounded to the caller's precision |
| 7 | 2400 bits are not always enough | yes: 0 instead of 3/7 for $\mu=2^{1000}$, $P=2^{-500}$ and $2^{-1000}$ | The size of the terms is computed in `BigFloat`, which has the exponents for it. Test: random problems over many orders of magnitude against the two densities in 20000 bits |
| – | Found here: the choice left out $\mu^\top S^{-1}\mu$, which is the largest term if the posterior is narrow and far from the prior's mean | an error of $10^{-6}$ in the log odds for $m=10^{-3}$, $S=10^{-8}$, $\mu=10$, $P=1$, where the code promises $10^{-9}$ | Counted |
| 8 | The allowance of finding 89 is global: a tilt along a free direction passes beside a large curvature | yes, run in the package | Corrected with ForwardDiff for a $\lambda$ that only tilts $F$. If the same $\lambda$ also moves another parameter $10^{12}$ times more strongly, as in the example, it still passes: the limit is relative to the column, and the derivatives of the messages are converged to no better than that. A `@test_broken`, in the docstring and in [[hypergradient]]. By differences nothing changed |
| 9 | `BigFloat` parameters reach `eigen` | yes | An `ArgumentError` that names GenericLinearAlgebra.jl; with it loaded the test problem is right |
| 10 | The limit of a slope along a free direction is absolute | yes: $10^{-7}t$ passes, $10^{-5}t$ is refused | Intended, as `tol` is a keyword: with `tol = 1e-8` the first is refused too. The docstring says so now |

## The twisted sampler

| # | finding | right? | what was done |
|---|---|---|---|
| 11 | `BigFloat` weights are rounded to `Float64` | yes | The start precision is computed in the type of the chains, at least `Float64` |
| 12 | Draws of variance zero are accepted | only in the check, called with such draws. The review tried four products and none gives them; no others were tried here | Refused if the draws come from more than one chain and the product has a width that the type can show. A plain `v == 0` would refuse a relation that is a point, and evidence so precise that its width is lost in rounding |
| 13 | Three tests of the second round pass without their edit | yes, all three | Each has a case that fails without the edit, checked by undoing it: two times with one noise level in `Float32`, a weight of $10^{30}$, and a clamp of every coordinate where the start is not noise |

## Not checked

Devices, reverse mode, Julia 1.12, and the full suites. 10 was not tried on a fitted graph.
