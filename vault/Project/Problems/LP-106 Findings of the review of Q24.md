#problem

> **Status: closed (2026-11-29).** Q24's VariationalDiffusion part (ProxDM's sampler in a
> requested element type, by default the input's; the Float32 defaults of `VPSDE` and
> `GaussianMixtureEps`) was implemented by the session and reviewed by Mistral, which ran
> probes. One finding, right, already fixed before the review ended. Related:
> [[Backlog Q Quality and Engineering]] (Q24), [[LP-105 Findings of the review of Q3b|LP-105]].

> Sources: Mistral Large 4 (`vibe --agent review`, \$0, stopped after six probes with exit code 3;
> its answer and probes are in `../Lenticulum.jl-Review-2026-11-29/q24vd/`, the session's brief,
> diff and probes in `session/`); code: `lib/VariationalDiffusion.jl/src/proxdm.jl`, `schedule.jl`,
> `analytic.jl`, `test/jet.jl`, `test/runtests.jl`

| # | finding | right? | what was done |
|---|---|---|---|
| 1 | `proxdm_sample(Float32, …)` on a Float64 input with a Float64 model and schedule has 26 JET reports (`size(::Any)`, `randn(rng, Float32, ::Any)`, broadcasts on `Any`) | right. The cause: `proximal(::MixtureProx, …)` started its iterate in `v`'s type (Float32) and turned Float64 at its first step, so its result was not inferred. The session's own run of `test/jet.jl` (line 148) had failed the same way while the review ran | the prox's iterate starts in the promotion of its arguments and the model's types (`R₀`, `proxdm.jl`); `test/jet.jl` 190 of 190 on Julia 1.13.1 (JET 0.12.3 and, in the suite, 0.13.5) and 1.12.7 |

Checked by the reviewer and found correct (on the diff before the fix of finding 1): the result
type `F` in 24 combinations (three schemes; default, Float32, Float64 requested; Float64, Float32 and
mixed models and schedules); the defaults of `VPSDE` and `GaussianMixtureEps`; duals through the prox
(`eps` of a dual is defined, ForwardDiff's Jacobian equals the exact one to 1.4e-17); Float64
bitwise equal to the code before on 120 cases; the Float32 prox against Float64 on 300 random
mixtures (no failure, no other basin, relative distance ≤ 5.8e-6); the new testset; no method
ambiguity (Aqua).

Checked by the session: callers elsewhere (`docs/literate/04_proxdm.jl`, the examples, `bench/`)
all use the five-argument form with Float64 values, so they are unchanged.

Not checked: device arrays (the sampler draws its noise on the host; `MixtureProx` is host code);
the review did not see the fix of finding 1 (three lines; the JET file and the suite are its test).
