#problem

> **Status: closed (2026-11-29).** Q3b (JET on the entry points and kernels of the six core packages,
> implemented by Codex) was reviewed by Mistral, which ran probes, and read by the session. Mistral
> reported one defect and one gap. The defect, two VariationalDiffusion budgets one under the count,
> did not reproduce in the package's own test configuration. The gap was half right: two of the four
> uncalled exports have methods (in VariationalDiffusion), and they are now checked. The session's reading found the causes
> behind several budgets to be cheap defects of their own; they are rows Q24 and Q25.
> Related: [[Backlog Q Quality and Engineering]] (Q3, Q23, Q24, Q25), [[LP-104 Findings of the review of Q3a|LP-104]],
> [[LP-103 Findings of the review of T3|LP-103]].

> Sources: Mistral Large 4 (`vibe --agent review`, \$0; its answer and probes are in
> `../Lenticulum.jl-Review-2026-11-29/q3b/`, with Codex's report `REPORT.md` and the session's probes in
> `session/`); code: `lib/*/test/jet.jl`

| # | finding | right? | what was done |
|---|---|---|---|
| 1 | `lib/VariationalDiffusion.jl/test/jet.jl` 165 (`precision_vector`, budget 6) and 217 (`coverage_reference`, budget 15) fail "in the suite configuration": 7 and 16 with JET 0.12.3 and the AD extensions loaded | not reproduced. Mistral measured in an environment holding the test dependencies of all six packages (`envlensuite`), not VariationalDiffusion's. In an environment made from VariationalDiffusion's test `Project.toml` with JET pinned to 0.12.3 and every test dependency loaded before the file, it passes 188 of 188 (`session/f1c.txt`); the package's suite resolves JET 0.13.5 and passes (`~/.cache/lenticulum/q3b/VariationalDiffusion.log`) | nothing changed. A count that depends on which packages are loaded is a known property of these budgets (the Mycelium and Lenticulum comments give a "1.13.1 suite" count beside the standalone ones) |
| 2 | four exports of LenticulumCore are called in no `jet.jl`: `observedspace`, `unobservedspace`, `free_energy_upper_bound`, `estimate_free_energy_upper_bound` | half right: the first two have no method in any package (interface stubs of `open_model.jl`); the bounds are implemented in VariationalDiffusion (`src/bound.jl` 53, 86) | `@test_opt` on both bounds, on `test/bound.jl`'s fixture, in VariationalDiffusion's `jet.jl` (zero reports on Julia 1.13.1 and 1.12.7, JET 0.13.5 and 0.12.3: `session/bound_probe.jl`, `bp*.txt`) |
| s1 | (the session's reading) Codex replaced the header of `lib/Lenticulum.jl/test/jet.jl` and dropped T3's measurement (the dispatches removed made the kernels 6–8 % faster at d = 2, `bench/t3_dispatch.jl`) | right | restored |
| s2 | (the session's reading) several budgets have causes that are defects, not properties: a `Float64` constant widens a `Float32` computation in `NewtonDescent`'s fallback step (`lib/ImplicitSolvers.jl/src/descent.jl` 194, `-alg.step .* r`, and `damping = ones(...)`, 197; 6 reports on 1.13.1, Float32 only) and in `proxdm_sample` (`lib/VariationalDiffusion.jl/src/proxdm.jl` 185–198; 27 reports, Float32 only); `_init_linear` called with an element type JET sees as `DataType` (`lib/ImplicitSolvers.jl/src/linsolve.jl` 223, behind `adjoint_solve` and VariationalDiffusion's pullbacks); captured and reassigned variables (boxes) in VariationalDiffusion's `implicit.jl` 380–492 (`st`, `z`), `factor.jl` 79–82 (the offset `o`), and Mycelium's cluster assembler (`cluster.jl` 605–686, the discrete size `n`; budgets of 100–118) | right (read in the code and in Codex's report tables; not measured in time) | not fixed here: the brief allowed only bitwise-neutral fixes, and the Float32 ones change Float32 results. Rows Q24 (the widening constants, a device defect by AGENTS.md's rule) and Q25 (the boxes and the erased element type), each budget to move to `@test_opt` when fixed |

Read and found correct by the reviewer: every budget's count against its measurement on 1.13.1 and 1.12.7
and, where higher, the suite configuration (budgets tight, none padded); each comment's cause and lines
against the printed reports; `target_modules` honoured and including the packages' extensions; every
entry point the brief named present; the `@test_call` budgets are JET false positives on paths guarded at
run time (the entry points are also run in the files), none hides an error that a call reaches; compat
`"0.12, 0.13"` in every test environment.

Not checked: Julia 1.12.7 in the package suites (Codex ran each file alone on 1.12.7, Mistral the same);
CI's resolution of JET (0.12.3 where Mooncake is a test dependency, else 0.13.5); Lenticulum's slow tier
(the change touches no AD path).
