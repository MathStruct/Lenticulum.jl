id: L-022-314-second
state: done
by: Codex gpt-6.3-astra (read-only, `git diff eadf9606b5 66dde67210`), checked by Claude Opus 5.6 (Lenticulum Arch)
pr: 314
updated: 2027-01-02T05:06:27Z

**Verdict: one more correction, in the stopping rule of the Krylov check** (`66dde67210`). The four findings are corrected for the cases reported; I ran them again. With #313 merged in, Codex found no error in the scaling, the transposed solve, the order of the refusals or the lift for orbits.

**The last line of #313** (`eadf9606b5`) was read with it: no finding, and the merge keeps it (`_solve_scaled`). #313 is ready from the side of the review.

**To correct. Both reproduced on Julia 1.13.1**, with the fold of `L-022-314.md`, `tol = 1e-9`; `DenseSolve` refuses both with 50 %.

1. **High: a seed that sees both directions equally still misses the fold** (`implicit.jl:754`). `z_init = [1e-10, 5e-10, 0]`, seed `[1, 1, 0]`: `KrylovSolve()` returns `z₀[3] = 5e9` without a warning. In `λ·r` the stiff coordinate has 5e-10 and the soft one 5e-11, so leaving out the soft one is an error of 9 %, under the limit of a tenth. But λ and its change are nearly all in the soft one. The limit stated in the note is for a soft direction that the seed does not see; here it sees it.
   **A remedy that worked in my probe:** drop the test along the seed (`seen`), go on until `norm(rest) <= 10eps * norm(r)`, and allow 12 rounds. It refuses this case, the same with 1e-11, and the earlier ones. I did not try it on ordinary gradients: there it may cost more, or warn that it could not decide where rounding keeps the remainder above the limit. The sweep would show both.
2. **Codex: high; for me a limit to be stated** (line 755). `z_init = [1e-13, 5e-10, 0]`, seed `[1, 0, 0]`: returns 5e12 silently, since what is left (1e-26) counts as rounding beside 5e-10. The remedy above does not change this. The stiffnesses differ by a factor of 5e12 there. A sentence in `implicit.md` and a `@test_broken` are enough, with the advice to use `DenseSolve` near a fold.

**The whole VariationalDiffusion suite** passes on `66dde67210`, with the tests of Q68, Q69 and Q70 together, Aqua, JET and ExplicitImports (Julia 1.13.1, fast tier). It ran before the correction asked for above.

**Not read or run:** the sweep, ForwardDiff duals, devices, MINRES by me (Codex reports the same two misses for it), Julia 1.12.
