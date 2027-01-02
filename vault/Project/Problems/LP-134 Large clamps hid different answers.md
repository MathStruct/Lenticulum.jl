#problem

> **Status: closed for the count of answers (2027-01-02), not reviewed; two points at the end are open.** `implicit_roots` and everything built on it dropped an answer beside a large hard clamp.
> Related: [[answers]], [[implicit]] §5, [[report]], [[many]], [[LP-023 Findings of the external reviews of 2026-11-04]].

> Sources: review L-026 (Codex, checked by "Lenticulum Arch"), 2027-01-02, point 1; code: `answers.jl`, `report.jl`, `many.jl`; tests: `lib/VariationalDiffusion.jl/test/lp134.jl`

**Problem.** Two answers were the same if $\lVert a-b\rVert\le\mathrm{tol}\,(1+\lVert b\rVert)$ over all coordinates, `unique_tol` $=10^{-3}$. A hard clamp is the same in both, so it adds nothing to the left side and everything to the right.
A mixture with centres $(\pm1,c)$, the second coordinate clamped at $c$: two answers for $c\le1000$, one for $c=10^4$, where the limit is 10. The mean of the first coordinate is then 1 or −1 instead of 0, without a warning.
It affected `implicit_roots`, `implicit_mixture`, the roots and the `rank` of `query_report`, the comparison with a known orbit, and the batched `implicit_classify`, which the review did not name.

**Correction.** Only the free coordinates are compared, in one function (`_known_answer`) for all of these places.

That alone counts too many. The solver stops at $\lVert r_F\rVert\le\mathrm{tol}\,(1+\lVert z\rVert)$, which also contains the clamp, so two runs to one answer end far apart: on the random mixtures of the test with $c=10^6$, 10 answers were found
where there are 2. The old rule hid this. A pair that differs on the free coordinates, but not by the old rule, is therefore compared again after one Newton step from each point. Other pairs cost nothing more.

**Found with it, at any clamp:** under ForwardDiff one answer could be counted twice. Two runs give the same values with derivatives that differ by rounding, and the norm of such a difference is NaN, which is not below the limit. In the example with $c=1$ there were three answers where there
are two, so the weights of `implicit_mixture` were wrong too. The comparison now takes the values alone.

**Measured** (12 random mixtures per clamp, 2 to 5 components, 60 starts, Float64; one script, not in the repository). The largest distance of a returned answer from the root found by bisection:

| clamp | as returned | after one Newton step |
|---|---|---|
| 0 | $8.8\cdot10^{-9}$ | $2.2\cdot10^{-16}$ |
| $10^2$ | $1.3\cdot10^{-6}$ | $4.2\cdot10^{-16}$ |
| $10^4$ | $1.2\cdot10^{-5}$ | $1.5\cdot10^{-11}$ |
| $10^5$ | $6.2\cdot10^{-4}$ | $2.8\cdot10^{-8}$ |
| $10^6$ | $1.5\cdot10^{-2}$ | $6.7\cdot10^{-6}$ |

**Tests.** The example, in Float64 and Float32, through all four functions; random mixtures against a count of the sign changes of the residual on a fine grid, with both linear solvers; two circles as orbits; a caller's solution at another clamp has the rank 0; a query with dual numbers. On the old code the cases with a clamp of $10^4$ and above fail, and that with dual numbers at $c=1$ and $10^5$.

**Open.**

1. **The answers themselves are less accurate beside a large clamp**, as the table shows, and count as converged. The remedy would be a stopping rule relative to the free coordinates, with an allowance for the rounding of the field. It touches every solve and is not done here.
2. **`query_report` with `generators` and a hard clamp throws** ("generator 1 moves a clamped coordinate"): its round trip passes the generators on to the reversed query, which clamps what they turn. Older than this correction, `@test_broken` in `lp134.jl`.

With `KrylovSolve()` and `generators` there is no Newton step across the orbit, so an orbit beside a large clamp can be counted more than once there.
