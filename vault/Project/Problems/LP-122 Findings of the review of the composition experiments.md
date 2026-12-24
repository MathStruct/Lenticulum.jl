#problem

> **Status: answered (2026-12-24) and rechecked by Codex at `cc4786f4c`: 2–10 resolved, 1 corrected once more (11). L25 was reviewed at `4eeaf1967`: 12–15, answered and rechecked at `c69a45e53`: 13–15 resolved, 12 corrected once more (16).** Codex (`gpt-6.2-sol`, read-only) reviewed G12–G15, I39–I44 at `ef69006dc`. The results hold. Ten corrections: missing assumptions,
> labels and counts that said something else than what was computed. All were right and are made.
> Related: [[Composition Experiments]], [[Compositional Inference and Optimisation]], [[RQ-012 Reusing Guarantees After Graph Edits]], [[RQ-014 From Relations to Statistical Games]].

> Sources: the review (2026-12-24), passed on by the maintainer's local session, which had checked each point and rerun all ten scripts; the scripts named below, and scratch computations of the answering session for 1, 5 and 7.

| # | finding | right? | what was done |
|---|---|---|---|
| 1 | "Every exact order forms a table of $2^L$ quadratics" needs a genericity assumption: with transition coefficients $a_s=0$ the weights factorise | right: for two switches the table of weights has rank 1 up to rounding with $a_s=0$ (ratio of its singular values $10^{-16}$), and $0.063$ with the coefficients of the script | the statement is about elimination by the structure of the graph; the exception is named in [[Composition Experiments]] §10 and [[Compositional Inference and Optimisation]] §3 |
| 2 | The leaf argument gives $d_u=0$ for coupling $a=0$ | right | $a\ne0$ assumed; for $a=0$ any $d_u>0$ works ([[RQ-012 Reusing Guarantees After Graph Edits\|RQ-012]]) |
| 3 | `bench/gain_repair.jl`: `repair!` counts visits, not evaluations; the tolerance is relative; the message count is that of the last wrong state, one too few | right: 1,404 visits are 2,066 evaluations, 59 are 76 | evaluations are counted, the message counts are one higher, the tolerance is stated |
| 4 | "Every message had to be computed again" rests on a rounded column, and shows what this queue does | right: 731 of 732 after closing the loop on the weak grid | the script prints the counts; the note says "all, or all but one" and that it is no lower bound |
| 5 | A spectral radius of at least 1 is labelled "diverges" | right: for $T=\begin{pmatrix}0&1\\1&0\end{pmatrix}$ the sequential sweep reaches a fixed point after one sweep | label changed in `bench/gain_bounds.jl` and §7, with the example |
| 6 | `bench/switching_elimination.jl`: the 10th of 20 values is not the median | right: $0.045$, $0.0091$, $0.0026$ for $B=1,4,16$ | median of an even number of values corrected, table updated |
| 7 | The docstring of `rebuild` calls its $q$ the best | right: $K=\begin{pmatrix}0&1/2\\1/4&0\end{pmatrix}$ gives $5/12$, the best is $1/\sqrt8$ | docstring corrected |
| 8 | The 2,000 field evaluations of §4 are a ceiling | right: a run stops when its norm exceeds $10^{100}$ | said in the note |
| 9 | "Only the sweep contracts" is wrong: the random scan ($\kappa=0.8$) and the independent refresh ($\kappa=0$) contract too | right | "each block alone has $\kappa=1$, while the sweep of both contracts" |
| 10 | [[RQ-014 From Relations to Statistical Games\|RQ-014]]: the tensor product is checked on sizes 1 and 2 only | right | said in RQ-014 and §1 |
| 11 | (recheck of 1) With $a_s=0$ only the likelihood factorises: the switches of the script have a Markov prior, so the weights of two neighbours have rank 2, and tables of 2 are not enough | right: the example passed on in 1 had independent switches. A forward sum with tables of 4 agrees with the enumeration for 8 Markov switches (scratch computation) | [[Composition Experiments]] §10; the statement in [[Compositional Inference and Optimisation]] §3 was right |
| 12 | (L25, at `4eeaf1967`) The rule for detaching leaves out assumptions: no direct term, one readout, fixed evidence, a tree; for the free energy stationarity, a differentiable branch and a fixed set of admissible beliefs. The done row is too short | right: in a loop of two unit links the cut gives $0.2764$ in place of $1/5$ (now in the script, both against the dense solve) | conditions, the direct term and the loop in [[RQ-011 Local Gradients After Graph Edits\|RQ-011]]; done row corrected. The direct term and the hard constraint $x=\theta$ are arguments only, not run |
| 13 | (L25) Wrong detached gradients and replays would pass; one line prints `NaN`; every exception counts as an improper belief | right | detached arms: equal to the reference (leaf) or exactly 0; single cuts against the exact derivative with constant messages on the cut wire; every replay against its own central differences, with a gradient of 0 reported as such; only the refusal of an improper belief is caught |
| 14 | (L25) "Wires detached" cannot fail for the free energy, as the driver holds the beliefs fixed | right | said in [[Composition Experiments]] §11; a converged replay that follows the wires of the host, with those of the new factor cut, is compared as well |
| 15 | (L25) "Bit for bit" is checked by one sum and one hash; the timing conclusions hold for one machine | right | predictions compared per record with `==`, parameters per key with `isequal`; the times are named as one machine's, with the reviewer's beside them |
| 16 | (recheck of 12, at `c69a45e53`) The loop is an example, not a rule: a cut *can* be wrong there | right: at $\theta=0$ with the loss half the squared mean of $y$ both gradients are 0 | "can" and "in general" in [[RQ-011 Local Gradients After Graph Edits\|RQ-011]] and the done row |

By the report, Codex confirmed by its own calculations the proof for affine relations, the curvature and gain arguments, the ADMM references, the enumeration for the switches, the Gibbs bounds and the
verdicts on potentials.

These are standalone scripts; the corrected statements have no regression test besides the scripts themselves. The factorisation in 1 was checked for one instance.
