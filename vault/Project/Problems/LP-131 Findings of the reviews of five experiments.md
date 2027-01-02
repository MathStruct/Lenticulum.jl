#problem

> **Status: closed (2027-01-02).** Reviews by other models of the merged pull requests #291, #293, #295, #303, #305 and #315 (the branch `mail/local`, `replies/L-023-*.md`). Each finding was recomputed from the stored rows or read at its place before anything was changed. Corrections of wording and numbers, two small changes of scripts and stronger tests; no benchmark was run again.
> Related: [[Compositional Benchmark]], [[Training over Queries]], [[Parallelism and Compilation]], [[Separate Support and Density]], [[LP-126 Findings of the reviews of the ten tasks]].

> Sources: the reviews, written by Mistral 5 Flash, GLM 5.3 (#291 second reader, #315) with the findings checked by Claude; code: `bench/compositional/summary.jl`, `bench/sparse_solves/summary.jl`, `bench/query_training.jl`, `bench/support_density.jl`, `gpu/plates.jl`, `lib/Mycelium.jl/test/anderson_coverage.jl`, `lib/Mycelium.jl/test/blocks_coverage.jl`

## T4, the compositional benchmark (#291)

| # | finding | right? | what was done |
|---|---|---|---|
| 1 | The note says a verdict counts every measure the method reports; the code and the protocol leave out the log odds | yes. With them `loopy`, `loopy+damping`, `windows` and `prior` are wrong in 90 of 90 switching runs (75, 75, 69, 64 without); falsely confident runs are more by 15, 15 and 21. Over all rows 80 runs with log odds off by more than 0.1 are called close (78) or exact (2) | [[Compositional Benchmark]] says that the log odds are not graded and reports both counts |
| 2 | "Exact for the model with that noise" for the soft clamp is not measured: the 20 contradictory runs have no stored error | yes | Said to be argued. The deviation of $10^{-4}$ is stated for the cases with an answer |
| 3 | 40 to 70 s of compilation; the largest stored value is 73.4 s | yes | 44 to 73 s |
| 4 | "A reference never uses the library": the equations are read off the library's factors, and `dense` shares `joint_solve` | yes | `PROTOCOL.md` says so |
| 5 | Medians include runs that did not converge | in part: the column *ok* shows the count | One sentence |
| GLM | The times $T=300$ (4.0 and 3.9 s) and of the whole runs are stored nowhere | yes | Said |
| GLM | Residual scheduling converges on the wide graph too | yes | Added |
| GLM | A fixture case that an adapter skips gets no row, against the protocol | yes | Listed in `PROTOCOL.md`; the script and the rows are unchanged |

## L37, training over queries (#293)

| # | finding | right? | what was done |
|---|---|---|---|
| 1 | The sensitivity runs are printed only | yes | `query_training.jl` writes `sensitivity.tsv` (smoke run). The stored tables are from before, and the note says so |
| 2 | "Equal compute" is an equal number of gradients, not equal time | yes | Said |
| 3 | The rate 0.03 is not that of `symmetry_learner.jl`, which has 0.003 | yes | Corrected; the decay schedule is the same |
| 4 | "Gives the common source's answer": measured is a distance of 0.25 or more from the right answer | yes | Reworded |
| 5 | "At a price" by the upper end of the interval | no: the note states that rule. For *rare* the interval is about $-0.013$ to $0.046$, so the price itself is not established; the note says that it comes from two seeds | nothing |
| 6 | The control with the exact table compares it with itself | no defect: it checks the measure | nothing |

## Q60, the coverage tests (#295)

| # | finding | right? | what was done |
|---|---|---|---|
| 1 | The Anderson test would pass if the memory were dropped when duals arrive | yes | The first dual sweep must add to the memory. With `anderson.jl` changed to drop it, the new check fails in all 4 seeds. The Float64 sweeps before are 5, not 3: after 3 the memory held one image |
| 2 | The comment says variances; compared are precisions | yes | Corrected |
| 3 | Trivial blocks are only compared with themselves; lengths 1 and 4 are at distance 0, other blocks give Inf | yes | `@test_broken`. `blocks.jl` is unchanged |
| 4 | Adapted blocks: type name only, no element type, no columns of the store | yes | Both are checked |
| 5 | The report behind the coverage figures is stored nowhere | yes; the percentages are in the done note | nothing |

## I32, plates on a GPU (#303)

| # | finding | right? | what was done |
|---|---|---|---|
| 1 | "With a shared precision the GPU wins from about $10^4$ replicas" does not hold at $10^4$ for small $d$ | yes, by the tables of `gpu/device_benchmarks.md` | [[Parallelism and Compilation]] and the row I35 of the backlog give the sizes by $d$ |
| 2 | The 4.6 s and 0.41 s of `plate!` are in no stored output | yes | "Measured by hand" in `gpu/device_benchmarks.md` |
| 3 | `plates.jl` prints the difference of CPU and GPU without a tolerance, and leaves out `improper` | in part: that the CPU is the reference was stated | Said in `gpu/device_benchmarks.md` |
| 4 | The counts of `_host_values` | no | nothing |

## I54, sparse solves (#305)

| # | finding | right? | what was done |
|---|---|---|---|
| 1 | "Krylov does not win" holds for reused full-rank solves only: one fresh solve is fastest with a Krylov method on five problems | yes: plates 10 to 10 000 and the 16 × 64 grid with prior variance 1 | `bench/sparse_solves.md` and the row I54 |
| 2 | The means of the backends count pairs that did not converge | yes: 0.93 over 44, 0.86 over the 40 where both converged; GMRES 0.76 over 18 | Both are given. Condition A2 fails at 0.86 too |
| 3 | 15 times fewer bytes is the in-house MINRES, 10 ms is KrylovJL's (13.8 times) | yes | Both named |
| 4 | `summary.jl` lets a solve that reports failure into the timing ratios if its error is small | yes | Filtered, and also out of the reference time. Recomputed from the stored rows, two lines of `tables.md` change: KrylovJL MINRES + BJ worst 90.9 → 31.0, mean 10.6 → 9.4, fresh/reused 1.29 → 1.31, bytes 644 → 730, failed rows 1 → 2; KrylovJL CG + BJ 80.7 → 25.7, 9.5 → 8.4, 1.28 → 1.29, 589 → 672, 1 → 2. No verdict changes |
| 5 | The sentence on the restart is the wrong way round | unclear wording | Rewritten with both numbers |
| 6 | `restart.tsv` has grid rows the script no longer writes; the spectral radii are stored nowhere | yes, by `message_adjoint.jl`: its graphs are chains and exact grids, and the radius goes to stderr | Said |
| 7 | The large references start from the block QR under test | yes | Said |
| – | One corrected solve costs a third more: only when reused (1.33), 1.14 when fresh | yes | Both given |

## F62, support and density (#315)

| # | finding | right? | what was done |
|---|---|---|---|
| 1 | The gradient check takes the first and last entry of each array | yes | All entries (smoke run passes). The note says what the stored run checked |
| 2 | `train_joint` does not clamp $\log\lambda$ after the last step | yes | Said in [[Separate Support and Density]]; whether it happened is not stored. The training is unchanged |
| 3 | Three brackets in nats are rounded twice | yes | 0.09, 0.11, 0.43 |
