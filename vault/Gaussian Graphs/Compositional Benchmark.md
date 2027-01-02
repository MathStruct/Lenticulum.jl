#benchmark #comparison

> One protocol for comparing inference methods on graphs whose wiring varies in one property at a time: chain length and masks,
> treewidth, rare events against outliers, nearly noiseless relations, contradictions, edits. Each answer is compared with an exact
> reference, and with what the method says about itself. The library is exact on chains, on clustered grids and on clustered switching
> chains, and refuses contradictory hard constraints. It is bad at four things: `tree_schedule` can be tens of standard deviations
> off and still report an exact answer when all noises are near $10^{-12}$; loopy schedules converge to wrong variances; a new graph structure of
> 1,000 steps costs about a minute of compilation; and exact clusters are about 2,000 times slower than a dense solve on a $12\times12$ grid.

> Sources: original to this repository. code: `bench/compositional.jl`, `bench/compositional/PROTOCOL.md`; rows: `bench/compositional/results/full.tsv`, `bench/compositional/results/smoke.tsv`.

## Setup

The axes, references, competitors, thresholds and the row format are in `bench/compositional/PROTOCOL.md`, which was written before the first run and lists
what changed since.

```sh
julia --project=bench bench/compositional.jl                          # about 12 min on four cores
LENTICULUM_SMOKE=true julia --project=bench bench/compositional.jl     # 1 to 1.5 min, two seeds
```

Measured 2026-12-31 in a cloud container (four cores, Julia 1.13.4), three processes at once with one thread each. All numbers below are medians over 10
seeds (two where that is said) of the largest error over the variables. The complete tables, with intervals, are in `bench/compositional/results/full.md`.
Times are without compilation; the times of the whole runs are not stored. An error in "sd" is in units of the exact posterior standard deviation. A verdict is *exact* up to $10^{-6}$ and *wrong* above $0.1$,
in the error of a mean, of a standard deviation, of the log evidence or of a switch probability, as far as the method reports them. **The error of the
log odds is stored but not graded** (`PROTOCOL.md`, outcomes). For rare events that matters, so point 4 gives both counts. The medians include the runs that did not converge; the column *ok* of the complete tables counts those that did.

**False confidence** is a claim that the error contradicts: the method says *exact* and is not, or says *converged* and is wrong.

## What the library is good at

| case | method | result |
|---|---|---|
| chains to $T=1000$, every mask | `tree_schedule`, both `kalman_smoother`s | exact in all 352 runs, as RxInfer in its 120 |
| the same, time at $T=1000$ | `kalman_smoother` / `smooth_chain` | 12–19 ms / 2–3 ms; RxInfer 120–230 ms, a dense solve 240–350 ms |
| all nine pairs of noise in $\{1, 10^{-6}, 10^{-12}\}$, normal and flat prior | `kalman_smoother(method = :scan)` | exact in all 180 runs, the only method of which that holds |
| grids to $12\times12$ | `cluster` | exact in all 96 runs, also with a prior variance of $10^4$ |
| switching chains, rare regimes to $10^{-6}$, outliers to 20 standard deviations of the sensor | `cluster` | exact in all 90 runs, log odds included; 0.2 s, where the elimination of `bench/switching_elimination.jl` takes 0.4–0.6 s |
| two exact clamps that contradict each other | `HardConstraintFactor` | refused in all 20 runs |
| grids with weak priors | `AndersonSchedule` over spanning trees | converged in all 96 runs. The other schedules hit 1,000 sweeps in 28 to 54 of them |

## What it is bad at

**1. `tree_schedule` is wrong and says exact when everything is nearly noiseless.** With noise $10^{-12}$ in motion and sensors and a prior of variance 1, the
means are off by 67 standard deviations (interval 0.6 to 200) and the log evidence by 770, in all 10 runs with `exact = true` and without a warning. With the same noise and
a flat prior the same method is right to $2\cdot10^{-8}$, and `kalman_smoother` is right in both. Milder loss: up to $6\cdot10^{-4}$ standard deviations with a flat prior
and ordinary noise. The documentation of `smooth_chain` recommends `tree_schedule` for such chains. The cause is probably that the
messages are in information form, where a nearly singular precision matrix loses the small directions; this was not proved.
**Fixed on 2026-12-31** ([[LP-130 Nearly noiseless Gaussian chains]]); the rows here are from before. The information form was not the cause.

**2. `smooth_chain` has wrong log evidence with small noise.** Means and variances stay good in most cases, but the log evidence is off by 0.04 to 0.4 as soon as one
noise is $10^{-12}$. It warned in 20 of the 57 wrong or 63 close runs; 47 runs were wrong with a silent claim. The dense solve fails in the same way (67 wrong), so this is the
information form and not the implementation.

**3. Loopy schedules converge to wrong variances and evidence**, as theory says. On grids the means are right at convergence and the standard deviation is off by 2–3 % with a prior
variance of 1, by 46–73 % with 100 and by up to 97 % with $10^4$. The report says *converged* and nothing else. The better a schedule converges, the more often it is
falsely confident: 76 of 96 runs for Anderson, 22 for flooding. On the graph with factors of three, flooding diverges to means of $10^{61}$ standard deviations; damping, spanning trees, Anderson and residual scheduling converge.

**4. Rare events break the loopy switching graph.** Its means are off by 0.03 to 1.1 standard deviations, and the log odds of a switch by 4 to 11 where the regime has probability $10^{-6}$.
With a rare regime ($10^{-3}$ or less) and an outlier of 0 or 5, 3 to 5 of 10 runs do not converge. Clusters of three steps are not reliably better: 69 of 90 runs wrong against 75.
These counts are the protocol's, without the log odds. With the log odds graded too, `loopy`, `loopy+damping` and `windows` are wrong in all 90 runs (75, 75 and 69 without), as is the control
`prior` (64 without), and falsely confident runs are more by 15, 15 and 21 (59, 63 and 64 without). The exact methods are unchanged. A forward pass that merges to 4 components
needs 0.02 ms and has the last switch right to about $10^{-3}$ in the median, but answers only the last switch and the evidence.

**5. A new structure is compiled anew.** At $T=1000$ the first call on each mask costs `tree_schedule` 44 to 73 s of compilation, for 0.2–0.6 s of work; at $T=100$ 2 to 4 s for 13–45 ms. RxInfer
compiles once. The compilation is about half in building the graph and its parameters and half in `infer!` ($T=300$: 4.0 and 3.9 s, one run, measured by hand and not stored). Known as row I1 of
[[Backlog I Inference and Graph Execution]]. Without compilation `tree_schedule` is at $T=1000$ 1.4 to 2.8 times slower than RxInfer and 15 to 53 times slower than `kalman_smoother`.

**6. Exact clusters are slow.** On the $12\times12$ grid 5 s against 2.5 ms for the dense solve, on $8\times8$ 0.43 s against 0.5 ms. Flooding on a chain costs like $T^2$: 3 s at $T=100$ with all sensors.

**7. A warm start after an edit helps little, unless the edit is a weak long link.** Sweeps with the old messages over sweeps from scratch, median over 10 seeds ($6\times6$ grid, flooding):

| edit | prior variance 1 | prior variance 10 |
|---|---|---|
| add a sensor | 0.98 | 0.97 |
| remove a sensor | 0.98 | 1.01 |
| strengthen a link | 0.82 | 0.77 |
| remove a link | 0.79 | 0.76 |
| close a long loop | 0.58 | 0.20 |

A sensor changes every mean, so the old messages are as far away as none. Both starts end in the same wrong variances. With a prior variance of 100 neither converges within 1,000 sweeps, except
the warm start after the long loop (100 sweeps; two seeds).

**8. A soft clamp answers a contradiction.** With noise $10^{-8}$ in place of the exact constraint, two clamps that differ by $10^{-6}$ or by 1 give an answer that claims to be exact, in all 20 runs. No error is stored for these runs, since
the reference is a refusal. That the answer is exact for the model with that noise, which is what the documentation of the soft form describes, is argued and not measured. No warning says that the evidence was contradictory.
Where an answer exists (one clamp, or two that agree), the standard deviations differ from the hard clamp's by up to $10^{-4}$.

**9. Fixtures.** Of the 23 checks of [[Small Adversarial Cases for Relational Models]] that the library's adapters support, 4 miss: loopy BP on RQ006 (a variance off by 0.053) and the circle's F29, L28 and L30. All four were known.

## What the comparison does not say

- The thresholds are a choice. The *wrong* verdict of the loopy methods on grids of $8\times8$ and more with a prior variance of 1 comes from the log evidence alone.
- The 95 % intervals are over instances of one random family each. They say nothing about other graphs.
- Times contain what three processes on four cores take from each other, and come from one container.
- Methods that answer less are graded on less: the forward pass gives no means, the elimination no standard deviations, and the loopy switching runs no evidence.
- The adapter for RxInfer ends the model at the last sensor and predicts the rest itself, because RxInfer refuses a last state without a sensor.
- Not covered: learned and nonlinear relations in a graph, discrete graphs of larger treewidth, edits of switching graphs, masks on loopy graphs, sequences of many edits, Float32, GPUs, training.
- Not reviewed by a person or another model.
