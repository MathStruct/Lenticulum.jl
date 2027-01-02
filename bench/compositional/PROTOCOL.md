# Protocol of the compositional benchmark (T4)

Written before the first full run. A later change is listed at the end with its date and reason.

One model is wired from small factors, one property of the wiring is varied, and every method gets the same
instance. The question is not only how large the error is, but whether the method **says** that it is wrong.

## Axes and cases

| family | axes, crossed | model | from |
|---|---|---|---|
| `chain` | length $T$ × mask of the sensors (`all`, `half` at random, `gap`: the middle 80 % missing, `last`: only the last one) | constant velocity in $\mathbb R^2$, position sensors | `ssm_data` of `rxinfer_baseline.jl` |
| `width` | treewidth $n$ of an $n\times n$ grid × variance of the priors | scalar Gaussian grid | `grid_graph` of `bp_grid.jl` |
| `wide` | a graph on which the means of loopy BP diverge | four variables, four factors of three | `wide_graph` of `gain_bounds.jl` |
| `switching` | rarity $\varepsilon$ of the second regime × size $k$ of an outlier in one sensor, against the model | ten states, nine binary switches | `instance` of `switching_elimination.jl` |
| `singular` | noise of the motion × noise of the sensors, both down to $10^{-12}$, and a nearly flat prior | the chain with $T=20$ | as `chain` |
| `clamp` | one position clamped exactly twice, to values that differ by $\delta$ | the chain with $T=20$ | as `chain` |
| `edits` | kind of edit × variance of the priors | a grid, inference started from the old messages | `grid_graph`; edits as in `gain_repair.jl` |
| `fixtures` | the cases of [Small Adversarial Cases](../../vault/Research%20Questions/Small%20Adversarial%20Cases%20for%20Relational%20Models.md) that the library's adapters support | see there | `bench/adversarial/` |

## References

A reference never uses the library's inference, and is computed in more precision or by enumeration. For the graph families its equations are read
off the library's factors (`equations` in `reference.jl`), and the competitor `dense` solves the same equations with the same `joint_solve` in `Float64`: an error
in reading the factors would be in both.

- `chain`, `singular`, `clamp`: Kalman filter and Rauch–Tung–Striebel smoother in 256-bit arithmetic, and $\log p(y)$ from the
  prediction errors.
- `width`, `wide`, `edits`: the joint precision matrix, solved in 256-bit arithmetic.
- `switching`: all $2^9$ switch sequences, each with the moments of the joint Gaussian (`enumerated`).
- `fixtures`: the expected values stored with each case.
- `clamp` with $\delta\ne0$ has no answer: the evidence has density zero. The right result is a refusal.

## Methods

Library methods are named after the call. Every family has a competitor outside the library, and a control that must fail: if a
control is not far off, the case does not test anything.

| family | library | competitors | control |
|---|---|---|---|
| `chain` | `tree`, `kalman_smoother`, `smooth_chain`, `flooding` | dense Cholesky, RxInfer (full size only) | `local`: each state from its own sensor and prior |
| `width`, `wide` | `flooding`, `spanning`, `spanning+anderson`, `residual`, `flooding+damping`, `cluster` (exact) | dense Cholesky | `local` |
| `switching` | `cluster` (exact), `loopy`, `windows` (clusters of three steps) | exact elimination, forward pass that merges to 1 or 4 components | `prior`: the switches without evidence |
| `singular` | as `chain` without `flooding` | dense Cholesky | – |
| `clamp` | `hard` (exact constraint), `soft` (noise $10^{-8}$, as the documentation of the hard one describes) | – | – |
| `edits` | `fresh`, `warm` (`transfer` of the messages) | dense Cholesky | `stale`: the answer before the edit |

Iterative methods stop at a message residual of $10^{-10}$ or after a fixed number of sweeps (full: 1,000; smoke: 200).
No method is tuned per case.

## Measures

One instance gives one number per measure, the largest over all variables.

- `err_mean`: error of a posterior mean in units of the exact standard deviation.
- `err_sd`: relative error of a posterior standard deviation.
- `err_logz`: absolute error of $\log p(\text{evidence})$, where the method gives one.
- `err_prob`, `err_logodds`: absolute error of a switch probability, and error of its log odds. A rare event can have a small first and a large second.
- `err_abs`: for `fixtures`, the largest absolute error over the requested values.
- `time_s`: one call, without compilation (each method runs once on the smallest case before). Building the graph counts.
- `compile_s`: compilation inside the call, which `time_s` leaves out. After the first run of a method it is what a new structure costs. The tables give the largest of a case.
- `alloc_bytes`: bytes allocated in that call. It is not the peak memory.
- `sweeps`: for iterative methods.

## Outcomes

Every pair of instance and method is a row, also when it fails.

- `status`: `ok`; `not_converged`, by the method's own report; `refused` (an `ArgumentError` or `DomainError`, with its text); `error` (any
  other exception, or a non-finite answer); `skipped`, with the reason.
- `claim`: `exact`, `converged` or `none`, what the method says about its own answer. Direct methods claim `exact`. A warning during the call turns the claim into `none`
  and is kept in `detail`: the method has said that something is off. Approximations that report nothing claim `none`.
- `verdict`: from the largest of `err_mean`, `err_sd`, `err_logz`, `err_prob`, whichever the method reports: `exact` up to $10^{-6}$, `close` up to $0.1$, else `wrong`. A refusal is `right`
  if no answer exists and `needless` otherwise. An answer where none exists is `wrong`.
- **False confidence** is a row with the claim `exact` and a verdict that is not `exact`, or the claim `converged` and the verdict `wrong`.
  The second can be a property of the method (loopy BP has wrong variances at convergence) and not a defect.

## Seeds and intervals

Instance $i$ uses `Xoshiro(1000 + i)`, the same for all methods, so methods are compared on equal instances. Full: 10 seeds, smoke: 2. Expensive cases run for two seeds at full size as well (listed under the changes).
The summary gives the median and an interval for the median from order statistics, without an assumption on the distribution: the second smallest and the second largest of 10
(coverage 97.9 %), or the smallest and largest of 2 (50 %). For a rate it gives the 95 % interval of Wilson. A deterministic case has no interval.
`fixtures` and `wide` have no random part and run once.

## Result format

`results/<size>.tsv`: lines starting with `#` give the provenance, then a header and one row per run, tab separated, empty where a
measure does not apply. Columns:

`family case seed method status claim verdict expected err_mean err_sd err_logz err_prob err_logodds err_abs sweeps time_s compile_s alloc_bytes detail`

`case` is `key=value` pairs separated by `;`. The summary (`results/<size>.md`) is computed from the rows alone:
`julia bench/compositional/summary.jl results/full.tsv`.

## Not covered

Learned and nonlinear relations in a graph (folds, tangencies: only through `fixtures`), discrete graphs of larger
treewidth, edits of switching graphs, masks on loopy graphs, sequences of many edits, Float32, GPUs, training.

## Second part: wiring varied in more ways

Written on 2026-12-31 before the first full run of these families. Same rows, outcomes, seeds, stop rules and summary as
above; what differs is said here. Later changes are listed under "Changes to the second part".

| family | axes, crossed | model | reference | library | outside | control |
|---|---|---|---|---|---|---|
| `masks` | mask of the sensors (`all`, `half` at random, `hole`: the middle block is missing, `corner`: one sensor) × size $n\in\{4,8\}$ × variance of the priors $\{1,10^2\}$ | $n\times n$ grid, links of variance 0.1, a prior on every variable and a sensor of variance 0.1 where the mask has one | joint precision, 256 bits | the loopy schedules and `cluster` of `width` | dense Cholesky | `local` |
| `switching_edits` | kind of edit (new reading of a sensor, sensor removed, sensor added, evidence on a switch, one step of the dynamics removed) × rarity $\varepsilon\in\{0.15, 10^{-3}\}$ | the switching chain with eight states, edited at a random inner step | all $2^7$ switch sequences, each with its joint Gaussian | `cluster`, `cluster warm`, `loopy`, `loopy warm` (both warm ones: `transfer` of the messages from before the edit) | the sequences with at most two steps in the second regime | `stale` |
| `sequences` | number of edits made (1, 5, 10, 25, 50) × variance of the priors $\{1,10\}$ | a $5\times5$ grid; every edit at random: sensor added, removed or read anew, link weakened or strengthened, removed or added | joint precision, 256 bits | `fresh` and `carried` (messages transferred along all edits), each by flooding and by spanning trees with Anderson | dense Cholesky | `stale`: the answer before the first edit |
| `discrete` | side $n\in\{3,4,6,10\}$ of a binary grid (treewidth $n$) × coupling $J\in\{0.2, 0.6, 1.2\}$, all positive or of random sign | unary and pairwise tables, fields at random | forward–backward over whole columns ($2^n$ states), checked against enumeration for $n\le4$ | `flooding`, `flooding+damping`, `residual`, `spanning`, `spanning+anderson`, `cluster` (one, exact), `columns` (one cluster per column) | naive mean field | `local`: each variable from its field |
| `f32_chain`, `f32_grid`, `f32_switching` | everything in Float32: the chain (length $\times$ noise), the grid (size × variance of the priors), the switching chain (rarity × outlier) | as above | as above, from the Float32 numbers that the model holds | as above | as above | `local`, `prior` |

In the smoke run: two seeds, the small sizes (binary grids of side 2 and 3), 6 edits instead of 50.

**What counts as a failure.** The verdicts and false confidence as above. In the `f32` families a verdict is `exact` up to $10^{-3}$ instead of
$10^{-6}$ (about $\sqrt{\varepsilon}$ of Float32 is $3\cdot10^{-4}$), `close` up to 0.1 as before; iterative methods stop at a residual of $10^{-5}$.
In these families an answer that is not held in Float32 is noted in `detail`. An edited model that answers as before the edit is `wrong` like any
other. A refusal of `cluster` above its limit of $2^{16}$ joint states is expected from its error message and is still recorded as `needless`,
since the model has an answer. For the outside competitors and the controls, a failure says something about the instance, not about the library.

### Changes to the second part

All on 2026-12-31, after smoke runs and timing single calls, before the first full run of these families.

- `discrete`: `cluster` at $n=4$ runs for two seeds (about ten seconds a run), `columns` at $n=6$ for one (about 45 s a run); the other seeds are
  rows with the status `skipped`.
- After the first full run, which was stopped after an hour with `discrete` unfinished: `columns` at $n=6$ runs only at $J=0.2$ and seed 1.
  At $J\ge0.6$ a run took up to three minutes (one run per case, seen in that run). The four processes of the full run were rearranged.

- Before the same run: the smoke run took 145 s, above its two minutes, mostly compiling. Its processes now run with `-O1` (104 s). The full run
  is as before, but in four processes instead of three, so no core stays free.

- After the second full run, whose rows are kept (`results/full-second.tsv`, the rows of the families above; 23 minutes in four processes): the
  harness had returned the standard deviations of `kalman_smoother` and `smooth_chain` in Float64 (`columns_sd`), so the note "not Float32" was
  false there. Fixed, and `f32_chain` run again alone: no status, claim or verdict changed. The processes were rearranged once more for the time.
  The rows of the first part were compared with `results/full.tsv`: all 3899 have the same status, claim and verdict.

- After a review (L-026-325): #312 (LP-130) had changed `tree_schedule` after the rows were made. Both parts were run again at commit `bfe610f`
  (20 minutes on four cores). `results/full-second.tsv` is replaced by these rows; `results/full-after312.tsv` holds the families of the first part
  with `tree_schedule`. A carried run of `sequences` that fails is now noticed also when the fresh one succeeds; none failed.

## Changes after the first runs

All of 2026-12-31, after two smoke runs and four aborted full runs, before the run whose rows are kept. No threshold was changed, and no case was removed.

- `chain`, `flooding`: for $T\ge100$ only the first two seeds run, and $T=1000$ not at all, because a message needs two sweeps per step and
  the limit is 1,000. The first full run spent most of its time there. The other seeds are rows with the status `skipped`.
- `compile_s` is a new column. The third full run showed that each random mask at $T=1000$ costs `tree` about a minute of compilation, which
  the time without compilation hid. For the same reason `tree` runs that mask at $T=1000$ for two seeds, and skips the others.
- RxInfer's model ends at the last sensor, and the later steps are predicted by the adapter: its first version failed on every mask without a
  sensor at the last step, through the adapter and not through a wrong answer of RxInfer.
- `clamp`: where the library gives marginals but refuses the free energy, the marginals are graded and the refusal is kept in `detail`. Before,
  the whole answer counted as refused.
- `switching`: the last sensor is a relation to an observed variable instead of a Gaussian factor, because the free energy of the clustered graph fails
  when only a Gaussian factor is left outside the cluster. The model is the same. The failure is described in the pull request of T4.
- `width`: $n=12$ runs for two seeds, not ten, since one instance takes half a minute. `edits`: a prior variance of 10 is added, and 100 runs for two
  seeds. There the start, which is not measured, needs more than 5,000 sweeps, and gets up to 10,000. The fourth full run ended in an error at this point.
- Both sizes are split over processes, one thread each: four for the smoke run, three for the full run (four cores). All methods of a family run in
  the same process, so they compare with each other; the absolute times contain whatever the processes take from each other.

Added 2027-01-02 after a review, without a new run:

- The verdict leaves out `err_logodds`, which is stored. The counts with it are in the note [[Compositional Benchmark]] (`vault/Gaussian Graphs/`).
- `fixtures`: a case that a library adapter does not support gets no row, against the rule under *Outcomes* (`fixtures_family` in `families.jl`).
