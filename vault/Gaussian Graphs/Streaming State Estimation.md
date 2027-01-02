#benchmark #comparison

> A tracking model that grows by one time step per observation, with sensor dropouts, late readings and a few latent
> regime switches, answered after every step by a fresh solve, a warm start and `edit!` of `IncrementalInference` (T6).
> All agree with an independent Kalman smoother (with regimes: over all assignments). On a 600-step chain, asked for the
> newest state alone, an edit is 8 times faster than a fresh solve; asked for every state, 1.5 times; the warm start is 3
> times slower. With partial sensors and exact mixtures, the regime graphs can almost never be solved (1 of 52 steps);
> with belief propagation, 47 of 52.

> Sources: original to this repository. code: `bench/streaming_state_space.jl`; the library's incremental inference is `lib/Mycelium.jl/src/incremental.md`.

## Setup

```sh
julia --project=bench bench/streaming_state_space.jl                          # 6 to 8 min, one thread
LENTICULUM_SMOKE=true julia --project=bench bench/streaming_state_space.jl     # under 1 min
```

- **Model.** Position and velocity in the plane (4 numbers per step), a position sensor, a velocity sensor every 7th step.
  The position sensor drops out in bursts; some readings arrive up to 20 steps late. 600 steps: 343 plain, 206 in a dropout,
  18 at which the sensor returns, 33 with a late reading.
- **Regime variant.** 60 steps, a latent kick of the velocity at steps 10, 20, 30, 40, 50 (up to 32 assignments), and **one
  sensor of the whole state** in place of the two (why: the last section). Solved with exact mixtures
  (`LinearConstraintFactor` under `MixtureReduction(1024)`) and with belief propagation (`BP`), which collapses mixtures.
- **Methods.** *fresh*: empty store, one tree sweep, then the marginals of all states. *fresh one*: the same sweep, then the
  marginal of the newest state only. *warm*: `transfer` of the previous step's messages, then
  `ResidualSchedule` (every 10th step; every 2nd with regimes). *edit all* and *edit one*: `edit!`, asking for every
  state or for the newest one. Each timed call includes building the edited graph. Parameters are tied by key
  (`params = :move`), so no step compiles anew because of the structure.
- **Criterion, written into the script before the first measured run.** Correct: every marginal within $10^{-8}$ of the
  reference, in posterior standard deviations, and no `exact = true` with a larger error. Faster: median and 99th percentile
  over the last sixth of the stream at most half of *fresh*'s, in each of three repetitions.
- **Changed after the first results** (review of pull request #319): *edit one* was compared with *fresh*, which computes
  the marginals of all states. *fresh one* was added and *edit one* is judged against it. The regime tables had judged
  the last third of the stream instead of the last sixth.
- **Measured** 2027-01-02, a cloud container (4 cores, Xeon at 2.3 GHz, Julia 1.13.4, one thread). The methods take turns
  on the same stream, in a rotating order. One row per timed call is in `bench/results/streaming_state_space.tsv`.

## Correctness

Marginals are checked after every step in the first repetition; *warm* at the steps it runs.

| variant | largest error, all methods | said `exact` | said `exact` and above $10^{-8}$ |
|---|---|---|---|
| no regimes (592 steps) | $6.5\cdot10^{-13}$ | *fresh*, *fresh one* and both edits at every step, *warm* never | none |
| regimes, exact mixtures (52 steps) | $8.8\cdot10^{-14}$ | no method, at any step | none |
| regimes, BP (52 steps) | 0.69 | 1 or 2 steps (error $\le 2\cdot10^{-14}$) | none |

- The messages of *edit all* equal those of *fresh* bit for bit at every step of all three variants.
- What *edit one* leaves uncomputed over a stream, asked for at 7 points of the stream (3 with regimes), agrees too.
- **Exact but not reported so** (cautious, by rule): *warm* always, because its schedule is iterated; every method under
  `MixtureReduction`, whatever the component budget.
- BP's error of 0.69 is on a state or on a regime's probability; it is reported as not exact.
- The log evidence is not checked.

## Latency

Milliseconds per step, no regimes, three repetitions pooled. Latency grows with the stream, so it is given by window.

| steps | method | median | p95 | p99 | MB allocated (median) |
|---|---|---|---|---|---|
| 101–200 | fresh | 22.5 | 30.9 | 33.2 | 23 |
| 101–200 | fresh one | 18.3 | 25.0 | 26.5 | 18 |
| 101–200 | warm | 54 | 78 | 85 | 57 |
| 101–200 | edit all | 14.2 | 21.5 | 23.3 | 13 |
| 101–200 | edit one | 2.5 | 3.3 | 3.7 | 1.4 |
| 501–600 | fresh | 87.6 | 95.9 | 103 | 89 |
| 501–600 | fresh one | 71.1 | 78.8 | 90.9 | 68 |
| 501–600 | warm | 270 | 287 | 304 | 247 |
| 501–600 | edit all | 58.2 | 67.4 | 72.7 | 56 |
| 501–600 | edit one | 8.9 | 10.2 | 14.0 | 4.8 |

- **Criterion, steps 501–600.** *edit one* against *fresh one*: met (median 7.95 to 8.14 times, p99 7.4 to 9.8).
  *edit all* against *fresh*: not met (1.28 to 1.55). *warm* against *fresh*: not met (0.31 to 0.38, that is, slower).
- **The ratios depend on the run and the machine.** An earlier run of the same script without *fresh one*, on a container at
  2.1 GHz, had *fresh* at 172 ms and *edit one* at 10.0 ms, 17 times apart; in this run the two are 10 times apart. *edit all*
  (1.35, here 1.5) and *warm* (0.30, here 0.33) moved less. A reviewer's run on a desktop computer had *fresh* at 121 ms and
  *fresh one* at 79 ms.
- *warm* computes every message at least once before it can stop, so it cannot be cheaper than a sweep. 5 to 8 of its 30
  samples per window include compilation (1 to 11% of its time; cause not looked into).
- *edit one* computes a median of 5 messages or fewer at every length, and still goes from 1.0 to 8.9 ms: the rest is work
  on the whole graph, as [[incremental]] says.

Median ms by what happened, steps 501–600:

| method | plain | dropout | return | late |
|---|---|---|---|---|
| fresh | 86.8 | 88.2 | 90.6 | 85.2 |
| fresh one | 70.2 | 71.9 | 73.6 | 68.5 |
| edit all | 59.9 | 28.8 | 62.4 | 58.8 |
| edit one | 8.9 | 8.8 | 9.4 | 8.6 |

**Why *edit all* gains so little.** A reading changes the backward messages of the whole chain, by less and less, but in
this model never by nothing. When step 599 is appended, the message from the transition into step $t$ to $x_{t-1}$ changes by:

| steps back | 1 | 3 | 10 | 30 | 100 | 200 | 589 |
|---|---|---|---|---|---|---|---|
| relative change of the precision | 1.3 | 0.16 | $1.5\cdot10^{-3}$ | $1.4\cdot10^{-9}$ | $4\cdot10^{-16}$ | $4\cdot10^{-16}$ | $3\cdot10^{-16}$ |

From about 100 steps back the change is rounding, but the bits differ, so no message is restored and the messages
towards the past are computed (1876 of the 4338 that a fresh solve computes, median of steps 501–600). A step without a reading changes nothing behind it, and there the restoring works. The 2-dimensional chain
of [[incremental]] stopped after about 300 messages for new data; this one does not.

## With regimes

| steps | method | median ms, exact mixtures | p99 | median ms, BP | p99 |
|---|---|---|---|---|---|
| 9–20 | fresh | 2.7 | 6.2 | 1.22 | 1.74 |
| 9–20 | fresh one | 2.4 | 5.6 | 1.13 | 1.63 |
| 9–20 | edit all | 2.1 | 4.8 | 0.97 | 1.31 |
| 9–20 | edit one | 0.73 | 0.97 | 0.50 | 0.67 |
| 51–60 | fresh | 20.9 | 24.2 | 3.03 | 3.92 |
| 51–60 | fresh one | 18.5 | 23.7 | 2.87 | 4.04 |
| 51–60 | warm | 30.2 | 32.6 | 4.18 | 4.40 |
| 51–60 | edit all | 4.6 | 5.7 | 1.04 | 1.33 |
| 51–60 | edit one | 1.54 | 2.11 | 0.82 | 1.11 |

By the criterion both edits are faster over steps 51–60, in both variants (*edit one* against *fresh one*: 10 to 12 times
with exact mixtures, 3.5 with BP). **For *edit all* this says little:** those 10 steps are all in one dropout, so each
appends a state without a reading. Where readings arrive (the plain steps, 9–20 and 37–40), *edit all* takes 2.4 ms and
*fresh* 3.0 ms with exact mixtures. The stream's seed was not chosen for this and was not changed after seeing it.

## Memory

Held objects (`Base.summarysize`), no regimes: at 600 steps (2594 edges) 2.8 MB for the graph and store of *fresh*, 2.2 MB
for *edit all*, 1.7 MB for *edit one*; all grow linearly. With exact mixtures at 60 steps: 0.78, 0.71 and 0.33 MB. What a
step allocates is in the latency tables; the process's peak memory was not measured.

## What cannot be solved: regimes with partial sensors

With the position and velocity sensors of the first variant, one fresh tree sweep per step. This is **another stream** than
the measured regime stream: the same seed and switching steps, but two partial sensors, which also draw other random numbers,
so its dropouts and readings are not those above.

| variant | solved | message of the refusal |
|---|---|---|
| exact mixtures | 1 of 52 | "a MixtureReduction() node expands mixture inputs into proper Gaussian components; …" |
| BP | 47 of 52 | "belief_mean: the extended Gaussian is flat along 2 direction(s)" (or: "declared improper") |

A state seen by a position sensor alone sends a likelihood that is flat in two directions. Behind a switching factor it is
a mixture of such likelihoods, which the next factor neither expands (`mixture_message` needs proper components, as its
docstring says) nor collapses (an improper mixture has no moments). The library refuses; it does not answer wrongly. The
full-state sensor of the variant above avoids this: then every message is proper or says nothing.

## Not measured

A warm start by flooding (a prototype needed about 150 sweeps on a 300-step chain, and it is not in the script), a fresh
solve with a reused schedule, more than one thread, GPUs, Float32, longer than 600 steps, regime streams longer than 60
steps or more than five switches, other seeds, and any model learned from data.
