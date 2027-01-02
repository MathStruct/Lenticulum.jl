#implementation

> Incremental inference on trees (I10): after an edit, `IncrementalInference` reuses every message the edit cannot have
> altered and computes the others when they are asked for. Every message equals the one of a fresh solve bit for bit. In a
> chain of 1000 steps one marginal after an edit takes 0 to 5 messages instead of 9000, and 6 to 13 times less time; the rest of
> the time goes into rebuilding the graph. All messages take 1.5 to 9 times less time.

> Sources: original to this repository. code: `incremental.jl`, `../../../bench/incremental_inference.jl`; tests: Lenticulum `test/incremental_inference.jl`

Builds on [[edits]] (the builder, `transfer`) and on the Gibbs sampler's updates on demand ([[sampling]], I38).

## Which messages stay valid

On a tree a directed message is a function of what lies behind it: the message from factor $f$ to variable $v$ of the component that holds $f$
when the edge is removed, the message from $v$ to $f$ of the component that holds $v$. It does not read the target's side, which is why loops
and cavity-reading rules are refused. So:

| edit | edited nodes | messages that can change |
|---|---|---|
| new data, new noise, new parameters, another factor | the factor (with tied parameters: every factor that reads the key) | those with the factor behind them |
| factor appended or removed | the factor and its variables | those with one of them behind them |
| variable appended or removed | the variable and its factors | the same |
| pin set, moved or released | the variable | those with the variable behind them |

A pinned variable sends its point whatever it receives, so nothing behind it counts beyond it. One edited node changes one of the two
messages of every edge: **all marginals can need about half of a full solve**, wherever the edit is. One marginal needs only the
messages on the path from the edit.

The edit is not declared. The new graph is compared with the held one by name: a node is edited when its factor, rule, parameters, state,
pin or ordered list of edges differ. The order counts because it decides in which order messages are multiplied, and so the last bit.

## How

- **Clearing.** A walk from the edited nodes clears their outgoing messages and what depends on them. A message in the store is
  current; one that is not is missing, never old. This also keeps old messages out of the cavities that the message rules are given.
- **On demand.** A query computes the missing messages towards its variable, behind-first, by `_step!`, as a tree sweep does.
- **Restoring.** The old value of a cleared message is kept outside the store, with the revision at which it was last current and the
  revision at which its value last changed. If no input has changed since, and the node was not edited, it is put back without being computed.
  The comparison is of bits, not within a tolerance, so nothing is approximated. In a chain that forgets, the effect of an edit
  falls below the last bit after some steps and the computing stops there.
- **Ownership.** Factors, parameters and pins are copied in. An array changed in place outside is seen when it is given again.
- **Parameters by `Dict`.** The type of a `NamedTuple` tree changes with each structure and its readers are compiled anew ([[passing]],
  "Compilation per structure"). `marginals(inc)` still builds a `NamedTuple` of all variables; `marginal(inc, :x)` does not.

## The interface

`IncrementalInference(g, ps, st)`; `edit!` with a function of the builder, a new graph, or only `ps`, `st` and `pins`; `propagate!(inc; targets)`;
`marginal(inc, :x)`; `marginals(inc)`. An edit that is refused (a loop, plates, a factor without `exact_messages` or `repeatable_messages`, state,
a key that no node reads) leaves the object as it was.

The report counts messages: `total == kept + restored + computed + missing`. Its `exact` means what it means for a tree sweep and uses the
same rule (`_inexact_reasons`): a tree on which a mixture is collapsed gives the full sweep's answer and says that it is not exact. As for a tree
sweep, `exact` is about the algorithm and not about rounding: the loss with nearly noiseless relations ([[Compositional Benchmark]], item 1) is the same here.

A graph with a loop is refused and not warm-started: there a message depends on itself, so each is out of date after any edit. `transfer` with an
iterated schedule is the warm start, and it saved few or no sweeps when a sensor was added or removed ([[Compositional Benchmark]], item 7).

## Measured

`bench/incremental_inference.jl`, 2027-01-02, a cloud container (Xeon at 2.1 GHz, one thread, Julia 1.13.4), medians of 5. A chain of 2-dimensional states
with a measurement at each step. *One* asks for the marginal at the edit, *all* for every message. *Cleared* is what *all* would compute without
restoring. The fresh solve is a tree sweep on a new graph, without its schedule and without the building of the graph, which the edit's times contain.

| edit | at | T | fresh: messages | one | all | cleared | fresh ms | one ms | all ms |
|---|---|---|---|---|---|---|---|---|---|
| data | root | 100 | 898 | 3 | 289 | 400 | 13.7 | 1.8 | 7.2 |
| data | root | 1000 | 8998 | 3 | 310 | 4000 | 186 | 16.1 | 23.3 |
| data | root | 3000 | 26998 | 3 | 305 | 12000 | 592 | 51.0 | 60.9 |
| data | middle | 100 | 898 | 3 | 400 | 400 | 15.5 | 2.3 | 13.2 |
| data | middle | 1000 | 8998 | 3 | 621 | 4000 | 210 | 16.4 | 29.8 |
| data | middle | 3000 | 26998 | 3 | 628 | 12000 | 600 | 48.4 | 64.8 |
| data | end | 1000 | 8998 | 3 | 280 | 4000 | 218 | 16.7 | 23.1 |
| noise | root | 1000 | 8998 | 1 | 3999 | 3999 | 143 | 16.0 | 89.7 |
| noise | middle | 1000 | 8998 | 1 | 539 | 3999 | 142 | 16.3 | 27.8 |
| noise | end | 1000 | 8998 | 1 | 297 | 3999 | 142 | 15.5 | 22.9 |
| remove | root | 1000 | 8993 | 0 | 3997 | 3997 | 147 | 24.8 | 98.9 |
| remove | middle | 1000 | 8993 | 0 | 2253 | 3997 | 146 | 25.4 | 70.5 |
| remove | end | 1000 | 8993 | 0 | 261 | 3997 | 148 | 25.2 | 32.2 |
| append | root | 1000 | 9003 | 3 | 4004 | 4004 | 144 | 11.5 | 86.8 |
| append | middle | 1000 | 9003 | 3 | 557 | 4004 | 142 | 10.9 | 23.2 |
| append | end | 1000 | 9007 | 5 | 276 | 4008 | 144 | 11.8 | 18.3 |

- The messages for one marginal at the edit do not grow with the chain. The time does: with `targets = ()`, no message computed, an edit takes
  11 to 26 µs per step of the chain at $T=1000$, by its kind. That is rebuilding the graph, comparing it and checking the report, all linear in the graph.
- New data leave the precisions as they are, and the change in the information vectors dies out within about 300 messages on each side.
- A changed precision need not die out. After a new noise, or a sensor added or removed at the root, every cleared message was computed: the
  precisions settle in other last bits than before. Whether the computing stops early is then a matter of rounding. A tolerance would
  stop it, and the result would no longer be the fresh solve's.
- The times are of one run and differ by up to half between runs of the same fresh solve (142 to 218 ms at $T=1000$). Short chains gain little when all is asked for.

## Tests

Lenticulum `test/incremental_inference.jl`, for Float64 and Float32, 20 random trees with 15 random edits each (data, parameters, noise, prior, append, remove, all
evidence removed, a tree cut in two and joined again, pins, nothing). After half of them only one marginal is asked for, so messages stay missing over several edits.

- All messages equal a fresh tree sweep's bit for bit.
- The marginals equal the dense joint solve: the largest difference, relative to one plus the largest mean and variance, is $2.7\cdot10^{-14}$ (Float64) and $4\cdot10^{-5}$ (Float32).
- The number of messages touched equals a count by search from each message for an edited node behind it. Over the 150 edits after which everything was
  asked for, 1301 of 3632 messages were computed.
- Also: the only evidence removed, with and without a prior; contradictory clamps; arrays changed in place; a variable put back with another dimension; the refusals; an inexact tree.
- With either of the two conditions for restoring a message taken out, 380 to 402 of the 1840 Float64 checks fail (a manual check, not in the suite).

## What it does not do

- Loops. iSAM2 (the Bayes tree) keeps a tree of cliques and reorders the part an edit touches; here the cliques would be cluster nodes.
- Plates, factors with state, expectation propagation, mean field, nonlinear factors (their messages read the target's side).
- Edits that leave the graph object as it is, which the linear cost above asks for. Parameters and pins already do.
- The free energy by parts: after `targets = :all` the store is complete and `scalar_free_energy` can be called on it, at full cost (not tested).
- Derivatives through an edit, and arrays on a device: a device array counts as changed whenever it is given and no message is restored (not tested).
