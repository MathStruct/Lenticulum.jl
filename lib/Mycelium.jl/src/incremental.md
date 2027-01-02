#implementation

> Incremental inference on trees (I10): after an edit, `IncrementalInference` reuses every message the edit cannot have
> altered and computes the others when they are asked for. Every message equals the one of a fresh solve bit for bit. In a
> chain of 1000 steps one marginal after an edit takes 0 to 5 messages instead of 9000, and 3 to 6 times less time; the rest of
> the time goes into work on the whole graph. All messages take 1.1 to 4.8 times less time.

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
- **Ownership.** Factors, parameters and pins are copied in. An array changed in place outside is seen when it is given again. The function given to
  `edit!` gets copies of the factors and of the variables' spaces: it may change them, and if it throws or the edit is refused the held ones are as before. A factor that cannot be
  compared (one holding a mutable object other than an array) counts as changed in every such edit.
- **Pins.** A pin must consist of finite real numbers and have the dimension of its variable, from the variable's space or from a channel on it. Whether a variable is discrete is declared
  nowhere, so an integer within the dimension, or a label, passes as a state also on a continuous variable of several dimensions. It fails in the first message that reads it, but a report for that
  variable alone says exact. `pin!` on a store checks nothing.
- **Parameters by `Dict`.** The type of a `NamedTuple` tree changes with each structure and its readers are compiled anew ([[passing]],
  "Compilation per structure"). `marginals(inc)` still builds a `NamedTuple` of all variables; `marginal(inc, :x)` does not.

## The interface

`IncrementalInference(g, ps, st)`; `edit!` with a function of the builder, a new graph, or only `ps`, `st` and `pins`; `propagate!(inc; targets)`;
`marginal(inc, :x)`; `marginals(inc)`. An edit that is refused (a loop, plates, a factor without `exact_messages` or `repeatable_messages`, state,
a key that no node reads) leaves the object as it was.

The report counts messages: `total == kept + restored + computed + missing`. Its `exact` means what it means for a tree sweep and uses the
same rules: a tree on which a mixture is collapsed (`_inexact_reasons`), or on which rounding may have cost digits (`_rounding_reason`, [[rounding]]), gives
the full sweep's answer and says that it is not exact. With every message there, the answer and its reasons are the full sweep's. With messages missing it is
about those that are there: only the products that were formed are estimated, so a report for one variable can say exact where a full sweep
does not, because of a loss elsewhere in the tree, never the other way round. The warning about lost digits comes once for each `IncrementalInference`.

The estimate computes no message, but it goes through the whole store each time: about 12 ms at $T=1000$ in the benchmark below (8 ms with the messages of one
marginal only). It could be kept per variable and redone only where a message has changed; that is not done.

A graph with a loop is refused and not warm-started: there a message depends on itself, so each is out of date after any edit. `transfer` with an
iterated schedule is the warm start, and it saved few or no sweeps when a sensor was added or removed ([[Compositional Benchmark]], item 7).

## Measured

`bench/incremental_inference.jl`, 2027-01-02, a cloud container (Xeon at 2.1 GHz, one thread, Julia 1.13.4), medians of 5. A chain of 2-dimensional states
with a measurement at each step. *One* asks for the marginal at the edit, *all* for every message. *Cleared* is what *all* would compute without
restoring. Run again when the estimate of rounding was added; before it one marginal took 5 to 17 times less time, all messages 1.4 to 10 times, on another container. The fresh solve is a tree sweep on a new graph, without its schedule and without the building of the graph, which the edit's times contain.

| edit | at | T | fresh: messages | one | all | cleared | fresh ms | one ms | all ms |
|---|---|---|---|---|---|---|---|---|---|
| data | root | 100 | 898 | 3 | 301 | 400 | 10.3 | 2.8 | 6.6 |
| data | root | 1000 | 8998 | 3 | 273 | 4000 | 160 | 26.5 | 33.4 |
| data | root | 3000 | 26998 | 3 | 314 | 12000 | 732 | 127 | 159 |
| data | middle | 100 | 898 | 3 | 400 | 400 | 9.6 | 2.6 | 7.3 |
| data | middle | 1000 | 8998 | 3 | 538 | 4000 | 114 | 24.1 | 34.7 |
| data | middle | 3000 | 26998 | 3 | 537 | 12000 | 484 | 146 | 108 |
| data | end | 1000 | 8998 | 3 | 277 | 4000 | 136 | 30.5 | 35.0 |
| noise | root | 1000 | 8998 | 1 | 261 | 3999 | 141 | 37.5 | 49.2 |
| noise | middle | 1000 | 8998 | 1 | 2255 | 3999 | 208 | 37.3 | 84.2 |
| noise | end | 1000 | 8998 | 1 | 3999 | 3999 | 227 | 38.9 | 113 |
| remove | root | 1000 | 8993 | 0 | 270 | 3997 | 146 | 49.9 | 59.1 |
| remove | middle | 1000 | 8993 | 0 | 522 | 3997 | 208 | 50.7 | 64.4 |
| remove | end | 1000 | 8993 | 0 | 3997 | 3997 | 141 | 48.2 | 123 |
| append | root | 1000 | 9003 | 3 | 266 | 4004 | 140 | 29.2 | 38.2 |
| append | middle | 1000 | 9003 | 3 | 2272 | 4004 | 151 | 29.5 | 69.7 |
| append | end | 1000 | 9007 | 5 | 4008 | 4008 | 156 | 30.3 | 111 |

- The messages for one marginal at the edit do not grow with the chain. The time does: with `targets = ()`, no message computed, an edit takes
  24 to 121 µs per step of the chain at $T=1000$, mostly 24 to 58. That is work on the whole graph: copying the factors for the function that edits them, rebuilding the graph
  and comparing it, the test for loops, counting the messages and checking the report. The estimate of rounding in the report is about 12 µs per step of it. An edit of parameters or pins alone
  needs no new graph, but the rest is linear in the graph too (not timed).
- New data leave the precisions as they are, and the change in the information vectors dies out within about 300 messages on each side.
- A changed precision need not die out. After a new noise, or a sensor added or removed at the end, every cleared message was computed: the
  precisions settle in other last bits than before. Whether the computing stops early is then a matter of rounding. A tolerance would
  stop it, and the result would no longer be the fresh solve's.
- The times are of one run and differ by up to half between runs of the same fresh solve (114 to 227 ms at $T=1000$), and the ratios with them. Short chains gain little when all is asked for.

## Tests

Lenticulum `test/incremental_inference.jl`, for Float64 and Float32, 20 random trees with 15 random edits each (data, parameters, noise, prior, append, remove, all
evidence removed, a tree cut in two and joined again, pins, nothing). After half of them only one marginal is asked for, so messages stay missing over several edits.

- All messages equal a fresh tree sweep's bit for bit.
- The marginals equal the dense joint solve: the largest difference, relative to one plus the largest mean and variance, is $2.7\cdot10^{-14}$ (Float64) and $9.2\cdot10^{-4}$ (Float32; $4\cdot10^{-5}$ before the
  messages of LP-130, on the same trees).
- The number of messages touched equals a count by search from each message for an edited node behind it. Over the 150 edits after which everything was
  asked for, 1301 of 3632 messages were computed.
- The report says exact where the fresh solve's does, with the same reasons where it does not (4 of the 300 random edits in Float32, none in Float64); also on
  a tree with nearly noiseless relations, where an edit mends it and another brings the loss back.
- Also: the only evidence removed, with and without a prior; contradictory clamps; arrays changed in place; a variable put back with another dimension; the refusals; an inexact tree.
- With either of the two conditions for restoring a message taken out, 380 to 402 of the 1840 Float64 checks fail (a manual check, not in the suite).

## Review (Codex, checked by Claude, 2027-01-02, pull request #311)

| finding | right? | what was done | test |
|---|---|---|---|
| High: the function given to `edit!` gets the held factors and can change their arrays unseen, also when it throws | yes, reproduced | it gets copies | "a factor changed in place by the edit's function" |
| Medium: a pin of the wrong size is reported as exact | yes, reproduced | refused before the edit is committed | "a pin must fit its variable" |
| Low: the remaining time is not only the rebuilding of the graph | yes, by reading | the sentences here | |
| Second look, medium: a pin of NaN, Inf, strings or complex numbers is reported as exact | yes, reproduced there | refused | the same test |
| Second look, low: the function can change a mutable space of a variable unseen | yes, reproduced there | variables are copied too; a space that is not `isequal` to its copy is refused | the first test above |

The review also compared 60 more random cases with the dense solve (largest relative difference $2.2\cdot10^{-10}$) and found no stale message.

## What it does not do

- Loops. iSAM2 (the Bayes tree) keeps a tree of cliques and reorders the part an edit touches; here the cliques would be cluster nodes.
- Plates, factors with state, expectation propagation, mean field, nonlinear factors (their messages read the target's side).
- Edits that leave the graph object as it is, which the linear cost above asks for. Parameters and pins already do.
- The free energy by parts: after `targets = :all` the store is complete and `scalar_free_energy` can be called on it, at full cost (not tested).
- Derivatives through an edit, and arrays on a device: a device array counts as changed whenever it is given and no message is restored (not tested).
