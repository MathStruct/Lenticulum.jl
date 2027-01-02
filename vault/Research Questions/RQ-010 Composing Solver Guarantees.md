#open-problem

> **Status: open (2026-12-22).** Area: numerical analysis and graph composition. Can a solver
> for a composite graph be checked using only the summaries of its parts?

> Sources: original to this vault. [[Compositional Inference and Optimisation]] §2–§6 gives the starting lemmas and sources. Related: [[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]], [[Composing Optimisers]].

## Question

Given two graphs sharing variables, what must each expose so a planner can construct
an algorithm for their union, state what it computes and certify its convergence?
How much is lost by hiding the internal graph? Start with exact Gaussian elimination
and feedback between differentiable message updates.

## Setting

A component exposes a boundary $b$, private variables $u$, a query type and a summary.
Exact composition identifies common boundary coordinates and eliminates private
ones. For a solver step expose a domain, an output norm and a nonnegative matrix
bounding changes in outputs by changes in inputs. Require compatible units on
glued ports, or include the gain of the change of coordinates.

## What is known

For a quadratic energy with Hessian blocks $H_{uu},H_{ub},H_{bu},H_{bb}$ and
$H_{uu}\succ0$, completing the square gives boundary curvature

$$
S=H_{bb}-H_{bu}H_{uu}^{-1}H_{ub}.
$$

With linear term $-h^\top x$ the boundary information vector is
$h_b-H_{bu}H_{uu}^{-1}h_u$. Independent interiors contribute additively. Retain the
constant, including the Gaussian integration volume, if the query needs evidence.
Exact elimination in stages agrees with joint elimination because the iterated
infima agree, and for nonnegative densities the iterated integrals agree.

For feedback a common contraction metric suffices. Separate metrics without transfer
bounds can fail, as the two nilpotent maps in the design note show. Even the absolute
gain test can be conservative. The matrix with both rows $(0.6,-0.6)$ squares to
zero while its entrywise absolute value has spectral radius $1.2$. Both examples and the gain test are
proved in Lean (`lean/Lenticulum/GainBounds.lean`, `cancellation` for the matrix), as is the curvature rule of the
design note (`lean/Lenticulum/CurvatureWiring.lean`). Of the elimination
above, Lean has the completed square and that integrating a variable out of a Gaussian site gives a site
(`exists_schur`, `exists_marginal_site` in `lean/Lenticulum/GaussianSites.lean`), but neither the block formulas for
$S$ and the information vector nor elimination in stages.

Two summaries that compose without the hidden interior ([[Compositional Inference and Optimisation]] §4 and §6): the ratio $c$ with $M_i\succeq cL_i$ of every
factor, which gives the rate $1-c$ for any wiring with $L\succ0$; and one weight vector for the gains of the single updates, which certifies every order of
them. [[Composition Experiments]] §6–§7 measures both, and how often the second stays undecided.

For errors in the relations themselves, not in the solver's steps, [[Observable Error Under Composition]] proves a local gain of an observable for each factor where the relations meet transversally in an isolated answer. At contact the coordinate along it has none, and an observable as flat as the contact keeps one. The gains add up over the
factors of a fixed graph. They change when a factor is added, so they are not yet a summary in the sense of this question.

## What would count as an answer

Give a class of summaries closed under parallel wiring, identification and hiding.
Prove soundness under arbitrary regrouping for that class. For iterative plans
require the same target, allowing different rates. Exhibit two components with
identical proposed summaries whose interconnections force different conclusions
if the summary is insufficient. Report verified, refuted and undecided cases separately.

## Why it matters here

A planner could choose exact elimination inside a cluster and contractive iteration
outside it. A correct fixed point of the outer algorithm still needs a separate
argument connecting the message equations to the requested marginals or optimum.

## Leads

Compare diagonal gains with matrix inequalities $T^\top P T\preceq q^2P$ on linear
blocks, $P\succ0$. Price tighter certificates by the fill they introduce. Start with
[[Backlog V Formal Verification]] V22. The experiments I39–I42 are done ([[Composition Experiments]] §6, §7, §9, §10). Open after them: an error
bound for merged switch components, and a test that tells a wrong local answer from a right one when all residuals vanish.
