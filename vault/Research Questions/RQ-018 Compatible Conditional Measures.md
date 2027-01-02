#open-problem

> **Status: open (2026-12-23).** Area: conditional probability. Related: [[Uniform Approximation of Compact Relations]].

> Sources: original to this vault. The linked note gives the derivations and references.

## Question

When does a single learned joint law approximate conditional answer distributions uniformly across polarities?

## Setting

Start with finite tables. Then condition a continuous variable on shrinking balls and declare the version of the conditional law on the query domain.

## What is known

[[Residual Measures and Branch Weights]] distinguishes residual noise from intrinsic volume on regular charts. F76 in [[Backlog F Families]] tests whether calibration survives representation changes.

A positive lower bound $m$ on query mass controls conditional total variation, by $\delta/m$ if $\delta<m$ (then the model gives the query mass too), and the constant is the best possible ([[Relation and Clock Experiments#^prop-conditional|proof and measurements]], F22). For finite tables $W_1$ is bounded uniformly, without a bound on $m$, if the diameter of the answers is at most a constant times the mass of the query. In contrast, moving all mass inside a rare event of probability p can change its conditional law by one at joint cost p.

## What would count as an answer

Give a uniform Wasserstein bound under explicit query coverage and regularity conditions. Separate the error from smoothing a query from that of approximating the joint law.

## Why it matters here

Correct support can coexist with wrong branch weights. Independently fitted conditionals may also be incompatible with any joint law.

## Leads

F22 is done: weights swapped at rare evidence attain the bound, and a model of too small a class makes this error by itself. [[Training over Queries]] trains such a model: even in a class that contains the truth the joint loss often makes the error, and weighting rare evidence repairs it. For continuous data bound the oscillation of the conditional law on each query ball.

[[Backlog F Families]] records the experiment design.
