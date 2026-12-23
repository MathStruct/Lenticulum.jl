#open-problem

> **Status: open (2026-12-23).** Area: conditional probability. Related: [[Uniform Approximation of Compact Relations]].

> Sources: original to this vault. The linked note gives the derivations and references.

## Question

When does a single learned joint law approximate conditional answer distributions uniformly across polarities?

## Setting

Start with finite tables. Then condition a continuous variable on shrinking balls and declare the version of the conditional law on the query domain.

## What is known

A positive lower bound on query mass controls conditional total variation. In contrast, moving all mass inside a rare event of probability p can change its conditional law by one at joint cost p.

## What would count as an answer

Give a uniform Wasserstein bound under explicit query coverage and regularity conditions. Separate the error from smoothing a query from that of approximating the joint law.

## Why it matters here

Correct support can coexist with wrong branch weights. Independently fitted conditionals may also be incompatible with any joint law.

## Leads

F22 varies rare evidence and compares all queries against one joint table. For continuous data bound the oscillation of the conditional law on each query ball.

[[Backlog F Families]] records the experiment design.
