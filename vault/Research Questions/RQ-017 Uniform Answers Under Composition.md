#open-problem

> **Status: open (2026-12-23).** Area: approximation theory. Related: [[Uniform Approximation of Compact Relations]].

> Sources: original to this vault. The linked note gives the derivations and references.

## Question

Which local error bounds yield a uniform rate for every requested fibre after wiring and projection?

## Setting

Compact coordinate products, outer sublevel approximations and a fixed finite set of polarities. Include constraints with nonisolated answers.

## What is known

[[Regular Branches Under Approximation]] gives a local derivative bound and an exclusion test for extra roots. F70–F72 in [[Backlog F Families]] ask how these checks behave under sparse wiring and continuation.

Compactness gives convergence of intersections from outside. Open projections give continuous fibres. Tangency already costs a square root for a parabola meeting a line. For two graphs of functions with one common point, contact of order $k$ costs the exponent $1/k$, and at even contact an error of any size can remove the answer ([[Relation and Clock Experiments#^prop-contact|proof and measurements]], F21).

For any number of factors with as many equations as unknowns, the error is linear in the local ones near a transversal answer, with constants computed from the sparse Jacobian at the returned state and curvature bounds of the factors. At contact of order
$k\ge2$ no linear bound holds for the coordinate along the contact ([[Observable Error Under Composition]]). This is for one query; it is not uniform.

## What would count as an answer

Derive a rate from a bound on distance to the intersection in terms of the largest local violation and the modulus of each projected fibre. Determine which of these constants can be checked locally.

## Why it matters here

A learner might fit every factor while losing an entire answer at a clamped query. A graph bound alone cannot certify retrieval.

## Leads

F19–F21 are done ([[Relation and Clock Experiments]]): neighbourhoods and truncation, polarity errors, regular-root recovery. Open: a Hölder error bound for more than two factors, and an order of contact read off the factors.

[[Backlog F Families]] records the experiment design.
