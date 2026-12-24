#open-problem

> **Status: open (2026-12-24).** Area: rewriting systems, combinatorics, composition. Related: [[Three Senses of Implicit]], [[Switching Constraint Factors]], [[RQ-014 From Relations to Statistical Games]], F40–F41 in [[Backlog F Families]].

> Sources: original to this vault (the question, from Daniel, 2026-12-24). The chip-firing facts cited below are from the literature, not re-derived or tested here: the abelian property, Dhar's burning test and the critical group are in the survey of Holroyd, Levine, Mészáros, Peres, Propp and Wilson, *Chip-firing and the abelian sandpile model* ([arXiv:0801.3306](https://arxiv.org/abs/0801.3306)); the least-action principle is Lemma 2.3 of Fey, Levine and Peres ([arXiv:0901.3805](https://arxiv.org/abs/0901.3805)). The uniform stationary measure follows from the group structure.

## Question

Chip firing defines its answer only implicitly: the stabilization of a configuration is reached by firing, and the odometer (the firing-count vector) is the pointwise-minimal nonnegative solution of a Laplacian inequality. The abelian property says every legal firing order reaches the same stabilization, so the relation is a function in spite of being defined by solving. If the firing rule itself is chosen by a switching factor, when does that confluence survive, and what replaces the least-action principle where it does not?

## Setting

A finite graph $G$ in which every vertex reaches the sink, a chip configuration $c \in \mathbb{Z}^V$, and a finite set of regimes $m$, each giving a toppling rule (thresholds, edge weights). Exogenous switching: $m$ is fixed per evaluation, an input channel. Endogenous switching: $m$ is a function of the current configuration, the way a `SwitchingConstraintFactor` selects by the state. Confluence: all maximal legal firing sequences terminate in the same stable configuration. Least action, for one fixed rule: the odometer is the pointwise-minimal integer $\sigma \geq 0$ with $c - L\sigma$ stable, $L$ the reduced Laplacian. With a rule that changes on the way there is no single $L$; what can be compared are the firing counts of the legal orders.

## What is known

For one fixed rule, confluence and least action are proved (the abelian property; the least-action principle of Fey, Levine and Peres), and the stationary measure on recurrent configurations is exactly uniform on the critical group (Dhar) when chips are added at random sites, independently of the state, and every site can be hit. Expected, not proved here: exogenous switching is a family of unrelated sandpiles indexed by the input $m$, confluent for each fixed $m$, so it stays a function of $(m, c)$; under endogenous switching neither proof applies as it stands. T13 is a rule for which both conclusions fail; for other rules on the same graph one or both survive. The abelian-networks literature (Bond and Levine, [arXiv:1309.3445](https://arxiv.org/abs/1309.3445)) generalises the commutative-monoid condition; whether any of its classes covers state-dependent rule choice we have not checked. In the vault, [[Three Senses of Implicit]] §3 locates the same trade for equilibrium models: guaranteed uniqueness is exactly what makes a relation collapse to a function.

## What would count as an answer

A theorem: conditions on the mode map (monotonicity in the configuration, a priority order, a shared lattice of per-mode odometers) under which confluence or a least-action-style principle survives endogenous switching. A counterexample class: pairs of legal firing orders with different outcomes, minimal in the number of vertices and regimes. A measurement protocol: the order-dependence spread of F41 as a function of the switching rule. Any of the three closes the question; the protocol is the cheapest.

## Why it matters here

It decides whether a switching factor composed with a solver-like factor can still be shipped as a function (sense (2) of [[Three Senses of Implicit]]) or must be treated as a branching relation (sense (3)), which changes both the messages it may send and what `Mycelium` may schedule. It is the discrete companion of [[RQ-014 From Relations to Statistical Games]]: composition questions for relations whose pieces solve rather than evaluate.

## Leads

Promising: rewrite-system tools (Newman's lemma needs local confluence, which endogenous switching can break, so the interesting case is where it fails); per-mode odometers composed across a switch; priority orders as a tie-break, the well-posedness move of [[Three Senses of Implicit]] §3, measurable as F41's monotone arm. Known not to work: assuming a least firing count for every endogenous rule (T13 is a counterexample); averaging over firing orders without a law that makes the average meaningful.
