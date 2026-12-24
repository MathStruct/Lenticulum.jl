#open-problem

> **Status: open (2026-12-24).** Area: implicit models, equilibrium models. Related: [[Three Senses of Implicit]], [[RQ-009 Calibrated Samples from an Energy in Every Polarity]], [[RQ-018 Compatible Conditional Measures]], [[Implicit Generative Models]], [[The Equilibrium Family]], F42 in [[Backlog F Families]].

> Sources: original to this vault (the question and the pairwise-tension resolutions, from the discussion with Daniel, 2026-12-24). The three senses and the table the question refers to are in [[Three Senses of Implicit]]. The candidate construction below is derived, not implemented or tested.

## Question

The three senses of *implicit* are independent axes ([[Three Senses of Implicit]]): (1) a sampling procedure without an available density, (2) a value you must solve for, (3) a direction chosen at the call site. The table there has rows scoring two senses at a time (`EnergyNetwork` and the algebraic variety factor: (2)+(3)) and none scoring all three. Is a single factor implicit in all three senses at once possible, and if so, does any sense have to give something up?

## Setting

Channels $x_1, \dots, x_n$, clamped coordinates $u$, free coordinates $x_F$, exogenous noise $\varepsilon$ that one can sample, and a candidate: a stochastic equilibrium relation $x_F = \Phi_\theta(x_F, u, \varepsilon)$, written symmetrically over the channels so that no channel is designated input. Sense (1) is asked per polarity: the conditional law of $x_F$ given $u$ is defined by sampling $\varepsilon$ and solving, and its density is a pushforward of $p(\varepsilon)$ through the solver. Whether that density is unavailable has to be shown for each family: $x+y=\varepsilon$ with Gaussian $\varepsilon$ can be written as a fixed point, and both conditionals are explicit Gaussians. Where the equation has several roots, the law also depends on the rule that selects one ($x^2=\varepsilon^2$).

## What is known

Already in the vault: a unique solution for every value of a *designated* input makes the relation a function of that input ([[Three Senses of Implicit]] §3). Uniqueness in each polarity does not rule out (3): $x=y$ has one solution in either direction and no preferred input. A directed generator has a designated input, so it lacks (3); (2)+(3) is attained by learned models ([[Branches and the Discriminant]]; `EnergyNetwork`); intractable marginalisation of a tractable conditional is not sense (1) ([[Three Senses of Implicit]] §2). Possible constructions, untested and not shown to be necessary: no designated input for (2)+(3), a sampler that takes the polarity as an argument or one per polarity for (1)+(3), and noise inside the fixed point for (1)+(2). Whether the stochastic equilibrium relation above scores all three for some family is the question; a proof needs the solver, the selection rule and a density that is shown to be unavailable. The chip-firing candidate F42 is expected to fail sense (1) for an honourable reason: the sandpile's stationary measure is exactly uniform on the critical group, an explicit density (Dhar; see [[RQ-029 Confluence Under Switching]] for the reference), while the Manna variant is expected to have no closed form in general (an expectation, without a source or a measurement here; on one site between two sinks it is uniform).

## What would count as an answer

A construction with proofs: for the candidate or any other, which senses it attains, with the samplers, solvers and polarities named. Or a theorem: some strict reading of one sense excludes another, so the triple forces a relaxed reading of each, in which case the answer is the list of relaxations. A measurement protocol: per-polarity calibration of the sampler through the coarea weights of [[RQ-009 Calibrated Samples from an Energy in Every Polarity]] X1–X2, on a family small enough to integrate exactly.

## Why it matters here

It would fill the empty row of the senses table and show whether RQ-009's "every polarity" can be served by one sampler or needs one per polarity. The design cost is the training question: sense (1) removes maximum likelihood, sense (3) removes a forward pass, sense (2) leaves only the adjoint, and no existing loss exploits all three gaps at once.

## Leads

Promising: the stochastic equilibrium relation above; a Manna-style variant of F42 as a physical instance; energies that stay explicit in one polarity only, as a control. Known not to work: a generator with a designated input together with (3); buying sense (1) by marginalising a tractable conditional ([[Three Senses of Implicit]] §2).
