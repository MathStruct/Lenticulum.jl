#open-problem

> **Status: open (2026-12-23).** Area: diffusion and inference. Related: [[Local Clocks for Diffusion Factors]].

> Sources: original to this vault. The linked note gives the derivations and references.

## Question

Which local messages recover a specified clean joint posterior when frozen factors use different noise schedules?

## Setting

A clean separator with two conditionally independent noisy observations. Declare whether each model sends a likelihood, a posterior or an energy.

## What is known

Integrated times determine VP corruption laws. Gaussian likelihood messages compose in information form. Equal times do not make smoothing commute with products.

## What would count as an answer

Characterise sufficient information at a port, including prior and evidence provenance. Bound posterior error under time mismatch and compare the augmented model with the intended clean product.

## Why it matters here

A shared numerical time can mean different noise levels. An apparently confident combined prediction may count the training prior twice.

## Leads

F24 is done for Gaussian experts ([[Relation and Clock Experiments]] §5): messages at different integrated times agree with dense conditioning. A port needs the integrated time, the training prior of the expert, and whether its noisy copy is its own; each mistake is measured there. Training priors of variance 0.5 and 2 with a fixed likelihood are part of it. F23 is done too (§6 there): with an exact denoiser the path of the block clocks changes only the covariance of the ancestral sampler, and for a correlated pair a predictor trained only at equal clocks failed where the clocks were far apart. [[Backlog Done 2026-12]] records F24.

[[Backlog F Families]] records the experiment design.
