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

F23–F24 compare exact Gaussian conditioning with held blocks and noisy ports. Then perturb the training prior while keeping the likelihood fixed.

[[Backlog F Families]] records the experiment design.
