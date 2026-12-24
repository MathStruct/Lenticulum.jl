#open-problem

> **Status: open (2026-12-23).** Area: model selection and generative inference. Related: [[Square-Root Factors and Gaussian Branches]]. Also backlog work: L32 ([[Backlog L Learning]]).

> Sources: original to this vault. The linked notes give the derivations and references.

## Question

Can local branch creation improve held-out conditional laws while keeping exact discrete inference within a prescribed budget?

## Setting

Use small shared-coefficient Gaussian switches and local overlays. Specify an elimination order and a limit on the largest intermediate discrete table. Include token observations through categorical emissions with enumerated likelihoods.

## What is known

Each assignment with full column rank gives a Gaussian integral. Eliminating a continuous separator can couple initially independent switches. The universal approximation result places no useful bound on the induced discrete width.

F31 (2026-12-24, [[Square-Root Factors and Gaussian Branches]] §6) measured one fixed structure, a chain on strings. At equal parameters it predicts characters no better than a categorical chain, while its exact table grows like $K^L$ instead of $K^2$. It contains the categorical chain as a special case. Nothing was measured about creating branches; that is L32.

## What would count as an answer

The row L32 is done when its measurements are recorded; F31 is. The question is answered by the general rule below, which they inform.

Give a split, merge or reject rule that accounts for the projected interactions and predictive gain. Demonstrate held-out improvement over a fixed branch budget and report failures when enumeration becomes prohibitive.

## Why it matters here

This tests a non-diffusion candidate for LenticulumLM where inference can be checked in several polarities before scaling up.

## Leads

L32 in [[Backlog L Learning]] measures adaptive branch allocation. F31 tested token conditionals. Use [[RQ-008 Overlays, Mixtures and Tropical Limits]] for the exact small-model oracle.
