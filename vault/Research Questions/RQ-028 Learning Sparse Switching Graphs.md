#open-problem

> **Status: open (2026-12-23).** Area: model selection and generative inference. Related: [[Square-Root Factors and Gaussian Branches]].

> Sources: original to this vault. The linked notes give the derivations and references.

## Question

Can local branch creation improve held-out conditional laws while keeping exact discrete inference within a prescribed budget?

## Setting

Use small shared-coefficient Gaussian switches and local overlays. Specify an elimination order and a limit on the largest intermediate discrete table. Include token observations through categorical emissions with enumerated likelihoods.

## What is known

Each assignment with full column rank gives a Gaussian integral. Eliminating a continuous separator can couple initially independent switches. The universal approximation result places no useful bound on the induced discrete width.

F31 (2026-12-24, [[Square-Root Factors and Gaussian Branches]] §6) measured one fixed structure, a chain on strings. At equal parameters its losses on characters and those of a categorical chain differ by less than the spread between starts, while its exact table grows like $K^L$ instead of $K^2$. It contains the categorical chain as a special case. It says nothing about creating branches.

L32 (done 2026-12-24, [[Composition Experiments]] §16) split branches on walks of six steps. With a margin of two standard errors in validation the true branches were found with almost no false ones; without the margin the score hardly changed, but the table grew 4 to 14 times. A choice shared by two steps is not found by splitting branches.

## What would count as an answer

The measurements of L32 and F31 are recorded. The question is answered by the general rule below, which they inform.

Give a split, merge or reject rule that accounts for the projected interactions and predictive gain. Demonstrate held-out improvement over a fixed branch budget and report failures when enumeration becomes prohibitive.

## Why it matters here

This tests a non-diffusion candidate for LenticulumLM where inference can be checked in several polarities before scaling up.

## Leads

L32 and F31 are done, see above. Use [[RQ-008 Overlays, Mixtures and Tropical Limits]] for the exact small-model oracle.
