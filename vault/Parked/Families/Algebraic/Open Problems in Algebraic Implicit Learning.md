#open-problem

> The honest ledger. What in this family is solved, what is a matter of engineering, and
> what is genuinely open. Ordered by how much they block progress.

> Sources: original to this vault (design and analysis; no single paper).
> tests: `tools/check_parked.py` (selected mathematical examples only)
>
> Theory (CT-ML wiki): [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game)

## Which real answers survive approximation?

A real-data loss does constrain real samples, but a small training residual alone says little about unseen fibres. [[Universal Approximation by Nash-Tognoli]] records known embedding and degree results. [[Regular Branches Under Approximation]] bounds regular-root errors. Extend [[RQ-017 Uniform Answers Under Composition]] to sparse approximations preserving specified projections and derivatives (F70, F71).

## Which representations predict the same probabilities?

[[Residual Measures and Branch Weights]] separates equivalent supports from equivalent laws. Extend [[RQ-018 Compatible Conditional Measures]] to redundant presentations, mixtures of strata and noisy conditioning (F76). Compare conditional probabilities, not just geometric recall.

## What happens at a branch change?

For $u^2=o$ the scalar Jacobian has condition number one at every regular root but the inverse norm diverges as $o$ tends to zero. Track absolute singular values in declared units, actual sensitivity and root separation. The cube $u^3=o$ retains a single real branch. A loop in observation space can permute regular roots without a local collision. A cycle in the factor graph alone implies no such permutation. See F72 and [[Branches and the Discriminant]].

## What should be learned?

Can held-out queries select degree, independent generators and sparse supports despite the multiples of lower-degree relations? Compare algebraic and geometric fits under an explicit observation model. Orthogonal projection profiles out a latent point under isotropic Gaussian noise. Integrating over a latent population generally gives a different likelihood. Use F6 and F71 for fitting and F73 for the discrete reference case.

## Which eliminations are safe?

[[Composition is Elimination]] gives a counterexample to associativity after closure. Retain witnesses or prove that a particular projection is exact before dropping them. Measure intermediate representation size against separator cost on the same sparse systems (F71).

Related: [[Algebraic Implicit Learners]], [[The Algebraic Factor as a Statistical Game]], [[Implicit Learners]]
