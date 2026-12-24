#open-problem

> **Status: open (2026-12-22).** Area: incremental inference and sampling. Which proofs
> of correctness, convergence and accuracy survive an insertion, deletion or new clamp?

> Sources: original to this vault. Related: [[Dynamic Graphs]], [[Solver Caches]], [[Compositional Inference and Optimisation]], [[RQ-009 Calibrated Samples from an Energy in Every Polarity]].

## Question

An inference plan has a validated domain, dependency records, a stopping test and
a witness for that test. Can the cost of restoring a valid plan after an edit scale
with the affected boundary? Include edits that change graph dimension or remove
the last constraint on a direction.

## Setting

Track separately the target distribution, cached numerical values and the
inequalities supporting a guarantee. A changed observation can preserve a Gaussian
precision while changing the information vector. A changed schedule can preserve
the target while invalidating a convergence bound. Updating a shared parameter can
invalidate distant instances of the same factor.

## What is known

**Fixed dimension.** For a new contraction $T'$ with factor $q'<1$ on a common
complete invariant domain, any valid warm start $x$ satisfies

$$
d(x,x'^*)\le d(x,T'x)/(1-q').
$$

Apply the triangle inequality through $T'x$ and move the contraction term to the
left. This needs the residual of the new problem. For an edit that adds variables,
first supply an embedding into its domain and check the new inequalities.
Removing an anchor can destroy uniqueness altogether.

**Sampling.** On finite states use total variation distance. A kernel with every
row equal to the old posterior contracts with coefficient zero. After changing the
posterior from $(0.9,0.1)$ to $(0.1,0.9)$ it still contracts, yet its invariant
law is wrong by $0.8$. Conversely the identity kernel preserves both targets but
cannot mix. Check invariance and contraction independently.

For a cached kernel $K$ with contraction $\kappa<1$ in total variation and stationary law $\nu$, the bound
above reads $\mathrm{TV}(\pi',\nu)\le\mathrm{TV}(\pi',\pi'K)/(1-\kappa)$. A Gibbs block depends on the target only
through its conditional, so an edit of the likelihood of $x_1$ leaves the block of $x_2$ given $x_1$ valid. Both
are checked by enumeration in [[Composition Experiments]] §5 (I44).

## What would count as an answer

Specify an invalidation algorithm. Prove that each retained witness still certifies
the edited plan and that each reused exact message has the same value as in a fresh
solve. For approximate messages bound the propagated error. Exhibit an edit family
requiring global work to delimit what locality can mean.

## Why it matters here

Appending a leaf to a tree allows reuse of the unchanged cavity from the old tree
toward that leaf. Asking for every posterior after the insertion may still require
a complete return sweep. Compare the cost for one query with the cost for all.

## Leads

[[Backlog I Inference and Graph Execution]] I43 compares warm and cold plans,
including deleting and restoring an anchor, a long-range link, and a shared
parameter update. Recheck the bound in [[RQ-011 Local Gradients After Graph Edits]]
after the forward dependencies change.
