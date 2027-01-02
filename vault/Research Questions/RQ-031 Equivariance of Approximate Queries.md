#open-problem

> **Status: open (2027-01-02).** Area: geometric inference. Related: [[RQ-021 Observable Stability with Latent Variables]], [[RQ-023 Approximating Orbits with Finite Learners]], [[RQ-024 Gradients Across Symmetry Changes]].

> Sources: original question and estimate. See [[Invariant Relations and Equivariant Queries]] for the exact result and [[Backlog F Families]] F77–F85 for proposed tests.
> Theory (CT-ML wiki): [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

## Question

When can a graph of approximate local updates certify that changing the frame of the evidence changes the reported answer by the prescribed action, within tolerance? Can this be done for a finite computation with adaptive stopping, even when no equivariant point estimate exists?

## Setting

Fix a query partition. Let $T_x$ update messages given evidence $x$ and let $G$ act isometrically on a message metric space $(M,d)$. Include the schedule state if needed. Compare the output law for $gx$ with the pushforward of the output law for $x$, for example in Wasserstein distance of order one with finite first moments. Compare compact nonempty sets in Hausdorff distance. Report empty answers separately.

## What is known

Exact elimination commutes with the action under the hypotheses of [[Invariant Relations and Equivariant Queries]]. For synchronized steps suppose $T_{gx}$ is $L$-Lipschitz and $d(T_{gx}(gm),gT_x(m))\le\epsilon$ throughout both trajectories and their transforms. Write $e_k=d(m_k(gx),gm_k(x))$. Inserting $T_{gx}(gm_k(x))$ and applying the triangle inequality gives $e_{k+1}\le L e_k+\epsilon$. Induction yields

$$
e_k\le L^k e_0+\epsilon\sum_{j=0}^{k-1}L^j.
$$

Thus matched starts and exact updates suffice at any common step count. For an equivariant $C$-Lipschitz readout the output defect is at most $Ce_k$. If either run stops later, add that run's intervening step lengths after the common step count before multiplying by $C$, by isometry and the triangle inequality. These bounds can be useless around neutral orbit directions, where $L\ge 1$ makes $\sum_{j=0}^{k-1}L^j$ grow at least linearly in $k$. A coordinate-dependent tie break can even return opposite points from two identical solution sets.

## What would count as an answer

- **Propagation (F78, F81).** Derive a computable bound from local update defects, graph incidence and stopping reports that remains informative on a contracting quotient with neutral gauge directions. Alternatively exhibit graphs with identical reported local data and arbitrarily different output defects. Keep physical pose in the readout when it is requested.
- **Selection (F79, F80).** Give a rule for returning a point, orbit or law with a certified error as the stabilizer changes, or a family ruling out a uniform bound. Require feasibility as well as symmetry. A constant broad distribution can be perfectly equivariant.
- **Approximation (F85).** Which error bounds on slices of an invariant relation convert a global tube radius to an answer tolerance uniformly over a given family of evidence masks? Determine how the constant deteriorates as a slice becomes tangent.
- **Unknown actions (F84).** Under what intervention and coverage assumptions can paired observations distinguish a physical symmetry from a change of latent frame? Specify recovery up to conjugacy and exclude the trivial action when the observed response moves. Identify indistinguishable actions if the data do not suffice.

## Why it matters here

Changing the requested ports changes which errors are observable. A free rotation around a line leaves the fitted points fixed but moves a predicted point off the line. An orbit approximation for fixed latent symmetry alone does not address this change of query.

## Leads

First enumerate a finite group and all clamps on a tiny tree. Then test rigid motions with nearly collinear inputs. Compare coupled random draws pathwise only when the noise is transformed too. For independent runs compare laws with a same-frame sampling baseline. The experiments are proposals.
