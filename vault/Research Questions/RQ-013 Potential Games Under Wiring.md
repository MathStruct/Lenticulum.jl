#open-problem

> **Status: open (2026-12-23).** Area: differentiable games and composition. Related: [[Objectives and Owners in Statistical Games]], [[RQ-010 Composing Solver Guarantees]].

> Sources: original to this vault. The linked foundation notes give the background and references.

## Question

When does composing locally weighted potential games preserve a global weighted potential? Can a new factor invalidate the property without changing the owner of any existing parameter?

## Setting

Use smooth costs on a convex product domain. Each component adds costs to its owners. Initially allow only coordinate selections that preserve ownership. A positive constant $w_i$ must work for all appearances of owner $i$. A second stage allows eliminating a shared latent variable before taking derivatives.

## What is known

For exact local potentials under the initial wiring, add the pulled-back potentials. The chain rule works because each local coordinate controlled by $i$ depends only on that owner's block. For weighted potentials the same argument works if the local weights on each connected component of interactions can be rescaled to agree.

A test with scalar players uses one interaction per edge. On edge $(i,j)$ the two costs contain $a_{ij}x_ix_j$ and $a_{ji}x_ix_j$ with positive coefficients. Symmetry of the rescaled Jacobian requires $w_i/w_j=a_{ij}/a_{ji}$. Multiplying along any directed cycle must give one. Conversely propagate weights along a spanning tree and check each remaining edge. This suffices here by the symmetry criterion in [[Objectives and Owners in Statistical Games]] §4.

Take a triangle with directed ratios $2,3,1/6$. Changing the last to $1/5$ leaves each edge individually admissible and breaks global consistency. If several factors contribute to one mixed derivative, cancellations can invalidate a test based on individual ratios. Aggregate first.

## What would count as an answer

Give necessary and sufficient conditions for a declared wiring class. Extend the cycle test to matrix-valued mixed blocks or give a counterexample to an edge-local rule. Distinguish the field after eliminating a latent from the field with that latent held fixed.

## Why it matters here

An edit could remove a valid scalar optimisation route while leaving a monotone variational inequality available. Losing the certificate alone does not establish divergence.

## Leads

G12 ([[Composition Experiments]] §3) compared incremental propagation with a dense check, scalar players only: they agree on 18,000 random edits, deletions and parallel interactions included. Matrix-valued blocks and eliminated latents are untested.
