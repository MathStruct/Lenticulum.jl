#open-problem

> **Status: open; the linear case with fixed rows is answered (2026-12-24), and nonlinear residuals of constant rank (V129, 2026-12-31, not reviewed).** Area: implicit differentiation. Related: [[Latent Variables and Identifiable Answers]].

> Sources: original to this vault. The linked note gives the derivations and references.

## Question

Can a graph edit be certified safe for a specified readout without demanding a unique latent solution?

## Setting

A clamped graph with a parameterised residual, a readout and possibly rank-deficient hidden states. Include edits that break a symmetry.

## What is known

In linear least squares the readout must kill the null space. A compatible implicit tangent and an adjoint give a unique directional derivative at one representative.

> [!proposition] appending factors is safe for a linear readout
> Let $\min_h\|Ah-b\|^2$ determine $Ch$, one row $C$, that is $\ker A\subseteq\ker C$. Its gain to the data is $\|CA^+\|$. Append states $z$ and rows, $A'=\begin{pmatrix}A&0\\E&G\end{pmatrix}$ and $C'=(C\;\,0)$, with any $E$, $G$ and data. Then $C'$ is
> determined, and $\|C'A'^+\|\le\|CA^+\|$.
>
> > [!proof]
> > If $A'(h,z)=0$ then $Ah=0$, so $C'(h,z)=Ch=0$. For a determined readout $w=CA^+$ is the shortest row vector with $wA=C$. The padded $(w\;\,0)$ satisfies $(w\;\,0)A'=C'$, so the shortest solution for $A'$ is no longer than $w$. $\square$

^prop-append

Proved in Lean (`lean/Lenticulum/LinearReadout.lean`: `append_determined`, `append_gain_le`), for readouts with any number of rows and the operator norm. There $CA^+$ is the one map $W$ with $WA=C$ that ignores data orthogonal to the
range of $A$ (`exists_isReadoutMap_iff`, `IsReadoutMap.unique`); every least-squares state has the readout $Wb$ (`IsReadoutMap.eq_of_isMin`).

So the certificate needs the old rows only and composes over any number of appended factors. It fails, and has to be renewed, when a row is removed or changed. It says nothing about the value, which new data may move,
nor about gradients in the entries of $A$: these contain $h$ itself and can grow without bound at gain 1. Rounding also sees the size of $h$. [[Composition Experiments]] §13 has an example of each. The rows are
whitened: the gain is per unit of noise.

**Nonlinear residuals of constant rank** ([[Observable Derivatives at Constant Rank]], proved in Lean, `lean/Lenticulum/ObservableDerivatives.lean`). Near a solution the readout has one value for all solutions with the same parameter if and only if it vanishes on the kernel at every solution near by, not only at one (`invariant_iff`).
It then has a derivative in the compatible directions, the same from every tangent and every adjoint (`exists_observable`). Two failures at a change of rank, where all linear tests pass at the point: no derivative (`quartic_fold`), and a wrong one (`cubed_square`).

## What would count as an answer

Give a compositional test for constant-rank branches, including invariance across representatives and a threshold on readout sensitivity. Exhibit failures at rank changes.

## Why it matters here

A solver may reject a well-defined answer or silently return gradients that depend on the representative it selected.

## Leads

L27 is done ([[Composition Experiments]] §13). Open: a compositional test for constant rank after a graph edit, a size of the neighbourhood, and a bound on the parameter gradient that uses the size of the hidden state.
