#open-problem

> **Status: open (2026-12-23).** Area: categorical probability and semantics. Related: [[Which Category Does a Learner Belong To]], [[Inversions and Bayesian Lenses]].

> Sources: original to this vault. The linked foundation notes give the background and references.

## Question

Which finite relations can be lifted to statistical games while preserving support, identities, composition and a specified interpretation of the backward query?

## Setting

First work with nonempty finite sets and total relations. Require a stochastic matrix with positive entries exactly on the relation. Specify composition on the chosen class. Then equip each arrow with an inversion on supported observations, pointwise energy and entropy. Fix whether inversions are compared everywhere or only almost surely under each prior.

## What is known

Support preserves composition of finite nonnegative matrices. A functorial support-preserving choice in the reverse direction on **all** total finite relations is impossible. Take a singleton related to every element of a three-element set. Postcomposition with any permutation leaves this relation unchanged. Permutations must lift to their deterministic matrices by their support. Hence the selected distribution is uniform. Follow with a function whose fibres have sizes one and two. Its pushforward is $(1/3,2/3)$, while the composite relation reaches both outputs and by symmetry requires $(1/2,1/2)$. The contradiction already occurs before adding the inversion.

Two-element sets already suffice. Let a point reach $u$ and $v$; the swap forces $(1/2,1/2)$. Let $u$ reach only $a$, and $v$ reach $a$ with mass $q$ and $b$ with mass $1-q$, where $0<q<1$. The composite relation is again a point reaching everything, so $(1+q)/2=1/2$ and $q=0$, which loses support.

**Where the uniform choice works.** Let $K(R)$ give all answers of an input the same mass.

- If $R$ is a map, $K(R)K(S)=K(R\circ S)$ for every total $S$: a row of the product is a row of $K(S)$. With only $S$ a map it fails, as above.
- $K$ preserves tensor products, because the out-degree of a pair is the product of the out-degrees.
- On finite abelian groups with total **affine** relations (cosets of subgroups of $X\times Y$ with full projection to $X$) $K$ is a functor. The identity is affine, and affine relations compose to affine ones. All $S(y)$ have the same size. For $z\in(R\circ S)(x)$ the intermediate points $\{y: y\in R(x),\ z\in S(y)\}$ are a nonempty intersection of a coset of $\{b:(0,b)\in H_R\}$ and one of $\{b:(b,0)\in H_S\}$, where $H_R,H_S$ are the subgroups. Its size does not depend on $z$, so every reachable $z$ gets the same mass.
- Constant out- and in-degrees do **not** suffice: on $\mathbb Z/3$ relate $x$ to $x$ and $x+1$, and compose the relation with itself.

**No class contains both** (2026-12-25, not reviewed). Let a class of total relations contain all maps, and the relations by which a point reaches all of $\mathbb Z/3$ and all of $\mathbb Z/2$. These two are affine. Then no
choice of any kind is functorial and preserves the support. The shift on $\mathbb Z/3$ forces the masses $(1/3,1/3,1/3)$ and the swap on $\mathbb Z/2$ forces $(1/2,1/2)$. But the map with fibres of one and two elements takes the
first relation to the second and the masses to $(1/3,2/3)$. So one has to choose between all maps and the affine relations with affine maps, or enrich the relations with measures.

In Lean (`lean/Lenticulum/UniformLift.lean`): the impossibility on two-element sets (`no_functorial_lift`) and for maps with affine relations (`no_lift_maps_affine`); the uniform choice after a map (`uniform_map_comp`), for
tensor products (`uniform_tensor`) and for affine relations (`uniform_affine_comp`, closed under composition by `Affine.comp`), a sufficient condition by two counts (`uniform_comp_of_counts`; not shown to be necessary), and the example on $\mathbb Z/3$
(`uniform_not_comp`). There affine means closed under $p-q+r$. Not in Lean: that such a nonempty set is a coset of a subgroup, and everything about inversions, energies and entropies.

[[Composition Experiments]] §1 checks these on all relations of sizes 1 to 3, the tensor product on sizes 1 and 2.

Functions with singleton fibres over their image have deterministic forward kernels, as do all total functions. Backward answers for a many-to-one function still depend on the prior. Zero-mass evidence requires an explicit policy.

## What would count as an answer

Characterise a useful restricted class closed under composition and tensor, or enrich the input with measures and prove the resulting construction preserves the declared observables. For a proposed multiplayer extension specify how contexts and unilateral deviations compose. A match of forward kernels alone is insufficient.

## Why it matters here

A common Julia interface can expose a residual, kernel or relation. The requested conversion may need extra data that no dispatch rule can infer from support alone.

## Leads

G13 enumerated tiny relations ([[Composition Experiments]] §1): maps and affine relations work, regular fibres do not. No larger class contains both all maps and the affine relations (above). Next: equip the affine class with inversions.
