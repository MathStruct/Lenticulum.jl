#model #derivation

> Eliminating a witness can lose information or be expensive. Preserve a factorisation unless the proposed elimination is exact for the query or the approximation has been justified.

> Sources: original to this vault (design and analysis; no single paper).
> tests: `tools/check_parked.py` (selected mathematical examples only)
>
> Theory (CT-ML wiki): [Lax Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Lax-Functor) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## The composite relation

Given relations $R_1 \subseteq X\times Y$ and $R_2 \subseteq Y\times Z$ cut out by ideals
$I_1 \subseteq k[x,y]$ and $I_2 \subseteq k[y,z]$, the composite relation is

$$
R_2 \circ R_1 \;=\; \bigl\{(x,z) \;:\; \exists\, y,\ (x,y)\in R_1 \ \wedge\ (y,z)\in R_2\bigr\}
$$

Algebraically: form $I_1 + I_2 \subseteq k[x,y,z]$ (the fibre product / pullback), then
**project away $y$**. The algebraic counterpart is the **elimination ideal**

$$
\boxed{\;I_{12} \;=\; (I_1 + I_2)\;\cap\;k[x,z]\;}
$$

computed by a Gröbner basis with respect to a block order in which $y > x,z$: the elements
of the basis not involving $y$ generate $I_{12}$.

```tikz
\usepackage{tikz-cd}
\begin{document}
\begin{tikzcd}[row sep=large, column sep=large]
& V(I_1+I_2) \subseteq X\times Y\times Z \arrow[dl] \arrow[dr] \arrow[dd, "\pi_{XZ}"description, near start] & \\
R_1 \subseteq X\times Y \arrow[dr] & & R_2 \subseteq Y\times Z \arrow[dl] \\
& \overline{\pi_{XZ}(V(I_1+I_2))} = V(I_{12}) &
\end{tikzcd}
\end{document}
```

## Failure 1: the composite is not a variety

**Chevalley's theorem**: the image of a variety under a projection is a **constructible
set** — a finite boolean combination of varieties — not a variety. Over $\mathbb{R}$ it is
worse: by **Tarski–Seidenberg** the image is **semialgebraic**, i.e. defined by equations
*and inequalities*.

Concretely, project the hyperbola $xy = 1$ to the $x$-axis: the image is
$\{x \ne 0\}$, which is not closed. Over an algebraically closed field (and in this
particular example also over $\mathbb{R}$), its Zariski closure is the whole line, so

$$
V(I_{12}) \;=\; \overline{R_2\circ R_1} \;\supsetneq\; R_2\circ R_1
$$

**Over an algebraically closed field elimination computes the closure, and the closure can be strictly
bigger.** Composing two algebraic factors and re-expressing the result as one algebraic factor can
therefore *lose information*: you gain spurious solutions.

**Over $\mathbb R$ the elimination ideal is not the ideal of the projection of the real points.** Take
$I=(x^2+y^2)$. Its real zero set is the origin, which projects to $\{0\}$, but $I\cap\mathbb R[x]=0$, so
$V(I\cap\mathbb R[x])$ is the whole line. In general $V(I_{12})\supseteq\overline{R_2\circ R_1}$ is all
that holds for real points (equality in the diagram above is over an algebraically closed field).

## Closure after each step can break associativity

Over an infinite field (such as $\mathbb{R}$ or $\mathbb{C}$), let $A$ relate a singleton to the whole line, $B$ be $xy=1$, and $C$ relate only $y=0$ to a singleton. Write $\star$ for relational composition followed by Zariski closure.

**Proof.** $B\star A$ fills the puncture at zero, so $C\star(B\star A)$ relates the two singletons. But $C\star B$ is empty, hence $(C\star B)\star A$ is empty. Thus closure at each step does not even define an associative composition in general. An inclusion into an overapproximation alone supplies no categorical coherence theorem.

Keeping the existential witnesses gives ordinary relational composition. Over the reals, semialgebraic relations are closed under it by Tarski–Seidenberg. Associativity follows by writing both bracketings as the same simultaneous existential formula.

## Failure 2: degree and generator blowup

Even accepting the closure, the composite is a *worse* object:

- **Degree.** Eliminating can raise the degree. For composing explicit polynomial maps
  (or eliminating a single scalar variable $y$ between two hypersurfaces), degrees multiply
  up to $d_1 d_2$, so a chain of $L$ maps of degree $d$ has degree up to $d^L$. The chain
  of powers $y=x^d$ needs all of it; $y=x^2$ with $y=z^2$ gives $x^2=z^2$, of degree 2.
  For general implicit relations eliminating $q \ge 2$ variables, the degree can already
  exceed $d_1 d_2$: eliminating $(y_1, y_2)$ from $I_1 = \langle x_1 - y_1^2 - y_2^2,\; x_2 - y_1 y_2\rangle$
  (degree $d_1 = 2$) and $I_2 = \langle z - y_1\rangle$ (degree $d_2 = 1$) gives the irreducible
  degree-$4$ equation $z^4 - x_1 z^2 + x_2^2 = 0$, and in general elimination can grow
  doubly exponentially (Failure 3). A dense template of degree $d^L$ has $\binom{N + d^L}{d^L}$ coefficients
  ([[The Veronese Parametrisation]]), which is hopeless for a learner that does not know which
  monomials occur.
- **Number of generators.** A Gröbner basis can have far more elements than the input, and
  their coefficients grow explosively even for small inputs.

## Failure 3: the complexity is doubly exponential

- **Mayr–Meyer**: ideal membership in $k[x_1,\ldots,x_n]$ is **EXPSPACE-complete**, and
  Gröbner bases can require degrees $2^{2^{\Omega(n)}}$.
- For **zero-dimensional** ideals (finitely many solutions) it is much better: single
  exponential, and FGLM converts between orders in $O(nD^3)$ where $D$ is the quotient dimension, counting multiplicities.
  But $D \le d^n$ already.
These are worst-case costs. Linear constraints, small separators and special ideals can make local elimination attractive.

## Conditioning of elimination

The leading monomial of $\varepsilon x^2+x$ changes at zero, and one root escapes to infinity. A small coefficient error can therefore change the combinatorics of an elimination. Away from degree and pivot changes, a fixed calculation can be stable. Check perturbations of the fitted coefficients and report residuals in the original problem. A border basis also requires a well-conditioned choice of quotient basis.

## When to keep the factors

Keeping local factors avoids constructing an elimination ideal. Exact inference may still require carrying all branches and their dependencies. A locally chosen root need not extend to a global solution.

For a chain of $L$ polynomial maps of degree at most $d$ between $q$-dimensional spaces, invert a generic endpoint assuming finite fibres. Composition multiplies degree bounds, and Bézout gives the following upper bounds on isolated complex candidates:

| strategy | bound |
|---|---|
| compose/eliminate, then solve once | degree up to $d^L$ for explicit maps (by substitution), then up to $(d^L)^q$ roots; implicit relations also require Gröbner elimination and may exceed degree $d^L$ |
| solve locally, follow **one** branch | $L$ systems with up to $d^q$ roots each |
| solve locally, follow **all** branches | up to $d^{Lq}$ candidates after the last factor |

So local solving saves the elimination, and it saves roots only if few branches are followed. It does not
remove the branching: three complex square roots one after the other give 2, 4 and 8 candidates, the roots
of $x^8=1$. The field matters as well: over $\mathbb R$ that equation has two roots. The case for
`Mycelium.jl` is therefore the missing Gröbner basis and the choice of which branches to keep, not a
smaller number of answers.

## The residual role for elimination

Elimination is still the right tool for **compile-time, small-scale, structural** questions
that are asked once rather than in a loop:

- **Feasibility.** Dominance tests whether generic observations in an irreducible algebraic target have complex preimages over an algebraically closed field. Real observations need separate checks. For $x=y^2$ negative inputs have no real preimage. A solver may still support the query and report infeasibility.
- **Uniqueness.** Birationality gives an inverse on suitable dense open subsets. It need not give a total function. The hyperbola above misses zero. Conversely $y^3=x$ is single-valued over the reals but generically three-valued over the complex numbers.
- **Critical values.** Eliminate the target from the equations and rank conditions to obtain a closure of candidate values. Check real attainability, roots at infinity and any dependence on learned coefficients before reusing a discriminant.

Related: [[Branches and the Discriminant]], [Composition of Statistical Games](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#composition-energies-add-entropies-chain-definition-22),
[[Algebraic Statistics Bridge]], [[Open Problems in Algebraic Implicit Learning]],
[[Depth in Implicit Learning]]
