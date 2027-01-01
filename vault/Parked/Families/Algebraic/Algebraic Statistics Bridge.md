#model #derivation

> Finite conditional independence has polynomial equations. Structure learning also needs a candidate model class and a sampling model.

> Sources: original to this vault; Drton, Sturmfels & Sullivant (2009), *Lectures on Algebraic Statistics*.
> tests: `tools/check_parked.py` (selected mathematical examples only)
>
> Bibliography: [[Bibliography#^drton2009lectures|Drton et al. 2009]]
>
> Theory (CT-ML wiki): [Lax Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Lax-Functor) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Conditional Independence](https://mathstruct.org/CategoryTheory-ML-Wiki/Conditional-Independence) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens)

## Conditional independence is determinantal

Let $X, Y$ be discrete with $|X| = a$, $|Y| = b$, and let
$p \in \Delta^{ab-1}$ be the joint probability table, $p_{ij} = P(X=i, Y=j)$. Then

$$
X \perp\!\!\!\perp Y \iff p_{ij} = p_{i+}p_{+j} \iff \operatorname{rank}(p) = 1
\iff \text{all } 2\times 2 \text{ minors vanish}
$$

$$
\boxed{\;p_{ij}p_{kl} - p_{il}p_{kj} = 0 \quad \text{for all } i<k,\ j<l\;}
$$

Independence is the vanishing of a set of quadrics. Conditional independence
$X \perp\!\!\!\perp Y \mid Z$ is the same statement slice-by-slice in $z$: the $2\times 2$
minors of each $z$-slice $(p_{ijz})_{i,j}$ of the joint table ($p_{ijz}p_{klz} - p_{ilz}p_{kjz} = 0$, which automatically hold when $p_{++z} = 0$).

So the model "all distributions satisfying this CI statement" is a **determinantal variety**
intersected with the probability simplex. This is the founding observation of
**algebraic statistics** (Drton–Sturmfels–Sullivant, *Lectures on Algebraic Statistics*;
Pistone–Riccomagno–Wynn).

## Structure learning needs a hypothesis class

For a fully observed discrete DAG one can test the conditional independences in its Markov property using minors of appropriate marginal tables, with nonnegativity and normalisation. Zero-mass conditioning events impose no conditional restriction. Pairwise tests alone may miss joint dependence. For independent fair bits $X,Y$, their XOR is independent of each one separately but determined by the pair.

For one empirical distribution $p$, the matrix with one row $v_2(p)^\top$ has rank one because of its constant feature. Its kernel has dimension $m-1$ irrespective of the true graph. Hence arbitrary vanishing quadrics do not identify conditional independences. Restrict candidates, assess sampling uncertainty, then compare held-out likelihood and recovery up to observational equivalence.

## Equations for a marginal model

Here the correspondence becomes sharp and useful. Consider a graphical model with a hidden
variable $H$. The **marginal model** — the set of distributions over the observed variables
obtained by summing out $H$ — is the image of a polynomial map

$$
\phi \;:\; \Theta \longrightarrow \Delta, \qquad \phi(\theta)_{\text{obs}} = \sum_h p_\theta(\text{obs}, h)
$$

To find equations for the Zariski closure of the polynomial image, eliminate the parameters $\theta$ (with their simplex sum-to-one constraints) from the ideal of the parametrisation $\phi$ over an algebraically closed field (or eliminate unobserved joint probabilities $p_{\text{obs},h}$ when starting from the unmarginalised joint model). As a separate Gaussian example, for one latent factor and independent residuals, $\sigma_{ij}=\lambda_i\lambda_j$ off the diagonal after fixing the latent variance to one. For four distinct indices the tetrad $\sigma_{ij}\sigma_{kl}-\sigma_{il}\sigma_{kj}$ vanishes by substitution. This is a $2\times2$ minor.

Projection acts on sets. Marginalisation pushes a measure through a projection and retains relative mass. Replacing the projected model by its Zariski closure can lose inequalities.

These are comparisons. Computing equations for an entire model image is a different task from summing probabilities for a fixed parameter. Neither worst-case bound proves the other.

## The semialgebraic gap, made concrete

For finite latent classes, a two-way probability table is a mixture of product distributions. Its nonnegative rank is at most the number of classes: absorb each mixing weight into one factor. Conversely normalise both vectors in each nonzero nonnegative rank-one summand. The products of their sums give mixing weights adding to one. Ordinary rank constraints alone can miss this positivity requirement.

Equal algebraic closures need not imply equal feasible distributions. The maximum likelihood degree counts complex critical points for generic data under the relevant regularity exclusions, not local maxima of EM. Use [[Toric Models as Factors]] for a family with explicit sufficient statistics and exact small-table checks.

Related: [[Toric Models as Factors]], [[Composition is Elimination]], [Composition of Statistical Games](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#composition-energies-add-entropies-chain-definition-22), [[The Algebraic Factor as a Statistical Game]], [[Factors are Parameterized Statistical Games]]
