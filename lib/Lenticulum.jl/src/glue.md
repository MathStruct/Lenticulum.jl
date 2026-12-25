#implementation

> `SumFactor(total, terms, dim; weights)` and `FunctionFactor(g, nin => nout)` (`glue.jl`): the exact relations $y = \sum_i w_i x_i$ and $y = g(x)$, without noise and
> without parameters. Both are [[hard_constraint|`HardConstraintFactor`]]s built at the call. Backlog row U5.

> Sources: Bell & Cathey, *The Iterated Kalman Filter Update as a Gauss–Newton Method*, IEEE Trans. Automatic Control 38(2), 1993 (the iterated linearisation). code: `glue.jl`; `hard_constraint.jl`, `nonlinear.jl`; tests: `test/glue.jl`.
>
> Bibliography: [[Bibliography#^bell1993iekf|Bell & Cathey 1993]]

## Which factor for which relation

| relation | factor |
|---|---|
| $y = \sum_i w_i x_i$: a sum, a difference, an average (`weights = :mean`) | `SumFactor` |
| $y = g(x)$ for a given function | `FunctionFactor`; with noise [[nonlinear\|`NonlinearFactor`]] |
| a permutation, a selection, a concatenation | [[split\|`SplitFactor`]] |
| a reshape | none: a variable is a vector, and `vec` does not move its entries |
| $z = (x - b)\oslash s$ with the log-Jacobian | [[scale_shift\|`ScaleShiftFactor`]] |
| $\sum_i A_i x_i = c$ with matrices | `HardConstraintFactor` |
| a constant | `DataFactor`, `InputFactor` (values from outside), or `pin!` on the store |

## Messages and free energy

`SumFactor` is the relation $y - \sum_i w_i x_i = 0$. Its messages and its Bethe term are `HardConstraintFactor`'s, exact for points, Gaussians and extended Gaussians.

`FunctionFactor` replaces $g$ by $Ax + b$ around a point $\bar x$ and uses the relation $y - Ax = b$. The point is the mean of the incoming belief on $x$ for the message to $y$ and
for the free energy, and the mean of the cavity for the message to $x$, or `x0` where there is none. So the normaliser of $y$'s density under $x\sim\mathcal N(m,S)$ is that of
$\mathcal N(g(m), ASA^\top)$, with the Jacobian $A$ at $m$, and not at the solution of $g(x) = y$.

With `Linearization(iterations = k)` the message to $x$ is linearised $k$ times, each time at the posterior mean before. For a point $y$ and an invertible $g$ this is Newton's method for
$g(x) = y$. With fewer equations than unknowns it is Gauss–Newton for the most probable point of $\{x : g(x) = y\}$ under the cavity. Without a cavity the next point is the one closest to the last on the
linearised solution set.

## Limits

- The iteration need not converge. For a circle of radius 2 (one equation, two unknowns) it had not converged after 60 steps for three of six random starts; started within 0.4 of the circle, all six converged.
- A $y$ outside the image of $g$'s linear model is a contradiction of exact relations, and throws.
- `Unscented()` is refused: its linear model has an error covariance, which would be a noise.
- No batched plate kernel: each replica of a plate is computed alone.
- No mean-field messages.

## Checks

`test/glue.jl`: twelve random trees with one to three terms against the dense joint Gaussian, marginals and evidence; twelve affine $g$ likewise; polar coordinates backwards to $10^{-9}$; the limit of
`NonlinearFactor` at noise $10^{-9}$, messages and free energy; Newton's steps for $e^x = y$ written out. Four mutants caught. Element types and JLArrays by the fixtures of the other factors.
