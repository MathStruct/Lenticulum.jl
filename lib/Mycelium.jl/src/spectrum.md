#implementation

> `sweep_spectrum` (`spectrum.jl`, I14): the eigenvalues of one sweep of message passing, linearised at its fixed point. They give the
> rate of convergence before a long run is started, and say which acceleration fits: momentum or Anderson mixing for a real slow mode near 1, damping for one
> near $-1$, another order or Anderson mixing for a complex one.

> Sources: Weiss & Freeman, *Correctness of Belief Propagation in Gaussian Graphical Models of Arbitrary Topology*, Neural Computation 13(10), 2001 (Gaussian BP as a linear iteration on the means once the precisions have converged). code: `spectrum.jl`; tests: `lib/Lenticulum.jl/test/sweep_spectrum.jl`;
> vault: [[Composing Optimisers]] §4.
>
> Bibliography: [[Bibliography#^weiss2001gaussian|Weiss & Freeman 2001]]

## Theory

Write the stored messages as one vector $x$, one sweep as $x\mapsto\Phi(x)$ and $x^*=\Phi(x^*)$. Close to it the error obeys $e'=J e$ with $J=\partial\Phi/\partial x$ at
$x^*$, so it shrinks by the spectral radius $\rho(J)$ per sweep in the long run, and $-1/\log_{10}\rho$ sweeps give one digit. For $\rho>1$ almost every start close to $x^*$ is driven away.

The precisions of linear Gaussian models do not depend on the means, so $J$ is block triangular and its eigenvalues are those of the mean block and of the precision block together.

## Implementation

- **Coordinates.** $\eta$ and the lower triangle of $\Lambda$ of every stored Gaussian message, each divided by the size of its message. The division is a similarity
  transformation, so it changes the rounding errors and not the eigenvalues. Points and trivial messages are constants.
- **Differences.** Central, step $\epsilon^{1/3}$ in the divided coordinates; exact up to rounding for the means of a linear model. Where the step backwards leaves the valid messages, the difference is
  taken forwards, with an error of order $\epsilon^{1/3}$. All sweeps run on a copy of the store.
- **Cost.** $2n$ sweeps for the matrix with $n$ coordinates, then $O(n^3)$. With `krylov = k`, $2k$ sweeps and $O(nk^2)$: Arnoldi's method with Gram–Schmidt twice. The Ritz values at the
  edge of the spectrum settle first. `errors` holds the residual $\lVert Jv-\lambda v\rVert$ for a unit vector $v$; for a $J$ far from normal a small residual does not bound the distance to an eigenvalue.
- **Zero eigenvalues.** A sequential sweep overwrites messages before they are read, and on a tree $J$ is nilpotent. A defective zero of multiplicity $k$ appears as values of size $\epsilon^{1/k}$: values below about $10^{-2}$ mean "fast".
- **Refused:** `AndersonSchedule` and `ResidualSchedule`, whose sweeps are no fixed maps; sampled messages; stores that a sweep still changes; other beliefs than Gaussians of `Float64` or `Float32`.
- **Devices (I48).** The coordinates, the differences and Arnoldi's basis stay on the host, only the sweeps run on the device. The messages are joined there and read in one transfer per sweep, and written in one, whatever their number.
- **Float32.** The step follows the type, $\epsilon^{1/3}\approx5\cdot10^{-3}$, and the store may be $10^{-4}$ from its fixed point. On six random loopy graphs the radius was within 2% of the `Float64` one (Arnoldi: 3%). Small eigenvalues are lost in the rounding, about $10^{-4}$.

## Checks

On eight random loopy graphs of scalar variables, the squared eigenvalues of a flooding sweep equal those of Gaussian BP written out in closed form and differentiated by ForwardDiff, each twice, to $10^{-6}$ (squared, because one sweep
of the library does half of that round). The measured decay of a perturbation follows the radius for flooding, damped flooding, a sequential and a spanning-tree order on vector variables. On the divider of
[[Composing Optimisers]] §4.1 it gives $\rho=0.9347$ for flooding ($R_1=2$, $R_2=3$) and $0.6667=\rho^6$ for the spanning-tree order.

On JLArrays the spectra of a ring of vector variables, alone and as three replicas of a plate, equal those on the host: in `Float64` to $10^{-7}$, in `Float32` to 3% (`test/device_spectrum.jl`; it passes on CUDA too, 2026-12-25).

Not covered: expectation propagation (the code path is the same, but no test runs it), graphs with more than a few hundred coordinates.
