#example #design

> A small case for each of the first nine [[Research Questions]], plus checks for diffusion
> and language relations. Each specifies a query and a result that can falsify an
> implementation or an assumption. Passing a case never establishes the general theorem.

> Sources: original to this vault (derived controls and proposed tests). The numerical triangle and the shift construction are in RQ-004 and RQ-002. The executable F18 checks are in `tools/frozen_bridge.py`. Related tests are in `lib/Lenticulum.jl/test/rq008.jl`.

## Running the Julia benchmarks

The [manual suite](https://github.com/MathStruct/Lenticulum.jl/tree/dev/bench/adversarial)
covers these cases, an F18 coupling, a noisy ring and six latent symmetry experiments. Run from the repository root.

```sh
julia bench/adversarial/run.jl
julia --project=bench/adversarial -e 'using Pkg; Pkg.instantiate()'
julia --project=bench/adversarial bench/adversarial/run.jl --families
```

Append case IDs such as `RQ008` and `T10` to select queries. The first command runs
numerical references and deliberately incorrect controls. The last also measures
repository methods on supported cases. A miss means the measurement differs from
the target. For instance, RQ-006 checks the exact variance even for approximate BP.
The runner reports skipped cases separately. No CI job runs this suite.

## 1. Research questions

Use natural logarithms. Distinguish an exact answer, an approximation and a refusal
to answer inconsistent evidence. In particular a mode finder need not be a sampler.

### RQ-001. A tangent clamp

Take $U(x,y)=(x^2+y^2-1)^2/2$. Clamp $x$ to $0$, $1$ and $2$.
The free minima are respectively $\{-1,1\}$, $\{0\}$ and $\{0\}$ with second
derivatives $4,0,6$. Only the last query has positive minimum energy. This
polynomial tests slice geometry independently of density smoothing.

### RQ-002. A vanishing symbol

Apply the sum of shifts $0,h,2h$ to $\cos(2\pi u/(3h))$. It gives zero.
A single-frequency division fails. A local solution for that same cosine as
forcing is the real part of

$$
H(u)=\frac{u e^{2\pi i u/(3h)}}{h(\omega+2\omega^2)},\qquad \omega=e^{2\pi i/3}.
$$

Substitution cancels the term proportional to $u$. Check the residual on $[0,1]$
and record the norm as $h$ halves. The forcing here changes with $h$.

### RQ-003. The only gradient crosses an edge

Let $Y=\theta+\epsilon$ with standard normal noise. The downstream loss is
$Y^2/2$. At $\theta=1$ the derivative of its expectation is one. Freezing the
distribution of $Y$ gives zero. Use common noise in central differences. As a
negative control replace the downstream loss by a constant.

### RQ-004. A weak edge closes a triangle

Use the section "A triangle that loses to a path" of [[RQ-004 Is the Bethe Criterion Consistent for Structure Learning]]
with $a=1/2$ and $t=0.01$. Exact fitting followed by the pairwise Bethe partition
ranks the path ahead by about $0.002469$ nats per observation. The exact score
favours the triangle by about $0.00002813$. Check both signs before using this
criterion to accept edits.

### RQ-005. A shared location parameter

Observe two unit-variance Gaussian measurements with correlation $1/2$ and common
mean $\theta$. Adding the marginal Fisher informations gives two. The joint value
is $\mathbf 1^\top\Sigma^{-1}\mathbf 1=4/3$. Conditioning the second on the first
adds only $1/3$ to the first measurement's one. Set the correlation to zero as a control.

### RQ-006. Correct means, incorrect variances

Take a triangle with unary precision one and edge energies $(x_i-x_j)^2/2$.
The precision has diagonal three and off-diagonal minus one. Its inverse has diagonal
$1/2$. Pairwise Gaussian BP from symmetric zero messages converges to variance
$1/\sqrt5$ since the cavity precision satisfies $d=3-1/d$ with $d>1$.
Remove the unary terms and the constant vector becomes a null direction. A finite
proper joint variance then needs an anchor.

### RQ-007. Identical local risks

Let $X$ be a fair bit. Compare losses $(X,X)$ and $(X,1-X)$. Every individual
loss has the same distribution. The mean of the worst half of total losses
is two versus one. A procedure given only the local loss distributions must fail
on at least one of these. Passing the shared bit removes the ambiguity.

### RQ-008. Two cells, one smooth mode

Mix unit Gaussians centred at $\pm 1/2$ with equal weights. The smooth energy has
one minimum at zero. The hard lower envelope has two at the means. Separately test
the two fair switches in [[RQ-008 Overlays, Mixtures and Tropical Limits]].
Their agreement probability is $1/(1+e^{-1})$ before clamping and $1/2$ at zero.

### RQ-009. Equal minima, unequal masses

Draw $K$ uniformly from two labels and use the unnormalised joint weight
$\tfrac12\exp(-z^2/(2s_K^2))$ with widths one and three, relative to counting
and Lebesgue measure. The two peaks have equal height. Integration gives branch
shares $1/4,3/4$. Given $z=0$ the shares revert to $1/2,1/2$. Adding Gaussian
normalisation constants changes the problem. Report both the branch frequencies
and within-branch variances.

## 2. Diffusion and implicit queries

These controls follow [[Open Problems in Implicit Diffusion Learning]]. The analytic
examples isolate individual failure modes before fitting a neural model.

| problem | input and query | expected diagnostic |
|---|---|---|
| T1 | Minimise $(y^2-1)^2$ from positive starts with small descent steps. | One of two stable answers is missed. Include negative starts. |
| T2 | Add isotropic Gaussian noise of standard deviation $s$ to a uniform unit circle. | For small $s$ the density ridge lies at radius $1-s^2/2+O(s^4)$. Compare the displacement at $s$ and $s/2$. |
| T3 | Solve $y^2=x$ for $x=0.01,0,-0.01$. | Two real roots, a double root, none. At zero the implicit derivative is singular. |
| T4 | Clamp $x=2$ on the unit circle. | No exact answer. A nearest-point policy returns $(1,0)$ and must record the violation. |
| T5 | Train only on an upper semicircle and query the lower half. | Compare with a full circle agreeing on training observations. Flag extrapolation since the data do not determine the continuation. |
| T6 | Integrate the field $(-y,x)$ counterclockwise around a unit square. | Circulation two rules out a scalar potential. |
| T7 | Use the positive branch $y=1$ for training while the other root $y=-b$ is free, $b>0$. | For residual $(y-1)(y+b)$ the positive root has zero derivative in $b$. |
| T8 | Minimise $\lambda y^2/2+\rho^2(y-1)^2/2$. | The answer is $\rho^2/(\lambda+\rho^2)$. Scaling both coefficients equally leaves it fixed. |
| T9 | Choose `aaa` or `bbb` fairly and mask only the middle. | Exact ends agree surely. The product of observed bigrams gives agreement $1/2$. |
| T10 | Give two agents the same 90/10 prior and no information. | Fusion stays at 90/10. Multiplication without prior correction gives $81/82$ for the first state. |
| T11 | Iterate $y\mapsto 1-y$ from zero. | The unique fixed point is $1/2$ but iteration cycles. Half damping reaches it immediately. |

## 3. Editable language models and F18

| case | intervention | expected result |
|---|---|---|
| private notation | Swap the two labels of a fair binary interface on one side. | Unpaired frequencies stay unchanged while the correct alignment reverses. |
| lost dependence | Compare uniform pairs `00`, `11` against uniform pairs `01`, `10`. | Both one-site beliefs are fair. Asking for equality distinguishes them with certainty. |
| duplicate evidence | A fair hidden bit has one 90% reliable reading. Forward it twice with the same observation ID. | Posterior confidence stays at 90%. Two independent matching readings would give $81/82$. |
| deletion | Start with two independent fair bits and clamp the first to one. Insert equality, then remove it. | The second bit's probability of one goes from $1/2$ to one and back to $1/2$. |
| impossible edit | Under equality clamp the two bits to opposite values. | Zero evidence mass. Report inconsistency before normalisation. |
| long-range copy | Compare `a...a` and `b...b` against `a...b` and `b...a`, fair within each pair. | All windows of width four or less agree across sources. The correct last letter given the first reverses. |

For a runnable subset see [[Exchanging Beliefs Between Frozen Models]] §4.
For deterministic probabilities compare maximum absolute error with $10^{-8}$ in
Float64 on these small well-conditioned examples. For samples report counts, seeds
and uncertainty. A rare branch missed in ten draws is weak evidence of a defect.

## 4. Latent symmetries

Run the six manual experiments with Julia 1.12. The reference and negative control for each case share the same inputs. Other learners can supply the labelled measurements in `bench/adversarial/symmetry.jl`.

```sh
julia bench/adversarial/run.jl F27 F28 F29 L28 L29 L30
```

- **F27 and L28** test [[Morse-Bott Critical Manifolds]] and [[RQ-022 Certifying Critical Manifolds After Edits]]. A residual bound needs a tube and a normal gap. Adding a coordinate sensor at tangency leaves a zero Hessian direction even though rotating the solution no longer preserves the measurement.
- **F28 and F29** test [[Universal Approximation Modulo Latent Symmetries]] and [[RQ-023 Approximating Orbits with Finite Learners]]. A sampled average of a tilted polynomial has radius error $0.1$ but full minimum-set Hausdorff error $2.1$. An invariant quadratic perturbation instead preserves all angles until the radius collapses. Check the slice hypotheses before applying the displacement bound.
- **L29 and L30** test [[Implicit Differentiation Modulo Latent Symmetries]] and [[RQ-024 Gradients Across Symmetry Changes]]. Use a moving-angle lift as well as a fixed-angle lift. The squared radius is invariant but the first coordinate changes. At zero, $b\mapsto\max(b,0)$ and its square have the same underlying solution and different differentiability.

These examples use explicit polynomial fits and small dense linear solves. They check the formulas, not the library: no Lenticulum learner or solver is measured (F32 in [[Backlog F Families]]). They do not measure training stability on a large graph.
