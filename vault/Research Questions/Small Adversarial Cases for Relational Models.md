#example #design

> A small case for each of the first nine [[Research Questions]], plus checks for diffusion,
> language relations and the chip-firing rows (T12–T13). Each specifies a query and a result that can falsify an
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
| T12 | Fire a cycle graph with a sink to stabilization, then query the backward polarity: all initial configurations that stabilize to the observed stable one. | Forward: every legal firing order returns the same stable configuration (the abelian property). Backward: the preimage of $s$ is infinite, for example $s$ and $s+L\mathbf 1$, so a single-answer solve in that direction is unfounded. It lies in one coset of the lattice of the reduced Laplacian $L$ but is not the whole coset: on $C_3$ the configurations $(0,0)$ and $(1,1)=L(1,1)$ are both stable. There are $2^{n-1}$ stable configurations and $n$ cosets (the critical group $\mathbb{Z}_n$), with one recurrent configuration in each. |
| T13 | Two sites $A,B$ and a sink. At threshold $t$ a firing removes $t$ chips, sends one to the other site and the rest to the sink. The configuration chooses $t$ (endogenous switching): $t=2$ if there are at least 4 chips in total, else $t=4$. Start from $(2,2)$ and fire $A$ or $B$ first. | $A$ first ends in $(0,3)$ and $B$ first in $(3,0)$, after one firing each: confluence is gone, a point solve returns one of the answers unfounded, and the firing counts $(1,0)$ and $(0,1)$ have no least one. Each fixed threshold is confluent. The outcome depends on the rule: with $t=3$ in place of 4 the ends differ, $(1,0)$ and $(0,1)$, but the firing counts agree; with $t=2$ above 2 chips and else 3, both orders end in $(1,1)$. |

T12 and T13 (2026-12-24) are specified for the chip-firing rows F40–F41 of [[Backlog F Families]] and [[RQ-029 Confluence Under Switching]]. They are analytic cases; the manual suite has no query for them yet. T12 falsifies a single-valued reading of the sandpile relation in the backward polarity; T13 falsifies a functional reading of an endogenously switched sandpile in general, not for every rule. Both were enumerated by a script (all orders for T13, two orders on $C_3$ to $C_6$ for T12) that is not in the repository.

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

These examples use explicit polynomial fits and small dense linear solves. They check the formulas. What the library and a trained network do is measured next. Training stability on a large graph is not measured.

### Measured on the library and on trained networks (F32)

2026-12-24, Julia 1.12.7. Two parts: the adapter `circle` of the manual suite (`bench/adversarial/circle.jl`, `families.jl`), and `bench/symmetry_learner.jl`. Both run the solver and the adjoint of VariationalDiffusion (`implicit_infer`, `implicit_pullback`) on $E(h,b)=(\lvert h\rvert^2-b)^2/4$ with $b$ clamped. For L28 the adapter asks `implicit_roots` for all answers. The script calls `implicit_infer` once per start and applies thresholds of its own: two answers are distinct from a distance of 1e-3, and a point counts as a minimum if its curvature is above -1e-7.

**The exact energy.** F27 and L29 pass. Three cases miss, and `runtests.jl` pins the misses:

| case | measured | exact | why |
|---|---|---|---|
| F29, $b$ equal to the shift | radius 7e-4 | 0 | the curvature vanishes, so the gradient tolerance, $10^{-9}(1+\lVert z\rVert)$, allows a radius of about 1e-3 |
| L30, left slope of $\lvert h\rvert^2$ at 0 | 0.005 | 0 | the same |
| L28, tangent sensor | the answer lies 1e-4 beside the tangent point | the tangent point | the same; the rotation there already counts as broken |

- **The library's stability flag is decided by rounding on an orbit.** It asks for a positive definite Hessian, and along the circle the curvature is zero. Of 64 correct answers it accepts 19 at $b=1$ and 64 at $b=0.25$.
- **So is the refusal of the dense pullback.** At $b=1$ it refuses all 64 answers, because they are exact to rounding. At $b=0.25$ a residual radius error of 5e-11 hides the singularity, and it answers, correctly to 1e-10. The Krylov pullback (MINRES) and the system bordered with the tangent are right in both cases, to 1e-10, for the invariant readout $\lvert h\rvert^2$.

- **With the rotation given to the library** (F34, 2026-12-25; `generators`, [[orbits]]) all 64 answers count as stable at both values of $b$, and the dense and the Krylov pullback are right to 1e-10. The trained invariant networks below have 64 stable answers of 64 as well, for all three seeds. Their derivative errors stay, since they belong to the learned energy. The plain and the averaged networks do not have the symmetry, and the generator is refused for them.

**Trained networks.** A network with two hidden layers of 48 tanh units, 8000 Adam steps on energy values, three seeds, evaluation on a separate random stream. *Plain* sees $(h_1,h_2,b)$, *mean of $k$* averages the same trained network over $k$ rotations, *invariant* sees $(\lvert h\rvert^2,b)$. 64 starts around the circle; ranges over the seeds. "Uncovered" is the largest distance from a point of the true circle to an answer; 64 evenly spread answers leave 0.049 at $b=1$. The last column is the largest error of $d\lvert h\rvert^2/db$ (exact: 1) by the Krylov pullback.

| $b$ | network | distinct answers | uncovered | radius error | derivative error |
|---|---|---|---|---|---|
| 1 | plain | 5–8 | 0.55–1.04 | 0.015–0.027 | 0.16–0.38 |
| 1 | mean of 3 | 6 | 0.56–0.64 | 0.001–0.013 | 0.04–0.10 |
| 1 | mean of 8 | 8 | 0.39 | 0.002–0.008 | 0.03–0.07 |
| 1 | invariant | 64 | 0.05–0.06 | 0.001–0.005 | 0.02–0.05 |
| 0.25 | plain | 3–4 | 0.47–0.58 | 0.018–0.056 | 0.13–0.41 |
| 0.25 | mean of 3 | 3–6 | 0.27–0.49 | 0.015–0.022 | 0.05–0.30 |
| 0.25 | mean of 8 | 8 | 0.19 | 0.006–0.067 | 0.19–0.28 |
| 0.25 | invariant | 64 | 0.03–0.06 | 0.008–0.026 | 0.16–0.41 |

- **The radius looks right while most of the circle is gone.** Without built-in invariance a handful of isolated minima remain. Averaging over $k$ rotations gives answers that repeat every $360/k$ degrees, not a circle.
- **The residual bound holds** for every learned answer within 10 % of the true radius, as it must there. It says nothing about coverage.
- **Small value errors do not give a good derivative.** The invariant network keeps the whole orbit, and its derivative is still off by 16 to 41 % at $b=0.25$. This is an error of the learned energy: pullback and bordered system agree on it. On the plain network the two can differ (0.38 against 0.15 in one case), because its minima are isolated and bordering removes a direction that does carry signal.
- **Collapse comes at the wrong place.** The exact radius reaches 0 at $b=0$. The plain and averaged networks still have a radius of 0.11 to 0.34 there, and of 0.10 to 0.32 at $b=-0.05$. The invariant networks collapse too early: the first value of the sweep 0.1, 0.05, 0.02 without an orbit is 0.1, 0.02 and 0.05 for the three seeds.
- **A sensor shows the loss.** With a sensor at 0 or 0.5 the invariant networks have both intersections (within 0.1) in all three seeds. The plain networks have one of two each time.

**The sensor as a factor of a graph.** The exact energy as a `DiffusionFactor` on $x$, $y$ and $b$, a Gaussian sensor on $x$, inserted and removed with `remove_factor!`, on a tree schedule. **The default query does not return the intersections:**

| message | sensor at 0.5 (intersections at $y=\pm0.87$) | after its deletion |
|---|---|---|
| point | $(0.5, 0)$ | $(0,0)$ |
| Gaussian | `infer!` succeeds, but the marginal of $y$ is improper, with precision $-0.75$ | `infer!` refuses: the answer is not stable |
| mixture | `infer!` refuses: without the anchor the component is improper | refuses, the same |

With the sensor at 1 the Gaussian marginal has precision 0; at 0 Gaussian messages are refused as well. At 1.25, outside the circle, Gaussian and mixture messages give a proper answer beside it.

This is a limit of what the graph asks by default, not a defect of the solver. A channel without evidence gets precision 1 around 0, and every marginal is read separately, so two symmetric answers could not appear in a point or one Gaussian anyway. With $x=c$ clamped, the Gaussian and mixture queries for $y$ are stationary where $y(y^2+c^2)=0$. Point messages use $\lambda=1$ in place of `density_lambda`, which scales the circle energy by $0.002$: they solve $y\,[1+0.001997\,(y^2+c^2-1)]=0$. Both have the one solution $y=0$. For the anchored point query $(0,0)$ is a proper minimum, with curvature $0.998$; for the circle energy alone it is a maximum. The factor alone, with precision 0 on $y$ and a start on either side, finds both points.

**With the evidence read from the beliefs** (F33, 2026-12-25; `ImplicitProx(…; evidence = :belief)`, [[implicit_factor]] §8) a channel without a belief is free, and the sensor counts with its own precision. On the exact energy, with mixture messages:

| sensor at | marginal of $y$ | after its deletion |
|---|---|---|
| 0 | 50 % at $-1$, 50 % at $1$ | refused |
| 0.5 | 50 % at $-0.866$, 50 % at $0.866$ | refused |
| 1 | refused: the circle touches the line, the curvature in $y$ is 0 | refused |
| 1.25 | one answer, $(1.077, 0)$, beside the circle | refused |

Point and Gaussian messages give one of the two points at 0.5, without a hint that there is another. After the deletion every point of the circle is an answer, and none of the three messages can say so (backlog F48). Not measured in a graph: the learned energies.

**Not covered.** One architecture and one training length; training on gradients or on samples; more than two latent dimensions; loopy graphs.
