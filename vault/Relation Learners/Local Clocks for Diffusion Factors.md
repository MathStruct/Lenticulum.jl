#derivation #design

> Two factors may use different noise levels. What that means depends on whether time belongs to a shared random variable, a local optimisation schedule or a noisy observation of a common latent. Only the first automatically gives one noise level per variable.

> Sources: Song et al., *Score-Based Generative Modeling through Stochastic Differential Equations*, §3.4 and Appendix B. Bao et al., *One Transformer Fits All Distributions in Multi-Modal Diffusion at Scale*, §3. Du et al., *Reduce, Reuse, Recycle*, §3. The clock comparisons and tests below are proposals for this vault.
>
> Bibliography: [[Bibliography#^song2021sde|Song et al. 2021]] · [[Bibliography#^bao2023unidiffuser|Bao et al. 2023]] · [[Bibliography#^du2023reduce|Du et al. 2023]]
>
> code: `lib/VariationalDiffusion.jl/src/schedule.jl`, `lib/VariationalDiffusion.jl/src/predictor.jl`, `lib/VariationalDiffusion.jl/src/implicit.jl`, `lib/VariationalDiffusion.jl/src/sampler.jl`. `bench/adversarial/formulas.jl` checks the composition law, the port message and the order gap on random instances.
>
> Theory (CT-ML wiki): [Markov Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Markov-Category) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

## 1. Which time is stored?

[[The VP-SDE]] already has a time-dependent rate. The network input $t$, integrated noise $\tau$, numerical solver iteration and physical time of a modelled process are four different quantities. For deterministic nonnegative integrable $\beta$,

$$
dX_t=-\tfrac12\beta(t)X_t\,dt+\sqrt{\beta(t)}\,dW_t,
\qquad \tau(t)=\int_0^t\beta(s)\,ds.
$$

Multiplying by $e^{\tau(t)/2}$ cancels the drift. The stochastic integral has covariance $\int_0^t e^{\tau(s)}\beta(s)\,ds\,I=(e^{\tau(t)}-1)I$. Rescaling gives the transition over integrated time $u=\tau(t)-\tau(s)$,

$$
P_u(x,\cdot)=\mathcal N(e^{-u/2}x,(1-e^{-u})I).
$$

The zero-time kernel is the identity. Finite terminal time retains a nonzero signal. Two schedules agree in corruption law at equal integrated time given the same units and reference covariance. A predictor still expects its own training convention for $t$.

| Existing path | Meaning |
|---|---|
| `VPSDE` | Linear rate in $t$, queried through `alpha` and `sigma` |
| `NoisePredictor` with `NoiseBlocks` | Scalar, per-block vector or block-by-batch time matrix |
| `ImplicitDiffusion` with `levels` | Each block follows the quadrature node or stays at a supplied level. `conditional_levels` holds fully clamped blocks near clean by default |
| Reverse sampler with `clamp_level` | Fully held blocks use a fixed corruption level while free coordinates anneal. Partially clamped blocks use replacement |

A positive `tmin` is only approximately clean. Quadrature nodes evaluate a field at a candidate answer. They do not record a trajectory of noisy states. With a time vector the predictor should be trained at the relevant combinations. In general equal clocks do not determine it at the others: at $\rho=0.9$ one trained at equal clocks failed on staggered and held paths, though not on alternating ones ([[Relation and Clock Experiments]] §6). For independent coordinates equal clocks can suffice, since the exact predictor treats each coordinate alone.

## 2. Why block clocks commute

> [!proposition] block clocks commute
> The forward kernels form an action of $(\mathbb R_{\ge0},+)$ in Markov kernels. Acting on disjoint blocks gives the product action of $\mathbb R_{\ge0}^n$ by independent innovations.
>
> > [!proof]
> > Apply $P_u$ then $P_v$ with independent innovations. The conditional mean is $e^{-(u+v)/2}x$ and the scalar variance is
> >
> > $$
> > e^{-v}(1-e^{-u})+(1-e^{-v})=1-e^{-(u+v)}.
> > $$
> >
> > This proves the composition law, block by block. Changing the order leaves the conditional kernel unchanged for every starting point, hence also for correlated data. $\square$

^prop-clocks-commute

In Lean: `blockClock_comp`, `blockClock_comm` and, for the checks below, `product_gap`, `port_law`, `port_message` and `order_gap` in `lean/Lenticulum/BlockClocks.lean`.

A deterministic nondecreasing path $u_i(s)$ with absolutely continuous coordinates gives a one-parameter process with rates $\dot u_i(s)$. A zero rate holds that block. Decreasing a clock requires reversal or conditioning. Negative variance cannot implement it.

**Exact reverse check.** Fix the clean joint law and a deterministic path. Reverse each edge using the Bayesian inverse under its actual incoming marginal. For two steps the intermediate marginal cancels in Bayes' formula,

$$
\int \frac{p_0(x)K_1(y\mid x)}{p_1(y)}
\frac{p_1(y)K_2(z\mid y)}{p_2(z)}\,dy
=\frac{p_0(x)(K_2\circ K_1)(z\mid x)}{p_2(z)}.
$$

Here densities and positive denominators are assumed. For held coordinates use the identity kernel and condition on their values. If the forward composites agree, the reverse kernels agree almost surely. Approximate scores, different priors or a state-dependent path selection can break this argument. Matching endpoint laws does not imply matching sample paths.

## 3. Three meanings of two factor times

With clean factors $f(x,y)$ and $g(y,z)$, ask what the two copies of $y$ denote.

1. **Variable clocks.** Both factors see the same noisy $y$ with the same integrated time. This resolves the type of the shared observation. It does not make the product of locally smoothed factors a joint marginal.
2. **Factor temperatures or smoothing times.** Sum local energies evaluated at their own levels. This defines a family of objectives and, when normalisable, a family of laws. A reverse VP sampler needs an additional proof that these laws follow its forward equation.
3. **Port clocks.** Introduce separate observations $y_f,y_g$ of clean $y$, with independent conditional kernels $P_u,P_v$. Keep the clean latent in the graph or integrate it out once. This defines an augmented model.

**Product counterexample.** Use two unit Gaussian densities on the same real coordinate. The normalised clean product has variance $1/2$. Diffusing that product gives $1-e^{-u}/2$. Diffusing each expert leaves both unit Gaussians invariant, so their normalised product still has variance $1/2$. Even equal clocks and commuting kernels fail to repair this discrepancy. See [[Composing Diffusion Factors]].

**Port calculation.** For $y_i=a_i y+\xi_i$ with $a_i=e^{-u_i/2}$ and independent noise variance $s_i^2=1-a_i^2$, suppose the incoming likelihood on $y_i$ is proportional to $\mathcal N(m_i;y_i,r_i)$. Integration over $y_i$ gives $\mathcal N(m_i;a_i y,r_i+s_i^2)$ by convolution. Expanding its square gives the message precision and information

$$
J_i=\frac{a_i^2}{r_i+s_i^2},\qquad h_i=\frac{a_i m_i}{r_i+s_i^2}.
$$

Add these to the clean prior once. A frozen posterior message may already contain the training prior. Recover a likelihood ratio only where that prior has support and the observation model justifies it. Reusing the same evidence twice violates conditional independence. Measurements of these mistakes, and the message for matrix observations: [[Relation and Clock Experiments]] §5. See [[Exchanging Beliefs Between Frozen Models]] and [[RQ-019 Calibrating Local Diffusion Clocks]].

## 4. Overlapping generators

Overlap alone does not force order dependence. Two ordinary VP kernels on the same coordinate still add their integrated times. For an explicit failure take unit directions $a,b$ and projectors $A=aa^\top,B=bb^\top$. Diffuse only along the chosen direction. Its mean map is $M_A(u)=I+(e^{-u/2}-1)A$, with innovation covariance $I-M_A(u)^2$. This preserves the standard Gaussian by covariance addition.

Starting at $x$, the difference between the two orders in conditional means is exactly

$$
(M_B(v)M_A(u)-M_A(u)M_B(v))x
=(1-e^{-u/2})(1-e^{-v/2})(BA-AB)x.
$$

This follows by multiplication. Choose $a=(1,0)$, $b=(1,1)/\sqrt2$ and $x=a$. Then $(BA-AB)x=(0,1/2)$ and the gap has norm asymptotic to $uv/8$. An invariant Gaussian start would conceal the discrepancy. Orthogonal or parallel projectors give zero. The gap of the covariances, and measurements: [[Relation and Clock Experiments]] §7.

For bounded generators a power series gives the analogous leading commutator term. For unbounded generators a formal bracket on test functions alone does not establish commuting semigroups. Compare the transition kernels or prove strong commutation under appropriate assumptions.

## 5. Adaptive schedules need a separate check

Even a choice between invariant kernels can bias a law. On a fair bit both identity and flip preserve fairness. Choose identity at zero and flip at one. The result is always zero. A scheduler depending on the current sample therefore needs its own invariance or path-weight argument. A schedule fixed by external evidence can instead be analysed conditional on that evidence. For exact reverse kernels of block clocks the choice of the next step may depend on the sample; for invariant kernels there is a rule: [[Relation and Clock Experiments#^prop-feedback|proof and measurements]].

[[RQ-020 Order and Adaptivity of Diffusion Clocks]] asks how to distinguish true order dependence from score error and numerical error. Test the exact finite-dimensional cases before using a learned scheduler.
