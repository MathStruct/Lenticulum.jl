# Training through inference when a query has several answers

Run `julia -t 4 --project=bench lib/VariationalDiffusion.jl/examples/branch_exploration.jl` from the repository root
(24 minutes on 4 threads; `LENTICULUM_SMOKE=true` runs it at small size, to check the script). It is the experiment of the
feature L23 and of T7 in [[Open Problems in Implicit Diffusion Learning]]: which branches survive
[[Backpropagation through Implicit Inference]], and with what weight. The rules come from Energy-Based Reasoners
([arXiv:2611.08977](https://arxiv.org/abs/2611.08977), §3.2, A.4 and E).

**Result.** Selecting the answer nearest to the target keeps both branches only if the starts reach every branch. With $K$ starts a
bias remains that shrinks the circle by a factor known in advance. No rule sets the weights of the branches, and none creates a
branch that is missing. Denoising keeps both branches without any solve. So the library got no new function.

## Setup

- **Relation**: the circle with $x$ clamped, $y=\pm\sqrt{1-x^2}$; $x$ uniform in $[-0.9,0.9]$, tested at 17 inputs in $[-0.8,0.8]$.
- **Learners**: a mixture with 64 free means and fixed equal weights (closed form), 300 steps, 4 seeds; an energy network (two hidden layers of 48),
  pretrained by denoising, 150 steps, 3 seeds. Adam on gradients clipped to norm 1.
- **Starting relations**: *displaced*, the circle flattened to 0.8 of its height; *extra*, the same with a third branch $y=0$; *one arc*, the upper arc
  alone; *learned*, trained by denoising on the 3:1 rows.
- **Rows**: *all*, each input once with each of its answers; *3:1*, four rows per input, the upper answer with probability 3/4.
- **Rules**, all with 128 solves per step (rows × $K$), starts $y\sim\mathcal N(0,1)$:

| rule | what is differentiated |
|---|---|
| single | $K=1$: the answer reached, against the row's target |
| forward | of $K$ answers the one nearest the row's target, against that target |
| reverse | $K=1$: the answer reached, against the nearest valid answer that no earlier row of the input has; all are free again at 75 % |
| both | forward chooses the answer, reverse its target (the paper's order) |
| matched | the distinct answers from 16 starts, paired one to one with the valid answers, nearest pair first; what is left over gets no gradient |
| denoising | no inference; the denoising loss on 32 rows. *With forward*: the sum of the two clipped gradients |

Reverse, both and matched need the set of valid answers. An answer counts for a branch within $\tau=0.1$.

## Which gradient each rule computes

Write $z_k(\theta)$ for the branches, $P_k(\theta)$ for the probability that a start ends in branch $k$, and $\ell_k=\tfrac12\lvert z_k-y\rvert^2$.

- **Forward with every branch found**: the exact gradient of $\min_k\ell_k$, away from ties. This is not a likelihood. It is the limit
  $\sigma\to0$ of $-\sigma^2\log\sum_k e^{-\ell_k/\sigma^2}$, a mixture at the answers in which their weights have dropped out. A constant added
  to the energy around one branch changes the branch's weight and leaves $z_k$ and the Jacobian there as they are, so the gradient does not see it.
- **Single**: the expected loss is $\sum_kP_k\ell_k$ and its gradient is $\sum_kP_k\nabla\ell_k+\sum_k\ell_k\nabla P_k$. The adjoint returns
  the first sum only. The second, the motion of the basins' edges, is missing. The adjoint stays exact for a fixed start inside a basin.
- **Forward with finite $K$**: the same omission, with the probability of selecting $k$ in place of $P_k$.
- **Reverse, both and matched**: the gradient with the assignment held fixed. The assignment is greedy and not a minimum over all assignments, so
  the graded loss can jump where it changes.

Measured on 200 random mixtures, along random directions of the means, with $K=4$ for forward:

| slope of the loss by differences, against the adjoint's | median difference / median slope | correlation |
|---|---|---|
| nearest answer, all branches found | 4e-9 | 1.000 |
| single, expected over the starts | 0.62 | 0.785 |
| forward, expected over the starts | 1.0 | 0.483 |

Against the slope of $-\log p(y\mid x)$ of the relation: the nearest answer's has correlation 0.93 and the opposite sign in 12 % of the cases;
the single answer's 0.12 and 50 %.

## The bias of a finite number of starts

If all $K$ starts miss the branch of the target, the nearest answer lies on the wrong branch and is pulled across. For two answers $\pm y$, both
targets equally often and basins of equal probability, this happens with probability $2^{-K}$, and the pulls balance at

$$
z = \pm\,y\,(1-2^{1-K}).
$$

For a share $\pi$ of the upper target, with $p=2^{-K}$, the upper answer balances at $y\,\frac{\pi(1-p)-(1-\pi)p}{\pi(1-p)+(1-\pi)p}$, and the lower one at the mirrored
value for $1-\pi$: the rarer branch moves more. For reverse with two rows per input, both states lie in one basin half of the time and the second is
then pulled across, a quarter of all gradings, so the height is $1/2$. The derivation assumes that the basins stay equal.

Height of the learned circle relative to the true one, start *displaced* (0.78 before):

| rule | rows | predicted | mixture | network |
|---|---|---|---|---|
| single | all | 0 | 0.10 | 0.06 |
| forward, $K=2$ | all | 0.5 | 0.52 | 0.48 |
| forward, $K=4$ | all | 0.875 | 0.88 | 0.86 |
| forward, $K=16$ | all | 1.00 | 1.00 | 1.00 |
| reverse | all | 0.5 | 0.51 | 0.48 |
| forward, $K=2$ | 3:1 | 0.40 | 0.32 | |
| forward, $K=4$ | 3:1 | 0.81 | 0.81 | |
| forward, $K=16$ | 3:1 | 1.00 | 1.00 | |

## Are both branches kept?

Fraction of the inputs with both branches within $\tau$, and in brackets the mean error of the worse branch (measured 2026-12-28, Julia 1.13.4).

| rule | mixture, displaced, all | mixture, displaced, 3:1 | mixture, extra, all | mixture, one arc, all | network, displaced, all | network, learned, 3:1 |
|---|---|---|---|---|---|---|
| before | 0 (0.190) | 0 (0.190) | 0 (0.194) | 0 (1.538) | 0 (0.205) | 0.86 (0.062) |
| single | 0 (0.777) | 0 (0.979) | 0 (0.823) | 0 (0.958) | 0 (0.820) | 0 (1.183) |
| forward, $K=2$ | 0 (0.422) | 0 (0.768) | 0 (0.351) | 0 (0.966) | 0 (0.433) | 0 (0.777) |
| forward, $K=4$ | 0.24 (0.117) | 0.01 (0.303) | 0.97 (0.043) | 0 (0.980) | 0.25 (0.123) | 0 (0.287) |
| forward, $K=16$ | 1.00 (0.002) | 1.00 (0.007) | 0.99 (0.007) | 0 (1.046) | 1.00 (0.036) | 0.88 (0.059) |
| reverse | 0 (0.432) | 0 (0.429) | 0 (0.467) | 0 (0.958) | 0 (0.423) | 0 (0.391) |
| both, $K=4$ | 0.21 (0.114) | 0 (0.572) | 0.06 (0.244) | 0 (0.980) | 0.27 (0.115) | 0 (0.560) |
| both, $K=16$ | 1.00 (0.002) | 0 (0.487) | 0.99 (0.010) | 0 (1.046) | 1.00 (0.036) | 0 (0.525) |
| matched, $K=16$ | 1.00 (0.002) | 1.00 (0.002) | 1.00 (0.003) | 0 (1.723) | 1.00 (0.035) | 0.96 (0.043) |
| denoising | 1.00 (0.027) | 0.99 (0.034) | 0.97 (0.033) | 0.12 (0.287) | 1.00 (0.043) | 0.86 (0.058) |
| denoising with forward | 1.00 (0.026) | 1.00 (0.029) | 1.00 (0.025) | 0 (0.547) | 1.00 (0.040) | 0.84 (0.063) |

1. **One start destroys the relation.** Every branch moves towards the mean of the answers, at the same number of solves, also from a relation
   that was right.
2. **Forward keeps both branches at $K=16$**, not at 2 or 4. The number needed follows from the smallest basin.
3. **Reuse matters more than reverse.** On rows with every answer once, "both" is no better than forward. On 3:1 rows an input has the same target
   several times, and the rule without reuse then grades a right answer against the wrong one: 0 at $K=16$. Matching distinct answers one to one
   does not have this fault.
4. **A missing branch stays missing.** From one arc, forward drags the only branch away from its place. Matched leaves it right
   (upper branch kept at every input) and the lower one absent. Denoising built 12 % of it in 300 steps.
5. **A superfluous branch stays.** From *extra*, about one spurious answer per input is left after forward (0.94), matched (0.91) and denoising (1.01) alike.

## The weights

Share of the upper branch in the relation's own density on the slice (mean ± standard deviation over the seeds), network, start *learned*, 3:1 rows; the data's share is 0.75:

| before | forward, $K=16$ | matched | denoising | denoising with forward |
|---|---|---|---|---|
| 0.73 ± 0.04 | 0.69 ± 0.11 | 0.68 ± 0.28 | 0.80 ± 0.01 | 0.73 ± 0.05 |

The selection rules leave the weights without a gradient, and they drift, differently for each seed. The share of starts that end in the upper
branch stays at 0.50 for all of these: it measures the basins, not the probability. The mixture says nothing here. Its component weights are fixed, and
denoising alone had only reached 0.54.

## What follows for the library

Nothing was added. The forward rule is `implicit_roots`, the answer nearest the target, and `implicit_pullback` at it, all of which exist
([[implicit]] §5). `implicit_roots` cannot tell that a branch was missed, so a function of that name would promise more than it keeps.
For F15: train by denoising, and use forward or matched with many starts only as a refinement of the answers' places. For the mixture that
lowered the error from 0.023 to 0.003 (start *learned*); for the network it changed little (0.062 to 0.059 and 0.043). The weights must be checked, or
fitted again, afterwards.

## Not covered

One free coordinate and two answers of the same basin size. Problems with many answers (8×8 queens in the paper, where reverse raised the coverage from
87.5 to 97.9 %) are not tested, and neither are states carried over between steps, which the paper does (with $K=2$). One learning rate per learner was
used for the tables; others were tried only before an error in the script was corrected (the rules had shared one set of parameters), so they say
nothing. Denoising used no solves and 32 rows per step, so it is not matched in budget; it took about 1 s or less where the others took 14 to 54 s.
