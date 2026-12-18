#open-problem

> **Status: open (2026-10-24).** Area: analysis, difference equations · Prerequisites: Fourier analysis on $\mathbb R^n$, $C^k$ norms · Related: [[Universal Approximation for Implicit Diffusion Learners]] §3, [[Implicit Diffusion Learners]].
>
> Sources: original to this vault (from [[Universal Approximation for Implicit Diffusion Learners]] §3).

## Question

Given a smooth function $\hat G$ on a compact set $K \subset \mathbb R^n$, shifts
$s_1, \dots, s_q \in \mathbb R^n$ and positive weights $\gamma_1, \dots, \gamma_q$, find a smooth $H$ with

$$
\sum_{j=1}^q \gamma_j\, H(u + s_j) = \hat G(u) \qquad (u \in K).
$$

The identity reads $H$ only on the translates $K_s = \bigcup_j (K + s_j)$, so $H$ is asked for on a
neighbourhood of $K_s$, and the norm to control is the one there: how large must $\lVert H \rVert_{C^k(K_s)}$ be? With two antithetic shifts ($q = 2$, $s_{1,2} = \pm s$)
the solution is an alternating series whose norm grows at most linearly in the number of steps
$\operatorname{diam}(\operatorname{supp}\hat G)/|s|$, with $\hat G$ extended to $\mathbb R^n$ by a cutoff. For $q \ge 3$ the slab recurrence
used in the vault only gives an exponential bound $O(a^{L/d})$, with amplification
$a = \sum_{j\ne1}\gamma_j/\gamma_1$ per slab of width $d$ ($a = q - 1$ for equal weights) and $L$ the width the
recurrence crosses (the note, §3). **Is there always a solution with
polynomial growth as the shifts shrink, and if not, for which shift configurations?**

## Setting

The equation arises when the training field of an implicit diffusion learner is evaluated at
a finite set of noise draws $\varepsilon_j$ at one noise level: the shifts are
$s_j = \sigma^\ast \varepsilon_j$ (up to scaling), and $H$ is the potential the learner must represent
to reproduce a target relation exactly ([[Universal Approximation for Implicit Diffusion Learners]] §3).
Fix $q \ge 3$, shift differences of size $\max_{i,j}|s_i - s_j| \asymp \sigma^\ast$, and ask for $H \in C^k$ on a neighbourhood of $K_s$
with the equation holding on $K$, its size measured by $\lVert H\rVert_{C^k(K_s)}$. Independent draws from a law
with a density (Gaussian draws) are almost surely not commensurate (not all integer multiples of one
vector), so the examples below do not settle the question. Structured draws can be: an antithetic
pair with the zero draw, $(-\varepsilon, 0, \varepsilon)$, is commensurate for every $\varepsilon$.

## What is known

- $q = 2$: explicit alternating solution, linear growth (the note, §3).
- $q \ge 3$, equal weights: the slab recurrence has amplification factor $q - 1$ per slab of width
  $\asymp \sigma^\ast$, giving the exponential bound; whether it is attained is **open** (the note marks
  this as a conjecture).
- **Commensurate shifts, equal weights: the exponential bound is crude.** Divide by the common
  weight $\gamma$, so the weights are $1$ and the forcing is $\hat G/\gamma$ (written $\hat G$ below; every bound
  carries the factor $1/\gamma$, and is uniform in $\sigma^\ast$ only if $\hat G/\gamma$ is bounded in $C^k$ uniformly). Write $T$ for the
  translation $(TH)(u) = H(u + s)$, an isometry of bounded $C^k(\mathbb R^n)$, and extend $\hat G$ to
  $\mathbb R^n$ with compact support (a cutoff that is $1$ on $K$).
  - Shifts $0, s, 2s$: the equation is $(1 + T + T^2)H = \hat G$, and $(1 - T^{-1})(1 + T^{-1} + T^{-2}) = 1 - T^{-3}$
    gives the solution vanishing below the support (the slab solution of the note's Lemma 2)
    $H = T^{-2}\sum_{i\ge0}(T^{-3i} - T^{-3i-1})\hat G$, with coefficients repeating $(1, -1, 0)$. At each
    point only the terms whose translate meets the support are nonzero, so
    $\lVert H\rVert_{C^k} \le (2\operatorname{diam}(\operatorname{supp}\hat G)/(3|s|) + 2)\,\lVert\hat G\rVert_{C^k}$: linear growth in place of $2^{\operatorname{diam}/d}$.
  - Shifts $0, s, 3s$: the polynomial $P(z) = 1 + z + z^3$ has one real root $r \in (-1, 0)$ ($P' > 0$ on
    $\mathbb R$, $P(-1) = -1$, $P(0) = 1$), and its complex pair $w, \bar w$ has $\lvert w\rvert^2 = -1/r > 1$ (the product
    of the roots is $-1$). No root lies on the unit circle, so $1/P$ has a Laurent series
    $\sum_{i\in\mathbb Z} a_i z^i$ on an annulus around it with geometrically decaying real coefficients, and
    $H = \sum_i a_i T^i\hat G$ solves the equation on all of $\mathbb R^n$ with
    $\lVert H\rVert_{C^k(\mathbb R^n)} \le A\,\lVert\hat G\rVert_{C^k(\mathbb R^n)}$, $A = \sum_i \lvert a_i\rvert$ independent of $s$: no growth at all as
    $\sigma^\ast \to 0$. This $H$ is two-sided and need not be compactly supported (it is, when
    $\hat G = (1 + T + T^3)h$ for a compactly supported $h$); it needs the forcing on all of $\mathbb R^n$,
    bounded in $C^k$. The slab solution of the same equation (one-sided, a power series in $T^{-1}$)
    has coefficients growing like $\lvert w\rvert^{i}$, since the roots of $1 + x^2 + x^3$ are $1/r$, $1/w$, $1/\bar w$.
  The same argument gives a bounded two-sided inverse for any commensurate configuration
  $s_j = n_j s$ whose Laurent polynomial $\sum_j \gamma_j z^{n_j}$ has no root on the unit circle.
  Checked numerically for both examples (residual at rounding level, $s = 0.1$ and $0.01$, a
  scratch script of 2026-12-18, not in the repository).
- If only approximation is needed, the unshifted rescaling $H = (\sum_j \gamma_j)^{-1}\hat G$ has
  error $o(1)$ in $C^2(K)$ as $\sigma^\ast \to 0$ (uniform continuity of $D^2\hat G$), which suffices for the
  universal approximation theorem as stated; $O(\sigma^\ast)$ for $\hat G \in C^3$, and $O((\sigma^\ast)^2)$ only for
  centred shifts ($\sum_j \gamma_j s_j = 0$) and $\hat G \in C^4$ (the note, §3). Exact solvability is a separate
  question.

## What would count as an answer

A construction of $H$ with polynomial norm growth for generic shifts; or a lower bound showing
exponential growth is unavoidable for some configuration (e.g. via the symbol
$\sum_j \gamma_j e^{i\langle \xi, s_j\rangle}$ having zeros near the real axis).

## Why it matters here

It tells whether exact recovery of a relation by a finite-noise-draw training field is
well-conditioned, which bears on how many noise draws per level are worth using.

## Leads

The Fourier symbol $m(\xi) = \sum_j \gamma_j e^{i\langle\xi, s_j\rangle}$: division by $m$ is
well-conditioned where $|m|$ is bounded below; the question is about its zeros and the
localisation to $K$. The two examples above caution against reading it as a small-divisor problem
alone: for shifts $0, s, 3s$ the symbol is bounded away from zero and the global inverse is
bounded, while for $0, s, 2s$ the symbol vanishes on the real axis ($\xi s = 2\pi/3$) and yet the
one-sided solution grows only linearly on a compact set. A finite-window estimate can differ
from a global inverse estimate. Mean-periodic functions and convolution equations (Schwartz) are the
classical setting.
