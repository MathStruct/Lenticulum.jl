#problem

> **Status: closed (2026-12-24).** Astra 6.3 reviewed the definitions and theorem statements of PR 54 (V2, V4, V12–V14, V17, V19, V25–V27), not the proofs. It found no
> wrong theorem. It found an operator with the wrong name, a damping value that does not work, and claims in the notes that were stronger than the theorems. Every finding was
> checked again and was right; all are fixed. A recheck of the fixes found two sentences to correct (12, 13) and nothing in the Lean statements. All are answered, except the follow-ups listed at the end.
> A second review, of V28–V31 at `df792b139`, found no wrong theorem either, but one that was too narrow and one that said less than the note (14–20); all are fixed. A recheck at `51bb2ba41` found no error in the new Lean statements and led to 21–23.
> A third review, by Codex (`gpt-6.2-sol`), of V11, `run_margin`, V15, V16, V18, V24, V32, the first half of V33 and the two merges, at `8d6253da9`, found no wrong theorem; most findings are prose that claims more than the statement (24–35).
> A fourth review, by Codex (`gpt-6.2-sol`), of V3, V21–V23 and V33–V41 at `fa9a43af8` (definitions, statements and prose), found no wrong theorem either; the findings are again prose that claims more than the statement (40–55).
> A fifth review, by Codex, of the rest of V23 at `29c8bcfe3`, found no wrong theorem; one statement lacked the hypothesis that gives it its meaning, and five passages claimed too much (59–64). The recheck, with V39 reviewed at `6dff022bd`, again found no wrong theorem and led to 65–69.
> A sixth review, by Codex, of V8 at `86a3088fd`, found no wrong statement and led to 70–73; the recheck, with V42 at `fedf88f4b`, again found none and led to 74–77.
> A seventh review, by Codex, of V43 at `e1a402249`, found no wrong statement and led to 78–82.
> An eighth review, by Codex, of V44 at `cbe5dd93f`, found no wrong statement, confirmed the counterexample numerically and led to 83–87.
> Related: [[Backlog V Formal Verification]] (V28), [[RQ-003 When Local Gradients Are Exact]], [[Loopy Message Passing]].

> Sources: three comments on GitHub PR 54 by Daniel (2026-12-23, headed "Codex"; at `047e8a2af` for all but V27, at `8e9640550` for V27, the recheck at `76551329f`), and the comment of 2026-12-24 on V11 and the later work; AutoBayes,
> arXiv:2503.18608, Definitions 20 and 27–29, read again; scratch computations of the answering session. Code: `lean/Lenticulum/`.
>
> Bibliography: [[Bibliography#^stclere2025autobayes|St Clere Smithe & Perin 2025]]

| # | finding | right? | what was done |
|---|---|---|---|
| 1 | **V17:** `localGradient` was called AutoBayes' Definition 29, but it freezes each game's own inversion, which Definition 29 does not. Exact inversions make the frozen operator exact and not Definition 29: $-\tfrac38$ against $-0.272$ on a binary example | right; recomputed by differences | renamed to `frozenLocalGradient`; [[RQ-003 When Local Gradients Are Exact]] tells the two apart; the example is proved in Lean; four other notes corrected |
| 2 | **V26:** "damping $0.2$ is enough" is wrong for Mycelium's `damping` | right: radius $1.033$ at $0.2$, and the run diverges. The session had damped the whole round trip, while flooding damps the factor messages only | the note gives $0.5$, with the radii |
| 3 | **V19, V13:** second moments do not make the entropy finite; the summaries left that condition out | right | all three conditions stated in the Lean headers and in [[Formal Verification in Lean]] |
| 4 | **V4:** "not for data on a curve" is wrong as an exclusion: on the circle $\Phi$ is convex for smoothing above $1$ | right, by the Hessian | [[Implicit Diffusion Learners]] §4 corrected |
| 5 | **V26:** `precisions_converge` does not apply to `triples`, whose factors do not vanish at zero; `exact_of_fixed` does not take a fixed point of `step` | right | said in Lean and in the note, with the missing steps |
| 6 | **V13:** `freeEnergy_eq_kl` was a bare identity for any $Z_f$; the free energy is a **shifted** divergence; the converse of the closure lemma for several channels is false at single points | right | the identity is now `freeEnergy_eq_shift`, and `freeEnergy_eq_kl` has the hypotheses; the counterexample is in [[Switching Constraint Factors]] |
| 7 | **V12:** half log-odds, not log-odds; $J$ symmetric with a zero diagonal | right | said in Lean and in the note |
| 8 | **V27:** without priors an uninformative start can stay flat although the matrix condition holds; the practical guidance left the start out | right, by hand | example and restriction in the note, the guidance and V28 |
| 9 | **V27:** the convention for stored messages, the clause for zero rows in `Start`, "enters the range" | right: the run of one factor with unit priors stays at $-\tfrac12$ | convention in the Lean header; the remark on the uninformative start rewritten |
| 10 | **V27:** what a step reads, the pairs without a coupling, bounded gaps | right | said in Lean and in the note |
| 11 | **V27:** `StaysNonneg` concerns the quadratic part only; the damping example lacked its units and linear terms | right | wording changed; prior precisions, linear terms and radii given |
| 12 | (recheck of the fixes at `76551329f`) **V4:** the circle's Hessian lacked the node's weight $\lambda s^2$ | right, also by differences; the conclusion for $s > 1$ stands | [[Implicit Diffusion Learners]] §4 |
| 13 | (recheck) **V27:** "positive semidefinite with the same weights" does not say what one sweep needs: one vector $d$ that makes every factor diagonally dominant | right: in the reviewer's example the bound fails after one and two sweeps | condition and example in [[Loopy Message Passing]] |
| 14 | (V28–V31, at `df792b139`) **V29:** `exact_of_step_fixed` asks for equal functions; a fixed point of the Gaussian parameters gives equality up to a constant for each message, and sometimes no constants give more | right, by hand and by numbers | `exact_of_step_fixed_up_to_const`; `step_quad_of_fixed` and `isMean_of_fixed` for the parameters (`GaussianFixed.lean`); the example is in [[Loopy Message Passing]] |
| 15 | **V28, V30:** a schedule may skip the pairs without a coupling only if nothing is stored there | right: a stored value stays in the mean | said in the note and in the header of `ScheduledPropagation.lean` |
| 16 | **V28, V30:** `flat` has precision zero, but its physical linear term is the factor's own, so it is not flat | right; only its precisions are used | described as the comparison state in both files |
| 17 | **V30, V31:** the bounds certify the entry into the range; "the rate from step $n$ on" with free constants says nothing | right: a larger constant covers the first steps | note and Lean texts reworded; `mean_error_le`, `mean_error_le_of_margin` bound the error with an explicit rate; the gain test for vectors spelled out |
| 18 | **V29:** `IsMean` and `Dominant` cover nonsymmetric systems, where the solution is not a Gaussian mean | right, by the example | said in Lean and in the note |
| 19 | **V29:** "no weight makes the means bounded" holds for some starts, not all | right: with zero linear terms they stay zero | "for all starts" |
| 20 | **V29:** the exact posterior is stationary "only" with the prior added | right: a uniform prior adds a constant | [[RQ-003 When Local Gradients Are Exact]] |
| 21 | (recheck at `51bb2ba41`) **V29:** the general fixed-point theorem gives a stationary point of the joint, but was titled "exact means" | right: in the example on two variables with one factor the expectations are $-0.146$ and $-0.238$ (integrated again) | titles and texts of `MinSumFixed.lean` and `exact_of_fixed`; the note |
| 22 | (recheck) **V31:** the note's test and error bound need $j \ge 1$; $S$ uses the exact solution | right, by the example of one unary factor | said in the note and in Lean |
| 23 | (recheck) **V28, V30, V31:** the scalar header still called precision zero the uninformative start; the convergence statements do not return the entry into the range | right | reworded; `run_margin` is the entry for the actual run |
| 24 | (V11 and the later work, at `8d6253da9`) **V24:** the surrogate gradient was called "the gradient of a more smoothed problem"; it need not be a gradient | right: the reviewer's field $(\theta_2, \theta_1/2)$ has curl $-\tfrac12$ (recomputed) | [[Backpropagation through Implicit Inference]] §9, [[proxdm]] §8 and a comment in its example |
| 25 | **V18:** the unit laws were written in the wrong direction | right: `back` must undo `fwd` at every latent value | [[Scalar and Multivariate Energy]] §4 and the Lean header; $\cong$ is now said to have a direction |
| 26 | **V18:** the loss of games side by side needs integrable energies | right, `loss_tensor` | said in the note |
| 27 | **V33:** `messageJacobian` is the linearised sweep only at messages that induce the beliefs | right: in the reviewer's example the operator has the eigenvalue 1, the sweep only 0 (recomputed) | said in the note, with the example, in Lean and in [[Formal Verification in Lean]] |
| 28 | **V11:** with zeros in the potentials the variable beliefs have to be positive, and no potential 0 throughout | right, by the potential $(1, 0)$ on one variable | [[Bethe Free Energy]], the Lean header, the table |
| 29 | **V32:** the family of fixed points is differentiable at the base parameter, not shown to be near it | right | the note, Lean and the table |
| 30 | **V18:** `Game.idComp` needs `MeasurableSingletonClass Y` | right | said in the note, in Lean and in the table |
| 31 | **V16:** "not the negative log-prior" should be "in general not" | right: for a Gaussian prior the penalty is $\sigma^2$ times the negative log-density of the signal, up to a constant (the factor was missing at first, 36) | Lean header and table |
| 32 | **V33:** an eigenvalue below $-1$ does not exclude the eigenvalue 1; "uniform beliefs" are uniform for single variables | right: two copies of the example, with $\tanh J = \tfrac34$ and $\tfrac12$, have both (recomputed) | [[Bethe Free Energy]] |
| 33 | **V11:** `IsFixedPoint` holds vacuously for a zero factor with an empty scope | right; the theorems exclude it | remark at the definition |
| 34 | **V30:** "every order" means every order that renews each message within $N$ steps | right, `hU` of `run_margin` | [[Loopy Message Passing]] |
| 35 | Project notes: V23 still called V22 "a row on `dev`"; the `Status.md` row of the `Lenticulum.jl-i45` worktree is out of date | right for V23; the worktree is on Daniel's computer and could not be looked at | V23 corrected; the worktree row corrected with 36–39 |
| 36 | (recheck of the answers, at `d6177a15b`) **V16:** the new sentence on a Gaussian prior left out the factor $\sigma^2$ | right: for the prior $N(0, 1)$ and signal $\alpha y$ the penalty is $\sigma^2u^2/(2\alpha^2)$ up to a constant (computed for four pairs of $\alpha$, $\sigma$) | Lean header; 31 above |
| 37 | (recheck) **V24:** the example is the parameter surrogate $B^\top\lambda_b$, but the sentence before names $\lambda_b$, of the opposite sign here; the descent direction is the negative surrogate | right: $B = -I$, and `inner_surrogate_pos` is about $B^\top\lambda_b$ | [[Backpropagation through Implicit Inference]] §9 |
| 38 | (recheck) **V30:** "within any $N$ steps" is ambiguous | right: `hU` has one $N$ for the whole run | [[Loopy Message Passing]] |
| 39 | (recheck) [[Backlog Done 2026-12]]: V33 called the operator the sweep at any locally consistent beliefs; V32 left out the positive variable beliefs of 28 | right | both entries |
| 40 | (V3, V21–V23, V33–V41, at `fa9a43af8`) **V3:** the displayed potential can be infinite under the new condition; Lean's is relative to its value at $z = 0$ | right, by the reviewer's example: the weight is $1/t$ | [[Implicit Diffusion Learners]] §3 |
| 41 | **V23:** the weights also have to be nonnegative; the free energy needs a density, second moments and an integrable log-density ratio | right: weights $2, -1$, scales $2, 1$ and data at 0 give $e^{z^2/4}$ | [[The Implicit Diffusion Factor as a Statistical Game]] §6, the Lean header, the table |
| 42 | **V33:** "no fixed point at all" should be "no positive one" | right: $(0, 1)$ on every message is one | [[Bethe Free Energy]], the Lean header, the table |
| 43 | **V21:** where the derivatives are evaluated: the learner's at its own answer, the target's at the target's; $\mu \sim \kappa$ is wrong as an asymptotic statement | right, by $y + xy$ and $y + xy - a$; $\mu/\kappa \to 2$ | [[Universal Approximation for Implicit Diffusion Learners]] §5, Lean, the table |
| 44 | **V34:** two older rows of the table were out of date; `Game.whiskerRight` needs a measurability; the coherence laws are about lenses and compare the maps `fwd` | right | the table, [[Scalar and Multivariate Energy]] §4, the Lean header |
| 45 | **V36:** the conditions on $A$ differ between the count, the nullity and definiteness | right: for $A = 0$, $U = W = 0$, $H = 0$ and $S = 1$ | the Lean header, the table, [[Backlog Done 2026-12]] |
| 46 | **V22:** $M_i \succeq 0$ for the kernel and $m > 0$ for the minimum were left out; `metricStep_contracts` also holds for $m \le 0$, where nothing contracts | right | Lean, the table, [[Backlog Done 2026-12]] |
| 47 | **V41:** the same for `projectedStep_contracts`, and the range of $\eta$ for the rotation | right: $g = \mathrm{id}$, $\eta = 3$ doubles distances | Lean, the table |
| 48 | **V36:** the certificate is about the symmetric part of the computed $S$; `softPair_zero_le` needs $\lambda \ge 0$; the bound for one switch is `negCount_downdate_le` | right | Lean, the table |
| 49 | **V22:** `exists_fixedPoint` needs a nonempty set, `exists_witness_iff` needs $K \ge 0$; the note's factor is 1 minus the largest $m$ | right | Lean, the table, [[Backlog Done 2026-12]] |
| 50 | **V35:** the worst fibre error of the thickened example is not one | right: $1 + r$ at $x = r/2$ | [[Uniform Approximation of Compact Relations]] §3 |
| 51 | **V37:** `exists_softSwitch` is for a finite-dimensional inner-product space | right | the table |
| 52 | **V40:** `port_message` is a precision and an information only for $V > 0$; `reverse_comp` is a cancellation, not a statement on kernels | right | Lean, the table |
| 53 | **V41:** `exists_affine` is for the whole space | right; `map_mean_of_pairs` is the statement on a convex set | [[RQ-015 Scalarisation Under Composition]], the table |
| 54 | **V23:** the header names a theorem that does not exist | right: it is the second part of `averagedGame_loss` | the Lean header |
| 55 | **V34:** `back_ae_unique` needs `MeasurableEq c.Latent` | right | the Lean header, [[Scalar and Multivariate Energy]] §4 |
| 56 | (recheck of 40, at `19740102b`) In the example $\Phi(z) = \Phi(0) = \infty$, so their difference is undefined; the theorem itself was not qualified | right: the integral of the difference is $z^2/2$ | [[Implicit Diffusion Learners]] §3: $\Phi_0$ is defined by that integral, the theorem names the condition |
| 57 | (recheck of 49) The eigenvalue is the largest $m$ that the bound $M$ certifies, not the largest for the Hessian | right: $L = 1$, $M = \tfrac12$, $\nabla^2E = 1$ allows $m = 1$ | the header of `CurvatureWiring.lean`; the note was right |
| 58 | (recheck of 45) "Equal inertia" claims equal positive counts too | right: $A = I_2$, $U = 0$ and one switch coordinate give 2 and 1 | the table, two docstrings of `SwitchInertia.lean` |
| 59 | (V23, the rest, at `29c8bcfe3`) `hardGame_loss` does not say that $p$ is the density of the model $J$ | right, by the reviewer's example on two binary variables | new corollary `hardGame_loss_of_density` with that hypothesis; the docstrings of `hardGame` and `hardGame_loss` |
| 60 | "Largest" has to be strictly largest, and "too narrow" is about precision, not marginal variance | right: a constant Hessian; the statement compares $v^\top\Sigma^{-1}v$ | the header and docstring of `precision_lt_of_curvature_lt`, the table, [[The Implicit Diffusion Factor as a Statistical Game]] §6 |
| 61 | "Its start, not its limit" and "the best Gaussian" are not proved | right: with a constant Hessian Laplace is the limit; for data at $\pm4$ and scale 1 the stationary Gaussian at 0 has a loss larger by 1.18 than $\mathcal N(4, 1)$ (computed again) | [[The Implicit Diffusion Factor as a Statistical Game]] §6, the header and docstrings of `GaussianStationary.lean`, the table |
| 62 | Conditions for hard inputs missing in the header and the table: integrable slices, an inversion with a density and integrable logarithms; "no atoms" is for the learner with a free coordinate | right | the header of `HardInputs.lean`, the table, [[The Implicit Diffusion Factor as a Statistical Game]] §6 |
| 63 | $W \ne 0$ missing for nodes whose noise does not cancel; "all of the above" also needs nonnegative weights with sum at least 1 | right: $c = (1, -1)$ with equal scales has $W = 0$ | the header of `NodeTilt.lean`, [[The Implicit Diffusion Factor as a Statistical Game]] §6 |
| 64 | `gaussianLoss` is the loss only for $\det A \ne 0$ and an integrable energy | right: `Real.log 0 = 0` | its docstring |
| 65 | (recheck of 62, at `6dff022bd`) The header of `HardInputs.lean` does not name the second moments of the inversion, nor the density and the integrable log-density for the free energy | right: a Cauchy inversion has no second moment | that header |
| 66 | (V39, at `6dff022bd`) $\delta > 0$ missing for the persistence of minimum orbits | right: with $\delta = 0$ the energy $(h - e^x)^2/2$ on $[0, 1]$ has no such polynomial; the Lean statement has the hypothesis | the docstring of `exists_polynomial_persistent_minima`, [[Universal Approximation Modulo Latent Symmetries]] §4 |
| 67 | The table row on §3–§4 leaves out hypotheses: nonempty sets of answers that vary continuously; critical orbits and the spanning condition | right; without continuity $F(0) = \{0\}$, $F(x) = \{1\}$ for $x > 0$ is a counterexample | [[Formal Verification in Lean]] |
| 68 | "Averaging preserves degree" (older than V39) | right: it does not raise it, but can lower it | [[Universal Approximation Modulo Latent Symmetries]] §2 |
| 69 | The older table row on §1–§4 says that derivatives and polynomials are not treated | right: out of date since V39 | it points to the new rows |
| 70 | (V8, at `86a3088fd`) Theorem 4 says "of some level $t^\ast$" where the proof and Lean need a node level | right, though the conclusion holds without it when all $\alpha_k > 0$ | [[Universal Approximation for Implicit Diffusion Learners]] §4, with a remark, since proved in Lean (V42) |
| 71 | The table rows on §5 leave out that every branch is $C^2$ on the whole space, that the window's radius is larger than the values, and $R > 1$ for the circle | right | [[Formal Verification in Lean]] |
| 72 | The constant $\sum_k c_k\lvert\alpha_k\rvert(1 + \lvert\alpha_k\rvert)$ of the remark is for energies only | right: for fields the factor $\lvert\alpha_k\rvert$ is missing | [[Universal Approximation for Implicit Diffusion Learners]] §4 |
| 73 | The docstring of `PinkusDensity` reads as true in every normed space | right: false on $\ell^2$ for $m = 2$ | that docstring |
| 74 | (recheck of 72, at `fedf88f4b`) The tolerance $\beta/\sqrt n$ per coordinate is undefined for $n = 0$ | right, a trivial case | $n \ge 1$ said in the proof |
| 75 | (V42, at `fedf88f4b`) The table gives the energy condition $\sum_k c_k\alpha_k^j \ne 0$ for fields too | right: with $\alpha = (1, -2)$, $c = (1, 1)$, $w = (2, 1)$ only the field's sum vanishes, at $j = 1$ | [[Formal Verification in Lean]] |
| 76 | (V42) The header of `PolynomialRealisation.lean` says that exact realisation needs a separated level | right: $\Psi = z^2$, $c = (1, 1)$, $\alpha = (1, 1/2)$ is realised by $\tfrac45u^2$ without one | that header: the proof uses such a level |
| 77 | (V42) Positive weights and $\alpha_k > 0$ suffice only with at least one node | right | the note, the table and the header |
| 78 | (V43, at `e1a402249`) The header of `MorseBott.lean` leaves out the condition $L\,d(h, M) \le \mu$ | right: $E = x^2/2 - x^3/6$, $M = \{0\}$, $\mu = L = 1$, $R = 2$ has zero residual at distance 2 | that header; the theorem and the note have the condition |
| 79 | (V43) $H = Dr^\top Dr$ at zero residual needs regularity of $r$ | right: $r = x + x^2\sin(1/x)$ has $r'(0) = 1$, and $r^2/2$ has no second derivative at 0 | $C^1$ near the point in [[Morse-Bott Critical Manifolds]] §4; the docstring and the table say what Lean differentiates |
| 80 | (V43) The docstrings of the normal form leave out the class of the slice chart, $M \cap W$, and that `exists_smooth_chart` needs a neighbourhood | right | those docstrings, the table |
| 81 | (V43) The note gives the readout estimate hypotheses that it does not use | right: it needs only $M$ compact and nonempty | the note, §3 |
| 82 | (V43) The backlog still lists the Morse–Bott lemma as not a row yet | right | [[Backlog V Formal Verification]] |
| 83 | (V44, at `cbe5dd93f`) The status of RQ-004 and the index attribute the answer for the greedy search and for either way of fitting to Lean; Lean compares two exact fits, and matched beliefs at given moments | right | RQ-004, the index; the greedy search was run (`bench/bethe_ranking.jl`) |
| 84 | (V44) A right ranking does not need a gap larger than the error of the Bethe partition | right: at $t=-0.01$ the error is $-0.0025$, the gap $0.000028$, and the triangle wins | RQ-004, last section |
| 85 | (V44) Ties are left out: at $S=I$ all graphs score alike | right | RQ-004 and the docstring of `matched_score_lt` |
| 86 | (V44) [[Bethe Free Energy]] says that the structure searches must keep the data clamped, but the score uses the free energy with nothing clamped, plus the energy of the data | right | that note |
| 87 | (V44) RQ-004 still calls the question unknown, two references are stale, and the simulation has no script | right; the reviewer's and the local session's own runs give the same picture | those places; `bench/bethe_ranking.jl` |

Confirmed by the reviewer: the signs and definitions of V2, V14, V25 and the Gaussian elimination in V27 (12 small graphs, against a dense solve), and the graph on which no
damping helps; for V31 the bounds 493 and 3, and the counts 3, 6, 10, 13, 20.

Left for V28, all done since (V29 has since done Definition 29 and the link from a fixed point of `step` to `exact_of_fixed`; V30 the rest): Definition 29 as an operator on games; the two links between `step` and the statements of V26; existence and uniqueness of the exact mean as part of V27's
corollary is not stated either, but follows from the condition.
