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
| 88 | (V45, at `b6356f0a3`) The notes and the module summary state the attainment for $0\le\delta\le m\le1$; at $m=0$ there is no conditional law | right; `cond_bound_attained` requires `0 < m`. Nothing wrong in the statements | $m>0$ in the three places |
| 89 | (V46, at `987f8da3a`) [[Universal Approximation for Implicit Diffusion Learners]] §3 says that the norms stay bounded, without fixed weights; an energy's weights shrink like $(\sigma^\ast/\alpha^\ast)^2$ | right: with constant target and equal weights $\lVert H\rVert\ge(\alpha^\ast/\sigma^\ast)^2$. The Lean statements are right and answer RQ-002 for a fixed target | that note, the status of RQ-002 |
| 90 | (V46) RQ-002 refers to a conjecture that the learner note no longer has, and `Status.md` calls the proof proposed | right | both places |
| 91 | (V47, at `70a64b587`) The summed costs do not bound the relative entropy of the normalised mixture once components were pruned, because `reduce_mixture` keeps the weights that are left | right: KL 1.614 against the cost 1.569 in an example, recomputed; dividing by the mass kept repairs it. The Lean statements are right, for the unnormalised measures | [[Mixture Belief]] |
| 92 | (V47) Row V48 leaves out the conditions of the docstring (forest, independent clusters) and calls one factor's message the best update of a marginal | right: $-\log8<-\log7$ on a loopy triangle | that row |
| 93 | (V47) The older summary in [[Mixture Belief]] says that the overall moments are preserved although components are dropped; V51 names F26, which does not use the formulas | right | both places |
| 94 | (V48, at `b6c5f6def`) The merged free energy can be below $-\log Z$ although the belief-propagation part is a forest, if a mean-field node touches two variables of one tree | right: $-4.094<-3.584$ for two binary variables, recomputed; in the library a Gaussian graph gives $2.579<2.758$. V52 has the condition; the docstring of `bethe_free_energy` left it unclear | [[L-SPEC-005 The Hybrid Free Energy]], the docstring; the test "no bound when a mean-field node touches two variables of one cluster" |
| 95 | (V48) The notes leave out hypotheses of the update: positive potential, densities, integrability at the updated belief | right, with an example in which the best law has infinite averages | L-SPEC-005, [[Formal Verification in Lean]] |
| 96 | (V48) The switching note calls the update of a marginal best without saying that it is the product of all messages at the variable | right | that note |
| 97 | (L33, at `05817d8e1`, merged with #80) "The gradient does not grow with the number of frozen factors" leaves out the zeros that are built for each frozen key | right; the gradients themselves are right | `gradient.md` |
| 98 | (L27, at `b2483c9b9`, merged with #81) The reference for the rounded rows has pinning rows, a derivative is $-0.505$, the error bound of the gradients holds for one of them only, the command needs `--project=bench` | right; none changes a conclusion | [[Composition Experiments]] §13 |
| 99 | (V52, at `3b486239b`) A fixed point alone does not make the frozen-belief gradient the derivative of the converged free energy: the beliefs have to vary differentiably with the parameters | right, with a mean-field switch whose lower solution has a cusp. The Lean statements are right and speak of fixed potentials | L-SPEC-005 §3, the docstring of `free_energy_gradient` |
| 100 | (V49, at `176546071`) "Proved in Lean" includes the remark that the common point's $y$ may lie $\delta$ outside the box, which the theorems do not have | right; the remark follows directly from the error bound. The statements are right | [[Relation and Clock Experiments]] §1 |
| 101 | (V51, at `dd31daec0`) The docstring of `norm_commutator_apply` calls the commutator's length the gap of the means, without the factor $pq$ | right; the note has it. The statements are right | the docstring |
| 102 | (V53, at `80a813ccf`) Part 2 of the proposition on feedback says "the exact reverse kernel", which is determined only up to null sets of each fixed step. A choice that looks at the sample can always hit such a set, and then the end has the wrong law | right, with two Gaussian coordinates as the example. The Lean statement asks for composition at every state, and V54 proves it for the kernel that draws the clean state first | [[Relation and Clock Experiments]] §8 names this kernel |
| 103 | (V53) The row V54 says more of `reverse_comp` than it proves, an integral identity | right | the row is gone with V54 |
| 104 | (V53) "Finitely many steps" is broader than the Lean statements, which fix the number | right for Lean; the proof in the note covers a random, bounded number | said below the proposition |
| 105 | (V56) L-SPEC-005 §3 leaves out that the converged beliefs must be continuous in the parameters: with two nondegenerate minima the lower one can jump | right; the Lean theorem and the summary below it have the condition | said in §3 |
| 106 | (V56) "The iteration ends at $m\approx0.371$" depends on the start: $-0.371$ or $0$ are possible | right | corrected |
| 107 | (V57) The docstring of `reduce_mixture` gives a bound that holds for the weights before renormalising; with the example of [[Mixture Belief]] 1.569 against a relative entropy of 1.614 | right; the note had it, the docstring not | docstring corrected |
| 108 | (V57) `prune = 0` with two weights of zero divides by zero | not reproduced as a failure: the cost of that pair is NaN and never chosen; weights $(1,0,0)$ give $(1,0)$, in one and two dimensions, Float32 and Float64 | none |
| 109 | (V57) The formula for the shift of the mean needs $0<r<1$ and finite means | right | said in the note |
| 110 | (V58) The docstring says that the energy grows like $\frac{\lambda^4a^4}{12T^3}x^4$, but the coefficient can be 0 | right; the theorem is a limit and holds there | docstring: $+\,o(x^4)$ |
| 111 | (V59) "Soft switches have the same limit, at every temperature": only the lower bound holds. For $\frac12z^2-\lvert z\rvert$ on $[-1,1]$ with $\lambda=T=1$ every soft switch has an error of at least 0.0949, two hard branches are exact | right, checked by hand; the theorem states the bound only | comment and [[Universal Approximation by Switching Quadratics]] §6 corrected, with the example |
| 112 | (V59) §6 does not say $\lambda>0$ | right | said |
| 113 | (V59) The proof of the count takes a minimum on $\bar U$, which exists only if $f$ is continuous | right for the note; Lean does without the minimum | continuity on $K$ said in §6 |
| 114 | (V59) `bestOffset` and `bestGap` are 0 on unbounded sets, by the convention for `sSup` | right; the hypotheses of `best_offsets` exclude it for the offsets | said in the comments |
| 115 | (V64) The table of proofs has a Lean theorem, `append_determined`, in the column for Julia and tests | right | `readout`, with its test |
| 116 | (V63) The table of proofs says that `log_evidence_adjoint` returns the gradients in rows, offsets and cost; it returns the first two | right | corrected |
| 117 | (V65) [[Why Learned Relations Do Not Collapse]] §2: the likelihood of a fixed data set is bounded below unless the fit is exact. Not so: a learned covariance collapses if the residuals lie in a proper subspace | right, by hand; the claim is older than V65 | corrected, with the example |
| 118 | (V65) Normalised factors do not make the graph normalised: two factors on one observed variable | right | condition added |
| 119 | (V65) The rule for scaling leaves out the offset | right; the Lean theorem has it | corrected |
| 120 | (V66) The fused belief needs $p(x,y)>0$, not only that each observation is possible | right | said |
| 121 | (V67, at `41119d471`) The degree $d^L$ is stated as a general lower bound and as a count of parameters; $y=x^2$ with $y=z^2$ gives $x^2=z^2$, of degree 2 | right, by hand; older than V67 | corrected by the author in `011e9a03b`, with `folded_squares` |
| 122 | (V67) The rank bound is one for composed linear maps, not for relations | right, by hand | corrected in `011e9a03b`, with `compose_top` |
| 123 | (V67) The comparison of root counts leaves out the field and the branches | right by the review | corrected in `011e9a03b` |
| 124 | (V67) The elimination ideal is mixed up with the ideal of the real projection | right by the review | corrected in `011e9a03b` |
| 125 | (V67) The summaries leave out "nonzero" | right | corrected in `011e9a03b` |
| 126 | (V68) [[Gaussian Belief]]: `combine` is called associative, but the flag `improper` can depend on the order if a precision is negative, and floating-point sums do | right by the code; older than V68 | said in the note |
| 127 | (V68) A flat direction needs $\eta\in\operatorname{range}\Lambda$ | right | said, with an example |
| 128 | (V68) "Not in Lean: precisions with a negative eigenvalue": `lintegral_site_ne_top_iff` covers them | right by the review | corrected |
| 129 | (V69) [[Deterministic Relaxation]] §3 calls every anchored root a proximal step; it can be a maximum of the objective | right, the second derivative $-0.08$ checked by hand; older than V69 | corrected, with the example |
| 130 | (V69) §2: the potential for fixed nodes leaves out the linear term of the control variate | right; Lean and `energy_network.jl` have it | corrected |
| 131 | (V69) §3: a trained denoiser need not be the score of a density | right | said |
| 132 | (V69) The test cited for $10^{-9}$ has the tolerance $10^{-8}$ | right by the review | corrected |
| 133 | (V70) [[RQ-008 Overlays, Mixtures and Tropical Limits]] item 1: convex overlays cannot represent a mixture. A log-concave mixture they can | right, by hand; older than V70 | corrected, with an example |
| 134 | (V70) Coefficients or covariances that depend on the outcome need not change the curvature, then the tropical form survives | right by the review | said |
| 135 | (V70) The collapse at $A=0$ needs $c=0$ too | right | said |
| 136 | (V70) With two equal terms the tropical hypersurface is the whole space | right | "for distinct terms" |
| 137 | (V71) The summary of `least_action` says that the counts of a legal order are the least that stabilise; that holds if the order stabilises | right | corrected in V75 |
| 138 | (V71, found by the orchestrator after the review) The second inequality of `steady_pair`, $m\le2t'$, is not needed. For $t\ne t'$ in $2,\dots,5$ and $m\le12$ exactly the 54 of 144 rules with $m\le t+1$ have one end and one count vector from every start with up to 7 chips per site | enumerated by a script outside the repository, not proved | done: `pair_confluent_iff` proves that $m\le t+1$ is exact for $t\ne t'$, both at least 2 |
| 139 | (V72) [[Composing Optimisers]] §3: the law for stacks needs the same fixed points in both directions; for SQUAREM only one holds, and for an arbitrary map its fallback can stop at a point that is not one | not checked by the orchestrator; older than V72 | corrected in V75, completed by the orchestrator |
| 140 | (V72) Heavy ball and mirror steps need a step that is not 0 | right | corrected in V75, completed by the orchestrator |
| 141 | (V72) §4: the real interval needs $\lvert\beta\rvert<1$, the claim on momentum $0\le\beta<1$; relaxation can slow or fail for complex modes | right, recomputed | corrected in V75 |
| 142 | (V72) §4.4: $r/(1-\rho)$ bounds the error only in a norm in which the map contracts by $\rho$ | right by the example | corrected in V75 |
| 143 | (V72) §4.1: `bench/bp_spectrum.jl` charges the residual schedule for the old scan of all tasks | not checked | note corrected; the script now calls the number an estimate for the scan |
| 144 | (V73) Row L8 and [[The Regulariser and the Loss]]: the threshold for an interior optimum of the evidence holds for a directly observed isotropic Gaussian mean, not for every normalised prior | right, by hand | corrected in V75 |
| 145 | (V73) §5: the hypergradient leaves out the response of the belief $b^\ast$, unless $F$ is already minimised over it | right, by hand | corrected in V75, completed by the orchestrator |
| 146 | (V73) §4: the envelope formula needs a differentiable value; a fit that is 0 almost surely leaves every weight optimal | right, by hand | corrected in V75, completed by the orchestrator |
| 147 | (V73) §3: condition (O) needs a step that is not 0, and says nothing on convergence | right by the review | corrected in V75, completed by the orchestrator |
| 148 | (V73) §2: with a hyperprior the joint gives MAP for $\lambda$, not type-II maximum likelihood | right by the review | corrected in V75, completed by the orchestrator |
| 149 | (V73) The comment of `hypergradient` promises a derivative in a neighbourhood; the theorem has it at the point | right by the review | corrected in V75 |
| 150 | (V74) [[Acausal Composition is a Hypergraph Category]] §4, §5: the obstruction from normalisation is proved for finite distributions, not for densities. Two equal centred Gaussians of variance $1/(4\pi)$ have a normalised product | right, by hand | corrected in V83: §4, §5 and the summary; `integral_gaussian_sq_eq_one_iff` in Lean |
| 151 | (V74) §4: a singular Gaussian potential is not a linear relation, and no finite canonical quadratic gives $x_1=x_2$ | right, by hand | corrected in V83: §4 names `ExtendedGaussian` for hard directions; `potential_eq_indicator_iff` in Lean |
| 152 | (V74) `SpiderRelations.lean` names a hypergraph category; functoriality and coherence of the tensor, and wirings as a functor, are not stated | right by the review; the table and the note say so | V83: the header of the module says what is not stated; `compose_tensor`, `tensor_wire`, `merge_assoc`, `merge_comm`, `unit_merge`, `copy_delete`, `snake'` added |
| 153 | (V74) §2: `combine` also works for categorical beliefs and potentials, and the spider at degree three has three legs | right, read in the code | corrected in V83, §2 and §7 |
| 154 | (V75) Six small gaps left in [[The Regulariser and the Loss]], [[Composing Optimisers]] and `bench/bp_spectrum.jl`; `pair_confluent_iff` agrees with 2,592 enumerated rules | right | corrected |
| 155 | (V76) [[Backward Signatures]] §3.3: convergence of the forward sweeps does not give convergence of the adjoint sweeps; $T(m,\theta)=\theta-m/(1+\lvert m\rvert)$ has $J=-1$ at its limit | right, by hand | corrected |
| 156 | (V76) A tree gives $J^n=0$ only without damping, and one sweep is enough only for a schedule that passes every message in order | right, by hand | corrected, also in the comment in Lean |
| 157 | (V76) The note calls the implicit graph adjoint a design and the replay undamped; the library has both, for the free energy and with damping | right, read in the code | corrected |
| 158 | (V77) [[RQ-013 Potential Games Under Wiring]]: the local condition does have a counterpart for scalar players, couplings of the same sign | right, by hand | corrected |
| 159 | (V77) For scalar players the cycle test is the classical one for symmetrisable matrices, Kolmogorov's criterion | right | said in the note |
| 160 | (V78) [[RQ-007 Risk Scalarisations and Local Decomposition]]: the determinant formula needs $I-\beta\Sigma^{1/2}M\Sigma^{1/2}$ positive definite; for $\Sigma=M=I_2$, $\beta=2$ the determinant is 1 and the moment infinite | right, by hand | corrected |
| 161 | (V78) The lower bound by the means needs integrable parts (a Cauchy variable and its negative) | right | corrected |
| 162 | (V78) Donsker–Varadhan: the supremum must leave out laws for which the objective is undefined | right | corrected |
| 163 | (V78) The bound on the CVaR is known through the entropic value at risk | right | cited |
| 164 | (V78) The CVaR could be $-\infty$ under the stated condition | withdrawn in the review itself | nothing to do |
| 165 | (V79) [[RQ-023 Approximating Orbits with Finite Learners]]: that a tilted minimiser points against the tilt holds for functions of the norm, not for every invariant energy; it can also be 0 | right, by hand | corrected, with the example |
| 166 | (V79) [[RQ-024 Gradients Across Symmetry Changes]]: dimension 0 is excluded, and two sentences on the pseudoinverse disagree | right | corrected |
| 167 | (V79) RQ-023: the tilt leaves one minimum, but not on the circle | right, by hand | corrected |
| 168 | (V80) [[Composing Stochastic Factors]] §2, §4: products of measurements add exact zeros "but not density"; shown is only that they have no circle of zeros, density in two dimensions is open | right | corrected |
| 169 | (V80) The heading of `product_not_circle` speaks of every graph of measurements; it holds for quadratics in $(1,z)$ | right | corrected |
| 170 | (V80) A rank-one outcome vanishes on a hyperplane only if $a\ne0$ | right, by hand | corrected in the note and in Lean |
| 171 | (V80) The spectral construction has no joint for all its queries together; one query has one | right, by hand | corrected |
| 172 | (V80) On orthogonal noisy lines the spectral measurement is not exact: slopes $\pm1$ instead of $\pm200/201$ | right, by hand | corrected |
| 173 | (V81) The comment of `klDiv_path_eq_zero_iff` gives the condition for divergence zero as the condition for equality in the bound of the end; two chains of independent bits have equality with other kernels | right, by hand | corrected |
| 174 | (V81) [[Composing Stochastic Factors]] §3: the neural reference was trained by the simple loss, not by the bound, and 0.009 is the importance-weighted score | right, read in the experiment's note | corrected |
| 175 | (V81) §2: fitting every step on its own needs separate parameters, and the start counts too | right | corrected |
| 176 | (V81) $\mathbb E\log q_0$ is the negative entropy, and the formula needs finite terms | right | corrected |
| 177 | (V81) §2, §3: "any limit is the objective's" ignores the bound of $2^L$ components; the gaps are fitted, not proved optima | right | corrected |
| 178 | (V82) [[Belief Algebra]] §2: the weights of a fused mixture are normalised again and need components with positive evidence; tempering needs a positive $p$ | right, read in Lean | corrected |
| 179 | (V82) The catalogue calls the logic factors and the switch not built, and the rows on Gaussians not proved; `TableFactor`, `SwitchingConstraintFactor` and `GaussianSites.lean` have them | right, read in the code (the switch found by the orchestrator) | corrected |
| 180 | (V82) The backward message of an addition is a correlation, not a deconvolution | right | corrected |
| 181 | (V83) [[Acausal Composition is a Hypergraph Category]] §4: `logpartition` of the result is not the discarded factor; the log partitions of the inputs have to be subtracted, and an improper belief has none | right, by hand | corrected |
| 182 | (V83) §7: `combine` does not refuse every contradiction (a Dirac against a potential or samples, two disjoint potentials) | right, read in the code | corrected; the behaviour is not changed |
| 183 | (V83) §4, §5: a singular precision is flat along its kernel only if $\eta$ has no part there; the bookkeeping begins at degree two, not three | right | corrected |

The review of V50 (at `268b16d7a`, the ancestral steps) found no defect; its own numerical check used 1,000 random paths against dense conditioning. The reviews of V54 (at `34ae62623`, reverse block noise for any law) and V55 (at `449b9475d`, appended factors and linear readouts) found none either.

Confirmed by the reviewer: the signs and definitions of V2, V14, V25 and the Gaussian elimination in V27 (12 small graphs, against a dense solve), and the graph on which no
damping helps; for V31 the bounds 493 and 3, and the counts 3, 6, 10, 13, 20.

Left for V28, all done since (V29 has since done Definition 29 and the link from a fixed point of `step` to `exact_of_fixed`; V30 the rest): Definition 29 as an operator on games; the two links between `step` and the statements of V26; existence and uniqueness of the exact mean as part of V27's
corollary is not stated either, but follows from the condition.
