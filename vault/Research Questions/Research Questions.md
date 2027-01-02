#overview #open-problem

> Open research questions that Lenticulum raises, each stated so that it can be worked on
> without reading the rest of the vault: the setting, the question, what is known, and what
> would count as an answer. Numbered `RQ-nnn`; the template is
> `vault/templates/Research Question Template.md`.

This is not the [[Problem Log]]. A problem (`LP-nnn`) is something in the code or the project that
needs a decision or an implementation. A research question is mathematics or statistics whose
answer nobody here knows, and which could be a thesis chapter, a paper, or a long afternoon.
The family notes keep their own ledgers of open points; the ones that are self-contained research
questions are lifted here and linked back:
[[Open Problems in Implicit Diffusion Learning]], [[Open Problems in Algebraic Implicit Learning]].

For small inputs with expected answers see [[Small Adversarial Cases for Relational Models]]. What the first experiments on composition found is in [[Composition Experiments]], and on errors of relations and of combined diffusion experts in [[Relation and Clock Experiments]]. Joint training against training on queries is compared in [[Training over Queries]]. What a joint fit says about a query at a point of continuous evidence is in [[Rare Evidence and Shrinking Neighbourhoods]].

A question gets an answer by a proof, a counterexample, or a measurement, recorded in its note
with its source; then its status changes and it stays listed.

| # | Question | Area | Status |
|---|---|---|---|
| [[RQ-001 One Potential, Every Polarity]] | When does one smoothed data density give isolated, regular answers for every query direction, including directions with more free coordinates than the data's codimension? | analysis, geometry of densities | open |
| [[RQ-002 Shift Deconvolution with Three or More Noise Draws]] | Does $\sum_j \gamma_j H(u + s_j) = \hat G(u)$ have a solution of polynomial size for $q \ge 3$ shifts? | analysis | bounded for a fixed smooth target (proved in Lean); open in terms of the $C^k$ norm of the forcing |
| [[RQ-003 When Local Gradients Are Exact]] | When do the gradient terms AutoBayes drops vanish, and how biased is local-gradient descent when they do not? | variational inference | open |
| [[RQ-004 Is the Bethe Criterion Consistent for Structure Learning]] | Does adding factors that lower the Bethe free energy recover the true graph? | statistics | no, for exact Gaussian fits scored with Bethe (the ranking is proved in Lean, the greedy step argued and run); open for integrated parameters |
| [[RQ-005 A Chain Rule for the Fisher Metric on Factor Graphs]] | Is there a local, message-based Fisher metric on loopy factor graphs? | information geometry | open |
| [[RQ-006 Gaussian Factor Graphs as Cellular Sheaves]] | What do sheaf Laplacians and cohomology say about loopy Gaussian belief propagation? | applied topology | open |
| [[RQ-007 Risk Scalarisations and Local Decomposition]] | For which risk measures (entropic risk, CVaR) of a factor graph's total energy is there a local, message-passing computation or bound? | variational inference, risk measures | open |
| [[RQ-008 Overlays, Mixtures and Tropical Limits]] | Which relations do overlays of simple factors represent, and how does a switching factor's tropical low-noise limit relate to the topology of a learned relation? | tropical geometry, topological data analysis, graphical models | open |
| [[RQ-009 Calibrated Samples from an Energy in Every Polarity]] | When can one learned scalar energy produce calibrated unconditional and conditional samples across every query polarity—including relative branch shares—and compose additively with other factors? | energy-based models, geometric measure theory, Monte Carlo | open |
| [[RQ-010 Composing Solver Guarantees]] | Which boundary summaries suffice to compose certified solvers? | numerical analysis, composition | open |
| [[RQ-011 Local Gradients After Graph Edits]] | How much of a frozen host must transmit derivatives when fitting one new factor? | implicit differentiation | open |
| [[RQ-012 Reusing Guarantees After Graph Edits]] | When do cached answers and convergence witnesses survive an edit? | incremental inference, sampling | open |
| [[RQ-013 Potential Games Under Wiring]] | When do locally compatible incentives admit a global weighted potential? | differentiable games, composition | open |
| [[RQ-014 From Relations to Statistical Games]] | Which relations admit compositional probabilistic lifts and inversions? | category theory, probability | open |
| [[RQ-015 Scalarisation Under Composition]] | When does reducing a vector cost preserve decisions across composition? | statistical games, convexity | open |
| [[RQ-016 Choosing Solvers for Owned Objectives]] | Which structural checks justify a solver and its stopping rule? | variational inequalities, games | open |
| [[RQ-017 Uniform Answers Under Composition]] | Which local error bounds yield a uniform rate for every requested fibre after wiring and projection? | approximation theory | open |
| [[RQ-018 Compatible Conditional Measures]] | When does a single learned joint law approximate conditional answer distributions uniformly across polarities? | conditional probability | open |
| [[RQ-019 Calibrating Local Diffusion Clocks]] | Which local messages recover a specified clean joint posterior when frozen factors use different noise schedules? | diffusion and inference | open |
| [[RQ-020 Order and Adaptivity of Diffusion Clocks]] | When can a scheduler select the next block from current uncertainty without biasing the requested law? | Markov kernels | open |
| [[RQ-021 Observable Stability with Latent Variables]] | Can a graph edit be certified safe for a specified readout without demanding a unique latent solution? | implicit differentiation | open |
| [[RQ-022 Certifying Critical Manifolds After Edits]] | Which local factor data certify that the current Hessian kernel consists exactly of observable-preserving symmetry directions after a graph edit? | local geometry and graph edits | open |
| [[RQ-023 Approximating Orbits with Finite Learners]] | Which finite learner families approximate a stable critical orbit with a quantitative cost bound and a verifiable guarantee of exact invariance? | approximation and symmetry | open |
| [[RQ-024 Gradients Across Symmetry Changes]] | When do readout gradients extend continuously as a symmetry changes or a critical orbit collapses? | implicit differentiation | open |
| [[RQ-025 Branch Complexity of Switching Quadratics]] | How many shared-curvature branches are needed for accurate energies and answers at a given noise level? | approximation theory | open |
| [[RQ-026 Learning and Updating Square-Root Factors]] | Which local representation and update strategy preserve the observable solution and its gradient most cheaply as rows and clamps change? | numerical linear algebra and learning | open |
| [[RQ-027 Curvature Certificates for Soft Switches]] | When can a small switch-space calculation safely replace a full inertia calculation along an inference trajectory? | differentiable inference | open |
| [[RQ-028 Learning Sparse Switching Graphs]] | Can local branch creation improve held-out conditional laws while keeping exact discrete inference within a prescribed budget? | model selection and generative inference | open |
| [[RQ-029 Confluence Under Switching]] | When does a relation assembled from individually confluent solving rules keep a unique answer once the rule becomes state-dependent, and what replaces the least-action principle where it fails? | rewriting systems, combinatorics, composition | open |
| [[RQ-030 Implicit in All Three Senses]] | Can one factor be implicit in senses (1), (2) and (3) at once, and does any pair of them force a relaxation? | implicit models, equilibrium models | open |
| [[RQ-031 Equivariance of Approximate Queries]] | When do approximate messages and adaptive stopping preserve equivariance across query directions and changes of stabilizer? | geometric inference | open |
