#problem

> **Status: open (2026-12-07).** Triage of the medium and low findings of Gemini 4 Neon's review of
> `667211be5` (documents 01–06; the critical and high findings are in
> [[LP-113 Findings of the Gemini Neon review of 2026-12-04|LP-113]]). Three Codex runs probed every
> finding at `fc7799793`, one per group of documents, split into 256 items. Of these, 157 were reproduced
> by a probe, 77 confirmed by reading, 14 not reproduced, 5 not a defect, 1 already fixed (by Q30) and 2
> not probed. Nearly every right item is a small fix, and most are not wrong answers: types widened to
> Float64, host arrays meeting device arrays, inputs not checked, AD backends that fail with an error.
> The findings that return a **wrong value without an error** are listed apart below. The worst is LT-M10:
> batched replicas that differ in a fixed output coefficient all get the first replica's message.
> Fixes go to Q39–Q46, one row per package group, as LP-113's went to Q29–Q33.
> Related: [[Backlog Q Quality and Engineering]] (Q35, Q39–Q47).

> Sources: Gemini 4 Neon, `../Lenticulum.jl-Review-Gemini-4-Neon-2026-12-04/` (documents 01–06);
> Codex (`gpt-6.2-sol`, medium effort) in `../Lenticulum.jl-codex` (branch `codex/q35-triage` at
> `fc7799793`, no tracked file changed). Briefs, answers and probes are in
> `../Lenticulum.jl-Review-2026-12-06/q35/` (`brief-*.md`; `A/`, `B/`, `C/`, each with `ANSWER.md` and the
> probe scripts and outputs). code: the files named in each answer

## How far the evidence goes

The verdicts rest on Codex's probes and readings, one probe script per package and group. The session
read every summary line and the sections of the wrong-value findings. It reran three probe files at
`fc7799793`: `B/replicas.jl`, `A/learning.jl` and `C/il.jl` (outputs `rerun-*.out` in the review folder).
All three gave the outputs Codex recorded (LT-M10 in full; the other two files line for line).
For LT-M10 the session also checked that the input is reachable from a graph: a plate template is called
once per replica (`plate!`, `lib/Mycelium.jl/src/plates.jl`), so replicas can differ in `output_coeff` while
sharing parameters. `_group_plan` then batches them, because the rule, the layout and the parameters agree.
Device claims were probed with JLArrays (`allowscalar(false)`), not CUDA. The Reactant runtime part of
VD-M4 was not probed, because Reactant is not in the local environments. Each right finding still gets its
failing test when its row is implemented, and a finding whose test cannot be made to fail is recorded
there as not reproduced.

## Wrong values without an error

| finding | what comes back | row |
|---|---|---|
| LT-M10a–c | `LinearConstraintFactor` batch (shared, fallback, block, frozen beliefs): means (−2, −2) where the replicas' own messages give (−2, −1) | Q39 |
| LT-M10b | `SwitchingConstraintFactor` block: log odds −40, −40 where the replicas give −40, −100 | Q39 |
| IS-M2 | trust region: a NaN Hessian action stores the radius NaN; a NaN trial merit spins to `maxiters`; Steihaug CG continues through NaN curvature | Q40 |
| IS-M3 | a nested-dual refinement drops the inner `:nonfinite` report | Q40 |
| IS-L1, IS-L3 | a failed singular factorisation returns `u0` where `zeros` is documented; near the boundary the step loses about 72 % relative accuracy | Q40 |
| LC-M1, LC-M2 | a rank-changing tangent is accepted (Float32); negative identities pass `SquaredNorm`'s check for ComplexF64, `Rational` and device duals | Q40 |
| LC-M5 | the device dense inverse drops the lower triangle of a nonsymmetric matrix (whether one can reach it is to be checked) | Q40 |
| ML-M1, ML-M3, ML-M4, ML-M5, ML-M6 | `reset!` keeps the residual memory; negative precision accepted with `improper = false`; a `PointBlock` of the wrong size accepted; `can_damp` true for mismatched axes; an empty graph returns a nonexistent tree root | Q41 |
| ML-M10, ML-M15, ML-L10 | one recorded sample advances the factor state twice and records energy 10 against a total of 11; EM's E-steps all see the initial factor state; incremental and full Gibbs initialisation differ for a repeatable factor | Q41 |
| LT-M1, LT-M2, LT-M3a, LT-M4a, LT-M8b | the backward EP iteration combines `nothing`; Float32 binary probit at $a \approx -5000$ gives a positive Hessian of order $10^6$; a downhill step accepted at the backtracking floor; the default Float32 Hessian of a curvature −1 quadratic is +0.334; `diag(−1, 2)` accepted as flat in its negative direction | Q42 |
| LT-M13, LT-L3, LT-L4, LT-L5 | a singleton switching factor throws in overlap construction; a finite prior covariance overflows in the normalisation; device and CPU M-steps differ for an asymmetric block; an antisymmetric dual tangent moves a symmetric projection | Q42 |
| VD-M5, VD-M8, VD-M13, VD-L7, VD-L10 | adjacent Float32 levels lose 10.6 % of the transition SD; the scalar trust region and the batched solve return the input; repeated negative eigenvalues give nonfinite partials; all-negative precisions get a zero gradient; invalid log weights give NaN ESS and duplicate particle 1 | Q43 |
| IL-M3, IL-M5, IL-M7 | a stateful exact discrete endpoint gives energy 0.5 where 0 is right; a rejectable GMRES correction overwrites a finite iterate with `Inf`; the finite-difference increment carries a derivative | Q44 |
| AF-M3, AF-M5, AF-M7 | two factors and one belief give one energy (`map` truncates); the homotopy keeps an ill-conditioned branch; an improper target cavity is called observed | Q44 |
| ADV-M1, ADV-M2 | a shared `Xoshiro` drawn from four threads gave 10,917 distinct draws of 32,768; the `NoiseSource` message ignores its target | Q44 |

## Every item

### Group A: ImplicitSolvers, LenticulumCore, Mycelium, MyceliumLearning (document 01, 02)

| finding | verdict | evidence (Codex's probe, `A/`) | row |
|---|---|---|---|
| IS-M1 | reproduced | Dual matrix and UniformScaling preconditioners both throw Float64 conversion MethodError. | Q40 |
| IS-M2 norms | right (reading) | Trial norm bypasses the documented residual_norms callback. | Q40 |
| IS-M2 merit | reproduced | The same NaN-merit trial repeats three times and exhausts maxiters. | Q40 |
| IS-M2 step/radius update | reproduced | A NaN Hessian action produces step [NaN] and stores radius [NaN]. | Q40 |
| IS-M2 radius validation | right (reading) | The constructor forwards radius without a finite-positive check. | Q40 |
| IS-M2 CG curvature | reproduced | Steihaug CG continues through NaN curvature and returns [NaN]. | Q40 |
| IS-M3 | reproduced | With equal nfe the nested refinement drops an inner nonfinite report. | Q40 |
| IS-M4 | reproduced | First InPlace callback receives a Float32 iterate with a Float64 output buffer. | Q40 |
| IS-L1 | reproduced | Failed singular factorization returns u0 instead of the documented zeros. | Q40 |
| IS-L2 | reproduced | Complex identity input throws from an ordering comparison in the step calculation. | Q40 |
| IS-L3 | reproduced | Boundary intersection loses about 72% relative accuracy in a near-boundary case. | Q40 |
| IS-L4 iteration guard | not a defect | Krylov documents and enforces the passed maximum iteration count. | — |
| IS-L4 residual guard | right (reading) | The retry target trusts the backend's last reported residual. | Q40 |
| IS-L5 | not reproduced | The closure captures Type{Float64} and infers Vector{Float64}. | — |
| LC-M1 | reproduced | A unit rank-changing tangent is accepted with a Float32 primal spectrum of 5000. | Q40 |
| LC-M2 complex/rational | reproduced | Dense negative identities pass validation for ComplexF64 and Rational{Int}. | Q40 |
| LC-M2 Float32 Gram | reproduced | The PSD check rejects a rank-one Float32 outer product after roundoff. | Q40 |
| LC-M2 device dual crash | not reproduced | Positive-definite and singular PSD Dual JLArrays both reach the constructor successfully. | — |
| LC-M2 device dual validation gap | reproduced | An indefinite Dual JLArray bypasses the check and is accepted. | Q40 |
| LC-M3 | not reproduced | ForwardDiff Sampson localisation matches analytic and finite-difference derivatives. | — |
| LC-M4 | not reproduced | Zygote differentiates all three rank-zero helper paths and both public Gaussian maps. | — |
| LC-M5 | reproduced | The device dense inverse drops the lower triangle of a nonsymmetric matrix. | Q40 |
| LC-L1 | reproduced | Scalar input with vector outputs fails in ForwardDiff's straight-through rule. | Q40 |
| LC-L2 flatten | reproduced | A mixed tree flattens to host or device depending on leaf order. | Q40 |
| LC-L2 flatten_active | reproduced | Putting the host leaf first causes scalar indexing under JLArrays. | Q40 |
| LC-L3 | right (reading) | The unboxing rule ambiguously accepts both raw and boxed one-field tree cotangents. | Q40 |
| LC-L4 scalar Jacobian | reproduced | A scalar callback receives an Array{Float64,0} during central differences. | Q40 |
| LC-L4 composed AD check | right (reading) | The generic ComposedFactor rule bypasses the factor AD hook. | Q40 |
| LC-L4 polarity validation | right (reading) | The explicit-precision constructor constrains field names but leaves field values unchecked. | Q40 |
| ML-M1 | reproduced | A reset clears the messages and keeps the same residual memory object. | Q41 |
| ML-M2 product tolerance | reproduced | A mathematically supported Float32 tilt is rejected as exponential growth on a flat direction. | Q41 |
| ML-M2 EP projector tolerance | reproduced | Proportional Float32 covariances yield hard projectors outside the Float64 cutoff. | Q41 |
| ML-M2 mixed extended residual | reproduced | Strict JLArrays rejects a host vector passed to the device residual kernel. | Q41 |
| ML-M2 EP hard-value tolerance | reproduced | Exactly equal Float32 covariances still fail the clamp-value test for a supported shift. | Q41 |
| ML-M2 indefinite tolerance | reproduced | Rank-one Float32 Gram roundoff is classified as a negative direction beyond rounding. | Q41 |
| ML-M3 admissibility | reproduced | The admissibility check accepts negative precision and writes it with improper=false. | Q41 |
| ML-M3 downstream exception | not reproduced | Moment access rejects the candidate with ArgumentError rather than PosDefException. | — |
| ML-M4 PointBlock mismatch | reproduced | The fast path accepts incompatible replica counts and dimensions. | Q41 |
| ML-M4 GaussianBlock replicas | reproduced | Replica mismatch causes BoundsError on both shared and per-replica paths. | Q41 |
| ML-M4 mixture widening | already fixed | Q30 commit 874ca676b replaced log(2π) with typed _log2π. | — |
| ML-M5 | reproduced | can_damp reports true for mismatched axes and incompatible strings. | Q41 |
| ML-M6 | reproduced | An empty graph resolves a nonexistent factor as the default spanning-tree root. | Q41 |
| ML-M7 coordinates | reproduced | The mixed-cut implicit path rejects categorical messages before calling the working envelope gradient. | Q41 |
| ML-M7 full BP check | right (reading) | The mixed branch returns ahead of the explicit all-message fixed-point verification. | Q41 |
| ML-M8 plate/hybrid replay | reproduced | Primal inference accepts the schedules while its Zygote rule rejects them. | Q41 |
| ML-M8 record | reproduced | The reverse-mode primal silently sends seven events to a replacement recorder. | Q41 |
| ML-M8 zero sweeps | reproduced | The static-schedule rule rejects the successful zero-sweep primal. | Q41 |
| ML-M9 | reproduced | Both the empty graph and an isolated variable fail while summing untyped empty terms. | Q41 |
| ML-M10 Gaussian sampling | reproduced | Float32 sampling widens on host and fails for a diagonal JLArray belief. | Q41 |
| ML-M10 record state | reproduced | One sample records energy 10, total 11, and advances the factor state twice. | Q41 |
| ML-M11 | reproduced | A JLArray Dirac payload is exposed as a host Matrix. | Q41 |
| ML-M12 | reproduced | Categorical mixture entropy fails under both Zygote and JLArrays. | Q41 |
| ML-M13 | reproduced | The device flat precision ForwardDiff helper errors before it can return a factor. | Q41 |
| ML-M14 reverse mode | reproduced | AutoZygote fails inside pinned propagation even though ForwardDiff gives the analytic derivative. | Q41 |
| ML-M14 weight widening | reproduced | Weight accumulation turns a Float32 sample gradient into Float64. | Q41 |
| ML-M15 budget checks | right (reading) | Both constructors save the iteration budgets without validation. | Q41 |
| ML-M15 state | reproduced | Two EM sweeps and the subsequent energy all see the initial factor state. | Q41 |
| ML-L1 | right (reading) | Residual reuse reconstructs edge Message values during save and comparison. | Q41 |
| ML-L2 | right (reading) | A row block shadows previous per-edge beliefs while their references remain live. | Q41 |
| ML-L3 | not reproduced | Valid mixtures with two zero weights reduce to the surviving component, even at prune=0. | — |
| ML-L4 | not reproduced | The low-ESS warning successfully rounds a Float64 Dual and returns a derivative. | — |
| ML-L5 discrete bounds | right (reading) | The Dirac path adds an unchecked integer state to the assignment list. | Q41 |
| ML-L5 frozen cluster device alignment | reproduced | A mixed host-form/device Gaussian fails at the free-variable matrix product. | Q41 |
| ML-L6 Float32 | reproduced | Float32 log weights widen unconditionally and normalized coefficients also widen. | Q41 |
| ML-L6 BigFloat | reproduced | The normalized identity coefficient is Float64 even when the member form uses BigFloat. | Q41 |
| ML-L7 | reproduced | Mixed Float32/Float64 damping rounds the coefficient through Float32 first. | Q41 |
| ML-L8 draw | reproduced | The score-function draw returns Float64 for an entirely Float32 Gaussian. | Q41 |
| ML-L8 unused key | reproduced | The flat pin map rejects a surplus parameter key while envelope evaluation tolerates it. | Q41 |
| ML-L9 | right (reading) | The lock protects an unbounded cache keyed by freeze spec and parameter shapes. | Q41 |
| ML-L10 | reproduced | Incremental and full Gibbs initialization give different state updates for a repeatable factor. | Q41 |
| ML-L11 | right (reading) | Replacement skips the same freeze syntax check applied when adding a factor. | Q41 |
| LT-L1 lock and equality scan | right (reading) | Each CPU Float32/64 memo lookup takes a global lock and each hit scans the matrix. | Q42 |
| LT-L1 ephemeral Jacobians | right (reading) | Nonlinear likelihood uses the memo even though its separate no-input helper avoids it. | Q42 |
| LT-L1 NaN key | reproduced | The same NaN-containing wide matrix replaces its memo entry every call. | Q42 |
| LT-L1 post-Q28 scaling | not probed | The throughput prediction requires the proposed Q28 kernel change. | — |

### Group B: Lenticulum, tooling, theory (documents 03, 06)

| finding | verdict | evidence (Codex's probe, `B/`) | row |
|---|---|---|---|
| LT-M1a | reproduced | Backward second iteration with no prior calls combine(nothing, site). | Q42 |
| LT-M1b | reproduced | A rank-one affine site in two dimensions has no ordinary posterior moments. | Q42 |
| LT-M2 | reproduced | Float32 binary probit at a ≈ −5000 gives positive million-scale Hessian and wrong tilted variance. | Q42 |
| LT-M3a | reproduced | Finite downhill candidate is accepted at the backtracking floor. | Q42 |
| LT-M3b | reproduced | Float32 Poisson fixtures can run all 100 iterations at an unchanged solution. | Q42 |
| LT-M4a | reproduced | Default Float32 Hessian is +0.33378604 for a quadratic with curvature −1. | Q42 |
| LT-M4b | reproduced | Default finite differences fail with device scalar indexing disabled. | Q42 |
| LT-M5 | not reproduced | ForwardDiff supports floor(Int, Dual) and both entropy paths differentiate. | — |
| LT-M6a | reproduced | Device full-noise forward pass works; Zygote fails in the device triangle packing. | Q42 |
| LT-M6b | reproduced | Vector log-normal prior constants reach a device broadcast as host arrays. | Q42 |
| LT-M6c | reproduced | Device clipping rrule fails before its pullback can run. | Q42 |
| LT-M6d | reproduced | ForwardDiff device clipping and moving-flat split both fail on scalar indexing. | Q42 |
| LT-M7a | reproduced | Device SampleBelief moment matching tries pointer-based factorisation. | Q42 |
| LT-M7b | right (reading) | All three moment-match methods explicitly materialise host Matrix covariances. | Q42 |
| LT-M8a | reproduced | Exposed Gaussian parameter free energy widens Float32 and fails with device inputs. | Q42 |
| LT-M8b | reproduced | Indefinite canonical precision diag(−1, 2) is accepted as flat in its negative direction. | Q42 |
| LT-M8c | reproduced | Flat projected moments mix a host scaling vector into JLArray arithmetic. | Q42 |
| LT-M8d | not reproduced | ForwardDiff works on stationary and rotating rank-one projected-moment fixtures. | — |
| LT-M9a | reproduced | Partly hard GaussianPrior input gives Float64 fit/entropy with Float32 complexity. | Q42 |
| LT-M9b | reproduced | Gaussian gradient message with device cavity and host parameters fails. | Q42 |
| LT-M9c | reproduced | Frozen affine belief still fails for mixed point and coefficient storage. | Q42 |
| LT-M10a | reproduced | Linear batch paths use the first fixed output coefficient even on the fallback. | Q39 |
| LT-M10b | reproduced | Switching block scores the second replica with the first output coefficient. | Q39 |
| LT-M10c | reproduced | Linear batch frozen beliefs also inherit the first fixed output coefficient. | Q39 |
| LT-M11a | reproduced | Linear block messaging leaves a TrivialBlock mean on the host. | Q42 |
| LT-M11b | reproduced | Hard block passes with colocated parameters but fails with host parameters and a device point. | Q42 |
| LT-M11c | not reproduced | Switching device block with TrivialBlock and device parameters returns expected log odds. | — |
| LT-M11d | reproduced | Switching block score writes into L and Zygote rejects it. | Q42 |
| LT-M11e | reproduced | ScaleShiftFactor mixes host parameters and device beliefs. | Q42 |
| LT-M11f | right (reading) | Float32 ScaleShiftFactor free-energy helper replaces device f.hard with a new host hard factor. | Q42 |
| LT-M11g | reproduced | Nonlinear backward message adds a host linearization covariance to device noise. | Q42 |
| LT-M11h | reproduced | Gaussian composite gradient and pushforward discard device context; ordinary message preserves it. | Q42 |
| LT-M11i | reproduced | Switching block fails when host parameters meet a device input. | Q42 |
| LT-M12 | reproduced | Both diagonal and full M-step noise coordinates widen to Float64. | Q42 |
| LT-M13 | reproduced | A graph with one singleton switching factor throws during overlap construction. | Q42 |
| LT-M14 | reproduced | Hard-constraint conversion of an all-flat Gaussian mixture attempts moments. | Q42 |
| LT-M15 | right (reading) | SplitFactor computes extended moments just to identify their element type. | Q42 |
| LT-M16a | reproduced | Default RegimeFactor initializers return Float64 A and b with Float32 Q. | Q42 |
| LT-M16b | reproduced | Device covariance with learn_noise=true reaches host Cholesky during initialization. | Q42 |
| LT-M17a | right (reading) | Unscented accepts invalid scaling parameters and checks no dimension-dependent domain. | Q42 |
| LT-M17b | reproduced | Zero spread errors downstream while a negative spread argument reaches sqrt. | Q42 |
| LT-L1a | right (reading) | Global mutex on memo lookup, followed by linear array equality outside the lock. | Q42 |
| LT-L1b | reproduced | Wide NaN matrix has a memo entry but misses the equality guard on its second call. | Q42 |
| LT-L1c | right (reading) | Backward nonlinear likelihood memoizes ephemeral Jacobians. | Q42 |
| LT-L2 | right (reading) | Fixed GaussianPrior constructor accepts a covariance of incompatible dimension. | Q42 |
| LT-L3 | reproduced | Finite GaussianPrior covariance overflows only in the scaled normalization. | Q42 |
| LT-L4 | reproduced | Device and CPU M-step solves differ for an asymmetric learned block. | Q42 |
| LT-L5 | reproduced | Antisymmetric dual tangent creates a nonzero covariance/flat derivative despite symmetric primal projection. | Q42 |
| LT-L6 | not a defect | Coupling analysis documents host-only scheduling precision. | — |
| LT-L7 | right (reading) | Linear and switching point residuals merge the same coefficients per channel. | Q42 |
| INF-H2 medium a | reproduced | Function subtype exemption suppresses Fix1 with Any bound argument. | Q45 |
| INF-H2 medium b | reproduced | Row keys collide across like-named captures; numeric-only anonymous names throw. | Q45 |
| INF-H2 medium c | right (reading) | Root audit skips nested modules and has no extension loading or traversal. | Q45 |
| INF-M1 | right (reading) | Slow push filters miss ImplicitSolvers and most Mycelium sources. | Q45 |
| INF-M2a | right (reading) | Push runs replace pending runs; they do not cancel the running one. | Q45 |
| INF-M2b | right (reading) | Docs workflow requests write permissions for the single job on PRs too. | Q45 |
| INF-M3 | right (reading) | Both CUDA timed expressions build the schedule; CPU prebuilds it. | Q45 |
| INF-M4 | right (reading) | Eight cached and two steady keys fall back to 0.05. | Q45 |
| INF-M5a | right (reading) | Quartz defaults to floating main and can fall back to any local checkout. | Q45 |
| INF-M5b | right (reading) | Build invokes three generators against tracked output paths. | Q45 |
| INF-M5c | right (reading) | Staging copies src notes only, omitting all three ext notes. | Q45 |
| INF-M5d | right (reading) | README rewrite skips every percent-space replacement on a line containing a Markdown HTTPS link. | Q45 |
| INF-M5e | right (reading) | Display-math lint has no fenced-code state or blockquote handling. | Q45 |
| INF-M5f | right (reading) | KaTeX summary can exit before the filenames if no title matches. | Q45 |
| INF-M6a | reproduced | Nine real escaped alias targets are misparsed, plus one escaped example placeholder. | Q45 |
| INF-M6b | reproduced | Missing ImplicitSolvers root causes three false missing file reports. | Q45 |
| INF-M6c | right (reading) | The path regex does not recognise benchmark/, gpu/, or tools/. | Q45 |
| INF-M6d | not a defect | The checker is documented as a diagnostics listing with ordinary success exit. | — |
| INF-M7a | right (reading) | Rebase conflict terminates immediately; shallow depth alone does not imply failure. | Q45 |
| INF-M7b | right (reading) | Default authenticated clone URL is retained as origin in the temporary repo. | Q45 |
| INF-M8 | right (reading) | Re-enabled GPU benchmark step would use the default shell without pipefail. | Q45 |
| INF-L1a | right (reading) | Weekly and oldest omit a Julia thread setting. | Q45 |
| INF-L1b | right (reading) | One workflow-level push filter cross-triggers off-path and Reactant jobs. | Q45 |
| INF-L2a | right (reading) | CUDA harness omits VariationalDiffusion; inline tests construct JLArray directly. | Q45 |
| INF-L2b | right (reading) | Workflow assumes origin/master, while Julia already peels actual benchmark revisions. | Q45 |
| INF-L3a | reproduced | Unclosed BibTeX field raises IndexError. | Q45 |
| INF-L3b | reproduced | Triple LaTeX dash becomes en dash followed by hyphen. | Q45 |
| INF-L3c | reproduced | BibTeX given-first name is placed wholly in family-names. | Q45 |
| INF-L3d | right (reading) | Zenodo generator docstring says it carries CRediT roles, while those remain local. | Q45 |
| INF-L3e | right (reading) | Abstract text is inserted verbatim into HTML paragraphs. | Q45 |
| INF-L3f | reproduced | A family-name-only person triggers KeyError. | Q45 |
| TH-M1a | right (reading) | Theory note credits the package with sinusoidal features it does not supply. | Q46 |
| TH-M1b | right (reading) | The proof silently assumes nonzero scaling and a bound on its absolute value. | Q46 |
| TH-M1c | right (reading) | Theorem 4 leaves C² norm convention implicit when applying Lemma 1. | Q46 |
| TH-M1d | right (reading) | Zero-free regular window leaves the lemma's μ and d₀ undefined. | Q46 |
| TH-M1e | right (reading) | RQ-002 asks for the norm on K while the equation samples translated K. | Q46 |
| TH-M1f | not a defect | The notes already call exponential growth a crude bound and leave attained growth open. | — |
| TH-M1g | right (reading) | Both commensurate examples sharpen the documented general slab bound. | Q46 |

### Group C: VariationalDiffusion and the off-path packages (documents 04, 05)

| finding | verdict | evidence (Codex's probe, `C/`) | row |
|---|---|---|---|
| VD-M1 | reproduced | Float32 means and weights yield Float64 epsilon and proximal result | Q43 |
| VD-M2 | reproduced | Both time samplers yield Float64 for VPSDE{Float32} | Q43 |
| VD-M3 | right (reading) | Process-global strong cache compiles under one lock | Q43 |
| VD-M4-normalization | right (reading) | Reactant apply and parameter VJP pass raw array inputs | Q43 |
| VD-M4-runtime | not probed | Reactant runtime is absent from the local test manifests | — |
| VD-M4-state | right (reading) | Reactant forward drops Lux's returned state | Q43 |
| VD-M5 | reproduced | Adjacent Float32 levels lose 10.6% of transition SD | Q43 |
| VD-M6-bound | reproduced | Float32 data and times yield a Float64 Monte Carlo estimate | Q43 |
| VD-M6-precision | reproduced | Float32 polarity precisions become Float64 | Q43 |
| VD-M6-pullback | reproduced | Factor pullback widens Float32 and rejects a Dual cotangent | Q43 |
| VD-M6-sample | reproduced | Float32 sampler inputs and endpoint give Float64 samples | Q43 |
| VD-M6-state | reproduced | Float32 points widen and Dual point assignment fails | Q43 |
| VD-M7 | reproduced | Float64 perturbation is lost inside the field and Dual directions error | Q43 |
| VD-M8 | reproduced | Scalar trust-region and batched solve return the input state | Q43 |
| VD-M9 | right (reading) | Batched Jacobian requests VJPs for any non-nothing AD backend | Q43 |
| VD-M10 | right (reading) | Derivative and energy work is scheduled before root filtering | Q43 |
| VD-M11-device | reproduced | Hard clamping fails with scalar indexing disabled | Q43 |
| VD-M11-int | reproduced | Integer initial point reaches randn with an integer buffer | Q43 |
| VD-M12-enzyme | not reproduced | Matching, view and mixed-type Enzyme cotangents agree | — |
| VD-M12-mooncake | reproduced | Mooncake rejects both a cotangent view and a wider cotangent | Q43 |
| VD-M12-preparation | right (reading) | Parameter VJP supplies raw vec(w) to DI | Q43 |
| VD-M13 | reproduced | Repeated negative eigenvalues produce nonfinite escape-direction partials | Q43 |
| VD-M15 | reproduced | Generic JVP widens Float32 and Float32-only model loses accuracy | Q43 |
| VD-L1 | reproduced | One point reports nonpositive variance and default floor widens Float32 | Q43 |
| VD-L2 | reproduced | Early round-trip distance is a Float64 literal | Q43 |
| VD-L3 | right (reading) | NaN is missed when the respective tolerance is unset | Q43 |
| VD-L4 | reproduced | Wide cotangent loses a bit and Dual cotangent errors | Q43 |
| VD-L5-held | right (reading) | Held sampler accepts an unchecked clamp level | Q43 |
| VD-L5-kde | reproduced | One point reaches an empty held-out density reduction | Q43 |
| VD-L5-krylov | right (reading) | KrylovSolve constructor validates method only | Q43 |
| VD-L5-online | right (reading) | OnlineKDE accepts a zero budget | Q43 |
| VD-L5-product | reproduced | Empty coordinates produce a generic empty maximum error | Q43 |
| VD-L5-prox-iters | not a defect | Zero iterations returns an unconverged report | — |
| VD-L5-prox-lambda | reproduced | Zero λ reaches the inner solver and returns an unconverged solution | Q43 |
| VD-L6-calibration | right (reading) | Held-out calibration enters model at its original element type | Q43 |
| VD-L6-nearest | reproduced | Nearest distance ignores extra dimensions and returns Inf for an empty comparison set | Q43 |
| VD-L7-conditioning | right (reading) | Dense proximal adjoint omits the near-singular check | Q43 |
| VD-L7-negative | reproduced | All-negative finite precisions get zero gradient | Q43 |
| VD-L8 | right (reading) | Rules stop the proximal time and the implicit relation's gradients | Q43 |
| VD-L9 | right (reading) | Internal Hessian-block method has no caller | Q43 |
| VD-L10 | reproduced | Invalid log weights give NaN ESS and duplicate particle 1 | Q43 |
| IL-M1-cpu | reproduced | Default Float64 times widen Float16/32 flows | Q44 |
| IL-M1-sciml | right (reading) | Both SciML extensions pass original times straight to ODEProblem | Q44 |
| IL-M2 | reproduced | Nested empty Lux state loses ExactInversion | Q44 |
| IL-M3 | reproduced | Stateful exact discrete endpoint gives energy 0.5 in place of 0 | Q44 |
| IL-M4-device-checks | right (reading) | HVP guards the input device only | Q44 |
| IL-M4-integer-direction | reproduced | An integer basis vector receives a nesting error | Q44 |
| IL-M4-zero-partials | reproduced | Zero-partial Dual crashes while rebuilding the solved state | Q44 |
| IL-M5-nonfinite | reproduced | Rejectable GMRES correction overwrites a finite iterate with Inf | Q44 |
| IL-M5-preconditioner | reproduced | Raw matrix ldiv fails and mixed multiply narrows | Q44 |
| IL-M6 | reproduced | Nonfinite endpoints and three-element spans are accepted | Q44 |
| IL-M7-primal-step | reproduced | Finite difference increment carries a derivative | Q44 |
| IL-M7-widening | not reproduced | Both returned Duals retain Float32 values and partials | — |
| IL-L1-anchor | reproduced | Impossible Float32 anchor returns Float64 Inf | Q44 |
| IL-L1-catch | right (reading) | Canonical-mean fallback suppresses all exceptions | Q44 |
| IL-L1-enzyme | right (reading) | EnzymeCore rules have no explicit nested-AD guard | Q44 |
| IL-L1-flow-time | right (reading) | Step and quadrature endpoint use differently rounded arithmetic | Q44 |
| IL-L1-lux-message | right (reading) | LuxFactor errors use two different descriptions of the Dirac requirement | Q44 |
| IL-L1-size | reproduced | ResidualOperator accepts dimension zero | Q44 |
| IL-L1-solvers | right (reading) | Root-solver wrappers pass scalar settings through without validation | Q44 |
| AF-M1 | reproduced | Mixed scalar/device polynomial message fails, though vcat itself succeeds | Q44 |
| AF-M2-ties | not reproduced | Uniform-logit ForwardDiff gradient matches enumeration | — |
| AF-M2-zygote | reproduced | CPU ToricFactor message differentiates through an array write | Q44 |
| AF-M3 | reproduced | Two factors and one belief return just one energy | Q44 |
| AF-M4-device | reproduced | Mixture label entropy scalar-indexes device weights | Q44 |
| AF-M4-precision | reproduced | Float32 entropy bounds widen at the Gaussian component entropy | Q44 |
| AF-M5-conditioning | reproduced | Homotopy retains an ill-conditioned branch with unusable Gaussian precision | Q44 |
| AF-M5-device | reproduced | Symbolic construction scalar-indexes device coefficients | Q44 |
| AF-M6 | reproduced | Equivalent Float32 weights fail comparison | Q44 |
| AF-M7-dirac | right (reading) | Relinearization repeats an unchanged hard target | Q44 |
| AF-M7-improper | reproduced | Improper target cavity is called observed | Q44 |
| AF-L1-big | reproduced | BigFloat entropy contains Float64 rounding of e | Q44 |
| AF-L1-grassmann | reproduced | Bool is accepted as a Grassmann dimension | Q44 |
| AF-L1-lognormalise | reproduced | Invalid log weights normalize to two NaNs | Q44 |
| AF-L1-plucker-device | reproduced | only on a 1×1 Float16 JLArray scalar-indexes | Q44 |
| AF-L1-residual-type | right (reading) | Empty Plücker residuals use Any[] | Q44 |
| AF-L1-sampson | reproduced | UniformScaling I materializes Float64 basis metric | Q44 |
| ADV-M1 | reproduced | Shared Xoshiro produced duplicates under four threads | Q44 |
| ADV-M2 | right (reading) | NoiseSource message ignores target | Q44 |
| ADV-M3 | reproduced | Documented explicit randn has no entropy law | Q44 |
| ADV-M4-generator-scalar | reproduced | Generator passes an unwrapped scalar sample to a vector-only layer | Q44 |
| ADV-M4-inference | reproduced | Compiler cannot infer the particle array element type | Q44 |
| ADV-M4-ratio-scalar | reproduced | Ratio scoring passes an unwrapped scalar sample to a vector-only layer | Q44 |
| ADV-M4-zygote | reproduced | Generator particle pushforward mutates an Any buffer | Q44 |
| ADV-M5-device | reproduced | JLArray entropy fails after direct symmetry check succeeds | Q44 |
| ADV-M5-typed | reproduced | CPU entropy widens and rejects one-ulp asymmetry | Q44 |
| ADV-M6 | reproduced | A single-element JLArray logit errors with scalar indexing off | Q44 |
| ADV-L1-ess-fallback | reproduced | Fallback for an existing belief with mutated zero weights returns Float64 | Q44 |
| ADV-L1-ess-valid | not reproduced | Valid Float32 weights return Float32 ESS | — |
| ADV-L1-logweights | reproduced | NaN and positive infinity are both reported as underflow | Q44 |
| ADV-L1-point-y | right (reading) | RatioFactor's Dirac game methods ignore y | Q44 |
| ADV-L1-randn | reproduced | Entropy estimator gives Float64 draws to a Float32 source callback | Q44 |
| ADV-L1-unused-fields | right (reading) | GeneratorFactor stores nsamples and rng without using them | Q44 |

## Q39 (2026-12-08): LT-M10 fixed

The guard `_same_relation` (`lib/Lenticulum.jl/src/constraint.jl`) adds the output channel and its fixed
coefficient to what tied replicas must share before a batch kernel reads the first replica's coefficients;
`_same_switching` (`switching.jl`) uses it, and the per-replica fallback of the linear messages merges each
replica's own coefficient. Test: `lib/Lenticulum.jl/test/lp114.jl`, random coefficients against the
single-replica methods (messages to the output and to `x`, on vectors and blocks, the per-replica fallback,
frozen beliefs, free energies, the switching outcome block and mixture block); it failed 40 of its first 50
checks before the fix.

Codex (`gpt-6.2-sol`, high effort) reviewed the change read-only with probes
(`../Lenticulum.jl-Review-2026-12-06/q39/`):

| # | finding | verdict | done |
|---|---|---|---|
| 1 | `3f0*I` and `3.0*I` pass the guard though they round differently | right (probe) | the guard compares types before values (`_same_value`); test |
| 2 | `isequal` of a host and a device coefficient indexes the device array | right (probe, JLArrays) | same fix; test with `allowscalar(false)` |
| 3 | `belief_free_energies` of both factors read replica 1's coefficient for frozen beliefs evaluated with other replicas | right (probe; needs frozen beliefs reused with a different row, not a graph's path) | both throw an `ArgumentError` when the row is not one relation; test |
| 4 | a mixed switching row's `factor_beliefs` returns `nothing` | not a defect: the documented answer, which the graph gradient handles | — |
| 5 | the block fallback calls `replica` on an explicit `nothing` input | right (probe), before Q39 too | Q47 |
| 6 | one different coefficient makes the whole row go replica by replica | not a defect (cost, not value) | recorded in `constraint.md` |
| 7 | a rank-deficient linear block message is an improper `GaussianBelief` where `factor_message` gives an `ExtendedGaussian` | right (session reran the probe), before Q39 too; LT-H9's block counterpart | Q47 |
| 8 | the test missed the mixture kernel and compared means only | right (by reading) | mixture block, covariances and the frozen `Σ` added |

## Q40 (2026-12-09): ImplicitSolvers and LenticulumCore

GLM-5.3 (`vibe`, from a written brief, `../Lenticulum.jl-Review-2026-12-06/q40/brief.md`) implemented the
fixes in `../Lenticulum.jl-mistral` (branch `mistral/q40`); Codex's five-hour window was used up. It stopped
at its 200-turn limit with every fix and test written but without its report (vibe refuses writes outside its
working directory). The session read the diff, made two changes (below), and checked the tests itself: run
against the old source, `lib/ImplicitSolvers.jl/test/lp114.jl` gave 18 failures and 2 errors and
`lib/LenticulumCore.jl/test/lp114.jl` 13 failures and 74 errors; every testset had at least one; all pass after.

| finding | done | test (`test/lp114.jl`) |
|---|---|---|
| IS-M2 radius | an explicit `radius` must be finite and positive | "IS-M2 radius validation" |
| IS-M2 step, merit | a nonfinite step, prediction or trial merit rejects the trial and shrinks the *previous* radius; such a column ends `:nonfinite` | "nonfinite merit", "nonfinite steps report :nonfinite" |
| IS-M2 CG | Steihaug CG stops at a nonfinite curvature: the truncated step if one iteration completed, else a NaN step the driver rejects | "nonfinite curvature" |
| IS-M2 norms | trial norms through `_column_norms`, so `residual_norms` is honoured | "trial column norms" |
| IS-M3 | an inner failure of the nested-dual refinement propagates although `nfe` did not grow | "IS-M3 nested-dual nonfinite report" |
| IS-M4 | with an explicit `eltype`, the start and buffers take it | "IS-M4 …" |
| IS-M1 | explicit preconditioners (matrix, `UniformScaling`, `Ldiv`, factorisation) widen the working type; `krylovjl.jl`'s `@test_broken` (LP-087) is now a test | "IS-M1 …", `krylovjl.jl` |
| IS-L1 | a failed dense factorisation returns zeros, the residual measured against them | "IS-L1 …" |
| IS-L2 | `fd_jacobian` refuses complex input (`ArgumentError`) | "IS-L2 …" |
| IS-L3 | stable root for the boundary intersection; random cases against BigFloat | "IS-L3 boundary intersection" |
| IS-L4 residual guard | a nonfinite last Krylov history entry falls back to the recomputed residual | **untested** (no input found that gives a nonfinite history with a finite true residual) |
| LC-M1 | the constant-rank tolerance is $\sqrt\epsilon\,\lVert\Delta_k\rVert_\infty$, no longer scaled by the spectrum | "LC-M1 …" |
| LC-M2 | complex (Hermitian), `Rational` and dual metrics are checked (duals on primal values); PSD tolerance $-n\,\epsilon(T)\max\lvert\lambda\rvert$; other element types refused | "LC-M2 …" |
| LC-M5 | the device `_dense_inv` is a host `inv` round trip, not Cholesky | "LC-M5 …" |
| LC-L1 | the straight-through replacement broadcasts for a scalar input | "LC-L1 …" |
| LC-L2 | both flattens go to the first device leaf's device whatever the leaf order | "LC-L2 …" (two) |
| LC-L3 | a `(tree = Δ,)` cotangent is unwrapped by comparing its `tree` nesting with the primal's | "LC-L3 …" (two) |
| LC-L4 Jacobian | a scalar input is perturbed as a scalar | "LC-L4 scalar central-difference Jacobian" |
| LC-L4 composed | `free_energy_gradient` of a `ComposedFactor` checks both members with their state parts; the composite's own rule runs only from a graph gradient (the three-argument `_check_factor_ad`) | "LC-L4 composed gradient checks its members" |
| LC-L4 polarity | `Polarity`'s constructors refuse non-polarity assignments and non-real precisions | "LC-L4 polarity value validation" |

The session's changes to GLM's diff: LC-M1's tolerance had a floor of 1 (`max(‖Δ‖, 1)`), which makes it depend
on units: removed. `_to_boundary` divided 0/0 for a point on the boundary with a tangent direction: guarded.

The full gate found two defects of GLM's diff that its tests missed. The composed gradient ran the composite's
own rule, which refuses a score coupling *inside a graph gradient* and names `free_energy_gradient` as the entry
point to use: Lenticulum's LP-011 test (`gradient_couplings.jl`) threw. And `_working_type(A, b, left, right)`
looped over the two preconditioners. VariationalDiffusion's JET budget for `implicit_infer` with a Krylov model
rose from 21 to 28 (Float64) and 29 to 35 (Float32); unrolling that loop changed nothing: the reports were the new
checks in `_trust_columns!`, which run on a step inferred abstractly. A function barrier (`_judge_trial!`, the
per-column judgement) brought them to 12 and 13 on Julia 1.13.1, now the budget (`test/jet.jl`; not counted on
1.12). And `lib/Lenticulum.jl/test/split.jl` built a `Polarity` with `nothing` as a role to test
`supports_polarity`; LC-L4 refuses it at construction, so that test now expects the `ArgumentError`. The suites
are the tests of these three.

Gemini 4 Hydrogen (`agy`, read-only, `REVIEW-from-gemini.md` in the folder above; its first run gave no
answer because headless plan mode refuses shell commands, so the second had the diff in its prompt) reported six:

| # | finding | verdict | done |
|---|---|---|---|
| 1 | a NaN step gives a NaN trial residual, so the column ends `:maxiters`/`:stalled`, not `:nonfinite` | right (test) | the nonfinite-residual branch marks a nonfinite step; test |
| 2 | a scalar leaf in a device tree gives a host part to `vcat` in `_flatten_active` | right (test; older than Q40) | flatten each part, then move it; test |
| 3a | CG failing after its first iteration returns a finite step the driver may accept | not a defect: a truncated Steihaug step with a finite model is a valid trial | — |
| 3b | CG failing at its first iteration returns the zero step, which stalls as `:stalled` | right (test) | a NaN step is returned instead; test |
| 4 | a thunk inside the box stops the `tree` level count | right (test) | `unthunk` in the count; test |
| 5 | `SquaredNorm(Symmetric(JLArray{Dual}))` scalar-indexes in `stop_gradient` | not reproduced: the test passed before the fix, under `allowscalar(false)` | code unchanged; the test kept as coverage |
| 6 | the second assertion of "trial column norms" passed before the fix | right (by reading) | removed; the first assertion is the test |

## Q41 (2026-12-09): Mycelium and MyceliumLearning

Codex (`gpt-6.2-sol`, medium effort, from a written brief, `../Lenticulum.jl-Review-2026-12-06/q41/brief.md`)
implemented the fixes in `../Lenticulum.jl-codex` (branch `codex/q41`). It wrote every fix and test, with
before/after runs, then stopped at its weekly limit before the final suite runs (its report:
`REPORT-from-codex.md` in the review folder). The session read the diff, made the changes below,
and checked the tests itself: run against the old source, `lib/Mycelium.jl/test/lp114.jl` gave 25 failures
and 12 errors (device tests included: every device testset failed or errored too) and
`lib/MyceliumLearning.jl/test/lp114.jl` 18 failures and 8 errors; every testset had at least one.

| finding | done | test (`test/lp114.jl`) |
|---|---|---|
| ML-M1 | `reset!` drops a `ResidualSchedule`'s memory of the store (`_forget!`) | "ML-M1" |
| ML-M3 | where the fixed point's precision is positive, Anderson's candidate must be positive (no rounding allowance there) | "ML-M3" |
| ML-M4 | point–Gaussian and Gaussian–Gaussian blocks check replicas and dimension: `DimensionMismatch` | "ML-M4" |
| ML-M5 | `can_damp` of two Dirac arrays needs numeric entries and equal axes | "ML-M5" |
| ML-M6 | an empty graph gives an empty tree schedule and no spanning forests | "ML-M6" |
| ML-M10 record | one evaluation per recorded sample; the total is the scalarised factor energies plus the variable corrections of that evaluation, equal to `scalar_free_energy` on a stateless graph | "ML-M10 record state" |
| ML-M10 sampling | noise in the belief's element type, on its device; a diagonal covariance samples by broadcasting | "ML-M10 Gaussian sampling", "… device" |
| ML-L10 | **decision:** incremental Gibbs only for a stateless graph; a pass given state runs in full | "ML-L10" |
| ML-M15 | **decision:** `cache.st` is the current factor state, threaded through each E-step's sweeps and energy; the M-step gets it; a rejected SQUAREM trial restores it with the store. `EM(; sweeps < 1)` and `init(…; iters < 0)` throw | "ML-M15 state", "ML-M15 budgets" |
| ML-M2 | the tilt, EP projector and EP value tolerances are $\sqrt{\epsilon}$ of the working type (a dual's value type), scaled as before; `_indefinite` uses $\epsilon$ of the spectrum's type; the extended residual aligns devices | "ML-M2 product", "… EP", "… indefinite", "… mixed residual" |
| ML-M9 | an empty graph or isolated variable sums to a strong zero (`false`), also under Zygote | "ML-M9" |
| ML-M8 | the caller's recorder gets the events under reverse mode; zero sweeps differentiate; **decision:** plate and hybrid schedules refused with an `ArgumentError` naming the supported schedules (`@test_broken` gradient) | "ML-M8 record", "… zero sweeps", "… plate/hybrid replay" |
| ML-M14 | **decision:** `AutoZygote()` refused at `sample_gradient`'s entry for pinned propagation (`@test_broken` derivative); weights in the derivative's element type | "ML-M14 reverse mode", "… weights" |
| ML-M7 | the full fixed-point check runs on the reference store before the mixed-cut branch, which goes to the envelope gradient before packing coordinates | "ML-M7" (the check itself: by reading only, below) |
| ML-M11, M12, M13 | the Dirac payload reshaped, not collected (since 2026-12-22 copied within its storage first: without a copy Enzyme refused the exposed factor's free energy, `Slow.yml`); the categorical mixture entropy as a functional device-aligned sum; the flat-precision ForwardDiff helper through `_symmetric_cholesky`, on the device | "ML-M11", "ML-M12", "… device", "ML-M13" |
| ML-L5 | a discrete clamp outside `1:K` throws; frozen-cluster coefficients moved to the belief's device | "ML-L5 bounds", "… device" |
| ML-L6, L7, L8 draw | overlay forms in their own element type; Dirac damping's coefficient in the payloads' floating type; typed score-function draw | "ML-L6", "ML-L7", "ML-L8 draw" |
| ML-L8 unused key | **decision: not a defect, no change.** Codex made the replay pin map accept a key no factor reads, as the envelope driver does; Lenticulum's slow tier then failed I17-3 (`coupled_spec.jl`), which requires the replay driver to refuse it. The refusal is the earlier design: a misspelt key is caught instead of given a zero gradient. Reverted; `gradient_couplings.md` records the difference | "ML-L8 unused key refused by the replay pin map" |
| ML-L11, L2, L1 | replacement checks the freeze spec; a row block clears the per-edge beliefs it shadows; residual memory snapshots the edge arrays and compares beliefs and iterations without building `Message`s (allocations not measured) | "ML-L11", "ML-L2", "ML-L1" |
| ML-L9 | **decision:** no change; `graph.md` says the cache grows with the distinct (freeze spec, parameter shape) pairs | — |

The session's changes to Codex's diff. ML-M9 summed with `sum(xs; init = false)`, which Zygote has no rule
for: LP-011's test (`gradient_couplings.jl`) errored; now `_sum0`. ML-M2's tolerances were
$16 n\,\epsilon(T)$ times a data scale, seven orders tighter than before in Float64, which would make EP refuse
more Float64 divisions; the finding was about Float32 only, so the old form stays with $\epsilon$ of the
working type. ML-M3 also dropped the rounding allowance where the fixed point is not positive; restored there.
ML-M14 refused every backend but ForwardDiff; narrowed to Zygote, the one shown to fail. ML-L8's unused-key change broke I17-3 (above): reverted. The ForwardDiff
extension reached `_symmetric_cholesky` through Mycelium, which ExplicitImports refuses; imported from
LenticulumCore.

Gemini 4 Hydrogen (`agy`, read-only, the diff in its prompt; `REVIEW-from-gemini.md` in the folder above)
reported seven; probes `probe-gemini*.jl` in the same folder:

| # | finding | verdict | done |
|---|---|---|---|
| 1 | ML-M9 has no Zygote test; Zygote returns `nothing` | right about the test; `nothing` is Zygote's zero | Zygote assertion added |
| 2 | Dirac damping: integer device arrays throw `InexactError`; a scalar beside a device array, and Float32 host arrays, widen to Float64 | right (probe; older than Q41) | `_damp_coefficient`: α in the payloads' floating type, host and device; tests |
| 3 | the zero-sweep test passes no parameters | right | a parameterised zero-sweep gradient added |
| 4 | the second ML-M7 assertion passes without the fix | right: it throws "did not converge" before and after | now asserts that message; the full-update check in the mixed branch has no failing input (tested by reading only) |
| 5 | an empty task list reaches `maximum(ts)` | not reproduced: refused earlier ("need message tasks") | — |
| 6 | `stop_gradient` keeps a dual, so the typed `randn` fails under ForwardDiff | not reproduced: LenticulumCore's ForwardDiff extension strips it | — |
| 7 | `_first_device` does not look into a vector of device arrays | not reproduced: it does; device entropy equals the host one | — |

## Q42 (2026-12-10): Lenticulum

Codex (`gpt-6.2-sol`, medium effort, from a written brief,
`../Lenticulum.jl-Review-2026-12-06/q42/brief.md`) implemented every LT- item in `../Lenticulum.jl-codex`
(branch `codex/q42`) in one run. Its report (`REPORT-from-codex.md` in that folder) gives each test's
failure before the fix; the session did not rerun the tests against the old source. Tests:
`lib/Lenticulum.jl/test/lp114.jl`, testsets named after the finding (LT-M11d: `lp114_slow.jl`).

| finding | done |
|---|---|
| LT-M2 | ordinal and binary probit through one function, `_ordinal_stats`: a continued fraction for the tails, Gauss–Legendre on narrow categories, the EP variance as a sum of positive terms; tangents of cutpoints and scale kept |
| LT-M1a, M1b | without a cavity the site is the posterior; a posterior with flat directions ends the iteration at the current site |
| LT-M3a, M3b | a candidate that fails the acceptance rule at the backtracking floor is not taken; the search stops at a step within rounding; the slack is $\max(10^{-12}, \epsilon)$ of the working type (Float64 unchanged) |
| LT-M4a, M4b | the default derivatives take direct second differences with steps $\epsilon^{1/3}$ and $\epsilon^{1/4}$, evaluated on the host for device inputs |
| LT-M8b | an indefinite precision throws `ArgumentError` in `_projected_moments` |
| LT-M13, L3, L4, L5 | a one-outcome switch has no directions; the normalisers factor $Q$, not $2\pi Q$; the device M-step symmetrises as the CPU does; the dual flat split symmetrises values and partials |
| LT-M6, M7, M8a, M8c, M9, M11 | device and mixed placement: the working device is that of the beliefs, then of the parameters. Device triangle packing with its own pullback; clipping and flat splits through the host |
| LT-M12, M16a, M16b | the noise floor and `RegimeFactor`'s default initialisers in the working type; **decision:** a device covariance still gives host initial parameters, as the other leaves already were |
| LT-M14, M15, L2, L7 | an all-flat mixture is a flat extended belief; `SplitFactor`'s element type read from storage; `GaussianPrior` checks a fixed covariance's size; coefficients merged once per residual |
| LT-M17 | `Unscented` refuses a zero or nonfinite `α`, and $n + \kappa \le 0$; the spread is $\alpha^2(n+\kappa)$ |
| LT-L1 | the rank memo compares with `isequal`; fresh Jacobians are not memoised; **decision:** the lock stays, not measured |

Two reviews (both in the folder above). GLM-5.3 ran probes of the likelihood code: 50,275 ordinal cases
against BigFloat, 119 dual configurations, the mode search and the default derivatives against the old
code. No defect; it noted a relative error near $10^{-3}$ in the Float32 EP variance of deep narrow tail
slices, outside the tested grid. It stopped at its turn limit before the other files. Gemini 4
Hydrogen read the diff (`probe-gemini.jl`):

| # | finding | verdict | done |
|---|---|---|---|
| 1 | a finite endpoint that overflows when standardised gives a NaN Hessian | right (probe): a regression, the old `_uϕ` guarded it | such an endpoint, or width, is infinite; test |
| 2 | the rounding stop scales with the largest coordinate, so a small one may stop early | right, accepted: a step of $\epsilon\,\lVert\zeta\rVert_\infty$ is rounding in the predictor in general, and it exceeds `tol` only for $\lvert\zeta\rvert > 4\cdot10^5$ | — |
| 3 | `diag(P)` of a dense device precision in the log-normal penalty | not reproduced: that prior requires diagonal noise | — |
| 4 | `_linearize(::Unscented)` fails on a mean and covariance on different devices | right for the direct call; no message reaches it, a belief is on one device | — |
| 5 | `_covariance_at(f.Q, ps, msgs)` puts parameters first | not a defect: the first device operand decides, host ones are skipped | — |
| 6 | an all-flat mixture's dimension is not checked against `n` | not a defect of the change: `extended(b, n)` of a Gaussian does not check it either | — |
| 7 | the clipping pullback widens for a Float64 cap | right for a direct call, older; the one caller types the cap | — |
| 8 | the dual test cannot see a dual step | right; such a step would change the value by about $\epsilon^{1/2}$, no test | — |
| 9 | M2's tangents tested on one branch; M1a's test is linear | right | tangents on ten cases of the branches; a nonlinear second iteration |
| 10 | the unclipped branch of the pullback is untested | right | test |

## Q43 (2026-12-13): VariationalDiffusion

Codex (`gpt-6.2-sol`, medium effort, from a written brief,
`../Lenticulum.jl-Review-2026-12-06/q43/brief.md`) implemented every VD- item in `../Lenticulum.jl-codex`
(branch `codex/q43`) in one run, each with its failing test first (report: `scratch/q43/REPORT.md` there,
copied to the review folder). Tests: `lib/VariationalDiffusion.jl/test/lp114.jl`, testsets named after the
finding; the Reactant items in `test/reactant/runtests.jl`; Mooncake (VD-M12) only in a scratch probe,
because Mooncake and JET 0.13 cannot share the test environment.

| finding | done |
|---|---|
| VD-M5 | one helper, `_transition_variance`: for the VP schedule $-\operatorname{expm1}(-(t-u)(\beta_{\min} + (\beta_{\max}-\beta_{\min})(t+u)/2))$; used by all four transition formulas |
| VD-M8 | **decision:** every residual or energy evaluation advances the model state, trial points included; Jacobian evaluations hold it fixed; Newton, trust region and the batched solve alike. Newton used to discard the state at line-search trials only to stay bitwise equal when the loops moved to ImplicitSolvers (P39, `7c251f913`), not by design; `q25_state_type.jl` now expects 3 updates where it expected 2 |
| VD-M13 | the escape direction is the projection of the first represented coordinate onto the lowest primal eigenspace, independent of the eigenbasis, with zero tangent |
| VD-L7 | negative precisions refused at `prox_infer`'s entry; the dense proximal adjoint applies `_near_singular` as the implicit adjoint does |
| VD-L10 | all `-Inf` or any `NaN` log weights raise `ArgumentError` before ESS and resampling |
| VD-M1, M2, M6, M7, M15, L1, L2, L4 | types follow the inputs (Float32 stays Float32, wider inputs and Dual seeds promote); finite-difference steps $\sqrt[3]{\epsilon}(1+\lvert x\rvert)$ in Float32, Float64 unchanged at $10^{-6}$ |
| VD-M9, M10 | forward-mode backends take JVPs; `implicit_classify` scores only converged, stable, distinct roots |
| VD-M11, M12 | masked broadcast for hard clamps; integer start floated; DI cotangents dense in the output's type |
| VD-M3, M4 | Reactant: per-key compile locks, `clear_reactant_cache!`; one argument preparation; a layer whose state changes is refused |
| VD-L3, L5, L6, L8, L9 | finite-distance flags; the input checks; calibration converted as queries; docstrings; dead Hessian-block methods removed |

Two reviews (in the folder above). GLM-5.3 probed `sampler.jl`, `proxdm.jl`, `implicit.jl` and `many.jl`
(`ANSWER-from-glm.md`): the variance against BigFloat (worst 0.9 eps), the escape direction under
different eigenbases, state counts on all four solve paths, root filtering. No defect. Gemini 4 Hydrogen
read the code diff; the session added one finding (O1). Codex wrote the failing tests and fixes in a
second run.

| # | finding | verdict | done |
|---|---|---|---|
| R1 | `implicit_pullback` truncates a wider or Dual adjoint (Float64 or Dual `ρ`) | right (test) | buffer promoted from `λF`, `ρ`, `z₀` |
| R2 | a Dual cotangent skips the proximal near-singular check | right (test) | condition checked on primal values |
| R3 | SMC log weights Float64 in a Float32 run | right (test) | the Gaussian normaliser typed |
| R4 | Reactant VJP seeds keep the caller's float type | right (test) | converted to the output's type |
| R5 | no test of the energetic state path, nor of the Reactant cache | half: the Reactant tests exist; the energetic path was untested but right | test added |
| R6 | finite-difference Jacobians allocated before seeing a wider `λ`/`ps` | right (test), older | allocated from the first difference |
| R7 | nonzero Float64 guidance switches type mid-loop | right (test) | in the draw type |
| R8 | a zero-channel `DiffusionFactor` gives `zeros(Any, 0)` | right (test) | typed empty vectors |
| O1 | (session) `implicit_sample` with `ρ::Vector{Any}` throws `float(Any)`; it worked before | right (test) | type from the values when the eltype is abstract |

## Q44 (2026-12-15): ImplicitLayers, AlgebraicFactors, AdversarialFactors

GLM-5.3 (`vibe`, agent `review`, from written briefs, `../Lenticulum.jl-Review-2026-12-06/q44/brief-*.md`)
implemented every IL-, AF- and ADV- item in `../Lenticulum.jl-mistral` (branch `glm/q44`), one run per
package; ImplicitLayers and AlgebraicFactors stopped at their 150-turn limit and were resumed once. Each
item has its failing test first (reports `REPORT-<Package>.md`, copied to the review folder). Tests:
`test/lp114.jl` in each of the three packages, testsets named after the finding.

| finding | done |
|---|---|
| IL-M3 | the residual energy at the incoming state; the inversion's state returned once |
| IL-M5 | a nonfinite GMRES correction is refused before it touches the iterate; a matrix preconditioner is factorised once. The wider-preconditioner half (IL-M5-mixed) is **not a defect**: the Krylov workspace runs in the right-hand side's type and refuses a wider action (review G1), so the preconditioner is applied in that type |
| IL-M7 | the finite-difference step from the primal; the increment carries no derivative; Float64 increment unchanged |
| IL-M1, M2, M6 | default times in the state's primal float type (`default_tspan`); SciML problems use `_flow_times`; spans checked for two real, finite endpoints distinct after `float`; nested empty Lux state is stateless |
| IL-M4 | zero-partial duals rebuilt in the solved state's type; real directions converted; every HVP input device-checked |
| IL-L1 | typed anchor sentinel; one endpoint per flow step; `size(op, 0)` a `BoundsError`; solver settings checked (Picard's `damping` any finite real, its documented domain); `_canonical_mean` catches only an `ArgumentError` or a missing `belief_mean`; messages name `π` or `y`; Enzyme rules refuse ForwardDiff duals |
| AF-M3, M7 | `DimensionMismatch` for unequal factor and belief counts; an improper target cavity named; a Dirac cavity returns its first site |
| AF-M5 | a regular root whose site fails `isproper` is treated as singular (no threshold of our own); device inputs, including the factor's Σ, make one host round trip and come back on the device, paths included |
| AF-M1, M4, L1 | device-safe moments, Σ, entropy bounds and one-entry reads; typed entropy constants; typed Sampson metric and empty residuals; `Bool` dimensions refused; NaN or `+Inf` log weights refused |
| AF-M6 | `rtol = max(1e-12, 64eps(T))`: Float64 keeps `1e-12` (the session restored it; GLM had tightened it to 4 eps) |
| AF-M2 | grouped `logsumexp` without mutation (Zygote) |
| ADV-M1 | **decision: guard**, as `REDDiff` (LP-111): a lock per `NoiseSource` around each draw from a stored RNG, left out of `==`/`hash`; the task-local default takes none |
| ADV-M2, M3, M4, M6 | foreign target refused; docstring states the default `_std_normal` and its entropy law; particles normalised with `_vec` and pushed by a nonmutating, inferred scan; device-safe one-entry logit |
| ADV-M5, L1 | entropy in the precision's type with the core's near-symmetry rule and device-safe log-determinant; typed draws; invalid log weights named; typed ESS fallback; a supplied `y` refused by the unary `RatioFactor`; **decision:** `GeneratorFactor`'s unused `nsamples`/`rng` removed, the keywords deprecated |

Not reproduced, no change: IL-M7-widening, AF-M2-ties, ADV-L1-ess-valid.

Session's reading of the diff: three error messages had a doubled backslash before a line break (a
literal `\\` and newline in the message; regression checks in IL's and ADV's `lp114.jl`); AF-M6 above.
The suite (`Pkg.test`, depwarn on) found the deprecation message without the word "deprecated", which
`@test_deprecated` needs; GLM's direct runs had depwarn off.

Two reviews (in the folder above): Codex (`gpt-6.2-sol`, high effort) probed three risky areas
(`REVIEW-from-codex.md`, probes in `../Lenticulum.jl-mistral/scratch/q44/codex/`); Gemini 4 Hydrogen read
the code diff (`REVIEW-from-gemini.md`; its first run tried a shell command and was refused without an
answer). The session wrote a failing test for each fixed finding (in the `lp114.jl` files, testsets
"Q44 review").

| # | finding | verdict | done |
|---|---|---|---|
| C1 = G2 | homotopy host staging skips the factor's `Σ` | right (test) | `f` staged with the rest |
| C2 = G8 | default times become Duals (tag ordering error in ImplicitMidpoint) and Int for an integer state | right (test) | primal float type |
| C3 | the device time helper rounds explicit endpoints to the state's type and can collapse them | right, older (the device rule predates Q44) | row Q48 |
| C4 | SciML with an explicit Float64 span and a Float32 state fails in Tsit5 | right, older | row Q48 |
| C5 | distinctness checked before `float` | right (test), older | checked after |
| C6 | Enzyme differentiates `stop_gradient` as the identity | right, core-wide, older | not fixed; row Q48 |
| C7 | a differentiable `ε` passes its derivative | not a defect: `ε` is a setting | — |
| C8 | the device return adapts shared leaves several times | right, cost only on a host-only path | not fixed |
| C9 | assembly classifies the grid with the stored Float64 times | right, conservative (`SolverInversion` where exact would hold) | not fixed |
| C10 | `paths` left on the host | right (test) | adapted back |
| G1 | a wider preconditioner breaks the GMRES workspace | right (test) | buffer in the system's type |
| G3 | a host `Σ` with device coefficients | right (test) | `Σ` on the coefficients' device (also in `_polynomial_affine`) |
| G4, G5 | device `Diagonal` precision: `_symmetric_part` falls back to `Matrix` | right (reading), LenticulumCore, older | row Q48 |
| G6 | wrapped device arrays skip the HVP device check | right (reading), older pattern | row Q48 |
| G7 | zero-partial duals narrowed to the input type | right (test) | `z`'s type |
| G9 | `LimitedBroydenSolver(init_scale = 1im)` not refused by name | right (test) | checked |

Also found, older than Q44: Zygote through `LenticulumCore._flatten_active` of a device parameter tree
with empty branches mutates (`copyto!`); `test/device_arrays.jl:533` of ImplicitLayers fails on
`dev-danielb` too (reproduced in the main checkout). Row Q48.

## Q47 (2026-12-17): linear constraint blocks and absent channels

Implemented by Codex (`gpt-6.2-sol`, `../Lenticulum.jl-codex`, branch `codex/q47`) from a written
brief; reviewed read-only with inline probes by Claude Opus (`claude -p --model opus`).

- **(a) Rank-deficient targets on linear blocks (`lib/Lenticulum.jl/src/constraint.jl`):**
  `_shared_block_message` now returns `Mycelium.VectorBlock(_shared_improper_messages(H, Λ))` on
  floating-point rank-deficient targets (matching `factor_message`'s `ExtendedGaussian` replicas
  while keeping `GaussianBlock` for ForwardDiff duals and `TrivialBlock` when `rt == 0`), and
  `_linear_block_each` returns `nothing` when `_column_deficient(At)` so per-replica precisions
  with a rank-deficient target go through the per-replica `_linear_message` path.
- **(b) Explicit `nothing` in block inputs (`constraint.jl`, `switching.jl`, `hard_constraint.jl`):**
  `_block_replica(::Nothing, i) = nothing` replaces bare `Mycelium.replica` in all three block
  fallbacks, and `_hard_block_parts` accepts `Nothing` alongside `TrivialBlock` via `_get(inputs, c)`.
- **Tests (`lib/Lenticulum.jl/test/lp114.jl`, fast tier, 1,572 checks):** random oracle comparing
  replica types and values against `factor_message` across Float32/Float64, host and `JLArray`
  (`allowscalar(false)`), ForwardDiff duals, shared and per-replica precisions, and explicit
  `nothing` inputs on all three constraint factors (162 replica-type failures and 6 `MethodError`s
  before the fix).

Claude Opus's review (`REVIEW-from-claude.md`):

| # | finding | verdict | done |
|---|---|---|---|
| 1 | `_shared_improper_messages` uses typed `Any[...]` comprehensions (`setindex!`), breaking `Zygote.gradient` on shared rank-deficient linear blocks | right (reproduced by probe: `Mutating arrays is not supported` on all 4 input block kinds) | replaced the three `Any[...]` comprehensions with untyped `[...]` in `_shared_improper_messages`; 8 Zygote-vs-FD checks added to `lp114.jl` |
| 2 | mixed-precision per-replica blocks (`Float32` rank-deficient `A.x` + `Float64` GaussianBlock) now throw the same range-check `ArgumentError` as `factor_message`, while `_shared_block_message` skips the per-replica check | right (older root cause in single-message rank tolerance; block now matches `factor_message`) | recorded in `constraint.md` |

Gates on the merged tree (`~/.cache/lenticulum/q47/Lenticulum-all.log`): full `Lenticulum` suite
with `LENTICULUM_SLOW_TESTS=true` (both fast and slow tiers, strict JLArrays, JET, allocations,
Aqua, ExplicitImports) passed. Not run: CUDA, docs builds, `bench/smoke.jl`, suites of packages
that do not depend on Lenticulum.

## Q45 (2026-12-18): tooling, CI and the docs scripts

Implemented by Codex (`gpt-6.2-sol`, `../Lenticulum.jl-codex`, branch `codex/q45`) from a written brief
(`../Lenticulum.jl-Review-2026-12-06/q45/`: brief, report, diffs, review); reviewed read-only by Claude Opus
(`claude -p --model opus`; agy and vibe were out of quota). Tests: `docs/site/tests/test_tooling.py` (19,
standard library `unittest`, `python3 -m unittest discover -s docs/site/tests`) and `tools/test/type_audit.jl`
(6), both run by a new `tooling` job in `CI.yml`.

| finding | done | test |
|---|---|---|
| INF-H2 a | `Function` subtypes are no longer exempt from the audit (`tools/type_audit.jl`) | `Holder.fn::Fix1{…,Any}` listed |
| INF-H2 b | like-named closures numbered `[i]` in counter order, compared as numbers (`#f#9` before `#f#10`); `#1#2` → `closure anonymous` | three checks |
| INF-H2 c | submodules audited; extensions audited when the environment can load their triggers (skipped ones printed); CI and Weekly run the audit in the package's test environment | nested fixture; see below |
| INF-M1 | `Slow.yml` push paths: all of ImplicitSolvers, Mycelium, MyceliumLearning (ad-matrix runs their whole suites), the `src/` of LenticulumCore and Lenticulum, LenticulumCore's `test/support/` | reading |
| INF-M2a/b | `Docs.yml`: read-only by default; a `deploy` job with write permissions for pushes other than `dev` (master, dev-danielb, tags) and a read-only `docs` job for pull requests and `dev`, sharing the steps by a YAML anchor; the concurrency comment says what is replaced and what finishes | reading (`deploydocs` deploys only `devbranch` and tags, `docs/make.jl`) |
| INF-M3 | `gpu/benchmarks.jl` builds both CUDA schedules outside the timed expressions | reading (not run) |
| INF-M4 | not done: the ten keys need an A/A run on the CI runner (Q49) | — |
| INF-M5a | decision: the MathStruct Quartz stays on `main` (shared by several sites, followed on purpose); every build prints the commit (`unknown` without git), `QUARTZ_REF=<sha>` pins | unittest |
| INF-M5b | the build writes `Bibliography.md` into the staged content (`bib2vault.py` takes an output path); `bib2cff.py` and `zenodo.py` no longer run from the build (they stay explicit, AGENTS.md "Citations") | unittest; a full build left the tree clean |
| INF-M5c | extension notes `lib/*/ext/*.md` staged, links rewritten; `git_dates.py` dates them | unittest; `LenticulumForwardDiffExt.html` built |
| INF-M5d | README rewrite per link, external URLs untouched | unittest |
| INF-M5e | display-math lint skips fenced code (not inline triple-backtick code) and reads `> $$` | unittest (4 cases) |
| INF-M5f | the KaTeX summary always lists the files | unittest |
| INF-M6a–c | escaped aliases resolve, examples skipped, package roots from `lib/*.jl`, `benchmark/`, `gpu/`, `tools/` paths checked; `scratch/` ignored | unittest; 0 broken wikilinks, 11 missing paths (older, listed in the report) |
| INF-M7a/b | `deploy_vault.sh`: token passed as an `http.extraHeader` through `GIT_CONFIG_*`, never in the URL or `.git/config`; a rejected push fetches gh-pages, re-applies the vault and retries (3) | unittest (fake git) |
| INF-M8 | `gpu/GPU.yml` (commented out): `shell: bash`, `set -o pipefail` | reading |
| INF-L1a/b | Weekly: `JULIA_NUM_THREADS: auto`; a `changes` job routes a push to the jobs whose own files changed (schedule, dispatch, a new branch or a change of the workflow run all) | routing script run on mock pushes |
| INF-L2a | VariationalDiffusion's device tests moved to `test/device_arrays.jl` (fixtures in `test/predictor_fixtures.jl`), registered in `gpu/runtests.jl` (in its own process, from the VD test environment) | VD suite 1058/1058 with them; CUDA not run |
| INF-L2b | `Benchmarks.yml` adds the `origin/master` baseline only when it resolves | reading |
| INF-L3a–f | unclosed field or entry → `ValueError` naming the entry; `---` → em dash; `First Last`, particles, `Last, Jr, First` and brace groups as one token in `bib2cff.py`; zenodo docstring; abstract HTML-escaped (`quote=False`); family-only names | unittest; the real `refs.bib` gives byte-identical `Bibliography.md` and `CITATION.cff` |

The session's corrections of Codex's change before the review: it had moved the TikZ cache into Quartz's working
area (new renders would no longer reach the committed `docs/site/.tikz-cache/`), widened Weekly's push filter to
the core packages (off-path suites on nearly every push, against the workflow's purpose) and Slow's to whole
packages, and sorted closure counters as strings; all four reverted or fixed. Also found: the type audit of
Mycelium already failed on `dev-danielb` (`_EdgeSnapshot`, Q41, had no exception; two stale `_ResidualMemory`
rows); the exceptions are now exact.

Claude Opus's review (`REVIEW-from-claude.md`):

| # | finding | verdict | done |
|---|---|---|---|
| 1 | run as CI runs it (`--project=lib/<P>.jl`), the audit loads no trigger and audits no extension (34 of 34 skipped) | right (reproduced) | CI and Weekly run it in the test environment; there 13 remain skipped (LenticulumCore 5, Mycelium 3, MyceliumLearning 2, VariationalDiffusion's Reactant, Lenticulum's 2, which has no test environment): their triggers are indirect dependencies. Q49 |
| 2 | an unclosed field before another entry borrows the next entry's braces: entry lost, no error | right (failing test) | an unclosed entry raises |
| 3 | `bib2cff.py` splits brace groups at spaces (`Jan {Van der Merwe}`, `{Institut f{\"u}r Mathematik}`) | right (failing test) | brace-aware splitting |
| 4 | Slow's paths miss the Project.toml and tests of the ad-matrix packages | right (reading) | paths widened as in the table |
| 5 | `QUARTZ_DIR` without git aborts the build | right (failing test) | prints `unknown` |
| 6 | inline triple-backtick code opens a "fence" and turns the math lint off for the rest of the note | right (failing test) | a backtick fence's info string has no backtick |
| 7 | Docs concurrency comment omits PR cancellation and cross-group overlap | right (reading) | comment rewritten |

Gates (main checkout): the two tool suites; `tools/type_audit.jl --check` for all nine packages (package and test
environments); VariationalDiffusion's suite (1058/1058, Aqua, JET 190, ExplicitImports); `docs/site/build.sh` with
Quartz `4e13764` (444 pages, tree clean); `check_notes.py` (0 broken wikilinks); YAML parse of every workflow;
`bash -n`. Not run: any workflow on GitHub (the YAML anchor, the dynamic matrix, the job permissions), CUDA
(`gpu/runtests.jl`, `gpu/benchmarks.jl`), `deploy_vault.sh` against a remote, the Documenter build.

## Q46 (2026-12-18): theory notes

Done in the session, in [[Universal Approximation for Implicit Diffusion Learners]] and
[[RQ-002 Shift Deconvolution with Three or More Noise Draws]]; reviewed read-only by Codex (`gpt-6.2-sol`,
high effort; brief, diff, review and the numerical check in `../Lenticulum.jl-Review-2026-12-06/q46/`).

| finding | done | evidence |
|---|---|---|
| TH-M1a | the remark says the embedding is the model's (`predictor.jl`); the examples' features include $f = 1/2$, injective on $[0,1]$. A shipped embedding is backlog row F10 | reading |
| TH-M1b | §1 states $0 < \alpha_k \le 1$, $\sigma_k > 0$ at the node levels, where `VPSDE` meets it and that computed coefficients must meet it | reading; `FieldNodes` now refuses levels outside $(0,1]$ and nonpositive weights (below) |
| TH-M1c | §1 defines the $C^2$ and $C^1$ norms; Theorem 4's proof carries them, which shows a missed factor 2 (Lemma 1's hypothesis sums two terms): $2\beta\sum_k c_k \le \min\{\delta_0, \mu\eta/2\}$ | reading |
| TH-M1d | Lemma 1 treats a residual with no zero in $Q\times Y$ first ($\mu = 1$ by convention) | reading |
| TH-M1e | RQ-002 asks for $H$ on a neighbourhood of $K_s = \bigcup_j(K + s_j)$ and its norm there; the note's §3 likewise | reading |
| TH-M1g | RQ-002 records shifts $0,s,2s$ (slab solution with coefficients $(1,-1,0)$, linear growth) and $0,s,3s$ (no root of $1+z+z^3$ on the unit circle, a two-sided inverse bounded uniformly in $s$), and that a symbol zero alone does not force exponential growth | `rq002_check.py` (residuals at rounding level for $s = 0.1, 0.01$; root moduli 0.682 and 1.211) |

Codex's review (`REVIEW-q46-codex.md`), 11 points, all right on reading; points 2, 3, 4, 6, 7 and 11 are
older than Q46:

| point | right? | done |
|---|---|---|
| 1 `noisefree_nodes(n, t)` accepts $t = 0$; `VPSDE`'s $\alpha$ underflows for extreme rates | right (reading; `field_nodes` and a hand-built `FieldNodes` did not check either) | `FieldNodes` refuses a level outside $(0,1]$ and a weight that is not positive and finite; the note says the computed coefficients must meet the assumption. Test: VariationalDiffusion `runtests.jl`, "noise-free nodes over several levels (P10)" |
| 2 $W$ is a neighbourhood only relative to $Q\times\mathbb R^m$; empty $Q$ or $Y$ | right | stated; $Q$, $Y$ nonempty |
| 3 Lemma 2 for $q = 1$ or $\hat G = 0$; the noise-free formula dropped the rescaling ($\Psi(z) = z^2$ gave $U = \alpha^2 z^2$) | right (checked by hand) | both cases given; $E^\ast(u, t^\ast) = \Psi(u/\alpha^\ast)/c$ |
| 4 Theorem 4 differentiates an equality that held only on $K$ | right | the cutoff is $1$ on a neighbourhood of $K$ |
| 5 per-output error $\beta$ gives up to $\sqrt n\,\beta$ for the vector field | right | $\beta/\sqrt n$ per output; the norm-equivalence sentence limited to standard norms |
| 6 the slab bounds count steps across $K$, the recurrence crosses the forcing's support; $d \propto \sigma^\ast/\alpha^\ast$ | right | the width $L$ defined; the alternating bound in the support's diameter |
| 7 the unshifted shortcut fails for fixed nodes ($u^2 - a$ with shifts $0, \pm s$); "$C^4$ only if" overstated | right (checked by hand) | the shortcut qualified with the example; Lipschitz $D^3$ suffices |
| 8 RQ-002's opening bound assumes equal weights | right | amplification $\sum_{j\ne1}\gamma_j/\gamma_1$ |
| 9 the examples set the common weight to $1$ | right | the normalisation and its factor $1/\gamma$ stated |
| 10 the two-sided inverse can return a compactly supported $H$ | right | "need not be compactly supported" |
| 11 $\lvert s_j\rvert \asymp \sigma^\ast$ excludes a zero shift; "almost surely" needs a law | right | shift differences; draws with a density; antithetic draws with $0$ are commensurate |

Not checked: no second reviewer read the proofs; the rest of the note (§5–§6) was not re-read.

## Q48 (2026-12-21): off-path device and AD gaps

Implemented by Codex (`gpt-6.2-sol`, `../Lenticulum.jl-codex`, branch `codex/q48`) from a written
brief; reviewed read-only with inline diff by Claude Opus 5.5 (`agy`, `claude-opus-5-5-high`).

- **(a) Device `Diagonal` and `SubArray` in `_symmetric_part` (G4, G5):** `LenticulumCoreGPUArraysCoreExt`
  routes device `Diagonal`, strided `DeviceSubMatrix`, and nested `DeviceWrapped` (`Symmetric`/`Adjoint`/`Transpose`
  of device matrices and views) through device materialisation, uses `ifelse` on lazy ranges for `_matrix(::Diagonal)`
  (avoiding `0 * Inf = NaN` and `0 * NaN = NaN` off-diagonal), adds O(n) `_symmetric_logdet(::Diagonal)`,
  checks zero diagonals with `SingularException` in `_dense_inv` and `_symmetric_solve`, and moves host
  right-hand sides onto the device. Tests: `LenticulumCore/test/lp114.jl` (152 checks, including asymmetric
  views, non-SPD/singular/Inf/NaN diagonals, 1D vector adjoints/views, and random SPD oracles),
  `AlgebraicFactors/test/lp114.jl` (6), `AdversarialFactors/test/lp114.jl` (10).
- **(b) Zygote through `_flatten_active` on device parameter trees:** `_flatten_active_tree` drops empty
  parts before calling `_on_device` so empty `(;)`/`()` branches never copy host `Float64[]` onto the device;
  `LenticulumCoreGPUArraysCoreChainRulesExt` adds `rrule`s for `_on_device` (`AbstractArray` with `ProjectTo`
  on host leaves and `_host_values` for wrapped device cotangents, and `Diagonal`) and `_matrix(::Diagonal)`.
  Tests: `LenticulumCore/test/lp114.jl` (32 checks), and `ImplicitLayers/test/device_arrays.jl:533`
  (`LP-002 device parameter trees with empty branches`, 28/28, previously failing on `dev-danielb`).
- **(c) Unified flow-time promotion on host and device (C3, C4):** **decision:** wider-wins promotion on
  both host and device, matching Q4. Omitted default `tspan` still resolves at the state's primal real float
  type (`_factor_times`); `_flow_times` promotes explicit endpoints with the state's primal real float type
  on host and device (the device-only narrowing override in `ImplicitLayersGPUArraysCoreExt` is removed, so
  `(1.0, 1.00000001)` on a Float32 `JLArray` widens to Float64 instead of collapsing to zero length; write
  Float32 spans for Float32 device flows). SciML (`OrdinaryDiffEqExt`, `SciMLSensitivityExt`) promotes the
  initial state (and narrower flat `θ` in `SciMLSensitivityExt` to `u_init`'s primal real float type) and
  widens narrower RHS outputs. Tests: `ImplicitLayers/test/lp114.jl` (32 checks across Tsit5, ImplicitMidpoint,
  ForwardDiffSensitivity, Zygote, ForwardDiff, zero-length spans, and JLArrays); `device_arrays.jl` lines 140
  and 512 updated to typed `(T(…), T(…))` spans.
- **(d) Wrapped device arrays in `_check_hvp_device` (G6):** `_device_leaf` in `LenticulumCore/src/device_arrays.jl`
  unwraps `Hermitian`, triangular wrappers, `ReshapedArray`, `PermutedDimsArray`, `ReinterpretArray`,
  `Bidiagonal`, `SymTridiagonal`, and `Tridiagonal` (statically inferred as `nothing` on host; `:ReshapedArray`
  and `:ReinterpretArray` listed in `LenticulumCore/test/explicit_imports.jl`), and `ImplicitLayers._check_hvp_device`
  delegates directly to `_device_leaf`. Tests: `LenticulumCore/test/lp114.jl` (32), `ImplicitLayers/test/lp114.jl` (36).
- **(e) Enzyme `stop_gradient` (C6):** new weak dependency `EnzymeCore = "0.8"` and extension
  `LenticulumCoreEnzymeCoreExt` implementing native `EnzymeRules.forward`, `augmented_primal`, and `reverse`
  for `stop_gradient` with fresh independent zero return shadows. Tests: `LenticulumCore/test/lp114.jl` (76 checks
  across Reverse, Forward, runtime activity, batched reverse/forward, beliefs, and inline mixed mutable+active structs).

Claude Opus 5.5's review (read-only, diff inline):

| # | finding | verdict | done |
|---|---|---|---|
| M1 | Enzyme `MixedDuplicated` return shadow (`Ref` vs bare) and direct-call test | half / upstream Enzyme limit: Enzyme passes `RT = Duplicated` with `x = MixedDuplicated` (`customrules.jl:1137–1155`); inline width-1 `g(v, s)` passes Reverse and Forward end-to-end; batch width 2 hits an upstream Enzyme 0.13.221 `AssertionError: n_shadow_roots == n_primal_roots + 1` before our rule runs | added end-to-end Reverse/Forward mixed-struct test; removed fragile 6-param `RevConfig` test (also L4); recorded upstream batch-mixed limit in `parameter_tree.md` |
| M2 | `SciMLSensitivityExt` skips widening Float32 `θ` when `u` is Float64; outer ForwardDiff over Float32 `ps` | part 1 right (`Zygote.gradient` threw `TypeNotConstantError`); part 2 not reproduced (`ForwardDiff.derivative` already Float64 within `1e-11`) | dropped `eltype(u_init) !== eltype(u)` guard; widen `θ` to `promote_type(eltype(θ), T_primal)` unconditionally; added regression tests |
| M3 | device `Diagonal` `_dense_inv` / `_symmetric_solve` / `_matrix` on zero/Inf/NaN diagonals | right (zero diagonal returned `Inf` with off-diagonal `NaN` from `0 * Inf`, no `SingularException`) | `ifelse` in `_matrix(::Diagonal)`, `SingularException` on zero diagonal in `_dense_inv` and `_symmetric_solve`, tests for `[-1,2]`, `[0,2]`, `[Inf,1]`, `[NaN,1]` |
| M4 | `_flow_times` using `stop_gradient` might leave Duals | not reproduced (`LenticulumCoreForwardDiffExt.stop_gradient` strips all dual layers; derivative and Hessian both see `Float64`) | no code change; added regression test |
| M5 | breaking change: explicit Float64 spans now widen Float32 GPU flows | deliberate design (Q48(c)) | added `:threaded`/`:fixed` device `flow_forward` widening test; fixed stale `flow.md:234` |
| L1 | `_on_device` `rrule` host projection, wrapped device `Δ` | right (Float64 `Δ` on Float32 host returned Float64; `Symmetric` returned `Matrix`) | `ProjectTo(x)` + `_host_values(Δ)` on host branch; tests added |
| L2 | `_on_device` `rrule` (`Diagonal`) primal rebuilt; untested (`_matrix` Zygote unfusion hit `BitMatrix` in `JLArray` kernel) | right | primal via `_on_device`; added `rrule` for `_matrix(::Diagonal{<:Any,<:AbstractGPUArray})`; tests for `.diag` and dense cotangents |
| L3 | `stop_gradient` aliasing / mutation | known contract (copying would regress Q12 budgets) | documented "result may alias `x`; do not mutate it" in docstring |
| L4 | fragile 6-param `RevConfig` constructor in test | right | removed with M1 test replacement |
| L5 | `_device_leaf` misses `Tridiagonal`, `SymTridiagonal`, `Bidiagonal` | right (`Tridiagonal` returned `nothing`) | added all three plus `Base.ReinterpretArray`; tests in Core and ImplicitLayers HVP |
| L6 | zero-length widened spans in built-in integrators | not reproduced (`Euler`, `RK4`, `integrate_with_divergence`, `Tsit5` all return `Float64`) | no code change; test added |
| L7 | `_flow_times` on abstract eltype (`Real[1.0]`, `Any[1.0]`) | `Real[1.0]` worked; `Any[1.0]` would fail `zero(Any)` | guarded `eltype(u) <: Number ? ... : Float64`; `Any[1.0]` test added |
| L8 | host Float64 state + narrower Float32 span promotes to Float64 | intended (unified wider-wins rule) | documented in `flow.md` |
| L9 | host `B` in device `Diagonal` `_symmetric_solve` hits `strict_jlarrays` | right (reproduced under `strict_jlarrays.jl`) | `_on_device(A.diag, B)` in `_precision_solve` and `_symmetric_solve`; test added |
| L10 | nested `Symmetric(view(JLArray(M), 1:2:3, 1:2:3))` scalar-indexes | right (reproduced) | widened `DeviceWrapped` and `_matrix(::Symmetric)` to `DeviceMatrix2D`; preserved 1D `Adjoint`/`Transpose` (caught by `Lenticulum` `m_step` device gate) + 1D/2D `SubArray` |
| L11 | dense `_symmetric_part(::Diagonal{GPU})` cost | by design (matches host contract; direct `_symmetric_logdet` stays O(n)) | noted in `device_arrays.md` |

Gates (main checkout, `~/.cache/lenticulum/q48/`, `LENTICULUM_DEVICE_TESTS=true`, `JULIA_NUM_THREADS=auto`):
`LenticulumCore` (final, after the 1D `Adjoint` restoration: Q48 292/292, Aqua 11, JET 188, ExplicitImports 6),
`Lenticulum` fast+device (final: Q12 10, JET 136+7, Aqua 11, ExplicitImports 6), `AdversarialFactors`,
`AlgebraicFactors`, `ImplicitLayers` (all 13/13 device testsets, Q48 68/68), `Mycelium`, `MyceliumLearning`,
`VariationalDiffusion` all pass; `tools/type_audit.jl --check` passes for `LenticulumCore` (with Enzyme, JLArrays,
Zygote loaded) and `ImplicitLayers`. Not run: `Lenticulum` slow tier, CUDA (`gpu/runtests.jl`), docs builds,
`bench/smoke.jl`, and the six non-Lenticulum downstream suites were not re-run after the 4-line 1D `Adjoint`
restoration in `LenticulumCoreGPUArraysCoreExt.jl` (which restored the pre-Q48 signature and passed both
`LenticulumCore` and `Lenticulum`).

## Q49(b) (2026-12-21): type audit of indirect and isolated extensions

Implemented directly in the session and reviewed read-only (plus a second recheck pass after fixes) by Codex (`gpt-6.2-sol`, low effort; briefs, diffs and reviews in `~/.gemini/antigravity-cli/brain/48f06cb6-f2d3-474e-90aa-f25c51e2a26e/scratch/q49b-review/`). All 35 extensions across the 9 packages are now auditable and gated:

- **`tools/type_audit.jl`**: resolves extension triggers by UUID from the target package's `[weakdeps]`/`[deps]` via `Base.PkgId`, `Base.locate_package` and `Base.require(pkgid)` (falling back to `Base.identify_package` only when no UUID is declared), so indirect dependencies in the active `Manifest.toml` activate extensions (eliminating the 10 skipped indirect-trigger extensions in `LenticulumCore`, `Mycelium`, and `MyceliumLearning`, and removing `ImplicitLayers`'s reliance on transitive loading). Adds `--require-all-extensions`, `--allow-skip NAME` and `--require-extension NAME` with validation against declared extensions, and excludes exceptions prefixed by a skipped extension name from stale-exception checks in partial environments.
- **`tools/type_audit_exceptions.toml`**: records the one erased field found in the previously unaudited extensions: `VariationalDiffusionReactantExt.Compilation.program::Any` (compiled Reactant/XLA executable cached per argument shape behind a per-entry lock).
- **`lib/Lenticulum.jl/test/Project.toml` & `lib/Lenticulum.jl/Project.toml`**: migrates `Lenticulum` from legacy `[extras]`/`[targets]` to `[workspace] projects = ["test"]` + `test/Project.toml` (matching all 8 sibling packages in `lib/`), so `CI.yml` audits `Lenticulum` in its test environment and loads both `LenticulumChainRulesCoreExt` and `LenticulumForwardDiffExt`.
- **Workflows & GPU runner**: `CI.yml` runs `--require-all-extensions` (allowing only `LenticulumCoreCUDAExt` on `LenticulumCore` and `VariationalDiffusionReactantExt` on `VariationalDiffusion`); `Weekly.yml` runs `--require-all-extensions` on the three off-path packages, adds `--require-extension VariationalDiffusionReactantExt` to the `reactant` job, and triggers on `tools/type_audit.jl` and `tools/type_audit_exceptions.toml`; `Slow.yml` watches `lib/Lenticulum.jl/test/Project.toml`; `gpu/runtests.jl` (when `:LenticulumCore` is selected) and `gpu/GPU.yml` run `--require-extension LenticulumCoreCUDAExt`.
- **Tests**: `tools/test/type_audit.jl` expanded from 6 to 59 checks (CLI parsing, exception/skip gating, UUID isolation, and a real `mktempdir()` end-to-end indirect-trigger extension test covering single, absent, and partial multi-trigger extensions plus `--check` + strict gating).

Codex (`gpt-6.2-sol`) review triage (4 findings + test-coverage notes; all fixes rechecked cleanly in a second read-only pass):

| # | finding | verdict | done |
|---|---|---|---|
| 1 | `LenticulumCoreCUDAExt` audit is only in commented-out `gpu/GPU.yml`, not in an active workflow or local GPU runner | right | added `Type audit (LenticulumCoreCUDAExt)` testset to `gpu/runtests.jl` and documented the standalone command in `gpu/GPU.yml`; CUDA remains local-only per maintainer decision (2026-11-25), so CPU CI still allows skipping it |
| 2 | `trigger_pkgid` fell back to `Base.identify_package(name)` when a declared weakdep UUID was absent, risking wrong-UUID substitution and breaking `--allow-skip` | right | return `nothing` immediately when a declared UUID is absent; fall back to name lookup only when undeclared; 3 regression assertions added |
| 3 | a skipped extension's prefix could hide a stale exception for a same-named ordinary submodule | right (structural limit) | recorded here: no package in this repository has a submodule sharing an extension's `<Pkg><Trigger>Ext` name, and changing the TOML key format would break existing keys |
| 4 | pushes editing only `tools/type_audit.jl` or `tools/type_audit_exceptions.toml` did not trigger `Weekly.yml` (`weekly` and `reactant` audits) | right | added both files to `Weekly.yml` `push.paths` and `changed()` (verified with the Bash selector) |

Gates (main checkout): `tools/test/type_audit.jl` (59/59 on Julia 1.13.1 and 59/59 on Julia 1.12.7); strict `tools/type_audit.jl --check` sweep across all 9 packages + `lib/VariationalDiffusion.jl/test/reactant` (`VariationalDiffusionReactantExt`) + `gpu` (`LenticulumCoreCUDAExt`) — all 35 extensions audited and passing; `Lenticulum` fast suite via `Pkg.test()` on the new `test/Project.toml` workspace (`~/.cache/lenticulum/q49b/Lenticulum.log`: all testsets incl. Aqua 11/11, ExplicitImports 6/6, AD matrix 51/51 + 21 broken pass); `docs/site/tests` (19/19); workflow YAML parse; `check_notes.py` (0 new issues). Not run: `Lenticulum` slow tier (no `src/` or `ext/` changed), CUDA hardware execution (`gpu/runtests.jl`; the standalone `gpu` type audit passed on CPU), workflows on GitHub, docs builds, `bench/smoke.jl`.

## Not done

Q49(a) (INF-M4: CI `Benchmarks` A/A run for the ten benchmark keys; requires pushing/triggering the workflow on GitHub). The 14 items not reproduced are recorded as such and get no change. Of the probes,
the session reran three files; the rest is Codex's evidence. VD-M4's Reactant runtime and LT-L1's
throughput after Q28 were not probed. Nothing was run on CUDA.
