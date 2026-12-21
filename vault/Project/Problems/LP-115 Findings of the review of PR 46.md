#open-problem

> **Status: resolved (2026-12-21; superseded on `dev-danielb`).** Review of GitHub PR #46
> (`backlog-f9-f10-generative` → `master`, commit `f1976de4c`, 2026-12-18), which proposed adding
> state-dependent switching gates (`F9`) and a nonlinear latent switching factor (`F10`) to the
> feature backlog. Independent read-only reviews by Astra 6.3 (`gpt-6.3-astra`), Claude Opus 5.5
> (`claude-opus-5-5-high`), and the orchestrator (Gemini Neon) converged on superseding PR #46 on
> `dev-danielb`, lifting the underlying triad question (energy + sense-(3) relation + generation)
> into [[RQ-009 Calibrated Samples from an Energy in Every Polarity]], and adding gated
> experiment-first rows `F11`–`F14` to [[Backlog F Families]].
> Related: [[RQ-009 Calibrated Samples from an Energy in Every Polarity]], [[Backlog F Families]],
> [[Three Senses of Implicit]], [[Switching Constraint Factors]],
> [[Why Learned Relations Do Not Collapse]], [[LP-022 Constraint factors are normalised in their residual, not their channels]].

> Sources: verbatim diff and metadata of GitHub PR #46 (`f1976de4c`, 2026-12-18); independent
> read-only analyses by Astra 6.3 and Claude Opus 5.5 (2026-12-21); hand verification of the
> analytical identities in the orchestrator session. No code or Julia probes were run; numerical
> reproduction of the analytical findings is gated on `F11`–`F14`.

**Problem.** PR #46 targeted `master` with two backlog rows (`F9`, `F10`) proposing new implicit
generative factors. Before merging or rebasing it onto `dev-danielb`, both its bookkeeping and the
mathematical semantics of its two candidates needed verification.

| # | finding | verdict | what was done | verification |
|---|---|---|---|---|
| F1 | **Branch and ID collisions:** PR #46 targets `master`; on `dev-danielb`, `F9` (`F9a`–`F9f`, Energy-Based Reasoners) and `F10` (sinusoidal time embedding) are already assigned, and `CI/lib/Lenticulum.jl` failed on PR #46 | confirmed by inspection of `Backlog F Families.md` and `gh pr view 46` | superseded on `dev-danielb` starting at `F11` (PR left for Daniel to close on GitHub) | repo inspection |
| F2 | **PR-F9 conflates three incompatible models:** a directed normalised gate $g_k(x_{\mathrm{in}})$ has a tractable conditional density (not sense (1) of [[Three Senses of Implicit]]) and loses closed-form reverse messages; an undirected unnormalised gate $w_k(x)$ is an EBM with no direct sampler, infinite standalone normaliser $Z$ whenever $\ker(A) \neq \{0\}$, and LP-022 collapse mode (3); log-linear tilts inside $\operatorname{row}(A)$ reduce algebraically to `SwitchingConstraintFactor` and quadratic tilts to `RegimeFactor` | proved analytically (checked by hand) | separated directed vs undirected gates in [[RQ-009 Calibrated Samples from an Energy in Every Polarity]] §"What is known" (O7) and revised experiment row `F13`; added clarifying note in [[Three Senses of Implicit]] | analytical proof; numerical limit checks gated on `F13` |
| F3 | **PR-F9 experiment (b) is misspecified:** `SwitchingConstraintFactor` shares $A$ across outcomes (parallel hyperplanes) and cannot fit E1's crossing lines with $K = 2$ regardless of gates; `RegimeFactor` already matches EM on E1 to $2.0 \cdot 10^{-8}$ (`regime_lines.md`); `GibbsSampler` requires closed-form messages for $x \mid k$, which non-log-quadratic gates lack | confirmed against `switching.md` §5, `regime_lines.md`, and `sampling.md` | replaced with matched parallel-line and gated-E1 benchmarks against `RegimeFactor` in `F13` | repo inspection |
| F4 | **PR-F10 sampler disagrees with its Boltzmann law (coarea & Jacobian mismatch):** drawing $(z, k, \varepsilon)$ and solving $r_\theta(x, z) = b_k + \varepsilon$ misses the branch Jacobian $\lvert\det \partial_x r_\theta\rvert^{-1}$, the residual-space volume $S(v, z) = \sum_j J_j^{-1}$, and the latent tilt $Z_k(z)$; for $m < n$ solving is underdetermined along the $(n-m)$-dimensional fibre and depends on the gauge $r \mapsto \varphi r$. Unweighted solve-sampling is exact for polarity $F$ ($\lvert F\rvert = m$) iff the energy is polarity-dependent ($E_B - \log\lvert\det \partial_{x_F} r_\theta\rvert$, `F8`) | proved/derived analytically (checked by hand on 1-D cubic, warped circle, D-curve, and importance-weight identity $W = R/\lvert\det \partial_{x_F} r_\theta\rvert$) | recorded in [[RQ-009 Calibrated Samples from an Energy in Every Polarity]] (O1–O2), noted on `F8`, and turned into no-learning oracle experiment `F11(a)` before any latent factor (`F14`) | analytical derivation; numerical reproduction pending in `F11(a)` (per `AGENTS.md`, remains an unverified claim until `F11(a)` runs it) |
| F5 | **PR-F10 training collapses and references unbuilt dependencies:** minimising free energy on $E = \tfrac12\lVert r_\theta(x,z) - b_k\rVert_{Q^{-1}}^2$ collapses to $r_\theta \equiv b_k$ ([[LP-022 Constraint factors are normalised in their residual, not their channels]]); experiment (b) asks F2 for branch calibration it does not measure yet; experiment (c) compares against `F4a`–`F4g`, none of which is implemented | confirmed against `Why Learned Relations Do Not Collapse.md`, `calibration.md`, and `Backlog F Families.md` | extended `F2` with the D-curve and branch-share metric, gated learned baseline (`F11(b)`) and clean-energy comparison (`F12`) ahead of the conditional latent-switching row (`F14`), and linked `L13`–`L16` | repo inspection |

**Leaning / resolution.** PR #46 is superseded without merging. Its central question—when one
exposed energy yields calibrated samples across every query polarity—is tracked in
[[RQ-009 Calibrated Samples from an Energy in Every Polarity]], with conditional experiment rows
`F11`–`F14` in [[Backlog F Families]]. Nothing in `lib/` was changed; no Julia tests were run.
