#problem

> **Status: closed (2026-12-21).** Q28 (plain-Julia Cholesky factorisation, solves, inverses,
> log-determinants and triangular inverses for small CPU `Float32`/`Float64` matrices without
> OpenBLAS contention) was implemented in the session (Gemini Neon) and reviewed independently by
> two other model families: OpenAI (`gpt-6.3-astra`, with Julia probes, followed by a recheck on
> `gpt-6.2-sol`) and Anthropic (`claude --model opus`, read-only, followed by a recheck on
> `claude --model sonnet` with a Julia probe). Every reproduced finding was fixed with regression
> tests in `lib/LenticulumCore.jl/test/small_cholesky.jl`.
> Related: [[Backlog Done 2026-12]] (Q28), [[small_cholesky]], [[Thread Safety]],
> [[LP-112 Findings of the review of Q10a|LP-112]].

> Sources: OpenAI Codex `gpt-6.3-astra` (independent review with Julia 1.13.1 probes, 10 findings
> F1–F10) and `gpt-6.2-sol` (independent recheck with Julia probes, 3 residual items); Anthropic
> Claude Code CLI `opus` (independent read-only review, 9 findings M1–M3, L1–L6) and `sonnet`
> (independent recheck with Julia probe, 2 residual items); raw review logs in session private
> scratch; code: `lib/LenticulumCore.jl/src/small_cholesky.jl`,
> `lib/LenticulumCore.jl/src/device_arrays.jl`, `lib/LenticulumCore.jl/src/gaussian_belief.jl`,
> `lib/LenticulumCore.jl/src/energy.jl`,
> `lib/LenticulumCore.jl/ext/LenticulumCoreChainRulesCoreExt.jl`,
> `lib/LenticulumCore.jl/test/small_cholesky.jl`, `lib/Mycelium.jl/src/plates.jl`,
> `lib/Mycelium.jl/src/gaussian.jl`, `lib/Mycelium.jl/src/overlay.jl`,
> `lib/Lenticulum.jl/src/constraint.jl`, `lib/Lenticulum.jl/src/gaussian.jl`,
> `lib/Lenticulum.jl/src/switching.jl`, `lib/Lenticulum.jl/src/regime.jl`.

## Findings — OpenAI review (`gpt-6.3-astra`)

| # | severity | finding | right? | what was done | test |
|---|---|---|---|---|---|
| F1 | high | Singular matrices (e.g. `fill(2.0, 2, 2)`) round to a tiny positive Cholesky pivot and bypass the fallback in `_symmetric_solve`, `_symmetric_inv` and `_symmetric_logdet` (returning `±2.25e15` / `-34.66` instead of `SingularException` / `-Inf`) | right (reproduced) | Added scale-invariant `_well_conditioned_cholesky(C, A)` requiring $U_{ii} > \sqrt{4n\,\varepsilon_T}\sqrt{A_{ii}}$; helpers fall back to `A \ b` / `logdet(A)` / `Matrix(inv(Symmetric(A)))` when it fails (also see M3) | `test/small_cholesky.jl`, "Q28 review regressions (Codex F1–F9)" |
| F2 | high | Above `_SMALL_CHOLESKY_MAX = 24`, delegated OpenBLAS `potrf` returns `info = 0` on `NaN` diagonal pivots, violating the `SmallCholesky` contract | right (reproduced for `n = 25, 32`) | Scan `A[i, i] > 0` up to `info == 0 ? n : info - 1` after the `n > 24` LAPACK call and return the first invalid pivot index | `test/small_cholesky.jl`, F2 (`n = 24, 25, 32`, `Float64`/`Float32`, NaN before negative pivot) |
| F3 | medium | Reverse-mode rules for `_small_cholesky*` apply the successful Cholesky pullback to a failed `check = false` factorisation when given an active cotangent | right (reproduced) | Check zero/`nothing` cotangent first (returning `ZeroTangent()` so inactive branches like fallback ternaries still differentiate), then throw `PosDefException(info)` on active differentiation through a failed factor | `test/small_cholesky.jl`, F3 (active failure throws, indefinite `_symmetric_inv` fallback differentiates) |
| F4 | medium | `ldiv!(C, b)` when `b` aliases `C.factors` overwrites `U` in place and returns a wrong answer | right (reproduced) | Reject overlapping storage via `_shares_storage` before mutating `b` (extended in recheck to cover `vec`/`reshape`/`view(reshape(...))` via `parent` + `DenseArray` byte-range check, avoiding non-public `Base.mightalias`) | `test/small_cholesky.jl`, F4 (views, `vec`, `reshape`, `view(vec(...))`, `C.U` unchanged) |
| F5 | medium | `C \ b_dev` / `ldiv!(C, b_dev)` hit scalar indexing on a device RHS, and `_symmetric_solve(host_A, b_dev)` fell back to `A \ b` and returned a host array | right (reproduced with `JLArrays.allowscalar(false)`) | `\` and `ldiv!` on `SmallCholesky` reject device RHS (`_device_leaf(b) !== nothing`) with `ArgumentError`; `_symmetric_solve` adapts host `A` onto `b`'s device via `_on_device` | `test/small_cholesky.jl`, F5 (all four rejections + `JLArray` solve) |
| F6 | medium | Structural `Tangent{UpperTriangular}` / `Tangent{LowerTriangular}` / `Tangent{Adjoint}` cotangents failed `Matrix(D)` in `getproperty`, `_triangular_inverse` and `_lower_matrix` rrules | right (reproduced) | Added `_dense_cotangent` unwrapping `Thunk`, `ZeroTangent`, `NoTangent`, `Tangent` (with `:data`, `:parent`, or empty `Tangent{...}()`), and `Adjoint`/`Transpose` | `test/small_cholesky.jl`, F6 (direct `CRC.rrule` checks incl. thunked, nested and empty `Tangent`) |
| F7 | medium | `_cholesky_pivots(::SmallCholesky)` mutated a fresh vector with no `rrule`, breaking Zygote differentiation | right (reproduced) | Added `rrule(::typeof(_cholesky_pivots), C::SmallCholesky)` placing the cotangent on the diagonal of `factors` | `test/small_cholesky.jl`, F7 (Zygote vs ForwardDiff in `Float64`/`Float32`) |
| F8 | low | `.factors` primal copies the inactive lower triangle for `Matrix` input while the pullback zeros it; other paths leave it uninitialised | right (contract gap) | Documented `SmallCholesky.factors` as internal storage whose strict lower triangle is unspecified; mathematical callers use `.U`/`.L` | docstring in `small_cholesky.jl`, `small_cholesky.md` |
| F9 | low | `_symmetrise_upper` overflowed on opposite-sign `floatmax` off-diagonals (`-h - h`) | right (reproduced) | Sign-aware midpoint (`a + (b - a) / 2` for same sign, `(a + b) / 2` for opposite sign) in both `_symmetrise_upper` and `_precision_isproper` ($n = 2$) | `test/small_cholesky.jl`, F9 (`Float64`/`Float32`) |
| F10 | low | `small_cholesky.md` overstated the crossover ("every operation through $d = 24$") relative to the sampled table and wide-RHS delegation | right (note overstatement) | Scoped the note strictly to the sampled dimensions and explicitly documented the `5 <= n <= 24, m > 24` BLAS3 `trsm` delegation | `small_cholesky.md` |

## Findings — Anthropic review (`claude --model opus`)

| # | severity | finding | right? | what was done | test |
|---|---|---|---|---|---|
| M1 | medium | `_symmetric_solve` and `_symmetric_logdet` read only the upper triangle of a plain `Matrix`, diverging from `A \ b` / `logdet(A)` on asymmetric inputs and switching gradient convention with conditioning | right | Guarded both helpers with `LinearAlgebra.issymmetric(A)` before taking the Cholesky path, and used `_small_cholesky_sym(A)` so the symmetric part is differentiated cleanly on symmetric matrices. Note: on an unstructured `Matrix` that happens to be symmetric at the primal point with $w \neq b$, Zygote differentiates the symmetric Cholesky path while ForwardDiff on `Matrix{Dual}` takes the generic `A \ b` fallback (symmetric parameterisations match; recorded in `small_cholesky.md`) | `test/small_cholesky.jl`, "Q28 review regressions (Claude M1, M3, L2)" |
| M2 | medium | Cross-package callers of `_symmetric_cholesky`, `_chol`, `_precision_factor`, `_improper_check` might rely on `Factorization` methods not defined on `SmallCholesky` (not searched by reviewer) | not a defect (checked) | Grepped all `lib/*/src` and `lib/*/ext` callers: every caller uses only `\`, `ldiv!`, `inv`, `logdet`, `issuccess`, `.U`, `.L`, `_triangular_inverse`, `_lower_matrix`, `_cholesky_pivots` — zero missing methods | all package suites |
| M3 | medium-low | First version of `_well_conditioned_cholesky` compared `min(U_ii) / max(U_ii)`, which depends on diagonal scaling and rejected `Diagonal(Float32[1f-4, 1f4])` | right | Replaced with scale-invariant per-column pivot check $U_{ii} > \sqrt{4n\,\varepsilon_T}\sqrt{A_{ii}}$ | `test/small_cholesky.jl`, M3 (wide-scale diagonal SPD accepted, scaled rank-1 rejected) |
| L1 | low | `_symmetric_inv` changed return type from `Symmetric` to `Matrix` (not searched by reviewer) | intentional (checked) | Required for concrete return type across fast and fallback paths (avoiding a JET regression in `NonlinearFactor`); grepped all callers across `lib/` and verified none reads `.uplo` or dispatches on `Symmetric` | `Lenticulum/test/jet.jl`, all package suites |
| L2 | low | `\` rrules returned dense promoted RHS cotangents without `ProjectTo(b)` | right | Wrapped vector and matrix RHS cotangents in `ProjectTo(b)(w)` / `ProjectTo(B)(W)` | `test/small_cholesky.jl`, L2 (Float32 RHS with Float64 factor, `Diagonal` RHS) |
| L3 | low | `_symmetrise_upper` (sign-aware midpoint) and `_symmetric_part` (`A .+ (A' .- A) ./ 2`) can differ in the last ULP for opposite-sign off-diagonals; stale comment in `gaussian_belief.jl` | right | Updated comments in `gaussian_belief.jl` and `small_cholesky.md` (`_symmetric_part` stays `A .+ (A' .- A) ./ 2` to keep `test/i18.jl` bitwise identical) | `test/i18.jl`, `test/small_cholesky.jl` |
| L4 | low | `_split_moments` still runs `isproper(b)` before `_mean_cov(b)` (2 factorisations instead of 3) | accepted perf note | `_precision_isproper` is 0-alloc at $n \le 2$ (where Gibbs $d = 2$ sits) and keeps the improper/device fallback clean | `bench/gibbs_profile.jl` |
| L5 | low | Matrix RHS with $5 \le n \le 24$ and $m > 24$ delegates to BLAS3 `trsm` | accepted perf note | Documented in `small_cholesky.md` | — |
| L6 | low | Test gaps: AD on `_symmetric_*` helpers, `_well_conditioned_cholesky` fallback, failed-factor AD, `@allocated` inside typed loop | right | Added regression tests for all three AD/fallback cases and extracted `_alloc_isposdef`/`_alloc_precision_isproper` function barriers for the 0-alloc assertions | `test/small_cholesky.jl` |

## Findings — Independent rechecks (`claude --model sonnet`, `gpt-6.2-sol`)

| # | reviewer | finding | right? | what was done | test |
|---|---|---|---|---|---|
| R1 | Claude Sonnet | On Julia 1.13, `vec(A)` and `reshape(A, ...)` create a distinct `Array` over the same `Memory`, so `parent`-chain identity in `_shares_storage` missed them | right (reproduced) | Replaced `_shares_storage` with `parent` unwrap plus `DenseArray` pointer/byte-range overlap (`UInt(pointer(...))` + `sizeof(...)`), avoiding non-public `Base.mightalias` | `test/small_cholesky.jl`, F4 (`vec`, `reshape`) |
| R2 | Codex `gpt-6.2-sol` | `view(reshape(C.factors, ...), 1:n)` bypassed `_shares_storage` when only `parent` or direct `DenseArray` was checked | right (reproduced) | Unwrap `parent` iteratively before the `DenseArray` byte-range check so views of reshaped arrays are caught too | `test/small_cholesky.jl`, F4 (`view(vec(C.factors), 1:2)`) |
| R3 | Claude Sonnet & Codex `gpt-6.2-sol` | Guarding `_symmetric_solve`/`_symmetric_logdet` with `_nearly_symmetric` threw on rectangular matrices (`A \ b` succeeded before) and admitted `[1e8 0; 1 1]` inside the $3.5 \times 10^{-4}$ global tolerance | right (reproduced) | Switched both guards to `LinearAlgebra.issymmetric(A)` (returns `false` on rectangular matrices and requires exact symmetry) | `test/small_cholesky.jl`, M1 (`A_rect`, `A_skew_scale`) |
| R4 | Codex `gpt-6.2-sol` | Empty `Tangent{typeof(C.U)}()` fell through `_dense_cotangent` to `Matrix(D)` and threw `MethodError` | right (reproduced) | Return `ZeroTangent()` when `isempty(b)` on the backing `NamedTuple` of a `Tangent` | `test/small_cholesky.jl`, F6 (`backU(Tangent{typeof(yU)}())`) |

## Gates (2026-12-21, Julia 1.13.1, `JULIA_NUM_THREADS=auto`, `LENTICULUM_DEVICE_TESTS=true`)

Logs in `~/.cache/lenticulum/q28/`:

- `LenticulumCore`: passed (`LenticulumCore-final4.log`; 1,502 `SmallCholesky` assertions, `Aqua` 11/11, `JET` 188/188, `ExplicitImports` 6/6, device tests).
- `Mycelium`: passed (`Mycelium-final3.log`; 7 newly unblocked Enzyme/Mooncake AD rows, `Aqua` 11/11, `JET` 245/245, `ExplicitImports` 6/6, device tests).
- `MyceliumLearning`: passed (`MyceliumLearning-final.log`; `Aqua` 11/11, `JET` 38/38, `ExplicitImports` 6/6, device tests).
- `Lenticulum`: full fast + slow + device suite passed every testset (`Lenticulum-all-final2.log`; `eltypes.jl` 2,518/2,518, `ad_matrix.jl` 170 Pass / 53 Broken / 0 Fail with 9 newly unblocked Enzyme/Mooncake rows, `Aqua` 11/11) except one stale explicit import (`cholesky` at `lib/Lenticulum.jl/src/Lenticulum.jl:45`, now unused after Q28). After removing that import, `aqua.jl` (11/11), `explicit_imports.jl` (6/6), `allocations.jl` (10/10), `jet.jl` (21 + 136 + 7 = 164/164) and strict `type_audit.jl` all passed.
- `VariationalDiffusion`: passed (`VariationalDiffusion-final.log`; `Aqua` 11/11, `JET` 190/190, `ExplicitImports` 6/6, device tests).
- `AdversarialFactors`: passed (`AdversarialFactors-final.log`; `Aqua` 11/11, `ExplicitImports` 6/6, device tests).
- `AlgebraicFactors`: passed (`AlgebraicFactors-final.log`; `Aqua` 10/10, `ExplicitImports` 6/6, device tests).
- `ImplicitLayers`: passed (`ImplicitLayers-final.log`; `Aqua` 11/11, `ExplicitImports` 6/6, device tests).
- Strict `tools/type_audit.jl --check --require-all-extensions`: passed on `LenticulumCore` (`--allow-skip LenticulumCoreCUDAExt`), `Mycelium`, and `Lenticulum` (0 new erased fields).
- Quiet benchmarks (Ryzen 7 7800X3D, `BLAS.set_num_threads(1)`): `parallel_flooding_quiet_all.log` (1/2/4/8 threads, 0 LAPACK samples on 8-thread profile; 8-thread dynamic speedup 2.94–3.33× over serial) and `gibbs_quiet.log` ($T = 25, 50, 100, 200$: −16 to −22% time, −19% bytes, `cholesky` 0.0%).
- Vault checks: `python3 docs/site/check_notes.py` (0 broken wikilinks), `python3 -m unittest discover -s docs/site/tests -v` (19/19), `NPM_CONFIG_CACHE=/tmp/npm-cache docs/site/build.sh` (448 pages, 0 KaTeX errors).

Not run / not checked: CUDA hardware suite (`gpu/runtests.jl`), `bench/smoke.jl`, Documenter API build (`docs/make.jl`), Julia 1.12, and a full re-run of the 97-minute `Lenticulum` suite after deleting the unused `cholesky` import from `lib/Lenticulum.jl/src/Lenticulum.jl:45` (re-verified with `aqua.jl`, `explicit_imports.jl`, `allocations.jl`, `jet.jl`, and strict `type_audit.jl`).
