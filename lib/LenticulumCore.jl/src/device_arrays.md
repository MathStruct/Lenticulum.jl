# Device array storage

## Device arrays (Q7)

`device_arrays.jl` holds the storage hooks the factor code calls instead of assuming `Array`:
`_device_leaf` finds the first device array among a call's numeric inputs (parameters, messages,
observations), `_on_device` places a host constant beside it, `_eye`, `_matrix` and `_vector`
allocate on the same backend. The CPU methods are the old code paths, so `Array` inputs give the same
results as before, bit for bit (Codex's record of the 99 one-dimensional fixture operations of Q4, and
the session's record of the 102 operations of the wide fixtures, `lib/Lenticulum.jl/test/support/wide_fixtures.jl`,
against `dev-danielb` at `7e6a6659`). The device methods live in `ext/LenticulumCoreGPUArraysCoreExt.jl`.

**Dense SPD algebra on the device.** A right-looking Cholesky over column slices (`DeviceCholesky`),
forward and backward substitution over row slices, the inverse as a solve against an identity on the
same backend, and the log-determinant as a sum over the pivots' logarithms. It is written in broadcasts
and views only, so it runs on any GPUArrays backend; an $n\times n$ factorisation is $O(n)$ kernel
launches and one pivot read per column (to report the first nonpositive pivot as LAPACK does). Factor
dimensions are small, so this is meant to be correct everywhere, not fast. The factor is a
`DeviceCholesky` (in `device_arrays.jl`: the dense lower factor and LAPACK's `info`), and its solves go
through the hook `_device_triangular_solve`, so a backend with native kernels replaces both.

**Reverse mode (Q53).** Zygote cannot follow the factorisation and its solves, which write into arrays or call cuSOLVER.
`ext/LenticulumCoreGPUArraysCoreChainRulesExt.jl` gives them rules in the convention of `SmallCholesky`: the cotangent of a
factorisation is that of its lower factor, and
$\bar A = \operatorname{sym}(L^{-\top}\Phi(L^\top \bar L)L^{-1})$, $\Phi$ the lower triangle with half its diagonal, folded onto the triangle that was
read. `\`, `inv`, `logdet` and `_triangular_inverse` return the cotangent of $L$; `_matrix` of a `Symmetric` and `_device_diag` have
rules because the generic ones index elementwise; `_identity` is a constant. `_trace` replaces `tr`, whose adjoint does too.
Everything is a device product or kernel, so the rules hold for JLArrays and CUDA. Tests: `lib/Lenticulum.jl/test/device_gradients.jl`.

**CUDA (Q8).** `ext/LenticulumCoreCUDAExt.jl` (weak dependency CUDA) does that for `CuMatrix{Float32}`
and `CuMatrix{Float64}`: cuSOLVER's `potrf` on the upper triangle and cuBLAS's `trsm`. cuSOLVER reports a
nonpositive pivot but not a NaN one, and the generic kernel does (as reference LAPACK's `dpotrf2`), so
the extension checks the factor's diagonal with one reduction and the two device paths agree. The CPU
path does not: OpenBLAS's `potrf` returns `info = 0` for a matrix with a NaN (found by Mistral's review,
LP-093), so a NaN precision fails a device factorisation and passes a CPU one. That difference predates
Q8 and is left as it is. Other element types (dual numbers,
integers) keep the generic kernels. On an RTX 3080 the generic kernel is 3–36× slower from n = 8 on, and
faster only at n = 2 (38 against 48 µs, the NaN check being 13 µs of those; `gpu/device_benchmarks.md`).
`test/cuda_ext.jl` compares the two with each other and with LAPACK on random positive definite,
indefinite, singular, NaN and Inf matrices; that comparison found the generic kernel computing the
diagonal entry of an infinite pivot as Inf/√Inf = NaN where LAPACK gives Inf (fixed: the pivot is set to
its square root). A device
matrix in a `Symmetric`, `Adjoint` or `Transpose` wrapper is materialised on the device before it reaches
these kernels (LP-092; before that the CPU fallback's `Matrix(M)` copied it to the host without a word).

**What goes to the host, explicitly.**
- Spectral decisions (eigen, SVD: hard constraints, `ExtendedGaussian`, the flat residual metric, the
  diffuse cluster integral) go through `_host_spectral`: one copy of the small matrix to the host, the
  decomposition there, the results back on the input's array type. A wrapped device matrix (`Diagonal`,
  `Adjoint`) is copied by its stored array (LP-092). The general dense inverse `_dense_inv` takes the same
  host round trip (LP-114, LC-M5): it is `inv` of the host copy, as on the CPU, where the device method
  used the Cholesky inverse and so read one triangle of a nonsymmetric matrix; the SPD helper stays
  `_symmetric_inv` (a call site that knows its matrix is SPD keeps the factorisation path).
- `_entry(A, i)` reads one element through a one-element reduction. It is used where a scalar is control
  flow or metadata (a branch on a count, the set of active regimes, a mixture weight multiplying a
  component), 57 call sites in `lib/*/src`. Each read is a device synchronisation: correct on every
  backend, but per element, so loops over regimes or quadrature nodes pay one synchronisation per term.
  Measured on an RTX 3080 (Q8): 5 µs per read, against 7 µs for a broadcast kernel and 15 µs for a
  `dot`, so they do not dominate any measured path (`gpu/device_benchmarks.md`).
- The Poisson likelihood's observed counts are validated and their log-factorials taken on the host
  (`loglikelihood_derivatives`, LP-092), since `_count`'s error message cannot compile into a kernel.

**On hardware (Q8).** `gpu/runtests.jl` runs the device test files of every package on CUDA (the files
read their device array type from `Main.LENTICULUM_DEVICE_ARRAY`, JLArray when it is not set); the
tests run locally only (`gpu/check.sh` runs them on the newest `master`, by a weekly timer if you like). JLArrays runs its kernels on the CPU, so it
accepts a broadcast that mixes a host and a device array; CUDA does not. The first hardware run found two
such broadcasts that every JLArray test had passed: `ScaleShiftFactor`'s message given no information
(a host `extended(nothing, …)` against device parameters) and `NonlinearFactor`'s rank cleaning of a
difference Jacobian (host scales against the device rounding bounds); both fixed. A device is slower
than the CPU for single factors up to dimension 256 (`gpu/device_benchmarks.md`).

**JLArrays against CUDA (Q21).** Every test environment requires JLArrays 0.5, except ImplicitLayers',
which admits 0.4 too, because 0.5 needs KernelAbstractions 0.10 and LinearSolve, through
SciMLSensitivity, still caps it at 0.9. DifferentiationInterfaceTest 0.11 caps JLArrays at 0.3, so
it is out of every test environment: the AD matrix's two scenario rows are now plain checks against the
finite-difference reference, as in LP-089. JLArrays 0.5 refuses BLAS and LAPACK on a device array. Its
kernels still run on the CPU, though, so a host array inside a broadcast works there. Each package's
`runtests.jl` includes `test/support/strict_jlarrays.jl`, a test-only method of
`Adapt.adapt_storage(::JLArrays.Adaptor, ::Array)` that throws, so a host array that reaches a JLArray
kernel fails as it does on CUDA. `gpu/jlarrays_vs_cuda.jl` runs 22 operations on both (JLArrays 0.5.0,
CUDA 6.5.1, RTX 3080, scalar indexing off; `strict` adds the hook):

| operation | JLArrays 0.5 | with the hook | CUDA |
|---|---|---|---|
| device `.+`/`.*` host matrix, vector or `Bool` matrix | accepts | refuses | refuses |
| device matrix `*` host vector | accepts | accepts | refuses |
| `dot(device, host)` | accepts | accepts | refuses |
| device `*` host matrix (either side), `mul!` into a host matrix, `det`, scalar index | refuses | refuses | refuses |
| `isposdef`, `cholesky`, `eigen` of a `Symmetric` device matrix, `inv`, `\` | refuses | refuses | accepts (cuSOLVER) |
| `copyto!` from host, `Matrix(device)`, `hcat(device, host)`, `tr`, `diag`, a view times a device matrix, mixed element types | accepts | accepts | accepts |

So a host vector in a matrix-vector product and `dot` of a device and a host vector still show only
on a GPU (`gpu/runtests.jl`). JLArrays refuses the factorisations CUDA has from cuSOLVER, which the
library avoids on devices anyway (`_precision_isproper`, the device Cholesky). Under the hook, the
device files of all seven packages pass (`gpu/runtests.jl`'s file list with `JLArray` in place of
`CuArray`: 25,265 passed, 2 broken, 2026-11-26).

Does the hook catch what only CUDA caught? To check, two LP-095 fixes were undone at runtime, and
Lenticulum's `device_inference.jl` was run on JLArrays 0.5 with and without the hook. Undoing fix 2
(host placeholders of an absent channel in the switching plate message, which then meet a device block in
a BLAS product) gave 9 errors both ways: 0.5 alone catches it. Undoing fix 3 (a host log-weight block
broadcast with device weights in `_switch_mixture_block`) gave 2,520 passed without the hook. With the
hook it gave 6 errors, in the `plate_message_block_*` fixtures, the same 6 that the CUDA run of Q20
showed. The scripts are not kept; the test "a host array in a device broadcast is refused"
(`test/device_arrays.jl`) fails if the hook is missing.

**Not done.** Eigen and SVD have no device algorithm. AD through the device paths is not tested here
(the device AD tests of Mycelium, MyceliumLearning and ImplicitLayers stay behind
`LENTICULUM_DEVICE_TESTS`, and run on CUDA in `gpu/runtests.jl`). VariationalDiffusion's device tests
are inline in its `runtests.jl` and run on JLArrays only. Views and `SArray` are checked for values only;
the array type of their results is free.

**Tests.** `test/support/device_matrix.jl` runs each package's element-type fixtures (and Lenticulum's
M-step fixtures) on `Array`, views, `SArray` (dimensions up to 4), and `JLArray` in Float64 and Float32
with `allowscalar(false)`, checking values against the `Array` call and, on `JLArray`, that every
numeric array of the result is a `JLArray` (on CUDA, a `CuArray`: `device_array()`). Lenticulum's wide fixtures (dimensions 2 and 3, several
channels, diagonal and dense noise) run in the slow tier (`test/device_wide.jl`).

**Difficulties.** The one-dimensional fixtures hid three defects that Mistral's wider fixtures and probes
showed (LP-092): `Array(::Diagonal{<:JLArray})` indexes elementwise, a throwing helper broadcast over
device data does not compile into a kernel, and `Symmetric` of a device matrix took the CPU path silently.
The CPU path stayed bitwise equal but became up to 1.65× slower (the benchmark, LP-092), through lost
inference only: a `_host_spectral` closure that assigned to a name of the enclosing function (which boxes
it), varargs passed on to `_first_device` without specialisation, and a loop over heterogeneous tuples in
`_first_device`; and Mycelium's `_ClusterJoint`, parametric now, read behind a `@nospecialize` argument
(a function barrier in `_batch_joint`). Closures handed to `_host_spectral` use fresh local names; `lib/Lenticulum.jl/test/lp092.jl`
checks inference of these paths.

## Q20 device message paths

Host-side mixture selection and energy-wrapper assembly use `_host_values` to download a numeric working array in one transfer. The CPU method returns its argument directly.

Q48 routes device diagonal, strided-view and nested wrapped symmetric operations
through device materialisation (matching host `_symmetric_part`'s dense return).
A direct diagonal log determinant uses the diagonal precision factor, and
diagonal solves/inverses throw `SingularException` on a zero diagonal and move
host right-hand sides onto the device. Storage discovery also follows parents
through reshaped, permuted, reinterpreted, Hermitian, triangular and
bidiagonal/tridiagonal wrappers.
