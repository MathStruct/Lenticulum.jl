# Q17: our conjugate gradients, Lanczos (smallest eigenvalue, log-determinant) and finite-difference Jacobian against Krylov.jl, KrylovKit.jl, FiniteDiff.jl and FiniteDifferences.jl.
# Results: `lib/VariationalDiffusion.jl/src/krylov.md` and `lib/ImplicitSolvers.jl/src/fd.md`, "Why not …".
#
#   julia --project=bench/ecosystem bench/ecosystem/krylov.jl         (LENTICULUM_SMOKE=true: small)
using VariationalDiffusion, ImplicitSolvers, LinearAlgebra, Random, Printf, ForwardDiff, JLArrays
import Krylov, KrylovKit, FiniteDiff, FiniteDifferences
const VD = VariationalDiffusion
const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
JLArrays.allowscalar(false); BLAS.set_num_threads(1)
least(f, n) = (f(); minimum(@elapsed(f()) for _ in 1:n))
attempt(f) = try; f() ? "yes" : "wrong result"; catch e; "no: " * first(replace(sprint(showerror, e), '\n' => ' '), 80); end
# a symmetric matrix with eigenvalues spread evenly in the logarithm between lo and hi
function spd(rng, T, n, lo, hi)
    Q = Matrix(qr(randn(rng, n, n)).Q)
    return T.(Matrix(Symmetric(Q * Diagonal(exp.(range(log(lo), log(hi); length = n))) * Q')))
end
struct Operator{F,T}; f::F; n::Int; end
Base.size(A::Operator) = (A.n, A.n); Base.size(A::Operator, i) = A.n; Base.eltype(::Operator{F,T}) where {F,T} = T
LinearAlgebra.mul!(y::AbstractVector, A::Operator, x::AbstractVector) = (y .= A.f(x); y)
bytes(solve, f) = (solve(f); @allocated solve(f))
counted(A) = (c = Ref(0); (c, v -> (c[] += 1; A * v)))

function cg()
    println("1. Conjugate gradients, relative residual 1e-8 (Float32: 1e-4), at most 1000 steps: products with A, true relative residual, time, bytes")
    for T in (Float64, Float32), (n, κ) in (SMOKE ? ((20, 1e2),) : ((100, 1e2), (1000, 1e2), (1000, 1e6)))
        rng = Xoshiro(n); A = spd(rng, T, n, 1, κ); b = randn(rng, T, n); rtol = T === Float32 ? T(1e-4) : 1e-8; k = SMOKE ? 1 : 5; plain(v) = A * v
        for (name, solve) in (("own _cg", f -> VD._cg(f, b; rtol, maxiters = 1000)),
                              ("Krylov.cg", f -> ((x, st) = Krylov.cg(Operator{typeof(f),T}(f, n), b; atol = zero(T), rtol, itmax = 1000); (x, st.solved))),
                              ("KrylovKit.linsolve CG", f -> ((x, info) = KrylovKit.linsolve(f, b, zero(b), KrylovKit.CG(; tol = rtol * norm(b), maxiter = 1000)); (x, info.converged == 1))))
            c, f = counted(A); x, ok = solve(f); evals = c[]
            @printf("  %-8s n = %4d κ = %.0e  %-22s converged %-5s %4d products  residual %.1e  %9.1f µs %9d bytes\n", T, n, κ, name, ok, evals, norm(b - A * x) / norm(b), 1e6least(() -> solve(plain), k), bytes(solve, plain))
        end
    end
    println("  an indefinite matrix: what is reported"); rng = Xoshiro(1); A = spd(rng, Float64, 20, 1, 10); q = normalize(randn(rng, 20)); A = Symmetric(A - (1 + q'A * q) * q * q'); b = randn(rng, 20); f = let A = A; v -> A * v; end
    println("    eigenvalues ", round.(extrema(eigvals(A)); digits = 2), "; own: converged = ", VD._cg(f, b)[2], "; Krylov.cg: solved = ", Krylov.cg(Operator{typeof(f),Float64}(f, 20), b)[2].solved, "; KrylovKit: converged = ",
        KrylovKit.linsolve(f, b, zero(b), KrylovKit.CG(; tol = 1e-8, maxiter = 200))[2].converged == 1)
    A = spd(rng, Float64, 20, 1, 10); dA = Symmetric(randn(rng, 20, 20)); x = A \ b; dx = -(A \ (dA * x)); near(u, w) = norm(Array(u) .- w) < 1e-6; D(g) = ForwardDiff.derivative(t -> g(v -> (A .+ t .* dA) * v, b .+ zero(t)), 0.0)
    jA, jb = JLArray(A), JLArray(b); kr(f, b) = Krylov.cg(Operator{typeof(f),eltype(b)}(f, length(b)), b; rtol = eltype(b)(1e-10), atol = zero(eltype(b)))[1]; kk(f, b) = KrylovKit.linsolve(f, b, zero(b), KrylovKit.CG(; tol = 1e-10, maxiter = 200))[1]; ow(f, b) = VD._cg(f, b; rtol = 1e-10)[1]
    for (name, g) in (("own", ow), ("Krylov", kr), ("KrylovKit", kk))
        @printf("    %-10s JLArray: %s | duals in A: %s | BigFloat: %s\n", name, attempt(() -> near(g(v -> jA * v, jb), x)), attempt(() -> near(D(g), dx)), attempt(() -> norm(big.(A) * g(v -> big.(A) * v, big.(b)) - b) < 1e-8))
    end
end

function smallest()
    println("\n2. The smallest eigenvalue: 30 products with a random start, 20 matrices each; median and largest error relative to the spread of the eigenvalues, time")
    for (lo, hi) in ((1.0, 1e2), (0.01, 1e2)), n in (SMOKE ? (40,) : (40, 1000))
        rng = Xoshiro(n); As = [spd(rng, Float64, n, lo, hi) for _ in 1:(SMOKE ? 2 : n == 1000 ? 4 : 20)]; q = randn(Xoshiro(0), n)
        solvers = (("own _lambda_min", A -> VD._lambda_min(v -> A * v, n, KrylovSolve(; lanczos = 30))),
            ("KrylovKit.eigsolve, 1 cycle", A -> KrylovKit.eigsolve(v -> A * v, q, 1, :SR, KrylovKit.Lanczos(; krylovdim = 30, maxiter = 1, tol = 1e-12, verbosity = 0))[1][1]),
            ("KrylovKit.eigsolve to 1e-6", A -> KrylovKit.eigsolve(v -> A * v, q, 1, :SR, KrylovKit.Lanczos(; krylovdim = 30, maxiter = 100, tol = 1e-6, verbosity = 0))[1][1]))
        for (name, s) in solvers
            err = [(s(A) - lo) / (hi - lo) for A in As]; c, f = counted(As[1]); name == "own _lambda_min" ? VD._lambda_min(f, n, KrylovSolve(; lanczos = 30)) :
                KrylovKit.eigsolve(f, q, 1, :SR, KrylovKit.Lanczos(; krylovdim = 30, maxiter = occursin("1 cycle", name) ? 1 : 100, tol = occursin("1 cycle", name) ? 1e-12 : 1e-6, verbosity = 0))
            @printf("  n = %4d, eigenvalues %.2f to %.0f  %-28s %5d products  median %9.1e  largest %9.1e  %9.1f µs\n", n, lo, hi, name, c[], sort(err)[(end + 1) ÷ 2], maximum(abs, err), 1e6least(() -> s(As[1]), SMOKE ? 1 : 5))
        end
    end
end

function differences()
    println("\n3. Jacobian by central differences of f(u) = tanh.(Wu) .* u: relative error, evaluations, time")
    for T in (Float64, Float32), n in (SMOKE ? (5,) : (5, 100)), s in (1.0, 1e3)
        rng = Xoshiro(n); W = T.(randn(rng, n, n) ./ sqrt(n) ./ s); u = T.(s .* randn(rng, n)); f(u) = tanh.(W * u) .* u; exact = ForwardDiff.jacobian(u -> tanh.(big.(W) * u) .* u, big.(u))
        for (name, g) in (("own fd_jacobian", f -> fd_jacobian(f, u)), ("FiniteDiff", f -> FiniteDiff.finite_difference_jacobian(f, u, Val(:central))), ("FiniteDifferences(5, 1)", f -> FiniteDifferences.jacobian(FiniteDifferences.central_fdm(5, 1), f, u)[1]))
            c = Ref(0); J = g(v -> (c[] += 1; f(v)))
            @printf("  %-8s n = %3d, u of size %-6.0f  %-24s error %.1e  %5d evaluations  %9.1f µs\n", T, n, s, name, norm(J - exact) / norm(exact), c[], 1e6least(() -> g(f), SMOKE ? 1 : 5))
        end
    end
    square(u) = u .^ 2; u = [1.0, 2.0, 3.0]
    for (name, g) in (("own", v -> fd_jacobian(square, v)), ("FiniteDiff", v -> FiniteDiff.finite_difference_jacobian(square, v, Val(:central))), ("FiniteDifferences", v -> FiniteDifferences.jacobian(FiniteDifferences.central_fdm(5, 1), square, v)[1]))
        @printf("    %-18s JLArray: %s | duals: %s\n", name, attempt(() -> norm(Array(g(JLArray(u))) - Diagonal(2u)) < 1e-6), attempt(() -> norm(ForwardDiff.derivative(t -> g(u .* t), 1.0) - Diagonal(2u)) < 1e-4))
    end
end

for part in (isempty(ARGS) ? ("cg", "smallest", "differences") : ARGS)
    part == "cg" ? cg() : part == "smallest" ? smallest() : differences()
end
