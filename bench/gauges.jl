# I46: a chain of difference constraints has no origin. What does each way of choosing one change?
#
# `x[i+1] - x[i]` is measured twice, with unequal weights and noise. Compared: the null-space solve
# (`readout`, `least_norm_solution`), the origin pinned at the first or at the last node, and
# isotropic damping λ‖x‖²/2. λ is given relative to the largest eigenvalue of R'R; the gradients hold
# the strength itself fixed.
#
# 1. Relative errors against the pseudoinverse solution in BigFloat: the differences, the
#    coordinates, and the gradients of a random loss of the differences.
# 2. Damping: bias against rounding as λ shrinks, and its evidence.
# 3. An anchor added to the chain, and the cost of each way.
#   julia --project=bench bench/gauges.jl          (LENTICULUM_SMOKE=true for a short run)
using LinearAlgebra: BLAS, I, norm, opnorm, svd
using LenticulumCore: LenticulumCore as LC
using Printf: @printf
using Random: Xoshiro, randn
using Statistics: median

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"

function chain(rng, n)
    R = zeros(2(n - 1), n)
    for i in 1:n-1, k in (2i - 1, 2i)
        w = 1 + rand(rng)
        R[k, i], R[k, i+1] = -w, w
    end
    C = zeros(n - 1, n)
    for i in 1:n-1
        C[i, i], C[i, i+1] = -1, 1
    end
    return R, randn(rng, 2(n - 1)), C, randn(rng, n - 1)
end

# The oracle in BigFloat. On this chain R⁺ = P (R'R + 11')⁻¹ R' with P the centring projector.
function oracle(R, d, C, ȳ)
    R, d, C, ȳ = big.(R), big.(d), big.(C), big.(ȳ)
    n = size(R, 2)
    J, P = R'R + ones(BigFloat, n, n), I - ones(BigFloat, n, n) / n
    x, w = P * (J \ (R' * d)), P * (J \ (C' * ȳ))
    return (; x, y = C * x, offsets = R * w, rows = -(R * x - d) * w' - (R * w) * x', P)
end

# Each way: the coordinates, the differences and the gradients in the offsets and rows.
nullspace(R, d, C, ȳ) = (S = LC.RowQR(R, d);
    (LC.least_norm_solution(S), LC.readout(S, C), LC.readout_adjoint(S, C, ȳ)))

function pinned(R, d, C, ȳ, i)
    n = size(R, 2)
    free = [1:i-1; i+1:n]
    S = LC.RowQR(R[:, free], d)
    x, rows = zeros(eltype(R), n), zeros(eltype(R), size(R))
    x[free] = LC.solution(S)
    a = LC.solution_adjoint(S, C[:, free]' * ȳ)
    rows[:, free] = a.rows
    return x, C * x, (; rows, a.offsets)
end

function damped(R, d, C, ȳ, λ)
    m, n = size(R)
    T = eltype(R)
    s = sqrt(T(λ)) * T(opnorm(R))
    S = LC.append_rows!(LC.RowQR(R, d), s * Matrix{T}(I, n, n), zeros(T, n))
    x = LC.solution(S)
    a = LC.solution_adjoint(S, C' * ȳ)
    return x, C * x, (; rows = a.rows[1:m, :], offsets = a.offsets[1:m]), LC.log_evidence(S)
end

err(a, b) = Float64(norm(a - b) / norm(b))

function gauges(rng)
    println("\n1. Relative error against the pseudoinverse; `along`: rows' gradient projected on the ",
            "perturbations that keep the kernel")
    @printf("%8s %4s  %-14s %9s %9s %9s %9s %9s\n", "type", "n", "way", "diff", "coords", "∂offsets",
            "∂rows", "along")
    for n in (SMOKE ? (4,) : (4, 32, 128)), T in (Float64, Float32)
        R, d, C, ȳ = map(A -> T.(A), chain(rng, n))
        o = oracle(R, d, C, ȳ)
        ways = ("null space" => nullspace, "pin first" => (a...) -> pinned(a..., 1),
                "pin last" => (a...) -> pinned(a..., n),
                "damping 1e-3" => (a...) -> damped(a..., 1e-3),
                "damping 1e-6" => (a...) -> damped(a..., 1e-6))
        for (name, f) in ways
            x, y, g = f(R, d, C, ȳ)
            @printf("%8s %4d  %-14s %9.1e %9.1e %9.1e %9.1e %9.1e\n", T, n, name, err(y, o.y),
                    err(x, o.x), err(g.offsets, o.offsets), err(g.rows, o.rows),
                    err(big.(g.rows) * o.P, o.rows))
        end
    end
end

function damping(rng)
    n = SMOKE ? 4 : 32
    println("\n2. Damping on n = $n: error of the differences, of ∂offsets, and the evidence")
    @printf("%8s %8s %10s %10s %12s\n", "type", "λ/σ₁²", "diff", "∂offsets", "log evidence")
    R64, d64, C64, ȳ64 = chain(rng, n)
    for T in (Float64, Float32)
        R, d, C, ȳ = T.(R64), T.(d64), T.(C64), T.(ȳ64)
        o = oracle(R, d, C, ȳ)
        for k in (T === Float64 ? (2:2:14) : (2:2:12))
            _, y, g, z = try
                damped(R, d, C, ȳ, 10.0^-k)
            catch e
                e isa ArgumentError || rethrow()
                @printf("%8s %8.0e  refused: numerical rank below n\n", T, 10.0^-k)
                continue
            end
            @printf("%8s %8.0e %10.1e %10.1e %12.2f\n", T, 10.0^-k, err(y, o.y),
                    err(g.offsets, o.offsets), z)
        end
        S = LC.RowQR(R, d)
        message = try LC.log_evidence(S) catch e; sprint(showerror, e) end
        println("   undamped: ", message)
        z = [LC.log_evidence(LC.RowQR(R[:, setdiff(1:n, i)], d)) for i in (1, n)]
        F = svd(Float64.(R))
        rowspace = -norm(R * o.x - d)^2 / 2 + (n - 1) * log(2π) / 2 - sum(log, F.S[1:n-1])
        @printf("   pinned first %.4f, last %.4f; integral over the row space %.4f = pinned - log(n)/2 (%.4f)\n",
                z..., rowspace, z[1] - log(n) / 2)
    end
end

function microseconds(f; reps = SMOKE ? 3 : 200)
    f()
    return 1e6 * median((@timed f()).time for _ in 1:reps)
end

function anchor_and_cost(rng)
    println("\n3. An anchor x₁ = 3, and the time (µs) from a factorised chain to the differences or their gradient ",
            "(Float64, one BLAS thread); `SVD of R` is the factorisation alone")
    @printf("%4s %10s %10s %10s %10s %10s %10s %10s %10s\n", "n", "diff moves", "err coords", "anchor",
            "null space", "pin", "damping", "SVD of R", "adjoint")
    for n in (SMOKE ? (4,) : (4, 16, 64, 128))
        R, d, C, ȳ = chain(rng, n)
        o = oracle(R, d, C, ȳ)
        S = LC.RowQR(R, d)
        a = zeros(1, n); a[1] = 1
        A = LC.append_rows!(deepcopy(S), a, [3.0])
        x = LC.solution(A)
        free = 2:n
        D = 1e-3 * Matrix(1.0I, n, n)
        # The edits change their system: their time includes the same copy, which is subtracted.
        copy_ = microseconds(() -> deepcopy(S))
        @printf("%4d %10.1e %10.1e %10.2f %10.2f %10.2f %10.2f %10.2f %10.2f\n", n, err(C * x, o.y),
                err(x, o.x .- o.x[1] .+ 3),
                microseconds(() -> C * LC.solution(LC.append_rows!(deepcopy(S), a, [3.0]))) - copy_,
                microseconds(() -> LC.readout(S, C)),
                microseconds(() -> C[:, free] * LC.solution(LC.clamp_columns(S, [1], [0.0]))),
                microseconds(() -> C * LC.solution(LC.append_rows!(deepcopy(S), D, zeros(n)))) - copy_,
                microseconds(() -> svd(R)),
                microseconds(() -> LC.readout_adjoint(S, C, ȳ)))
    end
end

function main()
    BLAS.set_num_threads(1)
    println("Julia ", VERSION, ", ", Sys.cpu_info()[1].model)
    rng = Xoshiro(46)
    gauges(rng)
    damping(rng)
    anchor_and_cost(rng)
end

main()
