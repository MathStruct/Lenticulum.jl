# I45: when does an updated QR of whitened rows beat a fresh one?
#
# 1. Time and bytes of each edit of `LenticulumCore.RowQR` against a refactorisation of the same rows
#    (the same storage, LAPACK `qr!`) and a dense SVD, and of the two adjoints.
# 2. The number of appended or removed rows at which refactoring becomes as fast.
# 3. A sliding window: error of solution and evidence against a dense Float64 SVD, and how often the
#    drift estimate refactors.
# 4. Fill of the triangle on a chain with a loop closure, by column order, against sparse QR.
#   julia --project=bench bench/row_qr.jl          (LENTICULUM_SMOKE=true for a short run)
using LinearAlgebra: BLAS, norm, svd, qr
using LenticulumCore: LenticulumCore as LC
using Printf: @printf
using Random: Xoshiro, randn
using SparseArrays: sparse, nnz
using Statistics: median

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const REPS = SMOKE ? 3 : 200

# Median seconds and bytes of `f(S)` on a fresh copy of the system each time.
function cost(f, S; reps = REPS)
    f(deepcopy(S))
    runs = map(1:reps) do _
        C = deepcopy(S)
        r = @timed f(C)
        (r.time, r.bytes)
    end
    return median(first.(runs)), median(last.(runs))
end

function dense(R, d)
    R, d = Float64.(R), Float64.(d)
    F = svd(R)
    x = F.V * ((F.U' * d) ./ F.S)
    return x, -norm(R * x - d)^2 / 2 + size(R, 2) * log(2π) / 2 - sum(log, F.S)
end

function edits(rng, T)
    println("\n1. Median time (µs) and bytes per operation, $T, one BLAS thread")
    @printf("%5s %6s  %-16s %10s %12s %10s\n", "n", "m", "operation", "µs", "bytes", "× refactor")
    for (n, k) in ((4, 4), (4, 64), (16, 4), (16, 64), (64, 4), (64, 32))
        m = k * n
        R, d = randn(rng, T, m, n), randn(rng, T, m)
        S = LC.RowQR(R, d)
        a, b, d2, g = randn(rng, T, 1, n), randn(rng, T, 1), randn(rng, T, m), randn(rng, T, n)
        LC.append_rows!(S, a, b)
        LC._refactor!(LC.remove_rows!(S, [m + 1]))   # spare capacity, so no regrowth below
        ref = first(cost(LC._refactor!, S))
        half = 1:n÷2
        ops = ("refactor" => LC._refactor!,
               "append 1 row" => S -> LC.append_rows!(S, a, b),
               "remove 1 row" => S -> LC.remove_rows!(S, [m ÷ 2]),
               "new offsets" => S -> LC.set_offsets!(S, d2),
               "clamp n/2" => S -> LC.clamp_columns(S, half, g[half]),
               "solution adjoint" => S -> LC.solution_adjoint(S, g),
               "evidence adjoint" => LC.log_evidence_adjoint,
               "dense SVD" => S -> svd(R))
        for (name, f) in ops
            t, bytes = cost(f, S; reps = name == "dense SVD" && !SMOKE ? 20 : REPS)
            @printf("%5d %6d  %-16s %10.2f %12d %10.3f\n", n, m, name, 1e6t, bytes, t / ref)
        end
    end
end

function crossover(rng)
    println("\n2. Time of an edit of p rows over a refactorisation of the edited system (Float64)")
    @printf("%5s %6s  %-7s", "n", "m", "edit")
    fractions = (1 / 256, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4)
    foreach(f -> @printf(" %8s", "p=m/$(round(Int, 1 / f))"), fractions)
    println()
    for (n, m) in ((4, 256), (16, 256), (16, 1024), (64, 256), (64, 1024))
        S = LC.RowQR(randn(rng, m, n), randn(rng, m))
        for edit in (:append, :remove)
            @printf("%5d %6d  %-7s", n, m, edit)
            for f in fractions
                p = round(Int, f * m)
                A, a = randn(rng, p, n), randn(rng, p)
                go = edit === :append ? (S -> LC.append_rows!(S, A, a)) : (S -> LC.remove_rows!(S, 1:p))
                after = go(deepcopy(S))
                note = after.last_update === :refactor ? "*" : " "
                @printf(" %7.2f%s", first(cost(go, S; reps = SMOKE ? 3 : 50)) /
                                    first(cost(LC._refactor!, after; reps = SMOKE ? 3 : 50)), note)
            end
            println()
        end
    end
    println("(* the edit itself refactored)")
end

function window(rng)
    println("\n3. Sliding window, n = 8, m = 64: one row in, one row out")
    @printf("%8s %8s %7s %9s %12s %12s\n", "type", "κ(R)≈", "slides", "refactor", "max err x", "max err logZ")
    slides = SMOKE ? 20 : 5000
    for T in (Float64, Float32), κ in (1, 100)
        scale = T.(exp.(range(0, -log(κ); length = 8)))'
        row() = randn(rng, T, 1, 8) .* scale
        R, d = reduce(vcat, [row() for _ in 1:64]), randn(rng, T, 64)
        S = LC.RowQR(R, d)
        refactored, ex, ez = 0, 0.0, 0.0
        for i in 1:slides
            r, o = row(), randn(rng, T, 1)
            LC.append_rows!(S, r, o)
            LC.remove_rows!(S, [1])
            R, d = [R[2:end, :]; r], [d[2:end]; o]
            refactored += S.last_update === :refactor
            if i % 10 == 0
                x, z = dense(R, d)
                ex = max(ex, norm(LC.solution(S) - x) / norm(x))
                ez = max(ez, abs(LC.log_evidence(S) - z))
            end
        end
        @printf("%8s %8d %7d %9d %12.1e %12.1e\n", T, κ, slides, refactored, ex, ez)
    end
end

function fill_in()
    println("\n4. Nonzeros of the triangle on a chain of n scalars, before and after a loop closure 1–n")
    @printf("%5s  %-12s %8s %8s %8s\n", "n", "order", "chain", "closed", "columns")
    for n in (SMOKE ? (16,) : (16, 128, 512))
        I = [1; repeat(1:n-1; inner = 2) .+ 1]
        J = [1; reduce(vcat, [[i, i + 1] for i in 1:n-1])]
        V = [1.0; repeat([-1.0, 1.0]; outer = n - 1)]
        R = Matrix(sparse(I, J, V, n, n))
        closure = zeros(1, n); closure[1], closure[n] = -1, 1
        middle_out = sortperm(abs.((1:n) .- (n + 1) / 2))
        for (name, p) in (("along", 1:n), ("middle out", middle_out), ("ends last", [2:n-1; 1; n]))
            S = LC.RowQR(R[:, p], zeros(n))
            before, T0 = count(!iszero, S.triangle), copy(S.triangle)
            LC.append_rows!(S, closure[:, p], [0.0])
            touched = count(j -> view(T0, j, :) != view(S.triangle, j, :), 1:n)
            @printf("%5d  %-12s %8d %8d %8d\n", n, name, before, count(!iszero, S.triangle), touched)
        end
        F = qr(sparse([R; closure]))
        @printf("%5d  %-12s %8d %8d %8s\n", n, "sparse QR", nnz(qr(sparse(R)).R), nnz(F.R), "-")
    end
    println("(columns: rows of the triangle the append changed)")
end

function main()
    BLAS.set_num_threads(1)
    println("Julia ", VERSION, ", ", Sys.cpu_info()[1].model)
    rng = Xoshiro(45)
    edits(rng, Float64)
    SMOKE || edits(rng, Float32)
    crossover(rng)
    window(rng)
    fill_in()
end

main()
