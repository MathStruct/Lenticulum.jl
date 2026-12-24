module RowQRTests

using Test, Random, LinearAlgebra, LenticulumCore, JET
const LC = LenticulumCore
using LenticulumCore: RowQR, append_rows!, remove_rows!, set_offsets!, clamp_columns, clamped_offsets,
    solution, log_evidence, free_directions, solution_adjoint, log_evidence_adjoint,
    least_norm_solution, determined, readout, readout_adjoint

# The oracle: a dense SVD of the rows, in Float64.
function oracle(R, d; cost = 0.0)
    R, d = Float64.(R), Float64.(d)
    F = svd(R)
    x = F.V * ((F.U' * d) ./ F.S)
    logZ = -cost - norm(R * x - d)^2 / 2 + size(R, 2) * log(2π) / 2 - sum(log, F.S; init = 0.0)
    return (; x, logZ, J⁻¹ = F.V * Diagonal(F.S .^ -2) * F.V')
end

function check(S, R, d; rtol, cost = 0.0)
    o = oracle(R, d; cost)
    @test permutedims(LC._rowst(S)) == R && LC._offsets(S) == d
    @test rank(S) == size(R, 2)
    @test solution(S) ≈ o.x rtol = rtol atol = rtol
    @test log_evidence(S) ≈ o.logZ rtol = rtol atol = rtol
    @test istriu(S.triangle)
    # Rank and both adjoints, against their formulas with the SVD's inverse.
    Rd, e = Float64.(R), Float64.(R) * o.x - d
    g = cos.(1:length(o.x))
    w = o.J⁻¹ * g
    a, b = solution_adjoint(S, eltype(R).(g)), log_evidence_adjoint(S)
    @test a.offsets ≈ Rd * w rtol = rtol atol = rtol
    @test a.rows ≈ -e * w' - Rd * w * o.x' rtol = rtol atol = rtol
    @test b.offsets ≈ e rtol = rtol atol = rtol
    @test b.rows ≈ -e * o.x' - Rd * o.J⁻¹ rtol = rtol atol = rtol
    F = fresh(R, d; cost)
    @test rank(F) == rank(S)
    @test solution(F) ≈ solution(S) rtol = rtol atol = rtol
    @test log_evidence(F) ≈ log_evidence(S) rtol = rtol atol = rtol
end

fresh(R, d; kw...) = RowQR(R, d; kw...)

@testset "I45 RowQR: random edits against a dense SVD" begin
    how = Dict{Symbol,Int}()
    for T in (Float64, Float32), seed in 1:60
        rtol = T === Float64 ? 1e-8 : 5f-3
        rng = Xoshiro(seed)
        n = rand(rng, 1:6)
        R, d = randn(rng, T, 4n + 4, n), randn(rng, T, 4n + 4)
        S = RowQR(R, d; cost = 0.5)
        check(S, R, d; rtol, cost = 0.5)
        for _ in 1:12
            kind = rand(rng, 1:3)
            if kind == 1
                p = rand(rng, 0:3)
                A, a = randn(rng, T, p, n), randn(rng, T, p)
                append_rows!(S, A, a)
                R, d = [R; A], [d; a]
            elseif kind == 2 && size(R, 1) > 2n + 3
                gone = randperm(rng, size(R, 1))[1:rand(rng, 1:3)]
                remove_rows!(S, gone)
                kept = setdiff(axes(R, 1), gone)
                R, d = R[kept, :], d[kept]
            else
                d = randn(rng, T, length(d))
                set_offsets!(S, d)
            end
            how[S.last_update] = get(how, S.last_update, 0) + 1
            check(S, R, d; rtol, cost = 0.5)
        end
    end
    # Every path was taken.
    @test all(>(20), (get(how, k, 0) for k in (:append, :downdate, :offsets)))
end

@testset "I45 RowQR: rank through edits of small integer rows" begin
    seen = Set{Tuple{Int,Int}}()
    for T in (Float64, Float32), seed in 1:60
        rng = Xoshiro(seed)
        n = rand(rng, 1:5)
        row() = T.(rand(rng, -1:1, 1, n) .* (rand(rng, 1, n) .< 0.5))
        R, S = zeros(T, 0, n), RowQR(zeros(T, 0, n), T[])
        for _ in 1:30
            if rand(rng) < 0.6 || isempty(R)
                r = row()
                R = [R; r]
                append_rows!(S, r, T[1])
            else
                i = rand(rng, axes(R, 1))
                R = R[setdiff(axes(R, 1), i), :]
                remove_rows!(S, [i])
            end
            k = rank(Rational{Int}.(R))              # exact elimination
            push!(seen, (n, k))
            @test rank(S) == k
            V = free_directions(S)
            @test size(V, 2) == n - k
            @test norm(R * V) < 100 * sqrt(eps(T))^2 * (1 + norm(R))
        end
    end
    @test all(in(seen), [(n, k) for n in 1:5 for k in 0:n])
end

@testset "I45 RowQR: deleting the last anchor reports the loss of rank" begin
    for T in (Float64, Float32), n in (2, 5, 20)
        D = zeros(T, 2(n - 1), n)                       # each difference measured twice
        for i in 1:n-1, k in (2i - 1, 2i)
            D[k, i], D[k, i+1] = -1, 1
        end
        anchor = zeros(T, 1, n); anchor[1] = T(0.3)
        d = T.(sin.(1:2(n - 1)))
        S = RowQR([D; anchor], [d; T(2)])
        @test rank(S) == n
        x = solution(S)
        remove_rows!(S, [2n - 1])
        @test rank(S) == n - 1
        @test S.last_update === :refactor
        @test_throws "numerical rank $(n - 1) of $n" solution(S)
        @test_throws "numerical rank $(n - 1) of $n" log_evidence(S)
        @test_throws ArgumentError solution_adjoint(S, ones(T, n))
        @test_throws ArgumentError log_evidence_adjoint(S)
        V = free_directions(S)
        @test size(V) == (n, 1)
        @test abs(sum(V)) ≈ sqrt(T(n)) rtol = sqrt(eps(T))
        # New offsets do not restore it; an anchor does.
        @test rank(set_offsets!(S, reverse(d))) == n - 1
        set_offsets!(S, d)
        append_rows!(S, anchor, T[2])
        @test S.last_update === :append
        @test solution(S) ≈ x rtol = 100n * sqrt(eps(T)) / 10
        @test log_evidence(S) ≈ oracle([D; anchor], [d; T(2)]).logZ rtol = sqrt(eps(T)) * n
        # Clamping the gauge is the other way: the unanchored base may be deficient.
        remove_rows!(S, [2n - 1])
        C = clamp_columns(S, [1], T[1])
        @test rank(C) == n - 1
        @test solution(C) ≈ oracle(D[:, 2:n], d - D[:, 1]).x rtol = 100n * eps(T) * n
    end
end

@testset "I45 RowQR: removals the triangle cannot certify" begin
    # A row 1e9 times the others hides them from the triangle: the result comes from the rows.
    rng = Xoshiro(4501)
    R, d = randn(rng, 12, 3), randn(rng, 12)
    S = append_rows!(RowQR(R, d), 1e9 .* randn(rng, 1, 3), [1.0])
    remove_rows!(S, [13])
    @test S.last_update === :refactor
    check(S, R, d; rtol = 1e-12)
    # Many safe downdates in Float32: the drift ends in a refactorisation and accuracy holds.
    R, d = randn(rng, Float32, 400, 4), randn(rng, Float32, 400)
    S = RowQR(R, d)
    seen = Set{Symbol}()
    for _ in 1:300
        remove_rows!(S, [1])
        push!(seen, S.last_update)
        @test S.drift < sqrt(eps(Float32))
    end
    @test seen == Set([:downdate, :refactor])
    check(S, R[301:end, :], d[301:end]; rtol = 1f-4)
    # A direction that only one weak row supports.
    ϵ = 1e-6
    S = RowQR([1.0 0; 1 0; 1 0; 1 0; 0 ϵ; 0 1], zeros(6))
    remove_rows!(S, [6])
    @test rank(S) == 2
    @test log_evidence(S) ≈ log(2π) - log(2ϵ) rtol = 1e-10
    # Below the threshold the same direction counts as free.
    @test rank(RowQR([1.0 0; 1 0; 0 ϵ], zeros(3); rtol = 1e-5)) == 1
end

@testset "I45 RowQR: ill-conditioned offsets go through a fresh QR" begin
    rng = Xoshiro(4502)
    U, V = Matrix(qr(randn(rng, 20, 4)).Q), Matrix(qr(randn(rng, 4, 4)).Q)
    R = U * Diagonal([1, 1e-3, 1e-6, 1e-9]) * V'
    S = RowQR(R, zeros(20))
    x = randn(rng, 4)
    set_offsets!(S, R * x)
    @test S.last_update === :refactor
    @test solution(S) ≈ x rtol = 1e-5
end

@testset "I45 RowQR: clamps" begin
    rng = Xoshiro(4503)
    for T in (Float64, Float32), _ in 1:20
        rtol = T === Float64 ? 1e-9 : 1f-2
        n = rand(rng, 2:6)
        R, d = randn(rng, T, 3n + 3, n), randn(rng, T, 3n + 3)
        S = RowQR(R, d; cost = 0.25)
        remove_rows!(S, [2])
        R, d = R[[1; 3:end], :], d[[1; 3:end]]
        idx = randperm(rng, n)[1:rand(rng, 0:n)]
        free = setdiff(1:n, idx)
        v = randn(rng, T, length(idx))
        C = clamp_columns(S, idx, v)
        o = oracle(R[:, free], d - R[:, idx] * v; cost = 0.25)
        @test size(C) == (n, length(free))
        @test solution(C) ≈ o.x rtol = rtol atol = rtol
        @test log_evidence(C) ≈ o.logZ rtol = rtol atol = rtol
        # New values at the same coordinates keep the clamped triangle.
        v = randn(rng, T, length(idx))
        set_offsets!(C, clamped_offsets(S, idx, v))
        o = oracle(R[:, free], d - R[:, idx] * v; cost = 0.25)
        @test solution(C) ≈ o.x rtol = rtol atol = rtol
        @test log_evidence(C) ≈ o.logZ rtol = rtol atol = rtol
    end
end

@testset "I45 RowQR: adjoints after edits against finite differences" begin
    rng = Xoshiro(4504)
    missed = 0
    for _ in 1:20
        n = rand(rng, 1:5)
        R, d = randn(rng, 3n + 4, n), randn(rng, 3n + 4)
        S = append_rows!(RowQR(R[1:end-1, :], d[1:end-1]), R[end:end, :], d[end:end])
        remove_rows!(S, [1])
        R, d = R[2:end, :], d[2:end]
        g, dR, dd, h = randn(rng, n), randn(rng, size(R)), randn(rng, length(d)), 1e-5
        slope(f) = (f(h) - f(-h)) / 2h
        a = solution_adjoint(S, g)
        num = slope(t -> dot(g, oracle(R + t * dR, d + t * dd).x))
        @test dot(a.rows, dR) + dot(a.offsets, dd) ≈ num rtol = 1e-6 atol = 1e-7
        b = log_evidence_adjoint(S)
        num = slope(t -> oracle(R + t * dR, d + t * dd).logZ)
        @test dot(b.rows, dR) + dot(b.offsets, dd) ≈ num rtol = 1e-6 atol = 1e-7
        # Control: without the volume term the evidence gradient must miss.
        e = R * solution(S) - d
        missed += !isapprox(-dot(e * solution(S)', dR) + dot(e, dd), num; rtol = 1e-3)
    end
    @test missed > 15
end

@testset "I45 RowQR: findings of the review (LP-119)" begin
    # 1, 8: magnitudes whose products overflow are refused before anything is stored.
    S = RowQR([1.0 0; 0 1], zeros(2))
    @test_throws ArgumentError append_rows!(S, fill(1.7e308, 2, 2), zeros(2))
    @test S.m == 2 && rank(S) == 2 && solution(S) == [0, 0]
    @test_throws ArgumentError RowQR(zeros(1, 0), [1.5e154])
    for T in (Float64, Float32)
        big = sqrt(floatmax(T)) / T(2^20)
        S = RowQR(fill(big, 2, 1), T[0, 0])
        append_rows!(S, fill(big, 2, 1), T[0, 0])
        set_offsets!(S, fill(big, 4))
        @test solution(S) ≈ T[1]
        # -‖e‖²/2 loses to rounding at this scale; the gradients stay finite.
        @test all(isfinite, solution_adjoint(S, T[1]).rows) && all(isfinite, log_evidence_adjoint(S).rows)
        # 2, 3: tiny rows. 4: an adjoint that overflows says so.
        for a in (sqrt(floatmin(T)) / 8, floatmin(T))
            S = append_rows!(RowQR(fill(a, 1, 1), [a]), fill(a, 1, 1), [a])
            @test solution(S) ≈ T[1]
            set_offsets!(S, 2 .* [a, a])
            @test solution(S) ≈ T[2]
        end
        @test_throws "overflows" solution_adjoint(RowQR(fill(floatmin(T), 1, 1), [floatmin(T)]), T[1])
    end
    # 5: one row has rank one, whatever `rtol` asks for.
    S = RowQR(zeros(0, 3), Float64[]; rtol = 0)
    append_rows!(S, [-0.10287435201396039 -2.3840465017786405 -1.1850640140748108], [1.0])
    @test rank(S) == 1
    # 6: at the threshold the removal agrees with a fresh system.
    R = zeros(32, 2); R[1, 1] = 1; R[2, 2] = R[32, 2] = 0.1
    S = remove_rows!(RowQR(R, zeros(32); rtol = 0.1), [32])
    @test S.last_update === :refactor
    @test rank(S) == rank(RowQR(R[1:31, :], zeros(31); rtol = 0.1))
    # 7: an empty clamp keeps the rank.
    R = zeros(100, 2); R[1, 1] = 1; R[2, 2] = 1e-15
    S = RowQR(R, zeros(100))
    @test rank(S) == rank(clamp_columns(S, Int[], Float64[])) == 1
    # 9: a refused clamp leaves the system alone.
    S = remove_rows!(RowQR(ones(16, 1), zeros(16)), [16])
    drift = S.drift
    @test_throws DimensionMismatch clamp_columns(S, [1], Float64[])
    @test_throws ArgumentError clamp_columns(S, [1], [NaN])
    M = sqrt(floatmax(Float64)) / 2^20
    @test_throws ArgumentError clamp_columns(append_rows!(deepcopy(S), [M;;], [0.0]), [1], [M])
    @test S.last_update === :downdate && S.drift == drift > 0
    # Recheck: the magnitude bound is on what is given, not on the compressed rows.
    @test solution(clamp_columns(RowQR(fill(M, 2, 1), zeros(2)), Int[], Float64[])) == [0]
    @test isfinite(log_evidence(clamp_columns(S, [1], [M / 2])))
    # Recheck: offsets far below the rows keep their digits.
    @test solution(set_offsets!(RowQR([1e-140;;], [0.0]), [1e-200])) ≈ [1e-60]
end

@testset "I45 RowQR: edges, refusals and types" begin
    for T in (Float64, Float32)
        # No rows, then too few, then enough.
        S = RowQR(zeros(T, 0, 2), T[])
        @test rank(S) == 0 && size(free_directions(S)) == (2, 2)
        @test rank(append_rows!(S, T[1 0], T[1])) == 1
        @test rank(append_rows!(S, T[0 2], T[4])) == 2
        @test solution(S) ≈ T[1, 2]
        @test rank(remove_rows!(S, 1:2)) == 0
        # No free coordinates: the evidence is the constant.
        S = RowQR(zeros(T, 2, 0), T[1, 1]; cost = 1)
        @test solution(S) == T[] && log_evidence(S) ≈ -2
        S = RowQR(T[1 0; 0 1; 1 1], T[1, 2, 3])
        before = (copy(S.triangle), copy(S.q), S.m)
        @test_throws ArgumentError append_rows!(S, T[NaN 0], T[1])
        @test_throws DimensionMismatch append_rows!(S, T[1 0], T[1, 2])
        @test_throws DimensionMismatch append_rows!(S, T[1 0 0], T[1])
        @test_throws ArgumentError remove_rows!(S, [1, 1])
        @test_throws BoundsError remove_rows!(S, [4])
        @test_throws ArgumentError set_offsets!(S, T[1, Inf, 0])
        @test_throws DimensionMismatch set_offsets!(S, T[1])
        @test_throws ArgumentError clamp_columns(S, [3], T[0])
        @test_throws DimensionMismatch clamp_columns(S, [1], T[0, 1])
        @test_throws ArgumentError RowQR(T[1 0], T[1]; rtol = -1)
        @test (S.triangle, S.q, S.m) == before
        @test solution(S) isa Vector{T} && log_evidence(S) isa T
        @test eltype(solution_adjoint(S, T[1, 0]).rows) === T
        @test eltype(log_evidence_adjoint(S).rows) === T
        @test_opt target_modules = (LC,) RowQR(T[1 0; 0 1], T[1, 2])
        @test_opt target_modules = (LC,) append_rows!(S, T[1 0], T[1])
        @test_opt target_modules = (LC,) remove_rows!(S, [1])
        @test_opt target_modules = (LC,) set_offsets!(S, T[1, 2, 3])
        @test_opt target_modules = (LC,) clamp_columns(S, [1], T[1])
        @test_opt target_modules = (LC,) log_evidence(S)
        @test_opt target_modules = (LC,) solution_adjoint(S, T[1, 0])
        @test_opt target_modules = (LC,) log_evidence_adjoint(S)
    end
end

# ---- I46: null spaces and gauges ----

# Weighted differences x[j] - x[i] along `edges`.
function difference_rows(T, n, edges, weights)
    D = zeros(T, length(edges), n)
    for (k, (i, j)) in enumerate(edges)
        D[k, i], D[k, j] = -weights[k], weights[k]
    end
    return D
end

# The oracle: the dense pseudoinverse of the rows in Float64, at a rank known by construction.
function pinv_oracle(R, d, C, ȳ, r)
    R, d, C, ȳ = Float64.(R), Float64.(d), Float64.(C), Float64.(ȳ)
    F = svd(R)
    r < length(F.S) && @test F.S[r+1] <= 1e-5 * (r == 0 ? 1 : F.S[r])     # a clear gap at `r`
    R⁺ = F.V[:, 1:r] * Diagonal(inv.(F.S[1:r])) * F.U[:, 1:r]'
    x = R⁺ * d
    w = R⁺ * (R⁺' * (C' * ȳ))
    return (; x, y = C * x, offsets = R * w, rows = -(R * x - d) * w' - R * w * x', P = R⁺ * R)
end

function check_readout(S, R, d, C, ȳ, r; rtol)
    o = pinv_oracle(R, d, C, ȳ, r)
    @test rank(S) == r
    @test all(determined(S, C))
    @test least_norm_solution(S) ≈ o.x rtol = rtol atol = rtol
    @test readout(S, C) ≈ o.y rtol = rtol atol = rtol
    a = readout_adjoint(S, C, ȳ)
    @test a.offsets ≈ o.offsets rtol = rtol atol = rtol
    @test a.rows ≈ o.rows rtol = rtol atol = rtol
    return o
end

@testset "I46 RowQR: readouts below full rank against a dense pseudoinverse" begin
    deficient = 0
    for T in (Float64, Float32), seed in 1:60
        rtol = T === Float64 ? 1e-8 : 1f-2
        rng = Xoshiro(4600 + seed)
        n = rand(rng, 1:6)
        r = rand(rng, 0:n)
        deficient += r < n
        # Orthonormal kernel and a spread of singular values of at most 4.
        Q = Matrix(qr(randn(rng, n, n)).Q)
        m = 2n + 2
        B = Matrix(qr(randn(rng, m, max(r, 1))).Q)[:, 1:r] * Diagonal(1 .+ 3 .* rand(rng, r))
        R, d = T.(B * Q[:, 1:r]'), randn(rng, T, m)
        C = T.(randn(rng, 3, r) * Q[:, 1:r]')          # vanishes on the kernel
        ȳ = randn(rng, T, 3)
        S = RowQR(R, d)
        check_readout(S, R, d, C, ȳ, r; rtol)
        # After edits that keep the kernel.
        A, a = T.(randn(rng, 2, r) * Q[:, 1:r]'), randn(rng, T, 2)
        append_rows!(S, A, a)
        remove_rows!(S, [1])
        R, d = [R[2:end, :]; A], [d[2:end]; a]
        check_readout(S, R, d, C, ȳ, r; rtol)
        d = randn(rng, T, length(d))
        set_offsets!(S, d)
        check_readout(S, R, d, C, ȳ, r; rtol)
        r == n && continue
        # A row that sees the kernel is named and refused, also when it does so weakly.
        for size in (1, 0.01)
            bad = [C; C[1:1, :] + T.(size * Q[:, n]')]
            @test determined(S, bad) == [true, true, true, false]
            @test_throws "rows [4] of the readout" readout(S, bad)
            @test_throws "rows [4] of the readout" readout_adjoint(S, bad, [ȳ; one(T)])
        end
        @test_throws ArgumentError log_evidence(S)
    end
    @test deficient > 60
end

@testset "I46 RowQR: differences on random graphs, one gauge per component" begin
    for T in (Float64, Float32), seed in 1:40
        rtol = T === Float64 ? 1e-9 : 1f-2
        rng = Xoshiro(4700 + seed)
        n = rand(rng, 2:9)
        part = rand(rng, 1:3, n)
        edges = Tuple{Int,Int}[]
        for c in 1:3
            nodes = findall(==(c), part)
            for k in 2:length(nodes)                       # a random tree, some edges twice
                e = (nodes[rand(rng, 1:k-1)], nodes[k])
                append!(edges, fill(e, rand(rng, 1:2)))
            end
        end
        isempty(edges) && continue
        r = n - length(unique(part))
        R = difference_rows(T, n, edges, 1 .+ rand(rng, length(edges)))
        d = randn(rng, T, length(edges))
        pairs = [(i, j) for i in 1:n for j in i+1:n]
        C = difference_rows(T, n, pairs, ones(length(pairs)))
        S = RowQR(R, d)
        inside = [part[i] == part[j] for (i, j) in pairs]
        @test determined(S, C) == inside
        @test !any(determined(S, Matrix{T}(I, n, n)))
        check_readout(S, R, d, C[inside, :], randn(rng, T, count(inside)), r; rtol)
    end
end

@testset "I46 RowQR: gradients along the kernel against finite differences" begin
    rng = Xoshiro(4601)
    for _ in 1:20
        n = rand(rng, 2:6)
        r = rand(rng, 1:n-1)
        K = Matrix(qr(randn(rng, n, n)).Q)[:, 1:r]'
        m = n + 3
        R, d, C, ȳ = randn(rng, m, r) * K, randn(rng, m), randn(rng, 2, r) * K, randn(rng, 2)
        dR, dd, h = randn(rng, m, r) * K, randn(rng, m), 1e-5
        f(t) = dot(ȳ, C * (pinv(R + t * dR; rtol = 1e-9) * (d + t * dd)))
        a = readout_adjoint(RowQR(R, d), C, ȳ)
        @test dot(a.rows, dR) + dot(a.offsets, dd) ≈ (f(h) - f(-h)) / 2h rtol = 1e-5 atol = 1e-6
        @test norm(a.rows * free_directions(RowQR(R, d))) < 1e-9 * (1 + norm(a.rows))
    end
end

@testset "I46 RowQR: a chain, its gauges and its anchor" begin
    for T in (Float64, Float32), n in (2, 5, 12)
        rtol = T === Float64 ? 1e-9 : 1f-2
        rng = Xoshiro(4602 + n)
        edges = repeat([(i, i + 1) for i in 1:n-1]; inner = 2)   # measured twice, inconsistently
        R = difference_rows(T, n, edges, 1 .+ rand(rng, length(edges)))
        d = randn(rng, T, length(edges))
        C = difference_rows(T, n, [(i, i + 1) for i in 1:n-1], ones(n - 1))
        ȳ = randn(rng, T, n - 1)
        S = RowQR(R, d)
        o = check_readout(S, R, d, C, ȳ, n - 1; rtol)
        x = least_norm_solution(S)
        a = readout_adjoint(S, C, ȳ)
        @test abs(sum(x)) < 100n * eps(T) * (1 + norm(x))        # least norm: centred
        # Two pinned origins: the same differences, other coordinates.
        pinned = map((1, n)) do i
            free = setdiff(1:n, i)
            y = zeros(T, n)
            y[free] = solution(clamp_columns(S, [i], T[0]))
            @test C * y ≈ o.y rtol = rtol atol = rtol
            # The gradient in the rows depends on the gauge; its part along the kernel does not.
            b = solution_adjoint(RowQR(R[:, free], d), C[:, free]' * ȳ)
            G = zeros(T, size(R)); G[:, free] = b.rows
            @test b.offsets ≈ a.offsets rtol = rtol atol = rtol
            @test G * o.P ≈ a.rows rtol = rtol atol = rtol
            @test !isapprox(G, a.rows; rtol = 1e-2)
            # The weights of the measurements move along the kernel.
            @test vec(sum(G .* R; dims = 2)) ≈ vec(sum(a.rows .* R; dims = 2)) rtol = rtol atol = rtol
            y
        end
        @test norm(pinned[1] - pinned[2]) > 0.01
        @test norm(pinned[1] - x) > 0.005
        # Isotropic damping is a different model: the differences move.
        λ = T(0.1)
        damped = append_rows!(deepcopy(S), sqrt(λ) * Matrix{T}(I, n, n), zeros(T, n))
        @test isfinite(log_evidence(damped))
        exact = (Float64.(R)' * R + λ * I) \ (Float64.(R)' * d)
        @test solution(damped) ≈ exact rtol = rtol atol = rtol
        @test norm(C * solution(damped) - o.y) > 1e-3
        # Unique differences, no density.
        @test_throws "a finite Lebesgue integral" log_evidence(S)
        # A real anchor: its position, the same differences, a proper density.
        anchor = zeros(T, 1, n); anchor[1] = 2
        append_rows!(S, anchor, T[3])
        @test rank(S) == n
        @test solution(S)[1] ≈ T(1.5) rtol = rtol
        @test solution(S) ≈ x .- x[1] .+ T(1.5) rtol = rtol atol = rtol
        @test readout(S, C) ≈ o.y rtol = rtol atol = rtol
        @test log_evidence(S) ≈ oracle([R; anchor], [d; T(3)]).logZ rtol = rtol atol = rtol
        # A second one that disagrees moves the differences.
        last_ = zeros(T, 1, n); last_[n] = 2
        append_rows!(S, last_, T[30])
        @test norm(readout(S, C) - o.y) > 0.1
    end
end

@testset "I46 RowQR: a change that breaks the kernel makes the readout jump" begin
    # Two measurements of x₂ - x₁ that disagree, and one entry of one row off by h.
    R, d, C = [-1.0 1; -1 1], [0.0, 1.0], [-1.0 1]
    S = RowQR(R, d)
    @test readout(S, C) ≈ [0.5]
    for h in (1e-3, 1e-5)
        B = RowQR(R + [0 0; 0 h], d)
        @test rank(B) == 2
        @test abs(only(readout(B, C)) - 0.5) > 0.4            # not O(h)
    end
end

@testset "I46 RowQR: findings of the review (LP-120)" begin
    # 1: a direction cut by `rtol` is not a kernel: the readout stands, its gradient is refused.
    S = RowQR([1.0 0; 0 0.25], [0.0, 1.0]; rtol = 0.5)
    @test rank(S) == 1 && abs(only(readout(S, [1.0 0]))) < 1e-15
    @test_throws "not a kernel" readout_adjoint(S, [1.0 0], [1.0])
    for T in (Float64, Float32)
        # 2: rows of zeros do not change what is determined.
        S = RowQR(T[1 0], T[1])
        C = T[1 200eps(T); 1 5eps(T)]
        @test determined(S, C) == [false, true]
        @test determined(append_rows!(S, zeros(T, 100, 2), zeros(T, 100)), C) == [false, true]
        # 2: a tiny readout row is judged by its direction.
        S, t = RowQR(T[1 0.5], T[1]), nextfloat(zero(T))
        @test determined(S, T[t 0; 2t t; floatmin(T) 0]) == [false, true, false]
        # 3: a readout is found where the solution overflows, which throws.
        t = floatmin(T) / 16
        S = RowQR(T[t 0], T[1])
        @test readout(S, T[t 0; 0 0]) ≈ T[1, 0]
        @test_throws "overflows" least_norm_solution(S)
        @test_throws "overflows" readout(S, T[1 0])
        # 3: the adjoint does not underflow on the way.
        a, c = T === Float64 ? (1e140, 1e-100) : (1f12, 1f-20)
        @test readout_adjoint(RowQR(T[a 0], T[1]), T[c 0], T[1]).offsets ≈ [c / a]
    end
    # Recheck: no intermediate decides, in either direction.
    for (a, c) in ((1e-310, 1.0), (1e140, 1e-190), (1e140, 1e147), (1e-150, 1e-150))
        @test readout(RowQR([a 0.0], [a]), [c 0.0]) ≈ [c]
    end
    S = RowQR([1e-310 0.0; 0 0], [0.0, 1.0])
    @test readout_adjoint(S, [0.0 0], [1.0]) == (; rows = zeros(2, 2), offsets = zeros(2))
    S = RowQR([1e130 0.0; 0 0], [0.0, 1e-200])
    @test readout_adjoint(S, [1e147 0.0], [1.0]).rows ≈ [0 0; 1e-313 0] rtol = 1e-9 atol = 0
    # Every scale at once, against the same system at scale one.
    rng = Xoshiro(4603)
    K = Matrix(qr(randn(rng, 4, 4)).Q)[:, 1:2]'
    R, d, C, ȳ = randn(rng, 7, 2) * K, randn(rng, 7), randn(rng, 3, 2) * K, randn(rng, 3)
    y, a = readout(RowQR(R, d), C), readout_adjoint(RowQR(R, d), C, ȳ)
    for r in (-400, 0, 400), s in (-400, 0, 400), c in (-400, 0, 400), b in (-300, 0, 300)
        S = RowQR(ldexp.(R, r), ldexp.(d, s))
        s + c - r < 1000 && s + c - r > -1000 &&
            @test readout(S, ldexp.(C, c)) ≈ ldexp.(y, s + c - r) rtol = 1e-10
        if abs(c + b - r) < 1000 && abs(s + c + b - 2r) < 1000
            g = readout_adjoint(S, ldexp.(C, c), ldexp.(ȳ, b))
            @test ldexp.(g.offsets, r - c - b) ≈ a.offsets rtol = 1e-10
            @test ldexp.(g.rows, 2r - s - c - b) ≈ a.rows rtol = 1e-10
        end
    end
    # 2: a determined row is refused when the gap is too small to tell (a limit, not a wish).
    a = 2.0^-30
    @test_broken determined(RowQR([1.0 1 1; 1 1+a 1-a], zeros(2)), [0.0 1 -1]) == [true]
end

@testset "I46 RowQR: refusals, edges and types" begin
    for T in (Float64, Float32)
        S = RowQR(T[1 -1 0], T[2])
        C = T[1 -1 0; 0 0 0]
        @test readout(S, C) ≈ T[2, 0]
        @test determined(S, T[0 0 1; 1 -1 0]) == [false, true]
        @test_throws DimensionMismatch readout(S, T[1 -1])
        @test_throws DimensionMismatch determined(S, T[1 -1])
        @test_throws DimensionMismatch readout_adjoint(S, C, T[1])
        @test_throws ArgumentError readout(S, T[NaN 0 0])
        @test size(readout(S, zeros(T, 0, 3))) == (0,)
        # No rows: only the zero readout is determined.
        S0 = RowQR(zeros(T, 0, 2), T[])
        @test least_norm_solution(S0) == [0, 0] && determined(S0, T[0 0; 1 0]) == [true, false]
        @test readout_adjoint(S0, T[0 0], T[1]) == (; rows = zeros(T, 0, 2), offsets = T[])
        # No coordinates.
        @test readout(RowQR(zeros(T, 2, 0), T[1, 1]), zeros(T, 2, 0)) == [0, 0]
        # A direction below the threshold counts as free.
        W = RowQR(T[1 0; 0 1e-3], T[1, 1]; rtol = 1e-2)
        @test determined(W, T[1 0; 0 1]) == [true, false] && readout(W, T[1 0]) ≈ T[1]
        @test eltype(readout(S, C)) === T && eltype(readout_adjoint(S, C, T[1, 0]).rows) === T
        @test_opt target_modules = (LC,) least_norm_solution(S)
        @test_opt target_modules = (LC,) determined(S, C)
        @test_opt target_modules = (LC,) readout(S, C)
        @test_opt target_modules = (LC,) readout_adjoint(S, C, T[1, 0])
    end
end

end # module
