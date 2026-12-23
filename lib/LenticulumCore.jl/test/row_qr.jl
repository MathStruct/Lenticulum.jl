module RowQRTests

using Test, Random, LinearAlgebra, LenticulumCore, JET
const LC = LenticulumCore
using LenticulumCore: RowQR, append_rows!, remove_rows!, set_offsets!, clamp_columns, clamped_offsets,
    solution, log_evidence, free_directions, solution_adjoint, log_evidence_adjoint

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

end # module
