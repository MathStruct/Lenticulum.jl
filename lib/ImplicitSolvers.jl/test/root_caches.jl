# Q11b: tests for the root-solver caches (`RootEquation`, `init`, `solve!`, `reinit!`,
# `broyden_history`, `solve_root`), written from `vault/Design/Solver Caches.md`
# (decisions C2, C3, the root-solver rows of C5, and the Tests section) and from the
# frozen reference in `support/reference_solvers.jl`, which `linear_caches.jl` includes
# before this file runs. Expected values come from the specification and the reference,
# not from the implementation under test.

# The reference's `primal` does not unwrap ForwardDiff duals; unwrap them recursively.
ReferenceSolvers.primal(x::ForwardDiff.Dual) = ReferenceSolvers.primal(ForwardDiff.value(x))

# `actual` and `expected` are `(u, report)` pairs: `==` on `u` and its element type,
# every report field compared with `===` (bitwise for the residual).
function check_root_bits(actual, expected)
    u, report = actual
    ru, rreport = expected
    @test eltype(u) === eltype(ru)
    @test u == ru
    for field in fieldnames(typeof(report))
        @test getfield(report, field) === getfield(rreport, field)
    end
    return nothing
end

# The LimitedBroyden history `(; a, b, scale)` against the reference's live state.
function check_root_history(h, rh)
    @test length(h.a) == length(rh.a)
    @test length(h.b) == length(rh.b)
    @test h.scale === rh.scale
    for (x, y) in zip(h.a, rh.a)
        @test x == y
    end
    for (x, y) in zip(h.b, rh.b)
        @test x == y
    end
    return nothing
end

# One closure type per family, so the loops below compile once per algorithm.
q11b_tanh(C, c) = u -> u .- (C * tanh.(u) .+ c)
q11b_lin(C, c) = u -> u .- (C * u .+ c)

q11b_algs = (Picard(), Broyden(), LimitedBroyden(memory=1), LimitedBroyden(memory=3),
             LimitedBroyden(memory=50))
q11b_refalgs = (ReferenceSolvers.Picard(), ReferenceSolvers.Broyden(),
                ReferenceSolvers.LimitedBroyden(memory=1), ReferenceSolvers.LimitedBroyden(memory=3),
                ReferenceSolvers.LimitedBroyden(memory=50))

function check_q11b_equivalence(F, u0, alg, refalg, maxiters)
    hist_ref = Ref{Any}()
    expected = ReferenceSolvers.solve_root(F, u0, refalg; maxiters,
        history = alg isa LimitedBroyden ? hist_ref : nothing)
    check_root_bits(solve_root(F, u0, alg; maxiters), expected)
    check_root_bits(solve!(init(RootEquation(F, u0), alg; maxiters)), expected)
    check_root_bits(solve(RootEquation(F, u0), alg; maxiters), expected)
    if alg isa LimitedBroyden
        hist = Ref{Any}()
        check_root_bits(solve_root(F, u0, alg; maxiters, history=hist), expected)
        check_root_history(hist[], hist_ref[])
        cache = init(RootEquation(F, u0), alg; maxiters)
        solve!(cache)
        check_root_history(ImplicitSolvers.broyden_history(cache), hist_ref[])
        @test length(hist_ref[].a) <= alg.memory
    end
    return nothing
end

function q11b_warm_bytes(cache)
    solve!(cache)                        # warm-up
    return @allocated solve!(cache)
end

@testset "Q11b root cache equivalence with the frozen reference (C2)" begin
    Random.seed!(1103)
    for T in (Float64, ComplexF64, Float32), n in (0, 1, 5, 30)
        A = T.(randn(n, n))
        C = n == 0 ? zeros(T, 0, 0) : (T(0.9) / opnorm(A)) .* A   # opnorm(C) = 0.9 < 1
        c = T.(randn(n))
        u0 = T.(randn(n))                # C, c and u0 share T, so F does not widen
        for F in (q11b_tanh(C, c), q11b_lin(C, c)), (alg, refalg) in zip(q11b_algs, q11b_refalgs),
                maxiters in (0, 1, 2, 7, 100)
            check_q11b_equivalence(F, u0, alg, refalg, maxiters)
        end
    end

    # The three problems of roots.jl's D5 testset.
    A = [0.75 0.125; -0.25 1.0]
    b = [0.5, 0.25]
    C = [0.25 0.125; 0.125 0.25]
    u0 = [0.0, 0.25]
    for F in (u -> A * u - b, u -> u .- (C * u .+ b), u -> u .- cos.(u)),
            (alg, refalg) in zip(q11b_algs, q11b_refalgs), maxiters in (0, 1, 2, 7, 100)
        check_q11b_equivalence(F, u0, alg, refalg, maxiters)
    end

    # The LimitedBroyden ring wraps: more updates than memory.
    Random.seed!(1104)
    n = 5
    A = randn(n, n)
    C = (0.5 / opnorm(A)) .* A
    c = randn(n)
    u0 = randn(n)
    F = q11b_lin(C, c)
    for memory in (1, 2, 3)
        alg, refalg = LimitedBroyden(memory=memory), ReferenceSolvers.LimitedBroyden(memory=memory)
        hist, hist_ref = Ref{Any}(), Ref{Any}()
        check_root_bits(solve_root(F, u0, alg; maxiters=7, history=hist),
            ReferenceSolvers.solve_root(F, u0, refalg; maxiters=7, history=hist_ref))
        check_root_history(hist[], hist_ref[])
        @test length(hist[].a) == memory   # 7 steps, only the last `memory` pairs retained
    end
end

@testset "Q11b cache reuse, reinit! and argument checks (C3)" begin
    C = [0.3 0.1; 0.05 0.25]
    c = [0.4, -0.3]
    u0 = [0.2, -0.1]
    make(cvec) = u -> u .- (C * tanh.(u) .+ cvec)   # one closure type for every cvec
    F = make(c)
    for (alg, refalg) in zip(q11b_algs, q11b_refalgs)
        cache = init(RootEquation(F, u0), alg)
        u1, r1 = solve!(cache)
        kept = copy(u1)
        u2, r2 = solve!(cache)                      # a second solve! repeats the first
        @test u2 === u1
        @test u2 == kept
        for field in fieldnames(typeof(r1))
            @test getfield(r2, field) === getfield(r1, field)
        end

        v = [1.0, -0.5]
        @test reinit!(cache; u0 = v) === cache
        u3, r3 = solve!(cache)
        check_root_bits((u3, r3), solve_root(F, v, alg))
        check_root_bits((u3, r3), ReferenceSolvers.solve_root(F, v, refalg))

        G = make([0.1, 0.2])                        # another closure of the same method
        reinit!(cache; F = G)
        u4, r4 = solve!(cache)
        check_root_bits((u4, r4), solve_root(G, v, alg))
        check_root_bits((u4, r4), ReferenceSolvers.solve_root(G, v, refalg))

        @test_throws DimensionMismatch reinit!(cache; u0 = [1.0])
        @test_throws ArgumentError reinit!(cache; u0 = Float32.(v))
        @test_throws ArgumentError reinit!(cache; F = u -> u .- c)   # another closure type
        @test_throws ArgumentError reinit!(cache; F = InPlace((r, u) -> (r .= u .- c; r)))
        @test_throws ArgumentError init(RootEquation(F, u0), alg; maxiters = -1)
        @test_throws ArgumentError solve_root(F, u0, Picard(); history = Ref{Any}())
        @test_throws ArgumentError solve_root(F, u0, Broyden(); history = Ref{Any}())
        # the refused reinit!s left the cache untouched
        check_root_bits(solve!(cache), solve_root(G, v, alg))
    end
end

@testset "Q11b residual evaluation counts" begin
    C = [0.3 0.1; 0.05 0.25]
    c = [0.4, -0.3]
    u0 = [0.2, -0.1]
    for alg in q11b_algs
        calls = Ref(0)
        F = u -> (calls[] += 1; u .- (C * tanh.(u) .+ c))
        base = calls[]
        _, report = solve_root(F, u0, alg)
        @test report.nfe == calls[] - base           # init's evaluation is the first solve's
        @test report.nfe == report.iterations + 1

        base = calls[]
        cache = init(RootEquation(F, u0), alg)
        @test calls[] == base + 1                    # init evaluates F exactly once
        _, r1 = solve!(cache)
        @test calls[] == base + r1.nfe               # the first solve! reuses init's evaluation
        @test r1.nfe == r1.iterations + 1
        _, r2 = solve!(cache)
        @test calls[] == base + r1.nfe + r2.nfe      # the second solve! evaluates at the start itself
        for field in fieldnames(typeof(r1))
            @test getfield(r2, field) === getfield(r1, field)
        end
    end

    # An InPlace residual is not evaluated at init.
    calls = Ref(0)
    F! = (r, u) -> (calls[] += 1; r .= u .- (C * tanh.(u) .+ c); r)
    cache = init(RootEquation(InPlace(F!), u0), Picard())
    @test calls[] == 0
    _, report = solve!(cache)
    @test calls[] == report.nfe
end

@testset "Q11b the returned u is the cache's buffer (C3)" begin
    C = [0.3 0.1; 0.05 0.25]
    c = [0.4, -0.3]
    u0 = [0.2, -0.1]
    F = u -> u .- (C * tanh.(u) .+ c)
    for alg in q11b_algs
        cache = init(RootEquation(F, u0), alg)
        u1, _ = solve!(cache)
        kept = copy(u1)
        first_result = solve_root(F, u0, alg)
        @test kept == first(first_result)
        other = [-0.7, 0.9]
        reinit!(cache; u0 = other)
        u2, _ = solve!(cache)
        @test kept == first(first_result)          # the copy taken before keeps the old value
        @test u2 == first(solve_root(F, other, alg))
    end
end

@testset "Q11b InPlace and out-of-place residuals agree bitwise" begin
    Random.seed!(1105)
    for T in (Float64, Float32, ComplexF64), n in (1, 5, 30)
        A = T.(randn(n, n))
        C = (T(0.8) / opnorm(A)) .* A
        c = T.(randn(n))
        u0 = T.(randn(n))
        buf = similar(u0)
        F = q11b_tanh(C, c)
        F! = (r, u) -> (buf .= tanh.(u); mul!(r, C, buf); r .+= c; r .= u .- r; r)
        for (alg, refalg) in zip(q11b_algs, q11b_refalgs), maxiters in (0, 3, 100)
            oop = solve_root(F, u0, alg; maxiters)
            check_root_bits(solve_root(InPlace(F!), u0, alg; maxiters), oop)
            check_root_bits(solve!(init(RootEquation(InPlace(F!), u0), alg; maxiters)), oop)
            check_root_bits(solve_root(InPlace(F!), u0, alg; maxiters),
                ReferenceSolvers.solve_root(F, u0, refalg; maxiters))
        end
    end
end

@testset "Q11b a wider residual result is refused (C5)" begin
    u0 = [0.5, -0.25]
    for alg in q11b_algs
        calls = Ref(0)
        # Float64 at init, ComplexF64 from the second call on.
        F = u -> (calls[] += 1; calls[] == 1 ? Float64.(u) : ComplexF64.(u))
        cache = init(RootEquation(F, u0), alg)       # the init call fixes T = Float64
        @test calls[] == 1
        @test_throws ArgumentError solve!(cache)     # the second call widens the result
        wide = init(RootEquation(F, u0), alg; eltype = ComplexF64)
        u, _ = solve!(wide)                          # a wide enough workspace accepts it
        @test eltype(u) === ComplexF64
    end
end

@testset "Q11b duals through the root caches (C6)" begin
    n = 3
    C = [0.3 0.1 0.0; 0.05 0.25 0.1; 0.0 0.1 0.2]    # opnorm(C) < 1
    p0 = [0.1, 0.2, -0.3]
    q0 = [0.05, -0.1, 0.2]
    tol = Tolerance(atol=1e-12, rtol=0)
    reftol = ReferenceSolvers.Tolerance(atol=1e-12, rtol=0)
    F(u, p) = u .- (C * tanh.(u) .+ p)
    for (alg, refalg) in zip(q11b_algs, q11b_refalgs)
        run_new(p) = sum(first(solve_root(u -> F(u, p), zeros(n), alg; tol)))
        run_ref(p) = sum(first(ReferenceSolvers.solve_root(u -> F(u, p), zeros(n), refalg; tol=reftol)))
        g_new = ForwardDiff.gradient(run_new, p0)
        g_ref = ForwardDiff.gradient(run_ref, p0)
        @test g_new == g_ref

        # The implicit-function derivative at the root: du*/dp = -(dF/du)^-1 dF/dp.
        u_star = first(solve_root(u -> F(u, p0), zeros(n), alg; tol))
        Ju = Matrix{Float64}(I, n, n) - C * Diagonal(1 .- tanh.(u_star) .^ 2)
        @test g_new ≈ Ju' \ ones(n) atol=1e-8
        w = [1.0, -2.0, 0.5]
        gw_new = ForwardDiff.gradient(p -> w' * first(solve_root(u -> F(u, p), zeros(n), alg; tol)), p0)
        @test gw_new ≈ Ju' \ w atol=1e-8

        # Nested duals: a derivative of a derivative, bitwise against the reference.
        nest_new(p) = ForwardDiff.gradient(q -> sum(first(solve_root(
            u -> u .- (C * tanh.(u) .+ p .+ q), zeros(n), alg; tol))), q0)
        nest_ref(p) = ForwardDiff.gradient(q -> sum(first(ReferenceSolvers.solve_root(
            u -> u .- (C * tanh.(u) .+ p .+ q), zeros(n), refalg; tol=reftol))), q0)
        @test ForwardDiff.jacobian(nest_new, p0) == ForwardDiff.jacobian(nest_ref, p0)
    end
end

@testset "Q11b edge cases" begin
    for (alg, refalg) in zip(q11b_algs, q11b_refalgs)
        # n = 0
        for T in (Float64, Float32)
            F = u -> 2 .* u
            check_root_bits(solve_root(F, T[], alg), ReferenceSolvers.solve_root(F, T[], refalg))
            u, report = solve_root(F, T[], alg)
            check_report(report, :converged, 0, 1)
            @test report.residual === zero(T)
            check_root_bits(solve!(init(RootEquation(F, T[]), alg)),
                ReferenceSolvers.solve_root(F, T[], refalg))
        end

        # u0 already a root: 0 iterations, nfe = 1
        root = [0.5, -0.25]
        F = u -> u .- root
        u, report = solve_root(F, copy(root), alg)
        check_report(report, :converged, 0, 1)
        @test report.residual === 0.0
        @test u == root
        check_root_bits(solve_root(F, copy(root), alg),
            ReferenceSolvers.solve_root(F, copy(root), refalg))

        # maxiters = 0
        F = _ -> [1.0]
        _, report = solve_root(F, [0.0], alg; maxiters=0)
        check_report(report, :maxiters, 0, 1)
        @test report.residual === 1.0
        check_root_bits(solve_root(F, [0.0], alg; maxiters=0),
            ReferenceSolvers.solve_root(F, [0.0], refalg; maxiters=0))

        # NaN after the first step
        F = u -> [iszero(only(u)) ? -1.0 : NaN]
        _, report = solve_root(F, [0.0], alg)
        check_report(report, :nonfinite, 1, 2)
        @test isnan(report.residual)
        check_root_bits(solve_root(F, [0.0], alg), ReferenceSolvers.solve_root(F, [0.0], refalg))

        # stalled: rounding at 1e30 with an absolute criterion
        exact = Tolerance(atol=1e-12, rtol=0)
        rexact = ReferenceSolvers.Tolerance(atol=1e-12, rtol=0)
        F = _ -> [1.0]
        _, report = solve_root(F, [1e30], alg; tol=exact)
        check_report(report, :stalled, 1, 2)
        @test report.residual === 1.0
        check_root_bits(solve_root(F, [1e30], alg; tol=exact),
            ReferenceSolvers.solve_root(F, [1e30], refalg; tol=rexact))
    end

    # a zero-damping Picard stalls at once
    F = u -> u .- 1
    u, report = solve_root(F, [0.0], Picard(damping=0))
    check_report(report, :stalled, 1, 2)
    @test u == [0.0]
    @test report.residual === 1.0
    check_root_bits((u, report), ReferenceSolvers.solve_root(F, [0.0], ReferenceSolvers.Picard(damping=0)))
end

@testset "Q11b warm host allocation budgets for the root caches (the first Q12 budgets)" begin
    Random.seed!(1106)
    n = 200
    A = randn(n, n)
    C = (0.5 / opnorm(A)) .* A           # opnorm(C) = 0.5 < 1, so the iteration contracts
    c = randn(n)
    u0 = randn(n)
    F! = (r, u) -> (mul!(r, C, u); r .+= c; r .= u .- r; r)   # F(u) = u - (C*u + c), allocates nothing
    for alg in (Picard(), Broyden(), LimitedBroyden(memory=5))   # memory 5 < the update count: the ring wraps
        cache = init(RootEquation(InPlace(F!), u0), alg; maxiters=300)
        @test q11b_warm_bytes(cache) == 0
        _, report = solve!(cache)
        @test report.converged
    end
end

@testset "Q11b root caches on JLArrays without scalar indexing" begin
    JLArrays.allowscalar(false)
    Dev = isdefined(Main, :LENTICULUM_DEVICE_ARRAY) ? Main.LENTICULUM_DEVICE_ARRAY : JLArray
    Random.seed!(1107)
    n = 5
    A = randn(n, n)
    C = (0.6 / opnorm(A)) .* A
    c = randn(n)
    u0 = randn(n)
    v0 = randn(n)
    dC, dc, du0, dv0 = Dev(C), Dev(c), Dev(u0), Dev(v0)
    F = q11b_tanh(C, c)                              # host residual
    dF = u -> u .- (dC * tanh.(u) .+ dc)             # device residual, out of place
    buf = Dev(zeros(n))
    dF! = (r, u) -> (buf .= tanh.(u); mul!(r, dC, buf); r .+= dc; r .= u .- r; r)
    for alg in q11b_algs, form in (:out_of_place, :in_place)
        host = solve_root(F, u0, alg; maxiters=100)
        problem = form === :out_of_place ? RootEquation(dF, du0) : RootEquation(InPlace(dF!), du0)
        cache = init(problem, alg; maxiters=100)
        du, dreport = solve!(cache)
        @test du isa Dev{Float64,1}
        @test norm(Array(du) .- first(host)) <= 1e-12 * (1 + norm(first(host)))
        @test dreport.reason === last(host).reason
        @test abs(dreport.residual - last(host).residual) <= 1e-12 * (1 + last(host).residual)
        reinit!(cache; u0 = dv0)                     # reinit! works on the device cache
        du2, dreport2 = solve!(cache)
        host2 = solve_root(F, v0, alg; maxiters=100)
        @test norm(Array(du2) .- first(host2)) <= 1e-12 * (1 + norm(first(host2)))
        @test dreport2.reason === last(host2).reason
    end
end

# Regression tests for Codex's review of Q11b (each case differed from the frozen reference in
# the first version of the cache, which copied the start and the residuals into one promoted type).
@testset "Q11b review regressions" begin
    R = ReferenceSolvers
    bits(a, b) = isequal(a[1], b[1]) && typeof(a[1]) === typeof(b[1]) &&
        all(f -> getfield(a[2], f) === getfield(b[2], f), fieldnames(typeof(a[2])))
    # 1. A residual narrower than the start keeps its own precision for the stopping bound.
    F1(u) = Float32.(u .- 1)
    @test bits(solve_root(F1, [1 + 1e-7], Picard()), R.solve_root(F1, [1 + 1e-7], R.Picard()))
    F2(u) = Float32.(2.7 .* u .- 0.1)
    h1, h2 = Ref{Any}(), Ref{Any}()
    a = solve_root(F2, [0.0], LimitedBroyden(memory=1); tol=Tolerance(atol=0, rtol=0), maxiters=2, history=h1)
    b = R.solve_root(F2, [0.0], R.LimitedBroyden(memory=1); tol=R.Tolerance(atol=0, rtol=0), maxiters=2, history=h2)
    @test bits(a, b)
    @test h1[].a == h2[].a && h1[].b == h2[].b
    # 2. Duals in the residual only: the start's type at zero steps, signed zeros after one.
    p = ForwardDiff.Dual{:q11b_p}(0.0, 1.0)
    F3(u) = u .- p
    @test bits(solve_root(F3, [0.0], Picard()), R.solve_root(F3, [0.0], R.Picard()))
    q = ForwardDiff.Dual{:q11b_outer}(ForwardDiff.Dual{:q11b_inner}(0.3, 1.0), 1.0)
    F4(u) = u .+ q
    @test bits(solve_root(F4, [1.0], Picard(damping=0.5); maxiters=1),
               R.solve_root(F4, [1.0], R.Picard(damping=0.5); maxiters=1))
    # 3. Every solve evaluates the residual at the start in the start's type.
    F5(u::Vector{Float64}) = u .- p
    cache = init(RootEquation(F5, [0.0]), Picard())
    solve!(cache)
    @test solve!(cache)[2].converged
    # 4. An out-of-place residual may keep its argument, as before the cache.
    kept = Any[]
    F6(w) = (push!(kept, w); 0.5 .* w .- 1)
    solve_root(F6, [0.0], Picard(); maxiters=3)
    ours = copy.(kept); empty!(kept)
    R.solve_root(F6, [0.0], R.Picard(); maxiters=3)
    @test ours == kept
    # 6. Coefficients are checked at init (C3), even when no step would be taken.
    @test_throws ArgumentError init(RootEquation(identity, [0.0]), Picard(damping=Inf))
end

@testset "Q11b ColumnRoots (C7: the interface alone)" begin
    tol = Tolerance(atol=1e-10, rtol=0)
    H = Symmetric([2.0 1.0; 1.0 3.0])
    root = [1.0, -2.0]
    r(u) = H * (u - root)
    E(u) = dot(u - root, r(u)) / 2
    p = descent_problem(r, E, _ -> H)
    U0 = [0.0 0.5 -1.0; 0.0 0.25 3.0]
    for alg in (NewtonDescent(), TrustRegion())
        direct = solve_columns(p, U0, alg; tol, maxiters=20)
        cache = init(ColumnRoots(p, U0), alg; tol, maxiters=20)
        @test solve!(cache) == direct
        @test solve!(cache) == direct
        U1 = U0 .+ 1
        @test solve!(reinit!(cache; U0=U1)) == solve_columns(p, U1, alg; tol, maxiters=20)
        @test_throws DimensionMismatch reinit!(cache; U0=zeros(2, 2))
        @test_throws ArgumentError reinit!(cache; U0=Float32.(U0))
        @test_throws ArgumentError reinit!(cache; problem=(; residual=identity))
        @test_throws ArgumentError init(ColumnRoots(p, U0), alg; tol, maxiters=-1)
        @test iszero(U0 .- [0.0 0.5 -1.0; 0.0 0.25 3.0])
    end
end
