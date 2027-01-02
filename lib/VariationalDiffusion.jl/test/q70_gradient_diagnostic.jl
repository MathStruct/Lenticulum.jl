# Q70: does `implicit_pullback` say so when the root it gets is not good enough for a gradient?
#
# The instances, the 256-bit oracle and the fold are those of `q68_implicit_gradients.jl`; the true relative error of every gradient is known.
# Fast tier: the estimate against that error, the verdicts of both solvers, what the check leaves alone, and a known limit.
# Slow tier (LENTICULUM_SLOW_TESTS=true or only): the sweep of the condition number on instances of its own (seeds 101 on), the comparison with three
# other diagnostics, and the acceptance criterion written in `implicit.md` before it was run.
@isdefined(q68_run) || include("q68_implicit_gradients.jl")

# The root, and one gradient without the check, with its error; `nothing` where another check refuses, or the solve does.
function q70_unchecked(inst, ad, ::Type{T}, ls = DenseSolve(); solve = true, kw...) where {T}
    m, ps = q68_relation(inst.kind, ad, inst.q[(:S, :c, :V, :b, :W)], T)
    ρ = T[inst.q.ρ; fill(T(Inf), Q68_N - Q68_NF)]
    sol = solve ? first(implicit_infer(m, inst.q.z₀, ρ, ps, NamedTuple(); z_init = inst.start, kw...)) :
          ImplicitSolution(T.(inst.z★), zero(T), 0, true, true)
    pull(; kw...) = implicit_pullback(m, sol, inst.q.z₀, ρ, inst.z̄, ps, NamedTuple(); linsolve = ls, kw...)
    g = try
        pull(check_root = false)
    catch e
        e isa ArgumentError ? (return nothing) : rethrow()
    end
    return (; m, ps, ρ, sol, pull, g, error = q68_errors(g, inst),
            beside_ρ = q68_errors(merge(g, (; ρ = T[inst.exact.ρ; zeros(T, Q68_N - Q68_NF)])), inst))         # the error of the other cotangents
end
function q70_verdict(pull)
    logger = Test.TestLogger(min_level = Base.CoreLogging.Warn)
    try
        Base.CoreLogging.with_logger(pull, logger)
    catch e
        e isa ArgumentError && occursin("not close enough to a root", e.msg) ? (return :refused) : rethrow()
    end
    any(l -> occursin("could not be decided", l.message), logger.logs) && return :undecided
    return any(l -> occursin("one Newton step", l.message), logger.logs) ? :warned : :ok
end

# The four diagnostics at a solution, written out with dense matrices and beside the package's own estimate (`package`). d = J⁻¹r, z⁺ = z - d:
#   second_adjoint  the adjoint solved again with J(z⁺): |λ⁺ - λ|/|λ|                    + 1 residual, 1 Jacobian
#   defect          |J⁻ᵀ(b - J(z⁺)ᵀλ)|/|λ|, what the package does                           + 1 residual, 1 VJP, 2 solves
#   quotient        |(b - J(z⁺)ᵀλ)·d| / |b·d|, the relative change of the stiffness seen by b and d   + 1 residual, 1 VJP, 1 solve
#   contraction     2|J⁻¹r(z⁺)|/|d|, Newton's own rate                                       + 2 residuals, 2 solves
# and the error of the gradient taken at z⁺ with the second adjoint: the remedy "refine the root" instead of a warning.
function q70_diagnostics(run, inst, ::Type{T}) where {T}
    (; m, ps, ρ, sol) = run
    F = 1:Q68_NF
    residual(z) = first(implicit_residual(m, z, inst.q.z₀, ρ, ps, NamedTuple()))[F]
    jacobian(z) = prior_jacobian(m, z, ps, NamedTuple(); coords = F) + Diagonal(ρ[F] .^ 2)
    b, J = inst.z̄[F], jacobian(sol.z)
    λ, d = J' \ b, J \ residual(sol.z)
    z⁺ = copy(sol.z)
    z⁺[F] .-= d
    J⁺ = jacobian(z⁺)
    λ⁺, q = J⁺' \ b, b .- J⁺' * λ
    package = VariationalDiffusion._adjoint_change(m, sol.z, inst.q.z₀, ρ, b, λ, ps, NamedTuple(), nothing, r -> J \ r, q -> J' \ q)
    refined = VariationalDiffusion._implicit_cotangents(m, z⁺, inst.q.z₀, ρ, inst.z̄, -λ⁺, .!isinf.(ρ), ps, NamedTuple())
    return (; package, second_adjoint = norm(λ⁺ - λ) / norm(λ), defect = norm(J' \ q) / norm(λ), quotient = abs(dot(q, d) / dot(b, d)),
            contraction = 2 * norm(J \ residual(z⁺)) / norm(d), refined = q68_errors(refined, inst))
end

# g(z) = z (|z_F|² - z₃) on two free coordinates: the answers are the circle |z_F|² = z₃, and d|z_F|²/dz₃ = 1
struct Q70Circle <: VariationalDiffusion.AbstractImplicitRelation end
VariationalDiffusion.prior_field(::Q70Circle, z, ps, st) = ([z[1:2] .* (z[1]^2 + z[2]^2 - z[3]); 0.0], st)
VariationalDiffusion.prior_jacobian(::Q70Circle, z, ps, st; coords = :) =
    ForwardDiff.jacobian(y -> first(VariationalDiffusion.prior_field(Q70Circle(), y, ps, st)), z)[coords, coords]
VariationalDiffusion._params_cotangent(::Q70Circle, z, λ, ps, st) = ps

# the fold z₁² = z₃ beside a stiff coordinate z₂ + bend z₂²/2 = 0, seen in coordinates y = Qz of the free block. Its block is symmetric, which
# `symmetric` declares, so that `KrylovSolve` takes MINRES
struct Q70Fold{M} <: VariationalDiffusion.AbstractImplicitRelation
    Q::M
    bend::Float64
    symmetric::Bool
end
Q70Fold(Q; bend = 0.0, symmetric = false) = Q70Fold(Q, bend, symmetric)
VariationalDiffusion._symmetric_block(m::Q70Fold) = m.symmetric
function VariationalDiffusion.prior_field(m::Q70Fold, y, ps, st)
    z = m.Q' * y[1:2]
    return ([m.Q * [z[1]^2 - y[3], z[2] + m.bend * z[2]^2 / 2]; zero(y[3])], st)
end
VariationalDiffusion.prior_jacobian(m::Q70Fold, y, ps, st; coords = :) =
    ForwardDiff.jacobian(y -> first(VariationalDiffusion.prior_field(m, y, ps, st)), y)[coords, coords]
VariationalDiffusion._params_cotangent(::Q70Fold, z, λ, ps, st) = ps
# a soft coordinate x that the stiff one, y, couples to only away from y = δ: F = (ax + kt²/2, y + kxt + ht²/2), t = y - δ. The Jacobian is symmetric
struct Q70Coupled{T} <: VariationalDiffusion.AbstractImplicitRelation
    a::T
    k::T
    h::T
    δ::T
end
function VariationalDiffusion.prior_field(m::Q70Coupled, z, ps, st)
    x, t = z[1], z[2] - m.δ
    return ([m.a * x + m.k * t^2 / 2, z[2] + m.k * x * t + m.h * t^2 / 2], st)
end
VariationalDiffusion.prior_jacobian(m::Q70Coupled, z, ps, st; coords = :) =
    ForwardDiff.jacobian(z -> first(VariationalDiffusion.prior_field(m, z, ps, st)), z)[coords, coords]
VariationalDiffusion._params_cotangent(::Q70Coupled, z, λ, ps, st) = ps
VariationalDiffusion._symmetric_block(::Q70Coupled) = true
# g(z) = h z
struct Q70Line{T} <: VariationalDiffusion.AbstractImplicitRelation
    h::T
end
VariationalDiffusion.prior_field(m::Q70Line, z, ps, st) = (m.h .* z, st)
VariationalDiffusion.prior_jacobian(m::Q70Line, z, ps, st; coords = :) = fill(m.h, 1, 1)[coords, coords]
VariationalDiffusion._params_cotangent(::Q70Line, z, λ, ps, st) = ps

@testset verbose = true "Q70: the root behind an implicit gradient" begin
    @testset "the estimate is the error, and the verdict follows it ($kind)" for kind in (:field, :energy)
        ad = q68_backend(kind)
        for seed in 1:4, κ in (1e2, 1e4, 1e6)
            inst = q68_instance(Xoshiro(seed), kind, κ, Float64)
            run = q70_unchecked(inst, ad, Float64)
            d = q70_diagnostics(run, inst, Float64)
            @test d.package ≈ d.defect rtol = 1e-3 atol = 1e-12
            run.error > 1e-6 && @test 1 / 3 < d.package / run.error < 3
            verdict = q70_verdict(run.pull)
            @test verdict === (d.package < 1e-2 ? :ok : :warned)
            # the check changes nothing of what is returned
            checked = Base.CoreLogging.with_logger(run.pull, Base.CoreLogging.NullLogger())
            @test checked.z₀ == run.g.z₀ && checked.ρ == run.g.ρ && checked.ps == run.g.ps
            for (_, ls) in q68_solvers(kind, Float64)[2:end]
                @test q70_verdict(q70_unchecked(inst, ad, Float64, ls).pull) === verdict
            end
        end
    end

    @testset "Float32: flagged where wrong, silent where good" begin
        for seed in 1:4, κ in (10, 30, 100)
            inst = q68_instance(Xoshiro(seed), :energy, κ, Float32)
            run = q70_unchecked(inst, AutoZygote(), Float32)
            run.error < 5e-3 && @test q70_verdict(run.pull) === :ok
            run.error > 2e-2 && @test q70_verdict(run.pull) !== :ok
        end
    end

    @testset "check_root = false returns what is refused at a fold" begin
        s = q68_schedule(Float64)
        m = ImplicitDiffusion(NoisePredictor(Q68Fold(), s; ad = AutoForwardDiff()), FieldNodes([Q68_T], zeros(3, 1), [1.0]);
                              λ = alpha(s, Q68_T) / sigma(s, Q68_T))
        z₀, ρ = [0.0, 0.0, 0.0], [0.0, 0.0, Inf]
        sol, _ = implicit_infer(m, z₀, ρ, NamedTuple(), NamedTuple(); z_init = [0.5, 0.1, 0.0])
        pull(z̄; kw...) = implicit_pullback(m, sol, z₀, ρ, z̄, NamedTuple(), NamedTuple(); kw...)
        @test sol.converged && sol.stable
        for ls in (DenseSolve(), KrylovSolve())
            @test_throws "not close enough to a root" pull([1.0, 0.0, 0.0]; linsolve = ls)
            @test pull([1.0, 0.0, 0.0]; linsolve = ls, check_root = false).z₀[3] ≈ 1 / 2sol.z[1] rtol = 1e-6
        end
        # Known limit: the estimate is of the adjoint as a whole. A cotangent almost blind to the fold gives an adjoint whose size is that of the
        # good coordinate, and the cotangent of the clamp, which is wrong at c = 0 whatever its size, passes in silence.
        @test_broken q70_verdict(() -> pull([1e-9, 1.0, 0.0])) !== :ok
    end

    # Review of #314 (`replies/L-022-314.md` and `L-022-314-second.md` on `mail/local`): a tolerance of 1e-4 on the residual of the check's solve was met without the
    # soft coordinate, and a rule that looked along the seed stopped where the soft coordinate had 9 % of `seed ⋅ d`, for `soft` of 1e-10
    @testset "a fold beside a larger residual in a stiff coordinate, turned by $angle" for angle in (0.0, 0.3, 1.2)
        Q = [cos(angle) -sin(angle); sin(angle) cos(angle)]
        m, z₀, ρ = Q70Fold(Q), zeros(3), [0.0, 0.0, Inf]
        for soft in (1e-5, 1e-6, 1e-7, 1e-8, 1e-10, 1e-11), stiff in (5e-10, 1e-12, 0.0), seed in ([1.0, 0.0], [1.0, 1.0], [1e-5, 1.0])
            sol, _ = implicit_infer(m, z₀, ρ, (;), (;); z_init = [Q * [soft, stiff]; 0.0], tol = 1e-9)
            @test sol.converged && sol.stable && sol.iters == 0
            pull(; kw...) = implicit_pullback(m, sol, z₀, ρ, [Q * seed; 0.0], (;), (;); kw...)
            # λ is (seed₁/2soft, seed₂), and the Newton step takes half of `soft`, which changes λ₁ by half
            λ₁ = seed[1] / 2soft
            expected = λ₁ / 2 < 0.25 * hypot(λ₁, seed[2]) ? :warned : :refused
            @test q70_verdict(pull) === expected
            @test q70_verdict(() -> pull(linsolve = KrylovSolve())) === expected
            symmetric(ls) = implicit_pullback(Q70Fold(Q; symmetric = true), sol, z₀, ρ, [Q * seed; 0.0], (;), (;); linsolve = ls)
            @test q70_verdict(() -> symmetric(KrylovSolve(method = :minres))) === expected
            @test q70_verdict(() -> pull(linsolve = KrylovSolve(rtol = 1e-3))) !== :ok
            # with one step the check is sometimes finished and mostly not; neither is silent
            @test q70_verdict(() -> pull(linsolve = KrylovSolve(maxiters = 1))) in (:undecided, :refused)
        end
        # the case of the review, which came back as 50000 without a warning
        sol, _ = implicit_infer(m, z₀, ρ, (;), (;); z_init = [Q * [1e-5, 5e-10]; 0.0], tol = 1e-9)
        @test q70_verdict(() -> implicit_pullback(m, sol, z₀, ρ, [Q * [1.0, 0.0]; 0.0], (;), (;); linsolve = KrylovSolve(maxiters = 1))) === :undecided
        # the second solve: the change of J is largest in the stiff coordinate, and that of λ in the soft one
        curved = Q70Fold(Q; bend = 4e6)
        sol, _ = implicit_infer(curved, z₀, ρ, (;), (;); z_init = [Q * [1e-8, 5e-10]; 0.0], tol = 1e-9)
        for ls in (DenseSolve(), KrylovSolve())
            @test sol.iters == 0 && q70_verdict(() -> implicit_pullback(curved, sol, z₀, ρ, [Q * [2e-7, 1.0]; 0.0], (;), (;); linsolve = ls)) === :refused
        end
    end

    # Third review of #314 (`L-022-314-third.md`): the change q of the system is (4e-7, 5e-3) for a seed of (0, 1). Its soft part is below the rounding
    # of the seed in Float32 and not below its own, and it makes 40 % of the change of λ
    @testset "a change of the system that is small beside the seed ($T)" for T in (Float32, Float64)
        δ = T(1e-4)
        m, z₀, ρ = Q70Coupled(T(1e-6), T(4e-7) / δ, T(5e-3) / δ, δ), zeros(T, 2), fill(T(1e-6), 2)
        sol = ImplicitSolution([zero(T), δ], zero(T), 0, true, true)
        pull(ls) = implicit_pullback(m, sol, z₀, ρ, T[0, 1], (;), (;); linsolve = ls)
        # in Float32 the dense solver refuses it earlier, for its condition number of 1e6
        @test_throws (T === Float32 ? "singular or nearly so" : "not close enough to a root") pull(DenseSolve())
        for method in (:gmres, :minres)
            @test q70_verdict(() -> pull(KrylovSolve(; rtol = 1e-5, method))) === :refused
        end
    end

    @testset "known limit: a fold below the rounding of the residual" begin
        # second review of #314: what is left of the residual, 1e-26, is rounding beside 5e-10. In turned coordinates the residual itself does not hold it
        m, z₀, ρ = Q70Fold([1.0 0.0; 0.0 1.0]), zeros(3), [0.0, 0.0, Inf]
        sol, _ = implicit_infer(m, z₀, ρ, (;), (;); z_init = [1e-13, 5e-10, 0.0], tol = 1e-9)
        pull(ls) = implicit_pullback(m, sol, z₀, ρ, [1.0, 0.0, 0.0], (;), (;); linsolve = ls)
        @test q70_verdict(() -> pull(DenseSolve())) === :refused
        @test_broken q70_verdict(() -> pull(KrylovSolve())) !== :ok
    end

    @testset "a Newton step of zero changes nothing ($(nameof(typeof(ls))))" for ls in (DenseSolve(), KrylovSolve(rtol = 1e-6))
        # the gradient is exact for this h, and only rounding is left of the defect. The dense solver refuses it earlier, for its cancellation (Q69)
        h = -1.0f0 + 3 * eps(Float32)
        sol = ImplicitSolution(zeros(Float32, 1), 0.0f0, 0, true, true)
        pull(; kw...) = implicit_pullback(Q70Line(h), sol, zeros(Float32, 1), ones(Float32, 1), [7.0f0], (;), (;); linsolve = ls, kw...)
        if ls isa DenseSolve
            @test_throws "singular or nearly so" pull()
        else
            @test q70_verdict(pull) === :ok
        end
        J, λ = fill(h + 1, 1, 1), [7 / (h + 1)]
        e = VariationalDiffusion._adjoint_change(Q70Line(h), sol.z, sol.z, ones(Float32, 1), [7.0f0], λ, (;), (;), nothing, r -> J \ r, q -> J' \ q)
        @test e === 0.0f0
    end

    @testset "known limit: a cotangent of ρ that nearly cancels" begin
        # ρ̄ = 2ρ(z - z₀)λ also carries the error of z itself, relative to z - z₀. The estimate is of λ alone: λ is right to 3e-3 here, and ρ̄ is off by 9 %.
        # Counting it would flag every query whose targets agree with its answer, where ρ̄ is rightly near zero.
        run = q70_unchecked(q68_instance(Xoshiro(108), :energy, exp10(1.5), Float32), AutoZygote(), Float32; tol = 3.0f-3)
        @test run.error > 5e-2 && run.beside_ρ < 1e-2
        @test_broken q70_verdict(run.pull) !== :ok
    end

    @testset "across an orbit ($(nameof(typeof(ls))))" for ls in (DenseSolve(), KrylovSolve())
        # at |z_F|² = (1 + x) z₃ the derivative of |z_F|² comes out as 2(1 + x)/(2 + 3x), about 1 - x/2, for 1
        for (x, verdict) in ((1e-6, :ok), (1e-3, :ok), (0.1, :warned), (1.0, :refused)), b in (1.0, 1e-4)
            z = [sqrt((1 + x) * b) .* [cos(0.7), sin(0.7)]; b]
            sol = ImplicitSolution(z, 0.0, 0, true, true)
            pull(; kw...) = implicit_pullback(Q70Circle(), sol, [0.0, 0.0, b], [0.0, 0.0, Inf], [2 .* z[1:2]; 0.0], (;), (;);
                                              linsolve = ls, generators = ([0 -1.0 0; 1 0 0; 0 0 0],), kw...)
            @test q70_verdict(pull) === verdict
            @test pull(check_root = false).z₀[3] ≈ 2 * (1 + x) / (2 + 3x) rtol = 1e-6
        end
    end
end

# --- the sweep (slow tier) ---------------------------------------------------------------------------------------------
# "wrong" is a relative error above 2e-2 and "good" one below 5e-3; between them either verdict passes. `limit` is the condition number up to which the
# table of Q68 calls the relation well conditioned, after `implicit_infer`. The mode `:loose` (curved relations only) was added after the first run, in
# which few gradients were wrong: a tolerance a thousand times the default one (839 times in Float32) makes many.
const Q70_WRONG, Q70_GOOD = 2e-2, 5e-3
q70_limit(::Type{Float64}, bend, mode) = bend == 0 ? 1e9 : mode === :default ? 1e1 : 1e4
q70_limit(::Type{Float32}, bend, mode) = bend == 0 ? 1e4 : mode === :default ? 30 : 1e2

Q68_SLOW && @testset "Q70 sweep" begin
    names = (:second_adjoint, :defect, :quotient, :contraction)
    lines = String[]
    for T in (Float64, Float32), kind in (:field, :energy), backend in (kind === :field && T === Float64 ? (true, false) : (true,)), bend in (1, 0)
        ad = backend ? q68_backend(kind) : nothing
        κs = bend == 1 ? (T === Float64 ? exp10.(1:7) : exp10.(1:0.5:3)) : (T === Float64 ? exp10.(1:2:15) : exp10.(1:7))
        insts = fetch.([Threads.@spawn(q68_instance(Xoshiro(s), kind, κ, T; bend)) for κ in κs for s in 101:112])
        for mode in (bend == 1 ? (:default, :tight, :exact, :loose) : (:default, :tight, :exact))
            tol = mode === :loose ? (T === Float64 ? 1e-6 : 3f-3) : mode === :default ? (T === Float64 ? 1e-9 : 30eps(T)) : (T === Float64 ? 1e-14 : 5eps(T))
            rows = map(insts) do inst
                run = q70_unchecked(inst, ad, T; solve = mode !== :exact, tol)
                run === nothing ? nothing : (; inst.cond, run.error, run.beside_ρ, verdict = q70_verdict(run.pull), q70_diagnostics(run, inst, T)...)
            end
            rows = [r for r in rows if r !== nothing]
            wrong, good = [r for r in rows if r.error > Q70_WRONG], [r for r in rows if r.error < Q70_GOOD]
            well = [r for r in rows if r.cond < 3q70_limit(T, bend, mode)]
            if ad !== nothing && mode in (:default, :tight)                                    # the criterion
                @test all(r -> r.verdict !== :ok, wrong)
                @test all(r -> r.verdict === :ok, [r for r in well if r.error < Q70_GOOD])
                @test all(r -> r.error > 0.1, [r for r in rows if r.verdict === :refused])
            end
            # with a loose tolerance what slips through is the cotangent of ρ alone (the known limit above)
            mode === :loose && @test all(r -> r.verdict !== :ok, [r for r in rows if r.beside_ρ > Q70_WRONG])
            mode === :loose && @test all(r -> r.error > 0.1, [r for r in rows if r.verdict === :refused])
            missed = join((count(r -> !(r[n] >= 1e-2), wrong) for n in names), "/")
            false_ = join((count(r -> !(r[n] < 1e-2), good) for n in names), "/")
            flagged = [r for r in rows if r.verdict !== :ok]
            sig(x) = round(x; sigdigits = 1)
            refused = [r.error for r in rows if r.verdict === :refused]
            push!(lines, join((rpad("$T $kind $(ad === nothing ? "none" : "AD") $(bend == 1 ? "curved" : "linear") $mode", 36),
                "$(length(rows)) runs, $(length(wrong)) wrong, $(length(good)) good", "missed $missed",
                "false alarms $false_ (flagged $(count(r -> r.verdict !== :ok, well)) of $(length(well)) well conditioned)",
                "refused $(length(refused)), smallest error $(sig(minimum(refused; init = Inf)))",
                "flagged: worst $(sig(maximum(r.error for r in flagged; init = 0.0))), refined $(sig(maximum(r.refined for r in flagged; init = 0.0)))"), " | "))
        end
    end
    @info "Q70 sweep, for second_adjoint/defect/quotient/contraction at a threshold of 1e-2\n" * join(lines, "\n")
end
