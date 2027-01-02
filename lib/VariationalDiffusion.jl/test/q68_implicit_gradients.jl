# Q68: the implicit gradients of `implicit_infer` against an oracle that shares no code with them.
#
# The relation: g(z) = S z + c + V (b ⊙ tanh(W z)), as a noise predictor (J_FF not symmetric) or, with V = Wᵀ and
# sym(S) for S, as the gradient of an energy (J_FF symmetric). The free block J_FF = H^½ (I + K) H^½ at a chosen root is
# manufactured with K skew and H positive definite of a chosen condition number, so the root is stable at every condition.
#
# The oracle: the root by Newton in 256-bit arithmetic on the formula above, written out here, and the derivative by the
# implicit function theorem with derivatives written by hand. It is itself checked by directional differences of the
# 256-bit root with h = 1e-25, where neither truncation nor rounding is visible. Its inputs are the working-precision
# numbers the package gets, so the error of a gradient is all of the package's making (and includes the rounding of the
# schedule's constants, which are 1 only to an ulp in the field's scale).
#
# Fast tier: one backend per kind with every solver at moderate condition, and the refusals. Slow tier
# (LENTICULUM_SLOW_TESTS=true or only): the same with every backend, and the sweep of the condition number, whose
# measured limits are the table of `implicit.md`.
# Self-contained: `include` it after `using` the packages below. Mooncake (not in this environment) and Reactant (its
# own suite) are not covered.
using VariationalDiffusion, LuxCore, LinearAlgebra, Random, Test
using DifferentiationInterface: DifferentiationInterface
using ADTypes: AutoZygote, AutoForwardDiff, AutoEnzyme
import Zygote, ForwardDiff, Enzyme

# in the arithmetic of the run: with a Float64 schedule the node input, and so the network, is Float64 at any state
q68_schedule(::Type{T}) where {T} = VPSDE(; βmin = T(0.1), βmax = T(20))
const Q68_T = 0.05
const Q68_NF, Q68_N, Q68_M = 4, 6, 3                 # free, all, hidden units

# --- the relation, as the package sees it ------------------------------------------------------------------------
struct Q68Field{T} <: LuxCore.AbstractLuxLayer
    α::T
end
function (l::Q68Field)((x, _), ps, st)
    z = vec(x) ./ l.α
    return (ps.S * z .+ ps.c .+ ps.V * (ps.b .* tanh.(ps.W * z)), st)
end
struct Q68Energy{T} <: LuxCore.AbstractLuxLayer
    α::T
end
function (l::Q68Energy)((x, _), ps, st)
    z = vec(x) ./ l.α
    return (dot(z, ps.S * z) / 2 + dot(ps.c, z) + sum(ps.b .* log.(cosh.(ps.W * z))), st)
end
# the same field with its parameters inside, for a predictor without a backend: input gradients only
struct Q68Fixed{T,P} <: LuxCore.AbstractLuxLayer
    α::T
    p::P
end
(l::Q68Fixed)(xt, ps, st) = Q68Field(l.α)(xt, l.p, st)

function q68_relation(kind, ad, ps, ::Type{T}) where {T}
    s = q68_schedule(T)
    α, σ = alpha(s, T(Q68_T)), sigma(s, T(Q68_T))
    node = FieldNodes(T[Q68_T], zeros(T, Q68_N, 1), T[1])
    kind === :energy && return (ImplicitDiffusion(NoisePredictor(EnergyNetwork(Q68Energy(α)), s; ad), node; λ = (α / σ)^2), ps)
    ad === nothing && return (ImplicitDiffusion(NoisePredictor(Q68Fixed(α, ps), s), node; λ = α / σ), NamedTuple())
    return (ImplicitDiffusion(NoisePredictor(Q68Field(α), s; ad), node; λ = α / σ), ps)
end

# --- the oracle ----------------------------------------------------------------------------------------------------
q68_big(x::AbstractArray) = BigFloat.(x)
q68_big(q::NamedTuple) = map(q68_big, q)
q68_axpy(q, h, d) = map((a, b) -> a .+ h .* b, q, d)
q68_dot(a, b) = sum(sum(x .* y) for (x, y) in zip(a, b))

# a query q = (z₀, ρ, S, c, V, b, W), ρ on the free coordinates 1:nF; an energy ties V = Wᵀ and reads sym(S)
q68_parts(kind, q) = kind === :energy ? ((q.S .+ q.S') ./ 2, permutedims(q.W)) : (q.S, q.V)
function q68_residual_jacobian(kind, q, z)
    S, V = q68_parts(kind, q)
    u = tanh.(q.W * z)
    J = S .+ V * (q.b .* (1 .- u .^ 2) .* q.W)
    r = S * z .+ q.c .+ V * (q.b .* u)
    F = 1:Q68_NF
    return (r[F] .+ q.ρ .^ 2 .* (z[F] .- q.z₀[F]), J)
end
function q68_root(kind, q, z)
    F = 1:Q68_NF
    z = [z[F]; q.z₀[(Q68_NF + 1):end]]
    for _ in 1:100
        r, J = q68_residual_jacobian(kind, q, z)
        d = (J[F, F] + Diagonal(q.ρ .^ 2)) \ r
        z[F] .-= d
        norm(d) < big"1e-45" && return z
    end
    error("the oracle's Newton iteration did not converge")
end
# the derivative of ⟨z̄, z★⟩ in every entry of q
function q68_gradient(kind, q, z, z̄)
    F, C = 1:Q68_NF, (Q68_NF + 1):Q68_N
    _, J = q68_residual_jacobian(kind, q, z)
    λ = zeros(BigFloat, Q68_N)
    λ[F] .= -((J[F, F] + Diagonal(q.ρ .^ 2))' \ z̄[F])
    _, V = q68_parts(kind, q)
    u = tanh.(q.W * z)
    Vλ = V' * λ
    dW = (q.b .* (1 .- u .^ 2) .* Vλ) * z'
    dS = λ * z'
    dV = λ * (q.b .* u)'
    kind === :energy && (dW .+= dV'; dS = (dS .+ dS') ./ 2; dV = zero(dV))
    return (z₀ = [.-(q.ρ .^ 2) .* λ[F]; z̄[C] .+ (J' * λ)[C]], ρ = 2 .* q.ρ .* (z[F] .- q.z₀[F]) .* λ[F],
            S = dS, c = λ, V = dV, b = u .* Vλ, W = dW)
end

# --- random instances of a given condition number --------------------------------------------------------------------
function q68_instance(rng, kind, κ, ::Type{T}; bend = 1) where {T}
    F = 1:Q68_NF
    Q = Matrix(qr(randn(rng, Q68_NF, Q68_NF)).Q)
    R = Q * Diagonal(sqrt.(exp10.(range(0, -log10(κ), length = Q68_NF)))) * Q'
    K = kind === :energy ? zeros(Q68_NF, Q68_NF) : (A = randn(rng, Q68_NF, Q68_NF); (A .- A') ./ 4)
    W = randn(rng, Q68_M, Q68_N) ./ 2
    V = kind === :energy ? permutedims(W) : randn(rng, Q68_N, Q68_M) ./ 2
    b, ρ, z = bend .* (0.3 .+ rand(rng, Q68_M)), 0.2 .+ 0.3 .* rand(rng, Q68_NF), randn(rng, Q68_N)
    z₀ = [z[F] .+ randn(rng, Q68_NF) ./ 2; z[(Q68_NF + 1):end]]
    S = randn(rng, Q68_N, Q68_N) ./ 2
    kind === :energy && (S = (S .+ S') ./ 2)
    u = tanh.(W * z)
    S[F, F] .= R * (I + K) * R .- (V * (b .* (1 .- u .^ 2) .* W))[F, F] .- Diagonal(ρ .^ 2)
    kind === :energy && (S .= (S .+ S') ./ 2)
    c = randn(rng, Q68_N)
    c[F] .-= (S * z .+ c .+ V * (b .* u))[F] .+ ρ .^ 2 .* (z[F] .- z₀[F])
    q = map(a -> T.(a), (; z₀, ρ, S, c, V, b, W))        # from here on only the rounded numbers count
    qb = q68_big(q)
    z★ = q68_root(kind, qb, big.(z))
    z̄ = T.(randn(rng, Q68_N))
    _, J = q68_residual_jacobian(kind, qb, z★)
    JFF = Float64.(J[F, F] + Diagonal(qb.ρ .^ 2))
    return (; kind, q, qb, z★, z̄, z̄b = big.(z̄), cond = cond(JFF), stable = isposdef(Symmetric((JFF .+ JFF') ./ 2)),
            exact = q68_gradient(kind, qb, z★, big.(z̄)), start = T.(z .+ 0.3 / κ .* randn(rng, Q68_N)))
end

# --- one gradient of the package -------------------------------------------------------------------------------------
q68_error(ours, exact) = Float64(norm(BigFloat.(vec(ours)) .- vec(exact)) / norm(vec(exact)))
# the largest relative error over the cotangents: targets and clamps, precisions, and the parameters together. A parameter
# that the relation has and the result lacks is an infinite error. Without a backend the relation has none (`q68_relation`):
# the package has no parameter gradient for it, and only targets, clamps and precisions are compared
q68_leaves(kind, ad) = kind === :energy ? (:S, :c, :b, :W) : ad === nothing ? () : (:S, :c, :V, :b, :W)
function q68_errors(g, inst, ad)
    e = inst.exact
    leaves = q68_leaves(inst.kind, ad)
    all(k -> haskey(g.ps, k) && g.ps[k] isa AbstractArray, leaves) || return Inf
    ps = isempty(leaves) ? 0.0 :
         q68_error(reduce(vcat, [vec(g.ps[k]) for k in leaves]), reduce(vcat, [vec(e[k]) for k in leaves]))
    return max(q68_error(g.z₀, e.z₀), q68_error(g.ρ[1:Q68_NF], e.ρ), ps)
end
# `(error, outcome)`: outcome is :ok, :warned, or why there is no gradient (:notconverged, :unstable, :singular, or
# :far, a root too far off for a gradient, Q70).
# With `solve` the answer comes from `implicit_infer`, else it is the exact root rounded, which isolates the adjoint.
function q68_run(inst, ad, ls, ::Type{T}; solve::Bool, kw...) where {T}
    m, ps = q68_relation(inst.kind, ad, inst.q[(:S, :c, :V, :b, :W)], T)
    ρ = T[inst.q.ρ; fill(T(Inf), Q68_N - Q68_NF)]
    sol = solve ? first(implicit_infer(m, inst.q.z₀, ρ, ps, NamedTuple(); z_init = inst.start, linsolve = ls, kw...)) :
          ImplicitSolution(T.(inst.z★), zero(T), 0, true, true)
    sol.converged || return (Inf, :notconverged)
    logger = Test.TestLogger(min_level = Base.CoreLogging.Warn)
    g = try
        Base.CoreLogging.with_logger(() -> implicit_pullback(m, sol, inst.q.z₀, ρ, inst.z̄, ps, NamedTuple(); linsolve = ls), logger)
    catch e
        e isa ArgumentError || rethrow()
        return (Inf, occursin("singular or nearly so", e.msg) ? :singular : occursin("unstable root", e.msg) ? :unstable :
                     occursin("not close enough to a root", e.msg) ? :far : rethrow())
    end
    @assert eltype(g.z₀) === T
    return (q68_errors(g, inst, ad), isempty(logger.logs) ? :ok : :warned)
end

const Q68_ENZYME = AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse))
q68_backends(kind) = kind === :energy ?
    ["Zygote" => AutoZygote(), "ForwardDiff over Zygote" => DifferentiationInterface.SecondOrder(AutoForwardDiff(), AutoZygote())] :
    ["none" => nothing, "ForwardDiff" => AutoForwardDiff(), "Zygote" => AutoZygote(), "Enzyme" => Q68_ENZYME]
q68_tight(::Type{Float64}) = 1e-13
q68_tight(::Type{Float32}) = 1f-6
q68_solvers(kind, T) = [["dense" => DenseSolve(), "GMRES" => KrylovSolve(rtol = q68_tight(T), method = :gmres)];
                        kind === :energy ? ["MINRES" => KrylovSolve(rtol = q68_tight(T), method = :minres)] : []]

# What the error may be, and it is in the sweep: the adjoint at an accurate root, κε for an AD backend and κ times the
# error of the differences without one; after the solve, also κ² times the requested tolerance. The κ² is an estimate (the
# root is off by up to κ·residual, and the curvature along the soft direction changes by that much relative to 1/κ); the
# sweep checks the bound, not the argument: it records neither the residual nor the distance to a fold.
q68_adjoint_bound(ad, κ, T) = 30κ * (ad === nothing ? (T === Float64 ? 3e-11 : 3e-6) : eps(T))
q68_solve_bound(ad, κ, T, tol, bend) = q68_adjoint_bound(ad, κ, T) + 30 * tol * (bend == 0 ? κ : κ^2)

const Q68_TIER = get(ENV, "LENTICULUM_SLOW_TESTS", "false")
const Q68_SLOW = Q68_TIER in ("true", "only")
# the backend that stands for the others where compiling all of them would take minutes
q68_one(kind) = kind === :energy ? "Zygote" : "ForwardDiff"
q68_backend(kind) = Dict(q68_backends(kind))[q68_one(kind)]
q68_tested(kind) = filter(((name, _),) -> Q68_SLOW || name == q68_one(kind), q68_backends(kind))

# --- fold and cubic: one free coordinate that bends, one that does not, and a clamp c -----------------------------------
# g = (z₁² - c, 2z₂): the roots z₁ = ±√c meet at the fold c = 0 and there is none for c < 0; dz₁/dc = 1/(2√c)
struct Q68Fold <: LuxCore.AbstractLuxLayer end
# g = (z₁³ - z₁ - c, 2z₂): the upper branch ends at c = -2/(3√3) and the answer then jumps to the lower one
struct Q68Cubic <: LuxCore.AbstractLuxLayer end
q68_scaled(x) = vec(x) ./ alpha(q68_schedule(Float64), Q68_T)
(::Q68Fold)((x, _), ps, st) = (z = q68_scaled(x); ([z[1]^2 - z[3], 2z[2], zero(z[1])], st))
(::Q68Cubic)((x, _), ps, st) = (z = q68_scaled(x); ([z[1]^3 - z[1] - z[3], 2z[2], zero(z[1])], st))
# `(outcome, z₁, dz₁/dc)`
function q68_clamp_derivative(layer, c; start, linsolve = DenseSolve(), kw...)
    s = q68_schedule(Float64)
    m = ImplicitDiffusion(NoisePredictor(layer, s; ad = AutoForwardDiff()), FieldNodes([Q68_T], zeros(3, 1), [1.0]);
                          λ = alpha(s, Q68_T) / sigma(s, Q68_T))
    z₀, ρ = [0.0, 0.0, c], [0.0, 0.0, Inf]
    sol, _ = implicit_infer(m, z₀, ρ, NamedTuple(), NamedTuple(); z_init = [start, 0.1, c], linsolve, kw...)
    logger = Test.TestLogger(min_level = Base.CoreLogging.Warn)
    try
        g = Base.CoreLogging.with_logger(() -> implicit_pullback(m, sol, z₀, ρ, [1.0, 0.0, 0.0], NamedTuple(), NamedTuple(); linsolve), logger)
        return (isempty(logger.logs) ? :ok : :warned, sol.z[1], g.z₀[3])
    catch e
        e isa ArgumentError || rethrow()
        for (key, outcome) in ("singular or nearly so" => :singular, "unstable root" => :unstable, "non-converged" => :notconverged,
                               "not close enough to a root" => :far)
            occursin(key, e.msg) && return (outcome, sol.z[1], NaN)
        end
        rethrow()
    end
end

@testset verbose = true "Q68: implicit gradients" begin
    @testset "the oracle against directional differences of its own root ($kind)" for kind in (:field, :energy)
        rng = Xoshiro(680)
        for κ in (1e1, 1e6)
            inst = q68_instance(rng, kind, κ, Float64)
            @test inst.stable && κ / 3 < inst.cond < 3κ
            d = map(a -> big.(randn(rng, size(a)...)), inst.qb)
            kind === :energy && (d = merge(d, (V = zero(d.V),)))
            h = big"1e-25"
            ℓ(q) = dot(inst.z̄b, q68_root(kind, q, inst.z★))
            fd = (ℓ(q68_axpy(inst.qb, h, d)) - ℓ(q68_axpy(inst.qb, -h, d))) / 2h
            @test abs(fd / q68_dot(inst.exact, d) - 1) < 1e-20
        end
    end

    @testset "$kind, backend $name, $solver" for kind in (:field, :energy), (name, ad) in q68_tested(kind),
                                                 (solver, ls) in q68_solvers(kind, Float64)
        for seed in 1:3
            inst = q68_instance(Xoshiro(seed), kind, 1e2, Float64)
            e, outcome = q68_run(inst, ad, ls, Float64; solve = false)
            @test outcome === :ok && e < q68_adjoint_bound(ad, 1e2, Float64)
            e, outcome = q68_run(inst, ad, ls, Float64; solve = true, tol = 1e-13)
            @test outcome === :ok && e < q68_solve_bound(ad, 1e2, Float64, 1e-13, 1)
        end
    end

    @testset "Float32, $kind, $solver" for kind in (Q68_SLOW ? (:field, :energy) : (:energy,)), (solver, ls) in q68_solvers(kind, Float32)[1:(Q68_SLOW ? end : 1)]
        ad = q68_backend(kind)
        for seed in 1:3
            inst = q68_instance(Xoshiro(seed), kind, 10, Float32)
            e, outcome = q68_run(inst, ad, ls, Float32; solve = false)
            @test outcome in (:ok, :warned) && e < q68_adjoint_bound(ad, 10, Float32)
            e, outcome = q68_run(inst, ad, ls, Float32; solve = true)
            @test outcome in (:ok, :warned) && e < q68_solve_bound(ad, 10, Float32, 30eps(Float32), 1)
        end
    end

    # what `implicit_infer` returns, differenced: no oracle root, the package's own answers at q ± h d
    @testset "directional differences of implicit_infer ($kind)" for kind in (:field, :energy)
        ad = q68_backend(kind)
        for seed in 1:3, κ in (1e1, 1e2)
            rng = Xoshiro(seed)
            inst = q68_instance(rng, kind, κ, Float64)
            z★ = Float64.(inst.z★)
            function answer(q)
                m, ps = q68_relation(kind, ad, q[(:S, :c, :V, :b, :W)], Float64)
                ρ = [q.ρ; fill(Inf, Q68_N - Q68_NF)]
                return m, ps, ρ, first(implicit_infer(m, q.z₀, ρ, ps, NamedTuple(); z_init = z★, tol = 1e-14))
            end
            m, ps, ρ, sol = answer(inst.q)
            g = implicit_pullback(m, sol, inst.q.z₀, ρ, inst.z̄, ps, NamedTuple())
            d = map(a -> randn(rng, size(a)...), inst.q)
            h = 1e-5 / κ
            ends = [last(answer(q68_axpy(inst.q, s * h, d))) for s in (1, -1)]
            @test all(s -> s.converged && s.stable, ends)
            fd = dot(inst.z̄, ends[1].z .- ends[2].z) / 2h
            ours = q68_dot((g.z₀, g.ρ[1:Q68_NF], values(g.ps)...), values(d))
            @test ours ≈ fd rtol = 1e-5
        end
    end

    @testset "an unstable root is refused by every backend and solver ($kind)" for kind in (:field, :energy)
        inst = q68_instance(Xoshiro(1), kind, 1e1, Float64)
        S = copy(inst.q.S)
        S[1:Q68_NF, 1:Q68_NF] .-= 0.5I(Q68_NF)                # moves the smallest curvatures, 0.1 and 0.2, below zero
        c = copy(inst.q.c)
        z = Float64.(inst.z★)
        c[1:Q68_NF] .+= 0.5 .* z[1:Q68_NF]                     # and keeps the root
        q = merge(inst.q, (; S, c))
        for (_, ad) in q68_tested(kind), (_, ls) in q68_solvers(kind, Float64)
            m, ps = q68_relation(kind, ad, q[(:S, :c, :V, :b, :W)], Float64)
            ρ = [q.ρ; fill(Inf, Q68_N - Q68_NF)]
            sol, _ = implicit_infer(m, q.z₀, ρ, ps, NamedTuple(); z_init = z, linsolve = ls)
            @test sol.converged && !sol.stable && sol.iters == 0
            @test_throws r"unstable root" implicit_pullback(m, sol, q.z₀, ρ, inst.z̄, ps, NamedTuple(); linsolve = ls)
        end
    end

    @testset "towards a fold and past it ($solver)" for (solver, linsolve) in
                                                        ("dense" => DenseSolve(), "GMRES" => KrylovSolve(rtol = 1e-13))
        derivative(c; start = 0.5, kw...) = q68_clamp_derivative(Q68Fold(), c; start, linsolve, kw...)
        for c in (1.0, 1e-2, 1e-4)
            outcome, z, dz = derivative(c)
            @test outcome === :ok
            @test dz ≈ 1 / (2sqrt(c)) rtol = 1e-3
        end
        @test first(derivative(-1e-2)) === :notconverged                      # no root
        solver == "dense" && @test first(derivative(0.0; start = 0.0)) === :singular       # exactly at the fold
        # Within the residual tolerance of the fold a converged, stable answer need not be near a root: at c = 1e-10 the derivative is wrong by more
        # than 10 %, at c = 0 it is infinite, and at c = -1e-10 there is no root at all. The solution says nothing of it; the pullback refuses (Q70).
        for c in (1e-10, 0.0, -1e-10)
            @test first(derivative(c)) === :far
        end
        outcome, _, dz = derivative(1e-10; tol = 1e-15)
        @test outcome === :ok
        @test dz ≈ 1 / (2sqrt(1e-10)) rtol = 1e-1
        @test first(derivative(-1e-10; tol = 1e-15)) === :notconverged
    end

    @testset "where the answer changes branch, the gradient is that of the branch returned" begin
        c★ = -2 / (3sqrt(3))
        answers = [q68_clamp_derivative(Q68Cubic(), c; start = 1.0, tol = 1e-13) for c in (c★ + 0.1, c★ - 0.1)]
        (o₊, z₊, d₊), (o₋, z₋, d₋) = answers
        @test o₊ === o₋ === :ok
        @test z₊ > 1 / sqrt(3) && z₋ < -1                                    # the upper branch, then the lower one
        @test d₊ ≈ 1 / (3z₊^2 - 1) rtol = 1e-8
        @test d₋ ≈ 1 / (3z₋^2 - 1) rtol = 1e-8
        # a difference across the jump is the derivative of neither; the pullback cannot see it, and does not claim to
        @test (z₊ - z₋) / 0.2 > 5max(d₊, d₋)
    end

    @testset "wrong gradients are not returned silently (Q70)" begin
        # Without a backend J_FF carries the error of the differences, but the singularity test compares cond₁ with the
        # machine epsilon: at κ = 1e11 the gradient has no correct digit. The differences at the Newton point show it.
        if Q68_SLOW
            runs = [q68_run(q68_instance(Xoshiro(s), :field, 1e11, Float64; bend = 0), nothing, DenseSolve(), Float64; solve = false) for s in 1:6]
            @test all(((e, outcome),) -> outcome !== :ok || e < 0.1, runs)
        end
        # A curved relation at κ = 1e4, solved to the default tolerance: converged, stable, and wrong in the
        # second digit, with a warning. The same with tol = 1e-14 is right to 1e-5.
        inst = [q68_instance(Xoshiro(s), :energy, 1e4, Float64) for s in 1:6]
        runs = [q68_run(i, AutoZygote(), DenseSolve(), Float64; solve = true) for i in inst]
        @test all(((e, outcome),) -> outcome !== :ok || e < 1e-2, runs)
        @test any(((e, outcome),) -> outcome === :warned && e > 1e-2, runs)
        @test all(i -> q68_run(i, AutoZygote(), DenseSolve(), Float64; solve = true, tol = 1e-14)[1] < 1e-5, inst)
    end
end

# --- the sweep (slow tier) ---------------------------------------------------------------------------------------------
# One line per combination: the largest error over the instances at each κ, `w` if a solver warned, `n/6` if only n of the
# six gave a gradient, and the reasons of the others.
Q68_SLOW && @testset "Q68 sweep: $T, $kind, $(bend == 1 ? "curved" : "linear")" for T in (Float64, Float32),
                                                                                kind in (:field, :energy), bend in (1, 0)
    # a curved relation has no root left near z★ once rounding its inputs moves the root by more than 1/κ
    κs = bend == 1 ? (T === Float64 ? exp10.(1:7) : exp10.(0.5:0.5:3)) : (T === Float64 ? exp10.(1:2:15) : exp10.(1:7))
    insts = [[q68_instance(Xoshiro(s), kind, κ, T; bend) for s in 1:6] for κ in κs]
    default, tight = T === Float64 ? (1e-9, 1e-14) : (30eps(T), 5eps(T))
    lines = String[]
    for (name, ad) in q68_backends(kind), (solver, ls) in [q68_solvers(kind, T); "Krylov, default rtol" => KrylovSolve()],
        mode in (name == q68_one(kind) ? (:adjoint, :solve, :tight) : (:adjoint,))
        # one backend carries the solves: the backends agree on the adjoint, and the root's error does not depend on them
        cells = String[]
        for (κ, is) in zip(κs, insts)
            tol = mode === :tight ? tight : default
            runs = [mode === :tight ? q68_run(i, ad, ls, T; solve = true, tol) : q68_run(i, ad, ls, T; solve = mode === :solve) for i in is]
            solved = [e for (e, o) in runs if o in (:ok, :warned)]
            refused = join(unique(o for (_, o) in runs if !(o in (:ok, :warned))), ",")
            push!(cells, isempty(solved) ? refused :
                         string(round(maximum(solved); sigdigits = 1), any(r -> r[2] === :warned, runs) ? "w" : "",
                                isempty(refused) ? "" : " $(length(solved))/$(length(is)) $refused"))
            bound = mode === :adjoint ? q68_adjoint_bound(ad, κ, T) : q68_solve_bound(ad, κ, T, tol, bend)
            bound < 0.1 && @test length(solved) == length(is)
            bound < 0.1 && @test all(<(bound), solved)
            # at κ ε ≥ 1e-1 the dense solver refuses and a Krylov solver warns or finds the root too far off, if J_FF is as good as the arithmetic
            κ * eps(T) >= 1e-1 && ad !== nothing &&
                @test all(r -> ls isa DenseSolve ? r[2] === :singular : r[2] in (:warned, :far), runs)
        end
        push!(lines, string(rpad("$name, $solver, $mode", 58), join(rpad.(cells, 9), " ")))
    end
    @info "Q68 $T $kind $(bend == 1 ? "curved" : "linear"), κ = $(round.(κs; sigdigits = 1))\n" * join(lines, "\n")
end
