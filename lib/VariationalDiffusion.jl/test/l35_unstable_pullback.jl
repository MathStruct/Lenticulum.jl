# L35: `implicit_pullback` at a converged root that is not stable (a saddle or a maximum).
#
# Decided (Daniel, 2026-12-29): such a root is refused by default and differentiated only on the
# explicit request `allow_unstable = true`, for the derivative of its branch of roots, which the
# adjoint formula gives exactly wherever J_FF is regular. A singular fold keeps its own diagnosis,
# and a non-converged state is refused whatever is asked.
#
# Self-contained: it needs VariationalDiffusion, DifferentiationInterface, LuxCore, LinearAlgebra,
# Random, Test, ADTypes, Zygote and ForwardDiff, nothing from the header of runtests.jl.

const L35VD = VariationalDiffusion
const L35_SCHED = VPSDE()

# the message of the ArgumentError that `f` throws, or nothing
function l35_refusal(f)
    try
        f()
    catch e
        e isa ArgumentError && return e.msg
        rethrow()
    end
    return nothing
end
l35_unstable(msg) = msg !== nothing && occursin("unstable", msg) && occursin("allow_unstable", msg) &&
                    !occursin("singular", msg) && !occursin("fold", msg)
l35_singular(msg) = msg !== nothing && occursin("singular or nearly so", msg) && occursin("fold", msg) &&
                    !occursin("unstable", msg)
l35_nonfinite(msg) = msg !== nothing && occursin("nonfinite", msg) &&
                     !occursin("singular", msg) && !occursin("unstable", msg)

# --- a double well: f(u, v; c, θ) = a/4 (u² - c - b v)² + k/2 v² - d u, with c hard-clamped ---------------------
#
# With c > 0 the slice in u is a double well whose middle is a maximum, so a weak anchor leaves an
# unstable root near u = 0: a saddle of the query's energy (curvature a(3u² - c - bv) + ρ_u² < 0 in u, > 0 in v).
struct L35Well{T} <: LuxCore.AbstractLuxLayer
    α::T
end
LuxCore.initialparameters(::AbstractRNG, ::L35Well) = (p = [2.0, 0.3, 1.5, 0.05],)
LuxCore.initialstates(::AbstractRNG, ::L35Well) = NamedTuple()
l35_well(u, v, c, p) = p[1] * (u^2 - c - p[2] * v)^2 / 4 + p[3] * v^2 / 2 - p[4] * u
function (l::L35Well)((x, _), ps, st)
    z = vec(x) ./ l.α
    return (l35_well(z[1], z[2], z[3], ps.p), st)
end

# --- an orbit: f(u, w; b, θ) = ¼(|u|² - b - a w)² + s k/2 w² - d b w, u ∈ ℝ², b hard-clamped -----------------------
#
# Invariant under rotations of u. Its roots off the axis are the circles |u|² = b + a w★ with
# w★ = d b/(s k), closed form. Across the orbit the curvature in (|u|, w) has determinant 2 s k |u|²:
# s = -1 is a regular saddle, s = +1 a minimum, and k = 0 (with d = 0) a fold, a whole valley of roots.
struct L35Ring{T} <: LuxCore.AbstractLuxLayer
    α::T
    sign::T
end
LuxCore.initialparameters(::AbstractRNG, ::L35Ring) = (p = [0.4, 0.3, 1.2],)
LuxCore.initialstates(::AbstractRNG, ::L35Ring) = NamedTuple()
l35_ring(u1, u2, w, b, p, s) = (u1^2 + u2^2 - b - p[1] * w)^2 / 4 + s * p[3] * w^2 / 2 - p[2] * b * w
function (l::L35Ring)((x, _), ps, st)
    z = vec(x) ./ l.α
    return (l35_ring(z[1], z[2], z[3], z[4], ps.p, l.sign), st)
end

# --- random regular systems: a quadratic energy (symmetric J_FF) and a linear field (any J_FF) ----------------------
struct L35Quadratic{T} <: LuxCore.AbstractLuxLayer
    α::T
end
function (l::L35Quadratic)((x, _), ps, st)
    z = vec(x) ./ l.α
    return (dot(z, ((ps.P .+ ps.P') ./ 2) * z) / 2 + dot(ps.c, z), st)
end

# g(z) = A z + c with ps = (A, c): not a gradient unless A is symmetric. The parameter cotangent in closed form.
struct L35Linear <: L35VD.AbstractImplicitRelation end
L35VD.prior_field(::L35Linear, z, ps, st) = (ps.A * z .+ ps.c, st)
L35VD.prior_jacobian(::L35Linear, z, ps, st; coords = Colon()) = ps.A[coords, coords]
L35VD._params_cotangent(::L35Linear, z, λ, ps, st) = (A = λ * z', c = copy(λ))

# a stub with a given free-block Jacobian, for folds
struct L35Stub{M} <: L35VD.AbstractImplicitRelation
    J::M
end
L35VD.prior_field(m::L35Stub, z, ps, st) = (m.J * z, st)
L35VD.prior_jacobian(m::L35Stub, z, ps, st; coords = Colon()) = m.J[coords, coords]
L35VD._params_cotangent(::L35Stub, z, λ, ps, st) = ps

# the energy relation of a layer, whose field is exactly the gradient of the layer's f(z) (λ = α²/σ²)
function l35_relation(layer, n, t, T = Float64)
    α, σ = alpha(L35_SCHED, t), sigma(L35_SCHED, t)
    node = FieldNodes(T[t], zeros(T, n, 1), T[1])
    return ImplicitDiffusion(NoisePredictor(EnergyNetwork(layer), L35_SCHED; ad = AutoZygote()), node; λ = T((α / σ)^2))
end

# the root of a linear field on the free coordinates F, with z_C = z₀_C: the oracle, in any number type
function l35_linear_root(A, c, z₀, ρF, F, C)
    D = Diagonal(ρF .^ 2)
    zF = (A[F, F] + D) \ (D * z₀[F] - A[F, C] * z₀[C] - c[F])
    T = promote_type(eltype(zF), eltype(z₀))
    z = zeros(T, length(z₀))
    z[F] .= zF
    z[C] .= z₀[C]
    return z
end

# a random regular free block whose symmetric part is indefinite, well conditioned
function l35_indefinite(rng, nF; symmetric)
    while true
        Q = Matrix(LinearAlgebra.qr(randn(rng, nF, nF)).Q)
        e = (0.5 .+ 1.5 .* rand(rng, nF)) .* rand(rng, (-1, 1), nF)
        e[1] = -abs(e[1]); e[end] = abs(e[end])                     # a saddle, or a maximum if all are negative
        rand(rng) < 0.3 && (e .= -abs.(e))                           # sometimes a maximum
        S = Q * Diagonal(e) * Q'
        K = randn(rng, nF, nF)
        J = symmetric ? (S .+ S') ./ 2 : S .+ 0.4 .* (K .- K')
        cond(J) < 100 && !isposdef(Symmetric((J .+ J') ./ 2)) && return J
    end
end

@testset "L35: implicit_pullback at unstable roots" begin
    t = 0.05

    @testset "the same unstable root: refused by default, its branch derivative on request" begin
        m = l35_relation(L35Well(alpha(L35_SCHED, t)), 3, t)
        ps, st = (p = [2.0, 0.3, 1.5, 0.05],), NamedTuple()
        # the oracle: the query's energy in the free (u, v) as a plain function of q = (z₀u, z₀v, c, ρu, ρv, a, b, k, d)
        Q(v, q) = l35_well(v[1], v[2], q[3], q[6:9]) + q[4]^2 * (v[1] - q[1])^2 / 2 + q[5]^2 * (v[2] - q[2])^2 / 2
        function branch(q, v)                                         # Newton, which does not care about stability
            for _ in 1:60
                v = v - ForwardDiff.hessian(y -> Q(y, q), v) \ ForwardDiff.gradient(y -> Q(y, q), v)
            end
            return v
        end
        q = [0.05, -0.1, 1.0, 0.3, 0.8, ps.p...]
        v★ = branch(q, [0.0, 0.0])
        H = ForwardDiff.hessian(y -> Q(y, q), v★)
        @test norm(ForwardDiff.gradient(y -> Q(y, q), v★)) < 1e-14
        @test eigmin(Symmetric(H)) < -1 && eigmax(Symmetric(H)) > 1 && cond(H) < 10     # a regular saddle
        z₀, ρ = [q[1], q[2], q[3]], [q[4], q[5], Inf]
        # the network's field is the plain gradient
        @test first(prior_field(m, [v★; q[3]], ps, st))[1:2] ≈ ForwardDiff.gradient(y -> l35_well(y[1], y[2], q[3], ps.p), v★) rtol = 1e-10
        sol, _ = implicit_infer(m, z₀, ρ, ps, st; z_init = [v★; q[3]])
        @test sol.converged && !sol.stable && sol.iters == 0 && sol.z == [v★; q[3]]

        z̄ = [0.7, -1.3, 0.4]
        # the branch derivative by the implicit function theorem on the plain function, and by central differences
        B = ForwardDiff.jacobian(q -> ForwardDiff.gradient(y -> Q(y, q), v★), q)
        exact = -B' * (H \ z̄[1:2]) .+ z̄[3] .* (1:9 .== 3)
        ℓ(q) = dot(z̄[1:2], branch(q, v★)) + z̄[3] * q[3]
        h = 1e-6
        fd = [(ℓ(q .+ h .* (1:9 .== i)) - ℓ(q .- h .* (1:9 .== i))) / 2h for i in 1:9]
        @test fd ≈ exact rtol = 1e-6
        for ls in (DenseSolve(), KrylovSolve(rtol = 1e-13))
            @test l35_unstable(l35_refusal(() -> implicit_pullback(m, sol, z₀, ρ, z̄, ps, st; linsolve = ls)))
            g = implicit_pullback(m, sol, z₀, ρ, z̄, ps, st; linsolve = ls, allow_unstable = true)
            ours = [g.z₀; g.ρ[1:2]; g.ps.p]
            @test ours ≈ exact rtol = 1e-8
            @test ours ≈ fd rtol = 1e-6
            @test g.ρ[3] == 0
        end
        # flagged stable by hand at the same root: the dense solver sees the saddle itself
        lie = ImplicitSolution(sol.z, sol.residual, sol.iters, true, true)
        @test l35_unstable(l35_refusal(() -> implicit_pullback(m, lie, z₀, ρ, z̄, ps, st)))
        @test implicit_pullback(m, lie, z₀, ρ, z̄, ps, st; allow_unstable = true) ==
              implicit_pullback(m, sol, z₀, ρ, z̄, ps, st; allow_unstable = true)
        # the matrix-free solver has only the flag (it forms no J_FF): documented, not a guarantee of stability
        @test implicit_pullback(m, lie, z₀, ρ, z̄, ps, st; linsolve = KrylovSolve(rtol = 1e-13)).ps.p ≈ exact[6:9] rtol = 1e-8
        # a non-converged state is refused whatever is asked
        nc = ImplicitSolution(sol.z, 1.0, 200, false, false)
        for allow in (false, true), ls in (DenseSolve(), KrylovSolve())
            msg = l35_refusal(() -> implicit_pullback(m, nc, z₀, ρ, z̄, ps, st; linsolve = ls, allow_unstable = allow))
            @test msg !== nothing && occursin("non-converged", msg)
        end

    end

    @testset "ForwardDiff through the pullback at an unstable root: a dual precision and a dual seed" begin
        m = L35Linear()
        A = [-1.0 0.3 0.2; 0.1 1.5 -0.4; 0.5 0.2 0.7]
        ps, st = (A = A, c = [0.1, -0.3, 0.2]), NamedTuple()
        z₀, ρF = [0.3, -0.2, 0.5], [0.4, 0.6]
        J = A[1:2, 1:2] + Diagonal(ρF .^ 2)
        @test !isposdef(Symmetric((J + J') / 2)) && cond(J) < 10
        sol = ImplicitSolution(l35_linear_root(A, ps.c, z₀, ρF, 1:2, 3:3), 0.0, 0, true, false)
        z̄ = [0.7, -1.3, 0.4]
        pull(r; allow = true) = implicit_pullback(m, sol, z₀, [r, ρF[2], Inf], z̄, ps, st; allow_unstable = allow)
        # the refusal sees through the dual: the checks run on the primal J_FF
        @test l35_unstable(l35_refusal(() -> pull(ForwardDiff.Dual(ρF[1], 1.0); allow = false)))
        h = 1e-6
        for get in (b -> b.z₀[1], b -> b.z₀[3], b -> b.ps.c[2], b -> b.ps.A[1, 3])
            d = ForwardDiff.derivative(r -> get(pull(r)), ρF[1])
            @test d ≈ (get(pull(ρF[1] + h)) - get(pull(ρF[1] - h))) / 2h rtol = 1e-7
        end
        @test l35_unstable(l35_refusal(() -> implicit_pullback(m, sol, z₀, [ρF; Inf], ForwardDiff.Dual.(z̄, 1.0), ps, st)))
        dual = implicit_pullback(m, sol, z₀, [ρF; Inf], ForwardDiff.Dual.(z̄, [1.0, 0.0, 0.0]), ps, st; allow_unstable = true)
        plain = implicit_pullback(m, sol, z₀, [ρF; Inf], z̄, ps, st; allow_unstable = true)
        e1 = implicit_pullback(m, sol, z₀, [ρF; Inf], [1.0, 0.0, 0.0], ps, st; allow_unstable = true)
        @test ForwardDiff.value.(dual.z₀) ≈ plain.z₀ rtol = 1e-12
        @test only.(ForwardDiff.partials.(dual.z₀)) ≈ e1.z₀ rtol = 1e-12
        @test only.(ForwardDiff.partials.(dual.ps.A)) ≈ e1.ps.A rtol = 1e-12
        # Dual and nested-Dual refusal with a hand-set `stable = true` flag: verifies primal stripping
        # actually runs (not merely `sol.stable == false`) for both unstable roots and singular folds
        lie = ImplicitSolution(sol.z, 0.0, 0, true, true)
        d1 = ForwardDiff.Dual(ρF[1], 1.0)
        d2 = ForwardDiff.Dual(d1, ForwardDiff.Dual(1.0, 0.0))
        for r in (d1, d2)
            @test l35_unstable(l35_refusal(() -> implicit_pullback(m, lie, z₀, [r, ρF[2], Inf], z̄, ps, st)))
            @test all(isfinite ∘ ForwardDiff.value,
                      implicit_pullback(m, lie, z₀, [r, ρF[2], Inf], z̄, ps, st; allow_unstable = true).z₀)
        end
        fold_dual = L35Stub(fill(ForwardDiff.Dual(ForwardDiff.Dual(0.0, 1.0), ForwardDiff.Dual(1.0, 0.0)), 1, 1))
        for allow in (false, true)
            @test l35_singular(l35_refusal(() -> implicit_pullback(
                fold_dual, ImplicitSolution([0.0], 0.0, 0, true, true), [0.0], [0.0], [1.0], NamedTuple(), NamedTuple();
                allow_unstable = allow)))
        end
    end

    @testset "the maximum of a symmetric double well, in closed form; Zygote refuses it" begin
        m = l35_relation(L35Well(alpha(L35_SCHED, t)), 3, t)
        a, c, ρu, ρv = 2.0, 1.0, 0.3, 0.8
        ps, st = (p = [a, 0.0, 1.5, 0.0],), NamedTuple()
        z₀, ρ = [0.0, 0.0, c], [ρu, ρv, Inf]
        # the field vanishes exactly at the symmetric point: inference stops there, converged and unstable
        sol, _ = implicit_infer(m, z₀, ρ, ps, st)
        @test sol.converged && !sol.stable && sol.iters == 0 && sol.z == z₀
        @test l35_unstable(l35_refusal(() -> implicit_pullback(m, sol, z₀, ρ, [1.0, 0.0, 0.0], ps, st)))
        # du/dz₀u = ρu²/(ρu² - ac) and du/dd = 1/(ρu² - ac) at u = 0; nothing else moves u there
        g = implicit_pullback(m, sol, z₀, ρ, [1.0, 0.0, 0.0], ps, st; allow_unstable = true)
        @test g.z₀ ≈ [ρu^2 / (ρu^2 - a * c), 0, 0] atol = 1e-12
        @test g.ρ ≈ zeros(3) atol = 1e-14
        @test g.ps.p ≈ [0, 0, 0, 1 / (ρu^2 - a * c)] atol = 1e-12
        # Zygote through implicit_infer: the rrule calls implicit_pullback with the default, so it refuses
        loss(ps) = sum(first(implicit_infer(m, z₀, ρ, ps, st)).z)
        @test l35_unstable(l35_refusal(() -> Zygote.gradient(loss, ps)))
        loss0(z₀) = sum(first(implicit_infer(m, z₀, ρ, ps, st)).z[1:2])
        @test l35_unstable(l35_refusal(() -> Zygote.gradient(loss0, z₀)))
        # a stable root of the same model still differentiates by default, also through Zygote
        stable_root, _ = implicit_infer(m, [0.4, 0.0, c], ρ, ps, st; z_init = [1.0, 0.0, c])
        @test stable_root.converged && stable_root.stable
        @test all(isfinite, only(Zygote.gradient(z -> first(implicit_infer(m, z, ρ, ps, st; z_init = [1.0, 0.0, c])).z[1], [0.4, 0.0, c])))
    end

    @testset "a singular fold keeps its own diagnosis" begin
        # the pitchfork of the double well, ρu² = ac with exact a = 4.0, c = 1.0 (ρu = 2.0): J_uu == 0 at u = 0
        m = l35_relation(L35Well(alpha(L35_SCHED, t)), 3, t)
        a, c = 4.0, 1.0
        ps, st = (p = [a, 0.0, 1.5, 0.0],), NamedTuple()
        z₀, ρ = [0.0, 0.0, c], [2.0, 0.8, Inf]
        # r(z; c) = z₁² - c at c = 0, z₁ = 0 (the field z₁² - z₂, z₂ the clamp c): J_FF = 2z₁ = 0, the full Jacobian [0 -1; 0 0]
        # then rank-deficient and indefinite in two and three dimensions, and nearly singular (in Float64 and Float32)
        cases = [(m, z₀, ρ, ps, [1.0, 0.0, 0.0]),
                 (L35Stub([0.0 -1.0; 0.0 0.0]), [0.0, 0.0], [0.0, Inf], NamedTuple(), [1.0, 0.0]),
                 (L35Stub([1.0 2.0; 2.0 4.0]), zeros(2), zeros(2), NamedTuple(), [1.0, -1.0]),
                 (L35Stub([1.0 0 0; 0 -1 0; 0 0 0]), zeros(3), zeros(3), NamedTuple(), [1.0, 1.0, 1.0]),
                 (L35Stub(Matrix(Diagonal([1.0, -1.0, 1e-15]))), zeros(3), zeros(3), NamedTuple(), [1.0, 1.0, 1.0]),
                 (L35Stub(Matrix(Diagonal(Float32[1, -1, 1e-6]))), zeros(Float32, 3), zeros(Float32, 3), NamedTuple(), ones(Float32, 3))]
        for (rel, z, r, p, z̄) in cases, flag in (false, true), allow in (false, true)
            s = ImplicitSolution(z, 0.0, 0, true, flag)
            @test l35_singular(l35_refusal(() -> implicit_pullback(rel, s, z, r, z̄, p, st; allow_unstable = allow)))
        end
        # the same fold through implicit_infer: the energy network's node-weight scaling leaves
        # O(eps) rounding in J_uu at ρu = 2.0, so also test a step below (J_uu < 0, cond₁ > 1e15)
        # and an exact linear zero-eigenvalue fold where implicit_infer sets s.stable == false
        s_pitch, _ = implicit_infer(m, z₀, ρ, ps, st)
        @test s_pitch.converged && s_pitch.iters == 0
        s_pitch_neg, _ = implicit_infer(m, z₀, [prevfloat(2.0, 2), 0.8, Inf], ps, st)
        @test s_pitch_neg.converged && !s_pitch_neg.stable && s_pitch_neg.iters == 0
        for (sol_f, rf) in ((s_pitch, ρ), (s_pitch_neg, [prevfloat(2.0, 2), 0.8, Inf])), allow in (false, true)
            @test l35_singular(l35_refusal(() -> implicit_pullback(m, sol_f, z₀, rf, [1.0, 0.0, 0.0], ps, st; allow_unstable = allow)))
        end
        s_lin, _ = implicit_infer(L35Linear(), zeros(2), zeros(2), (A = [0.0 0.0; 0.0 1.0], c = zeros(2)), st)
        @test s_lin.converged && !s_lin.stable && s_lin.iters == 0
        for allow in (false, true)
            @test l35_singular(l35_refusal(() -> implicit_pullback(
                L35Linear(), s_lin, zeros(2), zeros(2), [1.0, 0.0], (A = [0.0 0.0; 0.0 1.0], c = zeros(2)), st;
                allow_unstable = allow)))
        end
        # exact integer and rational Jacobians still run both singularity and stability checks
        for M in ([1 1; 1 1], Rational{Int}[1 1; 1 1]), flag in (false, true), allow in (false, true)
            s_exact = ImplicitSolution(zeros(2), 0.0, 0, true, flag)
            @test l35_singular(l35_refusal(() -> implicit_pullback(
                L35Stub(M), s_exact, zeros(2), [0, 0], [1.0, -1.0], NamedTuple(), st; allow_unstable = allow)))
        end
        for M in ([1 0; 0 -1], Rational{Int}[1 0; 0 -1])
            s_lie = ImplicitSolution(zeros(2), 0.0, 0, true, true)
            @test l35_unstable(l35_refusal(() -> implicit_pullback(
                L35Stub(M), s_lie, zeros(2), [0, 0], [1.0, -1.0], NamedTuple(), st)))
            @test implicit_pullback(L35Stub(M), s_lie, zeros(2), [0, 0], [1.0, -1.0], NamedTuple(), st;
                                    allow_unstable = true).z₀ == zeros(2)
        end
        # nonfinite Jacobians get a nonfinite diagnosis rather than being misreported as a fold
        for badJ in (fill(NaN, 1, 1), fill(Inf, 1, 1), [1.0 NaN; 0.0 -1.0]), flag in (false, true), allow in (false, true)
            n = size(badJ, 1)
            s_nf = ImplicitSolution(zeros(n), 0.0, 0, true, flag)
            @test l35_nonfinite(l35_refusal(() -> implicit_pullback(
                L35Stub(badJ), s_nf, zeros(n), zeros(n), ones(n), NamedTuple(), st; allow_unstable = allow)))
        end
        # Known limit: the matrix-free solver forms no J_FF and has no singularity test, so with allow_unstable it
        # does not diagnose a fold (a refusal by default comes only from the flag).
        @test l35_unstable(l35_refusal(() -> implicit_pullback(m, ImplicitSolution(z₀, 0.0, 0, true, false), z₀, ρ, [1.0, 0.0, 0.0], ps, st;
                                                               linsolve = KrylovSolve())))
        krylov_fold = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            l35_refusal(() -> implicit_pullback(m, ImplicitSolution(z₀, 0.0, 0, true, false), z₀, ρ, [1.0, 0.0, 0.0], ps, st;
                                                linsolve = KrylovSolve(), allow_unstable = true))
        end
        @test_broken l35_singular(krylov_fold)
    end

    @testset "random regular indefinite systems against the closed-form root ($(T))" for T in (Float64, Float32)
        rng = Xoshiro(35)
        rtol = T === Float64 ? 1e-8 : 2e-3
        krtol = T === Float64 ? 1e-13 : 1e-6
        n, nF = 5, 3
        F, C = 1:nF, (nF + 1):n
        for trial in 1:6, symmetric in (true, false)
            ρF = 0.2 .+ rand(rng, nF)
            Jtarget = l35_indefinite(rng, nF; symmetric)
            A = randn(rng, n, n)
            A[F, F] .= Jtarget .- Diagonal(ρF .^ 2)
            symmetric && (A[C, F] .= A[F, C]'; A[C, C] .= (A[C, C] .+ A[C, C]') ./ 2)
            c = randn(rng, n)
            z₀ = randn(rng, n)
            z★ = l35_linear_root(A, c, z₀, ρF, F, C)
            z̄ = randn(rng, n)
            # the oracle: ForwardDiff through the closed-form root, in Float64
            θ = [z₀; ρF; vec(A); c]
            unpack(θ) = (θ[1:n], θ[n+1:n+nF], reshape(θ[n+nF+1:n+nF+n^2], n, n), θ[n+nF+n^2+1:end])
            oracle = ForwardDiff.gradient(θ) do θ
                z₀_, ρ_, A_, c_ = unpack(θ)
                symmetric && (A_ = (A_ .+ A_') ./ 2)                    # the energy reads its matrix parameter so
                dot(z̄, l35_linear_root(A_, c_, z₀_, ρ_, F, C))
            end
            o_z₀, o_ρ, o_A, o_c = unpack(oracle)
            @test o_z₀[F] ≈ -(ρF .^ 2) .* (-(Jtarget' \ z̄[F])) rtol = 1e-10          # -ρ²⊙λ with λ = -J_FF⁻ᵀ z̄_F
            ρ = T[ρF; fill(Inf, n - nF)]
            if symmetric
                m = l35_relation(L35Quadratic(T(alpha(L35_SCHED, t))), n, t, T)
                ps = (P = T.(A), c = T.(c))
                solvers = (DenseSolve(), KrylovSolve(rtol = krtol), KrylovSolve(rtol = krtol, method = :gmres))
                @test L35VD._krylov_solver(KrylovSolve(), m, ρ) isa L35VD.ImplicitSolvers.MINRES
            else
                m = L35Linear()
                ps = (A = T.(A), c = T.(c))
                solvers = (DenseSolve(), KrylovSolve(rtol = krtol), KrylovSolve(rtol = krtol, method = :gmres))
            end
            sol = ImplicitSolution(T.(z★), zero(T), 0, true, false)
            for ls in solvers
                @test l35_unstable(l35_refusal(() -> implicit_pullback(m, sol, T.(z₀), ρ, T.(z̄), ps, NamedTuple(); linsolve = ls)))
                g = implicit_pullback(m, sol, T.(z₀), ρ, T.(z̄), ps, NamedTuple(); linsolve = ls, allow_unstable = true)
                @test eltype(g.z₀) === T
                @test g.z₀ ≈ o_z₀ rtol = rtol
                @test g.ρ[F] ≈ o_ρ rtol = rtol
                @test all(iszero, g.ρ[C])
                symmetric ? (@test g.ps.P ≈ o_A rtol = rtol) : (@test g.ps.A ≈ o_A rtol = rtol)
                @test g.ps.c ≈ o_c rtol = rtol
            end
            # flagged stable by hand: the dense solver still sees the indefinite symmetric part
            lie = ImplicitSolution(T.(z★), zero(T), 0, true, true)
            @test l35_unstable(l35_refusal(() -> implicit_pullback(m, lie, T.(z₀), ρ, T.(z̄), ps, NamedTuple())))
            @test implicit_pullback(m, lie, T.(z₀), ρ, T.(z̄), ps, NamedTuple(); allow_unstable = true).z₀ ≈ o_z₀ rtol = rtol
        end
    end

    @testset "orbits: an unstable regular orbit, a stable one, and an orbit fold" begin
        A = zeros(4, 4); A[1, 2] = -1; A[2, 1] = 1                  # rotations of u
        z₀, ρ = [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, Inf]
        st = NamedTuple()
        e, f = 0.8, -0.6                                             # the invariant readout e|u|² + f w
        for (s, expect_stable) in ((-1.0, false), (1.0, true))
            m = l35_relation(L35Ring(alpha(L35_SCHED, t), s), 4, t)
            a, d, k = 0.4, 0.3, 1.2
            b = z₀[4]
            ps = (p = [a, d, k],)
            w★ = d * b / (s * k)
            r = sqrt(b + a * w★)
            sol, _ = implicit_infer(m, z₀, ρ, ps, st; z_init = [r * cos(0.7), r * sin(0.7), w★, b], generators = (A,))
            @test sol.converged && sol.stable == expect_stable
            z̄ = [2e .* sol.z[1:2]; f; 0.0]
            # ℓ = e(b + a w★) + f w★ with w★ = d b/(s k)
            exact_b = e * (1 + a * d / (s * k)) + f * d / (s * k)
            exact_p = [e * d * b / (s * k), (e * a + f) * b / (s * k), -(e * a + f) * d * b / (s * k^2)]
            h = 1e-6
            for ls in (DenseSolve(), KrylovSolve(rtol = 1e-13))
                if !expect_stable
                    @test l35_unstable(l35_refusal(() -> implicit_pullback(m, sol, z₀, ρ, z̄, ps, st; linsolve = ls, generators = (A,))))
                end
                g = implicit_pullback(m, sol, z₀, ρ, z̄, ps, st; linsolve = ls, generators = (A,), allow_unstable = !expect_stable)
                @test g.z₀[4] ≈ exact_b rtol = 1e-7
                @test g.ps.p ≈ exact_p rtol = 1e-7
                # a readout that is not invariant is refused first
                @test occursin("along the orbit", l35_refusal(() -> implicit_pullback(m, sol, z₀, ρ, [1.0, 0, 0, 0], ps, st;
                                                                                       linsolve = ls, generators = (A,), allow_unstable = true)))
            end
            # central differences along the branch, from the closed form
            ℓ(b, p) = (w = p[2] * b / (s * p[3]); e * (b + p[1] * w) + f * w)
            @test (ℓ(b + h, ps.p) - ℓ(b - h, ps.p)) / 2h ≈ exact_b rtol = 1e-7
        end
        # k = 0, d = 0: the roots are the valley |u|² = b + a w, singular across the orbit too
        m = l35_relation(L35Ring(alpha(L35_SCHED, t), -1.0), 4, t)
        ps = (p = [0.4, 0.0, 0.0],)
        z = [1.0, 0.0, 0.0, 1.0]
        @test norm(first(implicit_residual(m, z, z₀, ρ, ps, st))[1:3]) < 1e-12
        for flag in (false, true), allow in (false, true)
            s = ImplicitSolution(z, 0.0, 0, true, flag)
            @test l35_singular(l35_refusal(() -> implicit_pullback(m, s, z₀, ρ, [2.0, 0.0, 0.5, 0.0], ps, st;
                                                                   generators = (A,), allow_unstable = allow)))
        end
    end

    @testset "all coordinates clamped" begin
        m = L35Stub([1.0 0.0; 0.0 -1.0])
        z, ρ, z̄ = [0.2, 0.3], [Inf, Inf], [1.5, -2.0]
        good, flagged = ImplicitSolution(z, 0.0, 0, true, true), ImplicitSolution(z, 0.0, 0, true, false)
        @test implicit_pullback(m, good, z, ρ, z̄, NamedTuple(), NamedTuple()).z₀ == z̄
        @test l35_unstable(l35_refusal(() -> implicit_pullback(m, flagged, z, ρ, z̄, NamedTuple(), NamedTuple())))
        b = implicit_pullback(m, flagged, z, ρ, z̄, NamedTuple(), NamedTuple(); allow_unstable = true)
        @test b.z₀ == z̄ && all(iszero, b.ρ)
        dual = ForwardDiff.Dual.(z̄, 1.0)
        @test isequal(implicit_pullback(m, good, z, ρ, dual, NamedTuple(), NamedTuple()).z₀, dual)
        @test isequal(implicit_pullback(m, flagged, z, ρ, dual, NamedTuple(), NamedTuple(); allow_unstable = true).z₀, dual)
    end
end
