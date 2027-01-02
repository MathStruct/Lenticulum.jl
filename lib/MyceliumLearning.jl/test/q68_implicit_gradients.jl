# Q68: the implicit adjoint of the graph drivers (`free_energy_gradient(...; adjoint = :implicit)`) against an oracle
# that shares no code with it.
#
# The graph: three scalar variables, a Gaussian potential on each and one on each pair, a loop or (without the last pair)
# a tree. The oracle is belief propagation written out here on natural parameters (q, h) in 256-bit arithmetic, solved by
# Newton, and the Bethe free energy -log Z_B from the messages. Its derivative is a central difference with h = 1e-25 of the
# re-solved fixed point, where neither truncation nor rounding is visible. On the tree the value is the exact -log Z.
# Weak unary potentials drive the spectral radius of the message map to 1 and so the condition of I - DT up.
#
# The refusals use a loop of point messages y = tanh(w x + b), x = y, whose fixed points, folds and stability are closed form.
# Only the public driver is called, so the tests hold for any implementation behind `linear_solver`.
using Test, Mycelium, MyceliumLearning, LenticulumCore, LinearAlgebra, Random
using LenticulumCore: DiracBelief, Observed, Unobserved, Polarity
using ADTypes: AutoForwardDiff, AutoZygote
using DifferentiationInterface: DifferentiationInterface
import ForwardDiff, Zygote
@isdefined(adjoint_gaussian_graph) || include("support/adjoint_gaussian.jl")

const Q68G_SLOW = get(ENV, "LENTICULUM_SLOW_TESTS", "false") in ("true", "only")
const Q68G_BACKENDS = ["differences" => nothing, "ForwardDiff" => AutoForwardDiff(), "Zygote" => AutoZygote()]

# --- the oracle ---------------------------------------------------------------------------------------------------------
# θ = (q₁, h₁, q₂, h₂, q₃, h₃, k₁, …), packed by name here and not by the package's flattening. An attachment is (potential, variable):
# 1:3 the unary ones, then two for each pair. The state holds (q, h) of both messages of each attachment.
q68g_flat(p) = [p.u.q, p.u.h, p.v.q, p.v.h, p.w.q, p.w.h, p.a.k, p.b.k, (haskey(p, :c) ? (p.c.k,) : ())...]
q68g_pairs(θ) = ((1, 2), (2, 3), (3, 1))[1:(length(θ) - 6)]
q68g_variable(θ, a) = a <= 3 ? a : q68g_pairs(θ)[(a - 2) ÷ 2][iseven(a) ? 1 : 2]
function q68g_update(x, θ)
    n = 3 + 2length(q68g_pairs(θ))
    m = reshape(x, 2, n, 2)                                 # m[:, a, 1] to the variable, m[:, a, 2] to the potential
    out = similar(m)
    for a in 1:n
        out[:, a, 2] = sum((m[:, b, 1] for b in 1:n if b != a && q68g_variable(θ, b) == q68g_variable(θ, a)))
        if a <= 3
            out[:, a, 1] = θ[(2a - 1):(2a)]
        else
            k, other = θ[6 + (a - 2) ÷ 2], iseven(a) ? a + 1 : a - 1
            q, h = m[1, other, 2], m[2, other, 2]
            out[:, a, 1] = [k * q / (k + q), k * h / (k + q)]
        end
    end
    return vec(out)
end
q68g_logz(q, h) = (log(2 * oftype(q, π) / q) + h^2 / q) / 2
function q68g_bethe(x, θ)
    n = 3 + 2length(q68g_pairs(θ))
    m = reshape(x, 2, n, 2)
    logZ = sum(q68g_logz(sum(m[:, a, 1] for a in 1:n if q68g_variable(θ, a) == v)...) for v in 1:3)
    logZ += sum(q68g_logz((θ[(2v - 1):(2v)] .+ m[:, v, 2])...) for v in 1:3)
    for p in eachindex(q68g_pairs(θ))
        k, (q1, h1), (q2, h2) = θ[6 + p], m[:, 2p + 2, 2], m[:, 2p + 3, 2]
        D = (k + q1) * (k + q2) - k^2                        # ∫ exp(-k(x-y)²/2 - q₁x²/2 + h₁x - q₂y²/2 + h₂y)
        logZ += log(2 * oftype(k, π)) - log(D) / 2 + ((k + q2) * h1^2 + 2k * h1 * h2 + (k + q1) * h2^2) / 2D
    end
    return -(logZ - sum(q68g_logz((m[:, a, 1] .+ m[:, a, 2])...) for a in 1:n))
end
function q68g_fixed_point(θ, x)
    for _ in 1:60
        r = x .- q68g_update(x, θ)
        d = (I - ForwardDiff.jacobian(y -> q68g_update(y, θ), x)) \ r
        x = x .- d
        norm(d) < big"1e-55" * norm(x) && return x
    end
    error("the oracle's Newton iteration did not converge")
end
function q68g_oracle(θ)
    x = fill(0.1, 4 * (3 + 2length(q68g_pairs(θ))))          # positive messages: belief propagation, then Newton
    for _ in 1:2000
        x = q68g_update(x, Float64.(θ))
    end
    θ = big.(θ)
    x = q68g_fixed_point(θ, big.(x))
    all(>(0), x[1:2:end]) || error("the oracle left the proper fixed point")
    J = ForwardDiff.jacobian(y -> q68g_update(y, θ), x)
    h = big"1e-25"
    F(i, s) = (t = copy(θ); t[i] += s * h; q68g_bethe(q68g_fixed_point(t, x), t))
    return (; value = q68g_bethe(x, θ), gradient = [(F(i, 1) - F(i, -1)) / 2h for i in eachindex(θ)],
            cond = cond(Float64.(I - J)), radius = maximum(abs, eigvals(Float64.(J))))
end

# unary precisions of size `weak`, pair precisions near 1
function q68g_instance(rng, weak, ::Type{T}; loopy) where {T}
    g, _, st = adjoint_gaussian_graph(; loopy)
    unary() = (q = T(weak * (0.5 + rand(rng))), h = T(randn(rng) / 2))
    pair() = (k = T(0.7 + rand(rng)),)
    p = (u = unary(), v = unary(), w = unary(), a = pair(), b = pair())
    loopy && (p = merge(p, (c = pair(),)))
    θ = q68g_flat(p)
    return (; g, p, st, oracle = q68g_oracle(θ))
end
# the relative error of the gradient, or :notconverged if the reference inference was refused. No other refusal is expected
function q68g_run(inst, ad, solver; kw...)
    try
        d = free_energy_gradient(MessageStore(inst.g), inst.g, inst.p, inst.st; ad, schedule = flooding_schedule(inst.g),
                                 adjoint = :implicit, linear_solver = solver, maxsweeps = 100_000, kw...)
        return Float64(norm(q68g_flat(d) .- inst.oracle.gradient) / norm(inst.oracle.gradient))
    catch e
        e isa ArgumentError && occursin("reference inference did not converge", e.msg) || rethrow()
        return :notconverged
    end
end

# --- a loop of point messages: y = tanh(w x + b) and x = y ---------------------------------------------------------------
struct Q68Tanh <: AbstractLenticulumFactor
    start::Float64                                          # the message before anything has arrived
end
struct Q68Copy <: AbstractLenticulumFactor end              # not a RelayFactor, which needs bidirectional edges
const Q68Map = Union{Q68Tanh,Q68Copy}
LenticulumCore.channels(::Q68Map) = (LenticulumCore.Channel(:x, nothing), LenticulumCore.Channel(:y, nothing))
LenticulumCore.supported_polarities(::Q68Map) = (Polarity(x = Observed(), y = Unobserved()),)
LenticulumCore.supports_polarity(::Q68Tanh, ::Polarity) = true
LenticulumCore.supports_polarity(::Q68Copy, p::Polarity) = p == Polarity(x = Observed(), y = Unobserved())
LenticulumCore.islearnable(::Q68Map) = true
function Mycelium.factor_message(f::Q68Tanh, ::Symbol, pol, inputs, prior, ps, st)
    known = haskey(inputs, :x) && inputs.x isa DiracBelief
    return (DiracBelief(known ? tanh(ps.w * inputs.x.value + ps.b) : f.start + zero(ps.w)), st)
end
Mycelium.factor_message(::Q68Copy, ::Symbol, pol, inputs, prior, ps, st) = (inputs.x, st)
Mycelium.local_free_energy(::Q68Map, beliefs, ps, st) = (0.0, st)

# d/dw and d/db of loss(x★), `(outcome, dw, db)`
function q68g_loop(w, b, loss; start, solver, ad = AutoForwardDiff(), kw...)
    B = GraphBuilder()
    variable!(B, :x); variable!(B, :y)
    factor!(B, :f, Q68Tanh(start)); factor!(B, :c, Q68Copy()); factor!(B, :loss, LossFactor((:x,), loss))
    connect!(B, :f, :x, :x; direction = Absorbing(), coupling = ExactCoupling())
    connect!(B, :f, :y, :y; direction = Emitting(), coupling = ExactCoupling())
    connect!(B, :c, :x, :y; direction = Absorbing(), coupling = ExactCoupling())
    connect!(B, :c, :y, :x; direction = Emitting(), coupling = ExactCoupling())
    connect!(B, :loss, :x, :x; direction = Absorbing(), coupling = ExactCoupling())
    g = build(B)
    p, st = (f = (w = w, b = b), c = (;), loss = (;)), (f = (;), c = (;), loss = (;))
    try
        d = free_energy_gradient(MessageStore(g), g, p, st; ad, schedule = flooding_schedule(g), adjoint = :implicit,
                                 linear_solver = solver, kw...)
        return (:ok, d.f.w, d.f.b)
    catch e
        e isa ArgumentError || rethrow()
        for (key, outcome) in ("reference inference did not converge" => :notconverged, "GMRES did not converge" => :stalled,
                               "I-DT is singular" => :singular)
            occursin(key, e.msg) && return (outcome, NaN, NaN)
        end
        rethrow()
    end
end
# the fixed point next to x, and the derivative of x²/2 - x there: dx = (1 - x²)(x dw + db) / (1 - w(1 - x²))
function q68g_tanh_root(w, b, x)
    for _ in 1:100
        x -= (x - tanh(w * x + b)) / (1 - w * (1 - tanh(w * x + b)^2))
    end
    return x
end
q68g_tanh_gradient(w, x) = (x - 1) * (1 - x^2) / (1 - w * (1 - x^2)) .* (x, 1)

@testset verbose = true "Q68: implicit adjoint of the graph drivers" begin
    @testset "the oracle: exact on a tree, stationary messages" begin
        for seed in 1:3
            inst = q68g_instance(Xoshiro(seed), 0.5, Float64; loopy = false)
            q1, h1, q2, h2, q3, h3, k1, k2 = big.(q68g_flat(inst.p))
            Q = [q1+k1 -k1 0; -k1 q2+k1+k2 -k2; 0 -k2 q3+k2]
            h = [h1, h2, h3]
            @test inst.oracle.value ≈ -(3log(2big(π)) - log(det(Q)) + dot(h, Q \ h)) / 2 rtol = 1e-50
            x = Q \ h                                            # ∂(-log Z)/∂q = (var + mean²)/2, ∂/∂h = -mean
            @test inst.oracle.gradient[1:2:5] ≈ (diag(inv(Q)) .+ x .^ 2) ./ 2 rtol = 1e-40
            @test inst.oracle.gradient[2:2:6] ≈ -x rtol = 1e-40
        end
    end

    @testset "$(loopy ? "loop" : "tree"), $name, :$solver" for loopy in (false, true), (name, ad) in Q68G_BACKENDS, solver in (:dense, :gmres)
        for seed in 1:3
            inst = q68g_instance(Xoshiro(seed), 0.5, Float64; loopy)
            @test q68g_run(inst, ad, solver; tol = 1e-12, linear_tol = ad === nothing ? 1e-6 : 1e-10) isa Float64
            @test q68g_run(inst, ad, solver; tol = 1e-12, linear_tol = ad === nothing ? 1e-6 : 1e-10) < (ad === nothing ? 1e-6 : 1e-8)
        end
    end

    @testset "Float32, :$solver" for solver in (:dense, :gmres)
        for seed in 1:3
            inst = q68g_instance(Xoshiro(seed), 0.5, Float32; loopy = true)
            @test q68g_run(inst, AutoForwardDiff(), solver; tol = 1e-5, linear_tol = 1e-4) < 1e-3
        end
    end

    loss(x) = x * x / 2 - x
    @testset "a loop of point messages, :$solver" for solver in (:dense, :gmres)
        for (_, ad) in Q68G_BACKENDS, (w, b, start) in ((0.5, 0.3, 0.0), (1.5, 0.1, 1.0), (1.5, 0.1, -1.0))
            x = q68g_tanh_root(w, b, start)
            outcome, dw, db = q68g_loop(w, b, loss; start, solver, ad, linear_tol = ad === nothing ? 1e-7 : 1e-10)
            @test outcome === :ok
            @test collect((dw, db)) ≈ collect(q68g_tanh_gradient(w, x)) rtol = 1e-6
        end
    end

    @testset "singular, unstable and changing branches, :$solver" for solver in (:dense, :gmres)
        # the pitchfork, exactly: w = 1, b = 0, x★ = 0, where 1 - w(1 - x²) = 0
        # The adjoint system λ = J'λ + r has no solution there. The dense solver says so. GMRES refuses or not, depending on
        # the rounding of the BLAS kernel: its last pivot is zero or about ε, and a λ with ε|λ| ≳ |r| can hide the residual.
        # Scale 1 is refused with OpenBLAS's AVX-512 kernels and accepted with the AVX2 ones (OPENBLAS_CORETYPE = Haswell).
        # Guaranteed is only the size of an accepted number: the four equations of the cycle sum to 0 = a, for r = -a, and each
        # is evaluated with an error of at most 3/2 ε|λ|, so |db| = |λ| ≥ a/(6ε) up to the tolerance
        refusal = solver === :dense ? :singular : :stalled
        for a in (solver === :dense ? (1.0,) : (1.0, 1e-3, 0.031, 0.1, 3.0, 49.0))
            outcome, _, db = q68g_loop(1.0, 0.0, x -> a * loss(x); start = 0.0, solver)
            @test outcome === refusal || (solver === :gmres && outcome === :ok && abs(db) > a / (10 * eps()))
        end
        # with a loss that is flat at x★ the right-hand side is zero: the dense solver still sees the singular system,
        # GMRES accepts λ = 0 and returns a zero gradient, where x★²/2 has no derivative in b (x★ ≈ (3b)^(1/3))
        flat = first(q68g_loop(1.0, 0.0, x -> x * x / 2; start = 0.0, solver)) === refusal
        solver === :dense ? (@test flat) : (@test_broken flat)
        # the fold where the lower branch ends (w = 1.5): b★ = atanh(x) - w x at x = -√(1 - 1/w). Before it the
        # derivative is that of the lower branch, beyond it that of the upper one, to which the messages move
        w = 1.5
        x★ = -sqrt(1 - 1 / w)
        b★ = atanh(x★) - w * x★
        for (b, near) in ((b★ - 1e-2, -1.0), (b★ + 1e-2, 1.0))
            outcome, dw, db = q68g_loop(w, b, loss; start = -1.0, solver, maxsweeps = 10_000)
            @test outcome === :ok
            @test collect((dw, db)) ≈ collect(q68g_tanh_gradient(w, q68g_tanh_root(w, b, near))) rtol = 1e-6
        end
        # too few sweeps to pass the bottleneck beyond the fold: refused
        @test first(q68g_loop(w, b★ + 1e-4, loss; start = -1.0, solver, maxsweeps = 100)) === :notconverged
        # at the fold the sweeps slow down to the tolerance before the root is reached: a number, and no diagnostic
        outcome, _, db = q68g_loop(w, b★, loss; start = -1.0, solver, maxsweeps = 10^6)
        @test_broken outcome !== :ok
        # an unstable fixed point, reached because the start is on it exactly: x★ = 0 at w = 1.5, multiplier 1.5. The
        # number is the derivative of that branch of roots, but no perturbed inference stays on it. `implicit_infer`
        # refuses the like (L35); this driver computes no spectral radius and says nothing
        outcome, _, db = q68g_loop(w, 0.0, loss; start = 0.0, solver)
        @test outcome !== :ok || isapprox(db, last(q68g_tanh_gradient(w, 0.0)); rtol = 1e-8)
        @test_broken outcome !== :ok
    end
end

# --- the slow tier --------------------------------------------------------------------------------------------------------
# The exactly singular system of the pitchfork over 81 scales of the loss. How many GMRES accepts depends on the BLAS kernel
# (compare OPENBLAS_CORETYPE = Haswell and SkylakeX); the size of an accepted number does not (see the fast tier)
Q68G_SLOW && @testset "Q68: :gmres at a singular system, 81 scales" begin
    scales = [1.0; [10.0^k * m for k in -6:3 for m in (1, 1.7, 2.3, 3.1, 4.9, 6.1, 7.7, 9.3)]]
    runs = [q68g_loop(1.0, 0.0, x -> a * (x * x / 2 - x); start = 0.0, solver = :gmres) for a in scales]
    @test all(((a, (outcome, _, db)),) -> outcome === :stalled || (outcome === :ok && abs(db) > a / (10 * eps())), zip(scales, runs))
    @info "Q68: :gmres accepted $(count(r -> first(r) === :ok, runs)) of $(length(runs)) singular systems; at scale 1: $(first(runs))"
end

# The sweep: the largest error over the instances, or the refusal
Q68G_SLOW && @testset "Q68 sweep: graph adjoint, $T" for T in (Float64, Float32)
    weaks = T === Float64 ? (1.0, 1e-1, 1e-2, 1e-3) : (1.0, 1e-1, 1e-2)
    insts = [[q68g_instance(Xoshiro(s), weak, T; loopy = true) for s in 1:3] for weak in weaks]
    tols = T === Float64 ? (1e-10, 1e-13) : (1e-5,)
    lines = String[]
    for (name, ad) in Q68G_BACKENDS, solver in (:dense, :gmres), tol in tols
        linear_tol = T === Float32 ? (ad === nothing ? 1e-2 : 1e-4) : ad === nothing ? 1e-6 : 1e-10
        cells = map(insts) do is
            runs = [q68g_run(i, ad, solver; tol, linear_tol) for i in is]
            errors = filter(r -> r isa Float64, runs)
            # An accepted answer is within the tolerances times the condition. That alone exceeds 1, the error of a gradient
            # of zeros, where the condition is large, so there is a cap: 5 to 1000 times the errors in `graph_adjoint.md`
            cap = T === Float64 ? (ad === nothing ? 1e-6 : 1e-8) : ad === nothing ? 5e-2 : 1e-3
            for (i, r) in zip(is, runs)
                r isa Float64 && @test r < min(cap, 10 * i.oracle.cond * (linear_tol + tol / (1 - i.oracle.radius)))
            end
            # only the tight tolerance at the largest radius may be out of reach of the reference inference
            tol == 1e-13 && is === last(insts) || @test length(errors) == length(runs)
            isempty(errors) ? "refused" : string(round(maximum(errors); sigdigits = 1),
                                                 length(errors) == length(runs) ? "" : " $(length(errors))/$(length(runs))")
        end
        push!(lines, string(rpad("$name, :$solver, tol = $tol", 40), join(rpad.(cells, 10))))
    end
    head = ["cond " * string(round(maximum(i -> i.oracle.cond, is); sigdigits = 2)) * ", radius " *
            string(round(maximum(i -> i.oracle.radius, is); digits = 4)) for is in insts]
    @info "Q68 graph adjoint, $T: " * join(head, "; ") * "\n" * join(lines, "\n")
end
