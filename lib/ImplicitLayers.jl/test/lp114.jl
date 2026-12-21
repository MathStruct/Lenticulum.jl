# LP-114 (Q44): the ImplicitLayers findings of the Gemini Neon review, medium and low.
# Probe reproductions: scratch/q44-evidence/il.jl; references are closed forms or
# independent computations, never the code's own output.
using ADTypes: AutoForwardDiff, AutoEnzyme
using DifferentiationInterface: DifferentiationInterface as DI
using ForwardDiff: ForwardDiff
using ImplicitLayers: ImplicitSolvers
using JLArrays: JLArrays, JLArray
using OrdinaryDiffEqCore
using OrdinaryDiffEqTsit5
using OrdinaryDiffEqSDIRK: ImplicitMidpoint
using Enzyme: Enzyme

const LP114Empty = NamedTuple()

struct LP114Identity <: LuxCore.AbstractLuxLayer end
(::LP114Identity)(inp, ps, st) = (inp[1], st)

struct LP114Counting <: LuxCore.AbstractLuxLayer end
(::LP114Counting)(inp, ps, st) = (fill(Float64(st.k), length(inp[1])), (k = st.k + 1,))

struct LP114DEQLin <: LuxCore.AbstractLuxLayer end
(::LP114DEQLin)(inp, ps, st) = (0.5 .* inp[1] .+ inp[2], st)

struct LP114ThrowingBelief
    η::Vector{Float64}
end
LenticulumCore.belief_mean(b::LP114ThrowingBelief) = error("unrelated failure")

# One Euler step per stage of a time-dependent field, on the shared t0 + k*dt grid.
function lp114_grid_euler(vf, u0, t0, t1, n)
    dt = (t1 - t0) / n
    u, t = copy(u0), t0
    for k in 1:n
        tnext = t0 + k * dt
        u = u .+ (tnext - t) .* vf(u, t)
        t = tnext
    end
    return u
end

@testset "LP-114 (Q44) ImplicitLayers" begin

@testset "IL-M3 exact discrete endpoint scores the incoming state" begin
    f = NeuralODEFactor(LP114Counting(), 1; integrator = EulerIntegrator(1))
    p = Polarity(; z0 = Observed(), z1 = Unobserved())
    st = (k = 1,)
    lens = first(LenticulumCore.assemble(f, p, LP114Empty, st))
    y = DiracBelief([0.0])
    solved, nextst = LenticulumCore.invert(lens, TrivialBelief(), (z0 = y,), LP114Empty, st)
    # x = 0, one Euler step with velocity k = 1: the discrete endpoint is exactly 1.
    @test only(solved.value) == 1.0
    @test nextst == (k = 2,)
    # Reference: the factor energy at (z0, z1 = solved) with the INCOMING state.
    ref, _ = Mycelium.local_free_energy(f, (z0 = y, z1 = solved), LP114Empty, st)
    @test ref == 0.0
    E, stE = LenticulumCore.free_energy(lens, TrivialBelief(), y, LP114Empty, st)
    @test E == ref == 0.0                # was 0.5: scored at the post-solve state
    @test stE == (k = 2,)                # was (k = 3,): the state advanced twice
end

@testset "IL-M5-nonfinite GMRES correction keeps the finite iterate" begin
    ext = Base.get_extension(ImplicitLayers, :ImplicitLayersDifferentiationInterfaceExt)
    @test ext !== nothing
    # A scalar system with coefficient 1e-310 forces the correction to overflow.
    A(v) = 1e-310 .* v
    x, b = [1.0], [1.0]
    alg = ImplicitSolvers.GMRES(restart = 1, maxiters = 4)
    tol = ImplicitSolvers.Tolerance(atol = 0.0, rtol = 0.0)
    old = ImplicitSolvers._report(:stalled, 1, 1.0, 1)
    dx, corr = ImplicitSolvers.adjoint_solve(A, b, alg; tol)
    @test corr.reason === :nonfinite        # the correction itself is nonfinite
    y, rep = ext._refine_broyden(A, x, b, old, alg, tol, nothing, nothing)
    @test y == [1.0]                        # was [Inf]: the finite iterate is retained
    @test all(isfinite, y)
    @test rep.reason === :nonfinite
    @test isfinite(rep.residual)
end

@testset "IL-M5-preconditioner factorised ldiv and promoted buffer" begin
    ext = Base.get_extension(ImplicitLayers, :ImplicitLayersDifferentiationInterfaceExt)
    @test ext !== nothing
    # A plain AbstractMatrix preconditioner is factorised once at entry (ldiv=true).
    apply = ext._preconditioner_action([2.0 0.0; 0.0 4.0], [1.0, 1.0], true)
    @test apply([1.0, 1.0]) == [0.5, 0.25]
    # A wider preconditioner is applied in the right-hand side's arithmetic: the Krylov
    # workspace refuses a wider action (Q44 review, G1; the test below runs it in GMRES).
    mixed = ext._preconditioner_action(reshape([1 + 2.0^-30], 1, 1), Float32[1], false)
    out = mixed(Float32[1])
    @test out == Float32[1 + 2.0^-30]
    @test eltype(out) == Float32
    # A same-precision preconditioner keeps the existing buffer type.
    same = ext._preconditioner_action([2.0 0.0; 0.0 4.0], [1.0, 1.0], false)
    @test eltype(same([1.0, 1.0])) == Float64
end

@testset "IL-M7-primal-step carries no derivative" begin
    d = ForwardDiff.Dual(2f0, 1f0)
    xp, h = ImplicitLayers._fd_step(d, nothing)
    # The increment is chosen from the primal value and carries no derivative.
    @test !(h isa ForwardDiff.Dual)
    @test h isa Float32
    @test ForwardDiff.partials(xp) == ForwardDiff.Partials((1f0,))  # was 1.0003452f0
    @test ForwardDiff.value(xp) == 2f0 + h
    # The value path is bitwise the primal one: the dual adds no value drift.
    xp0, h0 = ImplicitLayers._fd_step(2f0, nothing)
    @test ForwardDiff.value(xp) == xp0
    @test h == h0
    @test xp0 == 2f0 + Float32(max(1e-7, sqrt(Float64(eps(Float32)))) * 2f0)
end

@testset "IL-M1-cpu default times take the state's element type" begin
    for T in (Float16, Float32)
        f = NeuralODEFactor(LP114Identity(), 1; integrator = EulerIntegrator(2))
        u = T[1]
        z = first(flow_forward(f, u, LP114Empty, LP114Empty))
        @test eltype(z) == T                 # was Float64
        z1, Δ, _ = flow_logdet(f, u, LP114Empty, LP114Empty)
        @test eltype(z1) == T
        @test eltype(Δ) == T                  # the logdet, not a Float64 accumulator
        @test only(z1) == T(2.25)             # two Euler steps of u' = u from 1
        @test Δ == one(T)                     # tr(I) = 1 over the unit span
        # Explicitly wider times still promote (documented).
        w = integrate((u, t) -> u, u, 0.0, 1.0, EulerIntegrator(2))
        @test eltype(w) == Float64
        # An explicitly given wider tspan is used as given and promotes too.
        g = NeuralODEFactor(LP114Identity(), 1; tspan = (0.0, 1.0), integrator = EulerIntegrator(2))
        @test eltype(first(flow_forward(g, u, LP114Empty, LP114Empty))) == Float64
    end
end

@testset "IL-M1-sciml SciML problems use the same time helper" begin
    f = NeuralODEFactor(LP114Identity(), 1; integrator = SciMLIntegrator(Tsit5(); reltol = 1e-8))
    u = Float32[1]
    z = first(flow_forward(f, u, LP114Empty, LP114Empty))
    @test eltype(z) == Float32
    @test only(z) ≈ exp(1.0f0) rtol = 1e-6
    zb = first(flow_reverse(f, z, LP114Empty, LP114Empty))
    @test eltype(zb) == Float32
    @test only(zb) ≈ 1.0f0 rtol = 1e-6
end

@testset "IL-M6 tspan needs two real finite distinct endpoints" begin
    for bad in ((0.0, NaN), (0.0, Inf), (0.0, 1.0, 2.0), (1.0, 1.0), (0.0,), (0.0, 1.0im), (-Inf, 1.0))
        @test_throws ArgumentError NeuralODEFactor(LP114Identity(), 1; tspan = bad)
    end
    # A reversed span keeps its documented meaning: t1 < t0 is allowed.
    f = NeuralODEFactor(LP114Identity(), 1; tspan = (1.0, 0.0), integrator = EulerIntegrator(1))
    @test f.tspan == (1.0, 0.0)
    fwd = NeuralODEFactor(LP114Identity(), 1; integrator = EulerIntegrator(1))
    @test only(first(flow_forward(fwd, [1.0], LP114Empty, LP114Empty))) == 2.0   # 1 + 1·1
    # one reversed Euler step of u' = u: h = -1, so 1 + (-1)·1 = 0
    @test only(first(flow_forward(f, [1.0], LP114Empty, LP114Empty))) == 0.0
end

@testset "IL-M2 nested empty Lux state keeps ExactInversion" begin
    itg = SciMLIntegrator(ImplicitMidpoint(); adaptive = false, dt = 0.25)
    f = NeuralODEFactor(LP114Identity(), 1; integrator = itg)
    p = Polarity(; z0 = Observed(), z1 = Unobserved())
    nested = (layer_1 = (;), layer_2 = (;))
    @test ImplicitLayers._empty_flow_state(nested)
    lens = first(LenticulumCore.assemble(f, p, LP114Empty, nested))
    @test lens.inversion isa LenticulumCore.ExactInversion   # was SolverInversion
    @test first(LenticulumCore.assemble(f, p, LP114Empty, (;))).inversion isa
        LenticulumCore.ExactInversion
    nonempty = (layer_1 = (;), layer_2 = (k = 1,))
    @test !ImplicitLayers._empty_flow_state(nonempty)
    @test first(LenticulumCore.assemble(f, p, LP114Empty, nonempty)).inversion isa
        LenticulumCore.SolverInversion
end

@testset "IL-L1-anchor infinite sentinel has the anchor's type" begin
    @test ImplicitLayers._anchor_cost(DiracBelief(Float32[0]), Float32[1]) === Inf32
    @test ImplicitLayers._anchor_cost(DiracBelief(Float32[1]), Float32[1]) === 0.0f0
    @test ImplicitLayers._anchor_cost(DiracBelief([0.0]), [1.0]) === Inf
    @test ImplicitLayers._anchor_cost(TrivialBelief(), Float32[1]) === 0.0f0
end

@testset "IL-L1-flow-time step and quadrature share one endpoint" begin
    # 0.1 -> 0.9 in 3 steps: fl(t + dt) differs from t0 + k*dt on this grid. The
    # difference is last-bit, so an amplified field makes it observable in the state.
    vf(u, t) = 1e16 .* t .* u
    u0 = [1.0]
    z1, Δ = integrate_with_divergence(vf, u0, 0.1, 0.9, EulerIntegrator(3))
    @test z1 == lp114_grid_euler(vf, u0, 0.1, 0.9, 3)
    zr, Δr = integrate_with_divergence(vf, u0, 0.9, 0.1, EulerIntegrator(3))
    @test zr == lp114_grid_euler(vf, u0, 0.9, 0.1, 3)
    # tr(1e16·t·I) = 1e16·t in one dimension: the quadrature integrates t.
    @test Δ ≈ 1e16 * (0.9^2 - 0.1^2) / 2 rtol = 1e-2
    @test Δr ≈ -1e16 * (0.9^2 - 0.1^2) / 2 rtol = 1e-2
end

@testset "IL-M4-zero-partials solved state rebuilds with N == 0" begin
    f = DEQFactor(LP114DEQLin(), (x = 2, z = 2))
    x = [ForwardDiff.Dual{Nothing,Float64,0}(a, ForwardDiff.Partials{0,Float64}(())) for a in (1.0, 2.0)]
    z, rep, _ = solve_state(f, x, LP114Empty, LP114Empty; ad = AutoForwardDiff())
    @test ForwardDiff.value.(z) == [2.0, 4.0]           # z* = 2x: the reference equilibrium
    @test all(v -> ForwardDiff.npartials(typeof(v)) == 0, z)
    # The primitive entry point the probe crashed in.
    z2, _, _ = ImplicitLayers._implicit_state(AutoForwardDiff(), f, x, LP114Empty,
        LenticulumCore.offset_tree(LP114Empty), LP114Empty, zeros(2))
    @test ForwardDiff.value.(z2) == [2.0, 4.0]
    # One-partial duals keep their exact IFT partials: dz*/dx = 2I, so the seed
    # direction (1,1) gives partials (2,2).
    x1 = [ForwardDiff.Dual(a, 1.0) for a in (1.0, 2.0)]
    z1, _, _ = ImplicitLayers._implicit_state(AutoForwardDiff(), f, x1, LP114Empty,
        LenticulumCore.offset_tree(LP114Empty), LP114Empty, zeros(2))
    @test ForwardDiff.value.(z1) == [2.0, 4.0]
    @test [ForwardDiff.partials(z1[i], 1) for i in 1:2] == [2.0, 2.0]
end

@testset "IL-M4-integer-direction converts to the primal float type" begin
    f = DEQFactor(LP114DEQLin(), (x = 2, z = 2))
    loss(z) = sum(abs2, z) / 2                      # L = ‖2x‖²/2: Hessian 4I wrt x
    x = [1.0, 2.0]
    hv = deq_hvp(loss, f, x, LP114Empty, LP114Empty, [1, 0]; wrt = :x, ad = AutoForwardDiff())
    @test hv == [4.0, 0.0]
    @test eltype(hv) == Float64
    @test deq_hvp(loss, f, x, LP114Empty, LP114Empty, [1.0, 0.0]; wrt = :x,
                  ad = AutoForwardDiff()) == [4.0, 0.0]
    # A non-real direction keeps the current error.
    @test_throws ArgumentError deq_hvp(loss, f, x, LP114Empty, LP114Empty, [1.0im, 0.0];
                                      wrt = :x, ad = AutoForwardDiff())
    # AD nesting in the direction keeps the current error.
    @test_throws ArgumentError deq_hvp(loss, f, x, LP114Empty, LP114Empty,
        [ForwardDiff.Dual(1.0), 0.0]; wrt = :x, ad = AutoForwardDiff())
end

if get(ENV, "LENTICULUM_DEVICE_TESTS", "false") == "true"
    @testset "IL-M4-device-checks every HVP input is device-checked" begin
        JLArrays.allowscalar(false)
        f = DEQFactor(LP114DEQLin(), (x = 2, z = 2))
        loss(z) = sum(abs2, z) / 2
        xh, dir = [0.3, 0.4], [1.0, 0.0]
        # A device direction with a host x (and the converse) must get the clear
        # device error instead of a failure deeper down.
        cases = (() -> deq_hvp(loss, f, xh, LP114Empty, LP114Empty, JLArray(dir);
                               wrt = :x, ad = AutoForwardDiff()),
                 () -> deq_hvp(loss, f, JLArray(xh), LP114Empty, LP114Empty, dir;
                               wrt = :x, ad = AutoForwardDiff()),
                 () -> deq_hvp(loss, f, xh, LP114Empty, LP114Empty, dir;
                               wrt = :x, ad = AutoForwardDiff(), z₀ = JLArray(zeros(2))))
        for case in cases
            err = try
                case()
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin("device HVPs", sprint(showerror, err))
        end
        # A device parameter tree is checked before flattening.
        err = try
            deq_hvp(loss, DEQFactor(CELL, (x = 2, z = 2)), xh,
                (W = JLArray(W₁), U = JLArray(U₁), b = b₁), LP114Empty, dir;
                wrt = :x, ad = AutoForwardDiff())
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("device HVPs", sprint(showerror, err))
    end
else
    @info "LP-114 IL-M4-device-checks: set LENTICULUM_DEVICE_TESTS=true to run the device tests"
end

@testset "IL-L1-size ResidualOperator refuses dimension zero" begin
    ext = Base.get_extension(ImplicitLayers, :ImplicitLayersDifferentiationInterfaceExt)
    op = ext.ResidualOperator{Float64,typeof(identity)}(2, identity)
    @test_throws BoundsError size(op, 0)
    @test_throws BoundsError size(op, -1)
    @test size(op, 1) == size(op, 2) == 2
    @test size(op, 3) == 1
end

@testset "IL-L1-solvers root-solver settings validate at construction" begin
    # maxiters: nonnegative, zero stays allowed.
    for bad in (-1, -10)
        err = try
            PicardSolver(maxiters = bad)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("maxiters", err.msg)
        @test_throws ArgumentError BroydenSolver(maxiters = bad)
        @test_throws ArgumentError LimitedBroydenSolver(maxiters = bad)
    end
    @test PicardSolver(maxiters = 0) isa PicardSolver
    @test BroydenSolver(maxiters = 0) isa BroydenSolver
    @test LimitedBroydenSolver(maxiters = 0) isa LimitedBroydenSolver
    # damping: ImplicitSolvers.Picard documents no domain beyond a finite real;
    # damping = 0 stays allowed, nonfinite and non-real are refused.
    @test PicardSolver(maxiters = 1, damping = 0) isa PicardSolver
    @test PicardSolver(maxiters = 1, damping = 0.5) isa PicardSolver
    for bad in (Inf, NaN, 1.0im)
        err = try
            PicardSolver(maxiters = 1, damping = bad)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("damping", err.msg)
    end
    # init_scale: finite and nonzero.
    for bad in (0, 0.0, Inf, NaN)
        err = try
            BroydenSolver(maxiters = 1, init_scale = bad)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("init_scale", err.msg)
        @test_throws ArgumentError LimitedBroydenSolver(maxiters = 1, init_scale = bad)
    end
    # memory: at least one secant pair.
    for bad in (0, -3)
        err = try
            LimitedBroydenSolver(maxiters = 1, memory = bad)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("memory", err.msg)
    end
    @test LimitedBroydenSolver(maxiters = 1, memory = 1) isa LimitedBroydenSolver
end

@testset "IL-L1-catch canonical mean rethrows unrelated failures" begin
    # An unrelated error inside belief_mean propagates instead of becoming nothing.
    err = try
        ImplicitLayers._point(LP114ThrowingBelief([1.0]))
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("unrelated failure", sprint(showerror, err))
    err2 = try
        ImplicitLayers._canonical_mean(LP114ThrowingBelief([1.0]))
        nothing
    catch e
        e
    end
    @test err2 isa ErrorException
    # The expected "no mean" failures still yield nothing.
    @test ImplicitLayers._point((η = [1.0],)) === nothing          # no belief_mean method
    @test ImplicitLayers._point(LenticulumCore.GaussianBelief([1.0], [0.0;;], true)) === nothing
    @test ImplicitLayers._canonical_mean((η = [1.0],)) === nothing
end

@testset "IL-L1-lux-message errors name the failing argument" begin
    f = LuxFactor(Doubler(), :a => :b; dims = (2, 2), residual = true)
    ps, st = LuxCore.setup(RNG, f)
    y = DiracBelief([2.0, 4.0])
    # π supplies the input, y the output; a non-Dirac π with a valid Dirac y names π.
    err = try
        LenticulumCore.free_energy(f, TrivialBelief(), y, ps, st)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("π", err.msg)
    @test occursin("DiracBelief", err.msg)
    # A non-Dirac y (the output) names y.
    err2 = try
        LenticulumCore.free_energy(f, TrivialBelief(), TrivialBelief(), ps, st)
        nothing
    catch e
        e
    end
    @test err2 isa ArgumentError
    @test occursin("y", err2.msg)
    @test occursin("DiracBelief", err2.msg)
    # The same pair for entropy.
    err3 = try
        LenticulumCore.entropy(f, TrivialBelief(), TrivialBelief(), ps, st)
        nothing
    catch e
        e
    end
    @test err3 isa ArgumentError
    @test occursin("y", err3.msg)
    @test !occursin('\\', err2.msg) && !occursin('\n', err2.msg)     # one line, no stray backslash
end

@testset "IL-L1-enzyme first-order rules refuse ForwardDiff nesting" begin
    ext = Base.get_extension(ImplicitLayers, :ImplicitLayersEnzymeCoreExt)
    @test ext !== nothing
    # The rule-entry guard rejects a ForwardDiff Dual element type in an active
    # argument, with the message the dedicated HVP uses.
    @test_throws ArgumentError ext._reject_nested_duals([ForwardDiff.Dual(1.0)], zeros(1))
    @test_throws ArgumentError ext._reject_nested_duals([1.0], [ForwardDiff.Dual(1.0)])
    @test ext._reject_nested_duals([1.0], zeros(1)) === nothing
    # A full Enzyme trace reaches the guard at the rule entry: a ForwardDiff dual
    # initial state constructed inside the traced region is the reachable nesting.
    f = DEQFactor(LP114DEQLin(), (x = 2, z = 2))
    nested(u) = begin
        z0 = [ForwardDiff.Dual(u[1], 0.0), ForwardDiff.Dual(u[2], 0.0)]
        z = ImplicitLayers._implicit_state(AutoEnzyme(), f, u, LP114Empty,
            LenticulumCore.offset_tree(LP114Empty), LP114Empty, z0)
        return sum(ForwardDiff.value.(first(z)))
    end
    err = try
        DI.gradient(nested, AutoEnzyme(), [1.0, 2.0])
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("AD nesting", sprint(showerror, err))
    # A dual input vector nests at the Julia dispatch instead, and keeps the
    # ForwardDiff guard's error (the other defined entry point).
    nested_u(u) = begin
        d = [ForwardDiff.Dual(u[1]), ForwardDiff.Dual(u[2])]
        z = ImplicitLayers._implicit_state(AutoEnzyme(), f, d, LP114Empty,
            LenticulumCore.offset_tree(LP114Empty), LP114Empty, zeros(2))
        return sum(ForwardDiff.value.(first(z)))
    end
    err2 = try
        DI.gradient(nested_u, AutoEnzyme(), [1.0, 2.0])
        nothing
    catch e
        e
    end
    @test err2 isa ArgumentError
    @test occursin("Nested DEQ solve AD", sprint(showerror, err2))
end


# Findings of the reviews of Q44 (Codex C-, Gemini G-; LP-114 §"Q44").
struct LP114TimeField <: LuxCore.AbstractLuxLayer end
(::LP114TimeField)(ut, ps, st) = (first(ut) .* last(ut), st)

@testset "Q44 review C2/G8: default times carry no derivative and are floats" begin
    itg = SciMLIntegrator(ImplicitMidpoint(); adaptive = false, dt = 0.25)
    fd = NeuralODEFactor(LP114TimeField(), 1; integrator = itg)
    f32 = NeuralODEFactor(LP114TimeField(), 1; integrator = itg, tspan = (0f0, 1f0))
    g(f) = ForwardDiff.derivative(x -> only(first(flow_forward(f, [x], LP114Empty, LP114Empty))), 2f0)
    @test g(fd) == g(f32)
    raw(f) = only(first(flow_forward(f, [ForwardDiff.Dual(2f0, 1f0)], LP114Empty, LP114Empty)))
    @test raw(fd) == raw(f32)               # threw "Cannot determine ordering of Dual tags"
    t0, t1 = ImplicitLayers._factor_times(fd, [1])
    @test t0 isa AbstractFloat && t1 isa AbstractFloat
    td = ImplicitLayers._factor_times(fd, [ForwardDiff.Dual(1f0, 1f0)])
    @test td === (0f0, 1f0)
end

@testset "Q44 review C5: tspan endpoints distinct after conversion" begin
    @test_throws ArgumentError NeuralODEFactor(LP114TimeField(), 1; tspan = (2^53, 2^53 + 1))
end

@testset "Q44 review G1: a wider preconditioner runs inside GMRES" begin
    ext = Base.get_extension(ImplicitLayers, :ImplicitLayersDifferentiationInterfaceExt)
    for ldiv in (false, true)
        left = ext._preconditioner_action(reshape([2.0], 1, 1), Float32[1], ldiv)
        x, rep = ImplicitSolvers.adjoint_solve(v -> 4f0 .* v, Float32[1], ImplicitSolvers.GMRES(); left)
        @test eltype(x) == Float32
        @test x ≈ Float32[0.25]
    end
end

@testset "Q44 review G7: zero-partial duals keep the solved state's type" begin
    f = DEQFactor(LP114DEQLin(), (x = 1, z = 1))
    x = [ForwardDiff.Dual{Nothing,Float32,0}(1f0, ForwardDiff.Partials{0,Float32}(()))]
    zf, _, _ = ImplicitLayers._implicit_state(AutoForwardDiff(), f, ForwardDiff.value.(x), LP114Empty,
        LenticulumCore.offset_tree(LP114Empty), LP114Empty, zeros(Float64, 1))
    z, _, _ = ImplicitLayers._implicit_state(AutoForwardDiff(), f, x, LP114Empty,
        LenticulumCore.offset_tree(LP114Empty), LP114Empty, zeros(Float64, 1))
    @test ForwardDiff.valtype(eltype(z)) == eltype(zf)
    @test ForwardDiff.value.(z) == zf
end

@testset "Q44 review G9: LimitedBroydenSolver refuses a non-real init_scale" begin
    err = try LimitedBroydenSolver(init_scale = 1.0im); nothing catch e; e end
    @test err isa ArgumentError
    @test occursin("init_scale", err.msg)
end

end # LP-114 (Q44) ImplicitLayers

using SciMLSensitivity: ForwardDiffSensitivity
using Zygote: Zygote

struct LP114WiderTimeDynamics <: LuxCore.AbstractLuxLayer end
(::LP114WiderTimeDynamics)(u, ps, st) = (ps.a .* u, st)

@testset "Q48(c) explicit times widen state precision" begin
    u = Float32[1]
    vf(u, t) = u
    itg = SciMLIntegrator(Tsit5(); reltol = 1e-8)
    f = NeuralODEFactor(LP114Identity(), 1; tspan = (0.0, 1.0), integrator = itg)
    z = first(flow_forward(f, u, LP114Empty, LP114Empty))
    @test eltype(z) == Float64
    @test only(z) ≈ exp(1.0) rtol = 1e-7
    @test only(first(flow_reverse(f, z, LP114Empty, LP114Empty))) ≈ 1.0 rtol = 1e-7
    @test only(integrate(vf, u, 0.0, 1.0, itg)) ≈ exp(1.0) rtol = 1e-7
    @test only(integrate((u, t) -> Float32[1], u, 0.0, 1.0, itg)) ≈ 2.0
    @test only(integrate(vf, Float64[1], 0f0, 1f0, itg)) ≈ exp(1.0) rtol = 1e-7
    y, div = integrate_with_divergence(vf, u, 0.0, 1.0, itg)
    @test eltype(y) == Float64
    @test only(y) ≈ exp(1.0) rtol = 1e-7
    @test div ≈ 1.0 rtol = 1e-6
    stiff = SciMLIntegrator(ImplicitMidpoint(); dt = 0.01f0, adaptive = false)
    @test only(integrate(vf, u, 0.0, 1.0, stiff)) ≈ exp(1.0) rtol = 2e-5
    sens = SciMLIntegrator(Tsit5(); reltol = 1e-8, sensealg = ForwardDiffSensitivity())
    with_params = NeuralODEFactor(LP114WiderTimeDynamics(), 1; input = (u, t) -> u,
                                  tspan = (0.0, 1.0), integrator = sens)
    endpoint(a) = only(first(flow_forward(with_params, u, (a=a,), LP114Empty)))
    @test endpoint(1.0f0) isa Float64
    @test ForwardDiff.derivative(endpoint, 1.0f0) ≈ exp(1.0) rtol = 1e-6
    @test only(Zygote.gradient(endpoint, 1.0f0)) ≈ exp(1.0) rtol = 1e-6
    # M2: Float64 state with Float32 parameters under Zygote & ForwardDiff, and ForwardDiff wrt u.
    endpoint_f64(a) = only(first(flow_forward(with_params, [1.0], (a=a,), LP114Empty)))
    @test only(Zygote.gradient(endpoint_f64, 1.0f0)) ≈ exp(1.0) rtol = 1e-6
    @test ForwardDiff.derivative(endpoint_f64, 1.0f0) ≈ exp(1.0) rtol = 1e-6
    @test ForwardDiff.gradient(x -> only(first(flow_forward(with_params, x, (a=1.0f0,), LP114Empty))), u) ≈ [exp(1.0)] rtol = 1e-6
    # M4: _flow_times strips ForwardDiff duals (first-order and nested).
    seen = Ref{Any}()
    vf_seen(x, t) = (seen[] = typeof(t); x)
    ForwardDiff.derivative(s -> only(integrate(vf_seen, [s], 0.0, 1.0, EulerIntegrator(2))), 1.0f0)
    @test seen[] === Float64
    ForwardDiff.hessian(v -> only(integrate(vf_seen, v, 0.0, 1.0, EulerIntegrator(2))), Float32[1.0])
    @test seen[] === Float64
    # L6 & L7: zero-length widened spans keep Float64; abstract eltype works.
    @test eltype(integrate(vf, u, 0.0, 0.0, EulerIntegrator(1))) == Float64
    @test eltype(integrate(vf, u, 0.0, 0.0, itg)) == Float64
    @test integrate(vf, Any[1.0], 0.0, 1.0, EulerIntegrator(1)) == [2.0]

    if get(ENV, "LENTICULUM_DEVICE_TESTS", "false") == "true"
        JLArrays.allowscalar(false)
        euler = EulerIntegrator(1)
        for span in ((0f0, 0.8f0), (1.0, 1.00000001), (0.0, 1.0))
            dev = integrate(vf, JLArray(u), span..., euler)
            @test dev isa JLArray{typeof(first(span))}
            @test Array(dev) == integrate(vf, u, span..., euler)
        end
        default = NeuralODEFactor(LP114Identity(), 1; integrator = euler)
        @test first(flow_forward(default, JLArray(u), LP114Empty, LP114Empty)) isa JLArray{Float32}
        # M5: explicit Float64 tspan widens Float32 device flows in both state policies.
        for policy in (:threaded, :fixed)
            f64 = NeuralODEFactor(LP114Identity(), 1; tspan = (0.0, 1.0),
                                  integrator = euler, state_policy = policy)
            out = first(flow_forward(f64, JLArray(u), LP114Empty, LP114Empty))
            @test out isa JLArray{Float64}
            @test Array(out) == [2.0]
        end
    end
end

if get(ENV, "LENTICULUM_DEVICE_TESTS", "false") == "true"
    @testset "Q48(d) wrapped device HVP arguments" begin
        JLArrays.allowscalar(false)
        d = JLArray([0.3, 0.4])
        de = JLArray([0.1])
        M = JLArray([2.0 0 0; 0 3 0; 0 0 4])
        for wrapped in (view(JLArray([0.3, 0.0, 0.4]), 1:2:3), Diagonal(d), d', transpose(d), Symmetric(M),
                        reshape(view(M, 1:2:3, 1:2:3), 4),
                        Tridiagonal(de, d, de), SymTridiagonal(d, de), Bidiagonal(d, de, :U))
            n = length(wrapped)
            h = fill(0.3, n)
            f = DEQFactor(LP114DEQLin(), (x = n, z = n))
            for (x, ps, direction, z0) in ((wrapped, LP114Empty, h, h),
                    (h, (nested=(wrapped,),), h, h), (h, LP114Empty, wrapped, h),
                    (h, LP114Empty, h, wrapped))
                @test_throws ArgumentError("DEQ second-order adjoints require CPU arrays; device HVPs are unsupported") deq_hvp(
                    sum, f, x, ps, LP114Empty, direction; wrt = :x, ad = AutoForwardDiff(), z₀ = z0)
            end
        end
    end
end
