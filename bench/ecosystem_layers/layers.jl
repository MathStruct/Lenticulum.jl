# Q17: `DEQFactor` against DeepEquilibriumNetworks.jl, and `NeuralODEFactor`'s own RK4 against OrdinaryDiffEq with the adjoints of SciMLSensitivity. Not finished: results of one run in `results.txt` beside it.
#
# 1. The equilibrium z = tanh(Wz + Ux + b), ‖W‖₂ = 0.9: solve, gradient of ½|z|² with respect to W, U, b and x by Zygote; error against the closed form at a root found to 1e-13, time, bytes. One input, and a batch.
# 2. ż = tanh(Wz + b) from 0 to 1: endpoint and the same gradient, error against RK4 with 2000 steps, whose own error is far below the tolerances here.
#
#   julia --project=bench/ecosystem_layers bench/ecosystem_layers/layers.jl          (LENTICULUM_SMOKE=true: small)
using ImplicitLayers, LuxCore, Lux, LinearAlgebra, Random, Printf, Zygote, ForwardDiff, ADTypes, DifferentiationInterface
import DeepEquilibriumNetworks as DEN, NonlinearSolve as NS, SciMLSensitivity as SMS, OrdinaryDiffEqTsit5
const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
least(f, n) = (f(); minimum(@elapsed(f()) for _ in 1:n))
BLAS.set_num_threads(1)

struct TanhCell <: LuxCore.AbstractLuxLayer
    n::Int
end
LuxCore.initialparameters(rng::AbstractRNG, c::TanhCell) = (W = randn(rng, c.n, c.n); W .*= 0.9 / opnorm(W); (; W, U = randn(rng, c.n, c.n) ./ sqrt(c.n), b = randn(rng, c.n) ./ 4))
LuxCore.initialstates(::AbstractRNG, ::TanhCell) = (;)
(c::TanhCell)((z, x), ps, st) = tanh.(ps.W * z .+ ps.U * x .+ ps.b), st

flat(g) = reduce(vcat, vec.((g.W, g.U, g.b)))
# the closed form, column by column: λ = D (I − D W)⁻ᵀ z, D = diag(1 − z²)
function oracle(ps, x)
    f = DEQFactor(TanhCell(size(x, 1)), (x = size(x, 1), z = size(x, 1)); solver = BroydenSolver(; tol = 1e-13, maxiters = 2000))
    Z = reduce(hcat, [first(solve_state(f, x[:, j], ps, (;))) for j in axes(x, 2)])
    Λ = reduce(hcat, [(D = Diagonal(1 .- z .^ 2); D * ((I - D * ps.W)' \ z)) for z in eachcol(Z)])
    return Z, vcat(vec(Λ * Z'), vec(Λ * x'), vec(sum(Λ; dims = 2))), ps.U' * Λ
end
relative(a, b) = norm(a .- b) / norm(b)
function row(name, z, zs, g, gs, t, tg, b)
    @printf("  %-52s %8.0e %8.0e %10.3f %10.3f %10.2f\n", name, relative(z, zs), relative(g, gs), 1e3t, 1e3tg, b / 1e6)
end
function deqs()
    println("1. Equilibria, tolerance 1e-10")
    for n in (SMOKE ? (4,) : (10, 100, 300)), N in (SMOKE ? (1, 2) : (1, 32))
        n == 300 && N > 1 && continue
        rng = Xoshiro(n); cell = TanhCell(n); ps, st = LuxCore.setup(rng, cell); x = randn(rng, n, N); Z, G, _ = oracle(ps, x); k = SMOKE ? 1 : 5
        @printf("  n = %d, %d inputs\n  %-52s %8s %8s %10s %10s %10s\n", n, N, "", "error z", "error ∇", "solve (ms)", "∇ (ms)", "∇ (MB)")
        for (name, ift) in (("DEQFactor, dense adjoint", DenseIFT()), ("DEQFactor, state Jacobian by ForwardDiff", DenseIFT(; state_ad = AutoForwardDiff())), ("DEQFactor, GMRES adjoint", KrylovIFT()))
            f = DEQFactor(cell, (x = n, z = n); solver = BroydenSolver(; tol = 1e-10, maxiters = 500), ift)
            solve(ps) = reduce(hcat, [first(solve_state(f, x[:, j], ps, (;); ad = AutoZygote())) for j in 1:N])
            grad() = only(Zygote.gradient(ps -> sum(j -> sum(abs2, first(solve_state(f, x[:, j], ps, (;); ad = AutoZygote()))) / 2, 1:N), ps))
            g = grad(); row(name, solve(ps), Z, flat(g), G, least(() -> solve(ps), k), least(grad, k), @allocated grad())
        end
        for (name, alg, kw) in (("DeepEquilibriumNetworks, Broyden", NS.Broyden(; alpha = 1), (;)), ("DeepEquilibriumNetworks, limited-memory Broyden", NS.LimitedMemoryBroyden(; threshold = min(20, n), alpha = 1), (;)), ("DeepEquilibriumNetworks, Newton", NS.NewtonRaphson(), (;)),
                ("DeepEquilibriumNetworks, Broyden, GMRES adjoint", NS.Broyden(; alpha = 1), (; sensealg = SMS.SteadyStateAdjoint(; linsolve = NS.LinearSolve.KrylovJL_GMRES(), autojacvec = SMS.ZygoteVJP(), linsolve_kwargs = (; reltol = 1e-10, abstol = 1e-12)))))
            d = DEN.DeepEquilibriumNetwork(cell, alg; abstol = 1e-11, reltol = 1e-11, maxiters = 500, kw...)
            _, s = LuxCore.setup(rng, d); p = (; model = ps, init = (;))
            solve() = first(d(x, p, s)); loss(p) = sum(abs2, first(d(x, p, s))) / 2; grad() = only(Zygote.gradient(loss, p)).model
            try
                g = grad(); row(name, solve(), Z, flat(g), G, least(solve, k), least(grad, k), @allocated grad())
            catch e
                println("  ", rpad(name, 52), " fails: ", first(replace(sprint(showerror, e), '\n' => ' '), 160))
            end
        end
    end
end

struct Field <: LuxCore.AbstractLuxLayer
    n::Int
end
LuxCore.initialparameters(rng::AbstractRNG, c::Field) = (; W = randn(rng, c.n, c.n) .* (2 / sqrt(c.n)), b = randn(rng, c.n))
LuxCore.initialstates(::AbstractRNG, ::Field) = (;)
(c::Field)((z, t), ps, st) = tanh.(ps.W * z .+ ps.b), st
function odes()
    println("\n2. Neural ODE, endpoint at t = 1")
    for n in (SMOKE ? (3,) : (2, 10, 100))
        rng = Xoshiro(n); net = Field(n); ps, _ = LuxCore.setup(rng, net); z0 = randn(rng, n); k = SMOKE ? 1 : 5
        @printf("  n = %d, %d parameters\n  %-52s %8s %8s %10s %10s %10s\n", n, n^2 + n, "", "error z", "error ∇", "solve (ms)", "∇ (ms)", "∇ (MB)")
        endpoint(itg) = ps -> first(flow_forward(NeuralODEFactor(net, n; integrator = itg), z0, ps, (;)))
        gradient(itg) = (g = only(Zygote.gradient(ps -> sum(abs2, endpoint(itg)(ps)) / 2, ps)); vcat(vec(g.W), g.b))
        fine = RK4Integrator(; steps = SMOKE ? 200 : 2000); Z, G = endpoint(fine)(ps), gradient(fine)
        list = Any[("own RK4, $s steps", RK4Integrator(; steps = s)) for s in (SMOKE ? (10,) : (10, 100))]
        for tol in (SMOKE ? (1e-6,) : (1e-6, 1e-10))
            kw = (; reltol = tol, abstol = tol); T5 = OrdinaryDiffEqTsit5.Tsit5()
            n < 100 && push!(list, (@sprintf("Tsit5 %.0e, ForwardDiff (our default)", tol), SciMLIntegrator(T5; kw...)))
            push!(list, (@sprintf("Tsit5 %.0e, GaussAdjoint", tol), SciMLIntegrator(T5; sensealg = SMS.GaussAdjoint(; autojacvec = SMS.ZygoteVJP()), kw...)))
            push!(list, (@sprintf("Tsit5 %.0e, InterpolatingAdjoint", tol), SciMLIntegrator(T5; sensealg = SMS.InterpolatingAdjoint(; autojacvec = SMS.ZygoteVJP()), kw...)))
        end
        for (name, itg) in list
            try
                g = gradient(itg); row(name, endpoint(itg)(ps), Z, g, G, least(() -> endpoint(itg)(ps), k), least(() -> gradient(itg), k), @allocated gradient(itg))
            catch e
                println("  ", rpad(name, 52), " fails: ", first(replace(sprint(showerror, e), '\n' => ' '), 160))
            end
        end
    end
end
for part in (isempty(ARGS) ? ("deqs", "odes") : ARGS); part == "deqs" ? deqs() : odes(); end
