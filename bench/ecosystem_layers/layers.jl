# Q17: `DEQFactor` against DeepEquilibriumNetworks.jl, and `NeuralODEFactor`'s own RK4 against OrdinaryDiffEq with the adjoints of SciMLSensitivity. Results: `lib/ImplicitLayers.jl/src/deq.md` and `neuralode.md`,
# "Against ...". The numbers of one run are in `results.txt` beside it.
#
# 1. The equilibrium z = tanh(Wz + Ux + b), ‖W‖₂ = 0.9: solve, and gradient of ½|z|² with respect to W, U and b (and x) by Zygote. Both libraries stop when the 2-norm of the residual is at most 1e-10. Errors are against the closed
#    form at a root found to 1e-13; times are the least of repeated calls after a first one, bytes those of a gradient. One input, and a batch: theirs as one system for the whole batch (its own way) and column by column.
# 2. ż = tanh(Wz + b) from 0 to 1: endpoint and the gradient, errors against RK4 with 2000 steps (checked here against Tsit5 at 1e-13).
# 3. Which AD backends differentiate each, and which of them run on JLArrays without scalar indexing.
#
#   julia --project=bench/ecosystem_layers bench/ecosystem_layers/layers.jl          (LENTICULUM_SMOKE=true: small; arguments deqs, odes, kinds name parts)
using ImplicitLayers, LuxCore, Lux, LinearAlgebra, Random, Printf, Zygote, ForwardDiff, ADTypes, DifferentiationInterface
import DeepEquilibriumNetworks as DEN, NonlinearSolve as NS, SciMLSensitivity as SMS, OrdinaryDiffEqTsit5
import Enzyme, Mooncake, JLArrays
const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
# the least of the timed calls after one that compiles; at least two are timed, so that a late compilation is not the result
least(f, n) = (f(); t = @elapsed(f()); min(t, minimum(@elapsed(f()) for _ in 1:(t > 1 ? 1 : max(n - 1, 1)))))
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
failure(e) = first(replace(sprint(showerror, e), '\n' => ' '), 130)
# Theirs stops on ‖g(u) − u‖₂ ≤ 1e-10 as ours does. Its default is the maximum norm at the tolerance given.
their_deq(cell, alg; kw...) = DEN.DeepEquilibriumNetwork(cell, alg; abstol = 1e-10, reltol = 1e-10, termination_condition = NS.AbsNormTerminationMode(norm), maxiters = 500, kw...)
function deqs()
    println("1. Equilibria, ‖residual‖₂ ≤ 1e-10")
    for n in (SMOKE ? (4,) : (10, 100, 300)), N in (SMOKE ? (1, 2) : (1, 32))
        n == 300 && N > 1 && continue
        rng = Xoshiro(n); cell = TanhCell(n); ps, st = LuxCore.setup(rng, cell); x = randn(rng, n, N); Z, G, _ = oracle(ps, x); k = SMOKE ? 1 : 5
        @printf("  n = %d, %d inputs\n  %-52s %8s %8s %10s %10s %10s\n", n, N, "", "error z", "error ∇", "solve (ms)", "∇ (ms)", "∇ (MB)")
        full = BroydenSolver(; tol = 1e-10, maxiters = 500); short = LimitedBroydenSolver(; memory = min(20, n), tol = 1e-10, maxiters = 500)
        for (name, solver, ift) in (("DEQFactor, dense adjoint", full, DenseIFT()), ("DEQFactor, state Jacobian by ForwardDiff", full, DenseIFT(; state_ad = AutoForwardDiff())), ("DEQFactor, GMRES adjoint", full, KrylovIFT()),
                ("DEQFactor, limited Broyden, ForwardDiff Jacobian", short, DenseIFT(; state_ad = AutoForwardDiff())), ("DEQFactor, limited Broyden, GMRES adjoint", short, KrylovIFT()))
            f = DEQFactor(cell, (x = n, z = n); solver, ift)
            solve(ps) = reduce(hcat, [first(solve_state(f, x[:, j], ps, (;); ad = AutoZygote())) for j in 1:N])
            grad() = only(Zygote.gradient(ps -> sum(j -> sum(abs2, first(solve_state(f, x[:, j], ps, (;); ad = AutoZygote()))) / 2, 1:N), ps))
            g = grad(); row(name, solve(ps), Z, flat(g), G, least(() -> solve(ps), k), least(grad, k), @allocated grad())
        end
        # α is minus one: its residual is g(u) − u, so the inverse Jacobian to start from is minus the identity, which is our starting one for u − g(u)
        broyden = NS.Broyden(; alpha = -1); limited = NS.LimitedMemoryBroyden(; threshold = min(20, n), alpha = -1)
        gmres = (; sensealg = SMS.SteadyStateAdjoint(; linsolve = NS.LinearSolve.KrylovJL_GMRES(), autojacvec = SMS.ZygoteVJP(), linsolve_kwargs = (; reltol = 1e-10, abstol = 1e-12)))
        list = [("DeepEquilibriumNetworks, Broyden", broyden, (;), false), ("DeepEquilibriumNetworks, limited-memory Broyden", limited, (;), false), ("DeepEquilibriumNetworks, Newton", NS.NewtonRaphson(), (;), false),
            ("DeepEquilibriumNetworks, Broyden, GMRES adjoint", broyden, gmres, false), ("DeepEquilibriumNetworks, its defaults for the solver", NS.Broyden(), (;), false)]
        N > 1 && append!(list, [("theirs, Broyden, one input at a time", broyden, (;), true), ("theirs, limited Broyden, one input at a time", limited, (;), true)])
        for (name, alg, kw, single) in list
            d = their_deq(cell, alg; kw...)
            _, s = LuxCore.setup(rng, d); p = (; model = ps, init = (;))
            inputs = single ? [x[:, j:j] for j in 1:N] : [x]
            solve() = reduce(hcat, [first(d(xj, p, s)) for xj in inputs]); loss(p) = sum(xj -> sum(abs2, first(d(xj, p, s))) / 2, inputs); grad() = only(Zygote.gradient(loss, p)).model
            try
                g = grad(); row(name, solve(), Z, flat(g), G, least(solve, k), least(grad, k), @allocated grad())
            catch e
                println("  ", rpad(name, 52), " fails: ", failure(e))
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
    println("\n2. Neural ODE, endpoint at t = 1; ForwardDiff only below 100 states")
    for n in (SMOKE ? (3,) : (2, 10, 100))
        rng = Xoshiro(n); net = Field(n); ps, _ = LuxCore.setup(rng, net); z0 = randn(rng, n); k = SMOKE ? 1 : 5
        @printf("  n = %d, %d parameters\n  %-52s %8s %8s %10s %10s %10s\n", n, n^2 + n, "", "error z", "error ∇", "solve (ms)", "∇ (ms)", "∇ (MB)")
        endpoint(itg) = ps -> first(flow_forward(NeuralODEFactor(net, n; integrator = itg), z0, ps, (;)))
        gradient(itg) = (g = only(Zygote.gradient(ps -> sum(abs2, endpoint(itg)(ps)) / 2, ps)); vcat(vec(g.W), g.b))
        fine = RK4Integrator(; steps = SMOKE ? 200 : 2000); Z, G = endpoint(fine)(ps), gradient(fine)
        check = SciMLIntegrator(OrdinaryDiffEqTsit5.Tsit5(); reltol = 1e-13, abstol = 1e-13, sensealg = SMS.GaussAdjoint(; autojacvec = SMS.ZygoteVJP()))
        @printf("  n = %d: the reference differs from Tsit5 at 1e-13 by %.0e in z and %.0e in ∇\n", n, relative(endpoint(check)(ps), Z), relative(gradient(check), G))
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
                println("  ", rpad(name, 52), " fails: ", failure(e))
            end
        end
    end
end
attempt(f) = try; f() ? "yes" : "wrong result"; catch e; "no: " * failure(e); end
# The same loss as a function of one vector, so that every backend can be asked for it
function kinds(; n = 4)
    println("\n3. AD backends (gradient of the loss in the parameters) and JLArrays without scalar indexing, n = $n, one input"); JLArrays.allowscalar(false)
    rng = Xoshiro(n); cell = TanhCell(n); ps, _ = LuxCore.setup(rng, cell); x = randn(rng, n, 1); _, G, _ = oracle(ps, x); G = G[1:(2n^2 + n)]; θ = flat(ps)
    unpack(θ) = (; W = reshape(θ[1:n^2], n, n), U = reshape(θ[(n^2 + 1):2n^2], n, n), b = θ[(2n^2 + 1):end])
    f = DEQFactor(cell, (x = n, z = n); solver = BroydenSolver(; tol = 1e-10, maxiters = 500))
    d = their_deq(cell, NS.Broyden(; alpha = -1)); _, s = LuxCore.setup(rng, d)
    backends = (("Zygote", AutoZygote()), ("ForwardDiff", AutoForwardDiff()), ("Enzyme reverse", AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse), function_annotation = Enzyme.Const)), ("Mooncake", AutoMooncake(; config = nothing)))
    SMOKE && (backends = backends[1:2])                                     # Enzyme and Mooncake take minutes to compile
    for (name, ad) in backends
        ours(θ) = sum(abs2, first(solve_state(f, x[:, 1], unpack(θ), (;); ad))) / 2
        theirs(θ) = sum(abs2, first(d(x, (; model = unpack(θ), init = (;)), s))) / 2
        println("  DEQFactor              ", rpad(name, 16), attempt(() -> relative(DifferentiationInterface.gradient(ours, ad, θ), G) < 1e-6))
        println("  DeepEquilibriumNetworks ", rpad(name, 15), attempt(() -> relative(DifferentiationInterface.gradient(theirs, ad, θ), G) < 1e-6))
    end
    jps = map(JLArrays.JLArray, ps); jx = JLArrays.JLArray(x); gflat(g) = vcat(vec(Array(g.W)), vec(Array(g.U)), Array(g.b))
    fk = DEQFactor(cell, (x = n, z = n); solver = BroydenSolver(; tol = 1e-10, maxiters = 500), ift = KrylovIFT())
    println("  JLArray DEQFactor, GMRES adjoint: ", attempt(() -> relative(gflat(only(Zygote.gradient(p -> sum(abs2, first(solve_state(fk, vec(jx), p, (;); ad = AutoZygote()))) / 2, jps))), G) < 1e-6))
    println("  JLArray DEQFactor, dense adjoint: ", attempt(() -> relative(gflat(only(Zygote.gradient(p -> sum(abs2, first(solve_state(f, vec(jx), p, (;); ad = AutoZygote()))) / 2, jps))), G) < 1e-6))
    # JLArrays refuses BLAS and LAPACK on its arrays; CUDA has much of both, so a "no" here need not be a "no" there
    gmres = SMS.SteadyStateAdjoint(; linsolve = NS.LinearSolve.KrylovJL_GMRES(), autojacvec = SMS.ZygoteVJP())
    for (name, alg, kw) in (("Broyden, default adjoint", NS.Broyden(; alpha = -1), (;)), ("Broyden, GMRES adjoint", NS.Broyden(; alpha = -1), (; sensealg = gmres)), ("Newton", NS.NewtonRaphson(), (;)))
        dj = their_deq(cell, alg; kw...); pj = (; model = jps, init = (;))
        println("  JLArray DeepEquilibriumNetworks, ", name, ": solve ", attempt(() -> relative(Array(first(dj(jx, pj, s))), oracle(ps, x)[1]) < 1e-6),
            " | gradient ", attempt(() -> relative(gflat(only(Zygote.gradient(p -> sum(abs2, first(dj(jx, p, s))) / 2, pj)).model), G) < 1e-6))
    end

    net = Field(n); q, _ = LuxCore.setup(rng, net); z0 = randn(rng, n); η = vcat(vec(q.W), q.b); field(η) = (; W = reshape(η[1:n^2], n, n), b = η[(n^2 + 1):end])
    loss(itg, z0) = q -> sum(abs2, first(flow_forward(NeuralODEFactor(net, n; integrator = itg), z0, q, (;)))) / 2
    Gq = (g = only(Zygote.gradient(loss(RK4Integrator(; steps = 200), z0), q)); vcat(vec(g.W), g.b))
    T5 = OrdinaryDiffEqTsit5.Tsit5(); tight = (; reltol = 1e-10, abstol = 1e-10)
    routes = (("own RK4", RK4Integrator(; steps = 100)), ("Tsit5, default", SciMLIntegrator(T5; tight...)), ("Tsit5, GaussAdjoint", SciMLIntegrator(T5; sensealg = SMS.GaussAdjoint(; autojacvec = SMS.ZygoteVJP()), tight...)))
    for (route, itg) in routes, (name, ad) in backends
        println("  ", rpad(route, 22), " ", rpad(name, 15), attempt(() -> relative(DifferentiationInterface.gradient(η -> loss(itg, z0)(field(η)), ad, η), Gq) < 1e-5))
    end
    jq = map(JLArrays.JLArray, q); jz = JLArrays.JLArray(z0)
    for (route, itg) in routes
        println("  JLArray ", rpad(route, 22), attempt(() -> (g = only(Zygote.gradient(loss(itg, jz), jq)); relative(vcat(vec(Array(g.W)), Array(g.b)), Gq) < 1e-5)))
    end
end
for part in (isempty(ARGS) ? ("deqs", "odes", "kinds") : ARGS); part == "deqs" ? deqs() : part == "odes" ? odes() : kinds(); end
