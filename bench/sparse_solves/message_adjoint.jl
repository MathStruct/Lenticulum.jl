# The nonsymmetric system of the library: `(I - D')λ = g` of the implicit graph adjoint (criterion D, and part of
# A). `:krylov` is an alias of `:gmres` there; the method below replaces it in this process only, so that the
# restart, the backend and the report can be chosen without touching `lib/`.

mutable struct Probe
    alg::Any            # budget -> algorithm
    reports::Vector{Any}
    capture::Bool
    system::Any
end
const PROBE = Probe(nothing, [], false, nothing)

function MyceliumLearning._graph_linear_solve(::Val{:krylov}, A, rhs, ctx, tol, maxiter)
    ML = MyceliumLearning
    if PROBE.capture
        D = LenticulumCore._graph_jacobian(ctx.ad, ML._graph_state_map, ctx.x, ctx.ps, ctx; ε = ctx.ε)
        PROBE.system = (Matrix(D'), copy(rhs))
    end
    vjp(v) = @something ML._graph_adjoint_product(ctx, v) zero(v)
    λ, report = ImplicitSolvers.fixed_point_adjoint(vjp, rhs, PROBE.alg(length(rhs), maxiter); tol = ML._graph_solver_tolerance(tol))
    push!(PROBE.reports, report)
    report.converged || error("GMRES did not converge: $(report.reason)")
    return λ
end

const ADJOINT_ALGS = [
    ("GMRES", "30") => (n, k) -> GMRES(restart = min(n, 30), maxiters = k),
    ("GMRES", "budget") => (n, k) -> GMRES(restart = min(n, k), maxiters = k),
    ("KrylovJL GMRES", "30") => (n, k) -> KrylovJL(:gmres; memory = min(n, 30), maxiters = k),
    ("KrylovJL GMRES", "budget") => (n, k) -> KrylovJL(:gmres; memory = min(n, k), maxiters = k),
    ("GMRES", "60") => (n, k) -> GMRES(restart = min(n, 60), maxiters = k),
]

flat(ps) = LenticulumCore._flatten(ps)

function message_adjoint(io, smoke)
    println("\nThe implicit graph adjoint, `(I - D')λ = g` (tolerance of the library, 1e-10)\n")
    println("| graph | n | solver | restart | iterations | linear solve ms | bytes | residual | error of λ | gradient, Zygote, ms | MB | error of the gradient |")
    println("|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    graphs = Any[("chain T=$T", () -> kalman_chain(T; coupling = ExactCoupling()), true) for T in (smoke ? (1,) : (1, 3, 8, 16, 32))]
    append!(graphs, [("grid $w x $w", () -> grid_graph(w, 1.0)[1:3], false) for w in (smoke ? (2,) : (3, 5))])
    for (name, make, tree) in graphs
        g, ps, st = make()
        schedule = tree ? tree_schedule(g) : spanning_tree_schedule(g)
        grad(solver) = free_energy_gradient(MessageStore(g), g, ps, st; ad = AutoZygote(), schedule, adjoint = :implicit,
                                            linear_solver = solver, maxsweeps = 10_000, tol = tree ? 1e-10 : 1e-12)
        PROBE.alg = last(first(ADJOINT_ALGS)); PROBE.system = nothing
        PROBE.capture = true; grad(:krylov); PROBE.capture = false
        PROBE.system === nothing && error("$name: the implicit adjoint was not used")
        Dt, rhs = PROBE.system
        exact = (I - Dt) \ rhs
        reference = flat(grad(:dense))
        n = length(rhs)
        for ((solver, restart), alg) in ADJOINT_ALGS
            cache = init(LinearSystem(FixedPointOperator(Dt), copy(rhs)), alg(n, 1000); tol = Tolerance(atol = 5e-11, rtol = 5e-11))
            λ, report = ImplicitSolvers.solve!(cache)
            res, err = norm((I - Dt) * λ - rhs) / norm(rhs), norm(λ - exact) / norm(exact)
            linear = timed(() -> ImplicitSolvers.solve!(cache), smoke)
            PROBE.alg = alg
            empty!(PROBE.reports)
            gradient = flat(grad(:krylov))
            iterations = last(PROBE.reports).iterations
            whole = timed(() -> grad(:krylov), smoke; budget = 5.0)
            gerr = norm(gradient - reference) / norm(reference)
            @printf("| %s | %d | %s | %s | %d | %.3f | %d | %.1e | %.1e | %.1f | %.1f | %.1e |\n", name, n, solver, restart,
                    iterations, 1e3linear.min, linear.bytes, res, err, 1e3whole.min, whole.bytes / 1e6, gerr)
            println(io, join((name, n, solver, restart, iterations, report.converged, 1e3linear.min, 1e3linear.median, linear.bytes,
                              res, err, 1e3whole.min, 1e3whole.median, whole.bytes, gerr), '\t'))
            flush(io); flush(stdout)
        end
    end
end

# Added after the first full run, in which identical work differed by up to a factor of 2 in time: the restarts in
# turn, `rounds` times, at more chain lengths; and both backends on the same operators with a random cotangent.
const RESTART_CHAINS = [("chain T=$T", () -> kalman_chain(T; coupling = ExactCoupling()), true) for T in (SMOKE ? (1,) : (8, 12, 16, 20, 24, 32))]
const RESTART_LOOPS = [("exact grid $w x $w pv=$pv", () -> exact_grid(w, pv), false) for (w, pv) in (SMOKE ? ((2, 1.0),) : ((3, 1.0), (5, 1.0), (5, 100.0)))]

# `grid_graph` has the default couplings, which cut every message (`D = 0`); here they are exact.
function exact_grid(w, pv)
    rng, b, ps = Xoshiro(1), GraphBuilder(), Dict{Symbol,Any}()
    at(i, j) = Symbol(:x, i, :_, j)
    for j in 1:w, i in 1:w
        variable!(b, at(i, j), 1)
        u = Symbol(:u, i, :_, j)
        factor!(b, u, GaussianPrior(:x, randn(rng, 1), fill(pv, 1, 1)))
        connect!(b, u, :x, at(i, j); coupling = ExactCoupling())
        ps[u] = (;)
    end
    for j in 1:w, i in 1:w, (di, dj) in ((1, 0), (0, 1))
        (i + di <= w && j + dj <= w) || continue
        f = Symbol(:s, i, :_, j, :_, di)
        factor!(b, f, LinearConstraintFactor((a = 1, b = 1), 1; noise = fill(1.0, 1, 1)))
        connect!(b, f, :a, at(i, j); coupling = ExactCoupling())
        connect!(b, f, :b, at(i + di, j + dj); coupling = ExactCoupling())
        ps[f] = (A = (a = ones(1, 1), b = -ones(1, 1)), c = [0.0])
    end
    g = build(b)
    return g, (; (f.name => ps[f.name] for f in g.factors)...), (;)
end

function restart_study(io, smoke, graphs; rounds = smoke ? 1 : 7)
    println("\nThe restart, timed in turn ($rounds rounds, minimum and median)\n")
    println("| graph | n | restart | iterations | gradient, Zygote, ms | median ms | MB | iterations, random cotangent | KrylovJL | in-house ms | KrylovJL ms |")
    println("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    names = ("30" => 30, "60" => 60, "budget" => typemax(Int))
    for (name, make, tree) in graphs
        g, ps, st = make()
        schedule = tree ? tree_schedule(g) : spanning_tree_schedule(g)
        grad() = free_energy_gradient(MessageStore(g), g, ps, st; ad = AutoZygote(), schedule, adjoint = :implicit,
                                      linear_solver = :krylov, maxsweeps = 10_000, tol = tree ? 1e-10 : 1e-12)
        algs = [name => (n, k) -> GMRES(restart = min(n, k, r), maxiters = k) for (name, r) in names]
        PROBE.alg = last(first(algs)); PROBE.system = nothing
        PROBE.capture = true; grad(); PROBE.capture = false
        Dt, rhs = PROBE.system
        iszero(Dt) && error("$name: every message is cut")
        println(stderr, name, ": spectral radius of D ", maximum(abs, eigvals(Dt)))
        n, b = length(rhs), randn(Xoshiro(7), length(rhs))
        times, bytes, iterations = [Float64[] for _ in algs], zeros(Int, 3), zeros(Int, 3)
        for _ in 1:rounds, (i, (_, alg)) in enumerate(algs)
            PROBE.alg = alg
            empty!(PROBE.reports)
            r = @timed grad()
            push!(times[i], 1e3r.time); bytes[i] = r.bytes; iterations[i] = last(PROBE.reports).iterations
        end
        for (i, (label, r)) in enumerate(names)
            pair = map((GMRES(restart = min(n, 1000, r), maxiters = 1000), KrylovJL(:gmres; memory = min(n, 1000, r), maxiters = 1000))) do alg
                init(LinearSystem(FixedPointOperator(Dt), b), alg; tol = Tolerance(atol = 0.0, rtol = 1e-10))
            end
            reports = map(last ∘ ImplicitSolvers.solve!, pair)
            linear = [Float64[], Float64[]]
            for _ in 1:rounds, k in 1:2
                push!(linear[k], 1e3 * @elapsed ImplicitSolvers.solve!(pair[k]))
            end
            counts = map(r -> r.converged ? string(r.iterations) : "$(r.iterations) ($(r.reason))", reports)
            @printf("| %s | %d | %s | %d | %.1f | %.1f | %.1f | %s | %s | %.3f | %.3f |\n", name, n, label, iterations[i], minimum(times[i]),
                    median(times[i]), bytes[i] / 1e6, counts..., minimum.(linear)...)
            println(io, join((name, n, label, iterations[i], minimum(times[i]), median(times[i]), bytes[i], counts..., minimum.(linear)...), '\t'))
            flush(io)
        end
        flush(stdout)
    end
end
