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
