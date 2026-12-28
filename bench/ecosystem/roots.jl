# Q17: the root and column solvers of ImplicitSolvers against NonlinearSolve.jl and Optim.jl on the same problems. Results: `lib/ImplicitSolvers.jl/src/roots.md` and `descent.md`, "Why not NonlinearSolve.jl".
#
# 1. Roots of z − tanh(Wz + b) (an equilibrium layer) with ‖W‖₂ = γ: how many are solved to the same bound, evaluations, time and bytes of a repeated solve on a prepared cache.
# 2. Which kinds of arrays and numbers each accepts: JLArrays without scalar indexing, ForwardDiff duals in the problem, BigFloat.
# 3. Columns: the stationary points of E(u) = Σ (uᵢ² − 1)²/4 + coupling, from random starts: how often the point is a minimum, evaluations of the residual, time; Optim.jl on the energy beside them.
# 4. The same for the energy of a small network, against Optim.jl.
#
#   julia --project=bench/ecosystem bench/ecosystem/roots.jl          (LENTICULUM_SMOKE=true: fewer and smaller)
using ImplicitSolvers, LinearAlgebra, Random, Printf, JLArrays, ForwardDiff, ADTypes
import NonlinearSolve
import NonlinearSolve as NS
import Optim
const IS = ImplicitSolvers
const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
median(x) = isempty(x) ? NaN : sort(x)[(length(x) + 1) ÷ 2]
least(f, n) = (f(); minimum(@elapsed(f()) for _ in 1:n))

struct Layer{M,V}
    W::M
    b::V
end
(l::Layer)(r, z) = (mul!(r, l.W, z); r .= z .- tanh.(r .+ l.b); r)
(l::Layer)(z) = z .- tanh.(l.W * z .+ l.b)
function layer(rng, T, n, γ)
    W = randn(rng, n, n); W .*= γ / opnorm(W)
    return Layer(T.(W), T.(randn(rng, n) ./ 2))
end

own = (Picard = Picard(), Broyden = Broyden(), LimitedBroyden = LimitedBroyden(; memory = 20))
# Theirs with its defaults, whose starting inverse is scaled by ‖F(u₀)‖ and the start, and with our starting inverse, the identity (α = 1), which suits an equilibrium u − T(u).
# The history is at most n there. Newton's evaluations do not count those of its Jacobian.
theirs(n) = (Broyden = NS.Broyden(), var"Broyden, α = 1" = NS.Broyden(; alpha = 1), LimitedBroyden = NS.LimitedMemoryBroyden(; threshold = min(20, n)),
    var"LimitedBroyden, α = 1" = NS.LimitedMemoryBroyden(; threshold = min(20, n), alpha = 1), Newton = NS.NewtonRaphson(; autodiff = AutoForwardDiff()))
nonlinear(l, u, p) = l(u)
nonlinear!(r, u, l) = l(r, u)
atol(T) = T === Float32 ? T(1e-5) : T(1e-9)
their_cache(l, z0, alg, T) = NS.init(NS.NonlinearProblem{true}(nonlinear!, z0, l), alg; abstol = atol(T), maxiters = 500, termination_condition = NS.AbsNormTerminationMode(norm))

function roots()
    println("1. z = tanh(Wz + b), ‖W‖ = γ, residual norm ≤ 1e-9 (Float64) or 1e-5 (Float32), at most 500 steps; medians over the solved ones")
    @printf("  %-8s %5s %4s  %-38s %7s %6s %10s %9s\n", "type", "n", "γ", "solver", "solved", "evals", "time (µs)", "bytes")
    for T in (Float64, Float32), n in (SMOKE ? (10,) : (10, 100, 1000)), γ in (0.9, 3.0)
        T === Float32 && n == 1000 && continue
        rng = Xoshiro(n); ls = [layer(rng, T, n, γ) for _ in 1:(SMOKE ? 2 : n == 1000 ? 3 : 20)]; z0 = zeros(T, n); k = SMOKE || n == 1000 ? 1 : 10
        for (name, alg) in pairs(own)
            solved, evals, times, bytes = 0, Int[], Float64[], Int[]
            for l in ls
                c = IS.init(RootEquation(InPlace(l), z0), alg; tol = Tolerance(; atol = atol(T), rtol = 0), maxiters = 500)
                go() = (IS.reinit!(c; u0 = z0); IS.solve!(c)); z, rep = go(); ok = norm(l(z)) <= 1.01atol(T); ok == rep.converged || println("  reason $(rep.reason), residual $(norm(l(z)))")
                ok || continue
                solved += 1; push!(evals, rep.nfe); push!(times, least(go, k)); push!(bytes, @allocated go())
            end
            @printf("  %-8s %5d %4.1f  %-38s %3d/%-3d %6d %10.1f %9d\n", T, n, γ, "own $name", solved, length(ls), isempty(evals) ? 0 : median(evals), 1e6median(times), isempty(bytes) ? 0 : median(bytes))
        end
        for (name, alg) in pairs(theirs(n))
            n == 1000 && name == :Newton && continue                          # dense Jacobians: seconds per solve
            solved, evals, times, bytes, wrong = 0, Int[], Float64[], Int[], 0
            for l in ls
                c = their_cache(l, copy(z0), alg, T); go() = (NS.reinit!(c, z0); NS.solve!(c)); s = go(); ok = norm(l(s.u)) <= 1.01atol(T)
                ok == NS.SciMLBase.successful_retcode(s) || (wrong += 1)
                ok || continue
                solved += 1; push!(evals, s.stats.nf); push!(times, least(go, k)); push!(bytes, @allocated go())
            end
            @printf("  %-8s %5d %4.1f  %-38s %3d/%-3d %6d %10.1f %9d%s\n", T, n, γ, "NonlinearSolve $name", solved, length(ls), isempty(evals) ? 0 : median(evals), 1e6median(times),
                isempty(bytes) ? 0 : median(bytes), wrong == 0 ? "" : "  (return code wrong $wrong times)")
        end
    end
end

attempt(f) = try; f() ? "yes" : "wrong result"; catch e; "no: " * first(replace(sprint(showerror, e), '\n' => ' '), 90); end
function kinds()
    println("\n2. What each accepts (n = 10, γ = 0.9)"); rng = Xoshiro(1); l = layer(rng, Float64, 10, 0.9); JLArrays.allowscalar(false)
    exact = first(solve_root(l, zeros(10), Broyden(); tol = Tolerance(; atol = 1e-13, rtol = 0), maxiters = 500)); D = exact .* 0 .+ (1 .- tanh.(l.W * exact .+ l.b) .^ 2); db = ones(10)
    dz = (I - D .* l.W) \ (D .* db)                                              # the derivative of the root with respect to b in direction db
    lift(l, t) = Layer(l.W, l.b .+ t .* db); jl = Layer(JLArray(l.W), JLArray(l.b)); big_ = Layer(big.(l.W), big.(l.b)); near(z, w, e) = norm(Array(z) .- w) < e
    for (name, alg) in pairs(own)
        go(l, z0; tol = 1e-10) = first(solve_root(l, z0, alg; tol = Tolerance(; atol = tol, rtol = 0), maxiters = 500))
        @printf("  %-38s JLArray: %s | duals: %s | BigFloat: %s\n", "own $name", attempt(() -> near(go(jl, JLArray(zeros(10))), exact, 1e-8)), attempt(() -> near(ForwardDiff.derivative(t -> go(lift(l, t), zeros(10)), 0.0), dz, 1e-6)),
            attempt(() -> (z = go(big_, big.(zeros(10)); tol = 1e-40); eltype(z) == BigFloat && norm(big_(z)) < 1e-39)))
    end
    for (name, alg) in pairs(theirs(10))
        go(l, z0; tol = 1e-10) = NS.solve(NS.NonlinearProblem{false}((u, p) -> p(u), z0, l), alg; abstol = tol, maxiters = 500, termination_condition = NS.AbsNormTerminationMode(norm)).u
        @printf("  %-38s JLArray: %s | duals: %s | BigFloat: %s\n", "NonlinearSolve $name", attempt(() -> near(go(jl, JLArray(zeros(10))), exact, 1e-8)), attempt(() -> near(ForwardDiff.derivative(t -> go(lift(l, t), zeros(10)), 0.0), dz, 1e-6)),
            attempt(() -> (z = go(big_, big.(zeros(10)); tol = big"1e-40"); eltype(z) == BigFloat && norm(big_(z)) < 1e-39)))
    end
end

# E(u) = Σ (uᵢ² − 1)²/4 + uᵀCu/2 − xᵀu for each column x: several minima, maxima and saddles
grad(C, u, x) = u .^ 3 .- u .+ C * u .- x
hess(C, u) = Symmetric(Matrix(Diagonal(3 .* u .^ 2 .- 1)) + C)
energy(C, u, x) = sum((u .^ 2 .- 1) .^ 2; dims = 1) ./ 4 .+ sum(u .* (C * u); dims = 1) ./ 2 .- sum(x .* u; dims = 1)
function columns()
    println("\n3. Stationary points of a many-well energy, columns with inputs and starts of their own; bound 1e-9, at most 200 steps")
    @printf("  %3s %5s  %-28s %10s %10s %12s %10s %8s\n", "n", "cols", "solver", "stationary", "minimum", "evals/column", "time (ms)", "MB")
    for n in (2, 10), N in (SMOKE ? (4,) : (1, 64, 512))
        rng = Xoshiro(n + N); C = (A = randn(rng, n, n) ./ 5; A + A'); X = randn(rng, n, N) ./ 4; U0 = randn(rng, n, N); k = SMOKE ? 1 : 5
        minimal(u) = isposdef(hess(C, u))
        report(name, U, evals, t, b) = (ok = [norm(grad(C, U[:, j], X[:, j])) < 1e-8 for j in 1:N]; @printf("  %3d %5d  %-28s %9.0f%% %9.0f%% %12.1f %10.3f %8.2f\n", n, N, name, 100sum(ok) / N,
            100count(j -> ok[j] && minimal(U[:, j]), 1:N) / N, sum(evals) / N, 1e3t, b / 1e6))
        residual(U, cols) = grad(C, U, X[:, cols]); scale(U, cols) = zeros(length(cols))
        newton = (; residual, scale, system = (U, cols) -> (F = [cholesky(hess(C, U[:, j]); check = false) for j in axes(U, 2)]; (issuccess.(F), [r -> f \ r for f in F])))
        trust = (; residual, scale, merit = (U, R, cols) -> vec(energy(C, U, X[:, cols])), model = (U, R, cols) -> [(R[:, j], hess(C, U[:, j])) for j in axes(U, 2)], stable = (U, cols) -> [minimal(U[:, j]) for j in axes(U, 2)])
        for (name, problem, alg) in (("own NewtonDescent", newton, NewtonDescent()), ("own TrustRegion", trust, IS.TrustRegion()))
            go() = solve_columns(problem, U0, alg; tol = Tolerance(; atol = 1e-9, rtol = 0), maxiters = 200)
            U, reports, _ = go(); report(name, U, [r.nfe for r in reports], least(go, k), @allocated go())
        end
        f!(r, u, p) = (mul!(r, p.C, u); r .+= u .^ 3 .- u .- p.x; r)
        jac!(J, u, p) = (J .= p.C; for i in eachindex(u); J[i, i] += 3u[i]^2 - 1; end; J)
        fun = NS.NonlinearFunction{true}(f!; jac = jac!)
        for (name, alg) in (("NonlinearSolve NewtonRaphson", NS.NewtonRaphson()), ("NonlinearSolve TrustRegion", NS.TrustRegion()))
            c = NS.init(NS.NonlinearProblem(fun, U0[:, 1], (; C, x = X[:, 1])), alg; abstol = 1e-9, maxiters = 200, termination_condition = NS.AbsNormTerminationMode(norm))
            evals = zeros(Int, N); U = similar(U0)
            go() = for j in 1:N; NS.reinit!(c, U0[:, j]; p = (; C, x = X[:, j])); s = NS.solve!(c); U[:, j] .= s.u; evals[j] = s.stats.nf; end
            go(); report(name, U, evals, least(go, k), @allocated go())
        end
        # Optim minimises the energy itself, one column at a time. Its counts are of gradients, and it evaluates energies beside them; it stops on the gradient alone here, in the maximum norm.
        value(u, x) = (v = 0.0; for i in eachindex(u); q = 0.0; for l in eachindex(u); q += C[l, i] * u[l]; end; v += (u[i]^2 - 1)^2 / 4 + u[i] * q / 2 - x[i] * u[i]; end; v)
        options = Optim.Options(; g_abstol = 1e-9 / sqrt(n), x_abstol = 0.0, x_reltol = 0.0, f_abstol = 0.0, f_reltol = 0.0, iterations = 200, allow_f_increases = true)
        for (name, alg) in (("Optim NewtonTrustRegion", Optim.NewtonTrustRegion()), ("Optim Newton", Optim.Newton()), ("Optim LBFGS", Optim.LBFGS()))
            evals = zeros(Int, N); U = similar(U0)
            go() = for j in 1:N
                x = X[:, j]; p = (; C, x)
                d = Optim.TwiceDifferentiable(u -> value(u, x), (g, u) -> f!(g, u, p), (H, u) -> jac!(H, u, p), U0[:, j])
                s = Optim.optimize(d, U0[:, j], alg, options); U[:, j] .= Optim.minimizer(s); evals[j] = Optim.g_calls(s)
            end
            go(); report(name, U, evals, least(go, k), @allocated go())
        end
    end
end

# The same question where the residual costs something: E(u) = a|u|²/2 − Σ_k v_k log cosh(W_k u + b_k) − x·u with h hidden units. Ours evaluates all columns together, Optim one at a time without allocating.
function network(; n = 10, N = SMOKE ? 4 : 512, a = 0.5)
    println("\n4. The minima of an energy with h hidden units, $N columns, n = $n, one BLAS thread")
    for h in (SMOKE ? (16,) : (256, 2048))
        rng = Xoshiro(1); W = randn(rng, h, n) ./ sqrt(n); v = 4 .* randn(rng, h) ./ h; b = randn(rng, h); X = randn(rng, n, N) ./ 4; U0 = randn(rng, n, N); k = SMOKE ? 1 : 3
        gradient(U, X) = a .* U .- W' * (v .* tanh.(W * U .+ b)) .- X
        energies(U, X) = vec(a / 2 .* sum(abs2, U; dims = 1) .- sum(v .* log.(cosh.(W * U .+ b)); dims = 1) .- sum(X .* U; dims = 1))
        hessian(u) = (th = tanh.(W * u .+ b); Symmetric(a * I - W' * ((v .* (1 .- th .^ 2)) .* W)))
        minima(U) = 100count(j -> norm(gradient(U[:, j:j], X[:, j:j])) < 1e-8 && isposdef(hessian(U[:, j])), 1:N) / N
        row(name, U, evals, seconds, b) = @printf("  h %4d  %-24s %4.0f%% minima %6.1f evals/column %8.1f ms %8.1f MB\n", h, name, minima(U), sum(evals) / N, 1e3seconds, b / 1e6)
        problem = (; residual = (U, c) -> gradient(U, X[:, c]), scale = (U, c) -> zeros(length(c)), merit = (U, R, c) -> energies(U, X[:, c]),
            model = (U, R, c) -> [(R[:, j], hessian(U[:, j])) for j in axes(U, 2)], stable = (U, c) -> [isposdef(hessian(U[:, j])) for j in axes(U, 2)])
        own() = solve_columns(problem, U0, IS.TrustRegion(); tol = Tolerance(; atol = 1e-9, rtol = 0), maxiters = 200)
        solved, reports, _ = own(); row("own TrustRegion", solved, [r.nfe for r in reports], least(own, k), @allocated own())
        z = zeros(h)
        g!(g, u, x) = (mul!(z, W, u); z .= v .* tanh.(z .+ b); mul!(g, W', z); g .= a .* u .- g .- x; g)
        f(u, x) = (mul!(z, W, u); z .= v .* log.(cosh.(z .+ b)); a / 2 * dot(u, u) - sum(z) - dot(x, u))
        options = Optim.Options(; g_abstol = 1e-9 / sqrt(n), x_abstol = 0.0, x_reltol = 0.0, f_abstol = 0.0, f_reltol = 0.0, iterations = 200, allow_f_increases = true)
        for (name, alg) in (("Optim NewtonTrustRegion", Optim.NewtonTrustRegion()), ("Optim LBFGS", Optim.LBFGS()))
            U = similar(U0); evals = zeros(Int, N)
            go() = for j in 1:N
                x = X[:, j]; d = Optim.TwiceDifferentiable(u -> f(u, x), (g, u) -> g!(g, u, x), (H, u) -> (H .= hessian(u)), U0[:, j])
                r = Optim.optimize(d, U0[:, j], alg, options); U[:, j] .= Optim.minimizer(r); evals[j] = Optim.g_calls(r)
            end
            go(); row(name, U, evals, least(go, k), @allocated go())
        end
    end
end

BLAS.set_num_threads(1)
for part in (isempty(ARGS) ? ("roots", "kinds", "columns", "network") : ARGS)       # or name the parts to run
    part == "roots" ? roots() : part == "kinds" ? kinds() : part == "columns" ? columns() : network()
end
