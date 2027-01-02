# V126: how far off is an observable of a composed graph, and can a sparse computation say so?
#
# Factors r_i(w) = a_i·w + β_i sin(b_i·w) - d_i on a few neighbouring states each, as many factors as states, and one linear observable c·w
# (`vault/Research Questions/Observable Error Under Composition.md`). The true relation F differs from the model M by at most m_i, the scheme solves
# N with |N - M| ≤ a_i, and the solver leaves s_i = |N(w)|. From the returned state w alone, with sparse factorisations:
#   the gain of factor i is |λ_i| with J'λ = c, one transposed solve; K ≥ 1/σ_min(J) from one Cholesky factorisation of J'J - τ²I;
#   the bound is `certified_bound` of `lean/Lenticulum/ObservableGain.lean`, and the verdict "unknown" if a condition of it fails.
#
# 1. Random graphs: the estimate against dense inverses and singular values, the bound against true answers. Stops if a bound is violated.
# 2. Two relations y = x² and y = c that come to contact as c → 0, behind a chain: where the verdict turns to "unknown", and what the answers do.
# 3. Exact contact of order k. The observables x and x^k.
# 4. Time and fill for large graphs.
# 5. Control: 35 factors whose derivative in a shared state vanishes at the returned state, but not their curvature (from the review of PR 298).
#   julia bench/observable_gain.jl            (standard library only; LENTICULUM_SMOKE=true: fewer and smaller graphs)
using LinearAlgebra
using Printf: @printf
using Random: Xoshiro, randperm
using SparseArrays
using Statistics: median

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"

"Rows a_i, b_i, the sizes β and offsets d. A, B are sparse with the same pattern."
struct Model
    A::SparseMatrixCSC{Float64, Int}
    B::SparseMatrixCSC{Float64, Int}
    β::Vector{Float64}
    d::Vector{Float64}
end
residual(M::Model, w) = M.A * w .+ M.β .* sin.(M.B * w) .- M.d
jacobian(M::Model, w) = M.A + Diagonal(M.β .* cos.(M.B * w)) * M.B
"|r_i(w + v) - r_i(w) - J_i v| ≤ curvature[i] |v on the states of factor i|²"
curvature(M::Model) = abs.(M.β) .* vec(sum(abs2, M.B; dims = 2)) ./ 2

"Which states a factor holds, by the model. A derivative can vanish where the curvature does not, so the pattern of the Jacobian at one state is not enough."
states(M::Model) = (map(!iszero, M.A) + map(!iszero, M.B)) .> 0

"""
    gain(J, c, l, held)

What the returned state says about the observable `c`: the gains `λ`, the defect `η = |c - J'λ|`, a bound `K` of the inverse, and the curvature constants
`Λ` (of the stacked residual) and `L` (weighted by the gains) from the local ones `l`; `held[i, j]` says that factor `i` holds state `j`. `nothing` and a reason if the sparse tests do not decide.
"""
function gain(J, c, l, held; steps = 40)
    F = lu(J; check = false)
    issuccess(F) || return nothing, :singular
    λ = F' \ c
    all(isfinite, λ) || return nothing, :singular
    λ += F' \ (c - J'λ)
    # inverse iteration: σ is the length of J v for a unit vector v, hence at least σ_min
    v = normalize!(randn(Xoshiro(1), size(J, 2))); σ = Inf
    for _ in 1:steps
        u = F \ (F' \ v)
        all(isfinite, u) && !iszero(u) || return nothing, :singular
        v = normalize!(u); new = norm(J * v); done = abs(new - σ) <= 1e-3 * new; σ = new
        done && break
    end
    H = J'J; round = 10 * size(J, 1) * eps() * opnorm(J, 1) * opnorm(J, Inf)       # a heuristic allowance for rounding, not a proof
    for q in (0.95, 0.7, 0.3)
        τ² = (q * σ)^2
        τ² > 2round || return nothing, :rounding
        issuccess(cholesky(Symmetric(H - τ² * I); check = false)) || continue
        Λ = sqrt(maximum(held' * (l .^ 2))); L = maximum(held' * (abs.(λ) .* l))
        return (; λ, η = norm(c - J'λ), K = 1 / sqrt(τ² - round), Λ, L, fill = nnz(F)), :ok
    end
    return nothing, :spectrum
end

"The bound of `certified_bound` for a linear observable, or a reason why there is none. `δ` bounds the three errors of each factor, the model error on the whole
ball of radius `r` if the existence of an answer is wanted too. `ρ` is the radius in which answers are covered."
function certify(J, c, l, held, δ)
    g, why = gain(J, c, l, held)
    g === nothing && return nothing, why
    n = norm(δ); r = 2g.K * n
    4 * g.K^2 * g.Λ * n <= 1 || return nothing, :errors
    return (; g..., first = dot(abs.(g.λ), δ), bound = dot(abs.(g.λ), δ) + g.η * r + g.L * r^2, r, ρ = 1 / (2g.K * g.Λ), state = norm(c) * r), :ok
end

"Newton's method for r(w) + e(w) = 0, `e` returns the values and the diagonal scaling of `E` in its derivative."
function newton(M, w, e = w -> (0.0, 0.0), E = M.B; tol = 1e-12, most = 50)
    for _ in 1:most
        val, der = e(w); r = residual(M, w) .+ val
        norm(r, Inf) <= tol && return w
        F = lu(jacobian(M, w) + Diagonal(der .* ones(length(r))) * E; check = false)
        issuccess(F) || return nothing
        w = w - F \ r
        all(isfinite, w) || return nothing
    end
    return nothing
end

"The model whose residual at `w` is `-e`: its answers are those that an error `e` of the factors can produce."
shifted(M, w, e) = Model(M.A, M.B, M.β, M.d .+ residual(M, w) .+ e)

"A graph with n states. The factor i holds i, one or two earlier neighbours and, for a third of them, a later one: loops."
function graph(rng, n, kind; coupling = 1.0)
    I_, J_, V, U = Int[], Int[], Float64[], Float64[]
    side = isqrt(n)
    for i in 1:n
        js = kind == :chain ? [i - 1] : kind == :tree ? [i ÷ 2] : [i % side == 1 ? 0 : i - 1, i - side]
        js = filter(>(0), js)
        i < n && rand(rng) < 1 / 3 && push!(js, kind == :grid ? min(n, i + 1) : i + 1)
        push!(I_, i); push!(J_, i); push!(V, rand(rng, (-1, 1)) * (1 + rand(rng))); push!(U, randn(rng))
        for j in unique(js)
            push!(I_, i); push!(J_, j); push!(V, coupling * (2rand(rng) - 1)); push!(U, randn(rng))
        end
    end
    M = Model(sparse(I_, J_, V, n, n), sparse(I_, J_, U, n, n), 0.2 .* (2 .* rand(rng, n) .- 1), zeros(n))
    w = randn(rng, n)
    return Model(M.A, M.B, M.β, residual(M, w)), w
end

function random_graphs()
    println("1. random graphs, observable: one state in the middle. Errors of the three kinds of size ε each")
    println("   kind    n     ε      certified  unknown (*)  K/dense       gain error  bound/worst answer found  |c|·state bound/worst  true errors within")
    seeds = SMOKE ? 5 : 40; total = 0; violated = 0; missed = 0
    for kind in (:chain, :tree, :grid), n in (25, 100, 400), ε in (1e-2, 1e-4, 1e-6)
        K = Float64[]; dλ = Float64[]; ratio = Float64[]; naive = Float64[]; why = Symbol[]; checked = 0; skipped = 0; fine = 0
        for seed in 1:seeds
            rng = Xoshiro(1000 * n + seed)
            M, w₀ = graph(rng, n, kind); l = curvature(M)
            c = zeros(n); c[n ÷ 2] = 1
            m = ε .* rand(rng, n); a = ε .* rand(rng, n)
            φ = 2π .* rand(rng, n); E = M.B[:, randperm(rng, n)]
            wave(size, φ) = w -> (size .* sin.(E * w .+ φ), size .* cos.(E * w .+ φ))
            N = newton(M, w₀, wave(a, φ), E)                            # the scheme's equations, and a solver that stops early
            N === nothing && (skipped += 1; continue)
            w = N + ε / 10 * randn(rng, n)
            s = abs.(residual(M, w) .+ wave(a, φ)(w)[1])
            δ = m .+ a .+ s; J = jacobian(M, w)
            @assert norm(J * ones(n) - (residual(M, w .+ 1e-6) - residual(M, w .- 1e-6)) ./ 2e-6, Inf) < 1e-6
            cert, reason = certify(J, c, l, states(M), δ)
            push!(why, reason)
            if cert === nothing            # was the refusal needed? The first-order estimate against the worst signs, without a guarantee
                λ = J' \ c; est = dot(abs.(λ), δ)
                found = [newton(shifted(M, w, σ .* δ .* sign.(λ)), w) for σ in (1, -1)]
                fine += all(ws -> ws !== nothing && abs(dot(c, ws - w)) <= 2est, found)
                continue
            end
            for size in (0.01, 1.0)                                      # the constants Λ and L themselves, for random directions
                v = size * randn(rng, n); ρ = abs.(residual(M, w + v) - residual(M, w) - J * v)
                norm(ρ) <= cert.Λ * norm(v)^2 + 1e-10 && dot(abs.(cert.λ), ρ) <= cert.L * norm(v)^2 + 1e-10 || (violated += 1)
            end
            D = inv(Matrix(J)); push!(K, cert.K * minimum(svdvals(Matrix(J)))); push!(dλ, norm(D'c - cert.λ) / norm(D'c))
            # true relations: smooth random ones, and constant shifts with the worst signs, both allowed by m
            sg = sign.(cert.λ); worst = 0.0
            truths = Any[wave(m .* rand(rng, (-1, 1), n), 2π .* rand(rng, n)) for _ in 1:3]
            push!(truths, w -> (m .* sg, 0.0)); push!(truths, w -> (-m .* sg, 0.0))
            for F in truths
                ws = newton(M, w, F, E)
                (ws === nothing || norm(ws - w) > cert.r) && (missed += 1; continue)
                err = dot(c, ws) - dot(c, w); checked += 1; total += 1
                abs(err) <= cert.bound || (violated += 1)
                # the signed formula: contributions of model, inference and solver error
                parts = dot(cert.λ, -F(ws)[1] .* ones(n)) + dot(cert.λ, wave(a, φ)(w)[1]) - dot(cert.λ, residual(M, w) .+ wave(a, φ)(w)[1])
                abs(err - parts) <= cert.η * cert.r + cert.L * cert.r^2 + 1e-10 || (violated += 1)
            end
            # all three errors with the worst signs at once: the model's residual at the answer minus that at w is any vector within δ
            for sig in (1, -1)
                ws = newton(shifted(M, w, sig .* δ .* sg), w)
                (ws === nothing || norm(ws - w) > cert.r) && (missed += 1; continue)
                worst = max(worst, abs(dot(c, ws - w))); abs(dot(c, ws - w)) <= cert.bound || (violated += 1)
            end
            worst > 0 && (push!(ratio, cert.bound / worst); push!(naive, cert.state / worst))
        end
        ok = count(==(:ok), why)
        if ok == 0
            @printf("   %-6s %4d  %.0e  %5d/%d   %4d (%d)   %s\n", kind, n, ε, 0, length(why), length(why), fine, "reasons: " * join(unique(why), ", "))
        else
            @assert minimum(K) >= 1 - 1e-9 && maximum(dλ) < 1e-8
            @printf("   %-6s %4d  %.0e  %5d/%d   %4d (%d)   %.3f–%.3f   %.0e      %5.2f (max %5.2f)        %8.1f   %15d\n", kind, n, ε, ok, length(why), length(why) - ok, fine,
                    minimum(K), maximum(K), maximum(dλ), median(ratio), maximum(ratio), median(naive), checked)
        end
        skipped > 0 && println("          $skipped graphs skipped: Newton found no answer of the scheme's equations")
    end
    println("   (*) of these, the first-order estimate is within a factor 2 of the errors that Newton finds for the worst signs, or above them")
    println("   $total answers of true relations tested; bounds violated: $violated; no answer within the certified radius: $missed")
    @assert violated == 0 && missed == 0
end

"The relations y = x^k and y = c, then a chain of n linear factors z_1 = y + x, z_{i+1} = z_i / 2 + 1. States (x, y, z...)."
function contact_jacobian(x, k, n)
    J = spzeros(n + 2, n + 2)
    J[1, 1] = -k * x^(k - 1); J[1, 2] = 1; J[2, 2] = 1
    for i in 1:n
        J[i + 2, i + 2] = 1
        i == 1 ? (J[3, 1] = -1; J[3, 2] = -1) : (J[i + 2, i + 1] = -0.5)
    end
    return J
end

function towards_contact()
    δ₀ = 1e-4; n = 20
    println("\n2. y = x² and y = c behind a chain of $n factors, each of the two known up to δ = $δ₀, observable x. The answers are ±√c")
    println("   c        slope at the answer  gain of x   K       4K²Λδ     verdict   bound      true worst error  answers left by the full shift down")
    for c₀ in (1e-1, 1e-2, 3e-3, 1e-3, 3e-4, 2e-4, 1e-4, 0.0)
        x = sqrt(c₀); J = contact_jacobian(x, 2, n); c = zeros(n + 2); c[1] = 1; held = map(!iszero, contact_jacobian(1.0, 2, n))
        l = zeros(n + 2); l[1] = 1.0; δ = zeros(n + 2); δ[1:2] .= δ₀
        g, why = gain(J, c, l, held); cert, verdict = certify(J, c, l, held, δ)
        # the shifts s in [-2δ, 2δ] of c that leave an answer; the error is that of the answer √(c + s), which ends at 0 where the two merge
        up = sqrt(c₀ + 2δ₀) - x; down = x - sqrt(max(c₀ - 2δ₀, 0.0)); left = c₀ > 2δ₀ ? 2 : c₀ == 2δ₀ ? 1 : 0
        worst = max(up, down)
        if g === nothing
            @printf("   %.0e  %8.4f             %-8s   %-6s  %-8s  %-8s  %-9s  %.4f            %d\n", c₀, 2x, "-", "-", "-", "unknown", "-", worst, left)
        else
            @printf("   %.0e  %8.4f             %8.2f   %6.1f  %.2e  %-8s  %-9s  %.4f            %d\n", c₀, 2x, abs(g.λ[1]), g.K, 4g.K^2 * g.Λ * norm(δ),
                    cert === nothing ? "unknown" : "known", cert === nothing ? "-" : string(round(cert.bound; sigdigits = 3)), worst, left)
        end
        cert === nothing || @assert worst <= cert.bound && left == 2
        c₀ == 0 && @assert why != :ok
    end
end

function at_contact()
    println("\n3. y = x^k and y = 0 at exact contact, one shift by δ: error of the observable over δ")
    println("   k   verdict    observable x: δ = 1e-2     1e-4       1e-6       1e-8    observable x^k: the same four")
    for k in 1:4
        x = 0.0; J = contact_jacobian(x, k, 5); c = zeros(7); c[1] = 1
        _, why = gain(J, c, zeros(7), map(!iszero, contact_jacobian(1.0, k, 5))); δs = (1e-2, 1e-4, 1e-6, 1e-8); xs = [δ^(1 / k) for δ in δs]
        @printf("   %d   %-8s                %8.1f  %9.1f  %9.1f  %9.1f                 %.2f  %.2f  %.2f  %.2f\n", k, why == :ok ? "known" : "unknown",
                (xs ./ δs)..., (xs .^ k ./ δs)...)
        @assert (why == :ok) == (k == 1)
    end
end

function large()
    println("\n4. cost for one observable, seconds (second run)")
    println("   kind       n   entries of J  entries of LU   Newton's LU   gain with K   verdict")
    for (kind, sizes) in ((:chain, (10^3, 10^4, 10^5)), (:grid, (32^2, 100^2, 200^2))), n in (SMOKE ? sizes[1:1] : sizes)
        M, w = graph(Xoshiro(n), n, kind; coupling = 0.5); J = jacobian(M, w); c = zeros(n); c[n ÷ 2] = 1; l = curvature(M)
        held = states(M); lu(J); gain(J, c, l, held)
        t1 = @elapsed lu(J); t2 = @elapsed (g, why) = gain(J, c, l, held)
        @printf("   %-6s %7d   %9d   %11s   %.1e       %.1e       %s\n", kind, n, nnz(J), g === nothing ? "-" : string(g.fill), t1, t2, why)
    end
end

function vanishing_derivatives()
    n = 36
    println("\n5. x_i + sin y - 1 = 0 for $(n - 1) factors and y = π/2, at the answer: no derivative in y. Error e in the last factor, observable Σ x_i")
    println("   e       verdict   bound     true error  bound if the states are read off the Jacobian")
    A = sparse([1:n; 1:n-1], [1:n; fill(n, n - 1)], [ones(n); fill(-cos(π / 2), n - 1)], n, n)      # cancels the rounding of cos(π/2): exact zeros
    M = Model(A, sparse(1:n-1, fill(n, n - 1), ones(n - 1), n, n), [ones(n - 1); 0.0], zeros(n))
    w = [zeros(n - 1); π / 2]; M = Model(M.A, M.B, M.β, residual(M, w)); J = jacobian(M, w); l = curvature(M)
    @assert all(iszero, J[1:n-1, n]) && all(states(M)[1:n-1, n])
    c = [ones(n - 1); 0.0]
    for e in (0.1, 0.05, 0.01)
        δ = [zeros(n - 1); e]; cert, _ = certify(J, c, l, states(M), δ); wrong, _ = certify(J, c, l, map(!iszero, J), δ)
        err = maximum(abs(dot(c, newton(shifted(M, w, s .* δ), w) - w)) for s in (1, -1))
        @printf("   %.2f    %-8s  %-8s  %.4f      %.4f\n", e, cert === nothing ? "unknown" : "known", cert === nothing ? "-" : string(round(cert.bound; digits = 4)), err, wrong.bound)
        @assert wrong.bound < err && (cert === nothing || err <= cert.bound)
        @assert (cert === nothing) == (e == 0.1)
    end
end

random_graphs(); towards_contact(); at_contact(); large(); vanishing_derivatives()
