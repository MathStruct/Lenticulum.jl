# L31: which coordinates should a learned Gaussian precision J have? Four of them, on the same samples and from the same start.
#
#   triangular    J = L L', diagonal of L is exp(·)                     every SPD matrix, each once
#   spectral      J = V Λ V', eigenvalues in [m, M], V = V₀ Cayley(K)   condition at most M/m
#   rectangular   J = R'R, R with 2n rows                               every PSD matrix, many R for one J
#   low rank      J = D + B B', D = exp(·), B with r = 2 columns        a smaller model
#
# The loss per sample is -(log det J - tr(J S))/2 with the sample covariance S; its gradients are written out by hand
# (`vault/Design/Square-Root Factors and Gaussian Branches.md` §3). Known optima: S⁻¹ for the full families, S⁻¹ with its
# eigenvalues clipped to [m, M] for the spectral one. For the low-rank one the best of five starts stands in; whether it is the optimum of the family is not known.
#   julia bench/precision_parameters.jl [gradients] [training] [solves]     (standard libraries only; LENTICULUM_SMOKE=true: small)
using LinearAlgebra: BLAS, Diagonal, I, LowerTriangular, Symmetric, UpperTriangular, cholesky, cond, diag, dot, eigen, eigvals, isposdef, logdet, lu, norm, qr, svdvals, tr
using Printf: @printf, @sprintf
using Random: Xoshiro, randn
using Statistics: median

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const LOW, HIGH, RANK = 1e-2, 1e2, 2
sym(X) = (X + X') / 2

# Each family: number of parameters, J(θ), and the pullback of a symmetric dℓ/dJ. V₀ is a constant of the spectral family.
struct Family; name::Symbol; n::Int; V₀::Matrix{Float64}; end
lower(n) = [(i, j) for j in 1:n for i in j:n]
strict(n) = [(i, j) for j in 1:n for i in j+1:n]
count_parameters(f) = (n = f.n; f.name == :triangular ? n * (n + 1) ÷ 2 : f.name == :spectral ? n * (n + 1) ÷ 2 : f.name == :rectangular ? 2n^2 : n * (1 + RANK))

function triangle(θ, n)
    L = zeros(eltype(θ), n, n)
    for (k, (i, j)) in enumerate(lower(n)); L[i, j] = i == j ? exp(θ[k]) : θ[k]; end
    return L
end
function spectrum(θ, f)
    n = f.n; K = zeros(eltype(θ), n, n)
    for (k, (i, j)) in enumerate(strict(n)); K[i, j] = θ[n+k]; K[j, i] = -θ[n+k]; end
    C = (I - K) \ (I + K); σ = 1 ./ (1 .+ exp.(-θ[1:n]))
    return LOW .+ (HIGH - LOW) .* σ, σ, C, K
end
split_low(θ, n) = exp.(θ[1:n]), reshape(θ[n+1:end], n, RANK)

function precision(f, θ)
    n = f.n
    f.name == :triangular && (L = triangle(θ, n); return L * L')
    f.name == :rectangular && (R = reshape(θ, 2n, n); return R' * R)
    f.name == :lowrank && ((d, B) = split_low(θ, n); return Matrix(Diagonal(d)) + B * B')
    λ, _, C, _ = spectrum(θ, f); V = f.V₀ * C
    return sym(V * Diagonal(λ) * V')
end
function pullback(f, θ, G)
    n = f.n
    if f.name == :triangular
        L = triangle(θ, n); H = 2G * L
        return [i == j ? H[i, i] * L[i, i] : H[i, j] for (i, j) in lower(n)]
    elseif f.name == :rectangular
        return vec(2reshape(θ, 2n, n) * G)
    elseif f.name == :lowrank
        d, B = split_low(θ, n); return [diag(G) .* d; vec(2G * B)]
    end
    λ, σ, C, K = spectrum(θ, f); V = f.V₀ * C
    # dC = (I - K)⁻¹ dK (C + I); no division by a gap between eigenvalues
    P = ((I - K)' \ (f.V₀' * (2G * V * Diagonal(λ)))) * (C + I)'
    return [diag(V' * G * V) .* (HIGH - LOW) .* σ .* (1 .- σ); [P[i, j] - P[j, i] for (i, j) in strict(n)]]
end
"Parameters of `J` in the family, where it has them."
function start(name, J)
    n = size(J, 1)
    if name == :triangular
        L = cholesky(Symmetric(J)).L; return Family(name, n, zeros(0, 0)), [i == j ? log(L[i, i]) : L[i, j] for (i, j) in lower(n)]
    elseif name == :spectral
        λ, V = eigen(Symmetric(J)); s = (λ .- LOW) ./ (HIGH - LOW)
        return Family(name, n, V), [log.(s ./ (1 .- s)); zeros(n * (n - 1) ÷ 2)]
    elseif name == :rectangular
        U = Matrix(cholesky(Symmetric(J)).U); Q = Matrix(qr(randn(Xoshiro(1), 2n, n)).Q); return Family(name, n, zeros(0, 0)), vec(Q * U)
    end
    error("give D and B for the low-rank family")
end
start_low(d, B) = Family(:lowrank, length(d), zeros(0, 0)), [log.(d); vec(B)]

function loss(f, θ, S)
    J = precision(f, θ); all(isfinite, J) || return Inf
    F = cholesky(Symmetric(J); check = false); F.info == 0 || return Inf
    return (dot(J, S) - logdet(F)) / 2
end
function loss_gradient(f, θ, S)
    J = precision(f, θ); F = cholesky(Symmetric(J)); return (dot(J, S) - logdet(F)) / 2, pullback(f, θ, sym(S - inv(F)) / 2)
end

"""
L-BFGS (memory 10) with a weak Wolfe line search by bisection. Stops at a gradient below `tol` or without progress. Returns θ, the loss,
the number of losses evaluated (every trial of a line search counts, with or without a gradient; at most `most`), and that number when the loss
first came within `near` of `goal`. When a line search ends without a Wolfe step, its last point with sufficient decrease is taken.
"""
function train(f, θ, S; goal = -Inf, near = 1e-3, tol = 1e-7, most = 3000)
    ℓ, g = loss_gradient(f, θ, S); s, y = Vector{Float64}[], Vector{Float64}[]; calls = 1; reached = ℓ - goal <= near ? 1 : 0
    while calls < most && norm(g) > tol
        q = copy(g); α = zeros(length(s))
        for i in length(s):-1:1; α[i] = dot(s[i], q) / dot(s[i], y[i]); q -= α[i] * y[i]; end
        isempty(s) ? (q ./= max(1, norm(g))) : (q *= dot(s[end], y[end]) / dot(y[end], y[end]))
        for i in eachindex(s); q += (α[i] - dot(y[i], q) / dot(s[i], y[i])) * s[i]; end
        slope = -dot(g, q); slope < 0 || (q = copy(g); slope = -dot(g, g)); t, lo, hi = 1.0, 0.0, Inf; found = false
        θ₂, ℓ₂, g₂ = θ, ℓ, g
        for _ in 1:min(40, most - calls)
            trial = θ - t * q; ℓt = loss(f, trial, S); calls += 1
            if !(ℓt <= ℓ + 1e-4t * slope)
                hi = t
            else
                θ₂ = trial; (ℓ₂, g₂) = loss_gradient(f, θ₂, S); found = true          # kept if later trials fail
                -dot(g₂, q) < 0.9slope ? (lo = t) : break
            end
            t = isfinite(hi) ? (lo + hi) / 2 : 2t
        end
        found && ℓ₂ < ℓ || break
        push!(s, θ₂ - θ); push!(y, g₂ - g); dot(s[end], y[end]) > 0 || (pop!(s); pop!(y)); length(s) > 10 && (popfirst!(s); popfirst!(y))
        θ, ℓ, g = θ₂, ℓ₂, g₂; reached == 0 && ℓ - goal <= near && (reached = calls)
    end
    return θ, ℓ, calls, reached
end

orthogonal(rng, n) = Matrix(qr(randn(rng, n, n)).Q)
function target(kind, rng, n)
    V = orthogonal(rng, n)
    kind == "general" && return sym(V * Diagonal(10.0 .^ (2rand(rng, n) .- 1)) * V')
    kind == "repeated" && return sym(V * Diagonal([i <= n ÷ 2 ? 1.0 : 4.0 for i in 1:n]) * V')
    kind == "low rank" && return Matrix(Diagonal(0.5 .+ 1.5rand(rng, n))) + (B = 1.5randn(rng, n, RANK); B * B')
    return sym(V * Diagonal([1e-4; 10.0 .^ (2rand(rng, n - 1) .- 1)]) * V')        # near rank loss
end
const KINDS = ("general", "repeated", "low rank", "near rank loss")
const NAMES = (:triangular, :spectral, :rectangular, :lowrank)
kl(J, truth) = (tr(truth \ J) - size(J, 1) - logdet(Symmetric(J)) + logdet(Symmetric(truth))) / 2
"The same start for every family: a diagonal plus a small rank-2 part. With `d` constant, J₀ has n - 2 equal eigenvalues."
function starts(rng, n, tied)
    d = tied ? ones(n) : collect(range(0.5, 2, n)); B = 0.3randn(rng, n, RANK); J₀ = Matrix(Diagonal(d)) + B * B'
    return [name == :lowrank ? start_low(d, B) : start(name, J₀) for name in NAMES], J₀
end

function gradients()
    println("1. gradients, n = 6: largest relative error against central differences in 256 bits, and directions of θ that do not move J")
    println("   (low rank: its own J = λmin I + λmax along two directions, so another condition number)")
    println("   at J             condition of J | ", join(rpad.(string.(NAMES), 24)))
    n = 6; rng = Xoshiro(31); S = (X = randn(rng, n, 40); X * X' / 40)
    for (label, λ) in (("spread", collect(range(0.5, 5, n))), ("all equal", fill(2.0, n)), ("small 1e-2·2", [2LOW; ones(n - 1)]), ("small 1e-8", [1e-8; ones(n - 1)]))
        V = orthogonal(rng, n); J = sym(V * Diagonal(λ) * V'); cells = String[]
        for name in NAMES
            name == :spectral && minimum(λ) < LOW && (push!(cells, "outside the family"); continue)
            f, θ = name == :lowrank ? start_low(fill(minimum(λ), n), [sqrt(maximum(λ)) * V[:, 1] sqrt(maximum(λ)) * V[:, 2]]) : start(name, J)
            _, g = loss_gradient(f, θ, S)
            exact = map(eachindex(θ)) do k
                h = big"1e-25"; up = big.(θ); down = big.(θ); up[k] += h; down[k] -= h; (big_loss(f, up, S) - big_loss(f, down, S)) / 2h
            end
            Jac = reduce(hcat, [vec((e = zeros(length(θ)); e[k] = 1e-6; (precision(f, θ + e) - precision(f, θ - e)) / 2e-6)) for k in eachindex(θ)])
            σ = svdvals(Jac); flat = length(θ) - count(>(1e-7 * maximum(σ)), σ)
            err = Float64(norm(g - exact) / norm(exact)); push!(cells, @sprintf("%.0e, %d of %d flat", err, flat, length(θ)))
            maximum(λ) / minimum(λ) < 1e4 && @assert err < 1e-9
        end
        @printf("   %-16s %14.0e | %s\n", label, maximum(λ) / minimum(λ), join(rpad.(cells, 24)))
    end
end
function big_loss(f, θ, S)
    J = precision(f, θ); L = copy(J); n = f.n; ld = zero(eltype(J))
    for k in 1:n
        ld += log(L[k, k])
        for i in k+1:n; L[i, k:n] .-= L[i, k] / L[k, k] .* L[k, k:n]; end
    end
    return (sum(J .* S) - ld) / 2
end

function training(seeds, tied)
    n = SMOKE ? 5 : 12; N = 20n
    println("\n2. training, n = ", n, ", ", N, " samples, medians over ", seeds, " seeds. Loss in nats per sample above the best over all J (S⁻¹).",
        tied ? " Start with n - 2 equal eigenvalues" : " Start with distinct eigenvalues")
    println("   target          family        parameters | loss above best   above best of family | KL from truth   cond J    | evaluations to 1e-3   ms in all")
    for kind in KINDS
        rows = Dict(name => NTuple{7,Float64}[] for name in NAMES)
        for seed in 1:seeds
            rng = Xoshiro(100seed); truth = target(kind, rng, n); X = cholesky(Symmetric(truth)).U \ randn(rng, n, N); S = sym(X * X' / N)
            λ = 1 ./ eigvals(Symmetric(S)); best = (n + sum(log, 1 ./ λ)) / 2
            clipped = clamp.(λ, LOW, HIGH); best_spectral = sum(clipped ./ λ .- log.(clipped)) / 2
            fs, J₀ = starts(rng, n, tied)
            for (name, (f, θ)) in zip(NAMES, fs)
                @assert precision(f, θ) ≈ J₀
                own = name == :spectral ? best_spectral : best
                if name == :lowrank          # no closed form: the best of this start and four others
                    own = minimum(train(f, θ′, S)[2] for θ′ in [[θ]; [randn(Xoshiro(seed + 1000k), length(θ)) for k in 1:4]])
                end
                train(f, θ, S; goal = own); t = @elapsed ((θ̂, ℓ, calls, reached) = train(f, θ, S; goal = own)); Ĵ = precision(f, θ̂)
                @assert ℓ >= own - 1e-8
                push!(rows[name], (ℓ - best, ℓ - own, kl(Ĵ, truth), cond(Ĵ), reached == 0 ? Inf : reached, 1e3t, count_parameters(f)))
            end
        end
        for name in NAMES
            m = [median(getindex.(rows[name], k)) for k in 1:7]; worst = maximum(getindex.(rows[name], 2))
            @printf("   %-15s %-12s %8d   | %10.1e         %8.1e (max %7.1e) | %8.3f      %8.1e | %10.0f           %8.2f\n", kind, name, m[7], m[1], m[2], worst, m[3], m[4], m[5], m[6])
        end
    end
end

"x = J⁻¹b from the parameters, without forming J."
function setup(f, θ)
    n = f.n
    f.name == :triangular && return LowerTriangular(triangle(θ, n))
    f.name == :rectangular && return UpperTriangular(qr(reshape(θ, 2n, n)).R)
    f.name == :spectral && ((λ, _, C, _) = spectrum(θ, f); return (f.V₀ * C, λ))
    d, B = split_low(θ, n); W = B ./ d; return (d, W, cholesky(Symmetric(I + B' * W)))
end
apply(f, F, b) = f.name == :triangular ? F' \ (F \ b) : f.name == :rectangular ? F \ (F' \ b) : f.name == :spectral ? F[1] * ((F[1]' * b) ./ F[2]) : b ./ F[1] - F[2] * (F[3] \ (F[2]' * b))
stored(name, n) = name == :triangular ? n * (n + 1) ÷ 2 : name == :rectangular ? n * (n + 1) ÷ 2 : name == :spectral ? n^2 + n : n * (1 + RANK) + RANK^2

function solves()
    BLAS.set_num_threads(1); best(g) = (g(); minimum(@elapsed(g()) for _ in 1:5))
    println("\n3. solves with J from its parameters: relative error against 256 bits, n = 12, J = δI + BB' with BB' of size 1 (spectral: δ ≥ ", LOW, " only)")
    println("   δ          ", join(rpad.(string.(NAMES), 14)), "J formed, Cholesky")
    n = 12; rng = Xoshiro(8)
    for δ in (1e-1, 1e-4, 1e-8, 1e-12)
        errors = [Float64[] for _ in 1:5]
        for _ in 1:(SMOKE ? 3 : 20)
            d = δ .* (1 .+ rand(rng, n)); B = randn(rng, n, RANK) ./ sqrt(n); J = Matrix(Diagonal(d)) + B * B'; b = randn(rng, n)
            for (k, name) in enumerate(NAMES)
                name == :spectral && δ < LOW && continue
                isposdef(Symmetric(J)) || name == :lowrank || continue        # J is formed only to get the other families' parameters
                f, θ = name == :lowrank ? start_low(d, B) : start(name, J)
                x = apply(f, setup(f, θ), b); r = lu(precision(f, big.(θ))) \ big.(b); push!(errors[k], norm(x - r) / norm(r))
                if name == :lowrank
                    F = cholesky(Symmetric(precision(f, θ)); check = false); push!(errors[5], F.info == 0 ? norm(F \ b - r) / norm(r) : Inf)
                end
            end
        end
        @printf("   %-10.0e %s\n", δ, join([isempty(e) ? rpad("-", 14) : rpad(@sprintf("%.0e", median(e)), 14) for e in errors]))
    end
    println("\n4. microseconds, one BLAS thread, best of five: preparing the factor from the parameters / one solve; numbers needed for solves (the script holds triangles in dense arrays)")
    for n in (SMOKE ? (8, 32) : (8, 64, 256)), name in NAMES
        rng = Xoshiro(n); d = ones(n); B = 0.3randn(rng, n, RANK); f, θ = name == :lowrank ? start_low(d, B) : start(name, Matrix(Diagonal(d)) + B * B'); b = randn(rng, n)
        F = setup(f, θ); prepare = best(() -> setup(f, θ)); one = best(() -> apply(f, F, b))
        @printf("   n = %4d  %-12s %12.1f / %8.2f    %8d numbers, %8d parameters\n", n, name, 1e6prepare, 1e6one, stored(name, n), count_parameters(f))
    end
end

parts = isempty(ARGS) ? ["gradients", "training", "solves"] : ARGS
"gradients" in parts && gradients()
"training" in parts && foreach(tied -> training(SMOKE ? 2 : 10, tied), (true, false))
"solves" in parts && solves()
