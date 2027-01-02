# Random linear-Gaussian trees with small noise, their marginals from a 512-bit joint solve, and the error of a run
# against them (LP-130). For `lp130.jl` and `bench/nearly_noiseless.jl`.
using Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, Random
using LenticulumCore: ExtendedGaussian

# Collects the terms of -log p, `(variables, coefficients, constant, covariance)`, beside the graph.
struct NoiselessTree{T}
    b::GraphBuilder
    dims::Vector{Int}
    ps::Vector{Pair{Symbol,Any}}
    terms::Vector{Any}
end
function noiseless_tree(::Type{T}, dims; prior = 1.0) where {T}
    t = NoiselessTree{T}(GraphBuilder(), dims, Pair{Symbol,Any}[], Any[])
    for (i, d) in enumerate(dims); variable!(t.b, Symbol(:x, i), d); end
    prior === nothing && return t
    d = dims[1]; Σ = Matrix{T}(prior * I, d, d)
    factor!(t.b, :prior, GaussianPrior(:x, zeros(T, d), Σ)); connect!(t.b, :prior, :x, :x1)
    push!(t.ps, :prior => (;)); push!(t.terms, ([1], [Matrix{T}(I, d, d)], zeros(T, d), Σ))
    return t
end
function move!(t::NoiselessTree{T}, p, i, A, c, v; gaussian = false) where {T}
    n = Symbol(:m, i); d = t.dims[i]; E = Matrix{T}(I, d, d)
    if v == 0
        factor!(t.b, n, HardConstraintFactor((a = t.dims[p], b = d), d)); push!(t.ps, n => (A = (a = -A, b = E), c = c))
    elseif gaussian
        factor!(t.b, n, GaussianFactor(t.dims[p] => d; noise = T(v), channels = (:a, :b))); push!(t.ps, n => (A = A, b = c))
    else
        factor!(t.b, n, LinearConstraintFactor((a = t.dims[p], b = d), d; noise = T(v))); push!(t.ps, n => (A = (a = -A, b = E), c = c))
    end
    connect!(t.b, n, :a, Symbol(:x, p)); connect!(t.b, n, :b, Symbol(:x, i))
    push!(t.terms, ([p, i], [-A, E], c, Matrix{T}(T(v) * I, d, d)))
end
function sense!(t::NoiselessTree{T}, i, H, y, v) where {T}
    n = Symbol(:s, i); m = length(y)
    any(p -> p.first === n, t.ps) && (n = Symbol(n, :_, length(t.ps)))
    factor!(t.b, n, v == 0 ? HardConstraintFactor((x = t.dims[i],), m) : LinearConstraintFactor((x = t.dims[i],), m; noise = T(v))); connect!(t.b, n, :x, Symbol(:x, i))
    push!(t.ps, n => (A = (x = H,), c = y)); push!(t.terms, ([i], [H], y, Matrix{T}(T(v) * I, m, m)))
end
finish(t) = (build(t.b), (; t.ps...))
# The marginals (mean, covariance), from the parameters as they were rounded. An exact relation (`v` = 0) has the noise 1e-60 here.
function reference(t::NoiselessTree)
    setprecision(BigFloat, 512) do
        off = cumsum([0; t.dims]); at(i) = off[i]+1:off[i+1]
        J, h = zeros(BigFloat, off[end], off[end]), zeros(BigFloat, off[end])
        for (vs, As, c, Q) in t.terms
            r = reduce(vcat, collect.(at.(vs))); V = big.(reduce(hcat, As)); W = iszero(Q) ? Matrix(big"1e60" * I, size(Q)...) : inv(big.(Q))
            J[r, r] += V' * W * V; h[r] += V' * W * big.(c)
        end
        F = cholesky(Symmetric(J)); m = F \ h; C = inv(F)
        return [(m[at(i)], C[at(i), at(i)]) for i in eachindex(t.dims)]
    end
end
# The largest error of a mean, in posterior standard deviations, and of a covariance, relative. Along an exact
# direction there is no standard deviation: there the mean counts as off by 0.01 when it is by 10⁶ eps of the values.
function errors(marginals, ref)
    em = ec = 0.0
    for (b, (m, C)) in zip(values(marginals), ref)
        Δm, ΔC = big.(belief_mean(b)) - m, big.(belief_cov(b)) - C
        H, U = exact_directions(C)
        size(H, 2) > 0 && (em = max(em, Float64(0.01 * norm(H' * Δm) / (1e6 * eps(eltype(belief_mean(b))) * (1 + norm(m))))))
        size(U, 2) == 0 && continue
        L = inv(cholesky(Symmetric(U' * C * U)).L) * U'
        em = max(em, Float64(norm(L * Δm)))
        ec = max(ec, opnorm(Float64.(L * ΔC * L')))
    end
    return em, ec
end
# The directions of variance below 1e-40, and the others.
function exact_directions(C)
    n = size(C, 1); Q = Matrix{BigFloat}(I, n, n)
    minimum(abs2, diag(cholesky(Symmetric(C)).L)) < 1e-40 || return Q[:, 1:0], Q
    P = inv(C)
    for _ in 1:12; Q = Matrix(qr(P * Q).Q); end            # orthogonal iteration; the two groups are far apart
    exact = [q' * C * q < 1e-40 for q in eachcol(Q)]
    return Q[:, exact], Q[:, .!exact]
end
tree_run(g, ps, sched = tree_schedule(g)) = infer!(g, sched, ps, map(_ -> (;), ps))

# Position and velocity, a position sensor on every variable; data from the model.
function motion_chain(::Type{T}, rng, N, v) where {T}
    t = noiseless_tree(T, fill(2, N)); A, H = T[1 1; 0 1], T[1 0]; x = randn(rng, 2)
    for k in 1:N
        k == 1 || (x = A * x + sqrt(v) * randn(rng, 2); move!(t, k - 1, k, A, zeros(T, 2), v))
        sense!(t, k, H, T[x[1] + sqrt(v) * randn(rng)], v)
    end
    return t
end
# A random tree: random dimensions, coefficients and factor types, a sensor with probability `sensors`.
function random_tree(::Type{T}, rng, n, v; sensors) where {T}
    d = rand(rng, 1:3, n); t = noiseless_tree(T, d); x = [randn(rng, d[1])]
    for i in 2:n
        p = rand(rng, 1:i-1); A, c = T.(randn(rng, d[i], d[p])), T.(randn(rng, d[i]))
        push!(x, A * x[p] + c + sqrt(v) * randn(rng, d[i])); move!(t, p, i, A, c, v; gaussian = rand(rng, Bool))
    end
    for i in 1:n
        rand(rng) < sensors || continue
        m = rand(rng, 1:d[i]); H = T.(randn(rng, m, d[i])); sense!(t, i, H, T.(H * x[i] + sqrt(v) * randn(rng, m)), v)
    end
    return t
end

# The same with a scale of its own for every relation: noise between 10^lo and 1, coefficients and offsets of
# size 0.01, 1 or 100, a prior variance between 1e-3 and 1e4.
function mixed_tree(::Type{T}, rng, n, lo) where {T}
    noise() = 10.0^(lo * rand(rng)); scale() = 10.0^rand(rng, (-2, 0, 0, 0, 2))
    d = rand(rng, 1:3, n); t = noiseless_tree(T, d; prior = 10.0^rand(rng, -3:4)); x = [randn(rng, d[1])]
    for i in 2:n
        p = rand(rng, 1:i-1); A, c, v = T.(scale() * randn(rng, d[i], d[p])), T.(scale() * randn(rng, d[i])), noise()
        push!(x, A * x[p] + c + sqrt(v) * randn(rng, d[i])); move!(t, p, i, A, c, v; gaussian = rand(rng, Bool))
    end
    for i in 1:n
        rand(rng) < 0.5 || continue
        v, m = noise(), rand(rng, 1:d[i]); H = T.(scale() * randn(rng, m, d[i])); sense!(t, i, H, T.(H * x[i] + sqrt(v) * randn(rng, m)), v)
    end
    return t
end
# Without a prior, every variable with a direction that its relations see only by `δ`, up to `decades` orders of magnitude small: every
# marginal is proper, and in floating point some come out flat. With `δ` = 0 that direction is the last coordinate and stays flat in truth.
function blind_tree(::Type{T}, rng, n; decades) where {T}
    d = rand(rng, 2:3, n); t = noiseless_tree(T, d; prior = nothing)
    δ() = decades == 0 ? 0.0 : 10.0^(-decades * rand(rng))
    O = [decades == 0 ? Matrix(1.0I, k, k) : Matrix(qr(randn(rng, k, k)).Q) for k in d]
    blind(m, k) = hcat(randn(rng, m, k - 1), δ() * randn(rng, m))
    for i in 2:n
        p = rand(rng, 1:i-1); A = randn(rng, d[i], d[p]); A[1:end-1, end] .= δ() .* randn(rng, d[i] - 1)
        move!(t, p, i, T.(O[i] * A * O[p]'), T.(randn(rng, d[i])), 10.0^-rand(rng, 0:2); gaussian = rand(rng, Bool))
    end
    for i in 1:n, _ in 1:(i == 1 ? 2 : rand(rng, 0:2))
        m = i == 1 ? d[i] : rand(rng, 1:d[i]); sense!(t, i, T.(blind(m, d[i]) * O[i]'), T.(randn(rng, m)), 10.0^-rand(rng, 0:2))
    end
    return t
end
# A random tree with a third of its relations exact.
function hard_tree(::Type{T}, rng, n, v) where {T}
    d = rand(rng, 1:3, n); t = noiseless_tree(T, d); x = [randn(rng, d[1])]; noise(k) = k < 1 / 3 ? 0.0 : v
    for i in 2:n
        p = rand(rng, 1:i-1); A, c, w = T.(randn(rng, d[i], d[p])), T.(randn(rng, d[i])), noise(rand(rng))
        push!(x, A * x[p] + c + sqrt(w) * randn(rng, d[i])); move!(t, p, i, A, c, w)
    end
    for i in 1:n
        rand(rng) < 0.3 || continue
        w = noise(rand(rng)); H = T.(randn(rng, 1, d[i])); sense!(t, i, H, T.(H * x[i] + sqrt(w) * randn(rng, 1)), w)
    end
    return t
end
# `(exact, largest error, report)` of a quiet run, or `nothing` where a relation is singular after rounding.
function outcome(t, sched = tree_schedule)
    g, ps = finish(t)
    m, rep = try
        Base.CoreLogging.with_logger(() -> tree_run(g, ps, sched(g))[1:2], Base.CoreLogging.NullLogger())
    catch err
        err isa ArgumentError || rethrow()
        return nothing
    end
    e = try
        maximum(errors(m, reference(t)))
    catch err
        err isa ArgumentError || rethrow()
        Inf                                               # a marginal without a mean, where the reference has one
    end
    return rep.exact, e, rep
end
# `hard_tree` with sparse coefficients, many of them exact zeros and ones, and noise of any scale from 10^lo to 1: covariances
# with uncoupled coordinates, where a difference that should be zero may be left alone as rounding (Q71).
function sparse_tree(::Type{T}, rng, n, lo) where {T}
    d = rand(rng, 2:3, n); t = noiseless_tree(T, d); x = [randn(rng, d[1])]
    noise() = rand(rng) < 1 / 3 ? 0.0 : 10.0^(lo * rand(rng)); coefficients(m, k) = T.(rand(rng, (0, 0, 0, 1, -1, 0.3), m, k))
    for i in 2:n
        p = rand(rng, 1:i-1); A, c, w = coefficients(d[i], d[p]), T.(randn(rng, d[i])), noise()
        push!(x, A * x[p] + c + sqrt(w) * randn(rng, d[i])); move!(t, p, i, A, c, w)
    end
    for i in 1:n
        rand(rng) < 0.3 || continue
        w = noise(); H = coefficients(1, d[i]); iszero(H) && continue; sense!(t, i, H, T.(H * x[i] + sqrt(w) * randn(rng, 1)), w)
    end
    return t
end
# The free energy of a tree without exact relations, which is minus its log evidence, from the parameters as they were rounded.
function reference_free_energy(t::NoiselessTree)
    setprecision(BigFloat, 512) do
        off = cumsum([0; t.dims]); at(i) = off[i]+1:off[i+1]; n = off[end]
        J, h, F = zeros(BigFloat, n, n), zeros(BigFloat, n), big(0.0)
        for (vs, As, c, Q) in t.terms
            r = reduce(vcat, collect.(at.(vs))); V = big.(reduce(hcat, As)); W = inv(big.(Q)); b = big.(c)
            J[r, r] += V' * W * V; h[r] += V' * W * b; F += (b' * W * b + logdet(big.(Q)) + length(b) * log(2big(π))) / 2
        end
        C = cholesky(Symmetric(J)); return Float64(F + (logdet(C) - h' * (C \ h) - n * log(2big(π))) / 2)
    end
end
# `(exact, error of the free energy in nats, scale)` of a quiet run, or `nothing` where it is refused. The scale is what an
# error is measured against: 1, or a tenth of the free energy where that is larger.
function evidence_outcome(t, sched = tree_schedule)
    g, ps = finish(t); st = map(_ -> (;), ps)
    try
        Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            _, rep, _, s = infer!(g, sched(g), ps, st); F = reference_free_energy(t)
            return rep.exact, Float64(abs(first(scalar_free_energy(s, g, ps, st)) - F)), max(1, abs(F) / 10)
        end
    catch err
        err isa ArgumentError || rethrow()
        return nothing
    end
end
# A chain of `GaussianFactor`s with motion noise `q` and a position sensor of noise `r` through an observed variable.
function sensor_chain(::Type{T}, rng, N, q, r) where {T}
    t = noiseless_tree(T, fill(2, N)); A, H = T[1 1; 0 1], T[1 0]; x = randn(rng, 2); Q = Matrix(Diagonal(T[0.05q, 0.02q]))
    for k in 1:N
        if k > 1
            x = A * x + sqrt.(diag(Q)) .* randn(rng, 2); f = Symbol(:f, k)
            factor!(t.b, f, GaussianFactor(2 => 2; noise = Q, channels = (:a, :b))); push!(t.ps, f => (A = A, b = zeros(T, 2)))
            connect!(t.b, f, :a, Symbol(:x, k - 1)); connect!(t.b, f, :b, Symbol(:x, k))
            push!(t.terms, ([k - 1, k], [-A, Matrix{T}(I, 2, 2)], zeros(T, 2), Q))
        end
        y = T[x[1] + sqrt(r) * randn(rng)]; h, d, v = Symbol(:h, k), Symbol(:d, k), Symbol(:y, k); R = fill(T(r), 1, 1)
        variable!(t.b, v, 1); factor!(t.b, h, GaussianFactor(2 => 1; noise = R, channels = (:a, :b))); push!(t.ps, h => (A = H, b = zeros(T, 1)))
        connect!(t.b, h, :a, Symbol(:x, k)); connect!(t.b, h, :b, v)
        factor!(t.b, d, DataFactor(:v, y)); connect!(t.b, d, :v, v; direction = Emitting()); push!(t.ps, d => (;))
        push!(t.terms, ([k], [H], y, R))
    end
    return t
end
