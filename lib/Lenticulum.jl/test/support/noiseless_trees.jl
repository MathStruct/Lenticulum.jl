# Random linear-Gaussian trees with small noise, their marginals from a 512-bit joint solve, and the error of a run
# against them (LP-129). For `lp129.jl` and `bench/nearly_noiseless.jl`.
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
    if gaussian
        factor!(t.b, n, GaussianFactor(t.dims[p] => d; noise = T(v), channels = (:a, :b))); push!(t.ps, n => (A = A, b = c))
    else
        factor!(t.b, n, LinearConstraintFactor((a = t.dims[p], b = d), d; noise = T(v))); push!(t.ps, n => (A = (a = -A, b = E), c = c))
    end
    connect!(t.b, n, :a, Symbol(:x, p)); connect!(t.b, n, :b, Symbol(:x, i))
    push!(t.terms, ([p, i], [-A, E], c, Matrix{T}(T(v) * I, d, d)))
end
function sense!(t::NoiselessTree{T}, i, H, y, v) where {T}
    n = Symbol(:s, i); m = length(y)
    factor!(t.b, n, LinearConstraintFactor((x = t.dims[i],), m; noise = T(v))); connect!(t.b, n, :x, Symbol(:x, i))
    push!(t.ps, n => (A = (x = H,), c = y)); push!(t.terms, ([i], [H], y, Matrix{T}(T(v) * I, m, m)))
end
finish(t) = (build(t.b), (; t.ps...))
# The marginals (mean, covariance), from the parameters as they were rounded.
function reference(t::NoiselessTree)
    setprecision(BigFloat, 512) do
        off = cumsum([0; t.dims]); at(i) = off[i]+1:off[i+1]
        J, h = zeros(BigFloat, off[end], off[end]), zeros(BigFloat, off[end])
        for (vs, As, c, Q) in t.terms
            r = reduce(vcat, collect.(at.(vs))); V = big.(reduce(hcat, As)); W = inv(big.(Q))
            J[r, r] += V' * W * V; h[r] += V' * W * big.(c)
        end
        F = cholesky(Symmetric(J)); m = F \ h; C = inv(F)
        return [(m[at(i)], C[at(i), at(i)]) for i in eachindex(t.dims)]
    end
end
# The largest error of a mean, in posterior standard deviations, and of a covariance, relative.
function errors(marginals, ref)
    em = ec = 0.0
    for (b, (m, C)) in zip(values(marginals), ref)
        L = inv(cholesky(Symmetric(C)).L)
        em = max(em, Float64(norm(L * (big.(belief_mean(b)) - m))))
        ec = max(ec, opnorm(Float64.(L * (big.(belief_cov(b)) - C) * L')))
    end
    return em, ec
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
        Inf                                               # a marginal without a mean: every tree here has a proper prior
    end
    return rep.exact, e, rep
end
