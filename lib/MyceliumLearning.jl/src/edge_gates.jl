# ---------------------------------------------------------------------------
# A gate per candidate edge (S4): spike-and-slab inference after one Gaussian inference.
#
# Candidate weights θ are a variable of the graph with a Gaussian prior (the slab), independent between
# blocks (the edges). Closing the gates of the blocks O means θ_O = 0. The evidence of that model over the evidence
# of the full one is a ratio of densities of the full model at zero,
#     p(D | O closed) / p(D | all open) = p(θ_O = 0 | D) / p(θ_O = 0),
# so the one marginal of θ gives the posterior over all 2^E sets of open gates.
#
# See `edge_gates.md`.
# ---------------------------------------------------------------------------

"""
    EdgeGates

The posterior over the gates of candidate edges ([`edge_gates`](@ref)):

- `probability`: per edge, the posterior probability that it is there.
- `patterns`, `weights`: sets of open gates (`BitVector`s), the most probable first, and their probabilities. With `exact = false` those that the sampler visited,
  with their share of the visits.
- `mean`, `cov`: of the weights, averaged over the sets.
- `shift`: add it to the free energy of the graph (all gates open) to get ``-\\log p(D)`` with the gates summed out; an upper bound if not `exact`.
- `exact`: whether all sets were enumerated.
"""
struct EdgeGates{T<:AbstractFloat}
    probability::Vector{T}
    patterns::Vector{BitVector}
    weights::Vector{T}
    mean::Vector{T}
    cov::Matrix{T}
    shift::T
    exact::Bool
end
Base.show(io::IO, e::EdgeGates) = print(io, "EdgeGates(", round.(e.probability; digits = 3), ", ", length(e.patterns), " sets, ", e.exact ? "exact" : "sampled", ")")

"""
    edge_gates(store, g, ps, st; weights, prior, blocks, kw...) -> EdgeGates
    edge_gates(m, S, μ, P; blocks, probability = 1/2, maxexact = 16, sweeps = 2000, rng = Xoshiro(0)) -> EdgeGates

Whether each candidate edge exists, separately from how large it is: a spike-and-slab prior ``\\theta_e = g_e w_e`` with
``g_e \\in \\{0, 1\\}`` and a Gaussian slab ``w_e``. The gates need no inference of their own: run it with **all edges open**, the weights being a
variable with a Gaussian prior, and call this on the result.

`weights` names the variable, or `(cluster, variable)` inside a cluster node; `prior` the node that holds the slab (a
`GaussianPrior` or `PriorFactor`; `(cluster, key)` inside a cluster). `blocks` lists the coordinates of each edge; coordinates in no block are always present.
The second form takes the posterior mean and covariance and the prior's.

`probability` is the prior probability of an edge, one number or one per edge. Up to `maxexact` edges all sets of open gates are enumerated; above, a
Gibbs sampler visits `sweeps` sweeps, starting from all open. Several edges that explain the same data share the probability, which a decision per edge hides: look at
`patterns`.

Exact when the marginal of the weights is: a tree of linear-Gaussian factors, with any other latent variables. The parameters
of the graph (the noise) stay as given. [`fit_edge_gates`](@ref) learns `probability` and the size of the slab; [`gated_marginals`](@ref) gives the other variables. The slab's blocks must be
independent.
"""
function edge_gates(m::AbstractVector, S::AbstractMatrix, μ::AbstractVector, P::AbstractMatrix; blocks, probability = 1 // 2,
                    maxexact::Int = 16, sweeps::Int = 2000, rng::AbstractRNG = Random.Xoshiro(0))
    T = float(promote_type(eltype(m), eltype(S), eltype(μ), eltype(P)))
    n = length(m)
    size(S) == size(P) == (n, n) && length(μ) == n || throw(DimensionMismatch("edge_gates: posterior and prior differ in size"))
    B = [collect(Int, b) for b in blocks]
    E = length(B)
    E > 0 || throw(ArgumentError("edge_gates: no edges"))
    all(!isempty, B) && allunique(reduce(vcat, B)) && all(i -> 1 <= i <= n, reduce(vcat, B)) ||
        throw(ArgumentError("edge_gates: the blocks must be disjoint, not empty, and within 1:$n"))
    π = probability isa Number ? fill(T(probability), E) : collect(T, probability)
    length(π) == E && all(p -> 0 < p < 1, π) || throw(ArgumentError("edge_gates: give one prior probability in (0, 1), or one per edge"))
    W, bits = _gate_precision(T, m, S, μ, P, reduce(vcat, B))
    tolerance = sqrt(eps(T))                                    # in the caller's precision, which `bits` can exceed
    compute() = _edge_gates(W, m, S, μ, P, B, π, maxexact, sweeps, rng, tolerance)
    e = W === BigFloat && bits > precision(BigFloat) ? setprecision(compute, BigFloat, bits) : compute()
    return EdgeGates{T}(_as(T, e.probability), e.patterns, _as(T, e.weights), _as(T, e.mean), _as(T, e.cov), only(_as(T, [e.shift])), e.exact)
end

# in the caller's type, and for BigFloat in the caller's precision
_as(::Type{T}, x) where {T} = T.(x)
_as(::Type{BigFloat}, x) = BigFloat.(x; precision = precision(BigFloat))

# The precision of the computation: Float64 at least, and BigFloat where the quadratic forms mᵀS⁻¹m, μᵀP⁻¹μ and μᵀS⁻¹μ (`_log_at_zero`) are so large that rounding them would move the
# log odds by more than 1e-9. They may cancel, so that no order of the operations helps (LP-124, 70). The bits are those of the forms and 200 more, or 64 more than the caller's BigFloat has. The forms can be too large for Float64
# themselves, so there they are computed in BigFloat, whose exponents have no such limit (LP-134, 6 and 7).
_gate_precision(::Type{T}, m, S, μ, P, O) where {T} = T, 0
function _gate_precision(::Type{T}, m, S, μ, P, O) where {T<:Union{Float16,Float32,Float64,BigFloat}}
    T === BigFloat || eps(Float64) * _form_size(Float64, m, S, μ, P, O) < 1e-9 && return Float64, 0
    size = _form_size(BigFloat, m, S, μ, P, O)
    bits = T === BigFloat ? precision(BigFloat) + 64 : 200
    return BigFloat, isfinite(size) && size > 1 ? bits + exponent(size) : bits      # a matrix that is not positive definite is refused later
end
function _form_size(::Type{W}, m, S, μ, P, O) where {W}
    form(x, M) = (C = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(W.(M[O, O])); check = false); LinearAlgebra.issuccess(C) ? sum(abs2, C.L \ W.(x[O])) : W(Inf))
    return form(m, S) + form(μ, P) + form(μ, S)
end

function _edge_gates(::Type{T}, m, S, μ, P, B, π, maxexact, sweeps, rng, tolerance) where {T}
    m, S, μ, P, π = T.(m), Matrix{T}(S), T.(μ), Matrix{T}(P), T.(π); n, E = length(m), length(B)
    sd = sqrt.(LinearAlgebra.diag(P))                           # correlations: the coordinates may have different units
    for b in B
        rest = setdiff(1:n, b)
        all(abs(P[i, j]) <= tolerance * sd[i] * sd[j] for i in b, j in rest) || throw(ArgumentError(
            "edge_gates: the prior correlates the weights of one edge with others; the slabs must be independent"))
    end
    # What closing a gate adds to the log weight of a set by itself; the rest, log N(θ_O = 0 | D) − log N(θ_O = 0) without the determinants of P, comes from the
    # posterior and the prior together. Their difference is formed from m − μ and P − S: each alone is of the size of μ²/P, and 0.5 becomes 0.58 at μ = 10⁸ (LP-124, 64).
    F = [LinearAlgebra.cholesky(LinearAlgebra.Symmetric(P[b, b])) for b in B]
    closed = [log1p(-π[e]) - log(π[e]) + LinearAlgebra.logdet(F[e]) / 2 for e in 1:E]
    w = zero(μ)                                                 # P⁻¹μ, block by block
    for (b, C) in zip(B, F)
        w[b] .= C \ μ[b]
    end
    data = (; d = m .- μ, μ, w, P)
    open_ = sum(log, π)
    return E <= maxexact ? _exact_gates(m, S, B, closed, open_, data) : _sampled_gates(m, S, B, closed, open_, sweeps, rng, data)
end

# log N(0 | m, S) − log N(0 | μ, P) on the coordinates O without the determinant of P. With d = m − μ and w = P⁻¹μ the quadratic forms differ by
# mᵀS⁻¹m − μᵀP⁻¹μ = dᵀS⁻¹d + 2dᵀS⁻¹μ + μᵀS⁻¹(P − S)w.
function _log_at_zero(S, O, (; d, μ, w, P))
    C = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(S[O, O])); x, y = C.L \ d[O], C.L \ μ[O]
    z = C.L \ ((P[O, O] .- S[O, O]) * w[O])
    return -(LinearAlgebra.dot(x, x) + 2LinearAlgebra.dot(x, y) + LinearAlgebra.dot(y, z)) / 2 - LinearAlgebra.logdet(C) / 2
end

# All sets, depth first: `L` is the factor of S on the closed coordinates O so far, and the columns of `Z` are L⁻¹ times d, μ and (P − S)w there (`_log_at_zero`).
# Closing one more gate extends both by a block; the third right-hand side changes on O too, by −S[O, b]w_b. `l` leaves out the quadratic form.
function _exact_gates(m::Vector{T}, S, B, closed, open_, (; d, μ, w, P)) where {T}
    E = length(B)
    patterns, logs = BitVector[], T[]
    on = trues(E)
    function visit(e, O, L, Z, l)
        if e > E
            x, y, z = eachcol(Z)
            push!(patterns, copy(on)); push!(logs, l - (LinearAlgebra.dot(x, x) + 2LinearAlgebra.dot(x, y) + LinearAlgebra.dot(y, z)) / 2)
            return
        end
        visit(e + 1, O, L, Z, l)
        b = B[e]
        c = L \ S[O, b]
        C = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(S[b, b] - c' * c)).L
        Z = copy(Z); Z[:, 3] .-= c * w[b]
        R = hcat(d[b], μ[b], (P[b, b] .- S[b, b]) * w[b] .- S[b, O] * w[O])
        Y = C \ (R .- c' * Z)
        k = length(O); K = zeros(T, k + length(b), k + length(b))
        K[1:k, 1:k] .= L; K[(k + 1):end, 1:k] .= c'; K[(k + 1):end, (k + 1):end] .= C
        on[e] = false
        visit(e + 1, [O; b], LinearAlgebra.LowerTriangular(K), [Z; Y], l + closed[e] - sum(log, LinearAlgebra.diag(C)))
        on[e] = true
        return
    end
    visit(1, Int[], LinearAlgebra.LowerTriangular(zeros(T, 0, 0)), zeros(T, 0, 3), open_)
    top = maximum(logs); q = exp.(logs .- top); total = sum(q); q ./= total
    p = T[sum(q[i] for i in eachindex(q) if patterns[i][e]; init = zero(T)) for e in 1:E]
    order = sortperm(q; rev = true)
    return _gates(m, S, B, p, patterns[order], q[order], -(top + log(total)), true)
end

function _sampled_gates(m::Vector{T}, S, B, closed, open_, sweeps, rng, data) where {T}
    sweeps >= 1 || throw(ArgumentError("edge_gates needs at least one sweep of the sampler"))
    E = length(B)
    seen = Dict{BitVector,T}()                                  # log joint of each set evaluated
    function logjoint(on)
        return get!(seen, copy(on)) do
            O = reduce(vcat, (B[e] for e in 1:E if !on[e]); init = Int[])
            open_ + sum(closed[e] for e in 1:E if !on[e]; init = zero(T)) + (isempty(O) ? zero(T) : _log_at_zero(S, O, data))
        end
    end
    on = trues(E); p = zeros(T, E); visits = Dict{BitVector,Int}()
    burn = sweeps ÷ 5
    for t in 1:(burn + sweeps)
        for e in 1:E
            on[e] = true; a = logjoint(on)
            on[e] = false; b = logjoint(on)
            q = 1 / (1 + exp(b - a))
            t > burn && (p[e] += q / sweeps)
            on[e] = rand(rng) < q
        end
        t > burn && (visits[copy(on)] = get(visits, on, 0) + 1)
    end
    patterns = collect(keys(visits)); w = T[visits[k] / sweeps for k in patterns]
    order = sortperm(w; rev = true)
    logs = collect(values(seen)); top = maximum(logs)
    return _gates(m, S, B, p, patterns[order], w[order], -(top + log(sum(x -> exp(x - top), logs))), false)
end

# the moments of the weights over the sets: the posterior conditioned on zeros where a gate is closed
function _gates(m::Vector{T}, S, B, p, patterns, w, shift, exact) where {T}
    each = [(q, _given_zeros(m, S, B, on)...) for (on, q) in zip(patterns, w) if q > 0]
    # The means as steps from m: from those of the likeliest set, and about their mean. No difference of large second moments (LP-124, 11 and 12), nothing for a
    # coordinate that no gate moves (62), and no step lost beside a large m (71)
    ref = each[1][2]; A, C, total = zero(m), zero(S), sum(first, each)
    for (q, step, _) in each
        A .+= (q / total) .* (step .- ref)
    end
    for (q, step, So) in each
        δ = (step .- ref) .- A
        C .+= (q / total) .* (So .+ δ .* δ')
    end
    M = (m .+ ref) .+ A
    return EdgeGates{T}(p, patterns, w, M, (C .+ C') ./ 2, shift, exact)
end

# given zeros where a gate of the set is closed: the mean minus m, and the covariance
function _given_zeros(m, S, B, on)
    O = reduce(vcat, (B[e] for e in eachindex(B) if !on[e]); init = Int[])
    isempty(O) && return zero(m), S
    R = setdiff(eachindex(m), O); step, So = zero(m), zero(S)
    G = S[R, O] / LinearAlgebra.cholesky(LinearAlgebra.Symmetric(S[O, O]))
    step[R] .= .-(G * m[O]); step[O] .= .-m[O]; So[R, R] .= S[R, R] .- G * S[O, R]
    return step, So
end

function edge_gates(s::AbstractMessageStore, g::FactorGraph, @nospecialize(ps), @nospecialize(st); weights, prior, blocks, kw...)
    return edge_gates(_weight_moments(s, g, ps, st, weights, prior)...; blocks, kw...)
end
# the posterior and the prior moments of the weights, on the host
function _weight_moments(s, g, @nospecialize(ps), @nospecialize(st), weights, prior)
    b = if weights isa Symbol
        haskey(g.variable_index, weights) || throw(ArgumentError("edge_gates: no variable :$weights"))
        marginal(s, g, g.variable_index[weights])
    else
        Mycelium.cluster_marginal(s, g, weights[1], weights[2], ps, st)
    end
    b isa Union{GaussianBelief,LenticulumCore.ExtendedGaussian} || throw(ArgumentError(
        "edge_gates: the belief of $weights is a $(nameof(typeof(b))); the weights need a Gaussian marginal"))
    node = prior isa Symbol ? prior : prior[1]
    haskey(g.factor_index, node) || throw(ArgumentError("edge_gates: no factor :$node"))
    fn = factornode(g, node)
    f, psf = fn.factor, _subtree(ps, fn.params)
    if !(prior isa Symbol)
        f isa ClusterFactor || throw(ArgumentError("edge_gates: :$node is not a cluster node"))
        i = findfirst(==(prior[2]), f.keys)
        i === nothing && throw(ArgumentError("edge_gates: cluster :$node has no factor with the key :$(prior[2])"))
        f, psf = f.factors[i], _subtree(psf, prior[2])
    end
    F = Adapt.adapt(Array, cluster_form(f, psf))
    length(F.A) == 1 && only(F.A) == LinearAlgebra.I && size(F.C, 2) == 1 && ndims(F.Q) == 2 || throw(ArgumentError(
        "edge_gates: :$node is not a Gaussian prior of the weights"))
    return (_host(LenticulumCore.belief_mean(b)), _host(LenticulumCore.belief_cov(b)), F.C[:, 1], F.Q)
end

"""
    GateFit

What [`fit_edge_gates`](@ref) learned: `gates` (an [`EdgeGates`](@ref); its `shift` still counts from the free energy of the graph as it was given), `probability`, the prior
probability of an edge, `scale`, the factor by which the covariance of the slab grew, `trace`, the objective ``F`` after every step, and `converged`: the last step changed the objective by at most `tol * max(1, abs(F))`.
If rounding makes a step raise it, the fit ends at the step before. `converged` is then true if the rise is within that bound, for which `tol` counts as at most `sqrt(eps(Float64))`.
"""
struct GateFit{T<:AbstractFloat}
    gates::EdgeGates{T}
    probability::T
    scale::T
    trace::Vector{T}
    converged::Bool
end
Base.show(io::IO, f::GateFit) = print(io, "GateFit(probability ", round(f.probability; digits = 3), ", scale ", round(f.scale; sigdigits = 3), ", ", f.gates, f.converged ? ")" : ", not converged)")

"""
    fit_edge_gates(store, g, ps, st; weights, prior, blocks, kw...) -> GateFit
    fit_edge_gates(m, S, μ, P; blocks, probability = 1/2, learn = (:probability, :scale), counts = (1, 1), iters = 1000, tol, maxexact = 16) -> GateFit

[`edge_gates`](@ref) with the prior probability of an edge and the size of the slab learned from the data: EM on ``-\\log p(D)`` with the gates and the
weights summed out. One probability and one scale are shared by all edges; the scale multiplies the slab's covariance on the edges in `blocks` and leaves its mean
and the coordinates in no block alone. It takes the one inference with all gates open: no step runs another.

`learn` may name one of the two. `counts = (a, b)` is a Beta prior of the probability, `(1, 1)` none: with few edges the
data hardly determine it, and `(2, 2)` keeps it off 0 and 1. EM finds a local optimum; it starts at `probability` and scale 1. At most `maxexact` edges, since every set is enumerated.
"""
function fit_edge_gates(m::AbstractVector, S::AbstractMatrix, μ::AbstractVector, P::AbstractMatrix; blocks, probability::Real = 1 // 2, learn = (:probability, :scale),
                        counts = (1, 1), iters::Int = 1000, tol::Real = 1e-3 * sqrt(eps(float(promote_type(eltype(m), eltype(S))))), maxexact::Int = 16)
    R = float(promote_type(eltype(m), eltype(S), eltype(μ), eltype(P))); T = Float64      # one small problem on the host
    names = learn isa Symbol ? (learn,) : Tuple(learn)
    !isempty(names) && all(in((:probability, :scale)), names) || throw(ArgumentError("fit_edge_gates: learn :probability, :scale or both; got $learn"))
    a, b = T.(counts); a >= 1 && b >= 1 || throw(ArgumentError("fit_edge_gates: counts are at least 1; got $counts"))
    iters >= 1 || throw(ArgumentError("fit_edge_gates needs at least one step"))
    B = [collect(Int, x) for x in blocks]; E = length(B)
    E <= maxexact || throw(ArgumentError("fit_edge_gates enumerates the sets of open gates: $E edges are more than maxexact = $maxexact"))
    m, S, μ, P = T.(m), Matrix{T}(S), T.(μ), Matrix{T}(P)
    π, s = T(probability), one(T)
    gates(π, s) = (r = _rescale_slab(m, S, μ, P, B, s); (edge_gates(r.m, r.S, μ, r.P; blocks = B, probability = π, maxexact), r.shift, r))
    e, shift, at = gates(π, s)                                        # checks the blocks too
    W = [inv(LinearAlgebra.cholesky(LinearAlgebra.Symmetric(P[x, x]))) for x in B]
    objective(e, shift, π) = e.shift + shift - (a - 1) * log(π) - (b - 1) * log1p(-π)
    trace = T[objective(e, shift, π)]; converged = false
    low, high = min(sqrt(eps(T)), π), max(1 - sqrt(eps(T)), π)          # with the start inside: a bound above it would raise the objective (LP-124, 63)
    for _ in 1:iters
        before = (π, s, e, shift)
        open_ = sum(e.probability)
        :probability in names && (π = clamp((open_ + a - 1) / (E + a + b - 2), low, high))
        if :scale in names
            # Σₑ E[(θₑ - μₑ)ᵀ Pₑ⁻¹ (θₑ - μₑ); gate open], from the differences themselves (LP-124, 11)
            q = sum((on, w) for (on, w) in zip(e.patterns, e.weights) if w > 0) do (on, w)
                step, So = _given_zeros(at.m, at.S, B, on)
                w * sum(1:E) do k
                    on[k] || return zero(T)
                    x = B[k]; δ = (at.m[x] .- μ[x]) .+ step[x]
                    LinearAlgebra.dot(W[k], So[x, x]) + LinearAlgebra.dot(δ, W[k], δ)
                end
            end
            s = clamp(q / sum(e.probability[k] * length(B[k]) for k in 1:E), T(1e-12), T(1e12))
        end
        e, shift, at = gates(π, s)
        F = objective(e, shift, π); change = trace[end] - F; size_ = max(1, abs(F))
        if !(change >= 0)                                       # EM cannot raise the objective, so this is rounding: the step before it stands
            π, s, e, shift = before
            converged = change >= -min(tol, sqrt(eps(T))) * size_       # a rise below the tolerance: there was no more to gain
            break
        end
        push!(trace, F)
        converged = change <= tol * size_
        converged && break
    end
    g = EdgeGates{R}(e.probability, e.patterns, e.weights, e.mean, e.cov, e.shift + shift, e.exact)
    return GateFit{R}(g, π, s, trace, converged)
end
function fit_edge_gates(s::AbstractMessageStore, g::FactorGraph, @nospecialize(ps), @nospecialize(st); weights, prior, blocks, kw...)
    return fit_edge_gates(_weight_moments(s, g, ps, st, weights, prior)...; blocks, kw...)
end

# The posterior under the slab covariance scaled by `s` on the blocks, and -log of the ratio of the evidences. With the change
# of the prior precision D = (1/s - 1) P⁻¹ (zero off the blocks), S' = S (I + D S)⁻¹: no difference of precisions is formed.
function _rescale_slab(m::Vector{T}, S, μ, P, B, s) where {T}
    s == 1 && return (; m, S, P, shift = zero(T))
    D, Q, n = zero(P), copy(P), 0
    for x in B
        D[x, x] .= (1 / s - 1) .* inv(LinearAlgebra.cholesky(LinearAlgebra.Symmetric(P[x, x])))
        Q[x, x] .*= s; n += length(x)
    end
    A = LinearAlgebra.lu(LinearAlgebra.I + S * D)
    d = m .- μ; v = A \ d; S2 = A \ S
    shift = (LinearAlgebra.logabsdet(A)[1] + n * log(s) + LinearAlgebra.dot(d, D, v)) / 2
    return (; m = μ .+ v, S = (S2 .+ S2') ./ 2, P = Q, shift)
end

"""
    gated_marginals(gates, store, g, ps, st; weights, prior, variables, schedule = tree_schedule(g)) -> Dict

The mean and covariance of other `variables` with the gates averaged out, as `GaussianBelief`s by name; `gates` comes from [`edge_gates`](@ref) or
[`fit_edge_gates`](@ref) with the same `store`, `weights` and `prior`. The true marginal is a mixture over the sets of open gates; these are its first two moments.

Given the weights, a variable does not depend on the gates, and in a linear-Gaussian graph its mean is affine in them. The matrix of that
map comes from one inference per weight, plus one, with the weights pinned. `weights` must be a variable of the graph, not of a cluster.
"""
function gated_marginals(e::EdgeGates, s::AbstractMessageStore, g::FactorGraph, @nospecialize(ps), @nospecialize(st); weights::Symbol, prior, variables, schedule = Mycelium.tree_schedule(g))
    m, S, _, _ = _weight_moments(s, g, ps, st, weights, prior)
    length(m) == length(e.mean) || throw(DimensionMismatch("gated_marginals: the gates have $(length(e.mean)) weights, :$weights has $(length(m))"))
    names = variables isa Symbol ? [variables] : collect(Symbol, variables)
    for v in names
        haskey(g.variable_index, v) || throw(ArgumentError("gated_marginals: no variable :$v"))
    end
    device = LenticulumCore._first_device((marginal(s, g, g.variable_index[weights]),))
    vids = [g.variable_index[v] for v in names]
    base = _pinned_means(g, schedule, ps, st, weights, LenticulumCore._on_device(device, m), vids)
    # The map is affine, so a step may have any size: one as large as the values, whose differences keep their digits (LP-124, 12)
    large = max(maximum(abs, m), maximum(u -> maximum(abs, u; init = zero(eltype(u))), base; init = zero(eltype(m)))); G = [zeros(eltype(m), length(u), length(m)) for u in base]
    for j in eachindex(m)
        h = max(sqrt(S[j, j]), large); w = copy(m); w[j] += h
        for (Gu, u, u0) in zip(G, _pinned_means(g, schedule, ps, st, weights, LenticulumCore._on_device(device, w), vids), base)
            Gu[:, j] .= (u .- u0) ./ (w[j] - m[j])
        end
    end
    return Dict{Symbol,Any}(map(names, G) do v, K
        v === weights && return v => LenticulumCore.Gaussian(e.mean, e.cov)
        b = marginal(s, g, g.variable_index[v])
        b isa LenticulumCore.DiracBelief && return v => b
        C = _host(LenticulumCore.belief_cov(b)) .+ K * (e.cov .- S) * K'
        v => LenticulumCore.Gaussian(_host(LenticulumCore.belief_mean(b)) .+ K * (e.mean .- m), (C .+ C') ./ 2)
    end)
end
# the means of the variables `vids`, on the host, with the weights pinned at `w`
function _pinned_means(g, schedule, @nospecialize(ps), @nospecialize(st), weights, w, vids)
    t = MessageStore(g); pin!(t, g, weights, w)
    propagate!(t, g, schedule, ps, st)
    beliefs = [marginal(t, g, v) for v in vids]
    return [_host(b isa LenticulumCore.DiracBelief ? point(b) : LenticulumCore.belief_mean(b)) for b in beliefs]
end
gated_marginals(f::GateFit, args...; kw...) = gated_marginals(f.gates, args...; kw...)
