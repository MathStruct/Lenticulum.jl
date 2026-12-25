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
of the graph (the noise) stay as given, and the marginals of the other variables are those with all gates open. The slab's blocks must be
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
    m, S, μ, P = T.(m), Matrix{T}(S), T.(μ), Matrix{T}(P)
    for b in B
        rest = setdiff(1:n, b)
        maximum(abs, view(P, b, rest); init = zero(T)) <= sqrt(eps(T)) * maximum(abs, P) || throw(ArgumentError(
            "edge_gates: the prior correlates the weights of one edge with others; the slabs must be independent"))
    end
    # log odds of closing each gate before the data's part, log N(θ_O = 0 | D), is added
    closed = [log1p(-π[e]) - log(π[e]) - _log_density_at_zero(μ[B[e]], P[B[e], B[e]]) for e in 1:E]
    open_ = sum(log, π)
    return E <= maxexact ? _exact_gates(m, S, B, closed, open_) : _sampled_gates(m, S, B, closed, open_, sweeps, rng)
end

function _log_density_at_zero(m, S)
    C = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(S))
    return -sum(abs2, C.L \ m) / 2 - LinearAlgebra.logdet(C) / 2 - length(m) * LenticulumCore._log2π(eltype(m)) / 2
end

# All sets, depth first: `L` is the factor of S on the closed coordinates so far and `z = L⁻¹ m`; closing one
# more gate extends both by a block.
function _exact_gates(m::Vector{T}, S, B, closed, open_) where {T}
    E = length(B)
    patterns, logs = BitVector[], T[]
    on = trues(E)
    function visit(e, O, L, z, l)
        e > E && (push!(patterns, copy(on)); push!(logs, l); return)
        visit(e + 1, O, L, z, l)
        b = B[e]
        c = L \ S[O, b]
        C = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(S[b, b] - c' * c)).L
        y = C \ (m[b] - c' * z)
        d = -sum(abs2, y) / 2 - sum(log, LinearAlgebra.diag(C)) - length(b) * LenticulumCore._log2π(T) / 2
        k = length(O); K = zeros(T, k + length(b), k + length(b))
        K[1:k, 1:k] .= L; K[(k + 1):end, 1:k] .= c'; K[(k + 1):end, (k + 1):end] .= C
        on[e] = false
        visit(e + 1, [O; b], LinearAlgebra.LowerTriangular(K), [z; y], l + closed[e] + d)
        on[e] = true
        return
    end
    visit(1, Int[], LinearAlgebra.LowerTriangular(zeros(T, 0, 0)), T[], open_)
    top = maximum(logs); w = exp.(logs .- top); total = sum(w); w ./= total
    p = T[sum(w[i] for i in eachindex(w) if patterns[i][e]; init = zero(T)) for e in 1:E]
    order = sortperm(w; rev = true)
    return _gates(m, S, B, p, patterns[order], w[order], -(top + log(total)), true)
end

function _sampled_gates(m::Vector{T}, S, B, closed, open_, sweeps, rng) where {T}
    sweeps >= 1 || throw(ArgumentError("edge_gates needs at least one sweep of the sampler"))
    E = length(B)
    seen = Dict{BitVector,T}()                                  # log joint of each set evaluated
    function logjoint(on)
        return get!(seen, copy(on)) do
            O = reduce(vcat, (B[e] for e in 1:E if !on[e]); init = Int[])
            open_ + sum(closed[e] for e in 1:E if !on[e]; init = zero(T)) + (isempty(O) ? zero(T) : _log_density_at_zero(m[O], S[O, O]))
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
    M, C2 = zero(m), zero(S)
    for (on, q) in zip(patterns, w)
        q > eps(T) || continue
        O = reduce(vcat, (B[e] for e in eachindex(B) if !on[e]); init = Int[]); R = setdiff(eachindex(m), O)
        mr, Sr = m[R], S[R, R]
        if !isempty(O)
            G = S[R, O] / LinearAlgebra.cholesky(LinearAlgebra.Symmetric(S[O, O]))
            mr -= G * m[O]; Sr -= G * S[O, R]
        end
        M[R] .+= q .* mr
        C2[R, R] .+= q .* (Sr .+ mr .* mr')
    end
    C = C2 .- M .* M'
    return EdgeGates{T}(p, patterns, w, M, (C .+ C') ./ 2, shift, exact)
end

function edge_gates(s::AbstractMessageStore, g::FactorGraph, @nospecialize(ps), @nospecialize(st); weights, prior, blocks, kw...)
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
    return edge_gates(_host(LenticulumCore.belief_mean(b)), _host(LenticulumCore.belief_cov(b)), F.C[:, 1], F.Q; blocks, kw...)
end
