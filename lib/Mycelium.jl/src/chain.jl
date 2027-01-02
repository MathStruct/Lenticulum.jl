# I34: exact smoothing of a linear-Gaussian chain in O(log N) parallel steps; see `chain.md`.
#
# A segment i … k of the chain is one symmetric matrix E over (x_i, x_k, 1) with energy ½ (x_i, x_k, 1) E (x_i, x_k, 1)ᵀ. Two
# neighbouring segments are joined by adding them and eliminating the variable they share. All matrices of a level are one
# array with the segments along its first axis, so a level is one batched kernel. On the host the chain is cut into blocks
# of 64 segments, each with a tree of its own in small arrays (cache, threads), and a tree of the same kind over the blocks.

# Eliminate the first `d` of the `m` variables of every matrix M[s, :, :], in place: afterwards the rest holds the Schur complement,
# and its last entry has gained log det − d log 2π, twice the constant that integrating them out leaves.
# `how.tol`: a pivot must keep this fraction of the diagonal entry it started from; below `how.loose` of it, `how.lost` is set. 
function _chain_eliminate!(M::AbstractArray{T,3}, d::Int, how) where {T}
    m = size(M, 3); tol = how.tol; r0 = [M[:, k:k, k:k] for k in 1:d]
    for k in 1:d
        p = M[:, k:k, k:k]; r = k+1:m
        kept = minimum(p ./ r0[k])                       # NaN if the start was zero
        kept > tol || _chain_improper()
        kept < how.loose && (how.lost[] = true)
        @views M[:, r, r] .-= M[:, r, k:k] .* M[:, k:k, r] ./ p
        @views M[:, m:m, m:m] .+= log.(p) .- T(log(2π))
    end
    return M
end
function _chain_eliminate!(M::Array{T,3}, d::Int, how) where {T}
    tol = how.tol
    n, m = size(M, 1), size(M, 3)
    c = T(log(2π)); start = [M[s, k, k] for s in 1:n, k in 1:d]
    @inbounds for k in 1:d
        for s in 1:n
            M[s, k, k] > tol * start[s, k] || _chain_improper()
            M[s, k, k] < how.loose * start[s, k] && (how.lost[] = true)
        end
        for j in k+1:m
            @simd for s in 1:n
                M[s, k, j] = M[s, j, k] / M[s, k, k]
            end
        end
        for j in k+1:m, i in k+1:j
            @simd for s in 1:n
                M[s, i, j] -= M[s, i, k] * M[s, k, j]
            end
        end
        for j in k+1:m, i in k+1:j-1
            @simd for s in 1:n
                M[s, j, i] = M[s, i, j]
            end
        end
        for s in 1:n
            M[s, m, m] += log(M[s, k, k]) - c
        end
    end
    return M
end
_chain_improper() = throw(ArgumentError("the chain cannot be smoothed in parallel: a segment or a message is flat or nearly flat in the variable \
    to be integrated out. A prior on the first variable or an invertible transition helps; `tree_schedule` handles flat directions"))

# the parts of a segment matrix: left variable, right variable, constant
_chain_ranges(d) = (1:d, d+1:2d, 2d+1:2d+1)

# segments (i, j) and (j, k) → (i, k)
function _chain_join(A, B, d, how)
    l, r, c = _chain_ranges(d); n = size(A, 1)
    M = fill!(similar(A, n, 3d + 1, 3d + 1), 0); L, R, C = d+1:2d, 2d+1:3d, 3d+1:3d+1
    @views begin
        M[:, l, l] .= A[:, r, r] .+ B[:, l, l]; M[:, l, C] .= A[:, r, c] .+ B[:, l, c]; M[:, C, l] .= A[:, c, r] .+ B[:, c, l]
        M[:, l, L] .= A[:, r, l]; M[:, L, l] .= A[:, l, r]; M[:, L, L] .= A[:, l, l]; M[:, L, C] .= A[:, l, c]; M[:, C, L] .= A[:, c, l]
        M[:, l, R] .= B[:, l, r]; M[:, R, l] .= B[:, r, l]; M[:, R, R] .= B[:, r, r]; M[:, R, C] .= B[:, r, c]; M[:, C, R] .= B[:, c, r]
        M[:, C, C] .= A[:, c, c] .+ B[:, c, c]
    end
    return _chain_eliminate!(M, d, how)[:, d+1:3d+1, d+1:3d+1]
end

# the message through a segment: `m` over (x, 1) of one end, times the segment, that end integrated out
function _chain_through(E, m, d, how; from_left::Bool)
    l, r, c = _chain_ranges(d)
    o = from_left ? [l; r; c] : [r; l; c]
    M = E[:, o, o]; k = [l; c]
    @views M[:, k, k] .+= m
    return _chain_eliminate!(M, d, how)[:, d+1:2d+1, d+1:2d+1]
end

# the levels of the tree over the leaf segments `E`, the last with one segment
function _chain_up(E, d, how)
    levels = [E]
    while size(levels[end], 1) > 1
        A = levels[end]; n = size(A, 1); h = n ÷ 2
        J = _chain_join(A[1:2:2h, :, :], A[2:2:2h, :, :], d, how)
        push!(levels, isodd(n) ? cat(J, A[n:n, :, :]; dims = 1) : J)
    end
    return levels
end
# from the messages into both ends of the whole to the messages into both ends of every leaf
function _chain_down(levels, left, right, d, how)
    for A in Iterators.drop(Iterators.reverse(levels), 1)
        n = size(A, 1); h = n ÷ 2; k = d + 1
        newl, newr = similar(A, n, k, k), similar(A, n, k, k)
        @views begin
            newl[1:2:n, :, :] .= left; newr[2:2:n, :, :] .= right[1:h, :, :]
            isodd(n) && (newr[n:n, :, :] .= right[h+1:h+1, :, :])
        end
        newl[2:2:2h, :, :] = _chain_through(A[1:2:2h, :, :], left[1:h, :, :], d, how; from_left = true)
        newr[1:2:2h, :, :] = _chain_through(A[2:2:2h, :, :], right[1:h, :, :], d, how; from_left = false)
        left, right = newl, newr
    end
    return left, right
end

# The messages of a chain of `n` segments. `leaf(at)` gives the matrices of the segments `at`, each with the unary terms of its right variable;
# `first` (1, d+1, d+1) are the unary terms of the first variable. `finish(at, E, left, right)` receives, for the same segments, the
# message that the left variable sends into the segment and the one its right variable receives from the right. Returns −2 log Z.
function _chain_scan(leaf, finish, n::Int, first, d, how)
    if n <= how.block
        E = leaf(1:n); levels = _chain_up(E, d, how); zero_ = fill!(similar(first), 0)
        whole = _chain_through(levels[end], first, d, how; from_left = true)
        finish(1:n, E, _chain_down(levels, first, zero_, d, how)...)
        return sum(_chain_eliminate!(whole, d, how)[:, d+1, d+1])
    end
    ats = collect(Iterators.partition(1:n, how.block)); m = length(ats); trees = Vector{Vector{typeof(first)}}(undef, m)
    tforeach(i -> (trees[i] = _chain_up(leaf(ats[i]), d, how); nothing), 1:m; scheduler = how.scheduler)
    tops = reduce(vcat, [t[end] for t in trees]); lefts, rights = similar(tops, m, d + 1, d + 1), similar(tops, m, d + 1, d + 1)
    energy = _chain_scan(at -> tops[at, :, :], (at, _, l, r) -> (lefts[at, :, :] = l; rights[at, :, :] = r; nothing), m, first, d, how)
    tforeach(1:m; scheduler = how.scheduler) do i
        finish(ats[i], trees[i][1], _chain_down(trees[i], lefts[i:i, :, :], rights[i:i, :, :], d, how)...)
        return nothing
    end
    return energy
end
# Eliminating a variable cancels digits when its own precision is far larger than what is left of it: error ≈ eps / (fraction left).
function _chain_warn(how, T)
    how.lost[] || return nothing
    sweep = _SWEEP_LOST[]
    sweep === nothing || (sweep[] = true)                # the report of the sweep is then not exact (LP-130)
    @warn "the chain is badly conditioned for $T: relative errors above 1e-4 are possible. Very small noise beside large \
    uncertainty does this; use `kalman_smoother` or a wider number type" maxlog = 1
    return nothing
end
_chain_how(::Type{T}, prototype, scheduler) where {T} = (; tol = 16eps(T), loose = 100_000eps(T), lost = Threads.Atomic{Bool}(false), scheduler, block = prototype isa Array ? 64 : typemax(Int))

# precision matrices P (n, m, m) and vectors h (n, m) → means (m, n) and covariances (m, m, n)
function _chain_moments(P::AbstractArray{T,3}, h, how) where {T}
    n, m = size(h)
    M = fill!(similar(P, n, 2m + 1, 2m + 1), 0); a, b, c = 1:m, m+1:2m, 2m+1:2m+1
    unit = similar(P, 1, m, m); copyto!(unit, reshape(Matrix{T}(LinearAlgebra.I, m, m), 1, m, m))
    @views begin
        M[:, a, a] .= P; M[:, a, b] .= .-unit; M[:, b, a] .= .-unit
        M[:, a, c] .= .-reshape(h, n, m, 1); M[:, c, a] .= .-reshape(h, n, 1, m)
    end
    _chain_eliminate!(M, m, how)                         # Schur complement: −P⁻¹ and −P⁻¹h
    return permutedims(.-M[:, b, 2m+1]), permutedims(.-M[:, b, b], (2, 3, 1))
end

"""
    smooth_chain(J, h, Λ, η; scheduler = SerialScheduler()) -> (; mean, cov, cross, logZ)

The marginals of a Gaussian chain ``p(x_1, …, x_N) \\propto \\prod_{k<N} f_k(x_k, x_{k+1}) \\prod_k u_k(x_k)``, all in ``O(\\log N)`` batched steps.
``f_k = \\exp(-\\tfrac12 z^\\top J_k z + h_k^\\top z)`` with ``z = (x_k, x_{k+1})``, and ``u_k = \\exp(-\\tfrac12 x^\\top Λ_k x + η_k^\\top x)``. Sizes: `J` (2d, 2d, N−1), `h`
(2d, N−1), `Λ` (d, d, N), `η` (d, N), on the host or on a device.

Returns the means (d, N), covariances (d, d, N), ``\\mathrm{Cov}(x_k, x_{k+1})`` (d, d, N−1), which an M-step needs, and ``\\log Z``, the integral of the product
as written; for a likelihood add the constants of the densities. [`chain_potentials`](@ref) makes the inputs of a state-space model. For a graph see [`chain_schedule`](@ref).

`scheduler` (OhMyThreads) runs blocks of 64 variables on threads; the result does not depend on it. Every transition needs noise in all directions; an
`ArgumentError` says that a direction is flat, and a warning that digits were lost: in `Float32` that starts at noise about 100 times below the uncertainty
of the state. [`kalman_smoother`](@ref) works on square roots and is accurate there. [`tree_schedule`](@ref) keeps more digits than this function
but not all of them: when its report is not `exact` for rounding, its marginals are not to be trusted either (`rounding.md`).
"""
function smooth_chain(J::AbstractArray{<:Real,3}, h::AbstractMatrix{<:Real}, Λ::AbstractArray{<:Real,3}, η::AbstractMatrix{<:Real};
                      scheduler = SerialScheduler())
    d, N = size(η)
    d >= 1 && N >= 2 || throw(ArgumentError("smooth_chain: a chain needs at least two variables of at least one dimension"))
    size(J) == (2d, 2d, N - 1) && size(h) == (2d, N - 1) && size(Λ) == (d, d, N) || throw(DimensionMismatch(
        "smooth_chain: with η of size ($d, $N), J must be ($(2d), $(2d), $(N - 1)), h ($(2d), $(N - 1)) and Λ ($d, $d, $N); got $(size(J)), $(size(h)), $(size(Λ))"))
    T = float(promote_type(eltype(J), eltype(h), eltype(Λ), eltype(η))); how = _chain_how(T, J, scheduler)
    z, c, a, b, o, e = 1:2d, 2d+1:2d+1, 1:d, d+1:2d, d+1:d+1, [d+1:2d; 2d+1]
    unary(at) = begin
        U = fill!(similar(J, T, length(at), d + 1, d + 1), 0)
        @views U[:, a, a] .= permutedims(Λ[:, :, at], (3, 1, 2)); @views U[:, a, o] .= .-reshape(permutedims(η[:, at]), length(at), d, 1)
        @views U[:, o, a] .= permutedims(U[:, a, o], (1, 3, 2)); U
    end
    leaf(at) = begin
        n = length(at); E = fill!(similar(J, T, n, 2d + 1, 2d + 1), 0)
        @views E[:, z, z] .= permutedims(J[:, :, at], (3, 1, 2)); @views E[:, z, c] .= .-reshape(permutedims(h[:, at]), n, 2d, 1)
        @views E[:, c, z] .= permutedims(E[:, z, c], (1, 3, 2)); @views E[:, e, e] .+= unary(at .+ 1); E
    end
    mean, cov, cross = similar(J, T, d, N), similar(J, T, d, d, N), similar(J, T, d, d, N - 1)
    # the pair marginal of every segment: its potential, what comes from the left, and what comes from the right
    finish(at, E, left, back) = begin
        k = [1:d; 2d+1]; P = copy(E)
        @views P[:, k, k] .+= left
        @views P[:, e, e] .+= back
        m, C = _chain_moments(P[:, z, z], .-P[:, z, 2d+1], how)
        mean[:, at .+ 1] = m[b, :]; cov[:, :, at .+ 1] = C[b, b, :]; cross[:, :, at] = C[a, b, :]
        at[1] == 1 && (mean[:, 1:1] = m[a, 1:1]; cov[:, :, 1:1] = C[a, a, 1:1])
        nothing
    end
    energy = _chain_scan(leaf, finish, N - 1, unary(1:1), d, how)
    _chain_warn(how, T)
    return (; mean, cov, cross, logZ = -energy / 2)
end

"""
    chain_potentials(A, b, Q; H, R, y, m0, P0) -> (; J, h, Λ, η, logc)

The inputs of [`smooth_chain`](@ref) for ``x_{k+1} = A x_k + b + \\mathcal N(0, Q)``, ``y_k = H x_k + \\mathcal N(0, R)``, ``x_1 \\sim \\mathcal N(m_0, P_0)``, with `y` of size
(p, N). `logc` holds the constants of the densities: `smooth_chain(p.J, p.h, p.Λ, p.η).logZ + p.logc` is ``\\log p(y)``. For coefficients that change along the
chain fill the arrays yourself: each `J[:, :, k]` is `V' * inv(Q) * V` with `V = [-A I]` of its own step.
"""
function chain_potentials(A::AbstractMatrix, b::AbstractVector, Q::AbstractMatrix; H::AbstractMatrix, R::AbstractMatrix, y::AbstractMatrix,
                          m0::AbstractVector, P0::AbstractMatrix)
    d, N = size(A, 1), size(y, 2)
    sym(M) = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(Matrix(M)))
    q, r, p = sym(Q), sym(R), sym(P0)
    V = [-A LinearAlgebra.I(d)]
    J1 = V' * (q \ V); h1 = V' * (q \ b); H1 = H' * (r \ H)
    Λ = repeat(H1, 1, 1, N); η = H' * (r \ y)
    Λ[:, :, 1] .+= inv(p); η[:, 1] .+= p \ m0
    quad(F, v) = sum(abs2, F.L \ v)
    logc = -((N - 1) * (logdet(q) + d * log(2π) + quad(q, b)) + N * (logdet(r) + size(y, 1) * log(2π)) + quad(r, y) + logdet(p) + d * log(2π) + quad(p, m0)) / 2
    return (J = repeat(J1, 1, 1, N - 1), h = repeat(h1, 1, N - 1), Λ = Λ, η = η, logc = logc)
end

"""
    ChainSchedule

The schedule of [`chain_schedule`](@ref): the variables of a chain (`spine`), the messages from the rest of the tree into it (`inward`) and back out (`outward`).
"""
struct ChainSchedule <: AbstractSchedule
    spine::Vector{Int}
    factors::Vector{Int}
    edges::Vector{NTuple{2,Int}}            # per factor: its edge to the left variable, its edge to the right one
    inward::Vector{MessageTask}
    outward::Vector{MessageTask}
    scheduler::Scheduler
end
Base.show(io::IO, s::ChainSchedule) =
    print(io, "ChainSchedule(", length(s.spine), " variables; ", length(s.inward), " messages in, ", length(s.outward), " out)")
# every message, in an order in which one sweep of single messages would be exact
function tasks(s::ChainSchedule)
    ts = copy(s.inward)
    for (l, r) in s.edges; push!(ts, to_factor_task(l), to_variable_task(r)); end
    for (l, r) in Iterators.reverse(s.edges); push!(ts, to_factor_task(r), to_variable_task(l)); end
    return append!(ts, s.outward)
end

"""
    chain_schedule(g; ends = nothing, scheduler = SerialScheduler()) -> ChainSchedule

A schedule for a tree with a long chain of variables of one dimension, joined by linear-Gaussian factors with two channels: a Kalman model, a trajectory, a
time series. The messages along the chain are computed together in ``O(\\log N)`` batched steps ([`smooth_chain`](@ref) says how); the rest of the tree, the
observations for instance, sends its messages one by one before and after. One sweep is exact, as with [`tree_schedule`](@ref), and the messages are the same.

`ends = (:x1, :xN)` names the first and the last variable; without it the longest such chain is taken. The messages into the chain must be Gaussian: a variable
that is pinned or observed exactly cannot lie on it. Damping, device stores and gradients by reverse mode through the sweep are not supported.
"""
function chain_schedule(g::FactorGraph; ends::Union{Nothing,NTuple{2,Symbol}} = nothing, scheduler::Scheduler = SerialScheduler())
    istree(g) || throw(ArgumentError("chain_schedule needs a tree"))
    both(ei) = can_absorb(g, ei) && can_emit(g, ei) && !g.edges[ei].detach
    links = [Tuple{Int,Int,Int,Int}[] for _ in 1:nvariables(g)]                       # to variable, factor, edge here, edge there
    dim(v) = g.variables[v].space
    observed(v) = any(ei -> factornode(g, g.edges[ei].factor).factor isa _Observation, g.edges_of_variable[v])
    for f in 1:nfactors(g)
        es = g.edges_of_factor[f]
        length(es) == 2 && all(both, es) && factornode(g, f).rule isa BeliefPropagation && _has_cluster_form(factornode(g, f).factor) || continue
        u, v = g.edges[es[1]].variable, g.edges[es[2]].variable
        dim(u) == dim(v) && !observed(u) && !observed(v) || continue
        push!(links[u], (v, f, es[1], es[2])); push!(links[v], (u, f, es[2], es[1]))
    end
    # farthest variable from `a` along links, and the way there
    function walk(a)
        from = Dict{Int,Any}(a => nothing); queue = [a]; i = 1
        while i <= length(queue)
            u = queue[i]; i += 1
            for l in links[u]
                haskey(from, l[1]) || (from[l[1]] = (u, l); push!(queue, l[1]))
            end
        end
        return queue, from
    end
    a, b = 0, 0
    if ends === nothing
        seen = falses(nvariables(g)); best = 0
        for v in 1:nvariables(g)
            (seen[v] || isempty(links[v])) && continue
            queue, _ = walk(v); seen[queue] .= true
            s = queue[end]; q2, from = walk(s); t = q2[end]
            n = 1; x = t
            while from[x] !== nothing; x = from[x][1]; n += 1; end
            n > best && ((a, b, best) = (s, t, n))
        end
        best == 0 && throw(ArgumentError("chain_schedule: no two variables of one dimension are joined by a linear-Gaussian factor with two channels"))
        a > b && ((a, b) = (b, a))
    else
        for v in ends
            haskey(g.variable_index, v) || throw(ArgumentError("chain_schedule: no variable :$v"))
        end
        a, b = g.variable_index[ends[1]], g.variable_index[ends[2]]
        a == b && throw(ArgumentError("chain_schedule: the two ends must differ"))
    end
    _, from = walk(a)
    haskey(from, b) || throw(ArgumentError("chain_schedule: between :$(ends[1]) and :$(ends[2]) there is no path of unobserved variables of one dimension joined by linear-Gaussian factors with two bidirectional edges"))
    spine, factors, edges = [b], Int[], NTuple{2,Int}[]
    while from[spine[end]] !== nothing
        u, (_, f, eu, ev) = from[spine[end]]
        push!(spine, u); push!(factors, f); push!(edges, (eu, ev))
    end
    reverse!(spine); reverse!(factors); reverse!(edges)
    on = Set{Int}(Iterators.flatten(edges))
    ts = _tree_sweeps(g, (:variable, a))
    off(t) = !(t.edge in on)
    return ChainSchedule(spine, factors, edges, filter(off, ts.inward), filter(off, ts.outward), scheduler)
end
_has_cluster_form(f) = which(cluster_form, Tuple{typeof(f),Any}) !== which(cluster_form, Tuple{Any,Any})
_map_tasks(s::ChainSchedule, _, g) = chain_schedule(g; s.scheduler)

# the canonical form of a message into the chain; `nothing` if it says nothing
_chain_unary(::Union{Nothing,LenticulumCore.TrivialBelief}, name) = nothing
_chain_unary(b::GaussianBelief, name) = _host_canonical(b)
_chain_unary(b::LenticulumCore.ExtendedGaussian, name) = size(LenticulumCore.hard_directions(b), 2) == 0 ? _host_canonical(GaussianBelief(b)) : _chain_fixed(b, name)
_chain_unary(b, name) = _chain_fixed(b, name)
_chain_fixed(b, name) = throw(ArgumentError("chain_schedule: variable :$name receives a $(nameof(typeof(b))) that fixes it or is not Gaussian; use tree_schedule"))
_host_canonical(b) = _device_leaf(b.Λ) === nothing ? b : throw(ArgumentError("chain_schedule computes on the host; for device arrays use smooth_chain"))

# (factor, parameters) → the leaf matrix over (left, right, 1)
function _chain_leaf(f, psf, left::Symbol, right::Symbol, name)
    F = cluster_form(f, psf)
    size(F.C, 2) == 1 && F.switch === nothing || throw(ArgumentError("chain_schedule: factor :$name has several outcomes; put it outside the chain"))
    F.Q isa Array || F.Q isa LinearAlgebra.Diagonal || (F = Adapt.adapt(Array, F))
    V = _chain_noise(F.Q, name).L \ hcat(F.A[left], F.A[right], .-F.C)
    return V' * V                                        # without the constants of the density, which no message needs
end
function _chain_noise(Q, name)
    q = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(Matrix(reshape(Q, size(Q, 1), size(Q, 2)))); check = false)
    LinearAlgebra.issuccess(q) || throw(ArgumentError("chain_schedule: factor :$name has a singular noise covariance; use tree_schedule"))
    return q
end

function sweep!(s::MessageStore, g::FactorGraph, c::ChainSchedule, @nospecialize(ps), @nospecialize(st); damping::Real = 0.0)
    iszero(damping) || throw(ArgumentError("a ChainSchedule cannot be damped; one sweep is exact"))
    s.iteration += 1
    maxres = 0.0; ps, st = _indexed(ps), _statebuffer(st)
    for t in c.inward
        _, res, st = step!(s, g, t, ps, st)
        maxres = max(maxres, res)
    end
    maxres = max(maxres, _chain_messages!(s, g, c, ps))
    for t in c.outward
        _, res, st = step!(s, g, t, ps, st)
        maxres = max(maxres, res)
    end
    return maxres, _tree(st)
end

function _chain_messages!(s, g, c::ChainSchedule, @nospecialize(ps))
    N = length(c.spine); made = Dict{Any,Matrix}(); leaves = Vector{Matrix}(undef, N - 1)
    for (k, f) in enumerate(c.factors)
        fn = factornode(g, f); l, r = g.edges[c.edges[k][1]].channel, g.edges[c.edges[k][2]].channel
        leaves[k] = get!(made, (objectid(fn.factor), fn.params, l, r)) do              # tied factors share object and parameters
            _chain_leaf(fn.factor, _factor_parameters(fn, _subtree(ps, fn.params)), l, r, fn.name)
        end
    end
    on = Set{Int}(Iterators.flatten(c.edges)); own = Vector{Vector{GaussianBelief}}(undef, N)
    for (k, v) in enumerate(c.spine)
        name = g.variables[v].name
        haskey(s.pins, v) && throw(ArgumentError("chain_schedule: variable :$name is pinned; use tree_schedule"))
        own[k] = GaussianBelief[u for u in (_chain_unary(_belief(s.to_variable, ei), name) for ei in g.edges_of_variable[v] if !(ei in on)) if u !== nothing]
    end
    T = float(promote_type(mapreduce(eltype, promote_type, leaves), (promote_type(eltype(u.η), eltype(u.Λ)) for us in own for u in us)...))
    return _chain_write!(s, c, leaves, own, T)
end

function _chain_write!(s, c, leaves, own, ::Type{T}) where {T}
    N = length(own); m = size(leaves[1], 1); d = (m - 1) ÷ 2; r = d+1:2d+1
    U = zeros(T, N, d + 1, d + 1)
    for (k, us) in enumerate(own), u in us
        for j in 1:d
            for i in 1:d; U[k, i, j] += u.Λ[i, j]; end
            U[k, j, d+1] -= u.η[j]; U[k, d+1, j] -= u.η[j]
        end
    end
    how = _chain_how(T, U, c.scheduler)
    pairs_(at) = (E = zeros(T, length(at), m, m); for (i, k) in enumerate(at); E[i, :, :] = leaves[k]; end; E)
    leaf(at) = (E = pairs_(at); E[:, r, r] .+= U[at .+ 1, :, :]; E)
    # A message that nothing informs is exactly flat; the arithmetic would leave rounding errors of either sign.
    from_left = accumulate(|, .!isempty.(own))[1:N-1]; from_right = reverse(accumulate(|, reverse(.!isempty.(own))))[2:N]
    belief(M, i) = GaussianBelief(.-M[i, 1:d, d+1], M[i, 1:d, 1:d])
    sent = Matrix{Any}(undef, 4, N - 1)
    finish(at, full, left, right) = begin
        forth = _chain_through(pairs_(at), left, d, how; from_left = true)              # factor k → variable k + 1
        here = _chain_through(full, right, d, how; from_left = false)                   # factor k → variable k
        back = right .+ U[at .+ 1, :, :]                                                # variable k + 1 → factor k
        for (i, k) in enumerate(at), (j, M, informed) in ((1, left, from_left[k]), (2, forth, from_left[k]), (3, back, from_right[k]), (4, here, from_right[k]))
            sent[j, k] = informed ? belief(M, i) : LenticulumCore.TrivialBelief()
        end
    end
    _chain_scan(leaf, finish, N - 1, U[1:1, :, :], d, how)
    _chain_warn(how, T)
    res = 0.0
    for k in 1:N-1
        l, rr = c.edges[k]
        for (j, store, ei) in ((1, s.to_factor, l), (2, s.to_variable, rr), (3, s.to_factor, rr), (4, s.to_variable, l))
            res = max(res, _residual(_belief(store, ei), sent[j, k])); _put!(store, ei, sent[j, k], s.iteration)
        end
    end
    return res
end
