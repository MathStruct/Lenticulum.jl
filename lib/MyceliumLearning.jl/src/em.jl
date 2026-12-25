# ---------------------------------------------------------------------------
# Closed-form M-steps from cluster beliefs (expectation maximisation).
#
# At a fixed belief b the free energy's parameter-dependent part is Σ_f E_b[−log f(θ_f)], which
# separates over parameter keys. For a factor stated by a `cluster_form` (a conditionally linear-
# Gaussian term), E_b[−log f] depends on b only through the moment statistics of its continuous
# channels per outcome: n_k = Σ_a q_a [k(a) = k], m_k = Σ_a q_a E[x | a] [k(a) = k] and
# S_k = Σ_a q_a E[x xᵀ | a] [k(a) = k], x the factor's continuous channels stacked. `em_step`
# collects them from every cluster node's exact belief (summed over tied nodes and replicas) and
# hands them to the factor's `m_step`, which returns its maximiser. With exact beliefs (every
# factor in a cluster node) one `em_step` after converged inference is one step of EM, so the
# free energy, −log p of the data, does not increase.
#
# See `em.md`.
# ---------------------------------------------------------------------------

"""
    MomentStats{T}

The moment statistics of one factor's continuous channels under a belief, per outcome `k` of the
factor (one outcome without a switch): `n[k]` the mass, `m[:, k]` the sum of the means, `S[:, :, k]`
the sum of the second moments ``\\mathbb E[x x^\\top]``, with `x` the channels `channels` (dimensions
`dims`) stacked in that order. Sums over the assignments of a cluster node's belief, the tied
nodes and the replicas of a plate. The three-argument constructor defaults to Float64;
`MomentStats{T}(channels, dims, K)` allocates in `T`. Read by [`m_step`](@ref).
"""
struct MomentStats{T,N<:AbstractVector{T},M<:AbstractMatrix{T},S3<:AbstractArray{T,3}}
    channels::Vector{Symbol}
    dims::Vector{Int}
    n::N
    m::M
    S::S3
end
MomentStats(chs, dims, K) = MomentStats{Float64}(chs, dims, K)
MomentStats{T}(chs, dims, n, m, S) where {T} =
    MomentStats(convert(Vector{Symbol}, chs), convert(Vector{Int}, dims), T.(n), T.(m), T.(S))
MomentStats{T}(chs, dims, K) where {T} = (d = sum(dims; init = 0); MomentStats(chs, dims, zeros(T, K), zeros(T, d, K), zeros(T, d, d, K)))

function _add!(a::MomentStats, b::MomentStats)
    (a.channels == b.channels && a.dims == b.dims && length(a.n) == length(b.n)) || throw(ArgumentError(
        "em_step: tied factors with different channels or outcomes cannot pool their statistics"))
    T = promote_type(eltype(a.n), eltype(b.n))
    if eltype(a.n) !== T
        a = MomentStats(a.channels, a.dims, T.(a.n), T.(a.m), T.(a.S))
    end
    a.n .+= b.n; a.m .+= b.m; a.S .+= b.S
    return a
end

# times a plate's weight, in place
function _scale!(a::MomentStats, w)
    isone(w) && return a
    a.n .*= w; a.m .*= w; a.S .*= w
    return a
end

"""
    m_step(factor, stats::MomentStats, ps, frozen) -> parameters or nothing

The parameters of `factor` that minimise ``\\mathbb E_b[-\\log f]`` given its moment statistics,
leaving the paths in `frozen` (`:all`, or a tuple of parameter paths relative to the factor) at
their values in `ps`. `nothing` (the default) means no closed form: [`em_step`](@ref) keeps `ps`.
Lenticulum implements it for its constraint factors.
"""
m_step(factor, stats, ps, frozen) = nothing
# Whether `factor` has an `m_step` for the arguments the call site will pass. Asking `which` with
# `Any` for the parameter and freeze arguments hides methods specialised on their type (GH-22), so
# the query is made with the concrete parameter tree and freeze list of the call.
_has_m_step(f, ps, frozen) =
    which(m_step, Tuple{typeof(f), MomentStats, typeof(ps), typeof(frozen)}) !== which(m_step, Tuple{Any, Any, Any, Any})

# The statistics are a few numbers per outcome, accumulated on the host: a belief on a device is
# copied there first, in one transfer per array (the loops below index it per assignment and per
# class; on a device that was scalar indexing, LP-113, ML-H10).
_host_belief(b::FrozenClusterBelief) = FrozenClusterBelief(_host(b.q), _host(b.M), map(_host, b.Σ), _host(b.H),
    b.class, b.free, b.offset, _host_points(b.points), b.assignments)
_host_belief(B::FrozenClusterBeliefs) = FrozenClusterBeliefs(_host(B.q), _host(B.M), map(_host, B.Σ), _host(B.H),
    B.class, B.free, B.offset, _host_points(B.points), B.assignments)
_host(x) = LenticulumCore._host_values(x)
_host_points(P) = LenticulumCore._first_device(values(P)) === nothing ? P : Dict(k => _host(v) for (k, v) in P)

# The statistics of factor i of cluster node c under its belief b.
function _moment_stats(c::ClusterFactor, i::Int, @nospecialize(F::ClusterForm), b::FrozenClusterBelief)
    b = _host_belief(b)
    w = Dict(c.wiring[i])
    K = size(F.C, 2)
    chs = collect(keys(F.A))
    dims = [size(getfield(F.A, ch), 2) for ch in chs]
    T = typeof(float(zero(promote_type(eltype(b.q), eltype(b.M)))))
    st = MomentStats{T}(chs, dims, K)
    kcol = _switch_columns(c, F, w, b.assignments)
    offs = cumsum([0; dims])
    # per class: the covariance of x (free channels only; points have none)
    Σx = map(b.Σ) do Σ
        X = zeros(T, sum(dims; init = 0), sum(dims; init = 0))
        for (p, cp) in enumerate(chs), (r, cr) in enumerate(chs)
            vp, vr = w[cp], w[cr]
            (haskey(b.offset, vp) && haskey(b.offset, vr)) || continue
            X[(offs[p] + 1):offs[p + 1], (offs[r] + 1):offs[r + 1]] .= Σ[b.offset[vp], b.offset[vr]]
        end
        X
    end
    for a in eachindex(b.q)
        qa = b.q[a]
        qa > 0 || continue
        μ = isempty(chs) ? T[] : reduce(vcat, [haskey(b.points, w[ch]) ? b.points[w[ch]] : b.M[b.offset[w[ch]], a] for ch in chs])
        k = kcol[a]
        st.n[k] += qa
        st.m[:, k] .+= qa .* μ
        st.S[:, :, k] .+= qa .* (μ * μ' .+ Σx[b.class[a]])
    end
    return st
end

# The same over a plate row, from the stacked beliefs (`FrozenClusterBeliefs`: a covariance per
# precision class, the means replica-major, the points as columns): a few matrix products instead
# of a loop over replicas and assignments.
function _moment_stats(c::ClusterFactor, i::Int, @nospecialize(F::ClusterForm), B::FrozenClusterBeliefs)
    B = _host_belief(B)
    w = Dict(c.wiring[i])
    K = size(F.C, 2)
    chs = collect(keys(F.A))
    dims = [size(getfield(F.A, ch), 2) for ch in chs]
    T = typeof(float(zero(promote_type(eltype(B.q), eltype(B.M)))))
    st = MomentStats{T}(chs, dims, K)
    nA, N = size(B.q)
    kk = repeat(_switch_columns(c, F, w, B.assignments), N)          # column (r - 1)·nA + a
    q = vec(B.q)
    if isempty(chs)
        for k in 1:K
            st.n[k] = sum(q[kk .== k]; init = zero(T))
        end
        return st
    end
    X = reduce(vcat, [haskey(B.points, w[ch]) ? repeat(B.points[w[ch]]; inner = (1, nA)) : B.M[B.offset[w[ch]], :] for ch in chs])
    offs = cumsum([0; dims])
    Σx = map(B.Σ) do Σ
        S = zeros(T, sum(dims), sum(dims))
        for (p, cp) in enumerate(chs), (r, cr) in enumerate(chs)
            (haskey(B.offset, w[cp]) && haskey(B.offset, w[cr])) || continue
            S[(offs[p] + 1):offs[p + 1], (offs[r] + 1):offs[r + 1]] .= Σ[B.offset[w[cp]], B.offset[w[cr]]]
        end
        S
    end
    cls = repeat(B.class, N)
    for k in 1:K
        idx = findall(==(k), kk)
        wq = q[idx]
        Xk = X[:, idx]
        st.n[k] = sum(wq; init = zero(T))
        st.m[:, k] .= Xk * wq
        st.S[:, :, k] .= (Xk .* wq') * Xk'
        for κ in eachindex(Σx)
            st.S[:, :, k] .+= sum(wq[cls[idx] .== κ]; init = zero(T)) .* Σx[κ]
        end
    end
    return st
end

# a cluster node's freeze, for the factor under key k: :all, or its paths with k stripped
function _inner_freeze(freeze, k::Symbol)
    paths = LenticulumCore._freeze_paths(freeze)
    paths === :all && return :all
    any(p -> p == (k,), paths) && return :all
    return Tuple(Base.tail(p) for p in paths if length(p) > 1 && p[1] === k)
end

"""
    em_step(store, g, ps, st) -> ps′

One M-step: from every cluster node's exact belief under the store's messages, the moment
statistics of each clustered factor (pooled over tied nodes and plate replicas), and each factor's
closed-form [`m_step`](@ref); a factor without one keeps its parameters, as do frozen paths. A
node outside a cluster takes part when its belief is a [`FrozenClusterBelief`](@ref) (a factor
computed as a one-factor cluster, `as_cluster`). Run inference to convergence first: with exact
beliefs this is one step of EM and does not increase the free energy (`em.md`).
"""
function em_step(s::AbstractMessageStore, g::FactorGraph, @nospecialize(ps), @nospecialize(st))
    return _m_steps(moment_statistics(s, g, ps, st), ps)
end
function _m_steps(statistics, @nospecialize(ps))
    out = ps
    for ((nk, fk), (f, stats, frozen)) in statistics
        frozen === :all && continue
        old = fk === nothing ? _subtree(out, nk) : _subtree(_subtree(out, nk), fk)
        new = m_step(f, stats, old, frozen)
        new === nothing && continue
        node = fk === nothing ? new : merge(_subtree(out, nk), NamedTuple{(fk,)}((new,)))
        out = merge(out, NamedTuple{(nk,)}((node,)))
    end
    return out
end

"""
    moment_statistics(store, g, ps, st) -> Dict

The moment statistics [`em_step`](@ref) uses, for a caller with its own M-step (a
parameterisation with constraints the factors' [`m_step`](@ref) do not know): a `Dict` from
`(node key, factor key)` (the factor key is `nothing` outside a cluster node) to
`(factor, stats::MomentStats, frozen)`, pooled over tied nodes and plate replicas. Only factors
with an `m_step` method are included. A plate row of cluster nodes whose replicas share their
structure is read from its stacked beliefs at once (`batched = false` takes every node alone).
The statistics of a weighted `Plate`'s replicas are multiplied by its weight.
"""
function moment_statistics(s::AbstractMessageStore, g::FactorGraph, @nospecialize(ps), @nospecialize(st); batched::Bool = true,
                           skip = (), visit = nothing)
    # internal, for `collapsed_em_step`: `skip` holds keys to leave out; `visit(fn, cluster, ps, belief, weight)` sees every cluster belief
    acc = Dict{Tuple{Symbol,Union{Symbol,Nothing}},Any}()      # (node key, factor key) => (factor, stats, frozen)
    W = _node_weights(g)
    covered = Set{Int}()
    pinned = _frozen_keys(g)                  # a key tied to a frozen factor is pinned for every node
    # plate rows of cluster nodes, or of factors whose batched beliefs are a one-factor cluster's
    # (`RegimeFactor`): their stacked beliefs, when the replicas share their structure
    for row in (batched ? _energy_rows(s, g) : _EnergyRow[])
        f1 = g.factors[first(row.fids)]
        alone = !(f1.factor isa ClusterFactor)
        psn = _subtree(ps, f1.params)
        (LenticulumCore.islearnable(f1.factor) && !(f1.params in pinned) && f1.freeze !== :all &&
            (!alone || _has_m_step(f1.factor, psn, LenticulumCore._freeze_paths(f1.freeze)))) || continue
        msgs = _row_messages(s, row)
        msgs === nothing && continue
        cs = [g.factors[i].factor for i in row.fids]
        B = factor_beliefs(cs, msgs, psn, _subtree(st, f1.params))
        B isa FrozenClusterBeliefs || continue
        if alone
            _push_stats!(acc, (f1.params, nothing), f1.factor, _scale!(_moment_stats(as_cluster(f1.factor), 1, cluster_form(f1.factor, psn), B), _node_weight(W, :factors, f1.id)),
                         LenticulumCore._freeze_paths(f1.freeze))
            union!(covered, row.fids)
            continue
        end
        c = cs[1]
        visit === nothing || visit(f1, c, psn, B, _node_weight(W, :factors, f1.id))
        for (i, f) in enumerate(c.factors)
            k = c.keys[i]
            (f1.params, k) in skip && continue
            LenticulumCore.islearnable(f) && !LenticulumCore.isfrozen(f) && _has_m_step(f, _subtree(psn, k), _inner_freeze(f1.freeze, k)) || continue
            _push_stats!(acc, (f1.params, k), f, _scale!(_moment_stats(c, i, cluster_form(f, _subtree(psn, k)), B), _node_weight(W, :factors, f1.id)), _inner_freeze(f1.freeze, k))
        end
        union!(covered, row.fids)
    end
    for fn in g.factors
        fn.id in covered && continue
        LenticulumCore.islearnable(fn.factor) || continue
        fn.params in pinned && continue
        fn.freeze === :all && continue
        psn, stn = _subtree(ps, fn.params), _subtree(st, fn.params)
        if fn.factor isa ClusterFactor
            c = fn.factor
            b = factor_belief(c, messages_into(s, g, fn.id), psn, stn)
            visit === nothing || visit(fn, c, psn, b, _node_weight(W, :factors, fn.id))
            for (i, f) in enumerate(c.factors)
                k = c.keys[i]
                (fn.params, k) in skip && continue
                LenticulumCore.islearnable(f) && !LenticulumCore.isfrozen(f) && _has_m_step(f, _subtree(psn, k), _inner_freeze(fn.freeze, k)) || continue
                F = cluster_form(f, _subtree(psn, k))
                _push_stats!(acc, (fn.params, k), f, _scale!(_moment_stats(c, i, F, b), _node_weight(W, :factors, fn.id)), _inner_freeze(fn.freeze, k))
            end
        elseif _has_m_step(fn.factor, psn, LenticulumCore._freeze_paths(fn.freeze))
            b = factor_belief(fn.factor, messages_into(s, g, fn.id), psn, stn)
            b isa FrozenClusterBelief || continue
            c = as_cluster(fn.factor)
            F = cluster_form(fn.factor, psn)
            _push_stats!(acc, (fn.params, nothing), fn.factor, _scale!(_moment_stats(c, 1, F, b), _node_weight(W, :factors, fn.id)),
                         LenticulumCore._freeze_paths(fn.freeze))
        end
    end
    return acc
end
"""
    m_step_signature(factor)

What of a factor besides its parameters enters its `m_step`'s minimiser (a fixed output
coefficient, say). Tied factors pool their statistics only when their signatures are equal;
`nothing` by default.
"""
m_step_signature(::Any) = nothing

function _push_stats!(acc, key, f, stats, frozen)
    if haskey(acc, key)
        isequal(m_step_signature(acc[key][1]), m_step_signature(f)) || throw(ArgumentError(
            "em_step: tied factors under :$(key[end] === nothing ? key[1] : key[end]) differ in fixed structure " *
            "($(m_step_signature(acc[key][1])) against $(m_step_signature(f))); one M-step cannot serve both"))
        acc[key] = (acc[key][1], _add!(acc[key][2], stats), acc[key][3])
    else
        acc[key] = (f, stats, frozen)
    end
end

# --- Stochastic EM (L20) -----------------------------------------------------------------

"""
    RunningStatistics(; decay = 0.7)

The averaged moment statistics of stochastic EM on minibatches, for [`em_step!`](@ref): step ``t``
mixes the batch's statistics in with rate ``\\gamma_t = t^{-\\mathrm{decay}}``,
``\\bar s_t = \\bar s_{t-1} + \\gamma_t(\\hat s_t - \\bar s_{t-1})`` (Cappé & Moulines 2009). The first
step takes its batch whole. `decay` must lie in ``(1/2, 1]``, so that ``\\sum\\gamma_t = \\infty`` and
``\\sum\\gamma_t^2 < \\infty``. A decay near 1/2 forgets the start sooner, one near 1 averages more.

Not safe to use from several tasks at once; give each task its own.
"""
mutable struct RunningStatistics
    const decay::Float64
    t::Int
    statistics::Dict{Tuple{Symbol,Union{Symbol,Nothing}},Any}
    function RunningStatistics(; decay::Real = 0.7)
        κ = Float64(decay)                                # the value used is the one checked
        0.5 < κ <= 1 || throw(ArgumentError("RunningStatistics: decay must lie in (1/2, 1] as a Float64; got $decay"))
        return new(κ, 0, Dict{Tuple{Symbol,Union{Symbol,Nothing}},Any}())
    end
end
Base.show(io::IO, r::RunningStatistics) = print(io, "RunningStatistics(decay = ", r.decay, ", after ", r.t, " steps)")

# a + γ(b − a) in new arrays, in the element type of the two
function _mix(a::MomentStats, b::MomentStats, γ)
    (a.channels == b.channels && a.dims == b.dims && length(a.n) == length(b.n)) || throw(ArgumentError(
        "em_step!: a batch has other channels or outcomes than the batches before it"))
    T = promote_type(eltype(a.n), eltype(b.n))
    mix(x, y) = x .+ T(γ) .* (y .- x)
    return MomentStats(a.channels, a.dims, mix(a.n, b.n), mix(a.m, b.m), mix(a.S, b.S))
end

"""
    em_step!(running::RunningStatistics, store, g, ps, st) -> ps′

One step of stochastic EM: the [`moment_statistics`](@ref) of the batch in `g` under the store's
messages are mixed into `running`, and the M-step maximises for the running average. Run inference on
the batch at `ps` first. Give the batch's plate the weight ``N/B`` (`Mycelium.plate!`), so that the
average stands for the ``N`` points of the dataset; every batch's graph must have the same learned
factors. Unlike [`em_step`](@ref), a step may increase the free energy. `running` is unchanged if the
batch does not fit it or the M-step throws.
"""
function em_step!(r::RunningStatistics, s::AbstractMessageStore, g::FactorGraph, @nospecialize(ps), @nospecialize(st))
    batch = moment_statistics(s, g, ps, st)
    new = empty(r.statistics)
    if r.t == 0
        merge!(new, batch)
    else
        keys(batch) == keys(r.statistics) || throw(ArgumentError(
            "em_step!: this batch learns $(sort!(collect(keys(batch)); by = string)), the batches before it " *
            "$(sort!(collect(keys(r.statistics)); by = string))"))
        γ = (r.t + 1)^(-r.decay)
        for (key, (f, stats, frozen)) in batch
            f0, stats0, _ = r.statistics[key]
            isequal(m_step_signature(f0), m_step_signature(f)) || throw(ArgumentError(
                "em_step!: the factor under $key differs in fixed structure from that of the batches before it"))
            new[key] = (f, _mix(stats0, stats, γ), frozen)
        end
    end
    out = _m_steps(new, ps)
    r.statistics, r.t = new, r.t + 1
    return out
end

# An extrapolated point can leave the domain (a covariance that is not positive definite); that is
# a rejected step. Anything else is an error and is not swallowed.
function _try_estep(estep, p)
    try
        return estep(p)
    catch err
        err isa Union{ArgumentError,DomainError,LinearAlgebra.PosDefException,LinearAlgebra.SingularException} || rethrow()
        return Inf
    end
end
function _try_mstep(mstep, s, g, p, st)
    try
        return mstep(s, g, p, st)
    catch err
        err isa Union{DomainError,LinearAlgebra.PosDefException,LinearAlgebra.SingularException} || rethrow()
        return nothing
    end
end

# A history starts at its first energy's type and widens if a later E-step is wider.
function _push_energy!(Fs, F)
    T = promote_type(eltype(Fs), typeof(F))
    out = T === eltype(Fs) ? Fs : T[Fs...]
    push!(out, F)
    return out
end

"""
    fit_em(g, ps, st; schedule, sweeps = 2, iters = 100, tol = 1e-8, store = nothing, accelerate = false,
           mstep = em_step) -> (ps, Fs, store)

Expectation maximisation on `g`: `sweeps` sweeps of `schedule` (the E-step; exact when every
learned factor is in a cluster node on a forest), the free energy, then [`em_step`](@ref), until
the free energy changes by less than `tol` or `iters` steps. Returns the parameters, the free energy
before each M-step and, last, at the returned parameters (non-increasing for exact beliefs), and the
store, holding the messages at the returned parameters. A warm `store` is reused.

With `accelerate = true` each step is a SQUAREM cycle (Varadhan & Roland 2008, scheme S3): two EM
steps θ₁ = M(θ₀), θ₂ = M(θ₁), the extrapolation θ′ = θ₀ − 2αr + α²v with r = θ₁ − θ₀, v = θ₂ − 2θ₁ + θ₀,
α = −‖r‖/‖v‖ (at most −1), then one EM step from θ′; a cycle whose free energy exceeds θ₀'s falls back
to θ₂. EM converges slowly when a latent variable is almost determined by the parameters (a switch
with small noise feeding a sum: each M-step moves the offsets by little), and the extrapolation
takes the long steps EM will not (`em.md`). `Fs` then holds one entry per cycle.

`mstep(store, g, ps, st) -> ps′` replaces [`em_step`](@ref), for a parameterisation with
constraints the factors' `m_step`s do not know (built on [`moment_statistics`](@ref)); it must
return parameters of the same tree shape.

`fit_em` is the wrapper of the problem/cache form: `fit_em(g, ps, st; kw...) =
solve(EMProblem(g, ps, st), EM(schedule; sweeps, accelerate, mstep); iters, tol, store)`, with
the same return value.
"""
function fit_em(g::FactorGraph, ps, st; schedule, sweeps::Int = 2, iters::Int = 100, tol::Real = 1e-8,
                store = nothing, accelerate::Bool = false, mstep = em_step)
    return solve(EMProblem(g, ps, st),
        EM(schedule; sweeps = sweeps, accelerate = accelerate, mstep = mstep);
        iters = iters, tol = tol, store = store)
end

# --- The problem/cache form of EM (Q11c, C9) --------------------------------
#
# `init`, `solve!`, `solve` and `step!` are CommonSolve's verbs (not re-exported); `reinit!` is Mycelium's. `init` holds the store, the learnable keys (computed at `init` and again when `reinit!` changes the parameters, not
# per call), the energy history (the same growing vector `fit_em` used: it starts at `Union{}[]`
# and widens by promotion, so the returned `Fs` keeps its type), and the current parameters (the
# acceleration's flat vectors stay locals, as in `fit_em`). `step!` is one iteration of `fit_em`'s loop body; `solve!` runs
# the loop to convergence with `fit_em`'s rule, including its final E-step when the iteration
# budget runs out unconverged — so `step!` k times on a cache with `iters = k` is
# `fit_em(...; iters = k)`, and `solve!(init(...))` is `fit_em(...)` bitwise.

"""
    EMProblem(g, ps, st)

Expectation maximisation on `g` from parameters `ps` and states `st`: the problem [`init`](@ref)
and [`solve!`](@ref) take, with an [`EM`](@ref) algorithm. `solve(EMProblem(g, ps, st), alg;
kw...)` is [`fit_em`](@ref).
"""
struct EMProblem{G,P,S}
    g::G
    ps::P
    st::S
end

"""
    EM(schedule; sweeps = 2, accelerate = false, mstep = em_step)

The EM algorithm of [`fit_em`](@ref): `sweeps` sweeps of `schedule` per E-step, SQUAREM
acceleration when `accelerate = true`, and `mstep(store, g, ps, st) -> ps′` as the M-step
([`em_step`](@ref) by default). Fewer than one sweep raises `ArgumentError`.
"""
struct EM{S,M}
    schedule::S
    sweeps::Int
    accelerate::Bool
    mstep::M
end
function EM(schedule; sweeps::Int = 2, accelerate::Bool = false, mstep = em_step)
    sweeps >= 1 || throw(ArgumentError("EM needs at least one sweep per E-step"))
    return EM(schedule, sweeps, accelerate, mstep)
end

"""
    EMCache

The cache `init(EMProblem(g, ps, st), EM(...); iters, tol, store)` builds: the message store,
the algorithm, the learnable keys (recomputed by `reinit!` with new parameters), the energy history, the current parameters,
and the current factor state in `cache.st`. A rejected SQUAREM trial restores that state. [`step!`](@ref) runs one
iteration of the loop, [`solve!`](@ref) the whole loop, and [`reinit!`](@ref) replaces the data
for another run.

Not safe to use from several tasks at once; give each task its own.
"""
mutable struct EMCache{G,A,S}
    g::G
    alg::A
    st
    store::S                 # any store `sweep!` and `scalar_free_energy` accept, as `fit_em`'s was
    iters::Int
    tol::Real
    ps
    Fs
    lkeys::Tuple
    iter::Int
    converged::Bool
    finalized::Bool
end

# The E-step of `fit_em`'s loop body, on the cache's store: `sweeps` sweeps, then the free energy.
function _em_estep(cache::EMCache, θ)
    st = cache.st
    for _ in 1:cache.alg.sweeps
        _, st = sweep!(cache.store, cache.g, cache.alg.schedule, θ, st)
    end
    F, cache.st = LenticulumCore.scalar_free_energy(cache.store, cache.g, θ, st)
    return F
end

# The subtrees of the learnable nodes, flattened: `fit_em` extrapolates only those (flattening
# the whole tree compiles code the size of the graph for every new tree type, I20).
_em_learned(cache::EMCache, p) = NamedTuple{cache.lkeys}(map(k -> getfield(p, k), cache.lkeys))

# The SQUAREM extrapolation leaf by leaf, not on one flat vector (Q37): a flat vector widens a
# Float32 leaf next to a Float64 one, and concatenating a host leaf and a device leaf
# scalar-indexes. The step length α comes from norms summed over the leaves; each leaf is then
# extrapolated by broadcasting, on its own device, with α in its own element type. A leaf neither
# M-step changed (a frozen factor in a learnable cluster) is returned as it was. The norms are
# scaled by each leaf's largest entry, as `LinearAlgebra.norm` does, and `v` is taken as
# (θ₂ − θ₁) − r, not θ₂ − 2θ₁ + θ₀: squares of tiny or huge parameters, and 2θ₁, would underflow or
# overflow where the norms do not (review of Q37, Codex 1 and 2).
_sq_map(f, x::Union{NamedTuple,Tuple}, ys...) = map((a, bs...) -> _sq_map(f, a, bs...), x, ys...)
_sq_map(f, x, ys...) = f(x, ys...)
_sq_norm(x::Union{NamedTuple,Tuple}) = foldl(hypot, map(_sq_norm, values(x)); init = false)
_sq_norm(x::Number) = abs(x)
function _sq_norm(x::AbstractArray{<:Number})
    isempty(x) && return false
    m = maximum(abs, x)                       # reduced on the leaf's device
    (iszero(m) || !isfinite(m)) && return m
    return m * sqrt(sum(abs2, x ./ m))
end
_sq_norm(x) = false
_sq_r(x0, x1) = x0 isa Union{Number,AbstractArray{<:Number}} ? x1 .- x0 : nothing
_sq_v(x0, x1, x2) = x0 isa Union{Number,AbstractArray{<:Number}} ? (x2 .- x1) .- (x1 .- x0) : nothing
function _sq_leaf(x0, r, v, α)
    x0 isa Union{Number,AbstractArray{<:Number}} || return x0
    iszero(r) && iszero(v) && return x0
    a = convert(float(real(eltype(x0))), α)
    return x0 .- 2a .* r .+ a^2 .* v
end

# The messages of a `MessageStore`, kept to put back after a rejected extrapolation (Q37). The
# sweeps replace stored beliefs and never change one in place, so copying the vectors that hold
# them is enough. Another store type is not restored. An `AndersonSchedule`'s memory for the store
# is put back with it (its entries are replaced, never changed in place), so the next sweep mixes
# with the plain steps' history, as plain EM's would (review of Q37, Codex 5).
_em_snapshot(s::MessageStore) =
    (map(m -> (copy(m.beliefs), copy(m.iterations), copy(m.blocks)), (s.to_variable, s.to_factor)), s.iteration)
_em_snapshot(s) = nothing
function _em_restore!(s::MessageStore, snap::Tuple)
    for (m, (b, it, bl)) in zip((s.to_variable, s.to_factor), snap[1])
        copyto!(m.beliefs, b); copyto!(m.iterations, it); copyto!(m.blocks, bl)
    end
    s.iteration = snap[2]
    return s
end
_em_restore!(s, snap) = s
_em_schedule_snapshot(sched, s) = nothing
_em_schedule_snapshot(sched::Mycelium.AndersonSchedule, s::MessageStore) =
    (mem = get(sched.memory, s, nothing); mem === nothing ? nothing :
        (mem.layout, mem.w, copy(mem.X), copy(mem.G), mem.restarts))
_em_schedule_restore!(sched, s, snap) = sched
function _em_schedule_restore!(sched::Mycelium.AndersonSchedule, s::MessageStore, snap)
    if snap === nothing
        delete!(sched.memory, s)
    else
        sched.memory[s] = Mycelium._AndersonMemory(snap...)
    end
    return sched
end

"""
    init(problem::EMProblem, alg::EM; iters = 100, tol = 1e-8, store = nothing) -> EMCache

Build the EM cache for `problem` run by `alg`: the store (`MessageStore(g)` when `store` is
`nothing`, the caller's store — a warm start — otherwise), `iters` and `tol`, the current
parameters, the nonnegative iteration budget (a negative value raises `ArgumentError`), the learnable keys computed once, and the energy history (a fresh `Union{}[]`).
"""
function init(prob::EMProblem, alg::EM; iters::Int = 100, tol::Real = 1e-8, store = nothing)
    iters >= 0 || throw(ArgumentError("EM iters must be nonnegative"))
    g, ps, st = prob.g, prob.ps, prob.st
    _check_parameter_keys(g, ps)
    s = store === nothing ? MessageStore(g) : store
    return EMCache(g, alg, st, s, iters, tol, ps, Union{}[], _learnable_keys(g, ps), 0, false, false)
end

# `haskey` on the distinct keys, not per node: on a plate's tree that is O(nodes × keys) (I20).
_node_frozen(fn) = fn.freeze === :all || LenticulumCore.isfrozen(fn.factor) ||
    (fn.factor isa ClusterFactor && all(i -> !LenticulumCore.islearnable(fn.factor.factors[i]) ||
        LenticulumCore.isfrozen(fn.factor.factors[i]) ||
        _inner_freeze(fn.freeze, fn.factor.keys[i]) === :all, eachindex(fn.factor.factors)))

# A parameter key shared by a frozen factor and a learnable one stays as it is: `isfrozen` pins
# the factor's parameters, and tied nodes share them (review of Q30b, Codex).
_frozen_keys(g) = Set{Symbol}(fn.params for fn in g.factors if LenticulumCore.isfrozen(fn.factor))
function _learnable_keys(g, ps)
    pinned = _frozen_keys(g)
    return Tuple(filter(k -> haskey(ps, k) && !(k in pinned),
        unique(fn.params for fn in g.factors if LenticulumCore.islearnable(fn.factor) && !_node_frozen(fn))))
end

"""
    step!(cache::EMCache) -> cache

One iteration of `fit_em`'s loop: the E-step (the free energy at the current parameters, pushed
onto the history), the convergence check (`|ΔF| < tol`; a rise is not convergence), then the
M-step — `alg.mstep` directly, or the SQUAREM cycle when `alg.accelerate`. When the iteration
budget `iters` is exhausted unconverged, the final E-step of `fit_em` (the one that makes the
returned store and `Fs[end]` belong to the returned parameters) runs in the same call, once.
After convergence `step!` does nothing.
"""
function step!(cache::EMCache)
    cache.converged && return cache
    if cache.iter >= cache.iters
        # `fit_em`'s post-loop E-step, when the budget runs out unconverged
        if !cache.finalized
            cache.Fs = _push_energy!(cache.Fs, _em_estep(cache, cache.ps))
            cache.finalized = true
        end
        return cache
    end
    s, g, alg = cache.store, cache.g, cache.alg
    ps = cache.ps
    F = _em_estep(cache, ps)
    cache.Fs = _push_energy!(cache.Fs, F)
    cache.iter += 1
    # |ΔF| < tol: with approximate beliefs F can rise, and a rise is not convergence (review of
    # 2026-11-05, Mistral)
    if length(cache.Fs) >= 2 && abs(cache.Fs[end - 1] - F) < cache.tol
        cache.converged = true
        return cache
    end
    if !alg.accelerate
        cache.ps = alg.mstep(s, g, ps, cache.st)
    else
        p1 = alg.mstep(s, g, ps, cache.st); _em_estep(cache, p1)
        p2 = alg.mstep(s, g, p1, cache.st)
        θ0, θ1, θ2 = _em_learned(cache, ps), _em_learned(cache, p1), _em_learned(cache, p2)
        r = _sq_map(_sq_r, θ0, θ1)
        v = _sq_map(_sq_v, θ0, θ1, θ2)
        nv = _sq_norm(v)
        if iszero(nv)
            cache.ps = p2
        else
            α = min(-_sq_norm(r) / nv, -one(nv))
            # the plain step's messages, put back when the cycle falls back to θ₂: with E-steps
            # that do not converge, the next M-step would otherwise see the extrapolated point's
            # cavities (Q37)
            snap, ssnap = _em_snapshot(s), _em_schedule_snapshot(alg.schedule, s)
            accepted_state = cache.st
            cache.st = deepcopy(accepted_state)
            pext = merge(ps, _sq_map((x0, ri, vi) -> _sq_leaf(x0, ri, vi, α), θ0, r, v))
            Fext = _try_estep(θ -> _em_estep(cache, θ), pext)
            pnew = isfinite(Fext) ? _try_mstep(alg.mstep, s, g, pext, cache.st) : nothing
            Fnew = pnew === nothing ? Fext : _try_estep(θ -> _em_estep(cache, θ), pnew)
            if pnew !== nothing && isfinite(Fnew) && Fnew <= F
                cache.ps = pnew
            else                                        # the extrapolation went uphill: plain EM
                cache.ps = p2
                cache.st = accepted_state
                _em_restore!(s, snap)
                _em_schedule_restore!(alg.schedule, s, ssnap)
            end
        end
    end
    if !cache.converged && cache.iter >= cache.iters
        cache.Fs = _push_energy!(cache.Fs, _em_estep(cache, cache.ps))
        cache.finalized = true
    end
    return cache
end

"""
    solve!(cache::EMCache) -> (ps, Fs, store)

Run EM to convergence — `step!` until the free energy changes by less than `tol` or the budget
`iters` is used, with `fit_em`'s final E-step when not converged — and return the parameters,
the free-energy history and the store holding the messages at the returned parameters.
"""
function solve!(cache::EMCache)
    while !(cache.converged || (cache.iter >= cache.iters && cache.finalized))
        step!(cache)
    end
    return cache.ps, cache.Fs, cache.store
end

"""
    reinit!(cache::EMCache; ps = cache.ps, st = cache.st, reset::Bool = true) -> cache

Replace the cache's data for another EM run on the same graph: the loop state (the energy
history, the iteration count, the flags) is reset, and with `reset = true` (the default) the
store's messages are cleared too ([`reset!`](@ref) keeps the pins); `reset = false` keeps them
as a warm start, as `fit_em`'s `store` keyword does. `reset = true` needs a store with a
`reset!` method. After a `step!` that threw (an M-step's error, say), the cache's state is that of
the iteration in progress: `reinit!` it before solving again.
"""
function reinit!(cache::EMCache; ps = cache.ps, st = cache.st, reset::Bool = true)
    reset && (reset!(cache.store); Mycelium._forget!(cache.alg.schedule, cache.store))
    # the learnable keys follow the parameter tree (Codex's review of Q11c, finding 3)
    ps === cache.ps || (cache.lkeys = _learnable_keys(cache.g, ps))
    cache.ps = ps
    cache.st = st
    cache.Fs = Union{}[]
    cache.iter = 0
    cache.converged = false
    cache.finalized = false
    return cache
end

Adapt.adapt_structure(to, s::MomentStats) = MomentStats(s.channels, s.dims,
    Adapt.adapt(to, s.n), Adapt.adapt(to, s.m), Adapt.adapt(to, s.S))
