# ---------------------------------------------------------------------------
# Collapsed M-steps (S3): EM with some continuous variables integrated out.
#
# An intermediate u that a switch of small noise sets and a sum reads is pinned to the current offset, so the
# M-step of `em_step`, which holds the belief of u, moves the offset by little. Given the assignment a
# of the discrete variables everything is linear and Gaussian, so u can be integrated out first. With the residuals of
# the factors that touch u stacked as r = A_u u + A_o o − C_a, o the other variables, the integral over u is
# ½ (A_o o − C_a)ᵀ M (A_o o − C_a) + const, M = Q⁻¹ − Q⁻¹ A_u (A_uᵀ Q⁻¹ A_u)⁺ A_uᵀ Q⁻¹,
# and the constant does not depend on the offsets C. The M-step for all offsets together is one least-squares
# problem over the assignments, weighted by their posterior masses.
#
# See `collapsed_em.md`.
# ---------------------------------------------------------------------------

"""
    offset_parameters(factor, ps, C, n, frozen) -> ps′

The parameters of `factor` with the offsets `C` (its `cluster_form`'s, a column per outcome) and, where they are
learned, the outcome weights that belong to the masses `n`. A factor type that [`collapsed_em_step`](@ref)
may learn implements it together with [`learns_offsets`](@ref) and [`learns_only_offsets`](@ref); Lenticulum does so for its linear and
switching factors.
"""
function offset_parameters end
"""
    learns_offsets(factor, frozen) -> Bool

Whether the offsets of `factor` are parameters and not frozen by the paths `frozen`. `false` by default.
"""
learns_offsets(factor, frozen) = false
"""
    learns_only_offsets(factor, frozen) -> Bool

Whether `factor` learns nothing besides offsets and outcome weights under the paths `frozen`: no coefficient, no noise.
"""
learns_only_offsets(factor, frozen) = frozen === :all || !LenticulumCore.islearnable(factor) || LenticulumCore.isfrozen(factor)

# One cluster node of the model: which of its variables are integrated out, and its factors' keys and freezes.
_fixed_factor(f, frozen) = frozen === :all || !LenticulumCore.islearnable(f) || LenticulumCore.isfrozen(f)
_frozen_paths_of(fn, c, i) = _inner_freeze(fn.freeze, c.keys[i])

# The internal continuous variables of `fn`'s cluster to integrate out. By default those between two factors or more that
# learn nothing but offsets and weights: then the collapsed step leaves no parameter out.
function _collapsed_variables(fn, c::ClusterFactor, integrate)
    internal = [v for v in c.continuous if !(v in c.boundary)]
    integrate === :auto || return [v for v in internal if v in integrate]
    return filter(internal) do v
        fs = [i for i in eachindex(c.factors) if any(p -> p.second === v, c.wiring[i])]
        length(fs) >= 2 && all(i -> learns_only_offsets(c.factors[i], _frozen_paths_of(fn, c, i)), fs) &&
            any(i -> learns_offsets(c.factors[i], _frozen_paths_of(fn, c, i)), fs)
    end
end

# The normal equations G Δ = h of the change of all learned offsets, over every node; `blocks[key]` is
# the range of a key's offsets (m × K, column by column) and `n[key]` its outcome masses.
mutable struct _CollapsedSystem{T}
    const keys::Vector{Tuple{Symbol,Symbol}}
    const factor::Dict{Tuple{Symbol,Symbol},Any}             # key => (factor, frozen, C)
    const range::Dict{Tuple{Symbol,Symbol},UnitRange{Int}}
    const n::Dict{Tuple{Symbol,Symbol},Vector{T}}
    G::Matrix{T}
    h::Vector{T}
end

# The belief per assignment, pooled over the replicas of a stacked belief: the masses, and the mass-weighted sums of
# the means of the variables `vs`, stacked.
function _assignment_moments(b, c::ClusterFactor, vs)
    b = _host_belief(b)
    q = reshape(b.q, length(b.assignments), :)
    nA, N = size(q)
    rows = map(vs) do v
        haskey(b.points, v) || return b.M[b.offset[v], :]
        P = b.points[v]
        return repeat(reshape(P, :, N); inner = (1, nA))
    end
    X = isempty(rows) ? zeros(eltype(q), 0, nA * N) : reduce(vcat, rows)
    W = reshape(X .* vec(q)', size(X, 1), nA, N)
    return vec(sum(q; dims = 2)), reshape(sum(W; dims = 3), size(X, 1), nA)
end

# Adds one node (or a plate row's nodes, `b` stacked) to the system.
function _add_collapsed!(sys::_CollapsedSystem{T}, fn, c::ClusterFactor, psn, b, weight, us) where {T}
    touched(i) = any(p -> p.second in us, c.wiring[i])
    is = [i for i in eachindex(c.factors) if touched(i) || (fn.params, c.keys[i]) in sys.keys]
    forms = [Adapt.adapt(Array, cluster_form(c.factors[i], _subtree(psn, c.keys[i]))) for i in is]
    wirings = [Dict(c.wiring[i]) for i in is]
    ms = [size(F.C, 1) for F in forms]
    rows = _ranges(ms)
    vs = unique(w[ch] for (F, w) in zip(forms, wirings) for ch in keys(F.A))
    os = [v for v in vs if !(v in us)]
    uv = [v for v in vs if v in us]
    n, X = _assignment_moments(b, c, os)
    n, X = n .* T(weight), X .* T(weight)
    cols(w) = (r = _ranges([c.dims[v] for v in w]); Dict(zip(w, r)))
    oc, uc = cols(os), cols(uv)
    kcol = [_switch_columns(c, F, w, b.assignments) for (F, w) in zip(forms, wirings)]
    ks = [(fn.params, c.keys[i]) for i in is]
    varies = [ndims(F.Q) == 3 || any(a -> ndims(a) == 3, values(F.A)) for F in forms]
    pieces = Dict{Vector{Int},Any}()
    for a in eachindex(n)
        n[a] > 0 || continue
        sig = [varies[j] ? kcol[j][a] : 0 for j in eachindex(is)]
        # whitened and with u projected out: P r̃ has the metric M, r̃ = L⁻¹ r, L Lᵀ = Q
        L, Ao = get!(pieces, sig) do
            _projected(forms, wirings, rows, oc, uc, [max(s, 1) for s in sig], T)
        end
        C = reduce(vcat, [F.C[:, kcol[j][a]] for (j, F) in enumerate(forms)]; init = T[])
        r = Ao * X[:, a] .- n[a] .* (L * C)                    # Σ over the replicas of q (P r̃)
        ℓ = [j for j in eachindex(is) if haskey(sys.range, ks[j])]
        at(j) = (m = ms[j]; sys.range[ks[j]][((kcol[j][a] - 1) * m + 1):(kcol[j][a] * m)])
        for j in ℓ
            sys.h[at(j)] .+= L[:, rows[j]]' * r
            for i in ℓ
                sys.G[at(j), at(i)] .+= n[a] .* (L[:, rows[j]]' * L[:, rows[i]])
            end
        end
        for j in eachindex(is)
            haskey(sys.n, ks[j]) && (sys.n[ks[j]][kcol[j][a]] += n[a])
        end
    end
    return sys
end
_ranges(ds) = (o = cumsum([0; ds]); [(o[i] + 1):o[i + 1] for i in eachindex(ds)])

# P L⁻¹ and P L⁻¹ A_o for one combination of outcomes, P the projector orthogonal to the range of L⁻¹ A_u
function _projected(forms, wirings, rows, oc, uc, k, ::Type{T}) where {T}
    m = sum(length, rows; init = 0)
    Li, Ao, Au = zeros(T, m, m), zeros(T, m, sum(length, values(oc); init = 0)), zeros(T, m, sum(length, values(uc); init = 0))
    at(a, k) = ndims(a) == 3 ? a[:, :, k] : a
    for (j, F) in enumerate(forms)
        isempty(rows[j]) && continue
        W = Matrix(inv(LinearAlgebra.cholesky(LinearAlgebra.Symmetric(T.(at(F.Q, k[j])))).L))
        Li[rows[j], rows[j]] .= W
        for (ch, A) in pairs(F.A)
            v = wirings[j][ch]
            B, r = haskey(uc, v) ? (Au, uc[v]) : (Ao, oc[v])
            B[rows[j], r] .+= W * at(A, k[j])
        end
    end
    U, s, _ = LinearAlgebra.svd(Au)
    keep = s .> maximum(s; init = zero(T)) * eps(T) * max(size(Au)...)
    U = U[:, keep]
    P(B) = B .- U * (U' * B)
    return P(Li), P(Ao)
end

"""
    collapsed_em_step(store, g, ps, st; integrate = :auto) -> ps′

One step of EM in which continuous variables inside the cluster nodes are integrated out, given the assignment of the
discrete variables: the M-step for the offsets of all factors that touch them is one joint least-squares problem, and their outcome
weights are the masses. [`em_step`](@ref) holds the belief of such a variable instead, and is very slow where a parameter almost fixes it:
a switch with small noise whose output enters a sum. All other factors are
learned as in `em_step`.

`integrate` names variables inside the clusters (template names for a plate's clusters). The coefficients and the noise of
the factors that touch them, and of factors tied to those, are **not** learned in this step; alternate with `em_step` if they are to
be. The default takes the internal variables between factors that learn nothing but offsets and weights
([`learns_only_offsets`](@ref)), so that nothing is left out; without such a variable this is `em_step`.

Pass it to [`fit_em`](@ref) as `mstep = collapsed_em_step`. It removes the slowness that comes from small switch noise, not the one that comes from
overlapping states; `accelerate = true` helps with that. With exact beliefs the free energy does not increase.
"""
function collapsed_em_step(s::AbstractMessageStore, g::FactorGraph, @nospecialize(ps), @nospecialize(st); integrate = :auto)
    integrate === :auto || integrate isa Symbol && (integrate = (integrate,))
    pinned = _frozen_keys(g)
    nodes = [fn for fn in g.factors if fn.factor isa ClusterFactor && LenticulumCore.islearnable(fn.factor) &&
             !(fn.params in pinned) && fn.freeze !== :all]
    us = Dict(fn.id => _collapsed_variables(fn, fn.factor, integrate) for fn in nodes)
    integrate === :auto || foreach(integrate) do v
        any(u -> v in u, values(us)) || throw(ArgumentError(
            "collapsed_em_step: no learned cluster node has an internal continuous variable :$v"))
    end
    sys = _collapsed_system(nodes, us, ps)
    isempty(sys.keys) && return em_step(s, g, ps, st)
    out = _m_steps(moment_statistics(s, g, ps, st; skip = Set{Any}(sys.keys),
        visit = (fn, c, psn, b, w) -> _add_collapsed!(sys, fn, c, psn, b, w, us[fn.id])), ps)
    Δ = LinearAlgebra.pinv(LinearAlgebra.Symmetric(sys.G)) * sys.h     # directions the data do not see keep their values
    for key in sys.keys
        haskey(sys.n, key) || continue
        nk, fk = key
        f, frozen, C = sys.factor[key]
        haskey(sys.range, key) && (C = C .+ reshape(Δ[sys.range[key]], size(C)))
        node = _subtree(out, nk)
        new = offset_parameters(f, _subtree(node, fk), C, sys.n[key], frozen)
        out = merge(out, NamedTuple{(nk,)}((merge(node, NamedTuple{(fk,)}((new,))),)))
    end
    return out
end

function _collapsed_system(nodes, us, ps)
    keys_ = Tuple{Symbol,Symbol}[]
    for fn in nodes, (i, k) in enumerate(fn.factor.keys)
        any(p -> p.second in us[fn.id], fn.factor.wiring[i]) && !((fn.params, k) in keys_) && push!(keys_, (fn.params, k))
    end
    factor, sizes = Dict{Tuple{Symbol,Symbol},Any}(), Pair{Tuple{Symbol,Symbol},Int}[]
    T = Float32
    for fn in nodes, (i, k) in enumerate(fn.factor.keys)
        key = (fn.params, k)
        key in keys_ && !haskey(factor, key) || continue
        f, frozen = fn.factor.factors[i], _frozen_paths_of(fn, fn.factor, i)
        F = cluster_form(f, _subtree(_subtree(ps, fn.params), k))
        T = promote_type(T, eltype(F.C), eltype(F.Q), map(eltype, values(F.A))...)
        factor[key] = (f, frozen, Array(F.C))
        !_fixed_factor(f, frozen) && learns_offsets(f, frozen) && push!(sizes, key => length(F.C))
    end
    ranges = Dict(zip(first.(sizes), _ranges(last.(sizes))))
    n = Dict(key => zeros(T, size(C, 2)) for (key, (f, frozen, C)) in factor if !_fixed_factor(f, frozen) && applicable(offset_parameters, f, nothing, C, T[], frozen))
    d = sum(last, sizes; init = 0)
    return _CollapsedSystem{T}(keys_, factor, ranges, n, zeros(T, d, d), zeros(T, d))
end
