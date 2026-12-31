# ---------------------------------------------------------------------------
# How far rounding can have moved the Gaussian beliefs of one tree sweep (LP-129): an estimate read
# off the stored messages, which decides whether the report may call the marginals exact.
# See `rounding.md`.
# ---------------------------------------------------------------------------

# Above this estimate a tree sweep is not reported as exact: a mean moved by this many of its own
# standard deviations, or a covariance by this fraction.
const _ROUNDING_TOL = 1e-2

# Set while a one-sweep schedule runs: a sweep that sees its own digits go (the parallel chain) says so here.
const _SWEEP_LOST = Base.ScopedValues.ScopedValue{Union{Nothing,Threads.Atomic{Bool}}}(nothing)

# Why rounding forbids calling the sweep exact, or `nothing`; it also warns, once per graph.
function _rounding_reason(s::MessageStore, g::FactorGraph, lost::Bool, chain = BitSet())
    mean, cov, v = _rounding(s, g, chain)
    ok = mean <= _ROUNDING_TOL && cov <= _ROUNDING_TOL
    ok && !lost && return nothing
    why = ok ? "the parallel chain lost digits to rounding" :
        "rounding may have moved the beliefs around variable :$(g.variables[v].name) (estimated error: \
         $(round(mean; sigdigits = 2)) standard deviations in a mean, $(round(cov; sigdigits = 2)) relative in a covariance)"
    # the parallel chain has given its own warning
    ok || @warn "$why. Very small noise beside large uncertainty or large values does this; the marginals are not \
        reported as exact. `kalman_smoother` or a wider number type helps." _id = Symbol(:rounding_, objectid(g)) maxlog = 1
    return why
end

# A message in canonical form, in Float64: information, precision, a basis of its flat directions
# (`nothing`: none), whether it is an extended Gaussian, eps of its own number type, and its own estimates.
const _RoundingPart = @NamedTuple{η::Vector{Float64}, Λ::Matrix{Float64}, F::Union{Nothing,Matrix{Float64}},
                                  split::Bool, ε::Float64, own::NTuple{2,Float64}}

# `nothing`: carries no information; `missing`: not a Gaussian this estimate reads.
_rounding_part(b) = missing
_rounding_part(::Nothing) = nothing
_rounding_part(::LenticulumCore.TrivialBelief) = nothing
function _rounding_part(b::GaussianBelief)
    Λ, η = _primal_array(b.Λ), _primal_array(b.η)
    ε = _rounding_eps(eltype(Λ), eltype(η))
    ε === nothing && return missing
    all(iszero, Λ) && return nothing
    b.improper && return missing                          # its flat directions are not stored
    Λ, η = _matrix(Float64, Λ), _vector(Float64, η)
    return _RoundingPart((η, Λ, nothing, false, ε, _rounding_of(η, Λ, false, ε)))
end
function _rounding_part(b::LenticulumCore.ExtendedGaussian)
    ε = _rounding_eps(eltype(b.Σ), eltype(b.μ))
    ε === nothing && return missing
    Σ, D = _matrix(Float64, _primal_array(b.Σ)), _matrix(Float64, _primal_array(b.D))
    μ = _vector(Float64, _primal_array(b.μ))
    n, k = size(D)
    k == n && return nothing
    t = LinearAlgebra.tr(Σ)
    t > 0 || return missing                               # hard wherever it is not flat
    if n - k == 1                                         # Σ = t uuᵀ, so Σ⁺ = uuᵀ/t
        Λ = Σ ./ t^2; κ = 1.0
    else
        # Σ⁺ = (Σ + s DDᵀ)⁻¹ − DDᵀ/s for any s > 0: D is orthonormal and Σ vanishes on it
        s = t / (n - k); P = D * D'
        C = LenticulumCore._small_cholesky_sym(Σ .+ s .* P; check = false)
        LinearAlgebra.issuccess(C) || return missing      # a hard direction has no precision to read
        Λ = inv(C)
        κ = 1 / (t * LinearAlgebra.tr(Λ))
        Λ = Λ .- P ./ s
    end
    η = Λ * μ
    q = sqrt(maximum(i -> Λ[i, i], 1:n) * sum(abs2, μ))
    return _RoundingPart((η, Λ, k == 0 ? nothing : D, true, ε, (n * ε * q / sqrt(κ), n * ε / κ)))
end
_primal_array(x) = _host_values(LenticulumCore.stop_gradient(x))
_rounding_eps(Ts...) = (T = promote_type(Ts...); T <: Union{Float16,Float32,Float64} ? Float64(eps(T)) : nothing)

# The estimates for the Gaussian with information η and precision Λ: the error of its mean, in its own
# standard deviations, and of its covariance, relative. κ is the fraction of a precision that is left
# once the other coordinates are eliminated, 1 / (Λᵢᵢ (Λ⁻¹)ᵢᵢ); read off the inverse, since the pivots of
# one elimination order can be far larger. A sum of precisions rounds each entry against its own
# diagonal; a split by eigenvalues (extended Gaussians) rounds against the largest precision (`split`),
# and there κ is within a factor n of the smallest eigenvalue over the largest. The mean x solves Λx = η with
# a residual of ε times the size of the terms of Λx: q = (Σᵢ Λᵢᵢ xᵢ²)^½ measures them, in standard deviations, also
# where x is long in a direction of little precision and its Mahalanobis length is not.
function _rounding_of(η, Λ, split::Bool, ε)
    n = length(η)
    C = LenticulumCore._small_cholesky_sym(Λ; check = false)
    LinearAlgebra.issuccess(C) || return (Inf, Inf)
    S = inv(C)
    κ = split ? 1 / (maximum(i -> Λ[i, i], 1:n) * LinearAlgebra.tr(S)) : 1 / maximum(i -> Λ[i, i] * S[i, i], 1:n)
    x = S * η
    q = sqrt(split ? maximum(i -> Λ[i, i], 1:n) * sum(abs2, x) : sum(i -> Λ[i, i] * abs2(x[i]), 1:n))
    return (n * ε * q / sqrt(κ), n * ε / κ)
end

# The worst estimates over the products formed when the messages `parts`, without the one at `skip`, are
# multiplied one at a time. A sum of plain Gaussians only adds precisions: of those the last sum counts, the one
# that is solved. A product with an extended Gaussian goes through a split, which drops what is below its
# rank tolerance, so each of those counts.
function _rounding_product(parts::Vector{_RoundingPart}, skip::Int)
    i = skip == 1 ? 2 : 1; last = skip == length(parts) ? skip - 1 : length(parts)
    p = parts[i]
    i == last && return p.own
    n = length(p.η)
    η, Λ, ε, split, count = copy(p.η), copy(p.Λ), p.ε, p.split, 1
    P = p.F === nothing ? nothing : p.F * p.F'
    worst = (0.0, 0.0)
    for k in i+1:last
        k == skip && continue
        p = parts[k]
        length(p.η) == n || return worst                  # the product itself refuses these
        η .+= p.η; Λ .+= p.Λ; ε = max(ε, p.ε); split |= p.split; count += 1
        P = P === nothing || p.F === nothing ? nothing : P + p.F * p.F'
        split || k == last || continue
        flat = P === nothing ? nothing : _common_flat(P, count, n * ε)
        flat === nothing && (P = nothing)
        e = _rounding_of(η, flat === nothing ? Λ : Λ .+ maximum(i -> Λ[i, i], 1:n) .* flat, split, ε)
        worst = (max(worst[1], e[1]), max(worst[2], e[2]))
    end
    return worst
end
# The projector on the directions that all `count` messages leave flat, from the sum `P` of their projectors.
function _common_flat(P, count, nε)
    E = LinearAlgebra.eigen(LinearAlgebra.Symmetric(P))
    flat = E.vectors[:, E.values .>= count - 16nε]
    return size(flat, 2) == 0 ? nothing : flat * flat'
end

# A first test that forms no product, for a variable that hears proper Gaussian messages only. With each
# precision scaled to a unit diagonal, the smallest eigenvalue of a sum is at least the smallest among its
# terms, and η'Λ⁻¹η of a sum is at most the sum of the terms' values. For one matrix the smallest
# eigenvalue is at least det / e (its other eigenvalues sum to at most n). And q² ≤ η'Λ⁻¹η / κ. So `(z², κ)` of
# the messages, z² = η'Λ⁻¹η, bound every product. `nothing`: not such a message.
_rounding_quick(b) = nothing
_rounding_quick(::LenticulumCore.TrivialBelief) = (0.0, 1.0, 0.0)
function _rounding_quick(b::GaussianBelief{Vector{T},Matrix{T}}) where {T<:Union{Float32,Float64}}
    b.improper && return nothing
    η, Λ = b.η, b.Λ; n = length(η)
    if n == 1
        λ = Float64(Λ[1, 1])
        λ > 0 || return nothing
        return (abs2(Float64(η[1])) / λ, 1.0, Float64(eps(T)))
    elseif n == 2
        a, c, d = Float64(Λ[1, 1]), Float64(Λ[1, 2]), Float64(Λ[2, 2])
        a > 0 && d > 0 || return nothing
        s = d - c * c / a
        s > 0 || return nothing
        u, w = Float64(η[1]), Float64(η[2])
        return (u * u / a + abs2(w - c * u / a) / s, s / d / 2.0, 2 * Float64(eps(T)))
    end
    C = LenticulumCore._small_cholesky_sym(Λ; check = false)
    LinearAlgebra.issuccess(C) || return nothing
    κ = 1.0
    for (i, p) in enumerate(_cholesky_pivots(C)); κ *= Float64(p) * p / Λ[i, i]; end
    return (Float64(LinearAlgebra.dot(η, C \ η)), κ / ℯ, n * Float64(eps(T)))
end
function _rounding_clear(s::MessageStore, edges)
    z², κ, nε = 0.0, 1.0, 0.0
    for ei in edges
        b = _belief(s.to_variable, ei)
        b === nothing && continue
        q = _rounding_quick(b)::Union{Nothing,NTuple{3,Float64}}
        q === nothing && return false
        z² += q[1]; κ = min(κ, q[2]); nε = max(nε, q[3])
    end
    return nε * sqrt(z²) <= _ROUNDING_TOL * κ && nε <= _ROUNDING_TOL * κ
end

# The worst estimates over the variables, `(mean, cov, variable)`. Variables that `_rounding_clear` passes are
# below the tolerance and not listed; `(0, 0, 0)` when none is.
# For a variable it reads the messages themselves (a factor makes one by inverting a covariance, which rounds
# the same way) and the products the sweep formed of them: the marginal, and the message to each factor that
# passes it on, so not to a factor with one edge. Of the edges `chain`, which a parallel chain computes its own way,
# only the marginal: it watches its own digits (`_chain_warn`).
function _rounding(s::MessageStore, g::FactorGraph, chain = BitSet())
    used(ei) = absorbs(g.edges[ei].direction) && length(g.edges_of_factor[g.edges[ei].factor]) > 1 && !(ei in chain)
    worst = (0.0, 0.0, 0)
    parts, from = _RoundingPart[], Int[]
    for v in 1:nvariables(g)
        _pin(s, v) === nothing || continue
        _rounding_clear(s, g.edges_of_variable[v]) && continue
        empty!(parts); empty!(from); readable = true
        for ei in g.edges_of_variable[v]
            p = _rounding_part(_belief(s.to_variable, ei))
            p === missing && (readable = false; break)
            p === nothing || (push!(parts, p); push!(from, ei))
        end
        m = length(parts)
        readable && m > 0 || continue
        worst = _worse(worst, _rounding_product(parts, 0), v)
        for k in 1:m
            from[k] in chain || (worst = _worse(worst, parts[k].own, v))
            m > 1 && used(from[k]) && (worst = _worse(worst, _rounding_product(parts, k), v))
        end
    end
    return worst
end
# An estimate that is itself not a number counts as lost.
function _worse(w, e, v)
    m = max(e[1], e[2])
    isnan(m) && return (Inf, Inf, v)
    return m > max(w[1], w[2]) ? (e[1], e[2], v) : w
end
